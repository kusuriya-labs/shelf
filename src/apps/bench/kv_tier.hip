#include "kv_tier_common.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/auto_arena_budget.h>
#include <shelf/engine/compute_session.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_info.h>
#include <shelf/models/model_policy.h>
#include <shelf/runtime/kv_tier_adapter.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

using shelf::Status;
using shelf::bench::KvTierBenchOptions;
using shelf::bench::KvTierBenchReport;
using shelf::bench::KvTierContextResult;
using shelf::bench::KvTierTierResult;
using shelf::engine::ArenaBudgetMode;
using shelf::engine::ComputeConfig;
using shelf::engine::ComputeSession;
using shelf::engine::RequestView;
using shelf::runtime::KvTierAdapter;
using shelf::runtime::KvTierAdapterConfig;
using shelf::runtime::KvTierStats;
using shelf::runtime::RequestState;
using shelf::runtime::SamplingConfig;

constexpr uint32_t kPageTokens = 16u;


struct RunOutcome {
    bool ok = false;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double restore_ms = 0.0;
    double total_ms = 0.0;
    uint32_t restored_tokens = 0u;
    std::vector<int32_t> generated;
};

RunOutcome run_one(ComputeSession& session,
                   const std::vector<int32_t>& prompt,
                   uint32_t max_new) {
    RunOutcome out;
    SamplingConfig sampling{};
    sampling.temperature = 0.0f;
    sampling.top_p = 1.0f;
    sampling.top_k = 0u;
    sampling.min_p = 0.0f;
    sampling.seed = 1u;

    const auto t0 = std::chrono::steady_clock::now();
    auto sub = session.submit(prompt, max_new, sampling);
    if (!sub.ok()) {
        std::fprintf(stderr, "[kv-tier] submit failed: %s\n",
                     sub.status().message().c_str());
        return out;
    }
    const uint64_t req_id = sub.value();
    if (!session.set_ignore_eos(req_id, true).ok()) return out;
    bool ttft_recorded = false;
    while (session.has_pending()) {
        auto step_res = session.step();
        if (!step_res.ok()) {
            std::fprintf(stderr, "[kv-tier] step failed: %s\n",
                         step_res.status().message().c_str());
            (void)session.cancel_all();
            return out;
        }
        const Status sync_st = session.synchronize();
        if (!sync_st.ok()) {
            std::fprintf(stderr, "[kv-tier] sync failed: %s\n",
                         sync_st.message().c_str());
            return out;
        }
        const RequestView view = session.request(req_id);
        if (!ttft_recorded && view.found && view.generated_size >= 1u) {
            out.ttft_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            ttft_recorded = true;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const RequestView fv = session.request(req_id);
    if (!fv.found || fv.state != RequestState::Finished || fv.generated_size != max_new) {
        std::fprintf(stderr, "[kv-tier] request did not finish: %s\n",
                     fv.error_message != nullptr ? fv.error_message : "unknown");
        return out;
    }
    if (!ttft_recorded) {
        out.ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    out.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.prefill_ms = fv.prefill_ms;
    out.restore_ms = fv.restore_ms;
    out.restored_tokens = fv.restored_tokens;
    out.generated.assign(fv.generated, fv.generated + fv.generated_size);
    out.ok = session.retire(req_id).ok();
    return out;
}

shelf::Result<ComputeConfig> make_compute_config(
    const KvTierBenchOptions& opts,
    uint32_t max_seq_len,
    bool prefix_cache,
    std::shared_ptr<KvTierAdapter> shared_tier) {
    shelf::models::ModelRuntimeRequest req;
    req.model_dir = opts.model_dir;
    req.max_seq_len = max_seq_len;
    req.tensor_parallel = 1u;
    req.expert_parallel = 1u;
    req.pipeline_parallel = 1u;
    auto resolved_res = shelf::models::resolve_model_options(req);
    if (!resolved_res.ok()) return resolved_res.status();
    const auto resolved = resolved_res.release();

    ComputeConfig cfg;
    cfg.model_dir = opts.model_dir;
    cfg.requested = req;
    cfg.resolved = resolved;
    cfg.resolved_ready = true;
    cfg.devices = {opts.device};
    cfg.max_seq_len = max_seq_len;
    cfg.max_num_batched_tokens = 4096u;
    cfg.max_concurrent_requests = 1u;
    cfg.page_tokens = kPageTokens;
    cfg.sampled_ids_only = true;
    cfg.arena_mode = ArenaBudgetMode::Auto;
    cfg.working_set_reserve_bytes = 2ull * 1024ull * 1024ull * 1024ull;
    cfg.private_target_weights = resolved.private_target_weights;
    cfg.private_target_lm_head = resolved.private_target_lm_head;
    cfg.kv_cache_dtype = opts.kv_dtype;
    cfg.rotg4_kv_format = opts.rotg4_format;
    cfg.kv_vram_tokens = opts.kv_vram_tokens;
    cfg.kv_vram_sink_tokens = opts.kv_vram_sink_tokens;
    cfg.kv_l2_cache = opts.kv_l2_cache;
    cfg.prefix_cache = prefix_cache;
    cfg.prefix_cache_checkpoints = opts.l1_checkpoints;
    cfg.prefix_cache_save_interval = 0u;
    cfg.shared_kv_tier = std::move(shared_tier);
    if (resolved.has_rope_profile) cfg.rope_profile = resolved.rope_profile;
    return cfg;
}

shelf::Result<std::shared_ptr<KvTierAdapter>> make_tier_adapter(
    const std::string& dir,
    std::size_t page_bytes,
    uint64_t l2_mib,
    uint64_t l3_mib,
    bool sync_io) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) {
        const std::string msg = "failed to create L3 dir: " + ec.message();
        return Status::invalid_state(msg.c_str(), __FILE__, __LINE__);
    }
    const uint64_t l2_bytes = l2_mib * 1024ull * 1024ull;
    const uint64_t l3_bytes = l3_mib * 1024ull * 1024ull;
    const uint64_t staging_bytes = std::min<uint64_t>(l2_bytes, 2048ull * 1024ull * 1024ull);
    const uint64_t slab_bytes = std::min<uint64_t>(l3_bytes, 2048ull * 1024ull * 1024ull);

    KvTierAdapterConfig tc;
    tc.l3_dir = dir;
    tc.l3_sync_io = sync_io;
    tc.page_size_bytes = page_bytes;
    tc.l1_capacity_bytes = 64ull * 1024ull * 1024ull;
    tc.l2_capacity_bytes = l2_bytes;
    tc.staging_pool_bytes = staging_bytes;
    tc.l3_capacity_bytes = l3_bytes;
    tc.l3_slab_size_bytes = slab_bytes;
    tc.two_hit_admission = false;
    tc.enable_crc32 = true;
    tc.cleanup_l3_on_drop = true;
    auto res = KvTierAdapter::create(tc, kPageTokens);
    if (!res.ok()) return res.status();
    return std::shared_ptr<KvTierAdapter>(res.release());
}

}  // namespace

int run_kv_tier(int argc, char** argv) {
    KvTierBenchOptions opts;
    bool help_requested = false;
    std::string err;
    if (!shelf::bench::parse_kv_tier_cli(argc, argv, opts, help_requested, err)) {
        std::fprintf(stderr, "error: %s\n\n%s", err.c_str(),
                     shelf::bench::kv_tier_usage_text().c_str());
        return 2;
    }
    if (help_requested) {
        std::printf("%s", shelf::bench::kv_tier_usage_text().c_str());
        return 0;
    }

    if (!KvTierAdapter::is_compiled_in()) {
        std::fprintf(stderr,
                     "error: shelf-bench kv-tier requires SHELF_ENABLE_KV_TIER=ON "
                     "(rebuild with -DSHELF_ENABLE_KV_TIER=ON -DSHELF_KV_TIER_DIR=<path>)\n");
        return 1;
    }

    std::vector<int32_t> prompt_corpus;
    if (!shelf::bench::load_token_ids_file(opts.prompt_corpus, prompt_corpus, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 2;
    }
    std::vector<int32_t> suffix_corpus;
    if (!opts.suffix_corpus.empty()) {
        if (!shelf::bench::load_token_ids_file(opts.suffix_corpus, suffix_corpus, err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 2;
        }
        if (suffix_corpus.size() < opts.suffix_tokens) {
            std::fprintf(stderr,
                         "error: --suffix-corpus has %zu tokens, need at least %u\n",
                         suffix_corpus.size(), opts.suffix_tokens);
            return 2;
        }
    }

    const uint32_t max_ctx = *std::max_element(opts.contexts.begin(), opts.contexts.end());
    const std::size_t min_prompt_len = opts.suffix_corpus.empty()
        ? static_cast<std::size_t>(max_ctx) + static_cast<std::size_t>(opts.suffix_tokens)
        : static_cast<std::size_t>(max_ctx);
    if (prompt_corpus.size() < min_prompt_len) {
        std::fprintf(stderr,
                     "error: --prompt-corpus has %zu tokens, need at least %zu\n",
                     prompt_corpus.size(), min_prompt_len);
        return 2;
    }

    struct CtxInput {
        std::string label;
        uint32_t prefix_tokens = 0u;
        uint32_t suffix_tokens = 0u;
        std::vector<int32_t> prefix;
        std::vector<int32_t> combined;
    };
    std::vector<CtxInput> specs;
    specs.reserve(opts.contexts.size());
    for (uint32_t ctx_len : opts.contexts) {
        CtxInput spec;
        spec.label = shelf::bench::format_context_label(ctx_len);
        spec.prefix_tokens = ctx_len;
        spec.suffix_tokens = opts.suffix_tokens;
        spec.prefix.assign(prompt_corpus.begin(),
                           prompt_corpus.begin() + static_cast<std::ptrdiff_t>(ctx_len));
        spec.combined = spec.prefix;
        if (!opts.suffix_corpus.empty()) {
            spec.combined.insert(
                spec.combined.end(),
                suffix_corpus.begin(),
                suffix_corpus.begin() + static_cast<std::ptrdiff_t>(opts.suffix_tokens));
        } else {
            spec.combined.insert(
                spec.combined.end(),
                prompt_corpus.begin() + static_cast<std::ptrdiff_t>(ctx_len),
                prompt_corpus.begin() + static_cast<std::ptrdiff_t>(ctx_len + opts.suffix_tokens));
        }
        specs.push_back(std::move(spec));
    }

    const hipError_t dev_err = hipSetDevice(opts.device);
    if (dev_err != hipSuccess) {
        std::fprintf(stderr, "error: hipSetDevice(%d) failed: %s\n",
                     opts.device, hipGetErrorString(dev_err));
        return 1;
    }

    shelf::bench::BenchScratchDir scratch;
    if (!scratch.create(opts.l3_dir, err)) {
        std::fprintf(stderr, "error: L3 directory: %s\n", err.c_str());
        return 1;
    }
    opts.l3_dir = scratch.path;

    std::size_t free_bytes = 0u;
    std::size_t total_bytes = 0u;
    const hipError_t mem_err = hipMemGetInfo(&free_bytes, &total_bytes);
    if (mem_err != hipSuccess) {
        std::fprintf(stderr, "error: hipMemGetInfo failed: %s\n",
                     hipGetErrorString(mem_err));
        return 1;
    }
    auto cap_res = shelf::gpu::compute_auto_arena_capacity(free_bytes);
    if (!cap_res.ok()) {
        std::fprintf(stderr, "error: %s\n", cap_res.status().message().c_str());
        return 1;
    }
    const std::size_t arena_bytes = cap_res.value();

    hipStream_t stream = nullptr;
    const hipError_t st_err = hipStreamCreate(&stream);
    if (st_err != hipSuccess) {
        std::fprintf(stderr, "error: hipStreamCreate failed: %s\n",
                     hipGetErrorString(st_err));
        return 1;
    }
    std::unique_ptr<std::remove_pointer_t<hipStream_t>, decltype(&hipStreamDestroy)>
        stream_owner(stream, hipStreamDestroy);

    auto arena_res = shelf::gpu::GpuArena::create(opts.device, arena_bytes);
    if (!arena_res.ok()) {
        std::fprintf(stderr, "error: GpuArena::create failed: %s\n",
                     arena_res.status().message().c_str());
        return 1;
    }
    auto arena = std::make_unique<shelf::gpu::GpuArena>(arena_res.release());

    auto model_res = shelf::models::LoadedModel::load(opts.model_dir, *arena, stream);
    if (!model_res.ok()) {
        std::fprintf(stderr, "error: LoadedModel::load failed: %s\n",
                     model_res.status().message().c_str());
        (void)arena->shutdown();
        return 1;
    }
    auto loaded_model = std::make_unique<shelf::models::LoadedModel>(model_res.release());
    if (hipStreamSynchronize(stream) != hipSuccess) {
        std::fprintf(stderr, "error: model weight sync failed\n");
        loaded_model.reset();
        (void)arena->shutdown();
        return 1;
    }

    const std::size_t weight_mark = arena->used();
    const uint32_t max_seq_len = max_ctx + opts.suffix_tokens + opts.max_new + 256u;
    const auto cleanup_gpu = [&]() {
        loaded_model.reset();
        return arena->shutdown();
    };

    const auto model_info = shelf::models::make_model_info(*loaded_model);
    const auto invalid_token = [&](int32_t id) {
        return id < 0 || static_cast<uint64_t>(id) >= model_info.vocab_size;
    };
    if (std::any_of(prompt_corpus.begin(), prompt_corpus.end(), invalid_token) ||
        std::any_of(suffix_corpus.begin(), suffix_corpus.end(), invalid_token) ||
        model_info.vocab_size <= 1000u) {
        std::fprintf(stderr, "error: benchmark token ID exceeds model vocabulary\n");
        cleanup_gpu();
        return 2;
    }
    const std::size_t kv_page_bytes = shelf::state::PagedKVPool::page_bytes(
        kPageTokens,
        static_cast<uint32_t>(model_info.attention_layers),
        static_cast<uint32_t>(model_info.num_key_value_heads),
        static_cast<uint32_t>(model_info.attention_head_dim),
        opts.kv_dtype,
        opts.rotg4_format);
    if (kv_page_bytes == 0u) {
        std::fprintf(stderr, "error: invalid KV page geometry for dtype '%s'\n",
                     opts.kv_cache_dtype.c_str());
        cleanup_gpu();
        return 1;
    }

    KvTierBenchReport report;
    report.model_dir = opts.model_dir;
    report.kv_dtype = opts.kv_cache_dtype;
    report.suffix_tokens = opts.suffix_tokens;
    report.max_new = opts.max_new;
    report.l1_checkpoints = opts.l1_checkpoints;
    report.l2_mib = opts.l2_mib;
    report.l3_mib = opts.l3_mib;
    report.io_backend = shelf::bench::probe_io_uring_backend();

    // 1. Cold session (prefix_cache = false)
    std::vector<RunOutcome> cold_runs(specs.size());
    {
        auto cfg_res = make_compute_config(opts, max_seq_len, false, nullptr);
        if (!cfg_res.ok()) {
            std::fprintf(stderr, "error: config resolve failed: %s\n",
                         cfg_res.status().message().c_str());
            cleanup_gpu();
            return 1;
        }
        auto sess_res = ComputeSession::create_borrowed(
            cfg_res.value(), *loaded_model, *arena, stream);
        if (!sess_res.ok()) {
            std::fprintf(stderr, "error: cold session create failed: %s\n",
                         sess_res.status().message().c_str());
            cleanup_gpu();
            return 1;
        }
        auto sess = sess_res.release();
        const auto info = sess->model_info();
        const auto pool = sess->pool_usage();
        const auto mdbg = sess->memory_debug();
        report.geometry.kv_page_bytes = kv_page_bytes;
        report.geometry.page_tokens = kPageTokens;
        report.geometry.attention_layers = info.attention_layers;
        report.geometry.num_kv_heads = info.num_key_value_heads;
        report.geometry.head_dim = info.attention_head_dim;
        report.geometry.kv_total_pages = pool.kv_total_pages;
        report.geometry.kv_reserved_bytes = pool.kv_reserved_bytes;
        report.geometry.gdn_state_bytes = mdbg.gdn_state_bytes;

        std::vector<int32_t> tiny(128u, 1000);
        if (!run_one(*sess, tiny, 8u).ok) return 1;
        for (std::size_t i = 0u; i < specs.size(); ++i) {
            cold_runs[i] = run_one(*sess, specs[i].combined, opts.max_new);
            if (!cold_runs[i].ok) {
                (void)sess->shutdown();
                sess.reset();
                cleanup_gpu();
                return 1;
            }
            std::printf("Cold %s: ttft=%.2fms prefill=%.2fms total=%.2fms\n",
                        specs[i].label.c_str(), cold_runs[i].ttft_ms,
                        cold_runs[i].prefill_ms, cold_runs[i].total_ms);
            std::fflush(stdout);
        }
        const Status closed = sess->shutdown();
        sess.reset();
        if (!closed.ok()) return 1;
        const Status rw = arena->rewind(weight_mark, stream);
        if (!rw.ok()) {
            std::fprintf(stderr, "error: arena rewind after cold failed: %s\n",
                         rw.message().c_str());
            cleanup_gpu();
            return 1;
        }
    }

    // 2. Pure L1 VRAM session (prefix_cache = true, no kv_tier offload overhead)
    std::vector<RunOutcome> l1_runs(specs.size());
    {
        auto cfg_res = make_compute_config(opts, max_seq_len, true, nullptr);
        if (!cfg_res.ok()) {
            std::fprintf(stderr, "error: L1 config resolve failed: %s\n",
                         cfg_res.status().message().c_str());
            cleanup_gpu();
            return 1;
        }
        auto sess_res = ComputeSession::create_borrowed(
            cfg_res.value(), *loaded_model, *arena, stream);
        if (!sess_res.ok()) {
            std::fprintf(stderr, "error: L1 session create failed: %s\n",
                         sess_res.status().message().c_str());
            cleanup_gpu();
            return 1;
        }
        auto sess = sess_res.release();
        std::vector<int32_t> tiny(128u, 1000);
        if (!run_one(*sess, tiny, 8u).ok) return 1;
        if (!sess->evict_hot_prefix_cache().ok()) return 1;
        for (std::size_t i = 0u; i < specs.size(); ++i) {
            auto seed = run_one(*sess, specs[i].prefix, 1u);
            if (!seed.ok) {
                (void)sess->shutdown();
                sess.reset();
                cleanup_gpu();
                return 1;
            }
            l1_runs[i] = run_one(*sess, specs[i].combined, opts.max_new);
            if (!l1_runs[i].ok) {
                (void)sess->shutdown();
                sess.reset();
                cleanup_gpu();
                return 1;
            }
            std::printf("L1 %s: ttft=%.2fms prefill=%.2fms restored=%u exact_vs_cold=%d\n",
                        specs[i].label.c_str(), l1_runs[i].ttft_ms,
                        l1_runs[i].prefill_ms, l1_runs[i].restored_tokens,
                        l1_runs[i].generated == cold_runs[i].generated ? 1 : 0);
            std::fflush(stdout);
            if (!sess->evict_hot_prefix_cache().ok()) return 1;
        }
        const Status closed = sess->shutdown();
        sess.reset();
        if (!closed.ok()) return 1;
        const Status rw = arena->rewind(weight_mark, stream);
        if (!rw.ok()) {
            std::fprintf(stderr, "error: arena rewind after L1 failed: %s\n",
                         rw.message().c_str());
            cleanup_gpu();
            return 1;
        }
    }

    // 3. Per-context isolated L2 Host RAM and L3 NVMe SSD runs
    for (std::size_t i = 0u; i < specs.size(); ++i) {
        const auto& sp = specs[i];
        const uint32_t expected_pages = sp.prefix_tokens / kPageTokens;
        const uint64_t logical_kv_bytes =
            static_cast<uint64_t>(expected_pages) * static_cast<uint64_t>(kv_page_bytes);

        // --- L2 Host RAM ---
        RunOutcome l2_run;
        uint64_t l2_hits_delta = 0u;
        uint64_t l3_hits_l2 = 0u;
        uint64_t l2_bytes_used = 0u;
        uint64_t l2_crc_err = 0u;
        uint64_t l2_active_leases = 0u;
        {
            auto tier_res = make_tier_adapter(
                opts.l3_dir + "/" + sp.label + "_l2", kv_page_bytes,
                opts.l2_mib, opts.l3_mib, report.io_backend == "o_direct_sync");
            if (!tier_res.ok()) {
                std::fprintf(stderr, "error: L2 KvTierAdapter::create failed: %s\n",
                             tier_res.status().message().c_str());
                cleanup_gpu();
                return 1;
            }
            auto tier = tier_res.release();
            auto cfg_res = make_compute_config(opts, max_seq_len, true, tier);
            if (!cfg_res.ok()) {
                std::fprintf(stderr, "error: L2 config failed: %s\n",
                             cfg_res.status().message().c_str());
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            auto sess_res = ComputeSession::create_borrowed(
                cfg_res.value(), *loaded_model, *arena, stream);
            if (!sess_res.ok()) {
                std::fprintf(stderr, "error: L2 session create failed: %s\n",
                             sess_res.status().message().c_str());
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            auto sess = sess_res.release();
            std::vector<int32_t> tiny(128u, 1000);
            if (!run_one(*sess, tiny, 8u).ok) return 1;
            if (!sess->evict_hot_prefix_cache().ok()) return 1;

            auto seed = run_one(*sess, sp.prefix, 1u);
            if (!seed.ok) {
                (void)sess->shutdown();
                sess.reset();
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            auto seed_stats = tier->stats();
            if (!seed_stats.ok()) {
                std::fprintf(stderr, "error: L2 stats failed: %s\n",
                             seed_stats.status().message().c_str());
                (void)sess->shutdown();
                sess.reset();
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            l2_bytes_used = seed_stats.value().l2_bytes_used;
            if (!sess->evict_hot_prefix_cache().ok()) return 1;

            const auto st_b_result = tier->stats();
            if (!st_b_result.ok()) return 1;
            const auto& st_b = st_b_result.value();
            l2_run = run_one(*sess, sp.combined, opts.max_new);
            const auto st_a_result = tier->stats();
            if (!st_a_result.ok()) return 1;
            const auto& st_a = st_a_result.value();
            if (!l2_run.ok) {
                (void)sess->shutdown();
                sess.reset();
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            l2_hits_delta = st_a.l2_hits - st_b.l2_hits;
            l3_hits_l2 = st_a.l3_hits - st_b.l3_hits;
            l2_crc_err = st_a.crc_failures;
            l2_active_leases = st_a.active_leases;

            std::printf("L2 %s: ttft=%.2fms prefill=%.2fms restored=%u "
                        "l2_hits=%llu l3_hits=%llu crc=%llu leases=%llu "
                        "exact_vs_cold=%d exact_vs_l1=%d\n",
                        sp.label.c_str(), l2_run.ttft_ms, l2_run.prefill_ms,
                        l2_run.restored_tokens,
                        static_cast<unsigned long long>(l2_hits_delta),
                        static_cast<unsigned long long>(l3_hits_l2),
                        static_cast<unsigned long long>(l2_crc_err),
                        static_cast<unsigned long long>(l2_active_leases),
                        l2_run.generated == cold_runs[i].generated ? 1 : 0,
                        l2_run.generated == l1_runs[i].generated ? 1 : 0);
            std::fflush(stdout);
            const Status closed = sess->shutdown();
            sess.reset();
            const Status tier_closed = tier->shutdown();
            if (!tier_closed.ok()) return 1;
            if (!closed.ok()) return 1;
            const Status rw = arena->rewind(weight_mark, stream);
            if (!rw.ok()) {
                std::fprintf(stderr, "error: arena rewind after L2 failed: %s\n",
                             rw.message().c_str());
                cleanup_gpu();
                return 1;
            }
        }

        // --- L3 NVMe SSD ---
        RunOutcome l3_run;
        uint64_t l3_l2_hits_delta = 0u;
        uint64_t l3_hits_delta = 0u;
        uint64_t l3_read_delta = 0u;
        uint64_t l3_crc_err = 0u;
        uint64_t l3_active_leases = 0u;
        {
            auto tier_res = make_tier_adapter(
                opts.l3_dir + "/" + sp.label + "_l3", kv_page_bytes,
                opts.l2_mib, opts.l3_mib, report.io_backend == "o_direct_sync");
            if (!tier_res.ok()) {
                std::fprintf(stderr, "error: L3 KvTierAdapter::create failed: %s\n",
                             tier_res.status().message().c_str());
                cleanup_gpu();
                return 1;
            }
            auto tier = tier_res.release();
            auto cfg_res = make_compute_config(opts, max_seq_len, true, tier);
            if (!cfg_res.ok()) {
                std::fprintf(stderr, "error: L3 config failed: %s\n",
                             cfg_res.status().message().c_str());
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            auto sess_res = ComputeSession::create_borrowed(
                cfg_res.value(), *loaded_model, *arena, stream);
            if (!sess_res.ok()) {
                std::fprintf(stderr, "error: L3 session create failed: %s\n",
                             sess_res.status().message().c_str());
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            auto sess = sess_res.release();
            std::vector<int32_t> tiny(128u, 1000);
            if (!run_one(*sess, tiny, 8u).ok) return 1;
            if (!sess->evict_hot_prefix_cache().ok()) return 1;

            auto seed = run_one(*sess, sp.prefix, 1u);
            if (!seed.ok) {
                (void)sess->shutdown();
                sess.reset();
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            if (!sess->evict_hot_prefix_cache().ok()) return 1;
            auto drained = sess->drain_kv_tier_l2_to_l3();
            if (!drained.ok()) {
                std::fprintf(stderr, "error: drain L2->L3 failed: %s\n",
                             drained.status().message().c_str());
                (void)sess->shutdown();
                sess.reset();
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            const auto st_b_result = tier->stats();
            if (!st_b_result.ok()) return 1;
            const auto& st_b = st_b_result.value();
            std::printf("L3 %s drained=%zu l2_entries=%llu l3_entries=%llu l3_written=%llu\n",
                        sp.label.c_str(), drained.value(),
                        static_cast<unsigned long long>(st_b.l2_entries),
                        static_cast<unsigned long long>(st_b.l3_entries),
                        static_cast<unsigned long long>(st_b.l3_bytes_written));
            std::fflush(stdout);

            l3_run = run_one(*sess, sp.combined, opts.max_new);
            const auto st_a_result = tier->stats();
            if (!st_a_result.ok()) return 1;
            const auto& st_a = st_a_result.value();
            if (!l3_run.ok) {
                (void)sess->shutdown();
                sess.reset();
                (void)tier->shutdown();
                cleanup_gpu();
                return 1;
            }
            l3_l2_hits_delta = st_a.l2_hits - st_b.l2_hits;
            l3_hits_delta = st_a.l3_hits - st_b.l3_hits;
            l3_read_delta = st_a.l3_bytes_read - st_b.l3_bytes_read;
            l3_crc_err = st_a.crc_failures;
            l3_active_leases = st_a.active_leases;

            std::printf("L3 %s: ttft=%.2fms prefill=%.2fms restored=%u "
                        "l3_hits=%llu l3_read=%llu crc=%llu leases=%llu "
                        "exact_vs_cold=%d exact_vs_l1=%d\n",
                        sp.label.c_str(), l3_run.ttft_ms, l3_run.prefill_ms,
                        l3_run.restored_tokens,
                        static_cast<unsigned long long>(l3_hits_delta),
                        static_cast<unsigned long long>(l3_read_delta),
                        static_cast<unsigned long long>(l3_crc_err),
                        static_cast<unsigned long long>(l3_active_leases),
                        l3_run.generated == cold_runs[i].generated ? 1 : 0,
                        l3_run.generated == l1_runs[i].generated ? 1 : 0);
            std::fflush(stdout);
            const Status closed = sess->shutdown();
            sess.reset();
            const Status tier_closed = tier->shutdown();
            if (!tier_closed.ok()) return 1;
            if (!closed.ok()) return 1;
            const Status rw = arena->rewind(weight_mark, stream);
            if (!rw.ok()) {
                std::fprintf(stderr, "error: arena rewind after L3 failed: %s\n",
                             rw.message().c_str());
                cleanup_gpu();
                return 1;
            }
        }

        const double total_toks = static_cast<double>(sp.prefix_tokens + sp.suffix_tokens);
        const double cold_ttft = std::max(1e-3, cold_runs[i].ttft_ms);
        const double l1_ttft = std::max(1e-3, l1_runs[i].ttft_ms);
        const double l2_ttft = std::max(1e-3, l2_run.ttft_ms);
        const double l3_ttft = std::max(1e-3, l3_run.ttft_ms);

        const uint64_t transfer_bytes =
            (l3_read_delta > 0u) ? l3_read_delta : logical_kv_bytes;
        const double decode_step_ms = (opts.max_new > 1u)
            ? std::max(0.0, (l1_runs[i].total_ms - l1_runs[i].ttft_ms) /
                                static_cast<double>(opts.max_new - 1u))
            : 0.0;
        const double l1_restore_ms = l1_runs[i].restore_ms;
        const double l2_restore_ms = l2_run.restore_ms;
        const double l3_restore_ms = l3_run.restore_ms;
        if (l1_restore_ms <= 0 || l2_restore_ms <= 0 || l3_restore_ms <= 0 ||
            l1_runs[i].restored_tokens != sp.prefix_tokens || l2_run.restored_tokens != sp.prefix_tokens ||
            l3_run.restored_tokens != sp.prefix_tokens || !l2_hits_delta || l3_hits_l2 ||
            !l3_hits_delta || !l3_read_delta || l2_crc_err || l3_crc_err ||
            l2_active_leases || l3_active_leases) {
            std::fprintf(stderr, "error: incomplete or inconsistent tier restore for %s\n", sp.label.c_str());
            cleanup_gpu();
            return 1;
        }

        const double transfer_gb = static_cast<double>(transfer_bytes) / 1e9;
        const double l1_gb_s = transfer_gb / (l1_restore_ms / 1000.0);
        const double l2_gb_s = transfer_gb / (l2_restore_ms / 1000.0);
        const double l3_gb_s = transfer_gb / (l3_restore_ms / 1000.0);

        KvTierContextResult ctx_res;
        ctx_res.ctx = sp.label;
        ctx_res.prefix_tokens = sp.prefix_tokens;
        ctx_res.suffix_tokens = sp.suffix_tokens;
        ctx_res.transfer_bytes = transfer_bytes;
        ctx_res.logical_kv_bytes = logical_kv_bytes;
        ctx_res.l2_bytes_used_after_seed = l2_bytes_used;
        ctx_res.decode_step_ms = decode_step_ms;

        KvTierTierResult t_cold;
        t_cold.id = "cold";
        t_cold.label = "Cold (再計算)";
        t_cold.ttft_ms = cold_runs[i].ttft_ms;
        t_cold.prefill_ms = cold_runs[i].prefill_ms;
        t_cold.restore_ms = std::nullopt;
        t_cold.restored_tokens = 0u;
        t_cold.effective_prefill_tps =
            static_cast<int64_t>(std::llround(total_toks / (cold_ttft / 1000.0)));
        t_cold.speedup_vs_cold = 1.0;
        t_cold.restore_gb_s = std::nullopt;
        t_cold.parity_exact = true;

        KvTierTierResult t_l1;
        t_l1.id = "l1_vram";
        t_l1.label = "L1 VRAM";
        t_l1.ttft_ms = l1_runs[i].ttft_ms;
        t_l1.prefill_ms = l1_runs[i].prefill_ms;
        t_l1.restore_ms = l1_restore_ms;
        t_l1.restored_tokens = l1_runs[i].restored_tokens;
        t_l1.effective_prefill_tps =
            static_cast<int64_t>(std::llround(total_toks / (l1_ttft / 1000.0)));
        t_l1.speedup_vs_cold = cold_ttft / l1_ttft;
        t_l1.restore_gb_s = l1_gb_s;
        t_l1.parity_exact = (l1_runs[i].generated == cold_runs[i].generated);

        KvTierTierResult t_l2;
        t_l2.id = "l2_ram";
        t_l2.label = "L2 Host RAM";
        t_l2.ttft_ms = l2_run.ttft_ms;
        t_l2.prefill_ms = l2_run.prefill_ms;
        t_l2.restore_ms = l2_restore_ms;
        t_l2.restored_tokens = l2_run.restored_tokens;
        t_l2.effective_prefill_tps =
            static_cast<int64_t>(std::llround(total_toks / (l2_ttft / 1000.0)));
        t_l2.speedup_vs_cold = cold_ttft / l2_ttft;
        t_l2.restore_gb_s = l2_gb_s;
        t_l2.parity_exact = (l2_run.generated == cold_runs[i].generated);
        t_l2.parity_vs_l1 = (l2_run.generated == l1_runs[i].generated);
        t_l2.l2_hits = l2_hits_delta;
        t_l2.l3_hits = l3_hits_l2;
        t_l2.crc_failures = l2_crc_err;
        t_l2.active_leases = l2_active_leases;

        KvTierTierResult t_l3;
        t_l3.id = "l3_ssd";
        t_l3.label = "L3 NVMe SSD";
        t_l3.ttft_ms = l3_run.ttft_ms;
        t_l3.prefill_ms = l3_run.prefill_ms;
        t_l3.restore_ms = l3_restore_ms;
        t_l3.restored_tokens = l3_run.restored_tokens;
        t_l3.effective_prefill_tps =
            static_cast<int64_t>(std::llround(total_toks / (l3_ttft / 1000.0)));
        t_l3.speedup_vs_cold = cold_ttft / l3_ttft;
        t_l3.restore_gb_s = l3_gb_s;
        t_l3.parity_exact = (l3_run.generated == cold_runs[i].generated);
        t_l3.parity_vs_l1 = (l3_run.generated == l1_runs[i].generated);
        t_l3.l2_hits = l3_l2_hits_delta;
        t_l3.l3_hits = l3_hits_delta;
        t_l3.l3_bytes_read = l3_read_delta;
        t_l3.crc_failures = l3_crc_err;
        t_l3.active_leases = l3_active_leases;

        ctx_res.tiers = {
            std::move(t_cold), std::move(t_l1), std::move(t_l2), std::move(t_l3)
        };
        report.contexts.push_back(std::move(ctx_res));
    }

    if (!cleanup_gpu().ok()) return 1;

    if (!scratch.clean(err)) {
        std::fprintf(stderr, "error: L3 cleanup: %s\n", err.c_str());
        return 1;
    }
    const std::string json_text = shelf::bench::serialize_kv_tier_report_json(report);
    if (!shelf::bench::write_text_file_atomic(opts.out_path, json_text, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }
    std::printf("SAVED: %s\n", opts.out_path.c_str());
    return 0;
}
