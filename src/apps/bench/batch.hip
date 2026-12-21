#include "bench_executor_config.h"
#include "bench_runners.h"
#include "executor_build.h"
#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/auto_arena_budget.h>
#include <shelf/core/memory/gpu_memory_manager.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/model_weights_factory.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/models/qwen35/weights/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using shelf::bench::BatchOptions;
using shelf::bench::BatchResult;

uint32_t ceil_div(uint32_t a, uint32_t b) { return (a + b - 1u) / b; }

uint32_t count_attention_layers(const shelf::qwen_hybrid::QwenHybridConfig& tc) {
    return static_cast<uint32_t>(
        shelf::qwen_hybrid::count_layer_topology(tc).attention_layers);
}

void usage(FILE* f) {
    std::fprintf(f,
        "Usage: shelf-bench batch [options]\n"
        "  --model-dir PATH       (required)\n"
        "  --device LIST          comma separated GPUs, one per --tensor-parallel rank\n"
        "                         (default 0; e.g. --device 0,2)\n"
        "  --tensor-parallel N    tensor parallel degree: a power of two (1, 2, 4, 8, ...) (default 1)\n"
        "  --page-tokens N        (default 16)\n"
        "  --kv-cache-dtype SPEC  bf16|fp8|rotg4[:FORMAT] (default bf16)\n"
        "  --rope-factor FACTOR   auto | 1 | 2 | 4 (default auto)\n"
        "  --arena-gib N          (default auto = free VRAM minus 1.125 GiB)\n"
        "  --prefix-tokens N      shared prefix length (default 512)\n"
        "  --suffix-tokens N      per-request suffix length (default 8)\n"
        "  --max-new-tokens N     decode tokens per request (default 8)\n"
        "  --requests N           number of requests (default 4)\n"
        "  --warmup N             prefill-only requests included in wall time (default 0)\n"
        "  --max-sched-tokens N   scheduler token budget per step (0 = prefix_tokens)\n"
        "  --same-suffix          identical suffix for every request\n");
}

bool parse_int(const char* s, int& out) {
    if (s == nullptr || *s == '\0') return false;
    char* end = nullptr;
    long v = std::strtol(s, &end, 10);
    if (end == s || *end != '\0' || v < std::numeric_limits<int>::min() ||
        v > std::numeric_limits<int>::max()) return false;
    out = static_cast<int>(v);
    return true;
}

bool parse_devices(const char* s, std::vector<int>& out) {
    out.clear();
    if (s == nullptr || *s == '\0') return false;
    const std::string value(s);
    size_t start = 0;
    while (start <= value.size()) {
        size_t comma = value.find(',', start);
        const std::string token = value.substr(
            start, comma == std::string::npos ? std::string::npos : comma - start);
        int device = 0;
        if (!parse_int(token.c_str(), device) || device < 0) return false;
        out.push_back(device);
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return !out.empty();
}

bool parse_args(int argc, char** argv, BatchOptions& o) {
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--model-dir") { const char* v = next("--model-dir"); if (!v) return false; o.model_dir = v; }
        else if (a == "--device") { const char* v = next("--device"); if (!v || !parse_devices(v, o.devices)) return false; }
        else if (a == "--tensor-parallel") { const char* v = next("--tensor-parallel"); if (!v || !parse_int(v, o.tp) || (o.tp < 1 || !shelf::runtime::is_power_of_two_degree(static_cast<std::uint32_t>(o.tp)))) return false; }
        else if (a == "--page-tokens") { const char* v = next("--page-tokens"); if (!v || !parse_int(v, o.page_tokens)) return false; }
        else if (a == "--kv-cache-dtype") {
            const char* v = next("--kv-cache-dtype");
            if (!v) return false;
            o.kv_cache_dtype = v;
            shelf::kernel::KVCacheDType parsed = shelf::kernel::KVCacheDType::BF16;
            if (!shelf::bench::parse_kv_cache_dtype(o.kv_cache_dtype, parsed, o.rotg4_format)) return false;
        }
        else if (a == "--rope-factor") {
            const char* v = next("--rope-factor");
            if (!v) return false;
            o.rope_factor = v;
            if (o.rope_factor != "auto" && o.rope_factor != "1" &&
                o.rope_factor != "2" && o.rope_factor != "4") return false;
        }
        else if (a == "--arena-gib") {
            const char* v = next("--arena-gib");
            if (!v) return false;
            o.arena_auto = std::strcmp(v, "auto") == 0;
            if (!o.arena_auto) {
                char* end = nullptr;
                o.arena_gib = std::strtod(v, &end);
                if (*end != '\0' || !shelf::bench::valid_arena_gib(o.arena_gib)) return false;
            }
        }
        else if (a == "--prefix-tokens") { const char* v = next("--prefix-tokens"); if (!v || !parse_int(v, o.prefix_tokens)) return false; }
        else if (a == "--suffix-tokens") { const char* v = next("--suffix-tokens"); if (!v || !parse_int(v, o.suffix_tokens)) return false; }
        else if (a == "--max-new-tokens") { const char* v = next("--max-new-tokens"); if (!v || !parse_int(v, o.max_new_tokens)) return false; }
        else if (a == "--requests") { const char* v = next("--requests"); if (!v || !parse_int(v, o.requests)) return false; }
        else if (a == "--warmup") { const char* v = next("--warmup"); if (!v || !parse_int(v, o.warmup)) return false; }
        else if (a == "--max-sched-tokens") { const char* v = next("--max-sched-tokens"); if (!v || !parse_int(v, o.max_sched_tokens)) return false; }
        else if (a == "--same-suffix") { o.same_suffix = true; }
        else if (a == "-h" || a == "--help") { usage(stdout); exit(0); }
        else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); return false; }
    }
    if (o.model_dir.empty() || o.prefix_tokens <= 0 || o.suffix_tokens <= 0) return false;
    if (o.page_tokens <= 0 || o.max_new_tokens < 0 || o.max_sched_tokens < 0 ||
        o.warmup < 0 || o.requests < 0) return false;
    if (o.devices.size() != static_cast<size_t>(o.tp)) {
        std::fprintf(stderr, "--device expects %d entries for --tensor-parallel %d, got %zu\n",
                     o.tp, o.tp, o.devices.size());
        return false;
    }
    std::vector<int> sorted_devices = o.devices;
    std::sort(sorted_devices.begin(), sorted_devices.end());
    if (std::adjacent_find(sorted_devices.begin(), sorted_devices.end()) !=
        sorted_devices.end()) {
        std::fprintf(stderr, "--device entries must be unique\n");
        return false;
    }
    return true;
}

struct RunResult {
    uint64_t step_tokens = 0;
    uint64_t steps = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    std::vector<std::vector<int32_t>> generated;
    bool ok = false;
};

RunResult run_pass(shelf::runtime::ContinuousBatcher& batcher,
                   const BatchOptions& opts,
                   hipStream_t stream) {
    RunResult out;
    std::vector<int32_t> prefix(static_cast<std::size_t>(opts.prefix_tokens));
    for (std::size_t i = 0; i < prefix.size(); ++i) {
        prefix[i] = static_cast<int32_t>((i * 131u + 17u) % 1000u);
    }
    std::vector<uint64_t> ids;

    auto drain = [&]() -> bool {
        while (batcher.has_pending()) {
            auto step = batcher.step();
            if (!step.ok()) {
                std::fprintf(stderr, "step failed: %s\n", step.status().message().c_str());
                return false;
            }
            if (!step.value().executed) {
                std::fprintf(stderr, "step not executed with pending requests\n");
                return false;
            }
            out.step_tokens += step.value().num_tokens;
            out.steps += 1;
        }
        return true;
    };

    auto wall_start = std::chrono::steady_clock::now();
    {
        auto seed = batcher.submit(std::vector<int32_t>(prefix), 0);
        if (!seed.ok()) return out;
        if (!drain()) return out;
    }

    const int64_t total_requests = static_cast<int64_t>(opts.warmup) + opts.requests;
    for (int64_t r = 0; r < total_requests; ++r) {
        std::vector<int32_t> prompt = prefix;
        prompt.reserve(prefix.size() + static_cast<std::size_t>(opts.suffix_tokens));
        const int64_t suffix_base = opts.same_suffix ? 0 : r * 7;
        for (int s = 0; s < opts.suffix_tokens; ++s) {
            prompt.push_back(static_cast<int32_t>(100 + (suffix_base + s) % 1000));
        }
        const uint32_t new_tokens = (r < opts.warmup) ? 0 : static_cast<uint32_t>(opts.max_new_tokens);
        auto submit = batcher.submit(std::move(prompt), new_tokens);
        if (!submit.ok()) {
            std::fprintf(stderr, "submit failed: %s\n", submit.status().message().c_str());
            return out;
        }
        ids.push_back(submit.value());
        if (!drain()) return out;
    }
    auto wall_end = std::chrono::steady_clock::now();
    if (hipStreamSynchronize(stream) != hipSuccess) return out;
    out.prefill_ms = std::chrono::duration<double, std::milli>(wall_end - wall_start).count();

    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (i < static_cast<std::size_t>(opts.warmup)) continue;
        const auto* req = batcher.request(ids[i]);
        if (req == nullptr) return out;
        out.generated.push_back(req->generated);
    }
    out.ok = true;
    return out;
}

int run_batch_with_runtime(const BatchOptions& opts,
                           const shelf::qwen_hybrid::QwenHybridConfig& tc,
                           uint32_t sched_tokens,
                           uint32_t seq_len,
                           shelf::state::SequenceSlotPool& seq_pool,
                           shelf::state::GdnStatePool& gdn_pool,
                           shelf::state::PagedKVPool& kv_pool,
                           ::shelf::runtime::Executor& executor,
                           const shelf::gpu::GpuArena& rank0_arena,
                           ::shelf::runtime::TpCoordinator* tp_coordinator,
                           hipStream_t stream,
                           FILE* out,
                           BatchResult* result_out) {
    const uint32_t num_attn_layers = count_attention_layers(tc);
    std::fprintf(stderr,
        "[batch] layers=%zu attn_layers=%u gdn_states=%u conv_dim=%u conv_pad=%u conv_hist=%u v_heads=%u hk=%u hv=%u\n",
        tc.num_hidden_layers, num_attn_layers, gdn_pool.num_gdn_states(),
        gdn_pool.conv_dim(), gdn_pool.conv_dim_padded(), gdn_pool.conv_history(),
        gdn_pool.num_v_heads(), gdn_pool.head_k(), gdn_pool.head_v());

    shelf::runtime::ContinuousBatcherConfig cfg;
    cfg.max_num_batched_tokens = sched_tokens;
    cfg.max_scheduled_requests = 1;
    cfg.sampled_ids_only = tp_coordinator != nullptr;
    cfg.max_seq_len = seq_len;
    cfg.page_tokens = static_cast<uint32_t>(opts.page_tokens);
    cfg.eos_token_ids = tc.stop_tokens;

    if (out != nullptr) {
        std::fprintf(out, "prefix_tokens=%d suffix_tokens=%d requests=%d max_new=%d\n",
                     opts.prefix_tokens, opts.suffix_tokens, opts.requests,
                     opts.max_new_tokens);
    }

    RunResult result;
    {
        shelf::runtime::ContinuousBatcher batcher(
            executor, seq_pool, gdn_pool, kv_pool, cfg, stream);
        if (tp_coordinator != nullptr) batcher.set_tp_batch_hook(tp_coordinator);
        result = run_pass(batcher, opts, stream);
    }
    if (!result.ok) {
        std::fprintf(stderr, "batch pass failed\n");
        return 1;
    }

    if (out != nullptr) {
        std::fprintf(out, "step_tokens=%llu steps=%llu wall_ms=%.1f\n",
                     static_cast<unsigned long long>(result.step_tokens),
                     static_cast<unsigned long long>(result.steps), result.prefill_ms);
        for (std::size_t i = 0; i < result.generated.size(); ++i) {
            std::fprintf(out, "GEN[%zu]=", i);
            bool first = true;
            for (int32_t tok : result.generated[i]) {
                std::fprintf(out, "%s%d", first ? "" : ",", tok);
                first = false;
            }
            std::fprintf(out, " (n=%zu)\n", result.generated[i].size());
        }
    }

    if (result_out != nullptr) {
        BatchResult r;
        r.prefix_tokens = opts.prefix_tokens;
        r.suffix_tokens = opts.suffix_tokens;
        r.max_new_tokens = opts.max_new_tokens;
        r.requests = opts.requests;
        r.warmup = opts.warmup;
        r.max_sched_tokens = static_cast<int>(sched_tokens);
        r.same_suffix = opts.same_suffix;
        r.page_tokens = opts.page_tokens;
        r.kv_cache_dtype = opts.kv_cache_dtype;
        r.step_tokens = result.step_tokens;
        r.steps = result.steps;
        r.wall_ms = result.prefill_ms;
        r.tokens_per_sec = result.prefill_ms > 0.0
            ? static_cast<double>(result.step_tokens) / (result.prefill_ms / 1000.0)
            : 0.0;
        r.generated = std::move(result.generated);
        r.kv_reserved_bytes = kv_pool.reserved_bytes();
        r.arena_used_bytes = rank0_arena.used();
        r.arena_committed_bytes = rank0_arena.committed();
        *result_out = std::move(r);
    }

    return 0;
}

}

namespace shelf::bench {

int run_batch_loaded(const BatchOptions& opts,
                     const shelf::models::LoadedModel& model,
                     shelf::gpu::GpuArena& arena,
                     hipStream_t stream,
                     FILE* out,
                     BatchResult* result_out) {
    const uint32_t sched_tokens = opts.max_sched_tokens > 0
        ? static_cast<uint32_t>(opts.max_sched_tokens)
        : static_cast<uint32_t>(opts.prefix_tokens);

    auto rope_profile_result = shelf::bench::resolve_bench_rope_profile(opts.model_dir, opts.rope_factor);
    if (!rope_profile_result.ok()) {
        std::fprintf(stderr, "rope profile: %s\n", rope_profile_result.status().message().c_str());
        return 1;
    }
    const auto& rope_profile = rope_profile_result.value();
    auto config_result = shelf::bench::make_batch_executor_config(
        sched_tokens, opts.prefix_tokens, opts.suffix_tokens, opts.max_new_tokens, rope_profile);
    if (!config_result.ok()) {
        std::fprintf(stderr, "%s\n", config_result.status().message().c_str());
        return 2;
    }
    const auto exec_config = config_result.release();
    const uint32_t seq_len = exec_config.max_context_tokens;
    const uint32_t num_pages = ceil_div(seq_len, static_cast<uint32_t>(opts.page_tokens)) + 2u;

    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::BF16;
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    if (!parse_kv_cache_dtype(opts.kv_cache_dtype, kv_dtype, rotg4_format)) {
        std::fprintf(stderr, "invalid kv_cache_dtype: %s\n", opts.kv_cache_dtype.c_str());
        return 2;
    }

    const auto& tc = model.hybrid_config();
    const uint32_t kv_heads = static_cast<uint32_t>(tc.num_key_value_heads);
    const uint32_t head_dim = static_cast<uint32_t>(tc.attention_head_dim);
    const uint32_t num_attn_layers = count_attention_layers(tc);

    auto seq_pool_result = shelf::state::SequenceSlotPool::create(arena, 2, num_pages);
    if (!seq_pool_result.ok()) {
        std::fprintf(stderr, "SequenceSlotPool::create failed: %s\n",
                     seq_pool_result.status().message().c_str());
        return 1;
    }
    auto seq_pool = std::make_unique<shelf::state::SequenceSlotPool>(seq_pool_result.release());

    auto gdn_pool_result = shelf::state::GdnStatePool::create(
        arena, 2, shelf::qwen35::make_qwen35_gdn_state_layout(tc));
    if (!gdn_pool_result.ok()) {
        std::fprintf(stderr, "GdnStatePool::create failed: %s\n",
                     gdn_pool_result.status().message().c_str());
        return 1;
    }
    auto gdn_pool = std::make_unique<shelf::state::GdnStatePool>(gdn_pool_result.release());

    auto kv_pool_result = shelf::bench::create_bench_kv_pool(
        arena, opts, num_pages, seq_len, 2u,
        num_attn_layers, kv_heads, head_dim, kv_dtype, rotg4_format);
    if (!kv_pool_result.ok()) {
        std::fprintf(stderr, "PagedKVPool::create failed: %s\n",
                     kv_pool_result.status().message().c_str());
        return 1;
    }
    auto kv_pool = std::make_unique<shelf::state::PagedKVPool>(kv_pool_result.release());

    auto exec_result = shelf_bench::build_executor(
        model, *seq_pool, *gdn_pool, *kv_pool, arena, exec_config);
    if (!exec_result.ok()) {
        std::fprintf(stderr, "create_executor failed: %s\n",
                     exec_result.status().message().c_str());
        return 1;
    }
    auto executor = std::make_unique<::shelf::runtime::Executor>(exec_result.release());

    const int rc = run_batch_with_runtime(
        opts, tc, sched_tokens, seq_len, *seq_pool, *gdn_pool, *kv_pool,
        *executor, arena, nullptr, stream, out, result_out);

    const hipError_t sync_err = hipStreamSynchronize(stream);
    const shelf::Status shut_st = ::shelf::runtime::executor_shutdown(*executor);
    executor.reset();
    kv_pool.reset();
    gdn_pool.reset();
    seq_pool.reset();
    if (rc != 0) return rc;
    if (sync_err != hipSuccess) {
        std::fprintf(stderr, "batch final sync failed: %s\n", hipGetErrorString(sync_err));
        return 1;
    }
    if (!shut_st.ok()) {
        std::fprintf(stderr, "batch executor shutdown failed: %s\n", shut_st.message().c_str());
        return 1;
    }
    return 0;
}

int run_batch_loaded_tp(const BatchOptions& opts,
                        shelf::runtime::TpCoordinator& tp_coordinator,
                        FILE* out,
                        BatchResult* result_out) {
    const uint32_t sched_tokens = opts.max_sched_tokens > 0
        ? static_cast<uint32_t>(opts.max_sched_tokens)
        : static_cast<uint32_t>(opts.prefix_tokens);
    auto rope_profile_result = shelf::bench::resolve_bench_rope_profile(opts.model_dir, opts.rope_factor);
    if (!rope_profile_result.ok()) {
        std::fprintf(stderr, "rope profile: %s\n", rope_profile_result.status().message().c_str());
        return 1;
    }
    auto config_result = shelf::bench::make_batch_executor_config(
        sched_tokens, opts.prefix_tokens, opts.suffix_tokens, opts.max_new_tokens,
        rope_profile_result.value());
    if (!config_result.ok()) {
        std::fprintf(stderr, "%s\n", config_result.status().message().c_str());
        return 2;
    }
    const uint32_t seq_len = config_result.value().max_context_tokens;
    hipStream_t stream = tp_coordinator.rank(0).stream();
    const auto tc = *shelf::models::rank_hybrid_config(tp_coordinator.rank(0).rank_model());
    return run_batch_with_runtime(
        opts, tc, sched_tokens, seq_len,
        tp_coordinator.rank(0).sequence_pool(),
        tp_coordinator.rank(0).gdn_pool(),
        tp_coordinator.rank(0).kv_pool(),
        tp_coordinator.rank(0).executor(),
        tp_coordinator.rank(0).arena(),
        &tp_coordinator, stream, out, result_out);
}

}

int run_batch(int argc, char** argv) {
    BatchOptions opts;
    if (!parse_args(argc, argv, opts)) {
        usage(stderr);
        return 2;
    }

    if (hipSetDevice(opts.devices[0]) != hipSuccess) return 1;

    std::size_t arena_bytes = 0;
    if (opts.arena_auto) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        const hipError_t arena_err = hipMemGetInfo(&free_bytes, &total_bytes);
        if (arena_err != hipSuccess) {
            std::fprintf(stderr, "hipMemGetInfo failed: %s\n", hipGetErrorString(arena_err));
            return 1;
        }
        auto cap = shelf::gpu::compute_auto_arena_capacity(free_bytes);
        if (!cap.ok()) {
            std::fprintf(stderr, "%s\n", cap.status().message().c_str());
            return 1;
        }
        arena_bytes = cap.value();
        std::fprintf(stderr, "batch arena auto: free=%zu capacity=%zu\n", free_bytes, arena_bytes);
    } else {
        arena_bytes = static_cast<std::size_t>(opts.arena_gib * 1024.0 * 1024.0 * 1024.0);
    }

    if (opts.tp == 1) {
        hipStream_t stream = nullptr;
        if (hipStreamCreate(&stream) != hipSuccess) return 1;

        auto arena_result = shelf::gpu::GpuArena::create(opts.devices[0], arena_bytes);
        if (!arena_result.ok()) {
            std::fprintf(stderr, "GpuArena::create failed: %s\n",
                         arena_result.status().message().c_str());
            (void)hipStreamDestroy(stream);
            return 1;
        }
        auto tp1_arena = std::make_unique<shelf::gpu::GpuArena>(arena_result.release());

        auto model_result =
            shelf::models::LoadedModel::load(opts.model_dir, *tp1_arena, stream);
        if (!model_result.ok()) {
            std::fprintf(stderr, "model load failed: %s\n",
                         model_result.status().message().c_str());
            (void)tp1_arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }
        auto tp1_model = std::make_unique<shelf::models::LoadedModel>(model_result.release());
        if (hipStreamSynchronize(stream) != hipSuccess) {
            tp1_model.reset();
            (void)tp1_arena->shutdown();
            (void)hipStreamDestroy(stream);
            return 1;
        }

        const int rc = shelf::bench::run_batch_loaded(
            opts, *tp1_model, *tp1_arena, stream, stdout, nullptr);

        tp1_model.reset();
        const shelf::Status arena_st = tp1_arena->shutdown();
        const hipError_t destroy_err = hipStreamDestroy(stream);
        if (rc != 0) return rc;
        if (!arena_st.ok()) {
            std::fprintf(stderr, "arena shutdown failed: %s\n", arena_st.message().c_str());
            return 1;
        }
        if (destroy_err != hipSuccess) {
            std::fprintf(stderr, "hipStreamDestroy failed: %s\n", hipGetErrorString(destroy_err));
            return 1;
        }
        return 0;
    }

    const uint32_t sched_tokens = opts.max_sched_tokens > 0
        ? static_cast<uint32_t>(opts.max_sched_tokens)
        : static_cast<uint32_t>(opts.prefix_tokens);
    auto rope_profile_result = shelf::bench::resolve_bench_rope_profile(opts.model_dir, opts.rope_factor);
    if (!rope_profile_result.ok()) {
        std::fprintf(stderr, "rope profile: %s\n", rope_profile_result.status().message().c_str());
        return 1;
    }
    const auto& rope_profile = rope_profile_result.value();
    auto config_result = shelf::bench::make_batch_executor_config(
        sched_tokens, opts.prefix_tokens, opts.suffix_tokens, opts.max_new_tokens, rope_profile);
    if (!config_result.ok()) {
        std::fprintf(stderr, "%s\n", config_result.status().message().c_str());
        return 2;
    }
    const auto exec_config = config_result.release();
    const uint32_t seq_len = exec_config.max_context_tokens;

    shelf::kernel::KVCacheDType kv_dtype = shelf::kernel::KVCacheDType::BF16;
    shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    if (!shelf::bench::parse_kv_cache_dtype(opts.kv_cache_dtype, kv_dtype, rotg4_format)) {
        std::fprintf(stderr, "invalid kv_cache_dtype: %s\n", opts.kv_cache_dtype.c_str());
        return 2;
    }

    ::shelf::runtime::TpCoordinatorConfig tp_cfg;
    tp_cfg.model_dir = opts.model_dir;
    tp_cfg.devices = opts.devices;
    tp_cfg.max_batch_rows = sched_tokens;
    tp_cfg.max_scheduled_requests = 1;
    tp_cfg.max_scheduled_output_rows = 1;
    tp_cfg.max_seq_len = seq_len;
    tp_cfg.page_tokens = static_cast<uint32_t>(opts.page_tokens);
    tp_cfg.kv_cache_dtype = kv_dtype;
    tp_cfg.rotg4_kv_format = rotg4_format;
    if (rope_profile.has_value()) tp_cfg.rope_profile = *rope_profile;
    auto memory_result = shelf::gpu::GpuMemoryManager::create(opts.devices, arena_bytes);
    if (!memory_result.ok()) {
        fprintf(stderr, "GpuMemoryManager::create failed: %s\n",
                memory_result.status().message().c_str());
        return 1;
    }
    auto tp_memory = std::make_unique<shelf::gpu::GpuMemoryManager>(memory_result.release());
    tp_cfg.memory = tp_memory.get();
    tp_cfg.working_set_reserve_bytes = 0;
    shelf::Status sel = shelf::models::select_tp_rank_model(tp_cfg);
    if (!sel.ok()) {
        std::fprintf(stderr, "tensor parallel rank model: %s\n", sel.message().c_str());
        return 1;
    }
    auto tp_result = ::shelf::runtime::TpCoordinator::create(tp_cfg);
    if (!tp_result.ok()) {
        std::fprintf(stderr, "TpCoordinator::create failed: %s\n",
                     tp_result.status().message().c_str());
        return 1;
    }
    auto tp_coordinator = tp_result.release();
    hipStream_t stream = tp_coordinator->rank(0).stream();
    const auto tc = *shelf::models::rank_hybrid_config(tp_coordinator->rank(0).rank_model());

    const int rc = run_batch_with_runtime(
        opts, tc, sched_tokens, seq_len,
        tp_coordinator->rank(0).sequence_pool(),
        tp_coordinator->rank(0).gdn_pool(),
        tp_coordinator->rank(0).kv_pool(),
        tp_coordinator->rank(0).executor(),
        tp_coordinator->rank(0).arena(),
        tp_coordinator.get(), stream, stdout, nullptr);

    tp_coordinator.reset();
    return rc;
}
