#include <shelf/engine/compute_session.h>
#include <shelf/models/model_policy.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <shelf/runtime/kv_tier_adapter.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

using shelf::Status;
using shelf::engine::ArenaBudgetMode;
using shelf::engine::ComputeConfig;
using shelf::engine::ComputeSession;
using shelf::engine::RequestView;
using shelf::runtime::KvTierAdapter;
using shelf::runtime::KvTierAdapterConfig;
using shelf::runtime::KvTierStats;
using shelf::runtime::PrefixCacheStats;
using shelf::runtime::RequestState;
using shelf::runtime::SamplingConfig;

int g_pass = 0;
int g_fail = 0;
constexpr uint32_t kPageTokens = 16u;

void check(bool cond, const char* name) {
    if (cond) {
        ++g_pass;
        std::printf("PASS: %s\n", name);
    } else {
        ++g_fail;
        std::printf("FAIL: %s\n", name);
    }
}

struct RunOutcome {
    bool ok = false;
    double ttft_ms = 0.0;
    double prefill_ms = 0.0;
    double total_ms = 0.0;
    uint32_t restored_tokens = 0u;
    std::vector<int32_t> generated;
    std::vector<float> first_logits;
};

RunOutcome run_generation(
    ComputeSession& session,
    const std::vector<int32_t>& prompt,
    uint32_t max_new_tokens) {
    RunOutcome out;
    SamplingConfig sampling{};
    sampling.temperature = 0.0f;
    sampling.top_p = 1.0f;
    sampling.top_k = 0;
    sampling.min_p = 0.0f;
    sampling.seed = 0u;

    const auto t0 = std::chrono::steady_clock::now();
    auto sub = session.submit(prompt, max_new_tokens, sampling);
    if (!sub.ok()) {
        std::fprintf(stderr, "submit failed: %s\n", sub.status().message().c_str());
        return out;
    }
    const uint64_t req_id = sub.value();
    bool ttft_recorded = false;
    while (session.has_pending()) {
        auto step_res = session.step();
        if (!step_res.ok()) {
            std::fprintf(stderr, "step failed: %s\n", step_res.status().message().c_str());
            (void)session.cancel_all();
            return out;
        }
        const Status sync_st = session.synchronize();
        if (!sync_st.ok()) {
            std::fprintf(stderr, "sync failed: %s\n", sync_st.message().c_str());
            return out;
        }
        const RequestView view = session.request(req_id);
        if (!ttft_recorded && view.found && view.generated_size >= 1u) {
            out.ttft_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
            std::size_t rows = 0;
            const auto st = session.copy_logits(out.first_logits, rows, 1u);
            if (!st.ok() || rows != 1u || out.first_logits.size() != session.model_info().vocab_size) {
                std::fprintf(stderr, "first logits: rows=%zu size=%zu %s\n",
                             rows, out.first_logits.size(), st.message().c_str());
                (void)session.cancel_all();
                return out;
            }
            ttft_recorded = true;
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const RequestView final_view = session.request(req_id);
    if (!final_view.found || final_view.state != RequestState::Finished) {
        std::fprintf(stderr, "request did not finish: %s\n",
                     final_view.error_message != nullptr ? final_view.error_message : "unknown");
        return out;
    }
    if (!ttft_recorded) {
        out.ttft_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    out.total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    out.prefill_ms = final_view.prefill_ms;
    out.restored_tokens = final_view.restored_tokens;
    out.generated.assign(
        final_view.generated, final_view.generated + final_view.generated_size);
    (void)session.retire(req_id);
    out.ok = true;
    return out;
}

bool matches_restore(const RunOutcome& reference, const RunOutcome& restored) {
    return reference.ok && restored.ok && reference.generated == restored.generated &&
           !reference.first_logits.empty() &&
           reference.first_logits.size() == restored.first_logits.size() &&
           std::memcmp(reference.first_logits.data(), restored.first_logits.data(),
                       reference.first_logits.size() * sizeof(float)) == 0;
}

shelf::Result<ComputeConfig> base_config(
    const std::string& model_dir,
    uint32_t max_seq_len,
    uint32_t prefill_chunk,
    bool prefix_cache) {
    shelf::models::ModelRuntimeRequest requested;
    requested.model_dir = model_dir;
    requested.max_seq_len = max_seq_len;
    requested.tensor_parallel = 1u;
    requested.expert_parallel = 1u;
    requested.pipeline_parallel = 1u;
    auto resolved_res = shelf::models::resolve_model_options(requested);
    if (!resolved_res.ok()) return resolved_res.status();
    const shelf::models::ResolvedModelOptions resolved = resolved_res.release();

    ComputeConfig cfg;
    cfg.model_dir = model_dir;
    cfg.requested = requested;
    cfg.resolved = resolved;
    cfg.resolved_ready = true;
    cfg.max_seq_len = max_seq_len;
    cfg.max_concurrent_requests = 1u;
    cfg.page_tokens = kPageTokens;
    cfg.max_num_batched_tokens = prefill_chunk;
    cfg.sampled_ids_only = false;
    cfg.require_exact_logits = true;
    cfg.arena_mode = ArenaBudgetMode::Auto;
    cfg.working_set_reserve_bytes = 0u;
    cfg.private_target_weights = resolved.private_target_weights;
    cfg.private_target_lm_head = resolved.private_target_lm_head;
    if (const char* dtype = std::getenv("SHELF_KV_TIER_TEST_DTYPE")) {
        if (!shelf::kernel::parse_rotg4_kv_cache_format(dtype, cfg.rotg4_kv_format))
            return shelf::Status::invalid_argument("invalid test KV format", __FILE__, __LINE__);
        cfg.kv_cache_dtype = shelf::kernel::KVCacheDType::ROTG4;
    }
    cfg.prefix_cache = prefix_cache;
    cfg.prefix_cache_checkpoints = 4u;
    cfg.prefix_cache_save_interval = 0u;
    if (resolved.has_rope_profile) cfg.rope_profile = resolved.rope_profile;
    return cfg;
}

}

int main() {
#if !defined(SHELF_HAS_KV_TIER) || !SHELF_HAS_KV_TIER
    std::printf("SKIP: SHELF_HAS_KV_TIER is OFF\n");
    return 77;
#else
    const char* model_dir_env = std::getenv("SHELF_MODEL_DIR_MOE");
    if (model_dir_env == nullptr || model_dir_env[0] == '\0') {
        model_dir_env = std::getenv("SHELF_MODEL_DIR");
    }
    if (model_dir_env == nullptr || model_dir_env[0] == '\0') {
        std::printf("SKIP: set SHELF_MODEL_DIR or SHELF_MODEL_DIR_MOE\n");
        return 77;
    }
    const std::string model_dir(model_dir_env);
    if (!std::filesystem::is_directory(model_dir)) {
        std::printf("SKIP: model dir does not exist: %s\n", model_dir.c_str());
        return 77;
    }

    const char* l3_root_env = std::getenv("SHELF_KV_TIER_E2E_DIR");
    const std::string l3_dir = (l3_root_env != nullptr && l3_root_env[0] != '\0')
        ? std::string(l3_root_env)
        : (std::string("/tmp/shelf_kv_tier_e2e_") +
           std::to_string(static_cast<long long>(::getpid())));
    std::error_code ec;
    // 誤って既存ディレクトリを消さないよう、マーカーのある専用ディレクトリのみ再利用する。
    const std::string marker = l3_dir + "/.shelf_kv_tier_e2e";
    if (std::filesystem::exists(l3_dir, ec) && !std::filesystem::is_empty(l3_dir, ec) &&
        !std::filesystem::exists(marker, ec)) {
        std::fprintf(stderr, "ERROR: SHELF_KV_TIER_E2E_DIR is non-empty and not a test dir: %s\n",
                     l3_dir.c_str());
        return 1;
    }
    std::filesystem::remove_all(l3_dir, ec);
    std::filesystem::create_directories(l3_dir, ec);
    { std::ofstream(marker) << "shelf kv-tier e2e scratch\n"; }

    constexpr uint32_t kSuffixTokens = kPageTokens;
    constexpr uint32_t kMaxNewTokens = 16u;
    constexpr uint32_t kExtraTokens = kSuffixTokens + kMaxNewTokens + 64u;
    uint32_t cached_prefix_tokens = 4080u;
    if (const char* tok_env = std::getenv("SHELF_KV_TIER_E2E_TOKENS")) {
        const unsigned long parsed = std::strtoul(tok_env, nullptr, 10);
        if (parsed >= 256ul && parsed <= UINT32_MAX - kExtraTokens && parsed % kPageTokens == 0u) {
            cached_prefix_tokens = static_cast<uint32_t>(parsed);
        }
    }
    const uint32_t total_prompt_tokens = cached_prefix_tokens + kSuffixTokens;
    const uint32_t max_seq_len = cached_prefix_tokens + kExtraTokens;
    uint32_t prefill_chunk = shelf::runtime::row_bucket_limit(shelf::runtime::RowBucket::R8192);
    while (prefill_chunk > kPageTokens && cached_prefix_tokens % prefill_chunk != 0u) {
        prefill_chunk -= kPageTokens;
    }
    std::printf("E2E_PREFILL chunk=%u prefix=%u suffix=%u\n",
                prefill_chunk, cached_prefix_tokens, kSuffixTokens);

    std::vector<int32_t> prompt(total_prompt_tokens);
    for (uint32_t i = 0; i < total_prompt_tokens; ++i) {
        prompt[i] = static_cast<int32_t>(1000u + ((i * 37u + (i / 16u) * 53u) % 20000u));
    }

    RunOutcome baseline;
    std::size_t kv_page_bytes = 0u;
    {
        auto cfg0_res = base_config(model_dir, max_seq_len, prefill_chunk, false);
        check(cfg0_res.ok(), "baseline_config_resolve");
        if (!cfg0_res.ok()) {
            std::fprintf(stderr, "resolve error: %s\n", cfg0_res.status().message().c_str());
            std::filesystem::remove_all(l3_dir, ec);
            return 1;
        }
        auto sess_res = ComputeSession::create(cfg0_res.value());
        check(sess_res.ok(), "baseline_session_create");
        if (!sess_res.ok()) {
            std::fprintf(stderr, "baseline create error: %s\n",
                         sess_res.status().message().c_str());
            std::filesystem::remove_all(l3_dir, ec);
            return 1;
        }
        std::unique_ptr<ComputeSession> sess = sess_res.release();
        const auto info = sess->model_info();
        kv_page_bytes = shelf::state::PagedKVPool::page_bytes(
            kPageTokens, static_cast<uint32_t>(info.attention_layers),
            static_cast<uint32_t>(info.num_key_value_heads),
            static_cast<uint32_t>(info.attention_head_dim),
            cfg0_res.value().kv_cache_dtype, cfg0_res.value().rotg4_kv_format);
        baseline = run_generation(*sess, prompt, kMaxNewTokens);
        check(baseline.ok && baseline.generated.size() == kMaxNewTokens &&
                  baseline.restored_tokens == 0u,
              "baseline_full_prefill_run");
        (void)sess->shutdown();
    }
    if (kv_page_bytes == 0u) kv_page_bytes = 320u * 1024u;

    KvTierAdapterConfig tier_cfg;
    tier_cfg.l3_dir = l3_dir;
    tier_cfg.page_size_bytes = kv_page_bytes;
    tier_cfg.l1_capacity_bytes = 64ull * 1024ull * 1024ull;
    tier_cfg.l2_capacity_bytes = 2048ull * 1024ull * 1024ull;
    tier_cfg.staging_pool_bytes = 512ull * 1024ull * 1024ull;
    tier_cfg.l3_capacity_bytes = 8ull * 1024ull * 1024ull * 1024ull;
    tier_cfg.l3_slab_size_bytes = 1024ull * 1024ull * 1024ull;
    tier_cfg.two_hit_admission = false;
    tier_cfg.enable_crc32 = true;
    tier_cfg.cleanup_l3_on_drop = true;

    auto tier_res = KvTierAdapter::create(tier_cfg, kPageTokens);
    check(tier_res.ok(), "shared_kv_tier_create");
    if (!tier_res.ok()) {
        std::filesystem::remove_all(l3_dir, ec);
        return 1;
    }
    std::shared_ptr<KvTierAdapter> shared_tier(tier_res.release());

    RunOutcome hot;
    {
        auto cfg1_res = base_config(model_dir, max_seq_len, prefill_chunk, true);
        if (!cfg1_res.ok()) {
            std::fprintf(stderr, "cfg1 resolve error: %s\n",
                         cfg1_res.status().message().c_str());
            (void)shared_tier->shutdown();
            std::filesystem::remove_all(l3_dir, ec);
            return 1;
        }
        ComputeConfig cfg1 = cfg1_res.release();
        cfg1.shared_kv_tier = shared_tier;
        auto sess1_res = ComputeSession::create(cfg1);
        check(sess1_res.ok(), "session1_create");
        if (!sess1_res.ok()) {
            std::fprintf(stderr, "session1 create error: %s\n",
                         sess1_res.status().message().c_str());
            (void)shared_tier->shutdown();
            std::filesystem::remove_all(l3_dir, ec);
            return 1;
        }
        std::unique_ptr<ComputeSession> sess1 = sess1_res.release();
        const RunOutcome warm = run_generation(*sess1, prompt, 1u);
        check(warm.ok && sess1->kv_tier_active(), "session1_save_and_offload");
        hot = run_generation(*sess1, prompt, kMaxNewTokens);
        const auto hot_stats = sess1->prefix_cache_stats();
        check(hot.ok && hot.restored_tokens == cached_prefix_tokens &&
                  hot_stats.restores == 1u && hot_stats.tier_restores == 0u, "l1_restore");
        check(matches_restore(baseline, hot), "l1_matches_uncached_logits_and_tokens");
        check(sess1->evict_hot_prefix_cache().ok(), "evict_before_l2_restore");
        auto before_l2 = shared_tier->stats();
        const auto ram = run_generation(*sess1, prompt, kMaxNewTokens);
        auto after_l2 = shared_tier->stats();
        check(ram.ok && ram.restored_tokens == cached_prefix_tokens &&
                  before_l2.ok() && after_l2.ok() &&
                  after_l2.value().l2_hits > before_l2.value().l2_hits &&
                  after_l2.value().l3_hits == before_l2.value().l3_hits, "l2_restore");
        check(matches_restore(hot, ram), "l2_matches_l1_logits_and_tokens");
        auto drained = sess1->drain_kv_tier_l2_to_l3();
        const uint32_t expected_pages = cached_prefix_tokens / kPageTokens;
        check(drained.ok() && drained.value() >= expected_pages + 1u,
              "session1_drain_l2_to_l3");
        auto st1 = shared_tier->stats();
        check(st1.ok() && st1.value().l2_entries == 0u &&
                  st1.value().l3_entries >= expected_pages + 1u &&
                  st1.value().l3_bytes_written > 0u,
              "session1_l3_persisted");
        check(sess1->shutdown().ok(), "session1_vram_destroyed");
    }

    RunOutcome restored;
    {
        auto cfg2_res = base_config(model_dir, max_seq_len, prefill_chunk, true);
        if (!cfg2_res.ok()) {
            std::fprintf(stderr, "cfg2 resolve error: %s\n",
                         cfg2_res.status().message().c_str());
            (void)shared_tier->shutdown();
            std::filesystem::remove_all(l3_dir, ec);
            return 1;
        }
        ComputeConfig cfg2 = cfg2_res.release();
        cfg2.shared_kv_tier = shared_tier;
        auto sess2_res = ComputeSession::create(cfg2);
        check(sess2_res.ok(), "session2_create_fresh_vram");
        if (!sess2_res.ok()) {
            std::fprintf(stderr, "session2 create error: %s\n",
                         sess2_res.status().message().c_str());
            (void)shared_tier->shutdown();
            std::filesystem::remove_all(l3_dir, ec);
            return 1;
        }
        std::unique_ptr<ComputeSession> sess2 = sess2_res.release();
        restored = run_generation(*sess2, prompt, kMaxNewTokens);
        const PrefixCacheStats pfx2 = sess2->prefix_cache_stats();
        auto st2 = shared_tier->stats();
        const uint32_t expected_pages = cached_prefix_tokens / kPageTokens;
        check(restored.ok && restored.restored_tokens == cached_prefix_tokens,
              "session2_restored_prefix_tokens");
        check(pfx2.tier_hits >= 1u && pfx2.tier_restores >= 1u,
              "session2_prefix_cache_tier_hit");
        check(st2.ok() && st2.value().l3_hits >= expected_pages + 1u &&
                  st2.value().l3_bytes_read > 0u && st2.value().crc_failures == 0u &&
                  st2.value().active_leases == 0u,
              "session2_l3_read_and_crc_zero_leases");
        check(matches_restore(hot, restored), "l3_matches_l1_logits_and_tokens");
        check(restored.generated == baseline.generated,
              "lossless_generated_tokens_100pct_match");

        const double speedup = restored.ttft_ms > 0.0
            ? (baseline.ttft_ms / restored.ttft_ms)
            : 0.0;
        std::printf("E2E_RESULT model=%s prompt_tokens=%u restored_tokens=%u "
                    "generated=%zu exact_match=%s\n",
                    model_dir.c_str(), total_prompt_tokens, restored.restored_tokens,
                    restored.generated.size(),
                    (restored.generated == baseline.generated) ? "100%" : "MISMATCH");
        std::printf("E2E_TIMING baseline_ttft_ms=%.3f baseline_prefill_ms=%.3f "
                    "restored_ttft_ms=%.3f restored_prefill_ms=%.3f ttft_speedup=%.2fx\n",
                    baseline.ttft_ms, baseline.prefill_ms, restored.ttft_ms,
                    restored.prefill_ms, speedup);
        if (st2.ok()) {
            std::printf("E2E_L3_STATS l3_hits=%llu l3_written_bytes=%llu "
                        "l3_read_bytes=%llu crc_failures=%llu active_leases=%llu\n",
                        static_cast<unsigned long long>(st2.value().l3_hits),
                        static_cast<unsigned long long>(st2.value().l3_bytes_written),
                        static_cast<unsigned long long>(st2.value().l3_bytes_read),
                        static_cast<unsigned long long>(st2.value().crc_failures),
                        static_cast<unsigned long long>(st2.value().active_leases));
        }
        (void)sess2->shutdown();
    }

    check(shared_tier->shutdown().ok(), "shared_tier_shutdown");
    shared_tier.reset();
    std::filesystem::remove_all(l3_dir, ec);

    std::printf("test_kv_tier_e2e: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
#endif
}
