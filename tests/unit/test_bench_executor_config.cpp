#include "bench_executor_config.h"

#include <shelf/models/qwen4/model/state_pool_layouts.h>

#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>

namespace {

int g_failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::printf("FAIL %s\n", name);
        ++g_failures;
    }
}

shelf::runtime::EffectiveRopeProfile make_test_rope_profile() {
    shelf::runtime::EffectiveRopeProfile profile;
    profile.theta = 10000000.0;
    profile.rotary_dim = 64u;
    profile.type = shelf::runtime::EffectiveRopeProfile::Type::Yarn;
    profile.factor = 2.0;
    profile.attention_factor = 1.1;
    profile.original_max_position_embeddings = 32768u;
    return profile;
}

shelf::qwen4::Qwen4TextConfig make_qsa_text_config() {
    shelf::qwen4::Qwen4TextConfig cfg;
    cfg.num_hidden_layers = 4u;
    cfg.hidden_size = 2048u;
    cfg.hc_count = 4u;
    cfg.full_attention_interval = 4u;
    cfg.indexer.n_heads = 1u;
    cfg.indexer.kv_heads = 1u;
    cfg.indexer.head_dim = 128u;
    cfg.indexer.budget = 2048u;
    cfg.indexer.compress_ratio = 64u;
    return cfg;
}

void test_quality_executor_config_long_context() {
    const std::optional<shelf::runtime::EffectiveRopeProfile> rope = make_test_rope_profile();
    const shelf::qwen4::Qwen4TextConfig qsa_cfg = make_qsa_text_config();
    const uint32_t seq_lens[] = {513u, 1555u, 8192u, 16384u};
    for (uint32_t req_len : seq_lens) {
        const auto cfg = shelf::bench::make_quality_executor_config(
            256u, 1u, req_len, true, rope);
        check(cfg.max_context_tokens == req_len, "quality max_context_tokens equals required_seq_len");
        check(cfg.max_batch_rows == 256u, "quality max_batch_rows matches prefill_chunk");
        check(cfg.max_scheduled_requests == 1u, "quality max_scheduled_requests matches batch_size");
        check(cfg.max_scheduled_output_rows == 256u, "quality dump_prefill output rows match max_batch_rows");
        check(cfg.rope_profile.factor == 2.0, "quality propagates rope_profile factor");
        check(cfg.rope_profile.attention_factor == 1.1, "quality propagates rope_profile attention_factor");

        const auto layouts = shelf::qwen4::qwen4_state_pool_layouts(qsa_cfg, cfg.max_context_tokens);
        check(layouts.uses_qsa, "qsa layout enabled");
        const uint64_t covered_tokens =
            static_cast<uint64_t>(layouts.qsa.max_blocks) * layouts.qsa.compress_ratio;
        check(covered_tokens >= req_len, "qsa max_blocks covers required_seq_len");
    }

    const std::optional<shelf::runtime::EffectiveRopeProfile> no_rope;
    const auto cfg_no_dump = shelf::bench::make_quality_executor_config(
        1u, 1u, 8192u, false, no_rope);
    check(cfg_no_dump.max_batch_rows == 2u, "quality clamps min max_batch_rows to 2");
    check(cfg_no_dump.max_scheduled_output_rows == 1u, "quality non-dump output rows match batch_size");
    check(cfg_no_dump.max_context_tokens == 8192u, "quality non-dump sets max_context_tokens");

    const auto cfg_batched = shelf::bench::make_quality_executor_config(
        4u, 16u, 16384u, false, no_rope);
    check(cfg_batched.max_batch_rows == 16u, "quality respects batch_size > prefill_chunk");
    check(cfg_batched.max_scheduled_requests == 16u, "quality batched requests");
    check(cfg_batched.max_scheduled_output_rows == 16u, "quality batched output rows");
    check(cfg_batched.max_context_tokens == 16384u, "quality batched max_context_tokens");
}

void test_batch_executor_config_long_context() {
    const std::optional<shelf::runtime::EffectiveRopeProfile> rope = make_test_rope_profile();
    const uint32_t seq_lens[] = {536u, 8192u, 16384u};
    for (uint32_t seq_len : seq_lens) {
        const auto result = shelf::bench::make_batch_executor_config(512u, seq_len - 24u, 8u, 8u, rope);
        check(result.ok(), "batch dimensions accepted");
        if (!result.ok()) continue;
        const auto& cfg = result.value();
        check(cfg.max_context_tokens == seq_len, "batch max_context_tokens equals seq_len");
        check(cfg.max_batch_rows == 512u, "batch max_batch_rows");
        check(cfg.max_scheduled_requests == 1u, "batch max_scheduled_requests");
        check(cfg.rope_profile.factor == 2.0, "batch propagates rope_profile");
    }
    const auto at_cap = shelf::bench::make_batch_executor_config(512u, 65520u, 8u, 8u, rope);
    check(at_cap.ok() && at_cap.value().max_context_tokens == 65544u,
          "batch allows the full RoPE limit plus allocation headroom");
    check(!shelf::bench::make_batch_executor_config(512u, 65521u, 8u, 8u, rope).ok(),
          "batch rejects a request exceeding the RoPE limit");
    check(!shelf::bench::make_batch_executor_config(512u, 1u << 30, 1u << 30, 0u, std::nullopt).ok(),
          "batch rejects a sequence outside the signed position range");
}

void test_pp_and_tg_executor_config_long_context() {
    const std::optional<shelf::runtime::EffectiveRopeProfile> rope = make_test_rope_profile();
    const auto pp_cfg = shelf::bench::make_pp_executor_config(
        4096u, 16384u, shelf::runtime::DecodeBackend::Hip, rope);
    check(pp_cfg.max_context_tokens == 16384u, "pp max_context_tokens");
    check(pp_cfg.max_batch_rows == 4096u, "pp max_batch_rows");
    check(pp_cfg.max_scheduled_requests == 1u, "pp max_scheduled_requests");
    check(pp_cfg.rope_profile.factor == 2.0, "pp propagates rope_profile");

    const auto tg_result = shelf::bench::make_tg_executor_config(
        2048u, 128u, 16u, 16239u, shelf::runtime::DecodeBackend::Hip, rope);
    check(tg_result.ok(), "tg dimensions accepted");
    if (!tg_result.ok()) return;
    const auto& tg_cfg = tg_result.value();
    check(tg_cfg.max_context_tokens == 16384u, "tg max_context_tokens");
    check(tg_cfg.max_batch_rows == 2048u, "tg max_batch_rows");
    check(tg_cfg.max_scheduled_requests == 1u, "tg max_scheduled_requests");
    check(tg_cfg.rope_profile.factor == 2.0, "tg propagates rope_profile");

    const auto tg_small_chunk = shelf::bench::make_tg_executor_config(
        64u, 128u, 16u, 8047u, shelf::runtime::DecodeBackend::Hip, std::nullopt);
    check(tg_small_chunk.ok() && tg_small_chunk.value().max_batch_rows == 160u, "tg max_batch_rows expands for tokens+warmup+16");
    check(tg_small_chunk.ok() && tg_small_chunk.value().max_context_tokens == 8192u, "tg small chunk max_context_tokens");
    constexpr uint32_t limit = std::numeric_limits<int32_t>::max();
    const auto backend = shelf::runtime::DecodeBackend::Hip;
    check(!shelf::bench::make_tg_executor_config(1u, limit, limit, 1u, backend, std::nullopt).ok(),
          "tg rejects overflowing decode rows and context");
    check(!shelf::bench::make_tg_executor_config(1u, limit - 15u, 0u, 0u, backend, std::nullopt).ok(),
          "tg checks row headroom separately from context");
    check(!shelf::bench::make_tg_executor_config(1u, 16u, 0u, limit, backend, std::nullopt).ok(),
          "tg checks context separately from row headroom");
}

}

int main() {
    test_quality_executor_config_long_context();
    test_batch_executor_config_long_context();
    test_pp_and_tg_executor_config_long_context();
    if (g_failures != 0) {
        std::printf("bench executor config failures: %d\n", g_failures);
        return 1;
    }
    std::printf("bench executor config contract ok\n");
    return 0;
}
