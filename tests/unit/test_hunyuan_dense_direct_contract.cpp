#include <shelf/components/spec/speculative_budget.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/models/hunyuan_dense/model/decode_dispatch.h>
#include <shelf/models/hunyuan_dense/model/direct_forward.h>
#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/runtime/executor.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

void check_impl(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL:%d: %s\n", line, msg);
        std::exit(1);
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

}

int main() {
    shelf::hunyuan_dense::Config c;
    c.num_hidden_layers = 2;
    c.hidden_size = 2048;
    c.num_attention_heads = 16;
    c.num_key_value_heads = 4;
    c.head_dim = 128;
    c.intermediate_size = 6144;
    c.vocab_size = 120818;
    c.max_position_embeddings = 262144;
    c.rms_norm_eps = 1e-5;
    c.rope_theta = 10000.0;
    c.tie_word_embeddings = true;
    c.rope_scaling.type = "dynamic";
    c.rope_scaling.alpha = 1000.0;

    shelf::hunyuan_dense::ModelWeights w;
    w.layers.resize(2);
    auto shape = [](auto& m, std::uint32_t rows, std::uint32_t cols) {
        m.rows = rows;
        m.cols = cols;
        m.k_padded = cols;
    };
    shape(w.embed_tokens, 120818, 2048);
    shape(w.lm_head, 120832, 2048);
    w.lm_head.encoding = shelf::weights::MatrixEncoding::Exl3;
    w.lm_head.quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
    w.lm_head.exl3_ka = 6;
    for (auto& l : w.layers) {
        shape(l.q_proj, 2048, 2048);
        shape(l.k_proj, 512, 2048);
        shape(l.v_proj, 512, 2048);
        shape(l.o_proj, 2048, 2048);
        shape(l.gate_proj, 6144, 2048);
        shape(l.up_proj, 6144, 2048);
        shape(l.down_proj, 2048, 6144);
        for (auto* m : {&l.q_proj, &l.k_proj, &l.v_proj, &l.o_proj,
                        &l.gate_proj, &l.up_proj, &l.down_proj}) {
            m->encoding = shelf::weights::MatrixEncoding::Exl3;
            m->quant_spec = shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
            m->exl3_ka = 4;
        }
    }

    auto direct = shelf::hunyuan_dense::build_direct_forward(c, w, 16u, 16u);
    CHECK(direct.ok());
    CHECK(direct.value().hooks.active());
    CHECK(direct.value().hooks.plan_spec.logits_width == 120832u);
    CHECK(direct.value().hooks.plan_spec.external_output_count == 4u);
    CHECK(direct.value().hooks.plan_spec.needs_exl3_workspace);
    CHECK(direct.value().parameters.size() == 9u);
    for (const auto& ws : direct.value().weights) {
        CHECK(!ws.has_exl3_linear_dense2b());
    }

    shelf::runtime::ExecutorConfig ecfg;
    ecfg.max_batch_rows = 16u;
    ecfg.max_scheduled_requests = 1u;
    ecfg.max_scheduled_output_rows = 16u;
    shelf::weights::Exl3LinearShape exl3;
    auto def = shelf::hunyuan_dense::build_model_definition(c, w, ecfg, exl3);
    CHECK(def.ok());
    CHECK(def.value().config.direct_forward.active());
    CHECK(def.value().config.custom_decode.whole_program_dispatch != nullptr);

    auto plan = shelf::runtime::plan_executor(def.release(), 2u);
    CHECK(plan.ok());
    CHECK(plan.value().direct_only);
    CHECK(plan.value().logits_width == 120832u);
    CHECK(plan.value().rope_table_count == 1u);
    CHECK(plan.value().direct_needs_exl3_workspace);

    const std::array<std::uint32_t, 1> taps{0u};
    auto tapped = shelf::hunyuan_dense::build_direct_forward(c, w, 16u, 16u, taps);
    CHECK(tapped.ok());
    CHECK(tapped.value().hooks.plan_spec.external_output_count == 5u);

    const std::array<std::uint32_t, 1> oob_taps{2u};
    CHECK(!shelf::hunyuan_dense::build_direct_forward(c, w, 16u, 16u, oob_taps).ok());

    const std::array<std::uint32_t, 2> dup_taps{0u, 0u};
    CHECK(!shelf::hunyuan_dense::build_direct_forward(c, w, 16u, 16u, dup_taps).ok());

    shelf::runtime::ExecutorConfig tap_cfg{};
    tap_cfg.max_batch_rows = 16u;
    tap_cfg.max_scheduled_requests = 1u;
    tap_cfg.max_scheduled_output_rows = 16u;
    tap_cfg.target_hidden_taps[0] = 0u;
    tap_cfg.target_hidden_tap_count = 1u;
    auto tap_def = shelf::hunyuan_dense::build_model_definition(c, w, tap_cfg, exl3);
    CHECK(tap_def.ok());
    CHECK(tap_def.value().config.direct_forward.plan_spec.external_output_count == 5u);
    CHECK(!tap_def.value().config.custom_decode.require_zero_target_taps);
    CHECK(tap_def.value().config.custom_decode.verify_batch_row_budget != nullptr);
    CHECK(tap_def.value().config.custom_decode.dflash2_adaptive_profile != nullptr);

    const auto budget_fn = tap_def.value().config.custom_decode.verify_batch_row_budget;
    const std::uint32_t bf16_budget =
        budget_fn(static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::BF16));
    const std::uint32_t fp8_budget =
        budget_fn(static_cast<std::uint32_t>(shelf::kernel::KVCacheDType::FP8_E4M3));
    CHECK(bf16_budget == 32u);
    CHECK(fp8_budget == 32u);
    CHECK(!shelf::runtime::spec_auto_ar_fallback_triggered(
        10u, bf16_budget, shelf::runtime::SpecEngineKind::DFlash2));
    CHECK(shelf::runtime::spec_auto_ar_fallback_triggered(
        11u, bf16_budget, shelf::runtime::SpecEngineKind::DFlash2));

    auto tap_plan = shelf::runtime::plan_executor(tap_def.release(), 2u);
    CHECK(tap_plan.ok());

    shelf::runtime::ExecutorConfig bad_tap_cfg{};
    bad_tap_cfg.max_batch_rows = 16u;
    bad_tap_cfg.max_scheduled_requests = 1u;
    bad_tap_cfg.max_scheduled_output_rows = 16u;
    bad_tap_cfg.target_hidden_tap_count =
        static_cast<std::uint32_t>(bad_tap_cfg.target_hidden_taps.size()) + 1u;
    CHECK(!shelf::hunyuan_dense::build_model_definition(c, w, bad_tap_cfg, exl3).ok());

    shelf::execution::HostExecutionContext gctx{};
    gctx.role = shelf::runtime::ExecutionRole::Verify;
    gctx.actual_rows = 128u;
    gctx.num_requests = 16u;
    gctx.num_verify_requests = 16u;
    CHECK(shelf::hunyuan_dense::hunyuan_decode_graph_eligible(gctx));
    gctx.actual_rows = 129u;
    CHECK(!shelf::hunyuan_dense::hunyuan_decode_graph_eligible(gctx));

    gctx.role = shelf::runtime::ExecutionRole::Decode;
    gctx.actual_rows = 2048u;
    gctx.num_requests = 2048u;
    gctx.num_decode_requests = 2048u;
    gctx.num_verify_requests = 0u;
    CHECK(shelf::hunyuan_dense::hunyuan_decode_graph_eligible(gctx));
    gctx.actual_rows = 2049u;
    gctx.num_requests = 2049u;
    gctx.num_decode_requests = 2049u;
    CHECK(!shelf::hunyuan_dense::hunyuan_decode_graph_eligible(gctx));

    std::printf("test_hunyuan_dense_direct_contract: PASS\n");
    return 0;
}
