#include <shelf/components/spec/speculative_budget.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/qwen35/model/megakernel_dispatch.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/weights/model_weights.h>

#include <cstdio>
#include <cstdlib>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL %s\n", msg);
        ++g_failures;
    }
}

void test_budget_and_ar_fallback() {
    using shelf::kernel::KVCacheDType;
    namespace rt = shelf::runtime;
    namespace ex = shelf::execution;

    unsetenv("SHELF_QWEN35_MEGAKERNEL");

    const uint32_t b_rotg4 = shelf::qwen35::qwen35_dense_verify_batch_row_budget(
        static_cast<uint32_t>(KVCacheDType::ROTG4));
    const uint32_t b_fp8 = shelf::qwen35::qwen35_dense_verify_batch_row_budget(
        static_cast<uint32_t>(KVCacheDType::FP8_E4M3));
    const uint32_t b_bf16 = shelf::qwen35::qwen35_dense_verify_batch_row_budget(
        static_cast<uint32_t>(KVCacheDType::BF16));
    check(b_rotg4 == 45u, "qwen35 verify budget is 45 for ROTG4");
    check(b_fp8 == 45u, "qwen35 verify budget is 45 for FP8");
    check(b_bf16 == 45u, "qwen35 verify budget is 45 for BF16");

    check(rt::default_dflash2_auto_verify_budget(b_rotg4, 2048u) == 45u,
          "dflash2 auto budget honors qwen35 hook");
    check(rt::default_dflash2_auto_verify_budget(b_rotg4, 12u) == 12u,
          "dflash2 auto budget clamps to max_batch_rows");
    check(!rt::spec_auto_ar_fallback_triggered(15u, b_rotg4, rt::SpecEngineKind::DFlash2),
          "dflash2 c=15 stays speculative");
    check(rt::spec_auto_ar_fallback_triggered(16u, b_rotg4, rt::SpecEngineKind::DFlash2),
          "dflash2 c=16 triggers auto AR fallback");
    check(rt::default_mtp_auto_verify_budget(b_rotg4, 1u, false) == 45u,
          "mtp auto budget honors qwen35 45-row hook");
    check(!rt::spec_auto_ar_fallback_triggered(22u, b_rotg4, rt::SpecEngineKind::Mtp),
          "mtp c=22 stays speculative");
    check(rt::spec_auto_ar_fallback_triggered(23u, b_rotg4, rt::SpecEngineKind::Mtp),
          "mtp c=23 triggers auto AR fallback");

    {
        ex::ScopedKernelModeOverride force_correctness(ex::KernelMode::Correctness);
        check(shelf::qwen35::qwen35_dense_verify_batch_row_budget(
                  static_cast<uint32_t>(KVCacheDType::ROTG4)) == 0u,
              "Correctness kernel mode disables verify budget");
    }

    setenv("SHELF_QWEN35_MEGAKERNEL", "0", 1);
    check(shelf::qwen35::qwen35_dense_verify_batch_row_budget(
              static_cast<uint32_t>(KVCacheDType::ROTG4)) == 0u,
          "SHELF_QWEN35_MEGAKERNEL=0 disables verify budget");
    unsetenv("SHELF_QWEN35_MEGAKERNEL");
}

void test_eligibility_guards() {
    namespace rt = shelf::runtime;
    namespace ex = shelf::execution;
    using shelf::kernel::KVCacheDType;

    unsetenv("SHELF_QWEN35_MEGAKERNEL");

    ex::HostExecutionContext ctx{};
    ctx.role = rt::ExecutionRole::Decode;
    ctx.actual_rows = 1u;
    ctx.num_requests = 1u;
    ctx.num_decode_requests = 1u;
    ctx.tp_size = 1u;
    ctx.model_state.kv_dtype = static_cast<uint32_t>(KVCacheDType::ROTG4);

    ctx.tp_size = 2u;
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx), "tp_size=2 rejected");
    ctx.tp_size = 1u;
    ctx.tp_active = true;
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx), "tp_active rejected");
    ctx.tp_active = false;

    ctx.prefix_capture_count = 1u;
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx), "prefix_capture_count rejected");
    ctx.prefix_capture_count = 0u;

    ctx.value_trace = reinterpret_cast<ex::ValueTraceSink*>(0x1);
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx), "value_trace rejected");
    ctx.value_trace = nullptr;

    ctx.mm_embed_count = 1u;
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx), "mm_embed_count rejected");
    ctx.mm_embed_count = 0u;

    ctx.actual_rows = 65u;
    ctx.num_requests = 65u;
    ctx.num_decode_requests = 65u;
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx), "M=65 Decode rejected");

    ctx.role = rt::ExecutionRole::Verify;
    ctx.actual_rows = 65u;
    ctx.num_requests = 1u;
    ctx.num_decode_requests = 0u;
    ctx.num_verify_requests = 1u;
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx), "M=65 Verify rejected");

    ctx.actual_rows = 8u;
    ctx.spec.max_visible_tokens = 2048u;
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx),
          "longctx Verify >= 2048 falls back to WMMA");
    ctx.role = rt::ExecutionRole::Decode;
    ctx.actual_rows = 4u;
    ctx.num_requests = 4u;
    ctx.num_decode_requests = 4u;
    ctx.num_verify_requests = 0u;
    check(!shelf::qwen35::qwen35_dense_megakernel_eligible(ctx),
          "longctx multi-row Decode >= 2048 falls back to WMMA");
}

shelf::weights::MatrixWeight make_fp8_meta(uint32_t rows, uint32_t cols, bool preshuffled,
                                           uint32_t wsg) {
    shelf::weights::MatrixWeight w;
    w.encoding = shelf::weights::MatrixEncoding::Fp8Finegrained;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 1u;
    w.preshuffled = preshuffled;
    w.weight_scale_group = wsg;
    w.storage_scale_stride_bytes = (cols / wsg) * static_cast<uint32_t>(sizeof(float));
    return w;
}

shelf::weights::MatrixWeight make_bf16_meta(uint32_t rows, uint32_t cols) {
    shelf::weights::MatrixWeight w;
    w.encoding = shelf::weights::MatrixEncoding::Bf16;
    w.rows = rows;
    w.cols = cols;
    w.k_padded = cols;
    w.experts = 1u;
    return w;
}

void test_fp8_capability_checks() {
    shelf::qwen35::Qwen35TextConfig cfg;
    cfg.declared_model_type = "qwen3_5";
    cfg.declared_text_model_type = "qwen3_5";
    cfg.vocab_size = 248320u;
    cfg.hidden_size = 4096u;
    cfg.ffn.intermediate_size = 12288u;
    cfg.num_hidden_layers = 4u;
    cfg.full_attention_interval = 4u;
    cfg.linear_num_key_heads = 16u;
    cfg.linear_num_value_heads = 32u;
    cfg.linear_key_head_dim = 128u;
    cfg.linear_value_head_dim = 128u;
    cfg.linear_conv_kernel_dim = 4u;
    cfg.num_attention_heads = 16u;
    cfg.num_key_value_heads = 4u;
    cfg.attention_head_dim = 256u;
    cfg.partial_rotary_factor = 0.25f;
    cfg.layer_types = {0, 0, 0, 1};

    auto make_weights = [&](bool preshuffled, uint32_t wsg) {
        shelf::qwen35::Qwen35ModelWeights w;
        w.embed_tokens = make_bf16_meta(248320u, 4096u);
        w.lm_head = make_bf16_meta(248320u, 4096u);
        w.lm_head.encoding = shelf::weights::MatrixEncoding::Int8W32;
        w.lm_head_tied = false;
        w.layers.resize(4u);
        for (uint32_t li = 0u; li < 4u; ++li) {
            auto& lw = w.layers[li];
            lw.is_gdn = (cfg.layer_types[li] == 0);
            if (lw.is_gdn) {
                lw.attn_in_proj_qkv = make_fp8_meta(8192u, 4096u, preshuffled, wsg);
                lw.attn_in_proj_z = make_fp8_meta(4096u, 4096u, preshuffled, wsg);
                lw.attn_in_proj_b = make_bf16_meta(32u, 4096u);
                lw.attn_in_proj_a = make_bf16_meta(32u, 4096u);
                lw.attn_out_proj = make_fp8_meta(4096u, 4096u, preshuffled, wsg);
            } else {
                lw.attn_q_proj = make_fp8_meta(8192u, 4096u, preshuffled, wsg);
                lw.attn_k_proj = make_fp8_meta(1024u, 4096u, preshuffled, wsg);
                lw.attn_v_proj = make_fp8_meta(1024u, 4096u, preshuffled, wsg);
                lw.attn_o_proj = make_fp8_meta(4096u, 4096u, preshuffled, wsg);
            }
            lw.ffn.gate = make_fp8_meta(12288u, 4096u, preshuffled, wsg);
            lw.ffn.up = make_fp8_meta(12288u, 4096u, preshuffled, wsg);
            lw.ffn.down = make_fp8_meta(4096u, 12288u, preshuffled, wsg);
        }
        return w;
    };

    const auto ok128 = make_weights(true, 128u);
    check(shelf::qwen35::qwen35_dense_megakernel_capable(cfg, ok128),
          "FP8 block128 preshuffled qwen35 9B geometry is MK capable");

    const auto ok64 = make_weights(true, 64u);
    check(shelf::qwen35::qwen35_dense_megakernel_capable(cfg, ok64),
          "FP8 block64 preshuffled qwen35 9B geometry is MK capable");

    const auto unshuffled = make_weights(false, 128u);
    check(!shelf::qwen35::qwen35_dense_megakernel_capable(cfg, unshuffled),
          "unshuffled FP8 weight rejected by MK capable check");

    const auto bad_wsg = make_weights(true, 32u);
    check(!shelf::qwen35::qwen35_dense_megakernel_capable(cfg, bad_wsg),
          "unsupported FP8 scale group rejected by MK capable check");

    auto bad_kpad = make_weights(true, 128u);
    bad_kpad.layers[0].ffn.gate.k_padded = 4224u;
    check(!shelf::qwen35::qwen35_dense_megakernel_capable(cfg, bad_kpad),
          "padded k != cols FP8 weight rejected by MK capable check");

    auto bad_ab = make_weights(true, 128u);
    bad_ab.layers[0].attn_in_proj_a = make_fp8_meta(32u, 4096u, true, 128u);
    check(!shelf::qwen35::qwen35_dense_megakernel_capable(cfg, bad_ab),
          "non-BF16 in_proj_a rejected by MK capable check");
}

}

int main() {
    test_budget_and_ar_fallback();
    test_eligibility_guards();
    test_fp8_capability_checks();
    return g_failures ? 1 : 0;
}
