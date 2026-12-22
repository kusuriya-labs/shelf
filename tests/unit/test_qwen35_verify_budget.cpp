#include <shelf/components/spec/speculative_budget.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/qwen35/model/megakernel_dispatch.h>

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

}

int main() {
    test_budget_and_ar_fallback();
    test_eligibility_guards();
    return g_failures ? 1 : 0;
}
