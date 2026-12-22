#include <shelf/models/hunyuan_dense/model/decode_dispatch.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/models/hunyuan_dense/kernels/decode.h>
#include <shelf/runtime/dflash2/dflash2_adaptive_state.h>

namespace shelf::hunyuan_dense {
namespace {

constexpr uint32_t kHunyuanVerifyMkMaxRows = kernel::kHunyuanVerifyMaxRows;

}

bool hunyuan_decode_graph_eligible(const execution::HostExecutionContext& ctx) {
    if (ctx.tp_active || ctx.value_trace || ctx.layer_override_count != 0u ||
        ctx.rope_positions || ctx.spec.tree_anc_offsets ||
        ctx.spec.tree_anc_positions || ctx.spec.tree_committed_end ||
        ctx.spec.tree_committed_end_rows || ctx.spec.tree_row_parent) {
        return false;
    }
    if (ctx.role == runtime::ExecutionRole::Decode) {
        return ctx.actual_rows >= 1u && ctx.actual_rows <= 2048u &&
               ctx.num_requests == ctx.actual_rows &&
               ctx.num_decode_requests == ctx.actual_rows &&
               ctx.num_prefill_requests == 0u && ctx.num_verify_requests == 0u;
    }
    if (ctx.role == runtime::ExecutionRole::Verify) {
        return ctx.actual_rows >= 1u && ctx.actual_rows <= kHunyuanVerifyMkMaxRows &&
               ctx.num_requests > 0u && ctx.num_prefill_requests == 0u &&
               ctx.num_verify_requests > 0u &&
               ctx.num_decode_requests + ctx.num_verify_requests == ctx.num_requests;
    }
    return false;
}

uint32_t hunyuan_verify_batch_row_budget(uint32_t kv_dtype) noexcept {
    const bool bf16 = kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::BF16);
    const bool fp8 = kv_dtype == static_cast<uint32_t>(kernel::KVCacheDType::FP8_E4M3);
    return (bf16 || fp8) ? 32u : 0u;
}

const runtime::DFlash2AdaptiveCostProfile* hunyuan_dflash2_adaptive_profile() noexcept {
    static constexpr runtime::DFlash2AdaptiveCostProfile kProfile{
        7u,
        7u,
        5u,
        3u,
        {
            {1.0, 3.05, 4.10, 0.04},
            {2.0, 3.50, 4.30, 0.06},
            {4.0, 4.01, 4.80, 0.22},
            {8.0, 4.90, 5.10, 0.48},
            {16.0, 6.55, 6.10, 0.85},
        },
    };
    return &kProfile;
}

}
