#pragma once

#include <shelf/core/memory/types.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

// MoE combine: folds a token's top_k expert outputs back into one row.
//
// Accumulation order contract (MoE combine): a token's slots are added
// in expert index ascending order, which is group row ascending order because the group
// table is built expert ascending. The kernel therefore sorts each token's slot rows and
// accumulates in f32, rounding to bf16 once.
//
// When shared_output is non-null, shared_output[row] * shared_gate_weight[row *
// shared_gate_row_stride] is added last, after the routed sum. shared_gate_weight normally
// holds the already activated gate (the existing bf16 -> f32 sigmoid elementwise kernel
// produces it); gate_sigmoid applies the sigmoid here instead, for the fused
// SIGMOID -> MOE_COMBINE pair. The gate is one column per token, but the plane it lives in
// is a padded row-major value like every other one, so its row stride is passed: reading it
// packed would use another row's bytes for every token after the first.
hipError_t launch_moe_combine(
    shelf::bf16_t* output,
    const shelf::bf16_t* expert_output,
    const float* sel_weight,
    const int32_t* slot_row_of,
    const shelf::bf16_t* shared_output,
    const float* shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t expert_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    bool include_experts,
    hipStream_t stream,
    bool gate_sigmoid = false, const float* cold = nullptr,
    const int32_t* ids = nullptr, const int32_t* slots = nullptr,
    bool gate_bf16 = false, shelf::bf16_t* peer_output = nullptr);

inline hipError_t launch_moe_combine(
    shelf::bf16_t* output,
    const shelf::bf16_t* expert_output,
    const float* sel_weight,
    const int32_t* slot_row_of,
    const shelf::bf16_t* shared_output,
    const float* shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t expert_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    hipStream_t stream) {
    return launch_moe_combine(output, expert_output, sel_weight, slot_row_of,
                              shared_output, shared_gate_weight, rows, top_k, features,
                              expert_row_stride, shared_row_stride, shared_gate_row_stride,
                              true, stream);
}

struct MoeCombineHyperApplyArgs {
    const shelf::bf16_t* expert_output = nullptr;
    const shelf::bf16_t* packed_bf16 = nullptr;
    const float* packed_weight = nullptr;
    const uint32_t* tok_count = nullptr;
    const float* sel_weight = nullptr;
    const int32_t* slot_row_of = nullptr;
    const shelf::bf16_t* shared_output = nullptr;
    const void* shared_gate_weight = nullptr;
    const shelf::bf16_t* raw = nullptr;
    const shelf::bf16_t* injection = nullptr;
    const shelf::bf16_t* norm_weight = nullptr;
    shelf::bf16_t* apply_output = nullptr;
    shelf::bf16_t* norm_output = nullptr;
    uint32_t rows = 0u;
    uint32_t top_k = 0u;
    uint32_t hc = 0u;
    uint32_t hidden = 0u;
    uint32_t expert_row_stride = 0u;
    uint32_t packed_row_stride = 0u;
    uint32_t shared_row_stride = 0u;
    uint32_t shared_gate_row_stride = 0u;
    uint32_t raw_stride = 0u;
    uint32_t injection_stride = 0u;
    uint32_t apply_output_stride = 0u;
    uint32_t norm_output_stride = 0u;
    float eps = 1e-6f;
    bool include_experts = true;
    bool gate_sigmoid = false;
    bool gate_bf16 = false;
    bool with_rmsnorm = false;
    void* quant_codes = nullptr;
    float* quant_scales = nullptr;
    uint32_t quant_codes_stride = 0u;
    uint32_t quant_scales_stride = 0u;
    const shelf::bf16_t* inject_weight = nullptr;
    shelf::bf16_t* inject_output = nullptr;
    uint32_t inject_output_stride = 0u;
    uint32_t inject_apply_sigmoid = 0u;
    float inject_scale = 1.0f;
    float inject_inv_hc = 0.25f;
};

hipError_t launch_moe_combine_from_packed(
    shelf::bf16_t* output,
    const shelf::bf16_t* packed_bf16,
    const float* packed_weight,
    const uint32_t* tok_count,
    const shelf::bf16_t* shared_output,
    const void* shared_gate_weight,
    uint32_t rows,
    uint32_t top_k,
    uint32_t features,
    uint32_t output_row_stride,
    uint32_t packed_row_stride,
    uint32_t shared_row_stride,
    uint32_t shared_gate_row_stride,
    hipStream_t stream,
    bool gate_sigmoid = false,
    bool gate_bf16 = false,
    shelf::bf16_t* peer_output = nullptr);

bool moe_combine_hyper_apply_eligible(const MoeCombineHyperApplyArgs& args) noexcept;

hipError_t launch_moe_combine_hyper_apply(
    const MoeCombineHyperApplyArgs& args,
    hipStream_t stream);

}  // namespace shelf::kernel
