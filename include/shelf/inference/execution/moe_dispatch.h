#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/hyper_connection_dispatch.h>
#include <shelf/kernels/fused/moe/plan_arrays.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/execution/moe_plan_scratch.h>
#include <shelf/runtime/execution/weight_table.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace shelf::execution {

inline constexpr bool moe_b1_opt_enabled() noexcept { return true; }

inline constexpr bool moe_persistent_enabled() noexcept { return true; }

inline uint32_t moe_avg_expert_rows(uint32_t tokens, uint32_t top_k,
                                    uint32_t experts) noexcept {
    if (experts == 0u) return 0u;
    return static_cast<uint32_t>((static_cast<uint64_t>(tokens) * top_k) / experts);
}

struct HostExecutionContext;

// The plan arrays of one routing round, read out of the program workspace range the binding
// names. Types are the kernel parameters' types, so a consumer cannot mix an int32 array
// with a uint32 one.
using ::shelf::kernel::MoePlanArrays;

// The scratch arrays plus the capacity this call actually carries. The capacity comes from
// the binding's layout geometry and the batch's real token count, so a small batch never
// walks the row bucket's full capacity.
struct MoePlanView {
    MoePlanArrays arrays{};
    uint32_t tokens = 0;
    uint32_t experts = 0;
    uint32_t top_k = 0;
    uint32_t group_capacity = 0;
    uint32_t row_capacity = 0;
};

// The INT8 activation plane a grouped EXL3 dispatch rotates into, when the row budget and
// workspace allow it.
struct MoeAuxStream;
Status shutdown_moe_aux_streams(MoeAuxStream& aux);
hipError_t make_gpu_weight_slot_for_launch(
    const ::shelf::runtime::WeightSlot& source, ::shelf::runtime::WeightSlot& destination);

::shelf::Result<MoePlanView> make_direct_moe_plan(
    uint8_t* scratch_base,
    uint64_t scratch_bytes,
    uint32_t max_tokens,
    uint32_t actual_tokens,
    uint32_t experts,
    uint32_t top_k);

Status direct_moe_plan(
    const float* router_logits,
    uint32_t logits_row_stride,
    const MoePlanView& plan,
    const int32_t* expert_slot_map,
    uint32_t* route_freq,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_moe_routed_ffn(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    const MoePlanView& plan,
    const ::shelf::runtime::WeightSlot& w_gate,
    const ::shelf::runtime::WeightSlot& w_up,
    const ::shelf::runtime::WeightSlot& w_down,
    const ::shelf::runtime::WeightSlot* w_gate_host,
    const ::shelf::runtime::WeightSlot* w_up_host,
    const ::shelf::runtime::WeightSlot* w_down_host,
    ::shelf::bf16_t* expert_out,
    uint32_t expert_out_row_stride,
    uint64_t expert_out_bytes,
    uint8_t* scratch_base,
    uint64_t scratch_bytes,
    bool allow_down_pack,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_moe_combine(
    const MoePlanView& plan,
    const ::shelf::bf16_t* expert_out,
    uint32_t expert_out_stride,
    bool include_experts,
    const ::shelf::bf16_t* shared_out,
    uint32_t shared_out_stride,
    const void* gate_ptr,
    uint32_t gate_stride,
    bool include_shared,
    bool gate_sigmoid,
    bool gate_bf16,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t features,
    HostExecutionContext& ctx,
    hipStream_t stream,
    uint32_t output_slot = UINT32_MAX);

Result<DirectHyperApplyMixStage> direct_moe_combine_hyper_apply_fused(
    const MoePlanView& plan,
    const ::shelf::bf16_t* expert_out,
    uint32_t expert_out_stride,
    bool include_experts,
    const ::shelf::bf16_t* shared_out,
    uint32_t shared_out_stride,
    const void* gate_ptr,
    uint32_t gate_stride,
    bool include_shared,
    bool gate_sigmoid,
    bool gate_bf16,
    const ::shelf::bf16_t* raw,
    uint32_t raw_stride,
    const ::shelf::bf16_t* prev_injection,
    uint32_t prev_injection_stride,
    ::shelf::bf16_t* apply_out,
    uint32_t apply_out_stride,
    ::shelf::bf16_t* norm_out,
    uint32_t norm_out_stride,
    ::shelf::bf16_t* down_scratch,
    uint32_t down_scratch_stride,
    ::shelf::bf16_t* inject_linear_scratch,
    uint32_t inject_linear_stride,
    ::shelf::bf16_t* next_mixed_out,
    uint32_t next_mixed_stride,
    ::shelf::bf16_t* next_inject_out,
    uint32_t next_inject_stride,
    uint32_t cvec_layer,
    const DirectHyperMixSiteParams* next_site,
    HostExecutionContext& ctx,
    hipStream_t stream);

}
