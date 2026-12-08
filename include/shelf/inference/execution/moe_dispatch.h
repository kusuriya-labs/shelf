#pragma once

#include <shelf/core/status.h>
#include <shelf/kernels/fused/moe/plan_arrays.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/program/moe_plan_scratch.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace shelf::execution {

inline bool moe_b1_opt_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_MOE_B1_OPT");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline bool moe_persistent_enabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_MOE_PERSISTENT");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    return enabled;
}

inline uint32_t moe_avg_expert_rows(uint32_t tokens, uint32_t top_k,
                                    uint32_t logit_experts,
                                    uint32_t owned_experts) noexcept {
    const uint32_t denom = logit_experts != 0u ? logit_experts : owned_experts;
    if (denom == 0u) return 0u;
    return static_cast<uint32_t>((static_cast<uint64_t>(tokens) * top_k) / denom);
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
    // The experts this device owns and plans rows for. With a split this is one range of the
    // model's experts, and the router's logits stay as wide as the whole expert count.
    uint32_t experts = 0;
    uint32_t logit_experts = 0;
    uint32_t expert_begin = 0;
    uint32_t top_k = 0;
    uint32_t group_capacity = 0;
    uint32_t row_capacity = 0;
};

// The INT8 activation plane a grouped EXL3 dispatch rotates into, when the row budget and
// workspace allow it.
struct MoePreRotatePlane {
    uint8_t* codes = nullptr;
    float* scales = nullptr;
};

bool moe_pre_rotate_plane(const ::shelf::runtime::Program& program,
                          const ::shelf::runtime::DispatchBinding& b,
                          HostExecutionContext& ctx,
                          MoePreRotatePlane& out);

// A SWIGLU that produces this dispatch's single input and is consumed only by it, so the
// grouped projection can compute SwiGLU in its rotation instead of reading a stored row.
struct MoeSwigluProducer {
    bool found = false;
    const void* gate = nullptr;
    const void* up = nullptr;
    void* out = nullptr;
    uint32_t gate_row_stride = 0;
    uint32_t up_row_stride = 0;
    uint32_t out_row_stride = 0;
    uint32_t rows = 0;
    uint32_t features = 0;
    bool bf16_intermediate = false;
};

MoeSwigluProducer moe_find_swiglu_producer(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx);

// True when the grouped projection can rotate SwiGLU(gate, up) directly: the producer is
// exclusive, the pre-rotation plane fits, and that plane does not alias the gate/up rows
// (which the rotation would otherwise overwrite while reading them).
bool moe_swiglu_fusion_available(const ::shelf::runtime::Program& program,
                                 const ::shelf::runtime::DispatchBinding& b,
                                 HostExecutionContext& ctx);

// The group rows a batch of ctx.actual_rows tokens produces, from the plan geometry the
// binding carries. A kernel that works on group-row values uses this instead of the token
// row count.
uint32_t moe_group_rows(const ::shelf::runtime::DispatchBinding& b,
                        const HostExecutionContext& ctx) noexcept;

::shelf::Result<MoePlanView> resolve_moe_plan(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    const HostExecutionContext& ctx);

Result<OptimizedLaunchResult> try_launch_moe_router(
    const ::shelf::runtime::Program& program,
    size_t index, size_t end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_router_plan_fused(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_gate_up_swiglu(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_grouped_gate_up_swiglu(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_grouped_prefill_fused(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_b1_persistent(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_plan_scan(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_plan_scan_scatter(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t);

Result<OptimizedLaunchResult> try_launch_moe_plan_scatter(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_grouped_linear(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_grouped_bf16(
    const ::shelf::runtime::Program&, const ::shelf::runtime::DispatchBinding&,
    HostExecutionContext&, hipStream_t);

Result<OptimizedLaunchResult> try_launch_moe_grouped_fp8(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_grouped_exl3(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_combine(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

// The shared gate arrives as raw logits (an exclusive preceding SIGMOID was folded in).
Result<OptimizedLaunchResult> try_launch_moe_combine_gate(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const void* gate_logits,
    uint32_t gate_logits_row_stride,
    bool gate_bf16 = false);

Result<OptimizedLaunchResult> try_launch_moe_combine_hyper_apply(
    const ::shelf::runtime::Program& program,
    size_t comb_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const void* gate_logits,
    uint32_t gate_logits_row_stride,
    bool gate_bf16 = false);

struct MoeAuxStream;
Status shutdown_moe_aux_streams(MoeAuxStream& aux);

}
