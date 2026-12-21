#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

namespace shelf::execution {

struct HostExecutionContext;

enum class DirectHyperApplyMixStage : uint8_t {
    None = 0u,
    ApplyOnly = 1u,
    ApplyNorm = 2u,
    ApplyNormDown = 3u,
    ApplyNormDownInject = 4u,
    ApplyNormMix = 5u,
    ApplyNormMixInject = 6u,
    Complete = 7u,
};

struct DirectHyperMixSiteParams {
    uint32_t hc = 0u;
    uint32_t hidden = 0u;
    uint32_t lowrank = 0u;
    float eps = 1e-6f;
    const ::shelf::bf16_t* norm_weight = nullptr;
    const ::shelf::runtime::WeightSlot* w_down = nullptr;
    const ::shelf::runtime::WeightSlot* w_up = nullptr;
    const ::shelf::runtime::WeightSlot* w_inject = nullptr;
    bool with_inject = false;
    bool sigmoid_gate = true;
};

Status direct_hyper_mix(
    const ::shelf::bf16_t* gate,
    uint32_t gate_stride,
    const ::shelf::bf16_t* normed,
    uint32_t normed_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    bool sigmoid_gate,
    hipStream_t stream);

Status direct_hyper_inject(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    float scale,
    hipStream_t stream);

Status direct_mean_streams(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    hipStream_t stream);

Status direct_hyper_apply(
    const ::shelf::bf16_t* raw,
    uint32_t raw_stride,
    const ::shelf::bf16_t* y,
    uint32_t y_stride,
    const ::shelf::bf16_t* injection,
    uint32_t injection_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    uint32_t cvec_layer,
    const HostExecutionContext& ctx,
    hipStream_t stream);

Result<bool> direct_hyper_read_fused(
    const ::shelf::bf16_t* raw_or_null,
    uint32_t raw_stride,
    ::shelf::bf16_t* normed,
    uint32_t normed_stride,
    ::shelf::bf16_t* down_act_scratch,
    uint32_t down_act_stride,
    ::shelf::bf16_t* mixed_out,
    uint32_t mixed_stride,
    ::shelf::bf16_t* inject_out,
    uint32_t inject_stride,
    uint32_t rows,
    const DirectHyperMixSiteParams& site,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<bool> direct_rmsnorm_linear_int8_w32_w8a8(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    const ::shelf::bf16_t* norm_weight,
    ::shelf::bf16_t* norm_out,
    uint32_t norm_out_stride,
    const ::shelf::runtime::WeightSlot& w_down,
    ::shelf::bf16_t* down_out,
    uint32_t down_out_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    float eps,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<bool> direct_silu_linear_hyper_up_mix(
    const ::shelf::bf16_t* down_in,
    uint32_t down_stride,
    const ::shelf::bf16_t* normed,
    uint32_t normed_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    float silu_scale,
    const DirectHyperMixSiteParams& site,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<bool> direct_linear_hyper_up_mix(
    const ::shelf::bf16_t* act_in,
    uint32_t act_stride,
    const ::shelf::bf16_t* normed,
    uint32_t normed_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    const DirectHyperMixSiteParams& site,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<DirectHyperApplyMixStage> direct_hyper_apply_rmsnorm_mix_fused(
    const ::shelf::bf16_t* raw,
    uint32_t raw_stride,
    const ::shelf::bf16_t* y,
    uint32_t y_stride,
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
    uint32_t rows,
    uint32_t cvec_layer,
    const DirectHyperMixSiteParams& next_site,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_hyper_mix(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_hyper_inject(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_mean_streams(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_hyper_apply(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_hyper_apply_rmsnorm(
    const ::shelf::runtime::Program& program,
    std::size_t dispatch_index,
    std::size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_rmsnorm_linear_int8_w32_w8a8(
    const ::shelf::runtime::Program& program,
    std::size_t dispatch_index,
    std::size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_hyper_read_fused(
    const ::shelf::runtime::Program& program,
    std::size_t dispatch_index,
    std::size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream,
    bool starts_with_rmsnorm);

}  // namespace shelf::execution
