#pragma once

#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/runtime/program/program.h>
#include <hip/hip_runtime.h>

namespace shelf::execution {

Result<OptimizedLaunchResult> try_launch_looped_workspace_entry(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_looped_cross_pass_mixer(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_looped_lora_add(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_looped_cd_hidden(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_looped_workspace_entry(
    const ::shelf::bf16_t* m_prev,
    uint32_t m_prev_stride,
    const ::shelf::bf16_t* anchor,
    uint32_t anchor_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    const ::shelf::runtime::WeightSlot& w_entry_a,
    const ::shelf::runtime::WeightSlot& w_entry_b,
    const float* norm_pair,
    const float* gate_pair,
    uint32_t hidden,
    uint32_t rank,
    uint32_t hc_count,
    uint32_t s_hat_mode,
    float eps,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_looped_cross_pass_mixer(
    const ::shelf::bf16_t* x,
    uint32_t x_stride,
    const ::shelf::bf16_t* m_prev,
    uint32_t m_prev_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    const ::shelf::runtime::WeightSlot& w_mix_a,
    const ::shelf::runtime::WeightSlot& w_mix_b,
    const float* norm_w,
    const float* gate_pair,
    uint32_t hidden,
    uint32_t rank,
    uint32_t hc_count,
    float eps,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_looped_lora_add(
    const void* y_base,
    ::shelf::runtime::ValueDType y_base_dtype,
    uint32_t y_base_stride,
    const ::shelf::bf16_t* x,
    uint32_t x_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_stride,
    const ::shelf::runtime::WeightSlot& w_lora_a,
    const ::shelf::runtime::WeightSlot& w_lora_b,
    const float* gate_eff,
    float uniform_scale,
    uint32_t in_features,
    uint32_t out_features,
    uint32_t rank,
    bool bf16_intermediates,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_looped_cd_hidden(
    const ::shelf::bf16_t* m_last,
    uint32_t m_last_stride,
    const ::shelf::bf16_t* m_prev,
    uint32_t m_prev_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t hidden,
    float alpha,
    float rms_epsilon,
    uint32_t gate_mode,
    int32_t think_start_id,
    int32_t think_end_id,
    HostExecutionContext& ctx,
    hipStream_t stream);

}
