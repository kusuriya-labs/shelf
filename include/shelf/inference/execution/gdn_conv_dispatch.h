#pragma once
#include <shelf/core/status.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/program/program.h>
#include <hip/hip_runtime.h>

#include <cstddef>

namespace shelf::execution {

struct HostExecutionContext;

Result<OptimizedLaunchResult> try_launch_gdn_conv1d(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_gdn_conv1d_silu_qk_fused(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_gdn_conv1d(
    uint32_t state_index,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    const ::shelf::bf16_t* conv_weight,
    uint32_t conv_dim,
    float* output,
    uint32_t output_row_stride,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<bool> direct_gdn_conv1d_silu_qk_fused(
    uint32_t state_index,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    const ::shelf::bf16_t* conv_weight,
    uint32_t conv_dim,
    uint32_t qk_dim,
    float* q_out,
    uint32_t q_out_stride,
    float* k_out,
    uint32_t k_out_stride,
    ::shelf::bf16_t* v_out,
    uint32_t v_out_stride,
    float q_eps,
    float k_eps,
    float q_scale,
    HostExecutionContext& ctx,
    hipStream_t stream);

}
