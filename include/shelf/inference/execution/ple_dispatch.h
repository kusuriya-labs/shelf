#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

namespace shelf::execution {

struct HostExecutionContext;

Status direct_repeat_streams(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    hipStream_t stream);

Status direct_ple_stream_dot(
    const ::shelf::bf16_t* key,
    uint32_t key_stride,
    const ::shelf::bf16_t* query,
    uint32_t query_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    hipStream_t stream);

Status direct_ple_gate(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_ple_broadcast_mul(
    const ::shelf::bf16_t* gate,
    uint32_t gate_stride,
    const ::shelf::bf16_t* value,
    uint32_t value_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    hipStream_t stream);

Status direct_ple_conv(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    const ::shelf::bf16_t* weight,
    uint32_t weight_elements,
    uint32_t state_index,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_repeat_streams(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_ple_stream_dot(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_ple_gate(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_ple_broadcast_mul(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_ple_conv(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

}  // namespace shelf::execution
