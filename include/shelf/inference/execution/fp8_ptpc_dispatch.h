#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

namespace shelf::execution {

struct HostExecutionContext;

Status direct_activation_quantize_fp8_pertoken(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    uint8_t* workspace,
    uint32_t k_padded,
    uint32_t max_rows,
    uint32_t rows,
    hipStream_t stream);

Status direct_linear_fp8_ptpc(
    const ::shelf::runtime::WeightSlot& w,
    const uint8_t* workspace,
    uint32_t k_padded,
    uint32_t max_rows,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_activation_quantize_fp8_pertoken(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_linear_fp8_ptpc(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

}  // namespace shelf::execution
