#pragma once

#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

namespace shelf::execution {

struct HostExecutionContext;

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
