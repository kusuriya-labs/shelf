#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

#include <cstddef>

namespace shelf::execution {

struct HostExecutionContext;

bool mcu_moe_dynamic_enabled() noexcept;

Result<OptimizedLaunchResult> try_launch_moe_mcu_dynamic(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_moe_subblock_mcu(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_gdn_moe_chain_mcu(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream,
    bool starts_with_rmsnorm);

Status shutdown_mcu_moe_runtime(void*& runtime) noexcept;

}
