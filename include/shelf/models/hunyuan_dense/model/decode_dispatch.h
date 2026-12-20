#pragma once

#include <shelf/inference/execution/optimized_dispatch.h>

namespace shelf::hunyuan_dense {

bool hunyuan_decode_graph_eligible(const execution::HostExecutionContext& ctx);

Result<bool> try_hunyuan_megakernel(
    const runtime::Program& program,
    execution::HostExecutionContext& ctx,
    hipStream_t stream);

Result<execution::OptimizedLaunchResult> try_hunyuan_decode(
    const runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    execution::HostExecutionContext& ctx,
    hipStream_t stream);

}
