#pragma once

#include <shelf/inference/execution/optimized_dispatch.h>

namespace shelf::hunyuan_dense {

Result<execution::OptimizedLaunchResult> try_hunyuan_decode(
    const runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    execution::HostExecutionContext& ctx,
    hipStream_t stream);

}
