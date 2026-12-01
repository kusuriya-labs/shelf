#pragma once

#include <shelf/inference/execution/optimized_dispatch.h>

namespace shelf::execution {
Result<OptimizedLaunchResult> try_hunyuan_decode(const runtime::Program&, size_t, size_t,
                                                 HostExecutionContext&, hipStream_t);
}
