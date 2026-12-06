#pragma once

#include <shelf/inference/execution/optimized_dispatch.h>

namespace shelf::execution {

bool moe_hybrid_decode_enabled(const runtime::Program&, const HostExecutionContext&, bool rank_local_conv = false);
Result<OptimizedLaunchResult> try_moe_hybrid_decode_fusion(
    const runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t);

}
