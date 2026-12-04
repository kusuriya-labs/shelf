#pragma once

#include <shelf/runtime/tp/tensor_parallel.h>

namespace shelf::qwen35::runtime {

using ::shelf::runtime::TpRankRuntimeConfig;

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_dense_tp_rank_model(
    const ::shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena,
    hipStream_t stream);

}  // namespace shelf::qwen35::runtime
