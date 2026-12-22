#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/runtime/tp/tp_rank_model.h>

#include <hip/hip_runtime.h>

#include <memory>

namespace shelf::muse_glimmer {

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_tp_rank_model(
    const ::shelf::runtime::TpRankRuntimeConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream);

}
