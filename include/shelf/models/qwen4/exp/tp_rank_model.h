#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/exp/executor_definition.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <memory>
#include <string>

namespace shelf {
namespace qwen4 {
namespace exp {

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_qwen4exp_tp_rank_model(
    const ::shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena,
    hipStream_t stream);

void prefetch_ple_table(const std::string& model_dir);
void release_prefetched_ple_table();

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
