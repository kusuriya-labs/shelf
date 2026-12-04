#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen35/runtime/executor.h>
#include <shelf/models/qwen4exp/model/qwen4exp_model.h>
#include <shelf/models/tp_rank_model.h>

#include <cstdint>
#include <memory>
#include <string>

namespace shelf {
namespace qwen4exp {

// The Qwen4Exp family's tensor parallel rank model. The rank runtime reaches it only through
// the shelf::models::TpRankModel interface and this builder.
// Lowers this rank's Qwen4Exp model and resolves the state layouts, execution config and
// PLE hook, leaving compilation to the shared plan_executor.
Result<shelf::runtime::ModelDefinition> build_qwen4exp_model_definition(
    const Qwen4ExpModel& model, const shelf::runtime::ExecutorConfig& config);

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_qwen4exp_tp_rank_model(
    const shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena,
    hipStream_t stream);

// Loads the PLE table into the process-shared cache before the rank models are created.
void prefetch_ple_table(const std::string& model_dir);
void release_prefetched_ple_table();

}  // namespace qwen4exp
}  // namespace shelf
