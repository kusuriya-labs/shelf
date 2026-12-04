#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/runtime/executor.h>
#include <shelf/models/qwen35/moe/model/qwen35moe_model.h>
#include <shelf/models/tp_rank_model.h>

#include <cstdint>
#include <memory>

namespace shelf {
namespace qwen35 {
namespace moe {

// The grouped-expert family's tensor parallel rank model. The rank runtime reaches it only
// through the ::shelf::models::TpRankModel interface and this builder.
Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_tp_rank_model(
    const ::shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena,
    hipStream_t stream);

// Lowers this rank's MoE model and resolves the execution config, leaving compilation to the
// shared plan_executor. LoadedModel, a tensor parallel rank and a pipeline stage all reach the
// executor through this definition.
Result<::shelf::runtime::ModelDefinition> build_moe_model_definition(
    const Qwen35MoeModel& model, const ::shelf::runtime::ExecutorConfig& config);

}  // namespace moe
}  // namespace qwen35
}  // namespace shelf
