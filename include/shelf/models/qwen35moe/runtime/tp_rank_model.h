#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/runtime/executor.h>
#include <shelf/models/qwen35moe/model/qwen35moe_model.h>
#include <shelf/models/tp_rank_model.h>

#include <cstdint>
#include <memory>

namespace shelf {
namespace qwen35moe {

// The grouped-expert family's tensor parallel rank model. The rank runtime reaches it only
// through the shelf::models::TpRankModel interface and this builder.
Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_tp_rank_model(
    const shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena,
    hipStream_t stream);

// Lowers this rank's MoE model and resolves the execution config, leaving compilation to the
// shared plan_executor. LoadedModel, a tensor parallel rank and a pipeline stage all reach the
// executor through this definition.
Result<shelf::runtime::ModelDefinition> build_moe_model_definition(
    const Qwen35MoeModel& model, std::uint32_t max_sequences,
    const shelf::runtime::ExecutorConfig& config);

Result<shelf::runtime::ExecutorPlan> plan_moe_model_executor(
    const Qwen35MoeModel& model, std::uint32_t max_sequences,
    const shelf::runtime::ExecutorConfig& config);

Result<shelf::runtime::Executor> create_moe_model_executor(
    const Qwen35MoeModel& model, shelf::state::SequenceSlotPool& sequence_pool,
    shelf::state::GdnStatePool& gdn_state_pool, shelf::state::PagedKVPool& kv_pool,
    gpu::GpuArena& arena, const shelf::runtime::ExecutorConfig& config);

}  // namespace qwen35moe
}  // namespace shelf
