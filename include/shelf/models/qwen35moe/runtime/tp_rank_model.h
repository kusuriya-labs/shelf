#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/executor.h>
#include <shelf/models/qwen35moe/model/qwen35moe_model.h>
#include <shelf/models/tp_rank_model.h>

#include <cstdint>
#include <memory>

namespace shelf {
namespace qwen35moe {

// The grouped-expert family's tensor parallel rank model. The rank runtime reaches it only
// through the shelf::models::TpRankModel interface and this builder.
Result<std::unique_ptr<::shelf::models::TpRankModel>> build_tp_rank_model(
    const shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena,
    hipStream_t stream);

// Lowers this rank's MoE model and hands the shared lowered form to the executor. LoadedModel
// and a tensor parallel rank both reach the executor this way.
Result<qwen_hybrid::ExecutorPlan> plan_moe_model_executor(
    const Qwen35MoeModel& model, std::uint32_t max_sequences,
    const qwen_hybrid::ExecutorConfig& config);

Result<qwen_hybrid::Executor> create_moe_model_executor(
    const Qwen35MoeModel& model, qwen_hybrid::SequenceSlotPool& sequence_pool,
    qwen_hybrid::GdnStatePool& gdn_state_pool, qwen_hybrid::PagedKVPool& kv_pool,
    gpu::GpuArena& arena, const qwen_hybrid::ExecutorConfig& config);

}  // namespace qwen35moe
}  // namespace shelf
