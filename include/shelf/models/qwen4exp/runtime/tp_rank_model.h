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

// Lowers this rank's checkpoint and hands the shared lowered form to the executor. LoadedModel
// and a tensor parallel rank both reach the executor this way, so the lowering options are
// stated once.
Result<qwen35::ExecutorPlan> plan_qwen4exp_model_executor(
    const Qwen4ExpModel& model, std::uint32_t max_sequences,
    const qwen35::ExecutorConfig& config);

Result<qwen35::Executor> create_qwen4exp_model_executor(
    const Qwen4ExpModel& model, qwen35::SequenceSlotPool& sequence_pool,
    qwen35::GdnStatePool& gdn_state_pool, qwen35::PagedKVPool& kv_pool,
    gpu::GpuArena& arena, const qwen35::ExecutorConfig& config);

// Loads the PLE table into the process-shared cache before the rank models are created.
void prefetch_ple_table(const std::string& model_dir);
void release_prefetched_ple_table();

}  // namespace qwen4exp
}  // namespace shelf
