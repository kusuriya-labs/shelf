#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen35/runtime/executor.h>
#include <shelf/models/qwen4moe/model/qwen4moe_model.h>

#include <cstdint>

namespace shelf {
namespace qwen4moe {

Result<qwen35::ExecutorPlan> plan_model_executor(
    const Qwen4MoeModel& model, std::uint32_t max_sequences,
    const qwen35::ExecutorConfig& config);

Result<qwen35::Executor> create_model_executor(
    const Qwen4MoeModel& model, qwen35::SequenceSlotPool& sequence_pool,
    qwen35::GdnStatePool& gdn_state_pool, qwen35::PagedKVPool& kv_pool,
    gpu::GpuArena& arena, const qwen35::ExecutorConfig& config);

std::size_t mtp_grouped_executor_bytes(const Qwen4MoeModel& model, std::size_t rows);

}  // namespace qwen4moe
}  // namespace shelf
