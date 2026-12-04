#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen35/runtime/executor.h>
#include <shelf/models/qwen4moe/model/qwen4moe_model.h>

#include <cstdint>

namespace shelf {
namespace qwen4moe {

// Lowers the model and resolves QSA/PLE state layouts, the execution config and the PLE
// hook, leaving compilation to the shared plan_executor.
Result<qwen35::ModelDefinition> build_model_definition(
    const Qwen4MoeModel& model, const qwen35::ExecutorConfig& config);

std::size_t mtp_grouped_executor_bytes(const Qwen4MoeModel& model, std::size_t rows);

}  // namespace qwen4moe
}  // namespace shelf
