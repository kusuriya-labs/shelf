#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/runtime/executor.h>
#include <shelf/models/qwen4/moe/model.h>

#include <cstdint>

namespace shelf {
namespace qwen4 {
namespace moe {

// Lowers the model and resolves QSA/PLE state layouts, the execution config and the PLE
// hook, leaving compilation to the shared plan_executor.
Result<runtime::ModelDefinition> build_model_definition(
    const Qwen4MoeModel& model, const runtime::ExecutorConfig& config);

std::size_t mtp_grouped_executor_bytes(const Qwen4MoeModel& model, std::size_t rows);

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
