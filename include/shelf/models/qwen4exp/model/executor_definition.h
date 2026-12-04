#pragma once

#include <shelf/models/qwen4exp/model/qwen4exp_model.h>
#include <shelf/runtime/executor.h>

namespace shelf {
namespace qwen4exp {

Result<::shelf::runtime::ModelDefinition> build_qwen4exp_model_definition(
    const Qwen4ExpModel& model, const ::shelf::runtime::ExecutorConfig& config);

}  // namespace qwen4exp
}  // namespace shelf
