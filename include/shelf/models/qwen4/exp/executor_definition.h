#pragma once

#include <shelf/models/qwen4/exp/model.h>
#include <shelf/runtime/executor.h>

namespace shelf {
namespace qwen4 {
namespace exp {

Result<::shelf::runtime::ModelDefinition> build_qwen4exp_model_definition(
    const Qwen4ExpModel& model, const ::shelf::runtime::ExecutorConfig& config);

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
