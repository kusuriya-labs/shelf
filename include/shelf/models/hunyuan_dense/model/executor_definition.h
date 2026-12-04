#pragma once

#include <shelf/core/status.h>
#include <shelf/models/hunyuan_dense/model/config.h>
#include <shelf/models/hunyuan_dense/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <shelf/weights/matrix_weight.h>

namespace shelf::hunyuan_dense {

// Resolves the executor definition of a Hunyuan dense checkpoint: the lowering, the resolved
// RoPE profile, the KV geometry, the stop tokens and the decode fusion policy. Compilation
// stays in the shared runtime::plan_executor.
Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config, const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape);

}  // namespace shelf::hunyuan_dense
