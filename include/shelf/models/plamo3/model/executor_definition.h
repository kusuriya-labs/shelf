#pragma once

#include <shelf/core/status.h>
#include <shelf/models/plamo3/model/config.h>
#include <shelf/models/plamo3/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <shelf/weights/matrix_weight.h>

namespace shelf::plamo3 {

// Resolves the executor definition of a PLaMo3 checkpoint: the lowering, the local/full RoPE
// profiles, the KV geometry, the stop tokens and the megakernel / HIP graph policies.
// Compilation stays in the shared runtime::plan_executor.
Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config, const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape);

}  // namespace shelf::plamo3
