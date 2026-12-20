#pragma once

#include <shelf/core/status.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <shelf/weights/matrix_weight.h>

namespace shelf::muse_glimmer {

Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config,
    const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape);

}
