#pragma once
#include <shelf/core/status.h>
#include <shelf/runtime/graph/lowered_primitives.h>
#include <shelf/models/plamo3/model/config.h>
#include <shelf/models/plamo3/weights/model_weights.h>

namespace shelf::plamo3 {
Result<shelf::runtime::LoweredPrimitives> lower_to_primitives(
    const Config& config, const ModelWeights& weights);
}
