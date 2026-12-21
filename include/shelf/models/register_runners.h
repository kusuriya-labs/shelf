#pragma once

#include <shelf/core/status.h>
#include <shelf/engine/model_registry.h>

namespace shelf::models {

Status register_builtin_runners(engine::ModelRegistry& registry);

}
