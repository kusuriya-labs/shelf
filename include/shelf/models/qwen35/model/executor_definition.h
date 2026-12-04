#pragma once

#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/runtime/executor.h>

namespace shelf {
namespace qwen35 {

using ::shelf::state::GdnStatePoolLayout;
using ::shelf::state::PagedKVPool;
using ::shelf::runtime::ExecutorConfig;
using ::shelf::runtime::ExecutorModelInput;
using ::shelf::runtime::LayerOverrideSource;
using ::shelf::runtime::ModelDefinition;
using ::shelf::runtime::read_layer_override_sources;

namespace runtime {

Result<ModelDefinition> build_model_definition(
    const Qwen35Model& model, const ExecutorConfig& config);

}  // namespace runtime
}  // namespace qwen35
}  // namespace shelf
