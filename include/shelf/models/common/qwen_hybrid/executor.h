#pragma once

#include <shelf/runtime/executor.h>

namespace shelf {
namespace qwen_hybrid {

// The execution contract every family hands its lowered graph to. The concrete types live in
// shelf::runtime; this header names them beside the shared backbone so a family that does not
// own the executor never has to reach another family's namespace for them.
using ::shelf::runtime::create_executor_from_plan;
using ::shelf::runtime::plan_executor;
using ::shelf::runtime::read_layer_override_sources;

using ::shelf::runtime::Executor;
using ::shelf::runtime::ExecutorConfig;
using ::shelf::runtime::ExecutorModelInput;
using ::shelf::runtime::ExecutorPlan;
using ::shelf::runtime::LayerOverrideSource;

using ::shelf::state::GdnStatePool;
using ::shelf::state::PagedKVPool;
using ::shelf::state::SequenceSlotPool;

}  // namespace qwen_hybrid
}  // namespace shelf
