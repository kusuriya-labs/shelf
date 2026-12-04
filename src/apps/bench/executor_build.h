#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/runtime/executor.h>
#include <shelf/models/qwen35/model/executor_definition.h>
#include <shelf/runtime/executor.h>

#include <utility>

namespace shelf_bench {

inline shelf::Result<shelf::runtime::Executor> build_executor(
    const shelf::models::LoadedModel& model, shelf::state::SequenceSlotPool& sequence_pool,
    shelf::state::GdnStatePool& gdn_state_pool, shelf::state::PagedKVPool& kv_pool,
    shelf::gpu::GpuArena& arena, const ::shelf::runtime::ExecutorConfig& config) {
    auto definition = model.build_model_definition(config);
    if (!definition.ok()) return definition.status();
    return shelf::runtime::create_executor(std::move(definition.value()), sequence_pool,
                                           gdn_state_pool, kv_pool, arena);
}

inline shelf::Result<shelf::runtime::Executor> build_executor(
    const shelf::qwen35::Qwen35Model& model,
    shelf::state::SequenceSlotPool& sequence_pool,
    shelf::state::GdnStatePool& gdn_state_pool, shelf::state::PagedKVPool& kv_pool,
    shelf::gpu::GpuArena& arena, const ::shelf::runtime::ExecutorConfig& config) {
    auto definition = shelf::qwen35::build_model_definition(model, config);
    if (!definition.ok()) return definition.status();
    return shelf::runtime::create_executor(std::move(definition.value()), sequence_pool,
                                           gdn_state_pool, kv_pool, arena);
}

}  // namespace shelf_bench
