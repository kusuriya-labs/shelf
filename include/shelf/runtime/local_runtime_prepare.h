#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/local_runtime.h>
#include <shelf/runtime/memory_plan.h>

#include <cstdint>

namespace shelf {
namespace runtime {

struct LocalRuntimePrepare {
    ExecutorPlan plan;
    MemoryBudgetDecision budget;
    MemoryPlanReport report;
};

struct LocalRuntimePrepareRequest {
    ExecutorPlan plan;
    MemoryPlanInputs budget;
    MemoryTopology topology = MemoryTopology::Single;
    std::size_t resident_target_weights = 0;
    std::size_t resident_draft_weights = 0;
    std::size_t draft_runtime_mtp = 0;
    bool prefix_enabled = false;
    bool auto_mode = false;
};

Result<ExecutorPlan> compile_local_plan(ModelDefinition&& definition,
                                       std::uint32_t max_sequences);

Result<LocalRuntimePrepare> prepare_local_runtime(LocalRuntimePrepareRequest&& request);

Result<std::size_t> finalize_local_runtime(
    LocalRuntime& local, LocalRuntimePrepare&& prepared, std::uint32_t max_sequences,
    std::uint32_t max_blocks_per_sequence, const state::GdnStatePoolLayout& gdn_layout,
    std::uint32_t page_tokens, std::uint32_t num_attention_layers, std::uint32_t kv_heads,
    std::uint32_t head_dim, kernel::KVCacheDType dtype,
    kernel::RotG4KVCacheFormat rotg4_format,
    kernel::SrKVCacheFormat sr_kv_format = {});

}  // namespace runtime
}  // namespace shelf
