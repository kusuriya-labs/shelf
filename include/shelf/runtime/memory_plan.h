#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/kernels/kv_types.h>

#include <cstddef>
#include <cstdint>

namespace shelf {
namespace runtime {

// Where a memory decision is taken. The topology decides two policies that already differ
// between the existing launch paths and must stay different:
//   - an explicit workspace reserve overrides the compiled executor requirement (TP/PP),
//     while Single takes the larger of the two;
//   - PP keeps a fixed KV safety margin.
enum class MemoryTopology : std::uint8_t {
    Single = 0,
    TensorParallel = 1,
    PipelineParallel = 2,
};

// Everything a budget decision reads. Bytes already allocated (weights, state pools that were
// created before the snapshot) are not listed again: they are part of `arena_used`.
struct MemoryPlanInputs {
    // Arena state at the decision point.
    std::size_t arena_capacity = 0;
    std::size_t arena_used = 0;

    // The compiled executor requirement, the only source of executor capacity.
    std::size_t required_executor_bytes = 0;
    // A user or caller override. 0 means "use the compiled requirement".
    std::size_t explicit_workspace_reserve = 0;
    // Region that must still be allocated after the snapshot and is not the KV pool.
    std::size_t prefix_bytes = 0;
    std::size_t draft_runtime_bytes = 0;
    std::size_t spec_bytes = 0;
    std::size_t transport_bytes = 0;
    std::size_t optional_reserve_bytes = 0;
    // Additional margin the topology owns. 0 uses the topology default.
    std::size_t safety_margin_bytes = 0;
    bool use_topology_safety_margin = true;

    // KV geometry, from the resolved model geometry.
    std::uint32_t page_tokens = 0;
    std::uint32_t num_attention_layers = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
    kernel::KVCacheDType dtype = kernel::KVCacheDType::BF16;
    kernel::RotG4KVCacheFormat rotg4_format{};

    // A fixed page count. Non-zero keeps it, after the topology's own validation: only the
    // tensor-parallel path rejected a count the budget cannot hold.
    std::uint32_t explicit_pages = 0;
    // The context a single request must fit, in tokens (max_seq_len + 1 for a full turn).
    std::uint64_t requested_context_tokens = 0;
};

// The decision. `physical_pages` covers the sink page; `usable_pages` and `usable_tokens`
// exclude it.
struct MemoryBudgetDecision {
    std::size_t arena_free_bytes = 0;
    std::size_t executor_reserve_bytes = 0;
    std::size_t future_reserve_bytes = 0;
    std::size_t kv_budget_bytes = 0;
    std::size_t page_bytes = 0;
    std::uint32_t physical_pages = 0;
    std::uint32_t usable_pages = 0;
    std::uint32_t usable_tokens = 0;
    bool explicit_pages = false;
};

// Bytes still free in the arena at the snapshot. Fails on an inconsistent snapshot where the
// used count exceeds the capacity.
Result<std::size_t> arena_free_bytes(std::size_t capacity, std::size_t used) noexcept;

// Pure budget decision shared by Single, TP and PP. It uses PagedKVPool for the physical page
// size and the page count, and applies only the policy differences listed on MemoryTopology.
Result<MemoryBudgetDecision> plan_memory_budget(const MemoryPlanInputs& inputs,
                                                MemoryTopology topology);

// The safety margin one topology adds to the auto KV budget.
std::size_t topology_safety_margin(MemoryTopology topology) noexcept;

}  // namespace runtime
}  // namespace shelf
