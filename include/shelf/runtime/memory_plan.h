#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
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
    // Splits `prefix_bytes` into the checkpoint state and the capture state the executor
    // allocates for a capture slot. It is a display split, not extra bytes: the sum of the two
    // terms is `prefix_bytes`. 0 keeps the whole amount on the state term.
    std::size_t prefix_capture_bytes = 0;
    // Splits `draft_runtime_bytes` into the model-level MTP drafter reserve and the rest
    // (DFlash2 / N-gram). It is a display split, not extra bytes: the two together are
    // `draft_runtime_bytes`. 0 keeps the whole amount on the DFlash2 side.
    std::size_t mtp_reserve_bytes = 0;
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

    std::uint32_t explicit_pages = 0;
    std::uint64_t requested_context_tokens = 0;
    bool allow_auto_shrink_context = false;
    std::uint32_t kv_vram_tokens = state::kv_vram_tokens_override();
    std::uint32_t kv_vram_sink_tokens = state::kDefaultVramSinkTokens;
    std::uint32_t max_concurrent_requests = 1;
    state::FarLruConfig kv_l2_cache{};
};

// The itemized future reserve a decision used. `total()` is exactly the number the KV budget
// was taken from, so a caller that prints these terms prints what was subtracted, and no term
// may be added a second time elsewhere.
struct MemoryReserveTerms {
    // The compiled executor requirement (or the explicit override, per topology).
    std::size_t executor = 0;
    // Prefix cache: the checkpoint store, and the capture state the executor owns for a
    // capture slot. They are distinct regions; together they equal the prefix input.
    std::size_t prefix_state = 0;
    std::size_t prefix_capture = 0;
    // Draft runtime: DFlash2 scratch, spec batch, session slots and TP proposal. Draft weights
    // that are already resident are not here.
    std::size_t draft_runtime = 0;
    // The model-level MTP drafter and its fused-verify batch state. A slice of the draft
    // runtime above, printed separately; never added again.
    std::size_t mtp = 0;
    // Speculation buffers the caller tracks separately from the drafter reserve (the
    // standalone N-gram history planes today).
    std::size_t spec = 0;
    std::size_t transport = 0;
    std::size_t optional = 0;
    std::size_t safety = 0;

    [[nodiscard]] std::size_t total() const noexcept {
        return executor + prefix_state + prefix_capture + draft_runtime + spec + transport +
               optional + safety;
    }
};

// The bytes already resident at the snapshot. They are reported next to the reserve so a log
// can show both, but they are never added to `future_reserve_bytes` again.
struct MemoryResidentTerms {
    std::size_t target_weights = 0;
    std::size_t draft_weights = 0;

    [[nodiscard]] std::size_t total() const noexcept {
        return target_weights + draft_weights;
    }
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
    std::uint32_t host_pages = 0;
    std::uint32_t vram_sink_tokens = 16384u;
    std::uint32_t usable_pages = 0;
    std::uint32_t usable_tokens = 0;
    bool explicit_pages = false;
    state::FarLruPlan far_lru{};
    MemoryReserveTerms reserve;
};

// Bytes still free in the arena at the snapshot. Fails on an inconsistent snapshot where the
// used count exceeds the capacity.
Result<std::size_t> arena_free_bytes(std::size_t capacity, std::size_t used) noexcept;

inline constexpr std::uint32_t kDefaultAutoMaxSeqLenCap = 131072u;

std::uint32_t resolve_auto_max_seq_len(
    std::uint32_t target_cap,
    std::uint32_t usable_kv_tokens,
    std::uint32_t page_tokens) noexcept;

// Pure budget decision shared by Single, TP and PP. It uses PagedKVPool for the physical page
// size and the page count, and applies only the policy differences listed on MemoryTopology.
Result<MemoryBudgetDecision> plan_memory_budget(const MemoryPlanInputs& inputs,
                                                MemoryTopology topology);

// The safety margin one topology adds to the auto KV budget.
std::size_t topology_safety_margin(MemoryTopology topology) noexcept;

std::size_t tp_rank_safety_margin_bytes() noexcept;

struct AutoArenaP2pInputs {
    std::uint32_t tp_size = 1u;
    std::uint32_t ep_size = 1u;
    std::uint32_t backbone_tp_size = 0u;
    std::uint32_t max_batch_rows = 0u;
    std::uint32_t max_output_rows = 0u;
    std::size_t hidden_size = 0u;
    std::size_t vocab_size = 0u;
};

std::size_t auto_arena_p2p_margin_bytes(const AutoArenaP2pInputs& inputs) noexcept;

// One rank's or stage's resolved KV capacity, as reported by plan_memory_budget.
struct TopologyCapacityMember {
    std::uint32_t physical_pages = 0;
    std::uint32_t usable_tokens = 0;
    std::size_t kv_budget_bytes = 0;
    std::uint32_t vram_pages = 0;
    std::uint32_t host_pages = 0;
    std::uint32_t far_lru_slots_per_layer = 0;
};

struct TopologyCapacity {
    std::uint32_t physical_pages = 0;
    std::uint32_t usable_tokens = 0;
    std::uint32_t limiting_member = 0;
    bool consistent = true;
    std::size_t kv_budget_bytes = 0;
    std::uint32_t vram_pages = 0;
    std::uint32_t host_pages = 0;
    std::uint32_t far_lru_slots_per_layer = 0;
};

// Fails when a member's reported usable tokens do not follow its physical pages (minus the
// sink page), which means the plan and the pool disagree.
Result<TopologyCapacity> topology_capacity(const TopologyCapacityMember* members,
                                           std::size_t count, std::uint32_t page_tokens);

// Verifies that an inherited page count (a later PP stage reusing stage 0's pages) fits the
// stage's own allocation budget. The safety margin is a planning heuristic and does not veto
// an inherited count; only a real budget shortfall does.
Status check_inherited_pages(std::size_t budget_bytes, std::uint32_t inherited_pages,
                             std::uint32_t page_tokens, std::uint32_t num_attention_layers,
                             std::uint32_t kv_heads, std::uint32_t head_dim,
                             kernel::KVCacheDType dtype,
                             kernel::RotG4KVCacheFormat rotg4_format);

struct HostKVMemoryBudget {
    std::size_t reserved = 0u;
    std::size_t initial_available = 0u;
    Status reserve(std::size_t bytes, std::size_t available);
};

bool host_kv_overcommit_allowed() noexcept;
std::size_t read_available_host_memory_bytes() noexcept;
Status check_host_kv_memory_budget(std::size_t requested_bytes,
                                   std::size_t available_host_bytes,
                                   bool allow_overcommit = host_kv_overcommit_allowed());

// The one memory-plan report Single, TP and PP print. It is the only type that carries the
// log breakdown: the previous engine-local struct and the TP rank struct duplicated it.
struct MemoryPlanReport {
    bool auto_mode = false;
    std::size_t available_bytes = 0;
    std::size_t arena_capacity = 0;
    // Bytes already resident when the snapshot was taken.
    std::size_t target_weights = 0;
    std::size_t draft_weights = 0;
    // Bytes reserved after the snapshot.
    std::size_t draft_runtime = 0;
    // The MTP slice of `draft_runtime`; a display split, never added again.
    std::size_t draft_runtime_mtp = 0;
    std::size_t workspace = 0;
    std::size_t kv = 0;
    std::uint32_t kv_tokens = 0;
    std::uint32_t kv_vram_tokens = 0;
    std::size_t kv_host_bytes = 0;
    std::uint32_t kv_host_pages = 0;
    std::size_t far_lru_bytes = 0;
    std::uint32_t far_lru_slots_per_layer = 0;
    std::uint32_t far_lru_num_sets = 0;
    state::FarLruMode far_lru_mode = state::FarLruMode::Auto;
    const char* far_lru_reason = "off";
    std::size_t prefix_state = 0;
    std::size_t prefix_capture = 0;
    bool prefix_enabled = false;
    bool measured_left = false;
    std::size_t left_bytes = 0;

    [[nodiscard]] std::size_t prefix_bytes() const noexcept {
        return prefix_state + prefix_capture;
    }
    [[nodiscard]] std::size_t required_bytes() const noexcept {
        return target_weights + draft_weights + draft_runtime + workspace + kv + far_lru_bytes +
               prefix_bytes();
    }
};

// Moves a rank's resolved report into a shared one, keeping the per-rank free space measured
// at that rank's arena.
MemoryPlanReport make_memory_plan_report(const MemoryPlanReport& rank_report,
                                         std::size_t arena_capacity,
                                         std::size_t available_bytes,
                                         bool auto_mode);

// Prints the breakdown to stderr. `scope` is the suffix of the heading (" tp=2 rank=0").
void print_memory_plan(const MemoryPlanReport& report, const char* scope = "");

}  // namespace runtime
}  // namespace shelf
