#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/memory_plan.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <optional>

namespace shelf {
namespace runtime {

// One GPU's execution resources: the borrowed device / arena / stream, the three state pools,
// the executor that owns the programs and workspace, and the resolved memory plan. A single-GPU
// session, a tensor-parallel rank and a pipeline stage each hold exactly one of these, so none
// keeps a second copy of the pools or the executor.
//
// The model owner (a TpRankModel or PipelineStageModel) stays with the holder and is declared
// before this object, so the executor is released before the model outlives its borrows.
//
// Ownership: everything here is owned by this object except the arena and stream, which the
// caller (GpuMemoryManager) owns and must outlive this.
class LocalRuntime {
public:
    LocalRuntime() = default;
    ~LocalRuntime() noexcept;

    LocalRuntime(const LocalRuntime&) = delete;
    LocalRuntime& operator=(const LocalRuntime&) = delete;
    LocalRuntime(LocalRuntime&&) = delete;
    LocalRuntime& operator=(LocalRuntime&&) = delete;

    // Binds the borrowed device resources. Called once, before the pools.
    void bind(int device_id, hipStream_t stream, gpu::GpuArena& arena);

    // Creates the sequence and GDN pools. The block table capacity and the GDN geometry come
    // from the caller's resolved plan.
    Status create_state_pools(std::uint32_t max_sequences,
                              std::uint32_t max_blocks_per_sequence,
                              const state::GdnStatePoolLayout& gdn_layout);

    // Creates the KV pool with the physical page count the memory plan decided.
    Status create_kv_pool(std::uint32_t physical_pages, std::uint32_t page_tokens,
                          std::uint32_t num_attention_layers, std::uint32_t kv_heads,
                          std::uint32_t head_dim, kernel::KVCacheDType dtype,
                          kernel::RotG4KVCacheFormat rotg4_format);

    // Builds the executor from a compiled plan once. Fails if it was already built.
    Status create_executor(ExecutorPlan&& plan);

    // Releases everything in a fixed order: executor, KV pool, GDN pool, sequence pool. Safe
    // to call twice; the destructor calls it as a fallback.
    Status shutdown() noexcept;

    [[nodiscard]] bool is_bound() const noexcept { return arena_ != nullptr; }
    [[nodiscard]] int device_id() const noexcept { return device_id_; }
    [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }
    [[nodiscard]] gpu::GpuArena& arena() const noexcept { return *arena_; }

    [[nodiscard]] SequenceSlotPool& sequence_pool() noexcept { return *sequence_pool_; }
    [[nodiscard]] GdnStatePool& gdn_pool() noexcept { return *gdn_pool_; }
    [[nodiscard]] PagedKVPool& kv_pool() noexcept { return *kv_pool_; }
    [[nodiscard]] const SequenceSlotPool& sequence_pool() const noexcept {
        return *sequence_pool_;
    }
    [[nodiscard]] const GdnStatePool& gdn_pool() const noexcept { return *gdn_pool_; }
    [[nodiscard]] const PagedKVPool& kv_pool() const noexcept { return *kv_pool_; }

    [[nodiscard]] Executor& executor() noexcept { return executor_; }
    [[nodiscard]] const Executor& executor() const noexcept { return executor_; }
    [[nodiscard]] bool executor_ready() const noexcept { return executor_ready_; }
    [[nodiscard]] bool state_pools_ready() const noexcept {
        return sequence_pool_.has_value() && gdn_pool_.has_value();
    }
    [[nodiscard]] bool kv_pool_ready() const noexcept { return kv_pool_.has_value(); }

    [[nodiscard]] const MemoryPlanReport& memory_plan() const noexcept { return plan_; }
    void set_memory_plan(const MemoryPlanReport& plan) noexcept { plan_ = plan; }

private:
    int device_id_ = -1;
    hipStream_t stream_ = nullptr;
    gpu::GpuArena* arena_ = nullptr;
    std::optional<SequenceSlotPool> sequence_pool_;
    std::optional<GdnStatePool> gdn_pool_;
    std::optional<PagedKVPool> kv_pool_;
    Executor executor_;
    MemoryPlanReport plan_{};
    bool executor_ready_ = false;
};

}  // namespace runtime
}  // namespace shelf
