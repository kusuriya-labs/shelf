#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/state_pool.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/memory_plan.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <optional>

namespace shelf {
namespace runtime {

class LocalRuntime {
public:
    LocalRuntime() = default;
    ~LocalRuntime() noexcept;

    LocalRuntime(const LocalRuntime&) = delete;
    LocalRuntime& operator=(const LocalRuntime&) = delete;
    LocalRuntime(LocalRuntime&&) = delete;
    LocalRuntime& operator=(LocalRuntime&&) = delete;

    void bind(int device_id, hipStream_t stream, gpu::GpuArena& arena);

    Status create_state_pools(std::uint32_t max_sequences,
                              std::uint32_t max_blocks_per_sequence,
                              const state::GdnStatePoolLayout& gdn_layout);

    Status create_kv_pool(std::uint32_t physical_pages, std::uint32_t page_tokens,
                          std::uint32_t num_attention_layers, std::uint32_t kv_heads,
                          std::uint32_t head_dim, kernel::KVCacheDType dtype,
                          kernel::RotG4KVCacheFormat rotg4_format,
                          std::uint32_t host_pages = 0u,
                          std::uint32_t far_lru_slots_per_layer = 0u,
                          std::uint32_t vram_sink_tokens = state::kDefaultVramSinkTokens,
                          kernel::SrKVCacheFormat sr_kv_format = {});

    Status create_executor(ExecutorPlan&& plan);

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

    [[nodiscard]] state::StatePoolSet& state_pools() noexcept { return state_pools_; }
    [[nodiscard]] const state::StatePoolSet& state_pools() const noexcept { return state_pools_; }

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
    state::StatePoolSet state_pools_;
    Executor executor_;
    MemoryPlanReport plan_{};
    bool executor_ready_ = false;
};

}
}
