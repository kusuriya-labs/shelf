#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/kernels/state_view_table.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf::state {

class PagedKVPool;
class GdnStatePool;
class QsaKeyStatePool;
class PleConvStatePool;
class SwaRingKvPool;

class ISpecStateHistory {
public:
    virtual ~ISpecStateHistory() = default;

    virtual std::uint32_t state_id() const noexcept = 0;
    virtual std::uint32_t max_rows() const noexcept = 0;
    virtual const void* device_view_ptr() const noexcept = 0;
    virtual Status restore_row(SequenceSlotId dst_slot,
                               std::uint32_t row,
                               hipStream_t stream) = 0;
    virtual Status shutdown() noexcept = 0;
};

struct CheckpointEntry {
    std::uint32_t state_id = 0u;
    std::size_t offset = 0u;
    std::size_t bytes = 0u;
};

struct CheckpointBundle {
    std::byte* base = nullptr;
    std::size_t total_bytes = 0u;
    std::vector<CheckpointEntry> entries;

    std::byte* slice(std::uint32_t state_id, std::size_t* bytes_out = nullptr) const noexcept {
        for (const auto& entry : entries) {
            if (entry.state_id == state_id) {
                if (bytes_out != nullptr) *bytes_out = entry.bytes;
                return base != nullptr ? base + entry.offset : nullptr;
            }
        }
        if (bytes_out != nullptr) *bytes_out = 0u;
        return nullptr;
    }
};

class IStatePool {
public:
    virtual ~IStatePool() = default;

    virtual const StateSpec& spec() const noexcept = 0;
    virtual std::uint64_t arena_bytes() const noexcept = 0;
    virtual std::uint64_t checkpoint_bytes() const noexcept = 0;
    virtual const void* device_view_ptr() const noexcept = 0;
    virtual void* raw_pool_ptr() noexcept = 0;
    virtual const void* raw_pool_ptr() const noexcept = 0;

    virtual Status initialize_sequence(SequenceSlotId slot, hipStream_t stream) = 0;
    virtual Status reset_sequence(SequenceSlotId slot, hipStream_t stream) = 0;
    virtual Status release_sequence(SequenceSlotId slot, hipStream_t stream) = 0;
    virtual Status copy_sequence_slot(SequenceSlotId dst_slot,
                                      const IStatePool& src,
                                      SequenceSlotId src_slot,
                                      hipStream_t stream) = 0;

    virtual Status capture_checkpoint(SequenceSlotId src_slot,
                                      void* dst_checkpoint_buf,
                                      hipStream_t stream) const = 0;
    virtual Status capture_checkpoint_at_boundary(SequenceSlotId src_slot,
                                                  const IStatePool* active_pool,
                                                  SequenceSlotId active_slot,
                                                  std::uint32_t boundary,
                                                  void* dst_checkpoint_buf,
                                                  hipStream_t stream) const {
        (void)active_pool;
        (void)active_slot;
        (void)boundary;
        return capture_checkpoint(src_slot, dst_checkpoint_buf, stream);
    }
    virtual Status restore_checkpoint(SequenceSlotId dst_slot,
                                      const void* src_checkpoint_buf,
                                      hipStream_t stream) = 0;
    virtual Status restore_checkpoint_at_boundary(SequenceSlotId dst_slot,
                                                  std::uint32_t boundary,
                                                  const void* src_checkpoint_buf,
                                                  hipStream_t stream) {
        (void)boundary;
        return restore_checkpoint(dst_slot, src_checkpoint_buf, stream);
    }
    virtual void normalize_checkpoint_for_tier(std::uint32_t boundary,
                                               void* checkpoint_buf) const noexcept {
        (void)boundary;
        (void)checkpoint_buf;
    }

    virtual Result<std::unique_ptr<IStatePool>> create_capture_clone(
        gpu::GpuArena& arena,
        std::uint32_t capture_slots) const = 0;

    virtual Result<std::unique_ptr<ISpecStateHistory>> create_spec_history(
        gpu::GpuArena& arena,
        std::uint32_t max_verify_rows) const = 0;

    virtual Status shutdown() noexcept = 0;
};

class SpecStateHistorySet {
public:
    SpecStateHistorySet() = default;
    ~SpecStateHistorySet() noexcept;
    SpecStateHistorySet(const SpecStateHistorySet&) = delete;
    SpecStateHistorySet& operator=(const SpecStateHistorySet&) = delete;
    SpecStateHistorySet(SpecStateHistorySet&&) noexcept = default;
    SpecStateHistorySet& operator=(SpecStateHistorySet&&) noexcept = default;

    Status add(std::unique_ptr<ISpecStateHistory> history);
    ISpecStateHistory* find(std::uint32_t state_id) noexcept;
    const ISpecStateHistory* find(std::uint32_t state_id) const noexcept;
    std::span<const std::unique_ptr<ISpecStateHistory>> all() const noexcept { return histories_; }
    void populate_spec_history_views(kernel::StateViewTable& table) const noexcept;
    Status restore_all(SequenceSlotId dst_slot, std::uint32_t row, hipStream_t stream);
    Status shutdown() noexcept;

private:
    std::vector<std::unique_ptr<ISpecStateHistory>> histories_;
};

class StatePoolSet {
public:
    StatePoolSet() = default;
    ~StatePoolSet() noexcept;
    StatePoolSet(const StatePoolSet&) = delete;
    StatePoolSet& operator=(const StatePoolSet&) = delete;
    StatePoolSet(StatePoolSet&&) noexcept = default;
    StatePoolSet& operator=(StatePoolSet&&) noexcept = default;

    Status add_pool(std::unique_ptr<IStatePool> pool);
    void remove_pool(std::uint32_t state_id) noexcept;
    IStatePool* find(std::uint32_t state_id) noexcept;
    const IStatePool* find(std::uint32_t state_id) const noexcept;
    std::span<const std::unique_ptr<IStatePool>> all_pools() const noexcept { return pools_; }
    bool empty() const noexcept { return pools_.empty(); }

    Status initialize_all(SequenceSlotId slot, hipStream_t stream);
    Status reset_all(SequenceSlotId slot, hipStream_t stream);
    Status reset_where(SequenceSlotId slot,
                       StateTrait trait,
                       bool exclude_primary_gdn,
                       hipStream_t stream);
    Status release_all(SequenceSlotId slot, hipStream_t stream);
    Status copy_all_slots(SequenceSlotId dst_slot,
                          const StatePoolSet& src,
                          SequenceSlotId src_slot,
                          hipStream_t stream);

    std::size_t checkpoint_bundle_bytes() const noexcept;
    CheckpointBundle make_checkpoint_layout(std::byte* base) const;
    Status capture_all_checkpoints(SequenceSlotId slot,
                                   const CheckpointBundle& dst,
                                   hipStream_t stream) const;
    Status capture_all_checkpoints_at_boundary(SequenceSlotId slot,
                                               const StatePoolSet* active_pools,
                                               SequenceSlotId active_slot,
                                               std::uint32_t boundary,
                                               const CheckpointBundle& dst,
                                               hipStream_t stream) const;
    Status restore_all_checkpoints(SequenceSlotId slot,
                                   const CheckpointBundle& src,
                                   hipStream_t stream);
    Status restore_all_checkpoints_at_boundary(SequenceSlotId slot,
                                               std::uint32_t boundary,
                                               const CheckpointBundle& src,
                                               hipStream_t stream);
    void normalize_checkpoints_for_tier(std::uint32_t boundary,
                                        const CheckpointBundle& bundle) const noexcept;

    Result<StatePoolSet> create_capture_clone_set(gpu::GpuArena& arena,
                                                  std::uint32_t capture_slots) const;
    Result<SpecStateHistorySet> create_spec_histories(gpu::GpuArena& arena,
                                                      std::uint32_t max_verify_rows) const;

    void populate_device_views(kernel::StateViewTable& table) const noexcept;
    void populate_prefix_capture_views(kernel::StateViewTable& table) const noexcept;

    Status shutdown() noexcept;

private:
    std::vector<std::unique_ptr<IStatePool>> pools_;
};

std::unique_ptr<IStatePool> wrap_paged_kv_pool(PagedKVPool& pool);
std::unique_ptr<IStatePool> wrap_gdn_state_pool(GdnStatePool& pool);
std::unique_ptr<IStatePool> wrap_qsa_state_pool(QsaKeyStatePool& pool);
std::unique_ptr<IStatePool> wrap_ple_conv_state_pool(PleConvStatePool& pool);
std::unique_ptr<IStatePool> wrap_swa_ring_kv_pool(SwaRingKvPool& pool);

Result<std::unique_ptr<IStatePool>> create_state_pool(const StateSpec& spec,
                                                      gpu::GpuArena& arena,
                                                      std::uint32_t max_sequences);

}
