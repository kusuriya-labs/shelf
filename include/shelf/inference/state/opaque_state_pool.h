#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/paged_types.h>
#include <hip/hip_runtime.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <vector>

namespace shelf::state {

enum class StateLifetime : std::uint8_t {
    PerSequenceFixed = 0u,
    PerSequencePaged = 1u,
};

inline constexpr std::uint32_t kDefaultOpaqueStateAlignment = 256u;

struct StateSlotSpec {
    std::uint32_t channel_id = 0u;
    std::uint64_t bytes_per_slot = 0u;
    std::uint32_t alignment = kDefaultOpaqueStateAlignment;
    StateLifetime lifetime = StateLifetime::PerSequenceFixed;
    bool prefix_cache_serializable = false;
};

struct OpaqueSlotHandle {
    void* device_ptr = nullptr;
    std::uint64_t bytes = 0u;
    std::uint32_t channel_id = 0u;
    SequenceSlotId seq_id = kInvalidSlot;

    constexpr bool valid() const noexcept {
        return device_ptr != nullptr && bytes > 0u && seq_id != kInvalidSlot;
    }
};

static_assert(std::is_trivially_copyable_v<OpaqueSlotHandle>);

struct OpaqueChannelLayout {
    StateSlotSpec spec{};
    std::uint64_t slot_stride_bytes = 0u;
    std::uint64_t channel_offset_bytes = 0u;
    std::uint64_t channel_total_bytes = 0u;
    std::uint64_t export_offset_bytes = 0u;
};

struct OpaqueStatePoolLayout {
    std::vector<OpaqueChannelLayout> channels;
    std::uint64_t total_bytes = 0u;
    std::uint64_t max_alignment = kDefaultOpaqueStateAlignment;
    std::uint64_t prefix_cache_export_bytes = 0u;
    std::uint32_t max_sequences = 0u;
};

class OpaqueStatePool {
 public:
    static Result<OpaqueStatePoolLayout> compute_layout(
        std::span<const StateSlotSpec> specs,
        std::uint32_t max_sequences);

    static Result<OpaqueStatePool> create(
        gpu::GpuArena& arena,
        std::span<const StateSlotSpec> specs,
        std::uint32_t max_sequences);

    OpaqueStatePool() = default;
    ~OpaqueStatePool() noexcept = default;

    OpaqueStatePool(const OpaqueStatePool&) = delete;
    OpaqueStatePool& operator=(const OpaqueStatePool&) = delete;

    OpaqueStatePool(OpaqueStatePool&& other) noexcept;
    OpaqueStatePool& operator=(OpaqueStatePool&& other) noexcept;

    Status allocate(SequenceSlotId seq_id);
    Status release(SequenceSlotId seq_id);
    bool is_allocated(SequenceSlotId seq_id) const noexcept;

    OpaqueSlotHandle slot_handle(
        std::uint32_t channel_id,
        SequenceSlotId seq_id) const noexcept;

    Status reset_slot(SequenceSlotId seq_id, hipStream_t stream);
    Status reset_channel_slot(
        std::uint32_t channel_id,
        SequenceSlotId seq_id,
        hipStream_t stream);

    Status copy_slot(
        SequenceSlotId dst_seq_id,
        SequenceSlotId src_seq_id,
        hipStream_t stream);

    Status copy_slot_from(
        SequenceSlotId dst_seq_id,
        const OpaqueStatePool& src,
        SequenceSlotId src_seq_id,
        hipStream_t stream);

    Status copy_slot_range(
        std::uint32_t channel_id,
        SequenceSlotId dst_seq_id,
        std::uint64_t dst_offset_bytes,
        SequenceSlotId src_seq_id,
        std::uint64_t src_offset_bytes,
        std::uint64_t bytes,
        hipStream_t stream);

    Status export_slot_to_host(
        SequenceSlotId seq_id,
        void* host_buf,
        std::size_t host_buf_bytes,
        hipStream_t stream) const;

    Status import_slot_from_host(
        SequenceSlotId seq_id,
        const void* host_buf,
        std::size_t host_buf_bytes,
        hipStream_t stream);

    Status shutdown() noexcept;
    bool is_shutdown() const noexcept { return shutdown_; }

    int device() const noexcept { return device_; }
    std::uint32_t max_sequences() const noexcept { return max_sequences_; }
    std::uint32_t num_used_slots() const noexcept { return used_slots_; }
    std::uint32_t num_free_slots() const noexcept { return max_sequences_ - used_slots_; }
    std::uint64_t reserved_bytes() const noexcept { return layout_.total_bytes; }
    std::uint64_t prefix_cache_export_bytes() const noexcept {
        return layout_.prefix_cache_export_bytes;
    }
    const OpaqueStatePoolLayout& layout() const noexcept { return layout_; }
    const OpaqueChannelLayout* find_channel(std::uint32_t channel_id) const noexcept;

 private:
    static constexpr std::size_t kFastChannelLutSize = 64u;
    static constexpr std::uint32_t kInvalidChannelIndex = 0xFFFFFFFFu;

    std::uint32_t channel_index(std::uint32_t channel_id) const noexcept;
    std::byte* slot_ptr_unchecked(
        const OpaqueChannelLayout& channel,
        SequenceSlotId seq_id) const noexcept;

    std::byte* base_ptr_ = nullptr;
    std::size_t backing_bytes_ = 0u;
    int device_ = -1;
    std::uint32_t max_sequences_ = 0u;
    std::uint32_t used_slots_ = 0u;
    bool shutdown_ = true;
    OpaqueStatePoolLayout layout_{};
    std::vector<std::uint8_t> allocated_;
    std::array<std::uint32_t, kFastChannelLutSize> fast_channel_lut_{};
};

}
