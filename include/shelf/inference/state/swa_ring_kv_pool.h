#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/kv_types.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>

namespace shelf {
namespace state {

inline constexpr std::size_t kSwaRingKvPoolAlignment = 256u;

struct SwaRingKvPoolLayout {
    uint32_t num_swa_layers = 0u;
    uint32_t sliding_window = 0u;
    uint32_t ring_pages = 0u;
    uint32_t page_tokens = 16u;
    uint32_t kv_heads = 0u;
    uint32_t head_dim = 0u;
    KVCacheDType dtype = KVCacheDType::BF16;
    RotG4KVCacheFormat rotg4_format{};

    static SwaRingKvPoolLayout make(
        uint32_t num_swa_layers,
        uint32_t sliding_window,
        uint32_t max_batch_rows,
        uint32_t page_tokens,
        uint32_t kv_heads,
        uint32_t head_dim,
        KVCacheDType dtype,
        RotG4KVCacheFormat rotg4_format = {}) noexcept;
};

struct SwaRingKvPoolBytes {
    std::size_t k_pool = 0u;
    std::size_t v_pool = 0u;
    std::size_t k_scales = 0u;
    std::size_t v_scales = 0u;
    std::size_t k_sink = 0u;
    std::size_t v_sink = 0u;
    std::size_t page_sink_ids = 0u;
    std::size_t block_table = 0u;

    std::size_t total_aligned() const noexcept;
};

struct SwaRingKvPoolDeviceView {
    KVCacheDType dtype = KVCacheDType::BF16;
    uint32_t max_sequences = 0u;
    uint32_t ring_pages = 0u;
    uint32_t sliding_window = 0u;
    uint32_t num_swa_layers = 0u;
    SequenceBlockTableDeviceView block_table{};
    PagedKVPoolBF16View kv_bf16{};
    PagedKVPoolFP8View kv_fp8{};
    PagedKVPoolRotG4View kv_rotg4{};
};

uint32_t swa_ring_kv_pages(
    uint32_t sliding_window,
    uint32_t max_batch_rows,
    uint32_t page_tokens) noexcept;

uint32_t swa_ring_kv_checkpoint_pages(
    uint32_t sliding_window,
    uint32_t page_tokens) noexcept;

SwaRingKvPoolBytes swa_ring_kv_pool_bytes(
    uint32_t max_sequences,
    uint32_t block_table_stride,
    const SwaRingKvPoolLayout& layout) noexcept;

class SwaRingKvPool {
 public:
    static Result<SwaRingKvPool> create(
        gpu::GpuArena& arena,
        uint32_t max_sequences,
        uint32_t block_table_stride,
        const SwaRingKvPoolLayout& layout);

    Status initialize(SequenceSlotId slot, hipStream_t stream);
    Status reset(SequenceSlotId slot, hipStream_t stream);
    Status release(SequenceSlotId slot);
    Status copy_slot_from(
        SequenceSlotId dst_slot,
        const SwaRingKvPool& src,
        SequenceSlotId src_slot,
        hipStream_t stream);

    Status gather_kv_positions(
        SequenceSlotId slot,
        uint32_t position,
        std::span<const uint32_t> rows,
        hipStream_t stream);

    Status capture_checkpoint_at_boundary(
        SequenceSlotId slot,
        uint32_t boundary,
        void* dst_checkpoint_buf,
        hipStream_t stream) const;

    Status restore_checkpoint_at_boundary(
        SequenceSlotId slot,
        uint32_t boundary,
        const void* src_checkpoint_buf,
        hipStream_t stream);

    void normalize_checkpoint_for_tier(
        uint32_t boundary,
        void* checkpoint_buf) const noexcept;

    uint32_t max_sequences() const noexcept { return max_sequences_; }
    uint32_t block_table_stride() const noexcept { return block_table_stride_; }
    uint32_t num_swa_layers() const noexcept { return layout_.num_swa_layers; }
    uint32_t sliding_window() const noexcept { return layout_.sliding_window; }
    uint32_t ring_pages() const noexcept { return layout_.ring_pages; }
    uint32_t checkpoint_pages() const noexcept { return checkpoint_pages_; }
    const SwaRingKvPoolLayout& layout() const noexcept { return layout_; }
    std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }
    std::size_t checkpoint_bytes() const noexcept { return checkpoint_bytes_; }
    SwaRingKvPoolDeviceView device_view() const noexcept { return view_; }

 private:
    gpu::Tensor k_pool_;
    gpu::Tensor v_pool_;
    gpu::Tensor k_scale_pool_;
    gpu::Tensor v_scale_pool_;
    gpu::Tensor k_sink_pool_;
    gpu::Tensor v_sink_pool_;
    gpu::Tensor d_page_sink_id_;
    gpu::Tensor block_tables_;

    uint32_t max_sequences_ = 0u;
    uint32_t block_table_stride_ = 0u;
    uint32_t total_pages_ = 0u;
    uint32_t checkpoint_pages_ = 0u;
    uint32_t sink_slots_ = 0u;
    uint32_t sink_slot_tokens_ = 0u;
    SwaRingKvPoolLayout layout_{};
    SwaRingKvPoolDeviceView view_{};

    std::size_t k_bytes_per_page_ = 0u;
    std::size_t v_bytes_per_page_ = 0u;
    std::size_t scale_bytes_per_page_ = 0u;
    std::size_t sink_bytes_per_slot_ = 0u;
    std::size_t ckpt_k_offset_ = 0u;
    std::size_t ckpt_v_offset_ = 0u;
    std::size_t ckpt_ks_offset_ = 0u;
    std::size_t ckpt_vs_offset_ = 0u;
    std::size_t ckpt_ksink_offset_ = 0u;
    std::size_t ckpt_vsink_offset_ = 0u;
    std::size_t checkpoint_bytes_ = 0u;
    std::size_t reserved_bytes_ = 0u;

    SwaRingKvPool() = default;
};

}
}
