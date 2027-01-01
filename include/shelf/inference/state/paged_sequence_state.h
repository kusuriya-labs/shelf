#pragma once

#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/state_pool.h>
#include <shelf/runtime/request_handle.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <hip/hip_runtime.h>
#include <span>
#include <vector>
#include <cstddef>
#include <cstdint>

namespace shelf {
namespace state {

struct PagedSequenceState {
    PagedSequenceState() noexcept
        : slot(kInvalidSlot),
          generation(0),
          position(0),
          max_seq_len(0),
          mrope_delta(0),
          has_multimodal(false),
          poisoned_(false) {}

    PagedSequenceState(const PagedSequenceState&) = delete;
    PagedSequenceState& operator=(const PagedSequenceState&) = delete;
    PagedSequenceState& operator=(PagedSequenceState&&) = delete;

    PagedSequenceState(PagedSequenceState&& other) noexcept
        : slot(std::exchange(other.slot, kInvalidSlot)),
          generation(std::exchange(other.generation, 0)),
          position(std::exchange(other.position, 0)),
          max_seq_len(std::exchange(other.max_seq_len, 0)),
          mrope_delta(std::exchange(other.mrope_delta, 0)),
          has_multimodal(std::exchange(other.has_multimodal, false)),
          block_table(std::move(other.block_table)),
          kv_pool_(std::exchange(other.kv_pool_, nullptr)),
          seq_pool_(std::exchange(other.seq_pool_, nullptr)),
          recurrent_pool_(std::exchange(other.recurrent_pool_, nullptr)),
          state_pools_(std::exchange(other.state_pools_, nullptr)),
          max_blocks_(std::exchange(other.max_blocks_, 0)),
          ring_blocks_(std::exchange(other.ring_blocks_, 0)),
          evict_cursor_(std::exchange(other.evict_cursor_, 0)),
          poisoned_(std::exchange(other.poisoned_, false)) {}

    SequenceSlotId slot;
    uint32_t generation;
    uint32_t position;
    uint32_t max_seq_len;
    int32_t mrope_delta;
    bool has_multimodal;

    std::vector<PageId> block_table;

    ::shelf::runtime::RequestHandle request_handle() const noexcept {
        return ::shelf::runtime::RequestHandle{
            .slot = slot,
            .generation = generation,
        };
    }

    bool is_allocated() const noexcept { return slot != kInvalidSlot; }
    bool is_usable() const noexcept {
        return is_allocated() && generation != 0u && !poisoned_;
    }
    bool is_poisoned() const noexcept { return poisoned_; }
    bool is_ring() const noexcept { return ring_blocks_ != 0u; }

    bool in_rotg4_sink() const noexcept {
        if (kv_pool_ == nullptr) return false;
        if (kv_pool_->dtype() == KVCacheDType::ROTG4) {
            return position < kv_pool_->rotg4_format().sink_tokens;
        }
        if (kv_pool_->dtype() == KVCacheDType::SR_KV) {
            return position < kv_pool_->sr_kv_format().sink_tokens;
        }
        return false;
    }

    void mark_poisoned() noexcept {
        poisoned_ = true;
    }

    PagedKVPool* kv_pool() const noexcept { return kv_pool_; }
    StatePoolSet* state_pools() const noexcept { return state_pools_; }

    Status append_pages(std::span<const PageId> pages,
                        std::span<const uint8_t> owned,
                        hipStream_t stream);

 private:
    PagedKVPool* kv_pool_ = nullptr;
    SequenceSlotPool* seq_pool_ = nullptr;
    GdnStatePool* recurrent_pool_ = nullptr;
    StatePoolSet* state_pools_ = nullptr;
    uint32_t max_blocks_ = 0;
    uint32_t ring_blocks_ = 0;
    uint32_t evict_cursor_ = 0;
    bool poisoned_ = false;

    friend Result<PagedSequenceState> create_paged_sequence_state(
        SequenceSlotPool& seq_pool,
        GdnStatePool& recurrent_pool,
        PagedKVPool& kv_pool,
        uint32_t max_seq_len,
        hipStream_t stream,
        uint32_t ring_blocks, uint32_t pinned_ring_blocks);

    friend Result<PagedSequenceState> create_paged_sequence_state(
        SequenceSlotPool& seq_pool,
        StatePoolSet& state_pools,
        PagedKVPool& kv_pool,
        uint32_t max_seq_len,
        hipStream_t stream,
        uint32_t ring_blocks);

    friend Status release_paged_sequence_state(PagedSequenceState& seq, hipStream_t stream);

    friend Status reserve_sequence_append(
        PagedSequenceState& seq,
        uint32_t append_tokens,
        hipStream_t stream);

    friend Status rollback_sequence_append(
        PagedSequenceState& seq,
        uint32_t old_block_count,
        hipStream_t stream);

    friend Status import_sequence_block_table(
        PagedSequenceState& dst,
        const PagedSequenceState& src,
        hipStream_t stream);

    friend Status commit_sequence_append(
        PagedSequenceState& seq,
        ::shelf::runtime::RequestHandle expected_handle,
        uint32_t committed_tokens);

    friend Status validate_sequence_append_commit(
        const PagedSequenceState& seq,
        ::shelf::runtime::RequestHandle expected_handle,
        uint32_t committed_tokens);

    friend void runtime_install_sequence_state(
        PagedSequenceState& dst,
        PagedSequenceState&& src);
};

Result<PagedSequenceState> create_paged_sequence_state(
    SequenceSlotPool& seq_pool,
    GdnStatePool& recurrent_pool,
    PagedKVPool& kv_pool,
    uint32_t max_seq_len,
    hipStream_t stream,
    uint32_t ring_blocks = 0u, uint32_t pinned_ring_blocks = 0u);

Result<PagedSequenceState> create_paged_sequence_state(
    SequenceSlotPool& seq_pool,
    StatePoolSet& state_pools,
    PagedKVPool& kv_pool,
    uint32_t max_seq_len,
    hipStream_t stream,
    uint32_t ring_blocks = 0u);

Status release_paged_sequence_state(PagedSequenceState& seq, hipStream_t stream);

Status reserve_sequence_append(
    PagedSequenceState& seq,
    uint32_t append_tokens,
    hipStream_t stream);

Status rollback_sequence_append(
    PagedSequenceState& seq,
    uint32_t old_block_count,
    hipStream_t stream);

Status import_sequence_block_table(
    PagedSequenceState& dst,
    const PagedSequenceState& src,
    hipStream_t stream);

Status commit_sequence_append(
    PagedSequenceState& seq,
    ::shelf::runtime::RequestHandle expected_handle,
    uint32_t committed_tokens);

Status validate_sequence_append_commit(
    const PagedSequenceState& seq,
    ::shelf::runtime::RequestHandle expected_handle,
    uint32_t committed_tokens);

void runtime_install_sequence_state(
    PagedSequenceState& dst,
    PagedSequenceState&& src);

}

}
