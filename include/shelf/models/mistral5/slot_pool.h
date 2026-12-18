#pragma once

#include <shelf/core/status.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/runtime/speculative_budget.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::mistral5 {

inline constexpr std::uint32_t kMistral5MaxConcurrentRequests = 16u;
inline constexpr std::uint32_t kMistral5MaxBatchRows = 64u;

struct SlotPoolStats {
    std::uint32_t page_tokens = kDcpPageSize;
    std::uint32_t total_pages = 0u;
    std::uint32_t used_pages = 0u;
    std::uint32_t free_pages = 0u;
    std::uint32_t active_slots = 0u;
    std::uint32_t max_slots = 1u;
    std::uint32_t overcommit_pages = 0u;
    bool banker_safe = true;
};

struct SlotState {
    bool active = false;
    std::uint32_t prompt_len = 0u;
    std::uint32_t seq_len = 0u;
    std::uint32_t mtp_seq_len = 0u;
    std::uint32_t max_new_tokens = 0u;
    bool mtp_synced = false;
    std::vector<std::int32_t> pending_mtp_tokens;
    runtime::SpecSessionBudgetState budget_state{};
    std::array<std::vector<std::int32_t>, kMaxTpRanks> local_pages{};
};

class SlotPagePool {
public:
    SlotPagePool() = default;

    Status init(
        std::uint32_t max_slots,
        std::uint32_t max_seq_len,
        std::uint32_t page_size,
        std::uint32_t dcp_world,
        std::uint32_t total_local_pages_per_rank);

    void reset_all();

    bool can_admit(std::uint32_t prompt_len, std::uint32_t max_new_tokens) const noexcept;
    Result<std::uint32_t> acquire_slot(std::uint32_t prompt_len, std::uint32_t max_new_tokens);
    Status ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len);
    Status release_slot(std::uint32_t slot_id);

    std::uint32_t max_slots() const noexcept { return max_slots_; }
    std::uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    std::uint32_t page_size() const noexcept { return page_size_; }
    std::uint32_t dcp_world() const noexcept { return dcp_world_; }
    std::uint32_t total_local_pages() const noexcept { return total_local_pages_; }
    std::uint32_t max_local_pages_per_slot() const noexcept { return max_local_pages_per_slot_; }
    std::uint32_t active_slots() const noexcept { return active_slots_; }

    const SlotState& slot(std::uint32_t slot_id) const noexcept { return slots_[slot_id]; }
    SlotState& slot(std::uint32_t slot_id) noexcept { return slots_[slot_id]; }

    bool uses_page_table() const noexcept { return max_slots_ > 1u && active_slots_ != 0u; }
    bool valid_decode_lane(std::uint32_t id, std::uint32_t remaining, std::uint32_t seen) const noexcept {
        if (id >= slots_.size() || (seen & (1u << id)) != 0u || remaining == 0u) return false;
        const auto& s = slots_[id];
        return s.active && s.seq_len >= s.prompt_len && s.seq_len < s.prompt_len + s.max_new_tokens &&
               remaining <= s.prompt_len + s.max_new_tokens - s.seq_len;
    }

    bool page_table_dirty(std::uint32_t rank) const noexcept {
        return rank < dcp_world_ && dirty_[rank];
    }
    void clear_page_table_dirty(std::uint32_t rank) noexcept {
        if (rank < dcp_world_) dirty_[rank] = false;
    }
    void fill_host_page_table(std::uint32_t rank, std::span<std::int32_t> out) const noexcept;
    SlotPoolStats stats() const noexcept;

private:
    std::uint32_t needed_local_pages(std::uint32_t global_len, std::uint32_t rank) const noexcept;
    bool banker_safe_with_extra(std::uint32_t extra_prompt_len, std::uint32_t extra_max_new) const noexcept;

    std::uint32_t max_slots_ = 1u;
    std::uint32_t max_seq_len_ = 0u;
    std::uint32_t page_size_ = kDcpPageSize;
    std::uint32_t dcp_world_ = 1u;
    std::uint32_t total_local_pages_ = 0u;
    std::uint32_t max_local_pages_per_slot_ = 0u;
    std::uint32_t active_slots_ = 0u;

    std::vector<SlotState> slots_;
    std::array<std::vector<std::int32_t>, kMaxTpRanks> free_pages_{};
    std::array<std::uint32_t, kMaxTpRanks> used_local_pages_{};
    std::array<bool, kMaxTpRanks> dirty_{};
};

}
