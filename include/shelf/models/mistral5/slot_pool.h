#pragma once

#include <shelf/core/status.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/runtime/speculative_budget.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf::mistral5 {

inline constexpr std::uint32_t kMistral5MaxConcurrentRequests = 16u;
inline constexpr std::uint32_t kMistral5MaxBatchRows = 64u;

struct SlotPoolStats {
    std::uint32_t page_tokens = kDcpPageSize;
    std::uint32_t total_pages = 0u;
    std::uint32_t used_pages = 0u;
    std::uint32_t cached_pages = 0u;
    std::uint32_t free_pages = 0u;
    std::uint32_t active_slots = 0u;
    std::uint32_t max_slots = 1u;
    std::uint32_t overcommit_pages = 0u;
    bool banker_safe = true;
};

struct RadixConfig {
    std::uint32_t max_entries = 0;
    std::uint32_t save_interval = 4096;
    std::size_t host_bytes = 8ull << 30;
};

struct PrefixCheckpoint {
    std::array<std::vector<std::int32_t>, kMaxTpRanks> pages;
    std::vector<std::byte> state;
    std::uint32_t position = 0;
    std::int32_t next_token = -1;
    std::size_t charge = 0;
    std::uint64_t last_used = 0;
};

struct PageCopy {
    std::uint32_t rank = 0;
    std::int32_t src = -1;
    std::int32_t dst = -1;
};

struct SlotState {
    std::uint32_t restored_tokens = 0;
    bool active = false;
    std::uint32_t prompt_len = 0u;
    std::uint32_t seq_len = 0u;
    std::uint32_t mtp_seq_len = 0u;
    std::uint32_t max_new_tokens = 0u;
    bool mtp_synced = false;
    std::uint8_t gdp_ring_idx = 0u;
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
    void configure_prefix_cache(RadixConfig config);
    void clear_prefix_cache();
    const RadixConfig& prefix_config() const noexcept { return prefix_config_; }
    std::size_t prefix_entries() const noexcept { return entries_.size(); }
    std::size_t prefix_bytes() const noexcept { return prefix_bytes_; }
    std::uint64_t prefix_evictions() const noexcept { return evictions_; }
    const PrefixCheckpoint* attach_prefix(std::uint32_t slot, std::span<const std::int32_t> prompt);
    bool reserve_prefix(std::span<const std::int32_t> tokens, std::size_t bytes,
                        std::vector<std::byte>* reuse = nullptr);
    void save_prefix(std::uint32_t slot, std::span<const std::int32_t> tokens,
                     std::int32_t next_token, std::vector<std::byte> state);
    Result<PageCopy> make_tail_writable(std::uint32_t slot);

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

    bool uses_page_table() const noexcept { return (max_slots_ > 1u || prefix_config_.max_entries) && active_slots_ != 0u; }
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

    struct RadixNode {
        RadixNode* parent = nullptr;
        std::vector<std::int32_t> edge;
        std::vector<std::unique_ptr<RadixNode>> children;
        std::unique_ptr<PrefixCheckpoint> checkpoint;
    };
    RadixNode* walk(std::span<const std::int32_t> tokens, bool insert);
    void drop_page(std::uint32_t rank, std::int32_t page);
    void evict_lru(std::vector<std::byte>* reuse = nullptr);
    RadixConfig prefix_config_{};
    RadixNode root_{};
    std::vector<RadixNode*> entries_;
    std::uint64_t clock_ = 0;
    std::uint64_t evictions_ = 0;
    std::size_t prefix_bytes_ = 0;
    std::array<std::vector<std::uint32_t>, kMaxTpRanks> refs_{};
    std::array<std::vector<std::uint8_t>, kMaxTpRanks> active_refs_{};
    std::uint32_t active_pages_ = 0;
    std::vector<SlotState> slots_;
    std::array<std::vector<std::int32_t>, kMaxTpRanks> free_pages_{};
    std::array<std::uint32_t, kMaxTpRanks> used_local_pages_{};
    std::array<bool, kMaxTpRanks> dirty_{};
};

}
