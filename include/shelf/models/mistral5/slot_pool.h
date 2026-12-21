#pragma once

#include <shelf/core/status.h>
#include <shelf/components/prefix/paged_radix_pool.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/components/spec/speculative_budget.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::mistral5 {

inline constexpr std::uint32_t kMistral5MaxConcurrentRequests = 32u;
inline constexpr std::uint32_t kMistral5MaxBatchRows = 64u;

using SlotPoolStats = inference::prefix::PagedRadixPoolStats;
using PrefixCheckpoint = inference::prefix::PagedRadixCheckpoint;
using PageCopy = inference::prefix::PagedRadixPageCopy;

struct RadixConfig {
    std::uint32_t max_entries = 0;
    std::uint32_t save_interval = 4096;
    std::size_t host_bytes = 8ull << 30;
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
    std::size_t prefix_entries() const noexcept { return pool_.prefix_entries(); }
    std::size_t prefix_bytes() const noexcept { return pool_.prefix_bytes(); }
    std::uint64_t prefix_evictions() const noexcept { return pool_.prefix_evictions(); }
    const PrefixCheckpoint* attach_prefix(std::uint32_t slot, std::span<const std::int32_t> prompt);
    bool reserve_prefix(std::span<const std::int32_t> tokens, std::size_t bytes,
                        std::vector<std::byte>* reuse = nullptr);
    void save_prefix(std::uint32_t slot, std::span<const std::int32_t> tokens,
                     std::int32_t next_token, std::vector<std::byte> state);
    Result<PageCopy> make_tail_writable(std::uint32_t slot);

    bool can_admit(std::uint32_t prompt_len, std::uint32_t max_new_tokens) const noexcept {
        return pool_.can_admit(prompt_len, max_new_tokens);
    }
    Result<std::uint32_t> acquire_slot(std::uint32_t prompt_len, std::uint32_t max_new_tokens);
    Status ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len);
    Status release_slot(std::uint32_t slot_id);

    std::uint32_t max_slots() const noexcept { return pool_.max_slots(); }
    std::uint32_t max_seq_len() const noexcept { return pool_.max_seq_len(); }
    std::uint32_t page_size() const noexcept { return pool_.page_size(); }
    std::uint32_t dcp_world() const noexcept { return pool_.world_size(); }
    std::uint32_t total_local_pages() const noexcept { return pool_.total_local_pages(); }
    std::uint32_t max_local_pages_per_slot() const noexcept { return pool_.max_local_pages_per_slot(); }
    std::uint32_t active_slots() const noexcept { return pool_.active_slots(); }

    const SlotState& slot(std::uint32_t slot_id) const noexcept { return slots_[slot_id]; }
    SlotState& slot(std::uint32_t slot_id) noexcept { return slots_[slot_id]; }

    bool uses_page_table() const noexcept {
        return (pool_.max_slots() > 1u || prefix_config_.max_entries) && pool_.active_slots() != 0u;
    }
    bool valid_decode_lane(std::uint32_t id, std::uint32_t remaining, std::uint32_t seen) const noexcept {
        if (id >= slots_.size() || (seen & (1u << id)) != 0u || remaining == 0u) return false;
        const auto& s = slots_[id];
        return s.active && s.seq_len >= s.prompt_len && s.seq_len < s.prompt_len + s.max_new_tokens &&
               remaining <= s.prompt_len + s.max_new_tokens - s.seq_len;
    }

    bool page_table_dirty(std::uint32_t rank) const noexcept {
        return pool_.page_table_dirty(rank);
    }
    void clear_page_table_dirty(std::uint32_t rank) noexcept {
        pool_.clear_page_table_dirty(rank);
    }
    void fill_host_page_table(std::uint32_t rank, std::span<std::int32_t> out) const noexcept {
        pool_.fill_host_page_table(rank, out);
    }
    SlotPoolStats stats() const noexcept { return pool_.stats(); }

private:
    void sync_slot_from_pool(std::uint32_t slot_id);

    inference::prefix::PagedRadixPool pool_{};
    RadixConfig prefix_config_{};
    std::vector<SlotState> slots_;
};

}
