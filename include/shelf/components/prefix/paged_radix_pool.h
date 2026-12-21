#pragma once

#include <shelf/core/status.h>
#include <shelf/components/prefix/prefix_retention.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf::inference::prefix {

inline constexpr std::uint32_t kPagedRadixMaxRanks = 4u;
inline constexpr std::uint32_t kPagedRadixMaxSlots = 32u;

enum class PageDistributionMode : std::uint8_t {
    Replicated = 0u,
    RoundRobinModulo = 1u,
};

struct PagedRadixPoolConfig {
    std::uint32_t max_slots = 1u;
    std::uint32_t max_seq_len = 0u;
    std::uint32_t max_seq_len_cap = 8388608u;
    std::uint32_t page_size = 16u;
    std::uint32_t world_size = 1u;
    std::uint32_t total_local_pages_per_rank = 0u;
    PageDistributionMode distribution = PageDistributionMode::Replicated;
};

struct PagedRadixCacheConfig {
    std::uint32_t max_entries = 0u;
    std::uint32_t save_interval = kDefaultPrefixSaveInterval;
    std::size_t host_bytes = 8ull << 30;
    PrefixCachePolicy policy = PrefixCachePolicy::KeepAll;
};

struct PagedRadixPoolStats {
    std::uint32_t page_tokens = 16u;
    std::uint32_t total_pages = 0u;
    std::uint32_t used_pages = 0u;
    std::uint32_t cached_pages = 0u;
    std::uint32_t free_pages = 0u;
    std::uint32_t active_slots = 0u;
    std::uint32_t max_slots = 1u;
    std::uint32_t overcommit_pages = 0u;
    bool banker_safe = true;
};

struct PagedRadixCheckpoint {
    std::array<std::vector<std::int32_t>, kPagedRadixMaxRanks> pages;
    std::vector<std::byte> state;
    std::uint32_t position = 0u;
    std::int32_t next_token = -1;
    std::size_t charge = 0u;
    std::uint64_t last_used = 0u;
};

struct PagedRadixPageCopy {
    std::uint32_t rank = 0u;
    std::int32_t src = -1;
    std::int32_t dst = -1;
};

struct PagedRadixSlot {
    std::uint32_t restored_tokens = 0u;
    bool active = false;
    std::uint32_t prompt_len = 0u;
    std::uint32_t seq_len = 0u;
    std::uint32_t max_new_tokens = 0u;
    std::array<std::vector<std::int32_t>, kPagedRadixMaxRanks> local_pages{};
};

class PagedRadixPool {
public:
    PagedRadixPool() = default;

    Status init(const PagedRadixPoolConfig& config);
    void reset_all();

    void configure_prefix_cache(PagedRadixCacheConfig config);
    void clear_prefix_cache();
    const PagedRadixCacheConfig& prefix_config() const noexcept { return prefix_config_; }
    std::size_t prefix_entries() const noexcept { return entries_.size(); }
    std::size_t prefix_bytes() const noexcept { return prefix_bytes_; }
    std::uint64_t prefix_evictions() const noexcept { return evictions_; }

    const PagedRadixCheckpoint* attach_prefix(
        std::uint32_t slot_id, std::span<const std::int32_t> prompt);
    bool reserve_prefix(std::span<const std::int32_t> tokens, std::size_t bytes,
                        std::vector<std::byte>* reuse = nullptr);
    void save_prefix(std::uint32_t slot_id, std::span<const std::int32_t> tokens,
                     std::int32_t next_token, std::vector<std::byte> state);
    Result<PagedRadixPageCopy> make_tail_writable(std::uint32_t slot_id);

    bool can_admit(std::uint32_t prompt_len, std::uint32_t max_new_tokens) const noexcept;
    Result<std::uint32_t> acquire_slot(std::uint32_t prompt_len, std::uint32_t max_new_tokens);
    Status ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len);
    Status release_slot(std::uint32_t slot_id);

    void set_slot_seq_len(std::uint32_t slot_id, std::uint32_t seq_len) noexcept {
        if (slot_id < slots_.size()) {
            slots_[slot_id].seq_len = seq_len;
        }
    }

    std::uint32_t max_slots() const noexcept { return max_slots_; }
    std::uint32_t max_seq_len() const noexcept { return max_seq_len_; }
    std::uint32_t page_size() const noexcept { return page_size_; }
    std::uint32_t world_size() const noexcept { return world_size_; }
    PageDistributionMode distribution() const noexcept { return distribution_; }
    std::uint32_t total_local_pages() const noexcept { return total_local_pages_; }
    std::uint32_t max_local_pages_per_slot() const noexcept { return max_local_pages_per_slot_; }
    std::uint32_t active_slots() const noexcept { return active_slots_; }

    const PagedRadixSlot& slot(std::uint32_t slot_id) const noexcept { return slots_[slot_id]; }
    PagedRadixSlot& slot(std::uint32_t slot_id) noexcept { return slots_[slot_id]; }

    bool page_table_dirty(std::uint32_t rank) const noexcept {
        return rank < world_size_ && dirty_[rank];
    }
    void clear_page_table_dirty(std::uint32_t rank) noexcept {
        if (rank < world_size_) dirty_[rank] = false;
    }
    void fill_host_page_table(std::uint32_t rank, std::span<std::int32_t> out) const noexcept;
    PagedRadixPoolStats stats() const noexcept;
    bool verify_invariants() const noexcept;

    std::uint32_t needed_local_pages(std::uint32_t global_len, std::uint32_t rank) const noexcept;

private:
    struct RadixNode {
        RadixNode* parent = nullptr;
        std::vector<std::int32_t> edge;
        std::vector<std::unique_ptr<RadixNode>> children;
        std::unique_ptr<PagedRadixCheckpoint> checkpoint;
    };

    bool banker_safe_with_extra(std::uint32_t extra_prompt_len,
                                std::uint32_t extra_max_new) const noexcept;
    RadixNode* walk(std::span<const std::int32_t> tokens, bool insert);
    void drop_page(std::uint32_t rank, std::int32_t page);
    void evict_node(std::vector<RadixNode*>::iterator it, std::vector<std::byte>* reuse = nullptr);
    void evict_lru(std::vector<std::byte>* reuse = nullptr);
    void prune_branch(RadixNode* tip);

    std::uint32_t max_slots_ = 1u;
    std::uint32_t max_seq_len_ = 0u;
    std::uint32_t page_size_ = 16u;
    std::uint32_t world_size_ = 1u;
    PageDistributionMode distribution_ = PageDistributionMode::Replicated;
    std::uint32_t total_local_pages_ = 0u;
    std::uint32_t max_local_pages_per_slot_ = 0u;
    std::uint32_t active_slots_ = 0u;

    PagedRadixCacheConfig prefix_config_{};
    RadixNode root_{};
    std::vector<RadixNode*> entries_;
    std::uint64_t clock_ = 0u;
    std::uint64_t evictions_ = 0u;
    std::size_t prefix_bytes_ = 0u;
    std::array<std::vector<std::uint32_t>, kPagedRadixMaxRanks> refs_{};
    std::array<std::vector<std::uint8_t>, kPagedRadixMaxRanks> active_refs_{};
    std::uint32_t active_pages_ = 0u;
    std::vector<PagedRadixSlot> slots_;
    std::array<std::vector<std::int32_t>, kPagedRadixMaxRanks> free_pages_{};
    std::array<std::uint32_t, kPagedRadixMaxRanks> used_local_pages_{};
    std::array<bool, kPagedRadixMaxRanks> dirty_{};
};

}
