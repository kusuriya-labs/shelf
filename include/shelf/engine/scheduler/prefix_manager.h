#pragma once

#include <shelf/components/prefix/paged_radix_pool.h>
#include <shelf/core/status.h>
#include <shelf/engine/model_runner.h>

#include <cstdint>
#include <span>
#include <vector>

namespace shelf::engine::scheduler {

struct PrefixRestoreResult {
    std::uint32_t restored_tokens = 0u;
    std::int32_t next_token = -1;
    bool hit = false;
};

class PrefixManager {
 public:
    PrefixManager() = default;

    Status init(
        const inference::prefix::PagedRadixPoolConfig& pool_config,
        const inference::prefix::PagedRadixCacheConfig& cache_config = {});

    void reset_all();
    void clear_cache();

    bool can_admit(std::uint32_t prompt_len, std::uint32_t max_new_tokens) const noexcept;
    Result<std::uint32_t> acquire_slot(std::uint32_t prompt_len, std::uint32_t max_new_tokens);
    Status ensure_pages(std::uint32_t slot_id, std::uint32_t required_global_len);
    Status release_slot(std::uint32_t slot_id);

    Result<PrefixRestoreResult> restore_prefix_for_slot(
        std::uint32_t slot_id,
        std::span<const std::int32_t> prompt,
        IModelRunner& runner);

    Status capture_prefix_for_slot(
        std::uint32_t slot_id,
        std::span<const std::int32_t> tokens,
        std::int32_t next_token,
        IModelRunner& runner);

    Result<inference::prefix::PagedRadixPageCopy> make_tail_writable(std::uint32_t slot_id);

    void set_slot_seq_len(std::uint32_t slot_id, std::uint32_t seq_len) noexcept {
        pool_.set_slot_seq_len(slot_id, seq_len);
    }

    const inference::prefix::PagedRadixSlot& slot(std::uint32_t slot_id) const noexcept {
        return pool_.slot(slot_id);
    }
    inference::prefix::PagedRadixPoolStats stats() const noexcept { return pool_.stats(); }
    std::size_t prefix_entries() const noexcept { return pool_.prefix_entries(); }
    std::size_t prefix_bytes() const noexcept { return pool_.prefix_bytes(); }
    std::uint64_t prefix_evictions() const noexcept { return pool_.prefix_evictions(); }
    bool verify_invariants() const noexcept { return pool_.verify_invariants(); }
    bool initialized() const noexcept { return initialized_; }

    inference::prefix::PagedRadixPool& pool() noexcept { return pool_; }
    const inference::prefix::PagedRadixPool& pool() const noexcept { return pool_; }

 private:
    inference::prefix::PagedRadixPool pool_{};
    bool initialized_ = false;
};

}
