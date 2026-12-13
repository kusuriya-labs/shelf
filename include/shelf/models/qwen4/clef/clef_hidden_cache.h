#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <list>
#include <span>
#include <unordered_map>
#include <vector>

namespace shelf::qwen4::clef {

struct ClefPageKey {
    std::uint64_t lo = 0;
    std::uint64_t hi = 0;

    bool operator==(const ClefPageKey& other) const noexcept {
        return lo == other.lo && hi == other.hi;
    }
};

struct ClefPageKeyHash {
    std::size_t operator()(const ClefPageKey& key) const noexcept {
        return static_cast<std::size_t>(key.lo ^ (key.hi * 0x9E3779B97F4A7C15ull));
    }
};

std::vector<ClefPageKey> compute_clef_page_keys(
    std::span<const std::int32_t> tokens,
    std::uint32_t page_tokens);

class ClefHiddenPageIndex {
 public:
    explicit ClefHiddenPageIndex(std::uint32_t capacity_pages = 0u);

    [[nodiscard]] std::uint32_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::uint32_t size() const noexcept {
        return static_cast<std::uint32_t>(entries_.size());
    }

    bool lookup_prefix(
        std::span<const ClefPageKey> keys,
        std::uint32_t num_pages,
        std::vector<std::uint32_t>& out_slots);

    std::uint32_t insert_or_touch(const ClefPageKey& key);

    void clear() noexcept;

 private:
    struct Entry {
        std::uint32_t slot = 0;
        std::list<ClefPageKey>::iterator lru_it;
    };

    std::uint32_t capacity_ = 0;
    std::uint32_t next_free_ = 0;
    std::list<ClefPageKey> lru_;
    std::unordered_map<ClefPageKey, Entry, ClefPageKeyHash> entries_;
};

class ClefHiddenCache {
 public:
    ClefHiddenCache() = default;

    static std::size_t required_bytes(
        std::uint32_t capacity_pages,
        std::uint32_t page_tokens,
        std::uint32_t hidden_size) noexcept;

    static Result<ClefHiddenCache> create(
        gpu::GpuArena& arena,
        std::uint32_t capacity_pages,
        std::uint32_t page_tokens,
        std::uint32_t hidden_size);

    [[nodiscard]] bool enabled() const noexcept { return index_.capacity() != 0u; }
    [[nodiscard]] std::uint32_t page_tokens() const noexcept { return page_tokens_; }
    [[nodiscard]] std::uint32_t hidden_size() const noexcept { return hidden_size_; }
    [[nodiscard]] std::uint32_t capacity_pages() const noexcept { return index_.capacity(); }
    [[nodiscard]] std::uint32_t cached_pages() const noexcept { return index_.size(); }
    [[nodiscard]] std::size_t reserved_bytes() const noexcept { return reserved_bytes_; }

    bool lookup_prefix(
        std::span<const ClefPageKey> keys,
        std::uint32_t num_pages,
        std::vector<std::uint32_t>& out_slots);

    Status gather_pages(
        std::span<const std::uint32_t> slots,
        bf16_t* dst_hn,
        hipStream_t stream);

    Status store_pages(
        std::span<const ClefPageKey> keys,
        const bf16_t* src_hn,
        hipStream_t stream);

    void clear() noexcept { index_.clear(); }

 private:
    ClefHiddenPageIndex index_;
    std::uint32_t page_tokens_ = 16u;
    std::uint32_t hidden_size_ = 0u;
    std::size_t reserved_bytes_ = 0u;
    gpu::Tensor page_pool_;
    gpu::Tensor slot_ids_dev_;
    std::vector<std::uint32_t> scratch_slots_;
};

}
