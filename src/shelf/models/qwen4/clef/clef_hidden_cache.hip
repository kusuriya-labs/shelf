#include <shelf/models/qwen4/clef/clef_hidden_cache.h>
#include <shelf/models/qwen4/clef/clef_head_kernels.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace shelf::qwen4::clef {
namespace {

inline constexpr std::size_t kClefCacheAlign = 256u;

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

std::uint64_t splitmix64(std::uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

}

std::vector<ClefPageKey> compute_clef_page_keys(
    std::span<const std::int32_t> tokens,
    std::uint32_t page_tokens) {
    std::vector<ClefPageKey> keys;
    if (page_tokens == 0u) return keys;
    const std::size_t full_pages = tokens.size() / static_cast<std::size_t>(page_tokens);
    keys.reserve(full_pages);
    std::uint64_t h1 = 0x243F6A8885A308D3ull;
    std::uint64_t h2 = 0x13198A2E03707344ull;
    for (std::size_t p = 0; p < full_pages; ++p) {
        const std::size_t base = p * static_cast<std::size_t>(page_tokens);
        for (std::uint32_t i = 0; i < page_tokens; ++i) {
            const std::uint64_t tok =
                static_cast<std::uint64_t>(static_cast<std::uint32_t>(tokens[base + i]));
            h1 = splitmix64(h1 ^ (tok + 0x9E3779B97F4A7C15ull * (i + 1u)));
            h2 = splitmix64(h2 ^ ((tok << 32u) | (static_cast<std::uint64_t>(p) + 1u)));
        }
        keys.push_back(ClefPageKey{h1, h2});
    }
    return keys;
}

ClefHiddenPageIndex::ClefHiddenPageIndex(std::uint32_t capacity_pages)
    : capacity_(capacity_pages) {}

bool ClefHiddenPageIndex::lookup_prefix(
    std::span<const ClefPageKey> keys,
    std::uint32_t num_pages,
    std::vector<std::uint32_t>& out_slots) {
    out_slots.clear();
    if (capacity_ == 0u || num_pages == 0u || num_pages > keys.size()) return false;
    out_slots.reserve(num_pages);
    for (std::uint32_t i = 0; i < num_pages; ++i) {
        const auto it = entries_.find(keys[i]);
        if (it == entries_.end()) {
            out_slots.clear();
            return false;
        }
        out_slots.push_back(it->second.slot);
    }
    for (std::uint32_t i = 0; i < num_pages; ++i) {
        const auto it = entries_.find(keys[i]);
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
    }
    return true;
}

std::uint32_t ClefHiddenPageIndex::insert_or_touch(const ClefPageKey& key) {
    if (capacity_ == 0u) return UINT32_MAX;
    const auto it = entries_.find(key);
    if (it != entries_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        return it->second.slot;
    }
    std::uint32_t slot = 0u;
    if (next_free_ < capacity_) {
        slot = next_free_++;
    } else {
        const ClefPageKey victim = lru_.back();
        lru_.pop_back();
        const auto vit = entries_.find(victim);
        slot = vit->second.slot;
        entries_.erase(vit);
    }
    lru_.push_front(key);
    entries_.emplace(key, Entry{slot, lru_.begin()});
    return slot;
}

void ClefHiddenPageIndex::clear() noexcept {
    lru_.clear();
    entries_.clear();
    next_free_ = 0u;
}

std::size_t ClefHiddenCache::required_bytes(
    std::uint32_t capacity_pages,
    std::uint32_t page_tokens,
    std::uint32_t hidden_size) noexcept {
    if (capacity_pages == 0u || page_tokens == 0u || hidden_size == 0u) return 0u;
    const std::size_t pool_bytes =
        static_cast<std::size_t>(capacity_pages) * page_tokens * hidden_size * sizeof(bf16_t);
    const std::size_t slots_bytes = static_cast<std::size_t>(capacity_pages) * sizeof(std::uint32_t);
    return align_up(pool_bytes, kClefCacheAlign) + align_up(slots_bytes, kClefCacheAlign);
}

Result<ClefHiddenCache> ClefHiddenCache::create(
    gpu::GpuArena& arena,
    std::uint32_t capacity_pages,
    std::uint32_t page_tokens,
    std::uint32_t hidden_size) {
    ClefHiddenCache cache;
    cache.page_tokens_ = page_tokens;
    cache.hidden_size_ = hidden_size;
    if (capacity_pages == 0u) return cache;
    if (page_tokens == 0u || hidden_size == 0u) {
        return Status::invalid_argument("invalid ClefHiddenCache geometry", __FILE__, __LINE__);
    }
    const std::size_t pool_elems =
        static_cast<std::size_t>(capacity_pages) * page_tokens * hidden_size;
    auto pool_view = arena.allocate_aligned(pool_elems * sizeof(bf16_t), kClefCacheAlign);
    if (!pool_view.ok()) return pool_view.status();
    auto pool_tensor = gpu::Tensor::create<bf16_t>(
        pool_view.release(),
        {static_cast<std::size_t>(capacity_pages) * page_tokens, hidden_size},
        {hidden_size, 1u});
    if (!pool_tensor.ok()) return pool_tensor.status();

    auto slot_view =
        arena.allocate_aligned(static_cast<std::size_t>(capacity_pages) * sizeof(std::uint32_t),
                               kClefCacheAlign);
    if (!slot_view.ok()) return slot_view.status();
    auto slot_tensor = gpu::Tensor::create<std::uint32_t>(
        slot_view.release(), {capacity_pages}, {1u});
    if (!slot_tensor.ok()) return slot_tensor.status();

    cache.index_ = ClefHiddenPageIndex(capacity_pages);
    cache.page_pool_ = pool_tensor.release();
    cache.slot_ids_dev_ = slot_tensor.release();
    cache.reserved_bytes_ = required_bytes(capacity_pages, page_tokens, hidden_size);
    return cache;
}

bool ClefHiddenCache::lookup_prefix(
    std::span<const ClefPageKey> keys,
    std::uint32_t num_pages,
    std::vector<std::uint32_t>& out_slots) {
    return index_.lookup_prefix(keys, num_pages, out_slots);
}

Status ClefHiddenCache::gather_pages(
    std::span<const std::uint32_t> slots,
    bf16_t* dst_hn,
    hipStream_t stream) {
    if (slots.empty()) return Status::make_ok();
    if (!enabled() || dst_hn == nullptr || slots.size() > index_.capacity() ||
        std::any_of(slots.begin(), slots.end(),
                    [this](std::uint32_t slot) { return slot >= index_.capacity(); })) {
        return Status::invalid_argument("invalid ClefHiddenCache gather count",
                                        __FILE__, __LINE__);
    }
    const hipError_t copy_err = hipMemcpyAsync(
        slot_ids_dev_.data<void>(), slots.data(),
        slots.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream);
    if (copy_err != hipSuccess) {
        return Status::hip_error("clef cache gather slot upload", hipGetErrorString(copy_err),
                                 __FILE__, __LINE__);
    }
    const hipError_t launch_err = launch_clef_gather_hn_pages_bf16(
        page_pool_.data<bf16_t>(), slot_ids_dev_.data<std::uint32_t>(),
        static_cast<std::uint32_t>(slots.size()), page_tokens_, hidden_size_, dst_hn, stream);
    if (launch_err != hipSuccess) {
        return Status::hip_error("clef cache gather launch", hipGetErrorString(launch_err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status ClefHiddenCache::store_pages(
    std::span<const ClefPageKey> keys,
    const bf16_t* src_hn,
    hipStream_t stream) {
    if (keys.empty() || !enabled()) return Status::make_ok();
    if (src_hn == nullptr || keys.size() > index_.capacity()) {
        return Status::invalid_argument("invalid ClefHiddenCache store", __FILE__, __LINE__);
    }
    scratch_slots_.clear();
    scratch_slots_.reserve(keys.size());
    for (const ClefPageKey& key : keys) {
        scratch_slots_.push_back(index_.insert_or_touch(key));
    }
    const hipError_t copy_err = hipMemcpyAsync(
        slot_ids_dev_.data<void>(), scratch_slots_.data(),
        scratch_slots_.size() * sizeof(std::uint32_t), hipMemcpyHostToDevice, stream);
    if (copy_err != hipSuccess) {
        index_.clear();
        return Status::hip_error("clef cache store slot upload", hipGetErrorString(copy_err),
                                 __FILE__, __LINE__);
    }
    const hipError_t launch_err = launch_clef_scatter_hn_pages_bf16(
        src_hn, slot_ids_dev_.data<std::uint32_t>(),
        static_cast<std::uint32_t>(scratch_slots_.size()), page_tokens_, hidden_size_,
        page_pool_.data<bf16_t>(), stream);
    if (launch_err != hipSuccess) {
        index_.clear();
        return Status::hip_error("clef cache store launch", hipGetErrorString(launch_err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}
