#include <shelf/inference/state/paged_kv_pool.h>

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace shelf {
namespace state {
namespace {

inline std::size_t rotg4_sink_elems_per_slot(
    uint32_t page_tokens,
    uint32_t kv_heads,
    uint32_t head_dim,
    RotG4KVCacheFormat format) noexcept {
    const uint32_t tok =
        std::min<uint32_t>(page_tokens, format.sink_tokens);
    return static_cast<std::size_t>(tok) * kv_heads * head_dim;
}

}  // namespace

uint32_t PagedKVPool::max_sink_slots(
    uint32_t num_pages_hint,
    uint32_t page_tokens,
    RotG4KVCacheFormat rotg4_format) noexcept {
    if (rotg4_format.sink_tokens == 0u || page_tokens == 0u || num_pages_hint == 0u) {
        return 0u;
    }
    return std::min(num_pages_hint, 64u);
}

std::size_t PagedKVPool::sink_overhead_bytes(
    uint32_t num_pages_hint,
    uint32_t page_tokens,
    uint32_t num_attention_layers,
    uint32_t kv_heads,
    uint32_t head_dim,
    KVCacheDType dtype,
    RotG4KVCacheFormat rotg4_format) noexcept {
    if (dtype != KVCacheDType::ROTG4 || rotg4_format.sink_tokens == 0u ||
        num_pages_hint == 0u || page_tokens == 0u || num_attention_layers == 0u ||
        kv_heads == 0u || head_dim != 256u ||
        !::shelf::kernel::rotg4_format_valid(rotg4_format)) {
        return 0u;
    }
    const uint32_t slots =
        max_sink_slots(num_pages_hint, page_tokens, rotg4_format);
    if (slots == 0u) return 0u;
    const std::size_t per_slot =
        rotg4_sink_elems_per_slot(page_tokens, kv_heads, head_dim, rotg4_format);
    const std::size_t sink_kv_bytes =
        2u * static_cast<std::size_t>(num_attention_layers) * slots * per_slot *
        sizeof(uint16_t);
    const std::size_t id_table_bytes =
        ((static_cast<std::size_t>(num_pages_hint) * sizeof(uint32_t) + 255u) /
         256u) *
        256u;
    // arena の 256B アラインメント余裕を含める
    return sink_kv_bytes + id_table_bytes + 512u;
}

uint32_t PagedKVPool::pages_for_budget(
    std::size_t budget, uint32_t page_tokens, uint32_t layers, uint32_t heads,
    uint32_t head_dim, KVCacheDType dtype, RotG4KVCacheFormat format) noexcept {
    const auto bytes = page_bytes(page_tokens, layers, heads, head_dim, dtype, format);
    if (bytes == 0u) return 0u;
    uint32_t hi = std::min<std::size_t>(budget / bytes, UINT32_MAX);
    if (dtype != KVCacheDType::ROTG4 || format.sink_tokens == 0u) return hi;
    uint32_t lo = 0u;
    while (lo < hi) {
        const uint32_t mid = hi - (hi - lo) / 2u;
        const auto overhead = sink_overhead_bytes(mid, page_tokens, layers, heads,
                                                  head_dim, dtype, format);
        if (overhead <= budget - bytes * mid) lo = mid;
        else hi = mid - 1u;
    }
    return lo;
}

std::size_t PagedKVPool::page_bytes(
    uint32_t page_tokens,
    uint32_t num_attention_layers,
    uint32_t kv_heads,
    uint32_t head_dim,
    KVCacheDType dtype,
    RotG4KVCacheFormat rotg4_format) noexcept {
    if (page_tokens == 0u || num_attention_layers == 0u || kv_heads == 0u ||
        head_dim == 0u) {
        return 0u;
    }
    const std::size_t layer_page =
        static_cast<std::size_t>(page_tokens) * kv_heads * head_dim;
    const std::size_t body =
        2u * static_cast<std::size_t>(num_attention_layers) * layer_page;
    if (dtype == KVCacheDType::ROTG4) {
        if (head_dim != 256u || !::shelf::kernel::rotg4_format_valid(rotg4_format))
            return 0u;
        return static_cast<std::size_t>(num_attention_layers) * page_tokens * kv_heads *
               (::shelf::kernel::rotg4_k_slot_bytes(rotg4_format) +
                ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format));
    }
    if (dtype == KVCacheDType::FP8_E4M3) {
        const std::size_t scales =
            2u * static_cast<std::size_t>(num_attention_layers) *
            static_cast<std::size_t>(page_tokens) * kv_heads;
        return body * sizeof(fp8e4m3_storage_t) + scales * sizeof(float);
    }
    return body * sizeof(bf16_t);
}

Result<PagedKVPool> PagedKVPool::create(
    gpu::GpuArena& arena,
    uint32_t num_pages,
    uint32_t page_tokens,
    uint32_t kv_heads,
    uint32_t head_dim) {
    return create(arena, num_pages, page_tokens, 6, kv_heads, head_dim,
                  KVCacheDType::BF16);
}

Result<PagedKVPool> PagedKVPool::create(
    gpu::GpuArena& arena,
    uint32_t num_pages,
    uint32_t page_tokens,
    uint32_t num_attention_layers,
    uint32_t kv_heads,
    uint32_t head_dim) {
    return create(arena, num_pages, page_tokens, num_attention_layers,
                  kv_heads, head_dim, KVCacheDType::BF16);
}

Result<PagedKVPool> PagedKVPool::create(
    gpu::GpuArena& arena,
    uint32_t num_pages,
    uint32_t page_tokens,
    uint32_t num_attention_layers,
    uint32_t kv_heads,
    uint32_t head_dim,
    KVCacheDType dtype,
    RotG4KVCacheFormat rotg4_format) {
    if (num_pages == 0) return Status::invalid_argument("num_pages must be > 0", __FILE__, __LINE__);
    if (page_tokens == 0) return Status::invalid_argument("page_tokens must be > 0", __FILE__, __LINE__);
    if (num_attention_layers == 0) return Status::invalid_argument("num_attention_layers must be > 0", __FILE__, __LINE__);
    if (kv_heads == 0) return Status::invalid_argument("kv_heads must be > 0", __FILE__, __LINE__);
    if (head_dim == 0) return Status::invalid_argument("head_dim must be > 0", __FILE__, __LINE__);
    if (dtype != KVCacheDType::BF16 && dtype != KVCacheDType::FP8_E4M3 &&
        dtype != KVCacheDType::ROTG4) {
        return Status::invalid_argument("unknown KV cache dtype", __FILE__, __LINE__);
    }
    if (dtype == KVCacheDType::ROTG4 && head_dim != 256u) {
        return Status::invalid_argument("RotG4 KV cache requires head_dim 256", __FILE__, __LINE__);
    }
    if (dtype == KVCacheDType::ROTG4 &&
        !::shelf::kernel::rotg4_format_valid(rotg4_format)) {
        return Status::invalid_argument("invalid RotG4 KV cache format", __FILE__, __LINE__);
    }

    const bool rotg4 = dtype == KVCacheDType::ROTG4;
    const auto k_width = rotg4 ? ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format) : head_dim;
    const auto v_width = rotg4 ? ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format) : head_dim;
    const uint64_t page_heads = static_cast<uint64_t>(page_tokens) * kv_heads;
    if (page_heads > UINT32_MAX / std::max(k_width, v_width) / num_pages) {
        return Status::overflow("KV layer stride exceeds device range", __FILE__, __LINE__);
    }
    if ((dtype == KVCacheDType::BF16 && page_heads > UINT32_MAX / sizeof(bf16_t) / head_dim) ||
        (dtype == KVCacheDType::FP8_E4M3 && page_heads > UINT32_MAX / sizeof(float))) {
        return Status::overflow("KV page byte stride exceeds device range", __FILE__, __LINE__);
    }
    const uint32_t sink_slots = rotg4 ? max_sink_slots(num_pages, page_tokens, rotg4_format) : 0;
    const uint32_t sink_tokens = std::min(page_tokens, uint32_t(rotg4_format.sink_tokens));
    if (sink_slots && static_cast<uint64_t>(sink_tokens) * kv_heads >
                          UINT32_MAX / head_dim / sink_slots) {
        return Status::overflow("KV sink stride exceeds device range", __FILE__, __LINE__);
    }
    const uint64_t layer_heads = page_heads * num_pages;
    const uint64_t pair_bytes = rotg4 ? k_width + v_width :
        dtype == KVCacheDType::BF16 ? uint64_t(head_dim) * 2 * sizeof(bf16_t) :
                                     uint64_t(head_dim) * 2 + 2 * sizeof(float);
    const uint64_t sink_layer_bytes = uint64_t(sink_slots) * sink_tokens * kv_heads * head_dim * 4;
    const uint64_t layer_bytes = layer_heads * pair_bytes + sink_layer_bytes;
    const uint64_t index_bytes = sink_slots ? uint64_t(num_pages) * sizeof(uint32_t) : 0;
    if (layer_bytes > (SIZE_MAX - index_bytes) / num_attention_layers) {
        return Status::overflow("KV pool byte count exceeds host range", __FILE__, __LINE__);
    }

    PagedKVPool pool;
    pool.num_pages_ = num_pages;
    pool.page_tokens_ = page_tokens;
    pool.num_attention_layers_ = num_attention_layers;
    pool.kv_heads_ = kv_heads;
    pool.head_dim_ = head_dim;
    pool.dtype_ = dtype;
    pool.rotg4_format_ = rotg4_format;
    pool.used_count_ = 0;

    const std::size_t pool_elems =
        static_cast<std::size_t>(num_attention_layers)
        * static_cast<std::size_t>(num_pages)
        * static_cast<std::size_t>(page_tokens)
        * static_cast<std::size_t>(kv_heads)
        * static_cast<std::size_t>(head_dim);

    const std::size_t scale_elems =
        static_cast<std::size_t>(num_attention_layers)
        * static_cast<std::size_t>(num_pages)
        * static_cast<std::size_t>(page_tokens)
        * static_cast<std::size_t>(kv_heads);

    if (dtype == KVCacheDType::ROTG4) {
        const std::size_t slots = static_cast<std::size_t>(num_attention_layers) *
                                  num_pages * page_tokens * kv_heads;
        const std::size_t k_bytes =
            slots * ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format);
        const std::size_t v_bytes =
            slots * ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format);
        auto k_alloc = arena.allocate_aligned(k_bytes, 256);
        if (!k_alloc.ok()) return k_alloc.status();
        auto k_tensor = gpu::Tensor::create<uint8_t>(k_alloc.release(), {k_bytes}, {1});
        if (!k_tensor.ok()) return k_tensor.status();
        pool.k_pool_ = k_tensor.release();

        auto v_alloc = arena.allocate_aligned(v_bytes, 256);
        if (!v_alloc.ok()) return v_alloc.status();
        auto v_tensor = gpu::Tensor::create<uint8_t>(v_alloc.release(), {v_bytes}, {1});
        if (!v_tensor.ok()) return v_tensor.status();
        pool.v_pool_ = v_tensor.release();

        std::size_t sink_reserved = 0u;
        const uint32_t s_slots = max_sink_slots(num_pages, page_tokens, rotg4_format);
        if (s_slots > 0u) {
            const uint32_t s_toks =
                std::min<uint32_t>(page_tokens, rotg4_format.sink_tokens);
            const std::size_t sink_elems =
                static_cast<std::size_t>(num_attention_layers) * s_slots * s_toks *
                kv_heads * head_dim;
            const std::size_t sink_bytes = sink_elems * sizeof(uint16_t);
            auto ks_alloc = arena.allocate_aligned(sink_bytes, 256);
            if (!ks_alloc.ok()) return ks_alloc.status();
            auto ks_tensor = gpu::Tensor::create<uint16_t>(ks_alloc.release(), {sink_elems}, {1});
            if (!ks_tensor.ok()) return ks_tensor.status();
            pool.k_sink_pool_ = ks_tensor.release();

            auto vs_alloc = arena.allocate_aligned(sink_bytes, 256);
            if (!vs_alloc.ok()) return vs_alloc.status();
            auto vs_tensor = gpu::Tensor::create<uint16_t>(vs_alloc.release(), {sink_elems}, {1});
            if (!vs_tensor.ok()) return vs_tensor.status();
            pool.v_sink_pool_ = vs_tensor.release();

            auto pid_alloc = arena.allocate_aligned(
                static_cast<std::size_t>(num_pages) * sizeof(uint32_t), 256);
            if (!pid_alloc.ok()) return pid_alloc.status();
            auto pid_tensor = gpu::Tensor::create<uint32_t>(
                pid_alloc.release(), {num_pages}, {1});
            if (!pid_tensor.ok()) return pid_tensor.status();
            pool.d_page_sink_id_ = pid_tensor.release();
            const hipError_t init_err = hipMemset(
                pool.d_page_sink_id_.data<uint32_t>(), 0xFF,
                static_cast<std::size_t>(num_pages) * sizeof(uint32_t));
            if (init_err != hipSuccess) {
                return Status::hip_error("init RotG4 page_sink_id table",
                                         hipGetErrorString(init_err), __FILE__, __LINE__);
            }

            pool.sink_slots_ = s_slots;
            pool.sink_slot_tokens_ = s_toks;
            pool.page_sink_id_.assign(num_pages, kInvalidSinkSlot);
            pool.device_sink_dirty_.assign(num_pages, 0u);
            pool.sink_free_list_.resize(s_slots);
            for (uint32_t i = 0; i < s_slots; ++i) {
                pool.sink_free_list_[i] = s_slots - 1u - i;
            }
            sink_reserved = 2u * sink_bytes +
                static_cast<std::size_t>(num_pages) * sizeof(uint32_t);
        }
        pool.reserved_bytes_ = k_bytes + v_bytes + sink_reserved;
    } else if (dtype == KVCacheDType::FP8_E4M3) {
        auto k_alloc = arena.allocate_aligned(pool_elems * sizeof(fp8e4m3_storage_t), 256);
        if (!k_alloc.ok()) return k_alloc.status();
        auto k_tensor = gpu::Tensor::create<fp8e4m3_storage_t>(k_alloc.release(), {pool_elems}, {1});
        if (!k_tensor.ok()) return k_tensor.status();
        pool.k_pool_ = k_tensor.release();

        auto v_alloc = arena.allocate_aligned(pool_elems * sizeof(fp8e4m3_storage_t), 256);
        if (!v_alloc.ok()) return v_alloc.status();
        auto v_tensor = gpu::Tensor::create<fp8e4m3_storage_t>(v_alloc.release(), {pool_elems}, {1});
        if (!v_tensor.ok()) return v_tensor.status();
        pool.v_pool_ = v_tensor.release();

        auto ks_alloc = arena.allocate_aligned(scale_elems * sizeof(float), 256);
        if (!ks_alloc.ok()) return ks_alloc.status();
        auto ks_tensor = gpu::Tensor::create<float>(ks_alloc.release(), {scale_elems}, {1});
        if (!ks_tensor.ok()) return ks_tensor.status();
        pool.k_scale_pool_ = ks_tensor.release();

        auto vs_alloc = arena.allocate_aligned(scale_elems * sizeof(float), 256);
        if (!vs_alloc.ok()) return vs_alloc.status();
        auto vs_tensor = gpu::Tensor::create<float>(vs_alloc.release(), {scale_elems}, {1});
        if (!vs_tensor.ok()) return vs_tensor.status();
        pool.v_scale_pool_ = vs_tensor.release();

        pool.reserved_bytes_ =
            2 * pool_elems * sizeof(fp8e4m3_storage_t)
            + 2 * scale_elems * sizeof(float);
    } else {
        auto k_alloc = arena.allocate_aligned(pool_elems * sizeof(bf16_t), 256);
        if (!k_alloc.ok()) return k_alloc.status();
        auto k_tensor = gpu::Tensor::create<bf16_t>(k_alloc.release(), {pool_elems}, {1});
        if (!k_tensor.ok()) return k_tensor.status();
        pool.k_pool_ = k_tensor.release();

        auto v_alloc = arena.allocate_aligned(pool_elems * sizeof(bf16_t), 256);
        if (!v_alloc.ok()) return v_alloc.status();
        auto v_tensor = gpu::Tensor::create<bf16_t>(v_alloc.release(), {pool_elems}, {1});
        if (!v_tensor.ok()) return v_tensor.status();
        pool.v_pool_ = v_tensor.release();

        pool.reserved_bytes_ = 2 * pool_elems * sizeof(bf16_t);
    }

    pool.in_use_.assign(num_pages, false);
    pool.free_list_.resize(num_pages);
    pool.seq_refs_.assign(num_pages, 0);
    pool.cache_refs_.assign(num_pages, 0);
    pool.page_state_.assign(num_pages, kPageFree);
    pool.free_pos_.assign(num_pages, 0);
    pool.cached_pos_.assign(num_pages, 0);
    for (uint32_t i = 0; i < num_pages; ++i) {
        pool.free_list_[i] = i;
        pool.free_pos_[i] = i;
    }

    return Result<PagedKVPool>(std::move(pool));
}

void PagedKVPool::free_remove(PageId page) {
    const uint32_t pos = free_pos_[page];
    if (pos >= free_list_.size() || free_list_[pos] != page) {
        std::fprintf(stderr,
                     "KV_POOL free_remove inconsistent page=%u pos=%u size=%zu\n",
                     page, pos, free_list_.size());
        return;
    }
    const PageId last = free_list_.back();
    free_list_[pos] = last;
    free_pos_[last] = pos;
    free_list_.pop_back();
    free_pos_[page] = kInvalidPageId;
}

void PagedKVPool::cached_remove(PageId page) {
    const uint32_t pos = cached_pos_[page];
    if (pos >= cached_list_.size() || cached_list_[pos] != page) {
        std::fprintf(stderr,
                     "KV_POOL cached_remove inconsistent page=%u pos=%u size=%zu\n",
                     page, pos, cached_list_.size());
        return;
    }
    const PageId last = cached_list_.back();
    cached_list_[pos] = last;
    cached_pos_[last] = pos;
    cached_list_.pop_back();
    cached_pos_[page] = kInvalidPageId;
}

Result<PageId> PagedKVPool::allocate() {
    if (free_list_.empty() && reclaimer_) {
        (void)reclaimer_(1u);
    }
    if (free_list_.empty()) {
        return Status::insufficient_memory("KV page pool exhausted", __FILE__, __LINE__);
    }

    PageId page = free_list_.back();
    free_list_.pop_back();
    free_pos_[page] = kInvalidPageId;
    page_state_[page] = kPageSeq;
    seq_refs_[page] = 1u;
    in_use_[page] = true;
    ++used_count_;

    return page;
}

Status PagedKVPool::adopt(PageId page) {
    if (page >= num_pages_) {
        return Status::invalid_argument("page id out of range", __FILE__, __LINE__);
    }
    if (page_state_[page] != kPageFree) {
        return Status::invalid_argument("page already in use", __FILE__, __LINE__);
    }
    free_remove(page);
    page_state_[page] = kPageSeq;
    seq_refs_[page] = 1u;
    in_use_[page] = true;
    ++used_count_;
    return Status::make_ok();
}

Status PagedKVPool::attach(PageId page) {
    if (page >= num_pages_) {
        return Status::invalid_argument("page id out of range", __FILE__, __LINE__);
    }
    if (page_state_[page] == kPageSeq) {
        if (seq_refs_[page]++ == 1u) ++shared_pages_;
        return Status::make_ok();
    }
    if (page_state_[page] == kPageCached) {
        cached_remove(page);
        --cached_count_;
    } else {
        free_remove(page);
    }
    page_state_[page] = kPageSeq;
    seq_refs_[page] = 1u;
    in_use_[page] = true;
    ++used_count_;
    return Status::make_ok();
}

Status PagedKVPool::retain_cache(PageId page) {
    if (page >= num_pages_) {
        return Status::invalid_argument("page id out of range", __FILE__, __LINE__);
    }
    if (page_state_[page] == kPageFree) {
        free_remove(page);
        page_state_[page] = kPageCached;
        ++cached_count_;
    }
    ++cache_refs_[page];
    return Status::make_ok();
}

Status PagedKVPool::release_cache(PageId page) {
    if (page >= num_pages_) {
        return Status::invalid_argument("page id out of range", __FILE__, __LINE__);
    }
    if (cache_refs_[page] == 0u) {
        return Status::invalid_state("page has no cache reference", __FILE__, __LINE__);
    }
    --cache_refs_[page];
    if (cache_refs_[page] != 0u) return Status::make_ok();
    if (page_state_[page] == kPageCached) {
        cached_remove(page);
        --cached_count_;
        page_state_[page] = kPageFree;
        free_pos_[page] = static_cast<uint32_t>(free_list_.size());
        free_list_.push_back(page);
        release_sink_page(page);
    }
    return Status::make_ok();
}

Status PagedKVPool::release(PageId page) {
    if (page >= num_pages_) {
        return Status::invalid_argument("page id out of range", __FILE__, __LINE__);
    }
    if (page_state_[page] != kPageSeq || seq_refs_[page] == 0u) {
        return Status::invalid_argument("page not in use", __FILE__, __LINE__);
    }

    if (--seq_refs_[page] == 1u) --shared_pages_;
    if (seq_refs_[page] != 0u) return Status::make_ok();

    in_use_[page] = false;
    --used_count_;
    if (cache_refs_[page] != 0u) {
        page_state_[page] = kPageCached;
        cached_pos_[page] = static_cast<uint32_t>(cached_list_.size());
        cached_list_.push_back(page);
        ++cached_count_;
    } else {
        page_state_[page] = kPageFree;
        free_pos_[page] = static_cast<uint32_t>(free_list_.size());
        free_list_.push_back(page);
        release_sink_page(page);
    }
    return Status::make_ok();
}

void PagedKVPool::release_sink_page(PageId page) {
    if (page < page_sink_id_.size()) {
        const uint32_t sid = page_sink_id_[page];
        if (sid != kInvalidSinkSlot) {
            sink_free_list_.push_back(sid);
            page_sink_id_[page] = kInvalidSinkSlot;
            if (page < device_sink_dirty_.size()) {
                device_sink_dirty_[page] = 1u;
            }
        }
    }
}

Status PagedKVPool::clear_sink_device_if_dirty(PageId page, hipStream_t stream) {
    if (dtype_ != KVCacheDType::ROTG4 || sink_slots_ == 0u ||
        page >= num_pages_ || d_page_sink_id_.ndim() == 0u ||
        page >= page_sink_id_.size() || page_sink_id_[page] != kInvalidSinkSlot ||
        page >= device_sink_dirty_.size() || device_sink_dirty_[page] == 0u) {
        return Status::make_ok();
    }
    const hipError_t err = hipMemsetD32Async(
        reinterpret_cast<hipDeviceptr_t>(d_page_sink_id_.data<uint32_t>() + page),
        static_cast<int>(kInvalidSinkSlot), 1, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clear_sink_device_if_dirty hipMemsetD32Async",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    device_sink_dirty_[page] = 0u;
    return Status::make_ok();
}

Status PagedKVPool::ensure_sink_page(PageId page, hipStream_t stream) {
    if (dtype_ != KVCacheDType::ROTG4 || sink_slots_ == 0u ||
        page >= num_pages_ || d_page_sink_id_.ndim() == 0u) {
        return Status::make_ok();
    }
    if (page_sink_id_[page] != kInvalidSinkSlot) {
        return Status::make_ok();
    }
    uint32_t sid = kInvalidSinkSlot;
    if (!sink_free_list_.empty()) {
        sid = sink_free_list_.back();
        sink_free_list_.pop_back();
    } else if (page < device_sink_dirty_.size() && device_sink_dirty_[page] == 0u) {
        return Status::make_ok();
    }
    page_sink_id_[page] = sid;
    const hipError_t err = hipMemsetD32Async(
        reinterpret_cast<hipDeviceptr_t>(d_page_sink_id_.data<uint32_t>() + page),
        static_cast<int>(sid), 1, stream);
    if (err != hipSuccess) {
        if (sid != kInvalidSinkSlot) {
            sink_free_list_.push_back(sid);
        }
        page_sink_id_[page] = kInvalidSinkSlot;
        return Status::hip_error("ensure_sink_page hipMemsetD32Async",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    if (page < device_sink_dirty_.size()) {
        device_sink_dirty_[page] = 0u;
    }
    return Status::make_ok();
}

Status PagedKVPool::validate_release_many(const std::vector<PageId>& pages) const {
    for (PageId page : pages) {
        if (page == kInvalidPageId) return Status::invalid_argument("invalid page id", __FILE__, __LINE__);
        if (page >= num_pages_) return Status::invalid_argument("page id out of range", __FILE__, __LINE__);
        if (page_state_[page] != kPageSeq || seq_refs_[page] == 0u) {
            return Status::invalid_argument("page not in use", __FILE__, __LINE__);
        }
    }

    if (!std::is_sorted(pages.begin(), pages.end())) {
        auto sorted = pages;
        std::sort(sorted.begin(), sorted.end());
        if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
            return Status::invalid_argument("duplicate page id", __FILE__, __LINE__);
        }
    } else if (std::adjacent_find(pages.begin(), pages.end()) != pages.end()) {
        return Status::invalid_argument("duplicate page id", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status PagedKVPool::release_many(const std::vector<PageId>& pages) {
    auto validate_st = validate_release_many(pages);
    if (!validate_st.ok()) return validate_st;

    for (PageId page : pages) {
        (void)release(page);
    }

    return Status::make_ok();
}

gpu::Tensor PagedKVPool::k_view(uint32_t layer, PageId page) const {
    if (layer >= num_attention_layers_) return gpu::Tensor{};
    if (page >= num_pages_) return gpu::Tensor{};

    std::size_t elems_per_page = dtype_ == KVCacheDType::ROTG4
        ? static_cast<std::size_t>(page_tokens_) * kv_heads_ *
              ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format_)
        : static_cast<std::size_t>(page_tokens_) * kv_heads_ * head_dim_;
    std::size_t elems_per_layer = static_cast<std::size_t>(num_pages_) * elems_per_page;

    std::size_t layer_offset = static_cast<std::size_t>(layer) * elems_per_layer;
    std::size_t page_offset = layer_offset + static_cast<std::size_t>(page) * elems_per_page;

    std::size_t shape0 = k_pool_.dim(0);
    std::size_t layer_size = shape0 / num_attention_layers_;

    auto layer_slice = k_pool_.slice(0, layer_offset, layer_size);
    if (!layer_slice.ok()) return gpu::Tensor{};

    auto page_slice = layer_slice.release().slice(0, page_offset - layer_offset, elems_per_page);
    if (!page_slice.ok()) return gpu::Tensor{};

    return page_slice.release();
}

gpu::Tensor PagedKVPool::v_view(uint32_t layer, PageId page) const {
    if (layer >= num_attention_layers_) return gpu::Tensor{};
    if (page >= num_pages_) return gpu::Tensor{};

    std::size_t elems_per_page = dtype_ == KVCacheDType::ROTG4
        ? static_cast<std::size_t>(page_tokens_) * kv_heads_ *
              ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format_)
        : static_cast<std::size_t>(page_tokens_) * kv_heads_ * head_dim_;
    std::size_t elems_per_layer = static_cast<std::size_t>(num_pages_) * elems_per_page;

    std::size_t layer_offset = static_cast<std::size_t>(layer) * elems_per_layer;
    std::size_t page_offset = layer_offset + static_cast<std::size_t>(page) * elems_per_page;

    std::size_t shape0 = v_pool_.dim(0);
    std::size_t layer_size = shape0 / num_attention_layers_;

    auto layer_slice = v_pool_.slice(0, layer_offset, layer_size);
    if (!layer_slice.ok()) return gpu::Tensor{};

    auto page_slice = layer_slice.release().slice(0, page_offset - layer_offset, elems_per_page);
    if (!page_slice.ok()) return gpu::Tensor{};

    return page_slice.release();
}

Status PagedKVPool::copy_page_from(
    PageId dst_page,
    const PagedKVPool& src,
    PageId src_page,
    hipStream_t stream) {
    if (dtype_ != src.dtype_) {
        return Status::invalid_argument("KV page copy dtype mismatch", __FILE__, __LINE__);
    }
    if (dtype_ == KVCacheDType::ROTG4 && rotg4_format_ != src.rotg4_format_) {
        return Status::invalid_argument("KV page copy RotG4 format mismatch", __FILE__, __LINE__);
    }
    if (page_tokens_ != src.page_tokens_ ||
        num_attention_layers_ != src.num_attention_layers_ ||
        kv_heads_ != src.kv_heads_ ||
        head_dim_ != src.head_dim_) {
        return Status::invalid_argument("KV page copy layout mismatch", __FILE__, __LINE__);
    }
    if (dst_page >= num_pages_) {
        return Status::invalid_argument("KV page copy destination out of range", __FILE__, __LINE__);
    }
    if (src_page >= src.num_pages_) {
        return Status::invalid_argument("KV page copy source out of range", __FILE__, __LINE__);
    }

    const std::size_t elems_per_page =
        static_cast<std::size_t>(page_tokens_) * kv_heads_ * head_dim_;
    const std::size_t kv_bytes = dtype_ == KVCacheDType::FP8_E4M3
        ? elems_per_page * sizeof(fp8e4m3_storage_t)
        : elems_per_page * sizeof(bf16_t);
    const std::size_t rotg4_k_bytes = static_cast<std::size_t>(page_tokens_) * kv_heads_ *
        ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format_);
    const std::size_t rotg4_v_bytes = static_cast<std::size_t>(page_tokens_) * kv_heads_ *
        ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format_);
    const std::size_t scale_elems_per_page =
        static_cast<std::size_t>(page_tokens_) * kv_heads_;
    const std::size_t scale_bytes = scale_elems_per_page * sizeof(float);

    if (cache_refs_[dst_page] != 0u || seq_refs_[dst_page] > 1u) {
        return Status::invalid_state("cannot overwrite shared KV page", __FILE__, __LINE__);
    }
    if (&src == this && src_page == dst_page) return Status::make_ok();
    uint32_t src_sid = kInvalidSinkSlot;
    uint32_t dst_sid = kInvalidSinkSlot;
    if (dtype_ == KVCacheDType::ROTG4 && sink_slots_ > 0u) {
        src_sid = src.page_sink_slot(src_page);
        if (src_sid != kInvalidSinkSlot) {
            Status sink_st = ensure_sink_page(dst_page, stream);
            if (!sink_st.ok()) return sink_st;
            dst_sid = page_sink_slot(dst_page);
        } else {
            release_sink_page(dst_page);
            Status clear_st = clear_sink_device_if_dirty(dst_page, stream);
            if (!clear_st.ok()) return clear_st;
        }
    }

    for (uint32_t layer = 0; layer < num_attention_layers_; ++layer) {
        const gpu::Tensor src_k = src.k_view(layer, src_page);
        const gpu::Tensor src_v = src.v_view(layer, src_page);
        const gpu::Tensor dst_k = k_view(layer, dst_page);
        const gpu::Tensor dst_v = v_view(layer, dst_page);
        if (src_k.ndim() == 0 || src_v.ndim() == 0 || dst_k.ndim() == 0 || dst_v.ndim() == 0) {
            return Status::invalid_state("KV page copy view unavailable", __FILE__, __LINE__);
        }

        if (dtype_ == KVCacheDType::ROTG4) {
            hipError_t err = hipMemcpyAsync(
                dst_k.data<uint8_t>(), src_k.data<uint8_t>(), rotg4_k_bytes,
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from RotG4 K", hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpyAsync(
                dst_v.data<uint8_t>(), src_v.data<uint8_t>(), rotg4_v_bytes,
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from RotG4 V", hipGetErrorString(err), __FILE__, __LINE__);
            }
            if (src_sid != kInvalidSinkSlot && dst_sid != kInvalidSinkSlot &&
                src.k_sink_pool_.ndim() > 0 && k_sink_pool_.ndim() > 0) {
                const std::size_t elems_per_slot =
                    static_cast<std::size_t>(sink_slot_tokens_) * kv_heads_ * head_dim_;
                const std::size_t src_elems_layer =
                    static_cast<std::size_t>(src.sink_slots_) * elems_per_slot;
                const std::size_t dst_elems_layer =
                    static_cast<std::size_t>(sink_slots_) * elems_per_slot;
                const std::size_t s_off =
                    static_cast<std::size_t>(layer) * src_elems_layer +
                    static_cast<std::size_t>(src_sid) * elems_per_slot;
                const std::size_t d_off =
                    static_cast<std::size_t>(layer) * dst_elems_layer +
                    static_cast<std::size_t>(dst_sid) * elems_per_slot;
                const std::size_t s_bytes = elems_per_slot * sizeof(uint16_t);
                err = hipMemcpyAsync(
                    k_sink_pool_.data<uint16_t>() + d_off,
                    src.k_sink_pool_.data<uint16_t>() + s_off,
                    s_bytes, hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("copy_page_from RotG4 sink K",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                err = hipMemcpyAsync(
                    v_sink_pool_.data<uint16_t>() + d_off,
                    src.v_sink_pool_.data<uint16_t>() + s_off,
                    s_bytes, hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("copy_page_from RotG4 sink V",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
            }
        } else if (dtype_ == KVCacheDType::FP8_E4M3) {
            hipError_t err = hipMemcpyAsync(
                dst_k.data<fp8e4m3_storage_t>(), src_k.data<fp8e4m3_storage_t>(),
                kv_bytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from K", hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpyAsync(
                dst_v.data<fp8e4m3_storage_t>(), src_v.data<fp8e4m3_storage_t>(),
                kv_bytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from V", hipGetErrorString(err), __FILE__, __LINE__);
            }

            const std::size_t dst_scale_offset =
                (static_cast<std::size_t>(layer) * num_pages_ + dst_page) * scale_elems_per_page;
            const std::size_t src_scale_offset =
                (static_cast<std::size_t>(layer) * src.num_pages_ + src_page) * scale_elems_per_page;
            err = hipMemcpyAsync(
                k_scale_pool_.data<float>() + dst_scale_offset,
                src.k_scale_pool_.data<float>() + src_scale_offset,
                scale_bytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from K scale", hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpyAsync(
                v_scale_pool_.data<float>() + dst_scale_offset,
                src.v_scale_pool_.data<float>() + src_scale_offset,
                scale_bytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from V scale", hipGetErrorString(err), __FILE__, __LINE__);
            }
        } else {
            hipError_t err = hipMemcpyAsync(
                dst_k.data<bf16_t>(), src_k.data<bf16_t>(),
                kv_bytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from K", hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpyAsync(
                dst_v.data<bf16_t>(), src_v.data<bf16_t>(),
                kv_bytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from V", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
    }

    return Status::make_ok();
}

}
}
