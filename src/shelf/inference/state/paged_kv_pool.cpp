#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/kernels/fused/kv_append_rotg4.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace shelf {
namespace state {

uint32_t kv_vram_tokens_override() noexcept { return 0u; }

uint32_t kv_sink_tokens_override() noexcept { return 512u; }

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
    if (!kernel::rotg4_format_valid(rotg4_format) || page_tokens == 0u || num_pages_hint == 0u) {
        return 0u;
    }
    return std::min(num_pages_hint, 64u);
}

uint32_t PagedKVPool::max_sr_kv_sink_slots(
    uint32_t num_pages_hint,
    uint32_t page_tokens,
    SrKVCacheFormat sr_kv_format) noexcept {
    if (!kernel::sr_kv_format_valid(sr_kv_format) || page_tokens != 16u || num_pages_hint == 0u) {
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
    RotG4KVCacheFormat rotg4_format,
    SrKVCacheFormat sr_kv_format) noexcept {
    if (dtype == KVCacheDType::SR_KV) {
        if (num_pages_hint == 0u || page_tokens != 16u || num_attention_layers == 0u ||
            kv_heads == 0u || !::shelf::kernel::sr_kv_head_dim_supported(head_dim) ||
            !::shelf::kernel::sr_kv_format_valid(sr_kv_format)) {
            return 0u;
        }
        const uint32_t slots = max_sr_kv_sink_slots(num_pages_hint, page_tokens, sr_kv_format);
        if (slots == 0u) return 0u;
        const std::size_t per_slot =
            static_cast<std::size_t>(std::min<uint32_t>(page_tokens, sr_kv_format.sink_tokens)) *
            kv_heads * head_dim;
        const std::size_t sink_kv_bytes =
            2u * static_cast<std::size_t>(num_attention_layers) * slots * per_slot *
            sizeof(uint16_t);
        const std::size_t id_table_bytes =
            ((static_cast<std::size_t>(num_pages_hint) * sizeof(uint32_t) + 255u) / 256u) * 256u;
        const std::size_t stats_pool_bytes =
            ((static_cast<std::size_t>(slots) * num_attention_layers * kv_heads * 4u * head_dim *
                  sizeof(float) +
              255u) /
             256u) *
            256u;
        const std::size_t stats_state_bytes =
            ((static_cast<std::size_t>(slots) * num_attention_layers * kv_heads *
                  sizeof(uint32_t) +
              255u) /
             256u) *
            256u;
        return sink_kv_bytes + id_table_bytes + stats_pool_bytes + stats_state_bytes + 1024u;
    }
    if (dtype != KVCacheDType::ROTG4 ||
        num_pages_hint == 0u || page_tokens == 0u || num_attention_layers == 0u ||
        kv_heads == 0u || !::shelf::kernel::rotg4_head_dim_supported(head_dim) ||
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
    return sink_kv_bytes + id_table_bytes + 512u;
}

uint32_t PagedKVPool::pages_for_budget(
    std::size_t budget, uint32_t page_tokens, uint32_t layers, uint32_t heads,
    uint32_t head_dim, KVCacheDType dtype, RotG4KVCacheFormat format,
    SrKVCacheFormat sr_kv_format) noexcept {
    const auto bytes = page_bytes(page_tokens, layers, heads, head_dim, dtype, format, sr_kv_format);
    if (bytes == 0u) return 0u;
    uint32_t hi = std::min<std::size_t>(budget / bytes, UINT32_MAX);
    if (dtype != KVCacheDType::ROTG4 && dtype != KVCacheDType::SR_KV) return hi;
    uint32_t lo = 0u;
    while (lo < hi) {
        const uint32_t mid = hi - (hi - lo) / 2u;
        const auto overhead = sink_overhead_bytes(mid, page_tokens, layers, heads,
                                                  head_dim, dtype, format, sr_kv_format);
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
    RotG4KVCacheFormat rotg4_format,
    SrKVCacheFormat sr_kv_format) noexcept {
    if (page_tokens == 0u || num_attention_layers == 0u || kv_heads == 0u ||
        head_dim == 0u) {
        return 0u;
    }
    const std::size_t layer_page =
        static_cast<std::size_t>(page_tokens) * kv_heads * head_dim;
    const std::size_t body =
        2u * static_cast<std::size_t>(num_attention_layers) * layer_page;
    if (dtype == KVCacheDType::SR_KV) {
        if (page_tokens != 16u ||
            !::shelf::kernel::sr_kv_head_dim_supported(head_dim) ||
            !::shelf::kernel::sr_kv_format_valid(sr_kv_format))
            return 0u;
        return static_cast<std::size_t>(num_attention_layers) *
               (::shelf::kernel::sr_kv_k_page_bytes(sr_kv_format, kv_heads, head_dim) +
                ::shelf::kernel::sr_kv_v_page_bytes(sr_kv_format, kv_heads, head_dim));
    }
    if (dtype == KVCacheDType::ROTG4) {
        if (!::shelf::kernel::rotg4_head_dim_supported(head_dim) ||
            !::shelf::kernel::rotg4_format_valid(rotg4_format))
            return 0u;
        return static_cast<std::size_t>(num_attention_layers) * page_tokens * kv_heads *
               (::shelf::kernel::rotg4_k_slot_bytes(rotg4_format, head_dim) +
                ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format, head_dim));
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

std::size_t PagedKVPool::host_epoch_bytes(uint32_t host_pages) noexcept {
    if (host_pages == 0u) return 0u;
    return 2u * gpu::align_up(static_cast<std::size_t>(host_pages) * sizeof(uint32_t), 256u);
}

Result<PagedKVPool> PagedKVPool::create(
    gpu::GpuArena& arena,
    uint32_t num_pages,
    uint32_t page_tokens,
    uint32_t num_attention_layers,
    uint32_t kv_heads,
    uint32_t head_dim,
    KVCacheDType dtype,
    RotG4KVCacheFormat rotg4_format,
    uint32_t host_pages,
    uint32_t far_lru_slots_per_layer,
    uint32_t vram_sink_tokens,
    SrKVCacheFormat sr_kv_format) {
    if (num_pages == 0) return Status::invalid_argument("num_pages must be > 0", __FILE__, __LINE__);
    if (page_tokens == 0) return Status::invalid_argument("page_tokens must be > 0", __FILE__, __LINE__);
    if (num_attention_layers == 0) return Status::invalid_argument("num_attention_layers must be > 0", __FILE__, __LINE__);
    if (kv_heads == 0) return Status::invalid_argument("kv_heads must be > 0", __FILE__, __LINE__);
    if (head_dim == 0) return Status::invalid_argument("head_dim must be > 0", __FILE__, __LINE__);
    if (dtype != KVCacheDType::BF16 && dtype != KVCacheDType::FP8_E4M3 &&
        dtype != KVCacheDType::ROTG4 && dtype != KVCacheDType::SR_KV) {
        return Status::invalid_argument("unknown KV cache dtype", __FILE__, __LINE__);
    }
    if (dtype == KVCacheDType::SR_KV) {
        if (page_tokens != 16u) {
            return Status::invalid_argument("SR-KV requires page_tokens == 16", __FILE__, __LINE__);
        }
        if (!::shelf::kernel::sr_kv_head_dim_supported(head_dim)) {
            return Status::invalid_argument("SR-KV requires head_dim 128 or 256", __FILE__, __LINE__);
        }
        if (!::shelf::kernel::sr_kv_format_valid(sr_kv_format)) {
            return Status::invalid_argument("invalid SR-KV cache format", __FILE__, __LINE__);
        }
    }
    if (dtype == KVCacheDType::ROTG4 && !::shelf::kernel::rotg4_head_dim_supported(head_dim)) {
        return Status::invalid_argument("RotG4 KV cache requires head_dim 128 or 256", __FILE__, __LINE__);
    }
    if (dtype == KVCacheDType::ROTG4 &&
        !::shelf::kernel::rotg4_format_valid(rotg4_format)) {
        return Status::invalid_argument("invalid RotG4 KV cache format", __FILE__, __LINE__);
    }
    if (host_pages != 0u && dtype != KVCacheDType::ROTG4) {
        return Status::unsupported("host L2 KV offload requires RotG4 KV cache", __FILE__, __LINE__);
    }
    if (far_lru_slots_per_layer != 0u) {
        if (host_pages == 0u || dtype != KVCacheDType::ROTG4) {
            return Status::invalid_argument("Far-LRU cache requires tiered RotG4 KV pool", __FILE__, __LINE__);
        }
        if (far_lru_slots_per_layer < kFarLruWays ||
            (far_lru_slots_per_layer & (far_lru_slots_per_layer - 1u)) != 0u ||
            page_tokens < 4u || (page_tokens % 4u) != 0u) {
            return Status::invalid_argument("invalid Far-LRU cache geometry", __FILE__, __LINE__);
        }
    }

    const uint32_t vram_pages = num_pages;
    const uint32_t total_pages = vram_pages + host_pages;
    if (total_pages < vram_pages) {
        return Status::overflow("total KV pages overflow", __FILE__, __LINE__);
    }

    const bool rotg4 = dtype == KVCacheDType::ROTG4;
    const bool sr_kv = dtype == KVCacheDType::SR_KV;
    const auto k_width = rotg4 ? ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format, head_dim)
                               : (sr_kv ? (::shelf::kernel::sr_kv_plane_page_bytes(sr_kv_format.k_bits, head_dim) / 16u + 1u)
                                         : head_dim);
    const auto v_width = rotg4 ? ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format, head_dim)
                               : (sr_kv ? (::shelf::kernel::sr_kv_plane_page_bytes(sr_kv_format.v_bits, head_dim) / 16u + 1u)
                                         : head_dim);
    const uint64_t page_heads = static_cast<uint64_t>(page_tokens) * kv_heads;
    if (page_heads > UINT32_MAX / std::max(k_width, v_width) / std::max(vram_pages, host_pages)) {
        return Status::overflow("KV layer stride exceeds device range", __FILE__, __LINE__);
    }
    if ((dtype == KVCacheDType::BF16 && page_heads > UINT32_MAX / sizeof(bf16_t) / head_dim) ||
        (dtype == KVCacheDType::FP8_E4M3 && page_heads > UINT32_MAX / sizeof(float))) {
        return Status::overflow("KV page byte stride exceeds device range", __FILE__, __LINE__);
    }
    const uint32_t sink_slots = rotg4 ? max_sink_slots(vram_pages, page_tokens, rotg4_format)
                                      : (sr_kv ? max_sr_kv_sink_slots(vram_pages, page_tokens, sr_kv_format) : 0u);
    const uint32_t sink_tokens = std::min(page_tokens, uint32_t(sr_kv ? sr_kv_format.sink_tokens : rotg4_format.sink_tokens));
    if (sink_slots && static_cast<uint64_t>(sink_tokens) * kv_heads >
                          UINT32_MAX / head_dim / sink_slots) {
        return Status::overflow("KV sink stride exceeds device range", __FILE__, __LINE__);
    }
    const uint64_t layer_heads = page_heads * vram_pages;
    const uint64_t pair_bytes = rotg4 ? k_width + v_width :
        dtype == KVCacheDType::BF16 ? uint64_t(head_dim) * 2 * sizeof(bf16_t) :
                                     uint64_t(head_dim) * 2 + 2 * sizeof(float);
    const uint64_t sink_layer_bytes = uint64_t(sink_slots) * sink_tokens * kv_heads * head_dim * 4;
    const uint64_t layer_bytes = layer_heads * pair_bytes + sink_layer_bytes;
    const uint64_t index_bytes = sink_slots ? uint64_t(total_pages) * sizeof(uint32_t) : 0;
    if (layer_bytes > (SIZE_MAX - index_bytes) / num_attention_layers) {
        return Status::overflow("KV pool byte count exceeds host range", __FILE__, __LINE__);
    }

    PagedKVPool pool;
    pool.num_pages_ = total_pages;
    pool.vram_num_pages_ = vram_pages;
    pool.host_num_pages_ = host_pages;
    pool.vram_sink_tokens_ =
        vram_sink_tokens == kDefaultVramSinkTokens ? kv_sink_tokens_override() : vram_sink_tokens;
    pool.page_tokens_ = page_tokens;
    pool.num_attention_layers_ = num_attention_layers;
    pool.kv_heads_ = kv_heads;
    pool.head_dim_ = head_dim;
    pool.dtype_ = dtype;
    pool.rotg4_format_ = rotg4_format;
    pool.sr_kv_format_ = sr_kv_format;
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

    if (dtype == KVCacheDType::SR_KV) {
        const std::size_t k_page_bytes =
            ::shelf::kernel::sr_kv_k_page_bytes(sr_kv_format, kv_heads, head_dim);
        const std::size_t v_page_bytes =
            ::shelf::kernel::sr_kv_v_page_bytes(sr_kv_format, kv_heads, head_dim);
        const std::size_t k_bytes =
            static_cast<std::size_t>(num_attention_layers) * num_pages * k_page_bytes;
        const std::size_t v_bytes =
            static_cast<std::size_t>(num_attention_layers) * num_pages * v_page_bytes;

        auto k_alloc = arena.allocate_aligned(k_bytes, 256);
        if (!k_alloc.ok()) return k_alloc.status();
        auto k_tensor = gpu::Tensor::create<uint8_t>(k_alloc.release(), {k_bytes}, {1});
        if (!k_tensor.ok()) return k_tensor.status();
        pool.k_pool_ = k_tensor.release();
        const hipError_t kz_err = hipMemset(pool.k_pool_.data<uint8_t>(), 0, k_bytes);
        if (kz_err != hipSuccess) {
            return Status::hip_error("init SR-KV k_pool", hipGetErrorString(kz_err), __FILE__, __LINE__);
        }

        auto v_alloc = arena.allocate_aligned(v_bytes, 256);
        if (!v_alloc.ok()) return v_alloc.status();
        auto v_tensor = gpu::Tensor::create<uint8_t>(v_alloc.release(), {v_bytes}, {1});
        if (!v_tensor.ok()) return v_tensor.status();
        pool.v_pool_ = v_tensor.release();
        const hipError_t vz_err = hipMemset(pool.v_pool_.data<uint8_t>(), 0, v_bytes);
        if (vz_err != hipSuccess) {
            return Status::hip_error("init SR-KV v_pool", hipGetErrorString(vz_err), __FILE__, __LINE__);
        }

        std::size_t sink_reserved = 0u;
        const uint32_t s_slots = max_sr_kv_sink_slots(num_pages, page_tokens, sr_kv_format);
        if (s_slots > 0u) {
            const uint32_t s_toks = std::min<uint32_t>(page_tokens, sr_kv_format.sink_tokens);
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
                static_cast<std::size_t>(total_pages) * sizeof(uint32_t), 256);
            if (!pid_alloc.ok()) return pid_alloc.status();
            auto pid_tensor = gpu::Tensor::create<uint32_t>(
                pid_alloc.release(), {total_pages}, {1});
            if (!pid_tensor.ok()) return pid_tensor.status();
            pool.d_page_sink_id_ = pid_tensor.release();
            const hipError_t init_err = hipMemset(
                pool.d_page_sink_id_.data<uint32_t>(), 0xFF,
                static_cast<std::size_t>(total_pages) * sizeof(uint32_t));
            if (init_err != hipSuccess) {
                return Status::hip_error("init SR-KV page_sink_id table",
                                         hipGetErrorString(init_err), __FILE__, __LINE__);
            }

            const std::size_t stats_elems =
                static_cast<std::size_t>(s_slots) * num_attention_layers * kv_heads * 4u * head_dim;
            const std::size_t stats_bytes = stats_elems * sizeof(float);
            auto sp_alloc = arena.allocate_aligned(stats_bytes, 256);
            if (!sp_alloc.ok()) return sp_alloc.status();
            auto sp_tensor = gpu::Tensor::create<float>(sp_alloc.release(), {stats_elems}, {1});
            if (!sp_tensor.ok()) return sp_tensor.status();
            pool.sr_kv_stats_pool_ = sp_tensor.release();

            const std::size_t state_elems =
                static_cast<std::size_t>(s_slots) * num_attention_layers * kv_heads;
            const std::size_t state_bytes = state_elems * sizeof(uint32_t);
            auto ss_alloc = arena.allocate_aligned(state_bytes, 256);
            if (!ss_alloc.ok()) return ss_alloc.status();
            auto ss_tensor = gpu::Tensor::create<uint32_t>(ss_alloc.release(), {state_elems}, {1});
            if (!ss_tensor.ok()) return ss_tensor.status();
            pool.sr_kv_stats_state_ = ss_tensor.release();
            const hipError_t ss_err = hipMemset(
                pool.sr_kv_stats_state_.data<uint32_t>(), 0, state_bytes);
            if (ss_err != hipSuccess) {
                return Status::hip_error("init SR-KV stats_state",
                                         hipGetErrorString(ss_err), __FILE__, __LINE__);
            }

            pool.sink_slots_ = s_slots;
            pool.sink_slot_tokens_ = s_toks;
            pool.page_sink_id_.assign(total_pages, kInvalidSinkSlot);
            pool.device_sink_dirty_.assign(total_pages, 0u);
            pool.sink_free_list_.resize(s_slots);
            for (uint32_t i = 0; i < s_slots; ++i) {
                pool.sink_free_list_[i] = s_slots - 1u - i;
            }
            sink_reserved = 2u * sink_bytes +
                static_cast<std::size_t>(total_pages) * sizeof(uint32_t) +
                stats_bytes + state_bytes;
        }
        pool.reserved_bytes_ = k_bytes + v_bytes + sink_reserved;
    } else if (dtype == KVCacheDType::ROTG4) {
        const std::size_t slots = static_cast<std::size_t>(num_attention_layers) *
                                  num_pages * page_tokens * kv_heads;
        const std::size_t k_bytes =
            slots * ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format, head_dim);
        const std::size_t v_bytes =
            slots * ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format, head_dim);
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
                static_cast<std::size_t>(total_pages) * sizeof(uint32_t), 256);
            if (!pid_alloc.ok()) return pid_alloc.status();
            auto pid_tensor = gpu::Tensor::create<uint32_t>(
                pid_alloc.release(), {total_pages}, {1});
            if (!pid_tensor.ok()) return pid_tensor.status();
            pool.d_page_sink_id_ = pid_tensor.release();
            const hipError_t init_err = hipMemset(
                pool.d_page_sink_id_.data<uint32_t>(), 0xFF,
                static_cast<std::size_t>(total_pages) * sizeof(uint32_t));
            if (init_err != hipSuccess) {
                return Status::hip_error("init RotG4 page_sink_id table",
                                         hipGetErrorString(init_err), __FILE__, __LINE__);
            }

            pool.sink_slots_ = s_slots;
            pool.sink_slot_tokens_ = s_toks;
            pool.page_sink_id_.assign(total_pages, kInvalidSinkSlot);
            pool.device_sink_dirty_.assign(total_pages, 0u);
            pool.sink_free_list_.resize(s_slots);
            for (uint32_t i = 0; i < s_slots; ++i) {
                pool.sink_free_list_[i] = s_slots - 1u - i;
            }
            sink_reserved = 2u * sink_bytes +
                static_cast<std::size_t>(total_pages) * sizeof(uint32_t);
        }
        pool.reserved_bytes_ = k_bytes + v_bytes + sink_reserved;
        if (host_pages != 0u) {
            const std::size_t host_slots = static_cast<std::size_t>(num_attention_layers) *
                                           host_pages * page_tokens * kv_heads;
            const std::size_t k_host_bytes =
                host_slots * ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format, head_dim);
            const std::size_t v_host_bytes =
                host_slots * ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format, head_dim);
            auto alloc_mapped = [](std::size_t bytes, HostBufPtr& holder, void*& dev_out) -> Status {
                void* host_ptr = nullptr;
                hipError_t err = hipHostMalloc(
                    &host_ptr, bytes,
                    hipHostMallocMapped | hipHostMallocPortable);
                if (err != hipSuccess) {
                    err = hipHostMalloc(&host_ptr, bytes, hipHostMallocMapped);
                }
                if (err != hipSuccess || host_ptr == nullptr) {
                    return Status::hip_error("hipHostMalloc L2 KV pool",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                holder.reset(host_ptr, HipHostDeleter{});
                err = hipHostGetDevicePointer(&dev_out, host_ptr, 0u);
                if (err != hipSuccess || dev_out == nullptr) {
                    holder.reset();
                    return Status::hip_error("hipHostGetDevicePointer L2 KV pool",
                                             hipGetErrorString(err), __FILE__, __LINE__);
                }
                return Status::make_ok();
            };
            void* kd = nullptr;
            void* vd = nullptr;
            Status st = alloc_mapped(k_host_bytes, pool.k_host_buf_, kd);
            if (!st.ok()) return st;
            st = alloc_mapped(v_host_bytes, pool.v_host_buf_, vd);
            if (!st.ok()) return st;
            pool.k_host_dev_ = static_cast<uint8_t*>(kd);
            pool.v_host_dev_ = static_cast<uint8_t*>(vd);
            pool.host_reserved_bytes_ = k_host_bytes + v_host_bytes;

            pool.host_page_epoch_.assign(host_pages, 1u);
            pool.host_epoch_dirty_.assign(host_pages, 0u);
            const std::size_t epoch_bytes =
                gpu::align_up(static_cast<std::size_t>(host_pages) * sizeof(uint32_t), 256u);
            auto epoch_alloc = arena.allocate_aligned(epoch_bytes, 256u);
            if (!epoch_alloc.ok()) return epoch_alloc.status();
            auto epoch_tensor = gpu::Tensor::create<uint32_t>(
                epoch_alloc.release(), {host_pages}, {1});
            if (!epoch_tensor.ok()) return epoch_tensor.status();
            pool.d_host_page_epoch_ = epoch_tensor.release();
            const hipError_t eerr = hipMemcpy(
                pool.d_host_page_epoch_.data<uint32_t>(),
                pool.host_page_epoch_.data(),
                static_cast<std::size_t>(host_pages) * sizeof(uint32_t),
                hipMemcpyHostToDevice);
            if (eerr != hipSuccess) {
                return Status::hip_error("init d_host_page_epoch",
                                         hipGetErrorString(eerr), __FILE__, __LINE__);
            }
            pool.reserved_bytes_ += epoch_bytes;

            if (far_lru_slots_per_layer != 0u) {
                const uint32_t k_blk_bytes =
                    4u * kv_heads * ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format, head_dim);
                const uint32_t v_blk_bytes =
                    4u * kv_heads * ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format, head_dim);
                const std::size_t total_slots =
                    static_cast<std::size_t>(num_attention_layers) * far_lru_slots_per_layer;
                const std::size_t k_cbytes = gpu::align_up(total_slots * k_blk_bytes, kFarLruAlignment);
                const std::size_t v_cbytes = gpu::align_up(total_slots * v_blk_bytes, kFarLruAlignment);
                const std::size_t tag_bytes = gpu::align_up(total_slots * sizeof(uint64_t), kFarLruAlignment);
                const std::size_t tick_bytes = gpu::align_up(total_slots * sizeof(uint32_t), kFarLruAlignment);
                const std::size_t ltick_bytes =
                    gpu::align_up(static_cast<std::size_t>(num_attention_layers) * sizeof(uint32_t), kFarLruAlignment);
                const std::size_t stats_bytes = kFarLruAlignment;
                const std::size_t slot_map_bytes =
                    gpu::align_up(static_cast<std::size_t>(kFarLruMaxLookups) * sizeof(int32_t), kFarLruAlignment);
                const std::size_t ltag_bytes =
                    gpu::align_up(static_cast<std::size_t>(kFarLruMaxLookups) * sizeof(uint64_t), kFarLruAlignment);
                const std::size_t lset_bytes =
                    gpu::align_up(static_cast<std::size_t>(kFarLruMaxLookups) * sizeof(uint16_t), kFarLruAlignment);
                const std::size_t miss_bytes =
                    gpu::align_up(static_cast<std::size_t>(far_lru_slots_per_layer) * sizeof(FarLruMissEntry), kFarLruAlignment);
                const std::size_t mcnt_bytes = kFarLruAlignment;
                const std::size_t total_lru_bytes =
                    k_cbytes + v_cbytes + tag_bytes + tick_bytes + ltick_bytes + stats_bytes +
                    slot_map_bytes + ltag_bytes + lset_bytes + miss_bytes + mcnt_bytes;

                auto lru_alloc = arena.allocate_aligned(total_lru_bytes, kFarLruAlignment);
                if (!lru_alloc.ok()) return lru_alloc.status();
                auto lru_tensor = gpu::Tensor::create<uint8_t>(
                    lru_alloc.release(), {total_lru_bytes}, {1});
                if (!lru_tensor.ok()) return lru_tensor.status();
                pool.far_lru_memory_ = lru_tensor.release();
                pool.far_lru_reserved_bytes_ = total_lru_bytes;

                uint8_t* base = pool.far_lru_memory_.data<uint8_t>();
                std::size_t off = 0u;
                RotG4FarLruDeviceView v{};
                v.k_cache = base + off; off += k_cbytes;
                v.v_cache = base + off; off += v_cbytes;
                const std::size_t meta_off = off;
                v.tags = reinterpret_cast<uint64_t*>(base + off); off += tag_bytes;
                v.lru_tick = reinterpret_cast<uint32_t*>(base + off); off += tick_bytes;
                v.layer_tick = reinterpret_cast<uint32_t*>(base + off); off += ltick_bytes;
                v.stats = reinterpret_cast<uint64_t*>(base + off); off += stats_bytes;
                v.slot_map = reinterpret_cast<int32_t*>(base + off); off += slot_map_bytes;
                v.lookup_tag = reinterpret_cast<uint64_t*>(base + off); off += ltag_bytes;
                v.lookup_set = reinterpret_cast<uint16_t*>(base + off); off += lset_bytes;
                v.miss_list = reinterpret_cast<FarLruMissEntry*>(base + off); off += miss_bytes;
                v.miss_count = reinterpret_cast<uint32_t*>(base + off); off += mcnt_bytes;
                v.slots_per_layer = far_lru_slots_per_layer;
                v.num_sets = far_lru_slots_per_layer >> 3u;
                v.num_layers = num_attention_layers;
                v.k_blk_bytes = k_blk_bytes;
                v.v_blk_bytes = v_blk_bytes;
                v.max_misses = far_lru_slots_per_layer;
                const hipError_t zerr = hipMemset(base + meta_off, 0, total_lru_bytes - meta_off);
                if (zerr != hipSuccess) {
                    return Status::hip_error("init Far-LRU metadata",
                                             hipGetErrorString(zerr), __FILE__, __LINE__);
                }
                pool.far_lru_view_ = v;
            }
        }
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

    pool.in_use_.assign(total_pages, false);
    pool.free_list_.resize(vram_pages);
    pool.host_free_list_.resize(host_pages);
    pool.seq_refs_.assign(total_pages, 0);
    pool.cache_refs_.assign(total_pages, 0);
    pool.page_state_.assign(total_pages, kPageFree);
    pool.free_pos_.assign(total_pages, 0);
    pool.cached_pos_.assign(total_pages, 0);
    for (uint32_t i = 0; i < vram_pages; ++i) {
        pool.free_list_[i] = i;
        pool.free_pos_[i] = i;
    }
    for (uint32_t i = 0; i < host_pages; ++i) {
        const PageId pid = vram_pages + i;
        pool.host_free_list_[i] = pid;
        pool.free_pos_[pid] = i;
    }

    return Result<PagedKVPool>(std::move(pool));
}

void PagedKVPool::bump_host_page_epoch(PageId page) {
    if (page < vram_num_pages_ || page >= num_pages_) return;
    const uint32_t local = page - vram_num_pages_;
    uint32_t ep = host_page_epoch_[local] + 1u;
    if (ep == 0u) {
        ep = 1u;
        reset_far_lru_tags_ = has_far_lru();
    }
    host_page_epoch_[local] = ep;
    if (host_epoch_dirty_[local] == 0u) {
        host_epoch_dirty_[local] = 1u;
        pending_host_epoch_pages_.push_back(local);
    }
}

void PagedKVPool::free_remove(PageId page) {
    auto& list = (page < vram_num_pages_) ? free_list_ : host_free_list_;
    const uint32_t pos = free_pos_[page];
    if (pos >= list.size() || list[pos] != page) {
        std::fprintf(stderr,
                     "KV_POOL free_remove inconsistent page=%u pos=%u size=%zu\n",
                     page, pos, list.size());
        return;
    }
    const PageId last = list.back();
    list[pos] = last;
    free_pos_[last] = pos;
    list.pop_back();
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
    if (free_list_.empty() && host_free_list_.empty() && reclaimer_) {
        (void)reclaimer_(1u, KVReclaimTarget::Any);
    }
    auto& list = !free_list_.empty() ? free_list_ : host_free_list_;
    if (list.empty()) {
        return Status::insufficient_memory("KV page pool exhausted", __FILE__, __LINE__);
    }

    PageId page = list.back();
    list.pop_back();
    free_pos_[page] = kInvalidPageId;
    page_state_[page] = kPageSeq;
    seq_refs_[page] = 1u;
    in_use_[page] = true;
    ++used_count_;
    if (page >= vram_num_pages_) {
        bump_host_page_epoch(page);
    }

    return page;
}

Result<PageId> PagedKVPool::allocate_host() {
    if (host_free_list_.empty() && reclaimer_) {
        (void)reclaimer_(1u, KVReclaimTarget::Host);
    }
    if (host_free_list_.empty()) {
        return Status::insufficient_memory("KV host L2 pool exhausted", __FILE__, __LINE__);
    }
    PageId page = host_free_list_.back();
    host_free_list_.pop_back();
    free_pos_[page] = kInvalidPageId;
    page_state_[page] = kPageSeq;
    seq_refs_[page] = 1u;
    in_use_[page] = true;
    ++used_count_;
    bump_host_page_epoch(page);
    return page;
}

Status PagedKVPool::sync_host_page_epochs(hipStream_t stream) {
    if (pending_host_epoch_pages_.empty()) return Status::make_ok();
    if (reset_far_lru_tags_) {
        const auto& lru = far_lru_view_;
        const size_t bytes = static_cast<size_t>(lru.num_layers) * lru.slots_per_layer * sizeof(uint64_t);
        const hipError_t err = hipMemsetAsync(lru.tags, 0, bytes, stream);
        if (err != hipSuccess) return Status::hip_error("invalidate Far-LRU tags", hipGetErrorString(err), __FILE__, __LINE__);
        reset_far_lru_tags_ = false;
    }
    std::size_t off = 0u;
    while (off < pending_host_epoch_pages_.size()) {
        const uint32_t chunk = static_cast<uint32_t>(
            std::min<std::size_t>(::shelf::kernel::kRotG4PageBatch, pending_host_epoch_pages_.size() - off));
        ::shelf::kernel::RotG4PageBatch<::shelf::kernel::RotG4HostEpochUpdate> batch{};
        for (uint32_t i = 0u; i < chunk; ++i) {
            const uint32_t local = pending_host_epoch_pages_[off + i];
            batch.entries[i].host_local_page = local;
            batch.entries[i].epoch = host_page_epoch_[local];
        }
        const hipError_t err = ::shelf::kernel::launch_rotg4_update_host_epochs(
            d_host_page_epoch_.data<uint32_t>(), host_num_pages_, batch, chunk, stream);
        if (err != hipSuccess) {
            return Status::hip_error("launch_rotg4_update_host_epochs",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        off += chunk;
    }
    for (const uint32_t local : pending_host_epoch_pages_) host_epoch_dirty_[local] = 0u;
    pending_host_epoch_pages_.clear();
    return Status::make_ok();
}

Status PagedKVPool::evict_pages_to_host(
    std::span<const std::pair<PageId, PageId>> pairs,
    hipStream_t stream) {
    if (pairs.empty()) return Status::make_ok();
    if (!is_tiered() || k_host_dev_ == nullptr || v_host_dev_ == nullptr) {
        return Status::invalid_state("evict_pages_to_host requires tiered RotG4 KV pool",
                                     __FILE__, __LINE__);
    }
    std::size_t off = 0u;
    while (off < pairs.size()) {
        const uint32_t chunk = static_cast<uint32_t>(
            std::min<std::size_t>(::shelf::kernel::kRotG4PageBatch, pairs.size() - off));
        ::shelf::kernel::RotG4PageBatch<::shelf::kernel::RotG4EvictPagePair> batch{};
        for (uint32_t i = 0u; i < chunk; ++i) {
            const PageId vram_pg = pairs[off + i].first;
            const PageId host_pg = pairs[off + i].second;
            if (vram_pg >= vram_num_pages_ || host_pg < vram_num_pages_ || host_pg >= num_pages_) {
                return Status::out_of_range("evict_pages_to_host page id out of range",
                                            __FILE__, __LINE__);
            }
            batch.entries[i].src_vram_page = vram_pg;
            batch.entries[i].dst_host_local_page = host_pg - vram_num_pages_;
            bump_host_page_epoch(host_pg);
        }
        const hipError_t err = ::shelf::kernel::launch_rotg4_evict_pages_to_host(
            k_pool_.data<uint8_t>(), v_pool_.data<uint8_t>(),
            k_host_dev_, v_host_dev_,
            vram_num_pages_, host_num_pages_,
            num_attention_layers_, page_tokens_, kv_heads_, rotg4_format_,
            batch, chunk, stream, head_dim_);
        if (err != hipSuccess) {
            return Status::hip_error("launch_rotg4_evict_pages_to_host",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        off += chunk;
    }
    return sync_host_page_epochs(stream);
}

Status PagedKVPool::migrate_active_cache_refs(PageId vram_page, PageId host_page) {
    if (vram_page >= vram_num_pages_ || host_page < vram_num_pages_ || host_page >= num_pages_) {
        return Status::out_of_range("migrate_active_cache_refs page id out of range",
                                    __FILE__, __LINE__);
    }
    if (cache_refs_[vram_page] == 0u) return Status::make_ok();
    if (!page_migrator_) {
        return Status::invalid_state("migrate_active_cache_refs requires page migrator",
                                     __FILE__, __LINE__);
    }
    if (page_state_[vram_page] != kPageSeq || seq_refs_[vram_page] != 1u ||
        page_state_[host_page] != kPageSeq || seq_refs_[host_page] != 1u ||
        cache_refs_[host_page] != 0u) {
        return Status::invalid_state("migrate_active_cache_refs invalid page state",
                                     __FILE__, __LINE__);
    }
    cache_refs_[host_page] = cache_refs_[vram_page];
    cache_refs_[vram_page] = 0u;
    page_migrator_(vram_page, host_page);
    return Status::make_ok();
}

Result<uint32_t> PagedKVPool::demote_cached_vram_pages(uint32_t needed, hipStream_t stream) {
    if (needed == 0u || !is_tiered() || !page_migrator_ || cached_list_.empty()) {
        return 0u;
    }
    uint32_t avail_vram_cached = 0u;
    for (PageId pg : cached_list_) {
        if (pg < vram_num_pages_ && page_state_[pg] == kPageCached &&
            seq_refs_[pg] == 0u && cache_refs_[pg] > 0u &&
            page_sink_slot(pg) == kInvalidSinkSlot) {
            ++avail_vram_cached;
            if (avail_vram_cached >= needed) break;
        }
    }
    if (avail_vram_cached == 0u) return 0u;

    std::vector<PageId> host_pages;
    host_pages.reserve(avail_vram_cached);
    for (uint32_t i = 0u; i < avail_vram_cached; ++i) {
        auto h = allocate_host();
        if (!h.ok()) break;
        host_pages.push_back(h.release());
    }
    if (host_pages.empty()) return 0u;

    std::vector<std::pair<PageId, PageId>> pairs;
    pairs.reserve(host_pages.size());
    for (PageId pg : cached_list_) {
        if (pairs.size() >= host_pages.size()) break;
        if (pg < vram_num_pages_ && page_state_[pg] == kPageCached &&
            seq_refs_[pg] == 0u && cache_refs_[pg] > 0u &&
            page_sink_slot(pg) == kInvalidSinkSlot) {
            pairs.emplace_back(pg, host_pages[pairs.size()]);
        }
    }
    for (std::size_t i = pairs.size(); i < host_pages.size(); ++i) {
        (void)release(host_pages[i]);
    }
    if (pairs.empty()) return 0u;

    Status ev_st = evict_pages_to_host(pairs, stream);
    if (!ev_st.ok()) {
        for (const auto& p : pairs) (void)release(p.second);
        return ev_st;
    }

    for (const auto& p : pairs) {
        const PageId vram_pg = p.first;
        const PageId host_pg = p.second;
        const uint32_t refs = cache_refs_[vram_pg];
        cached_remove(vram_pg);
        --cached_count_;
        cache_refs_[vram_pg] = 0u;
        page_state_[vram_pg] = kPageFree;
        free_pos_[vram_pg] = static_cast<uint32_t>(free_list_.size());
        free_list_.push_back(vram_pg);

        seq_refs_[host_pg] = 0u;
        in_use_[host_pg] = false;
        --used_count_;
        cache_refs_[host_pg] = refs;
        page_state_[host_pg] = kPageCached;
        cached_pos_[host_pg] = static_cast<uint32_t>(cached_list_.size());
        cached_list_.push_back(host_pg);
        ++cached_count_;

        page_migrator_(vram_pg, host_pg);
    }
    return static_cast<uint32_t>(pairs.size());
}

Result<FarLruStats> PagedKVPool::read_far_lru_stats(hipStream_t stream) const {
    FarLruStats out{};
    if (far_lru_view_.stats == nullptr || far_lru_view_.num_sets == 0u) {
        return out;
    }
    uint64_t raw[4]{};
    hipError_t err = hipSuccess;
    if (stream != nullptr) {
        err = hipMemcpyAsync(raw, far_lru_view_.stats, sizeof(raw), hipMemcpyDeviceToHost, stream);
        if (err == hipSuccess) err = hipStreamSynchronize(stream);
    } else {
        err = hipMemcpy(raw, far_lru_view_.stats, sizeof(raw), hipMemcpyDeviceToHost);
    }
    if (err != hipSuccess) {
        return Status::hip_error("read_far_lru_stats", hipGetErrorString(err), __FILE__, __LINE__);
    }
    out.hits = raw[0];
    out.misses = raw[1];
    out.overflow_fallbacks = raw[2];
    out.total_lookups = raw[3];
    return out;
}

Status PagedKVPool::reset_far_lru_stats(hipStream_t stream) {
    if (far_lru_view_.stats == nullptr || far_lru_view_.num_sets == 0u) {
        return Status::make_ok();
    }
    const hipError_t err = stream != nullptr
        ? hipMemsetAsync(far_lru_view_.stats, 0, 4u * sizeof(uint64_t), stream)
        : hipMemset(far_lru_view_.stats, 0, 4u * sizeof(uint64_t));
    if (err != hipSuccess) {
        return Status::hip_error("reset_far_lru_stats", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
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
    if (page >= vram_num_pages_) {
        bump_host_page_epoch(page);
    }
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
        cached_pos_[page] = static_cast<uint32_t>(cached_list_.size());
        cached_list_.push_back(page);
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
        auto& list = (page < vram_num_pages_) ? free_list_ : host_free_list_;
        free_pos_[page] = static_cast<uint32_t>(list.size());
        list.push_back(page);
        if (page >= vram_num_pages_) {
            bump_host_page_epoch(page);
        }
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
        auto& list = (page < vram_num_pages_) ? free_list_ : host_free_list_;
        free_pos_[page] = static_cast<uint32_t>(list.size());
        list.push_back(page);
        if (page >= vram_num_pages_) {
            bump_host_page_epoch(page);
        }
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
    if ((dtype_ != KVCacheDType::ROTG4 && dtype_ != KVCacheDType::SR_KV) || sink_slots_ == 0u ||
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

std::size_t PagedKVPool::sink_plane_bytes() const noexcept {
    if (!sink_slots_) return 0u;
    const uint32_t st = dtype_ == KVCacheDType::SR_KV ? sr_kv_format_.sink_tokens
                                                       : rotg4_format_.sink_tokens;
    return static_cast<std::size_t>(st) * kv_heads_ * head_dim_ *
           sizeof(uint16_t) * num_attention_layers_;
}

namespace {

template<class Byte>
Status transfer_sink(const PagedKVPool& pool, std::span<const PageId> pages,
                     std::span<Byte> k, std::span<Byte> v, hipStream_t stream) {
    const auto bytes = pool.sink_plane_bytes();
    if (k.size() != bytes || v.size() != bytes)
        return Status::invalid_argument("RotG4 sink size mismatch", __FILE__, __LINE__);
    if (!bytes) return Status::make_ok();
    const auto view = make_paged_kv_rotg4_view(pool);
    const std::size_t stride = static_cast<std::size_t>(view.sink_elems_per_layer) * sizeof(uint16_t);
    const std::size_t slot_bytes = static_cast<std::size_t>(view.sink_elems_per_slot) * sizeof(uint16_t);
    const auto count = std::min(pages.size(), (bytes / view.num_attention_layers + slot_bytes - 1u) / slot_bytes);
    for (std::size_t i = 0; i < count; ++i) {
        if (pool.page_sink_slot(pages[i]) >= view.sink_slots)
            return Status::insufficient_memory("RotG4 sink slot unavailable", __FILE__, __LINE__);
    }
    std::size_t offset = 0;
    for (std::size_t i = 0; i < count; ++i) {
        const auto sid = pool.page_sink_slot(pages[i]);
        const auto width = std::min(slot_bytes, (bytes - offset) / view.num_attention_layers);
        for (bool key : {true, false}) {
            auto* host = (key ? k : v).data() + offset;
            auto* device = (key ? view.k_sink_pool : view.v_sink_pool) +
                           static_cast<std::size_t>(sid) * view.sink_elems_per_slot;
            hipError_t err;
            if constexpr (std::is_const_v<Byte>)
                err = hipMemcpy2DAsync(device, stride, host, width, width, view.num_attention_layers,
                                       hipMemcpyHostToDevice, stream);
            else
                err = hipMemcpy2DAsync(host, width, device, stride, width, view.num_attention_layers,
                                       hipMemcpyDeviceToHost, stream);
            if (err != hipSuccess) {
                const auto sync = hipStreamSynchronize(stream);
                return Status::hip_error("RotG4 sink transfer",
                    hipGetErrorString(sync == hipSuccess ? err : sync), __FILE__, __LINE__);
            }
        }
        offset += width * view.num_attention_layers;
    }
    if constexpr (!std::is_const_v<Byte>) {
        std::fill(k.begin() + offset, k.end(), 0u);
        std::fill(v.begin() + offset, v.end(), 0u);
    }
    return Status::make_ok();
}

}

Status PagedKVPool::save_sink(std::span<const PageId> pages, std::span<uint8_t> k,
                              std::span<uint8_t> v, hipStream_t stream) const {
    return transfer_sink(*this, pages, k, v, stream);
}

Status PagedKVPool::load_sink(std::span<const PageId> pages, std::span<const uint8_t> k,
                              std::span<const uint8_t> v, hipStream_t stream) const {
    return transfer_sink(*this, pages, k, v, stream);
}

Status PagedKVPool::ensure_sink_page(PageId page, hipStream_t stream) {
    if ((dtype_ != KVCacheDType::ROTG4 && dtype_ != KVCacheDType::SR_KV) || sink_slots_ == 0u ||
        page >= num_pages_ || d_page_sink_id_.ndim() == 0u ||
        page >= page_sink_id_.size()) {
        return Status::make_ok();
    }
    if (page_sink_id_[page] != kInvalidSinkSlot) {
        return Status::make_ok();
    }
    if (sink_free_list_.empty() && reclaimer_) (void)reclaimer_(1u, KVReclaimTarget::Sink);
    if (sink_free_list_.empty())
        return Status::insufficient_memory("sink slots exhausted", __FILE__, __LINE__);
    const uint32_t sid = sink_free_list_.back();
    sink_free_list_.pop_back();
    page_sink_id_[page] = sid;
    const hipError_t err = hipMemsetD32Async(
        reinterpret_cast<hipDeviceptr_t>(d_page_sink_id_.data<uint32_t>() + page),
        static_cast<int>(sid), 1, stream);
    if (err != hipSuccess) {
        sink_free_list_.push_back(sid);
        page_sink_id_[page] = kInvalidSinkSlot;
        return Status::hip_error("ensure_sink_page hipMemsetD32Async",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    if (dtype_ == KVCacheDType::SR_KV && sr_kv_stats_state_.ndim() > 0u) {
        const std::size_t slot_states =
            static_cast<std::size_t>(num_attention_layers_) * kv_heads_;
        const hipError_t serr = hipMemsetAsync(
            sr_kv_stats_state_.data<uint32_t>() + static_cast<std::size_t>(sid) * slot_states,
            0, slot_states * sizeof(uint32_t), stream);
        if (serr != hipSuccess) {
            return Status::hip_error("ensure_sink_page clear SR-KV stats_state",
                                     hipGetErrorString(serr), __FILE__, __LINE__);
        }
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
    if (page >= vram_num_pages_) return gpu::Tensor{};

    std::size_t elems_per_page = dtype_ == KVCacheDType::SR_KV
        ? static_cast<std::size_t>(::shelf::kernel::sr_kv_k_page_bytes(sr_kv_format_, kv_heads_, head_dim_))
        : (dtype_ == KVCacheDType::ROTG4
               ? static_cast<std::size_t>(page_tokens_) * kv_heads_ *
                     ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format_, head_dim_)
               : static_cast<std::size_t>(page_tokens_) * kv_heads_ * head_dim_);
    std::size_t elems_per_layer = static_cast<std::size_t>(vram_num_pages_) * elems_per_page;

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
    if (page >= vram_num_pages_) return gpu::Tensor{};

    std::size_t elems_per_page = dtype_ == KVCacheDType::SR_KV
        ? static_cast<std::size_t>(::shelf::kernel::sr_kv_v_page_bytes(sr_kv_format_, kv_heads_, head_dim_))
        : (dtype_ == KVCacheDType::ROTG4
               ? static_cast<std::size_t>(page_tokens_) * kv_heads_ *
                     ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format_, head_dim_)
               : static_cast<std::size_t>(page_tokens_) * kv_heads_ * head_dim_);
    std::size_t elems_per_layer = static_cast<std::size_t>(vram_num_pages_) * elems_per_page;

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
    if (dtype_ == KVCacheDType::SR_KV && sr_kv_format_ != src.sr_kv_format_) {
        return Status::invalid_argument("KV page copy SR-KV format mismatch", __FILE__, __LINE__);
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
        ::shelf::kernel::rotg4_k_slot_bytes(rotg4_format_, head_dim_);
    const std::size_t rotg4_v_bytes = static_cast<std::size_t>(page_tokens_) * kv_heads_ *
        ::shelf::kernel::rotg4_v_slot_bytes(rotg4_format_, head_dim_);
    const std::size_t scale_elems_per_page =
        static_cast<std::size_t>(page_tokens_) * kv_heads_;
    const std::size_t scale_bytes = scale_elems_per_page * sizeof(float);

    if (cache_refs_[dst_page] != 0u || seq_refs_[dst_page] > 1u) {
        return Status::invalid_state("cannot overwrite shared KV page", __FILE__, __LINE__);
    }
    if (&src == this && src_page == dst_page) return Status::make_ok();
    uint32_t src_sid = kInvalidSinkSlot;
    uint32_t dst_sid = kInvalidSinkSlot;
    if ((dtype_ == KVCacheDType::ROTG4 || dtype_ == KVCacheDType::SR_KV) && sink_slots_ > 0u) {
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

    if (dtype_ == KVCacheDType::SR_KV) {
        const std::size_t k_pbytes =
            ::shelf::kernel::sr_kv_k_page_bytes(sr_kv_format_, kv_heads_, head_dim_);
        const std::size_t v_pbytes =
            ::shelf::kernel::sr_kv_v_page_bytes(sr_kv_format_, kv_heads_, head_dim_);
        for (uint32_t layer = 0u; layer < num_attention_layers_; ++layer) {
            hipError_t err = hipMemcpyAsync(
                k_view(layer, dst_page).data<uint8_t>(),
                src.k_view(layer, src_page).data<uint8_t>(),
                k_pbytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from SR-KV K", hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpyAsync(
                v_view(layer, dst_page).data<uint8_t>(),
                src.v_view(layer, src_page).data<uint8_t>(),
                v_pbytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from SR-KV V", hipGetErrorString(err), __FILE__, __LINE__);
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
                    return Status::hip_error("copy_page_from SR-KV sink K", hipGetErrorString(err), __FILE__, __LINE__);
                }
                err = hipMemcpyAsync(
                    v_sink_pool_.data<uint16_t>() + d_off,
                    src.v_sink_pool_.data<uint16_t>() + s_off,
                    s_bytes, hipMemcpyDeviceToDevice, stream);
                if (err != hipSuccess) {
                    return Status::hip_error("copy_page_from SR-KV sink V", hipGetErrorString(err), __FILE__, __LINE__);
                }
            }
        }
        if (src_sid != kInvalidSinkSlot && dst_sid != kInvalidSinkSlot &&
            src.sr_kv_stats_pool_.ndim() > 0 && sr_kv_stats_pool_.ndim() > 0) {
            const std::size_t sp_slot_elems =
                static_cast<std::size_t>(num_attention_layers_) * kv_heads_ * 4u * head_dim_;
            hipError_t err = hipMemcpyAsync(
                sr_kv_stats_pool_.data<float>() + static_cast<std::size_t>(dst_sid) * sp_slot_elems,
                src.sr_kv_stats_pool_.data<float>() + static_cast<std::size_t>(src_sid) * sp_slot_elems,
                sp_slot_elems * sizeof(float), hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from SR-KV stats_pool", hipGetErrorString(err), __FILE__, __LINE__);
            }
            const std::size_t ss_slot_elems =
                static_cast<std::size_t>(num_attention_layers_) * kv_heads_;
            err = hipMemcpyAsync(
                sr_kv_stats_state_.data<uint32_t>() + static_cast<std::size_t>(dst_sid) * ss_slot_elems,
                src.sr_kv_stats_state_.data<uint32_t>() + static_cast<std::size_t>(src_sid) * ss_slot_elems,
                ss_slot_elems * sizeof(uint32_t), hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from SR-KV stats_state", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        return Status::make_ok();
    }

    for (uint32_t layer = 0; layer < num_attention_layers_; ++layer) {
        if (dtype_ == KVCacheDType::ROTG4) {
            const bool src_host = src_page >= src.vram_num_pages_;
            const bool dst_host = dst_page >= vram_num_pages_;
            const uint8_t* src_k_ptr = src_host
                ? (src.k_host_dev_ +
                   (static_cast<std::size_t>(layer) * src.host_num_pages_ +
                    (src_page - src.vram_num_pages_)) * rotg4_k_bytes)
                : src.k_view(layer, src_page).data<uint8_t>();
            const uint8_t* src_v_ptr = src_host
                ? (src.v_host_dev_ +
                   (static_cast<std::size_t>(layer) * src.host_num_pages_ +
                    (src_page - src.vram_num_pages_)) * rotg4_v_bytes)
                : src.v_view(layer, src_page).data<uint8_t>();
            uint8_t* dst_k_ptr = dst_host
                ? (k_host_dev_ +
                   (static_cast<std::size_t>(layer) * host_num_pages_ +
                    (dst_page - vram_num_pages_)) * rotg4_k_bytes)
                : k_view(layer, dst_page).data<uint8_t>();
            uint8_t* dst_v_ptr = dst_host
                ? (v_host_dev_ +
                   (static_cast<std::size_t>(layer) * host_num_pages_ +
                    (dst_page - vram_num_pages_)) * rotg4_v_bytes)
                : v_view(layer, dst_page).data<uint8_t>();
            if (src_k_ptr == nullptr || src_v_ptr == nullptr ||
                dst_k_ptr == nullptr || dst_v_ptr == nullptr) {
                return Status::invalid_state("KV page copy pointer unavailable", __FILE__, __LINE__);
            }
            hipError_t err = hipMemcpyAsync(
                dst_k_ptr, src_k_ptr, rotg4_k_bytes,
                hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("copy_page_from RotG4 K", hipGetErrorString(err), __FILE__, __LINE__);
            }
            err = hipMemcpyAsync(
                dst_v_ptr, src_v_ptr, rotg4_v_bytes,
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
            continue;
        }
        const gpu::Tensor src_k = src.k_view(layer, src_page);
        const gpu::Tensor src_v = src.v_view(layer, src_page);
        const gpu::Tensor dst_k = k_view(layer, dst_page);
        const gpu::Tensor dst_v = v_view(layer, dst_page);
        if (src_k.ndim() == 0 || src_v.ndim() == 0 || dst_k.ndim() == 0 || dst_v.ndim() == 0) {
            return Status::invalid_state("KV page copy view unavailable", __FILE__, __LINE__);
        }
        if (dtype_ == KVCacheDType::FP8_E4M3) {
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

    if (dst_page >= vram_num_pages_) {
        bump_host_page_epoch(dst_page);
        Status est = sync_host_page_epochs(stream);
        if (!est.ok()) return est;
    }

    return Status::make_ok();
}

}
}
