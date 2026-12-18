#include <shelf/inference/state/cold_page_codec.h>

#include <algorithm>
#include <cstring>
#include <utility>

namespace shelf {
namespace state {
namespace {

__device__ __forceinline__ void copy_slice_bytes(
    uint8_t* dst,
    const uint8_t* src,
    uint32_t bytes,
    uint32_t tid,
    uint32_t stride) {
    const uintptr_t addr_or =
        reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((addr_or & 15u) == 0u && (bytes & 15u) == 0u) {
        const uint32_t vecs = bytes >> 4;
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        const uint4* src4 = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = tid; i < vecs; i += stride) {
            dst4[i] = src4[i];
        }
        return;
    }
    if ((addr_or & 3u) == 0u && (bytes & 3u) == 0u) {
        const uint32_t words = bytes >> 2;
        uint32_t* dst32 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* src32 = reinterpret_cast<const uint32_t*>(src);
        for (uint32_t i = tid; i < words; i += stride) {
            dst32[i] = src32[i];
        }
        return;
    }
    for (uint32_t i = tid; i < bytes; i += stride) {
        dst[i] = src[i];
    }
}

template <bool kPack>
__global__ void cold_page_transfer_kernel(
    uint8_t* __restrict__ packed_base,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    uint8_t* __restrict__ k_scale_pool,
    uint8_t* __restrict__ v_scale_pool,
    const PageId* __restrict__ page_ids,
    uint32_t vram_num_pages,
    uint32_t k_bytes_per_page,
    uint32_t v_bytes_per_page,
    uint32_t scale_bytes_per_page,
    std::size_t layer_packed_bytes,
    std::size_t page_packed_bytes,
    uint8_t* __restrict__ k_host_pool,
    uint8_t* __restrict__ v_host_pool,
    uint32_t host_num_pages) {
    const uint32_t batch_idx = blockIdx.x;
    const uint32_t layer = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = blockDim.x;
    const PageId page_id = page_ids[batch_idx];

    uint8_t* packed_layer = packed_base +
        static_cast<std::size_t>(batch_idx) * page_packed_bytes +
        static_cast<std::size_t>(layer) * layer_packed_bytes;
    uint8_t* packed_k = packed_layer;
    uint8_t* packed_v = packed_k + k_bytes_per_page;

    const bool is_host =
        k_host_pool != nullptr && v_host_pool != nullptr && page_id >= vram_num_pages;
    const std::size_t slot_index = is_host
        ? (static_cast<std::size_t>(layer) * host_num_pages + (page_id - vram_num_pages))
        : (static_cast<std::size_t>(layer) * vram_num_pages + page_id);
    uint8_t* pool_k = (is_host ? k_host_pool : k_pool) + slot_index * k_bytes_per_page;
    uint8_t* pool_v = (is_host ? v_host_pool : v_pool) + slot_index * v_bytes_per_page;

    if constexpr (kPack) {
        copy_slice_bytes(packed_k, pool_k, k_bytes_per_page, tid, stride);
        copy_slice_bytes(packed_v, pool_v, v_bytes_per_page, tid, stride);
        if (scale_bytes_per_page != 0u) {
            uint8_t* packed_ks = packed_v + v_bytes_per_page;
            uint8_t* packed_vs = packed_ks + scale_bytes_per_page;
            const uint8_t* pool_ks = k_scale_pool + slot_index * scale_bytes_per_page;
            const uint8_t* pool_vs = v_scale_pool + slot_index * scale_bytes_per_page;
            copy_slice_bytes(packed_ks, pool_ks, scale_bytes_per_page, tid, stride);
            copy_slice_bytes(packed_vs, pool_vs, scale_bytes_per_page, tid, stride);
        }
    } else {
        copy_slice_bytes(pool_k, packed_k, k_bytes_per_page, tid, stride);
        copy_slice_bytes(pool_v, packed_v, v_bytes_per_page, tid, stride);
        if (scale_bytes_per_page != 0u) {
            const uint8_t* packed_ks = packed_v + v_bytes_per_page;
            const uint8_t* packed_vs = packed_ks + scale_bytes_per_page;
            uint8_t* pool_ks = k_scale_pool + slot_index * scale_bytes_per_page;
            uint8_t* pool_vs = v_scale_pool + slot_index * scale_bytes_per_page;
            copy_slice_bytes(pool_ks, packed_ks, scale_bytes_per_page, tid, stride);
            copy_slice_bytes(pool_vs, packed_vs, scale_bytes_per_page, tid, stride);
        }
    }
}

Status validate_cold_pages(const PagedKVPool& pool, std::span<const PageId> page_ids,
                           ColdPageCodec::SinkStorage storage) {
    for (PageId page : page_ids) {
        if (storage == ColdPageCodec::SinkStorage::Reject && pool.page_sink_slot(page) != kInvalidSinkSlot) {
            return Status::unsupported("cold KV pages cannot carry FP16 sink data", __FILE__, __LINE__);
        }
        if (page >= pool.num_pages()) {
            return Status::invalid_argument("KV page id out of range", __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

struct PoolByteLayout {
    uint8_t* k_pool = nullptr;
    uint8_t* v_pool = nullptr;
    uint8_t* k_host_pool = nullptr;
    uint8_t* v_host_pool = nullptr;
    uint8_t* k_scale_pool = nullptr;
    uint8_t* v_scale_pool = nullptr;
    uint32_t vram_num_pages = 0u;
    uint32_t host_num_pages = 0u;
    uint32_t k_bytes_per_page = 0u;
    uint32_t v_bytes_per_page = 0u;
    uint32_t scale_bytes_per_page = 0u;
    std::size_t layer_packed_bytes = 0u;
    std::size_t page_packed_bytes = 0u;
};

Result<PoolByteLayout> describe_pool_layout(const PagedKVPool& pool) {
    if (pool.num_pages() == 0u || pool.num_attention_layers() == 0u ||
        pool.page_tokens() == 0u || pool.kv_heads() == 0u || pool.head_dim() == 0u) {
        return Status::invalid_argument("invalid KV pool geometry", __FILE__, __LINE__);
    }
    PoolByteLayout layout;
    layout.vram_num_pages = pool.vram_num_pages() != 0u ? pool.vram_num_pages() : pool.num_pages();
    layout.host_num_pages = pool.host_num_pages();
    if (pool.dtype() == KVCacheDType::ROTG4) {
        const PagedKVPoolRotG4View view = make_paged_kv_rotg4_view(pool);
        layout.k_pool = view.k_pool;
        layout.v_pool = view.v_pool;
        layout.k_host_pool = view.k_host_pool;
        layout.v_host_pool = view.v_host_pool;
        layout.k_bytes_per_page = view.k_bytes_per_page;
        layout.v_bytes_per_page = view.v_bytes_per_page;
        layout.scale_bytes_per_page = 0u;
    } else if (pool.dtype() == KVCacheDType::FP8_E4M3) {
        const PagedKVPoolFP8View view = make_paged_kv_fp8_view(pool);
        layout.k_pool = reinterpret_cast<uint8_t*>(view.k_pool);
        layout.v_pool = reinterpret_cast<uint8_t*>(view.v_pool);
        layout.k_scale_pool = reinterpret_cast<uint8_t*>(view.k_scale_pool);
        layout.v_scale_pool = reinterpret_cast<uint8_t*>(view.v_scale_pool);
        layout.k_bytes_per_page =
            static_cast<uint32_t>(view.elems_per_page * sizeof(fp8e4m3_storage_t));
        layout.v_bytes_per_page = layout.k_bytes_per_page;
        layout.scale_bytes_per_page =
            static_cast<uint32_t>(view.page_tokens * view.kv_heads * sizeof(float));
        if (layout.k_scale_pool == nullptr || layout.v_scale_pool == nullptr) {
            return Status::invalid_state("FP8 KV scale pool missing", __FILE__, __LINE__);
        }
    } else {
        const PagedKVPoolBF16View view = make_paged_kv_bf16_view(pool);
        layout.k_pool = reinterpret_cast<uint8_t*>(view.k_pool);
        layout.v_pool = reinterpret_cast<uint8_t*>(view.v_pool);
        layout.k_bytes_per_page =
            static_cast<uint32_t>(view.elems_per_page * sizeof(bf16_t));
        layout.v_bytes_per_page = layout.k_bytes_per_page;
        layout.scale_bytes_per_page = 0u;
    }
    if (layout.k_pool == nullptr || layout.v_pool == nullptr) {
        return Status::invalid_state("KV pool device pointer missing", __FILE__, __LINE__);
    }
    layout.layer_packed_bytes =
        static_cast<std::size_t>(layout.k_bytes_per_page) +
        static_cast<std::size_t>(layout.v_bytes_per_page) +
        2u * static_cast<std::size_t>(layout.scale_bytes_per_page);
    layout.page_packed_bytes =
        static_cast<std::size_t>(pool.num_attention_layers()) * layout.layer_packed_bytes;
    if (layout.page_packed_bytes != pool.bytes_per_page()) {
        return Status::invalid_state("packed KV page size mismatch", __FILE__, __LINE__);
    }
    return layout;
}

}

std::size_t ColdPageCodec::packed_page_bytes(const PagedKVPool& pool) noexcept {
    return pool.bytes_per_page();
}

Result<ColdPageCodec> ColdPageCodec::create(uint32_t max_batch_pages, SinkStorage sink_storage) {
    if (max_batch_pages == 0u) {
        return Status::invalid_argument("max_batch_pages must be > 0", __FILE__, __LINE__);
    }
    ColdPageCodec codec;
    codec.max_batch_pages_ = max_batch_pages;
    codec.sink_storage_ = sink_storage;
    const std::size_t id_bytes = static_cast<std::size_t>(max_batch_pages) * sizeof(PageId);
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        hipError_t err = hipMalloc(reinterpret_cast<void**>(&codec.d_page_ids_[s]), id_bytes);
        if (err != hipSuccess || codec.d_page_ids_[s] == nullptr) {
            (void)codec.shutdown();
            return Status::hip_error("ColdPageCodec hipMalloc page_ids", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        err = hipHostMalloc(reinterpret_cast<void**>(&codec.h_page_ids_[s]), id_bytes,
                            hipHostMallocDefault);
        if (err != hipSuccess || codec.h_page_ids_[s] == nullptr) {
            (void)codec.shutdown();
            return Status::hip_error("ColdPageCodec hipHostMalloc page_ids",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        err = hipEventCreateWithFlags(&codec.ids_consumed_[s], hipEventDisableTiming);
        if (err != hipSuccess) {
            (void)codec.shutdown();
            return Status::hip_error("ColdPageCodec create event", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    return codec;
}

ColdPageCodec::ColdPageCodec(ColdPageCodec&& other) noexcept
    : max_batch_pages_(std::exchange(other.max_batch_pages_, 0u)),
      slot_cursor_(std::exchange(other.slot_cursor_, 0u)), sink_storage_(other.sink_storage_) {
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        ids_consumed_[s] = std::exchange(other.ids_consumed_[s], nullptr);
        ids_recorded_[s] = std::exchange(other.ids_recorded_[s], false);
        d_page_ids_[s] = std::exchange(other.d_page_ids_[s], nullptr);
        h_page_ids_[s] = std::exchange(other.h_page_ids_[s], nullptr);
        d_staging_[s] = std::exchange(other.d_staging_[s], nullptr);
        d_staging_bytes_[s] = std::exchange(other.d_staging_bytes_[s], 0u);
    }
}

ColdPageCodec& ColdPageCodec::operator=(ColdPageCodec&& other) noexcept {
    if (this == &other) return *this;
    (void)shutdown();
    max_batch_pages_ = std::exchange(other.max_batch_pages_, 0u);
    slot_cursor_ = std::exchange(other.slot_cursor_, 0u);
    sink_storage_ = other.sink_storage_;
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        ids_consumed_[s] = std::exchange(other.ids_consumed_[s], nullptr);
        ids_recorded_[s] = std::exchange(other.ids_recorded_[s], false);
        d_page_ids_[s] = std::exchange(other.d_page_ids_[s], nullptr);
        h_page_ids_[s] = std::exchange(other.h_page_ids_[s], nullptr);
        d_staging_[s] = std::exchange(other.d_staging_[s], nullptr);
        d_staging_bytes_[s] = std::exchange(other.d_staging_bytes_[s], 0u);
    }
    return *this;
}

ColdPageCodec::~ColdPageCodec() noexcept {
    (void)shutdown();
}

Status ColdPageCodec::shutdown() noexcept {
    Status first_error = Status::make_ok();
    for (uint32_t s = 0u; s < kStagingSlots; ++s) {
        if (ids_consumed_[s] != nullptr) {
            if (ids_recorded_[s]) {
                const auto sync = hipEventSynchronize(ids_consumed_[s]);
                if (sync != hipSuccess && first_error.ok()) {
                    first_error = Status::hip_error("ColdPageCodec wait", hipGetErrorString(sync),
                                                    __FILE__, __LINE__);
                }
            }
            const auto err = hipEventDestroy(ids_consumed_[s]);
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("ColdPageCodec destroy event",
                                                hipGetErrorString(err), __FILE__, __LINE__);
            }
            ids_consumed_[s] = nullptr;
            ids_recorded_[s] = false;
        }
        if (d_staging_[s] != nullptr) {
            const hipError_t err = hipFree(d_staging_[s]);
            d_staging_[s] = nullptr;
            d_staging_bytes_[s] = 0u;
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("ColdPageCodec hipFree staging",
                                                hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        if (h_page_ids_[s] != nullptr) {
            const hipError_t err = hipHostFree(h_page_ids_[s]);
            h_page_ids_[s] = nullptr;
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("ColdPageCodec hipHostFree page_ids",
                                                hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        if (d_page_ids_[s] != nullptr) {
            const hipError_t err = hipFree(d_page_ids_[s]);
            d_page_ids_[s] = nullptr;
            if (err != hipSuccess && first_error.ok()) {
                first_error = Status::hip_error("ColdPageCodec hipFree page_ids",
                                                hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
    }
    max_batch_pages_ = 0u;
    slot_cursor_ = 0u;
    return first_error;
}

Status ColdPageCodec::ensure_staging(uint32_t slot, std::size_t required_bytes) {
    if (required_bytes == 0u || required_bytes <= d_staging_bytes_[slot]) {
        return Status::make_ok();
    }
    if (ids_recorded_[slot] && ids_consumed_[slot] != nullptr) {
        const hipError_t wait = hipEventSynchronize(ids_consumed_[slot]);
        ids_recorded_[slot] = false;
        if (wait != hipSuccess) {
            return Status::hip_error("ColdPageCodec staging grow wait",
                                     hipGetErrorString(wait), __FILE__, __LINE__);
        }
    }
    if (d_staging_[slot] != nullptr) {
        const hipError_t free_err = hipFree(d_staging_[slot]);
        d_staging_[slot] = nullptr;
        d_staging_bytes_[slot] = 0u;
        if (free_err != hipSuccess) {
            return Status::hip_error("ColdPageCodec hipFree staging grow",
                                     hipGetErrorString(free_err), __FILE__, __LINE__);
        }
    }
    const hipError_t alloc_err = hipMalloc(&d_staging_[slot], required_bytes);
    if (alloc_err != hipSuccess || d_staging_[slot] == nullptr) {
        d_staging_[slot] = nullptr;
        d_staging_bytes_[slot] = 0u;
        return Status::hip_error("ColdPageCodec hipMalloc staging",
                                 hipGetErrorString(alloc_err), __FILE__, __LINE__);
    }
    d_staging_bytes_[slot] = required_bytes;
    return Status::make_ok();
}

Status ColdPageCodec::launch_transfer_slot(
    uint32_t slot,
    const PagedKVPool& pool,
    std::span<const PageId> page_ids,
    void* packed_device,
    bool pack,
    hipStream_t stream,
    bool record_event) {
    if (page_ids.empty()) return Status::make_ok();
    if (d_page_ids_[slot] == nullptr || h_page_ids_[slot] == nullptr || max_batch_pages_ == 0u) {
        return Status::invalid_state("ColdPageCodec is not initialized", __FILE__, __LINE__);
    }
    if (page_ids.size() > max_batch_pages_) {
        return Status::invalid_argument("ColdPageCodec batch exceeds max_batch_pages",
                                        __FILE__, __LINE__);
    }
    if (packed_device == nullptr) {
        return Status::invalid_argument("packed device pointer is null", __FILE__, __LINE__);
    }
    auto layout_res = describe_pool_layout(pool);
    if (!layout_res.ok()) return layout_res.status();
    const PoolByteLayout layout = layout_res.value();

    if (ids_recorded_[slot]) {
        const auto wait = hipEventSynchronize(ids_consumed_[slot]);
        ids_recorded_[slot] = false;
        if (wait != hipSuccess) {
            return Status::hip_error("ColdPageCodec wait", hipGetErrorString(wait),
                                     __FILE__, __LINE__);
        }
    }
    const uint32_t chunk = static_cast<uint32_t>(page_ids.size());
    std::memcpy(h_page_ids_[slot], page_ids.data(), chunk * sizeof(PageId));
    const hipError_t copy_err = hipMemcpyAsync(
        d_page_ids_[slot], h_page_ids_[slot], chunk * sizeof(PageId),
        hipMemcpyHostToDevice, stream);
    if (copy_err != hipSuccess) {
        return Status::hip_error("ColdPageCodec page_ids H2D",
                                 hipGetErrorString(copy_err), __FILE__, __LINE__);
    }
    uint8_t* chunk_packed = static_cast<uint8_t*>(packed_device);
    const dim3 grid(chunk, pool.num_attention_layers(), 1u);
    const dim3 block(256u, 1u, 1u);
    if (pack) {
        hipLaunchKernelGGL(
            cold_page_transfer_kernel<true>, grid, block, 0, stream,
            chunk_packed, layout.k_pool, layout.v_pool, layout.k_scale_pool,
            layout.v_scale_pool, d_page_ids_[slot], layout.vram_num_pages,
            layout.k_bytes_per_page, layout.v_bytes_per_page,
            layout.scale_bytes_per_page, layout.layer_packed_bytes,
            layout.page_packed_bytes, layout.k_host_pool, layout.v_host_pool,
            layout.host_num_pages);
    } else {
        hipLaunchKernelGGL(
            cold_page_transfer_kernel<false>, grid, block, 0, stream,
            chunk_packed, layout.k_pool, layout.v_pool, layout.k_scale_pool,
            layout.v_scale_pool, d_page_ids_[slot], layout.vram_num_pages,
            layout.k_bytes_per_page, layout.v_bytes_per_page,
            layout.scale_bytes_per_page, layout.layer_packed_bytes,
            layout.page_packed_bytes, layout.k_host_pool, layout.v_host_pool,
            layout.host_num_pages);
    }
    const hipError_t launch_err = hipGetLastError();
    if (record_event) {
        const hipError_t record = hipEventRecord(ids_consumed_[slot], stream);
        if (record != hipSuccess) {
            const auto sync = hipStreamSynchronize(stream);
            if (sync != hipSuccess) {
                return Status::hip_error("ColdPageCodec sync", hipGetErrorString(sync),
                                         __FILE__, __LINE__);
            }
            return Status::hip_error("ColdPageCodec record", hipGetErrorString(record),
                                     __FILE__, __LINE__);
        }
        ids_recorded_[slot] = true;
    }
    if (launch_err != hipSuccess) {
        return Status::hip_error("ColdPageCodec kernel launch",
                                 hipGetErrorString(launch_err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status ColdPageCodec::launch_transfer(
    const PagedKVPool& pool,
    std::span<const PageId> page_ids,
    void* packed_device,
    bool pack,
    hipStream_t stream) {
    if (page_ids.empty()) return Status::make_ok();
    if (max_batch_pages_ == 0u) {
        return Status::invalid_state("ColdPageCodec is not initialized", __FILE__, __LINE__);
    }
    if (packed_device == nullptr) {
        return Status::invalid_argument("packed device pointer is null", __FILE__, __LINE__);
    }
    const std::size_t page_bytes = packed_page_bytes(pool);
    std::size_t offset = 0u;
    while (offset < page_ids.size()) {
        const uint32_t chunk = static_cast<uint32_t>(
            std::min<std::size_t>(max_batch_pages_, page_ids.size() - offset));
        const uint32_t slot = (slot_cursor_++) % kStagingSlots;
        uint8_t* chunk_packed = static_cast<uint8_t*>(packed_device) + offset * page_bytes;
        const Status st = launch_transfer_slot(
            slot, pool, page_ids.subspan(offset, chunk), chunk_packed, pack, stream);
        if (!st.ok()) return st;
        offset += chunk;
    }
    return Status::make_ok();
}

Status ColdPageCodec::pack_pages_device(
    const PagedKVPool& pool,
    std::span<const PageId> page_ids,
    void* dst_device_packed,
    hipStream_t stream) {
    const Status valid = validate_cold_pages(pool, page_ids, sink_storage_);
    if (!valid.ok()) return valid;
    return launch_transfer(pool, page_ids, dst_device_packed, true, stream);
}

Status ColdPageCodec::unpack_pages_device(
    PagedKVPool& pool,
    std::span<const PageId> page_ids,
    const void* src_device_packed,
    hipStream_t stream) {
    const Status valid = validate_cold_pages(pool, page_ids, sink_storage_);
    if (!valid.ok()) return valid;
    if (pool.sink_slots() != 0u) {
        for (PageId page : page_ids) {
            const Status clear = pool.clear_sink_device_if_dirty(page, stream);
            if (!clear.ok()) return clear;
        }
    }
    Status st = launch_transfer(pool, page_ids, const_cast<void*>(src_device_packed),
                                false, stream);
    if (!st.ok()) return st;
    if (pool.is_tiered()) {
        for (PageId page : page_ids) {
            if (page >= pool.vram_num_pages()) pool.mark_host_page_written(page);
        }
        if (pool.has_pending_host_epoch_updates()) {
            return pool.sync_host_page_epochs(stream);
        }
    }
    return Status::make_ok();
}

namespace {

Status drain_failed_transfer(hipStream_t stream, const Status& error) {
    const auto sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess)
        return Status::hip_error("ColdPageCodec drain", hipGetErrorString(sync), __FILE__, __LINE__);
    return error;
}

}

Status ColdPageCodec::pack_pages_to_host_async(
    const PagedKVPool& pool,
    std::span<const PageId> page_ids,
    void* dst_host_packed,
    std::size_t dst_bytes,
    hipStream_t stream) {
    if (page_ids.empty()) return Status::make_ok();
    const Status valid = validate_cold_pages(pool, page_ids, sink_storage_);
    if (!valid.ok()) return valid;
    if (dst_host_packed == nullptr) {
        return Status::invalid_argument("destination host buffer is null", __FILE__, __LINE__);
    }
    if (page_ids.size() > max_batch_pages_) {
        return Status::invalid_argument("async pack exceeds max_batch_pages", __FILE__, __LINE__);
    }
    const std::size_t page_bytes = packed_page_bytes(pool);
    const std::size_t needed = page_ids.size() * page_bytes;
    if (dst_bytes < needed) {
        return Status::invalid_argument("destination host buffer too small", __FILE__, __LINE__);
    }
    const uint32_t slot = (slot_cursor_++) % kStagingSlots;
    const Status stage_st = ensure_staging(slot, needed);
    if (!stage_st.ok()) return stage_st;
    const Status pack_st = launch_transfer_slot(
        slot, pool, page_ids, d_staging_[slot], true, stream, false);
    if (!pack_st.ok()) return drain_failed_transfer(stream, pack_st);
    const hipError_t d2h = hipMemcpyAsync(
        dst_host_packed, d_staging_[slot], needed, hipMemcpyDeviceToHost, stream);
    if (d2h != hipSuccess) {
        return drain_failed_transfer(stream, Status::hip_error(
            "ColdPageCodec D2H", hipGetErrorString(d2h), __FILE__, __LINE__));
    }
    const hipError_t record = hipEventRecord(ids_consumed_[slot], stream);
    if (record != hipSuccess) {
        const auto sync = hipStreamSynchronize(stream);
        ids_recorded_[slot] = false;
        if (sync != hipSuccess) {
            return Status::hip_error("ColdPageCodec D2H sync", hipGetErrorString(sync),
                                     __FILE__, __LINE__);
        }
        return Status::hip_error("ColdPageCodec D2H record", hipGetErrorString(record),
                                 __FILE__, __LINE__);
    }
    ids_recorded_[slot] = true;
    return Status::make_ok();
}

Status ColdPageCodec::unpack_pages_from_host_async(
    PagedKVPool& pool,
    std::span<const PageId> page_ids,
    const void* src_host_packed,
    std::size_t src_bytes,
    hipStream_t stream) {
    if (page_ids.empty()) return Status::make_ok();
    const Status valid = validate_cold_pages(pool, page_ids, sink_storage_);
    if (!valid.ok()) return valid;
    if (src_host_packed == nullptr) {
        return Status::invalid_argument("source host buffer is null", __FILE__, __LINE__);
    }
    if (page_ids.size() > max_batch_pages_) {
        return Status::invalid_argument("async unpack exceeds max_batch_pages", __FILE__, __LINE__);
    }
    const std::size_t page_bytes = packed_page_bytes(pool);
    const std::size_t needed = page_ids.size() * page_bytes;
    if (src_bytes < needed) {
        return Status::invalid_argument("source host buffer too small", __FILE__, __LINE__);
    }
    if (pool.sink_slots() != 0u) {
        for (PageId page : page_ids) {
            const Status clear = pool.clear_sink_device_if_dirty(page, stream);
            if (!clear.ok()) return clear;
        }
    }
    const uint32_t slot = (slot_cursor_++) % kStagingSlots;
    const Status stage_st = ensure_staging(slot, needed);
    if (!stage_st.ok()) return stage_st;
    if (ids_recorded_[slot]) {
        const hipError_t wait = hipEventSynchronize(ids_consumed_[slot]);
        ids_recorded_[slot] = false;
        if (wait != hipSuccess) {
            return Status::hip_error("ColdPageCodec H2D wait", hipGetErrorString(wait),
                                     __FILE__, __LINE__);
        }
    }
    const hipError_t h2d = hipMemcpyAsync(
        d_staging_[slot], src_host_packed, needed, hipMemcpyHostToDevice, stream);
    if (h2d != hipSuccess) {
        return Status::hip_error("ColdPageCodec H2D", hipGetErrorString(h2d),
                                 __FILE__, __LINE__);
    }
    const Status st = launch_transfer_slot(slot, pool, page_ids, d_staging_[slot], false, stream);
    if (!st.ok()) return drain_failed_transfer(stream, st);
    if (pool.is_tiered()) {
        for (PageId page : page_ids) {
            if (page >= pool.vram_num_pages()) pool.mark_host_page_written(page);
        }
        if (pool.has_pending_host_epoch_updates()) {
            Status est = pool.sync_host_page_epochs(stream);
            if (!est.ok()) return drain_failed_transfer(stream, est);
        }
    }
    return Status::make_ok();
}

Status ColdPageCodec::pack_pages_to_host(
    const PagedKVPool& pool,
    std::span<const PageId> page_ids,
    void* dst_host_packed,
    std::size_t dst_bytes,
    hipStream_t stream) {
    if (page_ids.empty()) return Status::make_ok();
    if (max_batch_pages_ == 0u)
        return Status::invalid_state("ColdPageCodec is not initialized", __FILE__, __LINE__);
    const Status valid = validate_cold_pages(pool, page_ids, sink_storage_);
    if (!valid.ok()) return valid;
    if (dst_host_packed == nullptr) {
        return Status::invalid_argument("destination host buffer is null", __FILE__, __LINE__);
    }
    const std::size_t page_bytes = packed_page_bytes(pool);
    const std::size_t needed = page_ids.size() * page_bytes;
    if (dst_bytes < needed) {
        return Status::invalid_argument("destination host buffer too small", __FILE__, __LINE__);
    }
    const std::size_t chunk_pages =
        std::min<std::size_t>(max_batch_pages_, page_ids.size());

    std::size_t offset = 0u;
    while (offset < page_ids.size()) {
        const std::size_t chunk =
            std::min<std::size_t>(chunk_pages, page_ids.size() - offset);
        uint8_t* dst_ptr = static_cast<uint8_t*>(dst_host_packed) + offset * page_bytes;
        const Status pack_st = pack_pages_to_host_async(
            pool, page_ids.subspan(offset, chunk), dst_ptr, chunk * page_bytes, stream);
        if (!pack_st.ok()) return drain_failed_transfer(stream, pack_st);
        offset += chunk;
    }
    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("ColdPageCodec D2H sync",
                                 hipGetErrorString(sync_err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status ColdPageCodec::unpack_pages_from_host(
    PagedKVPool& pool,
    std::span<const PageId> page_ids,
    const void* src_host_packed,
    std::size_t src_bytes,
    hipStream_t stream) {
    if (page_ids.empty()) return Status::make_ok();
    if (max_batch_pages_ == 0u)
        return Status::invalid_state("ColdPageCodec is not initialized", __FILE__, __LINE__);
    const Status valid = validate_cold_pages(pool, page_ids, sink_storage_);
    if (!valid.ok()) return valid;
    if (src_host_packed == nullptr) {
        return Status::invalid_argument("source host buffer is null", __FILE__, __LINE__);
    }
    const std::size_t page_bytes = packed_page_bytes(pool);
    const std::size_t needed = page_ids.size() * page_bytes;
    if (src_bytes < needed) {
        return Status::invalid_argument("source host buffer too small", __FILE__, __LINE__);
    }
    const std::size_t chunk_pages =
        std::min<std::size_t>(max_batch_pages_, page_ids.size());

    std::size_t offset = 0u;
    while (offset < page_ids.size()) {
        const std::size_t chunk =
            std::min<std::size_t>(chunk_pages, page_ids.size() - offset);
        const uint8_t* src_ptr =
            static_cast<const uint8_t*>(src_host_packed) + offset * page_bytes;
        const Status unpack_st = unpack_pages_from_host_async(
            pool, page_ids.subspan(offset, chunk), src_ptr, chunk * page_bytes, stream);
        if (!unpack_st.ok()) return drain_failed_transfer(stream, unpack_st);
        offset += chunk;
    }
    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("ColdPageCodec H2D sync",
                                 hipGetErrorString(sync_err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}
}
