#pragma once
#include <shelf/kernels/types/rotg4_far_lru_view.h>

#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/kv_append.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

struct RotG4HostPoolView {
    uint8_t* k_host_pool = nullptr;
    uint8_t* v_host_pool = nullptr;
    uint32_t vram_num_pages = 0u;
    uint32_t host_num_pages = 0u;
    ::shelf::state::RotG4FarLruDeviceView far_lru{};
};

struct alignas(8) RotG4EvictPagePair {
    uint32_t src_vram_page = 0u;
    uint32_t dst_host_local_page = 0u;
};

struct alignas(8) RotG4HostEpochUpdate {
    uint32_t host_local_page = 0u;
    uint32_t epoch = 0u;
};

inline constexpr uint32_t kRotG4PageBatch = 128u;

template <typename T>
struct RotG4PageBatch {
    T entries[kRotG4PageBatch];
};

hipError_t launch_kv_append_rotg4(
    const KvAppendCommonArgs& common,
    uint8_t* k_pool,
    uint8_t* v_pool,
    uint16_t* k_sink_pool,
    uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    hipStream_t stream,
    RotG4HostPoolView host_view = {});

hipError_t launch_rotg4_evict_pages_to_host(
    const uint8_t* k_vram_pool,
    const uint8_t* v_vram_pool,
    uint8_t* k_host_pool,
    uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages,
    uint32_t num_attention_layers,
    uint32_t page_tokens,
    uint32_t kv_heads,
    RotG4KVCacheFormat format,
    const RotG4PageBatch<RotG4EvictPagePair>& pairs,
    uint32_t pair_count,
    hipStream_t stream,
    uint32_t head_dim = 256u);

hipError_t launch_rotg4_update_host_epochs(
    uint32_t* d_host_page_epoch,
    uint32_t host_num_pages,
    const RotG4PageBatch<RotG4HostEpochUpdate>& updates,
    uint32_t update_count,
    hipStream_t stream);

}  // namespace shelf::kernel
