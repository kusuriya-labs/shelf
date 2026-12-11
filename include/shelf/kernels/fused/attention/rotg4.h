#pragma once

#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

hipError_t launch_attention_paged_rotg4_split(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    float* partials,
    uint32_t splits,
    hipStream_t stream,
    const uint8_t* k_host_pool = nullptr,
    const uint8_t* v_host_pool = nullptr,
    uint32_t vram_num_pages = 0u,
    uint32_t host_num_pages = 0u);

hipError_t launch_attention_paged_rotg4_qsa_split(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    float* partials,
    uint32_t splits,
    hipStream_t stream,
    const uint8_t* k_host_pool = nullptr,
    const uint8_t* v_host_pool = nullptr,
    uint32_t vram_num_pages = 0u,
    uint32_t host_num_pages = 0u);

hipError_t launch_attention_paged_rotg4_reduce(
    const PagedAttentionCommonArgs& common,
    const float* partials,
    uint32_t splits,
    hipStream_t stream);

}  // namespace shelf::kernel
