#pragma once

#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/kv_append.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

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
    hipStream_t stream);

}  // namespace shelf::kernel
