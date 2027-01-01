#pragma once

#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/kv_append.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {

struct SrKvAppendDeviceView {
    uint8_t* k_pool = nullptr;
    uint8_t* v_pool = nullptr;
    uint16_t* k_sink_pool = nullptr;
    uint16_t* v_sink_pool = nullptr;
    const uint32_t* page_sink_ids = nullptr;
    float* stats_pool = nullptr;
    uint32_t* stats_state = nullptr;
    uint32_t sink_slots = 0u;
    uint32_t sink_slot_tokens = 0u;
    uint32_t rotary_dim = 0u;
    SrKVCacheFormat format{};
};

hipError_t launch_kv_append_sr_kv(
    const KvAppendCommonArgs& common,
    const SrKvAppendDeviceView& view,
    hipStream_t stream);

}
