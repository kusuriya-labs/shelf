#pragma once
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/core/status.h>
#include <shelf/runtime/execution/weight_table.h>
#include <shelf/kernels/optimized/kv_append.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace shelf::execution {

struct HostExecutionContext;

struct KvAppendResolvedArgs {
    ::shelf::state::RotG4FarLruDeviceView far_lru{};
    ::shelf::kernel::KVCacheDType kv_dtype = ::shelf::kernel::KVCacheDType::BF16;
    ::shelf::kernel::KvAppendCommonArgs common;
    bf16_t* k_bf16_pool = nullptr;
    bf16_t* v_bf16_pool = nullptr;
    ::shelf::kernel::fp8e4m3_storage_t* k_fp8_pool = nullptr;
    ::shelf::kernel::fp8e4m3_storage_t* v_fp8_pool = nullptr;
    float* k_scale_pool = nullptr;
    float* v_scale_pool = nullptr;
    uint8_t* k_rotg4_pool = nullptr;
    uint8_t* v_rotg4_pool = nullptr;
    uint8_t* k_rotg4_host_pool = nullptr;
    uint8_t* v_rotg4_host_pool = nullptr;
    uint32_t rotg4_vram_num_pages = 0u;
    uint32_t rotg4_host_num_pages = 0u;
    uint16_t* k_rotg4_sink_pool = nullptr;
    uint16_t* v_rotg4_sink_pool = nullptr;
    const uint32_t* rotg4_page_sink_ids = nullptr;
    uint32_t rotg4_sink_slots = 0u;
    uint32_t rotg4_sink_slot_tokens = 0u;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_format{};
    uint8_t* k_sr_kv_pool = nullptr;
    uint8_t* v_sr_kv_pool = nullptr;
    uint16_t* k_sr_kv_sink_pool = nullptr;
    uint16_t* v_sr_kv_sink_pool = nullptr;
    const uint32_t* sr_kv_page_sink_ids = nullptr;
    float* sr_kv_stats_pool = nullptr;
    uint32_t* sr_kv_stats_state = nullptr;
    uint32_t sr_kv_sink_slots = 0u;
    uint32_t sr_kv_sink_slot_tokens = 0u;
    uint32_t sr_kv_rotary_dim = 0u;
    ::shelf::kernel::SrKVCacheFormat sr_kv_format{};
};

Result<KvAppendResolvedArgs>
resolve_kv_append_args_direct(
    uint32_t layer,
    const bf16_t* k_input,
    uint32_t k_row_stride,
    const bf16_t* v_input,
    uint32_t v_row_stride,
    uint32_t features,
    uint32_t head_dim,
    const HostExecutionContext& ctx);

Status direct_kv_append(
    uint32_t layer,
    const bf16_t* k_input,
    uint32_t k_row_stride,
    const bf16_t* v_input,
    uint32_t v_row_stride,
    uint32_t features,
    uint32_t head_dim,
    HostExecutionContext& ctx,
    hipStream_t stream);

}  // namespace shelf::execution
