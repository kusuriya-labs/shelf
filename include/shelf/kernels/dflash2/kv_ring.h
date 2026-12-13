#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/dflash2/batch.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

struct DFlash2KvRingAppendEntry {
    bf16_t* k_ring = nullptr;
    bf16_t* v_ring = nullptr;
    uint32_t row_begin = 0u;
    uint32_t rows = 0u;
    uint32_t position_start = 0u;
};

hipError_t launch_dflash2_kv_ring_append_bf16(
    const bf16_t* k_src,
    const bf16_t* v_src,
    bf16_t* k_ring,
    bf16_t* v_ring,
    uint32_t rows,
    uint32_t kv_features,
    uint32_t capacity,
    uint32_t position_start,
    hipStream_t stream);

hipError_t launch_dflash2_kv_ring_append_batch_bf16(
    const bf16_t* k_src,
    const bf16_t* v_src,
    const DFlash2KvRingAppendEntry* entries,
    uint32_t entry_count,
    uint32_t max_rows_per_entry,
    uint32_t kv_features,
    uint32_t capacity,
    std::size_t layer_offset,
    hipStream_t stream);

}  // namespace shelf::kernel
