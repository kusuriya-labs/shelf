#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/dflash2/batch.h>
#include <shelf/kernels/dflash2/kv_ring.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

hipError_t launch_dflash2_rope_bf16(
    const bf16_t* input,
    uint32_t input_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    uint32_t head_dim,
    uint32_t position_start,
    float theta,
    hipStream_t stream);

hipError_t launch_dflash2_rope_positions_bf16(
    const bf16_t* input,
    uint32_t input_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    const DFlash2RequestDescriptor* requests,
    uint32_t request_count,
    uint32_t max_block_rows,
    uint32_t features,
    uint32_t head_dim,
    float theta,
    hipStream_t stream);

hipError_t launch_dflash2_qk_norm_rope_bf16(
    const bf16_t* q_in,
    const bf16_t* q_weight,
    bf16_t* q_out,
    uint32_t q_heads,
    const bf16_t* k_in,
    const bf16_t* k_weight,
    bf16_t* k_out,
    uint32_t kv_heads,
    uint32_t rows,
    uint32_t head_dim,
    uint32_t position_start,
    float eps,
    float theta,
    const double* inv_freq,
    hipStream_t stream);

hipError_t launch_dflash2_qk_norm_rope_positions_bf16(
    const bf16_t* q_in,
    const bf16_t* q_weight,
    bf16_t* q_out,
    uint32_t q_heads,
    const bf16_t* k_in,
    const bf16_t* k_weight,
    bf16_t* k_out,
    uint32_t kv_heads,
    const DFlash2RequestDescriptor* requests,
    uint32_t request_count,
    uint32_t max_block_rows,
    uint32_t head_dim,
    float eps,
    float theta,
    const double* inv_freq,
    hipStream_t stream);

hipError_t launch_dflash2_k_norm_rope_ring_append_bf16(
    const bf16_t* k_in,
    const bf16_t* v_in,
    const bf16_t* k_weight,
    bf16_t* k_ring,
    bf16_t* v_ring,
    uint32_t rows,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t capacity,
    uint32_t position_start,
    float eps,
    float theta,
    const double* inv_freq,
    hipStream_t stream);

hipError_t launch_dflash2_k_norm_rope_ring_append_batch_bf16(
    const bf16_t* k_in,
    const bf16_t* v_in,
    const bf16_t* k_weight,
    const DFlash2KvRingAppendEntry* entries,
    uint32_t entry_count,
    uint32_t max_rows_per_entry,
    uint32_t kv_heads,
    uint32_t head_dim,
    uint32_t capacity,
    std::size_t layer_offset,
    float eps,
    float theta,
    const double* inv_freq,
    hipStream_t stream);

}
