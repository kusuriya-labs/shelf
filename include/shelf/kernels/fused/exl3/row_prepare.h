#pragma once

#include <shelf/core/memory/types.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

inline constexpr int32_t kExl3RowSlotPending = -2;

hipError_t launch_exl3_mul24_rowscale_fused(
    int8_t* codes, const float* scales, float* rowscale, int32_t* slots, uint32_t* count,
    int8_t* codes_f, float* scales_f, uint32_t rows, uint32_t cap, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, float share,
    hipStream_t stream);

hipError_t launch_exl3_mul24_rotate_quantize_rowscale(
    const ::shelf::bf16_t* input, uint32_t input_row_stride, const uint16_t* suh,
    int8_t* codes, float* scales, float* rowscale, int32_t* slots, uint32_t* count,
    int8_t* codes_f, float* scales_f, uint32_t rows, uint32_t cap, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, float share,
    hipStream_t stream);

hipError_t launch_exl3_mul24_attn_sigmoid_mul_rotate_quantize_rowscale(
    const float* attn_out, uint32_t attn_row_stride,
    const ::shelf::bf16_t* gate, uint32_t gate_row_stride, const uint16_t* suh,
    int8_t* codes, float* scales, float* rowscale, int32_t* slots, uint32_t* count,
    int8_t* codes_f, float* scales_f, uint32_t rows, uint32_t cap, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, float share,
    hipStream_t stream);

hipError_t launch_exl3_mul24_gdn_norm_gate_rotate_quantize_rowscale(
    const float* input, uint32_t input_row_stride,
    const ::shelf::bf16_t* weight, const ::shelf::bf16_t* gate, uint32_t gate_row_stride,
    const uint16_t* suh, int8_t* codes, float* scales, float* rowscale, int32_t* slots,
    uint32_t* count, int8_t* codes_f, float* scales_f, float eps, bool sigmoid_gate,
    uint32_t rows, uint32_t cap, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, float share, hipStream_t stream);

}  // namespace shelf::kernel
