#pragma once

#include <shelf/core/memory/types.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

hipError_t launch_exl3_mul24_rotate_quantize(
    const ::shelf::bf16_t* input, uint32_t input_row_stride, const uint16_t* suh, int8_t* codes,
    float* scales, uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, hipStream_t stream, uint32_t* reset_count = nullptr,
    int32_t* reset_slots = nullptr);

struct Exl3MultiRotatePlane {
    const uint16_t* suh;
    int8_t* codes;
    float* scales;
};

hipError_t launch_exl3_mul24_rotate_quantize_fast(
    const ::shelf::bf16_t* input, uint32_t input_row_stride, const uint16_t* suh, int8_t* codes,
    float* scales, uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl = nullptr, uint32_t reset_ctl_words = 0u);

hipError_t launch_exl3_swiglu_rotate_quantize_f4(
    const ::shelf::bf16_t* gate, uint32_t gate_stride,
    const ::shelf::bf16_t* up, uint32_t up_stride,
    const uint16_t* suh, int8_t* codes, float* scales,
    uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, bool bf16_intermediate, hipStream_t stream,
    uint32_t* reset_ctl = nullptr, uint32_t reset_ctl_words = 0u);

hipError_t launch_exl3_norm_rotate_quantize_multi(
    const ::shelf::bf16_t* a, uint32_t a_stride,
    const ::shelf::bf16_t* b, uint32_t b_stride,
    ::shelf::bf16_t* residual, uint32_t residual_stride,
    const ::shelf::bf16_t* weight, float eps,
    const Exl3MultiRotatePlane* planes, uint32_t plane_count,
    uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl = nullptr, uint32_t reset_ctl_words = 0u,
    ::shelf::bf16_t* norm_out = nullptr, uint32_t norm_out_stride = 0u,
    bool zero_offset = false);

hipError_t launch_exl3_post_norm_res_pre_norm_rotate_multi(
    const ::shelf::bf16_t* a, uint32_t a_stride,
    const ::shelf::bf16_t* b_raw, uint32_t b_stride,
    ::shelf::bf16_t* residual, uint32_t residual_stride,
    const ::shelf::bf16_t* post_weight, float post_eps,
    const ::shelf::bf16_t* pre_weight, float pre_eps,
    const Exl3MultiRotatePlane* planes, uint32_t plane_count,
    uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl = nullptr, uint32_t reset_ctl_words = 0u);

hipError_t launch_exl3_gdn_norm_gate_rotate_quantize_f4(
    const float* input, uint32_t input_stride,
    const ::shelf::bf16_t* weight, const ::shelf::bf16_t* gate, uint32_t gate_stride,
    const uint16_t* suh, int8_t* codes, float* scales, float eps,
    uint32_t rows, uint32_t k, uint32_t group_size,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl = nullptr, uint32_t reset_ctl_words = 0u,
    bool sigmoid_gate = false);

hipError_t launch_exl3_attn_sigmoid_mul_rotate_quantize_f4(
    const float* attn_out, uint32_t attn_stride,
    const ::shelf::bf16_t* gate, uint32_t gate_stride,
    const uint16_t* suh, int8_t* codes, float* scales,
    uint32_t rows, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl = nullptr, uint32_t reset_ctl_words = 0u);

}  // namespace shelf::kernel
