#pragma once

#include <shelf/core/memory/types.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

enum class Mxfp8GemmOutputDType : uint8_t {
    BF16,
    F32,
};

constexpr std::size_t mxfp8_act_codes_bytes(uint32_t rows, uint32_t k_padded) noexcept {
    const std::size_t row_tiles = (static_cast<std::size_t>(rows) + 15u) / 16u;
    const std::size_t k_blocks = static_cast<std::size_t>(k_padded) / 32u;
    return row_tiles * k_blocks * 512u;
}

constexpr std::size_t mxfp8_act_scales_bytes(uint32_t rows, uint32_t k_padded) noexcept {
    const std::size_t k_blocks = static_cast<std::size_t>(k_padded) / 32u;
    return static_cast<std::size_t>(rows) * k_blocks;
}

hipError_t launch_mxfp8_quantize_activations_bf16(
    const bf16_t* input,
    uint8_t* act_codes,
    uint8_t* act_scales,
    uint32_t rows,
    uint32_t k,
    uint32_t k_padded,
    uint32_t input_row_stride,
    hipStream_t stream);

hipError_t launch_gemv_mxfp8_bf16(
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const bf16_t* input,
    void* output,
    Mxfp8GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream);

hipError_t launch_gemm_mxfp8_w8a8_wmma(
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const uint8_t* act_codes,
    const uint8_t* act_scales,
    void* output,
    Mxfp8GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream);

hipError_t launch_linear_mxfp8_bf16(
    const uint8_t* weight_codes,
    const uint8_t* weight_scales,
    const uint8_t* weight_ref,
    const bf16_t* input,
    uint8_t* scratch_act_codes,
    uint8_t* scratch_act_scales,
    void* output,
    Mxfp8GemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    hipStream_t stream);

}  // namespace shelf::kernel
