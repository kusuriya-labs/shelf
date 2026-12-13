#pragma once
#include <shelf/core/memory/types.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {

enum class Int8W32GemmOutputDType : uint8_t {
    BF16,
    F32,
};

hipError_t launch_linear_int8_w32(
    const bf16_t* hidden, uint32_t hidden_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    void* output, uint32_t output_row_stride, Int8W32GemmOutputDType output_dtype,
    uint32_t rows, uint32_t out_features, uint32_t k, hipStream_t stream, bool prefill_w8a8 = false);

inline constexpr uint32_t int8_w32_splitk_splits(
    uint32_t rows, uint32_t cols, uint32_t k) noexcept {
    if (rows == 0u || rows > 64u || cols == 0u || cols > 1024u || k < 2048u || k % 64u != 0u)
        return 1u;
    const uint32_t base_blocks = ((rows + 15u) / 16u) * ((cols + 31u) / 32u);
    if (base_blocks > 64u) return 1u;
    uint32_t splits = base_blocks <= 16u ? 8u : 4u;
    const uint32_t k_tiles = k / 64u;
    while (splits > 1u && k_tiles < splits * 2u) splits >>= 1u;
    return splits;
}

inline constexpr std::size_t int8_w32_splitk_workspace_bytes(
    uint32_t rows, uint32_t cols, uint32_t k) noexcept {
    const uint32_t splits = int8_w32_splitk_splits(rows, cols, k);
    if (splits <= 1u) return 0u;
    return static_cast<std::size_t>(splits) * rows * cols * sizeof(float);
}

hipError_t launch_linear_int8_w32_w8a8_prequant(
    const uint8_t* act_codes, uint32_t act_codes_row_stride,
    const float* act_scales, uint32_t act_scales_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    void* output, uint32_t output_row_stride, Int8W32GemmOutputDType output_dtype,
    uint32_t rows, uint32_t out_features, uint32_t k, hipStream_t stream,
    int32_t* split_k_scratch = nullptr, std::size_t split_k_scratch_bytes = 0u);

hipError_t launch_linear_int8_w32_w8a8_prequant_silu_quant(
    const uint8_t* act_codes, uint32_t act_codes_row_stride,
    const float* act_scales, uint32_t act_scales_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    uint8_t* dst_codes, uint32_t dst_codes_row_stride,
    float* dst_scales, uint32_t dst_scales_row_stride,
    float silu_scale_in, uint32_t rows, uint32_t out_features, uint32_t k, hipStream_t stream);

hipError_t launch_quantize_bf16_to_int8_g32(
    const bf16_t* src, uint32_t src_row_stride,
    uint8_t* dst_codes, uint32_t dst_codes_row_stride,
    float* dst_scales, uint32_t dst_scales_row_stride,
    uint32_t rows, uint32_t k, hipStream_t stream);

hipError_t launch_silu_scale_quant_int8_g32(
    const bf16_t* src, uint32_t src_row_stride,
    uint8_t* dst_codes, uint32_t dst_codes_row_stride,
    float* dst_scales, uint32_t dst_scales_row_stride,
    float scale_in, uint32_t rows, uint32_t k, hipStream_t stream);

// Decode-shaped INT8 lm_head. Weights are row-major [vocab][k] signed codes with one
// FP16 scale per 32-element block ([vocab][k/32]); the hidden rows are BF16 and the
// logits are F32. The weight is streamed once per call, so `rows` up to 16 adds no
// weight traffic: each vocab row accumulates every hidden row from one read.
hipError_t launch_lm_head_int8_w32(
    const bf16_t* hidden, uint32_t hidden_row_stride,
    const uint8_t* weight_codes, const fp16_t* weight_scales,
    float* logits, uint32_t logits_row_stride,
    uint32_t rows, uint32_t vocab, uint32_t k, hipStream_t stream);

// Quantizes a BF16 [rows][k] matrix into signed INT8 codes plus one FP16 scale per
// 32-element block. The scale is the block maximum over 127, so every code lands in
// [-127, 127]. Writes `rows * k` code bytes and `rows * k / 32` scales.
hipError_t launch_quantize_bf16_to_int8_w32(
    const bf16_t* src, uint32_t src_row_stride,
    uint8_t* codes, fp16_t* scales,
    uint32_t rows, uint32_t k, hipStream_t stream);

}  // namespace shelf::kernel
