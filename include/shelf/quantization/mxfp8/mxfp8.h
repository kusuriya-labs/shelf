#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::quantization::mxfp8 {

inline constexpr uint32_t kMxfp8GroupElements = 32u;
inline constexpr float kMxfp8E4m3Max = 448.0f;
inline constexpr int32_t kMxfp8E8m0Bias = 127;
inline constexpr uint8_t kMxfp8E8m0NanByte = 255u;
inline constexpr uint32_t kMxfp8NativeOutputTile = 16u;
inline constexpr uint32_t kMxfp8NativeBlockBytes = 512u;

float e8m0_decode_f32(uint8_t byte) noexcept;
uint8_t e8m0_scale_byte_from_amax(float amax) noexcept;
uint8_t e8m0_from_f32_scale(float scale) noexcept;

constexpr uint32_t mxfp8_native_offset(uint32_t row, uint32_t k) noexcept {
    const uint32_t lane = row + ((k & 15u) >> 3u) * 16u;
    const uint32_t sub = (k >> 4u) * 8u + (k & 7u);
    return lane * 16u + sub;
}

constexpr uint64_t mxfp8_native_codes_batch_stride_bytes(
    uint32_t output_rows,
    uint32_t padded_k) noexcept {
    return (static_cast<uint64_t>(output_rows) / kMxfp8NativeOutputTile) *
           (static_cast<uint64_t>(padded_k) / kMxfp8GroupElements) * kMxfp8NativeBlockBytes;
}

constexpr uint64_t mxfp8_native_scale_batch_stride_bytes(
    uint32_t output_rows,
    uint32_t padded_k) noexcept {
    return static_cast<uint64_t>(output_rows) *
           (static_cast<uint64_t>(padded_k) / kMxfp8GroupElements);
}

void quantize_f32_to_mxfp8_g32(
    const float* src,
    uint64_t src_stride,
    uint64_t n,
    uint64_t k,
    uint64_t k_padded,
    const float* precomputed_qscales,
    uint64_t qscale_stride,
    uint8_t* codes,
    uint8_t* scales) noexcept;

void bf16_to_mxfp8_g32(
    const uint16_t* src_bf16_bits,
    uint64_t src_stride,
    uint64_t n,
    uint64_t k,
    uint64_t k_padded,
    const float* precomputed_qscales,
    uint64_t qscale_stride,
    uint8_t* codes,
    uint8_t* scales) noexcept;

void dequantize_mxfp8_g32(
    const uint8_t* codes,
    const uint8_t* scales,
    uint64_t n,
    uint64_t k_padded,
    float* dst) noexcept;

struct Mxfp8CanonicalView {
    uint64_t batch = 1u;
    uint64_t n = 0u;
    uint64_t padded_k = 0u;
    const uint8_t* codes = nullptr;
    uint64_t codes_bytes = 0u;
    const uint8_t* scales = nullptr;
    uint64_t scales_bytes = 0u;

    bool validate() const noexcept;
};

struct Mxfp8NativeView {
    bool row_ref_exact = false;
    uint64_t batch = 1u;
    uint64_t rows = 0u;
    uint64_t n = 0u;
    uint64_t padded_k = 0u;
    uint64_t blocks = 0u;
    uint64_t codes_row_stride_bytes = 0u;
    uint64_t scale_row_stride_bytes = 0u;
    const uint8_t* codes = nullptr;
    uint64_t codes_bytes = 0u;
    const uint8_t* scales = nullptr;
    uint64_t scales_bytes = 0u;
    const uint8_t* row_ref = nullptr;
    uint64_t row_ref_bytes = 0u;

    bool validate() const noexcept;
};

struct Mxfp8NativeHost {
    uint64_t batch = 1u;
    uint64_t rows = 0u;
    uint64_t n = 0u;
    uint64_t padded_k = 0u;
    uint64_t blocks = 0u;
    uint64_t codes_row_stride_bytes = 0u;
    uint64_t scale_row_stride_bytes = 0u;
    std::vector<uint8_t> codes;
    std::vector<uint8_t> scales;
    std::vector<uint8_t> row_ref;
    bool row_ref_exact = false;

    Mxfp8NativeView view() const noexcept;
};

bool preshuffle_mxfp8_native(const Mxfp8CanonicalView& v, Mxfp8NativeHost& out);

void dequantize_mxfp8_native(const Mxfp8NativeView& v, float* dst) noexcept;

void reference_matmul_mxfp8_f32(
    const float* x,
    uint64_t rows,
    uint64_t k,
    const Mxfp8NativeView& w,
    float* y) noexcept;

}  // namespace shelf::quantization::mxfp8
