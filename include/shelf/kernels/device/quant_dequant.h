#pragma once

#include <shelf/kernels/device/rmsnorm.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel::device {

inline constexpr float kFp8E4M3Max = 448.0f;

__host__ __device__ __forceinline__ float dequant_fp8_e4m3_scalar(std::uint8_t byte) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(byte >> 7u) << 31u;
    const std::uint32_t exp = (byte >> 3u) & 0xFu;
    const std::uint32_t mant = byte & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) {
            return __builtin_bit_cast(float, sign);
        }
        const float mag = static_cast<float>(mant) * (1.0f / 512.0f);
        return sign != 0u ? -mag : mag;
    }
    if (exp == 15u && mant == 7u) {
        return __builtin_bit_cast(float, sign | 0x7FC00000u);
    }
    const std::uint32_t f32_exp = (exp + 120u) << 23u;
    const std::uint32_t f32_mant = mant << 20u;
    return __builtin_bit_cast(float, sign | f32_exp | f32_mant);
}

__device__ __forceinline__ float4 dequant_fp8x4_f32(std::uint32_t packed) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using f32x2_t = float __attribute__((ext_vector_type(2)));
    const f32x2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(packed), false);
    const f32x2_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(packed), true);
    return make_float4(lo[0], lo[1], hi[0], hi[1]);
#else
    return make_float4(
        dequant_fp8_e4m3_scalar(static_cast<std::uint8_t>(packed & 0xFFu)),
        dequant_fp8_e4m3_scalar(static_cast<std::uint8_t>((packed >> 8u) & 0xFFu)),
        dequant_fp8_e4m3_scalar(static_cast<std::uint8_t>((packed >> 16u) & 0xFFu)),
        dequant_fp8_e4m3_scalar(static_cast<std::uint8_t>((packed >> 24u) & 0xFFu)));
#endif
}

__device__ __forceinline__ float4 dequant_fp8x4_scaled(std::uint32_t packed, float scale) {
    const float4 v = dequant_fp8x4_f32(packed);
    return make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
}

__device__ __forceinline__ std::uint32_t quant_f32x4_to_fp8_e4m3(
    float x0,
    float x1,
    float x2,
    float x3) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    auto sat = [](float x) -> float {
        const std::uint32_t bits = __float_as_uint(x);
        const bool is_nan = (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        return is_nan ? x : __builtin_amdgcn_fmed3f(x, kFp8E4M3Max, -kFp8E4M3Max);
    };
    std::uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(sat(x0), sat(x1), 0u, false);
    packed = __builtin_amdgcn_cvt_pk_fp8_f32(sat(x2), sat(x3), packed, true);
    return packed;
#else
    (void)x0;
    (void)x1;
    (void)x2;
    (void)x3;
    return 0u;
#endif
}

__host__ __device__ __forceinline__ std::uint32_t pack_bf16x2_from_f32(
    float lo,
    float hi) noexcept {
    const std::uint32_t b0 = f32_to_bf16_rne_bits(lo);
    const std::uint32_t b1 = f32_to_bf16_rne_bits(hi);
    return b0 | (b1 << 16u);
}

__host__ __device__ __forceinline__ float dequant_mxfp4_e8m0_scale(std::uint8_t byte) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(byte) << 23u;
    const std::uint32_t resolved = bits != 0u ? bits : 0x00400000u;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(resolved);
#else
    return __builtin_bit_cast(float, resolved);
#endif
}

__host__ __device__ __forceinline__ float dequant_mxfp4_e2m1_nibble(std::uint32_t code4) noexcept {
    constexpr float kE2M1Lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kE2M1Lut[code4 & 7u];
    return (code4 & 8u) != 0u ? -mag : mag;
}

__host__ __device__ __forceinline__ float4 dequant_mxfp4x4_scaled(
    std::uint16_t packed_nibbles,
    std::uint8_t e8m0_scale) noexcept {
    const float s = dequant_mxfp4_e8m0_scale(e8m0_scale);
    return float4{
        dequant_mxfp4_e2m1_nibble(packed_nibbles & 0xFu) * s,
        dequant_mxfp4_e2m1_nibble((packed_nibbles >> 4u) & 0xFu) * s,
        dequant_mxfp4_e2m1_nibble((packed_nibbles >> 8u) & 0xFu) * s,
        dequant_mxfp4_e2m1_nibble((packed_nibbles >> 12u) & 0xFu) * s,
    };
}

__device__ __forceinline__ std::uint32_t decode_exl3_state_b3(
    std::uint32_t state,
    std::uint32_t bias_c = 0x80C0u) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x40404040u, bias_c, false);
#else
    const std::uint32_t prod = (state & 0xFFFFFFu) * 0xDCD12Du;
    const std::uint32_t b0 = (prod & 0xFFu) * 0x40u;
    const std::uint32_t b1 = ((prod >> 8u) & 0xFFu) * 0x40u;
    const std::uint32_t b2 = ((prod >> 16u) & 0xFFu) * 0x40u;
    const std::uint32_t b3 = ((prod >> 24u) & 0xFFu) * 0x40u;
    return b0 + b1 + b2 + b3 + bias_c;
#endif
}

__device__ __forceinline__ std::int32_t decode_exl3_pack4_b3_signed(
    std::uint32_t s0,
    std::uint32_t s1,
    std::uint32_t s2,
    std::uint32_t s3,
    std::uint32_t bias_c = 0x80C0u) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    const std::uint32_t p01 = __builtin_amdgcn_perm(
        decode_exl3_state_b3(s1, bias_c), decode_exl3_state_b3(s0, bias_c), 0x0c0c0501u);
    const std::uint32_t p23 = __builtin_amdgcn_perm(
        decode_exl3_state_b3(s3, bias_c), decode_exl3_state_b3(s2, bias_c), 0x0c0c0501u);
    return static_cast<std::int32_t>(p01 | (p23 << 16u));
#else
    const std::uint32_t d0 = (decode_exl3_state_b3(s0, bias_c) >> 8u) & 0xFFu;
    const std::uint32_t d1 = (decode_exl3_state_b3(s1, bias_c) >> 8u) & 0xFFu;
    const std::uint32_t d2 = (decode_exl3_state_b3(s2, bias_c) >> 8u) & 0xFFu;
    const std::uint32_t d3 = (decode_exl3_state_b3(s3, bias_c) >> 8u) & 0xFFu;
    return static_cast<std::int32_t>(d0 | (d1 << 8u) | (d2 << 16u) | (d3 << 24u));
#endif
}

}
