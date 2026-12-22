#pragma once

#if defined(__HIPCC__)
#include <shelf/kernels/device/quant_dequant.h>
#endif

#include <cstdint>

namespace shelf::muse_glimmer::detail {

inline constexpr float kSparseFp8E4M3Max = 448.0f;

#if defined(__HIPCC__)
#define SHELF_SPARSE_HD __host__ __device__ __forceinline__
#else
#define SHELF_SPARSE_HD inline
#endif

SHELF_SPARSE_HD float fp8_e4m3_to_f32_scalar(std::uint8_t byte) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(byte >> 7u) << 31u;
    const std::uint32_t exp = (byte >> 3u) & 0xFu;
    const std::uint32_t mant = byte & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return __builtin_bit_cast(float, sign);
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

SHELF_SPARSE_HD std::uint8_t fp8_e4m3_step_down(std::uint8_t b) noexcept {
    if (b == 0x00u || b == 0x80u) return 0x81u;
    if ((b & 0x80u) == 0u) return static_cast<std::uint8_t>(b - 1u);
    return b < 0xFEu ? static_cast<std::uint8_t>(b + 1u) : 0xFEu;
}

SHELF_SPARSE_HD std::uint8_t fp8_e4m3_step_up(std::uint8_t b) noexcept {
    if (b == 0x00u || b == 0x80u) return 0x01u;
    if ((b & 0x80u) == 0u) return b < 0x7Eu ? static_cast<std::uint8_t>(b + 1u) : 0x7Eu;
    return static_cast<std::uint8_t>(b - 1u);
}

SHELF_SPARSE_HD std::uint8_t f32_to_fp8_e4m3_nearest_scalar(float x) noexcept {
    const float clamped =
        x > kSparseFp8E4M3Max
            ? kSparseFp8E4M3Max
            : (x < -kSparseFp8E4M3Max ? -kSparseFp8E4M3Max : x);
    const std::uint8_t sign = (clamped < 0.0f) ? 0x80u : 0x00u;
    const float ax = clamped < 0.0f ? -clamped : clamped;
    if (ax == 0.0f) return sign;
    if (ax < (1.0f / 1024.0f)) return sign;
    if (ax < (1.0f / 64.0f)) {
        const std::uint32_t m = static_cast<std::uint32_t>(ax * 512.0f + 0.5f);
        if (m == 0u) return sign;
        if (m >= 8u) return static_cast<std::uint8_t>(sign | 0x08u);
        return static_cast<std::uint8_t>(sign | m);
    }
    const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, ax);
    const int fexp = static_cast<int>((bits >> 23u) & 0xFFu) - 127;
    const std::uint32_t fmant = bits & 0x7FFFFFu;
    int e = fexp + 7;
    if (e < 1) return static_cast<std::uint8_t>(sign | 0x08u);
    std::uint32_t m = (fmant + 0x80000u) >> 20u;
    if (m >= 8u) {
        m = 0u;
        ++e;
    }
    if (e >= 15) {
        if (e > 15 || m >= 7u) return static_cast<std::uint8_t>(sign | 0x7Eu);
    }
    return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(e) << 3u) | (m & 0x7u));
}

SHELF_SPARSE_HD std::uint8_t f32_to_fp8_e4m3_floor_scalar(float x) noexcept {
    std::uint8_t b = f32_to_fp8_e4m3_nearest_scalar(x);
    if (fp8_e4m3_to_f32_scalar(b) > x) {
        b = fp8_e4m3_step_down(b);
    }
    return b;
}

SHELF_SPARSE_HD std::uint8_t f32_to_fp8_e4m3_ceil_scalar(float x) noexcept {
    std::uint8_t b = f32_to_fp8_e4m3_nearest_scalar(x);
    if (fp8_e4m3_to_f32_scalar(b) < x) {
        b = fp8_e4m3_step_up(b);
    }
    return b;
}

#if defined(__HIPCC__)
__device__ __forceinline__ std::uint32_t quant_f32x4_to_fp8_e4m3_floor(
    float x0, float x1, float x2, float x3) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    const std::uint32_t p = shelf::kernel::device::quant_f32x4_to_fp8_e4m3(x0, x1, x2, x3);
    const float4 dq = shelf::kernel::device::dequant_fp8x4_f32(p);
    std::uint8_t b0 = static_cast<std::uint8_t>(p & 0xFFu);
    std::uint8_t b1 = static_cast<std::uint8_t>((p >> 8u) & 0xFFu);
    std::uint8_t b2 = static_cast<std::uint8_t>((p >> 16u) & 0xFFu);
    std::uint8_t b3 = static_cast<std::uint8_t>((p >> 24u) & 0xFFu);
    if (dq.x > x0) b0 = fp8_e4m3_step_down(b0);
    if (dq.y > x1) b1 = fp8_e4m3_step_down(b1);
    if (dq.z > x2) b2 = fp8_e4m3_step_down(b2);
    if (dq.w > x3) b3 = fp8_e4m3_step_down(b3);
    return static_cast<std::uint32_t>(b0) |
           (static_cast<std::uint32_t>(b1) << 8u) |
           (static_cast<std::uint32_t>(b2) << 16u) |
           (static_cast<std::uint32_t>(b3) << 24u);
#else
    return static_cast<std::uint32_t>(f32_to_fp8_e4m3_floor_scalar(x0)) |
           (static_cast<std::uint32_t>(f32_to_fp8_e4m3_floor_scalar(x1)) << 8u) |
           (static_cast<std::uint32_t>(f32_to_fp8_e4m3_floor_scalar(x2)) << 16u) |
           (static_cast<std::uint32_t>(f32_to_fp8_e4m3_floor_scalar(x3)) << 24u);
#endif
}

__device__ __forceinline__ std::uint32_t quant_f32x4_to_fp8_e4m3_ceil(
    float x0, float x1, float x2, float x3) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    const std::uint32_t p = shelf::kernel::device::quant_f32x4_to_fp8_e4m3(x0, x1, x2, x3);
    const float4 dq = shelf::kernel::device::dequant_fp8x4_f32(p);
    std::uint8_t b0 = static_cast<std::uint8_t>(p & 0xFFu);
    std::uint8_t b1 = static_cast<std::uint8_t>((p >> 8u) & 0xFFu);
    std::uint8_t b2 = static_cast<std::uint8_t>((p >> 16u) & 0xFFu);
    std::uint8_t b3 = static_cast<std::uint8_t>((p >> 24u) & 0xFFu);
    if (dq.x < x0) b0 = fp8_e4m3_step_up(b0);
    if (dq.y < x1) b1 = fp8_e4m3_step_up(b1);
    if (dq.z < x2) b2 = fp8_e4m3_step_up(b2);
    if (dq.w < x3) b3 = fp8_e4m3_step_up(b3);
    return static_cast<std::uint32_t>(b0) |
           (static_cast<std::uint32_t>(b1) << 8u) |
           (static_cast<std::uint32_t>(b2) << 16u) |
           (static_cast<std::uint32_t>(b3) << 24u);
#else
    return static_cast<std::uint32_t>(f32_to_fp8_e4m3_ceil_scalar(x0)) |
           (static_cast<std::uint32_t>(f32_to_fp8_e4m3_ceil_scalar(x1)) << 8u) |
           (static_cast<std::uint32_t>(f32_to_fp8_e4m3_ceil_scalar(x2)) << 16u) |
           (static_cast<std::uint32_t>(f32_to_fp8_e4m3_ceil_scalar(x3)) << 24u);
#endif
}
#endif

#undef SHELF_SPARSE_HD

}
