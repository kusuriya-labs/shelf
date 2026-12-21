#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel::device {

using WmmaBf16Frag = short __attribute__((ext_vector_type(8)));
using WmmaFp16Frag = _Float16 __attribute__((ext_vector_type(8)));
using WmmaFp8Frag = std::int32_t __attribute__((ext_vector_type(2)));
using WmmaInt8Frag = std::int32_t __attribute__((ext_vector_type(2)));
using WmmaF32Accum = float __attribute__((ext_vector_type(8)));
using WmmaI32Accum = std::int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ WmmaF32Accum wmma_zero_f32() noexcept {
    return WmmaF32Accum{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
}

__device__ __forceinline__ WmmaI32Accum wmma_zero_i32() noexcept {
    return WmmaI32Accum{0, 0, 0, 0, 0, 0, 0, 0};
}

__device__ __forceinline__ WmmaFp8Frag pack_wmma_fp8_frag(
    std::uint32_t lo,
    std::uint32_t hi) noexcept {
    return WmmaFp8Frag{static_cast<std::int32_t>(lo), static_cast<std::int32_t>(hi)};
}

__device__ __forceinline__ WmmaBf16Frag pack_wmma_bf16_frag(
    std::uint32_t w0,
    std::uint32_t w1,
    std::uint32_t w2,
    std::uint32_t w3) noexcept {
    return __builtin_bit_cast(WmmaBf16Frag, make_uint4(w0, w1, w2, w3));
}

__device__ __forceinline__ WmmaF32Accum wmma_f32_16x16x16_bf16(
    WmmaBf16Frag a,
    WmmaBf16Frag b,
    WmmaF32Accum c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ WmmaF32Accum wmma_f32_16x16x16_fp16(
    WmmaFp16Frag a,
    WmmaFp16Frag b,
    WmmaF32Accum c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ WmmaF32Accum wmma_f32_16x16x16_fp8(
    WmmaFp8Frag a,
    WmmaFp8Frag b,
    WmmaF32Accum c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ WmmaI32Accum wmma_i32_16x16x16_i8(
    WmmaInt8Frag a,
    WmmaInt8Frag b,
    WmmaI32Accum c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

}
