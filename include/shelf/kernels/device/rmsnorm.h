#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel::device {

__host__ __device__ __forceinline__ float bf16_bits_to_f32(std::uint16_t bits) noexcept {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16u;
#if defined(__HIP_DEVICE_COMPILE__)
    return __uint_as_float(u);
#else
    return __builtin_bit_cast(float, u);
#endif
}

__host__ __device__ __forceinline__ std::uint16_t f32_to_bf16_rne_bits(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    const std::uint32_t bits = __float_as_uint(x);
#else
    const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, x);
#endif
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<std::uint16_t>((bits >> 16u) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7FFFu + lsb;
    return static_cast<std::uint16_t>(rounded >> 16u);
}

__host__ __device__ __forceinline__ float bf16_to_f32_dev(bf16_t v) noexcept {
    return bf16_bits_to_f32(v.data);
}

__host__ __device__ __forceinline__ bf16_t f32_to_bf16_rne_dev(float x) noexcept {
    return bf16_t{f32_to_bf16_rne_bits(x)};
}

__device__ __forceinline__ float rmsnorm_inv_rms_wave32(
    const bf16_t* __restrict__ x,
    std::uint32_t dim,
    float eps,
    std::uint32_t lane) {
    float sum_sq = 0.0f;
    for (std::uint32_t i = lane; i < dim; i += kWaveSize) {
        const float v = bf16_to_f32_dev(x[i]);
        sum_sq = __fmaf_rn(v, v, sum_sq);
    }
    const float total = wave32_sum(sum_sq);
    return rsqrtf(total / static_cast<float>(dim) + eps);
}

__device__ __forceinline__ void rmsnorm_wave32(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ out,
    std::uint32_t dim,
    float eps,
    std::uint32_t lane,
    float weight_offset = 0.0f) {
    const float inv_rms = rmsnorm_inv_rms_wave32(x, dim, eps, lane);
    for (std::uint32_t i = lane; i < dim; i += kWaveSize) {
        const float v = bf16_to_f32_dev(x[i]);
        const float w = weight != nullptr ? (weight_offset + bf16_to_f32_dev(weight[i])) : 1.0f;
        out[i] = f32_to_bf16_rne_dev(v * inv_rms * w);
    }
}

__device__ __forceinline__ void rmsnorm_residual_add(
    const bf16_t* __restrict__ x,
    const bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ residual_out,
    bf16_t* __restrict__ norm_out,
    std::uint32_t dim,
    float eps,
    std::uint32_t lane,
    float weight_offset = 0.0f) {
    float sum_sq = 0.0f;
    for (std::uint32_t i = lane; i < dim; i += kWaveSize) {
        const float combined = bf16_to_f32_dev(x[i]) + bf16_to_f32_dev(residual[i]);
        const bf16_t rounded = f32_to_bf16_rne_dev(combined);
        residual_out[i] = rounded;
        const float r = bf16_to_f32_dev(rounded);
        sum_sq = __fmaf_rn(r, r, sum_sq);
    }
    const float inv_rms = rsqrtf(wave32_sum(sum_sq) / static_cast<float>(dim) + eps);
    for (std::uint32_t i = lane; i < dim; i += kWaveSize) {
        const float r = bf16_to_f32_dev(residual_out[i]);
        const float w = weight != nullptr ? (weight_offset + bf16_to_f32_dev(weight[i])) : 1.0f;
        norm_out[i] = f32_to_bf16_rne_dev(r * inv_rms * w);
    }
}

__device__ __forceinline__ void qk_rmsnorm_head(
    bf16_t* __restrict__ head,
    const bf16_t* __restrict__ weight,
    std::uint32_t head_dim,
    float eps,
    std::uint32_t lane,
    float weight_offset = 0.0f) {
    const float inv_rms = rmsnorm_inv_rms_wave32(head, head_dim, eps, lane);
    for (std::uint32_t i = lane; i < head_dim; i += kWaveSize) {
        const float v = bf16_to_f32_dev(head[i]);
        const float w = weight != nullptr ? (weight_offset + bf16_to_f32_dev(weight[i])) : 1.0f;
        head[i] = f32_to_bf16_rne_dev(v * inv_rms * w);
    }
}

}
