#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/device/rmsnorm.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel::device {

__host__ __device__ __forceinline__ void apply_rope_neox_pair(
    float x0,
    float x1,
    float cos_v,
    float sin_v,
    float& y0,
    float& y1) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    y0 = __fmaf_rn(x0, cos_v, -__fmul_rn(x1, sin_v));
    y1 = __fmaf_rn(x1, cos_v, __fmul_rn(x0, sin_v));
#else
    y0 = x0 * cos_v - x1 * sin_v;
    y1 = x1 * cos_v + x0 * sin_v;
#endif
}

__host__ __device__ __forceinline__ void apply_rope_interleaved_pair(
    float x0,
    float x1,
    float cos_v,
    float sin_v,
    float& y0,
    float& y1) noexcept {
    apply_rope_neox_pair(x0, x1, cos_v, sin_v, y0, y1);
}

__device__ __forceinline__ void apply_rope_neox(
    bf16_t* __restrict__ head,
    std::uint32_t rotary_dim,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    std::uint32_t lane) {
    const std::uint32_t half = rotary_dim >> 1u;
    for (std::uint32_t i = lane; i < half; i += kWaveSize) {
        const float x0 = bf16_to_f32_dev(head[i]);
        const float x1 = bf16_to_f32_dev(head[i + half]);
        float y0 = 0.0f;
        float y1 = 0.0f;
        apply_rope_neox_pair(x0, x1, cos_table[i], sin_table[i], y0, y1);
        head[i] = f32_to_bf16_rne_dev(y0);
        head[i + half] = f32_to_bf16_rne_dev(y1);
    }
}

__device__ __forceinline__ void apply_rope_interleaved(
    bf16_t* __restrict__ head,
    std::uint32_t rotary_dim,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    std::uint32_t lane) {
    const std::uint32_t half = rotary_dim >> 1u;
    for (std::uint32_t i = lane; i < half; i += kWaveSize) {
        const std::uint32_t c0 = i << 1u;
        const float x0 = bf16_to_f32_dev(head[c0]);
        const float x1 = bf16_to_f32_dev(head[c0 + 1u]);
        float y0 = 0.0f;
        float y1 = 0.0f;
        apply_rope_interleaved_pair(x0, x1, cos_table[i], sin_table[i], y0, y1);
        head[c0] = f32_to_bf16_rne_dev(y0);
        head[c0 + 1u] = f32_to_bf16_rne_dev(y1);
    }
}

__device__ __forceinline__ void apply_mrope_3d(
    bf16_t* __restrict__ head,
    std::uint32_t rotary_dim,
    std::uint32_t pos_t,
    std::uint32_t pos_h,
    std::uint32_t pos_w,
    std::uint32_t section_t,
    std::uint32_t section_h,
    const double* __restrict__ inv_freq,
    float attention_factor,
    std::uint32_t lane) {
    const std::uint32_t half = rotary_dim >> 1u;
    const std::uint32_t boundary_h = section_t + section_h;
    for (std::uint32_t i = lane; i < half; i += kWaveSize) {
        const std::uint32_t pos =
            (i < section_t) ? pos_t : ((i < boundary_h) ? pos_h : pos_w);
        const double angle = static_cast<double>(pos) * inv_freq[i];
        double sn = 0.0;
        double cs = 0.0;
        sincos(angle, &sn, &cs);
        const float cos_v = static_cast<float>(cs) * attention_factor;
        const float sin_v = static_cast<float>(sn) * attention_factor;
        const float x0 = bf16_to_f32_dev(head[i]);
        const float x1 = bf16_to_f32_dev(head[i + half]);
        float y0 = 0.0f;
        float y1 = 0.0f;
        apply_rope_neox_pair(x0, x1, cos_v, sin_v, y0, y1);
        head[i] = f32_to_bf16_rne_dev(y0);
        head[i + half] = f32_to_bf16_rne_dev(y1);
    }
}

}
