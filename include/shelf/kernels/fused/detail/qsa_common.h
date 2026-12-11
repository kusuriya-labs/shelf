#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/optimized/qsa.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel::detail::qsa {

constexpr uint32_t kQsaIndexBf16 = 0u;
constexpr uint32_t kQsaIndexInt8Scaled = 1u;
constexpr float kQsaInt8Max = 127.0f;

__device__ __forceinline__ float bf16_value(const shelf::bf16_t* p) {
    return __uint_as_float(static_cast<std::uint32_t>(p->data) << 16);
}

__device__ __forceinline__ shelf::bf16_t bf16_from(float value) {
    return shelf::bf16_t{
        static_cast<std::uint16_t>(__bfloat16_as_ushort(__float2bfloat16(value)))};
}

__device__ __forceinline__ float block_sum(float* scratch, float value) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t stride = kQsaThreads / 2u; stride > 0u; stride >>= 1u) {
        if (threadIdx.x < stride) scratch[threadIdx.x] += scratch[threadIdx.x + stride];
        __syncthreads();
    }
    return scratch[0];
}

__device__ __forceinline__ float block_max(float* scratch, float value) {
    scratch[threadIdx.x] = value;
    __syncthreads();
    for (uint32_t stride = kQsaThreads / 2u; stride > 0u; stride >>= 1u) {
        if (threadIdx.x < stride) {
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    return scratch[0];
}

__device__ __forceinline__ float qsa_pooled_key_inv_rms(
    float sum_sq, uint32_t head_dim, float eps) {
    return rsqrtf(sum_sq / static_cast<float>(head_dim) + eps);
}

__device__ __forceinline__ float qsa_pooled_key_norm_elem(
    float mean, float inv_rms, const shelf::bf16_t* norm_weight, uint32_t d) {
    return mean * inv_rms * (1.0f + bf16_value(norm_weight + d));
}

__device__ __forceinline__ void qsa_make_fp16_scale(
    float max_abs, uint16_t& scale_bits, float& inv_scale) {
    const float raw = max_abs > 0.0f
        ? fminf(fmaxf(max_abs / kQsaInt8Max, 0x1p-24f), 65504.0f)
        : 1.0f;
    const __half scale = __float2half(raw);
    scale_bits = __half_as_ushort(scale);
    inv_scale = 1.0f / __half2float(scale);
}

__device__ __forceinline__ float qsa_load_fp16_scale(const uint16_t* scales, uint32_t idx) {
    return __half2float(__ushort_as_half(scales[idx]));
}

__device__ __forceinline__ uint8_t qsa_encode_int8(float scaled_value) {
    const float clamped = fminf(fmaxf(scaled_value, -kQsaInt8Max), kQsaInt8Max);
    return static_cast<uint8_t>(static_cast<int8_t>(__float2int_rn(clamped)));
}

__device__ __forceinline__ void qsa_decode_int8_x4(
    uint32_t packed, float& v0, float& v1, float& v2, float& v3) {
    v0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu));
    v1 = static_cast<float>(static_cast<int8_t>((packed >> 8u) & 0xFFu));
    v2 = static_cast<float>(static_cast<int8_t>((packed >> 16u) & 0xFFu));
    v3 = static_cast<float>(static_cast<int8_t>((packed >> 24u) & 0xFFu));
}

__device__ __forceinline__ float qsa_load_pooled_elem(
    const shelf::bf16_t* pooled_layer,
    const uint16_t* scales_layer,
    uint32_t block_idx,
    uint32_t head_dim,
    uint32_t index_dtype,
    uint32_t d) {
    if (index_dtype == kQsaIndexBf16) {
        return bf16_value(pooled_layer + static_cast<std::uint64_t>(block_idx) * head_dim + d);
    }
    const uint8_t* src = reinterpret_cast<const uint8_t*>(pooled_layer) +
                         static_cast<std::uint64_t>(block_idx) * head_dim;
    const float q = static_cast<float>(static_cast<int8_t>(src[d]));
    return q * qsa_load_fp16_scale(scales_layer, block_idx);
}

}
