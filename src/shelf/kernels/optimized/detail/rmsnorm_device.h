#pragma once
#include <shelf/kernels/optimized/rmsnorm.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstddef>
#include <cfloat>

namespace shelf::kernel::detail {

using bf16 = __hip_bfloat16;

inline uint32_t rmsnorm_block_size(uint32_t group_size) noexcept {
    const uint32_t chunks = group_size / 4u + (group_size % 4u != 0u);
    return chunks <= 32u ? 32u : chunks <= 64u ? 64u : chunks <= 128u ? 128u
                                                                      : 256u;
}

struct RmsF32x4 {
    float x0;
    float x1;
    float x2;
    float x3;
};

__device__ __forceinline__ float rms_round_to_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

__device__ __forceinline__ RmsF32x4 rms_load_bf16_x4(const bf16* p) {
    uint64_t bits = *reinterpret_cast<const uint64_t*>(p);
    bf16 b[4];
    *reinterpret_cast<uint64_t*>(b) = bits;
    RmsF32x4 r;
    r.x0 = __bfloat162float(b[0]);
    r.x1 = __bfloat162float(b[1]);
    r.x2 = __bfloat162float(b[2]);
    r.x3 = __bfloat162float(b[3]);
    return r;
}

__device__ __forceinline__ RmsF32x4 rms_load_f32_x4(const float* p) {
    float4 v = *reinterpret_cast<const float4*>(p);
    RmsF32x4 r;
    r.x0 = v.x;
    r.x1 = v.y;
    r.x2 = v.z;
    r.x3 = v.w;
    return r;
}

__device__ __forceinline__ void rms_store_bf16_x4(bf16* p, RmsF32x4 v) {
    bf16 b[4];
    b[0] = __float2bfloat16(v.x0);
    b[1] = __float2bfloat16(v.x1);
    b[2] = __float2bfloat16(v.x2);
    b[3] = __float2bfloat16(v.x3);
    *reinterpret_cast<uint64_t*>(p) = *reinterpret_cast<const uint64_t*>(b);
}

__device__ __forceinline__ void rms_store_f32_x4(float* p, RmsF32x4 v) {
    *reinterpret_cast<float4*>(p) = make_float4(v.x0, v.x1, v.x2, v.x3);
}

__device__ __forceinline__ float rms_wave_reduce_sum(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

__device__ __forceinline__ float rms_wave_reduce_max(float v) {
    v = fmaxf(v, __shfl_down(v, 16, 32));
    v = fmaxf(v, __shfl_down(v, 8, 32));
    v = fmaxf(v, __shfl_down(v, 4, 32));
    v = fmaxf(v, __shfl_down(v, 2, 32));
    v = fmaxf(v, __shfl_down(v, 1, 32));
    return v;
}

__device__ __forceinline__ void rms_accumulate_squares(RmsF32x4 x, float& sum0, float& sum1) {
    sum0 = __fmaf_rn(x.x0, x.x0, sum0);
    sum1 = __fmaf_rn(x.x1, x.x1, sum1);
    sum0 = __fmaf_rn(x.x2, x.x2, sum0);
    sum1 = __fmaf_rn(x.x3, x.x3, sum1);
}

__device__ __forceinline__ float rms_block_reduce_sum(float sum, float* wave_sums) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t waves = (blockDim.x + 31u) >> 5u;
    sum = rms_wave_reduce_sum(sum);
    if (waves <= 1u) {
        return __shfl(sum, 0, 32);
    }
    if (lane == 0u) wave_sums[wave] = sum;
    __syncthreads();
    const float partial = lane < waves ? wave_sums[lane] : 0.0f;
    __syncthreads();
    return __shfl(rms_wave_reduce_sum(partial), 0, 32);
}

__device__ __forceinline__ float rms_block_reduce_max(float val, float* wave_sums) {
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t waves = (blockDim.x + 31u) >> 5u;
    val = rms_wave_reduce_max(val);
    if (waves <= 1u) {
        return __shfl(val, 0, 32);
    }
    if (lane == 0u) wave_sums[wave] = val;
    __syncthreads();
    const float partial = lane < waves ? wave_sums[lane] : 0.0f;
    __syncthreads();
    return __shfl(rms_wave_reduce_max(partial), 0, 32);
}

__device__ __forceinline__ bool rms_needs_scaling(float total, uint32_t count, float eps) {
    return isinf(total) || (eps < FLT_MIN && total < FLT_MIN * static_cast<float>(count));
}

__device__ __forceinline__ float rms_scale(float peak, float eps) {
    return fmaxf(peak, sqrtf(eps));
}

__device__ __forceinline__ float rms_wave_inverse_128(RmsF32x4 values, float eps) {
    auto sum_squares = [](RmsF32x4 x) {
        float even = 0.0f, odd = 0.0f;
        rms_accumulate_squares(x, even, odd);
        return __shfl(rms_wave_reduce_sum(even + odd), 0, 32);
    };
    const float total = sum_squares(values);
    if (__builtin_expect(rms_needs_scaling(total, 128u, eps), 0)) {
        const float peak = fmaxf(fmaxf(fabsf(values.x0), fabsf(values.x1)),
                                 fmaxf(fabsf(values.x2), fabsf(values.x3)));
        const float scale = rms_scale(__shfl(rms_wave_reduce_max(peak), 0, 32), eps);
        if (isfinite(scale) && scale > 0.0f) {
            const float scaled = sum_squares({values.x0 / scale, values.x1 / scale,
                                              values.x2 / scale, values.x3 / scale});
            return rsqrtf(scaled / 128.0f + (eps / scale) / scale) / scale;
        }
    }
    return rsqrtf(total / 128.0f + eps);
}

template <typename LoadChunkFn>
__device__ __forceinline__ float rms_block_inverse_safe(
    float sum, float* wave_sums, uint32_t group_size, float eps, LoadChunkFn&& load_chunk) {
    const float total = rms_block_reduce_sum(sum, wave_sums);
    if (__builtin_expect(!rms_needs_scaling(total, group_size, eps), 1)) {
        return rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    float local_max = 0.0f;
    uint32_t chunk = 0u;
    for (size_t base = threadIdx.x * 4u; base < group_size; base += blockDim.x * 4u, ++chunk) {
        const RmsF32x4 x = load_chunk(base, chunk);
        local_max = fmaxf(local_max, fabsf(x.x0));
        local_max = fmaxf(local_max, fabsf(x.x1));
        local_max = fmaxf(local_max, fabsf(x.x2));
        local_max = fmaxf(local_max, fabsf(x.x3));
    }
    const float max_abs = rms_scale(rms_block_reduce_max(local_max, wave_sums), eps);
    if (!isfinite(max_abs) || max_abs <= 0.0f) {
        return rsqrtf(total / static_cast<float>(group_size) + eps);
    }
    float s0 = 0.0f;
    float s1 = 0.0f;
    chunk = 0u;
    for (size_t base = threadIdx.x * 4u; base < group_size; base += blockDim.x * 4u, ++chunk) {
        const RmsF32x4 x = load_chunk(base, chunk);
        RmsF32x4 xs;
        xs.x0 = x.x0 / max_abs;
        xs.x1 = x.x1 / max_abs;
        xs.x2 = x.x2 / max_abs;
        xs.x3 = x.x3 / max_abs;
        rms_accumulate_squares(xs, s0, s1);
    }
    const float scaled_total = rms_block_reduce_sum(s0 + s1, wave_sums);
    const float scaled_eps = (eps / max_abs) / max_abs;
    return rsqrtf(scaled_total / static_cast<float>(group_size) + scaled_eps) / max_abs;
}

using ::shelf::kernel::RmsNormDataType;
using ::shelf::kernel::RmsNormWeightLayout;
using ::shelf::kernel::RmsNormWeightMode;

template <RmsNormDataType InT, RmsNormDataType OutT, RmsNormDataType Wt,
          RmsNormWeightLayout WLayout, RmsNormWeightMode WMode>
__device__ __forceinline__ void rmsnorm_row_body(
    const void* input, const void* weight, void* output,
    uint32_t row, uint32_t gi, uint32_t group_size,
    uint32_t input_row_stride, uint32_t output_row_stride, float eps) {
    const uint32_t tid = threadIdx.x;

    const uint32_t g0 = gi * group_size;
    const size_t in_off = static_cast<size_t>(row) * input_row_stride + g0;
    const size_t out_off = static_cast<size_t>(row) * output_row_stride + g0;

    const uintptr_t in_addr = InT == RmsNormDataType::BF16
        ? reinterpret_cast<uintptr_t>(reinterpret_cast<const bf16*>(input) + in_off)
        : reinterpret_cast<uintptr_t>(reinterpret_cast<const float*>(input) + in_off);
    const uintptr_t out_addr = OutT == RmsNormDataType::BF16
        ? reinterpret_cast<uintptr_t>(reinterpret_cast<bf16*>(output) + out_off)
        : reinterpret_cast<uintptr_t>(reinterpret_cast<float*>(output) + out_off);
    const bool in_aligned = InT == RmsNormDataType::BF16
        ? ((in_addr & 7u) == 0u)
        : ((in_addr & 15u) == 0u);
    const bool out_aligned = OutT == RmsNormDataType::BF16
        ? ((out_addr & 7u) == 0u)
        : ((out_addr & 15u) == 0u);

    bool wt_aligned = false;
    if constexpr (WLayout != RmsNormWeightLayout::NONE) {
        const uint32_t w0 = (WLayout == RmsNormWeightLayout::PER_FEATURE) ? g0 : 0u;
        const uintptr_t wt_addr = Wt == RmsNormDataType::BF16
            ? reinterpret_cast<uintptr_t>(reinterpret_cast<const bf16*>(weight) + w0)
            : reinterpret_cast<uintptr_t>(reinterpret_cast<const float*>(weight) + w0);
        wt_aligned = Wt == RmsNormDataType::BF16
            ? ((wt_addr & 7u) == 0u)
            : ((wt_addr & 15u) == 0u);
    }

    __shared__ float wave_sums[8];
    RmsF32x4 c0{};
    RmsF32x4 c1{};
    RmsF32x4 c2{};
    RmsF32x4 c3{};

    auto load_input_chunk = [&](size_t base) -> RmsF32x4 {
        const bool full = (base + 4u <= group_size);
        RmsF32x4 x;
        if (full && in_aligned) {
            if constexpr (InT == RmsNormDataType::BF16) {
                x = rms_load_bf16_x4(reinterpret_cast<const bf16*>(input) + in_off + base);
            } else {
                x = rms_load_f32_x4(reinterpret_cast<const float*>(input) + in_off + base);
            }
        } else {
            x.x0 = (base + 0u < group_size) ? (InT == RmsNormDataType::BF16
                    ? __bfloat162float(reinterpret_cast<const bf16*>(input)[in_off + base + 0u])
                    : reinterpret_cast<const float*>(input)[in_off + base + 0u]) : 0.0f;
            x.x1 = (base + 1u < group_size) ? (InT == RmsNormDataType::BF16
                    ? __bfloat162float(reinterpret_cast<const bf16*>(input)[in_off + base + 1u])
                    : reinterpret_cast<const float*>(input)[in_off + base + 1u]) : 0.0f;
            x.x2 = (base + 2u < group_size) ? (InT == RmsNormDataType::BF16
                    ? __bfloat162float(reinterpret_cast<const bf16*>(input)[in_off + base + 2u])
                    : reinterpret_cast<const float*>(input)[in_off + base + 2u]) : 0.0f;
            x.x3 = (base + 3u < group_size) ? (InT == RmsNormDataType::BF16
                    ? __bfloat162float(reinterpret_cast<const bf16*>(input)[in_off + base + 3u])
                    : reinterpret_cast<const float*>(input)[in_off + base + 3u]) : 0.0f;
        }
        return x;
    };

    float sum0 = 0.0f;
    float sum1 = 0.0f;
    uint32_t chunk = 0u;

    for (size_t base = tid * 4u; base < group_size; base += blockDim.x * 4u, ++chunk) {
        const RmsF32x4 x = load_input_chunk(base);
        if (chunk == 0u) c0 = x;
        else if (chunk == 1u) c1 = x;
        else if (chunk == 2u) c2 = x;
        else if (chunk == 3u) c3 = x;
        rms_accumulate_squares(x, sum0, sum1);
    }

    const float inv = rms_block_inverse_safe(
        sum0 + sum1, wave_sums, group_size, eps,
        [&](size_t base, uint32_t) -> RmsF32x4 { return load_input_chunk(base); });

    chunk = 0u;
    for (size_t base = tid * 4u; base < group_size; base += blockDim.x * 4u, ++chunk) {
        const bool full = (base + 4u <= group_size);
        RmsF32x4 x;
        if (chunk == 0u) x = c0;
        else if (chunk == 1u) x = c1;
        else if (chunk == 2u) x = c2;
        else if (chunk == 3u) x = c3;
        else x = load_input_chunk(base);

        if (!full) {
            const float xv[4] = {x.x0, x.x1, x.x2, x.x3};
            for (uint32_t j = 0u; j < 4u; ++j) {
                const size_t h = base + j;
                if (h >= group_size) break;
                float y = xv[j] * inv;
                if constexpr (InT == RmsNormDataType::F32) {
                    y = rms_round_to_bf16_f32(y);
                }
                if constexpr (WLayout != RmsNormWeightLayout::NONE) {
                    const uint32_t widx =
                        (WLayout == RmsNormWeightLayout::PER_FEATURE) ? (g0 + h) : h;
                    float w;
                    if constexpr (Wt == RmsNormDataType::BF16) {
                        w = __bfloat162float(reinterpret_cast<const bf16*>(weight)[widx]);
                    } else {
                        w = reinterpret_cast<const float*>(weight)[widx];
                    }
                    if constexpr (WMode == RmsNormWeightMode::ONE_PLUS) {
                        y *= 1.0f + w;
                    } else {
                        y *= w;
                    }
                }
                if constexpr (OutT == RmsNormDataType::BF16) {
                    reinterpret_cast<bf16*>(output)[out_off + h] = __float2bfloat16(y);
                } else {
                    reinterpret_cast<float*>(output)[out_off + h] = y;
                }
            }
            continue;
        }

        RmsF32x4 y;
        y.x0 = x.x0 * inv;
        y.x1 = x.x1 * inv;
        y.x2 = x.x2 * inv;
        y.x3 = x.x3 * inv;

        if constexpr (InT == RmsNormDataType::F32) {
            y.x0 = rms_round_to_bf16_f32(y.x0);
            y.x1 = rms_round_to_bf16_f32(y.x1);
            y.x2 = rms_round_to_bf16_f32(y.x2);
            y.x3 = rms_round_to_bf16_f32(y.x3);
        }

        if constexpr (WLayout != RmsNormWeightLayout::NONE) {
            const uint32_t wbase =
                (WLayout == RmsNormWeightLayout::PER_FEATURE) ? (g0 + base) : base;
            RmsF32x4 w;
            if (wt_aligned) {
                if constexpr (Wt == RmsNormDataType::BF16) {
                    w = rms_load_bf16_x4(reinterpret_cast<const bf16*>(weight) + wbase);
                } else {
                    w = rms_load_f32_x4(reinterpret_cast<const float*>(weight) + wbase);
                }
            } else {
                if constexpr (Wt == RmsNormDataType::BF16) {
                    const bf16* wp = reinterpret_cast<const bf16*>(weight);
                    w.x0 = __bfloat162float(wp[wbase + 0u]);
                    w.x1 = __bfloat162float(wp[wbase + 1u]);
                    w.x2 = __bfloat162float(wp[wbase + 2u]);
                    w.x3 = __bfloat162float(wp[wbase + 3u]);
                } else {
                    const float* wp = reinterpret_cast<const float*>(weight);
                    w.x0 = wp[wbase + 0u];
                    w.x1 = wp[wbase + 1u];
                    w.x2 = wp[wbase + 2u];
                    w.x3 = wp[wbase + 3u];
                }
            }
            if constexpr (WMode == RmsNormWeightMode::ONE_PLUS) {
                y.x0 *= 1.0f + w.x0;
                y.x1 *= 1.0f + w.x1;
                y.x2 *= 1.0f + w.x2;
                y.x3 *= 1.0f + w.x3;
            } else {
                y.x0 *= w.x0;
                y.x1 *= w.x1;
                y.x2 *= w.x2;
                y.x3 *= w.x3;
            }
        }

        if (out_aligned) {
            if constexpr (OutT == RmsNormDataType::BF16) {
                rms_store_bf16_x4(reinterpret_cast<bf16*>(output) + out_off + base, y);
            } else {
                rms_store_f32_x4(reinterpret_cast<float*>(output) + out_off + base, y);
            }
        } else {
            if constexpr (OutT == RmsNormDataType::BF16) {
                bf16* op = reinterpret_cast<bf16*>(output) + out_off + base;
                op[0] = __float2bfloat16(y.x0);
                op[1] = __float2bfloat16(y.x1);
                op[2] = __float2bfloat16(y.x2);
                op[3] = __float2bfloat16(y.x3);
            } else {
                float* op = reinterpret_cast<float*>(output) + out_off + base;
                op[0] = y.x0;
                op[1] = y.x1;
                op[2] = y.x2;
                op[3] = y.x3;
            }
        }
    }
}

}
