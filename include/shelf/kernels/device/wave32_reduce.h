#pragma once

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cstdint>

namespace shelf::kernel::device {

inline constexpr std::uint32_t kWaveSize = 32u;

struct TopKEntry {
    float val;
    std::uint32_t idx;
};

__device__ __forceinline__ float wave32_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_sum_down(float v) {
    v += __shfl_down(v, 16, 32);
    v += __shfl_down(v, 8, 32);
    v += __shfl_down(v, 4, 32);
    v += __shfl_down(v, 2, 32);
    v += __shfl_down(v, 1, 32);
    return v;
}

__device__ __forceinline__ float wave32_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float wave32_max_down(float v) {
    v = fmaxf(v, __shfl_down(v, 16, 32));
    v = fmaxf(v, __shfl_down(v, 8, 32));
    v = fmaxf(v, __shfl_down(v, 4, 32));
    v = fmaxf(v, __shfl_down(v, 2, 32));
    v = fmaxf(v, __shfl_down(v, 1, 32));
    return v;
}

template <std::uint32_t kWidth>
__device__ __forceinline__ float wave32_group_sum(float v) {
    static_assert(kWidth == 2u || kWidth == 4u || kWidth == 8u || kWidth == 16u || kWidth == 32u);
    if constexpr (kWidth >= 32u) v += __shfl_xor(v, 16, 32);
    if constexpr (kWidth >= 16u) v += __shfl_xor(v, 8, 32);
    if constexpr (kWidth >= 8u) v += __shfl_xor(v, 4, 32);
    if constexpr (kWidth >= 4u) v += __shfl_xor(v, 2, 32);
    if constexpr (kWidth >= 2u) v += __shfl_xor(v, 1, 32);
    return v;
}

template <std::uint32_t kWidth>
__device__ __forceinline__ float wave32_group_max(float v) {
    static_assert(kWidth == 2u || kWidth == 4u || kWidth == 8u || kWidth == 16u || kWidth == 32u);
    if constexpr (kWidth >= 32u) v = fmaxf(v, __shfl_xor(v, 16, 32));
    if constexpr (kWidth >= 16u) v = fmaxf(v, __shfl_xor(v, 8, 32));
    if constexpr (kWidth >= 8u) v = fmaxf(v, __shfl_xor(v, 4, 32));
    if constexpr (kWidth >= 4u) v = fmaxf(v, __shfl_xor(v, 2, 32));
    if constexpr (kWidth >= 2u) v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

template <std::uint32_t kWaves>
__device__ __forceinline__ float block_reduce_sum(float v, float* smem) {
    static_assert(kWaves >= 1u && kWaves <= 32u);
    v = wave32_sum(v);
    if constexpr (kWaves == 1u) {
        return v;
    } else {
        const std::uint32_t wid = threadIdx.x >> 5u;
        const std::uint32_t lane = threadIdx.x & 31u;
        if (lane == 0u) {
            smem[wid] = v;
        }
        __syncthreads();
        float total = 0.0f;
        if (wid == 0u) {
            total = (lane < kWaves) ? smem[lane] : 0.0f;
            total = wave32_sum(total);
            if (lane == 0u) {
                smem[0] = total;
            }
        }
        __syncthreads();
        return smem[0];
    }
}

template <std::uint32_t kWaves>
__device__ __forceinline__ float block_reduce_max(float v, float* smem) {
    static_assert(kWaves >= 1u && kWaves <= 32u);
    v = wave32_max(v);
    if constexpr (kWaves == 1u) {
        return v;
    } else {
        const std::uint32_t wid = threadIdx.x >> 5u;
        const std::uint32_t lane = threadIdx.x & 31u;
        if (lane == 0u) {
            smem[wid] = v;
        }
        __syncthreads();
        float best = -FLT_MAX;
        if (wid == 0u) {
            best = (lane < kWaves) ? smem[lane] : -FLT_MAX;
            best = wave32_max(best);
            if (lane == 0u) {
                smem[0] = best;
            }
        }
        __syncthreads();
        return smem[0];
    }
}

__device__ __forceinline__ float block_reduce_sum_down(float v, float* smem) {
    v = wave32_sum_down(v);
    if ((threadIdx.x & 31u) == 0u) {
        smem[threadIdx.x >> 5u] = v;
    }
    __syncthreads();
    const std::uint32_t num_waves = blockDim.x >> 5u;
    v = (threadIdx.x < num_waves) ? smem[threadIdx.x] : 0.0f;
    v = wave32_sum_down(v);
    if (threadIdx.x == 0u) {
        smem[0] = v;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ TopKEntry wave32_argmax(float val, std::uint32_t idx) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_xor(val, offset, 32);
        const std::uint32_t other_idx = static_cast<std::uint32_t>(
            __shfl_xor(static_cast<int>(idx), offset, 32));
        const bool take_other = (other_val > val) || (other_val == val && other_idx < idx);
        val = take_other ? other_val : val;
        idx = take_other ? other_idx : idx;
    }
    return TopKEntry{val, idx};
}

template <std::uint32_t kK>
__device__ __forceinline__ void wave32_topk(
    float val,
    std::uint32_t idx,
    TopKEntry (&out)[kK]) {
    static_assert(kK >= 1u && kK <= 32u);
    float cur_val = val;
    std::uint32_t cur_idx = idx;
#pragma unroll
    for (std::uint32_t k = 0u; k < kK; ++k) {
        const TopKEntry best = wave32_argmax(cur_val, cur_idx);
        out[k] = best;
        if (cur_idx == best.idx) {
            cur_val = -FLT_MAX;
            cur_idx = 0xFFFFFFFFu;
        }
    }
}

}
