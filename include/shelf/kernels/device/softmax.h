#pragma once

#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace shelf::kernel::device {

inline constexpr float kLog2E = 1.4426950408889634f;

__host__ __device__ __forceinline__ float fast_exp2_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__host__ __device__ __forceinline__ float fast_rcp_f32(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f / x;
#endif
}

struct OnlineSoftmaxState {
    float max_val = -FLT_MAX;
    float sum_exp = 0.0f;
};

struct OnlineSoftmaxStep {
    float rescale = 1.0f;
    float weight = 0.0f;
};

__host__ __device__ __forceinline__ OnlineSoftmaxStep online_softmax_update(
    OnlineSoftmaxState& state,
    float score) noexcept {
    const float new_max = fmaxf(state.max_val, score);
    const float rescale = state.sum_exp > 0.0f ? expf(state.max_val - new_max) : 0.0f;
    const float weight = expf(score - new_max);
    state.sum_exp = state.sum_exp * rescale + weight;
    state.max_val = new_max;
    return OnlineSoftmaxStep{rescale, weight};
}

__host__ __device__ __forceinline__ OnlineSoftmaxStep online_softmax_update_base2(
    OnlineSoftmaxState& state,
    float score_log2) noexcept {
    const float new_max = fmaxf(state.max_val, score_log2);
    const float rescale = state.sum_exp > 0.0f ? fast_exp2_f32(state.max_val - new_max) : 0.0f;
    const float weight = fast_exp2_f32(score_log2 - new_max);
    state.sum_exp = state.sum_exp * rescale + weight;
    state.max_val = new_max;
    return OnlineSoftmaxStep{rescale, weight};
}

__host__ __device__ __forceinline__ void online_softmax_merge(
    OnlineSoftmaxState& dst,
    const OnlineSoftmaxState& src,
    float& dst_rescale,
    float& src_rescale) noexcept {
    if (src.sum_exp == 0.0f) {
        dst_rescale = 1.0f;
        src_rescale = 0.0f;
        return;
    }
    if (dst.sum_exp == 0.0f) {
        dst = src;
        dst_rescale = 0.0f;
        src_rescale = 1.0f;
        return;
    }
    const float new_max = fmaxf(dst.max_val, src.max_val);
    dst_rescale = expf(dst.max_val - new_max);
    src_rescale = expf(src.max_val - new_max);
    dst.sum_exp = dst.sum_exp * dst_rescale + src.sum_exp * src_rescale;
    dst.max_val = new_max;
}

__host__ __device__ __forceinline__ float online_softmax_finalize(
    const OnlineSoftmaxState& state) noexcept {
    return state.sum_exp > 0.0f ? fast_rcp_f32(state.sum_exp) : 0.0f;
}

}
