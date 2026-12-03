#pragma once

#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel::exl3_detail::mul24 {

__device__ __forceinline__ uint32_t load_w2_dynamic(
    const uint32_t* pw, uint32_t i2, uint32_t off, uint32_t rate_x2) {
    const uint32_t max_rel_end = (7u * rate_x2 + (rate_x2 & 1u)) / 2u + 16u;
    return (off + max_rel_end > 64u) ? pw[i2] : 0u;
}

__device__ __forceinline__ uint32_t trellis_state_half5(
    uint32_t u0, uint32_t u2, uint32_t i) {
    switch (i) {
        case 0u: return (u0 >> 16u) & 0xFFFFu;
        case 1u: return (u0 >> 13u) & 0xFFFFu;
        case 2u: return (u0 >> 11u) & 0xFFFFu;
        case 3u: return (u0 >> 8u) & 0xFFFFu;
        case 4u: return (u0 >> 6u) & 0xFFFFu;
        case 5u: return (u0 >> 3u) & 0xFFFFu;
        case 6u: return (u0 >> 1u) & 0xFFFFu;
        default: return u2 & 0xFFFFu;
    }
}

__device__ __forceinline__ uint32_t trellis_state_half7(
    uint32_t u0, uint32_t u_hi, uint32_t i) {
    switch (i) {
        case 0u: return (u0 >> 16u) & 0xFFFFu;
        case 1u: return (u0 >> 12u) & 0xFFFFu;
        case 2u: return (u0 >> 9u) & 0xFFFFu;
        case 3u: return (u0 >> 5u) & 0xFFFFu;
        case 4u: return (u0 >> 2u) & 0xFFFFu;
        case 5u: return (u_hi >> 7u) & 0xFFFFu;
        case 6u: return (u_hi >> 4u) & 0xFFFFu;
        default: return u_hi & 0xFFFFu;
    }
}

__device__ __forceinline__ uint32_t trellis_state_half9(
    uint32_t u0, uint32_t u_hi, uint32_t i) {
    switch (i) {
        case 0u: return (u0 >> 16u) & 0xFFFFu;
        case 1u: return (u0 >> 11u) & 0xFFFFu;
        case 2u: return (u0 >> 7u) & 0xFFFFu;
        case 3u: return (u0 >> 2u) & 0xFFFFu;
        case 4u: return (u_hi >> 14u) & 0xFFFFu;
        case 5u: return (u_hi >> 9u) & 0xFFFFu;
        case 6u: return (u_hi >> 5u) & 0xFFFFu;
        default: return u_hi & 0xFFFFu;
    }
}

template <uint32_t RateX2>
__device__ __forceinline__ void prepare_half_windows(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t off, uint32_t lane,
    uint32_t& out_a, uint32_t& out_b) {
    if constexpr (RateX2 == 5u) {
        out_a = __builtin_amdgcn_alignbit(w0, w1, 32u - off);
        const uint32_t u1 = w1 << off;
        out_b = __builtin_amdgcn_alignbit(out_a, u1, 30u);
    } else if constexpr (RateX2 == 7u) {
        const uint32_t w2_shfl = static_cast<uint32_t>(
            __shfl(static_cast<int>(w0), static_cast<int>((lane + 2u) & 31u)));
        const uint32_t sh = 32u - off;
        out_a = __builtin_amdgcn_alignbit(w0, w1, sh);
        const uint32_t u1 = __builtin_amdgcn_alignbit(w1, w2_shfl, sh);
        out_b = __builtin_amdgcn_alignbit(out_a, u1, 23u);
    } else if constexpr (RateX2 == 9u) {
        out_a = static_cast<uint32_t>(
            (((static_cast<uint64_t>(w0) << 32) | w1) << off) >> 32);
        const uint32_t u1 = static_cast<uint32_t>(
            (((static_cast<uint64_t>(w1) << 32) | w2) << off) >> 32);
        out_b = __builtin_amdgcn_alignbit(out_a, u1, 16u);
    } else {
        out_a = w0;
        out_b = w1;
    }
}

__device__ __forceinline__ uint64_t prepare_dynamic_u01(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t off) {
    const uint32_t u0 = static_cast<uint32_t>(
        (((static_cast<uint64_t>(w0) << 32) | w1) << off) >> 32);
    const uint32_t u1 = static_cast<uint32_t>(
        (((static_cast<uint64_t>(w1) << 32) | w2) << off) >> 32);
    return (static_cast<uint64_t>(u0) << 32) | u1;
}

__device__ __forceinline__ uint32_t trellis_state_dynamic64(
    uint64_t u01, uint32_t w2, uint32_t off, uint32_t rate_x2, uint32_t i) {
    const uint32_t pos = (i * rate_x2 + (rate_x2 & 1u)) >> 1u;
    if (i < 3u) {
        const uint32_t u0 = static_cast<uint32_t>(u01 >> 32);
        return (u0 >> (16u - pos)) & 0xFFFFu;
    }
    if (i < 7u || pos <= 48u) {
        return static_cast<uint32_t>(u01 >> (48u - pos)) & 0xFFFFu;
    }
    const uint32_t u1 = static_cast<uint32_t>(u01);
    const uint32_t u2 = w2 << off;
    return __builtin_amdgcn_alignbit(u1, u2, 80u - pos) & 0xFFFFu;
}

}
