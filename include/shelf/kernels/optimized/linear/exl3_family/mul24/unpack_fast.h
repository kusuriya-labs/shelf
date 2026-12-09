#pragma once

#include <cstdint>
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace shelf::kernel::exl3_detail::mul24 {

#if defined(__HIPCC__)
#define SHELF_MUL24_HD __host__ __device__ __forceinline__
#else
#define SHELF_MUL24_HD inline
#endif

SHELF_MUL24_HD uint32_t rate10_p_idx(uint32_t lane) noexcept {
    return lane + (lane >> 2u);
}

SHELF_MUL24_HD uint32_t rate10_q_idx(uint32_t lane) noexcept {
    const uint32_t p = rate10_p_idx(lane);
    const uint32_t hi2_m = 0u - ((lane >> 1u) & 1u);
    const uint32_t prev_m = static_cast<uint32_t>(static_cast<int32_t>(p - 1u) >> 31);
    const uint32_t q_prev = (39u & prev_m) | ((p - 1u) & ~prev_m);
    return ((p + 1u) & hi2_m) | (q_prev & ~hi2_m);
}

SHELF_MUL24_HD uint32_t rate10_shift(uint32_t lane) noexcept {
    return (11u - ((lane & 3u) << 3u)) & 31u;
}

SHELF_MUL24_HD uint32_t rate12_p_idx(uint32_t lane) noexcept {
    return (lane >> 1u) * 3u + (lane & 1u);
}

SHELF_MUL24_HD uint32_t rate12_q_idx(uint32_t lane) noexcept {
    return (((lane - 1u) & 31u) >> 1u) * 3u + 2u;
}

SHELF_MUL24_HD uint32_t rate12_shift(uint32_t lane) noexcept {
    return 10u + ((lane & 1u) << 4u);
}

SHELF_MUL24_HD uint32_t load4_rate10_offset(
    uint32_t lane, uint32_t kt_stride, bool nmajor, uint32_t word_idx) noexcept {
    if (nmajor) {
        return word_idx * 32u;
    }
    switch (word_idx) {
        case 0u: return 0u;
        case 1u: return (lane < 8u) ? 32u : (kt_stride - 8u);
        case 2u: return (lane < 16u) ? (kt_stride + 24u) : (2u * kt_stride - 16u);
        case 3u: return (lane < 24u) ? (2u * kt_stride + 16u) : (3u * kt_stride - 24u);
        default: return 3u * kt_stride + 8u;
    }
}

SHELF_MUL24_HD uint32_t load2_rate12_offset(
    uint32_t lane_high, uint32_t kt_stride, bool nmajor, uint32_t word_idx) noexcept {
    if (nmajor) {
        return word_idx * 32u;
    }
    switch (word_idx) {
        case 0u: return 0u;
        case 1u: return 32u + lane_high * (kt_stride - 48u);
        default: return kt_stride + 16u;
    }
}

#if defined(__HIPCC__)

using fast_i32x2_t = int32_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t fast_decode_state_b3_bias(uint32_t state, uint32_t bias_c) {
    return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x40404040u, bias_c, false);
}

__device__ __forceinline__ int32_t fast_pack4_b3_signed(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t bias_c) {
    const uint32_t p01 = __builtin_amdgcn_perm(
        fast_decode_state_b3_bias(s1, bias_c), fast_decode_state_b3_bias(s0, bias_c), 0x0c0c0501u);
    const uint32_t p23 = __builtin_amdgcn_perm(
        fast_decode_state_b3_bias(s3, bias_c), fast_decode_state_b3_bias(s2, bias_c), 0x0c0c0501u);
    return static_cast<int32_t>(p01 | (p23 << 16u));
}

template <bool kFastBias = false>
__device__ __forceinline__ fast_i32x2_t fast_decode_tile_rate8(uint32_t w1, uint32_t lane) {
    uint32_t bias_c = 0x80C0u;
    if constexpr (!kFastBias) {
        asm("" : "+v"(bias_c));
    }
    const uint32_t w0 = static_cast<uint32_t>(__shfl(static_cast<int>(w1), static_cast<int>((lane + 31u) & 31u)));
    const uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
    fast_i32x2_t a;
    a[0] = fast_pack4_b3_signed(
        __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
        __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
        u_hi & 0xFFFFu,
        w1 >> 16u, bias_c);
    a[1] = fast_pack4_b3_signed(
        __builtin_amdgcn_ubfe(w1, 12u, 16u),
        __builtin_amdgcn_ubfe(w1, 8u, 16u),
        __builtin_amdgcn_ubfe(w1, 4u, 16u),
        w1 & 0xFFFFu, bias_c);
    return a;
}

template <bool kFastBias = false>
__device__ __forceinline__ fast_i32x2_t fast_decode_tile_rate10_step(
    uint32_t r_a, uint32_t r_b, uint32_t lane, uint32_t shift) {
    const uint32_t split_m1 = 31u - shift;
    const uint32_t p_idx = rate10_p_idx(lane);
    const uint32_t q_idx = rate10_q_idx(lane);
    const uint32_t p_lane = (p_idx + shift) & 31u;
    const uint32_t p_lo = static_cast<uint32_t>(__shfl(static_cast<int>(r_a), static_cast<int>(p_lane)));
    const uint32_t p_hi = static_cast<uint32_t>(__shfl(static_cast<int>(r_b), static_cast<int>(p_lane)));
    const uint32_t pm = static_cast<uint32_t>(static_cast<int32_t>(split_m1 - p_idx) >> 31);
    const uint32_t p = (p_hi & pm) | (p_lo & ~pm);
    const uint32_t q_lane = (q_idx + shift) & 31u;
    const uint32_t q_lo = static_cast<uint32_t>(__shfl(static_cast<int>(r_a), static_cast<int>(q_lane)));
    const uint32_t q_hi = static_cast<uint32_t>(__shfl(static_cast<int>(r_b), static_cast<int>(q_lane)));
    const uint32_t qm = static_cast<uint32_t>(static_cast<int32_t>(split_m1 - q_idx) >> 31);
    const uint32_t q = (q_hi & qm) | (q_lo & ~qm);
    const uint32_t p_next = static_cast<uint32_t>(
        __shfl(static_cast<int>(p), static_cast<int>((lane + 1u) & 31u)));
    const uint32_t hi2_m = 0u - ((lane >> 1u) & 1u);
    const uint32_t w0 = (p & hi2_m) | (q & ~hi2_m);
    const uint32_t w1 = (q & hi2_m) | (p & ~hi2_m);
    const uint32_t sh = rate10_shift(lane);
    const uint32_t u0 = __builtin_amdgcn_alignbit(w0, w1, sh);
    const uint32_t u1 = __builtin_amdgcn_alignbit(w1, p_next, sh);
    uint32_t bias_c = 0x80C0u;
    if constexpr (!kFastBias) {
        asm("" : "+v"(bias_c));
    }
    fast_i32x2_t a;
    a[0] = fast_pack4_b3_signed(
        u0 >> 16u,
        __builtin_amdgcn_ubfe(u0, 11u, 16u),
        __builtin_amdgcn_ubfe(u0, 6u, 16u),
        __builtin_amdgcn_ubfe(u0, 1u, 16u), bias_c);
    a[1] = fast_pack4_b3_signed(
        __builtin_amdgcn_alignbit(u0, u1, 28u) & 0xFFFFu,
        __builtin_amdgcn_alignbit(u0, u1, 23u) & 0xFFFFu,
        __builtin_amdgcn_alignbit(u0, u1, 18u) & 0xFFFFu,
        __builtin_amdgcn_ubfe(u1, 13u, 16u), bias_c);
    return a;
}

template <uint32_t kTileIdx, bool kFastBias = false>
__device__ __forceinline__ fast_i32x2_t fast_decode_tile_rate10(
    uint32_t r_a, uint32_t r_b, uint32_t lane) {
    static_assert(kTileIdx < 4u);
    return fast_decode_tile_rate10_step<kFastBias>(r_a, r_b, lane, kTileIdx * 8u);
}

template <bool kFastBias = false>
__device__ __forceinline__ fast_i32x2_t fast_decode_tile_rate12_step(
    uint32_t r_a, uint32_t r_b, uint32_t lane, uint32_t shift) {
    const uint32_t odd = lane & 1u;
    const uint32_t split_m1 = 31u - shift;
    const uint32_t p_idx = rate12_p_idx(lane);
    const uint32_t q_idx = rate12_q_idx(lane);
    const uint32_t p_lane = (p_idx + shift) & 31u;
    const uint32_t p_lo = static_cast<uint32_t>(__shfl(static_cast<int>(r_a), static_cast<int>(p_lane)));
    const uint32_t p_hi = static_cast<uint32_t>(__shfl(static_cast<int>(r_b), static_cast<int>(p_lane)));
    const uint32_t pm = static_cast<uint32_t>(static_cast<int32_t>(split_m1 - p_idx) >> 31);
    const uint32_t p = (p_hi & pm) | (p_lo & ~pm);
    const uint32_t q_lane = (q_idx + shift) & 31u;
    const uint32_t q_lo = static_cast<uint32_t>(__shfl(static_cast<int>(r_a), static_cast<int>(q_lane)));
    const uint32_t q_hi = static_cast<uint32_t>(__shfl(static_cast<int>(r_b), static_cast<int>(q_lane)));
    const uint32_t qm = static_cast<uint32_t>(static_cast<int32_t>(split_m1 - q_idx) >> 31);
    const uint32_t q = (q_hi & qm) | (q_lo & ~qm);
    const uint32_t p_xor1 = static_cast<uint32_t>(__shfl_xor(static_cast<int>(p), 1));
    const uint32_t odd_m = 0u - odd;
    const uint32_t w0 = (p & odd_m) | (q & ~odd_m);
    const uint32_t w1 = (q & odd_m) | (p & ~odd_m);
    const uint32_t sh = rate12_shift(lane);
    const uint32_t u0 = __builtin_amdgcn_alignbit(w0, w1, sh);
    const uint32_t u1 = __builtin_amdgcn_alignbit(w1, p_xor1, sh);
    uint32_t bias_c = 0x80C0u;
    if constexpr (!kFastBias) {
        asm("" : "+v"(bias_c));
    }
    fast_i32x2_t a;
    a[0] = fast_pack4_b3_signed(
        u0 >> 16u,
        __builtin_amdgcn_ubfe(u0, 10u, 16u),
        __builtin_amdgcn_ubfe(u0, 4u, 16u),
        __builtin_amdgcn_alignbit(u0, u1, 30u) & 0xFFFFu, bias_c);
    a[1] = fast_pack4_b3_signed(
        __builtin_amdgcn_alignbit(u0, u1, 24u) & 0xFFFFu,
        __builtin_amdgcn_alignbit(u0, u1, 18u) & 0xFFFFu,
        __builtin_amdgcn_ubfe(u1, 12u, 16u),
        __builtin_amdgcn_ubfe(u1, 6u, 16u), bias_c);
    return a;
}

template <bool kTile1, bool kFastBias = false>
__device__ __forceinline__ fast_i32x2_t fast_decode_tile_rate12(
    uint32_t r_a, uint32_t r_b, uint32_t lane) {
    return fast_decode_tile_rate12_step<kFastBias>(r_a, r_b, lane, kTile1 ? 16u : 0u);
}

template <typename PtrT>
__device__ __forceinline__ void fast_load4_rate10(
    PtrT quad_lane, uint32_t kt_stride, uint32_t lane, bool nmajor, uint32_t (&words)[5]) {
    if (nmajor) {
        words[0] = quad_lane[0];
        words[1] = quad_lane[32];
        words[2] = quad_lane[64];
        words[3] = quad_lane[96];
        words[4] = quad_lane[128];
    } else {
        const uint32_t delta = kt_stride - 40u;
        const uint32_t m1 = static_cast<uint32_t>(static_cast<int32_t>(7u - lane) >> 31);
        const uint32_t m2 = static_cast<uint32_t>(static_cast<int32_t>(15u - lane) >> 31);
        const uint32_t m3 = static_cast<uint32_t>(static_cast<int32_t>(23u - lane) >> 31);
        const uint32_t off1 = 32u + (m1 & delta);
        const uint32_t off2 = (kt_stride + 24u) + (m2 & delta);
        const uint32_t off3 = (2u * kt_stride + 16u) + (m3 & delta);
        const uint32_t off4 = 3u * kt_stride + 8u;
        words[0] = quad_lane[0];
        words[1] = quad_lane[off1];
        words[2] = quad_lane[off2];
        words[3] = quad_lane[off3];
        words[4] = quad_lane[off4];
    }
}

template <typename PtrT>
__device__ __forceinline__ void fast_load2_rate12(
    PtrT pair_lane, uint32_t kt_stride, uint32_t lane_high, bool nmajor, uint32_t (&words)[3]) {
    if (nmajor) {
        words[0] = pair_lane[0];
        words[1] = pair_lane[32];
        words[2] = pair_lane[64];
    } else {
        const uint32_t middle = 32u + lane_high * (kt_stride - 48u);
        const uint32_t last = kt_stride + 16u;
        words[0] = pair_lane[0];
        words[1] = pair_lane[middle];
        words[2] = pair_lane[last];
    }
}

#endif

#undef SHELF_MUL24_HD

}
