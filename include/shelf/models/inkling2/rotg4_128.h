#pragma once

#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::inkling2::rotg4_128 {

inline constexpr uint32_t kSaltKQ = 11u;
inline constexpr uint32_t kSaltVO = 29u;
inline constexpr uint32_t kCodeU16PerHead = 32u;
inline constexpr uint32_t kScaleU16PerHead = 4u;
inline constexpr float kInvSqrt128 = 0.08838834764831844f;
inline constexpr float kInv55 = 1.0f / 5.5f;
inline constexpr float kMidRiseMax = 15.0f / 5.5f;

__device__ __forceinline__ float sign_of(uint32_t index, uint32_t salt) {
    uint32_t x = index * 2654435761u + salt * 40503u + 12345u;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return (x & 1u) != 0u ? -1.0f : 1.0f;
}

__device__ __forceinline__ float g4_level(uint32_t code) {
    constexpr float kG4[16] = {
        -2.7325895f, -2.0690172f, -1.6180464f, -1.2562312f,
        -0.9423404f, -0.6567591f, -0.3880483f, -0.1283950f,
         0.1283950f,  0.3880483f,  0.6567591f,  0.9423404f,
         1.2562312f,  1.6180464f,  2.0690172f,  2.7325895f,
    };
    return kG4[code & 15u];
}

__device__ __forceinline__ void fill_g4_lut(float* dst, uint32_t tid) {
    if (tid < 16u) {
        dst[tid] = g4_level(tid);
    }
}

__device__ __forceinline__ uint32_t nearest_g4(float u) {
    const float a = fabsf(u);
    const uint32_t pos =
        static_cast<uint32_t>(a > 0.2582216f) +
        static_cast<uint32_t>(a > 0.5224037f) +
        static_cast<uint32_t>(a > 0.7995498f) +
        static_cast<uint32_t>(a > 1.0992858f) +
        static_cast<uint32_t>(a > 1.4371388f) +
        static_cast<uint32_t>(a > 1.8435318f) +
        static_cast<uint32_t>(a > 2.4008034f);
    return (u < 0.0f) ? (7u - pos) : (8u + pos);
}

__device__ __forceinline__ uint32_t nearest_m4(float z_odd) {
    const int idx = static_cast<int>(lrintf((z_odd + 15.0f) * 0.5f));
    return static_cast<uint32_t>(idx < 0 ? 0 : (idx > 15 ? 15 : idx));
}

__device__ __forceinline__ float sub8_sum(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    return v;
}

__device__ __forceinline__ float sub8_max(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    return v;
}

__device__ __forceinline__ float groups4_sum(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
    return v;
}

__device__ __forceinline__ void rotate_forward_warp(float (&v)[4], uint32_t lane, uint32_t salt) {
    const uint32_t base = lane * 4u;
    v[0] *= sign_of(base + 0u, salt);
    v[1] *= sign_of(base + 1u, salt);
    v[2] *= sign_of(base + 2u, salt);
    v[3] *= sign_of(base + 3u, salt);
    ::shelf::kernel::exl3_detail::fwht128(v[0], v[1], v[2], v[3], lane);
    v[0] *= kInvSqrt128;
    v[1] *= kInvSqrt128;
    v[2] *= kInvSqrt128;
    v[3] *= kInvSqrt128;
}

__device__ __forceinline__ void rotate_inverse_warp(float (&v)[4], uint32_t lane, uint32_t salt) {
    ::shelf::kernel::exl3_detail::fwht128(v[0], v[1], v[2], v[3], lane);
    const uint32_t base = lane * 4u;
    v[0] *= kInvSqrt128 * sign_of(base + 0u, salt);
    v[1] *= kInvSqrt128 * sign_of(base + 1u, salt);
    v[2] *= kInvSqrt128 * sign_of(base + 2u, salt);
    v[3] *= kInvSqrt128 * sign_of(base + 3u, salt);
}

__device__ __forceinline__ void encode_warp(
    float (&x)[4],
    uint32_t lane,
    uint32_t salt,
    uint16_t* codes_head,
    uint16_t* scales_head) {
    rotate_forward_warp(x, lane, salt);

    const uint32_t g = lane >> 3u;
    float sq = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
    const float rms_g = sqrtf(sub8_sum(sq) * (1.0f / 32.0f) + 1e-12f);
    const float amax_g = sub8_max(amax);

    constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};
    float best_s0 = rms_g;
    float best_score0 = -1.0f;
    if (amax_g > 0.0f) {
#pragma unroll
        for (int ci = 0; ci < 4; ++ci) {
            const float s0 = kGaussCands[ci] * rms_g;
            const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
            float xc = 0.0f;
            float cc = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t code = nearest_g4(x[j] * inv_s);
                const float q = g4_level(code);
                xc += x[j] * q;
                cc += q * q;
            }
            xc = sub8_sum(xc);
            cc = sub8_sum(cc);
            const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
            const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
            if (score > best_score0) {
                best_score0 = score;
                best_s0 = s1;
            }
        }
    } else {
        best_s0 = 0.0f;
    }
    const __half h0 = __float2half(fminf(fmaxf(best_s0, 0.0f), 65504.0f));
    const float s0_q = __half2float(h0);
    const float inv_s0 = s0_q > 0.0f ? (1.0f / s0_q) : 0.0f;
    uint32_t c0[4];
    float mse0 = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t code = nearest_g4(x[j] * inv_s0);
        c0[j] = code;
        const float df = x[j] - s0_q * g4_level(code);
        mse0 += df * df;
    }
    const float e0 = groups4_sum(sub8_sum(mse0));

    constexpr float kMidCands[2] = {0.92f, 1.02f};
    float best_s1 = amax_g / kMidRiseMax;
    float best_score1 = -1.0f;
    if (amax_g > 0.0f) {
#pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            const float sm0 = kMidCands[ci] * (amax_g / kMidRiseMax);
            const float inv_odd = sm0 > 1e-12f ? (5.5f / sm0) : 0.0f;
            float xc = 0.0f;
            float cc = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t code = nearest_m4(x[j] * inv_odd);
                const float odd = static_cast<float>(static_cast<int>(code) * 2 - 15);
                xc += x[j] * odd;
                cc += odd * odd;
            }
            xc = sub8_sum(xc);
            cc = sub8_sum(cc);
            const float sm1 = (cc > 0.0f && xc > 0.0f) ? ((xc * 5.5f) / cc) : sm0;
            const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
            if (score > best_score1) {
                best_score1 = score;
                best_s1 = sm1;
            }
        }
    } else {
        best_s1 = 0.0f;
    }
    const __half h1 = __float2half(fminf(fmaxf(best_s1, 0.0f), 65504.0f));
    const float s1_q = __half2float(h1);
    const float inv_odd_q = s1_q > 1e-12f ? (5.5f / s1_q) : 0.0f;
    uint32_t c1[4];
    float mse1 = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t code = nearest_m4(x[j] * inv_odd_q);
        c1[j] = code;
        const float odd = static_cast<float>(static_cast<int>(code) * 2 - 15);
        const float df = x[j] - s1_q * (odd * kInv55);
        mse1 += df * df;
    }
    const float e1 = groups4_sum(sub8_sum(mse1));

    const bool use_midrise = (e1 < e0);
    const uint32_t p0 = use_midrise ? c1[0] : c0[0];
    const uint32_t p1 = use_midrise ? c1[1] : c0[1];
    const uint32_t p2 = use_midrise ? c1[2] : c0[2];
    const uint32_t p3 = use_midrise ? c1[3] : c0[3];
    codes_head[lane] = static_cast<uint16_t>(p0 | (p1 << 4u) | (p2 << 8u) | (p3 << 12u));

    if ((lane & 7u) == 0u) {
        uint16_t sb = static_cast<uint16_t>(__half_as_ushort(use_midrise ? h1 : h0) & 0x7FFFu);
        if (g == 0u && use_midrise) sb |= 0x8000u;
        scales_head[g] = sb;
    }
}

__device__ __forceinline__ void decode4_with_lut(
    uint16_t packed,
    uint2 hdr_u2,
    uint32_t g,
    const float* g4_lut,
    float (&out)[4]) {
    const uint32_t mode = (hdr_u2.x >> 15u) & 1u;
    const uint32_t word = (g < 2u) ? hdr_u2.x : hdr_u2.y;
    const uint16_t sbits = static_cast<uint16_t>(((g & 1u) != 0u ? (word >> 16u) : word) & 0x7FFFu);
    const float sc = __half2float(__ushort_as_half(sbits));
    const uint32_t c0 = packed & 15u;
    const uint32_t c1 = (packed >> 4u) & 15u;
    const uint32_t c2 = (packed >> 8u) & 15u;
    const uint32_t c3 = (packed >> 12u) & 15u;
    if (mode != 0u) {
        const float eff = sc * kInv55;
        const float eff2 = eff * 2.0f;
        const float neg15 = eff * -15.0f;
        out[0] = fmaf(static_cast<float>(c0), eff2, neg15);
        out[1] = fmaf(static_cast<float>(c1), eff2, neg15);
        out[2] = fmaf(static_cast<float>(c2), eff2, neg15);
        out[3] = fmaf(static_cast<float>(c3), eff2, neg15);
    } else {
        out[0] = g4_lut[c0] * sc;
        out[1] = g4_lut[c1] * sc;
        out[2] = g4_lut[c2] * sc;
        out[3] = g4_lut[c3] * sc;
    }
}

}
