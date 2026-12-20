#pragma once

#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel::detail::rotg4 {

template <uint32_t kBits>
__device__ __forceinline__ void encode_rotg4_warp(
    const float (&x)[8],
    uint32_t lane,
    uint8_t* slot_ptr) {
    const uint32_t g = lane >> 2u;

    float sq = 0.0f;
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        sq += x[j] * x[j];
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float rms_g = sqrtf(sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
    const float amax_g = sub4_max(amax);

    uint32_t final_c[8];
    uint32_t final_rg = 0u;
    uint16_t final_h16 = 0u;
    uint32_t final_mode = 0u;

    constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};

    if constexpr (kBits == 5u) {
        float best_s = rms_g;
        float best_score = -1.0f;
        if (amax_g > 0.0f) {
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float s0 = kGaussCands[ci] * rms_g;
                const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                float xc = 0.0f;
                float cc = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t code = nearest_g5(x[j] * inv_s);
                    const float q = kG5F32[code];
                    xc += x[j] * q;
                    cc += q * q;
                }
                xc = sub4_sum(xc);
                cc = sub4_sum(cc);
                const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                if (score > best_score) {
                    best_score = score;
                    best_s = s1;
                }
            }
        } else {
            best_s = 0.0f;
        }

        const float s_vec = groups_max(best_s);
        const __half h_vec = __float2half(fminf(s_vec, 65504.0f));
        const float s_vec_q = __half2float(h_vec);
        if (s_vec_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s / s_vec_q)));
            final_rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg = s_vec_q * (static_cast<float>(final_rg) * kInv63);
        const float inv_sq = 1.0f / fmaxf(s_qg, 1e-12f);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            final_c[j] = nearest_g5(x[j] * inv_sq);
        }
        final_h16 = static_cast<uint16_t>(__half_as_ushort(h_vec) & 0x7FFFu);
        final_mode = 0u;
    } else {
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
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t code = nearest_g4(x[j] * inv_s);
                    const float q = kG4F32[code];
                    xc += x[j] * q;
                    cc += q * q;
                }
                xc = sub4_sum(xc);
                cc = sub4_sum(cc);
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
        const float s_vec0 = groups_max(best_s0);
        const __half h_vec0 = __float2half(fminf(s_vec0, 65504.0f));
        const float s_vec0_q = __half2float(h_vec0);
        uint32_t rg0 = 0u;
        if (s_vec0_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s0 / s_vec0_q)));
            rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg0 = s_vec0_q * (static_cast<float>(rg0) * kInv63);
        const float inv_sq0 = 1.0f / fmaxf(s_qg0, 1e-12f);
        uint32_t c0[8];
        float mse0 = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t code = nearest_g4(x[j] * inv_sq0);
            c0[j] = code;
            const float diff = x[j] - s_qg0 * kG4F32[code];
            mse0 += diff * diff;
        }
        const float e0 = groups_sum(sub4_sum(mse0));

        constexpr float kMidCands[2] = {0.92f, 1.02f};
        float best_s1 = amax_g / kMidRiseMaxF32;
        float best_score1 = -1.0f;
        if (amax_g > 0.0f) {
#pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                const float sm0 = kMidCands[ci] * (amax_g / kMidRiseMaxF32);
                const float inv_odd = sm0 > 1e-12f ? (5.5f / sm0) : 0.0f;
                float xc = 0.0f;
                float cc = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const uint32_t code = nearest_m4(x[j] * inv_odd);
                    const float odd = static_cast<float>(static_cast<int>(code) * 2 - 15);
                    xc += x[j] * odd;
                    cc += odd * odd;
                }
                xc = sub4_sum(xc);
                cc = sub4_sum(cc);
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
        const float s_vec1 = groups_max(best_s1);
        const __half h_vec1 = __float2half(fminf(s_vec1, 65504.0f));
        const float s_vec1_q = __half2float(h_vec1);
        uint32_t rg1 = 0u;
        if (s_vec1_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s1 / s_vec1_q)));
            rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg1 = s_vec1_q * (static_cast<float>(rg1) * kInv63);
        const float inv_odd_q = s_qg1 > 1e-12f ? (5.5f / s_qg1) : 0.0f;
        uint32_t c1[8];
        float mse1 = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t code = nearest_m4(x[j] * inv_odd_q);
            c1[j] = code;
            const float odd = static_cast<float>(static_cast<int>(code) * 2 - 15);
            const float diff = x[j] - s_qg1 * (odd * kInv55);
            mse1 += diff * diff;
        }
        const float e1 = groups_sum(sub4_sum(mse1));

        const bool use_midrise = (e1 < e0);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            final_c[j] = use_midrise ? c1[j] : c0[j];
        }
        final_rg = use_midrise ? rg1 : rg0;
        final_h16 = static_cast<uint16_t>(
            __half_as_ushort(use_midrise ? h_vec1 : h_vec0) & 0x7FFFu);
        final_mode = use_midrise ? 1u : 0u;
    }

    uint32_t packed4 = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        packed4 |= (final_c[j] & 0xFu) << (j * 4u);
    }
    reinterpret_cast<uint32_t*>(slot_ptr)[lane] = packed4;

    if constexpr (kBits == 5u) {
        uint32_t msb8 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            msb8 |= ((final_c[j] >> 4u) & 1u) << j;
        }
        const uint32_t sub = lane & 3u;
        uint32_t msb_word = msb8 << (sub * 8u);
        msb_word |= __shfl_xor(msb_word, 1, 32);
        msb_word |= __shfl_xor(msb_word, 2, 32);
        if (sub == 0u) {
            reinterpret_cast<uint32_t*>(slot_ptr + 128u)[g] = msb_word;
        }
    }

    const uint64_t r_contrib =
        ((lane & 3u) == 0u) ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u))
                            : 0ull;
    uint32_t r_lo = static_cast<uint32_t>(r_contrib & 0xFFFFFFFFull);
    uint32_t r_hi = static_cast<uint32_t>(r_contrib >> 32u);
    r_lo |= __shfl_xor(r_lo, 4, 32);
    r_lo |= __shfl_xor(r_lo, 8, 32);
    r_lo |= __shfl_xor(r_lo, 16, 32);
    r_hi |= __shfl_xor(r_hi, 4, 32);
    r_hi |= __shfl_xor(r_hi, 8, 32);
    r_hi |= __shfl_xor(r_hi, 16, 32);

    if (lane == 0u) {
        const uint64_t r_all =
            static_cast<uint64_t>(r_lo) | (static_cast<uint64_t>(r_hi) << 32u);
        const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                             (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                             (r_all << 16u);
        constexpr uint32_t kSlotBytes = (kBits == 5u) ? 168u : 136u;
        store_rotg4_hdr(slot_ptr, kSlotBytes, hdr);
    }
}

template <uint32_t kBits>
__device__ __forceinline__ void encode_rotg4_128_warp(
    const float (&x)[4],
    uint32_t lane,
    uint8_t* slot_ptr) {
    const uint32_t g = lane >> 3u;
    const uint32_t sub = lane & 7u;

    float sq = 0.0f;
    float amax = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        sq += x[j] * x[j];
        amax = fmaxf(amax, fabsf(x[j]));
    }
    const float rms_g = sqrtf(sub8_sum(sq) * (1.0f / 32.0f) + 1e-12f);
    const float amax_g = sub8_max(amax);

    uint32_t final_c[4];
    uint32_t final_rg = 0u;
    uint16_t final_h16 = 0u;
    uint32_t final_mode = 0u;

    constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};

    if constexpr (kBits == 5u) {
        float best_s = rms_g;
        float best_score = -1.0f;
        if (amax_g > 0.0f) {
#pragma unroll
            for (int ci = 0; ci < 4; ++ci) {
                const float s0 = kGaussCands[ci] * rms_g;
                const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                float xc = 0.0f;
                float cc = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t code = nearest_g5(x[j] * inv_s);
                    const float q = kG5F32[code];
                    xc += x[j] * q;
                    cc += q * q;
                }
                xc = sub8_sum(xc);
                cc = sub8_sum(cc);
                const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                const float score = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                if (score > best_score) {
                    best_score = score;
                    best_s = s1;
                }
            }
        } else {
            best_s = 0.0f;
        }

        const float s_vec = groups4_max(best_s);
        const __half h_vec = __float2half(fminf(s_vec, 65504.0f));
        const float s_vec_q = __half2float(h_vec);
        if (s_vec_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s / s_vec_q)));
            final_rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg = s_vec_q * (static_cast<float>(final_rg) * kInv63);
        const float inv_sq = 1.0f / fmaxf(s_qg, 1e-12f);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            final_c[j] = nearest_g5(x[j] * inv_sq);
        }
        final_h16 = static_cast<uint16_t>(__half_as_ushort(h_vec) & 0x7FFFu);
        final_mode = 0u;
    } else {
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
                    const float q = kG4F32[code];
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
        const float s_vec0 = groups4_max(best_s0);
        const __half h_vec0 = __float2half(fminf(s_vec0, 65504.0f));
        const float s_vec0_q = __half2float(h_vec0);
        uint32_t rg0 = 0u;
        if (s_vec0_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s0 / s_vec0_q)));
            rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg0 = s_vec0_q * (static_cast<float>(rg0) * kInv63);
        const float inv_sq0 = 1.0f / fmaxf(s_qg0, 1e-12f);
        uint32_t c0[4];
        float mse0 = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t code = nearest_g4(x[j] * inv_sq0);
            c0[j] = code;
            const float diff = x[j] - s_qg0 * kG4F32[code];
            mse0 += diff * diff;
        }
        const float e0 = groups4_sum(sub8_sum(mse0));

        constexpr float kMidCands[2] = {0.92f, 1.02f};
        float best_s1 = amax_g / kMidRiseMaxF32;
        float best_score1 = -1.0f;
        if (amax_g > 0.0f) {
#pragma unroll
            for (int ci = 0; ci < 2; ++ci) {
                const float sm0 = kMidCands[ci] * (amax_g / kMidRiseMaxF32);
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
        const float s_vec1 = groups4_max(best_s1);
        const __half h_vec1 = __float2half(fminf(s_vec1, 65504.0f));
        const float s_vec1_q = __half2float(h_vec1);
        uint32_t rg1 = 0u;
        if (s_vec1_q > 0.0f) {
            const int r = static_cast<int>(lrintf(63.0f * (best_s1 / s_vec1_q)));
            rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
        }
        const float s_qg1 = s_vec1_q * (static_cast<float>(rg1) * kInv63);
        const float inv_odd_q = s_qg1 > 1e-12f ? (5.5f / s_qg1) : 0.0f;
        uint32_t c1[4];
        float mse1 = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t code = nearest_m4(x[j] * inv_odd_q);
            c1[j] = code;
            const float odd = static_cast<float>(static_cast<int>(code) * 2 - 15);
            const float diff = x[j] - s_qg1 * (odd * kInv55);
            mse1 += diff * diff;
        }
        const float e1 = groups4_sum(sub8_sum(mse1));

        const bool use_midrise = (e1 < e0);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            final_c[j] = use_midrise ? c1[j] : c0[j];
        }
        final_rg = use_midrise ? rg1 : rg0;
        final_h16 = static_cast<uint16_t>(
            __half_as_ushort(use_midrise ? h_vec1 : h_vec0) & 0x7FFFu);
        final_mode = use_midrise ? 1u : 0u;
    }

    uint16_t packed2 = 0u;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        packed2 |= static_cast<uint16_t>((final_c[j] & 0xFu) << (j * 4u));
    }
    reinterpret_cast<uint16_t*>(slot_ptr)[lane] = packed2;

    if constexpr (kBits == 5u) {
        uint32_t msb4 = 0u;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            msb4 |= ((final_c[j] >> 4u) & 1u) << j;
        }
        uint32_t msb_word = msb4 << (sub * 4u);
        msb_word |= __shfl_xor(msb_word, 1, 32);
        msb_word |= __shfl_xor(msb_word, 2, 32);
        msb_word |= __shfl_xor(msb_word, 4, 32);
        if (sub == 0u) {
            reinterpret_cast<uint32_t*>(slot_ptr + 64u)[g] = msb_word;
        }
    }

    uint32_t r_lo = (sub == 0u) ? ((final_rg & 0x3Fu) << (g * 6u)) : 0u;
    r_lo |= __shfl_xor(r_lo, 8, 32);
    r_lo |= __shfl_xor(r_lo, 16, 32);

    if (lane == 0u) {
        const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                             (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                             (static_cast<uint64_t>(r_lo) << 16u);
        constexpr uint32_t kSlotBytes = (kBits == 5u) ? 88u : 72u;
        store_rotg4_hdr(slot_ptr, kSlotBytes, hdr);
    }
}

}
