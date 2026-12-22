#pragma once

#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::muse_glimmer::detail {

using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ std::uint32_t load_nt_u32(const std::uint32_t* p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ std::int32_t signed_dot4(std::int32_t w, std::int32_t c, std::int32_t acc) {
#if defined(__GFX10__)
    return __builtin_amdgcn_sdot4(w, c, acc, false);
#else
    return __builtin_amdgcn_sudot4(true, w, true, c, acc, false);
#endif
}

__device__ __forceinline__ std::uint32_t decode_state_b3_bias(std::uint32_t state, std::uint32_t bias_c) {
    return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x40404040u, bias_c, false);
}

__device__ __forceinline__ std::int32_t pack4_b3_signed(
    std::uint32_t s0, std::uint32_t s1, std::uint32_t s2, std::uint32_t s3, std::uint32_t bias_c) {
    const std::uint32_t p01 = __builtin_amdgcn_perm(
        decode_state_b3_bias(s1, bias_c), decode_state_b3_bias(s0, bias_c), 0x0c0c0501u);
    const std::uint32_t p23 = __builtin_amdgcn_perm(
        decode_state_b3_bias(s3, bias_c), decode_state_b3_bias(s2, bias_c), 0x0c0c0501u);
    return static_cast<std::int32_t>(p01 | (p23 << 16u));
}

__device__ __forceinline__ int32x2_t decode_tile_rate8(
    std::uint32_t w1, std::uint32_t prev_lane, std::uint32_t bias_c) {
    const std::uint32_t w0 = __shfl(w1, prev_lane);
    const std::uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
    int32x2_t a;
    a[0] = pack4_b3_signed(
        __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
        __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
        u_hi & 0xFFFFu,
        w1 >> 16u, bias_c);
    a[1] = pack4_b3_signed(
        __builtin_amdgcn_ubfe(w1, 12u, 16u),
        __builtin_amdgcn_ubfe(w1, 8u, 16u),
        __builtin_amdgcn_ubfe(w1, 4u, 16u),
        w1 & 0xFFFFu, bias_c);
    return a;
}

__device__ __forceinline__ void load4_rate10_nmajor(
    const std::uint32_t* quad_lane, std::uint32_t (&words)[5]) {
    words[0] = load_nt_u32(quad_lane + 0u);
    words[1] = load_nt_u32(quad_lane + 32u);
    words[2] = load_nt_u32(quad_lane + 64u);
    words[3] = load_nt_u32(quad_lane + 96u);
    words[4] = load_nt_u32(quad_lane + 128u);
}

__device__ __forceinline__ void load2_rate12_nmajor(
    const std::uint32_t* pair_lane, std::uint32_t (&words)[3]) {
    words[0] = load_nt_u32(pair_lane + 0u);
    words[1] = load_nt_u32(pair_lane + 32u);
    words[2] = load_nt_u32(pair_lane + 64u);
}

template <std::uint32_t kBits>
__device__ __forceinline__ float exl3_sdot4_wave_b1(
    const std::uint32_t* trellis,
    const std::uint32_t* q_codes_u32,
    const float* q_scales,
    std::uint32_t k,
    std::uint32_t nt,
    std::uint32_t kc0,
    std::uint32_t kc1,
    std::uint32_t lane) {
    if (kc0 >= kc1) return 0.0f;
    constexpr std::uint32_t kWords = 8u * kBits;
    const std::uint32_t k_tiles = k >> 4u;
    const std::uint32_t lane_high = lane >> 4u;
    const std::uint64_t base_tile =
        static_cast<std::uint64_t>(nt) * k_tiles + static_cast<std::uint64_t>(kc0) * 8u;
    const std::uint32_t* wp = trellis + base_tile * kWords + lane;
    float acc = 0.0f;

    if constexpr (kBits == 4u) {
        std::uint32_t bias_c = 0x80C0u;
        asm("" : "+v"(bias_c));
        const std::uint32_t prev_lane = (lane + 31u) & 31u;
        std::uint32_t cur[4];
        std::uint32_t nxt[4];
        #pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) cur[i] = load_nt_u32(wp + i * 32u);
        wp += 128u;
        for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
            const std::uint32_t qw = q_codes_u32[kc * 32u + lane];
            const float sc = q_scales[kc];
            std::int32_t acci = 0;
            #pragma clang loop unroll(disable)
            for (std::uint32_t kh = 0u; kh < 2u; ++kh) {
                const bool has_next = (kh == 0u) || (kc + 1u < kc1);
                if (has_next) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) nxt[i] = load_nt_u32(wp + i * 32u);
                    wp += 128u;
                }
                const std::uint32_t kh_lane = kh * 16u + lane_high * 2u;
                #pragma unroll
                for (std::uint32_t ks = 0u; ks < 4u; ++ks) {
                    const int32x2_t a = decode_tile_rate8(cur[ks], prev_lane, bias_c);
                    const std::uint32_t b0 = __shfl(qw, kh_lane + ks * 4u);
                    const std::uint32_t b1 = __shfl(qw, kh_lane + ks * 4u + 1u);
                    acci = signed_dot4(a[0], static_cast<std::int32_t>(b0), acci);
                    acci = signed_dot4(a[1], static_cast<std::int32_t>(b1), acci);
                }
                if (has_next) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) cur[i] = nxt[i];
                }
            }
            acci += __shfl_xor(acci, 16u);
            acc += static_cast<float>(acci) * sc;
        }
    } else if constexpr (kBits == 5u) {
        using namespace shelf::kernel::exl3_detail::mul24;
        std::uint32_t cur[5];
        std::uint32_t nxt[5];
        load4_rate10_nmajor(wp, cur);
        for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
            const std::uint32_t qw = q_codes_u32[kc * 32u + lane];
            const float sc = q_scales[kc];
            std::int32_t acci = 0;
            #pragma clang loop unroll(disable)
            for (std::uint32_t kq = 0u; kq < 2u; ++kq) {
                const bool has_next = (kq == 0u) || (kc + 1u < kc1);
                if (has_next) {
                    wp += 160u;
                    load4_rate10_nmajor(wp, nxt);
                }
                const std::uint32_t kh_lane = kq * 16u + lane_high * 2u;
                {
                    const int32x2_t a = fast_decode_tile_rate10<0u, true>(cur[0], cur[1], lane);
                    acci = signed_dot4(a[0], static_cast<std::int32_t>(__shfl(qw, kh_lane + 0u)), acci);
                    acci = signed_dot4(a[1], static_cast<std::int32_t>(__shfl(qw, kh_lane + 1u)), acci);
                }
                {
                    const int32x2_t a = fast_decode_tile_rate10<1u, true>(cur[1], cur[2], lane);
                    acci = signed_dot4(a[0], static_cast<std::int32_t>(__shfl(qw, kh_lane + 4u)), acci);
                    acci = signed_dot4(a[1], static_cast<std::int32_t>(__shfl(qw, kh_lane + 5u)), acci);
                }
                {
                    const int32x2_t a = fast_decode_tile_rate10<2u, true>(cur[2], cur[3], lane);
                    acci = signed_dot4(a[0], static_cast<std::int32_t>(__shfl(qw, kh_lane + 8u)), acci);
                    acci = signed_dot4(a[1], static_cast<std::int32_t>(__shfl(qw, kh_lane + 9u)), acci);
                }
                {
                    const int32x2_t a = fast_decode_tile_rate10<3u, true>(cur[3], cur[4], lane);
                    acci = signed_dot4(a[0], static_cast<std::int32_t>(__shfl(qw, kh_lane + 12u)), acci);
                    acci = signed_dot4(a[1], static_cast<std::int32_t>(__shfl(qw, kh_lane + 13u)), acci);
                }
                if (has_next) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 5u; ++i) cur[i] = nxt[i];
                }
            }
            acci += __shfl_xor(acci, 16u);
            acc += static_cast<float>(acci) * sc;
        }
    } else if constexpr (kBits == 6u) {
        using namespace shelf::kernel::exl3_detail::mul24;
        std::uint32_t cur[3];
        std::uint32_t nxt[3];
        load2_rate12_nmajor(wp, cur);
        for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
            const std::uint32_t qw = q_codes_u32[kc * 32u + lane];
            const float sc = q_scales[kc];
            std::int32_t acci = 0;
            #pragma clang loop unroll(disable)
            for (std::uint32_t kp = 0u; kp < 4u; ++kp) {
                const bool has_next = (kp < 3u) || (kc + 1u < kc1);
                if (has_next) {
                    wp += 96u;
                    load2_rate12_nmajor(wp, nxt);
                }
                const std::uint32_t kh_lane = kp * 8u + lane_high * 2u;
                {
                    const int32x2_t a = fast_decode_tile_rate12<false, true>(cur[0], cur[1], lane);
                    acci = signed_dot4(a[0], static_cast<std::int32_t>(__shfl(qw, kh_lane + 0u)), acci);
                    acci = signed_dot4(a[1], static_cast<std::int32_t>(__shfl(qw, kh_lane + 1u)), acci);
                }
                {
                    const int32x2_t a = fast_decode_tile_rate12<true, true>(cur[1], cur[2], lane);
                    acci = signed_dot4(a[0], static_cast<std::int32_t>(__shfl(qw, kh_lane + 4u)), acci);
                    acci = signed_dot4(a[1], static_cast<std::int32_t>(__shfl(qw, kh_lane + 5u)), acci);
                }
                if (has_next) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 3u; ++i) cur[i] = nxt[i];
                }
            }
            acci += __shfl_xor(acci, 16u);
            acc += static_cast<float>(acci) * sc;
        }
    }
    return acc * shelf::quantization::exl3::kExl3Int8GridStep;
}

template <std::uint32_t kBits, std::uint32_t kM>
__device__ __forceinline__ void exl3_sdot4_wave_bm(
    const std::uint32_t* trellis,
    const std::uint32_t* q_codes_u32,
    const float* q_scales,
    std::uint32_t code_row_stride_u32,
    std::uint32_t scale_row_stride,
    std::uint32_t active_m,
    std::uint32_t k,
    std::uint32_t nt,
    std::uint32_t kc0,
    std::uint32_t kc1,
    std::uint32_t lane,
    float (&out_m)[kM]) {
    #pragma unroll
    for (std::uint32_t m = 0u; m < kM; ++m) out_m[m] = 0.0f;
    if (kc0 >= kc1) return;
    constexpr std::uint32_t kWords = 8u * kBits;
    const std::uint32_t k_tiles = k >> 4u;
    const std::uint32_t lane_high = lane >> 4u;
    const std::uint64_t base_tile =
        static_cast<std::uint64_t>(nt) * k_tiles + static_cast<std::uint64_t>(kc0) * 8u;
    const std::uint32_t* wp = trellis + base_tile * kWords + lane;

    if constexpr (kBits == 4u) {
        std::uint32_t bias_c = 0x80C0u;
        asm("" : "+v"(bias_c));
        const std::uint32_t prev_lane = (lane + 31u) & 31u;
        std::uint32_t cur[4];
        std::uint32_t nxt[4];
        #pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) cur[i] = load_nt_u32(wp + i * 32u);
        wp += 128u;
        for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
            std::uint32_t qw[kM];
            std::int32_t acci[kM];
            #pragma unroll
            for (std::uint32_t m = 0u; m < kM; ++m) {
                qw[m] = (m < active_m) ? q_codes_u32[static_cast<std::size_t>(m) * code_row_stride_u32 + kc * 32u + lane] : 0u;
                acci[m] = 0;
            }
            #pragma clang loop unroll(disable)
            for (std::uint32_t kh = 0u; kh < 2u; ++kh) {
                const bool has_next = (kh == 0u) || (kc + 1u < kc1);
                if (has_next) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) nxt[i] = load_nt_u32(wp + i * 32u);
                    wp += 128u;
                }
                const std::uint32_t kh_lane = kh * 16u + lane_high * 2u;
                #pragma unroll
                for (std::uint32_t ks = 0u; ks < 4u; ++ks) {
                    const int32x2_t a = decode_tile_rate8(cur[ks], prev_lane, bias_c);
                    const std::uint32_t sl0 = kh_lane + ks * 4u;
                    #pragma unroll
                    for (std::uint32_t m = 0u; m < kM; ++m) {
                        const std::uint32_t b0 = __shfl(qw[m], sl0);
                        const std::uint32_t b1 = __shfl(qw[m], sl0 + 1u);
                        acci[m] = signed_dot4(a[0], static_cast<std::int32_t>(b0), acci[m]);
                        acci[m] = signed_dot4(a[1], static_cast<std::int32_t>(b1), acci[m]);
                    }
                }
                if (has_next) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 4u; ++i) cur[i] = nxt[i];
                }
            }
            #pragma unroll
            for (std::uint32_t m = 0u; m < kM; ++m) {
                if (m < active_m) {
                    acci[m] += __shfl_xor(acci[m], 16u);
                    out_m[m] += static_cast<float>(acci[m]) * q_scales[static_cast<std::size_t>(m) * scale_row_stride + kc];
                }
            }
        }
    } else if constexpr (kBits == 5u) {
        using namespace shelf::kernel::exl3_detail::mul24;
        std::uint32_t cur[5];
        std::uint32_t nxt[5];
        load4_rate10_nmajor(wp, cur);
        for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
            std::uint32_t qw[kM];
            std::int32_t acci[kM];
            #pragma unroll
            for (std::uint32_t m = 0u; m < kM; ++m) {
                qw[m] = (m < active_m) ? q_codes_u32[static_cast<std::size_t>(m) * code_row_stride_u32 + kc * 32u + lane] : 0u;
                acci[m] = 0;
            }
            #pragma clang loop unroll(disable)
            for (std::uint32_t kq = 0u; kq < 2u; ++kq) {
                const bool has_next = (kq == 0u) || (kc + 1u < kc1);
                if (has_next) {
                    wp += 160u;
                    load4_rate10_nmajor(wp, nxt);
                }
                const std::uint32_t kh_lane = kq * 16u + lane_high * 2u;
                auto apply_tile = [&](const int32x2_t a, std::uint32_t sl0) {
                    #pragma unroll
                    for (std::uint32_t m = 0u; m < kM; ++m) {
                        const std::uint32_t b0 = __shfl(qw[m], sl0);
                        const std::uint32_t b1 = __shfl(qw[m], sl0 + 1u);
                        acci[m] = signed_dot4(a[0], static_cast<std::int32_t>(b0), acci[m]);
                        acci[m] = signed_dot4(a[1], static_cast<std::int32_t>(b1), acci[m]);
                    }
                };
                apply_tile(fast_decode_tile_rate10<0u, true>(cur[0], cur[1], lane), kh_lane + 0u);
                apply_tile(fast_decode_tile_rate10<1u, true>(cur[1], cur[2], lane), kh_lane + 4u);
                apply_tile(fast_decode_tile_rate10<2u, true>(cur[2], cur[3], lane), kh_lane + 8u);
                apply_tile(fast_decode_tile_rate10<3u, true>(cur[3], cur[4], lane), kh_lane + 12u);
                if (has_next) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 5u; ++i) cur[i] = nxt[i];
                }
            }
            #pragma unroll
            for (std::uint32_t m = 0u; m < kM; ++m) {
                if (m < active_m) {
                    acci[m] += __shfl_xor(acci[m], 16u);
                    out_m[m] += static_cast<float>(acci[m]) * q_scales[static_cast<std::size_t>(m) * scale_row_stride + kc];
                }
            }
        }
    }
    const float gs = shelf::quantization::exl3::kExl3Int8GridStep;
    #pragma unroll
    for (std::uint32_t m = 0u; m < kM; ++m) out_m[m] *= gs;
}

template <std::uint32_t kBits, std::uint32_t kRowCap, std::uint32_t kRowStride = kRowCap>
__device__ __forceinline__ void exl3_wmma_wave_packed(
    const std::uint32_t* trellis,
    const std::int8_t* codes_packed,
    const float* scales_packed,
    float* out_buf,
    std::uint32_t out_row_stride,
    std::uint32_t out_col_base,
    std::uint32_t rows,
    std::uint32_t k,
    std::uint32_t nt,
    std::uint32_t kc0,
    std::uint32_t kc1,
    std::uint32_t lane) {
    static_assert(kRowCap == 8u || kRowCap == 16u);
    static_assert(kRowStride >= kRowCap);
    constexpr std::uint32_t kWords = 8u * kBits;
    constexpr std::size_t kCodeGroupStride = static_cast<std::size_t>(kRowStride) * 128u;
    constexpr std::size_t kScaleGroupStride = static_cast<std::size_t>(kRowStride);
    constexpr bool kM8 = (kRowCap == 8u);
    const std::uint32_t k_tiles = k >> 4u;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;
    const std::uint32_t m_base = kM8 ? 0u : (half * 8u);
    const bool a_ok = col < rows;
    const std::int8_t* arow_base = kM8
        ? (codes_packed + static_cast<std::size_t>(a_ok ? col : 0u) * 128u + half * 8u)
        : (codes_packed + static_cast<std::size_t>(half) * (static_cast<std::size_t>(kRowStride) * 8u) +
           static_cast<std::size_t>(a_ok ? col : 0u) * 8u);
    const std::uint64_t base_tile =
        static_cast<std::uint64_t>(nt) * k_tiles + static_cast<std::uint64_t>(kc0) * 8u;
    const std::uint32_t* wp = trellis + base_tile * kWords + lane;

    float accf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (kc0 < kc1) {
        auto load_a = [&](std::uint32_t kc, std::uint32_t s) -> int32x2_t {
            constexpr std::size_t kSubStride = kM8 ? 16u : (static_cast<std::size_t>(kRowStride) * 16u);
            int32x2_t v = *reinterpret_cast<const int32x2_t*>(
                arow_base + static_cast<std::size_t>(kc) * kCodeGroupStride + static_cast<std::size_t>(s) * kSubStride);
            if (!a_ok) {
                v[0] = 0;
                v[1] = 0;
            }
            return v;
        };

        if constexpr (kBits == 4u) {
            std::uint32_t bias_c = 0x80C0u;
            asm("" : "+v"(bias_c));
            const std::uint32_t prev_lane = (lane + 31u) & 31u;
            std::uint32_t cur[8];
            std::uint32_t nxt[8];
            #pragma unroll
            for (std::uint32_t i = 0u; i < 8u; ++i) cur[i] = wp[i * 32u];
            wp += 256u;
            for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
                int32x2_t afrag[8];
                #pragma unroll
                for (std::uint32_t s = 0u; s < 8u; ++s) afrag[s] = load_a(kc, s);
                const float* sc_k = scales_packed + static_cast<std::size_t>(kc) * kScaleGroupStride + (kM8 ? 0u : m_base);
                const float4 sc0 = *reinterpret_cast<const float4*>(sc_k);
                const float4 sc1 = *reinterpret_cast<const float4*>(sc_k + 4u);
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 8u; ++i) nxt[i] = wp[i * 32u];
                    wp += 256u;
                }
                int32x8_t acc{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (std::uint32_t s = 0u; s < 8u; ++s) {
                    const int32x2_t b = decode_tile_rate8(cur[s], prev_lane, bias_c);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[s], true, b, acc, false);
                }
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 8u; ++i) cur[i] = nxt[i];
                }
                accf[0] += static_cast<float>(acc[0]) * sc0.x;
                accf[1] += static_cast<float>(acc[1]) * sc0.y;
                accf[2] += static_cast<float>(acc[2]) * sc0.z;
                accf[3] += static_cast<float>(acc[3]) * sc0.w;
                accf[4] += static_cast<float>(acc[4]) * sc1.x;
                accf[5] += static_cast<float>(acc[5]) * sc1.y;
                accf[6] += static_cast<float>(acc[6]) * sc1.z;
                accf[7] += static_cast<float>(acc[7]) * sc1.w;
            }
        } else if constexpr (kBits == 5u) {
            using namespace shelf::kernel::exl3_detail::mul24;
            std::uint32_t cur[10];
            std::uint32_t nxt[10];
            #pragma unroll
            for (std::uint32_t i = 0u; i < 10u; ++i) cur[i] = load_nt_u32(wp + i * 32u);
            wp += 320u;
            for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
                int32x2_t afrag[8];
                #pragma unroll
                for (std::uint32_t s = 0u; s < 8u; ++s) afrag[s] = load_a(kc, s);
                const float* sc_k = scales_packed + static_cast<std::size_t>(kc) * kScaleGroupStride + (kM8 ? 0u : m_base);
                const float4 sc0 = *reinterpret_cast<const float4*>(sc_k);
                const float4 sc1 = *reinterpret_cast<const float4*>(sc_k + 4u);
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 10u; ++i) nxt[i] = load_nt_u32(wp + i * 32u);
                    wp += 320u;
                }
                int32x8_t acc{0, 0, 0, 0, 0, 0, 0, 0};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[0], true, fast_decode_tile_rate10<0u, true>(cur[0], cur[1], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[1], true, fast_decode_tile_rate10<1u, true>(cur[1], cur[2], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[2], true, fast_decode_tile_rate10<2u, true>(cur[2], cur[3], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[3], true, fast_decode_tile_rate10<3u, true>(cur[3], cur[4], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[4], true, fast_decode_tile_rate10<0u, true>(cur[5], cur[6], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[5], true, fast_decode_tile_rate10<1u, true>(cur[6], cur[7], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[6], true, fast_decode_tile_rate10<2u, true>(cur[7], cur[8], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[7], true, fast_decode_tile_rate10<3u, true>(cur[8], cur[9], lane), acc, false);
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 10u; ++i) cur[i] = nxt[i];
                }
                accf[0] += static_cast<float>(acc[0]) * sc0.x;
                accf[1] += static_cast<float>(acc[1]) * sc0.y;
                accf[2] += static_cast<float>(acc[2]) * sc0.z;
                accf[3] += static_cast<float>(acc[3]) * sc0.w;
                accf[4] += static_cast<float>(acc[4]) * sc1.x;
                accf[5] += static_cast<float>(acc[5]) * sc1.y;
                accf[6] += static_cast<float>(acc[6]) * sc1.z;
                accf[7] += static_cast<float>(acc[7]) * sc1.w;
            }
        } else if constexpr (kBits == 6u) {
            using namespace shelf::kernel::exl3_detail::mul24;
            std::uint32_t cur[12];
            std::uint32_t nxt[12];
            #pragma unroll
            for (std::uint32_t i = 0u; i < 12u; ++i) cur[i] = wp[i * 32u];
            wp += 384u;
            for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
                int32x2_t afrag[8];
                #pragma unroll
                for (std::uint32_t s = 0u; s < 8u; ++s) afrag[s] = load_a(kc, s);
                const float* sc_k = scales_packed + static_cast<std::size_t>(kc) * kScaleGroupStride + (kM8 ? 0u : m_base);
                const float4 sc0 = *reinterpret_cast<const float4*>(sc_k);
                const float4 sc1 = *reinterpret_cast<const float4*>(sc_k + 4u);
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 12u; ++i) nxt[i] = wp[i * 32u];
                    wp += 384u;
                }
                int32x8_t acc{0, 0, 0, 0, 0, 0, 0, 0};
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[0], true, fast_decode_tile_rate12<false, true>(cur[0], cur[1], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[1], true, fast_decode_tile_rate12<true, true>(cur[1], cur[2], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[2], true, fast_decode_tile_rate12<false, true>(cur[3], cur[4], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[3], true, fast_decode_tile_rate12<true, true>(cur[4], cur[5], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[4], true, fast_decode_tile_rate12<false, true>(cur[6], cur[7], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[5], true, fast_decode_tile_rate12<true, true>(cur[7], cur[8], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[6], true, fast_decode_tile_rate12<false, true>(cur[9], cur[10], lane), acc, false);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, afrag[7], true, fast_decode_tile_rate12<true, true>(cur[10], cur[11], lane), acc, false);
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 12u; ++i) cur[i] = nxt[i];
                }
                accf[0] += static_cast<float>(acc[0]) * sc0.x;
                accf[1] += static_cast<float>(acc[1]) * sc0.y;
                accf[2] += static_cast<float>(acc[2]) * sc0.z;
                accf[3] += static_cast<float>(acc[3]) * sc0.w;
                accf[4] += static_cast<float>(acc[4]) * sc1.x;
                accf[5] += static_cast<float>(acc[5]) * sc1.y;
                accf[6] += static_cast<float>(acc[6]) * sc1.z;
                accf[7] += static_cast<float>(acc[7]) * sc1.w;
            }
        }
    }

    if (kM8 ? (half == 0u) : (m_base < rows)) {
        const float gs = shelf::quantization::exl3::kExl3Int8GridStep;
        const std::uint32_t out_col = out_col_base + col;
        #pragma unroll
        for (std::uint32_t i = 0u; i < 8u; ++i) {
            const std::uint32_t m = kM8 ? i : (m_base + i);
            if (m < rows) {
                out_buf[static_cast<std::size_t>(m) * out_row_stride + out_col] = accf[i] * gs;
            }
        }
    }
}

template <std::uint32_t kBits, std::uint32_t kRowStride = 32u>
__device__ __forceinline__ void exl3_wmma_wave_m32_packed(
    const std::uint32_t* trellis,
    const std::int8_t* codes_packed,
    const float* scales_packed,
    float* out_buf,
    std::uint32_t out_row_stride,
    std::uint32_t out_col_base,
    std::uint32_t rows,
    std::uint32_t k,
    std::uint32_t nt,
    std::uint32_t kc0,
    std::uint32_t kc1,
    std::uint32_t lane) {
    static_assert(kRowStride >= 32u);
    constexpr std::uint32_t kWords = 8u * kBits;
    constexpr std::size_t kCodeGroupStride = static_cast<std::size_t>(kRowStride) * 128u;
    constexpr std::size_t kScaleGroupStride = static_cast<std::size_t>(kRowStride);
    constexpr std::size_t kSubStride = static_cast<std::size_t>(kRowStride) * 16u;
    const std::uint32_t k_tiles = k >> 4u;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;
    const std::uint32_t m_base0 = half * 8u;
    const std::uint32_t m_base1 = 16u + m_base0;
    const bool a_ok0 = col < rows;
    const bool a_ok1 = (16u + col) < rows;
    const std::int8_t* half_base =
        codes_packed + static_cast<std::size_t>(half) * (static_cast<std::size_t>(kRowStride) * 8u);
    const std::int8_t* arow_base0 = half_base + static_cast<std::size_t>(a_ok0 ? col : 0u) * 8u;
    const std::int8_t* arow_base1 = half_base + static_cast<std::size_t>(a_ok1 ? (16u + col) : 0u) * 8u;
    const std::uint64_t base_tile =
        static_cast<std::uint64_t>(nt) * k_tiles + static_cast<std::uint64_t>(kc0) * 8u;
    const std::uint32_t* wp = trellis + base_tile * kWords + lane;

    float accf0[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float accf1[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (kc0 < kc1) {
        auto load_a0 = [&](std::uint32_t kc, std::uint32_t s) -> int32x2_t {
            int32x2_t v = *reinterpret_cast<const int32x2_t*>(
                arow_base0 + static_cast<std::size_t>(kc) * kCodeGroupStride +
                static_cast<std::size_t>(s) * kSubStride);
            if (!a_ok0) {
                v[0] = 0;
                v[1] = 0;
            }
            return v;
        };
        auto load_a1 = [&](std::uint32_t kc, std::uint32_t s) -> int32x2_t {
            int32x2_t v = *reinterpret_cast<const int32x2_t*>(
                arow_base1 + static_cast<std::size_t>(kc) * kCodeGroupStride +
                static_cast<std::size_t>(s) * kSubStride);
            if (!a_ok1) {
                v[0] = 0;
                v[1] = 0;
            }
            return v;
        };
        auto accum_scales = [&](std::uint32_t kc, const int32x8_t& acc0, const int32x8_t& acc1) {
            const float* sc0_k = scales_packed + static_cast<std::size_t>(kc) * kScaleGroupStride + m_base0;
            const float4 s0a = *reinterpret_cast<const float4*>(sc0_k);
            const float4 s0b = *reinterpret_cast<const float4*>(sc0_k + 4u);
            accf0[0] += static_cast<float>(acc0[0]) * s0a.x;
            accf0[1] += static_cast<float>(acc0[1]) * s0a.y;
            accf0[2] += static_cast<float>(acc0[2]) * s0a.z;
            accf0[3] += static_cast<float>(acc0[3]) * s0a.w;
            accf0[4] += static_cast<float>(acc0[4]) * s0b.x;
            accf0[5] += static_cast<float>(acc0[5]) * s0b.y;
            accf0[6] += static_cast<float>(acc0[6]) * s0b.z;
            accf0[7] += static_cast<float>(acc0[7]) * s0b.w;
            const float* sc1_k = scales_packed + static_cast<std::size_t>(kc) * kScaleGroupStride + m_base1;
            const float4 s1a = *reinterpret_cast<const float4*>(sc1_k);
            const float4 s1b = *reinterpret_cast<const float4*>(sc1_k + 4u);
            accf1[0] += static_cast<float>(acc1[0]) * s1a.x;
            accf1[1] += static_cast<float>(acc1[1]) * s1a.y;
            accf1[2] += static_cast<float>(acc1[2]) * s1a.z;
            accf1[3] += static_cast<float>(acc1[3]) * s1a.w;
            accf1[4] += static_cast<float>(acc1[4]) * s1b.x;
            accf1[5] += static_cast<float>(acc1[5]) * s1b.y;
            accf1[6] += static_cast<float>(acc1[6]) * s1b.z;
            accf1[7] += static_cast<float>(acc1[7]) * s1b.w;
        };

        if constexpr (kBits == 4u) {
            std::uint32_t bias_c = 0x80C0u;
            asm("" : "+v"(bias_c));
            const std::uint32_t prev_lane = (lane + 31u) & 31u;
            std::uint32_t cur[8];
            std::uint32_t nxt[8];
            #pragma unroll
            for (std::uint32_t i = 0u; i < 8u; ++i) cur[i] = wp[i * 32u];
            wp += 256u;
            for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 8u; ++i) nxt[i] = wp[i * 32u];
                    wp += 256u;
                }
                int32x8_t acc0{0, 0, 0, 0, 0, 0, 0, 0};
                int32x8_t acc1{0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (std::uint32_t s = 0u; s < 8u; ++s) {
                    const int32x2_t b = decode_tile_rate8(cur[s], prev_lane, bias_c);
                    const int32x2_t a0 = load_a0(kc, s);
                    const int32x2_t a1 = load_a1(kc, s);
                    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b, acc0, false);
                    acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b, acc1, false);
                }
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 8u; ++i) cur[i] = nxt[i];
                }
                accum_scales(kc, acc0, acc1);
            }
        } else if constexpr (kBits == 5u) {
            using namespace shelf::kernel::exl3_detail::mul24;
            std::uint32_t cur[10];
            std::uint32_t nxt[10];
            #pragma unroll
            for (std::uint32_t i = 0u; i < 10u; ++i) cur[i] = load_nt_u32(wp + i * 32u);
            wp += 320u;
            for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 10u; ++i) nxt[i] = load_nt_u32(wp + i * 32u);
                    wp += 320u;
                }
                int32x8_t acc0{0, 0, 0, 0, 0, 0, 0, 0};
                int32x8_t acc1{0, 0, 0, 0, 0, 0, 0, 0};
                auto step = [&](std::uint32_t s, const int32x2_t b) {
                    const int32x2_t a0 = load_a0(kc, s);
                    const int32x2_t a1 = load_a1(kc, s);
                    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b, acc0, false);
                    acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b, acc1, false);
                };
                step(0u, fast_decode_tile_rate10<0u, true>(cur[0], cur[1], lane));
                step(1u, fast_decode_tile_rate10<1u, true>(cur[1], cur[2], lane));
                step(2u, fast_decode_tile_rate10<2u, true>(cur[2], cur[3], lane));
                step(3u, fast_decode_tile_rate10<3u, true>(cur[3], cur[4], lane));
                step(4u, fast_decode_tile_rate10<0u, true>(cur[5], cur[6], lane));
                step(5u, fast_decode_tile_rate10<1u, true>(cur[6], cur[7], lane));
                step(6u, fast_decode_tile_rate10<2u, true>(cur[7], cur[8], lane));
                step(7u, fast_decode_tile_rate10<3u, true>(cur[8], cur[9], lane));
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 10u; ++i) cur[i] = nxt[i];
                }
                accum_scales(kc, acc0, acc1);
            }
        } else if constexpr (kBits == 6u) {
            using namespace shelf::kernel::exl3_detail::mul24;
            std::uint32_t cur[12];
            std::uint32_t nxt[12];
            #pragma unroll
            for (std::uint32_t i = 0u; i < 12u; ++i) cur[i] = wp[i * 32u];
            wp += 384u;
            for (std::uint32_t kc = kc0; kc < kc1; ++kc) {
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 12u; ++i) nxt[i] = wp[i * 32u];
                    wp += 384u;
                }
                int32x8_t acc0{0, 0, 0, 0, 0, 0, 0, 0};
                int32x8_t acc1{0, 0, 0, 0, 0, 0, 0, 0};
                auto step = [&](std::uint32_t s, const int32x2_t b) {
                    const int32x2_t a0 = load_a0(kc, s);
                    const int32x2_t a1 = load_a1(kc, s);
                    acc0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b, acc0, false);
                    acc1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b, acc1, false);
                };
                step(0u, fast_decode_tile_rate12<false, true>(cur[0], cur[1], lane));
                step(1u, fast_decode_tile_rate12<true, true>(cur[1], cur[2], lane));
                step(2u, fast_decode_tile_rate12<false, true>(cur[3], cur[4], lane));
                step(3u, fast_decode_tile_rate12<true, true>(cur[4], cur[5], lane));
                step(4u, fast_decode_tile_rate12<false, true>(cur[6], cur[7], lane));
                step(5u, fast_decode_tile_rate12<true, true>(cur[7], cur[8], lane));
                step(6u, fast_decode_tile_rate12<false, true>(cur[9], cur[10], lane));
                step(7u, fast_decode_tile_rate12<true, true>(cur[10], cur[11], lane));
                if (kc + 1u < kc1) {
                    #pragma unroll
                    for (std::uint32_t i = 0u; i < 12u; ++i) cur[i] = nxt[i];
                }
                accum_scales(kc, acc0, acc1);
            }
        }
    }

    const float gs = shelf::quantization::exl3::kExl3Int8GridStep;
    const std::uint32_t out_col = out_col_base + col;
    if (m_base0 < rows) {
        #pragma unroll
        for (std::uint32_t i = 0u; i < 8u; ++i) {
            const std::uint32_t m = m_base0 + i;
            if (m < rows) {
                out_buf[static_cast<std::size_t>(m) * out_row_stride + out_col] = accf0[i] * gs;
            }
        }
    }
    if (m_base1 < rows) {
        #pragma unroll
        for (std::uint32_t i = 0u; i < 8u; ++i) {
            const std::uint32_t m = m_base1 + i;
            if (m < rows) {
                out_buf[static_cast<std::size_t>(m) * out_row_stride + out_col] = accf1[i] * gs;
            }
        }
    }
}

template <std::uint32_t kBits>
__device__ __forceinline__ void exl3_wmma_wave_m8_packed(
    const std::uint32_t* trellis,
    const std::int8_t* codes_packed,
    const float* scales_packed,
    float* out_buf,
    std::uint32_t out_row_stride,
    std::uint32_t out_col_base,
    std::uint32_t rows,
    std::uint32_t k,
    std::uint32_t nt,
    std::uint32_t kc0,
    std::uint32_t kc1,
    std::uint32_t lane) {
    exl3_wmma_wave_packed<kBits, 8u, 8u>(
        trellis, codes_packed, scales_packed, out_buf, out_row_stride, out_col_base, rows, k, nt, kc0, kc1, lane);
}

template <std::uint32_t kBits, std::uint32_t kRowStride = 16u>
__device__ __forceinline__ void exl3_wmma_wave_m16_packed(
    const std::uint32_t* trellis,
    const std::int8_t* codes_packed,
    const float* scales_packed,
    float* out_buf,
    std::uint32_t out_row_stride,
    std::uint32_t out_col_base,
    std::uint32_t rows,
    std::uint32_t k,
    std::uint32_t nt,
    std::uint32_t kc0,
    std::uint32_t kc1,
    std::uint32_t lane) {
    exl3_wmma_wave_packed<kBits, 16u, kRowStride>(
        trellis, codes_packed, scales_packed, out_buf, out_row_stride, out_col_base, rows, k, nt, kc0, kc1, lane);
}

}
