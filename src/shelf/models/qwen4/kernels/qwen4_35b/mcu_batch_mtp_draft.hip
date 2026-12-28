#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_batch_mtp_abi.h>
#include <shelf/components/gpu_mcu/execution/shadow_ngram.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#endif
#include "detail/common_device.h"
#include "detail/mcu_exl3_dotm.h"
#include "detail/mcu_qsa_batch.h"

#include <hip/hip_fp8.h>
#include <hip/hip_fp16.h>

namespace shelf::kernel {
namespace {

namespace mcu = ::shelf::runtime::gpu_mcu;

constexpr float kBatchMtpFp8Max = 448.0f;
constexpr uint32_t kBatchMtpQHeads = 16u;
constexpr uint32_t kBatchMtpKvHeads = 2u;
constexpr uint32_t kBatchMtpHeadDim = 256u;

#if defined(__gfx1200__) || defined(__gfx1201__)
#define SHELF_BATCH_MTP_GFX12 1
#else
#define SHELF_BATCH_MTP_GFX12 0
#endif

__device__ __forceinline__ uint8_t bm_cvt_fp8(float v) {
    return static_cast<uint8_t>(__hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E4M3));
}

__device__ __forceinline__ void bm_unpack_fp8_4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const auto p0 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const auto p1 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    f0 = p0[0];
    f1 = p0[1];
    f2 = p1[0];
    f3 = p1[1];
#else
    f0 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w & 0xFFu));
    f1 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 8u) & 0xFFu));
    f2 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 16u) & 0xFFu));
    f3 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 24u) & 0xFFu));
#endif
}

__device__ __forceinline__ uint32_t bm_scalar_u32(uint32_t v) {
    uint32_t out = __builtin_amdgcn_readfirstlane(v);
    asm volatile("" : "+s"(out));
    return out;
}

__device__ __forceinline__ uint32_t bm_vector_u32(uint32_t v) {
    uint32_t out = v;
    asm volatile("" : "+v"(out));
    return out;
}

__device__ __forceinline__ void bm_rotate_out_128_bf16_m(
    const float* yprime_m,
    uint32_t yprime_m_stride,
    const uint16_t* svh128,
    bf16_t* out_m,
    uint32_t out_m_stride,
    uint32_t m_count,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    for (uint32_t w = warp; w < m_count; w += 8u) {
        const float* yp = yprime_m + static_cast<size_t>(w) * yprime_m_stride;
        float v0 = yp[lane * 4u + 0u];
        float v1 = yp[lane * 4u + 1u];
        float v2 = yp[lane * 4u + 2u];
        float v3 = yp[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        bf16_t* dst = out_m + static_cast<size_t>(w) * out_m_stride;
        dst[lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]));
        dst[lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]));
        dst[lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]));
        dst[lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]));
    }
    lds_barrier();
}

__device__ __forceinline__ void bm_rotate_out_128_bf16_scatter(
    const float* yprime_m,
    uint32_t yprime_m_stride,
    const uint16_t* svh128,
    bf16_t* out_base,
    uint32_t nb_col_off,
    uint32_t m_base,
    uint32_t m_count,
    const Qwen4VerifySharedMem& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    for (uint32_t w = warp; w < m_count; w += 8u) {
        const float* yp = yprime_m + static_cast<size_t>(w) * yprime_m_stride;
        float v0 = yp[lane * 4u + 0u];
        float v1 = yp[lane * 4u + 1u];
        float v2 = yp[lane * 4u + 2u];
        float v3 = yp[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        bf16_t* dst = out_base + s.u.exl3.out_off_lds[m_base + w] + nb_col_off;
        dst[lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]));
        dst[lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]));
        dst[lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]));
        dst[lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]));
    }
    lds_barrier();
}

template <uint32_t kMT>
__device__ __forceinline__ void bm_gemm_exl3_wmma_mt(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    uint32_t m_base,
    uint32_t m_count,
    const uint32_t* __restrict__ qc_all,
    const float* __restrict__ qs_all,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    bool do_rotate,
    const uint16_t* svh128,
    bf16_t* out_base,
    uint32_t task_nb,
    float* partial_out_m,
    uint32_t partial_m_stride,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    const bool nm_u = uniform_bool(nmajor);
    const uint32_t rate_u = uniform_u32(rate_x2);
    const uint32_t m_cnt_u = uniform_u32(m_count);
    const uint32_t kc0_u = uniform_u32(kc0);
    const uint32_t kc1_u = uniform_u32(kc1);
    const bool do_rot_u = uniform_bool(do_rotate);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t k_tiles_total = k >> 4u;
    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t local_nt = local_nt_base + warp;
    const uint32_t kWords = 4u * rate_u;
    const uint32_t kt_stride = nm_u ? kWords : (n_tiles_total * kWords);
    const uint64_t base_tile = nm_u
        ? (static_cast<uint64_t>(local_nt) * k_tiles_total + static_cast<uint64_t>(kc0_u) * 8u)
        : (static_cast<uint64_t>(kc0_u) * 8u * n_tiles_total + local_nt);

    uint32_t qrow_off[kMT];
    {
        const uint32_t last_m_hi = m_cnt_u - (kMT - 1u) * 16u;
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t rm = ((mt + 1u < kMT) || (lane16 < last_m_hi)) ? (mt * 16u + lane16) : 0u;
            qrow_off[mt] = rm * 34u + lane_high * 2u;
        }
    }

    f32x8_t acc[kMT];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
        acc[mt] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    constexpr bool kDoubleBufQ = (kMT == 1u);
    constexpr uint32_t kBufRowStride = kDoubleBufQ ? (kMT * 16u) : 0u;
    ConstGlobalPtr<uint32_t> qc_g = as_global(qc_all);
    ConstGlobalPtr<float> qs_g = as_global(qs_all);
    auto load_qcache = [&](uint32_t kc_idx, uint32_t buf_row_off) {
        for (uint32_t m = warp; m < m_cnt_u; m += 8u) {
            const uint32_t qb_m = s.u.exl3.q_base_lds[m_base + m];
            s.u.exl3.qcache.codes[(buf_row_off + m) * 34u + lane] =
                qc_g[static_cast<size_t>(qb_m + kc_idx) * 32u + lane];
        }
        if (tid < m_cnt_u) {
            s.u.exl3.qcache.scales[buf_row_off + tid] =
                qs_g[s.u.exl3.q_base_lds[m_base + tid] + kc_idx];
        }
        lds_barrier();
    };
    const uint32_t last_m_hi_s = m_cnt_u - (kMT - 1u) * 16u;

    if (kc0_u < kc1_u) {
        ConstGlobalPtr<uint32_t> wp = as_global(trellis_base) + base_tile * kWords;
        const bool use_nt = (kMT == 1u) && (m_cnt_u <= 4u);
        if constexpr (kMT > 1u) {
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            const uint32_t w_step = nm_u ? 32u : kt_stride;
#pragma clang loop unroll(disable)
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                load_qcache(kc, 0u);
                int32x8_t acci[kMT];
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    acci[mt] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    const uint32_t w_word = *wp_fast;
                    wp_fast += w_step;
                    const int32x2_t a = decode_exl3_tile_a_rate8(w_word, lane);
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                            s.u.exl3.qcache.codes + qrow_off[mt] + ks * 4u);
                        const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                        acci[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a, true, b, acci[mt], false);
                    }
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    const uint32_t rm = ((mt + 1u < kMT) || (lane16 < last_m_hi_s)) ? (mt * 16u + lane16) : 0u;
                    const float rs = s.u.exl3.qcache.scales[rm];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc[mt][j] += static_cast<float>(acci[mt][j]) * rs;
                }
                if (kc + 1u < kc1_u) lds_barrier();
            }
        } else if (rate_u == 8u) {
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            uint32_t cur[4]{};
            uint32_t nxt[4]{};
            auto load4 = [&](uint32_t dst[4]) {
                if (nm_u) {
                    if (use_nt) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) dst[s_i] = load_nt_u32(wp_fast + s_i * 32u);
                    } else {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) dst[s_i] = wp_fast[s_i * 32u];
                    }
                    wp_fast += 128u;
                } else {
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                        dst[s_i] = use_nt ? load_nt_u32(wp_fast) : *wp_fast;
                        wp_fast += kt_stride;
                    }
                }
            };
            load4(cur);
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t buf_row = (kc & 1u) * kBufRowStride;
                const uint32_t buf_code_off = buf_row * 34u;
                load_qcache(kc, buf_row);
                int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
#pragma clang loop unroll(disable)
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    const bool has_next = (kh == 0u) || (kc + 1u < kc1_u);
                    if (has_next) load4(nxt);
                    const uint32_t kh_off = buf_code_off + kh * 16u;
#pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const int32x2_t a = decode_exl3_tile_a_rate8(cur[ks], lane);
                        const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                            s.u.exl3.qcache.codes + qrow_off[0] + kh_off + ks * 4u);
                        const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                        acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a, true, b, acci, false);
                    }
                    if (has_next) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                    }
                }
                const uint32_t rm = (lane16 < last_m_hi_s) ? lane16 : 0u;
                const float rs = s.u.exl3.qcache.scales[buf_row + rm];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc[0][j] += static_cast<float>(acci[j]) * rs;
            }
        } else {
            uint32_t step_v = kt_stride;
            asm("" : "+v"(step_v));
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t buf_row = kDoubleBufQ ? ((kc & 1u) * kBufRowStride) : 0u;
                uint32_t buf_code_off = buf_row * 34u;
                asm("" : "+v"(buf_code_off));
                load_qcache(kc, buf_row);
                int32x8_t acci[kMT];
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    acci[mt] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
                uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    int32x2_t a;
                    if (rate_u == 10u) {
                        if ((ks & 3u) == 0u) {
                            uint32_t w[5];
                            load4_rate10(wp + lane, step_v, lane, false, w);
                            wp += static_cast<uint64_t>(step_v) * 4u;
                            w0 = w[0]; w1 = w[1]; w2 = w[2]; w3 = w[3]; w4 = w[4];
                        }
                        a = decode_exl3_tile_a_rate10_step<false>(w0, w1, lane, (ks & 3u) << 3u);
                        w0 = w1; w1 = w2; w2 = w3; w3 = w4;
                    } else if (rate_u == 12u) {
                        if ((ks & 1u) == 0u) {
                            uint32_t w[3];
                            load2_rate12(wp + lane, step_v, lane_high, nm_u, false, w);
                            wp += static_cast<uint64_t>(step_v) * 2u;
                            w0 = w[0]; w1 = w[1]; w2 = w[2];
                        }
                        a = decode_exl3_tile_a_rate12_step<false>(w0, w1, lane, (ks & 1u) << 4u);
                        w0 = w1; w1 = w2;
                    } else {
                        uint32_t rate_v = rate_u;
                        asm("" : "+v"(rate_v));
                        a = decode_exl3_tile_a(wp, rate_v, lane);
                        wp += step_v;
                    }
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                            s.u.exl3.qcache.codes + qrow_off[mt] + buf_code_off + ks * 4u);
                        const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                        acci[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a, true, b, acci[mt], false);
                    }
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    const uint32_t rm = ((mt + 1u < kMT) || (lane16 < last_m_hi_s)) ? (mt * 16u + lane16) : 0u;
                    const float rs = s.u.exl3.qcache.scales[buf_row + rm];
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc[mt][j] += static_cast<float>(acci[mt][j]) * rs;
                }
                if constexpr (!kDoubleBufQ) {
                    if (kc + 1u < kc1_u) lds_barrier();
                }
            }
        }
    }

    lds_barrier();
    const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
    if (do_rot_u) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t m_off = mt * 16u;
            const uint32_t tm = (m_cnt_u - m_off) > 16u ? 16u : (m_cnt_u - m_off);
            if (lane16 < tm) {
                float* dst = s.u.exl3.accum + static_cast<size_t>(lane16) * 128u +
                             warp * 16u + lane_high * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[mt][j] * grid_step;
            }
            lds_barrier();
            bm_rotate_out_128_bf16_scatter(
                s.u.exl3.accum, 128u, svh128, out_base, task_nb << 7u, m_base + m_off, tm, s, tid);
            if (mt + 1u < kMT) lds_barrier();
        }
    } else {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t m_off = mt * 16u;
            const uint32_t tm = (m_cnt_u - m_off) > 16u ? 16u : (m_cnt_u - m_off);
            if (lane16 < tm) {
                float* dst = partial_out_m + static_cast<size_t>(m_base + m_off + lane16) * partial_m_stride +
                             warp * 16u + lane_high * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[mt][j] * grid_step;
            }
        }
        lds_barrier();
    }
}

__device__ __forceinline__ void bm_reduce_split2_128_bf16_vals(
    const float* p0,
    const float* p1,
    const uint16_t* svh,
    uint32_t col0,
    uint32_t lane,
    bf16_t (&out)[4]) {
    const uint32_t c = col0 + lane * 4u;
    const float4 a = *reinterpret_cast<const float4*>(p0 + c);
    const float4 b = *reinterpret_cast<const float4*>(p1 + c);
    float v0 = a.x + b.x;
    float v1 = a.y + b.y;
    float v2 = a.z + b.z;
    float v3 = a.w + b.w;
    exl3_detail::fwht128(v0, v1, v2, v3, lane);
    out[0] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh[c + 0u]));
    out[1] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh[c + 1u]));
    out[2] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh[c + 2u]));
    out[3] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh[c + 3u]));
}

__device__ __forceinline__ void bm_reduce_split2_128_bf16(
    const float* p0,
    const float* p1,
    const uint16_t* svh,
    uint32_t col0,
    uint32_t lane,
    bf16_t* dst) {
    bf16_t vals[4];
    bm_reduce_split2_128_bf16_vals(p0, p1, svh, col0, lane, vals);
    short4_t out4;
    out4[0] = static_cast<short>(vals[0].data);
    out4[1] = static_cast<short>(vals[1].data);
    out4[2] = static_cast<short>(vals[2].data);
    out4[3] = static_cast<short>(vals[3].data);
    *reinterpret_cast<short4_t*>(dst + col0 + lane * 4u) = out4;
}

__device__ __forceinline__ void bm_quantize_128_chunk_suh_swiglu_vals(
    const bf16_t (&g_bf)[4],
    const bf16_t (&u_bf)[4],
    const uint16_t* suh,
    uint32_t k_chunk,
    uint32_t lane,
    bool exact_div,
    uint32_t* q_codes_dst_u32,
    float* q_scale_dst) {
    const uint32_t off = k_chunk * 128u + lane * 4u;
    auto act = [&](uint32_t j) -> float {
        const float g = bf16_ptr(&g_bf[j]);
        const float a = __bfloat162float(__float2bfloat16(bf16_ptr(&u_bf[j]) * (g / (1.0f + expf(-g)))));
        return a * f16_bits_to_f32(suh[off + j]);
    };
    float scale = 0.0f;
    const uint32_t packed = quantize_128_chunk(
        act(0u), act(1u), act(2u), act(3u), lane, scale, exact_div);
    q_codes_dst_u32[lane] = packed;
    if (lane == 0u) *q_scale_dst = scale;
}

__device__ __forceinline__ void bm_quantize_128_chunk_suh_swiglu(
    const bf16_t* gate,
    const bf16_t* up,
    const uint16_t* suh,
    uint32_t k_chunk,
    uint32_t lane,
    bool exact_div,
    uint32_t* q_codes_dst_u32,
    float* q_scale_dst) {
    const uint32_t off = k_chunk * 128u + lane * 4u;
    const short4_t gv = *reinterpret_cast<const short4_t*>(gate + off);
    const short4_t uv = *reinterpret_cast<const short4_t*>(up + off);
    bf16_t g_bf[4], u_bf[4];
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        g_bf[j] = bf16_t{static_cast<uint16_t>(gv[j])};
        u_bf[j] = bf16_t{static_cast<uint16_t>(uv[j])};
    }
    bm_quantize_128_chunk_suh_swiglu_vals(g_bf, u_bf, suh, k_chunk, lane, exact_div, q_codes_dst_u32, q_scale_dst);
}

template <bool kAllowMt2 = false>
__device__ __forceinline__ void bm_exec_exl3_task(
    const runtime::WeightSlot& tw,
    uint32_t task_exp,
    uint32_t task_nb,
    uint32_t m_count,
    uint32_t kc0,
    uint32_t kc1,
    const uint32_t* qc,
    const float* qs,
    const bf16_t* bf_in,
    const bf16_t* bf_up,
    bool do_rotate,
    bf16_t* task_out,
    float* partial_out,
    uint32_t partial_m_stride,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    if (uniform_bool(tw.format == kEncBf16)) {
        const uint32_t tn = tw.rows;
        const uint32_t tk = tw.cols;
        const bf16_t* wbase = static_cast<const bf16_t*>(tw.payload.bf16.data) +
                              static_cast<uint64_t>(task_exp) * tn * tk;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const bool use_swiglu = (bf_up != nullptr);
        for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
            const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
            for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
                const uint32_t ioff = s.u.exl3.in_off_lds[m_i];
                float am = 0.0f;
                for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                    const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                    if (use_swiglu) {
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            const float gv = bf16_ptr(bf_in + ioff + c + j);
                            const float xval = __bfloat162float(__float2bfloat16(
                                bf16_ptr(bf_up + ioff + c + j) * (gv / (1.0f + expf(-gv)))));
                            am += bf16_short(wv[j]) * xval;
                        }
                    } else {
                        const short8_t xv = *reinterpret_cast<const short8_t*>(bf_in + ioff + c);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) am += bf16_short(wv[j]) * bf16_short(xv[j]);
                    }
                }
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                if (lane == 0u) task_out[s.u.exl3.out_off_lds[m_i] + r] = to_bf16(am);
            }
        }
        lds_barrier();
        return;
    }

    const uint32_t* tbase = nullptr;
    uint32_t rate_x2 = 0u, local_nt = 0u;
    resolve_exl3_expert_block(tw, task_exp, task_nb, tbase, rate_x2, local_nt);
    rate_x2 = uniform_u32(rate_x2);
    const bool nmajor = uniform_bool((tw.experts <= 1u) || tw.payload.exl3.cpu_nmajor);
    const uint16_t* svh = do_rotate
        ? reinterpret_cast<const uint16_t*>(
              static_cast<const uint8_t*>(tw.payload.exl3.svh) +
              static_cast<uint64_t>(task_exp) * tw.payload.exl3.svh_batch_stride_bytes)
        : nullptr;
    const uint16_t* svh_nb = do_rotate ? (svh + task_nb * 128u) : nullptr;
    const uint32_t m_u = uniform_u32(m_count);

    const uint32_t max_mt = (kAllowMt2 && rate_x2 == 8u) ? 32u : 16u;
    for (uint32_t m0 = 0u; m0 < m_u; m0 += max_mt) {
        const uint32_t m_sub = uniform_u32((m_u - m0) > max_mt ? max_mt : (m_u - m0));
        if (m_sub <= 2u && ((rate_x2 - 8u) <= 4u && (rate_x2 & 1u) == 0u)) {
            float* sub_partial = do_rotate
                ? s.u.exl3.accum
                : (partial_out + static_cast<size_t>(m0) * partial_m_stride);
            const uint32_t sub_stride = do_rotate ? 128u : partial_m_stride;
            if (m_sub == 1u) {
                gemm_exl3_prequant_f32_dotM<1u, false>(
                    nmajor, tbase, rate_x2, local_nt,
                    qc, qs, s.u.exl3.q_base_lds + m0,
                    tw.rows, tw.cols, kc0, kc1,
                    sub_partial, sub_stride, tid);
            } else {
                gemm_exl3_prequant_f32_dotM<2u, false>(
                    nmajor, tbase, rate_x2, local_nt,
                    qc, qs, s.u.exl3.q_base_lds + m0,
                    tw.rows, tw.cols, kc0, kc1,
                    sub_partial, sub_stride, tid);
            }
            if (do_rotate) {
                lds_barrier();
                bm_rotate_out_128_bf16_scatter(
                    s.u.exl3.accum, 128u, svh_nb,
                    task_out, task_nb << 7u, m0, m_sub, s, tid);
            }
        } else if (!kAllowMt2 || m_sub <= 16u) {
            bm_gemm_exl3_wmma_mt<1u>(
                nmajor, tbase, rate_x2, local_nt, m0, m_sub, qc, qs,
                tw.rows, tw.cols, kc0, kc1, do_rotate, svh_nb, task_out, task_nb,
                partial_out, partial_m_stride, s, tid);
        } else {
            if constexpr (kAllowMt2) {
                bm_gemm_exl3_wmma_mt<2u>(
                    nmajor, tbase, rate_x2, local_nt, m0, m_sub, qc, qs,
                    tw.rows, tw.cols, kc0, kc1, do_rotate, svh_nb, task_out, task_nb,
                    partial_out, partial_m_stride, s, tid);
            }
        }
    }
}

__device__ __forceinline__ void bm_rmsnorm_groups_m(
    const bf16_t* in_base,
    uint32_t m_in_stride,
    const bf16_t* weight,
    bf16_t* out_base,
    uint32_t m_out_stride,
    uint32_t m_count,
    uint32_t num_groups,
    uint32_t group_size,
    float eps,
    Qwen4_35bCtrl* ctrl,
    uint64_t& base_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t total = m_count * num_groups;
    for (uint32_t idx = cta; idx < total; idx += active_grid()) {
        const uint32_t m = idx / num_groups;
        const uint32_t g = idx % num_groups;
        const bf16_t* src = in_base + static_cast<size_t>(m) * m_in_stride + static_cast<size_t>(g) * group_size;
        const bf16_t* w = weight + static_cast<size_t>(g) * group_size;
        bf16_t* dst = out_base + static_cast<size_t>(m) * m_out_stride + static_cast<size_t>(g) * group_size;
        const uint32_t b0 = tid * 4u;
        const uint32_t b1 = b0 + kThreads * 4u;
        const short4_t v0 = *reinterpret_cast<const short4_t*>(src + b0);
        const short4_t v1 = *reinterpret_cast<const short4_t*>(src + b1);
        float x0[4], x1[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            x0[j] = bf16_short(v0[j]);
            x1[j] = bf16_short(v1[j]);
        }
        rmsnorm_2048_from_regs(x0, x1, *reinterpret_cast<const short4_t*>(w + b0),
                               *reinterpret_cast<const short4_t*>(w + b1), dst, b0, b1, eps, s, tid);
        if (idx + active_grid() < total) lds_barrier();
    }
    grid_barrier(ctrl, base_epoch, tid);
}

template <bool kVerify = false>
__device__ __forceinline__ void bm_hc_inject_partials_m(
    const runtime::WeightSlot& iw,
    const bf16_t* normed_m,
    float* q_scales,
    uint32_t inject_scale_off,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total = m_count * 64u;
    const bool is_i8 = uniform_bool(iw.format == kEncInt8W32);
    if (kVerify && uniform_bool(m_count <= kQwen4_35bHcFastMaxM && !is_i8)) {
        hc_inject_partials_vec_m(iw, normed_m, q_scales, inject_scale_off, m_count, cta, tid);
        return;
    }
    for (uint32_t idx = cta; idx < total; idx += active_grid()) {
        const uint32_t m = idx >> 6u;
        const uint32_t u = idx & 63u;
        const uint32_t row = u >> 4u;
        const uint32_t kblk = u & 15u;
        const uint32_t c = kblk * 512u + tid * 2u;
        const bf16_t* nm = normed_m + static_cast<size_t>(m) * kW;
        float acc = 0.0f;
        if (is_i8) {
            const int8_t* wc = static_cast<const int8_t*>(iw.payload.block.codes) + static_cast<uint64_t>(row) * kW;
            const __half* ws = static_cast<const __half*>(iw.payload.block.scales) + static_cast<uint64_t>(row) * 256u;
            const float sw = __half2float(ws[c >> 5u]);
            acc = (static_cast<float>(wc[c]) * bf16_ptr(nm + c) +
                   static_cast<float>(wc[c + 1u]) * bf16_ptr(nm + c + 1u)) * sw;
        } else {
            const bf16_t* wrow = static_cast<const bf16_t*>(iw.payload.bf16.data) + static_cast<uint64_t>(row) * kW;
            acc = bf16_ptr(wrow + c) * bf16_ptr(nm + c) +
                  bf16_ptr(wrow + c + 1u) * bf16_ptr(nm + c + 1u);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        lds_barrier();
        if (warp == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) q_scales[inject_scale_off + m * 64u + u] = bsum;
        }
        lds_barrier();
    }
}

__device__ __forceinline__ void bm_hc_inject_finish_m(
    const float* q_scales,
    uint32_t inject_scale_off,
    bf16_t* inject_out,
    uint32_t m_count,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (warp < kHc && lane < 16u) {
        for (uint32_t m = cta; m < m_count; m += active_grid()) {
            float acc = q_scales[inject_scale_off + m * 64u + warp * 16u + lane];
#pragma unroll
            for (uint32_t off = 8u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
            if (lane == 0u) {
                const float inj_bf = __bfloat162float(__float2bfloat16(acc)) * (1.0f / static_cast<float>(kHc));
                inject_out[m * 256u + warp] = to_bf16(2.0f / (1.0f + __expf(-inj_bf)));
            }
        }
    }
}

__device__ __forceinline__ short8_t bm_load_bf16_wmma_frag(
    const bf16_t* row, uint32_t ks, uint32_t k_half) {
    const short4_t lo = *reinterpret_cast<const short4_t*>(row + ks + k_half * 4u);
    const short4_t hi = *reinterpret_cast<const short4_t*>(row + ks + 8u + k_half * 4u);
    short8_t v;
    v[0] = lo[0]; v[1] = lo[1]; v[2] = lo[2]; v[3] = lo[3];
    v[4] = hi[0]; v[5] = hi[1]; v[6] = hi[2]; v[7] = hi[3];
    return v;
}

__device__ __forceinline__ short8_t bm_load_bf16_wmma_frag_g(
    ConstGlobalPtr<bf16_t> row, uint32_t ks, uint32_t k_half) {
    const short4_t lo = *reinterpret_cast<ConstGlobalPtr<short4_t>>(row + ks + k_half * 4u);
    const short4_t hi = *reinterpret_cast<ConstGlobalPtr<short4_t>>(row + ks + 8u + k_half * 4u);
    short8_t v;
    v[0] = lo[0]; v[1] = lo[1]; v[2] = lo[2]; v[3] = lo[3];
    v[4] = hi[0]; v[5] = hi[1]; v[6] = hi[2]; v[7] = hi[3];
    return v;
}

__device__ __forceinline__ short8_t bm_load_i8_as_bf16_wmma_frag(
    const uint8_t* row, uint32_t ks, uint32_t k_half) {
    const uint32_t c0 = *reinterpret_cast<const uint32_t*>(row + ks + k_half * 4u);
    const uint32_t c1 = *reinterpret_cast<const uint32_t*>(row + ks + 8u + k_half * 4u);
    short8_t v;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const int32_t b0 = static_cast<int8_t>((c0 >> (j * 8u)) & 0xFFu);
        const int32_t b1 = static_cast<int8_t>((c1 >> (j * 8u)) & 0xFFu);
        v[j] = static_cast<short>(__float_as_uint(static_cast<float>(b0)) >> 16u);
        v[j + 4u] = static_cast<short>(__float_as_uint(static_cast<float>(b1)) >> 16u);
    }
    return v;
}

__device__ __forceinline__ void bm_hc_down_fast_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    bf16_t* out_base,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sp = warp & 3u;
    ConstGlobalPtr<bf16_t> in_g = as_global(in_base);
    const uint32_t c0 = sp * 2048u + lane * 8u;
    for (uint32_t rc = cta; rc < 128u; rc += active_grid()) {
        const uint32_t r = rc * 2u + (warp >> 2u);
        for (uint32_t m0 = 0u; m0 < m_count; m0 += 4u) {
            const uint32_t mc = (m_count - m0) > 4u ? 4u : (m_count - m0);
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (lw.format == kEncInt8W32) {
                ConstGlobalPtr<uint8_t> wcodes = as_global(
                    static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(r) * kW);
                ConstGlobalPtr<uint16_t> wscales = as_global(
                    static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(r) * 256u);
#pragma clang loop unroll(disable)
                for (uint32_t iter = 0u; iter < 4u; ++iter) {
                    const uint32_t ca = c0 + iter * 512u;
                    const uint32_t cb = ca + 256u;
                    const uint2 wa = load_g_u2(wcodes + ca);
                    const uint2 wb = load_g_u2(wcodes + cb);
                    const float sa = f16_bits_to_f32(wscales[ca >> 5u]);
                    const float sb = f16_bits_to_f32(wscales[cb >> 5u]);
                    auto acc_m = [&](uint32_t mi, float& dst) {
                        if (mi < mc) {
                            ConstGlobalPtr<bf16_t> in_m = in_g + (m0 + mi) * kW;
                            const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + ca);
                            const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + cb);
                            float ama = 0.0f, amb = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                ama += static_cast<float>(static_cast<int8_t>((wa.x >> (j * 8u)) & 0xFFu)) * bf16_short(xa[j]);
                                ama += static_cast<float>(static_cast<int8_t>((wa.y >> (j * 8u)) & 0xFFu)) * bf16_short(xa[j + 4u]);
                                amb += static_cast<float>(static_cast<int8_t>((wb.x >> (j * 8u)) & 0xFFu)) * bf16_short(xb[j]);
                                amb += static_cast<float>(static_cast<int8_t>((wb.y >> (j * 8u)) & 0xFFu)) * bf16_short(xb[j + 4u]);
                            }
                            dst = __fmaf_rn(ama, sa, dst);
                            dst = __fmaf_rn(amb, sb, dst);
                        }
                    };
                    acc_m(0u, a0); acc_m(1u, a1); acc_m(2u, a2); acc_m(3u, a3);
                }
            } else {
                ConstGlobalPtr<bf16_t> wrow = as_global(
                    static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(r) * kW);
#pragma clang loop unroll(disable)
                for (uint32_t iter = 0u; iter < 4u; ++iter) {
                    const uint32_t ca = c0 + iter * 512u;
                    const uint32_t cb = ca + 256u;
                    const short8_t wa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(wrow + ca);
                    const short8_t wb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(wrow + cb);
                    auto acc_m = [&](uint32_t mi, float& dst) {
                        if (mi < mc) {
                            ConstGlobalPtr<bf16_t> in_m = in_g + (m0 + mi) * kW;
                            const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + ca);
                            const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + cb);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                dst += bf16_short(wa[j]) * bf16_short(xa[j]) +
                                       bf16_short(wb[j]) * bf16_short(xb[j]);
                            }
                        }
                    };
                    acc_m(0u, a0); acc_m(1u, a1); acc_m(2u, a2); acc_m(3u, a3);
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                a0 += __shfl_down(a0, off, 32);
                if (mc > 1u) a1 += __shfl_down(a1, off, 32);
                if (mc > 2u) a2 += __shfl_down(a2, off, 32);
                if (mc > 3u) a3 += __shfl_down(a3, off, 32);
            }
            if (lane == 0u) {
                s.red[0u * 8u + warp] = a0;
                if (mc > 1u) s.red[1u * 8u + warp] = a1;
                if (mc > 2u) s.red[2u * 8u + warp] = a2;
                if (mc > 3u) s.red[3u * 8u + warp] = a3;
            }
            lds_barrier();
            if (tid < mc * 2u) {
                const uint32_t mi = tid >> 1u;
                const uint32_t sub = tid & 1u;
                const uint32_t base = mi * 8u + sub * 4u;
                const float raw = __bfloat162float(__float2bfloat16(
                    s.red[base + 0u] + s.red[base + 1u] + s.red[base + 2u] + s.red[base + 3u]));
                const float v = raw * (1.0f / static_cast<float>(kHc));
                out_base[(m0 + mi) * 256u + rc * 2u + sub] = to_bf16(v / (1.0f + __expf(-v)));
            }
            lds_barrier();
        }
    }
}

__device__ __forceinline__ void bm_hc_down_wmma_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    bf16_t* out_base,
    float* yprime_split,
    uint32_t m_count,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    constexpr uint32_t kWLdsStride = 36u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_low4 = lane & 15u;
    const uint32_t k_half = lane >> 4u;
    const uint32_t r_sub = lane >> 2u;
    const uint32_t c_vec = (lane & 3u) * 8u;
    const bool is_i8 = uniform_bool(lw.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> in_g = as_global(in_base);
    const uint32_t num_tiles = (m_count + 15u) >> 4u;
    bf16_t* w_lds = s.u.exl3.w_lds + warp * (16u * kWLdsStride);
    uint8_t* wc_lds = reinterpret_cast<uint8_t*>(s.u.exl3.w_lds) + warp * (16u * kWLdsStride);

    for (uint32_t task = cta; task < 128u; task += active_grid()) {
        const uint32_t out_tile = task >> 3u;
        const uint32_t cta_ks = task & 7u;
        const uint32_t tile_row0 = out_tile * 16u;
        const uint32_t w_row_idx = tile_row0 + lane_low4;
        ConstGlobalPtr<bf16_t> wbf_tile = is_i8 ? nullptr : as_global(
            static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(tile_row0) * kW);
        ConstGlobalPtr<uint8_t> wc_tile = is_i8 ? as_global(
            static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(tile_row0) * kW) : nullptr;
        ConstGlobalPtr<uint16_t> ws_row = is_i8 ? as_global(
            static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(w_row_idx) * 256u) : nullptr;
        const uint32_t g0 = (cta_ks * 8u + warp) * 4u;

#pragma clang loop unroll(disable)
        for (uint32_t t0 = 0u; t0 < num_tiles; ++t0) {
            f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const uint32_t m_idx = t0 * 16u + lane_low4;
            const bool m_ok = (m_idx < m_count);
            ConstGlobalPtr<bf16_t> xrow = in_g + static_cast<uint64_t>(m_ok ? m_idx : 0u) * kW;
            if (is_i8) {
#pragma clang loop unroll(disable)
                for (uint32_t g = g0; g < g0 + 4u; ++g) {
                    const uint32_t ks0 = g * 32u;
                    const uint32_t ks1 = ks0 + 16u;
                    const uint2 w0 = load_g_u2(wc_tile + static_cast<uint64_t>(r_sub) * kW + ks0 + c_vec);
                    const uint2 w1 = load_g_u2(wc_tile + static_cast<uint64_t>(r_sub + 8u) * kW + ks0 + c_vec);
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(wc_lds + r_sub * kWLdsStride + c_vec);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(wc_lds + (r_sub + 8u) * kWLdsStride + c_vec);
                    d0[0] = w0.x; d0[1] = w0.y;
                    d1[0] = w1.x; d1[1] = w1.y;
                    __builtin_amdgcn_wave_barrier();
                    const uint8_t* wl_row = wc_lds + lane_low4 * kWLdsStride;
                    const short8_t aw0 = bm_load_i8_as_bf16_wmma_frag(wl_row, 0u, k_half);
                    const short8_t aw1 = bm_load_i8_as_bf16_wmma_frag(wl_row, 16u, k_half);
                    const float sw = f16_bits_to_f32(ws_row[g]);
                    const short8_t bx0 = m_ok ? bm_load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    const short8_t bx1 = m_ok ? bm_load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc[j] += ga[j] * sw;
                }
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t g = g0; g < g0 + 4u; ++g) {
                    const uint32_t ks0 = g * 32u;
                    const uint32_t ks1 = ks0 + 16u;
                    const short8_t w0 = *reinterpret_cast<ConstGlobalPtr<short8_t>>(
                        wbf_tile + static_cast<uint64_t>(r_sub) * kW + ks0 + c_vec);
                    const short8_t w1 = *reinterpret_cast<ConstGlobalPtr<short8_t>>(
                        wbf_tile + static_cast<uint64_t>(r_sub + 8u) * kW + ks0 + c_vec);
                    short4_t* d0 = reinterpret_cast<short4_t*>(w_lds + r_sub * kWLdsStride + c_vec);
                    short4_t* d1 = reinterpret_cast<short4_t*>(w_lds + (r_sub + 8u) * kWLdsStride + c_vec);
                    d0[0] = short4_t{w0[0], w0[1], w0[2], w0[3]};
                    d0[1] = short4_t{w0[4], w0[5], w0[6], w0[7]};
                    d1[0] = short4_t{w1[0], w1[1], w1[2], w1[3]};
                    d1[1] = short4_t{w1[4], w1[5], w1[6], w1[7]};
                    __builtin_amdgcn_wave_barrier();
                    const bf16_t* wl_row = w_lds + lane_low4 * kWLdsStride;
                    const short8_t aw0 = bm_load_bf16_wmma_frag(wl_row, 0u, k_half);
                    const short8_t aw1 = bm_load_bf16_wmma_frag(wl_row, 16u, k_half);
                    const short8_t bx0 = m_ok ? bm_load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    const short8_t bx1 = m_ok ? bm_load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aw0, bx0, acc);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aw1, bx1, acc);
                }
            }
            lds_barrier();
            float* lds = s.u.exl3.accum + warp * 256u + lane * 8u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) lds[j] = acc[j];
            lds_barrier();
            float sum = 0.0f;
#pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) sum += s.u.exl3.accum[w * 256u + tid];
            yprime_split[(t0 * 128u + out_tile * 8u + cta_ks) * 256u + tid] = sum;
            lds_barrier();
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
    for (uint32_t task = cta; task < 16u * num_tiles; task += active_grid()) {
        const uint32_t t = task >> 4u;
        const uint32_t ot = task & 15u;
        const uint32_t m0 = t * 16u;
        const uint32_t tile_m = (m_count - m0) > 16u ? 16u : (m_count - m0);
        const uint32_t m = tid >> 4u;
        const uint32_t o_in = tid & 15u;
        if (m < tile_m) {
            const uint32_t src_idx = is_i8
                ? ((((m >> 3u) << 4u) | o_in) * 8u + (m & 7u))
                : ((((o_in >> 3u) << 4u) | m) * 8u + (o_in & 7u));
            float tot = 0.0f;
#pragma unroll
            for (uint32_t sp = 0u; sp < 8u; ++sp) {
                tot += yprime_split[(t * 128u + ot * 8u + sp) * 256u + src_idx];
            }
            const float raw = __bfloat162float(__float2bfloat16(tot));
            const float v = raw * (1.0f / static_cast<float>(kHc));
            out_base[(m0 + m) * 256u + ot * 16u + o_in] = to_bf16(v / (1.0f + __expf(-v)));
        }
    }
}

__device__ __forceinline__ void bm_hc_up_mix_fast_m(
    const runtime::WeightSlot& lw,
    const bf16_t* hc_low,
    const bf16_t* normed,
    const float* q_scales,
    uint32_t inject_scale_off,
    bf16_t* inject_out,
    bf16_t* mixed_out,
    bool do_inject,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t global_warp = cta * 8u + warp;
    const bool is_i8 = uniform_bool(lw.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> wbf_base = is_i8 ? nullptr : as_global(
        static_cast<const bf16_t*>(lw.payload.bf16.data) + lane * 8u);
    ConstGlobalPtr<uint8_t> wcodes_base = is_i8 ? as_global(
        static_cast<const uint8_t*>(lw.payload.block.codes) + lane * 8u) : nullptr;
    ConstGlobalPtr<uint16_t> wscales_base = is_i8 ? as_global(
        static_cast<const uint16_t*>(lw.payload.block.scales) + (lane >> 2u)) : nullptr;
    short* hcl_lds = reinterpret_cast<short*>(s.u.exl3.accum);

    for (uint32_t m0 = 0u; m0 < m_count; m0 += 4u) {
        const uint32_t mc = (m_count - m0) > 4u ? 4u : (m_count - m0);
        for (uint32_t mi = 0u; mi < mc; ++mi) {
            hcl_lds[mi * 256u + tid] = static_cast<short>(hc_low[(m0 + mi) * 256u + tid].data);
        }
        lds_barrier();
        const short8_t xv0 = *reinterpret_cast<const short8_t*>(hcl_lds + 0u * 256u + lane * 8u);
        const short8_t xv1 = (mc > 1u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 1u * 256u + lane * 8u) : xv0;
        const short8_t xv2 = (mc > 2u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 2u * 256u + lane * 8u) : xv0;
        const short8_t xv3 = (mc > 3u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 3u * 256u + lane * 8u) : xv0;
        for (uint32_t i = global_warp; i < kH; i += active_grid() * 8u) {
            float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
            if (is_i8) {
                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint32_t r = h * kH + i;
                    const uint2 wi = load_g_u2(wcodes_base + static_cast<uint64_t>(r) * 256u);
                    const float sw = f16_bits_to_f32(wscales_base[static_cast<uint64_t>(r) * 8u]);
                    auto dot_i8 = [&](const short8_t& xv) -> float {
                        float am = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 4u; ++j) {
                            am += static_cast<float>(static_cast<int8_t>((wi.x >> (j * 8u)) & 0xFFu)) * bf16_short(xv[j]);
                            am += static_cast<float>(static_cast<int8_t>((wi.y >> (j * 8u)) & 0xFFu)) * bf16_short(xv[j + 4u]);
                        }
                        return am * sw;
                    };
                    auto fin_up = [&](uint32_t mi, float am, float& mix_acc) {
                        if (mi < mc) {
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                            if (lane == 0u) {
                                const bf16_t up_bf = to_bf16(am);
                                const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                                mix_acc += g * bf16_ptr(normed + (m0 + mi) * kW + r);
                            }
                        }
                    };
                    fin_up(0u, dot_i8(xv0), mix0);
                    fin_up(1u, mc > 1u ? dot_i8(xv1) : 0.0f, mix1);
                    fin_up(2u, mc > 2u ? dot_i8(xv2) : 0.0f, mix2);
                    fin_up(3u, mc > 3u ? dot_i8(xv3) : 0.0f, mix3);
                }
            } else {
                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint32_t r = h * kH + i;
                    const short8_t wv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(
                        wbf_base + static_cast<uint64_t>(r) * 256u);
                    auto dot_bf = [&](const short8_t& xv) -> float {
                        float am = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            am += bf16_short(wv[j]) * bf16_short(xv[j]);
                        return am;
                    };
                    auto fin_up = [&](uint32_t mi, float am, float& mix_acc) {
                        if (mi < mc) {
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                            if (lane == 0u) {
                                const bf16_t up_bf = to_bf16(am);
                                const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                                mix_acc += g * bf16_ptr(normed + (m0 + mi) * kW + r);
                            }
                        }
                    };
                    fin_up(0u, dot_bf(xv0), mix0);
                    fin_up(1u, mc > 1u ? dot_bf(xv1) : 0.0f, mix1);
                    fin_up(2u, mc > 2u ? dot_bf(xv2) : 0.0f, mix2);
                    fin_up(3u, mc > 3u ? dot_bf(xv3) : 0.0f, mix3);
                }
            }
            if (lane == 0u) {
                mixed_out[(m0 + 0u) * kH + i] = to_bf16(mix0 * (1.0f / static_cast<float>(kHc)));
                if (mc > 1u) mixed_out[(m0 + 1u) * kH + i] = to_bf16(mix1 * (1.0f / static_cast<float>(kHc)));
                if (mc > 2u) mixed_out[(m0 + 2u) * kH + i] = to_bf16(mix2 * (1.0f / static_cast<float>(kHc)));
                if (mc > 3u) mixed_out[(m0 + 3u) * kH + i] = to_bf16(mix3 * (1.0f / static_cast<float>(kHc)));
            }
        }
        if (m0 + 4u < m_count) lds_barrier();
    }
    if (do_inject) {
        bm_hc_inject_finish_m(q_scales, inject_scale_off, inject_out, m_count, cta, tid);
    }
}

__device__ __forceinline__ void bm_hc_up_mix_wmma_m(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const bf16_t* normed,
    const float* q_scales,
    uint32_t inject_scale_off,
    bf16_t* inject_out,
    bf16_t* mixed_out,
    bool do_inject,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    constexpr uint32_t kWLdsStride = 36u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_low4 = lane & 15u;
    const uint32_t k_half = lane >> 4u;
    const uint32_t r_sub = lane >> 2u;
    const uint32_t c_vec = (lane & 3u) * 8u;
    const uint32_t h = warp >> 1u;
    const uint32_t k_sp = warp & 1u;
    const bool is_i8 = uniform_bool(up_w.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> hcl_g = as_global(hc_low);
    const uint32_t num_tiles = (m_count + 15u) >> 4u;
    const uint32_t g0 = k_sp * 4u;
    bf16_t* w_lds = s.u.exl3.w_lds + warp * (16u * kWLdsStride);
    uint8_t* wc_lds = reinterpret_cast<uint8_t*>(s.u.exl3.w_lds) + warp * (16u * kWLdsStride);

    for (uint32_t task = cta; task < 128u; task += active_grid()) {
        const uint32_t i_base = task * 16u;
        const uint32_t tile_row0 = h * kH + i_base;
        const uint32_t w_row_idx = tile_row0 + lane_low4;
        ConstGlobalPtr<bf16_t> wbf_tile = is_i8 ? nullptr : as_global(
            static_cast<const bf16_t*>(up_w.payload.bf16.data) + static_cast<uint64_t>(tile_row0) * 256u);
        ConstGlobalPtr<uint8_t> wc_tile = is_i8 ? as_global(
            static_cast<const uint8_t*>(up_w.payload.block.codes) + static_cast<uint64_t>(tile_row0) * 256u) : nullptr;
        ConstGlobalPtr<uint16_t> ws_row = is_i8 ? as_global(
            static_cast<const uint16_t*>(up_w.payload.block.scales) + static_cast<uint64_t>(w_row_idx) * 8u) : nullptr;

#pragma clang loop unroll(disable)
        for (uint32_t t0 = 0u; t0 < num_tiles; ++t0) {
            f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const uint32_t m_idx = t0 * 16u + lane_low4;
            const bool m_ok = (m_idx < m_count);
            ConstGlobalPtr<bf16_t> xrow = hcl_g + static_cast<uint64_t>(m_ok ? m_idx : 0u) * 256u;
            if (is_i8) {
#pragma clang loop unroll(disable)
                for (uint32_t g = g0; g < g0 + 4u; ++g) {
                    const uint32_t ks0 = g * 32u;
                    const uint32_t ks1 = ks0 + 16u;
                    const uint2 w0 = load_g_u2(wc_tile + static_cast<uint64_t>(r_sub) * 256u + ks0 + c_vec);
                    const uint2 w1 = load_g_u2(wc_tile + static_cast<uint64_t>(r_sub + 8u) * 256u + ks0 + c_vec);
                    uint32_t* d0 = reinterpret_cast<uint32_t*>(wc_lds + r_sub * kWLdsStride + c_vec);
                    uint32_t* d1 = reinterpret_cast<uint32_t*>(wc_lds + (r_sub + 8u) * kWLdsStride + c_vec);
                    d0[0] = w0.x; d0[1] = w0.y;
                    d1[0] = w1.x; d1[1] = w1.y;
                    __builtin_amdgcn_wave_barrier();
                    const uint8_t* wl_row = wc_lds + lane_low4 * kWLdsStride;
                    const short8_t aw0 = bm_load_i8_as_bf16_wmma_frag(wl_row, 0u, k_half);
                    const short8_t aw1 = bm_load_i8_as_bf16_wmma_frag(wl_row, 16u, k_half);
                    const float sw = f16_bits_to_f32(ws_row[g]);
                    const short8_t bx0 = m_ok ? bm_load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    const short8_t bx1 = m_ok ? bm_load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) acc[j] += ga[j] * sw;
                }
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t g = g0; g < g0 + 4u; ++g) {
                    const uint32_t ks0 = g * 32u;
                    const uint32_t ks1 = ks0 + 16u;
                    const short8_t w0 = *reinterpret_cast<ConstGlobalPtr<short8_t>>(
                        wbf_tile + static_cast<uint64_t>(r_sub) * 256u + ks0 + c_vec);
                    const short8_t w1 = *reinterpret_cast<ConstGlobalPtr<short8_t>>(
                        wbf_tile + static_cast<uint64_t>(r_sub + 8u) * 256u + ks0 + c_vec);
                    short4_t* d0 = reinterpret_cast<short4_t*>(w_lds + r_sub * kWLdsStride + c_vec);
                    short4_t* d1 = reinterpret_cast<short4_t*>(w_lds + (r_sub + 8u) * kWLdsStride + c_vec);
                    d0[0] = short4_t{w0[0], w0[1], w0[2], w0[3]};
                    d0[1] = short4_t{w0[4], w0[5], w0[6], w0[7]};
                    d1[0] = short4_t{w1[0], w1[1], w1[2], w1[3]};
                    d1[1] = short4_t{w1[4], w1[5], w1[6], w1[7]};
                    __builtin_amdgcn_wave_barrier();
                    const bf16_t* wl_row = w_lds + lane_low4 * kWLdsStride;
                    const short8_t aw0 = bm_load_bf16_wmma_frag(wl_row, 0u, k_half);
                    const short8_t aw1 = bm_load_bf16_wmma_frag(wl_row, 16u, k_half);
                    const short8_t bx0 = m_ok ? bm_load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    const short8_t bx1 = m_ok ? bm_load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aw0, bx0, acc);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aw1, bx1, acc);
                }
            }
            lds_barrier();
            const uint32_t m0 = t0 * 16u;
            const uint32_t tile_m = (m_count - m0) > 16u ? 16u : (m_count - m0);
            float* lds = s.u.exl3.accum + warp * 256u + lane * 8u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) lds[j] = acc[j];
            lds_barrier();
            const uint32_t m = tid >> 4u;
            const uint32_t o_in = tid & 15u;
            if (m < tile_m) {
                const uint32_t src_idx = is_i8
                    ? ((((m >> 3u) << 4u) | o_in) * 8u + (m & 7u))
                    : ((((o_in >> 3u) << 4u) | m) * 8u + (o_in & 7u));
                float mix_acc = 0.0f;
#pragma unroll
                for (uint32_t hh = 0u; hh < kHc; ++hh) {
                    const float up_v = s.u.exl3.accum[(hh * 2u) * 256u + src_idx] +
                                       s.u.exl3.accum[(hh * 2u + 1u) * 256u + src_idx];
                    const bf16_t up_bf = to_bf16(up_v);
                    const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                    mix_acc += g * bf16_ptr(normed + (m0 + m) * kW + hh * kH + i_base + o_in);
                }
                mixed_out[(m0 + m) * kH + i_base + o_in] = to_bf16(mix_acc * (1.0f / static_cast<float>(kHc)));
            }
            lds_barrier();
        }
    }
    if (do_inject) {
        bm_hc_inject_finish_m(q_scales, inject_scale_off, inject_out, m_count, cta, tid);
    }
}

__device__ __forceinline__ void bm_top8_one_warp(
    const float* router_logits,
    int32_t* sel_expert,
    float* sel_weight,
    uint32_t* error_word,
    uint32_t lane) {
    float v[8];
    uint32_t non_finite = 0u;
    float best = -INFINITY;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t e = lane + i * 32u;
        const float raw = router_logits[e];
        if (!isfinite(raw)) ++non_finite;
        const float x = isfinite(raw) ? raw : -INFINITY;
        v[i] = x;
        if (x > best) best = x;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        non_finite += __shfl_xor(non_finite, off, 32);
        best = fmaxf(best, __shfl_xor(best, off, 32));
    }
    if (non_finite != 0u && lane == 0u && error_word != nullptr) {
        uint32_t expected = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE);
        uint32_t desired = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR);
        asm volatile("" : "+v"(expected), "+v"(desired));
        __scoped_atomic_compare_exchange_n(
            as_global(error_word), &expected,
            desired,
            false, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
    }
    if (!isfinite(best)) best = 0.0f;
    float sum = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        v[i] = expf(v[i] - best);
        sum += v[i];
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) sum += __shfl_xor(sum, off, 32);
    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) v[i] *= inv_sum;

    int32_t win_idx[kTopK];
    float win_val[kTopK];
#pragma unroll
    for (uint32_t j = 0u; j < kTopK; ++j) {
        float lv = -1.0f;
        int32_t li = static_cast<int32_t>(kE);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const int32_t e = static_cast<int32_t>(lane + i * 32u);
            if (better_router(v[i], e, lv, li)) {
                lv = v[i];
                li = e;
            }
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor(lv, off, 32);
            const int32_t oi = __shfl_xor(li, off, 32);
            if (better_router(ov, oi, lv, li)) {
                lv = ov;
                li = oi;
            }
        }
        if (lane == 0u) {
            win_idx[j] = li;
            win_val[j] = lv;
        }
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            if (static_cast<int32_t>(lane + i * 32u) == li) v[i] = -1.0f;
        }
    }
    if (lane == 0u) {
        float sel_sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) sel_sum += win_val[j];
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) {
            sel_expert[j] = win_idx[j];
            sel_weight[j] = sel_sum > 0.0f ? (win_val[j] / sel_sum) : 0.0f;
        }
        for (uint32_t i = 1u; i < kTopK; ++i) {
            const int32_t key_e = sel_expert[i];
            const float key_w = sel_weight[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && sel_expert[j] > key_e) {
                sel_expert[j + 1] = sel_expert[j];
                sel_weight[j + 1] = sel_weight[j];
                --j;
            }
            sel_expert[j + 1] = key_e;
            sel_weight[j + 1] = key_w;
        }
    }
}

__device__ __forceinline__ void bm_bf16_linear_all_ctas_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    uint32_t in_m_stride,
    bf16_t* out_base,
    uint32_t out_m_stride,
    uint32_t m_count,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t n = lw.rows;
    const uint32_t k = lw.cols;
    const bool is_i8 = uniform_bool(lw.format == kEncInt8W32);
    const bf16_t* wmat = is_i8 ? nullptr : static_cast<const bf16_t*>(lw.payload.bf16.data);
    const uint8_t* wc_mat = is_i8 ? static_cast<const uint8_t*>(lw.payload.block.codes) : nullptr;
    const __half* ws_mat = is_i8 ? static_cast<const __half*>(lw.payload.block.scales) : nullptr;
    const uint32_t scale_stride = k >> 5u;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t global_warp = cta * 8u + warp;
    for (uint32_t r = global_warp; r < n; r += active_grid() * 8u) {
        const bf16_t* wrow = is_i8 ? nullptr : (wmat + static_cast<uint64_t>(r) * k);
        const uint8_t* wc_row = is_i8 ? (wc_mat + static_cast<uint64_t>(r) * k) : nullptr;
        const __half* ws_row = is_i8 ? (ws_mat + static_cast<uint64_t>(r) * scale_stride) : nullptr;
#pragma clang loop unroll(disable)
        for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
            float am = 0.0f;
            const bf16_t* xin = in_base + static_cast<size_t>(m_i) * in_m_stride;
#pragma clang loop unroll(disable)
            for (uint32_t c = lane * 8u; c < k; c += 256u) {
                if (is_i8) {
                    const uint2 wi = *reinterpret_cast<const uint2*>(wc_row + c);
                    const float sw = __half2float(ws_row[c >> 5u]);
                    const short8_t xv = *reinterpret_cast<const short8_t*>(xin + c);
                    float ls = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        ls += static_cast<float>(static_cast<int8_t>((wi.x >> (j * 8u)) & 0xFFu)) * bf16_short(xv[j]);
                        ls += static_cast<float>(static_cast<int8_t>((wi.y >> (j * 8u)) & 0xFFu)) * bf16_short(xv[j + 4u]);
                    }
                    am += ls * sw;
                } else {
                    const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                    const short8_t xv = *reinterpret_cast<const short8_t*>(xin + c);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) am += bf16_short(wv[j]) * bf16_short(xv[j]);
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
            if (lane == 0u) out_base[static_cast<size_t>(m_i) * out_m_stride + r] = to_bf16(am);
        }
    }
}

__device__ __forceinline__ void bm_router_logits_m(
    const runtime::WeightSlot& rw,
    const bf16_t* post_norm,
    Qwen4_35bVerifyCtrl* vctrl,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bf16_t* wr_base = static_cast<const bf16_t*>(rw.payload.bf16.data);
    if (m_count > 4u) {
        const uint32_t num_m_tiles = (m_count + 15u) >> 4u;
        for (uint32_t task = cta; task < 16u * num_m_tiles; task += active_grid()) {
            const uint32_t m_tile = task >> 4u;
            const uint32_t out_tile = task & 15u;
            const uint32_t m0 = m_tile * 16u;
            const uint32_t tile_m = (m_count - m0) > 16u ? 16u : (m_count - m0);
            const uint32_t lane_low4 = lane & 15u;
            const uint32_t k_half = lane >> 4u;
            const bf16_t* wrow = wr_base + static_cast<uint64_t>(out_tile * 16u + lane_low4) * kH;
            const bool m_ok = (lane_low4 < tile_m);
            const bf16_t* xrow = post_norm + static_cast<uint64_t>(m0 + (m_ok ? lane_low4 : 0u)) * kH;
            f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const uint32_t kb0 = warp * 16u;
            for (uint32_t kb = kb0; kb < kb0 + 16u; ++kb) {
                const uint32_t ks = kb * 16u;
                const short8_t a = bm_load_bf16_wmma_frag(wrow, ks, k_half);
                const short8_t b = m_ok ? bm_load_bf16_wmma_frag(xrow, ks, k_half)
                                        : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
            }
            float* lds = s.u.exl3.accum + warp * 256u + lane * 8u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) lds[j] = acc[j];
            lds_barrier();
            const uint32_t m = tid >> 4u;
            const uint32_t o_in = tid & 15u;
            if (m < tile_m) {
                const uint32_t src_idx = (((o_in >> 3u) << 4u) | m) * 8u + (o_in & 7u);
                float tot = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) tot += s.u.exl3.accum[w * 256u + src_idx];
                vctrl->router_logits[m0 + m][out_tile * 16u + o_in] = tot;
            }
            lds_barrier();
        }
    } else {
        const uint32_t sub = warp >> 2u;
        const uint32_t sub_w = warp & 3u;
        for (uint32_t r_cta = cta; r_cta < 128u; r_cta += active_grid()) {
            const uint32_t e = r_cta * 2u + sub;
            const bf16_t* wr = wr_base + static_cast<uint64_t>(e) * kH;
            const uint32_t c0 = sub_w * 512u + lane * 8u;
            const uint32_t c1 = c0 + 256u;
            const short8_t wv0 = *reinterpret_cast<const short8_t*>(wr + c0);
            const short8_t wv1 = *reinterpret_cast<const short8_t*>(wr + c1);
            float acc[4]{0.f, 0.f, 0.f, 0.f};
            for (uint32_t m = 0u; m < m_count; ++m) {
                const bf16_t* pm = post_norm + m * kH;
                const short8_t xv0 = *reinterpret_cast<const short8_t*>(pm + c0);
                const short8_t xv1 = *reinterpret_cast<const short8_t*>(pm + c1);
                float am = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    am += bf16_short(wv0[j]) * bf16_short(xv0[j]) +
                          bf16_short(wv1[j]) * bf16_short(xv1[j]);
                acc[m] = am;
            }
            for (uint32_t m = 0u; m < m_count; ++m) {
                float am = acc[m];
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                    am += __shfl_down(am, off, 32);
                if (lane == 0u) s.red[warp] = am;
                lds_barrier();
                if (tid < 2u) {
                    const uint32_t b = tid * 4u;
                    vctrl->router_logits[m][r_cta * 2u + tid] =
                        s.red[b] + s.red[b + 1u] + s.red[b + 2u] + s.red[b + 3u];
                }
                lds_barrier();
            }
        }
    }
}

template <uint32_t kTpSize = 1u>
__device__ __forceinline__ void bm_draft_fp8_body(const mcu::McuBatchMtpDraftArgs& src_args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t cta = blockIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    constexpr uint32_t kDraftQHeads = (kTpSize == 2u) ? 8u : kBatchMtpQHeads;
    constexpr uint32_t kDraftKvHeads = (kTpSize == 2u) ? 1u : kBatchMtpKvHeads;
    constexpr uint32_t kDraftQProjCols = kDraftQHeads * 512u;
    constexpr uint32_t kDraftQTasks = kDraftQProjCols >> 7u;
    constexpr uint32_t kDraftKvProjCols = kDraftKvHeads * 256u;
    constexpr uint32_t kDraftKvBlocks = kDraftKvProjCols >> 7u;
    constexpr uint32_t kDraftAttnCols = kDraftQHeads * 256u;
    constexpr uint32_t kDraftInter = (kTpSize == 2u) ? 256u : kI;
    constexpr uint32_t kDraftInterBlocks = kDraftInter >> 7u;

    __shared__ Qwen4VerifySharedMem s;
    static_assert(sizeof(mcu::McuBatchMtpDraftArgs) <= sizeof(s.args_buf));
    static_assert(sizeof(mcu::McuBatchMtpDraftArgs) % 4u == 0u);
    {
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(&src_args);
        uint32_t* dp = reinterpret_cast<uint32_t*>(s.args_buf);
        for (uint32_t i = tid; i < sizeof(mcu::McuBatchMtpDraftArgs) / 4u; i += kThreads) {
            dp[i] = sp[i];
        }
        if (tid == 0u) {
            s.base_epoch = __scoped_atomic_load_n(&src_args.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            if constexpr (kTpSize == 2u) {
                s.tp_seq = (src_args.fg_my_flags != nullptr) ? tp_ld32_sys(src_args.fg_my_flags + 4u) : 0u;
            }
        }
    }
    lds_barrier();

    const mcu::McuBatchMtpDraftArgs& in_args =
        *reinterpret_cast<const mcu::McuBatchMtpDraftArgs*>(s.args_buf);

    const uint32_t m_count = uniform_u32(in_args.total_rows);
    const uint32_t active_slots = uniform_u32(in_args.active_slots);
    if (m_count == 0u || m_count > mcu::kBatchMtpMaxVerifyRows ||
        active_slots == 0u || active_slots > mcu::kBatchMtpMaxSlots) {
        return;
    }

    auto sc_bf16 = [&](size_t off) -> bf16_t* { return reinterpret_cast<bf16_t*>(in_args.scratch + off); };
    auto sc_f32 = [&](size_t off) -> float* { return reinterpret_cast<float*>(in_args.scratch + off); };
    auto sc_qc = [&]() -> uint32_t* { return reinterpret_cast<uint32_t*>(in_args.scratch + mcu::kBatchMtpDraftOffQCodes); };
    auto sc_qs = [&]() -> float* { return reinterpret_cast<float*>(in_args.scratch + mcu::kBatchMtpDraftOffQScales); };

    {
        const auto& ew = in_args.weights[in_args.w_embed];
        const bool is_i8 = (ew.format == kEncInt8W32);
        const bf16_t* p_en = static_cast<const bf16_t*>(in_args.params[in_args.p_enorm].device_ptr);
        const bf16_t* p_hn = static_cast<const bf16_t*>(in_args.params[in_args.p_hnorm].device_ptr);
        const uint32_t embed_tasks = m_count;
        const uint32_t hnorm_tasks = m_count * kHc;
        const uint32_t total_p1 = embed_tasks + hnorm_tasks + m_count;
        for (uint32_t t = cta; t < total_p1; t += active_grid()) {
            if (t < embed_tasks) {
                const uint32_t idx = t;
                const int32_t tok = in_args.token_ids[idx];
                bf16_t* dst = sc_bf16(mcu::kBatchMtpDraftOffEmbedNorm) + idx * kH;
                const uint32_t b0 = tid * 4u;
                const uint32_t b1 = b0 + kThreads * 4u;
                float x0[4], x1[4];
                if (is_i8) {
                    const size_t cs = ew.payload.block.codes_row_stride_bytes != 0u
                        ? ew.payload.block.codes_row_stride_bytes : kH;
                    const size_t ss = ew.payload.block.scale_row_stride_bytes != 0u
                        ? ew.payload.block.scale_row_stride_bytes : ((kH >> 5u) * 2u);
                    const int8_t* rc = static_cast<const int8_t*>(ew.payload.block.codes) + static_cast<size_t>(tok) * cs;
                    const uint16_t* rs = reinterpret_cast<const uint16_t*>(
                        static_cast<const uint8_t*>(ew.payload.block.scales) + static_cast<size_t>(tok) * ss);
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const bf16_t v0 = to_bf16(static_cast<float>(rc[b0 + j]) * f16_bits_to_f32(rs[b0 >> 5u]));
                        const bf16_t v1 = to_bf16(static_cast<float>(rc[b1 + j]) * f16_bits_to_f32(rs[b1 >> 5u]));
                        x0[j] = bf16_ptr(&v0);
                        x1[j] = bf16_ptr(&v1);
                    }
                } else {
                    const bf16_t* src = static_cast<const bf16_t*>(ew.payload.bf16.data) + static_cast<size_t>(tok) * kH;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        x0[j] = bf16_ptr(src + b0 + j);
                        x1[j] = bf16_ptr(src + b1 + j);
                    }
                }
                rmsnorm_2048_from_regs(x0, x1, *reinterpret_cast<const short4_t*>(p_en + b0),
                                       *reinterpret_cast<const short4_t*>(p_en + b1), dst, b0, b1, in_args.eps, s, tid);
            } else if (t < embed_tasks + hnorm_tasks) {
                const uint32_t rel = t - embed_tasks;
                const uint32_t m = rel >> 2u;
                const uint32_t h = rel & 3u;
                const uint32_t sl = static_cast<uint32_t>(in_args.row_slot[m]);
                const uint32_t hoff = static_cast<uint32_t>(in_args.row_hidden_off[m]);
                const bf16_t* src = in_args.slot_hidden_in_ptrs[sl] + static_cast<size_t>(hoff) * kW + h * kH;
                const bf16_t* w = p_hn + h * kH;
                bf16_t* dst = sc_bf16(mcu::kBatchMtpDraftOffNormed) + static_cast<size_t>(m) * kW + h * kH;
                const uint32_t b0 = tid * 4u;
                const uint32_t b1 = b0 + kThreads * 4u;
                float x0[4], x1[4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    x0[j] = bf16_ptr(src + b0 + j);
                    x1[j] = bf16_ptr(src + b1 + j);
                }
                rmsnorm_2048_from_regs(x0, x1, *reinterpret_cast<const short4_t*>(w + b0),
                                       *reinterpret_cast<const short4_t*>(w + b1), dst, b0, b1, in_args.eps, s, tid);
            } else if (tid < 32u) {
                const uint32_t m = t - (embed_tasks + hnorm_tasks);
                const uint32_t pos_m = in_args.positions[m];
                const double freq = in_args.rope_has_inv_freq && in_args.rope_inv_freq != nullptr
                    ? in_args.rope_inv_freq[tid]
                    : 1.0 / pow(static_cast<double>(in_args.rope_theta), static_cast<double>(tid) / 32.0);
                double sn = 0.0, cs = 0.0;
                sincos(static_cast<double>(pos_m) * freq, &sn, &cs);
                in_args.verify_ctrl->qsa_rope_cos[m][tid] = static_cast<float>(cs) * in_args.rope_attention_factor;
                in_args.verify_ctrl->qsa_rope_sin[m][tid] = static_cast<float>(sn) * in_args.rope_attention_factor;
            }
            if (t + active_grid() < total_p1) lds_barrier();
        }
    }
    grid_barrier(in_args.ctrl, s.base_epoch, tid);

    {
        const auto& w_fe = in_args.weights[in_args.w_fc_embed];
        const auto& w_fh = in_args.weights[in_args.w_fc_hidden];
        const bf16_t* e_norm = sc_bf16(mcu::kBatchMtpDraftOffEmbedNorm);
        const bf16_t* h_norm = sc_bf16(mcu::kBatchMtpDraftOffNormed);
        bf16_t* e_proj = sc_bf16(mcu::kBatchMtpDraftOffEmbedProj);
        bf16_t* hyper_a = sc_bf16(mcu::kBatchMtpDraftOffHyperA);
        if (w_fe.format == kEncBf16 && w_fh.format == kEncBf16) {
            const bf16_t* fe_base = static_cast<const bf16_t*>(w_fe.payload.bf16.data);
            const bf16_t* fh_base = static_cast<const bf16_t*>(w_fh.payload.bf16.data);
            const uint32_t global_warp = cta * 8u + warp;
            for (uint32_t r = global_warp; r < kH; r += active_grid() * 8u) {
                const bf16_t* fer = fe_base + static_cast<uint64_t>(r) * kH;
                const bf16_t* fhr = fh_base + static_cast<uint64_t>(r) * kH;
                for (uint32_t m0 = 0u; m0 < m_count; m0 += 2u) {
                    const uint32_t mc = (m_count - m0) > 2u ? 2u : (m_count - m0);
                    float ep[2]{0.f, 0.f};
                    float hp[2][4]{};
#pragma clang loop unroll(disable)
                    for (uint32_t c = lane * 8u; c < kH; c += 256u) {
                        const short8_t wfe = *reinterpret_cast<const short8_t*>(fer + c);
                        const short8_t wfh = *reinterpret_cast<const short8_t*>(fhr + c);
                        for (uint32_t mi = 0u; mi < mc; ++mi) {
                            const uint32_t m = m0 + mi;
                            const short8_t xe = *reinterpret_cast<const short8_t*>(e_norm + m * kH + c);
                            float ae = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) ae += bf16_short(wfe[j]) * bf16_short(xe[j]);
                            ep[mi] += ae;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const short8_t xh = *reinterpret_cast<const short8_t*>(h_norm + m * kW + h * kH + c);
                                float ah = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) ah += bf16_short(wfh[j]) * bf16_short(xh[j]);
                                hp[mi][h] += ah;
                            }
                        }
                    }
                    for (uint32_t mi = 0u; mi < mc; ++mi) {
                        float ae = ep[mi];
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) ae += __shfl_down(ae, off, 32);
                        const bf16_t ep_bf = to_bf16(ae);
                        const float ep_f = bf16_ptr(&ep_bf);
#pragma unroll
                        for (uint32_t h = 0u; h < kHc; ++h) {
                            float ah = hp[mi][h];
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) ah += __shfl_down(ah, off, 32);
                            if (lane == 0u) {
                                const bf16_t hp_bf = to_bf16(ah);
                                hyper_a[(m0 + mi) * kW + h * kH + r] = to_bf16(ep_f + bf16_ptr(&hp_bf));
                            }
                        }
                    }
                }
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        } else {
            for (uint32_t gw = cta * 8u + warp; gw < 16u * m_count * (1u + kHc); gw += active_grid() * 8u) {
                const bool is_h = (gw >= 16u * m_count);
                const uint32_t rel = is_h ? (gw - 16u * m_count) : gw;
                const uint32_t row_id = rel >> 4u;
                const uint32_t qkc = rel & 15u;
                const auto& pw = is_h ? w_fh : w_fe;
                if (pw.format != kEncBf16) {
                    const bf16_t* qin = is_h ? (h_norm + row_id * kH) : (e_norm + row_id * kH);
                    quantize_128_chunk_suh(
                        qin, nullptr, static_cast<const uint16_t*>(pw.payload.exl3.suh),
                        qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
                }
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
            const uint32_t fe_ksplits = (w_fe.format != kEncBf16 && w_fe.rows == kH && w_fe.cols == kH) ? 2u : 1u;
            const uint32_t fh_ksplits =
                (w_fh.format != kEncBf16 && w_fh.rows == kH && w_fh.cols == kH && m_count <= 16u) ? 2u : 1u;
            float* const fe_yp = sc_f32(mcu::kBatchMtpDraftOffYprime);
            float* const fh_yp = fe_yp + static_cast<size_t>(mcu::kBatchMtpMaxVerifyRows) * (2u * kH);
            const uint32_t fe_tasks = 16u * fe_ksplits;
            const uint32_t fh_tasks = 16u * kHc * fh_ksplits;
            for (uint32_t task = cta; task < fe_tasks + fh_tasks; task += active_grid()) {
                if (task < fe_tasks) {
                    const uint32_t nb = task & 15u;
                    const uint32_t sp = task >> 4u;
                    const uint32_t kc0 = (fe_ksplits == 2u) ? (sp * 8u) : 0u;
                    const uint32_t kc1 = (fe_ksplits == 2u) ? ((sp + 1u) * 8u) : 16u;
                    if (tid < m_count) {
                        s.u.exl3.q_base_lds[tid] = tid * 16u;
                        s.u.exl3.in_off_lds[tid] = tid * kH;
                        s.u.exl3.out_off_lds[tid] = tid * kH;
                    }
                    lds_barrier();
                    bm_exec_exl3_task(w_fe, 0u, nb, m_count, kc0, kc1, sc_qc(), sc_qs(),
                                      e_norm, nullptr, fe_ksplits == 1u, e_proj,
                                      (fe_ksplits == 2u) ? (fe_yp + sp * kH + nb * 128u) : nullptr,
                                      (fe_ksplits == 2u) ? (2u * kH) : 128u, s, tid);
                } else {
                    const uint32_t t = task - fe_tasks;
                    const uint32_t sp = (fh_ksplits == 2u) ? (t >> 6u) : 0u;
                    const uint32_t rem = t & 63u;
                    const uint32_t h = rem >> 4u;
                    const uint32_t nb = rem & 15u;
                    const uint32_t kc0 = (fh_ksplits == 2u) ? (sp * 8u) : 0u;
                    const uint32_t kc1 = (fh_ksplits == 2u) ? ((sp + 1u) * 8u) : 16u;
                    if (tid < m_count) {
                        s.u.exl3.q_base_lds[tid] = (m_count + tid * kHc + h) * 16u;
                        s.u.exl3.in_off_lds[tid] = tid * kW + h * kH;
                        s.u.exl3.out_off_lds[tid] = tid * kW + h * kH;
                    }
                    lds_barrier();
                    bm_exec_exl3_task(w_fh, 0u, nb, m_count, kc0, kc1, sc_qc(), sc_qs(),
                                      h_norm, nullptr, fh_ksplits == 1u, hyper_a,
                                      (fh_ksplits == 2u) ? (fh_yp + h * (2u * kH) + sp * kH + nb * 128u) : nullptr,
                                      (fh_ksplits == 2u) ? (kHc * 2u * kH) : 128u, s, tid);
                }
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
            const uint16_t* const fe_svh =
                (fe_ksplits == 2u) ? static_cast<const uint16_t*>(w_fe.payload.exl3.svh) : nullptr;
            const uint16_t* const fh_svh =
                (fh_ksplits == 2u) ? static_cast<const uint16_t*>(w_fh.payload.exl3.svh) : nullptr;
            for (uint32_t gw = cta * 8u + warp; gw < m_count * kHc * 16u; gw += active_grid() * 8u) {
                const uint32_t m = gw >> 6u;
                const uint32_t h = (gw >> 4u) & 3u;
                const uint32_t cb = gw & 15u;
                const uint32_t col0 = cb * 128u;
                const uint32_t c = col0 + lane * 4u;
                bf16_t ep_v[4], hp_v[4];
                if (fe_ksplits == 2u) {
                    const float* p = fe_yp + static_cast<size_t>(m) * (2u * kH);
                    bm_reduce_split2_128_bf16_vals(p, p + kH, fe_svh, col0, lane, ep_v);
                } else {
                    const short4_t ev = *reinterpret_cast<const short4_t*>(e_proj + m * kH + c);
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) ep_v[j] = bf16_t{static_cast<uint16_t>(ev[j])};
                }
                bf16_t* const dst = hyper_a + m * kW + h * kH;
                if (fh_ksplits == 2u) {
                    const float* p = fh_yp + static_cast<size_t>(m) * (kHc * 2u * kH) + h * (2u * kH);
                    bm_reduce_split2_128_bf16_vals(p, p + kH, fh_svh, col0, lane, hp_v);
                } else {
                    const short4_t hv = *reinterpret_cast<const short4_t*>(dst + c);
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) hp_v[j] = bf16_t{static_cast<uint16_t>(hv[j])};
                }
                short4_t out4;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    out4[j] = static_cast<short>(to_bf16(bf16_ptr(&ep_v[j]) + bf16_ptr(&hp_v[j])).data);
                }
                *reinterpret_cast<short4_t*>(dst + c) = out4;
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
    }

    bm_rmsnorm_groups_m(
        sc_bf16(mcu::kBatchMtpDraftOffHyperA), kW,
        static_cast<const bf16_t*>(in_args.params[in_args.p_attn_hc_norm].device_ptr),
        sc_bf16(mcu::kBatchMtpDraftOffNormed), kW,
        m_count, kHc, kH, in_args.eps, in_args.ctrl, s.base_epoch, s, cta, tid);
    bm_hc_inject_partials_m(
        in_args.weights[in_args.w_attn_hc_inject], sc_bf16(mcu::kBatchMtpDraftOffNormed),
        sc_qs(), mcu::kBatchMtpDraftInjectScaleOff, m_count, s, cta, tid);
    if (m_count > kQwen4_35bHcFastMaxM) {
        bm_hc_down_wmma_m(
            in_args.weights[in_args.w_attn_hc_down], sc_bf16(mcu::kBatchMtpDraftOffNormed),
            sc_bf16(mcu::kBatchMtpDraftOffHcLow), sc_f32(mcu::kBatchMtpDraftOffYprime),
            m_count, in_args.ctrl, s.base_epoch, s, cta, tid);
    } else {
        bm_hc_down_fast_m(
            in_args.weights[in_args.w_attn_hc_down], sc_bf16(mcu::kBatchMtpDraftOffNormed),
            sc_bf16(mcu::kBatchMtpDraftOffHcLow), m_count, s, cta, tid);
    }
    grid_barrier(in_args.ctrl, s.base_epoch, tid);
    if (m_count > kQwen4_35bHcFastMaxM) {
        bm_hc_up_mix_wmma_m(
            in_args.weights[in_args.w_attn_hc_up], sc_bf16(mcu::kBatchMtpDraftOffHcLow),
            sc_bf16(mcu::kBatchMtpDraftOffNormed), sc_qs(), mcu::kBatchMtpDraftInjectScaleOff,
            sc_bf16(mcu::kBatchMtpDraftOffInject), sc_bf16(mcu::kBatchMtpDraftOffMixed),
            true, m_count, s, cta, tid);
    } else {
        bm_hc_up_mix_fast_m(
            in_args.weights[in_args.w_attn_hc_up], sc_bf16(mcu::kBatchMtpDraftOffHcLow),
            sc_bf16(mcu::kBatchMtpDraftOffNormed), sc_qs(), mcu::kBatchMtpDraftInjectScaleOff,
            sc_bf16(mcu::kBatchMtpDraftOffInject), sc_bf16(mcu::kBatchMtpDraftOffMixed),
            true, m_count, s, cta, tid);
    }
    grid_barrier(in_args.ctrl, s.base_epoch, tid);

    {
        const uint32_t pq_count = 48u * m_count;
        for (uint32_t gw = cta * 8u + warp; gw < pq_count; gw += active_grid() * 8u) {
            const uint32_t slot_id = gw / (16u * m_count);
            const uint32_t rel = gw % (16u * m_count);
            const uint32_t m = rel >> 4u;
            const uint32_t qkc = rel & 15u;
            const uint32_t qw = (slot_id == 0u) ? in_args.w_q : ((slot_id == 1u) ? in_args.w_k : in_args.w_v);
            const auto& pw = in_args.weights[qw];
            if (pw.format != kEncBf16) {
                quantize_128_chunk_suh(
                    sc_bf16(mcu::kBatchMtpDraftOffMixed) + m * kH, nullptr,
                    static_cast<const uint16_t*>(pw.payload.exl3.suh),
                    qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
        const auto& wk = in_args.weights[in_args.w_k];
        const auto& wv = in_args.weights[in_args.w_v];
        const uint32_t k_ksplits = (wk.format != kEncBf16 && wk.rows == kDraftKvProjCols && wk.cols == kH) ? 2u : 1u;
        const uint32_t v_ksplits = (wv.format != kEncBf16 && wv.rows == kDraftKvProjCols && wv.cols == kH) ? 2u : 1u;
        const uint32_t k_tasks = kDraftKvBlocks * k_ksplits;
        const uint32_t v_tasks = kDraftKvBlocks * v_ksplits;
        float* const k_yp = sc_f32(mcu::kBatchMtpDraftOffYprime);
        float* const v_yp = k_yp + static_cast<size_t>(mcu::kBatchMtpMaxVerifyRows) * (2u * kDraftKvProjCols);
        for (uint32_t task = cta; task < kDraftQTasks + k_tasks + v_tasks; task += active_grid()) {
            uint32_t slot_id = 0u, nb = 0u, out_stride = kDraftQProjCols, kc0 = 0u, kc1 = 16u, pstride = 128u;
            bool do_rot = true;
            bf16_t* dst = sc_bf16(mcu::kBatchMtpDraftAttnOffQproj);
            float* pout = nullptr;
            uint32_t tw_idx = in_args.w_q;
            if (task < kDraftQTasks) {
                slot_id = 0u; nb = task; tw_idx = in_args.w_q;
                dst = sc_bf16(mcu::kBatchMtpDraftAttnOffQproj); out_stride = kDraftQProjCols;
            } else if (task < kDraftQTasks + k_tasks) {
                const uint32_t kt = task - kDraftQTasks;
                const uint32_t sp = (k_ksplits == 2u) ? (kt / kDraftKvBlocks) : 0u;
                slot_id = 1u; nb = kt % kDraftKvBlocks; tw_idx = in_args.w_k;
                dst = sc_bf16(mcu::kBatchMtpDraftAttnOffKraw); out_stride = kDraftKvProjCols;
                if (k_ksplits == 2u) {
                    kc0 = sp * 8u; kc1 = (sp + 1u) * 8u; do_rot = false;
                    pout = k_yp + sp * kDraftKvProjCols + nb * 128u; pstride = 2u * kDraftKvProjCols;
                }
            } else {
                const uint32_t vt = task - kDraftQTasks - k_tasks;
                const uint32_t sp = (v_ksplits == 2u) ? (vt / kDraftKvBlocks) : 0u;
                slot_id = 2u; nb = vt % kDraftKvBlocks; tw_idx = in_args.w_v;
                dst = sc_bf16(mcu::kBatchMtpDraftAttnOffVraw); out_stride = kDraftKvProjCols;
                if (v_ksplits == 2u) {
                    kc0 = sp * 8u; kc1 = (sp + 1u) * 8u; do_rot = false;
                    pout = v_yp + sp * kDraftKvProjCols + nb * 128u; pstride = 2u * kDraftKvProjCols;
                }
            }
            if (tid < m_count) {
                s.u.exl3.q_base_lds[tid] = slot_id * (16u * m_count) + tid * 16u;
                s.u.exl3.in_off_lds[tid] = tid * kH;
                s.u.exl3.out_off_lds[tid] = tid * out_stride;
            }
            lds_barrier();
            bm_exec_exl3_task(in_args.weights[tw_idx], 0u, nb, m_count, kc0, kc1,
                              sc_qc(), sc_qs(), sc_bf16(mcu::kBatchMtpDraftOffMixed), nullptr,
                              do_rot, dst, pout, pstride, s, tid);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
        if (k_ksplits == 2u || v_ksplits == 2u) {
            const uint16_t* const k_svh =
                (k_ksplits == 2u) ? static_cast<const uint16_t*>(wk.payload.exl3.svh) : nullptr;
            const uint16_t* const v_svh =
                (v_ksplits == 2u) ? static_cast<const uint16_t*>(wv.payload.exl3.svh) : nullptr;
            const uint32_t kv_pair_blocks = 2u * kDraftKvBlocks;
            for (uint32_t gw = cta * 8u + warp; gw < m_count * kv_pair_blocks; gw += active_grid() * 8u) {
                const uint32_t m = gw / kv_pair_blocks;
                const uint32_t rem = gw % kv_pair_blocks;
                const bool is_v = (rem >= kDraftKvBlocks);
                const uint32_t cb = is_v ? (rem - kDraftKvBlocks) : rem;
                if (!is_v && k_ksplits == 2u) {
                    const float* p = k_yp + static_cast<size_t>(m) * (2u * kDraftKvProjCols);
                    bm_reduce_split2_128_bf16(
                        p, p + kDraftKvProjCols, k_svh, cb * 128u, lane,
                        sc_bf16(mcu::kBatchMtpDraftAttnOffKraw) + m * kDraftKvProjCols);
                } else if (is_v && v_ksplits == 2u) {
                    const float* p = v_yp + static_cast<size_t>(m) * (2u * kDraftKvProjCols);
                    bm_reduce_split2_128_bf16(
                        p, p + kDraftKvProjCols, v_svh, cb * 128u, lane,
                        sc_bf16(mcu::kBatchMtpDraftAttnOffVraw) + m * kDraftKvProjCols);
                }
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
    }

    {
        const uint32_t total_qk = m_count * (kDraftQHeads + kDraftKvHeads);
        const bf16_t* qnw = static_cast<const bf16_t*>(in_args.params[in_args.p_q_norm].device_ptr);
        const bf16_t* knw = static_cast<const bf16_t*>(in_args.params[in_args.p_k_norm].device_ptr);
        for (uint32_t idx = cta; idx < total_qk; idx += active_grid()) {
            const uint32_t m = idx / (kDraftQHeads + kDraftKvHeads);
            const uint32_t sub = idx % (kDraftQHeads + kDraftKvHeads);
            const bool is_k = (sub >= kDraftQHeads);
            const uint32_t head = is_k ? (sub - kDraftQHeads) : sub;
            const bf16_t* src = is_k
                ? (sc_bf16(mcu::kBatchMtpDraftAttnOffKraw) + m * kDraftKvProjCols + head * kBatchMtpHeadDim)
                : (sc_bf16(mcu::kBatchMtpDraftAttnOffQproj) + m * kDraftQProjCols + head * 512u);
            const bf16_t* nw = is_k ? knw : qnw;
            const float x = bf16_ptr(src + tid);
            const float sum_sq = block_reduce_sum_256(x * x, s, tid);
            const float inv = rsqrtf(sum_sq / 256.0f + in_args.eps);
            const float normed = (x * inv) * (1.0f + bf16_ptr(nw + tid));
            s.red[tid] = normed;
            lds_barrier();
            float y = normed;
            if (tid < 64u) {
                const uint32_t pi = tid < 32u ? tid : (tid - 32u);
                const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
                const float c = in_args.verify_ctrl->qsa_rope_cos[m][pi];
                const float sn = in_args.verify_ctrl->qsa_rope_sin[m][pi];
                y = tid < 32u ? __fmaf_rn(normed, c, -__fmul_rn(s.red[partner], sn))
                              : __fmaf_rn(normed, c, __fmul_rn(s.red[partner], sn));
            }
            lds_barrier();
            const bf16_t y_bf = to_bf16(y);
            if (!is_k) {
                sc_bf16(mcu::kBatchMtpDraftAttnOffQrot)[m * kDraftAttnCols + head * kBatchMtpHeadDim + tid] = y_bf;
            } else {
                const float kf = bf16_ptr(&y_bf);
                const bf16_t v_bf = sc_bf16(mcu::kBatchMtpDraftAttnOffVraw)[m * kDraftKvProjCols + head * kBatchMtpHeadDim + tid];
                const float vf = bf16_ptr(&v_bf);
                float km = fabsf(kf);
                float vm = fabsf(vf);
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    km = fmaxf(km, __shfl_xor(km, off, 32));
                    vm = fmaxf(vm, __shfl_xor(vm, off, 32));
                }
                if (lane == 0u) {
                    s.red[warp] = km;
                    s.red[8u + warp] = vm;
                }
                lds_barrier();
                if (warp == 0u) {
                    float bkm = (lane < 8u) ? s.red[lane] : 0.0f;
                    float bvm = (lane < 8u) ? s.red[8u + lane] : 0.0f;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                        bkm = fmaxf(bkm, __shfl_xor(bkm, off, 32));
                        bvm = fmaxf(bvm, __shfl_xor(bvm, off, 32));
                    }
                    if (lane == 0u) {
                        s.red[16u] = (bkm == 0.0f) ? 1.0f : (bkm / kBatchMtpFp8Max);
                        s.red[17u] = (bvm == 0.0f) ? 1.0f : (bvm / kBatchMtpFp8Max);
                    }
                }
                lds_barrier();
                const float k_sc = s.red[16u];
                const float v_sc = s.red[17u];
                const uint32_t pos = in_args.positions[m];
                const uint32_t sl = static_cast<uint32_t>(in_args.row_slot[m]);
                const uint32_t lb = pos / in_args.page_tokens;
                const uint32_t off = pos % in_args.page_tokens;
                if (lb < in_args.block_table_stride && in_args.slot_block_tables[sl] != nullptr) {
                    const uint32_t pg = in_args.slot_block_tables[sl][lb];
                    if (pg < in_args.num_pages) {
                        const uint64_t elem = (static_cast<uint64_t>(pg) * in_args.page_tokens + off) *
                                                  (kDraftKvHeads * kBatchMtpHeadDim) +
                                              static_cast<uint64_t>(head) * kBatchMtpHeadDim;
                        in_args.fp8_k_pool[elem + tid] = bm_cvt_fp8(kf / k_sc);
                        in_args.fp8_v_pool[elem + tid] = bm_cvt_fp8(vf / v_sc);
                        if (tid == 0u) {
                            const size_t si = (static_cast<size_t>(pg) * in_args.page_tokens + off) *
                                                  kDraftKvHeads + head;
                            in_args.fp8_k_scale_pool[si] = k_sc;
                            in_args.fp8_v_scale_pool[si] = v_sc;
                        }
                    }
                }
            }
            if (idx + active_grid() < total_qk) lds_barrier();
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    {
        const uint32_t heads_total = m_count * kDraftQHeads;
        uint32_t splits = (heads_total < active_grid()) ? (active_grid() / heads_total) : 1u;
        if (splits > mcu::kBatchMtpDraftMaxAttnSplits) splits = mcu::kBatchMtpDraftMaxAttnSplits;
        if (splits == 0u) splits = 1u;
        const uint32_t total_attn = heads_total * splits;
        float* partials = sc_f32(mcu::kBatchMtpDraftAttnOffPartials);

        const float attn_scale = 0.0625f;
        for (uint32_t idx = cta; idx < total_attn; idx += active_grid()) {
            const uint32_t sp = idx % splits;
            const uint32_t mh = idx / splits;
            const uint32_t m = mh / kDraftQHeads;
            const uint32_t qh = mh % kDraftQHeads;
            const uint32_t kvh = qh >> 3u;
            const uint32_t sl = static_cast<uint32_t>(in_args.row_slot[m]);
            const uint32_t pos = in_args.positions[m];
            const uint32_t visible = pos + 1u;
            const uint32_t* bt = in_args.slot_block_tables[sl];
            const uint32_t kv_vf = in_args.slot_kv_valid_from[sl];
            const uint32_t sv = in_args.slot_sink_valid[sl];

            const bf16_t* q_ptr = sc_bf16(mcu::kBatchMtpDraftAttnOffQrot) + m * kDraftAttnCols + qh * kBatchMtpHeadDim + lane * 8u;
            float q_reg[8];
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] = bf16_ptr(q_ptr + j);

            float run_max = -INFINITY;
            float run_sum = 0.0f;
            float acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

            uint32_t sink_len = 0u;
            uint32_t win_beg = 0u;
            if (in_args.window_tokens != 0u) {
                const uint32_t sink_end =
                    sv != 0u ? ((in_args.sink_tokens + 3u) & ~3u) : 0u;
                sink_len = sink_end < visible ? sink_end : visible;
                uint32_t first_tok =
                    (visible > in_args.window_tokens) ? (visible - in_args.window_tokens) : 0u;
                if (kv_vf > first_tok) first_tok = kv_vf;
                if (first_tok > pos) first_tok = pos;
                const uint32_t first_aligned = first_tok & ~3u;
                win_beg = first_aligned > sink_len ? first_aligned : sink_len;
            }
            const uint32_t vis_count = sink_len + (visible - win_beg);
            const uint32_t tok_per_split = (vis_count + splits - 1u) / splits;
            const uint32_t u_beg = sp * tok_per_split;
            const uint32_t u_end = (u_beg + tok_per_split < vis_count) ? (u_beg + tok_per_split) : vis_count;

            for (uint32_t u = u_beg + warp; u < u_end; u += 8u) {
                const uint32_t t = (u < sink_len) ? u : (win_beg + (u - sink_len));
                const uint32_t lb = t / in_args.page_tokens;
                const uint32_t off = t % in_args.page_tokens;
                if (lb >= in_args.block_table_stride || bt == nullptr) continue;
                const uint32_t pg = bt[lb];
                if (pg >= in_args.num_pages) continue;
                const uint64_t elem = (static_cast<uint64_t>(pg) * in_args.page_tokens + off) *
                                          (kDraftKvHeads * kBatchMtpHeadDim) +
                                      static_cast<uint64_t>(kvh) * kBatchMtpHeadDim;
                const size_t si = (static_cast<size_t>(pg) * in_args.page_tokens + off) * kDraftKvHeads + kvh;
                const float ks = in_args.fp8_k_scale_pool[si];
                const float vs = in_args.fp8_v_scale_pool[si];
                const uint8_t* kp = in_args.fp8_k_pool + elem;
                const uint8_t* vp = in_args.fp8_v_pool + elem;
                const uint2 kw = *reinterpret_cast<const uint2*>(kp + lane * 8u);
                const uint2 vw_raw = *reinterpret_cast<const uint2*>(vp + lane * 8u);
                float k0, k1, k2, k3, k4, k5, k6, k7;
                bm_unpack_fp8_4(kw.x, k0, k1, k2, k3);
                bm_unpack_fp8_4(kw.y, k4, k5, k6, k7);
                float dot = q_reg[0] * k0 + q_reg[1] * k1 + q_reg[2] * k2 + q_reg[3] * k3 +
                            q_reg[4] * k4 + q_reg[5] * k5 + q_reg[6] * k6 + q_reg[7] * k7;
#pragma unroll
                for (uint32_t off_s = 16u; off_s > 0u; off_s >>= 1u) dot += __shfl_xor(dot, off_s, 32);
                const float score = dot * ks * attn_scale;
                const float next_max = fmaxf(run_max, score);
                const float alpha = __expf(run_max - next_max);
                const float w = __expf(score - next_max);
                const float vw = w * vs;
                run_sum = run_sum * alpha + w;
                run_max = next_max;
                float v0, v1, v2, v3, v4, v5, v6, v7;
                bm_unpack_fp8_4(vw_raw.x, v0, v1, v2, v3);
                bm_unpack_fp8_4(vw_raw.y, v4, v5, v6, v7);
                acc[0] = acc[0] * alpha + vw * v0;
                acc[1] = acc[1] * alpha + vw * v1;
                acc[2] = acc[2] * alpha + vw * v2;
                acc[3] = acc[3] * alpha + vw * v3;
                acc[4] = acc[4] * alpha + vw * v4;
                acc[5] = acc[5] * alpha + vw * v5;
                acc[6] = acc[6] * alpha + vw * v6;
                acc[7] = acc[7] * alpha + vw * v7;
            }

            if (lane == 0u) {
                s.red[warp] = run_max;
                s.red[8u + warp] = run_sum;
            }
            float* acc_lds = s.u.exl3.accum;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc_lds[warp * 256u + lane * 8u + j] = acc[j];
            lds_barrier();

            float gmax = -INFINITY;
            for (uint32_t w = 0u; w < 8u; ++w) gmax = fmaxf(gmax, s.red[w]);
            float gsum = 0.0f;
            float out_v = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float ws = s.red[8u + w];
                if (ws > 0.0f) {
                    const float sc = __expf(s.red[w] - gmax);
                    gsum += ws * sc;
                    out_v += acc_lds[w * 256u + tid] * sc;
                }
            }

            if (splits == 1u) {
                const float res = gsum > 0.0f ? (out_v / gsum) : 0.0f;
                const bf16_t g_bf = sc_bf16(mcu::kBatchMtpDraftAttnOffQproj)[m * kDraftQProjCols + qh * 512u + 256u + tid];
                const float gate = 1.0f / (1.0f + __expf(-bf16_ptr(&g_bf)));
                sc_bf16(mcu::kBatchMtpDraftAttnOffGated)[m * kDraftAttnCols + qh * 256u + tid] = to_bf16(res * gate);
            } else {
                float* p = partials + static_cast<size_t>(mh * splits + sp) * 258u;
                p[tid] = out_v;
                if (tid == 0u) {
                    p[256u] = gmax;
                    p[257u] = gsum;
                }
            }
            lds_barrier();
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);

        if (splits > 1u) {
            for (uint32_t mh = cta; mh < heads_total; mh += active_grid()) {
                const uint32_t m = mh / kDraftQHeads;
                const uint32_t qh = mh % kDraftQHeads;
                float gmax = -INFINITY;
                for (uint32_t sp = 0u; sp < splits; ++sp) {
                    gmax = fmaxf(gmax, partials[static_cast<size_t>(mh * splits + sp) * 258u + 256u]);
                }
                float gsum = 0.0f;
                float out_v = 0.0f;
                for (uint32_t sp = 0u; sp < splits; ++sp) {
                    const float* p = partials + static_cast<size_t>(mh * splits + sp) * 258u;
                    const float ps = p[257u];
                    if (ps > 0.0f) {
                        const float sc = __expf(p[256u] - gmax);
                        gsum += ps * sc;
                        out_v += p[tid] * sc;
                    }
                }
                const float res = gsum > 0.0f ? (out_v / gsum) : 0.0f;
                const bf16_t g_bf = sc_bf16(mcu::kBatchMtpDraftAttnOffQproj)[m * kDraftQProjCols + qh * 512u + 256u + tid];
                const float gate = 1.0f / (1.0f + __expf(-bf16_ptr(&g_bf)));
                sc_bf16(mcu::kBatchMtpDraftAttnOffGated)[m * kDraftAttnCols + qh * 256u + tid] = to_bf16(res * gate);
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
    }

    {
        const auto& wo = in_args.weights[in_args.w_o];
        const uint32_t o_kchunks = wo.cols >> 7u;
        const uint32_t o_nblocks = wo.rows >> 7u;
        const uint32_t o_ksplits = (kTpSize == 1u && wo.format != kEncBf16 && o_nblocks == 16u && o_kchunks == 32u) ? 4u : 1u;
        if (wo.format != kEncBf16) {
            for (uint32_t gw = cta * 8u + warp; gw < m_count * o_kchunks; gw += active_grid() * 8u) {
                const uint32_t m = gw / o_kchunks;
                const uint32_t qkc = gw % o_kchunks;
                quantize_128_chunk_suh(
                    sc_bf16(mcu::kBatchMtpDraftAttnOffGated) + m * wo.cols, nullptr,
                    static_cast<const uint16_t*>(wo.payload.exl3.suh),
                    qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
        float* yprime = sc_f32(mcu::kBatchMtpDraftOffYprime);
        for (uint32_t task = cta; task < o_nblocks * o_ksplits; task += active_grid()) {
            const uint32_t nb = task % o_nblocks;
            const uint32_t sp = task / o_nblocks;
            const uint32_t kc0 = (sp * o_kchunks) / o_ksplits;
            const uint32_t kc1 = ((sp + 1u) * o_kchunks) / o_ksplits;
            if (tid < m_count) {
                s.u.exl3.q_base_lds[tid] = tid * o_kchunks;
                s.u.exl3.in_off_lds[tid] = tid * wo.cols;
                s.u.exl3.out_off_lds[tid] = tid * kH;
            }
            lds_barrier();
            bm_exec_exl3_task(
                wo, 0u, nb, m_count, kc0, kc1, sc_qc(), sc_qs(),
                sc_bf16(mcu::kBatchMtpDraftAttnOffGated), nullptr, o_ksplits == 1u,
                sc_bf16(mcu::kBatchMtpDraftOffSublayer),
                yprime + sp * kH + nb * 128u, 16384u, s, tid);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
        if constexpr (kTpSize == 2u) {
            tp_allreduce_bf16_rows_ptrs(
                kTpSize, in_args.fg_my_inbox, in_args.fg_peer_inbox, in_args.fg_aborted,
                in_args.error_word, in_args.ctrl, sc_bf16(mcu::kBatchMtpDraftOffSublayer),
                m_count, s.base_epoch, s, cta, tid);
        }

        const bf16_t* mlp_nw = static_cast<const bf16_t*>(in_args.params[in_args.p_mlp_hc_norm].device_ptr);
        for (uint32_t idx = cta; idx < m_count * kHc; idx += active_grid()) {
            const uint32_t m = idx >> 2u;
            const uint32_t h = idx & 3u;
            const bf16_t* raw = sc_bf16(mcu::kBatchMtpDraftOffHyperA) + m * kW + h * kH;
            const bf16_t* inj = sc_bf16(mcu::kBatchMtpDraftOffInject) + m * 256u;
            bf16_t* nxt = sc_bf16(mcu::kBatchMtpDraftOffHyperB) + m * kW + h * kH;
            bf16_t* normed = sc_bf16(mcu::kBatchMtpDraftOffNormed) + m * kW + h * kH;
            const bf16_t* nw = mlp_nw + h * kH;
            const float inj_h = bf16_ptr(inj + h);
            if (o_ksplits > 1u) {
                const uint32_t c0 = warp * 128u + lane * 4u;
                const uint32_t c1 = c0 + kH / 2u;
                const float* yps = yprime + static_cast<size_t>(m) * 16384u;
                float4 s0{0.f, 0.f, 0.f, 0.f}, s1{0.f, 0.f, 0.f, 0.f};
                for (uint32_t sp = 0u; sp < o_ksplits; ++sp) {
                    const float4 p0 = *reinterpret_cast<const float4*>(yps + sp * kH + c0);
                    const float4 p1 = *reinterpret_cast<const float4*>(yps + sp * kH + c1);
                    s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
                    s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
                }
                exl3_detail::fwht128(s0.x, s0.y, s0.z, s0.w, lane);
                exl3_detail::fwht128(s1.x, s1.y, s1.z, s1.w, lane);
                const uint16_t* svh = static_cast<const uint16_t*>(wo.payload.exl3.svh);
                const bf16_t sb0[4] = {
                    to_bf16((s0.x * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 0u])),
                    to_bf16((s0.y * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 1u])),
                    to_bf16((s0.z * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 2u])),
                    to_bf16((s0.w * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 3u])),
                };
                const bf16_t sb1[4] = {
                    to_bf16((s1.x * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 0u])),
                    to_bf16((s1.y * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 1u])),
                    to_bf16((s1.z * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 2u])),
                    to_bf16((s1.w * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 3u])),
                };
                const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + c0);
                const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + c1);
                const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + c0);
                const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + c1);
                float xv0[4], xv1[4];
                short4_t n0, n1;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_ptr(&sb0[j]) * inj_h);
                    const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_ptr(&sb1[j]) * inj_h);
                    n0[j] = static_cast<short>(a0.data);
                    n1[j] = static_cast<short>(a1.data);
                    xv0[j] = bf16_ptr(&a0);
                    xv1[j] = bf16_ptr(&a1);
                }
                *reinterpret_cast<short4_t*>(nxt + c0) = n0;
                *reinterpret_cast<short4_t*>(nxt + c1) = n1;
                rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, c0, c1, in_args.eps, s, tid);
            } else {
                const bf16_t* sub = sc_bf16(mcu::kBatchMtpDraftOffSublayer) + m * kH;
                const uint32_t b0 = tid * 4u;
                const uint32_t b1 = b0 + kThreads * 4u;
                const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                const short4_t sub0 = *reinterpret_cast<const short4_t*>(sub + b0);
                const short4_t sub1 = *reinterpret_cast<const short4_t*>(sub + b1);
                const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                float xv0[4], xv1[4];
                short4_t n0, n1;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
                    const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
                    n0[j] = static_cast<short>(a0.data);
                    n1[j] = static_cast<short>(a1.data);
                    xv0[j] = bf16_ptr(&a0);
                    xv1[j] = bf16_ptr(&a1);
                }
                *reinterpret_cast<short4_t*>(nxt + b0) = n0;
                *reinterpret_cast<short4_t*>(nxt + b1) = n1;
                rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, in_args.eps, s, tid);
            }
            lds_barrier();
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    bm_hc_inject_partials_m(
        in_args.weights[in_args.w_mlp_hc_inject], sc_bf16(mcu::kBatchMtpDraftOffNormed),
        sc_qs(), mcu::kBatchMtpDraftInjectScaleOff, m_count, s, cta, tid);
    if (m_count > kQwen4_35bHcFastMaxM) {
        bm_hc_down_wmma_m(
            in_args.weights[in_args.w_mlp_hc_down], sc_bf16(mcu::kBatchMtpDraftOffNormed),
            sc_bf16(mcu::kBatchMtpDraftOffHcLow), sc_f32(mcu::kBatchMtpDraftOffYprime),
            m_count, in_args.ctrl, s.base_epoch, s, cta, tid);
    } else {
        bm_hc_down_fast_m(
            in_args.weights[in_args.w_mlp_hc_down], sc_bf16(mcu::kBatchMtpDraftOffNormed),
            sc_bf16(mcu::kBatchMtpDraftOffHcLow), m_count, s, cta, tid);
    }
    grid_barrier(in_args.ctrl, s.base_epoch, tid);
    if (m_count > kQwen4_35bHcFastMaxM) {
        bm_hc_up_mix_wmma_m(
            in_args.weights[in_args.w_mlp_hc_up], sc_bf16(mcu::kBatchMtpDraftOffHcLow),
            sc_bf16(mcu::kBatchMtpDraftOffNormed), sc_qs(), mcu::kBatchMtpDraftInjectScaleOff,
            sc_bf16(mcu::kBatchMtpDraftOffInject), sc_bf16(mcu::kBatchMtpDraftOffMixed),
            true, m_count, s, cta, tid);
    } else {
        bm_hc_up_mix_fast_m(
            in_args.weights[in_args.w_mlp_hc_up], sc_bf16(mcu::kBatchMtpDraftOffHcLow),
            sc_bf16(mcu::kBatchMtpDraftOffNormed), sc_qs(), mcu::kBatchMtpDraftInjectScaleOff,
            sc_bf16(mcu::kBatchMtpDraftOffInject), sc_bf16(mcu::kBatchMtpDraftOffMixed),
            true, m_count, s, cta, tid);
    }
    grid_barrier(in_args.ctrl, s.base_epoch, tid);

    const bool has_shared = (in_args.w_shared_gate_proj != runtime::kNoWeight);
    {
        const bf16_t* post_norm = sc_bf16(mcu::kBatchMtpDraftOffMixed);
        bm_router_logits_m(in_args.weights[in_args.w_router], post_norm, in_args.verify_ctrl, m_count, s, cta, tid);
        if (in_args.w_shared_gate != runtime::kNoWeight) {
            for (uint32_t m = cta; m < m_count; m += active_grid()) {
                if (warp == 0u) {
                    const bf16_t* ws = static_cast<const bf16_t*>(in_args.weights[in_args.w_shared_gate].payload.bf16.data);
                    const bf16_t* pm = post_norm + m * kH;
                    float sg = 0.0f;
                    for (uint32_t c = lane * 8u; c < kH; c += 256u) {
                        const short8_t wv = *reinterpret_cast<const short8_t*>(ws + c);
                        const short8_t xv = *reinterpret_cast<const short8_t*>(pm + c);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) sg += bf16_short(wv[j]) * bf16_short(xv[j]);
                    }
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) sg += __shfl_down(sg, off, 32);
                    if (lane == 0u) in_args.verify_ctrl->shared_logit[m] = sg;
                }
            }
        }
        if (has_shared) {
            for (uint32_t lc = cta; lc < m_count * 4u; lc += active_grid()) {
                const uint32_t m = lc >> 2u;
                const uint32_t hb = lc & 3u;
                const bool is_up = (hb >= 2u);
                const uint32_t kc = (hb & 1u) * 8u + warp;
                const auto& sw = in_args.weights[is_up ? in_args.w_shared_up_proj : in_args.w_shared_gate_proj];
                if (sw.format != kEncBf16) {
                    const uint32_t qslot = (is_up ? m_count * 16u : 0u) + m * 16u + kc;
                    quantize_128_chunk_suh(
                        post_norm + m * kH, nullptr,
                        static_cast<const uint16_t*>(sw.payload.exl3.suh),
                        kc, lane, true, sc_qc() + qslot * 32u, sc_qs() + qslot);
                }
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    const bool sg_split2 = has_shared &&
        in_args.weights[in_args.w_shared_gate_proj].format != kEncBf16 &&
        in_args.weights[in_args.w_shared_gate_proj].rows == kDraftInter &&
        in_args.weights[in_args.w_shared_gate_proj].cols == kH;
    const bool su_split2 = has_shared &&
        in_args.weights[in_args.w_shared_up_proj].format != kEncBf16 &&
        in_args.weights[in_args.w_shared_up_proj].rows == kDraftInter &&
        in_args.weights[in_args.w_shared_up_proj].cols == kH;
    float* const sg_yp = sc_f32(mcu::kBatchMtpDraftOffYprime);
    float* const su_yp = sg_yp + static_cast<size_t>(mcu::kBatchMtpMaxVerifyRows) * (2u * kDraftInter);
    {
        const uint32_t sg_tasks = has_shared ? (sg_split2 ? (2u * kDraftInterBlocks) : kDraftInterBlocks) : 0u;
        const uint32_t su_tasks = has_shared ? (su_split2 ? (2u * kDraftInterBlocks) : kDraftInterBlocks) : 0u;
        if (cta == 0u) {
            for (uint32_t m = warp; m < m_count; m += 8u) {
                bm_top8_one_warp(
                    in_args.verify_ctrl->router_logits[m],
                    in_args.verify_ctrl->sel_expert[m],
                    in_args.verify_ctrl->sel_weight[m], in_args.error_word, lane);
            }
            lds_barrier();
            group_verify_routes(*in_args.verify_ctrl, s.u.routes, m_count, tid);
            if (tid == 0u) {
                __scoped_atomic_store_n(&in_args.ctrl->queue_p1, active_grid(), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&in_args.ctrl->queue_p2, active_grid(), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
        } else if (has_shared && cta >= 1u && cta <= sg_tasks + su_tasks) {
            const bool is_up = (cta > sg_tasks);
            const uint32_t idx = is_up ? (cta - 1u - sg_tasks) : (cta - 1u);
            const bool split2 = is_up ? su_split2 : sg_split2;
            const uint32_t nb = idx % kDraftInterBlocks;
            const uint32_t sp = split2 ? (idx / kDraftInterBlocks) : 0u;
            const uint32_t kc0 = split2 ? (sp * 8u) : 0u;
            const uint32_t kc1 = split2 ? ((sp + 1u) * 8u) : 16u;
            const auto& sw = in_args.weights[is_up ? in_args.w_shared_up_proj : in_args.w_shared_gate_proj];
            if (tid < m_count) {
                s.u.exl3.q_base_lds[tid] = (is_up ? m_count * 16u : 0u) + tid * 16u;
                s.u.exl3.in_off_lds[tid] = tid * kH;
                s.u.exl3.out_off_lds[tid] = tid * kI;
            }
            lds_barrier();
            bm_exec_exl3_task(
                sw, 0u, nb, m_count, kc0, kc1, sc_qc(), sc_qs(),
                sc_bf16(mcu::kBatchMtpDraftOffMixed), nullptr, !split2,
                sc_bf16(is_up ? mcu::kBatchMtpDraftMoeOffSharedUp : mcu::kBatchMtpDraftMoeOffSharedGate),
                split2 ? ((is_up ? su_yp : sg_yp) + sp * kDraftInter + nb * 128u) : nullptr,
                split2 ? (2u * kDraftInter) : 128u, s, tid);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    {
        const uint32_t ucnt = in_args.verify_ctrl->unique_count;
        const auto& wg = in_args.weights[in_args.w_gate_experts];
        const auto& wu = in_args.weights[in_args.w_up_experts];
        const auto& wsd = in_args.weights[has_shared ? in_args.w_shared_down_proj : in_args.w_down_experts];
        if (has_shared && wsd.format == kEncBf16 && (sg_split2 || su_split2)) {
            const uint16_t* const sg_svh = sg_split2
                ? static_cast<const uint16_t*>(in_args.weights[in_args.w_shared_gate_proj].payload.exl3.svh)
                : nullptr;
            const uint16_t* const su_svh = su_split2
                ? static_cast<const uint16_t*>(in_args.weights[in_args.w_shared_up_proj].payload.exl3.svh)
                : nullptr;
            const uint32_t s_pair_blocks = 2u * kDraftInterBlocks;
            for (uint32_t gw = cta * 8u + warp; gw < m_count * s_pair_blocks; gw += active_grid() * 8u) {
                const uint32_t m = gw / s_pair_blocks;
                const uint32_t rem = gw % s_pair_blocks;
                const bool is_up = (rem >= kDraftInterBlocks);
                const uint32_t cb = is_up ? (rem - kDraftInterBlocks) : rem;
                if (!is_up && sg_split2) {
                    const float* p = sg_yp + static_cast<size_t>(m) * (2u * kDraftInter);
                    bm_reduce_split2_128_bf16(
                        p, p + kDraftInter, sg_svh, cb * 128u, lane,
                        sc_bf16(mcu::kBatchMtpDraftMoeOffSharedGate) + m * kI);
                } else if (is_up && su_split2) {
                    const float* p = su_yp + static_cast<size_t>(m) * (2u * kDraftInter);
                    bm_reduce_split2_128_bf16(
                        p, p + kDraftInter, su_svh, cb * 128u, lane,
                        sc_bf16(mcu::kBatchMtpDraftMoeOffSharedUp) + m * kI);
                }
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
        const uint32_t total_routed_pq = m_count * kTopK * 2u * 16u;
        const uint32_t total_sd_pq = (has_shared && wsd.format != kEncBf16) ? (m_count * kDraftInterBlocks) : 0u;
        const uint16_t* const sg_svh = sg_split2
            ? static_cast<const uint16_t*>(in_args.weights[in_args.w_shared_gate_proj].payload.exl3.svh)
            : nullptr;
        const uint16_t* const su_svh = su_split2
            ? static_cast<const uint16_t*>(in_args.weights[in_args.w_shared_up_proj].payload.exl3.svh)
            : nullptr;
        for (uint32_t gw = cta * 8u + warp; gw < total_routed_pq + total_sd_pq; gw += active_grid() * 8u) {
            if (gw < total_routed_pq) {
                const uint32_t pair_slot = gw >> 5u;
                const uint32_t rem = gw & 31u;
                const bool is_up = (rem >= 16u);
                const uint32_t qkc = rem & 15u;
                const uint32_t pm = pair_slot >> 3u;
                const uint32_t pk = pair_slot & 7u;
                const auto& pw = is_up ? wu : wg;
                if (pw.format != kEncBf16) {
                    const uint32_t exp_id = static_cast<uint32_t>(in_args.verify_ctrl->sel_expert[pm][pk]);
                    const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                        static_cast<const uint8_t*>(pw.payload.exl3.suh) +
                        static_cast<uint64_t>(exp_id) * pw.payload.exl3.suh_batch_stride_bytes);
                    quantize_128_chunk_suh(
                        sc_bf16(mcu::kBatchMtpDraftOffMixed) + pm * kH, nullptr, suh,
                        qkc, lane, false, sc_qc() + gw * 32u, sc_qs() + gw);
                }
            } else {
                const uint32_t srel = gw - total_routed_pq;
                const uint32_t m = srel / kDraftInterBlocks;
                const uint32_t qkc = srel % kDraftInterBlocks;
                const uint32_t col0 = qkc * 128u;
                bf16_t g_bf[4], u_bf[4];
                if (sg_split2) {
                    const float* p = sg_yp + static_cast<size_t>(m) * (2u * kDraftInter);
                    bm_reduce_split2_128_bf16_vals(p, p + kDraftInter, sg_svh, col0, lane, g_bf);
                } else {
                    const short4_t gv = *reinterpret_cast<const short4_t*>(
                        sc_bf16(mcu::kBatchMtpDraftMoeOffSharedGate) + m * kI + col0 + lane * 4u);
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) g_bf[j] = bf16_t{static_cast<uint16_t>(gv[j])};
                }
                if (su_split2) {
                    const float* p = su_yp + static_cast<size_t>(m) * (2u * kDraftInter);
                    bm_reduce_split2_128_bf16_vals(p, p + kDraftInter, su_svh, col0, lane, u_bf);
                } else {
                    const short4_t uv = *reinterpret_cast<const short4_t*>(
                        sc_bf16(mcu::kBatchMtpDraftMoeOffSharedUp) + m * kI + col0 + lane * 4u);
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) u_bf[j] = bf16_t{static_cast<uint16_t>(uv[j])};
                }
                bm_quantize_128_chunk_suh_swiglu_vals(
                    g_bf, u_bf, static_cast<const uint16_t*>(wsd.payload.exl3.suh),
                    qkc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);

        const uint32_t routed_tasks = ucnt * (2u * kDraftInterBlocks);
        const uint32_t shared_tasks = has_shared ? 16u : 0u;
        const uint32_t total_p1 = routed_tasks + shared_tasks;
        const bool use_dyn = uniform_bool(total_p1 > active_grid());
        auto next_p1 = [&](uint32_t cur) -> uint32_t {
            if (use_dyn) {
                if (tid == 0u) {
                    s.tile = __scoped_atomic_fetch_add(&in_args.ctrl->queue_p1, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
                lds_barrier();
                return uniform_u32(s.tile);
            }
            return cur + active_grid();
        };
        for (uint32_t task = cta; task < total_p1; task = next_p1(task)) {
            if (task < routed_tasks) {
                const uint32_t u = task / (2u * kDraftInterBlocks);
                const uint32_t sub = task % (2u * kDraftInterBlocks);
                const bool is_up = (sub >= kDraftInterBlocks);
                const uint32_t nb = is_up ? (sub - kDraftInterBlocks) : sub;
                const uint32_t m_cnt = in_args.verify_ctrl->unique_pair_count[u];
                const uint32_t exp_id = static_cast<uint32_t>(in_args.verify_ctrl->unique_expert_id[u]);
                if (tid < m_cnt) {
                    const uint32_t pm = in_args.verify_ctrl->unique_pair_m[u][tid];
                    const uint32_t pk = in_args.verify_ctrl->unique_pair_k[u][tid];
                    const uint32_t ps = pm * kTopK + pk;
                    s.u.exl3.q_base_lds[tid] = (ps * 2u + (is_up ? 1u : 0u)) * 16u;
                    s.u.exl3.in_off_lds[tid] = pm * kH;
                    s.u.exl3.out_off_lds[tid] = ps * kI;
                }
                lds_barrier();
                bm_exec_exl3_task(
                    is_up ? wu : wg, exp_id, nb, m_cnt, 0u, 16u, sc_qc(), sc_qs(),
                    sc_bf16(mcu::kBatchMtpDraftOffMixed), nullptr, true,
                    sc_bf16(is_up ? mcu::kBatchMtpDraftMoeOffRoutedUp : mcu::kBatchMtpDraftMoeOffRoutedGate),
                    nullptr, 128u, s, tid);
            } else {
                const uint32_t nb = task - routed_tasks;
                if (tid < m_count) {
                    s.u.exl3.q_base_lds[tid] = total_routed_pq + tid * kDraftInterBlocks;
                    s.u.exl3.in_off_lds[tid] = tid * kI;
                    s.u.exl3.out_off_lds[tid] = tid * kH;
                }
                lds_barrier();
                bm_exec_exl3_task(
                    wsd, 0u, nb, m_count, 0u, kDraftInterBlocks, sc_qc(), sc_qs(),
                    sc_bf16(mcu::kBatchMtpDraftMoeOffSharedGate),
                    sc_bf16(mcu::kBatchMtpDraftMoeOffSharedUp),
                    true, sc_bf16(mcu::kBatchMtpDraftMoeOffSharedOut), nullptr, 128u, s, tid);
            }
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    {
        const uint32_t ucnt = in_args.verify_ctrl->unique_count;
        const auto& wd = in_args.weights[in_args.w_down_experts];
        if (wd.format != kEncBf16) {
            const uint32_t p2_pq = m_count * kTopK * kDraftInterBlocks;
            for (uint32_t gw = cta * 8u + warp; gw < p2_pq; gw += active_grid() * 8u) {
                const uint32_t ps = gw / kDraftInterBlocks;
                const uint32_t qkc = gw % kDraftInterBlocks;
                const uint32_t pm = ps / kTopK;
                const uint32_t pk = ps % kTopK;
                const uint32_t exp_id = static_cast<uint32_t>(in_args.verify_ctrl->sel_expert[pm][pk]);
                const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(wd.payload.exl3.suh) +
                    static_cast<uint64_t>(exp_id) * wd.payload.exl3.suh_batch_stride_bytes);
                bm_quantize_128_chunk_suh_swiglu(
                    sc_bf16(mcu::kBatchMtpDraftMoeOffRoutedGate) + ps * kI,
                    sc_bf16(mcu::kBatchMtpDraftMoeOffRoutedUp) + ps * kI,
                    suh, qkc, lane, false, sc_qc() + gw * 32u, sc_qs() + gw);
            }
            grid_barrier(in_args.ctrl, s.base_epoch, tid);
        }
        const uint32_t p2_tasks = ucnt * 16u;
        const bool use_dyn = uniform_bool(p2_tasks > active_grid());
        auto next_p2 = [&](uint32_t cur) -> uint32_t {
            if (use_dyn) {
                if (tid == 0u) {
                    s.tile = __scoped_atomic_fetch_add(&in_args.ctrl->queue_p2, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
                lds_barrier();
                return uniform_u32(s.tile);
            }
            return cur + active_grid();
        };
        for (uint32_t task = cta; task < p2_tasks; task = next_p2(task)) {
            const uint32_t u = task >> 4u;
            const uint32_t nb = task & 15u;
            const uint32_t m_cnt = in_args.verify_ctrl->unique_pair_count[u];
            const uint32_t exp_id = static_cast<uint32_t>(in_args.verify_ctrl->unique_expert_id[u]);
            if (tid < m_cnt) {
                const uint32_t pm = in_args.verify_ctrl->unique_pair_m[u][tid];
                const uint32_t pk = in_args.verify_ctrl->unique_pair_k[u][tid];
                const uint32_t ps = pm * kTopK + pk;
                s.u.exl3.q_base_lds[tid] = ps * kDraftInterBlocks;
                s.u.exl3.in_off_lds[tid] = ps * kI;
                s.u.exl3.out_off_lds[tid] = ps * kH;
            }
            lds_barrier();
            bm_exec_exl3_task(
                wd, exp_id, nb, m_cnt, 0u, kDraftInterBlocks, sc_qc(), sc_qs(),
                sc_bf16(mcu::kBatchMtpDraftMoeOffRoutedGate),
                sc_bf16(mcu::kBatchMtpDraftMoeOffRoutedUp),
                true, sc_bf16(mcu::kBatchMtpDraftMoeOffRoutedOut), nullptr, 128u, s, tid);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    {
        for (uint32_t idx = cta; idx < active_slots * 8u; idx += active_grid()) {
            const uint32_t sl = idx >> 3u;
            const uint32_t m = in_args.slot_last_row[sl];
            const uint32_t f = (idx & 7u) * kThreads + tid;
            float acc = 0.0f;
#pragma unroll
            for (uint32_t k = 0u; k < kTopK; ++k) {
                const float w = in_args.verify_ctrl->sel_weight[m][k];
                const bf16_t* eo = sc_bf16(mcu::kBatchMtpDraftMoeOffRoutedOut) + (m * kTopK + k) * kH;
                acc += bf16_ptr(eo + f) * w;
            }
            if (has_shared) {
                const float sg = in_args.verify_ctrl->shared_logit[m];
                const float gate = 1.0f / (1.0f + __expf(-sg));
                acc += bf16_ptr(sc_bf16(mcu::kBatchMtpDraftMoeOffSharedOut) + m * kH + f) * gate;
            }
            sc_bf16(mcu::kBatchMtpDraftOffSublayer)[sl * kH + f] = to_bf16(acc);
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
        if constexpr (kTpSize == 2u) {
            tp_allreduce_bf16_rows_ptrs(
                kTpSize, in_args.fg_my_inbox, in_args.fg_peer_inbox, in_args.fg_aborted,
                in_args.error_word, in_args.ctrl, sc_bf16(mcu::kBatchMtpDraftOffSublayer),
                active_slots, s.base_epoch, s, cta, tid);
        }

        const bf16_t* mixer_nw = static_cast<const bf16_t*>(in_args.params[in_args.p_mixer_norm].device_ptr);
        for (uint32_t idx = cta; idx < active_slots * kHc; idx += active_grid()) {
            const uint32_t sl = idx >> 2u;
            const uint32_t m = in_args.slot_last_row[sl];
            const uint32_t h = idx & 3u;
            const bf16_t* raw = sc_bf16(mcu::kBatchMtpDraftOffHyperB) + m * kW + h * kH;
            const bf16_t* sub = sc_bf16(mcu::kBatchMtpDraftOffSublayer) + sl * kH;
            const bf16_t* inj = sc_bf16(mcu::kBatchMtpDraftOffInject) + m * 256u;
            bf16_t* wide_dst = in_args.wide_hidden_out + sl * kW + h * kH;
            const float inj_h = bf16_ptr(inj + h);
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
            const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
            const short4_t sub0 = *reinterpret_cast<const short4_t*>(sub + b0);
            const short4_t sub1 = *reinterpret_cast<const short4_t*>(sub + b1);
            const bf16_t* nw = mixer_nw + h * kH;
            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
            float xv0[4], xv1[4];
            short4_t n0, n1;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
                n0[j] = static_cast<short>(a0.data);
                n1[j] = static_cast<short>(a1.data);
                xv0[j] = bf16_ptr(&a0);
                xv1[j] = bf16_ptr(&a1);
            }
            *reinterpret_cast<short4_t*>(wide_dst + b0) = n0;
            *reinterpret_cast<short4_t*>(wide_dst + b1) = n1;
            bf16_t* normed = sc_bf16(mcu::kBatchMtpDraftOffNormed) + sl * kW + h * kH;
            rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, in_args.eps, s, tid);
            lds_barrier();
        }
        grid_barrier(in_args.ctrl, s.base_epoch, tid);
    }

    if (active_slots > kQwen4_35bHcFastMaxM) {
        bm_hc_down_wmma_m(
            in_args.weights[in_args.w_mixer_down], sc_bf16(mcu::kBatchMtpDraftOffNormed),
            sc_bf16(mcu::kBatchMtpDraftOffHcLow), sc_f32(mcu::kBatchMtpDraftOffYprime),
            active_slots, in_args.ctrl, s.base_epoch, s, cta, tid);
    } else {
        bm_hc_down_fast_m(
            in_args.weights[in_args.w_mixer_down], sc_bf16(mcu::kBatchMtpDraftOffNormed),
            sc_bf16(mcu::kBatchMtpDraftOffHcLow), active_slots, s, cta, tid);
    }
    grid_barrier(in_args.ctrl, s.base_epoch, tid);
    if (active_slots > kQwen4_35bHcFastMaxM) {
        bm_hc_up_mix_wmma_m(
            in_args.weights[in_args.w_mixer_up], sc_bf16(mcu::kBatchMtpDraftOffHcLow),
            sc_bf16(mcu::kBatchMtpDraftOffNormed), sc_qs(), mcu::kBatchMtpDraftInjectScaleOff,
            nullptr, in_args.final_hidden_out,
            false, active_slots, s, cta, tid);
    } else {
        bm_hc_up_mix_fast_m(
            in_args.weights[in_args.w_mixer_up], sc_bf16(mcu::kBatchMtpDraftOffHcLow),
            sc_bf16(mcu::kBatchMtpDraftOffNormed), sc_qs(), mcu::kBatchMtpDraftInjectScaleOff,
            nullptr, in_args.final_hidden_out,
            false, active_slots, s, cta, tid);
    }
    if constexpr (kTpSize == 2u) {
        if (cta == 0u && tid == 0u && in_args.fg_my_flags != nullptr) {
            tp_st32_sys(in_args.fg_my_flags + 4u, s.tp_seq);
            tp_wait_stores();
        }
    }
}

template <bool kTreeM13 = false>
__device__ __forceinline__ void bm_run_ple_tail(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    bf16_t* hyper_cur,
    bf16_t* hyper_nxt,
    uint32_t m_count,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    uint8_t* ple_base = args.scratch + kQwen4_35bVerifyOffUnion;
    auto ple_m = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(ple_base + m * kQwen4_35bVerifyPleTokStride + off);
    };
    const bf16_t* nk_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_key].device_ptr);
    const bf16_t* nq_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_query].device_ptr);

    bm_rmsnorm_groups_m(
        ple_m(0u, kQwen4_35bVerifyPleOffKey), kQwen4_35bVerifyPleTokStride / 2u, nk_w,
        ple_m(0u, kQwen4_35bVerifyPleOffKeyNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);
    bm_rmsnorm_groups_m(
        hyper_cur, kW, nq_w,
        ple_m(0u, kQwen4_35bVerifyPleOffQueryNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);

    for (uint32_t idx = cta; idx < m_count * kHc; idx += active_grid()) {
        const uint32_t m = idx >> 2u;
        const uint32_t h = idx & 3u;
        const bf16_t* kp = ple_m(m, kQwen4_35bVerifyPleOffKeyNorm) + h * kH;
        const bf16_t* qp = ple_m(m, kQwen4_35bVerifyPleOffQueryNorm) + h * kH;
        float acc = 0.0f;
        for (uint32_t i = tid; i < kH; i += kThreads) acc += bf16_ptr(kp + i) * bf16_ptr(qp + i);
        const float dot = block_reduce_sum_256(acc, s, tid);
        if (tid == 0u) {
            const float dot_bf = __bfloat162float(__float2bfloat16(dot));
            const float scaled = __bfloat162float(__float2bfloat16(dot_bf * (1.0f / sqrtf(2048.0f))));
            const float mag = fabsf(scaled);
            const float root = sqrtf(mag > 1.0e-6f ? mag : 1.0e-6f);
            const float sign = scaled < 0.0f ? -1.0f : (scaled > 0.0f ? 1.0f : 0.0f);
            ple_m(m, kQwen4_35bVerifyPleOffDotGate)[h] = to_bf16(sign * root);
        }
        if (idx + active_grid() < m_count * kHc) lds_barrier();
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    for (uint32_t idx = cta; idx < m_count * 8u; idx += active_grid()) {
        const uint32_t m = idx >> 3u;
        const uint32_t i = (idx & 7u) * kThreads + tid;
        const bf16_t* ple_val = ple_m(m, kQwen4_35bVerifyPleOffVal);
        const bf16_t* ple_dot = ple_m(m, kQwen4_35bVerifyPleOffDotGate);
        bf16_t* ple_bcast = ple_m(m, kQwen4_35bVerifyPleOffBcast);
        const float v = bf16_ptr(ple_val + i);
#pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            const float sig = 1.0f / (1.0f + expf(-bf16_ptr(ple_dot + h)));
            ple_bcast[h * kH + i] = to_bf16(v * sig);
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const bf16_t* nc_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_conv].device_ptr);
    bm_rmsnorm_groups_m(
        ple_m(0u, kQwen4_35bVerifyPleOffBcast), kQwen4_35bVerifyPleTokStride / 2u, nc_w,
        ple_m(0u, kQwen4_35bVerifyPleOffConvNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);

    const uint32_t run_count = args.verify_ctrl->run_count;
    for (uint32_t tc = cta; tc < run_count * 32u; tc += active_grid()) {
        const uint32_t r_idx = tc >> 5u;
        const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
        if (run_slot >= args.ple_conv_max_sequences || args.ple_conv_state_base == nullptr) continue;
        const uint32_t ch = (tc & 31u) * kThreads + tid;
        bf16_t* state = args.ple_conv_state_base +
            static_cast<uint64_t>(run_slot) * args.ple_conv_slot_stride +
            static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_layer_stride;
        float hist[kQwen4_35bPleConvHist];
#pragma unroll
        for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
            hist[i] = bf16_ptr(state + static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch);
        const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_ple_conv].device_ptr) +
                           static_cast<uint64_t>(ch) * 4u;
        const float w0 = bf16_ptr(cw + 0u);
        const float w1 = bf16_ptr(cw + 1u);
        const float w2 = bf16_ptr(cw + 2u);
        const float w3 = bf16_ptr(cw + 3u);
        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        if constexpr (kTreeM13) {
            for (uint32_t step = 0u; step < kQwen4_35bTreeM13Rows; ++step) {
                const uint32_t m = kQwen4_35bTreeM13DfsOrder[step];
                if (m == 2u || m == 3u) {
#pragma unroll
                    for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
                        hist[i] = bf16_ptr(&s.u.ple_tree_snap[0][i][tid]);
                } else if (m == 5u || m == 6u || m == 8u || m == 9u || m == 11u || m == 12u) {
#pragma unroll
                    for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
                        hist[i] = bf16_ptr(&s.u.ple_tree_snap[1][i][tid]);
                }
                const float x = bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffConvNorm) + ch);
                const float y = w0 * hist[0] + w1 * hist[3] + w2 * hist[6] + w3 * x;
                ple_m(m, kQwen4_35bVerifyPleOffShortConv)[ch] = to_bf16(y / (1.0f + expf(-y)));
#pragma unroll
                for (uint32_t i = 0u; i + 1u < kQwen4_35bPleConvHist; ++i) hist[i] = hist[i + 1u];
                hist[kQwen4_35bPleConvHist - 1u] = x;
                if (args.ple_conv_history_store != nullptr && m < args.ple_conv_history_rows) {
                    bf16_t* hp = args.ple_conv_history_store +
                        static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_history_state_stride +
                        static_cast<uint64_t>(m) * args.ple_conv_history_stride * kQwen4_35bPleConvHist;
#pragma unroll
                    for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i) {
                        hp[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i]);
                    }
                }
                if (m == 0u) {
#pragma unroll
                    for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
                        s.u.ple_tree_snap[0][i][tid] = to_bf16(hist[i]);
                } else if (m == 1u || m == 2u || m == 3u) {
#pragma unroll
                    for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
                        s.u.ple_tree_snap[1][i][tid] = to_bf16(hist[i]);
                }
            }
        } else {
            for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                const uint32_t m = m_beg + k_i;
                if (args.ple_conv_history_store != nullptr && m < args.ple_conv_history_rows) {
                    bf16_t* hp = args.ple_conv_history_store +
                        static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_history_state_stride +
                        static_cast<uint64_t>(m) * args.ple_conv_history_stride * kQwen4_35bPleConvHist;
#pragma unroll
                    for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i) {
                        hp[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i]);
                    }
                }
                const float x = bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffConvNorm) + ch);
                const float y = w0 * hist[0] + w1 * hist[3] + w2 * hist[6] + w3 * x;
                ple_m(m, kQwen4_35bVerifyPleOffShortConv)[ch] = to_bf16(y / (1.0f + expf(-y)));
#pragma unroll
                for (uint32_t i = 0u; i + 1u < kQwen4_35bPleConvHist; ++i) hist[i] = hist[i + 1u];
                hist[kQwen4_35bPleConvHist - 1u] = x;
            }
#pragma unroll
            for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
                state[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i]);
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    for (uint32_t mc = cta; mc < m_count * 32u; mc += active_grid()) {
        const uint32_t m = mc >> 5u;
        const uint32_t ch = (mc & 31u) * kThreads + tid;
        const float out_val = __bfloat162float(__float2bfloat16(
            bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffBcast) + ch) +
            bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffShortConv) + ch)));
        hyper_nxt[m * kW + ch] = to_bf16(bf16_ptr(hyper_cur + m * kW + ch) + out_val);
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

template <bool kTreeM13 = false, uint32_t kTpSize = 1u>
__device__ __forceinline__ void bm_run_gdn_core_verify(
    const Qwen4_35bMegakernelArgs& args,
    const mcu::McuBatchMtpGdnAnchorState* anchor,
    const Qwen4_35bLayerDesc& ld,
    uint32_t m_count,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    uint8_t* gdn_base = args.scratch + kQwen4_35bVerifyOffUnion;
    constexpr uint32_t gdn_val_heads = kQwen4_35bGdnValHeads / kTpSize;
    constexpr uint32_t gdn_key_feat = (kQwen4_35bGdnKeyHeads / kTpSize) * 128u;
    constexpr uint32_t qk_ctas = (2u * gdn_key_feat) >> 8u;
    constexpr uint32_t k_cta_start = qk_ctas >> 1u;
    constexpr uint32_t conv_ctas = (2u * gdn_key_feat + gdn_val_heads * 128u) >> 8u;
    auto gdn_bf16 = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(gdn_base + m * kQwen4_35bVerifyGdnTokStride + off);
    };
    auto gdn_f32 = [&](uint32_t m, size_t off) -> float* {
        return reinterpret_cast<float*>(gdn_base + m * kQwen4_35bVerifyGdnTokStride + off);
    };

    const uint32_t run_count = args.verify_ctrl->run_count;
    const uint32_t conv_tasks = run_count * conv_ctas;
    const uint32_t z_tasks =
        (args.weights[ld.w_attn1].format != kEncBf16 &&
         args.weights[ld.w_attn1].rows == gdn_val_heads * 128u) ? gdn_val_heads : 0u;
    for (uint32_t tc = cta; tc < conv_tasks + z_tasks; tc += active_grid()) {
        if (tc < conv_tasks) {
            const uint32_t r_idx = tc / conv_ctas;
            const uint32_t sub_cta = tc & (conv_ctas - 1u);
            const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
            if (run_slot >= args.gdn_state.max_sequences) continue;
            const uint32_t ch = sub_cta * kThreads + tid;
            bf16_t* cstate = args.gdn_state.conv_base +
                static_cast<uint64_t>(run_slot) * args.gdn_state.conv_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
            float s0 = bf16_ptr(cstate + ch);
            float s1 = bf16_ptr(cstate + args.gdn_state.conv_history_stride + ch);
            float s2 = bf16_ptr(cstate + 2ull * args.gdn_state.conv_history_stride + ch);
            const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_attn0].device_ptr) +
                               static_cast<uint64_t>(ch) * 4u;
            const float w0 = bf16_ptr(cw + 0u);
            const float w1 = bf16_ptr(cw + 1u);
            const float w2 = bf16_ptr(cw + 2u);
            const float w3 = bf16_ptr(cw + 3u);
            const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
            const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
            const uint32_t step_limit = kTreeM13 ? kQwen4_35bTreeM13Rows : m_len;
            for (uint32_t k_i = 0u; k_i < step_limit; ++k_i) {
                const uint32_t m = kTreeM13 ? kQwen4_35bTreeM13DfsOrder[k_i] : (m_beg + k_i);
                if constexpr (kTreeM13) {
                    if (m == 2u || m == 3u) {
                        s0 = bf16_ptr(&s.u.ple_tree_snap[0][0][tid]);
                        s1 = bf16_ptr(&s.u.ple_tree_snap[0][1][tid]);
                        s2 = bf16_ptr(&s.u.ple_tree_snap[0][2][tid]);
                    } else if (m == 5u || m == 6u || m == 8u || m == 9u || m == 11u || m == 12u) {
                        s0 = bf16_ptr(&s.u.ple_tree_snap[1][0][tid]);
                        s1 = bf16_ptr(&s.u.ple_tree_snap[1][1][tid]);
                        s2 = bf16_ptr(&s.u.ple_tree_snap[1][2][tid]);
                    }
                }
                const bf16_t x_b = gdn_bf16(m, kQwen4_35bVerifyGdnOffQkv)[ch];
                const float x = bf16_ptr(&x_b);
                const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                const bf16_t act_bf = to_bf16(y / (1.0f + expf(-y)));
                s0 = s1; s1 = s2; s2 = x;
                if (args.gdn_conv_history_store != nullptr && m < args.gdn_conv_history_capture_rows) {
                    bf16_t* hp = args.gdn_conv_history_store +
                        static_cast<uint64_t>(m) * args.gdn_conv_history_row_stride +
                        static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
                    hp[ch] = to_bf16(s0);
                    hp[args.gdn_state.conv_history_stride + ch] = to_bf16(s1);
                    hp[2ull * args.gdn_state.conv_history_stride + ch] = x_b;
                }
                if constexpr (kTreeM13) {
                    if (m == 0u) {
                        s.u.ple_tree_snap[0][0][tid] = to_bf16(s0);
                        s.u.ple_tree_snap[0][1][tid] = to_bf16(s1);
                        s.u.ple_tree_snap[0][2][tid] = x_b;
                    } else if (m == 1u || m == 2u || m == 3u) {
                        s.u.ple_tree_snap[1][0][tid] = to_bf16(s0);
                        s.u.ple_tree_snap[1][1][tid] = to_bf16(s1);
                        s.u.ple_tree_snap[1][2][tid] = x_b;
                    }
                }
                if (sub_cta >= qk_ctas) {
                    gdn_bf16(m, kQwen4_35bVerifyGdnOffAct)[ch] = act_bf;
                } else {
                    const bool is_k = (sub_cta >= k_cta_start);
                    const uint32_t half = tid >> 7u;
                    const uint32_t head = (sub_cta & (k_cta_start - 1u)) * 2u + half;
                    const uint32_t d = tid & 127u;
                    const uint32_t warp = tid >> 5u;
                    const uint32_t lane = tid & 31u;
                    const float xf = bf16_ptr(&act_bf);
                    float ss = xf * xf;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
                    if (lane == 0u) s.red[warp] = ss;
                    lds_barrier();
                    const uint32_t hbase = half * 4u;
                    const float hss =
                        s.red[hbase] + s.red[hbase + 1u] + s.red[hbase + 2u] + s.red[hbase + 3u];
                    const float inv = rsqrtf(hss + 1e-6f);
                    const float post = is_k ? 1.0f : kInvSqrt128;
                    float* dst = gdn_f32(m, is_k ? kQwen4_35bVerifyGdnOffNk : kQwen4_35bVerifyGdnOffNq) +
                                 head * kQwen4_35bGdnHeadDim;
                    dst[d] = (xf * inv) * post;
                    lds_barrier();
                }
            }
            if constexpr (!kTreeM13) {
                cstate[ch] = to_bf16(s0);
                cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s1);
                cstate[2ull * args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
            }
        } else {
            const uint32_t nb = tc - conv_tasks;
            const float* yprime_split = reinterpret_cast<const float*>(args.scratch + kQwen4_35bVerifyOffYprime);
            const uint16_t* svh = static_cast<const uint16_t*>(args.weights[ld.w_attn1].payload.exl3.svh);
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            for (uint32_t m0 = 0u; m0 < m_count; m0 += kQwen4_35bVerifyTileM) {
                const uint32_t tile_m = (m_count - m0) > kQwen4_35bVerifyTileM
                    ? kQwen4_35bVerifyTileM : (m_count - m0);
                for (uint32_t w = warp; w < tile_m; w += 8u) {
                    const float* yp0 = yprime_split + (m0 + w) * 8192u + nb * 128u;
                    const float* yp1 = yprime_split + (m0 + w) * 8192u + (z_tasks + nb) * 128u;
                    float* acc = s.u.exl3.accum + w * 128u;
                    for (uint32_t i = lane; i < 128u; i += 32u) acc[i] = yp0[i] + yp1[i];
                }
                lds_barrier();
                bm_rotate_out_128_bf16_m(
                    s.u.exl3.accum, 128u, svh + nb * 128u,
                    gdn_bf16(m0, kQwen4_35bVerifyGdnOffZ) + nb * 128u,
                    kQwen4_35bVerifyGdnTokStride / 2u, tile_m, tid);
            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const uint32_t gdn_rec_ctas = gdn_val_heads * 4u;
    const uint32_t defer_raw = anchor == nullptr ? uniform_u32(args.gdn_defer_state_store) : 0u;
    const uint32_t cur_bank = anchor != nullptr ? uniform_u32(anchor->cur_bank) : ((defer_raw >> 4u) & 1u);
    const uint32_t bank_stride = anchor != nullptr ? uniform_u32(anchor->bank_row_stride) : 16u;
    const uint32_t prev_cnt = anchor != nullptr ? uniform_u32(anchor->prev_slot_count) : 0u;
    const uint32_t defer_mode = anchor != nullptr ? uniform_u32(anchor->defer_store) : (defer_raw & 1u);
    const uint32_t single_prev_mask = anchor == nullptr ? ((defer_raw >> 16u) & 0xFFFFu) : 0u;
    const uint32_t cur_row_base = cur_bank * bank_stride;
    const uint32_t prev_row_bank_base = (1u - cur_bank) * bank_stride;

    for (uint32_t gr = cta; gr < run_count * gdn_rec_ctas; gr += active_grid()) {
        const uint32_t r_idx = gr / gdn_rec_ctas;
        const uint32_t g_cta = gr & (gdn_rec_ctas - 1u);
        const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
        if (run_slot >= args.gdn_state.max_sequences) continue;
        constexpr uint32_t kVTile = 32u;
        constexpr uint32_t kV4 = kVTile / 4u;
        constexpr uint32_t kWk = 128u;
        constexpr uint32_t kWarps = 8u;
        constexpr uint32_t kRowsPerWave = kWk / kWarps;
        constexpr uint32_t kKStride = 32u / kV4;
        constexpr uint32_t kReps = kRowsPerWave / kKStride;

        const uint32_t v_head = g_cta >> 2u;
        const uint32_t vg = g_cta & 3u;
        const uint32_t v0 = vg * kVTile;
        const uint32_t qk_head = v_head >> 1u;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t lane_v4 = lane & (kV4 - 1u);
        const uint32_t lane_k = lane / kV4;

        float* const state_head = args.gdn_state.recurrent_base +
            static_cast<uint64_t>(run_slot) * args.gdn_state.recurrent_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.gdn_state.recurrent_layer_stride +
            static_cast<uint64_t>(v_head) * kWk * 128u + v0 + lane_v4 * 4u;
        GlobalPtr<float> state_head_g = as_global(state_head);

        const uint32_t k_wave_base = warp * kRowsPerWave;
        float4 s_reg[kReps];
#pragma unroll
        for (uint32_t r = 0u; r < kReps; ++r) {
            const uint32_t kk = k_wave_base + r * kKStride + lane_k;
            s_reg[r] = load_nt_f4(reinterpret_cast<ConstGlobalPtr<float4>>(
                state_head_g + static_cast<size_t>(kk) * 128u));
        }

        uint32_t prev_rb = prev_row_bank_base;
        uint32_t prev_len = 0u;
        uint32_t prev_mask = 0u;
        if (anchor != nullptr) {
            if (prev_cnt > 0u && r_idx < prev_cnt &&
                anchor->prev_slot_id[r_idx] == run_slot &&
                anchor->prev_committed[r_idx] > 0u) {
                prev_rb = prev_row_bank_base + anchor->prev_row_begin[r_idx];
                prev_len = anchor->prev_committed[r_idx];
                prev_mask = 0xFFFFFFFFu;
            }
        } else if (single_prev_mask != 0u) {
            prev_len = 16u;
            prev_mask = single_prev_mask;
        }
        if (prev_len > 0u &&
            args.gdn_compact_delta != nullptr &&
            args.gdn_compact_k != nullptr &&
            args.gdn_compact_a != nullptr) {
            const uint64_t d_layer_off =
                static_cast<uint64_t>(ld.state_index) * args.gdn_compact_delta_layer_stride;
            const uint64_t k_layer_off =
                static_cast<uint64_t>(ld.state_index) * args.gdn_compact_k_layer_stride;
            const uint64_t a_layer_off =
                static_cast<uint64_t>(ld.state_index) * args.gdn_compact_a_layer_stride;
            for (uint32_t pm = 0u; pm < prev_len; ++pm) {
                if ((prev_mask & (1u << pm)) == 0u) continue;
                const uint64_t row_idx = static_cast<uint64_t>(prev_rb + pm);
                const float4 pdelta = *reinterpret_cast<const float4*>(
                    args.gdn_compact_delta + d_layer_off +
                    row_idx * (gdn_val_heads * 128u) +
                    static_cast<uint64_t>(v_head) * 128u + v0 + lane_v4 * 4u);
                const float pa = args.gdn_compact_a[
                    a_layer_off + row_idx * gdn_val_heads + v_head];
                const float* pk_row = args.gdn_compact_k + k_layer_off +
                    row_idx * (gdn_val_heads * 128u) +
                    static_cast<uint64_t>(v_head) * 128u;
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                    const float pkr = pk_row[kk];
                    s_reg[r].x = __fmaf_rn(s_reg[r].x, pa, pkr * pdelta.x);
                    s_reg[r].y = __fmaf_rn(s_reg[r].y, pa, pkr * pdelta.y);
                    s_reg[r].z = __fmaf_rn(s_reg[r].z, pa, pkr * pdelta.z);
                    s_reg[r].w = __fmaf_rn(s_reg[r].w, pa, pkr * pdelta.w);
                }
            }
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
            }
        }

        const float dt_b = bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn1].device_ptr) + v_head);
        const float neg_exp_a = -__expf(
            bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr) + v_head));

        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        GlobalPtr<float> tree_snap_g = kTreeM13
            ? as_global(
                  reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyTreeGdnSnapOff) +
                  static_cast<size_t>(v_head) * kWk * 128u + v0 + lane_v4 * 4u)
            : nullptr;
        const uint32_t rec_steps = kTreeM13 ? kQwen4_35bTreeM13Rows : m_len;
        for (uint32_t k_i = 0u; k_i < rec_steps; ++k_i) {
            const uint32_t m = kTreeM13 ? kQwen4_35bTreeM13DfsOrder[k_i] : (m_beg + k_i);
            if constexpr (kTreeM13) {
                if (m == 2u || m == 3u) {
#pragma unroll
                    for (uint32_t r = 0u; r < kReps; ++r) {
                        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                        s_reg[r] = *reinterpret_cast<ConstGlobalPtr<float4>>(
                            tree_snap_g + static_cast<size_t>(kk) * 128u);
                    }
                } else if (m == 5u || m == 6u || m == 8u || m == 9u || m == 11u || m == 12u) {
#pragma unroll
                    for (uint32_t r = 0u; r < kReps; ++r) {
                        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                        s_reg[r] = *reinterpret_cast<ConstGlobalPtr<float4>>(
                            tree_snap_g + kQwen4_35bVerifyTreeGdnSnapSlotFloats + static_cast<size_t>(kk) * 128u);
                    }
                }
            }
            const bf16_t* b_buf = gdn_bf16(m, kQwen4_35bVerifyGdnOffAB);
            const bf16_t* a_buf = b_buf + gdn_val_heads;
            if (tid == 0u) {
                const float bv = bf16_ptr(b_buf + v_head);
                const float av = bf16_ptr(a_buf + v_head);
                s.u.gdn.beta = 1.0f / (1.0f + __expf(-bv));
                s.u.gdn.d_t = __expf(neg_exp_a * __logf(1.0f + __expf(av + dt_b)));
            }
            const float* __restrict__ k_row = gdn_f32(m, kQwen4_35bVerifyGdnOffNk) + qk_head * kWk;
            const float* __restrict__ q_row = gdn_f32(m, kQwen4_35bVerifyGdnOffNq) + qk_head * kWk;
            float kq_local = 0.0f;
            float kl = 0.0f, ql = 0.0f;
            if (lane < kRowsPerWave) {
                kl = k_row[k_wave_base + lane];
                ql = q_row[k_wave_base + lane];
                kq_local = kl * ql;
            }
#pragma unroll
            for (uint32_t off = 8u; off >= 1u; off >>= 1u)
                kq_local += __shfl_xor(kq_local, off);

            float4 kv_acc{0.0f, 0.0f, 0.0f, 0.0f};
            float4 sq_acc{0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const float4 sv = s_reg[r];
                const float kr = __shfl(kl, r * kKStride + lane_k);
                const float qr = __shfl(ql, r * kKStride + lane_k);
                kv_acc.x = __fmaf_rn(sv.x, kr, kv_acc.x);
                kv_acc.y = __fmaf_rn(sv.y, kr, kv_acc.y);
                kv_acc.z = __fmaf_rn(sv.z, kr, kv_acc.z);
                kv_acc.w = __fmaf_rn(sv.w, kr, kv_acc.w);
                sq_acc.x = __fmaf_rn(sv.x, qr, sq_acc.x);
                sq_acc.y = __fmaf_rn(sv.y, qr, sq_acc.y);
                sq_acc.z = __fmaf_rn(sv.z, qr, sq_acc.z);
                sq_acc.w = __fmaf_rn(sv.w, qr, sq_acc.w);
            }
#pragma unroll
            for (uint32_t off = kV4; off < 32u; off <<= 1u) {
                kv_acc.x += __shfl_xor(kv_acc.x, off);
                kv_acc.y += __shfl_xor(kv_acc.y, off);
                kv_acc.z += __shfl_xor(kv_acc.z, off);
                kv_acc.w += __shfl_xor(kv_acc.w, off);
                sq_acc.x += __shfl_xor(sq_acc.x, off);
                sq_acc.y += __shfl_xor(sq_acc.y, off);
                sq_acc.z += __shfl_xor(sq_acc.z, off);
                sq_acc.w += __shfl_xor(sq_acc.w, off);
            }
            if (lane_k == 0u) {
                s.u.gdn.kv[warp][lane_v4] = kv_acc;
                s.u.gdn.sq[warp][lane_v4] = sq_acc;
            }
            if (lane == 0u) s.u.gdn.kq[warp] = kq_local;
            lds_barrier();

            float4 kv_sum = s.u.gdn.kv[0][lane_v4];
            float4 sq_sum = s.u.gdn.sq[0][lane_v4];
            float kq_dot = s.u.gdn.kq[0];
#pragma unroll
            for (uint32_t w = 1u; w < kWarps; ++w) {
                kv_sum.x += s.u.gdn.kv[w][lane_v4].x;
                kv_sum.y += s.u.gdn.kv[w][lane_v4].y;
                kv_sum.z += s.u.gdn.kv[w][lane_v4].z;
                kv_sum.w += s.u.gdn.kv[w][lane_v4].w;
                sq_sum.x += s.u.gdn.sq[w][lane_v4].x;
                sq_sum.y += s.u.gdn.sq[w][lane_v4].y;
                sq_sum.z += s.u.gdn.sq[w][lane_v4].z;
                sq_sum.w += s.u.gdn.sq[w][lane_v4].w;
                kq_dot += s.u.gdn.kq[w];
            }
            const float d_t = s.u.gdn.d_t;
            const float beta = s.u.gdn.beta;
            const bf16_t* vp = gdn_bf16(m, kQwen4_35bVerifyGdnOffAct) +
                               2u * gdn_key_feat + v_head * 128u + v0 + lane_v4 * 4u;
            float4 delta;
            delta.x = (bf16_ptr(vp + 0u) - kv_sum.x * d_t) * beta;
            delta.y = (bf16_ptr(vp + 1u) - kv_sum.y * d_t) * beta;
            delta.z = (bf16_ptr(vp + 2u) - kv_sum.z * d_t) * beta;
            delta.w = (bf16_ptr(vp + 3u) - kv_sum.w * d_t) * beta;

            if (warp == 0u && lane_k == 0u) {
                float4 out4;
                out4.x = __fmaf_rn(sq_sum.x, d_t, delta.x * kq_dot);
                out4.y = __fmaf_rn(sq_sum.y, d_t, delta.y * kq_dot);
                out4.z = __fmaf_rn(sq_sum.z, d_t, delta.z * kq_dot);
                out4.w = __fmaf_rn(sq_sum.w, d_t, delta.w * kq_dot);
                *reinterpret_cast<float4*>(
                    gdn_f32(m, kQwen4_35bVerifyGdnOffRec) + v_head * 128u + v0 + lane_v4 * 4u) = out4;
                if (args.gdn_compact_delta != nullptr) {
                    const uint64_t off =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_delta_layer_stride +
                        static_cast<uint64_t>(cur_row_base + m) * (gdn_val_heads * 128u) +
                        static_cast<uint64_t>(v_head) * 128u + v0 + lane_v4 * 4u;
                    *reinterpret_cast<float4*>(args.gdn_compact_delta + off) = delta;
                }
            }
            if (vg == 0u) {
                if (tid == 0u && args.gdn_compact_a != nullptr) {
                    const uint64_t aoff =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_a_layer_stride +
                        static_cast<uint64_t>(cur_row_base + m) * gdn_val_heads + v_head;
                    args.gdn_compact_a[aoff] = d_t;
                }
                if (tid < 128u && args.gdn_compact_k != nullptr) {
                    const uint64_t koff =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_k_layer_stride +
                        static_cast<uint64_t>(cur_row_base + m) * (gdn_val_heads * 128u) +
                        static_cast<uint64_t>(v_head) * 128u + tid;
                    args.gdn_compact_k[koff] = k_row[tid];
                }
            }
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const float kr = __shfl(kl, r * kKStride + lane_k);
                s_reg[r].x = __fmaf_rn(s_reg[r].x, d_t, kr * delta.x);
                s_reg[r].y = __fmaf_rn(s_reg[r].y, d_t, kr * delta.y);
                s_reg[r].z = __fmaf_rn(s_reg[r].z, d_t, kr * delta.z);
                s_reg[r].w = __fmaf_rn(s_reg[r].w, d_t, kr * delta.w);
            }
            if constexpr (kTreeM13) {
                if (m == 0u) {
#pragma unroll
                    for (uint32_t r = 0u; r < kReps; ++r) {
                        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                        *reinterpret_cast<GlobalPtr<float4>>(
                            tree_snap_g + static_cast<size_t>(kk) * 128u) = s_reg[r];
                    }
                } else if (m == 1u || m == 2u || m == 3u) {
#pragma unroll
                    for (uint32_t r = 0u; r < kReps; ++r) {
                        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                        *reinterpret_cast<GlobalPtr<float4>>(
                            tree_snap_g + kQwen4_35bVerifyTreeGdnSnapSlotFloats + static_cast<size_t>(kk) * 128u) = s_reg[r];
                    }
                }
            }
            lds_barrier();
        }
        if constexpr (!kTreeM13) {
            if (defer_mode == 0u) {
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                    store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                        state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
                }
            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const uint32_t total_g = m_count * gdn_val_heads;
    const uint32_t warp_g = tid >> 5u;
    const uint32_t lane_g = tid & 31u;
    for (uint32_t g_cta = cta * 8u + warp_g; g_cta < total_g; g_cta += active_grid() * 8u) {
        const uint32_t m = g_cta / gdn_val_heads;
        const uint32_t v_head = g_cta & (gdn_val_heads - 1u);
        const float* rv = gdn_f32(m, kQwen4_35bVerifyGdnOffRec) + v_head * 128u;
        const bf16_t* zv = gdn_bf16(m, kQwen4_35bVerifyGdnOffZ) + v_head * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
        bf16_t* dst = gdn_bf16(m, kQwen4_35bVerifyGdnOffGated) + v_head * 128u;
        float x0 = rv[lane_g * 4u + 0u], x1 = rv[lane_g * 4u + 1u];
        float x2 = rv[lane_g * 4u + 2u], x3 = rv[lane_g * 4u + 3u];
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
        const float inv = rsqrtf(ss / 128.0f + args.eps);
        auto apply = [&](uint32_t k, float x) -> bf16_t {
            const float x_norm = __bfloat162float(__float2bfloat16(x * inv));
            const float rn = x_norm * bf16_ptr(nw + k);
            const float gz = 1.0f / (1.0f + __expf(-bf16_ptr(zv + k)));
            return to_bf16(rn * gz);
        };
        const bf16_t b0 = apply(lane_g * 4u + 0u, x0);
        const bf16_t b1 = apply(lane_g * 4u + 1u, x1);
        const bf16_t b2 = apply(lane_g * 4u + 2u, x2);
        const bf16_t b3 = apply(lane_g * 4u + 3u, x3);
        dst[lane_g * 4u + 0u] = b0;
        dst[lane_g * 4u + 1u] = b1;
        dst[lane_g * 4u + 2u] = b2;
        dst[lane_g * 4u + 3u] = b3;
        const auto& w_out = args.weights[ld.w_attn4];
        if (w_out.format != kEncBf16) {
            const uint16_t* suh =
                static_cast<const uint16_t*>(w_out.payload.exl3.suh) + v_head * 128u + lane_g * 4u;
            float qsc = 0.0f;
            const uint32_t packed = quantize_128_chunk(
                bf16_ptr(&b0) * f16_bits_to_f32(suh[0]),
                bf16_ptr(&b1) * f16_bits_to_f32(suh[1]),
                bf16_ptr(&b2) * f16_bits_to_f32(suh[2]),
                bf16_ptr(&b3) * f16_bits_to_f32(suh[3]),
                lane_g, qsc, true);
            uint32_t* q_codes = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffQCodes);
            float* q_scales = reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffQScales);
            q_codes[g_cta * 32u + lane_g] = packed;
            if (lane_g == 0u) q_scales[g_cta] = qsc;
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

template <KVCacheDType kKvDType, bool kTreeM13 = false, uint32_t kTpSize = 1u>
__device__ __forceinline__ void bm_verify_body(const mcu::McuBatchMtpVerifyArgs& in_vargs) {
    __shared__ Qwen4VerifySharedMem s;
    __shared__ const mcu::McuBatchMtpGdnAnchorState* s_anchor;
    __shared__ const bf16_t* s_task_in;
    __shared__ const bf16_t* s_task_up;
    __shared__ bf16_t* s_task_out;
    __shared__ float* s_task_partial;
    constexpr uint32_t kGdnVh = kQwen4_35bGdnValHeads / kTpSize;
    constexpr uint32_t kGdnValFeat = kGdnVh * 128u;
    constexpr uint32_t kGdnQkvTasks = (kTpSize == 2u) ? 32u : 64u;
    constexpr uint32_t kGdnZTasks = kGdnVh;
    constexpr uint32_t kQsaQTasks = (kTpSize == 2u) ? 32u : 64u;
    constexpr uint32_t kQsaKvTasks = (kTpSize == 2u) ? 2u : 4u;
    constexpr uint32_t kQsaPackTasks = kQsaQTasks + 2u * kQsaKvTasks + 5u;
    constexpr uint32_t kMoeNb = (kTpSize == 2u) ? 2u : 4u;
    static_assert(sizeof(Qwen4_35bMegakernelArgs) % 4u == 0u);
    static_assert(sizeof(Qwen4_35bLayerDesc) % 4u == 0u);
    static_assert(sizeof(Qwen4_35bLayerDesc) <= kThreads * 4u);
    {
        const uint32_t init_tid = bm_vector_u32(threadIdx.x);
        const uint32_t* src = reinterpret_cast<const uint32_t*>(&in_vargs.base);
        uint32_t* dst = reinterpret_cast<uint32_t*>(s.args_buf);
        for (uint32_t i = init_tid; i < sizeof(Qwen4_35bMegakernelArgs) / 4u; i += kThreads) {
            dst[i] = src[i];
        }
        if (init_tid == 0u) {
            s.base_epoch = __scoped_atomic_load_n(&in_vargs.base.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
            s.cta_lds = blockIdx.x;
            s.fused_o_proj_splits = 0u;
            if constexpr (kTpSize == 2u) {
                s.tp_seq = (in_vargs.base.fg_my_flags != nullptr)
                    ? tp_ld32_sys(in_vargs.base.fg_my_flags + 4u) : 0u;
            }
            s_anchor = in_vargs.anchor;
        }
    }
    lds_barrier();

    const Qwen4_35bMegakernelArgs& args = *reinterpret_cast<const Qwen4_35bMegakernelArgs*>(s.args_buf);
    const Qwen4_35bLayerDesc& ld = *reinterpret_cast<const Qwen4_35bLayerDesc*>(s.ld_buf);
    const uint32_t m_count = uniform_u32(args.rows);

    auto sc_bf16 = [&](uint32_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(args.scratch + off);
    };
    auto sc_qc = [&]() -> uint32_t* {
        return reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffQCodes);
    };
    auto sc_qs = [&]() -> float* {
        return reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffQScales);
    };

    {
        const uint32_t tid = threadIdx.x;
        const auto& ew = args.weights[args.w_embed];
        const bool is_int8_w32 = (ew.format == kEncInt8W32);
        const bool has_table = is_int8_w32
            ? (ew.payload.block.codes != nullptr && ew.payload.block.scales != nullptr)
            : (ew.format == kEncBf16 && ew.payload.bf16.data != nullptr);
        bool all_valid = has_table && m_count >= 1u && m_count <= kQwen4_35bVerifyMaxM;
        if constexpr (kTreeM13) {
            all_valid = all_valid && (m_count == kQwen4_35bTreeM13Rows);
            if (all_valid && args.slots != nullptr) {
                const uint32_t slot0 = args.slots[0];
                for (uint32_t m = 1u; m < kQwen4_35bTreeM13Rows; ++m) {
                    if (args.slots[m] != slot0) {
                        all_valid = false;
                        break;
                    }
                }
            }
        }
        if (all_valid) {
            for (uint32_t m = 0u; m < m_count; ++m) {
                const int32_t tok = args.token_ids[m];
                if (tok < 0 || static_cast<uint32_t>(tok) >= ew.rows) {
                    all_valid = false;
                    break;
                }
            }
        }
        if (__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(all_valid)) == 0u) {
            if (blockIdx.x == 0u && tid == 0u && args.error_word != nullptr) {
                uint32_t expected = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE);
                __scoped_atomic_compare_exchange_n(
                    as_global(args.error_word), &expected,
                    static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING),
                    false, __ATOMIC_RELAXED, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            return;
        }
        for (uint32_t eb = blockIdx.x; eb < 8u * m_count; eb += active_grid()) {
            const uint32_t m = eb >> 3u;
            const uint32_t c = (eb & 7u) * kThreads + tid;
            const int32_t tok = args.token_ids[m];
            bf16_t val{};
            if (is_int8_w32) {
                const size_t codes_stride =
                    ew.payload.block.codes_row_stride_bytes != 0u ? ew.payload.block.codes_row_stride_bytes : kH;
                const size_t scale_stride_bytes =
                    ew.payload.block.scale_row_stride_bytes != 0u ? ew.payload.block.scale_row_stride_bytes : ((kH >> 5u) * 2u);
                const int8_t* row_codes =
                    static_cast<const int8_t*>(ew.payload.block.codes) + static_cast<size_t>(tok) * codes_stride;
                const uint16_t* row_scales = reinterpret_cast<const uint16_t*>(
                    static_cast<const uint8_t*>(ew.payload.block.scales) + static_cast<size_t>(tok) * scale_stride_bytes);
                val = to_bf16(static_cast<float>(row_codes[c]) * f16_bits_to_f32(row_scales[c >> 5u]));
            } else {
                const bf16_t* src = static_cast<const bf16_t*>(ew.payload.bf16.data) + static_cast<size_t>(tok) * kH;
                val = src[c];
            }
            bf16_t* hyper_a = sc_bf16(kQwen4_35bVerifyOffHyperA) + m * kW;
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) hyper_a[h * kH + c] = val;
        }
        if (blockIdx.x < m_count && tid < 32u) {
            const uint32_t m = blockIdx.x;
            const uint32_t pos_m = args.positions != nullptr ? args.positions[m] : m;
            const uint32_t rope_pos_m = args.rope_positions != nullptr
                ? args.rope_positions[m]
                : (kTreeM13
                       ? ((args.positions != nullptr ? args.positions[0] : 0u) + kQwen4_35bTreeM13Depth[m])
                       : pos_m);
            const double freq = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                ? args.rope_inv_freq[tid]
                : 1.0 / pow(static_cast<double>(args.rope_theta), static_cast<double>(tid) / 32.0);
            double sn = 0.0, cs = 0.0;
            sincos(static_cast<double>(rope_pos_m) * freq, &sn, &cs);
            args.verify_ctrl->qsa_rope_cos[m][tid] = static_cast<float>(cs) * args.rope_attention_factor;
            args.verify_ctrl->qsa_rope_sin[m][tid] = static_cast<float>(sn) * args.rope_attention_factor;
        }
        if (blockIdx.x == 0u && tid == 0u) {
            uint32_t r_cnt = 0u;
            uint32_t cur_begin = 0u;
            uint32_t cur_slot = args.slots != nullptr ? args.slots[0] : 0u;
            for (uint32_t m = 1u; m < m_count; ++m) {
                const uint32_t sl = args.slots != nullptr ? args.slots[m] : 0u;
                if (sl != cur_slot) {
                    args.verify_ctrl->run_begin[r_cnt] = cur_begin;
                    args.verify_ctrl->run_len[r_cnt] = m - cur_begin;
                    args.verify_ctrl->run_slot[r_cnt] = cur_slot;
                    ++r_cnt;
                    cur_begin = m;
                    cur_slot = sl;
                }
            }
            args.verify_ctrl->run_begin[r_cnt] = cur_begin;
            args.verify_ctrl->run_len[r_cnt] = m_count - cur_begin;
            args.verify_ctrl->run_slot[r_cnt] = cur_slot;
            args.verify_ctrl->run_count = r_cnt + 1u;
        }
    }
    grid_barrier(args.ctrl, s.base_epoch, threadIdx.x);

    uint32_t h_cur_off = kQwen4_35bVerifyOffHyperA;
    uint32_t h_nxt_off = kQwen4_35bVerifyOffHyperB;
    bool skip_next_hc_rmsnorm = false;
    constexpr uint32_t kExtPleIn = 0xFFFFFFFEu;
    constexpr uint32_t kExtFinalOut = 0xFFFFFFFDu;

    for (uint32_t li = 0u; li <= args.layer_count; ++li) {
        const bool is_final_mixer = (li == args.layer_count);
        const uint32_t layer_tid = bm_vector_u32(threadIdx.x);
        if (layer_tid < sizeof(Qwen4_35bLayerDesc) / 4u) {
            const uint32_t* src_ld = reinterpret_cast<const uint32_t*>(
                args.layers + (is_final_mixer ? 0u : li));
            reinterpret_cast<uint32_t*>(s.ld_buf)[layer_tid] = src_ld[layer_tid];
        }
        if (layer_tid == 0u) {
            s.cta_lds = blockIdx.x;
            s.fused_o_proj_splits = 0u;
        }
        lds_barrier();
        uint32_t pc = is_final_mixer ? 11u : (ld.has_ple != 0u && args.ple_external != nullptr ? 0u : 3u);
        bool skip_hc_mix = false;
        bool skip_mlp_rmsnorm = false;

        for (;;) {
            const uint32_t cta = bm_scalar_u32(s.cta_lds);
            const uint32_t m_p = bm_scalar_u32(args.rows);
            const uint32_t p_tid = bm_vector_u32(threadIdx.x);
            GemmMode gemm_mode = kGemmNone;
            uint32_t w_idx = runtime::kNoWeight;
            uint32_t lin_in_off = 0u;
            uint32_t lin_out_off = 0u;
            uint32_t lin_in_m_stride = kH;
            uint32_t lin_out_m_stride = kH;
            uint32_t pq_count = 0u;

            switch (pc) {
                case 0u:
                    pq_count = 32u * m_p;
                    lin_in_off = kExtPleIn;
                    gemm_mode = kGemmLinearPack;
                    break;
                case 2u:
                    bm_run_ple_tail<kTreeM13>(
                        args, ld, sc_bf16(h_cur_off), sc_bf16(h_nxt_off),
                        m_p, s.base_epoch, s, cta, p_tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    pc = 3u;
                    continue;
                case 3u:
                    if (!skip_next_hc_rmsnorm) {
                        bm_rmsnorm_groups_m(
                            sc_bf16(h_cur_off), kW,
                            static_cast<const bf16_t*>(args.params[ld.p_attn_hc_norm].device_ptr),
                            sc_bf16(kQwen4_35bVerifyOffNormed), kW,
                            m_p, kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, p_tid);
                    }
                    skip_next_hc_rmsnorm = false;
                    bm_hc_inject_partials_m<true>(
                        args.weights[ld.w_attn_hc_inject], sc_bf16(kQwen4_35bVerifyOffNormed),
                        sc_qs(), kQwen4_35bVerifyInjectScaleOff, m_p, s, cta, p_tid);
                    pq_count = (!is_hc_fast_enc(args.weights[ld.w_attn_hc_down].format)) ? (64u * m_p) : 0u;
                    w_idx = ld.w_attn_hc_down;
                    lin_in_off = kQwen4_35bVerifyOffNormed;
                    lin_out_off = kQwen4_35bVerifyOffHcLow;
                    lin_in_m_stride = kW;
                    lin_out_m_stride = 256u;
                    gemm_mode = kGemmLinear;
                    break;
                case 4u:
                    w_idx = ld.w_attn_hc_up;
                    lin_in_off = kQwen4_35bVerifyOffHcLow;
                    lin_out_off = kQwen4_35bVerifyOffHcUp;
                    lin_in_m_stride = 256u;
                    lin_out_m_stride = kW;
                    gemm_mode = kGemmLinear;
                    break;
                case 5u: {
                    if (!skip_hc_mix) {
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += active_grid()) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t col = (idx & 7u) * kThreads + p_tid;
                            float sum = 0.0f;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const float g = 1.0f / (1.0f + __expf(-bf16_ptr(sc_bf16(kQwen4_35bVerifyOffHcUp) + m * kW + h * kH + col)));
                                sum += g * bf16_ptr(sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW + h * kH + col);
                            }
                            sc_bf16(kQwen4_35bVerifyOffMixed)[m * kH + col] = to_bf16(sum * (1.0f / static_cast<float>(kHc)));
                        }
                        bm_hc_inject_finish_m(
                            sc_qs(), kQwen4_35bVerifyInjectScaleOff,
                            sc_bf16(kQwen4_35bVerifyOffInject), m_p, cta, p_tid);
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    skip_hc_mix = false;
                    const bf16_t* mixed = sc_bf16(kQwen4_35bVerifyOffMixed);
                    lin_in_off = kQwen4_35bVerifyOffMixed;
                    lin_in_m_stride = kH;
                    if (ld.is_gdn) {
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        constexpr uint32_t gdn_vh = kGdnVh;
                        if (cta >= 16u && cta < 16u + 2u * gdn_vh) {
                            const uint32_t idx_ab = cta - 16u;
                            const bool is_a = (idx_ab >= gdn_vh);
                            const uint32_t row = is_a ? (idx_ab - gdn_vh) : idx_ab;
                            const auto& abw = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
                            ConstGlobalPtr<bf16_t> wrow = as_global(
                                static_cast<const bf16_t*>(abw.payload.bf16.data) +
                                static_cast<uint64_t>(row) * kH);
                            ConstGlobalPtr<bf16_t> mx = as_global(mixed);
                            const uint32_t c = warp * 256u + lane * 8u;
                            const short8_t wv = load_nt_s8(wrow + c);
                            for (uint32_t m_off = 0u; m_off < m_p; m_off += 8u) {
                                const uint32_t m_sub = (m_p - m_off) > 8u ? 8u : (m_p - m_off);
                                for (uint32_t m = 0u; m < m_sub; ++m) {
                                    const short8_t xv =
                                        *reinterpret_cast<ConstGlobalPtr<short8_t>>(mx + (m_off + m) * kH + c);
                                    float am = 0.0f;
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j)
                                        am += bf16_short(wv[j]) * bf16_short(xv[j]);
#pragma unroll
                                    for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                                    if (lane == 0u) s.red[m * 8u + warp] = am;
                                }
                                lds_barrier();
                                if (warp < m_sub) {
                                    float bsum = (lane < 8u) ? s.red[warp * 8u + lane] : 0.0f;
#pragma unroll
                                    for (uint32_t off = 4u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                                    if (lane == 0u) {
                                        bf16_t* ab_dst = reinterpret_cast<bf16_t*>(
                                            args.scratch + kQwen4_35bVerifyOffUnion +
                                            (m_off + warp) * kQwen4_35bVerifyGdnTokStride +
                                            kQwen4_35bVerifyGdnOffAB) + (is_a ? gdn_vh : 0u);
                                        ab_dst[row] = to_bf16(bsum);
                                    }
                                }
                                if (m_off + 8u < m_p) lds_barrier();
                            }
                        }
                        pq_count = 32u * m_p;
                        gemm_mode = kGemmLinearPack;
                    } else {
                        pq_count = 64u * m_p;
                        gemm_mode = kGemmLinearPack;
                    }
                    break;
                }
                case 9u:
                    if (ld.is_gdn) {
                        bm_run_gdn_core_verify<kTreeM13, kTpSize>(args, s_anchor, ld, m_p, s.base_epoch, s, cta, p_tid);
                        w_idx = ld.w_attn4;
                        lin_in_off = kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffGated;
                        lin_in_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                    } else {
                        if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
                            if constexpr (kTreeM13) {
                                constexpr uint64_t kWave0Lo =
                                    (0ull << 0u) | (1ull << 8u) | (2ull << 16u) | (3ull << 24u) |
                                    (4ull << 32u) | (5ull << 40u) | (6ull << 48u) | (7ull << 56u);
                                constexpr uint64_t kWave1Lo =
                                    (8ull << 0u) | (9ull << 8u) | (10ull << 16u) | (11ull << 24u) |
                                    (12ull << 32u);
                                mcu_run_qsa_core_batch_impl<kKvDType, false, false, true, kTpSize>(
                                    args, ld, s, s.base_epoch, bm_scalar_u32(cta),
                                    bm_vector_u32(p_tid), 8u, kWave0Lo, false);
                                mcu_run_qsa_core_batch_impl<kKvDType, false, false, true, kTpSize>(
                                    args, ld, s, s.base_epoch, bm_scalar_u32(cta),
                                    bm_vector_u32(p_tid), 5u, kWave1Lo, false);
                            } else {
                                const uint32_t run_count = uniform_u32(args.verify_ctrl->run_count);
                                uint32_t max_len = 0u;
                                for (uint32_t r = 0u; r < run_count; ++r) {
                                    const uint32_t rl = uniform_u32(args.verify_ctrl->run_len[r]);
                                    if (rl > max_len) max_len = rl;
                                }
                                for (uint32_t d = 0u; d < max_len; ++d) {
                                    for (uint32_t r0 = 0u; r0 < run_count; r0 += 8u) {
                                        uint32_t wave_n = 0u;
                                        uint64_t wave_lo = 0ull;
                                        for (uint32_t ri = 0u; ri < 8u && (r0 + ri) < run_count; ++ri) {
                                            const uint32_t r = r0 + ri;
                                            const uint32_t rl = uniform_u32(args.verify_ctrl->run_len[r]);
                                            if (d < rl) {
                                                const uint32_t m_row = uniform_u32(args.verify_ctrl->run_begin[r]) + d;
                                                wave_lo |= static_cast<uint64_t>(m_row) << (wave_n * 8u);
                                                ++wave_n;
                                            }
                                        }
                                        if (wave_n > 0u) {
                                            mcu_run_qsa_core_batch_impl<kKvDType, false, false, false, kTpSize>(
                                                args, ld, s, s.base_epoch, bm_scalar_u32(cta),
                                                bm_vector_u32(p_tid), wave_n, wave_lo, false);
                                        }
                                    }
                                }
                            }
                        } else {
                            qsa_batch_prepare_and_index<kKvDType, kTpSize, kTreeM13>(
                                args, ld, m_p, s, s.base_epoch, bm_scalar_u32(cta), bm_vector_u32(p_tid));
                            for (uint32_t m0 = 0u; m0 < m_p; m0 += kQwen4_35bVerifyQsaTileM) {
                                const uint32_t batch_n = (m_p - m0) > kQwen4_35bVerifyQsaTileM
                                    ? kQwen4_35bVerifyQsaTileM : (m_p - m0);
                                uint64_t active_lo = 0ull;
                                uint64_t active_hi = 0ull;
                                for (uint32_t b = 0u; b < batch_n; ++b) {
                                    const uint64_t mv = static_cast<uint64_t>(m0 + b);
                                    if (b < 8u) active_lo |= mv << (b * 8u);
                                    else active_hi |= mv << ((b - 8u) * 8u);
                                }
                                run_qsa_core_batch<kKvDType, kTpSize, true, true, true, kTreeM13>(
                                    args, ld, s, s.base_epoch, bm_scalar_u32(cta), bm_vector_u32(p_tid),
                                    batch_n, active_lo, active_hi, 3u);
                            }
                        }
                        w_idx = ld.w_attn3;
                        lin_in_off = kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyQsaTokOffAttnGated;
                        lin_in_m_stride = kQwen4_35bVerifyQsaTokStride / 2u;
                    }
                    lin_out_off = kQwen4_35bVerifyOffSublayer;
                    lin_out_m_stride = kH;
                    gemm_mode = kGemmLinear;
                    break;
                case 10u: {
                    float* ar_f32_10 =
                        reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffYprime);
                    if constexpr (kTpSize == 2u) {
                        if (s.fused_o_proj_splits > 1u) {
                            ar_f32_10 = reinterpret_cast<float*>(
                                args.scratch + kQwen4_35bVerifyOffQCodes);
                            const uint32_t seq = s.tp_seq + 1u;
                            const uint32_t slot_ar = seq & 1u;
                            const uint32_t nsp = s.fused_o_proj_splits;
                            const uint16_t* const svh = static_cast<const uint16_t*>(
                                args.weights[s.fused_o_proj_w].payload.exl3.svh);
                            const float* const yps_base = reinterpret_cast<const float*>(
                                args.scratch + kQwen4_35bVerifyOffYprime);
                            uint4* peer_w = nullptr;
                            uint32_t* peer_m = nullptr;
                            uint4* my_w = nullptr;
                            uint32_t* my_m = nullptr;
                            tp_fg_slot_ptrs(args, slot_ar, peer_w, peer_m, my_w, my_m);
                            const uint32_t total_tiles = m_p * 16u;
                            for (uint32_t tile = cta; tile < total_tiles; tile += active_grid()) {
                                const uint32_t tm = tile >> 4u;
                                const uint32_t nb = tile & 15u;
                                if (p_tid < 128u) {
                                    const float* const yp =
                                        yps_base + static_cast<size_t>(tm) * 16384u +
                                        nb * 128u + p_tid;
                                    float sum = 0.0f;
                                    for (uint32_t sp = 0u; sp < nsp; ++sp) sum += yp[sp * kH];
                                    s.u.exl3.accum[p_tid] = sum;
                                }
                                lds_barrier();
                                rotate_out_128_bf16(
                                    s.u.exl3.accum, svh + nb * 128u,
                                    reinterpret_cast<bf16_t*>(s.red), p_tid);
                                if (p_tid < 16u) {
                                    const uint4 local_u4 =
                                        reinterpret_cast<const uint4*>(s.red)[p_tid];
                                    const uint32_t word_idx = tile * 16u + p_tid;
                                    tp_ll_send(peer_w, peer_m, word_idx, local_u4);
                                    const uint4 peer_u4 = tp_ll_recv(args, my_w, my_m, word_idx);
                                    tp_allreduce_store_f32(
                                        reinterpret_cast<float4*>(ar_f32_10),
                                        word_idx, local_u4, peer_u4);
                                }
                                lds_barrier();
                            }
                            tp_wait_stores();
                            if (p_tid == 0u) {
                                s.tp_seq = seq;
                                s.fused_o_proj_splits = 0u;
                            }
                            grid_barrier(args.ctrl, s.base_epoch, p_tid);
                        } else {
                            tp_allreduce_bf16_rows_f32(
                                args, sc_bf16(kQwen4_35bVerifyOffSublayer), ar_f32_10, m_p,
                                s.base_epoch, s, cta, p_tid);
                        }
                    }
                    for (uint32_t idx = cta; idx < m_p * kHc; idx += active_grid()) {
                        const uint32_t m = idx >> 2u;
                        const uint32_t h = idx & 3u;
                        const bf16_t* raw = sc_bf16(h_cur_off) + m * kW + h * kH;
                        const bf16_t* sublayer = sc_bf16(kQwen4_35bVerifyOffSublayer) + m * kH;
                        const bf16_t* inj = sc_bf16(kQwen4_35bVerifyOffInject) + m * 256u;
                        bf16_t* nxt = sc_bf16(h_nxt_off) + m * kW + h * kH;
                        const bf16_t* nw =
                            static_cast<const bf16_t*>(args.params[ld.p_mlp_hc_norm].device_ptr) + h * kH;
                        bf16_t* normed = sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW + h * kH;
                        const float inj_h = bf16_ptr(inj + h);
                        if (s.fused_o_proj_splits > 1u) {
                            const uint32_t warp = p_tid >> 5u;
                            const uint32_t lane = p_tid & 31u;
                            const uint32_t c0 = warp * 128u + lane * 4u;
                            const uint32_t c1 = c0 + kH / 2u;
                            const float* yps = ar_f32_10 + static_cast<size_t>(m) * 16384u;
                            float4 s0{0.0f, 0.0f, 0.0f, 0.0f}, s1{0.0f, 0.0f, 0.0f, 0.0f};
                            const uint32_t nsp = s.fused_o_proj_splits;
                            for (uint32_t sp = 0u; sp < nsp; ++sp) {
                                const float4 p0 = *reinterpret_cast<const float4*>(yps + sp * kH + c0);
                                const float4 p1 = *reinterpret_cast<const float4*>(yps + sp * kH + c1);
                                s0.x += p0.x; s0.y += p0.y; s0.z += p0.z; s0.w += p0.w;
                                s1.x += p1.x; s1.y += p1.y; s1.z += p1.z; s1.w += p1.w;
                            }
                            exl3_detail::fwht128(s0.x, s0.y, s0.z, s0.w, lane);
                            exl3_detail::fwht128(s1.x, s1.y, s1.z, s1.w, lane);
                            const uint16_t* svh = static_cast<const uint16_t*>(
                                args.weights[s.fused_o_proj_w].payload.exl3.svh);
                            const bf16_t sub0_b[4] = {
                                to_bf16((s0.x * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 0u])),
                                to_bf16((s0.y * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 1u])),
                                to_bf16((s0.z * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 2u])),
                                to_bf16((s0.w * kInvSqrt128) * f16_bits_to_f32(svh[c0 + 3u])),
                            };
                            const bf16_t sub1_b[4] = {
                                to_bf16((s1.x * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 0u])),
                                to_bf16((s1.y * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 1u])),
                                to_bf16((s1.z * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 2u])),
                                to_bf16((s1.w * kInvSqrt128) * f16_bits_to_f32(svh[c1 + 3u])),
                            };
                            const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + c0);
                            const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + c1);
                            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + c0);
                            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + c1);
                            float xv0[4], xv1[4];
                            short4_t n0, n1;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_ptr(&sub0_b[j]) * inj_h);
                                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_ptr(&sub1_b[j]) * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                            *reinterpret_cast<short4_t*>(nxt + c0) = n0;
                            *reinterpret_cast<short4_t*>(nxt + c1) = n1;
                            rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, c0, c1, args.eps, s, p_tid);
                            lds_barrier();
                            continue;
                        }
                        const uint32_t b0 = p_tid * 4u;
                        const uint32_t b1 = b0 + kThreads * 4u;
                        const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                        const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                        const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                        const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                        float xv0[4], xv1[4];
                        short4_t n0, n1;
                        if constexpr (kTpSize == 2u) {
                            const float4 sub0 = *reinterpret_cast<const float4*>(ar_f32_10 + m * kH + b0);
                            const float4 sub1 = *reinterpret_cast<const float4*>(ar_f32_10 + m * kH + b1);
                            const float sv0[4] = {sub0.x, sub0.y, sub0.z, sub0.w};
                            const float sv1[4] = {sub1.x, sub1.y, sub1.z, sub1.w};
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sv0[j] * inj_h);
                                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sv1[j] * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                        } else {
                            const short4_t sub0 = *reinterpret_cast<const short4_t*>(sublayer + b0);
                            const short4_t sub1 = *reinterpret_cast<const short4_t*>(sublayer + b1);
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
                                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                        }
                        *reinterpret_cast<short4_t*>(nxt + b0) = n0;
                        *reinterpret_cast<short4_t*>(nxt + b1) = n1;
                        rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, args.eps, s, p_tid);
                        lds_barrier();
                    }
                    if (p_tid == 0u) s.fused_o_proj_splits = 0u;
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    skip_mlp_rmsnorm = true;
                    pc = 11u;
                    continue;
                }
                case 11u: {
                    if (is_final_mixer && args.wide_hidden_out != nullptr && !skip_next_hc_rmsnorm) {
                        for (uint32_t cb = cta; cb < 32u * m_p; cb += active_grid()) {
                            args.wide_hidden_out[cb * kThreads + p_tid] =
                                sc_bf16(h_cur_off)[cb * kThreads + p_tid];
                        }
                    }
                    const uint32_t pn = is_final_mixer ? args.p_mixer_norm : ld.p_mlp_hc_norm;
                    if (!skip_mlp_rmsnorm && !skip_next_hc_rmsnorm) {
                        bm_rmsnorm_groups_m(
                            sc_bf16(h_cur_off), kW,
                            static_cast<const bf16_t*>(args.params[pn].device_ptr),
                            sc_bf16(kQwen4_35bVerifyOffNormed), kW,
                            m_p, kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, p_tid);
                    }
                    skip_mlp_rmsnorm = false;
                    skip_next_hc_rmsnorm = false;
                    const uint32_t w_dn = is_final_mixer ? args.w_mixer_down : ld.w_mlp_hc_down;
                    if (!is_final_mixer) {
                        bm_hc_inject_partials_m<true>(
                            args.weights[ld.w_mlp_hc_inject], sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_qs(), kQwen4_35bVerifyInjectScaleOff, m_p, s, cta, p_tid);
                    }
                    pq_count = (!is_hc_fast_enc(args.weights[w_dn].format)) ? (64u * m_p) : 0u;
                    w_idx = w_dn;
                    lin_in_off = kQwen4_35bVerifyOffNormed;
                    lin_out_off = kQwen4_35bVerifyOffHcLow;
                    lin_in_m_stride = kW;
                    lin_out_m_stride = 256u;
                    gemm_mode = kGemmLinear;
                    break;
                }
                case 12u:
                    w_idx = is_final_mixer ? args.w_mixer_up : ld.w_mlp_hc_up;
                    lin_in_off = kQwen4_35bVerifyOffHcLow;
                    lin_out_off = kQwen4_35bVerifyOffHcUp;
                    lin_in_m_stride = 256u;
                    lin_out_m_stride = kW;
                    gemm_mode = kGemmLinear;
                    break;
                case 13u: {
                    if (!skip_hc_mix) {
                        bf16_t* mix_dst = is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bVerifyOffMixed);
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += active_grid()) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t col = (idx & 7u) * kThreads + p_tid;
                            float sum = 0.0f;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const float g = 1.0f / (1.0f + __expf(-bf16_ptr(sc_bf16(kQwen4_35bVerifyOffHcUp) + m * kW + h * kH + col)));
                                sum += g * bf16_ptr(sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW + h * kH + col);
                            }
                            mix_dst[m * kH + col] = to_bf16(sum * (1.0f / static_cast<float>(kHc)));
                        }
                        if (!is_final_mixer) {
                            bm_hc_inject_finish_m(
                                sc_qs(), kQwen4_35bVerifyInjectScaleOff,
                                sc_bf16(kQwen4_35bVerifyOffInject), m_p, cta, p_tid);
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    skip_hc_mix = false;
                    if (is_final_mixer) {
                        pc = 99u;
                        break;
                    }
                    const bf16_t* post_norm = sc_bf16(kQwen4_35bVerifyOffMixed);
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    bm_router_logits_m(args.weights[ld.w_router], post_norm, args.verify_ctrl, m_p, s, cta, p_tid);
                    if (ld.w_shared_gate != runtime::kNoWeight) {
                        for (uint32_t m = cta; m < m_p; m += active_grid()) {
                            if (warp == 0u) {
                                const bf16_t* ws = static_cast<const bf16_t*>(args.weights[ld.w_shared_gate].payload.bf16.data);
                                const bf16_t* pm = post_norm + m * kH;
                                float sg_acc = 0.0f;
                                for (uint32_t c = lane * 8u; c < kH; c += 256u) {
                                    const short8_t wv = *reinterpret_cast<const short8_t*>(ws + c);
                                    const short8_t xv = *reinterpret_cast<const short8_t*>(pm + c);
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) sg_acc += bf16_short(wv[j]) * bf16_short(xv[j]);
                                }
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u) sg_acc += __shfl_down(sg_acc, off, 32);
                                if (lane == 0u) args.verify_ctrl->shared_logit[m] = sg_acc;
                            }
                        }
                    }
                    if (ld.w_shared_gate_proj != runtime::kNoWeight) {
                        for (uint32_t lc = cta; lc < m_p * 4u; lc += active_grid()) {
                            const uint32_t m = lc >> 2u;
                            const uint32_t half_blk = (lc & 3u);
                            const bool is_up = (half_blk >= 2u);
                            const uint32_t kc = (half_blk & 1u) * 8u + warp;
                            const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
                            if (sw.format != kEncBf16) {
                                const uint32_t qslot = (is_up ? m_p * 16u : 0u) + m * 16u + kc;
                                const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                                quantize_128_chunk_suh(
                                    post_norm + m * kH, nullptr, suh, kc, lane, true,
                                    sc_qc() + qslot * 32u, sc_qs() + qslot);
                            }
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    gemm_mode = (ld.w_shared_gate_proj != runtime::kNoWeight) ? kGemmMoeSharedP1 : kGemmNone;
                    break;
                }
                case 14u: {
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    if (cta == 0u) {
                        for (uint32_t m = warp; m < m_p; m += 8u) {
                            bm_top8_one_warp(
                                args.verify_ctrl->router_logits[m],
                                args.verify_ctrl->sel_expert[m],
                                args.verify_ctrl->sel_weight[m],
                                args.error_word, lane);
                        }
                        lds_barrier();
                        uint32_t tid_r = p_tid;
                        asm volatile("" : "+v"(tid_r));
                        group_verify_routes(*args.verify_ctrl, s.u.routes, m_p, tid_r);
                        if (p_tid == 0u) {
                            __scoped_atomic_store_n(&args.ctrl->queue_p1, active_grid(), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                            __scoped_atomic_store_n(&args.ctrl->queue_p2, active_grid(), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                        }
                    } else if (cta >= 1u && cta <= 8u && ld.w_shared_gate_proj != runtime::kNoWeight) {
                        const bool is_up = (cta >= 5u);
                        const uint32_t nb = (cta - 1u) & 3u;
                        const uint32_t w_sg = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                        if (nb < (args.weights[w_sg].rows >> 7u) && args.weights[w_sg].format != kEncBf16) {
                            const float* yp = reinterpret_cast<const float*>(
                                args.scratch + kQwen4_35bVerifyOffYprime) +
                                (is_up ? (m_p * 4096u) : 0u) + nb * 128u;
                            const uint16_t* svh = static_cast<const uint16_t*>(args.weights[w_sg].payload.exl3.svh);
                            bf16_t* dst_sg = sc_bf16(
                                is_up ? kQwen4_35bVerifyOffMoeSharedUp : kQwen4_35bVerifyOffMoeSharedGate);
                            for (uint32_t m0 = 0u; m0 < m_p; m0 += kQwen4_35bVerifyTileM) {
                                const uint32_t tile_m = (m_p - m0) > kQwen4_35bVerifyTileM
                                    ? kQwen4_35bVerifyTileM : (m_p - m0);
                                for (uint32_t w = warp; w < tile_m; w += 8u) {
                                    float* acc = s.u.exl3.accum + w * 128u;
                                    for (uint32_t i = lane; i < 128u; i += 32u) {
                                        float sum = 0.0f;
                                        const float* myp = yp + (m0 + w) * 4096u + i;
                                        for (uint32_t sp = 0u; sp < 8u; ++sp) sum += myp[sp * 512u];
                                        acc[i] = sum;
                                    }
                                }
                                lds_barrier();
                                bm_rotate_out_128_bf16_m(
                                    s.u.exl3.accum, 128u, svh + nb * 128u,
                                    dst_sg + m0 * kI + nb * 128u, kI, tile_m, p_tid);
                            }
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);

                    const bf16_t* post_norm = sc_bf16(kQwen4_35bVerifyOffMixed);
                    const uint32_t total_routed_pq = m_p * kTopK * 2u * 16u;
                    const uint32_t total_sd_pq =
                        (ld.w_shared_down_proj != runtime::kNoWeight &&
                         args.weights[ld.w_shared_down_proj].format != kEncBf16) ? (m_p * 4u) : 0u;
                    const uint32_t total_pq = total_routed_pq + total_sd_pq;
                    for (uint32_t gw = cta * 8u + warp; gw < total_pq; gw += active_grid() * 8u) {
                        if (gw < total_routed_pq) {
                            const uint32_t pair_slot = gw >> 5u;
                            const uint32_t rem = gw & 31u;
                            const bool is_up = (rem >= 16u);
                            const uint32_t kc = rem & 15u;
                            const uint32_t m = pair_slot >> 3u;
                            const uint32_t k_i = pair_slot & 7u;
                            const uint32_t qw = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            const auto& pw = args.weights[qw];
                            if (pw.format != kEncBf16) {
                                const uint32_t exp_id =
                                    static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][k_i]);
                                const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                    static_cast<const uint8_t*>(pw.payload.exl3.suh) +
                                    static_cast<uint64_t>(exp_id) * pw.payload.exl3.suh_batch_stride_bytes);
                                quantize_128_chunk_suh(
                                    post_norm + m * kH, nullptr, suh, kc, lane, false,
                                    sc_qc() + gw * 32u, sc_qs() + gw);
                            }
                        } else {
                            const uint32_t sw_i = gw - total_routed_pq;
                            const uint32_t m = sw_i >> 2u;
                            const uint32_t kc = sw_i & 3u;
                            const auto& sdw = args.weights[ld.w_shared_down_proj];
                            if (kc < (sdw.cols >> 7u)) {
                                const uint16_t* suh = static_cast<const uint16_t*>(sdw.payload.exl3.suh);
                                quantize_128_chunk_suh(
                                    sc_bf16(kQwen4_35bVerifyOffMoeSharedGate) + m * kI,
                                    sc_bf16(kQwen4_35bVerifyOffMoeSharedUp) + m * kI,
                                    suh, kc, lane, true, sc_qc() + gw * 32u, sc_qs() + gw);
                            }
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    gemm_mode = kGemmMoeP1;
                    break;
                }
                case 15u: {
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    if (args.weights[ld.w_down_experts].format != kEncBf16) {
                        const uint32_t total_p2_pq = m_p * kTopK * kMoeNb;
                        for (uint32_t gw = cta * 8u + warp; gw < total_p2_pq; gw += active_grid() * 8u) {
                            const uint32_t pair_slot = gw / kMoeNb;
                            const uint32_t kc = gw % kMoeNb;
                            const uint32_t m = pair_slot >> 3u;
                            const uint32_t k_i = pair_slot & 7u;
                            const uint32_t exp_id =
                                static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][k_i]);
                            const auto& dw = args.weights[ld.w_down_experts];
                            const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(dw.payload.exl3.suh) +
                                static_cast<uint64_t>(exp_id) * dw.payload.exl3.suh_batch_stride_bytes);
                            quantize_128_chunk_suh(
                                sc_bf16(kQwen4_35bVerifyOffMoeRoutedGate) + pair_slot * kI,
                                sc_bf16(kQwen4_35bVerifyOffMoeRoutedUp) + pair_slot * kI,
                                suh, kc, lane, false, sc_qc() + gw * 32u, sc_qs() + gw);
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    gemm_mode = kGemmMoeP2;
                    break;
                }
                case 16u: {
                    bf16_t* routed_out = sc_bf16(kQwen4_35bVerifyOffMoeRoutedOut);
                    bf16_t* shared_out = sc_bf16(kQwen4_35bVerifyOffMoeSharedOut);
                    bf16_t* h_cur = sc_bf16(h_cur_off);
                    bf16_t* h_nxt = sc_bf16(h_nxt_off);
                    const bf16_t* inj = sc_bf16(kQwen4_35bVerifyOffInject);
                    const bool next_is_final = (li + 1u == args.layer_count);
                    const bool next_has_ple =
                        !next_is_final &&
                        (args.layers[li + 1u].has_ple != 0u && args.ple_external != nullptr);
                    const bool has_shared = (ld.w_shared_gate_proj != runtime::kNoWeight);
                    if constexpr (kTpSize == 2u) {
                        bf16_t* const sub_bf16 = sc_bf16(kQwen4_35bVerifyOffSublayer);
                        float* const ar_f32_16 =
                            reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffYprime);
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += active_grid()) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t f = (idx & 7u) * kThreads + p_tid;
                            const bf16_t* ro_m = routed_out + m * kTopK * kH;
                            float acc = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < kTopK; ++j)
                                acc = __fmaf_rn(args.verify_ctrl->sel_weight[m][j],
                                                bf16_ptr(ro_m + j * kH + f), acc);
                            if (has_shared) {
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                acc = __fmaf_rn(sg, bf16_ptr(shared_out + m * kH + f), acc);
                            }
                            sub_bf16[m * kH + f] = to_bf16(acc);
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                        tp_allreduce_bf16_rows_f32(
                            args, sub_bf16, ar_f32_16, m_p, s.base_epoch, s, cta, p_tid);
                        if (!next_has_ple) {
                            for (uint32_t idx = cta; idx < m_p * kHc; idx += active_grid()) {
                                const uint32_t m = idx >> 2u;
                                const uint32_t h = idx & 3u;
                                const uint32_t b0 = p_tid * 4u;
                                const uint32_t b1 = b0 + kThreads * 4u;
                                const float4 sub0 = *reinterpret_cast<const float4*>(ar_f32_16 + m * kH + b0);
                                const float4 sub1 = *reinterpret_cast<const float4*>(ar_f32_16 + m * kH + b1);
                                const float sub0_f[4] = {sub0.x, sub0.y, sub0.z, sub0.w};
                                const float sub1_f[4] = {sub1.x, sub1.y, sub1.z, sub1.w};
                                const short4_t raw0 = *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b0);
                                const short4_t raw1 = *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b1);
                                const uint32_t next_pn = next_is_final
                                    ? args.p_mixer_norm
                                    : args.layers[li + 1u].p_attn_hc_norm;
                                const bf16_t* nw =
                                    static_cast<const bf16_t*>(args.params[next_pn].device_ptr) + h * kH;
                                const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                                const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                                const float inj_h = bf16_ptr(inj + m * 256u + h);
                                float xv0[4], xv1[4];
                                short4_t n0, n1;
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                                    const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                                    n0[j] = static_cast<short>(a0.data);
                                    n1[j] = static_cast<short>(a1.data);
                                    xv0[j] = bf16_ptr(&a0);
                                    xv1[j] = bf16_ptr(&a1);
                                }
                                *reinterpret_cast<short4_t*>(h_nxt + m * kW + h * kH + b0) = n0;
                                *reinterpret_cast<short4_t*>(h_nxt + m * kW + h * kH + b1) = n1;
                                if (next_is_final && args.wide_hidden_out != nullptr) {
                                    *reinterpret_cast<short4_t*>(args.wide_hidden_out + m * kW + h * kH + b0) = n0;
                                    *reinterpret_cast<short4_t*>(args.wide_hidden_out + m * kW + h * kH + b1) = n1;
                                }
                                bf16_t* normed = sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW + h * kH;
                                rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, args.eps, s, p_tid);
                                lds_barrier();
                            }
                            skip_next_hc_rmsnorm = true;
                        } else {
                            for (uint32_t idx = cta; idx < m_p * 8u; idx += active_grid()) {
                                const uint32_t m = idx >> 3u;
                                const uint32_t f = (idx & 7u) * kThreads + p_tid;
                                const float sub_f = ar_f32_16[m * kH + f];
                                const bf16_t* inj_m = inj + m * 256u;
#pragma unroll
                                for (uint32_t h = 0u; h < kHc; ++h) {
                                    const uint32_t off = m * kW + h * kH + f;
                                    h_nxt[off] = to_bf16(bf16_ptr(h_cur + off) + sub_f * bf16_ptr(inj_m + h));
                                }
                            }
                            skip_next_hc_rmsnorm = false;
                        }
                    } else if (!next_has_ple) {
                        for (uint32_t idx = cta; idx < m_p * kHc; idx += active_grid()) {
                            const uint32_t m = idx >> 2u;
                            const uint32_t h = idx & 3u;
                            const uint32_t b0 = p_tid * 4u;
                            const uint32_t b1 = b0 + kThreads * 4u;
                            float acc0[4]{0.f, 0.f, 0.f, 0.f};
                            float acc1[4]{0.f, 0.f, 0.f, 0.f};
                            const bf16_t* ro_m = routed_out + m * kTopK * kH;
                            for (uint32_t e = 0u; e < kTopK; ++e) {
                                const float ew = args.verify_ctrl->sel_weight[m][e];
                                const short4_t r0 = *reinterpret_cast<const short4_t*>(ro_m + e * kH + b0);
                                const short4_t r1 = *reinterpret_cast<const short4_t*>(ro_m + e * kH + b1);
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    acc0[j] = __fmaf_rn(ew, bf16_short(r0[j]), acc0[j]);
                                    acc1[j] = __fmaf_rn(ew, bf16_short(r1[j]), acc1[j]);
                                }
                            }
                            float sub0_f[4], sub1_f[4];
                            if (has_shared) {
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                const short4_t sh0 = *reinterpret_cast<const short4_t*>(shared_out + m * kH + b0);
                                const short4_t sh1 = *reinterpret_cast<const short4_t*>(shared_out + m * kH + b1);
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    const bf16_t s0_v = to_bf16(__fmaf_rn(sg, bf16_short(sh0[j]), acc0[j]));
                                    const bf16_t s1_v = to_bf16(__fmaf_rn(sg, bf16_short(sh1[j]), acc1[j]));
                                    sub0_f[j] = bf16_ptr(&s0_v);
                                    sub1_f[j] = bf16_ptr(&s1_v);
                                }
                            } else {
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    const bf16_t s0_v = to_bf16(acc0[j]);
                                    const bf16_t s1_v = to_bf16(acc1[j]);
                                    sub0_f[j] = bf16_ptr(&s0_v);
                                    sub1_f[j] = bf16_ptr(&s1_v);
                                }
                            }
                            const short4_t raw0 = *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b0);
                            const short4_t raw1 = *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b1);
                            const uint32_t next_pn = next_is_final
                                ? args.p_mixer_norm
                                : args.layers[li + 1u].p_attn_hc_norm;
                            const bf16_t* nw =
                                static_cast<const bf16_t*>(args.params[next_pn].device_ptr) + h * kH;
                            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
                            const float inj_h = bf16_ptr(inj + m * 256u + h);
                            float xv0[4], xv1[4];
                            short4_t n0, n1;
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                                n0[j] = static_cast<short>(a0.data);
                                n1[j] = static_cast<short>(a1.data);
                                xv0[j] = bf16_ptr(&a0);
                                xv1[j] = bf16_ptr(&a1);
                            }
                            *reinterpret_cast<short4_t*>(h_nxt + m * kW + h * kH + b0) = n0;
                            *reinterpret_cast<short4_t*>(h_nxt + m * kW + h * kH + b1) = n1;
                            if (next_is_final && args.wide_hidden_out != nullptr) {
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + m * kW + h * kH + b0) = n0;
                                *reinterpret_cast<short4_t*>(args.wide_hidden_out + m * kW + h * kH + b1) = n1;
                            }
                            bf16_t* normed = sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW + h * kH;
                            rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, args.eps, s, p_tid);
                            lds_barrier();
                        }
                        skip_next_hc_rmsnorm = true;
                    } else {
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += active_grid()) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t f = (idx & 7u) * kThreads + p_tid;
                            const bf16_t* ro_m = routed_out + m * kTopK * kH;
                            float acc = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < kTopK; ++j)
                                acc = __fmaf_rn(args.verify_ctrl->sel_weight[m][j],
                                                bf16_ptr(ro_m + j * kH + f), acc);
                            if (has_shared) {
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                acc = __fmaf_rn(sg, bf16_ptr(shared_out + m * kH + f), acc);
                            }
                            const bf16_t sub_bf = to_bf16(acc);
                            const float sub_f = bf16_ptr(&sub_bf);
                            const bf16_t* inj_m = inj + m * 256u;
#pragma unroll
                            for (uint32_t h = 0u; h < kHc; ++h) {
                                const uint32_t off = m * kW + h * kH + f;
                                h_nxt[off] = to_bf16(bf16_ptr(h_cur + off) + sub_f * bf16_ptr(inj_m + h));
                            }
                        }
                        skip_next_hc_rmsnorm = false;
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    pc = 99u;
                    break;
                }
                default:
                    pc = 99u;
                    break;
            }

            if (pc == 99u) break;

            if (pq_count > 0u) {
                const uint32_t warp = p_tid >> 5u;
                const uint32_t lane = p_tid & 31u;
                for (uint32_t gw = cta * 8u + warp; gw < pq_count; gw += active_grid() * 8u) {
                    uint32_t qw = runtime::kNoWeight, qkc = 0u, m = 0u;
                    const bf16_t* qin = nullptr;
                    if (pc == 0u) {
                        const uint32_t is_val = (gw >= 16u * m_p) ? 1u : 0u;
                        const uint32_t rel = is_val ? (gw - 16u * m_p) : gw;
                        m = rel >> 4u;
                        qkc = rel & 15u;
                        qw = is_val ? ld.w_ple_val : ld.w_ple_key;
                        qin = args.ple_external + m * kH;
                    } else if (pc == 3u || pc == 11u) {
                        m = gw >> 6u;
                        qkc = gw & 63u;
                        qw = is_final_mixer ? args.w_mixer_down
                            : (pc == 3u ? ld.w_attn_hc_down : ld.w_mlp_hc_down);
                        qin = sc_bf16(kQwen4_35bVerifyOffNormed) + m * kW;
                    } else {
                        const uint32_t slot_id = gw / (16u * m_p);
                        const uint32_t rel = gw % (16u * m_p);
                        m = rel >> 4u;
                        qkc = rel & 15u;
                        qw = ld.is_gdn
                            ? ((slot_id == 0u) ? ld.w_attn0 : ld.w_attn1)
                            : ((slot_id == 0u) ? ld.w_attn0
                                : ((slot_id == 1u) ? ld.w_attn1
                                    : ((slot_id == 2u) ? ld.w_attn2 : ld.w_attn4)));
                        qin = sc_bf16(kQwen4_35bVerifyOffMixed) + m * kH;
                    }
                    const auto& pw = args.weights[qw];
                    if (pw.format != kEncBf16) {
                        const uint16_t* suh = static_cast<const uint16_t*>(pw.payload.exl3.suh);
                        quantize_128_chunk_suh(
                            qin, nullptr, suh, qkc, lane, true,
                            sc_qc() + gw * 32u, sc_qs() + gw);
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);
            }

            const uint32_t gm_u = uniform_u32(static_cast<uint32_t>(gemm_mode));
            const bool is_linear = (gm_u == static_cast<uint32_t>(kGemmLinear));
            const bool is_linear_pack = (gm_u == static_cast<uint32_t>(kGemmLinearPack));
            const bool is_moe_shared_p1 = (gm_u == static_cast<uint32_t>(kGemmMoeSharedP1));
            const bool is_moe_p1 = (gm_u == static_cast<uint32_t>(kGemmMoeP1));
            const bool is_moe_p2 = (gm_u == static_cast<uint32_t>(kGemmMoeP2));
            float* yprime_split = reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffYprime);

            const uint32_t w_idx_u = uniform_u32(w_idx);
            if (is_linear && uniform_bool(is_hc_fast_enc(args.weights[bm_scalar_u32(w_idx)].format))) {
                const uint32_t lin_in_off_u = uniform_u32(lin_in_off);
                const uint32_t lin_out_off_u = uniform_u32(lin_out_off);
                const bool fast_hc_inj = uniform_bool(
                    (pc == 3u || pc == 11u) &&
                    args.weights[w_idx_u].rows == 256u && args.weights[w_idx_u].cols == 8192u);
                const uint32_t up_w_u = uniform_u32(is_final_mixer ? args.w_mixer_up
                    : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up));
                const bool up_fast_ok = fast_hc_inj && uniform_bool(is_hc_fast_enc(args.weights[up_w_u].format));
                if (up_fast_ok) {
                    const bf16_t* lin_in = (lin_in_off_u == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off_u);
                    bf16_t* lin_out = (lin_out_off_u == kExtFinalOut) ? args.final_hidden_out : sc_bf16(lin_out_off_u);
                    if (m_p > kQwen4_35bHcFastMaxM) {
                        bm_hc_down_wmma_m(args.weights[w_idx_u], lin_in, lin_out, yprime_split, m_p,
                                          args.ctrl, s.base_epoch, s, cta, p_tid);
                    } else {
                        hc_down_fast_common_m<kQwen4_35bHcFastMaxM, false>(
                            args.weights[w_idx_u], lin_in, lin_out, yprime_split, m_p, s, cta, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    if (m_p > kQwen4_35bHcFastMaxM) {
                        bm_hc_up_mix_wmma_m(
                            args.weights[up_w_u], lin_out, sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_qs(), kQwen4_35bVerifyInjectScaleOff,
                            sc_bf16(kQwen4_35bVerifyOffInject),
                            is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bVerifyOffMixed),
                            !is_final_mixer, m_p, s, cta, p_tid);
                    } else {
                        hc_up_mix_fast_common_m<kQwen4_35bHcFastMaxM, false>(
                            args.weights[up_w_u], lin_out, yprime_split, sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_qs(), kQwen4_35bVerifyInjectScaleOff,
                            sc_bf16(kQwen4_35bVerifyOffInject), 256u,
                            is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bVerifyOffMixed),
                            !is_final_mixer, m_p, s, cta, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    skip_hc_mix = true;
                    pc = (pc == 3u) ? 5u : 13u;
                    continue;
                }
                if (p_tid == 0u) {
                    s_task_in = (lin_in_off_u == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off_u);
                    s_task_out = (lin_out_off_u == kExtFinalOut) ? args.final_hidden_out : sc_bf16(lin_out_off_u);
                }
                lds_barrier();
                bm_bf16_linear_all_ctas_m(
                    args.weights[w_idx_u], s_task_in, lin_in_m_stride, s_task_out, lin_out_m_stride, m_p, cta, p_tid);
                grid_barrier(args.ctrl, s.base_epoch, p_tid);
            } else if (gm_u != static_cast<uint32_t>(kGemmNone)) {
                uint32_t lin_n = 0u, lin_k = 0u, lin_nblocks = 0u, lin_kchunks = 0u, lin_ksplits = 1u;
                uint32_t total_tasks = 0u;
                uint32_t moe_full = 0u, moe_rem = 0u, moe_routed_split = 1u;
                if (is_linear) {
                    lin_n = args.weights[w_idx].rows;
                    lin_k = args.weights[w_idx].cols;
                    lin_nblocks = lin_n >> 7u;
                    lin_kchunks = lin_k >> 7u;
                    if (lin_nblocks >= 8u && lin_nblocks <= 16u && lin_kchunks >= 8u) {
                        lin_ksplits = kQwen4_35bGrid / lin_nblocks;
                        if (lin_ksplits > (lin_kchunks >> 1u)) lin_ksplits = (lin_kchunks >> 1u);
                        const uint32_t max_yprime_splits = 16384u / lin_n;
                        if (lin_ksplits > max_yprime_splits) lin_ksplits = max_yprime_splits;
                        if (lin_ksplits == 0u) lin_ksplits = 1u;
                    }
                    total_tasks = lin_nblocks * lin_ksplits;
                } else if (is_linear_pack) {
                    const bool z_split2 =
                        ld.is_gdn &&
                        (args.weights[ld.w_attn1].format != kEncBf16) &&
                        (args.weights[ld.w_attn1].rows == kGdnValFeat) &&
                        (args.weights[ld.w_attn1].cols == kH);
                    total_tasks = (pc == 0u) ? 80u
                        : (ld.is_gdn ? (z_split2 ? (kGdnQkvTasks + 2u * kGdnZTasks) : (kGdnQkvTasks + kGdnZTasks))
                                     : kQsaPackTasks);
                } else if (is_moe_shared_p1) {
                    total_tasks = 64u;
                } else if (is_moe_p1) {
                    const uint32_t routed_tasks = args.verify_ctrl->unique_count * (2u * kMoeNb);
                    const uint32_t shared_tasks = (ld.w_shared_down_proj != runtime::kNoWeight) ? 16u : 0u;
                    moe_full = routed_tasks;
                    moe_rem = 0u;
                    moe_routed_split = 1u;
                    total_tasks = routed_tasks + shared_tasks;
                } else if (is_moe_p2) {
                    const uint32_t p2_total = args.verify_ctrl->unique_count * 16u;
                    moe_full = p2_total;
                    moe_rem = 0u;
                    moe_routed_split = 1u;
                    total_tasks = p2_total;
                }

                if (p_tid == 0u) {
                    s.cfg_lin_n = lin_n;
                    s.cfg_lin_nblocks = lin_nblocks;
                    s.cfg_lin_kchunks = lin_kchunks;
                    s.cfg_lin_ksplits = lin_ksplits;
                    s.cfg_total_tasks = total_tasks;
                    s.cfg_moe_full = moe_full;
                    s.cfg_moe_rem = moe_rem;
                    s.cfg_moe_routed_split = moe_routed_split;
                    s.cfg_w_idx = w_idx;
                    s.cfg_lin_in_off = lin_in_off;
                    s.cfg_lin_in_m_stride = lin_in_m_stride;
                    s.cfg_lin_out_off = lin_out_off;
                    s.cfg_lin_out_m_stride = lin_out_m_stride;
                }
                lds_barrier();
                const uint32_t total_tasks_u = uniform_u32(s.cfg_total_tasks);
                const bool use_dyn_moe = uniform_bool((is_moe_p1 || is_moe_p2) && (total_tasks_u > active_grid()));
                auto next_task = [&](uint32_t cur_task) -> uint32_t {
                    if (use_dyn_moe) {
                        if (p_tid == 0u) {
                            uint32_t* qptr = is_moe_p1 ? &args.ctrl->queue_p1 : &args.ctrl->queue_p2;
                            s.tile = __scoped_atomic_fetch_add(qptr, 1u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                        }
                        lds_barrier();
                        return uniform_u32(s.tile);
                    }
                    return cur_task + active_grid();
                };
                for (uint32_t task = cta; task < total_tasks_u; task = next_task(task)) {
                    uint32_t task_w = runtime::kNoWeight;
                    uint32_t task_exp = 0u;
                    uint32_t task_nb = 0u;
                    uint32_t task_m_count = m_p;
                    uint32_t kc0 = 0u, kc1 = 0u;
                    const bf16_t* task_in = (s.cfg_lin_in_off == kExtPleIn) ? args.ple_external : sc_bf16(s.cfg_lin_in_off);
                    const bf16_t* task_up = nullptr;
                    bf16_t* task_out = (s.cfg_lin_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(s.cfg_lin_out_off);
                    float* task_partial = nullptr;
                    uint32_t partial_m_stride = 128u;
                    bool do_rotate = true;
                    bool active = true;

                    if (is_linear) {
                        const uint32_t c_n = s.cfg_lin_n;
                        const uint32_t c_nb = s.cfg_lin_nblocks;
                        const uint32_t c_kc = s.cfg_lin_kchunks;
                        const uint32_t c_ks = s.cfg_lin_ksplits;
                        const bool c_sp = (c_ks > 1u);
                        task_w = s.cfg_w_idx;
                        task_nb = task % c_nb;
                        const uint32_t sp = task / c_nb;
                        kc0 = c_sp ? ((sp * c_kc) / c_ks) : 0u;
                        kc1 = c_sp ? (((sp + 1u) * c_kc) / c_ks) : c_kc;
                        if (c_sp) {
                            task_partial = yprime_split + sp * c_n + task_nb * 128u;
                            partial_m_stride = 16384u;
                            do_rotate = false;
                        }
                        const uint32_t qbase_offset = (pc == 4u || pc == 12u) ? 2u : c_kc;
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = p_tid * qbase_offset;
                            s.u.exl3.in_off_lds[p_tid] = p_tid * s.cfg_lin_in_m_stride;
                            s.u.exl3.out_off_lds[p_tid] = p_tid * s.cfg_lin_out_m_stride;
                        }
                    } else if (is_linear_pack) {
                        uint32_t q_base_off = 0u;
                        uint32_t out_m_stride = kH;
                        if (pc == 0u) {
                            const bool is_v = (task >= 64u);
                            task_w = is_v ? ld.w_ple_val : ld.w_ple_key;
                            task_nb = is_v ? (task - 64u) : task;
                            task_out = reinterpret_cast<bf16_t*>(
                                args.scratch + kQwen4_35bVerifyOffUnion +
                                (is_v ? kQwen4_35bVerifyPleOffVal : kQwen4_35bVerifyPleOffKey));
                            out_m_stride = kQwen4_35bVerifyPleTokStride / 2u;
                            q_base_off = is_v ? (16u * m_p) : 0u;
                            kc1 = args.weights[task_w].cols >> 7u;
                        } else if (ld.is_gdn) {
                            const bool z_split2 =
                                (args.weights[ld.w_attn1].format != kEncBf16) &&
                                (args.weights[ld.w_attn1].rows == kGdnValFeat) &&
                                (args.weights[ld.w_attn1].cols == kH);
                            if (task < kGdnQkvTasks) {
                                task_w = ld.w_attn0;
                                task_nb = task;
                                task_out = reinterpret_cast<bf16_t*>(
                                    args.scratch + kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffQkv);
                                out_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                                q_base_off = 0u;
                                kc1 = args.weights[task_w].cols >> 7u;
                            } else if (z_split2) {
                                const uint32_t u = task - kGdnQkvTasks;
                                const uint32_t sp = u / kGdnZTasks;
                                task_w = ld.w_attn1;
                                task_nb = u % kGdnZTasks;
                                q_base_off = 16u * m_p;
                                kc0 = sp * 8u;
                                kc1 = kc0 + 8u;
                                task_partial = yprime_split + u * 128u;
                                partial_m_stride = 8192u;
                                do_rotate = false;
                            } else {
                                task_w = ld.w_attn1;
                                task_nb = task - kGdnQkvTasks;
                                task_out = reinterpret_cast<bf16_t*>(
                                    args.scratch + kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffZ);
                                out_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                                q_base_off = 16u * m_p;
                                kc1 = args.weights[task_w].cols >> 7u;
                            }
                        } else {
                            uint32_t slot_id = 0u, tok_off = 0u;
                            if (task < kQsaQTasks) {
                                task_w = ld.w_attn0; task_nb = task;
                                tok_off = kQwen4_35bVerifyQsaTokOffQproj; slot_id = 0u;
                            } else if (task < kQsaQTasks + kQsaKvTasks) {
                                task_w = ld.w_attn1; task_nb = task - kQsaQTasks;
                                tok_off = kQwen4_35bVerifyQsaTokOffKRaw; slot_id = 1u;
                            } else if (task < kQsaQTasks + 2u * kQsaKvTasks) {
                                task_w = ld.w_attn2; task_nb = task - (kQsaQTasks + kQsaKvTasks);
                                tok_off = kQwen4_35bVerifyQsaTokOffVRaw; slot_id = 2u;
                            } else {
                                task_w = ld.w_attn4; task_nb = task - (kQsaQTasks + 2u * kQsaKvTasks);
                                tok_off = kQwen4_35bVerifyQsaTokOffIdxQk; slot_id = 3u;
                            }
                            task_out = reinterpret_cast<bf16_t*>(
                                args.scratch + kQwen4_35bVerifyOffUnion + tok_off);
                            out_m_stride = kQwen4_35bVerifyQsaTokStride / 2u;
                            q_base_off = slot_id * 16u * m_p;
                            kc1 = args.weights[task_w].cols >> 7u;
                        }
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = q_base_off + p_tid * 16u;
                            s.u.exl3.in_off_lds[p_tid] = p_tid * s.cfg_lin_in_m_stride;
                            s.u.exl3.out_off_lds[p_tid] = p_tid * out_m_stride;
                        }
                    } else if (is_moe_shared_p1) {
                        const uint32_t slot_id = task >> 5u;
                        const uint32_t u = task & 31u;
                        const bool is_up = (slot_id != 0u);
                        const uint32_t sp = u >> 2u;
                        task_w = is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj;
                        task_nb = u & 3u;
                        if (task_nb >= (args.weights[task_w].rows >> 7u)) active = false;
                        task_in = sc_bf16(kQwen4_35bVerifyOffMixed);
                        task_out = sc_bf16(is_up ? kQwen4_35bVerifyOffMoeSharedUp : kQwen4_35bVerifyOffMoeSharedGate);
                        kc0 = sp * 2u;
                        kc1 = kc0 + 2u;
                        task_partial = yprime_split + (is_up ? (m_p * 4096u) : 0u) + sp * 512u + task_nb * 128u;
                        partial_m_stride = 4096u;
                        do_rotate = false;
                        if (args.weights[task_w].format == kEncBf16 && sp != 0u) active = false;
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = (is_up ? m_p * 16u : 0u) + p_tid * 16u;
                            s.u.exl3.in_off_lds[p_tid] = p_tid * kH;
                            s.u.exl3.out_off_lds[p_tid] = p_tid * kI;
                        }
                    } else if (is_moe_p1) {
                        const uint32_t c_full = s.cfg_moe_full;
                        const uint32_t c_rem = s.cfg_moe_rem;
                        const uint32_t c_rs = s.cfg_moe_routed_split;
                        const uint32_t routed_tasks = args.verify_ctrl->unique_count * (2u * kMoeNb);
                        const uint32_t shared_tasks = (ld.w_shared_down_proj != runtime::kNoWeight) ? 16u : 0u;
                        const bool shared_first = (shared_tasks + routed_tasks >= 128u);
                        const uint32_t routed_end = (c_rs > 1u) ? (c_full + c_rem * c_rs) : routed_tasks;
                        const uint32_t total_routed_pq = m_p * kTopK * 2u * 16u;
                        const bool is_shared_task = shared_first ? (task < shared_tasks) : (task >= routed_end);
                        if (!is_shared_task) {
                            const uint32_t rtask = shared_first ? (task - shared_tasks) : task;
                            const bool is_tail = (c_rs > 1u) && (rtask >= c_full);
                            const uint32_t rel = is_tail ? (rtask - c_full) : 0u;
                            const uint32_t orig_task = is_tail ? (c_full + rel / c_rs) : rtask;
                            const uint32_t u = orig_task / (2u * kMoeNb);
                            const uint32_t sub = orig_task % (2u * kMoeNb);
                            const bool is_up = (sub >= kMoeNb);
                            task_nb = is_up ? (sub - kMoeNb) : sub;
                            task_m_count = args.verify_ctrl->unique_pair_count[u];
                            task_exp = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[u]);
                            task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            task_in = sc_bf16(kQwen4_35bVerifyOffMixed);
                            task_out = sc_bf16(is_up ? kQwen4_35bVerifyOffMoeRoutedUp : kQwen4_35bVerifyOffMoeRoutedGate);
                            const uint32_t kchunks = args.weights[task_w].cols >> 7u;
                            if (is_tail) {
                                const uint32_t sp = rel % c_rs;
                                const uint32_t chunk_w = kchunks / c_rs;
                                kc0 = sp * chunk_w;
                                kc1 = kc0 + chunk_w;
                                task_partial = yprime_split + rel * (m_p * 128u);
                                partial_m_stride = 128u;
                                do_rotate = false;
                            } else {
                                kc1 = kchunks;
                            }
                            if (p_tid < task_m_count) {
                                const uint32_t pm = args.verify_ctrl->unique_pair_m[u][p_tid];
                                const uint32_t pk = args.verify_ctrl->unique_pair_k[u][p_tid];
                                const uint32_t ps = pm * 8u + pk;
                                s.u.exl3.q_base_lds[p_tid] = (ps * 2u + (is_up ? 1u : 0u)) * 16u;
                                s.u.exl3.in_off_lds[p_tid] = pm * kH;
                                s.u.exl3.out_off_lds[p_tid] = ps * kI;
                            }
                        } else {
                            task_w = ld.w_shared_down_proj;
                            task_nb = shared_first ? task : (task - routed_end);
                            task_in = sc_bf16(kQwen4_35bVerifyOffMoeSharedGate);
                            task_up = sc_bf16(kQwen4_35bVerifyOffMoeSharedUp);
                            task_out = sc_bf16(kQwen4_35bVerifyOffMoeSharedOut);
                            kc1 = args.weights[task_w].cols >> 7u;
                            if (p_tid < m_p) {
                                s.u.exl3.q_base_lds[p_tid] = total_routed_pq + p_tid * 4u;
                                s.u.exl3.in_off_lds[p_tid] = p_tid * kI;
                                s.u.exl3.out_off_lds[p_tid] = p_tid * kH;
                            }
                        }
                    } else if (is_moe_p2) {
                        const uint32_t c_full = s.cfg_moe_full;
                        const uint32_t c_rs = s.cfg_moe_routed_split;
                        const bool is_tail = (c_rs > 1u) && (task >= c_full);
                        const uint32_t rel = is_tail ? (task - c_full) : 0u;
                        const uint32_t orig_task = is_tail ? (c_full + rel / c_rs) : task;
                        const uint32_t u = orig_task >> 4u;
                        task_nb = orig_task & 15u;
                        task_m_count = args.verify_ctrl->unique_pair_count[u];
                        task_exp = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[u]);
                        task_w = ld.w_down_experts;
                        task_in = sc_bf16(kQwen4_35bVerifyOffMoeRoutedGate);
                        task_up = sc_bf16(kQwen4_35bVerifyOffMoeRoutedUp);
                        task_out = sc_bf16(kQwen4_35bVerifyOffMoeRoutedOut);
                        const uint32_t kchunks = args.weights[task_w].cols >> 7u;
                        if (is_tail) {
                            const uint32_t sp = rel % c_rs;
                            const uint32_t chunk_w = kchunks / c_rs;
                            kc0 = sp * chunk_w;
                            kc1 = kc0 + chunk_w;
                            task_partial = yprime_split + rel * (m_p * 128u);
                            partial_m_stride = 128u;
                            do_rotate = false;
                        } else {
                            kc1 = kchunks;
                        }
                        if (p_tid < task_m_count) {
                            const uint32_t pm = args.verify_ctrl->unique_pair_m[u][p_tid];
                            const uint32_t pk = args.verify_ctrl->unique_pair_k[u][p_tid];
                            const uint32_t ps = pm * 8u + pk;
                            s.u.exl3.q_base_lds[p_tid] = ps * kMoeNb;
                            s.u.exl3.in_off_lds[p_tid] = ps * kI;
                            s.u.exl3.out_off_lds[p_tid] = ps * kH;
                        }
                    }

                    if (p_tid == 0u) {
                        s_task_in = task_in;
                        s_task_up = task_up;
                        s_task_out = task_out;
                        s_task_partial = task_partial;
                    }
                    lds_barrier();
                    if (active && task_m_count > 0u) {
                        bm_exec_exl3_task<true>(
                            args.weights[task_w], task_exp, task_nb, task_m_count, kc0, kc1,
                            sc_qc(), sc_qs(), s_task_in, s_task_up, do_rotate, s_task_out,
                            s_task_partial, partial_m_stride, s, p_tid);
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);

                if (is_linear && s.cfg_lin_ksplits > 1u) {
                    if ((kTpSize == 1u || kTpSize == 2u) && pc == 9u && s.cfg_lin_n == kH &&
                        s.cfg_lin_out_off == kQwen4_35bVerifyOffSublayer) {
                        if (p_tid == 0u) {
                            s.fused_o_proj_splits = s.cfg_lin_ksplits;
                            s.fused_o_proj_w = s.cfg_w_idx;
                        }
                        lds_barrier();
                    } else {
                        const uint32_t c_n = s.cfg_lin_n;
                        const uint32_t c_nb = s.cfg_lin_nblocks;
                        const uint32_t c_ks = s.cfg_lin_ksplits;
                        const uint16_t* svh = static_cast<const uint16_t*>(args.weights[s.cfg_w_idx].payload.exl3.svh);
                        bf16_t* out_dst = (s.cfg_lin_out_off == kExtFinalOut)
                            ? args.final_hidden_out : sc_bf16(s.cfg_lin_out_off);
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        for (uint32_t nb = cta; nb < c_nb; nb += active_grid()) {
                            for (uint32_t m0 = 0u; m0 < m_p; m0 += kQwen4_35bVerifyTileM) {
                                const uint32_t tile_m = (m_p - m0) > kQwen4_35bVerifyTileM
                                    ? kQwen4_35bVerifyTileM : (m_p - m0);
                                for (uint32_t w = warp; w < tile_m; w += 8u) {
                                    float* acc = s.u.exl3.accum + w * 128u;
                                    for (uint32_t i = lane; i < 128u; i += 32u) {
                                        float sum = 0.0f;
                                        const float* myp = yprime_split + static_cast<size_t>(m0 + w) * 16384u + nb * 128u + i;
                                        for (uint32_t sp = 0u; sp < c_ks; ++sp) sum += myp[sp * c_n];
                                        acc[i] = sum;
                                    }
                                }
                                lds_barrier();
                                bm_rotate_out_128_bf16_m(
                                    s.u.exl3.accum, 128u, svh + nb * 128u,
                                    out_dst + static_cast<size_t>(m0) * s.cfg_lin_out_m_stride + nb * 128u,
                                    s.cfg_lin_out_m_stride, tile_m, p_tid);
                            }
                        }
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                }

                const uint32_t r_moe_rs = s.cfg_moe_routed_split;
                if ((is_moe_p1 || is_moe_p2) && r_moe_rs > 1u) {
                    const uint32_t r_moe_rem = s.cfg_moe_rem;
                    const uint32_t r_moe_full = s.cfg_moe_full;
                    if (cta < r_moe_rem) {
                        const uint32_t orig = r_moe_full + cta;
                        const uint32_t u = is_moe_p1 ? (orig >> 3u) : (orig >> 4u);
                        const uint32_t sub_p1 = orig & 7u;
                        const bool is_up = is_moe_p1 ? (sub_p1 >= 4u) : false;
                        const uint32_t nb = is_moe_p1 ? (is_up ? (sub_p1 - 4u) : sub_p1) : (orig & 15u);
                        const uint32_t tw_idx = is_moe_p1
                            ? (is_up ? ld.w_up_experts : ld.w_gate_experts)
                            : ld.w_down_experts;
                        const uint32_t m_cnt = args.verify_ctrl->unique_pair_count[u];
                        const uint32_t exp_id = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[u]);
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        if (p_tid < m_cnt) {
                            const uint32_t pm = args.verify_ctrl->unique_pair_m[u][p_tid];
                            const uint32_t pk = args.verify_ctrl->unique_pair_k[u][p_tid];
                            const uint32_t ps = pm * 8u + pk;
                            s.u.exl3.out_off_lds[p_tid] = ps * (is_moe_p1 ? kI : kH);
                        }
                        lds_barrier();
                        const auto& tw = args.weights[tw_idx];
                        const uint16_t* svh = reinterpret_cast<const uint16_t*>(
                            static_cast<const uint8_t*>(tw.payload.exl3.svh) +
                            static_cast<uint64_t>(exp_id) * tw.payload.exl3.svh_batch_stride_bytes);
                        bf16_t* dst = is_moe_p1
                            ? sc_bf16(is_up ? kQwen4_35bVerifyOffMoeRoutedUp : kQwen4_35bVerifyOffMoeRoutedGate)
                            : sc_bf16(kQwen4_35bVerifyOffMoeRoutedOut);
                        for (uint32_t m0 = 0u; m0 < m_cnt; m0 += kQwen4_35bVerifyTileM) {
                            const uint32_t tile_m = (m_cnt - m0) > kQwen4_35bVerifyTileM
                                ? kQwen4_35bVerifyTileM : (m_cnt - m0);
                            for (uint32_t w = warp; w < tile_m; w += 8u) {
                                const float* yp = yprime_split +
                                    cta * r_moe_rs * (m_p * 128u) + (m0 + w) * 128u;
                                float* acc = s.u.exl3.accum + w * 128u;
                                for (uint32_t i = lane; i < 128u; i += 32u) {
                                    float sum = 0.0f;
                                    for (uint32_t sp = 0u; sp < r_moe_rs; ++sp) {
                                        sum += yp[sp * (m_p * 128u) + i];
                                    }
                                    acc[i] = sum;
                                }
                            }
                            lds_barrier();
                            bm_rotate_out_128_bf16_scatter(
                                s.u.exl3.accum, 128u, svh + nb * 128u,
                                dst, nb * 128u, m0, tile_m, s, p_tid);
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                }
            }

            if (pc == 0u) {
                pc = 2u;
            } else if (pc == 3u || pc == 11u) {
                const uint32_t up_w = is_final_mixer ? args.w_mixer_up
                    : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up);
                const bool need_pq = !is_hc_fast_enc(args.weights[up_w].format);
                const uint32_t warp = p_tid >> 5u;
                const uint32_t lane = p_tid & 31u;
                for (uint32_t m = cta; m < m_p; m += active_grid()) {
                    bf16_t* hc = sc_bf16(kQwen4_35bVerifyOffHcLow) + m * 256u;
                    const float x = bf16_ptr(hc + p_tid) * (1.0f / static_cast<float>(kHc));
                    const bf16_t v = to_bf16(x / (1.0f + __expf(-x)));
                    hc[p_tid] = v;
                    if (need_pq) {
                        s.red[p_tid] = bf16_ptr(&v);
                        lds_barrier();
                        if (warp < 2u) {
                            const uint16_t* suh = static_cast<const uint16_t*>(args.weights[up_w].payload.exl3.suh) +
                                                  warp * 128u + lane * 4u;
                            const float* ga = s.red + warp * 128u + lane * 4u;
                            float qsc = 0.0f;
                            const uint32_t packed = quantize_128_chunk(
                                ga[0] * f16_bits_to_f32(suh[0]),
                                ga[1] * f16_bits_to_f32(suh[1]),
                                ga[2] * f16_bits_to_f32(suh[2]),
                                ga[3] * f16_bits_to_f32(suh[3]),
                                lane, qsc, true);
                            sc_qc()[(m * 2u + warp) * 32u + lane] = packed;
                            if (lane == 0u) sc_qs()[m * 2u + warp] = qsc;
                        }
                        lds_barrier();
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);
                ++pc;
            } else if (pc == 5u) {
                pc = 9u;
            } else {
                ++pc;
            }
        }
    }
    if constexpr (kTpSize == 2u) {
        if (blockIdx.x == 0u && threadIdx.x == 0u && args.fg_my_flags != nullptr) {
            tp_st32_sys(args.fg_my_flags + 4u, s.tp_seq);
            tp_wait_stores();
        }
    }
}

struct BmHsOffsets {
    size_t xh;
    size_t gscale;
    size_t gbias;
    size_t bmax;
    size_t list;
    size_t unique_blocks;
    size_t row_masks;
    size_t unique_count;
};

__device__ __forceinline__ size_t bm_align_256(size_t v) noexcept {
    return (v + 255u) & ~size_t{255u};
}

__device__ __forceinline__ BmHsOffsets bm_hs_offsets(
    uint32_t rows, uint32_t vocab, uint32_t hidden, uint32_t hot) noexcept {
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t eff_hot = hot > nb ? nb : hot;
    const size_t max_picks = static_cast<size_t>(rows) * eff_hot;
    const size_t max_unique = max_picks < static_cast<size_t>(nb) ? max_picks : static_cast<size_t>(nb);
    const bool use_wmma = rows > 4u;
    BmHsOffsets o{};
    size_t cur = 0u;
    o.xh = cur;
    if (!use_wmma) cur = bm_align_256(cur + static_cast<size_t>(rows) * hidden * sizeof(uint16_t));
    o.gscale = cur;
    if (!use_wmma) cur = bm_align_256(cur + static_cast<size_t>(rows) * groups * sizeof(float));
    o.gbias = cur;
    cur = bm_align_256(cur + static_cast<size_t>(rows) * groups * sizeof(float));
    o.bmax = cur;
    cur = bm_align_256(cur + static_cast<size_t>(rows) * nb * sizeof(float));
    o.list = cur;
    cur = bm_align_256(cur + max_picks * sizeof(int32_t));
    o.unique_blocks = cur;
    cur = bm_align_256(cur + max_unique * sizeof(int32_t));
    o.row_masks = cur;
    cur = bm_align_256(cur + max_unique * sizeof(uint64_t));
    o.unique_count = cur;
    return o;
}

typedef _Float16 bm_h2_t __attribute__((ext_vector_type(2)));
typedef const __attribute__((address_space(4))) uint32_t* bm_cu32p;
typedef const __attribute__((address_space(4))) float* bm_cf32p;

__device__ __forceinline__ uint4 bm_hs_nt_u4(const uint4* ptr) {
#if SHELF_BATCH_MTP_GFX12
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    const u32x4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t bm_u4_lane(const uint4& v, int q) {
    return q == 0 ? v.x : (q == 1 ? v.y : (q == 2 ? v.z : v.w));
}

__device__ __forceinline__ float bm_fdot2(uint32_t hb, uint32_t xr, float acc) {
#if SHELF_BATCH_MTP_GFX12
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(bm_h2_t, hb), __builtin_bit_cast(bm_h2_t, xr), acc, false);
#else
    const bm_h2_t a = __builtin_bit_cast(bm_h2_t, hb);
    const bm_h2_t b = __builtin_bit_cast(bm_h2_t, xr);
    return acc + static_cast<float>(a[0]) * static_cast<float>(b[0]) +
           static_cast<float>(a[1]) * static_cast<float>(b[1]);
#endif
}

template <int MT>
__device__ __forceinline__ void bm_hs_fwd_wmma_body(const mcu::McuBatchMtpHeadArgs* a) {
    constexpr uint32_t kRowsTile = static_cast<uint32_t>(MT) * 16u;
    constexpr uint32_t kSmStride = 136u;
    __shared__ __align__(16) int8_t smem_a[kRowsTile * kSmStride];
    __shared__ float smem_gs[kRowsTile];
    __shared__ float smem_gb[kRowsTile];
    __shared__ float wmax[kRowsTile][8];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t rows = a->rows;
    const uint32_t layout_rows = a->layout_rows != 0u ? a->layout_rows : rows;
    const uint32_t vocab = a->vocab;
    const uint32_t hidden = a->hidden_size;
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t j = blockIdx.x * 128u + wave * 16u + col;

    const BmHsOffsets off = bm_hs_offsets(layout_rows, vocab, hidden, a->hot);
    auto* sb = static_cast<uint8_t*>(a->scratch);
    const float* gbias = reinterpret_cast<const float*>(sb + off.gbias);
    float* bmax = reinterpret_cast<float*>(sb + off.bmax);
    const uint4* codes = static_cast<const uint4*>(a->screen_codes);
    const uint16_t* scales = a->screen_scales;

    for (uint32_t r_base = 0u; r_base < rows; r_base += kRowsTile) {
        const uint32_t cur_rows = (rows - r_base) < kRowsTile ? (rows - r_base) : kRowsTile;
        float out[MT][8];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) out[mt][i] = 0.0f;
        }
        const uint4* col_base = codes + j;
        uint4 cw = bm_hs_nt_u4(col_base + static_cast<size_t>(half) * vocab);
        uint4 hi4 = make_uint4(0u, 0u, 0u, 0u);
        if (half == 0u) hi4 = bm_hs_nt_u4(col_base + static_cast<size_t>(2u) * vocab);

        for (uint32_t g = 0u; g < groups; ++g) {
            constexpr uint32_t kChunks = kRowsTile * 16u;
#pragma unroll
            for (uint32_t idx = tid; idx < kChunks; idx += 256u) {
                const uint32_t lr = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                uint64_t val = 0u;
                if (lr < cur_rows) {
                    __builtin_memcpy(&val, a->x_codes + static_cast<size_t>(r_base + lr) * a->code_stride + g * 128u + c8 * 8u, sizeof(val));
                }
                *reinterpret_cast<uint64_t*>(smem_a + lr * kSmStride + c8 * 8u) = val;
            }
            if (tid < kRowsTile) {
                smem_gs[tid] = (tid < cur_rows) ? a->x_scales[static_cast<size_t>(r_base + tid) * a->scale_stride + g] : 0.0f;
                smem_gb[tid] = (tid < cur_rows) ? gbias[static_cast<size_t>(r_base + tid) * groups + g] : 0.0f;
            }
            lds_barrier();

            const uint32_t hi_z = __shfl_xor(hi4.z, 16, 32);
            const uint32_t hi_w = __shfl_xor(hi4.w, 16, 32);
            const uint32_t hw0 = (half == 0u) ? hi4.x : hi_z;
            const uint32_t hw1 = (half == 0u) ? hi4.y : hi_w;

            uint4 nxt_cw = cw;
            uint4 nxt_hi4 = hi4;
            if (g + 1u < groups) {
                const uint32_t gn = g + 1u;
                nxt_cw = bm_hs_nt_u4(col_base + static_cast<size_t>(3u * gn + half) * vocab);
                if (half == 0u) nxt_hi4 = bm_hs_nt_u4(col_base + static_cast<size_t>(3u * gn + 2u) * vocab);
            }
            const float sw = f16_bits_to_f32(scales[static_cast<size_t>(g) * vocab + j]);

            int32x8_t acc[MT];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) acc[mt] = int32x8_t{};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t wq = bm_u4_lane(cw, q);
                const uint32_t hw = (q < 2) ? hw0 : hw1;
                const uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);
                const uint32_t p0 = (wq & 0x00030003u) | (hs & 0x00040004u);
                const uint32_t p1 = ((wq >> 2u) & 0x00030003u) | ((hs >> 1u) & 0x00040004u);
                const uint32_t p2 = ((wq >> 4u) & 0x00030003u) | ((hs >> 2u) & 0x00040004u);
                const uint32_t p3 = ((wq >> 6u) & 0x00030003u) | ((hs >> 3u) & 0x00040004u);
                const uint32_t p4 = ((wq >> 8u) & 0x00030003u) | ((hs >> 4u) & 0x00040004u);
                const uint32_t p5 = ((wq >> 10u) & 0x00030003u) | ((hs >> 5u) & 0x00040004u);
                const uint32_t p6 = ((wq >> 12u) & 0x00030003u) | ((hs >> 6u) & 0x00040004u);
                const uint32_t p7 = ((wq >> 14u) & 0x00030003u) | ((hs >> 7u) & 0x00040004u);
                const uint32_t lo0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
                const uint32_t lo1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
                const uint32_t hi0 = __builtin_amdgcn_perm(p5, p4, 0x06040200u);
                const uint32_t hi1 = __builtin_amdgcn_perm(p7, p6, 0x06040200u);
                const uint32_t send0 = (half == 0u) ? hi0 : lo0;
                const uint32_t send1 = (half == 0u) ? hi1 : lo1;
                const uint32_t recv0 = __shfl_xor(send0, 16, 32);
                const uint32_t recv1 = __shfl_xor(send1, 16, 32);
                const int32x2_t bA{
                    static_cast<int32_t>((half == 0u) ? lo0 : recv0),
                    static_cast<int32_t>((half == 0u) ? lo1 : recv1)};
                const int32x2_t bB{
                    static_cast<int32_t>((half == 0u) ? recv0 : hi0),
                    static_cast<int32_t>((half == 0u) ? recv1 : hi1)};
                const uint32_t kA = static_cast<uint32_t>(q) * 16u + half * 8u;
                const uint32_t kB = 64u + kA;
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint32_t row_off = (static_cast<uint32_t>(mt) * 16u + col) * kSmStride;
                    const int32x2_t aA = *reinterpret_cast<const int32x2_t*>(smem_a + row_off + kA);
                    acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aA, true, bA, acc[mt], false);
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const uint32_t row_off = (static_cast<uint32_t>(mt) * 16u + col) * kSmStride;
                    const int32x2_t aB = *reinterpret_cast<const int32x2_t*>(smem_a + row_off + kB);
                    acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aB, true, bB, acc[mt], false);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t lr = static_cast<uint32_t>(mt) * 16u + half * 8u + static_cast<uint32_t>(i);
                    if (lr < cur_rows) {
                        out[mt][i] += (sw * smem_gs[lr]) * (static_cast<float>(acc[mt][i]) - smem_gb[lr]);
                    }
                }
            }
            cw = nxt_cw;
            hi4 = nxt_hi4;
            if (g + 1u < groups) lds_barrier();
        }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t lr = static_cast<uint32_t>(mt) * 16u + half * 8u + static_cast<uint32_t>(i);
                const float v = out[mt][i];
                float m = (lr < cur_rows && v == v) ? v : -INFINITY;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
                if (col == 0u && lr < cur_rows) wmax[lr][wave] = m;
            }
        }
        lds_barrier();
        if (tid < cur_rows) {
            const float m0 = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
            const float m1 = fmaxf(fmaxf(wmax[tid][4], wmax[tid][5]), fmaxf(wmax[tid][6], wmax[tid][7]));
            bmax[static_cast<size_t>(r_base + tid) * nb + blockIdx.x] = fmaxf(m0, m1);
        }
        lds_barrier();
    }
}

__device__ __forceinline__ uint32_t bm_screen_ord(float v) {
    if (!(v == v)) return 0x007fffffu;
    const uint32_t u = (v == 0.0f) ? 0u : __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ void bm_shfl_swap(uint32_t& k, int& i, int mask, bool desc) {
    const uint32_t ok = __shfl_xor(k, mask, 32);
    const int oi = __shfl_xor(i, mask, 32);
    const bool me_gt = (k > ok) || (k == ok && i < oi);
    const bool hi = (threadIdx.x & mask) != 0;
    if ((desc ? !hi : hi) ? !me_gt : me_gt) {
        k = ok;
        i = oi;
    }
}

__device__ __forceinline__ void bm_sort32(uint32_t& k, int& i, bool desc) {
    const int lane = static_cast<int>(threadIdx.x & 31u);
#pragma unroll
    for (int sz = 2; sz <= 32; sz <<= 1) {
        const bool dir = ((lane & sz) == 0) ? desc : !desc;
#pragma unroll
        for (int st = sz >> 1; st > 0; st >>= 1) bm_shfl_swap(k, i, st, dir);
    }
}

__device__ __forceinline__ void bm_pair_swap(uint32_t& ka, int& ia, uint32_t& kb, int& ib, bool desc) {
    const bool a_gt = (ka > kb) || (ka == kb && ia < ib);
    if (desc ? !a_gt : a_gt) {
        const uint32_t tk = ka; ka = kb; kb = tk;
        const int ti = ia; ia = ib; ib = ti;
    }
}

__device__ __forceinline__ void bm_sort64(uint32_t& k0, int& i0, uint32_t& k1, int& i1, bool desc) {
    bm_sort32(k0, i0, desc);
    bm_sort32(k1, i1, !desc);
    bm_pair_swap(k0, i0, k1, i1, desc);
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        bm_shfl_swap(k0, i0, st, desc);
        bm_shfl_swap(k1, i1, st, desc);
    }
}

__device__ __forceinline__ void bm_sort128(uint32_t (&k)[4], int (&i)[4]) {
    bm_sort64(k[0], i[0], k[1], i[1], true);
    bm_sort64(k[2], i[2], k[3], i[3], false);
    bm_pair_swap(k[0], i[0], k[2], i[2], true);
    bm_pair_swap(k[1], i[1], k[3], i[3], true);
    bm_pair_swap(k[0], i[0], k[1], i[1], true);
    bm_pair_swap(k[2], i[2], k[3], i[3], true);
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) {
        bm_shfl_swap(k[0], i[0], st, true);
        bm_shfl_swap(k[1], i[1], st, true);
        bm_shfl_swap(k[2], i[2], st, true);
        bm_shfl_swap(k[3], i[3], st, true);
    }
}

__device__ __forceinline__ void bm_copy_u16_vec(
    uint16_t* dst, const uint16_t* src, uint32_t elems, uint32_t tid, uint32_t stride) {
    const size_t bytes = static_cast<size_t>(elems) * sizeof(uint16_t);
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u;
    if (aligned16) {
        const uint32_t vecs = static_cast<uint32_t>(bytes >> 4u);
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = tid; i < vecs; i += stride) d4[i] = s4[i];
        const uint32_t tail_begin = vecs << 3u;
        for (uint32_t i = tail_begin + tid; i < elems; i += stride) dst[i] = src[i];
        return;
    }
    for (uint32_t i = tid; i < elems; i += stride) dst[i] = src[i];
}

__device__ __forceinline__ void bm_copy_bytes_vec(
    uint8_t* dst, const uint8_t* src, uint32_t bytes, uint32_t tid, uint32_t stride) {
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u;
    if (aligned16) {
        const uint32_t vecs = bytes >> 4u;
        auto* d4 = reinterpret_cast<uint4*>(dst);
        const auto* s4 = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = tid; i < vecs; i += stride) d4[i] = s4[i];
        const uint32_t tail_begin = vecs << 4u;
        for (uint32_t i = tail_begin + tid; i < bytes; i += stride) dst[i] = src[i];
        return;
    }
    for (uint32_t i = tid; i < bytes; i += stride) dst[i] = src[i];
}

__device__ __forceinline__ uint16_t bm_load_u16_unaligned(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 bm_load_u32x4_unaligned(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint16_t bm_f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint4 bm_unpack_8_nibbles_bf16(
    uint32_t pack, float s, const float* __restrict__ codebook) {
    const uint16_t b0 = bm_f32_to_bf16_rne(s * codebook[(pack >> 0u) & 15u]);
    const uint16_t b1 = bm_f32_to_bf16_rne(s * codebook[(pack >> 4u) & 15u]);
    const uint16_t b2 = bm_f32_to_bf16_rne(s * codebook[(pack >> 8u) & 15u]);
    const uint16_t b3 = bm_f32_to_bf16_rne(s * codebook[(pack >> 12u) & 15u]);
    const uint16_t b4 = bm_f32_to_bf16_rne(s * codebook[(pack >> 16u) & 15u]);
    const uint16_t b5 = bm_f32_to_bf16_rne(s * codebook[(pack >> 20u) & 15u]);
    const uint16_t b6 = bm_f32_to_bf16_rne(s * codebook[(pack >> 24u) & 15u]);
    const uint16_t b7 = bm_f32_to_bf16_rne(s * codebook[(pack >> 28u) & 15u]);
    return make_uint4(
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u),
        static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16u),
        static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16u));
}

__device__ __forceinline__ void bm_reduce_row_argmax_val(
    const float* vals,
    const int32_t* ids,
    uint32_t count,
    uint32_t lane,
    float& out_val,
    int32_t& out_id) {
    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    for (uint32_t i = lane; i < count; i += 32u) {
        const float v = vals[i];
        const int32_t id = ids[i];
        if (v > bv || (v == bv && id < bi)) {
            bv = v;
            bi = id;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int32_t oi = __shfl_xor(bi, o, 32);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (isfinite(bv) && bi != INT32_MAX) {
        out_val = bv;
        out_id = bi;
    } else {
        out_val = -INFINITY;
        out_id = -1;
    }
}

__device__ __forceinline__ int32_t bm_reduce_row_argmax(
    const float* vals,
    const int32_t* ids,
    uint32_t count,
    uint32_t lane) {
    float bv = -INFINITY;
    int32_t bi = -1;
    bm_reduce_row_argmax_val(vals, ids, count, lane, bv, bi);
    return bi;
}

}

#if defined(SHELF_GPU_MCU_HSACO)

#define SHELF_BMTP_COOP_WAVES __attribute__((amdgpu_waves_per_eu(12, 12)))

template <uint32_t kTpSize>
__device__ __forceinline__ void bm_draft_coop_dispatch(const mcu::McuBatchMtpDraftArgs* a) {
    __shared__ uint64_t* counter;
    if (threadIdx.x == 0u) {
        const auto* record = mcu::mcu_chain_rec_ptr();
        counter = mcu::mcu_chain_valid(record) ? record->ctr : nullptr;
    }
    mcu::mcu_chain_wait_1d<true>();
    bm_draft_fp8_body<kTpSize>(*a);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (bm_vector_u32(threadIdx.x) == 0u && counter != nullptr) {
        __hip_atomic_fetch_add(counter, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_fp8(const mcu::McuBatchMtpDraftArgs* a) {
    bm_draft_coop_dispatch<1u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_tp2_fp8(const mcu::McuBatchMtpDraftArgs* a) {
    bm_draft_coop_dispatch<2u>(a);
}

template <KVCacheDType DType, bool kTreeM13 = false, uint32_t kTpSize = 1u>
__device__ __forceinline__ void bm_verify_coop_dispatch(const mcu::McuBatchMtpVerifyArgs* a) {
    __shared__ uint64_t* counter;
    if (threadIdx.x == 0u) {
        const auto* record = mcu::mcu_chain_rec_ptr();
        counter = mcu::mcu_chain_valid(record) ? record->ctr : nullptr;
    }
    mcu::mcu_chain_wait_1d<true>();
    bm_verify_body<DType, kTreeM13, kTpSize>(*a);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (bm_vector_u32(threadIdx.x) == 0u && counter != nullptr) {
        __hip_atomic_fetch_add(counter, 1ull, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_rotg4(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::ROTG4, false, 1u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_bf16(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::BF16, false, 1u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_fp8(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::FP8_E4M3, false, 1u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_rotg4(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::ROTG4, false, 2u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_bf16(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::BF16, false, 2u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_fp8(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::FP8_E4M3, false, 2u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tree_m13_rotg4(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::ROTG4, true, 1u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tree_m13_bf16(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::BF16, true, 1u>(a);
}

extern "C" __global__ __launch_bounds__(kThreads) SHELF_BMTP_COOP_WAVES
void shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tree_m13_fp8(const mcu::McuBatchMtpVerifyArgs* a) {
    bm_verify_coop_dispatch<KVCacheDType::FP8_E4M3, true, 1u>(a);
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_batch_hs_rotate_prep(const mcu::McuBatchMtpHeadArgs* a) {
    mcu::mcu_chain_wait<true>();
    const uint32_t r = blockIdx.x;
    const uint32_t g = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t groups = a->hidden_size >> 7u;
    if (r < a->rows && g < groups) {
        const uint32_t layout_rows = a->layout_rows != 0u ? a->layout_rows : a->rows;
        const BmHsOffsets off = bm_hs_offsets(layout_rows, a->vocab, a->hidden_size, a->hot);
        auto* sb = static_cast<uint8_t*>(a->scratch);
        __shared__ int8_t s_q[128];
        __shared__ float s_scale;
        __shared__ float wsum[4];
        if (wave == 0u) {
            const uint32_t col4 = g * 128u + lane * 4u;
            const u32x2_t xp = *reinterpret_cast<const u32x2_t*>(
                a->hidden + static_cast<size_t>(r) * a->input_stride + col4);
            const u32x2_t sp = *reinterpret_cast<const u32x2_t*>(a->suh + col4);
            float v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) * f16_bits_to_f32(static_cast<uint16_t>(sp[0] & 0xFFFFu));
            float v1 = __uint_as_float(xp[0] & 0xFFFF0000u) * f16_bits_to_f32(static_cast<uint16_t>(sp[0] >> 16u));
            float v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) * f16_bits_to_f32(static_cast<uint16_t>(sp[1] & 0xFFFFu));
            float v3 = __uint_as_float(xp[1] & 0xFFFF0000u) * f16_bits_to_f32(static_cast<uint16_t>(sp[1] >> 16u));
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor(peak, o, 32));
            const float sc = peak * (1.0f / 127.0f);
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            auto q8 = [&](float v) -> int8_t {
                return static_cast<int8_t>(static_cast<int32_t>(fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f)));
            };
            const int8_t c0 = q8(v0), c1 = q8(v1), c2 = q8(v2), c3 = q8(v3);
            s_q[lane * 4u + 0u] = c0;
            s_q[lane * 4u + 1u] = c1;
            s_q[lane * 4u + 2u] = c2;
            s_q[lane * 4u + 3u] = c3;
            const uint32_t packed =
                (static_cast<uint32_t>(static_cast<uint8_t>(c0))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24u);
            *reinterpret_cast<uint32_t*>(a->x_codes + static_cast<size_t>(r) * a->code_stride + col4) = packed;
            if (lane == 0u) {
                s_scale = sc;
                a->x_scales[static_cast<size_t>(r) * a->scale_stride + g] = sc;
            }
            if (layout_rows > 4u) {
                int32_t isum = static_cast<int32_t>(c0) + static_cast<int32_t>(c1) +
                               static_cast<int32_t>(c2) + static_cast<int32_t>(c3);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) isum += __shfl_xor(isum, o, 32);
                if (lane == 0u) {
                    reinterpret_cast<float*>(sb + off.gbias)[static_cast<size_t>(r) * groups + g] =
                        3.5f * static_cast<float>(isum);
                }
            }
        }
        if (layout_rows <= 4u) {
            lds_barrier();
            auto* xh = reinterpret_cast<_Float16*>(sb + off.xh);
            auto* gscale = reinterpret_cast<float*>(sb + off.gscale);
            auto* gbias = reinterpret_cast<float*>(sb + off.gbias);
            const float v = static_cast<float>(s_q[tid]) * (1.0f / 128.0f);
            xh[static_cast<size_t>(r) * a->hidden_size + g * 128u + tid] = static_cast<_Float16>(v);
            float sum = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            if (lane == 0u) wsum[wave] = sum;
            lds_barrier();
            if (tid == 0u) {
                const float tot = wsum[0] + wsum[1] + wsum[2] + wsum[3];
                gscale[static_cast<size_t>(r) * groups + g] = 128.0f * s_scale;
                gbias[static_cast<size_t>(r) * groups + g] = 1027.5f * tot;
            }
        }
    }
    mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_batch_hs_fwd_r4(const mcu::McuBatchMtpHeadArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    __shared__ float wmax[4][4];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t rows = a->rows;
    const uint32_t layout_rows = a->layout_rows != 0u ? a->layout_rows : rows;
    const uint32_t vocab = a->vocab;
    const uint32_t hidden = a->hidden_size;
    const uint32_t groups = hidden >> 7u;
    const uint32_t nb = vocab >> 7u;
    const uint32_t j = blockIdx.x * 128u + tid;

    const BmHsOffsets off = bm_hs_offsets(layout_rows, vocab, hidden, a->hot);
    auto* sb = static_cast<uint8_t*>(a->scratch);
    const auto* xh = reinterpret_cast<const _Float16*>(sb + off.xh);
    const auto* gscale = reinterpret_cast<const float*>(sb + off.gscale);
    const auto* gbias = reinterpret_cast<const float*>(sb + off.gbias);
    auto* bmax = reinterpret_cast<float*>(sb + off.bmax);
    const uint4* col = static_cast<const uint4*>(a->screen_codes) + j;
    const uint16_t* scales = a->screen_scales;

    float out[4]{0.0f, 0.0f, 0.0f, 0.0f};
    uint4 ring[2][3];
    uint16_t ring_s[2];
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const uint32_t g = static_cast<uint32_t>(p) < groups ? static_cast<uint32_t>(p) : (groups - 1u);
#pragma unroll
        for (int s_i = 0; s_i < 3; ++s_i) {
            ring[p][s_i] = bm_hs_nt_u4(col + static_cast<size_t>(3u * g + static_cast<uint32_t>(s_i)) * vocab);
        }
        ring_s[p] = __builtin_nontemporal_load(scales + static_cast<size_t>(g) * vocab + j);
    }

#pragma clang loop unroll(disable)
    for (uint32_t g0 = 0u; g0 < groups; g0 += 2u) {
#pragma unroll
        for (int pp = 0; pp < 2; ++pp) {
            const uint32_t g = g0 + static_cast<uint32_t>(pp);
            uint4 cur[3]{ring[pp][0], ring[pp][1], ring[pp][2]};
            const float sw = f16_bits_to_f32(ring_s[pp]);
            const uint32_t gn = g + 2u;
            if (gn < groups) {
#pragma unroll
                for (int s_i = 0; s_i < 3; ++s_i) {
                    ring[pp][s_i] = bm_hs_nt_u4(col + static_cast<size_t>(3u * gn + static_cast<uint32_t>(s_i)) * vocab);
                }
                ring_s[pp] = __builtin_nontemporal_load(scales + static_cast<size_t>(gn) * vocab + j);
            }
            float acc[4]{0.0f, 0.0f, 0.0f, 0.0f};
            for (int h = 0; h < 2; ++h) {
                const uint4 ch = h == 0 ? cur[0] : cur[1];
                for (int q = 0; q < 4; ++q) {
                    const uint32_t k0 = g * 128u + static_cast<uint32_t>(h * 64 + q * 16);
                    const uint32_t wq = bm_u4_lane(ch, q);
                    uint32_t hb[8];
                    const uint32_t hw = bm_u4_lane(cur[2], h * 2 + (q >> 1));
                    const uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint32_t lo = ((wq >> (2u * static_cast<uint32_t>(p))) & 0x00030003u) | 0x64006400u;
                        hb[p] = lo | ((hs >> static_cast<uint32_t>(p)) & 0x00040004u);
                    }
#pragma unroll
                    for (uint32_t r = 0u; r < 4u; ++r) {
                        if (r < rows) {
                            const bm_cu32p xr = (bm_cu32p)(xh + static_cast<size_t>(r) * hidden + k0);
#pragma unroll
                            for (int p = 0; p < 8; ++p) acc[r] = bm_fdot2(hb[p], xr[p], acc[r]);
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                if (r < rows) {
                    const size_t idx = static_cast<size_t>(r) * groups + g;
                    out[r] += (sw * ((bm_cf32p)gscale)[idx]) * (acc[r] - ((bm_cf32p)gbias)[idx]);
                }
            }
        }
    }
#pragma unroll
    for (uint32_t r = 0u; r < 4u; ++r) {
        if (r < rows) {
            const float v = out[r];
            float m = (v == v) ? v : -INFINITY;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (lane == 0u) wmax[r][wave] = m;
        }
    }
    lds_barrier();
    if (tid < rows) {
        bmax[static_cast<size_t>(tid) * nb + blockIdx.x] =
            fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
    }
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_batch_hs_fwd_wmma16(const mcu::McuBatchMtpHeadArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    bm_hs_fwd_wmma_body<1>(a);
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_batch_hs_fwd_wmma48(const mcu::McuBatchMtpHeadArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    bm_hs_fwd_wmma_body<3>(a);
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(512)
void shelf_gpu_mcu_batch_hs_pick(const mcu::McuBatchMtpHeadArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    __shared__ uint32_t sm_lo[16];
    __shared__ uint32_t sm_hi[16];
    __shared__ uint16_t sm_cnt[16][16];
    __shared__ uint32_t cand_k[128];
    __shared__ int cand_i[128];
    __shared__ uint32_t sh_meta[8];

    const uint32_t layout_rows = a->layout_rows != 0u ? a->layout_rows : a->rows;
    const BmHsOffsets off = bm_hs_offsets(layout_rows, a->vocab, a->hidden_size, a->hot);
    auto* sb = static_cast<uint8_t*>(a->scratch);
    const float* bmax = reinterpret_cast<const float*>(sb + off.bmax);
    int32_t* list = reinterpret_cast<int32_t*>(sb + off.list);
    int32_t* unique_blocks = reinterpret_cast<int32_t*>(sb + off.unique_blocks);
    uint64_t* row_masks = reinterpret_cast<uint64_t*>(sb + off.row_masks);
    uint32_t* unique_count = reinterpret_cast<uint32_t*>(sb + off.unique_count);
    const int nb = static_cast<int>(a->vocab >> 7u);
    const int hot = static_cast<int>(a->hot);
    const bool single_row = (layout_rows == 1u);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x);

    if (row < static_cast<int>(a->rows)) {
        if (nb <= hot) {
            if (tid < nb) {
                if (single_row) { unique_blocks[tid] = tid; row_masks[tid] = 1ull; }
                else { list[row * hot + tid] = tid; }
            }
            if (single_row && tid == 0) *unique_count = static_cast<uint32_t>(nb);
        } else {
            const float* src = bmax + static_cast<size_t>(row) * static_cast<size_t>(nb);
            const uint32_t ninf_k = 0x007fffffu;
            uint32_t kv[4];
            int iv[4];
            uint32_t lmax = 0u, lmin = 0xffffffffu;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = tid + j * 512;
                iv[j] = idx;
                if (idx < nb) {
                    const uint32_t k = bm_screen_ord(src[idx]);
                    kv[j] = k;
                    if (k > lmax) lmax = k;
                    if (k < lmin) lmin = k;
                } else {
                    kv[j] = ninf_k;
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                lmax = max(lmax, __shfl_xor(lmax, o, 32));
                lmin = min(lmin, __shfl_xor(lmin, o, 32));
            }
            if (lane == 0) { sm_hi[wave] = lmax; sm_lo[wave] = lmin; }
            lds_barrier();
            if (wave == 0) {
                uint32_t gmax = (lane < 16) ? sm_hi[lane] : 0u;
                uint32_t gmin = (lane < 16) ? sm_lo[lane] : 0xffffffffu;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    gmax = max(gmax, __shfl_xor(gmax, o, 32));
                    gmin = min(gmin, __shfl_xor(gmin, o, 32));
                }
                if (lane == 0) { sh_meta[0] = gmax; sh_meta[1] = gmin; }
            }
            lds_barrier();

            uint32_t hi = sh_meta[0], lo = sh_meta[1];
            int n_gt = 0;
            for (int iter = 0; iter < 8 && hi > lo; ++iter) {
                const uint32_t step = ((hi - lo) >> 4u) + 1u;
                uint8_t my_b[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    my_b[j] = (iv[j] < nb && kv[j] >= lo && kv[j] <= hi)
                        ? static_cast<uint8_t>((hi - kv[j]) / step) : 255u;
                }
                uint32_t b_cnt[16];
#pragma unroll
                for (int b = 0; b < 16; ++b) {
                    b_cnt[b] = __popc(__ballot(my_b[0] == b)) + __popc(__ballot(my_b[1] == b)) +
                               __popc(__ballot(my_b[2] == b)) + __popc(__ballot(my_b[3] == b));
                }
                if (lane < 16) sm_cnt[wave][lane] = static_cast<uint16_t>(b_cnt[lane]);
                lds_barrier();
                if (wave == 0) {
                    int tot = 0;
                    if (lane < 16) {
#pragma unroll
                        for (int w = 0; w < 16; ++w) tot += sm_cnt[w][lane];
                    }
                    int inc = tot;
#pragma unroll
                    for (int o = 1; o < 16; o <<= 1) {
                        const int p = __shfl_up(inc, o, 32);
                        if (lane >= o) inc += p;
                    }
                    const int exc = inc - tot;
                    const unsigned int ge = static_cast<unsigned int>(__ballot(lane < 16 && inc >= (hot - n_gt)));
                    const int cut_b = ge ? (__ffs(ge) - 1) : 15;
                    if (lane == cut_b) {
                        sh_meta[2] = static_cast<uint32_t>(cut_b);
                        sh_meta[3] = static_cast<uint32_t>(n_gt + exc);
                        sh_meta[4] = static_cast<uint32_t>(n_gt + inc);
                    }
                }
                lds_barrier();
                const uint32_t cut_b = sh_meta[2];
                const uint32_t new_hi = hi - cut_b * step;
                const uint32_t new_lo = new_hi >= step ? new_hi - step + 1u : 0u;
                const uint32_t clamped_lo = (new_lo > lo) ? new_lo : lo;
                if (static_cast<int>(sh_meta[4]) <= 128) { lo = clamped_lo; break; }
                n_gt = static_cast<int>(sh_meta[3]);
                hi = new_hi;
                lo = clamped_lo;
            }

            const uint32_t cut_k = lo;
            const uint32_t lmask = (1u << lane) - 1u;
            uint32_t gt_mask[4], eq_mask[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gt_mask[j] = static_cast<uint32_t>(__ballot(iv[j] < nb && kv[j] > cut_k));
                eq_mask[j] = static_cast<uint32_t>(__ballot(iv[j] < nb && kv[j] == cut_k));
            }
            if (lane == 0) {
                sm_hi[wave] = static_cast<uint32_t>(
                    __popc(gt_mask[0]) + __popc(gt_mask[1]) + __popc(gt_mask[2]) + __popc(gt_mask[3]));
            }
            lds_barrier();
            if (wave == 0) {
                const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
                int inc = c;
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const int p = __shfl_up(inc, o, 32);
                    if (lane >= o) inc += p;
                }
                if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
                if (lane == 15) sh_meta[5] = static_cast<uint32_t>(inc);
            }
            lds_barrier();
            const int total_gt = static_cast<int>(sh_meta[5]);
            {
                int base = static_cast<int>(sm_lo[wave]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (iv[j] < nb && kv[j] > cut_k) {
                        const int pos = base + __popc(gt_mask[j] & lmask);
                        cand_k[pos] = kv[j];
                        cand_i[pos] = iv[j];
                    }
                    base += __popc(gt_mask[j]);
                }
            }
            if (lane == 0) {
                sm_hi[wave] = static_cast<uint32_t>(
                    __popc(eq_mask[0]) + __popc(eq_mask[1]) + __popc(eq_mask[2]) + __popc(eq_mask[3]));
            }
            lds_barrier();
            if (wave == 0) {
                const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
                int inc = c;
#pragma unroll
                for (int o = 1; o < 16; o <<= 1) {
                    const int p = __shfl_up(inc, o, 32);
                    if (lane >= o) inc += p;
                }
                if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
                if (lane == 15) sh_meta[6] = static_cast<uint32_t>(inc);
            }
            lds_barrier();
            const int total = total_gt + static_cast<int>(sh_meta[6]);
            int n_cand = total;
            if (total <= 128) {
                int base = total_gt + static_cast<int>(sm_lo[wave]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    if (iv[j] < nb && kv[j] == cut_k) {
                        const int pos = base + __popc(eq_mask[j] & lmask);
                        cand_k[pos] = kv[j];
                        cand_i[pos] = iv[j];
                    }
                    base += __popc(eq_mask[j]);
                }
            } else {
                n_cand = hot;
                const int need_eq = hot - total_gt;
                int written = 0;
                for (int j = 0; j < 4 && written < need_eq; ++j) {
                    if (lane == 0) sm_hi[wave] = static_cast<uint32_t>(__popc(eq_mask[j]));
                    lds_barrier();
                    if (wave == 0) {
                        const int c = (lane < 16) ? static_cast<int>(sm_hi[lane]) : 0;
                        int inc = c;
#pragma unroll
                        for (int o = 1; o < 16; o <<= 1) {
                            const int p = __shfl_up(inc, o, 32);
                            if (lane >= o) inc += p;
                        }
                        if (lane < 16) sm_lo[lane] = static_cast<uint32_t>(inc - c);
                        if (lane == 15) sh_meta[7] = static_cast<uint32_t>(inc);
                    }
                    lds_barrier();
                    if (iv[j] < nb && kv[j] == cut_k) {
                        const int pos = written + static_cast<int>(sm_lo[wave]) + __popc(eq_mask[j] & lmask);
                        if (pos < need_eq) { cand_k[total_gt + pos] = cut_k; cand_i[total_gt + pos] = iv[j]; }
                    }
                    written += static_cast<int>(sh_meta[7]);
                    lds_barrier();
                }
            }
            lds_barrier();

            auto emit = [&](int pos, int idx) {
                if (single_row) { unique_blocks[pos] = idx; row_masks[pos] = 1ull; }
                else { list[row * hot + pos] = idx; }
            };
            if (wave == 0) {
                if (n_cand <= 32 && hot <= 32) {
                    uint32_t k = (lane < n_cand) ? cand_k[lane] : 0u;
                    int idx = (lane < n_cand) ? cand_i[lane] : 0x7fffffff;
                    bm_sort32(k, idx, true);
                    if (lane < hot) emit(lane, idx);
                } else if (n_cand <= 64) {
                    uint32_t k0 = (lane < n_cand) ? cand_k[lane] : 0u;
                    int i0 = (lane < n_cand) ? cand_i[lane] : 0x7fffffff;
                    uint32_t k1 = (lane + 32 < n_cand) ? cand_k[lane + 32] : 0u;
                    int i1 = (lane + 32 < n_cand) ? cand_i[lane + 32] : 0x7fffffff;
                    bm_sort64(k0, i0, k1, i1, true);
                    if (lane < hot) emit(lane, i0);
                    if (lane + 32 < hot) emit(lane + 32, i1);
                } else {
                    uint32_t k[4];
                    int idx[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int p = lane + j * 32;
                        k[j] = (p < n_cand) ? cand_k[p] : 0u;
                        idx[j] = (p < n_cand) ? cand_i[p] : 0x7fffffff;
                    }
                    bm_sort128(k, idx);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int pos = lane + j * 32;
                        if (pos < hot) emit(pos, idx[j]);
                    }
                }
                if (single_row && lane == 0) *unique_count = static_cast<uint32_t>(hot);
            }
        }
    }
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_batch_hs_dedup(const mcu::McuBatchMtpHeadArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    const uint32_t layout_rows = a->layout_rows != 0u ? a->layout_rows : a->rows;
    if (layout_rows > 1u) {
        __shared__ uint32_t seen_lo[kHeadScreenMaxBlocks];
        __shared__ uint32_t seen_hi[kHeadScreenMaxBlocks];
        __shared__ uint32_t wave_totals[8];
        __shared__ uint32_t wave_bases[8];
        const BmHsOffsets off = bm_hs_offsets(layout_rows, a->vocab, a->hidden_size, a->hot);
        auto* sb = static_cast<uint8_t*>(a->scratch);
        const int32_t* list = reinterpret_cast<const int32_t*>(sb + off.list);
        int32_t* unique_blocks = reinterpret_cast<int32_t*>(sb + off.unique_blocks);
        uint64_t* row_masks = reinterpret_cast<uint64_t*>(sb + off.row_masks);
        uint32_t* unique_count = reinterpret_cast<uint32_t*>(sb + off.unique_count);
        const uint32_t nb = a->vocab >> 7u;
        const uint32_t hot = a->hot;
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5u;

        for (uint32_t i = tid; i < nb; i += 256u) { seen_lo[i] = 0u; seen_hi[i] = 0u; }
        lds_barrier();

        const uint32_t total_picks = a->rows * hot;
        for (uint32_t i = tid; i < total_picks; i += 256u) {
            const int32_t blk = list[i];
            if (blk >= 0 && static_cast<uint32_t>(blk) < nb) {
                const uint32_t r = i / hot;
                if (r < 32u) atomicOr(&seen_lo[blk], 1u << r);
                else atomicOr(&seen_hi[blk], 1u << (r - 32u));
            }
        }
        lds_barrier();

        uint32_t my_cnt = 0u;
        const uint32_t base_blk = tid * 8u;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = base_blk + k;
            if (b < nb && (seen_lo[b] != 0u || seen_hi[b] != 0u)) ++my_cnt;
        }
        uint32_t inc = my_cnt;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t p = __shfl_up(inc, o, 32);
            if (lane >= static_cast<uint32_t>(o)) inc += p;
        }
        const uint32_t lane_exc = inc - my_cnt;
        if (lane == 31u) wave_totals[wave] = inc;
        lds_barrier();
        if (wave == 0u) {
            const uint32_t wt = lane < 8u ? wave_totals[lane] : 0u;
            uint32_t winc = wt;
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) {
                const uint32_t p = __shfl_up(winc, o, 32);
                if (lane >= static_cast<uint32_t>(o)) winc += p;
            }
            if (lane < 8u) wave_bases[lane] = winc - wt;
            if (lane == 7u) *unique_count = winc;
        }
        lds_barrier();
        uint32_t out_pos = wave_bases[wave] + lane_exc;
#pragma unroll
        for (uint32_t k = 0u; k < 8u; ++k) {
            const uint32_t b = base_blk + k;
            if (b < nb) {
                const uint64_t mask = static_cast<uint64_t>(seen_lo[b]) |
                                      (static_cast<uint64_t>(seen_hi[b]) << 32u);
                if (mask != 0ull) {
                    unique_blocks[out_pos] = static_cast<int32_t>(b);
                    row_masks[out_pos] = mask;
                    ++out_pos;
                }
            }
        }
    }
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_batch_hs_refine_argmax(const mcu::McuBatchMtpHeadArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    const uint32_t rows = a->rows;
    const uint32_t layout_rows = a->layout_rows != 0u ? a->layout_rows : rows;
    const uint32_t max_unique = a->max_unique;
    const bool write_full = (a->full_logits != nullptr);
    const bool full_vocab = write_full && (a->full_vocab != 0u);
    const uint32_t nb = a->vocab >> 7u;
    const BmHsOffsets off = bm_hs_offsets(layout_rows, a->vocab, a->hidden_size, a->hot);
    auto* sb = static_cast<uint8_t*>(a->scratch);
    const int32_t* unique_blocks = reinterpret_cast<const int32_t*>(sb + off.unique_blocks);
    const uint64_t* row_masks = reinterpret_cast<const uint64_t*>(sb + off.row_masks);
    const uint32_t* unique_count = reinterpret_cast<const uint32_t*>(sb + off.unique_count);
    const uint32_t tid = threadIdx.x;

    if (!write_full && tid < rows && blockIdx.x < max_unique) {
        a->refine_max_val[static_cast<size_t>(tid) * max_unique + blockIdx.x] = -INFINITY;
        a->refine_max_id[static_cast<size_t>(tid) * max_unique + blockIdx.x] = INT32_MAX;
    }
    const uint32_t block_limit = full_vocab ? nb : *unique_count;
    if (blockIdx.x < block_limit) {
        const uint64_t rmask = full_vocab ? ~0ull : row_masks[blockIdx.x];
        if (full_vocab || rmask != 0ull) {
            const uint32_t blk = full_vocab
                ? blockIdx.x
                : static_cast<uint32_t>(unique_blocks[blockIdx.x]);
            const uint32_t lane = tid & 31u;
            const uint32_t wave = tid >> 5u;
            const uint32_t nt = blk * 8u + wave;
            const uint32_t col = lane & 15u;
            const uint32_t half = lane >> 4u;
            const uint32_t groups = a->hidden_size >> 7u;

            __shared__ __align__(16) float epi[16u * 128u];
            __shared__ uint8_t active_rows[kHeadScreenMaxRows];
            __shared__ uint32_t sh_n_active;

            if (full_vocab) {
                if (tid < rows && tid < kHeadScreenMaxRows) {
                    active_rows[tid] = static_cast<uint8_t>(tid);
                }
                if (tid == 0u) sh_n_active = rows < kHeadScreenMaxRows ? rows : kHeadScreenMaxRows;
            } else if (tid < 32u) {
                const uint32_t lo_mask = static_cast<uint32_t>(rmask);
                const uint32_t hi_mask = static_cast<uint32_t>(rmask >> 32u);
                const uint32_t lo_cnt = __popc(lo_mask);
                const uint32_t lmask = (1u << tid) - 1u;
                if (((lo_mask >> tid) & 1u) != 0u) active_rows[__popc(lo_mask & lmask)] = static_cast<uint8_t>(tid);
                if (((hi_mask >> tid) & 1u) != 0u) active_rows[lo_cnt + __popc(hi_mask & lmask)] = static_cast<uint8_t>(tid + 32u);
                if (tid == 0u) sh_n_active = lo_cnt + __popc(hi_mask);
            }
            lds_barrier();
            const uint32_t n_active = sh_n_active;
            const uint32_t* tile_base =
                reinterpret_cast<const uint32_t*>(a->trellis) + static_cast<size_t>(nt) * (a->hidden_size >> 4u) * 48u;

            for (uint32_t base = 0u; base < n_active; base += 16u) {
                const uint32_t tile_rows = (n_active - base) < 16u ? (n_active - base) : 16u;
                const bool arow_ok = col < tile_rows;
                const uint32_t arow_idx = arow_ok ? static_cast<uint32_t>(active_rows[base + col]) : 0u;
                const int8_t* arow = a->x_codes + static_cast<size_t>(arow_idx) * a->code_stride + half * 8u;

                float accf[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint32_t* wp_fast = tile_base + lane;
                uint32_t cur[12], nxt[12];
#pragma unroll
                for (uint32_t w_i = 0u; w_i < 12u; ++w_i) cur[w_i] = wp_fast[w_i * 32u];

                for (uint32_t g = 0u; g < groups; ++g) {
                    if (g + 1u < groups) {
#pragma unroll
                        for (uint32_t w_i = 0u; w_i < 12u; ++w_i) nxt[w_i] = wp_fast[384u + w_i * 32u];
                    }
                    int32x2_t afrag[8];
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 8u; ++s_i) {
                        afrag[s_i] = int32x2_t{};
                        if (arow_ok) __builtin_memcpy(&afrag[s_i], arow + g * 128u + s_i * 16u, sizeof(afrag[s_i]));
                    }
                    int32x8_t acc{};
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[0], true, fast_decode_tile_rate12<false, true>(cur[0], cur[1], lane), acc, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[1], true, fast_decode_tile_rate12<true, true>(cur[1], cur[2], lane), acc, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[2], true, fast_decode_tile_rate12<false, true>(cur[3], cur[4], lane), acc, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[3], true, fast_decode_tile_rate12<true, true>(cur[4], cur[5], lane), acc, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[4], true, fast_decode_tile_rate12<false, true>(cur[6], cur[7], lane), acc, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[5], true, fast_decode_tile_rate12<true, true>(cur[7], cur[8], lane), acc, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[6], true, fast_decode_tile_rate12<false, true>(cur[9], cur[10], lane), acc, false);
                    acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, afrag[7], true, fast_decode_tile_rate12<true, true>(cur[10], cur[11], lane), acc, false);
                    if (g + 1u < groups) {
#pragma unroll
                        for (uint32_t w_i = 0u; w_i < 12u; ++w_i) cur[w_i] = nxt[w_i];
                    }
                    wp_fast += 384u;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const uint32_t lm = half * 8u + static_cast<uint32_t>(i);
                        if (lm < tile_rows) {
                            const uint32_t r = static_cast<uint32_t>(active_rows[base + lm]);
                            const float sa = r < rows ? a->x_scales[static_cast<size_t>(r) * a->scale_stride + g] : 0.0f;
                            accf[i] += static_cast<float>(acc[i]) * sa;
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const uint32_t lm = half * 8u + static_cast<uint32_t>(i);
                    if (lm < tile_rows) {
                        epi[lm * 128u + wave * 16u + col] =
                            accf[i] * ::shelf::quantization::exl3::kExl3Int8GridStep;
                    }
                }
                lds_barrier();
                for (uint32_t lm = wave; lm < tile_rows; lm += 8u) {
                    const uint32_t r = static_cast<uint32_t>(active_rows[base + lm]);
                    const uint32_t local_col = lane * 4u;
                    const uint32_t out_col = blk * 128u + local_col;
                    const float4 v = *reinterpret_cast<const float4*>(epi + lm * 128u + local_col);
                    float v0 = v.x, v1 = v.y, v2 = v.z, v3 = v.w;
                    exl3_detail::fwht128(v0, v1, v2, v3, lane);
                    v0 = (v0 * kInvSqrt128) * f16_bits_to_f32(a->svh[out_col + 0u]);
                    v1 = (v1 * kInvSqrt128) * f16_bits_to_f32(a->svh[out_col + 1u]);
                    v2 = (v2 * kInvSqrt128) * f16_bits_to_f32(a->svh[out_col + 2u]);
                    v3 = (v3 * kInvSqrt128) * f16_bits_to_f32(a->svh[out_col + 3u]);
                    if (write_full) {
                        if (r < rows) {
                            float* dst = a->full_logits + static_cast<size_t>(r) * a->vocab + out_col;
                            if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
                                *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
                            } else {
                                dst[0] = v0;
                                dst[1] = v1;
                                dst[2] = v2;
                                dst[3] = v3;
                            }
                        }
                    } else {
                        float bv = v0;
                        int32_t bi = static_cast<int32_t>(out_col + 0u);
                        if (v1 > bv) { bv = v1; bi = static_cast<int32_t>(out_col + 1u); }
                        if (v2 > bv) { bv = v2; bi = static_cast<int32_t>(out_col + 2u); }
                        if (v3 > bv) { bv = v3; bi = static_cast<int32_t>(out_col + 3u); }
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            const float ov = __shfl_xor(bv, o, 32);
                            const int32_t oi = __shfl_xor(bi, o, 32);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u && r < rows) {
                            a->refine_max_val[static_cast<size_t>(r) * max_unique + blockIdx.x] = bv;
                            a->refine_max_id[static_cast<size_t>(r) * max_unique + blockIdx.x] = bi;
                        }
                    }
                }
                lds_barrier();
            }
        }
    }
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_step(const mcu::McuBatchMtpDraftStepArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    __shared__ uint32_t sh_slot_flag[mcu::kBatchMtpMaxSlots];
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (tid < mcu::kBatchMtpMaxSlots) sh_slot_flag[tid] = 0u;
    lds_barrier();

    if (a->step_idx == mcu::kBatchMtpDraftStepPrepIdx) {
        if (a->shadow_ngram != nullptr && a->verify_tokens != nullptr && a->drafts > 0u) {
            for (uint32_t s = warp; s < a->active_slots; s += 8u) {
                if (lane == 0u) {
                    mcu::McuShadowNgramState* ng = &a->shadow_ngram[s];
                    mcu::shadow_ngram_ingest_pending(ng);
                    ng->last_used_ngram = 0u;
                    ng->bg_cand_valid = 0u;
                    ng->bg_cand_mlen = 0u;
                    ng->bg_pred_len = 0u;
                    if (ng->enabled != 0u) {
                        uint32_t cand_pos = 0u;
                        uint32_t avail_fwd = 0u;
                        const uint32_t mlen = mcu::shadow_ngram_match(
                            ng, a->verify_tokens + s * a->verify_stride, 1u, cand_pos, avail_fwd);
                        if (mlen >= 3u && avail_fwd >= 1u) {
                            const uint32_t cap = a->drafts < 4u ? a->drafts : 4u;
                            const uint32_t plen = avail_fwd < cap ? avail_fwd : cap;
                            for (uint32_t u = 0u; u < plen; ++u) {
                                ng->bg_pred[u] =
                                    ng->ring[(cand_pos + 1u + u) & mcu::kMcuShadowNgramRingMask];
                            }
                            ng->bg_cand_valid = 1u;
                            ng->bg_cand_mlen = mlen;
                            ng->bg_pred_len = plen;
                        } else {
                            ng->copy_mode = 0u;
                            ng->copy_streak = 0u;
                        }
                        if (ng->copy_mode != 0u && ng->bg_cand_valid != 0u &&
                            mlen >= ng->min_match_full_skip && ng->bg_pred_len >= a->drafts) {
                            sh_slot_flag[s] = 1u;
                        }
                    }
                }
            }
        }
        lds_barrier();
        if (tid == 0u) {
            uint32_t all_skip =
                (a->shadow_ngram != nullptr && a->active_slots > 0u && a->drafts > 0u) ? 1u : 0u;
            for (uint32_t s = 0u; s < a->active_slots; ++s) {
                if (sh_slot_flag[s] == 0u) all_skip = 0u;
            }
            if (all_skip != 0u) {
                for (uint32_t s = 0u; s < a->active_slots; ++s) {
                    mcu::McuShadowNgramState* ng = &a->shadow_ngram[s];
                    for (uint32_t u = 0u; u < a->drafts; ++u) {
                        a->verify_tokens[s * a->verify_stride + 1u + u] = ng->bg_pred[u];
                    }
                    ng->last_used_ngram = 2u;
                    ng->hits_full_skip += 1u;
                }
            }
            if (a->branch_skip_flag != nullptr) {
                __scoped_atomic_store_n(a->branch_skip_flag, all_skip,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        mcu::mcu_chain_done_1d();
        return;
    }

    const uint32_t uc_raw = (a->unique_count != nullptr) ? *a->unique_count : a->max_unique;
    const uint32_t uc = uc_raw < a->max_unique ? uc_raw : a->max_unique;
    __shared__ float sh_vals[mcu::kBatchMtpMaxSlots];
    __shared__ int32_t sh_ids[mcu::kBatchMtpMaxSlots];
    for (uint32_t s = warp; s < a->active_slots; s += 8u) {
        float bv = -INFINITY;
        int32_t bi = -1;
        if (a->sampled_tokens != nullptr) {
            bi = a->sampled_tokens[s];
            bv = 0.0f;
        } else {
            bm_reduce_row_argmax_val(
                a->refine_max_val + static_cast<size_t>(s) * a->max_unique,
                a->refine_max_id + static_cast<size_t>(s) * a->max_unique,
                uc, lane, bv, bi);
            if (bi >= 0) bi += static_cast<int32_t>(a->vocab_col_offset);
        }
        if (lane == 0u) {
            sh_vals[s] = bv;
            sh_ids[s] = bi;
        }
    }
    lds_barrier();
    if (a->tp_size == 2u && a->sampled_tokens == nullptr) {
        if (!tp_mcu_aux_exchange_argmax(
                a->active_slots, sh_vals, sh_ids,
                a->tp_my_aux, a->tp_peer_aux, a->tp_my_flags, a->tp_aborted, a->error_word, tid)) {
            if (tid < a->active_slots) sh_ids[tid] = -1;
            lds_barrier();
        }
    }
    for (uint32_t s = warp; s < a->active_slots; s += 8u) {
        const int32_t tok_raw = sh_ids[s];
        if (lane == 0u) {
            if (tok_raw < 0 && a->error_word) {
                __scoped_atomic_store_n(as_global(a->error_word),
                    static_cast<uint32_t>(runtime::ProgramStatus::NUMERIC_ERROR),
                    __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            }
            const int32_t tok = tok_raw < 0 ? 0 : tok_raw;
            mcu::McuShadowNgramState* ng =
                (a->shadow_ngram != nullptr && a->shadow_ngram[s].enabled != 0u)
                    ? &a->shadow_ngram[s]
                    : nullptr;
            const uint32_t rb = s * a->verify_stride;
            if (a->step_idx == 0u) {
                bool filled_all = false;
                if (ng != nullptr && ng->bg_cand_valid != 0u) {
                    const bool neural_agree =
                        (ng->bg_pred_len >= a->drafts && tok == ng->bg_pred[0] &&
                         ng->fail_streak == 0u &&
                         (ng->bg_cand_mlen + 1u) >= ng->min_match_replace);
                    const bool strong_override =
                        (ng->bg_pred_len >= a->drafts && ng->fail_streak == 0u &&
                         ng->bg_cand_mlen >= ng->min_match_full_skip);
                    if ((a->drafts >= 2u && (neural_agree || strong_override)) ||
                        (a->drafts == 1u && strong_override)) {
                        for (uint32_t u = 0u; u < a->drafts; ++u) {
                            a->verify_tokens[rb + 1u + u] = ng->bg_pred[u];
                        }
                        ng->last_used_ngram = neural_agree ? 1u : 2u;
                        ng->hits_replace += 1u;
                        filled_all = true;
                        sh_slot_flag[s] = 1u;
                    } else if (tok != ng->bg_pred[0]) {
                        ng->bg_cand_valid = 0u;
                    }
                }
                if (!filled_all) {
                    a->verify_tokens[rb + 1u] = tok;
                }
                if (a->step_idx + 1u < a->drafts && a->next_draft_tokens != nullptr) {
                    a->next_draft_tokens[s] = a->verify_tokens[rb + 1u];
                    a->next_draft_positions[s] = a->cur_target_pos[s];
                }
            } else {
                if (ng != nullptr && ng->last_used_ngram != 0u) {
                    if (a->step_idx + 1u < a->drafts && a->next_draft_tokens != nullptr) {
                        a->next_draft_tokens[s] = a->verify_tokens[rb + 1u + a->step_idx];
                        a->next_draft_positions[s] = a->cur_target_pos[s] + a->step_idx;
                    }
                } else {
                    a->verify_tokens[rb + 1u + a->step_idx] = tok;
                    if (a->step_idx == 1u && a->drafts >= 3u && ng != nullptr &&
                        ng->bg_cand_valid != 0u && ng->bg_pred_len >= 3u &&
                        tok == ng->bg_pred[1] &&
                        (ng->bg_cand_mlen + 2u) >= ng->min_match_replace) {
                        a->verify_tokens[rb + 3u] = ng->bg_pred[2];
                        ng->last_used_ngram = 1u;
                        ng->hits_replace += 1u;
                    }
                    if (a->step_idx + 1u < a->drafts && a->next_draft_tokens != nullptr) {
                        a->next_draft_tokens[s] = tok;
                        a->next_draft_positions[s] = a->cur_target_pos[s] + a->step_idx;
                    }
                }
            }
        }
    }
    lds_barrier();
    if (tid == 0u && a->branch_skip_flag != nullptr) {
        uint32_t all_done =
            (a->step_idx + 1u < a->drafts && a->shadow_ngram != nullptr && a->active_slots > 0u)
                ? 1u
                : 0u;
        for (uint32_t s = 0u; s < a->active_slots; ++s) {
            if (sh_slot_flag[s] == 0u) all_done = 0u;
        }
        __scoped_atomic_store_n(a->branch_skip_flag, all_done,
                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_ple_gather(const mcu::McuBatchMtpPleGatherArgs* a) {
    mcu::mcu_chain_wait<true>();
    const uint32_t total_rows = a->active_slots * a->verify_stride;
    const uint32_t total_pairs = total_rows * a->head_count;
    const uint32_t pair_idx = blockIdx.x * 64u + (threadIdx.x >> 2u);
    const uint32_t sub = threadIdx.x & 3u;
    if (pair_idx < total_pairs && a->ngram_heads != nullptr && a->verify_tokens != nullptr &&
        a->output != nullptr && a->heads_per_ngram > 0u) {
        const uint32_t row = pair_idx / a->head_count;
        const uint32_t h = pair_idx - row * a->head_count;
        const uint32_t sl = row / a->verify_stride;
        const uint32_t tok = row - sl * a->verify_stride;
        const uint32_t ngram = 2u + h / a->heads_per_ngram;
        const uint32_t plen = a->slot_prefix_tail_len[sl];
        const uint32_t tail = plen < (a->ngram_size - 1u) ? plen : (a->ngram_size - 1u);
        const uint32_t pos = tail + tok;
        const int32_t* slot_vtok = a->verify_tokens + sl * a->verify_stride;
        auto hist_at = [&](uint32_t idx) -> int32_t {
            return idx < tail ? a->slot_prefix_tail[sl][plen - tail + idx]
                              : slot_vtok[idx - tail];
        };
        uint64_t mixed = 0u;
        for (uint32_t shift = 0u; shift < ngram; ++shift) {
            int32_t tval = a->eos_token_id;
            if (pos >= shift) {
                bool in_seg = true;
                for (uint32_t i = pos - shift; i < pos; ++i) {
                    if (hist_at(i) == a->eos_token_id) { in_seg = false; break; }
                }
                if (in_seg) tval = hist_at(pos - shift);
            }
            const uint64_t weighted =
                static_cast<uint64_t>(static_cast<int64_t>(tval)) *
                static_cast<uint64_t>(a->layer_multipliers[shift]);
            if (shift == 0u) mixed = weighted;
            else mixed ^= weighted;
        }
        const int64_t sz = a->head_vocab_sizes[h];
        int64_t rem = sz > 0 ? (static_cast<int64_t>(mixed) % sz) : 0;
        if (rem < 0) rem += sz;
        const uint64_t r = static_cast<uint64_t>(rem);
        const PleGatherNgramHead& hd = a->ngram_heads[h];
        const uint32_t chunks16 = a->row_width >> 5u;
        uint16_t* dst_base = reinterpret_cast<uint16_t*>(
            a->output + static_cast<uint64_t>(row) * a->output_row_stride +
            static_cast<uint64_t>(h) * a->row_width);
        const bool has_interleaved = hd.interleaved_stride != 0u;
        if (r >= hd.rows || hd.codes == nullptr || (!has_interleaved && hd.scales == nullptr)) {
            const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
            for (uint32_t c = sub; c < chunks16; c += 4u) {
                uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                d4[0] = zero; d4[1] = zero; d4[2] = zero; d4[3] = zero;
            }
        } else {
            const uint8_t* row_codes =
                hd.codes + r * (has_interleaved ? hd.interleaved_stride : hd.row_bytes);
            const uint8_t* row_scale =
                has_interleaved ? (row_codes + hd.row_bytes) : (hd.scales + r * 2u);
            uint16_t scale_bits = 0u;
            if (sub == 0u) scale_bits = bm_load_u16_unaligned(row_scale);
            uint4 chunk0 = make_uint4(0u, 0u, 0u, 0u);
            if (sub < chunks16) chunk0 = bm_load_u32x4_unaligned(row_codes + sub * 16u);
            const int base_lane = static_cast<int>(threadIdx.x & 28u);
            scale_bits = static_cast<uint16_t>(__shfl(static_cast<int>(scale_bits), base_lane, 32));
            const float s = f16_bits_to_f32(scale_bits);
            if (s == 0.0f) {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t c = sub; c < chunks16; c += 4u) {
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                    d4[0] = zero; d4[1] = zero; d4[2] = zero; d4[3] = zero;
                }
            } else {
                if (sub < chunks16) {
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + sub * 32u);
                    d4[0] = bm_unpack_8_nibbles_bf16(chunk0.x, s, hd.codebook);
                    d4[1] = bm_unpack_8_nibbles_bf16(chunk0.y, s, hd.codebook);
                    d4[2] = bm_unpack_8_nibbles_bf16(chunk0.z, s, hd.codebook);
                    d4[3] = bm_unpack_8_nibbles_bf16(chunk0.w, s, hd.codebook);
                }
                for (uint32_t c = sub + 4u; c < chunks16; c += 4u) {
                    const uint4 chunk = bm_load_u32x4_unaligned(row_codes + c * 16u);
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                    d4[0] = bm_unpack_8_nibbles_bf16(chunk.x, s, hd.codebook);
                    d4[1] = bm_unpack_8_nibbles_bf16(chunk.y, s, hd.codebook);
                    d4[2] = bm_unpack_8_nibbles_bf16(chunk.z, s, hd.codebook);
                    d4[3] = bm_unpack_8_nibbles_bf16(chunk.w, s, hd.codebook);
                }
            }
        }
    }
    mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_accept_step(mcu::McuBatchMtpAcceptArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    __shared__ int32_t sh_sampled[mcu::kBatchMtpMaxVerifyRows];
    __shared__ uint32_t committed_arr[mcu::kBatchMtpMaxSlots];
    __shared__ uint32_t accepted_arr[mcu::kBatchMtpMaxSlots];
    __shared__ int32_t pending_arr[mcu::kBatchMtpMaxSlots];
    __shared__ uint32_t last_pos_arr[mcu::kBatchMtpMaxSlots];
    __shared__ int32_t sh_comm_toks[mcu::kBatchMtpMaxSlots][mcu::kBatchMtpMaxDrafts + 1u];
    __shared__ uint32_t sh_orig_slot[mcu::kBatchMtpMaxSlots];
    __shared__ uint32_t sh_compacted_from[mcu::kBatchMtpMaxSlots];
    __shared__ uint32_t sh_err;
    __shared__ uint32_t sh_can_continue;
    __shared__ uint32_t sh_old_active;
    __shared__ uint32_t sh_new_active;
    __shared__ uint32_t sh_alive_mask;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_rows = a->active_slots * a->verify_stride;
    const uint32_t uc_raw = (a->unique_count != nullptr) ? *a->unique_count : a->max_unique;
    const uint32_t uc = uc_raw < a->max_unique ? uc_raw : a->max_unique;

    __shared__ float sh_vals[mcu::kBatchMtpMaxVerifyRows];
    if (a->sampled_tokens != nullptr) {
        for (uint32_t row = tid; row < total_rows; row += 256u) {
            sh_sampled[row] = a->sampled_tokens[row];
            sh_vals[row] = 0.0f;
        }
    } else {
        for (uint32_t row = warp; row < total_rows; row += 8u) {
            float bv = -INFINITY;
            int32_t tok = -1;
            bm_reduce_row_argmax_val(
                a->refine_max_val + static_cast<size_t>(row) * a->max_unique,
                a->refine_max_id + static_cast<size_t>(row) * a->max_unique,
                uc, lane, bv, tok);
            if (tok >= 0) tok += static_cast<int32_t>(a->vocab_col_offset);
            if (lane == 0u) {
                sh_vals[row] = bv;
                sh_sampled[row] = tok;
            }
        }
    }
    lds_barrier();
    if (a->tp_size == 2u && a->sampled_tokens == nullptr) {
        if (!tp_mcu_aux_exchange_argmax(
                total_rows, sh_vals, sh_sampled,
                a->tp_my_aux, a->tp_peer_aux, a->tp_my_flags, a->tp_aborted, nullptr, tid)) {
            if (tid == 0u && total_rows > 0u) sh_sampled[0] = -1;
            lds_barrier();
        }
    }

    if (tid == 0u) {
        auto is_stop = [&](int32_t tok) -> bool {
            for (uint32_t k = 0u; k < a->stop_token_count; ++k) {
                if (a->stop_tokens[k] == tok) return true;
            }
            return false;
        };

        const uint32_t drafts = a->drafts;
        const uint32_t vstride = a->verify_stride;
        const uint32_t active = a->active_slots;
        const uint32_t round_idx = a->cur_round;
        a->cur_round = round_idx + 1u;

        mcu::McuBatchMtpAcceptOutput* out = a->output;
        out->rounds_executed = round_idx + 1u;
        out->total_verify_rows += total_rows;
        uint32_t err = (a->error_word != nullptr) ? *a->error_word : 0u;
        for (uint32_t r = 0u; r < total_rows; ++r) {
            if (sh_sampled[r] < 0) err = static_cast<uint32_t>(runtime::ProgramStatus::NUMERIC_ERROR);
        }
        sh_err = err;
        sh_can_continue = 0u;
        sh_old_active = active;
        sh_new_active = 0u;
        sh_alive_mask = 0u;
        mcu::McuActiveSlotTable<mcu::kBatchMtpMaxSlots>* st_tbl = a->slot_table;
        for (uint32_t s = 0u; s < active; ++s) {
            sh_orig_slot[s] = (st_tbl != nullptr) ? st_tbl->orig_slot[s] : s;
            sh_compacted_from[s] = s;
        }
        if (err != 0u) {
            out->error_code = err;
            if (a->rollback_args) a->rollback_args->count = 0u;
            if (a->gdn_flush_args) {
                a->gdn_flush_args->count = 0u;
                a->gdn_flush_args->clear_anchor = 1u;
            }
            if (a->copy_hidden_args) a->copy_hidden_args->count = 0u;
            if (a->skip_flush_and_continue_flag != nullptr) {
                __scoped_atomic_store_n(a->skip_flush_and_continue_flag, 0u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            __scoped_atomic_store_n(a->loop_continue_flag, 0u,
                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            uint32_t rb_cnt = 0u;
            const bool host_yield =
                (a->host_yield_requested != nullptr &&
                 __scoped_atomic_load_n(a->host_yield_requested, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) ||
                (st_tbl != nullptr &&
                 __scoped_atomic_load_n(&st_tbl->host_yield_requested, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u);
            const bool want_more_rounds = ((round_idx + 1u) < a->max_rounds) && !host_yield;
            const bool can_repack =
                (st_tbl != nullptr && a->skip_flush_and_continue_flag != nullptr &&
                 a->verify_slots != nullptr && a->verify_args != nullptr);
            uint32_t alive_mask = 0u;
            uint32_t alive_cnt = 0u;

            for (uint32_t s = 0u; s < active; ++s) {
                const uint32_t orig_s = sh_orig_slot[s];
                const uint32_t rb = s * vstride;
                const uint32_t old_pos = a->cur_target_pos[s];
                uint32_t emitted_tot = out->slot_emitted_count[orig_s];
                const uint32_t rem = a->slot_remaining_tokens[s];
                const bool ign_eos = (a->slot_ignore_eos[s] != 0u);

                uint32_t emitted_here = 0u;
                bool finished = false;
                int32_t last_tok = a->verify_tokens[rb];

                for (uint32_t i = 0u; i <= drafts; ++i) {
                    const int32_t st = sh_sampled[rb + i];
                    last_tok = st;
                    if (emitted_tot < mcu::kBatchMtpEmittedCap) {
                        out->slot_emitted[orig_s][emitted_tot] = st;
                    }
                    if (a->sampling != nullptr && a->sampling->any_presence_penalty != 0u &&
                        a->sampling->presence_bitsets != nullptr) {
                        const uint32_t bs_slot =
                            (a->sampling->has_orig_slot != 0u) ? a->sampling->orig_slot[s] : s;
                        mcu::sampling::presence_bitset_set(
                            a->sampling->presence_bitsets +
                                static_cast<size_t>(bs_slot) * a->sampling->presence_bitset_words,
                            a->sampling->presence_bitset_words,
                            a->sampling->vocab_size, st);
                    }
                    ++emitted_tot;
                    ++emitted_here;
                    const bool hit_stop = (!ign_eos) && is_stop(st);
                    const bool hit_rem = (emitted_tot >= rem);
                    if (hit_stop || hit_rem) {
                        finished = true;
                        break;
                    }
                    if (i < drafts && st != a->verify_tokens[rb + 1u + i]) {
                        break;
                    }
                }
                if (a->sampling != nullptr) {
                    a->sampling->sample_index[s] += static_cast<uint64_t>(vstride);
                }

                const uint32_t committed = emitted_here;
                const uint32_t accepted = committed - 1u;
                committed_arr[s] = committed;
                accepted_arr[s] = accepted;
                pending_arr[s] = last_tok;
                last_pos_arr[s] = old_pos;

                out->slot_emitted_count[orig_s] = emitted_tot;
                out->slot_proposed_drafts[orig_s] += drafts;
                out->slot_accepted_drafts[orig_s] += accepted;
                out->slot_verify_rows[orig_s] += vstride;
                if (accepted == drafts) out->slot_full_accepts[orig_s] += 1u;
                else out->slot_partial_accepts[orig_s] += 1u;
                out->slot_pending_token[orig_s] = last_tok;
                out->slot_finished[orig_s] = finished ? 1u : 0u;

                const uint32_t new_pos = old_pos + committed;
                a->cur_target_pos[s] = new_pos;
                out->slot_final_target_pos[orig_s] = new_pos;
                out->slot_final_last_pos[orig_s] = old_pos;
                out->slot_final_last_len[orig_s] = committed;
                for (uint32_t k = 0u; k < committed; ++k) {
                    const int32_t tv = a->verify_tokens[rb + k];
                    out->slot_final_last_tokens[orig_s][k] = tv;
                    sh_comm_toks[s][k] = tv;
                }

                if (a->ple_args != nullptr) {
                    uint32_t plen = a->ple_args->slot_prefix_tail_len[s];
                    for (uint32_t k = 0u; k < committed; ++k) {
                        const int32_t tv = a->verify_tokens[rb + k];
                        if (plen < 8u) {
                            a->ple_args->slot_prefix_tail[s][plen++] = tv;
                        } else {
                            for (uint32_t j = 0u; j < 7u; ++j) {
                                a->ple_args->slot_prefix_tail[s][j] = a->ple_args->slot_prefix_tail[s][j + 1u];
                            }
                            a->ple_args->slot_prefix_tail[s][7u] = tv;
                        }
                    }
                    a->ple_args->slot_prefix_tail_len[s] = plen;
                }

                if (accepted < drafts && a->rollback_args != nullptr) {
                    a->rollback_args->slots[rb_cnt] = a->slot_seq_id[s];
                    a->rollback_args->gdn_conv_rows[rb_cnt] = rb + accepted;
                    a->rollback_args->qsa_rows[rb_cnt] = rb + accepted + 1u;
                    ++rb_cnt;
                }

                const bool rem_allows_next = can_repack ? true : (emitted_tot + drafts < rem);
                const bool slot_can_continue =
                    !finished &&
                    rem_allows_next &&
                    (emitted_tot + vstride <= mcu::kBatchMtpEmittedCap) &&
                    (new_pos + vstride <= a->slot_max_target_pos[s]) &&
                    (new_pos + vstride <= a->slot_max_draft_pos[s]);
                if (slot_can_continue) {
                    alive_mask |= (1u << s);
                    ++alive_cnt;
                }
            }

            if (a->rollback_args != nullptr) a->rollback_args->count = rb_cnt;

            const bool do_continue = want_more_rounds &&
                (can_repack ? (alive_cnt > 0u) : (alive_cnt == active));
            const bool need_partial_flush = do_continue && (alive_cnt < active);

            sh_can_continue = do_continue ? 1u : 0u;
            sh_alive_mask = alive_mask;
            sh_new_active = do_continue ? alive_cnt : 0u;

            if (do_continue && !need_partial_flush) {
                if (a->anchor != nullptr) {
                    for (uint32_t s = 0u; s < active; ++s) {
                        a->anchor->prev_slot_id[s] = a->slot_seq_id[s];
                        a->anchor->prev_row_begin[s] = s * vstride;
                        a->anchor->prev_committed[s] = committed_arr[s];
                    }
                    a->anchor->prev_slot_count = active;
                    a->anchor->cur_bank ^= 1u;
                }
                if (a->gdn_flush_args != nullptr) {
                    a->gdn_flush_args->count = 0u;
                    a->gdn_flush_args->clear_anchor = 0u;
                }
                if (a->copy_hidden_args != nullptr) {
                    a->copy_hidden_args->count = 0u;
                }
                uint32_t d0_row = 0u;
                for (uint32_t s = 0u; s < active; ++s) {
                    const uint32_t rb = s * vstride;
                    const uint32_t comm = committed_arr[s];
                    a->draft0_args->slot_hidden_in_ptrs[s] =
                        a->verify_wide_hidden + static_cast<size_t>(rb) * kW;
                    for (uint32_t k = 0u; k < comm; ++k) {
                        a->draft0_tokens[d0_row] =
                            (k + 1u < comm) ? sh_comm_toks[s][k + 1u] : pending_arr[s];
                        a->draft0_positions[d0_row] = last_pos_arr[s] + k;
                        a->draft0_row_slot[d0_row] = static_cast<uint8_t>(s);
                        a->draft0_row_hidden_off[d0_row] = static_cast<uint8_t>(k);
                        ++d0_row;
                    }
                    a->draft0_args->slot_last_row[s] = d0_row - 1u;
                    a->verify_tokens[rb] = pending_arr[s];
                    const uint32_t np = a->cur_target_pos[s];
                    for (uint32_t k = 0u; k <= drafts; ++k) {
                        a->verify_positions[rb + k] = np + k;
                    }
                }
                a->draft0_args->total_rows = d0_row;
                if (a->skip_flush_and_continue_flag != nullptr) {
                    __scoped_atomic_store_n(a->skip_flush_and_continue_flag, 1u,
                                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                __scoped_atomic_store_n(a->loop_continue_flag, 1u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else if (do_continue && need_partial_flush) {
                const uint32_t pre_flip_bank = (a->anchor != nullptr) ? a->anchor->cur_bank : 0u;
                uint32_t flush_cnt = 0u;
                uint32_t anchor_cnt = 0u;
                for (uint32_t s = 0u; s < active; ++s) {
                    if ((alive_mask & (1u << s)) != 0u) {
                        if (a->anchor != nullptr) {
                            a->anchor->prev_slot_id[anchor_cnt] = a->slot_seq_id[s];
                            a->anchor->prev_row_begin[anchor_cnt] = s * vstride;
                            a->anchor->prev_committed[anchor_cnt] = committed_arr[s];
                            ++anchor_cnt;
                        }
                    } else {
                        if (a->gdn_flush_args != nullptr) {
                            a->gdn_flush_args->slots[flush_cnt] = a->slot_seq_id[s];
                            a->gdn_flush_args->row_begin[flush_cnt] = s * vstride;
                            a->gdn_flush_args->committed[flush_cnt] = committed_arr[s];
                        }
                        if (a->copy_hidden_args != nullptr) {
                            a->copy_hidden_args->dst_ptrs[flush_cnt] = a->slot_hidden_cache_dst[s];
                            a->copy_hidden_args->src_row_begin[flush_cnt] = s * vstride;
                            a->copy_hidden_args->row_counts[flush_cnt] = committed_arr[s];
                        }
                        ++flush_cnt;
                    }
                }
                if (a->gdn_flush_args != nullptr) {
                    a->gdn_flush_args->bank = pre_flip_bank;
                    a->gdn_flush_args->count = flush_cnt;
                    a->gdn_flush_args->clear_anchor = 0u;
                }
                if (a->copy_hidden_args != nullptr) {
                    a->copy_hidden_args->count = flush_cnt;
                }
                if (a->anchor != nullptr) {
                    a->anchor->prev_slot_count = anchor_cnt;
                    a->anchor->cur_bank ^= 1u;
                }

                uint32_t compacted_from[mcu::kBatchMtpMaxSlots]{};
                const uint32_t new_active = mcu::mcu_repack_active_slots(
                    *st_tbl, alive_mask, compacted_from);
                const uint32_t new_verify_rows = new_active * vstride;
                for (uint32_t d = 0u; d < new_active; ++d) {
                    sh_compacted_from[d] = compacted_from[d];
                }

                uint32_t d0_row = 0u;
                for (uint32_t d = 0u; d < new_active; ++d) {
                    const uint32_t src = compacted_from[d];
                    const uint32_t old_rb = src * vstride;
                    const uint32_t new_rb = d * vstride;
                    const uint32_t comm = committed_arr[src];
                    a->draft0_args->slot_hidden_in_ptrs[d] =
                        a->verify_wide_hidden + static_cast<size_t>(old_rb) * kW;
                    for (uint32_t k = 0u; k < comm; ++k) {
                        a->draft0_tokens[d0_row] =
                            (k + 1u < comm) ? sh_comm_toks[src][k + 1u] : pending_arr[src];
                        a->draft0_positions[d0_row] = last_pos_arr[src] + k;
                        a->draft0_row_slot[d0_row] = static_cast<uint8_t>(d);
                        a->draft0_row_hidden_off[d0_row] = static_cast<uint8_t>(k);
                        ++d0_row;
                    }
                    a->draft0_args->slot_last_row[d] = d0_row - 1u;

                    const uint32_t seq_id = a->slot_seq_id[src];
                    const uint32_t np = a->cur_target_pos[src];
                    a->verify_tokens[new_rb] = pending_arr[src];
                    for (uint32_t k = 0u; k <= drafts; ++k) {
                        a->verify_positions[new_rb + k] = np + k;
                        a->verify_slots[new_rb + k] = seq_id;
                    }

                    a->cur_target_pos[d] = np;
                    a->slot_seq_id[d] = seq_id;
                    a->slot_hidden_cache_dst[d] = a->slot_hidden_cache_dst[src];
                    a->slot_max_target_pos[d] = a->slot_max_target_pos[src];
                    a->slot_max_draft_pos[d] = a->slot_max_draft_pos[src];
                    a->slot_remaining_tokens[d] = a->slot_remaining_tokens[src];
                    a->slot_ignore_eos[d] = a->slot_ignore_eos[src];

                    a->draft0_args->slot_block_tables[d] = a->draft0_args->slot_block_tables[src];
                    a->draft0_args->slot_kv_valid_from[d] = a->draft0_args->slot_kv_valid_from[src];
                    a->draft0_args->slot_sink_valid[d] = a->draft0_args->slot_sink_valid[src];
                    if (a->draft1_args != nullptr) {
                        a->draft1_args->slot_block_tables[d] = a->draft1_args->slot_block_tables[src];
                        a->draft1_args->slot_kv_valid_from[d] = a->draft1_args->slot_kv_valid_from[src];
                        a->draft1_args->slot_sink_valid[d] = a->draft1_args->slot_sink_valid[src];
                    }
                    if (a->draft2_args != nullptr) {
                        a->draft2_args->slot_block_tables[d] = a->draft2_args->slot_block_tables[src];
                        a->draft2_args->slot_kv_valid_from[d] = a->draft2_args->slot_kv_valid_from[src];
                        a->draft2_args->slot_sink_valid[d] = a->draft2_args->slot_sink_valid[src];
                    }
                    if (a->ple_args != nullptr) {
                        a->ple_args->slot_prefix_tail_len[d] = a->ple_args->slot_prefix_tail_len[src];
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            a->ple_args->slot_prefix_tail[d][j] = a->ple_args->slot_prefix_tail[src][j];
                        }
                    }
                    if (a->sampling != nullptr) {
                        a->sampling->temperature[d] = a->sampling->temperature[src];
                        a->sampling->top_p[d] = a->sampling->top_p[src];
                        a->sampling->min_p[d] = a->sampling->min_p[src];
                        a->sampling->presence_penalty[d] = a->sampling->presence_penalty[src];
                        a->sampling->seed[d] = a->sampling->seed[src];
                        a->sampling->sample_index[d] = a->sampling->sample_index[src];
                        a->sampling->orig_slot[d] = a->sampling->orig_slot[src];
                    }
                }

                a->active_slots = new_active;
                a->draft0_args->active_slots = new_active;
                a->draft0_args->total_rows = d0_row;
                if (a->draft1_args != nullptr) {
                    a->draft1_args->active_slots = new_active;
                    a->draft1_args->total_rows = new_active;
                }
                if (a->draft2_args != nullptr) {
                    a->draft2_args->active_slots = new_active;
                    a->draft2_args->total_rows = new_active;
                }
                if (a->draft0_head_args != nullptr) a->draft0_head_args->rows = new_active;
                if (a->draft1_head_args != nullptr) a->draft1_head_args->rows = new_active;
                if (a->draft2_head_args != nullptr) a->draft2_head_args->rows = new_active;
                if (a->verify_head_args != nullptr) a->verify_head_args->rows = new_verify_rows;
                if (a->ngram_prep_args != nullptr) a->ngram_prep_args->active_slots = new_active;
                if (a->draft0_step_args != nullptr) a->draft0_step_args->active_slots = new_active;
                if (a->draft1_step_args != nullptr) a->draft1_step_args->active_slots = new_active;
                if (a->draft2_step_args != nullptr) a->draft2_step_args->active_slots = new_active;
                if (a->draft0_sample_args != nullptr) {
                    a->draft0_sample_args->rows = new_active;
                    a->draft0_sample_args->active_slots = new_active;
                }
                if (a->draft1_sample_args != nullptr) {
                    a->draft1_sample_args->rows = new_active;
                    a->draft1_sample_args->active_slots = new_active;
                }
                if (a->draft2_sample_args != nullptr) {
                    a->draft2_sample_args->rows = new_active;
                    a->draft2_sample_args->active_slots = new_active;
                }
                if (a->verify_sample_args != nullptr) {
                    a->verify_sample_args->rows = new_verify_rows;
                    a->verify_sample_args->active_slots = new_active;
                }
                if (a->ple_args != nullptr) a->ple_args->active_slots = new_active;
                a->verify_args->base.rows = new_verify_rows;

                out->repack_events += 1u;
                out->partial_exits += flush_cnt;

                __scoped_atomic_store_n(a->skip_flush_and_continue_flag, 0u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(a->loop_continue_flag, 1u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                if (a->anchor != nullptr) {
                    a->anchor->prev_slot_count = active;
                }
                if (a->gdn_flush_args != nullptr && a->anchor != nullptr) {
                    a->gdn_flush_args->bank = a->anchor->cur_bank;
                    a->gdn_flush_args->count = active;
                    a->gdn_flush_args->clear_anchor = 1u;
                    for (uint32_t s = 0u; s < active; ++s) {
                        a->gdn_flush_args->slots[s] = a->slot_seq_id[s];
                        a->gdn_flush_args->row_begin[s] = s * vstride;
                        a->gdn_flush_args->committed[s] = committed_arr[s];
                    }
                }
                if (a->copy_hidden_args != nullptr) {
                    a->copy_hidden_args->count = active;
                    for (uint32_t s = 0u; s < active; ++s) {
                        a->copy_hidden_args->dst_ptrs[s] = a->slot_hidden_cache_dst[s];
                        a->copy_hidden_args->src_row_begin[s] = s * vstride;
                        a->copy_hidden_args->row_counts[s] = committed_arr[s];
                    }
                }
                if (a->skip_flush_and_continue_flag != nullptr) {
                    __scoped_atomic_store_n(a->skip_flush_and_continue_flag, 0u,
                                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                __scoped_atomic_store_n(a->loop_continue_flag, 0u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
    }
    lds_barrier();
    if (sh_err == 0u && a->shadow_ngram != nullptr) {
        const uint32_t old_active = sh_old_active;
        const uint32_t new_active = sh_new_active;
        const uint32_t drafts = a->drafts;
        mcu::McuBatchMtpAcceptOutput* out = a->output;
        for (uint32_t s = warp; s < old_active; s += 8u) {
            if (lane == 0u) {
                mcu::McuShadowNgramState* ng = &a->shadow_ngram[s];
                if (ng->enabled != 0u) {
                    mcu::shadow_ngram_update_outcome(ng, accepted_arr[s], drafts);
                    mcu::shadow_ngram_ingest_pending(ng);
                    const uint32_t comm = committed_arr[s];
                    for (uint32_t k = 0u; k < comm && k <= mcu::kBatchMtpMaxDrafts; ++k) {
                        mcu::shadow_ngram_ingest_token(
                            ng->ring, ng->buckets3, ng->buckets4, ng->total_tokens,
                            sh_comm_toks[s][k]);
                    }
                    const bool slot_exited =
                        (sh_can_continue == 0u) || ((sh_alive_mask & (1u << s)) == 0u);
                    if (slot_exited && out != nullptr) {
                        const uint32_t orig_s = sh_orig_slot[s];
                        out->slot_ngram_total_tokens[orig_s] = ng->total_tokens;
                        out->slot_ngram_copy_mode[orig_s] = ng->copy_mode;
                        out->slot_ngram_copy_streak[orig_s] = ng->copy_streak;
                        out->slot_ngram_fail_streak[orig_s] = ng->fail_streak;
                        out->slot_ngram_replace_hits[orig_s] = ng->hits_replace;
                        out->slot_ngram_extend_hits[orig_s] = ng->hits_extend;
                        out->slot_ngram_full_skip_hits[orig_s] = ng->hits_full_skip;
                    }
                }
            }
        }
        lds_barrier();
        if (tid == 0u && sh_can_continue != 0u && new_active < old_active) {
            for (uint32_t d = 0u; d < new_active; ++d) {
                const uint32_t src = sh_compacted_from[d];
                if (d != src) {
                    a->shadow_ngram[d] = a->shadow_ngram[src];
                }
            }
        }
    }
    lds_barrier();
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_rollback(const mcu::McuBatchMtpRollbackArgs* a) {
    mcu::mcu_chain_wait<true>();
    const uint32_t count = a->count;
    const uint32_t bx = blockIdx.x;
    const uint32_t entry = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    if (entry < count) {
        const uint32_t slot = a->slots[entry];
        if (bx < 32u) {
            if (a->gdn_conv_base != nullptr && a->gdn_hist_conv_base != nullptr &&
                a->gdn_conv_slot_stride != 0u) {
                const uint64_t n = a->gdn_conv_slot_stride;
                auto* dst = reinterpret_cast<uint16_t*>(
                    a->gdn_conv_base + static_cast<uint64_t>(slot) * a->gdn_conv_slot_stride);
                const auto* src = reinterpret_cast<const uint16_t*>(
                    a->gdn_hist_conv_base +
                    static_cast<uint64_t>(a->gdn_conv_rows[entry]) * a->gdn_hist_row_stride);
                const uint64_t gtid = static_cast<uint64_t>(bx) * 256u + tid;
                const uint64_t gstride = 32ull * 256ull;
                if ((n & 7u) == 0u &&
                    ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
                    const uint64_t n8 = n >> 3u;
                    auto* d4 = reinterpret_cast<uint4*>(dst);
                    const auto* s4 = reinterpret_cast<const uint4*>(src);
                    for (uint64_t i = gtid; i < n8; i += gstride) d4[i] = s4[i];
                } else {
                    for (uint64_t i = gtid; i < n; i += gstride) dst[i] = src[i];
                }
            }
        } else if (bx < 32u + a->qsa_num_states) {
            const uint32_t state_idx = bx - 32u;
            if (a->qsa_partial_base != nullptr && a->qsa_hist_partial != nullptr &&
                a->qsa_pool_count_base != nullptr && a->qsa_partial_count_base != nullptr &&
                a->qsa_hist_counts != nullptr) {
                const uint32_t elems = a->qsa_partial_elems;
                const uint32_t qrow = a->qsa_rows[entry];
                const uint16_t* src_partial =
                    a->qsa_hist_partial +
                    static_cast<uint64_t>(state_idx) * a->qsa_hist_partial_state_stride +
                    static_cast<uint64_t>(qrow) * elems;
                uint16_t* dst_partial =
                    a->qsa_partial_base +
                    static_cast<uint64_t>(slot) * a->qsa_partial_slot_stride +
                    static_cast<uint64_t>(state_idx) * a->qsa_partial_layer_stride;
                bm_copy_u16_vec(dst_partial, src_partial, elems, tid, 256u);
                if (tid == 0u) {
                    const uint32_t* src_counts =
                        a->qsa_hist_counts +
                        static_cast<uint64_t>(state_idx) * a->qsa_hist_count_state_stride +
                        static_cast<uint64_t>(qrow) * 2u;
                    const uint64_t count_off =
                        static_cast<uint64_t>(slot) * a->qsa_count_slot_stride +
                        static_cast<uint64_t>(state_idx) * a->qsa_count_layer_stride;
                    a->qsa_pool_count_base[count_off] = src_counts[0];
                    a->qsa_partial_count_base[count_off] = src_counts[1];
                }
            }
        } else {
            const uint32_t ple_idx = bx - (32u + a->qsa_num_states);
            if (ple_idx < a->ple_num_states &&
                a->ple_base != nullptr && a->ple_hist_store != nullptr &&
                a->ple_history_elems != 0u) {
                const uint32_t elems = a->ple_history_elems;
                const uint16_t* src =
                    a->ple_hist_store +
                    static_cast<uint64_t>(ple_idx) * a->ple_hist_state_stride +
                    static_cast<uint64_t>(a->qsa_rows[entry]) * elems;
                uint16_t* dst =
                    a->ple_base +
                    static_cast<uint64_t>(slot) * a->ple_slot_stride +
                    static_cast<uint64_t>(ple_idx) * a->ple_layer_stride;
                bm_copy_u16_vec(dst, src, elems, tid, 256u);
            }
        }
    }
    mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_gdn_flush(const mcu::McuBatchMtpGdnFlushArgs* a) {
    mcu::mcu_chain_wait<true>();
    const uint32_t g_cta = blockIdx.x;
    const uint32_t entry = blockIdx.y;
    const uint32_t layer = blockIdx.z;
    const uint32_t tid = threadIdx.x;

    const uint32_t v_head_chk = g_cta >> 2u;
    if (v_head_chk < a->num_v_heads && entry < a->count && layer < a->num_gdn_states &&
        a->recurrent_base != nullptr && a->compact_delta != nullptr &&
        a->compact_k != nullptr && a->compact_a != nullptr) {
        const uint32_t slot = a->slots[entry];
        const uint32_t comm = a->committed[entry];
        if (slot < a->max_sequences && comm > 0u) {
            constexpr uint32_t kVTile = 32u;
            constexpr uint32_t kV4 = kVTile / 4u;
            constexpr uint32_t kWk = 128u;
            constexpr uint32_t kWarps = 8u;
            constexpr uint32_t kRowsPerWave = kWk / kWarps;
            constexpr uint32_t kKStride = 32u / kV4;
            constexpr uint32_t kReps = kRowsPerWave / kKStride;

            const uint32_t v_head = g_cta >> 2u;
            const uint32_t vg = g_cta & 3u;
            const uint32_t v0 = vg * kVTile;
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t lane_v4 = lane & (kV4 - 1u);
            const uint32_t lane_k = lane / kV4;
            const uint32_t k_wave_base = warp * kRowsPerWave;

            float* const state_head = a->recurrent_base +
                static_cast<uint64_t>(slot) * a->recurrent_slot_stride +
                static_cast<uint64_t>(layer) * a->recurrent_layer_stride +
                static_cast<uint64_t>(v_head) * kWk * 128u + v0 + lane_v4 * 4u;
            GlobalPtr<float> state_head_g = as_global(state_head);

            float4 s_reg[kReps];
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                s_reg[r] = load_nt_f4(reinterpret_cast<ConstGlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u));
            }

            const uint32_t row_base = a->bank * a->bank_row_stride + a->row_begin[entry];
            const uint64_t d_layer_off = static_cast<uint64_t>(layer) * a->compact_delta_layer_stride;
            const uint64_t k_layer_off = static_cast<uint64_t>(layer) * a->compact_k_layer_stride;
            const uint64_t a_layer_off = static_cast<uint64_t>(layer) * a->compact_a_layer_stride;
            const uint32_t vh = a->num_v_heads;

            for (uint32_t pm = 0u; pm < comm; ++pm) {
                const uint64_t row_idx = static_cast<uint64_t>(row_base + pm);
                const float4 pdelta = *reinterpret_cast<const float4*>(
                    a->compact_delta + d_layer_off +
                    row_idx * (vh * 128u) +
                    static_cast<uint64_t>(v_head) * 128u + v0 + lane_v4 * 4u);
                const float pa = a->compact_a[a_layer_off + row_idx * vh + v_head];
                const float* pk_row = a->compact_k + k_layer_off +
                    row_idx * (vh * 128u) +
                    static_cast<uint64_t>(v_head) * 128u;
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                    const float pkr = pk_row[kk];
                    s_reg[r].x = __fmaf_rn(s_reg[r].x, pa, pkr * pdelta.x);
                    s_reg[r].y = __fmaf_rn(s_reg[r].y, pa, pkr * pdelta.y);
                    s_reg[r].z = __fmaf_rn(s_reg[r].z, pa, pkr * pdelta.z);
                    s_reg[r].w = __fmaf_rn(s_reg[r].w, pa, pkr * pdelta.w);
                }
            }
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
            }
        }
    }
    if (g_cta == 0u && entry == 0u && layer == 0u && tid == 0u &&
        a->anchor != nullptr && a->clear_anchor != 0u) {
        a->anchor->prev_slot_count = 0u;
    }
    mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_copy_hidden(const mcu::McuBatchMtpCopyHiddenArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    const uint32_t entry = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (entry < a->count && a->src_base != nullptr && a->dst_ptrs[entry] != nullptr) {
        const uint32_t total_bytes = a->row_counts[entry] * a->row_bytes;
        const uint8_t* src = a->src_base + static_cast<size_t>(a->src_row_begin[entry]) * a->row_bytes;
        bm_copy_bytes_vec(a->dst_ptrs[entry], src, total_bytes, tid, 256u);
    }
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_sample_screened(const mcu::McuBatchMtpSampleArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    const uint32_t row = blockIdx.x;
    if (a != nullptr && row < a->rows && a->logits != nullptr && a->hs_scratch != nullptr &&
        a->sampling != nullptr && a->out_tokens != nullptr && a->vocab > 0u && a->hot > 0u) {
        const mcu::McuBatchMtpSlotSamplingState* s = a->sampling;
        const uint32_t slot = a->is_draft != 0u ? row : (row / a->verify_stride);
        const uint32_t step = a->is_draft != 0u ? a->draft_step_idx : (row - slot * a->verify_stride);
        if (slot < a->active_slots && slot < mcu::kBatchMtpMaxSlots) {
            const uint32_t layout_rows = a->layout_rows != 0u ? a->layout_rows : a->rows;
            const BmHsOffsets off = bm_hs_offsets(layout_rows, a->vocab, a->hidden_size, a->hot);
            const auto* sb = static_cast<const uint8_t*>(a->hs_scratch);
            const uint32_t nb = a->vocab >> 7u;
            const uint32_t eff_hot = nb < a->hot ? nb : a->hot;
            const int32_t* block_ids = (layout_rows == 1u)
                ? reinterpret_cast<const int32_t*>(sb + off.unique_blocks)
                : (reinterpret_cast<const int32_t*>(sb + off.list) +
                   static_cast<size_t>(row) * a->hot);
            const uint32_t uc = (layout_rows == 1u)
                ? *reinterpret_cast<const uint32_t*>(sb + off.unique_count)
                : eff_hot;
            const uint32_t n_blocks = uc < eff_hot ? uc : eff_hot;
            const uint32_t bs_slot = (s->has_orig_slot != 0u) ? s->orig_slot[slot] : slot;
            const uint32_t* bitset =
                (s->presence_bitsets != nullptr && s->presence_bitset_words != 0u)
                    ? (s->presence_bitsets + static_cast<size_t>(bs_slot) * s->presence_bitset_words)
                    : nullptr;
            const int32_t* spec_toks = (a->verify_tokens != nullptr)
                ? (a->verify_tokens + static_cast<size_t>(slot) * a->verify_stride + 1u)
                : nullptr;
            const int32_t tok = mcu::sampling::in_wgp_sample_screened_topk_gumbel_wgp(
                a->logits + static_cast<size_t>(row) * a->vocab,
                a->vocab, block_ids, n_blocks,
                s->temperature[slot], s->top_p[slot], s->min_p[slot], s->top_k,
                s->seed[slot], s->sample_index[slot] + static_cast<uint64_t>(step),
                s->presence_penalty[slot], bitset, s->presence_bitset_words,
                spec_toks, step);
            if (threadIdx.x == 0u) {
                a->out_tokens[row] = tok;
                if (tok < 0 && a->error_word != nullptr) {
                    __scoped_atomic_store_n(
                        as_global(a->error_word),
                        static_cast<uint32_t>(runtime::ProgramStatus::NUMERIC_ERROR),
                        __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
        }
    }
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_sample_full_s1(const mcu::McuBatchMtpSampleArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    const uint32_t parts = (a != nullptr && a->parts != 0u) ? a->parts : 1u;
    const uint32_t row = blockIdx.x / parts;
    const uint32_t part = blockIdx.x - row * parts;
    if (a != nullptr && row < a->rows && part < parts && a->logits != nullptr &&
        a->sampling != nullptr && a->part_topk_val != nullptr && a->part_topk_id != nullptr &&
        a->part_invalid != nullptr && a->vocab > 0u) {
        const mcu::McuBatchMtpSlotSamplingState* s = a->sampling;
        const uint32_t slot = a->is_draft != 0u ? row : (row / a->verify_stride);
        const uint32_t step = a->is_draft != 0u ? a->draft_step_idx : (row - slot * a->verify_stride);
        if (slot < a->active_slots && slot < mcu::kBatchMtpMaxSlots &&
            s->top_k >= 1u && s->top_k <= mcu::kBatchMtpSampleMaxTopK) {
            const uint32_t beg = static_cast<uint32_t>(
                (static_cast<uint64_t>(a->vocab) * part) / parts);
            const uint32_t end = static_cast<uint32_t>(
                (static_cast<uint64_t>(a->vocab) * (part + 1u)) / parts);
            const uint32_t bs_slot = (s->has_orig_slot != 0u) ? s->orig_slot[slot] : slot;
            const uint32_t* bitset =
                (s->presence_bitsets != nullptr && s->presence_bitset_words != 0u)
                    ? (s->presence_bitsets + static_cast<size_t>(bs_slot) * s->presence_bitset_words)
                    : nullptr;
            const int32_t* spec_toks = (a->verify_tokens != nullptr)
                ? (a->verify_tokens + static_cast<size_t>(slot) * a->verify_stride + 1u)
                : nullptr;
            const size_t p_idx = static_cast<size_t>(row) * parts + part;
            const size_t dst_off = p_idx * mcu::kBatchMtpSampleMaxTopK;
            if (s->top_k <= 32u) {
                mcu::sampling::in_wgp_partition_topk_impl<false>(
                    a->logits + static_cast<size_t>(row) * a->vocab,
                    beg, end, s->top_k, s->presence_penalty[slot],
                    bitset, s->presence_bitset_words, spec_toks, step,
                    a->part_topk_val + dst_off, a->part_topk_id + dst_off,
                    a->part_invalid + p_idx);
            } else {
                mcu::sampling::in_wgp_partition_topk_impl<true>(
                    a->logits + static_cast<size_t>(row) * a->vocab,
                    beg, end, s->top_k, s->presence_penalty[slot],
                    bitset, s->presence_bitset_words, spec_toks, step,
                    a->part_topk_val + dst_off, a->part_topk_id + dst_off,
                    a->part_invalid + p_idx);
            }
        }
    }
    mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_mtp_sample_full_s2(const mcu::McuBatchMtpSampleArgs* a) {
    mcu::mcu_chain_wait_1d<true>();
    const uint32_t row = blockIdx.x;
    const uint32_t parts = (a != nullptr && a->parts != 0u) ? a->parts : 1u;
    if (a != nullptr && row < a->rows && a->sampling != nullptr &&
        a->part_topk_val != nullptr && a->part_topk_id != nullptr &&
        a->part_invalid != nullptr && a->out_tokens != nullptr) {
        const mcu::McuBatchMtpSlotSamplingState* s = a->sampling;
        const uint32_t slot = a->is_draft != 0u ? row : (row / a->verify_stride);
        const uint32_t step = a->is_draft != 0u ? a->draft_step_idx : (row - slot * a->verify_stride);
        if (slot < a->active_slots && slot < mcu::kBatchMtpMaxSlots &&
            s->top_k >= 1u && s->top_k <= mcu::kBatchMtpSampleMaxTopK) {
            const size_t base_p = static_cast<size_t>(row) * parts;
            const size_t base_v = base_p * mcu::kBatchMtpSampleMaxTopK;
            const int32_t tok = (s->top_k <= 32u)
                ? mcu::sampling::in_wgp_merge_parts_topk_gumbel_impl<false>(
                      a->part_topk_val + base_v, a->part_topk_id + base_v,
                      a->part_invalid + base_p, parts, mcu::kBatchMtpSampleMaxTopK,
                      s->temperature[slot], s->top_p[slot], s->min_p[slot], s->top_k,
                      s->seed[slot], s->sample_index[slot] + static_cast<uint64_t>(step))
                : mcu::sampling::in_wgp_merge_parts_topk_gumbel_impl<true>(
                      a->part_topk_val + base_v, a->part_topk_id + base_v,
                      a->part_invalid + base_p, parts, mcu::kBatchMtpSampleMaxTopK,
                      s->temperature[slot], s->top_p[slot], s->min_p[slot], s->top_k,
                      s->seed[slot], s->sample_index[slot] + static_cast<uint64_t>(step));
            if (threadIdx.x == 0u) {
                a->out_tokens[row] = tok;
                if (tok < 0 && a->error_word != nullptr) {
                    __scoped_atomic_store_n(
                        as_global(a->error_word),
                        static_cast<uint32_t>(runtime::ProgramStatus::NUMERIC_ERROR),
                        __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                }
            }
        }
    }
    mcu::mcu_chain_done_1d();
}

#endif

}
