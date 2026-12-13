#include <shelf/kernels/fused/qwen4_35b/megakernel.h>
#include "detail/common_device.h"
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#endif

namespace shelf::kernel {
namespace {

__device__ __forceinline__ void rotate_out_128_bf16_scatter(
    const float* yprime_m,
    uint32_t yprime_m_stride,
    const uint16_t* svh128,
    bf16_t* out_base,
    uint32_t nb_col_off,
    uint32_t m_base,
    uint32_t m_count,
    const Qwen4VerifySharedMem& s,
    uint32_t tid);

template <uint32_t kMT>
__device__ __forceinline__ void gemm_exl3_prequant_f32_mt(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    uint32_t m_base,
    uint32_t m_count,
    const uint8_t* __restrict__ scratch,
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
    uint32_t qscale_idx[kMT];
    {
        const uint32_t last_m_hi = m_cnt_u - (kMT - 1u) * 16u;
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t rm = ((mt + 1u < kMT) || (lane16 < last_m_hi)) ? (mt * 16u + lane16) : 0u;
            qscale_idx[mt] = rm;
            qrow_off[mt] = rm * 34u + lane_high * 2u;
        }
    }

    f32x8_t acc[kMT];
#pragma unroll
    for (uint32_t mt = 0u; mt < kMT; ++mt) {
        acc[mt] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    }

    constexpr bool kDoubleBufQ = (kMT <= 2u);
    constexpr uint32_t kBufRowStride = kDoubleBufQ ? (kMT * 16u) : 0u;
    constexpr uint32_t kQScaleWordOff =
        static_cast<uint32_t>((kQwen4_35bVerifyOffQScales - kQwen4_35bVerifyOffQCodes) >> 2u);
    auto load_qcache = [&](uint32_t kc_idx, uint32_t buf_row_off) {
        ConstGlobalPtr<uint32_t> qc_g = as_global(
            reinterpret_cast<const uint32_t*>(scratch + kQwen4_35bVerifyOffQCodes));
        for (uint32_t m = warp; m < m_cnt_u; m += 8u) {
            const uint32_t qb_m = s.u.exl3.q_base_lds[m_base + m];
            s.u.exl3.qcache.codes[(buf_row_off + m) * 34u + lane] =
                qc_g[static_cast<size_t>(qb_m + kc_idx) * 32u + lane];
        }
        if (tid < m_cnt_u) {
            s.u.exl3.qcache.scales[buf_row_off + tid] =
                __uint_as_float(qc_g[kQScaleWordOff + s.u.exl3.q_base_lds[m_base + tid] + kc_idx]);
        }
        lds_barrier();
    };

    if (kc0_u < kc1_u) {
        ConstGlobalPtr<uint32_t> wp = as_global(trellis_base) + base_tile * kWords;
        const bool use_nt = (kMT == 1u) && (m_cnt_u <= 4u);
        if (rate_u == 8u) {
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            uint32_t cur[4]{};
            uint32_t nxt[4]{};
            auto load4 = [&](uint32_t dst[4]) {
                if (nm_u) {
                    if (use_nt) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                            dst[s_i] = load_nt_u32(wp_fast + s_i * 32u);
                        }
                    } else {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                            dst[s_i] = wp_fast[s_i * 32u];
                        }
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
                const uint32_t buf_row = kDoubleBufQ ? ((kc & 1u) * kBufRowStride) : 0u;
                const uint32_t buf_code_off = buf_row * 34u;
                load_qcache(kc, buf_row);
                float row_scale[kMT];
                int32x8_t acci[kMT];
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    row_scale[mt] = s.u.exl3.qcache.scales[buf_row + qscale_idx[mt]];
                    acci[mt] = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};
                }
#pragma clang loop unroll(disable)
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    if (kh == 0u || kc + 1u < kc1_u) {
                        load4(nxt);
                    }
                    const uint32_t kh_off = buf_code_off + kh * 16u;
#pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const int32x2_t a = decode_exl3_tile_a_rate8(cur[ks], lane);
                        const uint32_t qoff = kh_off + ks * 4u;
#pragma unroll
                        for (uint32_t mt = 0u; mt < kMT; ++mt) {
                            const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                                s.u.exl3.qcache.codes + qrow_off[mt] + qoff);
                            const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                            acci[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                                true, a, true, b, acci[mt], false);
                        }
                    }
                    if (kh == 0u || kc + 1u < kc1_u) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                    }
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[mt][j] += static_cast<float>(acci[mt][j]) * row_scale[mt];
                    }
                }
                if constexpr (!kDoubleBufQ) {
                    lds_barrier();
                }
            }
        } else {
            uint32_t step_v = kt_stride;
            asm("" : "+v"(step_v));
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t buf_row = kDoubleBufQ ? ((kc & 1u) * kBufRowStride) : 0u;
                uint32_t buf_code_off = buf_row * 34u;
                if constexpr (kDoubleBufQ) {
                    asm("" : "+v"(buf_code_off));
                }
                load_qcache(kc, buf_row);
                float row_scale[kMT];
                int32x8_t acci[kMT];
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
                    row_scale[mt] = s.u.exl3.qcache.scales[buf_row + qscale_idx[mt]];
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
                    const uint32_t qoff = buf_code_off + ks * 4u;
#pragma unroll
                    for (uint32_t mt = 0u; mt < kMT; ++mt) {
                        const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                            s.u.exl3.qcache.codes + qrow_off[mt] + qoff);
                        const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                        acci[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a, true, b, acci[mt], false);
                    }
                }
#pragma unroll
                for (uint32_t mt = 0u; mt < kMT; ++mt) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[mt][j] += static_cast<float>(acci[mt][j]) * row_scale[mt];
                    }
                }
                if constexpr (!kDoubleBufQ) {
                    lds_barrier();
                }
            }
        }
    }

    if constexpr (kDoubleBufQ) {
        lds_barrier();
    }
    const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
    const uint32_t last_m_hi_ep = m_cnt_u - (kMT - 1u) * 16u;
    if (do_rot_u) {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t tile_m = (mt + 1u < kMT) ? 16u : last_m_hi_ep;
            if (lane16 < tile_m) {
                float* dst = s.u.exl3.accum + static_cast<size_t>(lane16) * 128u +
                             warp * 16u + lane_high * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[mt][j] * grid_step;
            }
            lds_barrier();
            rotate_out_128_bf16_scatter(
                s.u.exl3.accum, 128u, svh128, out_base, task_nb << 7u, m_base + mt * 16u, tile_m, s, tid);
        }
    } else {
#pragma unroll
        for (uint32_t mt = 0u; mt < kMT; ++mt) {
            const uint32_t tile_m = (mt + 1u < kMT) ? 16u : last_m_hi_ep;
            if (lane16 < tile_m) {
                float* dst = partial_out_m + static_cast<size_t>(mt * 16u + lane16) * partial_m_stride +
                             warp * 16u + lane_high * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[mt][j] * grid_step;
            }
        }
        lds_barrier();
    }
}

__device__ __forceinline__ void rotate_out_128_bf16_m(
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

__device__ __forceinline__ void rotate_out_128_bf16_scatter(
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

__device__ __forceinline__ void rmsnorm_strided_groups_m(
    const bf16_t* input_base,
    uint32_t m_in_stride,
    const bf16_t* weight,
    bf16_t* output_base,
    uint32_t m_out_stride,
    uint32_t m_count,
    uint32_t num_groups,
    uint32_t group_size,
    float eps,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t total = m_count * num_groups;
    for (uint32_t idx = cta; idx < total; idx += kGrid) {
        const uint32_t m = idx / num_groups;
        const uint32_t g = idx % num_groups;
        const bf16_t* xi = input_base + static_cast<size_t>(m) * m_in_stride + g * group_size;
        const bf16_t* wi = weight + g * group_size;
        bf16_t* oi = output_base + static_cast<size_t>(m) * m_out_stride + g * group_size;
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5u;
        if (group_size == kThreads * 8u) {
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const short4_t xv0_raw = *reinterpret_cast<const short4_t*>(xi + b0);
            const short4_t xv1_raw = *reinterpret_cast<const short4_t*>(xi + b1);
            const short4_t wv0_raw = *reinterpret_cast<const short4_t*>(wi + b0);
            const short4_t wv1_raw = *reinterpret_cast<const short4_t*>(wi + b1);
            float xv0[4], xv1[4];
            float sum0 = 0.0f, sum1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                xv0[j] = bf16_short(xv0_raw[j]);
                xv1[j] = bf16_short(xv1_raw[j]);
            }
            sum0 += xv0[0] * xv0[0] + xv0[2] * xv0[2] + xv1[0] * xv1[0] + xv1[2] * xv1[2];
            sum1 += xv0[1] * xv0[1] + xv0[3] * xv0[3] + xv1[1] * xv1[1] + xv1[3] * xv1[3];
            float wave_sum = sum0 + sum1;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
            if (lane == 0u) s.red[wave] = wave_sum;
            lds_barrier();
            if (wave == 0u) {
                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(group_size) + eps);
            }
            lds_barrier();
            const float inv = s.red[0];
            short4_t ov0, ov1;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                ov0[j] = static_cast<short>(to_bf16((xv0[j] * inv) * (1.0f + bf16_short(wv0_raw[j]))).data);
                ov1[j] = static_cast<short>(to_bf16((xv1[j] * inv) * (1.0f + bf16_short(wv1_raw[j]))).data);
            }
            *reinterpret_cast<short4_t*>(oi + b0) = ov0;
            *reinterpret_cast<short4_t*>(oi + b1) = ov1;
        }
        lds_barrier();
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_inject_partials_m(
    const runtime::WeightSlot& inject_w,
    const bf16_t* normed_m,
    float* q_scales,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (cta >= 64u) {
        const uint32_t total = m_count * 64u;
        for (uint32_t idx = cta - 64u; idx < total; idx += (kGrid - 64u)) {
            const uint32_t m = idx >> 6u;
            const uint32_t u = idx & 63u;
            const uint32_t row = u >> 4u;
            const uint32_t kblk = u & 15u;
            const uint32_t c = kblk * 512u + tid * 2u;
            const bf16_t* wrow = static_cast<const bf16_t*>(inject_w.payload.bf16.data) + static_cast<uint64_t>(row) * kW;
            const bf16_t* nm = normed_m + m * kW;
            float acc = bf16_ptr(wrow + c) * bf16_ptr(nm + c) +
                        bf16_ptr(wrow + c + 1u) * bf16_ptr(nm + c + 1u);
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
            if (lane == 0u) s.red[warp] = acc;
            lds_barrier();
            if (warp == 0u) {
                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) q_scales[kQwen4_35bVerifyInjectScaleOff + m * 64u + u] = bsum;
            }
            lds_barrier();
        }
    }
}

__device__ __forceinline__ void hc_inject_finish_warp_m(
    const float* q_scales,
    bf16_t* inject_out,
    uint32_t m,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (warp < kHc && lane < 16u) {
        float acc = q_scales[kQwen4_35bVerifyInjectScaleOff + m * 64u + warp * 16u + lane];
#pragma unroll
        for (uint32_t off = 8u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) {
            const float inj_bf = __bfloat162float(__float2bfloat16(acc)) * (1.0f / static_cast<float>(kHc));
            inject_out[m * 256u + warp] = to_bf16(2.0f / (1.0f + __expf(-inj_bf)));
        }
    }
}

__device__ __forceinline__ void hc_inject_finish_and_silu_m(
    bool with_inject,
    bool already_silu,
    const runtime::WeightSlot& hc_up_w,
    bf16_t* hc_low_m,
    bf16_t* inject_out_m,
    uint32_t* q_codes_u32,
    float* q_scales,
    uint32_t m_count,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    if (cta < m_count) {
        const uint32_t m = cta;
        bf16_t* hcl = hc_low_m + m * 256u;
        if (!already_silu) {
            const float v = bf16_ptr(hcl + tid) * (1.0f / static_cast<float>(kHc));
            hcl[tid] = to_bf16(v / (1.0f + __expf(-v)));
            __syncthreads();
        }
        if (!is_hc_fast_enc(hc_up_w.format)) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (warp < 2u) {
                const uint16_t* suh = static_cast<const uint16_t*>(hc_up_w.payload.exl3.suh);
                const uint32_t slot = m * 2u + warp;
                quantize_128_chunk_suh(hcl, nullptr, suh, warp, lane, true,
                                       q_codes_u32 + slot * 32u, q_scales + slot);
            }
        }
    }
    if (with_inject && cta >= m_count && cta < m_count * 2u) {
        hc_inject_finish_warp_m(q_scales, inject_out_m, cta - m_count, tid);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_mix_reduce_m(
    bool finish_inject,
    const float* q_scales,
    bf16_t* inject_out_m,
    const bf16_t* hc_up_m,
    const bf16_t* normed_m,
    bf16_t* mixed_out_m,
    uint32_t m_count,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t mix_tasks = m_count * 8u;
    const uint32_t total_tasks = mix_tasks + (finish_inject ? m_count : 0u);
    for (uint32_t idx = cta; idx < total_tasks; idx += kGrid) {
        if (idx < mix_tasks) {
            const uint32_t m = idx >> 3u;
            const uint32_t i = (idx & 7u) * kThreads + tid;
            if (i < kH) {
                const bf16_t* up = hc_up_m + m * kW;
                const bf16_t* nm = normed_m + m * kW;
                float acc = 0.0f;
#pragma unroll
                for (uint32_t h = 0u; h < kHc; ++h) {
                    const uint32_t off = h * kH + i;
                    const float g = 1.0f / (1.0f + __expf(-bf16_ptr(up + off)));
                    acc += g * bf16_ptr(nm + off);
                }
                mixed_out_m[m * kH + i] = to_bf16(acc / static_cast<float>(kHc));
            }
        } else {
            hc_inject_finish_warp_m(q_scales, inject_out_m, idx - mix_tasks, tid);
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_ple_tail_verify(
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

    rmsnorm_strided_groups_m(
        ple_m(0u, kQwen4_35bVerifyPleOffKey), kQwen4_35bVerifyPleTokStride / 2u, nk_w,
        ple_m(0u, kQwen4_35bVerifyPleOffKeyNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);
    rmsnorm_strided_groups_m(
        hyper_cur, kW, nq_w,
        ple_m(0u, kQwen4_35bVerifyPleOffQueryNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);

    for (uint32_t idx = cta; idx < m_count * kHc; idx += kGrid) {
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
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    for (uint32_t idx = cta; idx < m_count * 8u; idx += kGrid) {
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
    rmsnorm_strided_groups_m(
        ple_m(0u, kQwen4_35bVerifyPleOffBcast), kQwen4_35bVerifyPleTokStride / 2u, nc_w,
        ple_m(0u, kQwen4_35bVerifyPleOffConvNorm), kQwen4_35bVerifyPleTokStride / 2u,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);

    const uint32_t run_count = args.verify_ctrl->run_count;
    for (uint32_t tc = cta; tc < run_count * 32u; tc += kGrid) {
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
    grid_barrier(args.ctrl, next_epoch, tid);

    for (uint32_t mc = cta; mc < m_count * 32u; mc += kGrid) {
        const uint32_t m = mc >> 5u;
        const uint32_t ch = (mc & 31u) * kThreads + tid;
        const float out_val = __bfloat162float(__float2bfloat16(
            bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffBcast) + ch) +
            bf16_ptr(ple_m(m, kQwen4_35bVerifyPleOffShortConv) + ch)));
        hyper_nxt[m * kW + ch] = to_bf16(bf16_ptr(hyper_cur + m * kW + ch) + out_val);
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

template <uint32_t kTpSize = 1u>
__device__ __forceinline__ void run_gdn_core_verify(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    uint32_t m_count,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    uint8_t* gdn_base = args.scratch + kQwen4_35bVerifyOffUnion;
    constexpr bool is_tp2 = (kTpSize == 2u);
    constexpr uint32_t gdn_val_heads = is_tp2 ? 16u : kQwen4_35bGdnValHeads;
    constexpr uint32_t gdn_key_feat = (is_tp2 ? 8u : kQwen4_35bGdnKeyHeads) * 128u;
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
        (kGrid >= 128u &&
         args.weights[ld.w_attn1].format != kEncBf16 &&
         args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat)
            ? 32u
            : 0u;
    for (uint32_t tc = cta; tc < conv_tasks + z_tasks; tc += kGrid) {
        if (tc < conv_tasks) {
            const uint32_t r_idx = tc >> (is_tp2 ? 4u : 5u);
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
            for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                const uint32_t m = m_beg + k_i;
                const bf16_t x_b = gdn_bf16(m, kQwen4_35bVerifyGdnOffQkv)[ch];
                const float x = bf16_ptr(&x_b);
                const float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
                const bf16_t act_bf = to_bf16(y / (1.0f + expf(-y)));
                s0 = s1;
                s1 = s2;
                s2 = x;
                if (args.gdn_conv_history_store != nullptr && m < args.gdn_conv_history_capture_rows) {
                    bf16_t* hp = args.gdn_conv_history_store +
                        static_cast<uint64_t>(m) * args.gdn_conv_history_row_stride +
                        static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
                    hp[ch] = to_bf16(s0);
                    hp[args.gdn_state.conv_history_stride + ch] = to_bf16(s1);
                    hp[2ull * args.gdn_state.conv_history_stride + ch] = x_b;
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
            cstate[ch] = to_bf16(s0);
            cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s1);
            cstate[2ull * args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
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
                    const float* yp1 = yprime_split + (m0 + w) * 8192u + (32u + nb) * 128u;
                    float* acc = s.u.exl3.accum + w * 128u;
                    for (uint32_t i = lane; i < 128u; i += 32u) acc[i] = yp0[i] + yp1[i];
                }
                lds_barrier();
                rotate_out_128_bf16_m(
                    s.u.exl3.accum, 128u, svh + nb * 128u,
                    gdn_bf16(m0, kQwen4_35bVerifyGdnOffZ) + nb * 128u,
                    kQwen4_35bVerifyGdnTokStride / 2u, tile_m, tid);

            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const uint32_t gdn_rec_ctas = gdn_val_heads * 4u;
    for (uint32_t gr = cta; gr < run_count * gdn_rec_ctas; gr += kGrid) {
        const uint32_t r_idx = gr >> (is_tp2 ? 6u : 7u);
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

        float4 s_reg[kReps];
        const uint32_t k_wave_base = warp * kRowsPerWave;
#pragma unroll
        for (uint32_t r = 0u; r < kReps; ++r) {
            const uint32_t kk = k_wave_base + r * kKStride + lane_k;
            s_reg[r] = load_nt_f4(reinterpret_cast<ConstGlobalPtr<float4>>(
                state_head_g + static_cast<size_t>(kk) * 128u));
        }

        const float dt_b = bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn1].device_ptr) + v_head);
        const float neg_exp_a = -__expf(
            bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr) + v_head));

        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
            const uint32_t m = m_beg + k_i;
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
                        static_cast<uint64_t>(m) * (gdn_val_heads * 128u) +
                        static_cast<uint64_t>(v_head) * 128u + v0 + lane_v4 * 4u;
                    *reinterpret_cast<float4*>(args.gdn_compact_delta + off) = delta;
                }
            }
            if (vg == 0u) {
                if (tid == 0u && args.gdn_compact_a != nullptr) {
                    const uint64_t aoff =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_a_layer_stride +
                        static_cast<uint64_t>(m) * gdn_val_heads + v_head;
                    args.gdn_compact_a[aoff] = d_t;
                }
                if (tid < 128u && args.gdn_compact_k != nullptr) {
                    const uint64_t koff =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_k_layer_stride +
                        static_cast<uint64_t>(m) * (gdn_val_heads * 128u) +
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
            lds_barrier();
        }
        if (args.gdn_defer_state_store == 0u) {
#pragma unroll
            for (uint32_t r = 0u; r < kReps; ++r) {
                const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                    state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const uint32_t total_g = m_count * gdn_val_heads;
    const uint32_t warp_g = tid >> 5u;
    const uint32_t lane_g = tid & 31u;
    for (uint32_t g_cta = cta * 8u + warp_g; g_cta < total_g; g_cta += kGrid * 8u) {
        const uint32_t m = g_cta >> (is_tp2 ? 4u : 5u);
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

__device__ __forceinline__ void top8_select_one_warp(
    const Qwen4_35bMegakernelArgs& args,
    const float* router_logits,
    int32_t* sel_expert,
    float* sel_weight,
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
    if (non_finite != 0u && lane == 0u && args.error_word != nullptr) {
        atomicCAS(args.error_word,
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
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
        for (uint32_t i = 0u; i < 8u; ++i)
            if (static_cast<int32_t>(lane + i * 32u) == li) v[i] = -1.0f;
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

__device__ __forceinline__ void bf16_linear_all_ctas_m_sub8(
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
    for (uint32_t r = global_warp; r < n; r += kGrid * 8u) {
        const bf16_t* wrow = is_i8 ? nullptr : (wmat + static_cast<uint64_t>(r) * k);
        const uint8_t* wc_row = is_i8 ? (wc_mat + static_cast<uint64_t>(r) * k) : nullptr;
        const __half* ws_row = is_i8 ? (ws_mat + static_cast<uint64_t>(r) * scale_stride) : nullptr;
#pragma clang loop unroll(disable)
        for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
            float am = 0.0f;
            const bf16_t* xin = in_base + m_i * in_m_stride;
#pragma clang loop unroll(disable)
            for (uint32_t c = lane * 8u; c < k; c += 256u) {
                if (is_i8) {
                    const uint2 wi = *reinterpret_cast<const uint2*>(wc_row + c);
                    const float sw = __half2float(ws_row[c >> 5u]);
                    const short8_t xv = *reinterpret_cast<const short8_t*>(xin + c);
                    float local_sum = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        local_sum += static_cast<float>(static_cast<int8_t>((wi.x >> (j * 8u)) & 0xFFu)) *
                                     bf16_short(xv[j]);
                        local_sum += static_cast<float>(static_cast<int8_t>((wi.y >> (j * 8u)) & 0xFFu)) *
                                     bf16_short(xv[j + 4u]);
                    }
                    am += local_sum * sw;
                } else if (c + 8u <= k) {
                    const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                    const short8_t xv = *reinterpret_cast<const short8_t*>(xin + c);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) am += bf16_short(wv[j]) * bf16_short(xv[j]);
                } else {
                    for (uint32_t j = 0u; c + j < k; ++j) am += bf16_ptr(wrow + c + j) * bf16_ptr(xin + c + j);
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
            if (lane == 0u) out_base[m_i * out_m_stride + r] = to_bf16(am);
        }
    }
}

__device__ __forceinline__ void bf16_linear_all_ctas_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    uint32_t in_m_stride,
    bf16_t* out_base,
    uint32_t out_m_stride,
    uint32_t m_count,
    uint32_t cta,
    uint32_t tid) {
    for (uint32_t m_off = 0u; m_off < m_count; m_off += 8u) {
        const uint32_t m_sub = (m_count - m_off) > 8u ? 8u : (m_count - m_off);
        bf16_linear_all_ctas_m_sub8(
            lw, in_base + m_off * in_m_stride, in_m_stride,
            out_base + m_off * out_m_stride, out_m_stride, m_sub, cta, tid);
    }
}

__device__ __forceinline__ void hc_down_fast_m(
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
    const uint32_t c0 = sp * 2048u + lane * 8u;
    ConstGlobalPtr<bf16_t> in_g = as_global(in_base);
    for (uint32_t rc = cta; rc < 128u; rc += kGrid) {
    const uint32_t r = rc * 2u + (warp >> 2u);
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
            const uint2 wa = load_nt_u2(wcodes + ca);
            const uint2 wb = load_nt_u2(wcodes + cb);
            const float sa = f16_bits_to_f32(wscales[ca >> 5u]);
            const float sb = f16_bits_to_f32(wscales[cb >> 5u]);
#if defined(SHELF_GPU_MCU_HSACO)
            float wfa[8], wfb[8];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                wfa[j] = static_cast<float>(static_cast<int8_t>((wa.x >> (j * 8u)) & 0xFFu));
                wfa[j + 4u] = static_cast<float>(static_cast<int8_t>((wa.y >> (j * 8u)) & 0xFFu));
                wfb[j] = static_cast<float>(static_cast<int8_t>((wb.x >> (j * 8u)) & 0xFFu));
                wfb[j + 4u] = static_cast<float>(static_cast<int8_t>((wb.y >> (j * 8u)) & 0xFFu));
            }
            auto acc_m = [&](uint32_t m_i, float& dst) {
                if (m_i < m_count) {
                    ConstGlobalPtr<bf16_t> in_m = in_g + m_i * kW;
                    const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + ca);
                    const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + cb);
                    float ama = 0.0f;
                    float amb = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        ama = __fmaf_rn(wfa[j], bf16_short(xa[j]), ama);
                        amb = __fmaf_rn(wfb[j], bf16_short(xb[j]), amb);
                    }
                    dst = __fmaf_rn(ama, sa, dst);
                    dst = __fmaf_rn(amb, sb, dst);
                }
            };
#else
            auto acc_m = [&](uint32_t m_i, float& dst) {
                if (m_i < m_count) {
                    ConstGlobalPtr<bf16_t> in_m = in_g + m_i * kW;
                    const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + ca);
                    const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + cb);
                    float ama = 0.0f;
                    float amb = 0.0f;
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
#endif
            acc_m(0u, a0);
            acc_m(1u, a1);
            acc_m(2u, a2);
            acc_m(3u, a3);
        }
    } else {
        ConstGlobalPtr<bf16_t> wrow = as_global(
            static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(r) * kW);
#pragma clang loop unroll(disable)
        for (uint32_t iter = 0u; iter < 4u; ++iter) {
            const uint32_t ca = c0 + iter * 512u;
            const uint32_t cb = ca + 256u;
            const short8_t wa = load_nt_s8(wrow + ca);
            const short8_t wb = load_nt_s8(wrow + cb);
            auto acc_m = [&](uint32_t m_i, float& dst) {
                if (m_i < m_count) {
                    ConstGlobalPtr<bf16_t> in_m = in_g + m_i * kW;
                    const short8_t xa = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + ca);
                    const short8_t xb = *reinterpret_cast<ConstGlobalPtr<short8_t>>(in_m + cb);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        dst += bf16_short(wa[j]) * bf16_short(xa[j]) +
                               bf16_short(wb[j]) * bf16_short(xb[j]);
                    }
                }
            };
            acc_m(0u, a0);
            acc_m(1u, a1);
            acc_m(2u, a2);
            acc_m(3u, a3);
        }
    }
    auto fin_m = [&](uint32_t m_i, float am) {
        if (m_i < m_count) {
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
            if (lane == 0u) s.red[warp] = am;
            lds_barrier();
            if (tid < 2u) {
                const float raw = __bfloat162float(__float2bfloat16(
                    s.red[tid * 4u + 0u] + s.red[tid * 4u + 1u] +
                    s.red[tid * 4u + 2u] + s.red[tid * 4u + 3u]));
                const float v = raw * (1.0f / static_cast<float>(kHc));
                out_base[m_i * 256u + rc * 2u + tid] = to_bf16(v / (1.0f + __expf(-v)));
            }
            lds_barrier();
        }
    };
    fin_m(0u, a0);
    fin_m(1u, a1);
    fin_m(2u, a2);
    fin_m(3u, a3);
    }
}

__device__ __forceinline__ short8_t load_bf16_wmma_frag(
    const bf16_t* row, uint32_t ks, uint32_t k_half) {
    const short4_t lo = *reinterpret_cast<const short4_t*>(row + ks + k_half * 4u);
    const short4_t hi = *reinterpret_cast<const short4_t*>(row + ks + 8u + k_half * 4u);
    short8_t v;
    v[0] = lo[0]; v[1] = lo[1]; v[2] = lo[2]; v[3] = lo[3];
    v[4] = hi[0]; v[5] = hi[1]; v[6] = hi[2]; v[7] = hi[3];
    return v;
}

__device__ __forceinline__ short8_t load_bf16_wmma_frag_g(
    ConstGlobalPtr<bf16_t> row, uint32_t ks, uint32_t k_half) {
    const short4_t lo = *reinterpret_cast<ConstGlobalPtr<short4_t>>(row + ks + k_half * 4u);
    const short4_t hi = *reinterpret_cast<ConstGlobalPtr<short4_t>>(row + ks + 8u + k_half * 4u);
    short8_t v;
    v[0] = lo[0]; v[1] = lo[1]; v[2] = lo[2]; v[3] = lo[3];
    v[4] = hi[0]; v[5] = hi[1]; v[6] = hi[2]; v[7] = hi[3];
    return v;
}

__device__ __forceinline__ short8_t load_i8_as_bf16_wmma_frag(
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

template <uint32_t kChunkTiles>
__device__ __forceinline__ void hc_down_wmma_m_impl(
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
    const uint32_t out_tile = cta >> 3u;
    const uint32_t cta_ks = cta & 7u;
    const uint32_t tile_row0 = out_tile * 16u;
    const uint32_t w_row_idx = tile_row0 + lane_low4;
    const bool is_i8 = uniform_bool(lw.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> wbf_tile = is_i8 ? nullptr : as_global(
        static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(tile_row0) * kW);
    ConstGlobalPtr<uint8_t> wc_tile = is_i8 ? as_global(
        static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(tile_row0) * kW) : nullptr;
    ConstGlobalPtr<uint16_t> ws_row = is_i8 ? as_global(
        static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(w_row_idx) * 256u) : nullptr;
    ConstGlobalPtr<bf16_t> in_g = as_global(in_base);
    const uint32_t num_tiles = (m_count + 15u) >> 4u;
    const uint32_t g0 = (cta_ks * 8u + warp) * 4u;
    bf16_t* w_lds = s.u.exl3.w_lds + warp * (16u * kWLdsStride);
    uint8_t* wc_lds = reinterpret_cast<uint8_t*>(s.u.exl3.w_lds) + warp * (16u * kWLdsStride);

#pragma clang loop unroll(disable)
    for (uint32_t t0 = 0u; t0 < num_tiles; t0 += kChunkTiles) {
        const uint32_t chunk_tiles = (num_tiles - t0) > kChunkTiles ? kChunkTiles : (num_tiles - t0);
        f32x8_t acc[kChunkTiles];
#pragma unroll
        for (uint32_t t = 0u; t < kChunkTiles; ++t) {
            acc[t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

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
                const short8_t aw0 = load_i8_as_bf16_wmma_frag(wl_row, 0u, k_half);
                const short8_t aw1 = load_i8_as_bf16_wmma_frag(wl_row, 16u, k_half);
                const float sw = f16_bits_to_f32(ws_row[g]);
#pragma unroll
                for (uint32_t t = 0u; t < kChunkTiles; ++t) {
                    if (kChunkTiles == 1u || t < chunk_tiles) {
                        const uint32_t m_idx = (t0 + t) * 16u + lane_low4;
                        const bool m_ok = (m_idx < m_count);
                        ConstGlobalPtr<bf16_t> xrow = in_g + static_cast<uint64_t>(m_ok ? m_idx : 0u) * kW;
                        const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                                  : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                                  : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                        ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) acc[t][j] += ga[j] * sw;
                    }
                }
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
                const short8_t aw0 = load_bf16_wmma_frag(wl_row, 0u, k_half);
                const short8_t aw1 = load_bf16_wmma_frag(wl_row, 16u, k_half);
#pragma unroll
                for (uint32_t t = 0u; t < kChunkTiles; ++t) {
                    if (kChunkTiles == 1u || t < chunk_tiles) {
                        const uint32_t m_idx = (t0 + t) * 16u + lane_low4;
                        const bool m_ok = (m_idx < m_count);
                        ConstGlobalPtr<bf16_t> xrow = in_g + static_cast<uint64_t>(m_ok ? m_idx : 0u) * kW;
                        const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                                  : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                                  : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aw0, bx0, acc[t]);
                        acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aw1, bx1, acc[t]);
                    }
                }
            }
        }

        lds_barrier();
#pragma unroll
        for (uint32_t t = 0u; t < kChunkTiles; ++t) {
            if (kChunkTiles == 1u || t < chunk_tiles) {
                float* lds = s.u.exl3.accum + warp * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) lds[j] = acc[t][j];
                lds_barrier();
                float sum = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s.u.exl3.accum[w * 256u + tid];
                yprime_split[((t0 + t) * 128u + out_tile * 8u + cta_ks) * 256u + tid] = sum;
                lds_barrier();
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
    if (cta < 16u * num_tiles) {
        const uint32_t t = cta >> 4u;
        const uint32_t ot = cta & 15u;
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

__device__ __forceinline__ void hc_down_wmma_m(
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
    if (m_count <= 16u) {
        hc_down_wmma_m_impl<1u>(lw, in_base, out_base, yprime_split, m_count, ctrl, next_epoch, s, cta, tid);
    } else {
        hc_down_wmma_m_impl<3u>(lw, in_base, out_base, yprime_split, m_count, ctrl, next_epoch, s, cta, tid);
    }
}

template <uint32_t kChunkTiles>
__device__ __forceinline__ void hc_up_mix_wmma_m_impl(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const bf16_t* normed,
    const float* q_scales,
    bf16_t* inject_out,
    bf16_t* mixed_out,
    bool with_inject,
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
    const uint32_t i_base = cta * 16u;
    const uint32_t tile_row0 = h * kH + i_base;
    const uint32_t w_row_idx = tile_row0 + lane_low4;
    const bool is_i8 = uniform_bool(up_w.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> wbf_tile = is_i8 ? nullptr : as_global(
        static_cast<const bf16_t*>(up_w.payload.bf16.data) + static_cast<uint64_t>(tile_row0) * 256u);
    ConstGlobalPtr<uint8_t> wc_tile = is_i8 ? as_global(
        static_cast<const uint8_t*>(up_w.payload.block.codes) + static_cast<uint64_t>(tile_row0) * 256u) : nullptr;
    ConstGlobalPtr<uint16_t> ws_row = is_i8 ? as_global(
        static_cast<const uint16_t*>(up_w.payload.block.scales) + static_cast<uint64_t>(w_row_idx) * 8u) : nullptr;
    ConstGlobalPtr<bf16_t> hcl_g = as_global(hc_low);
    const uint32_t num_tiles = (m_count + 15u) >> 4u;
    const uint32_t g0 = k_sp * 4u;
    bf16_t* w_lds = s.u.exl3.w_lds + warp * (16u * kWLdsStride);
    uint8_t* wc_lds = reinterpret_cast<uint8_t*>(s.u.exl3.w_lds) + warp * (16u * kWLdsStride);

#pragma clang loop unroll(disable)
    for (uint32_t t0 = 0u; t0 < num_tiles; t0 += kChunkTiles) {
        const uint32_t chunk_tiles = (num_tiles - t0) > kChunkTiles ? kChunkTiles : (num_tiles - t0);
        f32x8_t acc[kChunkTiles];
#pragma unroll
        for (uint32_t t = 0u; t < kChunkTiles; ++t) {
            acc[t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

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
                const short8_t aw0 = load_i8_as_bf16_wmma_frag(wl_row, 0u, k_half);
                const short8_t aw1 = load_i8_as_bf16_wmma_frag(wl_row, 16u, k_half);
                const float sw = f16_bits_to_f32(ws_row[g]);
#pragma unroll
                for (uint32_t t = 0u; t < kChunkTiles; ++t) {
                    if (kChunkTiles == 1u || t < chunk_tiles) {
                        const uint32_t m_idx = (t0 + t) * 16u + lane_low4;
                        const bool m_ok = (m_idx < m_count);
                        ConstGlobalPtr<bf16_t> xrow = hcl_g + static_cast<uint64_t>(m_ok ? m_idx : 0u) * 256u;
                        const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                                  : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                                  : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                        ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) acc[t][j] += ga[j] * sw;
                    }
                }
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
                const short8_t aw0 = load_bf16_wmma_frag(wl_row, 0u, k_half);
                const short8_t aw1 = load_bf16_wmma_frag(wl_row, 16u, k_half);
#pragma unroll
                for (uint32_t t = 0u; t < kChunkTiles; ++t) {
                    if (kChunkTiles == 1u || t < chunk_tiles) {
                        const uint32_t m_idx = (t0 + t) * 16u + lane_low4;
                        const bool m_ok = (m_idx < m_count);
                        ConstGlobalPtr<bf16_t> xrow = hcl_g + static_cast<uint64_t>(m_ok ? m_idx : 0u) * 256u;
                        const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                                  : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                                  : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aw0, bx0, acc[t]);
                        acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aw1, bx1, acc[t]);
                    }
                }
            }
        }

        lds_barrier();
#pragma unroll
        for (uint32_t t = 0u; t < kChunkTiles; ++t) {
            if (kChunkTiles == 1u || t < chunk_tiles) {
                const uint32_t m0 = (t0 + t) * 16u;
                const uint32_t tile_m = (m_count - m0) > 16u ? 16u : (m_count - m0);
                float* lds = s.u.exl3.accum + warp * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) lds[j] = acc[t][j];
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
    }
    if (with_inject && cta < m_count) {
        hc_inject_finish_warp_m(q_scales, inject_out, cta, tid);
    }
}

__device__ __forceinline__ void hc_up_mix_wmma_m(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const bf16_t* normed,
    const float* q_scales,
    bf16_t* inject_out,
    bf16_t* mixed_out,
    bool with_inject,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (m_count <= 16u) {
        hc_up_mix_wmma_m_impl<1u>(up_w, hc_low, normed, q_scales, inject_out, mixed_out,
                                  with_inject, m_count, s, cta, tid);
    } else {
        hc_up_mix_wmma_m_impl<3u>(up_w, hc_low, normed, q_scales, inject_out, mixed_out,
                                  with_inject, m_count, s, cta, tid);
    }
}

__device__ __forceinline__ void hc_up_mix_fast_m(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const bf16_t* normed,
    const float* q_scales,
    bf16_t* inject_out,
    bf16_t* mixed_out,
    bool with_inject,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    short* hcl_lds = reinterpret_cast<short*>(s.u.exl3.accum);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t global_warp = cta * 8u + warp;
    const bool is_i8 = uniform_bool(up_w.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> wbf_base = is_i8 ? nullptr : as_global(
        static_cast<const bf16_t*>(up_w.payload.bf16.data) + lane * 8u);
    ConstGlobalPtr<uint8_t> wcodes_base = is_i8 ? as_global(
        static_cast<const uint8_t*>(up_w.payload.block.codes) + lane * 8u) : nullptr;
    ConstGlobalPtr<uint16_t> wscales_base = is_i8 ? as_global(
        static_cast<const uint16_t*>(up_w.payload.block.scales) + (lane >> 2u)) : nullptr;
    for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
        hcl_lds[m_i * 256u + tid] = static_cast<short>(hc_low[m_i * 256u + tid].data);
    }
    lds_barrier();
    const short8_t xv0 = *reinterpret_cast<const short8_t*>(hcl_lds + 0u * 256u + lane * 8u);
    const short8_t xv1 = (m_count > 1u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 1u * 256u + lane * 8u) : xv0;
    const short8_t xv2 = (m_count > 2u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 2u * 256u + lane * 8u) : xv0;
    const short8_t xv3 = (m_count > 3u) ? *reinterpret_cast<const short8_t*>(hcl_lds + 3u * 256u + lane * 8u) : xv0;
    for (uint32_t i = global_warp; i < kH; i += kGrid * 8u) {
        float mix0 = 0.0f, mix1 = 0.0f, mix2 = 0.0f, mix3 = 0.0f;
        if (is_i8) {
            const uint2 wi0 = load_nt_u2(
                wcodes_base + static_cast<uint64_t>(0u * kH + i) * 256u);
            const uint2 wi1 = load_nt_u2(
                wcodes_base + static_cast<uint64_t>(1u * kH + i) * 256u);
            const uint2 wi2 = load_nt_u2(
                wcodes_base + static_cast<uint64_t>(2u * kH + i) * 256u);
            const uint2 wi3 = load_nt_u2(
                wcodes_base + static_cast<uint64_t>(3u * kH + i) * 256u);
            const float sw0 = f16_bits_to_f32(wscales_base[static_cast<uint64_t>(0u * kH + i) * 8u]);
            const float sw1 = f16_bits_to_f32(wscales_base[static_cast<uint64_t>(1u * kH + i) * 8u]);
            const float sw2 = f16_bits_to_f32(wscales_base[static_cast<uint64_t>(2u * kH + i) * 8u]);
            const float sw3 = f16_bits_to_f32(wscales_base[static_cast<uint64_t>(3u * kH + i) * 8u]);
            const uint2 wis[4] = {wi0, wi1, wi2, wi3};
            const float sws[4] = {sw0, sw1, sw2, sw3};
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint32_t r = h * kH + i;
#if defined(SHELF_GPU_MCU_HSACO)
                float wf[8];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    wf[j] = static_cast<float>(static_cast<int8_t>((wis[h].x >> (j * 8u)) & 0xFFu));
                    wf[j + 4u] = static_cast<float>(static_cast<int8_t>((wis[h].y >> (j * 8u)) & 0xFFu));
                }
                auto dot_i8 = [&](const short8_t& xv) -> float {
                    float am = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        am = __fmaf_rn(wf[j], bf16_short(xv[j]), am);
                    }
                    return am * sws[h];
                };
#else
                auto dot_i8 = [&](const short8_t& xv) -> float {
                    float am = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        am += static_cast<float>(static_cast<int8_t>((wis[h].x >> (j * 8u)) & 0xFFu)) * bf16_short(xv[j]);
                        am += static_cast<float>(static_cast<int8_t>((wis[h].y >> (j * 8u)) & 0xFFu)) * bf16_short(xv[j + 4u]);
                    }
                    return am * sws[h];
                };
#endif
                auto fin_up = [&](uint32_t m_i, float am, float& mix_acc) {
                    if (m_i < m_count) {
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                        if (lane == 0u) {
                            const bf16_t up_bf = to_bf16(am);
                            const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                            mix_acc += g * bf16_ptr(normed + m_i * kW + r);
                        }
                    }
                };
                fin_up(0u, dot_i8(xv0), mix0);
                fin_up(1u, m_count > 1u ? dot_i8(xv1) : 0.0f, mix1);
                fin_up(2u, m_count > 2u ? dot_i8(xv2) : 0.0f, mix2);
                fin_up(3u, m_count > 3u ? dot_i8(xv3) : 0.0f, mix3);
            }
        } else {
            const short8_t wv0 = load_nt_s8(
                wbf_base + static_cast<uint64_t>(0u * kH + i) * 256u);
            const short8_t wv1 = load_nt_s8(
                wbf_base + static_cast<uint64_t>(1u * kH + i) * 256u);
            const short8_t wv2 = load_nt_s8(
                wbf_base + static_cast<uint64_t>(2u * kH + i) * 256u);
            const short8_t wv3 = load_nt_s8(
                wbf_base + static_cast<uint64_t>(3u * kH + i) * 256u);
            const short8_t wvs[4] = {wv0, wv1, wv2, wv3};
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint32_t r = h * kH + i;
                auto dot_bf = [&](const short8_t& xv) -> float {
                    float am = 0.0f;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        am += bf16_short(wvs[h][j]) * bf16_short(xv[j]);
                    return am;
                };
                auto fin_up = [&](uint32_t m_i, float am, float& mix_acc) {
                    if (m_i < m_count) {
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                        if (lane == 0u) {
                            const bf16_t up_bf = to_bf16(am);
                            const float g = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                            mix_acc += g * bf16_ptr(normed + m_i * kW + r);
                        }
                    }
                };
                fin_up(0u, dot_bf(xv0), mix0);
                fin_up(1u, m_count > 1u ? dot_bf(xv1) : 0.0f, mix1);
                fin_up(2u, m_count > 2u ? dot_bf(xv2) : 0.0f, mix2);
                fin_up(3u, m_count > 3u ? dot_bf(xv3) : 0.0f, mix3);
            }
        }
        if (lane == 0u) {
            mixed_out[0u * kH + i] = to_bf16(mix0 / static_cast<float>(kHc));
            if (m_count > 1u) mixed_out[1u * kH + i] = to_bf16(mix1 / static_cast<float>(kHc));
            if (m_count > 2u) mixed_out[2u * kH + i] = to_bf16(mix2 / static_cast<float>(kHc));
            if (m_count > 3u) mixed_out[3u * kH + i] = to_bf16(mix3 / static_cast<float>(kHc));
        }
    }
    lds_barrier();
    if (with_inject && cta < m_count) {
        hc_inject_finish_warp_m(q_scales, inject_out, cta, tid);
    }
}

__device__ __forceinline__ uint32_t scalar_live_u32(uint32_t v) {
    asm volatile("" : "+v"(v));
    return __builtin_amdgcn_readfirstlane(v);
}
__device__ __forceinline__ uint32_t vector_live_u32(uint32_t v) {
    asm volatile("" : "+v"(v));
    return v;
}

template <KVCacheDType kKvDType, uint32_t kTpSize, bool kEp2 = false>
__device__ __forceinline__ void qwen4_35b_verify_megakernel_body(
    Qwen4_35bMegakernelArgs in_args) {
    const uint32_t tid = threadIdx.x;
    constexpr bool kIsTp2 = (kTpSize == 2u);
    constexpr uint32_t kGdnValHeads = kIsTp2 ? 16u : kQwen4_35bGdnValHeads;
    constexpr uint32_t kGdnKeyHeads = kIsTp2 ? 8u : kQwen4_35bGdnKeyHeads;
    constexpr uint32_t kQsaQHeads = kIsTp2 ? 8u : kQwen4_35bQHeads;
    constexpr uint32_t kQsaKvHeads = kIsTp2 ? 1u : 2u;
    constexpr uint32_t kMoeInter = (kIsTp2 && !kEp2) ? 256u : kQwen4_35bMoeInter;
    constexpr uint32_t kMoeNb = kMoeInter >> 7u;
    constexpr uint32_t kP1TaskShift = (kMoeNb == 2u) ? 2u : 3u;
    constexpr uint32_t kP2ChunkShift = (kMoeNb == 2u) ? 1u : 2u;
    __shared__ Qwen4VerifySharedMem s;
    static_assert(sizeof(Qwen4_35bMegakernelArgs) % 4u == 0u, "args size multiple of 4");
    static_assert(sizeof(Qwen4_35bLayerDesc) % 4u == 0u, "ld size multiple of 4");
    static_assert(sizeof(Qwen4_35bLayerDesc) <= kThreads * 4u, "ld fits one warp copy pass");
    if (tid == 0u) {
        *reinterpret_cast<Qwen4_35bMegakernelArgs*>(s.args_buf) = in_args;
        s.base_epoch = __scoped_atomic_load_n(&in_args.ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        s.cta_lds = blockIdx.x;
        s.tp_seq = (kTpSize > 1u && in_args.fg_my_flags != nullptr)
            ? tp_ld32_sys(&in_args.fg_my_flags[4u])
            : 0u;
    }
    lds_barrier();

    const Qwen4_35bMegakernelArgs& args =
        *reinterpret_cast<const Qwen4_35bMegakernelArgs*>(s.args_buf);
    const Qwen4_35bLayerDesc& ld =
        *reinterpret_cast<const Qwen4_35bLayerDesc*>(s.ld_buf);
    const uint32_t m_count = args.rows;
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
        const auto& ew = args.weights[args.w_embed];
        const bool is_int8_w32 = (ew.format == kEncInt8W32);
        const bool has_table = is_int8_w32
            ? (ew.payload.block.codes != nullptr && ew.payload.block.scales != nullptr)
            : (ew.format == kEncBf16 && ew.payload.bf16.data != nullptr);
        bool all_valid = has_table && m_count >= 2u && m_count <= kQwen4_35bVerifyMaxM;
        if (all_valid) {
            for (uint32_t m = 0u; m < m_count; ++m) {
                const int32_t tok = args.token_ids[m];
                if (tok < 0 || static_cast<uint32_t>(tok) >= ew.rows) {
                    all_valid = false;
                    break;
                }
            }
        }
        if (!all_valid) {
            if constexpr (kTpSize > 1u) {
                if (blockIdx.x == 0u && tid == 0u && args.fg_aborted) {
                    tp_st32_sys(args.fg_aborted, 1u);
                    tp_wait_stores();
                }
            }
            if (blockIdx.x == 0u && tid == 0u && args.error_word != nullptr) {
                atomicCAS(args.error_word,
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                          static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
            }
            if (args.final_hidden_out != nullptr) {
                const uint32_t total = 8u * m_count;
                for (uint32_t b = blockIdx.x; b < total; b += kGrid) {
                    args.final_hidden_out[b * kThreads + tid] = bf16_t{0};
                }
            }
            if (args.wide_hidden_out != nullptr) {
                const uint32_t total = 32u * m_count;
                for (uint32_t b = blockIdx.x; b < total; b += kGrid) {
                    args.wide_hidden_out[b * kThreads + tid] = bf16_t{0};
                }
            }
            for (uint32_t t = 0u; t < kQwen4_35bMaxTaps; ++t) {
                if (args.tap_outputs[t] != nullptr) {
                    const uint32_t total = 8u * m_count;
                    for (uint32_t b = blockIdx.x; b < total; b += kGrid) {
                        args.tap_outputs[t][b * kThreads + tid] = bf16_t{0};
                    }
                }
            }
            return;
        }
        for (uint32_t eb = blockIdx.x; eb < 8u * m_count; eb += kGrid) {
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
            const uint32_t rope_pos_m = args.rope_positions != nullptr ? args.rope_positions[m] : pos_m;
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
    grid_barrier(args.ctrl, s.base_epoch, tid);

    uint32_t h_cur_off = kQwen4_35bVerifyOffHyperA;
    uint32_t h_nxt_off = kQwen4_35bVerifyOffHyperB;
    bool skip_next_hc_rmsnorm = false;
    constexpr uint32_t kExtPleIn = 0xFFFFFFFEu;
    constexpr uint32_t kExtFinalOut = 0xFFFFFFFDu;

    for (uint32_t li = 0u; li <= args.layer_count; ++li) {
        const bool is_final_mixer = (li == args.layer_count);
        const uint32_t layer_tid = kKvDType == KVCacheDType::ROTG4 && kTpSize == 1u ? vector_live_u32(tid) : tid;
        if (layer_tid < sizeof(Qwen4_35bLayerDesc) / 4u) {
            const uint32_t* src_ld = reinterpret_cast<const uint32_t*>(
                args.layers + (is_final_mixer ? 0u : li));
            reinterpret_cast<uint32_t*>(s.ld_buf)[layer_tid] = src_ld[layer_tid];
        }
        if (tid == 0u) {
            s.cta_lds = blockIdx.x;
            s.fused_o_proj_splits = 0u;
            s.fused_o_proj_w = runtime::kNoWeight;
        }
        lds_barrier();
        uint32_t pc = is_final_mixer ? 11u : (ld.has_ple != 0u && args.ple_external != nullptr ? 0u : 3u);
        bool skip_hc_mix = false;
        bool skip_mlp_rmsnorm = false;

        for (;;) {
            const uint32_t cta = scalar_live_u32(s.cta_lds);
            const uint32_t m_p = scalar_live_u32(m_count);
            const uint32_t p_tid = vector_live_u32(tid);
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
                    run_ple_tail_verify(
                        args, ld, sc_bf16(h_cur_off), sc_bf16(h_nxt_off),
                        m_p, s.base_epoch, s, cta, p_tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    pc = 3u;
                    continue;
                case 3u: {
                    if (!skip_next_hc_rmsnorm) {
                        rmsnorm_strided_groups_m(
                            sc_bf16(h_cur_off), kW,
                            static_cast<const bf16_t*>(args.params[ld.p_attn_hc_norm].device_ptr),
                            sc_bf16(kQwen4_35bVerifyOffNormed), kW,
                            m_p, kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, p_tid);
                    }
                    skip_next_hc_rmsnorm = false;
                    hc_inject_partials_m(
                        args.weights[ld.w_attn_hc_inject], sc_bf16(kQwen4_35bVerifyOffNormed),
                        sc_qs(), m_p, s, cta, p_tid);
                    pq_count = (!is_hc_fast_enc(args.weights[ld.w_attn_hc_down].format)) ? (64u * m_p) : 0u;
                    w_idx = ld.w_attn_hc_down;
                    lin_in_off = kQwen4_35bVerifyOffNormed;
                    lin_out_off = kQwen4_35bVerifyOffHcLow;
                    lin_in_m_stride = kW;
                    lin_out_m_stride = 256u;
                    gemm_mode = kGemmLinear;
                    break;
                }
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
                        const bool inject_from_scales =
                            is_hc_fast_enc(args.weights[ld.w_attn_hc_down].format) &&
                            args.weights[ld.w_attn_hc_down].rows == 256u &&
                            args.weights[ld.w_attn_hc_down].cols == 8192u &&
                            is_hc_fast_enc(args.weights[ld.w_attn_hc_up].format);
                        hc_mix_reduce_m(
                            inject_from_scales, sc_qs(), sc_bf16(kQwen4_35bVerifyOffInject),
                            sc_bf16(kQwen4_35bVerifyOffHcUp), sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_bf16(kQwen4_35bVerifyOffMixed), m_p,
                            args.ctrl, s.base_epoch, cta, p_tid);
                    }
                    skip_hc_mix = false;
                    const bf16_t* mixed = sc_bf16(kQwen4_35bVerifyOffMixed);
                    lin_in_off = kQwen4_35bVerifyOffMixed;
                    lin_in_m_stride = kH;
                    if (ld.is_gdn) {
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        constexpr uint32_t gdn_vh = kGdnValHeads;
                        if (cta >= 4u && cta < 4u + 2u * gdn_vh) {
                            const uint32_t idx_ab = cta - 4u;
                            const bool is_a = (idx_ab >= gdn_vh);
                            const uint32_t row = is_a ? (idx_ab - gdn_vh) : idx_ab;
                            const auto& abw = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
                            ConstGlobalPtr<bf16_t> wrow = as_global(
                                static_cast<const bf16_t*>(abw.payload.bf16.data) +
                                static_cast<uint64_t>(row) * kH);
                            ConstGlobalPtr<bf16_t> mx = as_global(mixed);
                            const uint32_t c = warp * 256u + lane * 8u;
                            const short8_t wv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(wrow + c);
                            for (uint32_t m_off = 0u; m_off < m_p; m_off += 8u) {
                                const uint32_t m_sub = (m_p - m_off) > 8u ? 8u : (m_p - m_off);
                                float acc[8]{};
                                for (uint32_t m = 0u; m < m_sub; ++m) {
                                    const short8_t xv =
                                        *reinterpret_cast<ConstGlobalPtr<short8_t>>(mx + (m_off + m) * kH + c);
                                    float am = 0.0f;
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j)
                                        am += bf16_short(wv[j]) * bf16_short(xv[j]);
                                    acc[m] = am;
                                }
                                for (uint32_t m = 0u; m < m_sub; ++m) {
                                    float am = acc[m];
#pragma unroll
                                    for (uint32_t off = 16u; off > 0u; off >>= 1u) am += __shfl_down(am, off, 32);
                                    if (lane == 0u) s.red[warp] = am;
                                    lds_barrier();
                                    if (warp == 0u) {
                                        float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                                        for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                                        if (lane == 0u) {
                                            bf16_t* ab_dst = reinterpret_cast<bf16_t*>(
                                                args.scratch + kQwen4_35bVerifyOffUnion +
                                                (m_off + m) * kQwen4_35bVerifyGdnTokStride +
                                                kQwen4_35bVerifyGdnOffAB) +
                                                (is_a ? gdn_vh : 0u);
                                            ab_dst[row] = to_bf16(bsum);
                                        }
                                    }
                                    lds_barrier();
                                }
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
                    if constexpr (kTpSize == 2u) {
                        if (cta == 0u && p_tid == 0u) tp_ar_link_wake(args, s.tp_seq);
                    }
                    if (ld.is_gdn) {
                        run_gdn_core_verify<kTpSize>(args, ld, m_p, s.base_epoch, s, cta, p_tid);
                        w_idx = ld.w_attn4;
                        lin_in_off = kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffGated;
                        lin_in_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                    } else {
                        const uint32_t run_count = args.verify_ctrl->run_count;
                        const bool has_far_lru =
                            (kKvDType != KVCacheDType::BF16) &&
                            (args.far_lru.num_sets != 0u) &&
                            (args.k_rotg4_host_pool != nullptr);
                        if (run_count == m_p || !has_far_lru) {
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
                                const uint32_t qsa_mode = (run_count == m_p)
                                    ? 0u : (m0 == 0u ? 1u : 2u);
                                run_qsa_core_batch<kKvDType, kTpSize>(
                                    args, ld, s, s.base_epoch, scalar_live_u32(cta), vector_live_u32(p_tid),
                                    batch_n, active_lo, active_hi, qsa_mode);
                            }
                        } else {
                            uint32_t max_len = 0u;
                            for (uint32_t r_idx = 0u; r_idx < run_count; ++r_idx) {
                                if (args.verify_ctrl->run_len[r_idx] > max_len)
                                    max_len = args.verify_ctrl->run_len[r_idx];
                            }
                            for (uint32_t k_i = 0u; k_i < max_len; ++k_i) {
                                uint64_t active_lo = 0ull;
                                uint64_t active_hi = 0ull;
                                uint32_t batch_n = 0u;
                                for (uint32_t r_idx = 0u; r_idx < run_count; ++r_idx) {
                                    if (k_i < args.verify_ctrl->run_len[r_idx]) {
                                        const uint64_t mv =
                                            static_cast<uint64_t>(args.verify_ctrl->run_begin[r_idx] + k_i);
                                        if (batch_n < 8u) active_lo |= mv << (batch_n * 8u);
                                        else active_hi |= mv << ((batch_n - 8u) * 8u);
                                        ++batch_n;
                                        if (batch_n == kQwen4_35bVerifyQsaTileM) {
                                            run_qsa_core_batch<kKvDType, kTpSize>(
                                                args, ld, s, s.base_epoch, scalar_live_u32(cta),
                                                vector_live_u32(p_tid), batch_n, active_lo, active_hi);
                                            active_lo = 0ull;
                                            active_hi = 0ull;
                                            batch_n = 0u;
                                        }
                                    }
                                }
                                if (batch_n > 0u) {
                                    run_qsa_core_batch<kKvDType, kTpSize>(
                                        args, ld, s, s.base_epoch, scalar_live_u32(cta),
                                        vector_live_u32(p_tid), batch_n, active_lo, active_hi);
                                }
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
                    if constexpr (kTpSize > 1u) {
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
                            for (uint32_t tile = cta; tile < total_tiles; tile += kGrid) {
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
                    for (uint32_t idx = cta; idx < m_p * kHc; idx += kGrid) {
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
                        if constexpr (kTpSize == 1u) {
                            if (s.fused_o_proj_splits > 1u) {
                                const uint32_t warp = p_tid >> 5u;
                                const uint32_t lane = p_tid & 31u;
                                const uint32_t c0 = warp * 128u + lane * 4u;
                                const uint32_t c1 = c0 + kH / 2u;
                                const float* yps = ar_f32_10 + static_cast<size_t>(m) * 16384u;
                                float4 s0{0.0f, 0.0f, 0.0f, 0.0f};
                                float4 s1{0.0f, 0.0f, 0.0f, 0.0f};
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
                                const float sub0_f[4] = {
                                    bf16_ptr(&sub0_b[0]), bf16_ptr(&sub0_b[1]),
                                    bf16_ptr(&sub0_b[2]), bf16_ptr(&sub0_b[3]),
                                };
                                const float sub1_f[4] = {
                                    bf16_ptr(&sub1_b[0]), bf16_ptr(&sub1_b[1]),
                                    bf16_ptr(&sub1_b[2]), bf16_ptr(&sub1_b[3]),
                                };
                                const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + c0);
                                const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + c1);
                                const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + c0);
                                const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + c1);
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
                                *reinterpret_cast<short4_t*>(nxt + c0) = n0;
                                *reinterpret_cast<short4_t*>(nxt + c1) = n1;
                                rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, c0, c1, args.eps, s, p_tid);
                                lds_barrier();
                                continue;
                            }
                        }
                        const uint32_t b0 = p_tid * 4u;
                        const uint32_t b1 = b0 + kThreads * 4u;
                        const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
                        const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
                        float sub0_f[4], sub1_f[4];
                        if constexpr (kTpSize > 1u) {
                            const float4 sf0 = *reinterpret_cast<const float4*>(ar_f32_10 + m * kH + b0);
                            const float4 sf1 = *reinterpret_cast<const float4*>(ar_f32_10 + m * kH + b1);
                            sub0_f[0] = sf0.x; sub0_f[1] = sf0.y; sub0_f[2] = sf0.z; sub0_f[3] = sf0.w;
                            sub1_f[0] = sf1.x; sub1_f[1] = sf1.y; sub1_f[2] = sf1.z; sub1_f[3] = sf1.w;
                        } else {
                            const short4_t sub0 = *reinterpret_cast<const short4_t*>(sublayer + b0);
                            const short4_t sub1 = *reinterpret_cast<const short4_t*>(sublayer + b1);
#pragma unroll
                            for (uint32_t j = 0u; j < 4u; ++j) {
                                sub0_f[j] = bf16_short(sub0[j]);
                                sub1_f[j] = bf16_short(sub1[j]);
                            }
                        }
                        const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
                        const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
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
                        *reinterpret_cast<short4_t*>(nxt + b0) = n0;
                        *reinterpret_cast<short4_t*>(nxt + b1) = n1;
                        rmsnorm_2048_from_regs(xv0, xv1, wv0, wv1, normed, b0, b1, args.eps, s, p_tid);
                        lds_barrier();
                    }
                    if constexpr (kTpSize == 1u) {
                        if (p_tid == 0u) s.fused_o_proj_splits = 0u;
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    { uint32_t t = h_cur_off; h_cur_off = h_nxt_off; h_nxt_off = t; }
                    skip_mlp_rmsnorm = true;
                    pc = 11u;
                    continue;
                }
                case 11u: {
                    if (is_final_mixer && args.wide_hidden_out != nullptr &&
                        !skip_next_hc_rmsnorm) {
                        for (uint32_t cb = cta; cb < 32u * m_p; cb += kGrid) {
                            args.wide_hidden_out[cb * kThreads + p_tid] =
                                sc_bf16(h_cur_off)[cb * kThreads + p_tid];
                        }
                    }
                    const uint32_t pn = is_final_mixer ? args.p_mixer_norm : ld.p_mlp_hc_norm;
                    if (!skip_mlp_rmsnorm && !skip_next_hc_rmsnorm) {
                        rmsnorm_strided_groups_m(
                            sc_bf16(h_cur_off), kW,
                            static_cast<const bf16_t*>(args.params[pn].device_ptr),
                            sc_bf16(kQwen4_35bVerifyOffNormed), kW,
                            m_p, kHc, kH, args.eps, args.ctrl, s.base_epoch, s, cta, p_tid);
                    }
                    skip_mlp_rmsnorm = false;
                    skip_next_hc_rmsnorm = false;
                    const uint32_t w_dn = is_final_mixer ? args.w_mixer_down : ld.w_mlp_hc_down;
                    if (!is_final_mixer) {
                        hc_inject_partials_m(
                            args.weights[ld.w_mlp_hc_inject], sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_qs(), m_p, s, cta, p_tid);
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
                        const bool inject_from_scales =
                            !is_final_mixer &&
                            is_hc_fast_enc(args.weights[ld.w_mlp_hc_down].format) &&
                            args.weights[ld.w_mlp_hc_down].rows == 256u &&
                            args.weights[ld.w_mlp_hc_down].cols == 8192u &&
                            is_hc_fast_enc(args.weights[ld.w_mlp_hc_up].format);
                        hc_mix_reduce_m(
                            inject_from_scales, sc_qs(), sc_bf16(kQwen4_35bVerifyOffInject),
                            sc_bf16(kQwen4_35bVerifyOffHcUp), sc_bf16(kQwen4_35bVerifyOffNormed),
                            is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bVerifyOffMixed),
                            m_p, args.ctrl, s.base_epoch, cta, p_tid);
                    }
                    skip_hc_mix = false;
                    if (is_final_mixer) {
                        pc = 99u;
                        break;
                    }
                    const bf16_t* post_norm = sc_bf16(kQwen4_35bVerifyOffMixed);
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
    const bf16_t* wr_base =
        static_cast<const bf16_t*>(args.weights[ld.w_router].payload.bf16.data);
    if (cta < 64u) {
        if (m_p > 4u) {
            const uint32_t num_m_tiles = (m_p + 15u) >> 4u;
            if (cta < 16u * num_m_tiles) {
                const uint32_t m_tile = cta >> 4u;
                const uint32_t out_tile = cta & 15u;
                const uint32_t m0 = m_tile * 16u;
                const uint32_t tile_m = (m_p - m0) > 16u ? 16u : (m_p - m0);
                const uint32_t lane_low4 = lane & 15u;
                const uint32_t k_half = lane >> 4u;
                const bf16_t* wrow = wr_base + static_cast<uint64_t>(out_tile * 16u + lane_low4) * kH;
                const bool m_ok = (lane_low4 < tile_m);
                const bf16_t* xrow = post_norm + static_cast<uint64_t>(m0 + (m_ok ? lane_low4 : 0u)) * kH;
                f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint32_t kb0 = warp * 16u;
                for (uint32_t kb = kb0; kb < kb0 + 16u; ++kb) {
                    const uint32_t ks = kb * 16u;
                    const short8_t a = load_bf16_wmma_frag(wrow, ks, k_half);
                    const short8_t b = m_ok ? load_bf16_wmma_frag(xrow, ks, k_half)
                                            : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
                }
                float* lds = s.u.exl3.accum + warp * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) lds[j] = acc[j];
                lds_barrier();
                const uint32_t m = p_tid >> 4u;
                const uint32_t o_in = p_tid & 15u;
                if (m < tile_m) {
                    const uint32_t src_idx = (((o_in >> 3u) << 4u) | m) * 8u + (o_in & 7u);
                    float tot = 0.0f;
#pragma unroll
                    for (uint32_t w = 0u; w < 8u; ++w) tot += s.u.exl3.accum[w * 256u + src_idx];
                    args.verify_ctrl->router_logits[m0 + m][out_tile * 16u + o_in] = tot;
                }
            }
        } else {
            const uint32_t sub = warp >> 2u;
            const uint32_t sub_w = warp & 3u;
            for (uint32_t r_cta = cta; r_cta < 128u; r_cta += 64u) {
                const uint32_t e = r_cta * 2u + sub;
                const bf16_t* wr = wr_base + static_cast<uint64_t>(e) * kH;
                const uint32_t c0 = sub_w * 512u + lane * 8u;
                const uint32_t c1 = c0 + 256u;
                const short8_t wv0 = *reinterpret_cast<const short8_t*>(wr + c0);
                const short8_t wv1 = *reinterpret_cast<const short8_t*>(wr + c1);
                float acc[4]{0.f, 0.f, 0.f, 0.f};
                for (uint32_t m = 0u; m < m_p; ++m) {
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
                for (uint32_t m = 0u; m < m_p; ++m) {
                    float am = acc[m];
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u)
                        am += __shfl_down(am, off, 32);
                    if (lane == 0u) s.red[warp] = am;
                    lds_barrier();
                    if (p_tid < 2u) {
                        const uint32_t b = p_tid * 4u;
                        args.verify_ctrl->router_logits[m][r_cta * 2u + p_tid] =
                            s.red[b] + s.red[b + 1u] + s.red[b + 2u] + s.red[b + 3u];
                    }
                    lds_barrier();
                }
            }
        }
    } else if (cta < 80u && ld.w_shared_gate != runtime::kNoWeight) {
        const uint32_t m = (cta - 64u) * 4u + warp;
        if (warp < 4u && m < m_p) {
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
    } else if (cta >= 80u && ld.w_shared_gate_proj != runtime::kNoWeight) {
        for (uint32_t lc = cta - 80u; lc < m_p * 4u; lc += (kGrid - 80u)) {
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
                    grid_barrier_reset_queues(args.ctrl, s.base_epoch, p_tid);
                    gemm_mode = (ld.w_shared_gate_proj != runtime::kNoWeight) ? kGemmMoeSharedP1 : kGemmNone;
                    break;
                }
                case 14u: {
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    if (cta == 0u) {
                        for (uint32_t m = warp; m < m_p; m += 8u) {
                            top8_select_one_warp(
                                args, args.verify_ctrl->router_logits[m],
                                args.verify_ctrl->sel_expert[m],
                                args.verify_ctrl->sel_weight[m], lane);
                        }
                        uint32_t tid = p_tid;
                        asm volatile("" : "+v"(tid));
                        group_verify_routes<kEp2>(*args.verify_ctrl, s.u.routes, m_p,
                                                  args.expert_begin, args.local_experts, tid);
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
                                rotate_out_128_bf16_m(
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
                    for (uint32_t gw = cta * 8u + warp; gw < total_pq; gw += kGrid * 8u) {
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
                                const uint32_t raw_eid =
                                    static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][k_i]);
                                if constexpr (kEp2) {
                                    if (raw_eid < args.expert_begin ||
                                        raw_eid >= args.expert_begin + args.local_experts) {
                                        continue;
                                    }
                                }
                                const uint32_t exp_id = kEp2 ? (raw_eid - args.expert_begin) : raw_eid;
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
                                    suh, kc, lane, true,
                                    sc_qc() + gw * 32u, sc_qs() + gw);
                            }
                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    gemm_mode = kGemmMoeP1;
                    break;
                }
                case 15u: {
                    if constexpr (kTpSize == 2u) {
                        if (cta == 0u && p_tid == 0u) tp_ar_link_wake(args, s.tp_seq);
                    }
                    const uint32_t warp = p_tid >> 5u;
                    const uint32_t lane = p_tid & 31u;
                    if (args.weights[ld.w_down_experts].format != kEncBf16) {
                        constexpr uint32_t p2_chunks = kMoeNb;
                        constexpr uint32_t p2_shift = kP2ChunkShift;
                        const uint32_t total_p2_pq = m_p * kTopK * p2_chunks;
                        for (uint32_t gw = cta * 8u + warp; gw < total_p2_pq; gw += kGrid * 8u) {
                            const uint32_t pair_slot = gw >> p2_shift;
                            const uint32_t kc = gw & (p2_chunks - 1u);
                            const uint32_t m = pair_slot >> 3u;
                            const uint32_t k_i = pair_slot & 7u;
                            const uint32_t raw_eid =
                                static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][k_i]);
                            if constexpr (kEp2) {
                                if (raw_eid < args.expert_begin ||
                                    raw_eid >= args.expert_begin + args.local_experts) {
                                    continue;
                                }
                            }
                            const uint32_t exp_id = kEp2 ? (raw_eid - args.expert_begin) : raw_eid;
                            const auto& dw = args.weights[ld.w_down_experts];
                            const uint16_t* suh = reinterpret_cast<const uint16_t*>(
                                static_cast<const uint8_t*>(dw.payload.exl3.suh) +
                                static_cast<uint64_t>(exp_id) * dw.payload.exl3.suh_batch_stride_bytes);
                            quantize_128_chunk_suh(
                                sc_bf16(kQwen4_35bVerifyOffMoeRoutedGate) + pair_slot * kMoeInter,
                                sc_bf16(kQwen4_35bVerifyOffMoeRoutedUp) + pair_slot * kMoeInter,
                                suh, kc, lane, false,
                                sc_qc() + gw * 32u, sc_qs() + gw);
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
                    float* const ar_f32_16 =
                        reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffYprime);
                    if constexpr (kTpSize > 1u) {
                        const uint32_t seq = s.tp_seq + 1u;
                        const uint32_t slot_ar = seq & 1u;
                        const uint32_t n_u4 = m_p * 256u;
                        const uint32_t words_per_cta = (n_u4 <= kGrid * 32u) ? 32u : 128u;
                        const uint32_t word_idx = cta * words_per_cta + p_tid;
                        if (p_tid < words_per_cta && word_idx < n_u4) {
                            const uint32_t m = word_idx >> 8u;
                            const uint32_t f = (word_idx & 255u) * 8u;
                            const bf16_t* const ro_m = routed_out + m * kTopK * kH;
                            float acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                            for (uint32_t j = 0u; j < kTopK; ++j) {
                                if constexpr (kEp2) {
                                    const uint32_t raw_eid =
                                        static_cast<uint32_t>(args.verify_ctrl->sel_expert[m][j]);
                                    if (raw_eid < args.expert_begin ||
                                        raw_eid >= args.expert_begin + args.local_experts) {
                                        continue;
                                    }
                                }
                                const float ew = args.verify_ctrl->sel_weight[m][j];
                                const short8_t rv =
                                    *reinterpret_cast<const short8_t*>(ro_m + j * kH + f);
#pragma unroll
                                for (uint32_t k = 0u; k < 8u; ++k)
                                    acc[k] = __fmaf_rn(ew, bf16_short(rv[k]), acc[k]);
                            }
                            if (has_shared) {
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                const short8_t sv =
                                    *reinterpret_cast<const short8_t*>(shared_out + m * kH + f);
#pragma unroll
                                for (uint32_t k = 0u; k < 8u; ++k)
                                    acc[k] = __fmaf_rn(sg, bf16_short(sv[k]), acc[k]);
                            }
                            auto pack2 = [](float a, float b) -> uint32_t {
                                return static_cast<uint32_t>(to_bf16(a).data) |
                                       (static_cast<uint32_t>(to_bf16(b).data) << 16u);
                            };
                            const uint4 local_u4 = make_uint4(
                                pack2(acc[0], acc[1]), pack2(acc[2], acc[3]),
                                pack2(acc[4], acc[5]), pack2(acc[6], acc[7]));
                            uint4* peer_w = nullptr;
                            uint32_t* peer_m = nullptr;
                            uint4* my_w = nullptr;
                            uint32_t* my_m = nullptr;
                            tp_fg_slot_ptrs(args, slot_ar, peer_w, peer_m, my_w, my_m);
                            tp_ll_send(peer_w, peer_m, word_idx, local_u4);
                            const uint4 peer_u4 = tp_ll_recv(args, my_w, my_m, word_idx);
                            tp_allreduce_store_f32(
                                reinterpret_cast<float4*>(ar_f32_16), word_idx, local_u4, peer_u4);
                            tp_wait_stores();
                        }
                        lds_barrier();
                        if (p_tid == 0u) s.tp_seq = seq;
                        grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    }
                    if (!next_has_ple) {
                        for (uint32_t idx = cta; idx < m_p * kHc; idx += kGrid) {
                            const uint32_t m = idx >> 2u;
                            const uint32_t h = idx & 3u;
                            const uint32_t b0 = p_tid * 4u;
                            const uint32_t b1 = b0 + kThreads * 4u;
                            float sub0_f[4], sub1_f[4];
                            if constexpr (kTpSize > 1u) {
                                const float4 sf0 = *reinterpret_cast<const float4*>(ar_f32_16 + m * kH + b0);
                                const float4 sf1 = *reinterpret_cast<const float4*>(ar_f32_16 + m * kH + b1);
                                sub0_f[0] = sf0.x; sub0_f[1] = sf0.y; sub0_f[2] = sf0.z; sub0_f[3] = sf0.w;
                                sub1_f[0] = sf1.x; sub1_f[1] = sf1.y; sub1_f[2] = sf1.z; sub1_f[3] = sf1.w;
                            } else {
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
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                const short4_t sh0 =
                                    *reinterpret_cast<const short4_t*>(shared_out + m * kH + b0);
                                const short4_t sh1 =
                                    *reinterpret_cast<const short4_t*>(shared_out + m * kH + b1);
#pragma unroll
                                for (uint32_t j = 0u; j < 4u; ++j) {
                                    const bf16_t s0_v =
                                        to_bf16(__fmaf_rn(sg, bf16_short(sh0[j]), acc0[j]));
                                    const bf16_t s1_v =
                                        to_bf16(__fmaf_rn(sg, bf16_short(sh1[j]), acc1[j]));
                                    sub0_f[j] = bf16_ptr(&s0_v);
                                    sub1_f[j] = bf16_ptr(&s1_v);
                                }
                            }
                            const short4_t raw0 =
                                *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b0);
                            const short4_t raw1 =
                                *reinterpret_cast<const short4_t*>(h_cur + m * kW + h * kH + b1);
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
                                const bf16_t a0 =
                                    to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                                const bf16_t a1 =
                                    to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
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
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += kGrid) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t f = (idx & 7u) * kThreads + p_tid;
                            float sub_f;
                            if constexpr (kTpSize > 1u) {
                                sub_f = ar_f32_16[m * kH + f];
                            } else {
                                const bf16_t* ro_m = routed_out + m * kTopK * kH;
                                float acc = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < kTopK; ++j)
                                    acc = __fmaf_rn(args.verify_ctrl->sel_weight[m][j],
                                                    bf16_ptr(ro_m + j * kH + f), acc);
                                const float sg = 1.0f / (1.0f + __expf(-args.verify_ctrl->shared_logit[m]));
                                acc = __fmaf_rn(sg, bf16_ptr(shared_out + m * kH + f), acc);
                                const bf16_t sub_bf = to_bf16(acc);
                                sub_f = bf16_ptr(&sub_bf);
                            }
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
                    if (ld.tap_index < kQwen4_35bMaxTaps &&
                        args.tap_outputs[ld.tap_index] != nullptr) {
                        for (uint32_t idx = cta; idx < m_p * 8u; idx += kGrid) {
                            const uint32_t m = idx >> 3u;
                            const uint32_t f = (idx & 7u) * kThreads + p_tid;
                            const bf16_t* h_layer = sc_bf16(h_cur_off) + m * kW + f;
                            const float sum =
                                bf16_ptr(h_layer) +
                                bf16_ptr(h_layer + kH) +
                                bf16_ptr(h_layer + 2u * kH) +
                                bf16_ptr(h_layer + 3u * kH);
                            args.tap_outputs[ld.tap_index][m * kH + f] = to_bf16(sum * 0.25f);
                        }
                    }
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
                for (uint32_t gw = cta * 8u + warp; gw < pq_count; gw += kGrid * 8u) {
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

            if (is_linear && uniform_bool(is_hc_fast_enc(args.weights[w_idx].format))) {
                const bf16_t* lin_in = (lin_in_off == kExtPleIn) ? args.ple_external : sc_bf16(lin_in_off);
                bf16_t* lin_out = (lin_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(lin_out_off);
                const auto& lw = args.weights[w_idx];
                const bool fast_hc_inj = uniform_bool(
                    (pc == 3u || pc == 11u) && lw.rows == 256u && lw.cols == 8192u);
                const bool up_fast_ok = fast_hc_inj && uniform_bool(is_hc_fast_enc(args.weights[
                    uniform_u32(is_final_mixer ? args.w_mixer_up
                        : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up))].format));
                if (up_fast_ok) {
                    if (m_p > 4u) {
                        hc_down_wmma_m(lw, lin_in, lin_out, yprime_split, m_p,
                                       args.ctrl, s.base_epoch, s, cta, p_tid);
                    } else {
                        hc_down_fast_m(lw, lin_in, lin_out, m_p, s, cta, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    const uint32_t up_w = uniform_u32(is_final_mixer ? args.w_mixer_up
                        : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up));
                    if (m_p > 4u) {
                        hc_up_mix_wmma_m(
                            args.weights[up_w], lin_out, sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_qs(), sc_bf16(kQwen4_35bVerifyOffInject),
                            is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bVerifyOffMixed),
                            !is_final_mixer, m_p, s, cta, p_tid);
                    } else {
                        hc_up_mix_fast_m(
                            args.weights[up_w], lin_out, sc_bf16(kQwen4_35bVerifyOffNormed),
                            sc_qs(), sc_bf16(kQwen4_35bVerifyOffInject),
                            is_final_mixer ? args.final_hidden_out : sc_bf16(kQwen4_35bVerifyOffMixed),
                            !is_final_mixer, m_p, s, cta, p_tid);
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                    skip_hc_mix = true;
                    pc = (pc == 3u) ? 5u : 13u;
                    continue;
                }
                bf16_linear_all_ctas_m(
                    lw, lin_in, lin_in_m_stride, lin_out, lin_out_m_stride, m_p, cta, p_tid);
                grid_barrier(args.ctrl, s.base_epoch, p_tid);
                if (pc == 3u || pc == 11u) {
                    const uint32_t up_w = uniform_u32(is_final_mixer ? args.w_mixer_up
                        : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up));
                    hc_inject_finish_and_silu_m(
                        !is_final_mixer, false, args.weights[up_w],
                        sc_bf16(kQwen4_35bVerifyOffHcLow), sc_bf16(kQwen4_35bVerifyOffInject),
                        sc_qc(), sc_qs(), m_p, args.ctrl, s.base_epoch, cta, p_tid);
                    ++pc;
                    continue;
                }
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
                        lin_ksplits = kGrid / lin_nblocks;
                        if (lin_ksplits > (lin_kchunks >> 1u)) lin_ksplits = (lin_kchunks >> 1u);
                        const uint32_t max_yprime_splits = 16384u / lin_n;
                        if (lin_ksplits > max_yprime_splits) lin_ksplits = max_yprime_splits;
                        if (lin_ksplits == 0u) lin_ksplits = 1u;
                    }
                    total_tasks = lin_nblocks * lin_ksplits;
                } else if (is_linear_pack) {
                    constexpr uint32_t gdn_qkv_nb = 2u * kGdnKeyHeads + kGdnValHeads;
                    constexpr uint32_t gdn_z_nb = kGdnValHeads;
                    constexpr uint32_t qsa_q_nb = kQsaQHeads * 4u;
                    constexpr uint32_t qsa_kv_nb = kQsaKvHeads * 2u;
                    const bool z_split2 =
                        (kGrid >= 128u) &&
                        ld.is_gdn &&
                        (args.weights[ld.w_attn1].format != kEncBf16) &&
                        (args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat) &&
                        (args.weights[ld.w_attn1].cols == kH);
                    total_tasks = (pc == 0u)
                        ? 80u
                        : (ld.is_gdn ? (z_split2 ? 128u : (gdn_qkv_nb + gdn_z_nb))
                                     : (qsa_q_nb + 2u * qsa_kv_nb + 5u));
                } else if (is_moe_shared_p1) {
                    total_tasks = 64u;
                } else if (is_moe_p1) {
                    constexpr uint32_t moe_nb = kMoeInter >> 7u;
                    const uint32_t routed_tasks = args.verify_ctrl->unique_count * (2u * moe_nb);
                    const uint32_t shared_tasks =
                        (ld.w_shared_down_proj != runtime::kNoWeight) ? 16u : 0u;
                    const bool p1_tail_ok =
                        (args.weights[ld.w_gate_experts].format != kEncBf16) &&
                        (args.weights[ld.w_up_experts].format != kEncBf16);
                    moe_full = (routed_tasks / kGrid) * kGrid;
                    const uint32_t rem = routed_tasks - moe_full;
                    if (p1_tail_ok && rem > 0u && rem <= (kGrid >> 1u)) {
                        moe_rem = rem;
                        moe_routed_split = (rem <= (kGrid >> 2u)) ? 4u : 2u;
                        total_tasks = moe_full + moe_rem * moe_routed_split + shared_tasks;
                    } else {
                        total_tasks = routed_tasks + shared_tasks;
                    }
                } else if (is_moe_p2) {
                    const uint32_t p2_total = args.verify_ctrl->unique_count * 16u;
                    const uint32_t p2_kchunks = args.weights[ld.w_down_experts].cols >> 7u;
                    const bool p2_tail_ok =
                        (args.weights[ld.w_down_experts].format != kEncBf16) && (p2_kchunks >= 2u);
                    moe_full = (p2_total / kGrid) * kGrid;
                    const uint32_t rem = p2_total - moe_full;
                    if (p2_tail_ok && rem > 0u && rem <= (kGrid >> 1u)) {
                        moe_rem = rem;
                        moe_routed_split = (rem <= (kGrid >> 2u) && p2_kchunks >= 4u) ? 4u : 2u;
                        total_tasks = moe_full + moe_rem * moe_routed_split;
                    } else {
                        total_tasks = p2_total;
                    }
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
                for (uint32_t task = cta; task < uniform_u32(s.cfg_total_tasks); task += kGrid) {
                    uint32_t task_w = runtime::kNoWeight;
                    uint32_t task_exp = 0u;
                    uint32_t task_nb = 0u;
                    uint32_t task_m_count = m_p;
                    uint32_t kc0 = 0u, kc1 = 0u;
                    const bf16_t* task_in = (s.cfg_lin_in_off == kExtPleIn) ? args.ple_external : sc_bf16(s.cfg_lin_in_off);
                    const bf16_t* task_up = nullptr;
                    bf16_t* task_out = (s.cfg_lin_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(s.cfg_lin_out_off);
                    float* task_partial = s.u.exl3.accum;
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
                        const uint32_t qbase_offset =
                            (pc == 4u || pc == 12u) ? 2u : c_kc;
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = p_tid * qbase_offset;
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
                            constexpr uint32_t gdn_qkv_nb = 2u * kGdnKeyHeads + kGdnValHeads;
                            const bool z_split2 =
                                (kGrid >= 128u) &&
                                (args.weights[ld.w_attn1].format != kEncBf16) &&
                                (args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat) &&
                                (args.weights[ld.w_attn1].cols == kH);
                            if (task < gdn_qkv_nb) {
                                task_w = ld.w_attn0;
                                task_nb = task;
                                task_out = reinterpret_cast<bf16_t*>(
                                    args.scratch + kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffQkv);
                                out_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                                q_base_off = 0u;
                                kc1 = args.weights[task_w].cols >> 7u;
                            } else if (z_split2) {
                                const uint32_t u = task - 64u;
                                const uint32_t sp = u >> 5u;
                                task_w = ld.w_attn1;
                                task_nb = u & 31u;
                                q_base_off = 16u * m_p;
                                kc0 = sp * 8u;
                                kc1 = kc0 + 8u;
                                task_partial = yprime_split + u * 128u;
                                partial_m_stride = 8192u;
                                do_rotate = false;
                            } else {
                                task_w = ld.w_attn1;
                                task_nb = task - gdn_qkv_nb;
                                task_out = reinterpret_cast<bf16_t*>(
                                    args.scratch + kQwen4_35bVerifyOffUnion + kQwen4_35bVerifyGdnOffZ);
                                out_m_stride = kQwen4_35bVerifyGdnTokStride / 2u;
                                q_base_off = 16u * m_p;
                                kc1 = args.weights[task_w].cols >> 7u;
                            }
                        } else {
                            constexpr uint32_t qsa_q_nb = kQsaQHeads * 4u;
                            constexpr uint32_t qsa_kv_nb = kQsaKvHeads * 2u;
                            constexpr uint32_t qsa_k_end = qsa_q_nb + qsa_kv_nb;
                            constexpr uint32_t qsa_v_end = qsa_k_end + qsa_kv_nb;
                            uint32_t slot_id = 0u;
                            uint32_t tok_off = 0u;
                            if (task < qsa_q_nb) {
                                task_w = ld.w_attn0;
                                task_nb = task;
                                tok_off = kQwen4_35bVerifyQsaTokOffQproj;
                                slot_id = 0u;
                            } else if (task < qsa_k_end) {
                                task_w = ld.w_attn1;
                                task_nb = task - qsa_q_nb;
                                tok_off = kQwen4_35bVerifyQsaTokOffKRaw;
                                slot_id = 1u;
                            } else if (task < qsa_v_end) {
                                task_w = ld.w_attn2;
                                task_nb = task - qsa_k_end;
                                tok_off = kQwen4_35bVerifyQsaTokOffVRaw;
                                slot_id = 2u;
                            } else {
                                task_w = ld.w_attn4;
                                task_nb = task - qsa_v_end;
                                tok_off = kQwen4_35bVerifyQsaTokOffIdxQk;
                                slot_id = 3u;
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
                        if (task_nb >= (args.weights[task_w].rows >> 7u)) {
                            active = false;
                        }
                        task_in = sc_bf16(kQwen4_35bVerifyOffMixed);
                        task_out = sc_bf16(
                            is_up ? kQwen4_35bVerifyOffMoeSharedUp : kQwen4_35bVerifyOffMoeSharedGate);
                        kc0 = sp * 2u;
                        kc1 = kc0 + 2u;
                        task_partial = yprime_split +
                            (is_up ? (m_p * 4096u) : 0u) + sp * 512u + task_nb * 128u;
                        partial_m_stride = 4096u;
                        do_rotate = false;
                        if (args.weights[task_w].format == kEncBf16 && sp != 0u) {
                            active = false;
                        }
                        if (p_tid < m_p) {
                            s.u.exl3.q_base_lds[p_tid] = (is_up ? m_p * 16u : 0u) + p_tid * 16u;
                            s.u.exl3.in_off_lds[p_tid] = p_tid * kH;
                            s.u.exl3.out_off_lds[p_tid] = p_tid * kI;
                        }
                    } else if (is_moe_p1) {
                        constexpr uint32_t moe_nb = kMoeInter >> 7u;
                        constexpr uint32_t tasks_per_u = 2u * moe_nb;
                        const uint32_t c_full = s.cfg_moe_full;
                        const uint32_t c_rem = s.cfg_moe_rem;
                        const uint32_t c_rs = s.cfg_moe_routed_split;
                        const uint32_t shared_tasks =
                            (ld.w_shared_down_proj != runtime::kNoWeight) ? 16u : 0u;
                        const uint32_t routed_tasks = args.verify_ctrl->unique_count * tasks_per_u;
                        const bool shared_first = shared_tasks + routed_tasks >= 128u;
                        const uint32_t routed_end = (c_rs > 1u)
                            ? (c_full + c_rem * c_rs)
                            : routed_tasks;
                        const uint32_t total_routed_pq = m_p * kTopK * 2u * 16u;
                        const bool is_shared_task = shared_first
                            ? (task < shared_tasks)
                            : (task >= routed_end);
                        if (!is_shared_task) {
                            const uint32_t rtask = shared_first ? (task - shared_tasks) : task;
                            const bool is_tail = (c_rs > 1u) && (rtask >= c_full);
                            const uint32_t rel = is_tail ? (rtask - c_full) : 0u;
                            const uint32_t orig_task = is_tail ? (c_full + rel / c_rs) : rtask;
                            const uint32_t u = orig_task >> kP1TaskShift;
                            const uint32_t sub = orig_task & (tasks_per_u - 1u);
                            const bool is_up = (sub >= moe_nb);
                            task_nb = is_up ? (sub - moe_nb) : sub;
                            task_m_count = args.verify_ctrl->unique_pair_count[u];
                            task_exp = static_cast<uint32_t>(args.verify_ctrl->unique_expert_id[u]);
                            task_w = is_up ? ld.w_up_experts : ld.w_gate_experts;
                            task_in = sc_bf16(kQwen4_35bVerifyOffMixed);
                            task_out = sc_bf16(
                                is_up ? kQwen4_35bVerifyOffMoeRoutedUp : kQwen4_35bVerifyOffMoeRoutedGate);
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
                                s.u.exl3.out_off_lds[p_tid] = ps * kMoeInter;
                            }
                        } else {
                            task_nb = shared_first ? task : (task - routed_end);
                            task_w = ld.w_shared_down_proj;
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
                        constexpr uint32_t p2_chunks = kMoeInter >> 7u;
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
                            s.u.exl3.q_base_lds[p_tid] = ps * p2_chunks;
                            s.u.exl3.in_off_lds[p_tid] = ps * kMoeInter;
                            s.u.exl3.out_off_lds[p_tid] = ps * kH;
                        }
                    }

                    lds_barrier();
                    active = uniform_bool(active);
                    if (!active) continue;
                    task_m_count = uniform_u32(task_m_count);
                    do_rotate = uniform_bool(do_rotate);

                    const auto& tw = args.weights[task_w];
                    if (uniform_bool(tw.format == kEncBf16)) {
                        const uint32_t tn = tw.rows;
                        const uint32_t tk = tw.cols;
                        const bf16_t* wbase = static_cast<const bf16_t*>(tw.payload.bf16.data) +
                                              static_cast<uint64_t>(task_exp) * tn * tk;
                        const uint32_t warp = p_tid >> 5u;
                        const uint32_t lane = p_tid & 31u;
                        const bool use_swiglu = (task_up != nullptr);
                        for (uint32_t r = task_nb * 128u + warp; r < (task_nb + 1u) * 128u && r < tn; r += 8u) {
                            const bf16_t* wrow = wbase + static_cast<uint64_t>(r) * tk;
#pragma clang loop unroll(disable)
                            for (uint32_t m_i = 0u; m_i < task_m_count; ++m_i) {
                                const uint32_t ioff = s.u.exl3.in_off_lds[m_i];
                                float am = 0.0f;
#pragma clang loop unroll(disable)
                                for (uint32_t c = lane * 8u; c < tk; c += 256u) {
                                    const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                                    if (use_swiglu) {
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const float gv = bf16_ptr(task_in + ioff + c + j);
                                            const float xval = __bfloat162float(__float2bfloat16(
                                                bf16_ptr(task_up + ioff + c + j) *
                                                (gv / (1.0f + expf(-gv)))));
                                            am += bf16_short(wv[j]) * xval;
                                        }
                                    } else {
                                        const short8_t xv =
                                            *reinterpret_cast<const short8_t*>(task_in + ioff + c);
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j)
                                            am += bf16_short(wv[j]) * bf16_short(xv[j]);
                                    }
                                }
#pragma unroll
                                for (uint32_t off = 16u; off > 0u; off >>= 1u)
                                    am += __shfl_down(am, off, 32);
                                if (lane == 0u) {
                                    task_out[s.u.exl3.out_off_lds[m_i] + r] = to_bf16(am);
                                }
                            }
                        }
                        lds_barrier();
                    } else {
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
                        for (uint32_t m0 = 0u; m0 < task_m_count; m0 += 48u) {
                            const uint32_t m_sub = uniform_u32((task_m_count - m0) > 48u ? 48u : (task_m_count - m0));
                            float* sub_partial = do_rotate ? task_partial
                                                           : (task_partial + static_cast<size_t>(m0) * partial_m_stride);
#if defined(SHELF_GPU_MCU_HSACO)
                            if (m_sub <= 3u && ((rate_x2 - 8u) <= 4u && (rate_x2 & 1u) == 0u)) {
                                if (m_sub == 1u) {
                                    const uint32_t qb0 = s.u.exl3.q_base_lds[m0];
                                    gemm_exl3_prequant_f32<false>(
                                        nmajor, tbase, rate_x2, local_nt,
                                        sc_qc() + static_cast<size_t>(qb0) * 32u, sc_qs() + qb0,
                                        tw.rows, tw.cols, kc0, kc1, sub_partial, p_tid);
                                } else if (m_sub == 2u) {
                                    gemm_exl3_prequant_f32_dot2<false>(
                                        nmajor, tbase, rate_x2, local_nt,
                                        sc_qc(), sc_qs(), s.u.exl3.q_base_lds + m0,
                                        tw.rows, tw.cols, kc0, kc1,
                                        sub_partial, partial_m_stride, p_tid);
                                } else {
                                    gemm_exl3_prequant_f32_dotM<3u, false>(
                                        nmajor, tbase, rate_x2, local_nt,
                                        sc_qc(), sc_qs(), s.u.exl3.q_base_lds + m0,
                                        tw.rows, tw.cols, kc0, kc1,
                                        sub_partial, partial_m_stride, p_tid);
                                }
#else
                            if (m_sub <= 2u && ((rate_x2 - 8u) <= 4u && (rate_x2 & 1u) == 0u)) {
                                if (m_sub == 1u) {
                                    const uint32_t qb0 = s.u.exl3.q_base_lds[m0];
                                    gemm_exl3_prequant_f32<false>(
                                        nmajor, tbase, rate_x2, local_nt,
                                        sc_qc() + static_cast<size_t>(qb0) * 32u, sc_qs() + qb0,
                                        tw.rows, tw.cols, kc0, kc1, sub_partial, p_tid);
                                } else {
                                    gemm_exl3_prequant_f32_dot2<false>(
                                        nmajor, tbase, rate_x2, local_nt,
                                        sc_qc(), sc_qs(), s.u.exl3.q_base_lds + m0,
                                        tw.rows, tw.cols, kc0, kc1,
                                        sub_partial, partial_m_stride, p_tid);
                                }
#endif
                                if (do_rotate) {
                                    rotate_out_128_bf16_scatter(
                                        s.u.exl3.accum, 128u, svh_nb,
                                        task_out, task_nb << 7u, m0, m_sub, s, p_tid);
                                }
                            } else if (m_sub <= 16u) {
                                gemm_exl3_prequant_f32_mt<1u>(
                                    nmajor, tbase, rate_x2, local_nt, m0, m_sub,
                                    args.scratch, tw.rows, tw.cols, kc0, kc1,
                                    do_rotate, svh_nb, task_out, task_nb,
                                    sub_partial, partial_m_stride, s, p_tid);
                            } else if (m_sub <= 32u) {
                                gemm_exl3_prequant_f32_mt<2u>(
                                    nmajor, tbase, rate_x2, local_nt, m0, m_sub,
                                    args.scratch, tw.rows, tw.cols, kc0, kc1,
                                    do_rotate, svh_nb, task_out, task_nb,
                                    sub_partial, partial_m_stride, s, p_tid);
                            } else {
                                gemm_exl3_prequant_f32_mt<3u>(
                                    nmajor, tbase, rate_x2, local_nt, m0, m_sub,
                                    args.scratch, tw.rows, tw.cols, kc0, kc1,
                                    do_rotate, svh_nb, task_out, task_nb,
                                    sub_partial, partial_m_stride, s, p_tid);
                            }
                        }
                    }
                }
                grid_barrier(args.ctrl, s.base_epoch, p_tid);

                const uint32_t r_lin_ksplits = s.cfg_lin_ksplits;
                if (is_linear && r_lin_ksplits > 1u) {
                    const uint32_t r_lin_n = s.cfg_lin_n;
                    const uint32_t r_lin_nblocks = s.cfg_lin_nblocks;
                    const uint32_t r_w_idx = s.cfg_w_idx;
                    const uint32_t r_out_off = s.cfg_lin_out_off;
                    const uint32_t r_out_stride = s.cfg_lin_out_m_stride;
                    bf16_t* r_lin_out = (r_out_off == kExtFinalOut) ? args.final_hidden_out : sc_bf16(r_out_off);
                    bool did_fuse = false;
                    if (pc == 9u && r_lin_n == kH) {
                        did_fuse = true;
                        if (p_tid == 0u) {
                            s.fused_o_proj_splits = r_lin_ksplits;
                            s.fused_o_proj_w = r_w_idx;
                        }
                        lds_barrier();
                    }
                    if (!did_fuse) {
                        if (cta < r_lin_nblocks) {
                            const uint32_t nb = cta;
                            const uint32_t warp = p_tid >> 5u;
                            const uint32_t lane = p_tid & 31u;
                            const uint16_t* svh = static_cast<const uint16_t*>(args.weights[r_w_idx].payload.exl3.svh);
                            for (uint32_t m0 = 0u; m0 < m_p; m0 += kQwen4_35bVerifyTileM) {
                                const uint32_t tile_m = (m_p - m0) > kQwen4_35bVerifyTileM
                                    ? kQwen4_35bVerifyTileM : (m_p - m0);
                                for (uint32_t w = warp; w < tile_m; w += 8u) {
                                    const float* yp = yprime_split + (m0 + w) * 16384u + nb * 128u;
                                    float* acc = s.u.exl3.accum + w * 128u;
                                    for (uint32_t i = lane; i < 128u; i += 32u) {
                                        float sum = 0.0f;
                                        for (uint32_t sp = 0u; sp < r_lin_ksplits; ++sp) sum += yp[sp * r_lin_n + i];
                                        acc[i] = sum;
                                    }
                                }
                                lds_barrier();
                                rotate_out_128_bf16_m(
                                    s.u.exl3.accum, 128u, svh + nb * 128u,
                                    r_lin_out + m0 * r_out_stride + nb * 128u,
                                    r_out_stride, tile_m, p_tid);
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
                        constexpr uint32_t moe_nb = kMoeInter >> 7u;
                        constexpr uint32_t tasks_per_u = 2u * moe_nb;
                        const uint32_t u = is_moe_p1 ? (orig >> kP1TaskShift) : (orig >> 4u);
                        const uint32_t sub_p1 = orig & (tasks_per_u - 1u);
                        const bool is_up = is_moe_p1 ? (sub_p1 >= moe_nb) : false;
                        const uint32_t nb = is_moe_p1 ? (is_up ? (sub_p1 - moe_nb) : sub_p1) : (orig & 15u);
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
                            s.u.exl3.out_off_lds[p_tid] = ps * (is_moe_p1 ? kMoeInter : kH);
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
                            rotate_out_128_bf16_scatter(
                                s.u.exl3.accum, 128u, svh + nb * 128u,
                                dst, nb * 128u, m0, tile_m, s, p_tid);

                        }
                    }
                    grid_barrier(args.ctrl, s.base_epoch, p_tid);
                }

                if (is_linear && (pc == 3u || pc == 11u)) {
                    const uint32_t up_w = is_final_mixer ? args.w_mixer_up
                        : (pc == 3u ? ld.w_attn_hc_up : ld.w_mlp_hc_up);
                    hc_inject_finish_and_silu_m(
                        !is_final_mixer, false, args.weights[up_w],
                        sc_bf16(kQwen4_35bVerifyOffHcLow), sc_bf16(kQwen4_35bVerifyOffInject),
                        sc_qc(), sc_qs(), m_p, args.ctrl, s.base_epoch, cta, p_tid);
                }
            }

            if (pc == 0u) pc = 2u;
            else if (pc == 5u) pc = 9u;
            else ++pc;
        }
    }
    if constexpr (kTpSize > 1u) {
        if (blockIdx.x == 0u && tid == 0u && args.fg_my_flags != nullptr) {
            tp_st32_sys(&args.fg_my_flags[4u], s.tp_seq);
            tp_wait_stores();
        }
    }
}

template <KVCacheDType kKvDType, uint32_t kTpSize, bool kEp2 = false>
__global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 12)))
void qwen4_35b_verify_megakernel_kernel(Qwen4_35bMegakernelArgs in_args) {
    qwen4_35b_verify_megakernel_body<kKvDType, kTpSize, kEp2>(in_args);
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_rotg4_g124(const Qwen4_35bMegakernelArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    qwen4_35b_verify_megakernel_body<KVCacheDType::ROTG4, 1u, false>(*in_args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(8, 12)))
void shelf_gpu_mcu_qwen4_35b_verify_bf16_g124(const Qwen4_35bMegakernelArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    qwen4_35b_verify_megakernel_body<KVCacheDType::BF16, 1u, false>(*in_args);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

}  // namespace

bool qwen4_35b_verify_megakernel_supported() {
    static std::atomic<int> cached[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int prev = cached[dev].load(std::memory_order_acquire);
    if (prev != 0) return prev > 0;
    hipDeviceProp_t prop{};
    int blocks_bf16 = 0, blocks_rotg4 = 0, blocks_bf16_tp2 = 0, blocks_rotg4_tp2 = 0;
    int blocks_bf16_ep2 = 0, blocks_rotg4_ep2 = 0;
    const bool ok =
        hipGetDeviceProperties(&prop, dev) == hipSuccess &&
        prop.cooperativeLaunch &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_bf16, qwen4_35b_verify_megakernel_kernel<KVCacheDType::BF16, 1u, false>, kThreads, 0) == hipSuccess &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_rotg4, qwen4_35b_verify_megakernel_kernel<KVCacheDType::ROTG4, 1u, false>, kThreads, 0) == hipSuccess &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_bf16_tp2, qwen4_35b_verify_megakernel_kernel<KVCacheDType::BF16, 2u, false>, kThreads, 0) == hipSuccess &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_rotg4_tp2, qwen4_35b_verify_megakernel_kernel<KVCacheDType::ROTG4, 2u, false>, kThreads, 0) == hipSuccess &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_bf16_ep2, qwen4_35b_verify_megakernel_kernel<KVCacheDType::BF16, 2u, true>, kThreads, 0) == hipSuccess &&
        hipOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks_rotg4_ep2, qwen4_35b_verify_megakernel_kernel<KVCacheDType::ROTG4, 2u, true>, kThreads, 0) == hipSuccess &&
        blocks_bf16 > 0 && blocks_rotg4 > 0 && blocks_bf16_tp2 > 0 && blocks_rotg4_tp2 > 0 &&
        blocks_bf16_ep2 > 0 && blocks_rotg4_ep2 > 0 &&
        prop.multiProcessorCount > 0 &&
        static_cast<uint64_t>(blocks_bf16) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid &&
        static_cast<uint64_t>(blocks_rotg4) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid &&
        static_cast<uint64_t>(blocks_bf16_tp2) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid &&
        static_cast<uint64_t>(blocks_rotg4_tp2) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid &&
        static_cast<uint64_t>(blocks_bf16_ep2) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid &&
        static_cast<uint64_t>(blocks_rotg4_ep2) * static_cast<uint64_t>(prop.multiProcessorCount) >= kGrid;
    cached[dev].store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

hipError_t launch_qwen4_35b_verify_megakernel(const Qwen4_35bMegakernelArgs& args, hipStream_t stream) {
    if (args.layer_count == 0u || args.layer_count > kQwen4_35bLayers || args.layers == nullptr ||
        args.weights == nullptr || args.params == nullptr || args.token_ids == nullptr ||
        args.final_hidden_out == nullptr || args.ctrl == nullptr || args.verify_ctrl == nullptr ||
        args.scratch == nullptr || args.rows < 2u || args.rows > kQwen4_35bVerifyMaxM) {
        return hipErrorInvalidValue;
    }
    void* kernel_args[] = {const_cast<Qwen4_35bMegakernelArgs*>(&args)};
    if (args.tp_size == 2u) {
        if (args.local_experts < kQwen4_35bExperts) {
            if (args.kv_dtype == KVCacheDType::ROTG4) {
                return hipLaunchCooperativeKernel(qwen4_35b_verify_megakernel_kernel<KVCacheDType::ROTG4, 2u, true>,
                                                  dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u),
                                                  kernel_args, 0, stream);
            }
            return hipLaunchCooperativeKernel(qwen4_35b_verify_megakernel_kernel<KVCacheDType::BF16, 2u, true>,
                                              dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u),
                                              kernel_args, 0, stream);
        }
        if (args.kv_dtype == KVCacheDType::ROTG4) {
            return hipLaunchCooperativeKernel(qwen4_35b_verify_megakernel_kernel<KVCacheDType::ROTG4, 2u, false>,
                                              dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u),
                                              kernel_args, 0, stream);
        }
        return hipLaunchCooperativeKernel(qwen4_35b_verify_megakernel_kernel<KVCacheDType::BF16, 2u, false>,
                                          dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u),
                                          kernel_args, 0, stream);
    }
    if (args.kv_dtype == KVCacheDType::ROTG4) {
        return hipLaunchCooperativeKernel(qwen4_35b_verify_megakernel_kernel<KVCacheDType::ROTG4, 1u, false>,
                                          dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u),
                                          kernel_args, 0, stream);
    }
    return hipLaunchCooperativeKernel(qwen4_35b_verify_megakernel_kernel<KVCacheDType::BF16, 1u, false>,
                                      dim3(kGrid, 1u, 1u), dim3(kThreads, 1u, 1u),
                                      kernel_args, 0, stream);
}

}  // namespace shelf::kernel
