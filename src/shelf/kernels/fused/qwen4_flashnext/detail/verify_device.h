#pragma once

#include "qsa_device.h"

namespace shelf::kernel::flashnext_detail {

__device__ __forceinline__ void rotate_out_128_bf16_scatter(
    const float* yprime_m,
    uint32_t yprime_m_stride,
    const uint16_t* svh128,
    bf16_t* out_base,
    uint32_t nb_col_off,
    uint32_t m_count,
    const FlashNextVerifySharedMem& s,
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
        bf16_t* dst = out_base + s.u.exl3.out_off_lds[w] + nb_col_off;
        dst[lane * 4u + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]));
        dst[lane * 4u + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]));
        dst[lane * 4u + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]));
        dst[lane * 4u + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]));
    }
    lds_barrier();
}

__device__ __forceinline__ void gemm_exl3_prequant_f32_mt1(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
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
    FlashNextVerifySharedMem& s,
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

    const uint32_t rm = (lane16 < m_cnt_u) ? lane16 : 0u;
    const uint32_t qrow_off = rm * 34u + lane_high * 2u;

    f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    constexpr uint32_t kBufRowStride = kQwen4FlashNextVerifyMaxM;
    constexpr uint32_t kQScaleWordOff = static_cast<uint32_t>(
        (kQwen4FlashNextVerifyOffQScales - kQwen4FlashNextVerifyOffQCodes) >> 2u);
    auto load_qcache = [&](uint32_t kc_idx, uint32_t buf_row_off) {
        ConstGlobalPtr<uint32_t> qc_g = as_global(
            reinterpret_cast<const uint32_t*>(scratch + kQwen4FlashNextVerifyOffQCodes));
        for (uint32_t m = warp; m < m_cnt_u; m += 8u) {
            const uint32_t qb_m = s.u.exl3.q_base_lds[m];
            s.u.exl3.qcache.codes[(buf_row_off + m) * 34u + lane] =
                qc_g[static_cast<size_t>(qb_m + kc_idx) * 32u + lane];
        }
        if (tid < m_cnt_u) {
            s.u.exl3.qcache.scales[buf_row_off + tid] =
                __uint_as_float(qc_g[kQScaleWordOff + s.u.exl3.q_base_lds[tid] + kc_idx]);
        }
        lds_barrier();
    };

    if (kc0_u < kc1_u) {
        ConstGlobalPtr<uint32_t> wp = as_global(trellis_base) + base_tile * kWords;
        const bool use_nt = (m_cnt_u <= 4u);
        if (rate_u == 8u) {
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            uint32_t cur[4]{};
            uint32_t nxt[4]{};
            auto load4 = [&](uint32_t dst[4]) {
                if (nm_u) {
                    if (use_nt) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i)
                            dst[s_i] = load_nt_u32(wp_fast + s_i * 32u);
                    } else {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i)
                            dst[s_i] = wp_fast[s_i * 32u];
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
                const float row_scale = s.u.exl3.qcache.scales[buf_row + rm];
                int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
#pragma clang loop unroll(disable)
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    if (kh == 0u || kc + 1u < kc1_u) load4(nxt);
                    const uint32_t kh_off = buf_code_off + kh * 16u;
#pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const int32x2_t a = decode_exl3_tile_a_rate8(cur[ks], lane);
                        const uint32_t qoff = kh_off + ks * 4u;
                        const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                            s.u.exl3.qcache.codes + qrow_off + qoff);
                        const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                        acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a, true, b, acci, false);
                    }
                    if (kh == 0u || kc + 1u < kc1_u) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                    }
                }
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    acc[j] += static_cast<float>(acci[j]) * row_scale;
            }
        } else {
            uint32_t step_v = kt_stride;
            asm("" : "+v"(step_v));
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t buf_row = (kc & 1u) * kBufRowStride;
                uint32_t buf_code_off = buf_row * 34u;
                asm("" : "+v"(buf_code_off));
                load_qcache(kc, buf_row);
                const float row_scale = s.u.exl3.qcache.scales[buf_row + rm];
                int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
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
                    const u32x2_t bv = *reinterpret_cast<const u32x2_t*>(
                        s.u.exl3.qcache.codes + qrow_off + qoff);
                    const int32x2_t b{static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
                    acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, a, true, b, acci, false);
                }
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    acc[j] += static_cast<float>(acci[j]) * row_scale;
            }
        }
    }

    lds_barrier();
    const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
    if (do_rot_u) {
        if (lane16 < m_cnt_u) {
            float* dst = s.u.exl3.accum + static_cast<size_t>(lane16) * 128u +
                         warp * 16u + lane_high * 8u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[j] * grid_step;
        }
        lds_barrier();
        rotate_out_128_bf16_scatter(
            s.u.exl3.accum, 128u, svh128, out_base, task_nb << 7u, m_cnt_u, s, tid);
    } else {
        if (lane16 < m_cnt_u) {
            float* dst = partial_out_m + static_cast<size_t>(lane16) * partial_m_stride +
                         warp * 16u + lane_high * 8u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[j] = acc[j] * grid_step;
        }
        lds_barrier();
    }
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
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    FlashNextVerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t total = m_count * num_groups;
    if (cta < total) {
        const uint32_t m = cta / num_groups;
        const uint32_t g = cta - m * num_groups;
        const bf16_t* xi = input_base + static_cast<size_t>(m) * m_in_stride + g * group_size;
        const bf16_t* wi = weight + g * group_size;
        bf16_t* oi = output_base + static_cast<size_t>(m) * m_out_stride + g * group_size;
        const uint32_t b0 = tid * 4u;
        const uint32_t b1 = b0 + kThreads * 4u;
        const uint32_t b2 = 2048u + tid * 2u;
        const short4_t x0r = *reinterpret_cast<const short4_t*>(xi + b0);
        const short4_t x1r = *reinterpret_cast<const short4_t*>(xi + b1);
        const short2_t x2r = *reinterpret_cast<const short2_t*>(xi + b2);
        const short4_t w0r = *reinterpret_cast<const short4_t*>(wi + b0);
        const short4_t w1r = *reinterpret_cast<const short4_t*>(wi + b1);
        const short2_t w2r = *reinterpret_cast<const short2_t*>(wi + b2);
        float xv0[4], xv1[4], xv2[2];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            xv0[j] = bf16_short(x0r[j]);
            xv1[j] = bf16_short(x1r[j]);
        }
        xv2[0] = bf16_short(x2r[0]);
        xv2[1] = bf16_short(x2r[1]);
        rmsnorm_2560_from_regs(xv0, xv1, xv2, w0r, w1r, w2r, oi, b0, b1, b2, eps, s, tid);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_inject_direct_m(
    const runtime::WeightSlot& inject_w,
    const bf16_t* normed_base,
    bf16_t* inject_out,
    uint32_t m_count,
    FlashNextVerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (cta < m_count * kHc) {
        const uint32_t m = cta >> 2u;
        const uint32_t h = cta & 3u;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        ConstGlobalPtr<bf16_t> wrow = as_global(
            static_cast<const bf16_t*>(inject_w.payload.bf16.data) +
            static_cast<uint64_t>(h) * kW);
        ConstGlobalPtr<bf16_t> ng = as_global(normed_base + static_cast<size_t>(m) * kW);
        float acc = 0.0f;
        for (uint32_t c = tid * 4u; c < kW; c += kThreads * 4u) {
            const short4_t wv = *reinterpret_cast<ConstGlobalPtr<short4_t>>(wrow + c);
            const short4_t xv = *reinterpret_cast<ConstGlobalPtr<short4_t>>(ng + c);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        lds_barrier();
        if (warp == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) {
                const float inj_bf = __bfloat162float(__float2bfloat16(bsum)) *
                                     (1.0f / static_cast<float>(kHc));
                inject_out[m * kHc + h] = to_bf16(2.0f / (1.0f + __expf(-inj_bf)));
            }
        }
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

__device__ __forceinline__ void hc_down_wmma_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    bf16_t* out_base,
    float* yprime_split,
    const runtime::WeightSlot* inject_w_opt,
    bf16_t* inject_out_opt,
    uint32_t m_count,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    FlashNextVerifySharedMem& s,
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

    for (uint32_t hcta = cta; hcta < 100u; hcta += active_grid_size()) {
        const uint32_t out_tile = hcta / 5u;
        const uint32_t cta_ks = hcta - out_tile * 5u;
        const uint32_t tile_row0 = out_tile * 16u;
        const uint32_t w_row_idx = tile_row0 + lane_low4;
        ConstGlobalPtr<bf16_t> wbf_tile = is_i8 ? nullptr : as_global(
            static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(tile_row0) * kW);
        ConstGlobalPtr<uint8_t> wc_tile = is_i8 ? as_global(
            static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(tile_row0) * kW) : nullptr;
        ConstGlobalPtr<uint16_t> ws_row = is_i8 ? as_global(
            static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(w_row_idx) * 320u) : nullptr;
        ConstGlobalPtr<bf16_t> in_g = as_global(in_base);
        const uint32_t g0 = (cta_ks * 8u + warp) * 8u;
        bf16_t* w_lds = s.u.exl3.w_lds + warp * (16u * kWLdsStride);
        uint8_t* wc_lds = reinterpret_cast<uint8_t*>(s.u.exl3.w_lds) + warp * (16u * kWLdsStride);
        const bool m_ok = (lane_low4 < m_count);
        ConstGlobalPtr<bf16_t> xrow = in_g + static_cast<uint64_t>(m_ok ? lane_low4 : 0u) * kW;

        const bool use_nt = (m_count <= 4u);
        f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        if (is_i8) {
#pragma clang loop unroll(disable)
            for (uint32_t g = g0; g < g0 + 8u; ++g) {
                const uint32_t ks0 = g * 32u;
                const uint32_t ks1 = ks0 + 16u;
                const uint2 w0 = use_nt
                    ? load_nt_u2(wc_tile + static_cast<uint64_t>(r_sub) * kW + ks0 + c_vec)
                    : load_g_u2(wc_tile + static_cast<uint64_t>(r_sub) * kW + ks0 + c_vec);
                const uint2 w1 = use_nt
                    ? load_nt_u2(wc_tile + static_cast<uint64_t>(r_sub + 8u) * kW + ks0 + c_vec)
                    : load_g_u2(wc_tile + static_cast<uint64_t>(r_sub + 8u) * kW + ks0 + c_vec);
                uint32_t* d0 = reinterpret_cast<uint32_t*>(wc_lds + r_sub * kWLdsStride + c_vec);
                uint32_t* d1 = reinterpret_cast<uint32_t*>(wc_lds + (r_sub + 8u) * kWLdsStride + c_vec);
                d0[0] = w0.x; d0[1] = w0.y;
                d1[0] = w1.x; d1[1] = w1.y;
                __builtin_amdgcn_wave_barrier();
                const uint8_t* wl_row = wc_lds + lane_low4 * kWLdsStride;
#if defined(SHELF_GPU_MCU_HSACO)
                const float sw = f16_bits_to_f32(ws_row[g]);
                f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                {
                    const short8_t aw0 = load_i8_as_bf16_wmma_frag(wl_row, 0u, k_half);
                    const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                }
                {
                    const short8_t aw1 = load_i8_as_bf16_wmma_frag(wl_row, 16u, k_half);
                    const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
                }
#else
                const short8_t aw0 = load_i8_as_bf16_wmma_frag(wl_row, 0u, k_half);
                const short8_t aw1 = load_i8_as_bf16_wmma_frag(wl_row, 16u, k_half);
                const float sw = f16_bits_to_f32(ws_row[g]);
                const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                          : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                          : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
#endif
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc[j] += ga[j] * sw;
            }
        } else {
#pragma clang loop unroll(disable)
            for (uint32_t g = g0; g < g0 + 8u; ++g) {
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
                const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                          : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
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
        yprime_split[(out_tile * 5u + cta_ks) * 256u + tid] = sum;
        if (hcta + active_grid_size() < 100u) lds_barrier();
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 20u) {
        const uint32_t ot = cta;
        const uint32_t m = tid >> 4u;
        const uint32_t o_in = tid & 15u;
        if (m < m_count) {
            const uint32_t src_idx = is_i8
                ? ((((m >> 3u) << 4u) | o_in) * 8u + (m & 7u))
                : ((((o_in >> 3u) << 4u) | m) * 8u + (o_in & 7u));
            float tot = 0.0f;
#pragma unroll
            for (uint32_t sp = 0u; sp < 5u; ++sp) {
                tot += yprime_split[(ot * 5u + sp) * 256u + src_idx];
            }
            const float raw = __bfloat162float(__float2bfloat16(tot));
            const float v = raw * (1.0f / static_cast<float>(kHc));
            out_base[m * kLow + ot * 16u + o_in] = to_bf16(v / (1.0f + __expf(-v)));
        }
    } else if (inject_w_opt != nullptr && inject_out_opt != nullptr &&
               cta >= 20u && cta < 20u + m_count * kHc) {
        hc_inject_direct_m(*inject_w_opt, in_base, inject_out_opt, m_count, s, cta - 20u, tid);
    }
}

__device__ __forceinline__ void hc_up_mix_wmma_m(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const bf16_t* normed,
    bf16_t* mixed_out,
    uint32_t m_count,
    FlashNextVerifySharedMem& s,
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
    const uint32_t g0 = k_sp * 5u;
    const bool is_i8 = uniform_bool(up_w.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> hcl_g = as_global(hc_low);
    const bool m_ok = (lane_low4 < m_count);
    ConstGlobalPtr<bf16_t> xrow = hcl_g + static_cast<uint64_t>(m_ok ? lane_low4 : 0u) * kLow;
    bf16_t* w_lds = s.u.exl3.w_lds + warp * (16u * kWLdsStride);
    uint8_t* wc_lds = reinterpret_cast<uint8_t*>(s.u.exl3.w_lds) + warp * (16u * kWLdsStride);

    for (uint32_t i_tile = cta; i_tile < 160u; i_tile += active_grid_size()) {
        const uint32_t i_base = i_tile * 16u;
        const uint32_t tile_row0 = h * kH + i_base;
        const uint32_t w_row_idx = tile_row0 + lane_low4;
        f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        if (is_i8) {
            const bool use_nt = (m_count <= 4u);
            ConstGlobalPtr<uint8_t> wc_tile = as_global(
                static_cast<const uint8_t*>(up_w.payload.block.codes) +
                static_cast<uint64_t>(tile_row0) * kLow);
            ConstGlobalPtr<uint16_t> ws_row = as_global(
                static_cast<const uint16_t*>(up_w.payload.block.scales) +
                static_cast<uint64_t>(w_row_idx) * 10u);
#pragma clang loop unroll(disable)
            for (uint32_t g = g0; g < g0 + 5u; ++g) {
                const uint32_t ks0 = g * 32u;
                const uint32_t ks1 = ks0 + 16u;
                const uint2 w0 = use_nt
                    ? load_nt_u2(wc_tile + static_cast<uint64_t>(r_sub) * kLow + ks0 + c_vec)
                    : load_g_u2(wc_tile + static_cast<uint64_t>(r_sub) * kLow + ks0 + c_vec);
                const uint2 w1 = use_nt
                    ? load_nt_u2(wc_tile + static_cast<uint64_t>(r_sub + 8u) * kLow + ks0 + c_vec)
                    : load_g_u2(wc_tile + static_cast<uint64_t>(r_sub + 8u) * kLow + ks0 + c_vec);
                uint32_t* d0 = reinterpret_cast<uint32_t*>(wc_lds + r_sub * kWLdsStride + c_vec);
                uint32_t* d1 = reinterpret_cast<uint32_t*>(wc_lds + (r_sub + 8u) * kWLdsStride + c_vec);
                d0[0] = w0.x; d0[1] = w0.y;
                d1[0] = w1.x; d1[1] = w1.y;
                __builtin_amdgcn_wave_barrier();
                const uint8_t* wl_row = wc_lds + lane_low4 * kWLdsStride;
#if defined(SHELF_GPU_MCU_HSACO)
                const float sw = f16_bits_to_f32(ws_row[g]);
                f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                {
                    const short8_t aw0 = load_i8_as_bf16_wmma_frag(wl_row, 0u, k_half);
                    const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                }
                {
                    const short8_t aw1 = load_i8_as_bf16_wmma_frag(wl_row, 16u, k_half);
                    const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                              : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
                }
#else
                const short8_t aw0 = load_i8_as_bf16_wmma_frag(wl_row, 0u, k_half);
                const short8_t aw1 = load_i8_as_bf16_wmma_frag(wl_row, 16u, k_half);
                const float sw = f16_bits_to_f32(ws_row[g]);
                const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                          : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                          : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
#endif
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc[j] += ga[j] * sw;
            }
        } else {
            ConstGlobalPtr<bf16_t> wbf_tile = as_global(
                static_cast<const bf16_t*>(up_w.payload.bf16.data) +
                static_cast<uint64_t>(tile_row0) * kLow);
#pragma clang loop unroll(disable)
            for (uint32_t g = g0; g < g0 + 5u; ++g) {
                const uint32_t ks0 = g * 32u;
                const uint32_t ks1 = ks0 + 16u;
                const short8_t w0 = *reinterpret_cast<ConstGlobalPtr<short8_t>>(
                    wbf_tile + static_cast<uint64_t>(r_sub) * kLow + ks0 + c_vec);
                const short8_t w1 = *reinterpret_cast<ConstGlobalPtr<short8_t>>(
                    wbf_tile + static_cast<uint64_t>(r_sub + 8u) * kLow + ks0 + c_vec);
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
                const short8_t bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                          : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                const short8_t bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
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
        const uint32_t m = tid >> 4u;
        const uint32_t o_in = tid & 15u;
        if (m < m_count) {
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
                mix_acc += g * bf16_ptr(normed + m * kW + hh * kH + i_base + o_in);
            }
            mixed_out[m * kH + i_base + o_in] =
                to_bf16(mix_acc * (1.0f / static_cast<float>(kHc)));
        }
        if (i_tile + active_grid_size() < 160u) lds_barrier();
    }
}

__device__ __forceinline__ void bf16_linear_all_ctas_m(
    const bf16_t* wmat,
    const bf16_t* in_base,
    uint32_t in_stride,
    bf16_t* out_base,
    uint32_t out_stride,
    uint32_t m_count,
    uint32_t n,
    uint32_t k,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gw = cta * 8u + warp;
    const uint32_t total = m_count * n;
    for (uint32_t idx = gw; idx < total; idx += active_grid_size() * 8u) {
        const uint32_t m = idx / n;
        const uint32_t r = idx - m * n;
        const bf16_t* wrow = wmat + static_cast<uint64_t>(r) * k;
        const bf16_t* xrow = in_base + static_cast<size_t>(m) * in_stride;
        float acc = 0.0f;
        for (uint32_t c = lane * 8u; c < k; c += 256u) {
            if (c + 8u <= k) {
                const short8_t wv = *reinterpret_cast<const short8_t*>(wrow + c);
                const short8_t xv = *reinterpret_cast<const short8_t*>(xrow + c);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
            } else {
                for (uint32_t j = 0u; c + j < k; ++j)
                    acc += bf16_ptr(wrow + c + j) * bf16_ptr(xrow + c + j);
            }
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) out_base[static_cast<size_t>(m) * out_stride + r] = to_bf16(acc);
    }
}

__device__ __forceinline__ void run_ple_tail_verify(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    bf16_t* hyper_cur,
    bf16_t* hyper_nxt,
    uint32_t m_count,
    uint64_t& next_epoch,
    FlashNextVerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    uint8_t* ple_base = args.scratch + kQwen4FlashNextVerifyOffUnion;
    auto ple_bf16 = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(ple_base + m * kQwen4FlashNextVerifyPleTokStride + off);
    };
    const uint32_t tok_stride_elems = static_cast<uint32_t>(kQwen4FlashNextVerifyPleTokStride / 2u);
    const bf16_t* nk_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_key].device_ptr);
    const bf16_t* nq_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_query].device_ptr);

    rmsnorm_strided_groups_m(
        ple_bf16(0u, kQwen4FlashNextVerifyPleOffKey), tok_stride_elems, nk_w,
        ple_bf16(0u, kQwen4FlashNextVerifyPleOffKeyNorm), tok_stride_elems,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);
    rmsnorm_strided_groups_m(
        hyper_cur, kW, nq_w,
        ple_bf16(0u, kQwen4FlashNextVerifyPleOffQueryNorm), tok_stride_elems,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);

    if (cta < m_count * kHc) {
        const uint32_t m = cta >> 2u;
        const uint32_t h = cta & 3u;
        const bf16_t* kp = ple_bf16(m, kQwen4FlashNextVerifyPleOffKeyNorm) + h * kH;
        const bf16_t* qp = ple_bf16(m, kQwen4FlashNextVerifyPleOffQueryNorm) + h * kH;
        float acc = 0.0f;
        for (uint32_t i = tid; i < kH; i += kThreads) acc += bf16_ptr(kp + i) * bf16_ptr(qp + i);
        const float dot = block_reduce_sum_256(acc, s, tid);
        if (tid == 0u) {
            const float dot_bf = __bfloat162float(__float2bfloat16(dot));
            const float scaled = __bfloat162float(
                __float2bfloat16(dot_bf * (1.0f / sqrtf(static_cast<float>(kH)))));
            const float mag = fabsf(scaled);
            const float root = sqrtf(mag > 1.0e-6f ? mag : 1.0e-6f);
            const float sign = scaled < 0.0f ? -1.0f : (scaled > 0.0f ? 1.0f : 0.0f);
            ple_bf16(m, kQwen4FlashNextVerifyPleOffDotGate)[h] = to_bf16(sign * root);
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    for (uint32_t idx = cta; idx < m_count * 10u; idx += active_grid_size()) {
        const uint32_t m = idx / 10u;
        const uint32_t i = (idx - m * 10u) * kThreads + tid;
        const float v = bf16_ptr(ple_bf16(m, kQwen4FlashNextVerifyPleOffVal) + i);
        const bf16_t* dot_g = ple_bf16(m, kQwen4FlashNextVerifyPleOffDotGate);
        bf16_t* bcast = ple_bf16(m, kQwen4FlashNextVerifyPleOffBcast);
#pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            const float sig = 1.0f / (1.0f + expf(-bf16_ptr(dot_g + h)));
            bcast[h * kH + i] = to_bf16(v * sig);
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const bf16_t* nc_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_conv].device_ptr);
    rmsnorm_strided_groups_m(
        ple_bf16(0u, kQwen4FlashNextVerifyPleOffBcast), tok_stride_elems, nc_w,
        ple_bf16(0u, kQwen4FlashNextVerifyPleOffConvNorm), tok_stride_elems,
        m_count, kHc, kH, args.eps, args.ctrl, next_epoch, s, cta, tid);

    const uint32_t run_count = args.verify_ctrl->run_count;
    for (uint32_t task = cta; task < run_count * 40u; task += active_grid_size()) {
        const uint32_t r_idx = task / 40u;
        const uint32_t ch = (task - r_idx * 40u) * kThreads + tid;
        const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
        if (run_slot >= args.ple_conv_max_sequences || args.ple_conv_state_base == nullptr) continue;
        bf16_t* state = args.ple_conv_state_base +
            static_cast<uint64_t>(run_slot) * args.ple_conv_slot_stride +
            static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_layer_stride;
        float hist[kQwen4FlashNextPleConvHist];
#pragma unroll
        for (uint32_t i = 0u; i < kQwen4FlashNextPleConvHist; ++i)
            hist[i] = bf16_ptr(state + static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch);
        const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_ple_conv].device_ptr) +
                           static_cast<uint64_t>(ch) * 4u;
        const float w0 = bf16_ptr(cw + 0u), w1 = bf16_ptr(cw + 1u);
        const float w2 = bf16_ptr(cw + 2u), w3 = bf16_ptr(cw + 3u);
        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
            const uint32_t m = m_beg + k_i;
            if (args.ple_conv_history_store != nullptr && m < args.ple_conv_history_rows) {
                bf16_t* hp = args.ple_conv_history_store +
                    static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_history_state_stride +
                    static_cast<uint64_t>(m) * args.ple_conv_history_stride * kQwen4FlashNextPleConvHist;
#pragma unroll
                for (uint32_t i = 0u; i < kQwen4FlashNextPleConvHist; ++i) {
                    hp[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i]);
                }
            }
            const float x = bf16_ptr(ple_bf16(m, kQwen4FlashNextVerifyPleOffConvNorm) + ch);
            const float y = w0 * hist[0] + w1 * hist[3] + w2 * hist[6] + w3 * x;
            ple_bf16(m, kQwen4FlashNextVerifyPleOffShortConv)[ch] = to_bf16(y / (1.0f + expf(-y)));
#pragma unroll
            for (uint32_t i = 0u; i + 1u < kQwen4FlashNextPleConvHist; ++i) hist[i] = hist[i + 1u];
            hist[kQwen4FlashNextPleConvHist - 1u] = x;
        }
#pragma unroll
        for (uint32_t i = 0u; i < kQwen4FlashNextPleConvHist; ++i)
            state[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i]);
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    for (uint32_t task = cta; task < m_count * 40u; task += active_grid_size()) {
        const uint32_t m = task / 40u;
        const uint32_t ch = (task - m * 40u) * kThreads + tid;
        const float out_val = __bfloat162float(__float2bfloat16(
            bf16_ptr(ple_bf16(m, kQwen4FlashNextVerifyPleOffBcast) + ch) +
            bf16_ptr(ple_bf16(m, kQwen4FlashNextVerifyPleOffShortConv) + ch)));
        hyper_nxt[m * kW + ch] = to_bf16(bf16_ptr(hyper_cur + m * kW + ch) + out_val);
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

template <uint32_t kTpSize = 4u>
__device__ __forceinline__ void run_gdn_core_verify(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    uint32_t m_count,
    uint64_t& next_epoch,
    FlashNextVerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    uint8_t* gdn_base = args.scratch + kQwen4FlashNextVerifyOffUnion;
    constexpr uint32_t gdn_val_heads = kQwen4FlashNextGdnValHeads / kTpSize;
    constexpr uint32_t gdn_key_feat = (kQwen4FlashNextGdnKeyHeads / kTpSize) * 128u;
    constexpr uint32_t qk_ctas = (2u * gdn_key_feat) >> 8u;
    constexpr uint32_t k_cta_start = qk_ctas >> 1u;
    constexpr uint32_t conv_ctas = (2u * gdn_key_feat + gdn_val_heads * 128u) >> 8u;
    auto gdn_bf16 = [&](uint32_t m, size_t off) -> bf16_t* {
        return reinterpret_cast<bf16_t*>(gdn_base + m * kQwen4FlashNextVerifyGdnTokStride + off);
    };
    auto gdn_f32 = [&](uint32_t m, size_t off) -> float* {
        return reinterpret_cast<float*>(gdn_base + m * kQwen4FlashNextVerifyGdnTokStride + off);
    };

    const uint32_t run_count = args.verify_ctrl->run_count;
    const uint32_t conv_tasks = run_count * conv_ctas;
    for (uint32_t tc = cta; tc < conv_tasks; tc += active_grid_size()) {
        const uint32_t r_idx = tc / conv_ctas;
        const uint32_t sub_cta = tc - r_idx * conv_ctas;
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
        const float w0 = bf16_ptr(cw + 0u), w1 = bf16_ptr(cw + 1u);
        const float w2 = bf16_ptr(cw + 2u), w3 = bf16_ptr(cw + 3u);
        const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
        const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
        for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
            const uint32_t m = m_beg + k_i;
            const bf16_t x_b = gdn_bf16(m, kQwen4FlashNextVerifyGdnOffQkv)[ch];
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
                gdn_bf16(m, kQwen4FlashNextVerifyGdnOffAct)[ch] = act_bf;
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
                float* dst = gdn_f32(m, is_k ? kQwen4FlashNextVerifyGdnOffNk : kQwen4FlashNextVerifyGdnOffNq) +
                             head * kQwen4FlashNextGdnHeadDim;
                dst[d] = (xf * inv) * post;
                lds_barrier();
            }
        }
        cstate[ch] = to_bf16(s0);
        cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s1);
        cstate[2ull * args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const uint32_t gdn_rec_ctas = gdn_val_heads * 4u;
    for (uint32_t gr = cta; gr < run_count * gdn_rec_ctas; gr += active_grid_size()) {
        const uint32_t r_idx = gr / gdn_rec_ctas;
        const uint32_t g_cta = gr - r_idx * gdn_rec_ctas;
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
        const uint32_t qk_head = v_head / kGdnRep;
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
            const bf16_t* b_buf = gdn_bf16(m, kQwen4FlashNextVerifyGdnOffAB);
            const bf16_t* a_buf = b_buf + gdn_val_heads;
            if (tid == 0u) {
                const float bv = bf16_ptr(b_buf + v_head);
                const float av = bf16_ptr(a_buf + v_head);
                s.u.gdn.beta = 1.0f / (1.0f + __expf(-bv));
                s.u.gdn.d_t = __expf(neg_exp_a * __logf(1.0f + __expf(av + dt_b)));
            }
            const float* __restrict__ k_row = gdn_f32(m, kQwen4FlashNextVerifyGdnOffNk) + qk_head * kWk;
            const float* __restrict__ q_row = gdn_f32(m, kQwen4FlashNextVerifyGdnOffNq) + qk_head * kWk;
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
            const bf16_t* vp = gdn_bf16(m, kQwen4FlashNextVerifyGdnOffAct) +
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
                    gdn_f32(m, kQwen4FlashNextVerifyGdnOffRec) + v_head * 128u + v0 + lane_v4 * 4u) = out4;
                if (args.gdn_compact_delta != nullptr) {
                    const uint64_t off =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_delta_layer_stride +
                        static_cast<uint64_t>(m) * (gdn_val_heads * 128u) +
                        static_cast<uint64_t>(v_head) * 128u + v0 + lane_v4 * 4u;
                    *reinterpret_cast<float4*>(args.gdn_compact_delta + off) = delta;
                }
            }

            const bool write_anchor =
                (args.gdn_defer_state_store == 2u) && (k_i == 0u) &&
                (m_len <= 8u) && (d_t >= 0.85f) && isfinite(d_t);
            if (vg == 0u) {
                if (tid == 0u && args.gdn_compact_a != nullptr) {
                    const uint64_t aoff =
                        static_cast<uint64_t>(ld.state_index) * args.gdn_compact_a_layer_stride +
                        static_cast<uint64_t>(m) * gdn_val_heads + v_head;
                    args.gdn_compact_a[aoff] = write_anchor ? -d_t : d_t;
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
                if (write_anchor) {
                    const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                    store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                        state_head_g + static_cast<size_t>(kk) * 128u), s_reg[r]);
                }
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
    for (uint32_t g_cta = cta * 8u + warp_g; g_cta < total_g; g_cta += active_grid_size() * 8u) {
        const uint32_t m = g_cta / gdn_val_heads;
        const uint32_t v_head = g_cta - m * gdn_val_heads;
        const float* rv = gdn_f32(m, kQwen4FlashNextVerifyGdnOffRec) + v_head * 128u;
        const bf16_t* zv = gdn_bf16(m, kQwen4FlashNextVerifyGdnOffZ) + v_head * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
        bf16_t* dst = gdn_bf16(m, kQwen4FlashNextVerifyGdnOffGated) + v_head * 128u;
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
            uint32_t* q_codes = reinterpret_cast<uint32_t*>(args.scratch + kQwen4FlashNextVerifyOffQCodes);
            float* q_scales = reinterpret_cast<float*>(args.scratch + kQwen4FlashNextVerifyOffQScales);
            q_codes[g_cta * 32u + lane_g] = packed;
            if (lane_g == 0u) q_scales[g_cta] = qsc;
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

}
