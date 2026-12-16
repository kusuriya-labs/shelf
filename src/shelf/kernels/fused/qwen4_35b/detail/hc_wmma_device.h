#pragma once
#include "common_device.h"

namespace shelf::kernel {

__device__ __forceinline__ void hc_inject_partials_m(
    const runtime::WeightSlot& inject_w,
    const bf16_t* normed_m,
    float* q_scales,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (uniform_bool(m_count <= kQwen4_35bHcFastMaxM)) {
        hc_inject_partials_vec_m(
            inject_w, normed_m, q_scales, kQwen4_35bVerifyInjectScaleOff, m_count, cta, tid);
        return;
    }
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
    hc_inject_finish_warp_common(
        q_scales, kQwen4_35bVerifyInjectScaleOff, inject_out, 256u, m, tid);
}

__device__ __forceinline__ void hc_down_fast_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    bf16_t* out_base,
    float* yprime_split,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    hc_down_fast_common_m<kQwen4_35bHcFastMaxM, false>(
        lw, in_base, out_base, yprime_split, m_count, s, cta, tid);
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

template <uint32_t kChunkTiles, bool kFuseYprime>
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
    ConstGlobalPtr<uint8_t> wc_row = is_i8 ? as_global(
        static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(w_row_idx) * kW) : nullptr;
    ConstGlobalPtr<uint16_t> ws_row = is_i8 ? as_global(
        static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(w_row_idx) * 256u) : nullptr;
    ConstGlobalPtr<bf16_t> in_g = as_global(in_base);
    const uint32_t num_tiles = (m_count + 15u) >> 4u;
    const uint32_t g0 = (cta_ks * 8u + warp) * 4u;
    bf16_t* w_lds = s.u.exl3.w_lds + warp * (16u * kWLdsStride);
    float sw_arr[4];
    if (is_i8) {
        const u32x2_t ws_pack = *reinterpret_cast<ConstGlobalPtr<u32x2_t>>(ws_row + g0);
        sw_arr[0] = f16_bits_to_f32(ws_pack[0] & 0xFFFFu);
        sw_arr[1] = f16_bits_to_f32(ws_pack[0] >> 16u);
        sw_arr[2] = f16_bits_to_f32(ws_pack[1] & 0xFFFFu);
        sw_arr[3] = f16_bits_to_f32(ws_pack[1] >> 16u);
    }

#pragma clang loop unroll(disable)
    for (uint32_t t0 = 0u; t0 < num_tiles; t0 += kChunkTiles) {
        const uint32_t chunk_tiles = (num_tiles - t0) > kChunkTiles ? kChunkTiles : (num_tiles - t0);
        f32x8_t acc[kChunkTiles];
#pragma unroll
        for (uint32_t t = 0u; t < kChunkTiles; ++t) {
            acc[t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

        if (is_i8) {
            uint4 w_cur = load_nt_u4(wc_row + g0 * 32u + k_half * 16u);
#pragma clang loop unroll(disable)
            for (uint32_t g_i = 0u; g_i < 4u; ++g_i) {
                const uint32_t ks0 = (g0 + g_i) * 32u;
                const uint32_t ks1 = ks0 + 16u;
                uint4 w_nxt{};
                if (g_i + 1u < 4u) {
                    w_nxt = load_nt_u4(wc_row + (ks0 + 32u) + k_half * 16u);
                }
                const uint32_t send0 = (k_half == 0u) ? w_cur.y : w_cur.x;
                const uint32_t send1 = (k_half == 0u) ? w_cur.w : w_cur.z;
                const uint32_t peer0 = __shfl_xor(send0, 16, 32);
                const uint32_t peer1 = __shfl_xor(send1, 16, 32);
                const uint32_t a0_c0 = (k_half == 0u) ? w_cur.x : peer0;
                const uint32_t a0_c1 = (k_half == 0u) ? w_cur.z : peer1;
                const uint32_t a1_c0 = (k_half == 0u) ? peer0 : w_cur.y;
                const uint32_t a1_c1 = (k_half == 0u) ? peer1 : w_cur.w;
                const short8_t aw0 = hc_unpack_i8x8_to_short8(a0_c0, a0_c1);
                const short8_t aw1 = hc_unpack_i8x8_to_short8(a1_c0, a1_c1);
                const float sw = sw_arr[g_i];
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
                        for (uint32_t j = 0u; j < 8u; ++j) acc[t][j] = __fmaf_rn(ga[j], sw, acc[t][j]);
                    }
                }
                w_cur = w_nxt;
            }
        } else {
#pragma clang loop unroll(disable)
            for (uint32_t g = g0; g < g0 + 4u; ++g) {
                const uint32_t ks0 = g * 32u;
                const uint32_t ks1 = ks0 + 16u;
                const short8_t w0 = load_nt_s8(wbf_tile + static_cast<uint64_t>(r_sub) * kW + ks0 + c_vec);
                const short8_t w1 = load_nt_s8(wbf_tile + static_cast<uint64_t>(r_sub + 8u) * kW + ks0 + c_vec);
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

        if constexpr (kFuseYprime) {
            if (!is_i8) lds_barrier();
            float* lds = s.u.exl3.accum + warp * 256u + lane * 8u;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) lds[j] = acc[0][j];
            lds_barrier();
            const uint32_t m = tid >> 4u;
            const uint32_t o_in = tid & 15u;
            if (m < m_count) {
                const uint32_t src_idx = is_i8
                    ? ((((m >> 3u) << 4u) | o_in) * 8u + (m & 7u))
                    : ((((o_in >> 3u) << 4u) | m) * 8u + (o_in & 7u));
                float sum = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < 8u; ++w) sum += s.u.exl3.accum[w * 256u + src_idx];
                yprime_split[(m * 8u + cta_ks) * 256u + out_tile * 16u + o_in] = sum;
            }
        } else {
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
    }
    if constexpr (!kFuseYprime) {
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
    } else {
        (void)out_base;
        (void)ctrl;
        (void)next_epoch;
    }
}

__device__ __forceinline__ void hc_down_wmma_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    bf16_t* out_base,
    float* yprime_split,
    uint32_t m_count,
    bool fuse_yprime,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (fuse_yprime) {
        hc_down_wmma_m_impl<1u, true>(lw, in_base, out_base, yprime_split, m_count, ctrl, next_epoch, s, cta, tid);
    } else if (m_count <= 16u) {
        hc_down_wmma_m_impl<1u, false>(lw, in_base, out_base, yprime_split, m_count, ctrl, next_epoch, s, cta, tid);
    } else {
        hc_down_wmma_m_impl<3u, false>(lw, in_base, out_base, yprime_split, m_count, ctrl, next_epoch, s, cta, tid);
    }
}

template <uint32_t kChunkTiles, bool kFuseYprime>
__device__ __forceinline__ void hc_up_mix_wmma_m_impl(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const float* yprime_split,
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
    const bool is_i8 = kFuseYprime ? true : uniform_bool(up_w.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> wbf_tile = is_i8 ? nullptr : as_global(
        static_cast<const bf16_t*>(up_w.payload.bf16.data) + static_cast<uint64_t>(tile_row0) * 256u);
    ConstGlobalPtr<uint8_t> wc_row = is_i8 ? as_global(
        static_cast<const uint8_t*>(up_w.payload.block.codes) + static_cast<uint64_t>(w_row_idx) * 256u) : nullptr;
    ConstGlobalPtr<uint16_t> ws_row = is_i8 ? as_global(
        static_cast<const uint16_t*>(up_w.payload.block.scales) + static_cast<uint64_t>(w_row_idx) * 8u) : nullptr;
    ConstGlobalPtr<bf16_t> hcl_g = as_global(hc_low);
    bf16_t* hcl_lds = reinterpret_cast<bf16_t*>(s.u.exl3.accum);
    const uint32_t num_tiles = (m_count + 15u) >> 4u;
    const uint32_t g0 = k_sp * 4u;
    bf16_t* w_lds = s.u.exl3.w_lds + warp * (16u * kWLdsStride);
    float sw_arr[4];
    if (is_i8) {
        const u32x2_t ws_pack = *reinterpret_cast<ConstGlobalPtr<u32x2_t>>(ws_row + g0);
        sw_arr[0] = f16_bits_to_f32(ws_pack[0] & 0xFFFFu);
        sw_arr[1] = f16_bits_to_f32(ws_pack[0] >> 16u);
        sw_arr[2] = f16_bits_to_f32(ws_pack[1] & 0xFFFFu);
        sw_arr[3] = f16_bits_to_f32(ws_pack[1] >> 16u);
    }

    if constexpr (kFuseYprime) {
        for (uint32_t m = 0u; m < m_count; ++m) {
            float tot = 0.0f;
#pragma unroll
            for (uint32_t sp = 0u; sp < 8u; ++sp) {
                tot += yprime_split[(m * 8u + sp) * 256u + tid];
            }
            const float raw = __bfloat162float(__float2bfloat16(tot));
            const float v = raw * (1.0f / static_cast<float>(kHc));
            hcl_lds[m * 256u + tid] = to_bf16(v / (1.0f + __expf(-v)));
        }
        lds_barrier();
    } else {
        (void)yprime_split;
    }

#pragma clang loop unroll(disable)
    for (uint32_t t0 = 0u; t0 < num_tiles; t0 += kChunkTiles) {
        const uint32_t chunk_tiles = (num_tiles - t0) > kChunkTiles ? kChunkTiles : (num_tiles - t0);
        f32x8_t acc[kChunkTiles];
#pragma unroll
        for (uint32_t t = 0u; t < kChunkTiles; ++t) {
            acc[t] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }

        if (is_i8) {
            uint4 w_cur = load_nt_u4(wc_row + g0 * 32u + k_half * 16u);
#pragma clang loop unroll(disable)
            for (uint32_t g_i = 0u; g_i < 4u; ++g_i) {
                const uint32_t ks0 = (g0 + g_i) * 32u;
                const uint32_t ks1 = ks0 + 16u;
                uint4 w_nxt{};
                if (g_i + 1u < 4u) {
                    w_nxt = load_nt_u4(wc_row + (ks0 + 32u) + k_half * 16u);
                }
                const uint32_t send0 = (k_half == 0u) ? w_cur.y : w_cur.x;
                const uint32_t send1 = (k_half == 0u) ? w_cur.w : w_cur.z;
                const uint32_t peer0 = __shfl_xor(send0, 16, 32);
                const uint32_t peer1 = __shfl_xor(send1, 16, 32);
                const uint32_t a0_c0 = (k_half == 0u) ? w_cur.x : peer0;
                const uint32_t a0_c1 = (k_half == 0u) ? w_cur.z : peer1;
                const uint32_t a1_c0 = (k_half == 0u) ? peer0 : w_cur.y;
                const uint32_t a1_c1 = (k_half == 0u) ? peer1 : w_cur.w;
                const short8_t aw0 = hc_unpack_i8x8_to_short8(a0_c0, a0_c1);
                const short8_t aw1 = hc_unpack_i8x8_to_short8(a1_c0, a1_c1);
                const float sw = sw_arr[g_i];
#pragma unroll
                for (uint32_t t = 0u; t < kChunkTiles; ++t) {
                    if (kChunkTiles == 1u || t < chunk_tiles) {
                        const uint32_t m_idx = (t0 + t) * 16u + lane_low4;
                        const bool m_ok = (m_idx < m_count);
                        short8_t bx0;
                        short8_t bx1;
                        if constexpr (kFuseYprime) {
                            const bf16_t* xrow = hcl_lds + (m_ok ? m_idx : 0u) * 256u;
                            bx0 = m_ok ? load_bf16_wmma_frag(xrow, ks0, k_half)
                                       : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                            bx1 = m_ok ? load_bf16_wmma_frag(xrow, ks1, k_half)
                                       : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        } else {
                            ConstGlobalPtr<bf16_t> xrow = hcl_g + static_cast<uint64_t>(m_ok ? m_idx : 0u) * 256u;
                            bx0 = m_ok ? load_bf16_wmma_frag_g(xrow, ks0, k_half)
                                       : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                            bx1 = m_ok ? load_bf16_wmma_frag_g(xrow, ks1, k_half)
                                       : short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                        }
                        f32x8_t ga{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                        ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx0, aw0, ga);
                        ga = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(bx1, aw1, ga);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) acc[t][j] = __fmaf_rn(ga[j], sw, acc[t][j]);
                    }
                }
                w_cur = w_nxt;
            }
        } else {
#pragma clang loop unroll(disable)
            for (uint32_t g = g0; g < g0 + 4u; ++g) {
                const uint32_t ks0 = g * 32u;
                const uint32_t ks1 = ks0 + 16u;
                const short8_t w0 = load_nt_s8(wbf_tile + static_cast<uint64_t>(r_sub) * 256u + ks0 + c_vec);
                const short8_t w1 = load_nt_s8(wbf_tile + static_cast<uint64_t>(r_sub + 8u) * 256u + ks0 + c_vec);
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
                        mix_acc = __fmaf_rn(g, bf16_ptr(normed + (m0 + m) * kW + hh * kH + i_base + o_in), mix_acc);
                    }
                    mixed_out[(m0 + m) * kH + i_base + o_in] = to_bf16(mix_acc * (1.0f / static_cast<float>(kHc)));
                }
                if constexpr (kChunkTiles > 1u) lds_barrier();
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
    const float* yprime_split,
    const bf16_t* normed,
    const float* q_scales,
    bf16_t* inject_out,
    bf16_t* mixed_out,
    bool with_inject,
    uint32_t m_count,
    bool fuse_yprime,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (fuse_yprime) {
        hc_up_mix_wmma_m_impl<1u, true>(up_w, hc_low, yprime_split, normed, q_scales, inject_out, mixed_out,
                                        with_inject, m_count, s, cta, tid);
    } else if (m_count <= 16u) {
        hc_up_mix_wmma_m_impl<1u, false>(up_w, hc_low, yprime_split, normed, q_scales, inject_out, mixed_out,
                                         with_inject, m_count, s, cta, tid);
    } else {
        hc_up_mix_wmma_m_impl<3u, false>(up_w, hc_low, yprime_split, normed, q_scales, inject_out, mixed_out,
                                         with_inject, m_count, s, cta, tid);
    }
}

__device__ __forceinline__ void hc_up_mix_fast_m(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const float* yprime_split,
    const bf16_t* normed,
    const float* q_scales,
    bf16_t* inject_out,
    bf16_t* mixed_out,
    bool with_inject,
    uint32_t m_count,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    hc_up_mix_fast_common_m<kQwen4_35bHcFastMaxM, false>(
        up_w, hc_low, yprime_split, normed, q_scales, kQwen4_35bVerifyInjectScaleOff,
        inject_out, 256u, mixed_out, with_inject, m_count, s, cta, tid);
}

}
