#pragma once
#include "common_device.h"
#include <shelf/quantization/codec/e4m3_detail.h>

namespace shelf::kernel::flashnext_detail {

__device__ __forceinline__ uint8_t fn_cvt_fp8_e4m3(float v) {
    const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    return static_cast<uint8_t>(__hip_cvt_float_to_fp8(clamped, __HIP_SATFINITE, __HIP_E4M3));
}

__device__ __forceinline__ void fn_unpack_fp8_4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const auto p0 = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const auto p1 = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    f0 = p0[0]; f1 = p0[1]; f2 = p1[0]; f3 = p1[1];
#else
    f0 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w & 0xFFu));
    f1 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 8u) & 0xFFu));
    f2 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 16u) & 0xFFu));
    f3 = ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 24u) & 0xFFu));
#endif
}

template <typename SharedT>
__device__ __forceinline__ void qsa_mk_store_pooled_block(
    const state::QsaKeyStatePoolDeviceView& qsa,
    uint32_t slot, uint32_t state_index, uint32_t pool_cnt,
    float val, SharedT& s, uint32_t tid) {
    uint64_t blk_idx =
        (static_cast<uint64_t>(slot) * qsa.num_qsa_states + state_index) *
            qsa.max_blocks + pool_cnt;
    asm("" : "+v"(blk_idx));
    uint32_t dt = static_cast<uint32_t>(qsa.index_dtype);
    asm("" : "+v"(dt));
    if (dt == detail::qsa::kQsaIndexBf16) {
        if (tid < 128u) qsa.pooled_base[blk_idx * 128u + tid] = to_bf16(val);
        return;
    }
    uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(qsa.pooled_base) + blk_idx * 128u;
    asm("" : "+v"(dst_u8));
    val = isfinite(val) ? val : 0.0f;
    const float max_abs = block_reduce_max_256(tid < 128u ? fabsf(val) : 0.0f, s, tid);
    if (tid < 128u) {
        uint16_t scale_bits = 0u;
        float inv_scale = 1.0f;
        detail::qsa::qsa_make_fp16_scale(max_abs, scale_bits, inv_scale);
        dst_u8[tid] = detail::qsa::qsa_encode_int8(val * inv_scale);
        if (tid == 0u) {
            uint16_t* sp = qsa.pooled_scales_base + blk_idx;
            asm("" : "+v"(sp));
            *sp = scale_bits;
        }
    }
}

__device__ __forceinline__ void qsa_mk_update_coarse_block(
    const state::QsaKeyStatePoolDeviceView& qsa,
    uint32_t slot, uint32_t state_index, uint32_t pool_cnt,
    uint32_t tid) {
    if (qsa.coarse_base == nullptr || (pool_cnt & 15u) != 0u) return;
    const uint32_t cg = (pool_cnt >> 4u) - 1u;
    if (cg >= qsa.max_coarse_blocks) return;
    __threadfence_block();
    lds_barrier();
    if (tid < 128u) {
        const uint64_t pooled_elem_off =
            static_cast<uint64_t>(slot) * qsa.pooled_slot_stride +
            static_cast<uint64_t>(state_index) * qsa.pooled_layer_stride;
        const uint32_t idx_dt = static_cast<uint32_t>(qsa.index_dtype);
        const bf16_t* pooled = idx_dt == detail::qsa::kQsaIndexBf16
            ? (qsa.pooled_base + pooled_elem_off)
            : reinterpret_cast<const bf16_t*>(
                  reinterpret_cast<const uint8_t*>(qsa.pooled_base) + pooled_elem_off);
        const uint16_t* scales_layer = qsa.pooled_scales_base != nullptr
            ? (qsa.pooled_scales_base +
               (static_cast<uint64_t>(slot) * qsa.num_qsa_states + state_index) *
                   qsa.max_blocks)
            : nullptr;
        bf16_t* coarse_layer = qsa.coarse_base +
            static_cast<uint64_t>(slot) * qsa.coarse_slot_stride +
            static_cast<uint64_t>(state_index) * qsa.coarse_layer_stride;
        const uint32_t b0 = cg << 4u;
        float kmax = detail::qsa::qsa_load_pooled_elem(pooled, scales_layer, b0, 128u, idx_dt, tid);
        float kmin = kmax;
        for (uint32_t bi = 1u; bi < 16u; ++bi) {
            const float kv = detail::qsa::qsa_load_pooled_elem(
                pooled, scales_layer, b0 + bi, 128u, idx_dt, tid);
            kmax = fmaxf(kmax, kv);
            kmin = fminf(kmin, kv);
        }
        bf16_t* cdst = coarse_layer + static_cast<uint64_t>(cg) * 256u;
        cdst[tid] = to_bf16(kmax);
        cdst[128u + tid] = to_bf16(kmin);
    }
}

template <typename SharedT>
__device__ __forceinline__ void qsa_pick_bin_and_zero(
    uint32_t* hist,
    uint32_t num_bins,
    uint32_t bins_per_thread,
    uint32_t shift,
    uint32_t rem_in,
    Qwen4FlashNextCtrl* ctrl,
    SharedT& s,
    uint32_t tid) {
    uint32_t local_cnt = 0u;
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        local_cnt += hist[(num_bins - 1u) - (tid * bins_per_thread + k)];
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t w_incl = local_cnt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t v = __shfl_up(w_incl, off, 32);
        if (lane >= off) w_incl += v;
    }
    if (lane == 31u) s.red[warp] = w_incl;
    lds_barrier();
    if (warp == 0u) {
        uint32_t ws = (lane < 8u) ? s.red[lane] : 0u;
#pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t v = __shfl_up(ws, off, 32);
            if (lane >= off) ws += v;
        }
        if (lane < 8u) s.red[8u + lane] = ws;
    }
    lds_barrier();
    const uint32_t warp_base = (warp > 0u) ? s.red[8u + warp - 1u] : 0u;
    const uint32_t incl = warp_base + w_incl;
    const uint32_t excl = incl - local_cnt;
    if (excl < rem_in && incl >= rem_in) {
        uint32_t r = rem_in - excl;
        for (uint32_t k = 0u; k < bins_per_thread; ++k) {
            const uint32_t bin = (num_bins - 1u) - (tid * bins_per_thread + k);
            const uint32_t c = hist[bin];
            if (c >= r) {
                if (shift == 20u) ctrl->qsa_select_threshold = bin << 20u;
                else ctrl->qsa_select_threshold |= bin << shift;
                ctrl->qsa_selected_count = r;
                break;
            }
            r -= c;
        }
    }
    __syncthreads();
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        hist[tid * bins_per_thread + k] = 0u;
    }
}

template <typename SharedT>
__device__ __forceinline__ void qsa_pick_bin_and_zero_ptr(
    uint32_t* hist,
    uint32_t num_bins,
    uint32_t bins_per_thread,
    uint32_t shift,
    uint32_t rem_in,
    uint32_t* thresh_out,
    uint32_t* rem_out,
    SharedT& s,
    uint32_t tid) {
    uint32_t local_cnt = 0u;
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        local_cnt += hist[(num_bins - 1u) - (tid * bins_per_thread + k)];
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t w_incl = local_cnt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t v = __shfl_up(w_incl, off, 32);
        if (lane >= off) w_incl += v;
    }
    if (lane == 31u) s.red[warp] = __uint_as_float(w_incl);
    lds_barrier();
    if (warp == 0u) {
        uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t v = __shfl_up(ws, off, 32);
            if (lane >= off) ws += v;
        }
        if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
    }
    lds_barrier();
    const uint32_t total = __float_as_uint(s.red[15u]);
    const uint32_t warp_base = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
    const uint32_t incl = warp_base + w_incl;
    const uint32_t excl = incl - local_cnt;
    if (total < rem_in) {
        if (tid == 0u) {
            if (shift == 20u) *thresh_out = 0u;
            *rem_out = rem_in - total;
        }
    } else if (excl < rem_in && incl >= rem_in) {
        uint32_t r = rem_in - excl;
        for (uint32_t k = 0u; k < bins_per_thread; ++k) {
            const uint32_t bin = (num_bins - 1u) - (tid * bins_per_thread + k);
            const uint32_t c = hist[bin];
            if (c >= r) {
                if (shift == 20u) *thresh_out = bin << 20u;
                else *thresh_out |= bin << shift;
                *rem_out = r;
                break;
            }
            r -= c;
        }
    }
    __syncthreads();
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        hist[tid * bins_per_thread + k] = 0u;
    }
}

template <typename SharedT>
__device__ __forceinline__ void qsa_pick_bin_local(
    const uint32_t* hist,
    uint32_t num_bins,
    uint32_t bins_per_thread,
    uint32_t shift,
    uint32_t prefix_in,
    uint32_t rem_in,
    uint32_t& prefix_out,
    uint32_t& rem_out,
    SharedT& s,
    uint32_t tid) {
    uint32_t local_cnt = 0u;
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        local_cnt += hist[(num_bins - 1u) - (tid * bins_per_thread + k)];
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t w_incl = local_cnt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t v = __shfl_up(w_incl, off, 32);
        if (lane >= off) w_incl += v;
    }
    if (lane == 31u) s.red[warp] = __uint_as_float(w_incl);
    lds_barrier();
    if (warp == 0u) {
        uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t v = __shfl_up(ws, off, 32);
            if (lane >= off) ws += v;
        }
        if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
    }
    lds_barrier();
    const uint32_t warp_base = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
    const uint32_t incl = warp_base + w_incl;
    const uint32_t excl = incl - local_cnt;
    if (excl < rem_in && incl >= rem_in) {
        uint32_t r = rem_in - excl;
        for (uint32_t k = 0u; k < bins_per_thread; ++k) {
            const uint32_t bin = (num_bins - 1u) - (tid * bins_per_thread + k);
            const uint32_t c = hist[bin];
            if (c >= r) {
                s.red[16u] = __uint_as_float(shift == 20u ? (bin << 20u) : (prefix_in | (bin << shift)));
                s.red[17u] = __uint_as_float(r);
                break;
            }
            r -= c;
        }
    }
    lds_barrier();
    prefix_out = __float_as_uint(s.red[16u]);
    rem_out = __float_as_uint(s.red[17u]);
    lds_barrier();
}

template <typename SharedT>
__device__ __forceinline__ void qsa_cta_local_topk(
    const uint32_t* row_scores,
    uint32_t visible_blocks,
    uint32_t complete,
    uint32_t max_blocks,
    uint32_t top_k,
    uint32_t* dst_blocks,
    uint32_t* dst_cnt,
    SharedT& s,
    uint32_t tid) {
    const uint32_t limit = top_k < kQwen4FlashNextIdxTopK ? top_k : kQwen4FlashNextIdxTopK;
    const uint32_t eff_top_k = limit < visible_blocks ? limit : visible_blocks;
    if (eff_top_k == 0u) {
        if (tid == 0u) {
            uint32_t sel_cnt = 0u;
            if (complete < max_blocks && sel_cnt < kQwen4FlashNextIdxTopK + 1u) {
                dst_blocks[sel_cnt++] = complete;
            }
            *dst_cnt = sel_cnt;
        }
        return;
    }

    for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
    lds_barrier();
    for (uint32_t blk = tid; blk < visible_blocks; blk += kThreads) {
        atomicAdd(&s.u.sel.hist[(row_scores[blk] >> 20u) & 0x7FFu], 1u);
    }
    lds_barrier();
    uint32_t prefix = 0u;
    uint32_t rem = eff_top_k;
    qsa_pick_bin_local(s.u.sel.hist, 2048u, 8u, 20u, 0u, rem, prefix, rem, s, tid);

    for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
    lds_barrier();
    for (uint32_t blk = tid; blk < visible_blocks; blk += kThreads) {
        const uint32_t bits = row_scores[blk];
        if ((bits & 0xFFF00000u) == prefix) {
            atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
        }
    }
    lds_barrier();
    qsa_pick_bin_local(s.u.sel.hist, 1024u, 4u, 10u, prefix, rem, prefix, rem, s, tid);

    for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
    lds_barrier();
    for (uint32_t blk = tid; blk < visible_blocks; blk += kThreads) {
        const uint32_t bits = row_scores[blk];
        if ((bits & 0xFFFFFC00u) == prefix) {
            atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
        }
    }
    lds_barrier();
    uint32_t thresh = 0u;
    uint32_t eq_rem = 0u;
    qsa_pick_bin_local(s.u.sel.hist, 1024u, 4u, 0u, prefix, rem, thresh, eq_rem, s, tid);

    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;
    uint32_t out_base = 0u;
    uint32_t eq_left = eq_rem;
    for (uint32_t chunk = 0u; chunk < visible_blocks; chunk += kThreads) {
        const uint32_t blk = chunk + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (blk < visible_blocks) {
            const uint32_t bits = row_scores[blk];
            is_gt = (bits > thresh) ? 1u : 0u;
            is_eq = (bits == thresh) ? 1u : 0u;
        }
        const uint32_t gt_mask = static_cast<uint32_t>(__ballot(is_gt != 0u));
        const uint32_t eq_mask = static_cast<uint32_t>(__ballot(is_eq != 0u));
        const uint32_t w_gt_excl = __popc(gt_mask & lane_mask);
        const uint32_t w_eq_excl = __popc(eq_mask & lane_mask);
        if (lane == 0u) {
            s.red[warp] = __uint_as_float((__popc(gt_mask) << 16u) | __popc(eq_mask));
        }
        lds_barrier();
        if (warp == 0u) {
            uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
            for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                const uint32_t v = __shfl_up(ws, off, 32);
                if (lane >= off) ws += v;
            }
            if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
        }
        lds_barrier();
        const uint32_t wbase = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
        const uint32_t gt_excl = (wbase >> 16u) + w_gt_excl;
        const uint32_t eq_excl = (wbase & 0xFFFFu) + w_eq_excl;
        const uint32_t tot = __float_as_uint(s.red[15u]);
        const uint32_t chunk_gt = tot >> 16u;
        const uint32_t chunk_eq = tot & 0xFFFFu;
        const uint32_t chunk_eq_taken = (chunk_eq < eq_left) ? chunk_eq : eq_left;
        if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_left)) {
            const uint32_t eq_before_me = (eq_excl < eq_left) ? eq_excl : eq_left;
            const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
            if (dst_idx < kQwen4FlashNextIdxTopK + 1u) {
                dst_blocks[dst_idx] = blk;
            }
        }
        out_base += chunk_gt + chunk_eq_taken;
        eq_left -= chunk_eq_taken;
        lds_barrier();
    }
    if (tid == 0u) {
        uint32_t sel_cnt = eff_top_k;
        if (sel_cnt > visible_blocks) sel_cnt = visible_blocks;
        if (complete < max_blocks && sel_cnt < kQwen4FlashNextIdxTopK + 1u) {
            dst_blocks[sel_cnt++] = complete;
        }
        *dst_cnt = sel_cnt;
    }
}

__device__ __forceinline__ uint64_t rotg4_tiered_gvec(
    const Qwen4FlashNextMegakernelArgs& args,
    uint32_t state_index,
    uint32_t phys,
    uint32_t pt,
    uint32_t tok_in_pg,
    uint32_t kv_head,
    bool& is_host_out) {
    const uint32_t vram_pages =
        args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
    is_host_out = (args.k_rotg4_host_pool != nullptr) && (phys >= vram_pages);
    const uint32_t local_phys = is_host_out ? (phys - vram_pages) : phys;
    const uint32_t stride_pages = is_host_out ? args.rotg4_host_num_pages : vram_pages;
    return (static_cast<uint64_t>(state_index) * stride_pages + local_phys) *
               pt * args.rotg4_kv_heads +
           static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head;
}

__device__ __forceinline__ void rotg4_attn_step(
    const Qwen4FlashNextMegakernelArgs& args,
    uint32_t state_index,
    uint32_t kv_head,
    uint32_t lane,
    uint32_t g,
    uint32_t k_slot_bytes,
    uint64_t sink_elems_tok,
    uint64_t sink_elems_slot,
    uint32_t tok_in_pg,
    uint32_t sid,
    bool use_sink,
    const uint8_t* ks,
    const uint8_t* vs,
    float g4_lut,
    const float (&q_reg)[8],
    float& m_run,
    float& l_run,
    float (&o_acc)[8]) {
    float dot = 0.0f;
    float k_svec = 1.0f;
    uint64_t soff = 0ull;
    if (use_sink) {
        soff =
            static_cast<uint64_t>(state_index) * args.rotg4_sink_slots * sink_elems_slot +
            static_cast<uint64_t>(sid) * sink_elems_slot +
            static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
        uint16_t h[8];
        __builtin_memcpy(h, args.k_rotg4_sink_pool + soff, sizeof(h));
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dot = __fmaf_rn(q_reg[j], __half2float(__ushort_as_half(h[j])), dot);
        }
    } else {
        const uint64_t khdr = rot::load_rotg4_hdr(ks, k_slot_bytes);
        const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
        k_svec = rot::unpack_rotg4_eff_svec(khdr);
        const uint32_t rgu = rot::unpack_rotg4_rg(khdr, g);
        const float krg = (kmode != 0u)
            ? static_cast<float>(rgu)
            : (static_cast<float>(rgu) * rot::kInv63);
        const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[lane];
        if (args.rotg4_format.k_bits == 5u) {
            const uint32_t mw = reinterpret_cast<const uint32_t*>(ks + 128u)[g];
            const uint32_t m8 = (mw >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = rot::kG5F32[((kw4 >> (j * 4u)) & 0xFu) | (((m8 >> j) & 1u) << 4u)];
                dot = __fmaf_rn(q_reg[j], kv, dot);
            }
        } else if (kmode != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = static_cast<float>(static_cast<int>((kw4 >> (j * 4u)) & 0xFu) * 2 - 15);
                dot = __fmaf_rn(q_reg[j], kv, dot);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = __shfl(g4_lut, static_cast<int>((kw4 >> (j * 4u)) & 0xFu), 32);
                dot = __fmaf_rn(q_reg[j], kv, dot);
            }
        }
        dot *= krg;
    }

#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off, 32);
    dot *= k_svec;

    const float m_new = fmaxf(m_run, dot);
    const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
    const float p = __expf(dot - m_new);
    l_run = l_run * alpha + p;
    m_run = m_new;

    if (use_sink) {
        uint16_t h[8];
        __builtin_memcpy(h, args.v_rotg4_sink_pool + soff, sizeof(h));
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            o_acc[j] = __fmaf_rn(p, __half2float(__ushort_as_half(h[j])), o_acc[j] * alpha);
        }
    } else {
        const uint64_t vhdr = rot::load_rotg4_hdr(vs, 136u);
        const uint32_t vmode = rot::unpack_rotg4_mode(vhdr);
        const float v_svec = rot::unpack_rotg4_eff_svec(vhdr);
        const uint32_t rgu = rot::unpack_rotg4_rg(vhdr, g);
        const float vrg = (vmode != 0u)
            ? static_cast<float>(rgu)
            : (static_cast<float>(rgu) * rot::kInv63);
        const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[lane];
        const float pv_rg = (p * v_svec) * vrg;
        if (vmode != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float vv = static_cast<float>(static_cast<int>((vw4 >> (j * 4u)) & 0xFu) * 2 - 15);
                o_acc[j] = __fmaf_rn(pv_rg, vv, o_acc[j] * alpha);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float vv = __shfl(g4_lut, static_cast<int>((vw4 >> (j * 4u)) & 0xFu), 32);
                o_acc[j] = __fmaf_rn(pv_rg, vv, o_acc[j] * alpha);
            }
        }
    }
}

__device__ __forceinline__ void rotg4_attn_step_2h(
    const Qwen4FlashNextMegakernelArgs& args,
    uint32_t state_index,
    uint32_t kv_head,
    uint32_t lane,
    uint32_t g,
    uint32_t k_slot_bytes,
    uint64_t sink_elems_tok,
    uint64_t sink_elems_slot,
    uint32_t tok_in_pg,
    uint32_t sid,
    bool use_sink,
    const uint8_t* ks,
    const uint8_t* vs,
    float g4_lut,
    const float (&q_reg)[2][8],
    float (&m_run)[2],
    float (&l_run)[2],
    float (&o_acc)[2][8]) {
    float dot0 = 0.0f, dot1 = 0.0f;
    float k_svec = 1.0f;
    uint64_t soff = 0ull;
    if (use_sink) {
        soff =
            static_cast<uint64_t>(state_index) * args.rotg4_sink_slots * sink_elems_slot +
            static_cast<uint64_t>(sid) * sink_elems_slot +
            static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
        uint16_t h[8];
        __builtin_memcpy(h, args.k_rotg4_sink_pool + soff, sizeof(h));
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float kv = __half2float(__ushort_as_half(h[j]));
            dot0 = __fmaf_rn(q_reg[0][j], kv, dot0);
            dot1 = __fmaf_rn(q_reg[1][j], kv, dot1);
        }
    } else {
        const uint64_t khdr = rot::load_rotg4_hdr(ks, k_slot_bytes);
        const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
        k_svec = rot::unpack_rotg4_eff_svec(khdr);
        const uint32_t rgu = rot::unpack_rotg4_rg(khdr, g);
        const float krg = (kmode != 0u)
            ? static_cast<float>(rgu)
            : (static_cast<float>(rgu) * rot::kInv63);
        const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[lane];
        if (args.rotg4_format.k_bits == 5u) {
            const uint32_t mw = reinterpret_cast<const uint32_t*>(ks + 128u)[g];
            const uint32_t m8 = (mw >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = rot::kG5F32[((kw4 >> (j * 4u)) & 0xFu) | (((m8 >> j) & 1u) << 4u)];
                dot0 = __fmaf_rn(q_reg[0][j], kv, dot0);
                dot1 = __fmaf_rn(q_reg[1][j], kv, dot1);
            }
        } else if (kmode != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = static_cast<float>(static_cast<int>((kw4 >> (j * 4u)) & 0xFu) * 2 - 15);
                dot0 = __fmaf_rn(q_reg[0][j], kv, dot0);
                dot1 = __fmaf_rn(q_reg[1][j], kv, dot1);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = __shfl(g4_lut, static_cast<int>((kw4 >> (j * 4u)) & 0xFu), 32);
                dot0 = __fmaf_rn(q_reg[0][j], kv, dot0);
                dot1 = __fmaf_rn(q_reg[1][j], kv, dot1);
            }
        }
        dot0 *= krg;
        dot1 *= krg;
    }

#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        dot0 += __shfl_xor(dot0, off, 32);
        dot1 += __shfl_xor(dot1, off, 32);
    }
    dot0 *= k_svec;
    dot1 *= k_svec;

    const float m_new0 = fmaxf(m_run[0], dot0);
    const float alpha0 = (l_run[0] > 0.0f) ? __expf(m_run[0] - m_new0) : 0.0f;
    const float p0 = __expf(dot0 - m_new0);
    l_run[0] = l_run[0] * alpha0 + p0;
    m_run[0] = m_new0;

    const float m_new1 = fmaxf(m_run[1], dot1);
    const float alpha1 = (l_run[1] > 0.0f) ? __expf(m_run[1] - m_new1) : 0.0f;
    const float p1 = __expf(dot1 - m_new1);
    l_run[1] = l_run[1] * alpha1 + p1;
    m_run[1] = m_new1;

    if (use_sink) {
        uint16_t h[8];
        __builtin_memcpy(h, args.v_rotg4_sink_pool + soff, sizeof(h));
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float vv = __half2float(__ushort_as_half(h[j]));
            o_acc[0][j] = __fmaf_rn(p0, vv, o_acc[0][j] * alpha0);
            o_acc[1][j] = __fmaf_rn(p1, vv, o_acc[1][j] * alpha1);
        }
    } else {
        const uint64_t vhdr = rot::load_rotg4_hdr(vs, 136u);
        const uint32_t vmode = rot::unpack_rotg4_mode(vhdr);
        const float v_svec = rot::unpack_rotg4_eff_svec(vhdr);
        const uint32_t rgu = rot::unpack_rotg4_rg(vhdr, g);
        const float vrg = (vmode != 0u)
            ? static_cast<float>(rgu)
            : (static_cast<float>(rgu) * rot::kInv63);
        const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[lane];
        const float vr = v_svec * vrg;
        const float pv0 = p0 * vr;
        const float pv1 = p1 * vr;
        if (vmode != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float vv = static_cast<float>(static_cast<int>((vw4 >> (j * 4u)) & 0xFu) * 2 - 15);
                o_acc[0][j] = __fmaf_rn(pv0, vv, o_acc[0][j] * alpha0);
                o_acc[1][j] = __fmaf_rn(pv1, vv, o_acc[1][j] * alpha1);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float vv = __shfl(g4_lut, static_cast<int>((vw4 >> (j * 4u)) & 0xFu), 32);
                o_acc[0][j] = __fmaf_rn(pv0, vv, o_acc[0][j] * alpha0);
                o_acc[1][j] = __fmaf_rn(pv1, vv, o_acc[1][j] * alpha1);
            }
        }
    }
}

template <typename SharedT>
__device__ __forceinline__ void rotg4_far_lru_run_ar(
    const Qwen4FlashNextMegakernelArgs& args,
    uint32_t state_index,
    uint32_t slot,
    uint32_t visible_tok,
    uint32_t sel_cnt,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    SharedT& s,
    uint32_t cta,
    uint32_t tid) {
    const auto& lru = args.far_lru;
    const uint32_t pt = args.rotg4_page_tokens;
    const uint32_t vram_pages =
        args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
    const bool valid_geom = (pt >= 4u) && ((pt & 3u) == 0u) &&
        (args.qsa_compress_ratio == 4u) && (state_index < lru.num_layers);
    const uint32_t bpg = pt >> 2u;
    const uint32_t* const bt = args.table.block_tables +
        static_cast<size_t>(slot) * args.table.block_table_stride;

    if (cta == 0u && tid == 0u) {
        lru.miss_count[0] = 0u;
        if (state_index < lru.num_layers) {
            lru.layer_tick[state_index] = lru.layer_tick[state_index] + 1u;
        }
    }
    const uint32_t grid_n = active_grid_size();
    for (uint32_t idx = cta * kThreads + tid; idx < sel_cnt; idx += grid_n * kThreads) {
        lru.slot_map[idx] = -1;
        uint16_t set_out = 0xFFFFu;
        if (valid_geom) {
            const uint32_t blk = ctrl->qsa_sel_blocks[idx];
            const uint32_t tok0 = blk * 4u;
            if (tok0 + 8u <= visible_tok && tok0 >= args.rotg4_format.sink_tokens) {
                const uint32_t pg_idx = tok0 / pt;
                if (pg_idx < args.table.block_table_stride) {
                    const uint32_t phys = bt[pg_idx];
                    if (phys >= vram_pages && phys < args.rotg4_num_pages) {
                        const uint32_t local_pg = phys - vram_pages;
                        if (local_pg < args.rotg4_host_num_pages) {
                            const uint32_t sub_blk = (tok0 % pt) >> 2u;
                            const uint32_t phys_blk =
                                detail::rotg4_far_lru_phys_blk(local_pg, sub_blk, bpg);
                            const uint32_t ep = args.rotg4_host_page_epoch != nullptr
                                ? args.rotg4_host_page_epoch[local_pg]
                                : 1u;
                            const uint64_t tag =
                                (static_cast<uint64_t>(ep) << 32u) | static_cast<uint64_t>(phys_blk);
                            const uint32_t set =
                                detail::rotg4_far_lru_hash(phys_blk) & (lru.num_sets - 1u);
                            lru.lookup_tag[idx] = tag;
                            set_out = static_cast<uint16_t>(set);
                        }
                    }
                }
            }
        }
        lru.lookup_set[idx] = set_out;
    }
    grid_barrier(ctrl, next_epoch, tid);

    detail::rotg4_far_lru_step_a2(
        lru, state_index, sel_cnt, cta, grid_n, tid,
        s.u.sel.hist, reinterpret_cast<uint32_t*>(s.red));
    grid_barrier(ctrl, next_epoch, tid);

    const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
    detail::rotg4_far_lru_step_b(
        lru, args.k_rotg4_host_pool, args.v_rotg4_host_pool,
        args.rotg4_host_num_pages, pt, args.rotg4_kv_heads, k_slot_bytes,
        state_index, cta, grid_n, tid);
    grid_barrier(ctrl, next_epoch, tid);
}

template <KVCacheDType kKvDType, bool kSpecCapture, typename SharedT>
__device__ __forceinline__ void run_qsa_core_impl(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    SharedT& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot,
    uint32_t pos,
    bf16_t* qproj,
    bf16_t* k_raw,
    bf16_t* v_raw,
    bf16_t* idx_qk,
    bf16_t* idx_q,
    bf16_t* q_rot,
    bf16_t* k_rot,
    bf16_t* attn_gated,
    float* attn_partials,
    uint32_t* q_codes_dst,
    float* q_scales_dst,
    const float* rope_cos,
    const float* rope_sin,
    uint32_t spec_row) {

    if (tid == 0u) s.tile = 0u;
    lds_barrier();

    const uint32_t qsa_q_heads = args.qsa_num_heads;
    const uint32_t qsa_kv_heads = args.qsa_kv_heads;
    if (cta < qsa_q_heads + qsa_kv_heads) {
        const bool is_k = (cta >= qsa_q_heads);
        const uint32_t head = is_k ? (cta - qsa_q_heads) : cta;
        const bf16_t* src = is_k ? (k_raw + head * 256u) : (qproj + head * 512u);
        const bf16_t* nw = static_cast<const bf16_t*>(
            args.params[is_k ? ld.p_attn1 : ld.p_attn0].device_ptr);
        bf16_t* dst = (is_k ? k_rot : q_rot) + head * 256u;
        const float x = bf16_ptr(src + tid);
        const float sum_sq = block_reduce_sum_256(x * x, s, tid);
        const float inv = rsqrtf(sum_sq / 256.0f + args.eps);
        const float normed = (x * inv) * (1.0f + bf16_ptr(nw + tid));
        s.red[tid] = normed;
        lds_barrier();
        float y = normed;
        if (tid < 64u) {
            const uint32_t pi = tid < 32u ? tid : (tid - 32u);
            const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
            const float c = rope_cos[pi];
            const float sn = rope_sin[pi];
            y = tid < 32u ? __fmaf_rn(normed, c, -__fmul_rn(s.red[partner], sn))
                          : __fmaf_rn(normed, c, __fmul_rn(s.red[partner], sn));
        }
        dst[tid] = to_bf16(y);
    }

    const uint32_t index_begin = qsa_q_heads + qsa_kv_heads;
    const uint32_t pool_cta = index_begin + kQwen4FlashNextIdxHeads;
    if (cta >= index_begin && cta < pool_cta) {
        const uint32_t ih = cta - index_begin;
        const bf16_t* src = idx_qk + ih * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr);
        const float x = tid < 128u ? bf16_ptr(src + tid) : 0.0f;
        const float sum_sq = block_reduce_sum_256(x * x, s, tid);
        const float inv = rsqrtf(sum_sq / 128.0f + args.eps);
        const float normed = tid < 128u
            ? __bfloat162float(__float2bfloat16((x * inv) * (1.0f + bf16_ptr(nw + tid))))
            : 0.0f;
        if (tid < 128u) s.red[tid] = normed;
        lds_barrier();
        if (tid < 128u) {
            float y = normed;
            if (tid < 64u) {
                const uint32_t j = tid & 31u;
                const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                    ? static_cast<float>(args.rope_inv_freq[j])
                    : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                const float angle = static_cast<float>(pos) * frequency;
                const float c = cosf(angle);
                const float fsn = sinf(angle);
                y = tid < 32u ? (normed * c - s.red[tid + 32u] * fsn)
                              : (normed * c + s.red[tid - 32u] * fsn);
            }
            idx_q[ih * 128u + tid] = to_bf16(y);
        }
    } else if (cta == pool_cta && slot < args.qsa_state.max_sequences) {
        bf16_t* partial = args.qsa_state.partial_base +
            static_cast<uint64_t>(slot) * args.qsa_state.partial_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.partial_layer_stride;
        uint32_t* pool_cnt_p = args.qsa_state.pool_count_base +
            static_cast<uint64_t>(slot) * args.qsa_state.count_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
        uint32_t* part_cnt_p = args.qsa_state.partial_count_base +
            static_cast<uint64_t>(slot) * args.qsa_state.count_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
        uint32_t part_cnt = *part_cnt_p;
        uint32_t pool_cnt = *pool_cnt_p;
        if (part_cnt >= args.qsa_compress_ratio || pool_cnt > args.qsa_max_blocks) {
            if (tid == 0u) {
                fn_set_error_word(args.error_word, runtime::ProgramStatus::INVALID_BINDING);
            }
            part_cnt = 0u;
            pool_cnt = 0u;
        }
        if constexpr (kSpecCapture) {
            if (spec_row < args.qsa_history_rows && args.qsa_partial_history != nullptr) {
                bf16_t* hp = args.qsa_partial_history +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_history_partial_state_stride +
                    static_cast<uint64_t>(spec_row) * args.qsa_compress_ratio * 128u;
                if (tid < 128u) {
                    for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i) {
                        hp[static_cast<uint64_t>(i) * 128u + tid] =
                            partial[static_cast<uint64_t>(i) * 128u + tid];
                    }
                }
            }
            if (spec_row < args.qsa_history_rows && tid == 0u && args.qsa_count_history != nullptr) {
                uint32_t* hcp = args.qsa_count_history +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_history_count_state_stride +
                    static_cast<uint64_t>(spec_row) * 2u;
                hcp[0] = pool_cnt;
                hcp[1] = part_cnt;
            }
        }
        const bf16_t* k_in = idx_qk + 512u;
        if (tid < 128u) partial[static_cast<uint64_t>(part_cnt) * 128u + tid] = k_in[tid];
        ++part_cnt;
        __syncthreads();
        if (part_cnt == args.qsa_compress_ratio) {
            float mean = 0.0f;
            if (tid < 128u) {
                for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i)
                    mean += bf16_ptr(partial + static_cast<uint64_t>(i) * 128u + tid);
                mean /= static_cast<float>(args.qsa_compress_ratio);
            }
            const float sq = block_reduce_sum_256(mean * mean, s, tid);
            const float inv = detail::qsa::qsa_pooled_key_inv_rms(
                sq, kQwen4FlashNextIdxHeadDim, kQsaKeyCacheEps);
            const bf16_t* kw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
            const float k_normed = tid < 128u
                ? detail::qsa::qsa_pooled_key_norm_elem(mean, inv, kw, tid)
                : 0.0f;
            if (tid < 128u) s.u.rope.pooled_norm[tid] = k_normed;
            lds_barrier();
            if (pool_cnt < args.qsa_max_blocks) {
                float val = 0.0f;
                if (tid < 128u) {
                    if (tid < 64u) {
                        const uint32_t start = pos >= args.qsa_compress_ratio - 1u
                            ? pos - (args.qsa_compress_ratio - 1u) : 0u;
                        const uint32_t j = tid & 31u;
                        const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                            ? static_cast<float>(args.rope_inv_freq[j])
                            : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                        const float angle = static_cast<float>(start) * frequency;
                        const float c = cosf(angle);
                        const float fsn = sinf(angle);
                        val = tid < 32u
                            ? (s.u.rope.pooled_norm[tid] * c - s.u.rope.pooled_norm[tid + 32u] * fsn)
                            : (s.u.rope.pooled_norm[tid] * c + s.u.rope.pooled_norm[tid - 32u] * fsn);
                    } else {
                        val = k_normed;
                    }
                }
                qsa_mk_store_pooled_block(args.qsa_state, slot, ld.state_index, pool_cnt, val, s, tid);
                ++pool_cnt;
                qsa_mk_update_coarse_block(args.qsa_state, slot, ld.state_index, pool_cnt, tid);
            }
            part_cnt = 0u;
        }
        if (tid == 0u) {
            *part_cnt_p = part_cnt;
            *pool_cnt_p = pool_cnt;
        }
    } else if constexpr (kKvDType == KVCacheDType::BF16) {
        if (cta == pool_cta + 1u && slot < args.table.max_sequences) {
            const uint32_t page_tokens = args.kv_bf16.page_tokens;
            const uint32_t pg_idx = pos / page_tokens;
            const uint32_t phys = pg_idx < args.table.block_table_stride
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                : args.kv_bf16.num_pages;
            if (phys < args.kv_bf16.num_pages) {
                const size_t tok_off = static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                    static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                    static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token;
                for (uint32_t kh = 0u; kh < qsa_kv_heads; ++kh) {
                    args.kv_bf16.v_pool[tok_off + kh * 256u + tid] = v_raw[kh * 256u + tid];
                }
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < qsa_kv_heads && slot < args.table.max_sequences) {
        const uint32_t kv_head = cta;
        if constexpr (kKvDType == KVCacheDType::BF16) {
            const uint32_t page_tokens = args.kv_bf16.page_tokens;
            const uint32_t pg_idx = pos / page_tokens;
            const uint32_t phys = pg_idx < args.table.block_table_stride
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                : args.kv_bf16.num_pages;
            if (phys < args.kv_bf16.num_pages) {
                const size_t tok_off =
                    static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                    static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                    static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token +
                    kv_head * 256u;
                args.kv_bf16.k_pool[tok_off + tid] = k_rot[kv_head * 256u + tid];
            }
        } else if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
            const uint32_t page_tokens = args.kv_fp8.page_tokens;
            const uint32_t pg_idx = pos / page_tokens;
            const uint32_t tok_in_pg = pos % page_tokens;
            const uint32_t phys = pg_idx < args.table.block_table_stride
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                : args.kv_fp8.num_pages;
            if (phys < args.kv_fp8.num_pages) {
                const float kf = bf16_ptr(k_rot + kv_head * 256u + tid);
                const float vf = bf16_ptr(v_raw + kv_head * 256u + tid);
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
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
                        s.red[16u] = (bkm == 0.0f) ? 1.0f : (bkm / 448.0f);
                        s.red[17u] = (bvm == 0.0f) ? 1.0f : (bvm / 448.0f);
                    }
                }
                lds_barrier();
                const float k_sc = s.red[16u];
                const float v_sc = s.red[17u];
                const size_t si =
                    ((static_cast<size_t>(ld.state_index) * args.kv_fp8.num_pages + phys) *
                         page_tokens + tok_in_pg) * args.kv_fp8.kv_heads + kv_head;
                const size_t elem = si * 256u + tid;
                reinterpret_cast<uint8_t*>(args.kv_fp8.k_pool)[elem] = fn_cvt_fp8_e4m3(kf / k_sc);
                reinterpret_cast<uint8_t*>(args.kv_fp8.v_pool)[elem] = fn_cvt_fp8_e4m3(vf / v_sc);
                if (tid == 0u) {
                    args.kv_fp8.k_scale_pool[si] = k_sc;
                    args.kv_fp8.v_scale_pool[si] = v_sc;
                }
            }
        } else {
            const uint32_t page_tokens = args.rotg4_page_tokens;
            const uint32_t logical = pos / page_tokens;
            const uint32_t tok_in_pg = pos % page_tokens;
            const uint32_t phys = (logical < args.table.block_table_stride)
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + logical]
                : args.rotg4_num_pages;
            if (phys < args.rotg4_num_pages) {
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t vram_pages =
                    args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
                uint32_t sid = 0xFFFFFFFFu;
                if (args.rotg4_format.sink_tokens > 0u &&
                    pos < args.rotg4_format.sink_tokens &&
                    args.rotg4_page_sink_ids != nullptr && args.rotg4_sink_slots > 0u &&
                    tok_in_pg < args.rotg4_sink_slot_tokens) {
                    sid = args.rotg4_page_sink_ids[phys];
                }
                if (warp < 2u) {
                    const bool is_k = (warp == 0u);
                    float x[8];
                    const bf16_t* src = (is_k ? k_rot : v_raw) + kv_head * 256u + lane * 8u;
                    const uint32_t salt = is_k ? rot::kSaltKQ : rot::kSaltVO;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        x[j] = fminf(65504.0f, fmaxf(-65504.0f, bf16_ptr(src + j))) *
                            rot::sign_of((lane + s.tile) * 8u + j, salt);
                    rot::wht32_warp(x, lane);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
                    if (sid < args.rotg4_sink_slots && args.k_rotg4_sink_pool_mut != nullptr &&
                        args.v_rotg4_sink_pool_mut != nullptr) {
                        const uint64_t soff =
                            (static_cast<uint64_t>(ld.state_index) * args.rotg4_sink_slots + sid) *
                                args.rotg4_sink_slot_tokens * args.rotg4_kv_heads * 256u +
                            (static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head) * 256u +
                            lane * 8u;
                        uint16_t* dst = (is_k ? args.k_rotg4_sink_pool_mut : args.v_rotg4_sink_pool_mut) + soff;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            dst[j] = __half_as_ushort(__float2half(x[j]));
                    } else {
                        bool is_host = false;
                        const uint64_t global_vec = rotg4_tiered_gvec(
                            args, ld.state_index, phys, page_tokens, tok_in_pg, kv_head, is_host);
                        if (is_host && is_k && lane == 0u && kv_head == 0u) {
                            detail::rotg4_far_lru_invalidate_host_blk(
                                args.far_lru, ld.state_index, phys - vram_pages, tok_in_pg, page_tokens);
                        }
                        const uint32_t k_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                        uint8_t* k_mut = is_host ? args.k_rotg4_host_pool_mut : args.k_rotg4_pool_mut;
                        uint8_t* v_mut = is_host ? args.v_rotg4_host_pool_mut : args.v_rotg4_pool_mut;
                        uint8_t* slot_ptr = is_k
                            ? (k_mut + global_vec * k_bytes)
                            : (v_mut + global_vec * 136u);
                        const uint32_t bits = is_k ? args.rotg4_format.k_bits : 4u;
                        const uint32_t g = lane >> 2u;
                        float sq = 0.0f, amax = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            sq += x[j] * x[j];
                            amax = fmaxf(amax, fabsf(x[j]));
                        }
                        const float rms_g = sqrtf(rot::sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
                        const float amax_g = rot::sub4_max(amax);
                        constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};
                        uint32_t p4 = 0u, m8 = 0u;
                        uint32_t final_rg = 0u, final_mode = 0u;
                        uint16_t final_h16 = 0u;
                        if (bits == 5u) {
                            float best_s = 0.0f, best_score = -1.0f;
                            if (amax_g > 0.0f) {
                                for (int ci = 0; ci < 4; ++ci) {
                                    const float s0 = kGaussCands[ci] * rms_g;
                                    const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                    float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        const uint32_t code = rot::nearest_g5(x[j] * inv_s);
                                        const float qv = rot::kG5F32[code];
                                        xc += x[j] * qv;
                                        cc += qv * qv;
                                    }
                                    xc = rot::sub4_sum(xc);
                                    cc = rot::sub4_sum(cc);
                                    const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                    const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                    if (sc_val > best_score) { best_score = sc_val; best_s = s1; }
                                }
                            }
                            const float sv = rot::groups_max(best_s);
                            const __half hv = __float2half(fminf(sv, 65504.0f));
                            const float svq = __half2float(hv);
                            if (svq > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (best_s / svq)));
                                final_rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float inv_sq = 1.0f / fmaxf(svq * (static_cast<float>(final_rg) * rot::kInv63), 1e-12f);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_g5(x[j] * inv_sq);
                                p4 |= (c & 0xFu) << (j * 4u);
                                m8 |= ((c >> 4u) & 1u) << j;
                            }
                            final_h16 = static_cast<uint16_t>(__half_as_ushort(hv) & 0x7FFFu);
                        } else {
                            float best_s0 = 0.0f, best_score0 = -1.0f;
                            if (amax_g > 0.0f) {
                                for (int ci = 0; ci < 4; ++ci) {
                                    const float s0 = kGaussCands[ci] * rms_g;
                                    const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                    float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        const uint32_t code = rot::nearest_g4(x[j] * inv_s);
                                        const float qv = rot::kG4F32[code];
                                        xc += x[j] * qv;
                                        cc += qv * qv;
                                    }
                                    xc = rot::sub4_sum(xc);
                                    cc = rot::sub4_sum(cc);
                                    const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                    const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                    if (sc_val > best_score0) { best_score0 = sc_val; best_s0 = s1; }
                                }
                            }
                            const float sv0 = rot::groups_max(best_s0);
                            const __half hv0 = __float2half(fminf(sv0, 65504.0f));
                            const float sv0q = __half2float(hv0);
                            uint32_t rg0 = 0u;
                            if (sv0q > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (best_s0 / sv0q)));
                                rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float sq0 = sv0q * (static_cast<float>(rg0) * rot::kInv63);
                            const float inv0 = 1.0f / fmaxf(sq0, 1e-12f);
                            float err0 = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_g4(x[j] * inv0);
                                const float d = x[j] - rot::kG4F32[c] * sq0;
                                err0 += d * d;
                            }
                            err0 = rot::groups_sum(rot::sub4_sum(err0));

                            const float s1 = amax_g / rot::kMidRiseMaxF32;
                            const float sv1 = rot::groups_max(s1);
                            const __half hv1 = __float2half(fminf(sv1, 65504.0f));
                            const float sv1q = __half2float(hv1);
                            uint32_t rg1 = 0u;
                            if (sv1q > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (s1 / sv1q)));
                                rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float step1 = (sv1q * (static_cast<float>(rg1) * rot::kInv63)) * rot::kInv55;
                            const float inv1 = 1.0f / fmaxf(step1, 1e-12f);
                            float err1 = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_m4(x[j] * inv1);
                                const float d = x[j] - (2.0f * static_cast<float>(c) - 15.0f) * step1;
                                err1 += d * d;
                            }
                            err1 = rot::groups_sum(rot::sub4_sum(err1));
                            const bool use_mr = (err1 < err0);
                            final_mode = use_mr ? 1u : 0u;
                            final_rg = use_mr ? rg1 : rg0;
                            final_h16 = static_cast<uint16_t>(__half_as_ushort(use_mr ? hv1 : hv0) & 0x7FFFu);
                            const float fscale = use_mr ? step1 : sq0;
                            const float invf = 1.0f / fmaxf(fscale, 1e-12f);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = use_mr ? rot::nearest_m4(x[j] * invf)
                                                          : rot::nearest_g4(x[j] * invf);
                                p4 |= (c & 0xFu) << (j * 4u);
                            }
                        }
                        reinterpret_cast<uint32_t*>(slot_ptr)[lane] = p4;
                        if (bits == 5u) {
                            const uint32_t sub = lane & 3u;
                            uint32_t mw = m8 << (sub * 8u);
                            mw |= __shfl_xor(mw, 1, 32);
                            mw |= __shfl_xor(mw, 2, 32);
                            if (sub == 0u) reinterpret_cast<uint32_t*>(slot_ptr + 128u)[g] = mw;
                        }
                        const uint64_t rc = ((lane & 3u) == 0u)
                            ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u)) : 0ull;
                        uint32_t rlo = static_cast<uint32_t>(rc), rhi = static_cast<uint32_t>(rc >> 32u);
                        rlo |= __shfl_xor(rlo, 4, 32); rlo |= __shfl_xor(rlo, 8, 32); rlo |= __shfl_xor(rlo, 16, 32);
                        rhi |= __shfl_xor(rhi, 4, 32); rhi |= __shfl_xor(rhi, 8, 32); rhi |= __shfl_xor(rhi, 16, 32);
                        if (lane == 0u) {
                            const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                                (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                                ((static_cast<uint64_t>(rlo) | (static_cast<uint64_t>(rhi) << 32u)) << 16u);
                            rot::store_rotg4_hdr(slot_ptr, bits == 5u ? 168u : 136u, hdr);
                        }
                    }
                }
            }
        }
    }

    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const uint32_t mask_words = (args.qsa_max_blocks + 31u) / 32u;
    uint32_t* mask_u32 = reinterpret_cast<uint32_t*>(args.block_mask);
    if (visible_blocks <= args.qsa_top_k) {
        if (cta == 0u) {
            for (uint32_t b = tid; b < visible_blocks; b += kThreads) {
                ctrl->qsa_sel_blocks[b] = b;
            }
            if (tid == 0u) {
                uint32_t sel_cnt = visible_blocks;
                if (complete < args.qsa_max_blocks && sel_cnt < kQwen4FlashNextIdxTopK + 1u) {
                    ctrl->qsa_sel_blocks[sel_cnt++] = complete;
                }
                ctrl->qsa_selected_count = sel_cnt;
            }
        } else if (cta == 2u) {
            const uint32_t set_end =
                (complete < args.qsa_max_blocks && visible_blocks < kQwen4FlashNextIdxTopK + 1u)
                    ? (complete + 1u)
                    : visible_blocks;
            for (uint32_t i = tid; i < mask_words; i += kThreads) {
                const uint32_t base_b = i * 32u;
                uint32_t mval = 0u;
                if (base_b < visible_blocks) {
                    const uint32_t cnt = (visible_blocks - base_b >= 32u) ? 32u : (visible_blocks - base_b);
                    mval = (cnt == 32u) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
                }
                if (set_end > visible_blocks && complete >= base_b && complete < base_b + 32u) {
                    mval |= (1u << (complete - base_b));
                }
                mask_u32[i] = mval;
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    } else if (args.qsa_two_stage != 0u &&
               args.qsa_state.coarse_base != nullptr &&
               slot < args.qsa_state.max_sequences &&
               visible_blocks >= args.qsa_two_stage_min_blocks &&
               (visible_blocks >> 4u) > args.qsa_coarse_top_m &&
               (visible_blocks >> 4u) <= args.qsa_state.max_coarse_blocks) {
        const uint32_t num_coarse = visible_blocks >> 4u;
        const uint32_t top_m = args.qsa_coarse_top_m < kQwen4FlashNextIdxTopK
            ? args.qsa_coarse_top_m
            : kQwen4FlashNextIdxTopK;
        if (cta == 0u && tid == 0u) {
            ctrl->qsa_select_threshold = 0u;
            ctrl->qsa_selected_count = top_m;
        }
        if (cta >= 3u) {
            for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const bf16_t* coarse = args.qsa_state.coarse_base +
                static_cast<uint64_t>(slot) * args.qsa_state.coarse_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.coarse_layer_stride;
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t lane_dim = lane * 4u;
            const float lam = lane_dim < 64u ? args.qsa_coarse_lambda_rope : args.qsa_coarse_lambda_nope;
            const float alpha = 0.5f * (1.0f + lam);
            const float beta = 0.5f * (1.0f - lam);
            const uint32_t scorer_ctas = active_grid_size() - 3u;
            const uint32_t gw = (cta - 3u) * 8u + warp;
            for (uint32_t cg = gw; cg < num_coarse; cg += scorer_ctas * 8u) {
                const bf16_t* kmax_p = coarse + static_cast<uint64_t>(cg) * 256u + lane_dim;
                const bf16_t* kmin_p = kmax_p + 128u;
                const float kx0 = bf16_ptr(kmax_p + 0u), kx1 = bf16_ptr(kmax_p + 1u);
                const float kx2 = bf16_ptr(kmax_p + 2u), kx3 = bf16_ptr(kmax_p + 3u);
                const float kn0 = bf16_ptr(kmin_p + 0u), kn1 = bf16_ptr(kmin_p + 1u);
                const float kn2 = bf16_ptr(kmin_p + 2u), kn3 = bf16_ptr(kmin_p + 3u);
                float total = 0.0f;
#pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const bf16_t* qp = idx_q + h * 128u + lane_dim;
                    const float q0 = bf16_ptr(qp + 0u), q1 = bf16_ptr(qp + 1u);
                    const float q2 = bf16_ptr(qp + 2u), q3 = bf16_ptr(qp + 3u);
                    float dot = (q0 >= 0.0f ? (alpha * q0 * kx0 + beta * q0 * kn0) : (beta * q0 * kx0 + alpha * q0 * kn0)) +
                                (q1 >= 0.0f ? (alpha * q1 * kx1 + beta * q1 * kn1) : (beta * q1 * kx1 + alpha * q1 * kn1)) +
                                (q2 >= 0.0f ? (alpha * q2 * kx2 + beta * q2 * kn2) : (beta * q2 * kx2 + alpha * q2 * kn2)) +
                                (q3 >= 0.0f ? (alpha * q3 * kx3 + beta * q3 * kn3) : (beta * q3 * kx3 + alpha * q3 * kn3));
                    dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                    dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                    total += fmaxf(dot, 0.0f);
                }
                if (lane == 0u) {
                    const float sc_val = total * args.qsa_scale;
                    args.qsa_scores[cg] = sc_val;
                    const uint32_t bits = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                    atomicAdd(&s.u.sel.hist[(bits >> 20u) & 0x7FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 2048u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
        if (cta == 0u) {
            qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 2048u, 8u, 20u, top_m, ctrl, s, tid);
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            const uint32_t grid_n = active_grid_size();
            for (uint32_t b = cta * kThreads + tid; b < num_coarse; b += grid_n * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFF00000u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_b[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_b, 1024u, 4u, 10u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            const uint32_t grid_n = active_grid_size();
            for (uint32_t b = cta * kThreads + tid; b < num_coarse; b += grid_n * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFFFFC00u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 1024u, 4u, 0u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        const uint32_t thresh = ctrl->qsa_select_threshold;
        const uint32_t grid_n = active_grid_size();
        const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(cta) * num_coarse) / grid_n);
        const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(cta + 1u) * num_coarse) / grid_n);
        {
            uint32_t l_gt = 0u, l_eq = 0u;
            for (uint32_t b = b0 + tid; b < b1; b += kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if (bits > thresh) ++l_gt;
                else if (bits == thresh) ++l_eq;
            }
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                l_gt += __shfl_down(l_gt, off, 32);
                l_eq += __shfl_down(l_eq, off, 32);
            }
            if (lane == 0u) {
                s.red[warp] = __uint_as_float(l_gt);
                s.red[8u + warp] = __uint_as_float(l_eq);
            }
            lds_barrier();
            if (warp == 0u) {
                uint32_t wg = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
                uint32_t we = (lane < 8u) ? __float_as_uint(s.red[8u + lane]) : 0u;
#pragma unroll
                for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                    wg += __shfl_down(wg, off, 32);
                    we += __shfl_down(we, off, 32);
                }
                if (lane == 0u) {
                    ctrl->qsa_cta_gt[cta] = wg;
                    ctrl->qsa_cta_eq[cta] = we;
                }
            }
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            const uint32_t grid_n = active_grid_size();
            const uint32_t grid_warps = (grid_n + 31u) / 32u;
            const uint32_t lane = tid & 31u;
            const uint32_t warp = tid >> 5u;
            const uint32_t cg_cnt = (tid < grid_n) ? ctrl->qsa_cta_gt[tid] : 0u;
            const uint32_t ce_cnt = (tid < grid_n) ? ctrl->qsa_cta_eq[tid] : 0u;
            uint32_t wg = cg_cnt, we = ce_cnt;
            if (tid < grid_n) {
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wg, off, 32);
                    const uint32_t ve = __shfl_up(we, off, 32);
                    if (lane >= off) { wg += vg; we += ve; }
                }
                if (lane == 31u || tid + 1u == grid_n) {
                    s.red[warp] = __uint_as_float(wg);
                    s.red[8u + warp] = __uint_as_float(we);
                }
            }
            lds_barrier();
            if (warp == 0u && lane < grid_warps) {
                uint32_t wsg = __float_as_uint(s.red[lane]);
                uint32_t wse = __float_as_uint(s.red[8u + lane]);
#pragma unroll
                for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wsg, off, 32);
                    const uint32_t ve = __shfl_up(wse, off, 32);
                    if (lane >= off) { wsg += vg; wse += ve; }
                }
                s.red[16u + lane] = __uint_as_float(wsg);
                s.red[24u + lane] = __uint_as_float(wse);
            }
            lds_barrier();
            if (tid < grid_n) {
                const uint32_t excl_g =
                    ((warp > 0u) ? __float_as_uint(s.red[16u + warp - 1u]) : 0u) + wg - cg_cnt;
                const uint32_t excl_e =
                    ((warp > 0u) ? __float_as_uint(s.red[24u + warp - 1u]) : 0u) + we - ce_cnt;
                const uint32_t total_gt = __float_as_uint(s.red[16u + grid_warps - 1u]);
                const uint32_t total_eq = __float_as_uint(s.red[24u + grid_warps - 1u]);
                const uint32_t need = (total_gt < top_m) ? (top_m - total_gt) : 0u;
                if (tid == cta) {
                    const uint32_t eq_avail = (need > excl_e) ? (need - excl_e) : 0u;
                    const uint32_t take_eq = (ce_cnt < eq_avail) ? ce_cnt : eq_avail;
                    const uint32_t eq_taken_before = (excl_e < need) ? excl_e : need;
                    s.red[32u] = __uint_as_float(excl_g + eq_taken_before);
                    s.red[33u] = __uint_as_float(take_eq);
                }
                if (cta == 0u && tid == 0u) {
                    const uint32_t eq_tot_taken = (total_eq < need) ? total_eq : need;
                    uint32_t c_cnt = total_gt + eq_tot_taken;
                    if (c_cnt > top_m) c_cnt = top_m;
                    if ((visible_blocks & 15u) != 0u && c_cnt < kQwen4FlashNextIdxTopK + 1u) {
                        ctrl->qsa_sel_coarse[c_cnt++] = num_coarse;
                    }
                    ctrl->qsa_sel_coarse_cnt = c_cnt;
                }
            }
            lds_barrier();
            uint32_t out_base = __float_as_uint(s.red[32u]);
            uint32_t eq_rem = __float_as_uint(s.red[33u]);
            for (uint32_t chunk = b0; chunk < b1; chunk += kThreads) {
                const uint32_t b = chunk + tid;
                uint32_t is_gt = 0u, is_eq = 0u;
                if (b < b1) {
                    const float sv = args.qsa_scores[b];
                    const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                    is_gt = (bits > thresh) ? 1u : 0u;
                    is_eq = (bits == thresh) ? 1u : 0u;
                }
                uint32_t p = (is_gt << 16u) | is_eq;
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t v = __shfl_up(p, off, 32);
                    if (lane >= off) p += v;
                }
                if (lane == 31u) s.red[warp] = __uint_as_float(p);
                lds_barrier();
                if (warp == 0u) {
                    uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
                    for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                        const uint32_t v = __shfl_up(ws, off, 32);
                        if (lane >= off) ws += v;
                    }
                    if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
                }
                lds_barrier();
                const uint32_t wbase = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
                const uint32_t incl = wbase + p;
                const uint32_t excl = incl - ((is_gt << 16u) | is_eq);
                const uint32_t gt_excl = excl >> 16u;
                const uint32_t eq_excl = excl & 0xFFFFu;
                const uint32_t tot = __float_as_uint(s.red[15u]);
                const uint32_t chunk_gt = tot >> 16u;
                const uint32_t chunk_eq = tot & 0xFFFFu;
                const uint32_t chunk_eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
                if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_rem)) {
                    const uint32_t eq_before_me = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                    const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
                    if (dst_idx < kQwen4FlashNextIdxTopK + 1u) {
                        ctrl->qsa_sel_coarse[dst_idx] = b;
                    }
                }
                out_base += chunk_gt + chunk_eq_taken;
                eq_rem -= chunk_eq_taken;
                lds_barrier();
            }
        }
        grid_barrier(ctrl, next_epoch, tid);

        const uint32_t c_cnt = ctrl->qsa_sel_coarse_cnt;
        const uint32_t last_valid = ((visible_blocks & 15u) != 0u) ? (visible_blocks & 15u) : 16u;
        const uint32_t valid_fine = c_cnt > 0u ? ((c_cnt - 1u) * 16u + last_valid) : 0u;
        uint32_t* fine_scores_u32 = reinterpret_cast<uint32_t*>(args.qsa_scores);
        {
            const uint64_t pooled_elem_off =
                static_cast<uint64_t>(slot) * args.qsa_state.pooled_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.pooled_layer_stride;
            const uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t gw = cta * 8u + warp;
            if (idx_dt == detail::qsa::kQsaIndexBf16) {
                const bf16_t* pooled = args.qsa_state.pooled_base + pooled_elem_off;
                const uint32_t grid_n = active_grid_size();
                for (uint32_t f = gw; f < valid_fine; f += grid_n * 8u) {
                    const uint32_t cg = ctrl->qsa_sel_coarse[f >> 4u];
                    const uint32_t b = (cg << 4u) + (f & 15u);
                    const bf16_t* kp = pooled + static_cast<uint64_t>(b) * 128u + lane * 4u;
                    const float k0 = bf16_ptr(kp + 0u), k1 = bf16_ptr(kp + 1u);
                    const float k2 = bf16_ptr(kp + 2u), k3 = bf16_ptr(kp + 3u);
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                        float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                                    bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                        dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                        dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                        total += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0u) {
                        const float sc_val = total * args.qsa_scale;
                        fine_scores_u32[f] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                    }
                }
            } else {
                const uint8_t* pooled_u8 =
                    reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) + pooled_elem_off;
                const uint16_t* scales_layer =
                    args.qsa_state.pooled_scales_base +
                    (static_cast<uint64_t>(slot) * args.qsa_state.num_qsa_states +
                     ld.state_index) *
                        args.qsa_state.max_blocks;
                const uint32_t grid_n = active_grid_size();
                for (uint32_t f = gw; f < valid_fine; f += grid_n * 8u) {
                    const uint32_t cg = ctrl->qsa_sel_coarse[f >> 4u];
                    const uint32_t b = (cg << 4u) + (f & 15u);
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                        pooled_u8 + static_cast<uint64_t>(b) * 128u + lane * 4u);
                    const uint16_t raw_scale = lane == 0u ? scales_layer[b] : 0u;
                    float k0, k1, k2, k3;
                    detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                        float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                                    bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                        dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                        dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                        total += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0u) {
                        const float sc_val =
                            total * args.qsa_scale * __half2float(__ushort_as_half(raw_scale));
                        fine_scores_u32[f] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                    }
                }
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
        if (cta == 0u) {
            qsa_cta_local_topk(
                fine_scores_u32, valid_fine, complete, args.qsa_max_blocks, args.qsa_top_k,
                ctrl->qsa_sel_blocks, &ctrl->qsa_selected_count, s, tid);
            __syncthreads();
            const uint32_t eff_k = (args.qsa_top_k < valid_fine) ? args.qsa_top_k : valid_fine;
            const uint32_t capped_k = eff_k < kQwen4FlashNextIdxTopK ? eff_k : kQwen4FlashNextIdxTopK;
            for (uint32_t i = tid; i < capped_k; i += kThreads) {
                const uint32_t cand = ctrl->qsa_sel_blocks[i];
                ctrl->qsa_sel_blocks[i] =
                    (ctrl->qsa_sel_coarse[cand >> 4u] << 4u) + (cand & 15u);
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    } else {
        if (cta == 0u && tid == 0u) {
            ctrl->qsa_select_threshold = 0u;
            ctrl->qsa_selected_count = args.qsa_top_k;
        } else if (cta == 2u) {
            for (uint32_t i = tid; i < mask_words; i += kThreads) mask_u32[i] = 0u;
        }
        if (slot < args.qsa_state.max_sequences && cta >= 3u) {
            for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint64_t pooled_elem_off =
                static_cast<uint64_t>(slot) * args.qsa_state.pooled_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.pooled_layer_stride;
            const uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t scorer_ctas = active_grid_size() - 3u;
            const uint32_t gw = (cta - 3u) * 8u + warp;
            if (idx_dt == detail::qsa::kQsaIndexBf16) {
                const bf16_t* pooled = args.qsa_state.pooled_base + pooled_elem_off;
                for (uint32_t b = gw; b < visible_blocks; b += scorer_ctas * 8u) {
                    const bf16_t* kp = pooled + static_cast<uint64_t>(b) * 128u + lane * 4u;
                    const float k0 = bf16_ptr(kp + 0u), k1 = bf16_ptr(kp + 1u);
                    const float k2 = bf16_ptr(kp + 2u), k3 = bf16_ptr(kp + 3u);
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                        float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                                    bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                        dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                        dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                        total += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0u) {
                        const float sc_val = total * args.qsa_scale;
                        args.qsa_scores[b] = sc_val;
                        const uint32_t bits = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                        atomicAdd(&s.u.sel.hist[(bits >> 20u) & 0x7FFu], 1u);
                    }
                }
            } else {
                const uint8_t* pooled_u8 =
                    reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) + pooled_elem_off;
                const uint16_t* scales_layer =
                    args.qsa_state.pooled_scales_base +
                    (static_cast<uint64_t>(slot) * args.qsa_state.num_qsa_states +
                     ld.state_index) *
                        args.qsa_state.max_blocks;
                for (uint32_t b = gw; b < visible_blocks; b += scorer_ctas * 8u) {
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                        pooled_u8 + static_cast<uint64_t>(b) * 128u + lane * 4u);
                    const uint16_t raw_scale = lane == 0u ? scales_layer[b] : 0u;
                    float k0, k1, k2, k3;
                    detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                        float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                                    bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                        dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                        dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                        total += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0u) {
                        const float sc_val =
                            total * args.qsa_scale * __half2float(__ushort_as_half(raw_scale));
                        args.qsa_scores[b] = sc_val;
                        const uint32_t bits = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                        atomicAdd(&s.u.sel.hist[(bits >> 20u) & 0x7FFu], 1u);
                    }
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 2048u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
        if (cta == 0u) {
            qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 2048u, 8u, 20u, args.qsa_top_k, ctrl, s, tid);
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            const uint32_t grid_n = active_grid_size();
            for (uint32_t b = cta * kThreads + tid; b < visible_blocks; b += grid_n * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFF00000u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_b[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_b, 1024u, 4u, 10u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            const uint32_t grid_n = active_grid_size();
            for (uint32_t b = cta * kThreads + tid; b < visible_blocks; b += grid_n * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFFFFC00u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 1024u, 4u, 0u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        const uint32_t thresh = ctrl->qsa_select_threshold;
        const uint32_t grid_n = active_grid_size();
        const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(cta) * visible_blocks) / grid_n);
        const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(cta + 1u) * visible_blocks) / grid_n);
        {
            uint32_t l_gt = 0u, l_eq = 0u;
            for (uint32_t b = b0 + tid; b < b1; b += kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if (bits > thresh) ++l_gt;
                else if (bits == thresh) ++l_eq;
            }
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                l_gt += __shfl_down(l_gt, off, 32);
                l_eq += __shfl_down(l_eq, off, 32);
            }
            if (lane == 0u) {
                s.red[warp] = __uint_as_float(l_gt);
                s.red[8u + warp] = __uint_as_float(l_eq);
            }
            lds_barrier();
            if (warp == 0u) {
                uint32_t wg = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
                uint32_t we = (lane < 8u) ? __float_as_uint(s.red[8u + lane]) : 0u;
#pragma unroll
                for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                    wg += __shfl_down(wg, off, 32);
                    we += __shfl_down(we, off, 32);
                }
                if (lane == 0u) {
                    ctrl->qsa_cta_gt[cta] = wg;
                    ctrl->qsa_cta_eq[cta] = we;
                }
            }
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            static_assert(kGrid <= 256u, "qsa cta prefix sum expects kGrid <= 256");
            const uint32_t grid_n = active_grid_size();
            const uint32_t grid_warps = (grid_n + 31u) / 32u;
            const uint32_t lane = tid & 31u;
            const uint32_t warp = tid >> 5u;
            const uint32_t cg = (tid < grid_n) ? ctrl->qsa_cta_gt[tid] : 0u;
            const uint32_t ce = (tid < grid_n) ? ctrl->qsa_cta_eq[tid] : 0u;
            uint32_t wg = cg, we = ce;
            if (tid < grid_n) {
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wg, off, 32);
                    const uint32_t ve = __shfl_up(we, off, 32);
                    if (lane >= off) { wg += vg; we += ve; }
                }
                if (lane == 31u || tid + 1u == grid_n) {
                    s.red[warp] = __uint_as_float(wg);
                    s.red[8u + warp] = __uint_as_float(we);
                }
            }
            lds_barrier();
            if (warp == 0u && lane < grid_warps) {
                uint32_t wsg = __float_as_uint(s.red[lane]);
                uint32_t wse = __float_as_uint(s.red[8u + lane]);
#pragma unroll
                for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wsg, off, 32);
                    const uint32_t ve = __shfl_up(wse, off, 32);
                    if (lane >= off) { wsg += vg; wse += ve; }
                }
                s.red[16u + lane] = __uint_as_float(wsg);
                s.red[24u + lane] = __uint_as_float(wse);
            }
            lds_barrier();
            if (tid < grid_n) {
                const uint32_t excl_g =
                    ((warp > 0u) ? __float_as_uint(s.red[16u + warp - 1u]) : 0u) + wg - cg;
                const uint32_t excl_e =
                    ((warp > 0u) ? __float_as_uint(s.red[24u + warp - 1u]) : 0u) + we - ce;
                const uint32_t total_gt = __float_as_uint(s.red[16u + grid_warps - 1u]);
                const uint32_t need =
                    (total_gt < args.qsa_top_k) ? (args.qsa_top_k - total_gt) : 0u;
                if (tid == cta) {
                    const uint32_t eq_avail = (need > excl_e) ? (need - excl_e) : 0u;
                    const uint32_t take_eq = (ce < eq_avail) ? ce : eq_avail;
                    const uint32_t eq_taken_before = (excl_e < need) ? excl_e : need;
                    s.red[32u] = __uint_as_float(excl_g + eq_taken_before);
                    s.red[33u] = __uint_as_float(take_eq);
                }
                if (cta == 0u && tid == 0u) {
                    uint32_t sel_cnt = total_gt + need;
                    if (sel_cnt > visible_blocks) sel_cnt = visible_blocks;
                    if (sel_cnt > kQwen4FlashNextIdxTopK) sel_cnt = kQwen4FlashNextIdxTopK;
                    if (complete < args.qsa_max_blocks && sel_cnt < kQwen4FlashNextIdxTopK + 1u) {
                        atomicOr(&mask_u32[complete >> 5u], 1u << (complete & 31u));
                        ctrl->qsa_sel_blocks[sel_cnt++] = complete;
                    }
                    ctrl->qsa_selected_count =
                        (sel_cnt < (kQwen4FlashNextIdxTopK + 1u)) ? sel_cnt : (kQwen4FlashNextIdxTopK + 1u);
                }
            }
            lds_barrier();
            uint32_t out_base = __float_as_uint(s.red[32u]);
            uint32_t eq_rem = __float_as_uint(s.red[33u]);
            for (uint32_t chunk = b0; chunk < b1; chunk += kThreads) {
                const uint32_t b = chunk + tid;
                uint32_t is_gt = 0u, is_eq = 0u;
                if (b < b1) {
                    const float sv = args.qsa_scores[b];
                    const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                    is_gt = (bits > thresh) ? 1u : 0u;
                    is_eq = (bits == thresh) ? 1u : 0u;
                }
                uint32_t p = (is_gt << 16u) | is_eq;
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t v = __shfl_up(p, off, 32);
                    if (lane >= off) p += v;
                }
                if (lane == 31u) s.red[warp] = __uint_as_float(p);
                lds_barrier();
                if (warp == 0u) {
                    uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
                    for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                        const uint32_t v = __shfl_up(ws, off, 32);
                        if (lane >= off) ws += v;
                    }
                    if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
                }
                lds_barrier();
                const uint32_t wbase =
                    (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
                const uint32_t incl = wbase + p;
                const uint32_t excl = incl - ((is_gt << 16u) | is_eq);
                const uint32_t gt_excl = excl >> 16u;
                const uint32_t eq_excl = excl & 0xFFFFu;
                const uint32_t tot = __float_as_uint(s.red[15u]);
                const uint32_t chunk_gt = tot >> 16u;
                const uint32_t chunk_eq = tot & 0xFFFFu;
                const uint32_t chunk_eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
                if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_rem)) {
                    const uint32_t eq_before_me = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                    const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
                    if (dst_idx < kQwen4FlashNextIdxTopK + 1u) {
                        ctrl->qsa_sel_blocks[dst_idx] = b;
                    }
                    atomicOr(&mask_u32[b >> 5u], 1u << (b & 31u));
                }
                out_base += chunk_gt + chunk_eq_taken;
                eq_rem -= chunk_eq_taken;
                lds_barrier();
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    }

    const uint32_t visible_tok = pos + 1u;
    const uint32_t raw_sel_cnt = ctrl->qsa_selected_count;
    const uint32_t sel_cnt =
        raw_sel_cnt < (kQwen4FlashNextIdxTopK + 1u) ? raw_sel_cnt : (kQwen4FlashNextIdxTopK + 1u);
    const uint32_t q_groups = qsa_q_heads / 6u;
    const uint32_t attn_splits = active_grid_size() / q_groups;
    const uint32_t qg = cta / attn_splits;
    const uint32_t split = cta % attn_splits;
    const uint32_t kv_head = (qsa_kv_heads <= 1u) ? 0u : (qg >> 1u);
    const float attn_scale = 1.0f / sqrtf(256.0f);
    const uint32_t sb_begin = (split * sel_cnt) / attn_splits;
    const uint32_t sb_end = ((split + 1u) * sel_cnt) / attn_splits;

    if constexpr (kKvDType == KVCacheDType::BF16 || kKvDType == KVCacheDType::FP8_E4M3) {
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        if (cta < q_groups * attn_splits && warp < 6u) {
            const uint32_t qh = qg * 6u + warp;
            float q_reg[8];
            const bf16_t* q_ptr = q_rot + qh * 256u + lane * 8u;
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) q_reg[d] = bf16_ptr(q_ptr + d) * attn_scale;

            float o_reg[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (slot < args.table.max_sequences) {
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                if constexpr (kKvDType == KVCacheDType::BF16) {
                    const uint32_t pt = args.kv_bf16.page_tokens;
                    for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                        const uint32_t blk = ctrl->qsa_sel_blocks[sb];
                        const uint32_t tok0 = blk * args.qsa_compress_ratio;
                        if (tok0 >= visible_tok) continue;
                        const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                            ? (visible_tok - tok0) : args.qsa_compress_ratio;
                        for (uint32_t c = 0u; c < cells; ++c) {
                            const uint32_t k_idx = tok0 + c;
                            const uint32_t pg_idx = k_idx / pt;
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.kv_bf16.num_pages;
                            if (phys >= args.kv_bf16.num_pages) continue;
                            const size_t base =
                                static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                                static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                                static_cast<size_t>(k_idx % pt) * args.kv_bf16.elems_per_token +
                                kv_head * 256u + lane * 8u;
                            const uint4 kw = *reinterpret_cast<const uint4*>(args.kv_bf16.k_pool + base);
                            const short* kp = reinterpret_cast<const short*>(&kw);
                            float dot = 0.0f;
#pragma unroll
                            for (uint32_t d = 0u; d < 8u; ++d) dot += q_reg[d] * bf16_short(kp[d]);
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off);

                            const float m_new = fmaxf(m_run, dot);
                            const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
                            const float p = __expf(dot - m_new);
                            l_run = l_run * alpha + p;
                            m_run = m_new;

                            const uint4 vw = *reinterpret_cast<const uint4*>(args.kv_bf16.v_pool + base);
                            const short* vp = reinterpret_cast<const short*>(&vw);
#pragma unroll
                            for (uint32_t d = 0u; d < 8u; ++d) o_reg[d] = o_reg[d] * alpha + p * bf16_short(vp[d]);
                        }
                    }
                } else {
                    const uint32_t pt = args.kv_fp8.page_tokens;
                    const uint8_t* const k_pool = reinterpret_cast<const uint8_t*>(args.kv_fp8.k_pool);
                    const uint8_t* const v_pool = reinterpret_cast<const uint8_t*>(args.kv_fp8.v_pool);
                    const float* const k_scales = args.kv_fp8.k_scale_pool;
                    const float* const v_scales = args.kv_fp8.v_scale_pool;
                    const size_t layer_pg_base = static_cast<size_t>(ld.state_index) * args.kv_fp8.num_pages;
                    const uint32_t kvh = args.kv_fp8.kv_heads;
                    for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                        const uint32_t blk = ctrl->qsa_sel_blocks[sb];
                        const uint32_t tok0 = blk * args.qsa_compress_ratio;
                        if (tok0 >= visible_tok) continue;
                        const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                            ? (visible_tok - tok0) : args.qsa_compress_ratio;
                        for (uint32_t c = 0u; c < cells; ++c) {
                            const uint32_t k_idx = tok0 + c;
                            const uint32_t pg_idx = k_idx / pt;
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.kv_fp8.num_pages;
                            if (phys >= args.kv_fp8.num_pages) continue;
                            const size_t si = ((layer_pg_base + phys) * pt + (k_idx % pt)) * kvh + kv_head;
                            const size_t elem = si * 256u + lane * 8u;
                            const uint2 kw = *reinterpret_cast<const uint2*>(k_pool + elem);
                            float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
                            fn_unpack_fp8_4(kw.x, kf0, kf1, kf2, kf3);
                            fn_unpack_fp8_4(kw.y, kf4, kf5, kf6, kf7);
                            float dot = q_reg[0] * kf0 + q_reg[1] * kf1 + q_reg[2] * kf2 + q_reg[3] * kf3 +
                                        q_reg[4] * kf4 + q_reg[5] * kf5 + q_reg[6] * kf6 + q_reg[7] * kf7;
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off);
                            dot *= k_scales[si];

                            const float m_new = fmaxf(m_run, dot);
                            const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
                            const float p = __expf(dot - m_new);
                            l_run = l_run * alpha + p;
                            m_run = m_new;

                            const float pv = p * v_scales[si];
                            const uint2 vw = *reinterpret_cast<const uint2*>(v_pool + elem);
                            float vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7;
                            fn_unpack_fp8_4(vw.x, vf0, vf1, vf2, vf3);
                            fn_unpack_fp8_4(vw.y, vf4, vf5, vf6, vf7);
                            o_reg[0] = o_reg[0] * alpha + pv * vf0;
                            o_reg[1] = o_reg[1] * alpha + pv * vf1;
                            o_reg[2] = o_reg[2] * alpha + pv * vf2;
                            o_reg[3] = o_reg[3] * alpha + pv * vf3;
                            o_reg[4] = o_reg[4] * alpha + pv * vf4;
                            o_reg[5] = o_reg[5] * alpha + pv * vf5;
                            o_reg[6] = o_reg[6] * alpha + pv * vf6;
                            o_reg[7] = o_reg[7] * alpha + pv * vf7;
                        }
                    }
                }
            }

            float* dst = attn_partials +
                ((static_cast<size_t>(qh) * attn_splits + split) * kRotG4PartialFloats);
            if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) dst[2u + lane * 8u + d] = o_reg[d];
        }

        grid_barrier(ctrl, next_epoch, tid);

        if (cta < qsa_q_heads) {
            const uint32_t reduce_qh = cta;
            const float* pbase = attn_partials +
                static_cast<size_t>(reduce_qh) * attn_splits * kRotG4PartialFloats;
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t sp = 0u; sp < attn_splits; ++sp) {
                const float* p = pbase + static_cast<size_t>(sp) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = __expf(gm - mn), as = __expf(ms - mn);
                    go = go * ao + os * as;
                    gl = gl * ao + ls * as;
                    gm = mn;
                }
            }
            const float a_val = gl > 0.0f ? (go / gl) : 0.0f;
            const float gs = 1.0f / (1.0f + __expf(-bf16_ptr(qproj + reduce_qh * 512u + 256u + tid)));
            const bf16_t gb = to_bf16(a_val * gs);
            attn_gated[reduce_qh * 256u + tid] = gb;
            s.u.exl3.accum[tid] = bf16_ptr(&gb);
            lds_barrier();
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const auto& w_out = args.weights[ld.w_attn3];
            if (warp < 2u && w_out.format != kEncBf16) {
                const uint32_t chunk = reduce_qh * 2u + warp;
                const uint16_t* suh =
                    static_cast<const uint16_t*>(w_out.payload.exl3.suh) + chunk * 128u + lane * 4u;
                const float* ga = s.u.exl3.accum + warp * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    ga[0] * f16_bits_to_f32(suh[0]),
                    ga[1] * f16_bits_to_f32(suh[1]),
                    ga[2] * f16_bits_to_f32(suh[2]),
                    ga[3] * f16_bits_to_f32(suh[3]),
                    lane, qsc, true);
                q_codes_dst[chunk * 32u + lane] = packed;
                if (lane == 0u) q_scales_dst[chunk] = qsc;
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    } else {
        if (args.far_lru.num_sets != 0u && args.k_rotg4_host_pool != nullptr &&
            slot < args.table.max_sequences) {
            rotg4_far_lru_run_ar(
                args, ld.state_index, slot, visible_tok, sel_cnt,
                ctrl, next_epoch, s, cta, tid);
        }
        const uint32_t wave = tid >> 5u;
        const uint32_t lane = tid & 31u;
        if (cta < q_groups * attn_splits && wave < 6u) {
            const uint32_t qh = qg * 6u + wave;

            float q_reg[8];
            if (slot < args.table.max_sequences) {
                const bf16_t* qp = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    q_reg[j] = bf16_ptr(qp + j) * rot::sign_of((lane + s.tile) * 8u + j, rot::kSaltKQ);
                rot::wht32_warp(q_reg, lane);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] *= attn_scale;
            }

            float o_acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (slot < args.table.max_sequences) {
                const uint32_t pt = args.rotg4_page_tokens;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                const uint32_t g = lane >> 2u;
                const float g4_lut = rot::kG4F32[lane & 15u];
                const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
                const bool has_sink_pools =
                    (args.rotg4_format.sink_tokens > 0u) &&
                    (args.rotg4_page_sink_ids != nullptr) && (args.rotg4_sink_slots > 0u) &&
                    (args.k_rotg4_sink_pool != nullptr) && (args.v_rotg4_sink_pool != nullptr);
                const bool has_far_lru =
                    (args.far_lru.num_sets != 0u) && (args.k_rotg4_host_pool != nullptr);

                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = ctrl->qsa_sel_blocks[sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    if (tok0 >= visible_tok) continue;
                    const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                        ? (visible_tok - tok0) : args.qsa_compress_ratio;
                    const int32_t lru_slot = has_far_lru ? args.far_lru.slot_map[sb] : -1;
                    for (uint32_t c = 0u; c < cells; ++c) {
                        uint32_t tok_in_pg = 0u;
                        uint32_t sid = 0xFFFFFFFFu;
                        bool use_sink = false;
                        const uint8_t* ks = nullptr;
                        const uint8_t* vs = nullptr;
                        if (lru_slot >= 0) {
                            const uint64_t cslot =
                                static_cast<uint64_t>(ld.state_index) * args.far_lru.slots_per_layer +
                                static_cast<uint32_t>(lru_slot);
                            const uint64_t so = static_cast<uint64_t>(c) * args.rotg4_kv_heads + kv_head;
                            ks = args.far_lru.k_cache + cslot * args.far_lru.k_blk_bytes + so * k_slot_bytes;
                            vs = args.far_lru.v_cache + cslot * args.far_lru.v_blk_bytes + so * 136u;
                        } else {
                            const uint32_t kpos = tok0 + c;
                            const uint32_t pg_idx = kpos / pt;
                            tok_in_pg = kpos % pt;
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.rotg4_num_pages;
                            if (phys >= args.rotg4_num_pages) continue;
                            bool is_host = false;
                            const uint64_t gvec = rotg4_tiered_gvec(
                                args, ld.state_index, phys, pt, tok_in_pg, kv_head, is_host);
                            if (has_sink_pools && kpos < args.rotg4_format.sink_tokens &&
                                tok_in_pg < args.rotg4_sink_slot_tokens) {
                                sid = args.rotg4_page_sink_ids[phys];
                            }
                            use_sink = has_sink_pools && (sid < args.rotg4_sink_slots);
                            ks = (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) + gvec * k_slot_bytes;
                            vs = (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) + gvec * 136u;
                        }
                        rotg4_attn_step(
                            args, ld.state_index, kv_head, lane, g, k_slot_bytes,
                            sink_elems_tok, sink_elems_slot, tok_in_pg, sid, use_sink,
                            ks, vs, g4_lut, q_reg, m_run, l_run, o_acc);
                    }
                }
            }

            float* dst = attn_partials +
                ((static_cast<uint64_t>(qh) * attn_splits + split) * kRotG4PartialFloats);
            if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[2u + lane * 8u + j] = o_acc[j];
        }
        grid_barrier(ctrl, next_epoch, tid);

        if (cta < qsa_q_heads) {
            const uint32_t reduce_qh = cta;
            const float* pbase = attn_partials +
                static_cast<uint64_t>(reduce_qh) * attn_splits * kRotG4PartialFloats;
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t sp = 0u; sp < attn_splits; ++sp) {
                const float* p = pbase + static_cast<size_t>(sp) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = __expf(gm - mn), as = __expf(ms - mn);
                    go = go * ao + os * as;
                    gl = gl * ao + ls * as;
                    gm = mn;
                }
            }
            float val = gl > 0.0f ? (go / gl) : 0.0f;
#pragma unroll
            for (uint32_t half = 1u; half < 32u; half <<= 1u) {
                const float other = __shfl_xor(val, half, 32);
                val = ((tid & half) != 0u) ? (other - val) : (val + other);
            }
            for (uint32_t half = 32u; half < 256u; half <<= 1u) {
                s.red[tid] = val;
                lds_barrier();
                const float other = s.red[tid ^ half];
                lds_barrier();
                val = ((tid & half) != 0u) ? (other - val) : (val + other);
            }
            const float a_val = (val * rot::kInvSqrt256) * rot::sign_of(tid + s.tile, rot::kSaltVO);
            const float gs = 1.0f / (1.0f + __expf(-bf16_ptr(qproj + reduce_qh * 512u + 256u + tid)));
            const bf16_t gb = to_bf16(a_val * gs);
            attn_gated[reduce_qh * 256u + tid] = gb;
            s.u.exl3.accum[tid] = bf16_ptr(&gb);
            lds_barrier();
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const auto& w_out = args.weights[ld.w_attn3];
            if (warp < 2u && w_out.format != kEncBf16) {
                const uint32_t chunk = reduce_qh * 2u + warp;
                const uint16_t* suh =
                    static_cast<const uint16_t*>(w_out.payload.exl3.suh) + chunk * 128u + lane * 4u;
                const float* ga = s.u.exl3.accum + warp * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    ga[0] * f16_bits_to_f32(suh[0]),
                    ga[1] * f16_bits_to_f32(suh[1]),
                    ga[2] * f16_bits_to_f32(suh[2]),
                    ga[3] * f16_bits_to_f32(suh[3]),
                    lane, qsc, true);
                q_codes_dst[chunk * 32u + lane] = packed;
                if (lane == 0u) q_scales_dst[chunk] = qsc;
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    }
}

template <KVCacheDType kKvDType, uint32_t kTpSize = 4u>
__device__ __forceinline__ void run_qsa_core(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    FlashNextSharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot,
    uint32_t pos,
    bool qsa_tp4_split) {
    uint8_t* sc = args.scratch;
    if constexpr (kTpSize == 4u || kTpSize == 2u) {
        if (qsa_tp4_split) {
            constexpr uint32_t q_nb = (kTpSize == 4u) ? 24u : 48u;
            constexpr uint32_t q_sp = (kTpSize == 4u) ? 4u : 2u;
            if (cta < q_nb + 9u) {
                const float* yprime_split =
                    reinterpret_cast<const float*>(sc + kQwen4FlashNextScratchOffYprime);
                if (tid < 128u) {
                    float sum = 0.0f;
                    if (cta < q_nb) {
#pragma unroll
                        for (uint32_t sp = 0u; sp < q_sp; ++sp)
                            sum += yprime_split[(sp * q_nb + cta) * 128u + tid];
                    } else {
                        const uint32_t kb = cta - q_nb;
                        sum = yprime_split[(96u + kb) * 128u + tid] +
                              yprime_split[(96u + 9u + kb) * 128u + tid];
                    }
                    s.u.exl3.accum[tid] = sum;
                }
                lds_barrier();
                uint32_t w_i = ld.w_attn0;
                uint32_t nb = cta;
                bf16_t* dst = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaQproj);
                if (cta >= q_nb && cta < q_nb + 2u) {
                    w_i = ld.w_attn1;
                    nb = cta - q_nb;
                    dst = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaKRaw);
                } else if (cta >= q_nb + 2u && cta < q_nb + 4u) {
                    w_i = ld.w_attn2;
                    nb = cta - (q_nb + 2u);
                    dst = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaVRaw);
                } else if (cta >= q_nb + 4u) {
                    w_i = ld.w_attn4;
                    nb = cta - (q_nb + 4u);
                    dst = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaIdxQk);
                }
                const uint16_t* svh =
                    static_cast<const uint16_t*>(args.weights[w_i].payload.exl3.svh);
                rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, dst + nb * 128u, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }
    }
    run_qsa_core_impl<kKvDType, false>(
        args, ld, ctrl, next_epoch, s, cta, tid, slot, pos,
        reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaQproj),
        reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaKRaw),
        reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaVRaw),
        reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaIdxQk),
        reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaIdxQ),
        reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaQRot),
        reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaKRot),
        reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffQsaAttnGated),
        reinterpret_cast<float*>(sc + kQwen4FlashNextOffAttnPartials),
        reinterpret_cast<uint32_t*>(sc + kQwen4FlashNextScratchOffQCodes),
        reinterpret_cast<float*>(sc + kQwen4FlashNextScratchOffQScales),
        ctrl->qsa_rope_cos, ctrl->qsa_rope_sin, 0u);
}

__device__ __forceinline__ uint32_t unpack_qsa_active_m(
    uint64_t active_lo,
    uint64_t active_hi,
    uint32_t b) {
    const uint64_t word = (b < 8u) ? active_lo : active_hi;
    return static_cast<uint32_t>((word >> ((b & 7u) * 8u)) & 0xFFu);
}

__device__ __forceinline__ void qsa_score_rows_parallel(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    const bf16_t* shared_idx_q,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint64_t sparse_lo,
    uint64_t sparse_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t scta,
    uint32_t sgrid,
    FlashNextVerifySharedMem& s,
    uint32_t tid) {
    if (scta >= sgrid || wave_n == 0u) return;
    const uint32_t wi = (scta * wave_n) / sgrid;
    const uint32_t cta_begin = (wi * sgrid + wave_n - 1u) / wave_n;
    const uint32_t cta_end = ((wi + 1u) * sgrid + wave_n - 1u) / wave_n;
    const uint32_t local_cta = scta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;
    const uint32_t m = unpack_qsa_active_m(sparse_lo, sparse_hi, w0 + wi);
    const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const bf16_t* const idx_q = shared_idx_q + m * 512u;
    __builtin_memcpy(s.u.idx_q + tid * 2u, idx_q + tid * 2u, 2u * sizeof(bf16_t));
    lds_barrier();
    uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
    asm("" : "+v"(idx_dt));
    uint32_t* const dst_scores = scores_base + static_cast<size_t>(wi) * row_stride;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gw = local_cta * 8u + warp;
    const uint32_t gstride = local_grid * 8u;
    uint64_t blk_base =
        (static_cast<uint64_t>(slot) * args.qsa_state.num_qsa_states + ld.state_index) *
        args.qsa_state.max_blocks;
    asm("" : "+v"(blk_base));
    const uint8_t* pooled_layer =
        reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) +
        blk_base * (idx_dt == detail::qsa::kQsaIndexBf16 ? 256u : 128u);
    asm("" : "+v"(pooled_layer));

    for (uint32_t blk = gw; blk < visible_blocks; blk += gstride) {
        uint16_t raw_scale = 0u;
        if (idx_dt == detail::qsa::kQsaIndexInt8Scaled && lane == 0u) {
            const uint16_t* sp = args.qsa_state.pooled_scales_base + blk_base + blk;
            asm("" : "+v"(sp));
            raw_scale = *sp;
        }
        float k0, k1, k2, k3;
        if (idx_dt == detail::qsa::kQsaIndexBf16) {
            const short4_t kv = *reinterpret_cast<const short4_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 256u + lane * 8u);
            k0 = bf16_short(kv[0]);
            k1 = bf16_short(kv[1]);
            k2 = bf16_short(kv[2]);
            k3 = bf16_short(kv[3]);
        } else {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 128u + lane * 4u);
            detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
        }
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            short4_t qv;
            __builtin_memcpy(&qv, s.u.idx_q + h * 128u + lane * 4u, sizeof(qv));
            float dot = bf16_short(qv[0]) * k0 + bf16_short(qv[1]) * k1 +
                        bf16_short(qv[2]) * k2 + bf16_short(qv[3]) * k3;
            dot += __shfl_xor(dot, 16u);
            dot += __shfl_xor(dot, 8u);
            dot += __shfl_xor(dot, 4u);
            dot += __shfl_xor(dot, 2u);
            dot += __shfl_xor(dot, 1u);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0u) {
            float sc_val = total * args.qsa_scale;
            if (idx_dt == detail::qsa::kQsaIndexInt8Scaled) {
                sc_val *= __half2float(__ushort_as_half(raw_scale));
            }
            dst_scores[blk] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
        }
    }
}

__device__ __forceinline__ void qsa_coarse_score_rows_parallel(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    const bf16_t* shared_idx_q,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint64_t list_lo,
    uint64_t list_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t scta,
    uint32_t sgrid,
    FlashNextVerifySharedMem& s,
    uint32_t tid) {
    if (scta >= sgrid || wave_n == 0u) return;
    const uint32_t wi = (scta * wave_n) / sgrid;
    const uint32_t cta_begin = (wi * sgrid + wave_n - 1u) / wave_n;
    const uint32_t cta_end = ((wi + 1u) * sgrid + wave_n - 1u) / wave_n;
    const uint32_t local_cta = scta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;
    const uint32_t m = unpack_qsa_active_m(list_lo, list_hi, w0 + wi);
    const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const uint32_t num_coarse = visible_blocks >> 4u;
    const bf16_t* const idx_q = shared_idx_q + m * 512u;
    __builtin_memcpy(s.u.idx_q + tid * 2u, idx_q + tid * 2u, 2u * sizeof(bf16_t));
    lds_barrier();
    const bf16_t* const coarse = args.qsa_state.coarse_base +
        static_cast<uint64_t>(slot) * args.qsa_state.coarse_slot_stride +
        static_cast<uint64_t>(ld.state_index) * args.qsa_state.coarse_layer_stride;
    uint32_t* const dst_scores = scores_base + static_cast<size_t>(wi) * row_stride;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_dim = lane * 4u;
    const float lam = lane_dim < 64u ? args.qsa_coarse_lambda_rope : args.qsa_coarse_lambda_nope;
    const float alpha = 0.5f * (1.0f + lam);
    const float beta = 0.5f * (1.0f - lam);
    const uint32_t gw = local_cta * 8u + warp;
    const uint32_t gstride = local_grid * 8u;
    for (uint32_t cg = gw; cg < num_coarse; cg += gstride) {
        const bf16_t* kmax_p = coarse + static_cast<uint64_t>(cg) * 256u + lane_dim;
        const bf16_t* kmin_p = kmax_p + 128u;
        const float kx0 = bf16_ptr(kmax_p + 0u), kx1 = bf16_ptr(kmax_p + 1u);
        const float kx2 = bf16_ptr(kmax_p + 2u), kx3 = bf16_ptr(kmax_p + 3u);
        const float kn0 = bf16_ptr(kmin_p + 0u), kn1 = bf16_ptr(kmin_p + 1u);
        const float kn2 = bf16_ptr(kmin_p + 2u), kn3 = bf16_ptr(kmin_p + 3u);
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            short4_t qv;
            __builtin_memcpy(&qv, s.u.idx_q + h * 128u + lane_dim, sizeof(qv));
            const float q0 = bf16_short(qv[0]), q1 = bf16_short(qv[1]);
            const float q2 = bf16_short(qv[2]), q3 = bf16_short(qv[3]);
            float dot = (q0 >= 0.0f ? (alpha * q0 * kx0 + beta * q0 * kn0) : (beta * q0 * kx0 + alpha * q0 * kn0)) +
                        (q1 >= 0.0f ? (alpha * q1 * kx1 + beta * q1 * kn1) : (beta * q1 * kx1 + alpha * q1 * kn1)) +
                        (q2 >= 0.0f ? (alpha * q2 * kx2 + beta * q2 * kn2) : (beta * q2 * kx2 + alpha * q2 * kn2)) +
                        (q3 >= 0.0f ? (alpha * q3 * kx3 + beta * q3 * kn3) : (beta * q3 * kx3 + alpha * q3 * kn3));
            dot += __shfl_xor(dot, 16u);
            dot += __shfl_xor(dot, 8u);
            dot += __shfl_xor(dot, 4u);
            dot += __shfl_xor(dot, 2u);
            dot += __shfl_xor(dot, 1u);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0u) {
            const float sc_val = total * args.qsa_scale;
            dst_scores[cg] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
        }
    }
}

__device__ __forceinline__ void qsa_fine_score_rows_parallel(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    const bf16_t* shared_idx_q,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint64_t list_lo,
    uint64_t list_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t scta,
    uint32_t sgrid,
    FlashNextVerifySharedMem& s,
    uint32_t tid) {
    if (scta >= sgrid || wave_n == 0u) return;
    const uint32_t wi = (scta * wave_n) / sgrid;
    const uint32_t cta_begin = (wi * sgrid + wave_n - 1u) / wave_n;
    const uint32_t cta_end = ((wi + 1u) * sgrid + wave_n - 1u) / wave_n;
    const uint32_t local_cta = scta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;
    const uint32_t m = unpack_qsa_active_m(list_lo, list_hi, w0 + wi);
    const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const uint32_t c_cnt = args.verify_ctrl->qsa_batch_sel_coarse_cnt[m];
    const uint32_t last_valid = ((visible_blocks & 15u) != 0u) ? (visible_blocks & 15u) : 16u;
    const uint32_t valid_fine = c_cnt > 0u ? ((c_cnt - 1u) * 16u + last_valid) : 0u;
    const bf16_t* const idx_q = shared_idx_q + m * 512u;
    __builtin_memcpy(s.u.idx_q + tid * 2u, idx_q + tid * 2u, 2u * sizeof(bf16_t));
    lds_barrier();
    uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
    asm("" : "+v"(idx_dt));
    uint32_t* const dst_scores = scores_base + static_cast<size_t>(wi) * row_stride;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gw = local_cta * 8u + warp;
    const uint32_t gstride = local_grid * 8u;
    uint64_t blk_base =
        (static_cast<uint64_t>(slot) * args.qsa_state.num_qsa_states + ld.state_index) *
        args.qsa_state.max_blocks;
    asm("" : "+v"(blk_base));
    const uint8_t* pooled_layer =
        reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) +
        blk_base * (idx_dt == detail::qsa::kQsaIndexBf16 ? 256u : 128u);
    asm("" : "+v"(pooled_layer));
    const uint32_t* const coarse_sel = args.verify_ctrl->qsa_batch_sel_coarse[m];

    for (uint32_t f = gw; f < valid_fine; f += gstride) {
        const uint32_t cg = coarse_sel[f >> 4u];
        const uint32_t blk = (cg << 4u) + (f & 15u);
        uint16_t raw_scale = 0u;
        if (idx_dt == detail::qsa::kQsaIndexInt8Scaled && lane == 0u) {
            const uint16_t* sp = args.qsa_state.pooled_scales_base + blk_base + blk;
            asm("" : "+v"(sp));
            raw_scale = *sp;
        }
        float k0, k1, k2, k3;
        if (idx_dt == detail::qsa::kQsaIndexBf16) {
            const short4_t kv = *reinterpret_cast<const short4_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 256u + lane * 8u);
            k0 = bf16_short(kv[0]);
            k1 = bf16_short(kv[1]);
            k2 = bf16_short(kv[2]);
            k3 = bf16_short(kv[3]);
        } else {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 128u + lane * 4u);
            detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
        }
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            short4_t qv;
            __builtin_memcpy(&qv, s.u.idx_q + h * 128u + lane * 4u, sizeof(qv));
            float dot = bf16_short(qv[0]) * k0 + bf16_short(qv[1]) * k1 +
                        bf16_short(qv[2]) * k2 + bf16_short(qv[3]) * k3;
            dot += __shfl_xor(dot, 16u);
            dot += __shfl_xor(dot, 8u);
            dot += __shfl_xor(dot, 4u);
            dot += __shfl_xor(dot, 2u);
            dot += __shfl_xor(dot, 1u);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0u) {
            float sc_val = total * args.qsa_scale;
            if (idx_dt == detail::qsa::kQsaIndexInt8Scaled) {
                sc_val *= __half2float(__ushort_as_half(raw_scale));
            }
            dst_scores[f] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
        }
    }
}

template <uint32_t kStageMode>
__device__ __forceinline__ void qsa_multi_cta_topk_wave(
    const Qwen4FlashNextMegakernelArgs& args,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint32_t* topk_ws,
    uint64_t list_lo,
    uint64_t list_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t k_target,
    uint64_t& next_epoch,
    FlashNextVerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (wave_n == 0u) return;
    uint32_t* const hist_all = topk_ws;
    uint32_t* const cta_gt = topk_ws + 16u * 2048u;
    uint32_t* const cta_eq = cta_gt + kGrid;
    uint32_t* const row_thresh = cta_eq + kGrid;
    uint32_t* const row_rem = row_thresh + 16u;

    const uint32_t grid_n = active_grid_size();
    const uint32_t wi = (cta * wave_n) / grid_n;
    const uint32_t cta_begin = (wi * grid_n + wave_n - 1u) / wave_n;
    const uint32_t cta_end = ((wi + 1u) * grid_n + wave_n - 1u) / wave_n;
    const uint32_t local_cta = cta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;
    const uint32_t m = unpack_qsa_active_m(list_lo, list_hi, w0 + wi);
    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;

    uint32_t n_items = 0u;
    bool append_partial = false;
    uint32_t partial_id = 0u;
    uint32_t* out_blocks = nullptr;
    uint32_t* out_cnt = nullptr;
    const uint32_t* coarse_sel = nullptr;
    if constexpr (kStageMode == 1u) {
        const uint32_t num_coarse = visible_blocks >> 4u;
        n_items = num_coarse;
        append_partial = ((visible_blocks & 15u) != 0u);
        partial_id = num_coarse;
        out_blocks = args.verify_ctrl->qsa_batch_sel_coarse[m];
        out_cnt = &args.verify_ctrl->qsa_batch_sel_coarse_cnt[m];
    } else if constexpr (kStageMode == 2u) {
        const uint32_t c_cnt = args.verify_ctrl->qsa_batch_sel_coarse_cnt[m];
        const uint32_t last_valid = ((visible_blocks & 15u) != 0u) ? (visible_blocks & 15u) : 16u;
        n_items = c_cnt > 0u ? ((c_cnt - 1u) * 16u + last_valid) : 0u;
        append_partial = (complete < args.qsa_max_blocks);
        partial_id = complete;
        out_blocks = args.verify_ctrl->qsa_batch_sel_blocks[m];
        out_cnt = &args.verify_ctrl->qsa_batch_sel_cnt[m];
        coarse_sel = args.verify_ctrl->qsa_batch_sel_coarse[m];
    } else {
        n_items = visible_blocks;
        append_partial = (complete < args.qsa_max_blocks);
        partial_id = complete;
        out_blocks = args.verify_ctrl->qsa_batch_sel_blocks[m];
        out_cnt = &args.verify_ctrl->qsa_batch_sel_cnt[m];
    }

    k_target = k_target < n_items ? k_target : n_items;
    const uint32_t* const row_scores = scores_base + static_cast<size_t>(wi) * row_stride;
    uint32_t* const row_hist = hist_all + static_cast<size_t>(wi) * 2048u;

    const uint32_t hist_total = wave_n * 2048u;
    for (uint32_t i = cta * kThreads + tid; i < hist_total; i += grid_n * kThreads) {
        hist_all[i] = 0u;
    }
    if (local_cta == 0u && tid == 0u) {
        row_thresh[wi] = 0u;
        row_rem[wi] = k_target;
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    {
        for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
        lds_barrier();
        for (uint32_t i = local_cta * kThreads + tid; i < n_items; i += local_grid * kThreads) {
            atomicAdd(&s.u.sel.hist[(row_scores[i] >> 20u) & 0x7FFu], 1u);
        }
        lds_barrier();
        for (uint32_t i = tid; i < 2048u; i += kThreads) {
            const uint32_t v = s.u.sel.hist[i];
            if (v != 0u) atomicAdd(&row_hist[i], v);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
        if (local_cta == 0u) {
            qsa_pick_bin_and_zero_ptr(
                row_hist, 2048u, 8u, 20u, k_target, &row_thresh[wi], &row_rem[wi], s, tid);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
    }

    {
        for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
        lds_barrier();
        const uint32_t prefix = row_thresh[wi];
        for (uint32_t i = local_cta * kThreads + tid; i < n_items; i += local_grid * kThreads) {
            const uint32_t bits = row_scores[i];
            if ((bits & 0xFFF00000u) == prefix) {
                atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
            }
        }
        lds_barrier();
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            const uint32_t v = s.u.sel.hist[i];
            if (v != 0u) atomicAdd(&row_hist[i], v);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
        if (local_cta == 0u) {
            qsa_pick_bin_and_zero_ptr(
                row_hist, 1024u, 4u, 10u, row_rem[wi], &row_thresh[wi], &row_rem[wi], s, tid);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
    }

    {
        for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
        lds_barrier();
        const uint32_t prefix = row_thresh[wi];
        for (uint32_t i = local_cta * kThreads + tid; i < n_items; i += local_grid * kThreads) {
            const uint32_t bits = row_scores[i];
            if ((bits & 0xFFFFFC00u) == prefix) {
                atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
            }
        }
        lds_barrier();
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            const uint32_t v = s.u.sel.hist[i];
            if (v != 0u) atomicAdd(&row_hist[i], v);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
        if (local_cta == 0u) {
            qsa_pick_bin_and_zero_ptr(
                row_hist, 1024u, 4u, 0u, row_rem[wi], &row_thresh[wi], &row_rem[wi], s, tid);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
    }

    const uint32_t thresh = row_thresh[wi];
    const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(local_cta) * n_items) / local_grid);
    const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(local_cta + 1u) * n_items) / local_grid);
    {
        uint32_t l_gt = 0u, l_eq = 0u;
        for (uint32_t b = b0 + tid; b < b1; b += kThreads) {
            const uint32_t bits = row_scores[b];
            if (bits > thresh) ++l_gt;
            else if (bits == thresh) ++l_eq;
        }
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            l_gt += __shfl_down(l_gt, off, 32);
            l_eq += __shfl_down(l_eq, off, 32);
        }
        if (lane == 0u) {
            s.red[warp] = __uint_as_float(l_gt);
            s.red[8u + warp] = __uint_as_float(l_eq);
        }
        lds_barrier();
        if (warp == 0u) {
            uint32_t wg = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
            uint32_t we = (lane < 8u) ? __float_as_uint(s.red[8u + lane]) : 0u;
#pragma unroll
            for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                wg += __shfl_down(wg, off, 32);
                we += __shfl_down(we, off, 32);
            }
            if (lane == 0u) {
                cta_gt[cta] = wg;
                cta_eq[cta] = we;
            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    {
        const uint32_t lg_warps = (local_grid + 31u) / 32u;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5u;
        const uint32_t cg_cnt = (tid < local_grid) ? cta_gt[cta_begin + tid] : 0u;
        const uint32_t ce_cnt = (tid < local_grid) ? cta_eq[cta_begin + tid] : 0u;
        uint32_t wg = cg_cnt, we = ce_cnt;
        if (tid < local_grid) {
#pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t vg = __shfl_up(wg, off, 32);
                const uint32_t ve = __shfl_up(we, off, 32);
                if (lane >= off) { wg += vg; we += ve; }
            }
            if (lane == 31u || tid + 1u == local_grid) {
                s.red[warp] = __uint_as_float(wg);
                s.red[8u + warp] = __uint_as_float(we);
            }
        }
        lds_barrier();
        if (warp == 0u && lane < lg_warps) {
            uint32_t wsg = __float_as_uint(s.red[lane]);
            uint32_t wse = __float_as_uint(s.red[8u + lane]);
#pragma unroll
            for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                const uint32_t vg = __shfl_up(wsg, off, 32);
                const uint32_t ve = __shfl_up(wse, off, 32);
                if (lane >= off) { wsg += vg; wse += ve; }
            }
            s.red[16u + lane] = __uint_as_float(wsg);
            s.red[24u + lane] = __uint_as_float(wse);
        }
        lds_barrier();
        if (tid < local_grid) {
            const uint32_t excl_g =
                ((warp > 0u) ? __float_as_uint(s.red[16u + warp - 1u]) : 0u) + wg - cg_cnt;
            const uint32_t excl_e =
                ((warp > 0u) ? __float_as_uint(s.red[24u + warp - 1u]) : 0u) + we - ce_cnt;
            const uint32_t total_gt = __float_as_uint(s.red[16u + lg_warps - 1u]);
            const uint32_t total_eq = __float_as_uint(s.red[24u + lg_warps - 1u]);
            const uint32_t need = (total_gt < k_target) ? (k_target - total_gt) : 0u;
            if (tid == local_cta) {
                const uint32_t eq_avail = (need > excl_e) ? (need - excl_e) : 0u;
                const uint32_t take_eq = (ce_cnt < eq_avail) ? ce_cnt : eq_avail;
                const uint32_t eq_taken_before = (excl_e < need) ? excl_e : need;
                s.red[32u] = __uint_as_float(excl_g + eq_taken_before);
                s.red[33u] = __uint_as_float(take_eq);
            }
            if (local_cta == 0u && tid == 0u) {
                const uint32_t eq_tot_taken = (total_eq < need) ? total_eq : need;
                uint32_t sel_cnt = total_gt + eq_tot_taken;
                if (sel_cnt > k_target) sel_cnt = k_target;
                if (append_partial && sel_cnt < kQwen4FlashNextIdxTopK + 1u) {
                    out_blocks[sel_cnt++] = partial_id;
                }
                *out_cnt = sel_cnt;
            }
        }
        lds_barrier();
        uint32_t out_base = __float_as_uint(s.red[32u]);
        uint32_t eq_rem = __float_as_uint(s.red[33u]);
        for (uint32_t chunk = b0; chunk < b1; chunk += kThreads) {
            const uint32_t b = chunk + tid;
            uint32_t is_gt = 0u, is_eq = 0u;
            if (b < b1) {
                const uint32_t bits = row_scores[b];
                is_gt = (bits > thresh) ? 1u : 0u;
                is_eq = (bits == thresh) ? 1u : 0u;
            }
            uint32_t p = (is_gt << 16u) | is_eq;
#pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t v = __shfl_up(p, off, 32);
                if (lane >= off) p += v;
            }
            if (lane == 31u) s.red[warp] = __uint_as_float(p);
            lds_barrier();
            if (warp == 0u) {
                uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
                for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                    const uint32_t v = __shfl_up(ws, off, 32);
                    if (lane >= off) ws += v;
                }
                if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
            }
            lds_barrier();
            const uint32_t wbase = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
            const uint32_t incl = wbase + p;
            const uint32_t excl = incl - ((is_gt << 16u) | is_eq);
            const uint32_t gt_excl = excl >> 16u;
            const uint32_t eq_excl = excl & 0xFFFFu;
            const uint32_t tot = __float_as_uint(s.red[15u]);
            const uint32_t chunk_gt = tot >> 16u;
            const uint32_t chunk_eq = tot & 0xFFFFu;
            const uint32_t chunk_eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
            if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_rem)) {
                const uint32_t eq_before_me = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
                if (dst_idx < kQwen4FlashNextIdxTopK + 1u) {
                    if constexpr (kStageMode == 2u) {
                        out_blocks[dst_idx] = (coarse_sel[b >> 4u] << 4u) | (b & 15u);
                    } else {
                        out_blocks[dst_idx] = b;
                    }
                }
            }
            out_base += chunk_gt + chunk_eq_taken;
            eq_rem -= chunk_eq_taken;
            lds_barrier();
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

__device__ __forceinline__ void rotg4_far_lru_run_batch(
    const Qwen4FlashNextMegakernelArgs& args,
    uint32_t state_index,
    uint32_t batch_n,
    uint64_t active_lo,
    uint64_t active_hi,
    uint64_t& next_epoch,
    FlashNextVerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const auto& lru = args.far_lru;
    const uint32_t pt = args.rotg4_page_tokens;
    const uint32_t vram_pages =
        args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
    const bool valid_geom = (pt >= 4u) && ((pt & 3u) == 0u) &&
        (args.qsa_compress_ratio == 4u) && (state_index < lru.num_layers);
    const uint32_t bpg = pt >> 2u;
    constexpr uint32_t kRowStride = kQwen4FlashNextIdxTopK + 1u;
    const uint32_t total_lookups = batch_n * kRowStride;

    if (cta == 0u && tid == 0u) {
        lru.miss_count[0] = 0u;
        if (state_index < lru.num_layers) {
            lru.layer_tick[state_index] = lru.layer_tick[state_index] + 1u;
        }
    }
    const uint32_t grid_n = active_grid_size();
    for (uint32_t idx = cta * kThreads + tid; idx < total_lookups; idx += grid_n * kThreads) {
        lru.slot_map[idx] = -1;
        uint16_t set_out = 0xFFFFu;
        if (valid_geom) {
            const uint32_t b = idx / kRowStride;
            const uint32_t sb = idx - b * kRowStride;
            const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
            const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
            if (slot < args.table.max_sequences) {
                const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
                const uint32_t visible_blocks =
                    complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                const bool all_vis = (visible_blocks <= args.qsa_top_k);
                uint32_t sel_cnt = 0u;
                if (all_vis) {
                    sel_cnt = visible_blocks + ((complete < args.qsa_max_blocks) ? 1u : 0u);
                } else if (slot < args.qsa_state.max_sequences) {
                    sel_cnt = args.verify_ctrl->qsa_batch_sel_cnt[m];
                }
                if (sel_cnt > kRowStride) sel_cnt = kRowStride;
                if (sb < sel_cnt) {
                    const uint32_t blk = all_vis
                        ? ((sb < visible_blocks) ? sb : complete)
                        : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                    const uint32_t tok0 = blk * 4u;
                    const uint32_t visible_tok = pos + 1u;
                    if (tok0 + 12u <= visible_tok && tok0 >= args.rotg4_format.sink_tokens) {
                        const uint32_t pg_idx = tok0 / pt;
                        if (pg_idx < args.table.block_table_stride) {
                            const uint32_t* const bt = args.table.block_tables +
                                static_cast<size_t>(slot) * args.table.block_table_stride;
                            const uint32_t phys = bt[pg_idx];
                            if (phys >= vram_pages && phys < args.rotg4_num_pages) {
                                const uint32_t local_pg = phys - vram_pages;
                                if (local_pg < args.rotg4_host_num_pages) {
                                    const uint32_t sub_blk = (tok0 % pt) >> 2u;
                                    const uint32_t phys_blk =
                                        detail::rotg4_far_lru_phys_blk(local_pg, sub_blk, bpg);
                                    const uint32_t ep = args.rotg4_host_page_epoch != nullptr
                                        ? args.rotg4_host_page_epoch[local_pg]
                                        : 1u;
                                    const uint64_t tag = (static_cast<uint64_t>(ep) << 32u) |
                                        static_cast<uint64_t>(phys_blk);
                                    const uint32_t set =
                                        detail::rotg4_far_lru_hash(phys_blk) & (lru.num_sets - 1u);
                                    lru.lookup_tag[idx] = tag;
                                    set_out = static_cast<uint16_t>(set);
                                }
                            }
                        }
                    }
                }
            }
        }
        lru.lookup_set[idx] = set_out;
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    detail::rotg4_far_lru_step_a2(
        lru, state_index, total_lookups, cta, grid_n, tid,
        s.u.sel.hist, reinterpret_cast<uint32_t*>(s.red));
    grid_barrier(args.ctrl, next_epoch, tid);

    const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
    detail::rotg4_far_lru_step_b(
        lru, args.k_rotg4_host_pool, args.v_rotg4_host_pool,
        args.rotg4_host_num_pages, pt, args.rotg4_kv_heads, k_slot_bytes,
        state_index, cta, grid_n, tid);
    grid_barrier(args.ctrl, next_epoch, tid);
}

template <KVCacheDType kKvDType, uint32_t kTpSize = 1u>
__device__ __forceinline__ void run_qsa_core_batch(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    FlashNextVerifySharedMem& s,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid,
    uint32_t batch_n,
    uint64_t active_lo,
    uint64_t active_hi) {

    if (tid == 0u) s.tile = 0u;
    lds_barrier();

    uint8_t* const qsa_u = args.scratch + kQwen4FlashNextVerifyOffUnion;
    bf16_t* const shared_idx_q = reinterpret_cast<bf16_t*>(args.scratch + kQwen4FlashNextVerifyQsaSharedOffIdxQ);
    bf16_t* const shared_q_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4FlashNextVerifyQsaSharedOffQRot);
    bf16_t* const shared_k_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4FlashNextVerifyQsaSharedOffKRot);
    float* const attn_partials = reinterpret_cast<float*>(args.scratch + kQwen4FlashNextVerifyOffAttnPartials);
    uint32_t* const qc_base = reinterpret_cast<uint32_t*>(args.scratch + kQwen4FlashNextVerifyOffQCodes);
    float* const qs_base = reinterpret_cast<float*>(args.scratch + kQwen4FlashNextVerifyOffQScales);

    {
        constexpr uint32_t q_heads = kQwen4FlashNextQHeads / kTpSize;
        constexpr uint32_t kv_heads = (kTpSize == 1u) ? 2u : 1u;
        constexpr uint32_t qk_subs = q_heads + kv_heads;
        constexpr uint32_t p1_subs = qk_subs + 4u + (kKvDType == KVCacheDType::BF16 ? 1u : 0u);
        const uint32_t run_count = args.verify_ctrl->run_count;
        const uint32_t grid_n = active_grid_size();
        const uint32_t tok_tasks = batch_n * p1_subs;
        const uint32_t p1_tasks = tok_tasks + run_count;
        for (uint32_t t = cta; t < p1_tasks; t += grid_n) {
        if (t < tok_tasks) {
            const uint32_t b = t / p1_subs;
            const uint32_t sub = t - b * p1_subs;
            const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
            const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
            const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
            uint8_t* const tok_u = qsa_u + m * kQwen4FlashNextVerifyQsaTokStride;
            bf16_t* const qproj = reinterpret_cast<bf16_t*>(tok_u + kQwen4FlashNextVerifyQsaTokOffQproj);
            bf16_t* const k_raw = reinterpret_cast<bf16_t*>(tok_u + kQwen4FlashNextVerifyQsaTokOffKRaw);
            bf16_t* const v_raw = reinterpret_cast<bf16_t*>(tok_u + kQwen4FlashNextVerifyQsaTokOffVRaw);
            bf16_t* const idx_qk = reinterpret_cast<bf16_t*>(tok_u + kQwen4FlashNextVerifyQsaTokOffIdxQk);
            bf16_t* const idx_q = shared_idx_q + m * 512u;
            bf16_t* const q_rot = shared_q_rot + m * 6144u;
            bf16_t* const k_rot = shared_k_rot + m * 512u;

            if (sub < qk_subs) {
                const bool is_k = (sub >= q_heads);
                const uint32_t head = is_k ? (sub - q_heads) : sub;
                const bf16_t* src = is_k ? (k_raw + head * 256u) : (qproj + head * 512u);
                const bf16_t* nw = static_cast<const bf16_t*>(
                    args.params[is_k ? ld.p_attn1 : ld.p_attn0].device_ptr);
                bf16_t* dst = (is_k ? k_rot : q_rot) + head * 256u;
                const float x = bf16_ptr(src + tid);
                const float sum_sq = block_reduce_sum_256(x * x, s, tid);
                const float inv = rsqrtf(sum_sq / 256.0f + args.eps);
                const float normed = (x * inv) * (1.0f + bf16_ptr(nw + tid));
                s.red[tid] = normed;
                lds_barrier();
                float y = normed;
                if (tid < 64u) {
                    const uint32_t pi = tid < 32u ? tid : (tid - 32u);
                    const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
                    const float c = args.verify_ctrl->qsa_rope_cos[m][pi];
                    const float sn = args.verify_ctrl->qsa_rope_sin[m][pi];
                    y = tid < 32u ? __fmaf_rn(normed, c, -__fmul_rn(s.red[partner], sn))
                                  : __fmaf_rn(normed, c, __fmul_rn(s.red[partner], sn));
                }
                dst[tid] = to_bf16(y);
            } else if (sub < qk_subs + 4u) {
                const uint32_t ih = sub - qk_subs;
                const bf16_t* src = idx_qk + ih * 128u;
                const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr);
                const float x = tid < 128u ? bf16_ptr(src + tid) : 0.0f;
                const float sum_sq = block_reduce_sum_256(x * x, s, tid);
                const float inv = rsqrtf(sum_sq / 128.0f + args.eps);
                const float normed = tid < 128u
                    ? __bfloat162float(__float2bfloat16((x * inv) * (1.0f + bf16_ptr(nw + tid))))
                    : 0.0f;
                if (tid < 128u) s.red[tid] = normed;
                lds_barrier();
                if (tid < 128u) {
                    float y = normed;
                    if (tid < 64u) {
                        const uint32_t j = tid & 31u;
                        const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                            ? static_cast<float>(args.rope_inv_freq[j])
                            : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                        const float angle = static_cast<float>(pos) * frequency;
                        const float c = cosf(angle);
                        const float fsn = sinf(angle);
                        y = tid < 32u ? (normed * c - s.red[tid + 32u] * fsn)
                                      : (normed * c + s.red[tid - 32u] * fsn);
                    }
                    idx_q[ih * 128u + tid] = to_bf16(y);
                }
            } else if constexpr (kKvDType == KVCacheDType::BF16) {
                if (slot < args.table.max_sequences) {
                    const uint32_t page_tokens = args.kv_bf16.page_tokens;
                    const uint32_t pg_idx = pos / page_tokens;
                    const uint32_t phys = pg_idx < args.table.block_table_stride
                        ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                        : args.kv_bf16.num_pages;
                    if (phys < args.kv_bf16.num_pages) {
                        const size_t tok_off = static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                            static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                            static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token;
                        for (uint32_t kh = 0u; kh < kv_heads; ++kh) {
                            args.kv_bf16.v_pool[tok_off + kh * 256u + tid] = v_raw[kh * 256u + tid];
                        }
                    }
                }
            }
        } else {

            const uint32_t r_idx = t - tok_tasks;
            const uint32_t run_slot = args.verify_ctrl->run_slot[r_idx];
            if (run_slot < args.qsa_state.max_sequences) {
                bf16_t* partial = args.qsa_state.partial_base +
                    static_cast<uint64_t>(run_slot) * args.qsa_state.partial_slot_stride +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_state.partial_layer_stride;
                uint32_t* pool_cnt_p = args.qsa_state.pool_count_base +
                    static_cast<uint64_t>(run_slot) * args.qsa_state.count_slot_stride +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
                uint32_t* part_cnt_p = args.qsa_state.partial_count_base +
                    static_cast<uint64_t>(run_slot) * args.qsa_state.count_slot_stride +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
                uint32_t part_cnt = *part_cnt_p;
                uint32_t pool_cnt = *pool_cnt_p;
                if (part_cnt >= args.qsa_compress_ratio || pool_cnt > args.qsa_max_blocks) {
                    if (tid == 0u) {
                        fn_set_error_word(args.error_word, runtime::ProgramStatus::INVALID_BINDING);
                    }
                    part_cnt = 0u;
                    pool_cnt = 0u;
                }
                const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
                const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
                for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                    const uint32_t m = m_beg + k_i;
                    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                    uint8_t* const tok_u = qsa_u + m * kQwen4FlashNextVerifyQsaTokStride;
                    const bf16_t* const idx_qk =
                        reinterpret_cast<const bf16_t*>(tok_u + kQwen4FlashNextVerifyQsaTokOffIdxQk);
                    if (args.qsa_partial_history != nullptr || args.qsa_count_history != nullptr) {
                        if (m < args.qsa_history_rows && args.qsa_partial_history != nullptr) {
                            bf16_t* hp = args.qsa_partial_history +
                                static_cast<uint64_t>(ld.state_index) * args.qsa_history_partial_state_stride +
                                static_cast<uint64_t>(m) * args.qsa_compress_ratio * 128u;
                            if (tid < 128u) {
                                for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i) {
                                    hp[static_cast<uint64_t>(i) * 128u + tid] =
                                        partial[static_cast<uint64_t>(i) * 128u + tid];
                                }
                            }
                        }
                        if (m < args.qsa_history_rows && tid == 0u && args.qsa_count_history != nullptr) {
                            uint32_t* hcp = args.qsa_count_history +
                                static_cast<uint64_t>(ld.state_index) * args.qsa_history_count_state_stride +
                                static_cast<uint64_t>(m) * 2u;
                            hcp[0] = pool_cnt;
                            hcp[1] = part_cnt;
                        }
                    }
                    const bf16_t* k_in = idx_qk + 512u;
                    if (tid < 128u) partial[static_cast<uint64_t>(part_cnt) * 128u + tid] = k_in[tid];
                    ++part_cnt;
                    __syncthreads();
                    if (part_cnt == args.qsa_compress_ratio) {
                        float mean = 0.0f;
                        if (tid < 128u) {
                            for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i)
                                mean += bf16_ptr(partial + static_cast<uint64_t>(i) * 128u + tid);
                            mean /= static_cast<float>(args.qsa_compress_ratio);
                        }
                        const float sq = block_reduce_sum_256(mean * mean, s, tid);
                        const float inv = detail::qsa::qsa_pooled_key_inv_rms(
                            sq, kQwen4FlashNextIdxHeadDim, kQsaKeyCacheEps);
                        const bf16_t* kw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
                        const float k_normed = tid < 128u
                            ? detail::qsa::qsa_pooled_key_norm_elem(mean, inv, kw, tid)
                            : 0.0f;
                        if (tid < 128u) s.u.rope.pooled_norm[tid] = k_normed;
                        lds_barrier();
                        if (pool_cnt < args.qsa_max_blocks) {
                            float val = 0.0f;
                            if (tid < 128u) {
                                if (tid < 64u) {
                                    const uint32_t start = pos >= args.qsa_compress_ratio - 1u
                                        ? pos - (args.qsa_compress_ratio - 1u) : 0u;
                                    const uint32_t j = tid & 31u;
                                    const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                                        ? static_cast<float>(args.rope_inv_freq[j])
                                        : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                                    const float angle = static_cast<float>(start) * frequency;
                                    const float c = cosf(angle);
                                    const float fsn = sinf(angle);
                                    val = tid < 32u
                                        ? (s.u.rope.pooled_norm[tid] * c - s.u.rope.pooled_norm[tid + 32u] * fsn)
                                        : (s.u.rope.pooled_norm[tid] * c + s.u.rope.pooled_norm[tid - 32u] * fsn);
                                } else {
                                    val = k_normed;
                                }
                            }
                            qsa_mk_store_pooled_block(args.qsa_state, run_slot, ld.state_index, pool_cnt, val, s, tid);
                            ++pool_cnt;
                            qsa_mk_update_coarse_block(args.qsa_state, run_slot, ld.state_index, pool_cnt, tid);
                        }
                        part_cnt = 0u;
                        __syncthreads();
                    }
                }
                if (tid == 0u) {
                    *part_cnt_p = part_cnt;
                    *pool_cnt_p = pool_cnt;
                }
            }
        }
        if (t + grid_n < p1_tasks) lds_barrier();
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    uint64_t ts_lo = 0ull, ts_hi = 0ull;
    uint32_t ts_cnt = 0u, ts_max_coarse = 0u;
    uint64_t os_lo = 0ull, os_hi = 0ull;
    uint32_t os_cnt = 0u, os_max_vis = 0u;
    for (uint32_t b = 0u; b < batch_n; ++b) {
        const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
        const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
        if (visible_blocks > args.qsa_top_k && slot < args.qsa_state.max_sequences) {
            const uint64_t mv = static_cast<uint64_t>(m);
            const uint32_t num_coarse = visible_blocks >> 4u;
            const bool use_ts =
                (args.qsa_two_stage != 0u) &&
                (args.qsa_state.coarse_base != nullptr) &&
                (visible_blocks >= args.qsa_two_stage_min_blocks) &&
                (num_coarse > args.qsa_coarse_top_m) &&
                (num_coarse <= args.qsa_state.max_coarse_blocks);
            if (use_ts) {
                if (ts_cnt < 8u) ts_lo |= mv << (ts_cnt * 8u);
                else ts_hi |= mv << ((ts_cnt - 8u) * 8u);
                ++ts_cnt;
                if (num_coarse > ts_max_coarse) ts_max_coarse = num_coarse;
            } else {
                if (os_cnt < 8u) os_lo |= mv << (os_cnt * 8u);
                else os_hi |= mv << ((os_cnt - 8u) * 8u);
                ++os_cnt;
                if (visible_blocks > os_max_vis) os_max_vis = visible_blocks;
            }
        }
    }
    constexpr size_t kYprimeFloats = static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 16384u;
    uint32_t* const yprime_u32 = reinterpret_cast<uint32_t*>(args.scratch + kQwen4FlashNextVerifyOffYprime);
    uint32_t* const topk_ws = reinterpret_cast<uint32_t*>(attn_partials);
    const uint32_t ts_row_stride = (ts_max_coarse + 31u) & ~31u;
    const uint32_t ts_wave_cap = (ts_cnt > 0u && ts_row_stride > 0u && ts_row_stride <= kYprimeFloats)
        ? static_cast<uint32_t>(kYprimeFloats / ts_row_stride)
        : 0u;
    const uint32_t ts_wave0_n = (ts_wave_cap > 0u)
        ? (ts_cnt < ts_wave_cap ? ts_cnt : ts_wave_cap)
        : (ts_cnt > 0u && args.qsa_scores != nullptr ? 1u : 0u);
    uint32_t* const ts_scores_buf = (ts_wave_cap > 0u)
        ? yprime_u32
        : reinterpret_cast<uint32_t*>(args.qsa_scores);

    const uint32_t os_row_stride = (os_max_vis + 31u) & ~31u;
    const uint32_t os_wave_cap = (os_cnt > 0u && os_row_stride > 0u && os_row_stride <= kYprimeFloats)
        ? static_cast<uint32_t>(kYprimeFloats / os_row_stride)
        : 0u;
    const uint32_t os_wave0_n = (os_wave_cap > 0u)
        ? (os_cnt < os_wave_cap ? os_cnt : os_wave_cap)
        : (os_cnt > 0u && args.qsa_scores != nullptr ? 1u : 0u);
    uint32_t* const os_scores_buf = (os_wave_cap > 0u)
        ? yprime_u32
        : reinterpret_cast<uint32_t*>(args.qsa_scores);
    const bool overlap_ts = (ts_wave0_n > 0u);
    const bool overlap_os = (!overlap_ts && os_wave0_n > 0u);
    constexpr uint32_t kv_heads_wr = (kTpSize == 1u) ? 2u : 1u;
    const uint32_t kv_ctas = batch_n * kv_heads_wr;

    if (cta < kv_ctas) {
        const uint32_t b = (kv_heads_wr == 1u) ? cta : (cta >> 1u);
        const uint32_t kv_head = (kv_heads_wr == 1u) ? 0u : (cta & 1u);
        const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        if (slot < args.table.max_sequences) {
            uint8_t* const tok_u = qsa_u + m * kQwen4FlashNextVerifyQsaTokStride;
            const bf16_t* const v_raw = reinterpret_cast<const bf16_t*>(tok_u + kQwen4FlashNextVerifyQsaTokOffVRaw);
            const bf16_t* const k_rot = shared_k_rot + m * 512u;
            if constexpr (kKvDType == KVCacheDType::BF16) {
                const uint32_t page_tokens = args.kv_bf16.page_tokens;
                const uint32_t pg_idx = pos / page_tokens;
                const uint32_t phys = pg_idx < args.table.block_table_stride
                    ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                    : args.kv_bf16.num_pages;
                if (phys < args.kv_bf16.num_pages) {
                    const size_t tok_off =
                        static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                        static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                        static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token +
                        kv_head * 256u;
                    args.kv_bf16.k_pool[tok_off + tid] = k_rot[kv_head * 256u + tid];
                }
            } else if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
                const uint32_t page_tokens = args.kv_fp8.page_tokens;
                const uint32_t pg_idx = pos / page_tokens;
                const uint32_t tok_in_pg = pos % page_tokens;
                const uint32_t phys = pg_idx < args.table.block_table_stride
                    ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                    : args.kv_fp8.num_pages;
                if (phys < args.kv_fp8.num_pages) {
                    const float kf = bf16_ptr(k_rot + kv_head * 256u + tid);
                    const float vf = bf16_ptr(v_raw + kv_head * 256u + tid);
                    const uint32_t warp = tid >> 5u;
                    const uint32_t lane = tid & 31u;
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
                            s.red[16u] = (bkm == 0.0f) ? 1.0f : (bkm / 448.0f);
                            s.red[17u] = (bvm == 0.0f) ? 1.0f : (bvm / 448.0f);
                        }
                    }
                    lds_barrier();
                    const float k_sc = s.red[16u];
                    const float v_sc = s.red[17u];
                    const size_t si =
                        ((static_cast<size_t>(ld.state_index) * args.kv_fp8.num_pages + phys) *
                             page_tokens + tok_in_pg) * args.kv_fp8.kv_heads + kv_head;
                    const size_t elem = si * 256u + tid;
                    reinterpret_cast<uint8_t*>(args.kv_fp8.k_pool)[elem] = fn_cvt_fp8_e4m3(kf / k_sc);
                    reinterpret_cast<uint8_t*>(args.kv_fp8.v_pool)[elem] = fn_cvt_fp8_e4m3(vf / v_sc);
                    if (tid == 0u) {
                        args.kv_fp8.k_scale_pool[si] = k_sc;
                        args.kv_fp8.v_scale_pool[si] = v_sc;
                    }
                }
            } else {
                const uint32_t page_tokens = args.rotg4_page_tokens;
                const uint32_t logical = pos / page_tokens;
                const uint32_t tok_in_pg = pos % page_tokens;
                const uint32_t phys = (logical < args.table.block_table_stride)
                    ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + logical]
                    : args.rotg4_num_pages;
                if (phys < args.rotg4_num_pages) {
                    const uint32_t warp = tid >> 5u;
                    const uint32_t lane = tid & 31u;
                    bool is_host = false;
                    const uint64_t global_vec = rotg4_tiered_gvec(
                        args, ld.state_index, phys, page_tokens, tok_in_pg, kv_head, is_host);
                    uint32_t sid = 0xFFFFFFFFu;
                    if (args.rotg4_format.sink_tokens > 0u && pos < args.rotg4_format.sink_tokens &&
                        args.rotg4_page_sink_ids != nullptr && args.rotg4_sink_slots > 0u &&
                        tok_in_pg < args.rotg4_sink_slot_tokens) {
                        sid = args.rotg4_page_sink_ids[phys];
                    }
                    if (is_host && tid == 0u && args.far_lru.num_sets != 0u) {
                        const uint32_t vram_pages = args.rotg4_vram_num_pages != 0u
                            ? args.rotg4_vram_num_pages
                            : args.rotg4_num_pages;
                        detail::rotg4_far_lru_invalidate_host_blk(
                            args.far_lru, ld.state_index, phys - vram_pages, tok_in_pg, page_tokens);
                    }
                    if (warp < 2u) {
                        const bool is_k = (warp == 0u);
                        float x[8];
                        const bf16_t* src = (is_k ? k_rot : v_raw) + kv_head * 256u + lane * 8u;
                        const uint32_t salt = is_k ? rot::kSaltKQ : rot::kSaltVO;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            x[j] = fminf(65504.0f, fmaxf(-65504.0f, bf16_ptr(src + j))) *
                                rot::sign_of((lane + s.tile) * 8u + j, salt);
                        rot::wht32_warp(x, lane);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
                        if (sid < args.rotg4_sink_slots && args.k_rotg4_sink_pool_mut != nullptr &&
                            args.v_rotg4_sink_pool_mut != nullptr) {
                            const uint64_t soff =
                                (static_cast<uint64_t>(ld.state_index) * args.rotg4_sink_slots + sid) *
                                    args.rotg4_sink_slot_tokens * args.rotg4_kv_heads * 256u +
                                (static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head) * 256u +
                                lane * 8u;
                            uint16_t* dst = (is_k ? args.k_rotg4_sink_pool_mut : args.v_rotg4_sink_pool_mut) + soff;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j)
                                dst[j] = __half_as_ushort(__float2half(x[j]));
                        } else {
                            const uint32_t k_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                            uint8_t* slot_ptr = is_k
                                ? ((is_host ? args.k_rotg4_host_pool_mut : args.k_rotg4_pool_mut) + global_vec * k_bytes)
                                : ((is_host ? args.v_rotg4_host_pool_mut : args.v_rotg4_pool_mut) + global_vec * 136u);
                            const uint32_t bits = is_k ? args.rotg4_format.k_bits : 4u;
                            const uint32_t g = lane >> 2u;
                            float sq = 0.0f, amax = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                sq += x[j] * x[j];
                                amax = fmaxf(amax, fabsf(x[j]));
                            }
                            const float rms_g = sqrtf(rot::sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
                            const float amax_g = rot::sub4_max(amax);
                            constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};
                            uint32_t p4 = 0u, m8 = 0u;
                            uint32_t final_rg = 0u, final_mode = 0u;
                            uint16_t final_h16 = 0u;
                            if (bits == 5u) {
                                float best_s = 0.0f, best_score = -1.0f;
                                if (amax_g > 0.0f) {
                                    for (int ci = 0; ci < 4; ++ci) {
                                        const float s0 = kGaussCands[ci] * rms_g;
                                        const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                        float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const uint32_t code = rot::nearest_g5(x[j] * inv_s);
                                            const float qv = rot::kG5F32[code];
                                            xc += x[j] * qv;
                                            cc += qv * qv;
                                        }
                                        xc = rot::sub4_sum(xc);
                                        cc = rot::sub4_sum(cc);
                                        const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                        const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                        if (sc_val > best_score) { best_score = sc_val; best_s = s1; }
                                    }
                                }
                                const float sv = rot::groups_max(best_s);
                                const __half hv = __float2half(fminf(sv, 65504.0f));
                                const float svq = __half2float(hv);
                                uint32_t rg = 0u;
                                if (svq > 0.0f) {
                                    const int r = static_cast<int>(lrintf(63.0f * (best_s / svq)));
                                    rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                                }
                                final_rg = rg;
                                final_mode = 0u;
                                final_h16 = static_cast<uint16_t>(__half_as_ushort(hv) & 0x7FFFu);
                                const float fscale = svq * (static_cast<float>(rg) * rot::kInv63);
                                const float invf = 1.0f / fmaxf(fscale, 1e-12f);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t c = rot::nearest_g5(x[j] * invf);
                                    p4 |= (c & 0xFu) << (j * 4u);
                                    m8 |= ((c >> 4u) & 1u) << j;
                                }
                            } else {
                                float best_s0 = 0.0f, best_sc0 = -1.0f;
                                if (amax_g > 0.0f) {
                                    for (int ci = 0; ci < 4; ++ci) {
                                        const float s0 = kGaussCands[ci] * rms_g;
                                        const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                        float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const uint32_t c = rot::nearest_g4(x[j] * inv_s);
                                            const float qv = rot::kG4F32[c];
                                            xc += x[j] * qv;
                                            cc += qv * qv;
                                        }
                                        xc = rot::sub4_sum(xc);
                                        cc = rot::sub4_sum(cc);
                                        const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                        const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                        if (sc_val > best_sc0) { best_sc0 = sc_val; best_s0 = s1; }
                                    }
                                }
                                const float sv0 = rot::groups_max(best_s0);
                                const __half hv0 = __float2half(fminf(sv0, 65504.0f));
                                const float sv0q = __half2float(hv0);
                                uint32_t rg0 = 0u;
                                if (sv0q > 0.0f) {
                                    const int r = static_cast<int>(lrintf(63.0f * (best_s0 / sv0q)));
                                    rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                                }
                                const float sq0 = sv0q * (static_cast<float>(rg0) * rot::kInv63);
                                const float inv0 = 1.0f / fmaxf(sq0, 1e-12f);
                                float err0 = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t c = rot::nearest_g4(x[j] * inv0);
                                    const float d = x[j] - rot::kG4F32[c] * sq0;
                                    err0 += d * d;
                                }
                                err0 = rot::groups_sum(rot::sub4_sum(err0));

                                const float s1 = amax_g / rot::kMidRiseMaxF32;
                                const float sv1 = rot::groups_max(s1);
                                const __half hv1 = __float2half(fminf(sv1, 65504.0f));
                                const float sv1q = __half2float(hv1);
                                uint32_t rg1 = 0u;
                                if (sv1q > 0.0f) {
                                    const int r = static_cast<int>(lrintf(63.0f * (s1 / sv1q)));
                                    rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                                }
                                const float step1 = (sv1q * (static_cast<float>(rg1) * rot::kInv63)) * rot::kInv55;
                                const float inv1 = 1.0f / fmaxf(step1, 1e-12f);
                                float err1 = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t c = rot::nearest_m4(x[j] * inv1);
                                    const float d = x[j] - (2.0f * static_cast<float>(c) - 15.0f) * step1;
                                    err1 += d * d;
                                }
                                err1 = rot::groups_sum(rot::sub4_sum(err1));
                                const bool use_mr = (err1 < err0);
                                final_mode = use_mr ? 1u : 0u;
                                final_rg = use_mr ? rg1 : rg0;
                                final_h16 = static_cast<uint16_t>(__half_as_ushort(use_mr ? hv1 : hv0) & 0x7FFFu);
                                const float fscale = use_mr ? step1 : sq0;
                                const float invf = 1.0f / fmaxf(fscale, 1e-12f);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t c = use_mr ? rot::nearest_m4(x[j] * invf)
                                                              : rot::nearest_g4(x[j] * invf);
                                    p4 |= (c & 0xFu) << (j * 4u);
                                }
                            }
                            reinterpret_cast<uint32_t*>(slot_ptr)[lane] = p4;
                            if (bits == 5u) {
                                const uint32_t sub_l = lane & 3u;
                                uint32_t mw = m8 << (sub_l * 8u);
                                mw |= __shfl_xor(mw, 1, 32);
                                mw |= __shfl_xor(mw, 2, 32);
                                if (sub_l == 0u) reinterpret_cast<uint32_t*>(slot_ptr + 128u)[g] = mw;
                            }
                            const uint64_t rc = ((lane & 3u) == 0u)
                                ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u)) : 0ull;
                            uint32_t rlo = static_cast<uint32_t>(rc), rhi = static_cast<uint32_t>(rc >> 32u);
                            rlo |= __shfl_xor(rlo, 4, 32); rlo |= __shfl_xor(rlo, 8, 32); rlo |= __shfl_xor(rlo, 16, 32);
                            rhi |= __shfl_xor(rhi, 4, 32); rhi |= __shfl_xor(rhi, 8, 32); rhi |= __shfl_xor(rhi, 16, 32);
                            if (lane == 0u) {
                                const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                                    (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                                    ((static_cast<uint64_t>(rlo) | (static_cast<uint64_t>(rhi) << 32u)) << 16u);
                                rot::store_rotg4_hdr(slot_ptr, bits == 5u ? 168u : 136u, hdr);
                            }
                        }
                    }
                }
            }
        }
    } else if (overlap_ts) {
        qsa_coarse_score_rows_parallel(
            args, ld, shared_idx_q, ts_scores_buf, ts_row_stride,
            ts_lo, ts_hi, 0u, ts_wave0_n,
            cta - kv_ctas, active_grid_size() - kv_ctas, s, tid);
    } else if (overlap_os) {
        qsa_score_rows_parallel(
            args, ld, shared_idx_q, os_scores_buf, os_row_stride,
            os_lo, os_hi, 0u, os_wave0_n,
            cta - kv_ctas, active_grid_size() - kv_ctas, s, tid);
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    if (ts_wave0_n > 0u) {
        const uint32_t top_m = args.qsa_coarse_top_m < kQwen4FlashNextIdxTopK
            ? args.qsa_coarse_top_m
            : kQwen4FlashNextIdxTopK;
        qsa_multi_cta_topk_wave<1u>(
            args, ts_scores_buf, ts_row_stride, topk_ws,
            ts_lo, ts_hi, 0u, ts_wave0_n, top_m, next_epoch, s, cta, tid);

        const uint32_t ts_step = ts_wave_cap > 0u ? ts_wave_cap : 1u;
        for (uint32_t w0 = ts_wave0_n; w0 < ts_cnt; w0 += ts_step) {
            const uint32_t wn = (ts_cnt - w0) < ts_step ? (ts_cnt - w0) : ts_step;
            qsa_coarse_score_rows_parallel(
                args, ld, shared_idx_q, ts_scores_buf, ts_row_stride,
                ts_lo, ts_hi, w0, wn, cta, active_grid_size(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            qsa_multi_cta_topk_wave<1u>(
                args, ts_scores_buf, ts_row_stride, topk_ws,
                ts_lo, ts_hi, w0, wn, top_m, next_epoch, s, cta, tid);
        }

        const uint32_t fine_row_stride = (((top_m + 1u) * 16u) + 31u) & ~31u;
        qsa_fine_score_rows_parallel(
            args, ld, shared_idx_q, yprime_u32, fine_row_stride,
            ts_lo, ts_hi, 0u, ts_cnt, cta, active_grid_size(), s, tid);
        grid_barrier(args.ctrl, next_epoch, tid);
        qsa_multi_cta_topk_wave<2u>(
            args, yprime_u32, fine_row_stride, topk_ws,
            ts_lo, ts_hi, 0u, ts_cnt, args.qsa_top_k, next_epoch, s, cta, tid);
    }

    if (os_wave0_n > 0u) {
        if (!overlap_os) {
            qsa_score_rows_parallel(
                args, ld, shared_idx_q, os_scores_buf, os_row_stride,
                os_lo, os_hi, 0u, os_wave0_n, cta, active_grid_size(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
        }
        if (os_max_vis > 2048u) {
            qsa_multi_cta_topk_wave<0u>(
                args, os_scores_buf, os_row_stride, topk_ws,
                os_lo, os_hi, 0u, os_wave0_n, args.qsa_top_k, next_epoch, s, cta, tid);
        } else {
            if (cta < os_wave0_n) {
                const uint32_t m = unpack_qsa_active_m(os_lo, os_hi, cta);
                const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
                const uint32_t visible_blocks =
                    complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                const uint32_t* const row_scores = os_scores_buf + static_cast<size_t>(cta) * os_row_stride;
                qsa_cta_local_topk(
                    row_scores, visible_blocks, complete, args.qsa_max_blocks, args.qsa_top_k,
                    args.verify_ctrl->qsa_batch_sel_blocks[m],
                    &args.verify_ctrl->qsa_batch_sel_cnt[m], s, tid);
            }
            grid_barrier(args.ctrl, next_epoch, tid);
        }

        const uint32_t step = os_wave_cap > 0u ? os_wave_cap : 1u;
        for (uint32_t w0 = os_wave0_n; w0 < os_cnt; w0 += step) {
            const uint32_t wn = (os_cnt - w0) < step ? (os_cnt - w0) : step;
            qsa_score_rows_parallel(
                args, ld, shared_idx_q, os_scores_buf, os_row_stride,
                os_lo, os_hi, w0, wn, cta, active_grid_size(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            if (os_max_vis > 2048u) {
                qsa_multi_cta_topk_wave<0u>(
                    args, os_scores_buf, os_row_stride, topk_ws,
                    os_lo, os_hi, w0, wn, args.qsa_top_k, next_epoch, s, cta, tid);
            } else {
                if (cta < wn) {
                    const uint32_t m = unpack_qsa_active_m(os_lo, os_hi, w0 + cta);
                    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
                    const uint32_t visible_blocks =
                        complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                    const uint32_t* const row_scores =
                        os_scores_buf + static_cast<size_t>(cta) * os_row_stride;
                    qsa_cta_local_topk(
                        row_scores, visible_blocks, complete, args.qsa_max_blocks, args.qsa_top_k,
                        args.verify_ctrl->qsa_batch_sel_blocks[m],
                        &args.verify_ctrl->qsa_batch_sel_cnt[m], s, tid);
                }
                grid_barrier(args.ctrl, next_epoch, tid);
            }
        }
    }

    if constexpr (kKvDType == KVCacheDType::ROTG4) {
        if (args.far_lru.num_sets != 0u && args.k_rotg4_host_pool != nullptr) {
            rotg4_far_lru_run_batch(
                args, ld.state_index, batch_n, active_lo, active_hi,
                next_epoch, s, cta, tid);
        }
    }

    constexpr uint32_t q_groups_attn = (kQwen4FlashNextQHeads / kTpSize) / 6u;
    const uint32_t head_groups = batch_n * q_groups_attn;
    const uint32_t splits = active_grid_size() / head_groups;
    const uint32_t primary_ctas = head_groups * splits;
    const uint32_t q_sp = cta / splits;
    const uint32_t split = cta - q_sp * splits;
    const uint32_t partial_cta = cta;
    const float attn_scale = 1.0f / sqrtf(256.0f);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
#if defined(SHELF_GPU_MCU_HSACO)
    constexpr bool kUseTp4Rotg4DualHead = false;
#else
    constexpr bool kUseTp4Rotg4DualHead = (kTpSize == 4u && kKvDType == KVCacheDType::ROTG4);
#endif
    if constexpr (kUseTp4Rotg4DualHead) {

        if (cta < primary_ctas) {
            const uint32_t b = q_sp;
            const uint32_t kv_head = 0u;
            const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
            const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
            const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
            const bf16_t* const q_rot = shared_q_rot + m * 6144u;
            const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
            const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
            const bool all_vis = (visible_blocks <= args.qsa_top_k);
            uint32_t sel_cnt = 0u;
            if (all_vis) {
                sel_cnt = visible_blocks + ((complete < args.qsa_max_blocks) ? 1u : 0u);
            } else if (slot < args.qsa_state.max_sequences) {
                sel_cnt = args.verify_ctrl->qsa_batch_sel_cnt[m];
            }
            if (sel_cnt > kQwen4FlashNextIdxTopK + 1u) sel_cnt = kQwen4FlashNextIdxTopK + 1u;
            const uint32_t visible_tok = pos + 1u;
            const bool active_w = (warp < 6u);
            const uint32_t sub_sp = (warp >= 3u) ? 1u : 0u;
            const uint32_t qh_grp = sub_sp ? (warp - 3u) : warp;
            const uint32_t total_sp = splits * 2u;
            const uint32_t my_sp = split * 2u + sub_sp;
            const uint32_t sb_begin = active_w ? ((my_sp * sel_cnt) / total_sp) : 0u;
            const uint32_t sb_end = active_w ? (((my_sp + 1u) * sel_cnt) / total_sp) : 0u;

            float q_reg[2][8];
            if (active_w && slot < args.table.max_sequences) {
#pragma unroll
                for (uint32_t h_i = 0u; h_i < 2u; ++h_i) {
                    const uint32_t qh = qh_grp * 2u + h_i;
                    const bf16_t* qp = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        q_reg[h_i][j] = bf16_ptr(qp + j) * rot::sign_of((lane + s.tile) * 8u + j, rot::kSaltKQ);
                    rot::wht32_warp(q_reg[h_i], lane);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) q_reg[h_i][j] *= attn_scale;
                }
            }

            float o_acc[2][8] = {
                {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};
            float m_run[2] = {-1e30f, -1e30f};
            float l_run[2] = {0.f, 0.f};

            if (active_w && slot < args.table.max_sequences) {
                const uint32_t pt = args.rotg4_page_tokens;
                const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                const uint32_t pt_shift = pt_pow2 ? (__ffs(pt) - 1u) : 0u;
                const uint32_t pt_mask = pt - 1u;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                const uint32_t g = lane >> 2u;
                const float g4_lut = rot::kG4F32[lane & 15u];
                const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
                const bool has_sink_pools =
                    (args.rotg4_format.sink_tokens > 0u) &&
                    (args.rotg4_page_sink_ids != nullptr) && (args.rotg4_sink_slots > 0u) &&
                    (args.k_rotg4_sink_pool != nullptr) && (args.v_rotg4_sink_pool != nullptr);
                const bool has_far_lru =
                    (args.far_lru.num_sets != 0u) && (args.k_rotg4_host_pool != nullptr);
                const uint64_t lru_layer_base = has_far_lru
                    ? static_cast<uint64_t>(ld.state_index) * args.far_lru.slots_per_layer
                    : 0ull;
                const uint32_t lru_row_base = b * (kQwen4FlashNextIdxTopK + 1u);

                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = all_vis
                        ? ((sb < visible_blocks) ? sb : complete)
                        : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    if (tok0 >= visible_tok) continue;
                    const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                        ? (visible_tok - tok0) : args.qsa_compress_ratio;
                    const int32_t lru_slot = has_far_lru ? args.far_lru.slot_map[lru_row_base + sb] : -1;
                    const bool block_may_sink = has_sink_pools && (tok0 < args.rotg4_format.sink_tokens);
                    if (lru_slot >= 0 || (pt_pow2 && ((tok0 & pt_mask) + cells <= pt))) {
                        const uint8_t* k_base = nullptr;
                        const uint8_t* v_base = nullptr;
                        uint32_t tok_in_pg0 = 0u;
                        uint32_t page_sid = 0xFFFFFFFFu;
                        bool check_sink = false;
                        if (lru_slot >= 0) {
                            const uint64_t cslot = lru_layer_base + static_cast<uint32_t>(lru_slot);
                            k_base = args.far_lru.k_cache + cslot * args.far_lru.k_blk_bytes;
                            v_base = args.far_lru.v_cache + cslot * args.far_lru.v_blk_bytes;
                        } else {
                            const uint32_t pg_idx = tok0 >> pt_shift;
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.rotg4_num_pages;
                            if (phys >= args.rotg4_num_pages) continue;
                            tok_in_pg0 = tok0 & pt_mask;
                            bool is_host = false;
                            const uint64_t gvec_base = rotg4_tiered_gvec(
                                args, ld.state_index, phys, pt, tok_in_pg0, kv_head, is_host);
                            page_sid = block_may_sink ? args.rotg4_page_sink_ids[phys] : 0xFFFFFFFFu;
                            check_sink = block_may_sink;
                            k_base = (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) +
                                     gvec_base * k_slot_bytes;
                            v_base = (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) +
                                     gvec_base * 136u;
                        }
                        const uint64_t k_step = static_cast<uint64_t>(args.rotg4_kv_heads) * k_slot_bytes;
                        const uint64_t v_step = static_cast<uint64_t>(args.rotg4_kv_heads) * 136u;
                        for (uint32_t c = 0u; c < cells; ++c) {
                            const uint32_t tok_in_pg = tok_in_pg0 + c;
                            const bool use_sink = check_sink &&
                                (tok0 + c < args.rotg4_format.sink_tokens) &&
                                (tok_in_pg < args.rotg4_sink_slot_tokens) &&
                                (page_sid < args.rotg4_sink_slots);
                            rotg4_attn_step_2h(
                                args, ld.state_index, kv_head, lane, g, k_slot_bytes,
                                sink_elems_tok, sink_elems_slot, tok_in_pg, page_sid, use_sink,
                                k_base + static_cast<uint64_t>(c) * k_step,
                                v_base + static_cast<uint64_t>(c) * v_step,
                                g4_lut, q_reg, m_run, l_run, o_acc);
                        }
                    } else {
                        for (uint32_t c = 0u; c < cells; ++c) {
                            const uint32_t kpos = tok0 + c;
                            const uint32_t pg_idx = pt_pow2 ? (kpos >> pt_shift) : (kpos / pt);
                            const uint32_t tok_in_pg = pt_pow2 ? (kpos & pt_mask) : (kpos % pt);
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.rotg4_num_pages;
                            if (phys >= args.rotg4_num_pages) continue;
                            bool is_host = false;
                            const uint64_t gvec = rotg4_tiered_gvec(
                                args, ld.state_index, phys, pt, tok_in_pg, kv_head, is_host);
                            uint32_t sid = 0xFFFFFFFFu;
                            if (block_may_sink && kpos < args.rotg4_format.sink_tokens &&
                                tok_in_pg < args.rotg4_sink_slot_tokens) {
                                sid = args.rotg4_page_sink_ids[phys];
                            }
                            const bool use_sink = block_may_sink && (sid < args.rotg4_sink_slots);
                            const uint8_t* const ks =
                                (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) + gvec * k_slot_bytes;
                            const uint8_t* const vs =
                                (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) + gvec * 136u;
                            rotg4_attn_step_2h(
                                args, ld.state_index, kv_head, lane, g, k_slot_bytes,
                                sink_elems_tok, sink_elems_slot, tok_in_pg, sid, use_sink,
                                ks, vs, g4_lut, q_reg, m_run, l_run, o_acc);
                        }
                    }
                }
            }

#pragma clang loop unroll(disable)
            for (uint32_t h_i = 0u; h_i < 2u; ++h_i) {
                if (active_w) {
                    float* lds_o = s.u.exl3.accum + warp * 256u + lane * 8u;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) lds_o[j] = o_acc[h_i][j];
                    if (lane == 0u) {
                        s.red[warp * 2u + 0u] = m_run[h_i];
                        s.red[warp * 2u + 1u] = l_run[h_i];
                    }
                }
                lds_barrier();
                if (warp < 3u) {
                    const uint32_t qh = warp * 2u + h_i;
                    const float m0 = s.red[warp * 2u + 0u];
                    const float l0 = s.red[warp * 2u + 1u];
                    const float m1 = s.red[(warp + 3u) * 2u + 0u];
                    const float l1 = s.red[(warp + 3u) * 2u + 1u];
                    const float* o0 = s.u.exl3.accum + warp * 256u + lane * 8u;
                    const float* o1 = s.u.exl3.accum + (warp + 3u) * 256u + lane * 8u;
                    float gm = -1e30f, gl = 0.0f;
                    float go[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    if (l0 > 0.0f && m0 > -1e29f) {
                        gm = m0; gl = l0;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) go[j] = o0[j];
                    }
                    if (l1 > 0.0f && m1 > -1e29f) {
                        if (gl == 0.0f) {
                            gm = m1; gl = l1;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) go[j] = o1[j];
                        } else {
                            const float mn = fmaxf(gm, m1);
                            const float ao = __expf(gm - mn);
                            const float as = __expf(m1 - mn);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) go[j] = go[j] * ao + o1[j] * as;
                            gl = gl * ao + l1 * as;
                            gm = mn;
                        }
                    }
                    float* dst = attn_partials +
                        (static_cast<size_t>(partial_cta) * 6u + qh) * kRotG4PartialFloats;
                    if (lane == 0u) { dst[0] = gm; dst[1] = gl; }
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) dst[2u + lane * 8u + j] = go[j];
                }
                lds_barrier();
            }
        }
    } else if (cta < primary_ctas && warp < 6u) {
        const uint32_t b = (kTpSize == 4u) ? q_sp : (kTpSize == 2u ? (q_sp >> 1u) : (q_sp >> 2u));
        const uint32_t qg = (kTpSize == 4u) ? 0u : (kTpSize == 2u ? (q_sp & 1u) : (q_sp & 3u));
        const uint32_t kv_head = (kTpSize > 1u) ? 0u : (qg >> 1u);
        const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        const bf16_t* const q_rot = shared_q_rot + m * 6144u;
        const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
        const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
        const bool all_vis = (visible_blocks <= args.qsa_top_k);
        uint32_t sel_cnt = 0u;
        if (all_vis) {
            sel_cnt = visible_blocks + ((complete < args.qsa_max_blocks) ? 1u : 0u);
        } else if (slot < args.qsa_state.max_sequences) {
            sel_cnt = args.verify_ctrl->qsa_batch_sel_cnt[m];
        }
        if (sel_cnt > kQwen4FlashNextIdxTopK + 1u) sel_cnt = kQwen4FlashNextIdxTopK + 1u;
        const uint32_t visible_tok = pos + 1u;
        const uint32_t sb_begin = (split * sel_cnt) / splits;
        const uint32_t sb_end = ((split + 1u) * sel_cnt) / splits;

        const uint32_t qh = qg * 6u + warp;

        if constexpr (kKvDType == KVCacheDType::BF16 || kKvDType == KVCacheDType::FP8_E4M3) {
            float q_reg[8];
            const bf16_t* q_ptr = q_rot + qh * 256u + lane * 8u;
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) q_reg[d] = bf16_ptr(q_ptr + d) * attn_scale;

            float o_reg[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (slot < args.table.max_sequences) {
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                if constexpr (kKvDType == KVCacheDType::BF16) {
                    const uint32_t pt = args.kv_bf16.page_tokens;
                    const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                    const uint32_t pt_shift = pt_pow2 ? (__ffs(pt) - 1u) : 0u;
                    const uint32_t pt_mask = pt - 1u;
                    for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                        const uint32_t blk = all_vis
                            ? ((sb < visible_blocks) ? sb : complete)
                            : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                        const uint32_t tok0 = blk * args.qsa_compress_ratio;
                        if (tok0 >= visible_tok) continue;
                        const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                            ? (visible_tok - tok0) : args.qsa_compress_ratio;
                        for (uint32_t c = 0u; c < cells; ++c) {
                            const uint32_t k_idx = tok0 + c;
                            const uint32_t pg_idx = pt_pow2 ? (k_idx >> pt_shift) : (k_idx / pt);
                            const uint32_t tok_in_pg = pt_pow2 ? (k_idx & pt_mask) : (k_idx % pt);
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.kv_bf16.num_pages;
                            if (phys >= args.kv_bf16.num_pages) continue;
                            const size_t base =
                                static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                                static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                                static_cast<size_t>(tok_in_pg) * args.kv_bf16.elems_per_token +
                                kv_head * 256u + lane * 8u;
                            const uint4 kw = *reinterpret_cast<const uint4*>(args.kv_bf16.k_pool + base);
                            const short* kp = reinterpret_cast<const short*>(&kw);
                            float dot = 0.0f;
#pragma unroll
                            for (uint32_t d = 0u; d < 8u; ++d) dot += q_reg[d] * bf16_short(kp[d]);
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off);

                            const float m_new = fmaxf(m_run, dot);
                            const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
                            const float p = __expf(dot - m_new);
                            l_run = l_run * alpha + p;
                            m_run = m_new;

                            const uint4 vw = *reinterpret_cast<const uint4*>(args.kv_bf16.v_pool + base);
                            const short* vp = reinterpret_cast<const short*>(&vw);
#pragma unroll
                            for (uint32_t d = 0u; d < 8u; ++d) o_reg[d] = o_reg[d] * alpha + p * bf16_short(vp[d]);
                        }
                    }
                } else {
                    const uint32_t pt = args.kv_fp8.page_tokens;
                    const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                    const uint32_t pt_shift = pt_pow2 ? (__ffs(pt) - 1u) : 0u;
                    const uint32_t pt_mask = pt - 1u;
                    const uint8_t* const k_pool = reinterpret_cast<const uint8_t*>(args.kv_fp8.k_pool);
                    const uint8_t* const v_pool = reinterpret_cast<const uint8_t*>(args.kv_fp8.v_pool);
                    const float* const k_scales = args.kv_fp8.k_scale_pool;
                    const float* const v_scales = args.kv_fp8.v_scale_pool;
                    const size_t layer_pg_base = static_cast<size_t>(ld.state_index) * args.kv_fp8.num_pages;
                    const uint32_t kvh = args.kv_fp8.kv_heads;
                    for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                        const uint32_t blk = all_vis
                            ? ((sb < visible_blocks) ? sb : complete)
                            : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                        const uint32_t tok0 = blk * args.qsa_compress_ratio;
                        if (tok0 >= visible_tok) continue;
                        const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                            ? (visible_tok - tok0) : args.qsa_compress_ratio;
                        for (uint32_t c = 0u; c < cells; ++c) {
                            const uint32_t k_idx = tok0 + c;
                            const uint32_t pg_idx = pt_pow2 ? (k_idx >> pt_shift) : (k_idx / pt);
                            const uint32_t tok_in_pg = pt_pow2 ? (k_idx & pt_mask) : (k_idx % pt);
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.kv_fp8.num_pages;
                            if (phys >= args.kv_fp8.num_pages) continue;
                            const size_t si = ((layer_pg_base + phys) * pt + tok_in_pg) * kvh + kv_head;
                            const size_t elem = si * 256u + lane * 8u;
                            const uint2 kw = *reinterpret_cast<const uint2*>(k_pool + elem);
                            float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
                            fn_unpack_fp8_4(kw.x, kf0, kf1, kf2, kf3);
                            fn_unpack_fp8_4(kw.y, kf4, kf5, kf6, kf7);
                            float dot = q_reg[0] * kf0 + q_reg[1] * kf1 + q_reg[2] * kf2 + q_reg[3] * kf3 +
                                        q_reg[4] * kf4 + q_reg[5] * kf5 + q_reg[6] * kf6 + q_reg[7] * kf7;
#pragma unroll
                            for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off);
                            dot *= k_scales[si];

                            const float m_new = fmaxf(m_run, dot);
                            const float alpha = (l_run > 0.0f) ? __expf(m_run - m_new) : 0.0f;
                            const float p = __expf(dot - m_new);
                            l_run = l_run * alpha + p;
                            m_run = m_new;

                            const float pv = p * v_scales[si];
                            const uint2 vw = *reinterpret_cast<const uint2*>(v_pool + elem);
                            float vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7;
                            fn_unpack_fp8_4(vw.x, vf0, vf1, vf2, vf3);
                            fn_unpack_fp8_4(vw.y, vf4, vf5, vf6, vf7);
                            o_reg[0] = o_reg[0] * alpha + pv * vf0;
                            o_reg[1] = o_reg[1] * alpha + pv * vf1;
                            o_reg[2] = o_reg[2] * alpha + pv * vf2;
                            o_reg[3] = o_reg[3] * alpha + pv * vf3;
                            o_reg[4] = o_reg[4] * alpha + pv * vf4;
                            o_reg[5] = o_reg[5] * alpha + pv * vf5;
                            o_reg[6] = o_reg[6] * alpha + pv * vf6;
                            o_reg[7] = o_reg[7] * alpha + pv * vf7;
                        }
                    }
                }
            }

            float* dst = attn_partials +
                (static_cast<size_t>(partial_cta) * 6u + warp) * kRotG4PartialFloats;
            if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) dst[2u + lane * 8u + d] = o_reg[d];
        } else {
            float q_reg[8];
            if (slot < args.table.max_sequences) {
                const bf16_t* qp = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    q_reg[j] = bf16_ptr(qp + j) * rot::sign_of((lane + s.tile) * 8u + j, rot::kSaltKQ);
                rot::wht32_warp(q_reg, lane);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] *= attn_scale;
            }

            float o_acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (slot < args.table.max_sequences) {
                const uint32_t pt = args.rotg4_page_tokens;
                const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                const uint32_t pt_shift = pt_pow2 ? (__ffs(pt) - 1u) : 0u;
                const uint32_t pt_mask = pt - 1u;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                const uint32_t g = lane >> 2u;
                const float g4_lut = rot::kG4F32[lane & 15u];
                const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
                const bool has_sink_pools =
                    (args.rotg4_format.sink_tokens > 0u) &&
                    (args.rotg4_page_sink_ids != nullptr) && (args.rotg4_sink_slots > 0u) &&
                    (args.k_rotg4_sink_pool != nullptr) && (args.v_rotg4_sink_pool != nullptr);
                const bool has_far_lru =
                    (args.far_lru.num_sets != 0u) && (args.k_rotg4_host_pool != nullptr);
                const uint64_t lru_layer_base = has_far_lru
                    ? static_cast<uint64_t>(ld.state_index) * args.far_lru.slots_per_layer
                    : 0ull;
                const uint32_t lru_row_base = b * (kQwen4FlashNextIdxTopK + 1u);

                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = all_vis
                        ? ((sb < visible_blocks) ? sb : complete)
                        : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    if (tok0 >= visible_tok) continue;
                    const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                        ? (visible_tok - tok0) : args.qsa_compress_ratio;
                    const int32_t lru_slot = has_far_lru ? args.far_lru.slot_map[lru_row_base + sb] : -1;
                    const bool block_may_sink = has_sink_pools && (tok0 < args.rotg4_format.sink_tokens);
                    if (lru_slot >= 0 || (pt_pow2 && ((tok0 & pt_mask) + cells <= pt))) {
                        const uint8_t* k_base = nullptr;
                        const uint8_t* v_base = nullptr;
                        uint32_t tok_in_pg0 = 0u;
                        uint32_t page_sid = 0xFFFFFFFFu;
                        bool check_sink = false;
                        if (lru_slot >= 0) {
                            const uint64_t cslot = lru_layer_base + static_cast<uint32_t>(lru_slot);
                            k_base = args.far_lru.k_cache + cslot * args.far_lru.k_blk_bytes +
                                     static_cast<uint64_t>(kv_head) * k_slot_bytes;
                            v_base = args.far_lru.v_cache + cslot * args.far_lru.v_blk_bytes +
                                     static_cast<uint64_t>(kv_head) * 136u;
                        } else {
                            const uint32_t pg_idx = tok0 >> pt_shift;
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.rotg4_num_pages;
                            if (phys >= args.rotg4_num_pages) continue;
                            tok_in_pg0 = tok0 & pt_mask;
                            bool is_host = false;
                            const uint64_t gvec_base = rotg4_tiered_gvec(
                                args, ld.state_index, phys, pt, tok_in_pg0, kv_head, is_host);
                            page_sid = block_may_sink ? args.rotg4_page_sink_ids[phys] : 0xFFFFFFFFu;
                            check_sink = block_may_sink;
                            k_base = (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) +
                                     gvec_base * k_slot_bytes;
                            v_base = (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) +
                                     gvec_base * 136u;
                        }
                        const uint64_t k_step = static_cast<uint64_t>(args.rotg4_kv_heads) * k_slot_bytes;
                        const uint64_t v_step = static_cast<uint64_t>(args.rotg4_kv_heads) * 136u;
                        for (uint32_t c = 0u; c < cells; ++c) {
                            const uint32_t tok_in_pg = tok_in_pg0 + c;
                            const bool use_sink = check_sink &&
                                (tok0 + c < args.rotg4_format.sink_tokens) &&
                                (tok_in_pg < args.rotg4_sink_slot_tokens) &&
                                (page_sid < args.rotg4_sink_slots);
                            rotg4_attn_step(
                                args, ld.state_index, kv_head, lane, g, k_slot_bytes,
                                sink_elems_tok, sink_elems_slot, tok_in_pg, page_sid, use_sink,
                                k_base + static_cast<uint64_t>(c) * k_step,
                                v_base + static_cast<uint64_t>(c) * v_step,
                                g4_lut, q_reg, m_run, l_run, o_acc);
                        }
                    } else {
                        for (uint32_t c = 0u; c < cells; ++c) {
                            const uint32_t kpos = tok0 + c;
                            const uint32_t pg_idx = pt_pow2 ? (kpos >> pt_shift) : (kpos / pt);
                            const uint32_t tok_in_pg = pt_pow2 ? (kpos & pt_mask) : (kpos % pt);
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.rotg4_num_pages;
                            if (phys >= args.rotg4_num_pages) continue;
                            bool is_host = false;
                            const uint64_t gvec = rotg4_tiered_gvec(
                                args, ld.state_index, phys, pt, tok_in_pg, kv_head, is_host);
                            uint32_t sid = 0xFFFFFFFFu;
                            if (block_may_sink && kpos < args.rotg4_format.sink_tokens &&
                                tok_in_pg < args.rotg4_sink_slot_tokens) {
                                sid = args.rotg4_page_sink_ids[phys];
                            }
                            const bool use_sink = block_may_sink && (sid < args.rotg4_sink_slots);
                            const uint8_t* const ks =
                                (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) + gvec * k_slot_bytes;
                            const uint8_t* const vs =
                                (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) + gvec * 136u;
                            rotg4_attn_step(
                                args, ld.state_index, kv_head, lane, g, k_slot_bytes,
                                sink_elems_tok, sink_elems_slot, tok_in_pg, sid, use_sink,
                                ks, vs, g4_lut, q_reg, m_run, l_run, o_acc);
                        }
                    }
                }
            }

            float* dst = attn_partials +
                (static_cast<size_t>(partial_cta) * 6u + warp) * kRotG4PartialFloats;
            if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[2u + lane * 8u + j] = o_acc[j];
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    {
        constexpr uint32_t q_heads = kQwen4FlashNextQHeads / kTpSize;
        constexpr uint32_t q_chunks = q_heads * 2u;
        const auto& w_out = args.weights[ld.w_attn3];
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t grid_n = active_grid_size();
        for (uint32_t rt = cta; rt < batch_n * q_heads; rt += grid_n) {
            const uint32_t b = rt / q_heads;
            const uint32_t reduce_qh = rt - b * q_heads;
            const uint32_t qg = (q_groups_attn == 1u) ? 0u : (reduce_qh / 6u);
            const uint32_t warp_qh = reduce_qh - qg * 6u;
            const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
            const uint32_t first_cta = (b * q_groups_attn + qg) * splits;
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t part = first_cta; part < first_cta + splits; ++part) {
                const float* p = attn_partials +
                    (static_cast<size_t>(part) * 6u + warp_qh) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = __expf(gm - mn), as = __expf(ms - mn);
                    go = go * ao + os * as;
                    gl = gl * ao + ls * as;
                    gm = mn;
                }
            }
            float a_val = gl > 0.0f ? (go / gl) : 0.0f;
            if constexpr (kKvDType == KVCacheDType::ROTG4) {
                float val = a_val;
#pragma unroll
                for (uint32_t half = 1u; half < 32u; half <<= 1u) {
                    const float other = __shfl_xor(val, half, 32);
                    val = ((tid & half) != 0u) ? (other - val) : (val + other);
                }
                for (uint32_t half = 32u; half < 256u; half <<= 1u) {
                    s.red[tid] = val;
                    lds_barrier();
                    const float other = s.red[tid ^ half];
                    lds_barrier();
                    val = ((tid & half) != 0u) ? (other - val) : (val + other);
                }
                a_val = (val * rot::kInvSqrt256) * rot::sign_of(tid + s.tile, rot::kSaltVO);
            }
            uint8_t* const tok_u = qsa_u + m * kQwen4FlashNextVerifyQsaTokStride;
            const bf16_t* const qproj = reinterpret_cast<const bf16_t*>(tok_u + kQwen4FlashNextVerifyQsaTokOffQproj);
            bf16_t* const attn_gated = reinterpret_cast<bf16_t*>(tok_u + kQwen4FlashNextVerifyQsaTokOffAttnGated);
            const float gs = 1.0f / (1.0f + __expf(-bf16_ptr(qproj + reduce_qh * 512u + 256u + tid)));
            const bf16_t gb = to_bf16(a_val * gs);
            attn_gated[reduce_qh * 256u + tid] = gb;
            if (w_out.format != kEncBf16) {
                s.red[tid] = bf16_ptr(&gb);
                lds_barrier();
                if (warp < 2u) {
                    const uint32_t chunk = reduce_qh * 2u + warp;
                    const uint16_t* suh =
                        static_cast<const uint16_t*>(w_out.payload.exl3.suh) + chunk * 128u + lane * 4u;
                    const float* ga = s.red + warp * 128u + lane * 4u;
                    float qsc = 0.0f;
                    const uint32_t packed = quantize_128_chunk(
                        ga[0] * f16_bits_to_f32(suh[0]),
                        ga[1] * f16_bits_to_f32(suh[1]),
                        ga[2] * f16_bits_to_f32(suh[2]),
                        ga[3] * f16_bits_to_f32(suh[3]),
                        lane, qsc, true);
                    uint32_t* const q_codes_dst = qc_base + m * q_chunks * 32u;
                    float* const q_scales_dst = qs_base + m * q_chunks;
                    q_codes_dst[chunk * 32u + lane] = packed;
                    if (lane == 0u) q_scales_dst[chunk] = qsc;
                }
            }
            if (rt + grid_n < batch_n * q_heads) lds_barrier();
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

}
