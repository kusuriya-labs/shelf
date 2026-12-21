#pragma once

#include <cstdint>

namespace shelf::kernel {

template <bool kUseLdsCache, typename SharedT>
__device__ __forceinline__ void qsa_cta_local_topk_fast(
    const uint32_t* row_scores,
    uint32_t visible_blocks,
    uint32_t complete,
    uint32_t max_blocks,
    uint32_t top_k,
    uint32_t* dst_blocks,
    uint32_t* dst_cnt,
    SharedT& s,
    uint32_t tid) {
    const uint32_t eff_top_k = (top_k < kQwen4_35bIdxTopK) ? top_k : kQwen4_35bIdxTopK;
    if (eff_top_k == 0u) {
        if (tid == 0u) {
            uint32_t sel_cnt = 0u;
            if (complete < max_blocks && sel_cnt < kQwen4_35bIdxTopK + 1u) {
                dst_blocks[sel_cnt++] = complete;
            }
            *dst_cnt = sel_cnt;
        }
        return;
    }

    const bool use_cache = kUseLdsCache && (visible_blocks <= 2048u);
    if constexpr (kUseLdsCache) {
        if (use_cache) {
            for (uint32_t blk = tid; blk < visible_blocks; blk += kThreads) {
                s.u.sel_fast.scores[blk] = row_scores[blk];
            }
            lds_barrier();
        }
    }

    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t prefix = 0u;
    uint32_t rem = (eff_top_k < visible_blocks) ? eff_top_k : visible_blocks;

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - pass * 8u;
        const uint32_t mask = (pass == 0u) ? 0u : (0xFFFFFFFFu << (shift + 8u));
        s.u.sel_fast.hist[tid] = 0u;
        lds_barrier();
        for (uint32_t blk = tid; blk < visible_blocks; blk += kThreads) {
            const uint32_t bits = (kUseLdsCache && use_cache)
                ? s.u.sel_fast.scores[blk] : row_scores[blk];
            if ((bits & mask) == prefix) {
                atomicAdd(&s.u.sel_fast.hist[(bits >> shift) & 0xFFu], 1u);
            }
        }
        lds_barrier();
        uint32_t x = s.u.sel_fast.hist[tid];
#pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const uint32_t v = __shfl_down(x, off, 32);
            if (lane + off < 32u) x += v;
        }
        if (lane == 0u) s.u.sel_fast.wsum[warp] = x;
        lds_barrier();
        uint32_t above = 0u;
#pragma unroll
        for (uint32_t w = warp + 1u; w < 8u; ++w) above += s.u.sel_fast.wsum[w];
        const uint32_t suf_t = x + above;
        s.red[tid] = __uint_as_float(suf_t);
        if (tid == 0u) {
            s.u.sel_fast.pick_bin = 0u;
            s.u.sel_fast.pick_rem = rem;
        }
        lds_barrier();
        const uint32_t after = (tid + 1u < 256u) ? __float_as_uint(s.red[tid + 1u]) : 0u;
        if (suf_t >= rem && after < rem) {
            s.u.sel_fast.pick_bin = tid;
            s.u.sel_fast.pick_rem = rem - after;
        }
        lds_barrier();
        const uint32_t pbin = s.u.sel_fast.pick_bin;
        prefix |= (pbin << shift);
        rem = s.u.sel_fast.pick_rem;
        if (pass < 3u && prefix > 0u && s.u.sel_fast.hist[pbin] == rem) {
            prefix -= 1u;
            rem = 0u;
            break;
        }
    }

    const uint32_t thresh = prefix;
    const uint32_t lane_mask = (1u << lane) - 1u;
    uint32_t out_base = 0u;
    uint32_t eq_left = rem;
    for (uint32_t chunk = 0u; chunk < visible_blocks; chunk += kThreads) {
        const uint32_t blk = chunk + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (blk < visible_blocks) {
            const uint32_t bits = (kUseLdsCache && use_cache)
                ? s.u.sel_fast.scores[blk] : row_scores[blk];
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
            if (dst_idx < kQwen4_35bIdxTopK + 1u) {
                dst_blocks[dst_idx] = blk;
            }
        }
        out_base += chunk_gt + chunk_eq_taken;
        eq_left -= chunk_eq_taken;
        lds_barrier();
        if (out_base >= eff_top_k) break;
    }
    if (tid == 0u) {
        uint32_t sel_cnt = eff_top_k;
        if (sel_cnt > visible_blocks) sel_cnt = visible_blocks;
        if (complete < max_blocks && sel_cnt < kQwen4_35bIdxTopK + 1u) {
            dst_blocks[sel_cnt++] = complete;
        }
        *dst_cnt = sel_cnt;
    }
}

template <bool kTreeM13 = false>
__device__ __forceinline__ void qsa_score_runs_parallel(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* shared_idx_q,
    uint32_t* scores_base,
    uint32_t row_stride,
    const uint32_t* grp_pack,
    const uint32_t* grp_out_pack,
    const uint8_t* grp_cnt,
    uint32_t num_groups,
    uint32_t scta,
    uint32_t sgrid,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    if (scta >= sgrid || num_groups == 0u) return;
    const uint32_t gi = (scta * num_groups) / sgrid;
    const uint32_t cta_begin = (gi * sgrid + num_groups - 1u) / num_groups;
    const uint32_t cta_end = ((gi + 1u) * sgrid + num_groups - 1u) / num_groups;
    const uint32_t local_cta = scta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;

    const uint32_t pack_m = grp_pack[gi];
    const uint32_t pack_out = grp_out_pack[gi];
    const uint32_t nq = static_cast<uint32_t>(grp_cnt[gi]);
    const uint32_t m0 = pack_m & 0xFFu;
    const uint32_t slot = args.slots != nullptr ? args.slots[m0] : 0u;

    uint32_t max_vis = 0u;
#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        if (qi < nq) {
            const uint32_t mq = (pack_m >> (qi * 8u)) & 0xFFu;
            const uint32_t oq = (pack_out >> (qi * 8u)) & 0xFFu;
            const uint32_t pos = args.positions != nullptr ? args.positions[mq] : mq;
            const uint32_t comp = kTreeM13
                ? tree_m13_base_complete(args)
                : ((pos + 1u) / args.qsa_compress_ratio);
            const uint32_t vis = comp < args.qsa_max_blocks ? comp : args.qsa_max_blocks;
            if (vis > max_vis) max_vis = vis;
            if (tid == 0u) {
                s.red[qi] = __uint_as_float(vis);
                s.red[4u + qi] = __uint_as_float(oq);
            }
            const bf16_t* const idx_q = shared_idx_q + mq * 512u;
            __builtin_memcpy(s.u.idx_q_grp[qi] + tid * 2u, idx_q + tid * 2u, 2u * sizeof(bf16_t));
        }
    }
    lds_barrier();

    uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
    asm("" : "+v"(idx_dt));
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

    for (uint32_t blk = gw; blk < max_vis; blk += gstride) {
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
        for (uint32_t qi = 0u; qi < nq; ++qi) {
            const uint32_t qvis = __float_as_uint(s.red[qi]);
            if (blk >= qvis) continue;
            float total = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                short4_t qv;
                __builtin_memcpy(&qv, s.u.idx_q_grp[qi] + h * 128u + lane * 4u, sizeof(qv));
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
                const uint32_t qout = __float_as_uint(s.red[4u + qi]);
                float sc_val = total * args.qsa_scale;
                if (idx_dt == detail::qsa::kQsaIndexInt8Scaled) {
                    sc_val *= __half2float(__ushort_as_half(raw_scale));
                }
                scores_base[static_cast<size_t>(qout) * row_stride + blk] =
                    sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
            }
        }
    }
}

template <KVCacheDType kKvDType, uint32_t kTpSize = 1u, bool kTreeM13 = false>
__device__ __forceinline__ void qsa_batch_prepare_and_index(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    uint32_t m_p,
    Qwen4VerifySharedMem& s,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    if (tid == 0u) s.tile = 0u;
    lds_barrier();

    constexpr uint32_t q_heads = kQwen4_35bQHeads / kTpSize;
    constexpr uint32_t kv_heads = (kTpSize == 1u) ? 2u : 1u;
    constexpr bool kSingleKv = (kv_heads == 1u);
    constexpr uint32_t qk_subs = q_heads + kv_heads;
    constexpr uint32_t p1_subs = qk_subs + 4u + (kKvDType == KVCacheDType::BF16 ? 1u : 0u);
    const uint32_t run_count = args.verify_ctrl->run_count;
    {
        uint8_t* const qsa_u = args.scratch + kQwen4_35bVerifyOffUnion;
        bf16_t* const shared_idx_q = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffIdxQ);
        bf16_t* const shared_q_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffQRot);
        bf16_t* const shared_k_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffKRot);
        const uint32_t tok_tasks = m_p * p1_subs;
        const uint32_t p1_tasks = tok_tasks + run_count;

    for (uint32_t t = cta; t < p1_tasks; t += active_grid()) {
        if (t < tok_tasks) {
            const uint32_t m = t / p1_subs;
            const uint32_t sub = t - m * p1_subs;
            const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
            const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
            uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
            bf16_t* const qproj = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffQproj);
            bf16_t* const k_raw = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffKRaw);
            bf16_t* const v_raw = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffVRaw);
            bf16_t* const idx_qk = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffIdxQk);
            bf16_t* const idx_q = shared_idx_q + m * 512u;
            bf16_t* const q_rot = shared_q_rot + m * 4096u;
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
                const uint32_t complete_m = kTreeM13
                    ? tree_m13_base_complete(args)
                    : ((pos + 1u) / args.qsa_compress_ratio);
                const uint32_t vis_m = complete_m < args.qsa_max_blocks ? complete_m : args.qsa_max_blocks;
                if (vis_m > args.qsa_top_k) {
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
                            const uint32_t idx_pos = kTreeM13
                                ? (args.rope_positions != nullptr
                                       ? args.rope_positions[m]
                                       : ((args.positions != nullptr ? args.positions[0] : 0u) +
                                          kQwen4_35bTreeM13Depth[m]))
                                : pos;
                            const float angle = static_cast<float>(idx_pos) * frequency;
                            const float c = cosf(angle);
                            const float fsn = sinf(angle);
                            y = tid < 32u ? (normed * c - s.red[tid + 32u] * fsn)
                                          : (normed * c + s.red[tid - 32u] * fsn);
                        }
                        idx_q[ih * 128u + tid] = to_bf16(y);
                    }
                }
            } else if constexpr (kKvDType == KVCacheDType::BF16) {
                if (sub == qk_subs + 4u && slot < args.table.max_sequences) {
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
            const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
            const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
            const uint32_t run_slot = args.slots != nullptr ? args.slots[m_beg] : 0u;
            if constexpr (kTreeM13) {
                if (args.qsa_partial_history != nullptr && tid < 128u) {
                    for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                        const uint32_t m = m_beg + k_i;
                        if (m < args.qsa_history_rows) {
                            uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
                            const bf16_t* const k_in =
                                reinterpret_cast<const bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffIdxQk) + 512u;
                            bf16_t* hp = args.qsa_partial_history +
                                static_cast<uint64_t>(ld.state_index) * args.qsa_history_partial_state_stride +
                                static_cast<uint64_t>(m) * args.qsa_compress_ratio * 128u;
                            hp[tid] = k_in[tid];
                        }
                    }
                }
            } else if (run_slot < args.qsa_state.max_sequences) {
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
                for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                    const uint32_t m = m_beg + k_i;
                    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                    uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
                    const bf16_t* const idx_qk =
                        reinterpret_cast<const bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffIdxQk);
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
                            sq, kQwen4_35bIdxHeadDim, kQsaKeyCacheEps);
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
                    }
                    if (k_i + 1u < m_len) lds_barrier();
                }
                if (tid == 0u) {
                    *part_cnt_p = part_cnt;
                    *pool_cnt_p = pool_cnt;
                }
            }
        }
        if (t + active_grid() < p1_tasks) lds_barrier();
    }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    {
    uint8_t* const qsa_u = args.scratch + kQwen4_35bVerifyOffUnion;
    bf16_t* const shared_k_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffKRot);
    const uint32_t kv_ctas = m_p * kv_heads;
    for (uint32_t kt = cta; kt < kv_ctas; kt += active_grid()) {
        const uint32_t m = kSingleKv ? kt : (kt >> 1u);
        const uint32_t kv_head = kSingleKv ? 0u : (kt & 1u);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        if (slot < args.table.max_sequences) {
            uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
            const bf16_t* const v_raw = reinterpret_cast<const bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffVRaw);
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
                            ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
                        detail::rotg4_far_lru_invalidate_host_blk<GlobalPtr<uint64_t>>(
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
    }
    }
    if (cta == active_grid() - 1u && tid == 0u) {
        uint8_t* const meta_bytes =
            args.scratch + kQsaMetaOffset;
        uint8_t* const os_rows = meta_bytes;
        uint8_t* const ts_rows = meta_bytes + 64u;
        uint8_t* const grp_cnt_lds = meta_bytes + 128u;
        uint32_t* const grp_pack_lds = reinterpret_cast<uint32_t*>(meta_bytes + 192u);
        uint32_t* const grp_out_lds = reinterpret_cast<uint32_t*>(meta_bytes + 448u);
        uint32_t* const meta_u32 = reinterpret_cast<uint32_t*>(meta_bytes + 704u);
        uint32_t os_cnt = 0u, os_max_vis = 0u;
        uint32_t ts_cnt = 0u, ts_max_coarse = 0u;
        uint32_t num_groups = 0u;
        for (uint32_t r_idx = 0u; r_idx < run_count; ++r_idx) {
            const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
            const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
            uint32_t cur_pack = 0u, cur_out = 0u, cur_n = 0u;
            for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                const uint32_t m = m_beg + k_i;
                const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
                const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                const uint32_t complete = kTreeM13
                    ? tree_m13_base_complete(args)
                    : ((pos + 1u) / args.qsa_compress_ratio);
                const uint32_t vis = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                if (vis > args.qsa_top_k && slot < args.qsa_state.max_sequences) {
                    const uint32_t num_coarse = vis >> 4u;
                    const bool use_ts =
                        (args.qsa_two_stage != 0u) &&
                        (args.qsa_state.coarse_base != nullptr) &&
                        (vis >= args.qsa_two_stage_min_blocks) &&
                        (num_coarse > args.qsa_coarse_top_m) &&
                        (num_coarse <= args.qsa_state.max_coarse_blocks);
                    if (use_ts) {
                        ts_rows[ts_cnt++] = static_cast<uint8_t>(m);
                        if (num_coarse > ts_max_coarse) ts_max_coarse = num_coarse;
                    } else {
                        const uint32_t oi = os_cnt++;
                        os_rows[oi] = static_cast<uint8_t>(m);
                        if (vis > os_max_vis) os_max_vis = vis;
                        cur_pack |= (m & 0xFFu) << (cur_n * 8u);
                        cur_out |= (oi & 0xFFu) << (cur_n * 8u);
                        ++cur_n;
                        if (cur_n == 4u) {
                            grp_pack_lds[num_groups] = cur_pack;
                            grp_out_lds[num_groups] = cur_out;
                            grp_cnt_lds[num_groups] = 4u;
                            ++num_groups;
                            cur_pack = 0u;
                            cur_out = 0u;
                            cur_n = 0u;
                        }
                    }
                }
            }
            if (cur_n > 0u) {
                grp_pack_lds[num_groups] = cur_pack;
                grp_out_lds[num_groups] = cur_out;
                grp_cnt_lds[num_groups] = static_cast<uint8_t>(cur_n);
                ++num_groups;
            }
        }
        meta_u32[0] = os_cnt;
        meta_u32[1] = os_max_vis;
        meta_u32[2] = ts_cnt;
        meta_u32[3] = ts_max_coarse;
        meta_u32[4] = num_groups;
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    const uint8_t* const meta_bytes =
        args.scratch + kQsaMetaOffset;
    const uint32_t* const meta_u32 = reinterpret_cast<const uint32_t*>(meta_bytes + 704u);
    const uint32_t os_cnt = meta_u32[0];
    constexpr size_t kYprimeFloats = static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u;

    static_assert(16u * (((kQwen4_35bIdxTopK + 1u) * 16u + 31u) & ~31u) <= kYprimeFloats);
    static_assert(kQwen4_35bVerifyOffYprime + kYprimeFloats * sizeof(float) <=
                  kQwen4_35bVerifyOffQCodes);
    if (os_cnt > 0u) {
        bf16_t* const shared_idx_q = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffIdxQ);
        uint32_t* const yprime_u32 = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffYprime);
        uint32_t* const topk_ws = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffAttnPartials);
        const uint32_t os_max_vis = meta_u32[1];
        const uint32_t num_groups = meta_u32[4];
        const uint8_t* const os_rows = meta_bytes;
        const uint32_t os_row_stride = (os_max_vis + 31u) & ~31u;
        const uint32_t os_wave_cap = (os_row_stride > 0u && os_row_stride <= kYprimeFloats)
            ? static_cast<uint32_t>(kYprimeFloats / os_row_stride) : 0u;
        if (os_wave_cap >= os_cnt) {
            qsa_score_runs_parallel<kTreeM13>(
                args, ld, shared_idx_q, yprime_u32, os_row_stride,
                reinterpret_cast<const uint32_t*>(meta_bytes + 192u),
                reinterpret_cast<const uint32_t*>(meta_bytes + 448u),
                meta_bytes + 128u, num_groups,
                cta, active_grid(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            if (os_max_vis <= 2048u) {
                if (cta < os_cnt) {
                    const uint32_t m = static_cast<uint32_t>(os_rows[cta]);
                    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                    const uint32_t complete = kTreeM13
                        ? tree_m13_base_complete(args)
                        : ((pos + 1u) / args.qsa_compress_ratio);
                    const uint32_t vis = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                    const uint32_t* const row_scores =
                        yprime_u32 + static_cast<size_t>(cta) * os_row_stride;
                    qsa_cta_local_topk_fast<true>(
                        row_scores, vis, complete, args.qsa_max_blocks, args.qsa_top_k,
                        args.verify_ctrl->qsa_batch_sel_blocks[m],
                        &args.verify_ctrl->qsa_batch_sel_cnt[m], s, tid);
                    if constexpr (kTreeM13) {
                        if (tid == 0u) {
                            const uint32_t root_pos = args.positions != nullptr ? args.positions[0] : 0u;
                            tree_m13_append_tail_blocks(
                                root_pos, m, args.qsa_compress_ratio, args.qsa_max_blocks,
                                args.verify_ctrl->qsa_batch_sel_blocks[m],
                                &args.verify_ctrl->qsa_batch_sel_cnt[m]);
                        }
                    }
                }
                grid_barrier(args.ctrl, next_epoch, tid);
            } else if (os_cnt > 16u || (os_max_vis <= 4096u && os_cnt >= 2u)) {
                if (cta < os_cnt) {
                    const uint32_t m = static_cast<uint32_t>(os_rows[cta]);
                    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                    const uint32_t complete = kTreeM13
                        ? tree_m13_base_complete(args)
                        : ((pos + 1u) / args.qsa_compress_ratio);
                    const uint32_t vis = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                    const uint32_t* const row_scores =
                        yprime_u32 + static_cast<size_t>(cta) * os_row_stride;
                    qsa_cta_local_topk_fast<false>(
                        row_scores, vis, complete, args.qsa_max_blocks, args.qsa_top_k,
                        args.verify_ctrl->qsa_batch_sel_blocks[m],
                        &args.verify_ctrl->qsa_batch_sel_cnt[m], s, tid);
                    if constexpr (kTreeM13) {
                        if (tid == 0u) {
                            const uint32_t root_pos = args.positions != nullptr ? args.positions[0] : 0u;
                            tree_m13_append_tail_blocks(
                                root_pos, m, args.qsa_compress_ratio, args.qsa_max_blocks,
                                args.verify_ctrl->qsa_batch_sel_blocks[m],
                                &args.verify_ctrl->qsa_batch_sel_cnt[m]);
                        }
                    }
                }
                grid_barrier(args.ctrl, next_epoch, tid);
            } else {
                uint64_t lo = 0ull, hi = 0ull;
                for (uint32_t i = 0u; i < os_cnt; ++i) {
                    const uint64_t mv = static_cast<uint64_t>(os_rows[i]);
                    if (i < 8u) lo |= mv << (i * 8u);
                    else hi |= mv << ((i - 8u) * 8u);
                }
                qsa_multi_cta_topk_wave<0u, kTreeM13>(
                    args, yprime_u32, os_row_stride, topk_ws,
                    lo, hi, 0u, os_cnt, args.qsa_top_k, next_epoch, s, cta, tid);
            }
        } else {
            const uint32_t step = (os_wave_cap > 0u) ? (os_wave_cap < 16u ? os_wave_cap : 16u) : 1u;
            uint32_t* const scores_buf = (os_wave_cap > 0u)
                ? yprime_u32 : reinterpret_cast<uint32_t*>(args.qsa_scores);
            for (uint32_t w0 = 0u; w0 < os_cnt; w0 += step) {
                const uint32_t wn = (os_cnt - w0) < step ? (os_cnt - w0) : step;
                uint64_t lo = 0ull, hi = 0ull;
                for (uint32_t i = 0u; i < wn; ++i) {
                    const uint64_t mv = static_cast<uint64_t>(os_rows[w0 + i]);
                    if (i < 8u) lo |= mv << (i * 8u);
                    else hi |= mv << ((i - 8u) * 8u);
                }
                qsa_score_rows_parallel<kTreeM13>(
                    args, ld, shared_idx_q, scores_buf, os_row_stride,
                    lo, hi, 0u, wn, cta, active_grid(), s, tid);
                grid_barrier(args.ctrl, next_epoch, tid);
                qsa_multi_cta_topk_wave<0u, kTreeM13>(
                    args, scores_buf, os_row_stride, topk_ws,
                    lo, hi, 0u, wn, args.qsa_top_k, next_epoch, s, cta, tid);
            }
        }
    }

    const uint32_t ts_cnt = meta_u32[2];
    if (ts_cnt > 0u) {
        bf16_t* const shared_idx_q = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffIdxQ);
        uint32_t* const yprime_u32 = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffYprime);
        uint32_t* const topk_ws = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffAttnPartials);
        const uint32_t ts_max_coarse = meta_u32[3];
        const uint8_t* const ts_rows = meta_bytes + 64u;
        const uint32_t top_m = args.qsa_coarse_top_m < kQwen4_35bIdxTopK
            ? args.qsa_coarse_top_m : kQwen4_35bIdxTopK;
        const uint32_t ts_row_stride = (ts_max_coarse + 31u) & ~31u;
        const uint32_t ts_wave_cap = (ts_row_stride > 0u && ts_row_stride <= kYprimeFloats)
            ? static_cast<uint32_t>(kYprimeFloats / ts_row_stride) : 0u;
        const uint32_t step = (ts_wave_cap > 0u) ? (ts_wave_cap < 16u ? ts_wave_cap : 16u) : 1u;
        uint32_t* const ts_scores_buf = (ts_wave_cap > 0u)
            ? yprime_u32 : reinterpret_cast<uint32_t*>(args.qsa_scores);
        const uint32_t fine_row_stride = (((top_m + 1u) * 16u) + 31u) & ~31u;
        for (uint32_t w0 = 0u; w0 < ts_cnt; w0 += step) {
            const uint32_t wn = (ts_cnt - w0) < step ? (ts_cnt - w0) : step;
            uint64_t lo = 0ull, hi = 0ull;
            for (uint32_t i = 0u; i < wn; ++i) {
                const uint64_t mv = static_cast<uint64_t>(ts_rows[w0 + i]);
                if (i < 8u) lo |= mv << (i * 8u);
                else hi |= mv << ((i - 8u) * 8u);
            }
            qsa_coarse_score_rows_parallel<kTreeM13>(
                args, ld, shared_idx_q, ts_scores_buf, ts_row_stride,
                lo, hi, 0u, wn, cta, active_grid(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            qsa_multi_cta_topk_wave<1u, kTreeM13>(
                args, ts_scores_buf, ts_row_stride, topk_ws,
                lo, hi, 0u, wn, top_m, next_epoch, s, cta, tid);
            qsa_fine_score_rows_parallel<kTreeM13>(
                args, ld, shared_idx_q, yprime_u32, fine_row_stride,
                lo, hi, 0u, wn, cta, active_grid(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            qsa_multi_cta_topk_wave<2u, kTreeM13>(
                args, yprime_u32, fine_row_stride, topk_ws,
                lo, hi, 0u, wn, args.qsa_top_k, next_epoch, s, cta, tid);
        }
    }
}

}
