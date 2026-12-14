#pragma once

#if defined(SHELF_GPU_MCU_HSACO)

namespace shelf::kernel {

struct McuQsaSplit {
    uint32_t group;
    uint32_t begin;
    uint32_t end;
    uint32_t warp_base;
    uint32_t warps;
};

__host__ __device__ constexpr McuQsaSplit mcu_qsa_split(uint32_t batch_n, uint32_t cta, uint32_t grid = kGrid) {
    const uint32_t groups = batch_n * 2u;
    const uint32_t splits = grid / groups;
    const uint32_t primary = groups * splits;
    const bool helper = cta >= primary;
    const uint32_t group = helper ? cta - primary : cta / splits;
    const uint32_t split = helper ? splits - 1u : cta - group * splits;
    const bool shared = group < grid - primary && split + 1u == splits;
    return {group, split * kQwen4_35bAttnSplits / splits,
            (split + 1u) * kQwen4_35bAttnSplits / splits, helper ? 4u : 0u, shared ? 4u : 8u};
}

__host__ __device__ constexpr uint32_t mcu_qsa_cells(uint32_t visible, uint32_t start, uint32_t ratio) {
    if (start >= visible) return 0u;
    return visible - start < ratio ? visible - start : ratio;
}

__device__ __forceinline__ uint8_t mcu_qsa_cvt_fp8_e4m3(float v) {
    const float clamped = fminf(fmaxf(v, -448.0f), 448.0f);
    return static_cast<uint8_t>(__hip_cvt_float_to_fp8(clamped, __HIP_SATFINITE, __HIP_E4M3));
}

__device__ __forceinline__ void mcu_qsa_unpack_fp8_4(uint32_t w, float& f0, float& f1, float& f2, float& f3) {
#if defined(__gfx1201__)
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

template <KVCacheDType kKvDType>
__device__ __forceinline__ void mcu_run_qsa_core_batch_impl(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    Qwen4VerifySharedMem& s,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid,
    uint32_t batch_n,
    uint64_t active_lo,
    bool same_slot_serial_partial) {
    if (tid == 0u) s.tile = 0u;
    lds_barrier();

    uint8_t* const qsa_u = args.scratch + kQwen4_35bVerifyOffUnion;
    bf16_t* const shared_idx_q = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffIdxQ);
    bf16_t* const shared_q_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffQRot);
    bf16_t* const shared_k_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffKRot);
    float* const attn_partials = reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffAttnPartials);
    uint32_t* const qc_base = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffQCodes);
    float* const qs_base = reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffQScales);

    {
        constexpr uint32_t q_heads = 16u;
        constexpr uint32_t kv_heads = 2u;
        constexpr uint32_t qk_subs = q_heads + kv_heads;
        constexpr uint32_t p1_subs = qk_subs + 6u;
        const uint32_t p1_tasks = batch_n * p1_subs;
        for (uint32_t t = cta; t < p1_tasks; t += kGrid) {
            const uint32_t b = t / 24u;
            const uint32_t sub = t - b * p1_subs;
            const uint32_t m = unpack_qsa_active_m(active_lo, 0ull, b);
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
                const uint32_t complete_m = (pos + 1u) / args.qsa_compress_ratio;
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
                            const float angle = static_cast<float>(pos) * frequency;
                            const float c = cosf(angle);
                            const float fsn = sinf(angle);
                            y = tid < 32u ? (normed * c - s.red[tid + 32u] * fsn)
                                          : (normed * c + s.red[tid - 32u] * fsn);
                        }
                        idx_q[ih * 128u + tid] = to_bf16(y);
                    }
                }
            } else if (sub == qk_subs + 4u && slot < args.qsa_state.max_sequences &&
                       (!same_slot_serial_partial || b == 0u)) {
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
                const uint32_t step_count = same_slot_serial_partial ? batch_n : 1u;
                for (uint32_t bi = 0u; bi < step_count; ++bi) {
                    const uint32_t ms = same_slot_serial_partial ? unpack_qsa_active_m(active_lo, 0ull, bi) : m;
                    const uint32_t ps = args.positions != nullptr ? args.positions[ms] : ms;
                    if (args.qsa_partial_history != nullptr || args.qsa_count_history != nullptr) {
                        if (ms < args.qsa_history_rows && args.qsa_partial_history != nullptr) {
                            bf16_t* hp = args.qsa_partial_history +
                                static_cast<uint64_t>(ld.state_index) * args.qsa_history_partial_state_stride +
                                static_cast<uint64_t>(ms) * args.qsa_compress_ratio * 128u;
                            if (tid < 128u) {
                                for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i) {
                                    hp[static_cast<uint64_t>(i) * 128u + tid] =
                                        partial[static_cast<uint64_t>(i) * 128u + tid];
                                }
                            }
                        }
                        if (ms < args.qsa_history_rows && tid == 0u && args.qsa_count_history != nullptr) {
                            uint32_t* hcp = args.qsa_count_history +
                                static_cast<uint64_t>(ld.state_index) * args.qsa_history_count_state_stride +
                                static_cast<uint64_t>(ms) * 2u;
                            hcp[0] = pool_cnt;
                            hcp[1] = part_cnt;
                        }
                    }
                    const bf16_t* k_in =
                        reinterpret_cast<const bf16_t*>(qsa_u + ms * kQwen4_35bVerifyQsaTokStride +
                                                        kQwen4_35bVerifyQsaTokOffIdxQk) + 512u;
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
                                    const uint32_t start = ps >= args.qsa_compress_ratio - 1u
                                        ? ps - (args.qsa_compress_ratio - 1u) : 0u;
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
                    __syncthreads();
                }
                if (tid == 0u) {
                    *part_cnt_p = part_cnt;
                    *pool_cnt_p = pool_cnt;
                }
            } else if constexpr (kKvDType == KVCacheDType::BF16) {
                if (sub == qk_subs + 5u && slot < args.table.max_sequences) {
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
            if (t + kGrid < p1_tasks) lds_barrier();
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    uint64_t ts_lo = 0ull, os_lo = 0ull;
    uint32_t ts_cnt = 0u, ts_max_coarse = 0u;
    uint32_t os_cnt = 0u, os_max_vis = 0u;
    for (uint32_t b = 0u; b < batch_n; ++b) {
        const uint32_t m = unpack_qsa_active_m(active_lo, 0ull, b);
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
                ts_lo |= mv << (ts_cnt * 8u);
                ++ts_cnt;
                if (num_coarse > ts_max_coarse) ts_max_coarse = num_coarse;
            } else {
                os_lo |= mv << (os_cnt * 8u);
                ++os_cnt;
                if (visible_blocks > os_max_vis) os_max_vis = visible_blocks;
            }
        }
    }
    constexpr size_t kYprimeFloats = static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u;
    uint32_t* const yprime_u32 = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffYprime);
    uint32_t* const topk_ws = reinterpret_cast<uint32_t*>(attn_partials);
    const uint32_t ts_row_stride = (ts_max_coarse + 31u) & ~31u;
    const uint32_t ts_wave_cap = (ts_cnt > 0u && ts_row_stride > 0u && ts_row_stride <= kYprimeFloats)
        ? static_cast<uint32_t>(kYprimeFloats / ts_row_stride) : 0u;
    const uint32_t ts_wave0_n = (ts_wave_cap > 0u)
        ? (ts_cnt < ts_wave_cap ? ts_cnt : ts_wave_cap)
        : (ts_cnt > 0u && args.qsa_scores != nullptr ? 1u : 0u);
    uint32_t* const ts_scores_buf = (ts_wave_cap > 0u)
        ? yprime_u32 : reinterpret_cast<uint32_t*>(args.qsa_scores);

    const uint32_t os_row_stride = (os_max_vis + 31u) & ~31u;
    const uint32_t os_wave_cap = (os_cnt > 0u && os_row_stride > 0u && os_row_stride <= kYprimeFloats)
        ? static_cast<uint32_t>(kYprimeFloats / os_row_stride) : 0u;
    const uint32_t os_wave0_n = (os_wave_cap > 0u)
        ? (os_cnt < os_wave_cap ? os_cnt : os_wave_cap)
        : (os_cnt > 0u && args.qsa_scores != nullptr ? 1u : 0u);
    uint32_t* const os_scores_buf = (os_wave_cap > 0u)
        ? yprime_u32 : reinterpret_cast<uint32_t*>(args.qsa_scores);
    const bool overlap_ts = (ts_wave0_n > 0u);
    const bool overlap_os = (!overlap_ts && os_wave0_n > 0u);
    const uint32_t kv_ctas = batch_n * 2u;

    if (cta < kv_ctas) {
        const uint32_t b = cta >> 1u;
        const uint32_t kv_head = cta & 1u;
        const uint32_t m = unpack_qsa_active_m(active_lo, 0ull, b);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        if (slot < args.table.max_sequences) {
            uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
            const bf16_t* const v_raw = reinterpret_cast<const bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffVRaw);
            const bf16_t* const k_rot = shared_k_rot + m * 512u;
            if constexpr (kKvDType == KVCacheDType::BF16) {
                const uint32_t page_tokens = uniform_u32(args.kv_bf16.page_tokens);
                const uint32_t pos_u = uniform_u32(pos);
                const uint32_t slot_u = uniform_u32(slot);
                const uint32_t pg_idx = pos_u / page_tokens;
                const uint32_t phys = pg_idx < args.table.block_table_stride
                    ? uniform_u32(args.table.block_tables[static_cast<size_t>(slot_u) * args.table.block_table_stride + pg_idx])
                    : args.kv_bf16.num_pages;
                if (uniform_bool(phys < args.kv_bf16.num_pages)) {
                    const size_t tok_off =
                        static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                        static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                        static_cast<size_t>(pos_u % page_tokens) * args.kv_bf16.elems_per_token +
                        kv_head * 256u;
                    args.kv_bf16.k_pool[tok_off + tid] = k_rot[kv_head * 256u + tid];
                }
            } else if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
                const uint32_t page_tokens = uniform_u32(args.rotg4_page_tokens);
                const uint32_t pos_u = uniform_u32(pos);
                const uint32_t slot_u = uniform_u32(slot);
                const uint32_t pg_idx = pos_u / page_tokens;
                const uint32_t tok_in_pg = pos_u % page_tokens;
                const uint32_t phys = pg_idx < args.table.block_table_stride
                    ? uniform_u32(args.table.block_tables[static_cast<size_t>(slot_u) * args.table.block_table_stride + pg_idx])
                    : args.rotg4_num_pages;
                if (uniform_bool(phys < args.rotg4_num_pages)) {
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
                        ((static_cast<size_t>(ld.state_index) * args.rotg4_num_pages + phys) *
                             page_tokens + tok_in_pg) * args.rotg4_kv_heads + kv_head;
                    const size_t elem = si * 256u + tid;
                    args.k_rotg4_pool_mut[elem] = mcu_qsa_cvt_fp8_e4m3(kf / k_sc);
                    args.v_rotg4_pool_mut[elem] = mcu_qsa_cvt_fp8_e4m3(vf / v_sc);
                    if (tid == 0u) {
                        reinterpret_cast<float*>(args.k_rotg4_host_pool_mut)[si] = k_sc;
                        reinterpret_cast<float*>(args.v_rotg4_host_pool_mut)[si] = v_sc;
                    }
                }
            } else {
                const uint32_t page_tokens = uniform_u32(args.rotg4_page_tokens);
                const uint32_t pos_u = uniform_u32(pos);
                const uint32_t slot_u = uniform_u32(slot);
                const uint32_t logical = pos_u / page_tokens;
                const uint32_t tok_in_pg = pos_u % page_tokens;
                const uint32_t phys = (logical < args.table.block_table_stride)
                    ? uniform_u32(args.table.block_tables[static_cast<size_t>(slot_u) * args.table.block_table_stride + logical])
                    : args.rotg4_num_pages;
                if (uniform_bool(phys < args.rotg4_num_pages)) {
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
            ts_lo, 0ull, 0u, ts_wave0_n, cta - kv_ctas, kGrid - kv_ctas, s, tid);
    } else if (overlap_os) {
        qsa_score_rows_parallel(
            args, ld, shared_idx_q, os_scores_buf, os_row_stride,
            os_lo, 0ull, 0u, os_wave0_n, cta - kv_ctas, kGrid - kv_ctas, s, tid);
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    if (ts_wave0_n > 0u) {
        const uint32_t top_m = args.qsa_coarse_top_m < kQwen4_35bIdxTopK
            ? args.qsa_coarse_top_m : kQwen4_35bIdxTopK;
        qsa_multi_cta_topk_wave<1u>(
            args, ts_scores_buf, ts_row_stride, topk_ws,
            ts_lo, 0ull, 0u, ts_wave0_n, top_m, next_epoch, s, cta, tid);
        const uint32_t ts_step = ts_wave_cap > 0u ? ts_wave_cap : 1u;
        for (uint32_t w0 = ts_wave0_n; w0 < ts_cnt; w0 += ts_step) {
            const uint32_t wn = (ts_cnt - w0) < ts_step ? (ts_cnt - w0) : ts_step;
            qsa_coarse_score_rows_parallel(
                args, ld, shared_idx_q, ts_scores_buf, ts_row_stride,
                ts_lo, 0ull, w0, wn, cta, kGrid, s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            qsa_multi_cta_topk_wave<1u>(
                args, ts_scores_buf, ts_row_stride, topk_ws,
                ts_lo, 0ull, w0, wn, top_m, next_epoch, s, cta, tid);
        }
        const uint32_t fine_row_stride = (((top_m + 1u) * 16u) + 31u) & ~31u;
        qsa_fine_score_rows_parallel(
            args, ld, shared_idx_q, yprime_u32, fine_row_stride,
            ts_lo, 0ull, 0u, ts_cnt, cta, kGrid, s, tid);
        grid_barrier(args.ctrl, next_epoch, tid);
        qsa_multi_cta_topk_wave<2u>(
            args, yprime_u32, fine_row_stride, topk_ws,
            ts_lo, 0ull, 0u, ts_cnt, args.qsa_top_k, next_epoch, s, cta, tid);
    }

    if (os_wave0_n > 0u) {
        if (!overlap_os) {
            qsa_score_rows_parallel(
                args, ld, shared_idx_q, os_scores_buf, os_row_stride,
                os_lo, 0ull, 0u, os_wave0_n, cta, kGrid, s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
        }
        if (os_max_vis > 2048u) {
            qsa_multi_cta_topk_wave<0u>(
                args, os_scores_buf, os_row_stride, topk_ws,
                os_lo, 0ull, 0u, os_wave0_n, args.qsa_top_k, next_epoch, s, cta, tid);
        } else {
            if (cta < os_wave0_n) {
                const uint32_t m = unpack_qsa_active_m(os_lo, 0ull, cta);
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
                os_lo, 0ull, w0, wn, cta, kGrid, s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            if (os_max_vis > 2048u) {
                qsa_multi_cta_topk_wave<0u>(
                    args, os_scores_buf, os_row_stride, topk_ws,
                    os_lo, 0ull, w0, wn, args.qsa_top_k, next_epoch, s, cta, tid);
            } else {
                if (cta < wn) {
                    const uint32_t m = unpack_qsa_active_m(os_lo, 0ull, w0 + cta);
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
        }
    }

    if constexpr (kKvDType == KVCacheDType::ROTG4) {
        if (args.far_lru.num_sets != 0u && args.k_rotg4_host_pool != nullptr) {
            rotg4_far_lru_run_batch(
                args, ld.state_index, batch_n, active_lo, 0ull, next_epoch, s, cta, tid);
        }
    }

    constexpr uint32_t kFixedSplits = kQwen4_35bAttnSplits;
    static_assert(kQwen4_35bVerifyQsaTileM * 2u * kFixedSplits <= kQwen4_35bVerifyAttnPartialSlots);
    const auto range = mcu_qsa_split(uniform_u32(batch_n), uniform_u32(cta));
    const uint32_t q_sp = uniform_u32(range.group);
    const uint32_t vs_begin = uniform_u32(range.begin);
    const uint32_t vs_end = uniform_u32(range.end);
    const float attn_scale = 1.0f / sqrtf(256.0f);
    if ((tid >> 5u) < uniform_u32(range.warps)) {
        const uint32_t b = uniform_u32(q_sp >> 1u);
        const uint32_t kv_head = uniform_u32(q_sp & 1u);
        const uint32_t m = uniform_u32(unpack_qsa_active_m(active_lo, 0ull, b));
        const uint32_t slot = uniform_u32(args.slots != nullptr ? args.slots[m] : 0u);
        const uint32_t pos = uniform_u32(args.positions != nullptr ? args.positions[m] : m);
        const bf16_t* const q_rot = shared_q_rot + m * 4096u;
        const uint32_t complete = uniform_u32((pos + 1u) / args.qsa_compress_ratio);
        const uint32_t visible_blocks = uniform_u32(complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks);
        const bool all_vis = uniform_bool(visible_blocks <= args.qsa_top_k);
        uint32_t sel_cnt = 0u;
        if (all_vis) {
            sel_cnt = visible_blocks + ((complete < args.qsa_max_blocks) ? 1u : 0u);
        } else if (slot < args.qsa_state.max_sequences) {
            sel_cnt = args.verify_ctrl->qsa_batch_sel_cnt[m];
        }
        if (sel_cnt > kQwen4_35bIdxTopK + 1u) sel_cnt = kQwen4_35bIdxTopK + 1u;
        sel_cnt = uniform_u32(sel_cnt);
        const uint32_t visible_tok = uniform_u32(pos + 1u);
        const bool slot_valid = uniform_bool(slot < args.table.max_sequences);
        const uint32_t warp = (tid >> 5u) + uniform_u32(range.warp_base);
        const uint32_t lane = tid & 31u;
        const uint32_t qh = kv_head * 8u + warp;

        if constexpr (kKvDType == KVCacheDType::BF16) {
#pragma clang loop unroll(disable)
            for (uint32_t vs = vs_begin; vs < vs_end; ++vs) {
                const uint32_t sb_begin = (vs * sel_cnt) / kFixedSplits;
                const uint32_t sb_end = ((vs + 1u) * sel_cnt) / kFixedSplits;
                if (!slot_valid || sb_begin >= sb_end) {
                    if (lane == 0u) {
                        float* dst = attn_partials +
                            (static_cast<size_t>(q_sp * kFixedSplits + vs) * 8u + warp) * kRotG4PartialFloats;
                        dst[0] = -1e30f; dst[1] = 0.0f;
                    }
                    continue;
                }
                float q_reg[8];
                const bf16_t* q_ptr = q_rot + qh * 256u + lane * 8u;
#pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) q_reg[d] = bf16_ptr(q_ptr + d) * attn_scale;
                float o_reg[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m_run = -1e30f;
                float l_run = 0.0f;
                const uint32_t pt = args.kv_bf16.page_tokens;
                const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                const uint32_t pt_shift = pt_pow2 ? (__ffs(pt) - 1u) : 0u;
                const uint32_t pt_mask = pt - 1u;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = all_vis
                        ? ((sb < visible_blocks) ? sb : complete)
                        : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    const uint32_t cells = mcu_qsa_cells(visible_tok, tok0, args.qsa_compress_ratio);
                    if (cells == 0u) continue;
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
                        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                        const float p = expf(dot - m_new);
                        l_run = l_run * alpha + p;
                        m_run = m_new;
                        const uint4 vw = *reinterpret_cast<const uint4*>(args.kv_bf16.v_pool + base);
                        const short* vp = reinterpret_cast<const short*>(&vw);
#pragma unroll
                        for (uint32_t d = 0u; d < 8u; ++d) o_reg[d] = o_reg[d] * alpha + p * bf16_short(vp[d]);
                    }
                }
                float* dst = attn_partials +
                    (static_cast<size_t>(q_sp * kFixedSplits + vs) * 8u + warp) * kRotG4PartialFloats;
                if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
                if (l_run > 0.0f) {
#pragma unroll
                    for (uint32_t d = 0u; d < 8u; ++d) dst[2u + lane * 8u + d] = o_reg[d];
                }
            }
        } else if constexpr (kKvDType == KVCacheDType::FP8_E4M3) {
#pragma clang loop unroll(disable)
            for (uint32_t vs = vs_begin; vs < vs_end; ++vs) {
                const uint32_t sb_begin = (vs * sel_cnt) / kFixedSplits;
                const uint32_t sb_end = ((vs + 1u) * sel_cnt) / kFixedSplits;
                if (!slot_valid || sb_begin >= sb_end) {
                    if (lane == 0u) {
                        float* dst = attn_partials +
                            (static_cast<size_t>(q_sp * kFixedSplits + vs) * 8u + warp) * kRotG4PartialFloats;
                        dst[0] = -1e30f; dst[1] = 0.0f;
                    }
                    continue;
                }
                float q_reg[8];
                const bf16_t* q_ptr = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
#pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) q_reg[d] = bf16_ptr(q_ptr + d) * attn_scale;
                float o_reg[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m_run = -1e30f;
                float l_run = 0.0f;
                const uint32_t pt = args.rotg4_page_tokens;
                const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                const uint32_t pt_shift = pt_pow2 ? (__ffs(pt) - 1u) : 0u;
                const uint32_t pt_mask = pt - 1u;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                const uint8_t* const k_pool = args.k_rotg4_pool_mut;
                const uint8_t* const v_pool = args.v_rotg4_pool_mut;
                const float* const k_scales = reinterpret_cast<const float*>(args.k_rotg4_host_pool_mut);
                const float* const v_scales = reinterpret_cast<const float*>(args.v_rotg4_host_pool_mut);
                const size_t layer_pg_base = static_cast<size_t>(ld.state_index) * args.rotg4_num_pages;
                const uint32_t kvh = args.rotg4_kv_heads;
                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = all_vis
                        ? ((sb < visible_blocks) ? sb : complete)
                        : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    const uint32_t cells = mcu_qsa_cells(visible_tok, tok0, args.qsa_compress_ratio);
                    if (cells == 0u) continue;
                    for (uint32_t c = 0u; c < cells; ++c) {
                        const uint32_t k_idx = tok0 + c;
                        const uint32_t pg_idx = pt_pow2 ? (k_idx >> pt_shift) : (k_idx / pt);
                        const uint32_t tok_in_pg = pt_pow2 ? (k_idx & pt_mask) : (k_idx % pt);
                        const uint32_t phys = pg_idx < args.table.block_table_stride
                            ? bt[pg_idx] : args.rotg4_num_pages;
                        if (phys >= args.rotg4_num_pages) continue;
                        const size_t si = ((layer_pg_base + phys) * pt + tok_in_pg) * kvh + kv_head;
                        const size_t elem = si * 256u + lane * 8u;
                        const uint2 kw = *reinterpret_cast<const uint2*>(k_pool + elem);
                        float kf0, kf1, kf2, kf3, kf4, kf5, kf6, kf7;
                        mcu_qsa_unpack_fp8_4(kw.x, kf0, kf1, kf2, kf3);
                        mcu_qsa_unpack_fp8_4(kw.y, kf4, kf5, kf6, kf7);
                        float dot = q_reg[0] * kf0 + q_reg[1] * kf1 + q_reg[2] * kf2 + q_reg[3] * kf3 +
                                    q_reg[4] * kf4 + q_reg[5] * kf5 + q_reg[6] * kf6 + q_reg[7] * kf7;
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off);
                        dot *= k_scales[si];
                        const float m_new = fmaxf(m_run, dot);
                        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                        const float p = expf(dot - m_new);
                        l_run = l_run * alpha + p;
                        m_run = m_new;
                        const float pv = p * v_scales[si];
                        const uint2 vw = *reinterpret_cast<const uint2*>(v_pool + elem);
                        float vf0, vf1, vf2, vf3, vf4, vf5, vf6, vf7;
                        mcu_qsa_unpack_fp8_4(vw.x, vf0, vf1, vf2, vf3);
                        mcu_qsa_unpack_fp8_4(vw.y, vf4, vf5, vf6, vf7);
                        o_reg[0] = __fmaf_rn(o_reg[0], alpha, pv * vf0);
                        o_reg[1] = __fmaf_rn(o_reg[1], alpha, pv * vf1);
                        o_reg[2] = __fmaf_rn(o_reg[2], alpha, pv * vf2);
                        o_reg[3] = __fmaf_rn(o_reg[3], alpha, pv * vf3);
                        o_reg[4] = __fmaf_rn(o_reg[4], alpha, pv * vf4);
                        o_reg[5] = __fmaf_rn(o_reg[5], alpha, pv * vf5);
                        o_reg[6] = __fmaf_rn(o_reg[6], alpha, pv * vf6);
                        o_reg[7] = __fmaf_rn(o_reg[7], alpha, pv * vf7);
                    }
                }
                float* dst = attn_partials +
                    (static_cast<size_t>(q_sp * kFixedSplits + vs) * 8u + warp) * kRotG4PartialFloats;
                if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
                if (l_run > 0.0f) {
#pragma unroll
                    for (uint32_t d = 0u; d < 8u; ++d) dst[2u + lane * 8u + d] = o_reg[d];
                }
            }
        } else {
            float* const q_lds = s.u.exl3.accum + static_cast<size_t>(tid >> 5u) * 256u + lane * 8u;
            if (slot_valid) {
                float q_tmp[8];
                const bf16_t* qp = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    q_tmp[j] = bf16_ptr(qp + j) * rot::sign_of((lane + s.tile) * 8u + j, rot::kSaltKQ);
                rot::wht32_warp(q_tmp, lane);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) q_lds[j] = q_tmp[j] * attn_scale;
            }
#pragma clang loop unroll(disable)
            for (uint32_t vs = vs_begin; vs < vs_end; ++vs) {
                const uint32_t sb_begin = (vs * sel_cnt) / kFixedSplits;
                const uint32_t sb_end = ((vs + 1u) * sel_cnt) / kFixedSplits;
                if (!slot_valid || sb_begin >= sb_end) {
                    if (lane == 0u) {
                        float* dst = attn_partials +
                            (static_cast<size_t>(q_sp * kFixedSplits + vs) * 8u + warp) * kRotG4PartialFloats;
                        dst[0] = -1e30f; dst[1] = 0.0f;
                    }
                    continue;
                }
                float q_reg[8];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] = q_lds[j];
                float o_acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m_run = -1e30f;
                float l_run = 0.0f;
                const uint32_t pt = args.rotg4_page_tokens;
                const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                const uint32_t pt_shift = pt_pow2 ? (__ffs(pt) - 1u) : 0u;
                const uint32_t pt_mask = pt - 1u;
                const uint32_t g = lane >> 2u;
                const float g4_lut = rot::kG4F32[lane & 15u];
                const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                const bool has_sink_pools =
                    (args.rotg4_format.sink_tokens > 0u) &&
                    (args.rotg4_page_sink_ids != nullptr) && (args.rotg4_sink_slots > 0u) &&
                    (args.k_rotg4_sink_pool != nullptr) && (args.v_rotg4_sink_pool != nullptr);
                const bool has_far_lru =
                    (args.far_lru.num_sets != 0u) && (args.k_rotg4_host_pool != nullptr);
                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t* bt = args.table.block_tables +
                        static_cast<size_t>(slot) * args.table.block_table_stride;
                    const uint64_t sink_elems_tok = has_sink_pools
                        ? static_cast<uint64_t>(args.rotg4_kv_heads) * 256u : 0ull;
                    const uint64_t sink_elems_slot = has_sink_pools
                        ? static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok : 0ull;
                    const uint32_t blk = all_vis
                        ? ((sb < visible_blocks) ? sb : complete)
                        : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    const uint32_t cells = mcu_qsa_cells(visible_tok, tok0, args.qsa_compress_ratio);
                    if (cells == 0u) continue;
                    const int32_t lru_slot = has_far_lru
                        ? args.far_lru.slot_map[b * (kQwen4_35bIdxTopK + 1u) + sb] : -1;
                    const bool block_may_sink = has_sink_pools && (tok0 < args.rotg4_format.sink_tokens);
                    if (lru_slot >= 0 || (pt_pow2 && ((tok0 & pt_mask) + cells <= pt))) {
                        const uint8_t* k_base = nullptr;
                        const uint8_t* v_base = nullptr;
                        uint32_t tok_in_pg0 = 0u;
                        uint32_t page_sid = 0xFFFFFFFFu;
                        bool check_sink = false;
                        if (lru_slot >= 0) {
                            const uint64_t cslot =
                                static_cast<uint64_t>(ld.state_index) * args.far_lru.slots_per_layer +
                                static_cast<uint32_t>(lru_slot);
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
                float* dst = attn_partials +
                    (static_cast<size_t>(q_sp * kFixedSplits + vs) * 8u + warp) * kRotG4PartialFloats;
                if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
                if (l_run > 0.0f) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) dst[2u + lane * 8u + j] = o_acc[j];
                }
            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    {
        constexpr uint32_t q_heads = 16u;
        constexpr uint32_t q_chunks = 32u;
        const auto& w_out = args.weights[ld.w_attn3];
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        for (uint32_t rt = cta; rt < batch_n * q_heads; rt += kGrid) {
            const uint32_t b = rt >> 4u;
            const uint32_t reduce_qh = rt & 15u;
            const uint32_t kv_head = reduce_qh >> 3u;
            const uint32_t warp_qh = reduce_qh & 7u;
            const uint32_t m = unpack_qsa_active_m(active_lo, 0ull, b);
            const uint32_t first_part = (b * 2u + kv_head) * kFixedSplits;
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t part = first_part; part < first_part + kFixedSplits; ++part) {
                const float* p = attn_partials +
                    (static_cast<size_t>(part) * 8u + warp_qh) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = expf(gm - mn), as = expf(ms - mn);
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
            uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
            const bf16_t* const qproj = reinterpret_cast<const bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffQproj);
            bf16_t* const attn_gated = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffAttnGated);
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
            if (rt + kGrid < batch_n * q_heads) lds_barrier();
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

}

#endif
