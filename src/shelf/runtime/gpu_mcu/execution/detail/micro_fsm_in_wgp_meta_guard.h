__device__ __forceinline__ float mcu_meta_block_sum_256(float v, float* s_red, uint32_t tid) {
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_xor(v, off, 32);
    }
    if ((tid & 31u) == 0u) {
        s_red[tid >> 5u] = v;
    }
    __syncthreads();
    if (tid < 8u) {
        float w = s_red[tid];
        w += __shfl_xor(w, 4u, 32);
        w += __shfl_xor(w, 2u, 32);
        w += __shfl_xor(w, 1u, 32);
        if (tid == 0u) s_red[0] = w;
    }
    __syncthreads();
    return s_red[0];
}

__device__ __forceinline__ void mcu_meta_push_top2(float v, float& m1, float& m2) {
    if (!isfinite(v)) return;
    if (v > m1) {
        m2 = m1;
        m1 = v;
    } else if (v > m2) {
        m2 = v;
    }
}

__device__ __forceinline__ void mcu_meta_commit_step(
    const McuMetaGuardArgs* a,
    const McuMetaGuardPolicy& pol,
    McuMetaGuardState* st,
    uint32_t obs_tok,
    uint32_t flags,
    float cur_h,
    float cur_margin,
    float cur_h3cos,
    float cur_aux) {
    const uint32_t step_no = st->total_steps;
    st->total_steps = step_no + 1u;
    if (a->meta_ring != nullptr && a->ring_cap > 0u) {
        const uint32_t wpos = st->ring_write_pos;
        const uint32_t slot = wpos & (a->ring_cap - 1u);
        McuMetaStateFrame fr;
        fr.step = step_no;
        fr.token = obs_tok;
        fr.flags = flags;
        fr.decision = st->decision;
        fr.entropy = cur_h;
        fr.margin = cur_margin;
        fr.h3cos = cur_h3cos;
        fr.aux = cur_aux;
        a->meta_ring[slot] = fr;
        st->ring_write_pos = wpos + 1u;
    }
    if (a->obs_mode != 0u && a->loop_continue_flag != nullptr &&
        pol.stop_on_decision != 0u && st->decision != kMcuMetaDecisionContinue) {
        __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    const bool sync_host =
        (a->obs_mode == 0u) ||
        (a->loop_continue_flag == nullptr) ||
        (__scoped_atomic_load_n(a->loop_continue_flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u);
    if (a->host_mirror != nullptr && sync_host) {
        *a->host_mirror = *st;
        __threadfence_system();
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

__device__ __noinline__ void mcu_in_wgp_meta_guard(McuWgpMailbox* mb) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
    const McuMetaGuardArgs* a = mb->meta_guard_args;
    if (a == nullptr || a->policy == nullptr || a->state == nullptr) return;

    __shared__ float s_red[24];
    __shared__ uint32_t s_u32[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        s_u32[0] = a->policy->enabled;
        uint32_t obs_tok = 0u;
        uint32_t valid = 1u;
        uint32_t burst_step = 0u;
        if (a->obs_mode == 0u) {
            obs_tok = a->obs_token_ptr != nullptr ? *a->obs_token_ptr : 0u;
        } else if (a->obs_mode == 1u) {
            burst_step = a->burst_steps_done != nullptr ? *a->burst_steps_done : 0u;
            if (burst_step == 0u || a->burst_output_ring == nullptr) {
                valid = 0u;
            } else {
                obs_tok = a->burst_output_ring[burst_step - 1u];
            }
        } else {
            burst_step = a->burst_steps_done != nullptr ? *a->burst_steps_done : 0u;
            obs_tok = a->obs_token_ptr != nullptr ? *a->obs_token_ptr : 0u;
        }
        s_u32[1] = obs_tok;
        s_u32[2] = valid;
        s_u32[3] = a->state->in_thinking;
        s_u32[4] = a->state->think_steps;
        s_u32[5] = a->state->h3_count;
        s_u32[6] = a->state->h3_ring_pos;
        s_u32[7] = burst_step;
    }
    __syncthreads();

    if (a->obs_mode == 2u) {
        const McuMetaGuardPolicy pol = *a->policy;
        McuMetaGuardState* st = a->state;
        const uint32_t cur_in_thinking = s_u32[3];
        const uint32_t hidden = a->hidden_dim;
        if (s_u32[0] == 0u || pol.mid_enabled == 0u || cur_in_thinking == 0u || a->mid_v_cur == nullptr) {
            if (tid == 0u) {
                if (a->mid_continue_flag != nullptr) {
                    __scoped_atomic_store_n(a->mid_continue_flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
            }
            __syncthreads();
            return;
        }
        float dot_pw = 0.0f;
        float dot_px = 0.0f;
        float nx = 0.0f;
        float np = 0.0f;
        for (uint32_t i = tid; i < hidden; i += 256u) {
            const float x = a->mid_v_cur[i];
            nx += x * x;
            if (a->mid_probe_w != nullptr) {
                dot_pw += x * a->mid_probe_w[i];
            }
            if (a->mid_v_prev != nullptr) {
                const float p = a->mid_v_prev[i];
                dot_px += x * p;
                np += p * p;
            }
        }
        const float tot_pw = mcu_meta_block_sum_256(dot_pw, s_red, tid);
        const float tot_px = mcu_meta_block_sum_256(dot_px, s_red, tid);
        const float tot_nx = mcu_meta_block_sum_256(nx, s_red, tid);
        const float tot_np = mcu_meta_block_sum_256(np, s_red, tid);
        if (tid == 0u) {
            const float inv_nx = (tot_nx > 1e-12f) ? rsqrtf(tot_nx) : 0.0f;
            const float probe_score = (a->mid_probe_w != nullptr) ? (tot_pw * inv_nx + pol.mid_probe_bias) : 0.0f;
            const float mid_cos = (tot_nx > 1e-12f && tot_np > 1e-12f) ? (tot_px * rsqrtf(tot_nx * tot_np)) : 1.0f;
            st->mid_probe_sum += probe_score;
            st->mid_probe_count += 1u;
            st->last_aux = probe_score;
            st->last_mid_cos = mid_cos;
            const float mean_p = st->mid_probe_sum / static_cast<float>(st->mid_probe_count);
            const bool abort_now =
                (pol.stop_on_decision != 0u) &&
                (st->decision == kMcuMetaDecisionContinue) &&
                (st->mid_probe_count >= pol.mid_min_t) &&
                (mean_p >= pol.mid_probe_th);
            if (abort_now) {
                st->decision = kMcuMetaDecisionMidProbeAbort;
                if (a->mid_continue_flag != nullptr) {
                    __scoped_atomic_store_n(a->mid_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                if (a->loop_continue_flag != nullptr) {
                    __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                if (a->meta_ring != nullptr && a->ring_cap > 0u) {
                    const uint32_t wpos = st->ring_write_pos;
                    const uint32_t slot = wpos & (a->ring_cap - 1u);
                    McuMetaStateFrame fr;
                    fr.step = st->total_steps;
                    fr.token = s_u32[1];
                    fr.flags = kMcuMetaFrameFlagThinking | kMcuMetaFrameFlagMidAbort;
                    fr.decision = kMcuMetaDecisionMidProbeAbort;
                    fr.entropy = st->last_h;
                    fr.margin = st->last_margin;
                    fr.h3cos = mid_cos;
                    fr.aux = probe_score;
                    a->meta_ring[slot] = fr;
                    st->ring_write_pos = wpos + 1u;
                }
                if (a->host_mirror != nullptr) {
                    *a->host_mirror = *st;
                    __threadfence_system();
                }
            } else {
                if (a->mid_continue_flag != nullptr) {
                    __scoped_atomic_store_n(a->mid_continue_flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        }
        __syncthreads();
        return;
    }

    if (s_u32[0] == 0u || s_u32[2] == 0u) return;

    const McuMetaGuardPolicy pol = *a->policy;
    McuMetaGuardState* st = a->state;
    const uint32_t obs_tok = s_u32[1];
    uint32_t prev_in_thinking = s_u32[3];
    uint32_t prev_t = s_u32[4];
    uint32_t h3_count = s_u32[5];
    uint32_t ring_pos = s_u32[6];
    const uint32_t burst_step = s_u32[7];
    const uint32_t hidden = a->hidden_dim;

    if (a->obs_mode != 0u && burst_step == 1u && prev_in_thinking == 0u &&
        a->first_token == pol.tok_thinking) {
        for (uint32_t i = tid; i < hidden; i += 256u) {
            a->h3_sum[i] = 0.0f;
        }
        __syncthreads();
        if (tid == 0u) {
            st->in_thinking = 1u;
            st->think_steps = 0u;
            st->h3_count = 0u;
            st->h3_ring_pos = 0u;
            st->h3cos_count = 0u;
            st->ep_count = 0u;
            st->rep8_max = 0u;
            st->flagged = 0u;
            st->decision = kMcuMetaDecisionContinue;
            st->h_sum = 0.0f;
            st->h3cos_sum = 0.0f;
            st->margin_sum = 0.0f;
            st->mid_probe_count = 0u;
            st->mid_probe_sum = 0.0f;
            st->last_h = 0.0f;
            st->last_h3cos = 1.0f;
            st->last_margin = 0.0f;
            st->last_ep_rate = 0.0f;
            st->last_aux = 0.0f;
            st->last_mid_cos = 1.0f;
        }
        __syncthreads();
        prev_in_thinking = 1u;
        prev_t = 0u;
        h3_count = 0u;
        ring_pos = 0u;
    }

    if (obs_tok == pol.tok_thinking && prev_in_thinking == 0u) {
        for (uint32_t i = tid; i < hidden; i += 256u) {
            a->h3_sum[i] = 0.0f;
        }
        __syncthreads();
        if (tid == 0u) {
            st->in_thinking = 1u;
            st->think_steps = 0u;
            st->h3_count = 0u;
            st->h3_ring_pos = 0u;
            st->h3cos_count = 0u;
            st->ep_count = 0u;
            st->rep8_max = 0u;
            st->flagged = 0u;
            st->decision = kMcuMetaDecisionContinue;
            st->h_sum = 0.0f;
            st->h3cos_sum = 0.0f;
            st->margin_sum = 0.0f;
            st->mid_probe_count = 0u;
            st->mid_probe_sum = 0.0f;
            st->last_h = 0.0f;
            st->last_h3cos = 1.0f;
            st->last_margin = 0.0f;
            st->last_ep_rate = 0.0f;
            st->last_aux = 0.0f;
            st->last_mid_cos = 1.0f;
            mcu_meta_commit_step(a, pol, st, obs_tok, kMcuMetaFrameFlagThinking, 0.0f, 0.0f, 1.0f, 0.0f);
        }
        __syncthreads();
        return;
    }

    if (prev_in_thinking == 0u) {
        if (tid == 0u) {
            mcu_meta_commit_step(a, pol, st, obs_tok, 0u, st->last_h, st->last_margin, st->last_h3cos, st->last_aux);
        }
        __syncthreads();
        return;
    }

    if (obs_tok == pol.tok_text || obs_tok == pol.tok_end_msg) {
        if (tid == 0u) {
            if (st->decision == kMcuMetaDecisionContinue &&
                st->think_steps >= pol.end_min_t && st->h3cos_count > 0u) {
                const float h_mean = st->h_sum / static_cast<float>(st->think_steps);
                const float h3c_mean = st->h3cos_sum / static_cast<float>(st->h3cos_count);
                const float ep_rate = 100.0f * static_cast<float>(st->ep_count) / static_cast<float>(st->think_steps);
                if (h_mean >= pol.end_h_th && h3c_mean <= pol.end_h3cos_th && ep_rate >= pol.end_ep_th) {
                    st->decision = kMcuMetaDecisionAbstainDrift;
                }
            }
            st->in_thinking = 0u;
            const uint32_t fl = st->flagged != 0u ? kMcuMetaFrameFlagFlagged : 0u;
            mcu_meta_commit_step(a, pol, st, obs_tok, fl, st->last_h, st->last_margin, st->last_h3cos, st->last_aux);
        }
        __syncthreads();
        return;
    }

    const uint32_t nb = a->num_blocks;
    float bm1 = -INFINITY;
    float bm2 = -INFINITY;
    for (uint32_t i = tid; i < nb; i += 256u) {
        mcu_meta_push_top2(a->block_max_val[i], bm1, bm2);
        if (a->block_second_val != nullptr) {
            mcu_meta_push_top2(a->block_second_val[i], bm1, bm2);
        }
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        const float o1 = __shfl_xor(bm1, off, 32);
        const float o2 = __shfl_xor(bm2, off, 32);
        float t1 = bm1;
        float t2 = bm2;
        mcu_meta_push_top2(o1, t1, t2);
        mcu_meta_push_top2(o2, t1, t2);
        bm1 = t1;
        bm2 = t2;
    }
    if (lane == 0u) {
        s_red[warp] = bm1;
        s_red[8u + warp] = bm2;
    }
    __syncthreads();
    if (tid == 0u) {
        float g1 = -INFINITY;
        float g2 = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            mcu_meta_push_top2(s_red[w], g1, g2);
            mcu_meta_push_top2(s_red[8u + w], g1, g2);
        }
        s_red[16] = g1;
        s_red[17] = (isfinite(g1) && isfinite(g2)) ? (g1 - g2) : 0.0f;
    }
    __syncthreads();
    const float gmax = s_red[16];
    const float cur_margin = s_red[17];

    float lz = 0.0f;
    float ls = 0.0f;
    for (uint32_t i = tid; i < nb; i += 256u) {
        const float mv = a->block_max_val[i];
        const float zv = a->block_z[i];
        const float sv = a->block_s[i];
        if (isfinite(mv) && isfinite(gmax)) {
            const float d = mv - gmax;
            if (d > -25.0f) {
                const float sc = expf(d);
                lz += zv * sc;
                ls += (sv + zv * (gmax - mv)) * sc;
            }
        }
    }
    const float tot_z = mcu_meta_block_sum_256(lz, s_red, tid);
    const float tot_s = mcu_meta_block_sum_256(ls, s_red, tid);
    const float cur_h = (tot_z > 1e-12f) ? (logf(tot_z) + tot_s / tot_z) : 0.0f;

    float dot = 0.0f;
    float nx = 0.0f;
    float ns = 0.0f;
    float* ring_row = a->h3_ring + static_cast<size_t>(ring_pos) * hidden;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        const float x = a->h3_cur[i];
        const float sp = a->h3_sum[i];
        dot += x * sp;
        nx += x * x;
        ns += sp * sp;
        const float old_v = (h3_count >= kMcuMetaH3Win) ? ring_row[i] : 0.0f;
        ring_row[i] = x;
        a->h3_sum[i] = sp + x - old_v;
    }
    const float tot_dot = mcu_meta_block_sum_256(dot, s_red, tid);
    const float tot_nx = mcu_meta_block_sum_256(nx, s_red, tid);
    const float tot_ns = mcu_meta_block_sum_256(ns, s_red, tid);
    const float cur_h3cos =
        (h3_count > 0u && tot_nx > 1e-12f && tot_ns > 1e-12f) ? (tot_dot * rsqrtf(tot_nx * tot_ns)) : 1.0f;

    if (tid == 0u) {
        a->tok_hist[prev_t & (kMcuMetaRepHist - 1u)] = obs_tok;
    }
    __syncthreads();

    float local_rep = 0.0f;
    if (prev_t >= 7u) {
        const uint32_t p_begin = (prev_t >= (kMcuMetaRepHist - 8u))
            ? (prev_t - (kMcuMetaRepHist - 8u)) : 0u;
        const uint32_t p_end = prev_t - 7u;
        const uint32_t mask = kMcuMetaRepHist - 1u;
        const uint32_t cur0 = a->tok_hist[(prev_t - 7u) & mask];
        const uint32_t cur7 = obs_tok;
        for (uint32_t p = p_begin + tid; p < p_end; p += 256u) {
            if (a->tok_hist[p & mask] == cur0 && a->tok_hist[(p + 7u) & mask] == cur7) {
                bool eq = true;
#pragma unroll
                for (uint32_t k = 1u; k < 7u; ++k) {
                    if (a->tok_hist[(p + k) & mask] != a->tok_hist[(prev_t - 7u + k) & mask]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) local_rep += 1.0f;
            }
        }
    }
    const uint32_t cur_rep8 = 1u + static_cast<uint32_t>(mcu_meta_block_sum_256(local_rep, s_red, tid) + 0.5f);

    if (tid == 0u) {
        uint32_t ep_hit = 0u;
        const uint32_t bm_w = obs_tok >> 5u;
        const uint32_t bm_b = obs_tok & 31u;
        if (a->ep_bitmap != nullptr && bm_w < kMcuMetaBitmapWords &&
            ((a->ep_bitmap[bm_w] >> bm_b) & 1u) != 0u) {
            st->ep_count += 1u;
            ep_hit = 1u;
        }
        const uint32_t next_t = prev_t + 1u;
        st->think_steps = next_t;
        st->h_sum += cur_h;
        st->margin_sum += cur_margin;
        st->last_h = cur_h;
        st->last_h3cos = cur_h3cos;
        st->last_margin = cur_margin;
        if (h3_count >= kMcuMetaH3Win) {
            st->h3cos_sum += cur_h3cos;
            st->h3cos_count += 1u;
        }
        st->h3_ring_pos = (ring_pos + 1u) & (kMcuMetaH3Win - 1u);
        if (h3_count < kMcuMetaH3Win) st->h3_count = h3_count + 1u;
        if (cur_rep8 > st->rep8_max) st->rep8_max = cur_rep8;
        const float ep_rate = 100.0f * static_cast<float>(st->ep_count) / static_cast<float>(next_t);
        st->last_ep_rate = ep_rate;
        if (next_t >= pol.s1_start && st->h3cos_count > 0u) {
            const float h_mean = st->h_sum / static_cast<float>(next_t);
            const float h3c_mean = st->h3cos_sum / static_cast<float>(st->h3cos_count);
            if (h_mean >= pol.s1_h_th && h3c_mean <= pol.s1_h3cos_th && ep_rate >= pol.s1_ep_th) {
                st->flagged = 1u;
            }
            if (st->flagged != 0u &&
                st->decision == kMcuMetaDecisionContinue &&
                (next_t >= pol.s1_t_cap || st->rep8_max >= pol.s1_rep_cap)) {
                st->decision = kMcuMetaDecisionAbstainCap;
            }
        }
        uint32_t fl = kMcuMetaFrameFlagThinking;
        if (ep_hit != 0u) fl |= kMcuMetaFrameFlagEpHit;
        if (st->flagged != 0u) fl |= kMcuMetaFrameFlagFlagged;
        mcu_meta_commit_step(a, pol, st, obs_tok, fl, cur_h, cur_margin, cur_h3cos, st->last_aux);
    }
    __syncthreads();
}
