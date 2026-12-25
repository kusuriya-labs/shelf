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

__device__ __forceinline__ void mcu_meta_reset_thinking_state(McuMetaGuardState* st) {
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
    st->recov_probe_sum = 0.0f;
    st->last_recov = 0.0f;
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
        if (a->latent_host_mirror != nullptr && a->latent_state != nullptr) {
            *a->latent_host_mirror = *a->latent_state;
        }
        if (a->sidecar_host_mirror != nullptr && a->sidecar_state != nullptr) {
            *a->sidecar_host_mirror = *a->sidecar_state;
        }
        __threadfence_system();
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

__device__ __forceinline__ bool mcu_meta_can_rewind_now(
    const McuMetaGuardArgs* a,
    const McuMetaGuardPolicy& pol,
    const McuMetaGuardState* st,
    uint32_t cur_pos,
    uint32_t cur_burst_step_idx) {
    if (pol.rewind_enabled == 0u || pol.max_rewinds == 0u || st->rewind_count >= pol.max_rewinds) {
        return false;
    }
    if (a->snap_meta == nullptr || a->max_snapshots == 0u || st->snap_count == 0u ||
        a->snap_h3_ring == nullptr || a->snap_h3_sum == nullptr || a->snap_tok_hist == nullptr ||
        a->control_dev == nullptr || a->steps_done_mut == nullptr ||
        a->branch_ban_tokens == nullptr || a->branch_ban_count == nullptr) {
        return false;
    }
    const uint32_t slot = st->active_snap_slot;
    if (slot >= a->max_snapshots) return false;
    const McuMetaSnapshotMeta& sn = a->snap_meta[slot];
    if (sn.valid == 0u) return false;
    if (cur_pos < sn.pos) return false;
    if (cur_burst_step_idx < sn.output_step_idx) return false;
    if ((cur_pos - sn.pos) != (cur_burst_step_idx - sn.output_step_idx)) return false;
    if (cur_pos >= a->swa_capacity && (cur_pos - sn.pos) > a->swa_rewind_margin) return false;
    const uint32_t max_ban =
        (pol.branch_max_ban > 0u && pol.branch_max_ban <= kMcuMetaMaxBranchBan)
            ? pol.branch_max_ban
            : kMcuMetaMaxBranchBan;
    if (sn.ban_count == 0u || sn.ban_count > max_ban) return false;
    return true;
}

__device__ __forceinline__ void mcu_meta_exec_rewind_256(
    const McuMetaGuardArgs* a,
    const McuMetaGuardPolicy& pol,
    McuMetaGuardState* st,
    uint32_t slot,
    uint32_t obs_tok,
    float cur_h,
    float cur_margin,
    float cur_h3cos,
    float cur_aux,
    bool is_mid_mode,
    uint32_t tid) {
    const uint32_t hidden = a->hidden_dim;
    const size_t ring_elems = static_cast<size_t>(kMcuMetaH3Win) * hidden;
    const float* src_ring = a->snap_h3_ring + static_cast<size_t>(slot) * ring_elems;
    for (size_t i = tid; i < ring_elems; i += 256u) {
        a->h3_ring[i] = src_ring[i];
    }
    const float* src_sum = a->snap_h3_sum + static_cast<size_t>(slot) * hidden;
    for (uint32_t i = tid; i < hidden; i += 256u) {
        a->h3_sum[i] = src_sum[i];
    }
    const uint32_t* src_hist = a->snap_tok_hist + static_cast<size_t>(slot) * kMcuMetaRepHist;
    for (uint32_t i = tid; i < kMcuMetaRepHist; i += 256u) {
        a->tok_hist[i] = src_hist[i];
    }
    if (a->sidecar_u_sum != nullptr && a->snap_sidecar_u_sum != nullptr) {
        const float* src_u = a->snap_sidecar_u_sum + static_cast<size_t>(slot) * hidden;
        for (uint32_t i = tid; i < hidden; i += 256u) {
            a->sidecar_u_sum[i] = src_u[i];
        }
    }
    if (a->sidecar_v5_hist != nullptr && a->snap_sidecar_v5_hist != nullptr) {
        constexpr uint32_t kV5HistElems = kMcuSidecarV5ConvK * kMcuSidecarV5HidDim;
        const float* src_vh = a->snap_sidecar_v5_hist + static_cast<size_t>(slot) * kV5HistElems;
        for (uint32_t i = tid; i < kV5HistElems; i += 256u) {
            a->sidecar_v5_hist[i] = src_vh[i];
        }
    }
    __syncthreads();
    if (tid == 0u) {
        const McuMetaSnapshotMeta& sn = a->snap_meta[slot];
        const uint32_t old_total = st->total_steps;
        const uint32_t old_wpos = st->ring_write_pos;
        const uint32_t old_rewinds = st->rewind_count;
        const uint32_t old_snaps = st->snap_count;
        *st = sn.state;
        st->total_steps = old_total + 1u;
        st->ring_write_pos = old_wpos;
        st->rewind_count = old_rewinds + 1u;
        st->active_snap_slot = slot;
        st->snap_count = old_snaps;
        st->decision = kMcuMetaDecisionContinue;
        st->last_h = cur_h;
        st->last_margin = cur_margin;
        st->last_h3cos = cur_h3cos;
        st->last_aux = cur_aux;
        if (a->meta_ring != nullptr && a->ring_cap > 0u) {
            const uint32_t wpos = st->ring_write_pos;
            const uint32_t rslot = wpos & (a->ring_cap - 1u);
            McuMetaStateFrame fr;
            fr.step = old_total;
            fr.token = obs_tok;
            fr.flags = kMcuMetaFrameFlagThinking | kMcuMetaFrameFlagRewindBranch;
            fr.decision = kMcuMetaDecisionRewindBranch;
            fr.entropy = cur_h;
            fr.margin = cur_margin;
            fr.h3cos = cur_h3cos;
            fr.aux = cur_aux;
            a->meta_ring[rslot] = fr;
            st->ring_write_pos = wpos + 1u;
        }
        if (a->sidecar_state != nullptr) {
            if (a->snap_sidecar_state != nullptr) {
                const uint32_t old_evals = a->sidecar_state->eval_count;
                const uint32_t old_prm_b = a->sidecar_state->prm_branch_count;
                *a->sidecar_state = a->snap_sidecar_state[slot];
                a->sidecar_state->eval_count = old_evals;
                a->sidecar_state->prm_branch_count = old_prm_b;
            }
            a->sidecar_state->pending_action = 0u;
            a->sidecar_state->prev_rep8 = 0u;
            a->sidecar_state->last_eval_t = 0u;
            a->sidecar_state->steps_since_progress = 0u;
        }
        a->control_dev[0] = sn.input_token;
        a->control_dev[1] = sn.pos;
        *a->steps_done_mut = sn.output_step_idx;
        for (uint32_t k = 0u; k < sn.ban_count && k < kMcuMetaMaxBranchBan; ++k) {
            a->branch_ban_tokens[k] = sn.ban_tokens[k];
        }
        *a->branch_ban_count = sn.ban_count;
        if (a->branch_temp_boost_ptr != nullptr) {
            *a->branch_temp_boost_ptr = pol.branch_temp_boost;
        }
        if (a->branch_boost_rem_ptr != nullptr) {
            *a->branch_boost_rem_ptr =
                (pol.branch_temp_boost > 0.0f)
                    ? ((pol.branch_boost_steps > 0u) ? pol.branch_boost_steps : 1u)
                    : 0u;
        }
        if (a->conv_snap_mode_ptr != nullptr) *a->conv_snap_mode_ptr = 1u;
        if (a->conv_snap_slot_ptr != nullptr) *a->conv_snap_slot_ptr = slot;
        if (a->conv_snap_pos_ptr != nullptr) *a->conv_snap_pos_ptr = sn.pos;
        if (a->loop_continue_flag != nullptr) {
            __scoped_atomic_store_n(a->loop_continue_flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
        if (is_mid_mode) {
            if (a->mid_continue_flag != nullptr) {
                __scoped_atomic_store_n(a->mid_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            if (a->mid_rewind_req_flag != nullptr) {
                __scoped_atomic_store_n(a->mid_rewind_req_flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        } else {
            if (a->conv_snap_req_flag != nullptr) {
                __scoped_atomic_store_n(a->conv_snap_req_flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    __syncthreads();
}

__device__ __forceinline__ float mcu_sidecar_sigmoid(float x) {
    const float c = fminf(fmaxf(x, -20.0f), 20.0f);
    return 1.0f / (1.0f + expf(-c));
}

__device__ __forceinline__ void mcu_sidecar_ln64_silu_256(
    float* vec, const float* g, const float* b, float* s_red, uint32_t tid) {
    float v = (tid < 64u) ? vec[tid] : 0.0f;
    float s = v;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        s += __shfl_xor(s, off, 32);
    }
    if (tid == 0u) s_red[0] = s;
    if (tid == 32u) s_red[1] = s;
    __syncthreads();
    const float mean = (s_red[0] + s_red[1]) * (1.0f / 64.0f);
    const float d = (tid < 64u) ? (v - mean) : 0.0f;
    float sq = d * d;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        sq += __shfl_xor(sq, off, 32);
    }
    if (tid == 0u) s_red[0] = sq;
    if (tid == 32u) s_red[1] = sq;
    __syncthreads();
    const float inv_std = rsqrtf((s_red[0] + s_red[1]) * (1.0f / 64.0f) + 1e-5f);
    if (tid < 64u) {
        const float y = d * inv_std * g[tid] + b[tid];
        vec[tid] = y * mcu_sidecar_sigmoid(y);
    }
    __syncthreads();
}

__device__ __forceinline__ void mcu_in_wgp_latent_loop(
    const McuMetaGuardArgs* a, float* s_red, uint32_t* s_u32, float* s_sc) {
    const uint32_t tid = threadIdx.x;
    if (a->latent_policy == nullptr || a->latent_state == nullptr ||
        a->latent_stack_core == nullptr || a->latent_bank == nullptr ||
        a->latent_continue_flag == nullptr || a->hidden_dim == 0u) {
        if (tid == 0u && a->latent_continue_flag != nullptr) {
            __scoped_atomic_store_n(a->latent_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
        __syncthreads();
        return;
    }

    const uint32_t hidden = a->hidden_dim;
    const uint32_t elems2 = hidden * 2u;
    const McuLatentLoopPolicy* lp = a->latent_policy;
    McuLatentLoopState* ls = a->latent_state;
    const McuMetaGuardPolicy* pol = a->policy;
    const McuMetaGuardState* st = a->state;
    const McuSidecarPolicy* sp = a->sidecar_policy;
    McuSidecarState* sc = a->sidecar_state;
    const uint32_t lp_mode = lp->mode;
    const uint32_t sc_mode = (sp != nullptr && sc != nullptr) ? sp->enabled : 0u;

    if (tid == 0u) {
        const uint32_t cur_extra = ls->cur_extra;
        const uint32_t in_think =
            (st->in_thinking != 0u || (st->total_steps == 0u && a->first_token == pol->tok_thinking))
                ? 1u : 0u;
        const uint32_t t_step = st->think_steps;
        uint32_t elig = (lp_mode != 0u) ? 1u : 0u;
        if (lp->think_only != 0u && in_think == 0u) elig = 0u;
        if (t_step < lp->min_think_step) elig = 0u;
        if (lp->max_think_step != 0u && t_step >= lp->max_think_step) elig = 0u;
        s_u32[0] = cur_extra;
        s_u32[1] = elig;
        s_u32[2] = st->total_steps;
        s_u32[5] = in_think;
        s_u32[6] = t_step;
    }
    __syncthreads();
    const uint32_t cur_extra = s_u32[0];
    const uint32_t elig = s_u32[1];
    const uint32_t total_steps = s_u32[2];
    const uint32_t in_think = s_u32[5];
    const uint32_t t_step = s_u32[6];

    float l_dot = 0.0f;
    float l_nb = 0.0f;
    float l_ns = 0.0f;
    float l_diff = 0.0f;
    float l_ns1 = 0.0f;
    float l_pdot = 0.0f;
    for (uint32_t i = tid; i < elems2; i += 256u) {
        const float bv = a->latent_bank[i];
        const float sv = a->latent_stack_core[i];
        const float dv = sv - bv;
        l_dot += bv * sv;
        l_nb += bv * bv;
        l_ns += sv * sv;
        l_diff += dv * dv;
        if (i >= hidden) {
            l_ns1 += sv * sv;
            if (lp_mode == 3u && a->latent_probe_w != nullptr) {
                l_pdot += sv * a->latent_probe_w[i - hidden];
            }
        }
    }
    const float tot_dot = mcu_meta_block_sum_256(l_dot, s_red, tid);
    const float tot_nb = mcu_meta_block_sum_256(l_nb, s_red, tid);
    const float tot_ns = mcu_meta_block_sum_256(l_ns, s_red, tid);
    const float tot_diff = mcu_meta_block_sum_256(l_diff, s_red, tid);
    const float tot_ns1 = mcu_meta_block_sum_256(l_ns1, s_red, tid);
    const float cos_p =
        (tot_nb > 1e-12f && tot_ns > 1e-12f) ? (tot_dot * rsqrtf(tot_nb * tot_ns)) : 1.0f;
    const float rel_d = (tot_nb > 1e-12f) ? sqrtf(tot_diff / tot_nb) : 0.0f;

    float probe_score = 0.0f;
    if (lp_mode == 3u && a->latent_probe_w != nullptr) {
        const float tot_pdot = mcu_meta_block_sum_256(l_pdot, s_red, tid);
        probe_score =
            ((tot_ns1 > 1e-12f) ? (tot_pdot * rsqrtf(tot_ns1)) : 0.0f) + lp->probe_bias;
    }

    if (cur_extra == 0u && sc_mode != 0u && in_think != 0u && a->sidecar_u_sum != nullptr) {
        const float inv_ns1 = (tot_ns1 > 1e-12f) ? rsqrtf(tot_ns1) : 0.0f;
        for (uint32_t i = tid; i < hidden; i += 256u) {
            a->sidecar_u_sum[i] += a->latent_stack_core[hidden + i] * inv_ns1;
        }
        __syncthreads();
        if (tid == 0u) {
            const uint32_t uc = sc->u_count + 1u;
            sc->u_count = uc;
            const float lh = (total_steps > 0u) ? st->last_h : 0.5f;
            const float lm = (total_steps > 0u) ? st->last_margin : 6.0f;
            const float lh3 = (st->h3_count > 0u) ? st->last_h3cos : 0.6f;
            if (sc->base_count < 16u) {
                sc->base_count += 1u;
                sc->cos_base_sum += cos_p;
                sc->cos_base_sq += cos_p * cos_p;
                sc->delta_base_sum += rel_d;
                sc->h_base_sum += lh;
                sc->h_base_sq += lh * lh;
                sc->m_base_sum += lm;
            }
            if (uc == 1u) {
                sc->cos_ema = cos_p;
                sc->delta_ema = rel_d;
                sc->h_ema = lh;
                sc->m_ema = lm;
                sc->h3cos_ema = lh3;
                sc->h3cos_ema_slow = lh3;
            } else {
                sc->cos_ema = 0.875f * sc->cos_ema + 0.125f * cos_p;
                sc->delta_ema = 0.875f * sc->delta_ema + 0.125f * rel_d;
                sc->h_ema = 0.875f * sc->h_ema + 0.125f * lh;
                sc->m_ema = 0.875f * sc->m_ema + 0.125f * lm;
                sc->h3cos_ema = 0.875f * sc->h3cos_ema + 0.125f * lh3;
                sc->h3cos_ema_slow = 0.96875f * sc->h3cos_ema_slow + 0.03125f * lh3;
            }
            const float b_cnt = fmaxf(1.0f, static_cast<float>(sc->base_count));
            const float cos_base = sc->cos_base_sum / b_cnt;
            const float h_base = sc->h_base_sum / b_cnt;
            if (cos_p > cos_base && lh < h_base) {
                sc->steps_since_progress = 0u;
            } else {
                sc->steps_since_progress += 1u;
            }
            const uint32_t eval_iv = (sp->eval_interval > 0u) ? sp->eval_interval : 16u;
            const bool rep_jump = (st->rep8_max > sc->prev_rep8 && st->rep8_max >= 3u);
            const bool hit_iv = (t_step >= 16u && (t_step % eval_iv) == 0u);
            const bool do_eval = (t_step >= 16u) && (hit_iv || rep_jump) &&
                                 !(sc->eval_count > 0u && sc->last_eval_t == t_step);
            s_u32[7] = do_eval ? 1u : 0u;
            s_u32[8] = uc;
            if (do_eval) {
                sc->last_eval_t = t_step;
                sc->eval_count += 1u;
                sc->prev_rep8 = st->rep8_max;
                const float bud = fmaxf(1.0f, static_cast<float>(sp->budget_tokens > 0u ? sp->budget_tokens : 2048u));
                const float cos_var = fmaxf(0.0f, sc->cos_base_sq / b_cnt - cos_base * cos_base);
                const float cos_std = sqrtf(cos_var);
                const float delta_base = sc->delta_base_sum / b_cnt;
                const float h_var = fmaxf(0.0f, sc->h_base_sq / b_cnt - h_base * h_base);
                const float h_std = sqrtf(h_var);
                const float m_base = sc->m_base_sum / b_cnt;
                s_sc[0] = fminf(static_cast<float>(t_step) / bud, 2.0f);
                s_sc[1] = logf(1.0f + static_cast<float>(t_step)) / logf(1.0f + bud);
                s_sc[2] = fminf(static_cast<float>(sc->steps_since_progress) / bud, 2.0f);
                s_sc[3] = cos_p;
                s_sc[4] = sc->cos_ema;
                s_sc[5] = fminf(fmaxf((sc->cos_ema - cos_base) / (cos_std + 0.05f), -5.0f), 5.0f);
                s_sc[6] = rel_d;
                s_sc[7] = fminf(fmaxf(sc->delta_ema / (delta_base + 0.05f) - 1.0f, -5.0f), 5.0f);
                s_sc[8] = sc->h_ema;
                s_sc[9] = fminf(fmaxf((sc->h_ema - h_base) / (h_std + 0.1f), -5.0f), 5.0f);
                s_sc[10] = fminf(sc->m_ema * 0.1f, 3.0f);
                s_sc[11] = fminf(fmaxf(sc->m_ema / (m_base + 0.5f) - 1.0f, -5.0f), 5.0f);
                s_sc[12] = sc->h3cos_ema;
                s_sc[13] = fminf(fmaxf((sc->h3cos_ema - sc->h3cos_ema_slow) * 10.0f, -5.0f), 5.0f);
                s_sc[14] = fminf(static_cast<float>(st->rep8_max) * 0.125f, 2.0f);
                s_sc[15] = fminf(st->last_ep_rate * 0.1f, 2.0f);
            }
        }
        __syncthreads();
        if (s_u32[7] != 0u) {
            const float inv_uc = 1.0f / fmaxf(1.0f, static_cast<float>(s_u32[8]));
            if (sc_mode == 1u && a->sidecar_trace_meta != nullptr && a->sidecar_trace_du != nullptr) {
                uint32_t slot = sc->trace_count;
                if (slot < kMcuSidecarTraceCap) {
                    if (tid == 0u) {
                        float* mdst = a->sidecar_trace_meta + static_cast<size_t>(slot) * kMcuSidecarTraceMetaCols;
                        mdst[0] = static_cast<float>(t_step);
                        for (uint32_t k = 0u; k < kMcuSidecarMetaDim; ++k) mdst[1u + k] = s_sc[k];
                    }
                    float* ddst = a->sidecar_trace_du + static_cast<size_t>(slot) * hidden;
                    for (uint32_t i = tid; i < hidden; i += 256u) {
                        const float ut = a->latent_stack_core[hidden + i] * inv_ns1;
                        ddst[i] = ut - a->sidecar_u_sum[i] * inv_uc;
                    }
                    __syncthreads();
                    if (tid == 0u) sc->trace_count = slot + 1u;
                }
            } else if (sc_mode == 2u && a->sidecar_weights != nullptr) {
                const McuSidecarWeights* sw = a->sidecar_weights;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                for (uint32_t i = tid; i < hidden; i += 256u) {
                    const float du = a->latent_stack_core[hidden + i] * inv_ns1 - a->sidecar_u_sum[i] * inv_uc;
                    p0 += du * sw->proj_w[0u * hidden + i];
                    p1 += du * sw->proj_w[1u * hidden + i];
                    p2 += du * sw->proj_w[2u * hidden + i];
                    p3 += du * sw->proj_w[3u * hidden + i];
                }
                const float t0 = mcu_meta_block_sum_256(p0, s_red, tid);
                const float t1 = mcu_meta_block_sum_256(p1, s_red, tid);
                const float t2 = mcu_meta_block_sum_256(p2, s_red, tid);
                const float t3 = mcu_meta_block_sum_256(p3, s_red, tid);
                if (tid == 0u) {
                    s_sc[16] = t0;
                    s_sc[17] = t1;
                    s_sc[18] = t2;
                    s_sc[19] = t3;
                }
                __syncthreads();
                if (tid < kMcuSidecarInDim) {
                    const float v = (s_sc[tid] - sw->in_mean[tid]) * sw->in_inv_std[tid];
                    s_sc[tid] = fminf(fmaxf(v, -6.0f), 6.0f);
                }
                __syncthreads();
                if (tid < kMcuSidecarHidDim) {
                    float acc = sw->b1[tid];
                    const float* row = sw->w1 + tid * kMcuSidecarInDim;
                    for (uint32_t j = 0u; j < kMcuSidecarInDim; ++j) {
                        acc += row[j] * s_sc[j];
                    }
                    s_sc[20u + tid] = acc * mcu_sidecar_sigmoid(acc);
                }
                __syncthreads();
                if (tid < kMcuSidecarOutDim) {
                    float acc = sw->b2[tid];
                    const float* row = sw->w2 + tid * kMcuSidecarHidDim;
                    for (uint32_t j = 0u; j < kMcuSidecarHidDim; ++j) {
                        acc += row[j] * s_sc[20u + j];
                    }
                    s_sc[52u + tid] = mcu_sidecar_sigmoid(acc);
                }
                __syncthreads();
                if (tid == 0u) {
                    const float pa = s_sc[52];
                    const float ps = s_sc[53];
                    const float pr = s_sc[54];
                    const float pb = s_sc[55];
                    sc->last_p_alpha = pa;
                    sc->last_p_stop = ps;
                    sc->last_p_rewind = pr;
                    sc->last_p_abstain = pb;
                    const float a_raw = sp->alpha_max * pa;
                    const float ema = (sp->alpha_ema > 0.0f && sp->alpha_ema <= 1.0f) ? sp->alpha_ema : 0.25f;
                    sc->alpha_cur = (sc->eval_count == 1u) ? a_raw : ((1.0f - ema) * sc->alpha_cur + ema * a_raw);
                    const float bud = fmaxf(1.0f, static_cast<float>(sp->budget_tokens > 0u ? sp->budget_tokens : 2048u));
                    const bool hard_stop =
                        (sp->hard_t_cap_ratio > 0.0f && (static_cast<float>(t_step) / bud) >= sp->hard_t_cap_ratio);
                    uint32_t act = 0u;
                    if (sp->enable_abstain != 0u && t_step >= sp->abstain_min_t && pb >= sp->th_abstain) {
                        act = kMcuMetaDecisionAbstainCap;
                    } else if (sp->enable_rewind != 0u && t_step >= sp->rewind_min_t && pr >= sp->th_rewind) {
                        act = kMcuMetaDecisionRewindBranch;
                    } else if (sp->enable_stop != 0u && ((t_step >= sp->stop_min_t && ps >= sp->th_stop) || hard_stop)) {
                        act = kMcuMetaDecisionStopToAnswer;
                    }
                    if (act != 0u) sc->pending_action = act;
                }
            } else if (sc_mode == 3u && a->sidecar_v5_weights != nullptr && a->sidecar_v5_hist != nullptr) {
                const McuSidecarV5Weights* sw5 = a->sidecar_v5_weights;
                if (tid == 0u) {
                    s_u32[9] = sc->v5_hist_pos;
                    s_u32[10] = (sc->v5_hist_len < kMcuSidecarV5ConvK) ? (sc->v5_hist_len + 1u) : kMcuSidecarV5ConvK;
                }
                if (tid < kMcuSidecarMetaDim) {
                    const float v = (s_sc[tid] - sw5->in_mean[tid]) * sw5->in_inv_std[tid];
                    s_sc[tid] = fminf(fmaxf(v, -6.0f), 6.0f);
                }
                __syncthreads();
                const uint32_t row = tid >> 2u;
                const uint32_t lane4 = tid & 3u;
                {
                    float acc = 0.0f;
                    const float* wrow = sw5->w_du + static_cast<size_t>(row) * hidden;
                    for (uint32_t i = lane4; i < hidden; i += 4u) {
                        const float du = a->latent_stack_core[hidden + i] * inv_ns1 - a->sidecar_u_sum[i] * inv_uc;
                        acc += du * wrow[i];
                    }
                    acc += __shfl_xor(acc, 1, 32);
                    acc += __shfl_xor(acc, 2, 32);
                    if (lane4 == 0u) s_sc[16u + row] = acc + sw5->b_du[row];
                }
                __syncthreads();
                mcu_sidecar_ln64_silu_256(s_sc + 16u, sw5->ln_du_g, sw5->ln_du_b, s_red, tid);
                {
                    float acc = 0.0f;
                    const float* wrow = sw5->w_in + static_cast<size_t>(row) * kMcuSidecarV5InDim;
                    for (uint32_t j = lane4; j < kMcuSidecarV5InDim; j += 4u) {
                        acc += s_sc[j] * wrow[j];
                    }
                    acc += __shfl_xor(acc, 1, 32);
                    acc += __shfl_xor(acc, 2, 32);
                    if (lane4 == 0u) s_sc[80u + row] = acc + sw5->b_in[row];
                }
                __syncthreads();
                mcu_sidecar_ln64_silu_256(s_sc + 80u, sw5->ln_in_g, sw5->ln_in_b, s_red, tid);
                const uint32_t hist_slot = s_u32[9];
                const uint32_t new_len = s_u32[10];
                if (tid < kMcuSidecarV5HidDim) {
                    a->sidecar_v5_hist[hist_slot * kMcuSidecarV5HidDim + tid] = s_sc[80u + tid];
                }
                __syncthreads();
                {
                    float acc = 0.0f;
                    for (uint32_t d = 0u; d < new_len; ++d) {
                        const uint32_t sl = (hist_slot + kMcuSidecarV5ConvK - d) % kMcuSidecarV5ConvK;
                        const float* hrow = a->sidecar_v5_hist + sl * kMcuSidecarV5HidDim;
                        const float* wrow = sw5->w_conv + (d * kMcuSidecarV5HidDim + row) * kMcuSidecarV5HidDim;
                        for (uint32_t j = lane4; j < kMcuSidecarV5HidDim; j += 4u) {
                            acc += hrow[j] * wrow[j];
                        }
                    }
                    acc += __shfl_xor(acc, 1, 32);
                    acc += __shfl_xor(acc, 2, 32);
                    if (lane4 == 0u) s_sc[16u + row] = acc + sw5->b_conv[row];
                }
                __syncthreads();
                mcu_sidecar_ln64_silu_256(s_sc + 16u, sw5->ln_conv_g, sw5->ln_conv_b, s_red, tid);
                if (tid < kMcuSidecarV5HidDim) {
                    s_sc[80u + tid] += s_sc[16u + tid];
                }
                __syncthreads();
                if (tid < kMcuSidecarV5OutDim) {
                    float acc = sw5->b_out[tid];
                    const float* wrow = sw5->w_out + tid * kMcuSidecarV5HidDim;
                    for (uint32_t j = 0u; j < kMcuSidecarV5HidDim; ++j) {
                        acc += s_sc[80u + j] * wrow[j];
                    }
                    s_sc[144u + tid] = mcu_sidecar_sigmoid(acc);
                }
                __syncthreads();
                if (tid == 0u) {
                    const float pa = s_sc[144];
                    const float ps = s_sc[145];
                    const float pr = s_sc[146];
                    const float pb = s_sc[147];
                    const float p_prm = s_sc[148];
                    sc->last_p_alpha = pa;
                    sc->last_p_stop = ps;
                    sc->last_p_rewind = pr;
                    sc->last_p_abstain = pb;
                    sc->last_p_prm = p_prm;
                    sc->v5_hist_pos = (hist_slot + 1u) % kMcuSidecarV5ConvK;
                    sc->v5_hist_len = new_len;
                    const float a_raw = sp->alpha_max * pa;
                    const float ema = (sp->alpha_ema > 0.0f && sp->alpha_ema <= 1.0f) ? sp->alpha_ema : 0.25f;
                    sc->alpha_cur = (sc->eval_count == 1u) ? a_raw : ((1.0f - ema) * sc->alpha_cur + ema * a_raw);
                    const float bud = fmaxf(1.0f, static_cast<float>(sp->budget_tokens > 0u ? sp->budget_tokens : 2048u));
                    const bool hard_stop =
                        (sp->hard_t_cap_ratio > 0.0f && (static_cast<float>(t_step) / bud) >= sp->hard_t_cap_ratio);
                    const bool prm_hit =
                        (sp->enable_prm_branch != 0u &&
                         t_step >= sp->prm_min_t &&
                         (sp->prm_max_t == 0u || t_step <= sp->prm_max_t) &&
                         p_prm >= sp->th_prm_branch);
                    uint32_t act = 0u;
                    if (sp->enable_abstain != 0u && t_step >= sp->abstain_min_t && pb >= sp->th_abstain) {
                        act = kMcuMetaDecisionAbstainCap;
                    } else if ((sp->enable_rewind != 0u && t_step >= sp->rewind_min_t && pr >= sp->th_rewind) || prm_hit) {
                        act = kMcuMetaDecisionRewindBranch;
                        if (prm_hit) sc->prm_branch_count += 1u;
                    } else if (sp->enable_stop != 0u && ((t_step >= sp->stop_min_t && ps >= sp->th_stop) || hard_stop)) {
                        act = kMcuMetaDecisionStopToAnswer;
                    }
                    if (act != 0u) sc->pending_action = act;
                }
            }
            __syncthreads();
        }
    }

    const float damp_beta = lp->damp_beta;
    if (cur_extra >= 1u && damp_beta > 0.0f && damp_beta < 1.0f) {
        const float one_m = 1.0f - damp_beta;
        for (uint32_t blk = 0u; blk < 2u; ++blk) {
            const uint32_t base = blk * hidden;
            float sq_orig = 0.0f;
            float sq_new = 0.0f;
            for (uint32_t i = tid; i < hidden; i += 256u) {
                const float bv = a->latent_bank[base + i];
                const float sv = a->latent_stack_core[base + i];
                const float y = one_m * bv + damp_beta * sv;
                sq_orig += sv * sv;
                sq_new += y * y;
            }
            const float tot_orig = mcu_meta_block_sum_256(sq_orig, s_red, tid);
            const float tot_new = mcu_meta_block_sum_256(sq_new, s_red, tid);
            const float scale =
                (tot_orig > 1e-12f && tot_new > 1e-12f) ? sqrtf(tot_orig / tot_new) : 1.0f;
            for (uint32_t i = tid; i < hidden; i += 256u) {
                const float bv = a->latent_bank[base + i];
                const float sv = a->latent_stack_core[base + i];
                a->latent_stack_core[base + i] = (one_m * bv + damp_beta * sv) * scale;
            }
            __threadfence();
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t want_loop = 0u;
        uint32_t want_cd = 0u;
        float use_alpha = lp->loop_cd_alpha;
        ls->last_cos = cos_p;
        ls->last_delta = rel_d;
        ls->last_probe = probe_score;
        if (cur_extra == 0u) {
            ls->total_tokens += 1u;
            ls->cos_sum += cos_p;
            ls->delta_sum += rel_d;
            if ((sc_mode == 2u || sc_mode == 3u) && sp->enable_alpha != 0u && in_think != 0u) {
                use_alpha = sc->alpha_cur;
                if (fabsf(use_alpha) > 1e-4f) want_cd = 1u;
            } else if (elig != 0u) {
                if (lp_mode == 1u) {
                    want_loop = (lp->max_extra_passes > 0u) ? 1u : 0u;
                    want_cd = (lp->loop_cd_alpha != 0.0f) ? 1u : 0u;
                } else if (lp_mode == 2u) {
                    const bool has_cos = (lp->start_cos_th > -1.5f);
                    const bool has_del = (lp->start_delta_th > 0.0f);
                    const bool has_h = (lp->start_h_th > 0.0f);
                    bool trig = (!has_cos && !has_del && !has_h);
                    if (has_cos && cos_p < lp->start_cos_th) trig = true;
                    if (has_del && rel_d > lp->start_delta_th) trig = true;
                    if (has_h && total_steps > 0u && st->last_h >= lp->start_h_th) trig = true;
                    if (lp->max_extra_passes > 0u) {
                        want_loop = trig ? 1u : 0u;
                    }
                    if (lp->loop_cd_alpha != 0.0f && trig) {
                        want_cd = 1u;
                    }
                } else if (lp_mode == 3u) {
                    const bool trig = (probe_score >= lp->probe_start_th);
                    if (lp->max_extra_passes > 0u) {
                        want_loop = trig ? 1u : 0u;
                    }
                    if (lp->loop_cd_alpha != 0.0f && trig) {
                        want_cd = 1u;
                    }
                }
                if (want_loop != 0u) {
                    ls->looped_tokens += 1u;
                }
            }
        } else {
            ls->extra_cos_sum += cos_p;
            ls->extra_delta_sum += rel_d;
            const bool stop_conv =
                (lp->stop_cos_th < 1.5f && cos_p >= lp->stop_cos_th) ||
                (lp->stop_delta_th > 0.0f && rel_d <= lp->stop_delta_th) ||
                (lp_mode == 3u && probe_score <= lp->probe_stop_th);
            const bool stop_div =
                (lp->diverge_ratio > 0.0f && ls->prev_delta > 1e-6f &&
                 rel_d > ls->prev_delta * lp->diverge_ratio);
            const bool stop_cap = (cur_extra >= lp->max_extra_passes);
            if (stop_conv) {
                want_loop = 0u;
                ls->stopped_by_converge += 1u;
            } else if (stop_div) {
                want_loop = 0u;
                ls->stopped_by_diverge += 1u;
            } else if (stop_cap) {
                want_loop = 0u;
                ls->stopped_by_cap += 1u;
            } else {
                want_loop = 1u;
            }
            if (want_loop == 0u && elig != 0u && lp->loop_cd_alpha != 0.0f) {
                want_cd = 1u;
            }
        }
        s_u32[3] = want_loop;
        s_u32[4] = want_cd;
        s_red[22] = use_alpha;
        if (want_loop != 0u) {
            ls->cur_extra = cur_extra + 1u;
            ls->total_extra_passes += 1u;
            ls->prev_delta = rel_d;
        } else {
            ls->cur_extra = 0u;
            ls->prev_delta = 0.0f;
        }
    }
    __syncthreads();
    const uint32_t want_loop = s_u32[3];
    const uint32_t want_cd = s_u32[4];

    if (want_loop == 0u && want_cd != 0u) {
        const float alpha = s_red[22];
        for (uint32_t blk = 0u; blk < 2u; ++blk) {
            const uint32_t base = blk * hidden;
            float sq_orig = 0.0f;
            float sq_new = 0.0f;
            for (uint32_t i = tid; i < hidden; i += 256u) {
                const float bv = a->latent_bank[base + i];
                const float sv = a->latent_stack_core[base + i];
                const float y = sv + alpha * (sv - bv);
                sq_orig += sv * sv;
                sq_new += y * y;
            }
            const float tot_orig = mcu_meta_block_sum_256(sq_orig, s_red, tid);
            const float tot_new = mcu_meta_block_sum_256(sq_new, s_red, tid);
            const float scale =
                (tot_orig > 1e-12f && tot_new > 1e-12f) ? sqrtf(tot_orig / tot_new) : 1.0f;
            for (uint32_t i = tid; i < hidden; i += 256u) {
                const float bv = a->latent_bank[base + i];
                const float sv = a->latent_stack_core[base + i];
                a->latent_stack_core[base + i] = (sv + alpha * (sv - bv)) * scale;
            }
            __threadfence();
            __syncthreads();
        }
        if (tid == 0u) {
            ls->cd_applied_tokens += 1u;
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        __scoped_atomic_store_n(a->latent_continue_flag, want_loop, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    __syncthreads();
}

__device__ __noinline__ void mcu_in_wgp_meta_guard(McuWgpMailbox* mb) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
    const McuMetaGuardArgs* a = mb->meta_guard_args;
    if (a == nullptr || a->policy == nullptr || a->state == nullptr) return;

    __shared__ float s_red[24];
    __shared__ uint32_t s_u32[16];
    __shared__ float s_sc[160];

    if (a->obs_mode == 3u) {
        mcu_in_wgp_latent_loop(a, s_red, s_u32, s_sc);
        return;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        if (a->conv_snap_req_flag != nullptr && a->obs_mode != 2u) {
            __scoped_atomic_store_n(a->conv_snap_req_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
        if (a->mid_rewind_req_flag != nullptr && a->obs_mode == 2u) {
            __scoped_atomic_store_n(a->mid_rewind_req_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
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
        s_u32[8] = 0u;
        s_u32[9] = 0u;
        s_u32[10] = 0u;
        s_u32[11] = 0u;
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
        float dot_rw = 0.0f;
        float dot_px = 0.0f;
        float nx = 0.0f;
        float np = 0.0f;
        const bool use_recov = (pol.recov_enabled != 0u && a->recov_probe_w != nullptr);
        for (uint32_t i = tid; i < hidden; i += 256u) {
            const float x = a->mid_v_cur[i];
            nx += x * x;
            if (a->mid_probe_w != nullptr) {
                dot_pw += x * a->mid_probe_w[i];
            }
            if (use_recov) {
                dot_rw += x * a->recov_probe_w[i];
            }
            if (a->mid_v_prev != nullptr) {
                const float p = a->mid_v_prev[i];
                dot_px += x * p;
                np += p * p;
            }
        }
        const float tot_pw = mcu_meta_block_sum_256(dot_pw, s_red, tid);
        const float tot_rw = mcu_meta_block_sum_256(dot_rw, s_red, tid);
        const float tot_px = mcu_meta_block_sum_256(dot_px, s_red, tid);
        const float tot_nx = mcu_meta_block_sum_256(nx, s_red, tid);
        const float tot_np = mcu_meta_block_sum_256(np, s_red, tid);
        const float inv_nx_all = (tot_nx > 1e-12f) ? rsqrtf(tot_nx) : 0.0f;
        if (a->mid_v40_sum != nullptr && inv_nx_all > 0.0f) {
            for (uint32_t i = tid; i < hidden; i += 256u) {
                a->mid_v40_sum[i] += a->mid_v_cur[i] * inv_nx_all;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            const float inv_nx = inv_nx_all;
            const float probe_score = (a->mid_probe_w != nullptr) ? (tot_pw * inv_nx + pol.mid_probe_bias) : 0.0f;
            const float recov_score = use_recov ? (tot_rw * inv_nx + pol.recov_probe_bias) : 0.0f;
            const float mid_cos = (tot_nx > 1e-12f && tot_np > 1e-12f) ? (tot_px * rsqrtf(tot_nx * tot_np)) : 1.0f;
            st->mid_probe_sum += probe_score;
            st->recov_probe_sum += recov_score;
            st->mid_probe_count += 1u;
            st->last_aux = probe_score;
            st->last_recov = recov_score;
            st->last_mid_cos = mid_cos;
            const float mean_p = st->mid_probe_sum / static_cast<float>(st->mid_probe_count);
            const float mean_r = st->recov_probe_sum / static_cast<float>(st->mid_probe_count);
            const bool bad_now =
                (st->decision == kMcuMetaDecisionContinue) &&
                (st->mid_probe_count >= pol.mid_min_t) &&
                (mean_p >= pol.mid_probe_th);
            const bool recov_now = use_recov && (mean_r >= pol.recov_probe_th);
            s_red[20] = probe_score;
            s_red[21] = mid_cos;
            s_u32[8] = 0u;
            if (bad_now && recov_now) {
                const uint32_t cur_pos = (a->control_dev != nullptr) ? a->control_dev[1] : 0u;
                const uint32_t cur_bstep = (a->steps_done_mut != nullptr) ? *a->steps_done_mut : 0u;
                if (mcu_meta_can_rewind_now(a, pol, st, cur_pos, cur_bstep)) {
                    s_u32[8] = 1u;
                    s_u32[9] = st->active_snap_slot;
                } else if (pol.stop_on_decision != 0u) {
                    const uint32_t dec = (pol.rewind_enabled == 0u)
                        ? kMcuMetaDecisionRewindBranch
                        : kMcuMetaDecisionMidProbeAbort;
                    st->decision = dec;
                    if (a->mid_continue_flag != nullptr) {
                        __scoped_atomic_store_n(a->mid_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    }
                    if (a->loop_continue_flag != nullptr) {
                        __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    }
                    if (a->meta_ring != nullptr && a->ring_cap > 0u) {
                        const uint32_t wpos = st->ring_write_pos;
                        const uint32_t rslot = wpos & (a->ring_cap - 1u);
                        McuMetaStateFrame fr;
                        fr.step = st->total_steps;
                        fr.token = s_u32[1];
                        fr.flags = kMcuMetaFrameFlagThinking |
                            ((dec == kMcuMetaDecisionRewindBranch)
                                ? kMcuMetaFrameFlagRewindBranch
                                : kMcuMetaFrameFlagMidAbort);
                        fr.decision = dec;
                        fr.entropy = st->last_h;
                        fr.margin = st->last_margin;
                        fr.h3cos = mid_cos;
                        fr.aux = probe_score;
                        a->meta_ring[rslot] = fr;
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
            } else if (bad_now && pol.stop_on_decision != 0u) {
                st->decision = kMcuMetaDecisionMidProbeAbort;
                if (a->mid_continue_flag != nullptr) {
                    __scoped_atomic_store_n(a->mid_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                if (a->loop_continue_flag != nullptr) {
                    __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                if (a->meta_ring != nullptr && a->ring_cap > 0u) {
                    const uint32_t wpos = st->ring_write_pos;
                    const uint32_t rslot = wpos & (a->ring_cap - 1u);
                    McuMetaStateFrame fr;
                    fr.step = st->total_steps;
                    fr.token = s_u32[1];
                    fr.flags = kMcuMetaFrameFlagThinking | kMcuMetaFrameFlagMidAbort;
                    fr.decision = kMcuMetaDecisionMidProbeAbort;
                    fr.entropy = st->last_h;
                    fr.margin = st->last_margin;
                    fr.h3cos = mid_cos;
                    fr.aux = probe_score;
                    a->meta_ring[rslot] = fr;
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
        if (s_u32[8] != 0u) {
            mcu_meta_exec_rewind_256(
                a, pol, st, s_u32[9], s_u32[1],
                st->last_h, st->last_margin, s_red[21], s_red[20], true, tid);
        }
        return;
    }

    if (s_u32[0] == 0u || s_u32[2] == 0u) {
        if (tid == 0u &&
            (a->loop_continue_flag == nullptr ||
             __scoped_atomic_load_n(a->loop_continue_flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u)) {
            if (a->latent_host_mirror != nullptr && a->latent_state != nullptr) {
                *a->latent_host_mirror = *a->latent_state;
            }
            if (a->sidecar_host_mirror != nullptr && a->sidecar_state != nullptr) {
                *a->sidecar_host_mirror = *a->sidecar_state;
            }
            __threadfence_system();
        }
        __syncthreads();
        return;
    }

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
            if (a->mid_v40_sum != nullptr) a->mid_v40_sum[i] = 0.0f;
        }
        __syncthreads();
        if (tid == 0u) {
            mcu_meta_reset_thinking_state(st);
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
            if (a->mid_v40_sum != nullptr) a->mid_v40_sum[i] = 0.0f;
        }
        __syncthreads();
        if (tid == 0u) {
            mcu_meta_reset_thinking_state(st);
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

    if (tid == 0u) {
        uint32_t do_save = 0u;
        uint32_t save_slot = 0u;
        uint32_t snap_flag = 0u;
        if (a->obs_mode == 1u && pol.rewind_enabled != 0u &&
            (pol.snap_interval > 0u || pol.anchor_step > 0u) &&
            a->snap_meta != nullptr && a->max_snapshots > 0u &&
            a->snap_h3_ring != nullptr && a->snap_h3_sum != nullptr && a->snap_tok_hist != nullptr &&
            a->last_pos_ptr != nullptr && a->last_input_token_ptr != nullptr) {
            const uint32_t step_pos = *a->last_pos_ptr;
            const uint32_t step_in = *a->last_input_token_ptr;
            bool is_revisit = false;
            if (st->snap_count > 0u && st->active_snap_slot < a->max_snapshots) {
                McuMetaSnapshotMeta& cur_sn = a->snap_meta[st->active_snap_slot];
                if (cur_sn.valid != 0u && cur_sn.pos == step_pos) {
                    is_revisit = true;
                    bool already = false;
                    for (uint32_t k = 0u; k < cur_sn.ban_count && k < kMcuMetaMaxBranchBan; ++k) {
                        if (cur_sn.ban_tokens[k] == obs_tok) {
                            already = true;
                            break;
                        }
                    }
                    if (!already && cur_sn.ban_count < kMcuMetaMaxBranchBan) {
                        cur_sn.ban_tokens[cur_sn.ban_count] = obs_tok;
                        cur_sn.ban_count += 1u;
                    }
                }
            }
            const bool hit_anchor = (pol.anchor_step > 0u && prev_t == pol.anchor_step);
            const bool hit_interval =
                (pol.snap_interval > 0u && (prev_t == 0u || (prev_t % pol.snap_interval) == 0u));
            if (!is_revisit && (hit_anchor || hit_interval)) {
                if (hit_anchor) {
                    save_slot = 0u;
                } else if (pol.anchor_step > 0u && a->max_snapshots > 1u) {
                    save_slot = 1u + (st->snap_count % (a->max_snapshots - 1u));
                } else {
                    save_slot = st->snap_count % a->max_snapshots;
                }
                McuMetaSnapshotMeta& sn = a->snap_meta[save_slot];
                sn.valid = 1u;
                sn.pos = step_pos;
                sn.input_token = step_in;
                sn.output_step_idx = burst_step - 1u;
                sn.ban_count = 1u;
                sn.pad0 = 0u;
                sn.rng_state = (a->rng_state_ptr != nullptr) ? *a->rng_state_ptr : 0ull;
                sn.ban_tokens[0] = obs_tok;
                for (uint32_t k = 1u; k < kMcuMetaMaxBranchBan; ++k) sn.ban_tokens[k] = 0u;
                sn.state = *st;
                if (hit_anchor || pol.anchor_step == 0u || a->snap_meta[0].valid == 0u) {
                    st->active_snap_slot = save_slot;
                }
                st->snap_count += 1u;
                if (a->conv_snap_mode_ptr != nullptr) *a->conv_snap_mode_ptr = 0u;
                if (a->conv_snap_slot_ptr != nullptr) *a->conv_snap_slot_ptr = save_slot;
                if (a->conv_snap_pos_ptr != nullptr) *a->conv_snap_pos_ptr = step_pos;
                if (a->conv_snap_req_flag != nullptr) {
                    __scoped_atomic_store_n(a->conv_snap_req_flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
                do_save = 1u;
                snap_flag = kMcuMetaFrameFlagSnapshot;
            }
        }
        s_u32[8] = do_save;
        s_u32[9] = save_slot;
        s_u32[10] = snap_flag;
    }
    __syncthreads();

    if (s_u32[8] != 0u) {
        const uint32_t save_slot = s_u32[9];
        const size_t ring_elems = static_cast<size_t>(kMcuMetaH3Win) * hidden;
        float* dst_ring = a->snap_h3_ring + static_cast<size_t>(save_slot) * ring_elems;
        for (size_t i = tid; i < ring_elems; i += 256u) {
            dst_ring[i] = a->h3_ring[i];
        }
        float* dst_sum = a->snap_h3_sum + static_cast<size_t>(save_slot) * hidden;
        for (uint32_t i = tid; i < hidden; i += 256u) {
            dst_sum[i] = a->h3_sum[i];
        }
        uint32_t* dst_hist = a->snap_tok_hist + static_cast<size_t>(save_slot) * kMcuMetaRepHist;
        for (uint32_t i = tid; i < kMcuMetaRepHist; i += 256u) {
            dst_hist[i] = a->tok_hist[i];
        }
        if (a->sidecar_u_sum != nullptr && a->snap_sidecar_u_sum != nullptr) {
            float* dst_u = a->snap_sidecar_u_sum + static_cast<size_t>(save_slot) * hidden;
            for (uint32_t i = tid; i < hidden; i += 256u) {
                dst_u[i] = a->sidecar_u_sum[i];
            }
        }
        if (a->sidecar_v5_hist != nullptr && a->snap_sidecar_v5_hist != nullptr) {
            constexpr uint32_t kV5HistElems = kMcuSidecarV5ConvK * kMcuSidecarV5HidDim;
            float* dst_vh = a->snap_sidecar_v5_hist + static_cast<size_t>(save_slot) * kV5HistElems;
            for (uint32_t i = tid; i < kV5HistElems; i += 256u) {
                dst_vh[i] = a->sidecar_v5_hist[i];
            }
        }
        if (tid == 0u && a->sidecar_state != nullptr && a->snap_sidecar_state != nullptr) {
            a->snap_sidecar_state[save_slot] = *a->sidecar_state;
        }
        __syncthreads();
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
        uint32_t trigger_rewind = 0u;
        uint32_t rewind_slot = 0u;
        if (next_t >= pol.s1_start && st->h3cos_count > 0u) {
            const float h_mean = st->h_sum / static_cast<float>(next_t);
            const float h3c_mean = st->h3cos_sum / static_cast<float>(st->h3cos_count);
            if (h_mean >= pol.s1_h_th && h3c_mean <= pol.s1_h3cos_th && ep_rate >= pol.s1_ep_th) {
                st->flagged = 1u;
            }
            if (st->flagged != 0u &&
                st->decision == kMcuMetaDecisionContinue &&
                (next_t >= pol.s1_t_cap || st->rep8_max >= pol.s1_rep_cap)) {
                const uint32_t cur_pos = (a->last_pos_ptr != nullptr)
                    ? *a->last_pos_ptr
                    : ((a->control_dev != nullptr) ? a->control_dev[1] : 0u);
                const uint32_t cur_bstep = (burst_step > 0u) ? (burst_step - 1u) : 0u;
                if (s_u32[8] == 0u && a->obs_mode == 1u &&
                    mcu_meta_can_rewind_now(a, pol, st, cur_pos, cur_bstep)) {
                    trigger_rewind = 1u;
                    rewind_slot = st->active_snap_slot;
                } else {
                    st->decision = kMcuMetaDecisionAbstainCap;
                }
            }
        }
        if (trigger_rewind == 0u && st->decision == kMcuMetaDecisionContinue &&
            a->sidecar_policy != nullptr && a->sidecar_state != nullptr &&
            a->sidecar_policy->enabled >= 2u && a->sidecar_state->pending_action != 0u) {
            const uint32_t pa = a->sidecar_state->pending_action;
            a->sidecar_state->pending_action = 0u;
            if (pa == kMcuMetaDecisionRewindBranch) {
                const uint32_t cur_pos = (a->last_pos_ptr != nullptr)
                    ? *a->last_pos_ptr
                    : ((a->control_dev != nullptr) ? a->control_dev[1] : 0u);
                const uint32_t cur_bstep = (burst_step > 0u) ? (burst_step - 1u) : 0u;
                if (s_u32[8] == 0u && a->obs_mode == 1u &&
                    mcu_meta_can_rewind_now(a, pol, st, cur_pos, cur_bstep)) {
                    trigger_rewind = 1u;
                    rewind_slot = st->active_snap_slot;
                } else if (a->sidecar_policy->enable_abstain != 0u &&
                           a->sidecar_state->last_p_abstain >= a->sidecar_policy->th_abstain) {
                    st->decision = kMcuMetaDecisionAbstainCap;
                }
            } else if (pa == kMcuMetaDecisionStopToAnswer) {
                st->decision = kMcuMetaDecisionStopToAnswer;
            } else if (pa == kMcuMetaDecisionAbstainCap) {
                st->decision = kMcuMetaDecisionAbstainCap;
            }
        }
        s_u32[11] = trigger_rewind;
        s_u32[12] = rewind_slot;
        if (trigger_rewind == 0u) {
            uint32_t fl = kMcuMetaFrameFlagThinking | s_u32[10];
            if (ep_hit != 0u) fl |= kMcuMetaFrameFlagEpHit;
            if (st->flagged != 0u) fl |= kMcuMetaFrameFlagFlagged;
            mcu_meta_commit_step(a, pol, st, obs_tok, fl, cur_h, cur_margin, cur_h3cos, st->last_aux);
        }
    }
    __syncthreads();

    if (s_u32[11] != 0u) {
        mcu_meta_exec_rewind_256(
            a, pol, st, s_u32[12], obs_tok,
            cur_h, cur_margin, cur_h3cos, st->last_aux, false, tid);
    }
}
