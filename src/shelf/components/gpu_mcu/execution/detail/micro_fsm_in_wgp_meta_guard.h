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
        __threadfence_system();
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}

__device__ __forceinline__ bool mcu_meta_can_rewind_now(
    const McuMetaGuardArgs* a,
    const McuMetaGuardPolicy& pol,
    const McuMetaGuardState* st,
    uint32_t cur_pos) {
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

__device__ __noinline__ void mcu_in_wgp_meta_guard(McuWgpMailbox* mb) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
    const McuMetaGuardArgs* a = mb->meta_guard_args;
    if (a == nullptr || a->policy == nullptr || a->state == nullptr) return;

    __shared__ float s_red[24];
    __shared__ uint32_t s_u32[16];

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
                if (mcu_meta_can_rewind_now(a, pol, st, cur_pos)) {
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
        if (a->obs_mode == 1u && pol.rewind_enabled != 0u && pol.snap_interval > 0u &&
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
            if (!is_revisit && (prev_t == 0u || (prev_t % pol.snap_interval) == 0u)) {
                save_slot = st->snap_count % a->max_snapshots;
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
                st->active_snap_slot = save_slot;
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
                if (s_u32[8] == 0u && a->obs_mode == 1u && mcu_meta_can_rewind_now(a, pol, st, cur_pos)) {
                    trigger_rewind = 1u;
                    rewind_slot = st->active_snap_slot;
                } else {
                    st->decision = kMcuMetaDecisionAbstainCap;
                }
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
