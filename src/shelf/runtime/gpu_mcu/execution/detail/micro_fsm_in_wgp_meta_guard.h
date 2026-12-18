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

__device__ __noinline__ void mcu_in_wgp_meta_guard(McuWgpMailbox* mb) {
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
    const McuMetaGuardArgs* a = mb->meta_guard_args;
    if (a == nullptr || a->policy == nullptr || a->state == nullptr) return;

    __shared__ float s_red[16];
    __shared__ uint32_t s_u32[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (tid == 0u) {
        s_u32[0] = a->policy->enabled;
        uint32_t obs_tok = 0u;
        uint32_t valid = 1u;
        if (a->obs_mode == 0u) {
            obs_tok = a->obs_token_ptr != nullptr ? *a->obs_token_ptr : 0u;
        } else {
            const uint32_t step = a->burst_steps_done != nullptr ? *a->burst_steps_done : 0u;
            if (step == 0u || a->burst_output_ring == nullptr) {
                valid = 0u;
            } else {
                obs_tok = a->burst_output_ring[step - 1u];
            }
        }
        s_u32[1] = obs_tok;
        s_u32[2] = valid;
        s_u32[3] = a->state->in_thinking;
        s_u32[4] = a->state->think_steps;
        s_u32[5] = a->state->h3_count;
        s_u32[6] = a->state->h3_ring_pos;
    }
    __syncthreads();

    if (s_u32[0] == 0u || s_u32[2] == 0u) return;

    const McuMetaGuardPolicy pol = *a->policy;
    McuMetaGuardState* st = a->state;
    const uint32_t obs_tok = s_u32[1];
    const uint32_t prev_in_thinking = s_u32[3];
    const uint32_t prev_t = s_u32[4];
    const uint32_t h3_count = s_u32[5];
    const uint32_t ring_pos = s_u32[6];
    const uint32_t hidden = a->hidden_dim;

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
            st->last_h = 0.0f;
            st->last_h3cos = 1.0f;
            st->last_ep_rate = 0.0f;
            st->total_steps += 1u;
            if (a->host_mirror != nullptr) *a->host_mirror = *st;
            __threadfence_system();
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        }
        __syncthreads();
        return;
    }

    if (prev_in_thinking == 0u) {
        if (tid == 0u) {
            st->total_steps += 1u;
            if (a->host_mirror != nullptr) *a->host_mirror = *st;
            __threadfence_system();
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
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
            st->total_steps += 1u;
            if (a->host_mirror != nullptr) *a->host_mirror = *st;
            if (a->obs_mode != 0u && a->loop_continue_flag != nullptr &&
                st->decision != kMcuMetaDecisionContinue) {
                __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
            __threadfence_system();
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        }
        __syncthreads();
        return;
    }

    const uint32_t nb = a->num_blocks;
    float bm = -INFINITY;
    for (uint32_t i = tid; i < nb; i += 256u) {
        const float mv = a->block_max_val[i];
        if (isfinite(mv) && mv > bm) bm = mv;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        const float om = __shfl_xor(bm, off, 32);
        if (isfinite(om) && (!isfinite(bm) || om > bm)) bm = om;
    }
    if (lane == 0u) s_red[warp] = bm;
    __syncthreads();
    if (tid == 0u) {
        float gmax = -INFINITY;
        for (uint32_t w = 0u; w < 8u; ++w) {
            if (isfinite(s_red[w]) && s_red[w] > gmax) gmax = s_red[w];
        }
        s_red[8] = gmax;
    }
    __syncthreads();
    const float gmax = s_red[8];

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
        const uint32_t bm_w = obs_tok >> 5u;
        const uint32_t bm_b = obs_tok & 31u;
        if (a->ep_bitmap != nullptr && bm_w < kMcuMetaBitmapWords &&
            ((a->ep_bitmap[bm_w] >> bm_b) & 1u) != 0u) {
            st->ep_count += 1u;
        }
        const uint32_t next_t = prev_t + 1u;
        st->think_steps = next_t;
        st->h_sum += cur_h;
        st->last_h = cur_h;
        st->last_h3cos = cur_h3cos;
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
        st->total_steps += 1u;
        if (a->host_mirror != nullptr) *a->host_mirror = *st;
        if (a->obs_mode != 0u && a->loop_continue_flag != nullptr &&
            st->decision != kMcuMetaDecisionContinue) {
            __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        }
        __threadfence_system();
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
    __syncthreads();
}
