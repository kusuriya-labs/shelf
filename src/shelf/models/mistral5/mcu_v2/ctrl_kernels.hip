#include <shelf/models/mistral5/mcu_v2/abi.h>
#include <shelf/kernels/optimized/sampling_rng.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::mistral5::mcu_v2 {

namespace {

__device__ __forceinline__ bool m5_is_finite_f32(float v) noexcept {
    const std::uint32_t bits = __float_as_uint(v);
    return (bits & 0x7f800000u) != 0x7f800000u;
}

__device__ __forceinline__ bool m5_peer_argmax_wins(
    float my_v, std::int32_t my_id,
    float peer_v, std::int32_t peer_id) noexcept {
    if (peer_id < 0) return false;
    if (my_id < 0) return true;
    return (peer_v > my_v) || (peer_v == my_v && peer_id < my_id);
}

__device__ __forceinline__ void m5_top2_insert(
    float val, std::int32_t id,
    float& v0, std::int32_t& i0,
    float& v1, std::int32_t& i1) noexcept {
    if (id < 0) return;
    if (i0 < 0 || (val > v0) || (val == v0 && id < i0)) {
        if (id != i0) {
            v1 = v0;
            i1 = i0;
        }
        v0 = val;
        i0 = id;
    } else if (id != i0 && (i1 < 0 || (val > v1) || (val == v1 && id < i1))) {
        v1 = val;
        i1 = id;
    }
}

__device__ __forceinline__ std::uint32_t m5_dcp_local_len(
    std::uint32_t global_len,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t page_size) noexcept {
    if (dcp_world <= 1u || global_len == 0u) return global_len;
    const std::uint32_t last_pos = global_len - 1u;
    const std::uint32_t global_page = last_pos / page_size;
    const std::uint32_t off = last_pos - global_page * page_size;
    const std::uint32_t full_cycles = global_page / dcp_world;
    const std::uint32_t rem_pages = global_page - full_cycles * dcp_world;
    if (dcp_rank < rem_pages) return (full_cycles + 1u) * page_size;
    if (dcp_rank == rem_pages) return full_cycles * page_size + off + 1u;
    return full_cycles * page_size;
}

__device__ __forceinline__ bool m5_should_early_stop_margin(
    std::uint32_t completed_drafts,
    std::uint32_t planned_k,
    float margin,
    const M5McuLoopState* ls) noexcept {
    if (ls->dyn_k_enabled == 0u || completed_drafts == 0u || completed_drafts >= planned_k) {
        return false;
    }
    if (!m5_is_finite_f32(margin)) return true;
    const float scaled_thresh =
        ls->dyn_k_margin_thresh * (1.0f + 0.50f * static_cast<float>(completed_drafts - 1u));
    return margin < scaled_thresh;
}

__device__ __forceinline__ std::uint32_t m5_compute_next_single_planned_k(
    const M5McuLoopState* ls,
    std::uint32_t rem_after,
    std::uint32_t seq_after) noexcept {
    if (rem_after <= 1u || seq_after + 1u >= ls->stop_seq_limit) return 0u;
    std::uint32_t cap = ls->max_draft_cap;
    const std::uint32_t by_rem = rem_after - 1u;
    const std::uint32_t by_seq = ls->stop_seq_limit - seq_after - 1u;
    if (by_rem < cap) cap = by_rem;
    if (by_seq < cap) cap = by_seq;
    if (ls->verify_budget_cap > 0u && ls->verify_budget_cap - 1u < cap) {
        cap = ls->verify_budget_cap - 1u;
    }
    if (cap > 3u) cap = 3u;
    if (cap == 0u) return 0u;
    if (ls->dyn_k_enabled == 0u) return cap;

    std::uint32_t desired = cap;
    const double min_any = static_cast<double>(ls->dyn_k_min_acc_any);
    const double min_full = static_cast<double>(ls->dyn_k_min_acc_full);
    if (ls->dyn_k_spec_rounds >= ls->dyn_k_min_rounds_k0 && ls->dyn_k_acc_ema < min_any) {
        desired = 0u;
    } else if (ls->dyn_k_spec_rounds >= ls->dyn_k_min_rounds_scale) {
        const double scaled_full = min_full * 0.625;
        const double low_k1 = min_any > scaled_full ? min_any : scaled_full;
        if (ls->dyn_k_acc_ema < low_k1) {
            desired = cap < 1u ? cap : 1u;
        } else if (ls->dyn_k_acc_ema < min_full && cap > 2u) {
            desired = 2u;
        }
    }
    return desired;
}

__device__ __forceinline__ std::uint32_t m5_sampling_key(float x) noexcept {
    const std::uint32_t bits = x == 0.0f ? 0u : __float_as_uint(x);
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}

__device__ __forceinline__ float m5_sampling_key_value(std::uint32_t key) noexcept {
    return __uint_as_float((key & 0x80000000u) ? key ^ 0x80000000u : ~key);
}

__device__ __forceinline__ double m5_sampling_weight(
    float value, float lmax, float temperature) noexcept {
    const double inv_temp = 1.0 / static_cast<double>(temperature);
    return exp(static_cast<double>(value - lmax) * inv_temp);
}

__device__ __forceinline__ void m5_populate_gumbel_row(
    M5GumbelDynParams* gp,
    std::uint32_t row,
    std::uint32_t lane,
    float lmax,
    std::uint32_t sample_depth) noexcept {
    gp->lmax[row] = lmax;
    gp->temperature[row] = gp->lane_temperature[lane];
    gp->min_delta[row] = gp->lane_min_delta[lane];
    gp->top_p[row] = gp->lane_top_p[lane];
    gp->min_p[row] = gp->lane_min_p[lane];
    gp->seed[row] = gp->lane_seed[lane];
    gp->sample_index[row] = gp->lane_base_sample_index[lane] + static_cast<std::uint64_t>(sample_depth);
}

__device__ __forceinline__ void m5_tp2_top2_merge_body(const M5Tp2Top2MergeArgs* a) {
    if (a == nullptr || a->loop_state == nullptr) {
        return;
    }
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t rows = a->rows <= kM5CtrlMaxRows ? a->rows : kM5CtrlMaxRows;
    const std::uint32_t mode = a->merge_mode;
    const bool use_p2p = (a->tp_size > 1u && a->self_aux != nullptr &&
                          a->peer_aux != nullptr && a->aux_epoch != nullptr);
    M5McuLoopState* ls = a->loop_state;

    __shared__ std::uint32_t s_epoch;
    __shared__ std::uint32_t s_slot;
    __shared__ std::uint32_t s_local_bad;
    __shared__ std::uint32_t s_wait_status;

    if (tid == 0u) {
        std::uint32_t ep = 1u;
        if (use_p2p) {
            ep = *a->aux_epoch + 1u;
            if (ep == 0u) ep = 1u;
            *a->aux_epoch = ep;
        }
        s_epoch = ep;
        s_slot = ep & (kM5CtrlAuxSlots - 1u);
        s_local_bad = 0u;
        s_wait_status = 0u;
    }
    __syncthreads();

    const std::uint32_t ep = s_epoch;
    const std::uint32_t slot = s_slot;
    M5FgCtrlAuxSlot* peer_slot = use_p2p ? &a->peer_aux->slots[slot] : nullptr;
    M5FgCtrlAuxSlot* self_slot = use_p2p ? &a->self_aux->slots[slot] : nullptr;

    float my_v0 = -3.402823466e+38f;
    std::int32_t my_id0 = -1;
    float my_v1 = -3.402823466e+38f;
    std::int32_t my_id1 = -1;

    if (tid < rows && mode != kM5MergeModeBarrierOnly) {
        if (mode == kM5MergeModeTop2Margin) {
            my_v0 = a->local_vals[tid * 2u + 0u];
            my_v1 = a->local_vals[tid * 2u + 1u];
            my_id0 = a->local_ids[tid * 2u + 0u];
            my_id1 = a->local_ids[tid * 2u + 1u];
            if (my_id0 >= 0 && !m5_is_finite_f32(my_v0)) {
                atomicOr(&s_local_bad, kM5CtrlVoteNanInfBit);
            }
        } else if (mode == kM5MergeModeMaxValidate) {
            my_v0 = a->local_vals[tid];
            my_id0 = a->local_ids[tid];  // status: -1 bad, 0 no_fin, 1 fin
            if (my_id0 < 0 || (my_id0 > 0 && !m5_is_finite_f32(my_v0))) {
                atomicOr(&s_local_bad, kM5CtrlVoteNanInfBit);
            }
        } else if (mode == kM5MergeModeBcastTokens) {
            if (a->self_rank == 0u) {
                my_v0 = a->local_vals != nullptr ? a->local_vals[tid] : 0.0f;
                my_id0 = a->local_ids != nullptr ? a->local_ids[tid] : -1;
                if (my_id0 < 0) {
                    atomicOr(&s_local_bad, kM5CtrlVoteNanInfBit);
                }
            }
        } else {
            my_v0 = a->local_vals[tid];
            my_id0 = a->local_ids[tid];
            if (my_id0 >= 0 && !m5_is_finite_f32(my_v0)) {
                atomicOr(&s_local_bad, kM5CtrlVoteNanInfBit);
            }
        }
        if (use_p2p) {
            __scoped_atomic_store_n(&peer_slot->val0[tid], my_v0, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            __scoped_atomic_store_n(&peer_slot->id0[tid], my_id0, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            if (mode == kM5MergeModeTop2Margin) {
                __scoped_atomic_store_n(&peer_slot->val1[tid], my_v1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
                __scoped_atomic_store_n(&peer_slot->id1[tid], my_id1, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t vflags = s_local_bad;
        if (ls->stop_reason == static_cast<std::uint32_t>(M5StopReason::NanInf)) {
            vflags |= kM5CtrlVoteNanInfBit;
        }
        if (a->abort_device != nullptr &&
            __scoped_atomic_load_n(&a->abort_device->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
            vflags |= kM5CtrlVoteAbortBit;
        }
        std::uint32_t status = 0u;
        if (use_p2p) {
            __scoped_atomic_store_n(&peer_slot->rows, rows, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            __scoped_atomic_store_n(&peer_slot->vote_flags, vflags, __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
#if defined(__GFX12__)
            asm volatile("s_wait_storecnt 0" ::: "memory");
#endif
            __scoped_atomic_store_n(&peer_slot->epoch_seq, ep, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);

            const std::uint64_t t0 = wall_clock64();
            const std::uint64_t t_lim = a->dev_timeout_ticks != 0u ? a->dev_timeout_ticks : 1000000000ull;
            const std::uint32_t p_lim = a->max_polls != 0u ? a->max_polls : 50000000u;
            for (std::uint32_t p = 0u; p < p_lim; ++p) {
                const std::uint32_t seen = __scoped_atomic_load_n(
                    &self_slot->epoch_seq, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
                if (static_cast<std::int32_t>(seen - ep) >= 0) {
                    status = 0u;
                    break;
                }
                if ((p & 63u) == 0u) {
                    if (a->abort_device != nullptr &&
                        __scoped_atomic_load_n(&a->abort_device->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
                        status = static_cast<std::uint32_t>(M5StopReason::Abort);
                        break;
                    }
                    if ((wall_clock64() - t0) >= t_lim) {
                        status = static_cast<std::uint32_t>(M5StopReason::Timeout);
                        if (a->abort_device != nullptr) {
                            __scoped_atomic_store_n(&a->abort_device->flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
                        }
                        break;
                    }
                }
                __builtin_amdgcn_s_sleep(1);
                if (p + 1u == p_lim) {
                    status = static_cast<std::uint32_t>(M5StopReason::Timeout);
                    if (a->abort_device != nullptr) {
                        __scoped_atomic_store_n(&a->abort_device->flag, 1u, __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
                    }
                }
            }
            if (status == 0u) {
                const std::uint32_t pflags = __scoped_atomic_load_n(
                    &self_slot->vote_flags, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
                if (((vflags | pflags) & kM5CtrlVoteAbortBit) != 0u) {
                    status = static_cast<std::uint32_t>(M5StopReason::Abort);
                } else if (((vflags | pflags) & kM5CtrlVoteNanInfBit) != 0u) {
                    status = static_cast<std::uint32_t>(M5StopReason::NanInf);
                }
            }
        } else {
            if ((vflags & kM5CtrlVoteAbortBit) != 0u) {
                status = static_cast<std::uint32_t>(M5StopReason::Abort);
            } else if ((vflags & kM5CtrlVoteNanInfBit) != 0u) {
                status = static_cast<std::uint32_t>(M5StopReason::NanInf);
            }
        }
        s_wait_status = status;
        if (status != 0u) {
            ls->stop_reason = status;
        }
    }
    __syncthreads();

    if (s_wait_status != 0u || tid >= rows || mode == kM5MergeModeBarrierOnly) {
        return;
    }

    const std::uint32_t rpl = a->rows_per_lane != 0u ? a->rows_per_lane : 1u;
    const std::uint32_t lane = tid / rpl;
    const std::uint32_t sub = tid - lane * rpl;
    const std::uint32_t eff_depth = rpl > 1u ? sub : a->sample_depth;

    if (mode == kM5MergeModeTop2Margin) {
        float gv0 = -3.402823466e+38f;
        std::int32_t gi0 = -1;
        float gv1 = -3.402823466e+38f;
        std::int32_t gi1 = -1;
        m5_top2_insert(my_v0, my_id0, gv0, gi0, gv1, gi1);
        m5_top2_insert(my_v1, my_id1, gv0, gi0, gv1, gi1);
        if (use_p2p) {
            const float pv0 = __scoped_atomic_load_n(&self_slot->val0[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const std::int32_t pi0 = __scoped_atomic_load_n(&self_slot->id0[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const float pv1 = __scoped_atomic_load_n(&self_slot->val1[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const std::int32_t pi1 = __scoped_atomic_load_n(&self_slot->id1[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            m5_top2_insert(pv0, pi0, gv0, gi0, gv1, gi1);
            m5_top2_insert(pv1, pi1, gv0, gi0, gv1, gi1);
        }
        if (gi0 < 0 || !m5_is_finite_f32(gv0)) {
            atomicMax(&ls->stop_reason, static_cast<std::uint32_t>(M5StopReason::NanInf));
        } else {
            ls->step_vals[tid] = gv0;
            ls->step_tokens[tid] = gi0;
            ls->step_margins[tid] = (gi1 >= 0 && m5_is_finite_f32(gv1)) ? (gv0 - gv1) : 0.0f;
            if (a->gumbel_params != nullptr) {
                m5_populate_gumbel_row(a->gumbel_params, tid, lane, gv0, eff_depth);
            }
        }
    } else if (mode == kM5MergeModeMaxValidate) {
        bool any_fin = (my_id0 > 0);
        float gmax = any_fin ? my_v0 : -3.402823466e+38f;
        if (use_p2p) {
            const float pv = __scoped_atomic_load_n(&self_slot->val0[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const std::int32_t pst = __scoped_atomic_load_n(&self_slot->id0[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            if (pst > 0 && (!any_fin || pv > gmax)) {
                gmax = pv;
                any_fin = true;
            }
        }
        if (!any_fin || !m5_is_finite_f32(gmax)) {
            atomicMax(&ls->stop_reason, static_cast<std::uint32_t>(M5StopReason::NanInf));
        } else if (a->gumbel_params != nullptr) {
            m5_populate_gumbel_row(a->gumbel_params, tid, lane, gmax, eff_depth);
        }
    } else if (mode == kM5MergeModeBcastTokens) {
        if (a->self_rank == 0u || !use_p2p) {
            ls->step_vals[tid] = my_v0;
            ls->step_tokens[tid] = my_id0;
        } else {
            ls->step_vals[tid] = __scoped_atomic_load_n(&self_slot->val0[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            ls->step_tokens[tid] = __scoped_atomic_load_n(&self_slot->id0[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
        }
    } else {
        float best_v = my_v0;
        std::int32_t best_id = my_id0;
        if (use_p2p) {
            const float peer_v = __scoped_atomic_load_n(
                &self_slot->val0[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            const std::int32_t peer_id = __scoped_atomic_load_n(
                &self_slot->id0[tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_SYSTEM);
            if (m5_peer_argmax_wins(best_v, best_id, peer_v, peer_id)) {
                best_v = peer_v;
                best_id = peer_id;
            }
        }
        if (best_id < 0 || !m5_is_finite_f32(best_v)) {
            atomicMax(&ls->stop_reason, static_cast<std::uint32_t>(M5StopReason::NanInf));
        } else {
            ls->step_vals[tid] = best_v;
            ls->step_tokens[tid] = best_id;
        }
    }
}

__device__ __forceinline__ void m5_ar_step_advance_body(const M5ArStepAdvanceArgs* a) {
    if (a == nullptr || a->loop_state == nullptr || a->host_out == nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
        ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
#endif
        return;
    }
    const std::uint32_t tid = threadIdx.x;
    M5McuLoopState* ls = a->loop_state;
    const std::uint32_t lanes = ls->num_lanes <= kM5CtrlMaxLanes ? ls->num_lanes : kM5CtrlMaxLanes;

    __shared__ std::uint32_t s_stop_reason;
    __shared__ std::uint32_t s_step_idx;
    __shared__ std::uint32_t s_continue;

    if (tid == 0u) {
        std::uint32_t sr = ls->stop_reason;
        if (sr == 0u && a->abort_device != nullptr &&
            __scoped_atomic_load_n(&a->abort_device->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
            sr = static_cast<std::uint32_t>(M5StopReason::Abort);
        }
        s_stop_reason = sr;
        s_step_idx = ls->steps_completed;
        s_continue = 0u;
    }
    __syncthreads();

    const std::uint32_t step_idx = s_step_idx;
    std::int32_t tok = -1;
    if (s_stop_reason == 0u && tid < lanes) {
        if (ls->tp_size <= 1u) {
            const float lv = a->local_vals != nullptr ? a->local_vals[tid] : 0.0f;
            const std::int32_t lid = a->local_ids != nullptr ? a->local_ids[tid] : -1;
            if (lid < 0 || !m5_is_finite_f32(lv)) {
                atomicMax(&s_stop_reason, static_cast<std::uint32_t>(M5StopReason::NanInf));
            } else {
                tok = lid;
                ls->step_vals[tid] = lv;
                ls->step_tokens[tid] = lid;
            }
        } else {
            tok = ls->step_tokens[tid];
        }
    }
    __syncthreads();

    if (s_stop_reason == 0u && tid < lanes && step_idx < kM5ArMaxBurstSteps) {
        ls->emitted_ring[step_idx * kM5CtrlMaxLanes + tid] = tok;
        const bool ignore_eos = ((ls->ignore_eos_mask >> tid) & 1u) != 0u;
        if (!ignore_eos && tok == ls->eos_token_id) {
            atomicMax(&s_stop_reason, static_cast<std::uint32_t>(M5StopReason::Eos));
        }
    }
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t new_steps = step_idx;
        if (s_stop_reason == 0u || s_stop_reason == static_cast<std::uint32_t>(M5StopReason::Eos)) {
            new_steps = step_idx + 1u;
            ls->steps_completed = new_steps;
        }
        const std::uint32_t max_b = ls->max_burst_steps <= kM5ArMaxBurstSteps
            ? ls->max_burst_steps : kM5ArMaxBurstSteps;
        if (s_stop_reason == 0u && new_steps < max_b) {
            s_continue = 1u;
        } else {
            if (s_stop_reason == 0u) {
                s_stop_reason = static_cast<std::uint32_t>(M5StopReason::MaxSteps);
            }
            ls->stop_reason = s_stop_reason;
            s_continue = 0u;
        }
    }
    __syncthreads();

    if (s_continue != 0u) {
        if (a->gumbel_params != nullptr && tid < lanes) {
            a->gumbel_params->lane_base_sample_index[tid] += 1ull;
            a->gumbel_params->sample_index[tid] = a->gumbel_params->lane_base_sample_index[tid];
        }
        if (ls->single_slot_mode != 0u) {
            if (tid == 0u && a->step_desc != nullptr) {
                a->step_desc->token_ids[0] = ls->step_tokens[0];
                a->step_desc->base_pos += 1u;
                a->step_desc->seq_len += 1u;
                a->step_desc->dcp_owned_tokens = m5_dcp_local_len(
                    a->step_desc->seq_len, ls->dcp_rank, ls->dcp_world, ls->dcp_page_size);
                a->step_desc->dsa_need_topk = (ls->dcp_world <= 1u || a->step_desc->seq_len > ls->dsa_topk) ? 1u : 0u;
            }
        } else if (a->batch_desc != nullptr) {
            if (tid < lanes) {
                a->batch_desc->token_ids[tid] = ls->step_tokens[tid];
                a->batch_desc->row_pos[tid] += 1u;
            }
            if (tid == 0u) {
                a->batch_desc->max_row_pos += 1u;
                a->batch_desc->max_local_len = m5_dcp_local_len(
                    a->batch_desc->max_row_pos + 1u, ls->dcp_rank, ls->dcp_world, ls->dcp_page_size);
            }
        }
    } else {
        const std::uint32_t total_steps = ls->steps_completed <= kM5ArMaxBurstSteps
            ? ls->steps_completed : kM5ArMaxBurstSteps;
        const std::uint32_t total_elems = total_steps * kM5CtrlMaxLanes;
        for (std::uint32_t idx = tid; idx < total_elems; idx += blockDim.x) {
            a->host_out->emitted[idx] = ls->emitted_ring[idx];
        }
        __syncthreads();
        if (tid == 0u) {
            a->host_out->num_lanes = lanes;
            a->host_out->stop_reason = s_stop_reason;
            a->host_out->steps_completed = total_steps;
            a->host_out->mtp_mode = 0u;
#if defined(__GFX12__)
            asm volatile("s_wait_storecnt 0" ::: "memory");
#endif
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        }
    }
    __syncthreads();

    if (tid == 0u) {
        __scoped_atomic_store_n(&ls->continue_flag, s_continue, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
#endif
}

__device__ __forceinline__ void m5_gumbel_sample_dyn_stage1_body(const M5GumbelSampleDynArgs* a) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_id[8];

    const std::uint32_t chunk = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t local_vocab = a->local_vocab;
    const std::uint32_t vocab_offset = a->vocab_offset;
    const std::uint32_t chunks = a->chunks;
    const std::uint32_t per = (local_vocab + chunks - 1u) / chunks;
    const std::uint32_t start = chunk * per;
    const std::uint32_t end = (start + per < local_vocab) ? (start + per) : local_vocab;
    const float* row_ptr = a->logits + static_cast<std::size_t>(row) * local_vocab;

    const M5GumbelDynParams* p = a->params;
    const float lmax = p->lmax[row];
    const float temp = p->temperature[row];
    const float min_delta = p->min_delta[row];
    const std::uint64_t seed = p->seed[row];
    const std::uint64_t sidx = p->sample_index[row];

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;

    if (temp <= 0.0f) {
        for (std::uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
            const float v = row_ptr[i];
            if (!m5_is_finite_f32(v)) continue;
            const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
            if (m5_peer_argmax_wins(best_v, best_i, v, gi)) {
                best_v = v;
                best_i = gi;
            }
        }
    } else {
        const float inv_temp = 1.0f / temp;
        for (std::uint32_t i = start + threadIdx.x; i < end; i += blockDim.x) {
            const float v = row_ptr[i];
            if (!m5_is_finite_f32(v)) continue;
            if (v - lmax < min_delta) continue;
            const std::uint32_t g_u = vocab_offset + i;
            const std::int32_t gi = static_cast<std::int32_t>(g_u);
            const float u = ::shelf::kernel::sampling_uniform(
                seed, sidx, 0u, static_cast<std::uint64_t>(g_u));
            const float score = ((v - lmax) * inv_temp) + ::shelf::kernel::sampling_gumbel(u);
            if (m5_peer_argmax_wins(best_v, best_i, score, gi)) {
                best_v = score;
                best_i = gi;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (m5_peer_argmax_wins(best_v, best_i, ov, oi)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0u) {
        best_v = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
        best_i = (lane < 8u) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (m5_peer_argmax_wins(best_v, best_i, ov, oi)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            const std::size_t idx = static_cast<std::size_t>(row) * chunks + chunk;
            a->part_vals[idx] = best_v;
            a->part_ids[idx] = best_i;
        }
    }
}

__device__ __forceinline__ void m5_gumbel_sample_dyn_stage2_body(const M5GumbelSampleDynArgs* a) {
    __shared__ float s_val[2];
    __shared__ std::int32_t s_id[2];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t chunks = a->chunks;

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;
    if (tid < chunks) {
        const std::size_t idx = static_cast<std::size_t>(row) * chunks + tid;
        best_v = a->part_vals[idx];
        best_i = a->part_ids[idx];
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (m5_peer_argmax_wins(best_v, best_i, ov, oi)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (tid == 0u) {
        best_v = s_val[0];
        best_i = s_id[0];
        if (m5_peer_argmax_wins(best_v, best_i, s_val[1], s_id[1])) {
            best_v = s_val[1];
            best_i = s_id[1];
        }
        a->out_vals[row] = best_v;
        a->out_ids[row] = best_i;
    }
}

__device__ __forceinline__ void m5_gumbel_sample_dyn_1stage_body(const M5GumbelSampleDynArgs* a) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_id[8];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t local_vocab = a->local_vocab;
    const std::uint32_t vocab_offset = a->vocab_offset;
    const float* row_ptr = a->logits + static_cast<std::size_t>(row) * local_vocab;

    const M5GumbelDynParams* p = a->params;
    const float lmax = p->lmax[row];
    const float temp = p->temperature[row];
    const float min_delta = p->min_delta[row];
    const std::uint64_t seed = p->seed[row];
    const std::uint64_t sidx = p->sample_index[row];

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;

    if (temp <= 0.0f) {
        for (std::uint32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
            const float v = row_ptr[i];
            if (!m5_is_finite_f32(v)) continue;
            const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
            if (m5_peer_argmax_wins(best_v, best_i, v, gi)) {
                best_v = v;
                best_i = gi;
            }
        }
    } else {
        for (std::uint32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
            const float v = row_ptr[i];
            if (!m5_is_finite_f32(v)) continue;
            if (v - lmax < min_delta) continue;
            const std::uint32_t g_u = vocab_offset + i;
            const std::int32_t gi = static_cast<std::int32_t>(g_u);
            const float u = ::shelf::kernel::sampling_uniform(
                seed, sidx, 0u, static_cast<std::uint64_t>(g_u));
            const float score = ((v - lmax) / temp) + ::shelf::kernel::sampling_gumbel(u);
            if (m5_peer_argmax_wins(best_v, best_i, score, gi)) {
                best_v = score;
                best_i = gi;
            }
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (m5_peer_argmax_wins(best_v, best_i, ov, oi)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0u) {
        best_v = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
        best_i = (lane < 8u) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (m5_peer_argmax_wins(best_v, best_i, ov, oi)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            a->out_vals[row] = best_v;
            a->out_ids[row] = best_i;
        }
    }
}

__device__ __forceinline__ void m5_top_p_sample_dyn_body(const M5TopPSampleDynArgs* a) {
    __shared__ double s_mass[8][256];
    __shared__ std::uint32_t s_count[256];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_id_prefix;
    __shared__ std::uint32_t s_needed;
    __shared__ double s_remaining;
    __shared__ std::uint32_t s_bad;
    __shared__ float s_val[8];
    __shared__ std::int32_t s_id[8];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t vocab_size = a->vocab_size;
    const float* row_ptr = a->full_logits + static_cast<std::size_t>(row) * vocab_size;
    const float lmax = a->row_max[row];
    const std::int32_t rstat = a->row_status[row];
    const std::int32_t first_id = a->first_ids[row];
    const M5GumbelDynParams* p = a->params;
    const float temperature = p->lane_temperature[row];
    const float top_p = p->lane_top_p[row];
    const float min_p = p->lane_min_p[row];
    const std::uint64_t seed = p->lane_seed[row];
    const std::uint64_t sidx = p->lane_base_sample_index[row];
    __syncthreads();

    if (tid == 0u) {
        a->out_vals[row] = -3.402823466e+38f;
        a->out_ids[row] = -1;
        s_prefix = 0u;
        s_id_prefix = 0u;
        s_needed = 0u;
        s_remaining = 0.0;
        s_bad = (rstat <= 0 || !m5_is_finite_f32(lmax) || first_id < 0) ? 1u : 0u;
        if (s_bad != 0u && a->loop_state != nullptr) {
            atomicMax(&a->loop_state->stop_reason, static_cast<std::uint32_t>(M5StopReason::NanInf));
        }
    }
    __syncthreads();
    if (s_bad != 0u) return;

    for (std::uint32_t pass = 0u; pass < 4u; ++pass) {
        const std::uint32_t shift = 24u - pass * 8u;
        const std::uint32_t mask = pass == 0u ? 0u : (0xffffffffu << (32u - pass * 8u));
        for (unsigned w = 0u; w < 8u; ++w) s_mass[w][tid] = 0.0;
        __syncthreads();
        const unsigned wave = tid >> 5u;
        const unsigned lane = tid & 31u;
        for (unsigned base = wave * 32u; base < vocab_size; base += 256u) {
            const unsigned v = base + lane;
            const float value = v < vocab_size ? row_ptr[v] : 0.0f;
            const unsigned key = m5_sampling_key(value);
            const bool active = v < vocab_size && m5_is_finite_f32(value) && (key & mask) == s_prefix;
            const unsigned digit = (key >> shift) & 255u;
            const double weight = active ? m5_sampling_weight(value, lmax, temperature) : 0.0;
            unsigned pending = static_cast<unsigned>(__ballot(active));
            for (unsigned group = 0u; group < 32u && pending; ++group) {
                const unsigned bucket = __shfl(digit, __ffs(pending) - 1, 32);
                const bool match = digit == bucket;
                pending &= ~static_cast<unsigned>(__ballot(match));
                double mass = match ? weight : 0.0;
                for (int off = 16; off > 0; off >>= 1) mass += __shfl_down(mass, off, 32);
                if (lane == 0u) s_mass[wave][bucket] += mass;
            }
        }
        __syncthreads();
        double total = s_mass[0][tid];
        for (unsigned w = 1u; w < 8u; ++w) total += s_mass[w][tid];
        s_mass[0][tid] = total;
        __syncthreads();
        if (pass == 0u && tid == 0u) {
            double z = 0.0;
            for (std::uint32_t d = 0u; d < 256u; ++d) z += s_mass[0][d];
            s_remaining = static_cast<double>(top_p) * z;
        }
        __syncthreads();
        if (tid == 0u) {
            double acc = 0.0;
            double before = 0.0;
            int selected = -1;
            for (int d = 255; d >= 0; --d) {
                const double mass = s_mass[0][d];
                if (!(mass > 0.0)) continue;
                selected = d;
                before = acc;
                acc += mass;
                if (acc >= s_remaining) break;
            }
            if (selected < 0) {
                s_bad = 1u;
            } else {
                s_prefix |= static_cast<std::uint32_t>(selected) << shift;
                s_remaining -= before;
            }
        }
        __syncthreads();
        if (s_bad != 0u) return;
    }

    if (tid == 0u) s_needed = 0u;
    __syncthreads();
    for (std::uint32_t v = tid; v < vocab_size; v += blockDim.x) {
        const float value = row_ptr[v];
        if (m5_is_finite_f32(value) && m5_sampling_key(value) == s_prefix) {
            atomicAdd(&s_needed, 1u);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        const std::uint32_t equal_count = s_needed;
        const float cutoff = m5_sampling_key_value(s_prefix);
        const double weight = m5_sampling_weight(cutoff, lmax, temperature);
        std::uint32_t needed = 1u;
        if (equal_count == 0u) {
            s_bad = 1u;
        } else if (s_remaining > 0.0 && weight > 0.0) {
            const double raw = ceil(s_remaining / weight);
            needed = raw <= 1.0 ? 1u : (raw >= static_cast<double>(equal_count)
                ? equal_count : static_cast<std::uint32_t>(raw));
        } else if (s_remaining > 0.0) {
            needed = equal_count;
        }
        s_needed = needed;
        s_id_prefix = 0u;
    }
    __syncthreads();
    if (s_bad != 0u) return;

    for (std::uint32_t pass = 0u; pass < 4u; ++pass) {
        const std::uint32_t shift = 24u - pass * 8u;
        const std::uint32_t mask = pass == 0u ? 0u : (0xffffffffu << (32u - pass * 8u));
        s_count[tid] = 0u;
        __syncthreads();
        for (std::uint32_t v = tid; v < vocab_size; v += blockDim.x) {
            const float value = row_ptr[v];
            if (!m5_is_finite_f32(value) || m5_sampling_key(value) != s_prefix) continue;
            if ((v & mask) != s_id_prefix) continue;
            const std::uint32_t digit = (v >> shift) & 255u;
            atomicAdd(&s_count[digit], 1u);
        }
        __syncthreads();
        if (tid == 0u) {
            std::uint32_t acc = 0u;
            int selected = -1;
            for (std::uint32_t d = 0u; d < 256u; ++d) {
                if (s_count[d] == 0u) continue;
                if (acc + s_count[d] >= s_needed) {
                    selected = static_cast<int>(d);
                    break;
                }
                acc += s_count[d];
            }
            if (selected < 0) {
                s_bad = 1u;
            } else {
                s_id_prefix |= static_cast<std::uint32_t>(selected) << shift;
                s_needed -= acc;
            }
        }
        __syncthreads();
        if (s_bad != 0u) return;
    }

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = -1;
    for (std::uint32_t v = tid; v < vocab_size; v += blockDim.x) {
        const float value = row_ptr[v];
        if (!m5_is_finite_f32(value)) continue;
        const std::uint32_t key = m5_sampling_key(value);
        const bool in_top_p = static_cast<std::int32_t>(v) == first_id ||
            key > s_prefix || (key == s_prefix && v <= s_id_prefix);
        if (!in_top_p) continue;
        const double weight = m5_sampling_weight(value, lmax, temperature);
        if (static_cast<std::int32_t>(v) != first_id && min_p > 0.0f &&
            static_cast<float>(weight) < min_p) continue;
        const float u = ::shelf::kernel::sampling_uniform(
            seed, sidx, 0u, static_cast<std::uint64_t>(v));
        const float score = ((value - lmax) / temperature) +
            ::shelf::kernel::sampling_gumbel(u);
        if (m5_peer_argmax_wins(best_v, best_i, score, static_cast<std::int32_t>(v))) {
            best_v = score;
            best_i = static_cast<std::int32_t>(v);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (m5_peer_argmax_wins(best_v, best_i, ov, oi)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0u) {
        best_v = lane < 8u ? s_val[lane] : -3.402823466e+38f;
        best_i = lane < 8u ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (m5_peer_argmax_wins(best_v, best_i, ov, oi)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            a->out_vals[row] = best_v;
            a->out_ids[row] = best_i;
        }
    }
}

__device__ __forceinline__ void m5_gdp_commit_all_layers_body(const M5GdpCommitAllArgs* a) {
    if (a == nullptr || a->table == nullptr || a->loop_state == nullptr) return;
    if (a->loop_state->need_gdp_rollback == 0u) return;
    const M5GdpCommitTable* t = a->table;
    const std::uint32_t snap = a->loop_state->gdp_snap_idx;
    if (snap >= kGdpSnapshotSlots) return;
    const std::uint32_t nl = t->num_layers <= kM5MaxGdpLayers ? t->num_layers : kM5MaxGdpLayers;
    const std::uint64_t gtid = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t gstride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;

    for (std::uint32_t gi = 0u; gi < nl; ++gi) {
        const float* s_src = t->ssm_snaps[gi] + static_cast<std::uint64_t>(snap) * t->ssm_elems;
        float* s_dst = t->ssm_states[gi];
        for (std::uint64_t i = gtid; i < t->ssm_elems; i += gstride) {
            s_dst[i] = s_src[i];
        }
        const bf16_t* q_src = t->q_snaps[gi] + static_cast<std::uint64_t>(snap) * t->q_elems;
        bf16_t* q_dst = t->q_states[gi];
        for (std::uint64_t i = gtid; i < t->q_elems; i += gstride) {
            q_dst[i] = q_src[i];
        }
        const bf16_t* k_src = t->k_snaps[gi] + static_cast<std::uint64_t>(snap) * t->k_elems;
        bf16_t* k_dst = t->k_states[gi];
        for (std::uint64_t i = gtid; i < t->k_elems; i += gstride) {
            k_dst[i] = k_src[i];
        }
        const bf16_t* v_src = t->v_snaps[gi] + static_cast<std::uint64_t>(snap) * t->v_elems;
        bf16_t* v_dst = t->v_states[gi];
        for (std::uint64_t i = gtid; i < t->v_elems; i += gstride) {
            v_dst[i] = v_src[i];
        }
    }
}

__device__ __forceinline__ void m5_copy_bf16_rows_body(const M5CopyBf16RowsArgs* a) {
    if (a != nullptr && a->src != nullptr && a->dst != nullptr && a->loop_state != nullptr) {
        const std::uint64_t dim = a->dim;
        const std::uint64_t gtid = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const std::uint64_t gstride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
        if (a->mode == 0u) {
            const std::uint32_t src_row = a->loop_state->mtp_copy_src_row;
            const bf16_t* s = a->src + static_cast<std::uint64_t>(src_row) * dim;
            for (std::uint64_t i = gtid; i < dim; i += gstride) {
                a->dst[i] = s[i];
            }
        } else {
            const std::uint32_t cnt = a->loop_state->mtp_copy_count;
            const std::uint64_t total = static_cast<std::uint64_t>(cnt) * dim;
            for (std::uint64_t i = gtid; i < total; i += gstride) {
                a->dst[i] = a->src[i];
            }
        }
    }
#if defined(__HIP_DEVICE_COMPILE__)
    if (a != nullptr && a->signal_chain != 0u) {
        ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
    }
#endif
}

__device__ __forceinline__ void m5_mtp_single_draft_decide_body(const M5MtpSingleDraftDecideArgs* a) {
    if (a == nullptr || a->loop_state == nullptr || a->step_desc == nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
        ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
#endif
        return;
    }
    if (threadIdx.x == 0u) {
        M5McuLoopState* ls = a->loop_state;
        const std::uint32_t depth = a->depth;
        std::uint32_t sr = ls->stop_reason;
        if (sr == 0u && a->abort_device != nullptr &&
            __scoped_atomic_load_n(&a->abort_device->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
            sr = static_cast<std::uint32_t>(M5StopReason::Abort);
        }
        std::int32_t d_tok = -1;
        float margin = 0.0f;
        if (sr == 0u) {
            if (ls->tp_size <= 1u && ls->sampling_mode == kM5SamplingModeGreedy) {
                const float v0 = a->local_vals[0];
                const float v1 = a->local_vals[1];
                const std::int32_t i0 = a->local_ids[0];
                const std::int32_t i1 = a->local_ids[1];
                if (i0 < 0 || !m5_is_finite_f32(v0)) {
                    sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                } else {
                    d_tok = i0;
                    margin = (i1 >= 0 && m5_is_finite_f32(v1)) ? (v0 - v1) : 0.0f;
                }
            } else if (ls->tp_size <= 1u && ls->sampling_mode == kM5SamplingModeGumbel) {
                const float sv = a->local_vals[0];
                const std::int32_t sid = a->local_ids[0];
                if (sid < 0 || !m5_is_finite_f32(sv)) {
                    sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                } else {
                    d_tok = sid;
                    margin = ls->step_margins[0];
                }
            } else {
                d_tok = ls->step_tokens[0];
                margin = ls->step_margins[0];
                if (d_tok < 0) sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
            }
        }
        if (sr != 0u) {
            ls->stop_reason = sr;
            ls->next_branch_pc = 0xFFFFu;
            if (a->host_out != nullptr) {
                a->host_out->steps_completed = ls->steps_completed;
                a->host_out->stop_reason = sr;
                a->host_out->num_lanes = 1u;
                a->host_out->mtp_mode = 1u;
#if defined(__GFX12__)
                asm volatile("s_wait_storecnt 0" ::: "memory");
#endif
                __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            }
        } else {
            if (depth == 0u) {
                ls->committed_mtp_len += ls->mtp_pending_cnt;
            }
            ls->mtp_drafts[depth] = d_tok;
            const std::uint32_t completed_drafts = depth + 1u;
            const bool early = m5_should_early_stop_margin(completed_drafts, ls->mtp_planned_k, margin, ls);
            const bool done_drafting = (completed_drafts >= ls->mtp_planned_k) || early;
            if (done_drafting) {
                ls->mtp_actual_k = completed_drafts;
                ls->mtp_early_stopped = early ? 1u : 0u;
                const std::uint32_t m_rows = completed_drafts + 1u;
                a->step_desc->token_ids[0] = ls->mtp_pending_token;
                for (std::uint32_t d = 0u; d < completed_drafts; ++d) {
                    a->step_desc->token_ids[1u + d] = ls->mtp_drafts[d];
                }
                a->step_desc->base_pos = ls->cur_seq;
                a->step_desc->seq_len = ls->cur_seq + m_rows;
                a->step_desc->active_batch = m_rows;
                a->step_desc->dcp_owned_tokens = m5_dcp_local_len(
                    a->step_desc->seq_len, ls->dcp_rank, ls->dcp_world, ls->dcp_page_size);
                a->step_desc->dsa_need_topk = (ls->dcp_world <= 1u || a->step_desc->seq_len > ls->dsa_topk) ? 1u : 0u;
                ls->next_branch_pc = ls->pc_verify[completed_drafts];
            } else {
                const std::uint32_t next_pos = ls->committed_mtp_len + depth;
                a->step_desc->token_ids[0] = d_tok;
                a->step_desc->base_pos = next_pos;
                a->step_desc->seq_len = next_pos + 1u;
                a->step_desc->active_batch = 1u;
                a->step_desc->dcp_owned_tokens = m5_dcp_local_len(
                    a->step_desc->seq_len, ls->dcp_rank, ls->dcp_world, ls->dcp_page_size);
                a->step_desc->dsa_need_topk = (ls->dcp_world <= 1u || a->step_desc->seq_len > ls->mtp_dsa_topk) ? 1u : 0u;
                ls->mtp_copy_src_row = (depth == 0u) ? (ls->mtp_pending_cnt - 1u) : 0u;
                ls->next_branch_pc = ls->pc_draft_next[depth];
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
#endif
}

__device__ __forceinline__ void m5_mtp_single_verify_accept_body(const M5MtpSingleVerifyAcceptArgs* a) {
    if (a == nullptr || a->loop_state == nullptr || a->host_out == nullptr) return;
    if (threadIdx.x != 0u) return;

    M5McuLoopState* ls = a->loop_state;
    std::uint32_t sr = ls->stop_reason;
    if (sr == 0u && a->abort_device != nullptr &&
        __scoped_atomic_load_n(&a->abort_device->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
        sr = static_cast<std::uint32_t>(M5StopReason::Abort);
    }

    const std::uint32_t num_drafts = ls->mtp_actual_k <= 3u ? ls->mtp_actual_k : 3u;
    const std::uint32_t verify_rows = num_drafts + 1u;
    std::int32_t target_toks[4] = {-1, -1, -1, -1};

    if (sr == 0u) {
        for (std::uint32_t r = 0u; r < verify_rows; ++r) {
            if (ls->tp_size <= 1u) {
                const float lv = a->local_vals[r];
                const std::int32_t lid = a->local_ids[r];
                if (lid < 0 || !m5_is_finite_f32(lv)) {
                    sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                    break;
                }
                target_toks[r] = lid;
            } else {
                const std::int32_t lid = ls->step_tokens[r];
                if (lid < 0) {
                    sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                    break;
                }
                target_toks[r] = lid;
            }
        }
    }

    if (sr != 0u) {
        ls->stop_reason = sr;
        ls->need_gdp_rollback = 0u;
        ls->mtp_copy_count = 0u;
        ls->next_branch_pc = 0xFFFFu;
    } else {
        std::uint32_t accepted = 0u;
        while (accepted < num_drafts && ls->mtp_drafts[accepted] == target_toks[accepted]) {
            ++accepted;
        }
        const std::int32_t bonus = target_toks[accepted];
        const std::uint32_t emitted_n = accepted + 1u;

        std::uint32_t cur_emitted = ls->lane_total_emitted[0];
        bool hit_eos = false;
        const bool ignore_eos = (ls->ignore_eos_mask & 1u) != 0u;
        for (std::uint32_t i = 0u; i < emitted_n; ++i) {
            const std::int32_t t = (i < accepted) ? ls->mtp_drafts[i] : bonus;
            ls->lane_pending_tokens[i] = t;
            if (cur_emitted < kM5MtpMaxEmittedPerLane) {
                ls->mtp_emitted_ring[cur_emitted] = t;
            }
            ++cur_emitted;
            if (!ignore_eos && t == ls->eos_token_id) {
                hit_eos = true;
            }
        }
        ls->lane_total_emitted[0] = cur_emitted;
        ls->lane_pending_cnt[0] = emitted_n;

        const std::uint32_t ridx = ls->steps_completed;
        if (ridx < kM5MtpMaxBurstRounds) {
            ls->round_summaries[ridx].planned_k = ls->mtp_planned_k;
            ls->round_summaries[ridx].drafted = num_drafts;
            ls->round_summaries[ridx].accepted = accepted;
            ls->round_summaries[ridx].emitted_n = emitted_n;
            ls->round_summaries[ridx].early_stopped = ls->mtp_early_stopped;
        }
        ls->steps_completed = ridx + 1u;
        ls->cur_seq += emitted_n;
        if (a->gumbel_params != nullptr) {
            a->gumbel_params->lane_base_sample_index[0] += static_cast<std::uint64_t>(emitted_n);
        }

        if (num_drafts > 0u) {
            const double rate = static_cast<double>(accepted) / static_cast<double>(num_drafts);
            ls->dyn_k_acc_ema = (ls->dyn_k_spec_rounds == 0u)
                ? rate
                : (ls->dyn_k_acc_ema + ls->dyn_k_ema_alpha * (rate - ls->dyn_k_acc_ema));
            ls->dyn_k_spec_rounds += 1u;
        }

        ls->need_gdp_rollback = (ls->gdp_enabled != 0u && emitted_n < verify_rows) ? 1u : 0u;
        ls->gdp_snap_idx = accepted;
        ls->mtp_copy_count = emitted_n;

        const std::uint32_t rem_after =
            (cur_emitted < ls->max_remaining_tokens) ? (ls->max_remaining_tokens - cur_emitted) : 0u;
        const std::uint32_t max_b = ls->max_burst_steps <= kM5MtpMaxBurstRounds
            ? ls->max_burst_steps : kM5MtpMaxBurstRounds;
        const std::uint32_t next_k = m5_compute_next_single_planned_k(ls, rem_after, ls->cur_seq);

        const bool can_cont =
            !hit_eos &&
            ls->steps_completed < max_b &&
            next_k > 0u &&
            ls->pc_draft0[emitted_n - 1u] < 0xFFFFu &&
            (cur_emitted + next_k + 1u) <= kM5MtpMaxEmittedPerLane;

        if (can_cont) {
            ls->mtp_planned_k = next_k;
            ls->mtp_pending_cnt = emitted_n;
            ls->mtp_pending_token = bonus;
            if (a->step_desc != nullptr) {
                for (std::uint32_t i = 0u; i < emitted_n; ++i) {
                    a->step_desc->token_ids[i] = ls->lane_pending_tokens[i];
                }
                a->step_desc->base_pos = ls->committed_mtp_len;
                a->step_desc->seq_len = ls->committed_mtp_len + emitted_n;
                a->step_desc->active_batch = emitted_n;
                a->step_desc->dcp_owned_tokens = m5_dcp_local_len(
                    a->step_desc->seq_len, ls->dcp_rank, ls->dcp_world, ls->dcp_page_size);
                a->step_desc->dsa_need_topk =
                    (ls->dcp_world <= 1u || a->step_desc->seq_len > ls->mtp_dsa_topk) ? 1u : 0u;
            }
            ls->next_branch_pc = ls->pc_draft0[emitted_n - 1u];
            return;
        }
        ls->stop_reason = hit_eos
            ? static_cast<std::uint32_t>(M5StopReason::Eos)
            : static_cast<std::uint32_t>(M5StopReason::MaxSteps);
        ls->next_branch_pc = 0xFFFFu;
    }

    M5McuHostOutput* ho = a->host_out;
    ho->steps_completed = ls->steps_completed;
    ho->stop_reason = ls->stop_reason;
    ho->num_lanes = 1u;
    ho->mtp_mode = 1u;
    ho->cur_seq = ls->cur_seq;
    ho->committed_mtp_len = ls->committed_mtp_len;
    ho->dyn_k_spec_rounds = ls->dyn_k_spec_rounds;
    ho->dyn_k_acc_ema = ls->dyn_k_acc_ema;
    const std::uint32_t tot = ls->lane_total_emitted[0] <= kM5MtpMaxEmittedPerLane
        ? ls->lane_total_emitted[0] : kM5MtpMaxEmittedPerLane;
    ho->lane_total_emitted[0] = tot;
    ho->lane_pending_cnt[0] = ls->lane_pending_cnt[0];
    for (std::uint32_t i = 0u; i < 4u; ++i) ho->lane_pending_tokens[i] = ls->lane_pending_tokens[i];
    for (std::uint32_t i = 0u; i < tot; ++i) ho->mtp_emitted[i] = ls->mtp_emitted_ring[i];
    const std::uint32_t nr = ls->steps_completed <= kM5MtpMaxBurstRounds
        ? ls->steps_completed : kM5MtpMaxBurstRounds;
    for (std::uint32_t r = 0u; r < nr; ++r) ho->round_summaries[r] = ls->round_summaries[r];
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0" ::: "memory");
#endif
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void m5_mtp_batch_draft_decide_body(const M5MtpBatchDraftDecideArgs* a) {
    if (a == nullptr || a->loop_state == nullptr || a->batch_desc == nullptr) {
#if defined(__HIP_DEVICE_COMPILE__)
        ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
#endif
        return;
    }
    if (threadIdx.x == 0u) {
        M5McuLoopState* ls = a->loop_state;
        const std::uint32_t B = ls->num_lanes <= kM5CtrlMaxLanes ? ls->num_lanes : kM5CtrlMaxLanes;
        const std::uint32_t depth = a->depth;
        std::uint32_t sr = ls->stop_reason;
        if (sr == 0u && a->abort_device != nullptr &&
            __scoped_atomic_load_n(&a->abort_device->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
            sr = static_cast<std::uint32_t>(M5StopReason::Abort);
        }

        float margin0 = 0.0f;
        if (sr == 0u) {
            for (std::uint32_t l = 0u; l < B; ++l) {
                std::int32_t d_tok = -1;
                if (ls->tp_size <= 1u && ls->sampling_mode == kM5SamplingModeGreedy) {
                    if (a->use_top2_margin != 0u) {
                        const float v0 = a->local_vals[l * 2u + 0u];
                        const float v1 = a->local_vals[l * 2u + 1u];
                        const std::int32_t i0 = a->local_ids[l * 2u + 0u];
                        const std::int32_t i1 = a->local_ids[l * 2u + 1u];
                        if (i0 < 0 || !m5_is_finite_f32(v0)) {
                            sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                            break;
                        }
                        d_tok = i0;
                        if (l == 0u) margin0 = (i1 >= 0 && m5_is_finite_f32(v1)) ? (v0 - v1) : 0.0f;
                    } else {
                        const float lv = a->local_vals[l];
                        const std::int32_t lid = a->local_ids[l];
                        if (lid < 0 || !m5_is_finite_f32(lv)) {
                            sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                            break;
                        }
                        d_tok = lid;
                    }
                } else if (ls->tp_size <= 1u && ls->sampling_mode == kM5SamplingModeGumbel) {
                    const float sv = a->local_vals[l];
                    const std::int32_t sid = a->local_ids[l];
                    if (sid < 0 || !m5_is_finite_f32(sv)) {
                        sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                        break;
                    }
                    d_tok = sid;
                    if (l == 0u) margin0 = ls->step_margins[0];
                } else {
                    d_tok = ls->step_tokens[l];
                    if (d_tok < 0) {
                        sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                        break;
                    }
                    if (l == 0u) margin0 = ls->step_margins[0];
                }
                ls->batch_drafts[l * 4u + depth] = d_tok;
                if (depth == 0u) {
                    ls->lane_committed_mtp_len[l] += ls->lane_pending_cnt[l];
                }
            }
        }

        if (sr != 0u) {
            ls->stop_reason = sr;
            ls->next_branch_pc = 0xFFFFu;
            if (a->host_out != nullptr) {
                a->host_out->steps_completed = ls->steps_completed;
                a->host_out->stop_reason = sr;
                a->host_out->num_lanes = B;
                a->host_out->mtp_mode = 2u;
#if defined(__GFX12__)
                asm volatile("s_wait_storecnt 0" ::: "memory");
#endif
                __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            }
        } else {
            const std::uint32_t completed_drafts = depth + 1u;
            const bool early = (a->use_top2_margin != 0u && B == 1u)
                ? m5_should_early_stop_margin(completed_drafts, ls->mtp_planned_k, margin0, ls)
                : false;
            const bool done_drafting = (completed_drafts >= ls->mtp_planned_k) || early;
            Mistral5BatchDescriptor* bd = a->batch_desc;
            if (done_drafting) {
                ls->mtp_actual_k = completed_drafts;
                ls->mtp_early_stopped = early ? 1u : 0u;
                const std::uint32_t cnt = completed_drafts + 1u;
                std::uint32_t v_row = 0u;
                std::uint32_t v_max_pos = 0u;
                for (std::uint32_t l = 0u; l < B; ++l) {
                    const std::uint32_t slot = ls->lane_slot[l];
                    const std::uint32_t slen = ls->lane_seq_len[l];
                    bd->lane_slot[l] = slot;
                    bd->lane_row_start[l] = v_row;
                    bd->lane_row_count[l] = cnt;
                    bd->lane_last_row[l] = v_row + completed_drafts;
                    bd->lane_gdp_ring_idx[l] = ls->lane_gdp_ring_idx[l];
                    bd->token_ids[v_row] = ls->lane_pending_token[l];
                    bd->row_slot[v_row] = slot;
                    bd->row_pos[v_row] = slen;
                    if (slen > v_max_pos) v_max_pos = slen;
                    for (std::uint32_t d = 0u; d < completed_drafts; ++d) {
                        const std::uint32_t pos = slen + 1u + d;
                        bd->token_ids[v_row + 1u + d] = ls->batch_drafts[l * 4u + d];
                        bd->row_slot[v_row + 1u + d] = slot;
                        bd->row_pos[v_row + 1u + d] = pos;
                        if (pos > v_max_pos) v_max_pos = pos;
                    }
                    v_row += cnt;
                }
                bd->num_rows = v_row;
                bd->num_lanes = B;
                bd->max_row_pos = v_max_pos;
                bd->max_local_len = m5_dcp_local_len(
                    v_max_pos + 1u, ls->dcp_rank, ls->dcp_world, ls->dcp_page_size);
                ls->next_branch_pc = ls->pc_verify[completed_drafts];
            } else {
                std::uint32_t dk_max_pos = 0u;
                for (std::uint32_t l = 0u; l < B; ++l) {
                    const std::uint32_t slot = ls->lane_slot[l];
                    const std::uint32_t pos = ls->lane_committed_mtp_len[l] + depth;
                    bd->token_ids[l] = ls->batch_drafts[l * 4u + depth];
                    bd->row_slot[l] = slot;
                    bd->row_pos[l] = pos;
                    bd->lane_slot[l] = slot;
                    bd->lane_row_start[l] = l;
                    bd->lane_row_count[l] = 1u;
                    bd->lane_last_row[l] = l;
                    if (pos > dk_max_pos) dk_max_pos = pos;
                }
                bd->num_rows = B;
                bd->num_lanes = B;
                bd->max_row_pos = dk_max_pos;
                bd->max_local_len = m5_dcp_local_len(
                    dk_max_pos + 1u, ls->dcp_rank, ls->dcp_world, ls->dcp_page_size);
                ls->next_branch_pc = ls->pc_draft_next[depth];
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
#endif
}

__device__ __forceinline__ void m5_mtp_batch_verify_accept_body(const M5MtpBatchVerifyAcceptArgs* a) {
    if (a == nullptr || a->loop_state == nullptr || a->host_out == nullptr || a->keep_counts_dev == nullptr) {
        return;
    }
    if (threadIdx.x != 0u) return;

    M5McuLoopState* ls = a->loop_state;
    const std::uint32_t B = ls->num_lanes <= kM5CtrlMaxLanes ? ls->num_lanes : kM5CtrlMaxLanes;
    const std::uint32_t n_d = ls->mtp_actual_k <= 3u ? ls->mtp_actual_k : 3u;
    const std::uint32_t cnt_per_lane = n_d + 1u;
    const std::uint32_t v_row = B * cnt_per_lane;

    std::uint32_t sr = ls->stop_reason;
    if (sr == 0u && a->abort_device != nullptr &&
        __scoped_atomic_load_n(&a->abort_device->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM) != 0u) {
        sr = static_cast<std::uint32_t>(M5StopReason::Abort);
    }

    if (sr == 0u && ls->tp_size <= 1u) {
        for (std::uint32_t r = 0u; r < v_row; ++r) {
            const float lv = a->local_vals[r];
            const std::int32_t lid = a->local_ids[r];
            if (lid < 0 || !m5_is_finite_f32(lv)) {
                sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                break;
            }
            ls->step_tokens[r] = lid;
        }
    } else if (sr == 0u) {
        for (std::uint32_t r = 0u; r < v_row; ++r) {
            if (ls->step_tokens[r] < 0) {
                sr = static_cast<std::uint32_t>(M5StopReason::NanInf);
                break;
            }
        }
    }

    if (sr != 0u) {
        ls->stop_reason = sr;
        for (std::uint32_t l = 0u; l < B; ++l) a->keep_counts_dev[l] = 0u;
        ls->next_branch_pc = 0xFFFFu;
    } else {
        const std::uint32_t ridx = ls->steps_completed;
        bool any_eos = false;
        bool any_limit = false;
        const std::uint32_t planned_k = ls->mtp_planned_k;

        for (std::uint32_t l = 0u; l < B; ++l) {
            const std::uint32_t r0 = l * cnt_per_lane;
            std::uint32_t acc = 0u;
            while (acc < n_d && ls->batch_drafts[l * 4u + acc] == ls->step_tokens[r0 + acc]) {
                ++acc;
            }
            const std::int32_t bonus = ls->step_tokens[r0 + acc];
            const std::uint32_t emitted_n = acc + 1u;
            a->keep_counts_dev[l] = emitted_n;

            std::uint32_t cur_em = ls->lane_total_emitted[l];
            const bool ignore_eos = ((ls->ignore_eos_mask >> l) & 1u) != 0u;
            for (std::uint32_t i = 0u; i < emitted_n; ++i) {
                const std::int32_t t = (i < acc) ? ls->batch_drafts[l * 4u + i] : bonus;
                ls->lane_pending_tokens[l * 4u + i] = t;
                if (cur_em < kM5MtpMaxEmittedPerLane) {
                    ls->mtp_emitted_ring[l * kM5MtpMaxEmittedPerLane + cur_em] = t;
                }
                ++cur_em;
                if (!ignore_eos && t == ls->eos_token_id) any_eos = true;
            }
            ls->lane_total_emitted[l] = cur_em;
            ls->lane_pending_cnt[l] = emitted_n;
            ls->lane_pending_token[l] = bonus;
            ls->lane_seq_len[l] += emitted_n;
            if (ls->gdp_enabled != 0u) {
                ls->lane_gdp_ring_idx[l] =
                    (ls->lane_gdp_ring_idx[l] + 1u + acc) % (kGdpSnapshotSlots + 1u);
            }
            if (a->gumbel_params != nullptr) {
                a->gumbel_params->lane_base_sample_index[l] += static_cast<std::uint64_t>(emitted_n);
            }
            if (ridx < kM5MtpMaxBurstRounds) {
                auto& rs = ls->batch_round_summaries[l * kM5MtpMaxBurstRounds + ridx];
                rs.planned_k = planned_k;
                rs.drafted = n_d;
                rs.accepted = acc;
                rs.emitted_n = emitted_n;
                rs.early_stopped = ls->mtp_early_stopped;
            }
            const std::uint32_t rem_after =
                (cur_em < ls->lane_max_remaining[l]) ? (ls->lane_max_remaining[l] - cur_em) : 0u;
            if (rem_after <= planned_k ||
                ls->lane_seq_len[l] + planned_k + 1u > ls->lane_seq_limit[l] ||
                cur_em + planned_k + 1u > kM5MtpMaxEmittedPerLane) {
                any_limit = true;
            }
        }
        ls->steps_completed = ridx + 1u;

        std::uint32_t next_k = planned_k;
        if (B == 1u && ls->dyn_k_enabled != 0u) {
            const std::uint32_t acc0 = (ridx < kM5MtpMaxBurstRounds)
                ? ls->batch_round_summaries[ridx].accepted : 0u;
            if (n_d > 0u) {
                const double rate = static_cast<double>(acc0) / static_cast<double>(n_d);
                ls->dyn_k_acc_ema = (ls->dyn_k_spec_rounds == 0u)
                    ? rate
                    : (ls->dyn_k_acc_ema + ls->dyn_k_ema_alpha * (rate - ls->dyn_k_acc_ema));
                ls->dyn_k_spec_rounds += 1u;
            }
            const std::uint32_t rem0 =
                (ls->lane_total_emitted[0] < ls->lane_max_remaining[0])
                    ? (ls->lane_max_remaining[0] - ls->lane_total_emitted[0]) : 0u;
            next_k = m5_compute_next_single_planned_k(ls, rem0, ls->lane_seq_len[0]);
            if (next_k == 0u) any_limit = true;
        }

        const std::uint32_t max_b = ls->max_burst_steps <= kM5MtpMaxBurstRounds
            ? ls->max_burst_steps : kM5MtpMaxBurstRounds;
        bool can_cont = !any_eos && !any_limit && (ls->steps_completed < max_b);

        if (can_cont) {
            Mistral5BatchDescriptor& d1 = ls->staged_batch_desc;
            std::uint32_t d1_row = 0u;
            std::uint32_t d1_max_pos = 0u;
            for (std::uint32_t l = 0u; l < B; ++l) {
                const std::uint32_t cnt = ls->lane_pending_cnt[l];
                if (d1_row + cnt > ls->mtp_batch_max_rows) {
                    can_cont = false;
                    break;
                }
                const std::uint32_t slot = ls->lane_slot[l];
                d1.lane_slot[l] = slot;
                d1.lane_row_start[l] = d1_row;
                d1.lane_row_count[l] = cnt;
                d1.lane_last_row[l] = d1_row + cnt - 1u;
                d1.lane_gdp_ring_idx[l] = ls->lane_gdp_ring_idx[l];
                for (std::uint32_t t = 0u; t < cnt; ++t) {
                    const std::uint32_t pos = ls->lane_committed_mtp_len[l] + t;
                    d1.token_ids[d1_row + t] = ls->lane_pending_tokens[l * 4u + t];
                    d1.row_slot[d1_row + t] = slot;
                    d1.row_pos[d1_row + t] = pos;
                    if (pos > d1_max_pos) d1_max_pos = pos;
                }
                d1_row += cnt;
            }
            if (can_cont) {
                std::uint32_t padded = d1_row;
                if (B > 4u) {
                    padded = ((d1_row + 3u) / 4u) * 4u;
                    if (padded > ls->mtp_batch_max_rows) padded = ls->mtp_batch_max_rows;
                    for (std::uint32_t r = d1_row; r < padded; ++r) {
                        d1.token_ids[r] = 0;
                        d1.row_slot[r] = 0xffffffffu;
                        d1.row_pos[r] = 0u;
                    }
                }
                d1.num_rows = padded;
                d1.num_lanes = B;
                d1.max_row_pos = d1_max_pos;
                d1.max_local_len = m5_dcp_local_len(
                    d1_max_pos + 1u, ls->dcp_rank, ls->dcp_world, ls->dcp_page_size);
                const std::uint32_t next_pc = (padded <= kM5CtrlMaxRows) ? ls->pc_d1_bucket[padded] : 0xFFFFu;
                if (next_pc < 0xFFFFu) {
                    ls->mtp_planned_k = next_k;
                    ls->next_branch_pc = next_pc;
                    return;
                }
            }
        }

        ls->stop_reason = any_eos
            ? static_cast<std::uint32_t>(M5StopReason::Eos)
            : static_cast<std::uint32_t>(M5StopReason::MaxSteps);
        ls->next_branch_pc = 0xFFFFu;
    }

    M5McuHostOutput* ho = a->host_out;
    ho->steps_completed = ls->steps_completed;
    ho->stop_reason = ls->stop_reason;
    ho->num_lanes = B;
    ho->mtp_mode = 2u;
    ho->dyn_k_spec_rounds = ls->dyn_k_spec_rounds;
    ho->dyn_k_acc_ema = ls->dyn_k_acc_ema;
    const std::uint32_t nr = ls->steps_completed <= kM5MtpMaxBurstRounds
        ? ls->steps_completed : kM5MtpMaxBurstRounds;
    for (std::uint32_t l = 0u; l < B; ++l) {
        const std::uint32_t tot = ls->lane_total_emitted[l] <= kM5MtpMaxEmittedPerLane
            ? ls->lane_total_emitted[l] : kM5MtpMaxEmittedPerLane;
        ho->lane_total_emitted[l] = tot;
        ho->lane_seq_len[l] = ls->lane_seq_len[l];
        ho->lane_committed_mtp_len[l] = ls->lane_committed_mtp_len[l];
        ho->lane_gdp_ring_idx[l] = ls->lane_gdp_ring_idx[l];
        ho->lane_pending_cnt[l] = ls->lane_pending_cnt[l];
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            ho->lane_pending_tokens[l * 4u + i] = ls->lane_pending_tokens[l * 4u + i];
        }
        for (std::uint32_t i = 0u; i < tot; ++i) {
            ho->mtp_emitted[l * kM5MtpMaxEmittedPerLane + i] =
                ls->mtp_emitted_ring[l * kM5MtpMaxEmittedPerLane + i];
        }
        for (std::uint32_t r = 0u; r < nr; ++r) {
            ho->batch_round_summaries[l * kM5MtpMaxBurstRounds + r] =
                ls->batch_round_summaries[l * kM5MtpMaxBurstRounds + r];
        }
    }
#if defined(__GFX12__)
    asm volatile("s_wait_storecnt 0" ::: "memory");
#endif
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void m5_mtp_batch_commit_next_desc_body(const M5MtpBatchCommitNextDescArgs* a) {
    if (a != nullptr && a->batch_desc != nullptr && a->loop_state != nullptr) {
        if (a->loop_state->next_branch_pc < 0xFFFFu) {
            const std::uint32_t* src = reinterpret_cast<const std::uint32_t*>(&a->loop_state->staged_batch_desc);
            std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(a->batch_desc);
            constexpr std::uint32_t kWords = static_cast<std::uint32_t>(sizeof(Mistral5BatchDescriptor) / sizeof(std::uint32_t));
            for (std::uint32_t i = threadIdx.x; i < kWords; i += blockDim.x) {
                dst[i] = src[i];
            }
            __syncthreads();
        }
    }
#if defined(__HIP_DEVICE_COMPILE__)
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
#endif
}

}

}

extern "C" __global__ __launch_bounds__(64) void shelf_gpu_mcu_m5_tp2_top2_merge(
    const shelf::mistral5::mcu_v2::M5Tp2Top2MergeArgs* args) {
    shelf::mistral5::mcu_v2::m5_tp2_top2_merge_body(args);
}

extern "C" __global__ __launch_bounds__(64) void shelf_gpu_mcu_m5_ar_step_advance(
    const shelf::mistral5::mcu_v2::M5ArStepAdvanceArgs* args) {
    shelf::mistral5::mcu_v2::m5_ar_step_advance_body(args);
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_m5_gumbel_sample_dyn_stage1(
    const shelf::mistral5::mcu_v2::M5GumbelSampleDynArgs* args) {
    shelf::mistral5::mcu_v2::m5_gumbel_sample_dyn_stage1_body(args);
}

extern "C" __global__ __launch_bounds__(64) void shelf_gpu_mcu_m5_gumbel_sample_dyn_stage2(
    const shelf::mistral5::mcu_v2::M5GumbelSampleDynArgs* args) {
    shelf::mistral5::mcu_v2::m5_gumbel_sample_dyn_stage2_body(args);
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_m5_gumbel_sample_dyn_1stage(
    const shelf::mistral5::mcu_v2::M5GumbelSampleDynArgs* args) {
    shelf::mistral5::mcu_v2::m5_gumbel_sample_dyn_1stage_body(args);
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_m5_top_p_sample_dyn(
    const shelf::mistral5::mcu_v2::M5TopPSampleDynArgs* args) {
    shelf::mistral5::mcu_v2::m5_top_p_sample_dyn_body(args);
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_m5_gdp_commit_all_layers(
    const shelf::mistral5::mcu_v2::M5GdpCommitAllArgs* args) {
    shelf::mistral5::mcu_v2::m5_gdp_commit_all_layers_body(args);
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_m5_copy_bf16_rows(
    const shelf::mistral5::mcu_v2::M5CopyBf16RowsArgs* args) {
    shelf::mistral5::mcu_v2::m5_copy_bf16_rows_body(args);
}

extern "C" __global__ __launch_bounds__(64) void shelf_gpu_mcu_m5_mtp_single_draft_decide(
    const shelf::mistral5::mcu_v2::M5MtpSingleDraftDecideArgs* args) {
    shelf::mistral5::mcu_v2::m5_mtp_single_draft_decide_body(args);
}

extern "C" __global__ __launch_bounds__(64) void shelf_gpu_mcu_m5_mtp_single_verify_accept(
    const shelf::mistral5::mcu_v2::M5MtpSingleVerifyAcceptArgs* args) {
    shelf::mistral5::mcu_v2::m5_mtp_single_verify_accept_body(args);
}

extern "C" __global__ __launch_bounds__(64) void shelf_gpu_mcu_m5_mtp_batch_draft_decide(
    const shelf::mistral5::mcu_v2::M5MtpBatchDraftDecideArgs* args) {
    shelf::mistral5::mcu_v2::m5_mtp_batch_draft_decide_body(args);
}

extern "C" __global__ __launch_bounds__(64) void shelf_gpu_mcu_m5_mtp_batch_verify_accept(
    const shelf::mistral5::mcu_v2::M5MtpBatchVerifyAcceptArgs* args) {
    shelf::mistral5::mcu_v2::m5_mtp_batch_verify_accept_body(args);
}

extern "C" __global__ __launch_bounds__(64) void shelf_gpu_mcu_m5_mtp_batch_commit_next_desc(
    const shelf::mistral5::mcu_v2::M5MtpBatchCommitNextDescArgs* args) {
    shelf::mistral5::mcu_v2::m5_mtp_batch_commit_next_desc_body(args);
}
