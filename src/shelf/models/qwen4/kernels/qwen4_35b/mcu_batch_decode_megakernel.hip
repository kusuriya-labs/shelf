#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include "detail/mcu_verify_body.h"

namespace shelf::kernel {
namespace {

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_batch_decode_single_rotg4(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::ROTG4, true, true>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_batch_decode_rotg4(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::ROTG4, true, false>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_batch_decode_bf16(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::BF16, true, false>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_batch_decode_fp8(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::FP8_E4M3, true, false>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_single_rotg4(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::ROTG4, true, true, false, 2u>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_rotg4(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::ROTG4, true, false, false, 2u>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_bf16(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::BF16, true, false, false, 2u>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(12, 12)))
void shelf_gpu_mcu_qwen4_35b_batch_decode_tp2_fp8(const Qwen4_35bMegakernelArgs* in_args) {
    mcu_qwen4_35b_coop_dispatch<KVCacheDType::FP8_E4M3, true, false, false, 2u>(in_args);
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_qwen4_35b_batch_decode_finalize(
    const ::shelf::runtime::gpu_mcu::McuMultiReqFinalizeArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t rows = a->active_rows;
    namespace mcu = ::shelf::runtime::gpu_mcu;
    uint32_t used_slots = 0u;
    uint32_t used_rings = 0u;
    bool valid = rows > 0u && rows <= mcu::kMultiReqPrimaryMaxConcurrency &&
                 a->stop_token_count <= mcu::kMultiReqMaxStopTokens &&
                 a->refine_max_val && a->refine_max_id &&
                 a->max_unique > 0u && a->max_unique <= mcu::kMultiReqMaxUnique;
    for (uint32_t r = 0; valid && r < rows; ++r) {
        const uint32_t slot = a->row_slot_index[r];
        valid = slot < mcu::kMultiReqMaxSlots && !(used_slots & (1u << slot));
        if (!valid) break;
        used_slots |= 1u << slot;
        if (a->output_ring_base != nullptr) {
            const uint32_t ring = a->row_ring_slot[r];
            valid = ring < a->output_ring_slots && ring < mcu::kMultiReqMaxSlots &&
                    !(used_rings & (1u << ring)) && a->row_ring_pos[r] < a->output_ring_cap &&
                    uint64_t{ring} * a->output_ring_cap + a->row_ring_pos[r] <= UINT32_MAX;
            if (valid) used_rings |= 1u << ring;
        }
    }
    if (!valid || used_slots != a->active_mask) {
        if (tid == 0u && a->step_out) {
            a->step_out->completed_rows = 0u;
            a->step_out->status_code = 1u;
        }
        ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
        return;
    }
    const uint32_t ucnt = a->unique_count != nullptr ? (*a->unique_count) : a->max_unique;
    const uint32_t n = ucnt < a->max_unique ? ucnt : a->max_unique;

    if (a->final_hidden_src != nullptr &&
        a->output_hidden_dst != nullptr &&
        a->final_hidden_src != a->output_hidden_dst &&
        a->hidden_size != 0u) {
        const uint32_t total = rows * a->hidden_size;
        for (uint32_t i = tid; i < total; i += kThreads) {
            a->output_hidden_dst[i] = a->final_hidden_src[i];
        }
    }

    __shared__ float s_best_val[::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency];
    __shared__ int32_t s_sampled[::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency];
    for (uint32_t r = wave; r < rows && r < ::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency; r += 8u) {
        const float* vr = a->refine_max_val + static_cast<size_t>(r) * a->max_unique;
        const int32_t* ir = a->refine_max_id + static_cast<size_t>(r) * a->max_unique;
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
        for (uint32_t i = lane; i < n; i += 32u) {
            const float v = vr[i];
            const int32_t id = ir[i];
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_best_val[r] = (bi == INT32_MAX) ? -INFINITY : bv;
            s_sampled[r] = (bi == INT32_MAX) ? 0 : (bi + static_cast<int32_t>(a->vocab_col_offset));
        }
    }
    __syncthreads();
    if (a->tp_size == 2u) {
        if (!tp_mcu_aux_exchange_argmax(
                rows, s_best_val, s_sampled,
                a->tp_my_aux, a->tp_peer_aux, a->tp_my_flags,
                a->tp_aborted, a->error_word, tid)) {
            if (tid == 0u && a->step_out) {
                a->step_out->completed_rows = 0u;
                a->step_out->status_code = 1u;
            }
            ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
            return;
        }
    }

    if (tid == 0u) {
        uint32_t eos_mask = 0u;
        uint32_t max_tok_mask = 0u;
        for (uint32_t r = 0u; r < rows && r < ::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency; ++r) {
            const int32_t tok = s_sampled[r];
            if (a->sampled_tokens_out != nullptr) {
                a->sampled_tokens_out[r] = tok;
            }
            const uint32_t slot_idx = a->row_slot_index[r];
            const uint32_t slot_bit = (slot_idx < 31u) ? (1u << slot_idx) : 0u;
            uint32_t flat_pos = 0u;
            if (a->output_ring_base != nullptr && a->output_ring_cap != 0u &&
                a->row_ring_pos[r] < a->output_ring_cap) {
                flat_pos = a->row_ring_slot[r] * a->output_ring_cap + a->row_ring_pos[r];
                a->output_ring_base[flat_pos] = tok;
            }
            if (a->row_ignore_eos[r] == 0u) {
                for (uint32_t k = 0u; k < a->stop_token_count && k < ::shelf::runtime::gpu_mcu::kMultiReqMaxStopTokens; ++k) {
                    if (a->stop_tokens[k] == tok) {
                        eos_mask |= slot_bit;
                        break;
                    }
                }
            }
            if (a->row_remaining_tokens[r] <= 1u) {
                max_tok_mask |= slot_bit;
            }
            if (a->step_out != nullptr) {
                a->step_out->sampled[r] = tok;
                a->step_out->ring_write_pos[r] = flat_pos;
            }
        }
        if (a->step_out != nullptr) {
            a->step_out->completed_rows = rows;
            a->step_out->active_mask_before = a->active_mask;
            a->step_out->eos_mask = eos_mask;
            a->step_out->max_tok_mask = max_tok_mask;
            a->step_out->active_mask_after = a->active_mask & ~(eos_mask | max_tok_mask);
            a->step_out->status_code = 0u;
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

}
}
#include "mcu_batch_lm_head.hip"
#endif
