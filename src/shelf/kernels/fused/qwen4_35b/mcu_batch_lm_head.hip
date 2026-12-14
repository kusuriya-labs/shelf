#pragma once

#if defined(SHELF_GPU_MCU_HSACO)

#include <shelf/kernels/fused/ple_gather.h>
#include <shelf/runtime/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace shelf::kernel {
namespace {

__device__ __forceinline__ uint16_t mcu_f32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint16_t mcu_load_u16_unaligned(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 mcu_load_u32x4_unaligned(const uint8_t* p) {
    uint4 v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint4 mcu_unpack_8_nibbles_bf16(
    uint32_t pack, float s, const float* __restrict__ codebook) {
    const uint16_t b0 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 0u) & 15u]);
    const uint16_t b1 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 4u) & 15u]);
    const uint16_t b2 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 8u) & 15u]);
    const uint16_t b3 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 12u) & 15u]);
    const uint16_t b4 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 16u) & 15u]);
    const uint16_t b5 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 20u) & 15u]);
    const uint16_t b6 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 24u) & 15u]);
    const uint16_t b7 = mcu_f32_to_bf16_rne(s * codebook[(pack >> 28u) & 15u]);
    return make_uint4(
        static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
        static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u),
        static_cast<uint32_t>(b4) | (static_cast<uint32_t>(b5) << 16u),
        static_cast<uint32_t>(b6) | (static_cast<uint32_t>(b7) << 16u));
}

template <uint32_t kRows>
__device__ __forceinline__ void mcu_int8_w32_lm_head_body(
    const ::shelf::runtime::gpu_mcu::McuMultiReqInt8LmHeadArgs* a,
    uint16_t* s_hidden,
    float* s_val,
    int32_t* s_id,
    bool use_lds) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t vocab = a->vocab;
    const uint32_t k = a->hidden_size;
    const uint32_t h_stride = a->hidden_row_stride;
    const uint32_t num_blocks = a->num_blocks;
    const uint32_t k_blocks = k >> 5u;

    if (use_lds) {
        const uint32_t total_elems = kRows * k;
        for (uint32_t idx = tid * 2u; idx < total_elems; idx += 256u * 2u) {
            const uint32_t r = idx / k;
            const uint32_t c = idx - r * k;
            const uint32_t pair = *reinterpret_cast<const uint32_t*>(
                a->hidden + static_cast<size_t>(r) * h_stride + c);
            *reinterpret_cast<uint32_t*>(s_hidden + idx) = pair;
        }
        __syncthreads();
    }

    float best_v[kRows];
    int32_t best_id[kRows];
#pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        best_v[r] = -INFINITY;
        best_id[r] = INT32_MAX;
    }

    const uint32_t stride_rows = num_blocks * 8u;
    for (uint32_t vrow = blockIdx.x * 8u + warp; vrow < vocab; vrow += stride_rows) {
        const uint8_t* code_row = a->codes + static_cast<size_t>(vrow) * k;
        const uint16_t* scale_row = a->scales + static_cast<size_t>(vrow) * k_blocks;
        float acc[kRows];
#pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) acc[r] = 0.0f;

        uint32_t offset = lane * 4u;
        uint32_t packed = load_nt_u32(
            as_global(reinterpret_cast<const uint32_t*>(code_row + offset)));
        uint16_t scale_bits = scale_row[offset >> 5u];
        for (uint32_t base = 0u; base < k; base += 128u) {
            uint32_t next_packed = 0u;
            uint16_t next_scale_bits = 0u;
            if (base + 128u < k) {
                const uint32_t next_off = offset + 128u;
                next_packed = load_nt_u32(
                    as_global(reinterpret_cast<const uint32_t*>(code_row + next_off)));
                next_scale_bits = scale_row[next_off >> 5u];
            }
            const float scale = f16_bits_to_f32(scale_bits);
            const float w0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * scale;
            const float w1 = static_cast<float>(static_cast<int8_t>((packed >> 8u) & 0xFFu)) * scale;
            const float w2 = static_cast<float>(static_cast<int8_t>((packed >> 16u) & 0xFFu)) * scale;
            const float w3 = static_cast<float>(static_cast<int8_t>((packed >> 24u) & 0xFFu)) * scale;
#pragma unroll
            for (uint32_t r = 0u; r < kRows; ++r) {
                const uint16_t* hp = use_lds
                    ? (s_hidden + r * k + offset)
                    : (a->hidden + static_cast<size_t>(r) * h_stride + offset);
                const uint2 hpair = *reinterpret_cast<const uint2*>(hp);
                const float h0 = __uint_as_float((hpair.x & 0xFFFFu) << 16u);
                const float h1 = __uint_as_float(hpair.x & 0xFFFF0000u);
                const float h2 = __uint_as_float((hpair.y & 0xFFFFu) << 16u);
                const float h3 = __uint_as_float(hpair.y & 0xFFFF0000u);
                acc[r] += w0 * h0 + w1 * h1 + w2 * h2 + w3 * h3;
            }
            offset += 128u;
            packed = next_packed;
            scale_bits = next_scale_bits;
        }

#pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            float sum = acc[r];
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                sum += __shfl_xor(sum, off, 32);
            }
            if (lane == 0u) {
                const int32_t vid = static_cast<int32_t>(vrow);
                if ((__float_as_uint(sum) & 0x7f800000u) != 0x7f800000u &&
                    (sum > best_v[r] || (sum == best_v[r] && vid < best_id[r]))) {
                    best_v[r] = sum;
                    best_id[r] = vid;
                }
            }
        }
    }

    if (lane == 0u) {
#pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            s_val[r * 8u + warp] = best_v[r];
            s_id[r * 8u + warp] = best_id[r];
        }
    }
    __syncthreads();

    if (warp < kRows && lane < 8u) {
        float bv = s_val[warp * 8u + lane];
        int32_t bi = s_id[warp * 8u + lane];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            const size_t dst = static_cast<size_t>(warp) * num_blocks + blockIdx.x;
            a->block_max_val[dst] = bv;
            a->block_max_id[dst] = bi;
        }
    }
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_qwen4_35b_batch_lm_head_int8_w32(
    const ::shelf::runtime::gpu_mcu::McuMultiReqInt8LmHeadArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    alignas(16) __shared__ uint16_t s_hidden[4u * 2048u];
    __shared__ float s_val[4u * 8u];
    __shared__ int32_t s_id[4u * 8u];

    const uint32_t rows = a != nullptr ? a->rows : 0u;
    const uint32_t num_blocks = a != nullptr ? a->num_blocks : 0u;
    const bool valid = a != nullptr && rows >= 1u &&
                       rows <= ::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency &&
                       a->vocab > 0u && a->hidden_size > 0u && (a->hidden_size % 128u) == 0u &&
                       a->vocab <= INT32_MAX && a->hidden_row_stride >= a->hidden_size &&
                       (a->hidden_row_stride & 3u) == 0u &&
                       num_blocks > 0u && num_blocks == gridDim.x &&
                       a->hidden != nullptr && a->codes != nullptr && a->scales != nullptr &&
                       a->block_max_val != nullptr && a->block_max_id != nullptr;
    if (valid) {
        const bool use_lds = (a->hidden_size <= 2048u);
        if (rows == 1u) {
            mcu_int8_w32_lm_head_body<1u>(a, s_hidden, s_val, s_id, use_lds);
        } else if (rows == 2u) {
            mcu_int8_w32_lm_head_body<2u>(a, s_hidden, s_val, s_id, use_lds);
        } else if (rows == 3u) {
            mcu_int8_w32_lm_head_body<3u>(a, s_hidden, s_val, s_id, use_lds);
        } else {
            mcu_int8_w32_lm_head_body<4u>(a, s_hidden, s_val, s_id, use_lds);
        }
        if (blockIdx.x == 0u && threadIdx.x == 0u && a->active_blocks_out != nullptr) {
            *a->active_blocks_out = num_blocks;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

__device__ __forceinline__ void mcu_batch_ple_gather_body(
    const ::shelf::runtime::gpu_mcu::McuMultiReqPleGatherArgs* a,
    uint32_t start_pair,
    uint32_t stride_pairs) {
    if (a != nullptr && a->ngram_heads != nullptr && a->current_tokens != nullptr &&
        a->output != nullptr && a->rows > 0u &&
        a->rows <= ::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency &&
        a->head_count > 0u && a->head_count <= ::shelf::runtime::gpu_mcu::kMultiReqMaxPleHeads &&
        a->heads_per_ngram > 0u && a->ngram_size >= 2u &&
        a->ngram_size <= ::shelf::runtime::gpu_mcu::kMultiReqMaxPleTail &&
        uint64_t{a->heads_per_ngram} * (a->ngram_size - 1u) == a->head_count) {
        const uint32_t total_pairs = a->rows * a->head_count;
        const uint32_t sub = threadIdx.x & 3u;
        for (uint32_t pair_idx = start_pair; pair_idx < total_pairs; pair_idx += stride_pairs) {
            const uint32_t r = pair_idx / a->head_count;
            const uint32_t h = pair_idx - r * a->head_count;
            const uint32_t ngram = 2u + h / a->heads_per_ngram;
            const uint32_t tail_raw = a->prefix_tail_len[r];
            if (tail_raw >= a->ngram_size) continue;
            const uint32_t max_tail = a->ngram_size - 1u;
            const uint32_t tail = tail_raw < max_tail ? tail_raw : max_tail;
            const uint32_t tail_start = tail_raw - tail;
            const int32_t cur_tok = a->current_tokens[r];
            auto hist_at = [&](uint32_t idx) -> int32_t {
                return idx < tail ? a->prefix_tail[r][tail_start + idx] : cur_tok;
            };
            uint64_t mixed = 0u;
            for (uint32_t shift = 0u; shift < ngram; ++shift) {
                int32_t tval = a->eos_token_id;
                if (tail >= shift) {
                    bool in_seg = true;
                    for (uint32_t i = tail - shift; i < tail; ++i) {
                        if (hist_at(i) == a->eos_token_id) {
                            in_seg = false;
                            break;
                        }
                    }
                    if (in_seg) tval = hist_at(tail - shift);
                }
                const uint64_t weighted =
                    static_cast<uint64_t>(static_cast<int64_t>(tval)) *
                    static_cast<uint64_t>(a->layer_multipliers[shift]);
                if (shift == 0u) mixed = weighted;
                else mixed ^= weighted;
            }
            const int64_t sz = a->head_vocab_sizes[h];
            int64_t rem = sz > 0 ? (static_cast<int64_t>(mixed) % sz) : 0;
            if (rem < 0) rem += sz;
            const uint64_t row_id = static_cast<uint64_t>(rem);
            const auto* heads = static_cast<const PleGatherNgramHead*>(a->ngram_heads);
            const PleGatherNgramHead& hd = heads[h];
            const uint32_t chunks16 = a->row_width >> 5u;
            uint16_t* dst_base =
                a->output + static_cast<uint64_t>(r) * a->output_row_stride +
                static_cast<uint64_t>(h) * a->row_width;
            const bool has_interleaved = hd.interleaved_stride != 0u;
            if (row_id >= hd.rows || hd.codes == nullptr ||
                (!has_interleaved && hd.scales == nullptr)) {
                const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                for (uint32_t c = sub; c < chunks16; c += 4u) {
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                    d4[0] = zero;
                    d4[1] = zero;
                    d4[2] = zero;
                    d4[3] = zero;
                }
            } else {
                const uint8_t* row_codes =
                    hd.codes + row_id * (has_interleaved ? hd.interleaved_stride : hd.row_bytes);
                const uint8_t* row_scale =
                    has_interleaved ? (row_codes + hd.row_bytes) : (hd.scales + row_id * 2u);
                uint16_t scale_bits = 0u;
                if (sub == 0u) scale_bits = mcu_load_u16_unaligned(row_scale);
                uint4 chunk0 = make_uint4(0u, 0u, 0u, 0u);
                if (sub < chunks16) chunk0 = mcu_load_u32x4_unaligned(row_codes + sub * 16u);
                const int base_lane = static_cast<int>(threadIdx.x & 28u);
                scale_bits = static_cast<uint16_t>(__shfl(static_cast<int>(scale_bits), base_lane, 32));
                const float s = f16_bits_to_f32(scale_bits);
                if (s == 0.0f) {
                    const uint4 zero = make_uint4(0u, 0u, 0u, 0u);
                    for (uint32_t c = sub; c < chunks16; c += 4u) {
                        uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                        d4[0] = zero;
                        d4[1] = zero;
                        d4[2] = zero;
                        d4[3] = zero;
                    }
                } else {
                    if (sub < chunks16) {
                        uint4* d4 = reinterpret_cast<uint4*>(dst_base + sub * 32u);
                        d4[0] = mcu_unpack_8_nibbles_bf16(chunk0.x, s, hd.codebook);
                        d4[1] = mcu_unpack_8_nibbles_bf16(chunk0.y, s, hd.codebook);
                        d4[2] = mcu_unpack_8_nibbles_bf16(chunk0.z, s, hd.codebook);
                        d4[3] = mcu_unpack_8_nibbles_bf16(chunk0.w, s, hd.codebook);
                    }
                    for (uint32_t c = sub + 4u; c < chunks16; c += 4u) {
                        const uint4 chunk = mcu_load_u32x4_unaligned(row_codes + c * 16u);
                        uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                        d4[0] = mcu_unpack_8_nibbles_bf16(chunk.x, s, hd.codebook);
                        d4[1] = mcu_unpack_8_nibbles_bf16(chunk.y, s, hd.codebook);
                        d4[2] = mcu_unpack_8_nibbles_bf16(chunk.z, s, hd.codebook);
                        d4[3] = mcu_unpack_8_nibbles_bf16(chunk.w, s, hd.codebook);
                    }
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_qwen4_35b_batch_ple_gather(
    const ::shelf::runtime::gpu_mcu::McuMultiReqPleGatherArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    mcu_batch_ple_gather_body(
        a, blockIdx.x * (kThreads >> 2u) + (threadIdx.x >> 2u), gridDim.x * (kThreads >> 2u));
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_qwen4_35b_batch_decode_loop_step(
    ::shelf::runtime::gpu_mcu::McuMultiReqLoopStepArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    namespace mcu = ::shelf::runtime::gpu_mcu;
    const uint32_t rows = a != nullptr ? a->active_rows : 0u;
    const uint32_t step = a != nullptr ? a->cur_step : 0u;
    const uint32_t max_steps = a != nullptr ? a->max_steps : 0u;
    uint32_t used_slots = 0u;
    uint32_t used_rings = 0u;
    bool valid = a != nullptr && rows > 0u && rows <= mcu::kMultiReqPrimaryMaxConcurrency &&
                 a->stop_token_count <= mcu::kMultiReqMaxStopTokens &&
                 a->refine_max_val != nullptr && a->refine_max_id != nullptr &&
                 a->max_unique > 0u && max_steps > 0u &&
                 max_steps <= mcu::kMultiReqMaxBurstSteps && step < max_steps;
    for (uint32_t r = 0u; valid && r < rows; ++r) {
        const uint32_t slot = a->row_slot_index[r];
        valid = slot < mcu::kMultiReqMaxSlots && !(used_slots & (1u << slot)) &&
                a->row_remaining_tokens[r] != 0u && a->row_kv_steps_left[r] != 0u;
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
        if (tid == 0u && a != nullptr) {
            if (a->step_out != nullptr) {
                a->step_out->completed_rows = 0u;
                a->step_out->status_code = 1u;
            }
            if (a->loop_state != nullptr) {
                a->loop_state->steps_executed = step;
                a->loop_state->stop_reason = static_cast<uint32_t>(mcu::McuMultiReqStopReason::InvalidArgs);
                a->loop_state->status_code = 1u;
            }
            __threadfence_system();
            if (a->loop_continue_flag != nullptr) {
                __scoped_atomic_store_n(a->loop_continue_flag, 0u, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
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

    __shared__ int32_t s_sampled[mcu::kMultiReqPrimaryMaxConcurrency];
    __shared__ uint32_t s_continue_mode;
    if (tid == 0u) s_continue_mode = 0u;
    if (wave < rows && wave < mcu::kMultiReqPrimaryMaxConcurrency) {
        const float* vr = a->refine_max_val + static_cast<size_t>(wave) * a->max_unique;
        const int32_t* ir = a->refine_max_id + static_cast<size_t>(wave) * a->max_unique;
        float bv = -INFINITY;
        int32_t bi = INT32_MAX;
        for (uint32_t i = lane; i < n; i += 32u) {
            const float v = vr[i];
            const int32_t id = ir[i];
            if (id >= 0 && (__float_as_uint(v) & 0x7f800000u) != 0x7f800000u &&
                (v > bv || (v == bv && id < bi))) {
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
            s_sampled[wave] = (bi == INT32_MAX) ? -1 : bi;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t eos_mask = 0u;
        uint32_t max_tok_mask = 0u;
        bool kv_exhausted = false;
        bool dev_err = (a->error_word != nullptr && (*a->error_word) != 0u);
        for (uint32_t r = 0u; r < rows; ++r) dev_err |= s_sampled[r] < 0;
        for (uint32_t r = 0u; r < rows && r < mcu::kMultiReqPrimaryMaxConcurrency; ++r) {
            const int32_t tok = s_sampled[r];
            if (a->sampled_tokens_out != nullptr) {
                a->sampled_tokens_out[r] = tok;
            }
            const uint32_t slot_idx = a->row_slot_index[r];
            const uint32_t slot_bit = (slot_idx < 31u) ? (1u << slot_idx) : 0u;
            uint32_t flat_pos = 0u;
            if (!dev_err && a->output_ring_base != nullptr && a->output_ring_cap != 0u &&
                a->row_ring_pos[r] < a->output_ring_cap) {
                flat_pos = a->row_ring_slot[r] * a->output_ring_cap + a->row_ring_pos[r];
                a->output_ring_base[flat_pos] = tok;
            }
            if (a->loop_state != nullptr) {
                a->loop_state->step_tokens[step][r] = tok;
            }
            if (a->row_ignore_eos[r] == 0u) {
                for (uint32_t k = 0u; k < a->stop_token_count && k < mcu::kMultiReqMaxStopTokens; ++k) {
                    if (a->stop_tokens[k] == tok) {
                        eos_mask |= slot_bit;
                        break;
                    }
                }
            }
            if (a->row_remaining_tokens[r] <= 1u) {
                max_tok_mask |= slot_bit;
            }
            if (a->row_kv_steps_left[r] <= 1u) {
                kv_exhausted = true;
            }
            if (a->step_out != nullptr) {
                a->step_out->sampled[r] = tok;
                a->step_out->ring_write_pos[r] = flat_pos;
            }
        }

        const uint32_t active_after = a->active_mask & ~(eos_mask | max_tok_mask);
        const bool can_continue =
            !dev_err &&
            (step + 1u < max_steps) &&
            (eos_mask == 0u) &&
            (max_tok_mask == 0u) &&
            !kv_exhausted &&
            (a->decode_tokens_dev != nullptr) &&
            (a->decode_positions_dev != nullptr);

        if (can_continue) {
            for (uint32_t r = 0u; r < rows && r < mcu::kMultiReqPrimaryMaxConcurrency; ++r) {
                const int32_t old_tok = a->decode_tokens_dev[r];
                const int32_t next_tok = s_sampled[r];
                if (a->ple_args != nullptr) {
                    auto* ple = a->ple_args;
                    const uint32_t max_tail =
                        (ple->ngram_size > 1u && ple->ngram_size <= mcu::kMultiReqMaxPleTail)
                            ? (ple->ngram_size - 1u)
                            : 0u;
                    if (max_tail > 0u) {
                        const uint32_t cur_len = ple->prefix_tail_len[r];
                        if (cur_len < max_tail) {
                            ple->prefix_tail[r][cur_len] = old_tok;
                            ple->prefix_tail_len[r] = cur_len + 1u;
                        } else {
                            for (uint32_t t = 0u; t + 1u < max_tail; ++t) {
                                ple->prefix_tail[r][t] = ple->prefix_tail[r][t + 1u];
                            }
                            ple->prefix_tail[r][max_tail - 1u] = old_tok;
                        }
                    }
                }
                a->decode_tokens_dev[r] = next_tok;
                a->decode_positions_dev[r] += 1u;
                if (a->decode_rope_positions_dev != nullptr) {
                    a->decode_rope_positions_dev[r] += 1u;
                }
                if (a->output_ring_cap != 0u) {
                    a->row_ring_pos[r] = (a->row_ring_pos[r] + 1u) % a->output_ring_cap;
                }
                if (a->row_remaining_tokens[r] > 0u) {
                    a->row_remaining_tokens[r] -= 1u;
                }
                if (a->row_kv_steps_left[r] > 0u) {
                    a->row_kv_steps_left[r] -= 1u;
                }
            }
            a->cur_step = step + 1u;
            s_continue_mode = (a->ple_args != nullptr) ? 2u : 1u;
        } else {
            uint32_t reason = static_cast<uint32_t>(mcu::McuMultiReqStopReason::MaxSteps);
            if (dev_err) {
                reason = static_cast<uint32_t>(mcu::McuMultiReqStopReason::DeviceError);
            } else if (eos_mask != 0u) {
                reason = static_cast<uint32_t>(mcu::McuMultiReqStopReason::Eos);
            } else if (max_tok_mask != 0u) {
                reason = static_cast<uint32_t>(mcu::McuMultiReqStopReason::MaxTokens);
            } else if (kv_exhausted && (step + 1u < max_steps)) {
                reason = static_cast<uint32_t>(mcu::McuMultiReqStopReason::KvLimit);
            }
            if (a->step_out != nullptr) {
                a->step_out->completed_rows = rows;
                a->step_out->active_mask_before = a->active_mask;
                a->step_out->eos_mask = eos_mask;
                a->step_out->max_tok_mask = max_tok_mask;
                a->step_out->active_mask_after = active_after;
                a->step_out->status_code = dev_err ? 2u : 0u;
            }
            if (a->loop_state != nullptr) {
                a->loop_state->steps_executed = step + 1u;
                a->loop_state->max_steps = max_steps;
                a->loop_state->stop_reason = reason;
                a->loop_state->eos_mask = eos_mask;
                a->loop_state->max_tok_mask = max_tok_mask;
                a->loop_state->active_mask_after = active_after;
                a->loop_state->status_code = dev_err ? 2u : 0u;
            }
            __threadfence_system();
            s_continue_mode = 0u;
        }
    }
    __syncthreads();
    if (s_continue_mode == 2u) {
        mcu_batch_ple_gather_body(a->ple_args, tid >> 2u, kThreads >> 2u);
        __syncthreads();
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if (tid == 0u && a->loop_continue_flag != nullptr) {
        __scoped_atomic_store_n(
            a->loop_continue_flag, s_continue_mode != 0u ? 1u : 0u,
            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

}
}
#endif
