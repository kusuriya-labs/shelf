#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/kernels/fused/qwen4_flashnext/mcu_abi.h>
#include <shelf/kernels/fused/ple_gather.h>
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/runtime/program/device_program.h>
#include "detail/common_device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {
namespace {

using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t aux_ld32_sys(const uint32_t* p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    uint32_t v;
    asm volatile("global_load_b32 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0"
                 : "=v"(v) : "v"(p) : "memory");
    return v;
#else
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void aux_ld32x2_sys(
    const uint32_t* p0, const uint32_t* p1, uint32_t& o0, uint32_t& o1) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    uint32_t v0, v1;
    asm volatile(
        "global_load_b32 %0, %2, off scope:SCOPE_SYS\n\t"
        "global_load_b32 %1, %3, off scope:SCOPE_SYS\n\t"
        "s_wait_loadcnt 0"
        : "=&v"(v0), "=&v"(v1)
        : "v"(p0), "v"(p1)
        : "memory");
    o0 = v0;
    o1 = v1;
#else
    o0 = aux_ld32_sys(p0);
    o1 = aux_ld32_sys(p1);
#endif
}

__device__ __forceinline__ void aux_st32_sys(uint32_t* p, uint32_t v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("global_store_b32 %0, %1, off scope:SCOPE_SYS"
                 :: "v"(p), "v"(v) : "memory");
#else
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void aux_st128_sys(uint4* p, uint4 v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    u32x4_t vv = {v.x, v.y, v.z, v.w};
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS"
                 :: "v"(p), "v"(vv) : "memory");
#else
    uint64_t* const q = reinterpret_cast<uint64_t*>(p);
    __hip_atomic_store(q, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32u),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32u),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ uint4 aux_ld128_sys(const uint4* p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    u32x4_t vv;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0"
                 : "=v"(vv) : "v"(p) : "memory");
    return make_uint4(vv[0], vv[1], vv[2], vv[3]);
#else
    const uint64_t* const q = reinterpret_cast<const uint64_t*>(p);
    const uint64_t lo = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32u),
                      static_cast<uint32_t>(hi), static_cast<uint32_t>(hi >> 32u));
#endif
}

__device__ __forceinline__ void aux_ld128x3_sys(
    const uint4* p0, const uint4* p1, const uint4* p2,
    uint4& o0, uint4& o1, uint4& o2) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    u32x4_t v0, v1, v2;
    asm volatile(
        "global_load_b128 %0, %3, off scope:SCOPE_SYS\n\t"
        "global_load_b128 %1, %4, off scope:SCOPE_SYS\n\t"
        "global_load_b128 %2, %5, off scope:SCOPE_SYS\n\t"
        "s_wait_loadcnt 0"
        : "=&v"(v0), "=&v"(v1), "=&v"(v2)
        : "v"(p0), "v"(p1), "v"(p2)
        : "memory");
    o0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
    o1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
    o2 = make_uint4(v2[0], v2[1], v2[2], v2[3]);
#else
    o0 = aux_ld128_sys(p0);
    o1 = aux_ld128_sys(p1);
    o2 = aux_ld128_sys(p2);
#endif
}

__device__ __forceinline__ void aux_wait_stores() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0" ::: "memory");
#else
    __threadfence_system();
#endif
}

template <typename T>
__device__ __forceinline__ void aux_load_args_sys(const T* src, T& dst,
                                                  uint32_t tid, uint32_t threads) {
    constexpr uint32_t kWords = sizeof(T) / 4u;
    static_assert(sizeof(T) % 4u == 0u);
    static_assert(kWords <= 256u);
    const uint32_t* s = reinterpret_cast<const uint32_t*>(src);
    uint32_t* d = reinterpret_cast<uint32_t*>(&dst);
    if (tid + threads < kWords) {
        uint32_t w0 = 0u, w1 = 0u;
        aux_ld32x2_sys(s + tid, s + tid + threads, w0, w1);
        d[tid] = w0;
        d[tid + threads] = w1;
    } else if (tid < kWords) {
        d[tid] = aux_ld32_sys(s + tid);
    }
    __syncthreads();
}

__device__ __forceinline__ float aux_f16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t aux_load_nt_u32(const uint32_t* p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ void aux_set_error_word(uint32_t* error_word,
                                                   runtime::ProgramStatus status) {
    if (error_word == nullptr) return;
    uint32_t err_ok = static_cast<uint32_t>(runtime::ProgramStatus::COMPLETE);
    uint32_t err_st = static_cast<uint32_t>(status);
    asm("" : "+v"(err_ok), "+v"(err_st));
    atomicCAS(error_word, err_ok, err_st);
}

__device__ __forceinline__ bool aux_tp_wait_aborted(
    uint32_t* fg4_aborted, uint32_t* error_word, uint32_t spin) {
    if (spin >= (1u << 25u)) {
        aux_st32_sys(fg4_aborted, 1u);
        aux_wait_stores();
    } else if (aux_ld32_sys(fg4_aborted) == 0u) {
        return false;
    }
    aux_set_error_word(error_word, runtime::ProgramStatus::DISPATCH_FAILED);
    return true;
}

template <uint32_t kRows>
__device__ __forceinline__ void fn_lm_head_int8_w32_chunk(
    const Qwen4FlashNextMcuLmHeadArgs& a,
    uint32_t row_base,
    uint16_t* s_hidden,
    float* s_val,
    int32_t* s_id) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t vocab = a.vocab;
    const uint32_t vocab_off = a.vocab_offset;
    const uint32_t k = a.hidden_size;
    const uint32_t h_stride = a.hidden_row_stride;
    const uint32_t num_blocks = a.num_blocks;
    const uint32_t k_blocks = k >> 5u;

    const uint32_t total_elems = kRows * k;
    for (uint32_t idx = tid * 2u; idx < total_elems; idx += 256u * 2u) {
        const uint32_t r = idx / k;
        const uint32_t c = idx - r * k;
        uint32_t src_r = row_base + r;
        if (a.output_row_indices != nullptr) {
            const uint32_t mapped = a.output_row_indices[src_r];
            src_r = (mapped < a.max_input_rows) ? mapped : 0u;
        }
        const uint32_t pair = *reinterpret_cast<const uint32_t*>(
            a.hidden + static_cast<size_t>(src_r) * h_stride + c);
        *reinterpret_cast<uint32_t*>(s_hidden + idx) = pair;
    }
    __syncthreads();

    float best_v[kRows];
    int32_t best_id[kRows];
#pragma unroll
    for (uint32_t r = 0u; r < kRows; ++r) {
        best_v[r] = -INFINITY;
        best_id[r] = INT32_MAX;
    }

    const uint32_t stride_rows = num_blocks * 8u;
    for (uint32_t vrow = blockIdx.x * 8u + warp; vrow < vocab; vrow += stride_rows) {
        const uint8_t* code_row = a.codes + static_cast<size_t>(vrow) * k;
        const uint16_t* scale_row = a.scales + static_cast<size_t>(vrow) * k_blocks;
        float acc[kRows];
#pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) acc[r] = 0.0f;

        uint32_t offset = lane * 4u;
        uint32_t packed = aux_load_nt_u32(reinterpret_cast<const uint32_t*>(code_row + offset));
        uint16_t scale_bits = scale_row[offset >> 5u];
        for (uint32_t base = 0u; base < k; base += 128u) {
            uint32_t next_packed = 0u;
            uint16_t next_scale_bits = 0u;
            if (base + 128u < k) {
                const uint32_t next_off = offset + 128u;
                next_packed = aux_load_nt_u32(
                    reinterpret_cast<const uint32_t*>(code_row + next_off));
                next_scale_bits = scale_row[next_off >> 5u];
            }
            const float scale = aux_f16_to_f32(scale_bits);
            const float w0 = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * scale;
            const float w1 = static_cast<float>(static_cast<int8_t>((packed >> 8u) & 0xFFu)) * scale;
            const float w2 = static_cast<float>(static_cast<int8_t>((packed >> 16u) & 0xFFu)) * scale;
            const float w3 = static_cast<float>(static_cast<int8_t>((packed >> 24u) & 0xFFu)) * scale;
#pragma unroll
            for (uint32_t r = 0u; r < kRows; ++r) {
                const uint2 hpair = *reinterpret_cast<const uint2*>(s_hidden + r * k + offset);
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

        const int32_t vid = static_cast<int32_t>(vocab_off + vrow);
#pragma unroll
        for (uint32_t r = 0u; r < kRows; ++r) {
            float sum = acc[r];
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                sum += __shfl_xor(sum, off, 32);
            }
            if (lane == 0u) {
                if (qwen4_flashnext_mcu_better(sum, vid, best_v[r], best_id[r])) {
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
            if (qwen4_flashnext_mcu_better(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            const size_t dst = static_cast<size_t>(row_base + warp) * num_blocks + blockIdx.x;
            a.block_max_val[dst] = bv;
            a.block_max_id[dst] = (bi == INT32_MAX) ? -1 : bi;
        }
    }
}

__device__ __forceinline__ void aux_copy_u16_vec(
    uint16_t* dst, const uint16_t* src, uint32_t elems, uint32_t tid, uint32_t stride) {
    if ((elems & 7u) == 0u &&
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        const uint32_t n8 = elems >> 3u;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = tid; i < n8; i += stride) d4[i] = s4[i];
    } else {
        for (uint32_t i = tid; i < elems; i += stride) dst[i] = src[i];
    }
}

}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_flashnext_lm_head_int8_w32(
    const Qwen4FlashNextMcuLmHeadArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    alignas(16) __shared__ uint8_t a_buf[sizeof(Qwen4FlashNextMcuLmHeadArgs)];
    auto& a = *reinterpret_cast<Qwen4FlashNextMcuLmHeadArgs*>(a_buf);
    alignas(16) __shared__ uint16_t s_hidden[4u * kQwen4FlashNextHidden];
    __shared__ float s_val[4u * 8u];
    __shared__ int32_t s_id[4u * 8u];

    if (in_args != nullptr) {
        aux_load_args_sys(in_args, a, threadIdx.x, 256u);
        if (a.rows >= 1u && a.rows <= kQwen4FlashNextVerifyMaxM &&
            a.vocab > 0u && a.hidden_size == kQwen4FlashNextHidden &&
            a.hidden_row_stride >= a.hidden_size && (a.hidden_row_stride & 3u) == 0u &&
            a.num_blocks > 0u && a.num_blocks == gridDim.x &&
            a.hidden != nullptr && a.codes != nullptr && a.scales != nullptr &&
            a.block_max_val != nullptr && a.block_max_id != nullptr) {
            if (a.output_hidden_out != nullptr && blockIdx.x == 0u) {
                for (uint32_t m = 0u; m < a.rows; ++m) {
                    uint32_t src_r = m;
                    if (a.output_row_indices != nullptr) {
                        const uint32_t mapped = a.output_row_indices[m];
                        src_r = (mapped < a.max_input_rows) ? mapped : 0u;
                    }
                    aux_copy_u16_vec(
                        a.output_hidden_out + static_cast<size_t>(m) * a.hidden_size,
                        a.hidden + static_cast<size_t>(src_r) * a.hidden_row_stride,
                        a.hidden_size, threadIdx.x, 256u);
                }
            }
            uint32_t r0 = 0u;
            while (r0 + 4u <= a.rows) {
                fn_lm_head_int8_w32_chunk<4u>(a, r0, s_hidden, s_val, s_id);
                r0 += 4u;
                if (r0 < a.rows) __syncthreads();
            }
            const uint32_t rem = a.rows - r0;
            if (rem == 3u) {
                fn_lm_head_int8_w32_chunk<3u>(a, r0, s_hidden, s_val, s_id);
            } else if (rem == 2u) {
                fn_lm_head_int8_w32_chunk<2u>(a, r0, s_hidden, s_val, s_id);
            } else if (rem == 1u) {
                fn_lm_head_int8_w32_chunk<1u>(a, r0, s_hidden, s_val, s_id);
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_flashnext_tp_argmax_p2p(
    const Qwen4FlashNextMcuTpArgmaxArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    alignas(16) __shared__ uint8_t a_buf[sizeof(Qwen4FlashNextMcuTpArgmaxArgs)];
    auto& a = *reinterpret_cast<Qwen4FlashNextMcuTpArgmaxArgs*>(a_buf);
    __shared__ float s_val[256];
    __shared__ int32_t s_id[256];
    __shared__ float s_row_val[kQwen4FlashNextVerifyMaxM];
    __shared__ int32_t s_row_id[kQwen4FlashNextVerifyMaxM];
    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_aborted;

    const uint32_t tid = threadIdx.x;
    if (in_args != nullptr) {
        aux_load_args_sys(in_args, a, tid, 256u);
        if (a.rows >= 1u && a.rows <= kQwen4FlashNextVerifyMaxM &&
            a.num_blocks > 0u && a.block_max_val != nullptr && a.block_max_id != nullptr &&
            a.out_tokens != nullptr) {
            for (uint32_t r = 0u; r < a.rows; ++r) {
                const float* bv_row = a.block_max_val + static_cast<size_t>(r) * a.num_blocks;
                const int32_t* bi_row = a.block_max_id + static_cast<size_t>(r) * a.num_blocks;
                float best = -INFINITY;
                int32_t best_id = INT32_MAX;
                for (uint32_t b = tid; b < a.num_blocks; b += 256u) {
                    const float v = bv_row[b];
                    const int32_t id = bi_row[b];
                    if (qwen4_flashnext_mcu_better(v, id, best, best_id)) {
                        best = v;
                        best_id = id;
                    }
                }
                s_val[tid] = best;
                s_id[tid] = best_id;
                __syncthreads();
                for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
                    if (tid < stride) {
                        const float ov = s_val[tid + stride];
                        const int32_t oi = s_id[tid + stride];
                        if (qwen4_flashnext_mcu_better(ov, oi, s_val[tid], s_id[tid])) {
                            s_val[tid] = ov;
                            s_id[tid] = oi;
                        }
                    }
                    __syncthreads();
                }
                if (tid == 0u) {
                    s_row_val[r] = s_val[0];
                    s_row_id[r] = (s_id[0] == INT32_MAX) ? -1 : s_id[0];
                }
                __syncthreads();
            }

            if (a.tp_size <= 1u) {
                if (tid < a.rows) {
                    const int32_t best_id = s_row_id[tid];
                    a.out_tokens[tid] = best_id;
                    if (a.out_tokens_host != nullptr) {
                        aux_st32_sys(reinterpret_cast<uint32_t*>(a.out_tokens_host + tid),
                                     static_cast<uint32_t>(best_id));
                    }
                }
                aux_wait_stores();
            } else if ((a.tp_size == 2u || a.tp_size == 4u) &&
                       a.tp_rank < a.tp_size &&
                       a.fg4_seq != nullptr && a.fg4_aborted != nullptr) {
                constexpr uint64_t kRankStrideU4 = 64ull * 512ull;
                const uint64_t kSlotStrideU4 = static_cast<uint64_t>(a.tp_size) * kRankStrideU4;
                const uint32_t self_rank = a.tp_rank;

                if (tid == 0u) {
                    s_seq = a.fg4_seq[0] + 1u;
                    s_aborted = 0u;
                }
                __syncthreads();
                const uint32_t seq = s_seq;
                const uint32_t slot = seq & 3u;

                if (tid < a.rows) {
                    const uint4 payload = make_uint4(
                        __float_as_uint(s_row_val[tid]),
                        static_cast<uint32_t>(s_row_id[tid]),
                        0u, 0u);
                    const uint64_t dst_u4 =
                        static_cast<uint64_t>(slot) * kSlotStrideU4 +
                        static_cast<uint64_t>(self_rank) * kRankStrideU4 +
                        kQwen4FlashNextMcuArgmaxOffsetU4 + tid;
                    for (uint32_t rk = 0u; rk < a.tp_size; ++rk) {
                        if (rk == self_rank) continue;
                        uint4* dst_peer = reinterpret_cast<uint4*>(a.fg4_inbox[rk]) + dst_u4;
                        aux_st128_sys(dst_peer, payload);
                    }
                    aux_wait_stores();
                }
                __syncthreads();

                if (tid == 0u) {
                    const uint64_t row_slot_base = static_cast<uint64_t>(slot) * a.tp_size;
                    const uint64_t send_flag_idx = (row_slot_base + self_rank) * 16u;
                    for (uint32_t rk = 0u; rk < a.tp_size; ++rk) {
                        if (rk == self_rank) continue;
                        aux_st32_sys(a.fg4_flags[rk] + send_flag_idx, seq);
                    }
                    aux_wait_stores();
                    uint32_t spin = 0u;
                    uint32_t* my_flags = a.fg4_flags[self_rank];
                    for (uint32_t rk = 0u; rk < a.tp_size; ++rk) {
                        if (rk == self_rank) continue;
                        uint32_t* fptr = my_flags + (row_slot_base + rk) * 16u;
                        while (aux_ld32_sys(fptr) != seq) {
                            if ((++spin & 63u) == 0u &&
                                aux_tp_wait_aborted(a.fg4_aborted, a.error_word, spin)) {
                                s_aborted = 1u;
                                break;
                            }
                            __builtin_amdgcn_s_sleep(1);
                        }
                        if (s_aborted != 0u) break;
                    }
                    if (s_aborted == 0u) {
                        a.fg4_seq[0] = seq;
                    }
                }
                __syncthreads();

                if (s_aborted == 0u && tid < a.rows) {
                    const uint4* my_inbox4 = reinterpret_cast<const uint4*>(a.fg4_inbox[self_rank]);
                    const uint64_t base_u4 =
                        static_cast<uint64_t>(slot) * kSlotStrideU4 +
                        kQwen4FlashNextMcuArgmaxOffsetU4 + tid;
                    const uint4 self_v = make_uint4(
                        __float_as_uint(s_row_val[tid]),
                        static_cast<uint32_t>(s_row_id[tid]),
                        0u, 0u);
                    float best = -INFINITY;
                    int32_t best_id = INT32_MAX;
                    auto fold = [&](const uint4 pv) {
                        const float v = __uint_as_float(pv.x);
                        const int32_t id = static_cast<int32_t>(pv.y);
                        if (qwen4_flashnext_mcu_better(v, id, best, best_id)) {
                            best = v;
                            best_id = id;
                        }
                    };
                    if (a.tp_size == 2u) {
                        const uint32_t peer = self_rank ^ 1u;
                        const uint4 pv = aux_ld128_sys(
                            my_inbox4 + base_u4 + static_cast<uint64_t>(peer) * kRankStrideU4);
                        fold(self_v);
                        fold(pv);
                    } else {
                        const uint32_t rk0 = (self_rank == 0u) ? 1u : 0u;
                        const uint32_t rk1 = (self_rank <= 1u) ? 2u : 1u;
                        const uint32_t rk2 = (self_rank <= 2u) ? 3u : 2u;
                        const uint4* const b = my_inbox4 + base_u4;
                        uint4 v0, v1, v2;
                        aux_ld128x3_sys(b + static_cast<uint64_t>(rk0) * kRankStrideU4,
                                        b + static_cast<uint64_t>(rk1) * kRankStrideU4,
                                        b + static_cast<uint64_t>(rk2) * kRankStrideU4,
                                        v0, v1, v2);
                        fold(self_v);
                        fold(v0);
                        fold(v1);
                        fold(v2);
                    }
                    const int32_t out_id = (best_id == INT32_MAX) ? -1 : best_id;
                    a.out_tokens[tid] = out_id;
                    if (a.out_tokens_host != nullptr) {
                        aux_st32_sys(reinterpret_cast<uint32_t*>(a.out_tokens_host + tid),
                                     static_cast<uint32_t>(out_id));
                    }
                }
                aux_wait_stores();
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_flashnext_mtp_batch_rollback(
    const Qwen4FlashNextMcuBatchRollbackArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    alignas(16) __shared__ uint8_t a_buf[sizeof(Qwen4FlashNextMcuBatchRollbackArgs)];
    auto& a = *reinterpret_cast<Qwen4FlashNextMcuBatchRollbackArgs*>(a_buf);
    const uint32_t tid = threadIdx.x;
    if (in_args != nullptr) {
        aux_load_args_sys(in_args, a, tid, 256u);
        const uint32_t entry_idx = blockIdx.y;
        const uint32_t bx = blockIdx.x;
        if (entry_idx < a.count && entry_idx < kQwen4FlashNextMcuBatchMaxEntries) {
            const uint32_t slot = a.slots[entry_idx];
            const uint32_t gdn_conv_row = a.gdn_conv_rows[entry_idx];
            const uint32_t qsa_row = a.qsa_rows[entry_idx];
            const uint32_t flags = a.entry_flags[entry_idx];
            if (bx < 48u) {
                if ((flags & 1u) != 0u && a.gdn_conv_base != nullptr &&
                    a.gdn_hist_conv_base != nullptr && a.gdn_conv_slot_stride != 0u) {
                    const uint64_t n = a.gdn_conv_slot_stride;
                    uint16_t* dst = a.gdn_conv_base +
                        static_cast<uint64_t>(slot) * a.gdn_conv_slot_stride;
                    const uint16_t* src = a.gdn_hist_conv_base +
                        static_cast<uint64_t>(gdn_conv_row) * a.gdn_hist_row_stride;
                    const uint64_t gtid = static_cast<uint64_t>(bx) * 256u + tid;
                    const uint64_t gstride = 48ull * 256ull;
                    if ((n & 7u) == 0u &&
                        ((reinterpret_cast<uintptr_t>(dst) |
                          reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
                        const uint64_t n8 = n >> 3u;
                        uint4* d4 = reinterpret_cast<uint4*>(dst);
                        const uint4* s4 = reinterpret_cast<const uint4*>(src);
                        for (uint64_t i = gtid; i < n8; i += gstride) d4[i] = s4[i];
                    } else {
                        for (uint64_t i = gtid; i < n; i += gstride) dst[i] = src[i];
                    }
                }
            } else if (bx < 48u + a.qsa_num_states) {
                const uint32_t state_idx = bx - 48u;
                if ((flags & 2u) != 0u && a.qsa_partial_base != nullptr &&
                    a.qsa_hist_partial != nullptr && a.qsa_pool_count_base != nullptr &&
                    a.qsa_partial_count_base != nullptr && a.qsa_hist_counts != nullptr) {
                    const uint32_t elems = a.qsa_partial_elems;
                    const uint16_t* src_partial =
                        a.qsa_hist_partial +
                        static_cast<uint64_t>(state_idx) * a.qsa_hist_partial_state_stride +
                        static_cast<uint64_t>(qsa_row) * elems;
                    uint16_t* dst_partial =
                        a.qsa_partial_base +
                        static_cast<uint64_t>(slot) * a.qsa_partial_slot_stride +
                        static_cast<uint64_t>(state_idx) * a.qsa_partial_layer_stride;
                    aux_copy_u16_vec(dst_partial, src_partial, elems, tid, 256u);
                    if (tid == 0u) {
                        const uint32_t* src_counts =
                            a.qsa_hist_counts +
                            static_cast<uint64_t>(state_idx) * a.qsa_hist_count_state_stride +
                            static_cast<uint64_t>(qsa_row) * 2u;
                        const uint64_t count_off =
                            static_cast<uint64_t>(slot) * a.qsa_count_slot_stride +
                            static_cast<uint64_t>(state_idx) * a.qsa_count_layer_stride;
                        a.qsa_pool_count_base[count_off] = src_counts[0];
                        a.qsa_partial_count_base[count_off] = src_counts[1];
                    }
                }
            } else {
                const uint32_t ple_idx = bx - (48u + a.qsa_num_states);
                if ((flags & 2u) != 0u && ple_idx < a.ple_num_states &&
                    a.ple_base != nullptr && a.ple_hist_store != nullptr &&
                    a.ple_history_elems != 0u) {
                    const uint32_t elems = a.ple_history_elems;
                    const uint16_t* src =
                        a.ple_hist_store +
                        static_cast<uint64_t>(ple_idx) * a.ple_hist_state_stride +
                        static_cast<uint64_t>(qsa_row) * elems;
                    uint16_t* dst =
                        a.ple_base +
                        static_cast<uint64_t>(slot) * a.ple_slot_stride +
                        static_cast<uint64_t>(ple_idx) * a.ple_layer_stride;
                    aux_copy_u16_vec(dst, src, elems, tid, 256u);
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_qwen4_flashnext_mtp_batch_gdn_commit(
    const Qwen4FlashNextMcuBatchGdnCommitArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    alignas(16) __shared__ uint8_t a_buf[sizeof(Qwen4FlashNextMcuBatchGdnCommitArgs)];
    auto& a = *reinterpret_cast<Qwen4FlashNextMcuBatchGdnCommitArgs*>(a_buf);
    const uint32_t tid = threadIdx.x;
    if (in_args != nullptr) {
        aux_load_args_sys(in_args, a, tid, 128u);
        constexpr uint32_t kVTile = 32u;
        constexpr uint32_t kWk = 128u;
        constexpr uint32_t kWarps = 4u;
        constexpr uint32_t kV4 = kVTile / 4u;
        constexpr uint32_t kRowsPerWave = kWk / kWarps;
        constexpr uint32_t kKStride = 32u / kV4;
        constexpr uint32_t kReps = kRowsPerWave / kKStride;

        const uint32_t hv = a.head_v;
        const uint32_t vgroups = hv >= kVTile ? hv / kVTile : 1u;
        const uint32_t vg = blockIdx.x % vgroups;
        const uint32_t v_head = blockIdx.x / vgroups;
        const uint32_t req_idx = blockIdx.y;
        const uint32_t li = blockIdx.z;

        if (a.head_k == kWk && hv > 0u && (hv % kVTile) == 0u &&
            v_head < a.num_v_heads && req_idx < a.count &&
            req_idx < kQwen4FlashNextMcuBatchMaxEntries && li < a.num_gdn_states &&
            a.recurrent_state != nullptr && a.compact_delta != nullptr &&
            a.compact_k != nullptr && a.compact_a != nullptr) {
            const uint32_t slot = a.slots[req_idx];
            const uint32_t row_begin = a.row_begins[req_idx];
            const uint32_t req_rows = a.row_counts[req_idx];
            if (slot < a.max_sequences && req_rows > 0u &&
                static_cast<uint64_t>(row_begin) + req_rows <= a.compact_row_capacity) {
                const uint32_t lane = tid & 31u;
                const uint32_t warp = tid >> 5u;
                const uint32_t lane_v4 = lane & (kV4 - 1u);
                const uint32_t lane_k = lane / kV4;
                const uint32_t v0 = vg * kVTile;
                const uint32_t k_wave_base = warp * kRowsPerWave;

                const uint64_t vdim = static_cast<uint64_t>(a.num_v_heads) * hv;
                const uint64_t qkdim = static_cast<uint64_t>(a.num_v_heads) * kWk;
                const uint64_t dbase = static_cast<uint64_t>(li) * a.compact_delta_layer_stride;
                const uint64_t kbase = static_cast<uint64_t>(li) * a.compact_k_layer_stride;
                const uint64_t abase = static_cast<uint64_t>(li) * a.compact_a_layer_stride;
                const bool anchor_written =
                    a.anchor_write != 0u &&
                    a.compact_a[abase + static_cast<size_t>(row_begin) * a.num_v_heads + v_head] < 0.0f;
                if (!(anchor_written && req_rows == 1u)) {
                    float* const state_head = a.recurrent_state +
                        static_cast<uint64_t>(slot) * a.recurrent_slot_stride +
                        static_cast<uint64_t>(li) * a.recurrent_layer_stride +
                        static_cast<uint64_t>(v_head) * kWk * hv +
                        v0 + lane_v4 * 4u;
                    float4 s_reg[kReps];
#pragma unroll
                    for (uint32_t r = 0u; r < kReps; ++r) {
                        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                        s_reg[r] = *reinterpret_cast<const float4*>(
                            state_head + static_cast<size_t>(kk) * hv);
                    }
                    for (uint32_t i = anchor_written ? 1u : 0u; i < req_rows; ++i) {
                        const uint32_t row = row_begin + i;
                        const float egv = a.compact_a[
                            abase + static_cast<size_t>(row) * a.num_v_heads + v_head];
                        const float* dp = a.compact_delta + dbase +
                            static_cast<size_t>(row) * vdim +
                            static_cast<size_t>(v_head) * hv + v0 + lane_v4 * 4u;
                        float4 dl;
                        if ((reinterpret_cast<uintptr_t>(dp) & 15u) == 0u) {
                            dl = *reinterpret_cast<const float4*>(dp);
                        } else {
                            dl.x = dp[0];
                            dl.y = dp[1];
                            dl.z = dp[2];
                            dl.w = dp[3];
                        }
                        const float kl = a.compact_k[
                            kbase + static_cast<size_t>(row) * qkdim +
                            static_cast<size_t>(v_head) * kWk + tid];
#pragma unroll
                        for (uint32_t r = 0u; r < kReps; ++r) {
                            const float kr = __shfl(kl, r * kKStride + lane_k);
                            s_reg[r].x = __fmaf_rn(s_reg[r].x, egv, kr * dl.x);
                            s_reg[r].y = __fmaf_rn(s_reg[r].y, egv, kr * dl.y);
                            s_reg[r].z = __fmaf_rn(s_reg[r].z, egv, kr * dl.z);
                            s_reg[r].w = __fmaf_rn(s_reg[r].w, egv, kr * dl.w);
                        }
                    }
#pragma unroll
                    for (uint32_t r = 0u; r < kReps; ++r) {
                        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                        *reinterpret_cast<float4*>(
                            state_head + static_cast<size_t>(kk) * hv) = s_reg[r];
                    }
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_flashnext_mtp_batch_copy_hidden(
    const Qwen4FlashNextMcuBatchCopyHiddenArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    alignas(16) __shared__ uint8_t a_buf[sizeof(Qwen4FlashNextMcuBatchCopyHiddenArgs)];
    auto& a = *reinterpret_cast<Qwen4FlashNextMcuBatchCopyHiddenArgs*>(a_buf);
    const uint32_t tid = threadIdx.x;
    if (in_args != nullptr) {
        aux_load_args_sys(in_args, a, tid, 256u);
        const uint32_t idx = blockIdx.y;
        if (idx < a.count && idx < kQwen4FlashNextMcuBatchMaxEntries) {
            const uint8_t* src = a.srcs[idx];
            uint8_t* dst = a.dsts[idx];
            const uint32_t bytes = a.bytes[idx];
            if (src != nullptr && dst != nullptr && bytes > 0u) {
                const uint32_t gtid = blockIdx.x * 256u + tid;
                const uint32_t gstride = gridDim.x * 256u;
                if ((bytes & 15u) == 0u &&
                    ((reinterpret_cast<uintptr_t>(src) |
                      reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u) {
                    const uint32_t n16 = bytes >> 4u;
                    const uint4* s4 = reinterpret_cast<const uint4*>(src);
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    for (uint32_t i = gtid; i < n16; i += gstride) d4[i] = s4[i];
                } else {
                    for (uint32_t i = gtid; i < bytes; i += gstride) dst[i] = src[i];
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_flashnext_lm_head_exl3(
    const Qwen4FlashNextMcuLmHeadExl3Args* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    alignas(16) __shared__ uint8_t a_buf[sizeof(Qwen4FlashNextMcuLmHeadExl3Args)];
    auto& a = *reinterpret_cast<Qwen4FlashNextMcuLmHeadExl3Args*>(a_buf);
    alignas(16) __shared__ uint32_t s_q[kQwen4FlashNextVerifyMaxM * 16u * 32u];
    alignas(16) __shared__ float s_scale[kQwen4FlashNextVerifyMaxM * 16u];
    alignas(16) __shared__ float s_accum[kQwen4FlashNextVerifyMaxM * 128u];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;

    if (in_args != nullptr) {
        aux_load_args_sys(in_args, a, tid, 256u);
        if (a.rows >= 1u && a.rows <= kQwen4FlashNextVerifyMaxM &&
            a.vocab > 0u && (a.vocab % 128u) == 0u &&
            a.hidden_size == kQwen4FlashNextHidden &&
            a.hidden_row_stride >= a.hidden_size && (a.hidden_row_stride & 3u) == 0u &&
            a.num_blocks > 0u && a.num_blocks == gridDim.x &&
            a.hidden != nullptr && a.trellis != nullptr && a.suh != nullptr &&
            a.svh != nullptr && a.block_max_val != nullptr && a.block_max_id != nullptr) {
            const uint32_t m_cnt_u = flashnext_detail::uniform_u32(a.rows);
            const uint32_t n_blocks = a.vocab >> 7u;
            const uint32_t n_tiles_total = a.vocab >> 4u;
            constexpr uint32_t kKChunks = kQwen4FlashNextHidden >> 7u;
            constexpr uint32_t kKTilesTotal = kQwen4FlashNextHidden >> 4u;
            const bool nm_u = flashnext_detail::uniform_bool(a.nmajor != 0u);
            const bool has_rblocks = a.rate_blocks != nullptr;
            const auto* rblocks =
                static_cast<const ::shelf::quantization::exl3::RateBlock*>(a.rate_blocks);

            if (a.output_hidden_out != nullptr && blockIdx.x == 0u) {
                for (uint32_t m = 0u; m < m_cnt_u; ++m) {
                    uint32_t src_r = m;
                    if (a.output_row_indices != nullptr) {
                        const uint32_t mapped = a.output_row_indices[m];
                        src_r = (mapped < a.max_input_rows) ? mapped : 0u;
                    }
                    aux_copy_u16_vec(
                        a.output_hidden_out + static_cast<size_t>(m) * a.hidden_size,
                        a.hidden + static_cast<size_t>(src_r) * a.hidden_row_stride,
                        a.hidden_size, tid, 256u);
                }
            }

            for (uint32_t m = 0u; m < m_cnt_u; ++m) {
                uint32_t src_r = m;
                if (a.output_row_indices != nullptr) {
                    const uint32_t mapped = a.output_row_indices[m];
                    src_r = (mapped < a.max_input_rows) ? mapped : 0u;
                }
                const bf16_t* src_row = reinterpret_cast<const bf16_t*>(
                    a.hidden + static_cast<size_t>(src_r) * a.hidden_row_stride);
                for (uint32_t kc = warp; kc < kKChunks; kc += 8u) {
                    flashnext_detail::quantize_128_chunk_suh(
                        src_row, nullptr, a.suh, kc, lane, true,
                        s_q + (m * kKChunks + kc) * 32u,
                        s_scale + m * kKChunks + kc);
                }
            }
            __syncthreads();

            float best_v[2] = {-INFINITY, -INFINITY};
            int32_t best_id[2] = {INT32_MAX, INT32_MAX};
            const uint32_t rm = (lane16 < m_cnt_u) ? lane16 : 0u;
            const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;

            for (uint32_t nb = blockIdx.x; nb < n_blocks; nb += a.num_blocks) {
                const uint32_t* trellis_base = a.trellis;
                uint32_t rate_x2 = a.rate_x2;
                uint32_t local_nt_base = nb * 8u;
                if (has_rblocks) {
                    const auto& rb = rblocks[nb];
                    trellis_base = a.trellis + rb.word_offset;
                    rate_x2 = rb.rate_x2;
                    local_nt_base = 0u;
                }
                const uint32_t rate_u = flashnext_detail::uniform_u32(rate_x2);
                const uint32_t local_nt = local_nt_base + warp;
                const uint32_t kWords = 4u * rate_u;
                const uint32_t kt_stride = nm_u ? kWords : (n_tiles_total * kWords);
                const uint64_t base_tile = nm_u
                    ? (static_cast<uint64_t>(local_nt) * kKTilesTotal)
                    : static_cast<uint64_t>(local_nt);
                flashnext_detail::ConstGlobalPtr<uint32_t> wp =
                    flashnext_detail::as_global(trellis_base) + base_tile * kWords;
                uint32_t step_v = kt_stride;
                asm("" : "+v"(step_v));

                flashnext_detail::f32x8_t acc{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (uint32_t kc = 0u; kc < kKChunks; ++kc) {
                    const float row_scale = s_scale[rm * kKChunks + kc];
                    const uint32_t q_chunk_base = (rm * kKChunks + kc) * 32u + lane_high * 2u;
                    flashnext_detail::int32x8_t acci{0, 0, 0, 0, 0, 0, 0, 0};
                    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u;
#pragma clang loop unroll(disable)
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        flashnext_detail::int32x2_t a_tile;
                        if (rate_u == 10u) {
                            if ((ks & 3u) == 0u) {
                                uint32_t w[5];
                                flashnext_detail::load4_rate10(wp + lane, step_v, lane, true, w);
                                wp += static_cast<uint64_t>(step_v) * 4u;
                                w0 = w[0]; w1 = w[1]; w2 = w[2]; w3 = w[3]; w4 = w[4];
                            }
                            a_tile = flashnext_detail::decode_exl3_tile_a_rate10_step<false>(
                                w0, w1, lane, (ks & 3u) << 3u);
                            w0 = w1; w1 = w2; w2 = w3; w3 = w4;
                        } else if (rate_u == 12u) {
                            if ((ks & 1u) == 0u) {
                                uint32_t w[3];
                                flashnext_detail::load2_rate12(
                                    wp + lane, step_v, lane_high, nm_u, true, w);
                                wp += static_cast<uint64_t>(step_v) * 2u;
                                w0 = w[0]; w1 = w[1]; w2 = w[2];
                            }
                            a_tile = flashnext_detail::decode_exl3_tile_a_rate12_step<false>(
                                w0, w1, lane, (ks & 1u) << 4u);
                            w0 = w1; w1 = w2;
                        } else {
                            uint32_t rate_v = rate_u;
                            asm("" : "+v"(rate_v));
                            a_tile = flashnext_detail::decode_exl3_tile_a(wp, rate_v, lane);
                            wp += step_v;
                        }
                        const flashnext_detail::u32x2_t bv = *reinterpret_cast<const flashnext_detail::u32x2_t*>(
                            s_q + q_chunk_base + ks * 4u);
                        const flashnext_detail::int32x2_t b_tile{
                            static_cast<int32_t>(bv[0]), static_cast<int32_t>(bv[1])};
#if defined(__gfx1200__) || defined(__gfx1201__)
                        acci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                            true, a_tile, true, b_tile, acci, false);
#endif
                    }
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        acc[j] += static_cast<float>(acci[j]) * row_scale;
                    }
                }

                if (lane16 < m_cnt_u) {
                    float* dst = s_accum + static_cast<size_t>(lane16) * 128u +
                                 warp * 16u + lane_high * 8u;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        dst[j] = acc[j] * grid_step;
                    }
                }
                __syncthreads();

                const uint32_t col_base = nb * 128u + lane * 4u;
                const float sv0 = flashnext_detail::f16_bits_to_f32(a.svh[col_base + 0u]);
                const float sv1 = flashnext_detail::f16_bits_to_f32(a.svh[col_base + 1u]);
                const float sv2 = flashnext_detail::f16_bits_to_f32(a.svh[col_base + 2u]);
                const float sv3 = flashnext_detail::f16_bits_to_f32(a.svh[col_base + 3u]);
                const int32_t id0 = static_cast<int32_t>(a.vocab_offset + col_base + 0u);
                const int32_t id1 = id0 + 1;
                const int32_t id2 = id0 + 2;
                const int32_t id3 = id0 + 3;

                for (uint32_t slot = 0u; slot < 2u; ++slot) {
                    const uint32_t m = slot * 8u + warp;
                    if (m < m_cnt_u) {
                        const float* yp = s_accum + static_cast<size_t>(m) * 128u;
                        float v0 = yp[lane * 4u + 0u];
                        float v1 = yp[lane * 4u + 1u];
                        float v2 = yp[lane * 4u + 2u];
                        float v3 = yp[lane * 4u + 3u];
                        exl3_detail::fwht128(v0, v1, v2, v3, lane);
                        v0 = (v0 * flashnext_detail::kInvSqrt128) * sv0;
                        v1 = (v1 * flashnext_detail::kInvSqrt128) * sv1;
                        v2 = (v2 * flashnext_detail::kInvSqrt128) * sv2;
                        v3 = (v3 * flashnext_detail::kInvSqrt128) * sv3;
                        auto upd = [&](float val, int32_t vid) {
                            if (qwen4_flashnext_mcu_better(val, vid, best_v[slot], best_id[slot])) {
                                best_v[slot] = val;
                                best_id[slot] = vid;
                            }
                        };
                        upd(v0, id0);
                        upd(v1, id1);
                        upd(v2, id2);
                        upd(v3, id3);
                    }
                }
                __syncthreads();
            }

            for (uint32_t slot = 0u; slot < 2u; ++slot) {
                const uint32_t m = slot * 8u + warp;
                if (m < m_cnt_u) {
                    float bv = best_v[slot];
                    int32_t bi = best_id[slot];
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) {
                        const float ov = __shfl_xor(bv, o, 32);
                        const int32_t oi = __shfl_xor(bi, o, 32);
                        if (qwen4_flashnext_mcu_better(ov, oi, bv, bi)) {
                            bv = ov;
                            bi = oi;
                        }
                    }
                    if (lane == 0u) {
                        const size_t dst = static_cast<size_t>(m) * a.num_blocks + blockIdx.x;
                        a.block_max_val[dst] = bv;
                        a.block_max_id[dst] = (bi == INT32_MAX) ? -1 : bi;
                    }
                }
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

__device__ __forceinline__ uint16_t aux_load_u16_unaligned(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8u);
}

__device__ __forceinline__ uint4 aux_load_u32x4_unaligned(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(p);
        return make_uint4(p32[0], p32[1], p32[2], p32[3]);
    }
    uint32_t w[4];
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        const uint8_t* q = p + k * 4u;
        w[k] = static_cast<uint32_t>(q[0]) |
               (static_cast<uint32_t>(q[1]) << 8u) |
               (static_cast<uint32_t>(q[2]) << 16u) |
               (static_cast<uint32_t>(q[3]) << 24u);
    }
    return make_uint4(w[0], w[1], w[2], w[3]);
}

__device__ __forceinline__ uint4 aux_unpack_8_nibbles_bf16(
    uint32_t word, float scale, const float codebook[16]) {
    auto pack2 = [&](uint32_t c0, uint32_t c1) -> uint32_t {
        const float v0 = codebook[c0] * scale;
        const float v1 = codebook[c1] * scale;
        const uint16_t b0 = __builtin_bit_cast(uint16_t, __float2bfloat16(v0));
        const uint16_t b1 = __builtin_bit_cast(uint16_t, __float2bfloat16(v1));
        return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u);
    };
    return make_uint4(
        pack2((word >> 0u) & 0xFu, (word >> 4u) & 0xFu),
        pack2((word >> 8u) & 0xFu, (word >> 12u) & 0xFu),
        pack2((word >> 16u) & 0xFu, (word >> 20u) & 0xFu),
        pack2((word >> 24u) & 0xFu, (word >> 28u) & 0xFu));
}

__device__ __forceinline__ void fn_ple_gather_body(
    const ::shelf::runtime::gpu_mcu::McuMultiReqPleGatherArgs* a,
    uint32_t start_pair,
    uint32_t stride_pairs) {
    if (a == nullptr || a->ngram_heads == nullptr || a->current_tokens == nullptr ||
        a->output == nullptr || a->rows == 0u ||
        a->rows > kQwen4FlashNextVerifyMaxM ||
        a->head_count == 0u || a->head_count > ::shelf::runtime::gpu_mcu::kMultiReqMaxPleHeads ||
        a->heads_per_ngram == 0u || a->ngram_size < 2u ||
        a->ngram_size > ::shelf::runtime::gpu_mcu::kMultiReqMaxPleTail ||
        uint64_t{a->heads_per_ngram} * (a->ngram_size - 1u) != a->head_count) {
        return;
    }
    const uint32_t total_pairs = a->rows * a->head_count;
    const uint32_t sub = threadIdx.x & 3u;
    const auto* heads = static_cast<const ::shelf::kernel::PleGatherNgramHead*>(a->ngram_heads);
    const uint32_t chunks16 = a->row_width >> 5u;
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
        const auto& hd = heads[h];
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
            if (sub == 0u) scale_bits = aux_load_u16_unaligned(row_scale);
            uint4 chunk0 = make_uint4(0u, 0u, 0u, 0u);
            if (sub < chunks16) chunk0 = aux_load_u32x4_unaligned(row_codes + sub * 16u);
            const int base_lane = static_cast<int>(threadIdx.x & 28u);
            scale_bits = static_cast<uint16_t>(__shfl(static_cast<int>(scale_bits), base_lane, 32));
            const float s = aux_f16_to_f32(scale_bits);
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
                    d4[0] = aux_unpack_8_nibbles_bf16(chunk0.x, s, hd.codebook);
                    d4[1] = aux_unpack_8_nibbles_bf16(chunk0.y, s, hd.codebook);
                    d4[2] = aux_unpack_8_nibbles_bf16(chunk0.z, s, hd.codebook);
                    d4[3] = aux_unpack_8_nibbles_bf16(chunk0.w, s, hd.codebook);
                }
                for (uint32_t c = sub + 4u; c < chunks16; c += 4u) {
                    const uint4 chunk = aux_load_u32x4_unaligned(row_codes + c * 16u);
                    uint4* d4 = reinterpret_cast<uint4*>(dst_base + c * 32u);
                    d4[0] = aux_unpack_8_nibbles_bf16(chunk.x, s, hd.codebook);
                    d4[1] = aux_unpack_8_nibbles_bf16(chunk.y, s, hd.codebook);
                    d4[2] = aux_unpack_8_nibbles_bf16(chunk.z, s, hd.codebook);
                    d4[3] = aux_unpack_8_nibbles_bf16(chunk.w, s, hd.codebook);
                }
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_flashnext_ple_gather(
    const ::shelf::runtime::gpu_mcu::McuMultiReqPleGatherArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    if (in_args != nullptr) {
        const uint32_t start_pair = blockIdx.x * 64u + (threadIdx.x >> 2u);
        const uint32_t stride_pairs = gridDim.x * 64u;
        fn_ple_gather_body(in_args, start_pair, stride_pairs);
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_flashnext_ar_loop_step(
    const Qwen4FlashNextMcuArLoopStepArgs* in_args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    __shared__ Qwen4FlashNextMcuArLoopStepArgs a;
    __shared__ uint32_t s_continue_mode;
    __shared__ int32_t s_sampled[kQwen4FlashNextVerifyMaxM];
    aux_load_args_sys(in_args, a, threadIdx.x, 256u);

    if (threadIdx.x == 0u) {
        s_continue_mode = 0u;
        const uint32_t rows = a.rows;
        const uint32_t max_steps = a.max_steps;
        if (rows > 0u && rows <= kQwen4FlashNextVerifyMaxM &&
            max_steps > 0u && max_steps <= kQwen4FlashNextMcuBurstMaxSteps &&
            a.sampled_tokens_in != nullptr && a.emitted_tokens != nullptr &&
            a.steps_executed_out != nullptr && a.decode_tokens_dev != nullptr &&
            a.decode_positions_dev != nullptr) {
            const uint32_t step = aux_ld32_sys(a.steps_executed_out);
            bool any_stop = false;
            bool dev_err = false;
            if (a.error_word != nullptr &&
                __scoped_atomic_load_n(a.error_word, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != 0u) {
                dev_err = true;
            }
            if (a.fg4_aborted != nullptr && aux_ld32_sys(a.fg4_aborted) != 0u) {
                dev_err = true;
            }
            const uint32_t step_next = step + 1u;
            const uint32_t stc = a.stop_token_count;
            for (uint32_t r = 0u; r < rows; ++r) {
                const int32_t tok = a.sampled_tokens_in[r];
                s_sampled[r] = tok;
                if (step < max_steps) {
                    aux_st32_sys(
                        reinterpret_cast<uint32_t*>(a.emitted_tokens + static_cast<size_t>(step) * rows + r),
                        static_cast<uint32_t>(tok));
                }
                if (tok < 0) dev_err = true;
                if (step_next >= a.row_remaining_tokens[r] || step_next >= a.row_kv_steps_left[r]) {
                    any_stop = true;
                }
                if (a.row_ignore_eos[r] == 0u && stc > 0u) {
                    for (uint32_t k = 0u; k < stc && k < ::shelf::runtime::gpu_mcu::kMultiReqMaxStopTokens; ++k) {
                        if (tok == a.stop_tokens[k]) {
                            any_stop = true;
                            break;
                        }
                    }
                }
            }
            aux_wait_stores();
            aux_st32_sys(a.steps_executed_out, step_next);
            aux_wait_stores();

            const bool can_continue = !dev_err && !any_stop && (step_next < max_steps);
            if (can_continue) {
                for (uint32_t r = 0u; r < rows; ++r) {
                    const int32_t old_tok = a.decode_tokens_dev[r];
                    const int32_t next_tok = s_sampled[r];
                    if (a.has_ple != 0u && a.ple_args != nullptr) {
                        auto* ple = a.ple_args;
                        const uint32_t max_tail =
                            (ple->ngram_size > 1u &&
                             ple->ngram_size <= ::shelf::runtime::gpu_mcu::kMultiReqMaxPleTail)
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
                    a.decode_tokens_dev[r] = next_tok;
                    a.decode_positions_dev[r] += 1u;
                    if (a.decode_rope_positions_dev != nullptr) {
                        a.decode_rope_positions_dev[r] += 1u;
                    }
                }
                s_continue_mode = (a.has_ple != 0u && a.ple_args != nullptr) ? 2u : 1u;
            }
        }
    }
    __syncthreads();
    if (s_continue_mode == 2u) {
        fn_ple_gather_body(a.ple_args, threadIdx.x >> 2u, 64u);
        __syncthreads();
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    if (threadIdx.x == 0u && a.loop_continue_flag != nullptr) {
        __scoped_atomic_store_n(
            a.loop_continue_flag, s_continue_mode != 0u ? 1u : 0u,
            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    __syncthreads();
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

}
#endif
