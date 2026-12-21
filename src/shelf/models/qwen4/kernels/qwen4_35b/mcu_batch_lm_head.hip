#pragma once

#if defined(SHELF_GPU_MCU_HSACO)

#include <shelf/kernels/arch/ple/ple_gather.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>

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
    uint32_t row_base,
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
                a->hidden + static_cast<size_t>(row_base + r) * h_stride + c);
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
                    : (a->hidden + static_cast<size_t>(row_base + r) * h_stride + offset);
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
            const size_t dst = static_cast<size_t>(row_base + warp) * num_blocks + blockIdx.x;
            a->block_max_val[dst] = bv;
            a->block_max_id[dst] = bi;
        }
    }
}

using mcu_f16x2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ f16x8_t mcu_w32_codes_to_f16x8(uint2 raw) {
    const uint32_t words[2] = {raw.x, raw.y};
    f16x8_t out;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        out[i] = static_cast<_Float16>(static_cast<int8_t>(
            (words[i >> 2u] >> (8u * (i & 3u))) & 0xFFu));
    }
    return out;
}

__device__ __forceinline__ void mcu_w32_scales_to_floats(uint4 raw, float* out) {
#pragma unroll
    for (uint32_t q = 0u; q < 4u; ++q) {
        const uint32_t bits =
            (q == 0u) ? raw.x : (q == 1u) ? raw.y : (q == 2u) ? raw.z : raw.w;
        const mcu_f16x2_t pair = __builtin_bit_cast(mcu_f16x2_t, bits);
        out[2u * q] = static_cast<float>(pair[0]);
        out[2u * q + 1u] = static_cast<float>(pair[1]);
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
        for (uint32_t r0 = 0u; r0 < rows; r0 += 4u) {
            const uint32_t chunk = (rows - r0) < 4u ? (rows - r0) : 4u;
            if (chunk == 1u) {
                mcu_int8_w32_lm_head_body<1u>(a, r0, s_hidden, s_val, s_id, use_lds);
            } else if (chunk == 2u) {
                mcu_int8_w32_lm_head_body<2u>(a, r0, s_hidden, s_val, s_id, use_lds);
            } else if (chunk == 3u) {
                mcu_int8_w32_lm_head_body<3u>(a, r0, s_hidden, s_val, s_id, use_lds);
            } else {
                mcu_int8_w32_lm_head_body<4u>(a, r0, s_hidden, s_val, s_id, use_lds);
            }
            if (r0 + 4u < rows) __syncthreads();
        }
        if (blockIdx.x == 0u && threadIdx.x == 0u && a->active_blocks_out != nullptr) {
            *a->active_blocks_out = num_blocks;
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

extern "C" __global__ __launch_bounds__(kThreads)
void shelf_gpu_mcu_qwen4_35b_batch_lm_head_int8_w32_wmma(
    const ::shelf::runtime::gpu_mcu::McuMultiReqInt8LmHeadArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    constexpr uint32_t kWmmaTile = 16u;
    constexpr uint32_t kWmmaKc = 256u;
    constexpr uint32_t kWmmaPitch = kWmmaKc + 8u;
    constexpr uint32_t kWmmaBlocksPerChunk = 8u;
    constexpr uint32_t kWmmaPrefetch = 4u;
    constexpr uint32_t kWmmaBlockVocab = 128u;
    alignas(16) __shared__ _Float16 stage[kWmmaTile * kWmmaPitch];
    __shared__ float s_val[kWmmaTile * 8u];
    __shared__ int32_t s_id[kWmmaTile * 8u];

    const uint32_t rows = a != nullptr ? a->rows : 0u;
    const uint32_t num_blocks = a != nullptr ? a->num_blocks : 0u;
    const bool valid = a != nullptr && rows >= 1u &&
                       rows <= ::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency &&
                       a->vocab > 0u && a->hidden_size > 0u && (a->hidden_size % kWmmaKc) == 0u &&
                       a->vocab <= INT32_MAX && a->hidden_row_stride >= a->hidden_size &&
                       (a->hidden_row_stride & 3u) == 0u &&
                       num_blocks > 0u && num_blocks == gridDim.x &&
                       a->hidden != nullptr && a->codes != nullptr && a->scales != nullptr &&
                       a->block_max_val != nullptr && a->block_max_id != nullptr;
    if (valid) {
        const uint32_t tid = threadIdx.x;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t lane16 = lane & 15u;
        const uint32_t half = lane >> 4u;
        const uint32_t a_shift = half * 8u;
        const uint32_t code_shift = half * 16u;
        const uint32_t vocab = a->vocab;
        const uint32_t k = a->hidden_size;
        const uint32_t h_stride = a->hidden_row_stride;
        const uint32_t k_blocks = k >> 5u;

        float best_v[8];
        int32_t best_id[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            best_v[j] = -INFINITY;
            best_id[j] = INT32_MAX;
        }

        const uint32_t stride_vocab = num_blocks * kWmmaBlockVocab;
        for (uint32_t vblock = blockIdx.x * kWmmaBlockVocab; vblock < vocab; vblock += stride_vocab) {
            const uint32_t vrow = vblock + warp * kWmmaTile + lane16;
            const uint32_t vrow_safe = vrow < vocab ? vrow : (vocab - 1u);
            const uint8_t* code_row = a->codes + static_cast<size_t>(vrow_safe) * k;
            const uint16_t* scale_row = a->scales + static_cast<size_t>(vrow_safe) * k_blocks;
            f32x8_t acc{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

            for (uint32_t k0 = 0u; k0 < k; k0 += kWmmaKc) {
                __syncthreads();
                for (uint32_t i = tid; i < kWmmaTile * kWmmaBlocksPerChunk * 4u; i += kThreads) {
                    const uint32_t slot = i & 3u;
                    const uint32_t blk = (i >> 2u) & 7u;
                    const uint32_t r = i >> 5u;
                    _Float16* dst = stage + r * kWmmaPitch + (2u * blk + (slot & 1u)) * 16u +
                                    (slot >> 1u) * 8u;
                    if (r < rows) {
                        const uint16_t* src =
                            a->hidden + static_cast<size_t>(r) * h_stride + k0 + blk * 32u + slot * 8u;
                        const uint2 p0 = *reinterpret_cast<const uint2*>(src);
                        const uint2 p1 = *reinterpret_cast<const uint2*>(src + 4u);
                        dst[0] = static_cast<_Float16>(__uint_as_float((p0.x & 0xFFFFu) << 16u));
                        dst[1] = static_cast<_Float16>(__uint_as_float(p0.x & 0xFFFF0000u));
                        dst[2] = static_cast<_Float16>(__uint_as_float((p0.y & 0xFFFFu) << 16u));
                        dst[3] = static_cast<_Float16>(__uint_as_float(p0.y & 0xFFFF0000u));
                        dst[4] = static_cast<_Float16>(__uint_as_float((p1.x & 0xFFFFu) << 16u));
                        dst[5] = static_cast<_Float16>(__uint_as_float(p1.x & 0xFFFF0000u));
                        dst[6] = static_cast<_Float16>(__uint_as_float((p1.y & 0xFFFFu) << 16u));
                        dst[7] = static_cast<_Float16>(__uint_as_float(p1.y & 0xFFFF0000u));
                    } else {
                        *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                float scale[kWmmaBlocksPerChunk];
                mcu_w32_scales_to_floats(
                    *reinterpret_cast<const uint4*>(scale_row + (k0 >> 5u)), scale);

                for (uint32_t group = 0u; group < kWmmaBlocksPerChunk; group += kWmmaPrefetch) {
                    uint4 raw[kWmmaPrefetch];
#pragma unroll
                    for (uint32_t u = 0u; u < kWmmaPrefetch; ++u) {
                        raw[u] = *reinterpret_cast<const uint4*>(
                            code_row + k0 + (group + u) * 32u + code_shift);
                    }
#pragma unroll
                    for (uint32_t u = 0u; u < kWmmaPrefetch; ++u) {
                        const uint32_t base = (group + u) * 32u + a_shift;
                        const f16x8_t a0 =
                            *reinterpret_cast<const f16x8_t*>(stage + lane16 * kWmmaPitch + base);
                        const f16x8_t a1 =
                            *reinterpret_cast<const f16x8_t*>(stage + lane16 * kWmmaPitch + base + 16u);
                        const f32x8_t zero{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                        f32x8_t step = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            a0, mcu_w32_codes_to_f16x8(make_uint2(raw[u].x, raw[u].y)), zero);
                        step = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            a1, mcu_w32_codes_to_f16x8(make_uint2(raw[u].z, raw[u].w)), step);
                        const float sc = scale[group + u];
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            acc[j] = __fmaf_rn(step[j], sc, acc[j]);
                        }
                    }
                }
            }

            if (vrow < vocab) {
                const int32_t vid = static_cast<int32_t>(vrow);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    const float v = acc[j];
                    if ((__float_as_uint(v) & 0x7f800000u) != 0x7f800000u &&
                        (v > best_v[j] || (v == best_v[j] && vid < best_id[j]))) {
                        best_v[j] = v;
                        best_id[j] = vid;
                    }
                }
            }
        }

#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            float bv = best_v[j];
            int32_t bi = best_id[j];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor(bv, o, 32);
                const int32_t oi = __shfl_xor(bi, o, 32);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane16 == 0u) {
                const uint32_t r = half * 8u + j;
                if (r < rows) {
                    s_val[r * 8u + warp] = bv;
                    s_id[r * 8u + warp] = bi;
                }
            }
        }
        __syncthreads();

        for (uint32_t r = warp; r < rows; r += 8u) {
            if (lane < 8u) {
                float bv = s_val[r * 8u + lane];
                int32_t bi = s_id[r * 8u + lane];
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
                    const size_t dst = static_cast<size_t>(r) * num_blocks + blockIdx.x;
                    a->block_max_val[dst] = bv;
                    a->block_max_id[dst] = bi;
                }
            }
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
                 a->max_unique > 0u && a->max_unique <= mcu::kMultiReqMaxUnique && max_steps > 0u &&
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

    __shared__ float s_best_val[mcu::kMultiReqPrimaryMaxConcurrency];
    __shared__ int32_t s_sampled[mcu::kMultiReqPrimaryMaxConcurrency];
    __shared__ uint32_t s_continue_mode;
    if (tid == 0u) s_continue_mode = 0u;
    for (uint32_t r = wave; r < rows && r < mcu::kMultiReqPrimaryMaxConcurrency; r += 8u) {
        const float* vr = a->refine_max_val + static_cast<size_t>(r) * a->max_unique;
        const int32_t* ir = a->refine_max_id + static_cast<size_t>(r) * a->max_unique;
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
            s_best_val[r] = (bi == INT32_MAX) ? -INFINITY : bv;
            s_sampled[r] = (bi == INT32_MAX) ? -1 : (bi + static_cast<int32_t>(a->vocab_col_offset));
        }
    }
    __syncthreads();
    bool p2p_ok = true;
    if (a->tp_size == 2u) {
        p2p_ok = tp_mcu_aux_exchange_argmax(
            rows, s_best_val, s_sampled,
            a->tp_my_aux, a->tp_peer_aux, a->tp_my_flags,
            a->tp_aborted, a->tp_error_word, tid);
    }

    if (tid == 0u) {
        uint32_t eos_mask = 0u;
        uint32_t max_tok_mask = 0u;
        uint32_t need_kv_mask = 0u;
        bool kv_exhausted = false;
        bool dev_err = !p2p_ok || (a->error_word != nullptr && (*a->error_word) != 0u);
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
                need_kv_mask |= (1u << r);
                kv_exhausted = true;
            }
            if (a->step_out != nullptr) {
                a->step_out->sampled[r] = tok;
                a->step_out->ring_write_pos[r] = flat_pos;
            }
        }

        const bool want_next_step =
            !dev_err &&
            (step + 1u < max_steps) &&
            (eos_mask == 0u) &&
            (max_tok_mask == 0u) &&
            (a->decode_tokens_dev != nullptr) &&
            (a->decode_positions_dev != nullptr);

        if (want_next_step && need_kv_mask != 0u &&
            a->kv_freelist != nullptr && a->kv_freelist->enabled != 0u) {
            auto* fl = a->kv_freelist;
            const uint32_t need_cnt = static_cast<uint32_t>(__popc(need_kv_mask));
            bool can_alloc =
                fl->dev_block_tables != nullptr &&
                fl->page_tokens > 0u &&
                fl->top >= need_cnt &&
                (fl->alloc_count + need_cnt) <= mcu::kMultiReqKvFreeListCap;
            for (uint32_t r = 0u; can_alloc && r < rows && r < mcu::kMultiReqPrimaryMaxConcurrency; ++r) {
                if ((need_kv_mask & (1u << r)) == 0u) continue;
                if (fl->row_block_count[r] >= fl->block_table_stride) {
                    can_alloc = false;
                }
            }
            if (can_alloc) {
                for (uint32_t r = 0u; r < rows && r < mcu::kMultiReqPrimaryMaxConcurrency; ++r) {
                    if ((need_kv_mask & (1u << r)) == 0u) continue;
                    const uint32_t phys = fl->pages[--fl->top];
                    const uint32_t blk_idx = fl->row_block_count[r]++;
                    const uint32_t slot = a->row_slot_index[r];
                    fl->dev_block_tables[static_cast<size_t>(slot) * fl->block_table_stride + blk_idx] = phys;
                    const uint32_t log_idx = fl->alloc_count++;
                    fl->alloc_log[log_idx].row = static_cast<uint16_t>(r);
                    fl->alloc_log[log_idx].slot = static_cast<uint16_t>(slot);
                    fl->alloc_log[log_idx].block_idx = blk_idx;
                    fl->alloc_log[log_idx].phys_page = phys;
                    fl->alloc_log[log_idx].reserved0 = 0u;
                    a->row_kv_steps_left[r] += fl->page_tokens;
                }
                kv_exhausted = false;
                if (fl->top <= fl->low_watermark) {
                    __scoped_atomic_store_n(&fl->low_watermark_hit, 1u,
                                            __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
                }
                __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#if defined(__GFX12__)
                asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
#endif
            } else {
                __scoped_atomic_store_n(&fl->low_watermark_hit, 1u,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            }
        }

        const uint32_t active_after = a->active_mask & ~(eos_mask | max_tok_mask);
        const bool can_continue = want_next_step && !kv_exhausted;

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

__device__ __forceinline__ uint4 mcu_hs_nt_load_u4(const uint4* ptr) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
    const u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
#else
    return *ptr;
#endif
}

__device__ __forceinline__ uint32_t mcu_hs_u4_lane(const uint4& v, int q) {
    if (q == 0) return v.x;
    if (q == 1) return v.y;
    if (q == 2) return v.z;
    return v.w;
}

__device__ __forceinline__ void mcu_hs_lds_sync() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
    __builtin_amdgcn_s_barrier_signal(-1);
    __builtin_amdgcn_s_barrier_wait(-1);
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#else
    __syncthreads();
#endif
}

extern "C" __global__ __launch_bounds__(32)
void shelf_gpu_mcu_qwen4_35b_batch_head_screen_rotate_prep_wmma(
    const ::shelf::runtime::gpu_mcu::McuHeadScreenVerifyArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    if (a != nullptr && a->rows > 4u && a->rows <= ::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency) {
        const uint32_t r = blockIdx.x;
        const uint32_t g = blockIdx.y;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t groups = a->hidden_size >> 7u;
        if (r < a->rows && g < groups) {
            constexpr float kInvSqrt128 = 0.08838834764831845f;
            using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
            const uint32_t col4 = g * 128u + lane * 4u;
            const u32x2_t xp = *reinterpret_cast<const u32x2_t*>(
                a->hidden + static_cast<size_t>(r) * a->input_stride + col4);
            const u32x2_t sp = *reinterpret_cast<const u32x2_t*>(a->suh + col4);
            float v0 = __uint_as_float((xp[0] & 0xFFFFu) << 16u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[0] & 0xFFFFu));
            float v1 = __uint_as_float(xp[0] & 0xFFFF0000u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[0] >> 16u));
            float v2 = __uint_as_float((xp[1] & 0xFFFFu) << 16u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[1] & 0xFFFFu));
            float v3 = __uint_as_float(xp[1] & 0xFFFF0000u) *
                       f16_bits_to_f32(static_cast<uint16_t>(sp[1] >> 16u));
            exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor(peak, o, 32));
            const float sc = peak * (1.0f / 127.0f);
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            auto q8 = [&](float v) -> int8_t {
                return static_cast<int8_t>(static_cast<int32_t>(
                    fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f)));
            };
            const int8_t c0 = q8(v0);
            const int8_t c1 = q8(v1);
            const int8_t c2 = q8(v2);
            const int8_t c3 = q8(v3);
            const uint32_t packed =
                (static_cast<uint32_t>(static_cast<uint8_t>(c0))) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16u) |
                (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24u);
            *reinterpret_cast<uint32_t*>(
                a->x_codes + static_cast<size_t>(r) * a->code_stride + col4) = packed;
            int32_t sum = static_cast<int32_t>(c0) + static_cast<int32_t>(c1) +
                          static_cast<int32_t>(c2) + static_cast<int32_t>(c3);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor(sum, o, 32);
            if (lane == 0u) {
                a->x_scales[static_cast<size_t>(r) * a->scale_stride + g] = sc;
                auto* gbias = reinterpret_cast<float*>(a->scratch);
                gbias[static_cast<size_t>(r) * groups + g] = 3.5f * static_cast<float>(sum);
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_gpu_mcu_qwen4_35b_batch_head_screen_fwd_wmma(
    const ::shelf::runtime::gpu_mcu::McuHeadScreenVerifyArgs* a) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait_1d<true>();
    if (a != nullptr && a->rows > 4u && a->rows <= ::shelf::runtime::gpu_mcu::kMultiReqPrimaryMaxConcurrency &&
        blockIdx.x < (a->vocab >> 7u) && a->hidden_size > 0u) {
        constexpr uint32_t kRowsTile = 16u;
        constexpr uint32_t kSmStride = 136u;
        __shared__ __align__(16) int8_t smem_a[kRowsTile * kSmStride];
        __shared__ float smem_gs[kRowsTile];
        __shared__ float smem_gb[kRowsTile];
        __shared__ float wmax[kRowsTile][8];

        const uint32_t rows = a->rows;
        const uint32_t vocab = a->vocab;
        const uint32_t hidden = a->hidden_size;
        const uint32_t groups = hidden >> 7u;
        const uint32_t nb = vocab >> 7u;
        const uint32_t tid = threadIdx.x;
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5u;
        const uint32_t col = lane & 15u;
        const uint32_t half = lane >> 4u;
        const uint32_t j = blockIdx.x * 128u + wave * 16u + col;

        auto* sb = static_cast<uint8_t*>(a->scratch);
        const auto* gbias = reinterpret_cast<const float*>(sb);
        const size_t bmax_off =
            (static_cast<size_t>(rows) * groups * sizeof(float) + 255u) & ~size_t{255u};
        auto* bmax = reinterpret_cast<float*>(sb + bmax_off);
        const auto* codes = static_cast<const uint4*>(a->screen_codes);
        const uint16_t* scales = a->screen_scales;
        const int8_t* activations = a->x_codes;
        const float* act_scales = a->x_scales;

        float out[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = 0.0f;

        const uint4* col_base = codes + j;
        uint4 cw = mcu_hs_nt_load_u4(col_base + static_cast<size_t>(half) * vocab);
        uint4 hi4 = make_uint4(0u, 0u, 0u, 0u);
        if (half == 0u) {
            hi4 = mcu_hs_nt_load_u4(col_base + static_cast<size_t>(2u) * vocab);
        }

        for (uint32_t g = 0u; g < groups; ++g) {
            constexpr uint32_t kChunks = kRowsTile * 16u;
#pragma unroll
            for (uint32_t idx = tid; idx < kChunks; idx += 256u) {
                const uint32_t r = idx >> 4u;
                const uint32_t c8 = idx & 15u;
                uint64_t val = 0u;
                if (r < rows) {
                    __builtin_memcpy(
                        &val,
                        activations + static_cast<size_t>(r) * a->code_stride + g * 128u + c8 * 8u,
                        sizeof(val));
                }
                *reinterpret_cast<uint64_t*>(smem_a + r * kSmStride + c8 * 8u) = val;
            }
            if (tid < kRowsTile) {
                smem_gs[tid] = (tid < rows) ? act_scales[static_cast<size_t>(tid) * a->scale_stride + g] : 0.0f;
                smem_gb[tid] = (tid < rows) ? gbias[static_cast<size_t>(tid) * groups + g] : 0.0f;
            }
            mcu_hs_lds_sync();

            const uint32_t hi_z = __shfl_xor(hi4.z, 16, 32);
            const uint32_t hi_w = __shfl_xor(hi4.w, 16, 32);
            const uint32_t hw0 = (half == 0u) ? hi4.x : hi_z;
            const uint32_t hw1 = (half == 0u) ? hi4.y : hi_w;

            uint4 nxt_cw = cw;
            uint4 nxt_hi4 = hi4;
            if (g + 1u < groups) {
                const uint32_t gn = g + 1u;
                nxt_cw = mcu_hs_nt_load_u4(col_base + static_cast<size_t>(3u * gn + half) * vocab);
                if (half == 0u) {
                    nxt_hi4 = mcu_hs_nt_load_u4(col_base + static_cast<size_t>(3u * gn + 2u) * vocab);
                }
            }
            const float sw = f16_bits_to_f32(scales[static_cast<size_t>(g) * vocab + j]);

#if defined(__gfx1200__) || defined(__gfx1201__)
            using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
            using int32x8_t = int32_t __attribute__((ext_vector_type(8)));
            int32x8_t acc{};
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t wq = mcu_hs_u4_lane(cw, q);
                const uint32_t hw = (q < 2) ? hw0 : hw1;
                const uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);

                const uint32_t p0 = (wq & 0x00030003u) | (hs & 0x00040004u);
                const uint32_t p1 = ((wq >> 2u) & 0x00030003u) | ((hs >> 1u) & 0x00040004u);
                const uint32_t p2 = ((wq >> 4u) & 0x00030003u) | ((hs >> 2u) & 0x00040004u);
                const uint32_t p3 = ((wq >> 6u) & 0x00030003u) | ((hs >> 3u) & 0x00040004u);
                const uint32_t p4 = ((wq >> 8u) & 0x00030003u) | ((hs >> 4u) & 0x00040004u);
                const uint32_t p5 = ((wq >> 10u) & 0x00030003u) | ((hs >> 5u) & 0x00040004u);
                const uint32_t p6 = ((wq >> 12u) & 0x00030003u) | ((hs >> 6u) & 0x00040004u);
                const uint32_t p7 = ((wq >> 14u) & 0x00030003u) | ((hs >> 7u) & 0x00040004u);

                const uint32_t lo0 = __builtin_amdgcn_perm(p1, p0, 0x06040200u);
                const uint32_t lo1 = __builtin_amdgcn_perm(p3, p2, 0x06040200u);
                const uint32_t hi0 = __builtin_amdgcn_perm(p5, p4, 0x06040200u);
                const uint32_t hi1 = __builtin_amdgcn_perm(p7, p6, 0x06040200u);

                const uint32_t send0 = (half == 0u) ? hi0 : lo0;
                const uint32_t send1 = (half == 0u) ? hi1 : lo1;
                const uint32_t recv0 = __shfl_xor(send0, 16, 32);
                const uint32_t recv1 = __shfl_xor(send1, 16, 32);

                const int32x2_t bA{
                    static_cast<int32_t>((half == 0u) ? lo0 : recv0),
                    static_cast<int32_t>((half == 0u) ? lo1 : recv1)};
                const int32x2_t bB{
                    static_cast<int32_t>((half == 0u) ? recv0 : hi0),
                    static_cast<int32_t>((half == 0u) ? recv1 : hi1)};

                const uint32_t kA = static_cast<uint32_t>(q) * 16u + half * 8u;
                const uint32_t kB = 64u + kA;
                const uint32_t row_off = col * kSmStride;
                const int32x2_t aA = *reinterpret_cast<const int32x2_t*>(smem_a + row_off + kA);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aA, true, bA, acc, false);
                const int32x2_t aB = *reinterpret_cast<const int32x2_t*>(smem_a + row_off + kB);
                acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, aB, true, bB, acc, false);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = half * 8u + static_cast<uint32_t>(i);
                if (r < rows) {
                    out[i] += (sw * smem_gs[r]) * (static_cast<float>(acc[i]) - smem_gb[r]);
                }
            }
#else
            int32_t acc[8]{};
            for (int q = 0; q < 4; ++q) {
                const uint32_t wq = mcu_hs_u4_lane(cw, q);
                const uint32_t hw = (q < 2) ? hw0 : hw1;
                const uint32_t hs = (q & 1) ? ((hw >> 6u) & 0x03fc03fcu) : ((hw & 0x00ff00ffu) << 2u);
                uint32_t c_val[16];
                for (int p = 0; p < 8; ++p) {
                    const uint32_t pair = ((wq >> (2u * static_cast<uint32_t>(p))) & 0x00030003u) |
                                          ((hs >> static_cast<uint32_t>(p)) & 0x00040004u);
                    c_val[2 * p] = pair & 7u;
                    c_val[2 * p + 1] = (pair >> 16u) & 7u;
                }
                const uint32_t k_off = half * 64u + static_cast<uint32_t>(q) * 16u;
                for (int i = 0; i < 8; ++i) {
                    const uint32_t r0 = static_cast<uint32_t>(i);
                    const uint32_t r1 = r0 + 8u;
                    int32_t d0 = 0;
                    int32_t d1 = 0;
                    for (int t = 0; t < 16; ++t) {
                        const int32_t w = static_cast<int32_t>(c_val[t]);
                        if (r0 < rows) d0 += static_cast<int32_t>(smem_a[r0 * kSmStride + k_off + static_cast<uint32_t>(t)]) * w;
                        if (r1 < rows) d1 += static_cast<int32_t>(smem_a[r1 * kSmStride + k_off + static_cast<uint32_t>(t)]) * w;
                    }
                    const int32_t d0_other = __shfl_xor(d0, 16, 32);
                    const int32_t d1_other = __shfl_xor(d1, 16, 32);
                    acc[i] += (half == 0u) ? (d0 + d0_other) : (d1 + d1_other);
                }
            }
            for (int i = 0; i < 8; ++i) {
                const uint32_t r = half * 8u + static_cast<uint32_t>(i);
                if (r < rows) {
                    out[i] += (sw * smem_gs[r]) * (static_cast<float>(acc[i]) - smem_gb[r]);
                }
            }
#endif
            cw = nxt_cw;
            hi4 = nxt_hi4;
            if (g + 1u < groups) mcu_hs_lds_sync();
        }

        const uint32_t offset = a->trace_offset != nullptr ? *a->trace_offset : 0u;
        float* out_logits = (a->full_logits != nullptr && a->full_logits_use_screen != 0u)
            ? (a->full_logits + static_cast<size_t>(offset) * vocab)
            : nullptr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r = half * 8u + static_cast<uint32_t>(i);
            const float v = out[i];
            if (out_logits != nullptr && r < rows) {
                out_logits[static_cast<size_t>(r) * vocab + j] = v;
            }
            float m = (r < rows && v == v) ? v : -INFINITY;
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            if (col == 0u && r < rows) wmax[r][wave] = m;
        }
        mcu_hs_lds_sync();
        if (tid < rows) {
            const float m0 = fmaxf(fmaxf(wmax[tid][0], wmax[tid][1]), fmaxf(wmax[tid][2], wmax[tid][3]));
            const float m1 = fmaxf(fmaxf(wmax[tid][4], wmax[tid][5]), fmaxf(wmax[tid][6], wmax[tid][7]));
            bmax[static_cast<size_t>(tid) * nb + blockIdx.x] = fmaxf(m0, m1);
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done_1d();
}

}
}
#endif
