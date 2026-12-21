#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/kernels/arch/qsa/detail/qsa_common.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/components/gpu_mcu/workers/moe_exl3_abi.h>
#endif

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>

namespace shelf::kernel {

QsaTwoStageConfig qsa_two_stage_config() noexcept {
    QsaTwoStageConfig c{};
    const char* en = std::getenv("SHELF_QSA_TWO_STAGE");
    if (en != nullptr && en[0] != '\0') {
        if (std::strcmp(en, "0") == 0) {
            c.enabled = false;
        } else if (std::strcmp(en, "auto") != 0) {
            c.enabled = true;
            c.min_blocks = 8192u;
        }
    }
    if (const char* tm = std::getenv("SHELF_QSA_COARSE_TOPM"); tm != nullptr && tm[0] != '\0') {
        const unsigned long v = std::strtoul(tm, nullptr, 10);
        if (v >= 32ul && v <= kQsaCoarseMaxTopM) c.coarse_top_m = static_cast<uint32_t>(v);
    }
    if (const char* mb = std::getenv("SHELF_QSA_TWO_STAGE_MIN_BLOCKS"); mb != nullptr && mb[0] != '\0') {
        const unsigned long v = std::strtoul(mb, nullptr, 10);
        if (v >= 512ul) c.min_blocks = static_cast<uint32_t>(v);
    }
    if (const char* lr = std::getenv("SHELF_QSA_COARSE_LAMBDA_ROPE"); lr != nullptr && lr[0] != '\0') {
        const float v = std::strtof(lr, nullptr);
        if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) c.lambda_rope = v;
    }
    if (const char* ln = std::getenv("SHELF_QSA_COARSE_LAMBDA_NOPE"); ln != nullptr && ln[0] != '\0') {
        const float v = std::strtof(ln, nullptr);
        if (std::isfinite(v) && v >= 0.0f && v <= 1.0f) c.lambda_nope = v;
    }
    return c;
}

namespace {

constexpr uint32_t kThreads = kQsaThreads;

using namespace detail::qsa;

__global__ __launch_bounds__(kThreads) void qsa_pool_kernel(QsaPoolArgs args) {
    const uint32_t block = blockIdx.x;
    const uint32_t d = threadIdx.x;
    __shared__ float scratch[kThreads];
    float mean = 0.0f;
    for (uint32_t t = 0; t < args.compress_ratio; ++t) {
        const uint32_t row = block * args.compress_ratio + t;
        mean += bf16_value(args.raw_keys + static_cast<std::uint64_t>(row) * args.head_dim + d);
    }
    mean /= static_cast<float>(args.compress_ratio);
    const float square = block_sum(scratch, mean * mean);
    __syncthreads();
    const float inv = rsqrtf(square / static_cast<float>(args.head_dim) + args.eps);
    const float weight = 1.0f + bf16_value(args.norm_weight + d);
    args.pooled[static_cast<std::uint64_t>(block) * args.head_dim + d] =
        bf16_from(mean * inv * weight);
}

__device__ __forceinline__ bool qsa_worse(float a, uint32_t ia, float b, uint32_t ib) noexcept {
    return a < b || (a == b && ia > ib);
}

__device__ __forceinline__ void qsa_swap_pair(float* scores, int32_t* indices,
                                              uint32_t a, uint32_t b) {
    const float score = scores[a];
    const int32_t index = indices[a];
    scores[a] = scores[b];
    indices[a] = indices[b];
    scores[b] = score;
    indices[b] = index;
}

__device__ __forceinline__ void qsa_sort_candidates_ascending(
    float* scores, int32_t* indices, uint32_t base, uint32_t count) {
    for (uint32_t size = 2u; size <= count; size <<= 1u) {
        for (uint32_t stride = size >> 1u; stride > 0u; stride >>= 1u) {
            for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
                const uint32_t j = i ^ stride;
                if (j <= i) continue;
                const bool ascending = (i & size) == 0u;
                const bool i_worse =
                    qsa_worse(scores[base + i], static_cast<uint32_t>(indices[base + i]),
                              scores[base + j], static_cast<uint32_t>(indices[base + j]));
                if (ascending ? !i_worse : i_worse)
                    qsa_swap_pair(scores, indices, base + i, base + j);
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void qsa_merge_descending(float* scores, int32_t* indices,
                                                     uint32_t count) {
    for (uint32_t stride = count >> 1u; stride > 0u; stride >>= 1u) {
        for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
            const uint32_t j = i ^ stride;
            if (j <= i) continue;
            const bool i_worse =
                qsa_worse(scores[i], static_cast<uint32_t>(indices[i]),
                          scores[j], static_cast<uint32_t>(indices[j]));
            if (i_worse) qsa_swap_pair(scores, indices, i, j);
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(kQsaThreads) void qsa_select_batch_kernel(
    QsaSelectBatchArgs args) {
    constexpr uint32_t kWarps = kQsaThreads / 32u;
    constexpr uint32_t kBlocksPerWarp = kQsaSelectChunk / kWarps;
    constexpr uint32_t kDimsPerLane = kQsaHeadDim / 32u;

    __shared__ bf16_t q_stage[kQsaSelectMaxHeads][kQsaHeadDim];
    __shared__ float block_score[kQsaSelectChunk];
    __shared__ uint32_t candidate_count;

    extern __shared__ uint8_t qsa_select_dynamic[];
    const uint32_t row = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const uint32_t heads = args.n_heads;
    const bf16_t* q_row = args.q + static_cast<uint64_t>(row) * args.q_row_stride;
    for (uint32_t i = t; i < heads * kQsaHeadDim; i += kQsaThreads) {
        q_stage[i / kQsaHeadDim][i % kQsaHeadDim] = q_row[i];
    }

    uint32_t* mask_words_ptr = nullptr;
    const uint32_t mask_words = min((args.blocks + 31u) / 32u, args.mask_row_bytes / 4u);
    if (args.block_mask != nullptr) {
        mask_words_ptr = reinterpret_cast<uint32_t*>(
            args.block_mask + static_cast<uint64_t>(row) * args.mask_row_bytes);
        for (uint32_t i = t; i < mask_words; i += kQsaThreads) mask_words_ptr[i] = 0u;
    }
    int32_t* out = args.selected != nullptr
                       ? args.selected + static_cast<uint64_t>(row) * args.selected_row_stride
                       : nullptr;

    const uint32_t slot = args.row_sequence_slots[row];
    const uint32_t complete = (args.positions[row] + 1u) / args.compress_ratio;
    const uint32_t visible = complete < args.blocks ? complete : args.blocks;
    const uint32_t top_k = args.top_k < kQsaSelectMaxTopK ? args.top_k : kQsaSelectMaxTopK;
    uint32_t half = kQsaSelectChunk;
    while (half < top_k) half <<= 1u;
    const uint32_t count = half * 2u;
    float* scores = reinterpret_cast<float*>(qsa_select_dynamic);
    int32_t* indices =
        reinterpret_cast<int32_t*>(qsa_select_dynamic + count * sizeof(float));
    __syncthreads();
    if (slot >= args.max_sequences) {
        if (args.dense_counts != nullptr && t == 0u) args.dense_counts[row] = 0u;
        if (out != nullptr) {
            for (uint32_t i = t; i < args.top_k; i += kQsaThreads) out[i] = -1;
        }
        return;
    }

    const std::uint64_t pooled_elem_off =
        static_cast<uint64_t>(slot) * args.pooled_slot_stride +
        static_cast<uint64_t>(args.state_index) * args.pooled_layer_stride;
    const bf16_t* pooled_bf16 = args.index_dtype == kQsaIndexBf16
                                    ? args.pooled_base + pooled_elem_off : nullptr;
    const uint8_t* pooled_u8 = reinterpret_cast<const uint8_t*>(args.pooled_base) + pooled_elem_off;
    const uint16_t* pooled_scales =
        args.pooled_scales_base != nullptr
            ? (args.pooled_scales_base +
               static_cast<uint64_t>(slot) * args.pooled_scale_slot_stride +
               static_cast<uint64_t>(args.state_index) * args.pooled_scale_layer_stride)
            : nullptr;

    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;
    const uint32_t lane_dim = lane * kDimsPerLane;
    for (uint32_t i = t; i < count; i += kQsaThreads) {
        scores[i] = -INFINITY;
        indices[i] = -1;
    }
    if (t == 0u) candidate_count = 0u;
    __syncthreads();

    for (uint32_t base = 0u; base < visible; base += kQsaSelectChunk) {
        const uint32_t n =
            visible - base < kQsaSelectChunk ? visible - base : kQsaSelectChunk;
        for (uint32_t slot_in_warp = 0u; slot_in_warp < kBlocksPerWarp; ++slot_in_warp) {
            const uint32_t b = warp * kBlocksPerWarp + slot_in_warp;
            if (b >= n) continue;
            const uint32_t blk = base + b;
            const uint16_t raw_scale =
                (args.index_dtype == kQsaIndexInt8Scaled && lane == 0u) ? pooled_scales[blk] : 0u;
            float k0, k1, k2, k3;
            if (args.index_dtype == kQsaIndexBf16) {
                const bf16_t* k_row =
                    pooled_bf16 + static_cast<uint64_t>(blk) * kQsaHeadDim + lane_dim;
                k0 = bf16_value(k_row + 0u);
                k1 = bf16_value(k_row + 1u);
                k2 = bf16_value(k_row + 2u);
                k3 = bf16_value(k_row + 3u);
            } else {
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                    pooled_u8 + static_cast<uint64_t>(blk) * kQsaHeadDim + lane_dim);
                qsa_decode_int8_x4(packed, k0, k1, k2, k3);
            }
            float total = 0.0f;
            for (uint32_t head = 0u; head < heads; ++head) {
                const bf16_t* qp = &q_stage[head][lane_dim];
                float dot = bf16_value(qp + 0u) * k0 + bf16_value(qp + 1u) * k1 +
                            bf16_value(qp + 2u) * k2 + bf16_value(qp + 3u) * k3;
                dot += __shfl_xor(dot, 16u);
                dot += __shfl_xor(dot, 8u);
                dot += __shfl_xor(dot, 4u);
                dot += __shfl_xor(dot, 2u);
                dot += __shfl_xor(dot, 1u);
                total += fmaxf(dot, 0.0f);
            }
            if (lane == 0u) {
                float s = args.scale;
                if (args.index_dtype == kQsaIndexInt8Scaled) {
                    s *= __half2float(__ushort_as_half(raw_scale));
                }
                block_score[b] = total * s;
            }
        }
        __syncthreads();
        if (t < n) {
            scores[half + candidate_count + t] = block_score[t];
            indices[half + candidate_count + t] = static_cast<int32_t>(base + t);
        }
        __syncthreads();
        if (t == 0u) candidate_count += n;
        __syncthreads();
        if (candidate_count == half) {
            qsa_sort_candidates_ascending(scores, indices, half, half);
            qsa_merge_descending(scores, indices, count);
            if (t == 0u) candidate_count = 0u;
            for (uint32_t i = t; i < half; i += kQsaThreads) {
                scores[half + i] = -INFINITY;
                indices[half + i] = -1;
            }
            __syncthreads();
        }
    }

    if (candidate_count != 0u) {
        qsa_sort_candidates_ascending(scores, indices, half, half);
        qsa_merge_descending(scores, indices, count);
    }

    const uint32_t selected = visible < top_k ? visible : top_k;
    if (out != nullptr) {
        if (t == 0u) {
            for (uint32_t i = 1u; i < selected; ++i) {
                const int32_t value = indices[i];
                uint32_t j = i;
                while (j > 0u && indices[j - 1u] > value) {
                    indices[j] = indices[j - 1u];
                    --j;
                }
                indices[j] = value;
            }
        }
        __syncthreads();
        const uint32_t output_count = args.dense_counts != nullptr ? selected : args.top_k;
        for (uint32_t i = t; i < output_count; i += kQsaThreads)
            out[i] = i < selected ? indices[i] : -1;
    }
    if (args.dense_counts != nullptr && t == 0u) {
        const bool tail = complete < args.blocks &&
                          (args.positions[row] + 1u) % args.compress_ratio != 0u;
        if (tail) out[selected] = static_cast<int32_t>(complete);
        args.dense_counts[row] = selected + static_cast<uint32_t>(tail);
    }
    if (mask_words_ptr != nullptr) {
        for (uint32_t i = t; i < selected; i += kQsaThreads) {
            const uint32_t block = static_cast<uint32_t>(indices[i]);
            if (block / 32u < mask_words) atomicOr(&mask_words_ptr[block / 32u], 1u << (block % 32u));
        }
        if (t == 0u && complete < args.blocks && complete / 32u < mask_words) {
            atomicOr(&mask_words_ptr[complete / 32u], 1u << (complete % 32u));
        }
    }
}

#if defined(__gfx1200__) || defined(__gfx1201__)

using qsa_wbf8_t = short __attribute__((ext_vector_type(8)));
using qsa_wh8_t = _Float16 __attribute__((ext_vector_type(8)));
using qsa_wh2_t = _Float16 __attribute__((ext_vector_type(2)));
using qsa_wf8_t = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ qsa_wbf8_t qsa_pack_frag(uint2 a, uint2 b) {
    union { unsigned w[4]; qsa_wbf8_t f; } u;
    u.w[0] = a.x; u.w[1] = a.y; u.w[2] = b.x; u.w[3] = b.y;
    return u.f;
}

__device__ __forceinline__ qsa_wf8_t qsa_wmma(qsa_wbf8_t a, qsa_wbf8_t b,
                                              qsa_wf8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ qsa_wf8_t qsa_wmma_f16(qsa_wh8_t a, qsa_wh8_t b,
                                                  qsa_wf8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ qsa_wh8_t qsa_int8_to_wh8(uint32_t w0, uint32_t w1) {
    const uint32_t b0 = w0 ^ 0x80808080u;
    const uint32_t b1 = w1 ^ 0x80808080u;
    const qsa_wh2_t bias{-1152.0f16, -1152.0f16};
    const qsa_wh2_t h0 =
        __builtin_bit_cast(qsa_wh2_t, __builtin_amdgcn_perm(0x64646464u, b0, 0x04010400u)) + bias;
    const qsa_wh2_t h1 =
        __builtin_bit_cast(qsa_wh2_t, __builtin_amdgcn_perm(0x64646464u, b0, 0x04030402u)) + bias;
    const qsa_wh2_t h2 =
        __builtin_bit_cast(qsa_wh2_t, __builtin_amdgcn_perm(0x64646464u, b1, 0x04010400u)) + bias;
    const qsa_wh2_t h3 =
        __builtin_bit_cast(qsa_wh2_t, __builtin_amdgcn_perm(0x64646464u, b1, 0x04030402u)) + bias;
    return qsa_wh8_t{h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]};
}

__device__ __forceinline__ qsa_wh8_t qsa_bf16_frag_to_wh8(uint2 a, uint2 b) {
    auto cvt2 = [](uint32_t p) -> qsa_wh2_t {
        const float f0 = __uint_as_float((p & 0xFFFFu) << 16u);
        const float f1 = __uint_as_float(p & 0xFFFF0000u);
        return qsa_wh2_t{static_cast<_Float16>(f0), static_cast<_Float16>(f1)};
    };
    const qsa_wh2_t h0 = cvt2(a.x);
    const qsa_wh2_t h1 = cvt2(a.y);
    const qsa_wh2_t h2 = cvt2(b.x);
    const qsa_wh2_t h3 = cvt2(b.y);
    return qsa_wh8_t{h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]};
}

#endif

template <uint32_t kDType>
__device__ __forceinline__ void qsa_score_cta_body(
    const bf16_t* q_rows, uint32_t q_row_stride,
    const bf16_t* pooled, const uint16_t* pooled_scales,
    float* score_rows, uint32_t score_row_stride,
    uint32_t block_begin, uint32_t block_group, uint32_t block_here,
    uint32_t valid_rows, float scale) {
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t mt = t >> 5u;
    if (mt * 4u >= valid_rows) return;
    constexpr bool kHasScale = (kDType == kQsaIndexInt8Scaled);
#if defined(__gfx1200__) || defined(__gfx1201__)
    const uint32_t hi = lane >> 4u;
    const uint32_t lo = lane & 15u;

    const uint32_t r_lane = mt * 4u + (lo >> 2u);
    const uint32_t h_lane = lo & 3u;
    const bool q_valid = r_lane < valid_rows;
    const bf16_t* q_ptr = q_valid
        ? (q_rows + static_cast<uint64_t>(r_lane) * q_row_stride +
           static_cast<uint64_t>(h_lane) * kQsaHeadDim + 4u * hi)
        : nullptr;

    qsa_wbf8_t qfrag[8];
    qsa_wh8_t qfrag_h[8];
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        if (q_valid) {
            const bf16_t* p = q_ptr + ks * 16u;
            const uint2 a = *reinterpret_cast<const uint2*>(p);
            const uint2 b = *reinterpret_cast<const uint2*>(p + 8u);
            if constexpr (kDType == kQsaIndexInt8Scaled) {
                qfrag_h[ks] = qsa_bf16_frag_to_wh8(a, b);
            } else {
                qfrag[ks] = qsa_pack_frag(a, b);
            }
        } else {
            if constexpr (kDType == kQsaIndexInt8Scaled) {
                qfrag_h[ks] = qsa_wh8_t{};
            } else {
                qfrag[ks] = qsa_wbf8_t{};
            }
        }
    }

    const uint32_t ra = mt * 4u + 2u * hi;
    const bool ra_valid = ra < valid_rows;
    const bool rb_valid = ra + 1u < valid_rows;
    float* dst_a = ra_valid
        ? (score_rows + static_cast<uint64_t>(ra) * score_row_stride + block_group)
        : nullptr;
    float* dst_b = rb_valid
        ? (score_rows + static_cast<uint64_t>(ra + 1u) * score_row_stride + block_group)
        : nullptr;

    const uint32_t b_base = block_begin + block_group;
    const uint32_t b_last = b_base + block_here - 1u;
    const uint8_t* pooled_u8 = reinterpret_cast<const uint8_t*>(pooled);

    uint32_t chunk = 0u;
    for (; chunk + 32u <= block_here; chunk += 32u) {
        qsa_wf8_t c0 = {};
        qsa_wf8_t c1 = {};
        if constexpr (kDType == kQsaIndexBf16) {
            const bf16_t* k0 = pooled +
                static_cast<uint64_t>(b_base + chunk + lo) * kQsaHeadDim + 4u * hi;
            const bf16_t* k1 = pooled +
                static_cast<uint64_t>(b_base + chunk + 16u + lo) * kQsaHeadDim + 4u * hi;
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t off = ks * 16u;
                const qsa_wbf8_t fb0 = qsa_pack_frag(
                    *reinterpret_cast<const uint2*>(k0 + off),
                    *reinterpret_cast<const uint2*>(k0 + off + 8u));
                const qsa_wbf8_t fb1 = qsa_pack_frag(
                    *reinterpret_cast<const uint2*>(k1 + off),
                    *reinterpret_cast<const uint2*>(k1 + off + 8u));
                c0 = qsa_wmma(qfrag[ks], fb0, c0);
                c1 = qsa_wmma(qfrag[ks], fb1, c1);
            }
        } else {
            const uint8_t* k0 = pooled_u8 +
                static_cast<uint64_t>(b_base + chunk + lo) * kQsaHeadDim + 4u * hi;
            const uint8_t* k1 = pooled_u8 +
                static_cast<uint64_t>(b_base + chunk + 16u + lo) * kQsaHeadDim + 4u * hi;
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t off = ks * 16u;
                const qsa_wh8_t fb0 = qsa_int8_to_wh8(
                    *reinterpret_cast<const uint32_t*>(k0 + off),
                    *reinterpret_cast<const uint32_t*>(k0 + off + 8u));
                const qsa_wh8_t fb1 = qsa_int8_to_wh8(
                    *reinterpret_cast<const uint32_t*>(k1 + off),
                    *reinterpret_cast<const uint32_t*>(k1 + off + 8u));
                c0 = qsa_wmma_f16(qfrag_h[ks], fb0, c0);
                c1 = qsa_wmma_f16(qfrag_h[ks], fb1, c1);
            }
        }
        const float sc0 = kHasScale
            ? (qsa_load_fp16_scale(pooled_scales, b_base + chunk + lo) * scale)
            : scale;
        const float sc1 = kHasScale
            ? (qsa_load_fp16_scale(pooled_scales, b_base + chunk + 16u + lo) * scale)
            : scale;
        if (ra_valid) {
            dst_a[chunk + lo] =
                (fmaxf(c0[0], 0.0f) + fmaxf(c0[1], 0.0f) +
                 fmaxf(c0[2], 0.0f) + fmaxf(c0[3], 0.0f)) * sc0;
            dst_a[chunk + 16u + lo] =
                (fmaxf(c1[0], 0.0f) + fmaxf(c1[1], 0.0f) +
                 fmaxf(c1[2], 0.0f) + fmaxf(c1[3], 0.0f)) * sc1;
        }
        if (rb_valid) {
            dst_b[chunk + lo] =
                (fmaxf(c0[4], 0.0f) + fmaxf(c0[5], 0.0f) +
                 fmaxf(c0[6], 0.0f) + fmaxf(c0[7], 0.0f)) * sc0;
            dst_b[chunk + 16u + lo] =
                (fmaxf(c1[4], 0.0f) + fmaxf(c1[5], 0.0f) +
                 fmaxf(c1[6], 0.0f) + fmaxf(c1[7], 0.0f)) * sc1;
        }
    }
    for (; chunk < block_here; chunk += 16u) {
        const uint32_t col = chunk + lo;
        const uint32_t b_idx = (b_base + col <= b_last) ? (b_base + col) : b_last;
        qsa_wf8_t c0 = {};
        if constexpr (kDType == kQsaIndexBf16) {
            const bf16_t* k0 = pooled + static_cast<uint64_t>(b_idx) * kQsaHeadDim + 4u * hi;
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t off = ks * 16u;
                const qsa_wbf8_t fb0 = qsa_pack_frag(
                    *reinterpret_cast<const uint2*>(k0 + off),
                    *reinterpret_cast<const uint2*>(k0 + off + 8u));
                c0 = qsa_wmma(qfrag[ks], fb0, c0);
            }
        } else {
            const uint8_t* k0 = pooled_u8 + static_cast<uint64_t>(b_idx) * kQsaHeadDim + 4u * hi;
#pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t off = ks * 16u;
                const qsa_wh8_t fb0 = qsa_int8_to_wh8(
                    *reinterpret_cast<const uint32_t*>(k0 + off),
                    *reinterpret_cast<const uint32_t*>(k0 + off + 8u));
                c0 = qsa_wmma_f16(qfrag_h[ks], fb0, c0);
            }
        }
        if (col < block_here) {
            const float sc0 = kHasScale
                ? (qsa_load_fp16_scale(pooled_scales, b_idx) * scale)
                : scale;
            if (ra_valid) {
                dst_a[col] =
                    (fmaxf(c0[0], 0.0f) + fmaxf(c0[1], 0.0f) +
                     fmaxf(c0[2], 0.0f) + fmaxf(c0[3], 0.0f)) * sc0;
            }
            if (rb_valid) {
                dst_b[col] =
                    (fmaxf(c0[4], 0.0f) + fmaxf(c0[5], 0.0f) +
                     fmaxf(c0[6], 0.0f) + fmaxf(c0[7], 0.0f)) * sc0;
            }
        }
    }
#else
    const uint32_t lane_dim = lane * (kQsaHeadDim / 32u);
    const uint8_t* pooled_u8 = reinterpret_cast<const uint8_t*>(pooled);
    for (uint32_t r_off = 0u; r_off < 4u; ++r_off) {
        const uint32_t r = mt * 4u + r_off;
        if (r >= valid_rows) break;
        const bf16_t* q_row = q_rows + static_cast<uint64_t>(r) * q_row_stride;
        for (uint32_t b = 0u; b < block_here; ++b) {
            const uint32_t blk = block_begin + block_group + b;
            float k0, k1, k2, k3;
            if constexpr (kDType == kQsaIndexBf16) {
                const bf16_t* k_row =
                    pooled + static_cast<uint64_t>(blk) * kQsaHeadDim + lane_dim;
                k0 = bf16_value(k_row + 0u);
                k1 = bf16_value(k_row + 1u);
                k2 = bf16_value(k_row + 2u);
                k3 = bf16_value(k_row + 3u);
            } else {
                const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                    pooled_u8 + static_cast<uint64_t>(blk) * kQsaHeadDim + lane_dim);
                qsa_decode_int8_x4(packed, k0, k1, k2, k3);
            }
            float total = 0.0f;
            for (uint32_t h = 0u; h < 4u; ++h) {
                const bf16_t* qp = q_row + static_cast<uint64_t>(h) * kQsaHeadDim + lane_dim;
                float dot = bf16_value(qp + 0u) * k0 + bf16_value(qp + 1u) * k1 +
                            bf16_value(qp + 2u) * k2 + bf16_value(qp + 3u) * k3;
                dot += __shfl_xor(dot, 16u);
                dot += __shfl_xor(dot, 8u);
                dot += __shfl_xor(dot, 4u);
                dot += __shfl_xor(dot, 2u);
                dot += __shfl_xor(dot, 1u);
                total += fmaxf(dot, 0.0f);
            }
            if (lane == 0u) {
                const float sc = kHasScale
                    ? (qsa_load_fp16_scale(pooled_scales, blk) * scale)
                    : scale;
                score_rows[static_cast<uint64_t>(r) * score_row_stride + block_group + b] =
                    total * sc;
            }
        }
    }
#endif
}

template <uint32_t kDType>
__global__ __launch_bounds__(kQsaThreads, 4) void qsa_score_wmma_kernel(
    QsaScoreArgs args) {
    const uint32_t row_group = blockIdx.x * kQsaScoreRowsPerCta;
    const uint32_t block_tile = args.block_tile == 0u ? kQsaScoreBlocksPerCta : args.block_tile;
    const uint32_t block_group = blockIdx.y * block_tile;
    if (row_group >= args.rows || block_group >= args.blocks) return;
    const uint32_t valid_rows = args.rows - row_group < kQsaScoreRowsPerCta
        ? args.rows - row_group
        : kQsaScoreRowsPerCta;
    const uint32_t block_here = args.blocks - block_group < block_tile
        ? args.blocks - block_group
        : block_tile;

    for (uint32_t r = 0; r < valid_rows;) {
        const uint32_t row = row_group + r;
        const uint32_t slot = args.row_sequence_slots[row];
        uint32_t count = 1u;
        while (r + count < valid_rows && args.row_sequence_slots[row + count] == slot) ++count;
        float* dst = args.scores + (static_cast<uint64_t>(args.row_begin) + row) * args.score_row_stride;
        if (slot < args.max_sequences) {
            const uint64_t elem_off =
                static_cast<uint64_t>(slot) * args.pooled_slot_stride +
                static_cast<uint64_t>(args.state_index) * args.pooled_layer_stride;
            const bf16_t* pooled = kDType == kQsaIndexBf16
                ? (args.pooled_base + elem_off)
                : reinterpret_cast<const bf16_t*>(
                      reinterpret_cast<const uint8_t*>(args.pooled_base) + elem_off);
            const uint16_t* pooled_scales =
                args.pooled_scales_base != nullptr
                    ? (args.pooled_scales_base +
                       static_cast<uint64_t>(slot) * args.pooled_scale_slot_stride +
                       static_cast<uint64_t>(args.state_index) * args.pooled_scale_layer_stride)
                    : nullptr;
            qsa_score_cta_body<kDType>(
                args.q + static_cast<uint64_t>(row) * args.q_row_stride,
                args.q_row_stride, pooled, pooled_scales, dst, args.score_row_stride,
                args.block_begin, block_group, block_here, count, args.scale);
        } else {
            for (uint32_t i = threadIdx.x; i < count * block_here; i += blockDim.x)
                dst[static_cast<uint64_t>(i / block_here) * args.score_row_stride +
                    block_group + i % block_here] = -INFINITY;
        }
        r += count;
    }
}

template <uint32_t kDType>
__global__ __launch_bounds__(kQsaThreads, 4) void qsa_score_slices_kernel(
    QsaScoreBatchedArgs args) {
    const ::shelf::runtime::DeviceRequestDescriptor req = args.requests[blockIdx.z];
    const uint32_t tile_end = args.row_tile_begin + args.row_tile_rows;
    const uint32_t request_end = req.row_begin + req.row_count;
    const uint32_t begin = req.row_begin > args.row_tile_begin
        ? req.row_begin
        : args.row_tile_begin;
    const uint32_t end = request_end < tile_end ? request_end : tile_end;
    if (end <= begin) return;
    const uint32_t row_group = blockIdx.x * kQsaScoreRowsPerCta;
    const uint32_t window_rows = end - begin;
    if (row_group >= window_rows) return;
    const uint32_t valid_rows = window_rows - row_group < kQsaScoreRowsPerCta
        ? window_rows - row_group
        : kQsaScoreRowsPerCta;

    const uint32_t request_blocks = req.sequence_length / args.compress_ratio;
    const uint32_t slice_blocks = request_blocks < args.max_blocks
        ? request_blocks
        : args.max_blocks;
    if (slice_blocks <= args.block_begin) return;
    const uint32_t blocks_here = slice_blocks - args.block_begin < args.block_count
        ? slice_blocks - args.block_begin
        : args.block_count;
    const uint32_t block_tile = args.block_tile == 0u ? kQsaScoreBlocksPerCta : args.block_tile;
    const uint32_t block_group = blockIdx.y * block_tile;
    if (block_group >= blocks_here) return;
    const uint32_t block_here = blocks_here - block_group < block_tile
        ? blocks_here - block_group
        : block_tile;

    const uint32_t absolute_row = begin + row_group;
    const uint32_t slot = args.row_sequence_slots[absolute_row];
    if (slot >= args.max_sequences) {
        float* dst = args.scores +
            static_cast<uint64_t>(absolute_row - args.row_tile_begin) * args.score_row_stride;
        for (uint32_t i = threadIdx.x; i < valid_rows * block_here; i += blockDim.x)
            dst[static_cast<uint64_t>(i / block_here) * args.score_row_stride +
                block_group + i % block_here] = -INFINITY;
        return;
    }
    const uint64_t elem_off =
        static_cast<uint64_t>(slot) * args.pooled_slot_stride +
        static_cast<uint64_t>(args.state_index) * args.pooled_layer_stride;
    const bf16_t* pooled = kDType == kQsaIndexBf16
        ? (args.pooled_base + elem_off)
        : reinterpret_cast<const bf16_t*>(
              reinterpret_cast<const uint8_t*>(args.pooled_base) + elem_off);
    const uint16_t* pooled_scales =
        args.pooled_scales_base != nullptr
            ? (args.pooled_scales_base +
               static_cast<uint64_t>(slot) * args.pooled_scale_slot_stride +
               static_cast<uint64_t>(args.state_index) * args.pooled_scale_layer_stride)
            : nullptr;

    qsa_score_cta_body<kDType>(
        args.q + static_cast<uint64_t>(absolute_row) * args.q_row_stride,
        args.q_row_stride, pooled, pooled_scales,
        args.scores + static_cast<uint64_t>(absolute_row - args.row_tile_begin) *
                          args.score_row_stride,
        args.score_row_stride, args.block_begin, block_group, block_here,
        valid_rows, args.scale);
}

__device__ __forceinline__ uint32_t qsa_radix_key(float value) {
    const uint32_t bits = value == 0.0f ? 0u : __float_as_uint(value);
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

constexpr uint32_t kQsaRadixWaves = 8u;
constexpr uint32_t kQsaRadixCandidates = 2048u;

struct QsaRadixScratch {
    uint32_t hist[kQsaRadixWaves][256];
    uint32_t wave_sums[kQsaRadixWaves];
    uint32_t state[8];
    uint32_t cand_keys[kQsaRadixCandidates];
    uint32_t cand_idx[kQsaRadixCandidates];
};

__device__ __forceinline__ void qsa_radix_scan(uint32_t value, uint32_t* wave_sums,
                                               uint32_t& exclusive, uint32_t& total) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t waves = blockDim.x >> 5u;
    uint32_t x = value;
    #pragma unroll
    for (uint32_t d = 1u; d < 32u; d <<= 1u) {
        const uint32_t other = __shfl_up(x, d, 32);
        if (lane >= d) x += other;
    }
    if (lane == 31u) wave_sums[wave] = x;
    __syncthreads();
    if (wave == 0u) {
        uint32_t w = threadIdx.x < waves ? wave_sums[threadIdx.x] : 0u;
        #pragma unroll
        for (uint32_t d = 1u; d < 32u; d <<= 1u) {
            const uint32_t other = __shfl_up(w, d, 32);
            if (lane >= d) w += other;
        }
        if (threadIdx.x < waves) wave_sums[threadIdx.x] = w;
    }
    __syncthreads();
    exclusive = (wave > 0u ? wave_sums[wave - 1u] : 0u) + x - value;
    total = wave_sums[waves - 1u];
}

__device__ void qsa_radix_select(const float* scores, uint32_t usable, uint32_t k,
                                 QsaRadixScratch* s, std::int32_t* out,
                                 float* out_scores, uint32_t index_base) {
    const uint32_t t = threadIdx.x;
    const uint32_t stride = blockDim.x;
    const uint32_t waves = stride >> 5u;
    uint32_t rank = k;
    uint32_t prefix = 0u;
    uint32_t out_pos = 0u;
    uint32_t cand_cnt = 0u;
    uint32_t index_prefix = 0xFFFFFFFFu;
    bool in_lds = false;
    bool select_all_ties = false;

    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        if (t == 0u) {
            s->state[0] = 0u;
            s->state[1] = 0u;
            s->state[2] = 0u;
        }
        for (uint32_t i = t; i < 256u; i += stride) {
            for (uint32_t w = 0u; w < waves; ++w) s->hist[w][i] = 0u;
        }
        __syncthreads();
        if (!in_lds) {
            for (uint32_t i = t; i < usable; i += stride) {
                const uint32_t key = qsa_radix_key(scores[i]);
                if (pass == 0u || (key >> (shift + 8u)) == (prefix >> (shift + 8u)))
                    atomicAdd(&s->hist[t >> 5u][(key >> shift) & 0xFFu], 1u);
            }
        } else {
            for (uint32_t j = t; j < cand_cnt; j += stride) {
                const uint32_t key = s->cand_keys[j];
                if ((key >> (shift + 8u)) == (prefix >> (shift + 8u)))
                    atomicAdd(&s->hist[t >> 5u][(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        uint32_t bucket_count = 0u;
        for (uint32_t w = 0u; w < waves; ++w) bucket_count += s->hist[w][255u - t];
        uint32_t exc = 0u;
        uint32_t total = 0u;
        qsa_radix_scan(bucket_count, s->wave_sums, exc, total);
        if (exc < rank && exc + bucket_count >= rank) {
            s->state[0] = 255u - t;
            s->state[1] = rank - exc;
            s->state[2] = bucket_count;
        }
        __syncthreads();
        prefix |= s->state[0] << shift;
        rank = s->state[1];
        const uint32_t count_here = s->state[2];
        if (rank == count_here) select_all_ties = true;
        if (!in_lds && count_here != 0u && count_here <= kQsaRadixCandidates) {
            if (t == 0u) {
                s->state[3] = out_pos;
                s->state[4] = 0u;
            }
            __syncthreads();
            const uint32_t ptop = prefix >> shift;
            for (uint32_t i = t; i < usable; i += stride) {
                const uint32_t key = qsa_radix_key(scores[i]);
                const uint32_t top = key >> shift;
                if (top > ptop) {
                    const uint32_t pos = atomicAdd(&s->state[3], 1u);
                    out[pos] = static_cast<std::int32_t>(index_base + i);
                    if (out_scores != nullptr) out_scores[pos] = scores[i];
                } else if (top == ptop) {
                    const uint32_t cpos = atomicAdd(&s->state[4], 1u);
                    if (cpos < kQsaRadixCandidates) {
                        s->cand_keys[cpos] = key;
                        s->cand_idx[cpos] = i;
                    }
                }
            }
            __syncthreads();
            out_pos = s->state[3];
            cand_cnt = s->state[4];
            in_lds = true;
        } else {
            __syncthreads();
        }
    }

    if (!select_all_ties) {
        uint32_t need = rank;
        for (uint32_t pass = 0u; pass < 4u && need != 0u; ++pass) {
            const uint32_t shift = 24u - 8u * pass;
            if (t == 0u) {
                s->state[0] = 0u;
                s->state[1] = 0u;
            }
            for (uint32_t i = t; i < 256u; i += stride) {
                for (uint32_t w = 0u; w < waves; ++w) s->hist[w][i] = 0u;
            }
            __syncthreads();
            if (in_lds) {
                for (uint32_t j = t; j < cand_cnt; j += stride) {
                    if (s->cand_keys[j] != prefix) continue;
                    const uint32_t idx = s->cand_idx[j];
                    if (pass != 0u &&
                        (idx >> (shift + 8u)) != (index_prefix >> (shift + 8u)))
                        continue;
                    atomicAdd(&s->hist[t >> 5u][(idx >> shift) & 0xFFu], 1u);
                }
            } else {
                for (uint32_t i = t; i < usable; i += stride) {
                    if (qsa_radix_key(scores[i]) != prefix) continue;
                    if (pass != 0u &&
                        (i >> (shift + 8u)) != (index_prefix >> (shift + 8u)))
                        continue;
                    atomicAdd(&s->hist[t >> 5u][(i >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            uint32_t bucket_count = 0u;
            for (uint32_t w = 0u; w < waves; ++w) bucket_count += s->hist[w][t];
            uint32_t exc = 0u;
            uint32_t total = 0u;
            qsa_radix_scan(bucket_count, s->wave_sums, exc, total);
            if (exc < need && exc + bucket_count >= need) {
                s->state[0] = t;
                s->state[1] = need - exc;
            }
            __syncthreads();
            index_prefix =
                (index_prefix & ~(0xFFu << shift)) | (s->state[0] << shift);
            need = s->state[1];
            __syncthreads();
        }
    }

    if (t == 0u) s->state[3] = out_pos;
    __syncthreads();
    if (in_lds) {
        for (uint32_t j = t; j < cand_cnt; j += stride) {
            const uint32_t key = s->cand_keys[j];
            const uint32_t i = s->cand_idx[j];
            if (key > prefix || (key == prefix && i <= index_prefix)) {
                const uint32_t pos = atomicAdd(&s->state[3], 1u);
                out[pos] = static_cast<std::int32_t>(index_base + i);
                if (out_scores != nullptr) out_scores[pos] = scores[i];
            }
        }
    } else {
        for (uint32_t i = t; i < usable; i += stride) {
            const float value = scores[i];
            const uint32_t key = qsa_radix_key(value);
            if (key > prefix || (key == prefix && i <= index_prefix)) {
                const uint32_t pos = atomicAdd(&s->state[3], 1u);
                out[pos] = static_cast<std::int32_t>(index_base + i);
                if (out_scores != nullptr) out_scores[pos] = value;
            }
        }
    }
    __syncthreads();
}

__device__ void qsa_union_select(const float* values, const std::int32_t* block_index,
                                  uint32_t count, uint32_t k, QsaRadixScratch* s,
                                  float* out_values, std::int32_t* out_indices) {
    const uint32_t t = threadIdx.x;
    const uint32_t stride = blockDim.x;
    const uint32_t waves = stride >> 5u;
    if (t == 0u) s->state[3] = 0u;
    __syncthreads();
    for (uint32_t i = t; i < count; i += stride) {
        if (block_index[i] >= 0) atomicAdd(&s->state[3], 1u);
    }
    __syncthreads();
    const uint32_t valid = s->state[3];
    __syncthreads();
    if (k >= valid) {
        if (t == 0u) s->state[3] = 0u;
        __syncthreads();
        for (uint32_t i = t; i < count; i += stride) {
            if (block_index[i] < 0) continue;
            const uint32_t pos = atomicAdd(&s->state[3], 1u);
            out_values[pos] = values[i];
            out_indices[pos] = block_index[i];
        }
        __syncthreads();
        return;
    }
    uint32_t rank = k;
    uint32_t prefix = 0u;
    uint32_t above = 0u;
    for (uint32_t pass = 0u; pass < 4u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        if (t == 0u) {
            s->state[0] = 0u;
            s->state[1] = 0u;
            s->state[2] = 0u;
        }
        for (uint32_t i = t; i < 256u; i += stride) {
            for (uint32_t w = 0u; w < waves; ++w) s->hist[w][i] = 0u;
        }
        __syncthreads();
        for (uint32_t i = t; i < count; i += stride) {
            if (block_index[i] < 0) continue;
            const uint32_t key = qsa_radix_key(values[i]);
            if (pass == 0u || (key >> (shift + 8u)) == (prefix >> (shift + 8u)))
                atomicAdd(&s->hist[t >> 5u][(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        uint32_t bucket_count = 0u;
        for (uint32_t w = 0u; w < waves; ++w) bucket_count += s->hist[w][255u - t];
        uint32_t exc = 0u;
        uint32_t total = 0u;
        qsa_radix_scan(bucket_count, s->wave_sums, exc, total);
        if (exc < rank && exc + bucket_count >= rank) {
            s->state[0] = 255u - t;
            s->state[1] = exc;
            s->state[2] = rank - exc;
        }
        __syncthreads();
        prefix |= s->state[0] << shift;
        above += s->state[1];
        rank = s->state[2];
        __syncthreads();
    }

    uint32_t need = k - above;
    uint32_t index_prefix = 0u;
    for (uint32_t pass = 0u; pass < 4u && need != 0u; ++pass) {
        const uint32_t shift = 24u - 8u * pass;
        if (t == 0u) {
            s->state[0] = 0u;
            s->state[1] = 0u;
        }
        for (uint32_t i = t; i < 256u; i += stride) {
            for (uint32_t w = 0u; w < waves; ++w) s->hist[w][i] = 0u;
        }
        __syncthreads();
        for (uint32_t i = t; i < count; i += stride) {
            if (block_index[i] < 0 || qsa_radix_key(values[i]) != prefix) continue;
            const uint32_t index = static_cast<uint32_t>(block_index[i]);
            if (pass != 0u && (index >> (shift + 8u)) != (index_prefix >> (shift + 8u)))
                continue;
            atomicAdd(&s->hist[t >> 5u][(index >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        uint32_t bucket_count = 0u;
        for (uint32_t w = 0u; w < waves; ++w) bucket_count += s->hist[w][t];
        uint32_t exc = 0u;
        uint32_t total = 0u;
        qsa_radix_scan(bucket_count, s->wave_sums, exc, total);
        if (exc < need && exc + bucket_count >= need) {
            s->state[0] = t;
            s->state[1] = need - exc;
        }
        __syncthreads();
        index_prefix |= s->state[0] << shift;
        need = s->state[1];
        __syncthreads();
    }
    if (t == 0u) s->state[3] = 0u;
    __syncthreads();
    for (uint32_t i = t; i < count; i += stride) {
        const std::int32_t index = block_index[i];
        if (index < 0) continue;
        const float value = values[i];
        if (qsa_radix_key(value) > prefix ||
            (qsa_radix_key(value) == prefix && static_cast<uint32_t>(index) <= index_prefix)) {
            const uint32_t pos = atomicAdd(&s->state[3], 1u);
            if (pos < k) {
                out_values[pos] = value;
                out_indices[pos] = index;
            }
        }
    }
    __syncthreads();
}

constexpr uint32_t kQsaSinglePassBins = 2048u;
constexpr uint32_t kQsaSinglePassWaves = 8u;
constexpr uint32_t kQsaSinglePassThreads = kQsaSinglePassWaves * 32u;

struct QsaSinglePassScratch {
    uint32_t hist[kQsaSinglePassBins];
    uint32_t wave_sums[kQsaSinglePassWaves];
    uint32_t wave_cnt[2][kQsaSinglePassWaves];
    uint32_t state[8];
};

static_assert(sizeof(QsaSinglePassScratch) <= 32768u);

__device__ __forceinline__ void qsa_single_pass_emit_all(
    uint32_t usable, uint32_t top_k, uint32_t blocks, uint32_t complete,
    bool has_partial_tail, uint32_t* words, uint32_t mask_words, int32_t* out,
    int32_t* dense_blocks, uint32_t* dense_count) {
    const uint32_t t = threadIdx.x;
    const uint32_t stride = blockDim.x;
    if (words != nullptr) {
        const uint32_t full_words = usable >> 5u;
        const uint32_t rem_bits = usable & 31u;
        for (uint32_t w = t; w < mask_words; w += stride) {
            if (w < full_words)
                words[w] = 0xFFFFFFFFu;
            else if (w == full_words && rem_bits != 0u)
                words[w] = (1u << rem_bits) - 1u;
            else
                words[w] = 0u;
        }
        __syncthreads();
        if (t == 0u && complete < blocks && (complete >> 5u) < mask_words)
            words[complete >> 5u] |= (1u << (complete & 31u));
    }
    if (out != nullptr) {
        for (uint32_t i = t; i < top_k; i += stride)
            out[i] = i < usable ? static_cast<int32_t>(i) : -1;
    }
    if (dense_blocks != nullptr && dense_count != nullptr) {
        for (uint32_t i = t; i < usable; i += stride)
            dense_blocks[i] = static_cast<int32_t>(i);
        if (t == 0u) {
            uint32_t cnt = usable;
            if (has_partial_tail) {
                dense_blocks[cnt] = static_cast<int32_t>(complete);
                ++cnt;
            }
            *dense_count = cnt;
        }
    }
}

__device__ void qsa_single_pass_select_and_emit(
    const float* __restrict__ scores_row, uint32_t usable, uint32_t k,
    uint32_t out_top_k, uint32_t blocks, uint32_t complete, bool has_partial_tail,
    QsaSinglePassScratch* s, uint32_t* __restrict__ words, uint32_t mask_words,
    int32_t* __restrict__ out, int32_t* __restrict__ dense_blocks,
    uint32_t* __restrict__ dense_count) {
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t wave = t >> 5u;
    const uint32_t lane_mask = (1u << lane) - 1u;

    if (usable <= k) {
        qsa_single_pass_emit_all(usable, out_top_k, blocks, complete, has_partial_tail,
                                 words, mask_words, out, dense_blocks, dense_count);
        return;
    }

    const uint32_t usable4 =
        ((reinterpret_cast<uintptr_t>(scores_row) & 15u) == 0u) ? (usable & ~3u) : 0u;
    uint32_t rank = k;
    uint32_t prefix = 0u;
    bool inclusive = false;

    constexpr uint32_t kShifts[3] = {21u, 10u, 0u};
    constexpr uint32_t kBins[3] = {2048u, 2048u, 1024u};
    constexpr uint32_t kPerThread[3] = {8u, 8u, 4u};
    constexpr uint32_t kPrevShifts[3] = {0u, 21u, 10u};

    for (uint32_t pass = 0u; pass < 3u; ++pass) {
        const uint32_t shift = kShifts[pass];
        const uint32_t nbins = kBins[pass];
        const uint32_t per_t = kPerThread[pass];
        const uint32_t bmask = nbins - 1u;
        const uint32_t prev_shift = kPrevShifts[pass];
        const uint32_t prev_prefix = prefix >> prev_shift;

        for (uint32_t i = t; i < nbins; i += kQsaSinglePassThreads) s->hist[i] = 0u;
        __syncthreads();

        auto accum_key = [&](bool valid, uint32_t key) {
            const bool match = valid && (pass == 0u || (key >> prev_shift) == prev_prefix);
            const uint32_t bin = (key >> shift) & bmask;
            const uint32_t b0 = __shfl(bin, 0);
            const bool all_same =
                static_cast<uint32_t>(__ballot(match && (bin == b0))) == 0xFFFFFFFFu;
            if (all_same) {
                if (lane == 0u) atomicAdd(&s->hist[b0], 32u);
            } else if (match) {
                atomicAdd(&s->hist[bin], 1u);
            }
        };

        for (uint32_t base = 0u; base < usable4; base += kQsaSinglePassThreads * 4u) {
            const uint32_t idx = base + t * 4u;
            const bool valid = idx < usable4;
            float4 v = valid ? *reinterpret_cast<const float4*>(scores_row + idx)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            accum_key(valid, valid ? qsa_radix_key(v.x) : 0u);
            accum_key(valid, valid ? qsa_radix_key(v.y) : 0u);
            accum_key(valid, valid ? qsa_radix_key(v.z) : 0u);
            accum_key(valid, valid ? qsa_radix_key(v.w) : 0u);
        }
        for (uint32_t i = usable4 + t; i < usable; i += kQsaSinglePassThreads) {
            const uint32_t key = qsa_radix_key(scores_row[i]);
            if (pass == 0u || (key >> prev_shift) == prev_prefix)
                atomicAdd(&s->hist[(key >> shift) & bmask], 1u);
        }
        __syncthreads();

        const uint32_t hi_bin = (nbins - 1u) - t * per_t;
        uint32_t local_sum = 0u;
        for (uint32_t j = 0u; j < per_t; ++j) local_sum += s->hist[hi_bin - j];
        uint32_t exc = 0u;
        uint32_t total = 0u;
        qsa_radix_scan(local_sum, s->wave_sums, exc, total);
        if (exc < rank && exc + local_sum >= rank) {
            uint32_t acc = exc;
            for (uint32_t j = 0u; j < per_t; ++j) {
                const uint32_t b = hi_bin - j;
                const uint32_t c = s->hist[b];
                if (acc < rank && acc + c >= rank) {
                    s->state[0] = b;
                    s->state[1] = rank - acc;
                    s->state[2] = c;
                    break;
                }
                acc += c;
            }
        }
        __syncthreads();

        prefix |= s->state[0] << shift;
        rank = s->state[1];
        const uint32_t count_here = s->state[2];
        if (rank == count_here) {
            inclusive = true;
            break;
        }
    }

    const bool emit_list = (dense_blocks != nullptr && dense_count != nullptr) || (out != nullptr);
    constexpr uint32_t kChunkBlocks = kQsaSinglePassBins * 32u;
    uint32_t eq_rem = inclusive ? 0u : rank;
    uint32_t out_pos = 0u;
    uint32_t buf_id = 0u;

    for (uint32_t chunk_base = 0u; chunk_base < usable; chunk_base += kChunkBlocks) {
        const uint32_t chunk_end =
            usable - chunk_base < kChunkBlocks ? usable : (chunk_base + kChunkBlocks);
        const uint32_t chunk_words = (chunk_end - chunk_base + 31u) >> 5u;

        for (uint32_t base = chunk_base; base < chunk_end; base += kQsaSinglePassThreads) {
            const uint32_t idx = base + t;
            const bool valid = idx < chunk_end;
            const uint32_t key = valid ? qsa_radix_key(scores_row[idx]) : 0u;
            bool take = false;
            if (inclusive) {
                take = valid && (key >= prefix);
            } else {
                const bool is_gt = valid && (key > prefix);
                if (eq_rem > 0u) {
                    const bool is_eq = valid && (key == prefix);
                    const uint32_t eq_m = static_cast<uint32_t>(__ballot(is_eq));
                    const uint32_t eq_w = __popc(eq_m);
                    const uint32_t eq_before_lane = __popc(eq_m & lane_mask);
                    if (lane == 0u) s->wave_cnt[buf_id][wave] = eq_w;
                    __syncthreads();
                    uint32_t eq_before_wave = 0u;
                    uint32_t eq_chunk = 0u;
#pragma unroll
                    for (uint32_t w = 0u; w < kQsaSinglePassWaves; ++w) {
                        const uint32_t c = s->wave_cnt[buf_id][w];
                        if (w < wave) eq_before_wave += c;
                        eq_chunk += c;
                    }
                    buf_id ^= 1u;
                    take = is_gt || (is_eq && (eq_before_wave + eq_before_lane < eq_rem));
                    eq_rem = eq_rem > eq_chunk ? (eq_rem - eq_chunk) : 0u;
                } else {
                    take = is_gt;
                }
            }
            const uint32_t take_m = static_cast<uint32_t>(__ballot(take));
            const uint32_t local_word = ((base - chunk_base) >> 5u) + wave;
            if (lane == 0u) {
                if (words != nullptr) {
                    const uint32_t word_idx = (chunk_base >> 5u) + local_word;
                    if (word_idx < mask_words) words[word_idx] = take_m;
                }
                if (emit_list && local_word < chunk_words) {
                    s->hist[local_word] = take_m;
                }
            }
        }

        if (emit_list) {
            __syncthreads();
            const uint32_t w_per =
                (chunk_words + kQsaSinglePassThreads - 1u) / kQsaSinglePassThreads;
            const uint32_t w0 = t * w_per;
            const uint32_t w1 = w0 + w_per < chunk_words ? (w0 + w_per) : chunk_words;
            uint32_t my_cnt = 0u;
            for (uint32_t w = w0; w < w1; ++w) my_cnt += __popc(s->hist[w]);
            uint32_t exc = 0u;
            uint32_t chunk_total = 0u;
            qsa_radix_scan(my_cnt, s->wave_sums, exc, chunk_total);
            uint32_t pos = out_pos + exc;
            for (uint32_t w = w0; w < w1; ++w) {
                uint32_t bits = s->hist[w];
                while (bits != 0u) {
                    const uint32_t bit =
                        static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
                    bits &= bits - 1u;
                    const int32_t blk = static_cast<int32_t>(chunk_base + w * 32u + bit);
                    if (dense_blocks != nullptr) dense_blocks[pos] = blk;
                    if (out != nullptr) out[pos] = blk;
                    ++pos;
                }
            }
            out_pos += chunk_total;
            if (chunk_end < usable) __syncthreads();
        }
    }

    if (words != nullptr) {
        const uint32_t written_words = ((usable + kQsaSinglePassThreads - 1u) >> 8u) * 8u;
        for (uint32_t w = written_words + t; w < mask_words; w += kQsaSinglePassThreads)
            words[w] = 0u;
        __syncthreads();
        if (t == 0u && complete < blocks && (complete >> 5u) < mask_words)
            words[complete >> 5u] |= (1u << (complete & 31u));
    }
    if (out != nullptr) {
        for (uint32_t i = k + t; i < out_top_k; i += kQsaSinglePassThreads) out[i] = -1;
    }
    if (dense_blocks != nullptr && dense_count != nullptr && t == 0u) {
        uint32_t cnt = k;
        if (has_partial_tail) {
            dense_blocks[cnt] = static_cast<int32_t>(complete);
            ++cnt;
        }
        *dense_count = cnt;
    }
}

__global__ __launch_bounds__(kQsaSinglePassThreads, 2) void qsa_topk_single_pass_kernel(
    QsaTopkArgs args) {
    const uint32_t row = blockIdx.x;
    if (row >= args.rows) return;
    __shared__ QsaSinglePassScratch scratch;

    const uint32_t top_k =
        args.top_k < kQsaSelectMaxTopK ? args.top_k : kQsaSelectMaxTopK;
    const uint32_t vis_tokens = args.positions[row] + 1u;
    const uint32_t complete = vis_tokens / args.compress_ratio;
    const uint32_t visible = complete < args.blocks ? complete : args.blocks;
    const uint32_t usable = visible < args.block_count ? visible : args.block_count;
    const uint32_t k = usable < top_k ? usable : top_k;
    const bool has_partial_tail =
        (complete < args.blocks) && ((vis_tokens % args.compress_ratio) != 0u);

    uint32_t* words = args.block_mask != nullptr
        ? reinterpret_cast<uint32_t*>(
              args.block_mask + static_cast<uint64_t>(row) * args.mask_row_bytes)
        : nullptr;
    const uint32_t full_mask_words = (args.blocks + 31u) / 32u;
    const uint32_t cap_mask_words = args.mask_row_bytes / 4u;
    const uint32_t mask_words =
        full_mask_words < cap_mask_words ? full_mask_words : cap_mask_words;
    int32_t* out = args.selected != nullptr
        ? args.selected + static_cast<uint64_t>(row) * args.selected_row_stride
        : nullptr;
    int32_t* dense_blocks = (args.dense_blocks != nullptr && args.dense_counts != nullptr)
        ? args.dense_blocks + static_cast<uint64_t>(row) * args.dense_row_stride
        : nullptr;
    uint32_t* dense_count = (args.dense_blocks != nullptr && args.dense_counts != nullptr)
        ? args.dense_counts + row
        : nullptr;

    qsa_single_pass_select_and_emit(
        args.scores + static_cast<uint64_t>(row) * args.score_row_stride,
        usable, k, args.top_k, args.blocks, complete, has_partial_tail, &scratch, words,
        mask_words, out, dense_blocks, dense_count);
}

__global__ __launch_bounds__(kQsaTopkMaxThreads) void qsa_topk_kernel(QsaTopkArgs args) {
    const uint32_t row = blockIdx.x;
    if (row >= args.rows) return;
    const uint32_t t = threadIdx.x;

    __shared__ QsaRadixScratch radix_scratch;
    extern __shared__ __align__(16) uint8_t qsa_topk_dynamic[];

    const uint32_t top_k =
        args.top_k < kQsaSelectMaxTopK ? args.top_k : kQsaSelectMaxTopK;
    uint32_t half = kQsaSelectChunk;
    while (half < top_k) half <<= 1u;
    const uint32_t count = half * 2u;
    float* scores = reinterpret_cast<float*>(qsa_topk_dynamic);
    int32_t* indices =
        reinterpret_cast<int32_t*>(qsa_topk_dynamic + count * sizeof(float));
    float* out_scores = reinterpret_cast<float*>(
        qsa_topk_dynamic + count * (sizeof(float) + sizeof(int32_t)));
    int32_t* out_indices = reinterpret_cast<int32_t*>(
        qsa_topk_dynamic + count * (sizeof(float) + sizeof(int32_t)) +
        half * sizeof(float));
    const uint32_t visible = [] (uint32_t position, uint32_t compress, uint32_t blocks) {
        const uint32_t complete = (position + 1u) / compress;
        return complete < blocks ? complete : blocks;
    }(args.positions[row], args.compress_ratio, args.blocks);
    const uint32_t usable = visible > args.block_begin
        ? (visible - args.block_begin < args.block_count
               ? visible - args.block_begin
               : args.block_count)
        : 0u;

    const uint32_t block_max = visible < top_k ? visible : top_k;
    const bool select_once = args.first != 0u && args.last != 0u &&
                             args.block_begin == 0u && usable == visible &&
                             usable <= 65536u;
    if (select_once) {
        if (block_max != 0u)
            qsa_radix_select(
                args.scores + static_cast<uint64_t>(row) * args.score_row_stride,
                usable, block_max, &radix_scratch, indices, nullptr, 0u);
    } else {
        for (uint32_t i = t; i < count; i += blockDim.x) {
            if (i >= half || args.first != 0u) {
                scores[i] = -INFINITY;
                indices[i] = -1;
            } else {
                scores[i] = args.state_scores[static_cast<uint64_t>(row) * count + i];
                indices[i] = args.state_indices[static_cast<uint64_t>(row) * count + i];
            }
        }
        __syncthreads();

        if (usable != 0u) {
            const uint32_t want = usable < top_k ? usable : top_k;
            qsa_radix_select(
                args.scores + static_cast<uint64_t>(row) * args.score_row_stride,
                usable, want, &radix_scratch, indices + half, scores + half,
                args.block_begin);
        }

        if (args.legacy_merge != 0u || top_k < kQsaTopkUnionSelectMinTopK) {
            qsa_sort_candidates_ascending(scores, indices, half, half);
            qsa_merge_descending(scores, indices, count);
        } else {
            const uint32_t keep = args.last != 0u ? block_max : half;
            for (uint32_t i = t; i < half; i += blockDim.x) {
                out_scores[i] = -INFINITY;
                out_indices[i] = -1;
            }
            __syncthreads();
            qsa_union_select(scores, indices, count, keep, &radix_scratch,
                             out_scores, out_indices);
            for (uint32_t i = t; i < half; i += blockDim.x) {
                scores[i] = out_scores[i];
                indices[i] = out_indices[i];
            }
            __syncthreads();
        }

        if (args.last == 0u) {
            for (uint32_t i = t; i < half; i += blockDim.x) {
                args.state_scores[static_cast<uint64_t>(row) * count + i] = scores[i];
                args.state_indices[static_cast<uint64_t>(row) * count + i] = indices[i];
            }
            return;
        }
    }

    int32_t* out = args.selected != nullptr
        ? args.selected + static_cast<uint64_t>(row) * args.selected_row_stride
        : nullptr;
    int32_t* dense_blocks = (args.dense_blocks != nullptr && args.dense_counts != nullptr)
        ? args.dense_blocks + static_cast<uint64_t>(row) * args.dense_row_stride
        : nullptr;
    uint32_t* dense_count = (args.dense_blocks != nullptr && args.dense_counts != nullptr)
        ? args.dense_counts + row
        : nullptr;
    if (out != nullptr || dense_blocks != nullptr) {
        uint32_t width = 1u;
        while (width < block_max) width <<= 1u;
        for (uint32_t i = block_max + t; i < width; i += blockDim.x) indices[i] = INT32_MAX;
        __syncthreads();
        for (uint32_t size = 2u; size <= width; size <<= 1u) {
            for (uint32_t distance = size >> 1u; distance; distance >>= 1u) {
                for (uint32_t pair = t; pair < width / 2u; pair += blockDim.x) {
                    const uint32_t i = (pair / distance) * (distance * 2u) + pair % distance;
                    const int32_t x = indices[i], y = indices[i + distance];
                    const bool ascending = (i & size) == 0u;
                    indices[i] = ascending ? min(x, y) : max(x, y);
                    indices[i + distance] = ascending ? max(x, y) : min(x, y);
                }
                __syncthreads();
            }
        }
        if (out != nullptr) {
            for (uint32_t i = t; i < args.top_k; i += blockDim.x)
                out[i] = i < block_max ? indices[i] : -1;
        }
        if (dense_blocks != nullptr) {
            for (uint32_t i = t; i < block_max; i += blockDim.x)
                dense_blocks[i] = indices[i];
        }
    }
    const uint32_t vis_tokens = args.positions[row] + 1u;
    const uint32_t complete = vis_tokens / args.compress_ratio;
    if (dense_blocks != nullptr && dense_count != nullptr && t == 0u) {
        uint32_t cnt = block_max;
        if (complete < args.blocks && (vis_tokens % args.compress_ratio) != 0u) {
            dense_blocks[cnt] = static_cast<int32_t>(complete);
            ++cnt;
        }
        *dense_count = cnt;
    }
    if (args.block_mask != nullptr) {
        uint32_t* words = reinterpret_cast<uint32_t*>(
            args.block_mask + static_cast<uint64_t>(row) * args.mask_row_bytes);
        const uint32_t full_mask_words = (args.blocks + 31u) / 32u;
        const uint32_t cap_mask_words = args.mask_row_bytes / 4u;
        const uint32_t mask_words =
            full_mask_words < cap_mask_words ? full_mask_words : cap_mask_words;
        for (uint32_t i = t; i < mask_words; i += blockDim.x) words[i] = 0u;
        __syncthreads();
        for (uint32_t i = t; i < block_max; i += blockDim.x) {
            const uint32_t block = static_cast<uint32_t>(indices[i]);
            if (block < args.blocks && (block >> 5u) < mask_words)
                atomicOr(&words[block >> 5u], 1u << (block & 31u));
        }
        if (t == 0u && complete < args.blocks && (complete >> 5u) < mask_words)
            atomicOr(&words[complete >> 5u], 1u << (complete & 31u));
    }
}

__device__ __forceinline__ float qsa_bf16_bits_value(uint32_t bits) {
    return __uint_as_float(bits << 16u);
}

__device__ __forceinline__ uint32_t qsa_bf16_bits_from(float value) {
    return static_cast<uint32_t>(__bfloat16_as_ushort(__float2bfloat16(value)));
}

__global__ __launch_bounds__(kQsaHeadDim) void qsa_rope_kernel(QsaRopeArgs args) {
    const uint32_t row = blockIdx.x;
    const uint32_t half = args.rotary_dim / 2u;
    const float position = static_cast<float>(args.positions[row]);
    __shared__ float s_cos[64];
    __shared__ float s_sin[64];
    for (uint32_t j = threadIdx.x; j < half; j += blockDim.x) {
        const float exponent = -2.0f * static_cast<float>(j) /
                               static_cast<float>(args.rotary_dim);
        const float frequency = args.inv_freq != nullptr
                                    ? static_cast<float>(args.inv_freq[j])
                                    : powf(args.theta, exponent);
        const float angle = (position / args.position_scale) * frequency;
        s_cos[j] = cosf(angle) * args.attention_factor;
        s_sin[j] = sinf(angle) * args.attention_factor;
    }
    __syncthreads();
    const bool aligned = (reinterpret_cast<uintptr_t>(args.x) & 15u) == 0u && half % 8u == 0u;
    const uint32_t chunks = aligned ? half / 8u : 0u;
    for (uint32_t head = 0; head < args.heads; ++head) {
        shelf::bf16_t* base =
            args.x + (static_cast<std::uint64_t>(row) * args.heads + head) * args.head_dim;
        for (uint32_t chunk = threadIdx.x; chunk < chunks; chunk += blockDim.x) {
            const uint32_t offset = chunk * 8u;
            const uint4 low = *reinterpret_cast<const uint4*>(base + offset);
            const uint4 high = *reinterpret_cast<const uint4*>(base + half + offset);
            const uint32_t lw[4] = {low.x, low.y, low.z, low.w};
            const uint32_t hw[4] = {high.x, high.y, high.z, high.w};
            uint32_t lo[4];
            uint32_t hi[4];
            #pragma unroll
            for (uint32_t p = 0u; p < 4u; ++p) {
                const uint32_t j = offset + 2u * p;
                const float c0 = s_cos[j];
                const float s0 = s_sin[j];
                const float c1 = s_cos[j + 1u];
                const float s1 = s_sin[j + 1u];
                const float a0 = qsa_bf16_bits_value(lw[p] & 0xFFFFu);
                const float a1 = qsa_bf16_bits_value(lw[p] >> 16u);
                const float b0 = qsa_bf16_bits_value(hw[p] & 0xFFFFu);
                const float b1 = qsa_bf16_bits_value(hw[p] >> 16u);
                lo[p] = qsa_bf16_bits_from(a0 * c0 - b0 * s0) |
                        (qsa_bf16_bits_from(a1 * c1 - b1 * s1) << 16u);
                hi[p] = qsa_bf16_bits_from(b0 * c0 + a0 * s0) |
                        (qsa_bf16_bits_from(b1 * c1 + a1 * s1) << 16u);
            }
            *reinterpret_cast<uint4*>(base + offset) =
                uint4{lo[0], lo[1], lo[2], lo[3]};
            *reinterpret_cast<uint4*>(base + half + offset) =
                uint4{hi[0], hi[1], hi[2], hi[3]};
        }
        for (uint32_t j = chunks * 8u + threadIdx.x; j < half; j += blockDim.x) {
            const float x0 = bf16_value(base + j);
            const float x1 = bf16_value(base + j + half);
            base[j] = bf16_from(x0 * s_cos[j] - x1 * s_sin[j]);
            base[j + half] = bf16_from(x1 * s_cos[j] + x0 * s_sin[j]);
        }
    }
}

__device__ __forceinline__ void qsa_coarse_score_cta_body(
    const bf16_t* q_rows, uint32_t q_row_stride,
    const bf16_t* coarse,
    float* score_rows, uint32_t score_row_stride,
    uint32_t coarse_begin, uint32_t coarse_group, uint32_t coarse_here,
    uint32_t valid_rows, float scale, float lambda_rope, float lambda_nope) {
    const uint32_t t = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t mt = t >> 5u;
    if (mt * 4u >= valid_rows) return;
#if defined(__gfx1201__) || defined(__gfx1200__)
    const uint32_t hi = lane >> 4u;
    const uint32_t lo = lane & 15u;

    const uint32_t r_lane = mt * 4u + (lo >> 2u);
    const uint32_t h_lane = lo & 3u;
    const bool q_valid = r_lane < valid_rows;
    const bf16_t* q_ptr = q_valid
        ? (q_rows + static_cast<uint64_t>(r_lane) * q_row_stride +
           static_cast<uint64_t>(h_lane) * kQsaHeadDim + 4u * hi)
        : nullptr;

    qsa_wbf8_t qfrag_max[8];
    qsa_wbf8_t qfrag_min[8];
#pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        if (q_valid) {
            const float lam = ks < 4u ? lambda_rope : lambda_nope;
            const float alpha = 0.5f * (1.0f + lam);
            const float beta = 0.5f * (1.0f - lam);
            const bf16_t* p = q_ptr + ks * 16u;
            qsa_wbf8_t fm{};
            qsa_wbf8_t fn{};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float v0 = bf16_value(p + j);
                const float v1 = bf16_value(p + 8u + j);
                const float hi0 = v0 >= 0.0f ? (alpha * v0) : (beta * v0);
                const float lo0 = v0 >= 0.0f ? (beta * v0) : (alpha * v0);
                const float hi1 = v1 >= 0.0f ? (alpha * v1) : (beta * v1);
                const float lo1 = v1 >= 0.0f ? (beta * v1) : (alpha * v1);
                fm[j] = static_cast<short>(bf16_from(hi0).data);
                fn[j] = static_cast<short>(bf16_from(lo0).data);
                fm[4u + j] = static_cast<short>(bf16_from(hi1).data);
                fn[4u + j] = static_cast<short>(bf16_from(lo1).data);
            }
            qfrag_max[ks] = fm;
            qfrag_min[ks] = fn;
        } else {
            qfrag_max[ks] = qsa_wbf8_t{};
            qfrag_min[ks] = qsa_wbf8_t{};
        }
    }

    const uint32_t ra = mt * 4u + 2u * hi;
    const bool ra_valid = ra < valid_rows;
    const bool rb_valid = ra + 1u < valid_rows;
    float* dst_a = ra_valid
        ? (score_rows + static_cast<uint64_t>(ra) * score_row_stride + coarse_group)
        : nullptr;
    float* dst_b = rb_valid
        ? (score_rows + static_cast<uint64_t>(ra + 1u) * score_row_stride + coarse_group)
        : nullptr;

    const uint32_t c_base = coarse_begin + coarse_group;
    const uint32_t c_last = c_base + coarse_here - 1u;

    for (uint32_t chunk = 0u; chunk < coarse_here; chunk += 16u) {
        const uint32_t col = chunk + lo;
        const uint32_t c_idx = (c_base + col <= c_last) ? (c_base + col) : c_last;
        const bf16_t* kmax_p =
            coarse + static_cast<uint64_t>(c_idx) * (2u * kQsaHeadDim) + 4u * hi;
        const bf16_t* kmin_p = kmax_p + kQsaHeadDim;
        qsa_wf8_t c0 = {};
#pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t off = ks * 16u;
            const qsa_wbf8_t fb_max = qsa_pack_frag(
                *reinterpret_cast<const uint2*>(kmax_p + off),
                *reinterpret_cast<const uint2*>(kmax_p + off + 8u));
            const qsa_wbf8_t fb_min = qsa_pack_frag(
                *reinterpret_cast<const uint2*>(kmin_p + off),
                *reinterpret_cast<const uint2*>(kmin_p + off + 8u));
            c0 = qsa_wmma(qfrag_max[ks], fb_max, c0);
            c0 = qsa_wmma(qfrag_min[ks], fb_min, c0);
        }
        if (col < coarse_here) {
            if (ra_valid) {
                dst_a[col] =
                    (fmaxf(c0[0], 0.0f) + fmaxf(c0[1], 0.0f) +
                     fmaxf(c0[2], 0.0f) + fmaxf(c0[3], 0.0f)) * scale;
            }
            if (rb_valid) {
                dst_b[col] =
                    (fmaxf(c0[4], 0.0f) + fmaxf(c0[5], 0.0f) +
                     fmaxf(c0[6], 0.0f) + fmaxf(c0[7], 0.0f)) * scale;
            }
        }
    }
#else
    const uint32_t lane_dim = lane * (kQsaHeadDim / 32u);
    const float lam = lane_dim < 64u ? lambda_rope : lambda_nope;
    const float alpha = 0.5f * (1.0f + lam);
    const float beta = 0.5f * (1.0f - lam);
    for (uint32_t r_off = 0u; r_off < 4u; ++r_off) {
        const uint32_t r = mt * 4u + r_off;
        if (r >= valid_rows) break;
        const bf16_t* q_row = q_rows + static_cast<uint64_t>(r) * q_row_stride;
        for (uint32_t c = 0u; c < coarse_here; ++c) {
            const bf16_t* kmx = coarse +
                static_cast<uint64_t>(coarse_begin + coarse_group + c) * (2u * kQsaHeadDim) + lane_dim;
            const bf16_t* kmn = kmx + kQsaHeadDim;
            float total = 0.0f;
            for (uint32_t h = 0u; h < 4u; ++h) {
                const bf16_t* qp = q_row + static_cast<uint64_t>(h) * kQsaHeadDim + lane_dim;
                float dot = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const float qv = bf16_value(qp + j);
                    const float qhi = qv >= 0.0f ? (alpha * qv) : (beta * qv);
                    const float qlo = qv >= 0.0f ? (beta * qv) : (alpha * qv);
                    dot += qhi * bf16_value(kmx + j) + qlo * bf16_value(kmn + j);
                }
                dot += __shfl_xor(dot, 16u);
                dot += __shfl_xor(dot, 8u);
                dot += __shfl_xor(dot, 4u);
                dot += __shfl_xor(dot, 2u);
                dot += __shfl_xor(dot, 1u);
                total += fmaxf(dot, 0.0f);
            }
            if (lane == 0u) {
                score_rows[static_cast<uint64_t>(r) * score_row_stride + coarse_group + c] =
                    total * scale;
            }
        }
    }
#endif
}

__global__ __launch_bounds__(kQsaThreads, 4) void qsa_coarse_score_slices_kernel(
    QsaCoarseScoreBatchedArgs args) {
    const ::shelf::runtime::DeviceRequestDescriptor req = args.requests[blockIdx.z];
    const uint32_t tile_end = args.row_tile_begin + args.row_tile_rows;
    const uint32_t request_end = req.row_begin + req.row_count;
    const uint32_t begin = req.row_begin > args.row_tile_begin
        ? req.row_begin
        : args.row_tile_begin;
    const uint32_t end = request_end < tile_end ? request_end : tile_end;
    if (end <= begin) return;
    const uint32_t row_group = blockIdx.x * kQsaScoreRowsPerCta;
    const uint32_t window_rows = end - begin;
    if (row_group >= window_rows) return;
    const uint32_t valid_rows = window_rows - row_group < kQsaScoreRowsPerCta
        ? window_rows - row_group
        : kQsaScoreRowsPerCta;

    const uint32_t request_coarse = (req.sequence_length / args.compress_ratio) >> 4u;
    const uint32_t slice_coarse = request_coarse < args.max_coarse_blocks
        ? request_coarse
        : args.max_coarse_blocks;
    if (slice_coarse <= args.coarse_begin) return;
    const uint32_t coarse_here_total = slice_coarse - args.coarse_begin < args.coarse_count
        ? slice_coarse - args.coarse_begin
        : args.coarse_count;
    const uint32_t block_tile = args.block_tile == 0u ? kQsaScoreBlocksPerCta : args.block_tile;
    const uint32_t coarse_group = blockIdx.y * block_tile;
    if (coarse_group >= coarse_here_total) return;
    const uint32_t coarse_here = coarse_here_total - coarse_group < block_tile
        ? coarse_here_total - coarse_group
        : block_tile;

    const uint32_t absolute_row = begin + row_group;
    const uint32_t slot = args.row_sequence_slots[absolute_row];
    if (slot >= args.max_sequences) {
        float* dst = args.scores +
            static_cast<uint64_t>(absolute_row - args.row_tile_begin) * args.score_row_stride;
        for (uint32_t i = threadIdx.x; i < valid_rows * coarse_here; i += blockDim.x)
            dst[static_cast<uint64_t>(i / coarse_here) * args.score_row_stride +
                coarse_group + i % coarse_here] = -INFINITY;
        return;
    }
    const bf16_t* coarse = args.coarse_base +
        static_cast<uint64_t>(slot) * args.coarse_slot_stride +
        static_cast<uint64_t>(args.state_index) * args.coarse_layer_stride;

    qsa_coarse_score_cta_body(
        args.q + static_cast<uint64_t>(absolute_row) * args.q_row_stride,
        args.q_row_stride, coarse,
        args.scores + static_cast<uint64_t>(absolute_row - args.row_tile_begin) *
                          args.score_row_stride,
        args.score_row_stride, args.coarse_begin, coarse_group, coarse_here,
        valid_rows, args.scale, args.lambda_rope, args.lambda_nope);
}

__global__ __launch_bounds__(kQsaSinglePassThreads, 2) void qsa_coarse_topk_kernel(
    QsaCoarseTopkArgs args) {
    const uint32_t row = blockIdx.x;
    if (row >= args.rows) return;
    __shared__ QsaSinglePassScratch scratch;

    const uint32_t top_m =
        args.top_m < kQsaCoarseMaxTopM ? args.top_m : kQsaCoarseMaxTopM;
    const uint32_t vis_tokens = args.positions[row] + 1u;
    const uint32_t complete_fine = vis_tokens / args.compress_ratio;
    const uint32_t visible_fine = complete_fine < args.max_blocks ? complete_fine : args.max_blocks;
    const uint32_t complete_coarse = visible_fine >> 4u;
    const uint32_t usable = complete_coarse < args.coarse_count ? complete_coarse : args.coarse_count;
    const uint32_t k = usable < top_m ? usable : top_m;
    const bool has_partial_coarse = (visible_fine & 15u) != 0u;

    int32_t* dst = args.coarse_selected +
        static_cast<uint64_t>(row) * args.selected_row_stride;
    uint32_t* dst_cnt = args.coarse_counts + row;

    qsa_single_pass_select_and_emit(
        args.scores + static_cast<uint64_t>(row) * args.score_row_stride,
        usable, k, top_m, (args.max_blocks + 15u) >> 4u, complete_coarse, has_partial_coarse,
        &scratch, nullptr, 0u, nullptr, dst, dst_cnt);
}

__global__ __launch_bounds__(256u, 2) void qsa_fine_score_selected_kernel(
    QsaFineStage2Args args) {
    const uint32_t row = blockIdx.x;
    if (row >= args.rows) return;
    const uint32_t t = threadIdx.x;
    const uint32_t warp = t >> 5u;
    const uint32_t lane = t & 31u;

    __shared__ bf16_t q_stage[4][kQsaHeadDim];
    const bf16_t* q_row = args.q + static_cast<uint64_t>(row) * args.q_row_stride;
    for (uint32_t i = t; i < 4u * kQsaHeadDim; i += 256u) {
        q_stage[i >> 7u][i & 127u] = q_row[i];
    }
    __syncthreads();

    const uint32_t slot = args.row_sequence_slots[row];
    const uint32_t complete = min((args.positions[row] + 1u) / args.compress_ratio, args.max_blocks);
    const uint32_t c_cnt = args.coarse_counts[row];
    if (c_cnt == 0u || slot >= args.max_sequences) return;

    const int32_t* c_sel = args.coarse_selected +
        static_cast<uint64_t>(row) * args.coarse_row_stride;
    const uint64_t pooled_elem_off =
        static_cast<uint64_t>(slot) * args.pooled_slot_stride +
        static_cast<uint64_t>(args.state_index) * args.pooled_layer_stride;
    float* dst_scores = args.fine_scores +
        static_cast<uint64_t>(row) * args.fine_score_row_stride;

    const uint32_t last_cg = static_cast<uint32_t>(c_sel[c_cnt - 1u]);
    const uint32_t last_base = last_cg << 4u;
    const uint32_t last_valid = (last_base < complete)
        ? min(16u, complete - last_base)
        : 0u;
    const uint32_t valid_fine = min(
        (c_cnt - 1u) * 16u + last_valid, args.fine_score_row_stride);

    const uint32_t lane_dim = lane * 4u;
    if (args.index_dtype == kQsaIndexBf16) {
        const bf16_t* pooled = args.pooled_base + pooled_elem_off;
        for (uint32_t f = warp; f < valid_fine; f += 8u) {
            const uint32_t cg = static_cast<uint32_t>(c_sel[f >> 4u]);
            const uint32_t blk = (cg << 4u) + (f & 15u);
            const bf16_t* kp = pooled + static_cast<uint64_t>(blk) * kQsaHeadDim + lane_dim;
            const float k0 = bf16_value(kp + 0u);
            const float k1 = bf16_value(kp + 1u);
            const float k2 = bf16_value(kp + 2u);
            const float k3 = bf16_value(kp + 3u);
            float total = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const bf16_t* qp = &q_stage[h][lane_dim];
                float dot = bf16_value(qp + 0u) * k0 + bf16_value(qp + 1u) * k1 +
                            bf16_value(qp + 2u) * k2 + bf16_value(qp + 3u) * k3;
                dot += __shfl_xor(dot, 16u);
                dot += __shfl_xor(dot, 8u);
                dot += __shfl_xor(dot, 4u);
                dot += __shfl_xor(dot, 2u);
                dot += __shfl_xor(dot, 1u);
                total += fmaxf(dot, 0.0f);
            }
            if (lane == 0u) {
                dst_scores[f] = total * args.scale;
            }
        }
    } else {
        const uint8_t* pooled_u8 =
            reinterpret_cast<const uint8_t*>(args.pooled_base) + pooled_elem_off;
        const uint16_t* scales_layer =
            args.pooled_scales_base +
            static_cast<uint64_t>(slot) * args.pooled_scale_slot_stride +
            static_cast<uint64_t>(args.state_index) * args.pooled_scale_layer_stride;
        for (uint32_t f = warp; f < valid_fine; f += 8u) {
            const uint32_t cg = static_cast<uint32_t>(c_sel[f >> 4u]);
            const uint32_t blk = (cg << 4u) + (f & 15u);
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                pooled_u8 + static_cast<uint64_t>(blk) * kQsaHeadDim + lane_dim);
            const uint16_t raw_scale = lane == 0u ? scales_layer[blk] : 0u;
            float k0, k1, k2, k3;
            qsa_decode_int8_x4(packed, k0, k1, k2, k3);
            float total = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                const bf16_t* qp = &q_stage[h][lane_dim];
                float dot = bf16_value(qp + 0u) * k0 + bf16_value(qp + 1u) * k1 +
                            bf16_value(qp + 2u) * k2 + bf16_value(qp + 3u) * k3;
                dot += __shfl_xor(dot, 16u);
                dot += __shfl_xor(dot, 8u);
                dot += __shfl_xor(dot, 4u);
                dot += __shfl_xor(dot, 2u);
                dot += __shfl_xor(dot, 1u);
                total += fmaxf(dot, 0.0f);
            }
            if (lane == 0u) {
                dst_scores[f] = total * args.scale * __half2float(__ushort_as_half(raw_scale));
            }
        }
    }
}

__global__ __launch_bounds__(kQsaSinglePassThreads, 2) void qsa_fine_topk_selected_kernel(
    QsaFineStage2Args args) {
    const uint32_t row = blockIdx.x;
    if (row >= args.rows) return;
    const uint32_t t = threadIdx.x;
    __shared__ QsaSinglePassScratch scratch;
    __shared__ int32_t sel_idx[kQsaSelectMaxTopK];
    __shared__ uint32_t sel_cnt_s;

    const uint32_t top_k =
        args.top_k < kQsaSelectMaxTopK ? args.top_k : kQsaSelectMaxTopK;
    const uint32_t vis_tokens = args.positions[row] + 1u;
    const uint32_t complete = vis_tokens / args.compress_ratio;
    const uint32_t visible = complete < args.max_blocks ? complete : args.max_blocks;
    const bool has_partial_tail =
        (complete < args.max_blocks) && ((vis_tokens % args.compress_ratio) != 0u);

    const uint32_t c_cnt = args.coarse_counts[row];
    const int32_t* c_sel = args.coarse_selected +
        static_cast<uint64_t>(row) * args.coarse_row_stride;
    uint32_t valid_fine = 0u;
    if (c_cnt > 0u) {
        const uint32_t last_cg = static_cast<uint32_t>(c_sel[c_cnt - 1u]);
        const uint32_t last_base = last_cg << 4u;
        const uint32_t last_valid = (last_base < visible)
            ? min(16u, visible - last_base)
            : 0u;
        valid_fine = min((c_cnt - 1u) * 16u + last_valid, args.fine_score_row_stride);
    }
    const uint32_t k = valid_fine < top_k ? valid_fine : top_k;

    qsa_single_pass_select_and_emit(
        args.fine_scores + static_cast<uint64_t>(row) * args.fine_score_row_stride,
        valid_fine, k, k, valid_fine, valid_fine, false,
        &scratch, nullptr, 0u, nullptr, sel_idx, &sel_cnt_s);
    __syncthreads();

    for (uint32_t i = t; i < k; i += kQsaSinglePassThreads) {
        const uint32_t cand = static_cast<uint32_t>(sel_idx[i]);
        const uint32_t cg = static_cast<uint32_t>(c_sel[cand >> 4u]);
        sel_idx[i] = static_cast<int32_t>((cg << 4u) + (cand & 15u));
    }
    __syncthreads();

    if (k > 1u) {
        uint32_t width = 1u;
        while (width < k) width <<= 1u;
        for (uint32_t i = k + t; i < width; i += kQsaSinglePassThreads) sel_idx[i] = INT32_MAX;
        __syncthreads();
        for (uint32_t size = 2u; size <= width; size <<= 1u) {
            for (uint32_t dist = size >> 1u; dist > 0u; dist >>= 1u) {
                for (uint32_t pair = t; pair < width / 2u; pair += kQsaSinglePassThreads) {
                    const uint32_t i = (pair / dist) * (dist * 2u) + (pair % dist);
                    const int32_t x = sel_idx[i];
                    const int32_t y = sel_idx[i + dist];
                    const bool asc = (i & size) == 0u;
                    sel_idx[i] = asc ? min(x, y) : max(x, y);
                    sel_idx[i + dist] = asc ? max(x, y) : min(x, y);
                }
                __syncthreads();
            }
        }
    }

    if (args.selected != nullptr) {
        int32_t* out = args.selected + static_cast<uint64_t>(row) * args.selected_row_stride;
        for (uint32_t i = t; i < args.top_k; i += kQsaSinglePassThreads) {
            out[i] = i < k ? sel_idx[i] : -1;
        }
    }
    if (args.dense_blocks != nullptr && args.dense_counts != nullptr) {
        int32_t* db = args.dense_blocks + static_cast<uint64_t>(row) * args.dense_row_stride;
        for (uint32_t i = t; i < k; i += kQsaSinglePassThreads) {
            db[i] = sel_idx[i];
        }
        if (t == 0u) {
            uint32_t cnt = k;
            if (has_partial_tail) {
                db[cnt] = static_cast<int32_t>(complete);
                ++cnt;
            }
            args.dense_counts[row] = cnt;
        }
    }
    if (args.block_mask != nullptr) {
        uint32_t* words = reinterpret_cast<uint32_t*>(
            args.block_mask + static_cast<uint64_t>(row) * args.mask_row_bytes);
        const uint32_t full_mask_words = (args.max_blocks + 31u) / 32u;
        const uint32_t cap_mask_words = args.mask_row_bytes / 4u;
        const uint32_t mask_words =
            full_mask_words < cap_mask_words ? full_mask_words : cap_mask_words;
        for (uint32_t i = t; i < mask_words; i += kQsaSinglePassThreads) words[i] = 0u;
        __syncthreads();
        for (uint32_t i = t; i < k; i += kQsaSinglePassThreads) {
            const uint32_t blk = static_cast<uint32_t>(sel_idx[i]);
            if (blk < args.max_blocks && (blk >> 5u) < mask_words) {
                atomicOr(&words[blk >> 5u], 1u << (blk & 31u));
            }
        }
        if (t == 0u && complete < args.max_blocks && (complete >> 5u) < mask_words) {
            atomicOr(&words[complete >> 5u], 1u << (complete & 31u));
        }
    }
}

__global__ void qsa_expand_mask_kernel(
    uint32_t* mask, uint32_t words, const int32_t* blocks, const uint32_t* counts,
    uint32_t dense_stride) {
    const uint32_t row = blockIdx.x;
    auto* dst = mask + static_cast<uint64_t>(row) * words;
    for (uint32_t i = threadIdx.x; i < words; i += blockDim.x) dst[i] = 0u;
    __syncthreads();
    const uint32_t count = min(counts[row], dense_stride);
    for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
        const uint32_t block = blocks[static_cast<uint64_t>(row) * dense_stride + i];
        if ((block >> 5u) < words) atomicOr(dst + (block >> 5u), 1u << (block & 31u));
    }
}

}  // namespace

hipError_t launch_qsa_coarse_score_wmma_batched(const QsaCoarseScoreBatchedArgs& args,
                                                hipStream_t stream) {
    if (args.q == nullptr || args.coarse_base == nullptr || args.scores == nullptr ||
        args.row_sequence_slots == nullptr || args.requests == nullptr ||
        args.request_count == 0u || args.row_tile_rows == 0u || args.coarse_count == 0u ||
        args.max_row_groups == 0u || args.max_block_tiles == 0u || args.max_coarse_blocks == 0u ||
        args.n_heads != 4u || args.head_dim != kQsaHeadDim ||
        args.compress_ratio == 0u || args.max_sequences == 0u ||
        args.score_row_stride < args.coarse_count ||
        args.q_row_stride < 4u * kQsaHeadDim ||
        args.coarse_layer_stride == 0u ||
        (!std::isfinite(args.scale) || args.scale == 0.0f)) {
        return hipErrorInvalidValue;
    }
    const uint32_t tile = args.block_tile == 0u ? kQsaScoreBlocksPerCta : args.block_tile;
    if (tile == 0u || tile > kQsaScoreBlockTile) return hipErrorInvalidValue;
    const dim3 grid(args.max_row_groups, args.max_block_tiles, args.request_count);
    qsa_coarse_score_slices_kernel<<<grid, kQsaThreads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_coarse_topk(const QsaCoarseTopkArgs& args, hipStream_t stream) {
    if (args.scores == nullptr || args.positions == nullptr ||
        args.coarse_selected == nullptr || args.coarse_counts == nullptr ||
        args.rows == 0u || args.top_m == 0u || args.top_m > kQsaCoarseMaxTopM ||
        args.compress_ratio == 0u || args.score_row_stride < args.coarse_count ||
        args.selected_row_stride < args.top_m + 1u) {
        return hipErrorInvalidValue;
    }
    qsa_coarse_topk_kernel<<<args.rows, kQsaSinglePassThreads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_fine_score_selected(const QsaFineStage2Args& args, hipStream_t stream) {
    if (args.q == nullptr || args.pooled_base == nullptr ||
        args.coarse_selected == nullptr || args.coarse_counts == nullptr ||
        args.row_sequence_slots == nullptr || args.positions == nullptr ||
        args.fine_scores == nullptr || args.rows == 0u ||
        args.compress_ratio == 0u || args.max_sequences == 0u ||
        args.q_row_stride < 4u * kQsaHeadDim || args.fine_score_row_stride == 0u ||
        args.index_dtype > kQsaIndexInt8Scaled ||
        (args.index_dtype == kQsaIndexInt8Scaled && args.pooled_scales_base == nullptr) ||
        (!std::isfinite(args.scale) || args.scale == 0.0f)) {
        return hipErrorInvalidValue;
    }
    qsa_fine_score_selected_kernel<<<args.rows, 256u, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_fine_topk_selected(const QsaFineStage2Args& args, hipStream_t stream) {
    const bool has_dense = args.dense_blocks != nullptr || args.dense_counts != nullptr;
    if (args.fine_scores == nullptr || args.coarse_selected == nullptr ||
        args.coarse_counts == nullptr || args.positions == nullptr ||
        args.rows == 0u || args.top_k == 0u || args.top_k > kQsaSelectMaxTopK ||
        args.compress_ratio == 0u || args.fine_score_row_stride == 0u) {
        return hipErrorInvalidValue;
    }
    if (args.block_mask == nullptr && !has_dense) return hipErrorInvalidValue;
    if (has_dense && (args.dense_blocks == nullptr || args.dense_counts == nullptr ||
                      args.dense_row_stride < args.top_k + 1u)) {
        return hipErrorInvalidValue;
    }
    qsa_fine_topk_selected_kernel<<<args.rows, kQsaSinglePassThreads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_pool(const QsaPoolArgs& args, hipStream_t stream) {
    if (args.raw_keys == nullptr || args.norm_weight == nullptr || args.pooled == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.blocks == 0u || args.head_dim != kQsaHeadDim ||
        args.compress_ratio == 0u || args.blocks * args.compress_ratio > args.rows) {
        return hipErrorInvalidValue;
    }
    qsa_pool_kernel<<<args.blocks, kThreads, 0, stream>>>(args);
    return hipGetLastError();
}



hipError_t launch_qsa_score_wmma(const QsaScoreArgs& args, hipStream_t stream) {
    if (args.q == nullptr || args.pooled_base == nullptr || args.scores == nullptr ||
        args.row_sequence_slots == nullptr || args.rows == 0u || args.blocks == 0u ||
        args.n_heads != 4u || args.head_dim != kQsaHeadDim ||
        args.compress_ratio == 0u || args.max_sequences == 0u ||
        args.score_row_stride < args.blocks ||
        args.q_row_stride < 4u * kQsaHeadDim ||
        args.pooled_layer_stride == 0u ||
        args.state_index >= args.pooled_slot_stride / args.pooled_layer_stride ||
        args.pooled_layer_stride <
            (static_cast<uint64_t>(args.block_begin) + args.blocks) * kQsaHeadDim ||
        args.index_dtype > kQsaIndexInt8Scaled ||
        (args.index_dtype == kQsaIndexInt8Scaled &&
         (args.pooled_scales_base == nullptr || args.pooled_scale_layer_stride == 0u ||
          args.state_index >= args.pooled_scale_slot_stride / args.pooled_scale_layer_stride ||
          args.pooled_scale_layer_stride <
              static_cast<uint64_t>(args.block_begin) + args.blocks)) ||
        (!std::isfinite(args.scale) || args.scale == 0.0f)) {
        return hipErrorInvalidValue;
    }
    const uint32_t row_groups =
        (args.rows + kQsaScoreRowsPerCta - 1u) / kQsaScoreRowsPerCta;
    const uint32_t tile = args.block_tile == 0u ? kQsaScoreBlocksPerCta : args.block_tile;
    if (tile == 0u || tile > kQsaScoreBlockTile) return hipErrorInvalidValue;
    const uint32_t block_tiles = (args.blocks + tile - 1u) / tile;
    const dim3 grid(row_groups, block_tiles);
    if (args.index_dtype == kQsaIndexBf16) {
        qsa_score_wmma_kernel<kQsaIndexBf16><<<grid, kQsaThreads, 0, stream>>>(args);
    } else {
        qsa_score_wmma_kernel<kQsaIndexInt8Scaled><<<grid, kQsaThreads, 0, stream>>>(args);
    }
    return hipGetLastError();
}

hipError_t launch_qsa_score_wmma_batched(const QsaScoreBatchedArgs& args,
                                         hipStream_t stream) {
    if (args.q == nullptr || args.pooled_base == nullptr || args.scores == nullptr ||
        args.row_sequence_slots == nullptr || args.requests == nullptr ||
        args.request_count == 0u || args.row_tile_rows == 0u || args.block_count == 0u ||
        args.max_row_groups == 0u || args.max_block_tiles == 0u || args.max_blocks == 0u ||
        args.n_heads != 4u || args.head_dim != kQsaHeadDim ||
        args.compress_ratio == 0u || args.max_sequences == 0u ||
        args.score_row_stride < args.block_count ||
        args.q_row_stride < 4u * kQsaHeadDim ||
        args.pooled_layer_stride == 0u ||
        args.state_index >= args.pooled_slot_stride / args.pooled_layer_stride ||
        args.pooled_layer_stride <
            static_cast<uint64_t>(args.max_blocks) * kQsaHeadDim ||
        args.index_dtype > kQsaIndexInt8Scaled ||
        (args.index_dtype == kQsaIndexInt8Scaled &&
         (args.pooled_scales_base == nullptr || args.pooled_scale_layer_stride == 0u ||
          args.state_index >= args.pooled_scale_slot_stride / args.pooled_scale_layer_stride ||
          args.pooled_scale_layer_stride < args.max_blocks)) ||
        (!std::isfinite(args.scale) || args.scale == 0.0f)) {
        return hipErrorInvalidValue;
    }
    const uint32_t tile = args.block_tile == 0u ? kQsaScoreBlocksPerCta : args.block_tile;
    if (tile == 0u || tile > kQsaScoreBlockTile) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(args.max_row_groups, args.max_block_tiles, args.request_count);
    if (args.index_dtype == kQsaIndexBf16) {
        qsa_score_slices_kernel<kQsaIndexBf16><<<grid, kQsaThreads, 0, stream>>>(args);
    } else {
        qsa_score_slices_kernel<kQsaIndexInt8Scaled><<<grid, kQsaThreads, 0, stream>>>(args);
    }
    return hipGetLastError();
}

hipError_t launch_qsa_topk_single_pass(const QsaTopkArgs& args, hipStream_t stream) {
    const bool has_dense = args.dense_blocks != nullptr || args.dense_counts != nullptr;
    if (args.scores == nullptr || args.positions == nullptr || args.rows == 0u ||
        args.top_k == 0u || args.top_k > kQsaSelectMaxTopK ||
        args.block_begin != 0u || args.block_count > args.blocks ||
        args.compress_ratio == 0u || args.score_row_stride < args.block_count) {
        return hipErrorInvalidValue;
    }
    if (args.block_mask == nullptr && !has_dense) {
        return hipErrorInvalidValue;
    }
    if (args.block_mask != nullptr &&
        (args.mask_row_bytes == 0u ||
         (args.mask_row_bytes & 3u) != 0u ||
         (reinterpret_cast<uintptr_t>(args.block_mask) & 3u) != 0u ||
         (!has_dense &&
          args.mask_row_bytes < ((static_cast<uint64_t>(args.blocks) + 31u) / 32u) * 4u))) {
        return hipErrorInvalidValue;
    }
    if (has_dense &&
        (args.dense_blocks == nullptr || args.dense_counts == nullptr ||
         args.dense_row_stride < args.top_k + 1u)) {
        return hipErrorInvalidValue;
    }
    if (args.selected != nullptr && args.selected_row_stride < args.top_k) {
        return hipErrorInvalidValue;
    }
    qsa_topk_single_pass_kernel<<<args.rows, kQsaSinglePassThreads, 0, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_topk(const QsaTopkArgs& args, hipStream_t stream) {
    const bool has_dense = args.dense_blocks != nullptr || args.dense_counts != nullptr;
    if (args.scores == nullptr || args.state_scores == nullptr ||
        args.state_indices == nullptr ||
        args.positions == nullptr || args.rows == 0u ||
        args.top_k == 0u || args.top_k > kQsaSelectMaxTopK ||
        args.block_begin > args.blocks || args.block_count > args.blocks - args.block_begin ||
        args.compress_ratio == 0u || args.score_row_stride < args.block_count) {
        return hipErrorInvalidValue;
    }
    if (args.block_mask == nullptr && !has_dense) {
        return hipErrorInvalidValue;
    }
    if (args.block_mask != nullptr &&
        (args.mask_row_bytes == 0u ||
         (args.mask_row_bytes & 3u) != 0u ||
         (reinterpret_cast<uintptr_t>(args.block_mask) & 3u) != 0u ||
         (!has_dense &&
          args.mask_row_bytes < ((static_cast<uint64_t>(args.blocks) + 31u) / 32u) * 4u))) {
        return hipErrorInvalidValue;
    }
    if (has_dense &&
        (args.dense_blocks == nullptr || args.dense_counts == nullptr ||
         args.dense_row_stride < args.top_k + 1u)) {
        return hipErrorInvalidValue;
    }
    if (args.selected != nullptr && args.selected_row_stride < args.top_k) {
        return hipErrorInvalidValue;
    }
    if (args.first != 0u && args.last != 0u && args.block_begin == 0u &&
        args.legacy_merge == 0u) {
        qsa_topk_single_pass_kernel<<<args.rows, kQsaSinglePassThreads, 0, stream>>>(args);
        return hipGetLastError();
    }
    uint32_t half = kQsaSelectChunk;
    while (half < args.top_k) half <<= 1u;
    const std::size_t dynamic_bytes =
        3u * static_cast<std::size_t>(half) *
        (sizeof(float) + sizeof(std::int32_t));
    qsa_topk_kernel<<<args.rows, kQsaRadixWaves * 32u, dynamic_bytes, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_expand_mask(uint32_t* mask, uint32_t words, uint32_t rows,
                                  const int32_t* blocks, const uint32_t* counts,
                                  uint32_t dense_stride, hipStream_t stream) {
    if (!mask || !blocks || !counts || !words || !dense_stride || !rows)
        return hipErrorInvalidValue;
    qsa_expand_mask_kernel<<<rows, 256u, 0u, stream>>>(mask, words, blocks, counts, dense_stride);
    return hipGetLastError();
}

hipError_t launch_qsa_select_batch(const QsaSelectBatchArgs& args, hipStream_t stream) {
    if (args.q == nullptr || args.pooled_base == nullptr || args.block_mask == nullptr ||
        args.row_sequence_slots == nullptr || args.positions == nullptr) {
        return hipErrorInvalidValue;
    }
    if (args.rows == 0u || args.blocks == 0u || args.top_k == 0u ||
        args.n_heads == 0u || args.n_heads > kQsaSelectMaxHeads ||
        args.top_k > kQsaSelectMaxTopK || args.head_dim != kQsaHeadDim ||
        args.compress_ratio == 0u || args.max_sequences == 0u ||
        args.q_row_stride < args.n_heads * args.head_dim ||
        args.pooled_layer_stride == 0u ||
        args.state_index >= args.pooled_slot_stride / args.pooled_layer_stride ||
        args.pooled_layer_stride <
            static_cast<uint64_t>(args.blocks) * args.head_dim ||
        args.index_dtype > kQsaIndexInt8Scaled ||
        (args.index_dtype == kQsaIndexInt8Scaled &&
         (args.pooled_scales_base == nullptr || args.pooled_scale_layer_stride == 0u ||
          args.state_index >= args.pooled_scale_slot_stride / args.pooled_scale_layer_stride ||
          args.pooled_scale_layer_stride < args.blocks)) ||
        !std::isfinite(args.scale) || args.scale == 0.0f) {
        return hipErrorInvalidValue;
    }
    const uint32_t mask_words = (args.blocks + 31u) / 32u;
    if (args.dense_counts != nullptr &&
        (args.selected == nullptr || args.selected_row_stride <= args.top_k)) {
        return hipErrorInvalidValue;
    }
    if ((args.dense_counts == nullptr && args.mask_row_bytes < mask_words * 4u) ||
        args.mask_row_bytes == 0u || (args.mask_row_bytes % 4u) != 0u ||
        (reinterpret_cast<uintptr_t>(args.block_mask) % 4u) != 0u) {
        return hipErrorInvalidValue;
    }
    if (args.selected != nullptr && args.selected_row_stride < args.top_k) {
        return hipErrorInvalidValue;
    }
    uint32_t half = kQsaSelectChunk;
    while (half < args.top_k) half <<= 1u;
    const std::size_t dynamic_bytes =
        static_cast<std::size_t>(half * 2u) * (sizeof(float) + sizeof(std::int32_t));
    qsa_select_batch_kernel<<<args.rows, kQsaThreads, dynamic_bytes, stream>>>(args);
    return hipGetLastError();
}

hipError_t launch_qsa_rope(const QsaRopeArgs& args, hipStream_t stream) {
    if (args.x == nullptr || args.positions == nullptr) return hipErrorInvalidValue;
    if (args.rows == 0u || args.heads == 0u || args.head_dim == 0u ||
        args.rotary_dim == 0u || (args.rotary_dim & 1u) != 0u ||
        args.rotary_dim > args.head_dim || args.head_dim != kQsaHeadDim ||
        args.position_scale < 1.0f || args.position_scale > 8.0f) {
        return hipErrorInvalidValue;
    }
    qsa_rope_kernel<<<args.rows, kQsaHeadDim, 0, stream>>>(args);
    return hipGetLastError();
}

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(kQsaThreads)
void shelf_gpu_mcu_qsa_select_b1(
    const ::shelf::runtime::gpu_mcu::McuQsaSelectB1Args* wrapper) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const QsaSelectBatchArgs args = wrapper->select;
    const uint32_t t = threadIdx.x;
    const uint32_t pos = args.positions[0];
    const uint32_t vis_blocks = (pos + 1u + args.compress_ratio - 1u) / args.compress_ratio;
    if (args.top_k != 0u && vis_blocks <= args.top_k) {
        if (args.block_mask != nullptr) {
            uint32_t* mask_words_ptr = reinterpret_cast<uint32_t*>(args.block_mask);
            const uint32_t vis_words = (vis_blocks + 31u) / 32u;
            const uint32_t cap_words = args.mask_row_bytes / 4u;
            const uint32_t nwords = vis_words < cap_words ? vis_words : cap_words;
            for (uint32_t i = t; i < nwords; i += kQsaThreads) {
                mask_words_ptr[i] = 0xFFFFFFFFu;
            }
        }
        if (args.dense_counts != nullptr && t == 0u) {
            args.dense_counts[0] = 0u;
        }
        ::shelf::runtime::gpu_mcu::mcu_chain_done();
        return;
    }

    constexpr uint32_t kWarps = kQsaThreads / 32u;
    constexpr uint32_t kBlocksPerWarp = kQsaSelectChunk / kWarps;
    constexpr uint32_t kDimsPerLane = kQsaHeadDim / 32u;
    constexpr uint32_t kMaxHalf = 256u;
    constexpr uint32_t kMaxCount = kMaxHalf * 2u;

    __shared__ bf16_t q_stage[kQsaSelectMaxHeads][kQsaHeadDim];
    __shared__ float block_score[kQsaSelectChunk];
    __shared__ uint32_t candidate_count;
    __shared__ float scores[kMaxCount];
    __shared__ int32_t indices[kMaxCount];

    const uint32_t heads = args.n_heads;
    const bf16_t* q_row = args.q;
    for (uint32_t i = t; i < heads * kQsaHeadDim; i += kQsaThreads) {
        q_stage[i / kQsaHeadDim][i % kQsaHeadDim] = q_row[i];
    }

    uint32_t* mask_words_ptr = nullptr;
    const uint32_t mask_words = min((args.blocks + 31u) / 32u, args.mask_row_bytes / 4u);
    if (args.block_mask != nullptr) {
        mask_words_ptr = reinterpret_cast<uint32_t*>(args.block_mask);
        for (uint32_t i = t; i < mask_words; i += kQsaThreads) mask_words_ptr[i] = 0u;
    }
    int32_t* out = args.selected;
    const uint32_t slot = args.row_sequence_slots[0];
    const uint32_t complete = (pos + 1u) / args.compress_ratio;
    const uint32_t visible = complete < args.blocks ? complete : args.blocks;
    const uint32_t top_k = args.top_k < kMaxHalf ? args.top_k : kMaxHalf;
    uint32_t half = kQsaSelectChunk;
    while (half < top_k) half <<= 1u;
    const uint32_t count = half * 2u;
    __syncthreads();

    if (slot < args.max_sequences) {
        const std::uint64_t pooled_elem_off =
            static_cast<uint64_t>(slot) * args.pooled_slot_stride +
            static_cast<uint64_t>(args.state_index) * args.pooled_layer_stride;
        const bf16_t* pooled_bf16 = args.index_dtype == kQsaIndexBf16
                                        ? args.pooled_base + pooled_elem_off : nullptr;
        const uint8_t* pooled_u8 =
            reinterpret_cast<const uint8_t*>(args.pooled_base) + pooled_elem_off;
        const uint16_t* pooled_scales =
            args.pooled_scales_base != nullptr
                ? (args.pooled_scales_base +
                   static_cast<uint64_t>(slot) * args.pooled_scale_slot_stride +
                   static_cast<uint64_t>(args.state_index) * args.pooled_scale_layer_stride)
                : nullptr;

        const uint32_t warp = t >> 5u;
        const uint32_t lane = t & 31u;
        const uint32_t lane_dim = lane * kDimsPerLane;
        for (uint32_t i = t; i < count; i += kQsaThreads) {
            scores[i] = -INFINITY;
            indices[i] = -1;
        }
        if (t == 0u) candidate_count = 0u;
        __syncthreads();

        for (uint32_t base = 0u; base < visible; base += kQsaSelectChunk) {
            const uint32_t n =
                visible - base < kQsaSelectChunk ? visible - base : kQsaSelectChunk;
            for (uint32_t slot_in_warp = 0u; slot_in_warp < kBlocksPerWarp; ++slot_in_warp) {
                const uint32_t b = warp * kBlocksPerWarp + slot_in_warp;
                if (b >= n) continue;
                const uint32_t blk = base + b;
                const uint16_t raw_scale =
                    (args.index_dtype == kQsaIndexInt8Scaled && lane == 0u)
                        ? pooled_scales[blk] : 0u;
                float k0, k1, k2, k3;
                if (args.index_dtype == kQsaIndexBf16) {
                    const bf16_t* k_row =
                        pooled_bf16 + static_cast<uint64_t>(blk) * kQsaHeadDim + lane_dim;
                    k0 = bf16_value(k_row + 0u);
                    k1 = bf16_value(k_row + 1u);
                    k2 = bf16_value(k_row + 2u);
                    k3 = bf16_value(k_row + 3u);
                } else {
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                        pooled_u8 + static_cast<uint64_t>(blk) * kQsaHeadDim + lane_dim);
                    qsa_decode_int8_x4(packed, k0, k1, k2, k3);
                }
                float total = 0.0f;
                for (uint32_t head = 0u; head < heads; ++head) {
                    const bf16_t* qp = &q_stage[head][lane_dim];
                    float dot = bf16_value(qp + 0u) * k0 + bf16_value(qp + 1u) * k1 +
                                bf16_value(qp + 2u) * k2 + bf16_value(qp + 3u) * k3;
                    dot += __shfl_xor(dot, 16u);
                    dot += __shfl_xor(dot, 8u);
                    dot += __shfl_xor(dot, 4u);
                    dot += __shfl_xor(dot, 2u);
                    dot += __shfl_xor(dot, 1u);
                    total += fmaxf(dot, 0.0f);
                }
                if (lane == 0u) {
                    float s = args.scale;
                    if (args.index_dtype == kQsaIndexInt8Scaled) {
                        s *= __half2float(__ushort_as_half(raw_scale));
                    }
                    block_score[b] = total * s;
                }
            }
            __syncthreads();
            if (t < n) {
                scores[half + candidate_count + t] = block_score[t];
                indices[half + candidate_count + t] = static_cast<int32_t>(base + t);
            }
            __syncthreads();
            if (t == 0u) candidate_count += n;
            __syncthreads();
            if (candidate_count == half) {
                qsa_sort_candidates_ascending(scores, indices, half, half);
                qsa_merge_descending(scores, indices, count);
                if (t == 0u) candidate_count = 0u;
                for (uint32_t i = t; i < half; i += kQsaThreads) {
                    scores[half + i] = -INFINITY;
                    indices[half + i] = -1;
                }
                __syncthreads();
            }
        }
        if (candidate_count != 0u) {
            qsa_sort_candidates_ascending(scores, indices, half, half);
            qsa_merge_descending(scores, indices, count);
        }
        const uint32_t selected = visible < top_k ? visible : top_k;
        if (out != nullptr) {
            if (t == 0u) {
                for (uint32_t i = 1u; i < selected; ++i) {
                    const int32_t value = indices[i];
                    uint32_t j = i;
                    while (j > 0u && indices[j - 1u] > value) {
                        indices[j] = indices[j - 1u];
                        --j;
                    }
                    indices[j] = value;
                }
            }
            __syncthreads();
            const uint32_t output_count = args.dense_counts != nullptr ? selected : args.top_k;
            for (uint32_t i = t; i < output_count; i += kQsaThreads)
                out[i] = i < selected ? indices[i] : -1;
        }
        if (args.dense_counts != nullptr && t == 0u) {
            const bool tail = complete < args.blocks &&
                              (pos + 1u) % args.compress_ratio != 0u;
            if (tail) out[selected] = static_cast<int32_t>(complete);
            args.dense_counts[0] = selected + static_cast<uint32_t>(tail);
        }
        if (mask_words_ptr != nullptr) {
            for (uint32_t i = t; i < selected; i += kQsaThreads) {
                const uint32_t block = static_cast<uint32_t>(indices[i]);
                if (block / 32u < mask_words)
                    atomicOr(&mask_words_ptr[block / 32u], 1u << (block % 32u));
            }
            if (t == 0u && complete < args.blocks && complete / 32u < mask_words) {
                atomicOr(&mask_words_ptr[complete / 32u], 1u << (complete % 32u));
            }
        }
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

}  // namespace shelf::kernel
