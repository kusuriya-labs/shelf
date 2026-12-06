#include <shelf/kernels/optimized/attention/qsa_sparse.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/quantization/codec/e4m3_detail.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace shelf::kernel {
namespace {

using bf16 = __hip_bfloat16;
namespace rot = ::shelf::kernel::detail::rotg4;

constexpr uint32_t kD = kQsaSparseHeadDim;
constexpr uint32_t kR = kQsaSparseBlockTokens;
template <uint32_t QPerKv>
constexpr uint32_t kHeadsPerWarpFor = (QPerKv == kQsaSparseQPerKvOct) ? 2u : 3u;
constexpr uint32_t kDimsPerLane = kD / 32u;

template <uint32_t QPerKv>
constexpr uint32_t kScorerLanesFor = kHeadsPerWarpFor<QPerKv> * kR;

template <uint32_t QPerKv>
constexpr uint32_t kWarps = QPerKv / kHeadsPerWarpFor<QPerKv>;

template <uint32_t QPerKv>
constexpr uint32_t kThreads = kWarps<QPerKv> * 32u;

template <uint32_t QPerKv>
constexpr uint32_t kPartialStride = QPerKv * (2u + kD);

template <KVCacheDType DType>
struct QsaKVReader;

template <>
struct QsaKVReader<KVCacheDType::BF16> {
    struct Block {
        uint4 cell[kR];
    };

    template <bool kFull>
    __device__ __forceinline__ static void load_k(const uint8_t* base, uint32_t stride,
                                                  uint32_t lane, uint32_t cells,
                                                  Block& raw) {
#pragma unroll
        for (uint32_t c = 0; c < kR; ++c) {
            if constexpr (!kFull) {
                if (c >= cells) {
                    raw.cell[c] = uint4{0u, 0u, 0u, 0u};
                    continue;
                }
            }
            raw.cell[c] = *reinterpret_cast<const uint4*>(
                base + static_cast<std::size_t>(c) * stride +
                lane * kDimsPerLane * sizeof(bf16));
        }
    }

    template <bool kFull>
    __device__ __forceinline__ static void load_v(const uint8_t* base, uint32_t stride,
                                                  uint32_t lane, uint32_t cells,
                                                  Block& raw) {
        load_k<kFull>(base, stride, lane, cells, raw);
    }

    __device__ __forceinline__ static void values(const Block& raw, uint32_t c,
                                                  float (&x)[kDimsPerLane]) {
        const bf16* v = reinterpret_cast<const bf16*>(&raw.cell[c]);
#pragma unroll
        for (uint32_t d = 0; d < kDimsPerLane; ++d) x[d] = __bfloat162float(v[d]);
    }
};

template <>
struct QsaKVReader<KVCacheDType::FP8_E4M3> {
    struct Block {
        uint2 code[kR];
        float scale[kR];
    };

    template <bool kFull>
    __device__ __forceinline__ static void load_k(const uint8_t* base, uint32_t stride,
                                                  uint32_t lane, uint32_t cells,
                                                  uint32_t scale_stride,
                                                  const float* scales, Block& raw) {
#pragma unroll
        for (uint32_t c = 0; c < kR; ++c) {
            if constexpr (!kFull) {
                if (c >= cells) {
                    raw.code[c] = uint2{0u, 0u};
                    raw.scale[c] = 0.0f;
                    continue;
                }
            }
            raw.code[c] = *reinterpret_cast<const uint2*>(
                base + static_cast<std::size_t>(c) * stride + lane * kDimsPerLane);
            raw.scale[c] = scales[c * scale_stride];
        }
    }

    template <bool kFull>
    __device__ __forceinline__ static void load_v(const uint8_t* base, uint32_t stride,
                                                  uint32_t lane, uint32_t cells,
                                                  uint32_t scale_stride,
                                                  const float* scales, Block& raw) {
        load_k<kFull>(base, stride, lane, cells, scale_stride, scales, raw);
    }

    __device__ __forceinline__ static void values(const Block& raw, uint32_t c,
                                                  float (&x)[kDimsPerLane]) {
        const uint2 packed = raw.code[c];
#if defined(__gfx1200__) || defined(__gfx1201__)
        const auto lo0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(packed.x), false);
        const auto hi0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(packed.x), true);
        const auto lo1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(packed.y), false);
        const auto hi1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(packed.y), true);
        x[0] = lo0[0];
        x[1] = lo0[1];
        x[2] = hi0[0];
        x[3] = hi0[1];
        x[4] = lo1[0];
        x[5] = lo1[1];
        x[6] = hi1[0];
        x[7] = hi1[1];
#else
#pragma unroll
        for (uint32_t d = 0; d < kDimsPerLane; ++d) {
            const uint32_t word = d < 4u ? packed.x : packed.y;
            x[d] = ::shelf::quantization::codec::device::e4m3_decode_f32(
                static_cast<uint8_t>(word >> ((d % 4u) * 8u)));
        }
#endif
    }
};

template <>
struct QsaKVReader<KVCacheDType::ROTG4> {
    struct Block {};

    __device__ __forceinline__ static void decode_vec_rot(
        const uint8_t* slot_ptr,
        const uint16_t* sink_ptr,
        uint32_t lane,
        uint32_t bits,
        float (&x)[kDimsPerLane]) {
        const uint32_t dim = lane * kDimsPerLane;
        if (sink_ptr != nullptr) {
#pragma unroll
            for (uint32_t d = 0; d < kDimsPerLane; ++d) {
                x[d] = __half2float(__ushort_as_half(sink_ptr[dim + d]));
            }
        } else {
            rot::decode_rotg4_rot8(slot_ptr, bits, lane, x);
        }
    }
};

__device__ __forceinline__ void load_q(const bf16* src, uint32_t lane,
                                       float (&q)[kDimsPerLane], float scale) {
    const uint4 w = *reinterpret_cast<const uint4*>(src + lane * kDimsPerLane);
    const bf16* values = reinterpret_cast<const bf16*>(&w);
#pragma unroll
    for (uint32_t d = 0; d < kDimsPerLane; ++d)
        q[d] = __bfloat162float(values[d]) * scale;
}

template <KVCacheDType DType, bool kSplit, uint32_t QPerKv>
__global__ __launch_bounds__(kThreads<QPerKv>) void qsa_sparse_attention_kernel(
    const PagedAttentionCommonArgs a, const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool, const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    float* __restrict__ partials, uint32_t splits) {
    static_assert(DType == KVCacheDType::BF16 || DType == KVCacheDType::FP8_E4M3 ||
                      DType == KVCacheDType::ROTG4,
                  "Unsupported QSA Sparse KV dtype");
    static constexpr uint32_t kHeadsPerWarp = kHeadsPerWarpFor<QPerKv>;
    static constexpr uint32_t kScorerLanes = kScorerLanesFor<QPerKv>;
    const uint32_t lane = threadIdx.x;
    const uint32_t warp = threadIdx.y;
    const uint32_t split = kSplit ? blockIdx.x : 0u;
    const uint32_t h_kv = blockIdx.y;
    const uint32_t row = blockIdx.z;
    const uint32_t h0 = h_kv * QPerKv + warp * kHeadsPerWarp;

    __shared__ float red[kWarps<QPerKv>][32][kScorerLanes + 1u];

    if (row >= a.rows) return;
    const uint32_t slot = a.row_sequence_slots[row];
    const uint32_t visible = a.row_positions[row] + 1u;

    float q[kHeadsPerWarp][kDimsPerLane];
#pragma unroll
    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
        const bf16* q_head = reinterpret_cast<const bf16*>(a.q) +
                             static_cast<std::size_t>(row) * a.q_row_stride +
                             static_cast<std::size_t>(h0 + h) * kD;
        load_q(q_head, lane, q[h], a.scale);
    }
    if constexpr (DType == KVCacheDType::ROTG4) {
        const uint32_t dim = lane * kDimsPerLane;
#pragma unroll
        for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
            for (uint32_t d = 0; d < kDimsPerLane; ++d)
                q[h][d] *= rot::sign_of(dim + d, rot::kSaltKQ);
            rot::wht32_warp(q[h], lane);
        }
    }

    float acc[kHeadsPerWarp][kDimsPerLane];
#pragma unroll
    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
        for (uint32_t d = 0; d < kDimsPerLane; ++d) acc[h][d] = 0.0f;
    }
    float m_run = -INFINITY;
    float l_run = 0.0f;

    const uint32_t my_c = lane % kR;
    const bool scorer = lane < kScorerLanes;

    const uint32_t visible_blocks = (visible + kR - 1u) / kR;
    const uint32_t nblk =
        visible_blocks < a.mask_blocks ? visible_blocks : a.mask_blocks;
    uint32_t j0 = 0u;
    uint32_t j1 = nblk;
    if (kSplit) {
        const uint32_t per = (nblk + splits - 1u) / splits;
        j0 = split * per;
        j1 = j0 + per < nblk ? j0 + per : nblk;
    }

    if (slot < a.max_sequences && j0 < j1) {
        const uint32_t* block_table =
            a.block_tables + static_cast<std::size_t>(slot) * a.block_table_stride;
        const uint32_t* words = reinterpret_cast<const uint32_t*>(
            a.block_mask + static_cast<std::size_t>(row) * a.mask_stride);
        const uint32_t elem_bytes =
            DType == KVCacheDType::FP8_E4M3 ? 1u : static_cast<uint32_t>(sizeof(bf16));
        const std::size_t vecs_per_layer =
            static_cast<std::size_t>(a.num_pages) * a.page_tokens * a.kv_heads;
        const uint32_t k_slot_bytes =
            DType == KVCacheDType::ROTG4 ? rotg4_k_slot_bytes(rotg4_format) : 0u;
        const uint32_t v_slot_bytes =
            DType == KVCacheDType::ROTG4 ? rotg4_v_slot_bytes(rotg4_format) : 0u;
        const uint8_t* k_layer = (DType == KVCacheDType::ROTG4)
            ? (k_pool + static_cast<std::size_t>(a.layer) * vecs_per_layer * k_slot_bytes)
            : (k_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer * elem_bytes);
        const uint8_t* v_layer = (DType == KVCacheDType::ROTG4)
            ? (v_pool + static_cast<std::size_t>(a.layer) * vecs_per_layer * v_slot_bytes)
            : (v_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer * elem_bytes);
        const float* k_scale_layer = (DType == KVCacheDType::FP8_E4M3 && k_scales != nullptr)
            ? k_scales + static_cast<std::size_t>(a.layer) * a.num_pages *
                             a.page_tokens * a.kv_heads
            : nullptr;
        const float* v_scale_layer = (DType == KVCacheDType::FP8_E4M3 && v_scales != nullptr)
            ? v_scales + static_cast<std::size_t>(a.layer) * a.num_pages *
                             a.page_tokens * a.kv_heads
            : nullptr;
        const uint32_t blocks_per_page = a.page_tokens / kR;
        const uint32_t last_word = (j1 - 1u) >> 5u;

        for (uint32_t wi = j0 >> 5u; wi <= last_word; ++wi) {
            uint32_t bits = words[wi];
            if (wi == (j0 >> 5u)) bits &= 0xFFFFFFFFu << (j0 & 31u);
            if (wi == last_word) {
                const uint32_t high = (j1 - 1u) & 31u;
                if (high != 31u) bits &= (1u << (high + 1u)) - 1u;
            }
            while (bits != 0u) {
                const uint32_t block = wi * 32u + static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
                bits &= bits - 1u;
                const uint32_t token0 = block * kR;
                const uint32_t cells = visible - token0 < kR ? visible - token0 : kR;
                const uint32_t page = block / blocks_per_page;
                if (page >= a.block_table_stride) continue;
                const uint32_t off = token0 - page * a.page_tokens;
                const uint32_t phys = block_table[page];
                if (phys >= a.num_pages) continue;
                auto run_block = [&]<bool kFull>() {
                    typename QsaKVReader<DType>::Block kr;
                    typename QsaKVReader<DType>::Block vr;
                    std::size_t rotg4_token_head = 0u;
                    uint32_t rotg4_sid = 0xFFFFFFFFu;
                    if constexpr (DType == KVCacheDType::ROTG4) {
                        rotg4_token_head =
                            (static_cast<std::size_t>(phys) * a.page_tokens + off) * a.kv_heads +
                            h_kv;
                        if (rotg4_format.sink_tokens > 0u && token0 < rotg4_format.sink_tokens &&
                            page_sink_ids != nullptr && sink_slots > 0u && off < sink_slot_tokens &&
                            k_sink_pool != nullptr && v_sink_pool != nullptr) [[unlikely]] {
                            rotg4_sid = page_sink_ids[phys];
                        }
                    } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                        const std::size_t elem = static_cast<std::size_t>(phys) * a.elems_per_page +
                                                 static_cast<std::size_t>(off) * a.elems_per_token +
                                                 static_cast<std::size_t>(h_kv) * kD;
                        const std::size_t scale_index =
                            (static_cast<std::size_t>(phys) * a.page_tokens + off) *
                                a.kv_heads + h_kv;
                        const uint32_t byte_stride = a.elems_per_token * elem_bytes;
                        const float* k_ptr = k_scale_layer + scale_index;
                        const float* v_ptr = v_scale_layer + scale_index;
                        QsaKVReader<DType>::template load_k<kFull>(
                            k_layer + elem * elem_bytes, byte_stride, lane, cells,
                            a.kv_heads, k_ptr, kr);
                        QsaKVReader<DType>::template load_v<kFull>(
                            v_layer + elem * elem_bytes, byte_stride, lane, cells,
                            a.kv_heads, v_ptr, vr);
                    } else {
                        const std::size_t elem = static_cast<std::size_t>(phys) * a.elems_per_page +
                                                 static_cast<std::size_t>(off) * a.elems_per_token +
                                                 static_cast<std::size_t>(h_kv) * kD;
                        const uint32_t byte_stride = a.elems_per_token * elem_bytes;
                        QsaKVReader<DType>::template load_k<kFull>(
                            k_layer + elem * elem_bytes, byte_stride, lane, cells, kr);
                        QsaKVReader<DType>::template load_v<kFull>(
                            v_layer + elem * elem_bytes, byte_stride, lane, cells, vr);
                    }

                    if constexpr (DType == KVCacheDType::ROTG4) {
                        const uint32_t limit = kFull ? kR : cells;
                        const uint32_t sink_tok_stride = a.kv_heads * kD;
                        const std::size_t sink_base_off = (rotg4_sid < sink_slots)
                            ? ((static_cast<std::size_t>(a.layer) * sink_slots + rotg4_sid) *
                                   sink_slot_tokens + off) * sink_tok_stride +
                              static_cast<std::size_t>(h_kv) * kD
                            : 0u;
#pragma nounroll
                        for (uint32_t c = 0; c < limit; ++c) {
                            const bool sink_c =
                                (rotg4_sid < sink_slots) && (token0 + c) < rotg4_format.sink_tokens;
                            const uint8_t* k_slot_ptr =
                                k_layer + (rotg4_token_head +
                                           static_cast<std::size_t>(c) * a.kv_heads) * k_slot_bytes;
                            const uint16_t* k_sink_ptr =
                                sink_c ? (k_sink_pool + sink_base_off +
                                          static_cast<std::size_t>(c) * sink_tok_stride)
                                       : nullptr;
                            float kx[kDimsPerLane];
                            QsaKVReader<DType>::decode_vec_rot(
                                k_slot_ptr, k_sink_ptr, lane, rotg4_format.k_bits, kx);
#pragma unroll
                            for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
                                float sum = 0.0f;
#pragma unroll
                                for (uint32_t d = 0; d < kDimsPerLane; ++d) sum += q[h][d] * kx[d];
                                red[warp][lane][h * kR + c] = sum;
                            }
                        }
                    } else {
                        float part[kHeadsPerWarp][kR];
#pragma unroll
                        for (uint32_t c = 0; c < kR; ++c) {
                            float kx[kDimsPerLane];
                            QsaKVReader<DType>::values(kr, c, kx);
#pragma unroll
                            for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
                                float sum = 0.0f;
#pragma unroll
                                for (uint32_t d = 0; d < kDimsPerLane; ++d) sum += q[h][d] * kx[d];
                                if constexpr (DType == KVCacheDType::FP8_E4M3)
                                    part[h][c] = sum * kr.scale[c];
                                else
                                    part[h][c] = sum;
                            }
                        }
#pragma unroll
                        for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
#pragma unroll
                            for (uint32_t c = 0; c < kR; ++c) red[warp][lane][h * kR + c] = part[h][c];
                        }
                    }
                    detail::lds_barrier();
                    float s = -INFINITY;
                    if (scorer) {
                        float sum = 0.0f;
#pragma unroll
                        for (uint32_t i = 0; i < 32u; ++i) sum += red[warp][i][lane];
                        if constexpr (kFull)
                            s = sum;
                        else
                            s = my_c < cells ? sum : -INFINITY;
                    }
                    detail::lds_barrier();

                    float bmax = s;
#pragma unroll
                    for (uint32_t offset = 1u; offset < kR; offset <<= 1u)
                        bmax = fmaxf(bmax, __shfl_xor(bmax, offset, 32));
                    const float m_new = fmaxf(m_run, bmax);
                    const float alpha = m_new == -INFINITY ? 1.0f : __expf(m_run - m_new);
                    const float p = s == -INFINITY ? 0.0f : __expf(s - m_new);
                    float psum = p;
#pragma unroll
                    for (uint32_t offset = 1u; offset < kR; offset <<= 1u)
                        psum += __shfl_xor(psum, offset, 32);
                    m_run = m_new;
                    l_run = l_run * alpha + psum;

#pragma unroll
                    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
                        const float al = __shfl_sync(0xFFFFFFFFULL, alpha, h * kR);
#pragma unroll
                        for (uint32_t d = 0; d < kDimsPerLane; ++d) acc[h][d] *= al;
                    }
                    if constexpr (DType == KVCacheDType::ROTG4) {
                        const uint32_t limit = kFull ? kR : cells;
                        const uint32_t sink_tok_stride = a.kv_heads * kD;
                        const std::size_t sink_base_off = (rotg4_sid < sink_slots)
                            ? ((static_cast<std::size_t>(a.layer) * sink_slots + rotg4_sid) *
                                   sink_slot_tokens + off) * sink_tok_stride +
                              static_cast<std::size_t>(h_kv) * kD
                            : 0u;
#pragma nounroll
                        for (uint32_t c = 0; c < limit; ++c) {
                            const bool sink_c =
                                (rotg4_sid < sink_slots) && (token0 + c) < rotg4_format.sink_tokens;
                            const uint8_t* v_slot_ptr =
                                v_layer + (rotg4_token_head +
                                           static_cast<std::size_t>(c) * a.kv_heads) * v_slot_bytes;
                            const uint16_t* v_sink_ptr =
                                sink_c ? (v_sink_pool + sink_base_off +
                                          static_cast<std::size_t>(c) * sink_tok_stride)
                                       : nullptr;
                            float vx[kDimsPerLane];
                            QsaKVReader<DType>::decode_vec_rot(
                                v_slot_ptr, v_sink_ptr, lane, rotg4_format.v_bits, vx);
#pragma unroll
                            for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
                                const float pc = __shfl(p, h * kR + c);
#pragma unroll
                                for (uint32_t d = 0; d < kDimsPerLane; ++d) acc[h][d] += pc * vx[d];
                            }
                        }
                    } else {
#pragma unroll
                        for (uint32_t c = 0; c < kR; ++c) {
                            if constexpr (!kFull) {
                                if (c >= cells) continue;
                            }
                            float vx[kDimsPerLane];
                            QsaKVReader<DType>::values(vr, c, vx);
#pragma unroll
                            for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
                                float pc = __shfl_sync(0xFFFFFFFFULL, p, h * kR + c);
                                if constexpr (DType == KVCacheDType::FP8_E4M3)
                                    pc *= vr.scale[c];
#pragma unroll
                                for (uint32_t d = 0; d < kDimsPerLane; ++d) acc[h][d] += pc * vx[d];
                            }
                        }
                    }
                };

                if constexpr (DType == KVCacheDType::ROTG4) {
                    run_block.template operator()<false>();
                } else {
                    if (cells == kR)
                        run_block.template operator()<true>();
                    else
                        run_block.template operator()<false>();
                }
            }
        }
    }

    if constexpr (DType == KVCacheDType::ROTG4) {
        const uint32_t dim = lane * kDimsPerLane;
#pragma unroll
        for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
            rot::wht32_warp(acc[h], lane);
#pragma unroll
            for (uint32_t d = 0; d < kDimsPerLane; ++d)
                acc[h][d] *= rot::sign_of(dim + d, rot::kSaltVO);
        }
    }

    float mh[kHeadsPerWarp];
    float lh[kHeadsPerWarp];
#pragma unroll
    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
        mh[h] = __shfl_sync(0xFFFFFFFFULL, m_run, h * kR);
        lh[h] = __shfl_sync(0xFFFFFFFFULL, l_run, h * kR);
    }

    if (!kSplit) {
        float* out = static_cast<float*>(a.output) +
                     static_cast<std::size_t>(row) * a.output_row_stride +
                     static_cast<std::size_t>(h0) * kD + lane * kDimsPerLane;
#pragma unroll
        for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
            const float inv = lh[h] > 0.0f ? 1.0f / lh[h] : 0.0f;
            float* o = out + static_cast<std::size_t>(h) * kD;
#pragma unroll
            for (uint32_t d = 0; d < kDimsPerLane; ++d) o[d] = acc[h][d] * inv;
        }
        return;
    }

    float* base = partials +
                  (static_cast<std::size_t>(row) * a.kv_heads + h_kv) * splits *
                      kPartialStride<QPerKv> +
                  static_cast<std::size_t>(split) * kPartialStride<QPerKv>;
#pragma unroll
    for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
        const uint32_t local = warp * kHeadsPerWarp + h;
        float* o = base + 2u * QPerKv + local * kD + lane * kDimsPerLane;
#pragma unroll
        for (uint32_t d = 0; d < kDimsPerLane; ++d) o[d] = acc[h][d];
    }
    if (lane == 0u) {
#pragma unroll
        for (uint32_t h = 0; h < kHeadsPerWarp; ++h) {
            const uint32_t local = warp * kHeadsPerWarp + h;
            base[local] = mh[h];
            base[QPerKv + local] = lh[h];
        }
    }
}

template <uint32_t QPerKv>
constexpr uint32_t kWmmaRowsPerCtaFor =
    (QPerKv == kQsaSparseQPerKvWide) ? 2u : 4u;

#if defined(__gfx1201__) || defined(__gfx1200__)

using wbf8_t = short __attribute__((ext_vector_type(8)));
using wf8_t = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kWmmaWaves = 8u;
constexpr uint32_t kWmmaMTiles = 2u;
constexpr uint32_t kWmmaDimSplits = kWmmaWaves / kWmmaMTiles;
constexpr uint32_t kWmmaDimsPerSplit = kD / kWmmaDimSplits;
constexpr uint32_t kWmmaKsPerWarp = kWmmaDimsPerSplit / 16u;
constexpr uint32_t kWmmaOfrags = kWmmaDimsPerSplit / 16u;
constexpr uint32_t kWmmaKvBlocks = 4u;
constexpr uint32_t kWmmaKvTokens = kWmmaKvBlocks * kR;
constexpr uint32_t kWmmaPitch = kD + 8u;
constexpr uint32_t kWmmaSmaxPitch = 17u;
constexpr uint32_t kWmmaPPitch = 24u;

__device__ __forceinline__ unsigned short wmma_f2bf(float f) {
    return __bfloat16_as_ushort(__float2bfloat16(f));
}

__device__ __forceinline__ uint4 pack_f32x8_bf16(const float (&v)[8]) {
    const uint32_t w0 = static_cast<uint32_t>(wmma_f2bf(v[0])) |
                        (static_cast<uint32_t>(wmma_f2bf(v[1])) << 16u);
    const uint32_t w1 = static_cast<uint32_t>(wmma_f2bf(v[2])) |
                        (static_cast<uint32_t>(wmma_f2bf(v[3])) << 16u);
    const uint32_t w2 = static_cast<uint32_t>(wmma_f2bf(v[4])) |
                        (static_cast<uint32_t>(wmma_f2bf(v[5])) << 16u);
    const uint32_t w3 = static_cast<uint32_t>(wmma_f2bf(v[6])) |
                        (static_cast<uint32_t>(wmma_f2bf(v[7])) << 16u);
    return make_uint4(w0, w1, w2, w3);
}

__device__ __forceinline__ wbf8_t wmma_pack_frag(uint2 a, uint2 b) {
    union { unsigned w[4]; wbf8_t f; } u;
    u.w[0] = a.x; u.w[1] = a.y; u.w[2] = b.x; u.w[3] = b.y;
    return u.f;
}

__device__ __forceinline__ wbf8_t wmma_frag_nk(
    const unsigned short* src, uint32_t pitch, uint32_t base, uint32_t kbase, uint32_t lane) {
    const unsigned short* p = src + static_cast<std::size_t>(base + (lane & 15u)) * pitch +
                              4u * (lane >> 4u) + kbase;
    const uint2 a = *reinterpret_cast<const uint2*>(p);
    const uint2 b = *reinterpret_cast<const uint2*>(p + 8u);
    return wmma_pack_frag(a, b);
}

__device__ __forceinline__ wbf8_t wmma_frag_kn(
    const unsigned short* src, uint32_t pitch, uint32_t base, uint32_t kbase, uint32_t lane) {
    const uint32_t idx = base + (lane & 15u);
    const uint32_t k0 = kbase + 4u * (lane >> 4u);
    union { unsigned short h[8]; wbf8_t f; } u;
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        u.h[e] = src[static_cast<std::size_t>(k0 + e) * pitch + idx];
        u.h[4u + e] = src[static_cast<std::size_t>(k0 + 8u + e) * pitch + idx];
    }
    return u.f;
}

__device__ __forceinline__ wf8_t wmma_bf16_16x16x16(wbf8_t a, wbf8_t b, wf8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ float wmma_group_max8(float x) {
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__device__ __forceinline__ float wmma_group_sum8(float x) {
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ uint4 decode_rotg4_rot8_bf16_shfl(
    const uint8_t* slot_ptr, uint32_t bits, uint32_t lane,
    float g4_lut_reg, float g5_lut_reg) {
    const uint32_t slot_bytes = (bits == 5u) ? 168u : 136u;
    const uint64_t hdr = rot::load_rotg4_hdr(slot_ptr, slot_bytes);
    const uint32_t mode = rot::unpack_rotg4_mode(hdr);
    const uint32_t g = lane >> 2u;
    const uint32_t rg = rot::unpack_rotg4_rg(hdr, g);
    const float eff_svec = rot::unpack_rotg4_eff_svec(hdr);
    const float rg_scale = (mode != 0u) ? static_cast<float>(rg)
                                        : (static_cast<float>(rg) * rot::kInv63);
    const float group_scale = rg_scale * eff_svec;
    const uint32_t w4 = reinterpret_cast<const uint32_t*>(slot_ptr)[lane];
    float out[8];
    if (bits == 5u) {
        const uint32_t msb_w = reinterpret_cast<const uint32_t*>(slot_ptr + 128u)[g];
        const uint32_t msb8 = (msb_w >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t code5 = ((w4 >> (e * 4u)) & 0xFu) | (((msb8 >> e) & 1u) << 4u);
            out[e] = __shfl(g5_lut_reg, static_cast<int>(code5), 32) * group_scale;
        }
    } else if (mode != 0u) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t low4 = (w4 >> (e * 4u)) & 0xFu;
            out[e] = static_cast<float>(static_cast<int>(low4) * 2 - 15) * group_scale;
        }
    } else {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t low4 = (w4 >> (e * 4u)) & 0xFu;
            out[e] = __shfl(g4_lut_reg, static_cast<int>(low4), 16) * group_scale;
        }
    }
    return pack_f32x8_bf16(out);
}

template <uint32_t QPerKv>
struct QsaSparsePrefillShared {
    static constexpr uint32_t kRowsPerCta = kWmmaRowsPerCtaFor<QPerKv>;
    union {
        struct {
            unsigned short kv_tile[kWmmaKvTokens][kWmmaPitch];
            float s_part[kWmmaMTiles][kWmmaDimSplits][16][kWmmaSmaxPitch];
        } main;
        float out_stage[16][kD + 4u];
    } u;
    unsigned short p_tile[kWmmaMTiles * 16u][kWmmaPPitch];
    unsigned short p_tile_lo[kWmmaMTiles * 16u][kWmmaPPitch];
    float row_max[kWmmaMTiles * 16u];
    float row_sum[kWmmaMTiles * 16u];
    float row_alpha[kWmmaMTiles * 16u];
    uint32_t vis[kRowsPerCta];
    uint32_t slot[kRowsPerCta];
    uint32_t buf_blk[kWmmaKvBlocks];
    uint32_t buf_phys[kWmmaKvBlocks];
    uint32_t rw[kRowsPerCta];
    uint32_t buf_rmask_packed;
    uint32_t buf_cnt;
    uint32_t nonfinite_v;
    uint32_t scan_wi;
    uint32_t scan_ubits;
    uint32_t active_rows_mask;
    uint32_t max_vis_slot;
};

static_assert(sizeof(QsaSparsePrefillShared<kQsaSparseQPerKv>) <= 32768u);
static_assert(sizeof(QsaSparsePrefillShared<kQsaSparseQPerKvOct>) <= 32768u);
static_assert(sizeof(QsaSparsePrefillShared<kQsaSparseQPerKvWide>) <= 32768u);

#endif

template <KVCacheDType DType, uint32_t QPerKv>
__global__ __launch_bounds__(256, 2) void qsa_sparse_prefill_wmma_kernel(
    const PagedAttentionCommonArgs a, const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool, const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    static constexpr uint32_t kRowsPerCta = kWmmaRowsPerCtaFor<QPerKv>;
    const uint32_t row0 = blockIdx.x * kRowsPerCta;
    const uint32_t h_kv = blockIdx.y;
    if (row0 >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t hi = lane >> 4u;
    const uint32_t lo = lane & 15u;
    const uint32_t mt = warp & 1u;
    const uint32_t kq = warp >> 1u;
    const uint32_t rows_here =
        (a.rows - row0 < kRowsPerCta) ? (a.rows - row0) : kRowsPerCta;
    const uint32_t m_valid = rows_here * QPerKv;

    __shared__ QsaSparsePrefillShared<QPerKv> s;

    if (tid < kRowsPerCta) {
        if (tid < rows_here) {
            const uint32_t sl = a.row_sequence_slots[row0 + tid];
            s.slot[tid] = sl;
            s.vis[tid] = (sl < a.max_sequences) ? (a.row_positions[row0 + tid] + 1u) : 0u;
        } else {
            s.slot[tid] = 0xFFFFFFFFu;
            s.vis[tid] = 0u;
        }
    }
    if (tid < kWmmaMTiles * 16u) {
        s.row_max[tid] = -FLT_MAX;
        s.row_sum[tid] = 0.0f;
        s.row_alpha[tid] = 1.0f;
    }
    detail::lds_barrier();

    wbf8_t q_frag[kWmmaKsPerWarp];
    if constexpr (DType == KVCacheDType::ROTG4) {
        const uint32_t dim_base = lane * kDimsPerLane;
#pragma unroll
        for (uint32_t pmt = 0u; pmt < kWmmaMTiles; ++pmt) {
            for (uint32_t lm = warp; lm < 16u; lm += kWmmaWaves) {
                const uint32_t m = pmt * 16u + lm;
                const uint32_t r_local = m / QPerKv;
                const uint32_t h_local = m % QPerKv;
                uint4 q_packed = make_uint4(0u, 0u, 0u, 0u);
                if (m < m_valid && s.vis[r_local] > 0u) {
                    const bf16* q_head =
                        reinterpret_cast<const bf16*>(a.q) +
                        static_cast<std::size_t>(row0 + r_local) * a.q_row_stride +
                        static_cast<std::size_t>(h_kv * QPerKv + h_local) * kD;
                    const uint4 w = *reinterpret_cast<const uint4*>(q_head + dim_base);
                    const bf16* vals = reinterpret_cast<const bf16*>(&w);
                    float qv[kDimsPerLane];
#pragma unroll
                    for (uint32_t d = 0u; d < kDimsPerLane; ++d) {
                        qv[d] = __bfloat162float(vals[d]) *
                                rot::sign_of(dim_base + d, rot::kSaltKQ);
                    }
                    rot::wht32_warp(qv, lane);
                    q_packed = pack_f32x8_bf16(qv);
                }
                *reinterpret_cast<uint4*>(&s.u.main.kv_tile[lm][dim_base]) = q_packed;
            }
            detail::lds_barrier();
            if (mt == pmt) {
#pragma unroll
                for (uint32_t ks = 0u; ks < kWmmaKsPerWarp; ++ks) {
                    q_frag[ks] = wmma_frag_nk(
                        &s.u.main.kv_tile[0][0], kWmmaPitch, 0u,
                        (kq * kWmmaKsPerWarp + ks) * 16u, lane);
                }
            }
            detail::lds_barrier();
        }
    } else {
        const uint32_t m = mt * 16u + lo;
        const uint32_t r_local = m / QPerKv;
        const uint32_t h_local = m % QPerKv;
        const bool q_ok = (m < m_valid) && (s.vis[r_local] > 0u);
        const unsigned short* q_row_ptr = q_ok
            ? (reinterpret_cast<const unsigned short*>(a.q) +
               static_cast<std::size_t>(row0 + r_local) * a.q_row_stride +
               static_cast<std::size_t>(h_kv * QPerKv + h_local) * kD)
            : nullptr;
#pragma unroll
        for (uint32_t ks = 0u; ks < kWmmaKsPerWarp; ++ks) {
            if (q_ok) {
                const unsigned short* p =
                    q_row_ptr + (kq * kWmmaKsPerWarp + ks) * 16u + 4u * hi;
                q_frag[ks] = wmma_pack_frag(*reinterpret_cast<const uint2*>(p),
                                            *reinterpret_cast<const uint2*>(p + 8u));
            } else {
                q_frag[ks] = wbf8_t{};
            }
        }
    }

    wf8_t oacc[kWmmaOfrags];
#pragma unroll
    for (uint32_t nt = 0u; nt < kWmmaOfrags; ++nt) oacc[nt] = wf8_t{};

    const float g4_lut_reg =
        (DType == KVCacheDType::ROTG4) ? rot::kG4F32[lane & 15u] : 0.0f;
    const float g5_lut_reg =
        (DType == KVCacheDType::ROTG4) ? rot::kG5F32[lane] : 0.0f;

    const uint32_t blocks_per_page = a.page_tokens / kR;
    const uint32_t dim_base = lane * kDimsPerLane;

    uint32_t done_rows_mask = 0u;
    for (uint32_t seed_r = 0u; seed_r < rows_here; ++seed_r) {
        if ((done_rows_mask & (1u << seed_r)) != 0u) continue;
        const uint32_t cur_slot = s.slot[seed_r];
        if (cur_slot >= a.max_sequences) continue;
        uint32_t active_rows_mask = 0u;
        uint32_t max_vis_slot = 0u;
#pragma unroll
        for (uint32_t r = 0u; r < kRowsPerCta; ++r) {
            if (r < rows_here && s.slot[r] == cur_slot && s.vis[r] > 0u) {
                active_rows_mask |= (1u << r);
                if (s.vis[r] > max_vis_slot) max_vis_slot = s.vis[r];
            }
        }
        done_rows_mask |= active_rows_mask;
        if (active_rows_mask == 0u || max_vis_slot == 0u) continue;

        const uint32_t visible_blocks = (max_vis_slot + kR - 1u) / kR;
        const uint32_t nblk =
            visible_blocks < a.mask_blocks ? visible_blocks : a.mask_blocks;
        if (nblk == 0u) continue;

        const uint32_t last_word = (nblk - 1u) >> 5u;
        if (tid == 0u) {
            s.scan_wi = 0u;
            s.scan_ubits = 0u;
            s.active_rows_mask = active_rows_mask;
            s.max_vis_slot = max_vis_slot;
#pragma unroll
            for (uint32_t r = 0u; r < kRowsPerCta; ++r) s.rw[r] = 0u;
        }
        detail::lds_barrier();

        while (true) {
            if (tid == 0u) {
                const uint32_t* block_table =
                    a.block_tables + static_cast<std::size_t>(cur_slot) * a.block_table_stride;
                const uint32_t amask = s.active_rows_mask;
                uint32_t wi = s.scan_wi;
                uint32_t ubits = s.scan_ubits;
                uint32_t rmask_packed = 0u;
                uint32_t cnt = 0u;
                while (cnt < kWmmaKvBlocks) {
                    while (ubits == 0u && wi <= last_word) {
                        const uint32_t wmask =
                            (wi == last_word && ((nblk - 1u) & 31u) != 31u)
                                ? ((1u << (((nblk - 1u) & 31u) + 1u)) - 1u)
                                : 0xFFFFFFFFu;
#pragma unroll
                        for (uint32_t r = 0u; r < kRowsPerCta; ++r) {
                            if ((amask & (1u << r)) != 0u) {
                                const uint32_t* wptr = reinterpret_cast<const uint32_t*>(
                                    a.block_mask +
                                    static_cast<std::size_t>(row0 + r) * a.mask_stride);
                                const uint32_t wv = wptr[wi] & wmask;
                                s.rw[r] = wv;
                                ubits |= wv;
                            } else {
                                s.rw[r] = 0u;
                            }
                        }
                        ++wi;
                    }
                    if (ubits == 0u) break;
                    const uint32_t bit =
                        static_cast<uint32_t>(__ffs(static_cast<int>(ubits)) - 1);
                    ubits &= ubits - 1u;
                    const uint32_t block = (wi - 1u) * 32u + bit;
                    const uint32_t page = block / blocks_per_page;
                    if (page >= a.block_table_stride) continue;
                    const uint32_t phys = block_table[page];
                    if (phys >= a.num_pages) continue;
                    s.buf_blk[cnt] = block;
                    s.buf_phys[cnt] = phys;
#pragma unroll
                    for (uint32_t r = 0u; r < kRowsPerCta; ++r) {
                        if ((s.rw[r] & (1u << bit)) != 0u)
                            rmask_packed |= (1u << (r * 4u + cnt));
                    }
                    ++cnt;
                }
                s.scan_wi = wi;
                s.scan_ubits = ubits;
                s.buf_rmask_packed = rmask_packed;
                s.buf_cnt = cnt;
                s.nonfinite_v = 0u;
            }
            detail::lds_barrier();
            const uint32_t buf_cnt = s.buf_cnt;
            if (buf_cnt == 0u) break;

#pragma nounroll
            for (uint32_t phase = 0u; phase < 2u; ++phase) {
                const bool is_v = (phase == 1u);
                if (is_v) {
                    const uint32_t tg = tid & 7u;
                    const uint32_t ta = tg;
                    const uint32_t tb = tg + 8u;
                    const uint32_t m = tid >> 3u;
                    if (m < m_valid) {
                        const uint32_t pmt = m >> 4u;
                        const uint32_t rr = m & 15u;
                        const uint32_t r_local = m / QPerKv;
                        const bool row_active = (s.active_rows_mask & (1u << r_local)) != 0u;
                        float sa = s.u.main.s_part[pmt][0][rr][ta];
                        float sb = s.u.main.s_part[pmt][0][rr][tb];
#pragma unroll
                        for (uint32_t kh = 1u; kh < kWmmaDimSplits; ++kh) {
                            sa += s.u.main.s_part[pmt][kh][rr][ta];
                            sb += s.u.main.s_part[pmt][kh][rr][tb];
                        }
                        const uint32_t ba = ta >> 2u;
                        const uint32_t ca = ta & 3u;
                        const uint32_t bb = tb >> 2u;
                        const uint32_t cb = tb & 3u;
                        const uint32_t rmask =
                            (s.buf_rmask_packed >> (r_local * 4u)) & 0xFu;
                        const uint32_t visr = s.vis[r_local];
                        const bool va = row_active && (ba < buf_cnt) &&
                                        (((rmask >> ba) & 1u) != 0u) &&
                                        (s.buf_blk[ba] * kR + ca < visr);
                        const bool vb = row_active && (bb < buf_cnt) &&
                                        (((rmask >> bb) & 1u) != 0u) &&
                                        (s.buf_blk[bb] * kR + cb < visr);
                        sa = va ? sa * a.scale : -INFINITY;
                        sb = vb ? sb * a.scale : -INFINITY;
                        const float pmax = wmma_group_max8(fmaxf(sa, sb));
                        const float m_old = s.row_max[m];
                        const float m_new = fmaxf(m_old, pmax);
                        const float alpha = m_old == m_new ? 1.0f : __expf(m_old - m_new);
                        const float pa = sa == m_new ? 1.0f : (sa < m_new ? __expf(sa - m_new) : 0.0f);
                        const float pb = sb == m_new ? 1.0f : (sb < m_new ? __expf(sb - m_new) : 0.0f);
                        const float psum = wmma_group_sum8(pa + pb);
                        const unsigned short phi = wmma_f2bf(pa);
                        const unsigned short plo =
                            wmma_f2bf(pa - __bfloat162float(__ushort_as_bfloat16(phi)));
                        const unsigned short pphi = wmma_f2bf(pb);
                        const unsigned short pplo =
                            wmma_f2bf(pb - __bfloat162float(__ushort_as_bfloat16(pphi)));
                        s.p_tile[m][ta] = phi;
                        s.p_tile_lo[m][ta] = plo;
                        s.p_tile[m][tb] = pphi;
                        s.p_tile_lo[m][tb] = pplo;
                        if (tg == 0u) {
                            s.row_max[m] = m_new;
                            s.row_sum[m] = s.row_sum[m] * alpha + psum;
                            s.row_alpha[m] = alpha;
                        }
                    } else {
                        s.p_tile[m][ta] = 0u;
                        s.p_tile_lo[m][ta] = 0u;
                        s.p_tile[m][tb] = 0u;
                        s.p_tile_lo[m][tb] = 0u;
                        if (tg == 0u) s.row_alpha[m] = 1.0f;
                    }
                }

                {
                    const uint32_t elem_bytes =
                        DType == KVCacheDType::FP8_E4M3 ? 1u : static_cast<uint32_t>(sizeof(bf16));
                    const std::size_t vecs_per_layer =
                        static_cast<std::size_t>(a.num_pages) * a.page_tokens * a.kv_heads;
                    const uint32_t slot_bytes = (DType == KVCacheDType::ROTG4)
                        ? (is_v ? rotg4_v_slot_bytes(rotg4_format)
                                : rotg4_k_slot_bytes(rotg4_format))
                        : 0u;
                    const uint32_t bits = is_v ? rotg4_format.v_bits : rotg4_format.k_bits;
                    const uint8_t* pool_base = is_v ? v_pool : k_pool;
                    const uint8_t* pool_layer = (DType == KVCacheDType::ROTG4)
                        ? (pool_base + static_cast<std::size_t>(a.layer) * vecs_per_layer * slot_bytes)
                        : (pool_base + static_cast<std::size_t>(a.layer) * a.elems_per_layer * elem_bytes);
                    const float* scale_base = is_v ? v_scales : k_scales;
                    const float* scale_layer =
                        (DType == KVCacheDType::FP8_E4M3 && scale_base != nullptr)
                            ? (scale_base + static_cast<std::size_t>(a.layer) * a.num_pages *
                                                a.page_tokens * a.kv_heads)
                            : nullptr;
                    const uint16_t* sink_pool = is_v ? v_sink_pool : k_sink_pool;
                    const uint32_t sink_tok_stride = a.kv_heads * kD;

#pragma nounroll
                    for (uint32_t step = 0u; step < (kWmmaKvTokens / kWmmaWaves); ++step) {
                        const uint32_t tok = step * kWmmaWaves + warp;
                        const uint32_t b = tok >> 2u;
                        const uint32_t c = tok & 3u;
                        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
                        if (b < buf_cnt) {
                            const uint32_t blk = s.buf_blk[b];
                            const uint32_t token_pos = blk * kR + c;
                            if (token_pos < s.max_vis_slot) {
                                const uint32_t phys = s.buf_phys[b];
                                const uint32_t off_c =
                                    (blk % blocks_per_page) * kR + c;
                                if constexpr (DType == KVCacheDType::ROTG4) {
                                    const bool use_sink =
                                        (rotg4_format.sink_tokens > 0u) &&
                                        (token_pos < rotg4_format.sink_tokens) &&
                                        (page_sink_ids != nullptr) && (sink_slots > 0u) &&
                                        (off_c < sink_slot_tokens) && (sink_pool != nullptr);
                                    const uint32_t sid =
                                        use_sink ? page_sink_ids[phys] : 0xFFFFFFFFu;
                                    if (sid < sink_slots) {
                                        const std::size_t soff =
                                            ((static_cast<std::size_t>(a.layer) * sink_slots + sid) *
                                                 sink_slot_tokens + off_c) * sink_tok_stride +
                                            static_cast<std::size_t>(h_kv) * kD + dim_base;
                                        float sv[kDimsPerLane];
#pragma unroll
                                        for (uint32_t d = 0u; d < kDimsPerLane; ++d)
                                            sv[d] = __half2float(__ushort_as_half(sink_pool[soff + d]));
                                        packed = pack_f32x8_bf16(sv);
                                    } else {
                                        const std::size_t vec =
                                            (static_cast<std::size_t>(phys) * a.page_tokens + off_c) *
                                                a.kv_heads + h_kv;
                                        packed = decode_rotg4_rot8_bf16_shfl(
                                            pool_layer + vec * slot_bytes, bits, lane,
                                            g4_lut_reg, g5_lut_reg);
                                    }
                                } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                                    const std::size_t elem =
                                        static_cast<std::size_t>(phys) * a.elems_per_page +
                                        static_cast<std::size_t>(off_c) * a.elems_per_token +
                                        static_cast<std::size_t>(h_kv) * kD;
                                    const std::size_t sc_idx =
                                        (static_cast<std::size_t>(phys) * a.page_tokens + off_c) *
                                            a.kv_heads + h_kv;
                                    const uint2 raw = *reinterpret_cast<const uint2*>(
                                        pool_layer + elem + dim_base);
                                    const float sc = scale_layer[sc_idx];
                                    const auto lo0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.x), false);
                                    const auto hi0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.x), true);
                                    const auto lo1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.y), false);
                                    const auto hi1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.y), true);
                                    float fv[8] = {
                                        lo0[0] * sc, lo0[1] * sc, hi0[0] * sc, hi0[1] * sc,
                                        lo1[0] * sc, lo1[1] * sc, hi1[0] * sc, hi1[1] * sc,
                                    };
                                    packed = pack_f32x8_bf16(fv);
                                } else {
                                    const std::size_t elem =
                                        static_cast<std::size_t>(phys) * a.elems_per_page +
                                        static_cast<std::size_t>(off_c) * a.elems_per_token +
                                        static_cast<std::size_t>(h_kv) * kD + dim_base;
                                    packed = *reinterpret_cast<const uint4*>(
                                        pool_layer + elem * sizeof(bf16));
                                }
                            }
                        }
                        if (is_v) {
                            auto exponent_carry = [](uint32_t pair) {
                                return (pair & 0x7f807f80u) + 0x00800080u;
                            };
                            const uint32_t carry = exponent_carry(packed.x) | exponent_carry(packed.y) |
                                                   exponent_carry(packed.z) | exponent_carry(packed.w);
                            if (__any((carry & 0x80008000u) != 0u) && lane == 0u)
                                atomicOr(&s.nonfinite_v, 1u);
                        }
                        *reinterpret_cast<uint4*>(&s.u.main.kv_tile[tok][dim_base]) = packed;
                    }
                }
                detail::lds_barrier();

                if (!is_v) {
                    wf8_t c = wf8_t{};
#pragma unroll
                    for (uint32_t ks = 0u; ks < kWmmaKsPerWarp; ++ks) {
                        const wbf8_t fb = wmma_frag_nk(
                            &s.u.main.kv_tile[0][0], kWmmaPitch, 0u,
                            (kq * kWmmaKsPerWarp + ks) * 16u, lane);
                        c = wmma_bf16_16x16x16(q_frag[ks], fb, c);
                    }
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e)
                        s.u.main.s_part[mt][kq][8u * hi + e][lo] = c[e];
                    detail::lds_barrier();
                } else {
                    const wbf8_t fa = wmma_frag_nk(&s.p_tile[0][0], kWmmaPPitch, mt * 16u, 0u, lane);
                    const wbf8_t fa_lo =
                        wmma_frag_nk(&s.p_tile_lo[0][0], kWmmaPPitch, mt * 16u, 0u, lane);
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const float al = s.row_alpha[mt * 16u + 8u * hi + e];
#pragma unroll
                        for (uint32_t nt = 0u; nt < kWmmaOfrags; ++nt) oacc[nt][e] *= al;
                    }
                    if (s.nonfinite_v != 0u) [[unlikely]] {
#pragma nounroll
                        for (uint32_t tok = 0; tok < kWmmaKvTokens; ++tok) {
#pragma unroll
                            for (uint32_t e = 0; e < 8u; ++e) {
                                const uint32_t m = mt * 16u + 8u * hi + e;
                                const float p = __uint_as_float(uint32_t(s.p_tile[m][tok]) << 16u) +
                                                __uint_as_float(uint32_t(s.p_tile_lo[m][tok]) << 16u);
                                if (p == 0.0f) continue;
#pragma unroll
                                for (uint32_t nt = 0; nt < kWmmaOfrags; ++nt) {
                                    const uint32_t dim = kq * kWmmaDimsPerSplit + nt * 16u + lo;
                                    const float v = __uint_as_float(uint32_t(s.u.main.kv_tile[tok][dim]) << 16u);
                                    oacc[nt][e] += p * v;
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (uint32_t nt = 0u; nt < kWmmaOfrags; ++nt) {
                            const wbf8_t fb = wmma_frag_kn(
                                &s.u.main.kv_tile[0][0], kWmmaPitch,
                                kq * kWmmaDimsPerSplit + nt * 16u, 0u, lane);
                            oacc[nt] = wmma_bf16_16x16x16(fa, fb, oacc[nt]);
                            oacc[nt] = wmma_bf16_16x16x16(fa_lo, fb, oacc[nt]);
                        }
                    }
                    detail::lds_barrier();
                }
            }
        }
    }

    if (tid < kWmmaMTiles * 16u) {
        s.row_sum[tid] = s.row_sum[tid] > 0.0f ? 1.0f / s.row_sum[tid] : 0.0f;
    }
    detail::lds_barrier();

    if constexpr (DType == KVCacheDType::ROTG4) {
#pragma unroll
        for (uint32_t pmt = 0u; pmt < kWmmaMTiles; ++pmt) {
            if (mt == pmt) {
#pragma unroll
                for (uint32_t nt = 0u; nt < kWmmaOfrags; ++nt) {
                    const uint32_t dim = kq * kWmmaDimsPerSplit + nt * 16u + lo;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t lm = 8u * hi + e;
                        const uint32_t m = pmt * 16u + lm;
                        s.u.out_stage[lm][dim] = oacc[nt][e] * s.row_sum[m];
                    }
                }
            }
            detail::lds_barrier();
            for (uint32_t lm = warp; lm < 16u; lm += kWmmaWaves) {
                const uint32_t m = pmt * 16u + lm;
                if (m >= m_valid) continue;
                float ov[kDimsPerLane];
#pragma unroll
                for (uint32_t d = 0u; d < kDimsPerLane; ++d)
                    ov[d] = s.u.out_stage[lm][dim_base + d];
                rot::wht32_warp(ov, lane);
                const uint32_t r_local = m / QPerKv;
                const uint32_t h_local = m % QPerKv;
                float* dst = static_cast<float*>(a.output) +
                             static_cast<std::size_t>(row0 + r_local) * a.output_row_stride +
                             static_cast<std::size_t>(h_kv * QPerKv + h_local) * kD +
                             dim_base;
#pragma unroll
                for (uint32_t d = 0u; d < kDimsPerLane; ++d)
                    dst[d] = ov[d] * rot::sign_of(dim_base + d, rot::kSaltVO);
            }
            detail::lds_barrier();
        }
    } else {
        const uint32_t m_base = mt * 16u + 8u * hi;
#pragma unroll
        for (uint32_t nt = 0u; nt < kWmmaOfrags; ++nt) {
            const uint32_t dim = kq * kWmmaDimsPerSplit + nt * 16u + lo;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t m = m_base + e;
                if (m >= m_valid) continue;
                const uint32_t r_local = m / QPerKv;
                const uint32_t h_local = m % QPerKv;
                float* dst = static_cast<float*>(a.output) +
                             static_cast<std::size_t>(row0 + r_local) * a.output_row_stride +
                             static_cast<std::size_t>(h_kv * QPerKv + h_local) * kD + dim;
                *dst = oacc[nt][e] * s.row_sum[m];
            }
        }
    }
#else
    (void)a;
    (void)k_pool;
    (void)v_pool;
    (void)k_scales;
    (void)v_scales;
    (void)k_sink_pool;
    (void)v_sink_pool;
    (void)page_sink_ids;
    (void)sink_slots;
    (void)sink_slot_tokens;
    (void)rotg4_format;
#endif
}

bool device_supports_gfx12_wmma() {
    static std::atomic<int8_t> cache[16]{};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) return false;
    const int8_t v = cache[dev].load(std::memory_order_relaxed);
    if (v != 0) return v == 2;
    hipDeviceProp_t prop{};
    bool ok = false;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess) {
        const size_t length = std::strcspn(prop.gcnArchName, ":");
        ok = length == 7u && (std::strncmp(prop.gcnArchName, "gfx1200", length) == 0 ||
                              std::strncmp(prop.gcnArchName, "gfx1201", length) == 0);
    }
    cache[dev].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

template <uint32_t QPerKv>
__global__ __launch_bounds__(kD) void qsa_sparse_reduce_kernel(
    const PagedAttentionCommonArgs a, const float* __restrict__ partials, uint32_t splits) {
    const uint32_t task = blockIdx.x;
    const uint32_t row = task / a.q_heads;
    const uint32_t q_head = task % a.q_heads;
    const uint32_t kv_head = q_head / QPerKv;
    const uint32_t local = q_head % QPerKv;
    const uint32_t d = threadIdx.x;
    if (row >= a.rows) return;

    const float* base = partials +
                       (static_cast<std::size_t>(row) * a.kv_heads + kv_head) * splits *
                           kPartialStride<QPerKv>;
    float m = -INFINITY;
    for (uint32_t s = 0; s < splits; ++s)
        m = fmaxf(m, base[static_cast<std::size_t>(s) * kPartialStride<QPerKv> + local]);

    float l = 0.0f;
    float value = 0.0f;
    if (m != -INFINITY) {
        for (uint32_t s = 0; s < splits; ++s) {
            const std::size_t offset = static_cast<std::size_t>(s) * kPartialStride<QPerKv>;
            const float w = __expf(base[offset + local] - m);
            l += w * base[offset + QPerKv + local];
            value += w * base[offset + 2u * QPerKv + local * kD + d];
        }
    }
    float* out = static_cast<float*>(a.output) +
                 static_cast<std::size_t>(row) * a.output_row_stride +
                 static_cast<std::size_t>(q_head) * kD + d;
    *out = l > 0.0f ? value / l : 0.0f;
}

}  // namespace

template <uint32_t QPerKv>
uint64_t qsa_sparse_partial_bytes_for(uint32_t rows, uint32_t kv_heads, uint32_t splits) {
    return static_cast<uint64_t>(rows) * kv_heads * splits * kPartialStride<QPerKv> *
           sizeof(float);
}

uint64_t qsa_sparse_partial_bytes(uint32_t rows, uint32_t kv_heads, uint32_t splits,
                                  uint32_t q_per_kv) {
    if (q_per_kv == kQsaSparseQPerKvWide)
        return qsa_sparse_partial_bytes_for<kQsaSparseQPerKvWide>(rows, kv_heads, splits);
    if (q_per_kv == kQsaSparseQPerKvOct)
        return qsa_sparse_partial_bytes_for<kQsaSparseQPerKvOct>(rows, kv_heads, splits);
    return qsa_sparse_partial_bytes_for<kQsaSparseQPerKv>(rows, kv_heads, splits);
}

template <uint32_t QPerKv>
uint32_t qsa_sparse_splits_for(uint32_t rows, uint32_t kv_heads, uint64_t workspace_bytes) {
    if (rows == 0u || kv_heads == 0u) return 1u;
    constexpr uint32_t kTargetCtas = 128u;
    constexpr uint32_t kMaxSplits = 32u;
    uint32_t splits = 1u;
    while (splits < kMaxSplits &&
           static_cast<uint64_t>(rows) * kv_heads * (splits << 1u) <= kTargetCtas)
        splits <<= 1u;
    while (splits > 1u &&
           qsa_sparse_partial_bytes_for<QPerKv>(rows, kv_heads, splits) > workspace_bytes)
        splits >>= 1u;
    return splits;
}

uint32_t qsa_sparse_splits(uint32_t rows, uint32_t kv_heads, uint64_t workspace_bytes,
                           uint32_t q_per_kv) {
    if (q_per_kv == kQsaSparseQPerKvWide)
        return qsa_sparse_splits_for<kQsaSparseQPerKvWide>(rows, kv_heads, workspace_bytes);
    if (q_per_kv == kQsaSparseQPerKvOct)
        return qsa_sparse_splits_for<kQsaSparseQPerKvOct>(rows, kv_heads, workspace_bytes);
    return qsa_sparse_splits_for<kQsaSparseQPerKv>(rows, kv_heads, workspace_bytes);
}

template <KVCacheDType DType, uint32_t QPerKv>
hipError_t launch_qsa_sparse_prefill_wmma_typed(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    hipStream_t stream) {
    if (common.q == nullptr || common.output == nullptr || common.block_mask == nullptr ||
        common.row_positions == nullptr || common.row_sequence_slots == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr)
        return hipErrorInvalidValue;
    if (DType == KVCacheDType::FP8_E4M3 &&
        (k_scales == nullptr || v_scales == nullptr))
        return hipErrorInvalidValue;
    if (DType == KVCacheDType::ROTG4 && !rotg4_format_valid(rotg4_format))
        return hipErrorInvalidValue;
    if (common.rows == 0u || common.kv_heads == 0u) return hipErrorInvalidValue;
    if (common.head_dim != kD || common.q_heads != common.kv_heads * QPerKv ||
        common.output_dtype != PagedAttentionOutputDType::F32 ||
        common.mask_block_shift != 2u || common.page_tokens == 0u ||
        common.mask_stride < ((uint64_t(common.mask_blocks) + 31u) / 32u) * 4u ||
        (common.mask_stride % 4u) != 0u ||
        (reinterpret_cast<uintptr_t>(common.block_mask) & 3u) != 0u ||
        (common.page_tokens % kR) != 0u ||
        (common.elems_per_token % kDimsPerLane) != 0u ||
        (common.q_row_stride % kDimsPerLane) != 0u ||
        (common.output_row_stride % kDimsPerLane) != 0u)
        return hipErrorInvalidValue;
    if (common.tree_anc_offsets != nullptr) return hipErrorInvalidValue;
    if (!device_supports_gfx12_wmma()) {
        const dim3 grid(1u, common.kv_heads, common.rows);
        const dim3 block(32u, kWarps<QPerKv>);
        qsa_sparse_attention_kernel<DType, false, QPerKv><<<grid, block, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, nullptr, 1u);
        return hipGetLastError();
    }
    constexpr uint32_t kRowsPerCta = kWmmaRowsPerCtaFor<QPerKv>;
    const dim3 grid((common.rows + kRowsPerCta - 1u) / kRowsPerCta, common.kv_heads);
    qsa_sparse_prefill_wmma_kernel<DType, QPerKv><<<grid, 256u, 0, stream>>>(
        common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format);
    return hipGetLastError();
}

template <KVCacheDType DType>
hipError_t launch_qsa_sparse_prefill_wmma_typed_q(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    hipStream_t stream, uint32_t q_per_kv) {
    if (q_per_kv == kQsaSparseQPerKvWide)
        return launch_qsa_sparse_prefill_wmma_typed<DType, kQsaSparseQPerKvWide>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, stream);
    if (q_per_kv == kQsaSparseQPerKvOct)
        return launch_qsa_sparse_prefill_wmma_typed<DType, kQsaSparseQPerKvOct>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, stream);
    return launch_qsa_sparse_prefill_wmma_typed<DType, kQsaSparseQPerKv>(
        common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, stream);
}

template <KVCacheDType DType, uint32_t QPerKv>
hipError_t launch_qsa_sparse_attention_typed(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    float* partials, uint32_t splits, hipStream_t stream) {
    if (common.q == nullptr || common.output == nullptr || common.block_mask == nullptr ||
        common.row_positions == nullptr || common.row_sequence_slots == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr)
        return hipErrorInvalidValue;
    if (DType == KVCacheDType::FP8_E4M3 &&
        (k_scales == nullptr || v_scales == nullptr))
        return hipErrorInvalidValue;
    if (DType == KVCacheDType::ROTG4 && !rotg4_format_valid(rotg4_format))
        return hipErrorInvalidValue;
    if (common.rows == 0u || common.kv_heads == 0u || splits == 0u) return hipErrorInvalidValue;
    if (common.head_dim != kD || common.q_heads != common.kv_heads * QPerKv ||
        common.output_dtype != PagedAttentionOutputDType::F32 ||
        common.mask_block_shift != 2u || common.page_tokens == 0u ||
        common.mask_stride < ((uint64_t(common.mask_blocks) + 31u) / 32u) * 4u ||
        (common.mask_stride % 4u) != 0u ||
        (reinterpret_cast<uintptr_t>(common.block_mask) & 3u) != 0u ||
        (common.page_tokens % kR) != 0u ||
        (common.elems_per_token % kDimsPerLane) != 0u ||
        (common.q_row_stride % kDimsPerLane) != 0u ||
        (common.output_row_stride % kDimsPerLane) != 0u)
        return hipErrorInvalidValue;
    if (splits > 1u && partials == nullptr) return hipErrorInvalidValue;
    if (common.tree_anc_offsets != nullptr) return hipErrorInvalidValue;

    if (splits == 1u && common.rows >= kQsaSparseWmmaPrefillMinRows &&
        device_supports_gfx12_wmma()) {
        constexpr uint32_t kRowsPerCta = kWmmaRowsPerCtaFor<QPerKv>;
        const dim3 grid((common.rows + kRowsPerCta - 1u) / kRowsPerCta, common.kv_heads);
        qsa_sparse_prefill_wmma_kernel<DType, QPerKv><<<grid, 256u, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format);
        return hipGetLastError();
    }

    const dim3 grid(splits > 1u ? splits : 1u, common.kv_heads, common.rows);
    const dim3 block(32u, kWarps<QPerKv>);
    if (splits > 1u) {
        qsa_sparse_attention_kernel<DType, true, QPerKv><<<grid, block, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, partials, splits);
    } else {
        qsa_sparse_attention_kernel<DType, false, QPerKv><<<grid, block, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, partials, splits);
    }
    return hipGetLastError();
}

template <KVCacheDType DType>
hipError_t launch_qsa_sparse_attention_typed_q(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    float* partials, uint32_t splits, hipStream_t stream, uint32_t q_per_kv) {
    if (q_per_kv == kQsaSparseQPerKvWide)
        return launch_qsa_sparse_attention_typed<DType, kQsaSparseQPerKvWide>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
            partials, splits, stream);
    if (q_per_kv == kQsaSparseQPerKvOct)
        return launch_qsa_sparse_attention_typed<DType, kQsaSparseQPerKvOct>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
            partials, splits, stream);
    return launch_qsa_sparse_attention_typed<DType, kQsaSparseQPerKv>(
        common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
        partials, splits, stream);
}

hipError_t launch_qsa_sparse_attention(const PagedAttentionCommonArgs& common,
                                       const bf16_t* k_pool, const bf16_t* v_pool,
                                       float* partials, uint32_t splits,
                                       hipStream_t stream, uint32_t q_per_kv) {
    return launch_qsa_sparse_attention_typed_q<KVCacheDType::BF16>(
        common, reinterpret_cast<const uint8_t*>(k_pool),
        reinterpret_cast<const uint8_t*>(v_pool), nullptr, nullptr, nullptr, nullptr,
        nullptr, 0u, 0u, RotG4KVCacheFormat{}, partials, splits, stream, q_per_kv);
}

hipError_t launch_qsa_sparse_attention_fp8(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    float* partials, uint32_t splits, hipStream_t stream, uint32_t q_per_kv) {
    return launch_qsa_sparse_attention_typed_q<KVCacheDType::FP8_E4M3>(
        common, k_pool, v_pool, k_scales, v_scales, nullptr, nullptr,
        nullptr, 0u, 0u, RotG4KVCacheFormat{}, partials, splits, stream, q_per_kv);
}

hipError_t launch_qsa_sparse_attention_rotg4(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat format,
    float* partials, uint32_t splits, hipStream_t stream, uint32_t q_per_kv) {
    return launch_qsa_sparse_attention_typed_q<KVCacheDType::ROTG4>(
        common, k_pool, v_pool, nullptr, nullptr, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, format,
        partials, splits, stream, q_per_kv);
}

hipError_t launch_qsa_sparse_prefill_wmma_bf16(
    const PagedAttentionCommonArgs& common,
    const bf16_t* k_pool, const bf16_t* v_pool,
    hipStream_t stream, uint32_t q_per_kv) {
    return launch_qsa_sparse_prefill_wmma_typed_q<KVCacheDType::BF16>(
        common, reinterpret_cast<const uint8_t*>(k_pool),
        reinterpret_cast<const uint8_t*>(v_pool), nullptr, nullptr, nullptr, nullptr,
        nullptr, 0u, 0u, RotG4KVCacheFormat{}, stream, q_per_kv);
}

hipError_t launch_qsa_sparse_prefill_wmma_fp8(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    hipStream_t stream, uint32_t q_per_kv) {
    return launch_qsa_sparse_prefill_wmma_typed_q<KVCacheDType::FP8_E4M3>(
        common, k_pool, v_pool, k_scales, v_scales, nullptr, nullptr,
        nullptr, 0u, 0u, RotG4KVCacheFormat{}, stream, q_per_kv);
}

hipError_t launch_qsa_sparse_prefill_wmma_rotg4(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat format,
    hipStream_t stream, uint32_t q_per_kv) {
    return launch_qsa_sparse_prefill_wmma_typed_q<KVCacheDType::ROTG4>(
        common, k_pool, v_pool, nullptr, nullptr, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, format, stream, q_per_kv);
}

hipError_t launch_qsa_sparse_reduce(const PagedAttentionCommonArgs& common,
                                    const float* partials, uint32_t splits,
                                    hipStream_t stream, uint32_t q_per_kv) {
    if (common.output == nullptr || partials == nullptr || common.rows == 0u ||
        common.q_heads == 0u || splits == 0u)
        return hipErrorInvalidValue;
    const uint32_t grid = common.rows * common.q_heads;
    if (grid == 0u) return hipErrorInvalidValue;
    if (q_per_kv == kQsaSparseQPerKvWide)
        qsa_sparse_reduce_kernel<kQsaSparseQPerKvWide><<<grid, kD, 0, stream>>>(
            common, partials, splits);
    else if (q_per_kv == kQsaSparseQPerKvOct)
        qsa_sparse_reduce_kernel<kQsaSparseQPerKvOct><<<grid, kD, 0, stream>>>(
            common, partials, splits);
    else
        qsa_sparse_reduce_kernel<kQsaSparseQPerKv><<<grid, kD, 0, stream>>>(
            common, partials, splits);
    return hipGetLastError();
}

}  // namespace shelf::kernel
