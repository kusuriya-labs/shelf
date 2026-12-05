#include <shelf/kernels/optimized/attention/qsa_sparse.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/quantization/codec/e4m3_detail.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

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
        (common.page_tokens % kR) != 0u ||
        (common.elems_per_token % kDimsPerLane) != 0u ||
        (common.q_row_stride % kDimsPerLane) != 0u ||
        (common.output_row_stride % kDimsPerLane) != 0u)
        return hipErrorInvalidValue;
    if (splits > 1u && partials == nullptr) return hipErrorInvalidValue;
    if (common.tree_anc_offsets != nullptr) return hipErrorInvalidValue;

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
