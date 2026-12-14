#include <shelf/kernels/optimized/attention/qsa_sparse.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>
#endif

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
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

template <bool kDense>
__device__ __forceinline__ uint32_t qsa_visible_blocks(uint32_t visible, uint32_t mask_blocks) {
    const uint32_t blocks = visible / kR + (visible % kR != 0u);
    if constexpr (kDense) {
        if (mask_blocks == 0u) return blocks;
    }
    return min(blocks, mask_blocks);
}

struct RotG4TierView {
    const uint8_t* k_host_pool = nullptr;
    const uint8_t* v_host_pool = nullptr;
    uint32_t vram_num_pages = 0u;
    uint32_t host_num_pages = 0u;
};

[[maybe_unused]] __device__ __forceinline__ const uint8_t* rotg4_tiered_slot_ptr(
    const uint8_t* vram_layer,
    const uint8_t* host_layer,
    uint32_t phys,
    uint32_t vram_pages,
    uint32_t page_tokens,
    uint32_t off,
    uint32_t kv_heads,
    uint32_t h_kv,
    uint32_t slot_bytes) {
    const bool is_host = (host_layer != nullptr) && (phys >= vram_pages);
    const uint32_t local_phys = is_host ? (phys - vram_pages) : phys;
    const uint8_t* base = is_host ? host_layer : vram_layer;
    const std::size_t vec =
        (static_cast<std::size_t>(local_phys) * page_tokens + off) * kv_heads + h_kv;
    return base + vec * slot_bytes;
}

template <KVCacheDType DType, bool kSplit, uint32_t QPerKv, bool kDense>
__device__ __forceinline__ void qsa_sparse_attention_body(
    PagedAttentionCommonArgs a, const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool, const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    float* __restrict__ partials, uint32_t splits,
    const int32_t* __restrict__ dense_blocks, const uint32_t* __restrict__ dense_counts,
    uint32_t dense_row_stride, RotG4TierView tier,
    uint32_t lane, uint32_t warp, uint32_t split, uint32_t h_kv, uint32_t row) {
    if constexpr (DType == KVCacheDType::ROTG4) {
        a.layer = 0u;
        if constexpr (kSplit && !kDense) {
            asm("" : "+v"(tier.k_host_pool), "+v"(tier.v_host_pool));
        }
    }
    static_assert(DType == KVCacheDType::BF16 || DType == KVCacheDType::FP8_E4M3 ||
                      DType == KVCacheDType::ROTG4,
                  "Unsupported QSA Sparse KV dtype");
    static constexpr uint32_t kHeadsPerWarp = kHeadsPerWarpFor<QPerKv>;
    static constexpr uint32_t kScorerLanes = kScorerLanesFor<QPerKv>;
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

    const uint32_t nblk = qsa_visible_blocks<kDense>(visible, a.mask_blocks);

    if (slot < a.max_sequences && nblk > 0u) {
        const uint32_t* block_table =
            a.block_tables + static_cast<std::size_t>(slot) * a.block_table_stride;
        const uint32_t elem_bytes =
            DType == KVCacheDType::FP8_E4M3 ? 1u : static_cast<uint32_t>(sizeof(bf16));
        const uint32_t vram_pages =
            (DType == KVCacheDType::ROTG4 && tier.vram_num_pages != 0u) ? tier.vram_num_pages : a.num_pages;
        const std::size_t vecs_per_layer =
            static_cast<std::size_t>(vram_pages) * a.page_tokens * a.kv_heads;
        const std::size_t host_vecs_per_layer =
            static_cast<std::size_t>(tier.host_num_pages) * a.page_tokens * a.kv_heads;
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
        const uint8_t* k_host_layer = (DType == KVCacheDType::ROTG4 && tier.k_host_pool != nullptr)
            ? (tier.k_host_pool + static_cast<std::size_t>(a.layer) * host_vecs_per_layer * k_slot_bytes)
            : nullptr;
        const uint8_t* v_host_layer = (DType == KVCacheDType::ROTG4 && tier.v_host_pool != nullptr)
            ? (tier.v_host_pool + static_cast<std::size_t>(a.layer) * host_vecs_per_layer * v_slot_bytes)
            : nullptr;
        const float* k_scale_layer = (DType == KVCacheDType::FP8_E4M3 && k_scales != nullptr)
            ? k_scales + static_cast<std::size_t>(a.layer) * a.num_pages *
                             a.page_tokens * a.kv_heads
            : nullptr;
        const float* v_scale_layer = (DType == KVCacheDType::FP8_E4M3 && v_scales != nullptr)
            ? v_scales + static_cast<std::size_t>(a.layer) * a.num_pages *
                             a.page_tokens * a.kv_heads
            : nullptr;
        const uint32_t blocks_per_page = a.page_tokens / kR;

        auto process_block = [&](uint32_t block) {
            const uint32_t token0 = block * kR;
            const uint32_t cells = visible - token0 < kR ? visible - token0 : kR;
            const uint32_t page = block / blocks_per_page;
            if (page >= a.block_table_stride) return;
            const uint32_t off = token0 - page * a.page_tokens;
            const uint32_t phys = block_table[page];
            if (phys >= a.num_pages) return;
            auto run_block = [&]<bool kFull>() {
                typename QsaKVReader<DType>::Block kr;
                typename QsaKVReader<DType>::Block vr;
                std::size_t rotg4_token_head = 0u;
                uint32_t rotg4_sid = 0xFFFFFFFFu;
                const uint8_t* rotg4_k_base = k_layer;
                const uint8_t* rotg4_v_base = v_layer;
                if constexpr (DType == KVCacheDType::ROTG4) {
                    const bool is_host = (k_host_layer != nullptr) && (phys >= vram_pages);
                    const uint32_t local_phys = is_host ? (phys - vram_pages) : phys;
                    rotg4_k_base = is_host ? k_host_layer : k_layer;
                    rotg4_v_base = is_host ? v_host_layer : v_layer;
                    rotg4_token_head =
                        (static_cast<std::size_t>(local_phys) * a.page_tokens + off) * a.kv_heads +
                        h_kv;
                    if (rotg4_format.sink_tokens > 0u && token0 < rotg4_format.sink_tokens &&
                        page_sink_ids != nullptr && sink_slots > 0u && off < sink_slot_tokens &&
                        (k_sink_pool != nullptr || v_sink_pool != nullptr)) [[unlikely]] {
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
                            (rotg4_sid < sink_slots) && off + c < sink_slot_tokens &&
                            token0 + c < rotg4_format.sink_tokens;
                        const uint8_t* k_slot_ptr =
                            rotg4_k_base + (rotg4_token_head +
                                            static_cast<std::size_t>(c) * a.kv_heads) * k_slot_bytes;
                        const uint16_t* k_sink_ptr =
                            sink_c && k_sink_pool != nullptr ? (k_sink_pool + sink_base_off +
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
                if (scorer && (kFull || my_c < cells)) {
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t i = 0; i < 32u; ++i) sum += red[warp][i][lane];
                    s = sum;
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
                            (rotg4_sid < sink_slots) && off + c < sink_slot_tokens &&
                            token0 + c < rotg4_format.sink_tokens;
                        const uint8_t* v_slot_ptr =
                            rotg4_v_base + (rotg4_token_head +
                                            static_cast<std::size_t>(c) * a.kv_heads) * v_slot_bytes;
                        const uint16_t* v_sink_ptr =
                            sink_c && v_sink_pool != nullptr ? (v_sink_pool + sink_base_off +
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
        };

        if constexpr (kDense) {
            const uint32_t raw_total = dense_counts[row];
            const uint32_t total = raw_total < dense_row_stride ? raw_total : dense_row_stride;
            uint32_t idx0 = 0u;
            uint32_t idx1 = total;
            if (kSplit) {
                const uint32_t per = (total + splits - 1u) / splits;
                idx0 = split * per;
                idx1 = idx0 + per < total ? idx0 + per : total;
            }
            const int32_t* row_list =
                dense_blocks + static_cast<std::size_t>(row) * dense_row_stride;
            for (uint32_t bi = idx0; bi < idx1; ++bi) {
                const int32_t raw_blk = row_list[bi];
                if (raw_blk < 0) continue;
                const uint32_t block = static_cast<uint32_t>(raw_blk);
                if (block >= nblk) continue;
                process_block(block);
            }
        } else {
            const uint16_t* hwords = reinterpret_cast<const uint16_t*>(
                a.block_mask + static_cast<std::size_t>(row) * a.mask_stride);
            const uint32_t last_hw = (nblk - 1u) >> 4u;
            const uint32_t step_hw = kSplit ? splits : 1u;
            for (uint32_t hi = kSplit ? split : 0u; hi <= last_hw; hi += step_hw) {
                uint32_t bits = hwords[hi];
                if (hi == last_hw) {
                    const uint32_t high = (nblk - 1u) & 15u;
                    if (high != 15u) bits &= (1u << (high + 1u)) - 1u;
                }
                while (bits != 0u) {
                    const uint32_t block =
                        hi * 16u + static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
                    bits &= bits - 1u;
                    process_block(block);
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

template <KVCacheDType DType, bool kSplit, uint32_t QPerKv, bool kDense>
__global__ __launch_bounds__(kThreads<QPerKv>) void qsa_sparse_attention_kernel(
    PagedAttentionCommonArgs a, const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool, const float* __restrict__ k_scales,
    const float* __restrict__ v_scales, const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool, const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    float* __restrict__ partials, uint32_t splits,
    const int32_t* __restrict__ dense_blocks, const uint32_t* __restrict__ dense_counts,
    uint32_t dense_row_stride, RotG4TierView tier = {}) {
    qsa_sparse_attention_body<DType, kSplit, QPerKv, kDense>(
        a, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, partials, splits,
        dense_blocks, dense_counts, dense_row_stride, tier,
        threadIdx.x, threadIdx.y, kSplit ? blockIdx.x : 0u, blockIdx.y, blockIdx.z);
}

#if defined(__gfx1201__) || defined(__gfx1200__)

using wf8_t = float __attribute__((ext_vector_type(8)));
using wh8_t = _Float16 __attribute__((ext_vector_type(8)));
using wh2_t = _Float16 __attribute__((ext_vector_type(2)));

constexpr uint32_t kWmmaTileBlocks = 4u;
constexpr uint32_t kWmmaTileTokens = kWmmaTileBlocks * kR;
constexpr uint32_t kWmmaSvRowStride = 24u;
constexpr uint32_t kWmmaSvOctetStride = 8u * kWmmaSvRowStride + 16u;
constexpr uint32_t kWmmaSvWaveStride = 4u * kWmmaSvOctetStride;
constexpr uint32_t kWmmaVSlotBytes4 = 136u;
constexpr float kWmmaLog2E = 1.44269504088896340736f;

constexpr uint32_t kG4Lo03 = 0x8A41351Cu;
constexpr uint32_t kG4Lo47 = 0x77237906u;
constexpr uint32_t kG4Hi03 = 0x3B393630u;
constexpr uint32_t kG4Hi47 = 0x41403E3Du;

constexpr uint32_t kM4Lo03 = 0x00000000u;
constexpr uint32_t kM4Lo47 = 0x80808080u;
constexpr uint32_t kM4Hi03 = 0x4745423Cu;
constexpr uint32_t kM4Hi47 = 0x4B4A4948u;

__device__ __forceinline__ float wmma_apply_sign_xor(float v, uint32_t index, uint32_t salt) {
    uint32_t x = index * 2654435761u + salt * 40503u + 12345u;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return __uint_as_float(__float_as_uint(v) ^ ((x & 1u) << 31u));
}

__device__ __forceinline__ void wmma_wave_lds_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

__device__ __forceinline__ uint32_t wmma_sel4(uint32_t idx, uint32_t v0, uint32_t v1,
                                              uint32_t v2, uint32_t v3) {
    const uint32_t lo = (idx & 1u) != 0u ? v1 : v0;
    const uint32_t hi = (idx & 1u) != 0u ? v3 : v2;
    return (idx & 2u) != 0u ? hi : lo;
}

__device__ __forceinline__ wf8_t wmma_f16_16x16x16(wh8_t a, wh8_t b, wf8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ uint16_t wmma_f32_to_f16_bits(float x) {
    return __half_as_ushort(__float2half(x));
}

__device__ __forceinline__ uint32_t wmma_pack_f32x2_f16(float a, float b) {
    return static_cast<uint32_t>(wmma_f32_to_f16_bits(a)) |
           (static_cast<uint32_t>(wmma_f32_to_f16_bits(b)) << 16u);
}

__device__ __forceinline__ bool wmma_f16x2_nonfinite(uint32_t pair) {
    return (((pair & 0x7C007C00u) + 0x04000400u) & 0x80008000u) != 0u;
}

__device__ __forceinline__ uint32_t wmma_bf16x2_to_f16x2_bits(uint32_t bf_pair) {
    const float f0 = __uint_as_float((bf_pair & 0xFFFFu) << 16u);
    const float f1 = __uint_as_float(bf_pair & 0xFFFF0000u);
    return wmma_pack_f32x2_f16(f0, f1);
}

__device__ __forceinline__ wh8_t wmma_u4_as_wh8(uint4 u) {
    return __builtin_bit_cast(wh8_t, u);
}

__device__ __forceinline__ void wmma_4bit_4nibbles_to_lohi(
    uint32_t x, uint32_t lo03, uint32_t lo47, uint32_t hi03, uint32_t hi47,
    uint32_t& lo, uint32_t& hi) {
    const uint32_t neg_bit = (~x) & 0x08080808u;
    const uint32_t sel = (x & 0x07070707u) ^ (neg_bit - (neg_bit >> 3u));
    lo = __builtin_amdgcn_perm(lo47, lo03, sel);
    hi = __builtin_amdgcn_perm(hi47, hi03, sel) ^ (neg_bit << 4u);
}

__device__ __forceinline__ wh8_t wmma_decode_rotg4_word_4bit_vperm(
    uint32_t w, wh2_t s2,
    uint32_t lo03, uint32_t lo47, uint32_t hi03, uint32_t hi47) {
    const uint32_t e = w & 0x0F0F0F0Fu;
    const uint32_t o = (w >> 4u) & 0x0F0F0F0Fu;
    uint32_t e_lo, e_hi, o_lo, o_hi;
    wmma_4bit_4nibbles_to_lohi(e, lo03, lo47, hi03, hi47, e_lo, e_hi);
    wmma_4bit_4nibbles_to_lohi(o, lo03, lo47, hi03, hi47, o_lo, o_hi);
    uint4 out;
    out.x = __builtin_bit_cast(
        uint32_t, __builtin_bit_cast(wh2_t, __builtin_amdgcn_perm(e_hi, e_lo, 0x05010400u)) * s2);
    out.y = __builtin_bit_cast(
        uint32_t, __builtin_bit_cast(wh2_t, __builtin_amdgcn_perm(e_hi, e_lo, 0x07030602u)) * s2);
    out.z = __builtin_bit_cast(
        uint32_t, __builtin_bit_cast(wh2_t, __builtin_amdgcn_perm(o_hi, o_lo, 0x05010400u)) * s2);
    out.w = __builtin_bit_cast(
        uint32_t, __builtin_bit_cast(wh2_t, __builtin_amdgcn_perm(o_hi, o_lo, 0x07030602u)) * s2);
    return wmma_u4_as_wh8(out);
}

__device__ __forceinline__ wh8_t wmma_pack_eo_f16x8(uint4 u) {
    uint4 p;
    p.x = __builtin_amdgcn_perm(u.y, u.x, 0x05040100u);
    p.y = __builtin_amdgcn_perm(u.w, u.z, 0x05040100u);
    p.z = __builtin_amdgcn_perm(u.y, u.x, 0x07060302u);
    p.w = __builtin_amdgcn_perm(u.w, u.z, 0x07060302u);
    return wmma_u4_as_wh8(p);
}

__device__ __forceinline__ uint32_t wmma_decode_rotg4_byte_m4(uint32_t byte_val, wh2_t s2) {
    const uint32_t pair = static_cast<uint32_t>(rot::kM4OddF16[byte_val & 0xFu]) |
                          (static_cast<uint32_t>(rot::kM4OddF16[byte_val >> 4u]) << 16u);
    const wh2_t v = __builtin_bit_cast(wh2_t, pair) * s2;
    return __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ uint32_t wmma_decode_rotg5_pair(
    uint32_t byte_val, uint32_t msb2, wh2_t s2) {
    const uint32_t c0 = (byte_val & 0xFu) | ((msb2 & 1u) << 4u);
    const uint32_t c1 = (byte_val >> 4u) | ((msb2 & 2u) << 3u);
    const uint32_t pair = static_cast<uint32_t>(rot::kG5F16[c0]) |
                          (static_cast<uint32_t>(rot::kG5F16[c1]) << 16u);
    const wh2_t v = __builtin_bit_cast(wh2_t, pair) * s2;
    return __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ wh8_t wmma_decode_rotg4_word_wh8(
    uint32_t w, uint32_t mode, uint32_t bits, uint32_t msb8, wh2_t s2) {
    if (bits == 4u) {
        const uint32_t lo03 = (mode != 0u) ? kM4Lo03 : kG4Lo03;
        const uint32_t lo47 = (mode != 0u) ? kM4Lo47 : kG4Lo47;
        const uint32_t hi03 = (mode != 0u) ? kM4Hi03 : kG4Hi03;
        const uint32_t hi47 = (mode != 0u) ? kM4Hi47 : kG4Hi47;
        return wmma_decode_rotg4_word_4bit_vperm(w, s2, lo03, lo47, hi03, hi47);
    }
    uint32_t out_w[4];
#pragma nounroll
    for (uint32_t bi = 0u; bi < 4u; ++bi) {
        const uint32_t bv = (w >> (bi * 8u)) & 0xFFu;
        out_w[bi] = wmma_decode_rotg5_pair(bv, (msb8 >> (bi * 2u)) & 3u, s2);
    }
    return wmma_u4_as_wh8(make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]));
}

__device__ __forceinline__ void wmma_store_sv_octet_4bit_vperm(
    uint16_t* __restrict__ dst_oct, uint32_t kp,
    uint32_t w0, uint32_t w1, wh2_t s2_pair,
    uint32_t lo03_0, uint32_t lo47_0, uint32_t hi03_0, uint32_t hi47_0,
    uint32_t lo03_1, uint32_t lo47_1, uint32_t hi03_1, uint32_t hi47_1) {
    auto emit_pair = [&](uint32_t d, uint32_t lo_a, uint32_t hi_a,
                         uint32_t lo_b, uint32_t hi_b, uint32_t sel_lo) {
        const uint32_t p_lo = __builtin_amdgcn_perm(lo_b, lo_a, sel_lo);
        const uint32_t p_hi = __builtin_amdgcn_perm(hi_b, hi_a, sel_lo);
        const uint32_t raw0 = __builtin_amdgcn_perm(p_hi, p_lo, 0x05010400u);
        const uint32_t raw1 = __builtin_amdgcn_perm(p_hi, p_lo, 0x07030602u);
        *reinterpret_cast<uint32_t*>(dst_oct + d * kWmmaSvRowStride + 2u * kp) =
            __builtin_bit_cast(uint32_t, __builtin_bit_cast(wh2_t, raw0) * s2_pair);
        *reinterpret_cast<uint32_t*>(dst_oct + (d + 2u) * kWmmaSvRowStride + 2u * kp) =
            __builtin_bit_cast(uint32_t, __builtin_bit_cast(wh2_t, raw1) * s2_pair);
    };
    {
        uint32_t e0_lo, e0_hi, e1_lo, e1_hi;
        wmma_4bit_4nibbles_to_lohi(w0 & 0x0F0F0F0Fu, lo03_0, lo47_0, hi03_0, hi47_0, e0_lo, e0_hi);
        wmma_4bit_4nibbles_to_lohi(w1 & 0x0F0F0F0Fu, lo03_1, lo47_1, hi03_1, hi47_1, e1_lo, e1_hi);
        emit_pair(0u, e0_lo, e0_hi, e1_lo, e1_hi, 0x05010400u);
        emit_pair(4u, e0_lo, e0_hi, e1_lo, e1_hi, 0x07030602u);
    }
    {
        uint32_t o0_lo, o0_hi, o1_lo, o1_hi;
        wmma_4bit_4nibbles_to_lohi((w0 >> 4u) & 0x0F0F0F0Fu, lo03_0, lo47_0, hi03_0, hi47_0, o0_lo, o0_hi);
        wmma_4bit_4nibbles_to_lohi((w1 >> 4u) & 0x0F0F0F0Fu, lo03_1, lo47_1, hi03_1, hi47_1, o1_lo, o1_hi);
        emit_pair(1u, o0_lo, o0_hi, o1_lo, o1_hi, 0x05010400u);
        emit_pair(5u, o0_lo, o0_hi, o1_lo, o1_hi, 0x07030602u);
    }
}

template <KVCacheDType DType>
__device__ __forceinline__ void wmma_decode_v8_f32_exact(
    const PagedAttentionCommonArgs& a,
    const uint8_t* __restrict__ v_pool_layer,
    const uint8_t* __restrict__ v_host_layer,
    uint32_t vram_pages,
    const float* __restrict__ v_scale_layer,
    const uint16_t* __restrict__ v_sink_pool,
    const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    uint32_t h_kv, uint32_t phys, uint32_t off_c, uint32_t token_pos,
    uint32_t dim_base, float (&out)[8]) {
    if constexpr (DType == KVCacheDType::ROTG4) {
        const bool use_sink =
            (rotg4_format.sink_tokens > 0u) &&
            (token_pos < rotg4_format.sink_tokens) &&
            (page_sink_ids != nullptr) && (sink_slots > 0u) &&
            (off_c < sink_slot_tokens) && (v_sink_pool != nullptr);
        const uint32_t sid = use_sink ? page_sink_ids[phys] : 0xFFFFFFFFu;
        if (sid < sink_slots) {
            const uint32_t sink_tok_stride = a.kv_heads * kD;
            const std::size_t soff =
                ((static_cast<std::size_t>(a.layer) * sink_slots + sid) *
                     sink_slot_tokens + off_c) * sink_tok_stride +
                static_cast<std::size_t>(h_kv) * kD + dim_base;
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                out[d] = __half2float(__ushort_as_half(v_sink_pool[soff + d]));
            }
        } else {
            const uint8_t* slot_ptr = rotg4_tiered_slot_ptr(
                v_pool_layer, v_host_layer, phys, vram_pages,
                a.page_tokens, off_c, a.kv_heads, h_kv, kWmmaVSlotBytes4);
            rot::decode_rotg4_rot8(slot_ptr, 4u, dim_base >> 3u, out);
        }
    } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
        const std::size_t elem =
            static_cast<std::size_t>(phys) * a.elems_per_page +
            static_cast<std::size_t>(off_c) * a.elems_per_token +
            static_cast<std::size_t>(h_kv) * kD + dim_base;
        const std::size_t sc_idx =
            (static_cast<std::size_t>(phys) * a.page_tokens + off_c) * a.kv_heads + h_kv;
        const uint2 raw = *reinterpret_cast<const uint2*>(v_pool_layer + elem);
        const float sc = v_scale_layer[sc_idx];
        const auto lo0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.x), false);
        const auto hi0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.x), true);
        const auto lo1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.y), false);
        const auto hi1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.y), true);
        out[0] = lo0[0] * sc;
        out[1] = lo0[1] * sc;
        out[2] = hi0[0] * sc;
        out[3] = hi0[1] * sc;
        out[4] = lo1[0] * sc;
        out[5] = lo1[1] * sc;
        out[6] = hi1[0] * sc;
        out[7] = hi1[1] * sc;
    } else {
        const std::size_t elem =
            static_cast<std::size_t>(phys) * a.elems_per_page +
            static_cast<std::size_t>(off_c) * a.elems_per_token +
            static_cast<std::size_t>(h_kv) * kD + dim_base;
        const uint4 raw = *reinterpret_cast<const uint4*>(v_pool_layer + elem * sizeof(bf16));
        const bf16* vp = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
        for (uint32_t d = 0u; d < 8u; ++d) out[d] = __bfloat162float(vp[d]);
    }
}

constexpr uint32_t kWmmaQStride = kD + 8u;

template <KVCacheDType DType, uint32_t QPerKv, bool kDense>
struct alignas(16) WmmaPrefillShared {
    union {
        uint16_t sv[2u][kWmmaSvWaveStride];
        float out_stage[kD];
    } u;
    uint16_t q_lds[QPerKv][kWmmaQStride];
    uint64_t v_hdr[DType == KVCacheDType::ROTG4 ? kWmmaTileTokens : 1u];
    float v_svec[DType == KVCacheDType::ROTG4 ? kWmmaTileTokens : 1u];
    uint32_t tok_sink_id[DType == KVCacheDType::ROTG4 ? kWmmaTileTokens : 1u];
    uint32_t bm_w[kDense ? 1u : 32u];
    uint32_t bm_st[4u];
};

__device__ __forceinline__ uint32_t wmma_f16x2_nf_bit(uint32_t pair) {
    return ((pair & 0x7C007C00u) + 0x04000400u) & 0x80008000u;
}

__device__ __forceinline__ void wmma_store_sv_octet_bf16(
    uint16_t* __restrict__ dst_oct, uint32_t kp, uint4 r0, uint4 r1, uint32_t& nf_bits) {
    auto emit2 = [&](uint32_t d_base, uint32_t x, uint32_t y) {
        const uint32_t a = wmma_bf16x2_to_f16x2_bits(x);
        const uint32_t b = wmma_bf16x2_to_f16x2_bits(y);
        nf_bits |= wmma_f16x2_nf_bit(a) | wmma_f16x2_nf_bit(b);
        *reinterpret_cast<uint32_t*>(dst_oct + d_base * kWmmaSvRowStride + 2u * kp) =
            (a & 0xFFFFu) | (b << 16u);
        *reinterpret_cast<uint32_t*>(dst_oct + (d_base + 1u) * kWmmaSvRowStride + 2u * kp) =
            (a >> 16u) | (b & 0xFFFF0000u);
    };
    emit2(0u, r0.x, r1.x);
    emit2(2u, r0.y, r1.y);
    emit2(4u, r0.z, r1.z);
    emit2(6u, r0.w, r1.w);
}

__device__ __forceinline__ void wmma_store_sv_octet_fp8(
    uint16_t* __restrict__ dst_oct, uint32_t kp,
    uint2 r0, uint2 r1, float sc0, float sc1, bool v0_ok, bool v1_ok, uint32_t& nf_bits) {
    auto emit4 = [&](uint32_t base_d, uint32_t w0, uint32_t w1) {
        const auto a_lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w0), false);
        const auto a_hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w0), true);
        const auto b_lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w1), false);
        const auto b_hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w1), true);
        const uint32_t p0 = wmma_pack_f32x2_f16(v0_ok ? a_lo[0] * sc0 : 0.0f,
                                                v1_ok ? b_lo[0] * sc1 : 0.0f);
        const uint32_t p1 = wmma_pack_f32x2_f16(v0_ok ? a_lo[1] * sc0 : 0.0f,
                                                v1_ok ? b_lo[1] * sc1 : 0.0f);
        const uint32_t p2 = wmma_pack_f32x2_f16(v0_ok ? a_hi[0] * sc0 : 0.0f,
                                                v1_ok ? b_hi[0] * sc1 : 0.0f);
        const uint32_t p3 = wmma_pack_f32x2_f16(v0_ok ? a_hi[1] * sc0 : 0.0f,
                                                v1_ok ? b_hi[1] * sc1 : 0.0f);
        nf_bits |= wmma_f16x2_nf_bit(p0) | wmma_f16x2_nf_bit(p1) |
                   wmma_f16x2_nf_bit(p2) | wmma_f16x2_nf_bit(p3);
        *reinterpret_cast<uint32_t*>(dst_oct + (base_d + 0u) * kWmmaSvRowStride + 2u * kp) = p0;
        *reinterpret_cast<uint32_t*>(dst_oct + (base_d + 1u) * kWmmaSvRowStride + 2u * kp) = p1;
        *reinterpret_cast<uint32_t*>(dst_oct + (base_d + 2u) * kWmmaSvRowStride + 2u * kp) = p2;
        *reinterpret_cast<uint32_t*>(dst_oct + (base_d + 3u) * kWmmaSvRowStride + 2u * kp) = p3;
    };
    emit4(0u, r0.x, r1.x);
    emit4(4u, r0.y, r1.y);
}

__device__ __forceinline__ void wmma_store_sv_octet_rotg4_slow(
    uint16_t* __restrict__ dst_oct, uint32_t kp,
    bool v0_ok, bool v1_ok, bool sink0, bool sink1,
    const uint16_t* __restrict__ sp0, const uint16_t* __restrict__ sp1,
    uint32_t w0, uint32_t w1, uint32_t m0, uint32_t m1,
    wh2_t s2_0, wh2_t s2_1, bool& v_nf) {
#pragma nounroll
    for (uint32_t bi = 0u; bi < 4u; ++bi) {
        uint32_t a_pair = 0u;
        uint32_t b_pair = 0u;
        if (sink0) {
            a_pair = *reinterpret_cast<const uint32_t*>(sp0 + 2u * bi);
            if (wmma_f16x2_nonfinite(a_pair)) v_nf = true;
        } else if (v0_ok) {
            const uint32_t bv = (w0 >> (bi * 8u)) & 0xFFu;
            if (m0 == 0u) {
                const uint32_t pair = static_cast<uint32_t>(rot::kG4F16[bv & 0xFu]) |
                                      (static_cast<uint32_t>(rot::kG4F16[bv >> 4u]) << 16u);
                a_pair = __builtin_bit_cast(uint32_t, __builtin_bit_cast(wh2_t, pair) * s2_0);
            } else {
                a_pair = wmma_decode_rotg4_byte_m4(bv, s2_0);
            }
        }
        if (sink1) {
            b_pair = *reinterpret_cast<const uint32_t*>(sp1 + 2u * bi);
            if (wmma_f16x2_nonfinite(b_pair)) v_nf = true;
        } else if (v1_ok) {
            const uint32_t bv = (w1 >> (bi * 8u)) & 0xFFu;
            if (m1 == 0u) {
                const uint32_t pair = static_cast<uint32_t>(rot::kG4F16[bv & 0xFu]) |
                                      (static_cast<uint32_t>(rot::kG4F16[bv >> 4u]) << 16u);
                b_pair = __builtin_bit_cast(uint32_t, __builtin_bit_cast(wh2_t, pair) * s2_1);
            } else {
                b_pair = wmma_decode_rotg4_byte_m4(bv, s2_1);
            }
        }
        *reinterpret_cast<uint32_t*>(dst_oct + (2u * bi) * kWmmaSvRowStride + 2u * kp) =
            (a_pair & 0xFFFFu) | (b_pair << 16u);
        *reinterpret_cast<uint32_t*>(dst_oct + (2u * bi + 1u) * kWmmaSvRowStride + 2u * kp) =
            (a_pair >> 16u) | (b_pair & 0xFFFF0000u);
    }
}

template <KVCacheDType DType, uint32_t QPerKv, bool kDense>
__device__ __forceinline__ void wmma_exact_f32_fallback(
    const PagedAttentionCommonArgs& a,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool,
    const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    const int32_t* __restrict__ dense_blocks,
    const uint32_t* __restrict__ dense_counts,
    uint32_t dense_row_stride,
    uint32_t row0, uint32_t rows_in_wave, uint32_t h_kv,
    uint32_t lane, RotG4TierView tier = {}) {
    const uint32_t dim_base = lane * 8u;
    const uint32_t total_m = rows_in_wave * QPerKv;
#pragma nounroll
    for (uint32_t m = 0u; m < total_m; ++m) {
        const uint32_t row = row0 + m / QPerKv;
        const uint32_t h_local = m % QPerKv;
        const uint32_t slot = a.row_sequence_slots[row];
        float* dst = static_cast<float*>(a.output) +
                     static_cast<std::size_t>(row) * a.output_row_stride +
                     static_cast<std::size_t>(h_kv * QPerKv + h_local) * kD + dim_base;
        if (slot >= a.max_sequences) {
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) dst[d] = 0.0f;
            continue;
        }
        float qx[8];
        const bf16* q_head = reinterpret_cast<const bf16*>(a.q) +
                             static_cast<std::size_t>(row) * a.q_row_stride +
                             static_cast<std::size_t>(h_kv * QPerKv + h_local) * kD;
        load_q(q_head, lane, qx, a.scale);
        if constexpr (DType == KVCacheDType::ROTG4) {
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) qx[d] = wmma_apply_sign_xor(qx[d], dim_base + d, rot::kSaltKQ);
            rot::wht32_warp(qx, lane);
        }
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float m_ex = -INFINITY;
        float l_ex = 0.0f;

        const uint32_t vis = a.row_positions[row] + 1u;
        const uint32_t bpg = a.page_tokens / kR;
        const uint32_t max_blk_vis = qsa_visible_blocks<kDense>(vis, a.mask_blocks);
        const uint64_t max_tbl = static_cast<uint64_t>(a.block_table_stride) * bpg;
        const uint32_t nblk_cap = max_blk_vis < max_tbl ? max_blk_vis : max_tbl;

        uint32_t idx = 0u;
        uint32_t bits = 0u;
        uint32_t wi = 0u;
        const uint32_t nblk_lim = kDense
            ? (dense_counts[row] < dense_row_stride ? dense_counts[row] : dense_row_stride)
            : nblk_cap;
        const uint32_t nwords = (nblk_lim + 31u) / 32u;

        while (true) {
            uint32_t blk = 0xFFFFFFFFu;
            if constexpr (kDense) {
                while (idx < nblk_lim) {
                    const int32_t raw_b =
                        dense_blocks[static_cast<std::size_t>(row) * dense_row_stride + idx++];
                    if (raw_b >= 0 && static_cast<uint32_t>(raw_b) < nblk_cap) {
                        blk = static_cast<uint32_t>(raw_b);
                        break;
                    }
                }
            } else {
                const uint32_t* words = reinterpret_cast<const uint32_t*>(
                    a.block_mask + static_cast<std::size_t>(row) * a.mask_stride);
                while (bits == 0u && wi < nwords) {
                    bits = words[wi];
                    const uint32_t rem = nblk_lim - wi * 32u;
                    if (rem < 32u) bits &= (1u << rem) - 1u;
                    ++wi;
                }
                if (bits != 0u) {
                    blk = (wi - 1u) * 32u +
                          static_cast<uint32_t>(__ffs(static_cast<int>(bits)) - 1);
                    bits &= bits - 1u;
                }
            }
            if (blk == 0xFFFFFFFFu) break;

            const uint32_t page = blk / bpg;
            if (page >= a.block_table_stride) continue;
            const uint32_t phys =
                a.block_tables[static_cast<std::size_t>(slot) * a.block_table_stride + page];
            if (phys >= a.num_pages) continue;

            const uint32_t vram_pages =
                (DType == KVCacheDType::ROTG4 && tier.vram_num_pages != 0u) ? tier.vram_num_pages : a.num_pages;
            const std::size_t vecs_per_layer =
                static_cast<std::size_t>(vram_pages) * a.page_tokens * a.kv_heads;
            const std::size_t host_vecs_per_layer =
                static_cast<std::size_t>(tier.host_num_pages) * a.page_tokens * a.kv_heads;
            const uint32_t k_slot_bytes =
                (DType == KVCacheDType::ROTG4) ? rotg4_k_slot_bytes(rotg4_format) : 0u;
            const uint8_t* k_pool_layer = [&]() -> const uint8_t* {
                if constexpr (DType == KVCacheDType::ROTG4) {
                    return k_pool + static_cast<std::size_t>(a.layer) * vecs_per_layer * k_slot_bytes;
                } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                    return k_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer;
                } else {
                    return k_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer * sizeof(bf16);
                }
            }();
            const uint8_t* v_pool_layer = [&]() -> const uint8_t* {
                if constexpr (DType == KVCacheDType::ROTG4) {
                    return v_pool + static_cast<std::size_t>(a.layer) * vecs_per_layer * kWmmaVSlotBytes4;
                } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                    return v_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer;
                } else {
                    return v_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer * sizeof(bf16);
                }
            }();
            const uint8_t* k_host_layer = (DType == KVCacheDType::ROTG4 && tier.k_host_pool != nullptr)
                ? (tier.k_host_pool + static_cast<std::size_t>(a.layer) * host_vecs_per_layer * k_slot_bytes)
                : nullptr;
            const uint8_t* v_host_layer = (DType == KVCacheDType::ROTG4 && tier.v_host_pool != nullptr)
                ? (tier.v_host_pool + static_cast<std::size_t>(a.layer) * host_vecs_per_layer * kWmmaVSlotBytes4)
                : nullptr;
            const float* k_scale_layer = (DType == KVCacheDType::FP8_E4M3)
                ? (k_scales + static_cast<std::size_t>(a.layer) * vecs_per_layer)
                : nullptr;
            const float* v_scale_layer = (DType == KVCacheDType::FP8_E4M3)
                ? (v_scales + static_cast<std::size_t>(a.layer) * vecs_per_layer)
                : nullptr;

#pragma nounroll
            for (uint32_t c = 0u; c < kR; ++c) {
                const uint32_t tpos = blk * kR + c;
                if (tpos >= vis) break;
                const uint32_t toff = (blk % bpg) * kR + c;
                float kx[8];
                if constexpr (DType == KVCacheDType::ROTG4) {
                    const bool use_sink =
                        (rotg4_format.sink_tokens > 0u) && (tpos < rotg4_format.sink_tokens) &&
                        (page_sink_ids != nullptr) && (sink_slots > 0u) &&
                        (toff < sink_slot_tokens) && (k_sink_pool != nullptr);
                    const uint32_t sid = use_sink ? page_sink_ids[phys] : 0xFFFFFFFFu;
                    if (sid < sink_slots) {
                        const std::size_t soff =
                            ((static_cast<std::size_t>(a.layer) * sink_slots + sid) *
                                 sink_slot_tokens + toff) * (a.kv_heads * kD) +
                            static_cast<std::size_t>(h_kv) * kD + dim_base;
#pragma unroll
                        for (uint32_t d = 0u; d < 8u; ++d)
                            kx[d] = __half2float(__ushort_as_half(k_sink_pool[soff + d]));
                    } else {
                        const uint8_t* k_slot_ptr = rotg4_tiered_slot_ptr(
                            k_pool_layer, k_host_layer, phys, vram_pages,
                            a.page_tokens, toff, a.kv_heads, h_kv, k_slot_bytes);
                        rot::decode_rotg4_rot8(
                            k_slot_ptr, rotg4_format.k_bits, lane, kx);
                    }
                } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                    const std::size_t elem =
                        static_cast<std::size_t>(phys) * a.elems_per_page +
                        static_cast<std::size_t>(toff) * a.elems_per_token +
                        static_cast<std::size_t>(h_kv) * kD + dim_base;
                    const std::size_t sc_idx =
                        (static_cast<std::size_t>(phys) * a.page_tokens + toff) *
                            a.kv_heads + h_kv;
                    const uint2 raw = *reinterpret_cast<const uint2*>(k_pool_layer + elem);
                    const float sc = k_scale_layer[sc_idx];
                    const auto lo0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.x), false);
                    const auto hi0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.x), true);
                    const auto lo1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.y), false);
                    const auto hi1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.y), true);
                    kx[0] = lo0[0] * sc; kx[1] = lo0[1] * sc;
                    kx[2] = hi0[0] * sc; kx[3] = hi0[1] * sc;
                    kx[4] = lo1[0] * sc; kx[5] = lo1[1] * sc;
                    kx[6] = hi1[0] * sc; kx[7] = hi1[1] * sc;
                } else {
                    const std::size_t elem =
                        static_cast<std::size_t>(phys) * a.elems_per_page +
                        static_cast<std::size_t>(toff) * a.elems_per_token +
                        static_cast<std::size_t>(h_kv) * kD + dim_base;
                    const uint4 raw =
                        *reinterpret_cast<const uint4*>(k_pool_layer + elem * sizeof(bf16));
                    const bf16* kp_b = reinterpret_cast<const bf16*>(&raw);
#pragma unroll
                    for (uint32_t d = 0u; d < 8u; ++d) kx[d] = __bfloat162float(kp_b[d]);
                }
                float dot = 0.0f;
#pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) dot = fmaf(qx[d], kx[d], dot);
                dot += __shfl_xor(dot, 16, 32);
                dot += __shfl_xor(dot, 8, 32);
                dot += __shfl_xor(dot, 4, 32);
                dot += __shfl_xor(dot, 2, 32);
                dot += __shfl_xor(dot, 1, 32);

                const float m_new = fmaxf(m_ex, dot);
                const float alpha = (m_ex == -INFINITY)
                    ? 0.0f
                    : (m_ex == m_new ? 1.0f : __expf(m_ex - m_new));
                const float p = (dot == m_new)
                    ? 1.0f
                    : (dot < m_new ? __expf(dot - m_new) : 0.0f);
                m_ex = m_new;
                l_ex = l_ex * alpha + p;
#pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) acc[d] *= alpha;
                if (p != 0.0f) {
                    float vx[8];
                    wmma_decode_v8_f32_exact<DType>(
                        a, v_pool_layer, v_host_layer, vram_pages, v_scale_layer, v_sink_pool,
                        page_sink_ids, sink_slots, sink_slot_tokens,
                        rotg4_format, h_kv, phys, toff, tpos, dim_base, vx);
#pragma unroll
                    for (uint32_t d = 0u; d < 8u; ++d) acc[d] = fmaf(p, vx[d], acc[d]);
                }
            }
        }

        if constexpr (DType == KVCacheDType::ROTG4) {
            rot::wht32_warp(acc, lane);
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) acc[d] = wmma_apply_sign_xor(acc[d], dim_base + d, rot::kSaltVO);
        }
        const float inv = l_ex > 0.0f ? 1.0f / l_ex : 0.0f;
#pragma unroll
        for (uint32_t d = 0u; d < 8u; ++d) dst[d] = acc[d] * inv;
    }
}

#endif

template <KVCacheDType DType, uint32_t QPerKv, bool kDense>
__global__ __launch_bounds__(32u, 1u) void qsa_sparse_prefill_wmma_kernel(
    PagedAttentionCommonArgs a,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool,
    const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    const int32_t* __restrict__ dense_blocks,
    const uint32_t* __restrict__ dense_counts,
    uint32_t dense_row_stride,
    const int32_t* __restrict__ union_len_filter = nullptr,
    const uint32_t* __restrict__ any_ov_fallback = nullptr,
    RotG4TierView tier = {}) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    if constexpr (DType == KVCacheDType::ROTG4) a.layer = 0u;
    if (any_ov_fallback != nullptr && *any_ov_fallback == 0u) return;
    __shared__ WmmaPrefillShared<DType, QPerKv, kDense> s;

    const uint32_t lane = threadIdx.x;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;
    const uint32_t kp = lane & 7u;
    const uint32_t sub4 = lane >> 3u;

    const uint32_t row = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    if (row >= a.rows || h_kv >= a.kv_heads) return;
    if (union_len_filter != nullptr && union_len_filter[row / kQsaUnion8TileRows] >= 0) return;

    bool any_need_exact = false;

    {
        const uint32_t seq_slot = a.row_sequence_slots[row];
        const bool slot_valid = seq_slot < a.max_sequences;
        const uint32_t vis = slot_valid ? (a.row_positions[row] + 1u) : 0u;
        const uint32_t* block_table =
            slot_valid
                ? (a.block_tables + static_cast<std::size_t>(seq_slot) * a.block_table_stride)
                : nullptr;

        if (slot_valid && vis > 0u) {
            const bf16* q_row = reinterpret_cast<const bf16*>(
                a.q + static_cast<std::size_t>(row) * a.q_row_stride +
                static_cast<std::size_t>(h_kv * QPerKv) * kD);
            if constexpr (DType == KVCacheDType::ROTG4) {
#pragma nounroll
                for (uint32_t h = 0u; h < QPerKv; ++h) {
                    const bf16* q_src = q_row + static_cast<std::size_t>(h) * kD;
                    const uint4 raw = *reinterpret_cast<const uint4*>(q_src + lane * 8u);
                    const bf16* qp = reinterpret_cast<const bf16*>(&raw);
                    float qx[8];
#pragma unroll
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        const float v = __bfloat162float(qp[d]);
                        qx[d] = wmma_apply_sign_xor(v, lane * 8u + d, rot::kSaltKQ);
                    }
                    rot::wht32_warp(qx, lane);
#pragma unroll
                    for (uint32_t d = 0u; d < 8u; ++d) {
                        if (!(fabsf(qx[d]) <= 65504.0f)) any_need_exact = true;
                    }
                    if (rotg4_format.k_bits == 4u) {
                        *reinterpret_cast<uint4*>(&s.q_lds[h][lane * 8u]) = make_uint4(
                            wmma_pack_f32x2_f16(qx[0], qx[2]),
                            wmma_pack_f32x2_f16(qx[4], qx[6]),
                            wmma_pack_f32x2_f16(qx[1], qx[3]),
                            wmma_pack_f32x2_f16(qx[5], qx[7]));
                    } else {
                        *reinterpret_cast<uint4*>(&s.q_lds[h][lane * 8u]) = make_uint4(
                            wmma_pack_f32x2_f16(qx[0], qx[1]),
                            wmma_pack_f32x2_f16(qx[2], qx[3]),
                            wmma_pack_f32x2_f16(qx[4], qx[5]),
                            wmma_pack_f32x2_f16(qx[6], qx[7]));
                    }
                }
            } else {
                uint32_t q_nf_bits = 0u;
#pragma nounroll
                for (uint32_t h = 0u; h < QPerKv; ++h) {
                    const bf16* q_src = q_row + static_cast<std::size_t>(h) * kD;
                    const uint4 r = *reinterpret_cast<const uint4*>(q_src + lane * 8u);
                    uint4 u;
                    u.x = wmma_bf16x2_to_f16x2_bits(r.x);
                    u.y = wmma_bf16x2_to_f16x2_bits(r.y);
                    u.z = wmma_bf16x2_to_f16x2_bits(r.z);
                    u.w = wmma_bf16x2_to_f16x2_bits(r.w);
                    q_nf_bits |= wmma_f16x2_nf_bit(u.x) | wmma_f16x2_nf_bit(u.y) |
                                 wmma_f16x2_nf_bit(u.z) | wmma_f16x2_nf_bit(u.w);
                    *reinterpret_cast<uint4*>(&s.q_lds[h][lane * 8u]) = u;
                }
                if (q_nf_bits != 0u) any_need_exact = true;
            }
            wmma_wave_lds_fence();
        }

        wf8_t o0 = wf8_t{}, o1 = wf8_t{}, o2 = wf8_t{}, o3 = wf8_t{};
        wf8_t o4 = wf8_t{}, o5 = wf8_t{}, o6 = wf8_t{}, o7 = wf8_t{};
        wf8_t o8 = wf8_t{}, o9 = wf8_t{}, o10 = wf8_t{}, o11 = wf8_t{};
        wf8_t o12 = wf8_t{}, o13 = wf8_t{}, o14 = wf8_t{}, o15 = wf8_t{};
        float m_ref = -INFINITY;
        float l_acc = 0.0f;

        if (slot_valid && vis > 0u) {
            const uint32_t bpg = a.page_tokens / kR;
            const uint64_t max_tbl = static_cast<uint64_t>(a.block_table_stride) * bpg;
            const uint32_t vram_pages =
                (DType == KVCacheDType::ROTG4 && tier.vram_num_pages != 0u) ? tier.vram_num_pages : a.num_pages;
            const std::size_t vecs_per_layer =
                static_cast<std::size_t>(vram_pages) * a.page_tokens * a.kv_heads;
            const std::size_t host_vecs_per_layer =
                static_cast<std::size_t>(tier.host_num_pages) * a.page_tokens * a.kv_heads;
            const uint32_t k_slot_bytes =
                (DType == KVCacheDType::ROTG4) ? rotg4_k_slot_bytes(rotg4_format) : 0u;
            const uint8_t* k_layer = [&]() -> const uint8_t* {
                if constexpr (DType == KVCacheDType::ROTG4) {
                    return k_pool + static_cast<std::size_t>(a.layer) * vecs_per_layer * k_slot_bytes;
                } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                    return k_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer;
                } else {
                    return k_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer * sizeof(bf16);
                }
            }();
            const uint8_t* v_layer = [&]() -> const uint8_t* {
                if constexpr (DType == KVCacheDType::ROTG4) {
                    return v_pool + static_cast<std::size_t>(a.layer) * vecs_per_layer * kWmmaVSlotBytes4;
                } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                    return v_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer;
                } else {
                    return v_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer * sizeof(bf16);
                }
            }();
            const uint8_t* k_host_layer = (DType == KVCacheDType::ROTG4 && tier.k_host_pool != nullptr)
                ? (tier.k_host_pool + static_cast<std::size_t>(a.layer) * host_vecs_per_layer * k_slot_bytes)
                : nullptr;
            const uint8_t* v_host_layer = (DType == KVCacheDType::ROTG4 && tier.v_host_pool != nullptr)
                ? (tier.v_host_pool + static_cast<std::size_t>(a.layer) * host_vecs_per_layer * kWmmaVSlotBytes4)
                : nullptr;
            const float* k_scale_layer = (DType == KVCacheDType::FP8_E4M3)
                ? (k_scales + static_cast<std::size_t>(a.layer) * vecs_per_layer)
                : nullptr;
            const float* v_scale_layer = (DType == KVCacheDType::FP8_E4M3)
                ? (v_scales + static_cast<std::size_t>(a.layer) * vecs_per_layer)
                : nullptr;

            const int32_t* d_ptr = kDense
                ? (dense_blocks + static_cast<std::size_t>(row) * dense_row_stride)
                : nullptr;
            const uint32_t max_blk_vis = qsa_visible_blocks<kDense>(vis, a.mask_blocks);
            const uint32_t blk_lim_init = max_blk_vis < max_tbl ? max_blk_vis : max_tbl;
            if (lane == 0u) {
                if constexpr (kDense) {
                    const uint32_t dc = dense_counts[row];
                    s.bm_st[0] = 0u;
                    s.bm_st[1] = dc < dense_row_stride ? dc : dense_row_stride;
                    s.bm_st[2] = blk_lim_init;
                    s.bm_st[3] = 0u;
                } else {
                    s.bm_st[0] = 0u;
                    s.bm_st[1] = 0u;
                    s.bm_st[2] = 0u;
                    s.bm_st[3] = 0u;
                }
            }
            wmma_wave_lds_fence();

            const float scale_log2e = a.scale * kWmmaLog2E;

            auto load_sv = [&](uint32_t slot, uint32_t ntl) -> wh8_t {
                const uint32_t oct = (ntl << 1u) | (lo >> 3u);
                const uint32_t d_in = lo & 7u;
                return wmma_u4_as_wh8(*reinterpret_cast<const uint4*>(
                    &s.u.sv[slot][oct * kWmmaSvOctetStride + d_in * kWmmaSvRowStride + 8u * hi]));
            };

            struct TileBlocks {
                uint32_t b0, b1, b2, b3;
                uint32_t p0, p1, p2, p3;
                uint32_t cnt;
            };

            auto fetch_tile = [&]() -> TileBlocks {
                TileBlocks t{0u, 0u, 0u, 0u, a.num_pages, a.num_pages, a.num_pages, a.num_pages, 0u};
                if constexpr (kDense) {
                    uint32_t d_idx = s.bm_st[0];
                    const uint32_t d_cnt = s.bm_st[1];
                    const uint32_t blk_lim = s.bm_st[2];
                    if (d_idx + 4u <= d_cnt) {
                        const uint32_t u0 = static_cast<uint32_t>(d_ptr[d_idx + 0u]);
                        const uint32_t u1 = static_cast<uint32_t>(d_ptr[d_idx + 1u]);
                        const uint32_t u2 = static_cast<uint32_t>(d_ptr[d_idx + 2u]);
                        const uint32_t u3 = static_cast<uint32_t>(d_ptr[d_idx + 3u]);
                        if (u0 < blk_lim && u1 < blk_lim && u2 < blk_lim && u3 < blk_lim) {
                            const uint32_t q0p = block_table[u0 / bpg];
                            const uint32_t q1p = block_table[u1 / bpg];
                            const uint32_t q2p = block_table[u2 / bpg];
                            const uint32_t q3p = block_table[u3 / bpg];
                            if (q0p < a.num_pages && q1p < a.num_pages &&
                                q2p < a.num_pages && q3p < a.num_pages) {
                                d_idx += 4u;
                                if (lane == 0u) s.bm_st[0] = d_idx;
                                wmma_wave_lds_fence();
                                t.b0 = u0; t.b1 = u1; t.b2 = u2; t.b3 = u3;
                                t.p0 = q0p; t.p1 = q1p; t.p2 = q2p; t.p3 = q3p;
                                t.cnt = 4u;
                                return t;
                            }
                        }
                    }
                    while (t.cnt < 4u && d_idx < d_cnt) {
                        const uint32_t blk = static_cast<uint32_t>(d_ptr[d_idx++]);
                        if (blk < blk_lim) {
                            const uint32_t phys = block_table[blk / bpg];
                            if (phys < a.num_pages) {
                                if (t.cnt == 0u) { t.b0 = blk; t.p0 = phys; }
                                else if (t.cnt == 1u) { t.b1 = blk; t.p1 = phys; }
                                else if (t.cnt == 2u) { t.b2 = blk; t.p2 = phys; }
                                else { t.b3 = blk; t.p3 = phys; }
                                ++t.cnt;
                            }
                        }
                    }
                    if (lane == 0u) s.bm_st[0] = d_idx;
                    wmma_wave_lds_fence();
                } else {
                    const uint32_t* mask_ptr = reinterpret_cast<const uint32_t*>(
                        a.block_mask + static_cast<std::size_t>(row) * a.mask_stride);
                    const uint32_t tot_blk = blk_lim_init;
                    const uint32_t tot_words = (tot_blk + 31u) / 32u;
                    uint32_t wbase = s.bm_st[0];
                    uint32_t active_lanes = s.bm_st[1];
                    uint32_t cur_bw = s.bm_st[2];
                    uint32_t cur_wbase_blk = s.bm_st[3];
                    while (t.cnt < 4u) {
                        while (cur_bw == 0u) {
                            while (active_lanes == 0u) {
                                if (wbase >= tot_words) break;
                                const uint32_t widx = wbase + lane;
                                uint32_t wl = 0u;
                                if (widx < tot_words) {
                                    const uint32_t rem = tot_blk - widx * 32u;
                                    const uint32_t keep =
                                        rem >= 32u ? 0xFFFFFFFFu : ((1u << rem) - 1u);
                                    wl = mask_ptr[widx] & keep;
                                }
                                s.bm_w[lane] = wl;
                                wmma_wave_lds_fence();
                                active_lanes = static_cast<uint32_t>(__ballot(wl != 0u));
                                wbase += 32u;
                            }
                            if (active_lanes == 0u) break;
                            const uint32_t src = static_cast<uint32_t>(__ffs(active_lanes) - 1);
                            active_lanes &= active_lanes - 1u;
                            cur_bw = s.bm_w[src];
                            cur_wbase_blk = (wbase - 32u + src) * 32u;
                        }
                        if (cur_bw == 0u) break;
                        const uint32_t bit = static_cast<uint32_t>(__ffs(cur_bw) - 1);
                        cur_bw &= cur_bw - 1u;
                        const uint32_t blk = cur_wbase_blk + bit;
                        const uint32_t page = blk / bpg;
                        const uint32_t phys =
                            page < a.block_table_stride ? block_table[page] : a.num_pages;
                        if (phys < a.num_pages) {
                            if (t.cnt == 0u) { t.b0 = blk; t.p0 = phys; }
                            else if (t.cnt == 1u) { t.b1 = blk; t.p1 = phys; }
                            else if (t.cnt == 2u) { t.b2 = blk; t.p2 = phys; }
                            else { t.b3 = blk; t.p3 = phys; }
                            ++t.cnt;
                        }
                    }
                    if (lane == 0u) {
                        s.bm_st[0] = wbase;
                        s.bm_st[1] = active_lanes;
                        s.bm_st[2] = cur_bw;
                        s.bm_st[3] = cur_wbase_blk;
                    }
                    wmma_wave_lds_fence();
                }
                return t;
            };

            while (true) {
                const TileBlocks cur = fetch_tile();
                if (cur.cnt == 0u) break;
                const uint32_t kb = lo >> 2u;
                const uint32_t kc = lo & 3u;
                const uint32_t raw_k_blk = wmma_sel4(kb, cur.b0, cur.b1, cur.b2, cur.b3);
                const uint32_t raw_k_phys = wmma_sel4(kb, cur.p0, cur.p1, cur.p2, cur.p3);
                const uint32_t raw_k_pos = raw_k_blk * kR + kc;
                const bool k_tok_valid = (kb < cur.cnt) && (raw_k_pos < vis);
                const uint32_t vtok_mask =
                    static_cast<uint32_t>(__ballot(k_tok_valid)) & 0xFFFFu;

                const uint32_t off0_safe = (cur.b0 % bpg) * kR;
                const uint32_t k_phys = k_tok_valid ? raw_k_phys : cur.p0;
                const uint32_t k_off_c = k_tok_valid ? ((raw_k_blk % bpg) * kR + kc) : off0_safe;
                const uint32_t k_pos = k_tok_valid ? raw_k_pos : (cur.b0 * kR);

                const uint32_t k0 = 2u * kp;
                const uint32_t k1 = 2u * kp + 1u;
                const uint32_t vb = kp >> 1u;
                const uint32_t vc0 = (kp & 1u) * 2u;
                const uint32_t raw_v_blk = wmma_sel4(vb, cur.b0, cur.b1, cur.b2, cur.b3);
                const uint32_t raw_v_phys = wmma_sel4(vb, cur.p0, cur.p1, cur.p2, cur.p3);
                const bool v0_ok = ((vtok_mask >> k0) & 1u) != 0u;
                const bool v1_ok = ((vtok_mask >> k1) & 1u) != 0u;
                const uint32_t v_phys0 = v0_ok ? raw_v_phys : cur.p0;
                const uint32_t v_phys1 = v1_ok ? raw_v_phys : cur.p0;
                const uint32_t v_off0 = v0_ok ? ((raw_v_blk % bpg) * kR + vc0) : off0_safe;
                const uint32_t v_off1 = v1_ok ? ((raw_v_blk % bpg) * kR + vc0 + 1u) : off0_safe;

                auto load_q_frag = [&](uint32_t g, uint32_t sub) -> wh8_t {
                    return (lo < QPerKv)
                        ? wmma_u4_as_wh8(*reinterpret_cast<const uint4*>(
                              &s.q_lds[lo][32u * g + 16u * hi + 8u * sub]))
                        : wh8_t{};
                };

                float k_svec_me = scale_log2e;
                wf8_t s_acc = wf8_t{};
                uint32_t va[8];
                uint32_t vb_r[8];

                if constexpr (DType == KVCacheDType::ROTG4) {
                    uint32_t sid = 0xFFFFFFFFu;
                    if (k_tok_valid && (rotg4_format.sink_tokens > 0u) &&
                        (k_pos < rotg4_format.sink_tokens) &&
                        (page_sink_ids != nullptr) && (sink_slots > 0u) &&
                        (k_off_c < sink_slot_tokens)) {
                        sid = page_sink_ids[k_phys];
                    }
                    const bool k_use_sink =
                        k_tok_valid && (sid < sink_slots) && (k_sink_pool != nullptr);
                    const bool v_use_sink =
                        k_tok_valid && (sid < sink_slots) && (v_sink_pool != nullptr);
                    const uint8_t* k_slot = rotg4_tiered_slot_ptr(
                        k_layer, k_host_layer, k_phys, vram_pages,
                        a.page_tokens, k_off_c, a.kv_heads, h_kv, k_slot_bytes);
                    const uint8_t* v_slot_k = rotg4_tiered_slot_ptr(
                        v_layer, v_host_layer, k_phys, vram_pages,
                        a.page_tokens, k_off_c, a.kv_heads, h_kv, kWmmaVSlotBytes4);
                    const uint32_t kbits = rotg4_format.k_bits;
                    const bool k_fast_4bit = (kbits == 4u) && !__any(k_use_sink);

                    if (k_fast_4bit) [[likely]] {
                        uint2 kw[8];
#pragma unroll
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            kw[g] = *reinterpret_cast<const uint2*>(k_slot + 16u * g + 8u * hi);
                        }
                        const uint64_t khdr = rot::load_rotg4_hdr(k_slot, k_slot_bytes);
                        const uint64_t vhdr_me = (hi == 0u)
                            ? rot::load_rotg4_hdr(v_slot_k, kWmmaVSlotBytes4)
                            : 0ull;
                        __builtin_amdgcn_sched_barrier(0);
                        const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
                        k_svec_me = scale_log2e * rot::unpack_rotg4_eff_svec(khdr);
                        if (hi == 0u) {
                            s.tok_sink_id[lo] = v_use_sink ? sid : 0xFFFFFFFFu;
                            s.v_hdr[lo] = v_use_sink ? 0ull : vhdr_me;
                            s.v_svec[lo] = !k_tok_valid
                                ? 0.0f
                                : (v_use_sink ? 1.0f : rot::unpack_rotg4_eff_svec(vhdr_me));
                        }
                        const uint32_t k_lo03 = (kmode != 0u) ? kM4Lo03 : kG4Lo03;
                        const uint32_t k_lo47 = (kmode != 0u) ? kM4Lo47 : kG4Lo47;
                        const uint32_t k_hi03 = (kmode != 0u) ? kM4Hi03 : kG4Hi03;
                        const uint32_t k_hi47 = (kmode != 0u) ? kM4Hi47 : kG4Hi47;
                        const float k_rg_mul = (kmode != 0u) ? 1.0f : rot::kInv63;
#pragma unroll
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            const _Float16 sh = static_cast<_Float16>(
                                static_cast<float>(rot::unpack_rotg4_rg(khdr, g)) * k_rg_mul);
                            const wh2_t s2 = {sh, sh};
                            s_acc = wmma_f16_16x16x16(
                                wmma_decode_rotg4_word_4bit_vperm(
                                    kw[g].x, s2, k_lo03, k_lo47, k_hi03, k_hi47),
                                load_q_frag(g, 0u), s_acc);
                            s_acc = wmma_f16_16x16x16(
                                wmma_decode_rotg4_word_4bit_vperm(
                                    kw[g].y, s2, k_lo03, k_lo47, k_hi03, k_hi47),
                                load_q_frag(g, 1u), s_acc);
                        }
                    } else {
                        const uint64_t khdr = rot::load_rotg4_hdr(k_slot, k_slot_bytes);
                        const uint64_t vhdr_me = (hi == 0u)
                            ? rot::load_rotg4_hdr(v_slot_k, kWmmaVSlotBytes4)
                            : 0ull;
                        const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
                        k_svec_me = scale_log2e *
                                    (k_use_sink ? 1.0f : rot::unpack_rotg4_eff_svec(khdr));
                        if (hi == 0u) {
                            s.tok_sink_id[lo] = v_use_sink ? sid : 0xFFFFFFFFu;
                            s.v_hdr[lo] = v_use_sink ? 0ull : vhdr_me;
                            s.v_svec[lo] = !k_tok_valid
                                ? 0.0f
                                : (v_use_sink ? 1.0f : rot::unpack_rotg4_eff_svec(vhdr_me));
                        }
                        const uint16_t* k_sink_tok = k_use_sink
                            ? (k_sink_pool +
                               ((static_cast<std::size_t>(a.layer) * sink_slots + sid) *
                                    sink_slot_tokens + k_off_c) * (a.kv_heads * kD) +
                               static_cast<std::size_t>(h_kv) * kD)
                            : nullptr;
#pragma nounroll
                        for (uint32_t g = 0u; g < 8u; ++g) {
                            wh8_t kf0 = wh8_t{}, kf1 = wh8_t{};
                            if (k_sink_tok != nullptr) {
                                const uint4 s0 = *reinterpret_cast<const uint4*>(k_sink_tok + 32u * g + 16u * hi);
                                const uint4 s1 = *reinterpret_cast<const uint4*>(k_sink_tok + 32u * g + 16u * hi + 8u);
                                kf0 = (kbits == 4u) ? wmma_pack_eo_f16x8(s0) : wmma_u4_as_wh8(s0);
                                kf1 = (kbits == 4u) ? wmma_pack_eo_f16x8(s1) : wmma_u4_as_wh8(s1);
                            } else {
                                const uint2 w = *reinterpret_cast<const uint2*>(k_slot + 16u * g + 8u * hi);
                                const uint32_t rg = rot::unpack_rotg4_rg(khdr, g);
                                const _Float16 sh = static_cast<_Float16>(
                                    kmode != 0u ? static_cast<float>(rg)
                                                : (static_cast<float>(rg) * rot::kInv63));
                                const wh2_t s2 = {sh, sh};
                                const uint32_t msb16 = (kbits == 5u)
                                    ? (reinterpret_cast<const uint32_t*>(k_slot + 128u)[g] >> (16u * hi))
                                    : 0u;
                                kf0 = wmma_decode_rotg4_word_wh8(w.x, kmode, kbits, msb16 & 0xFFu, s2);
                                kf1 = wmma_decode_rotg4_word_wh8(w.y, kmode, kbits, (msb16 >> 8u) & 0xFFu, s2);
                            }
                            s_acc = wmma_f16_16x16x16(kf0, load_q_frag(g, 0u), s_acc);
                            s_acc = wmma_f16_16x16x16(kf1, load_q_frag(g, 1u), s_acc);
                        }
                    }
                    const uint8_t* vp0 = rotg4_tiered_slot_ptr(
                        v_layer, v_host_layer, v_phys0, vram_pages,
                        a.page_tokens, v_off0, a.kv_heads, h_kv, kWmmaVSlotBytes4);
                    const uint8_t* vp1 = rotg4_tiered_slot_ptr(
                        v_layer, v_host_layer, v_phys1, vram_pages,
                        a.page_tokens, v_off1, a.kv_heads, h_kv, kWmmaVSlotBytes4);
#pragma unroll
                    for (uint32_t g = 0u; g < 8u; ++g) {
                        va[g] = *reinterpret_cast<const uint32_t*>(vp0 + 16u * g + 4u * sub4);
                        vb_r[g] = *reinterpret_cast<const uint32_t*>(vp1 + 16u * g + 4u * sub4);
                    }
                    wmma_wave_lds_fence();
                    __builtin_amdgcn_sched_barrier(0);
                } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                    const std::size_t elem =
                        static_cast<std::size_t>(k_phys) * a.elems_per_page +
                        static_cast<std::size_t>(k_off_c) * a.elems_per_token +
                        static_cast<std::size_t>(h_kv) * kD;
                    const std::size_t sc_idx =
                        (static_cast<std::size_t>(k_phys) * a.page_tokens + k_off_c) *
                            a.kv_heads + h_kv;
                    const uint8_t* k_tok_ptr = k_layer + elem;
                    k_svec_me = scale_log2e * k_scale_layer[sc_idx];
                    auto cvt_u2 = [](uint32_t w0, uint32_t w1) -> wh8_t {
                        const auto a0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w0), false);
                        const auto a1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w0), true);
                        const auto b0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w1), false);
                        const auto b1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w1), true);
                        uint4 u;
                        u.x = wmma_pack_f32x2_f16(a0[0], a0[1]);
                        u.y = wmma_pack_f32x2_f16(a1[0], a1[1]);
                        u.z = wmma_pack_f32x2_f16(b0[0], b0[1]);
                        u.w = wmma_pack_f32x2_f16(b1[0], b1[1]);
                        return wmma_u4_as_wh8(u);
                    };
                    auto run_k_fp8_quad = [&](uint32_t g_base) {
                        const uint4 r0 = *reinterpret_cast<const uint4*>(k_tok_ptr + 32u * (g_base + 0u) + 16u * hi);
                        const uint4 r1 = *reinterpret_cast<const uint4*>(k_tok_ptr + 32u * (g_base + 1u) + 16u * hi);
                        const uint4 r2 = *reinterpret_cast<const uint4*>(k_tok_ptr + 32u * (g_base + 2u) + 16u * hi);
                        const uint4 r3 = *reinterpret_cast<const uint4*>(k_tok_ptr + 32u * (g_base + 3u) + 16u * hi);
                        __builtin_amdgcn_sched_barrier(0);
                        s_acc = wmma_f16_16x16x16(cvt_u2(r0.x, r0.y), load_q_frag(g_base + 0u, 0u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_u2(r0.z, r0.w), load_q_frag(g_base + 0u, 1u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_u2(r1.x, r1.y), load_q_frag(g_base + 1u, 0u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_u2(r1.z, r1.w), load_q_frag(g_base + 1u, 1u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_u2(r2.x, r2.y), load_q_frag(g_base + 2u, 0u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_u2(r2.z, r2.w), load_q_frag(g_base + 2u, 1u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_u2(r3.x, r3.y), load_q_frag(g_base + 3u, 0u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_u2(r3.z, r3.w), load_q_frag(g_base + 3u, 1u), s_acc);
                        __builtin_amdgcn_sched_barrier(0);
                    };
                    run_k_fp8_quad(0u);
                    run_k_fp8_quad(4u);
                } else {
                    const std::size_t elem =
                        static_cast<std::size_t>(k_phys) * a.elems_per_page +
                        static_cast<std::size_t>(k_off_c) * a.elems_per_token +
                        static_cast<std::size_t>(h_kv) * kD;
                    const uint8_t* k_tok_ptr = k_layer + elem * sizeof(bf16);
                    uint32_t k_nf_bits = 0u;
                    auto cvt_bf = [&](uint4 r) -> wh8_t {
                        uint4 u;
                        u.x = wmma_bf16x2_to_f16x2_bits(r.x);
                        u.y = wmma_bf16x2_to_f16x2_bits(r.y);
                        u.z = wmma_bf16x2_to_f16x2_bits(r.z);
                        u.w = wmma_bf16x2_to_f16x2_bits(r.w);
                        k_nf_bits |= wmma_f16x2_nf_bit(u.x) | wmma_f16x2_nf_bit(u.y) |
                                     wmma_f16x2_nf_bit(u.z) | wmma_f16x2_nf_bit(u.w);
                        return wmma_u4_as_wh8(u);
                    };
                    auto run_k_bf16_pair = [&](uint32_t g_base) {
                        const uint4 r0 = *reinterpret_cast<const uint4*>(k_tok_ptr + (32u * g_base + 16u * hi) * sizeof(bf16));
                        const uint4 r1 = *reinterpret_cast<const uint4*>(k_tok_ptr + (32u * g_base + 16u * hi + 8u) * sizeof(bf16));
                        const uint4 r2 = *reinterpret_cast<const uint4*>(k_tok_ptr + (32u * (g_base + 1u) + 16u * hi) * sizeof(bf16));
                        const uint4 r3 = *reinterpret_cast<const uint4*>(k_tok_ptr + (32u * (g_base + 1u) + 16u * hi + 8u) * sizeof(bf16));
                        __builtin_amdgcn_sched_barrier(0);
                        s_acc = wmma_f16_16x16x16(cvt_bf(r0), load_q_frag(g_base + 0u, 0u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_bf(r1), load_q_frag(g_base + 0u, 1u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_bf(r2), load_q_frag(g_base + 1u, 0u), s_acc);
                        s_acc = wmma_f16_16x16x16(cvt_bf(r3), load_q_frag(g_base + 1u, 1u), s_acc);
                        __builtin_amdgcn_sched_barrier(0);
                    };
                    run_k_bf16_pair(0u);
                    run_k_bf16_pair(2u);
                    run_k_bf16_pair(4u);
                    run_k_bf16_pair(6u);
                    if (k_nf_bits != 0u) any_need_exact = true;
                }

                float sc[8];
                float tile_max = -INFINITY;
                const bool q_active = lo < QPerKv;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t tok = 8u * hi + e;
                    const bool vtok = q_active && (((vtok_mask >> tok) & 1u) != 0u);
                    float ks_e = scale_log2e;
                    if constexpr (DType != KVCacheDType::BF16) {
                        ks_e = __shfl(k_svec_me, static_cast<int>(tok), 32);
                    }
                    const float val = vtok ? (s_acc[e] * ks_e) : -INFINITY;
                    sc[e] = val;
                    tile_max = fmaxf(tile_max, val);
                }
                tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, 32));
                if (q_active && !isfinite(tile_max) && tile_max != -INFINITY) {
                    any_need_exact = true;
                }

                const bool need_init = (m_ref == -INFINITY) && (tile_max > -INFINITY);
                const bool need_grow = (m_ref != -INFINITY) && (tile_max > m_ref + 4.0f);
                float alpha = 1.0f;
                if (need_init) {
                    m_ref = tile_max;
                } else if (need_grow) {
                    alpha = exp2f(m_ref - tile_max);
                    l_acc *= alpha;
                    m_ref = tile_max;
                }
                if (__any(need_grow)) {
                    const wf8_t av = {alpha, alpha, alpha, alpha, alpha, alpha, alpha, alpha};
                    o0 *= av; o1 *= av; o2 *= av; o3 *= av;
                    o4 *= av; o5 *= av; o6 *= av; o7 *= av;
                    o8 *= av; o9 *= av; o10 *= av; o11 *= av;
                    o12 *= av; o13 *= av; o14 *= av; o15 *= av;
                }

                float p_sum = 0.0f;
                wh8_t p_frag = wh8_t{};
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float se = sc[e];
                    const float pe = (se > -3.0e38f) ? exp2f(se - m_ref) : 0.0f;
                    p_sum += pe;
                    p_frag[e] = static_cast<_Float16>(pe);
                }
                p_sum += __shfl_xor(p_sum, 16, 32);
                l_acc += p_sum;

                const uint32_t sv_off = sub4 * kWmmaSvOctetStride;

                if constexpr (DType == KVCacheDType::ROTG4) {
                    const uint32_t sid0 = v0_ok ? s.tok_sink_id[k0] : 0xFFFFFFFFu;
                    const uint32_t sid1 = v1_ok ? s.tok_sink_id[k1] : 0xFFFFFFFFu;
                    const bool sink0 = v0_ok && (sid0 < sink_slots);
                    const bool sink1 = v1_ok && (sid1 < sink_slots);
                    const uint64_t hdr0 = (v0_ok && !sink0) ? s.v_hdr[k0] : 0ull;
                    const uint64_t hdr1 = (v1_ok && !sink1) ? s.v_hdr[k1] : 0ull;
                    const uint32_t m0 = (v0_ok && !sink0) ? rot::unpack_rotg4_mode(hdr0) : 0u;
                    const uint32_t m1 = (v1_ok && !sink1) ? rot::unpack_rotg4_mode(hdr1) : 0u;
                    const float vs0 = (v0_ok && !sink0)
                        ? (s.v_svec[k0] * (m0 != 0u ? 1.0f : rot::kInv63))
                        : 0.0f;
                    const float vs1 = (v1_ok && !sink1)
                        ? (s.v_svec[k1] * (m1 != 0u ? 1.0f : rot::kInv63))
                        : 0.0f;
                    const bool slow_path = __any(sink0 || sink1);
                    const uint32_t v0_lo03 = (m0 != 0u) ? kM4Lo03 : kG4Lo03;
                    const uint32_t v0_lo47 = (m0 != 0u) ? kM4Lo47 : kG4Lo47;
                    const uint32_t v0_hi03 = (m0 != 0u) ? kM4Hi03 : kG4Hi03;
                    const uint32_t v0_hi47 = (m0 != 0u) ? kM4Hi47 : kG4Hi47;
                    const uint32_t v1_lo03 = (m1 != 0u) ? kM4Lo03 : kG4Lo03;
                    const uint32_t v1_lo47 = (m1 != 0u) ? kM4Lo47 : kG4Lo47;
                    const uint32_t v1_hi03 = (m1 != 0u) ? kM4Hi03 : kG4Hi03;
                    const uint32_t v1_hi47 = (m1 != 0u) ? kM4Hi47 : kG4Hi47;

                    auto store_v_g = [&](uint32_t g, uint32_t slot) {
                        uint16_t* dst_o = &s.u.sv[slot][sv_off];
                        const float ef0 = static_cast<float>(rot::unpack_rotg4_rg(hdr0, g)) * vs0;
                        const float ef1 = static_cast<float>(rot::unpack_rotg4_rg(hdr1, g)) * vs1;
                        if ((!isfinite(ef0) || fabsf(ef0) > 4000.0f) ||
                            (!isfinite(ef1) || fabsf(ef1) > 4000.0f)) {
                            any_need_exact = true;
                        }
                        if (!slow_path) [[likely]] {
                            wmma_store_sv_octet_4bit_vperm(
                                dst_o, kp, va[g], vb_r[g],
                                wh2_t{static_cast<_Float16>(ef0), static_cast<_Float16>(ef1)},
                                v0_lo03, v0_lo47, v0_hi03, v0_hi47,
                                v1_lo03, v1_lo47, v1_hi03, v1_hi47);
                        } else {
                            const _Float16 sh0 = static_cast<_Float16>(ef0);
                            const _Float16 sh1 = static_cast<_Float16>(ef1);
                            const uint32_t sink_tok_stride = a.kv_heads * kD;
                            const uint16_t* sp0 = sink0
                                ? (v_sink_pool +
                                   ((static_cast<std::size_t>(a.layer) * sink_slots + sid0) *
                                        sink_slot_tokens + v_off0) * sink_tok_stride +
                                   static_cast<std::size_t>(h_kv) * kD + 32u * g + 8u * sub4)
                                : nullptr;
                            const uint16_t* sp1 = sink1
                                ? (v_sink_pool +
                                   ((static_cast<std::size_t>(a.layer) * sink_slots + sid1) *
                                        sink_slot_tokens + v_off1) * sink_tok_stride +
                                   static_cast<std::size_t>(h_kv) * kD + 32u * g + 8u * sub4)
                                : nullptr;
                            wmma_store_sv_octet_rotg4_slow(
                                dst_o, kp, v0_ok, v1_ok, sink0, sink1, sp0, sp1,
                                va[g], vb_r[g], m0, m1, wh2_t{sh0, sh0}, wh2_t{sh1, sh1}, any_need_exact);
                        }
                    };

                    auto run_v_pair = [&](uint32_t gb, wf8_t& oa, wf8_t& ob, wf8_t& oc, wf8_t& od) {
                        store_v_g(gb + 0u, 0u);
                        store_v_g(gb + 1u, 1u);
                        wmma_wave_lds_fence();
                        const wh8_t f0 = load_sv(0u, 0u);
                        const wh8_t f1 = load_sv(0u, 1u);
                        oa = wmma_f16_16x16x16(f0, p_frag, oa);
                        ob = wmma_f16_16x16x16(f1, p_frag, ob);
                        const wh8_t f2 = load_sv(1u, 0u);
                        const wh8_t f3 = load_sv(1u, 1u);
                        oc = wmma_f16_16x16x16(f2, p_frag, oc);
                        od = wmma_f16_16x16x16(f3, p_frag, od);
                        if (gb < 6u) wmma_wave_lds_fence();
                    };
                    run_v_pair(0u, o0, o1, o2, o3);
                    run_v_pair(2u, o4, o5, o6, o7);
                    run_v_pair(4u, o8, o9, o10, o11);
                    run_v_pair(6u, o12, o13, o14, o15);
                } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
                    const uint8_t* vp0 =
                        v_layer +
                        static_cast<std::size_t>(v_phys0) * a.elems_per_page +
                        static_cast<std::size_t>(v_off0) * a.elems_per_token +
                        static_cast<std::size_t>(h_kv) * kD;
                    const uint8_t* vp1 =
                        v_layer +
                        static_cast<std::size_t>(v_phys1) * a.elems_per_page +
                        static_cast<std::size_t>(v_off1) * a.elems_per_token +
                        static_cast<std::size_t>(h_kv) * kD;
                    const float vsc0 = v0_ok
                        ? v_scale_layer[(static_cast<std::size_t>(v_phys0) * a.page_tokens + v_off0) *
                                            a.kv_heads + h_kv]
                        : 0.0f;
                    const float vsc1 = v1_ok
                        ? v_scale_layer[(static_cast<std::size_t>(v_phys1) * a.page_tokens + v_off1) *
                                            a.kv_heads + h_kv]
                        : 0.0f;
                    if (!isfinite(vsc0) || !isfinite(vsc1)) any_need_exact = true;
                    uint32_t v_nf_bits = 0u;
                    auto load_run_fp8_one = [&](uint32_t g, uint32_t slot, wf8_t& oa, wf8_t& ob) {
                        const uint2 a0 = *reinterpret_cast<const uint2*>(vp0 + 32u * g + 8u * sub4);
                        const uint2 b0 = *reinterpret_cast<const uint2*>(vp1 + 32u * g + 8u * sub4);
                        wmma_store_sv_octet_fp8(&s.u.sv[slot][sv_off], kp, a0, b0, vsc0, vsc1, v0_ok, v1_ok, v_nf_bits);
                        wmma_wave_lds_fence();
                        oa = wmma_f16_16x16x16(load_sv(slot, 0u), p_frag, oa);
                        ob = wmma_f16_16x16x16(load_sv(slot, 1u), p_frag, ob);
                        __builtin_amdgcn_sched_barrier(0);
                    };
                    load_run_fp8_one(0u, 0u, o0, o1);
                    load_run_fp8_one(1u, 1u, o2, o3);
                    load_run_fp8_one(2u, 0u, o4, o5);
                    load_run_fp8_one(3u, 1u, o6, o7);
                    load_run_fp8_one(4u, 0u, o8, o9);
                    load_run_fp8_one(5u, 1u, o10, o11);
                    load_run_fp8_one(6u, 0u, o12, o13);
                    load_run_fp8_one(7u, 1u, o14, o15);
                    wmma_wave_lds_fence();
                    if (v_nf_bits != 0u) any_need_exact = true;
                } else {
                    const uint8_t* vp0 =
                        v_layer +
                        (static_cast<std::size_t>(v_phys0) * a.elems_per_page +
                         static_cast<std::size_t>(v_off0) * a.elems_per_token +
                         static_cast<std::size_t>(h_kv) * kD) * sizeof(bf16);
                    const uint8_t* vp1 =
                        v_layer +
                        (static_cast<std::size_t>(v_phys1) * a.elems_per_page +
                         static_cast<std::size_t>(v_off1) * a.elems_per_token +
                         static_cast<std::size_t>(h_kv) * kD) * sizeof(bf16);
                    uint32_t v_nf_bits = 0u;
                    auto load_run_bf16_one = [&](uint32_t g, uint32_t slot, wf8_t& oa, wf8_t& ob) {
                        const uint4 a0 = *reinterpret_cast<const uint4*>(vp0 + (32u * g + 8u * sub4) * sizeof(bf16));
                        const uint4 b0 = *reinterpret_cast<const uint4*>(vp1 + (32u * g + 8u * sub4) * sizeof(bf16));
                        wmma_store_sv_octet_bf16(&s.u.sv[slot][sv_off], kp, a0, b0, v_nf_bits);
                        wmma_wave_lds_fence();
                        oa = wmma_f16_16x16x16(load_sv(slot, 0u), p_frag, oa);
                        ob = wmma_f16_16x16x16(load_sv(slot, 1u), p_frag, ob);
                        __builtin_amdgcn_sched_barrier(0);
                    };
                    load_run_bf16_one(0u, 0u, o0, o1);
                    load_run_bf16_one(1u, 1u, o2, o3);
                    load_run_bf16_one(2u, 0u, o4, o5);
                    load_run_bf16_one(3u, 1u, o6, o7);
                    load_run_bf16_one(4u, 0u, o8, o9);
                    load_run_bf16_one(5u, 1u, o10, o11);
                    load_run_bf16_one(6u, 0u, o12, o13);
                    load_run_bf16_one(7u, 1u, o14, o15);
                    wmma_wave_lds_fence();
                    if (v_nf_bits != 0u) any_need_exact = true;
                }
            }
        }

        const float inv_l = (l_acc > 0.0f) ? (1.0f / l_acc) : 0.0f;
        auto store_tile_f32 = [&](float* base, uint32_t nt, wf8_t ov) {
            float* dst = base + nt * 16u + 8u * hi;
            *reinterpret_cast<float4*>(dst) = make_float4(
                ov[0] * inv_l, ov[1] * inv_l, ov[2] * inv_l, ov[3] * inv_l);
            *reinterpret_cast<float4*>(dst + 4u) = make_float4(
                ov[4] * inv_l, ov[5] * inv_l, ov[6] * inv_l, ov[7] * inv_l);
        };

        if constexpr (DType == KVCacheDType::ROTG4) {
            for (uint32_t h_out = 0u; h_out < QPerKv; ++h_out) {
                if (lo == h_out) {
                    float* dst_s = &s.u.out_stage[0];
                    store_tile_f32(dst_s, 0u, o0);
                    store_tile_f32(dst_s, 1u, o1);
                    store_tile_f32(dst_s, 2u, o2);
                    store_tile_f32(dst_s, 3u, o3);
                    store_tile_f32(dst_s, 4u, o4);
                    store_tile_f32(dst_s, 5u, o5);
                    store_tile_f32(dst_s, 6u, o6);
                    store_tile_f32(dst_s, 7u, o7);
                    store_tile_f32(dst_s, 8u, o8);
                    store_tile_f32(dst_s, 9u, o9);
                    store_tile_f32(dst_s, 10u, o10);
                    store_tile_f32(dst_s, 11u, o11);
                    store_tile_f32(dst_s, 12u, o12);
                    store_tile_f32(dst_s, 13u, o13);
                    store_tile_f32(dst_s, 14u, o14);
                    store_tile_f32(dst_s, 15u, o15);
                }
                wmma_wave_lds_fence();
                float ov[8];
                const float4 f0 = *reinterpret_cast<const float4*>(&s.u.out_stage[lane * 8u]);
                const float4 f1 = *reinterpret_cast<const float4*>(&s.u.out_stage[lane * 8u + 4u]);
                ov[0] = f0.x; ov[1] = f0.y; ov[2] = f0.z; ov[3] = f0.w;
                ov[4] = f1.x; ov[5] = f1.y; ov[6] = f1.z; ov[7] = f1.w;
                rot::wht32_warp(ov, lane);
#pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) {
                    ov[d] = wmma_apply_sign_xor(ov[d], lane * 8u + d, rot::kSaltVO);
                }
                float* dst = static_cast<float*>(a.output) +
                             static_cast<std::size_t>(row) * a.output_row_stride +
                             static_cast<std::size_t>(h_kv * QPerKv + h_out) * kD +
                             lane * 8u;
                *reinterpret_cast<float4*>(dst) = make_float4(ov[0], ov[1], ov[2], ov[3]);
                *reinterpret_cast<float4*>(dst + 4u) = make_float4(ov[4], ov[5], ov[6], ov[7]);
                wmma_wave_lds_fence();
            }
        } else {
            if (lo < QPerKv) {
                float* dst_row = static_cast<float*>(a.output) +
                                 static_cast<std::size_t>(row) * a.output_row_stride +
                                 static_cast<std::size_t>(h_kv * QPerKv + lo) * kD;
                store_tile_f32(dst_row, 0u, o0);
                store_tile_f32(dst_row, 1u, o1);
                store_tile_f32(dst_row, 2u, o2);
                store_tile_f32(dst_row, 3u, o3);
                store_tile_f32(dst_row, 4u, o4);
                store_tile_f32(dst_row, 5u, o5);
                store_tile_f32(dst_row, 6u, o6);
                store_tile_f32(dst_row, 7u, o7);
                store_tile_f32(dst_row, 8u, o8);
                store_tile_f32(dst_row, 9u, o9);
                store_tile_f32(dst_row, 10u, o10);
                store_tile_f32(dst_row, 11u, o11);
                store_tile_f32(dst_row, 12u, o12);
                store_tile_f32(dst_row, 13u, o13);
                store_tile_f32(dst_row, 14u, o14);
                store_tile_f32(dst_row, 15u, o15);
            }
        }
    }

    if (__any(any_need_exact)) [[unlikely]] {
        wmma_exact_f32_fallback<DType, QPerKv, kDense>(
            a, k_pool, v_pool, k_scales, v_scales,
            k_sink_pool, v_sink_pool, page_sink_ids, sink_slots, sink_slot_tokens,
            rotg4_format, dense_blocks, dense_counts, dense_row_stride,
            row, 1u, h_kv, lane, tier);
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
    (void)dense_blocks;
    (void)dense_counts;
    (void)dense_row_stride;
    (void)union_len_filter;
    (void)any_ov_fallback;
    (void)tier;
#endif
}

#if defined(__gfx1201__) || defined(__gfx1200__)

using wb8_t = short __attribute__((ext_vector_type(8)));

__device__ __forceinline__ wf8_t wmma_bf16_16x16x16(wb8_t a, wb8_t b, wf8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ wb8_t wmma_u4_as_wb8(uint4 u) {
    return __builtin_bit_cast(wb8_t, u);
}

__device__ __forceinline__ uint32_t wmma_bf16x2_needs_exact(uint32_t pair) {
    constexpr uint32_t first_outside_fp16 = 0x4780u;
    return (pair & 0x7FFFu) >= first_outside_fp16 ||
           ((pair >> 16u) & 0x7FFFu) >= first_outside_fp16;
}

__device__ __forceinline__ uint32_t wmma_pack_f32x2_bf16(float a, float b) {
    const uint16_t ha = __bfloat16_as_ushort(__float2bfloat16(a));
    const uint16_t hb = __bfloat16_as_ushort(__float2bfloat16(b));
    return static_cast<uint32_t>(ha) | (static_cast<uint32_t>(hb) << 16u);
}

__device__ __forceinline__ uint32_t union8_v_u4_idx(uint32_t d, uint32_t col) {
    const uint32_t row = d >> 1u;
    const uint32_t mask = (row & 3u) ^ ((row >> 2u) & 7u);
    const uint32_t pq = (((d & 1u) << 2u) | col) ^ mask;
    return (row << 3u) | pq;
}

__device__ __forceinline__ void union8_store_v_transposed_16b(
    const uint4 in[4], uint4* __restrict__ sV, uint32_t t_d,
    uint32_t kg_st, uint32_t half_st) {
    uint2* sVT = reinterpret_cast<uint2*>(sV);
    auto emit_pair = [&](uint32_t c, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
        const uint2 e0 = make_uint2(
            __builtin_amdgcn_perm(r1, r0, 0x05040100u),
            __builtin_amdgcn_perm(r3, r2, 0x05040100u));
        const uint2 e1 = make_uint2(
            __builtin_amdgcn_perm(r1, r0, 0x07060302u),
            __builtin_amdgcn_perm(r3, r2, 0x07060302u));
        const uint32_t d0 = 8u * t_d + 2u * c;
        const uint32_t d1 = d0 + 1u;
        sVT[union8_v_u4_idx(d0, kg_st) * 2u + half_st] = e0;
        sVT[union8_v_u4_idx(d1, kg_st) * 2u + half_st] = e1;
    };
    emit_pair(0u, in[0].x, in[1].x, in[2].x, in[3].x);
    emit_pair(1u, in[0].y, in[1].y, in[2].y, in[3].y);
    emit_pair(2u, in[0].z, in[1].z, in[2].z, in[3].z);
    emit_pair(3u, in[0].w, in[1].w, in[2].w, in[3].w);
}

__device__ __forceinline__ void union8_store_v_transposed_rotg4_4bit(
    uint4* __restrict__ sV, uint32_t t_d, uint32_t kg_st, uint32_t half_st,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    wh2_t s2_01, wh2_t s2_23, uint32_t m_pack) {
    uint2* sVT = reinterpret_cast<uint2*>(sV);
    const uint32_t d_base = 8u * t_d;
    auto store_d = [&](uint32_t d_off, uint32_t p01, uint32_t p23) {
        sVT[union8_v_u4_idx(d_base + d_off, kg_st) * 2u + half_st] = make_uint2(p01, p23);
    };
    auto dec_pair = [](uint32_t wa, uint32_t wb, uint32_t ma, uint32_t mb, wh2_t s2,
                       uint32_t& p0, uint32_t& p2, uint32_t& p4, uint32_t& p6) {
        uint32_t la, ha, lb, hb;
        wmma_4bit_4nibbles_to_lohi(
            wa, ma ? kM4Lo03 : kG4Lo03, ma ? kM4Lo47 : kG4Lo47,
            ma ? kM4Hi03 : kG4Hi03, ma ? kM4Hi47 : kG4Hi47, la, ha);
        wmma_4bit_4nibbles_to_lohi(
            wb, mb ? kM4Lo03 : kG4Lo03, mb ? kM4Lo47 : kG4Lo47,
            mb ? kM4Hi03 : kG4Hi03, mb ? kM4Hi47 : kG4Hi47, lb, hb);
        {
            const uint32_t p_lo = __builtin_amdgcn_perm(lb, la, 0x05010400u);
            const uint32_t p_hi = __builtin_amdgcn_perm(hb, ha, 0x05010400u);
            p0 = __builtin_bit_cast(
                uint32_t,
                __builtin_bit_cast(wh2_t, __builtin_amdgcn_perm(p_hi, p_lo, 0x05010400u)) * s2);
            p2 = __builtin_bit_cast(
                uint32_t,
                __builtin_bit_cast(wh2_t, __builtin_amdgcn_perm(p_hi, p_lo, 0x07030602u)) * s2);
        }
        {
            const uint32_t p_lo = __builtin_amdgcn_perm(lb, la, 0x07030602u);
            const uint32_t p_hi = __builtin_amdgcn_perm(hb, ha, 0x07030602u);
            p4 = __builtin_bit_cast(
                uint32_t,
                __builtin_bit_cast(wh2_t, __builtin_amdgcn_perm(p_hi, p_lo, 0x05010400u)) * s2);
            p6 = __builtin_bit_cast(
                uint32_t,
                __builtin_bit_cast(wh2_t, __builtin_amdgcn_perm(p_hi, p_lo, 0x07030602u)) * s2);
        }
    };
    const uint32_t m0 = m_pack & 1u;
    const uint32_t m1 = (m_pack >> 1u) & 1u;
    const uint32_t m2 = (m_pack >> 2u) & 1u;
    const uint32_t m3 = (m_pack >> 3u) & 1u;
    {
        uint32_t a0, a2, a4, a6, b0, b2, b4, b6;
        dec_pair(w0 & 0x0F0F0F0Fu, w1 & 0x0F0F0F0Fu, m0, m1, s2_01, a0, a2, a4, a6);
        dec_pair(w2 & 0x0F0F0F0Fu, w3 & 0x0F0F0F0Fu, m2, m3, s2_23, b0, b2, b4, b6);
        store_d(0u, a0, b0);
        store_d(2u, a2, b2);
        store_d(4u, a4, b4);
        store_d(6u, a6, b6);
    }
    {
        uint32_t a1, a3, a5, a7, b1, b3, b5, b7;
        dec_pair((w0 >> 4u) & 0x0F0F0F0Fu, (w1 >> 4u) & 0x0F0F0F0Fu, m0, m1, s2_01, a1, a3, a5, a7);
        dec_pair((w2 >> 4u) & 0x0F0F0F0Fu, (w3 >> 4u) & 0x0F0F0F0Fu, m2, m3, s2_23, b1, b3, b5, b7);
        store_d(1u, a1, b1);
        store_d(3u, a3, b3);
        store_d(5u, a5, b5);
        store_d(7u, a7, b7);
    }
}

template <KVCacheDType DType>
struct alignas(16) Union8Shared {
    union {
        uint4 buf[1024u];
        float out_stage[4u][kD];
    } u;
    float k_scale[DType == KVCacheDType::BF16 ? 1u : 32u];
    uint64_t v_hdr[DType == KVCacheDType::ROTG4 ? 32u : 1u];
    float v_svec[DType == KVCacheDType::ROTG4 ? 32u : 1u];
    uint32_t v_sink_id[DType == KVCacheDType::ROTG4 ? 32u : 1u];
    uint32_t step_blk[DType == KVCacheDType::ROTG4 ? 8u : 1u];
    uint32_t step_phys[DType == KVCacheDType::ROTG4 ? 8u : 1u];
    uint8_t step_umsk[DType == KVCacheDType::ROTG4 ? 8u : 4u];
    uint32_t any_nf;
};

#endif

__global__ __launch_bounds__(256u, 2u) void qsa_sparse_union8_build_kernel(
    const int32_t* __restrict__ dense_blocks,
    const uint32_t* __restrict__ dense_counts,
    uint32_t dense_row_stride,
    const uint32_t* __restrict__ row_sequence_slots,
    const uint32_t* __restrict__ row_positions,
    const uint32_t* __restrict__ block_tables,
    uint32_t block_table_stride,
    uint32_t blocks_per_page,
    uint32_t num_pages,
    uint32_t rows,
    uint32_t max_sequences,
    uint32_t mask_blocks,
    uint32_t max_union,
    uint32_t* __restrict__ union_blks,
    uint8_t* __restrict__ union_mask,
    int32_t* __restrict__ union_len,
    uint32_t* __restrict__ any_fallback) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    constexpr uint32_t kHT = 4096u;
    __shared__ uint32_t ht_blk[kHT];
    __shared__ uint32_t ht_msk[kHT / 4u];
    __shared__ uint32_t s_arr[kQsaUnion8MaxBlocks];
    __shared__ uint32_t s_cnts[8u];
    __shared__ uint32_t s_blim[8u];
    __shared__ uint32_t s_cnt;
    __shared__ uint32_t s_valid_tile;
    __shared__ uint32_t s_overflow;
    __shared__ uint32_t s_w;
    __shared__ uint32_t s_slot0;

    const uint32_t tile = blockIdx.x;
    const uint32_t r0 = tile * kQsaUnion8TileRows;
    if (r0 >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_live =
        (rows - r0) < kQsaUnion8TileRows ? (rows - r0) : kQsaUnion8TileRows;

    if (tid < 32u) {
        const uint32_t r = r0 + tid;
        const uint32_t slot = (tid < n_live) ? row_sequence_slots[r] : 0u;
        const uint32_t slot0 = __shfl(slot, 0, 32);
        const bool ok_row = (tid >= n_live) || (slot < max_sequences && slot == slot0);
        const uint32_t all_ok = __all(ok_row) ? 1u : 0u;
        if (tid < n_live) {
            const uint32_t vis = row_positions[r] + 1u;
            const uint32_t max_blk_vis = qsa_visible_blocks<true>(vis, mask_blocks);
            const uint64_t max_tbl = static_cast<uint64_t>(block_table_stride) * blocks_per_page;
            s_blim[tid] = static_cast<uint32_t>(max_blk_vis < max_tbl ? max_blk_vis : max_tbl);
            const uint32_t dc = dense_counts[r];
            s_cnts[tid] = dc < dense_row_stride ? dc : dense_row_stride;
        }
        if (tid == 0u) {
            s_cnt = 0u;
            s_valid_tile = all_ok;
            s_overflow = 0u;
            s_w = 0u;
            s_slot0 = slot0;
        }
    }
    for (uint32_t i = tid; i < kHT; i += 256u) ht_blk[i] = 0xFFFFFFFFu;
    for (uint32_t i = tid; i < kHT / 4u; i += 256u) ht_msk[i] = 0u;
    __syncthreads();

    if (s_valid_tile == 0u) {
        if (tid == 0u) {
            union_len[tile] = -1;
            atomicOr(&any_fallback[0], 1u);
        }
        return;
    }

    const uint32_t eff_max_union =
        max_union < kQsaUnion8MaxBlocks ? max_union : kQsaUnion8MaxBlocks;
    const uint32_t* block_table =
        block_tables + static_cast<std::size_t>(s_slot0) * block_table_stride;
    for (uint32_t ri = 0u; ri < n_live; ++ri) {
        if (__hip_atomic_load(&s_overflow, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP) != 0u) break;
        const uint32_t cnt = s_cnts[ri];
        const uint32_t blim = s_blim[ri];
        const int32_t* rptr =
            dense_blocks + static_cast<std::size_t>(r0 + ri) * dense_row_stride;
        const uint32_t rbit = 1u << ri;
        for (uint32_t bi = tid; bi < cnt; bi += 256u) {
            const int32_t raw_b = rptr[bi];
            if (raw_b < 0) continue;
            const uint32_t blk = static_cast<uint32_t>(raw_b);
            if (blk >= blim) continue;
            uint32_t slot = (blk * 2654435761u) & (kHT - 1u);

            for (uint32_t probe = 0u; probe < kHT; ++probe) {
                const uint32_t cur =
                    __hip_atomic_load(&ht_blk[slot], __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
                if (cur == blk) {
                    const uint32_t bit = rbit << ((slot & 3u) * 8u);
                    if ((atomicOr(&ht_msk[slot >> 2u], bit) & bit) != 0u)
                        atomicOr(&s_overflow, 1u);
                    break;
                }
                if (cur == 0xFFFFFFFFu) {
                    if (block_table[blk / blocks_per_page] >= num_pages) break;
                    if (blk >= (1u << 20u)) {
                        atomicOr(&s_overflow, 1u);
                        break;
                    }
                    const uint32_t prev = atomicCAS(&ht_blk[slot], 0xFFFFFFFFu, blk);
                    if (prev == 0xFFFFFFFFu || prev == blk) {
                        const uint32_t bit = rbit << ((slot & 3u) * 8u);
                        if ((atomicOr(&ht_msk[slot >> 2u], bit) & bit) != 0u)
                            atomicOr(&s_overflow, 1u);
                        if (prev == 0xFFFFFFFFu && atomicAdd(&s_cnt, 1u) >= eff_max_union) {
                            atomicOr(&s_overflow, 1u);
                        }
                        break;
                    }
                }
                slot = (slot + 1u) & (kHT - 1u);
                if (probe == kHT - 1u) atomicOr(&s_overflow, 1u);
            }
        }
    }
    __syncthreads();

    if (s_overflow != 0u || s_cnt > eff_max_union) {
        if (tid == 0u) {
            union_len[tile] = -1;
            atomicOr(&any_fallback[0], 1u);
        }
        return;
    }
    if (s_cnt == 0u) {
        if (tid == 0u) union_len[tile] = 0;
        return;
    }

    static constexpr uint8_t kWmBkt[16] = {
        15u, 11u, 12u, 5u, 13u, 6u, 7u, 1u, 14u, 8u, 9u, 2u, 10u, 3u, 4u, 0u};
    const uint32_t lane = tid & 31u;
    const uint32_t lower_mask = (1u << lane) - 1u;
    for (uint32_t i = tid; i < kHT; i += 256u) {
        const uint32_t blk = ht_blk[i];
        const bool hit = (blk != 0xFFFFFFFFu);
        const uint32_t wmask = static_cast<uint32_t>(__ballot(hit));
        if (wmask != 0u) {
            uint32_t wbase = 0u;
            if (lane == 0u) wbase = atomicAdd(&s_w, static_cast<uint32_t>(__popc(wmask)));
            wbase = __shfl(wbase, 0, 32);
            if (hit) {
                const uint32_t pos = wbase + static_cast<uint32_t>(__popc(wmask & lower_mask));
                const uint32_t m = (ht_msk[i >> 2u] >> ((i & 3u) * 8u)) & 0xFFu;
                const uint32_t wm = ((m & 0x03u) ? 1u : 0u) | ((m & 0x0Cu) ? 2u : 0u) |
                                    ((m & 0x30u) ? 4u : 0u) | ((m & 0xC0u) ? 8u : 0u);
                const uint32_t bucket = kWmBkt[wm];
                s_arr[pos] = (bucket << 28u) | (blk << 8u) | m;
            }
        }
    }
    __syncthreads();

    const uint32_t n_u = s_w;
    uint32_t pow2 = 32u;
    while (pow2 < n_u) pow2 <<= 1u;
    for (uint32_t i = n_u + tid; i < pow2; i += 256u) s_arr[i] = 0xFFFFFFFFu;
    __syncthreads();

    for (uint32_t base = 0u; base < pow2; base += 256u) {
        const uint32_t i = base + tid;
        if (i < pow2) {
            uint32_t v = s_arr[i];
#pragma unroll
            for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
                const bool asc = (i & k) == 0u;
#pragma unroll
                for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
                    const uint32_t other = __shfl_xor(v, static_cast<int>(j), 32);
                    const bool want_min = ((i & j) == 0u) ? asc : !asc;
                    v = want_min ? (v < other ? v : other) : (v > other ? v : other);
                }
            }
            s_arr[i] = v;
        }
    }
    __syncthreads();

    const uint32_t half_pow2 = pow2 >> 1u;
    for (uint32_t k = 64u; k <= pow2; k <<= 1u) {
        for (uint32_t j = k >> 1u; j >= 32u; j >>= 1u) {
            const uint32_t jm1 = j - 1u;
            for (uint32_t base = 0u; base < half_pow2; base += 256u) {
                const uint32_t p = base + tid;
                if (p < half_pow2) {
                    const uint32_t i = ((p & ~jm1) << 1u) | (p & jm1);
                    const uint32_t ixj = i | j;
                    const uint32_t a = s_arr[i];
                    const uint32_t b = s_arr[ixj];
                    const bool asc = (i & k) == 0u;
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_arr[i] = b;
                        s_arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
        for (uint32_t base = 0u; base < pow2; base += 256u) {
            const uint32_t i = base + tid;
            if (i < pow2) {
                uint32_t v = s_arr[i];
                const bool asc = (i & k) == 0u;
#pragma unroll
                for (uint32_t j = 16u; j > 0u; j >>= 1u) {
                    const uint32_t other = __shfl_xor(v, static_cast<int>(j), 32);
                    const bool want_min = ((i & j) == 0u) ? asc : !asc;
                    v = want_min ? (v < other ? v : other) : (v > other ? v : other);
                }
                s_arr[i] = v;
            }
        }
        __syncthreads();
    }

    uint32_t* out_b = union_blks + static_cast<std::size_t>(tile) * kQsaUnion8MaxBlocks;
    uint8_t* out_m = union_mask + static_cast<std::size_t>(tile) * kQsaUnion8MaxBlocks;
    for (uint32_t i = tid; i < n_u; i += 256u) {
        const uint32_t v = s_arr[i];
        out_b[i] = (v >> 8u) & 0xFFFFFu;
        out_m[i] = static_cast<uint8_t>(v & 0xFFu);
    }
    if (tid == 0u) union_len[tile] = static_cast<int32_t>(n_u);
#else
    (void)dense_blocks;
    (void)dense_counts;
    (void)dense_row_stride;
    (void)row_sequence_slots;
    (void)row_positions;
    (void)block_tables;
    (void)block_table_stride;
    (void)blocks_per_page;
    (void)num_pages;
    (void)rows;
    (void)max_sequences;
    (void)mask_blocks;
    (void)max_union;
    (void)union_blks;
    (void)union_mask;
    (void)union_len;
    (void)any_fallback;
#endif
}

__global__ __launch_bounds__(256u, 2u) void qsa_sparse_union8_prep_q_rotg4_kernel(
    const bf16_t* __restrict__ q,
    uint32_t q_row_stride,
    const uint32_t* __restrict__ row_sequence_slots,
    uint32_t rows, uint32_t q_heads, uint32_t max_sequences,
    uint32_t k_bits,
    uint16_t* __restrict__ q_rot,
    uint8_t* __restrict__ q_nf) {
#if defined(__gfx1201__) || defined(__gfx1200__)
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);

    if (row_sequence_slots[row] >= max_sequences) {
        if (tid == 0u) q_nf[row] = 0u;
        return;
    }

    const bf16* q_row = reinterpret_cast<const bf16*>(
        q + static_cast<std::size_t>(row) * q_row_stride);
    uint16_t* dst_row = q_rot + static_cast<std::size_t>(row) * q_heads * kD;
    uint32_t local_nf = 0u;

    for (uint32_t h = wave; h < q_heads; h += 8u) {
        const bf16* q_src = q_row + static_cast<std::size_t>(h) * kD;
        const uint4 raw = *reinterpret_cast<const uint4*>(q_src + lane * 8u);
        const bf16* qp = reinterpret_cast<const bf16*>(&raw);
        float qx[8];
#pragma unroll
        for (uint32_t d = 0u; d < 8u; ++d) {
            qx[d] = wmma_apply_sign_xor(__bfloat162float(qp[d]), lane * 8u + d, rot::kSaltKQ);
        }
        rot::wht32_warp(qx, lane);
#pragma unroll
        for (uint32_t d = 0u; d < 8u; ++d) {
            if (!(fabsf(qx[d]) <= 65504.0f)) local_nf = 1u;
        }
        uint4 out_u;
        if (k_bits == 4u) {
            out_u = make_uint4(
                wmma_pack_f32x2_f16(qx[0], qx[2]),
                wmma_pack_f32x2_f16(qx[4], qx[6]),
                wmma_pack_f32x2_f16(qx[1], qx[3]),
                wmma_pack_f32x2_f16(qx[5], qx[7]));
        } else {
            out_u = make_uint4(
                wmma_pack_f32x2_f16(qx[0], qx[1]),
                wmma_pack_f32x2_f16(qx[2], qx[3]),
                wmma_pack_f32x2_f16(qx[4], qx[5]),
                wmma_pack_f32x2_f16(qx[6], qx[7]));
        }
        *reinterpret_cast<uint4*>(dst_row + static_cast<std::size_t>(h) * kD + lane * 8u) = out_u;
    }

    const int any_nf = __syncthreads_or(static_cast<int>(local_nf));
    if (tid == 0u) q_nf[row] = any_nf != 0 ? 1u : 0u;
#else
    (void)q;
    (void)q_row_stride;
    (void)row_sequence_slots;
    (void)rows;
    (void)q_heads;
    (void)max_sequences;
    (void)k_bits;
    (void)q_rot;
    (void)q_nf;
#endif
}

template <KVCacheDType DType, uint32_t QPerKv>
__global__ __launch_bounds__(128u, 3u) void qsa_sparse_union8_wmma_kernel(
    PagedAttentionCommonArgs a,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool,
    const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    const uint32_t* __restrict__ union_blks,
    const uint8_t* __restrict__ union_mask,
    const int32_t* __restrict__ union_len,
    const uint16_t* __restrict__ q_rot,
    const uint8_t* __restrict__ q_nf,
    uint8_t* __restrict__ tile_fallback,
    uint32_t* __restrict__ any_fallback,
    RotG4TierView tier = {}) {
    if constexpr (DType == KVCacheDType::ROTG4) a.layer = 0u;
#if defined(__gfx1201__) || defined(__gfx1200__)
    static_assert(QPerKv <= 8u, "Union8 requires QPerKv <= 8");
    __shared__ Union8Shared<DType> s;

    const uint32_t tile = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    const uint32_t q0 = tile * kQsaUnion8TileRows;
    if (q0 >= a.rows || h_kv >= a.kv_heads) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const int32_t ulen_i = union_len[tile];
    const std::size_t fb_idx = static_cast<std::size_t>(tile) * a.kv_heads + h_kv;
    if (ulen_i < 0) {
        if (tid == 0u) tile_fallback[fb_idx] = 0u;
        return;
    }

    const uint32_t ri_in_tile = 2u * wave + (lo >> 3u);
    const uint32_t h_in_g = lo & 7u;
    const uint32_t slot_q = q0 + ri_in_tile;
    const bool q_live = (slot_q < a.rows) && (h_in_g < QPerKv);
    const uint32_t my_q = (slot_q < a.rows) ? slot_q : q0;
    const uint32_t head = h_kv * QPerKv + (h_in_g < QPerKv ? h_in_g : 0u);

    if (ulen_i == 0) {
        if (tid == 0u) tile_fallback[fb_idx] = 0u;
        if (q_live) {
            float* dst_row = static_cast<float*>(a.output) +
                             static_cast<std::size_t>(my_q) * a.output_row_stride +
                             static_cast<std::size_t>(head) * kD;
#pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) {
                float* dst = dst_row + dt * 16u + 8u * hi;
                *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *reinterpret_cast<float4*>(dst + 4u) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    bool any_need_exact = false;
    if constexpr (DType != KVCacheDType::ROTG4) {
        if (q_live) {
            const uint4* q_chk = reinterpret_cast<const uint4*>(
                reinterpret_cast<const bf16*>(a.q) +
                static_cast<std::size_t>(my_q) * a.q_row_stride +
                static_cast<std::size_t>(head) * kD);
            uint32_t qnf = 0u;
#pragma nounroll
            for (uint32_t c = 0u; c < 16u; ++c) {
                const uint4 qv = q_chk[2u * c + hi];
                qnf |= wmma_bf16x2_needs_exact(qv.x) | wmma_bf16x2_needs_exact(qv.y) |
                       wmma_bf16x2_needs_exact(qv.z) | wmma_bf16x2_needs_exact(qv.w);
            }
            if (qnf != 0u) any_need_exact = true;
        }
    }

    wf8_t O_acc[16];
#pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) O_acc[dt] = wf8_t{};
    float m_run = -INFINITY;
    float l_run = 0.0f;

    {
    const uint32_t ulen = static_cast<uint32_t>(ulen_i);
    const uint32_t seq_slot = a.row_sequence_slots[q0];
    const uint32_t* block_table =
        a.block_tables + static_cast<std::size_t>(seq_slot) * a.block_table_stride;
    const uint32_t vis_me = q_live ? (a.row_positions[my_q] + 1u) : 0u;
    const uint32_t bpg = a.page_tokens / kR;
    const uint32_t vram_pages =
        (DType == KVCacheDType::ROTG4 && tier.vram_num_pages != 0u) ? tier.vram_num_pages : a.num_pages;
    const std::size_t vecs_per_layer =
        static_cast<std::size_t>(vram_pages) * a.page_tokens * a.kv_heads;
    const std::size_t host_vecs_per_layer =
        static_cast<std::size_t>(tier.host_num_pages) * a.page_tokens * a.kv_heads;
    const uint32_t k_slot_bytes =
        (DType == KVCacheDType::ROTG4) ? rotg4_k_slot_bytes(rotg4_format) : 0u;

    const uint8_t* k_layer = [&]() -> const uint8_t* {
        if constexpr (DType == KVCacheDType::ROTG4) {
            return k_pool + static_cast<std::size_t>(a.layer) * vecs_per_layer * k_slot_bytes;
        } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
            return k_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer;
        } else {
            return k_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer * sizeof(bf16);
        }
    }();
    const uint8_t* v_layer = [&]() -> const uint8_t* {
        if constexpr (DType == KVCacheDType::ROTG4) {
            return v_pool + static_cast<std::size_t>(a.layer) * vecs_per_layer * kWmmaVSlotBytes4;
        } else if constexpr (DType == KVCacheDType::FP8_E4M3) {
            return v_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer;
        } else {
            return v_pool + static_cast<std::size_t>(a.layer) * a.elems_per_layer * sizeof(bf16);
        }
    }();
    const uint8_t* k_host_layer = (DType == KVCacheDType::ROTG4 && tier.k_host_pool != nullptr)
        ? (tier.k_host_pool + static_cast<std::size_t>(a.layer) * host_vecs_per_layer * k_slot_bytes)
        : nullptr;
    const uint8_t* v_host_layer = (DType == KVCacheDType::ROTG4 && tier.v_host_pool != nullptr)
        ? (tier.v_host_pool + static_cast<std::size_t>(a.layer) * host_vecs_per_layer * kWmmaVSlotBytes4)
        : nullptr;
    const float* k_scale_layer = (DType == KVCacheDType::FP8_E4M3)
        ? (k_scales + static_cast<std::size_t>(a.layer) * vecs_per_layer)
        : nullptr;
    const float* v_scale_layer = (DType == KVCacheDType::FP8_E4M3)
        ? (v_scales + static_cast<std::size_t>(a.layer) * vecs_per_layer)
        : nullptr;

    const uint32_t* ublks = union_blks + static_cast<std::size_t>(tile) * kQsaUnion8MaxBlocks;
    const uint8_t* umsks = union_mask + static_cast<std::size_t>(tile) * kQsaUnion8MaxBlocks;

    const uint4* qrow_u4 = [&]() -> const uint4* {
        if constexpr (DType == KVCacheDType::ROTG4) {
            return reinterpret_cast<const uint4*>(
                q_rot + (static_cast<std::size_t>(my_q) * a.q_heads + head) * kD);
        } else {
            return reinterpret_cast<const uint4*>(
                reinterpret_cast<const bf16*>(a.q) +
                static_cast<std::size_t>(my_q) * a.q_row_stride +
                static_cast<std::size_t>(head) * kD);
        }
    }();

    if constexpr (DType == KVCacheDType::ROTG4) {
        if (q_live && q_nf != nullptr && q_nf[my_q] != 0u) any_need_exact = true;
    }

    const float scale_log2e = a.scale * kWmmaLog2E;
    const uint32_t n_steps = (ulen + 7u) >> 3u;

    if constexpr (DType == KVCacheDType::ROTG4) {
        const uint32_t k_tok = (wave << 3u) | (lane & 7u);
        const uint32_t k_sub = (lane >> 3u) & 3u;
        const uint32_t k_bidx = k_tok >> 2u;
        const uint32_t k_cinb = k_tok & 3u;
        const uint32_t t_d = lane;
        const uint32_t t_grp = t_d >> 2u;
        const uint32_t t_word = t_d & 3u;
        const bool has_sink_cfg =
            (rotg4_format.sink_tokens > 0u) && (page_sink_ids != nullptr) && (sink_slots > 0u);
        const uint32_t kbits = rotg4_format.k_bits;

        uint4 p_kw0{}, p_kw1{};
        uint64_t p_khdr = 0ull;
        uint32_t p_sid = 0xFFFFFFFFu;
        uint32_t p_meta = 0u;

        auto prefetch_k_step = [&](uint32_t st) {
            uint32_t blk_l = 0u;
            uint32_t phys_l = 0u;
            uint32_t ok_l = 0u;
            if (lane < 2u) {
                const uint32_t ub_l = st * 8u + 2u * wave + lane;
                ok_l = (ub_l < ulen) ? 1u : 0u;
                blk_l = (ok_l != 0u) ? ublks[ub_l] : ublks[st * 8u];
                phys_l = block_table[blk_l / bpg];
            }
            const int src_b = static_cast<int>((lane >> 2u) & 1u);
            const uint32_t blk = __shfl(blk_l, src_b, 32);
            const uint32_t phys = __shfl(phys_l, src_b, 32);
            const bool tok_ok = __shfl(ok_l, src_b, 32) != 0u;
            const uint32_t off_c = (blk % bpg) * kR + k_cinb;
            const uint32_t tpos = blk * kR + k_cinb;
            uint32_t sid = 0xFFFFFFFFu;
            if (has_sink_cfg && tok_ok && (tpos < rotg4_format.sink_tokens) &&
                (off_c < sink_slot_tokens)) [[unlikely]] {
                sid = page_sink_ids[phys];
            }
            const bool k_sink = tok_ok && (sid < sink_slots) && (k_sink_pool != nullptr);
            const bool v_sink = tok_ok && (sid < sink_slots) && (v_sink_pool != nullptr);
            const uint8_t* k_slot = rotg4_tiered_slot_ptr(
                k_layer, k_host_layer, phys, vram_pages,
                a.page_tokens, off_c, a.kv_heads, h_kv, k_slot_bytes);
            __builtin_memcpy(&p_kw0, k_slot + 32u * k_sub, sizeof(p_kw0));
            __builtin_memcpy(&p_kw1, k_slot + 32u * k_sub + 16u, sizeof(p_kw1));
            uint32_t kh_lo = 0u;
            uint32_t kh_hi = 0u;
            if (k_sub == 0u) {
                const uint64_t kh = rot::load_rotg4_hdr(k_slot, k_slot_bytes);
                kh_lo = static_cast<uint32_t>(kh);
                kh_hi = static_cast<uint32_t>(kh >> 32u);
            }
            const int src_t = static_cast<int>(lane & 7u);
            p_khdr = static_cast<uint64_t>(__shfl(kh_lo, src_t, 32)) |
                     (static_cast<uint64_t>(__shfl(kh_hi, src_t, 32)) << 32u);
            p_sid = sid;
            p_meta = (tok_ok ? 1u : 0u) | (k_sink ? 2u : 0u) | (v_sink ? 4u : 0u);
        };

        prefetch_k_step(0u);

        for (uint32_t step = 0u; step < n_steps; ++step) {
            if (step > 0u) __syncthreads();

            if (tid < 8u) {
                const uint32_t ub_b = step * 8u + tid;
                const bool b_ok = ub_b < ulen;
                const uint32_t blk_b = b_ok ? ublks[ub_b] : ublks[step * 8u];
                s.step_blk[tid] = blk_b;
                s.step_phys[tid] = block_table[blk_b / bpg];
                s.step_umsk[tid] = b_ok ? umsks[ub_b] : 0u;
            }

            {
                const bool tok_ok = (p_meta & 1u) != 0u;
                const bool k_sink = (p_meta & 2u) != 0u;
                const bool v_sink = (p_meta & 4u) != 0u;
                const uint32_t kmode = rot::unpack_rotg4_mode(p_khdr);
                const bool k_fast = (kbits == 4u) && !__any(k_sink);
                if (k_sub == 0u) {
                    s.k_scale[k_tok] = tok_ok
                        ? (scale_log2e * (k_sink ? 1.0f : rot::unpack_rotg4_eff_svec(p_khdr)))
                        : 0.0f;
                    s.v_sink_id[k_tok] = v_sink ? p_sid : 0xFFFFFFFFu;
                }
                const uint32_t k_swz = k_tok & 7u;
                const uint32_t col0 = 8u * k_sub;
                if (k_fast) [[likely]] {
                    const uint32_t lo03 = kmode ? kM4Lo03 : kG4Lo03;
                    const uint32_t lo47 = kmode ? kM4Lo47 : kG4Lo47;
                    const uint32_t hi03 = kmode ? kM4Hi03 : kG4Hi03;
                    const uint32_t hi47 = kmode ? kM4Hi47 : kG4Hi47;
                    const float rg_mul = kmode ? 1.0f : rot::kInv63;
                    const _Float16 sh0 = static_cast<_Float16>(
                        static_cast<float>(rot::unpack_rotg4_rg(p_khdr, 2u * k_sub)) * rg_mul);
                    const _Float16 sh1 = static_cast<_Float16>(
                        static_cast<float>(rot::unpack_rotg4_rg(p_khdr, 2u * k_sub + 1u)) * rg_mul);
                    const wh2_t s2_0 = {sh0, sh0};
                    const wh2_t s2_1 = {sh1, sh1};
                    s.u.buf[k_tok * 32u + ((col0 + 0u) ^ k_swz)] = __builtin_bit_cast(
                        uint4, wmma_decode_rotg4_word_4bit_vperm(p_kw0.x, s2_0, lo03, lo47, hi03, hi47));
                    s.u.buf[k_tok * 32u + ((col0 + 1u) ^ k_swz)] = __builtin_bit_cast(
                        uint4, wmma_decode_rotg4_word_4bit_vperm(p_kw0.y, s2_0, lo03, lo47, hi03, hi47));
                    s.u.buf[k_tok * 32u + ((col0 + 2u) ^ k_swz)] = __builtin_bit_cast(
                        uint4, wmma_decode_rotg4_word_4bit_vperm(p_kw0.z, s2_0, lo03, lo47, hi03, hi47));
                    s.u.buf[k_tok * 32u + ((col0 + 3u) ^ k_swz)] = __builtin_bit_cast(
                        uint4, wmma_decode_rotg4_word_4bit_vperm(p_kw0.w, s2_0, lo03, lo47, hi03, hi47));
                    s.u.buf[k_tok * 32u + ((col0 + 4u) ^ k_swz)] = __builtin_bit_cast(
                        uint4, wmma_decode_rotg4_word_4bit_vperm(p_kw1.x, s2_1, lo03, lo47, hi03, hi47));
                    s.u.buf[k_tok * 32u + ((col0 + 5u) ^ k_swz)] = __builtin_bit_cast(
                        uint4, wmma_decode_rotg4_word_4bit_vperm(p_kw1.y, s2_1, lo03, lo47, hi03, hi47));
                    s.u.buf[k_tok * 32u + ((col0 + 6u) ^ k_swz)] = __builtin_bit_cast(
                        uint4, wmma_decode_rotg4_word_4bit_vperm(p_kw1.z, s2_1, lo03, lo47, hi03, hi47));
                    s.u.buf[k_tok * 32u + ((col0 + 7u) ^ k_swz)] = __builtin_bit_cast(
                        uint4, wmma_decode_rotg4_word_4bit_vperm(p_kw1.w, s2_1, lo03, lo47, hi03, hi47));
                } else {
                    const uint32_t ub_s = step * 8u + k_bidx;
                    const uint32_t blk_s = tok_ok ? ublks[ub_s] : ublks[step * 8u];
                    const uint32_t phys_s = block_table[blk_s / bpg];
                    const uint32_t off_c = (blk_s % bpg) * kR + k_cinb;
                    const uint8_t* k_slot_s = rotg4_tiered_slot_ptr(
                        k_layer, k_host_layer, phys_s, vram_pages,
                        a.page_tokens, off_c, a.kv_heads, h_kv, k_slot_bytes);
                    const uint16_t* k_sink_tok = k_sink
                        ? (k_sink_pool +
                           ((static_cast<std::size_t>(a.layer) * sink_slots + p_sid) *
                                sink_slot_tokens + off_c) * (a.kv_heads * kD) +
                           static_cast<std::size_t>(h_kv) * kD)
                        : nullptr;
                    uint32_t k_nf_bits = 0u;
                    const float rg_mul = kmode ? 1.0f : rot::kInv63;
#pragma nounroll
                    for (uint32_t wi = 0u; wi < 8u; ++wi) {
                        uint4 out_u;
                        if (k_sink_tok != nullptr) {
                            const uint4 raw =
                                *reinterpret_cast<const uint4*>(k_sink_tok + 64u * k_sub + 8u * wi);
                            k_nf_bits |= wmma_f16x2_nf_bit(raw.x) | wmma_f16x2_nf_bit(raw.y) |
                                         wmma_f16x2_nf_bit(raw.z) | wmma_f16x2_nf_bit(raw.w);
                            out_u = (kbits == 4u)
                                ? __builtin_bit_cast(uint4, wmma_pack_eo_f16x8(raw))
                                : raw;
                        } else {
                            const uint32_t w = (wi < 4u)
                                ? wmma_sel4(wi, p_kw0.x, p_kw0.y, p_kw0.z, p_kw0.w)
                                : wmma_sel4(wi - 4u, p_kw1.x, p_kw1.y, p_kw1.z, p_kw1.w);
                            const uint32_t g = 2u * k_sub + (wi >> 2u);
                            const _Float16 sh = static_cast<_Float16>(
                                static_cast<float>(rot::unpack_rotg4_rg(p_khdr, g)) * rg_mul);
                            const wh2_t s2 = {sh, sh};
                            const uint32_t msb8 = (kbits == 5u)
                                ? ((reinterpret_cast<const uint32_t*>(k_slot_s + 128u)[g] >>
                                    (8u * (wi & 3u))) & 0xFFu)
                                : 0u;
                            out_u = __builtin_bit_cast(
                                uint4, wmma_decode_rotg4_word_wh8(w, kmode, kbits, msb8, s2));
                        }
                        s.u.buf[k_tok * 32u + ((col0 + wi) ^ k_swz)] = out_u;
                    }
                    if (k_nf_bits != 0u) any_need_exact = true;
                }
            }
            __syncthreads();

            uint64_t pf_vhdr = 0ull;
            bool pf_vok = false;
            bool pf_vsk = false;
            if (tid < 32u) {
                const uint32_t vb = tid >> 2u;
                const uint32_t vc = tid & 3u;
                pf_vok = (step * 8u + vb) < ulen;
                pf_vsk = pf_vok && (s.v_sink_id[tid] < sink_slots);
                if (pf_vok && !pf_vsk) {
                    const uint32_t vblk = s.step_blk[vb];
                    const uint32_t vphys = s.step_phys[vb];
                    const uint32_t voff = (vblk % bpg) * kR + vc;
                    const uint8_t* v_slot_p = rotg4_tiered_slot_ptr(
                        v_layer, v_host_layer, vphys, vram_pages,
                        a.page_tokens, voff, a.kv_heads, h_kv, kWmmaVSlotBytes4);
                    pf_vhdr = rot::load_rotg4_hdr(v_slot_p, kWmmaVSlotBytes4);
                }
            }

            auto blk_vis4 = [&](uint32_t b_idx) -> uint32_t {
                if (((s.step_umsk[b_idx] >> ri_in_tile) & 1u) == 0u) return 0u;
                const uint32_t tok0 = s.step_blk[b_idx] * kR;
                if (tok0 >= vis_me) return 0u;
                const uint32_t rem = vis_me - tok0;
                return rem >= kR ? 0xFu : ((1u << rem) - 1u);
            };
            const uint32_t vis16 = q_live
                ? (blk_vis4(2u * hi + 0u) |
                   (blk_vis4(2u * hi + 1u) << 4u) |
                   (blk_vis4(4u + 2u * hi + 0u) << 8u) |
                   (blk_vis4(4u + 2u * hi + 1u) << 12u))
                : 0u;

            const bool act0 = __any((vis16 & 0x00FFu) != 0u);
            const bool act1 = __any((vis16 & 0xFF00u) != 0u);
            wf8_t S0 = wf8_t{};
            wf8_t S1 = wf8_t{};

            if (act0 && act1) {
#pragma unroll 4
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t dc = 4u * (c >> 1u) + 2u * hi + (c & 1u);
                    const wh8_t qf = wmma_u4_as_wh8(qrow_u4[dc]);
                    const wh8_t kf0 = wmma_u4_as_wh8(s.u.buf[lo * 32u + (dc ^ (lo & 7u))]);
                    const wh8_t kf1 = wmma_u4_as_wh8(s.u.buf[(16u + lo) * 32u + (dc ^ (lo & 7u))]);
                    S0 = wmma_f16_16x16x16(kf0, qf, S0);
                    S1 = wmma_f16_16x16x16(kf1, qf, S1);
                }
            } else if (act0) {
#pragma unroll 4
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t dc = 4u * (c >> 1u) + 2u * hi + (c & 1u);
                    const wh8_t qf = wmma_u4_as_wh8(qrow_u4[dc]);
                    const wh8_t kf0 = wmma_u4_as_wh8(s.u.buf[lo * 32u + (dc ^ (lo & 7u))]);
                    S0 = wmma_f16_16x16x16(kf0, qf, S0);
                }
            } else if (act1) {
#pragma unroll 4
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t dc = 4u * (c >> 1u) + 2u * hi + (c & 1u);
                    const wh8_t qf = wmma_u4_as_wh8(qrow_u4[dc]);
                    const wh8_t kf1 = wmma_u4_as_wh8(s.u.buf[(16u + lo) * 32u + (dc ^ (lo & 7u))]);
                    S1 = wmma_f16_16x16x16(kf1, qf, S1);
                }
            }

            auto load_v_words = [&](uint32_t half_blk, uint32_t dst_vw[4]) {
                const uint32_t blk_idx = 4u * half_blk + wave;
                const uint32_t blk_h = s.step_blk[blk_idx];
                const uint32_t phys_h = s.step_phys[blk_idx];
                const uint32_t v_off0 = (blk_h % bpg) * kR;
                const std::size_t tok_v_stride = static_cast<std::size_t>(a.kv_heads) * kWmmaVSlotBytes4;
                const uint8_t* vp0 = rotg4_tiered_slot_ptr(
                    v_layer, v_host_layer, phys_h, vram_pages,
                    a.page_tokens, v_off0, a.kv_heads, h_kv, kWmmaVSlotBytes4) +
                    16u * t_grp + 4u * t_word;
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    dst_vw[r] = *reinterpret_cast<const uint32_t*>(vp0 + r * tok_v_stride);
                }
            };

            uint32_t vw_cur[4];
            load_v_words(0u, vw_cur);
            if (tid < 32u) {
                s.v_hdr[tid] = pf_vhdr;
                s.v_svec[tid] = !pf_vok ? 0.0f : (pf_vsk ? 1.0f : rot::unpack_rotg4_eff_svec(pf_vhdr));
            }

            wh8_t pf0 = wh8_t{};
            wh8_t pf1 = wh8_t{};
            if (act0 || act1) {
                float tmax = -INFINITY;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const bool vis0 = ((vis16 >> e) & 1u) != 0u;
                    const bool vis1 = ((vis16 >> (8u + e)) & 1u) != 0u;
                    const float v0 = vis0 ? (S0[e] * s.k_scale[8u * hi + e]) : -INFINITY;
                    const float v1 = vis1 ? (S1[e] * s.k_scale[16u + 8u * hi + e]) : -INFINITY;
                    if ((vis0 && !isfinite(v0)) || (vis1 && !isfinite(v1))) any_need_exact = true;
                    S0[e] = v0;
                    S1[e] = v1;
                    tmax = fmaxf(tmax, fmaxf(v0, v1));
                }
                tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));
                const bool need_init = (m_run == -INFINITY) && (tmax > -INFINITY);
                const bool need_grow = (m_run != -INFINITY) && (tmax > m_run + 4.0f);
                float alpha = 1.0f;
                if (need_init) {
                    m_run = tmax;
                } else if (need_grow) {
                    alpha = exp2f(m_run - tmax);
                    l_run *= alpha;
                    m_run = tmax;
                }
                if (__any(need_grow)) {
                    const wf8_t av = {alpha, alpha, alpha, alpha, alpha, alpha, alpha, alpha};
#pragma unroll
                    for (uint32_t dt = 0u; dt < 16u; ++dt) O_acc[dt] *= av;
                }
                float psum = 0.0f;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float w0 = (S0[e] != -INFINITY) ? exp2f(S0[e] - m_run) : 0.0f;
                    const float w1 = (S1[e] != -INFINITY) ? exp2f(S1[e] - m_run) : 0.0f;
                    psum += w0 + w1;
                    pf0[e] = static_cast<_Float16>(w0);
                    pf1[e] = static_cast<_Float16>(w1);
                }
                l_run += psum + __shfl_xor(psum, 16, 32);
            }

            __syncthreads();

#pragma nounroll
            for (uint32_t half_blk = 0u; half_blk < 2u; ++half_blk) {
                const uint32_t blk_idx = 4u * half_blk + wave;
                const uint32_t blk_h = s.step_blk[blk_idx];
                const uint32_t v_off0 = (blk_h % bpg) * kR;
                const uint32_t tok_base = 4u * blk_idx;
                const bool sk0 = s.v_sink_id[tok_base + 0u] < sink_slots;
                const bool sk1 = s.v_sink_id[tok_base + 1u] < sink_slots;
                const bool sk2 = s.v_sink_id[tok_base + 2u] < sink_slots;
                const bool sk3 = s.v_sink_id[tok_base + 3u] < sink_slots;
                const uint64_t h0 = s.v_hdr[tok_base + 0u];
                const uint64_t h1 = s.v_hdr[tok_base + 1u];
                const uint64_t h2 = s.v_hdr[tok_base + 2u];
                const uint64_t h3 = s.v_hdr[tok_base + 3u];
                const uint32_t m0 = rot::unpack_rotg4_mode(h0);
                const uint32_t m1 = rot::unpack_rotg4_mode(h1);
                const uint32_t m2 = rot::unpack_rotg4_mode(h2);
                const uint32_t m3 = rot::unpack_rotg4_mode(h3);
                const float ef0 = sk0 ? 1.0f : (static_cast<float>(rot::unpack_rotg4_rg(h0, t_grp)) *
                                                (s.v_svec[tok_base + 0u] * (m0 ? 1.0f : rot::kInv63)));
                const float ef1 = sk1 ? 1.0f : (static_cast<float>(rot::unpack_rotg4_rg(h1, t_grp)) *
                                                (s.v_svec[tok_base + 1u] * (m1 ? 1.0f : rot::kInv63)));
                const float ef2 = sk2 ? 1.0f : (static_cast<float>(rot::unpack_rotg4_rg(h2, t_grp)) *
                                                (s.v_svec[tok_base + 2u] * (m2 ? 1.0f : rot::kInv63)));
                const float ef3 = sk3 ? 1.0f : (static_cast<float>(rot::unpack_rotg4_rg(h3, t_grp)) *
                                                (s.v_svec[tok_base + 3u] * (m3 ? 1.0f : rot::kInv63)));
                if ((!isfinite(ef0) || fabsf(ef0) > 4000.0f) ||
                    (!isfinite(ef1) || fabsf(ef1) > 4000.0f) ||
                    (!isfinite(ef2) || fabsf(ef2) > 4000.0f) ||
                    (!isfinite(ef3) || fabsf(ef3) > 4000.0f)) {
                    any_need_exact = true;
                }
                const uint32_t kg_st = blk_idx >> 1u;
                const uint32_t half_st = blk_idx & 1u;
                if (!__any(sk0 || sk1 || sk2 || sk3)) [[likely]] {
                    const uint32_t m_pack = __builtin_amdgcn_readfirstlane(
                        (m0 & 1u) | ((m1 & 1u) << 1u) | ((m2 & 1u) << 2u) | ((m3 & 1u) << 3u));
                    const wh2_t s2_01 = {static_cast<_Float16>(ef0), static_cast<_Float16>(ef1)};
                    const wh2_t s2_23 = {static_cast<_Float16>(ef2), static_cast<_Float16>(ef3)};
                    union8_store_v_transposed_rotg4_4bit(
                        s.u.buf, t_d, kg_st, half_st,
                        vw_cur[0], vw_cur[1], vw_cur[2], vw_cur[3],
                        s2_01, s2_23, m_pack);
                    if (half_blk == 0u) load_v_words(1u, vw_cur);
                } else {
                    uint32_t v_nf_bits = 0u;
                    const uint32_t sink_tok_stride = a.kv_heads * kD;
                    const uint32_t sid0 = s.v_sink_id[tok_base + 0u];
                    const uint32_t sid1 = s.v_sink_id[tok_base + 1u];
                    const uint32_t sid2 = s.v_sink_id[tok_base + 2u];
                    const uint32_t sid3 = s.v_sink_id[tok_base + 3u];
                    auto dec_v_word = [&](uint32_t c, uint32_t r, uint32_t sid_r, bool sk_r,
                                          uint32_t m_r, float ef_r, uint32_t w_r) -> uint32_t {
                        if (sk_r) {
                            const uint16_t* sp =
                                v_sink_pool +
                                ((static_cast<std::size_t>(a.layer) * sink_slots + sid_r) *
                                     sink_slot_tokens + v_off0 + r) * sink_tok_stride +
                                static_cast<std::size_t>(h_kv) * kD + 8u * t_d + 2u * c;
                            const uint32_t raw = *reinterpret_cast<const uint32_t*>(sp);
                            v_nf_bits |= wmma_f16x2_nf_bit(raw);
                            return raw;
                        }
                        const _Float16 sh = static_cast<_Float16>(ef_r);
                        const wh2_t s2 = {sh, sh};
                        const uint32_t bv = (w_r >> (c * 8u)) & 0xFFu;
                        if (m_r == 0u) {
                            const uint32_t raw_p =
                                static_cast<uint32_t>(rot::kG4F16[bv & 0xFu]) |
                                (static_cast<uint32_t>(rot::kG4F16[bv >> 4u]) << 16u);
                            return __builtin_bit_cast(
                                uint32_t, __builtin_bit_cast(wh2_t, raw_p) * s2);
                        }
                        return wmma_decode_rotg4_byte_m4(bv, s2);
                    };
                    uint2* sVT = reinterpret_cast<uint2*>(s.u.buf);
#pragma nounroll
                    for (uint32_t c = 0u; c < 4u; ++c) {
                        const uint32_t r0 = dec_v_word(c, 0u, sid0, sk0, m0, ef0, vw_cur[0]);
                        const uint32_t r1 = dec_v_word(c, 1u, sid1, sk1, m1, ef1, vw_cur[1]);
                        const uint32_t r2 = dec_v_word(c, 2u, sid2, sk2, m2, ef2, vw_cur[2]);
                        const uint32_t r3 = dec_v_word(c, 3u, sid3, sk3, m3, ef3, vw_cur[3]);
                        const uint2 e0 = make_uint2(
                            __builtin_amdgcn_perm(r1, r0, 0x05040100u),
                            __builtin_amdgcn_perm(r3, r2, 0x05040100u));
                        const uint2 e1 = make_uint2(
                            __builtin_amdgcn_perm(r1, r0, 0x07060302u),
                            __builtin_amdgcn_perm(r3, r2, 0x07060302u));
                        const uint32_t d0 = 8u * t_d + 2u * c;
                        sVT[union8_v_u4_idx(d0, kg_st) * 2u + half_st] = e0;
                        sVT[union8_v_u4_idx(d0 + 1u, kg_st) * 2u + half_st] = e1;
                    }
                    if (v_nf_bits != 0u) any_need_exact = true;
                    if (half_blk == 0u) load_v_words(1u, vw_cur);
                }
            }
            __syncthreads();

            if (step + 1u < n_steps) {
                prefetch_k_step(step + 1u);
            } else {
                p_kw0 = make_uint4(0u, 0u, 0u, 0u);
                p_kw1 = make_uint4(0u, 0u, 0u, 0u);
                p_khdr = 0ull;
                p_sid = 0xFFFFFFFFu;
                p_meta = 0u;
            }

            auto load_sv = [&](uint32_t dt, uint32_t half) -> wh8_t {
                return wmma_u4_as_wh8(s.u.buf[union8_v_u4_idx(16u * dt + lo, 2u * half + hi)]);
            };
            if (act0) {
                wh8_t vf = load_sv(0u, 0u);
#pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    const wh8_t nxt = (dt < 15u) ? load_sv(dt + 1u, 0u) : vf;
                    O_acc[dt] = wmma_f16_16x16x16(vf, pf0, O_acc[dt]);
                    vf = nxt;
                }
            }
            if (act1) {
                wh8_t vf = load_sv(0u, 1u);
#pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    const wh8_t nxt = (dt < 15u) ? load_sv(dt + 1u, 1u) : vf;
                    O_acc[dt] = wmma_f16_16x16x16(vf, pf1, O_acc[dt]);
                    vf = nxt;
                }
            }
        }
    } else {
        const uint32_t t_k = wave;
        const uint32_t t_d = lane;

        auto load_half_kv_bf16_or_fp8 = [&](bool is_v, uint32_t st, uint32_t half_blk,
                                            uint4 dst[4]) {
            const uint32_t b_idx = 4u * half_blk + t_k;
            const uint32_t ub = st * 8u + b_idx;
            const bool ok = ub < ulen;
            const uint32_t blk = ok ? ublks[ub] : ublks[st * 8u];
            const uint32_t phys = block_table[blk / bpg];
            const uint32_t off0 = (blk % bpg) * kR;
            const uint8_t* pool_l = is_v ? v_layer : k_layer;
            uint32_t nf_bits = 0u;
            if constexpr (DType == KVCacheDType::BF16) {
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (ok) {
                        const std::size_t elem =
                            static_cast<std::size_t>(phys) * a.elems_per_page +
                            static_cast<std::size_t>(off0 + r) * a.elems_per_token +
                            static_cast<std::size_t>(h_kv) * kD + 8u * t_d;
                        const uint4 v =
                            *reinterpret_cast<const uint4*>(pool_l + elem * sizeof(bf16));
                        nf_bits |= wmma_bf16x2_needs_exact(v.x) | wmma_bf16x2_needs_exact(v.y) |
                                   wmma_bf16x2_needs_exact(v.z) | wmma_bf16x2_needs_exact(v.w);
                        dst[r] = v;
                    } else {
                        dst[r] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            } else {
                const float* sc_l = is_v ? v_scale_layer : k_scale_layer;
#pragma unroll
                for (uint32_t r = 0u; r < 4u; ++r) {
                    if (ok) {
                        const std::size_t elem =
                            static_cast<std::size_t>(phys) * a.elems_per_page +
                            static_cast<std::size_t>(off0 + r) * a.elems_per_token +
                            static_cast<std::size_t>(h_kv) * kD + 8u * t_d;
                        const std::size_t sc_idx =
                            (static_cast<std::size_t>(phys) * a.page_tokens + off0 + r) *
                                a.kv_heads + h_kv;
                        const uint2 raw = *reinterpret_cast<const uint2*>(pool_l + elem);
                        const float sc = sc_l[sc_idx];
                        if (!isfinite(sc)) nf_bits = 1u;
                        const float mul = is_v ? sc : 1.0f;
                        const auto lo0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.x), false);
                        const auto hi0 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.x), true);
                        const auto lo1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.y), false);
                        const auto hi1 = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(raw.y), true);
                        dst[r] = make_uint4(
                            wmma_pack_f32x2_bf16(lo0[0] * mul, lo0[1] * mul),
                            wmma_pack_f32x2_bf16(hi0[0] * mul, hi0[1] * mul),
                            wmma_pack_f32x2_bf16(lo1[0] * mul, lo1[1] * mul),
                            wmma_pack_f32x2_bf16(hi1[0] * mul, hi1[1] * mul));
                        nf_bits |= wmma_bf16x2_needs_exact(dst[r].x) | wmma_bf16x2_needs_exact(dst[r].y) |
                                   wmma_bf16x2_needs_exact(dst[r].z) | wmma_bf16x2_needs_exact(dst[r].w);
                    } else {
                        dst[r] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
            }
            if (nf_bits != 0u) any_need_exact = true;
        };

        auto store_half_k_16b = [&](uint32_t half_blk, const uint4 src[4]) {
#pragma unroll
            for (uint32_t r = 0u; r < 4u; ++r) {
                const uint32_t kk = 16u * half_blk + 4u * t_k + r;
                s.u.buf[kk * 32u + (t_d ^ (kk & 7u))] = src[r];
            }
        };
        auto store_half_v_16b = [&](uint32_t half_blk, const uint4 src[4]) {
            const uint32_t blk_idx = 4u * half_blk + t_k;
            union8_store_v_transposed_16b(src, s.u.buf, t_d, blk_idx >> 1u, blk_idx & 1u);
        };

        uint4 kv0[4];
        load_half_kv_bf16_or_fp8(false, 0u, 0u, kv0);

        for (uint32_t step = 0u; step < n_steps; ++step) {
            if (step > 0u) __syncthreads();
            store_half_k_16b(0u, kv0);
            load_half_kv_bf16_or_fp8(false, step, 1u, kv0);

            float fp8_k_scale_lane = scale_log2e;
            if constexpr (DType == KVCacheDType::FP8_E4M3) {
                const uint32_t b_id = lane >> 2u;
                const uint32_t c_id = lane & 3u;
                const uint32_t ub_s = step * 8u + b_id;
                if (ub_s < ulen) {
                    const uint32_t blk_s = ublks[ub_s];
                    const uint32_t phys_s = block_table[blk_s / bpg];
                    const uint32_t off_s = (blk_s % bpg) * kR + c_id;
                    const std::size_t sc_idx =
                        (static_cast<std::size_t>(phys_s) * a.page_tokens + off_s) *
                            a.kv_heads + h_kv;
                    const float sc = k_scale_layer[sc_idx];
                    if (!isfinite(sc)) any_need_exact = true;
                    fp8_k_scale_lane = scale_log2e * sc;
                } else {
                    fp8_k_scale_lane = 0.0f;
                }
            }

            auto blk_vis4 = [&](uint32_t b_idx) -> uint32_t {
                const uint32_t ub = step * 8u + b_idx;
                if (ub >= ulen) return 0u;
                if (((umsks[ub] >> ri_in_tile) & 1u) == 0u) return 0u;
                const uint32_t tok0 = ublks[ub] * kR;
                if (tok0 >= vis_me) return 0u;
                const uint32_t rem = vis_me - tok0;
                return rem >= kR ? 0xFu : ((1u << rem) - 1u);
            };
            const uint32_t vis16 = q_live
                ? (blk_vis4(2u * hi + 0u) |
                   (blk_vis4(2u * hi + 1u) << 4u) |
                   (blk_vis4(4u + 2u * hi + 0u) << 8u) |
                   (blk_vis4(4u + 2u * hi + 1u) << 12u))
                : 0u;

            store_half_k_16b(1u, kv0);
            __syncthreads();

            const bool act0 = __any((vis16 & 0x00FFu) != 0u);
            const bool act1 = __any((vis16 & 0xFF00u) != 0u);
            wf8_t S0 = wf8_t{};
            wf8_t S1 = wf8_t{};

            if (act0 && act1) {
#pragma unroll 2
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t dc = 2u * c + hi;
                    const wb8_t qf = wmma_u4_as_wb8(qrow_u4[dc]);
                    const wb8_t kf0 = wmma_u4_as_wb8(s.u.buf[lo * 32u + (dc ^ (lo & 7u))]);
                    const wb8_t kf1 = wmma_u4_as_wb8(s.u.buf[(16u + lo) * 32u + (dc ^ (lo & 7u))]);
                    S0 = wmma_bf16_16x16x16(kf0, qf, S0);
                    S1 = wmma_bf16_16x16x16(kf1, qf, S1);
                }
            } else if (act0) {
#pragma unroll 2
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t dc = 2u * c + hi;
                    const wb8_t qf = wmma_u4_as_wb8(qrow_u4[dc]);
                    const wb8_t kf0 = wmma_u4_as_wb8(s.u.buf[lo * 32u + (dc ^ (lo & 7u))]);
                    S0 = wmma_bf16_16x16x16(kf0, qf, S0);
                }
            } else if (act1) {
#pragma unroll 2
                for (uint32_t c = 0u; c < 16u; ++c) {
                    const uint32_t dc = 2u * c + hi;
                    const wb8_t qf = wmma_u4_as_wb8(qrow_u4[dc]);
                    const wb8_t kf1 = wmma_u4_as_wb8(s.u.buf[(16u + lo) * 32u + (dc ^ (lo & 7u))]);
                    S1 = wmma_bf16_16x16x16(kf1, qf, S1);
                }
            }

            load_half_kv_bf16_or_fp8(true, step, 0u, kv0);
            __syncthreads();
            store_half_v_16b(0u, kv0);
            load_half_kv_bf16_or_fp8(true, step, 1u, kv0);

            wb8_t pf0 = wb8_t{};
            wb8_t pf1 = wb8_t{};
            if (act0 || act1) {
                float tmax = -INFINITY;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float ks0 = (DType == KVCacheDType::BF16)
                        ? scale_log2e
                        : __shfl(fp8_k_scale_lane, static_cast<int>(8u * hi + e), 32);
                    const float ks1 = (DType == KVCacheDType::BF16)
                        ? scale_log2e
                        : __shfl(fp8_k_scale_lane, static_cast<int>(16u + 8u * hi + e), 32);
                    const float v0 = (q_live && (((vis16 >> e) & 1u) != 0u))
                        ? (S0[e] * ks0)
                        : -INFINITY;
                    const float v1 = (q_live && (((vis16 >> (8u + e)) & 1u) != 0u))
                        ? (S1[e] * ks1)
                        : -INFINITY;
                    if ((((vis16 >> e) & 1u) && !isfinite(v0)) ||
                        (((vis16 >> (8u + e)) & 1u) && !isfinite(v1))) any_need_exact = true;
                    S0[e] = v0;
                    S1[e] = v1;
                    tmax = fmaxf(tmax, fmaxf(v0, v1));
                }
                tmax = fmaxf(tmax, __shfl_xor(tmax, 16, 32));

                const bool need_init = (m_run == -INFINITY) && (tmax > -INFINITY);
                const bool need_grow = (m_run != -INFINITY) && (tmax > m_run + 4.0f);
                float alpha = 1.0f;
                if (need_init) {
                    m_run = tmax;
                } else if (need_grow) {
                    alpha = exp2f(m_run - tmax);
                    l_run *= alpha;
                    m_run = tmax;
                }
                if (__any(need_grow)) {
                    const wf8_t av = {alpha, alpha, alpha, alpha, alpha, alpha, alpha, alpha};
#pragma unroll
                    for (uint32_t dt = 0u; dt < 16u; ++dt) O_acc[dt] *= av;
                }

                float psum = 0.0f;
                uint4 p0_u, p1_u;
                float pv0[8], pv1[8];
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    pv0[e] = (S0[e] != -INFINITY) ? exp2f(S0[e] - m_run) : 0.0f;
                    pv1[e] = (S1[e] != -INFINITY) ? exp2f(S1[e] - m_run) : 0.0f;
                    psum += pv0[e] + pv1[e];
                }
                p0_u = make_uint4(
                    wmma_pack_f32x2_bf16(pv0[0], pv0[1]),
                    wmma_pack_f32x2_bf16(pv0[2], pv0[3]),
                    wmma_pack_f32x2_bf16(pv0[4], pv0[5]),
                    wmma_pack_f32x2_bf16(pv0[6], pv0[7]));
                p1_u = make_uint4(
                    wmma_pack_f32x2_bf16(pv1[0], pv1[1]),
                    wmma_pack_f32x2_bf16(pv1[2], pv1[3]),
                    wmma_pack_f32x2_bf16(pv1[4], pv1[5]),
                    wmma_pack_f32x2_bf16(pv1[6], pv1[7]));
                pf0 = wmma_u4_as_wb8(p0_u);
                pf1 = wmma_u4_as_wb8(p1_u);
                psum += __shfl_xor(psum, 16, 32);
                l_run += psum;
            }

            store_half_v_16b(1u, kv0);
            __syncthreads();
            if (step + 1u < n_steps) load_half_kv_bf16_or_fp8(false, step + 1u, 0u, kv0);

            auto load_sv = [&](uint32_t dt, uint32_t half) -> wb8_t {
                return wmma_u4_as_wb8(s.u.buf[union8_v_u4_idx(16u * dt + lo, 2u * half + hi)]);
            };
            if (act0) {
                wb8_t vf = load_sv(0u, 0u);
#pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    const wb8_t nxt = (dt < 15u) ? load_sv(dt + 1u, 0u) : vf;
                    O_acc[dt] = wmma_bf16_16x16x16(vf, pf0, O_acc[dt]);
                    vf = nxt;
                }
            }
            if (act1) {
                wb8_t vf = load_sv(0u, 1u);
#pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    const wb8_t nxt = (dt < 15u) ? load_sv(dt + 1u, 1u) : vf;
                    O_acc[dt] = wmma_bf16_16x16x16(vf, pf1, O_acc[dt]);
                    vf = nxt;
                }
            }
        }
    }
    }

    if (q_live && ((m_run != -INFINITY && !isfinite(m_run)) || !isfinite(l_run))) {
        any_need_exact = true;
    }
    if (tid == 0u) s.any_nf = 0u;
    __syncthreads();
    if (__any(any_need_exact)) {
        if (lane == 0u) atomicOr(&s.any_nf, 1u);
    }
    __syncthreads();
    if (s.any_nf != 0u) [[unlikely]] {
        if (tid == 0u) {
            tile_fallback[fb_idx] = 1u;
            atomicOr(&any_fallback[1], 1u);
        }
        return;
    }
    if (tid == 0u) tile_fallback[fb_idx] = 0u;

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    auto store_tile_f32 = [&](float* base, uint32_t dt, wf8_t ov) {
        float* dst = base + dt * 16u + 8u * hi;
        *reinterpret_cast<float4*>(dst) = make_float4(
            ov[0] * inv_l, ov[1] * inv_l, ov[2] * inv_l, ov[3] * inv_l);
        *reinterpret_cast<float4*>(dst + 4u) = make_float4(
            ov[4] * inv_l, ov[5] * inv_l, ov[6] * inv_l, ov[7] * inv_l);
    };

    if constexpr (DType == KVCacheDType::ROTG4) {
        for (uint32_t m = 0u; m < 16u; ++m) {
            const uint32_t r_off = m >> 3u;
            const uint32_t h_g = m & 7u;
            const uint32_t sq = q0 + 2u * wave + r_off;
            if (sq >= a.rows || h_g >= QPerKv) continue;
            if (lo == m) {
                float* dst_s = &s.u.out_stage[wave][0];
#pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) store_tile_f32(dst_s, dt, O_acc[dt]);
            }
            wmma_wave_lds_fence();
            float ov[8];
            const float4 f0 = *reinterpret_cast<const float4*>(&s.u.out_stage[wave][lane * 8u]);
            const float4 f1 = *reinterpret_cast<const float4*>(&s.u.out_stage[wave][lane * 8u + 4u]);
            ov[0] = f0.x; ov[1] = f0.y; ov[2] = f0.z; ov[3] = f0.w;
            ov[4] = f1.x; ov[5] = f1.y; ov[6] = f1.z; ov[7] = f1.w;
            rot::wht32_warp(ov, lane);
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) {
                ov[d] = wmma_apply_sign_xor(ov[d], lane * 8u + d, rot::kSaltVO);
            }
            float* dst = static_cast<float*>(a.output) +
                         static_cast<std::size_t>(sq) * a.output_row_stride +
                         static_cast<std::size_t>(h_kv * QPerKv + h_g) * kD + lane * 8u;
            *reinterpret_cast<float4*>(dst) = make_float4(ov[0], ov[1], ov[2], ov[3]);
            *reinterpret_cast<float4*>(dst + 4u) = make_float4(ov[4], ov[5], ov[6], ov[7]);
            wmma_wave_lds_fence();
        }
    } else {
        if (q_live) {
            float* dst_row = static_cast<float*>(a.output) +
                             static_cast<std::size_t>(my_q) * a.output_row_stride +
                             static_cast<std::size_t>(head) * kD;
#pragma unroll
            for (uint32_t dt = 0u; dt < 16u; ++dt) store_tile_f32(dst_row, dt, O_acc[dt]);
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
    (void)union_blks;
    (void)union_mask;
    (void)union_len;
    (void)q_rot;
    (void)q_nf;
    (void)tile_fallback;
    (void)any_fallback;
    (void)tier;
#endif
}

template <KVCacheDType DType, uint32_t QPerKv>
__global__ __launch_bounds__(32u, 1u) void qsa_sparse_union8_fallback_kernel(
    PagedAttentionCommonArgs a,
    const uint8_t* __restrict__ k_pool,
    const uint8_t* __restrict__ v_pool,
    const float* __restrict__ k_scales,
    const float* __restrict__ v_scales,
    const uint16_t* __restrict__ k_sink_pool,
    const uint16_t* __restrict__ v_sink_pool,
    const uint32_t* __restrict__ page_sink_ids,
    uint32_t sink_slots, uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    const int32_t* __restrict__ dense_blocks,
    const uint32_t* __restrict__ dense_counts,
    uint32_t dense_row_stride,
    const uint8_t* __restrict__ tile_fallback,
    const uint32_t* __restrict__ any_fallback,
    RotG4TierView tier = {}) {
    if constexpr (DType == KVCacheDType::ROTG4) a.layer = 0u;
#if defined(__gfx1201__) || defined(__gfx1200__)
    if (any_fallback[1] == 0u) return;
    const uint32_t row = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    if (row >= a.rows || h_kv >= a.kv_heads) return;
    const uint32_t tile = row / kQsaUnion8TileRows;
    if (tile_fallback[static_cast<std::size_t>(tile) * a.kv_heads + h_kv] == 0u) return;
    wmma_exact_f32_fallback<DType, QPerKv, true>(
        a, k_pool, v_pool, k_scales, v_scales,
        k_sink_pool, v_sink_pool, page_sink_ids, sink_slots, sink_slot_tokens,
        rotg4_format, dense_blocks, dense_counts, dense_row_stride,
        row, 1u, h_kv, threadIdx.x, tier);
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
    (void)dense_blocks;
    (void)dense_counts;
    (void)dense_row_stride;
    (void)tile_fallback;
    (void)any_fallback;
    (void)tier;
#endif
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

static uint64_t qsa_align256(uint64_t bytes) {
    return (bytes + 255ull) & ~255ull;
}

uint64_t qsa_sparse_union8_scratch_bytes(uint32_t rows, uint32_t kv_heads) {
    if (rows == 0u) return 0ull;
    const uint64_t n_tiles =
        (static_cast<uint64_t>(rows) + kQsaUnion8TileRows - 1u) / kQsaUnion8TileRows;
    const uint64_t len_bytes = qsa_align256(n_tiles * sizeof(int32_t));
    const uint64_t blks_bytes =
        qsa_align256(n_tiles * kQsaUnion8MaxBlocks * sizeof(uint32_t));
    const uint64_t mask_bytes =
        qsa_align256(n_tiles * kQsaUnion8MaxBlocks * sizeof(uint8_t));
    const uint64_t fb_bytes = qsa_align256(n_tiles * (kv_heads > 0u ? kv_heads : 1u));
    const uint64_t flag_bytes = 256ull;
    return len_bytes + blks_bytes + mask_bytes + fb_bytes + flag_bytes;
}

uint64_t qsa_sparse_union8_q_rot_bytes(uint32_t rows, uint32_t q_heads) {
    if (rows == 0u || q_heads == 0u) return 0ull;
    const uint64_t heads = static_cast<uint64_t>(rows) * q_heads;
    const uint64_t nf_bytes = qsa_align256(rows);
    constexpr uint64_t head_bytes = kD * sizeof(uint16_t);
    if (heads > (UINT64_MAX - nf_bytes) / head_bytes) return UINT64_MAX;
    return heads * head_bytes + nf_bytes;
}

static bool qsa_union_prefill_disabled() {
    static const bool disabled = [] {
        const char* env = std::getenv("SHELF_DISABLE_QSA_UNION_PREFILL");
        return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    return disabled;
}

static bool qsa_sparse_dense_valid(const QsaSparseDenseBlocks& dense) {
    return dense.blocks != nullptr && dense.counts != nullptr && dense.row_stride != 0u;
}

static bool qsa_sparse_dense_partial(const QsaSparseDenseBlocks& dense) {
    const bool any = dense.blocks != nullptr || dense.counts != nullptr;
    return any && !qsa_sparse_dense_valid(dense);
}

template <KVCacheDType DType, uint32_t QPerKv>
static bool try_launch_qsa_sparse_union8_wmma(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    hipStream_t stream, const QsaSparseDenseBlocks& dense, hipError_t& err_out) {
    if constexpr (QPerKv > 8u) {
        return false;
    } else {
        if (qsa_union_prefill_disabled() || common.rows < kQsaUnion8MinRows ||
            dense.union_scratch == nullptr || (reinterpret_cast<uintptr_t>(dense.union_scratch) & 3u)) {
            return false;
        }
        const uint64_t union_bytes =
            qsa_sparse_union8_scratch_bytes(common.rows, common.kv_heads);
        if (dense.union_scratch_bytes < union_bytes) return false;

        uint16_t* q_rot = nullptr;
        uint8_t* q_nf = nullptr;
        if constexpr (DType == KVCacheDType::ROTG4) {
            const uint64_t q_rot_bytes =
                qsa_sparse_union8_q_rot_bytes(common.rows, common.q_heads);
            if (q_rot_bytes == UINT64_MAX) return false;
            const uint64_t q_bytes = q_rot_bytes - qsa_align256(common.rows);
            const uintptr_t q_addr = reinterpret_cast<uintptr_t>(dense.q_rot_scratch);
            const uintptr_t union_addr = reinterpret_cast<uintptr_t>(dense.union_scratch);
            const bool disjoint = q_addr >= union_addr ? q_addr - union_addr >= union_bytes
                                                       : union_addr - q_addr >= q_rot_bytes;
            uint8_t* q_base = nullptr;
            if (dense.q_rot_scratch != nullptr && dense.q_rot_scratch_bytes >= q_rot_bytes &&
                (q_addr & 15u) == 0u && disjoint) {
                q_base = static_cast<uint8_t*>(dense.q_rot_scratch);
            } else if (dense.union_scratch_bytes - union_bytes >= q_rot_bytes &&
                       (union_addr & 15u) == 0u) {
                q_base = static_cast<uint8_t*>(dense.union_scratch) + union_bytes;
            } else {
                return false;
            }
            q_rot = reinterpret_cast<uint16_t*>(q_base);
            q_nf = q_base + q_bytes;
        }

        const uint32_t n_tiles =
            1u + (common.rows - 1u) / kQsaUnion8TileRows;
        const uint64_t len_bytes = qsa_align256(static_cast<uint64_t>(n_tiles) * sizeof(int32_t));
        const uint64_t blks_bytes =
            qsa_align256(static_cast<uint64_t>(n_tiles) * kQsaUnion8MaxBlocks * sizeof(uint32_t));
        const uint64_t mask_bytes =
            qsa_align256(static_cast<uint64_t>(n_tiles) * kQsaUnion8MaxBlocks * sizeof(uint8_t));
        const uint64_t fb_bytes =
            qsa_align256(static_cast<uint64_t>(n_tiles) * common.kv_heads);

        uint8_t* base = static_cast<uint8_t*>(dense.union_scratch);
        int32_t* union_len = reinterpret_cast<int32_t*>(base);
        uint32_t* union_blks = reinterpret_cast<uint32_t*>(base + len_bytes);
        uint8_t* union_mask = base + len_bytes + blks_bytes;
        uint8_t* tile_fallback = union_mask + mask_bytes;
        uint32_t* any_fallback = reinterpret_cast<uint32_t*>(tile_fallback + fb_bytes);

        err_out = hipMemsetAsync(any_fallback, 0, 2u * sizeof(uint32_t), stream);
        if (err_out != hipSuccess) return true;

        const uint32_t max_union_cap =
            (DType == KVCacheDType::ROTG4) ? kQsaUnion8MaxBlocks : 1536u;
        const uint32_t bpg = common.page_tokens / kR;
        qsa_sparse_union8_build_kernel<<<n_tiles, 256u, 0, stream>>>(
            dense.blocks, dense.counts, dense.row_stride,
            common.row_sequence_slots, common.row_positions,
            common.block_tables, common.block_table_stride, bpg, common.num_pages,
            common.rows, common.max_sequences, common.mask_blocks, max_union_cap,
            union_blks, union_mask, union_len, any_fallback);
        err_out = hipGetLastError();
        if (err_out != hipSuccess) return true;

        if constexpr (DType == KVCacheDType::ROTG4) {
            qsa_sparse_union8_prep_q_rotg4_kernel<<<common.rows, 256u, 0, stream>>>(
                common.q, common.q_row_stride, common.row_sequence_slots,
                common.rows, common.q_heads, common.max_sequences,
                rotg4_format.k_bits, q_rot, q_nf);
            err_out = hipGetLastError();
            if (err_out != hipSuccess) return true;
        }

        const RotG4TierView tier{
            dense.k_host_pool, dense.v_host_pool, dense.vram_num_pages, dense.host_num_pages};
        const dim3 grid(n_tiles, common.kv_heads);
        qsa_sparse_union8_wmma_kernel<DType, QPerKv><<<grid, 128u, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales,
            k_sink_pool, v_sink_pool, page_sink_ids, sink_slots, sink_slot_tokens,
            rotg4_format, union_blks, union_mask, union_len, q_rot, q_nf,
            tile_fallback, any_fallback, tier);
        err_out = hipGetLastError();
        if (err_out != hipSuccess) return true;

        const dim3 fb_grid(common.rows, common.kv_heads);
        qsa_sparse_prefill_wmma_kernel<DType, QPerKv, true><<<fb_grid, 32u, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales,
            k_sink_pool, v_sink_pool, page_sink_ids, sink_slots, sink_slot_tokens,
            rotg4_format, dense.blocks, dense.counts, dense.row_stride,
            union_len, any_fallback, tier);
        err_out = hipGetLastError();
        if (err_out != hipSuccess) return true;

        qsa_sparse_union8_fallback_kernel<DType, QPerKv><<<fb_grid, 32u, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales,
            k_sink_pool, v_sink_pool, page_sink_ids, sink_slots, sink_slot_tokens,
            rotg4_format, dense.blocks, dense.counts, dense.row_stride,
            tile_fallback, any_fallback, tier);
        err_out = hipGetLastError();
        return true;
    }
}

template <KVCacheDType DType, uint32_t QPerKv>
hipError_t launch_qsa_sparse_prefill_wmma_typed(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    hipStream_t stream, QsaSparseDenseBlocks dense) {
    if (qsa_sparse_dense_partial(dense)) return hipErrorInvalidValue;
    const bool use_dense = qsa_sparse_dense_valid(dense);
    if (common.q == nullptr || common.output == nullptr ||
        (common.block_mask == nullptr && !use_dense) ||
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
        (common.page_tokens % kR) != 0u ||
        (common.elems_per_token % kDimsPerLane) != 0u ||
        (common.q_row_stride % kDimsPerLane) != 0u ||
        (common.output_row_stride % kDimsPerLane) != 0u)
        return hipErrorInvalidValue;
    if (!use_dense &&
        (common.mask_stride < ((uint64_t(common.mask_blocks) + 31u) / 32u) * 4u ||
         (common.mask_stride % 4u) != 0u ||
         (reinterpret_cast<uintptr_t>(common.block_mask) & 3u) != 0u))
        return hipErrorInvalidValue;
    if (common.tree_anc_offsets != nullptr) return hipErrorInvalidValue;
    const RotG4TierView tier{
        dense.k_host_pool, dense.v_host_pool, dense.vram_num_pages, dense.host_num_pages};
    if (!detail::device_supports_gfx12_wmma()) {
        const dim3 grid(1u, common.kv_heads, common.rows);
        const dim3 block(32u, kWarps<QPerKv>);
        if (use_dense) {
            qsa_sparse_attention_kernel<DType, false, QPerKv, true><<<grid, block, 0, stream>>>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, nullptr, 1u,
                dense.blocks, dense.counts, dense.row_stride, tier);
        } else {
            qsa_sparse_attention_kernel<DType, false, QPerKv, false><<<grid, block, 0, stream>>>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, nullptr, 1u,
                nullptr, nullptr, 0u, tier);
        }
        return hipGetLastError();
    }
    if (use_dense) {
        hipError_t uerr = hipSuccess;
        if (try_launch_qsa_sparse_union8_wmma<DType, QPerKv>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, stream, dense, uerr)) {
            return uerr;
        }
    }
    const dim3 grid(common.rows, common.kv_heads);
    if (use_dense) {
        qsa_sparse_prefill_wmma_kernel<DType, QPerKv, true><<<grid, 32u, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
            dense.blocks, dense.counts, dense.row_stride, nullptr, nullptr, tier);
    } else {
        qsa_sparse_prefill_wmma_kernel<DType, QPerKv, false><<<grid, 32u, 0, stream>>>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
            nullptr, nullptr, 0u, nullptr, nullptr, tier);
    }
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
    hipStream_t stream, uint32_t q_per_kv, QsaSparseDenseBlocks dense) {
    if (q_per_kv == kQsaSparseQPerKvWide)
        return launch_qsa_sparse_prefill_wmma_typed<DType, kQsaSparseQPerKvWide>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, stream, dense);
    if (q_per_kv == kQsaSparseQPerKvOct)
        return launch_qsa_sparse_prefill_wmma_typed<DType, kQsaSparseQPerKvOct>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, stream, dense);
    return launch_qsa_sparse_prefill_wmma_typed<DType, kQsaSparseQPerKv>(
        common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, stream, dense);
}

template <KVCacheDType DType, uint32_t QPerKv>
hipError_t launch_qsa_sparse_attention_typed(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat rotg4_format,
    float* partials, uint32_t splits, hipStream_t stream,
    QsaSparseDenseBlocks dense) {
    if (qsa_sparse_dense_partial(dense)) return hipErrorInvalidValue;
    const bool use_dense = qsa_sparse_dense_valid(dense);
    if (common.q == nullptr || common.output == nullptr ||
        (common.block_mask == nullptr && !use_dense) ||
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
    if (!use_dense &&
        (common.mask_stride < ((uint64_t(common.mask_blocks) + 31u) / 32u) * 4u ||
         (common.mask_stride % 4u) != 0u ||
         (reinterpret_cast<uintptr_t>(common.block_mask) & 3u) != 0u))
        return hipErrorInvalidValue;
    if (splits > 1u && partials == nullptr) return hipErrorInvalidValue;
    if (common.tree_anc_offsets != nullptr) return hipErrorInvalidValue;

    if (splits == 1u && common.rows >= kQsaSparseWmmaPrefillMinRows &&
        detail::device_supports_gfx12_wmma()) {
        if (use_dense) {
            hipError_t uerr = hipSuccess;
            if (try_launch_qsa_sparse_union8_wmma<DType, QPerKv>(
                    common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                    page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, stream, dense,
                    uerr)) {
                return uerr;
            }
        }
        const RotG4TierView tier{
            dense.k_host_pool, dense.v_host_pool, dense.vram_num_pages, dense.host_num_pages};
        const dim3 grid(common.rows, common.kv_heads);
        if (use_dense) {
            qsa_sparse_prefill_wmma_kernel<DType, QPerKv, true><<<grid, 32u, 0, stream>>>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
                dense.blocks, dense.counts, dense.row_stride, nullptr, nullptr, tier);
        } else {
            qsa_sparse_prefill_wmma_kernel<DType, QPerKv, false><<<grid, 32u, 0, stream>>>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
                nullptr, nullptr, 0u, nullptr, nullptr, tier);
        }
        return hipGetLastError();
    }

    const RotG4TierView tier{
        dense.k_host_pool, dense.v_host_pool, dense.vram_num_pages, dense.host_num_pages};
    const dim3 grid(splits > 1u ? splits : 1u, common.kv_heads, common.rows);
    const dim3 block(32u, kWarps<QPerKv>);
    if (splits > 1u) {
        if (use_dense) {
            qsa_sparse_attention_kernel<DType, true, QPerKv, true><<<grid, block, 0, stream>>>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, partials, splits,
                dense.blocks, dense.counts, dense.row_stride, tier);
        } else {
            qsa_sparse_attention_kernel<DType, true, QPerKv, false><<<grid, block, 0, stream>>>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, partials, splits,
                nullptr, nullptr, 0u, tier);
        }
    } else {
        if (use_dense) {
            qsa_sparse_attention_kernel<DType, false, QPerKv, true><<<grid, block, 0, stream>>>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, partials, splits,
                dense.blocks, dense.counts, dense.row_stride, tier);
        } else {
            qsa_sparse_attention_kernel<DType, false, QPerKv, false><<<grid, block, 0, stream>>>(
                common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format, partials, splits,
                nullptr, nullptr, 0u, tier);
        }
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
    float* partials, uint32_t splits, hipStream_t stream, uint32_t q_per_kv,
    QsaSparseDenseBlocks dense) {
    if (q_per_kv == kQsaSparseQPerKvWide)
        return launch_qsa_sparse_attention_typed<DType, kQsaSparseQPerKvWide>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
            partials, splits, stream, dense);
    if (q_per_kv == kQsaSparseQPerKvOct)
        return launch_qsa_sparse_attention_typed<DType, kQsaSparseQPerKvOct>(
            common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
            page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
            partials, splits, stream, dense);
    return launch_qsa_sparse_attention_typed<DType, kQsaSparseQPerKv>(
        common, k_pool, v_pool, k_scales, v_scales, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, rotg4_format,
        partials, splits, stream, dense);
}

hipError_t launch_qsa_sparse_attention(const PagedAttentionCommonArgs& common,
                                       const bf16_t* k_pool, const bf16_t* v_pool,
                                       float* partials, uint32_t splits,
                                       hipStream_t stream, uint32_t q_per_kv,
                                       QsaSparseDenseBlocks dense) {
    return launch_qsa_sparse_attention_typed_q<KVCacheDType::BF16>(
        common, reinterpret_cast<const uint8_t*>(k_pool),
        reinterpret_cast<const uint8_t*>(v_pool), nullptr, nullptr, nullptr, nullptr,
        nullptr, 0u, 0u, RotG4KVCacheFormat{}, partials, splits, stream, q_per_kv, dense);
}

hipError_t launch_qsa_sparse_attention_fp8(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    float* partials, uint32_t splits, hipStream_t stream, uint32_t q_per_kv,
    QsaSparseDenseBlocks dense) {
    return launch_qsa_sparse_attention_typed_q<KVCacheDType::FP8_E4M3>(
        common, k_pool, v_pool, k_scales, v_scales, nullptr, nullptr,
        nullptr, 0u, 0u, RotG4KVCacheFormat{}, partials, splits, stream, q_per_kv, dense);
}

static void select_rotg4_layer(
    const PagedAttentionCommonArgs& a, RotG4KVCacheFormat format,
    uint32_t sink_slots, uint32_t sink_tokens, const uint8_t*& k, const uint8_t*& v,
    const uint16_t*& sink_k, const uint16_t*& sink_v, QsaSparseDenseBlocks& dense) {
    const uint32_t pages = dense.vram_num_pages ? dense.vram_num_pages : a.num_pages;
    const size_t stride = static_cast<size_t>(a.layer) * a.page_tokens * a.kv_heads;
    const size_t sink_offset = static_cast<size_t>(a.layer) * sink_slots * sink_tokens * a.kv_heads * a.head_dim;
    if (k) k += stride * pages * rotg4_k_slot_bytes(format);
    if (v) v += stride * pages * rotg4_v_slot_bytes(format);
    if (dense.k_host_pool) dense.k_host_pool += stride * dense.host_num_pages * rotg4_k_slot_bytes(format);
    if (dense.v_host_pool) dense.v_host_pool += stride * dense.host_num_pages * rotg4_v_slot_bytes(format);
    if (sink_k) sink_k += sink_offset;
    if (sink_v) sink_v += sink_offset;
}

hipError_t launch_qsa_sparse_attention_rotg4(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat format,
    float* partials, uint32_t splits, hipStream_t stream, uint32_t q_per_kv,
    QsaSparseDenseBlocks dense) {
    select_rotg4_layer(common, format, sink_slots, sink_slot_tokens, k_pool, v_pool, k_sink_pool, v_sink_pool, dense);
    return launch_qsa_sparse_attention_typed_q<KVCacheDType::ROTG4>(
        common, k_pool, v_pool, nullptr, nullptr, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, format,
        partials, splits, stream, q_per_kv, dense);
}

hipError_t launch_qsa_sparse_prefill_wmma_bf16(
    const PagedAttentionCommonArgs& common,
    const bf16_t* k_pool, const bf16_t* v_pool,
    hipStream_t stream, uint32_t q_per_kv, QsaSparseDenseBlocks dense) {
    return launch_qsa_sparse_prefill_wmma_typed_q<KVCacheDType::BF16>(
        common, reinterpret_cast<const uint8_t*>(k_pool),
        reinterpret_cast<const uint8_t*>(v_pool), nullptr, nullptr, nullptr, nullptr,
        nullptr, 0u, 0u, RotG4KVCacheFormat{}, stream, q_per_kv, dense);
}

hipError_t launch_qsa_sparse_prefill_wmma_fp8(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const float* k_scales, const float* v_scales,
    hipStream_t stream, uint32_t q_per_kv, QsaSparseDenseBlocks dense) {
    return launch_qsa_sparse_prefill_wmma_typed_q<KVCacheDType::FP8_E4M3>(
        common, k_pool, v_pool, k_scales, v_scales, nullptr, nullptr,
        nullptr, 0u, 0u, RotG4KVCacheFormat{}, stream, q_per_kv, dense);
}

hipError_t launch_qsa_sparse_prefill_wmma_rotg4(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool, const uint8_t* v_pool,
    const uint16_t* k_sink_pool, const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids, uint32_t sink_slots,
    uint32_t sink_slot_tokens, RotG4KVCacheFormat format,
    hipStream_t stream, uint32_t q_per_kv, QsaSparseDenseBlocks dense) {
    select_rotg4_layer(common, format, sink_slots, sink_slot_tokens, k_pool, v_pool, k_sink_pool, v_sink_pool, dense);
    return launch_qsa_sparse_prefill_wmma_typed_q<KVCacheDType::ROTG4>(
        common, k_pool, v_pool, nullptr, nullptr, k_sink_pool, v_sink_pool,
        page_sink_ids, sink_slots, sink_slot_tokens, format, stream, q_per_kv, dense);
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

#if defined(SHELF_GPU_MCU_HSACO)
template <KVCacheDType DType>
__device__ __forceinline__ void mcu_qsa_sparse_attn_b1_dispatch(
    const ::shelf::runtime::gpu_mcu::McuQsaSparseAttnB1Args* w) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t split = blockIdx.x;
    const uint32_t h_kv = blockIdx.y;
    const RotG4TierView tier{
        w->k_host_pool, w->v_host_pool, w->vram_num_pages, w->host_num_pages};
    const bool use_dense =
        w->dense_blocks != nullptr && w->dense_counts != nullptr && w->dense_counts[0] != 0u;
    if (use_dense) {
        qsa_sparse_attention_body<DType, true, kQsaSparseQPerKvOct, true>(
            w->common, w->k_pool, w->v_pool, w->k_scales, w->v_scales,
            w->k_sink_pool, w->v_sink_pool, w->page_sink_ids, w->sink_slots,
            w->sink_slot_tokens, w->rotg4_format, w->partials, w->splits,
            w->dense_blocks, w->dense_counts, w->dense_row_stride, tier,
            lane, warp, split, h_kv, 0u);
    } else {
        qsa_sparse_attention_body<DType, true, kQsaSparseQPerKvOct, false>(
            w->common, w->k_pool, w->v_pool, w->k_scales, w->v_scales,
            w->k_sink_pool, w->v_sink_pool, w->page_sink_ids, w->sink_slots,
            w->sink_slot_tokens, w->rotg4_format, w->partials, w->splits,
            nullptr, nullptr, 0u, tier,
            lane, warp, split, h_kv, 0u);
    }
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_qsa_sparse_attn_rotg4_b1(
    const ::shelf::runtime::gpu_mcu::McuQsaSparseAttnB1Args* w) {
    mcu_qsa_sparse_attn_b1_dispatch<KVCacheDType::ROTG4>(w);
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_qsa_sparse_attn_bf16_b1(
    const ::shelf::runtime::gpu_mcu::McuQsaSparseAttnB1Args* w) {
    mcu_qsa_sparse_attn_b1_dispatch<KVCacheDType::BF16>(w);
}

extern "C" __global__ __launch_bounds__(128)
void shelf_gpu_mcu_qsa_sparse_attn_fp8_b1(
    const ::shelf::runtime::gpu_mcu::McuQsaSparseAttnB1Args* w) {
    mcu_qsa_sparse_attn_b1_dispatch<KVCacheDType::FP8_E4M3>(w);
}
#endif

}  // namespace shelf::kernel
