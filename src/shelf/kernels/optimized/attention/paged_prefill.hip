#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/detail/attention_paged_common.h>
#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/kernels/kv_types.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cfloat>
#include <type_traits>

namespace shelf::kernel {

namespace { namespace v_prefill_bf16 {

using bf16 = __hip_bfloat16;

using wbf8_t = short __attribute__((ext_vector_type(8)));
using wf8_t = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kWaves = 8u;
constexpr uint32_t kThreads = kWaves * 32u;
constexpr uint32_t kPageTokens = 16u;
constexpr uint32_t kSmaxPitch = 17u;
constexpr uint32_t kPPitch = 24u;
constexpr uint32_t kRowsPerPass = kThreads / 8u;
constexpr uint32_t kPageBitmapWords = 512u;

static_assert(kThreads == kPagedAttentionPrefillBlock);
static_assert(32u == kPagedAttentionPrefillTileRows);

__device__ __forceinline__ unsigned short f2bf(float f) {
    return static_cast<unsigned short>((__builtin_bit_cast(unsigned, f) + 0x8000u) >> 16u);
}

__device__ __forceinline__ float fast_exp2(float x) {
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
}

__device__ __forceinline__ uint32_t lane_xor1(uint32_t x) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(x), 0xb1, 0xf, 0xf, true));
}

__device__ __forceinline__ uint32_t lane_xor2(uint32_t x) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_mov_dpp(static_cast<int>(x), 0x4e, 0xf, 0xf, true));
}

__device__ __forceinline__ uint32_t lane_xor4(uint32_t x) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlane16(
            0, static_cast<int>(x), 0x32107654u, 0xba98fedcu, false, false));
}

__device__ __forceinline__ uint32_t lane_xor8(uint32_t x) {
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlane16(
            0, static_cast<int>(x), 0xfedcba98u, 0x76543210u, false, false));
}

__device__ __forceinline__ float lane_xor1_f(float x) {
    return __builtin_bit_cast(float, lane_xor1(__builtin_bit_cast(uint32_t, x)));
}

__device__ __forceinline__ float lane_xor2_f(float x) {
    return __builtin_bit_cast(float, lane_xor2(__builtin_bit_cast(uint32_t, x)));
}

__device__ __forceinline__ float lane_xor4_f(float x) {
    return __builtin_bit_cast(float, lane_xor4(__builtin_bit_cast(uint32_t, x)));
}

__device__ __forceinline__ float lane_xor8_f(float x) {
    return __builtin_bit_cast(float, lane_xor8(__builtin_bit_cast(uint32_t, x)));
}

__device__ __forceinline__ void transpose_store_v4x8_n32(
    uint4 v,
    uint32_t sub,
    uint32_t grp,
    uint32_t d_even,
    uint32_t swiz,
    uint2 (&v_lds)[256u][8u]) {
    const uint32_t w0 = v.x;
    const uint32_t w1 = v.y;
    const uint32_t w2 = v.z;
    const uint32_t w3 = v.w;

    const uint32_t t0 = lane_xor1((sub & 1u) ? w0 : w1);
    const uint32_t t1 = lane_xor1((sub & 1u) ? w2 : w3);

    const uint32_t r0 = (sub & 1u) ? t0 : w0;
    const uint32_t r1 = (sub & 1u) ? w1 : t0;
    const uint32_t r2 = (sub & 1u) ? t1 : w2;
    const uint32_t r3 = (sub & 1u) ? w3 : t1;

    const uint32_t u0 = lane_xor2((sub & 2u) ? r0 : r2);
    const uint32_t u1 = lane_xor2((sub & 2u) ? r1 : r3);

    const uint32_t p0 = (sub & 2u) ? u0 : r0;
    const uint32_t p1 = (sub & 2u) ? u1 : r1;
    const uint32_t p2 = (sub & 2u) ? r2 : u0;
    const uint32_t p3 = (sub & 2u) ? r3 : u1;

    uint2 out0;
    out0.x = (p0 & 0xFFFFu) | (p1 << 16u);
    out0.y = (p2 & 0xFFFFu) | (p3 << 16u);
    uint2 out1;
    out1.x = (p0 >> 16u) | (p1 & 0xFFFF0000u);
    out1.y = (p2 >> 16u) | (p3 & 0xFFFF0000u);

    const uint32_t odd_grp = grp & 1u;
    const uint2 first = odd_grp ? out1 : out0;
    const uint2 second = odd_grp ? out0 : out1;
    v_lds[d_even + odd_grp][swiz] = first;
    v_lds[d_even + (odd_grp ^ 1u)][swiz] = second;
}

__device__ __forceinline__ wbf8_t pack_frag(uint2 a, uint2 b) {
    union { unsigned w[4]; wbf8_t f; } u;
    u.w[0] = a.x; u.w[1] = a.y; u.w[2] = b.x; u.w[3] = b.y;
    return u.f;
}

__device__ __forceinline__ uint2 fp8_x4_to_bf16_exact_u2(uint32_t w) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using float2_t = float __attribute__((ext_vector_type(2)));
    const float2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    const float2_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    return make_uint2(
        __builtin_amdgcn_perm(__float_as_uint(lo[1]), __float_as_uint(lo[0]), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(hi[1]), __float_as_uint(hi[0]), 0x07060302u));
#else
    const uint32_t b0 = __float_as_uint(::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w & 0xFFu))) >> 16u;
    const uint32_t b1 = __float_as_uint(::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 8u) & 0xFFu))) >> 16u;
    const uint32_t b2 = __float_as_uint(::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 16u) & 0xFFu))) >> 16u;
    const uint32_t b3 = __float_as_uint(::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w >> 24u))) >> 16u;
    return make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
#endif
}

__device__ __forceinline__ wbf8_t frag_nk_fp8_to_bf16(
    const uint8_t* src, uint32_t pitch, uint32_t kbase, uint32_t lane, uint32_t tokens_here) {
    const uint32_t tok = lane & 15u;
    if (tok >= tokens_here) {
        return pack_frag(make_uint2(0u, 0u), make_uint2(0u, 0u));
    }
    const uint8_t* p = src + static_cast<size_t>(tok) * pitch + 4u * (lane >> 4u) + kbase;
    const uint32_t w0 = *reinterpret_cast<const uint32_t*>(p);
    const uint32_t w1 = *reinterpret_cast<const uint32_t*>(p + 8u);
    return pack_frag(fp8_x4_to_bf16_exact_u2(w0), fp8_x4_to_bf16_exact_u2(w1));
}

__device__ __forceinline__ wbf8_t frag_nk(
    const unsigned short* src, uint32_t pitch, uint32_t base, uint32_t kbase, uint32_t lane) {
    const unsigned short* p = src + static_cast<size_t>(base + (lane & 15u)) * pitch
        + 4u * (lane >> 4u) + kbase;
    const uint2 a = *reinterpret_cast<const uint2*>(p);
    const uint2 b = *reinterpret_cast<const uint2*>(p + 8);
    return pack_frag(a, b);
}

__device__ __forceinline__ wbf8_t frag_kn(
    const unsigned short* src, uint32_t pitch, uint32_t base, uint32_t kbase, uint32_t lane) {
    const uint32_t idx = base + (lane & 15u);
    const uint32_t k0 = kbase + 4u * (lane >> 4u);
    union { unsigned short h[8]; wbf8_t f; } u;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        u.h[e] = src[static_cast<size_t>(k0 + e) * pitch + idx];
        u.h[4u + e] = src[static_cast<size_t>(k0 + 8u + e) * pitch + idx];
    }
    return u.f;
}

__device__ __forceinline__ wf8_t wmma_bf16(wbf8_t a, wbf8_t b, wf8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ float group_max8(float x) {
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__device__ __forceinline__ float group_sum8(float x) {
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

template <uint32_t kTileRows>
struct PrefillSharedBase {
    static constexpr uint32_t kMTiles = kTileRows / 16u;
    static constexpr uint32_t kDimSplits = kWaves / kMTiles;
    float s_part[kMTiles][kDimSplits][16][kSmaxPitch];
    unsigned short p_tile[kTileRows][kPPitch];
    unsigned short p_tile_lo[kTileRows][kPPitch];
    float row_max[kTileRows];
    float row_sum[kTileRows];
    float row_alpha[kTileRows];
    uint32_t vis[kTileRows];
    uint32_t rows_here;
    uint32_t visible_max;
    uint32_t page_count;
    uint32_t invalid;
    const uint32_t* block_table;
    uint32_t page_bits[kPageBitmapWords];
};

template <uint32_t kHeadDim, uint32_t kTileRows>
struct PrefillSharedV0
    : PrefillSharedBase<kTileRows> {
    unsigned short v_page[2][kPageTokens][kHeadDim + 8u];
};

template <uint32_t kHeadDim, uint32_t kTileRows>
struct PrefillSharedFp8
    : PrefillSharedV0<kHeadDim, kTileRows> {
    float k_scale[kPageTokens];
    float v_scale[kPageTokens];
};

template <uint32_t kHeadDim, uint32_t kTileRows>
struct PrefillSharedKV
    : PrefillSharedBase<kTileRows> {
    unsigned short k_page[kPageTokens][kHeadDim + 8u];
    unsigned short v_page[1][kPageTokens][kHeadDim + 8u];
};

template <uint32_t kMode, uint32_t kHeadDim = 256u, uint32_t kTileRows = kPagedAttentionPrefillTileRows>
__device__ __forceinline__
void attention_paged_prefill_bf16_body(
    const PagedAttentionCommonArgs a,
    const bf16* k_pool,
    const bf16* v_pool,
    const uint8_t* k_code_pool,
    const uint8_t* v_code_pool,
    const bf16* k_scale_pool,
    const bf16* v_scale_pool,
    uint32_t blocks_per_head,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    void* out_base,
    uint32_t kv_block_start,
    float* state_max,
    float* state_sum,
    const uint8_t* k_host_pool = nullptr,
    const uint8_t* v_host_pool = nullptr,
    uint32_t vram_num_pages = 0u,
    uint32_t host_num_pages = 0u,
    const float* fp8_k_scale = nullptr,
    const float* fp8_v_scale = nullptr,
    uint32_t first_kv_block_start = 0u) {
    constexpr uint32_t kMTiles = kTileRows / 16u;
    constexpr uint32_t kDimSplits = kWaves / kMTiles;
    constexpr uint32_t kDimsPerSplit = kHeadDim / kDimSplits;
    constexpr uint32_t kKsPerWarp = kDimsPerSplit / 16u;
    constexpr uint32_t kOfrags = kDimsPerSplit / 16u;
    constexpr uint32_t kPitch = kHeadDim + 8u;
    constexpr uint32_t kChunksPerRow = kHeadDim / 8u;
    constexpr uint32_t kChunksPerPage = kPageTokens * kChunksPerRow;
    static_assert(kTileRows % 16u == 0u);
    static_assert(kWaves % kMTiles == 0u);
    static_assert(kDimsPerSplit % 16u == 0u);

    const uint32_t q_heads = a.q_heads;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const float scale = a.scale;

    const uint32_t row0 = blockIdx.x * kTileRows;
    const uint32_t q_head = blockIdx.y;
    const uint32_t kv_head = q_head / q_per_kv;

    if (row0 >= a.rows) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t hi = lane >> 4u;
    const uint32_t lo = lane & 15u;

    using PrefillShared = std::conditional_t<
        kMode == 0u,
        PrefillSharedV0<kHeadDim, kTileRows>,
        std::conditional_t<
            kMode == 1u,
            PrefillSharedFp8<kHeadDim, kTileRows>,
            PrefillSharedKV<kHeadDim, kTileRows>>>;
    __shared__ PrefillShared s;

    if (tid == 0u) {
        uint32_t rows = a.rows - row0;
        if (rows > kTileRows) rows = kTileRows;
        s.rows_here = rows;
        s.invalid = 0u;
        const uint32_t slot = a.row_sequence_slots[row0];
        uint32_t valid = (slot < a.max_sequences) ? 1u : 0u;
        uint32_t vis_max = 0u;
        if (valid != 0u) {
            vis_max = a.row_positions[row0 + rows - 1u] + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * a.page_tokens;
            if (static_cast<uint64_t>(vis_max) > cap) valid = 0u;
        }
        if (valid == 0u) s.invalid = 1u;
        s.visible_max = vis_max;
        if constexpr (kMode == 3u) {
            const uint32_t block_end = min(
                vis_max, kv_block_start + kRotG4PrefillKvBlockTokens);
            s.page_count = block_end > kv_block_start
                ? (block_end - kv_block_start + kPageTokens - 1u) /
                      kPageTokens
                : 0u;
        } else {
            s.page_count = (vis_max + kPageTokens - 1u) / kPageTokens;
        }
        s.block_table = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (s.invalid != 0u) return;
    if constexpr (kMode == 3u) {
        if (s.page_count == 0u) return;
    }

    const uint32_t rows = s.rows_here;
    const uint32_t visible_max = s.visible_max;
    const uint32_t page_count = s.page_count;
    const uint32_t* block_table = s.block_table;

    bool page_filter = false;
    if constexpr (kMode == 3u) {
        page_filter = a.block_mask != nullptr && page_count <= kPageBitmapWords * 32u;
        if (page_filter) {
            const uint32_t block_end =
                min(visible_max, kv_block_start + kRotG4PrefillKvBlockTokens);
            paged_build_page_bits_range(
                a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift,
                row0, rows, kv_block_start, block_end, kPageTokens,
                kv_block_start / kPageTokens, page_count, kPageBitmapWords,
                s.page_bits);
        }
    } else {
        page_filter = a.block_mask != nullptr && page_count <= kPageBitmapWords * 32u;
        if (page_filter)
            paged_build_page_bits(a.block_mask, a.mask_stride, a.mask_block_shift, row0,
                                  rows, visible_max, kPageTokens, page_count,
                                  kPageBitmapWords, s.page_bits);
    }

    if (tid < kTileRows) {
        s.vis[tid] = (tid < rows) ? (a.row_positions[row0 + tid] + 1u) : 0u;
        const size_t state = static_cast<size_t>(row0 + tid) * q_heads + q_head;
        s.row_max[tid] = kMode == 3u && kv_block_start > first_kv_block_start && tid < rows
            ? state_max[state] : -FLT_MAX;
        s.row_sum[tid] = kMode == 3u && kv_block_start > first_kv_block_start && tid < rows
            ? state_sum[state] : 0.0f;
        s.row_alpha[tid] = 0.0f;
    }

    const uint32_t mt = warp % kMTiles;
    const uint32_t kq = warp / kMTiles;
    const uint32_t nq = kq;

    const uint32_t q_local_row = mt * 16u + (lane & 15u);
    const uint32_t q_row_clamped = q_local_row < rows ? row0 + q_local_row : row0;
    const bf16* q_row_ptr = reinterpret_cast<const bf16*>(a.q)
        + static_cast<size_t>(q_row_clamped) * a.q_row_stride
        + static_cast<size_t>(q_head) * kHeadDim;

    wbf8_t q_frag[kKsPerWarp];
    #pragma unroll
    for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
        const unsigned short* p = reinterpret_cast<const unsigned short*>(q_row_ptr)
            + (kq * kKsPerWarp + ks) * 16u + 4u * (lane >> 4u);
        q_frag[ks] = pack_frag(*reinterpret_cast<const uint2*>(p),
                               *reinterpret_cast<const uint2*>(p + 8));
    }

    wf8_t oacc[kOfrags];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOfrags; ++nt) {
        oacc[nt] = wf8_t{};
        if constexpr (kMode == 3u) {
            if (kv_block_start > first_kv_block_start) {
                const uint32_t r_base = mt * 16u + 8u * hi;
                const uint32_t dim = nq * kDimsPerSplit + nt * 16u + lo;
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t r = r_base + e;
                    if (r < rows) {
                        const size_t o = static_cast<size_t>(row0 + r) *
                            a.output_row_stride +
                            static_cast<size_t>(q_head) * kHeadDim + dim;
                        oacc[nt][e] = a.output_dtype ==
                                PagedAttentionOutputDType::F32
                            ? reinterpret_cast<const float*>(out_base)[o]
                            : __bfloat162float(
                                  reinterpret_cast<const bf16*>(out_base)[o]);
                    }
                }
            }
        }
    }

    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const uint64_t head_off = static_cast<uint64_t>(kv_head) * kHeadDim;
    const uint32_t row0_vis = a.row_positions[row0] + 1u;
    const uint32_t min_pos_tile =
        (a.sliding_window != 0u && row0_vis > a.sliding_window)
            ? (row0_vis - a.sliding_window)
            : 0u;
    const uint32_t page_begin_idx = (kMode == 3u) ? 0u : (min_pos_tile / kPageTokens);
    const size_t fp8_scale_layer_base =
        static_cast<size_t>(a.layer) * a.num_pages * kPageTokens * a.kv_heads;
    uint32_t vbuf_toggle = 0u;

    for (uint32_t page_index = page_begin_idx; page_index < page_count; ++page_index) {
        const uint32_t page = kMode == 3u ? page_index : block_table[page_index];
        if constexpr (kMode != 3u) {
            if (page >= a.num_pages) {
                if (tid == 0u) s.invalid = 1u;
                break;
            }
        }
        const uint32_t page_start = (kMode == 3u ? kv_block_start : 0u) +
            page_index * kPageTokens;
        if constexpr (kMode == 3u) {
            if (page_start + kPageTokens <= min_pos_tile) continue;
        }
        uint32_t tokens_here = visible_max - page_start;
        if (tokens_here > kPageTokens) tokens_here = kPageTokens;
        if (page_filter && !paged_page_selected(s.page_bits, page_index)) continue;
        const uint64_t page_base = kMode == 3u
            ? static_cast<uint64_t>(page_index) * kPageTokens *
                  a.elems_per_token
            : layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const bf16* k_src = (kMode == 2u || kMode == 1u) ? nullptr : k_pool + page_base + head_off;
        const bf16* v_src = (kMode == 2u || kMode == 1u) ? nullptr : v_pool + page_base + head_off;
        const uint8_t* k_fp8_src = (kMode == 1u) ? (k_code_pool + page_base + head_off) : nullptr;
        const uint8_t* v_fp8_src = (kMode == 1u) ? (v_code_pool + page_base + head_off) : nullptr;
        if constexpr (kMode != 0u) {
            (void)k_src;
            (void)v_src;
        } else {
            (void)k_code_pool; (void)v_code_pool; (void)k_scale_pool; (void)v_scale_pool;
            (void)blocks_per_head; (void)fp8_k_scale; (void)fp8_v_scale;
        }
        const uint32_t vbuf = (kMode == 0u || kMode == 1u) ? vbuf_toggle : 0u;
        vbuf_toggle ^= 1u;
        if constexpr (kMode == 1u) {
            if (tid < kPageTokens) {
                if (tid < tokens_here) {
                    const size_t si = fp8_scale_layer_base +
                        (static_cast<size_t>(page) * kPageTokens + tid) * kv_heads + kv_head;
                    s.k_scale[tid] = fp8_k_scale[si];
                    s.v_scale[tid] = fp8_v_scale[si];
                } else {
                    s.k_scale[tid] = 0.0f;
                    s.v_scale[tid] = 0.0f;
                }
            }
        }
        auto store_chunk = [&](uint32_t t, uint32_t c) {
            if constexpr (kMode == 1u) {
                const size_t off = static_cast<size_t>(t) * a.elems_per_token + c * 8u;
                const uint2 v8 = *reinterpret_cast<const uint2*>(v_fp8_src + off);
                const uint2 lo = fp8_x4_to_bf16_exact_u2(v8.x);
                const uint2 hi = fp8_x4_to_bf16_exact_u2(v8.y);
                *reinterpret_cast<uint4*>(&s.v_page[vbuf][t][c * 8u]) = make_uint4(lo.x, lo.y, hi.x, hi.y);
            } else {
                uint4 kv;
                uint4 vv;
                {
                    const size_t off = static_cast<size_t>(t) * a.elems_per_token + c * 8u;
                    vv = *reinterpret_cast<const uint4*>(v_src + off);
                    if constexpr (kMode != 0u)
                        kv = *reinterpret_cast<const uint4*>(k_src + off);
                }
                if constexpr (kMode != 0u)
                    *reinterpret_cast<uint4*>(&s.k_page[t][c * 8u]) = kv;
                *reinterpret_cast<uint4*>(&s.v_page[vbuf][t][c * 8u]) = vv;
            }
        };
        if constexpr (kMode == 2u) {
            const uint32_t k_slot_bytes = rotg4_k_slot_bytes(rotg4_format, kHeadDim);
            const uint32_t v_slot_bytes = rotg4_v_slot_bytes(rotg4_format, kHeadDim);
            const uint32_t vram_pages =
                vram_num_pages != 0u ? vram_num_pages : a.num_pages;
            const bool is_host = (k_host_pool != nullptr && v_host_pool != nullptr &&
                                  page >= vram_pages);
            const uint32_t local_page = is_host ? (page - vram_pages) : page;
            const uint32_t stride_pages = is_host ? host_num_pages : vram_pages;
            const uint64_t vectors_per_layer = static_cast<uint64_t>(stride_pages) *
                kPageTokens * a.kv_heads;
            const uint8_t* k_base = is_host ? k_host_pool : k_code_pool;
            const uint8_t* v_base = is_host ? v_host_pool : v_code_pool;
            const uint64_t sink_elems_tok = static_cast<uint64_t>(a.kv_heads) * kHeadDim;
            const uint64_t sink_elems_slot =
                static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
            const uint64_t sink_elems_layer =
                static_cast<uint64_t>(sink_slots) * sink_elems_slot;
            constexpr uint32_t kElems = kHeadDim / 32u;
            for (uint32_t token = warp; token < kPageTokens; token += kWaves) {
                const bool active = token < tokens_here;
                float kval[kElems]{};
                float vval[kElems]{};
                if (active) {
                    const uint32_t pos = page_start + token;
                    const uint32_t sid =
                        (rotg4_format.sink_tokens > 0u && pos < rotg4_format.sink_tokens &&
                         page_sink_ids != nullptr && sink_slots > 0u &&
                         token < sink_slot_tokens)
                            ? page_sink_ids[page]
                            : 0xFFFFFFFFu;
                    if (sid < sink_slots && k_sink_pool != nullptr && v_sink_pool != nullptr) {
                        const uint64_t soff =
                            static_cast<uint64_t>(a.layer) * sink_elems_layer +
                            static_cast<uint64_t>(sid) * sink_elems_slot +
                            static_cast<uint64_t>(token) * sink_elems_tok +
                            static_cast<uint64_t>(kv_head) * kHeadDim + lane * kElems;
                        #pragma unroll
                        for (uint32_t e = 0u; e < kElems; ++e) {
                            kval[e] = __half2float(__ushort_as_half(k_sink_pool[soff + e]));
                            vval[e] = __half2float(__ushort_as_half(v_sink_pool[soff + e]));
                        }
                    } else {
                        const uint64_t vector = static_cast<uint64_t>(a.layer) * vectors_per_layer +
                            (static_cast<uint64_t>(local_page) * kPageTokens + token) * a.kv_heads +
                            kv_head;
                        const uint8_t* ks = k_base + vector * k_slot_bytes;
                        const uint8_t* vs = v_base + vector * v_slot_bytes;
                        if constexpr (kHeadDim == 128u) {
                            detail::rotg4::decode_rotg4_128_rot4(ks, rotg4_format.k_bits, lane, kval);
                            detail::rotg4::decode_rotg4_128_rot4(vs, rotg4_format.v_bits, lane, vval);
                        } else {
                            detail::rotg4::decode_rotg4_rot8(ks, rotg4_format.k_bits, lane, kval);
                            detail::rotg4::decode_rotg4_rot8(vs, rotg4_format.v_bits, lane, vval);
                        }
                    }
                    if constexpr (kHeadDim == 128u) {
                        detail::rotg4::wht128_warp(kval, lane);
                        detail::rotg4::wht128_warp(vval, lane);
                    } else {
                        detail::rotg4::wht32_warp(kval, lane);
                        detail::rotg4::wht32_warp(vval, lane);
                    }
                }
                #pragma unroll
                for (uint32_t e = 0u; e < kElems; ++e) {
                    const uint32_t dimension = lane * kElems + e;
                    s.k_page[token][dimension] = active
                        ? f2bf(kval[e] * detail::rotg4::sign_of(dimension, detail::rotg4::kSaltKQ))
                        : static_cast<unsigned short>(0u);
                    s.v_page[vbuf][token][dimension] = active
                        ? f2bf(vval[e] * detail::rotg4::sign_of(dimension, detail::rotg4::kSaltVO))
                        : static_cast<unsigned short>(0u);
                }
            }
        } else if (page_index + 1u < page_count) {
            for (uint32_t i = tid; i < kChunksPerPage; i += kThreads) {
                const uint32_t t = i / kChunksPerRow;
                const uint32_t c = i % kChunksPerRow;
                store_chunk(t, c);
            }
        } else {
            for (uint32_t i = tid; i < kChunksPerPage; i += kThreads) {
                const uint32_t t = i / kChunksPerRow;
                const uint32_t c = i % kChunksPerRow;
                if (t < tokens_here) {
                    store_chunk(t, c);
                } else {
                    if constexpr (kMode != 0u && kMode != 1u)
                        *reinterpret_cast<uint4*>(&s.k_page[t][c * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s.v_page[vbuf][t][c * 8u]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        detail::lds_barrier();

        {
            wf8_t c = wf8_t{};
            #pragma unroll
            for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
                const uint32_t k0 = (kq * kKsPerWarp + ks) * 16u;
                wbf8_t fb;
                if constexpr (kMode == 0u)
                    fb = frag_nk(reinterpret_cast<const unsigned short*>(k_src), a.elems_per_token, 0u, k0, lane);
                else if constexpr (kMode == 1u)
                    fb = frag_nk_fp8_to_bf16(k_fp8_src, a.elems_per_token, k0, lane, tokens_here);
                else
                    fb = frag_nk(&s.k_page[0][0], kPitch, 0u, k0, lane);
                c = wmma_bf16(q_frag[ks], fb, c);
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e)
                s.s_part[mt][kq][8u * hi + e][lo] = c[e];
        }
        detail::lds_barrier();

        {
            const uint32_t tg = tid & 7u;
            const uint32_t ta = tg;
            const uint32_t tb = tg + 8u;
            for (uint32_t r = tid >> 3u; r < kTileRows; r += kRowsPerPass) {
                const uint32_t pmt = r >> 4u;
                const uint32_t rr = r & 15u;
                float sa = s.s_part[pmt][0][rr][ta];
                float sb = s.s_part[pmt][0][rr][tb];
                #pragma unroll
                for (uint32_t kh = 1u; kh < kDimSplits; ++kh) {
                    sa += s.s_part[pmt][kh][rr][ta];
                    sb += s.s_part[pmt][kh][rr][tb];
                }
                const uint32_t visr = s.vis[r];
                const uint32_t min_pos_r =
                    (a.sliding_window != 0u && visr > a.sliding_window)
                        ? (visr - a.sliding_window)
                        : 0u;
                const uint32_t tok_a = page_start + ta;
                const uint32_t tok_b = page_start + tb;
                const uint32_t mask_row = row0 + r;
                const bool va = tok_a < visr && tok_a >= min_pos_r &&
                    paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                        a.mask_block_shift, mask_row, tok_a);
                const bool vb = tok_b < visr && tok_b >= min_pos_r &&
                    paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                        a.mask_block_shift, mask_row, tok_b);
                if constexpr (kMode == 1u) {
                    sa = va ? sa * (scale * s.k_scale[ta]) : -FLT_MAX;
                    sb = vb ? sb * (scale * s.k_scale[tb]) : -FLT_MAX;
                } else {
                    sa = va ? sa * scale : -FLT_MAX;
                    sb = vb ? sb * scale : -FLT_MAX;
                }
                const float pmax = group_max8(fmaxf(sa, sb));
                const float m_old = s.row_max[r];
                const float m_new = fmaxf(m_old, pmax);
                const float alpha = __expf(m_old - m_new);
                const float pa = va ? __expf(sa - m_new) : 0.0f;
                const float pb = vb ? __expf(sb - m_new) : 0.0f;
                const float psum = group_sum8(pa + pb);
                float pva = pa;
                float pvb = pb;
                if constexpr (kMode == 1u) {
                    pva = va ? (pa * s.v_scale[ta]) : 0.0f;
                    pvb = vb ? (pb * s.v_scale[tb]) : 0.0f;
                }
                const unsigned short phi = f2bf(pva);
                const unsigned short plo =
                    f2bf(pva - __bfloat162float(__ushort_as_bfloat16(phi)));
                const unsigned short pphi = f2bf(pvb);
                const unsigned short pplo =
                    f2bf(pvb - __bfloat162float(__ushort_as_bfloat16(pphi)));
                s.p_tile[r][ta] = phi;
                s.p_tile_lo[r][ta] = plo;
                s.p_tile[r][tb] = pphi;
                s.p_tile_lo[r][tb] = pplo;
                if (tg == 0u) {
                    s.row_max[r] = m_new;
                    s.row_sum[r] = s.row_sum[r] * alpha + psum;
                    s.row_alpha[r] = alpha;
                }
            }
        }
        detail::lds_barrier();

        {
            const wbf8_t fa = frag_nk(&s.p_tile[0][0], kPPitch, mt * 16u, 0u, lane);
            const wbf8_t fa_lo = frag_nk(&s.p_tile_lo[0][0], kPPitch, mt * 16u, 0u, lane);
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float al = s.row_alpha[mt * 16u + 8u * hi + e];
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOfrags; ++nt) oacc[nt][e] *= al;
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOfrags; ++nt) {
                const wbf8_t fb = frag_kn(&s.v_page[vbuf][0][0], kPitch, nq * kDimsPerSplit + nt * 16u, 0u, lane);
                oacc[nt] = wmma_bf16(fa, fb, oacc[nt]);
                oacc[nt] = wmma_bf16(fa_lo, fb, oacc[nt]);
            }
        }
        if constexpr (kMode != 0u && kMode != 1u) detail::lds_barrier();
    }

    if (s.invalid != 0u) return;

    const bool final_block = kMode != 3u ||
        kv_block_start + kRotG4PrefillKvBlockTokens >= visible_max;
    if constexpr (kMode == 3u) {
        if (tid < kTileRows && tid < rows) {
            const size_t state = static_cast<size_t>(row0 + tid) * q_heads + q_head;
            state_max[state] = s.row_max[tid];
            state_sum[state] = s.row_sum[tid];
        }
    }
    if (final_block && tid < kTileRows && tid < rows)
        s.row_sum[tid] = s.row_sum[tid] > 0.0f ? 1.0f / s.row_sum[tid] : 0.0f;
    detail::lds_barrier();

    const uint32_t r_base = mt * 16u + 8u * hi;
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOfrags; ++nt) {
        const uint32_t dim = nq * kDimsPerSplit + nt * 16u + lo;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = r_base + e;
            if (r < rows && (!final_block || s.row_sum[r] > 0.0f)) {
                const float v = final_block
                    ? oacc[nt][e] * s.row_sum[r] : oacc[nt][e];
                const size_t o = static_cast<size_t>(row0 + r) * a.output_row_stride
                    + static_cast<size_t>(q_head) * kHeadDim + dim;
                if (a.output_dtype == PagedAttentionOutputDType::F32) {
                    reinterpret_cast<float*>(out_base)[o] = v;
                } else {
                    reinterpret_cast<bf16*>(out_base)[o] = __float2bfloat16(v);
                }
            }
        }
    }
}

template <uint32_t kMode, uint32_t kHeadDim = 256u, uint32_t kTileRows = kPagedAttentionPrefillTileRows>
__global__ __launch_bounds__(kThreads, 2)
void attention_paged_prefill_bf16_impl(
    const PagedAttentionCommonArgs a,
    const bf16* k_pool,
    const bf16* v_pool,
    const uint8_t* k_code_pool,
    const uint8_t* v_code_pool,
    const bf16* k_scale_pool,
    const bf16* v_scale_pool,
    uint32_t blocks_per_head,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    void* out_base,
    uint32_t kv_block_start = 0u,
    float* state_max = nullptr,
    float* state_sum = nullptr,
    const uint8_t* k_host_pool = nullptr,
    const uint8_t* v_host_pool = nullptr,
    uint32_t vram_num_pages = 0u,
    uint32_t host_num_pages = 0u,
    const float* fp8_k_scale = nullptr,
    const float* fp8_v_scale = nullptr,
    uint32_t first_kv_block_start = 0u) {
    attention_paged_prefill_bf16_body<kMode, kHeadDim, kTileRows>(
        a, k_pool, v_pool, k_code_pool, v_code_pool, k_scale_pool, v_scale_pool,
        blocks_per_head, k_sink_pool, v_sink_pool, page_sink_ids, sink_slots,
        sink_slot_tokens, rotg4_format, out_base, kv_block_start, state_max,
        state_sum, k_host_pool, v_host_pool, vram_num_pages, host_num_pages,
        fp8_k_scale, fp8_v_scale, first_kv_block_start);
}

template <bool kMasked>
struct PrefillFastShared64N32 {
    static constexpr uint32_t kPPitch32 = 36u;
    union {
        uint4 k_u4[32u][32u];
        uint2 k_u2[32u][64u];
        uint2 v_lds[256u][8u];
    } kv;
    union HalfSP {
        float s_part[2u][4u][32u];
        unsigned short p_tile_lo[8u][kPPitch32];
    };
    HalfSP sp[4u][2u];
    unsigned short p_tile[64u][kPPitch32];
    float row_alpha[64u];
    float row_m[64u];
    float row_l[64u];
    uint32_t vis[64u];
    uint32_t page_bits[kMasked ? kPageBitmapWords : 1u];
};

static_assert(sizeof(PrefillFastShared64N32<false>) <= 32u * 1024u);
static_assert(sizeof(PrefillFastShared64N32<true>) <= 32u * 1024u);

template <uint32_t kMode, bool kMasked = false>
__global__ __launch_bounds__(kThreads)
__attribute__((amdgpu_waves_per_eu(8, 8)))
void attention_paged_prefill_bf16_hd256_fast(
    const PagedAttentionCommonArgs a,
    const bf16* k_pool,
    const bf16* v_pool,
    void* out_base,
    uint32_t kv_block_start,
    float* state_max,
    float* state_sum,
    uint32_t first_kv_block_start = 0u) {
    static_assert(kMode == 0u || kMode == 3u);
    constexpr uint32_t kHeadDim = 256u;
    constexpr uint32_t kTileRows = 64u;
    constexpr uint32_t kMTiles = 4u;
    constexpr uint32_t kDimSplits = 2u;
    constexpr uint32_t kDimsPerSplit = kHeadDim / kDimSplits;
    constexpr uint32_t kKsPerWarp = kDimsPerSplit / 16u;
    constexpr uint32_t kOFrags = kDimsPerSplit / 16u;
    constexpr uint32_t kPPitch32 = PrefillFastShared64N32<kMasked>::kPPitch32;
    constexpr float kLog2E = 1.4426950408889634074f;

    const uint32_t q_heads = a.q_heads;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const float scale_log2 = a.scale * kLog2E;

    const uint32_t tile_x = (gridDim.x - 1u) - blockIdx.x;
    const uint32_t row0 = tile_x * kTileRows;
    if (row0 >= a.rows) return;

    const uint32_t rows = min(a.rows - row0, kTileRows);
    const uint32_t slot = a.row_sequence_slots[row0];
    if (slot >= a.max_sequences) return;
    const uint32_t visible_max = a.row_positions[row0 + rows - 1u] + 1u;
    const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * a.page_tokens;
    if (static_cast<uint64_t>(visible_max) > cap) return;

    uint32_t page_count = 0u;
    if constexpr (kMode == 3u) {
        const uint32_t block_end = min(
            visible_max, kv_block_start + kRotG4PrefillKvBlockTokens);
        page_count = block_end > kv_block_start
            ? (block_end - kv_block_start + kPageTokens - 1u) / kPageTokens
            : 0u;
        if (page_count == 0u) return;
    } else {
        page_count = (visible_max + kPageTokens - 1u) / kPageTokens;
    }

    const uint32_t* block_table =
        a.block_tables + static_cast<size_t>(slot) * a.block_table_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t hi = lane >> 4u;
    const uint32_t lo = lane & 15u;

    const uint32_t mt = warp & (kMTiles - 1u);
    const uint32_t kq = warp >> 2u;
    const uint32_t nq = kq;
    const uint32_t q_head = blockIdx.y;
    const uint32_t kv_head = q_head / q_per_kv;

    __shared__ PrefillFastShared64N32<kMasked> s;

    bool page_filter = false;
    if constexpr (kMasked) {
        page_filter = a.block_mask != nullptr && page_count <= kPageBitmapWords * 32u;
        if (page_filter) {
            if constexpr (kMode == 3u) {
                const uint32_t block_end =
                    min(visible_max, kv_block_start + kRotG4PrefillKvBlockTokens);
                paged_build_page_bits_range(
                    a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift,
                    row0, rows, kv_block_start, block_end, kPageTokens,
                    kv_block_start / kPageTokens, page_count, kPageBitmapWords,
                    s.page_bits);
            } else {
                paged_build_page_bits(a.block_mask, a.mask_stride, a.mask_block_shift, row0,
                                      rows, visible_max, kPageTokens, page_count,
                                      kPageBitmapWords, s.page_bits);
            }
        }
    }

    const uint32_t r_base = mt * 16u + 8u * hi;
    if (tid < kTileRows) {
        s.vis[tid] = (tid < rows) ? (a.row_positions[row0 + tid] + 1u) : 0u;
        if constexpr (kMode == 3u) {
            if (kv_block_start > first_kv_block_start && tid < rows) {
                const size_t state = static_cast<size_t>(row0 + tid) * q_heads + q_head;
                s.row_m[tid] = state_max[state];
                s.row_l[tid] = state_sum[state];
            } else {
                s.row_m[tid] = -FLT_MAX;
                s.row_l[tid] = 0.0f;
            }
        } else {
            s.row_m[tid] = -FLT_MAX;
            s.row_l[tid] = 0.0f;
        }
    }
    if constexpr (kMasked) {
        detail::lds_barrier();
    }

    wf8_t oacc[kOFrags];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
        oacc[nt] = wf8_t{};
    }
    if constexpr (kMode == 3u) {
        if (kv_block_start > first_kv_block_start) {
            if (a.output_dtype == PagedAttentionOutputDType::F32) {
                const float* out_f32 = reinterpret_cast<const float*>(out_base);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t dim = nq * kDimsPerSplit + nt * 16u + lo;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t r = r_base + e;
                        if (r < rows) {
                            const size_t o = static_cast<size_t>(row0 + r) *
                                a.output_row_stride +
                                static_cast<size_t>(q_head) * kHeadDim + dim;
                            oacc[nt][e] = out_f32[o];
                        }
                    }
                    asm volatile("");
                }
            } else {
                const bf16* out_bf16 = reinterpret_cast<const bf16*>(out_base);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t dim = nq * kDimsPerSplit + nt * 16u + lo;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t r = r_base + e;
                        if (r < rows) {
                            const size_t o = static_cast<size_t>(row0 + r) *
                                a.output_row_stride +
                                static_cast<size_t>(q_head) * kHeadDim + dim;
                            oacc[nt][e] = __bfloat162float(out_bf16[o]);
                        }
                    }
                    asm volatile("");
                }
            }
        }
    }

    const uint32_t q_local_row = mt * 16u + lo;
    const uint32_t q_row_clamped = q_local_row < rows ? row0 + q_local_row : row0;
    const unsigned short* q_row_ptr = reinterpret_cast<const unsigned short*>(a.q)
        + static_cast<size_t>(q_row_clamped) * a.q_row_stride
        + static_cast<size_t>(q_head) * kHeadDim
        + kq * kDimsPerSplit + 4u * hi;

    wbf8_t q_frag[kKsPerWarp];
    #pragma unroll
    for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
        const unsigned short* p = q_row_ptr + ks * 16u;
        q_frag[ks] = pack_frag(
            *reinterpret_cast<const uint2*>(p),
            *reinterpret_cast<const uint2*>(p + 8u));
        if (ks == 3u) asm volatile("");
    }

    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const uint64_t head_off = static_cast<uint64_t>(kv_head) * kHeadDim;
    const uint32_t row0_vis = a.row_positions[row0] + 1u;
    const uint32_t min_pos_tile =
        (a.sliding_window != 0u && row0_vis > a.sliding_window)
            ? (row0_vis - a.sliding_window)
            : 0u;
    const uint32_t page_begin_idx = (kMode == 3u)
        ? ((min_pos_tile > kv_block_start)
               ? (((min_pos_tile - kv_block_start) / kPageTokens) & ~1u)
               : 0u)
        : ((min_pos_tile / kPageTokens) & ~1u);
    bool invalid = false;

    for (uint32_t page_index = page_begin_idx; page_index < page_count; page_index += 2u) {
        const bool has_p1 = (page_index + 1u) < page_count;
        const uint32_t page0 = kMode == 3u ? page_index : block_table[page_index];
        const uint32_t page1 = has_p1
            ? (kMode == 3u ? (page_index + 1u) : block_table[page_index + 1u])
            : page0;
        if constexpr (kMode == 0u) {
            if (page0 >= a.num_pages || (has_p1 && page1 >= a.num_pages)) {
                invalid = true;
                break;
            }
        }
        if constexpr (kMasked) {
            if (page_filter) {
                const bool sel0 = paged_page_selected(s.page_bits, page_index);
                const bool sel1 = has_p1 && paged_page_selected(s.page_bits, page_index + 1u);
                if (!sel0 && !sel1) continue;
            }
        }
        const uint32_t page_start0 = (kMode == 3u ? kv_block_start : 0u) +
            page_index * kPageTokens;
        const uint32_t page_start1 = page_start0 + kPageTokens;
        uint32_t tok0 = visible_max - page_start0;
        if (tok0 > kPageTokens) tok0 = kPageTokens;
        uint32_t tok1 = has_p1 ? (visible_max - page_start1) : 0u;
        if (tok1 > kPageTokens) tok1 = kPageTokens;

        const uint64_t pbase0 = kMode == 3u
            ? static_cast<uint64_t>(page_index) * kPageTokens * a.elems_per_token
            : layer_base + static_cast<uint64_t>(page0) * a.elems_per_page;
        const uint64_t pbase1 = kMode == 3u
            ? static_cast<uint64_t>(page_index + 1u) * kPageTokens * a.elems_per_token
            : layer_base + static_cast<uint64_t>(page1) * a.elems_per_page;

        auto load_k = [](const bf16* src, uint32_t t, uint32_t lim, uint32_t c, uint32_t stride, bool swap_hl) {
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (t < lim) {
                const uint32_t off = t * stride + c * 8u;
                v = *reinterpret_cast<const uint4*>(src + off);
            }
            if (swap_hl) {
                return make_uint4(v.z, v.w, v.x, v.y);
            }
            return v;
        };

        {
            const bf16* k_src0 = k_pool + pbase0 + head_off;
            const bf16* k_src1 = k_pool + pbase1 + head_off;
            const uint32_t kt0 = warp;
            const uint32_t kt1 = warp + 8u;
            const uint32_t kc_sw0 = lane ^ (kt0 & 7u);
            const uint32_t kc_sw1 = lane ^ (kt1 & 7u);
            const bool k_swap0 = (kt0 & 8u) != 0u;
            const bool k_swap1 = (kt1 & 8u) != 0u;
            s.kv.k_u4[kt0][kc_sw0] = load_k(k_src0, kt0, tok0, lane, a.elems_per_token, k_swap0);
            s.kv.k_u4[kt1][kc_sw1] = load_k(k_src0, kt1, tok0, lane, a.elems_per_token, k_swap1);
            asm volatile("");
            s.kv.k_u4[warp + 16u][kc_sw0] = load_k(k_src1, kt0, tok1, lane, a.elems_per_token, k_swap0);
            s.kv.k_u4[warp + 24u][kc_sw1] = load_k(k_src1, kt1, tok1, lane, a.elems_per_token, k_swap1);
        }

        detail::lds_barrier();

        wf8_t sc0 = wf8_t{};
        wf8_t sc1 = wf8_t{};
        {
            const uint32_t k_lo7 = lo & 7u;
            const uint32_t k_hi_xor = hi ^ ((lo >> 3u) & 1u);
            #pragma unroll
            for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
                const uint32_t c_base = kq * 16u + ks * 2u;
                const uint32_t idx_a = ((c_base ^ k_lo7) << 1u) | k_hi_xor;
                const uint32_t idx_b = (((c_base + 1u) ^ k_lo7) << 1u) | k_hi_xor;
                const wbf8_t fk0 = pack_frag(s.kv.k_u2[lo][idx_a], s.kv.k_u2[lo][idx_b]);
                const wbf8_t fk1 = pack_frag(s.kv.k_u2[16u + lo][idx_a], s.kv.k_u2[16u + lo][idx_b]);
                sc0 = wmma_bf16(q_frag[ks], fk0, sc0);
                sc1 = wmma_bf16(q_frag[ks], fk1, sc1);
                if ((ks & 1u) == 1u) asm volatile("");
            }
        }
        float s0_loc[4];
        float s1_loc[4];
        if (kq == 0u) {
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                s.sp[mt][1u].s_part[0u][e][lane] = sc0[4u + e];
                s.sp[mt][1u].s_part[1u][e][lane] = sc1[4u + e];
                s0_loc[e] = sc0[e];
                s1_loc[e] = sc1[e];
            }
        } else {
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                s.sp[mt][0u].s_part[0u][e][lane] = sc0[e];
                s.sp[mt][0u].s_part[1u][e][lane] = sc1[e];
                s0_loc[e] = sc0[4u + e];
                s1_loc[e] = sc1[4u + e];
            }
        }

        detail::lds_barrier();

        {
            const bf16* v_src0 = v_pool + pbase0 + head_off;
            const bf16* v_src1 = v_pool + pbase1 + head_off;
            const uint32_t grp = lane >> 2u;
            const uint32_t sub = lane & 3u;
            const uint32_t pair0 = warp * 8u + grp;
            const uint32_t g0 = pair0 >> 5u;
            const uint32_t vc0 = pair0 & 31u;
            const uint32_t vt0 = g0 * 4u + sub;
            const uint32_t vt1 = (g0 + 2u) * 4u + sub;
            const uint32_t d_even = vc0 * 8u + sub * 2u;
            const uint32_t v_sw_base = (d_even >> 1u) & 7u;
            asm volatile("");

            const uint32_t vt0_s0 = min(vt0, tok0 - 1u);
            const uint32_t vt1_s0 = min(vt1, tok0 - 1u);
            const uint4 vr0 = vt0 < tok0
                ? *reinterpret_cast<const uint4*>(v_src0 + (vt0_s0 * a.elems_per_token + vc0 * 8u))
                : make_uint4(0u, 0u, 0u, 0u);
            const uint4 vr1 = vt1 < tok0
                ? *reinterpret_cast<const uint4*>(v_src0 + (vt1_s0 * a.elems_per_token + vc0 * 8u))
                : make_uint4(0u, 0u, 0u, 0u);
            transpose_store_v4x8_n32(vr0, sub, grp, d_even, g0 ^ v_sw_base, s.kv.v_lds);
            transpose_store_v4x8_n32(vr1, sub, grp, d_even, (g0 + 2u) ^ v_sw_base, s.kv.v_lds);
            asm volatile("");

            uint4 vr2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 vr3 = make_uint4(0u, 0u, 0u, 0u);
            if (tok1 > 0u) {
                const uint32_t vt0_s1 = min(vt0, tok1 - 1u);
                const uint32_t vt1_s1 = min(vt1, tok1 - 1u);
                if (vt0 < tok1)
                    vr2 = *reinterpret_cast<const uint4*>(v_src1 + (vt0_s1 * a.elems_per_token + vc0 * 8u));
                if (vt1 < tok1)
                    vr3 = *reinterpret_cast<const uint4*>(v_src1 + (vt1_s1 * a.elems_per_token + vc0 * 8u));
            }
            transpose_store_v4x8_n32(vr2, sub, grp, d_even, (g0 + 4u) ^ v_sw_base, s.kv.v_lds);
            transpose_store_v4x8_n32(vr3, sub, grp, d_even, (g0 + 6u) ^ v_sw_base, s.kv.v_lds);
        }

        {
            uint32_t sm_tid = tid;
            asm volatile("" : "+v"(sm_tid));
            const uint32_t sm_lane = sm_tid & 31u;
            const uint32_t sm_warp = sm_tid >> 5u;
            const uint32_t sm_mt = sm_warp & (kMTiles - 1u);
            const uint32_t sm_kq = sm_warp >> 2u;
            const uint32_t sm_hi = sm_lane >> 4u;
            const uint32_t sm_lo = sm_lane & 15u;
            const uint32_t sm_r_base = sm_mt * 16u + 8u * sm_hi + 4u * sm_kq;
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                s0_loc[e] += s.sp[sm_mt][sm_kq].s_part[0u][e][sm_lane];
                s1_loc[e] += s.sp[sm_mt][sm_kq].s_part[1u][e][sm_lane];
            }
            asm volatile("s_wait_dscnt 0" ::: "memory");
            const uint32_t t_a = page_start0 + sm_lo;
            const uint32_t t_b = page_start1 + sm_lo;
            const bool is_even = (sm_lo & 1u) == 0u;
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t r = sm_r_base + e;
                const uint32_t local_r = 4u * sm_hi + e;
                const uint32_t visr = s.vis[r];
                const uint32_t min_pos_r =
                    (a.sliding_window != 0u && visr > a.sliding_window)
                        ? (visr - a.sliding_window)
                        : 0u;
                bool ok0 = t_a < visr && t_a >= min_pos_r;
                bool ok1 = has_p1 && (t_b < visr) && (t_b >= min_pos_r);
                if constexpr (kMasked) {
                    const uint32_t mask_row = row0 + r;
                    ok0 = ok0 && paged_token_visible(
                        a.block_mask, a.mask_stride, a.mask_blocks,
                        a.mask_block_shift, mask_row, t_a);
                    ok1 = ok1 && paged_token_visible(
                        a.block_mask, a.mask_stride, a.mask_blocks,
                        a.mask_block_shift, mask_row, t_b);
                }
                const float f0 = ok0 ? (s0_loc[e] * scale_log2) : -FLT_MAX;
                const float f1 = ok1 ? (s1_loc[e] * scale_log2) : -FLT_MAX;
                float pmax = fmaxf(f0, f1);
                pmax = fmaxf(pmax, lane_xor1_f(pmax));
                pmax = fmaxf(pmax, lane_xor2_f(pmax));
                pmax = fmaxf(pmax, lane_xor4_f(pmax));
                pmax = fmaxf(pmax, lane_xor8_f(pmax));
                const float m_old = s.row_m[r];
                const float m_new = fmaxf(m_old, pmax);
                const float al = fast_exp2(m_old - m_new);
                const float p0r = fast_exp2(f0 - m_new);
                const float p1r = fast_exp2(f1 - m_new);
                const float p0v = ok0 ? p0r : 0.0f;
                const float p1v = ok1 ? p1r : 0.0f;
                float psum = p0v + p1v;
                psum += lane_xor1_f(psum);
                psum += lane_xor2_f(psum);
                psum += lane_xor4_f(psum);
                psum += lane_xor8_f(psum);
                if (sm_lo == 0u) {
                    s.row_m[r] = m_new;
                    s.row_l[r] = s.row_l[r] * al + psum;
                    s.row_alpha[r] = al;
                }
                const uint32_t u0 = __builtin_bit_cast(uint32_t, p0v) + 0x8000u;
                const uint32_t u0_o = lane_xor1(u0);
                const uint32_t u1 = __builtin_bit_cast(uint32_t, p1v) + 0x8000u;
                const uint32_t u1_o = lane_xor1(u1);
                const float p0_res = p0v - __builtin_bit_cast(float, u0 & 0xFFFF0000u);
                const float p1_res = p1v - __builtin_bit_cast(float, u1 & 0xFFFF0000u);
                const uint32_t l0 = __builtin_bit_cast(uint32_t, p0_res) + 0x8000u;
                const uint32_t l0_o = lane_xor1(l0);
                const uint32_t l1 = __builtin_bit_cast(uint32_t, p1_res) + 0x8000u;
                const uint32_t l1_o = lane_xor1(l1);
                if (is_even) {
                    *reinterpret_cast<uint32_t*>(&s.p_tile[r][sm_lo]) =
                        __builtin_amdgcn_perm(u0_o, u0, 0x07060302u);
                    *reinterpret_cast<uint32_t*>(&s.p_tile[r][16u + sm_lo]) =
                        __builtin_amdgcn_perm(u1_o, u1, 0x07060302u);
                    *reinterpret_cast<uint32_t*>(&s.sp[sm_mt][sm_kq].p_tile_lo[local_r][sm_lo]) =
                        __builtin_amdgcn_perm(l0_o, l0, 0x07060302u);
                    *reinterpret_cast<uint32_t*>(&s.sp[sm_mt][sm_kq].p_tile_lo[local_r][16u + sm_lo]) =
                        __builtin_amdgcn_perm(l1_o, l1, 0x07060302u);
                }
                if (e == 1u) asm volatile("");
            }
        }

        detail::lds_barrier();

        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const float al = s.row_alpha[r_base + e];
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                oacc[nt][e] *= al;
            }
        }

        const uint32_t v_lo_sw = (lo >> 1u) & 7u;
        const uint32_t lo_sp_half = (lo >> 2u) & 1u;
        const uint32_t lo_sp_row = ((lo >> 3u) << 2u) | (lo & 3u);
        {
            const wbf8_t fa0 = frag_nk(&s.p_tile[0][0], kPPitch32, mt * 16u, 0u, lane);
            const unsigned short* plo0 = &s.sp[mt][lo_sp_half].p_tile_lo[lo_sp_row][4u * hi];
            const wbf8_t fa0_lo = pack_frag(
                *reinterpret_cast<const uint2*>(plo0),
                *reinterpret_cast<const uint2*>(plo0 + 8u));
            const uint32_t vcol0a = hi ^ v_lo_sw;
            const uint32_t vcol0b = (hi + 2u) ^ v_lo_sw;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                const uint32_t d = nq * kDimsPerSplit + nt * 16u + lo;
                const wbf8_t fb0 = pack_frag(s.kv.v_lds[d][vcol0a], s.kv.v_lds[d][vcol0b]);
                oacc[nt] = wmma_bf16(fa0, fb0, oacc[nt]);
                oacc[nt] = wmma_bf16(fa0_lo, fb0, oacc[nt]);
                if ((nt & 1u) == 1u) asm volatile("");
            }
        }
        asm volatile("");
        {
            const wbf8_t fa1 = frag_nk(&s.p_tile[0][0], kPPitch32, mt * 16u, 16u, lane);
            const unsigned short* plo1 = &s.sp[mt][lo_sp_half].p_tile_lo[lo_sp_row][16u + 4u * hi];
            const wbf8_t fa1_lo = pack_frag(
                *reinterpret_cast<const uint2*>(plo1),
                *reinterpret_cast<const uint2*>(plo1 + 8u));
            const uint32_t vcol1a = (hi + 4u) ^ v_lo_sw;
            const uint32_t vcol1b = (hi + 6u) ^ v_lo_sw;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                const uint32_t d = nq * kDimsPerSplit + nt * 16u + lo;
                const wbf8_t fb1 = pack_frag(s.kv.v_lds[d][vcol1a], s.kv.v_lds[d][vcol1b]);
                oacc[nt] = wmma_bf16(fa1, fb1, oacc[nt]);
                oacc[nt] = wmma_bf16(fa1_lo, fb1, oacc[nt]);
                if ((nt & 1u) == 1u) asm volatile("");
            }
        }

        detail::lds_barrier();
    }

    if (invalid) return;

    const bool final_block = kMode != 3u ||
        kv_block_start + kRotG4PrefillKvBlockTokens >= visible_max;
    uint32_t ep_tid = threadIdx.x;
    asm volatile("" : "+v"(ep_tid));
    if (ep_tid < kTileRows && ep_tid < rows) {
        if constexpr (kMode == 3u) {
            const size_t state = static_cast<size_t>(row0 + ep_tid) * q_heads + q_head;
            state_max[state] = s.row_m[ep_tid];
            state_sum[state] = s.row_l[ep_tid];
        }
        s.row_alpha[ep_tid] = (final_block && s.row_l[ep_tid] > 0.0f) ? (1.0f / s.row_l[ep_tid]) : 0.0f;
    }
    detail::lds_barrier();

    const uint32_t ep_lane = ep_tid & 31u;
    const uint32_t ep_warp = ep_tid >> 5u;
    const uint32_t ep_hi = ep_lane >> 4u;
    const uint32_t ep_lo = ep_lane & 15u;
    const uint32_t ep_mt = ep_warp & (kMTiles - 1u);
    const uint32_t ep_nq = ep_warp >> 2u;
    const uint32_t ep_r_base = ep_mt * 16u + 8u * ep_hi;

    float inv_l[8];
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        inv_l[e] = s.row_alpha[ep_r_base + e];
    }

    void* ep_out_base = out_base;
    asm volatile("" : "+s"(ep_out_base));
    uint32_t ep_stride = a.output_row_stride;
    asm volatile("" : "+s"(ep_stride));
    uint32_t ep_row0 = row0;
    asm volatile("" : "+s"(ep_row0));
    uint32_t ep_q_head = q_head;
    asm volatile("" : "+s"(ep_q_head));
    if (a.output_dtype == PagedAttentionOutputDType::F32) {
        float* out_f32 = reinterpret_cast<float*>(ep_out_base);
        #pragma unroll
        for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
            const uint32_t dim = ep_nq * kDimsPerSplit + nt * 16u + ep_lo;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t r = ep_r_base + e;
                if (r < rows && (!final_block || inv_l[e] > 0.0f)) {
                    const float v = final_block ? (oacc[nt][e] * inv_l[e]) : oacc[nt][e];
                    const size_t o = static_cast<size_t>(ep_row0 + r) * ep_stride
                        + static_cast<size_t>(ep_q_head) * kHeadDim + dim;
                    out_f32[o] = v;
                }
            }
            asm volatile("");
        }
    } else {
        bf16* out_bf16 = reinterpret_cast<bf16*>(ep_out_base);
        #pragma unroll
        for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
            const uint32_t dim = ep_nq * kDimsPerSplit + nt * 16u + ep_lo;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t r = ep_r_base + e;
                if (r < rows && (!final_block || inv_l[e] > 0.0f)) {
                    const float v = final_block ? (oacc[nt][e] * inv_l[e]) : oacc[nt][e];
                    const size_t o = static_cast<size_t>(ep_row0 + r) * ep_stride
                        + static_cast<size_t>(ep_q_head) * kHeadDim + dim;
                    out_bf16[o] = __float2bfloat16(v);
                }
            }
            asm volatile("");
        }
    }
}

template <bool kMasked>
struct PrefillFastSharedD128 {
    static constexpr uint32_t kPitchK = 136u;
    static constexpr uint32_t kPitchV = 36u;
    static constexpr uint32_t kPitchP = 36u;
    unsigned short k_page[32u][kPitchK];
    unsigned short v_page[128u][kPitchV];
    unsigned short p_tile[4u][16u][kPitchP];
    unsigned short p_tile_lo[4u][16u][kPitchP];
    float k_scale[32u];
    float v_scale[32u];
    float row_m[64u];
    float row_l[64u];
    uint32_t vis[64u];
    uint32_t page_bits[kMasked ? kPageBitmapWords : 1u];
};

template <uint32_t kMode, bool kMasked>
__global__ __launch_bounds__(128u, 2)
void attention_paged_prefill_d128_fast(
    const PagedAttentionCommonArgs a,
    const bf16* k_pool,
    const bf16* v_pool,
    const uint8_t* k_code_pool,
    const uint8_t* v_code_pool,
    const float* fp8_k_scale,
    const float* fp8_v_scale,
    void* out_base,
    uint32_t kv_block_start,
    float* state_max,
    float* state_sum,
    uint32_t first_kv_block_start = 0u) {
    static_assert(kMode == 0u || kMode == 1u || kMode == 3u);
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kTileRows = 64u;
    constexpr uint32_t kKsPerWarp = 8u;
    constexpr uint32_t kOFrags = 8u;
    constexpr uint32_t kPitchK = PrefillFastSharedD128<kMasked>::kPitchK;
    constexpr uint32_t kPitchV = PrefillFastSharedD128<kMasked>::kPitchV;
    constexpr uint32_t kPitchP = PrefillFastSharedD128<kMasked>::kPitchP;
    constexpr float kLog2E = 1.4426950408889634074f;

    const uint32_t q_heads = a.q_heads;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const float scale_log2 = a.scale * kLog2E;

    const uint32_t tile_x = (gridDim.x - 1u) - blockIdx.x;
    const uint32_t row0 = tile_x * kTileRows;
    if (row0 >= a.rows) return;

    const uint32_t rows = min(a.rows - row0, kTileRows);
    const uint32_t slot = a.row_sequence_slots[row0];
    if (slot >= a.max_sequences) return;
    const uint32_t visible_max = a.row_positions[row0 + rows - 1u] + 1u;
    const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * a.page_tokens;
    if (static_cast<uint64_t>(visible_max) > cap) return;

    uint32_t page_count = 0u;
    if constexpr (kMode == 3u) {
        const uint32_t block_end = min(
            visible_max, kv_block_start + kRotG4PrefillKvBlockTokens);
        page_count = block_end > kv_block_start
            ? (block_end - kv_block_start + kPageTokens - 1u) / kPageTokens
            : 0u;
        if (page_count == 0u) return;
    } else {
        page_count = (visible_max + kPageTokens - 1u) / kPageTokens;
    }

    const uint32_t* block_table =
        a.block_tables + static_cast<size_t>(slot) * a.block_table_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t hi = lane >> 4u;
    const uint32_t lo = lane & 15u;
    const uint32_t q_head = blockIdx.y;
    const uint32_t kv_head = q_head / q_per_kv;

    __shared__ PrefillFastSharedD128<kMasked> s;

    bool page_filter = false;
    if constexpr (kMasked) {
        page_filter = a.block_mask != nullptr && page_count <= kPageBitmapWords * 32u;
        if (page_filter) {
            if constexpr (kMode == 3u) {
                const uint32_t block_end =
                    min(visible_max, kv_block_start + kRotG4PrefillKvBlockTokens);
                paged_build_page_bits_range(
                    a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift,
                    row0, rows, kv_block_start, block_end, kPageTokens,
                    kv_block_start / kPageTokens, page_count, kPageBitmapWords,
                    s.page_bits);
            } else {
                paged_build_page_bits(a.block_mask, a.mask_stride, a.mask_block_shift, row0,
                                      rows, visible_max, kPageTokens, page_count,
                                      kPageBitmapWords, s.page_bits);
            }
        }
    }

    if (tid < kTileRows) {
        s.vis[tid] = (tid < rows) ? (a.row_positions[row0 + tid] + 1u) : 0u;
        if constexpr (kMode == 3u) {
            if (kv_block_start > first_kv_block_start && tid < rows) {
                const size_t state = static_cast<size_t>(row0 + tid) * q_heads + q_head;
                s.row_m[tid] = state_max[state];
                s.row_l[tid] = state_sum[state];
            } else {
                s.row_m[tid] = -FLT_MAX;
                s.row_l[tid] = 0.0f;
            }
        } else {
            s.row_m[tid] = -FLT_MAX;
            s.row_l[tid] = 0.0f;
        }
    }
    detail::lds_barrier();

    const uint32_t r_base = warp * 16u + 8u * hi;

    wf8_t oacc[kOFrags];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
        oacc[nt] = wf8_t{};
    }
    if constexpr (kMode == 3u) {
        if (kv_block_start > first_kv_block_start) {
            if (a.output_dtype == PagedAttentionOutputDType::F32) {
                const float* out_f32 = reinterpret_cast<const float*>(out_base);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t dim = nt * 16u + lo;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t r = r_base + e;
                        if (r < rows) {
                            const size_t o = static_cast<size_t>(row0 + r) *
                                a.output_row_stride +
                                static_cast<size_t>(q_head) * kHeadDim + dim;
                            oacc[nt][e] = out_f32[o];
                        }
                    }
                }
            } else {
                const bf16* out_bf16 = reinterpret_cast<const bf16*>(out_base);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t dim = nt * 16u + lo;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t r = r_base + e;
                        if (r < rows) {
                            const size_t o = static_cast<size_t>(row0 + r) *
                                a.output_row_stride +
                                static_cast<size_t>(q_head) * kHeadDim + dim;
                            oacc[nt][e] = __bfloat162float(out_bf16[o]);
                        }
                    }
                }
            }
        }
    }

    const uint32_t q_local_row = warp * 16u + lo;
    const uint32_t q_row_clamped = q_local_row < rows ? row0 + q_local_row : row0;
    const unsigned short* q_row_ptr = reinterpret_cast<const unsigned short*>(a.q)
        + static_cast<size_t>(q_row_clamped) * a.q_row_stride
        + static_cast<size_t>(q_head) * kHeadDim
        + 4u * hi;

    wbf8_t q_frag[kKsPerWarp];
    #pragma unroll
    for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
        const unsigned short* p = q_row_ptr + ks * 16u;
        q_frag[ks] = pack_frag(
            *reinterpret_cast<const uint2*>(p),
            *reinterpret_cast<const uint2*>(p + 8u));
    }

    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const uint64_t head_off = static_cast<uint64_t>(kv_head) * kHeadDim;
    const size_t fp8_scale_layer_base =
        static_cast<size_t>(a.layer) * a.num_pages * kPageTokens * a.kv_heads;
    const uint32_t row0_vis = a.row_positions[row0] + 1u;
    const uint32_t min_pos_tile =
        (a.sliding_window != 0u && row0_vis > a.sliding_window)
            ? (row0_vis - a.sliding_window)
            : 0u;
    const uint32_t page_begin_idx = (kMode == 3u)
        ? ((min_pos_tile > kv_block_start)
               ? (((min_pos_tile - kv_block_start) / kPageTokens) & ~1u)
               : 0u)
        : ((min_pos_tile / kPageTokens) & ~1u);
    bool invalid = false;

    for (uint32_t page_index = page_begin_idx; page_index < page_count; page_index += 2u) {
        const bool has_p1 = (page_index + 1u) < page_count;
        const uint32_t page0 = kMode == 3u ? page_index : block_table[page_index];
        const uint32_t page1 = has_p1
            ? (kMode == 3u ? (page_index + 1u) : block_table[page_index + 1u])
            : page0;
        if constexpr (kMode != 3u) {
            if (page0 >= a.num_pages || (has_p1 && page1 >= a.num_pages)) {
                invalid = true;
                break;
            }
        }
        if constexpr (kMasked) {
            if (page_filter) {
                const bool sel0 = paged_page_selected(s.page_bits, page_index);
                const bool sel1 = has_p1 && paged_page_selected(s.page_bits, page_index + 1u);
                if (!sel0 && !sel1) continue;
            }
        }
        const uint32_t page_start0 = (kMode == 3u ? kv_block_start : 0u) +
            page_index * kPageTokens;
        const uint32_t page_start1 = page_start0 + kPageTokens;
        uint32_t tok0 = visible_max - page_start0;
        if (tok0 > kPageTokens) tok0 = kPageTokens;
        uint32_t tok1 = has_p1 ? (visible_max - page_start1) : 0u;
        if (tok1 > kPageTokens) tok1 = kPageTokens;

        const uint64_t pbase0 = kMode == 3u
            ? static_cast<uint64_t>(page_index) * kPageTokens * a.elems_per_token
            : layer_base + static_cast<uint64_t>(page0) * a.elems_per_page;
        const uint64_t pbase1 = kMode == 3u
            ? static_cast<uint64_t>(page_index + 1u) * kPageTokens * a.elems_per_token
            : layer_base + static_cast<uint64_t>(page1) * a.elems_per_page;

        if constexpr (kMode == 1u) {
            if (tid < 32u) {
                const bool p1 = tid >= 16u;
                const uint32_t t = tid & 15u;
                const uint32_t lim = p1 ? tok1 : tok0;
                if (t < lim) {
                    const uint32_t pg = p1 ? page1 : page0;
                    const size_t si = fp8_scale_layer_base +
                        (static_cast<size_t>(pg) * kPageTokens + t) * kv_heads + kv_head;
                    s.k_scale[tid] = fp8_k_scale[si];
                    s.v_scale[tid] = fp8_v_scale[si];
                } else {
                    s.k_scale[tid] = 0.0f;
                    s.v_scale[tid] = 0.0f;
                }
            }
        }

        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx = step * 128u + tid;
            const uint32_t tok = idx >> 4u;
            const uint32_t c = idx & 15u;
            const bool p1 = tok >= 16u;
            const uint32_t t = tok & 15u;
            const uint32_t lim = p1 ? tok1 : tok0;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (t < lim) {
                const uint64_t pb = p1 ? pbase1 : pbase0;
                const size_t off = static_cast<size_t>(t) * a.elems_per_token + c * 8u;
                if constexpr (kMode == 1u) {
                    const uint2 kr = *reinterpret_cast<const uint2*>(k_code_pool + pb + head_off + off);
                    const uint2 vr = *reinterpret_cast<const uint2*>(v_code_pool + pb + head_off + off);
                    const uint2 k0 = fp8_x4_to_bf16_exact_u2(kr.x);
                    const uint2 k1 = fp8_x4_to_bf16_exact_u2(kr.y);
                    const uint2 v0 = fp8_x4_to_bf16_exact_u2(vr.x);
                    const uint2 v1 = fp8_x4_to_bf16_exact_u2(vr.y);
                    kv = make_uint4(k0.x, k0.y, k1.x, k1.y);
                    vv = make_uint4(v0.x, v0.y, v1.x, v1.y);
                } else {
                    kv = *reinterpret_cast<const uint4*>(k_pool + pb + head_off + off);
                    vv = *reinterpret_cast<const uint4*>(v_pool + pb + head_off + off);
                }
            }
            *reinterpret_cast<uint4*>(&s.k_page[tok][c * 8u]) = kv;
            const uint32_t d0 = c * 8u;
            s.v_page[d0 + 0u][tok] = static_cast<unsigned short>(vv.x & 0xFFFFu);
            s.v_page[d0 + 1u][tok] = static_cast<unsigned short>(vv.x >> 16u);
            s.v_page[d0 + 2u][tok] = static_cast<unsigned short>(vv.y & 0xFFFFu);
            s.v_page[d0 + 3u][tok] = static_cast<unsigned short>(vv.y >> 16u);
            s.v_page[d0 + 4u][tok] = static_cast<unsigned short>(vv.z & 0xFFFFu);
            s.v_page[d0 + 5u][tok] = static_cast<unsigned short>(vv.z >> 16u);
            s.v_page[d0 + 6u][tok] = static_cast<unsigned short>(vv.w & 0xFFFFu);
            s.v_page[d0 + 7u][tok] = static_cast<unsigned short>(vv.w >> 16u);
            asm volatile("");
        }
        detail::lds_barrier();

        wf8_t sc0 = wf8_t{};
        wf8_t sc1 = wf8_t{};
        #pragma unroll
        for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
            const wbf8_t fk0 = frag_nk(&s.k_page[0][0], kPitchK, 0u, ks * 16u, lane);
            const wbf8_t fk1 = frag_nk(&s.k_page[16][0], kPitchK, 0u, ks * 16u, lane);
            sc0 = wmma_bf16(q_frag[ks], fk0, sc0);
            sc1 = wmma_bf16(q_frag[ks], fk1, sc1);
            if ((ks & 1u) == 1u) asm volatile("");
        }

        const uint32_t t_a = page_start0 + lo;
        const uint32_t t_b = page_start1 + lo;
        const float ks0 = (kMode == 1u) ? (scale_log2 * s.k_scale[lo]) : scale_log2;
        const float ks1 = (kMode == 1u) ? (scale_log2 * s.k_scale[16u + lo]) : scale_log2;
        const float vs0 = (kMode == 1u) ? s.v_scale[lo] : 1.0f;
        const float vs1 = (kMode == 1u) ? s.v_scale[16u + lo] : 1.0f;

        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = r_base + e;
            const uint32_t visr = s.vis[r];
            const uint32_t min_pos_r =
                (a.sliding_window != 0u && visr > a.sliding_window)
                    ? (visr - a.sliding_window)
                    : 0u;
            bool ok0 = t_a < visr && t_a >= min_pos_r;
            bool ok1 = has_p1 && t_b < visr && t_b >= min_pos_r;
            if constexpr (kMasked) {
                const uint32_t mask_row = row0 + r;
                ok0 = ok0 && paged_token_visible(
                    a.block_mask, a.mask_stride, a.mask_blocks,
                    a.mask_block_shift, mask_row, t_a);
                ok1 = ok1 && paged_token_visible(
                    a.block_mask, a.mask_stride, a.mask_blocks,
                    a.mask_block_shift, mask_row, t_b);
            }
            const float f0 = ok0 ? (sc0[e] * ks0) : -FLT_MAX;
            const float f1 = ok1 ? (sc1[e] * ks1) : -FLT_MAX;
            float pmax = fmaxf(f0, f1);
            pmax = fmaxf(pmax, lane_xor1_f(pmax));
            pmax = fmaxf(pmax, lane_xor2_f(pmax));
            pmax = fmaxf(pmax, lane_xor4_f(pmax));
            pmax = fmaxf(pmax, lane_xor8_f(pmax));
            const float m_old = s.row_m[r];
            const float m_new = fmaxf(m_old, pmax);
            const float al = (m_old == m_new) ? 1.0f : fast_exp2(m_old - m_new);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) oacc[nt][e] *= al;
            const float p0v = ok0 ? fast_exp2(f0 - m_new) : 0.0f;
            const float p1v = ok1 ? fast_exp2(f1 - m_new) : 0.0f;
            float psum = p0v + p1v;
            psum += lane_xor1_f(psum);
            psum += lane_xor2_f(psum);
            psum += lane_xor4_f(psum);
            psum += lane_xor8_f(psum);
            if (lo == 0u) {
                s.row_m[r] = m_new;
                s.row_l[r] = s.row_l[r] * al + psum;
            }
            const float pv0 = (kMode == 1u) ? (p0v * vs0) : p0v;
            const float pv1 = (kMode == 1u) ? (p1v * vs1) : p1v;
            const unsigned short p0hi = f2bf(pv0);
            const unsigned short p0lo = f2bf(pv0 - __bfloat162float(__ushort_as_bfloat16(p0hi)));
            const unsigned short p1hi = f2bf(pv1);
            const unsigned short p1lo = f2bf(pv1 - __bfloat162float(__ushort_as_bfloat16(p1hi)));
            const uint32_t rl = 8u * hi + e;
            s.p_tile[warp][rl][lo] = p0hi;
            s.p_tile_lo[warp][rl][lo] = p0lo;
            s.p_tile[warp][rl][16u + lo] = p1hi;
            s.p_tile_lo[warp][rl][16u + lo] = p1lo;
        }
        asm volatile("s_wait_dscnt 0" ::: "memory");

        {
            const wbf8_t fa0 = frag_nk(&s.p_tile[warp][0][0], kPitchP, 0u, 0u, lane);
            const wbf8_t fa0_lo = frag_nk(&s.p_tile_lo[warp][0][0], kPitchP, 0u, 0u, lane);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                const wbf8_t fb0 = frag_nk(&s.v_page[0][0], kPitchV, nt * 16u, 0u, lane);
                oacc[nt] = wmma_bf16(fa0, fb0, oacc[nt]);
                oacc[nt] = wmma_bf16(fa0_lo, fb0, oacc[nt]);
                if ((nt & 1u) == 1u) asm volatile("");
            }
        }
        {
            const wbf8_t fa1 = frag_nk(&s.p_tile[warp][0][0], kPitchP, 0u, 16u, lane);
            const wbf8_t fa1_lo = frag_nk(&s.p_tile_lo[warp][0][0], kPitchP, 0u, 16u, lane);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                const wbf8_t fb1 = frag_nk(&s.v_page[0][0], kPitchV, nt * 16u, 16u, lane);
                oacc[nt] = wmma_bf16(fa1, fb1, oacc[nt]);
                oacc[nt] = wmma_bf16(fa1_lo, fb1, oacc[nt]);
                if ((nt & 1u) == 1u) asm volatile("");
            }
        }
        detail::lds_barrier();
    }

    if (invalid) return;

    const bool final_block = kMode != 3u ||
        kv_block_start + kRotG4PrefillKvBlockTokens >= visible_max;
    if constexpr (kMode == 3u) {
        if (!final_block && tid < kTileRows && tid < rows) {
            const size_t state = static_cast<size_t>(row0 + tid) * q_heads + q_head;
            state_max[state] = s.row_m[tid];
            state_sum[state] = s.row_l[tid];
        }
    }

    float inv_l[8];
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float l = s.row_l[r_base + e];
        inv_l[e] = final_block ? (l > 0.0f ? (1.0f / l) : 0.0f) : 1.0f;
    }

    #pragma unroll
    for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
        const uint32_t dim = nt * 16u + lo;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = r_base + e;
            if (r < rows && (!final_block || inv_l[e] > 0.0f)) {
                const float v = oacc[nt][e] * inv_l[e];
                const size_t o = static_cast<size_t>(row0 + r) * a.output_row_stride
                    + static_cast<size_t>(q_head) * kHeadDim + dim;
                if (a.output_dtype == PagedAttentionOutputDType::F32)
                    reinterpret_cast<float*>(out_base)[o] = v;
                else
                    reinterpret_cast<bf16*>(out_base)[o] = __float2bfloat16(v);
            }
        }
    }
}

using whf8_t = _Float16 __attribute__((ext_vector_type(8)));
using whf2_t = _Float16 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ uint32_t pk_f16x2(float a, float b) {
    return __builtin_bit_cast(uint32_t, __builtin_amdgcn_cvt_pkrtz(a, b));
}

__device__ __forceinline__ uint32_t pk_f16x2_rn(float a, float b) {
    const whf2_t v = { static_cast<_Float16>(a), static_cast<_Float16>(b) };
    return __builtin_bit_cast(uint32_t, v);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2(uint32_t w) {
    return pk_f16x2(
        __builtin_bit_cast(float, w << 16u),
        __builtin_bit_cast(float, w & 0xFFFF0000u));
}

__device__ __forceinline__ whf8_t pack_f16_frag(uint4 u) {
    return __builtin_bit_cast(whf8_t, u);
}

__device__ __forceinline__ wf8_t wmma_f16(whf8_t a, whf8_t b, wf8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ float swap16_f(float x) {
    return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(
        __builtin_bit_cast(int, x), __builtin_bit_cast(int, x),
        0x76543210, static_cast<int>(0xFEDCBA98u), false, false));
}

__device__ __forceinline__ bool wave_any_b(bool p) {
    return __ballot(p) != 0ull;
}

template <bool kMasked>
struct PrefillGqaF16SharedD128 {
    static constexpr uint32_t kTileKeys = 32u;
    static constexpr uint32_t kPitchK = 136u;
    static constexpr uint32_t kPitchV = 40u;
    alignas(16) uint16_t s_k[kTileKeys][kPitchK];
    alignas(16) uint16_t s_v[128u][kPitchV];
    uint32_t page_bits[kMasked ? kPageBitmapWords : 1u];
};

template <uint32_t kMode, bool kMasked, uint32_t kGqa>
__global__ __launch_bounds__(512u, 1) __attribute__((amdgpu_waves_per_eu(8, 8)))
void attention_paged_prefill_d128_gqa_f16(
    const PagedAttentionCommonArgs a,
    const bf16* __restrict__ k_pool,
    const bf16* __restrict__ v_pool,
    void* __restrict__ out_base,
    uint32_t kv_block_start,
    float* __restrict__ state_max,
    float* __restrict__ state_sum,
    uint32_t first_kv_block_start = 0u) {
    static_assert(kMode == 0u || kMode == 3u);
    static_assert(kGqa == 1u || kGqa == 2u || kGqa == 4u || kGqa == 8u || kGqa == 16u);
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kNks = 8u;
    constexpr uint32_t kNwarps = 16u;
    constexpr uint32_t kBlockQ = (kNwarps * 16u) / kGqa;
    constexpr uint32_t kPitchV = PrefillGqaF16SharedD128<kMasked>::kPitchV;
    constexpr float kLog2E = 1.4426950408889634074f;
    constexpr float kPGrow = 0.0f;

    const uint32_t tile_x = (gridDim.x - 1u) - blockIdx.x;
    const uint32_t row0 = tile_x * kBlockQ;
    if (row0 >= a.rows) return;

    const uint32_t rows = min(a.rows - row0, kBlockQ);
    const uint32_t slot = a.row_sequence_slots[row0];
    if (slot >= a.max_sequences) return;
    const uint32_t visible_max = a.row_positions[row0 + rows - 1u] + 1u;
    const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * a.page_tokens;
    if (static_cast<uint64_t>(visible_max) > cap) return;

    uint32_t page_count = 0u;
    if constexpr (kMode == 3u) {
        const uint32_t block_end = min(
            visible_max, kv_block_start + kRotG4PrefillKvBlockTokens);
        page_count = block_end > kv_block_start
            ? (block_end - kv_block_start + kPageTokens - 1u) / kPageTokens
            : 0u;
        if (page_count == 0u) return;
    } else {
        page_count = (visible_max + kPageTokens - 1u) / kPageTokens;
    }

    const uint32_t* const block_table =
        a.block_tables + static_cast<size_t>(slot) * a.block_table_stride;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t c = lane & 15u;
    const uint32_t h = lane >> 4u;
    const uint32_t kv_head = blockIdx.y;

    __shared__ PrefillGqaF16SharedD128<kMasked> s;

    bool page_filter = false;
    if constexpr (kMasked) {
        page_filter = a.block_mask != nullptr && page_count <= kPageBitmapWords * 32u;
        if (page_filter) {
            if constexpr (kMode == 3u) {
                const uint32_t block_end =
                    min(visible_max, kv_block_start + kRotG4PrefillKvBlockTokens);
                paged_build_page_bits_range(
                    a.block_mask, a.mask_stride, a.mask_blocks, a.mask_block_shift,
                    row0, rows, kv_block_start, block_end, kPageTokens,
                    kv_block_start / kPageTokens, page_count, kPageBitmapWords,
                    s.page_bits);
            } else {
                paged_build_page_bits(a.block_mask, a.mask_stride, a.mask_block_shift, row0,
                                      rows, visible_max, kPageTokens, page_count,
                                      kPageBitmapWords, s.page_bits);
            }
            detail::lds_barrier();
        }
    }

    const uint32_t row_local = warp * 16u + c;
    const uint32_t qi = row_local / kGqa;
    const uint32_t hi = row_local - qi * kGqa;
    const bool live = qi < rows;
    const uint32_t q_row = row0 + (live ? qi : (rows - 1u));
    const uint32_t q_head = kv_head * kGqa + hi;
    const uint32_t visr = live ? (a.row_positions[q_row] + 1u) : 0u;
    const uint32_t min_pos_r =
        (a.sliding_window != 0u && visr > a.sliding_window) ? (visr - a.sliding_window) : 0u;

    const float scale_log2 = a.scale * kLog2E;
    whf8_t qf[kNks];
    {
        const unsigned short* const qp = reinterpret_cast<const unsigned short*>(a.q)
            + static_cast<size_t>(q_row) * a.q_row_stride
            + static_cast<size_t>(q_head) * kHeadDim + 8u * h;
        #pragma unroll
        for (uint32_t ks = 0u; ks < kNks; ++ks) {
            const unsigned short* const p = qp + ks * 16u;
            const uint32_t w0 = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16u);
            const uint32_t w1 = static_cast<uint32_t>(p[2]) | (static_cast<uint32_t>(p[3]) << 16u);
            const uint32_t w2 = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 16u);
            const uint32_t w3 = static_cast<uint32_t>(p[6]) | (static_cast<uint32_t>(p[7]) << 16u);
            qf[ks] = pack_f16_frag(make_uint4(
                bf16x2_to_f16x2(w0),
                bf16x2_to_f16x2(w1),
                bf16x2_to_f16x2(w2),
                bf16x2_to_f16x2(w3)));
        }
    }

    float m_ref = -3.0e38f;
    float l_i = 0.0f;
    wf8_t acc[kNks];
    #pragma unroll
    for (uint32_t dt = 0u; dt < kNks; ++dt) acc[dt] = wf8_t{};

    if constexpr (kMode == 3u) {
        if (kv_block_start > first_kv_block_start && live) {
            const size_t st_idx = static_cast<size_t>(q_row) * a.q_heads + q_head;
            m_ref = state_max[st_idx];
            l_i = (h == 0u) ? state_sum[st_idx] : 0.0f;
            const size_t ob = static_cast<size_t>(q_row) * a.output_row_stride
                + static_cast<size_t>(q_head) * kHeadDim + 8u * h;
            if (a.output_dtype == PagedAttentionOutputDType::F32) {
                const float* const of = reinterpret_cast<const float*>(out_base) + ob;
                #pragma unroll
                for (uint32_t dt = 0u; dt < kNks; ++dt) {
                    const float* const op = of + dt * 16u;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) acc[dt][e] = op[e];
                }
            } else {
                const bf16* const obf = reinterpret_cast<const bf16*>(out_base) + ob;
                #pragma unroll
                for (uint32_t dt = 0u; dt < kNks; ++dt) {
                    const bf16* const op = obf + dt * 16u;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) acc[dt][e] = __bfloat162float(op[e]);
                }
            }
        }
    }

    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const uint64_t head_off = static_cast<uint64_t>(kv_head) * kHeadDim;
    const uint32_t row0_vis = a.row_positions[row0] + 1u;
    const uint32_t min_pos_tile =
        (a.sliding_window != 0u && row0_vis > a.sliding_window)
            ? (row0_vis - a.sliding_window)
            : 0u;
    const uint32_t page_begin_idx = (kMode == 3u)
        ? ((min_pos_tile > kv_block_start)
               ? (((min_pos_tile - kv_block_start) / kPageTokens) & ~1u)
               : 0u)
        : ((min_pos_tile / kPageTokens) & ~1u);

    const whf2_t f16_one2 = { static_cast<_Float16>(1.0f), static_cast<_Float16>(1.0f) };

    const uint32_t k_tok = tid >> 4u;
    const uint32_t k_ch = tid & 15u;
    const bool k_p1 = k_tok >= 16u;
    const uint32_t k_t = k_tok & 15u;
    const uint32_t v_kp = tid & 15u;
    const uint32_t v_dg = tid >> 4u;
    const bool v_p1 = v_kp >= 8u;
    const uint32_t v_t0 = (v_kp & 7u) * 2u;

    bool invalid = false;

    auto fetch_kv_pair = [&](uint32_t p_idx, uint4& kv_out, uint2& vv0_out, uint2& vv1_out,
                             bool& has_p1_out, uint32_t& ps0_out, uint32_t& ps1_out) -> bool {
        has_p1_out = (p_idx + 1u) < page_count;
        const uint32_t page0 = kMode == 3u ? p_idx : block_table[p_idx];
        const uint32_t page1 = has_p1_out
            ? (kMode == 3u ? (p_idx + 1u) : block_table[p_idx + 1u])
            : page0;
        if constexpr (kMode != 3u) {
            if (page0 >= a.num_pages || (has_p1_out && page1 >= a.num_pages)) {
                invalid = true;
                return false;
            }
        }
        ps0_out = (kMode == 3u ? kv_block_start : 0u) + p_idx * kPageTokens;
        ps1_out = ps0_out + kPageTokens;
        uint32_t tok0 = visible_max - ps0_out;
        if (tok0 > kPageTokens) tok0 = kPageTokens;
        uint32_t tok1 = has_p1_out ? (visible_max - ps1_out) : 0u;
        if (tok1 > kPageTokens) tok1 = kPageTokens;
        const uint64_t pbase0 = kMode == 3u
            ? static_cast<uint64_t>(p_idx) * kPageTokens * a.elems_per_token
            : layer_base + static_cast<uint64_t>(page0) * a.elems_per_page;
        const uint64_t pbase1 = kMode == 3u
            ? static_cast<uint64_t>(p_idx + 1u) * kPageTokens * a.elems_per_token
            : layer_base + static_cast<uint64_t>(page1) * a.elems_per_page;
        kv_out = make_uint4(0u, 0u, 0u, 0u);
        {
            const uint32_t lim = k_p1 ? tok1 : tok0;
            if (k_t < lim) {
                const uint64_t pb = k_p1 ? pbase1 : pbase0;
                kv_out = *reinterpret_cast<const uint4*>(
                    k_pool + pb + head_off + static_cast<size_t>(k_t) * a.elems_per_token + k_ch * 8u);
            }
        }
        vv0_out = make_uint2(0u, 0u);
        vv1_out = make_uint2(0u, 0u);
        {
            const uint32_t lim = v_p1 ? tok1 : tok0;
            const uint64_t pb = v_p1 ? pbase1 : pbase0;
            const uint64_t v_base = pb + head_off + v_dg * 4u;
            if (v_t0 < lim) {
                vv0_out = *reinterpret_cast<const uint2*>(
                    v_pool + v_base + static_cast<size_t>(v_t0) * a.elems_per_token);
            }
            if (v_t0 + 1u < lim) {
                vv1_out = *reinterpret_cast<const uint2*>(
                    v_pool + v_base + static_cast<size_t>(v_t0 + 1u) * a.elems_per_token);
            }
        }
        return true;
    };

    auto store_kv_pair = [&](const uint4& kv, const uint2& vv0, const uint2& vv1) {
        const uint4 kh = make_uint4(
            bf16x2_to_f16x2(kv.x), bf16x2_to_f16x2(kv.y),
            bf16x2_to_f16x2(kv.z), bf16x2_to_f16x2(kv.w));
        *reinterpret_cast<uint4*>(&s.s_k[k_tok][k_ch * 8u]) = kh;

        const uint32_t vh00 = bf16x2_to_f16x2(vv0.x);
        const uint32_t vh01 = bf16x2_to_f16x2(vv0.y);
        const uint32_t vh10 = bf16x2_to_f16x2(vv1.x);
        const uint32_t vh11 = bf16x2_to_f16x2(vv1.y);
        const uint32_t d0 = v_dg * 4u;
        *reinterpret_cast<uint32_t*>(&s.s_v[d0 + 0u][v_kp * 2u]) =
            (vh00 & 0xFFFFu) | (vh10 << 16u);
        *reinterpret_cast<uint32_t*>(&s.s_v[d0 + 1u][v_kp * 2u]) =
            (vh00 >> 16u) | (vh10 & 0xFFFF0000u);
        *reinterpret_cast<uint32_t*>(&s.s_v[d0 + 2u][v_kp * 2u]) =
            (vh01 & 0xFFFFu) | (vh11 << 16u);
        *reinterpret_cast<uint32_t*>(&s.s_v[d0 + 3u][v_kp * 2u]) =
            (vh01 >> 16u) | (vh11 & 0xFFFF0000u);
    };

    uint4 kv_cur = make_uint4(0u, 0u, 0u, 0u);
    uint2 vv0_cur = make_uint2(0u, 0u);
    uint2 vv1_cur = make_uint2(0u, 0u);
    bool has_p1_cur = false;
    uint32_t ps0_cur = 0u, ps1_cur = 0u;
    if constexpr (!kMasked) {
        if (page_begin_idx < page_count) {
            fetch_kv_pair(page_begin_idx, kv_cur, vv0_cur, vv1_cur, has_p1_cur, ps0_cur, ps1_cur);
        }
    }

    for (uint32_t page_index = page_begin_idx; page_index < page_count && !invalid; page_index += 2u) {
        bool has_p1 = has_p1_cur;
        uint32_t page_start0 = ps0_cur;
        uint32_t page_start1 = ps1_cur;
        if constexpr (kMasked) {
            if (page_filter) {
                const bool sel0 = paged_page_selected(s.page_bits, page_index);
                const bool sel1 = ((page_index + 1u) < page_count) && paged_page_selected(s.page_bits, page_index + 1u);
                if (!sel0 && !sel1) continue;
            }
            if (!fetch_kv_pair(page_index, kv_cur, vv0_cur, vv1_cur, has_p1, page_start0, page_start1)) {
                break;
            }
        }
        store_kv_pair(kv_cur, vv0_cur, vv1_cur);
        detail::lds_barrier();

        uint4 kv_nxt = make_uint4(0u, 0u, 0u, 0u);
        uint2 vv0_nxt = make_uint2(0u, 0u);
        uint2 vv1_nxt = make_uint2(0u, 0u);
        bool has_p1_nxt = false;
        uint32_t ps0_nxt = 0u, ps1_nxt = 0u;
        if constexpr (!kMasked) {
            if (page_index + 2u < page_count) {
                fetch_kv_pair(page_index + 2u, kv_nxt, vv0_nxt, vv1_nxt, has_p1_nxt, ps0_nxt, ps1_nxt);
            }
        }

        #pragma unroll
        for (uint32_t mt = 0u; mt < 2u; ++mt) {
            if (mt == 1u && !has_p1) break;
            wf8_t sc = wf8_t{};
            const uint16_t* const krow = &s.s_k[mt * 16u + c][8u * h];
            #pragma unroll
            for (uint32_t g = 0u; g < kNks; g += 4u) {
                whf8_t kb[4];
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    kb[j] = pack_f16_frag(*reinterpret_cast<const uint4*>(krow + (g + j) * 16u));
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    sc = wmma_f16(kb[j], qf[g + j], sc);
                }
            }

            const uint32_t kbase = (mt == 0u ? page_start0 : page_start1) + 8u * h;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) sc[e] *= scale_log2;

            if (kMasked || wave_any_b(kbase + 7u >= visr) ||
                (a.sliding_window != 0u && wave_any_b(kbase < min_pos_r))) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t kk = kbase + e;
                    bool ok = kk < visr && kk >= min_pos_r;
                    if constexpr (kMasked) {
                        ok = ok && paged_token_visible(
                            a.block_mask, a.mask_stride, a.mask_blocks,
                            a.mask_block_shift, q_row, kk);
                    }
                    if (!ok) sc[e] = -INFINITY;
                }
            }

            float smax = sc[0];
            #pragma unroll
            for (uint32_t e = 1u; e < 8u; ++e) smax = fmaxf(smax, sc[e]);
            const float rmax = fmaxf(smax, swap16_f(smax));
            const bool row_grow = live && (rmax > m_ref + kPGrow);
            if (wave_any_b(row_grow)) {
                const float m_new = row_grow ? fmaxf(fmaxf(m_ref, rmax), -3.0e38f) : m_ref;
                const float alpha = fast_exp2(m_ref - m_new);
                #pragma unroll
                for (uint32_t dt = 0u; dt < kNks; ++dt) {
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) acc[dt][e] *= alpha;
                }
                l_i *= alpha;
                m_ref = m_new;
            }

            uint32_t pw[4];
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                pw[e] = pk_f16x2_rn(fast_exp2(sc[2u * e] - m_ref), fast_exp2(sc[2u * e + 1u] - m_ref));
                l_i = __builtin_amdgcn_fdot2(__builtin_bit_cast(whf2_t, pw[e]), f16_one2, l_i, false);
            }
            const whf8_t p16 = pack_f16_frag(make_uint4(pw[0], pw[1], pw[2], pw[3]));

            const uint16_t* const vbase = &s.s_v[c][mt * 16u + 8u * h];
            #pragma unroll
            for (uint32_t g = 0u; g < kNks; g += 4u) {
                whf8_t vb[4];
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    vb[j] = pack_f16_frag(
                        *reinterpret_cast<const uint4*>(vbase + (g + j) * 16u * kPitchV));
                }
                __builtin_amdgcn_sched_barrier(0);
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    acc[g + j] = wmma_f16(vb[j], p16, acc[g + j]);
                }
            }
        }

        if constexpr (!kMasked) {
            kv_cur = kv_nxt;
            vv0_cur = vv0_nxt;
            vv1_cur = vv1_nxt;
            has_p1_cur = has_p1_nxt;
            ps0_cur = ps0_nxt;
            ps1_cur = ps1_nxt;
        }
        detail::lds_barrier();
    }

    if (invalid || !live) return;

    l_i += swap16_f(l_i);
    const bool final_block = (kMode != 3u) ||
        (kv_block_start + kRotG4PrefillKvBlockTokens >= visible_max);
    if constexpr (kMode == 3u) {
        if (!final_block && h == 0u) {
            const size_t st_idx = static_cast<size_t>(q_row) * a.q_heads + q_head;
            state_max[st_idx] = m_ref;
            state_sum[st_idx] = l_i;
        }
    }

    const float inv_l = final_block ? (l_i > 0.0f ? (1.0f / l_i) : 0.0f) : 1.0f;
    if (final_block && inv_l == 0.0f) {
        const size_t ob = static_cast<size_t>(q_row) * a.output_row_stride
            + static_cast<size_t>(q_head) * kHeadDim + 8u * h;
        if (a.output_dtype == PagedAttentionOutputDType::F32) {
            float* const of = reinterpret_cast<float*>(out_base) + ob;
            #pragma unroll
            for (uint32_t dt = 0u; dt < kNks; ++dt) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) of[dt * 16u + e] = 0.0f;
            }
        } else {
            bf16* const obf = reinterpret_cast<bf16*>(out_base) + ob;
            #pragma unroll
            for (uint32_t dt = 0u; dt < kNks; ++dt) {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) obf[dt * 16u + e] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    const size_t ob = static_cast<size_t>(q_row) * a.output_row_stride
        + static_cast<size_t>(q_head) * kHeadDim + 8u * h;
    if (a.output_dtype == PagedAttentionOutputDType::F32) {
        float* const of = reinterpret_cast<float*>(out_base) + ob;
        const bool vec_ok = (a.output_row_stride & 3u) == 0u &&
            (reinterpret_cast<uintptr_t>(out_base) & 15u) == 0u;
        #pragma unroll
        for (uint32_t dt = 0u; dt < kNks; ++dt) {
            float o[8];
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) o[e] = acc[dt][e] * inv_l;
            if (vec_ok) {
                *reinterpret_cast<float4*>(of + dt * 16u + 0u) = make_float4(o[0], o[1], o[2], o[3]);
                *reinterpret_cast<float4*>(of + dt * 16u + 4u) = make_float4(o[4], o[5], o[6], o[7]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) of[dt * 16u + e] = o[e];
            }
        }
    } else {
        uint16_t* const obf = reinterpret_cast<uint16_t*>(out_base) + ob;
        const bool vec_ok = (a.output_row_stride & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(out_base) & 15u) == 0u;
        #pragma unroll
        for (uint32_t dt = 0u; dt < kNks; ++dt) {
            uint32_t pw[4];
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint16_t b0 = __builtin_bit_cast(uint16_t, __float2bfloat16(acc[dt][2u * e] * inv_l));
                const uint16_t b1 = __builtin_bit_cast(uint16_t, __float2bfloat16(acc[dt][2u * e + 1u] * inv_l));
                pw[e] = static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u);
            }
            if (vec_ok) {
                *reinterpret_cast<uint4*>(obf + dt * 16u) = make_uint4(pw[0], pw[1], pw[2], pw[3]);
            } else {
                #pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    obf[dt * 16u + 2u * e] = static_cast<uint16_t>(pw[e] & 0xFFFFu);
                    obf[dt * 16u + 2u * e + 1u] = static_cast<uint16_t>(pw[e] >> 16u);
                }
            }
        }
    }
}

template <uint32_t kMode>
bool try_launch_d128_gqa_f16(
    const PagedAttentionCommonArgs& common,
    const bf16* k_pool,
    const bf16* v_pool,
    void* out_base,
    uint32_t kv_block_start,
    float* state_max,
    float* state_sum,
    uint32_t first_kv_block_start,
    hipStream_t stream) {
    if (common.head_dim != 128u || common.rows < 64u) return false;
    if constexpr (kMode == 0u) {
        if ((common.elems_per_page % 8u) != 0u ||
            (common.elems_per_layer % 8u) != 0u ||
            (common.elems_per_token % 8u) != 0u ||
            (reinterpret_cast<uintptr_t>(k_pool) & 15u) != 0u ||
            (reinterpret_cast<uintptr_t>(v_pool) & 15u) != 0u) {
            return false;
        }
    }
    const uint32_t q_per_kv = common.q_heads / common.kv_heads;
    const bool masked = common.block_mask != nullptr;
    auto go = [&]<uint32_t kGqa>() {
        constexpr uint32_t kBlockQ = 256u / kGqa;
        const uint32_t tiles = (common.rows + kBlockQ - 1u) / kBlockQ;
        const dim3 grid(tiles, common.kv_heads);
        if (!masked) {
            attention_paged_prefill_d128_gqa_f16<kMode, false, kGqa><<<grid, 512u, 0, stream>>>(
                common, k_pool, v_pool, out_base, kv_block_start, state_max, state_sum,
                first_kv_block_start);
        } else {
            attention_paged_prefill_d128_gqa_f16<kMode, true, kGqa><<<grid, 512u, 0, stream>>>(
                common, k_pool, v_pool, out_base, kv_block_start, state_max, state_sum,
                first_kv_block_start);
        }
    };
    switch (q_per_kv) {
        case 16u: go.template operator()<16u>(); return true;
        case 8u:  go.template operator()<8u>();  return true;
        case 4u:  go.template operator()<4u>();  return true;
        case 2u:  go.template operator()<2u>();  return true;
        case 1u:  go.template operator()<1u>();  return true;
        default: return false;
    }
}

} }  // namespace v_prefill_bf16

namespace { namespace v_prefill_rotg4 {

using namespace v_prefill_bf16;
constexpr uint32_t kTileRows = 32u;

template <uint32_t kDim>
__global__ __launch_bounds__(32)
void attention_paged_prefill_rotg4_unpack_block(
    const PagedAttentionCommonArgs a,
    const uint8_t* k_code_pool,
    const uint8_t* v_code_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    uint32_t block_start,
    bf16* k_scratch,
    bf16* v_scratch,
    const uint8_t* k_host_pool = nullptr,
    const uint8_t* v_host_pool = nullptr,
    uint32_t vram_num_pages = 0u,
    uint32_t host_num_pages = 0u) {
    constexpr uint32_t kElems = kDim / 32u;
    const uint32_t lane = threadIdx.x;
    const uint32_t token = blockIdx.x / a.kv_heads;
    const uint32_t kv_head = blockIdx.x % a.kv_heads;
    const uint32_t position = block_start + token;
    const uint32_t slot = a.row_sequence_slots[0];
    const uint32_t visible = a.row_positions[a.rows - 1u] + 1u;
    bool active = position < visible && slot < a.max_sequences;
    uint32_t page = 0u;
    uint32_t page_offset = 0u;
    if (active) {
        const uint32_t logical_page = position / kPageTokens;
        page_offset = position % kPageTokens;
        if (logical_page >= a.block_table_stride) {
            active = false;
        } else {
            page = a.block_tables[static_cast<size_t>(slot) *
                a.block_table_stride + logical_page];
            active = page < a.num_pages;
        }
    }

    const uint32_t dimension_base = lane * kElems;
    float kval[kElems]{};
    float vval[kElems]{};
    if (active) {
        const uint32_t sid =
            (rotg4_format.sink_tokens > 0u && position < rotg4_format.sink_tokens &&
             page_sink_ids != nullptr && sink_slots > 0u &&
             page_offset < sink_slot_tokens)
                ? page_sink_ids[page]
                : 0xFFFFFFFFu;
        if (sid < sink_slots && k_sink_pool != nullptr && v_sink_pool != nullptr) {
            const uint64_t sink_elems_tok = static_cast<uint64_t>(a.kv_heads) * kDim;
            const uint64_t sink_elems_slot =
                static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
            const uint64_t sink_elems_layer =
                static_cast<uint64_t>(sink_slots) * sink_elems_slot;
            const uint64_t soff =
                static_cast<uint64_t>(a.layer) * sink_elems_layer +
                static_cast<uint64_t>(sid) * sink_elems_slot +
                static_cast<uint64_t>(page_offset) * sink_elems_tok +
                static_cast<uint64_t>(kv_head) * kDim + dimension_base;
            #pragma unroll
            for (uint32_t e = 0u; e < kElems; ++e) {
                kval[e] = __half2float(__ushort_as_half(k_sink_pool[soff + e]));
                vval[e] = __half2float(__ushort_as_half(v_sink_pool[soff + e]));
            }
        } else {
            const uint32_t k_slot_bytes = rotg4_k_slot_bytes(rotg4_format, kDim);
            const uint32_t v_slot_bytes = rotg4_v_slot_bytes(rotg4_format, kDim);
            const uint32_t vram_pages =
                vram_num_pages != 0u ? vram_num_pages : a.num_pages;
            const bool is_host = (k_host_pool != nullptr && v_host_pool != nullptr &&
                                  page >= vram_pages);
            const uint32_t local_page = is_host ? (page - vram_pages) : page;
            const uint32_t stride_pages = is_host ? host_num_pages : vram_pages;
            const uint64_t vectors_per_layer =
                static_cast<uint64_t>(stride_pages) * kPageTokens * a.kv_heads;
            const uint64_t vector =
                static_cast<uint64_t>(a.layer) * vectors_per_layer +
                (static_cast<uint64_t>(local_page) * kPageTokens + page_offset) * a.kv_heads +
                kv_head;
            if constexpr (kDim == 128u) {
                detail::rotg4::decode_rotg4_128_rot4(
                    (is_host ? k_host_pool : k_code_pool) + vector * k_slot_bytes,
                    rotg4_format.k_bits, lane, kval);
                detail::rotg4::decode_rotg4_128_rot4(
                    (is_host ? v_host_pool : v_code_pool) + vector * v_slot_bytes,
                    rotg4_format.v_bits, lane, vval);
            } else {
                detail::rotg4::decode_rotg4_rot8(
                    (is_host ? k_host_pool : k_code_pool) + vector * k_slot_bytes,
                    rotg4_format.k_bits, lane, kval);
                detail::rotg4::decode_rotg4_rot8(
                    (is_host ? v_host_pool : v_code_pool) + vector * v_slot_bytes,
                    rotg4_format.v_bits, lane, vval);
            }
        }
        if constexpr (kDim == 128u) {
            detail::rotg4::wht128_warp(kval, lane);
            detail::rotg4::wht128_warp(vval, lane);
        } else {
            detail::rotg4::wht32_warp(kval, lane);
            detail::rotg4::wht32_warp(vval, lane);
        }
    }

    const size_t output =
        (static_cast<size_t>(token) * a.kv_heads + kv_head) * kDim +
        dimension_base;
    #pragma unroll
    for (uint32_t e = 0u; e < kElems; ++e) {
        const uint32_t dimension = dimension_base + e;
        k_scratch[output + e] = active
            ? __float2bfloat16(kval[e] * detail::rotg4::sign_of(dimension, detail::rotg4::kSaltKQ))
            : __float2bfloat16(0.0f);
        v_scratch[output + e] = active
            ? __float2bfloat16(vval[e] * detail::rotg4::sign_of(dimension, detail::rotg4::kSaltVO))
            : __float2bfloat16(0.0f);
    }
}

__global__ __launch_bounds__(32)
void attention_paged_prefill_rotg4_unpack_compact_d128(
    const PagedAttentionCommonArgs a,
    const uint8_t* k_code_pool,
    const uint8_t* v_code_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat rotg4_format,
    const uint32_t* selected_pages,
    const uint32_t* d_selected_count,
    uint32_t batch_base_page,
    bf16* k_scratch,
    bf16* v_scratch,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    constexpr uint32_t kDim = 128u;
    constexpr uint32_t kElems = kDim / 32u;
    const uint32_t total_selected = *d_selected_count;
    if (batch_base_page >= total_selected) return;

    const uint32_t lane = threadIdx.x;
    const uint32_t token = blockIdx.x / a.kv_heads;
    const uint32_t kv_head = blockIdx.x % a.kv_heads;
    const uint32_t local_page_idx = token / kPageTokens;
    const uint32_t page_offset = token % kPageTokens;
    const uint32_t compact_idx = batch_base_page + local_page_idx;

    const uint32_t slot = a.row_sequence_slots[0];
    const uint32_t visible = a.row_positions[a.rows - 1u] + 1u;
    bool active = compact_idx < total_selected && slot < a.max_sequences;
    uint32_t logical_page = 0u;
    uint32_t position = 0u;
    uint32_t page = 0u;
    if (active) {
        logical_page = selected_pages[compact_idx];
        position = logical_page * kPageTokens + page_offset;
        if (position >= visible || logical_page >= a.block_table_stride) {
            active = false;
        } else {
            page = a.block_tables[static_cast<size_t>(slot) * a.block_table_stride + logical_page];
            active = page < a.num_pages;
        }
    }

    const uint32_t dimension_base = lane * kElems;
    float kval[kElems]{};
    float vval[kElems]{};
    if (active) {
        const uint32_t sid =
            (rotg4_format.sink_tokens > 0u && position < rotg4_format.sink_tokens &&
             page_sink_ids != nullptr && sink_slots > 0u &&
             page_offset < sink_slot_tokens)
                ? page_sink_ids[page]
                : 0xFFFFFFFFu;
        if (sid < sink_slots && k_sink_pool != nullptr && v_sink_pool != nullptr) {
            const uint64_t sink_elems_tok = static_cast<uint64_t>(a.kv_heads) * kDim;
            const uint64_t sink_elems_slot =
                static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
            const uint64_t sink_elems_layer =
                static_cast<uint64_t>(sink_slots) * sink_elems_slot;
            const uint64_t soff =
                static_cast<uint64_t>(a.layer) * sink_elems_layer +
                static_cast<uint64_t>(sid) * sink_elems_slot +
                static_cast<uint64_t>(page_offset) * sink_elems_tok +
                static_cast<uint64_t>(kv_head) * kDim + dimension_base;
            #pragma unroll
            for (uint32_t e = 0u; e < kElems; ++e) {
                kval[e] = __half2float(__ushort_as_half(k_sink_pool[soff + e]));
                vval[e] = __half2float(__ushort_as_half(v_sink_pool[soff + e]));
            }
        } else {
            const uint32_t k_slot_bytes = rotg4_k_slot_bytes(rotg4_format, kDim);
            const uint32_t v_slot_bytes = rotg4_v_slot_bytes(rotg4_format, kDim);
            const uint32_t vram_pages =
                vram_num_pages != 0u ? vram_num_pages : a.num_pages;
            const bool is_host = (k_host_pool != nullptr && v_host_pool != nullptr &&
                                  page >= vram_pages);
            const uint32_t local_page = is_host ? (page - vram_pages) : page;
            const uint32_t stride_pages = is_host ? host_num_pages : vram_pages;
            const uint64_t vectors_per_layer =
                static_cast<uint64_t>(stride_pages) * kPageTokens * a.kv_heads;
            const uint64_t vector =
                static_cast<uint64_t>(a.layer) * vectors_per_layer +
                (static_cast<uint64_t>(local_page) * kPageTokens + page_offset) * a.kv_heads +
                kv_head;
            detail::rotg4::decode_rotg4_128_rot4(
                (is_host ? k_host_pool : k_code_pool) + vector * k_slot_bytes,
                rotg4_format.k_bits, lane, kval);
            detail::rotg4::decode_rotg4_128_rot4(
                (is_host ? v_host_pool : v_code_pool) + vector * v_slot_bytes,
                rotg4_format.v_bits, lane, vval);
        }
        detail::rotg4::wht128_warp(kval, lane);
        detail::rotg4::wht128_warp(vval, lane);
    }

    const size_t output =
        (static_cast<size_t>(token) * a.kv_heads + kv_head) * kDim + dimension_base;
    #pragma unroll
    for (uint32_t e = 0u; e < kElems; ++e) {
        const uint32_t dimension = dimension_base + e;
        k_scratch[output + e] = active
            ? __float2bfloat16(kval[e] * detail::rotg4::sign_of(dimension, detail::rotg4::kSaltKQ))
            : __float2bfloat16(0.0f);
        v_scratch[output + e] = active
            ? __float2bfloat16(vval[e] * detail::rotg4::sign_of(dimension, detail::rotg4::kSaltVO))
            : __float2bfloat16(0.0f);
    }
}

template <uint32_t kMode>
__global__ __launch_bounds__(128u, 2)
void attention_paged_prefill_d128_fast_compact(
    const PagedAttentionCommonArgs a,
    const bf16* k_pool,
    const bf16* v_pool,
    void* out_base,
    const uint32_t* selected_pages,
    const uint32_t* d_selected_count,
    const uint32_t* tile_compact_bits,
    uint32_t tile_compact_words,
    uint32_t batch_base_page,
    float* state_max,
    float* state_sum) {
    static_assert(kMode == 0u || kMode == 3u);
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kTileRows = 64u;
    constexpr uint32_t kKsPerWarp = 8u;
    constexpr uint32_t kOFrags = 8u;
    constexpr uint32_t kBatchPages = kRotG4PrefillKvBlockTokens / kPageTokens;
    constexpr uint32_t kPitchK = PrefillFastSharedD128<false>::kPitchK;
    constexpr uint32_t kPitchV = PrefillFastSharedD128<false>::kPitchV;
    constexpr uint32_t kPitchP = PrefillFastSharedD128<false>::kPitchP;
    constexpr float kLog2E = 1.4426950408889634074f;

    const uint32_t total_selected = *d_selected_count;
    if (total_selected == 0u || batch_base_page >= total_selected) return;

    const uint32_t q_heads = a.q_heads;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const float scale_log2 = a.scale * kLog2E;

    const uint32_t tile_x = (gridDim.x - 1u) - blockIdx.x;
    const uint32_t row0 = tile_x * kTileRows;
    if (row0 >= a.rows) return;

    const uint32_t rows = min(a.rows - row0, kTileRows);
    const uint32_t slot = a.row_sequence_slots[row0];
    if (slot >= a.max_sequences) return;
    const uint32_t visible_max = a.row_positions[row0 + rows - 1u] + 1u;
    const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * a.page_tokens;
    if (static_cast<uint64_t>(visible_max) > cap) return;

    const uint32_t page_count = (kMode == 3u)
        ? min(total_selected - batch_base_page, kBatchPages)
        : total_selected;
    if (page_count == 0u) return;

    const uint32_t* block_table =
        a.block_tables + static_cast<size_t>(slot) * a.block_table_stride;
    const uint32_t* tile_bits =
        tile_compact_bits != nullptr
            ? (tile_compact_bits + static_cast<size_t>(tile_x) * tile_compact_words)
            : nullptr;

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t hi = lane >> 4u;
    const uint32_t lo = lane & 15u;
    const uint32_t q_head = blockIdx.y;
    const uint32_t kv_head = q_head / q_per_kv;

    __shared__ PrefillFastSharedD128<false> s;

    if (tid < kTileRows) {
        s.vis[tid] = (tid < rows) ? (a.row_positions[row0 + tid] + 1u) : 0u;
        if constexpr (kMode == 3u) {
            if (batch_base_page > 0u && tid < rows) {
                const size_t state = static_cast<size_t>(row0 + tid) * q_heads + q_head;
                s.row_m[tid] = state_max[state];
                s.row_l[tid] = state_sum[state];
            } else {
                s.row_m[tid] = -FLT_MAX;
                s.row_l[tid] = 0.0f;
            }
        } else {
            s.row_m[tid] = -FLT_MAX;
            s.row_l[tid] = 0.0f;
        }
    }
    detail::lds_barrier();

    const uint32_t r_base = warp * 16u + 8u * hi;

    wf8_t oacc[kOFrags];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
        oacc[nt] = wf8_t{};
    }
    if constexpr (kMode == 3u) {
        if (batch_base_page > 0u) {
            if (a.output_dtype == PagedAttentionOutputDType::F32) {
                const float* out_f32 = reinterpret_cast<const float*>(out_base);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t dim = nt * 16u + lo;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t r = r_base + e;
                        if (r < rows) {
                            const size_t o = static_cast<size_t>(row0 + r) * a.output_row_stride +
                                static_cast<size_t>(q_head) * kHeadDim + dim;
                            oacc[nt][e] = out_f32[o];
                        }
                    }
                }
            } else {
                const bf16* out_bf16 = reinterpret_cast<const bf16*>(out_base);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t dim = nt * 16u + lo;
                    #pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const uint32_t r = r_base + e;
                        if (r < rows) {
                            const size_t o = static_cast<size_t>(row0 + r) * a.output_row_stride +
                                static_cast<size_t>(q_head) * kHeadDim + dim;
                            oacc[nt][e] = __bfloat162float(out_bf16[o]);
                        }
                    }
                }
            }
        }
    }

    const uint32_t q_local_row = warp * 16u + lo;
    const uint32_t q_row_clamped = q_local_row < rows ? row0 + q_local_row : row0;
    const unsigned short* q_row_ptr = reinterpret_cast<const unsigned short*>(a.q)
        + static_cast<size_t>(q_row_clamped) * a.q_row_stride
        + static_cast<size_t>(q_head) * kHeadDim
        + 4u * hi;

    wbf8_t q_frag[kKsPerWarp];
    #pragma unroll
    for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
        const unsigned short* p = q_row_ptr + ks * 16u;
        q_frag[ks] = pack_frag(
            *reinterpret_cast<const uint2*>(p),
            *reinterpret_cast<const uint2*>(p + 8u));
    }

    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const uint64_t head_off = static_cast<uint64_t>(kv_head) * kHeadDim;
    bool invalid = false;

    for (uint32_t page_index = 0u; page_index < page_count; page_index += 2u) {
        const bool has_p1 = (page_index + 1u) < page_count;
        const uint32_t c0 = batch_base_page + page_index;
        const uint32_t c1 = c0 + 1u;
        const bool sel0 = tile_bits == nullptr ||
            (((tile_bits[c0 >> 5u] >> (c0 & 31u)) & 1u) != 0u);
        const bool sel1 = has_p1 && (tile_bits == nullptr ||
            (((tile_bits[c1 >> 5u] >> (c1 & 31u)) & 1u) != 0u));
        if (!sel0 && !sel1) continue;

        const uint32_t lp0 = selected_pages[c0];
        const uint32_t lp1 = has_p1 ? selected_pages[c1] : lp0;
        const uint32_t page_start0 = lp0 * kPageTokens;
        const uint32_t page_start1 = lp1 * kPageTokens;

        uint32_t page0 = page_index;
        uint32_t page1 = page_index + 1u;
        if constexpr (kMode == 0u) {
            if (sel0) {
                if (lp0 >= a.block_table_stride) { invalid = true; break; }
                page0 = block_table[lp0];
                if (page0 >= a.num_pages) { invalid = true; break; }
            }
            if (sel1) {
                if (lp1 >= a.block_table_stride) { invalid = true; break; }
                page1 = block_table[lp1];
                if (page1 >= a.num_pages) { invalid = true; break; }
            }
        }

        const uint32_t tok0 = (sel0 && page_start0 < visible_max)
            ? min(visible_max - page_start0, kPageTokens)
            : 0u;
        const uint32_t tok1 = (sel1 && page_start1 < visible_max)
            ? min(visible_max - page_start1, kPageTokens)
            : 0u;
        if (tok0 == 0u && tok1 == 0u) continue;

        const uint64_t pbase0 = kMode == 3u
            ? static_cast<uint64_t>(page_index) * kPageTokens * a.elems_per_token
            : layer_base + static_cast<uint64_t>(page0) * a.elems_per_page;
        const uint64_t pbase1 = kMode == 3u
            ? static_cast<uint64_t>(page_index + 1u) * kPageTokens * a.elems_per_token
            : layer_base + static_cast<uint64_t>(page1) * a.elems_per_page;

        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx = step * 128u + tid;
            const uint32_t tok = idx >> 4u;
            const uint32_t c = idx & 15u;
            const bool p1 = tok >= 16u;
            const uint32_t t = tok & 15u;
            const uint32_t lim = p1 ? tok1 : tok0;
            uint4 kv = make_uint4(0u, 0u, 0u, 0u);
            uint4 vv = make_uint4(0u, 0u, 0u, 0u);
            if (t < lim) {
                const uint64_t pb = p1 ? pbase1 : pbase0;
                const size_t off = static_cast<size_t>(t) * a.elems_per_token + c * 8u;
                kv = *reinterpret_cast<const uint4*>(k_pool + pb + head_off + off);
                vv = *reinterpret_cast<const uint4*>(v_pool + pb + head_off + off);
            }
            *reinterpret_cast<uint4*>(&s.k_page[tok][c * 8u]) = kv;
            const uint32_t d0 = c * 8u;
            s.v_page[d0 + 0u][tok] = static_cast<unsigned short>(vv.x & 0xFFFFu);
            s.v_page[d0 + 1u][tok] = static_cast<unsigned short>(vv.x >> 16u);
            s.v_page[d0 + 2u][tok] = static_cast<unsigned short>(vv.y & 0xFFFFu);
            s.v_page[d0 + 3u][tok] = static_cast<unsigned short>(vv.y >> 16u);
            s.v_page[d0 + 4u][tok] = static_cast<unsigned short>(vv.z & 0xFFFFu);
            s.v_page[d0 + 5u][tok] = static_cast<unsigned short>(vv.z >> 16u);
            s.v_page[d0 + 6u][tok] = static_cast<unsigned short>(vv.w & 0xFFFFu);
            s.v_page[d0 + 7u][tok] = static_cast<unsigned short>(vv.w >> 16u);
            asm volatile("");
        }
        detail::lds_barrier();

        wf8_t sc0 = wf8_t{};
        wf8_t sc1 = wf8_t{};
        #pragma unroll
        for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
            const wbf8_t fk0 = frag_nk(&s.k_page[0][0], kPitchK, 0u, ks * 16u, lane);
            const wbf8_t fk1 = frag_nk(&s.k_page[16][0], kPitchK, 0u, ks * 16u, lane);
            sc0 = wmma_bf16(q_frag[ks], fk0, sc0);
            sc1 = wmma_bf16(q_frag[ks], fk1, sc1);
            if ((ks & 1u) == 1u) asm volatile("");
        }

        const uint32_t t_a = page_start0 + lo;
        const uint32_t t_b = page_start1 + lo;

        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = r_base + e;
            const uint32_t visr = s.vis[r];
            const bool ok0 = sel0 && (t_a < visr);
            const bool ok1 = sel1 && (t_b < visr);
            const float f0 = ok0 ? (sc0[e] * scale_log2) : -FLT_MAX;
            const float f1 = ok1 ? (sc1[e] * scale_log2) : -FLT_MAX;
            float pmax = fmaxf(f0, f1);
            pmax = fmaxf(pmax, lane_xor1_f(pmax));
            pmax = fmaxf(pmax, lane_xor2_f(pmax));
            pmax = fmaxf(pmax, lane_xor4_f(pmax));
            pmax = fmaxf(pmax, lane_xor8_f(pmax));
            const float m_old = s.row_m[r];
            const float m_new = fmaxf(m_old, pmax);
            const float al = (m_old == m_new) ? 1.0f : fast_exp2(m_old - m_new);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) oacc[nt][e] *= al;
            const float p0v = ok0 ? fast_exp2(f0 - m_new) : 0.0f;
            const float p1v = ok1 ? fast_exp2(f1 - m_new) : 0.0f;
            float psum = p0v + p1v;
            psum += lane_xor1_f(psum);
            psum += lane_xor2_f(psum);
            psum += lane_xor4_f(psum);
            psum += lane_xor8_f(psum);
            if (lo == 0u) {
                s.row_m[r] = m_new;
                s.row_l[r] = s.row_l[r] * al + psum;
            }
            const unsigned short p0hi = f2bf(p0v);
            const unsigned short p0lo = f2bf(p0v - __bfloat162float(__ushort_as_bfloat16(p0hi)));
            const unsigned short p1hi = f2bf(p1v);
            const unsigned short p1lo = f2bf(p1v - __bfloat162float(__ushort_as_bfloat16(p1hi)));
            const uint32_t rl = 8u * hi + e;
            s.p_tile[warp][rl][lo] = p0hi;
            s.p_tile_lo[warp][rl][lo] = p0lo;
            s.p_tile[warp][rl][16u + lo] = p1hi;
            s.p_tile_lo[warp][rl][16u + lo] = p1lo;
        }
        asm volatile("s_wait_dscnt 0" ::: "memory");

        {
            const wbf8_t fa0 = frag_nk(&s.p_tile[warp][0][0], kPitchP, 0u, 0u, lane);
            const wbf8_t fa0_lo = frag_nk(&s.p_tile_lo[warp][0][0], kPitchP, 0u, 0u, lane);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                const wbf8_t fb0 = frag_nk(&s.v_page[0][0], kPitchV, nt * 16u, 0u, lane);
                oacc[nt] = wmma_bf16(fa0, fb0, oacc[nt]);
                oacc[nt] = wmma_bf16(fa0_lo, fb0, oacc[nt]);
                if ((nt & 1u) == 1u) asm volatile("");
            }
        }
        {
            const wbf8_t fa1 = frag_nk(&s.p_tile[warp][0][0], kPitchP, 0u, 16u, lane);
            const wbf8_t fa1_lo = frag_nk(&s.p_tile_lo[warp][0][0], kPitchP, 0u, 16u, lane);
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                const wbf8_t fb1 = frag_nk(&s.v_page[0][0], kPitchV, nt * 16u, 16u, lane);
                oacc[nt] = wmma_bf16(fa1, fb1, oacc[nt]);
                oacc[nt] = wmma_bf16(fa1_lo, fb1, oacc[nt]);
                if ((nt & 1u) == 1u) asm volatile("");
            }
        }
        detail::lds_barrier();
    }

    if (invalid) return;

    const bool final_block = (kMode != 3u) || (batch_base_page + kBatchPages >= total_selected);
    if constexpr (kMode == 3u) {
        if (!final_block && tid < kTileRows && tid < rows) {
            const size_t state = static_cast<size_t>(row0 + tid) * q_heads + q_head;
            state_max[state] = s.row_m[tid];
            state_sum[state] = s.row_l[tid];
        }
    }

    float inv_l[8];
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const float l = s.row_l[r_base + e];
        inv_l[e] = final_block ? (l > 0.0f ? (1.0f / l) : 0.0f) : 1.0f;
    }

    #pragma unroll
    for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
        const uint32_t dim = nt * 16u + lo;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = r_base + e;
            if (r < rows && (!final_block || inv_l[e] > 0.0f)) {
                const float v = oacc[nt][e] * inv_l[e];
                const size_t o = static_cast<size_t>(row0 + r) * a.output_row_stride
                    + static_cast<size_t>(q_head) * kHeadDim + dim;
                if (a.output_dtype == PagedAttentionOutputDType::F32)
                    reinterpret_cast<float*>(out_base)[o] = v;
                else
                    reinterpret_cast<bf16*>(out_base)[o] = __float2bfloat16(v);
            }
        }
    }
}

} }  // namespace v_prefill_rotg4

extern "C" __global__ __launch_bounds__(kPagedAttentionPrefillBlock)
void shelf_attention_paged_prefill_bf16(
    ::shelf::kernel::PagedAttentionBf16Args args) {
    using namespace v_prefill_bf16;
    attention_paged_prefill_bf16_body<0u, 256u, 32u>(
        args.common, reinterpret_cast<const bf16*>(args.k_pool),
        reinterpret_cast<const bf16*>(args.v_pool),
        nullptr, nullptr, nullptr, nullptr, 0u,
        nullptr, nullptr, nullptr, 0u, 0u, {},
        args.common.output, 0u, nullptr, nullptr);
}

hipError_t launch_attention_paged_prefill_bf16(
    const PagedAttentionCommonArgs& common,
    const bf16_t* k_pool,
    const bf16_t* v_pool,
    hipStream_t stream) {
    using namespace v_prefill_bf16;
    if (common.rows == 0u || (common.head_dim != 256u && common.head_dim != 128u))
        return hipErrorInvalidValue;
    if (common.page_tokens != kPageTokens) return hipErrorInvalidValue;
    if (common.q_heads == 0u || common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u)
        return hipErrorInvalidValue;
    if (common.block_table_stride == 0u || common.num_pages == 0u) return hipErrorInvalidValue;
    if (common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr)
        return hipErrorInvalidValue;
    const auto launch = [&]<uint32_t HeadDim, uint32_t TileRows>() {
        const uint32_t tiles = (common.rows - 1u) / TileRows + 1u;
        attention_paged_prefill_bf16_impl<0u, HeadDim, TileRows>
            <<<dim3(tiles, common.q_heads), kThreads, 0, stream>>>(
                common, reinterpret_cast<const bf16*>(k_pool), reinterpret_cast<const bf16*>(v_pool),
                nullptr, nullptr, nullptr, nullptr, 0u,
                nullptr, nullptr, nullptr, 0u, 0u, {}, common.output);
    };
    if (common.head_dim == 256u) {
        const uint32_t tiles = (common.rows + 63u) / 64u;
        if (common.block_mask == nullptr) {
            attention_paged_prefill_bf16_hd256_fast<0u, false>
                <<<dim3(tiles, common.q_heads), kThreads, 0, stream>>>(
                    common, reinterpret_cast<const bf16*>(k_pool),
                    reinterpret_cast<const bf16*>(v_pool), common.output,
                    0u, nullptr, nullptr);
        } else {
            attention_paged_prefill_bf16_hd256_fast<0u, true>
                <<<dim3(tiles, common.q_heads), kThreads, 0, stream>>>(
                    common, reinterpret_cast<const bf16*>(k_pool),
                    reinterpret_cast<const bf16*>(v_pool), common.output,
                    0u, nullptr, nullptr);
        }
    } else if (try_launch_d128_gqa_f16<0u>(
                   common, reinterpret_cast<const bf16*>(k_pool),
                   reinterpret_cast<const bf16*>(v_pool), common.output,
                   0u, nullptr, nullptr, 0u, stream)) {
    } else if (common.rows >= 64u &&
               (common.elems_per_page % 8u) == 0u &&
               (common.elems_per_layer % 8u) == 0u &&
               (common.elems_per_token % 8u) == 0u &&
               (reinterpret_cast<uintptr_t>(k_pool) & 15u) == 0u &&
               (reinterpret_cast<uintptr_t>(v_pool) & 15u) == 0u) {
        const uint32_t tiles = (common.rows + 63u) / 64u;
        if (common.block_mask == nullptr) {
            attention_paged_prefill_d128_fast<0u, false>
                <<<dim3(tiles, common.q_heads), 128u, 0, stream>>>(
                    common, reinterpret_cast<const bf16*>(k_pool),
                    reinterpret_cast<const bf16*>(v_pool),
                    nullptr, nullptr, nullptr, nullptr, common.output,
                    0u, nullptr, nullptr);
        } else {
            attention_paged_prefill_d128_fast<0u, true>
                <<<dim3(tiles, common.q_heads), 128u, 0, stream>>>(
                    common, reinterpret_cast<const bf16*>(k_pool),
                    reinterpret_cast<const bf16*>(v_pool),
                    nullptr, nullptr, nullptr, nullptr, common.output,
                    0u, nullptr, nullptr);
        }
    } else if (common.rows <= 128u)
        launch.operator()<128u, 32u>();
    else
        launch.operator()<128u, 64u>();
    return hipGetLastError();
}

hipError_t launch_attention_paged_prefill_rotg4(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    hipStream_t stream,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    using namespace v_prefill_rotg4;
    if (common.rows == 0u || !rotg4_head_dim_supported(common.head_dim) ||
        common.page_tokens != kPageTokens || common.q_heads == 0u ||
        common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u ||
        common.block_table_stride == 0u || common.num_pages == 0u ||
        common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        !rotg4_format_valid(format))
        return hipErrorInvalidValue;
    const uint32_t tiles = (common.rows + kTileRows - 1u) / kTileRows;
    if (common.head_dim == 128u) {
        attention_paged_prefill_bf16_impl<2u, 128u, 32u>
            <<<dim3(tiles, common.q_heads), kThreads, 0, stream>>>(
                common, nullptr, nullptr, k_pool, v_pool, nullptr, nullptr, 0u,
                k_sink_pool, v_sink_pool, page_sink_ids, sink_slots,
                sink_slot_tokens, format, common.output, 0u, nullptr, nullptr,
                k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
        return hipGetLastError();
    }
    attention_paged_prefill_bf16_impl<2u, 256u, 32u>
        <<<dim3(tiles, common.q_heads), kThreads, 0, stream>>>(
            common, nullptr, nullptr, k_pool, v_pool, nullptr, nullptr, 0u,
            k_sink_pool, v_sink_pool, page_sink_ids, sink_slots,
            sink_slot_tokens, format, common.output, 0u, nullptr, nullptr,
            k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
    return hipGetLastError();
}

hipError_t launch_attention_paged_prefill_rotg4_splitkv(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    void* scratch,
    uint64_t scratch_bytes,
    uint32_t max_visible_tokens,
    hipStream_t stream,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages,
    uint32_t min_visible_tokens) {
    if (common.rows == 0u || !rotg4_head_dim_supported(common.head_dim) ||
        common.page_tokens != v_prefill_bf16::kPageTokens ||
        common.q_heads == 0u || common.kv_heads == 0u ||
        common.q_heads % common.kv_heads != 0u ||
        common.block_table_stride == 0u || common.num_pages == 0u ||
        common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        scratch == nullptr || max_visible_tokens == 0u ||
        max_visible_tokens > static_cast<uint64_t>(common.block_table_stride) * common.page_tokens ||
        max_visible_tokens > UINT32_MAX - (kRotG4PrefillKvBlockTokens - 1u) ||
        common.kv_heads > UINT32_MAX / kRotG4PrefillKvBlockTokens ||
        !rotg4_format_valid(format))
        return hipErrorInvalidValue;
    const uint64_t required = rotg4_prefill_splitkv_scratch_bytes(
        common.rows, common.q_heads, common.kv_heads, common.head_dim);
    if (scratch_bytes < required) return hipErrorOutOfMemory;

    const uint64_t decoded_elems =
        static_cast<uint64_t>(kRotG4PrefillKvBlockTokens) *
        common.kv_heads * common.head_dim;
    auto* k_scratch = reinterpret_cast<v_prefill_bf16::bf16*>(scratch);
    auto* v_scratch = k_scratch + decoded_elems;
    auto* state_max = reinterpret_cast<float*>(v_scratch + decoded_elems);
    auto* state_sum = state_max +
        static_cast<uint64_t>(common.rows) * common.q_heads;
    const bool masked = common.block_mask != nullptr;
    const uint32_t tiles = (common.rows + 63u) / 64u;
    const dim3 attention_grid(tiles, common.q_heads);
    const uint32_t unpack_grid =
        kRotG4PrefillKvBlockTokens * common.kv_heads;

    const uint32_t first_block_start =
        (common.sliding_window != 0u && min_visible_tokens > common.sliding_window)
            ? (((min_visible_tokens - common.sliding_window) / kRotG4PrefillKvBlockTokens) *
               kRotG4PrefillKvBlockTokens)
            : 0u;
    const uint32_t start_block =
        first_block_start < max_visible_tokens ? first_block_start : 0u;

    if (common.head_dim == 128u) {
        const bool use_fast_d128 = common.rows >= 64u;
        const uint32_t tile_rows = use_fast_d128 ? 64u : (common.rows <= 128u ? 32u : 64u);
        const uint32_t tiles128 = (common.rows + tile_rows - 1u) / tile_rows;
        const dim3 grid128(tiles128, common.q_heads);
        for (uint32_t block_start = start_block; block_start < max_visible_tokens;
             block_start += kRotG4PrefillKvBlockTokens) {
            v_prefill_rotg4::attention_paged_prefill_rotg4_unpack_block<128u>
                <<<unpack_grid, 32u, 0, stream>>>(
                    common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                    page_sink_ids, sink_slots, sink_slot_tokens, format,
                    block_start, k_scratch, v_scratch,
                    k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
            if (v_prefill_bf16::try_launch_d128_gqa_f16<3u>(
                    common, k_scratch, v_scratch, common.output, block_start,
                    state_max, state_sum, start_block, stream)) {
            } else if (use_fast_d128) {
                if (!masked) {
                    v_prefill_bf16::attention_paged_prefill_d128_fast<3u, false>
                        <<<grid128, 128u, 0, stream>>>(
                            common, k_scratch, v_scratch, nullptr, nullptr, nullptr, nullptr,
                            common.output, block_start, state_max, state_sum, start_block);
                } else {
                    v_prefill_bf16::attention_paged_prefill_d128_fast<3u, true>
                        <<<grid128, 128u, 0, stream>>>(
                            common, k_scratch, v_scratch, nullptr, nullptr, nullptr, nullptr,
                            common.output, block_start, state_max, state_sum, start_block);
                }
            } else if (tile_rows == 32u) {
                v_prefill_bf16::attention_paged_prefill_bf16_impl<3u, 128u, 32u>
                    <<<grid128, v_prefill_bf16::kThreads, 0, stream>>>(
                        common, k_scratch, v_scratch, nullptr, nullptr, nullptr, nullptr, 0u,
                        nullptr, nullptr, nullptr, 0u, 0u, {}, common.output,
                        block_start, state_max, state_sum, nullptr, nullptr, 0u, 0u,
                        nullptr, nullptr, start_block);
            } else {
                v_prefill_bf16::attention_paged_prefill_bf16_impl<3u, 128u, 64u>
                    <<<grid128, v_prefill_bf16::kThreads, 0, stream>>>(
                        common, k_scratch, v_scratch, nullptr, nullptr, nullptr, nullptr, 0u,
                        nullptr, nullptr, nullptr, 0u, 0u, {}, common.output,
                        block_start, state_max, state_sum, nullptr, nullptr, 0u, 0u,
                        nullptr, nullptr, start_block);
            }
        }
        return hipGetLastError();
    }

    for (uint32_t block_start = start_block; block_start < max_visible_tokens;
         block_start += kRotG4PrefillKvBlockTokens) {
        v_prefill_rotg4::attention_paged_prefill_rotg4_unpack_block<256u>
            <<<unpack_grid, 32u, 0, stream>>>(
                common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, format,
                block_start, k_scratch, v_scratch,
                k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
        if (!masked) {
            v_prefill_bf16::attention_paged_prefill_bf16_hd256_fast<3u, false>
                <<<attention_grid, v_prefill_bf16::kThreads, 0, stream>>>(
                    common, k_scratch, v_scratch,
                    common.output, block_start, state_max, state_sum, start_block);
        } else {
            v_prefill_bf16::attention_paged_prefill_bf16_hd256_fast<3u, true>
                <<<attention_grid, v_prefill_bf16::kThreads, 0, stream>>>(
                    common, k_scratch, v_scratch,
                    common.output, block_start, state_max, state_sum, start_block);
        }
    }
    return hipGetLastError();
}

namespace { namespace v_prefill_fp8 {

using bf16 = __hip_bfloat16;
using fp8 = ::shelf::kernel::fp8e4m3_storage_t;
using ::shelf::quantization::codec::device::e4m3_encode_u8;


using wf8_t = float __attribute__((ext_vector_type(8)));

constexpr uint32_t kWaves = 8u;
constexpr uint32_t kThreads = kWaves * 32u;
constexpr uint32_t kTileRows = 64u;
constexpr uint32_t kMTiles = kTileRows / 16u;
constexpr uint32_t kDimHalves = kWaves / kMTiles;
constexpr uint32_t kPageTokens = 16u;
constexpr uint32_t kSmaxPitch = 17u;
constexpr uint32_t kPPitch = 24u;
constexpr uint32_t kRowsPerPass = kThreads / 8u;
constexpr uint32_t kPageBitmapWords = 512u;

using i32x2_t = int __attribute__((ext_vector_type(2)));
constexpr uint32_t kVPitch = 20u;
constexpr float kE4m3Max = 448.0f;
constexpr float kPQuantMinScale = 1e-30f;

__device__ __forceinline__ i32x2_t pack_frag_fp8(uint32_t lo, uint32_t hi) {
    union { unsigned w[2]; i32x2_t f; } u;
    u.w[0] = lo; u.w[1] = hi;
    return u.f;
}

__device__ __forceinline__ i32x2_t frag_kn_fp8(
    const unsigned char* src, uint32_t pitch, uint32_t row, uint32_t kbase, uint32_t lane) {
    const unsigned char* q = src + static_cast<size_t>(row) * pitch + kbase + 4u * (lane >> 4u);
    return pack_frag_fp8(*reinterpret_cast<const uint32_t*>(q),
                         *reinterpret_cast<const uint32_t*>(q + 8u));
}

__device__ __forceinline__ wf8_t wmma_fp8(i32x2_t a, i32x2_t b, wf8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
}


__device__ __forceinline__ float bf2f(unsigned short h) {
    return __builtin_bit_cast(float, static_cast<unsigned>(h) << 16u);
}

__device__ __forceinline__ float group_max8(float x) {
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__device__ __forceinline__ float group_sum8(float x) {
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

struct PrefillHeadShared {
    float s_part[kMTiles][kDimHalves][16][kSmaxPitch];
    unsigned char p_tile[kTileRows][kPPitch];
    float p_scale[kTileRows];
    float row_max[kTileRows];
    float row_sum[kTileRows];
    float row_alpha[kTileRows];
    float q_scale[kTileRows];
};

template <uint32_t kHeadDim>
struct PrefillShared {
    alignas(8) unsigned char k_page[kPageTokens][kHeadDim + 8u];
    unsigned char v_page[kHeadDim][kVPitch];
    PrefillHeadShared heads[1];
    uint32_t vis[kTileRows];
    uint32_t rows_here;
    uint32_t visible_max;
    uint32_t page_count;
    uint32_t invalid;
    const uint32_t* block_table;
    uint32_t page_bits[kPageBitmapWords];
};

template <uint32_t kHeadDim>
struct alignas(8) PrefillPairKRow {
    unsigned char bytes[kHeadDim];
    float k_scale;
    float v_scale;
};

static_assert(sizeof(PrefillPairKRow<256u>) == 256u + 8u);
static_assert(sizeof(PrefillPairKRow<128u>) == 128u + 8u);

template <uint32_t kHeadDim>
struct PrefillPairShared {
    PrefillPairKRow<kHeadDim> k_page[kPageTokens];
    unsigned char v_page[kHeadDim][kVPitch];
    PrefillHeadShared heads[2];
    uint32_t vis[kTileRows];
    uint32_t rows_here;
    uint32_t visible_max;
    uint32_t page_count;
    uint32_t invalid;
    const uint32_t* block_table;
};

static_assert(sizeof(PrefillPairShared<256u>) <= 32u * 1024u);
static_assert(sizeof(PrefillPairShared<128u>) <= 32u * 1024u);

template <bool Pair, uint32_t kHeadDim = 256u>
__global__ __launch_bounds__(kThreads * (Pair ? 2u : 1u), 2)
void attention_paged_prefill_fp8_impl(
    const PagedAttentionCommonArgs a,
    const fp8* k_pool,
    const fp8* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    void* out_base) {
    constexpr uint32_t kDimsPerHalf = kHeadDim / kDimHalves;
    constexpr uint32_t kKsPerWarp = kDimsPerHalf / 16u;
    constexpr uint32_t kOfrags = kDimsPerHalf / 16u;
    constexpr uint32_t kChunksPerRow = kHeadDim / 8u;
    constexpr uint32_t kChunksPerPage = kPageTokens * kChunksPerRow;
    constexpr uint32_t kPitch8 = kHeadDim + 8u;
    constexpr uint32_t kElemsPerSeg = kHeadDim / 8u;

    const uint32_t q_heads = a.q_heads;
    const uint32_t kv_heads = a.kv_heads;
    const uint32_t q_per_kv = q_heads / kv_heads;
    const float scale = a.scale;

    constexpr uint32_t block_threads = kThreads * (Pair ? 2u : 1u);
    const uint32_t row0 = blockIdx.x * kTileRows;
    const uint32_t block_tid = threadIdx.x;
    const uint32_t head_in_block = Pair ? block_tid / kThreads : 0u;
    const uint32_t q_head0 = Pair ? blockIdx.y * 2u : blockIdx.y;
    const uint32_t q_head = q_head0 + head_in_block;
    const uint32_t kv_head = q_head0 / q_per_kv;

    if (row0 >= a.rows) return;

    const uint32_t tid = Pair ? block_tid % kThreads : block_tid;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const uint32_t hi = lane >> 4u;
    const uint32_t lo = lane & 15u;

    __shared__ std::conditional_t<Pair, PrefillPairShared<kHeadDim>, PrefillShared<kHeadDim>> s;
    auto& h = s.heads[head_in_block];
    const auto k_bytes = [&](uint32_t t) -> unsigned char* {
        if constexpr (Pair) return s.k_page[t].bytes;
        else return s.k_page[t];
    };

    if (block_tid == 0u) {
        uint32_t rows = a.rows - row0;
        if (rows > kTileRows) rows = kTileRows;
        s.rows_here = rows;
        s.invalid = 0u;
        const uint32_t slot = a.row_sequence_slots[row0];
        uint32_t valid = (slot < a.max_sequences) ? 1u : 0u;
        uint32_t vis_max = 0u;
        if (valid != 0u) {
            vis_max = a.row_positions[row0 + rows - 1u] + 1u;
            const uint64_t cap = static_cast<uint64_t>(a.block_table_stride) * a.page_tokens;
            if (static_cast<uint64_t>(vis_max) > cap) valid = 0u;
        }
        if (valid == 0u) s.invalid = 1u;
        s.visible_max = vis_max;
        s.page_count = (vis_max + kPageTokens - 1u) / kPageTokens;
        s.block_table = a.block_tables
            + static_cast<size_t>(valid != 0u ? slot : 0u) * a.block_table_stride;
    }
    detail::lds_barrier();
    if (s.invalid != 0u) return;

    const uint32_t rows = s.rows_here;
    const uint32_t visible_max = s.visible_max;
    const uint32_t page_count = s.page_count;
    const uint32_t* block_table = s.block_table;

    bool page_filter = false;
    if constexpr (!Pair) {
        if (a.block_mask != nullptr && page_count <= kPageBitmapWords * 32u) {
            page_filter = true;
            paged_build_page_bits(a.block_mask, a.mask_stride, a.mask_block_shift, row0,
                                  rows, visible_max, kPageTokens, page_count,
                                  kPageBitmapWords, s.page_bits);
        }
    }

    if (block_tid < kTileRows)
        s.vis[block_tid] = (block_tid < rows) ? (a.row_positions[row0 + block_tid] + 1u) : 0u;
    if (tid < kTileRows) {
        h.row_max[tid] = -FLT_MAX;
        h.row_sum[tid] = 0.0f;
        h.row_alpha[tid] = 0.0f;
    }

    const uint32_t mt = warp % kMTiles;
    const uint32_t kq = warp / kMTiles;
    const uint32_t nq = kq;

    const size_t scale_layer_base =
        static_cast<size_t>(a.layer) * a.num_pages * kPageTokens * a.kv_heads;

    {
        const uint32_t qseg = tid & 7u;
        for (uint32_t qrow = tid >> 3u; qrow < kTileRows; qrow += kRowsPerPass) {
            float local_max = 0.0f;
            if (qrow < rows) {
                const bf16* qr = reinterpret_cast<const bf16*>(a.q)
                    + static_cast<size_t>(row0 + qrow) * a.q_row_stride
                    + static_cast<size_t>(q_head) * kHeadDim;
                #pragma unroll
                for (uint32_t i = 0u; i < kElemsPerSeg; ++i) {
                    local_max = fmaxf(local_max, fabsf(__bfloat162float(qr[qseg * kElemsPerSeg + i])));
                }
            }
            local_max = fmaxf(local_max, __shfl_xor(local_max, 4, 32));
            local_max = fmaxf(local_max, __shfl_xor(local_max, 2, 32));
            local_max = fmaxf(local_max, __shfl_xor(local_max, 1, 32));
            if (qseg == 0u)
                h.q_scale[qrow] = (qrow < rows && local_max > 0.0f) ? local_max / kE4m3Max : 1.0f;
        }
    }
    detail::lds_barrier();

    i32x2_t q_frag[kKsPerWarp];
    {
        const uint32_t qrow = mt * 16u + (lane & 15u);
        const float inv_qs = 1.0f / h.q_scale[qrow];
        const uint32_t input_row = qrow < rows ? row0 + qrow : row0;
        const unsigned short* q_row = reinterpret_cast<const unsigned short*>(a.q)
            + static_cast<size_t>(input_row) * a.q_row_stride
            + static_cast<size_t>(q_head) * kHeadDim;
        #pragma unroll
        for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
            const unsigned short* p = q_row
                + (kq * kKsPerWarp + ks) * 16u + 4u * (lane >> 4u);
            const uint2 w0 = *reinterpret_cast<const uint2*>(p);
            const uint2 w1 = *reinterpret_cast<const uint2*>(p + 8);
            const unsigned short h[8] = {
                static_cast<unsigned short>(w0.x), static_cast<unsigned short>(w0.x >> 16u),
                static_cast<unsigned short>(w0.y), static_cast<unsigned short>(w0.y >> 16u),
                static_cast<unsigned short>(w1.x), static_cast<unsigned short>(w1.x >> 16u),
                static_cast<unsigned short>(w1.y), static_cast<unsigned short>(w1.y >> 16u)};
            uint32_t lo = 0u;
            uint32_t hi = 0u;
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e)
                lo |= static_cast<uint32_t>(e4m3_encode_u8(bf2f(h[e]) * inv_qs)) << (8u * e);
            #pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e)
                hi |= static_cast<uint32_t>(e4m3_encode_u8(bf2f(h[4u + e]) * inv_qs)) << (8u * e);
            q_frag[ks] = pack_frag_fp8(lo, hi);
        }
    }

    wf8_t oacc[kOfrags];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOfrags; ++nt) oacc[nt] = wf8_t{};

    const uint64_t layer_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer;
    const uint64_t head_off = static_cast<uint64_t>(kv_head) * kHeadDim;
    const uint32_t row0_vis = a.row_positions[row0] + 1u;
    const uint32_t min_pos_tile =
        (a.sliding_window != 0u && row0_vis > a.sliding_window)
            ? (row0_vis - a.sliding_window)
            : 0u;
    const uint32_t page_begin_idx = min_pos_tile / kPageTokens;

    for (uint32_t page_index = page_begin_idx; page_index < page_count; ++page_index) {
        const uint32_t page = block_table[page_index];
        if (page >= a.num_pages) {
            if constexpr (Pair) return;
            if (tid == 0u) s.invalid = 1u;
            break;
        }
        const uint32_t page_start = page_index * kPageTokens;
        uint32_t tokens_here = visible_max - page_start;
        if (tokens_here > kPageTokens) tokens_here = kPageTokens;
        if constexpr (!Pair) {
            if (page_filter && !paged_page_selected(s.page_bits, page_index)) continue;
        }
        const uint64_t page_base = layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const size_t scale_page_base =
            scale_layer_base + static_cast<size_t>(page) * kPageTokens * a.kv_heads;
        const fp8* k_src = k_pool + page_base + head_off;
        const fp8* v_src = v_pool + page_base + head_off;
        if constexpr (Pair) {
            if (block_tid < kPageTokens) {
                const size_t idx = scale_page_base + static_cast<size_t>(block_tid) * kv_heads + kv_head;
                s.k_page[block_tid].k_scale = k_scale_pool[idx];
                s.k_page[block_tid].v_scale = v_scale_pool[idx];
            }
        }
        auto store_chunk = [&](uint32_t t, uint32_t c) {
            const size_t off = static_cast<size_t>(t) * a.elems_per_token + c * 8u;
            const uint2 pk = *reinterpret_cast<const uint2*>(k_src + off);
            const uint2 pv = *reinterpret_cast<const uint2*>(v_src + off);
            *reinterpret_cast<uint2*>(k_bytes(t) + c * 8u) = pk;
            const unsigned char* vbytes = reinterpret_cast<const unsigned char*>(&pv);
            #pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j)
                s.v_page[c * 8u + j][t] = vbytes[j];
        };
        if (page_index + 1u < page_count) {
            for (uint32_t i = block_tid; i < kChunksPerPage; i += block_threads)
                store_chunk(i / kChunksPerRow, i % kChunksPerRow);
        } else {
            for (uint32_t i = block_tid; i < kChunksPerPage; i += block_threads) {
                const uint32_t t = i / kChunksPerRow;
                const uint32_t c = i % kChunksPerRow;
                if (t < tokens_here) {
                    store_chunk(t, c);
                } else {
                    *reinterpret_cast<uint2*>(k_bytes(t) + c * 8u) = make_uint2(0u, 0u);
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        s.v_page[c * 8u + j][t] = 0u;
                }
            }
        }
        detail::lds_barrier();

        {
            wf8_t c = wf8_t{};
            #pragma unroll
            for (uint32_t ks = 0u; ks < kKsPerWarp; ++ks) {
                const uint32_t k0 = (kq * kKsPerWarp + ks) * 16u;
                const i32x2_t fb = frag_kn_fp8(k_bytes(lane & 15u), kPitch8, 0u, k0, lane);
                c = wmma_fp8(q_frag[ks], fb, c);
            }
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e)
                h.s_part[mt][kq][8u * hi + e][lo] = c[e];
        }
        detail::lds_barrier();

        {
            const uint32_t tg = tid & 7u;
            const uint32_t ta = tg;
            const uint32_t tb = tg + 8u;
            for (uint32_t r = tid >> 3u; r < kTileRows; r += kRowsPerPass) {
                const uint32_t pmt = r >> 4u;
                const uint32_t rr = r & 15u;
                float sa = h.s_part[pmt][0][rr][ta];
                float sb = h.s_part[pmt][0][rr][tb];
                #pragma unroll
                for (uint32_t kh = 1u; kh < kDimHalves; ++kh) {
                    sa += h.s_part[pmt][kh][rr][ta];
                    sb += h.s_part[pmt][kh][rr][tb];
                }
                const uint32_t visr = s.vis[r];
                const uint32_t min_pos_r =
                    (a.sliding_window != 0u && visr > a.sliding_window)
                        ? (visr - a.sliding_window)
                        : 0u;
                const uint32_t mask_row = row0 + r;
                const bool va = (page_start + ta) < visr && (page_start + ta) >= min_pos_r && (Pair ||
                    paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                        a.mask_block_shift, mask_row, page_start + ta));
                const bool vb = (page_start + tb) < visr && (page_start + tb) >= min_pos_r && (Pair ||
                    paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                        a.mask_block_shift, mask_row, page_start + tb));
                const size_t sa_idx = scale_page_base + static_cast<size_t>(ta) * a.kv_heads + kv_head;
                const size_t sb_idx = scale_page_base + static_cast<size_t>(tb) * a.kv_heads + kv_head;
                const float qsc = h.q_scale[r];
                auto k_scale = [&](uint32_t t, size_t idx) {
                    if constexpr (Pair) return s.k_page[t].k_scale;
                    else return k_scale_pool[idx];
                };
                auto v_scale = [&](uint32_t t, size_t idx) {
                    if constexpr (Pair) return s.k_page[t].v_scale;
                    else return v_scale_pool[idx];
                };
                sa = va ? sa * qsc * scale * k_scale(ta, sa_idx) : -FLT_MAX;
                sb = vb ? sb * qsc * scale * k_scale(tb, sb_idx) : -FLT_MAX;
                const float pmax = group_max8(fmaxf(sa, sb));
                const float m_old = h.row_max[r];
                const float m_new = fmaxf(m_old, pmax);
                const float alpha = __expf(m_old - m_new);
                const float pa = va ? __expf(sa - m_new) : 0.0f;
                const float pb = vb ? __expf(sb - m_new) : 0.0f;
                const float psum = group_sum8(pa + pb);
                const float pva = pa * v_scale(ta, sa_idx);
                const float pvb = pb * v_scale(tb, sb_idx);
                const float pmax_v = group_max8(fmaxf(pva, pvb));
                const bool p_live = pmax_v > kPQuantMinScale;
                const float inv_pv = p_live ? 1.0f / pmax_v : 0.0f;
                h.p_tile[r][ta] = e4m3_encode_u8(pva * inv_pv);
                h.p_tile[r][tb] = e4m3_encode_u8(pvb * inv_pv);
                if (tg == 0u) {
                    h.p_scale[r] = p_live ? pmax_v : 0.0f;
                    h.row_max[r] = m_new;
                    h.row_sum[r] = h.row_sum[r] * alpha + psum;
                    h.row_alpha[r] = alpha;
                }
            }
        }
        detail::lds_barrier();

        {
            const i32x2_t fa = frag_kn_fp8(&h.p_tile[0][0], kPPitch,
                                          mt * 16u + (lane & 15u), 0u, lane);
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float al = h.row_alpha[mt * 16u + 8u * hi + e];
                #pragma unroll
                for (uint32_t nt = 0u; nt < kOfrags; ++nt) oacc[nt][e] *= al;
            }
            #pragma unroll
            for (uint32_t nt = 0u; nt < kOfrags; ++nt) {
                const i32x2_t fb = frag_kn_fp8(&s.v_page[0][0], kVPitch,
                                              nq * kDimsPerHalf + nt * 16u + (lane & 15u), 0u, lane);
                const wf8_t c = wmma_fp8(fa, fb, wf8_t{});
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e)
                    oacc[nt][e] += c[e] * h.p_scale[mt * 16u + 8u * hi + e];
            }
        }
        detail::lds_barrier();
    }

    if (s.invalid != 0u) return;

    if (tid < kTileRows && tid < rows)
        h.row_sum[tid] = h.row_sum[tid] > 0.0f ? 1.0f / h.row_sum[tid] : 0.0f;
    detail::lds_barrier();

    const uint32_t r_base = mt * 16u + 8u * hi;
    #pragma unroll
    for (uint32_t nt = 0u; nt < kOfrags; ++nt) {
        const uint32_t dim = nq * kDimsPerHalf + nt * 16u + lo;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t r = r_base + e;
            if (r < rows && h.row_sum[r] > 0.0f) {
                const float v = oacc[nt][e] * h.row_sum[r];
                const size_t o = static_cast<size_t>(row0 + r) * a.output_row_stride
                    + static_cast<size_t>(q_head) * kHeadDim + dim;
                if (a.output_dtype == PagedAttentionOutputDType::F32) {
                    reinterpret_cast<float*>(out_base)[o] = v;
                } else {
                    reinterpret_cast<bf16*>(out_base)[o] = __float2bfloat16(v);
                }
            }
        }
    }
}

} }  // namespace v_prefill_fp8

hipError_t launch_attention_paged_prefill_fp8_e4m3(
    const PagedAttentionCommonArgs& common,
    const ::shelf::kernel::fp8e4m3_storage_t* k_pool,
    const ::shelf::kernel::fp8e4m3_storage_t* v_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    hipStream_t stream,
    uint32_t max_visible_tokens) {
    using namespace v_prefill_fp8;
    if (common.rows == 0u || (common.head_dim != 256u && common.head_dim != 128u))
        return hipErrorInvalidValue;
    if (common.page_tokens != kPageTokens) return hipErrorInvalidValue;
    if (common.q_heads == 0u || common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u)
        return hipErrorInvalidValue;
    if (common.block_table_stride == 0u || common.num_pages == 0u) return hipErrorInvalidValue;
    if (common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        k_scale_pool == nullptr || v_scale_pool == nullptr)
        return hipErrorInvalidValue;
    const uint32_t tiles = (common.rows + kTileRows - 1u) / kTileRows;
    const PagedAttentionCommonArgs a = common;
    const bool use_pair =
        max_visible_tokens >= 4096u && common.rows >= kTileRows &&
        common.block_mask == nullptr && common.tree_anc_offsets == nullptr &&
        (common.q_heads / common.kv_heads) % 2u == 0u;
    const auto launch = [&]<uint32_t HeadDim>() {
        if (use_pair) {
            attention_paged_prefill_fp8_impl<true, HeadDim>
                <<<dim3(tiles, common.q_heads / 2u), kThreads * 2u, 0, stream>>>(
                    a, k_pool, v_pool, k_scale_pool, v_scale_pool, common.output);
        } else {
            attention_paged_prefill_fp8_impl<false, HeadDim>
                <<<dim3(tiles, common.q_heads), kThreads, 0, stream>>>(
                    a, k_pool, v_pool, k_scale_pool, v_scale_pool, common.output);
        }
    };
    if (common.head_dim == 128u) {
        if ((common.elems_per_page % 8u) == 0u && (common.elems_per_layer % 8u) == 0u &&
            (common.elems_per_token % 8u) == 0u &&
            (reinterpret_cast<uintptr_t>(k_pool) & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(v_pool) & 7u) == 0u) {
            const auto launch_d128 = [&]<uint32_t TileRows>() {
                const uint32_t d128_tiles = (common.rows - 1u) / TileRows + 1u;
                v_prefill_bf16::attention_paged_prefill_bf16_impl<1u, 128u, TileRows>
                    <<<dim3(d128_tiles, common.q_heads), v_prefill_bf16::kThreads, 0, stream>>>(
                        a, nullptr, nullptr,
                        reinterpret_cast<const uint8_t*>(k_pool),
                        reinterpret_cast<const uint8_t*>(v_pool),
                        nullptr, nullptr, 0u, nullptr, nullptr, nullptr, 0u, 0u, {},
                        common.output, 0u, nullptr, nullptr, nullptr, nullptr, 0u, 0u,
                        k_scale_pool, v_scale_pool);
            };
            if (common.rows >= 64u) {
                const uint32_t d128_tiles = (common.rows + 63u) / 64u;
                if (common.block_mask == nullptr) {
                    v_prefill_bf16::attention_paged_prefill_d128_fast<1u, false>
                        <<<dim3(d128_tiles, common.q_heads), 128u, 0, stream>>>(
                            a, nullptr, nullptr,
                            reinterpret_cast<const uint8_t*>(k_pool),
                            reinterpret_cast<const uint8_t*>(v_pool),
                            k_scale_pool, v_scale_pool, common.output,
                            0u, nullptr, nullptr);
                } else {
                    v_prefill_bf16::attention_paged_prefill_d128_fast<1u, true>
                        <<<dim3(d128_tiles, common.q_heads), 128u, 0, stream>>>(
                            a, nullptr, nullptr,
                            reinterpret_cast<const uint8_t*>(k_pool),
                            reinterpret_cast<const uint8_t*>(v_pool),
                            k_scale_pool, v_scale_pool, common.output,
                            0u, nullptr, nullptr);
                }
                return hipGetLastError();
            }
            if (common.rows <= 128u)
                launch_d128.operator()<32u>();
            else
                launch_d128.operator()<64u>();
            return hipGetLastError();
        }
        launch.operator()<128u>();
    } else {
        launch.operator()<256u>();
    }
    return hipGetLastError();
}

hipError_t
launch_attention_paged_prefill_rotg4_sparse_d128(
    const PagedAttentionCommonArgs& common,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const uint16_t* k_sink_pool,
    const uint16_t* v_sink_pool,
    const uint32_t* page_sink_ids,
    uint32_t sink_slots,
    uint32_t sink_slot_tokens,
    RotG4KVCacheFormat format,
    const uint32_t* selected_pages,
    const uint32_t* d_selected_count,
    const uint32_t* tile_compact_bits,
    uint32_t tile_compact_words,
    uint32_t max_selected_pages,
    void* scratch,
    uint64_t scratch_bytes,
    hipStream_t stream,
    const uint8_t* k_host_pool,
    const uint8_t* v_host_pool,
    uint32_t vram_num_pages,
    uint32_t host_num_pages) {
    if (common.rows == 0u || common.head_dim != 128u ||
        common.page_tokens != v_prefill_bf16::kPageTokens ||
        common.q_heads == 0u || common.kv_heads == 0u ||
        common.q_heads % common.kv_heads != 0u ||
        common.block_table_stride == 0u || common.num_pages == 0u ||
        common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        selected_pages == nullptr || d_selected_count == nullptr ||
        scratch == nullptr || max_selected_pages == 0u ||
        !rotg4_format_valid(format)) {
        return hipErrorInvalidValue;
    }
    const uint64_t required = rotg4_prefill_splitkv_scratch_bytes(
        common.rows, common.q_heads, common.kv_heads, common.head_dim);
    if (scratch_bytes < required) return hipErrorOutOfMemory;

    const uint64_t decoded_elems =
        static_cast<uint64_t>(kRotG4PrefillKvBlockTokens) *
        common.kv_heads * common.head_dim;
    auto* k_scratch = reinterpret_cast<v_prefill_bf16::bf16*>(scratch);
    auto* v_scratch = k_scratch + decoded_elems;
    auto* state_max = reinterpret_cast<float*>(v_scratch + decoded_elems);
    auto* state_sum = state_max + static_cast<uint64_t>(common.rows) * common.q_heads;

    constexpr uint32_t kBatchPages = kRotG4PrefillKvBlockTokens / v_prefill_bf16::kPageTokens;
    const uint32_t tiles = (common.rows + 63u) / 64u;
    const dim3 attn_grid(tiles, common.q_heads);
    const uint32_t unpack_grid = kRotG4PrefillKvBlockTokens * common.kv_heads;

    for (uint32_t batch_base = 0u; batch_base < max_selected_pages; batch_base += kBatchPages) {
        v_prefill_rotg4::attention_paged_prefill_rotg4_unpack_compact_d128
            <<<unpack_grid, 32u, 0, stream>>>(
                common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, format,
                selected_pages, d_selected_count, batch_base,
                k_scratch, v_scratch,
                k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
        v_prefill_rotg4::attention_paged_prefill_d128_fast_compact<3u>
            <<<attn_grid, 128u, 0, stream>>>(
                common, k_scratch, v_scratch, common.output,
                selected_pages, d_selected_count,
                tile_compact_bits, tile_compact_words,
                batch_base, state_max, state_sum);
    }
    return hipGetLastError();
}

hipError_t
launch_attention_paged_prefill_bf16_sparse_d128(
    const PagedAttentionCommonArgs& common,
    const bf16_t* k_pool,
    const bf16_t* v_pool,
    const uint32_t* selected_pages,
    const uint32_t* d_selected_count,
    const uint32_t* tile_compact_bits,
    uint32_t tile_compact_words,
    hipStream_t stream) {
    if (common.rows == 0u || common.head_dim != 128u ||
        common.page_tokens != v_prefill_bf16::kPageTokens ||
        common.q_heads == 0u || common.kv_heads == 0u ||
        common.q_heads % common.kv_heads != 0u ||
        common.block_table_stride == 0u || common.num_pages == 0u ||
        common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        selected_pages == nullptr || d_selected_count == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t tiles = (common.rows + 63u) / 64u;
    const dim3 attn_grid(tiles, common.q_heads);
    v_prefill_rotg4::attention_paged_prefill_d128_fast_compact<0u>
        <<<attn_grid, 128u, 0, stream>>>(
            common,
            reinterpret_cast<const v_prefill_bf16::bf16*>(k_pool),
            reinterpret_cast<const v_prefill_bf16::bf16*>(v_pool),
            common.output,
            selected_pages, d_selected_count,
            tile_compact_bits, tile_compact_words,
            0u, nullptr, nullptr);
    return hipGetLastError();
}

}  // namespace shelf::kernel
