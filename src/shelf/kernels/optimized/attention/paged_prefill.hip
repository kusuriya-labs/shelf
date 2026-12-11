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

__device__ __forceinline__ wbf8_t pack_frag(uint2 a, uint2 b) {
    union { unsigned w[4]; wbf8_t f; } u;
    u.w[0] = a.x; u.w[1] = a.y; u.w[2] = b.x; u.w[3] = b.y;
    return u.f;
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
    uint32_t host_num_pages = 0u) {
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
        PrefillSharedKV<kHeadDim, kTileRows>>;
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
        s.row_max[tid] = kMode == 3u && kv_block_start != 0u && tid < rows
            ? state_max[state] : -FLT_MAX;
        s.row_sum[tid] = kMode == 3u && kv_block_start != 0u && tid < rows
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
            if (kv_block_start != 0u) {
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
    uint32_t vbuf_toggle = 0u;

    for (uint32_t page_index = 0u; page_index < page_count; ++page_index) {
        const uint32_t page = kMode == 3u ? page_index : block_table[page_index];
        if constexpr (kMode != 3u) {
            if (page >= a.num_pages) {
                if (tid == 0u) s.invalid = 1u;
                break;
            }
        }
        const uint32_t page_start = (kMode == 3u ? kv_block_start : 0u) +
            page_index * kPageTokens;
        uint32_t tokens_here = visible_max - page_start;
        if (tokens_here > kPageTokens) tokens_here = kPageTokens;
        if (page_filter && !paged_page_selected(s.page_bits, page_index)) continue;
        const uint64_t page_base = kMode == 3u
            ? static_cast<uint64_t>(page_index) * kPageTokens *
                  a.elems_per_token
            : layer_base + static_cast<uint64_t>(page) * a.elems_per_page;
        const bf16* k_src = kMode == 2u ? nullptr : k_pool + page_base + head_off;
        const bf16* v_src = kMode == 2u ? nullptr : v_pool + page_base + head_off;
        if constexpr (kMode != 0u) {
            (void)k_src;
            (void)v_src;
        } else {
            (void)k_code_pool; (void)v_code_pool; (void)k_scale_pool; (void)v_scale_pool;
            (void)blocks_per_head;
        }
        const uint32_t vbuf = (kMode == 0u) ? vbuf_toggle : 0u;
        vbuf_toggle ^= 1u;
        auto store_chunk = [&](uint32_t t, uint32_t c) {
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
        };
        if constexpr (kMode == 2u) {
            const uint32_t k_slot_bytes = rotg4_k_slot_bytes(rotg4_format);
            const uint32_t v_slot_bytes = rotg4_v_slot_bytes(rotg4_format);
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
            for (uint32_t token = warp; token < kPageTokens; token += kWaves) {
                const bool active = token < tokens_here;
                float kval[8]{};
                float vval[8]{};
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
                            static_cast<uint64_t>(kv_head) * kHeadDim + lane * 8u;
                        #pragma unroll
                        for (uint32_t e = 0u; e < 8u; ++e) {
                            kval[e] = __half2float(__ushort_as_half(k_sink_pool[soff + e]));
                            vval[e] = __half2float(__ushort_as_half(v_sink_pool[soff + e]));
                        }
                    } else {
                        const uint64_t vector = static_cast<uint64_t>(a.layer) * vectors_per_layer +
                            (static_cast<uint64_t>(local_page) * kPageTokens + token) * a.kv_heads +
                            kv_head;
                        const uint8_t* ks = k_base + vector * k_slot_bytes;
                        const uint8_t* vs = v_base + vector * v_slot_bytes;
                        detail::rotg4::decode_rotg4_rot8(ks, rotg4_format.k_bits, lane, kval);
                        detail::rotg4::decode_rotg4_rot8(vs, rotg4_format.v_bits, lane, vval);
                    }
                    detail::rotg4::wht32_warp(kval, lane);
                    detail::rotg4::wht32_warp(vval, lane);
                }
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t dimension = lane * 8u + e;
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
                    if constexpr (kMode != 0u)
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
                const uint32_t tok_a = page_start + ta;
                const uint32_t tok_b = page_start + tb;
                const uint32_t mask_row = row0 + r;
                const bool va = tok_a < visr &&
                    paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                        a.mask_block_shift, mask_row, tok_a);
                const bool vb = tok_b < visr &&
                    paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                        a.mask_block_shift, mask_row, tok_b);
                sa = va ? sa * scale : -FLT_MAX;
                sb = vb ? sb * scale : -FLT_MAX;
                const float pmax = group_max8(fmaxf(sa, sb));
                const float m_old = s.row_max[r];
                const float m_new = fmaxf(m_old, pmax);
                const float alpha = __expf(m_old - m_new);
                const float pa = va ? __expf(sa - m_new) : 0.0f;
                const float pb = vb ? __expf(sb - m_new) : 0.0f;
                const float psum = group_sum8(pa + pb);
                const unsigned short phi = f2bf(pa);
                const unsigned short plo =
                    f2bf(pa - __bfloat162float(__ushort_as_bfloat16(phi)));
                const unsigned short pphi = f2bf(pb);
                const unsigned short pplo =
                    f2bf(pb - __bfloat162float(__ushort_as_bfloat16(pphi)));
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
        if constexpr (kMode != 0u) detail::lds_barrier();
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
    uint32_t host_num_pages = 0u) {
    attention_paged_prefill_bf16_body<kMode, kHeadDim, kTileRows>(
        a, k_pool, v_pool, k_code_pool, v_code_pool, k_scale_pool, v_scale_pool,
        blocks_per_head, k_sink_pool, v_sink_pool, page_sink_ids, sink_slots,
        sink_slot_tokens, rotg4_format, out_base, kv_block_start, state_max,
        state_sum, k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
}

} }  // namespace v_prefill_bf16

namespace { namespace v_prefill_rotg4 {

using namespace v_prefill_bf16;
constexpr uint32_t kHeadDim = 256u;
constexpr uint32_t kTileRows = 32u;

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

    const uint32_t dimension_base = lane * 8u;
    float kval[8]{};
    float vval[8]{};
    if (active) {
        const uint32_t sid =
            (rotg4_format.sink_tokens > 0u && position < rotg4_format.sink_tokens &&
             page_sink_ids != nullptr && sink_slots > 0u &&
             page_offset < sink_slot_tokens)
                ? page_sink_ids[page]
                : 0xFFFFFFFFu;
        if (sid < sink_slots && k_sink_pool != nullptr && v_sink_pool != nullptr) {
            const uint64_t sink_elems_tok = static_cast<uint64_t>(a.kv_heads) * kHeadDim;
            const uint64_t sink_elems_slot =
                static_cast<uint64_t>(sink_slot_tokens) * sink_elems_tok;
            const uint64_t sink_elems_layer =
                static_cast<uint64_t>(sink_slots) * sink_elems_slot;
            const uint64_t soff =
                static_cast<uint64_t>(a.layer) * sink_elems_layer +
                static_cast<uint64_t>(sid) * sink_elems_slot +
                static_cast<uint64_t>(page_offset) * sink_elems_tok +
                static_cast<uint64_t>(kv_head) * kHeadDim + dimension_base;
            #pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                kval[e] = __half2float(__ushort_as_half(k_sink_pool[soff + e]));
                vval[e] = __half2float(__ushort_as_half(v_sink_pool[soff + e]));
            }
        } else {
            const uint32_t k_slot_bytes = rotg4_k_slot_bytes(rotg4_format);
            const uint32_t v_slot_bytes = rotg4_v_slot_bytes(rotg4_format);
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
            detail::rotg4::decode_rotg4_rot8(
                (is_host ? k_host_pool : k_code_pool) + vector * k_slot_bytes,
                rotg4_format.k_bits, lane, kval);
            detail::rotg4::decode_rotg4_rot8(
                (is_host ? v_host_pool : v_code_pool) + vector * v_slot_bytes,
                rotg4_format.v_bits, lane, vval);
        }
        detail::rotg4::wht32_warp(kval, lane);
        detail::rotg4::wht32_warp(vval, lane);
    }

    const size_t output =
        (static_cast<size_t>(token) * a.kv_heads + kv_head) * kHeadDim +
        dimension_base;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t dimension = dimension_base + e;
        k_scratch[output + e] = active
            ? __float2bfloat16(kval[e] * detail::rotg4::sign_of(dimension, detail::rotg4::kSaltKQ))
            : __float2bfloat16(0.0f);
        v_scratch[output + e] = active
            ? __float2bfloat16(vval[e] * detail::rotg4::sign_of(dimension, detail::rotg4::kSaltVO))
            : __float2bfloat16(0.0f);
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
    if (common.head_dim == 256u)
        launch.operator()<256u, kPagedAttentionPrefillTileRows>();
    else if (common.rows <= 128u)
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
    if (common.rows == 0u || common.head_dim != kHeadDim ||
        common.page_tokens != kPageTokens || common.q_heads == 0u ||
        common.kv_heads == 0u || common.q_heads % common.kv_heads != 0u ||
        common.block_table_stride == 0u || common.num_pages == 0u ||
        common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        !rotg4_format_valid(format))
        return hipErrorInvalidValue;
    const uint32_t tiles = (common.rows + kTileRows - 1u) / kTileRows;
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
    uint32_t host_num_pages) {
    if (common.rows == 0u || common.head_dim != v_prefill_rotg4::kHeadDim ||
        common.page_tokens != v_prefill_bf16::kPageTokens ||
        common.q_heads == 0u || common.kv_heads == 0u ||
        common.q_heads % common.kv_heads != 0u ||
        common.block_table_stride == 0u || common.num_pages == 0u ||
        common.q == nullptr || common.output == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        scratch == nullptr || max_visible_tokens == 0u ||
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
    const uint32_t tiles =
        (common.rows + v_prefill_rotg4::kTileRows - 1u) /
        v_prefill_rotg4::kTileRows;
    const dim3 attention_grid(tiles, common.q_heads);
    const uint32_t unpack_grid =
        kRotG4PrefillKvBlockTokens * common.kv_heads;

    for (uint32_t block_start = 0u; block_start < max_visible_tokens;
         block_start += kRotG4PrefillKvBlockTokens) {
        v_prefill_rotg4::attention_paged_prefill_rotg4_unpack_block
            <<<unpack_grid, 32u, 0, stream>>>(
                common, k_pool, v_pool, k_sink_pool, v_sink_pool,
                page_sink_ids, sink_slots, sink_slot_tokens, format,
                block_start, k_scratch, v_scratch,
                k_host_pool, v_host_pool, vram_num_pages, host_num_pages);
        v_prefill_bf16::attention_paged_prefill_bf16_impl<3u, 256u, 32u>
            <<<attention_grid, v_prefill_bf16::kThreads, 0, stream>>>(
                common, k_scratch, v_scratch, nullptr, nullptr, nullptr,
                nullptr, 0u, nullptr, nullptr, nullptr, 0u, 0u, {},
                common.output, block_start, state_max, state_sum);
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

    for (uint32_t page_index = 0u; page_index < page_count; ++page_index) {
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
                const uint32_t mask_row = row0 + r;
                const bool va = (page_start + ta) < visr && (Pair ||
                    paged_token_visible(a.block_mask, a.mask_stride, a.mask_blocks,
                                        a.mask_block_shift, mask_row, page_start + ta));
                const bool vb = (page_start + tb) < visr && (Pair ||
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
    if (common.head_dim == 128u)
        launch.operator()<128u>();
    else
        launch.operator()<256u>();
    return hipGetLastError();
}

}  // namespace shelf::kernel
