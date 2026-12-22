#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/models/muse_glimmer/kernels/sparse_fp8_cuboid.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>

namespace shelf::muse_glimmer {
namespace {

constexpr std::uint32_t kPageTokens = 16u;
constexpr std::uint32_t kPrefillTileRows = 64u;
constexpr std::uint32_t kHeadDim = 128u;

bool parse_env_bool(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "ON") == 0 ||
           std::strcmp(v, "on") == 0;
}

__device__ __forceinline__ float bf16_load_f32(bf16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v.data));
}

__device__ __forceinline__ bf16_t f32_store_bf16(float v) {
    return bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
}

__device__ __forceinline__ void load_unrotated_k_tok_warp(
    bool is_rotg4,
    const state::PagedKVPoolRotG4View& rkv,
    const state::PagedKVPoolBF16View& bkv,
    std::uint32_t kv_layer,
    std::uint32_t phys,
    std::uint32_t page_base,
    std::uint32_t tok,
    std::uint32_t kv_heads,
    std::uint32_t kv_head,
    std::uint32_t lane,
    float (&out)[4]) {
    const std::uint32_t d0 = lane * 4u;
    if (is_rotg4) {
        using namespace shelf::kernel::detail::rotg4;
        const std::uint32_t pos = page_base + tok;
        const std::uint32_t sid =
            (rkv.format.sink_tokens > 0u && pos < rkv.format.sink_tokens &&
             rkv.page_sink_ids != nullptr && rkv.sink_slots > 0u &&
             tok < rkv.sink_slot_tokens)
                ? rkv.page_sink_ids[phys]
                : 0xFFFFFFFFu;
        if (sid < rkv.sink_slots && rkv.k_sink_pool != nullptr) {
            const std::uint64_t sink_elems_tok = static_cast<std::uint64_t>(kv_heads) * kHeadDim;
            const std::uint64_t sink_elems_slot =
                static_cast<std::uint64_t>(rkv.sink_slot_tokens) * sink_elems_tok;
            const std::uint64_t sink_elems_layer =
                static_cast<std::uint64_t>(rkv.sink_slots) * sink_elems_slot;
            const std::uint64_t soff =
                static_cast<std::uint64_t>(kv_layer) * sink_elems_layer +
                static_cast<std::uint64_t>(sid) * sink_elems_slot +
                static_cast<std::uint64_t>(tok) * sink_elems_tok +
                static_cast<std::uint64_t>(kv_head) * kHeadDim + d0;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                out[e] = __half2float(__ushort_as_half(rkv.k_sink_pool[soff + e]));
            }
        } else {
            const std::uint32_t vram_pages = rkv.vram_num_pages != 0u ? rkv.vram_num_pages : rkv.num_pages;
            const bool is_host = (rkv.k_host_pool != nullptr && phys >= vram_pages);
            const std::uint32_t local_page = is_host ? (phys - vram_pages) : phys;
            const std::uint32_t stride_pages = is_host ? rkv.host_num_pages : vram_pages;
            const std::uint64_t vecs_per_layer =
                static_cast<std::uint64_t>(stride_pages) * kPageTokens * kv_heads;
            const std::uint64_t vec =
                static_cast<std::uint64_t>(kv_layer) * vecs_per_layer +
                (static_cast<std::uint64_t>(local_page) * kPageTokens + tok) * kv_heads + kv_head;
            const std::uint32_t kbits = rkv.format.k_bits;
            const std::uint32_t kslot = (kbits == 5u) ? 88u : 72u;
            decode_rotg4_128_rot4(
                (is_host ? rkv.k_host_pool : rkv.k_pool) + vec * kslot,
                kbits, lane, out);
        }
        wht128_warp(out, lane);
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out[e] *= sign_of(d0 + e, kSaltKQ);
        }
    } else {
        const std::uint64_t off =
            static_cast<std::uint64_t>(kv_layer) * bkv.elems_per_layer +
            static_cast<std::uint64_t>(phys) * bkv.elems_per_page +
            static_cast<std::uint64_t>(tok) * bkv.elems_per_token +
            static_cast<std::uint64_t>(kv_head) * kHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            out[e] = bf16_load_f32(bkv.k_pool[off + e]);
        }
    }
}

__global__ __launch_bounds__(32u)
void muse_cuboid_update_kernel(
    const bf16_t* k_ready,
    std::uint32_t k_row_stride,
    const std::uint32_t* row_sequence_slots,
    const std::uint32_t* row_positions,
    const std::uint32_t* block_tables,
    std::uint32_t block_table_stride,
    std::uint32_t max_sequences,
    std::uint32_t rows,
    std::uint32_t kv_heads,
    std::uint32_t kv_num_pages,
    std::uint32_t global_layer_idx,
    bool is_rotg4,
    state::PagedKVPoolRotG4View kv_rotg4,
    state::PagedKVPoolBF16View kv_bf16,
    std::uint8_t* k_min_fp8,
    std::uint8_t* k_max_fp8) {
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t kv_head = blockIdx.y;
    if (row >= rows || kv_head >= kv_heads) return;

    const std::uint32_t slot = row_sequence_slots[row];
    if (slot >= max_sequences) return;
    const std::uint32_t pos = row_positions[row];
    const std::uint32_t lp = pos / kPageTokens;
    if (lp >= block_table_stride) return;

    if (row > 0u) {
        const std::uint32_t prev_slot = row_sequence_slots[row - 1u];
        const std::uint32_t prev_lp = row_positions[row - 1u] / kPageTokens;
        if (prev_slot == slot && prev_lp == lp) return;
    }

    const std::uint32_t phys = block_tables[static_cast<std::size_t>(slot) * block_table_stride + lp];
    if (phys >= kv_num_pages) return;

    std::uint32_t end_row = row + 1u;
    while (end_row < rows && (end_row - row) < kPageTokens) {
        if (row_sequence_slots[end_row] != slot) break;
        if ((row_positions[end_row] / kPageTokens) != lp) break;
        ++end_row;
    }

    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t d0 = lane * 4u;
    const std::size_t head_idx =
        (static_cast<std::size_t>(global_layer_idx) * kv_num_pages + phys) * kv_heads + kv_head;
    const std::size_t dst_off = head_idx * kHeadDim + d0;

    float kmin[4] = {FLT_MAX, FLT_MAX, FLT_MAX, FLT_MAX};
    float kmax[4] = {-FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX};
    const std::uint32_t page_off = pos % kPageTokens;
    const std::uint32_t page_base = lp * kPageTokens;

    if (page_off > 0u) {
        for (std::uint32_t tok = 0u; tok < page_off; ++tok) {
            float kv[4];
            load_unrotated_k_tok_warp(
                is_rotg4, kv_rotg4, kv_bf16, global_layer_idx, phys,
                page_base, tok, kv_heads, kv_head, lane, kv);
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                kmin[e] = fminf(kmin[e], kv[e]);
                kmax[e] = fmaxf(kmax[e], kv[e]);
            }
        }
    }

    for (std::uint32_t r = row; r < end_row; ++r) {
        const std::size_t src_off =
            static_cast<std::size_t>(r) * k_row_stride + static_cast<std::size_t>(kv_head) * kHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            const float v = bf16_load_f32(k_ready[src_off + e]);
            kmin[e] = fminf(kmin[e], v);
            kmax[e] = fmaxf(kmax[e], v);
        }
    }

    *reinterpret_cast<std::uint32_t*>(k_min_fp8 + dst_off) =
        detail::quant_f32x4_to_fp8_e4m3_floor(kmin[0], kmin[1], kmin[2], kmin[3]);
    *reinterpret_cast<std::uint32_t*>(k_max_fp8 + dst_off) =
        detail::quant_f32x4_to_fp8_e4m3_ceil(kmax[0], kmax[1], kmax[2], kmax[3]);
}

__global__ __launch_bounds__(128u)
void muse_cuboid_prefill_qbounds_kernel(
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    std::uint32_t rows,
    std::uint32_t q_heads,
    bf16_t* tile_q_min,
    bf16_t* tile_q_max) {
    const std::uint32_t tile = blockIdx.x;
    const std::uint32_t qh = blockIdx.y;
    const std::uint32_t d = threadIdx.x;
    const std::uint32_t row0 = tile * kPrefillTileRows;
    if (row0 >= rows || qh >= q_heads || d >= kHeadDim) return;

    const std::uint32_t r_end = min(rows, row0 + kPrefillTileRows);
    float qmin = FLT_MAX;
    float qmax = -FLT_MAX;
    for (std::uint32_t r = row0; r < r_end; ++r) {
        const float v = bf16_load_f32(
            q_ready[static_cast<std::size_t>(r) * q_row_stride + static_cast<std::size_t>(qh) * kHeadDim + d]);
        qmin = fminf(qmin, v);
        qmax = fmaxf(qmax, v);
    }
    const std::size_t head_idx = static_cast<std::size_t>(tile) * q_heads + qh;
    tile_q_min[head_idx * kHeadDim + d] = f32_store_bf16(qmin);
    tile_q_max[head_idx * kHeadDim + d] = f32_store_bf16(qmax);
}

__global__ __launch_bounds__(128u)
void muse_cuboid_prefill_score_kernel(
    const bf16_t* tile_q_min,
    const bf16_t* tile_q_max,
    const std::uint8_t* k_min_fp8,
    const std::uint8_t* k_max_fp8,
    const std::uint32_t* row_sequence_slots,
    const std::uint32_t* block_tables,
    std::uint32_t block_table_stride,
    std::uint32_t max_sequences,
    std::uint32_t kv_num_pages,
    std::uint32_t global_layer_idx,
    std::uint32_t num_tiles,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t sink_pages,
    std::uint32_t far_end_page,
    std::uint32_t score_stride,
    float* tile_scores) {
    const std::uint32_t tile = blockIdx.x;
    const std::uint32_t warp = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t lp = sink_pages + blockIdx.y * 4u + warp;
    if (tile >= num_tiles || lp >= far_end_page) return;

    const std::uint32_t slot = row_sequence_slots[0];
    if (slot >= max_sequences || lp >= block_table_stride) return;
    const std::uint32_t phys = block_tables[static_cast<std::size_t>(slot) * block_table_stride + lp];
    if (phys >= kv_num_pages) {
        if (lane == 0u) tile_scores[static_cast<std::size_t>(tile) * score_stride + lp] = -FLT_MAX;
        return;
    }

    const std::uint32_t q_per_kv = q_heads / kv_heads;
    const std::uint32_t d0 = lane * 4u;
    float best_score = -FLT_MAX;

    for (std::uint32_t kvh = 0u; kvh < kv_heads; ++kvh) {
        const std::size_t k_head_idx =
            (static_cast<std::size_t>(global_layer_idx) * kv_num_pages + phys) * kv_heads + kvh;
        const std::size_t k_off = k_head_idx * kHeadDim + d0;
        const std::uint32_t kmin_p = *reinterpret_cast<const std::uint32_t*>(k_min_fp8 + k_off);
        const std::uint32_t kmax_p = *reinterpret_cast<const std::uint32_t*>(k_max_fp8 + k_off);
        const float4 kmin4 = shelf::kernel::device::dequant_fp8x4_f32(kmin_p);
        const float4 kmax4 = shelf::kernel::device::dequant_fp8x4_f32(kmax_p);
        const float kmin[4] = {kmin4.x, kmin4.y, kmin4.z, kmin4.w};
        const float kmax[4] = {kmax4.x, kmax4.y, kmax4.z, kmax4.w};
        const std::uint32_t qh_base = kvh * q_per_kv;
        for (std::uint32_t g = 0u; g < q_per_kv; ++g) {
            const std::size_t q_head_idx =
                static_cast<std::size_t>(tile) * q_heads + (qh_base + g);
            const std::size_t q_off = q_head_idx * kHeadDim + d0;
            float dot_part = 0.0f;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const float qlo = bf16_load_f32(tile_q_min[q_off + e]);
                const float qhi = bf16_load_f32(tile_q_max[q_off + e]);
                const float p0 = qlo * kmin[e];
                const float p1 = qlo * kmax[e];
                const float p2 = qhi * kmin[e];
                const float p3 = qhi * kmax[e];
                dot_part += fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
            }
            const float upper = shelf::kernel::device::wave32_sum(dot_part);
            best_score = fmaxf(best_score, upper);
        }
    }

    if (lane == 0u) {
        tile_scores[static_cast<std::size_t>(tile) * score_stride + lp] = best_score;
    }
}

__global__ __launch_bounds__(256u)
void muse_quest_prefill_select_compact_kernel(
    const float* tile_scores,
    std::uint32_t score_stride,
    std::uint32_t num_tiles,
    std::uint32_t total_vis_pages,
    std::uint32_t sink_pages,
    std::uint32_t local_begin_chunk,
    std::uint32_t chunk_topk_pages,
    std::uint32_t all_pages,
    float* chunk_scores,
    std::uint32_t* chunk_selected_pages,
    std::uint32_t* d_chunk_active_k) {
    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ std::uint32_t s_cnt[256];
    __shared__ float s_thresh;
    __shared__ std::uint32_t s_strict_cnt;

    const std::uint32_t tid = threadIdx.x;
    if (all_pages != 0u || local_begin_chunk <= sink_pages ||
        (local_begin_chunk - sink_pages) <= chunk_topk_pages) {
        for (std::uint32_t lp = tid; lp < total_vis_pages; lp += 256u) {
            chunk_selected_pages[lp] = lp;
        }
        if (tid == 0u) *d_chunk_active_k = total_vis_pages;
        return;
    }

    const std::uint32_t far_begin = sink_pages;
    const std::uint32_t far_end = local_begin_chunk;

    float lmin = FLT_MAX;
    float lmax = -FLT_MAX;
    for (std::uint32_t lp = far_begin + tid; lp < far_end; lp += 256u) {
        float best = -FLT_MAX;
        for (std::uint32_t t = 0u; t < num_tiles; ++t) {
            best = fmaxf(best, tile_scores[static_cast<std::size_t>(t) * score_stride + lp]);
        }
        chunk_scores[lp] = best;
        if (best > -1e30f) {
            lmin = fminf(lmin, best);
            lmax = fmaxf(lmax, best);
        }
    }
    s_min[tid] = lmin;
    s_max[tid] = lmax;
    __syncthreads();
    for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + step]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + step]);
        }
        __syncthreads();
    }

    float lo = s_min[0];
    float hi = s_max[0];
    for (std::uint32_t iter = 0u; iter < 16u; ++iter) {
        const float mid = 0.5f * (lo + hi);
        std::uint32_t cnt = 0u;
        for (std::uint32_t lp = far_begin + tid; lp < far_end; lp += 256u) {
            if (chunk_scores[lp] >= mid) ++cnt;
        }
        s_cnt[tid] = cnt;
        __syncthreads();
        for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
            if (tid < step) s_cnt[tid] += s_cnt[tid + step];
            __syncthreads();
        }
        if (s_cnt[0] >= chunk_topk_pages) {
            lo = mid;
        } else {
            hi = mid;
        }
        __syncthreads();
    }

    if (tid == 0u) {
        s_thresh = lo;
    }
    __syncthreads();
    const float thresh = s_thresh;

    std::uint32_t strict_c = 0u;
    for (std::uint32_t lp = far_begin + tid; lp < far_end; lp += 256u) {
        if (chunk_scores[lp] > thresh) ++strict_c;
    }
    s_cnt[tid] = strict_c;
    __syncthreads();
    for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) s_cnt[tid] += s_cnt[tid + step];
        __syncthreads();
    }
    if (tid == 0u) {
        s_strict_cnt = s_cnt[0];
    }
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t out_n = 0u;
        for (std::uint32_t lp = 0u; lp < sink_pages && lp < total_vis_pages; ++lp) {
            chunk_selected_pages[out_n++] = lp;
        }
        std::uint32_t eq_budget =
            chunk_topk_pages > s_strict_cnt ? (chunk_topk_pages - s_strict_cnt) : 0u;
        std::uint32_t far_picked = 0u;
        for (std::uint32_t lp = far_begin; lp < far_end; ++lp) {
            const float sc = chunk_scores[lp];
            if (sc > thresh && far_picked < chunk_topk_pages) {
                chunk_selected_pages[out_n++] = lp;
                ++far_picked;
            } else if (sc == thresh && eq_budget > 0u && far_picked < chunk_topk_pages) {
                chunk_selected_pages[out_n++] = lp;
                ++far_picked;
                --eq_budget;
            }
        }
        for (std::uint32_t lp = local_begin_chunk; lp < total_vis_pages; ++lp) {
            chunk_selected_pages[out_n++] = lp;
        }
        *d_chunk_active_k = out_n;
    }
}

__global__ __launch_bounds__(256u)
void muse_quest_prefill_tile_bits_kernel(
    const float* tile_scores,
    std::uint32_t score_stride,
    const std::uint32_t* row_positions,
    std::uint32_t rows,
    const std::uint32_t* chunk_selected_pages,
    const std::uint32_t* d_chunk_active_k,
    std::uint32_t sink_pages,
    std::uint32_t local_pages,
    std::uint32_t tile_topk_pages,
    std::uint32_t all_pages,
    std::uint32_t compact_words,
    std::uint32_t* tile_compact_bits) {
    __shared__ float s_min[256];
    __shared__ float s_max[256];
    __shared__ std::uint32_t s_cnt[256];
    __shared__ float s_thresh;
    __shared__ std::uint32_t s_far_count;
    __shared__ std::uint32_t s_strict_cnt;

    const std::uint32_t tile = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t row0 = tile * kPrefillTileRows;
    if (row0 >= rows) return;

    const std::uint32_t active_k = *d_chunk_active_k;
    const std::uint32_t tile_rows = min(rows - row0, kPrefillTileRows);
    const std::uint32_t tile_first_page = row_positions[row0] / kPageTokens;
    const std::uint32_t tile_vis_pages = (row_positions[row0 + tile_rows - 1u] + kPageTokens) / kPageTokens;
    const std::uint32_t tile_local_begin =
        tile_first_page > local_pages ? (tile_first_page - local_pages) : 0u;

    std::uint32_t* out_bits = tile_compact_bits + static_cast<std::size_t>(tile) * compact_words;
    for (std::uint32_t w = tid; w < compact_words; w += 256u) {
        out_bits[w] = 0u;
    }
    __syncthreads();

    if (all_pages != 0u) {
        for (std::uint32_t w = tid; w < compact_words; w += 256u) {
            std::uint32_t mask = 0u;
            const std::uint32_t base = w * 32u;
            for (std::uint32_t b = 0u; b < 32u; ++b) {
                const std::uint32_t idx = base + b;
                if (idx < active_k && chunk_selected_pages[idx] < tile_vis_pages) {
                    mask |= (1u << b);
                }
            }
            out_bits[w] = mask;
        }
        return;
    }

    float lmin = FLT_MAX;
    float lmax = -FLT_MAX;
    std::uint32_t lfar = 0u;
    for (std::uint32_t c = tid; c < active_k; c += 256u) {
        const std::uint32_t lp = chunk_selected_pages[c];
        if (lp >= sink_pages && lp < tile_local_begin && lp < tile_vis_pages) {
            const float sc = tile_scores[static_cast<std::size_t>(tile) * score_stride + lp];
            if (sc > -1e30f) {
                lmin = fminf(lmin, sc);
                lmax = fmaxf(lmax, sc);
            }
            ++lfar;
        }
    }
    s_min[tid] = lmin;
    s_max[tid] = lmax;
    s_cnt[tid] = lfar;
    __syncthreads();
    for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
        if (tid < step) {
            s_min[tid] = fminf(s_min[tid], s_min[tid + step]);
            s_max[tid] = fmaxf(s_max[tid], s_max[tid + step]);
            s_cnt[tid] += s_cnt[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0u) {
        s_far_count = s_cnt[0];
    }
    __syncthreads();

    const bool keep_all_far = (s_far_count <= tile_topk_pages);
    if (!keep_all_far) {
        float lo = s_min[0];
        float hi = s_max[0];
        for (std::uint32_t iter = 0u; iter < 16u; ++iter) {
            const float mid = 0.5f * (lo + hi);
            std::uint32_t cnt = 0u;
            for (std::uint32_t c = tid; c < active_k; c += 256u) {
                const std::uint32_t lp = chunk_selected_pages[c];
                if (lp >= sink_pages && lp < tile_local_begin && lp < tile_vis_pages) {
                    if (tile_scores[static_cast<std::size_t>(tile) * score_stride + lp] >= mid) {
                        ++cnt;
                    }
                }
            }
            s_cnt[tid] = cnt;
            __syncthreads();
            for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
                if (tid < step) s_cnt[tid] += s_cnt[tid + step];
                __syncthreads();
            }
            if (s_cnt[0] >= tile_topk_pages) {
                lo = mid;
            } else {
                hi = mid;
            }
            __syncthreads();
        }
        if (tid == 0u) s_thresh = lo;
        __syncthreads();

        const float thresh = s_thresh;
        std::uint32_t strict_c = 0u;
        for (std::uint32_t c = tid; c < active_k; c += 256u) {
            const std::uint32_t lp = chunk_selected_pages[c];
            if (lp >= sink_pages && lp < tile_local_begin && lp < tile_vis_pages) {
                if (tile_scores[static_cast<std::size_t>(tile) * score_stride + lp] > thresh) {
                    ++strict_c;
                }
            }
        }
        s_cnt[tid] = strict_c;
        __syncthreads();
        for (std::uint32_t step = 128u; step > 0u; step >>= 1u) {
            if (tid < step) s_cnt[tid] += s_cnt[tid + step];
            __syncthreads();
        }
        if (tid == 0u) s_strict_cnt = s_cnt[0];
        __syncthreads();
    }

    const float thresh = keep_all_far ? -FLT_MAX : s_thresh;
    const bool allow_eq = keep_all_far || (s_strict_cnt < tile_topk_pages);
    for (std::uint32_t w = tid; w < compact_words; w += 256u) {
        std::uint32_t mask = 0u;
        const std::uint32_t base = w * 32u;
        for (std::uint32_t b = 0u; b < 32u; ++b) {
            const std::uint32_t c = base + b;
            if (c >= active_k) break;
            const std::uint32_t lp = chunk_selected_pages[c];
            if (lp >= tile_vis_pages) continue;
            if (lp < sink_pages || lp >= tile_local_begin || keep_all_far) {
                mask |= (1u << b);
            } else {
                const float sc = tile_scores[static_cast<std::size_t>(tile) * score_stride + lp];
                if (sc > thresh || (allow_eq && sc == thresh)) {
                    mask |= (1u << b);
                }
            }
        }
        out_bits[w] = mask;
    }
}

template <typename T>
hipError_t alloc_dev(T*& ptr, std::size_t count) noexcept {
    ptr = nullptr;
    if (count == 0u) return hipSuccess;
    return hipMalloc(reinterpret_cast<void**>(&ptr), count * sizeof(T));
}

template <typename T>
void free_dev(T*& ptr, hipError_t& first_err) noexcept {
    if (ptr == nullptr) return;
    const hipError_t err = hipFree(ptr);
    if (first_err == hipSuccess && err != hipSuccess) first_err = err;
    ptr = nullptr;
}

}

bool muse_glimmer_sparse_env_enabled() noexcept {
    return parse_env_bool("SHELF_MUSE_GLIMMER_SPARSE", false);
}

MuseGlimmerSparseConfig read_sparse_config_from_env() noexcept {
    MuseGlimmerSparseConfig c{};
    c.enabled = muse_glimmer_sparse_env_enabled();
    return c;
}

MuseGlimmerSparseState::~MuseGlimmerSparseState() noexcept {
    (void)shutdown();
}

Status MuseGlimmerSparseState::shutdown() noexcept {
    hipError_t first_err = hipSuccess;
    if (arena_backed_) {
        arena_buf_ = gpu::Tensor{};
        arena_backed_ = false;
        tile_compact_bits_ = nullptr;
        d_chunk_active_k_ = nullptr;
        chunk_selected_pages_ = nullptr;
        chunk_scores_ = nullptr;
        tile_scores_ = nullptr;
        tile_q_max_ = nullptr;
        tile_q_min_ = nullptr;
        k_max_fp8_ = nullptr;
        k_min_fp8_ = nullptr;
    } else {
        free_dev(tile_compact_bits_, first_err);
        free_dev(d_chunk_active_k_, first_err);
        free_dev(chunk_selected_pages_, first_err);
        free_dev(chunk_scores_, first_err);
        free_dev(tile_scores_, first_err);
        free_dev(tile_q_max_, first_err);
        free_dev(tile_q_min_, first_err);
        free_dev(k_max_fp8_, first_err);
        free_dev(k_min_fp8_, first_err);
    }
    num_global_layers_ = 0u;
    kv_num_pages_ = 0u;
    max_logical_pages_ = 0u;
    q_heads_ = 0u;
    kv_heads_ = 0u;
    head_dim_ = 0u;
    max_tiles_ = 0u;
    max_compact_words_ = 0u;
    if (first_err != hipSuccess) {
        return Status::hip_error("muse_glimmer sparse shutdown", hipGetErrorString(first_err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

std::size_t MuseGlimmerSparseState::required_bytes(
    std::uint32_t num_global_layers,
    std::uint32_t kv_num_pages,
    std::uint32_t max_logical_pages,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    std::uint32_t max_prefill_rows) noexcept {
    if (num_global_layers == 0u || max_logical_pages == 0u ||
        q_heads == 0u || kv_heads == 0u || head_dim != kHeadDim) {
        return 0u;
    }
    const auto a256 = [](std::size_t v) noexcept -> std::size_t {
        return (v + 255u) & ~static_cast<std::size_t>(255u);
    };
    const std::uint32_t need_tiles =
        std::max<std::uint32_t>(1u, (max_prefill_rows + kPrefillTileRows - 1u) / kPrefillTileRows);
    const std::uint32_t need_words = (max_logical_pages + 31u) / 32u;
    const std::size_t kv_head_count =
        static_cast<std::size_t>(num_global_layers) * kv_num_pages * kv_heads;
    const std::size_t kv_elems = kv_head_count * head_dim;
    const std::size_t q_tile_heads = static_cast<std::size_t>(need_tiles) * q_heads;
    const std::size_t q_tile_elems = q_tile_heads * head_dim;
    const std::size_t score_elems = static_cast<std::size_t>(need_tiles) * max_logical_pages;
    const std::size_t bits_elems = static_cast<std::size_t>(need_tiles) * need_words;
    return a256(kv_elems * sizeof(std::uint8_t)) +
           a256(kv_elems * sizeof(std::uint8_t)) +
           a256(q_tile_elems * sizeof(bf16_t)) +
           a256(q_tile_elems * sizeof(bf16_t)) +
           a256(score_elems * sizeof(float)) +
           a256(static_cast<std::size_t>(max_logical_pages) * sizeof(float)) +
           a256(static_cast<std::size_t>(max_logical_pages) * sizeof(std::uint32_t)) +
           a256(sizeof(std::uint32_t)) +
           a256(bits_elems * sizeof(std::uint32_t));
}

Status MuseGlimmerSparseState::init_from_arena(
    gpu::GpuArena& arena,
    std::uint32_t num_global_layers,
    std::uint32_t kv_num_pages,
    std::uint32_t max_logical_pages,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    std::uint32_t max_prefill_rows) {
    if (num_global_layers == 0u || kv_num_pages == 0u || max_logical_pages == 0u ||
        q_heads == 0u || kv_heads == 0u || head_dim != kHeadDim) {
        return Status::invalid_argument("muse_glimmer sparse: invalid geometry", __FILE__, __LINE__);
    }
    const std::uint32_t need_tiles =
        std::max<std::uint32_t>(1u, (max_prefill_rows + kPrefillTileRows - 1u) / kPrefillTileRows);
    const std::uint32_t need_words = (max_logical_pages + 31u) / 32u;
    if (initialized() &&
        num_global_layers_ == num_global_layers &&
        kv_num_pages_ >= kv_num_pages &&
        max_logical_pages_ >= max_logical_pages &&
        q_heads_ == q_heads &&
        kv_heads_ == kv_heads &&
        head_dim_ == head_dim &&
        max_tiles_ >= need_tiles &&
        max_compact_words_ >= need_words) {
        return Status::make_ok();
    }

    (void)shutdown();

    const std::size_t total_bytes = required_bytes(
        num_global_layers, kv_num_pages, max_logical_pages,
        q_heads, kv_heads, head_dim, max_prefill_rows);
    auto alloc = arena.allocate_aligned(total_bytes, 256u);
    if (!alloc.ok()) return alloc.status();
    auto tensor = gpu::Tensor::create<std::uint8_t>(alloc.release(), {total_bytes}, {1u});
    if (!tensor.ok()) return tensor.status();
    arena_buf_ = tensor.release();
    arena_backed_ = true;

    const auto a256 = [](std::size_t v) noexcept -> std::size_t {
        return (v + 255u) & ~static_cast<std::size_t>(255u);
    };
    const std::size_t kv_head_count =
        static_cast<std::size_t>(num_global_layers) * kv_num_pages * kv_heads;
    const std::size_t kv_elems = kv_head_count * head_dim;
    const std::size_t q_tile_heads = static_cast<std::size_t>(need_tiles) * q_heads;
    const std::size_t q_tile_elems = q_tile_heads * head_dim;
    const std::size_t score_elems = static_cast<std::size_t>(need_tiles) * max_logical_pages;
    const std::size_t bits_elems = static_cast<std::size_t>(need_tiles) * need_words;

    std::uint8_t* base = arena_buf_.data<std::uint8_t>();
    std::size_t off = 0u;
    auto take = [&](std::size_t bytes) noexcept -> void* {
        void* p = base + off;
        off += a256(bytes);
        return p;
    };
    k_min_fp8_ = static_cast<std::uint8_t*>(take(kv_elems * sizeof(std::uint8_t)));
    k_max_fp8_ = static_cast<std::uint8_t*>(take(kv_elems * sizeof(std::uint8_t)));
    tile_q_min_ = static_cast<bf16_t*>(take(q_tile_elems * sizeof(bf16_t)));
    tile_q_max_ = static_cast<bf16_t*>(take(q_tile_elems * sizeof(bf16_t)));
    tile_scores_ = static_cast<float*>(take(score_elems * sizeof(float)));
    chunk_scores_ = static_cast<float*>(take(static_cast<std::size_t>(max_logical_pages) * sizeof(float)));
    chunk_selected_pages_ = static_cast<std::uint32_t*>(take(static_cast<std::size_t>(max_logical_pages) * sizeof(std::uint32_t)));
    d_chunk_active_k_ = static_cast<std::uint32_t*>(take(sizeof(std::uint32_t)));
    tile_compact_bits_ = static_cast<std::uint32_t*>(take(bits_elems * sizeof(std::uint32_t)));

    num_global_layers_ = num_global_layers;
    kv_num_pages_ = kv_num_pages;
    max_logical_pages_ = max_logical_pages;
    q_heads_ = q_heads;
    kv_heads_ = kv_heads;
    head_dim_ = head_dim;
    max_tiles_ = need_tiles;
    max_compact_words_ = need_words;
    return Status::make_ok();
}

Status MuseGlimmerSparseState::ensure_initialized(
    std::uint32_t num_global_layers,
    std::uint32_t kv_num_pages,
    std::uint32_t max_logical_pages,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    std::uint32_t max_prefill_rows) noexcept {
    if (num_global_layers == 0u || kv_num_pages == 0u || max_logical_pages == 0u ||
        q_heads == 0u || kv_heads == 0u || head_dim != kHeadDim) {
        return Status::invalid_argument("muse_glimmer sparse: invalid geometry", __FILE__, __LINE__);
    }
    const std::uint32_t need_tiles = std::max<std::uint32_t>(1u, (max_prefill_rows + kPrefillTileRows - 1u) / kPrefillTileRows);
    const std::uint32_t need_words = (max_logical_pages + 31u) / 32u;
    if (initialized() &&
        num_global_layers_ == num_global_layers &&
        kv_num_pages_ >= kv_num_pages &&
        max_logical_pages_ >= max_logical_pages &&
        q_heads_ == q_heads &&
        kv_heads_ == kv_heads &&
        head_dim_ == head_dim &&
        max_tiles_ >= need_tiles &&
        max_compact_words_ >= need_words) {
        return Status::make_ok();
    }

    (void)shutdown();

    const std::size_t kv_head_count =
        static_cast<std::size_t>(num_global_layers) * kv_num_pages * kv_heads;
    const std::size_t kv_elems = kv_head_count * head_dim;
    const std::size_t q_tile_heads = static_cast<std::size_t>(need_tiles) * q_heads;
    const std::size_t q_tile_elems = q_tile_heads * head_dim;
    const std::size_t score_elems =
        static_cast<std::size_t>(need_tiles) * max_logical_pages;
    const std::size_t bits_elems =
        static_cast<std::size_t>(need_tiles) * need_words;

    hipError_t err = alloc_dev(k_min_fp8_, kv_elems);
    if (err == hipSuccess) err = alloc_dev(k_max_fp8_, kv_elems);
    if (err == hipSuccess) err = alloc_dev(tile_q_min_, q_tile_elems);
    if (err == hipSuccess) err = alloc_dev(tile_q_max_, q_tile_elems);
    if (err == hipSuccess) err = alloc_dev(tile_scores_, score_elems);
    if (err == hipSuccess) err = alloc_dev(chunk_scores_, max_logical_pages);
    if (err == hipSuccess) err = alloc_dev(chunk_selected_pages_, max_logical_pages);
    if (err == hipSuccess) err = alloc_dev(d_chunk_active_k_, 1u);
    if (err == hipSuccess) err = alloc_dev(tile_compact_bits_, bits_elems);
    if (err != hipSuccess) {
        (void)shutdown();
        return Status::hip_error("muse_glimmer sparse alloc", hipGetErrorString(err), __FILE__, __LINE__);
    }

    num_global_layers_ = num_global_layers;
    kv_num_pages_ = kv_num_pages;
    max_logical_pages_ = max_logical_pages;
    q_heads_ = q_heads;
    kv_heads_ = kv_heads;
    head_dim_ = head_dim;
    max_tiles_ = need_tiles;
    max_compact_words_ = need_words;
    return Status::make_ok();
}

Status launch_muse_sparse_metadata_update(
    MuseGlimmerSparseState& state,
    std::uint32_t global_layer_idx,
    const bf16_t* k_ready,
    std::uint32_t k_row_stride,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    const execution::HostExecutionContext& ctx,
    hipStream_t stream) {
    if (!state.initialized() || ctx.actual_rows == 0u || head_dim != kHeadDim) {
        return Status::make_ok();
    }
    if (global_layer_idx >= state.num_global_layers() ||
        ctx.row_sequence_slots == nullptr || ctx.row_positions == nullptr ||
        ctx.model_state.block_table.block_tables == nullptr) {
        return Status::invalid_state("muse_glimmer sparse metadata: incomplete context", __FILE__, __LINE__);
    }

    const bool is_rotg4 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::ROTG4);
    const bool is_bf16 =
        ctx.model_state.kv_dtype == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16);
    if (!is_rotg4 && !is_bf16) return Status::make_ok();

    const dim3 grid(ctx.actual_rows, kv_heads);
    muse_cuboid_update_kernel<<<grid, 32u, 0, stream>>>(
        k_ready,
        k_row_stride,
        ctx.row_sequence_slots,
        ctx.row_positions,
        ctx.model_state.block_table.block_tables,
        ctx.model_state.block_table.block_table_stride,
        ctx.model_state.block_table.max_sequences,
        ctx.actual_rows,
        kv_heads,
        state.kv_num_pages(),
        global_layer_idx,
        is_rotg4,
        ctx.model_state.kv_rotg4,
        ctx.model_state.kv_bf16,
        state.k_min_fp8(),
        state.k_max_fp8());
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("muse_sparse_metadata_update_kernel", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status try_muse_glimmer_sparse_prefill(
    MuseGlimmerSparseState& state,
    const MuseGlimmerSparseConfig& cfg,
    std::uint32_t layer_idx,
    std::uint32_t global_layer_idx,
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    float* output,
    std::uint32_t output_row_stride,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float scale,
    const execution::HostExecutionContext& ctx,
    hipStream_t stream,
    bool& executed) {
    executed = false;
    if (!cfg.enabled || !state.initialized()) return Status::make_ok();
    if (head_dim != kHeadDim || ctx.actual_rows < 64u ||
        ctx.staged_request_count != 1u || ctx.num_prefill_requests != 1u ||
        ctx.spec.tree_anc_offsets != nullptr || ctx.tp_active) {
        return Status::make_ok();
    }
    const auto& req = ctx.staged_requests[0];
    if (req.row_begin != 0u || req.row_count < ctx.actual_rows) return Status::make_ok();

    const std::uint32_t visible_max = ctx.spec.max_visible_tokens;
    const std::uint32_t min_vis =
        ctx.spec.min_visible_tokens > 0u ? ctx.spec.min_visible_tokens : 1u;
    if (visible_max <= cfg.prefill_min_context) return Status::make_ok();
    if (ctx.actual_outputs > 0u || req.compute_logits != 0u) {
        return Status::make_ok();
    }

    const std::uint32_t dtype_raw = ctx.model_state.kv_dtype;
    const bool is_rotg4 =
        dtype_raw == static_cast<std::uint32_t>(kernel::KVCacheDType::ROTG4);
    const bool is_bf16 =
        dtype_raw == static_cast<std::uint32_t>(kernel::KVCacheDType::BF16);
    if (!is_rotg4 && !is_bf16) return Status::make_ok();

    const std::uint32_t total_vis_pages = (visible_max + kPageTokens - 1u) / kPageTokens;
    const std::uint32_t num_tiles = (ctx.actual_rows + kPrefillTileRows - 1u) / kPrefillTileRows;
    if (total_vis_pages == 0u || total_vis_pages > state.max_logical_pages() ||
        num_tiles > state.max_tiles()) {
        return Status::make_ok();
    }

    const std::uint32_t chunk_first_page = (min_vis - 1u) / kPageTokens;
    const std::uint32_t local_begin_chunk =
        chunk_first_page > cfg.prefill_local_pages
            ? (chunk_first_page - cfg.prefill_local_pages)
            : 0u;
    const std::uint32_t sink_pages = std::min(cfg.prefill_sink_pages, total_vis_pages);
    const std::uint32_t far_pages =
        local_begin_chunk > sink_pages ? (local_begin_chunk - sink_pages) : 0u;
    const std::uint32_t chunk_topk =
        std::clamp(far_pages / 32u, cfg.prefill_chunk_topk_pages, 1024u);
    const std::uint32_t tile_topk =
        std::clamp(far_pages / 64u, cfg.prefill_tile_topk_pages, 512u);
    const std::uint32_t protected_pages =
        sink_pages + (total_vis_pages > local_begin_chunk ? (total_vis_pages - local_begin_chunk) : 0u);
    const std::uint32_t max_selected_pages =
        std::min(total_vis_pages, protected_pages + std::min(far_pages, chunk_topk));
    const std::uint32_t compact_words = (max_selected_pages + 31u) / 32u;
    if (compact_words == 0u || compact_words > state.max_compact_words()) {
        return Status::make_ok();
    }

    if (far_pages > chunk_topk) {
        const std::uint32_t far_groups = (far_pages + 3u) / 4u;
        muse_cuboid_prefill_qbounds_kernel<<<dim3(num_tiles, q_heads), kHeadDim, 0, stream>>>(
            q_ready, q_row_stride, ctx.actual_rows, q_heads,
            state.tile_q_min(), state.tile_q_max());
        const hipError_t err_q = hipGetLastError();
        if (err_q != hipSuccess) {
            return Status::hip_error("muse_cuboid_prefill_qbounds_kernel", hipGetErrorString(err_q),
                                     __FILE__, __LINE__);
        }
        muse_cuboid_prefill_score_kernel<<<dim3(num_tiles, far_groups), 128u, 0, stream>>>(
            state.tile_q_min(),
            state.tile_q_max(),
            state.k_min_fp8(),
            state.k_max_fp8(),
            ctx.row_sequence_slots,
            ctx.model_state.block_table.block_tables,
            ctx.model_state.block_table.block_table_stride,
            ctx.model_state.block_table.max_sequences,
            state.kv_num_pages(),
            global_layer_idx,
            num_tiles,
            q_heads,
            kv_heads,
            sink_pages,
            local_begin_chunk,
            state.max_logical_pages(),
            state.tile_scores());
        const hipError_t err_sc = hipGetLastError();
        if (err_sc != hipSuccess) {
            return Status::hip_error("muse_cuboid_prefill_score_kernel", hipGetErrorString(err_sc),
                                     __FILE__, __LINE__);
        }
    }

    muse_quest_prefill_select_compact_kernel<<<1u, 256u, 0, stream>>>(
        state.tile_scores(),
        state.max_logical_pages(),
        num_tiles,
        total_vis_pages,
        sink_pages,
        local_begin_chunk,
        chunk_topk,
        0u,
        state.chunk_scores(),
        state.chunk_selected_pages(),
        state.d_chunk_active_k());
    const hipError_t err_sel = hipGetLastError();
    if (err_sel != hipSuccess) {
        return Status::hip_error("muse_quest_prefill_select_compact_kernel", hipGetErrorString(err_sel),
                                 __FILE__, __LINE__);
    }

    muse_quest_prefill_tile_bits_kernel<<<num_tiles, 256u, 0, stream>>>(
        state.tile_scores(),
        state.max_logical_pages(),
        ctx.row_positions,
        ctx.actual_rows,
        state.chunk_selected_pages(),
        state.d_chunk_active_k(),
        sink_pages,
        cfg.prefill_local_pages,
        tile_topk,
        0u,
        compact_words,
        state.tile_compact_bits());
    const hipError_t err_bits = hipGetLastError();
    if (err_bits != hipSuccess) {
        return Status::hip_error("muse_quest_prefill_tile_bits_kernel", hipGetErrorString(err_bits),
                                 __FILE__, __LINE__);
    }

    kernel::PagedAttentionCommonArgs common{};
    common.q = q_ready;
    common.output = output;
    common.output_dtype = kernel::PagedAttentionOutputDType::F32;
    common.q_row_stride = q_row_stride;
    common.output_row_stride = output_row_stride;
    common.row_sequence_slots = ctx.row_sequence_slots;
    common.row_positions = ctx.row_positions;
    common.block_tables = ctx.model_state.block_table.block_tables;
    common.block_table_stride = ctx.model_state.block_table.block_table_stride;
    common.max_sequences = ctx.model_state.block_table.max_sequences;
    common.rows = ctx.actual_rows;
    common.layer = layer_idx;
    common.page_tokens = kPageTokens;
    common.q_heads = q_heads;
    common.kv_heads = kv_heads;
    common.head_dim = head_dim;
    common.scale = scale;
    common.sliding_window = 0u;

    hipError_t herr = hipSuccess;
    if (is_rotg4) {
        const auto& kv = ctx.model_state.kv_rotg4;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr ||
            ctx.decode_attn_partials == nullptr) {
            return Status::make_ok();
        }
        const std::uint64_t need_scratch = kernel::rotg4_prefill_splitkv_scratch_bytes(
            ctx.actual_rows, q_heads, kv_heads, head_dim);
        if (static_cast<std::uint64_t>(ctx.decode_attn_partial_bytes) < need_scratch) {
            return Status::make_ok();
        }
        common.num_pages = kv.num_pages;
        common.num_attention_layers = kv.num_attention_layers;
        common.elems_per_token = kv.kv_heads * kv.head_dim;
        common.elems_per_page = kv.page_tokens * common.elems_per_token;
        common.elems_per_layer = kv.num_pages * common.elems_per_page;

        herr = kernel::launch_attention_paged_prefill_rotg4_sparse_d128(
            common,
            kv.k_pool,
            kv.v_pool,
            kv.k_sink_pool,
            kv.v_sink_pool,
            kv.page_sink_ids,
            kv.sink_slots,
            kv.sink_slot_tokens,
            kv.format,
            state.chunk_selected_pages(),
            state.d_chunk_active_k(),
            state.tile_compact_bits(),
            compact_words,
            max_selected_pages,
            ctx.decode_attn_partials,
            ctx.decode_attn_partial_bytes,
            stream,
            kv.k_host_pool,
            kv.v_host_pool,
            kv.vram_num_pages != 0u ? kv.vram_num_pages : kv.num_pages,
            kv.host_num_pages);
    } else {
        const auto& kv = ctx.model_state.kv_bf16;
        if (kv.k_pool == nullptr || kv.v_pool == nullptr) return Status::make_ok();
        common.num_pages = kv.num_pages;
        common.num_attention_layers = kv.num_attention_layers;
        common.elems_per_token = kv.elems_per_token;
        common.elems_per_page = kv.elems_per_page;
        common.elems_per_layer = kv.elems_per_layer;

        herr = kernel::launch_attention_paged_prefill_bf16_sparse_d128(
            common,
            kv.k_pool,
            kv.v_pool,
            state.chunk_selected_pages(),
            state.d_chunk_active_k(),
            state.tile_compact_bits(),
            compact_words,
            stream);
    }

    if (herr != hipSuccess) {
        return Status::hip_error("muse_glimmer sparse prefill attention", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    execution::record_physical_launch(4u);
    execution::record_optimized_op();
    executed = true;
    return Status::make_ok();
}

}
