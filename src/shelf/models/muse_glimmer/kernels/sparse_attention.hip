#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/kernels/device/wave32_reduce.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>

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
constexpr float kSqrtHeadDim = 11.313708498984761f;

bool parse_env_bool(const char* name, bool def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "ON") == 0 ||
           std::strcmp(v, "on") == 0;
}

std::uint32_t parse_env_u32(const char* name, std::uint32_t def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const unsigned long val = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return def_val;
    return static_cast<std::uint32_t>(val);
}

std::uint32_t parse_env_u32_opt(const char* name, std::uint32_t def_val, bool& is_explicit) noexcept {
    is_explicit = false;
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const unsigned long val = std::strtoul(v, &end, 10);
    if (end == v || *end != '\0') return def_val;
    is_explicit = true;
    return static_cast<std::uint32_t>(val);
}

float parse_env_f32(const char* name, float def_val) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def_val;
    char* end = nullptr;
    const float val = std::strtof(v, &end);
    if (end == v || *end != '\0' || !std::isfinite(val)) return def_val;
    return val;
}

__device__ __forceinline__ float bf16_load_f32(bf16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v.data));
}

__device__ __forceinline__ bf16_t f32_store_bf16(float v) {
    return bf16_t{__bfloat16_as_ushort(__float2bfloat16(v))};
}

__global__ __launch_bounds__(32u)
void muse_quest_minmax_update_kernel(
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
    bf16_t* k_min,
    bf16_t* k_max) {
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
    const std::size_t dst_off =
        ((static_cast<std::size_t>(global_layer_idx) * kv_num_pages + phys) * kv_heads + kv_head) *
            kHeadDim +
        d0;

    float mn[4];
    float mx[4];
    const bool page_start = (pos % kPageTokens) == 0u;
    if (page_start) {
        mn[0] = FLT_MAX; mn[1] = FLT_MAX; mn[2] = FLT_MAX; mn[3] = FLT_MAX;
        mx[0] = -FLT_MAX; mx[1] = -FLT_MAX; mx[2] = -FLT_MAX; mx[3] = -FLT_MAX;
    } else {
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            mn[e] = bf16_load_f32(k_min[dst_off + e]);
            mx[e] = bf16_load_f32(k_max[dst_off + e]);
        }
    }

    for (std::uint32_t r = row; r < end_row; ++r) {
        const std::size_t src_off =
            static_cast<std::size_t>(r) * k_row_stride + static_cast<std::size_t>(kv_head) * kHeadDim + d0;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            const float val = bf16_load_f32(k_ready[src_off + e]);
            mn[e] = fminf(mn[e], val);
            mx[e] = fmaxf(mx[e], val);
        }
    }

    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        k_min[dst_off + e] = f32_store_bf16(mn[e]);
        k_max[dst_off + e] = f32_store_bf16(mx[e]);
    }
}

__global__ __launch_bounds__(32u)
void muse_centroid_update_kernel(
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
    bf16_t* k_centroid,
    float* k_radius) {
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

    float mu[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float rad = 0.0f;
    const std::uint32_t page_off = pos % kPageTokens;

    if (page_off == 0u) {
        const std::uint32_t n = end_row - row;
        const float inv_n = 1.0f / static_cast<float>(n);
        for (std::uint32_t r = row; r < end_row; ++r) {
            const std::size_t src_off =
                static_cast<std::size_t>(r) * k_row_stride + static_cast<std::size_t>(kv_head) * kHeadDim + d0;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                mu[e] += bf16_load_f32(k_ready[src_off + e]);
            }
        }
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            mu[e] = bf16_load_f32(f32_store_bf16(mu[e] * inv_n));
        }

        for (std::uint32_t r = row; r < end_row; ++r) {
            const std::size_t src_off =
                static_cast<std::size_t>(r) * k_row_stride + static_cast<std::size_t>(kv_head) * kHeadDim + d0;
            float sq = 0.0f;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const float diff = bf16_load_f32(k_ready[src_off + e]) - mu[e];
                sq += diff * diff;
            }
            const float dist = sqrtf(shelf::kernel::device::wave32_sum(sq));
            rad = fmaxf(rad, dist);
        }
    } else {
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            mu[e] = bf16_load_f32(k_centroid[dst_off + e]);
        }
        rad = k_radius[head_idx];
        std::uint32_t count = page_off;
        for (std::uint32_t r = row; r < end_row; ++r) {
            const std::size_t src_off =
                static_cast<std::size_t>(r) * k_row_stride + static_cast<std::size_t>(kv_head) * kHeadDim + d0;
            const float inv_next = 1.0f / static_cast<float>(count + 1u);
            float dsq = 0.0f;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const float delta = (bf16_load_f32(k_ready[src_off + e]) - mu[e]) * inv_next;
                mu[e] += delta;
                dsq += delta * delta;
            }
            const float dnorm = sqrtf(shelf::kernel::device::wave32_sum(dsq));
            rad = fmaxf(rad + dnorm, static_cast<float>(count) * dnorm);
            ++count;
        }
    }

    #pragma unroll
    for (std::uint32_t e = 0u; e < 4u; ++e) {
        k_centroid[dst_off + e] = f32_store_bf16(mu[e]);
    }
    if (lane == 0u) {
        k_radius[head_idx] = rad;
    }
}

__global__ __launch_bounds__(128u)
void muse_centroid_prefill_qbounds_kernel(
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    std::uint32_t rows,
    std::uint32_t q_heads,
    bf16_t* tile_q_centroid,
    float* tile_q_radius) {
    __shared__ float s_sq[128];
    const std::uint32_t tile = blockIdx.x;
    const std::uint32_t qh = blockIdx.y;
    const std::uint32_t d = threadIdx.x;
    const std::uint32_t row0 = tile * kPrefillTileRows;
    if (row0 >= rows || qh >= q_heads || d >= kHeadDim) return;

    const std::uint32_t r_end = min(rows, row0 + kPrefillTileRows);
    const std::uint32_t n = r_end - row0;
    float sum = 0.0f;
    for (std::uint32_t r = row0; r < r_end; ++r) {
        sum += bf16_load_f32(
            q_ready[static_cast<std::size_t>(r) * q_row_stride + static_cast<std::size_t>(qh) * kHeadDim + d]);
    }
    const float mu = sum / static_cast<float>(n);
    const std::size_t head_idx = static_cast<std::size_t>(tile) * q_heads + qh;
    tile_q_centroid[head_idx * kHeadDim + d] = f32_store_bf16(mu);

    float max_r = 0.0f;
    for (std::uint32_t r = row0; r < r_end; ++r) {
        const float diff = bf16_load_f32(
            q_ready[static_cast<std::size_t>(r) * q_row_stride + static_cast<std::size_t>(qh) * kHeadDim + d]) - mu;
        s_sq[d] = diff * diff;
        __syncthreads();
        for (std::uint32_t step = 64u; step > 0u; step >>= 1u) {
            if (d < step) s_sq[d] += s_sq[d + step];
            __syncthreads();
        }
        if (d == 0u) max_r = fmaxf(max_r, sqrtf(s_sq[0]));
        __syncthreads();
    }
    if (d == 0u) {
        tile_q_radius[head_idx] = max_r;
    }
}

__global__ __launch_bounds__(128u)
void muse_centroid_prefill_score_kernel(
    const bf16_t* tile_q_centroid,
    const float* tile_q_radius,
    const bf16_t* k_centroid,
    const float* k_radius,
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
        const float rk = k_radius[k_head_idx];
        float km[4];
        float km_sq = 0.0f;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            km[e] = bf16_load_f32(k_centroid[k_off + e]);
            km_sq += km[e] * km[e];
        }
        const float km_norm = sqrtf(shelf::kernel::device::wave32_sum(km_sq));
        const std::uint32_t qh_base = kvh * q_per_kv;
        for (std::uint32_t g = 0u; g < q_per_kv; ++g) {
            const std::size_t q_head_idx =
                static_cast<std::size_t>(tile) * q_heads + (qh_base + g);
            const std::size_t q_off = q_head_idx * kHeadDim + d0;
            const float rq = tile_q_radius[q_head_idx];
            float dot_part = 0.0f;
            float qm_sq = 0.0f;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const float qm = bf16_load_f32(tile_q_centroid[q_off + e]);
                dot_part += qm * km[e];
                qm_sq += qm * qm;
            }
            const float dot = shelf::kernel::device::wave32_sum(dot_part);
            const float qm_norm = sqrtf(shelf::kernel::device::wave32_sum(qm_sq));
            const float upper_a = dot + qm_norm * rk + rq * kSqrtHeadDim;
            const float upper_b = dot + kSqrtHeadDim * rk + rq * km_norm;
            const float upper = fminf(fminf(upper_a, upper_b), static_cast<float>(kHeadDim));
            best_score = fmaxf(best_score, upper);
        }
    }

    if (lane == 0u) {
        tile_scores[static_cast<std::size_t>(tile) * score_stride + lp] = best_score;
    }
}

__global__ __launch_bounds__(128u)
void muse_quest_prefill_qbounds_kernel(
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
    float mn = FLT_MAX;
    float mx = -FLT_MAX;
    for (std::uint32_t r = row0; r < r_end; ++r) {
        const float v = bf16_load_f32(
            q_ready[static_cast<std::size_t>(r) * q_row_stride + static_cast<std::size_t>(qh) * kHeadDim + d]);
        mn = fminf(mn, v);
        mx = fmaxf(mx, v);
    }
    const std::size_t out_off =
        (static_cast<std::size_t>(tile) * q_heads + qh) * kHeadDim + d;
    tile_q_min[out_off] = f32_store_bf16(mn);
    tile_q_max[out_off] = f32_store_bf16(mx);
}

__global__ __launch_bounds__(128u)
void muse_quest_prefill_score_kernel(
    const bf16_t* tile_q_min,
    const bf16_t* tile_q_max,
    const bf16_t* k_min,
    const bf16_t* k_max,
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
        const std::size_t k_off =
            ((static_cast<std::size_t>(global_layer_idx) * kv_num_pages + phys) * kv_heads + kvh) *
                kHeadDim +
            d0;
        float kmn[4];
        float kmx[4];
        #pragma unroll
        for (std::uint32_t e = 0u; e < 4u; ++e) {
            kmn[e] = bf16_load_f32(k_min[k_off + e]);
            kmx[e] = bf16_load_f32(k_max[k_off + e]);
        }
        const std::uint32_t qh_base = kvh * q_per_kv;
        for (std::uint32_t g = 0u; g < q_per_kv; ++g) {
            const std::size_t q_off =
                (static_cast<std::size_t>(tile) * q_heads + (qh_base + g)) * kHeadDim + d0;
            float acc = 0.0f;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const float qmn = bf16_load_f32(tile_q_min[q_off + e]);
                const float qmx = bf16_load_f32(tile_q_max[q_off + e]);
                const float p0 = qmn * kmn[e];
                const float p1 = qmn * kmx[e];
                const float p2 = qmx * kmn[e];
                const float p3 = qmx * kmx[e];
                acc += fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
            }
            const float sum = shelf::kernel::device::wave32_sum(acc);
            best_score = fmaxf(best_score, sum);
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

MuseGlimmerSparseConfig read_sparse_config_from_env() noexcept {
    MuseGlimmerSparseConfig c{};
    c.prefill_enabled = parse_env_bool("SHELF_MUSE_GLIMMER_SPARSE_PREFILL", false);
    c.decode_enabled = parse_env_bool("SHELF_MUSE_GLIMMER_SPARSE", false);
    c.prefill_all_pages = parse_env_bool("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_ALL_PAGES", false);
    const char* metric = std::getenv("SHELF_MUSE_GLIMMER_SPARSE_METRIC");
    c.use_centroid = (metric == nullptr || std::strcmp(metric, "quest") != 0);
    c.top_p_eps = parse_env_f32("SHELF_MUSE_GLIMMER_SPARSE_TOP_P_EPS", 0.01f);
    c.prefill_min_context = parse_env_u32("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_MIN_CTX", 8192u);
    c.prefill_sink_pages = parse_env_u32("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_SINK_PAGES", 4u);
    c.prefill_local_pages = parse_env_u32("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_LOCAL_PAGES", 64u);
    c.prefill_chunk_topk_pages = parse_env_u32_opt(
        "SHELF_MUSE_GLIMMER_SPARSE_PREFILL_CHUNK_TOPK", 256u, c.prefill_chunk_topk_explicit);
    c.prefill_tile_topk_pages = parse_env_u32_opt(
        "SHELF_MUSE_GLIMMER_SPARSE_PREFILL_TILE_TOPK", 128u, c.prefill_tile_topk_explicit);
    c.prefill_full_final_chunk = parse_env_bool("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_FULL_FINAL_CHUNK", true);
    c.prefill_full_tail_tokens = parse_env_u32("SHELF_MUSE_GLIMMER_SPARSE_PREFILL_FULL_TAIL", 0u);
    c.decode_min_context = parse_env_u32("SHELF_MUSE_GLIMMER_SPARSE_MIN_CTX", 4096u);
    c.decode_sink_pages = parse_env_u32("SHELF_MUSE_GLIMMER_SPARSE_SINK_PAGES", 4u);
    c.decode_local_pages = parse_env_u32("SHELF_MUSE_GLIMMER_SPARSE_LOCAL_PAGES", 64u);
    c.decode_topk_min_pages = parse_env_u32("SHELF_MUSE_GLIMMER_SPARSE_TOPK_MIN", 32u);
    c.decode_topk_max_pages = parse_env_u32_opt(
        "SHELF_MUSE_GLIMMER_SPARSE_TOPK_MAX", 256u, c.decode_topk_max_explicit);
    return c;
}

MuseGlimmerSparseState::~MuseGlimmerSparseState() noexcept {
    (void)shutdown();
}

Status MuseGlimmerSparseState::shutdown() noexcept {
    hipError_t first_err = hipSuccess;
    free_dev(tile_compact_bits_, first_err);
    free_dev(d_chunk_active_k_, first_err);
    free_dev(chunk_selected_pages_, first_err);
    free_dev(chunk_scores_, first_err);
    free_dev(tile_scores_, first_err);
    free_dev(tile_q_radius_, first_err);
    free_dev(tile_q_max_, first_err);
    free_dev(tile_q_min_, first_err);
    free_dev(k_radius_, first_err);
    free_dev(k_centroid_, first_err);
    free_dev(k_max_, first_err);
    free_dev(k_min_, first_err);
    use_centroid_ = true;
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

Status MuseGlimmerSparseState::ensure_initialized(
    std::uint32_t num_global_layers,
    std::uint32_t kv_num_pages,
    std::uint32_t max_logical_pages,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    std::uint32_t max_prefill_rows,
    bool use_centroid) noexcept {
    if (num_global_layers == 0u || kv_num_pages == 0u || max_logical_pages == 0u ||
        q_heads == 0u || kv_heads == 0u || head_dim != kHeadDim) {
        return Status::invalid_argument("muse_glimmer sparse: invalid geometry", __FILE__, __LINE__);
    }
    const std::uint32_t need_tiles = std::max<std::uint32_t>(1u, (max_prefill_rows + kPrefillTileRows - 1u) / kPrefillTileRows);
    const std::uint32_t need_words = (max_logical_pages + 31u) / 32u;
    if (initialized() &&
        use_centroid_ == use_centroid &&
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

    hipError_t err = hipSuccess;
    if (use_centroid) {
        err = alloc_dev(k_centroid_, kv_elems);
        if (err == hipSuccess) err = alloc_dev(k_radius_, kv_head_count);
        if (err == hipSuccess) err = alloc_dev(tile_q_min_, q_tile_elems);
        if (err == hipSuccess) err = alloc_dev(tile_q_radius_, q_tile_heads);
    } else {
        err = alloc_dev(k_min_, kv_elems);
        if (err == hipSuccess) err = alloc_dev(k_max_, kv_elems);
        if (err == hipSuccess) err = alloc_dev(tile_q_min_, q_tile_elems);
        if (err == hipSuccess) err = alloc_dev(tile_q_max_, q_tile_elems);
    }
    if (err == hipSuccess) err = alloc_dev(tile_scores_, score_elems);
    if (err == hipSuccess) err = alloc_dev(chunk_scores_, max_logical_pages);
    if (err == hipSuccess) err = alloc_dev(chunk_selected_pages_, max_logical_pages);
    if (err == hipSuccess) err = alloc_dev(d_chunk_active_k_, 1u);
    if (err == hipSuccess) err = alloc_dev(tile_compact_bits_, bits_elems);
    if (err != hipSuccess) {
        (void)shutdown();
        return Status::hip_error("muse_glimmer sparse alloc", hipGetErrorString(err), __FILE__, __LINE__);
    }

    use_centroid_ = use_centroid;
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

Status launch_muse_quest_minmax_update(
    MuseGlimmerSparseState& state,
    const MuseGlimmerSparseConfig& cfg,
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

    const dim3 grid(ctx.actual_rows, kv_heads);
    if (cfg.use_centroid && state.use_centroid()) {
        muse_centroid_update_kernel<<<grid, 32u, 0, stream>>>(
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
            state.k_centroid(),
            state.k_radius());
    } else {
        muse_quest_minmax_update_kernel<<<grid, 32u, 0, stream>>>(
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
            state.k_min(),
            state.k_max());
    }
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
    if (!cfg.prefill_enabled || !state.initialized()) return Status::make_ok();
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
    if (!cfg.prefill_all_pages && cfg.prefill_full_final_chunk &&
        (ctx.actual_outputs > 0u || req.compute_logits != 0u)) {
        return Status::make_ok();
    }
    if (!cfg.prefill_all_pages && cfg.prefill_full_tail_tokens > 0u &&
        ctx.actual_rows <= cfg.prefill_full_tail_tokens) {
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
    const std::uint32_t dyn_chunk_topk = cfg.prefill_chunk_topk_explicit
        ? cfg.prefill_chunk_topk_pages
        : std::clamp(far_pages / 32u, cfg.prefill_chunk_topk_pages, 1024u);
    const std::uint32_t dyn_tile_topk = cfg.prefill_tile_topk_explicit
        ? cfg.prefill_tile_topk_pages
        : std::clamp(far_pages / 64u, cfg.prefill_tile_topk_pages, 512u);
    const std::uint32_t chunk_topk = cfg.prefill_all_pages ? total_vis_pages : dyn_chunk_topk;
    const std::uint32_t tile_topk = cfg.prefill_all_pages ? total_vis_pages : dyn_tile_topk;
    const std::uint32_t protected_pages =
        sink_pages + (total_vis_pages > local_begin_chunk ? (total_vis_pages - local_begin_chunk) : 0u);
    const std::uint32_t max_selected_pages = cfg.prefill_all_pages
        ? total_vis_pages
        : std::min(total_vis_pages, protected_pages + std::min(far_pages, chunk_topk));
    const std::uint32_t compact_words = (max_selected_pages + 31u) / 32u;
    if (compact_words == 0u || compact_words > state.max_compact_words()) {
        return Status::make_ok();
    }

    if (!cfg.prefill_all_pages && far_pages > chunk_topk) {
        const std::uint32_t far_groups = (far_pages + 3u) / 4u;
        if (cfg.use_centroid && state.use_centroid()) {
            muse_centroid_prefill_qbounds_kernel<<<dim3(num_tiles, q_heads), kHeadDim, 0, stream>>>(
                q_ready, q_row_stride, ctx.actual_rows, q_heads,
                state.tile_q_min(), state.tile_q_radius());
            const hipError_t err_q = hipGetLastError();
            if (err_q != hipSuccess) {
                return Status::hip_error("muse_centroid_prefill_qbounds_kernel", hipGetErrorString(err_q),
                                         __FILE__, __LINE__);
            }
            muse_centroid_prefill_score_kernel<<<dim3(num_tiles, far_groups), 128u, 0, stream>>>(
                state.tile_q_min(),
                state.tile_q_radius(),
                state.k_centroid(),
                state.k_radius(),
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
                return Status::hip_error("muse_centroid_prefill_score_kernel", hipGetErrorString(err_sc),
                                         __FILE__, __LINE__);
            }
        } else {
            muse_quest_prefill_qbounds_kernel<<<dim3(num_tiles, q_heads), kHeadDim, 0, stream>>>(
                q_ready, q_row_stride, ctx.actual_rows, q_heads,
                state.tile_q_min(), state.tile_q_max());
            const hipError_t err_q = hipGetLastError();
            if (err_q != hipSuccess) {
                return Status::hip_error("muse_quest_prefill_qbounds_kernel", hipGetErrorString(err_q),
                                         __FILE__, __LINE__);
            }

            muse_quest_prefill_score_kernel<<<dim3(num_tiles, far_groups), 128u, 0, stream>>>(
                state.tile_q_min(),
                state.tile_q_max(),
                state.k_min(),
                state.k_max(),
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
                return Status::hip_error("muse_quest_prefill_score_kernel", hipGetErrorString(err_sc),
                                         __FILE__, __LINE__);
            }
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
        cfg.prefill_all_pages ? 1u : 0u,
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
        cfg.prefill_all_pages ? 1u : 0u,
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
