#include <shelf/kernels/optimized/linear/config.h>
#include <shelf/kernels/fused/moe/router.h>
#include <shelf/runtime/program/device_program.h>
#if defined(SHELF_GPU_MCU_HSACO)
#include <shelf/runtime/gpu_mcu/infrastructure/mcu_chain.h>
#include <shelf/runtime/gpu_mcu/workers/moe_exl3_abi.h>
#endif

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace shelf::kernel {
namespace {

constexpr uint32_t kRouterThreads = 64u;
constexpr uint32_t kRouterWaves = kRouterThreads >> 5u;
constexpr uint32_t kRouterWave32Threads = 256u;
constexpr uint32_t kRouterWave32Rows = kRouterWave32Threads >> 5u;
constexpr uint32_t kRouterMaxPerThread = kMoeRouterMaxExperts / kRouterThreads;
constexpr uint32_t kScanThreads = 256u;
constexpr uint32_t kGroupRows = kMxfp4GemmRowTile;

__device__ __forceinline__ bool better_pair(float a_val, int32_t a_idx, float b_val, int32_t b_idx) {
    return a_val > b_val || (a_val == b_val && a_idx < b_idx);
}

__global__ void __launch_bounds__(kRouterWave32Threads) moe_router_wave32_kernel(
    const float* __restrict__ logits,
    uint32_t logits_row_stride,
    int32_t* __restrict__ sel_expert,
    float* __restrict__ sel_weight,
    uint32_t* __restrict__ tile_counts,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    uint32_t tiles,
    uint32_t expert_begin,
    uint32_t owned_experts,
    uint32_t* error_word,
    uint32_t* route_freq) {
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t = blockIdx.x * kRouterWave32Rows + warp;
    if (t >= rows) return;

    const float* row = logits + static_cast<size_t>(t) * logits_row_stride;
    float v[8];
    uint32_t idx[8];
    uint32_t n = 0u;
    uint32_t non_finite = 0u;
    float best = -INFINITY;
    for (uint32_t e = lane; e < experts; e += 32u) {
        const float raw = row[e];
        const bool finite = isfinite(raw);
        if (!finite) ++non_finite;
        const float x = finite ? raw : -INFINITY;
        idx[n] = e;
        v[n] = x;
        ++n;
        if (x > best) best = x;
    }

    if (__ballot(non_finite != 0u) != 0ULL && lane == 0u && error_word != nullptr) {
        atomicCAS(error_word,
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        best = fmaxf(best, __shfl_xor_sync(0xffffffffULL, best, off));
    const float row_max = isfinite(best) ? best : 0.0f;

    float lo = 0.0f;
    float hi = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        v[i] = expf(v[i] - row_max);
        if ((i & 1u) == 0u) lo += v[i];
        else hi += v[i];
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        lo += __shfl_xor_sync(0xffffffffULL, lo, off);
        hi += __shfl_xor_sync(0xffffffffULL, hi, off);
    }
    const float sum = __shfl_sync(0xffffffffULL, lo + hi, 0);
    const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
    for (uint32_t i = 0u; i < n; ++i) v[i] *= inv_sum;

    int32_t win_idx = 0;
    float win_val = 0.0f;
    float sel_sum = 0.0f;
    for (uint32_t j = 0u; j < top_k; ++j) {
        float lv = -1.0f;
        int32_t li = static_cast<int32_t>(kMoeRouterMaxExperts);
        for (uint32_t i = 0u; i < n; ++i) {
            if (v[i] > lv || (v[i] == lv && idx[i] < static_cast<uint32_t>(li))) {
                lv = v[i];
                li = static_cast<int32_t>(idx[i]);
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor_sync(0xffffffffULL, lv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffULL, li, off);
            if (better_pair(ov, oi, lv, li)) {
                lv = ov;
                li = oi;
            }
        }
        if (lane == j) {
            win_idx = li;
            win_val = lv;
        }
        sel_sum += lv;
        for (uint32_t i = 0u; i < n; ++i) {
            if (static_cast<int32_t>(idx[i]) == li) v[i] = -1.0f;
        }
    }

    if (lane < top_k) {
        const uint32_t tile = t / kMoeSlotTileTokens;
        const bool owned = static_cast<uint32_t>(win_idx) >= expert_begin &&
                           static_cast<uint32_t>(win_idx) < expert_begin + owned_experts;
        const float w = sel_sum > 0.0f ? win_val / sel_sum : 0.0f;
        sel_expert[static_cast<size_t>(t) * top_k + lane] =
            owned ? win_idx - static_cast<int32_t>(expert_begin) : kMoeSlotNotOwned;
        sel_weight[static_cast<size_t>(t) * top_k + lane] = w;
        if (owned) {
            const uint32_t local = static_cast<uint32_t>(win_idx - expert_begin);
            atomicAdd(&tile_counts[static_cast<size_t>(local) * tiles + tile], 1u);
            if (route_freq != nullptr) atomicAdd(&route_freq[local], 1u);
        }
    }
}

__global__ void __launch_bounds__(kRouterThreads) moe_router_kernel(
    const float* __restrict__ logits,
    uint32_t logits_row_stride,
    int32_t* __restrict__ sel_expert,
    float* __restrict__ sel_weight,
    uint32_t* __restrict__ tile_counts,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    uint32_t tiles,
    uint32_t expert_begin,
    uint32_t owned_experts,
    uint32_t* error_word,
    uint32_t* route_freq) {
    const uint32_t t = blockIdx.x;
    if (t >= rows)
        return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;

    const float* row = logits + static_cast<size_t>(t) * logits_row_stride;
    float v[kRouterMaxPerThread];
    uint32_t idx[kRouterMaxPerThread];
    uint32_t n = 0u;
    uint32_t non_finite = 0u;
    float best = -INFINITY;
    for (uint32_t e = tid; e < experts; e += kRouterThreads) {
        // A non-finite logit is a numeric anomaly, and this row is reported for it. It may not
        // win the selection either: a winner taken from NaN probabilities falls back to the
        // search sentinel, and an expert index outside [0, experts) walks the plan arrays and
        // the scatter past their capacity.
        const float raw = row[e];
        const bool finite = isfinite(raw);
        if (!finite)
            ++non_finite;
        const float x = finite ? raw : -INFINITY;
        idx[n] = e;
        v[n] = x;
        ++n;
        if (x > best)
            best = x;
    }

    __shared__ float s_val[kRouterWaves];
    __shared__ float wave_max[kRouterWaves];
    __shared__ float wave_sum[kRouterWaves];
    __shared__ int32_t s_idx[kRouterWaves];
    __shared__ uint32_t s_non_finite[kRouterWaves];
    __shared__ int32_t s_win_idx[kMoeRouterMaxTopK];
    __shared__ float s_win_val[kMoeRouterMaxTopK];

    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        non_finite += __shfl_xor_sync(0xffffffffULL, non_finite, off);
    if (lane == 0u)
        s_non_finite[wave] = non_finite;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        best = fmaxf(best, __shfl_xor_sync(0xffffffffULL, best, off));
    if (lane == 0u)
        wave_max[wave] = best;
    __syncthreads();
    uint32_t row_non_finite = s_non_finite[0];
    #pragma unroll
    for (uint32_t w = 1u; w < kRouterWaves; ++w)
        row_non_finite += s_non_finite[w];
    if (row_non_finite != 0u && tid == 0u && error_word != nullptr) {
        atomicCAS(error_word,
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
    }
    float row_max = wave_max[0];
    #pragma unroll
    for (uint32_t w = 1u; w < kRouterWaves; ++w)
        if (wave_max[w] > row_max)
            row_max = wave_max[w];
    if (!isfinite(row_max))
        row_max = 0.0f;

    float sum = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        v[i] = expf(v[i] - row_max);
        sum += v[i];
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        sum += __shfl_xor_sync(0xffffffffULL, sum, off);
    if (lane == 0u)
        wave_sum[wave] = sum;
    __syncthreads();
    float row_sum = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kRouterWaves; ++w)
        row_sum += wave_sum[w];
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    for (uint32_t i = 0u; i < n; ++i)
        v[i] *= inv_sum;

    const uint32_t tile = t / kMoeSlotTileTokens;
    for (uint32_t j = 0u; j < top_k; ++j) {
        float lv = -1.0f;
        int32_t li = static_cast<int32_t>(kMoeRouterMaxExperts);
        for (uint32_t i = 0u; i < n; ++i) {
            if (v[i] > lv || (v[i] == lv && idx[i] < static_cast<uint32_t>(li))) {
                lv = v[i];
                li = static_cast<int32_t>(idx[i]);
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor_sync(0xffffffffULL, lv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffULL, li, off);
            if (better_pair(ov, oi, lv, li)) {
                lv = ov;
                li = oi;
            }
        }
        if (lane == 0u) {
            s_val[wave] = lv;
            s_idx[wave] = li;
        }
        __syncthreads();
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < kRouterWaves; ++w) {
            if (better_pair(s_val[w], s_idx[w], bv, bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        if (tid == 0u) {
            s_win_idx[j] = bi;
            s_win_val[j] = bv;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            if (static_cast<int32_t>(idx[i]) == bi)
                v[i] = -1.0f;
        }
        __syncthreads();
    }

    float sel_sum = 0.0f;
    for (uint32_t j = 0u; j < top_k; ++j)
        sel_sum += s_win_val[j];
    if (tid < top_k) {
        const int32_t e = s_win_idx[tid];
        // The weight is renormalized over the whole selection on every rank. A rank that owns
        // only part of the selection therefore contributes part of the same sum, and the
        // combine outputs of the ranks add to what one device computes.
        const bool owned = static_cast<uint32_t>(e) >= expert_begin &&
                           static_cast<uint32_t>(e) < expert_begin + owned_experts;
        const float w = sel_sum > 0.0f ? s_win_val[tid] / sel_sum : 0.0f;
        sel_expert[static_cast<size_t>(t) * top_k + tid] =
            owned ? e - static_cast<int32_t>(expert_begin) : kMoeSlotNotOwned;
        sel_weight[static_cast<size_t>(t) * top_k + tid] = w;
        if (owned) {
            const uint32_t local = static_cast<uint32_t>(e - expert_begin);
            atomicAdd(&tile_counts[static_cast<size_t>(local) * tiles + tile], 1u);
            if (route_freq != nullptr) atomicAdd(&route_freq[local], 1u);
        }
    }
}

__device__ __forceinline__ void moe_slot_scan_body(
    uint32_t* __restrict__ tile_counts,
    uint32_t* __restrict__ expert_row_begin,
    uint32_t* __restrict__ tile_base,
    uint32_t* __restrict__ expert_group_begin,
    uint32_t* __restrict__ group_expert,
    uint32_t* __restrict__ group_rows,
    uint32_t* __restrict__ group_count,
    int32_t* __restrict__ row_token,
    const int32_t* __restrict__ expert_slot,
    uint32_t* __restrict__ hit_slot,
    uint32_t* __restrict__ hit_rows,
    uint32_t* __restrict__ hit_base,
    uint32_t* __restrict__ hit_count,
    uint32_t* __restrict__ miss_slot,
    uint32_t* __restrict__ miss_rows,
    uint32_t* __restrict__ miss_base,
    uint32_t* __restrict__ miss_count,
    uint32_t* __restrict__ hit_expert_group_begin,
    uint32_t* __restrict__ miss_expert_group_begin,
    uint32_t experts,
    uint32_t tiles,
    uint32_t group_capacity) {
    const uint32_t tid = threadIdx.x;
    // thread 0 alone would serialize experts * tiles dependent loads before it can lay out
    // any row, which costs more than the scan itself at decode. Sum the per-expert totals
    // with all threads into LDS first; the layout below then only reads LDS and stores.
    __shared__ uint32_t s_total[kMoeRouterMaxExperts];
    for (uint32_t e = tid; e < experts; e += kScanThreads) {
        uint32_t expert_total = 0u;
        for (uint32_t tl = 0u; tl < tiles; ++tl)
            expert_total += tile_counts[static_cast<size_t>(e) * tiles + tl];
        s_total[e] = expert_total;
    }
    __syncthreads();
    __shared__ uint32_t s_w_rows[8];
    __shared__ uint32_t s_w_all[8];
    __shared__ uint32_t s_w_hit[8];
    __shared__ uint32_t s_w_miss[8];
    __shared__ uint32_t s_slot_hit[kMoeRouterMaxExperts];
    __shared__ uint32_t s_slot_miss[kMoeRouterMaxExperts];
    const bool split = hit_count != nullptr;
    constexpr uint32_t kPerThread = (kMoeRouterMaxExperts + kScanThreads - 1u) / kScanThreads;
    for (uint32_t e = tid; e < kMoeRouterMaxExperts; e += kScanThreads) {
        s_slot_hit[e] = ~0u;
        s_slot_miss[e] = ~0u;
    }
    uint32_t local_rows = 0u;
    uint32_t local_all = 0u;
    uint32_t local_hit = 0u;
    uint32_t local_miss = 0u;
    for (uint32_t q = 0u; q < kPerThread; ++q) {
        const uint32_t e = tid * kPerThread + q;
        if (e >= experts) break;
        const uint32_t expert_total = s_total[e];
        const uint32_t groups_here = expert_total / kGroupRows +
            (expert_total % kGroupRows != 0u ? 1u : 0u);
        const int32_t location = expert_slot != nullptr ? expert_slot[e]
                                                        : static_cast<int32_t>(e);
        local_rows += expert_total;
        local_all += groups_here;
        if (split) {
            if (location >= 0) local_hit += groups_here;
            else local_miss += groups_here;
        }
    }
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    auto wave_scan = [&](uint32_t v) -> uint32_t {
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const uint32_t n = __shfl_up_sync(0xffffffffULL, v, off);
            if (lane >= off) v += n;
        }
        return v;
    };
    const uint32_t inc_r = wave_scan(local_rows);
    const uint32_t inc_a = wave_scan(local_all);
    const uint32_t inc_h = wave_scan(local_hit);
    const uint32_t inc_m = wave_scan(local_miss);
    if (lane == 31u) {
        s_w_rows[wave] = inc_r;
        s_w_all[wave] = inc_a;
        s_w_hit[wave] = inc_h;
        s_w_miss[wave] = inc_m;
    }
    __syncthreads();
    if (wave == 0u) {
        uint32_t wr = lane < 8u ? s_w_rows[lane] : 0u;
        uint32_t wa = lane < 8u ? s_w_all[lane] : 0u;
        uint32_t wh = lane < 8u ? s_w_hit[lane] : 0u;
        uint32_t wm = lane < 8u ? s_w_miss[lane] : 0u;
        #pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t nr = __shfl_up_sync(0xffffffffULL, wr, off);
            const uint32_t na = __shfl_up_sync(0xffffffffULL, wa, off);
            const uint32_t nh = __shfl_up_sync(0xffffffffULL, wh, off);
            const uint32_t nm = __shfl_up_sync(0xffffffffULL, wm, off);
            if (lane >= off) {
                wr += nr;
                wa += na;
                wh += nh;
                wm += nm;
            }
        }
        if (lane < 8u) {
            s_w_rows[lane] = wr;
            s_w_all[lane] = wa;
            s_w_hit[lane] = wh;
            s_w_miss[lane] = wm;
        }
    }
    __syncthreads();
    uint32_t rows_off = (wave > 0u ? s_w_rows[wave - 1u] : 0u) + inc_r - local_rows;
    uint32_t group_off = (wave > 0u ? s_w_all[wave - 1u] : 0u) + inc_a - local_all;
    uint32_t hit_off = (wave > 0u ? s_w_hit[wave - 1u] : 0u) + inc_h - local_hit;
    uint32_t miss_off = (wave > 0u ? s_w_miss[wave - 1u] : 0u) + inc_m - local_miss;
    for (uint32_t q = 0u; q < kPerThread; ++q) {
        const uint32_t e = tid * kPerThread + q;
        if (e >= experts) break;
        const uint32_t expert_total = s_total[e];
        const int32_t location = expert_slot != nullptr ? expert_slot[e]
                                                        : static_cast<int32_t>(e);
        expert_row_begin[e] = rows_off;
        expert_group_begin[e] = group_off < group_capacity ? group_off : group_capacity;
        uint32_t at = rows_off;
        for (uint32_t tl = 0u; tl < tiles; ++tl) {
            tile_base[static_cast<size_t>(e) * tiles + tl] = at;
            at += tile_counts[static_cast<size_t>(e) * tiles + tl];
        }
        uint32_t gidx = group_off;
        for (uint32_t done = 0u; done < expert_total; done += kGroupRows) {
            if (gidx >= group_capacity) break;
            const uint32_t rows_here =
                expert_total - done < kGroupRows ? expert_total - done : kGroupRows;
            group_expert[gidx] = e;
            group_rows[gidx] = rows_here;
            if (split) {
                if (location >= 0) {
                    const uint32_t slot = static_cast<uint32_t>(location);
                    hit_slot[hit_off] = slot;
                    hit_rows[hit_off] = rows_here;
                    hit_base[hit_off] = gidx;
                    atomicMin(&s_slot_hit[slot], hit_off);
                    ++hit_off;
                } else {
                    const uint32_t slot = static_cast<uint32_t>(-1 - location);
                    miss_slot[miss_off] = slot;
                    miss_rows[miss_off] = rows_here;
                    miss_base[miss_off] = gidx;
                    atomicMin(&s_slot_miss[slot], miss_off);
                    ++miss_off;
                }
            }
            ++gidx;
        }
        rows_off += expert_total;
        group_off += expert_total / kGroupRows +
            (expert_total % kGroupRows != 0u ? 1u : 0u);
    }
    __syncthreads();
    for (uint32_t e = tid; e < experts; e += kScanThreads) {
        if (split) {
            if (s_slot_hit[e] != ~0u) hit_expert_group_begin[e] = s_slot_hit[e];
            if (s_slot_miss[e] != ~0u) miss_expert_group_begin[e] = s_slot_miss[e];
        }
    }
    if (tid == 0u) {
        expert_row_begin[experts] = s_w_rows[7];
        const uint32_t groups_total = s_w_all[7];
        expert_group_begin[experts] = groups_total < group_capacity ? groups_total
                                                                   : group_capacity;
        group_count[0] = expert_group_begin[experts];
        if (split) {
            hit_count[0] = s_w_hit[7];
            miss_count[0] = s_w_miss[7];
        }
    }
    __syncthreads();

    const uint32_t counts_here = experts * tiles;
    for (uint32_t c = tid; c < counts_here; c += kScanThreads) tile_counts[c] = 0u;

    const uint32_t rows_here = group_capacity * kGroupRows;
    if ((reinterpret_cast<uintptr_t>(row_token) & 15u) == 0u && (rows_here & 3u) == 0u) {
        int4* const rt4 = reinterpret_cast<int4*>(row_token);
        const uint32_t n4 = rows_here >> 2u;
        const int4 neg = make_int4(-1, -1, -1, -1);
        for (uint32_t r = tid; r < n4; r += kScanThreads) rt4[r] = neg;
    } else {
        for (uint32_t r = tid; r < rows_here; r += kScanThreads) row_token[r] = -1;
    }
}

__global__ void __launch_bounds__(kScanThreads) moe_slot_scan_kernel(
    uint32_t* __restrict__ tile_counts,
    uint32_t* __restrict__ expert_row_begin,
    uint32_t* __restrict__ tile_base,
    uint32_t* __restrict__ expert_group_begin,
    uint32_t* __restrict__ group_expert,
    uint32_t* __restrict__ group_rows,
    uint32_t* __restrict__ group_count,
    int32_t* __restrict__ row_token,
    const int32_t* __restrict__ expert_slot,
    uint32_t* __restrict__ hit_slot,
    uint32_t* __restrict__ hit_rows,
    uint32_t* __restrict__ hit_base,
    uint32_t* __restrict__ hit_count,
    uint32_t* __restrict__ miss_slot,
    uint32_t* __restrict__ miss_rows,
    uint32_t* __restrict__ miss_base,
    uint32_t* __restrict__ miss_count,
    uint32_t* __restrict__ hit_expert_group_begin,
    uint32_t* __restrict__ miss_expert_group_begin,
    uint32_t experts,
    uint32_t tiles,
    uint32_t group_capacity) {
    moe_slot_scan_body(
        tile_counts, expert_row_begin, tile_base, expert_group_begin, group_expert,
        group_rows, group_count, row_token, expert_slot, hit_slot, hit_rows, hit_base,
        hit_count, miss_slot, miss_rows, miss_base, miss_count, hit_expert_group_begin,
        miss_expert_group_begin, experts, tiles, group_capacity);
}

__device__ __forceinline__ void moe_slot_scatter_body(
    const int32_t* __restrict__ sel_expert,
    const uint32_t* __restrict__ tile_base,
    const uint32_t* __restrict__ expert_row_begin,
    const uint32_t* __restrict__ expert_group_begin,
    int32_t* __restrict__ row_token,
    int32_t* __restrict__ slot_row_of,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    uint32_t tiles) {
    const uint32_t tile = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_base[kMoeRouterMaxExperts];
    __shared__ uint32_t s_first[kMoeRouterMaxExperts];
    __shared__ uint32_t s_group[kMoeRouterMaxExperts];
    for (uint32_t e = tid; e < experts; e += blockDim.x) {
        s_base[e] = tile_base[static_cast<size_t>(e) * tiles + tile];
        s_first[e] = expert_row_begin[e];
        s_group[e] = expert_group_begin[e];
    }
    __syncthreads();

    const uint32_t t_begin = tile * kMoeSlotTileTokens;
    const uint32_t t_end = t_begin + kMoeSlotTileTokens < rows ? t_begin + kMoeSlotTileTokens : rows;
    for (uint32_t t = t_begin; t < t_end; ++t) {
        if (tid < top_k) {
            const uint32_t j = static_cast<size_t>(t) * top_k + tid;
            const int32_t sel = sel_expert[j];
            if (sel < 0) {
                slot_row_of[j] = sel;
                continue;
            }
            const uint32_t e = static_cast<uint32_t>(sel);
            const uint32_t slot = atomicAdd(&s_base[e], 1u);
            const uint32_t rank = slot - s_first[e];
            const uint32_t row = (s_group[e] + rank / kGroupRows) * kGroupRows + rank % kGroupRows;
            row_token[row] = static_cast<int32_t>(t);
            slot_row_of[j] = static_cast<int32_t>(row);
        }
    }
}

__global__ void __launch_bounds__(kRouterThreads) moe_slot_scatter_kernel(
    const int32_t* __restrict__ sel_expert,
    const uint32_t* __restrict__ tile_base,
    const uint32_t* __restrict__ expert_row_begin,
    const uint32_t* __restrict__ expert_group_begin,
    int32_t* __restrict__ row_token,
    int32_t* __restrict__ slot_row_of,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    uint32_t tiles) {
    moe_slot_scatter_body(
        sel_expert, tile_base, expert_row_begin, expert_group_begin, row_token, slot_row_of,
        rows, experts, top_k, tiles);
}

__global__ void __launch_bounds__(kScanThreads) moe_slot_scan_scatter_kernel(
    uint32_t* __restrict__ tile_counts,
    uint32_t* __restrict__ expert_row_begin,
    uint32_t* __restrict__ tile_base,
    uint32_t* __restrict__ expert_group_begin,
    uint32_t* __restrict__ group_expert,
    uint32_t* __restrict__ group_rows,
    uint32_t* __restrict__ group_count,
    int32_t* __restrict__ row_token,
    const int32_t* __restrict__ expert_slot,
    uint32_t* __restrict__ hit_slot,
    uint32_t* __restrict__ hit_rows,
    uint32_t* __restrict__ hit_base,
    uint32_t* __restrict__ hit_count,
    uint32_t* __restrict__ miss_slot,
    uint32_t* __restrict__ miss_rows,
    uint32_t* __restrict__ miss_base,
    uint32_t* __restrict__ miss_count,
    uint32_t* __restrict__ hit_expert_group_begin,
    uint32_t* __restrict__ miss_expert_group_begin,
    uint32_t experts,
    uint32_t tiles,
    uint32_t group_capacity,
    const int32_t* __restrict__ sel_expert,
    int32_t* __restrict__ slot_row_of,
    uint32_t rows,
    uint32_t top_k) {
    moe_slot_scan_body(
        tile_counts, expert_row_begin, tile_base, expert_group_begin, group_expert,
        group_rows, group_count, row_token, expert_slot, hit_slot, hit_rows, hit_base,
        hit_count, miss_slot, miss_rows, miss_base, miss_count, hit_expert_group_begin,
        miss_expert_group_begin, experts, tiles, group_capacity);
    __syncthreads();
    __shared__ uint32_t s_first[kMoeRouterMaxExperts];
    __shared__ uint32_t s_group[kMoeRouterMaxExperts];
    __shared__ uint32_t s_tbase[8][kMoeRouterMaxExperts];
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    for (uint32_t e = tid; e < experts; e += kScanThreads) {
        s_first[e] = expert_row_begin[e];
        s_group[e] = expert_group_begin[e];
    }
    __syncthreads();
    for (uint32_t tl_base = 0u; tl_base < tiles; tl_base += 8u) {
        const uint32_t tl = tl_base + wave;
        if (tl < tiles) {
            for (uint32_t e = lane; e < experts; e += 32u) {
                s_tbase[wave][e] = tile_base[static_cast<size_t>(e) * tiles + tl];
            }
        }
        __syncthreads();
        if (tl < tiles) {
            const uint32_t t_begin = tl * kMoeSlotTileTokens;
            const uint32_t t_end =
                t_begin + kMoeSlotTileTokens < rows ? t_begin + kMoeSlotTileTokens : rows;
            for (uint32_t t = t_begin; t < t_end; ++t) {
                if (lane < top_k) {
                    const size_t j = static_cast<size_t>(t) * top_k + lane;
                    const int32_t sel = sel_expert[j];
                    if (sel < 0) {
                        slot_row_of[j] = sel;
                        continue;
                    }
                    const uint32_t e = static_cast<uint32_t>(sel);
                    const uint32_t slot = atomicAdd(&s_tbase[wave][e], 1u);
                    const uint32_t rank = slot - s_first[e];
                    const uint32_t row = (s_group[e] + rank / kGroupRows) * kGroupRows + rank % kGroupRows;
                    row_token[row] = static_cast<int32_t>(t);
                    slot_row_of[j] = static_cast<int32_t>(row);
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void moe_one_row_router_body(
    const float* __restrict__ row,
    uint32_t tid,
    uint32_t experts,
    uint32_t top_k,
    uint32_t tile,
    uint32_t tiles,
    uint32_t expert_begin,
    uint32_t owned_experts,
    uint32_t* error_word,
    uint32_t* route_freq,
    int32_t* __restrict__ sel_expert,
    float* __restrict__ sel_weight,
    uint32_t* __restrict__ tile_counts,
    float* s_val,
    int32_t* s_idx,
    uint32_t* s_non_finite,
    int32_t* s_win_idx,
    float* s_win_val) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    __shared__ float wave_max[kRouterWaves];
    __shared__ float wave_sum[kRouterWaves];
    float v[kRouterMaxPerThread];
    uint32_t idx[kRouterMaxPerThread];
    uint32_t n = 0u;
    uint32_t non_finite = 0u;
    float best = -INFINITY;
    for (uint32_t e = tid; e < experts; e += kRouterThreads) {
        const float raw = row[e];
        const bool finite = isfinite(raw);
        if (!finite)
            ++non_finite;
        const float x = finite ? raw : -INFINITY;
        idx[n] = e;
        v[n] = x;
        ++n;
        if (x > best)
            best = x;
    }

    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        non_finite += __shfl_xor_sync(0xffffffffULL, non_finite, off);
    if (lane == 0u)
        s_non_finite[wave] = non_finite;
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        best = fmaxf(best, __shfl_xor_sync(0xffffffffULL, best, off));
    if (lane == 0u)
        wave_max[wave] = best;
    __syncthreads();
    uint32_t row_non_finite = s_non_finite[0];
    #pragma unroll
    for (uint32_t w = 1u; w < kRouterWaves; ++w)
        row_non_finite += s_non_finite[w];
    if (row_non_finite != 0u && tid == 0u && error_word != nullptr) {
        atomicCAS(error_word,
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
    }
    float row_max = wave_max[0];
    #pragma unroll
    for (uint32_t w = 1u; w < kRouterWaves; ++w)
        if (wave_max[w] > row_max)
            row_max = wave_max[w];
    if (!isfinite(row_max))
        row_max = 0.0f;

    float sum = 0.0f;
    for (uint32_t i = 0u; i < n; ++i) {
        v[i] = expf(v[i] - row_max);
        sum += v[i];
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        sum += __shfl_xor_sync(0xffffffffULL, sum, off);
    if (lane == 0u)
        wave_sum[wave] = sum;
    __syncthreads();
    float row_sum = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kRouterWaves; ++w)
        row_sum += wave_sum[w];
    const float inv_sum = row_sum > 0.0f ? 1.0f / row_sum : 0.0f;
    for (uint32_t i = 0u; i < n; ++i)
        v[i] *= inv_sum;

    for (uint32_t j = 0u; j < top_k; ++j) {
        float lv = -1.0f;
        int32_t li = static_cast<int32_t>(kMoeRouterMaxExperts);
        for (uint32_t i = 0u; i < n; ++i) {
            if (v[i] > lv || (v[i] == lv && idx[i] < static_cast<uint32_t>(li))) {
                lv = v[i];
                li = static_cast<int32_t>(idx[i]);
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_xor_sync(0xffffffffULL, lv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffULL, li, off);
            if (better_pair(ov, oi, lv, li)) {
                lv = ov;
                li = oi;
            }
        }
        if (lane == 0u) {
            s_val[wave] = lv;
            s_idx[wave] = li;
        }
        __syncthreads();
        float bv = s_val[0];
        int32_t bi = s_idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < kRouterWaves; ++w) {
            if (better_pair(s_val[w], s_idx[w], bv, bi)) {
                bv = s_val[w];
                bi = s_idx[w];
            }
        }
        if (tid == 0u) {
            s_win_idx[j] = bi;
            s_win_val[j] = bv;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            if (static_cast<int32_t>(idx[i]) == bi)
                v[i] = -1.0f;
        }
        __syncthreads();
    }

    float sel_sum = 0.0f;
    for (uint32_t j = 0u; j < top_k; ++j)
        sel_sum += s_win_val[j];
    if (tid < top_k) {
        const int32_t e = s_win_idx[tid];
        const bool owned = static_cast<uint32_t>(e) >= expert_begin &&
                           static_cast<uint32_t>(e) < expert_begin + owned_experts;
        const float w = sel_sum > 0.0f ? s_win_val[tid] / sel_sum : 0.0f;
        sel_expert[tid] = owned ? e - static_cast<int32_t>(expert_begin) : kMoeSlotNotOwned;
        sel_weight[tid] = w;
        if (owned) {
            const uint32_t local = static_cast<uint32_t>(e - expert_begin);
            atomicAdd(&tile_counts[static_cast<size_t>(local) * tiles + tile], 1u);
            if (route_freq != nullptr) atomicAdd(&route_freq[local], 1u);
        }
    }
}

__global__ void __launch_bounds__(kRouterThreads) moe_one_row_router_plan_kernel(
    const float* __restrict__ logits,
    uint32_t logits_row_stride,
    int32_t* __restrict__ sel_expert,
    float* __restrict__ sel_weight,
    uint32_t* __restrict__ tile_counts,
    uint32_t* __restrict__ expert_row_begin,
    uint32_t* __restrict__ tile_base,
    uint32_t* __restrict__ expert_group_begin,
    uint32_t* __restrict__ group_expert,
    uint32_t* __restrict__ group_rows,
    uint32_t* __restrict__ group_count,
    int32_t* __restrict__ row_token,
    int32_t* __restrict__ slot_row_of,
    uint32_t* __restrict__ hit_slot,
    uint32_t* __restrict__ hit_rows,
    uint32_t* __restrict__ hit_base,
    uint32_t* __restrict__ hit_count,
    uint32_t* __restrict__ hit_expert_group_begin,
    uint32_t* __restrict__ miss_count,
    uint32_t experts,
    uint32_t top_k,
    uint32_t expert_begin,
    uint32_t owned_experts,
    uint32_t group_capacity,
    uint32_t* error_word) {
    const uint32_t tid = threadIdx.x;
    (void)logits_row_stride;
    __shared__ float s_val[kRouterWaves];
    __shared__ int32_t s_idx[kRouterWaves];
    __shared__ uint32_t s_non_finite[kRouterWaves];
    __shared__ int32_t s_win_idx[kMoeRouterMaxTopK];
    __shared__ float s_win_val[kMoeRouterMaxTopK];
    moe_one_row_router_body(logits, tid, experts,
                            top_k, 0u, 1u, expert_begin, owned_experts, error_word, nullptr,
                            sel_expert, sel_weight, tile_counts, s_val, s_idx, s_non_finite,
                            s_win_idx, s_win_val);
    __syncthreads();
    __shared__ uint32_t s_sorted[kMoeRouterMaxTopK];
    __shared__ int32_t s_group_of[kMoeRouterMaxTopK];
    __shared__ uint32_t s_owned_count;
    if (tid == 0u) {
        uint32_t order[kMoeRouterMaxTopK];
        uint32_t owned_count = 0u;
        for (uint32_t j = 0u; j < top_k; ++j) {
            const uint32_t ge = static_cast<uint32_t>(s_win_idx[j]);
            if (ge >= expert_begin && ge < expert_begin + owned_experts) {
                order[owned_count++] = ge - expert_begin;
            }
        }
        for (uint32_t i = 1u; i < owned_count; ++i) {
            const uint32_t v = order[i];
            uint32_t p = i;
            while (p > 0u && order[p - 1u] > v) {
                order[p] = order[p - 1u];
                --p;
            }
            order[p] = v;
        }
        s_owned_count = owned_count;
        for (uint32_t g = 0u; g < owned_count; ++g)
            s_sorted[g] = order[g];
        for (uint32_t j = 0u; j < top_k; ++j) {
            const uint32_t ge = static_cast<uint32_t>(s_win_idx[j]);
            if (ge < expert_begin || ge >= expert_begin + owned_experts) {
                s_group_of[j] = -1;
            } else {
                const uint32_t le = ge - expert_begin;
                uint32_t g = 0u;
                while (g < owned_count && s_sorted[g] != le) ++g;
                s_group_of[j] = static_cast<int32_t>(g);
            }
        }
    }
    __syncthreads();
    const uint32_t owned_count = s_owned_count;
    for (uint32_t e = tid; e < owned_experts; e += kRouterThreads) {
        uint32_t before = 0u;
        for (uint32_t g = 0u; g < owned_count; ++g)
            if (s_sorted[g] < e) ++before;
        expert_row_begin[e] = before;
        tile_base[e] = before;
        expert_group_begin[e] = before < group_capacity ? before : group_capacity;
        tile_counts[e] = 0u;
    }
    if (tid == 0u) {
        expert_row_begin[owned_experts] = owned_count;
        expert_group_begin[owned_experts] =
            owned_count < group_capacity ? owned_count : group_capacity;
        group_count[0] = owned_count;
        hit_count[0] = owned_count;
        miss_count[0] = 0u;
        for (uint32_t g = 0u; g < owned_count; ++g) {
            group_expert[g] = s_sorted[g];
            group_rows[g] = 1u;
            hit_slot[g] = s_sorted[g];
            hit_rows[g] = 1u;
            hit_base[g] = g;
            hit_expert_group_begin[s_sorted[g]] = g;
        }
        for (uint32_t j = 0u; j < top_k; ++j) {
            slot_row_of[j] = s_group_of[j] >= 0
                ? static_cast<int32_t>(static_cast<uint32_t>(s_group_of[j]) * kGroupRows)
                : -1;
        }
    }
    for (uint32_t r = tid; r < group_capacity * kGroupRows; r += kRouterThreads)
        row_token[r] = -1;
    __syncthreads();
    if (tid == 0u) {
        for (uint32_t g = 0u; g < owned_count; ++g)
            row_token[g * kGroupRows] = 0;
    }
}

template <unsigned Threads, unsigned MaxOwned = 128u>
__global__ void __launch_bounds__(Threads) moe_decode_plan_512_ep_kernel(
    const float* __restrict__ logits, uint32_t stride, MoePlanArrays p, uint32_t rows,
    uint32_t expert_begin, uint32_t owned_experts, uint32_t top_k, uint32_t capacity,
    uint32_t* error_word, uint32_t* route_freq) {
    constexpr unsigned kOwnedWaves = MaxOwned / 32u;
    const unsigned tid = threadIdx.x;
    const unsigned lane = tid & 31u;
    const unsigned token = tid >> 5u;
    __shared__ unsigned masks[MaxOwned];
    __shared__ unsigned first_group[MaxOwned];
    __shared__ unsigned wave_rows[kOwnedWaves];
    __shared__ unsigned wave_groups[kOwnedWaves];
    __shared__ int32_t selected[16 * kMoeRouterMaxTopK];
    if (tid < MaxOwned) masks[tid] = 0u;
    for (unsigned r = tid; r < capacity; r += Threads) p.row_token[r] = -1;
    __syncthreads();
    if (token < rows) {
        float x[16];
        float peak = -INFINITY;
        unsigned invalid = 0u;
        const float* row_ptr = logits + static_cast<size_t>(token) * stride;
#pragma unroll
        for (unsigned j = 0u; j < 16u; ++j) {
            const float v = row_ptr[j * 32u + lane];
            invalid |= !isfinite(v);
            x[j] = isfinite(v) ? v : -INFINITY;
            peak = fmaxf(peak, x[j]);
        }
        if (__ballot(invalid) && lane == 0u && error_word != nullptr) {
            atomicCAS(error_word, static_cast<unsigned>(runtime::ProgramStatus::COMPLETE),
                      static_cast<unsigned>(runtime::ProgramStatus::NUMERIC_ERROR));
        }
#pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1u) peak = fmaxf(peak, __shfl_xor(peak, off));
        if (!isfinite(peak)) peak = 0.0f;
        float lo = 0.0f;
        float hi = 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 16u; j += 2u) {
            x[j] = expf(x[j] - peak);
            x[j + 1u] = expf(x[j + 1u] - peak);
            lo += x[j];
            hi += x[j + 1u];
        }
#pragma unroll
        for (unsigned off = 16u; off > 0u; off >>= 1u) {
            lo += __shfl_xor(lo, off);
            hi += __shfl_xor(hi, off);
        }
        const float sum = __shfl(lo + hi, 0);
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
        for (unsigned j = 0u; j < 16u; ++j) x[j] *= inv;
        float chosen_sum = 0.0f;
        float weight = 0.0f;
        unsigned expert = 0u;
        for (unsigned k = 0u; k < top_k; ++k) {
            float best = -1.0f;
#pragma unroll
            for (unsigned j = 0u; j < 16u; ++j) best = fmaxf(best, x[j]);
#pragma unroll
            for (unsigned off = 16u; off > 0u; off >>= 1u) best = fmaxf(best, __shfl_xor(best, off));
            unsigned idx = 512u;
#pragma unroll
            for (unsigned j = 0u; j < 16u; ++j) {
                if (x[j] == best) idx = min(idx, j * 32u + lane);
            }
#pragma unroll
            for (unsigned off = 16u; off > 0u; off >>= 1u) idx = min(idx, __shfl_xor(idx, off));
#pragma unroll
            for (unsigned j = 0u; j < 16u; ++j) {
                if (idx == j * 32u + lane) x[j] = -1.0f;
            }
            chosen_sum += best;
            if (lane == k) {
                expert = idx;
                weight = best;
            }
        }
        if (lane < top_k) {
            const unsigned slot = token * top_k + lane;
            const bool owned = expert >= expert_begin && expert < expert_begin + owned_experts;
            const int32_t local = owned ? static_cast<int32_t>(expert - expert_begin) : kMoeSlotNotOwned;
            selected[slot] = local;
            p.sel_expert[slot] = local;
            p.sel_weight[slot] = chosen_sum > 0.0f ? weight / chosen_sum : 0.0f;
            if (owned) {
                atomicOr(&masks[local], 1u << token);
            }
        }
    }
    __syncthreads();
    unsigned n = 0u;
    unsigned row = 0u;
    unsigned group = 0u;
    if (tid < MaxOwned) {
        n = tid < owned_experts ? __popc(masks[tid]) : 0u;
        const unsigned active = __ballot(n != 0u);
        row = n;
#pragma unroll
        for (unsigned off = 1u; off < 32u; off <<= 1u) {
            const unsigned other = __shfl_up(row, off);
            if (lane >= off) row += other;
        }
        if (lane == 31u) {
            wave_rows[token] = row;
            wave_groups[token] = __popc(active);
        }
        row -= n;
        group = __popc(active & ((1u << lane) - 1u));
    }
    __syncthreads();
    if (tid < owned_experts) {
        for (unsigned w = 0u; w < token; ++w) {
            row += wave_rows[w];
            group += wave_groups[w];
        }
        first_group[tid] = group;
        p.expert_row_begin[tid] = p.tile_base[tid] = row;
        p.expert_group_begin[tid] = group;
        p.tile_counts[tid] = 0u;
        if (n != 0u) {
            p.group_rows[group] = p.hit_rows[group] = n;
            p.hit_slot[group] = p.group_expert[group] = tid;
            p.hit_base[group] = p.hit_expert_group_begin[tid] = group;
            if (route_freq != nullptr) atomicAdd(route_freq + tid, n);
        }
        if (tid + 1u == owned_experts) {
            p.expert_row_begin[owned_experts] = row + n;
            p.expert_group_begin[owned_experts] = *p.group_count = *p.hit_count = group + (n != 0u);
            *p.miss_count = 0u;
        }
    }
    __syncthreads();
    for (unsigned idx = tid; idx < rows * top_k; idx += Threads) {
        const int32_t e = selected[idx];
        if (e < 0) {
            p.slot_row_of[idx] = -1;
        } else {
            const unsigned t = idx / top_k;
            const unsigned r =
                first_group[e] * kGroupRows + __popc(masks[e] & ((1u << t) - 1u));
            p.row_token[r] = static_cast<int32_t>(t);
            p.slot_row_of[idx] = static_cast<int32_t>(r);
        }
    }
}

template<unsigned Threads>
__device__ __forceinline__ void moe_decode_plan_body(
    const float* logits, uint32_t stride, MoePlanArrays p, uint32_t rows,
    uint32_t capacity, uint32_t* error_word, uint32_t* route_freq) {
    const unsigned tid = threadIdx.x, lane = tid % 32u, token = tid / 32u;
    __shared__ unsigned masks[256], first_group[256], wave_rows[8], wave_groups[8];
    __shared__ unsigned selected[16 * 8];
    if (tid < 256) masks[tid] = 0;
    for (unsigned r = tid; r < capacity; r += Threads) p.row_token[r] = -1;
    __syncthreads();
    if (token < rows) {
        float x[8], peak = -INFINITY;
        unsigned invalid = 0;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) {
            const float v = logits[token * size_t(stride) + j * 32 + lane];
            invalid |= !isfinite(v);
            x[j] = isfinite(v) ? v : -INFINITY;
            peak = fmaxf(peak, x[j]);
        }
        if (__ballot(invalid) && lane == 0 && error_word)
            atomicCAS(error_word, static_cast<unsigned>(runtime::ProgramStatus::COMPLETE),
                      static_cast<unsigned>(runtime::ProgramStatus::NUMERIC_ERROR));
        #pragma unroll
        for (unsigned off = 16; off; off >>= 1) peak = fmaxf(peak, __shfl_xor(peak, off));
        if (!isfinite(peak)) peak = 0;
        float lo = 0, hi = 0;
        #pragma unroll
        for (unsigned j = 0; j < 8; j += 2) {
            x[j] = expf(x[j] - peak);
            x[j+1] = expf(x[j+1] - peak);
            lo += x[j];
            hi += x[j+1];
        }
        #pragma unroll
        for (unsigned off = 16; off; off >>= 1) {
            lo += __shfl_xor(lo, off);
            hi += __shfl_xor(hi, off);
        }
        const float sum = __shfl(lo + hi, 0);
        const float inv = sum > 0 ? 1.f / sum : 0.f;
        #pragma unroll
        for (unsigned j = 0; j < 8; ++j) x[j] *= inv;
        float chosen_sum = 0, weight = 0;
        unsigned expert = 0;
        for (unsigned k = 0; k < 8; ++k) {
            float best = -1.f;
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) best = fmaxf(best, x[j]);
            #pragma unroll
            for (unsigned off = 16; off; off >>= 1) best = fmaxf(best, __shfl_xor(best, off));
            unsigned idx = 256;
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) if (x[j] == best) idx = min(idx, j * 32 + lane);
            #pragma unroll
            for (unsigned off = 16; off; off >>= 1) idx = min(idx, __shfl_xor(idx, off));
            #pragma unroll
            for (unsigned j = 0; j < 8; ++j) if (idx == j * 32 + lane) x[j] = -1.f;
            chosen_sum += best;
            if (lane == k) { expert = idx; weight = best; }
        }
        if (lane < 8) {
            const unsigned slot = token * 8 + lane;
            selected[slot] = expert;
            p.sel_expert[slot] = expert;
            p.sel_weight[slot] = chosen_sum > 0 ? weight / chosen_sum : 0;
            atomicOr(&masks[expert], 1u << token);
        }
    }
    __syncthreads();
    unsigned n = 0, row = 0, group = 0;
    if (tid < 256) {
        n = __popc(masks[tid]);
        const unsigned active = __ballot(n != 0);
        row = n;
        #pragma unroll
        for (unsigned off = 1; off < 32; off <<= 1) {
            unsigned other = __shfl_up(row, off);
            if (lane >= off) row += other;
        }
        if (lane == 31) {
            wave_rows[token] = row;
            wave_groups[token] = __popc(active);
        }
        row -= n;
        group = __popc(active & ((1u << lane) - 1));
    }
    __syncthreads();
    if (tid < 256) {
        for (unsigned w = 0; w < token; ++w) { row += wave_rows[w]; group += wave_groups[w]; }
        first_group[tid] = group;
        p.expert_row_begin[tid] = p.tile_base[tid] = row;
        p.expert_group_begin[tid] = group;
        if (n) {
            p.group_rows[group] = p.hit_rows[group] = n;
            p.hit_slot[group] = p.group_expert[group] = tid;
            p.hit_base[group] = p.hit_expert_group_begin[tid] = group;
            if (route_freq) atomicAdd(route_freq + tid, n);
        }
        if (tid == 255) {
            p.expert_row_begin[256] = row + n;
            p.expert_group_begin[256] = *p.group_count = *p.hit_count = group + (n != 0);
            *p.miss_count = 0;
        }
    }
    __syncthreads();
    if (tid < rows * 8) {
        const unsigned e = selected[tid], t = tid / 8;
        const unsigned r = first_group[e] * kGroupRows + __popc(masks[e] & ((1u << t) - 1));
        p.row_token[r] = t;
        p.slot_row_of[tid] = r;
    }
}

template<unsigned Threads>
__global__ void __launch_bounds__(Threads) moe_decode_plan_kernel(
    const float* logits, uint32_t stride, MoePlanArrays p, uint32_t rows,
    uint32_t capacity, uint32_t* error_word, uint32_t* route_freq) {
    moe_decode_plan_body<Threads>(logits, stride, p, rows, capacity, error_word, route_freq);
}

}  // namespace

#if defined(SHELF_GPU_MCU_HSACO)
extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_moe_decode_plan_256(
    const ::shelf::runtime::gpu_mcu::McuMoeDecodePlanArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    moe_decode_plan_body<256>(args->logits, args->stride, args->plan, args->rows,
                              args->capacity, args->error_word, args->route_freq);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}

extern "C" __global__ __launch_bounds__(512) void shelf_gpu_mcu_moe_decode_plan_512(
    const ::shelf::runtime::gpu_mcu::McuMoeDecodePlanArgs* args) {
    ::shelf::runtime::gpu_mcu::mcu_chain_wait<true>();
    moe_decode_plan_body<512>(args->logits, args->stride, args->plan, args->rows,
                              args->capacity, args->error_word, args->route_freq);
    ::shelf::runtime::gpu_mcu::mcu_chain_done();
}
#endif

hipError_t launch_moe_decode_plan(const float* logits, uint32_t stride, MoePlanArrays p,
                                  uint32_t rows, uint32_t* error_word, uint32_t* route_freq,
                                  hipStream_t stream) {
    if (rows == 0 || rows > 16 || stride < 256 || logits == nullptr) return hipErrorInvalidValue;
    const unsigned capacity = moe_group_row_capacity(rows, 256, 8);
    if (rows <= 8)
        moe_decode_plan_kernel<256><<<1, 256, 0, stream>>>(logits, stride, p, rows, capacity, error_word, route_freq);
    else
        moe_decode_plan_kernel<512><<<1, 512, 0, stream>>>(logits, stride, p, rows, capacity, error_word, route_freq);
    return hipGetLastError();
}

hipError_t launch_moe_decode_plan_512_ep(const float* logits, uint32_t stride, MoePlanArrays p,
                                         uint32_t rows, uint32_t expert_begin,
                                         uint32_t owned_experts, uint32_t top_k,
                                         uint32_t* error_word, uint32_t* route_freq,
                                         hipStream_t stream) {
    if (rows == 0u || rows > 16u || stride < 512u || logits == nullptr) return hipErrorInvalidValue;
    if (owned_experts == 0u || owned_experts > 512u || expert_begin > 512u - owned_experts) {
        return hipErrorInvalidValue;
    }
    if (top_k == 0u || top_k > kMoeRouterMaxTopK) return hipErrorInvalidValue;
    const unsigned capacity = moe_group_row_capacity(rows, owned_experts, top_k);
    if (owned_experts > 128u) {
        moe_decode_plan_512_ep_kernel<512u, 512u><<<1u, 512u, 0, stream>>>(
            logits, stride, p, rows, expert_begin, owned_experts, top_k, capacity,
            error_word, route_freq);
    } else if (rows <= 8u) {
        moe_decode_plan_512_ep_kernel<256u, 128u><<<1u, 256u, 0, stream>>>(
            logits, stride, p, rows, expert_begin, owned_experts, top_k, capacity,
            error_word, route_freq);
    } else {
        moe_decode_plan_512_ep_kernel<512u, 128u><<<1u, 512u, 0, stream>>>(
            logits, stride, p, rows, expert_begin, owned_experts, top_k, capacity,
            error_word, route_freq);
    }
    return hipGetLastError();
}

hipError_t launch_moe_router(
    const float* logits,
    uint32_t logits_row_stride,
    int32_t* sel_expert,
    float* sel_weight,
    uint32_t* tile_counts,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    uint32_t expert_begin,
    uint32_t owned_experts,
    uint32_t* error_word,
    hipStream_t stream,
    uint32_t* route_freq) {
    if (logits == nullptr || sel_expert == nullptr || sel_weight == nullptr || tile_counts == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || experts == 0u || experts > kMoeRouterMaxExperts)
        return hipErrorInvalidValue;
    if (top_k == 0u || top_k > kMoeRouterMaxTopK || top_k > experts)
        return hipErrorInvalidValue;
    if (owned_experts == 0u || owned_experts > experts)
        return hipErrorInvalidValue;
    if (expert_begin > experts - owned_experts)
        return hipErrorInvalidValue;
    if (logits_row_stride < experts)
        return hipErrorInvalidValue;
    const uint32_t tiles = moe_slot_tile_count(rows);
    if (experts <= 256u && top_k <= 32u) {
        const uint32_t blocks = 1u + (rows - 1u) / kRouterWave32Rows;
        moe_router_wave32_kernel<<<blocks, kRouterWave32Threads, 0, stream>>>(
            logits, logits_row_stride, sel_expert, sel_weight, tile_counts, rows, experts, top_k,
            tiles, expert_begin, owned_experts, error_word, route_freq);
        return hipGetLastError();
    }
    moe_router_kernel<<<rows, kRouterThreads, 0, stream>>>(
        logits, logits_row_stride, sel_expert, sel_weight, tile_counts, rows, experts, top_k,
        tiles, expert_begin, owned_experts, error_word, route_freq);
    return hipGetLastError();
}

hipError_t launch_moe_slot_scan_split(
    uint32_t* tile_counts,
    uint32_t* expert_row_begin,
    uint32_t* tile_base,
    uint32_t* expert_group_begin,
    uint32_t* group_expert,
    uint32_t* group_rows,
    uint32_t* group_count,
    int32_t* row_token,
    const int32_t* expert_slot,
    uint32_t* hit_slot,
    uint32_t* hit_rows,
    uint32_t* hit_base,
    uint32_t* hit_count,
    uint32_t* miss_slot,
    uint32_t* miss_rows,
    uint32_t* miss_base,
    uint32_t* miss_count,
    uint32_t* hit_expert_group_begin,
    uint32_t* miss_expert_group_begin,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    hipStream_t stream) {
    if (tile_counts == nullptr || expert_row_begin == nullptr || tile_base == nullptr ||
        expert_group_begin == nullptr || group_expert == nullptr || group_rows == nullptr ||
        group_count == nullptr || row_token == nullptr || hit_slot == nullptr ||
        hit_rows == nullptr || hit_base == nullptr || hit_count == nullptr ||
        miss_slot == nullptr || miss_rows == nullptr || miss_base == nullptr ||
        miss_count == nullptr)
        return hipErrorInvalidValue;
    if (hit_count != nullptr &&
        (hit_expert_group_begin == nullptr || miss_expert_group_begin == nullptr))
        return hipErrorInvalidValue;
    if (rows == 0u || experts == 0u || experts > kMoeRouterMaxExperts)
        return hipErrorInvalidValue;
    if (top_k == 0u || top_k > kMoeRouterMaxTopK || top_k > experts)
        return hipErrorInvalidValue;
    const uint32_t tiles = moe_slot_tile_count(rows);
    const uint32_t group_capacity = moe_group_count_upper_bound(rows, experts, top_k);
    moe_slot_scan_kernel<<<1, kScanThreads, 0, stream>>>(
        tile_counts, expert_row_begin, tile_base, expert_group_begin, group_expert, group_rows,
        group_count, row_token, expert_slot, hit_slot, hit_rows, hit_base, hit_count,
        miss_slot, miss_rows, miss_base, miss_count, hit_expert_group_begin,
        miss_expert_group_begin, experts, tiles, group_capacity);
    return hipGetLastError();
}

hipError_t launch_moe_slot_scan(
    uint32_t* tile_counts,
    uint32_t* expert_row_begin,
    uint32_t* tile_base,
    uint32_t* expert_group_begin,
    uint32_t* group_expert,
    uint32_t* group_rows,
    uint32_t* group_count,
    int32_t* row_token,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    hipStream_t stream) {
    if (tile_counts == nullptr || expert_row_begin == nullptr || tile_base == nullptr ||
        expert_group_begin == nullptr || group_expert == nullptr || group_rows == nullptr ||
        group_count == nullptr || row_token == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || experts == 0u || experts > kMoeRouterMaxExperts)
        return hipErrorInvalidValue;
    if (top_k == 0u || top_k > kMoeRouterMaxTopK || top_k > experts)
        return hipErrorInvalidValue;
    const uint32_t tiles = moe_slot_tile_count(rows);
    const uint32_t group_capacity = moe_group_count_upper_bound(rows, experts, top_k);
    moe_slot_scan_kernel<<<1, kScanThreads, 0, stream>>>(
        tile_counts, expert_row_begin, tile_base, expert_group_begin, group_expert, group_rows,
        group_count, row_token, nullptr, nullptr, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, experts, tiles, group_capacity);
    return hipGetLastError();
}

hipError_t launch_moe_slot_scatter(
    const int32_t* sel_expert,
    const uint32_t* tile_base,
    const uint32_t* expert_row_begin,
    const uint32_t* expert_group_begin,
    int32_t* row_token,
    int32_t* slot_row_of,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    hipStream_t stream) {
    if (sel_expert == nullptr || tile_base == nullptr || expert_row_begin == nullptr ||
        expert_group_begin == nullptr || row_token == nullptr || slot_row_of == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || experts == 0u || experts > kMoeRouterMaxExperts)
        return hipErrorInvalidValue;
    if (top_k == 0u || top_k > kMoeRouterMaxTopK || top_k > experts)
        return hipErrorInvalidValue;
    const uint32_t tiles = moe_slot_tile_count(rows);
    moe_slot_scatter_kernel<<<tiles, kRouterThreads, 0, stream>>>(
        sel_expert, tile_base, expert_row_begin, expert_group_begin, row_token, slot_row_of, rows,
        experts, top_k, tiles);
    return hipGetLastError();
}

hipError_t launch_moe_slot_scan_scatter_split(
    uint32_t* tile_counts,
    uint32_t* expert_row_begin,
    uint32_t* tile_base,
    uint32_t* expert_group_begin,
    uint32_t* group_expert,
    uint32_t* group_rows,
    uint32_t* group_count,
    int32_t* row_token,
    const int32_t* expert_slot,
    uint32_t* hit_slot,
    uint32_t* hit_rows,
    uint32_t* hit_base,
    uint32_t* hit_count,
    uint32_t* miss_slot,
    uint32_t* miss_rows,
    uint32_t* miss_base,
    uint32_t* miss_count,
    uint32_t* hit_expert_group_begin,
    uint32_t* miss_expert_group_begin,
    const int32_t* sel_expert,
    int32_t* slot_row_of,
    uint32_t rows,
    uint32_t experts,
    uint32_t top_k,
    hipStream_t stream) {
    if (tile_counts == nullptr || expert_row_begin == nullptr || tile_base == nullptr ||
        expert_group_begin == nullptr || group_expert == nullptr || group_rows == nullptr ||
        group_count == nullptr || row_token == nullptr || sel_expert == nullptr ||
        slot_row_of == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || experts == 0u || experts > kMoeRouterMaxExperts)
        return hipErrorInvalidValue;
    if (top_k == 0u || top_k > kMoeRouterMaxTopK || top_k > experts)
        return hipErrorInvalidValue;
    const uint32_t tiles = moe_slot_tile_count(rows);
    const uint32_t group_capacity = moe_group_count_upper_bound(rows, experts, top_k);
    moe_slot_scan_scatter_kernel<<<1, kScanThreads, 0, stream>>>(
        tile_counts, expert_row_begin, tile_base, expert_group_begin, group_expert, group_rows,
        group_count, row_token, expert_slot, hit_slot, hit_rows, hit_base, hit_count,
        miss_slot, miss_rows, miss_base, miss_count, hit_expert_group_begin,
        miss_expert_group_begin, experts, tiles, group_capacity, sel_expert, slot_row_of, rows,
        top_k);
    return hipGetLastError();
}

hipError_t launch_moe_one_row_router_plan(
    const float* logits,
    uint32_t logits_row_stride,
    int32_t* sel_expert,
    float* sel_weight,
    uint32_t* tile_counts,
    uint32_t* expert_row_begin,
    uint32_t* tile_base,
    uint32_t* expert_group_begin,
    uint32_t* group_expert,
    uint32_t* group_rows,
    uint32_t* group_count,
    int32_t* row_token,
    int32_t* slot_row_of,
    uint32_t* hit_slot,
    uint32_t* hit_rows,
    uint32_t* hit_base,
    uint32_t* hit_count,
    uint32_t* hit_expert_group_begin,
    uint32_t* miss_count,
    uint32_t experts,
    uint32_t top_k,
    uint32_t expert_begin,
    uint32_t owned_experts,
    uint32_t group_capacity,
    uint32_t* error_word,
    hipStream_t stream) {
    if (logits == nullptr || sel_expert == nullptr || sel_weight == nullptr ||
        tile_counts == nullptr || expert_row_begin == nullptr || tile_base == nullptr ||
        expert_group_begin == nullptr || group_expert == nullptr || group_rows == nullptr ||
        group_count == nullptr || row_token == nullptr || slot_row_of == nullptr ||
        hit_slot == nullptr || hit_rows == nullptr || hit_base == nullptr ||
        hit_count == nullptr || hit_expert_group_begin == nullptr || miss_count == nullptr)
        return hipErrorInvalidValue;
    if (experts == 0u || experts > kMoeRouterMaxExperts) return hipErrorInvalidValue;
    if (top_k == 0u || top_k > kMoeRouterMaxTopK || top_k > experts) return hipErrorInvalidValue;
    if (owned_experts == 0u || owned_experts > experts ||
        expert_begin > experts - owned_experts) return hipErrorInvalidValue;
    if (group_capacity < (top_k < owned_experts ? top_k : owned_experts)) return hipErrorInvalidValue;
    if (logits_row_stride < experts) return hipErrorInvalidValue;
    moe_one_row_router_plan_kernel<<<1, kRouterThreads, 0, stream>>>(
        logits, logits_row_stride, sel_expert, sel_weight, tile_counts, expert_row_begin,
        tile_base, expert_group_begin, group_expert, group_rows, group_count, row_token,
        slot_row_of, hit_slot, hit_rows, hit_base, hit_count, hit_expert_group_begin,
        miss_count, experts, top_k, expert_begin, owned_experts, group_capacity, error_word);
    return hipGetLastError();
}

}  // namespace shelf::kernel
