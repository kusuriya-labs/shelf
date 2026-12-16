#include <shelf/kernels/optimized/stochastic_sampling.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {
namespace {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kWarps = kThreads / 32u;
constexpr int32_t kEmptyTokenId = 0x7FFFFFFF;

__global__ void stochastic_sampling_impl(
    const float* __restrict__ logits,
    const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
    int32_t* __restrict__ sampled_tokens,
    uint32_t vocab_size,
    uint32_t logits_row_stride,
    uint32_t* error_word,
    uint32_t* __restrict__ attempts_out) {
    const uint32_t row = blockIdx.x;
    const float* row_logits = logits + static_cast<std::size_t>(row) * logits_row_stride;
    const SamplingRowParams params = sampling_row_params(sampling[row]);
    sampling_sample_row(row_logits, vocab_size, params, sampled_tokens + row, error_word,
                        attempts_out == nullptr ? nullptr : attempts_out + row);
}

__global__ void stochastic_topk_sampling_impl(
    const float* __restrict__ logits,
    const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
    int32_t* __restrict__ sampled_tokens,
    const int32_t* __restrict__ top_ids,
    const float* __restrict__ top_logits,
    uint32_t vocab_size,
    uint32_t logits_row_stride,
    uint32_t top_k,
    uint32_t* error_word,
    uint32_t* __restrict__ attempts_out,
    uint32_t* __restrict__ active_count_out) {
    const uint32_t row = blockIdx.x;
    const float* row_logits = logits + static_cast<std::size_t>(row) * logits_row_stride;
    const SamplingRowParams params = sampling_row_params(sampling[row]);
    SamplingTopKView view;
    view.ids = top_ids + static_cast<std::size_t>(row) * top_k;
    view.logits = top_logits + static_cast<std::size_t>(row) * top_k;
    view.count = top_k;
    sampling_topk_active_row(
        row_logits, vocab_size, params, view, sampled_tokens + row, error_word,
        attempts_out == nullptr ? nullptr : attempts_out + row,
        active_count_out == nullptr ? nullptr : active_count_out + row);
}

__device__ __forceinline__ uint32_t lane_ballot32(bool pred) {
#if defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 64
    const uint64_t m = __ballot(pred);
    return static_cast<uint32_t>((threadIdx.x & 32u) ? (m >> 32u) : (m & 0xFFFFFFFFull));
#else
    return static_cast<uint32_t>(__ballot(pred));
#endif
}

__device__ __forceinline__ bool topk_better(
    float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ bool cand_beats_threshold(
    float val, int32_t id, float thresh_v, int32_t thresh_id) {
    return (val > thresh_v) ||
           (val == thresh_v && val != -INFINITY && id < thresh_id);
}

__device__ __forceinline__ void warp_bitonic_merge32_desc(
    float& v, int32_t& id, uint32_t lane) {
    #pragma unroll
    for (uint32_t j = 16u; j > 0u; j >>= 1u) {
        const float ov = __shfl_xor(v, j, 32);
        const int32_t oi = __shfl_xor(id, j, 32);
        const bool is_lo = (lane & j) == 0u;
        const bool take_other =
            is_lo ? topk_better(ov, oi, v, id) : topk_better(v, id, ov, oi);
        if (take_other) {
            v = ov;
            id = oi;
        }
    }
}

__device__ __forceinline__ void warp_bitonic_sort32_desc(
    float& v, int32_t& id, uint32_t lane) {
    #pragma unroll
    for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
        const bool dir = (lane & k) == 0u;
        #pragma unroll
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const float ov = __shfl_xor(v, j, 32);
            const int32_t oi = __shfl_xor(id, j, 32);
            const bool is_lo = (lane & j) == 0u;
            const bool want_max = (is_lo == dir);
            const bool take_other =
                want_max ? topk_better(ov, oi, v, id) : topk_better(v, id, ov, oi);
            if (take_other) {
                v = ov;
                id = oi;
            }
        }
    }
}

__device__ __forceinline__ void warp_merge_top32(
    float& av, int32_t& aid, float bv, int32_t bid, uint32_t lane) {
    const float rbv = __shfl(bv, static_cast<int>(31u - lane), 32);
    const int32_t rbi = __shfl(bid, static_cast<int>(31u - lane), 32);
    if (topk_better(rbv, rbi, av, aid)) {
        av = rbv;
        aid = rbi;
    }
    warp_bitonic_merge32_desc(av, aid, lane);
}

__device__ __forceinline__ void warp_merge_top64(
    float& a0v, int32_t& a0i, float& a1v, int32_t& a1i,
    float b0v, int32_t b0i, float b1v, int32_t b1i, uint32_t lane) {
    const int rev_lane = static_cast<int>(31u - lane);
    const float rb1v = __shfl(b1v, rev_lane, 32);
    const int32_t rb1i = __shfl(b1i, rev_lane, 32);
    const float rb0v = __shfl(b0v, rev_lane, 32);
    const int32_t rb0i = __shfl(b0i, rev_lane, 32);
    float h0v = a0v;
    int32_t h0i = a0i;
    if (topk_better(rb1v, rb1i, h0v, h0i)) {
        h0v = rb1v;
        h0i = rb1i;
    }
    float h1v = a1v;
    int32_t h1i = a1i;
    if (topk_better(rb0v, rb0i, h1v, h1i)) {
        h1v = rb0v;
        h1i = rb0i;
    }
    if (topk_better(h1v, h1i, h0v, h0i)) {
        a0v = h1v;
        a0i = h1i;
        a1v = h0v;
        a1i = h0i;
    } else {
        a0v = h0v;
        a0i = h0i;
        a1v = h1v;
        a1i = h1i;
    }
    warp_bitonic_merge32_desc(a0v, a0i, lane);
    warp_bitonic_merge32_desc(a1v, a1i, lane);
}

__device__ __forceinline__ void warp_merge_32_into_top64(
    float& a0v, int32_t& a0i, float& a1v, int32_t& a1i,
    float cv, int32_t ci, uint32_t lane) {
    warp_merge_top32(a1v, a1i, cv, ci, lane);
    const int rev_lane = static_cast<int>(31u - lane);
    const float ra1v = __shfl(a1v, rev_lane, 32);
    const int32_t ra1i = __shfl(a1i, rev_lane, 32);
    if (topk_better(ra1v, ra1i, a0v, a0i)) {
        a1v = a0v;
        a1i = a0i;
        a0v = ra1v;
        a0i = ra1i;
    } else {
        a1v = ra1v;
        a1i = ra1i;
    }
    warp_bitonic_merge32_desc(a0v, a0i, lane);
    warp_bitonic_merge32_desc(a1v, a1i, lane);
}

__device__ __forceinline__ void warp_insert_top32(
    float& top_v, int32_t& top_id, float nv, int32_t nid, uint32_t lane) {
    const uint32_t b = lane_ballot32(topk_better(nv, nid, top_v, top_id));
    if (b != 0u) {
        const uint32_t pos = static_cast<uint32_t>(__builtin_ctz(b));
        const float prev_v = __shfl_up(top_v, 1, 32);
        const int32_t prev_id = __shfl_up(top_id, 1, 32);
        if (lane > pos) {
            top_v = prev_v;
            top_id = prev_id;
        } else if (lane == pos) {
            top_v = nv;
            top_id = nid;
        }
    }
}

__device__ __forceinline__ void warp_insert_top64(
    float& top0_v, int32_t& top0_id,
    float& top1_v, int32_t& top1_id,
    float nv, int32_t nid, uint32_t lane) {
    const uint32_t b0 = lane_ballot32(topk_better(nv, nid, top0_v, top0_id));
    if (b0 != 0u) {
        const uint32_t pos0 = static_cast<uint32_t>(__builtin_ctz(b0));
        const float carry_v = __shfl(top0_v, 31, 32);
        const int32_t carry_id = __shfl(top0_id, 31, 32);
        const float prev1_v = __shfl_up(top1_v, 1, 32);
        const int32_t prev1_id = __shfl_up(top1_id, 1, 32);
        if (lane == 0u) {
            top1_v = carry_v;
            top1_id = carry_id;
        } else {
            top1_v = prev1_v;
            top1_id = prev1_id;
        }
        const float prev0_v = __shfl_up(top0_v, 1, 32);
        const int32_t prev0_id = __shfl_up(top0_id, 1, 32);
        if (lane > pos0) {
            top0_v = prev0_v;
            top0_id = prev0_id;
        } else if (lane == pos0) {
            top0_v = nv;
            top0_id = nid;
        }
        return;
    }
    const uint32_t b1 = lane_ballot32(topk_better(nv, nid, top1_v, top1_id));
    if (b1 != 0u) {
        const uint32_t pos1 = static_cast<uint32_t>(__builtin_ctz(b1));
        const float prev1_v = __shfl_up(top1_v, 1, 32);
        const int32_t prev1_id = __shfl_up(top1_id, 1, 32);
        if (lane > pos1) {
            top1_v = prev1_v;
            top1_id = prev1_id;
        } else if (lane == pos1) {
            top1_v = nv;
            top1_id = nid;
        }
    }
}

template <bool Top64>
__device__ __forceinline__ void warp_process_hits(
    float& top0_v, int32_t& top0_id,
    [[maybe_unused]] float& top1_v, [[maybe_unused]] int32_t& top1_id,
    float val, int32_t id, uint32_t mask, uint32_t lane,
    int thresh_lane, float& thresh_v, int32_t& thresh_id) {
    const uint32_t hits = static_cast<uint32_t>(__popc(mask));
    if (hits <= 4u) {
        uint32_t m = mask;
        while (m != 0u) {
            const uint32_t src = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            const float nv = __shfl(val, static_cast<int>(src), 32);
            const int32_t nid = __shfl(id, static_cast<int>(src), 32);
            if constexpr (Top64) {
                warp_insert_top64(top0_v, top0_id, top1_v, top1_id, nv, nid, lane);
            } else {
                warp_insert_top32(top0_v, top0_id, nv, nid, lane);
            }
        }
    } else {
        const bool keep = ((mask >> lane) & 1u) != 0u;
        float cv = keep ? val : -INFINITY;
        int32_t ci = keep ? id : kEmptyTokenId;
        warp_bitonic_sort32_desc(cv, ci, lane);
        if constexpr (Top64) {
            warp_merge_32_into_top64(top0_v, top0_id, top1_v, top1_id, cv, ci, lane);
        } else {
            warp_merge_top32(top0_v, top0_id, cv, ci, lane);
        }
    }
    if constexpr (Top64) {
        thresh_v = __shfl(top1_v, thresh_lane, 32);
        thresh_id = __shfl(top1_id, thresh_lane, 32);
    } else {
        thresh_v = __shfl(top0_v, thresh_lane, 32);
        thresh_id = __shfl(top0_id, thresh_lane, 32);
    }
}

template <bool Top64>
__device__ __forceinline__ void block_merge_8warps(
    float& top0_v, int32_t& top0_id,
    [[maybe_unused]] float& top1_v, [[maybe_unused]] int32_t& top1_id,
    float* __restrict__ s_val,
    int32_t* __restrict__ s_id,
    uint32_t warp,
    uint32_t lane) {
    constexpr uint32_t kSlots = Top64 ? 64u : 32u;
    const uint32_t wbase = warp * kSlots;
    s_val[wbase + lane] = top0_v;
    s_id[wbase + lane] = top0_id;
    if constexpr (Top64) {
        s_val[wbase + 32u + lane] = top1_v;
        s_id[wbase + 32u + lane] = top1_id;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t stride = 4u; stride > 0u; stride >>= 1u) {
        if (warp < stride) {
            const uint32_t pbase = (warp + stride) * kSlots;
            const float p0v = s_val[pbase + lane];
            const int32_t p0i = s_id[pbase + lane];
            if constexpr (Top64) {
                const float p1v = s_val[pbase + 32u + lane];
                const int32_t p1i = s_id[pbase + 32u + lane];
                warp_merge_top64(top0_v, top0_id, top1_v, top1_id,
                                 p0v, p0i, p1v, p1i, lane);
            } else {
                warp_merge_top32(top0_v, top0_id, p0v, p0i, lane);
            }
            if (stride > 1u) {
                s_val[wbase + lane] = top0_v;
                s_id[wbase + lane] = top0_id;
                if constexpr (Top64) {
                    s_val[wbase + 32u + lane] = top1_v;
                    s_id[wbase + 32u + lane] = top1_id;
                }
            }
        }
        if (stride > 1u) {
            __syncthreads();
        }
    }
}

template <bool Top64>
__global__ void __launch_bounds__(kThreads) stochastic_partitioned_topk_stage1_kernel(
    const float* __restrict__ logits,
    const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
    uint32_t vocab_size,
    uint32_t logits_row_stride,
    uint32_t partitions,
    uint32_t top_k,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    float* __restrict__ part_lmax,
    uint32_t* __restrict__ part_nan) {
    const uint32_t part = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (sampling[row].mode == kSamplingNoneMode) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;
    const uint32_t beg = static_cast<uint32_t>(
        (static_cast<uint64_t>(vocab_size) * part) / partitions);
    const uint32_t end = static_cast<uint32_t>(
        (static_cast<uint64_t>(vocab_size) * (part + 1u)) / partitions);
    const float* row_logits = logits + static_cast<std::size_t>(row) * logits_row_stride;

    float top0_v = -INFINITY;
    int32_t top0_id = kEmptyTokenId;
    float top1_v = -INFINITY;
    int32_t top1_id = kEmptyTokenId;
    const int thresh_lane = Top64 ? static_cast<int>(top_k - 33u) : static_cast<int>(top_k - 1u);
    float thresh_v = -INFINITY;
    int32_t thresh_id = kEmptyTokenId;

    float local_lmax = sampling_detail::kNegInf;
    uint32_t local_nan = 0u;

    uint32_t base = beg + warp * 32u;
    while (end > 800u && base <= end - 800u) {
        const uint32_t i0 = base + lane;
        const uint32_t i1 = base + 256u + lane;
        const uint32_t i2 = base + 512u + lane;
        const uint32_t i3 = base + 768u + lane;
        const float f0 = row_logits[i0];
        const float f1 = row_logits[i1];
        const float f2 = row_logits[i2];
        const float f3 = row_logits[i3];
        if (f0 != f0 || f1 != f1 || f2 != f2 || f3 != f3) local_nan = 1u;
        if (f0 > local_lmax) local_lmax = f0;
        if (f1 > local_lmax) local_lmax = f1;
        if (f2 > local_lmax) local_lmax = f2;
        if (f3 > local_lmax) local_lmax = f3;

        const bool p0 = cand_beats_threshold(f0, static_cast<int32_t>(i0), thresh_v, thresh_id);
        const bool p1 = cand_beats_threshold(f1, static_cast<int32_t>(i1), thresh_v, thresh_id);
        const bool p2 = cand_beats_threshold(f2, static_cast<int32_t>(i2), thresh_v, thresh_id);
        const bool p3 = cand_beats_threshold(f3, static_cast<int32_t>(i3), thresh_v, thresh_id);
        if (lane_ballot32(p0 || p1 || p2 || p3) != 0u) {
            const uint32_t m0 = lane_ballot32(p0);
            if (m0 != 0u) {
                warp_process_hits<Top64>(top0_v, top0_id, top1_v, top1_id,
                                         f0, static_cast<int32_t>(i0), m0, lane,
                                         thresh_lane, thresh_v, thresh_id);
            }
            const uint32_t m1 = lane_ballot32(
                p1 && cand_beats_threshold(f1, static_cast<int32_t>(i1), thresh_v, thresh_id));
            if (m1 != 0u) {
                warp_process_hits<Top64>(top0_v, top0_id, top1_v, top1_id,
                                         f1, static_cast<int32_t>(i1), m1, lane,
                                         thresh_lane, thresh_v, thresh_id);
            }
            const uint32_t m2 = lane_ballot32(
                p2 && cand_beats_threshold(f2, static_cast<int32_t>(i2), thresh_v, thresh_id));
            if (m2 != 0u) {
                warp_process_hits<Top64>(top0_v, top0_id, top1_v, top1_id,
                                         f2, static_cast<int32_t>(i2), m2, lane,
                                         thresh_lane, thresh_v, thresh_id);
            }
            const uint32_t m3 = lane_ballot32(
                p3 && cand_beats_threshold(f3, static_cast<int32_t>(i3), thresh_v, thresh_id));
            if (m3 != 0u) {
                warp_process_hits<Top64>(top0_v, top0_id, top1_v, top1_id,
                                         f3, static_cast<int32_t>(i3), m3, lane,
                                         thresh_lane, thresh_v, thresh_id);
            }
        }
        base += 1024u;
    }

    for (; base < end; base += 256u) {
        const uint32_t idx = base + lane;
        const bool valid = idx < end;
        const float val = valid ? row_logits[idx] : -INFINITY;
        if (valid) {
            if (val != val) local_nan = 1u;
            if (val > local_lmax) local_lmax = val;
        }
        const bool pass =
            valid && cand_beats_threshold(val, static_cast<int32_t>(idx), thresh_v, thresh_id);
        const uint32_t mask = lane_ballot32(pass);
        if (mask != 0u) {
            warp_process_hits<Top64>(top0_v, top0_id, top1_v, top1_id,
                                     val, static_cast<int32_t>(idx), mask, lane,
                                     thresh_lane, thresh_v, thresh_id);
        }
    }

    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        const float ol = __shfl_down(local_lmax, off, 32);
        if (ol > local_lmax) local_lmax = ol;
        local_nan |= __shfl_down(local_nan, off, 32);
    }

    constexpr uint32_t kSlots = Top64 ? 64u : 32u;
    __shared__ float s_val[kWarps * kSlots];
    __shared__ int32_t s_id[kWarps * kSlots];
    __shared__ float s_lmax[kWarps];
    __shared__ uint32_t s_nan[kWarps];

    if (lane == 0u) {
        s_lmax[warp] = local_lmax;
        s_nan[warp] = local_nan;
    }

    block_merge_8warps<Top64>(top0_v, top0_id, top1_v, top1_id, s_val, s_id, warp, lane);

    if (warp == 0u) {
        const std::size_t part_idx = static_cast<std::size_t>(row) * partitions + part;
        const std::size_t out_off = part_idx * top_k;
        if (lane < top_k) {
            part_vals[out_off + lane] = top0_v;
            part_ids[out_off + lane] = top0_id;
        }
        if constexpr (Top64) {
            if (lane + 32u < top_k) {
                part_vals[out_off + lane + 32u] = top1_v;
                part_ids[out_off + lane + 32u] = top1_id;
            }
        }
        if (lane == 0u) {
            float block_lmax = sampling_detail::kNegInf;
            uint32_t block_nan = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < kWarps; ++w) {
                if (s_lmax[w] > block_lmax) block_lmax = s_lmax[w];
                block_nan |= s_nan[w];
            }
            part_lmax[part_idx] = block_lmax;
            part_nan[part_idx] = block_nan;
        }
    }
}

template <bool Top64>
__global__ void __launch_bounds__(kThreads) stochastic_partitioned_topk_stage2_kernel(
    const ::shelf::runtime::DeviceSamplingParams* __restrict__ sampling,
    int32_t* __restrict__ sampled_tokens,
    uint32_t vocab_size,
    uint32_t partitions,
    uint32_t top_k,
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    const float* __restrict__ part_lmax,
    const uint32_t* __restrict__ part_nan,
    uint32_t* error_word,
    uint32_t* __restrict__ attempts_out,
    uint32_t* __restrict__ active_count_out,
    int32_t* __restrict__ top_ids_out,
    float* __restrict__ top_logits_out) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5u;

    uint32_t* row_attempts = attempts_out == nullptr ? nullptr : attempts_out + row;
    uint32_t* row_active = active_count_out == nullptr ? nullptr : active_count_out + row;
    if (row_attempts != nullptr && threadIdx.x == 0u) *row_attempts = 0u;

    const SamplingRowParams params = sampling_row_params(sampling[row]);
    if (params.mode == kSamplingNoneMode) {
        if (threadIdx.x == 0u) sampled_tokens[row] = -1;
        __syncthreads();
        return;
    }

    float top0_v = -INFINITY;
    int32_t top0_id = kEmptyTokenId;
    float top1_v = -INFINITY;
    int32_t top1_id = kEmptyTokenId;
    float warp_lmax = sampling_detail::kNegInf;
    uint32_t warp_nan = 0u;

    const std::size_t row_part_base = static_cast<std::size_t>(row) * partitions;
    for (uint32_t p = warp; p < partitions; p += kWarps) {
        const std::size_t pidx = row_part_base + p;
        const float pl = part_lmax[pidx];
        if (pl > warp_lmax) warp_lmax = pl;
        warp_nan |= part_nan[pidx];

        const std::size_t off = pidx * top_k;
        const float c0v = (lane < top_k) ? part_vals[off + lane] : -INFINITY;
        const int32_t c0i = (lane < top_k) ? part_ids[off + lane] : kEmptyTokenId;
        float c1v = -INFINITY;
        int32_t c1i = kEmptyTokenId;
        if constexpr (Top64) {
            if (lane + 32u < top_k) {
                c1v = part_vals[off + lane + 32u];
                c1i = part_ids[off + lane + 32u];
            }
        }
        if (p == warp) {
            top0_v = c0v;
            top0_id = c0i;
            if constexpr (Top64) {
                top1_v = c1v;
                top1_id = c1i;
            }
        } else {
            if constexpr (Top64) {
                warp_merge_top64(top0_v, top0_id, top1_v, top1_id,
                                 c0v, c0i, c1v, c1i, lane);
            } else {
                warp_merge_top32(top0_v, top0_id, c0v, c0i, lane);
            }
        }
    }

    constexpr uint32_t kSlots = Top64 ? 64u : 32u;
    __shared__ float s_merge_val[kWarps * kSlots];
    __shared__ int32_t s_merge_id[kWarps * kSlots];
    __shared__ float s_lmax_w[kWarps];
    __shared__ uint32_t s_nan_w[kWarps];
    __shared__ float s_topk_val[kSlots];
    __shared__ int32_t s_topk_id[kSlots];
    __shared__ float s_row_lmax;
    __shared__ uint32_t s_row_nan;

    __shared__ float s_val[kThreads];
    __shared__ uint32_t s_tok[kThreads];
    __shared__ double s_acc[kThreads];
    __shared__ uint32_t s_active[kStochasticPartitionedTopKMaxK];

    if (lane == 0u) {
        s_lmax_w[warp] = warp_lmax;
        s_nan_w[warp] = warp_nan;
    }

    block_merge_8warps<Top64>(top0_v, top0_id, top1_v, top1_id,
                              s_merge_val, s_merge_id, warp, lane);

    if (warp == 0u) {
        if (lane < top_k) {
            const int32_t final_id = (top0_v == -INFINITY) ? 0 : top0_id;
            s_topk_val[lane] = top0_v;
            s_topk_id[lane] = final_id;
            if (top_ids_out != nullptr) {
                top_ids_out[static_cast<std::size_t>(row) * top_k + lane] = final_id;
            }
            if (top_logits_out != nullptr) {
                top_logits_out[static_cast<std::size_t>(row) * top_k + lane] = top0_v;
            }
        }
        if constexpr (Top64) {
            if (lane + 32u < top_k) {
                const int32_t final_id = (top1_v == -INFINITY) ? 0 : top1_id;
                s_topk_val[lane + 32u] = top1_v;
                s_topk_id[lane + 32u] = final_id;
                if (top_ids_out != nullptr) {
                    top_ids_out[static_cast<std::size_t>(row) * top_k + lane + 32u] = final_id;
                }
                if (top_logits_out != nullptr) {
                    top_logits_out[static_cast<std::size_t>(row) * top_k + lane + 32u] = top1_v;
                }
            }
        }
        if (lane == 0u) {
            float row_lmax = sampling_detail::kNegInf;
            uint32_t row_nan = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < kWarps; ++w) {
                if (s_lmax_w[w] > row_lmax) row_lmax = s_lmax_w[w];
                row_nan |= s_nan_w[w];
            }
            s_row_lmax = row_lmax;
            s_row_nan = row_nan;
        }
    }
    __syncthreads();

    if (params.mode == kSamplingGreedyMode) {
        const bool ok = s_topk_val[0] >= sampling_detail::kNegInf;
        if (threadIdx.x == 0u) {
            sampled_tokens[row] = ok ? s_topk_id[0] : -1;
        }
        __syncthreads();
        if (!ok) {
            sampling_report_error(error_word);
        }
        return;
    }

    SamplingTopKView view;
    view.ids = s_topk_id;
    view.logits = s_topk_val;
    view.count = top_k;
    sampling_topk_active_from_stats(
        vocab_size, params, view, s_row_lmax, s_row_nan,
        sampled_tokens + row, error_word, row_attempts, row_active,
        s_val, s_tok, s_acc, s_active);
}

std::size_t align128(std::size_t bytes) noexcept {
    return (bytes + 127u) & ~std::size_t{127u};
}

uint32_t default_partition_count(uint32_t vocab_size, uint32_t outputs) noexcept {
    if (vocab_size == 0u || outputs == 0u) return 0u;
    uint32_t p = 4u;
    if (outputs == 1u) {
        p = 64u;
    } else if (outputs <= 4u) {
        p = 32u;
    } else if (outputs <= 16u) {
        p = 16u;
    } else if (outputs <= 32u) {
        p = 8u;
    }
    const uint32_t vocab_cap = (vocab_size + 255u) / 256u;
    if (p > vocab_cap) p = vocab_cap;
    if (p == 0u) p = 1u;
    if (p > kStochasticPartitionedTopKMaxPartitions) {
        p = kStochasticPartitionedTopKMaxPartitions;
    }
    return p;
}

}  // namespace

std::size_t stochastic_partitioned_topk_scratch_bytes(
    uint32_t outputs,
    uint32_t partitions,
    uint32_t top_k) noexcept {
    if (outputs == 0u || outputs > 65535u || partitions == 0u ||
        partitions > kStochasticPartitionedTopKMaxPartitions || top_k == 0u ||
        top_k > kStochasticPartitionedTopKMaxK) {
        return 0u;
    }
    const std::size_t total_parts = static_cast<std::size_t>(outputs) * partitions;
    const std::size_t vals_bytes = total_parts * top_k * sizeof(float);
    const std::size_t ids_bytes = total_parts * top_k * sizeof(int32_t);
    const std::size_t lmax_bytes = total_parts * sizeof(float);
    const std::size_t nan_bytes = total_parts * sizeof(uint32_t);
    const std::size_t off_ids = align128(vals_bytes);
    const std::size_t off_lmax = align128(off_ids + ids_bytes);
    const std::size_t off_nan = align128(off_lmax + lmax_bytes);
    return align128(off_nan + nan_bytes);
}

std::size_t stochastic_partitioned_topk_min_scratch_bytes(
    uint32_t max_outputs,
    uint32_t vocab_size) noexcept {
    if (max_outputs == 0u || vocab_size == 0u) return 0u;
    std::size_t need = 0u;
    const uint32_t probes[] = {1u, 2u, 4u, 8u, 16u, 32u, max_outputs};
    for (uint32_t r : probes) {
        if (r == 0u || r > max_outputs) continue;
        const uint32_t p = default_partition_count(vocab_size, r);
        need = std::max(
            need,
            stochastic_partitioned_topk_scratch_bytes(r, p, kStochasticPartitionedTopKMaxK));
    }
    return need;
}

uint32_t stochastic_partitioned_topk_partitions(
    uint32_t vocab_size,
    uint32_t outputs,
    uint32_t top_k,
    std::size_t scratch_bytes) noexcept {
    if (vocab_size == 0u || vocab_size > 0x7fffffffu || outputs == 0u || outputs > 65535u ||
        top_k == 0u || top_k > kStochasticPartitionedTopKMaxK || scratch_bytes == 0u) {
        return 0u;
    }
    uint32_t p = default_partition_count(vocab_size, outputs);
    while (p > 0u &&
           stochastic_partitioned_topk_scratch_bytes(outputs, p, top_k) > scratch_bytes) {
        p >>= 1u;
    }
    return p;
}

hipError_t launch_stochastic_sampling_f32_singleblock(
    const StochasticSamplingF32Args& args,
    hipStream_t stream) {
    if (args.outputs == 0u) return hipSuccess;
    if (args.vocab_size == 0u) return hipErrorInvalidValue;
    if (args.logits == nullptr || args.sampling == nullptr ||
        args.sampled_tokens == nullptr)
        return hipErrorInvalidValue;
    stochastic_sampling_impl<<<args.outputs, kThreads, 0, stream>>>(
        args.logits, args.sampling, args.sampled_tokens, args.vocab_size,
        args.logits_row_stride, args.error_word, args.attempts_out);
    return hipGetLastError();
}

hipError_t launch_stochastic_topk_sampling_f32(
    const StochasticTopKSamplingArgs& args,
    hipStream_t stream) {
    if (args.outputs == 0u) return hipSuccess;
    if (args.vocab_size == 0u) return hipErrorInvalidValue;
    if (args.top_k == 0u || args.top_k > kSamplingMaxTopK) return hipErrorInvalidValue;
    if (args.logits == nullptr || args.sampling == nullptr ||
        args.sampled_tokens == nullptr || args.top_ids == nullptr ||
        args.top_logits == nullptr)
        return hipErrorInvalidValue;
    stochastic_topk_sampling_impl<<<args.outputs, kThreads, 0, stream>>>(
        args.logits, args.sampling, args.sampled_tokens, args.top_ids, args.top_logits,
        args.vocab_size, args.logits_row_stride, args.top_k, args.error_word,
        args.attempts_out, args.active_count_out);
    return hipGetLastError();
}

hipError_t launch_stochastic_partitioned_topk_sampling_f32(
    const StochasticPartitionedTopKArgs& args,
    hipStream_t stream) {
    if (args.outputs == 0u) return hipSuccess;
    if (args.vocab_size == 0u || args.logits_row_stride < args.vocab_size ||
        reinterpret_cast<std::uintptr_t>(args.scratch) % alignof(float) != 0u)
        return hipErrorInvalidValue;
    if (args.top_k == 0u || args.top_k > kStochasticPartitionedTopKMaxK)
        return hipErrorInvalidValue;
    if (args.logits == nullptr || args.sampling == nullptr ||
        args.sampled_tokens == nullptr || args.scratch == nullptr)
        return hipErrorInvalidValue;
    const uint32_t partitions = stochastic_partitioned_topk_partitions(
        args.vocab_size, args.outputs, args.top_k, args.scratch_bytes);
    if (partitions == 0u) return hipErrorInvalidValue;

    const std::size_t total_parts = static_cast<std::size_t>(args.outputs) * partitions;
    const std::size_t vals_bytes = total_parts * args.top_k * sizeof(float);
    const std::size_t ids_bytes = total_parts * args.top_k * sizeof(int32_t);
    const std::size_t lmax_bytes = total_parts * sizeof(float);
    const std::size_t off_ids = align128(vals_bytes);
    const std::size_t off_lmax = align128(off_ids + ids_bytes);
    const std::size_t off_nan = align128(off_lmax + lmax_bytes);

    auto* base = static_cast<std::byte*>(args.scratch);
    auto* part_vals = reinterpret_cast<float*>(base);
    auto* part_ids = reinterpret_cast<int32_t*>(base + off_ids);
    auto* part_lmax = reinterpret_cast<float*>(base + off_lmax);
    auto* part_nan = reinterpret_cast<uint32_t*>(base + off_nan);

    const dim3 stage1_grid(partitions, args.outputs);
    if (args.top_k <= 32u) {
        stochastic_partitioned_topk_stage1_kernel<false><<<stage1_grid, kThreads, 0, stream>>>(
            args.logits, args.sampling, args.vocab_size, args.logits_row_stride,
            partitions, args.top_k, part_vals, part_ids, part_lmax, part_nan);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
        stochastic_partitioned_topk_stage2_kernel<false><<<args.outputs, kThreads, 0, stream>>>(
            args.sampling, args.sampled_tokens, args.vocab_size, partitions, args.top_k,
            part_vals, part_ids, part_lmax, part_nan, args.error_word,
            args.attempts_out, args.active_count_out, args.top_ids_out, args.top_logits_out);
    } else {
        stochastic_partitioned_topk_stage1_kernel<true><<<stage1_grid, kThreads, 0, stream>>>(
            args.logits, args.sampling, args.vocab_size, args.logits_row_stride,
            partitions, args.top_k, part_vals, part_ids, part_lmax, part_nan);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
        stochastic_partitioned_topk_stage2_kernel<true><<<args.outputs, kThreads, 0, stream>>>(
            args.sampling, args.sampled_tokens, args.vocab_size, partitions, args.top_k,
            part_vals, part_ids, part_lmax, part_nan, args.error_word,
            args.attempts_out, args.active_count_out, args.top_ids_out, args.top_logits_out);
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
