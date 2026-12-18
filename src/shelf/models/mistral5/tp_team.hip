#include <shelf/models/mistral5/tp_team.h>
#include <shelf/models/mistral5/dsa.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace shelf::mistral5 {
namespace {

struct P2pFlagPtrs {
    std::uint32_t* ptrs[4];
};

struct DcpTopkPeerPtrs {
    const float* scores[4];
    const std::int32_t* pos[4];
    const std::uint32_t* counts[4];
};

__device__ __forceinline__ float bf16_to_f32_tp(bf16_t v) {
    return __uint_as_float(static_cast<std::uint32_t>(v.data) << 16u);
}

__device__ __forceinline__ bf16_t f32_to_bf16_tp(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

__device__ __forceinline__ std::uint32_t tp_float_to_ordered_u32(float v) {
    if (v != v) return 0u;
    if (v == 0.0f) return 0x80000000u;
    const std::uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ bool tp_epoch_reached(std::uint32_t seen, std::uint32_t target) {
    return static_cast<std::int32_t>(seen - target) >= 0;
}

__device__ __forceinline__ std::uint32_t tp_dcp_page_owner(
    std::uint32_t gpos, std::uint32_t dcp_world, std::uint32_t page_size) {
    return dcp_world <= 1u ? 0u : ((gpos / page_size) % dcp_world);
}

__device__ __forceinline__ std::uint32_t tp_dcp_local_slot(
    std::uint32_t gpos, std::uint32_t dcp_world, std::uint32_t page_size) {
    if (dcp_world <= 1u) return gpos;
    const std::uint32_t pid = gpos / page_size;
    const std::uint32_t off = gpos - pid * page_size;
    return (pid / dcp_world) * page_size + off;
}

// GPU 間で共有する通知領域を使い、グラフ内でもエポックを進める。
// Each rank pushes its incremented epoch to peers' local signal flags via BAR1 and polls its own
// local VRAM, avoiding PCIe read polling storms and allowing infinite HIP Graph replays without host reset.
__global__ void __launch_bounds__(32) mistral5_p2p_barrier_kernel(
    std::uint32_t* local_epoch,
    std::uint32_t* local_flags,
    P2pFlagPtrs peer_flags,
    std::uint32_t self_rank,
    std::uint32_t barrier_id,
    std::uint32_t peer_mask,
    std::uint32_t* abort_flag,
    std::uint64_t timeout_ticks) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    __threadfence_system();
    const std::uint32_t epoch = local_epoch[barrier_id] + 1u;
    local_epoch[barrier_id] = epoch;

    std::uint32_t send_mask = peer_mask & ~(1u << self_rank);
    while (send_mask != 0u) {
        const std::uint32_t p = static_cast<std::uint32_t>(__ffs(static_cast<int>(send_mask)) - 1);
        __hip_atomic_store(
            peer_flags.ptrs[p] + barrier_id * kMaxTpRanks + self_rank,
            epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        send_mask &= ~(1u << p);
    }

    const auto started = static_cast<std::uint64_t>(wall_clock64());
    std::uint32_t spins = 0u;
    std::uint32_t wait_mask = peer_mask & ~(1u << self_rank);
    while (wait_mask != 0u) {
        const std::uint32_t p = static_cast<std::uint32_t>(__ffs(static_cast<int>(wait_mask)) - 1);
        const std::uint32_t seen = __hip_atomic_load(
            local_flags + barrier_id * kMaxTpRanks + p,
            __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (tp_epoch_reached(seen, epoch)) {
            wait_mask &= ~(1u << p);
        } else {
            if ((++spins & 63u) == 0u) {
                if (__hip_atomic_load(abort_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) return;
                if (static_cast<std::uint64_t>(wall_clock64()) - started > timeout_ticks) {
                    __hip_atomic_store(abort_flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    return;
                }
            }
            __builtin_amdgcn_s_sleep(2);
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void __launch_bounds__(256) mistral5_p2p_reduce2_bf16_vec_kernel(
    const bf16_t* __restrict__ p0,
    const bf16_t* __restrict__ p1,
    bf16_t* __restrict__ out0,
    bf16_t* __restrict__ out1,
    std::uint64_t count,
    std::uint32_t aligned16) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    const std::uint64_t vectors = aligned16 != 0u ? (count >> 3u) : 0u;
    for (std::uint64_t v = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        const uint4 a = reinterpret_cast<const uint4*>(p0)[v];
        const uint4 b = reinterpret_cast<const uint4*>(p1)[v];
        const std::uint32_t aw[4] = {a.x, a.y, a.z, a.w};
        const std::uint32_t bw[4] = {b.x, b.y, b.z, b.w};
        std::uint32_t rw[4];
        #pragma unroll
        for (std::uint32_t w = 0u; w < 4u; ++w) {
            const float lo = bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(aw[w] & 0xffffu)}) +
                             bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(bw[w] & 0xffffu)});
            const float hi = bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(aw[w] >> 16u)}) +
                             bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(bw[w] >> 16u)});
            rw[w] = static_cast<std::uint32_t>(f32_to_bf16_tp(lo).data) |
                    (static_cast<std::uint32_t>(f32_to_bf16_tp(hi).data) << 16u);
        }
        const uint4 res = make_uint4(rw[0], rw[1], rw[2], rw[3]);
        reinterpret_cast<uint4*>(out0)[v] = res;
        if (out1 != nullptr) {
            reinterpret_cast<uint4*>(out1)[v] = res;
        }
    }
    const std::uint64_t tail = vectors << 3u;
    for (std::uint64_t i = tail + static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        const bf16_t r = f32_to_bf16_tp(bf16_to_f32_tp(p0[i]) + bf16_to_f32_tp(p1[i]));
        out0[i] = r;
        if (out1 != nullptr) out1[i] = r;
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_reduce2_inplace_bf16_vec_kernel(
    bf16_t* __restrict__ inout,
    const bf16_t* __restrict__ peer,
    std::uint64_t count,
    std::uint32_t aligned16) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    const std::uint64_t vectors = aligned16 != 0u ? (count >> 3u) : 0u;
    for (std::uint64_t v = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        const uint4 a = reinterpret_cast<const uint4*>(inout)[v];
        const uint4 b = reinterpret_cast<const uint4*>(peer)[v];
        const std::uint32_t aw[4] = {a.x, a.y, a.z, a.w};
        const std::uint32_t bw[4] = {b.x, b.y, b.z, b.w};
        std::uint32_t rw[4];
        #pragma unroll
        for (std::uint32_t w = 0u; w < 4u; ++w) {
            const float lo = bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(aw[w] & 0xffffu)}) +
                             bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(bw[w] & 0xffffu)});
            const float hi = bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(aw[w] >> 16u)}) +
                             bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(bw[w] >> 16u)});
            rw[w] = static_cast<std::uint32_t>(f32_to_bf16_tp(lo).data) |
                    (static_cast<std::uint32_t>(f32_to_bf16_tp(hi).data) << 16u);
        }
        reinterpret_cast<uint4*>(inout)[v] = make_uint4(rw[0], rw[1], rw[2], rw[3]);
    }
    const std::uint64_t tail = vectors << 3u;
    for (std::uint64_t i = tail + static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        inout[i] = f32_to_bf16_tp(bf16_to_f32_tp(inout[i]) + bf16_to_f32_tp(peer[i]));
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_copy_bf16_vec_kernel(
    const bf16_t* __restrict__ src,
    bf16_t* __restrict__ dst,
    std::uint64_t count,
    std::uint32_t aligned16) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    const std::uint64_t vectors = aligned16 != 0u ? (count >> 3u) : 0u;
    for (std::uint64_t v = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
    const std::uint64_t tail = vectors << 3u;
    for (std::uint64_t i = tail + static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256) mistral5_tp_allgather_q2_bf16_kernel(
    const bf16_t* __restrict__ p0,
    const bf16_t* __restrict__ p1,
    bf16_t* __restrict__ full_q,
    std::uint32_t rows,
    std::uint32_t local_q_heads,
    std::uint32_t head_dim) {
    const std::uint32_t local_row_elems = local_q_heads * head_dim;
    const std::uint32_t full_row_elems = 2u * local_row_elems;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * full_row_elems;
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::uint32_t row = static_cast<std::uint32_t>(i / full_row_elems);
    const std::uint32_t rem = static_cast<std::uint32_t>(i - static_cast<std::uint64_t>(row) * full_row_elems);
    const std::uint32_t src_rank = rem / local_row_elems;
    const std::uint32_t off = rem - src_rank * local_row_elems;
    const bf16_t* src = (src_rank == 0u) ? p0 : p1;
    full_q[i] = src[static_cast<std::size_t>(row) * local_row_elems + off];
}

__global__ void __launch_bounds__(256) mistral5_tp_allgather_q4_bf16_kernel(
    const bf16_t* __restrict__ p0,
    const bf16_t* __restrict__ p1,
    const bf16_t* __restrict__ p2,
    const bf16_t* __restrict__ p3,
    bf16_t* __restrict__ full_q,
    std::uint32_t rows,
    std::uint32_t local_q_heads,
    std::uint32_t head_dim) {
    const std::uint32_t local_row_elems = local_q_heads * head_dim;
    const std::uint32_t full_row_elems = 4u * local_row_elems;
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * full_row_elems;
    const std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const std::uint32_t row = static_cast<std::uint32_t>(i / full_row_elems);
    const std::uint32_t rem = static_cast<std::uint32_t>(i - static_cast<std::uint64_t>(row) * full_row_elems);
    const std::uint32_t src_rank = rem / local_row_elems;
    const std::uint32_t off = rem - src_rank * local_row_elems;
    const bf16_t* src = (src_rank == 0u) ? p0 : ((src_rank == 1u) ? p1 : ((src_rank == 2u) ? p2 : p3));
    full_q[i] = src[static_cast<std::size_t>(row) * local_row_elems + off];
}

// Graph-capturable GPU P2P DCP Global Top-K Merge using 4-pass 8-bit IEEE-754 Radix Select.
// Matches host std::nth_element semantics: descending score, ascending global_pos tie-break,
// filtering owned pages (dcp_page_owner(gpos) == self_rank) into local slots.
__global__ void __launch_bounds__(256) mistral5_dcp_topk_merge_p2p_kernel(
    DcpTopkPeerPtrs peers,
    std::int32_t* __restrict__ owned_local_slots,
    std::uint32_t* __restrict__ owned_counts,
    std::uint32_t self_rank,
    std::uint32_t tp_size,
    std::uint32_t topk,
    std::uint32_t page_size) {
    __shared__ std::uint32_t s_counts[4];
    __shared__ std::uint32_t s_offsets[5];
    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_wave_cnt[8];
    __shared__ std::uint32_t s_wave_off[8];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_rem;
    __shared__ std::uint32_t s_write_cnt;
    __shared__ std::uint32_t s_tie_limit;
    __shared__ std::uint32_t s_gt_cnt;

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    if (tid == 0u) {
        std::uint32_t off = 0u;
        for (std::uint32_t r = 0u; r < tp_size; ++r) {
            const std::uint32_t c = min(peers.counts[r][row], topk);
            s_counts[r] = c;
            s_offsets[r] = off;
            off += c;
        }
        s_offsets[tp_size] = off;
        s_write_cnt = 0u;
        s_gt_cnt = 0u;
    }
    __syncthreads();

    const std::uint32_t total = s_offsets[tp_size];
    std::int32_t* dst_slots = owned_local_slots + static_cast<std::size_t>(row) * topk;
    if (total == 0u) {
        if (tid == 0u) owned_counts[row] = 0u;
        return;
    }

    auto read_cand = [&](std::uint32_t idx, std::uint32_t& out_key, std::int32_t& out_gpos) {
        std::uint32_t r = 0u;
        while (r + 1u < tp_size && idx >= s_offsets[r + 1u]) ++r;
        const std::uint32_t local_i = idx - s_offsets[r];
        const std::size_t elem = static_cast<std::size_t>(row) * topk + local_i;
        out_key = tp_float_to_ordered_u32(peers.scores[r][elem]);
        out_gpos = peers.pos[r][elem];
    };

    auto deterministic_emit = [&](bool emit, std::int32_t local_slot) {
        const std::uint32_t already = s_write_cnt;
        const std::uint64_t mask = __ballot(emit);
        const std::uint32_t lane_mask = static_cast<std::uint32_t>(mask & 0xffffffffull);
        const std::uint32_t w_cnt = __popc(lane_mask);
        const std::uint32_t lane_off = __popc(lane_mask & ((1u << lane) - 1u));
        if (lane == 0u) s_wave_cnt[wid] = w_cnt;
        __syncthreads();
        if (tid == 0u) {
            std::uint32_t acc = 0u;
            for (std::uint32_t w = 0u; w < 8u; ++w) {
                s_wave_off[w] = acc;
                acc += s_wave_cnt[w];
            }
            s_write_cnt = already + acc;
        }
        __syncthreads();
        if (emit) {
            const std::uint32_t dst_i = already + s_wave_off[wid] + lane_off;
            if (dst_i < topk) {
                dst_slots[dst_i] = local_slot;
            }
        }
        __syncthreads();
    };

    if (total <= topk) {
        for (std::uint32_t chunk = 0u; chunk < total; chunk += 256u) {
            const std::uint32_t idx = chunk + tid;
            bool emit = false;
            std::int32_t local_slot = 0;
            if (idx < total) {
                std::uint32_t key = 0u;
                std::int32_t gpos = 0;
                read_cand(idx, key, gpos);
                const std::uint32_t ug = static_cast<std::uint32_t>(gpos);
                if (tp_dcp_page_owner(ug, tp_size, page_size) == self_rank) {
                    emit = true;
                    local_slot = static_cast<std::int32_t>(
                        tp_dcp_local_slot(ug, tp_size, page_size));
                }
            }
            deterministic_emit(emit, local_slot);
        }
        if (tid == 0u) owned_counts[row] = min(s_write_cnt, topk);
        return;
    }

    if (tid == 0u) {
        s_prefix = 0u;
        s_rem = topk;
    }
    __syncthreads();

    for (std::uint32_t pass = 0u; pass < 4u; ++pass) {
        const std::uint32_t shift = 24u - pass * 8u;
        const std::uint32_t mask = pass == 0u ? 0u : (0xffffffffu << (32u - pass * 8u));
        s_hist[tid] = 0u;
        __syncthreads();

        const std::uint32_t prefix = s_prefix;
        for (std::uint32_t idx = tid; idx < total; idx += 256u) {
            std::uint32_t key = 0u;
            std::int32_t gpos = 0;
            read_cand(idx, key, gpos);
            if ((key & mask) == prefix) {
                atomicAdd(&s_hist[(key >> shift) & 0xffu], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            std::uint32_t rem = s_rem;
            std::uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const std::uint32_t c = s_hist[b];
                if (c >= rem) {
                    chosen = static_cast<std::uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix = prefix | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const std::uint32_t threshold = s_prefix;
    // Pass A: deterministic scatter of strictly greater keys in canonical idx order,
    // plus total strictly greater count across ALL ranks.
    for (std::uint32_t chunk = 0u; chunk < total; chunk += 256u) {
        const std::uint32_t idx = chunk + tid;
        bool emit = false;
        std::int32_t local_slot = 0;
        if (idx < total) {
            std::uint32_t key = 0u;
            std::int32_t gpos = 0;
            read_cand(idx, key, gpos);
            if (key > threshold) {
                atomicAdd(&s_gt_cnt, 1u);
                const std::uint32_t ug = static_cast<std::uint32_t>(gpos);
                if (tp_dcp_page_owner(ug, tp_size, page_size) == self_rank) {
                    emit = true;
                    local_slot = static_cast<std::int32_t>(
                        tp_dcp_local_slot(ug, tp_size, page_size));
                }
            }
        }
        deterministic_emit(emit, local_slot);
    }

    const std::uint32_t ties_needed = (s_gt_cnt < topk) ? (topk - s_gt_cnt) : 0u;
    if (ties_needed > 0u) {
        // Deterministic tie-break on ascending global_pos using 4-pass 8-bit Radix Select on gpos.
        if (tid == 0u) {
            s_prefix = 0u;
            s_rem = ties_needed;
        }
        __syncthreads();

        for (std::uint32_t pass = 0u; pass < 4u; ++pass) {
            const std::uint32_t shift = 24u - pass * 8u;
            const std::uint32_t mask = pass == 0u ? 0u : (0xffffffffu << (32u - pass * 8u));
            s_hist[tid] = 0u;
            __syncthreads();

            const std::uint32_t prefix = s_prefix;
            for (std::uint32_t idx = tid; idx < total; idx += 256u) {
                std::uint32_t key = 0u;
                std::int32_t gpos = 0;
                read_cand(idx, key, gpos);
                const std::uint32_t ug = static_cast<std::uint32_t>(gpos);
                if (key == threshold && ((ug & mask) == prefix)) {
                    atomicAdd(&s_hist[(ug >> shift) & 0xffu], 1u);
                }
            }
            __syncthreads();

            if (tid == 0u) {
                std::uint32_t rem = s_rem;
                std::uint32_t chosen = 255u;
                for (std::uint32_t b = 0u; b < 256u; ++b) {
                    const std::uint32_t c = s_hist[b];
                    if (c >= rem) {
                        chosen = b;
                        break;
                    }
                    rem -= c;
                }
                s_prefix = prefix | (chosen << shift);
                s_rem = rem;
            }
            __syncthreads();
        }
        if (tid == 0u) s_tie_limit = s_prefix;
        __syncthreads();

        const std::uint32_t max_gpos = s_tie_limit;
        for (std::uint32_t chunk = 0u; chunk < total; chunk += 256u) {
            const std::uint32_t idx = chunk + tid;
            bool emit = false;
            std::int32_t local_slot = 0;
            if (idx < total) {
                std::uint32_t key = 0u;
                std::int32_t gpos = 0;
                read_cand(idx, key, gpos);
                const std::uint32_t ug = static_cast<std::uint32_t>(gpos);
                if (key == threshold && ug <= max_gpos &&
                    tp_dcp_page_owner(ug, tp_size, page_size) == self_rank) {
                    emit = true;
                    local_slot = static_cast<std::int32_t>(
                        tp_dcp_local_slot(ug, tp_size, page_size));
                }
            }
            deterministic_emit(emit, local_slot);
        }
    }

    if (tid == 0u) {
        owned_counts[row] = min(s_write_cnt, topk);
    }
}

__global__ void __launch_bounds__(256) mistral5_dcp_lse_reduce2_kernel(
    const float* __restrict__ o0,
    const float* __restrict__ lse0,
    const float* __restrict__ o1,
    const float* __restrict__ lse1,
    bf16_t* __restrict__ out_bf16,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t q_head_offset,
    std::uint32_t head_dim) {
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * local_q_heads * head_dim;
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::uint32_t d = static_cast<std::uint32_t>(idx % head_dim);
    const std::uint32_t rem = static_cast<std::uint32_t>(idx / head_dim);
    const std::uint32_t lqh = rem % local_q_heads;
    const std::uint32_t row = rem / local_q_heads;
    const std::uint32_t gqh = q_head_offset + lqh;
    const std::size_t lse_idx = static_cast<std::size_t>(row) * full_q_heads + gqh;
    const std::size_t o_idx = lse_idx * head_dim + d;

    const float m0 = lse0[lse_idx];
    const float m1 = lse1[lse_idx];
    const float mg = fmaxf(m0, m1);
    if (!isfinite(mg)) {
        out_bf16[idx] = f32_to_bf16_tp(0.0f);
        return;
    }
    const float w0 = isfinite(m0) ? expf(m0 - mg) : 0.0f;
    const float w1 = isfinite(m1) ? expf(m1 - mg) : 0.0f;
    const float denom = w0 + w1;
    const float val = denom > 0.0f ? ((w0 * o0[o_idx] + w1 * o1[o_idx]) / denom) : 0.0f;
    out_bf16[idx] = f32_to_bf16_tp(val);
}

__global__ void __launch_bounds__(256) mistral5_dcp_lse_reduce4_kernel(
    const float* __restrict__ o0,
    const float* __restrict__ lse0,
    const float* __restrict__ o1,
    const float* __restrict__ lse1,
    const float* __restrict__ o2,
    const float* __restrict__ lse2,
    const float* __restrict__ o3,
    const float* __restrict__ lse3,
    bf16_t* __restrict__ out_bf16,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t q_head_offset,
    std::uint32_t head_dim) {
    const std::uint64_t total = static_cast<std::uint64_t>(rows) * local_q_heads * head_dim;
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const std::uint32_t d = static_cast<std::uint32_t>(idx % head_dim);
    const std::uint32_t rem = static_cast<std::uint32_t>(idx / head_dim);
    const std::uint32_t lqh = rem % local_q_heads;
    const std::uint32_t row = rem / local_q_heads;
    const std::uint32_t gqh = q_head_offset + lqh;
    const std::size_t lse_idx = static_cast<std::size_t>(row) * full_q_heads + gqh;
    const std::size_t o_idx = lse_idx * head_dim + d;

    const float m0 = lse0[lse_idx];
    const float m1 = lse1[lse_idx];
    const float m2 = lse2[lse_idx];
    const float m3 = lse3[lse_idx];
    const float mg = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    if (!isfinite(mg)) {
        out_bf16[idx] = f32_to_bf16_tp(0.0f);
        return;
    }
    const float w0 = isfinite(m0) ? expf(m0 - mg) : 0.0f;
    const float w1 = isfinite(m1) ? expf(m1 - mg) : 0.0f;
    const float w2 = isfinite(m2) ? expf(m2 - mg) : 0.0f;
    const float w3 = isfinite(m3) ? expf(m3 - mg) : 0.0f;
    const float denom = w0 + w1 + w2 + w3;
    const float num = w0 * o0[o_idx] + w1 * o1[o_idx] + w2 * o2[o_idx] + w3 * o3[o_idx];
    out_bf16[idx] = f32_to_bf16_tp(denom > 0.0f ? (num / denom) : 0.0f);
}

float host_bf16_to_f32(bf16_t v) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    float f = 0.0f;
    __builtin_memcpy(&f, &bits, sizeof(float));
    return f;
}

bf16_t host_f32_to_bf16(float x) noexcept {
    std::uint32_t bits = 0u;
    __builtin_memcpy(&bits, &x, sizeof(float));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

std::uint32_t vec_grid_blocks(std::uint64_t count, bool aligned16) noexcept {
    const std::uint64_t work = aligned16 ? ((count + 7u) >> 3u) : count;
    const std::uint64_t blocks = (work + 255u) >> 8u;
    return static_cast<std::uint32_t>(blocks == 0u ? 1u : (blocks > 1024u ? 1024u : blocks));
}

bool ptrs_aligned16(const void* a, const void* b, const void* c = nullptr, const void* d = nullptr) noexcept {
    const std::uintptr_t bits =
        reinterpret_cast<std::uintptr_t>(a) |
        reinterpret_cast<std::uintptr_t>(b) |
        reinterpret_cast<std::uintptr_t>(c) |
        reinterpret_cast<std::uintptr_t>(d);
    return (bits & 15u) == 0u;
}

// TP=2 は相手の受信リングに書き込み、バリア通過後は自分の GPU だけを読む。
// 4 ランクでは従来どおり送信元に配置する。
template<class T>
__global__ void __launch_bounds__(256) mistral5_push_kernel(
    T* __restrict__ dst, const T* __restrict__ src, std::size_t count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = src[i];
}

__global__ void __launch_bounds__(256) mistral5_push_u4_kernel(
    uint4* __restrict__ dst, const uint4* __restrict__ src, std::size_t vec_count) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < vec_count) dst[i] = src[i];
}

template<class T>
hipError_t stage_ring(const std::vector<T*>& ring, std::uint32_t rank, std::size_t offset,
                      const T* src, std::size_t count, hipStream_t stream) {
    if (ring.size() == 2u) {
        T* dst = ring[rank ^ 1u] + offset;
        const std::size_t nbytes = count * sizeof(T);
        if ((nbytes & 15u) == 0u && ptrs_aligned16(dst, src) && nbytes >= 16u) {
            const std::size_t vecs = nbytes >> 4u;
            hipLaunchKernelGGL(
                mistral5_push_u4_kernel, dim3(static_cast<std::uint32_t>((vecs + 255u) / 256u)),
                dim3(256u), 0u, stream,
                reinterpret_cast<uint4*>(dst), reinterpret_cast<const uint4*>(src), vecs);
            return hipGetLastError();
        }
        hipLaunchKernelGGL((mistral5_push_kernel<T>), dim3((count + 255u) / 256u), dim3(256u),
                           0u, stream, dst, src, count);
        return hipGetLastError();
    }
    return hipMemcpyAsync(ring[rank] + offset, src, count * sizeof(T), hipMemcpyDeviceToDevice, stream);
}

}  // namespace

hipError_t launch_tp2_local_merge(
    const float* partial_o, const float* partial_lse, bf16_t* output,
    std::uint32_t rows, hipStream_t stream) {
    const std::size_t heads = static_cast<std::size_t>(rows) * 8u;
    hipLaunchKernelGGL(mistral5_dcp_lse_reduce2_kernel, dim3(heads), dim3(256u), 0u, stream,
                       partial_o, partial_lse, partial_o + heads * 256u, partial_lse + heads,
                       output, rows, 8u, 8u, 0u, 256u);
    return hipGetLastError();
}

bool RankBarrier::arrive_and_wait() {
    std::unique_lock<std::mutex> lk(mu_);
    if (aborted_) return false;
    const std::uint64_t gen = generation_;
    if (++waiting_ == participants_) {
        waiting_ = 0u;
        ++generation_;
        cv_.notify_all();
        return true;
    }
    cv_.wait(lk, [&]() { return aborted_ || generation_ != gen; });
    return !aborted_;
}

void RankBarrier::abort() {
    std::lock_guard<std::mutex> lk(mu_);
    aborted_ = true;
    cv_.notify_all();
}

void RankBarrier::reset() {
    std::lock_guard<std::mutex> lk(mu_);
    waiting_ = 0u;
    ++generation_;
    aborted_ = false;
}

TpTeam::TpTeam(Residency& residency)
    : residency_(&residency),
      tp_size_(residency.tp_size),
      barrier_(residency.tp_size) {
    if (tp_size_ > 1u) {
        workers_.reserve(tp_size_ - 1u);
        try {
            for (std::uint32_t r = 1u; r < tp_size_; ++r) {
                workers_.emplace_back([this, r]() { worker_loop(r); });
            }
        } catch (...) {
            shutdown_workers();
            throw;
        }
    }
}

TpTeam::~TpTeam() {
    shutdown_workers();
}

void TpTeam::shutdown_workers() {
    if (workers_.empty()) return;
    barrier_.abort();
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    ready_cv_.notify_all();
    for (auto& w : workers_) {
        if (w.joinable()) w.join();
    }
    workers_.clear();
}

void TpTeam::reset_p2p_cursors(std::uint32_t rank) noexcept {
    if (rank < kMaxTpRanks) {
        p2p_barrier_cursor_[rank] = 0u;
        p2p_ring_cursor_[rank] = 0u;
    }
}

void TpTeam::abort_p2p_barriers() noexcept {
    if (residency_ && residency_->p2p_enabled && residency_->abort_host) {
        __atomic_store_n(residency_->abort_host, 1u, __ATOMIC_RELEASE);
    }
}

Status TpTeam::finish_p2p_chunk(std::uint32_t rank) {
    if (!residency_->p2p_enabled) return Status::make_ok();
    return launch_p2p_barrier(rank, (1u << tp_size_) - 1u);
}

bool TpTeam::host_barrier_wait() {
    if (tp_size_ <= 1u) return true;
    return barrier_.arrive_and_wait();
}

std::uint32_t TpTeam::next_ring_slot(std::uint32_t rank) noexcept {
    const std::uint32_t slot = p2p_ring_cursor_[rank] & (kMistral5P2pRingSlots - 1u);
    ++p2p_ring_cursor_[rank];
    return slot;
}

Status TpTeam::launch_p2p_barrier(std::uint32_t rank, std::uint32_t peer_mask) {
    const std::uint32_t b_id = p2p_barrier_cursor_[rank] % kMistral5P2pMaxBarriers;
    ++p2p_barrier_cursor_[rank];
    P2pFlagPtrs ptrs{};
    for (std::uint32_t p = 0u; p < tp_size_; ++p) {
        ptrs.ptrs[p] = residency_->p2p_signal_flags[p];
    }
    const auto& rr = residency_->ranks[rank];
    hipLaunchKernelGGL(
        mistral5_p2p_barrier_kernel, dim3(1u), dim3(32u), 0u, residency_->ranks[rank].stream,
        residency_->p2p_epoch_counters[rank],
        residency_->p2p_signal_flags[rank],
        ptrs, rank, b_id, peer_mask, rr.abort_device, rr.barrier_timeout_ticks);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("mistral5: p2p barrier launch failed",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

static Status invoke_rank(const std::function<Status(std::uint32_t)>& fn, std::uint32_t rank) {
    try {
        return fn(rank);
    } catch (...) {
        return Status::invalid_state("mistral5: TP rank threw an exception", __FILE__, __LINE__);
    }
}

void TpTeam::worker_loop(std::uint32_t rank) {
    std::uint64_t seen = 0u;
    while (true) {
        std::unique_lock<std::mutex> lk(mu_);
        ready_cv_.wait(lk, [&]() { return stop_ || epoch_ != seen; });
        if (stop_) return;
        seen = epoch_;
        const auto* fn = current_fn_;
        lk.unlock();

        const hipError_t err = hipSetDevice(residency_->ranks[rank].device_id);
        Status st = err == hipSuccess
            ? invoke_rank(*fn, rank)
            : Status::hip_error("mistral5: worker hipSetDevice failed",
                                hipGetErrorString(err), __FILE__, __LINE__);
        rank_status_[rank] = st;
        if (!st.ok()) {
            abort_p2p_barriers();
            barrier_.abort();
        }

        lk.lock();
        if (--remaining_ == 0u) {
            done_cv_.notify_one();
        }
    }
}

Status TpTeam::run(const std::function<Status(std::uint32_t)>& fn) {
    if (tp_size_ <= 1u) {
        const hipError_t err = hipSetDevice(residency_->ranks[0].device_id);
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: hipSetDevice failed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return fn(0u);
    }

    const auto aborted = [&] {
        return residency_->p2p_enabled && residency_->abort_host &&
               __atomic_load_n(residency_->abort_host, __ATOMIC_ACQUIRE) != 0u;
    };
    if (aborted()) return Status::invalid_state("mistral5: P2P team aborted", __FILE__, __LINE__);
    barrier_.reset();
    for (std::uint32_t r = 0u; r < tp_size_; ++r) {
        rank_status_[r] = Status::make_ok();
    }
    {
        std::lock_guard<std::mutex> lk(mu_);
        current_fn_ = &fn;
        remaining_ = tp_size_ - 1u;
        ++epoch_;
    }
    ready_cv_.notify_all();

    const hipError_t err = hipSetDevice(residency_->ranks[0].device_id);
    Status st0 = err == hipSuccess
        ? invoke_rank(fn, 0u)
        : Status::hip_error("mistral5: rank 0 hipSetDevice failed",
                            hipGetErrorString(err), __FILE__, __LINE__);
    rank_status_[0] = st0;
    if (!st0.ok()) {
        abort_p2p_barriers();
        barrier_.abort();
    }

    {
        std::unique_lock<std::mutex> lk(mu_);
        done_cv_.wait(lk, [&]() { return remaining_ == 0u; });
        current_fn_ = nullptr;
    }

    for (std::uint32_t r = 0u; r < tp_size_; ++r) {
        if (!rank_status_[r].ok()) return rank_status_[r];
    }
    if (aborted()) return Status::invalid_state("mistral5: P2P barrier timed out", __FILE__, __LINE__);
    return Status::make_ok();
}

Status TpTeam::all_reduce_bf16(std::uint32_t rank, bf16_t* data, std::uint64_t count) {
    if (tp_size_ <= 1u || count == 0u) return Status::make_ok();
    RankResidency& rr = residency_->ranks[rank];
    if (count > static_cast<std::uint64_t>(rr.ws.max_batch_rows) *
                    std::max(residency_->config.dim, residency_->config.moe.expert_latent_dim)) {
        return Status::invalid_argument("mistral5: reduce exceeds staging capacity", __FILE__, __LINE__);
    }
    if (residency_->p2p_enabled) {
        const std::size_t slot_elems = residency_->p2p_comm_slot_elems;
        if (count > slot_elems) {
            return Status::invalid_argument(
                "mistral5: all_reduce count exceeds p2p slot capacity", __FILE__, __LINE__);
        }
        const std::uint32_t slot = next_ring_slot(rank);
        const std::size_t slot_off = static_cast<std::size_t>(slot) * slot_elems;
        const hipError_t cpy_in = stage_ring(
            residency_->p2p_comm_bufs, rank, slot_off, data, count, rr.stream);
        if (cpy_in != hipSuccess) {
            return Status::hip_error("mistral5: all_reduce P2P stage D2D failed",
                                     hipGetErrorString(cpy_in), __FILE__, __LINE__);
        }

        if (tp_size_ == 2u) {
            Status bst = launch_p2p_barrier(rank, 0x3u);
            if (!bst.ok()) return bst;
            const bf16_t* inbox = residency_->p2p_comm_bufs[rank] + slot_off;
            const bool aligned = ptrs_aligned16(data, inbox);
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_inplace_bf16_vec_kernel,
                dim3(vec_grid_blocks(count, aligned)), dim3(256u), 0u, rr.stream,
                data, inbox, count, aligned ? 1u : 0u);
            const hipError_t kerr = hipGetLastError();
            if (kerr != hipSuccess) {
                return Status::hip_error("mistral5: P2P 2-GPU reduce kernel failed",
                                         hipGetErrorString(kerr), __FILE__, __LINE__);
            }
            return Status::make_ok();
        }

        // 4-GPU Hierarchical 2-stage BAR1 P2P AllReduce:
        // Stage 1: Intra-switch reduce (sw0=[p0,p1], sw1=[q0,q1]) -> hier[rank][slot]
        // Stage 2: Cross-switch exchange & sum (p0<->q0 on [0..mid), p1<->q1 on [mid..count))
        // Stage 3: Intra-switch broadcast of finished halves -> data[0..count)
        const auto& topo = residency_->switch_topology;
        const std::uint32_t p_intra = topo.intra[rank];
        const std::uint32_t p_cross = topo.cross[rank];
        const std::uint32_t intra_mask = (1u << rank) | (1u << p_intra);
        const std::uint32_t cross_mask = (1u << rank) | (1u << p_cross);

        // Stage 1 barrier: wait for intra-switch partner to stage input.
        Status bst = launch_p2p_barrier(rank, intra_mask);
        if (!bst.ok()) return bst;

        const std::uint32_t lo_intra = std::min(rank, p_intra);
        const std::uint32_t hi_intra = std::max(rank, p_intra);
        const bf16_t* c_lo = residency_->p2p_comm_bufs[lo_intra] + slot_off;
        const bf16_t* c_hi = residency_->p2p_comm_bufs[hi_intra] + slot_off;
        bf16_t* local_hier = residency_->p2p_hier_bufs[rank] + slot_off;

        if (count < 16u) {
            // Tiny tensor: full intra-switch reduce -> cross-switch final reduce (2 barriers total).
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(1u), dim3(256u), 0u, rr.stream,
                c_lo, c_hi, local_hier, nullptr, count, 0u);
            if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage1 small failed",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
            bst = launch_p2p_barrier(rank, cross_mask);
            if (!bst.ok()) return bst;
            const std::uint32_t sw0_r = (topo.switch_id[rank] == 0u) ? rank : p_cross;
            const std::uint32_t sw1_r = (topo.switch_id[rank] == 0u) ? p_cross : rank;
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(1u), dim3(256u), 0u, rr.stream,
                residency_->p2p_hier_bufs[sw0_r] + slot_off,
                residency_->p2p_hier_bufs[sw1_r] + slot_off,
                data, nullptr, count, 0u);
            if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage2 small failed",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
            return Status::make_ok();
        }

        const std::uint64_t mid = ((count >> 1u) + 7u) & ~7ull;
        const std::uint32_t my_half = topo.half_owner[rank];
        const std::uint64_t my_off = (my_half == 0u) ? 0u : mid;
        const std::uint64_t my_len = (my_half == 0u) ? mid : (count - mid);
        const std::uint64_t other_off = (my_half == 0u) ? mid : 0u;
        const std::uint64_t other_len = (my_half == 0u) ? (count - mid) : mid;

        // Stage 1: Intra-switch reduce of my_half into local_hier[my_off..].
        {
            const bool aligned = ptrs_aligned16(c_lo + my_off, c_hi + my_off, local_hier + my_off);
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(vec_grid_blocks(my_len, aligned)), dim3(256u), 0u, rr.stream,
                c_lo + my_off, c_hi + my_off, local_hier + my_off, nullptr,
                my_len, aligned ? 1u : 0u);
            if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage1 intra reduce failed",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
        }

        // Stage 2: Cross-switch exchange & sum of my_half into data[my_off..] and bcast slot.
        bst = launch_p2p_barrier(rank, cross_mask);
        if (!bst.ok()) return bst;

        const std::uint32_t bcast_slot = next_ring_slot(rank);
        const std::size_t bcast_off = static_cast<std::size_t>(bcast_slot) * slot_elems;
        bf16_t* local_bcast = residency_->p2p_comm_bufs[rank] + bcast_off;
        {
            const std::uint32_t sw0_r = (topo.switch_id[rank] == 0u) ? rank : p_cross;
            const std::uint32_t sw1_r = (topo.switch_id[rank] == 0u) ? p_cross : rank;
            const bf16_t* h0 = residency_->p2p_hier_bufs[sw0_r] + slot_off + my_off;
            const bf16_t* h1 = residency_->p2p_hier_bufs[sw1_r] + slot_off + my_off;
            const bool aligned = ptrs_aligned16(h0, h1, data + my_off, local_bcast + my_off);
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(vec_grid_blocks(my_len, aligned)), dim3(256u), 0u, rr.stream,
                h0, h1, data + my_off, local_bcast + my_off,
                my_len, aligned ? 1u : 0u);
            if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage2 cross reduce failed",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
        }

        // Stage 3: Intra-switch broadcast — read peer's finished other_half into data[other_off..].
        bst = launch_p2p_barrier(rank, intra_mask);
        if (!bst.ok()) return bst;
        {
            const bf16_t* peer_bcast = residency_->p2p_comm_bufs[p_intra] + bcast_off + other_off;
            const bool aligned = ptrs_aligned16(peer_bcast, data + other_off);
            hipLaunchKernelGGL(
                mistral5_p2p_copy_bf16_vec_kernel,
                dim3(vec_grid_blocks(other_len, aligned)), dim3(256u), 0u, rr.stream,
                peer_bcast, data + other_off, other_len, aligned ? 1u : 0u);
            if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage3 intra bcast failed",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
        }
        return Status::make_ok();
    }

    bf16_t* hbuf = residency_->host_reduce_staging[rank];
    const hipError_t d2h = hipMemcpyAsync(
        hbuf, data, count * sizeof(bf16_t), hipMemcpyDeviceToHost, rr.stream);
    if (d2h != hipSuccess) {
        return Status::hip_error("mistral5: all_reduce D2H failed",
                                 hipGetErrorString(d2h), __FILE__, __LINE__);
    }
    const hipError_t s1 = hipStreamSynchronize(rr.stream);
    if (s1 != hipSuccess) {
        return Status::hip_error("mistral5: all_reduce host sync failed",
                                 hipGetErrorString(s1), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_reduce aborted", __FILE__, __LINE__);
    }
    if (rank == 0u) {
        bf16_t* dst = residency_->host_reduce_staging[0];
        for (std::uint64_t i = 0u; i < count; ++i) {
            float sum = 0.0f;
            for (std::uint32_t r = 0u; r < tp_size_; ++r) {
                sum += host_bf16_to_f32(residency_->host_reduce_staging[r][i]);
            }
            dst[i] = host_f32_to_bf16(sum);
        }
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_reduce aborted", __FILE__, __LINE__);
    }
    const hipError_t h2d = hipMemcpyAsync(
        data, residency_->host_reduce_staging[0], count * sizeof(bf16_t),
        hipMemcpyHostToDevice, rr.stream);
    if (h2d != hipSuccess) {
        return Status::hip_error("mistral5: all_reduce H2D failed",
                                 hipGetErrorString(h2d), __FILE__, __LINE__);
    }
    const hipError_t s2 = hipStreamSynchronize(rr.stream);
    if (s2 != hipSuccess) {
        return Status::hip_error("mistral5: all_reduce post-H2D sync failed",
                                 hipGetErrorString(s2), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_reduce aborted", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::all_gather_q_bf16(
    std::uint32_t rank,
    const bf16_t* local_q,
    bf16_t* full_q,
    std::uint32_t rows,
    std::uint32_t local_q_heads,
    std::uint32_t head_dim) {
    if (rows == 0u || local_q_heads == 0u || head_dim == 0u) return Status::make_ok();
    const std::size_t local_row_elems = static_cast<std::size_t>(local_q_heads) * head_dim;
    const std::size_t local_elems = static_cast<std::size_t>(rows) * local_row_elems;
    RankResidency& rr = residency_->ranks[rank];
    if (tp_size_ <= 1u) {
        const hipError_t cpy = hipMemcpyAsync(
            full_q, local_q, local_elems * sizeof(bf16_t), hipMemcpyDeviceToDevice, rr.stream);
        if (cpy != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q single-rank copy failed",
                                     hipGetErrorString(cpy), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    if (local_elems > residency_->dcp_p2p_q_slot_elems) {
        return Status::invalid_argument("mistral5: DCP query exceeds staging capacity", __FILE__, __LINE__);
    }
    if (residency_->p2p_enabled && residency_->dcp_p2p_q_bufs.size() >= tp_size_) {
        const std::uint32_t slot = next_ring_slot(rank);
        const std::size_t slot_off = static_cast<std::size_t>(slot) * residency_->dcp_p2p_q_slot_elems;
        const hipError_t cpy_in = stage_ring(
            residency_->dcp_p2p_q_bufs, rank, slot_off, local_q, local_elems, rr.stream);
        if (cpy_in != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q P2P stage D2D failed",
                                     hipGetErrorString(cpy_in), __FILE__, __LINE__);
        }
        const std::uint32_t all_mask = (1u << tp_size_) - 1u;
        Status bst = launch_p2p_barrier(rank, all_mask);
        if (!bst.ok()) return bst;

        const std::uint64_t total_elems = static_cast<std::uint64_t>(tp_size_) * local_elems;
        const std::uint32_t blocks = static_cast<std::uint32_t>((total_elems + 255u) / 256u);
        if (tp_size_ == 2u) {
            hipLaunchKernelGGL(
                mistral5_tp_allgather_q2_bf16_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                rank == 0u ? local_q : residency_->dcp_p2p_q_bufs[rank] + slot_off,
                rank == 1u ? local_q : residency_->dcp_p2p_q_bufs[rank] + slot_off,
                full_q, rows, local_q_heads, head_dim);
        } else {
            hipLaunchKernelGGL(
                mistral5_tp_allgather_q4_bf16_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                residency_->dcp_p2p_q_bufs[0] + slot_off,
                residency_->dcp_p2p_q_bufs[1] + slot_off,
                residency_->dcp_p2p_q_bufs[2] + slot_off,
                residency_->dcp_p2p_q_bufs[3] + slot_off,
                full_q, rows, local_q_heads, head_dim);
        }
        const hipError_t kerr = hipGetLastError();
        if (kerr != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q kernel failed",
                                     hipGetErrorString(kerr), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    bf16_t* hbuf = residency_->dcp_host_q_staging[rank];
    const hipError_t d2h = hipMemcpyAsync(
        hbuf, local_q, local_elems * sizeof(bf16_t), hipMemcpyDeviceToHost, rr.stream);
    if (d2h != hipSuccess || hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: all_gather_q D2H failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_gather_q aborted", __FILE__, __LINE__);
    }
    const std::size_t full_row_elems = static_cast<std::size_t>(tp_size_) * local_row_elems;
    std::vector<bf16_t> gathered(static_cast<std::size_t>(rows) * full_row_elems);
    for (std::uint32_t row = 0u; row < rows; ++row) {
        for (std::uint32_t src = 0u; src < tp_size_; ++src) {
            std::memcpy(
                gathered.data() + static_cast<std::size_t>(row) * full_row_elems + src * local_row_elems,
                residency_->dcp_host_q_staging[src] + static_cast<std::size_t>(row) * local_row_elems,
                local_row_elems * sizeof(bf16_t));
        }
    }
    const hipError_t h2d = hipMemcpyAsync(
        full_q, gathered.data(), gathered.size() * sizeof(bf16_t), hipMemcpyHostToDevice, rr.stream);
    if (h2d != hipSuccess || hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: all_gather_q H2D failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: all_gather_q aborted", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::all_gather_dcp_topk(
    std::uint32_t rank,
    const float* local_scores,
    const std::int32_t* local_pos,
    const std::uint32_t* local_counts,
    std::int32_t* owned_local_slots,
    std::uint32_t* owned_counts,
    std::uint32_t rows,
    std::uint32_t topk) {
    if (rows == 0u || topk == 0u) return Status::make_ok();
    RankResidency& rr = residency_->ranks[rank];
    const std::size_t elems = static_cast<std::size_t>(rows) * topk;

    if (elems > residency_->dcp_p2p_topk_slot_elems || rows > residency_->dcp_p2p_topk_rows_slot) {
        return Status::invalid_argument("mistral5: DCP topk exceeds staging capacity", __FILE__, __LINE__);
    }
    if (residency_->p2p_enabled &&
        residency_->dcp_p2p_topk_scores.size() >= tp_size_ &&
        residency_->dcp_p2p_topk_scores[rank] != nullptr) {
        const std::uint32_t slot = next_ring_slot(rank);
        const std::size_t val_off = static_cast<std::size_t>(slot) * residency_->dcp_p2p_topk_slot_elems;
        const std::size_t row_off = static_cast<std::size_t>(slot) * residency_->dcp_p2p_topk_rows_slot;

        auto err = stage_ring(residency_->dcp_p2p_topk_scores, rank, val_off, local_scores, elems, rr.stream);
        if (err == hipSuccess) err = stage_ring(residency_->dcp_p2p_topk_pos, rank, val_off, local_pos, elems, rr.stream);
        if (err == hipSuccess) err = stage_ring(residency_->dcp_p2p_topk_counts, rank, row_off, local_counts, rows, rr.stream);
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: dcp_topk P2P stage failed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }

        const std::uint32_t all_mask = (1u << tp_size_) - 1u;
        Status bst = launch_p2p_barrier(rank, all_mask);
        if (!bst.ok()) return bst;

        DcpTopkPeerPtrs peers{};
        for (std::uint32_t r = 0u; r < tp_size_; ++r) {
            const bool own = tp_size_ == 2u && r == rank;
            const auto src = tp_size_ == 2u ? rank : r;
            peers.scores[r] = own ? local_scores : residency_->dcp_p2p_topk_scores[src] + val_off;
            peers.pos[r] = own ? local_pos : residency_->dcp_p2p_topk_pos[src] + val_off;
            peers.counts[r] = own ? local_counts : residency_->dcp_p2p_topk_counts[src] + row_off;
        }
        hipLaunchKernelGGL(
            mistral5_dcp_topk_merge_p2p_kernel,
            dim3(rows), dim3(256u), 0u, rr.stream,
            peers, owned_local_slots, owned_counts,
            rank, tp_size_, topk, residency_->dcp_page_size);
        const hipError_t kerr = hipGetLastError();
        if (kerr != hipSuccess) {
            return Status::hip_error("mistral5: dcp_topk P2P merge kernel failed",
                                     hipGetErrorString(kerr), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    if (hipMemcpyAsync(residency_->dcp_host_topk_scores[rank], local_scores,
                       elems * sizeof(float), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipMemcpyAsync(residency_->dcp_host_topk_pos[rank], local_pos,
                       elems * sizeof(std::int32_t), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipMemcpyAsync(residency_->dcp_host_topk_counts[rank], local_counts,
                       rows * sizeof(std::uint32_t), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: dcp_topk D2H failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_topk aborted", __FILE__, __LINE__);
    }

    if (rank == 0u) {
        const std::uint32_t dcp_world = tp_size_;
        const std::uint32_t page_size = residency_->dcp_page_size;
        std::vector<std::pair<float, std::int32_t>> cand;
        cand.reserve(static_cast<std::size_t>(dcp_world) * topk);
        for (std::uint32_t row = 0u; row < rows; ++row) {
            cand.clear();
            for (std::uint32_t r = 0u; r < dcp_world; ++r) {
                const std::uint32_t cnt = std::min(residency_->dcp_host_topk_counts[r][row], topk);
                const float* rs = residency_->dcp_host_topk_scores[r] + static_cast<std::size_t>(row) * topk;
                const std::int32_t* rp = residency_->dcp_host_topk_pos[r] + static_cast<std::size_t>(row) * topk;
                for (std::uint32_t i = 0u; i < cnt; ++i) {
                    const float sc = std::isnan(rs[i]) ? -std::numeric_limits<float>::infinity() : rs[i];
                    cand.emplace_back(sc, rp[i]);
                }
            }
            const std::uint32_t keep = static_cast<std::uint32_t>(std::min<std::size_t>(cand.size(), topk));
            auto cmp = [](const std::pair<float, std::int32_t>& a,
                          const std::pair<float, std::int32_t>& b) {
                if (a.first != b.first) return a.first > b.first;
                return a.second < b.second;
            };
            if (cand.size() > keep) {
                std::nth_element(cand.begin(), cand.begin() + keep, cand.end(), cmp);
                cand.resize(keep);
                const auto threshold = std::max_element(cand.begin(), cand.end(), cmp)->first;
                std::sort(cand.begin(), cand.end(), [threshold](const auto& a, const auto& b) {
                    const bool a_tie = a.first == threshold;
                    const bool b_tie = b.first == threshold;
                    if (a_tie != b_tie) return !a_tie;
                    return a.second < b.second;
                });
            }
            std::array<std::uint32_t, kMaxTpRanks> rank_cnt{};
            for (std::uint32_t i = 0u; i < keep; ++i) {
                const std::uint32_t gpos = static_cast<std::uint32_t>(cand[i].second);
                const std::uint32_t owner = dcp_page_owner(gpos, dcp_world, page_size);
                const std::uint32_t lslot = dcp_local_slot(gpos, dcp_world, page_size);
                residency_->dcp_host_owned_slots[owner][static_cast<std::size_t>(row) * topk + rank_cnt[owner]] =
                    static_cast<std::int32_t>(lslot);
                ++rank_cnt[owner];
            }
            for (std::uint32_t r = 0u; r < dcp_world; ++r) {
                residency_->dcp_host_owned_counts[r][row] = rank_cnt[r];
            }
        }
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_topk aborted", __FILE__, __LINE__);
    }

    if (hipMemcpyAsync(owned_local_slots, residency_->dcp_host_owned_slots[rank],
                       elems * sizeof(std::int32_t), hipMemcpyHostToDevice, rr.stream) != hipSuccess ||
        hipMemcpyAsync(owned_counts, residency_->dcp_host_owned_counts[rank],
                       rows * sizeof(std::uint32_t), hipMemcpyHostToDevice, rr.stream) != hipSuccess ||
        hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: dcp_topk H2D failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_topk aborted", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::reduce_scatter_dcp_lse(
    std::uint32_t rank,
    const float* partial_o_f32,
    const float* partial_lse_f32,
    bf16_t* out_local_bf16,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t q_head_offset,
    std::uint32_t head_dim) {
    if (rows == 0u || local_q_heads == 0u || head_dim == 0u) return Status::make_ok();
    RankResidency& rr = residency_->ranks[rank];
    const std::size_t full_o_elems = static_cast<std::size_t>(rows) * full_q_heads * head_dim;
    const std::size_t full_lse_elems = static_cast<std::size_t>(rows) * full_q_heads;

    if (full_o_elems > residency_->dcp_p2p_o_slot_elems || full_lse_elems > residency_->dcp_p2p_lse_slot_elems ||
        q_head_offset > full_q_heads || local_q_heads > full_q_heads - q_head_offset) {
        return Status::invalid_argument("mistral5: DCP LSE exceeds staging capacity", __FILE__, __LINE__);
    }
    if (residency_->p2p_enabled && residency_->dcp_p2p_o_bufs.size() >= tp_size_) {
        const std::uint32_t slot = next_ring_slot(rank);
        const std::size_t o_off = static_cast<std::size_t>(slot) * residency_->dcp_p2p_o_slot_elems;
        const std::size_t lse_off = static_cast<std::size_t>(slot) * residency_->dcp_p2p_lse_slot_elems;
        auto err = stage_ring(residency_->dcp_p2p_o_bufs, rank, o_off, partial_o_f32, full_o_elems, rr.stream);
        if (err == hipSuccess) {
            err = stage_ring(residency_->dcp_p2p_lse_bufs, rank, lse_off, partial_lse_f32, full_lse_elems, rr.stream);
        }
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: dcp_lse P2P stage failed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        const std::uint32_t all_mask = (1u << tp_size_) - 1u;
        Status bst = launch_p2p_barrier(rank, all_mask);
        if (!bst.ok()) return bst;

        const std::uint64_t out_elems = static_cast<std::uint64_t>(rows) * local_q_heads * head_dim;
        const std::uint32_t blocks = static_cast<std::uint32_t>((out_elems + 255u) / 256u);
        if (tp_size_ == 2u) {
            hipLaunchKernelGGL(
                mistral5_dcp_lse_reduce2_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                rank == 0u ? partial_o_f32 : residency_->dcp_p2p_o_bufs[rank] + o_off,
                rank == 0u ? partial_lse_f32 : residency_->dcp_p2p_lse_bufs[rank] + lse_off,
                rank == 1u ? partial_o_f32 : residency_->dcp_p2p_o_bufs[rank] + o_off,
                rank == 1u ? partial_lse_f32 : residency_->dcp_p2p_lse_bufs[rank] + lse_off,
                out_local_bf16, rows, full_q_heads, local_q_heads, q_head_offset, head_dim);
        } else {
            hipLaunchKernelGGL(
                mistral5_dcp_lse_reduce4_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                residency_->dcp_p2p_o_bufs[0] + o_off, residency_->dcp_p2p_lse_bufs[0] + lse_off,
                residency_->dcp_p2p_o_bufs[1] + o_off, residency_->dcp_p2p_lse_bufs[1] + lse_off,
                residency_->dcp_p2p_o_bufs[2] + o_off, residency_->dcp_p2p_lse_bufs[2] + lse_off,
                residency_->dcp_p2p_o_bufs[3] + o_off, residency_->dcp_p2p_lse_bufs[3] + lse_off,
                out_local_bf16, rows, full_q_heads, local_q_heads, q_head_offset, head_dim);
        }
        if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
            return Status::hip_error("mistral5: dcp_lse P2P kernel failed",
                                     hipGetErrorString(launch_err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    if (hipMemcpyAsync(residency_->dcp_host_o_staging[rank], partial_o_f32,
                       full_o_elems * sizeof(float), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipMemcpyAsync(residency_->dcp_host_lse_staging[rank], partial_lse_f32,
                       full_lse_elems * sizeof(float), hipMemcpyDeviceToHost, rr.stream) != hipSuccess ||
        hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: dcp_lse D2H failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_lse aborted", __FILE__, __LINE__);
    }

    // ホスト経由でも同じ GPU カーネルで統合し、指数関数や除算の丸めをそろえる。
    if (tp_size_ == 2u) {
        const auto peer = rank ^ 1u;
        auto* inbox_o = residency_->dcp_p2p_o_bufs[rank];
        auto* inbox_lse = residency_->dcp_p2p_lse_bufs[rank];
        auto err = hipMemcpyAsync(inbox_o, residency_->dcp_host_o_staging[peer],
                                  full_o_elems * sizeof(float), hipMemcpyHostToDevice, rr.stream);
        if (err == hipSuccess) {
            err = hipMemcpyAsync(inbox_lse, residency_->dcp_host_lse_staging[peer],
                                 full_lse_elems * sizeof(float), hipMemcpyHostToDevice, rr.stream);
        }
        if (err == hipSuccess) err = hipStreamSynchronize(rr.stream);
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: dcp_lse peer H2D failed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (!barrier_.arrive_and_wait()) {
            return Status::invalid_state("mistral5: dcp_lse aborted", __FILE__, __LINE__);
        }
        const std::size_t elems = static_cast<std::size_t>(rows) * local_q_heads * head_dim;
        hipLaunchKernelGGL(
            mistral5_dcp_lse_reduce2_kernel, dim3((elems + 255u) / 256u), dim3(256u), 0u, rr.stream,
            rank == 0u ? partial_o_f32 : inbox_o, rank == 0u ? partial_lse_f32 : inbox_lse,
            rank == 1u ? partial_o_f32 : inbox_o, rank == 1u ? partial_lse_f32 : inbox_lse,
            out_local_bf16, rows, full_q_heads, local_q_heads, q_head_offset, head_dim);
        err = hipGetLastError();
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: dcp_lse host merge failed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    std::vector<bf16_t> merged(static_cast<std::size_t>(rows) * local_q_heads * head_dim);
    for (std::uint32_t row = 0u; row < rows; ++row) {
        for (std::uint32_t lqh = 0u; lqh < local_q_heads; ++lqh) {
            const std::uint32_t gqh = q_head_offset + lqh;
            const std::size_t lse_idx = static_cast<std::size_t>(row) * full_q_heads + gqh;
            float mg = -std::numeric_limits<float>::infinity();
            for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                const float mp = residency_->dcp_host_lse_staging[p][lse_idx];
                if (mp > mg) mg = mp;
            }
            bf16_t* dst = merged.data() + (static_cast<std::size_t>(row) * local_q_heads + lqh) * head_dim;
            if (!std::isfinite(mg)) {
                for (std::uint32_t d = 0u; d < head_dim; ++d) dst[d] = host_f32_to_bf16(0.0f);
                continue;
            }
            std::array<float, kMaxTpRanks> w{};
            float denom = 0.0f;
            for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                const float mp = residency_->dcp_host_lse_staging[p][lse_idx];
                w[p] = std::isfinite(mp) ? std::exp(mp - mg) : 0.0f;
                denom += w[p];
            }
            const float inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
            const std::size_t o_base = lse_idx * head_dim;
            for (std::uint32_t d = 0u; d < head_dim; ++d) {
                float acc = 0.0f;
                for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                    acc += w[p] * residency_->dcp_host_o_staging[p][o_base + d];
                }
                dst[d] = host_f32_to_bf16(acc * inv_denom);
            }
        }
    }
    if (hipMemcpyAsync(out_local_bf16, merged.data(), merged.size() * sizeof(bf16_t),
                       hipMemcpyHostToDevice, rr.stream) != hipSuccess ||
        hipStreamSynchronize(rr.stream) != hipSuccess) {
        return Status::hip_error("mistral5: dcp_lse H2D failed",
                                 hipGetErrorString(hipGetLastError()), __FILE__, __LINE__);
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: dcp_lse aborted", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::all_reduce_argmax(
    std::uint32_t rank,
    float local_val,
    std::int32_t local_id,
    std::int32_t& out_global_id) {
    if (tp_size_ <= 1u) {
        out_global_id = local_id;
        return Status::make_ok();
    }
    argmax_vals_[rank] = local_val;
    argmax_ids_[rank] = local_id;
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: argmax barrier aborted", __FILE__, __LINE__);
    }
    float best_v = argmax_vals_[0];
    std::int32_t best_id = argmax_ids_[0];
    for (std::uint32_t r = 1u; r < tp_size_; ++r) {
        if (argmax_vals_[r] > best_v ||
            (argmax_vals_[r] == best_v && argmax_ids_[r] < best_id)) {
            best_v = argmax_vals_[r];
            best_id = argmax_ids_[r];
        }
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: argmax barrier aborted", __FILE__, __LINE__);
    }
    out_global_id = best_id;
    return Status::make_ok();
}

bool probe_p2p_reduce(Residency& residency) noexcept {
    const std::uint32_t tp = residency.tp_size;
    if (tp != 2u && tp != 4u) return false;
    if (residency.p2p_comm_bufs.size() < tp || residency.p2p_hier_bufs.size() < tp ||
        residency.p2p_signal_flags.size() < tp || residency.p2p_epoch_counters.size() < tp ||
        residency.ranks.size() < tp) {
        return false;
    }
    constexpr std::uint32_t kProbeCount = 64u;
    if (residency.p2p_comm_slot_elems < kProbeCount) return false;
    for (const auto& rr : residency.ranks) {
        if (static_cast<std::size_t>(rr.ws.max_batch_rows) *
                std::max(residency.config.dim, residency.config.moe.expert_latent_dim) < kProbeCount ||
            !rr.abort_device || !rr.barrier_timeout_ticks) return false;
    }
    std::array<bf16_t, kProbeCount> init_vals{};
    for (std::uint32_t r = 0u; r < tp; ++r) {
        // 自ランクの二重加算や位置ずれも検出する。合計は BF16 で正確に表せる整数。
        for (std::uint32_t i = 0u; i < kProbeCount; ++i) {
            init_vals[i] = host_f32_to_bf16(static_cast<float>((1u << r) + i % 17u));
        }
        if (residency.p2p_comm_bufs[r] == nullptr || residency.p2p_hier_bufs[r] == nullptr ||
            residency.p2p_signal_flags[r] == nullptr || residency.p2p_epoch_counters[r] == nullptr ||
            residency.ranks[r].ws.tp_reduce_buf == nullptr) {
            return false;
        }
        if (hipSetDevice(residency.ranks[r].device_id) != hipSuccess) return false;
        if (hipMemcpyAsync(
                residency.ranks[r].ws.tp_reduce_buf, init_vals.data(),
                kProbeCount * sizeof(bf16_t), hipMemcpyHostToDevice,
                residency.ranks[r].stream) != hipSuccess ||
            hipStreamSynchronize(residency.ranks[r].stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }

    if (!residency.abort_host) return false;
    const bool saved_p2p = residency.p2p_enabled;
    (void)hipGetLastError();
    residency.p2p_enabled = true;
    try {
        TpTeam probe_team(residency);
        const Status st = probe_team.run([&](std::uint32_t rank) -> Status {
            probe_team.reset_p2p_cursors(rank);
            Status ar = probe_team.all_reduce_bf16(
                rank, residency.ranks[rank].ws.tp_reduce_buf, kProbeCount);
            if (!ar.ok()) return ar;
            const hipError_t sync_err = hipStreamSynchronize(residency.ranks[rank].stream);
            if (sync_err != hipSuccess) {
                return Status::hip_error("mistral5: probe sync failed",
                                         hipGetErrorString(sync_err), __FILE__, __LINE__);
            }
            return Status::make_ok();
        });
        residency.p2p_enabled = saved_p2p;
        if (!st.ok()) {
            (void)hipGetLastError();
            return false;
        }
    } catch (...) {
        residency.p2p_enabled = saved_p2p;
        return false;
    }

    for (std::uint32_t r = 0u; r < tp; ++r) {
        auto& rr = residency.ranks[r];
        if (hipSetDevice(rr.device_id) != hipSuccess) return false;
        std::array<bf16_t, kProbeCount> out_vals{};
        if (hipMemcpyAsync(
                out_vals.data(), rr.ws.tp_reduce_buf,
                kProbeCount * sizeof(bf16_t), hipMemcpyDeviceToHost,
                rr.stream) != hipSuccess ||
            hipStreamSynchronize(rr.stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
        for (std::uint32_t i = 0u; i < kProbeCount; ++i) {
            const float expected = static_cast<float>((1u << tp) - 1u + tp * (i % 17u));
            if (host_bf16_to_f32(out_vals[i]) != expected) {
                return false;
            }
        }
    }

    // Reset barrier flags and epochs cleanly to 0 after probe.
    const std::size_t flag_bytes =
        (static_cast<std::size_t>(kMistral5P2pMaxBarriers) * kMaxTpRanks + kMaxTpRanks) *
        sizeof(std::uint32_t);
    const std::size_t ep_bytes =
        static_cast<std::size_t>(kMistral5P2pMaxBarriers) * sizeof(std::uint32_t);
    for (std::uint32_t r = 0u; r < tp; ++r) {
        if (hipSetDevice(residency.ranks[r].device_id) != hipSuccess) return false;
        if (hipMemsetAsync(residency.p2p_signal_flags[r], 0, flag_bytes, residency.ranks[r].stream) != hipSuccess ||
            hipMemsetAsync(residency.p2p_epoch_counters[r], 0, ep_bytes, residency.ranks[r].stream) != hipSuccess ||
            hipStreamSynchronize(residency.ranks[r].stream) != hipSuccess) {
            (void)hipGetLastError();
            return false;
        }
    }
    return true;
}

}  // namespace shelf::mistral5
