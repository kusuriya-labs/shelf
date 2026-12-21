#include <shelf/models/mistral5/tp_team.h>
#include <shelf/kernels/optimized/sampling_rng.h>
#include <shelf/models/mistral5/dsa.h>
#include <shelf/models/mistral5/ops.h>

#include <hip/hip_fp16.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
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

struct DcpTopkPackedPeerPtrs {
    const std::uint32_t* packed[4];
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

__device__ __forceinline__ std::uint16_t tp_f32_to_fp16_clamped_bits(float v) {
    if (v != v) return 0x7e00u;
    if (v > 65504.0f) v = 65504.0f;
    else if (v < -65504.0f) v = -65504.0f;
    return __half_as_ushort(__float2half_rn(v));
}

__device__ __forceinline__ std::uint16_t tp_fp16_bits_to_ordered_u16(std::uint16_t h) {
    if ((h & 0x7fffu) > 0x7c00u) return 0u;
    if ((h & 0x7fffu) == 0u) return 0x8000u;
    return (h & 0x8000u) ? static_cast<std::uint16_t>(~h)
                         : static_cast<std::uint16_t>(h ^ 0x8000u);
}

__device__ __forceinline__ std::uint32_t tp_pack_pos_score_u16f16(std::int32_t pos, float score) {
    const std::uint32_t p16 = static_cast<std::uint32_t>(pos) & 0xffffu;
    const std::uint32_t h16 = static_cast<std::uint32_t>(tp_f32_to_fp16_clamped_bits(score));
    return p16 | (h16 << 16u);
}

__device__ __forceinline__ std::uint32_t tp_direct_row(std::uint32_t* epochs, std::uint32_t rows) {
    return p2p_direct_row(blockIdx.x, rows, [=](std::uint32_t limit) {
        __shared__ std::uint32_t ticket;
        if (threadIdx.x == 0u) ticket = atomicInc(epochs + kMistral5P2pMaxBarriers, limit);
        __syncthreads();
        return ticket;
    });
}

__device__ __forceinline__ void tp_timeout(
    P2pAbort* state, P2pWaitInfo wait, std::uint32_t rank, std::uint32_t peer,
    std::uint32_t barrier, std::uint32_t epoch, std::uint32_t seen) {
    const auto slot = rank * kMistral5MaxBatchRows + blockIdx.x;
    state->records[slot] = {wait, peer, barrier, epoch, seen};
    __hip_atomic_store(&state->flag, 2u + slot, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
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

__device__ __forceinline__ float tp_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float tp_wave32_sum(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ float tp_block256_sum(float x, float* smem) {
    x = tp_wave32_sum(x);
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) smem[wid] = x;
    __syncthreads();
    return ((smem[0] + smem[4]) + (smem[2] + smem[6])) +
           ((smem[1] + smem[5]) + (smem[3] + smem[7]));
}

__device__ __forceinline__ void tp_block256_sum_pair(
    float x1, float x2, float* smem16, float& out1, float& out2) {
    x1 = tp_wave32_sum(x1);
    x2 = tp_wave32_sum(x2);
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        smem16[wid] = x1;
        smem16[8u + wid] = x2;
    }
    __syncthreads();
    out1 = ((smem16[0] + smem16[4]) + (smem16[2] + smem16[6])) +
           ((smem16[1] + smem16[5]) + (smem16[3] + smem16[7]));
    out2 = ((smem16[8] + smem16[12]) + (smem16[10] + smem16[14])) +
           ((smem16[9] + smem16[13]) + (smem16[11] + smem16[15]));
}

__device__ __forceinline__ void tp_p2p_wait_peer_epoch(
    std::uint32_t epoch,
    std::uint32_t* local_flags,
    std::uint32_t peer_rank,
    std::uint32_t barrier_id,
    P2pAbort* abort_state,
    P2pWaitInfo wait) {
    const auto started = static_cast<std::uint64_t>(wall_clock64());
    std::uint32_t spins = 0u;
    std::uint32_t* my_flag = local_flags + barrier_id * kMaxTpRanks + peer_rank;
    for (;;) {
        const auto seen = __hip_atomic_load(my_flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (p2p_epoch_reached(seen, epoch)) break;
        if ((++spins & 63u) == 0u) {
            if (__hip_atomic_load(&abort_state->flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) return;
            if (static_cast<std::uint64_t>(wall_clock64()) - started > wait.ticks) {
                tp_timeout(abort_state, wait, 1u - peer_rank, peer_rank, barrier_id, epoch, seen);
                return;
            }
        }
        __builtin_amdgcn_s_sleep(1);
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void tp_p2p_signal_and_wait_peer(
    std::uint32_t* local_epoch,
    std::uint32_t* local_flags,
    std::uint32_t* peer_flags,
    std::uint32_t self_rank,
    std::uint32_t peer_rank,
    std::uint32_t barrier_id,
    P2pAbort* abort_state,
    P2pWaitInfo wait) {
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    const std::uint32_t epoch = local_epoch[barrier_id] + 1u;
    local_epoch[barrier_id] = epoch;
    __hip_atomic_store(
        peer_flags + barrier_id * kMaxTpRanks + self_rank,
        epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

    tp_p2p_wait_peer_epoch(epoch, local_flags, peer_rank, barrier_id, abort_state, wait);
}

__global__ void __launch_bounds__(256) mistral5_gather_logits_kernel(
    float* __restrict__ dst, const float* __restrict__ src,
    std::uint32_t vocab, std::uint32_t local_vocab, std::uint32_t vocab_offset) {
    const std::size_t row = blockIdx.y;
    const std::size_t col = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (col < local_vocab) {
        __hip_atomic_store(dst + row * vocab + vocab_offset + col,
                           src[row * local_vocab + col], __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_push1_bytes_kernel(
    std::uint8_t* __restrict__ dst,
    const std::uint8_t* __restrict__ src,
    std::uint64_t bytes,
    std::uint32_t aligned16) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    const std::uint64_t vectors = aligned16 != 0u ? (bytes >> 4u) : 0u;
    for (std::uint64_t v = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        reinterpret_cast<uint4*>(dst)[v] = reinterpret_cast<const uint4*>(src)[v];
    }
    const std::uint64_t tail = vectors << 4u;
    for (std::uint64_t i = tail + static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < bytes; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_push3_bytes_kernel(
    std::uint8_t* __restrict__ dst0,
    std::uint8_t* __restrict__ dst1,
    std::uint8_t* __restrict__ dst2,
    const std::uint8_t* __restrict__ src,
    std::uint64_t bytes,
    std::uint32_t aligned16) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    const std::uint64_t vectors = aligned16 != 0u ? (bytes >> 4u) : 0u;
    for (std::uint64_t v = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        const uint4 val = reinterpret_cast<const uint4*>(src)[v];
        reinterpret_cast<uint4*>(dst0)[v] = val;
        reinterpret_cast<uint4*>(dst1)[v] = val;
        reinterpret_cast<uint4*>(dst2)[v] = val;
    }
    const std::uint64_t tail = vectors << 4u;
    for (std::uint64_t i = tail + static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < bytes; i += stride) {
        const std::uint8_t val = src[i];
        dst0[i] = val;
        dst1[i] = val;
        dst2[i] = val;
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_pack_push1_dcp_topk_u16f16_kernel(
    std::uint32_t* __restrict__ dst,
    const float* __restrict__ scores,
    const std::int32_t* __restrict__ pos,
    std::uint64_t elems,
    std::uint32_t aligned16,
    std::uint32_t* __restrict__ dst_counts,
    const std::uint32_t* __restrict__ src_counts,
    std::uint32_t rows) {
    const std::uint64_t gid = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    const std::uint64_t vecs = aligned16 != 0u ? (elems >> 2u) : 0u;
    for (std::uint64_t v = gid; v < vecs; v += stride) {
        const float4 sc = reinterpret_cast<const float4*>(scores)[v];
        const int4 ps = reinterpret_cast<const int4*>(pos)[v];
        reinterpret_cast<uint4*>(dst)[v] = make_uint4(
            tp_pack_pos_score_u16f16(ps.x, sc.x),
            tp_pack_pos_score_u16f16(ps.y, sc.y),
            tp_pack_pos_score_u16f16(ps.z, sc.z),
            tp_pack_pos_score_u16f16(ps.w, sc.w));
    }
    const std::uint64_t tail = vecs << 2u;
    for (std::uint64_t i = tail + gid; i < elems; i += stride) {
        dst[i] = tp_pack_pos_score_u16f16(pos[i], scores[i]);
    }
    if (dst_counts != nullptr && src_counts != nullptr) {
        for (std::uint64_t r = gid; r < rows; r += stride) {
            dst_counts[r] = src_counts[r];
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_pack_push3_dcp_topk_u16f16_kernel(
    std::uint32_t* __restrict__ dst0,
    std::uint32_t* __restrict__ dst1,
    std::uint32_t* __restrict__ dst2,
    const float* __restrict__ scores,
    const std::int32_t* __restrict__ pos,
    std::uint64_t elems,
    std::uint32_t aligned16) {
    const std::uint64_t stride = static_cast<std::uint64_t>(blockDim.x) * gridDim.x;
    const std::uint64_t vecs = aligned16 != 0u ? (elems >> 2u) : 0u;
    for (std::uint64_t v = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vecs; v += stride) {
        const float4 sc = reinterpret_cast<const float4*>(scores)[v];
        const int4 ps = reinterpret_cast<const int4*>(pos)[v];
        const uint4 val = make_uint4(
            tp_pack_pos_score_u16f16(ps.x, sc.x),
            tp_pack_pos_score_u16f16(ps.y, sc.y),
            tp_pack_pos_score_u16f16(ps.z, sc.z),
            tp_pack_pos_score_u16f16(ps.w, sc.w));
        reinterpret_cast<uint4*>(dst0)[v] = val;
        reinterpret_cast<uint4*>(dst1)[v] = val;
        reinterpret_cast<uint4*>(dst2)[v] = val;
    }
    const std::uint64_t tail = vecs << 2u;
    for (std::uint64_t i = tail + static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < elems; i += stride) {
        const std::uint32_t val = tp_pack_pos_score_u16f16(pos[i], scores[i]);
        dst0[i] = val;
        dst1[i] = val;
        dst2[i] = val;
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_oneshot_ar2_bf16_kernel(
    bf16_t* __restrict__ data,
    bf16_t* __restrict__ my_inbox,
    bf16_t* __restrict__ peer_inbox,
    std::uint32_t* local_epoch,
    std::uint32_t* local_flags,
    std::uint32_t* peer_flags,
    std::uint32_t self_rank,
    std::uint32_t barrier_id,
    std::uint64_t count,
    std::uint32_t aligned16,
    P2pAbort* abort_state,
    P2pWaitInfo wait) {
    const std::uint32_t tid = threadIdx.x;
    const std::uint64_t vectors = aligned16 != 0u ? (count >> 3u) : 0u;
    for (std::uint64_t v = tid; v < vectors; v += 256u) {
        reinterpret_cast<uint4*>(peer_inbox)[v] = reinterpret_cast<const uint4*>(data)[v];
    }
    const std::uint64_t tail = vectors << 3u;
    for (std::uint64_t i = tail + tid; i < count; i += 256u) {
        peer_inbox[i] = data[i];
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0u) {
        tp_p2p_signal_and_wait_peer(
            local_epoch, local_flags, peer_flags, self_rank, 1u - self_rank,
            barrier_id, abort_state, wait);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    for (std::uint64_t v = tid; v < vectors; v += 256u) {
        const uint4 a = reinterpret_cast<const uint4*>(data)[v];
        const uint4 b = reinterpret_cast<const uint4*>(my_inbox)[v];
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
        reinterpret_cast<uint4*>(data)[v] = make_uint4(rw[0], rw[1], rw[2], rw[3]);
    }
    for (std::uint64_t i = tail + tid; i < count; i += 256u) {
        data[i] = f32_to_bf16_tp(bf16_to_f32_tp(data[i]) + bf16_to_f32_tp(my_inbox[i]));
    }
}

template <bool kHasRead2, std::uint32_t kFixedStreams, bool kSkipPush>
__global__ void __launch_bounds__(256) mistral5_p2p_ar2_wr_fused_kernel(
    const bf16_t* __restrict__ data,
    const bf16_t* __restrict__ extra_update,
    bf16_t* __restrict__ my_inbox,
    bf16_t* __restrict__ peer_inbox,
    std::uint32_t* local_epoch,
    std::uint32_t* local_flags,
    std::uint32_t* peer_flags,
    std::uint32_t self_rank,
    std::uint32_t barrier_id,
    P2pAbort* abort_state,
    P2pWaitInfo wait,
    float* __restrict__ residual_streams,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read1_logit,
    const bf16_t* __restrict__ norm1_weight,
    bf16_t* __restrict__ read1_out,
    const float* __restrict__ read2_logit,
    const bf16_t* __restrict__ norm2_weight,
    bf16_t* __restrict__ read2_out,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps) {
    __shared__ float s_reduce[16];
    __shared__ float s_write[8];
    __shared__ float s_ret[8];
    __shared__ float s_r1[8];
    __shared__ float s_r2[8];

    const std::uint32_t row = kSkipPush ? blockIdx.x : tp_direct_row(local_epoch, rows);
    if (row >= rows) return;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t nstreams = kFixedStreams != 0u ? kFixedStreams : num_streams;
    const std::uint32_t my_bid = (barrier_id + row) % kMistral5P2pMaxBarriers;
    const bf16_t* own_row = data + static_cast<std::size_t>(row) * dim;
    if constexpr (!kSkipPush) {
        uint4* peer_out = reinterpret_cast<uint4*>(peer_inbox + static_cast<std::size_t>(row) * dim);
        for (std::uint32_t v = tid; v < (dim >> 3u); v += 256u) {
            peer_out[v] = reinterpret_cast<const uint4*>(own_row)[v];
        }
    }
    if (tid < nstreams && tid < 8u) {
        s_write[tid] = 2.0f * tp_sigmoid(write_logit[tid]);
        s_ret[tid] = 1.0f - max_forget * tp_sigmoid(-retention_logit[tid]);
        s_r1[tid] = tp_sigmoid(read1_logit[tid]);
        if constexpr (kHasRead2) {
            s_r2[tid] = tp_sigmoid(read2_logit[tid]);
        }
    }
    if constexpr (!kSkipPush) {
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (tid == 0u) {
            tp_p2p_signal_and_wait_peer(
                local_epoch, local_flags, peer_flags, self_rank, 1u - self_rank,
                my_bid, abort_state, wait);
        }
    } else {
        if (tid == 0u) {
            tp_p2p_wait_peer_epoch(
                local_epoch[my_bid], local_flags, 1u - self_rank,
                my_bid, abort_state, wait);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    const std::uint32_t vec_dim = dim >> 2u;
    float4* rs_v = reinterpret_cast<float4*>(
        residual_streams + static_cast<std::size_t>(row) * nstreams * dim);
    const uint2* own_v = reinterpret_cast<const uint2*>(own_row);
    const uint2* peer_v = reinterpret_cast<const uint2*>(my_inbox + static_cast<std::size_t>(row) * dim);
    const uint2* ext_v = extra_update != nullptr
        ? reinterpret_cast<const uint2*>(extra_update + static_cast<std::size_t>(row) * dim)
        : nullptr;

    uint2 reg_x1[4];
    uint2 reg_x2[kHasRead2 ? 4u : 1u];
    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    #pragma unroll
    for (std::uint32_t it = 0u; it < 4u; ++it) {
        const std::uint32_t v = it * 256u + tid;
        if (v < vec_dim) {
            const uint2 ow = own_v[v];
            const uint2 pr = peer_v[v];
            float u0 = bf16_to_f32_tp(f32_to_bf16_tp(
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(ow.x & 0xffffu)}) +
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(pr.x & 0xffffu)})));
            float u1 = bf16_to_f32_tp(f32_to_bf16_tp(
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(ow.x >> 16u)}) +
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(pr.x >> 16u)})));
            float u2 = bf16_to_f32_tp(f32_to_bf16_tp(
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(ow.y & 0xffffu)}) +
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(pr.y & 0xffffu)})));
            float u3 = bf16_to_f32_tp(f32_to_bf16_tp(
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(ow.y >> 16u)}) +
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(pr.y >> 16u)})));
            if (ext_v != nullptr) {
                const uint2 er = ext_v[v];
                u0 = bf16_to_f32_tp(f32_to_bf16_tp(u0 + bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(er.x & 0xffffu)})));
                u1 = bf16_to_f32_tp(f32_to_bf16_tp(u1 + bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(er.x >> 16u)})));
                u2 = bf16_to_f32_tp(f32_to_bf16_tp(u2 + bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(er.y & 0xffffu)})));
                u3 = bf16_to_f32_tp(f32_to_bf16_tp(u3 + bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(er.y >> 16u)})));
            }
            float m1x = 0.0f, m1y = 0.0f, m1z = 0.0f, m1w = 0.0f;
            float m2x = 0.0f, m2y = 0.0f, m2z = 0.0f, m2w = 0.0f;
            auto body_s = [&](std::uint32_t s) {
                const std::size_t idx = static_cast<std::size_t>(s) * vec_dim + v;
                float4 r = rs_v[idx];
                const float ret = s_ret[s];
                const float wr = s_write[s];
                r.x = fmaf(r.x, ret, u0 * wr);
                r.y = fmaf(r.y, ret, u1 * wr);
                r.z = fmaf(r.z, ret, u2 * wr);
                r.w = fmaf(r.w, ret, u3 * wr);
                rs_v[idx] = r;
                const float r1s = s_r1[s];
                m1x = fmaf(r1s, r.x, m1x);
                m1y = fmaf(r1s, r.y, m1y);
                m1z = fmaf(r1s, r.z, m1z);
                m1w = fmaf(r1s, r.w, m1w);
                if constexpr (kHasRead2) {
                    const float r2s = s_r2[s];
                    m2x = fmaf(r2s, r.x, m2x);
                    m2y = fmaf(r2s, r.y, m2y);
                    m2z = fmaf(r2s, r.z, m2z);
                    m2w = fmaf(r2s, r.w, m2w);
                }
            };
            if constexpr (kFixedStreams != 0u) {
                #pragma unroll
                for (std::uint32_t s = 0u; s < kFixedStreams; ++s) body_s(s);
            } else {
                for (std::uint32_t s = 0u; s < nstreams; ++s) body_s(s);
            }

            const bf16_t b10 = f32_to_bf16_tp(m1x);
            const bf16_t b11 = f32_to_bf16_tp(m1y);
            const bf16_t b12 = f32_to_bf16_tp(m1z);
            const bf16_t b13 = f32_to_bf16_tp(m1w);
            const float x10 = bf16_to_f32_tp(b10);
            const float x11 = bf16_to_f32_tp(b11);
            const float x12 = bf16_to_f32_tp(b12);
            const float x13 = bf16_to_f32_tp(b13);
            sum_sq1 = fmaf(x10, x10, sum_sq1);
            sum_sq1 = fmaf(x11, x11, sum_sq1);
            sum_sq1 = fmaf(x12, x12, sum_sq1);
            sum_sq1 = fmaf(x13, x13, sum_sq1);
            reg_x1[it] = make_uint2(
                static_cast<std::uint32_t>(b10.data) | (static_cast<std::uint32_t>(b11.data) << 16u),
                static_cast<std::uint32_t>(b12.data) | (static_cast<std::uint32_t>(b13.data) << 16u));

            if constexpr (kHasRead2) {
                const bf16_t b20 = f32_to_bf16_tp(m2x);
                const bf16_t b21 = f32_to_bf16_tp(m2y);
                const bf16_t b22 = f32_to_bf16_tp(m2z);
                const bf16_t b23 = f32_to_bf16_tp(m2w);
                const float x20 = bf16_to_f32_tp(b20);
                const float x21 = bf16_to_f32_tp(b21);
                const float x22 = bf16_to_f32_tp(b22);
                const float x23 = bf16_to_f32_tp(b23);
                sum_sq2 = fmaf(x20, x20, sum_sq2);
                sum_sq2 = fmaf(x21, x21, sum_sq2);
                sum_sq2 = fmaf(x22, x22, sum_sq2);
                sum_sq2 = fmaf(x23, x23, sum_sq2);
                reg_x2[it] = make_uint2(
                    static_cast<std::uint32_t>(b20.data) | (static_cast<std::uint32_t>(b21.data) << 16u),
                    static_cast<std::uint32_t>(b22.data) | (static_cast<std::uint32_t>(b23.data) << 16u));
            }
        } else {
            reg_x1[it] = make_uint2(0u, 0u);
            if constexpr (kHasRead2) {
                reg_x2[it] = make_uint2(0u, 0u);
            }
        }
    }

    float inv_rms1 = 0.0f;
    float inv_rms2 = 0.0f;
    if constexpr (kHasRead2) {
        float tot1 = 0.0f, tot2 = 0.0f;
        tp_block256_sum_pair(sum_sq1, sum_sq2, s_reduce, tot1, tot2);
        inv_rms1 = rsqrtf(tot1 / static_cast<float>(dim) + eps);
        inv_rms2 = rsqrtf(tot2 / static_cast<float>(dim) + eps);
    } else {
        inv_rms1 = rsqrtf(tp_block256_sum(sum_sq1, s_reduce) / static_cast<float>(dim) + eps);
    }

    const uint2* nw1_v = reinterpret_cast<const uint2*>(norm1_weight);
    uint2* dst1_v = reinterpret_cast<uint2*>(read1_out + static_cast<std::size_t>(row) * dim);
    const uint2* nw2_v = kHasRead2 ? reinterpret_cast<const uint2*>(norm2_weight) : nullptr;
    uint2* dst2_v = kHasRead2 ? reinterpret_cast<uint2*>(read2_out + static_cast<std::size_t>(row) * dim) : nullptr;

    #pragma unroll
    for (std::uint32_t it = 0u; it < 4u; ++it) {
        const std::uint32_t v = it * 256u + tid;
        if (v < vec_dim) {
            const uint2 rx1 = reg_x1[it];
            const uint2 w1 = nw1_v[v];
            const std::uint32_t o10 = f32_to_bf16_tp(
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(rx1.x & 0xffffu)}) * inv_rms1 *
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(w1.x & 0xffffu)})).data;
            const std::uint32_t o11 = f32_to_bf16_tp(
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(rx1.x >> 16u)}) * inv_rms1 *
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(w1.x >> 16u)})).data;
            const std::uint32_t o12 = f32_to_bf16_tp(
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(rx1.y & 0xffffu)}) * inv_rms1 *
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(w1.y & 0xffffu)})).data;
            const std::uint32_t o13 = f32_to_bf16_tp(
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(rx1.y >> 16u)}) * inv_rms1 *
                bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(w1.y >> 16u)})).data;
            dst1_v[v] = make_uint2(o10 | (o11 << 16u), o12 | (o13 << 16u));

            if constexpr (kHasRead2) {
                const uint2 rx2 = reg_x2[it];
                const uint2 w2 = nw2_v[v];
                const std::uint32_t o20 = f32_to_bf16_tp(
                    bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(rx2.x & 0xffffu)}) * inv_rms2 *
                    bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(w2.x & 0xffffu)})).data;
                const std::uint32_t o21 = f32_to_bf16_tp(
                    bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(rx2.x >> 16u)}) * inv_rms2 *
                    bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(w2.x >> 16u)})).data;
                const std::uint32_t o22 = f32_to_bf16_tp(
                    bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(rx2.y & 0xffffu)}) * inv_rms2 *
                    bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(w2.y & 0xffffu)})).data;
                const std::uint32_t o23 = f32_to_bf16_tp(
                    bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(rx2.y >> 16u)}) * inv_rms2 *
                    bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(w2.y >> 16u)})).data;
                dst2_v[v] = make_uint2(o20 | (o21 << 16u), o22 | (o23 << 16u));
            }
        }
    }
}

template <bool kHasExtraB, bool kHasResOut, bool kSkipPush>
__global__ void __launch_bounds__(256) mistral5_p2p_ar2_mtp_add_rmsnorm_kernel(
    const bf16_t* __restrict__ data,
    const bf16_t* __restrict__ residual_a,
    const bf16_t* __restrict__ extra_b,
    const bf16_t* __restrict__ norm_weight,
    bf16_t* __restrict__ residual_out,
    bf16_t* __restrict__ norm_out,
    bf16_t* __restrict__ my_inbox,
    bf16_t* __restrict__ peer_inbox,
    std::uint32_t* local_epoch,
    std::uint32_t* local_flags,
    std::uint32_t* peer_flags,
    std::uint32_t self_rank,
    std::uint32_t barrier_id,
    P2pAbort* abort_state,
    P2pWaitInfo wait,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps) {
    __shared__ float s_reduce[8];
    const std::uint32_t row = kSkipPush ? blockIdx.x : tp_direct_row(local_epoch, rows);
    if (row >= rows) return;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t my_bid = (barrier_id + row) % kMistral5P2pMaxBarriers;
    const std::size_t row_off = static_cast<std::size_t>(row) * dim;
    if constexpr (!kSkipPush) {
        uint4* peer_out = reinterpret_cast<uint4*>(peer_inbox + row_off);
        for (std::uint32_t v = tid; v < (dim >> 3u); v += 256u) {
            peer_out[v] = reinterpret_cast<const uint4*>(data + row_off)[v];
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (tid == 0u) {
            tp_p2p_signal_and_wait_peer(
                local_epoch, local_flags, peer_flags, self_rank, 1u - self_rank,
                my_bid, abort_state, wait);
        }
    } else {
        if (tid == 0u) {
            tp_p2p_wait_peer_epoch(
                local_epoch[my_bid], local_flags, 1u - self_rank,
                my_bid, abort_state, wait);
        }
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    __shared__ std::uint16_t sums[4096];
    float sum_sq = 0.0f;
    for (std::uint32_t d = tid; d < dim; d += 256u) {
        const std::size_t i = row_off + d;
        const bf16_t ar = f32_to_bf16_tp(bf16_to_f32_tp(data[i]) + bf16_to_f32_tp(my_inbox[i]));
        float value = bf16_to_f32_tp(residual_a[i]);
        if constexpr (kHasExtraB) value += bf16_to_f32_tp(extra_b[i]);
        const bf16_t sum = f32_to_bf16_tp(value + bf16_to_f32_tp(ar));
        if constexpr (kHasResOut) residual_out[i] = sum;
        sums[d] = sum.data;
        const float x = bf16_to_f32_tp(sum);
        sum_sq += x * x;
    }
    const float inv_rms = rsqrtf(tp_block256_sum(sum_sq, s_reduce) / static_cast<float>(dim) + eps);
    for (std::uint32_t d = tid; d < dim; d += 256u) {
        const float x = bf16_to_f32_tp(bf16_t{sums[d]});
        norm_out[row_off + d] = f32_to_bf16_tp(x * inv_rms * bf16_to_f32_tp(norm_weight[d]));
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_push_moe_combine_tp2_kernel(
    const bf16_t* __restrict__ moe_w2_compact,
    const float* __restrict__ topk_weights,
    bf16_t* __restrict__ latent_acc,
    bf16_t* __restrict__ peer_inbox,
    std::uint32_t* local_epoch,
    std::uint32_t* peer_flags,
    std::uint32_t self_rank,
    std::uint32_t barrier_id,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t aligned16) {
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t my_bid = (barrier_id + row) % kMistral5P2pMaxBarriers;
    const float* w_row = topk_weights + static_cast<std::size_t>(row) * topk;
    const std::size_t slot_base = static_cast<std::size_t>(row) * topk;
    const std::size_t out_base = static_cast<std::size_t>(row) * latent_dim;

    if (aligned16 != 0u && (latent_dim & 7u) == 0u) {
        const std::uint32_t vec8 = latent_dim >> 3u;
        uint4* acc_v4 = reinterpret_cast<uint4*>(latent_acc + out_base);
        uint4* peer_v4 = reinterpret_cast<uint4*>(peer_inbox + out_base);
        for (std::uint32_t v = tid; v < vec8; v += 256u) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            for (std::uint32_t k = 0u; k < topk; ++k) {
                const float wk = w_row[k];
                const uint4 x = reinterpret_cast<const uint4*>(
                    moe_w2_compact + (slot_base + k) * latent_dim)[v];
                a0 += wk * bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(x.x & 0xffffu)});
                a1 += wk * bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(x.x >> 16u)});
                a2 += wk * bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(x.y & 0xffffu)});
                a3 += wk * bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(x.y >> 16u)});
                a4 += wk * bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(x.z & 0xffffu)});
                a5 += wk * bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(x.z >> 16u)});
                a6 += wk * bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(x.w & 0xffffu)});
                a7 += wk * bf16_to_f32_tp(bf16_t{static_cast<std::uint16_t>(x.w >> 16u)});
            }
            const uint4 out_v = make_uint4(
                static_cast<std::uint32_t>(f32_to_bf16_tp(a0).data) | (static_cast<std::uint32_t>(f32_to_bf16_tp(a1).data) << 16u),
                static_cast<std::uint32_t>(f32_to_bf16_tp(a2).data) | (static_cast<std::uint32_t>(f32_to_bf16_tp(a3).data) << 16u),
                static_cast<std::uint32_t>(f32_to_bf16_tp(a4).data) | (static_cast<std::uint32_t>(f32_to_bf16_tp(a5).data) << 16u),
                static_cast<std::uint32_t>(f32_to_bf16_tp(a6).data) | (static_cast<std::uint32_t>(f32_to_bf16_tp(a7).data) << 16u));
            acc_v4[v] = out_v;
            peer_v4[v] = out_v;
        }
    } else {
        for (std::uint32_t d = tid; d < latent_dim; d += 256u) {
            float acc = 0.0f;
            for (std::uint32_t k = 0u; k < topk; ++k) {
                acc += w_row[k] *
                       bf16_to_f32_tp(moe_w2_compact[(slot_base + k) * latent_dim + d]);
            }
            const bf16_t v = f32_to_bf16_tp(acc);
            latent_acc[out_base + d] = v;
            peer_inbox[out_base + d] = v;
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0u) {
        const std::uint32_t epoch = local_epoch[my_bid] + 1u;
        local_epoch[my_bid] = epoch;
        __hip_atomic_store(
            peer_flags + my_bid * kMaxTpRanks + self_rank,
            epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_push_bf16_signal_tp2_kernel(
    const bf16_t* __restrict__ src,
    bf16_t* __restrict__ peer_inbox,
    std::uint32_t* local_epoch,
    std::uint32_t* peer_flags,
    std::uint32_t self_rank,
    std::uint32_t barrier_id,
    std::uint64_t row_elems,
    std::uint32_t aligned16) {
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t my_bid = (barrier_id + row) % kMistral5P2pMaxBarriers;
    const bf16_t* s_row = src + static_cast<std::size_t>(row) * row_elems;
    bf16_t* d_row = peer_inbox + static_cast<std::size_t>(row) * row_elems;
    const std::uint64_t vectors = aligned16 != 0u ? (row_elems >> 3u) : 0u;
    for (std::uint64_t v = tid; v < vectors; v += 256u) {
        reinterpret_cast<uint4*>(d_row)[v] = reinterpret_cast<const uint4*>(s_row)[v];
    }
    const std::uint64_t tail = vectors << 3u;
    for (std::uint64_t i = tail + tid; i < row_elems; i += 256u) {
        d_row[i] = s_row[i];
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0u) {
        const std::uint32_t epoch = local_epoch[my_bid] + 1u;
        local_epoch[my_bid] = epoch;
        __hip_atomic_store(
            peer_flags + my_bid * kMaxTpRanks + self_rank,
            epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_acquire_reduce_rmsnorm_tp2_kernel(
    bf16_t* __restrict__ latent_acc,
    const bf16_t* __restrict__ my_inbox,
    const bf16_t* __restrict__ norm_weight,
    bf16_t* __restrict__ normed_out,
    std::uint32_t* local_epoch,
    std::uint32_t* local_flags,
    std::uint32_t* peer_flags,
    std::uint32_t self_rank,
    std::uint32_t peer_rank,
    std::uint32_t barrier_id,
    P2pAbort* abort_state,
    P2pWaitInfo wait,
    std::uint32_t rows,
    std::uint32_t latent_dim,
    float eps,
    const bf16_t* __restrict__ push_data,
    bf16_t* __restrict__ push_peer_inbox,
    std::uint32_t push_dim,
    std::uint32_t push_barrier_id,
    std::uint32_t push_aligned16) {
    __shared__ float s_reduce[8];
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const std::uint32_t tid = threadIdx.x;

    if (push_data != nullptr) {
        const std::uint32_t p_bid = (push_barrier_id + row) % kMistral5P2pMaxBarriers;
        const bf16_t* s_row = push_data + static_cast<std::size_t>(row) * push_dim;
        bf16_t* d_row = push_peer_inbox + static_cast<std::size_t>(row) * push_dim;
        const std::uint32_t vectors = push_aligned16 != 0u ? (push_dim >> 3u) : 0u;
        for (std::uint32_t v = tid; v < vectors; v += 256u) {
            reinterpret_cast<uint4*>(d_row)[v] = reinterpret_cast<const uint4*>(s_row)[v];
        }
        const std::uint32_t tail = vectors << 3u;
        for (std::uint32_t i = tail + tid; i < push_dim; i += 256u) {
            d_row[i] = s_row[i];
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (tid == 0u) {
            const std::uint32_t epoch = local_epoch[p_bid] + 1u;
            local_epoch[p_bid] = epoch;
            __hip_atomic_store(
                peer_flags + p_bid * kMaxTpRanks + self_rank,
                epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    const std::uint32_t my_bid = (barrier_id + row) % kMistral5P2pMaxBarriers;
    if (tid == 0u) {
        tp_p2p_wait_peer_epoch(
            local_epoch[my_bid], local_flags, peer_rank,
            my_bid, abort_state, wait);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    const bool do_norm = (norm_weight != nullptr && normed_out != nullptr && latent_dim <= 4096u);
    const std::size_t base = static_cast<std::size_t>(row) * latent_dim;
    __shared__ std::uint16_t s_sum[4096];
    float sum_sq = 0.0f;
    for (std::uint32_t d = tid; d < latent_dim; d += 256u) {
        const bf16_t r = f32_to_bf16_tp(
            bf16_to_f32_tp(latent_acc[base + d]) + bf16_to_f32_tp(my_inbox[base + d]));
        if (do_norm) {
            s_sum[d] = r.data;
            const float x = bf16_to_f32_tp(r);
            sum_sq += x * x;
        } else {
            latent_acc[base + d] = r;
        }
    }
    if (do_norm) {
        const float inv_rms =
            rsqrtf(tp_block256_sum(sum_sq, s_reduce) / static_cast<float>(latent_dim) + eps);
        for (std::uint32_t d = tid; d < latent_dim; d += 256u) {
            const float x = bf16_to_f32_tp(bf16_t{s_sum[d]});
            normed_out[base + d] = f32_to_bf16_tp(x * inv_rms * bf16_to_f32_tp(norm_weight[d]));
        }
    }
}

__global__ void __launch_bounds__(32) mistral5_p2p_barrier_kernel(
    std::uint32_t* local_epoch,
    std::uint32_t* local_flags,
    P2pFlagPtrs peer_flags,
    std::uint32_t self_rank,
    std::uint32_t barrier_id,
    std::uint32_t peer_mask,
    P2pAbort* abort_state,
    P2pWaitInfo wait) {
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
        if (p2p_epoch_reached(seen, epoch)) {
            wait_mask &= ~(1u << p);
        } else {
            if ((++spins & 63u) == 0u) {
                if (__hip_atomic_load(&abort_state->flag, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) return;
                if (static_cast<std::uint64_t>(wall_clock64()) - started > wait.ticks) {
                    tp_timeout(abort_state, wait, self_rank, p, barrier_id, epoch, seen);
                    return;
                }
            }
            __builtin_amdgcn_s_sleep(2);
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ void __launch_bounds__(256) mistral5_p2p_reduce2_bf16_vec_kernel(
    const bf16_t* p0,
    const bf16_t* __restrict__ p1,
    bf16_t* out0,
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

__global__ void __launch_bounds__(256) mistral5_tp_allgather_q2_bf16_vec_kernel(
    const bf16_t* __restrict__ p0,
    const bf16_t* __restrict__ p1,
    bf16_t* __restrict__ full_q,
    std::uint32_t rows,
    std::uint32_t local_row_u4) {
    const std::uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= local_row_u4) return;
    const uint4* src0 = reinterpret_cast<const uint4*>(p0) + static_cast<std::size_t>(row) * local_row_u4;
    const uint4* src1 = reinterpret_cast<const uint4*>(p1) + static_cast<std::size_t>(row) * local_row_u4;
    uint4* dst = reinterpret_cast<uint4*>(full_q) + static_cast<std::size_t>(row) * (2u * local_row_u4);
    dst[tid] = src0[tid];
    dst[local_row_u4 + tid] = src1[tid];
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

__global__ void __launch_bounds__(256) mistral5_push_dcp_o_half_vec_kernel(
    float* __restrict__ peer_dst,
    const float* __restrict__ local_full,
    float* __restrict__ peer_lse_dst,
    const float* __restrict__ local_lse,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t peer_head_offset,
    std::uint32_t head_dim_u4) {
    const std::uint32_t row = blockIdx.y;
    if (row >= rows) return;
    const std::uint32_t local_row_u4 = local_q_heads * head_dim_u4;
    const std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < local_row_u4) {
        const std::size_t src_base =
            (static_cast<std::size_t>(row) * full_q_heads + peer_head_offset) * head_dim_u4;
        const std::size_t dst_base = static_cast<std::size_t>(row) * local_row_u4;
        reinterpret_cast<uint4*>(peer_dst)[dst_base + tid] =
            reinterpret_cast<const uint4*>(local_full)[src_base + tid];
    }
    if (tid < local_q_heads) {
        const std::size_t lse_idx =
            static_cast<std::size_t>(row) * full_q_heads + peer_head_offset + tid;
        peer_lse_dst[lse_idx] = local_lse[lse_idx];
    }
}

__global__ void __launch_bounds__(256) mistral5_p2p_dcp_lse_tp2_oneshot_kernel(
    const float* __restrict__ own_full_o,
    const float* __restrict__ own_lse,
    float* __restrict__ my_o_inbox,
    float* __restrict__ peer_o_inbox,
    float* __restrict__ my_lse_inbox,
    float* __restrict__ peer_lse_inbox,
    bf16_t* __restrict__ out_bf16,
    std::uint32_t* local_epoch,
    std::uint32_t* local_flags,
    std::uint32_t* peer_flags,
    std::uint32_t self_rank,
    std::uint32_t barrier_id,
    P2pAbort* abort_state,
    P2pWaitInfo wait,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t q_head_offset,
    std::uint32_t peer_head_offset,
    std::uint32_t head_dim) {
    __shared__ float s_w0[16];
    __shared__ float s_w1[16];
    __shared__ std::uint32_t s_valid[16];

    const std::uint32_t row = tp_direct_row(local_epoch, rows);
    if (row >= rows) return;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t my_bid = (barrier_id + row) % kMistral5P2pMaxBarriers;
    const std::uint32_t head_dim_u4 = head_dim >> 2u;
    const std::uint32_t local_row_u4 = local_q_heads * head_dim_u4;
    const std::size_t src_base_u4 =
        (static_cast<std::size_t>(row) * full_q_heads + peer_head_offset) * head_dim_u4;
    const std::size_t dst_base_u4 = static_cast<std::size_t>(row) * local_row_u4;

    for (std::uint32_t i = tid; i < local_row_u4; i += 256u) {
        reinterpret_cast<uint4*>(peer_o_inbox)[dst_base_u4 + i] =
            reinterpret_cast<const uint4*>(own_full_o)[src_base_u4 + i];
    }
    if (tid < local_q_heads) {
        const std::size_t peer_lse_idx =
            static_cast<std::size_t>(row) * full_q_heads + peer_head_offset + tid;
        peer_lse_inbox[peer_lse_idx] = own_lse[peer_lse_idx];
    }

    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();
    if (tid == 0u) {
        tp_p2p_signal_and_wait_peer(
            local_epoch, local_flags, peer_flags, self_rank, 1u - self_rank,
            my_bid, abort_state, wait);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    if (tid < local_q_heads && tid < 16u) {
        const std::size_t lse_idx =
            static_cast<std::size_t>(row) * full_q_heads + q_head_offset + tid;
        const float m0 = own_lse[lse_idx];
        const float m1 = my_lse_inbox[lse_idx];
        const float mg = fmaxf(m0, m1);
        if (!isfinite(mg)) {
            s_valid[tid] = 0u;
            s_w0[tid] = 0.0f;
            s_w1[tid] = 0.0f;
        } else {
            const float w0 = isfinite(m0) ? expf(m0 - mg) : 0.0f;
            const float w1 = isfinite(m1) ? expf(m1 - mg) : 0.0f;
            const float denom = w0 + w1;
            const float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
            s_valid[tid] = denom > 0.0f ? 1u : 0u;
            s_w0[tid] = w0 * inv;
            s_w1[tid] = w1 * inv;
        }
    }
    __syncthreads();

    for (std::uint32_t lqh = 0u; lqh < local_q_heads; ++lqh) {
        const std::uint32_t gqh = q_head_offset + lqh;
        const std::size_t own_base =
            (static_cast<std::size_t>(row) * full_q_heads + gqh) * head_dim;
        const std::size_t peer_base =
            (static_cast<std::size_t>(row) * local_q_heads + lqh) * head_dim;
        const float w0 = s_w0[lqh];
        const float w1 = s_w1[lqh];
        const std::uint32_t valid = s_valid[lqh];
        bf16_t* dst = out_bf16 + peer_base;
        for (std::uint32_t d = tid; d < head_dim; d += 256u) {
            const float val = valid != 0u
                ? fmaf(w0, own_full_o[own_base + d], w1 * my_o_inbox[peer_base + d])
                : 0.0f;
            dst[d] = f32_to_bf16_tp(val);
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_dcp_lse_reduce2_peer_half_kernel(
    const float* __restrict__ own_full_o,
    const float* __restrict__ own_lse,
    const float* __restrict__ peer_half_o,
    const float* __restrict__ peer_lse,
    bf16_t* __restrict__ out_bf16,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t local_q_heads,
    std::uint32_t q_head_offset,
    std::uint32_t head_dim) {
    __shared__ float s_w0;
    __shared__ float s_w1;
    __shared__ float s_inv_denom;
    __shared__ std::uint32_t s_valid;

    const std::uint32_t head_idx = blockIdx.x;
    const std::uint32_t row = head_idx / local_q_heads;
    const std::uint32_t lqh = head_idx - row * local_q_heads;
    if (row >= rows) return;
    const std::uint32_t gqh = q_head_offset + lqh;
    const std::size_t lse_idx = static_cast<std::size_t>(row) * full_q_heads + gqh;

    if (threadIdx.x == 0u) {
        const float m0 = own_lse[lse_idx];
        const float m1 = peer_lse[lse_idx];
        const float mg = fmaxf(m0, m1);
        if (!isfinite(mg)) {
            s_valid = 0u;
            s_w0 = 0.0f;
            s_w1 = 0.0f;
            s_inv_denom = 0.0f;
        } else {
            const float w0 = isfinite(m0) ? expf(m0 - mg) : 0.0f;
            const float w1 = isfinite(m1) ? expf(m1 - mg) : 0.0f;
            const float denom = w0 + w1;
            s_valid = denom > 0.0f ? 1u : 0u;
            s_w0 = w0;
            s_w1 = w1;
            s_inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
        }
    }
    __syncthreads();

    const float w0 = s_w0 * s_inv_denom;
    const float w1 = s_w1 * s_inv_denom;
    const std::uint32_t valid = s_valid;
    const std::size_t own_base = lse_idx * head_dim;
    const std::size_t peer_base = static_cast<std::size_t>(head_idx) * head_dim;
    bf16_t* dst = out_bf16 + peer_base;
    for (std::uint32_t d = threadIdx.x; d < head_dim; d += 256u) {
        const float val = valid != 0u
            ? fmaf(w0, own_full_o[own_base + d], w1 * peer_half_o[peer_base + d])
            : 0.0f;
        dst[d] = f32_to_bf16_tp(val);
    }
}

// 3-pass (11+11+10) Graph-capturable GPU P2P DCP Global Top-K Merge (FP32 + int32, 8 B/entry).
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
    __shared__ std::uint32_t s_hist[2048];
    __shared__ std::uint32_t s_block[256];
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
        if (__syncthreads_or(emit) == 0) return;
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

    constexpr std::uint32_t kShifts[3] = {21u, 10u, 0u};
    constexpr std::uint32_t kBucketMask[3] = {0x7ffu, 0x7ffu, 0x3ffu};
    constexpr std::uint32_t kPrefixMask[3] = {0u, 0xffe00000u, 0xfffffc00u};
    constexpr std::uint32_t kBuckets[3] = {2048u, 2048u, 1024u};

    for (std::uint32_t pass = 0u; pass < 3u; ++pass) {
        const std::uint32_t shift = kShifts[pass];
        const std::uint32_t bmask = kBucketMask[pass];
        const std::uint32_t pmask = kPrefixMask[pass];
        const std::uint32_t nbuckets = kBuckets[pass];
        for (std::uint32_t b = tid; b < nbuckets; b += 256u) {
            s_hist[b] = 0u;
        }
        __syncthreads();

        const std::uint32_t prefix = s_prefix;
        if (pass == 0u) {
            for (std::uint32_t idx = tid; idx < total; idx += 256u) {
                std::uint32_t key = 0u;
                std::int32_t gpos = 0;
                read_cand(idx, key, gpos);
                atomicAdd(&s_hist[key >> 21u], 1u);
            }
        } else {
            for (std::uint32_t idx = tid; idx < total; idx += 256u) {
                std::uint32_t key = 0u;
                std::int32_t gpos = 0;
                read_cand(idx, key, gpos);
                if ((key & pmask) == prefix) {
                    atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
                }
            }
        }
        __syncthreads();

        const std::uint32_t grp_size = nbuckets >> 8u;
        std::uint32_t gsum = 0u;
        const std::uint32_t gbase = tid * grp_size;
        for (std::uint32_t k = 0u; k < grp_size; ++k) {
            gsum += s_hist[gbase + k];
        }
        s_block[tid] = gsum;
        __syncthreads();

        if (tid == 0u) {
            std::uint32_t rem = s_rem;
            std::uint32_t chosen_g = 0u;
            for (int g = 255; g >= 0; --g) {
                const std::uint32_t c = s_block[g];
                if (c >= rem) {
                    chosen_g = static_cast<std::uint32_t>(g);
                    break;
                }
                rem -= c;
            }
            std::uint32_t chosen = chosen_g * grp_size;
            for (int k = static_cast<int>(grp_size) - 1; k >= 0; --k) {
                const std::uint32_t b = chosen_g * grp_size + static_cast<std::uint32_t>(k);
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

    const std::uint32_t threshold = s_prefix;
    std::uint32_t local_gt = 0u;
    for (std::uint32_t chunk = 0u; chunk < total; chunk += 256u) {
        const std::uint32_t idx = chunk + tid;
        bool emit = false;
        std::int32_t local_slot = 0;
        if (idx < total) {
            std::uint32_t key = 0u;
            std::int32_t gpos = 0;
            read_cand(idx, key, gpos);
            if (key > threshold) {
                ++local_gt;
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
    local_gt += __shfl_xor(local_gt, 16, 32);
    local_gt += __shfl_xor(local_gt, 8, 32);
    local_gt += __shfl_xor(local_gt, 4, 32);
    local_gt += __shfl_xor(local_gt, 2, 32);
    local_gt += __shfl_xor(local_gt, 1, 32);
    if (lane == 0u && local_gt > 0u) {
        atomicAdd(&s_gt_cnt, local_gt);
    }
    __syncthreads();

    const std::uint32_t ties_needed = (s_gt_cnt < topk) ? (topk - s_gt_cnt) : 0u;
    if (ties_needed > 0u) {
        if (ties_needed == 1u) {
            if (tid == 0u) s_tie_limit = 0xffffffffu;
            __syncthreads();
            std::uint32_t min_ug = 0xffffffffu;
            for (std::uint32_t idx = tid; idx < total; idx += 256u) {
                std::uint32_t key = 0u;
                std::int32_t gpos = 0;
                read_cand(idx, key, gpos);
                if (key == threshold) {
                    const std::uint32_t ug = static_cast<std::uint32_t>(gpos);
                    if (ug < min_ug) min_ug = ug;
                }
            }
            if (min_ug != 0xffffffffu) {
                atomicMin(&s_tie_limit, min_ug);
            }
            __syncthreads();
            const std::uint32_t win_gpos = s_tie_limit;
            if (tid == 0u && win_gpos != 0xffffffffu &&
                tp_dcp_page_owner(win_gpos, tp_size, page_size) == self_rank) {
                const std::uint32_t dst_i = s_write_cnt;
                if (dst_i < topk) {
                    dst_slots[dst_i] = static_cast<std::int32_t>(
                        tp_dcp_local_slot(win_gpos, tp_size, page_size));
                    s_write_cnt = dst_i + 1u;
                }
            }
            __syncthreads();
        } else {
            if (tid == 0u) {
                s_prefix = 0u;
                s_rem = ties_needed;
            }
            __syncthreads();

            for (std::uint32_t pass = 0u; pass < 3u; ++pass) {
                const std::uint32_t shift = kShifts[pass];
                const std::uint32_t bmask = kBucketMask[pass];
                const std::uint32_t pmask = kPrefixMask[pass];
                const std::uint32_t nbuckets = kBuckets[pass];
                for (std::uint32_t b = tid; b < nbuckets; b += 256u) {
                    s_hist[b] = 0u;
                }
                __syncthreads();

                const std::uint32_t prefix = s_prefix;
                for (std::uint32_t idx = tid; idx < total; idx += 256u) {
                    std::uint32_t key = 0u;
                    std::int32_t gpos = 0;
                    read_cand(idx, key, gpos);
                    const std::uint32_t ug = static_cast<std::uint32_t>(gpos);
                    if (key == threshold && ((ug & pmask) == prefix)) {
                        atomicAdd(&s_hist[(ug >> shift) & bmask], 1u);
                    }
                }
                __syncthreads();

                const std::uint32_t grp_size = nbuckets >> 8u;
                std::uint32_t gsum = 0u;
                const std::uint32_t gbase = tid * grp_size;
                for (std::uint32_t k = 0u; k < grp_size; ++k) {
                    gsum += s_hist[gbase + k];
                }
                s_block[tid] = gsum;
                __syncthreads();

                if (tid == 0u) {
                    std::uint32_t rem = s_rem;
                    std::uint32_t chosen_g = 255u;
                    for (std::uint32_t g = 0u; g < 256u; ++g) {
                        const std::uint32_t c = s_block[g];
                        if (c >= rem) {
                            chosen_g = g;
                            break;
                        }
                        rem -= c;
                    }
                    std::uint32_t chosen = chosen_g * grp_size + grp_size - 1u;
                    for (std::uint32_t k = 0u; k < grp_size; ++k) {
                        const std::uint32_t b = chosen_g * grp_size + k;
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
    }

    if (tid == 0u) {
        owned_counts[row] = min(s_write_cnt, topk);
    }
}

// ============================================================================
__global__ void __launch_bounds__(256) mistral5_dcp_topk_merge_p2p_u16f16_kernel(
    DcpTopkPackedPeerPtrs peers,
    const float* __restrict__ self_scores,
    const std::int32_t* __restrict__ self_pos,
    std::int32_t* __restrict__ owned_local_slots,
    std::uint32_t* __restrict__ owned_counts,
    std::uint32_t self_rank,
    std::uint32_t tp_size,
    std::uint32_t topk,
    std::uint32_t page_size) {
    constexpr std::uint32_t kLdsCandCap = 4096u;
    __shared__ std::uint32_t s_counts[4];
    __shared__ std::uint32_t s_offsets[5];
    __shared__ std::uint32_t s_hist[2048];
    __shared__ std::uint32_t s_cand[kLdsCandCap];
    __shared__ std::uint32_t s_block[256];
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

    const bool use_lds = (total <= kLdsCandCap);

    auto load_cand_global = [&](std::uint32_t idx, std::uint32_t& out_key16, std::uint32_t& out_gpos16) {
        std::uint32_t r = 0u;
        while (r + 1u < tp_size && idx >= s_offsets[r + 1u]) ++r;
        const std::uint32_t local_i = idx - s_offsets[r];
        const std::size_t elem = static_cast<std::size_t>(row) * topk + local_i;
        if (r == self_rank) {
            const std::uint16_t hbits = tp_f32_to_fp16_clamped_bits(self_scores[elem]);
            out_key16 = static_cast<std::uint32_t>(tp_fp16_bits_to_ordered_u16(hbits));
            out_gpos16 = static_cast<std::uint32_t>(self_pos[elem]) & 0xffffu;
        } else {
            const std::uint32_t packed = peers.packed[r][elem];
            out_gpos16 = packed & 0xffffu;
            out_key16 = static_cast<std::uint32_t>(
                tp_fp16_bits_to_ordered_u16(static_cast<std::uint16_t>(packed >> 16u)));
        }
    };

    auto read_cand = [&](std::uint32_t idx, std::uint32_t& out_key16, std::uint32_t& out_gpos16) {
        if (use_lds) {
            const std::uint32_t p = s_cand[idx];
            out_gpos16 = p & 0xffffu;
            out_key16 = p >> 16u;
        } else {
            load_cand_global(idx, out_key16, out_gpos16);
        }
    };

    auto deterministic_emit = [&](bool emit, std::int32_t local_slot) {
        if (__syncthreads_or(emit) == 0) return;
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
                std::uint32_t key16 = 0u;
                std::uint32_t ug = 0u;
                load_cand_global(idx, key16, ug);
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

    for (std::uint32_t b = tid; b < 2048u; b += 256u) {
        s_hist[b] = 0u;
    }
    __syncthreads();
    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        std::uint32_t key16 = 0u;
        std::uint32_t ug = 0u;
        load_cand_global(idx, key16, ug);
        if (use_lds) {
            s_cand[idx] = (key16 << 16u) | ug;
        }
        atomicAdd(&s_hist[key16 >> 5u], 1u);
    }
    __syncthreads();

    {
        std::uint32_t gsum = 0u;
        const std::uint32_t gbase = tid * 8u;
        #pragma unroll
        for (std::uint32_t k = 0u; k < 8u; ++k) gsum += s_hist[gbase + k];
        s_block[tid] = gsum;
        std::uint32_t wsum = gsum;
        wsum += __shfl_xor(wsum, 16, 32);
        wsum += __shfl_xor(wsum, 8, 32);
        wsum += __shfl_xor(wsum, 4, 32);
        wsum += __shfl_xor(wsum, 2, 32);
        wsum += __shfl_xor(wsum, 1, 32);
        if (lane == 0u) s_wave_cnt[wid] = wsum;
        __syncthreads();
        if (tid == 0u) {
            std::uint32_t rem = topk;
            std::uint32_t chosen_w = 0u;
            for (int w = 7; w >= 0; --w) {
                const std::uint32_t c = s_wave_cnt[w];
                if (c >= rem) {
                    chosen_w = static_cast<std::uint32_t>(w);
                    break;
                }
                rem -= c;
            }
            std::uint32_t chosen_g = chosen_w * 32u;
            for (int o = 31; o >= 0; --o) {
                const std::uint32_t g = chosen_w * 32u + static_cast<std::uint32_t>(o);
                const std::uint32_t c = s_block[g];
                if (c >= rem) {
                    chosen_g = g;
                    break;
                }
                rem -= c;
            }
            std::uint32_t chosen = chosen_g * 8u;
            for (int k = 7; k >= 0; --k) {
                const std::uint32_t b = chosen_g * 8u + static_cast<std::uint32_t>(k);
                const std::uint32_t c = s_hist[b];
                if (c >= rem) {
                    chosen = b;
                    break;
                }
                rem -= c;
            }
            s_prefix = chosen << 5u;
            s_rem = rem;
        }
        __syncthreads();
    }

    // Pass 1: lower 5 bits (32 buckets).
    if (tid < 32u) s_hist[tid] = 0u;
    __syncthreads();
    {
        const std::uint32_t prefix = s_prefix;
        for (std::uint32_t idx = tid; idx < total; idx += 256u) {
            std::uint32_t key16 = 0u;
            std::uint32_t ug = 0u;
            read_cand(idx, key16, ug);
            if ((key16 & 0xffe0u) == prefix) {
                atomicAdd(&s_hist[key16 & 0x1fu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            std::uint32_t rem = s_rem;
            std::uint32_t chosen = 0u;
            for (int b = 31; b >= 0; --b) {
                const std::uint32_t c = s_hist[b];
                if (c >= rem) {
                    chosen = static_cast<std::uint32_t>(b);
                    break;
                }
                rem -= c;
            }
            s_prefix = prefix | chosen;
            s_rem = rem;
        }
        __syncthreads();
    }

    const std::uint32_t threshold = s_prefix;
    std::uint32_t local_gt = 0u;
    for (std::uint32_t chunk = 0u; chunk < total; chunk += 256u) {
        const std::uint32_t idx = chunk + tid;
        bool emit = false;
        std::int32_t local_slot = 0;
        if (idx < total) {
            std::uint32_t key16 = 0u;
            std::uint32_t ug = 0u;
            read_cand(idx, key16, ug);
            if (key16 > threshold) {
                ++local_gt;
                if (tp_dcp_page_owner(ug, tp_size, page_size) == self_rank) {
                    emit = true;
                    local_slot = static_cast<std::int32_t>(
                        tp_dcp_local_slot(ug, tp_size, page_size));
                }
            }
        }
        deterministic_emit(emit, local_slot);
    }
    local_gt += __shfl_xor(local_gt, 16, 32);
    local_gt += __shfl_xor(local_gt, 8, 32);
    local_gt += __shfl_xor(local_gt, 4, 32);
    local_gt += __shfl_xor(local_gt, 2, 32);
    local_gt += __shfl_xor(local_gt, 1, 32);
    if (lane == 0u && local_gt > 0u) {
        atomicAdd(&s_gt_cnt, local_gt);
    }
    __syncthreads();

    const std::uint32_t ties_needed = (s_gt_cnt < topk) ? (topk - s_gt_cnt) : 0u;
    if (ties_needed > 0u) {
        if (ties_needed == 1u) {
            if (tid == 0u) s_tie_limit = 0xffffffffu;
            __syncthreads();
            std::uint32_t min_ug = 0xffffffffu;
            for (std::uint32_t idx = tid; idx < total; idx += 256u) {
                std::uint32_t key16 = 0u;
                std::uint32_t ug = 0u;
                read_cand(idx, key16, ug);
                if (key16 == threshold && ug < min_ug) min_ug = ug;
            }
            if (min_ug != 0xffffffffu) {
                atomicMin(&s_tie_limit, min_ug);
            }
            __syncthreads();
            const std::uint32_t win_gpos = s_tie_limit;
            if (tid == 0u && win_gpos != 0xffffffffu &&
                tp_dcp_page_owner(win_gpos, tp_size, page_size) == self_rank) {
                const std::uint32_t dst_i = s_write_cnt;
                if (dst_i < topk) {
                    dst_slots[dst_i] = static_cast<std::int32_t>(
                        tp_dcp_local_slot(win_gpos, tp_size, page_size));
                    s_write_cnt = dst_i + 1u;
                }
            }
            __syncthreads();
        } else {
            // 2-pass (11+5 bit) ascending Radix Select on uint16_t gpos.
            for (std::uint32_t b = tid; b < 2048u; b += 256u) {
                s_hist[b] = 0u;
            }
            __syncthreads();
            for (std::uint32_t idx = tid; idx < total; idx += 256u) {
                std::uint32_t key16 = 0u;
                std::uint32_t ug = 0u;
                read_cand(idx, key16, ug);
                if (key16 == threshold) {
                    atomicAdd(&s_hist[ug >> 5u], 1u);
                }
            }
            __syncthreads();
            {
                std::uint32_t gsum = 0u;
                const std::uint32_t gbase = tid * 8u;
                #pragma unroll
                for (std::uint32_t k = 0u; k < 8u; ++k) gsum += s_hist[gbase + k];
                s_block[tid] = gsum;
                __syncthreads();
                if (tid == 0u) {
                    std::uint32_t rem = ties_needed;
                    std::uint32_t chosen_g = 255u;
                    for (std::uint32_t g = 0u; g < 256u; ++g) {
                        const std::uint32_t c = s_block[g];
                        if (c >= rem) {
                            chosen_g = g;
                            break;
                        }
                        rem -= c;
                    }
                    std::uint32_t chosen = chosen_g * 8u + 7u;
                    for (std::uint32_t k = 0u; k < 8u; ++k) {
                        const std::uint32_t b = chosen_g * 8u + k;
                        const std::uint32_t c = s_hist[b];
                        if (c >= rem) {
                            chosen = b;
                            break;
                        }
                        rem -= c;
                    }
                    s_prefix = chosen << 5u;
                    s_rem = rem;
                }
                __syncthreads();
            }

            if (tid < 32u) s_hist[tid] = 0u;
            __syncthreads();
            {
                const std::uint32_t prefix = s_prefix;
                for (std::uint32_t idx = tid; idx < total; idx += 256u) {
                    std::uint32_t key16 = 0u;
                    std::uint32_t ug = 0u;
                    read_cand(idx, key16, ug);
                    if (key16 == threshold && (ug & 0xffe0u) == prefix) {
                        atomicAdd(&s_hist[ug & 0x1fu], 1u);
                    }
                }
                __syncthreads();
                if (tid == 0u) {
                    std::uint32_t rem = s_rem;
                    std::uint32_t chosen = 31u;
                    for (std::uint32_t b = 0u; b < 32u; ++b) {
                        const std::uint32_t c = s_hist[b];
                        if (c >= rem) {
                            chosen = b;
                            break;
                        }
                        rem -= c;
                    }
                    s_tie_limit = prefix | chosen;
                }
                __syncthreads();
            }

            const std::uint32_t max_gpos = s_tie_limit;
            for (std::uint32_t chunk = 0u; chunk < total; chunk += 256u) {
                const std::uint32_t idx = chunk + tid;
                bool emit = false;
                std::int32_t local_slot = 0;
                if (idx < total) {
                    std::uint32_t key16 = 0u;
                    std::uint32_t ug = 0u;
                    read_cand(idx, key16, ug);
                    if (key16 == threshold && ug <= max_gpos &&
                        tp_dcp_page_owner(ug, tp_size, page_size) == self_rank) {
                        emit = true;
                        local_slot = static_cast<std::int32_t>(
                            tp_dcp_local_slot(ug, tp_size, page_size));
                    }
                }
                deterministic_emit(emit, local_slot);
            }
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

}  // namespace

hipError_t launch_gather_logits(
    float* dst, const float* src, std::uint32_t rows, std::uint32_t row_offset,
    std::uint32_t src_rows, std::uint32_t dst_rows, std::uint32_t vocab,
    std::uint32_t local_vocab, std::uint32_t vocab_offset, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (!dst || !src || rows > kMistral5MaxBatchRows || rows > dst_rows ||
        row_offset > src_rows || rows > src_rows - row_offset ||
        local_vocab == 0u || vocab_offset > vocab || local_vocab > vocab - vocab_offset ||
        vocab > 0x7fffffffu) return hipErrorInvalidValue;
    hipLaunchKernelGGL(
        mistral5_gather_logits_kernel, dim3((local_vocab + 255u) / 256u, rows),
        dim3(256u), 0u, stream, dst, src + static_cast<std::size_t>(row_offset) * local_vocab,
        vocab, local_vocab, vocab_offset);
    return hipGetLastError();
}

hipError_t launch_tp2_local_merge(
    const float* partial_o, const float* partial_lse, bf16_t* output,
    std::uint32_t rows, hipStream_t stream) {
    const std::size_t heads = static_cast<std::size_t>(rows) * 8u;
    hipLaunchKernelGGL(mistral5_dcp_lse_reduce2_kernel, dim3(heads), dim3(256u), 0u, stream,
                       partial_o, partial_lse, partial_o + heads * 256u, partial_lse + heads,
                       output, rows, 8u, 8u, 0u, 256u);
    return hipGetLastError();
}

hipError_t launch_dcp_topk_merge_single_gpu_bench(
    const float* rank0_scores,
    const std::int32_t* rank0_pos,
    const std::uint32_t* rank0_counts,
    const float* rank1_scores,
    const std::int32_t* rank1_pos,
    const std::uint32_t* rank1_counts,
    void* staging_buf_a,
    void* staging_buf_b,
    std::int32_t* owned_local_slots,
    std::uint32_t* owned_counts,
    std::uint32_t self_rank,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t page_size,
    bool packed_u16f16,
    hipStream_t stream) {
    if (rows == 0u || topk == 0u) return hipSuccess;
    const std::uint64_t elems = static_cast<std::uint64_t>(rows) * topk;
    const float* self_sc = (self_rank == 0u) ? rank0_scores : rank1_scores;
    const std::int32_t* self_ps = (self_rank == 0u) ? rank0_pos : rank1_pos;
    const std::uint32_t* self_cnt = (self_rank == 0u) ? rank0_counts : rank1_counts;
    const float* peer_sc = (self_rank == 0u) ? rank1_scores : rank0_scores;
    const std::int32_t* peer_ps = (self_rank == 0u) ? rank1_pos : rank0_pos;
    const std::uint32_t* peer_cnt = (self_rank == 0u) ? rank1_counts : rank0_counts;

    if (packed_u16f16) {
        auto* dst_packed = static_cast<std::uint32_t*>(staging_buf_a);
        auto* dst_counts = static_cast<std::uint32_t*>(staging_buf_b);
        const bool aligned = ptrs_aligned16(dst_packed, peer_sc, peer_ps);
        const std::uint64_t work = aligned ? ((elems + 3u) >> 2u) : elems;
        const std::uint64_t raw_b = (work + 255u) >> 8u;
        const std::uint32_t blocks = static_cast<std::uint32_t>(raw_b == 0u ? 1u : (raw_b > 1024u ? 1024u : raw_b));
        hipLaunchKernelGGL(
            mistral5_p2p_pack_push1_dcp_topk_u16f16_kernel,
            dim3(blocks), dim3(256u), 0u, stream,
            dst_packed, peer_sc, peer_ps, elems, aligned ? 1u : 0u,
            dst_counts, peer_cnt, rows);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;

        DcpTopkPackedPeerPtrs peers{};
        peers.packed[self_rank] = nullptr;
        peers.counts[self_rank] = self_cnt;
        peers.packed[1u - self_rank] = dst_packed;
        peers.counts[1u - self_rank] = dst_counts != nullptr ? dst_counts : peer_cnt;
        hipLaunchKernelGGL(
            mistral5_dcp_topk_merge_p2p_u16f16_kernel,
            dim3(rows), dim3(256u), 0u, stream,
            peers, self_sc, self_ps, owned_local_slots, owned_counts,
            self_rank, 2u, topk, page_size);
        return hipGetLastError();
    }

    auto* dst_sc = static_cast<float*>(staging_buf_a);
    auto* dst_ps = static_cast<std::int32_t*>(staging_buf_b);
    const std::uint64_t nbytes = elems * sizeof(float);
    const bool aligned_sc = ptrs_aligned16(dst_sc, peer_sc);
    const bool aligned_ps = ptrs_aligned16(dst_ps, peer_ps);
    hipLaunchKernelGGL(
        mistral5_p2p_push1_bytes_kernel,
        dim3(vec_grid_blocks(elems * 2u, aligned_sc)), dim3(256u), 0u, stream,
        reinterpret_cast<std::uint8_t*>(dst_sc),
        reinterpret_cast<const std::uint8_t*>(peer_sc),
        nbytes, aligned_sc ? 1u : 0u);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        mistral5_p2p_push1_bytes_kernel,
        dim3(vec_grid_blocks(elems * 2u, aligned_ps)), dim3(256u), 0u, stream,
        reinterpret_cast<std::uint8_t*>(dst_ps),
        reinterpret_cast<const std::uint8_t*>(peer_ps),
        nbytes, aligned_ps ? 1u : 0u);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    DcpTopkPeerPtrs peers{};
    peers.scores[self_rank] = self_sc;
    peers.pos[self_rank] = self_ps;
    peers.counts[self_rank] = self_cnt;
    peers.scores[1u - self_rank] = dst_sc;
    peers.pos[1u - self_rank] = dst_ps;
    peers.counts[1u - self_rank] = peer_cnt;
    hipLaunchKernelGGL(
        mistral5_dcp_topk_merge_p2p_kernel,
        dim3(rows), dim3(256u), 0u, stream,
        peers, owned_local_slots, owned_counts,
        self_rank, 2u, topk, page_size);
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

hipError_t launch_p2p_fusion_single_gpu_verify(
    const bf16_t* moe_w2_compact,
    const float* topk_weights,
    bf16_t* latent_acc,
    bf16_t* peer_latent_inbox,
    const bf16_t* latent_norm_w,
    bf16_t* latent_normed_out,
    const bf16_t* shared_out,
    const bf16_t* peer_shared_inbox,
    bf16_t* pushed_shared_out,
    const bf16_t* routed_out,
    float* residual_streams,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read1_logit,
    const bf16_t* norm1_weight,
    bf16_t* read1_out,
    const float* read2_logit,
    const bf16_t* norm2_weight,
    bf16_t* read2_out,
    const bf16_t* mtp_a,
    const bf16_t* mtp_norm_w,
    bf16_t* mtp_res_out,
    bf16_t* mtp_norm_out,
    std::uint32_t* epoch_buf,
    std::uint32_t* flag_buf,
    P2pAbort* abort_buf,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u || latent_dim == 0u) return hipSuccess;
    if (rows > kMistral5MaxBatchRows || dim > 4096u || dim % 8u != 0u ||
        latent_dim > 4096u || num_streams != 3u) return hipErrorInvalidValue;
    const P2pWaitInfo timeout{1000000000ull, rows, 0u, 0u, __LINE__, false};
    const std::uint32_t b_lat = 0u;
    const std::uint32_t b_shr = rows;
    const std::uint32_t aligned_lat =
        (ptrs_aligned16(moe_w2_compact, latent_acc, peer_latent_inbox) && ((latent_dim & 7u) == 0u)) ? 1u : 0u;
    hipLaunchKernelGGL(
        mistral5_p2p_push_moe_combine_tp2_kernel,
        dim3(rows), dim3(256u), 0u, stream,
        moe_w2_compact, topk_weights, latent_acc, peer_latent_inbox,
        epoch_buf, flag_buf, 0u, b_lat, rows, topk, latent_dim, aligned_lat);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const std::uint32_t push_aligned =
        (ptrs_aligned16(shared_out, pushed_shared_out) && ((dim & 7u) == 0u)) ? 1u : 0u;
    hipLaunchKernelGGL(
        mistral5_p2p_acquire_reduce_rmsnorm_tp2_kernel,
        dim3(rows), dim3(256u), 0u, stream,
        latent_acc, peer_latent_inbox, latent_norm_w, latent_normed_out,
        epoch_buf, flag_buf, flag_buf, 0u, 0u, b_lat, abort_buf, timeout,
        rows, latent_dim, eps,
        shared_out, pushed_shared_out, dim, b_shr, push_aligned);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        (mistral5_p2p_ar2_wr_fused_kernel<true, 3u, true>),
        dim3(rows), dim3(256u), 0u, stream,
        shared_out, routed_out, const_cast<bf16_t*>(peer_shared_inbox), pushed_shared_out,
        epoch_buf, flag_buf, flag_buf, 1u, b_shr, abort_buf, timeout,
        residual_streams, write_logit, retention_logit, max_forget,
        read1_logit, norm1_weight, read1_out,
        read2_logit, norm2_weight, read2_out,
        rows, dim, num_streams, eps);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    hipLaunchKernelGGL(
        (mistral5_p2p_ar2_mtp_add_rmsnorm_kernel<true, true, true>),
        dim3(rows), dim3(256u), 0u, stream,
        shared_out, mtp_a, routed_out, mtp_norm_w, mtp_res_out, mtp_norm_out,
        const_cast<bf16_t*>(peer_shared_inbox), pushed_shared_out,
        epoch_buf, flag_buf, flag_buf, 1u, b_shr, abort_buf, timeout,
        rows, dim, eps);
    return hipGetLastError();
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

void TpTeam::reset_p2p_cursors(std::uint32_t rank, std::uint32_t rows, bool mtp) noexcept {
    if (rank < tp_size_ && rank < kMaxTpRanks) {
        p2p_wait_[rank] = {residency_->ranks[rank].barrier_timeout_ticks, rows, 0u, 0u, 0u, mtp};
        p2p_barrier_cursor_[rank] = 0u;
        p2p_ring_cursor_[rank] = 0u;
    }
}

void TpTeam::abort_p2p_barriers() noexcept {
    if (residency_ && residency_->p2p_enabled && residency_->abort_host) {
        std::uint32_t expected = 0u;
        __atomic_compare_exchange_n(&residency_->abort_host->flag, &expected, 1u, false,
                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED);
    }
}

bool TpTeam::p2p_aborted() const noexcept {
    if (!residency_ || !residency_->p2p_enabled || !residency_->abort_host) return false;
    return __atomic_load_n(&residency_->abort_host->flag, __ATOMIC_ACQUIRE) != 0u;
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

Status TpTeam::launch_p2p_barrier(std::uint32_t rank, std::uint32_t peer_mask, std::uint32_t site) {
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
        ptrs, rank, b_id, peer_mask, rr.abort_device, wait_info(rank, site));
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
    const auto aborted = [&] {
        if (!p2p_aborted()) return false;
        const auto flag = __atomic_load_n(&residency_->abort_host->flag, __ATOMIC_ACQUIRE);
        if (!timeout_reported_ && flag >= 2u && flag - 2u < kMaxTpRanks * kMistral5MaxBatchRows) {
            const auto slot = flag - 2u;
            const auto& rec = residency_->abort_host->records[slot];
            std::fprintf(stderr, "mistral5: P2P barrier timed out rank=%u peer=%u b_id=%u "
                         "expected_epoch=%u observed_flag=%u cursor=%u rows=%u phase=%s layer=%u "
                         "cta=%u site=tp_team.hip:%u\n",
                         slot / kMistral5MaxBatchRows, rec.peer, rec.barrier, rec.expected,
                         rec.observed, rec.wait.cursor, rec.wait.rows, rec.wait.mtp ? "mtp" : "target",
                         rec.wait.layer, slot % kMistral5MaxBatchRows, rec.wait.site);
            timeout_reported_ = true;
        }
        return true;
    };
    if (aborted()) return Status::invalid_state("mistral5: P2P team aborted", __FILE__, __LINE__);
    if (tp_size_ <= 1u) {
        const hipError_t err = hipSetDevice(residency_->ranks[0].device_id);
        if (err != hipSuccess) {
            return Status::hip_error("mistral5: hipSetDevice failed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return fn(0u);
    }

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

    const bool failed = aborted();
    for (std::uint32_t r = 0u; r < tp_size_; ++r) {
        if (!rank_status_[r].ok()) return rank_status_[r];
    }
    if (failed) return Status::invalid_state("mistral5: P2P barrier timed out", __FILE__, __LINE__);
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

        if (tp_size_ == 2u) {
            const std::uint32_t peer = 1u - rank;
            bf16_t* my_inbox = residency_->p2p_comm_bufs[rank] + slot_off;
            bf16_t* peer_inbox = residency_->p2p_comm_bufs[peer] + slot_off;
            const bool aligned = ptrs_aligned16(data, my_inbox, peer_inbox);
            if (residency_->mk_enabled && count <= 16384u) {
                const std::uint32_t b_id = p2p_barrier_cursor_[rank] % kMistral5P2pMaxBarriers;
                ++p2p_barrier_cursor_[rank];
                hipLaunchKernelGGL(
                    mistral5_p2p_oneshot_ar2_bf16_kernel,
                    dim3(1u), dim3(256u), 0u, rr.stream,
                    data, my_inbox, peer_inbox,
                    residency_->p2p_epoch_counters[rank],
                    residency_->p2p_signal_flags[rank],
                    residency_->p2p_signal_flags[peer],
                    rank, b_id, count, aligned ? 1u : 0u,
                    rr.abort_device, wait_info(rank));
                const hipError_t kerr = hipGetLastError();
                if (kerr != hipSuccess) {
                    return Status::hip_error("mistral5: P2P 2-GPU oneshot reduce failed",
                                             hipGetErrorString(kerr), __FILE__, __LINE__);
                }
                return Status::make_ok();
            }

            const std::uint64_t nbytes = count * sizeof(bf16_t);
            const bool push_aligned = ptrs_aligned16(data, peer_inbox);
            hipLaunchKernelGGL(
                mistral5_p2p_push1_bytes_kernel,
                dim3(vec_grid_blocks(count, push_aligned)), dim3(256u), 0u, rr.stream,
                reinterpret_cast<std::uint8_t*>(peer_inbox),
                reinterpret_cast<const std::uint8_t*>(data),
                nbytes, push_aligned ? 1u : 0u);
            if (const auto perr = hipGetLastError(); perr != hipSuccess) {
                return Status::hip_error("mistral5: all_reduce P2P push failed",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            }
            Status bst = launch_p2p_barrier(rank, 0x3u);
            if (!bst.ok()) return bst;
            const bool red_aligned = ptrs_aligned16(data, my_inbox);
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(vec_grid_blocks(count, red_aligned)), dim3(256u), 0u, rr.stream,
                data, my_inbox, data, nullptr, count, red_aligned ? 1u : 0u);
            const hipError_t kerr = hipGetLastError();
            if (kerr != hipSuccess) {
                return Status::hip_error("mistral5: P2P 2-GPU reduce kernel failed",
                                         hipGetErrorString(kerr), __FILE__, __LINE__);
            }
            return Status::make_ok();
        }

        const auto& topo = residency_->switch_topology;
        const std::uint32_t p_intra = topo.intra[rank];
        const std::uint32_t p_cross = topo.cross[rank];
        const std::uint32_t intra_mask = (1u << rank) | (1u << p_intra);
        const std::uint32_t cross_mask = (1u << rank) | (1u << p_cross);
        bf16_t* my_comm = residency_->p2p_comm_bufs[rank] + slot_off;
        bf16_t* intra_comm = residency_->p2p_comm_bufs[p_intra] + slot_off;
        bf16_t* my_hier = residency_->p2p_hier_bufs[rank] + slot_off;
        bf16_t* cross_hier = residency_->p2p_hier_bufs[p_cross] + slot_off;

        {
            const bool push_aligned = ptrs_aligned16(data, intra_comm);
            hipLaunchKernelGGL(
                mistral5_p2p_push1_bytes_kernel,
                dim3(vec_grid_blocks(count, push_aligned)), dim3(256u), 0u, rr.stream,
                reinterpret_cast<std::uint8_t*>(intra_comm),
                reinterpret_cast<const std::uint8_t*>(data),
                count * sizeof(bf16_t), push_aligned ? 1u : 0u);
            if (const auto perr = hipGetLastError(); perr != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage1 push failed",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            }
        }
        Status bst = launch_p2p_barrier(rank, intra_mask);
        if (!bst.ok()) return bst;

        if (count < 16u) {
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(1u), dim3(256u), 0u, rr.stream,
                data, my_comm, data, cross_hier, count, 0u);
            if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage1 small failed",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
            bst = launch_p2p_barrier(rank, cross_mask);
            if (!bst.ok()) return bst;
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(1u), dim3(256u), 0u, rr.stream,
                data, my_hier, data, nullptr, count, 0u);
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

        {
            const bool aligned = ptrs_aligned16(
                data + my_off, my_comm + my_off, data + my_off, cross_hier + my_off);
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(vec_grid_blocks(my_len, aligned)), dim3(256u), 0u, rr.stream,
                data + my_off, my_comm + my_off, data + my_off, cross_hier + my_off,
                my_len, aligned ? 1u : 0u);
            if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage1 intra reduce failed",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
        }

        bst = launch_p2p_barrier(rank, cross_mask);
        if (!bst.ok()) return bst;

        const std::uint32_t bcast_slot = next_ring_slot(rank);
        const std::size_t bcast_off = static_cast<std::size_t>(bcast_slot) * slot_elems;
        bf16_t* my_bcast = residency_->p2p_comm_bufs[rank] + bcast_off;
        bf16_t* intra_bcast = residency_->p2p_comm_bufs[p_intra] + bcast_off;
        {
            const bool aligned = ptrs_aligned16(
                data + my_off, my_hier + my_off, data + my_off, intra_bcast + my_off);
            hipLaunchKernelGGL(
                mistral5_p2p_reduce2_bf16_vec_kernel,
                dim3(vec_grid_blocks(my_len, aligned)), dim3(256u), 0u, rr.stream,
                data + my_off, my_hier + my_off, data + my_off, intra_bcast + my_off,
                my_len, aligned ? 1u : 0u);
            if (const auto launch_err = hipGetLastError(); launch_err != hipSuccess) {
                return Status::hip_error("mistral5: P2P 4-GPU stage2 cross reduce failed",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
        }

        bst = launch_p2p_barrier(rank, intra_mask);
        if (!bst.ok()) return bst;
        {
            const bool aligned = ptrs_aligned16(my_bcast + other_off, data + other_off);
            hipLaunchKernelGGL(
                mistral5_p2p_copy_bf16_vec_kernel,
                dim3(vec_grid_blocks(other_len, aligned)), dim3(256u), 0u, rr.stream,
                my_bcast + other_off, data + other_off, other_len, aligned ? 1u : 0u);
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

Status TpTeam::all_reduce_bf16_wr_fused_tp2(
    std::uint32_t rank,
    bf16_t* data,
    const bf16_t* extra_update,
    float* residual_streams,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read1_logit,
    const bf16_t* norm1_weight,
    bf16_t* read1_out,
    const float* read2_logit,
    const bf16_t* norm2_weight,
    bf16_t* read2_out,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps,
    const P2pSplitToken* pre_pushed_token) {
    if (tp_size_ != 2u || rank >= tp_size_ || !residency_->p2p_enabled || rows == 0u ||
        data == nullptr || residual_streams == nullptr || write_logit == nullptr || retention_logit == nullptr ||
        dim == 0u || dim > 4096u || num_streams == 0u || num_streams > 8u ||
        read1_out == nullptr || read1_logit == nullptr || norm1_weight == nullptr) {
        return Status::invalid_argument("mistral5: invalid fused p2p wr args", __FILE__, __LINE__);
    }
    const std::uint64_t count = static_cast<std::uint64_t>(rows) * dim;
    const std::size_t slot_elems = residency_->p2p_comm_slot_elems;
    if (count > slot_elems) {
        return Status::invalid_argument("mistral5: fused p2p wr exceeds slot capacity", __FILE__, __LINE__);
    }
    const bool skip_push = (pre_pushed_token != nullptr && pre_pushed_token->active);
    if (skip_push && (!p2p_split_rows_valid(rows) || pre_pushed_token->slot >= kMistral5P2pRingSlots ||
                      pre_pushed_token->barrier_id >= kMistral5P2pMaxBarriers ||
                      pre_pushed_token->rows != rows || pre_pushed_token->count != count)) {
        return Status::invalid_argument("mistral5: mismatched pre-pushed p2p wr token", __FILE__, __LINE__);
    }
    RankResidency& rr = residency_->ranks[rank];
    const std::uint32_t peer = 1u - rank;
    const std::uint32_t slot = skip_push ? pre_pushed_token->slot : next_ring_slot(rank);
    const std::size_t slot_off = static_cast<std::size_t>(slot) * slot_elems;
    bf16_t* my_inbox = residency_->p2p_comm_bufs[rank] + slot_off;
    bf16_t* peer_inbox = residency_->p2p_comm_bufs[peer] + slot_off;
    if ((dim % 8u) != 0u || !ptrs_aligned16(data, my_inbox, peer_inbox)) {
        return Status::invalid_argument("mistral5: fused p2p wr requires 16-byte alignment", __FILE__, __LINE__);
    }
    const std::uintptr_t bf16_ptrs = reinterpret_cast<std::uintptr_t>(extra_update) |
        reinterpret_cast<std::uintptr_t>(norm1_weight) | reinterpret_cast<std::uintptr_t>(read1_out) |
        reinterpret_cast<std::uintptr_t>(norm2_weight) | reinterpret_cast<std::uintptr_t>(read2_out);
    const bool use_single_kernel =
        skip_push || (rows <= 32u && p2p_barrier_cursor_[rank] + rows + 128u <= kMistral5P2pMaxBarriers);
    if (use_single_kernel && (!ptrs_aligned16(residual_streams, nullptr) || (bf16_ptrs & 7u) != 0u)) {
        return Status::invalid_argument("mistral5: unaligned fused p2p wr vectors", __FILE__, __LINE__);
    }
    if (!use_single_kernel) {
        const std::uint64_t nbytes = count * sizeof(bf16_t);
        const bool push_aligned = ptrs_aligned16(data, peer_inbox);
        hipLaunchKernelGGL(
            mistral5_p2p_push1_bytes_kernel,
            dim3(vec_grid_blocks(count, push_aligned)), dim3(256u), 0u, rr.stream,
            reinterpret_cast<std::uint8_t*>(peer_inbox),
            reinterpret_cast<const std::uint8_t*>(data),
            nbytes, push_aligned ? 1u : 0u);
        if (const auto perr = hipGetLastError(); perr != hipSuccess) {
            return Status::hip_error("mistral5: fused prefill p2p push failed",
                                     hipGetErrorString(perr), __FILE__, __LINE__);
        }
        Status bst = launch_p2p_barrier(rank, 0x3u);
        if (!bst.ok()) return bst;
        const hipError_t werr = launch_wr_write_fused_read_rms(
            residual_streams, data, extra_update, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, read1_out,
            read2_logit, norm2_weight, read2_out,
            rows, dim, num_streams, eps, rr.stream, my_inbox);
        if (werr != hipSuccess) {
            return Status::hip_error("mistral5: fused prefill p2p wr failed",
                                     hipGetErrorString(werr), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    std::uint32_t b_id = 0u;
    if (skip_push) {
        b_id = pre_pushed_token->barrier_id;
    } else {
        b_id = p2p_barrier_cursor_[rank] % kMistral5P2pMaxBarriers;
        p2p_barrier_cursor_[rank] += rows;
    }
    const bool has_read2 = (read2_out != nullptr && read2_logit != nullptr && norm2_weight != nullptr);
    auto launch_dec = [&](auto tag_r2, auto tag_s, auto tag_sp) {
        hipLaunchKernelGGL(
            (mistral5_p2p_ar2_wr_fused_kernel<
                decltype(tag_r2)::value, decltype(tag_s)::value, decltype(tag_sp)::value>),
            dim3(rows), dim3(256u), 0u, rr.stream,
            data, extra_update, my_inbox, peer_inbox,
            residency_->p2p_epoch_counters[rank],
            residency_->p2p_signal_flags[rank],
            residency_->p2p_signal_flags[peer],
            rank, b_id, rr.abort_device, wait_info(rank),
            residual_streams, write_logit, retention_logit, max_forget,
            read1_logit, norm1_weight, read1_out,
            has_read2 ? read2_logit : nullptr,
            has_read2 ? norm2_weight : nullptr,
            has_read2 ? read2_out : nullptr,
            rows, dim, num_streams, eps);
    };
    auto dispatch_sp = [&](auto tag_r2, auto tag_s) {
        if (skip_push) launch_dec(tag_r2, tag_s, std::true_type{});
        else launch_dec(tag_r2, tag_s, std::false_type{});
    };
    if (has_read2) {
        if (num_streams == 3u) dispatch_sp(std::true_type{}, std::integral_constant<std::uint32_t, 3u>{});
        else dispatch_sp(std::true_type{}, std::integral_constant<std::uint32_t, 0u>{});
    } else {
        if (num_streams == 3u) dispatch_sp(std::false_type{}, std::integral_constant<std::uint32_t, 3u>{});
        else dispatch_sp(std::false_type{}, std::integral_constant<std::uint32_t, 0u>{});
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("mistral5: fused p2p wr launch failed",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::all_reduce_bf16_mtp_add_rmsnorm_tp2(
    std::uint32_t rank,
    bf16_t* data,
    const bf16_t* residual_a,
    const bf16_t* extra_b,
    const bf16_t* norm_weight,
    bf16_t* residual_out,
    bf16_t* norm_out,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    const P2pSplitToken* pre_pushed_token) {
    if (tp_size_ != 2u || rank >= tp_size_ || !residency_->p2p_enabled || rows == 0u ||
        rows > kMistral5MaxBatchRows || data == nullptr || residual_a == nullptr ||
        norm_weight == nullptr || norm_out == nullptr ||
        dim == 0u || dim > 4096u || (dim % 8u) != 0u) {
        return Status::invalid_argument("mistral5: invalid fused p2p mtp rmsnorm args", __FILE__, __LINE__);
    }
    const std::uint64_t count = static_cast<std::uint64_t>(rows) * dim;
    const std::size_t slot_elems = residency_->p2p_comm_slot_elems;
    if (count > slot_elems) {
        return Status::invalid_argument("mistral5: fused p2p mtp rmsnorm exceeds slot", __FILE__, __LINE__);
    }
    const bool skip_push = (pre_pushed_token != nullptr && pre_pushed_token->active);
    if (skip_push && (!p2p_split_rows_valid(rows) || pre_pushed_token->slot >= kMistral5P2pRingSlots ||
                      pre_pushed_token->barrier_id >= kMistral5P2pMaxBarriers ||
                      pre_pushed_token->rows != rows || pre_pushed_token->count != count)) {
        return Status::invalid_argument("mistral5: mismatched pre-pushed p2p mtp token", __FILE__, __LINE__);
    }
    RankResidency& rr = residency_->ranks[rank];
    const std::uint32_t peer = 1u - rank;
    const std::uint32_t slot = skip_push ? pre_pushed_token->slot : next_ring_slot(rank);
    const std::size_t slot_off = static_cast<std::size_t>(slot) * slot_elems;
    bf16_t* my_inbox = residency_->p2p_comm_bufs[rank] + slot_off;
    bf16_t* peer_inbox = residency_->p2p_comm_bufs[peer] + slot_off;
    const std::uintptr_t bf16_ptrs = reinterpret_cast<std::uintptr_t>(residual_a) |
        reinterpret_cast<std::uintptr_t>(extra_b) | reinterpret_cast<std::uintptr_t>(norm_weight) |
        reinterpret_cast<std::uintptr_t>(residual_out) | reinterpret_cast<std::uintptr_t>(norm_out);
    if (!ptrs_aligned16(data, my_inbox, peer_inbox) || (bf16_ptrs & 7u) != 0u) {
        return Status::invalid_argument("mistral5: unaligned fused p2p mtp rmsnorm vectors", __FILE__, __LINE__);
    }
    std::uint32_t b_id = 0u;
    if (skip_push) {
        b_id = pre_pushed_token->barrier_id;
    } else {
        b_id = p2p_barrier_cursor_[rank] % kMistral5P2pMaxBarriers;
        p2p_barrier_cursor_[rank] += rows;
    }
    const bool has_b = (extra_b != nullptr);
    const bool has_res = (residual_out != nullptr);
    auto launch_mtp = [&](auto tag_b, auto tag_r, auto tag_sp) {
        hipLaunchKernelGGL(
            (mistral5_p2p_ar2_mtp_add_rmsnorm_kernel<
                decltype(tag_b)::value, decltype(tag_r)::value, decltype(tag_sp)::value>),
            dim3(rows), dim3(256u), 0u, rr.stream,
            data, residual_a, extra_b, norm_weight, residual_out, norm_out,
            my_inbox, peer_inbox,
            residency_->p2p_epoch_counters[rank],
            residency_->p2p_signal_flags[rank],
            residency_->p2p_signal_flags[peer],
            rank, b_id, rr.abort_device, wait_info(rank),
            rows, dim, eps);
    };
    auto d_sp = [&](auto tag_b, auto tag_r) {
        if (skip_push) launch_mtp(tag_b, tag_r, std::true_type{});
        else launch_mtp(tag_b, tag_r, std::false_type{});
    };
    auto d_r = [&](auto tag_b) {
        if (has_res) d_sp(tag_b, std::true_type{});
        else d_sp(tag_b, std::false_type{});
    };
    if (has_b) d_r(std::true_type{});
    else d_r(std::false_type{});
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("mistral5: fused p2p mtp rmsnorm launch failed",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status TpTeam::p2p_push_moe_combine_tp2(
    std::uint32_t rank,
    const bf16_t* moe_w2_compact,
    const float* topk_weights,
    bf16_t* latent_acc,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    P2pSplitToken& out_token) {
    out_token = P2pSplitToken{};
    if (tp_size_ != 2u || rank >= tp_size_ || !residency_->p2p_enabled ||
        !p2p_split_rows_valid(rows) || latent_dim == 0u) {
        return Status::invalid_argument("mistral5: invalid p2p push moe combine", __FILE__, __LINE__);
    }
    const std::uint64_t count = static_cast<std::uint64_t>(rows) * latent_dim;
    const std::size_t slot_elems = residency_->p2p_comm_slot_elems;
    if (count > slot_elems) {
        return Status::invalid_argument("mistral5: p2p push moe combine exceeds slot", __FILE__, __LINE__);
    }
    RankResidency& rr = residency_->ranks[rank];
    const std::uint32_t peer = 1u - rank;
    const std::uint32_t slot = next_ring_slot(rank);
    const std::size_t slot_off = static_cast<std::size_t>(slot) * slot_elems;
    bf16_t* peer_inbox = residency_->p2p_comm_bufs[peer] + slot_off;
    const bool aligned = ptrs_aligned16(moe_w2_compact, latent_acc, peer_inbox) && ((latent_dim & 7u) == 0u);
    const std::uint32_t b_id = p2p_barrier_cursor_[rank] % kMistral5P2pMaxBarriers;
    p2p_barrier_cursor_[rank] += rows;
    hipLaunchKernelGGL(
        mistral5_p2p_push_moe_combine_tp2_kernel,
        dim3(rows), dim3(256u), 0u, rr.stream,
        moe_w2_compact, topk_weights, latent_acc, peer_inbox,
        residency_->p2p_epoch_counters[rank],
        residency_->p2p_signal_flags[peer],
        rank, b_id, rows, topk, latent_dim, aligned ? 1u : 0u);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("mistral5: p2p push moe combine failed",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    out_token.slot = slot;
    out_token.barrier_id = b_id;
    out_token.rows = rows;
    out_token.count = count;
    out_token.active = true;
    return Status::make_ok();
}

Status TpTeam::p2p_push_bf16_tp2(
    std::uint32_t rank,
    const bf16_t* data,
    std::uint64_t count,
    P2pSplitToken& out_token,
    std::uint32_t rows) {
    out_token = P2pSplitToken{};
    if (tp_size_ != 2u || rank >= tp_size_ || !residency_->p2p_enabled || count == 0u ||
        !p2p_split_rows_valid(rows) || count % rows != 0u) {
        return Status::invalid_argument("mistral5: invalid p2p push bf16", __FILE__, __LINE__);
    }
    const std::size_t slot_elems = residency_->p2p_comm_slot_elems;
    if (count > slot_elems) {
        return Status::invalid_argument("mistral5: p2p push bf16 exceeds slot", __FILE__, __LINE__);
    }
    RankResidency& rr = residency_->ranks[rank];
    const std::uint32_t peer = 1u - rank;
    const std::uint32_t slot = next_ring_slot(rank);
    const std::size_t slot_off = static_cast<std::size_t>(slot) * slot_elems;
    bf16_t* peer_inbox = residency_->p2p_comm_bufs[peer] + slot_off;
    const std::uint64_t row_elems = count / rows;
    const bool aligned = ptrs_aligned16(data, peer_inbox) && ((row_elems & 7u) == 0u);
    const std::uint32_t b_id = p2p_barrier_cursor_[rank] % kMistral5P2pMaxBarriers;
    p2p_barrier_cursor_[rank] += rows;
    hipLaunchKernelGGL(
        mistral5_p2p_push_bf16_signal_tp2_kernel,
        dim3(rows), dim3(256u), 0u, rr.stream,
        data, peer_inbox,
        residency_->p2p_epoch_counters[rank],
        residency_->p2p_signal_flags[peer],
        rank, b_id, row_elems, aligned ? 1u : 0u);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("mistral5: p2p push bf16 failed",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    out_token.slot = slot;
    out_token.barrier_id = b_id;
    out_token.rows = rows;
    out_token.count = count;
    out_token.active = true;
    return Status::make_ok();
}

Status TpTeam::p2p_acquire_reduce_rmsnorm_tp2(
    std::uint32_t rank,
    const P2pSplitToken& token,
    bf16_t* latent_acc,
    const bf16_t* norm_weight,
    bf16_t* normed_out,
    std::uint32_t rows,
    std::uint32_t latent_dim,
    float eps,
    const bf16_t* push_data,
    std::uint32_t push_dim,
    P2pSplitToken* out_push_token) {
    if (out_push_token != nullptr) *out_push_token = P2pSplitToken{};
    if (!token.active || tp_size_ != 2u || rank >= tp_size_ || !residency_->p2p_enabled ||
        token.slot >= kMistral5P2pRingSlots || token.barrier_id >= kMistral5P2pMaxBarriers ||
        !p2p_split_rows_valid(rows) || latent_dim == 0u ||
        (norm_weight != nullptr && normed_out != nullptr && latent_dim > 4096u) ||
        rows != token.rows || static_cast<std::uint64_t>(rows) * latent_dim != token.count) {
        return Status::invalid_argument("mistral5: invalid p2p acquire token", __FILE__, __LINE__);
    }
    RankResidency& rr = residency_->ranks[rank];
    const std::uint32_t peer = 1u - rank;
    const std::size_t slot_elems = residency_->p2p_comm_slot_elems;
    const std::size_t slot_off = static_cast<std::size_t>(token.slot) * slot_elems;
    bf16_t* my_inbox = residency_->p2p_comm_bufs[rank] + slot_off;

    bf16_t* push_peer_inbox = nullptr;
    std::uint32_t push_bid = 0u;
    std::uint32_t push_aligned16 = 0u;
    if (push_data != nullptr && push_dim > 0u && out_push_token != nullptr) {
        const std::uint64_t push_count = static_cast<std::uint64_t>(rows) * push_dim;
        if (push_count > slot_elems) {
            return Status::invalid_argument("mistral5: fused p2p push exceeds slot", __FILE__, __LINE__);
        }
        const std::uint32_t push_slot = next_ring_slot(rank);
        const std::size_t push_off = static_cast<std::size_t>(push_slot) * slot_elems;
        push_peer_inbox = residency_->p2p_comm_bufs[peer] + push_off;
        push_bid = p2p_barrier_cursor_[rank] % kMistral5P2pMaxBarriers;
        p2p_barrier_cursor_[rank] += rows;
        push_aligned16 = (ptrs_aligned16(push_data, push_peer_inbox) && ((push_dim & 7u) == 0u)) ? 1u : 0u;
        out_push_token->slot = push_slot;
        out_push_token->barrier_id = push_bid;
        out_push_token->rows = rows;
        out_push_token->count = push_count;
        out_push_token->active = true;
    } else {
        push_data = nullptr;
        push_dim = 0u;
    }

    hipLaunchKernelGGL(
        mistral5_p2p_acquire_reduce_rmsnorm_tp2_kernel,
        dim3(rows), dim3(256u), 0u, rr.stream,
        latent_acc, my_inbox, norm_weight, normed_out,
        residency_->p2p_epoch_counters[rank],
        residency_->p2p_signal_flags[rank],
        residency_->p2p_signal_flags[peer],
        rank, peer, token.barrier_id, rr.abort_device, wait_info(rank),
        rows, latent_dim, eps,
        push_data, push_peer_inbox, push_dim, push_bid, push_aligned16);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("mistral5: p2p acquire reduce rmsnorm failed",
                                 hipGetErrorString(err), __FILE__, __LINE__);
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
        const std::size_t peer_slots = residency_->dcp_p2p_peer_slots;
        const std::size_t slot_elems = residency_->dcp_p2p_q_slot_elems;
        const std::size_t base_off = static_cast<std::size_t>(slot) * peer_slots * slot_elems;
        const std::uint64_t nbytes = local_elems * sizeof(bf16_t);
        if (tp_size_ == 2u) {
            const std::uint32_t peer = 1u - rank;
            bf16_t* peer_dst = residency_->dcp_p2p_q_bufs[peer] + base_off;
            const bool aligned = ptrs_aligned16(local_q, peer_dst);
            hipLaunchKernelGGL(
                mistral5_p2p_push1_bytes_kernel,
                dim3(vec_grid_blocks(local_elems, aligned)), dim3(256u), 0u, rr.stream,
                reinterpret_cast<std::uint8_t*>(peer_dst),
                reinterpret_cast<const std::uint8_t*>(local_q),
                nbytes, aligned ? 1u : 0u);
        } else {
            std::array<std::uint8_t*, 3u> dsts{};
            std::uint32_t di = 0u;
            for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                if (p == rank) continue;
                dsts[di++] = reinterpret_cast<std::uint8_t*>(
                    residency_->dcp_p2p_q_bufs[p] + base_off + static_cast<std::size_t>(rank) * slot_elems);
            }
            const bool aligned = ptrs_aligned16(local_q, dsts[0], dsts[1], dsts[2]);
            hipLaunchKernelGGL(
                mistral5_p2p_push3_bytes_kernel,
                dim3(vec_grid_blocks(local_elems, aligned)), dim3(256u), 0u, rr.stream,
                dsts[0], dsts[1], dsts[2],
                reinterpret_cast<const std::uint8_t*>(local_q),
                nbytes, aligned ? 1u : 0u);
        }
        if (const auto perr = hipGetLastError(); perr != hipSuccess) {
            return Status::hip_error("mistral5: all_gather_q P2P push failed",
                                     hipGetErrorString(perr), __FILE__, __LINE__);
        }
        const std::uint32_t all_mask = (1u << tp_size_) - 1u;
        Status bst = launch_p2p_barrier(rank, all_mask);
        if (!bst.ok()) return bst;

        const std::uint64_t total_elems = static_cast<std::uint64_t>(tp_size_) * local_elems;
        const std::uint32_t blocks = static_cast<std::uint32_t>((total_elems + 255u) / 256u);
        if (tp_size_ == 2u) {
            const bf16_t* my_inbox = residency_->dcp_p2p_q_bufs[rank] + base_off;
            const bf16_t* p0 = (rank == 0u) ? local_q : my_inbox;
            const bf16_t* p1 = (rank == 1u) ? local_q : my_inbox;
            if ((local_row_elems % 8u) == 0u && ptrs_aligned16(p0, p1, full_q)) {
                const std::uint32_t local_row_u4 = static_cast<std::uint32_t>(local_row_elems >> 3u);
                const dim3 grid((local_row_u4 + 255u) / 256u, rows, 1u);
                hipLaunchKernelGGL(
                    mistral5_tp_allgather_q2_bf16_vec_kernel, grid, dim3(256u), 0u, rr.stream,
                    p0, p1, full_q, rows, local_row_u4);
            } else {
                hipLaunchKernelGGL(
                    mistral5_tp_allgather_q2_bf16_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                    p0, p1, full_q, rows, local_q_heads, head_dim);
            }
        } else {
            const bf16_t* my_base = residency_->dcp_p2p_q_bufs[rank] + base_off;
            const bf16_t* p0 = (rank == 0u) ? local_q : (my_base + 0u * slot_elems);
            const bf16_t* p1 = (rank == 1u) ? local_q : (my_base + 1u * slot_elems);
            const bf16_t* p2 = (rank == 2u) ? local_q : (my_base + 2u * slot_elems);
            const bf16_t* p3 = (rank == 3u) ? local_q : (my_base + 3u * slot_elems);
            hipLaunchKernelGGL(
                mistral5_tp_allgather_q4_bf16_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                p0, p1, p2, p3, full_q, rows, local_q_heads, head_dim);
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
    std::uint32_t topk,
    bool allow_packed_u16f16) {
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
        const std::size_t peer_slots = residency_->dcp_p2p_peer_slots;
        const std::size_t val_slot = residency_->dcp_p2p_topk_slot_elems;
        const std::size_t row_slot = residency_->dcp_p2p_topk_rows_slot;
        const std::size_t val_base = static_cast<std::size_t>(slot) * peer_slots * val_slot;
        const std::size_t row_base = static_cast<std::size_t>(slot) * peer_slots * row_slot;
        const std::size_t peer_sub_val = tp_size_ == 2u ? 0u : static_cast<std::size_t>(rank) * val_slot;
        const std::size_t peer_sub_row = tp_size_ == 2u ? 0u : static_cast<std::size_t>(rank) * row_slot;

        auto push_array = [&](const void* src, std::uint64_t nbytes, auto get_peer_dst) -> Status {
            const std::uint64_t count16 = (nbytes + 15u) >> 4u;
            if (tp_size_ == 2u) {
                void* dst = get_peer_dst(1u - rank);
                const bool aligned = ptrs_aligned16(src, dst);
                hipLaunchKernelGGL(
                    mistral5_p2p_push1_bytes_kernel,
                    dim3(vec_grid_blocks(count16 << 3u, aligned)), dim3(256u), 0u, rr.stream,
                    static_cast<std::uint8_t*>(dst), static_cast<const std::uint8_t*>(src),
                    nbytes, aligned ? 1u : 0u);
            } else {
                std::array<std::uint8_t*, 3u> dsts{};
                std::uint32_t di = 0u;
                for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                    if (p == rank) continue;
                    dsts[di++] = static_cast<std::uint8_t*>(get_peer_dst(p));
                }
                const bool aligned = ptrs_aligned16(src, dsts[0], dsts[1], dsts[2]);
                hipLaunchKernelGGL(
                    mistral5_p2p_push3_bytes_kernel,
                    dim3(vec_grid_blocks(count16 << 3u, aligned)), dim3(256u), 0u, rr.stream,
                    dsts[0], dsts[1], dsts[2], static_cast<const std::uint8_t*>(src),
                    nbytes, aligned ? 1u : 0u);
            }
            const hipError_t perr = hipGetLastError();
            if (perr != hipSuccess) {
                return Status::hip_error("mistral5: dcp_topk P2P push failed",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            }
            return Status::make_ok();
        };

        if (allow_packed_u16f16) {
            if (tp_size_ == 2u) {
                auto* dst = reinterpret_cast<std::uint32_t*>(
                    residency_->dcp_p2p_topk_scores[1u - rank] + val_base + peer_sub_val);
                std::uint32_t* dst_cnt = residency_->dcp_p2p_topk_counts[1u - rank] + row_base + peer_sub_row;
                const bool aligned = ptrs_aligned16(dst, local_scores, local_pos);
                const std::uint64_t work = aligned ? ((elems + 3u) >> 2u) : elems;
                const std::uint64_t raw_b = (work + 255u) >> 8u;
                const std::uint32_t blocks = static_cast<std::uint32_t>(
                    raw_b == 0u ? 1u : (raw_b > 1024u ? 1024u : raw_b));
                hipLaunchKernelGGL(
                    mistral5_p2p_pack_push1_dcp_topk_u16f16_kernel,
                    dim3(blocks), dim3(256u), 0u, rr.stream,
                    dst, local_scores, local_pos, elems, aligned ? 1u : 0u,
                    dst_cnt, local_counts, rows);
                if (const auto perr = hipGetLastError(); perr != hipSuccess) {
                    return Status::hip_error("mistral5: dcp_topk packed P2P push failed",
                                             hipGetErrorString(perr), __FILE__, __LINE__);
                }
            } else {
                std::array<std::uint32_t*, 3u> dsts{};
                std::uint32_t di = 0u;
                for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                    if (p == rank) continue;
                    dsts[di++] = reinterpret_cast<std::uint32_t*>(
                        residency_->dcp_p2p_topk_scores[p] + val_base + peer_sub_val);
                }
                const bool aligned = ptrs_aligned16(local_scores, local_pos, dsts[0], dsts[1]) &&
                                     ptrs_aligned16(dsts[2], local_scores);
                const std::uint64_t work = aligned ? ((elems + 3u) >> 2u) : elems;
                const std::uint64_t raw_b = (work + 255u) >> 8u;
                const std::uint32_t blocks = static_cast<std::uint32_t>(
                    raw_b == 0u ? 1u : (raw_b > 1024u ? 1024u : raw_b));
                hipLaunchKernelGGL(
                    mistral5_p2p_pack_push3_dcp_topk_u16f16_kernel,
                    dim3(blocks), dim3(256u), 0u, rr.stream,
                    dsts[0], dsts[1], dsts[2], local_scores, local_pos, elems, aligned ? 1u : 0u);
                if (const auto perr = hipGetLastError(); perr != hipSuccess) {
                    return Status::hip_error("mistral5: dcp_topk packed P2P push failed",
                                             hipGetErrorString(perr), __FILE__, __LINE__);
                }
                Status pst = push_array(local_counts, rows * sizeof(std::uint32_t), [&](std::uint32_t p) -> void* {
                    return residency_->dcp_p2p_topk_counts[p] + row_base + peer_sub_row;
                });
                if (!pst.ok()) return pst;
            }

            const std::uint32_t all_mask = (1u << tp_size_) - 1u;
            Status bst = launch_p2p_barrier(rank, all_mask);
            if (!bst.ok()) return bst;

            DcpTopkPackedPeerPtrs peers{};
            for (std::uint32_t r = 0u; r < tp_size_; ++r) {
                if (r == rank) {
                    peers.packed[r] = nullptr;
                    peers.counts[r] = local_counts;
                } else {
                    const std::size_t sub_v = tp_size_ == 2u ? 0u : static_cast<std::size_t>(r) * val_slot;
                    const std::size_t sub_r = tp_size_ == 2u ? 0u : static_cast<std::size_t>(r) * row_slot;
                    peers.packed[r] = reinterpret_cast<const std::uint32_t*>(
                        residency_->dcp_p2p_topk_scores[rank] + val_base + sub_v);
                    peers.counts[r] = residency_->dcp_p2p_topk_counts[rank] + row_base + sub_r;
                }
            }
            hipLaunchKernelGGL(
                mistral5_dcp_topk_merge_p2p_u16f16_kernel,
                dim3(rows), dim3(256u), 0u, rr.stream,
                peers, local_scores, local_pos, owned_local_slots, owned_counts,
                rank, tp_size_, topk, residency_->dcp_page_size);
            const hipError_t kerr = hipGetLastError();
            if (kerr != hipSuccess) {
                return Status::hip_error("mistral5: dcp_topk packed P2P merge kernel failed",
                                         hipGetErrorString(kerr), __FILE__, __LINE__);
            }
            return Status::make_ok();
        }

        Status pst = push_array(local_scores, elems * sizeof(float), [&](std::uint32_t p) -> void* {
            return residency_->dcp_p2p_topk_scores[p] + val_base + peer_sub_val;
        });
        if (!pst.ok()) return pst;
        pst = push_array(local_pos, elems * sizeof(std::int32_t), [&](std::uint32_t p) -> void* {
            return residency_->dcp_p2p_topk_pos[p] + val_base + peer_sub_val;
        });
        if (!pst.ok()) return pst;
        pst = push_array(local_counts, rows * sizeof(std::uint32_t), [&](std::uint32_t p) -> void* {
            return residency_->dcp_p2p_topk_counts[p] + row_base + peer_sub_row;
        });
        if (!pst.ok()) return pst;

        const std::uint32_t all_mask = (1u << tp_size_) - 1u;
        Status bst = launch_p2p_barrier(rank, all_mask);
        if (!bst.ok()) return bst;

        DcpTopkPeerPtrs peers{};
        for (std::uint32_t r = 0u; r < tp_size_; ++r) {
            if (r == rank) {
                peers.scores[r] = local_scores;
                peers.pos[r] = local_pos;
                peers.counts[r] = local_counts;
            } else {
                const std::size_t sub_v = tp_size_ == 2u ? 0u : static_cast<std::size_t>(r) * val_slot;
                const std::size_t sub_r = tp_size_ == 2u ? 0u : static_cast<std::size_t>(r) * row_slot;
                peers.scores[r] = residency_->dcp_p2p_topk_scores[rank] + val_base + sub_v;
                peers.pos[r] = residency_->dcp_p2p_topk_pos[rank] + val_base + sub_v;
                peers.counts[r] = residency_->dcp_p2p_topk_counts[rank] + row_base + sub_r;
            }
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
        const std::size_t peer_slots = residency_->dcp_p2p_peer_slots;
        const std::size_t o_slot = residency_->dcp_p2p_o_slot_elems;
        const std::size_t lse_slot = residency_->dcp_p2p_lse_slot_elems;
        const std::size_t o_base = static_cast<std::size_t>(slot) * peer_slots * o_slot;
        const std::size_t lse_base = static_cast<std::size_t>(slot) * peer_slots * lse_slot;
        const std::size_t peer_sub_o = tp_size_ == 2u ? 0u : static_cast<std::size_t>(rank) * o_slot;
        const std::size_t peer_sub_lse = tp_size_ == 2u ? 0u : static_cast<std::size_t>(rank) * lse_slot;

        auto push_f32 = [&](const float* src, std::uint64_t elems, auto get_peer_dst) -> Status {
            const std::uint64_t nbytes = elems * sizeof(float);
            if (tp_size_ == 2u) {
                float* dst = get_peer_dst(1u - rank);
                const bool aligned = ptrs_aligned16(src, dst);
                hipLaunchKernelGGL(
                    mistral5_p2p_push1_bytes_kernel,
                    dim3(vec_grid_blocks(elems * 2u, aligned)), dim3(256u), 0u, rr.stream,
                    reinterpret_cast<std::uint8_t*>(dst),
                    reinterpret_cast<const std::uint8_t*>(src),
                    nbytes, aligned ? 1u : 0u);
            } else {
                std::array<std::uint8_t*, 3u> dsts{};
                std::uint32_t di = 0u;
                for (std::uint32_t p = 0u; p < tp_size_; ++p) {
                    if (p == rank) continue;
                    dsts[di++] = reinterpret_cast<std::uint8_t*>(get_peer_dst(p));
                }
                const bool aligned = ptrs_aligned16(src, dsts[0], dsts[1], dsts[2]);
                hipLaunchKernelGGL(
                    mistral5_p2p_push3_bytes_kernel,
                    dim3(vec_grid_blocks(elems * 2u, aligned)), dim3(256u), 0u, rr.stream,
                    dsts[0], dsts[1], dsts[2],
                    reinterpret_cast<const std::uint8_t*>(src),
                    nbytes, aligned ? 1u : 0u);
            }
            const hipError_t perr = hipGetLastError();
            if (perr != hipSuccess) {
                return Status::hip_error("mistral5: dcp_lse P2P push failed",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            }
            return Status::make_ok();
        };

        const bool use_tp2_half_push =
            (tp_size_ == 2u) &&
            (full_q_heads == 2u * local_q_heads) &&
            (q_head_offset == 0u || q_head_offset == local_q_heads) &&
            ((head_dim % 4u) == 0u) &&
            ptrs_aligned16(residency_->dcp_p2p_o_bufs[0] + o_base, residency_->dcp_p2p_o_bufs[1] + o_base,
                           residency_->ranks[0].ws.dcp_partial_o, residency_->ranks[1].ws.dcp_partial_o);
        if (use_tp2_half_push && !ptrs_aligned16(partial_o_f32, nullptr)) {
            return Status::invalid_argument("mistral5: unaligned DCP LSE input", __FILE__, __LINE__);
        }

        if (use_tp2_half_push && residency_->mk_enabled && rows <= 4u && local_q_heads <= 16u &&
            residency_->p2p_epoch_counters[rank] != nullptr &&
            residency_->p2p_signal_flags[rank] != nullptr &&
            residency_->p2p_signal_flags[1u - rank] != nullptr) {
            const std::uint32_t peer = 1u - rank;
            const std::uint32_t peer_head_offset = (q_head_offset == 0u) ? local_q_heads : 0u;
            const std::uint32_t b_id = p2p_barrier_cursor_[rank] % kMistral5P2pMaxBarriers;
            p2p_barrier_cursor_[rank] += rows;
            hipLaunchKernelGGL(
                mistral5_p2p_dcp_lse_tp2_oneshot_kernel,
                dim3(rows), dim3(256u), 0u, rr.stream,
                partial_o_f32, partial_lse_f32,
                residency_->dcp_p2p_o_bufs[rank] + o_base,
                residency_->dcp_p2p_o_bufs[peer] + o_base,
                residency_->dcp_p2p_lse_bufs[rank] + lse_base,
                residency_->dcp_p2p_lse_bufs[peer] + lse_base,
                out_local_bf16,
                residency_->p2p_epoch_counters[rank],
                residency_->p2p_signal_flags[rank],
                residency_->p2p_signal_flags[peer],
                rank, b_id, rr.abort_device, wait_info(rank),
                rows, full_q_heads, local_q_heads, q_head_offset, peer_head_offset, head_dim);
            const hipError_t kerr = hipGetLastError();
            if (kerr != hipSuccess) {
                return Status::hip_error("mistral5: dcp_lse oneshot TP=2 kernel failed",
                                         hipGetErrorString(kerr), __FILE__, __LINE__);
            }
            return Status::make_ok();
        }

        if (use_tp2_half_push) {
            const std::uint32_t peer_head_offset = (q_head_offset == 0u) ? local_q_heads : 0u;
            const std::uint32_t head_dim_u4 = head_dim >> 2u;
            const std::uint32_t local_row_u4 = local_q_heads * head_dim_u4;
            const dim3 push_grid((local_row_u4 + 255u) / 256u, rows, 1u);
            hipLaunchKernelGGL(
                mistral5_push_dcp_o_half_vec_kernel, push_grid, dim3(256u), 0u, rr.stream,
                residency_->dcp_p2p_o_bufs[1u - rank] + o_base, partial_o_f32,
                residency_->dcp_p2p_lse_bufs[1u - rank] + lse_base, partial_lse_f32,
                rows, full_q_heads, local_q_heads, peer_head_offset, head_dim_u4);
            if (const auto perr = hipGetLastError(); perr != hipSuccess) {
                return Status::hip_error("mistral5: dcp_lse half O P2P push failed",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            }
        } else {
            Status pst = push_f32(partial_o_f32, full_o_elems, [&](std::uint32_t p) {
                return residency_->dcp_p2p_o_bufs[p] + o_base + peer_sub_o;
            });
            if (!pst.ok()) return pst;
            pst = push_f32(partial_lse_f32, full_lse_elems, [&](std::uint32_t p) {
                return residency_->dcp_p2p_lse_bufs[p] + lse_base + peer_sub_lse;
            });
            if (!pst.ok()) return pst;
        }

        const std::uint32_t all_mask = (1u << tp_size_) - 1u;
        Status bst = launch_p2p_barrier(rank, all_mask);
        if (!bst.ok()) return bst;

        const std::uint64_t out_elems = static_cast<std::uint64_t>(rows) * local_q_heads * head_dim;
        const std::uint32_t blocks = static_cast<std::uint32_t>((out_elems + 255u) / 256u);
        if (use_tp2_half_push) {
            const std::uint32_t total_heads = rows * local_q_heads;
            hipLaunchKernelGGL(
                mistral5_dcp_lse_reduce2_peer_half_kernel, dim3(total_heads), dim3(256u), 0u, rr.stream,
                partial_o_f32, partial_lse_f32,
                residency_->dcp_p2p_o_bufs[rank] + o_base,
                residency_->dcp_p2p_lse_bufs[rank] + lse_base,
                out_local_bf16, rows, full_q_heads, local_q_heads, q_head_offset, head_dim);
        } else if (tp_size_ == 2u) {
            const float* my_o = residency_->dcp_p2p_o_bufs[rank] + o_base;
            const float* my_lse = residency_->dcp_p2p_lse_bufs[rank] + lse_base;
            hipLaunchKernelGGL(
                mistral5_dcp_lse_reduce2_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                rank == 0u ? partial_o_f32 : my_o,
                rank == 0u ? partial_lse_f32 : my_lse,
                rank == 1u ? partial_o_f32 : my_o,
                rank == 1u ? partial_lse_f32 : my_lse,
                out_local_bf16, rows, full_q_heads, local_q_heads, q_head_offset, head_dim);
        } else {
            const float* my_o_base = residency_->dcp_p2p_o_bufs[rank] + o_base;
            const float* my_lse_base = residency_->dcp_p2p_lse_bufs[rank] + lse_base;
            hipLaunchKernelGGL(
                mistral5_dcp_lse_reduce4_kernel, dim3(blocks), dim3(256u), 0u, rr.stream,
                rank == 0u ? partial_o_f32 : (my_o_base + 0u * o_slot),
                rank == 0u ? partial_lse_f32 : (my_lse_base + 0u * lse_slot),
                rank == 1u ? partial_o_f32 : (my_o_base + 1u * o_slot),
                rank == 1u ? partial_lse_f32 : (my_lse_base + 1u * lse_slot),
                rank == 2u ? partial_o_f32 : (my_o_base + 2u * o_slot),
                rank == 2u ? partial_lse_f32 : (my_lse_base + 2u * lse_slot),
                rank == 3u ? partial_o_f32 : (my_o_base + 3u * o_slot),
                rank == 3u ? partial_lse_f32 : (my_lse_base + 3u * lse_slot),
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
        if (local_id < 0 || !std::isfinite(local_val)) {
            return Status::invalid_argument("mistral5: invalid local argmax", __FILE__, __LINE__);
        }
        out_global_id = local_id;
        return Status::make_ok();
    }
    argmax_vals_[rank] = local_val;
    argmax_ids_[rank] = local_id;
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: argmax barrier aborted", __FILE__, __LINE__);
    }
    bool valid = argmax_ids_[0] >= 0 && std::isfinite(argmax_vals_[0]);
    float best_v = argmax_vals_[0];
    std::int32_t best_id = argmax_ids_[0];
    for (std::uint32_t r = 1u; r < tp_size_; ++r) {
        valid = valid && argmax_ids_[r] >= 0 && std::isfinite(argmax_vals_[r]);
        if (argmax_vals_[r] > best_v ||
            (argmax_vals_[r] == best_v && argmax_ids_[r] < best_id)) {
            best_v = argmax_vals_[r];
            best_id = argmax_ids_[r];
        }
    }
    if (!barrier_.arrive_and_wait()) {
        return Status::invalid_state("mistral5: argmax barrier aborted", __FILE__, __LINE__);
    }
    if (!valid) return Status::invalid_argument("mistral5: invalid rank argmax", __FILE__, __LINE__);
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

    const std::size_t flag_bytes =
        (static_cast<std::size_t>(kMistral5P2pMaxBarriers) * kMaxTpRanks + kMaxTpRanks) *
        sizeof(std::uint32_t);
    const std::size_t ep_bytes =
        kP2pEpochWords * sizeof(std::uint32_t);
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

Status sample_rows_top_p_distributed(
    std::span<const TopPDistributedRankView> ranks,
    TpTeam* team,
    std::uint32_t rows,
    std::uint32_t vocab_size,
    std::span<const scheduling::SamplingConfig> samplings,
    std::span<const std::uint64_t> sample_indices,
    std::span<std::int32_t> out_tokens,
    std::span<const float> precomputed_lmax,
    std::span<const std::int32_t> precomputed_first_id) {
    auto hip_check_tp = [](hipError_t err, const char* what, const char* file, int line) -> Status {
        if (err == hipSuccess) return Status::make_ok();
        return Status::hip_error(what, hipGetErrorString(err), file, line);
    };
    const std::uint32_t num_ranks = static_cast<std::uint32_t>(ranks.size());
    if (num_ranks == 0u || num_ranks > kMaxTpRanks ||
        rows == 0u || rows > kMistral5GpuGumbelMaxRows ||
        vocab_size == 0u || vocab_size > 0x7fffffffu ||
        samplings.size() < rows || sample_indices.size() < rows || out_tokens.size() < rows) {
        return Status::invalid_argument("mistral5: invalid distributed Top-P arguments", __FILE__, __LINE__);
    }
    if (precomputed_lmax.empty() != precomputed_first_id.empty()) {
        return Status::invalid_argument("mistral5: precomputed Top-P lmax and first_id must both be provided", __FILE__, __LINE__);
    }
    const bool use_precomputed = !precomputed_lmax.empty() && !precomputed_first_id.empty();
    if ((!precomputed_lmax.empty() && precomputed_lmax.size() != rows) ||
        (!precomputed_first_id.empty() && precomputed_first_id.size() != rows)) {
        return Status::invalid_argument("mistral5: invalid precomputed Top-P spans", __FILE__, __LINE__);
    }
    for (std::uint32_t r = 0u; r < rows; ++r) {
        const auto& sampling = samplings[r];
        if (!(sampling.temperature > 0.0f) || !std::isfinite(sampling.temperature) ||
            sampling.top_k != 0u || !(sampling.top_p > 0.0f && sampling.top_p < 1.0f) ||
            !std::isfinite(sampling.top_p) || !std::isfinite(sampling.min_p) ||
            sampling.min_p < 0.0f || sampling.min_p > 1.0f) {
            return Status::invalid_argument("mistral5: invalid GPU Top-P sampling config", __FILE__, __LINE__);
        }
    }
    constexpr std::size_t kCollectOutBytes =
        ((kMistral5GpuGumbelMaxRows * sizeof(TopPRowCollectOut)) + 255u) & ~std::size_t(255u);
    constexpr std::size_t kValHistOutBytes =
        ((kMistral5GpuGumbelMaxRows * sizeof(TopPRadixValHist)) + 255u) & ~std::size_t(255u);
    constexpr std::size_t kIdHistOutBytes =
        ((kMistral5GpuGumbelMaxRows * 256u * sizeof(std::uint32_t)) + 255u) & ~std::size_t(255u);
    constexpr std::size_t kRowMaxOutBytes = 1024u;
    constexpr std::size_t kCutoffOutBytes = 1024u;
    std::array<std::uint32_t, kMaxTpRanks> rank_order{};
    for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
        const auto& rv = ranks[rk];
        if (rv.logits == nullptr || rv.local_vocab == 0u ||
            rv.vocab_offset > vocab_size || rv.local_vocab > vocab_size - rv.vocab_offset ||
            rv.scratch == nullptr || rv.scratch_bytes < kMistral5TopPScratchBytes ||
            (reinterpret_cast<std::uintptr_t>(rv.scratch) & 15u) != 0u) {
            return Status::invalid_state("mistral5: invalid distributed Top-P rank workspace", __FILE__, __LINE__);
        }
        rank_order[rk] = rk;
    }
    std::sort(rank_order.begin(), rank_order.begin() + num_ranks,
              [&](std::uint32_t a, std::uint32_t b) noexcept {
                  return ranks[a].vocab_offset < ranks[b].vocab_offset;
              });
    {
        std::uint32_t expected_off = 0u;
        for (std::uint32_t oi = 0u; oi < num_ranks; ++oi) {
            const auto& rv = ranks[rank_order[oi]];
            if (rv.vocab_offset != expected_off) {
                return Status::invalid_state("mistral5: distributed Top-P shards must partition vocab without gaps or overlaps", __FILE__, __LINE__);
            }
            expected_off += rv.local_vocab;
        }
        if (expected_off != vocab_size) {
            return Status::invalid_state("mistral5: distributed Top-P shards do not cover full vocab", __FILE__, __LINE__);
        }
    }

    auto run_ranks = [&](const auto& fn) -> Status {
        if (team != nullptr) {
            return team->run(fn);
        }
        for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
            Status st = hip_check_tp(hipSetDevice(ranks[rk].device_id), "mistral5: Top-P set device", __FILE__, __LINE__);
            if (!st.ok()) return st;
            st = fn(rk);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    };

    std::array<float, kMistral5GpuGumbelMaxRows> row_lmax{};
    std::array<std::int32_t, kMistral5GpuGumbelMaxRows> row_first_id{};

    if (use_precomputed) {
        for (std::uint32_t r = 0u; r < rows; ++r) {
            if (!std::isfinite(precomputed_lmax[r]) || precomputed_first_id[r] < 0 ||
                static_cast<std::uint32_t>(precomputed_first_id[r]) >= vocab_size) {
                return Status::invalid_argument("no finite logits available for Top-P sampling", __FILE__, __LINE__);
            }
            row_lmax[r] = precomputed_lmax[r];
            row_first_id[r] = precomputed_first_id[r];
        }
    } else {
        std::array<std::array<RowMaxFirstStatus, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_max{};
        Status st = run_ranks([&](std::uint32_t rk) -> Status {
            const auto& rv = ranks[rk];
            auto* dev_out = static_cast<RowMaxFirstStatus*>(rv.scratch);
            void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kRowMaxOutBytes;
            Status s = hip_check_tp(
                launch_row_max_first_validate_f32(
                    rv.logits, dev_out, rows, rv.local_vocab, rv.vocab_offset,
                    rv.stream, tmp, rv.scratch_bytes - kRowMaxOutBytes),
                "mistral5: Top-P row_max_first_validate", __FILE__, __LINE__);
            if (!s.ok()) return s;
            void* dst = (rv.host_staging != nullptr &&
                         rv.host_staging_bytes >= rows * sizeof(RowMaxFirstStatus))
                ? rv.host_staging
                : static_cast<void*>(rank_max[rk].data());
            s = hip_check_tp(
                hipMemcpyAsync(dst, dev_out, rows * sizeof(RowMaxFirstStatus),
                               hipMemcpyDeviceToHost, rv.stream),
                "mistral5: Top-P D2H row_max_first", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P row_max_first sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            if (dst != static_cast<void*>(rank_max[rk].data())) {
                std::memcpy(rank_max[rk].data(), dst, rows * sizeof(RowMaxFirstStatus));
            }
            return Status::make_ok();
        });
        if (!st.ok()) return st;

        for (std::uint32_t r = 0u; r < rows; ++r) {
            bool any_fin = false;
            float gmax = -3.402823466e+38f;
            std::int32_t gfirst = -1;
            for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                const auto& rm = rank_max[rk][r];
                if (rm.status < 0) {
                    return Status::invalid_argument("NaN or positive infinity in logits", __FILE__, __LINE__);
                }
                if (rm.status > 0) {
                    if (!any_fin || rm.max_val > gmax ||
                        (rm.max_val == gmax && rm.first_id < gfirst)) {
                        gmax = rm.max_val;
                        gfirst = rm.first_id;
                        any_fin = true;
                    }
                }
            }
            if (!any_fin || !std::isfinite(gmax) || gfirst < 0) {
                return Status::invalid_argument("no finite logits available for Top-P sampling", __FILE__, __LINE__);
            }
            row_lmax[r] = gmax;
            row_first_id[r] = gfirst;
        }
    }

    TopPCollectBatchParams cparams{};
    for (std::uint32_t r = 0u; r < rows; ++r) {
        cparams.lmax[r] = row_lmax[r];
        cparams.temperature[r] = samplings[r].temperature;
        if (samplings[r].min_p > 0.0f) {
            const float floor = runtime::min_p_logit_delta_floor(
                samplings[r].temperature, samplings[r].min_p);
            cparams.delta_cap[r] = std::nextafter(floor, -std::numeric_limits<float>::infinity());
        } else {
            cparams.delta_cap[r] = -10.0f * samplings[r].temperature;
        }
    }

    std::array<std::vector<TopPRowCollectOut>, kMaxTpRanks> collect_fallback_storage{};
    std::array<const TopPRowCollectOut*, kMaxTpRanks> collect_host{};
    Status st = run_ranks([&](std::uint32_t rk) -> Status {
        const auto& rv = ranks[rk];
        auto* dev_out = static_cast<TopPRowCollectOut*>(rv.scratch);
        void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kCollectOutBytes;
        Status s = hip_check_tp(
            launch_top_p_collect_f32(
                rv.logits, dev_out, rows, rv.local_vocab, rv.vocab_offset,
                cparams, rv.stream, tmp, rv.scratch_bytes - kCollectOutBytes),
            "mistral5: Top-P collect", __FILE__, __LINE__);
        if (!s.ok()) return s;
        const std::size_t copy_bytes = static_cast<std::size_t>(rows) * sizeof(TopPRowCollectOut);
        TopPRowCollectOut* dst = nullptr;
        if (rv.host_staging != nullptr && rv.host_staging_bytes >= copy_bytes) {
            dst = static_cast<TopPRowCollectOut*>(rv.host_staging);
        } else {
            collect_fallback_storage[rk].resize(rows);
            dst = collect_fallback_storage[rk].data();
        }
        collect_host[rk] = dst;
        s = hip_check_tp(
            hipMemcpyAsync(dst, dev_out, copy_bytes, hipMemcpyDeviceToHost, rv.stream),
            "mistral5: Top-P D2H collect", __FILE__, __LINE__);
        if (!s.ok()) return s;
        return hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P collect sync", __FILE__, __LINE__);
    });
    if (!st.ok()) return st;

    std::vector<std::uint32_t> fallback_rows;
    std::vector<TopPCandidate> merged_cands;
    std::vector<double> cand_weights;

    for (std::uint32_t r = 0u; r < rows; ++r) {
        double z_gpu = 0.0;
        double cm_gpu = 0.0;
        std::uint64_t fin_total = 0u;
        std::uint64_t cand_total = 0u;
        bool any_overflow = false;
        for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
            const auto& sum = collect_host[rk][r].summary;
            z_gpu += sum.z_total;
            cm_gpu += sum.cand_mass;
            fin_total += sum.finite_count;
            cand_total += sum.cand_count;
            if (sum.cand_count > kMistral5TopPCandCap) any_overflow = true;
        }
        if (!std::isfinite(z_gpu) || !(z_gpu > 0.0) || fin_total == 0u) {
            return Status::invalid_argument("non-positive softmax normalizer", __FILE__, __LINE__);
        }
        const double top_p_mass_gpu = static_cast<double>(samplings[r].top_p) * z_gpu;
        const bool fast_exact = !any_overflow && cand_total > 0u &&
            (samplings[r].min_p > 0.0f ||
             cand_total == fin_total ||
             cm_gpu > top_p_mass_gpu * (1.0 + 1e-12));
        if (!fast_exact) {
            fallback_rows.push_back(r);
            continue;
        }

        merged_cands.clear();
        merged_cands.reserve(static_cast<std::size_t>(cand_total));
        for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
            const auto& row_out = collect_host[rk][r];
            const std::uint32_t cnt = row_out.summary.cand_count;
            merged_cands.insert(merged_cands.end(), row_out.cands, row_out.cands + cnt);
        }
        std::sort(merged_cands.begin(), merged_cands.end(),
                  [](const TopPCandidate& a, const TopPCandidate& b) noexcept {
                      return a.logit > b.logit || (a.logit == b.logit && a.id < b.id);
                  });

        const float lmax = row_lmax[r];
        const float temp = samplings[r].temperature;
        const float min_p = samplings[r].min_p;
        const double inv_temp = 1.0 / static_cast<double>(temp);
        cand_weights.resize(merged_cands.size());
        double cand_mass_host = 0.0;
        for (std::size_t i = 0u; i < merged_cands.size(); ++i) {
            const double w = std::exp(static_cast<double>(merged_cands[i].logit - lmax) * inv_temp);
            cand_weights[i] = w;
            cand_mass_host += w;
        }
        const double tail_z = (cand_total == fin_total) ? 0.0 : std::max(0.0, z_gpu - cm_gpu);
        const double z_total = cand_mass_host + tail_z;
        if (!std::isfinite(z_total) || !(z_total > 0.0)) {
            fallback_rows.push_back(r);
            continue;
        }
        const double top_p_mass = static_cast<double>(samplings[r].top_p) * z_total;
        // Bound Stage 2 tail uncertainty: scaled >= -34 uses exact FP64 exp(double),
        // scaled in [-56, -34) uses expf(float(scaled)) (w <= 1.72e-15, rel err <= 4e-6),
        // and scaled < -56 is truncated to 0 (w <= 4.8e-25). Account for z_gpu - cm_gpu
        // non-associativity with z_gpu * 1e-13 and fall back to exact FP64 Stage 3 if
        // any cutoff decision lies within this bound.
        const double tail_count = (cand_total == fin_total)
            ? 0.0
            : static_cast<double>(fin_total - cand_total);
        const double z_err = (cand_total == fin_total)
            ? 0.0
            : (z_gpu * 1e-13 + std::min(tail_z * 1e-5, tail_count * 2e-20) + tail_count * 1e-24);
        const double mass_tol = static_cast<double>(samplings[r].top_p) * z_err;
        if (cand_total < fin_total && min_p == 0.0f &&
            !(cand_mass_host > top_p_mass + mass_tol)) {
            fallback_rows.push_back(r);
            continue;
        }

        double prefix = 0.0;
        float best_score = -std::numeric_limits<float>::infinity();
        std::int32_t best_tok = -1;
        bool near_boundary = false;
        for (std::size_t i = 0u; i < merged_cands.size(); ++i) {
            const double w = cand_weights[i];
            const bool passes_min_p = min_p == 0.0f || static_cast<float>(w) >= min_p;
            if (i > 0u && passes_min_p && mass_tol > 0.0 &&
                std::abs(prefix - top_p_mass) <= mass_tol) {
                near_boundary = true;
                break;
            }
            const bool take = (i == 0u) || ((prefix < top_p_mass) && passes_min_p);
            if (take) {
                const std::int32_t tok = merged_cands[i].id;
                const float u = ::shelf::kernel::sampling_uniform(
                    samplings[r].seed, sample_indices[r], 0u,
                    static_cast<std::uint64_t>(static_cast<std::uint32_t>(tok)));
                const float score = ((merged_cands[i].logit - lmax) / temp) +
                    ::shelf::kernel::sampling_gumbel(u);
                if (best_tok < 0 || score > best_score || (score == best_score && tok < best_tok)) {
                    best_score = score;
                    best_tok = tok;
                }
            }
            prefix += w;
        }
        if (near_boundary) {
            fallback_rows.push_back(r);
            continue;
        }
        if (best_tok < 0 || static_cast<std::uint32_t>(best_tok) >= vocab_size) {
            return Status::invalid_state("mistral5: GPU Top-P fast sampling selected no token", __FILE__, __LINE__);
        }
        out_tokens[r] = best_tok;
    }

    if (fallback_rows.empty()) {
        return Status::make_ok();
    }

    const std::uint32_t F = static_cast<std::uint32_t>(fallback_rows.size());
    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_val_prefix{};
    std::array<double, kMistral5GpuGumbelMaxRows> fb_remaining{};
    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_equal_count{};
    std::array<std::array<std::uint32_t, kMaxTpRanks>, kMistral5GpuGumbelMaxRows> fb_rank_eq_cnt{};
    std::array<bool, kMistral5GpuGumbelMaxRows> fb_val_done{};
    for (std::uint32_t f = 0u; f < F; ++f) {
        fb_remaining[f] = 0.0;
    }

    std::array<std::array<TopPRadixValHist, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_val_hists{};
    for (std::uint32_t pass = 0u; pass < 8u; ++pass) {
        std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> active_fb{};
        std::uint32_t active_n = 0u;
        TopPRadixValBatchParams vparams{};
        vparams.pass = pass;
        for (std::uint32_t f = 0u; f < F; ++f) {
            if (fb_val_done[f]) continue;
            const std::uint32_t r = fallback_rows[f];
            active_fb[active_n] = f;
            vparams.row_map[active_n] = r;
            vparams.lmax[active_n] = row_lmax[r];
            vparams.temperature[active_n] = samplings[r].temperature;
            vparams.val_prefix[active_n] = fb_val_prefix[f];
            ++active_n;
        }
        if (active_n == 0u) break;

        st = run_ranks([&](std::uint32_t rk) -> Status {
            const auto& rv = ranks[rk];
            auto* dev_out = static_cast<TopPRadixValHist*>(rv.scratch);
            void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kValHistOutBytes;
            Status s = hip_check_tp(
                launch_top_p_radix_val_hist_f32(
                    rv.logits, dev_out, active_n, rv.local_vocab, vparams,
                    rv.stream, tmp, rv.scratch_bytes - kValHistOutBytes),
                "mistral5: Top-P radix val hist", __FILE__, __LINE__);
            if (!s.ok()) return s;
            const std::size_t bytes = static_cast<std::size_t>(active_n) * sizeof(TopPRadixValHist);
            void* dst = (rv.host_staging != nullptr && rv.host_staging_bytes >= bytes)
                ? rv.host_staging
                : static_cast<void*>(rank_val_hists[rk].data());
            s = hip_check_tp(
                hipMemcpyAsync(dst, dev_out, bytes, hipMemcpyDeviceToHost, rv.stream),
                "mistral5: Top-P D2H val hist", __FILE__, __LINE__);
            if (!s.ok()) return s;
            s = hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P val hist sync", __FILE__, __LINE__);
            if (!s.ok()) return s;
            if (dst != static_cast<void*>(rank_val_hists[rk].data())) {
                std::memcpy(rank_val_hists[rk].data(), dst, bytes);
            }
            return Status::make_ok();
        });
        if (!st.ok()) return st;

        const std::uint32_t shift = 28u - pass * 4u;
        for (std::uint32_t ai = 0u; ai < active_n; ++ai) {
            const std::uint32_t f = active_fb[ai];
            double bin_mass[16]{};
            std::uint32_t bin_cnt[16]{};
            std::uint32_t bin_min[16]{};
            std::uint32_t bin_max[16]{};
            for (std::uint32_t b = 0u; b < 16u; ++b) {
                bin_min[b] = 0xffffffffu;
                bin_max[b] = 0u;
                for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                    const auto& h = rank_val_hists[rk][ai];
                    if (h.cnt[b] > 0u) {
                        bin_mass[b] += h.mass[b];
                        bin_cnt[b] += h.cnt[b];
                        if (h.min_key[b] < bin_min[b]) bin_min[b] = h.min_key[b];
                        if (h.max_key[b] > bin_max[b]) bin_max[b] = h.max_key[b];
                    }
                }
            }
            if (pass == 0u) {
                double z_exact = 0.0;
                for (std::uint32_t b = 0u; b < 16u; ++b) z_exact += bin_mass[b];
                if (!std::isfinite(z_exact) || !(z_exact > 0.0)) {
                    return Status::invalid_argument("non-positive softmax normalizer", __FILE__, __LINE__);
                }
                fb_remaining[f] = static_cast<double>(samplings[fallback_rows[f]].top_p) * z_exact;
            }
            double acc = 0.0;
            double before = 0.0;
            int selected = -1;
            for (int d = 15; d >= 0; --d) {
                const double m = bin_mass[d];
                if (!(m > 0.0)) continue;
                selected = d;
                before = acc;
                acc += m;
                if (acc >= fb_remaining[f]) break;
            }
            if (selected < 0) {
                return Status::invalid_state("mistral5: Top-P value radix failed", __FILE__, __LINE__);
            }
            fb_remaining[f] -= before;
            if (bin_min[selected] == bin_max[selected]) {
                fb_val_prefix[f] = bin_min[selected];
                fb_equal_count[f] = bin_cnt[selected];
                for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                    fb_rank_eq_cnt[f][rk] = rank_val_hists[rk][ai].cnt[selected];
                }
                fb_val_done[f] = true;
            } else {
                fb_val_prefix[f] |= static_cast<std::uint32_t>(selected) << shift;
                if (pass == 7u) {
                    fb_equal_count[f] = bin_cnt[selected];
                    for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                        fb_rank_eq_cnt[f][rk] = rank_val_hists[rk][ai].cnt[selected];
                    }
                    fb_val_done[f] = true;
                }
            }
        }
    }

    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_id_prefix{};
    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_id_needed{};
    std::array<std::uint32_t, kMistral5GpuGumbelMaxRows> fb_id_target_rank{};
    std::array<bool, kMistral5GpuGumbelMaxRows> fb_id_done{};
    bool any_id_search = false;

    for (std::uint32_t f = 0u; f < F; ++f) {
        const std::uint32_t r = fallback_rows[f];
        const std::uint32_t eq_cnt = fb_equal_count[f];
        if (eq_cnt == 0u) {
            return Status::invalid_state("mistral5: Top-P empty cutoff bucket", __FILE__, __LINE__);
        }
        const std::uint32_t key = fb_val_prefix[f];
        const std::uint32_t raw_bits = (key & 0x80000000u) ? (key ^ 0x80000000u) : ~key;
        float cutoff_val = 0.0f;
        std::memcpy(&cutoff_val, &raw_bits, sizeof(float));
        const double inv_temp = 1.0 / static_cast<double>(samplings[r].temperature);
        const double weight = std::exp(static_cast<double>(cutoff_val - row_lmax[r]) * inv_temp);
        std::uint32_t needed = 1u;
        if (fb_remaining[f] > 0.0 && weight > 0.0) {
            const double raw = std::ceil(fb_remaining[f] / weight);
            needed = raw <= 1.0 ? 1u
                : (raw >= static_cast<double>(eq_cnt) ? eq_cnt : static_cast<std::uint32_t>(raw));
        } else if (fb_remaining[f] > 0.0) {
            needed = eq_cnt;
        }
        if (needed >= eq_cnt) {
            fb_id_prefix[f] = vocab_size - 1u;
            fb_id_done[f] = true;
            continue;
        }
        std::uint32_t cum = 0u;
        bool located = false;
        for (std::uint32_t oi = 0u; oi < num_ranks; ++oi) {
            const std::uint32_t rk = rank_order[oi];
            const std::uint32_t rc = fb_rank_eq_cnt[f][rk];
            if (needed <= cum + rc) {
                if (needed == cum + rc) {
                    fb_id_prefix[f] = ranks[rk].vocab_offset + ranks[rk].local_vocab - 1u;
                    fb_id_done[f] = true;
                } else {
                    fb_id_target_rank[f] = rk;
                    fb_id_needed[f] = needed - cum;
                    fb_id_prefix[f] = 0u;
                    fb_id_done[f] = false;
                    any_id_search = true;
                }
                located = true;
                break;
            }
            cum += rc;
        }
        if (!located) {
            return Status::invalid_state("mistral5: Top-P cutoff rank resolution failed", __FILE__, __LINE__);
        }
    }

    if (any_id_search) {
        std::array<std::vector<std::uint32_t>, kMaxTpRanks> rank_id_counts{};
        for (std::uint32_t pass = 0u; pass < 4u; ++pass) {
            const std::uint32_t shift = 24u - pass * 8u;
            if (((vocab_size - 1u) >> shift) == 0u) continue;
            std::array<std::array<std::uint32_t, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_active_fb{};
            std::array<std::uint32_t, kMaxTpRanks> rank_active_n{};
            std::array<TopPRadixIdBatchParams, kMaxTpRanks> rank_iparams{};
            bool any_active = false;
            for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                rank_iparams[rk].pass = pass;
            }
            for (std::uint32_t f = 0u; f < F; ++f) {
                if (fb_id_done[f]) continue;
                const std::uint32_t rk = fb_id_target_rank[f];
                const std::uint32_t idx = rank_active_n[rk]++;
                rank_active_fb[rk][idx] = f;
                rank_iparams[rk].row_map[idx] = fallback_rows[f];
                rank_iparams[rk].val_prefix[idx] = fb_val_prefix[f];
                rank_iparams[rk].id_prefix[idx] = fb_id_prefix[f];
                any_active = true;
            }
            if (!any_active) break;

            st = run_ranks([&](std::uint32_t rk) -> Status {
                const std::uint32_t an = rank_active_n[rk];
                if (an == 0u) return Status::make_ok();
                const auto& rv = ranks[rk];
                auto* dev_out = static_cast<std::uint32_t*>(rv.scratch);
                void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kIdHistOutBytes;
                Status s = hip_check_tp(
                    launch_top_p_radix_id_hist_f32(
                        rv.logits, dev_out, an, rv.local_vocab, rv.vocab_offset,
                        rank_iparams[rk], rv.stream, tmp, rv.scratch_bytes - kIdHistOutBytes),
                    "mistral5: Top-P radix id hist", __FILE__, __LINE__);
                if (!s.ok()) return s;
                const std::size_t elems = static_cast<std::size_t>(an) * 256u;
                const std::size_t bytes = elems * sizeof(std::uint32_t);
                rank_id_counts[rk].resize(elems);
                void* dst = (rv.host_staging != nullptr && rv.host_staging_bytes >= bytes)
                    ? rv.host_staging
                    : static_cast<void*>(rank_id_counts[rk].data());
                s = hip_check_tp(
                    hipMemcpyAsync(dst, dev_out, bytes, hipMemcpyDeviceToHost, rv.stream),
                    "mistral5: Top-P D2H id hist", __FILE__, __LINE__);
                if (!s.ok()) return s;
                s = hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P id hist sync", __FILE__, __LINE__);
                if (!s.ok()) return s;
                if (dst != static_cast<void*>(rank_id_counts[rk].data())) {
                    std::memcpy(rank_id_counts[rk].data(), dst, bytes);
                }
                return Status::make_ok();
            });
            if (!st.ok()) return st;

            for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
                for (std::uint32_t ai = 0u; ai < rank_active_n[rk]; ++ai) {
                    const std::uint32_t f = rank_active_fb[rk][ai];
                    const std::uint32_t* cnts = rank_id_counts[rk].data() + static_cast<std::size_t>(ai) * 256u;
                    std::uint32_t acc = 0u;
                    int selected = -1;
                    for (std::uint32_t d = 0u; d < 256u; ++d) {
                        if (cnts[d] == 0u) continue;
                        if (acc + cnts[d] >= fb_id_needed[f]) {
                            selected = static_cast<int>(d);
                            break;
                        }
                        acc += cnts[d];
                    }
                    if (selected < 0) {
                        return Status::invalid_state("mistral5: Top-P id radix failed", __FILE__, __LINE__);
                    }
                    fb_id_prefix[f] |= static_cast<std::uint32_t>(selected) << shift;
                    fb_id_needed[f] -= acc;
                }
            }
        }
    }

    TopPCutoffSampleBatchParams sparams{};
    for (std::uint32_t f = 0u; f < F; ++f) {
        const std::uint32_t r = fallback_rows[f];
        sparams.row_map[f] = r;
        sparams.lmax[f] = row_lmax[r];
        sparams.first_id[f] = row_first_id[r];
        sparams.val_prefix[f] = fb_val_prefix[f];
        sparams.id_prefix[f] = fb_id_prefix[f];
        sparams.temperature[f] = samplings[r].temperature;
        sparams.min_delta[f] = samplings[r].min_p > 0.0f
            ? runtime::min_p_logit_delta_floor(samplings[r].temperature, samplings[r].min_p)
            : -std::numeric_limits<float>::infinity();
        sparams.seed[f] = samplings[r].seed;
        sparams.sample_index[f] = sample_indices[r];
    }

    std::array<std::array<float, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_score{};
    std::array<std::array<std::int32_t, kMistral5GpuGumbelMaxRows>, kMaxTpRanks> rank_id{};
    st = run_ranks([&](std::uint32_t rk) -> Status {
        const auto& rv = ranks[rk];
        auto* dev_vals = static_cast<float*>(rv.scratch);
        auto* dev_ids = reinterpret_cast<std::int32_t*>(dev_vals + kMistral5GpuGumbelMaxRows);
        void* tmp = static_cast<std::uint8_t*>(rv.scratch) + kCutoffOutBytes;
        Status s = hip_check_tp(
            launch_top_p_sample_cutoff_f32(
                rv.logits, dev_vals, dev_ids, F, rv.local_vocab, rv.vocab_offset,
                sparams, rv.stream, tmp, rv.scratch_bytes - kCutoffOutBytes),
            "mistral5: Top-P cutoff sample", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check_tp(
            hipMemcpyAsync(rank_score[rk].data(), dev_vals, F * sizeof(float),
                           hipMemcpyDeviceToHost, rv.stream),
            "mistral5: Top-P D2H cutoff score", __FILE__, __LINE__);
        if (!s.ok()) return s;
        s = hip_check_tp(
            hipMemcpyAsync(rank_id[rk].data(), dev_ids, F * sizeof(std::int32_t),
                           hipMemcpyDeviceToHost, rv.stream),
            "mistral5: Top-P D2H cutoff id", __FILE__, __LINE__);
        if (!s.ok()) return s;
        return hip_check_tp(hipStreamSynchronize(rv.stream), "mistral5: Top-P cutoff sync", __FILE__, __LINE__);
    });
    if (!st.ok()) return st;

    for (std::uint32_t f = 0u; f < F; ++f) {
        const std::uint32_t r = fallback_rows[f];
        float best_s = -3.402823466e+38f;
        std::int32_t best_id = -1;
        for (std::uint32_t rk = 0u; rk < num_ranks; ++rk) {
            const std::int32_t cid = rank_id[rk][f];
            if (cid < 0) continue;
            const float cs = rank_score[rk][f];
            if (best_id < 0 || cs > best_s || (cs == best_s && cid < best_id)) {
                best_s = cs;
                best_id = cid;
            }
        }
        if (best_id < 0 || static_cast<std::uint32_t>(best_id) >= vocab_size) {
            return Status::invalid_state("mistral5: GPU Top-P sampling selected no token", __FILE__, __LINE__);
        }
        out_tokens[r] = best_id;
    }
    return Status::make_ok();
}

}  // namespace shelf::mistral5
