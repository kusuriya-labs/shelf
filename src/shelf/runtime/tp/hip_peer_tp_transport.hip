#include <shelf/runtime/tp/tp_transports.h>
#include <shelf/components/tp/p2p_protocol_contract.h>
#include <shelf/runtime/tp/tp_argmax.h>
#include <shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.h>
#include <shelf/runtime/stream_bridge.h>

#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/debug_ring.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/tp_combine.h>
#include <shelf/kernels/fused/qwen4_35b/megakernel.h>

#include "tp_transport_internal.h"

#include <hip/hip_bf16.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace shelf::runtime {

namespace {

constexpr std::size_t kProbeMaxBytes = 1u << 20;
constexpr std::size_t kProbeSizes[] = {8192u, 131072u, 1048576u};
constexpr int kProbeRounds = 4;
constexpr uint32_t kMaxGraphBarriers = 256u;
constexpr uint32_t kMaxGraphRanks = 4u;
constexpr uint32_t kGraphAbortOffset = kMaxGraphBarriers * kMaxGraphRanks;
constexpr uint32_t kHierSyncBaseOffset = kGraphAbortOffset + kMaxGraphRanks;
constexpr uint32_t kHierSyncTotalWords = kHierSyncBaseOffset + 6u * kMaxGraphRanks;

template <unsigned PeerCount>
struct PeerWriteOutputs {
    uint8_t* ptrs[PeerCount];
};

__global__ __launch_bounds__(32) void tp_graph_barrier_kernel(
    uint32_t* sync_slot, const uint32_t* aborted, uint32_t self_rank, uint32_t peer_mask) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    __threadfence_system();
    const uint32_t epoch = __hip_atomic_load(sync_slot + self_rank, __ATOMIC_RELAXED,
                                              __HIP_MEMORY_SCOPE_SYSTEM) + 1u;
    __hip_atomic_store(sync_slot + self_rank, epoch, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
    uint32_t rem = peer_mask & ~(1u << self_rank);
    while (rem != 0u) {
        const uint32_t p = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
        const uint32_t seen = __hip_atomic_load(sync_slot + p, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_SYSTEM);
        if (p2p_generation_reached(seen, epoch)) {
            rem &= ~(1u << p);
        } else {
            if (__hip_atomic_load(aborted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) return;
            __builtin_amdgcn_s_sleep(2);
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ __launch_bounds__(32) void tp_hier_wait_done_kernel(
    const uint32_t* done_slot, const uint32_t* aborted, uint32_t self_rank,
    uint32_t peer_mask, uint32_t expected_epoch) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    uint32_t rem = peer_mask & ~(1u << self_rank);
    while (rem != 0u) {
        const uint32_t p = static_cast<uint32_t>(__ffs(static_cast<int>(rem)) - 1);
        const uint32_t seen = __hip_atomic_load(done_slot + p, __ATOMIC_ACQUIRE,
                                                __HIP_MEMORY_SCOPE_SYSTEM);
        if (p2p_generation_reached(seen, expected_epoch)) {
            rem &= ~(1u << p);
        } else {
            if (__hip_atomic_load(aborted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM)) return;
            __builtin_amdgcn_s_sleep(2);
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ __launch_bounds__(32) void tp_hier_signal_done_kernel(
    uint32_t* done_slot, uint32_t self_rank, uint32_t epoch) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    __threadfence_system();
    __hip_atomic_store(done_slot + self_rank, epoch, __ATOMIC_RELEASE,
                       __HIP_MEMORY_SCOPE_SYSTEM);
}

template <unsigned PeerCount>
__global__ __launch_bounds__(256) void tp_broadcast_copy_peers_kernel(
    PeerWriteOutputs<PeerCount> dsts, const uint8_t* __restrict__ src, uint64_t bytes,
    bool aligned16, bool aligned4) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    uint64_t offset = 0u;
    if (aligned16 && bytes >= 16u) {
        const uint64_t vectors = bytes >> 4u;
        for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             v < vectors; v += stride) {
            const uint4 data = reinterpret_cast<const uint4*>(src)[v];
#pragma unroll
            for (unsigned p = 0u; p < PeerCount; ++p) {
                reinterpret_cast<uint4*>(dsts.ptrs[p])[v] = data;
            }
        }
        offset = vectors << 4u;
    } else if (aligned4 && bytes >= 4u) {
        const uint64_t words = bytes >> 2u;
        for (uint64_t w = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             w < words; w += stride) {
            const uint32_t data = reinterpret_cast<const uint32_t*>(src)[w];
#pragma unroll
            for (unsigned p = 0u; p < PeerCount; ++p) {
                reinterpret_cast<uint32_t*>(dsts.ptrs[p])[w] = data;
            }
        }
        offset = words << 2u;
    }
    for (uint64_t i = offset + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < bytes; i += stride) {
        const uint8_t val = src[i];
#pragma unroll
        for (unsigned p = 0u; p < PeerCount; ++p) {
            dsts.ptrs[p][i] = val;
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

Status launch_broadcast_copy_peers(const std::vector<void*>& dst_ptrs, const void* src,
                                   std::size_t bytes, hipStream_t stream) {
    if (bytes == 0u || dst_ptrs.empty()) return Status::make_ok();
    uintptr_t bits = reinterpret_cast<uintptr_t>(src);
    for (void* dst : dst_ptrs) bits |= reinterpret_cast<uintptr_t>(dst);
    const bool aligned16 = (bits & 15u) == 0u;
    const bool aligned4 = (bits & 3u) == 0u;
    const uint64_t work = aligned16 && bytes >= 16u
        ? (bytes + 15u) / 16u
        : (aligned4 && bytes >= 4u ? (bytes + 3u) / 4u : bytes);
    const uint64_t blocks = (work + 255u) / 256u;
    const uint32_t grid = static_cast<uint32_t>(blocks == 0u ? 1u : (blocks > 1024u ? 1024u : blocks));
    const auto* src_bytes = static_cast<const uint8_t*>(src);
    if (dst_ptrs.size() == 1u) {
        PeerWriteOutputs<1u> out{{static_cast<uint8_t*>(dst_ptrs[0])}};
        tp_broadcast_copy_peers_kernel<1u><<<grid, 256u, 0, stream>>>(
            out, src_bytes, bytes, aligned16, aligned4);
    } else if (dst_ptrs.size() == 2u) {
        PeerWriteOutputs<2u> out{{static_cast<uint8_t*>(dst_ptrs[0]),
                                  static_cast<uint8_t*>(dst_ptrs[1])}};
        tp_broadcast_copy_peers_kernel<2u><<<grid, 256u, 0, stream>>>(
            out, src_bytes, bytes, aligned16, aligned4);
    } else if (dst_ptrs.size() == 3u) {
        PeerWriteOutputs<3u> out{{static_cast<uint8_t*>(dst_ptrs[0]),
                                  static_cast<uint8_t*>(dst_ptrs[1]),
                                  static_cast<uint8_t*>(dst_ptrs[2])}};
        tp_broadcast_copy_peers_kernel<3u><<<grid, 256u, 0, stream>>>(
            out, src_bytes, bytes, aligned16, aligned4);
    } else {
        return Status::unsupported("broadcast copy supports 1..3 peers", __FILE__, __LINE__);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("tp broadcast copy launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

__global__ void tp_peer_probe_copy_kernel(uint32_t* dst, const uint32_t* src,
                                          uint64_t words) {
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < words;
         i += stride) {
        dst[i] = src[i];
    }
}

__device__ inline float tp_bf16_to_f32(uint16_t v) {
    return __uint_as_float(static_cast<uint32_t>(v) << 16);
}

__device__ inline uint16_t tp_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16);
}

template <class T>
struct ThreePeerInputs {
    const T* addresses[3];
    __device__ const T* operator[](uint32_t peer) const { return addresses[peer]; }
};

template <unsigned FixedPeers = 0u, class PeerList>
__global__ void tp_add_peers_bf16_kernel(const uint16_t* own, PeerList peers, uint32_t peer_count,
                                    uint16_t* out, uint64_t count, bool vectorized) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const auto convert = [](float value) {
        if constexpr (FixedPeers == 3u)
            return static_cast<uint16_t>(isnan(value) ? 0x7fc0u : __bfloat16_as_ushort(__float2bfloat16(value)));
        return tp_f32_to_bf16(value);
    };
    const uint32_t npeers = FixedPeers == 0u ? peer_count : FixedPeers;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t vectors = vectorized ? count >> 3u : 0u;
    for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        const uint4 own4 = reinterpret_cast<const uint4*>(own)[v];
        float acc[8];
        #pragma unroll
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint32_t word = (j & 4u) == 0u
                ? (j & 2u) == 0u ? own4.x : own4.y
                : (j & 2u) == 0u ? own4.z : own4.w;
            acc[j] = tp_bf16_to_f32(static_cast<uint16_t>(
                (word >> (16u * (j & 1u))) & 0xFFFFu));
        }
        for (uint32_t p = 0; p < npeers; ++p) {
            const uint4 peer4 = reinterpret_cast<const uint4*>(peers[p])[v];
            #pragma unroll
            for (uint32_t j = 0; j < 8u; ++j) {
                const uint32_t word = (j & 4u) == 0u
                    ? (j & 2u) == 0u ? peer4.x : peer4.y
                    : (j & 2u) == 0u ? peer4.z : peer4.w;
                acc[j] += tp_bf16_to_f32(static_cast<uint16_t>(
                    (word >> (16u * (j & 1u))) & 0xFFFFu));
            }
        }
        uint4 result;
        uint32_t* words = reinterpret_cast<uint32_t*>(&result);
        #pragma unroll
        for (uint32_t w = 0; w < 4u; ++w) {
            words[w] = static_cast<uint32_t>(convert(acc[2u * w])) |
                       (static_cast<uint32_t>(convert(acc[2u * w + 1u])) << 16u);
        }
        reinterpret_cast<uint4*>(out)[v] = result;
    }
    const uint64_t tail = vectors << 3u;
    for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        float value = tp_bf16_to_f32(own[i]);
        for (uint32_t p = 0; p < npeers; ++p)
            value += tp_bf16_to_f32(peers[p][i]);
        out[i] = convert(value);
    }
}

template <unsigned FixedPeers = 0u, class PeerList>
__global__ void tp_add_peers_f32_kernel(const float* own, PeerList peers, uint32_t peer_count,
                                    float* out, uint64_t count, bool vectorized) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint32_t npeers = FixedPeers == 0u ? peer_count : FixedPeers;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const uint64_t vectors = vectorized ? count >> 2u : 0u;
    for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        const uint4 own4 = reinterpret_cast<const uint4*>(own)[v];
        float acc[4] = {__uint_as_float(own4.x), __uint_as_float(own4.y),
                        __uint_as_float(own4.z), __uint_as_float(own4.w)};
        for (uint32_t p = 0; p < npeers; ++p) {
            const uint4 peer4 = reinterpret_cast<const uint4*>(peers[p])[v];
            acc[0] += __uint_as_float(peer4.x);
            acc[1] += __uint_as_float(peer4.y);
            acc[2] += __uint_as_float(peer4.z);
            acc[3] += __uint_as_float(peer4.w);
        }
        reinterpret_cast<uint4*>(out)[v] =
            make_uint4(__float_as_uint(acc[0]), __float_as_uint(acc[1]),
                       __float_as_uint(acc[2]), __float_as_uint(acc[3]));
    }
    const uint64_t tail = vectors << 2u;
    for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        float value = own[i];
        for (uint32_t p = 0; p < npeers; ++p) value += peers[p][i];
        out[i] = value;
    }
}

Status launch_add_four(const TpSumTarget& target, const std::array<void*, 4>& inputs,
                       std::size_t bytes, hipStream_t stream) {
    hipError_t err;
    if (target.dtype == ValueDType::F32) {
        err = launch_tp_sum_f32_4(static_cast<float*>(target.ptr),
            static_cast<const float*>(inputs[0]), static_cast<const float*>(inputs[1]),
            static_cast<const float*>(inputs[2]), static_cast<const float*>(inputs[3]),
            bytes / sizeof(float), stream);
    } else {
        err = launch_tp_sum_bf16_4(static_cast<uint16_t*>(target.ptr),
            static_cast<const uint16_t*>(inputs[0]), static_cast<const uint16_t*>(inputs[1]),
            static_cast<const uint16_t*>(inputs[2]), static_cast<const uint16_t*>(inputs[3]),
            bytes / sizeof(uint16_t), stream);
    }
    if (err != hipSuccess)
        return Status::hip_error("tp four-input reduce", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

__global__ void tp_copy_bf16_kernel(uint16_t* out, const uint16_t* in, uint64_t count,
                                    shelf::gpu::DebugRingDevice ring, uint32_t debug_rank,
                                    uint32_t debug_parity, uint32_t debug_rows,
                                    uint32_t debug_stride, uint32_t debug_features) {
    if (ring.slots != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        shelf::gpu::DebugRingRecord record{};
        record.kind = 1u;
        record.rank = debug_rank;
        record.stage = debug_parity;
        record.value0 = debug_rows;
        record.value1 = debug_stride;
        record.value2 = debug_features;
        record.data[0] = count;
        (void)shelf::gpu::shelf_debug_ring_push(ring, record);
    }
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const bool aligned = ((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(in)) & 15u) == 0u;
    const uint64_t vectors = aligned ? count >> 3u : 0u;
    for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        reinterpret_cast<uint4*>(out)[v] = reinterpret_cast<const uint4*>(in)[v];
    }
    const uint64_t tail = vectors << 3u;
    for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        out[i] = in[i];
    }
}

__global__ void tp_copy_f32_kernel(float* out, const float* in, uint64_t count,
                                   shelf::gpu::DebugRingDevice ring, uint32_t debug_rank,
                                   uint32_t debug_parity, uint32_t debug_rows,
                                   uint32_t debug_stride, uint32_t debug_features) {
    if (ring.slots != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        shelf::gpu::DebugRingRecord record{};
        record.kind = 1u;
        record.rank = debug_rank;
        record.stage = debug_parity;
        record.value0 = debug_rows;
        record.value1 = debug_stride;
        record.value2 = debug_features;
        record.data[0] = count;
        (void)shelf::gpu::shelf_debug_ring_push(ring, record);
    }
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    const bool aligned = ((reinterpret_cast<uintptr_t>(out) | reinterpret_cast<uintptr_t>(in)) & 15u) == 0u;
    const uint64_t vectors = aligned ? count >> 2u : 0u;
    for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        reinterpret_cast<uint4*>(out)[v] = reinterpret_cast<const uint4*>(in)[v];
    }
    const uint64_t tail = vectors << 2u;
    for (uint64_t i = tail + static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += stride) {
        out[i] = in[i];
    }
}

bool tp_debug_ring_enabled() {
    const char* env = std::getenv("SHELF_TP_DEBUG_RING");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

bool tp_reduce_legacy() {
    const char* env = std::getenv("SHELF_TP_REDUCE");
    return env != nullptr && std::strcmp(env, "legacy") == 0;
}

bool tp_oneshot_enabled() {
    const char* env = std::getenv("SHELF_TP_ONESHOT");
    return env == nullptr || env[0] == '\0' || env[0] != '0';
}

bool tp_peer_write_enabled() {
    const char* env = std::getenv("SHELF_TP_PEER_WRITE");
    return env == nullptr || env[0] == '\0' || env[0] != '0';
}

bool tp_debug_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_TP_DEBUG");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}


uint32_t tp_grid_for(uint64_t count) {
    const uint64_t blocks = (count + 255u) / 256u;
    if (blocks == 0) return 1;
    return static_cast<uint32_t>(blocks > 1024u ? 1024u : blocks);
}

Status launch_copy(void* dst, const void* src, const TpSumTarget& target,
                   std::size_t bytes, hipStream_t stream,
                   const shelf::gpu::DebugRingDevice& ring, uint32_t debug_rank,
                   uint32_t debug_parity) {
    const ValueDType dtype = target.dtype;
    const uint32_t debug_rows = static_cast<uint32_t>(target.rows);
    const uint32_t debug_stride = target.row_stride;
    const uint32_t debug_features = target.feature_count;
    if (dtype == ValueDType::F32) {
        const uint64_t count = bytes / sizeof(float);
        tp_copy_f32_kernel<<<tp_grid_for(count), 256, 0, stream>>>(
            static_cast<float*>(dst), static_cast<const float*>(src), count, ring,
            debug_rank, debug_parity, debug_rows, debug_stride, debug_features);
    } else {
        const uint64_t count = bytes / sizeof(uint16_t);
        tp_copy_bf16_kernel<<<tp_grid_for(count), 256, 0, stream>>>(
            static_cast<uint16_t*>(dst), static_cast<const uint16_t*>(src), count, ring,
            debug_rank, debug_parity, debug_rows, debug_stride, debug_features);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("tp copy kernel launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

Status launch_add(const TpSumTarget& target, const void* peers_device, uint32_t npeers,
                  uint32_t self_rank, std::size_t bytes, hipStream_t stream) {
    if (target.dtype == ValueDType::BF16 &&
        target.fusion == TpCombineFusion::ResidualAdd) {
        ::shelf::kernel::TpSumResidualArgs args;
        args.out = target.fusion_output;
        args.own = target.ptr;
        args.peers = static_cast<const void* const*>(peers_device);
        args.peer_count = npeers;
        args.self_rank = self_rank;
        args.residual = target.residual;
        args.rows = target.rows;
        args.features = target.feature_count;
        args.combine_stride = target.row_stride;
        args.residual_stride = target.residual_row_stride;
        args.output_stride = target.output_row_stride;
        const hipError_t err = ::shelf::kernel::launch_tp_sum_residual_bf16(args, stream);
        if (err != hipSuccess) {
            return Status::hip_error("tp fused residual launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    if (target.dtype == ValueDType::BF16 &&
        target.fusion == TpCombineFusion::HyperApply) {
        ::shelf::kernel::TpSumHyperApplyArgs args;
        args.out = target.fusion_output;
        args.own = target.ptr;
        args.peers = static_cast<const void* const*>(peers_device);
        args.peer_count = npeers;
        args.self_rank = self_rank;
        args.raw = target.residual;
        args.injection = target.injection;
        args.rows = target.rows;
        args.hidden = target.hidden;
        args.hc = target.hc;
        args.combine_stride = target.row_stride;
        args.raw_stride = target.residual_row_stride;
        args.injection_stride = target.injection_row_stride;
        args.output_stride = target.output_row_stride;
        const hipError_t err =
            ::shelf::kernel::launch_tp_sum_hyper_apply_bf16(args, stream);
        if (err != hipSuccess) {
            return Status::hip_error("tp fused hyper apply launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    if (target.dtype == ValueDType::BF16 &&
        target.fusion == TpCombineFusion::HyperApplyRmsNorm) {
        ::shelf::kernel::TpSumHyperApplyRmsNormArgs args;
        args.out = target.fusion_output;
        args.norm_out = target.norm_output;
        args.own = target.ptr;
        args.peers = static_cast<const void* const*>(peers_device);
        args.peer_count = npeers;
        args.self_rank = self_rank;
        args.raw = target.residual;
        args.injection = target.injection;
        args.norm_weight = target.norm_weight;
        args.rows = target.rows;
        args.hidden = target.hidden;
        args.hc = target.hc;
        args.combine_stride = target.row_stride;
        args.raw_stride = target.residual_row_stride;
        args.injection_stride = target.injection_row_stride;
        args.output_stride = target.output_row_stride;
        args.norm_output_stride = target.norm_output_row_stride;
        args.eps = target.norm_eps;
        const hipError_t err =
            ::shelf::kernel::launch_tp_sum_hyper_apply_rmsnorm_bf16(args, stream);
        if (err != hipSuccess) {
            return Status::hip_error("tp fused hyper apply rmsnorm launch",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    if (target.dtype == ValueDType::F32) {
        const uint64_t count = bytes / sizeof(float);
        tp_add_peers_f32_kernel<<<tp_grid_for(count), 256, 0, stream>>>(
            static_cast<const float*>(target.ptr),
            reinterpret_cast<const float* const*>(peers_device), npeers,
            static_cast<float*>(target.ptr), count, (reinterpret_cast<uintptr_t>(target.ptr) & 15u) == 0u);
    } else {
        const uint64_t count = bytes / sizeof(uint16_t);
        tp_add_peers_bf16_kernel<<<tp_grid_for(count), 256, 0, stream>>>(
            static_cast<const uint16_t*>(target.ptr),
            reinterpret_cast<const uint16_t* const*>(peers_device), npeers,
            static_cast<uint16_t*>(target.ptr), count, (reinterpret_cast<uintptr_t>(target.ptr) & 15u) == 0u);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("tp add kernel launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

__global__ __launch_bounds__(256u) void tp_hier_scatter3_u4_kernel(
    const uint4* __restrict__ src0, uint4* __restrict__ dst0, uint64_t n0,
    const uint4* __restrict__ src1, uint4* __restrict__ dst1, uint64_t n1,
    const uint4* __restrict__ src2, uint4* __restrict__ dst2, uint64_t n2) {
    const uint64_t n01 = n0 + n1;
    const uint64_t total = n01 + n2;
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < total; v += stride) {
        if (v < n0) {
            dst0[v] = src0[v];
        } else if (v < n01) {
            const uint64_t u = v - n0;
            dst1[u] = src1[u];
        } else {
            const uint64_t u = v - n01;
            dst2[u] = src2[u];
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

struct TpRankVectors {
    const uint4* rank[4];
};

template <bool KeepF32>
__global__ __launch_bounds__(256u) void tp_hier_sum_quarter_bcast3_kernel(
    TpRankVectors src, uint4* dst_local, uint4* dst_intra, uint4* dst_cross,
    uint64_t vectors) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        float sum[8]{};
#pragma unroll
        for (uint32_t r = 0; r < 4; ++r) {
            const uint4 chunk = src.rank[r][v];
            const uint32_t words[4]{chunk.x, chunk.y, chunk.z, chunk.w};
#pragma unroll
            for (uint32_t w = 0; w < 4; ++w) {
                const float lo = tp_bf16_to_f32(static_cast<uint16_t>(words[w]));
                const float hi = tp_bf16_to_f32(static_cast<uint16_t>(words[w] >> 16u));
                sum[2u * w] = r ? sum[2u * w] + lo : lo;
                sum[2u * w + 1u] = r ? sum[2u * w + 1u] + hi : hi;
            }
        }
        if constexpr (KeepF32) {
#pragma unroll
            for (uint32_t half = 0; half < 2; ++half) {
                const float* f = sum + 4u * half;
                const uint4 result = make_uint4(__float_as_uint(f[0]), __float_as_uint(f[1]),
                                                __float_as_uint(f[2]), __float_as_uint(f[3]));
                const uint64_t out_idx = 2u * v + half;
                dst_local[out_idx] = result;
                dst_intra[out_idx] = result;
                dst_cross[out_idx] = result;
            }
        } else {
            uint4 packed;
            auto* words = reinterpret_cast<uint32_t*>(&packed);
#pragma unroll
            for (uint32_t w = 0; w < 4; ++w) {
                words[w] = tp_f32_to_bf16(sum[2u * w]) |
                    (static_cast<uint32_t>(tp_f32_to_bf16(sum[2u * w + 1u])) << 16u);
            }
            dst_local[v] = packed;
            dst_intra[v] = packed;
            dst_cross[v] = packed;
        }
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

__global__ __launch_bounds__(256u) void tp_hier_copy_u4_kernel(
    const uint4* __restrict__ src, uint4* __restrict__ dst, uint64_t vectors) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < vectors; v += stride) {
        dst[v] = src[v];
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

struct TpQuadU4Inputs {
    const uint4* src[4];
    uint64_t vec_bounds[5];
};

__global__ __launch_bounds__(256u) void tp_hier_gather4_u4_kernel(
    TpQuadU4Inputs in, uint4* __restrict__ dst) {
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t total = in.vec_bounds[4];
    const uint64_t stride = static_cast<uint64_t>(blockDim.x) * gridDim.x;
    for (uint64_t v = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         v < total; v += stride) {
        uint32_t q = 0u;
        if (v >= in.vec_bounds[2]) {
            q = v >= in.vec_bounds[3] ? 3u : 2u;
        } else if (v >= in.vec_bounds[1]) {
            q = 1u;
        }
        dst[v] = in.src[q][v - in.vec_bounds[q]];
    }
}

bool tp_hier_target_views_disjoint(const TpSumTarget& t) noexcept {
    if (t.fusion == TpCombineFusion::None) return true;
    auto overlaps = [&](const void* p, uint64_t rows, uint32_t stride) {
        return !tp_bf16_views_disjoint(t.ptr, t.rows, t.row_stride, p, rows, stride);
    };
    return !overlaps(t.residual, t.rows, t.residual_row_stride) &&
           !overlaps(t.fusion_output, t.rows, t.output_row_stride) &&
           !overlaps(t.injection, t.rows, t.injection_row_stride) &&
           !overlaps(t.norm_output, t.rows, t.norm_output_row_stride) &&
           !overlaps(t.norm_weight, t.hc, t.hidden);
}

bool tp_hier_enabled() {
    static const bool enabled = [] {
        const char* env = std::getenv("SHELF_TP_HIER");
        return env == nullptr || env[0] == '\0' || env[0] != '0';
    }();
    return enabled;
}

bool tp_prefill_ti8_enabled() {
    const char* env = std::getenv("SHELF_TP_PREFILL_TI8");
    return env == nullptr || env[0] == '\0' || env[0] != '0';
}

std::size_t tp_hier_min_bytes() {
    static const std::size_t min_bytes = [] {
        const char* env = std::getenv("SHELF_TP_HIER_MIN_BYTES");
        if (env != nullptr && env[0] != '\0') {
            return static_cast<std::size_t>(std::strtoull(env, nullptr, 10));
        }
        return static_cast<std::size_t>(262144u);
    }();
    return min_bytes;
}

std::size_t pcie_common_prefix_depth(const std::string& a, const std::string& b) noexcept {
    if (a.empty() || b.empty()) return 0u;
    const std::size_t lim = std::min(a.size(), b.size());
    std::size_t depth = 0u;
    std::size_t i = 0u;
    while (i < lim && a[i] == b[i]) {
        if (a[i] == '/') ++depth;
        ++i;
    }
    return depth;
}

TpSwitchTopology4 detect_pcie_switch_topology_4(const std::vector<int>& devices) {
    if (devices.size() != 4u) return TpSwitchTopology4{};
    std::array<std::string, 4> paths{};
    for (std::size_t r = 0u; r < 4u; ++r) {
        char bdf[64]{};
        if (hipDeviceGetPCIBusId(bdf, static_cast<int>(sizeof(bdf)), devices[r]) != hipSuccess) {
            continue;
        }
        std::string lower(bdf);
        for (char& ch : lower) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        const std::string sysfs = "/sys/bus/pci/devices/" + lower;
        char resolved[PATH_MAX]{};
        if (realpath(sysfs.c_str(), resolved) != nullptr) {
            paths[r] = resolved;
        }
    }
    return resolve_pcie_switch_topology_4(paths);
}

}

TpSwitchTopology4 resolve_pcie_switch_topology_4(
    const std::array<std::string, 4>& sysfs_paths) noexcept {
    const std::array<std::array<uint8_t, 4>, 3> matchings{{
        {{0u, 1u, 2u, 3u}},
        {{0u, 2u, 1u, 3u}},
        {{0u, 3u, 1u, 2u}},
    }};
    std::size_t best_idx = 0u;
    std::size_t best_score = 0u;
    for (std::size_t m = 0u; m < 3u; ++m) {
        const auto& p = matchings[m];
        const std::size_t score =
            pcie_common_prefix_depth(sysfs_paths[p[0]], sysfs_paths[p[1]]) +
            pcie_common_prefix_depth(sysfs_paths[p[2]], sysfs_paths[p[3]]);
        if (score > best_score) {
            best_score = score;
            best_idx = m;
        }
    }
    const auto& chosen = matchings[best_idx];
    const uint8_t p0 = chosen[0];
    const uint8_t p1 = chosen[1];
    const uint8_t q0 = chosen[2];
    const uint8_t q1 = chosen[3];
    TpSwitchTopology4 topo{};
    const auto depth = [&](uint8_t a, uint8_t b) {
        return pcie_common_prefix_depth(sysfs_paths[a], sysfs_paths[b]);
    };
    const auto across = std::max({depth(p0, q0), depth(p0, q1), depth(p1, q0), depth(p1, q1)});
    topo.symmetric = depth(p0, p1) == depth(q0, q1) && depth(p0, p1) > across &&
                     sysfs_paths[p0] != sysfs_paths[p1] && sysfs_paths[q0] != sysfs_paths[q1];
    topo.intra[p0] = p1;
    topo.intra[p1] = p0;
    topo.intra[q0] = q1;
    topo.intra[q1] = q0;
    topo.cross[p0] = q0;
    topo.cross[q0] = p0;
    topo.cross[p1] = q1;
    topo.cross[q1] = p1;
    topo.diag[p0] = q1;
    topo.diag[q1] = p0;
    topo.diag[p1] = q0;
    topo.diag[q0] = p1;
    topo.half_owner[p0] = 0u;
    topo.half_owner[q0] = 0u;
    topo.half_owner[p1] = 1u;
    topo.half_owner[q1] = 1u;
    topo.quarter_owner[p0] = 0u;
    topo.quarter_owner[q0] = 1u;
    topo.quarter_owner[p1] = 2u;
    topo.quarter_owner[q1] = 3u;
    return topo;
}

hipError_t launch_tp_sum_bf16_4(uint16_t* dst, const uint16_t* s0, const uint16_t* s1,
                                const uint16_t* s2, const uint16_t* s3, std::size_t count,
                                hipStream_t stream) {
    if (count == 0u) return hipSuccess;
    if (dst == nullptr || s0 == nullptr || s1 == nullptr || s2 == nullptr || s3 == nullptr)
        return hipErrorInvalidValue;
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(s0) |
        reinterpret_cast<uintptr_t>(s1) | reinterpret_cast<uintptr_t>(s2) | reinterpret_cast<uintptr_t>(s3);
    const ThreePeerInputs<uint16_t> peers{{s1, s2, s3}};
    const bool aligned = (addresses & 15u) == 0u;
    const auto workers = aligned ? (count + 7u) / 8u : count;
    tp_add_peers_bf16_kernel<3u><<<tp_grid_for(workers), 256, 0, stream>>>(s0, peers, 3u, dst, count,
                                                                    aligned);
    return hipGetLastError();
}

hipError_t launch_tp_sum_f32_4(float* dst, const float* s0, const float* s1, const float* s2,
                               const float* s3, std::size_t count, hipStream_t stream) {
    if (count == 0u) return hipSuccess;
    if (dst == nullptr || s0 == nullptr || s1 == nullptr || s2 == nullptr || s3 == nullptr)
        return hipErrorInvalidValue;
    const uintptr_t addresses = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(s0) |
        reinterpret_cast<uintptr_t>(s1) | reinterpret_cast<uintptr_t>(s2) | reinterpret_cast<uintptr_t>(s3);
    const ThreePeerInputs<float> peers{{s1, s2, s3}};
    const bool aligned = (addresses & 15u) == 0u;
    const auto workers = aligned ? (count + 3u) / 4u : count;
    tp_add_peers_f32_kernel<3u><<<tp_grid_for(workers), 256, 0, stream>>>(s0, peers, 3u, dst, count,
                                                                    aligned);
    return hipGetLastError();
}

hipError_t launch_tp_peer_probe_copy(void* dst, const void* src, std::size_t bytes,
                                     hipStream_t stream) {
    if (bytes == 0u) return hipSuccess;
    if (!dst || !src || (bytes % sizeof(uint32_t)) != 0u ||
        ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) != 0u)
        return hipErrorInvalidValue;
    const std::size_t words = bytes / sizeof(uint32_t);
    const uint32_t threads = 256u;
    const uint32_t blocks = static_cast<uint32_t>((words + threads - 1u) / threads);
    tp_peer_probe_copy_kernel<<<blocks, threads, 0, stream>>>(
        static_cast<uint32_t*>(dst), static_cast<const uint32_t*>(src), words);
    return hipGetLastError();
}

HipPeerTpTransport::HipPeerTpTransport(std::vector<int> devices,
                                       TpCombineBackend backend)
    : devices_(std::move(devices)), backend_(backend) {}

HipPeerTpTransport::~HipPeerTpTransport() {
    (void)shutdown();
}

Status HipPeerTpTransport::shutdown() {
    if (devices_.empty()) return Status::make_ok();
    Status first = Status::make_ok();
    auto record = [&](hipError_t err, const char* operation) {
        if (err != hipSuccess && first.ok())
            first = Status::hip_error(operation, hipGetErrorString(err), __FILE__, __LINE__);
    };
    report_debug_rings();
    debug_rings_.clear();
    for (std::size_t r = 0; r < devices_.size(); ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) {
            if (first.ok()) first = scope.status();
            continue;
        }
        if (r < inbox_.size())
            for (auto& direction : inbox_[r])
                for (void* slot : direction) if (slot) record(hipFree(slot), "tp inbox release");
        if (r < inbox_ptrs_dev_.size())
            for (void* ptrs : inbox_ptrs_dev_[r]) if (ptrs) record(hipFree(ptrs), "tp pointer release");
        for (const auto* events : {&sent_, &consumed_}) {
            if (r >= events->size()) continue;
            for (const auto& direction : (*events)[r])
                for (auto event : direction) if (event) record(hipEventDestroy(event), "tp event release");
        }
        if (r < probe_buffers_.size() && probe_buffers_[r]) record(hipFree(probe_buffers_[r]), "tp probe release");
        if (r < probe_streams_.size() && probe_streams_[r]) record(hipStreamDestroy(probe_streams_[r]), "tp probe stream release");
        if (r < probe_ready_.size() && probe_ready_[r]) record(hipEventDestroy(probe_ready_[r]), "tp probe event release");
        if (r < lm_recv_.size() && lm_recv_[r]) record(hipFree(lm_recv_[r]), "argmax buffer release");
        if (r < lm_sent_.size() && lm_sent_[r]) record(hipEventDestroy(lm_sent_[r]), "argmax send event release");
        if (r < lm_done_.size() && lm_done_[r]) record(hipEventDestroy(lm_done_[r]), "argmax receive event release");
        if (r < 2u && fg_inbox_[r]) {
            record(hipFree(fg_inbox_[r]), "tp fg inbox release");
            fg_inbox_[r] = nullptr;
        }
        if (r < 2u && fg_flags_[r]) {
            record(hipFree(fg_flags_[r]), "tp fg flags release");
            fg_flags_[r] = nullptr;
        }
        if (r < 2u && fg_mcu_aux_[r]) {
            record(hipFree(fg_mcu_aux_[r]), "tp fg mcu aux release");
            fg_mcu_aux_[r] = nullptr;
        }
        if (r < 4u && fg4_inbox_[r]) {
            record(hipFree(fg4_inbox_[r]), "tp fg4 inbox release");
            fg4_inbox_[r] = nullptr;
        }
        if (r < 4u && fg4_flags_[r]) {
            record(hipFree(fg4_flags_[r]), "tp fg4 flags release");
            fg4_flags_[r] = nullptr;
        }
        if (r < 4u && fg4_seq_[r]) {
            record(hipFree(fg4_seq_[r]), "tp fg4 seq release");
            fg4_seq_[r] = nullptr;
        }
        if (r < 4u && ti8_flags_[r]) {
            record(hipFree(ti8_flags_[r]), "tp ti8 flags release");
            ti8_flags_[r] = nullptr;
        }
        if (r < 4u && ti8_done_counter_[r]) {
            record(hipFree(ti8_done_counter_[r]), "tp ti8 done counter release");
            ti8_done_counter_[r] = nullptr;
        }
    }
    if (graph_sync_host_ != nullptr) {
        record(hipHostFree(graph_sync_host_), "tp graph sync release");
        graph_sync_host_ = nullptr;
    }
    graph_sync_dev_.clear();
    for (const auto& retired : retired_inbox_) {
        auto scope = shelf::gpu::ScopedDevice::create(retired.first);
        if (scope.ok()) record(hipFree(retired.second), "retired tp inbox release");
        else if (first.ok()) first = scope.status();
    }
    for (void* p : link_staging_) if (p) record(hipHostFree(p), "tp staging release");
    for (void* p : lm_host_) if (p) record(hipHostFree(p), "argmax staging release");
    devices_.clear();
    verified_ = false;
    return first;
}

Result<std::unique_ptr<HipPeerTpTransport>> HipPeerTpTransport::create(
    const std::vector<int>& devices, TpCombineBackend backend) {
    const std::size_t rank_count = devices.size();
    TpPeerLinkMap links(rank_count, std::vector<uint8_t>(rank_count, 1u));
    for (std::size_t r = 0; r < rank_count; ++r) links[r][r] = 0u;
    return create(devices, backend, links);
}

Result<std::unique_ptr<HipPeerTpTransport>> HipPeerTpTransport::create(
    const std::vector<int>& devices, TpCombineBackend backend,
    const TpPeerLinkMap& links) {
    if (devices.size() < 2) {
        return Status::invalid_argument("hip peer transport requires at least 2 devices",
                                        __FILE__, __LINE__);
    }
    if (links.size() != devices.size()) {
        return Status::invalid_argument("tp peer link map rank count mismatch", __FILE__,
                                         __LINE__);
    }
    for (const auto& row : links) {
        if (row.size() != devices.size()) {
            return Status::invalid_argument("tp peer link map row count mismatch", __FILE__,
                                             __LINE__);
        }
    }
    auto transport = std::unique_ptr<HipPeerTpTransport>(
        new HipPeerTpTransport(devices, backend));
    transport->peer_link_ = links;
    Status enable_status = transport->enable_peer_access();
    if (!enable_status.ok()) return enable_status;

    const std::size_t rank_count = devices.size();
    transport->sent_.assign(
        rank_count,
        std::vector<std::array<hipEvent_t, 2>>(rank_count, {nullptr, nullptr}));
    transport->consumed_.assign(
        rank_count,
        std::vector<std::array<hipEvent_t, 2>>(rank_count, {nullptr, nullptr}));
    transport->consumed_recorded_.assign(
        rank_count,
        std::vector<std::array<char, 2>>(rank_count, {0, 0}));
    transport->inbox_.assign(rank_count, {});
    transport->inbox_ptrs_dev_.assign(rank_count, {});
    for (std::size_t r = 0; r < rank_count; ++r) {
        transport->inbox_[r].assign(rank_count, {nullptr, nullptr});
        transport->inbox_ptrs_dev_[r] = {nullptr, nullptr};
    }
    transport->barrier_seq_.assign(rank_count, 0);
    transport->probe_buffers_.assign(rank_count, nullptr);
    transport->probe_streams_.assign(rank_count, nullptr);
    transport->probe_ready_.assign(rank_count, nullptr);
    if (rank_count == 4u) {
        transport->hier_topo_ = detect_pcie_switch_topology_4(devices);
    }

    for (std::size_t r = 0; r < rank_count; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices[r]);
        if (!scope.ok()) return scope.status();
        for (std::size_t q = 0; q < rank_count; ++q) {
            if (q == r) continue;
            unsigned event_flags = hipEventDisableTiming;
            if (transport->stream_signal_ready() || !tp_reduce_legacy()) event_flags |= hipEventReleaseToSystem;
            for (int p = 0; p < 2; ++p) {
                if (const auto err = hipEventCreateWithFlags(&transport->sent_[r][q][p], event_flags); err != hipSuccess) {
                    return Status::hip_error("hipEventCreate tp send",
                                             hipGetErrorString(err), __FILE__,
                                             __LINE__);
                }
                if (const auto err = hipEventCreateWithFlags(&transport->consumed_[r][q][p], event_flags); err != hipSuccess) {
                    return Status::hip_error("hipEventCreate tp consumed",
                                             hipGetErrorString(err), __FILE__,
                                             __LINE__);
                }
            }
        }
        if (hipMalloc(&transport->probe_buffers_[r], kProbeMaxBytes) != hipSuccess) {
            return Status::hip_error("hipMalloc tp probe", hipGetErrorString(hipGetLastError()),
                                     __FILE__, __LINE__);
        }
        if (hipStreamCreate(&transport->probe_streams_[r]) != hipSuccess) {
            return Status::hip_error("hipStreamCreate tp probe",
                                     hipGetErrorString(hipGetLastError()), __FILE__,
                                     __LINE__);
        }
        if (const auto err = hipEventCreateWithFlags(&transport->probe_ready_[r],
                                    hipEventDisableTiming); err != hipSuccess) {
            return Status::hip_error("hipEventCreate tp probe",
                                     hipGetErrorString(err), __FILE__,
                                     __LINE__);
        }
    }
    if (tp_debug_ring_enabled()) {
        std::size_t slots = 4096;
        if (const char* slots_env = std::getenv("SHELF_TP_DEBUG_RING_SLOTS")) {
            const unsigned long requested = std::strtoul(slots_env, nullptr, 10);
            if (requested >= 2ul) {
                slots = 1;
                while (slots < requested) slots <<= 1u;
            }
        }
        transport->debug_rings_.resize(rank_count);
        for (std::size_t r = 0; r < rank_count; ++r) {
            auto ring = shelf::gpu::DebugRing::create(devices[r], slots);
            if (!ring.ok()) return ring.status();
            transport->debug_rings_[r] = ring.release();
        }
    }
    return transport;
}

Status HipPeerTpTransport::enable_peer_access() {
    if (peer_access_enabled_) return Status::make_ok();
    for (std::size_t i = 0; i < devices_.size(); ++i) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[i]);
        if (!scope.ok()) return scope.status();
        for (std::size_t j = 0; j < devices_.size(); ++j) {
            if (i == j || peer_link_[i][j] == 0u) continue;
            const hipError_t e = hipDeviceEnablePeerAccess(devices_[j], 0);
            if (e != hipSuccess && e != hipErrorPeerAccessAlreadyEnabled) {
                peer_link_[i][j] = 0u;
                shelf::gpu::discard_cleanup_result(hipGetLastError());
                continue;
            }
            shelf::gpu::discard_cleanup_result(hipGetLastError());
        }
    }
    peer_access_enabled_ = true;
    return Status::make_ok();
}

Status HipPeerTpTransport::ensure_link_staging(std::size_t bytes, std::size_t rank_count) {
    if (link_staging_bytes_ >= bytes && link_staging_.size() == 2u * rank_count * rank_count)
        return Status::make_ok();
    link_staging_bytes_ = 0u;
    for (std::size_t slot = 0; slot < link_staging_.size(); ++slot) {
        if (!link_staging_[slot]) continue;
        const auto dst = slot / 2u % rank_count;
        const auto src = slot / 2u / rank_count;
        const auto parity = slot % 2u;
        auto scope = shelf::gpu::ScopedDevice::create(devices_[dst]);
        if (!scope.ok()) return scope.status();
        if (consumed_recorded_[dst][src][parity]) {
            const auto err = hipEventSynchronize(consumed_[dst][src][parity]);
            if (err != hipSuccess) return Status::hip_error("tp staging drain", hipGetErrorString(err), __FILE__, __LINE__);
        }
        const auto err = hipHostFree(link_staging_[slot]);
        if (err != hipSuccess) return Status::hip_error("tp staging release", hipGetErrorString(err), __FILE__, __LINE__);
        link_staging_[slot] = nullptr;
    }
    link_staging_.assign(2u * rank_count * rank_count, nullptr);
    for (std::size_t r = 0; r < link_staging_.size(); ++r) {
        const auto src = r / 2u / rank_count;
        const auto dst = r / 2u % rank_count;
        if (src == dst || peer_link_[src][dst]) continue;
        void* buffer = nullptr;
        const hipError_t e = hipHostMalloc(&buffer, bytes, hipHostMallocPortable);
        if (e != hipSuccess) {
            return Status::hip_error("hipHostMalloc tp link staging", hipGetErrorString(e),
                                      __FILE__, __LINE__);
        }
        link_staging_[r] = buffer;
    }
    link_staging_bytes_ = bytes;
    return Status::make_ok();
}

Status HipPeerTpTransport::ensure_buffers(std::size_t bytes, std::size_t rank_count) {
    if (inbox_bytes_.load(std::memory_order_relaxed) >= bytes && inbox_.size() == rank_count)
        return Status::make_ok();
    if (tp_debug_enabled())
        std::fprintf(stderr, "ENSURE_GROW bytes=%zu was=%zu\n", bytes,
                     inbox_bytes_.load(std::memory_order_relaxed));
    inbox_bytes_.store(0u, std::memory_order_relaxed);
    const std::size_t peer_count = rank_count - 1;
    for (std::size_t r = 0; r < rank_count; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        for (std::size_t q = 0; q < rank_count; ++q) {
            if (q == r) continue;
            for (void*& slot : inbox_[r][q]) {
                if (slot != nullptr) {
                    retired_inbox_.emplace_back(devices_[r], slot);
                    slot = nullptr;
                }
                if (hipMalloc(&slot, bytes) != hipSuccess) {
                    return Status::hip_error("hipMalloc tp inbox",
                                             hipGetErrorString(hipGetLastError()), __FILE__,
                                             __LINE__);
                }
            }
        }
        for (void*& ptrs : inbox_ptrs_dev_[r]) {
            if (ptrs != nullptr) {
                retired_inbox_.emplace_back(devices_[r], ptrs);
                ptrs = nullptr;
            }
            if (hipMalloc(&ptrs, peer_count * sizeof(void*)) != hipSuccess) {
                return Status::hip_error("hipMalloc tp inbox pointers",
                                         hipGetErrorString(hipGetLastError()), __FILE__,
                                         __LINE__);
            }
        }
        std::vector<void*> host_ptrs(peer_count, nullptr);
        for (std::size_t parity = 0; parity < 2; ++parity) {
            std::size_t index = 0;
            for (std::size_t q = 0; q < rank_count; ++q) {
                if (q == r) continue;
                host_ptrs[index++] = inbox_[r][q][parity];
            }
            if (hipMemcpy(inbox_ptrs_dev_[r][parity], host_ptrs.data(),
                          peer_count * sizeof(void*), hipMemcpyHostToDevice) != hipSuccess) {
                return Status::hip_error("hipMemcpy tp inbox pointers",
                                         hipGetErrorString(hipGetLastError()), __FILE__,
                                         __LINE__);
            }
        }
    }
    inbox_bytes_.store(bytes, std::memory_order_release);
    buffer_generation_.fetch_add(1u, std::memory_order_relaxed);
    return Status::make_ok();
}

shelf::gpu::DebugRingDevice HipPeerTpTransport::debug_ring_view(std::size_t rank) const noexcept {
    if (!verified_ || rank >= debug_rings_.size() || debug_rings_[rank] == nullptr)
        return shelf::gpu::DebugRingDevice{};
    return debug_rings_[rank]->device_view();
}

void HipPeerTpTransport::report_debug_rings() noexcept {
    for (std::size_t r = 0; r < debug_rings_.size(); ++r) {
        shelf::gpu::DebugRing* ring = debug_rings_[r].get();
        if (ring == nullptr) continue;
        shelf::gpu::DebugRingRecord record{};
        std::size_t total = 0;
        std::size_t parity[2] = {0, 0};
        std::size_t kinds[4] = {0, 0, 0, 0};
        std::size_t shape_changes = 0;
        uint64_t first = 0;
        uint64_t last = 0;
        uint32_t rows = 0;
        uint32_t stride = 0;
        uint32_t features = 0;
        while (ring->try_pop(record)) {
            if (total == 0) {
                first = record.sequence;
                rows = record.value0;
                stride = record.value1;
                features = record.value2;
            } else if (record.value0 != rows || record.value1 != stride ||
                       record.value2 != features) {
                ++shape_changes;
            }
            if (record.stage < 2u) ++parity[record.stage];
            if (record.kind < 4u) ++kinds[record.kind];
            last = record.sequence;
            ++total;
        }
        std::fprintf(stderr,
                     "[tp-debug-ring] rank=%zu records=%zu lost=%llu seq=%llu..%llu "
                     "parity0=%zu parity1=%zu copy=%zu rows=%u stride=%u "
                     "features=%u shapes=%zu\n",
                     r, total, static_cast<unsigned long long>(ring->lost()),
                     static_cast<unsigned long long>(first),
                     static_cast<unsigned long long>(last), parity[0], parity[1],
                     kinds[1], rows, stride, features, shape_changes);
    }
}

Status HipPeerTpTransport::drain_consumed_for_rank(std::size_t r, std::size_t parity,
                                                   hipStream_t stream) {
    const std::size_t rank_count = devices_.size();
    for (std::size_t q = 0u; q < rank_count; ++q) {
        if (q == r || consumed_recorded_[q][r][parity] == 0) continue;
        if (const auto err = hipStreamWaitEvent(stream, consumed_[q][r][parity], 0);
            err != hipSuccess) {
            return Status::hip_error("hipStreamWaitEvent tp hier consumed",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        consumed_recorded_[q][r][parity] = 0;
    }
    bool any_left = false;
    for (std::size_t q = 0u; q < rank_count && !any_left; ++q) {
        for (std::size_t p = 0u; p < rank_count; ++p) {
            if (q != p && consumed_recorded_[q][p][parity] != 0) {
                any_left = true;
                break;
            }
        }
    }
    if (!any_left) {
        has_pending_consumed_[parity].store(false, std::memory_order_release);
    }
    return Status::make_ok();
}

Status HipPeerTpTransport::wait_hier_done_for_rank(std::size_t r, std::size_t parity,
                                                   hipStream_t stream, uint32_t peer_mask) {
    if (r >= 4u || hier_parity_active_[r][parity] == 0u) return Status::make_ok();
    if (graph_sync_host_ == nullptr || r >= graph_sync_dev_.size() || graph_sync_dev_[r] == nullptr) {
        return Status::make_ok();
    }
    uint32_t* done_slot =
        graph_sync_dev_[r] + kHierSyncBaseOffset + (4u + static_cast<uint32_t>(parity)) * kMaxGraphRanks;
    const uint32_t* aborted = graph_sync_dev_[r] + kGraphAbortOffset;
    tp_hier_wait_done_kernel<<<1u, 32u, 0, stream>>>(
        done_slot, aborted, static_cast<uint32_t>(r), peer_mask, hier_parity_epoch_[r][parity]);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("tp hier wait done launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status HipPeerTpTransport::launch_hier_sum_4_rank(std::size_t r, std::size_t parity,
                                                  const TpSumTarget& target,
                                                  void* intra_peer_target_ptr, std::size_t bytes,
                                                  hipStream_t stream, bool use_gpu_sync) {
    const uint64_t rows = target.rows;
    const uint32_t row_stride = target.row_stride;
    const uint64_t r_bounds[5] = {
        0u, rows / 4u, rows / 2u, rows - (rows / 4u + (rows % 4u != 0u)), rows
    };
    const auto& topo = hier_topo_;
    const std::size_t inbox_cap = inbox_bytes_.load(std::memory_order_acquire);
    const uint64_t max_q_rows = std::max({
        r_bounds[1] - r_bounds[0],
        r_bounds[2] - r_bounds[1],
        r_bounds[3] - r_bounds[2],
        r_bounds[4] - r_bounds[3]
    });
    const bool keep_f32 = target.fusion != TpCombineFusion::None;
    const uint64_t max_q_bf16_bytes = max_q_rows * static_cast<uint64_t>(row_stride) * sizeof(uint16_t);
    const uint64_t max_q_out_bytes =
        max_q_rows * static_cast<uint64_t>(row_stride) * (keep_f32 ? sizeof(float) : sizeof(uint16_t));
    if (bytes > inbox_cap || max_q_out_bytes > inbox_cap) {
        return Status::unsupported("tp hier inbox capacity too small", __FILE__, __LINE__);
    }
    const std::size_t tail_off = (inbox_cap - static_cast<std::size_t>(max_q_out_bytes)) & ~std::size_t{15u};
    if (max_q_bf16_bytes > tail_off) {
        return Status::unsupported("tp hier inbox layout overlap", __FILE__, __LINE__);
    }
    const bool stage3_in_inbox = max_q_out_bytes <= tail_off;
    if (!stage3_in_inbox && intra_peer_target_ptr == nullptr) {
        return Status::unsupported("tp hier stage3 requires peer target", __FILE__, __LINE__);
    }
    if (!use_gpu_sync || graph_sync_host_ == nullptr || graph_sync_dev_.size() != 4u ||
        graph_sync_dev_[r] == nullptr) {
        return Status::unsupported("tp hier gpu sync unavailable", __FILE__, __LINE__);
    }

    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();

    Status wst = wait_hier_done_for_rank(r, parity, stream, 0xFu);
    if (!wst.ok()) return wst;

    const std::size_t intra = topo.intra[r];
    const std::size_t cross = topo.cross[r];
    const std::size_t diag = topo.diag[r];
    const uint32_t q_me = topo.quarter_owner[r];
    const uint32_t q_in = topo.quarter_owner[intra];
    const uint32_t q_cr = topo.quarter_owner[cross];
    const uint32_t q_dg = topo.quarter_owner[diag];

    const auto* own_bf16 = static_cast<const uint16_t*>(target.ptr);
    const uint64_t n_in = ((r_bounds[q_in + 1u] - r_bounds[q_in]) * row_stride) >> 3u;
    const uint64_t n_cr = ((r_bounds[q_cr + 1u] - r_bounds[q_cr]) * row_stride) >> 3u;
    const uint64_t n_dg = ((r_bounds[q_dg + 1u] - r_bounds[q_dg]) * row_stride) >> 3u;
    tp_hier_scatter3_u4_kernel<<<tp_grid_for(n_in + n_cr + n_dg), 256u, 0, stream>>>(
        reinterpret_cast<const uint4*>(own_bf16 + r_bounds[q_in] * row_stride),
        static_cast<uint4*>(inbox_[intra][r][parity]), n_in,
        reinterpret_cast<const uint4*>(own_bf16 + r_bounds[q_cr] * row_stride),
        static_cast<uint4*>(inbox_[cross][r][parity]), n_cr,
        reinterpret_cast<const uint4*>(own_bf16 + r_bounds[q_dg] * row_stride),
        static_cast<uint4*>(inbox_[diag][r][parity]), n_dg);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("tp hier stage1 launch", hipGetErrorString(err), __FILE__, __LINE__);
    }

    uint32_t* sync_base = graph_sync_dev_[r] + kHierSyncBaseOffset;
    const uint32_t* aborted = graph_sync_dev_[r] + kGraphAbortOffset;
    tp_graph_barrier_kernel<<<1u, 32u, 0, stream>>>(
        sync_base + 0u * kMaxGraphRanks, aborted, static_cast<uint32_t>(r), 0xFu);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("tp hier barrier1 launch", hipGetErrorString(err), __FILE__, __LINE__);
    }

    const uint64_t q_me_rows = r_bounds[q_me + 1u] - r_bounds[q_me];
    const uint64_t me_vec8 = (q_me_rows * row_stride) >> 3u;
    TpRankVectors inputs{};
    inputs.rank[r] = reinterpret_cast<const uint4*>(own_bf16 + r_bounds[q_me] * row_stride);
    inputs.rank[intra] = static_cast<const uint4*>(inbox_[r][intra][parity]);
    inputs.rank[cross] = static_cast<const uint4*>(inbox_[r][cross][parity]);
    inputs.rank[diag] = static_cast<const uint4*>(inbox_[r][diag][parity]);
    auto* dst_local = reinterpret_cast<uint4*>(static_cast<uint8_t*>(inbox_[r][diag][parity]) + tail_off);
    auto* dst_intra = reinterpret_cast<uint4*>(static_cast<uint8_t*>(inbox_[intra][r][parity]) + tail_off);
    auto* dst_cross = reinterpret_cast<uint4*>(static_cast<uint8_t*>(inbox_[cross][r][parity]) + tail_off);
    if (keep_f32) {
        tp_hier_sum_quarter_bcast3_kernel<true><<<tp_grid_for(me_vec8), 256u, 0, stream>>>(
            inputs, dst_local, dst_intra, dst_cross, me_vec8);
    } else {
        tp_hier_sum_quarter_bcast3_kernel<false><<<tp_grid_for(me_vec8), 256u, 0, stream>>>(
            inputs, dst_local, dst_intra, dst_cross, me_vec8);
    }
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("tp hier stage2 launch", hipGetErrorString(err), __FILE__, __LINE__);
    }

    tp_graph_barrier_kernel<<<1u, 32u, 0, stream>>>(
        sync_base + 1u * kMaxGraphRanks, aborted, static_cast<uint32_t>(r), 0xFu);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("tp hier barrier2 launch", hipGetErrorString(err), __FILE__, __LINE__);
    }

    const uint64_t q_cr_rows = r_bounds[q_cr + 1u] - r_bounds[q_cr];
    const uint64_t cr_u4 = (q_cr_rows * row_stride) >> (keep_f32 ? 2u : 3u);
    const auto* stage3_src =
        reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(inbox_[r][cross][parity]) + tail_off);
    auto* stage3_dst = stage3_in_inbox
        ? static_cast<uint4*>(inbox_[intra][topo.diag[intra]][parity])
        : static_cast<uint4*>(intra_peer_target_ptr);
    tp_hier_copy_u4_kernel<<<tp_grid_for(cr_u4), 256u, 0, stream>>>(stage3_src, stage3_dst, cr_u4);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("tp hier stage3 launch", hipGetErrorString(err), __FILE__, __LINE__);
    }

    const uint32_t intra_mask = (1u << static_cast<uint32_t>(r)) | (1u << static_cast<uint32_t>(intra));
    tp_graph_barrier_kernel<<<1u, 32u, 0, stream>>>(
        sync_base + 2u * kMaxGraphRanks, aborted, static_cast<uint32_t>(r), intra_mask);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("tp hier barrier3 launch", hipGetErrorString(err), __FILE__, __LINE__);
    }

    const void* src_q[4]{};
    src_q[q_me] = static_cast<const uint8_t*>(inbox_[r][diag][parity]) + tail_off;
    src_q[q_in] = static_cast<const uint8_t*>(inbox_[r][intra][parity]) + tail_off;
    src_q[q_cr] = static_cast<const uint8_t*>(inbox_[r][cross][parity]) + tail_off;
    src_q[q_dg] = stage3_in_inbox ? inbox_[r][diag][parity] : target.ptr;

    if (target.fusion == TpCombineFusion::None) {
        TpQuadU4Inputs gather_in{};
        for (uint32_t q = 0u; q < 4u; ++q) {
            gather_in.src[q] = static_cast<const uint4*>(src_q[q]);
            gather_in.vec_bounds[q] = (r_bounds[q] * row_stride) >> 3u;
        }
        gather_in.vec_bounds[4] = (r_bounds[4] * row_stride) >> 3u;
        tp_hier_gather4_u4_kernel<<<tp_grid_for(gather_in.vec_bounds[4]), 256u, 0, stream>>>(
            gather_in, static_cast<uint4*>(target.ptr));
        if (const auto err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error("tp hier gather4 launch", hipGetErrorString(err), __FILE__, __LINE__);
        }
    } else if (target.fusion == TpCombineFusion::ResidualAdd) {
        ::shelf::kernel::TpQuadResidualArgs args{};
        args.out = target.fusion_output;
        for (uint32_t q = 0u; q < 4u; ++q) {
            args.src_q[q] = src_q[q];
            args.q_bounds[q] = r_bounds[q];
        }
        args.residual = target.residual;
        args.rows = target.rows;
        args.features = target.feature_count;
        args.src_stride = row_stride;
        args.residual_stride = target.residual_row_stride;
        args.output_stride = target.output_row_stride;
        args.src_is_f32 = keep_f32;
        if (const auto err = ::shelf::kernel::launch_tp_quad_residual_bf16(args, stream);
            err != hipSuccess) {
            return Status::hip_error("tp hier fused residual launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    } else {
        ::shelf::kernel::TpQuadHyperApplyArgs args{};
        args.out = target.fusion_output;
        args.norm_out = target.norm_output;
        for (uint32_t q = 0u; q < 4u; ++q) {
            args.src_q[q] = src_q[q];
            args.q_bounds[q] = r_bounds[q];
        }
        args.raw = target.residual;
        args.injection = target.injection;
        args.norm_weight = target.norm_weight;
        args.rows = target.rows;
        args.hidden = target.hidden;
        args.hc = target.hc;
        args.src_stride = row_stride;
        args.raw_stride = target.residual_row_stride;
        args.injection_stride = target.injection_row_stride;
        args.output_stride = target.output_row_stride;
        args.norm_output_stride = target.norm_output_row_stride;
        args.eps = target.norm_eps;
        args.with_rmsnorm = target.fusion == TpCombineFusion::HyperApplyRmsNorm;
        args.src_is_f32 = keep_f32;
        if (const auto err = ::shelf::kernel::launch_tp_quad_hyper_apply_bf16(args, stream);
            err != hipSuccess) {
            return Status::hip_error("tp hier fused hyper apply launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }

    const uint32_t next_epoch = ++hier_parity_epoch_[r][parity];
    hier_parity_active_[r][parity] = 1u;
    ti8_prev_used_[r] = 0u;
    tp_hier_signal_done_kernel<<<1u, 32u, 0, stream>>>(
        sync_base + (4u + static_cast<uint32_t>(parity)) * kMaxGraphRanks,
        static_cast<uint32_t>(r), next_epoch);
    if (const auto err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("tp hier signal done launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status HipPeerTpTransport::hier_sum_4(const TpSumInvocation& invocation, std::size_t bytes) {
    const std::size_t parity = static_cast<std::size_t>(barrier_seq_[0] & 1u);
    const auto& topo = hier_topo_;
    const bool use_gpu_sync =
        graph_sync_host_ != nullptr && graph_sync_dev_.size() == 4u && has_unique_devices();
    if (use_gpu_sync) {
        for (std::size_t r = 0u; r < 4u; ++r) {
            auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
            if (!scope.ok()) return scope.status();
            Status dst = drain_consumed_for_rank(r, parity, invocation.streams[r]);
            if (!dst.ok()) return dst;
            Status st = launch_hier_sum_4_rank(
                r, parity, invocation.targets[r], invocation.targets[topo.intra[r]].ptr,
                bytes, invocation.streams[r], true);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    }

    const TpSumTarget& first = invocation.targets[0];
    const uint64_t rows = first.rows;
    const uint32_t row_stride = first.row_stride;
    const uint64_t r_bounds[5] = {
        0u, rows / 4u, rows / 2u, rows - (rows / 4u + (rows % 4u != 0u)), rows
    };
    const std::size_t inbox_cap = inbox_bytes_.load(std::memory_order_acquire);
    const uint64_t max_q_rows = std::max({
        r_bounds[1] - r_bounds[0],
        r_bounds[2] - r_bounds[1],
        r_bounds[3] - r_bounds[2],
        r_bounds[4] - r_bounds[3]
    });
    const bool keep_f32 = first.fusion != TpCombineFusion::None;
    const uint64_t max_q_bf16_bytes = max_q_rows * static_cast<uint64_t>(row_stride) * sizeof(uint16_t);
    const uint64_t max_q_out_bytes =
        max_q_rows * static_cast<uint64_t>(row_stride) * (keep_f32 ? sizeof(float) : sizeof(uint16_t));
    if (bytes > inbox_cap || max_q_out_bytes > inbox_cap) {
        return Status::unsupported("tp hier inbox capacity too small", __FILE__, __LINE__);
    }
    const std::size_t tail_off = (inbox_cap - static_cast<std::size_t>(max_q_out_bytes)) & ~std::size_t{15u};
    if (max_q_bf16_bytes > tail_off) {
        return Status::unsupported("tp hier inbox layout overlap", __FILE__, __LINE__);
    }
    const bool stage3_in_inbox = max_q_out_bytes <= tail_off;

    for (std::size_t r = 0u; r < 4u; ++r) {
        ti8_prev_used_[r] = 0u;
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        Status dst = drain_consumed_for_rank(r, parity, invocation.streams[r]);
        if (!dst.ok()) return dst;
        const std::size_t intra = topo.intra[r];
        const std::size_t cross = topo.cross[r];
        const std::size_t diag = topo.diag[r];
        const uint32_t q_in = topo.quarter_owner[intra];
        const uint32_t q_cr = topo.quarter_owner[cross];
        const uint32_t q_dg = topo.quarter_owner[diag];
        const auto* own_bf16 = static_cast<const uint16_t*>(invocation.targets[r].ptr);
        const uint64_t n_in = ((r_bounds[q_in + 1u] - r_bounds[q_in]) * row_stride) >> 3u;
        const uint64_t n_cr = ((r_bounds[q_cr + 1u] - r_bounds[q_cr]) * row_stride) >> 3u;
        const uint64_t n_dg = ((r_bounds[q_dg + 1u] - r_bounds[q_dg]) * row_stride) >> 3u;
        tp_hier_scatter3_u4_kernel<<<tp_grid_for(n_in + n_cr + n_dg), 256u, 0, invocation.streams[r]>>>(
            reinterpret_cast<const uint4*>(own_bf16 + r_bounds[q_in] * row_stride),
            static_cast<uint4*>(inbox_[intra][r][parity]), n_in,
            reinterpret_cast<const uint4*>(own_bf16 + r_bounds[q_cr] * row_stride),
            static_cast<uint4*>(inbox_[cross][r][parity]), n_cr,
            reinterpret_cast<const uint4*>(own_bf16 + r_bounds[q_dg] * row_stride),
            static_cast<uint4*>(inbox_[diag][r][parity]), n_dg);
        if (const auto err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error("tp hier stage1 launch", hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (const auto err = hipEventRecord(sent_[r][intra][parity], invocation.streams[r]);
            err != hipSuccess) {
            return Status::hip_error("hipEventRecord tp hier s1", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }

    for (std::size_t r = 0u; r < 4u; ++r) {
        ti8_prev_used_[r] = 0u;
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        for (std::size_t q = 0u; q < 4u; ++q) {
            if (q == r) continue;
            if (const auto err = hipStreamWaitEvent(invocation.streams[r],
                                                    sent_[q][topo.intra[q]][parity], 0);
                err != hipSuccess) {
                return Status::hip_error("hipStreamWaitEvent tp hier s1", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
        const std::size_t intra = topo.intra[r];
        const std::size_t cross = topo.cross[r];
        const std::size_t diag = topo.diag[r];
        const uint32_t q_me = topo.quarter_owner[r];
        const uint64_t q_me_rows = r_bounds[q_me + 1u] - r_bounds[q_me];
        const uint64_t me_vec8 = (q_me_rows * row_stride) >> 3u;
        const auto* own_bf16 = static_cast<const uint16_t*>(invocation.targets[r].ptr);
        TpRankVectors inputs{};
        inputs.rank[r] = reinterpret_cast<const uint4*>(own_bf16 + r_bounds[q_me] * row_stride);
        inputs.rank[intra] = static_cast<const uint4*>(inbox_[r][intra][parity]);
        inputs.rank[cross] = static_cast<const uint4*>(inbox_[r][cross][parity]);
        inputs.rank[diag] = static_cast<const uint4*>(inbox_[r][diag][parity]);
        auto* dst_local = reinterpret_cast<uint4*>(static_cast<uint8_t*>(inbox_[r][diag][parity]) + tail_off);
        auto* dst_intra = reinterpret_cast<uint4*>(static_cast<uint8_t*>(inbox_[intra][r][parity]) + tail_off);
        auto* dst_cross = reinterpret_cast<uint4*>(static_cast<uint8_t*>(inbox_[cross][r][parity]) + tail_off);
        if (keep_f32) {
            tp_hier_sum_quarter_bcast3_kernel<true><<<tp_grid_for(me_vec8), 256u, 0, invocation.streams[r]>>>(
                inputs, dst_local, dst_intra, dst_cross, me_vec8);
        } else {
            tp_hier_sum_quarter_bcast3_kernel<false><<<tp_grid_for(me_vec8), 256u, 0, invocation.streams[r]>>>(
                inputs, dst_local, dst_intra, dst_cross, me_vec8);
        }
        if (const auto err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error("tp hier stage2 launch", hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (const auto err = hipEventRecord(sent_[r][cross][parity], invocation.streams[r]);
            err != hipSuccess) {
            return Status::hip_error("hipEventRecord tp hier s2", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }

    for (std::size_t r = 0u; r < 4u; ++r) {
        ti8_prev_used_[r] = 0u;
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        const std::size_t intra = topo.intra[r];
        const std::size_t cross = topo.cross[r];
        const std::size_t diag = topo.diag[r];
        if (const auto err = hipStreamWaitEvent(invocation.streams[r],
                                                sent_[cross][topo.cross[cross]][parity], 0);
            err != hipSuccess) {
            return Status::hip_error("hipStreamWaitEvent tp hier s2 cross", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        if (const auto err = hipStreamWaitEvent(invocation.streams[r],
                                                sent_[intra][topo.cross[intra]][parity], 0);
            err != hipSuccess) {
            return Status::hip_error("hipStreamWaitEvent tp hier s2 intra", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        const uint32_t q_cr = topo.quarter_owner[cross];
        const uint64_t q_cr_rows = r_bounds[q_cr + 1u] - r_bounds[q_cr];
        const uint64_t cr_u4 = (q_cr_rows * row_stride) >> (keep_f32 ? 2u : 3u);
        const auto* stage3_src =
            reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(inbox_[r][cross][parity]) + tail_off);
        auto* stage3_dst = stage3_in_inbox
            ? static_cast<uint4*>(inbox_[intra][topo.diag[intra]][parity])
            : static_cast<uint4*>(invocation.targets[intra].ptr);
        tp_hier_copy_u4_kernel<<<tp_grid_for(cr_u4), 256u, 0, invocation.streams[r]>>>(
            stage3_src, stage3_dst, cr_u4);
        if (const auto err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error("tp hier stage3 launch", hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (const auto err = hipEventRecord(sent_[r][diag][parity], invocation.streams[r]);
            err != hipSuccess) {
            return Status::hip_error("hipEventRecord tp hier s3", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }

    for (std::size_t r = 0u; r < 4u; ++r) {
        ti8_prev_used_[r] = 0u;
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        const std::size_t intra = topo.intra[r];
        const std::size_t cross = topo.cross[r];
        const std::size_t diag = topo.diag[r];
        if (const auto err = hipStreamWaitEvent(invocation.streams[r],
                                                sent_[intra][topo.diag[intra]][parity], 0);
            err != hipSuccess) {
            return Status::hip_error("hipStreamWaitEvent tp hier s3", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        const auto& target = invocation.targets[r];
        const uint32_t q_me = topo.quarter_owner[r];
        const uint32_t q_in = topo.quarter_owner[intra];
        const uint32_t q_cr = topo.quarter_owner[cross];
        const uint32_t q_dg = topo.quarter_owner[diag];
        const void* src_q[4]{};
        src_q[q_me] = static_cast<const uint8_t*>(inbox_[r][diag][parity]) + tail_off;
        src_q[q_in] = static_cast<const uint8_t*>(inbox_[r][intra][parity]) + tail_off;
        src_q[q_cr] = static_cast<const uint8_t*>(inbox_[r][cross][parity]) + tail_off;
        src_q[q_dg] = stage3_in_inbox ? inbox_[r][diag][parity] : target.ptr;
        if (target.fusion == TpCombineFusion::None) {
            TpQuadU4Inputs gather_in{};
            for (uint32_t q = 0u; q < 4u; ++q) {
                gather_in.src[q] = static_cast<const uint4*>(src_q[q]);
                gather_in.vec_bounds[q] = (r_bounds[q] * row_stride) >> 3u;
            }
            gather_in.vec_bounds[4] = (r_bounds[4] * row_stride) >> 3u;
            tp_hier_gather4_u4_kernel<<<tp_grid_for(gather_in.vec_bounds[4]), 256u, 0,
                                        invocation.streams[r]>>>(
                gather_in, static_cast<uint4*>(target.ptr));
            if (const auto err = hipGetLastError(); err != hipSuccess) {
                return Status::hip_error("tp hier gather4 launch", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        } else if (target.fusion == TpCombineFusion::ResidualAdd) {
            ::shelf::kernel::TpQuadResidualArgs args{};
            args.out = target.fusion_output;
            for (uint32_t q = 0u; q < 4u; ++q) {
                args.src_q[q] = src_q[q];
                args.q_bounds[q] = r_bounds[q];
            }
            args.residual = target.residual;
            args.rows = target.rows;
            args.features = target.feature_count;
            args.src_stride = row_stride;
            args.residual_stride = target.residual_row_stride;
            args.output_stride = target.output_row_stride;
            args.src_is_f32 = keep_f32;
            if (const auto err = ::shelf::kernel::launch_tp_quad_residual_bf16(args, invocation.streams[r]);
                err != hipSuccess) {
                return Status::hip_error("tp hier fused residual launch", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        } else {
            ::shelf::kernel::TpQuadHyperApplyArgs args{};
            args.out = target.fusion_output;
            args.norm_out = target.norm_output;
            for (uint32_t q = 0u; q < 4u; ++q) {
                args.src_q[q] = src_q[q];
                args.q_bounds[q] = r_bounds[q];
            }
            args.raw = target.residual;
            args.injection = target.injection;
            args.norm_weight = target.norm_weight;
            args.rows = target.rows;
            args.hidden = target.hidden;
            args.hc = target.hc;
            args.src_stride = row_stride;
            args.raw_stride = target.residual_row_stride;
            args.injection_stride = target.injection_row_stride;
            args.output_stride = target.output_row_stride;
            args.norm_output_stride = target.norm_output_row_stride;
            args.eps = target.norm_eps;
            args.with_rmsnorm = target.fusion == TpCombineFusion::HyperApplyRmsNorm;
            args.src_is_f32 = keep_f32;
            if (const auto err = ::shelf::kernel::launch_tp_quad_hyper_apply_bf16(args, invocation.streams[r]);
                err != hipSuccess) {
                return Status::hip_error("tp hier fused hyper apply launch", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
        for (std::size_t q = 0u; q < 4u; ++q) {
            if (q == r) continue;
            if (const auto err = hipEventRecord(consumed_[r][q][parity], invocation.streams[r]);
                err != hipSuccess) {
                return Status::hip_error("hipEventRecord tp hier consumed",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            consumed_recorded_[r][q][parity] = 1;
        }
        has_pending_consumed_[parity].store(true, std::memory_order_release);
    }
    return Status::make_ok();
}

Result<bool> HipPeerTpTransport::try_direct_sum(int rank, const TpSumTarget& target,
                                                hipStream_t stream, bool peer_written) {
    const std::size_t rank_count = devices_.size();
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_count) {
        return Status::invalid_argument("tp direct sum rank out of range", __FILE__, __LINE__);
    }
    if (!verified_ || tp_reduce_legacy() || !tp_peer_link_map_all(peer_link_) ||
        !has_unique_devices()) {
        return false;
    }
    if ((rank_count != 2u && rank_count != 4u) || graph_sync_host_ == nullptr) return false;
    const std::size_t r = static_cast<std::size_t>(rank);
    if (graph_waits_aborted())
        return Status::invalid_state("tp device barrier aborted", __FILE__, __LINE__);
    const std::size_t bytes = tp_target_bytes(target);
    const std::size_t inbox_cap = inbox_bytes_.load(std::memory_order_acquire);
    DirectPath path = DirectPath::Fallback;
    if (bytes != 0u && validate_tp_sum_target(target).ok()) {
        if (target.sp_split_row != 0u) {
            if (rank_count == 2u && !peer_written && pair_intra_ready() &&
                pair_intra_eligible(target, bytes)) {
                path = DirectPath::PairIntra;
            }
        } else if ((rank_count == 2u || rank_count == 4u) && !peer_written && fg4_oneshot_ready() &&
                   tp4_oneshot_target_eligible(target)) {
            path = DirectPath::OneShot;
        } else if (rank_count == 4u && !peer_written && bytes <= inbox_cap &&
                   ti8_twoshot_ready() && ti8_twoshot_eligible(target, bytes)) {
            path = DirectPath::TwoShotTi8;
        } else if (rank_count == 2u && !peer_written && bytes <= inbox_cap &&
                   pair_intra_ready() && pair_intra_eligible(target, bytes)) {
            path = DirectPath::PairIntra;
        } else if (!target.moe_combine.active && bytes <= inbox_cap) {
            if (rank_count == 2u) {
                path = DirectPath::Pair;
            } else if (tp_hier_enabled() && !peer_written && bytes >= tp_hier_min_bytes() &&
                       target.dtype == ValueDType::BF16 && (target.rows & 3u) == 0u &&
                       (target.row_stride & 7u) == 0u &&
                       (reinterpret_cast<uintptr_t>(target.ptr) & 15u) == 0u &&
                       tp_hier_target_views_disjoint(target)) {
                path = DirectPath::Hierarchical;
            }
        }
    }

    DirectVote& vote = direct_votes_[r];
    const uint64_t epoch = vote.published.load(std::memory_order_relaxed) + 1u;
    const auto slot = static_cast<std::size_t>(epoch & 1u);
    const DirectShape shape{path, target.rows, target.row_stride, target.feature_count,
                            target.dtype, target.fusion, target.moe_combine.active,
                            target.sp_split_row};
    vote.shape[slot] = shape;
    vote.published.store(epoch, std::memory_order_release);
    bool agreed = true;
    for (std::size_t peer = 0u; peer < rank_count; ++peer) {
        if (peer == r) continue;
        const DirectVote& other = direct_votes_[peer];
        while (other.published.load(std::memory_order_acquire) - epoch > UINT64_MAX / 2u) {
            if (std::atomic_ref<uint32_t>(graph_sync_host_[kGraphAbortOffset])
                    .load(std::memory_order_acquire)) {
                return Status::invalid_state("tp direct sum aborted", __FILE__, __LINE__);
            }
            std::this_thread::yield();
        }
        agreed = agreed && other.shape[slot] == shape;
    }
    if (!agreed || path == DirectPath::Fallback) return false;

    if (path == DirectPath::OneShot) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        ti8_prev_used_[r] = 0u;
        Status st = launch_fg4_oneshot(r, target, stream);
        if (!st.ok()) return st;
        ++barrier_seq_[r];
        return true;
    }

    if (path == DirectPath::TwoShotTi8) {
        const std::size_t parity = static_cast<std::size_t>(barrier_seq_[r] & 1u);
        if (has_pending_consumed_[parity].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
            if (!scope.ok()) return scope.status();
            Status dst = drain_consumed_for_rank(r, parity, stream);
            if (!dst.ok()) return dst;
        }
        Status st = launch_twoshot_ti8_4_rank(r, parity, target, bytes, stream);
        if (!st.ok()) return st;
        ++barrier_seq_[r];
        return true;
    }

    if (path == DirectPath::PairIntra) {
        const std::size_t parity = static_cast<std::size_t>(barrier_seq_[r] & 1u);
        if (has_pending_consumed_[parity].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
            if (!scope.ok()) return scope.status();
            Status dst = drain_consumed_for_rank(r, parity, stream);
            if (!dst.ok()) return dst;
        }
        Status st = launch_pair_intra_2_rank(r, parity, target, bytes, stream, peer_written);
        if (!st.ok()) return st;
        ++barrier_seq_[r];
        return true;
    }

    if (path == DirectPath::Hierarchical) {
        const std::size_t parity = static_cast<std::size_t>(barrier_seq_[r] & 1u);
        if (has_pending_consumed_[parity].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(mutex_);
            auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
            if (!scope.ok()) return scope.status();
            Status dst = drain_consumed_for_rank(r, parity, stream);
            if (!dst.ok()) return dst;
        }
        Status st = launch_hier_sum_4_rank(r, parity, target, nullptr, bytes, stream, true);
        if (!st.ok()) return st;
        ++barrier_seq_[r];
        return true;
    }

    if (rank_count == 2u) {
        const std::size_t parity = static_cast<std::size_t>(barrier_seq_[r] & 1u);
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        ti8_prev_used_[r] = 0u;
        if (!peer_written) {
            if (has_pending_consumed_[parity].load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lock(mutex_);
                Status dst = drain_consumed_for_rank(r, parity, stream);
                if (!dst.ok()) return dst;
            }
            Status wst = wait_hier_done_for_rank(r, parity, stream, 0x3u);
            if (!wst.ok()) return wst;
            const std::size_t peer = 1u - r;
            std::vector<void*> dsts{inbox_[peer][r][parity]};
            Status cst = launch_broadcast_copy_peers(dsts, target.ptr, bytes, stream);
            if (!cst.ok()) return cst;
        }
        uint32_t* sync_base = graph_sync_dev_[r] + kHierSyncBaseOffset;
        const uint32_t* aborted = graph_sync_dev_[r] + kGraphAbortOffset;
        tp_graph_barrier_kernel<<<1u, 32u, 0, stream>>>(
            sync_base + 0u * kMaxGraphRanks, aborted, static_cast<uint32_t>(r), 0x3u);
        if (const auto err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error("tp2 direct barrier launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        Status ast = launch_add(target, inbox_ptrs_dev_[r][parity], 1u,
                                static_cast<uint32_t>(r), bytes, stream);
        if (!ast.ok()) return ast;
        const uint32_t next_epoch = ++hier_parity_epoch_[r][parity];
        hier_parity_active_[r][parity] = 1u;
        tp_hier_signal_done_kernel<<<1u, 32u, 0, stream>>>(
            sync_base + (4u + static_cast<uint32_t>(parity)) * kMaxGraphRanks,
            static_cast<uint32_t>(r), next_epoch);
        if (const auto err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error("tp2 direct signal done launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        ++barrier_seq_[r];
        return true;
    }

    return false;
}

Status HipPeerTpTransport::enqueue_sum(const TpSumInvocation& invocation) {
    const std::size_t rank_count = devices_.size();
    std::size_t bytes = 0;
    Status st = validate_tp_sum_invocation(invocation, rank_count, bytes);
    if (!st.ok()) return st;

    std::lock_guard<std::mutex> lock(mutex_);
    if (graph_waits_aborted())
        return Status::invalid_state("tp device barrier aborted", __FILE__, __LINE__);
    if ((rank_count == 2u || rank_count == 4u) && !invocation.peer_write_complete &&
        fg4_oneshot_ready()) {
        bool oneshot_ok = true;
        for (std::size_t r = 0u; r < rank_count; ++r) {
            if (!tp4_oneshot_target_eligible(invocation.targets[r])) {
                oneshot_ok = false;
                break;
            }
        }
        if (oneshot_ok) {
            for (std::size_t r = 0u; r < rank_count; ++r) {
                if (r < 4u) ti8_prev_used_[r] = 0u;
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) return scope.status();
                Status ost = launch_fg4_oneshot(r, invocation.targets[r], invocation.streams[r]);
                if (!ost.ok()) return ost;
            }
            return Status::make_ok();
        }
    }
    if (inbox_bytes_.load(std::memory_order_relaxed) < bytes) {
        return Status::unsupported("tp inbox is not reserved", __FILE__, __LINE__);
    }
    if (rank_count == 4u && !invocation.peer_write_complete && ti8_twoshot_ready() &&
        std::none_of(invocation.peer_written.begin(), invocation.peer_written.end(),
                     [](auto v) { return v != 0; })) {
        bool ti8_ok = true;
        const TpCombineFusion fusion0 = invocation.targets[0].fusion;
        for (std::size_t r = 0u; r < 4u; ++r) {
            if (invocation.targets[r].fusion != fusion0 ||
                !ti8_twoshot_eligible(invocation.targets[r], bytes)) {
                ti8_ok = false;
                break;
            }
        }
        if (ti8_ok) {
            return twoshot_ti8_sum_4(invocation, bytes);
        }
    }
    if (rank_count == 2u && !invocation.peer_write_complete && pair_intra_ready() &&
        std::none_of(invocation.peer_written.begin(), invocation.peer_written.end(),
                     [](auto v) { return v != 0; })) {
        bool pair_ok = true;
        const TpCombineFusion fusion0 = invocation.targets[0].fusion;
        const bool moe0 = invocation.targets[0].moe_combine.active;
        for (std::size_t r = 0u; r < 2u; ++r) {
            if (invocation.targets[r].fusion != fusion0 ||
                invocation.targets[r].moe_combine.active != moe0 ||
                !pair_intra_eligible(invocation.targets[r], bytes)) {
                pair_ok = false;
                break;
            }
        }
        if (pair_ok) {
            const std::size_t parity = static_cast<std::size_t>(barrier_seq_[0] & 1u);
            for (std::size_t r = 0u; r < 2u; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) return scope.status();
                Status dst = drain_consumed_for_rank(r, parity, invocation.streams[r]);
                if (!dst.ok()) return dst;
                Status st = launch_pair_intra_2_rank(r, parity, invocation.targets[r], bytes,
                                                     invocation.streams[r], false);
                if (!st.ok()) return st;
            }
            return Status::make_ok();
        }
    }
    for (std::size_t r = 0u; r < rank_count; ++r) {
        if (invocation.targets[r].moe_combine.active) {
            return Status::unsupported("fused moe combine requires a compatible allreduce",
                                       __FILE__, __LINE__);
        }
    }
    if (rank_count == 4u && tp_hier_enabled() && !tp_reduce_legacy() &&
        !invocation.peer_write_complete && tp_peer_link_map_all(peer_link_) &&
        bytes >= tp_hier_min_bytes() &&
        invocation.targets[0].dtype == ValueDType::BF16 &&
        invocation.targets[0].rows >= 4u &&
        (invocation.targets[0].fusion == TpCombineFusion::None ||
         (invocation.targets[0].rows & 1u) == 0u) &&
        (invocation.targets[0].row_stride & 7u) == 0u) {
        bool hier_ok = true;
        const TpCombineFusion fusion0 = invocation.targets[0].fusion;
        for (std::size_t r = 0u; r < 4u; ++r) {
            const auto& t = invocation.targets[r];
            if (t.fusion != fusion0 || (reinterpret_cast<uintptr_t>(t.ptr) & 15u) != 0u) {
                hier_ok = false;
                break;
            }
            if (!tp_hier_target_views_disjoint(t)) {
                hier_ok = false;
                break;
            }
        }
        if (hier_ok) {
            return hier_sum_4(invocation, bytes);
        }
    }
    const std::size_t parity = static_cast<std::size_t>(barrier_seq_[0] & 1u);
    const bool need_link_staging = !link_staging_.empty();
    const uint32_t all_peer_mask = rank_count < 32u
        ? (1u << static_cast<uint32_t>(rank_count)) - 1u
        : UINT32_MAX;
    for (std::size_t r = 0; r < rank_count; ++r) {
        if (r < 4u) ti8_prev_used_[r] = 0u;
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        const bool rank_written = invocation.peer_written.empty()
            ? invocation.peer_write_complete
            : (invocation.peer_written[r] != 0);
        if (!rank_written && r < 4u && hier_parity_active_[r][parity] != 0u) {
            Status wst = wait_hier_done_for_rank(r, parity, invocation.streams[r], all_peer_mask);
            if (!wst.ok()) return wst;
        }
        for (std::size_t q = 0; q < rank_count; ++q) {
            if (q == r) continue;
            if (!rank_written) {
                if ((!tp_reduce_legacy() || need_link_staging) && consumed_recorded_[q][r][parity] != 0) {
                    if (const auto err = hipStreamWaitEvent(invocation.streams[r],
                                           consumed_[q][r][parity], 0); err != hipSuccess) {
                        return Status::hip_error("hipStreamWaitEvent tp consumed",
                                                 hipGetErrorString(err),
                                                 __FILE__, __LINE__);
                    }
                }
                if (peer_link_[r][q] == 0u) {
                    const hipError_t e =
                        hipMemcpyAsync(link_staging_[2u * (r * rank_count + q) + parity], invocation.targets[r].ptr, bytes,
                                       hipMemcpyDeviceToHost, invocation.streams[r]);
                    if (e != hipSuccess) {
                        return Status::hip_error("tp link D2H staging", hipGetErrorString(e),
                                                 __FILE__, __LINE__);
                    }
                } else {
                    st = launch_copy(inbox_[q][r][parity], invocation.targets[r].ptr,
                                     invocation.targets[r], bytes, invocation.streams[r],
                                     debug_ring_view(r), static_cast<uint32_t>(r),
                                     static_cast<uint32_t>(parity));
                    if (!st.ok()) return st;
                }
            }
            if (const auto err = hipEventRecord(sent_[r][q][parity], invocation.streams[r]); err != hipSuccess) {
                return Status::hip_error("hipEventRecord tp send",
                                         hipGetErrorString(err), __FILE__,
                                         __LINE__);
            }
        }
    }
    for (std::size_t r = 0; r < rank_count; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        for (std::size_t q = 0; q < rank_count; ++q) {
            if (q == r) continue;
            if (const auto err = hipStreamWaitEvent(invocation.streams[r], sent_[q][r][parity], 0); err != hipSuccess) {
                return Status::hip_error("hipStreamWaitEvent tp receive",
                                         hipGetErrorString(err), __FILE__,
                                         __LINE__);
            }
        }
        for (std::size_t q = 0; q < rank_count; ++q) {
            const bool src_written = invocation.peer_written.empty()
                ? invocation.peer_write_complete
                : (invocation.peer_written[q] != 0);
            if (q == r || src_written || peer_link_[q][r] != 0u) continue;
            const hipError_t e = hipMemcpyAsync(inbox_[r][q][parity], link_staging_[2u * (q * rank_count + r) + parity],
                                                bytes, hipMemcpyHostToDevice,
                                                invocation.streams[r]);
            if (e != hipSuccess) {
                return Status::hip_error("tp link H2D staging", hipGetErrorString(e),
                                         __FILE__, __LINE__);
            }
        }
        const auto& target = invocation.targets[r];
        if (rank_count == 4u && target.fusion == TpCombineFusion::None) {
            std::array<void*, 4> inputs;
            for (std::size_t q = 0; q < inputs.size(); ++q)
                inputs[q] = q == r ? target.ptr : inbox_[r][q][parity];
            st = launch_add_four(target, inputs, bytes, invocation.streams[r]);
        } else {
            st = launch_add(target, inbox_ptrs_dev_[r][parity],
                            static_cast<uint32_t>(rank_count - 1u),
                            static_cast<uint32_t>(r), bytes,
                            invocation.streams[r]);
        }
        if (!st.ok()) return st;
        for (std::size_t q = 0; q < rank_count; ++q) {
            if (q == r) continue;
            if (const auto err = hipEventRecord(consumed_[r][q][parity], invocation.streams[r]); err != hipSuccess) {
                return Status::hip_error("hipEventRecord tp consumed",
                                         hipGetErrorString(err), __FILE__,
                                         __LINE__);
            }
            consumed_recorded_[r][q][parity] = 1;
        }
        has_pending_consumed_[parity].store(true, std::memory_order_release);
    }
    return Status::make_ok();
}


std::size_t HipPeerTpTransport::inbox_capacity() const noexcept {
    return inbox_bytes_.load(std::memory_order_relaxed);
}

void HipPeerTpTransport::advance_barrier(int rank) {
    std::lock_guard lock(mutex_);
    if (rank < 0 || static_cast<std::size_t>(rank) >= barrier_seq_.size()) return;
    ++barrier_seq_[static_cast<std::size_t>(rank)];
}

Status HipPeerTpTransport::reserve(std::size_t bytes) {
    if (tp_debug_enabled())
        std::fprintf(stderr, "TP_RESERVE bytes=%zu\n", bytes);
    std::lock_guard<std::mutex> lock(mutex_);
    Status st = ensure_buffers(bytes, devices_.size());
    if (!st.ok()) return st;
    if (!tp_peer_link_map_all(peer_link_)) {
        st = ensure_link_staging(bytes, devices_.size());
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

bool HipPeerTpTransport::stream_signal_ready() const noexcept {
    if (devices_.size() != 2) return false;
    if (peer_link_.size() == 2u && (peer_link_[0][1] == 0u || peer_link_[1][0] == 0u))
        return false;
    const char* env = std::getenv("SHELF_TP_SIGNAL_BARRIER");
    if (env != nullptr && env[0] != '\0') return env[0] != '0';
    return backend_ == TpCombineBackend::StreamSignal;
}

Status HipPeerTpTransport::signal_sum(const TpSumInvocation& invocation, std::size_t bytes) {
    std::lock_guard lock(mutex_);
    const auto parity = static_cast<std::size_t>(barrier_seq_[0] & 1u);
    for (std::size_t r = 0; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        const auto peer = 1u - r;
        const bool written = invocation.peer_written.empty() ? invocation.peer_write_complete
                                                              : invocation.peer_written[r] != 0;
        if (!written) {
            if (hier_parity_active_[r][parity] != 0u) {
                auto wst = wait_hier_done_for_rank(r, parity, invocation.streams[r], 0x3u);
                if (!wst.ok()) return wst;
            }
            if (consumed_recorded_[peer][r][parity]) {
                auto err = hipStreamWaitEvent(invocation.streams[r], consumed_[peer][r][parity], 0);
                if (err != hipSuccess)
                    return Status::hip_error("tp inbox reuse", hipGetErrorString(err), __FILE__, __LINE__);
            }
            auto st = launch_copy(inbox_[peer][r][parity], invocation.targets[r].ptr,
                                  invocation.targets[r], bytes, invocation.streams[r], debug_ring_view(r),
                                  static_cast<uint32_t>(r), static_cast<uint32_t>(parity));
            if (!st.ok()) return st;
        }
        auto err = hipEventRecord(sent_[r][peer][parity], invocation.streams[r]);
        if (err != hipSuccess)
            return Status::hip_error("tp stream signal", hipGetErrorString(err), __FILE__, __LINE__);
    }
    for (std::size_t r = 0; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        auto err = hipStreamWaitEvent(invocation.streams[r], sent_[1u - r][r][parity], 0);
        if (err != hipSuccess)
            return Status::hip_error("tp stream wait", hipGetErrorString(err), __FILE__, __LINE__);
    }
    for (std::size_t r = 0; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        auto st = launch_add(invocation.targets[r], inbox_ptrs_dev_[r][parity], 1u,
                             static_cast<uint32_t>(r), bytes, invocation.streams[r]);
        if (!st.ok()) return st;
        auto err = hipEventRecord(consumed_[r][1u - r][parity], invocation.streams[r]);
        if (err != hipSuccess)
            return Status::hip_error("tp inbox consumed", hipGetErrorString(err), __FILE__, __LINE__);
        consumed_recorded_[r][1u - r][parity] = 1;
        has_pending_consumed_[parity].store(true, std::memory_order_release);
    }
    return Status::make_ok();
}

Status HipPeerTpTransport::ensure_lm_buffers(std::size_t rows, std::size_t rank_count) {
    if (lm_rows_ >= rows && lm_recv_.size() == rank_count) return Status::make_ok();
    if (lm_sent_.empty()) {
        lm_recv_.resize(rank_count);
        lm_host_.resize(rank_count);
        lm_sent_.resize(rank_count);
        lm_done_.resize(rank_count);
    }
    const std::size_t bytes = rows * sizeof(TpArgmaxPair);
    for (std::size_t r = 0; r < rank_count; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        if (lm_done_[r]) {
            const auto err = hipEventSynchronize(lm_done_[r]);
            if (err != hipSuccess) return Status::hip_error("argmax drain", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    buffer_generation_.fetch_add(1u, std::memory_order_relaxed);
    lm_rows_ = 0;
    for (std::size_t r = 0; r < rank_count; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        hipError_t err = hipSuccess;
        if (lm_recv_[r]) err = hipFree(lm_recv_[r]);
        if (err == hipSuccess) {
            lm_recv_[r] = nullptr;
            err = hipMalloc(&lm_recv_[r], bytes * (rank_count + kTpArgmaxPartitions));
        }
        if (err != hipSuccess) return Status::hip_error("argmax device storage", hipGetErrorString(err), __FILE__, __LINE__);
        if (lm_host_[r]) err = hipHostFree(lm_host_[r]);
        if (err == hipSuccess) lm_host_[r] = nullptr;
        bool needs_host = false;
        for (std::size_t q = 0; q < rank_count; ++q)
            needs_host |= q != r && peer_link_[r][q] == 0u;
        if (err == hipSuccess && needs_host)
            err = hipHostMalloc(&lm_host_[r], bytes, hipHostMallocPortable);
        const unsigned flags = hipEventDisableTiming | hipEventReleaseToSystem;
        if (err == hipSuccess && !lm_sent_[r]) err = hipEventCreateWithFlags(&lm_sent_[r], flags);
        if (err == hipSuccess && !lm_done_[r]) err = hipEventCreateWithFlags(&lm_done_[r], flags);
        if (err != hipSuccess) return Status::hip_error("argmax communication storage", hipGetErrorString(err), __FILE__, __LINE__);
    }
    lm_rows_ = rows;
    return Status::make_ok();
}

Status HipPeerTpTransport::reserve_argmax(std::size_t rows) {
    if (rows == 0u) return Status::make_ok();
    std::lock_guard<std::mutex> lock(mutex_);
    if (devices_.empty()) return Status::invalid_state("TP transport is closed", __FILE__, __LINE__);
    return ensure_lm_buffers(rows, devices_.size());
}

Status HipPeerTpTransport::begin_argmax(int rank, const TpArgmaxInvocation& invocation) {
    const std::size_t rank_count = devices_.size();
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_count) {
        return Status::invalid_argument("argmax rank out of range", __FILE__, __LINE__);
    }
    if (invocation.rows == 0u || invocation.local_logits == nullptr ||
        invocation.local_cols == 0u) {
        return Status::invalid_argument("argmax invocation is empty", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (invocation.rows > lm_rows_)
        return Status::insufficient_memory("argmax rows exceed reserved capacity", __FILE__, __LINE__);
    const std::size_t r = static_cast<std::size_t>(rank);
    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();
    for (std::size_t q = 0; q < rank_count && lm_published_; ++q) {
        const auto done = lm_done_[q];
        const auto err = hipStreamWaitEvent(invocation.stream, done, 0);
        if (err != hipSuccess) return Status::hip_error("argmax reuse", hipGetErrorString(err), __FILE__, __LINE__);
    }
    auto* own = static_cast<TpArgmaxPair*>(lm_recv_[r]) + r * invocation.rows;
    const hipError_t pack_err =
        launch_tp_argmax_pack(invocation.local_logits, own, invocation.rows,
                              invocation.row_stride, invocation.local_cols,
                              invocation.local_offset, invocation.stream,
                              static_cast<TpArgmaxPair*>(lm_recv_[r]) + rank_count * lm_rows_);
    if (pack_err != hipSuccess) {
        return Status::hip_error("argmax pack launch", hipGetErrorString(pack_err), __FILE__,
                                  __LINE__);
    }
    const std::size_t bytes = static_cast<std::size_t>(invocation.rows) * kTpArgmaxPairBytes;
    if (lm_host_[r]) {
        const auto err = hipMemcpyAsync(lm_host_[r], own, bytes, hipMemcpyDeviceToHost, invocation.stream);
        if (err != hipSuccess) return Status::hip_error("argmax staging", hipGetErrorString(err), __FILE__, __LINE__);
    }
    for (std::size_t q = 0; q < rank_count; ++q) {
        if (q == r || !peer_link_[r][q]) continue;
        const auto err = launch_tp_peer_probe_copy(static_cast<char*>(lm_recv_[q]) + r * bytes,
                                                   own, bytes, invocation.stream);
        if (err != hipSuccess) return Status::hip_error("argmax peer copy", hipGetErrorString(err), __FILE__, __LINE__);
    }
    const auto err = hipEventRecord(lm_sent_[r], invocation.stream);
    if (err != hipSuccess) return Status::hip_error("argmax publication", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

Status HipPeerTpTransport::finish_argmax(int rank, const TpArgmaxInvocation& invocation) {
    const std::size_t rank_count = devices_.size();
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_count) {
        return Status::invalid_argument("argmax rank out of range", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    const std::size_t r = static_cast<std::size_t>(rank);
    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();
    const std::size_t bytes = static_cast<std::size_t>(invocation.rows) * kTpArgmaxPairBytes;
    for (std::size_t q = 0; q < rank_count; ++q) {
        if (q == r) continue;
        if (const auto err = hipStreamWaitEvent(invocation.stream, lm_sent_[q], 0); err != hipSuccess) {
            return Status::hip_error("hipStreamWaitEvent lm sent",
                                      hipGetErrorString(err), __FILE__, __LINE__);
        }
        if (peer_link_[q][r] == 0u) {
            const hipError_t copy_err = hipMemcpyAsync(
                static_cast<char*>(lm_recv_[r]) + q * bytes,
                lm_host_[q], bytes,
                hipMemcpyHostToDevice, invocation.stream);
            if (copy_err != hipSuccess) {
                return Status::hip_error("argmax host restore", hipGetErrorString(copy_err),
                                          __FILE__, __LINE__);
            }
        }
    }
    const hipError_t reduce_err = launch_tp_argmax_reduce(
        static_cast<const TpArgmaxPair*>(lm_recv_[r]), invocation.rows,
        static_cast<uint32_t>(rank_count), invocation.rows, invocation.out_ids,
        invocation.stream);
    if (reduce_err != hipSuccess) {
        return Status::hip_error("argmax reduce launch", hipGetErrorString(reduce_err),
                                  __FILE__, __LINE__);
    }
    const auto err = hipEventRecord(lm_done_[r], invocation.stream);
    if (err != hipSuccess) return Status::hip_error("argmax consumed", hipGetErrorString(err), __FILE__, __LINE__);
    if (r + 1u == rank_count) lm_published_ = true;
    return Status::make_ok();
}

bool HipPeerTpTransport::supports_argmax_reduce() const noexcept {
    return verified_;
}

Status HipPeerTpTransport::peer_write_target(int rank, std::size_t bytes,
                                             hipStream_t stream, void*& peer_out) {
    peer_out = nullptr;
    if (!tp_peer_write_enabled() || tp_reduce_legacy()) return Status::make_ok();
    std::lock_guard<std::mutex> lock(mutex_);
    const std::size_t rank_count = devices_.size();
    if (rank_count != 2u || !verified_) return Status::make_ok();
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_count) {
        return Status::invalid_argument("tp peer write rank out of range", __FILE__,
                                        __LINE__);
    }
    if (bytes == 0u) {
        return Status::invalid_argument("tp peer write target is empty", __FILE__, __LINE__);
    }
    if (inbox_bytes_.load(std::memory_order_relaxed) < bytes) return Status::make_ok();
    const std::size_t r = static_cast<std::size_t>(rank);
    const std::size_t peer = 1u - r;
    if (!peer_link_[0][1] || !peer_link_[1][0]) return Status::make_ok();
    const std::size_t parity = static_cast<std::size_t>(barrier_seq_[r] & 1u);
    if (consumed_recorded_[peer][r][parity] != 0 || hier_parity_active_[r][parity] != 0u) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        if (consumed_recorded_[peer][r][parity] != 0) {
            const hipError_t err = hipStreamWaitEvent(stream, consumed_[peer][r][parity], 0);
            if (err != hipSuccess) {
                return Status::hip_error("tp peer write reuse", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
        if (hier_parity_active_[r][parity] != 0u) {
            Status wst = wait_hier_done_for_rank(r, parity, stream, 0x3u);
            if (!wst.ok()) return wst;
        }
    }
    peer_out = inbox_[peer][r][parity];
    return Status::make_ok();
}

Status HipPeerTpTransport::peer_write_target_graph(int rank, std::size_t bytes,
                                                   uint32_t parity, void*& peer_out) {
    peer_out = nullptr;
    if (!tp_peer_write_enabled() || tp_reduce_legacy()) return Status::make_ok();
    std::lock_guard<std::mutex> lock(mutex_);
    const std::size_t rank_count = devices_.size();
    if (rank_count != 2u || !verified_ || !supports_graph_capture()) return Status::make_ok();
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_count) {
        return Status::invalid_argument("tp peer write rank out of range", __FILE__,
                                        __LINE__);
    }
    if (parity >= 2u) {
        return Status::invalid_argument("tp peer write parity out of range", __FILE__,
                                        __LINE__);
    }
    if (bytes == 0u || inbox_bytes_.load(std::memory_order_relaxed) < bytes) {
        return Status::make_ok();
    }
    const std::size_t r = static_cast<std::size_t>(rank);
    const std::size_t peer = 1u - r;
    if (!peer_link_[0][1] || !peer_link_[1][0]) return Status::make_ok();
    peer_out = inbox_[peer][r][parity];
    return Status::make_ok();
}

Status HipPeerTpTransport::ensure_fg_p2p_buffers() {
    if (devices_.size() != 2u || !peer_access_enabled_) return Status::make_ok();
    if (!peer_link_[0][1] || !peer_link_[1][0]) return Status::make_ok();
    if (fg_inbox_[0] != nullptr && fg_inbox_[1] != nullptr &&
        fg_flags_[0] != nullptr && fg_flags_[1] != nullptr &&
        fg_mcu_aux_[0] != nullptr && fg_mcu_aux_[1] != nullptr) {
        return Status::make_ok();
    }
    constexpr std::size_t kFgInboxBytes = kernel::kQwen4_35bFgInboxBytes;
    constexpr std::size_t kFgFlagsBytes = 64ull * sizeof(std::uint32_t);
    constexpr std::size_t kFgMcuAuxBytes = kMcuTpAuxBytes;
    for (std::size_t r = 0u; r < 2u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        if (fg_inbox_[r] == nullptr) {
            hipError_t err = hipExtMallocWithFlags(&fg_inbox_[r], kFgInboxBytes, hipDeviceMallocFinegrained);
            if (err != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipGetLastError());
                return Status::make_ok();
            }
            err = hipMemset(fg_inbox_[r], 0, kFgInboxBytes);
            if (err != hipSuccess) {
                return Status::hip_error("hipMemset tp fg inbox", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        if (fg_flags_[r] == nullptr) {
            void* p = nullptr;
            hipError_t err = hipExtMallocWithFlags(&p, kFgFlagsBytes, hipDeviceMallocFinegrained);
            if (err != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipGetLastError());
                return Status::make_ok();
            }
            fg_flags_[r] = static_cast<std::uint32_t*>(p);
            err = hipMemset(fg_flags_[r], 0, kFgFlagsBytes);
            if (err == hipSuccess) err = hipStreamSynchronize(nullptr);
            if (err != hipSuccess) {
                return Status::hip_error("hipMemset tp fg flags", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        if (fg_mcu_aux_[r] == nullptr) {
            hipError_t err = hipExtMallocWithFlags(&fg_mcu_aux_[r], kFgMcuAuxBytes, hipDeviceMallocFinegrained);
            if (err != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipGetLastError());
                return Status::make_ok();
            }
            err = hipMemset(fg_mcu_aux_[r], 0, kFgMcuAuxBytes);
            if (err == hipSuccess) err = hipStreamSynchronize(nullptr);
            if (err != hipSuccess) {
                return Status::hip_error("hipMemset tp fg mcu aux", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
}

TpFineGrainedP2PView HipPeerTpTransport::fine_grained_p2p_view(int rank) const noexcept {
    if (rank < 0 || !peer_access_enabled_) return {};
    const std::size_t rank_count = devices_.size();
    if (rank_count == 2u && rank < 2) {
        if (!peer_link_[0][1] || !peer_link_[1][0]) return {};
        const std::size_t me = static_cast<std::size_t>(rank);
        const std::size_t peer = me ^ 1u;
        TpFineGrainedP2PView view{};
        bool any = false;
        if (fg_inbox_[0] != nullptr && fg_inbox_[1] != nullptr &&
            fg_flags_[0] != nullptr && fg_flags_[1] != nullptr) {
            view.my_inbox = fg_inbox_[me];
            view.peer_inbox = fg_inbox_[peer];
            view.my_flags = fg_flags_[me];
            view.peer_flags = fg_flags_[peer];
            if (fg_mcu_aux_[0] != nullptr && fg_mcu_aux_[1] != nullptr) {
                view.mcu_my_aux = fg_mcu_aux_[me];
                view.mcu_peer_aux = fg_mcu_aux_[peer];
            }
            if (me < graph_sync_dev_.size() && graph_sync_dev_[me] != nullptr) {
                view.fg4_aborted = graph_sync_dev_[me] + kGraphAbortOffset;
            }
            any = true;
        }
        if (fg4_oneshot_ready()) {
            for (std::size_t r = 0u; r < 2u; ++r) {
                view.fg4_inbox[r] = fg4_inbox_[r];
                view.fg4_flags[r] = fg4_flags_[r];
            }
            view.fg4_seq = fg4_seq_[me];
            if (me < graph_sync_dev_.size() && graph_sync_dev_[me] != nullptr) {
                view.fg4_aborted = graph_sync_dev_[me] + kGraphAbortOffset;
            }
            any = true;
        }
        return any ? view : TpFineGrainedP2PView{};
    }
    if (rank_count == 4u && rank < 4 && fg4_oneshot_ready()) {
        const std::size_t me = static_cast<std::size_t>(rank);
        TpFineGrainedP2PView view{};
        for (std::size_t r = 0u; r < 4u; ++r) {
            view.fg4_inbox[r] = fg4_inbox_[r];
            view.fg4_flags[r] = fg4_flags_[r];
        }
        view.fg4_seq = fg4_seq_[me];
        if (me < graph_sync_dev_.size() && graph_sync_dev_[me] != nullptr) {
            view.fg4_aborted = graph_sync_dev_[me] + kGraphAbortOffset;
        }
        return view;
    }
    return {};
}

Status HipPeerTpTransport::ensure_fg4_p2p_buffers() {
    const std::size_t rank_count = devices_.size();
    if (graph_sync_host_ == nullptr || (rank_count != 2u && rank_count != 4u) ||
        !peer_access_enabled_ || !tp_oneshot_enabled() ||
        tp_reduce_legacy() || !tp_peer_link_map_all(peer_link_) || !has_unique_devices()) {
        return Status::make_ok();
    }
    bool all_ready = true;
    for (std::size_t r = 0u; r < rank_count; ++r) {
        if (fg4_inbox_[r] == nullptr || fg4_flags_[r] == nullptr || fg4_seq_[r] == nullptr) {
            all_ready = false;
            break;
        }
    }
    if (all_ready) {
        return Status::make_ok();
    }
    const std::size_t kFg4InboxBytes =
        4ull * static_cast<std::size_t>(rank_count) * 64ull * 512ull * sizeof(uint4);
    const std::size_t kFg4FlagsBytes =
        64ull * 4ull * static_cast<std::size_t>(rank_count) * 16ull * sizeof(uint32_t);
    constexpr std::size_t kFg4SeqBytes = 64ull * sizeof(uint32_t);
    auto release_partial = [&]() {
        for (std::size_t q = 0u; q < rank_count; ++q) {
            auto sc = shelf::gpu::ScopedDevice::create(devices_[q]);
            if (!sc.ok()) continue;
            if (fg4_inbox_[q] != nullptr) {
                shelf::gpu::discard_cleanup_result(hipFree(fg4_inbox_[q]));
                fg4_inbox_[q] = nullptr;
            }
            if (fg4_flags_[q] != nullptr) {
                shelf::gpu::discard_cleanup_result(hipFree(fg4_flags_[q]));
                fg4_flags_[q] = nullptr;
            }
            if (fg4_seq_[q] != nullptr) {
                shelf::gpu::discard_cleanup_result(hipFree(fg4_seq_[q]));
                fg4_seq_[q] = nullptr;
            }
        }
    };
    for (std::size_t r = 0u; r < rank_count; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        hipError_t err = hipExtMallocWithFlags(&fg4_inbox_[r], kFg4InboxBytes, hipDeviceMallocFinegrained);
        if (err != hipSuccess) {
            shelf::gpu::discard_cleanup_result(hipGetLastError());
            release_partial();
            return Status::make_ok();
        }
        err = hipMemset(fg4_inbox_[r], 0, kFg4InboxBytes);
        if (err != hipSuccess) {
            release_partial();
            return Status::hip_error("hipMemset tp fg4 inbox", hipGetErrorString(err), __FILE__, __LINE__);
        }
        void* pf = nullptr;
        err = hipExtMallocWithFlags(&pf, kFg4FlagsBytes, hipDeviceMallocFinegrained);
        if (err != hipSuccess) {
            shelf::gpu::discard_cleanup_result(hipGetLastError());
            release_partial();
            return Status::make_ok();
        }
        fg4_flags_[r] = static_cast<uint32_t*>(pf);
        err = hipMemset(fg4_flags_[r], 0, kFg4FlagsBytes);
        if (err != hipSuccess) {
            release_partial();
            return Status::hip_error("hipMemset tp fg4 flags", hipGetErrorString(err), __FILE__, __LINE__);
        }
        void* ps = nullptr;
        err = hipExtMallocWithFlags(&ps, kFg4SeqBytes, hipDeviceMallocFinegrained);
        if (err != hipSuccess) {
            shelf::gpu::discard_cleanup_result(hipGetLastError());
            release_partial();
            return Status::make_ok();
        }
        fg4_seq_[r] = static_cast<uint32_t*>(ps);
        err = hipMemset(fg4_seq_[r], 0, kFg4SeqBytes);
        if (err == hipSuccess) err = hipStreamSynchronize(nullptr);
        if (err != hipSuccess) {
            release_partial();
            return Status::hip_error("hipMemset tp fg4 seq", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

bool HipPeerTpTransport::fg4_oneshot_ready() const noexcept {
    const std::size_t rank_count = devices_.size();
    if (!verified_ || (rank_count != 2u && rank_count != 4u) || !peer_access_enabled_ ||
        !tp_oneshot_enabled() || tp_reduce_legacy() || !tp_peer_link_map_all(peer_link_) ||
        !has_unique_devices()) {
        return false;
    }
    for (std::size_t r = 0u; r < rank_count; ++r) {
        if (fg4_inbox_[r] == nullptr || fg4_flags_[r] == nullptr || fg4_seq_[r] == nullptr) {
            return false;
        }
    }
    return true;
}

bool HipPeerTpTransport::supports_fused_moe_oneshot() const noexcept {
    return fg4_oneshot_ready();
}

bool HipPeerTpTransport::supports_fused_moe_twoshot() const noexcept {
    return ti8_twoshot_ready() || pair_intra_ready();
}

bool HipPeerTpTransport::supports_sp_prefill() const noexcept {
    return pair_intra_ready();
}

Status HipPeerTpTransport::allgather_bf16(int rank, void* ptr, uint32_t rows, uint32_t split_row,
                                          uint32_t features, uint32_t row_stride,
                                          hipStream_t stream) {
    if (rank < 0 || rank >= 2 || devices_.size() != 2u) {
        return Status::invalid_argument("tp2 allgather rank out of range", __FILE__, __LINE__);
    }
    if (!pair_intra_ready()) {
        return Status::unsupported("tp2 allgather requires intra-node pair p2p", __FILE__,
                                   __LINE__);
    }
    if (graph_waits_aborted()) {
        return Status::invalid_state("tp device barrier aborted", __FILE__, __LINE__);
    }
    if (ptr == nullptr || rows < 2u || split_row == 0u || split_row >= rows ||
        features == 0u || (features & 7u) != 0u ||
        row_stride < features || (row_stride & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u) {
        return Status::invalid_argument("tp2 allgather invalid arguments", __FILE__, __LINE__);
    }
    const std::size_t r = static_cast<std::size_t>(rank);
    const std::size_t peer = 1u - r;
    AllGatherVote& vote = ag_votes_[r];
    const uint64_t epoch = vote.published.load(std::memory_order_relaxed) + 1u;
    const auto slot = static_cast<std::size_t>(epoch & 1u);
    vote.data[slot] = AllGatherVoteData{ptr, rows, split_row, features, row_stride};
    vote.published.store(epoch, std::memory_order_release);

    const AllGatherVote& other = ag_votes_[peer];
    while (other.published.load(std::memory_order_acquire) - epoch > UINT64_MAX / 2u) {
        if (std::atomic_ref<uint32_t>(graph_sync_host_[kGraphAbortOffset])
                .load(std::memory_order_acquire)) {
            return Status::invalid_state("tp2 allgather aborted", __FILE__, __LINE__);
        }
        std::this_thread::yield();
    }
    const AllGatherVoteData peer_data = other.data[slot];
    if (peer_data.ptr == nullptr || peer_data.rows != rows || peer_data.split_row != split_row ||
        peer_data.features != features || peer_data.row_stride != row_stride) {
        return Status::invalid_state("tp2 allgather peer shape mismatch", __FILE__, __LINE__);
    }

    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();

    uint32_t next_seq = ag_seq_[r] + 1u;
    if (next_seq == 0u) next_seq = 2u;
    ag_seq_[r] = next_seq;

    ::shelf::kernel::Tp2AllGatherArgs args{};
    args.self_rank = static_cast<uint32_t>(r);
    args.rows = rows;
    args.split_row = split_row;
    args.features = features;
    args.row_stride = row_stride;
    args.seq = next_seq;
    args.parity = next_seq & 1u;
    args.my_buf = ptr;
    args.peer_buf = peer_data.ptr;
    args.my_flags = ti8_flags_[r];
    args.peer_flags = ti8_flags_[peer];
    args.aborted = graph_sync_dev_[r] + kGraphAbortOffset;

    const hipError_t err = ::shelf::kernel::launch_tp2_sp_allgather_bf16(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("tp2 sp allgather launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

Status HipPeerTpTransport::ensure_ti8_p2p_buffers() {
    const std::size_t rank_count = devices_.size();
    if (!tp_prefill_ti8_enabled() || (rank_count == 4u && !hier_topo_.symmetric) ||
        (rank_count != 2u && rank_count != 4u) || graph_sync_host_ == nullptr ||
        !peer_access_enabled_ || tp_reduce_legacy() || !tp_peer_link_map_all(peer_link_) ||
        !has_unique_devices()) {
        return Status::make_ok();
    }
    bool all_ready = true;
    for (std::size_t r = 0u; r < rank_count; ++r) {
        if (ti8_flags_[r] == nullptr || ti8_done_counter_[r] == nullptr) {
            all_ready = false;
            break;
        }
    }
    if (all_ready) return Status::make_ok();
    constexpr std::size_t kTi8FlagsBytes =
        2ull * 3ull * ::shelf::kernel::kTp4TwoShotMaxTiles *
        ::shelf::kernel::kTp4TwoShotFlagStride * sizeof(uint32_t);
    constexpr std::size_t kTi8CounterBytes = 32ull * sizeof(uint32_t);
    auto release_partial = [&]() {
        for (std::size_t q = 0u; q < rank_count; ++q) {
            auto sc = shelf::gpu::ScopedDevice::create(devices_[q]);
            if (!sc.ok()) continue;
            if (ti8_flags_[q] != nullptr) {
                shelf::gpu::discard_cleanup_result(hipFree(ti8_flags_[q]));
                ti8_flags_[q] = nullptr;
            }
            if (ti8_done_counter_[q] != nullptr) {
                shelf::gpu::discard_cleanup_result(hipFree(ti8_done_counter_[q]));
                ti8_done_counter_[q] = nullptr;
            }
        }
    };
    for (std::size_t r = 0u; r < rank_count; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        void* pf = nullptr;
        hipError_t err = hipExtMallocWithFlags(&pf, kTi8FlagsBytes, hipDeviceMallocFinegrained);
        if (err != hipSuccess) {
            shelf::gpu::discard_cleanup_result(hipGetLastError());
            release_partial();
            return Status::make_ok();
        }
        ti8_flags_[r] = static_cast<uint32_t*>(pf);
        err = hipMemset(ti8_flags_[r], 0, kTi8FlagsBytes);
        if (err != hipSuccess) {
            release_partial();
            return Status::hip_error("hipMemset tp ti8 flags", hipGetErrorString(err), __FILE__,
                                     __LINE__);
        }
        void* pc = nullptr;
        err = hipExtMallocWithFlags(&pc, kTi8CounterBytes, hipDeviceMallocFinegrained);
        if (err != hipSuccess) {
            shelf::gpu::discard_cleanup_result(hipGetLastError());
            release_partial();
            return Status::make_ok();
        }
        ti8_done_counter_[r] = static_cast<uint32_t*>(pc);
        err = hipMemset(ti8_done_counter_[r], 0, kTi8CounterBytes);
        if (err == hipSuccess) err = hipStreamSynchronize(nullptr);
        if (err != hipSuccess) {
            release_partial();
            return Status::hip_error("hipMemset tp ti8 done counter", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        ti8_seq_[r] = 0u;
        ti8_prev_used_[r] = 0u;
        ti8_last_parity_[r] = 0u;
    }
    return Status::make_ok();
}

bool HipPeerTpTransport::ti8_twoshot_ready() const noexcept {
    if (!verified_ || devices_.size() != 4u || !hier_topo_.symmetric ||
        !peer_access_enabled_ || !tp_prefill_ti8_enabled() ||
        tp_reduce_legacy() || !tp_peer_link_map_all(peer_link_) || !has_unique_devices() ||
        graph_sync_host_ == nullptr || graph_sync_dev_.size() != 4u) {
        return false;
    }
    for (std::size_t r = 0u; r < 4u; ++r) {
        if (ti8_flags_[r] == nullptr || ti8_done_counter_[r] == nullptr ||
            graph_sync_dev_[r] == nullptr) {
            return false;
        }
    }
    return true;
}

bool HipPeerTpTransport::ti8_twoshot_eligible(const TpSumTarget& target,
                                              std::size_t bytes) const noexcept {
    const auto cap = inbox_bytes_.load(std::memory_order_acquire);
    return bytes <= cap && tp4_twoshot_target_eligible(target, cap);
}

Status HipPeerTpTransport::launch_twoshot_ti8_4_rank(std::size_t r, std::size_t parity,
                                                     const TpSumTarget& target,
                                                     std::size_t bytes, hipStream_t stream) {
    (void)bytes;
    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();

    const bool can_skip_wait = ti8_prev_used_[r] != 0u && ti8_last_parity_[r] != parity;
    if (!can_skip_wait) {
        Status wst = wait_hier_done_for_rank(r, parity, stream, 0xFu);
        if (!wst.ok()) return wst;
    }

    const auto& topo = hier_topo_;
    const std::size_t intra = topo.intra[r];
    const std::size_t cross = topo.cross[r];
    const std::size_t diag = topo.diag[r];

    const uint64_t max_half_rows = (target.rows + 1u) >> 1u;
    const uint64_t s2_groups = max_half_rows * (target.feature_count >> 5u);
    const uint64_t s2_bytes = ::shelf::kernel::tp_ti8_buffer_bytes(s2_groups);
    const uint64_t s2_stride = (s2_bytes + 255ull) & ~uint64_t{255ull};

    uint32_t next_seq = ti8_seq_[r] + 1u;
    if (next_seq == 0u) next_seq = 1u;
    ti8_seq_[r] = next_seq;

    const uint32_t next_epoch = ++hier_parity_epoch_[r][parity];
    hier_parity_active_[r][parity] = 1u;

    ::shelf::kernel::Tp4TwoShotTi8Args args{};
    args.self_rank = static_cast<uint32_t>(r);
    args.intra_rank = static_cast<uint32_t>(intra);
    args.cross_rank = static_cast<uint32_t>(cross);
    args.half_owner = topo.half_owner[r];
    args.is_sw0 = (topo.quarter_owner[r] & 1u) == 0u;
    const char* mode = std::getenv("SHELF_TP_PREFILL_TI8");
    args.fp32_exchange = mode && std::string_view(mode) == "fp32";
    switch (target.fusion) {
        case TpCombineFusion::None:
            args.mode = ::shelf::kernel::Tp4OneShotMode::Plain;
            break;
        case TpCombineFusion::ResidualAdd:
            args.mode = ::shelf::kernel::Tp4OneShotMode::ResidualAdd;
            break;
        case TpCombineFusion::HyperApply:
            args.mode = ::shelf::kernel::Tp4OneShotMode::HyperApply;
            break;
        case TpCombineFusion::HyperApplyRmsNorm:
            args.mode = ::shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm;
            break;
    }
    args.rows = static_cast<uint32_t>(target.rows);
    args.hidden = target.feature_count;
    args.hc = target.hc;
    args.own_stride = target.row_stride;
    args.raw_stride = target.residual_row_stride;
    args.injection_stride = target.injection_row_stride;
    args.output_stride = target.output_row_stride;
    args.norm_output_stride = target.norm_output_row_stride;
    args.seq = next_seq;
    args.parity = static_cast<uint32_t>(parity);
    args.done_epoch = next_epoch;
    args.eps = target.norm_eps;
    args.my_s1_recv = inbox_[r][intra][parity];
    args.intra_s1_recv = inbox_[intra][r][parity];
    args.my_s2_recv = inbox_[r][cross][parity];
    args.cross_s2_recv = inbox_[cross][r][parity];
    args.my_s2_self = static_cast<uint8_t*>(inbox_[r][cross][parity]) + s2_stride;
    args.my_s3_recv = inbox_[r][diag][parity];
    args.intra_s3_recv = inbox_[intra][topo.diag[intra]][parity];
    args.my_flags = ti8_flags_[r];
    args.intra_flags = ti8_flags_[intra];
    args.cross_flags = ti8_flags_[cross];
    args.my_done_counter = ti8_done_counter_[r];
    args.done_slot = graph_sync_dev_[r] + kHierSyncBaseOffset +
                     (4u + static_cast<uint32_t>(parity)) * kMaxGraphRanks;
    args.aborted = graph_sync_dev_[r] + kGraphAbortOffset;
    args.own = target.ptr;
    args.plain_out = target.ptr;
    args.raw = target.residual;
    args.injection = target.injection;
    args.out = target.fusion_output;
    args.norm_weight = target.norm_weight;
    args.norm_out = target.norm_output;
    if (target.moe_combine.active) {
        args.has_moe_combine = true;
        args.moe_include_experts = target.moe_combine.include_experts;
        args.moe_gate_sigmoid = target.moe_combine.gate_sigmoid;
        args.moe_gate_bf16 = target.moe_combine.gate_bf16;
        args.moe_expert_rows = target.moe_combine.expert_rows;
        args.moe_top_k = target.moe_combine.top_k;
        args.moe_expert_row_stride = target.moe_combine.expert_row_stride;
        args.moe_shared_row_stride = target.moe_combine.shared_row_stride;
        args.moe_shared_gate_row_stride = target.moe_combine.shared_gate_row_stride;
        args.moe_expert_output = target.moe_combine.expert_output;
        args.moe_sel_weight = target.moe_combine.sel_weight;
        args.moe_slot_row_of = target.moe_combine.slot_row_of;
        args.moe_shared_output = target.moe_combine.shared_output;
        args.moe_shared_gate_weight = target.moe_combine.shared_gate_weight;
    }

    const hipError_t err = ::shelf::kernel::launch_tp4_twoshot_ti8_ar_bf16(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("tp4 twoshot ti8 allreduce launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    ti8_prev_used_[r] = 1u;
    ti8_last_parity_[r] = static_cast<uint8_t>(parity);
    return Status::make_ok();
}

bool HipPeerTpTransport::pair_intra_ready() const noexcept {
    if (!verified_ || devices_.size() != 2u || !peer_access_enabled_ || !tp_prefill_ti8_enabled() ||
        tp_reduce_legacy() || !tp_peer_link_map_all(peer_link_) || !has_unique_devices() ||
        graph_sync_host_ == nullptr || graph_sync_dev_.size() != 2u) {
        return false;
    }
    for (std::size_t r = 0u; r < 2u; ++r) {
        if (ti8_flags_[r] == nullptr || ti8_done_counter_[r] == nullptr ||
            graph_sync_dev_[r] == nullptr) {
            return false;
        }
    }
    return true;
}

bool HipPeerTpTransport::pair_intra_eligible(const TpSumTarget& target,
                                             std::size_t bytes) const noexcept {
    if (target.dtype != ValueDType::BF16) return false;
    if (target.sp_split_row != 0u && target.sp_split_row >= target.rows) return false;
    const std::size_t inbox_cap = inbox_bytes_.load(std::memory_order_acquire);
    if (target.moe_combine.active) {
        return (target.sp_split_row != 0u || bytes <= inbox_cap) &&
               tp2_pair_moe_target_eligible(target, inbox_cap);
    }
    if (target.rows <= 64u || target.rows > UINT32_MAX) return false;
    if (target.feature_count == 0u || (target.feature_count & 7u) != 0u) return false;
    if (target.row_stride < target.feature_count || (target.row_stride & 7u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(target.ptr) & 15u) != 0u) return false;
    if (!tp_hier_target_views_disjoint(target)) return false;
    if (target.fusion == TpCombineFusion::ResidualAdd) {
        if (target.residual == nullptr || target.fusion_output == nullptr ||
            target.residual_row_stride < target.feature_count ||
            target.output_row_stride < target.feature_count ||
            (target.residual_row_stride & 7u) != 0u ||
            (target.output_row_stride & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(target.residual) |
              reinterpret_cast<uintptr_t>(target.fusion_output)) & 15u) != 0u) {
            return false;
        }
    } else if (target.fusion == TpCombineFusion::HyperApply ||
               target.fusion == TpCombineFusion::HyperApplyRmsNorm) {
        const uint64_t width = static_cast<uint64_t>(target.hidden) * target.hc;
        if (target.hidden != target.feature_count || target.hc == 0u ||
            target.residual == nullptr || target.injection == nullptr ||
            target.fusion_output == nullptr ||
            target.residual_row_stride < width || target.output_row_stride < width ||
            target.injection_row_stride < target.hc ||
            (target.residual_row_stride & 7u) != 0u ||
            (target.output_row_stride & 7u) != 0u ||
            ((reinterpret_cast<uintptr_t>(target.residual) |
              reinterpret_cast<uintptr_t>(target.fusion_output)) & 15u) != 0u) {
            return false;
        }
        if (target.fusion == TpCombineFusion::HyperApplyRmsNorm) {
            if (target.norm_weight == nullptr || target.norm_output == nullptr ||
                target.norm_output_row_stride < width || (target.norm_output_row_stride & 7u) != 0u ||
                ((reinterpret_cast<uintptr_t>(target.norm_weight) |
                  reinterpret_cast<uintptr_t>(target.norm_output)) & 15u) != 0u) {
                return false;
            }
        }
    }
    const uint64_t exchange_rows = target.sp_split_row != 0u
        ? std::max<uint64_t>(target.sp_split_row, target.rows - target.sp_split_row)
        : target.rows;
    const uint64_t packed_bytes = exchange_rows * target.feature_count * sizeof(uint16_t);
    return (target.sp_split_row != 0u || bytes <= inbox_cap) && packed_bytes <= inbox_cap;
}

Status HipPeerTpTransport::launch_pair_intra_2_rank(std::size_t r, std::size_t parity,
                                                    const TpSumTarget& target,
                                                    std::size_t bytes, hipStream_t stream,
                                                    bool peer_written) {
    (void)bytes;
    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();

    if (peer_written)
        return Status::invalid_argument("tp2 intra requires local input", __FILE__, __LINE__);
    const bool can_skip_wait = ti8_prev_used_[r] != 0u && ti8_last_parity_[r] != parity;
    if (!can_skip_wait) {
        Status wst = wait_hier_done_for_rank(r, parity, stream, 0x3u);
        if (!wst.ok()) return wst;
    }

    const std::size_t peer = 1u - r;
    uint32_t next_seq = ti8_seq_[r] + 1u;
    if (next_seq == 0u) next_seq = 1u;
    ti8_seq_[r] = next_seq;

    const uint32_t next_epoch = ++hier_parity_epoch_[r][parity];
    hier_parity_active_[r][parity] = 1u;

    ::shelf::kernel::Tp2IntraArArgs args{};
    args.self_rank = static_cast<uint32_t>(r);
    args.peer_written = peer_written;
    switch (target.fusion) {
        case TpCombineFusion::None:
            args.mode = ::shelf::kernel::Tp4OneShotMode::Plain;
            break;
        case TpCombineFusion::ResidualAdd:
            args.mode = ::shelf::kernel::Tp4OneShotMode::ResidualAdd;
            break;
        case TpCombineFusion::HyperApply:
            args.mode = ::shelf::kernel::Tp4OneShotMode::HyperApply;
            break;
        case TpCombineFusion::HyperApplyRmsNorm:
            args.mode = ::shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm;
            break;
    }
    args.rows = static_cast<uint32_t>(target.rows);
    args.rs_split_row = target.sp_split_row;
    args.hidden = target.feature_count;
    args.hc = target.hc;
    args.own_stride = target.row_stride;
    args.raw_stride = target.residual_row_stride;
    args.injection_stride = target.injection_row_stride;
    args.output_stride = target.output_row_stride;
    args.norm_output_stride = target.norm_output_row_stride;
    args.seq = next_seq;
    args.parity = static_cast<uint32_t>(parity);
    args.done_epoch = next_epoch;
    args.eps = target.norm_eps;
    args.my_recv = inbox_[r][peer][parity];
    args.peer_recv = inbox_[peer][r][parity];
    args.my_flags = ti8_flags_[r];
    args.peer_flags = ti8_flags_[peer];
    args.my_done_counter = ti8_done_counter_[r];
    args.done_slot = graph_sync_dev_[r] + kHierSyncBaseOffset +
                     (4u + static_cast<uint32_t>(parity)) * kMaxGraphRanks;
    args.aborted = graph_sync_dev_[r] + kGraphAbortOffset;
    args.own = target.ptr;
    args.plain_out = target.ptr;
    args.raw = target.residual;
    args.injection = target.injection;
    args.out = target.fusion_output;
    args.norm_weight = target.norm_weight;
    args.norm_out = target.norm_output;
    if (target.moe_combine.active) {
        args.has_moe_combine = true;
        args.moe_include_experts = target.moe_combine.include_experts;
        args.moe_gate_sigmoid = target.moe_combine.gate_sigmoid;
        args.moe_gate_bf16 = target.moe_combine.gate_bf16;
        args.moe_expert_rows = target.moe_combine.expert_rows;
        args.moe_top_k = target.moe_combine.top_k;
        args.moe_expert_row_stride = target.moe_combine.expert_row_stride;
        args.moe_shared_row_stride = target.moe_combine.shared_row_stride;
        args.moe_shared_gate_row_stride = target.moe_combine.shared_gate_row_stride;
        args.moe_expert_output = target.moe_combine.expert_output;
        args.moe_sel_weight = target.moe_combine.sel_weight;
        args.moe_slot_row_of = target.moe_combine.slot_row_of;
        args.moe_shared_output = target.moe_combine.shared_output;
        args.moe_shared_gate_weight = target.moe_combine.shared_gate_weight;
    }

    const hipError_t err = ::shelf::kernel::launch_tp2_intra_ar_bf16(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("tp2 intra allreduce launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    ti8_prev_used_[r] = 1u;
    ti8_last_parity_[r] = static_cast<uint8_t>(parity);
    return Status::make_ok();
}

Status HipPeerTpTransport::twoshot_ti8_sum_4(const TpSumInvocation& invocation, std::size_t bytes) {
    const std::size_t parity = static_cast<std::size_t>(barrier_seq_[0] & 1u);
    for (std::size_t r = 0u; r < 4u; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        Status dst = drain_consumed_for_rank(r, parity, invocation.streams[r]);
        if (!dst.ok()) return dst;
        Status st = launch_twoshot_ti8_4_rank(r, parity, invocation.targets[r], bytes,
                                              invocation.streams[r]);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status HipPeerTpTransport::launch_fg4_oneshot(std::size_t rank, const TpSumTarget& target,
                                              hipStream_t stream) {
    const std::size_t rank_count = devices_.size();
    if ((rank_count != 2u && rank_count != 4u) || rank >= rank_count) {
        return Status::invalid_argument("tp fg4 oneshot rank out of range", __FILE__, __LINE__);
    }
    ::shelf::kernel::Tp4OneShotArgs args{};
    args.self_rank = static_cast<uint32_t>(rank);
    args.rank_count = static_cast<uint32_t>(rank_count);
    switch (target.fusion) {
        case TpCombineFusion::None:
            args.mode = ::shelf::kernel::Tp4OneShotMode::Plain;
            break;
        case TpCombineFusion::ResidualAdd:
            args.mode = ::shelf::kernel::Tp4OneShotMode::ResidualAdd;
            break;
        case TpCombineFusion::HyperApply:
            args.mode = ::shelf::kernel::Tp4OneShotMode::HyperApply;
            break;
        case TpCombineFusion::HyperApplyRmsNorm:
            args.mode = ::shelf::kernel::Tp4OneShotMode::HyperApplyRmsNorm;
            break;
    }
    args.has_moe_combine = target.moe_combine.active;
    args.moe_include_experts = target.moe_combine.include_experts;
    args.moe_gate_sigmoid = target.moe_combine.gate_sigmoid;
    args.moe_gate_bf16 = target.moe_combine.gate_bf16;
    args.rows = static_cast<uint32_t>(target.rows);
    args.hidden = target.feature_count;
    args.hc = target.hc;
    args.own_stride = target.row_stride;
    args.raw_stride = target.residual_row_stride;
    args.injection_stride = target.injection_row_stride;
    args.output_stride = target.output_row_stride;
    args.norm_output_stride = target.norm_output_row_stride;
    args.inbox_slot_stride_u4 = static_cast<uint32_t>(rank_count) * 64u * 512u;
    args.inbox_rank_stride_u4 = 64u * 512u;
    args.inbox_row_stride_u4 = 512u;
    args.moe_top_k = target.moe_combine.top_k;
    args.moe_expert_row_stride = target.moe_combine.expert_row_stride;
    args.moe_shared_row_stride = target.moe_combine.shared_row_stride;
    args.moe_shared_gate_row_stride = target.moe_combine.shared_gate_row_stride;
    args.eps = target.norm_eps;
    args.my_inbox = fg4_inbox_[rank];
    args.my_flags = fg4_flags_[rank];
    args.my_seq = fg4_seq_[rank];
    uint32_t p = 0u;
    for (std::size_t q = 0u; q < rank_count; ++q) {
        if (q == rank) continue;
        args.peer_inbox[p] = fg4_inbox_[q];
        args.peer_flags[p] = fg4_flags_[q];
        ++p;
    }
    if (rank < graph_sync_dev_.size() && graph_sync_dev_[rank] != nullptr) {
        args.aborted = graph_sync_dev_[rank] + kMaxGraphBarriers * kMaxGraphRanks;
    }
    args.own = target.ptr;
    args.plain_out = target.ptr;
    args.raw = target.residual;
    args.injection = target.injection;
    args.out = target.fusion_output;
    args.norm_weight = target.norm_weight;
    args.norm_out = target.norm_output;
    args.moe_expert_output = target.moe_combine.expert_output;
    args.moe_sel_weight = target.moe_combine.sel_weight;
    args.moe_slot_row_of = target.moe_combine.slot_row_of;
    args.moe_shared_output = target.moe_combine.shared_output;
    args.moe_shared_gate_weight = target.moe_combine.shared_gate_weight;
    if (rank_count == 2u && target.dtype == ValueDType::BF16 && args.aborted != nullptr &&
        ::shelf::runtime::gpu_mcu::mcu_p2p_tp2_opt_in_enabled() &&
        args.rows >= 1u && args.rows <= ::shelf::runtime::gpu_mcu::kMcuP2pMaxRows &&
        args.hidden >= 8u && args.hidden <= ::shelf::runtime::gpu_mcu::kMcuP2pHidden &&
        (args.hidden & 7u) == 0u &&
        (!args.has_moe_combine || args.moe_top_k <= 16u) &&
        (target.fusion == TpCombineFusion::None ||
         target.fusion == TpCombineFusion::ResidualAdd ||
         args.hc == 4u)) {
        ::shelf::runtime::gpu_mcu::McuP2pTp2FusedArgs mcu_args{};
        mcu_args.self_rank = args.self_rank;
        mcu_args.mode = static_cast<uint32_t>(args.mode);
        mcu_args.has_moe_combine = args.has_moe_combine ? 1u : 0u;
        mcu_args.moe_include_experts = args.moe_include_experts ? 1u : 0u;
        mcu_args.moe_gate_sigmoid = args.moe_gate_sigmoid ? 1u : 0u;
        mcu_args.moe_gate_bf16 = args.moe_gate_bf16 ? 1u : 0u;
        mcu_args.rows = args.rows;
        mcu_args.hidden = args.hidden;
        mcu_args.hc = args.hc;
        mcu_args.own_stride = args.own_stride;
        mcu_args.raw_stride = args.raw_stride;
        mcu_args.injection_stride = args.injection_stride;
        mcu_args.output_stride = args.output_stride;
        mcu_args.norm_output_stride = args.norm_output_stride;
        mcu_args.inbox_slot_stride_u4 = args.inbox_slot_stride_u4;
        mcu_args.inbox_rank_stride_u4 = args.inbox_rank_stride_u4;
        mcu_args.inbox_row_stride_u4 = args.inbox_row_stride_u4;
        mcu_args.moe_top_k = args.moe_top_k;
        mcu_args.moe_expert_row_stride = args.moe_expert_row_stride;
        mcu_args.moe_shared_row_stride = args.moe_shared_row_stride;
        mcu_args.moe_shared_gate_row_stride = args.moe_shared_gate_row_stride;
        mcu_args.timeout_poll_limit = ::shelf::runtime::gpu_mcu::kMcuP2pDefaultTimeoutPolls;
        mcu_args.eps = args.eps;
        mcu_args.my_inbox = args.my_inbox;
        mcu_args.peer_inbox = args.peer_inbox[0];
        mcu_args.my_flags = args.my_flags;
        mcu_args.peer_flags = args.peer_flags[0];
        mcu_args.my_seq = args.my_seq;
        mcu_args.aborted = graph_sync_dev_[rank] + kGraphAbortOffset;
        mcu_args.own = args.own;
        mcu_args.plain_out = args.plain_out;
        mcu_args.raw = args.raw;
        mcu_args.injection = args.injection;
        mcu_args.out = args.out;
        mcu_args.norm_weight = args.norm_weight;
        mcu_args.norm_out = args.norm_out;
        mcu_args.moe_expert_output = args.moe_expert_output;
        mcu_args.moe_sel_weight = args.moe_sel_weight;
        mcu_args.moe_slot_row_of = args.moe_slot_row_of;
        mcu_args.moe_shared_output = args.moe_shared_output;
        mcu_args.moe_shared_gate_weight = args.moe_shared_gate_weight;
        return ::shelf::runtime::gpu_mcu::launch_mcu_p2p_tp2_fused_bf16(mcu_args, stream);
    }
    const hipError_t err = ::shelf::kernel::launch_tp4_oneshot_ar_bf16(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("tp4 oneshot allreduce launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

bool HipPeerTpTransport::has_unique_devices() const noexcept {
    for (std::size_t i = 0; i < devices_.size(); ++i) {
        for (std::size_t j = i + 1u; j < devices_.size(); ++j) {
            if (devices_[i] == devices_[j]) return false;
        }
    }
    return true;
}

Status HipPeerTpTransport::ensure_graph_sync_buffers() {
    const std::size_t rank_count = devices_.size();
    if ((rank_count != 2u && rank_count != kMaxGraphRanks) || !peer_access_enabled_ ||
        !tp_peer_link_map_all(peer_link_) || !has_unique_devices()) {
        return Status::make_ok();
    }
    if (graph_sync_host_ != nullptr) {
        return Status::make_ok();
    }
    const std::size_t sync_bytes = static_cast<std::size_t>(kHierSyncTotalWords) * sizeof(uint32_t);
    hipError_t err = hipHostMalloc(
        reinterpret_cast<void**>(&graph_sync_host_), sync_bytes,
        hipHostMallocMapped | hipHostMallocCoherent);
    if (err != hipSuccess || graph_sync_host_ == nullptr) {
        shelf::gpu::discard_cleanup_result(hipGetLastError());
        graph_sync_host_ = nullptr;
        return Status::make_ok();
    }
    std::memset(graph_sync_host_, 0, sync_bytes);
    graph_sync_dev_.assign(rank_count, nullptr);
    for (std::size_t r = 0u; r < rank_count; ++r) {
        auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
        if (!scope.ok()) return scope.status();
        err = hipHostGetDevicePointer(reinterpret_cast<void**>(&graph_sync_dev_[r]),
                                      graph_sync_host_, 0);
        if (err != hipSuccess) {
            shelf::gpu::discard_cleanup_result(hipGetLastError());
            const hipError_t released = hipHostFree(graph_sync_host_);
            if (released != hipSuccess)
                return Status::hip_error("tp graph sync release", hipGetErrorString(released), __FILE__, __LINE__);
            graph_sync_host_ = nullptr;
            graph_sync_dev_.clear();
            break;
        }
    }
    return Status::make_ok();
}

bool HipPeerTpTransport::graph_waits_aborted() const noexcept {
    return graph_sync_host_ && std::atomic_ref<uint32_t>(graph_sync_host_[kGraphAbortOffset])
                                   .load(std::memory_order_acquire) != 0u;
}

void HipPeerTpTransport::abort_graph_waits() noexcept {
    if (graph_sync_host_ != nullptr)
        std::atomic_ref<uint32_t>(graph_sync_host_[kMaxGraphBarriers * kMaxGraphRanks])
            .store(1u, std::memory_order_release);
}

bool HipPeerTpTransport::supports_graph_capture() const noexcept {
    if (!verified_ || graph_sync_host_ == nullptr) return false;
    const std::size_t rank_count = devices_.size();
    if ((rank_count != 2u && rank_count != kMaxGraphRanks)) return false;
    if (graph_sync_dev_.size() != rank_count) return false;
    for (std::size_t r = 0u; r < rank_count; ++r) {
        if (graph_sync_dev_[r] == nullptr) return false;
    }
    return tp_peer_link_map_all(peer_link_) && has_unique_devices();
}

uint32_t HipPeerTpTransport::graph_max_barriers() const noexcept {
    return supports_graph_capture() ? kMaxGraphBarriers : 0u;
}

uint64_t HipPeerTpTransport::graph_buffer_generation() const noexcept {
    return buffer_generation_.load(std::memory_order_relaxed);
}

Status HipPeerTpTransport::record_graph_barrier(int rank, uint32_t barrier_idx,
                                                hipStream_t stream) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!supports_graph_capture()) {
        return Status::unsupported("tp transport graph barrier unavailable", __FILE__, __LINE__);
    }
    const std::size_t rank_count = devices_.size();
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_count) {
        return Status::invalid_argument("tp graph barrier rank out of range", __FILE__, __LINE__);
    }
    if (barrier_idx >= kMaxGraphBarriers) {
        return Status::invalid_argument("tp graph barrier index out of range", __FILE__, __LINE__);
    }
    const std::size_t r = static_cast<std::size_t>(rank);
    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();
    const uint32_t peer_mask = (1u << static_cast<uint32_t>(rank_count)) - 1u;
    tp_graph_barrier_kernel<<<1u, 32u, 0, stream>>>(
        graph_sync_dev_[r] + static_cast<std::size_t>(barrier_idx) * kMaxGraphRanks,
        graph_sync_dev_[r] + kMaxGraphBarriers * kMaxGraphRanks, static_cast<uint32_t>(r), peer_mask);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("tp graph barrier launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

Status HipPeerTpTransport::record_graph_sum(int rank, uint32_t barrier_idx, uint32_t parity,
                                            const TpSumTarget& target, hipStream_t stream,
                                            bool peer_written) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!supports_graph_capture()) {
        return Status::unsupported("tp transport graph sum unavailable", __FILE__, __LINE__);
    }
    const std::size_t rank_count = devices_.size();
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_count) {
        return Status::invalid_argument("tp graph sum rank out of range", __FILE__, __LINE__);
    }
    if (barrier_idx >= kMaxGraphBarriers || parity >= 2u) {
        return Status::invalid_argument("tp graph sum slot out of range", __FILE__, __LINE__);
    }
    const std::size_t bytes = tp_target_bytes(target);
    if (bytes == 0u) return Status::make_ok();
    const auto valid = validate_tp_sum_target(target);
    if (!valid.ok()) return valid;
    if (inbox_bytes_.load(std::memory_order_relaxed) < bytes) {
        return Status::insufficient_memory("tp graph sum exceeds inbox capacity", __FILE__,
                                           __LINE__);
    }
    const std::size_t r = static_cast<std::size_t>(rank);
    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();
    if (!peer_written && fg4_oneshot_ready() && tp4_oneshot_target_eligible(target)) {
        return launch_fg4_oneshot(r, target, stream);
    }
    if (target.moe_combine.active) {
        return Status::unsupported("fused moe combine requires 2- or 4-rank oneshot allreduce",
                                   __FILE__, __LINE__);
    }
    if (!peer_written) {
        std::vector<void*> dst_ptrs;
        dst_ptrs.reserve(rank_count - 1u);
        for (std::size_t q = 0u; q < rank_count; ++q) {
            if (q == r) continue;
            dst_ptrs.push_back(inbox_[q][r][parity]);
        }
        Status copy_st = launch_broadcast_copy_peers(dst_ptrs, target.ptr, bytes, stream);
        if (!copy_st.ok()) return copy_st;
    }
    const uint32_t peer_mask = (1u << static_cast<uint32_t>(rank_count)) - 1u;
    tp_graph_barrier_kernel<<<1u, 32u, 0, stream>>>(
        graph_sync_dev_[r] + static_cast<std::size_t>(barrier_idx) * kMaxGraphRanks,
        graph_sync_dev_[r] + kMaxGraphBarriers * kMaxGraphRanks, static_cast<uint32_t>(r), peer_mask);
    const hipError_t barrier_err = hipGetLastError();
    if (barrier_err != hipSuccess) {
        return Status::hip_error("tp graph barrier launch", hipGetErrorString(barrier_err),
                                 __FILE__, __LINE__);
    }
    if (rank_count == 4u && target.fusion == TpCombineFusion::None) {
        std::array<void*, 4> inputs;
        for (std::size_t q = 0u; q < inputs.size(); ++q) {
            inputs[q] = q == r ? target.ptr : inbox_[r][q][parity];
        }
        return launch_add_four(target, inputs, bytes, stream);
    }
    return launch_add(target, inbox_ptrs_dev_[r][parity],
                      static_cast<uint32_t>(rank_count - 1u),
                      static_cast<uint32_t>(r), bytes, stream);
}

Status HipPeerTpTransport::record_graph_argmax(int rank, uint32_t barrier_idx,
                                               const TpArgmaxInvocation& invocation) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!supports_graph_capture()) {
        return Status::unsupported("tp transport graph argmax unavailable", __FILE__, __LINE__);
    }
    const std::size_t rank_count = devices_.size();
    if (rank < 0 || static_cast<std::size_t>(rank) >= rank_count) {
        return Status::invalid_argument("tp graph argmax rank out of range", __FILE__, __LINE__);
    }
    if (barrier_idx >= kMaxGraphBarriers) {
        return Status::invalid_argument("tp graph argmax barrier out of range", __FILE__,
                                        __LINE__);
    }
    if (invocation.rows == 0u || invocation.local_logits == nullptr ||
        invocation.out_ids == nullptr || invocation.local_cols == 0u) {
        return Status::invalid_argument("tp graph argmax invocation is empty", __FILE__, __LINE__);
    }
    if (invocation.rows > lm_rows_) {
        return Status::insufficient_memory("tp graph argmax rows exceed reserved capacity",
                                           __FILE__, __LINE__);
    }
    const std::size_t r = static_cast<std::size_t>(rank);
    auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
    if (!scope.ok()) return scope.status();
    auto* own = static_cast<TpArgmaxPair*>(lm_recv_[r]) + r * invocation.rows;
    const hipError_t pack_err = launch_tp_argmax_pack(
        invocation.local_logits, own, invocation.rows, invocation.row_stride,
        invocation.local_cols, invocation.local_offset, invocation.stream,
        static_cast<TpArgmaxPair*>(lm_recv_[r]) + rank_count * lm_rows_);
    if (pack_err != hipSuccess) {
        return Status::hip_error("argmax pack launch", hipGetErrorString(pack_err), __FILE__,
                                 __LINE__);
    }
    const std::size_t bytes = static_cast<std::size_t>(invocation.rows) * kTpArgmaxPairBytes;
    std::vector<void*> dst_ptrs;
    dst_ptrs.reserve(rank_count - 1u);
    for (std::size_t q = 0u; q < rank_count; ++q) {
        if (q == r) continue;
        dst_ptrs.push_back(static_cast<char*>(lm_recv_[q]) + r * bytes);
    }
    Status copy_st = launch_broadcast_copy_peers(dst_ptrs, own, bytes, invocation.stream);
    if (!copy_st.ok()) return copy_st;
    const uint32_t peer_mask = (1u << static_cast<uint32_t>(rank_count)) - 1u;
    tp_graph_barrier_kernel<<<1u, 32u, 0, invocation.stream>>>(
        graph_sync_dev_[r] + static_cast<std::size_t>(barrier_idx) * kMaxGraphRanks,
        graph_sync_dev_[r] + kMaxGraphBarriers * kMaxGraphRanks, static_cast<uint32_t>(r), peer_mask);
    const hipError_t barrier_err = hipGetLastError();
    if (barrier_err != hipSuccess) {
        return Status::hip_error("tp graph argmax barrier launch",
                                 hipGetErrorString(barrier_err), __FILE__, __LINE__);
    }
    const hipError_t reduce_err = launch_tp_argmax_reduce(
        static_cast<const TpArgmaxPair*>(lm_recv_[r]), invocation.rows,
        static_cast<uint32_t>(rank_count), invocation.rows, invocation.out_ids,
        invocation.stream);
    if (reduce_err != hipSuccess) {
        return Status::hip_error("argmax reduce launch", hipGetErrorString(reduce_err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

Status HipPeerTpTransport::verify() {
    if (verified_) return Status::make_ok();
    Status st = enable_peer_access();
    if (!st.ok()) return st;
    st = ensure_fg_p2p_buffers();
    if (!st.ok()) return st;
    bool need_sync = (devices_.size() == 2u || devices_.size() == 4u) &&
                     (tp_oneshot_enabled() || tp_hier_enabled() || tp_prefill_ti8_enabled()) &&
                     !tp_reduce_legacy();
#ifdef SHELF_HIP_GRAPH
    const char* continuous = std::getenv("SHELF_TP_CONTINUOUS_GRAPH");
    need_sync = need_sync || continuous == nullptr || continuous[0] != '0';
#endif
    if (need_sync || (fg_flags_[0] && fg_flags_[1])) {
        st = ensure_graph_sync_buffers();
        if (!st.ok()) return st;
    }
    st = ensure_fg4_p2p_buffers();
    if (!st.ok()) return st;
    st = ensure_ti8_p2p_buffers();
    if (!st.ok()) return st;

    const std::size_t rank_count = devices_.size();
    st = ensure_buffers(kProbeMaxBytes, rank_count);
    if (!st.ok()) return st;

    if (!tp_peer_link_map_all(peer_link_)) {
        st = ensure_link_staging(kProbeMaxBytes, rank_count);
        if (!st.ok()) return st;
    }

    for (std::size_t probe_size : kProbeSizes) {
        const std::size_t count = probe_size / sizeof(std::uint16_t);
        std::vector<std::vector<std::uint16_t>> host_in(rank_count,
                                                        std::vector<std::uint16_t>(count));
        std::vector<std::uint16_t> want(count);
        for (std::size_t r = 0; r < rank_count; ++r) {
            for (std::size_t i = 0; i < count; ++i) {
                host_in[r][i] = static_cast<std::uint16_t>(
                    0x4000u + ((static_cast<std::uint32_t>(r) * 7u + i) % 512u));
            }
        }
        for (std::size_t i = 0; i < count; ++i) {
            float acc = 0.0f;
            for (std::size_t r = 0; r < rank_count; ++r) {
                acc += tp_bf16_bits_to_f32(host_in[r][i]);
            }
            want[i] = shelf::f32_to_bf16_rne(acc);
        }

        std::vector<TpSumTarget> targets(rank_count);
        std::vector<hipStream_t> streams(rank_count);
        std::vector<hipEvent_t> ready(rank_count);
        for (std::size_t r = 0; r < rank_count; ++r) {
            targets[r].ptr = probe_buffers_[r];
            targets[r].rows = 1;
            targets[r].row_stride = static_cast<std::uint32_t>(probe_size / 2u);
            targets[r].feature_count = static_cast<std::uint32_t>(probe_size / 2u);
            targets[r].dtype = ValueDType::BF16;
            streams[r] = probe_streams_[r];
            ready[r] = probe_ready_[r];
        }
        TpSumInvocation invocation{targets, streams, ready};

        for (int round = 0; round < kProbeRounds; ++round) {
            for (std::size_t r = 0; r < rank_count; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) return scope.status();
                if (hipMemcpy(probe_buffers_[r], host_in[r].data(), probe_size,
                              hipMemcpyHostToDevice) != hipSuccess) {
                    return Status::hip_error("tp probe upload",
                                             hipGetErrorString(hipGetLastError()), __FILE__,
                                             __LINE__);
                }
                if (const auto err = hipEventRecord(probe_ready_[r], probe_streams_[r]); err != hipSuccess) {
                    return Status::hip_error("tp probe record",
                                             hipGetErrorString(err), __FILE__,
                                             __LINE__);
                }
            }
            st = enqueue_sum(invocation);
            if (!st.ok()) return st;
            for (std::size_t r = 0; r < rank_count; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) return scope.status();
                if (hipStreamSynchronize(probe_streams_[r]) != hipSuccess) {
                    return Status::hip_error("tp probe sync",
                                             hipGetErrorString(hipGetLastError()), __FILE__,
                                             __LINE__);
                }
            }
            std::vector<std::uint16_t> got(count);
            bool round_ok = true;
            for (std::size_t r = 0; r < rank_count && round_ok; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) return scope.status();
                if (hipMemcpy(got.data(), probe_buffers_[r], probe_size,
                              hipMemcpyDeviceToHost) != hipSuccess) {
                    return Status::hip_error("tp probe download",
                                             hipGetErrorString(hipGetLastError()), __FILE__,
                                             __LINE__);
                }
                for (std::size_t i = 0; i < count; ++i) {
                    if (got[i] != want[i]) {
                        round_ok = false;
                        break;
                    }
                }
            }
            if (!round_ok) {
                return Status::unsupported(
                    "hip peer transport self-test failed (peer writes are unreliable)",
                    __FILE__, __LINE__);
            }
        }
    }
    if ((rank_count == 2u || rank_count == 4u) && fg4_inbox_[0] != nullptr &&
        fg4_flags_[0] != nullptr && fg4_seq_[0] != nullptr) {
        constexpr std::size_t kOneShotBytes = 8192u;
        constexpr std::size_t kOneShotCount = kOneShotBytes / sizeof(std::uint16_t);
        std::vector<std::vector<std::uint16_t>> host_in(
            rank_count, std::vector<std::uint16_t>(kOneShotCount));
        std::vector<std::uint16_t> want(kOneShotCount);
        bool oneshot_ok = true;
        for (unsigned round = 0; round < 5u && oneshot_ok; ++round) {
            for (std::size_t r = 0u; r < rank_count; ++r) {
                for (std::size_t i = 0u; i < kOneShotCount; ++i) {
                    host_in[r][i] = static_cast<std::uint16_t>(
                        0x3F00u + ((static_cast<std::uint32_t>(r) * 11u + i + round * 31u) % 512u));
                }
            }
            for (std::size_t i = 0u; i < kOneShotCount; ++i) {
                float acc = 0.0f;
                for (std::size_t r = 0u; r < rank_count; ++r) {
                    acc += tp_bf16_bits_to_f32(host_in[r][i]);
                }
                want[i] = shelf::f32_to_bf16_rne(acc);
            }
            for (std::size_t r = 0u; r < rank_count; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) return scope.status();
                if (hipMemcpy(probe_buffers_[r], host_in[r].data(), kOneShotBytes,
                              hipMemcpyHostToDevice) != hipSuccess) {
                    return Status::hip_error("tp fg4 probe upload",
                                             hipGetErrorString(hipGetLastError()), __FILE__,
                                             __LINE__);
                }
            }
            for (std::size_t r = 0u; r < rank_count; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) {
                    abort_graph_waits();
                    return scope.status();
                }
                TpSumTarget target{};
                target.ptr = probe_buffers_[r];
                target.rows = 1u;
                target.row_stride = static_cast<std::uint32_t>(kOneShotCount);
                target.feature_count = static_cast<std::uint32_t>(kOneShotCount);
                target.dtype = ValueDType::BF16;
                st = launch_fg4_oneshot(r, target, probe_streams_[r]);
                if (!st.ok()) {
                    oneshot_ok = false;
                    break;
                }
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            for (std::size_t r = 0u; oneshot_ok && r < rank_count; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) {
                    abort_graph_waits();
                    return scope.status();
                }
                hipError_t err;
                while ((err = hipStreamQuery(probe_streams_[r])) == hipErrorNotReady &&
                       std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                oneshot_ok = err == hipSuccess;
            }
            if (!oneshot_ok) break;
            std::vector<std::uint16_t> got(kOneShotCount);
            for (std::size_t r = 0u; r < rank_count && oneshot_ok; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) return scope.status();
                if (hipMemcpy(got.data(), probe_buffers_[r], kOneShotBytes,
                              hipMemcpyDeviceToHost) != hipSuccess) {
                    oneshot_ok = false;
                    break;
                }
                for (std::size_t i = 0u; i < kOneShotCount; ++i) {
                    if (got[i] != want[i]) {
                        oneshot_ok = false;
                        break;
                    }
                }
            }
        }
        if (!oneshot_ok) {
            abort_graph_waits();
            for (std::size_t r = 0u; r < rank_count; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) return scope.status();
                const auto err = hipStreamSynchronize(probe_streams_[r]);
                if (err != hipSuccess) {
                    return Status::hip_error("tp oneshot probe drain", hipGetErrorString(err),
                                             __FILE__, __LINE__);
                }
            }
            std::atomic_ref<uint32_t>(graph_sync_host_[kMaxGraphBarriers * kMaxGraphRanks])
                .store(0u, std::memory_order_release);
            for (std::size_t r = 0u; r < rank_count; ++r) {
                auto scope = shelf::gpu::ScopedDevice::create(devices_[r]);
                if (!scope.ok()) continue;
                if (fg4_inbox_[r] != nullptr) {
                    shelf::gpu::discard_cleanup_result(hipFree(fg4_inbox_[r]));
                    fg4_inbox_[r] = nullptr;
                }
                if (fg4_flags_[r] != nullptr) {
                    shelf::gpu::discard_cleanup_result(hipFree(fg4_flags_[r]));
                    fg4_flags_[r] = nullptr;
                }
                if (fg4_seq_[r] != nullptr) {
                    shelf::gpu::discard_cleanup_result(hipFree(fg4_seq_[r]));
                    fg4_seq_[r] = nullptr;
                }
            }
        }
    }
    verified_ = true;
    return Status::make_ok();
}

bool HipPeerTpTransport::supports_combine_fusion() const noexcept {
    static const bool enabled = [] {
        const char* e = std::getenv("SHELF_TP_FUSE");
        return e == nullptr || std::strtoul(e, nullptr, 10) != 0ul;
    }();
    return enabled;
}

Status HipPeerTpTransport::sum_hidden(const TpSumInvocation& invocation) {
    std::size_t bytes = 0;
    Status st = validate_tp_sum_invocation(invocation, devices_.size(), bytes);
    if (!st.ok()) return st;
    if (!verified_)
        return Status::invalid_state("tp transport is not verified", __FILE__, __LINE__);
    if (inbox_bytes_.load(std::memory_order_relaxed) < bytes) {
        return Status::unsupported("tp inbox is not reserved", __FILE__, __LINE__);
    }
    if (stream_signal_ready() && std::all_of(invocation.targets.begin(), invocation.targets.end(),
        [](const TpSumTarget& target) {
            return target.fusion == TpCombineFusion::None ||
                   target.fusion == TpCombineFusion::ResidualAdd ||
                   ((target.fusion == TpCombineFusion::HyperApply ||
                     target.fusion == TpCombineFusion::HyperApplyRmsNorm) &&
                    target.dtype == ValueDType::BF16);
        }))
        return signal_sum(invocation, bytes);
    return enqueue_sum(invocation);
}

}  // namespace shelf::runtime
