#include <shelf/components/gpu_mcu/p2p/p2p_allreduce_mcu.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace shelf::runtime::gpu_mcu {

namespace {

constexpr uint32_t kMcuP2pThreads = 256u;
constexpr uint32_t kMcuP2pMaxHc = 4u;
constexpr uint32_t kMcuP2pMaxMoeTopK = 16u;

__device__ __forceinline__ uint64_t p2p_wall_clock64() noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint64_t>(wall_clock64());
#else
    return 0ull;
#endif
}

__device__ __forceinline__ void p2p_st128_sys(uint4* p, uint4 v) noexcept {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 vv = {v.x, v.y, v.z, v.w};
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" :: "v"(p), "v"(vv) : "memory");
#else
    auto* q = reinterpret_cast<uint64_t*>(p);
    __hip_atomic_store(q, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32u),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32u),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ uint4 p2p_ld128_sys(const uint4* p) noexcept {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 vv;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0"
                 : "=v"(vv) : "v"(p) : "memory");
    return make_uint4(vv[0], vv[1], vv[2], vv[3]);
#else
    const auto* q = reinterpret_cast<const uint64_t*>(p);
    const uint64_t lo = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4(
        static_cast<uint32_t>(lo),
        static_cast<uint32_t>(lo >> 32u),
        static_cast<uint32_t>(hi),
        static_cast<uint32_t>(hi >> 32u));
#endif
}

__device__ __forceinline__ void p2p_wait_stores() noexcept {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0" ::: "memory");
#else
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ float p2p_bf16_to_f32(uint16_t v) noexcept {
    return __uint_as_float(static_cast<uint32_t>(v) << 16u);
}

__device__ __forceinline__ uint16_t p2p_f32_to_bf16(float f) noexcept {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16u);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    u += rounding_bias;
    return static_cast<uint16_t>(u >> 16u);
}

__device__ __forceinline__ float p2p_fp16_to_f32(uint16_t v) noexcept {
    return __half2float(__ushort_as_half(v));
}

__device__ __forceinline__ uint16_t p2p_f32_to_fp16(float f) noexcept {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ uint32_t p2p_bf16x2_add(uint32_t a, uint32_t b) noexcept {
    const float lo = p2p_bf16_to_f32(static_cast<uint16_t>(a & 0xFFFFu)) +
                     p2p_bf16_to_f32(static_cast<uint16_t>(b & 0xFFFFu));
    const float hi = p2p_bf16_to_f32(static_cast<uint16_t>(a >> 16u)) +
                     p2p_bf16_to_f32(static_cast<uint16_t>(b >> 16u));
    return static_cast<uint32_t>(p2p_f32_to_bf16(lo)) |
           (static_cast<uint32_t>(p2p_f32_to_bf16(hi)) << 16u);
}

__device__ __forceinline__ uint32_t p2p_fp16x2_add(uint32_t a, uint32_t b) noexcept {
    const float lo = p2p_fp16_to_f32(static_cast<uint16_t>(a & 0xFFFFu)) +
                     p2p_fp16_to_f32(static_cast<uint16_t>(b & 0xFFFFu));
    const float hi = p2p_fp16_to_f32(static_cast<uint16_t>(a >> 16u)) +
                     p2p_fp16_to_f32(static_cast<uint16_t>(b >> 16u));
    return static_cast<uint32_t>(p2p_f32_to_fp16(lo)) |
           (static_cast<uint32_t>(p2p_f32_to_fp16(hi)) << 16u);
}

__device__ __forceinline__ uint4 p2p_add_u4_bf16(uint4 a, uint4 b) noexcept {
    return make_uint4(
        p2p_bf16x2_add(a.x, b.x),
        p2p_bf16x2_add(a.y, b.y),
        p2p_bf16x2_add(a.z, b.z),
        p2p_bf16x2_add(a.w, b.w));
}

__device__ __forceinline__ uint4 p2p_add_u4_fp16(uint4 a, uint4 b) noexcept {
    return make_uint4(
        p2p_fp16x2_add(a.x, b.x),
        p2p_fp16x2_add(a.y, b.y),
        p2p_fp16x2_add(a.z, b.z),
        p2p_fp16x2_add(a.w, b.w));
}

__device__ __forceinline__ uint4 p2p_add_u4_f32(uint4 a, uint4 b) noexcept {
    return make_uint4(
        __float_as_uint(__uint_as_float(a.x) + __uint_as_float(b.x)),
        __float_as_uint(__uint_as_float(a.y) + __uint_as_float(b.y)),
        __float_as_uint(__uint_as_float(a.z) + __uint_as_float(b.z)),
        __float_as_uint(__uint_as_float(a.w) + __uint_as_float(b.w)));
}

__device__ __forceinline__ uint4 p2p_add_u4_typed(uint4 a, uint4 b, uint32_t dtype) noexcept {
    if (dtype == static_cast<uint32_t>(McuP2pDType::FP16)) {
        return p2p_add_u4_fp16(a, b);
    }
    if (dtype == static_cast<uint32_t>(McuP2pDType::F32)) {
        return p2p_add_u4_f32(a, b);
    }
    return p2p_add_u4_bf16(a, b);
}

__device__ __forceinline__ void p2p_propagate_abort(
    const McuP2pAllReduceArgs& args,
    McuP2pStatus status_code,
    uint32_t polls_observed) noexcept {
    if (args.my_ctrl != nullptr) {
        __hip_atomic_store(&args.my_ctrl->abort_flag, 1u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&args.my_ctrl->phase,
                           static_cast<uint32_t>(McuP2pRankPhase::Aborted),
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&args.my_ctrl->status,
                           static_cast<uint32_t>(status_code),
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __hip_atomic_store(&args.my_ctrl->timeout_polls_observed,
                           polls_observed,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    if (args.external_abort_flag != nullptr) {
        __hip_atomic_store(args.external_abort_flag, 1u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    for (uint32_t p = 0u; p < args.tp_ranks && p < kMcuP2pMaxRanks; ++p) {
        if (p == args.self_rank || args.peer_ctrl[p] == nullptr) continue;
        __hip_atomic_store(&args.peer_ctrl[p]->abort_flag, 1u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    p2p_wait_stores();
}

__device__ __forceinline__ bool p2p_check_abort_observed(const McuP2pAllReduceArgs& args) noexcept {
    if (args.my_ctrl != nullptr &&
        __hip_atomic_load(&args.my_ctrl->abort_flag,
                          __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
        return true;
    }
    if (args.external_abort_flag != nullptr &&
        __hip_atomic_load(args.external_abort_flag,
                          __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
        return true;
    }
    return false;
}

__device__ __forceinline__ uint32_t p2p_execute_one_round(
    const McuP2pAllReduceArgs& args,
    const void* src_ptr,
    void* dst_ptr,
    uint32_t target_epoch32,
    uint64_t target_epoch64,
    uint32_t slot,
    uint32_t tid,
    uint32_t& s_aborted,
    uint64_t& wait_ticks_acc) noexcept {
    const uint32_t elem_bytes =
        (args.dtype == static_cast<uint32_t>(McuP2pDType::F32)) ? 4u : 2u;
    const uint32_t total_bytes = args.element_count * elem_bytes;
    const uint32_t vec_count = total_bytes >> 4u;
    const uint64_t send_byte_off =
        (static_cast<uint64_t>(slot) * static_cast<uint64_t>(args.tp_ranks) +
         static_cast<uint64_t>(args.self_rank)) *
        static_cast<uint64_t>(args.slot_stride_bytes);

    if (tid == 0u) {
        s_aborted = p2p_check_abort_observed(args) ? 1u : 0u;
        if (s_aborted == 0u) {
            __hip_atomic_store(&args.my_ctrl->phase,
                               static_cast<uint32_t>(McuP2pRankPhase::LocalDone),
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (s_aborted != 0u) {
        if (tid == 0u) {
            p2p_propagate_abort(args, McuP2pStatus::Aborted, 0u);
        }
        return 1u;
    }

    const auto* src4 = static_cast<const uint4*>(src_ptr);
    const bool do_send = (args.skip_peer_send_rank != args.self_rank);
    if (do_send) {
        for (uint32_t v = tid; v < vec_count; v += kMcuP2pThreads) {
            const uint4 own_v = src4[v];
            for (uint32_t p = 0u; p < args.tp_ranks && p < kMcuP2pMaxRanks; ++p) {
                if (p == args.self_rank) continue;
                auto* peer_dst = reinterpret_cast<uint4*>(
                    static_cast<uint8_t*>(args.peer_comm_buf[p]) + send_byte_off);
                p2p_st128_sys(peer_dst + v, own_v);
            }
        }
        p2p_wait_stores();
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();

    if (tid == 0u) {
        if (do_send) {
            for (uint32_t p = 0u; p < args.tp_ranks && p < kMcuP2pMaxRanks; ++p) {
                if (p == args.self_rank) continue;
                if (args.epoch_bits == 64u) {
                    __hip_atomic_store(&args.peer_ctrl[p]->signal_epoch64[args.self_rank][0],
                                       target_epoch64,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                } else {
                    __hip_atomic_store(&args.peer_ctrl[p]->signal_epoch32[args.self_rank][0],
                                       target_epoch32,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            if (args.epoch_bits == 64u) {
                __hip_atomic_store(&args.my_ctrl->signal_epoch64[args.self_rank][0],
                                   target_epoch64,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            } else {
                __hip_atomic_store(&args.my_ctrl->signal_epoch32[args.self_rank][0],
                                   target_epoch32,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            __hip_atomic_store(&args.my_ctrl->phase,
                               static_cast<uint32_t>(McuP2pRankPhase::SignalWritten),
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }

        const uint64_t wait_t0 = p2p_wall_clock64();
        uint32_t polls = 0u;
        uint32_t aborted = 0u;
        McuP2pStatus abort_status = McuP2pStatus::Ok;
        for (uint32_t p = 0u; p < args.tp_ranks && p < kMcuP2pMaxRanks; ++p) {
            if (p == args.self_rank && do_send) continue;
            while (true) {
                bool reached = false;
                if (args.epoch_bits == 64u) {
                    const uint64_t seen = __hip_atomic_load(
                        &args.my_ctrl->signal_epoch64[p][0],
                        __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    reached = mcu_p2p_gen_reached64(seen, target_epoch64);
                } else {
                    const uint32_t seen = __hip_atomic_load(
                        &args.my_ctrl->signal_epoch32[p][0],
                        __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                    reached = mcu_p2p_gen_reached32(seen, target_epoch32);
                }
                if (reached) break;
                if ((polls & kMcuP2pAbortCheckMask) == 0u && p2p_check_abort_observed(args)) {
                    aborted = 1u;
                    abort_status = McuP2pStatus::Aborted;
                    break;
                }
                ++polls;
                if (polls >= args.timeout_poll_limit) {
                    aborted = 1u;
                    abort_status = McuP2pStatus::Timeout;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            if (aborted != 0u) break;
        }
        if (aborted == 0u && p2p_check_abort_observed(args)) {
            aborted = 1u;
            abort_status = McuP2pStatus::Aborted;
        }
        wait_ticks_acc += (p2p_wall_clock64() - wait_t0);
        if (aborted != 0u) {
            s_aborted = 1u;
            p2p_propagate_abort(args, abort_status, polls);
        } else {
            s_aborted = 0u;
        }
    }
    __syncthreads();
    if (s_aborted != 0u) return 1u;

    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    auto* dst4 = static_cast<uint4*>(dst_ptr);
    for (uint32_t v = tid; v < vec_count; v += kMcuP2pThreads) {
        uint4 acc = src4[v];
        for (uint32_t p = 0u; p < args.tp_ranks && p < kMcuP2pMaxRanks; ++p) {
            if (p == args.self_rank) continue;
            const uint64_t recv_byte_off =
                (static_cast<uint64_t>(slot) * static_cast<uint64_t>(args.tp_ranks) +
                 static_cast<uint64_t>(p)) *
                static_cast<uint64_t>(args.slot_stride_bytes);
            const auto* peer_in = reinterpret_cast<const uint4*>(
                static_cast<const uint8_t*>(args.my_comm_buf) + recv_byte_off);
            const uint4 pv = p2p_ld128_sys(peer_in + v);
            acc = p2p_add_u4_typed(acc, pv, args.dtype);
        }
        dst4[v] = acc;
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();

    if (tid == 0u) {
        __hip_atomic_store(&args.my_ctrl->phase,
                           static_cast<uint32_t>(McuP2pRankPhase::ReduceDone),
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        args.my_ctrl->last_epoch32 = target_epoch32;
        args.my_ctrl->last_epoch64 = target_epoch64;
    }
    return 0u;
}

__device__ __forceinline__ bool p2p_worker_grid_barrier(
    const McuP2pOverlapWorkerArgs& args, uint64_t& local_epoch, uint32_t num_blocks,
    uint32_t tid, uint32_t& aborted) noexcept {
    auto* ctrl = args.my_ctrl;
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    if (tid == 0u) {
        const uint64_t target = ++local_epoch;
        const uint64_t old = __hip_atomic_fetch_add(
            &ctrl->worker_grid_arrival, 1ull, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (old == target * static_cast<uint64_t>(num_blocks) - 1ull) {
            __hip_atomic_store(&ctrl->worker_grid_epoch, target,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            uint32_t polls = 0u;
            while (__hip_atomic_load(&ctrl->worker_grid_epoch,
                                     __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < target) {
                if ((polls & kMcuP2pAbortCheckMask) == 0u &&
                    __hip_atomic_load(&ctrl->abort_flag, __ATOMIC_ACQUIRE,
                                      __HIP_MEMORY_SCOPE_SYSTEM) != 0u) break;
                if (++polls >= args.timeout_poll_limit) {
                    __hip_atomic_store(&ctrl->abort_flag, 1u, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        aborted = __hip_atomic_load(&ctrl->abort_flag, __ATOMIC_ACQUIRE,
                                    __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    return aborted == 0u;
}

__device__ __forceinline__ float p2p_wave_reduce_sum(float v) noexcept {
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        v += __shfl_down(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float p2p_wave_reduce_max(float v) noexcept {
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        v = fmaxf(v, __shfl_down(v, off, 32));
    }
    return v;
}

__device__ __forceinline__ void p2p_unpack_u4_bf16x8(uint4 v, float& a0, float& a1,
                                                      float& a2, float& a3,
                                                      float& a4, float& a5,
                                                      float& a6, float& a7) noexcept {
    a0 = p2p_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
    a1 = p2p_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u));
    a2 = p2p_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
    a3 = p2p_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u));
    a4 = p2p_bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
    a5 = p2p_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u));
    a6 = p2p_bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
    a7 = p2p_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u));
}

__device__ __forceinline__ void p2p_fma_u4_bf16x8(uint4 v, float w,
                                                   float& a0, float& a1, float& a2, float& a3,
                                                   float& a4, float& a5, float& a6, float& a7) noexcept {
    a0 = __fmaf_rn(w, p2p_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)), a0);
    a1 = __fmaf_rn(w, p2p_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u)), a1);
    a2 = __fmaf_rn(w, p2p_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)), a2);
    a3 = __fmaf_rn(w, p2p_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u)), a3);
    a4 = __fmaf_rn(w, p2p_bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu)), a4);
    a5 = __fmaf_rn(w, p2p_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u)), a5);
    a6 = __fmaf_rn(w, p2p_bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu)), a6);
    a7 = __fmaf_rn(w, p2p_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u)), a7);
}

__device__ __forceinline__ uint4 p2p_pack_u4_bf16x8(float a0, float a1, float a2, float a3,
                                                     float a4, float a5, float a6, float a7) noexcept {
    return make_uint4(
        static_cast<uint32_t>(p2p_f32_to_bf16(a0)) | (static_cast<uint32_t>(p2p_f32_to_bf16(a1)) << 16u),
        static_cast<uint32_t>(p2p_f32_to_bf16(a2)) | (static_cast<uint32_t>(p2p_f32_to_bf16(a3)) << 16u),
        static_cast<uint32_t>(p2p_f32_to_bf16(a4)) | (static_cast<uint32_t>(p2p_f32_to_bf16(a5)) << 16u),
        static_cast<uint32_t>(p2p_f32_to_bf16(a6)) | (static_cast<uint32_t>(p2p_f32_to_bf16(a7)) << 16u));
}

__device__ __forceinline__ uint4 p2p_apply_u4_bf16x8(
    uint4 raw_v,
    float y0, float y1, float y2, float y3, float y4, float y5, float y6, float y7,
    float inj) noexcept {
    const float r0 = __fmaf_rn(inj, y0, p2p_bf16_to_f32(static_cast<uint16_t>(raw_v.x & 0xFFFFu)));
    const float r1 = __fmaf_rn(inj, y1, p2p_bf16_to_f32(static_cast<uint16_t>(raw_v.x >> 16u)));
    const float r2 = __fmaf_rn(inj, y2, p2p_bf16_to_f32(static_cast<uint16_t>(raw_v.y & 0xFFFFu)));
    const float r3 = __fmaf_rn(inj, y3, p2p_bf16_to_f32(static_cast<uint16_t>(raw_v.y >> 16u)));
    const float r4 = __fmaf_rn(inj, y4, p2p_bf16_to_f32(static_cast<uint16_t>(raw_v.z & 0xFFFFu)));
    const float r5 = __fmaf_rn(inj, y5, p2p_bf16_to_f32(static_cast<uint16_t>(raw_v.z >> 16u)));
    const float r6 = __fmaf_rn(inj, y6, p2p_bf16_to_f32(static_cast<uint16_t>(raw_v.w & 0xFFFFu)));
    const float r7 = __fmaf_rn(inj, y7, p2p_bf16_to_f32(static_cast<uint16_t>(raw_v.w >> 16u)));
    return p2p_pack_u4_bf16x8(r0, r1, r2, r3, r4, r5, r6, r7);
}

__device__ __forceinline__ void p2p_accum_sq_u4(uint4 v, float& s0, float& s1) noexcept {
    const float f0 = p2p_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu));
    const float f1 = p2p_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u));
    const float f2 = p2p_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu));
    const float f3 = p2p_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u));
    const float f4 = p2p_bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu));
    const float f5 = p2p_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u));
    const float f6 = p2p_bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu));
    const float f7 = p2p_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u));
    s0 = __fmaf_rn(f0, f0, s0);
    s1 = __fmaf_rn(f1, f1, s1);
    s0 = __fmaf_rn(f2, f2, s0);
    s1 = __fmaf_rn(f3, f3, s1);
    s0 = __fmaf_rn(f4, f4, s0);
    s1 = __fmaf_rn(f5, f5, s1);
    s0 = __fmaf_rn(f6, f6, s0);
    s1 = __fmaf_rn(f7, f7, s1);
}

__device__ __forceinline__ uint4 p2p_norm_u4_bf16x8(uint4 v, uint4 w, float inv) noexcept {
    const float n0 = (p2p_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)) * inv) *
                     (1.0f + p2p_bf16_to_f32(static_cast<uint16_t>(w.x & 0xFFFFu)));
    const float n1 = (p2p_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u)) * inv) *
                     (1.0f + p2p_bf16_to_f32(static_cast<uint16_t>(w.x >> 16u)));
    const float n2 = (p2p_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)) * inv) *
                     (1.0f + p2p_bf16_to_f32(static_cast<uint16_t>(w.y & 0xFFFFu)));
    const float n3 = (p2p_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u)) * inv) *
                     (1.0f + p2p_bf16_to_f32(static_cast<uint16_t>(w.y >> 16u)));
    const float n4 = (p2p_bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu)) * inv) *
                     (1.0f + p2p_bf16_to_f32(static_cast<uint16_t>(w.z & 0xFFFFu)));
    const float n5 = (p2p_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u)) * inv) *
                     (1.0f + p2p_bf16_to_f32(static_cast<uint16_t>(w.z >> 16u)));
    const float n6 = (p2p_bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu)) * inv) *
                     (1.0f + p2p_bf16_to_f32(static_cast<uint16_t>(w.w & 0xFFFFu)));
    const float n7 = (p2p_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u)) * inv) *
                     (1.0f + p2p_bf16_to_f32(static_cast<uint16_t>(w.w >> 16u)));
    return p2p_pack_u4_bf16x8(n0, n1, n2, n3, n4, n5, n6, n7);
}

__device__ __forceinline__ float p2p_max_abs_u4(uint4 v) noexcept {
    float m = fabsf(p2p_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)));
    m = fmaxf(m, fabsf(p2p_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u))));
    m = fmaxf(m, fabsf(p2p_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu))));
    m = fmaxf(m, fabsf(p2p_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u))));
    m = fmaxf(m, fabsf(p2p_bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu))));
    m = fmaxf(m, fabsf(p2p_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u))));
    m = fmaxf(m, fabsf(p2p_bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu))));
    m = fmaxf(m, fabsf(p2p_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u))));
    return m;
}

__device__ __forceinline__ void p2p_accum_scaled_sq_u4(
    uint4 v, float scale, float& s0, float& s1) noexcept {
    const float f0 = p2p_bf16_to_f32(static_cast<uint16_t>(v.x & 0xFFFFu)) / scale;
    const float f1 = p2p_bf16_to_f32(static_cast<uint16_t>(v.x >> 16u)) / scale;
    const float f2 = p2p_bf16_to_f32(static_cast<uint16_t>(v.y & 0xFFFFu)) / scale;
    const float f3 = p2p_bf16_to_f32(static_cast<uint16_t>(v.y >> 16u)) / scale;
    const float f4 = p2p_bf16_to_f32(static_cast<uint16_t>(v.z & 0xFFFFu)) / scale;
    const float f5 = p2p_bf16_to_f32(static_cast<uint16_t>(v.z >> 16u)) / scale;
    const float f6 = p2p_bf16_to_f32(static_cast<uint16_t>(v.w & 0xFFFFu)) / scale;
    const float f7 = p2p_bf16_to_f32(static_cast<uint16_t>(v.w >> 16u)) / scale;
    s0 = __fmaf_rn(f0, f0, s0);
    s1 = __fmaf_rn(f1, f1, s1);
    s0 = __fmaf_rn(f2, f2, s0);
    s1 = __fmaf_rn(f3, f3, s1);
    s0 = __fmaf_rn(f4, f4, s0);
    s1 = __fmaf_rn(f5, f5, s1);
    s0 = __fmaf_rn(f6, f6, s0);
    s1 = __fmaf_rn(f7, f7, s1);
}

template <McuP2pFusionMode kMode, bool kHasMoe>
__device__ __forceinline__ void p2p_tp2_fused_body(const McuP2pTp2FusedArgs& args) noexcept {
    const uint32_t row = blockIdx.x;
    if (row >= args.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t col = tid * 8u;
    const bool active = (col < args.hidden);
    const uint32_t peer_rank = args.self_rank ^ 1u;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_aborted;
    __shared__ float s_weight[kMcuP2pMaxMoeTopK];
    __shared__ int32_t s_row[kMcuP2pMaxMoeTopK];
    __shared__ float wave_sums[kMcuP2pMaxHc][8];
    __shared__ float s_inv[kMcuP2pMaxHc];
    __shared__ uint32_t s_rescale[kMcuP2pMaxHc];
    __shared__ float s_scale;

    if (tid == 0u) {
        const uint32_t prev = __hip_atomic_load(
            args.my_seq + row, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const uint32_t next = prev + 1u;
        s_seq = next;
        s_aborted = (args.aborted != nullptr &&
                     __hip_atomic_load(args.aborted, __ATOMIC_ACQUIRE,
                                       __HIP_MEMORY_SCOPE_SYSTEM) != 0u)
            ? 1u : 0u;
    }
    if constexpr (kHasMoe) {
        if (args.moe_include_experts != 0u && tid < args.moe_top_k && tid < kMcuP2pMaxMoeTopK) {
            const uint32_t idx = row * args.moe_top_k + tid;
            s_weight[tid] = args.moe_sel_weight[idx];
            s_row[tid] = args.moe_slot_row_of[idx];
        }
        __syncthreads();
        if (args.moe_include_experts != 0u && tid == 0u) {
            for (uint32_t i = 1u; i < args.moe_top_k; ++i) {
                const int32_t key = s_row[i];
                const float weight = s_weight[i];
                uint32_t j = i;
                while (j != 0u && s_row[j - 1u] > key) {
                    s_row[j] = s_row[j - 1u];
                    s_weight[j] = s_weight[j - 1u];
                    --j;
                }
                s_row[j] = key;
                s_weight[j] = weight;
            }
        }
    }
    __syncthreads();
    if (s_aborted != 0u) return;

    const uint32_t seq = s_seq;
    const uint32_t slot = seq & 3u;

    uint4 local_u4 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        if constexpr (kHasMoe) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            if (args.moe_include_experts != 0u) {
                const auto* expert_out = static_cast<const uint16_t*>(args.moe_expert_output);
                for (uint32_t j = 0u; j < args.moe_top_k && j < kMcuP2pMaxMoeTopK; ++j) {
                    const int32_t er = s_row[j];
                    if (er < 0) continue;
                    const uint4 v = *reinterpret_cast<const uint4*>(
                        expert_out + static_cast<size_t>(er) * args.moe_expert_row_stride + col);
                    p2p_fma_u4_bf16x8(v, s_weight[j], a0, a1, a2, a3, a4, a5, a6, a7);
                }
            }
            if (args.moe_shared_output != nullptr) {
                float gate = 0.0f;
                if (args.moe_gate_bf16 != 0u) {
                    const auto* gp = static_cast<const uint16_t*>(args.moe_shared_gate_weight);
                    gate = p2p_bf16_to_f32(gp[static_cast<size_t>(row) * args.moe_shared_gate_row_stride]);
                } else {
                    const auto* gp = static_cast<const float*>(args.moe_shared_gate_weight);
                    gate = gp[static_cast<size_t>(row) * args.moe_shared_gate_row_stride];
                }
                if (args.moe_gate_sigmoid != 0u) {
                    gate = 1.0f / (1.0f + __expf(-gate));
                }
                const auto* shared_out = static_cast<const uint16_t*>(args.moe_shared_output);
                const uint4 sv = *reinterpret_cast<const uint4*>(
                    shared_out + static_cast<size_t>(row) * args.moe_shared_row_stride + col);
                p2p_fma_u4_bf16x8(sv, gate, a0, a1, a2, a3, a4, a5, a6, a7);
            }
            local_u4 = p2p_pack_u4_bf16x8(a0, a1, a2, a3, a4, a5, a6, a7);
        } else {
            const auto* own_row =
                static_cast<const uint16_t*>(args.own) + static_cast<size_t>(row) * args.own_stride;
            local_u4 = *reinterpret_cast<const uint4*>(own_row + col);
        }

        const uint64_t send_u4_off =
            static_cast<uint64_t>(slot) * args.inbox_slot_stride_u4 +
            static_cast<uint64_t>(args.self_rank) * args.inbox_rank_stride_u4 +
            static_cast<uint64_t>(row) * args.inbox_row_stride_u4 + tid;
        p2p_st128_sys(static_cast<uint4*>(args.peer_inbox) + send_u4_off, local_u4);
        p2p_wait_stores();
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    __syncthreads();

    if (tid == 0u) {
        const uint64_t flag_idx =
            ((static_cast<uint64_t>(row) * 4u + slot) * 2u + args.self_rank) * 16u;
        __hip_atomic_store(args.peer_flags + flag_idx, seq,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    uint4 rv0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rv1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rv2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rv3 = make_uint4(0u, 0u, 0u, 0u);
    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;

    if constexpr (kMode == McuP2pFusionMode::ResidualAdd) {
        if (active) {
            const auto* raw_row =
                static_cast<const uint16_t*>(args.raw) + static_cast<size_t>(row) * args.raw_stride;
            rv0 = *reinterpret_cast<const uint4*>(raw_row + col);
        }
    } else if constexpr (kMode == McuP2pFusionMode::HyperApply ||
                         kMode == McuP2pFusionMode::HyperApplyRmsNorm) {
        const auto* inj_row =
            static_cast<const uint16_t*>(args.injection) +
            static_cast<size_t>(row) * args.injection_stride;
        inj0 = p2p_bf16_to_f32(inj_row[0]);
        inj1 = p2p_bf16_to_f32(inj_row[1]);
        inj2 = p2p_bf16_to_f32(inj_row[2]);
        inj3 = p2p_bf16_to_f32(inj_row[3]);
        if (active) {
            const auto* raw_row =
                static_cast<const uint16_t*>(args.raw) + static_cast<size_t>(row) * args.raw_stride;
            rv0 = *reinterpret_cast<const uint4*>(raw_row + static_cast<size_t>(0u) * args.hidden + col);
            rv1 = *reinterpret_cast<const uint4*>(raw_row + static_cast<size_t>(1u) * args.hidden + col);
            rv2 = *reinterpret_cast<const uint4*>(raw_row + static_cast<size_t>(2u) * args.hidden + col);
            rv3 = *reinterpret_cast<const uint4*>(raw_row + static_cast<size_t>(3u) * args.hidden + col);
        }
    }

    if (tid == 0u) {
        const uint64_t wait_idx =
            ((static_cast<uint64_t>(row) * 4u + slot) * 2u + peer_rank) * 16u;
        uint32_t polls = 0u;
        while (true) {
            const uint32_t seen = __hip_atomic_load(
                args.my_flags + wait_idx, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            if (seen == seq) break;
            if ((polls & kMcuP2pAbortCheckMask) == 0u && args.aborted != nullptr &&
                __hip_atomic_load(args.aborted, __ATOMIC_ACQUIRE,
                                  __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                s_aborted = 1u;
                break;
            }
            ++polls;
            if (polls >= args.timeout_poll_limit) {
                if (args.aborted != nullptr) {
                    __hip_atomic_store(args.aborted, 1u,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                s_aborted = 1u;
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        if (args.aborted != nullptr && __hip_atomic_load(
                args.aborted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            s_aborted = 1u;
        }
        if (s_aborted == 0u) {
            __hip_atomic_store(args.my_seq + row, seq,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    __syncthreads();
    if (s_aborted != 0u) return;

    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    float y4 = 0.0f, y5 = 0.0f, y6 = 0.0f, y7 = 0.0f;
    if (active) {
        p2p_unpack_u4_bf16x8(local_u4, y0, y1, y2, y3, y4, y5, y6, y7);
        const uint64_t recv_u4_off =
            static_cast<uint64_t>(slot) * args.inbox_slot_stride_u4 +
            static_cast<uint64_t>(peer_rank) * args.inbox_rank_stride_u4 +
            static_cast<uint64_t>(row) * args.inbox_row_stride_u4 + tid;
        const uint4 pv = p2p_ld128_sys(
            static_cast<const uint4*>(args.my_inbox) + recv_u4_off);
        p2p_fma_u4_bf16x8(pv, 1.0f, y0, y1, y2, y3, y4, y5, y6, y7);
    }

    if constexpr (kMode == McuP2pFusionMode::Plain) {
        if (active) {
            auto* dst_row =
                static_cast<uint16_t*>(args.plain_out) + static_cast<size_t>(row) * args.own_stride;
            *reinterpret_cast<uint4*>(dst_row + col) =
                p2p_pack_u4_bf16x8(y0, y1, y2, y3, y4, y5, y6, y7);
        }
    } else if constexpr (kMode == McuP2pFusionMode::ResidualAdd) {
        if (active) {
            p2p_fma_u4_bf16x8(rv0, 1.0f, y0, y1, y2, y3, y4, y5, y6, y7);
            auto* dst_row =
                static_cast<uint16_t*>(args.out) + static_cast<size_t>(row) * args.output_stride;
            *reinterpret_cast<uint4*>(dst_row + col) =
                p2p_pack_u4_bf16x8(y0, y1, y2, y3, y4, y5, y6, y7);
        }
    } else {
        auto* apply_row =
            static_cast<uint16_t*>(args.out) + static_cast<size_t>(row) * args.output_stride;
        float s00 = 0.0f, s01 = 0.0f;
        float s10 = 0.0f, s11 = 0.0f;
        float s20 = 0.0f, s21 = 0.0f;
        float s30 = 0.0f, s31 = 0.0f;
        if (active) {
            rv0 = p2p_apply_u4_bf16x8(rv0, y0, y1, y2, y3, y4, y5, y6, y7, inj0);
            rv1 = p2p_apply_u4_bf16x8(rv1, y0, y1, y2, y3, y4, y5, y6, y7, inj1);
            rv2 = p2p_apply_u4_bf16x8(rv2, y0, y1, y2, y3, y4, y5, y6, y7, inj2);
            rv3 = p2p_apply_u4_bf16x8(rv3, y0, y1, y2, y3, y4, y5, y6, y7, inj3);
            *reinterpret_cast<uint4*>(apply_row + static_cast<size_t>(0u) * args.hidden + col) = rv0;
            *reinterpret_cast<uint4*>(apply_row + static_cast<size_t>(1u) * args.hidden + col) = rv1;
            *reinterpret_cast<uint4*>(apply_row + static_cast<size_t>(2u) * args.hidden + col) = rv2;
            *reinterpret_cast<uint4*>(apply_row + static_cast<size_t>(3u) * args.hidden + col) = rv3;
            if constexpr (kMode == McuP2pFusionMode::HyperApplyRmsNorm) {
                p2p_accum_sq_u4(rv0, s00, s01);
                p2p_accum_sq_u4(rv1, s10, s11);
                p2p_accum_sq_u4(rv2, s20, s21);
                p2p_accum_sq_u4(rv3, s30, s31);
            }
        }

        if constexpr (kMode == McuP2pFusionMode::HyperApplyRmsNorm) {
            const uint32_t lane = tid & 31u;
            const uint32_t wave = tid >> 5u;
            const float w0 = p2p_wave_reduce_sum(s00 + s01);
            const float w1 = p2p_wave_reduce_sum(s10 + s11);
            const float w2 = p2p_wave_reduce_sum(s20 + s21);
            const float w3 = p2p_wave_reduce_sum(s30 + s31);
            if (lane == 0u) {
                wave_sums[0][wave] = w0;
                wave_sums[1][wave] = w1;
                wave_sums[2][wave] = w2;
                wave_sums[3][wave] = w3;
            }
            __syncthreads();
            if (wave == 0u) {
#pragma unroll
                for (uint32_t h = 0u; h < kMcuP2pMaxHc; ++h) {
                    float total = (lane < 8u) ? wave_sums[h][lane] : 0.0f;
                    total = p2p_wave_reduce_sum(total);
                    if (lane == 0u) {
                        const float mean = total / static_cast<float>(args.hidden);
                        const bool needs = isinf(total) ||
                            (args.eps < FLT_MIN && total < FLT_MIN * static_cast<float>(args.hidden));
                        s_rescale[h] = needs ? 1u : 0u;
                        s_inv[h] = rsqrtf(mean + args.eps);
                    }
                }
            }
            __syncthreads();

            const uint32_t any_rescale =
                s_rescale[0] | s_rescale[1] | s_rescale[2] | s_rescale[3];
            if (__builtin_expect(any_rescale != 0u, 0)) {
                for (uint32_t h = 0u; h < kMcuP2pMaxHc; ++h) {
                    if (s_rescale[h] == 0u) continue;
                    const uint4 cur = (h == 0u) ? rv0 : (h == 1u ? rv1 : (h == 2u ? rv2 : rv3));
                    const float lmax = active ? p2p_max_abs_u4(cur) : 0.0f;
                    const float wmax = p2p_wave_reduce_max(lmax);
                    if (lane == 0u) wave_sums[0][wave] = wmax;
                    __syncthreads();
                    if (wave == 0u) {
                        float m = (lane < 8u) ? wave_sums[0][lane] : 0.0f;
                        m = p2p_wave_reduce_max(m);
                        if (lane == 0u) s_scale = fmaxf(m, sqrtf(args.eps));
                    }
                    __syncthreads();
                    const float max_abs = s_scale;
                    if (isfinite(max_abs) && max_abs > 0.0f) {
                        float ss0 = 0.0f, ss1 = 0.0f;
                        if (active) p2p_accum_scaled_sq_u4(cur, max_abs, ss0, ss1);
                        const float ws = p2p_wave_reduce_sum(ss0 + ss1);
                        if (lane == 0u) wave_sums[0][wave] = ws;
                        __syncthreads();
                        if (wave == 0u) {
                            float stotal = (lane < 8u) ? wave_sums[0][lane] : 0.0f;
                            stotal = p2p_wave_reduce_sum(stotal);
                            if (lane == 0u) {
                                const float seps = (args.eps / max_abs) / max_abs;
                                s_inv[h] = rsqrtf(stotal / static_cast<float>(args.hidden) + seps) /
                                           max_abs;
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            if (active) {
                auto* norm_row =
                    static_cast<uint16_t*>(args.norm_out) +
                    static_cast<size_t>(row) * args.norm_output_stride;
                const auto* weight_base = static_cast<const uint16_t*>(args.norm_weight);
                const uint4 w0v = *reinterpret_cast<const uint4*>(
                    weight_base + static_cast<size_t>(0u) * args.hidden + col);
                const uint4 w1v = *reinterpret_cast<const uint4*>(
                    weight_base + static_cast<size_t>(1u) * args.hidden + col);
                const uint4 w2v = *reinterpret_cast<const uint4*>(
                    weight_base + static_cast<size_t>(2u) * args.hidden + col);
                const uint4 w3v = *reinterpret_cast<const uint4*>(
                    weight_base + static_cast<size_t>(3u) * args.hidden + col);
                *reinterpret_cast<uint4*>(norm_row + static_cast<size_t>(0u) * args.hidden + col) =
                    p2p_norm_u4_bf16x8(rv0, w0v, s_inv[0]);
                *reinterpret_cast<uint4*>(norm_row + static_cast<size_t>(1u) * args.hidden + col) =
                    p2p_norm_u4_bf16x8(rv1, w1v, s_inv[1]);
                *reinterpret_cast<uint4*>(norm_row + static_cast<size_t>(2u) * args.hidden + col) =
                    p2p_norm_u4_bf16x8(rv2, w2v, s_inv[2]);
                *reinterpret_cast<uint4*>(norm_row + static_cast<size_t>(3u) * args.hidden + col) =
                    p2p_norm_u4_bf16x8(rv3, w3v, s_inv[3]);
            }
        }
    }
}

}

extern "C" __global__ __launch_bounds__(256, 1) void shelf_gpu_mcu_p2p_allreduce_burst(
    McuP2pAllReduceArgs args) {
    if (blockIdx.x != 0u) return;
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_aborted;
    if (tid == 0u) s_aborted = 0u;
    __syncthreads();

    if (!mcu_p2p_valid_tp_ranks(args.tp_ranks) || args.self_rank >= args.tp_ranks ||
        args.buffer_slots == 0u || args.my_ctrl == nullptr || args.my_comm_buf == nullptr ||
        args.local_src == nullptr || args.local_dst == nullptr || args.timeout_poll_limit == 0u) {
        if (tid == 0u && args.my_ctrl != nullptr) {
            __hip_atomic_store(&args.my_ctrl->status,
                               static_cast<uint32_t>(McuP2pStatus::InvalidArgs),
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }

    const uint64_t t_start = (tid == 0u) ? p2p_wall_clock64() : 0ull;
    uint64_t wait_ticks_acc = 0ull;
    uint32_t completed = 0u;

    for (uint32_t r = 0u; r < args.num_rounds; ++r) {
        const uint32_t cur_epoch32 = args.start_epoch32 + r;
        const uint32_t target_epoch32 = cur_epoch32 + 1u;
        const uint64_t cur_epoch64 = args.start_epoch64 + static_cast<uint64_t>(r);
        const uint64_t target_epoch64 = cur_epoch64 + 1ull;
        const uint32_t slot = mcu_p2p_slot_for_epoch(
            args.epoch_bits == 64u ? cur_epoch64 : static_cast<uint64_t>(cur_epoch32),
            args.buffer_slots);
        const void* src_ptr =
            (args.iterative_inplace != 0u && r > 0u) ? args.local_dst : args.local_src;

        const uint32_t aborted = p2p_execute_one_round(
            args, src_ptr, args.local_dst, target_epoch32, target_epoch64, slot,
            tid, s_aborted, wait_ticks_acc);
        if (aborted != 0u) {
            if (tid == 0u) {
                args.my_ctrl->rounds_completed = completed;
                args.my_ctrl->total_wait_ticks = wait_ticks_acc;
                args.my_ctrl->total_comm_ticks = p2p_wall_clock64() - t_start;
            }
            return;
        }
        ++completed;
    }

    if (tid == 0u) {
        args.my_ctrl->rounds_completed = completed;
        args.my_ctrl->total_wait_ticks = wait_ticks_acc;
        args.my_ctrl->total_comm_ticks = p2p_wall_clock64() - t_start;
        __hip_atomic_store(&args.my_ctrl->status,
                           static_cast<uint32_t>(McuP2pStatus::Ok),
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void shelf_gpu_mcu_p2p_persistent_daemon(
    McuP2pAllReduceArgs args) {
    if (blockIdx.x != 0u) return;
    const uint32_t tid = threadIdx.x;
    __shared__ uint32_t s_cmd;
    __shared__ uint32_t s_aborted;

    if (!mcu_p2p_valid_tp_ranks(args.tp_ranks) || args.self_rank >= args.tp_ranks ||
        args.buffer_slots < 2u || args.my_ctrl == nullptr || args.my_comm_buf == nullptr ||
        args.local_src == nullptr || args.local_dst == nullptr || args.timeout_poll_limit == 0u) {
        if (tid == 0u && args.my_ctrl != nullptr) {
            __hip_atomic_store(&args.my_ctrl->status,
                               static_cast<uint32_t>(McuP2pStatus::InvalidArgs),
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }

    if (tid == 0u) {
        s_cmd = 0u;
        s_aborted = 0u;
        __hip_atomic_store(&args.my_ctrl->mcu_started_flag, 1u,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
    __syncthreads();

    uint64_t wait_ticks_acc = 0ull;
    uint64_t comm_ticks_acc = 0ull;
    uint32_t completed = 0u;
    uint32_t cur_epoch32 = args.start_epoch32;
    uint64_t cur_epoch64 = args.start_epoch64;

    while (args.num_rounds == 0u || completed < args.num_rounds) {
        const uint32_t target_epoch32 = cur_epoch32 + 1u;
        const uint64_t target_epoch64 = cur_epoch64 + 1ull;

        if (tid == 0u) {
            uint32_t polls = 0u;
            uint32_t cmd = 0u;
            while (true) {
                const uint32_t ready = __hip_atomic_load(
                    &args.my_ctrl->worker_ready_epoch,
                    __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (mcu_p2p_gen_reached32(ready, target_epoch32)) {
                    cmd = 1u;
                    break;
                }
                if ((polls & kMcuP2pAbortCheckMask) == 0u) {
                    if (__hip_atomic_load(&args.my_ctrl->mcu_stop_flag,
                                          __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                        cmd = 2u;
                        break;
                    }
                    if (p2p_check_abort_observed(args)) {
                        cmd = 3u;
                        break;
                    }
                }
                ++polls;
                if (polls >= args.timeout_poll_limit) {
                    cmd = 4u;
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            s_cmd = cmd;
            if (cmd == 3u) {
                p2p_propagate_abort(args, McuP2pStatus::Aborted, polls);
            } else if (cmd == 4u) {
                p2p_propagate_abort(args, McuP2pStatus::Timeout, polls);
            }
        }
        __syncthreads();
        if (s_cmd != 1u) {
            if (tid == 0u) {
                args.my_ctrl->rounds_completed = completed;
                args.my_ctrl->total_wait_ticks = wait_ticks_acc;
                args.my_ctrl->total_comm_ticks = comm_ticks_acc;
                if (s_cmd == 2u) {
                    __hip_atomic_store(&args.my_ctrl->status,
                                       static_cast<uint32_t>(McuP2pStatus::Ok),
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            return;
        }
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);

        const uint64_t round_t0 = (tid == 0u) ? p2p_wall_clock64() : 0ull;
        const uint32_t slot = mcu_p2p_slot_for_epoch(
            args.epoch_bits == 64u ? cur_epoch64 : static_cast<uint64_t>(cur_epoch32),
            args.buffer_slots);
        const uint32_t aborted = p2p_execute_one_round(
            args, args.local_src, args.local_dst, target_epoch32, target_epoch64, slot,
            tid, s_aborted, wait_ticks_acc);
        if (aborted != 0u) {
            if (tid == 0u) {
                args.my_ctrl->rounds_completed = completed;
                args.my_ctrl->total_wait_ticks = wait_ticks_acc;
                args.my_ctrl->total_comm_ticks = comm_ticks_acc;
            }
            return;
        }
        if (tid == 0u) {
            comm_ticks_acc += (p2p_wall_clock64() - round_t0);
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&args.my_ctrl->mcu_reduce_done_epoch,
                               target_epoch32,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        cur_epoch32 = target_epoch32;
        cur_epoch64 = target_epoch64;
        ++completed;
    }

    if (tid == 0u) {
        args.my_ctrl->rounds_completed = completed;
        args.my_ctrl->total_wait_ticks = wait_ticks_acc;
        args.my_ctrl->total_comm_ticks = comm_ticks_acc;
        __hip_atomic_store(&args.my_ctrl->status,
                           static_cast<uint32_t>(McuP2pStatus::Ok),
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

extern "C" __global__ __launch_bounds__(256, 1) void shelf_gpu_mcu_p2p_overlap_worker(
    McuP2pOverlapWorkerArgs args) {
    const uint32_t tid = threadIdx.x;
    const uint32_t bid = blockIdx.x;
    const uint32_t nblocks = gridDim.x;
    const uint32_t gtid = bid * kMcuP2pThreads + tid;
    const uint32_t gstride = nblocks * kMcuP2pThreads;
    if (args.my_ctrl == nullptr || args.partial_init == nullptr ||
        args.partial_buf == nullptr || args.reduced_buf == nullptr ||
        args.local_branch_buf == nullptr || args.combined_out == nullptr) {
        return;
    }

    __shared__ uint32_t s_aborted;
    uint64_t local_grid_epoch = __hip_atomic_load(
        &args.my_ctrl->worker_grid_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    const uint64_t total_t0 = (bid == 0u && tid == 0u) ? p2p_wall_clock64() : 0ull;
    uint64_t branch_ticks_acc = 0ull;
    uint64_t wait_ticks_acc = 0ull;

    const auto* init_bf16 = static_cast<const uint16_t*>(args.partial_init);
    auto* partial_bf16 = static_cast<uint16_t*>(args.partial_buf);
    const auto* reduced_bf16 = static_cast<const uint16_t*>(args.reduced_buf);
    auto* branch_bf16 = static_cast<uint16_t*>(args.local_branch_buf);
    auto* combined_bf16 = static_cast<uint16_t*>(args.combined_out);

    for (uint32_t r = 0u; r < args.num_rounds; ++r) {
        const uint32_t target_epoch = args.start_epoch32 + r + 1u;
        const float round_bias = static_cast<float>(r & 7u) * 0.0625f;

        for (uint32_t i = gtid; i < args.element_count; i += gstride) {
            const float base_v = p2p_bf16_to_f32(init_bf16[i]);
            partial_bf16[i] = p2p_f32_to_bf16(base_v + round_bias);
        }
        if (!p2p_worker_grid_barrier(args, local_grid_epoch, nblocks, tid, s_aborted)) break;

        if (bid == 0u && tid == 0u) {
            __hip_atomic_store(&args.my_ctrl->worker_ready_epoch, target_epoch,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }

        auto wait_mcu_done = [&]() -> bool {
            if (bid == 0u && tid == 0u) {
                const uint64_t wt0 = p2p_wall_clock64();
                uint32_t polls = 0u;
                while (true) {
                    const uint32_t done = __hip_atomic_load(
                        &args.my_ctrl->mcu_reduce_done_epoch,
                        __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                    if (mcu_p2p_gen_reached32(done, target_epoch)) break;
                    if ((polls & kMcuP2pAbortCheckMask) == 0u &&
                        __hip_atomic_load(&args.my_ctrl->abort_flag,
                                          __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
                        break;
                    }
                    ++polls;
                    if (polls >= args.timeout_poll_limit) {
                        __hip_atomic_store(&args.my_ctrl->abort_flag, 1u,
                                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
                wait_ticks_acc += (p2p_wall_clock64() - wt0);
            }
            return !p2p_worker_grid_barrier(args, local_grid_epoch, nblocks, tid, s_aborted);
        };

        if (args.overlap_enabled == 0u) {
            if (wait_mcu_done()) break;
        }

        const uint64_t bt0 = (bid == 0u && tid == 0u) ? p2p_wall_clock64() : 0ull;
        for (uint32_t i = gtid; i < args.element_count; i += gstride) {
            float x = p2p_bf16_to_f32(init_bf16[i]) * 0.5f + round_bias;
            float y = x;
            for (uint32_t it = 0u; it < args.branch_iters; ++it) {
                const float g = y / (1.0f + __expf(-y));
                y = __fmaf_rn(g, 0.03125f, x * 0.96875f);
            }
            branch_bf16[i] = p2p_f32_to_bf16(y);
        }
        if (!p2p_worker_grid_barrier(args, local_grid_epoch, nblocks, tid, s_aborted)) break;
        if (bid == 0u && tid == 0u) {
            branch_ticks_acc += (p2p_wall_clock64() - bt0);
        }

        if (args.overlap_enabled != 0u) {
            if (wait_mcu_done()) break;
        }

        for (uint32_t i = gtid; i < args.element_count; i += gstride) {
            const float sum_v =
                p2p_bf16_to_f32(reduced_bf16[i]) + p2p_bf16_to_f32(branch_bf16[i]);
            combined_bf16[i] = p2p_f32_to_bf16(sum_v);
        }
        if (!p2p_worker_grid_barrier(args, local_grid_epoch, nblocks, tid, s_aborted)) break;
    }

    if (bid == 0u && tid == 0u) {
        const uint64_t total_ticks = p2p_wall_clock64() - total_t0;
        args.my_ctrl->total_overlap_ticks = total_ticks;
        if (args.worker_branch_ticks_out != nullptr) *args.worker_branch_ticks_out = branch_ticks_acc;
        if (args.worker_wait_ticks_out != nullptr) *args.worker_wait_ticks_out = wait_ticks_acc;
        if (args.worker_total_ticks_out != nullptr) *args.worker_total_ticks_out = total_ticks;
    }
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_p2p_tp2_fused_plain(
    McuP2pTp2FusedArgs args) {
    if (args.has_moe_combine != 0u) {
        p2p_tp2_fused_body<McuP2pFusionMode::Plain, true>(args);
    } else {
        p2p_tp2_fused_body<McuP2pFusionMode::Plain, false>(args);
    }
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_p2p_tp2_fused_residual(
    McuP2pTp2FusedArgs args) {
    if (args.has_moe_combine != 0u) {
        p2p_tp2_fused_body<McuP2pFusionMode::ResidualAdd, true>(args);
    } else {
        p2p_tp2_fused_body<McuP2pFusionMode::ResidualAdd, false>(args);
    }
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_p2p_tp2_fused_hyper(
    McuP2pTp2FusedArgs args) {
    if (args.has_moe_combine != 0u) {
        p2p_tp2_fused_body<McuP2pFusionMode::HyperApply, true>(args);
    } else {
        p2p_tp2_fused_body<McuP2pFusionMode::HyperApply, false>(args);
    }
}

extern "C" __global__ __launch_bounds__(256) void shelf_gpu_mcu_p2p_tp2_fused_hyper_rmsnorm(
    McuP2pTp2FusedArgs args) {
    if (args.has_moe_combine != 0u) {
        p2p_tp2_fused_body<McuP2pFusionMode::HyperApplyRmsNorm, true>(args);
    } else {
        p2p_tp2_fused_body<McuP2pFusionMode::HyperApplyRmsNorm, false>(args);
    }
}

#if !defined(SHELF_GPU_MCU_HSACO)

static bool aligned_vector(const void* p) noexcept {
    return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u;
}

static bool valid_collective(const McuP2pAllReduceArgs& a) noexcept {
    if (!mcu_p2p_valid_tp_ranks(a.tp_ranks) || a.self_rank >= a.tp_ranks ||
        a.buffer_slots < 2u || (a.buffer_slots & (a.buffer_slots - 1u)) != 0u ||
        (a.epoch_bits != 32u && a.epoch_bits != 64u) ||
        (a.epoch_bits == 32u && a.num_rounds >= kMcuP2pGenWrapHalf32) ||
        a.dtype > static_cast<uint32_t>(McuP2pDType::F32) || a.timeout_poll_limit == 0u ||
        a.my_ctrl == nullptr || !aligned_vector(a.my_comm_buf) ||
        !aligned_vector(a.local_src) || !aligned_vector(a.local_dst) ||
        (a.slot_stride_bytes & 15u) != 0u ||
        a.slot_stride_bytes > SIZE_MAX / a.buffer_slots / a.tp_ranks) return false;
    const uint64_t bytes = static_cast<uint64_t>(a.element_count) *
        (a.dtype == static_cast<uint32_t>(McuP2pDType::F32) ? 4u : 2u);
    if (bytes == 0u || (bytes & 15u) != 0u || bytes > a.slot_stride_bytes) return false;
    for (uint32_t p = 0u; p < a.tp_ranks; ++p) {
        if (p != a.self_rank &&
            (!aligned_vector(a.peer_comm_buf[p]) || a.peer_ctrl[p] == nullptr)) return false;
    }
    return true;
}

Status launch_mcu_p2p_allreduce_burst(const McuP2pAllReduceArgs& args, hipStream_t stream) {
    if (!valid_collective(args) || args.num_rounds == 0u) {
        return Status::invalid_argument("invalid McuP2pAllReduceArgs", __FILE__, __LINE__);
    }
    shelf_gpu_mcu_p2p_allreduce_burst<<<1u, kMcuP2pThreads, 0u, stream>>>(args);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("launch_mcu_p2p_allreduce_burst", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status launch_mcu_p2p_persistent_daemon(const McuP2pAllReduceArgs& args, hipStream_t stream) {
    if (!valid_collective(args)) {
        return Status::invalid_argument("invalid persistent daemon McuP2pAllReduceArgs",
                                        __FILE__, __LINE__);
    }
    shelf_gpu_mcu_p2p_persistent_daemon<<<1u, kMcuP2pThreads, 0u, stream>>>(args);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("launch_mcu_p2p_persistent_daemon", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status launch_mcu_p2p_overlap_worker(
    const McuP2pOverlapWorkerArgs& args, uint32_t worker_blocks, hipStream_t stream) {
    if (worker_blocks == 0u || worker_blocks > 62u || args.my_ctrl == nullptr ||
        args.self_rank >= kMcuP2pMaxRanks || args.num_rounds == 0u ||
        args.num_rounds >= kMcuP2pGenWrapHalf32 || args.timeout_poll_limit == 0u ||
        args.element_count == 0u || args.element_count > kMcuP2pMaxRows * kMcuP2pHidden ||
        (args.element_count & 7u) != 0u ||
        args.dtype != static_cast<uint32_t>(McuP2pDType::BF16) || args.partial_init == nullptr ||
        args.partial_buf == nullptr || args.reduced_buf == nullptr ||
        args.local_branch_buf == nullptr || args.combined_out == nullptr) {
        return Status::invalid_argument("invalid McuP2pOverlapWorkerArgs", __FILE__, __LINE__);
    }
    shelf_gpu_mcu_p2p_overlap_worker<<<worker_blocks, kMcuP2pThreads, 0u, stream>>>(args);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("launch_mcu_p2p_overlap_worker", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status launch_mcu_p2p_tp2_fused_bf16(const McuP2pTp2FusedArgs& args, hipStream_t stream) {
    if (args.rows == 0u || args.rows > kMcuP2pMaxRows ||
        args.hidden == 0u || args.hidden > kMcuP2pHidden || (args.hidden & 7u) != 0u ||
        args.self_rank >= 2u || !aligned_vector(args.my_inbox) || !aligned_vector(args.peer_inbox) ||
        args.inbox_row_stride_u4 < args.hidden / 8u ||
        args.inbox_rank_stride_u4 < uint64_t{args.rows} * args.inbox_row_stride_u4 ||
        args.inbox_slot_stride_u4 < 2ull * args.inbox_rank_stride_u4 ||
        args.my_flags == nullptr || args.peer_flags == nullptr || args.aborted == nullptr ||
        args.my_seq == nullptr || args.timeout_poll_limit == 0u) {
        return Status::invalid_argument("invalid McuP2pTp2FusedArgs", __FILE__, __LINE__);
    }
    const auto mode = static_cast<McuP2pFusionMode>(args.mode);
    const auto row_ok = [](const void* ptr, uint32_t stride, uint32_t width) {
        return aligned_vector(ptr) && stride >= width && (stride & 7u) == 0u;
    };
    const bool hyper = mode == McuP2pFusionMode::HyperApply ||
                       mode == McuP2pFusionMode::HyperApplyRmsNorm;
    const uint32_t width = args.hidden * (hyper ? kMcuP2pMaxHc : 1u);
    if ((!args.has_moe_combine && !row_ok(args.own, args.own_stride, args.hidden)) ||
        (args.has_moe_combine &&
         (args.moe_top_k == 0u || args.moe_top_k > kMcuP2pMaxMoeTopK ||
          (args.moe_include_experts &&
           (!args.moe_sel_weight || !args.moe_slot_row_of ||
            !row_ok(args.moe_expert_output, args.moe_expert_row_stride, args.hidden))) ||
          (args.moe_shared_output &&
           (!args.moe_shared_gate_weight || args.moe_shared_gate_row_stride == 0u ||
            !row_ok(args.moe_shared_output, args.moe_shared_row_stride, args.hidden))))) ||
        (mode == McuP2pFusionMode::Plain && !row_ok(args.plain_out, args.own_stride, width)) ||
        (mode != McuP2pFusionMode::Plain &&
         (!row_ok(args.raw, args.raw_stride, width) || !row_ok(args.out, args.output_stride, width))) ||
        (hyper && (!args.injection || args.injection_stride < kMcuP2pMaxHc)) ||
        (mode == McuP2pFusionMode::HyperApplyRmsNorm &&
         (!aligned_vector(args.norm_weight) || !row_ok(args.norm_out, args.norm_output_stride, width)))) {
        return Status::invalid_argument("invalid TP=2 fusion layout", __FILE__, __LINE__);
    }
    if (mode == McuP2pFusionMode::Plain) {
        shelf_gpu_mcu_p2p_tp2_fused_plain<<<args.rows, kMcuP2pThreads, 0u, stream>>>(args);
    } else if (mode == McuP2pFusionMode::ResidualAdd) {
        shelf_gpu_mcu_p2p_tp2_fused_residual<<<args.rows, kMcuP2pThreads, 0u, stream>>>(args);
    } else if (mode == McuP2pFusionMode::HyperApply) {
        if (args.hc != kMcuP2pMaxHc) {
            return Status::unsupported("McuP2pTp2Fused HyperApply requires hc == 4",
                                       __FILE__, __LINE__);
        }
        shelf_gpu_mcu_p2p_tp2_fused_hyper<<<args.rows, kMcuP2pThreads, 0u, stream>>>(args);
    } else if (mode == McuP2pFusionMode::HyperApplyRmsNorm) {
        if (args.hc != kMcuP2pMaxHc) {
            return Status::unsupported("McuP2pTp2Fused HyperApplyRmsNorm requires hc == 4",
                                       __FILE__, __LINE__);
        }
        shelf_gpu_mcu_p2p_tp2_fused_hyper_rmsnorm<<<args.rows, kMcuP2pThreads, 0u, stream>>>(args);
    } else {
        return Status::invalid_argument("unknown McuP2pFusionMode", __FILE__, __LINE__);
    }
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("launch_mcu_p2p_tp2_fused_bf16", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

#endif

}
