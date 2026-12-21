#pragma once

#include <hip/hip_runtime.h>
#include <shelf/components/gpu_mcu/generated/verified_control_plane.h>

#include <cstddef>
#include <cstdint>

namespace shelf::runtime::gpu_mcu {

constexpr uint32_t kMcuChainRecOffset =
    verified::kVerifiedMcuChainRecOffset;
constexpr uint64_t kMcuChainMagic = 0x5053434841494E31ull;
constexpr uint64_t kMcuChainCheckSalt = 0x9E3779B97F4A7C15ull;
constexpr uint32_t kMcuChainDefaultMaxRows = 32u;

constexpr uint32_t kMcuChainFastPolls = 8u;
constexpr uint32_t kMcuChainTinyGridBlocks = 16u;
constexpr uint32_t kMcuChainSmallGridBlocks = 64u;

struct alignas(16) McuChainRec {
    uint64_t magic = 0;
    uint64_t target = 0;
    uint64_t* ctr = nullptr;
    uint64_t check = 0;
};

static_assert(sizeof(McuChainRec) == verified::kVerifiedMcuChainRecBytes);
static_assert(alignof(McuChainRec) == verified::kVerifiedMcuChainRecAlign);
static_assert((kMcuChainRecOffset % alignof(McuChainRec)) == 0u);
static_assert(kMcuChainRecOffset + sizeof(McuChainRec) == verified::kVerifiedMcuChainSlotMinStride);
static_assert(offsetof(McuChainRec, magic) == 0 && offsetof(McuChainRec, target) == 8);
static_assert(offsetof(McuChainRec, ctr) == 16 && offsetof(McuChainRec, check) == 24);

__host__ __device__ inline uint64_t mcu_chain_compute_check(
    uint64_t magic,
    uint64_t target,
    const uint64_t* ctr) noexcept {
    return magic ^ target ^ reinterpret_cast<uintptr_t>(ctr) ^ kMcuChainCheckSalt;
}

__host__ __device__ constexpr bool mcu_chain_pending(uint64_t completed, uint64_t target) noexcept {
    return verified::mcuChainPending(completed, target);
}

#if defined(__HIP_DEVICE_COMPILE__)

__device__ __forceinline__ const McuChainRec* mcu_chain_rec_ptr() noexcept {
    return reinterpret_cast<const McuChainRec*>(
        static_cast<const char*>(__builtin_amdgcn_kernarg_segment_ptr()) +
        kMcuChainRecOffset);
}

__device__ __forceinline__ bool mcu_chain_valid(const McuChainRec* r) noexcept {
    return r->magic == kMcuChainMagic &&
           r->ctr != nullptr &&
           r->check == mcu_chain_compute_check(r->magic, r->target, r->ctr);
}

template <bool UsesScalarDataCache = true>
__device__ __forceinline__ void mcu_chain_wait() noexcept {
    const McuChainRec* r = mcu_chain_rec_ptr();
    if (!mcu_chain_valid(r)) return;
    if (threadIdx.x == 0u && threadIdx.y == 0u && threadIdx.z == 0u) {
        const uint32_t nblk = gridDim.x * gridDim.y * gridDim.z;
        uint32_t polls = 0u;
        while (mcu_chain_pending(__hip_atomic_load(r->ctr, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT), r->target)) {
            if (polls < kMcuChainFastPolls || nblk <= kMcuChainTinyGridBlocks) {
                __builtin_amdgcn_s_sleep(1);
            } else if (nblk <= kMcuChainSmallGridBlocks) {
                __builtin_amdgcn_s_sleep(4);
            } else {
                __builtin_amdgcn_s_sleep(16);
            }
            ++polls;
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    if constexpr (UsesScalarDataCache) {
        asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
    }
#endif
}

__device__ __forceinline__ void mcu_chain_done() noexcept {
    const McuChainRec* r = mcu_chain_rec_ptr();
    if (!mcu_chain_valid(r)) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0u && threadIdx.y == 0u && threadIdx.z == 0u) {
        __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
    }
}

template <bool UsesScalarDataCache = false>
__device__ __forceinline__ void mcu_chain_wait_1d() noexcept {
    const McuChainRec* r = mcu_chain_rec_ptr();
    if (!mcu_chain_valid(r)) return;
    if (threadIdx.x == 0u) {
        const uint32_t nblk = gridDim.x;
        uint32_t polls = 0u;
        while (mcu_chain_pending(__hip_atomic_load(r->ctr, __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_AGENT), r->target)) {
            if (polls < kMcuChainFastPolls || nblk <= kMcuChainTinyGridBlocks) {
                __builtin_amdgcn_s_sleep(1);
            } else if (nblk <= kMcuChainSmallGridBlocks) {
                __builtin_amdgcn_s_sleep(4);
            } else {
                __builtin_amdgcn_s_sleep(16);
            }
            ++polls;
        }
    }
    __syncthreads();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#if defined(__GFX12__)
    if constexpr (UsesScalarDataCache) {
        asm volatile("s_dcache_inv\n\ts_wait_kmcnt 0x0" ::: "memory");
    }
#endif
}

__device__ __forceinline__ void mcu_chain_done_1d() noexcept {
    const McuChainRec* r = mcu_chain_rec_ptr();
    if (!mcu_chain_valid(r)) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0u) {
        __hip_atomic_fetch_add(r->ctr, 1ull, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
    }
}

#endif

}
