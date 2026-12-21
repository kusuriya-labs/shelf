#pragma once
#include <shelf/kernels/fused/qwen4_flashnext/megakernel.h>
#include <shelf/kernels/fused/detail/qsa_common.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/rotg4_far_lru_device.h>
#include <shelf/kernels/fused/exl3/group_body.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/runtime/program/device_program.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace shelf::kernel::flashnext_detail {

using namespace exl3_detail;
using namespace exl3_detail::mul24;
namespace rot = detail::rotg4;

using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x4_t = float __attribute__((ext_vector_type(4)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using short2_t = short __attribute__((ext_vector_type(2)));
using short4_t = short __attribute__((ext_vector_type(4)));
using short8_t = short __attribute__((ext_vector_type(8)));
using bf16x2_t = __bf16 __attribute__((ext_vector_type(2)));
template <typename T>
using GlobalPtr = T __attribute__((address_space(1)))*;
template <typename T>
using ConstGlobalPtr = const T __attribute__((address_space(1)))*;

template <typename T>
__device__ __forceinline__ ConstGlobalPtr<T> as_global(const T* p) {
    return (ConstGlobalPtr<T>)(p);
}

template <typename T>
__device__ __forceinline__ GlobalPtr<T> as_global(T* p) {
    return (GlobalPtr<T>)(p);
}

__device__ __forceinline__ uint32_t uniform_u32(uint32_t v) {
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ bool uniform_bool(bool v) {
    return __builtin_amdgcn_readfirstlane(v ? 1u : 0u) != 0u;
}

__device__ __forceinline__ uint32_t scalar_live_u32(uint32_t v) {
    asm volatile("" : "+v"(v));
    return __builtin_amdgcn_readfirstlane(v);
}

__device__ __forceinline__ uint32_t vector_live_u32(uint32_t v) {
    asm volatile("" : "+v"(v));
    return v;
}

__device__ __forceinline__ uint2 load_g_u2(ConstGlobalPtr<uint8_t> p) {
    const u32x2_t v = *reinterpret_cast<ConstGlobalPtr<u32x2_t>>(p);
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ uint32_t load_nt_u32(ConstGlobalPtr<uint32_t> p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ uint2 load_nt_u2(ConstGlobalPtr<uint8_t> p) {
    const u32x2_t v = __builtin_nontemporal_load(reinterpret_cast<ConstGlobalPtr<u32x2_t>>(p));
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ uint4 load_nt_u4(const uint4* p) {
    const u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_t*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ short8_t load_nt_s8(ConstGlobalPtr<bf16_t> p) {
    return __builtin_nontemporal_load(reinterpret_cast<ConstGlobalPtr<short8_t>>(p));
}

__device__ __forceinline__ float4 load_nt_f4(ConstGlobalPtr<float4> p) {
    const f32x4_t v = __builtin_nontemporal_load((ConstGlobalPtr<f32x4_t>)(p));
    return make_float4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void store_nt_f4(GlobalPtr<float4> p, float4 v) {
    const f32x4_t fv{v.x, v.y, v.z, v.w};
    __builtin_nontemporal_store(fv, (GlobalPtr<f32x4_t>)(p));
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

constexpr uint32_t kGrid = kQwen4FlashNextGrid;

__device__ __forceinline__ uint32_t active_grid_size() {
#if defined(SHELF_GPU_MCU_HSACO)
    return __builtin_amdgcn_readfirstlane(gridDim.x);
#else
    return kGrid;
#endif
}
constexpr uint32_t kThreads = kQwen4FlashNextThreads;
constexpr uint32_t kH = kQwen4FlashNextHidden;
constexpr uint32_t kHc = kQwen4FlashNextHc;
constexpr uint32_t kW = kQwen4FlashNextWidth;
constexpr uint32_t kLow = kQwen4FlashNextLowrank;
constexpr uint32_t kE = kQwen4FlashNextExperts;
constexpr uint32_t kTopK = kQwen4FlashNextTopK;
constexpr uint32_t kI = kQwen4FlashNextMoeInter;
constexpr uint32_t kGdnRep = kQwen4FlashNextGdnRepeat;

constexpr uint32_t kRotG4PartialFloats = 258u;
constexpr quantization::WeightFormat kEncBf16 = quantization::WeightFormat::Bf16;
constexpr quantization::WeightFormat kEncInt8W32 = quantization::WeightFormat::Int8W32;

__device__ __forceinline__ bool is_hc_fast_enc(quantization::WeightFormat fmt) noexcept {
    return fmt == kEncBf16 || fmt == kEncInt8W32;
}

enum GemmMode : uint8_t {
    kGemmNone = 0u,
    kGemmLinear = 1u,
    kGemmLinearPack = 2u,
    kGemmMoeSharedP1 = 3u,
    kGemmMoeP1 = 4u,
    kGemmMoeP2 = 5u,
};

struct alignas(16) FlashNextSharedMem {
    alignas(16) uint8_t args_buf[sizeof(Qwen4FlashNextMegakernelArgs)];
    alignas(16) uint8_t ld_buf[sizeof(Qwen4FlashNextLayerDesc)];
    uint64_t base_epoch;
#if defined(SHELF_GPU_MCU_HSACO)
    uint64_t tp_ar_target;
    uint64_t tp_ar_send_target;
    uint64_t tp_ar_peer_epoch;
#endif
    uint32_t cta_lds;
    uint32_t tile;
    uint32_t aborted;
#if defined(SHELF_GPU_MCU_HSACO)
    uint32_t cfg_w;
    uint32_t cfg_nb;
    uint32_t cfg_kc;
    uint32_t cfg_ks;
    uint32_t cfg_ln;
    uint32_t cfg_in_o;
    uint32_t cfg_out_o;
    uint32_t cfg_iter_end;
    uint32_t cfg_total_blk;
    uint32_t cfg_routed_stride;
    uint32_t cfg_p1_splits;
    uint32_t cfg_flags;
#endif
    int32_t sel_expert[kTopK];
    alignas(16) float red[256];
    union {
        struct {
            alignas(16) float accum[256];
            alignas(16) uint32_t shared_q_codes[640];
            float shared_q_scales[24];
        } exl3;
        struct {
            float4 kv[8][16];
            float4 sq[8][16];
            float kq[8];
            float d_t;
            float beta;
        } gdn;
        struct {
            float pooled_norm[128];
        } rope;
        struct {
            uint32_t hist[2048];
        } sel;
    } u;
};

static_assert(sizeof(FlashNextSharedMem) <= 16384u,
              "FlashNextSharedMem must stay within 16 KiB for gfx1201");

struct alignas(16) FlashNextVerifyQCache {
    alignas(16) uint32_t codes[2u * kQwen4FlashNextVerifyMaxM * 34u];
    float scales[2u * kQwen4FlashNextVerifyMaxM];
};

struct FlashNextVerifyRoutes {
    static constexpr uint32_t kMaxPairs = kQwen4FlashNextVerifyMaxM * kTopK;
    static constexpr uint32_t kGroups = (kMaxPairs + 31u) / 32u;
    uint32_t row_mask[kE];
    uint32_t first_pair[kE];
    uint32_t expert_rank[kE];
    uint32_t first_mask[kGroups];
    uint32_t group_base[kGroups];
    uint16_t pair_expert[kMaxPairs];
};

static_assert(kE == 2u * kThreads && kQwen4FlashNextVerifyMaxM == 16u);
static_assert(sizeof(FlashNextVerifyQCache) <= 8u * 16u * 36u * sizeof(bf16_t));

__device__ __forceinline__ void group_verify_routes(
    Qwen4FlashNextVerifyCtrl& ctrl, FlashNextVerifyRoutes& routes,
    const runtime::WeightSlot& gate_w, uint32_t rows, uint32_t tid) {
    routes.row_mask[tid] = 0u;
    routes.row_mask[tid + kThreads] = 0u;
    routes.first_pair[tid] = UINT32_MAX;
    routes.first_pair[tid + kThreads] = UINT32_MAX;
    if (tid < FlashNextVerifyRoutes::kGroups) routes.first_mask[tid] = 0u;
    __syncthreads();
    const uint32_t total_pairs = rows * kTopK;
    for (uint32_t idx = tid; idx < total_pairs; idx += kThreads) {
        const uint32_t m = idx / kTopK;
        const uint32_t eid = static_cast<uint32_t>(ctrl.sel_expert[m][idx % kTopK]);
        atomicOr(&routes.row_mask[eid], 1u << m);
        atomicMin(&routes.first_pair[eid], idx);
        routes.pair_expert[idx] = static_cast<uint16_t>(eid);
    }
    lds_barrier();
    for (uint32_t e = tid; e < kE; e += kThreads) {
        const uint32_t first = routes.first_pair[e];
        if (first != UINT32_MAX) {
            atomicOr(&routes.first_mask[first >> 5u], 1u << (first & 31u));
        }
    }
    lds_barrier();
    if (tid < 32u) {
        const uint32_t count =
            tid < FlashNextVerifyRoutes::kGroups ? __popc(routes.first_mask[tid]) : 0u;
        uint32_t prefix = count;
#pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t prev = __shfl_up(prefix, off, 32);
            if (tid >= off) prefix += prev;
        }
        if (tid < FlashNextVerifyRoutes::kGroups) routes.group_base[tid] = prefix - count;
        if (tid == FlashNextVerifyRoutes::kGroups - 1u) ctrl.unique_count = prefix;
    }
    lds_barrier();
    const uint32_t mod4 =
        (gate_w.format != kEncBf16) ? gate_w.payload.exl3.exl3_mod4_packed : 0u;
    const uint32_t default_nb = (gate_w.rows + 127u) >> 7u;
    for (uint32_t e = tid; e < kE; e += kThreads) {
        const uint32_t first = routes.first_pair[e];
        if (first != UINT32_MAX) {
            const uint32_t group = first >> 5u;
            const uint32_t before = (1u << (first & 31u)) - 1u;
            const uint32_t rank =
                routes.group_base[group] + __popc(routes.first_mask[group] & before);
            routes.expert_rank[e] = rank;
            ctrl.unique_expert_id[rank] = static_cast<int32_t>(e);
            ctrl.unique_pair_count[rank] = __popc(routes.row_mask[e]);
            ctrl.unique_blocks[rank] = (mod4 != 0u)
                ? ::shelf::quantization::exl3::exl3_mod4_expert_blocks(e, mod4)
                : default_nb;
        }
    }
    lds_barrier();
    for (uint32_t idx = tid; idx < total_pairs; idx += kThreads) {
        const uint32_t eid = routes.pair_expert[idx];
        const uint32_t m = idx / kTopK;
        const uint32_t rank = routes.expert_rank[eid];
        const uint32_t before = (1u << m) - 1u;
        const uint32_t pos = __popc(routes.row_mask[eid] & before);
        ctrl.unique_pair_m[rank][pos] = static_cast<uint8_t>(m);
        ctrl.unique_pair_k[rank][pos] = static_cast<uint8_t>(idx % kTopK);
    }
    __syncthreads();
    if (tid == 0u) {
        const uint32_t ucnt = ctrl.unique_count;
        uint32_t off = 0u;
        for (uint32_t u = 0u; u < ucnt; ++u) {
            ctrl.unique_block_off[u] = off;
            off += ctrl.unique_blocks[u];
        }
        ctrl.unique_block_off[ucnt] = off;
        ctrl.unique_total_blocks = off;
    }
    lds_barrier();
}

struct alignas(16) FlashNextVerifySharedMem {
    alignas(16) uint8_t args_buf[sizeof(Qwen4FlashNextMegakernelArgs)];
    alignas(16) uint8_t ld_buf[sizeof(Qwen4FlashNextLayerDesc)];
    uint64_t base_epoch;
    uint32_t cta_lds;
    uint32_t tile;
    uint32_t aborted;
#if defined(SHELF_GPU_MCU_HSACO)
    uint32_t cfg_w;
    uint32_t cfg_nb;
    uint32_t cfg_kc;
    uint32_t cfg_ks;
    uint32_t cfg_in_o;
    uint32_t cfg_out_o;
    uint32_t cfg_in_ms;
    uint32_t cfg_out_ms;
    uint32_t cfg_flags;
    uint32_t cfg_total_tasks;
    uint32_t cfg_p1_blk;
    uint32_t cfg_p1_sp;
#endif
    alignas(16) float red[256];
    union {
        struct {
            union {
                alignas(16) float accum[8u * 256u];
                alignas(16) bf16_t w_lds[8u * 16u * 36u];
                FlashNextVerifyQCache qcache;
            };
            uint32_t q_base_lds[kQwen4FlashNextVerifyMaxM];
            uint32_t out_off_lds[kQwen4FlashNextVerifyMaxM];
        } exl3;
        struct {
            float4 kv[8][16];
            float4 sq[8][16];
            float kq[8];
            float d_t;
            float beta;
        } gdn;
        struct {
            float pooled_norm[128];
        } rope;
        struct {
            uint32_t hist[2048];
        } sel;
        bf16_t idx_q[512];
        FlashNextVerifyRoutes routes;
    } u;
};

static_assert(sizeof(FlashNextVerifySharedMem) <= 16384u,
              "FlashNextVerifySharedMem must stay within 16 KiB for 2 blocks/CU on gfx1201");

__device__ __forceinline__ float bf16_ptr(const bf16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(p->data) << 16u);
}

__device__ __forceinline__ float bf16_short(short s) {
    return __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(s)) << 16u);
}

__device__ __forceinline__ bf16_t to_bf16(float x) {
    return bf16_t{static_cast<uint16_t>(__builtin_bit_cast(uint16_t, __float2bfloat16(x)))};
}

__device__ __forceinline__ void grid_barrier(Qwen4FlashNextCtrl* ctrl, uint64_t& base_epoch,
                                             uint32_t tid) {
#if defined(SHELF_GPU_MCU_HSACO)
    GlobalPtr<Qwen4FlashNextCtrl> gctrl = as_global(ctrl);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (tid == 0u) {
        const uint64_t next_epoch = base_epoch + 1ull;
        const uint64_t arrived =
            __scoped_atomic_fetch_add(&gctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1ull;
        if (arrived == next_epoch * static_cast<uint64_t>(active_grid_size())) {
            __scoped_atomic_store_n(&gctrl->flag, next_epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&gctrl->flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) != next_epoch) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        base_epoch = next_epoch;
    }
    lds_barrier();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
#else
    __syncthreads();
    if (tid == 0u) {
        const uint64_t arrived =
            __scoped_atomic_fetch_add(&ctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1ull;
        const uint64_t next_epoch = base_epoch + 1ull;
        if (arrived == next_epoch * static_cast<uint64_t>(kGrid)) {
            __scoped_atomic_store_n(&ctrl->flag, next_epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&ctrl->flag, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != next_epoch) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        base_epoch = next_epoch;
    }
    __syncthreads();
#endif
}

__device__ __forceinline__ void prefetch_weight_to_l3(
    const runtime::WeightSlot& w, uint32_t pf_cta, uint32_t pf_ctas, uint32_t tid,
    uint32_t& sink) {
    const uint8_t* ptr = nullptr;
    size_t bytes = 0u;
    if (w.format == kEncInt8W32) {
        ptr = static_cast<const uint8_t*>(w.payload.block.codes);
        bytes = static_cast<size_t>(w.rows) * static_cast<size_t>(w.k_padded ? w.k_padded : w.cols);
    } else if (w.format == kEncBf16) {
        ptr = static_cast<const uint8_t*>(w.payload.bf16.data);
        bytes = static_cast<size_t>(w.rows) * static_cast<size_t>(w.cols) * 2u;
    } else if (w.format == quantization::WeightFormat::Exl3Mul24 && w.payload.exl3.codes != nullptr &&
               w.experts <= 1u && w.payload.exl3.ka > 0u) {
        ptr = static_cast<const uint8_t*>(w.payload.exl3.codes);
        const uint32_t rate_x2 = 2u * w.payload.exl3.ka + static_cast<uint32_t>(w.payload.exl3.half_rate);
        bytes = static_cast<size_t>(w.rows >> 4u) * static_cast<size_t>(w.cols >> 4u) *
                static_cast<size_t>(rate_x2) * 16u;
    }
    if (ptr == nullptr || bytes < 128u) return;

    constexpr size_t kMaxPrefetchBytes = 512ull * 1024ull;
    if (bytes > kMaxPrefetchBytes) bytes = kMaxPrefetchBytes;
    const size_t total_lines = bytes >> 7u;
    const size_t stride_lines = static_cast<size_t>(pf_ctas) * kThreads;
    const size_t start_line = static_cast<size_t>(pf_cta) * kThreads + tid;
    ConstGlobalPtr<volatile uint32_t> base32 = as_global(reinterpret_cast<const uint32_t*>(ptr));
    for (size_t line = start_line; line < total_lines; line += stride_lines) {
        sink ^= base32[line * 32u];
    }
}

__device__ __forceinline__ void add_u4_bf16x8(uint4 pv, float yv[8]) {
    const uint32_t w[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
    for (uint32_t k = 0u; k < 4u; ++k) {
        yv[k * 2u + 0u] += __uint_as_float((w[k] & 0xFFFFu) << 16u);
        yv[k * 2u + 1u] += __uint_as_float(w[k] & 0xFFFF0000u);
    }
}

__device__ __forceinline__ uint4 pack_u4_bf16x8(const float yv[8]) {
    auto pack2 = [](float a, float b) -> uint32_t {
        return static_cast<uint32_t>(to_bf16(a).data) |
               (static_cast<uint32_t>(to_bf16(b).data) << 16u);
    };
    return make_uint4(pack2(yv[0], yv[1]), pack2(yv[2], yv[3]),
                      pack2(yv[4], yv[5]), pack2(yv[6], yv[7]));
}

inline bool valid_flashnext_launch(const Qwen4FlashNextMegakernelArgs& args) {
    if (args.kv_dtype != KVCacheDType::BF16 && args.kv_dtype != KVCacheDType::ROTG4 &&
        args.kv_dtype != KVCacheDType::FP8_E4M3) return false;
    if (args.tp_size == 1u) return args.tp_rank == 0u;
    if ((args.tp_size != 2u && args.tp_size != 4u) || args.tp_rank >= args.tp_size ||
        !args.fg4_seq || !args.fg4_aborted) {
        return false;
    }
    for (uint32_t r = 0u; r < args.tp_size; ++r) {
        if (!args.fg4_inbox[r] || !args.fg4_flags[r] ||
            (reinterpret_cast<uintptr_t>(args.fg4_inbox[r]) & 15u) != 0u) return false;
    }
    return true;
}

__device__ __forceinline__ uint32_t fn_ld32_sys(const uint32_t* p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    uint32_t v;
    asm volatile("global_load_b32 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0"
                 : "=v"(v) : "v"(p) : "memory");
    return v;
#else
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void fn_ld32x2_sys(
    const uint32_t* p0, const uint32_t* p1, uint32_t& o0, uint32_t& o1) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    uint32_t v0, v1;
    asm volatile(
        "global_load_b32 %0, %2, off scope:SCOPE_SYS\n\t"
        "global_load_b32 %1, %3, off scope:SCOPE_SYS\n\t"
        "s_wait_loadcnt 0"
        : "=&v"(v0), "=&v"(v1)
        : "v"(p0), "v"(p1)
        : "memory");
    o0 = v0;
    o1 = v1;
#else
    o0 = fn_ld32_sys(p0);
    o1 = fn_ld32_sys(p1);
#endif
}

__device__ __forceinline__ void fn_st32_sys(uint32_t* p, uint32_t v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("global_store_b32 %0, %1, off scope:SCOPE_SYS"
                 :: "v"(p), "v"(v) : "memory");
#else
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void fn_st128_sys(uint4* p, uint4 v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    u32x4_t vv = {v.x, v.y, v.z, v.w};
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" :: "v"(p), "v"(vv) : "memory");
#else
    uint64_t* const q = reinterpret_cast<uint64_t*>(p);
    __hip_atomic_store(q, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32u),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    __hip_atomic_store(q + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32u),
                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ uint4 fn_ld128_sys(const uint4* p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    u32x4_t vv;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0"
                 : "=v"(vv) : "v"(p) : "memory");
    return make_uint4(vv[0], vv[1], vv[2], vv[3]);
#else
    const uint64_t* const q = reinterpret_cast<const uint64_t*>(p);
    const uint64_t lo = __hip_atomic_load(q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    const uint64_t hi = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
    return make_uint4(static_cast<uint32_t>(lo), static_cast<uint32_t>(lo >> 32u),
                      static_cast<uint32_t>(hi), static_cast<uint32_t>(hi >> 32u));
#endif
}

__device__ __forceinline__ void fn_ld128x2_sys(
    const uint4* p0, const uint4* p1, uint4& o0, uint4& o1) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    u32x4_t v0, v1;
    asm volatile(
        "global_load_b128 %0, %2, off scope:SCOPE_SYS\n\t"
        "global_load_b128 %1, %3, off scope:SCOPE_SYS\n\t"
        "s_wait_loadcnt 0"
        : "=&v"(v0), "=&v"(v1)
        : "v"(p0), "v"(p1)
        : "memory");
    o0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
    o1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
#else
    o0 = fn_ld128_sys(p0);
    o1 = fn_ld128_sys(p1);
#endif
}

__device__ __forceinline__ void fn_ld128x3_sys(
    const uint4* p0, const uint4* p1, const uint4* p2,
    uint4& o0, uint4& o1, uint4& o2) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    u32x4_t v0, v1, v2;
    asm volatile(
        "global_load_b128 %0, %3, off scope:SCOPE_SYS\n\t"
        "global_load_b128 %1, %4, off scope:SCOPE_SYS\n\t"
        "global_load_b128 %2, %5, off scope:SCOPE_SYS\n\t"
        "s_wait_loadcnt 0"
        : "=&v"(v0), "=&v"(v1), "=&v"(v2)
        : "v"(p0), "v"(p1), "v"(p2)
        : "memory");
    o0 = make_uint4(v0[0], v0[1], v0[2], v0[3]);
    o1 = make_uint4(v1[0], v1[1], v1[2], v1[3]);
    o2 = make_uint4(v2[0], v2[1], v2[2], v2[3]);
#else
    o0 = fn_ld128_sys(p0);
    o1 = fn_ld128_sys(p1);
    o2 = fn_ld128_sys(p2);
#endif
}

__device__ __forceinline__ void fn_load_tp4_peers_u4(
    const uint4* my_inbox4, uint64_t base_slot_u4, uint64_t rank_stride_u4,
    uint32_t idx, uint32_t self_rank, uint4 loc,
    uint4& r0, uint4& r1, uint4& r2, uint4& r3) {
    const uint4* const b = my_inbox4 + base_slot_u4 + idx;
    const uint32_t rk0 = (self_rank == 0u) ? 1u : 0u;
    const uint32_t rk1 = (self_rank <= 1u) ? 2u : 1u;
    const uint32_t rk2 = (self_rank <= 2u) ? 3u : 2u;
    uint4 v0, v1, v2;
    fn_ld128x3_sys(b + static_cast<uint64_t>(rk0) * rank_stride_u4,
                   b + static_cast<uint64_t>(rk1) * rank_stride_u4,
                   b + static_cast<uint64_t>(rk2) * rank_stride_u4,
                   v0, v1, v2);
    r0 = (self_rank == 0u) ? loc : v0;
    r1 = (self_rank == 1u) ? loc : ((self_rank == 0u) ? v0 : v1);
    r2 = (self_rank == 2u) ? loc : ((self_rank < 2u) ? v1 : v2);
    r3 = (self_rank == 3u) ? loc : v2;
}

__device__ __forceinline__ void fn_wait_stores() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0" ::: "memory");
#else
    __threadfence_system();
#endif
}

__device__ __forceinline__ void fn_set_error_word(uint32_t* error_word,
                                                  runtime::ProgramStatus status) {
    if (error_word == nullptr) return;
    uint32_t err_ok = static_cast<uint32_t>(runtime::ProgramStatus::COMPLETE);
    uint32_t err_st = static_cast<uint32_t>(status);
    asm("" : "+v"(err_ok), "+v"(err_st));
    atomicCAS(error_word, err_ok, err_st);
}

#if defined(SHELF_GPU_MCU_HSACO)
__device__ __forceinline__ bool tp4_wait_aborted(
    const Qwen4FlashNextMegakernelArgs& args, uint32_t spin) {
    if (spin >= (1u << 25u)) {
        fn_st32_sys(args.fg4_aborted, 1u);
    } else if (fn_ld32_sys(args.fg4_aborted) == 0u) {
        return false;
    }
    fn_set_error_word(args.error_word, runtime::ProgramStatus::DISPATCH_FAILED);
    return true;
}

template <uint32_t kTpSize = 4u, typename SmemT>
__device__ __forceinline__ bool tp4_allreduce_bf16_rows(
    const Qwen4FlashNextMegakernelArgs& args,
    bf16_t* buf,
    float* out_f32_opt,
    uint32_t rows,
    uint32_t w_pf0,
    uint32_t w_pf1,
    uint64_t& next_epoch,
    SmemT& s,
    uint32_t cta,
    uint32_t tid) {
    if constexpr (kTpSize <= 1u) return true;
    static_assert(kH % 8u == 0u && kH / 8u <= 512u && kQwen4FlashNextVerifyMaxM <= 64u);
    constexpr uint32_t kRowU4 = kH / 8u;
    constexpr uint64_t kSlotStrideU4 = static_cast<uint64_t>(kTpSize) * 64ull * 512ull;
    constexpr uint64_t kRankStrideU4 = 64ull * 512ull;
    constexpr uint64_t kRowStrideU4 = 512ull;

    const uint32_t grid_n = active_grid_size();

    if (cta < rows) {
        const uint32_t row = cta;
        const uint32_t self_rank = args.tp_rank;
        if (tid == 0u) {
            s.tile = args.fg4_seq[row] + 1u;
            s.aborted = 0u;
        }
        __syncthreads();
        const uint32_t seq = s.tile;
        const uint32_t slot = seq & 3u;

        const uint4* src_row = reinterpret_cast<const uint4*>(buf + static_cast<size_t>(row) * kH);
        const uint64_t dst_base_u4 = static_cast<uint64_t>(slot) * kSlotStrideU4 +
                                     static_cast<uint64_t>(self_rank) * kRankStrideU4 +
                                     static_cast<uint64_t>(row) * kRowStrideU4;
        const uint4 local0 = src_row[tid];
        uint4 local1 = make_uint4(0u, 0u, 0u, 0u);
        if (tid + kThreads < kRowU4) {
            local1 = src_row[tid + kThreads];
        }
        if constexpr (kTpSize == 2u) {
            const uint32_t peer = self_rank ^ 1u;
            uint4* dst_peer = reinterpret_cast<uint4*>(args.fg4_inbox[peer]) + dst_base_u4;
            fn_st128_sys(dst_peer + tid, local0);
            if (tid + kThreads < kRowU4) {
                fn_st128_sys(dst_peer + tid + kThreads, local1);
            }
        } else {
#pragma clang loop unroll(disable)
            for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                if (rk == self_rank) continue;
                uint4* dst_peer = reinterpret_cast<uint4*>(args.fg4_inbox[rk]) + dst_base_u4;
                fn_st128_sys(dst_peer + tid, local0);
                if (tid + kThreads < kRowU4) {
                    fn_st128_sys(dst_peer + tid + kThreads, local1);
                }
            }
        }
        fn_wait_stores();
        __syncthreads();
        if (tid == 0u) {
            const uint64_t row_slot_base = (static_cast<uint64_t>(row) * 4u + slot) * kTpSize;
            const uint64_t send_flag_idx = (row_slot_base + self_rank) * 16u;
            if constexpr (kTpSize == 2u) {
                const uint32_t peer = self_rank ^ 1u;
                fn_st32_sys(args.fg4_flags[peer] + send_flag_idx, seq);
                fn_wait_stores();
                uint32_t spin = 0u;
                uint32_t* fptr = args.fg4_flags[self_rank] + (row_slot_base + peer) * 16u;
                while (fn_ld32_sys(fptr) != seq) {
                    if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                        s.aborted = 1u;
                        __scoped_atomic_store_n(&as_global(args.ctrl)->aborted, 1u,
                                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                    if (rk == self_rank) continue;
                    fn_st32_sys(args.fg4_flags[rk] + send_flag_idx, seq);
                }
                fn_wait_stores();
                uint32_t spin = 0u;
                uint32_t* my_flags = args.fg4_flags[self_rank];
#pragma clang loop unroll(disable)
                for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                    if (rk == self_rank) continue;
                    uint32_t* fptr = my_flags + (row_slot_base + rk) * 16u;
                    while (fn_ld32_sys(fptr) != seq) {
                        if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                            s.aborted = 1u;
                            __scoped_atomic_store_n(&as_global(args.ctrl)->aborted, 1u,
                                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                            break;
                        }
                        __builtin_amdgcn_s_sleep(1);
                    }
                    if (s.aborted != 0u) break;
                }
            }
            if (s.aborted == 0u) {
                args.fg4_seq[row] = seq;
            }
        }
        __syncthreads();
        if (s.aborted == 0u) {
            const uint4* my_inbox4 = reinterpret_cast<const uint4*>(args.fg4_inbox[self_rank]);
            const uint64_t base_slot_u4 = static_cast<uint64_t>(slot) * kSlotStrideU4 +
                                          static_cast<uint64_t>(row) * kRowStrideU4;
            auto store_reduced = [&](uint32_t idx, const float yv[8]) {
                if (out_f32_opt != nullptr) {
                    float4* dst4 = reinterpret_cast<float4*>(
                        out_f32_opt + static_cast<size_t>(row) * kH + idx * 8u);
                    dst4[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
                    dst4[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
                } else {
                    uint4* dst_row = reinterpret_cast<uint4*>(buf + static_cast<size_t>(row) * kH);
                    dst_row[idx] = pack_u4_bf16x8(yv);
                }
            };
            if constexpr (kTpSize == 2u) {
                const uint32_t peer = self_rank ^ 1u;
                const uint4* peer_base =
                    my_inbox4 + base_slot_u4 + static_cast<uint64_t>(peer) * kRankStrideU4;
                if (tid + kThreads < kRowU4) {
                    uint4 pv0, pv1;
                    fn_ld128x2_sys(peer_base + tid, peer_base + tid + kThreads, pv0, pv1);
                    float yv0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    add_u4_bf16x8(local0, yv0);
                    add_u4_bf16x8(pv0, yv0);
                    store_reduced(tid, yv0);
                    float yv1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    add_u4_bf16x8(local1, yv1);
                    add_u4_bf16x8(pv1, yv1);
                    store_reduced(tid + kThreads, yv1);
                } else {
                    const uint4 pv0 = fn_ld128_sys(peer_base + tid);
                    float yv0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    add_u4_bf16x8(local0, yv0);
                    add_u4_bf16x8(pv0, yv0);
                    store_reduced(tid, yv0);
                }
            } else {
                auto reduce_u4_tp4 = [&](uint32_t idx, uint4 loc) {
                    uint4 r0, r1, r2, r3;
                    fn_load_tp4_peers_u4(my_inbox4, base_slot_u4, kRankStrideU4,
                                         idx, self_rank, loc, r0, r1, r2, r3);
                    float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    add_u4_bf16x8(r0, yv);
                    add_u4_bf16x8(r1, yv);
                    add_u4_bf16x8(r2, yv);
                    add_u4_bf16x8(r3, yv);
                    store_reduced(idx, yv);
                };
                reduce_u4_tp4(tid, local0);
                if (tid + kThreads < kRowU4) reduce_u4_tp4(tid + kThreads, local1);
            }
        }
    } else if (args.prefetch_enabled != 0u && cta >= rows) {
        const uint32_t pf_ctas = grid_n - rows;
        uint32_t pf_cta = cta - rows;
        asm("" : "+v"(pf_cta));
        uint32_t sink = 0u;
        if (w_pf0 != runtime::kNoWeight) {
            prefetch_weight_to_l3(args.weights[w_pf0], pf_cta, pf_ctas, tid, sink);
        }
        (void)w_pf1;
        if (cta == grid_n - 1u && tid == 0u) {
            args.ctrl->prefetch_sink = sink;
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
    return __scoped_atomic_load_n(&as_global(args.ctrl)->aborted, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u;
}

template <typename SharedT>
__device__ __forceinline__ void rmsnorm_2560_from_regs(
    const float xv0[4], const float xv1[4], const float xv2[2],
    short4_t wv0, short4_t wv1, short2_t wv2,
    bf16_t* normed, uint32_t b0, uint32_t b1, uint32_t b2,
    float eps, SharedT& s, uint32_t tid);

template <bool kDoMoeCombine, uint32_t kTpSize = 4u>
__device__ __forceinline__ bool tp4_allreduce_m1_hyper_apply_rmsnorm(
    const Qwen4FlashNextMegakernelArgs& args,
    bf16_t* sublayer,
    const bf16_t* routed_out,
    const bf16_t* shared_out,
    bool has_shared,
    const bf16_t* h_cur,
    bf16_t* h_nxt,
    bf16_t* wide_out_opt,
    const bf16_t* inj,
    const bf16_t* norm_w,
    bf16_t* normed_out,
    uint32_t w_pf0,
    uint64_t& next_epoch,
    FlashNextSharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    static_assert(kH % 8u == 0u && kH / 8u <= 512u && kQwen4FlashNextVerifyMaxM <= 64u);
    constexpr uint32_t kRowU4 = kH / 8u;
    constexpr uint32_t kSendCtas = 10u;
    constexpr uint32_t kWordsPerCta = kRowU4 / kSendCtas;
    static_assert(kSendCtas * kWordsPerCta == kRowU4 && kWordsPerCta == 32u);
    constexpr uint64_t kSlotStrideU4 = static_cast<uint64_t>(kTpSize) * 64ull * 512ull;
    constexpr uint64_t kRankStrideU4 = 64ull * 512ull;

    float* const ar_f32 =
        reinterpret_cast<float*>(args.scratch + kQwen4FlashNextScratchOffYprime);

    if (tid == 0u) {
        s.tp_ar_send_target += static_cast<uint64_t>(kSendCtas);
        s.tp_ar_peer_epoch += 1ull;
    }

    if (cta < kSendCtas) {
        const uint32_t self_rank = args.tp_rank;
        if (tid == 0u) {
            s.tile = args.fg4_seq[0] + 1u;
            s.aborted = 0u;
        }
        __syncthreads();
        const uint32_t seq = s.tile;
        const uint32_t slot = seq & 3u;
        const uint64_t row_slot_base = static_cast<uint64_t>(slot) * kTpSize;
        const uint32_t word_idx = cta * kWordsPerCta + tid;
        uint4 local0 = make_uint4(0u, 0u, 0u, 0u);

        if (tid < kWordsPerCta) {
            if constexpr (kDoMoeCombine) {
                const float sg = has_shared
                    ? (1.0f / (1.0f + __expf(-args.ctrl->shared_logit)))
                    : 0.0f;
                const uint32_t f0 = word_idx * 8u;
                float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                for (uint32_t ls = 0u; ls < kTopK; ++ls) {
                    const float sw = args.ctrl->sel_weight[ls];
                    const short8_t rv = *reinterpret_cast<const short8_t*>(
                        routed_out + ls * kH + f0);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        yv[j] = __fmaf_rn(sw, bf16_short(rv[j]), yv[j]);
                }
                if (has_shared) {
                    const short8_t sv = *reinterpret_cast<const short8_t*>(shared_out + f0);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        yv[j] = __fmaf_rn(sg, bf16_short(sv[j]), yv[j]);
                }
                local0 = pack_u4_bf16x8(yv);
            } else {
                local0 = reinterpret_cast<const uint4*>(sublayer)[word_idx];
            }
            const uint64_t dst_base_u4 = static_cast<uint64_t>(slot) * kSlotStrideU4 +
                                         static_cast<uint64_t>(self_rank) * kRankStrideU4;
            if constexpr (kTpSize == 2u) {
                const uint32_t peer = self_rank ^ 1u;
                uint4* dst_peer = reinterpret_cast<uint4*>(args.fg4_inbox[peer]) + dst_base_u4;
                fn_st128_sys(dst_peer + word_idx, local0);
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                    if (rk == self_rank) continue;
                    uint4* dst_peer = reinterpret_cast<uint4*>(args.fg4_inbox[rk]) + dst_base_u4;
                    fn_st128_sys(dst_peer + word_idx, local0);
                }
            }
            fn_wait_stores();
        }
        lds_barrier();
        if (tid == 0u) {
            GlobalPtr<Qwen4FlashNextCtrl> gctrl = as_global(args.ctrl);
            const uint64_t send_arrived =
                __scoped_atomic_fetch_add(&gctrl->tp_ar_send_arrived, 1ull,
                                          __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1ull;
            const uint64_t peer_epoch = s.tp_ar_peer_epoch;
            if (send_arrived == s.tp_ar_send_target) {
                const uint64_t send_flag_idx = (row_slot_base + self_rank) * 16u;
                uint32_t local_aborted = 0u;
                if constexpr (kTpSize == 2u) {
                    const uint32_t peer = self_rank ^ 1u;
                    fn_st32_sys(args.fg4_flags[peer] + send_flag_idx, seq);
                    fn_wait_stores();
                    uint32_t spin = 0u;
                    uint32_t* fptr = args.fg4_flags[self_rank] + (row_slot_base + peer) * 16u;
                    while (fn_ld32_sys(fptr) != seq) {
                        if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                            local_aborted = 1u;
                            __scoped_atomic_store_n(&gctrl->aborted, 1u,
                                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                            break;
                        }
                        __builtin_amdgcn_s_sleep(1);
                    }
                } else {
#pragma clang loop unroll(disable)
                    for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                        if (rk == self_rank) continue;
                        fn_st32_sys(args.fg4_flags[rk] + send_flag_idx, seq);
                    }
                    fn_wait_stores();
                    uint32_t spin = 0u;
                    uint32_t* my_flags = args.fg4_flags[self_rank];
#pragma clang loop unroll(disable)
                    for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                        if (rk == self_rank) continue;
                        uint32_t* fptr = my_flags + (row_slot_base + rk) * 16u;
                        while (fn_ld32_sys(fptr) != seq) {
                            if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                                local_aborted = 1u;
                                __scoped_atomic_store_n(&gctrl->aborted, 1u,
                                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                                break;
                            }
                            __builtin_amdgcn_s_sleep(1);
                        }
                        if (local_aborted != 0u) break;
                    }
                }
                if (local_aborted == 0u) {
                    args.fg4_seq[0] = seq;
                }
                s.aborted = local_aborted;
                __scoped_atomic_store_n(&gctrl->tp_ar_peer_ready, peer_epoch,
                                        __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                while (__scoped_atomic_load_n(&gctrl->tp_ar_peer_ready, __ATOMIC_ACQUIRE,
                                              __MEMORY_SCOPE_DEVICE) != peer_epoch) {
                    __builtin_amdgcn_s_sleep(1);
                }
                s.aborted = __scoped_atomic_load_n(&gctrl->aborted, __ATOMIC_ACQUIRE,
                                                   __MEMORY_SCOPE_DEVICE);
            }
        }
        lds_barrier();
        if (s.aborted == 0u && tid < kWordsPerCta) {
            const uint4* my_inbox4 = reinterpret_cast<const uint4*>(args.fg4_inbox[self_rank]);
            const uint64_t base_slot_u4 = static_cast<uint64_t>(slot) * kSlotStrideU4;
            float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if constexpr (kTpSize == 2u) {
                const uint32_t peer = self_rank ^ 1u;
                const uint4 pv = fn_ld128_sys(
                    my_inbox4 + base_slot_u4 + static_cast<uint64_t>(peer) * kRankStrideU4 + word_idx);
                add_u4_bf16x8(local0, yv);
                add_u4_bf16x8(pv, yv);
            } else {
                uint4 r0, r1, r2, r3;
                fn_load_tp4_peers_u4(my_inbox4, base_slot_u4, kRankStrideU4,
                                     word_idx, self_rank, local0, r0, r1, r2, r3);
                add_u4_bf16x8(r0, yv);
                add_u4_bf16x8(r1, yv);
                add_u4_bf16x8(r2, yv);
                add_u4_bf16x8(r3, yv);
            }
            float4* dst4 = reinterpret_cast<float4*>(ar_f32 + word_idx * 8u);
            dst4[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
            dst4[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
            fn_wait_stores();
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        lds_barrier();
        if (tid == 0u) {
            __scoped_atomic_fetch_add(&as_global(args.ctrl)->tp_ar_arrived, 1ull,
                                      __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        }
    }

    if (tid == 0u) {
        s.tp_ar_target += static_cast<uint64_t>(kSendCtas);
    }

    if (cta < kHc) {
        if (tid == 0u) {
            const uint64_t ar_target = s.tp_ar_target;
            while (__scoped_atomic_load_n(&as_global(args.ctrl)->tp_ar_arrived, __ATOMIC_RELAXED,
                                          __MEMORY_SCOPE_DEVICE) != ar_target) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
        lds_barrier();
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);

        if (__scoped_atomic_load_n(&as_global(args.ctrl)->aborted, __ATOMIC_ACQUIRE,
                                   __MEMORY_SCOPE_DEVICE) == 0u) {
            const uint32_t h = cta;
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const uint32_t b2 = 2048u + tid * 2u;

            const float4 sf0 = *reinterpret_cast<const float4*>(ar_f32 + b0);
            const float4 sf1 = *reinterpret_cast<const float4*>(ar_f32 + b1);
            const float2 sf2 = *reinterpret_cast<const float2*>(ar_f32 + b2);
            const float sub0_f[4] = {sf0.x, sf0.y, sf0.z, sf0.w};
            const float sub1_f[4] = {sf1.x, sf1.y, sf1.z, sf1.w};
            const float sub2_f[2] = {sf2.x, sf2.y};

            const bf16_t* raw = h_cur + h * kH;
            bf16_t* nxt = h_nxt + h * kH;
            const bf16_t* nw = norm_w + h * kH;
            bf16_t* normed = normed_out + h * kH;
            const float inj_h = bf16_ptr(inj + h);
            const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
            const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
            const short2_t raw2 = *reinterpret_cast<const short2_t*>(raw + b2);
            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
            const short2_t wv2 = *reinterpret_cast<const short2_t*>(nw + b2);
            float xv0[4], xv1[4], xv2[2];
            short4_t n0, n1;
            short2_t n2;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                n0[j] = static_cast<short>(a0.data);
                n1[j] = static_cast<short>(a1.data);
                xv0[j] = bf16_ptr(&a0);
                xv1[j] = bf16_ptr(&a1);
            }
            {
                const bf16_t a20 = to_bf16(bf16_short(raw2[0]) + sub2_f[0] * inj_h);
                const bf16_t a21 = to_bf16(bf16_short(raw2[1]) + sub2_f[1] * inj_h);
                n2[0] = static_cast<short>(a20.data);
                n2[1] = static_cast<short>(a21.data);
                xv2[0] = bf16_ptr(&a20);
                xv2[1] = bf16_ptr(&a21);
            }
            *reinterpret_cast<short4_t*>(nxt + b0) = n0;
            *reinterpret_cast<short4_t*>(nxt + b1) = n1;
            *reinterpret_cast<short2_t*>(nxt + b2) = n2;
            if (wide_out_opt != nullptr) {
                *reinterpret_cast<short4_t*>(wide_out_opt + h * kH + b0) = n0;
                *reinterpret_cast<short4_t*>(wide_out_opt + h * kH + b1) = n1;
                *reinterpret_cast<short2_t*>(wide_out_opt + h * kH + b2) = n2;
            }
            rmsnorm_2560_from_regs(xv0, xv1, xv2, wv0, wv1, wv2,
                                   normed, b0, b1, b2, args.eps, s, tid);
        }
    } else if (args.prefetch_enabled != 0u && cta >= kSendCtas) {
        const uint32_t grid_n = active_grid_size();
        const uint32_t pf_ctas = grid_n - kSendCtas;
        uint32_t pf_cta = cta - kSendCtas;
        asm("" : "+v"(pf_cta));
        uint32_t sink = 0u;
        if (w_pf0 != runtime::kNoWeight) {
            prefetch_weight_to_l3(args.weights[w_pf0], pf_cta, pf_ctas, tid, sink);
        }
        if (cta == grid_n - 1u && tid == 0u) {
            args.ctrl->prefetch_sink = sink;
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
    return __scoped_atomic_load_n(&as_global(args.ctrl)->aborted, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u;
}

#else
__device__ __forceinline__ bool tp4_wait_aborted(
    const Qwen4FlashNextMegakernelArgs& args, uint32_t spin) {
    if (spin >= (1u << 25u)) {
        __hip_atomic_store(args.fg4_aborted, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    } else if (__hip_atomic_load(args.fg4_aborted, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) == 0u) {
        return false;
    }
    if (args.error_word != nullptr) {
        atomicCAS(args.error_word, static_cast<uint32_t>(runtime::ProgramStatus::COMPLETE),
                  static_cast<uint32_t>(runtime::ProgramStatus::DISPATCH_FAILED));
    }
    return true;
}

template <uint32_t kTpSize = 4u, typename SmemT>
__device__ __forceinline__ bool tp4_allreduce_bf16_rows(
    const Qwen4FlashNextMegakernelArgs& args,
    bf16_t* buf,
    float* out_f32_opt,
    uint32_t rows,
    uint32_t w_pf0,
    uint32_t w_pf1,
    uint64_t& next_epoch,
    SmemT& s,
    uint32_t cta,
    uint32_t tid) {
    if constexpr (kTpSize <= 1u) return true;
    static_assert(kH % 8u == 0u && kH / 8u <= 512u && kQwen4FlashNextVerifyMaxM <= 64u);
    constexpr uint32_t kRowU4 = kH / 8u;
    constexpr uint64_t kSlotStrideU4 = static_cast<uint64_t>(kTpSize) * 64ull * 512ull;
    constexpr uint64_t kRankStrideU4 = 64ull * 512ull;
    constexpr uint64_t kRowStrideU4 = 512ull;

    if (cta < rows) {
        const uint32_t row = cta;
        const uint32_t self_rank = args.tp_rank;
        if (tid == 0u) {
            s.tile = args.fg4_seq[row] + 1u;
            s.aborted = 0u;
        }
        __syncthreads();
        const uint32_t seq = s.tile;
        const uint32_t slot = seq & 3u;

        const uint4* src_row = reinterpret_cast<const uint4*>(buf + static_cast<size_t>(row) * kH);
        const uint64_t dst_base_u4 = static_cast<uint64_t>(slot) * kSlotStrideU4 +
                                     static_cast<uint64_t>(self_rank) * kRankStrideU4 +
                                     static_cast<uint64_t>(row) * kRowStrideU4;
        uint4 local0 = src_row[tid];
        uint4 local1 = (tid + kThreads < kRowU4) ? src_row[tid + kThreads]
                                                 : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (kTpSize == 2u) {
            const uint32_t peer = self_rank ^ 1u;
            uint4* dst_peer = reinterpret_cast<uint4*>(args.fg4_inbox[peer]) + dst_base_u4;
            dst_peer[tid] = local0;
            if (tid + kThreads < kRowU4) dst_peer[tid + kThreads] = local1;
        } else {
#pragma clang loop unroll(disable)
            for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                if (rk == self_rank) continue;
                uint4* dst_peer = reinterpret_cast<uint4*>(args.fg4_inbox[rk]) + dst_base_u4;
                dst_peer[tid] = local0;
                if (tid + kThreads < kRowU4) dst_peer[tid + kThreads] = local1;
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
        __syncthreads();
        if (tid == 0u) {
            const uint64_t row_slot_base = (static_cast<uint64_t>(row) * 4u + slot) * kTpSize;
            const uint64_t send_flag_idx = (row_slot_base + self_rank) * 16u;
            if constexpr (kTpSize == 2u) {
                const uint32_t peer = self_rank ^ 1u;
                __hip_atomic_store(args.fg4_flags[peer] + send_flag_idx, seq,
                                   __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                uint32_t spin = 0u;
                uint32_t* fptr = args.fg4_flags[self_rank] + (row_slot_base + peer) * 16u;
                while (__hip_atomic_load(fptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
                    if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                        s.aborted = 1u;
                        __scoped_atomic_store_n(&args.ctrl->aborted, 1u,
                                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                    if (rk == self_rank) continue;
                    __hip_atomic_store(args.fg4_flags[rk] + send_flag_idx, seq,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                uint32_t spin = 0u;
                uint32_t* my_flags = args.fg4_flags[self_rank];
#pragma clang loop unroll(disable)
                for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                    if (rk == self_rank) continue;
                    uint32_t* fptr = my_flags + (row_slot_base + rk) * 16u;
                    while (__hip_atomic_load(fptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
                        if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                            s.aborted = 1u;
                            __scoped_atomic_store_n(&args.ctrl->aborted, 1u,
                                                    __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                            break;
                        }
                        __builtin_amdgcn_s_sleep(1);
                    }
                    if (s.aborted != 0u) break;
                }
            }
            if (s.aborted == 0u) {
                args.fg4_seq[row] = seq;
            }
        }
        __syncthreads();
        if (s.aborted == 0u) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            const uint4* my_inbox4 = reinterpret_cast<const uint4*>(args.fg4_inbox[self_rank]);
            const uint64_t base_slot_u4 = static_cast<uint64_t>(slot) * kSlotStrideU4 +
                                          static_cast<uint64_t>(row) * kRowStrideU4;
            auto reduce_u4 = [&](uint32_t idx, uint4 loc) {
                float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                if constexpr (kTpSize == 2u) {
                    const uint32_t peer = self_rank ^ 1u;
                    const uint4 pv = load_nt_u4(
                        my_inbox4 + base_slot_u4 + static_cast<uint64_t>(peer) * kRankStrideU4 + idx);
                    add_u4_bf16x8(loc, yv);
                    add_u4_bf16x8(pv, yv);
                } else {
#pragma clang loop unroll(disable)
                    for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                        const uint4 pv = (rk == self_rank)
                            ? loc
                            : load_nt_u4(my_inbox4 + base_slot_u4 +
                                         static_cast<uint64_t>(rk) * kRankStrideU4 + idx);
                        add_u4_bf16x8(pv, yv);
                    }
                }
                if (out_f32_opt != nullptr) {
                    float4* dst4 = reinterpret_cast<float4*>(
                        out_f32_opt + static_cast<size_t>(row) * kH + idx * 8u);
                    dst4[0] = make_float4(yv[0], yv[1], yv[2], yv[3]);
                    dst4[1] = make_float4(yv[4], yv[5], yv[6], yv[7]);
                } else {
                    uint4* dst_row = reinterpret_cast<uint4*>(buf + static_cast<size_t>(row) * kH);
                    dst_row[idx] = pack_u4_bf16x8(yv);
                }
            };
            reduce_u4(tid, local0);
            if (tid + kThreads < kRowU4) reduce_u4(tid + kThreads, local1);
        }
    } else if (args.prefetch_enabled != 0u && cta >= rows) {
        const uint32_t pf_ctas = kGrid - rows;
        uint32_t pf_cta = cta - rows;
        asm("" : "+v"(pf_cta));
        uint32_t sink = 0u;
        if (w_pf0 != runtime::kNoWeight) {
            prefetch_weight_to_l3(args.weights[w_pf0], pf_cta, pf_ctas, tid, sink);
        }
        (void)w_pf1;
        if (cta == kGrid - 1u && tid == 0u) {
            args.ctrl->prefetch_sink = sink;
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
    return __scoped_atomic_load_n(&args.ctrl->aborted, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) == 0u;
}

template <typename SharedT>
__device__ __forceinline__ void rmsnorm_2560_from_regs(
    const float xv0[4], const float xv1[4], const float xv2[2],
    short4_t wv0, short4_t wv1, short2_t wv2,
    bf16_t* normed, uint32_t b0, uint32_t b1, uint32_t b2,
    float eps, SharedT& s, uint32_t tid);

template <bool kDoMoeCombine, uint32_t kTpSize = 4u>
__device__ __forceinline__ bool tp4_allreduce_m1_hyper_apply_rmsnorm(
    const Qwen4FlashNextMegakernelArgs& args,
    bf16_t* sublayer,
    const bf16_t* routed_out,
    const bf16_t* shared_out,
    bool has_shared,
    const bf16_t* h_cur,
    bf16_t* h_nxt,
    bf16_t* wide_out_opt,
    const bf16_t* inj,
    const bf16_t* norm_w,
    bf16_t* normed_out,
    uint32_t w_pf0,
    uint64_t& next_epoch,
    FlashNextSharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    static_assert(kH % 8u == 0u && kH / 8u <= 512u && kQwen4FlashNextVerifyMaxM <= 64u);
    constexpr uint32_t kRowU4 = kH / 8u;
    constexpr uint64_t kSlotStrideU4 = static_cast<uint64_t>(kTpSize) * 64ull * 512ull;
    constexpr uint64_t kRankStrideU4 = 64ull * 512ull;

    uint32_t seq_saved = 0u;
    if (cta < kHc) {
        const uint32_t self_rank = args.tp_rank;
        if (tid == 0u) {
            s.tile = args.fg4_seq[0] + 1u;
            s.aborted = 0u;
        }
        __syncthreads();
        const uint32_t seq = s.tile;
        seq_saved = seq;
        const uint32_t slot = seq & 3u;
        const uint64_t row_slot_base = static_cast<uint64_t>(slot) * kTpSize;

        if (cta == 0u) {
            uint4 local0, local1;
            if constexpr (kDoMoeCombine) {
                const float sg = has_shared ? (1.0f / (1.0f + __expf(-args.ctrl->shared_logit))) : 0.0f;
                auto combine_u4 = [&](uint32_t u4_idx) -> uint4 {
                    const uint32_t f0 = u4_idx * 8u;
                    float yv[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                    for (uint32_t ls = 0u; ls < kTopK; ++ls) {
                        const float sw = args.ctrl->sel_weight[ls];
                        const short8_t rv = *reinterpret_cast<const short8_t*>(
                            routed_out + ls * kH + f0);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            yv[j] = __fmaf_rn(sw, bf16_short(rv[j]), yv[j]);
                    }
                    if (has_shared) {
                        const short8_t sv = *reinterpret_cast<const short8_t*>(shared_out + f0);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            yv[j] = __fmaf_rn(sg, bf16_short(sv[j]), yv[j]);
                    }
                    return pack_u4_bf16x8(yv);
                };
                local0 = combine_u4(tid);
                uint4* sub_u4 = reinterpret_cast<uint4*>(sublayer);
                sub_u4[tid] = local0;
                if (tid + kThreads < kRowU4) {
                    local1 = combine_u4(tid + kThreads);
                    sub_u4[tid + kThreads] = local1;
                } else {
                    local1 = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const uint4* src_row = reinterpret_cast<const uint4*>(sublayer);
                local0 = src_row[tid];
                local1 = (tid + kThreads < kRowU4) ? src_row[tid + kThreads]
                                                   : make_uint4(0u, 0u, 0u, 0u);
            }
            const uint64_t dst_base_u4 = static_cast<uint64_t>(slot) * kSlotStrideU4 +
                                         static_cast<uint64_t>(self_rank) * kRankStrideU4;
            if constexpr (kTpSize == 2u) {
                const uint32_t peer = self_rank ^ 1u;
                uint4* dst_peer = reinterpret_cast<uint4*>(args.fg4_inbox[peer]) + dst_base_u4;
                dst_peer[tid] = local0;
                if (tid + kThreads < kRowU4) dst_peer[tid + kThreads] = local1;
            } else {
#pragma clang loop unroll(disable)
                for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                    if (rk == self_rank) continue;
                    uint4* dst_peer = reinterpret_cast<uint4*>(args.fg4_inbox[rk]) + dst_base_u4;
                    dst_peer[tid] = local0;
                    if (tid + kThreads < kRowU4) dst_peer[tid + kThreads] = local1;
                }
            }
            __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_SYSTEM);
            __syncthreads();
            if (tid == 0u) {
                const uint64_t send_flag_idx = (row_slot_base + self_rank) * 16u;
                if constexpr (kTpSize == 2u) {
                    const uint32_t peer = self_rank ^ 1u;
                    __hip_atomic_store(args.fg4_flags[peer] + send_flag_idx, seq,
                                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                } else {
#pragma clang loop unroll(disable)
                    for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                        if (rk == self_rank) continue;
                        __hip_atomic_store(args.fg4_flags[rk] + send_flag_idx, seq,
                                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    }
                }
                if constexpr (kDoMoeCombine) {
                    __scoped_atomic_store_n(&args.ctrl->local_ready, next_epoch + 1ull,
                                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                }
            }
        }

        if (tid == 0u) {
            uint32_t spin = 0u;
            uint32_t* my_flags = args.fg4_flags[self_rank];
#pragma clang loop unroll(disable)
            for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                if (rk == self_rank && (!kDoMoeCombine || cta == 0u)) continue;
                uint32_t* fptr = my_flags + (row_slot_base + rk) * 16u;
                while (rk == self_rank
                           ? __scoped_atomic_load_n(&args.ctrl->local_ready, __ATOMIC_ACQUIRE,
                                                    __MEMORY_SCOPE_DEVICE) != next_epoch + 1ull
                           : __hip_atomic_load(fptr, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != seq) {
                    if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                        s.aborted = 1u;
                        __scoped_atomic_store_n(&args.ctrl->aborted, 1u,
                                                __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                        break;
                    }
                    __builtin_amdgcn_s_sleep(1);
                }
                if (s.aborted != 0u) break;
            }
        }
        __syncthreads();

        if (s.aborted == 0u) {
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_SYSTEM);
            const uint8_t* my_inbox8 = reinterpret_cast<const uint8_t*>(args.fg4_inbox[self_rank]);
            const uint32_t* sub32 = reinterpret_cast<const uint32_t*>(sublayer);
            const uint64_t base_slot_u32 = static_cast<uint64_t>(slot) * kSlotStrideU4 * 4ull;
            constexpr uint64_t kRankStrideU32 = kRankStrideU4 * 4ull;

            const uint32_t h = cta;
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const uint32_t b2 = 2048u + tid * 2u;

            float sub0_f[4] = {0.f, 0.f, 0.f, 0.f};
            float sub1_f[4] = {0.f, 0.f, 0.f, 0.f};
            float sub2_f[2] = {0.f, 0.f};
#pragma clang loop unroll(disable)
            for (uint32_t rk = 0u; rk < kTpSize; ++rk) {
                uint32_t w00, w01, w10, w11, w20;
                if (rk == self_rank) {
                    w00 = sub32[tid * 2u + 0u];
                    w01 = sub32[tid * 2u + 1u];
                    w10 = sub32[512u + tid * 2u + 0u];
                    w11 = sub32[512u + tid * 2u + 1u];
                    w20 = sub32[1024u + tid];
                } else {
                    const uint64_t rbase = base_slot_u32 + static_cast<uint64_t>(rk) * kRankStrideU32;
                    const uint2 v0 = load_nt_u2(as_global(my_inbox8 + (rbase + tid * 2u) * 4ull));
                    const uint2 v1 = load_nt_u2(as_global(my_inbox8 + (rbase + 512u + tid * 2u) * 4ull));
                    w00 = v0.x;
                    w01 = v0.y;
                    w10 = v1.x;
                    w11 = v1.y;
                    w20 = load_nt_u32(as_global(reinterpret_cast<const uint32_t*>(my_inbox8) + rbase + 1024u + tid));
                }
                sub0_f[0] += __uint_as_float((w00 & 0xFFFFu) << 16u);
                sub0_f[1] += __uint_as_float(w00 & 0xFFFF0000u);
                sub0_f[2] += __uint_as_float((w01 & 0xFFFFu) << 16u);
                sub0_f[3] += __uint_as_float(w01 & 0xFFFF0000u);
                sub1_f[0] += __uint_as_float((w10 & 0xFFFFu) << 16u);
                sub1_f[1] += __uint_as_float(w10 & 0xFFFF0000u);
                sub1_f[2] += __uint_as_float((w11 & 0xFFFFu) << 16u);
                sub1_f[3] += __uint_as_float(w11 & 0xFFFF0000u);
                sub2_f[0] += __uint_as_float((w20 & 0xFFFFu) << 16u);
                sub2_f[1] += __uint_as_float(w20 & 0xFFFF0000u);
            }

            const bf16_t* raw = h_cur + h * kH;
            bf16_t* nxt = h_nxt + h * kH;
            const bf16_t* nw = norm_w + h * kH;
            bf16_t* normed = normed_out + h * kH;
            const float inj_h = bf16_ptr(inj + h);
            const short4_t raw0 = *reinterpret_cast<const short4_t*>(raw + b0);
            const short4_t raw1 = *reinterpret_cast<const short4_t*>(raw + b1);
            const short2_t raw2 = *reinterpret_cast<const short2_t*>(raw + b2);
            const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
            const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
            const short2_t wv2 = *reinterpret_cast<const short2_t*>(nw + b2);
            float xv0[4], xv1[4], xv2[2];
            short4_t n0, n1;
            short2_t n2;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
                const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
                n0[j] = static_cast<short>(a0.data);
                n1[j] = static_cast<short>(a1.data);
                xv0[j] = bf16_ptr(&a0);
                xv1[j] = bf16_ptr(&a1);
            }
            {
                const bf16_t a20 = to_bf16(bf16_short(raw2[0]) + sub2_f[0] * inj_h);
                const bf16_t a21 = to_bf16(bf16_short(raw2[1]) + sub2_f[1] * inj_h);
                n2[0] = static_cast<short>(a20.data);
                n2[1] = static_cast<short>(a21.data);
                xv2[0] = bf16_ptr(&a20);
                xv2[1] = bf16_ptr(&a21);
            }
            *reinterpret_cast<short4_t*>(nxt + b0) = n0;
            *reinterpret_cast<short4_t*>(nxt + b1) = n1;
            *reinterpret_cast<short2_t*>(nxt + b2) = n2;
            if (wide_out_opt != nullptr) {
                *reinterpret_cast<short4_t*>(wide_out_opt + h * kH + b0) = n0;
                *reinterpret_cast<short4_t*>(wide_out_opt + h * kH + b1) = n1;
                *reinterpret_cast<short2_t*>(wide_out_opt + h * kH + b2) = n2;
            }
            rmsnorm_2560_from_regs(xv0, xv1, xv2, wv0, wv1, wv2,
                                   normed, b0, b1, b2, args.eps, s, tid);
        }
    } else if (args.prefetch_enabled != 0u) {
        const uint32_t pf_ctas = kGrid - kHc;
        uint32_t pf_cta = cta - kHc;
        asm("" : "+v"(pf_cta));
        uint32_t sink = 0u;
        if (w_pf0 != runtime::kNoWeight) {
            prefetch_weight_to_l3(args.weights[w_pf0], pf_cta, pf_ctas, tid, sink);
        }
        if (cta == kGrid - 1u && tid == 0u) {
            args.ctrl->prefetch_sink = sink;
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
    if (__scoped_atomic_load_n(&args.ctrl->aborted, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != 0u) {
        return false;
    }
    if (cta == 0u && tid == 0u) {
        args.fg4_seq[0] = seq_saved;
    }
    return true;
}

#endif

__device__ __forceinline__ int32x2_t decode_exl3_tile_a(
    ConstGlobalPtr<uint32_t> tile, uint32_t rate_x2, uint32_t lane) {
    const uint32_t kWords = 4u * rate_x2;
    const uint32_t kBits = 128u * rate_x2;
    const uint32_t base_bit = (lane * 4u * rate_x2 + rate_x2 / 2u + kBits - 16u) % kBits;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 + 1u) % kWords;
    const uint32_t i2 = (i0 + 2u) % kWords;

    const uint32_t w0 = tile[i0];
    const uint32_t w1 = tile[i1];
    uint32_t packed0 = 0u;
    uint32_t packed1 = 0u;

    if (rate_x2 == 7u) {
        uint32_t half_ua = 0u, half_ub = 0u;
        prepare_half_windows<7u>(w0, w1, 0u, off, lane, half_ua, half_ub);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t state = trellis_state_half7(half_ua, half_ub, i);
            const uint32_t b = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
            if (i < 4u) packed0 |= b << (i * 8u);
            else packed1 |= b << ((i - 4u) * 8u);
        }
    } else if (rate_x2 == 6u) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t state = trellis_state_3bit(w0, w1, off, i);
            const uint32_t b = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
            if (i < 4u) packed0 |= b << (i * 8u);
            else packed1 |= b << ((i - 4u) * 8u);
        }
    } else {
        const uint32_t max_rel_end = (7u * rate_x2 + (rate_x2 & 1u)) / 2u + 16u;
        const uint32_t w2 = (off + max_rel_end > 64u) ? tile[i2] : 0u;
        const uint64_t u01 = prepare_dynamic_u01(w0, w1, w2, off);
#pragma clang loop unroll(disable)
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t state = trellis_state_dynamic64(u01, w2, off, rate_x2, i);
            const uint32_t b = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
            if (i < 4u) packed0 |= b << (i * 8u);
            else packed1 |= b << ((i - 4u) * 8u);
        }
    }

    int32x2_t a;
    a[0] = static_cast<int32_t>(packed0 ^ 0x80808080u);
    a[1] = static_cast<int32_t>(packed1 ^ 0x80808080u);
    return a;
}

__device__ __forceinline__ uint32_t quantize_128_chunk(
    float v0, float v1, float v2, float v3, uint32_t lane, float& scale_out, bool exact_div) {
    exl3_detail::fwht128(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u)
        peak = fmaxf(peak, __shfl_xor(peak, off, 32));
    const float scale = peak / 127.0f;
    scale_out = scale;
    const float inv = (!exact_div && scale > 0.0f) ? (1.0f / scale) : 0.0f;
    auto q = [&](float x) -> uint32_t {
        const float qv = scale > 0.0f
            ? fminf(fmaxf(rintf(exact_div ? __fdiv_rn(x, scale) : (x * inv)), -128.0f), 127.0f)
            : 0.0f;
        return static_cast<uint32_t>(static_cast<int32_t>(qv)) & 0xFFu;
    };
    return q(v0) | (q(v1) << 8u) | (q(v2) << 16u) | (q(v3) << 24u);
}

__device__ __forceinline__ void quantize_128_chunk_suh(
    const bf16_t* input,
    const bf16_t* up_or_null,
    const uint16_t* suh,
    uint32_t k_chunk,
    uint32_t lane,
    bool exact_div,
    uint32_t* q_codes_dst_u32,
    float* q_scale_dst) {
    const uint32_t off = k_chunk * 128u + lane * 4u;
    auto load_x = [&](uint32_t idx) -> float {
        const float g = bf16_ptr(input + idx);
        const float a = (up_or_null != nullptr)
            ? __bfloat162float(__float2bfloat16(bf16_ptr(up_or_null + idx) * (g / (1.0f + __expf(-g)))))
            : g;
        return a * f16_bits_to_f32(suh[idx]);
    };
    float scale = 0.0f;
    const uint32_t packed = quantize_128_chunk(
        load_x(off + 0u), load_x(off + 1u), load_x(off + 2u), load_x(off + 3u),
        lane, scale, exact_div);
    q_codes_dst_u32[lane] = packed;
    if (lane == 0u) *q_scale_dst = scale;
}

__device__ __forceinline__ void resolve_exl3_expert_block(
    const runtime::WeightSlot& w, uint32_t expert_idx, uint32_t n_block,
    const uint32_t*& trellis_out, uint32_t& rate_x2_out, uint32_t& local_nt_out,
    uint32_t& rows_out, uint32_t& cols_out) {
    rows_out = w.rows;
    cols_out = w.cols;
    if (w.payload.exl3.exl3_mod4_packed != 0u) {
        using namespace ::shelf::quantization::exl3;
        const uint32_t packed = w.payload.exl3.exl3_mod4_packed;
        const uint32_t axis = exl3_mod4_axis(packed);
        const uint32_t blocks = exl3_mod4_expert_blocks(expert_idx, packed);
        const uint32_t boff = exl3_mod4_block_offset(expert_idx, packed);
        trellis_out = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w.payload.exl3.codes) +
            static_cast<uint64_t>(boff) * w.payload.exl3.codes_batch_stride_bytes);
        rate_x2_out = 2u * w.payload.exl3.ka + static_cast<uint32_t>(w.payload.exl3.half_rate);
        local_nt_out = n_block * 8u;
        if (axis == kExl3Mod4AxisRowK) {
            cols_out = blocks * kExl3Mod4BlockElements;
        } else {
            rows_out = blocks * kExl3Mod4BlockElements;
        }
        return;
    }
    if (w.payload.exl3.ka == 0u && w.payload.exl3.rate_blocks != nullptr) {
        const auto* rblocks =
            static_cast<const ::shelf::quantization::exl3::RateBlock*>(w.payload.exl3.rate_blocks);
        if (w.experts > 1u) {
            const auto& rb = rblocks[expert_idx];
            trellis_out = reinterpret_cast<const uint32_t*>(w.payload.exl3.codes) + rb.word_offset;
            rate_x2_out = rb.rate_x2;
            local_nt_out = n_block * 8u;
        } else {
            const auto& rb = rblocks[n_block];
            trellis_out = reinterpret_cast<const uint32_t*>(w.payload.exl3.codes) + rb.word_offset;
            rate_x2_out = rb.rate_x2;
            local_nt_out = 0u;
        }
    } else {
        trellis_out = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w.payload.exl3.codes) +
            static_cast<uint64_t>(expert_idx) * w.payload.exl3.codes_batch_stride_bytes);
        rate_x2_out = 2u * w.payload.exl3.ka + static_cast<uint32_t>(w.payload.exl3.half_rate);
        local_nt_out = n_block * 8u;
    }
}

__device__ __forceinline__ const uint16_t* resolve_exl3_suh(
    const runtime::WeightSlot& w, uint32_t expert_idx) {
    if (w.payload.exl3.exl3_mod4_packed != 0u) {
        using namespace ::shelf::quantization::exl3;
        const uint32_t packed = w.payload.exl3.exl3_mod4_packed;
        const uint32_t idx = (exl3_mod4_axis(packed) == kExl3Mod4AxisRowK)
            ? exl3_mod4_block_offset(expert_idx, packed)
            : expert_idx;
        return reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(w.payload.exl3.suh) +
            static_cast<uint64_t>(idx) * w.payload.exl3.suh_batch_stride_bytes);
    }
    return reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(w.payload.exl3.suh) +
        static_cast<uint64_t>(expert_idx) * w.payload.exl3.suh_batch_stride_bytes);
}

__device__ __forceinline__ const uint16_t* resolve_exl3_svh(
    const runtime::WeightSlot& w, uint32_t expert_idx) {
    if (w.payload.exl3.exl3_mod4_packed != 0u) {
        using namespace ::shelf::quantization::exl3;
        const uint32_t packed = w.payload.exl3.exl3_mod4_packed;
        const uint32_t idx = (exl3_mod4_axis(packed) == kExl3Mod4AxisColN)
            ? exl3_mod4_block_offset(expert_idx, packed)
            : expert_idx;
        return reinterpret_cast<const uint16_t*>(
            static_cast<const uint8_t*>(w.payload.exl3.svh) +
            static_cast<uint64_t>(idx) * w.payload.exl3.svh_batch_stride_bytes);
    }
    return reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(w.payload.exl3.svh) +
        static_cast<uint64_t>(expert_idx) * w.payload.exl3.svh_batch_stride_bytes);
}

__device__ __forceinline__ uint32_t resolve_exl3_expert_blocks(
    const runtime::WeightSlot& w, uint32_t expert_idx, bool is_row_k) {
    if (w.payload.exl3.exl3_mod4_packed != 0u) {
        return ::shelf::quantization::exl3::exl3_mod4_expert_blocks(
            expert_idx, w.payload.exl3.exl3_mod4_packed);
    }
    return (is_row_k ? w.cols : w.rows) >> 7u;
}

__device__ __forceinline__ uint32_t decode_exl3_state_b3(uint32_t state) {
    return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
}

__device__ __forceinline__ uint32_t decode_exl3_state_b3_bias(uint32_t state, uint32_t bias_c) {
    return __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x40404040u, bias_c, false);
}

__device__ __forceinline__ int32_t pack4_exl3_b3_signed(
    uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t bias_c) {
    const uint32_t p01 = __builtin_amdgcn_perm(
        decode_exl3_state_b3_bias(s1, bias_c), decode_exl3_state_b3_bias(s0, bias_c), 0x0c0c0501u);
    const uint32_t p23 = __builtin_amdgcn_perm(
        decode_exl3_state_b3_bias(s3, bias_c), decode_exl3_state_b3_bias(s2, bias_c), 0x0c0c0501u);
    return static_cast<int32_t>(p01 | (p23 << 16u));
}

template <bool kFastBias = false>
__device__ __forceinline__ int32x2_t decode_exl3_tile_a_rate8(uint32_t w1, uint32_t lane) {
    uint32_t bias_c = 0x80C0u;
    if constexpr (!kFastBias) {
        asm("" : "+v"(bias_c));
    }
    const uint32_t w0 = __shfl(w1, (lane + 31u) & 31u);
    const uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
    int32x2_t a;
    a[0] = pack4_exl3_b3_signed(
        __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
        __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
        u_hi & 0xFFFFu,
        w1 >> 16u, bias_c);
    a[1] = pack4_exl3_b3_signed(
        __builtin_amdgcn_ubfe(w1, 12u, 16u),
        __builtin_amdgcn_ubfe(w1, 8u, 16u),
        __builtin_amdgcn_ubfe(w1, 4u, 16u),
        w1 & 0xFFFFu, bias_c);
    return a;
}

__device__ __forceinline__ void load4_rate10(
    ConstGlobalPtr<uint32_t> quad_lane, uint32_t kt_stride, uint32_t lane,
    bool use_nt, uint32_t (&words)[5]) {
    uint32_t s = kt_stride;
    asm("" : "+v"(s));
    const uint32_t delta = s - 40u;
    const uint32_t m1 = static_cast<uint32_t>(static_cast<int32_t>(7u - lane) >> 31);
    const uint32_t m2 = static_cast<uint32_t>(static_cast<int32_t>(15u - lane) >> 31);
    const uint32_t m3 = static_cast<uint32_t>(static_cast<int32_t>(23u - lane) >> 31);
    const uint32_t o1 = 32u + (m1 & delta);
    const uint32_t o2 = (s + 24u) + (m2 & delta);
    const uint32_t o3 = (2u * s + 16u) + (m3 & delta);
    const uint32_t o4 = 3u * s + 8u;
    if (use_nt) {
        words[0] = load_nt_u32(quad_lane);
        words[1] = load_nt_u32(quad_lane + o1);
        words[2] = load_nt_u32(quad_lane + o2);
        words[3] = load_nt_u32(quad_lane + o3);
        words[4] = load_nt_u32(quad_lane + o4);
    } else {
        words[0] = quad_lane[0];
        words[1] = quad_lane[o1];
        words[2] = quad_lane[o2];
        words[3] = quad_lane[o3];
        words[4] = quad_lane[o4];
    }
}

template <uint32_t kTileIdx, bool kFastBias = false>
__device__ __forceinline__ int32x2_t decode_exl3_tile_a_rate10(
    uint32_t r_a, uint32_t r_b, uint32_t lane) {
    return fast_decode_tile_rate10<kTileIdx, kFastBias>(r_a, r_b, lane);
}

template <bool kFastBias = false>
__device__ __forceinline__ int32x2_t decode_exl3_tile_a_rate10_step(
    uint32_t r_a, uint32_t r_b, uint32_t lane, uint32_t shift) {
    return fast_decode_tile_rate10_step<kFastBias>(r_a, r_b, lane, shift);
}

__device__ __forceinline__ void load2_rate12(
    ConstGlobalPtr<uint32_t> pair_lane, uint32_t kt_stride, uint32_t lane_high,
    bool, bool use_nt, uint32_t (&words)[3]) {
    uint32_t s = kt_stride;
    asm("" : "+v"(s));
    const uint32_t middle = 32u + lane_high * (s - 48u);
    const uint32_t last = s + 16u;
    if (use_nt) {
        words[0] = load_nt_u32(pair_lane);
        words[1] = load_nt_u32(pair_lane + middle);
        words[2] = load_nt_u32(pair_lane + last);
    } else {
        words[0] = pair_lane[0];
        words[1] = pair_lane[middle];
        words[2] = pair_lane[last];
    }
}

template <bool kFastBias = false>
__device__ __forceinline__ int32x2_t decode_exl3_tile_a_rate12_step(
    uint32_t r_a, uint32_t r_b, uint32_t lane, uint32_t shift) {
    return fast_decode_tile_rate12_step<kFastBias>(r_a, r_b, lane, shift);
}

template <bool kTile1, bool kFastBias = false>
__device__ __forceinline__ int32x2_t decode_exl3_tile_a_rate12(
    uint32_t r_a, uint32_t r_b, uint32_t lane) {
    return fast_decode_tile_rate12<kTile1, kFastBias>(r_a, r_b, lane);
}

__device__ __forceinline__ int32_t signed_dot4(int32_t weights, int32_t codes, int32_t accum) {
#if defined(__GFX10__)
    return __builtin_amdgcn_sdot4(weights, codes, accum, false);
#else
    return __builtin_amdgcn_sudot4(true, weights, true, codes, accum, false);
#endif
}

template <bool kIncludeFallback = true>
__device__ __forceinline__ void gemm_exl3_prequant_f32(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    const uint32_t* __restrict__ q_codes_u32,
    const float* __restrict__ q_scales,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    float* partial_out128,
    uint32_t tid,
    uint32_t q_kc_base = 0u) {
    const bool nm_u = uniform_bool(nmajor);
    const uint32_t rate_u = uniform_u32(rate_x2);
    const uint32_t kc0_u = uniform_u32(kc0);
    const uint32_t kc1_u = uniform_u32(kc1);
    const uint32_t q_kc_base_u = uniform_u32(q_kc_base);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t k_tiles_total = k >> 4u;
    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t local_nt = local_nt_base + warp;
    const uint32_t kWords = 4u * rate_u;
    const uint32_t kt_stride = nm_u ? kWords : (n_tiles_total * kWords);
    const uint64_t base_tile = nm_u
        ? (static_cast<uint64_t>(local_nt) * k_tiles_total + static_cast<uint64_t>(kc0_u) * 8u)
        : (static_cast<uint64_t>(kc0_u) * 8u * n_tiles_total + local_nt);

    float acc = 0.0f;

    if (kc0_u < kc1_u) {
        ConstGlobalPtr<uint32_t> wp = as_global(trellis_base) + base_tile * kWords;
        if (rate_u == 8u) {
            uint32_t cur[4]{};
            uint32_t nxt[4]{};
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            auto load4 = [&](uint32_t dst[4]) {
                if (nm_u) {
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                        dst[s_i] = load_nt_u32(wp_fast + s_i * 32u);
                    }
                    wp_fast += 128u;
                } else {
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                        dst[s_i] = load_nt_u32(wp_fast);
                        wp_fast += kt_stride;
                    }
                }
            };
            load4(cur);
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t qk = kc - q_kc_base_u;
                const uint32_t qw = q_codes_u32[qk * 32u + lane];
                const float row_scale = q_scales[qk];
                int32_t acci = 0;
#pragma clang loop unroll(disable)
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    if (kh == 0u || kc + 1u < kc1_u) {
                        load4(nxt);
                    }
#pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const int32x2_t a = decode_exl3_tile_a_rate8<kIncludeFallback>(cur[ks], lane);
                        const uint32_t kh_lane = kh * 16u + lane_high * 2u;
                        const uint32_t bw0 = __shfl(qw, kh_lane + ks * 4u);
                        const uint32_t bw1 = __shfl(qw, kh_lane + ks * 4u + 1u);
                        acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                        acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                    }
                    if (kh == 0u || kc + 1u < kc1_u) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                    }
                }
                acci += __shfl_xor(acci, 16u);
                acc += static_cast<float>(acci) * row_scale;
            }
        } else if constexpr (kIncludeFallback) {
            if (rate_u == 10u) {
                uint32_t cur[5]{};
                uint32_t nxt[5]{};
                ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
                load4_rate10(wp_fast, kt_stride, lane, true, cur);
                for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                    const uint32_t qk = kc - q_kc_base_u;
                    const uint32_t qw = q_codes_u32[qk * 32u + lane];
                    const float row_scale = q_scales[qk];
                    int32_t acci = 0;
#pragma clang loop unroll(disable)
                    for (uint32_t kq = 0u; kq < 2u; ++kq) {
                        if (kq == 0u || kc + 1u < kc1_u) {
                            wp_fast += 4u * kt_stride;
                            load4_rate10(wp_fast, kt_stride, lane, true, nxt);
                        }
                        const uint32_t kh_lane = kq * 16u + lane_high * 2u;
                        {
                            const int32x2_t a = decode_exl3_tile_a_rate10<0u, true>(cur[0], cur[1], lane);
                            const uint32_t bw0 = __shfl(qw, kh_lane + 0u);
                            const uint32_t bw1 = __shfl(qw, kh_lane + 1u);
                            acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                            acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                        }
                        {
                            const int32x2_t a = decode_exl3_tile_a_rate10<1u, true>(cur[1], cur[2], lane);
                            const uint32_t bw0 = __shfl(qw, kh_lane + 4u);
                            const uint32_t bw1 = __shfl(qw, kh_lane + 5u);
                            acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                            acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                        }
                        {
                            const int32x2_t a = decode_exl3_tile_a_rate10<2u, true>(cur[2], cur[3], lane);
                            const uint32_t bw0 = __shfl(qw, kh_lane + 8u);
                            const uint32_t bw1 = __shfl(qw, kh_lane + 9u);
                            acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                            acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                        }
                        {
                            const int32x2_t a = decode_exl3_tile_a_rate10<3u, true>(cur[3], cur[4], lane);
                            const uint32_t bw0 = __shfl(qw, kh_lane + 12u);
                            const uint32_t bw1 = __shfl(qw, kh_lane + 13u);
                            acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                            acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                        }
                        if (kq == 0u || kc + 1u < kc1_u) {
#pragma unroll
                            for (uint32_t s_i = 0u; s_i < 5u; ++s_i) cur[s_i] = nxt[s_i];
                        }
                    }
                    acci += __shfl_xor(acci, 16u);
                    acc += static_cast<float>(acci) * row_scale;
                }
            } else if (rate_u == 12u) {
                uint32_t cur[3]{};
                uint32_t nxt[3]{};
                ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
                load2_rate12(wp_fast, kt_stride, lane_high, nm_u, true, cur);
                for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                    const uint32_t qk = kc - q_kc_base_u;
                    const uint32_t qw = q_codes_u32[qk * 32u + lane];
                    const float row_scale = q_scales[qk];
                    int32_t acci = 0;
#pragma clang loop unroll(disable)
                    for (uint32_t kq = 0u; kq < 4u; ++kq) {
                        if (kq < 3u || kc + 1u < kc1_u) {
                            wp_fast += 2u * kt_stride;
                            load2_rate12(wp_fast, kt_stride, lane_high, nm_u, true, nxt);
                        }
                        {
                            const int32x2_t a = decode_exl3_tile_a_rate12<false, true>(cur[0], cur[1], lane);
                            const uint32_t ksub = kq * 2u;
                            const uint32_t bw0 = __shfl(qw, ksub * 4u + lane_high * 2u);
                            const uint32_t bw1 = __shfl(qw, ksub * 4u + lane_high * 2u + 1u);
                            acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                            acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                        }
                        {
                            const int32x2_t a = decode_exl3_tile_a_rate12<true, true>(cur[1], cur[2], lane);
                            const uint32_t ksub = kq * 2u + 1u;
                            const uint32_t bw0 = __shfl(qw, ksub * 4u + lane_high * 2u);
                            const uint32_t bw1 = __shfl(qw, ksub * 4u + lane_high * 2u + 1u);
                            acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                            acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                        }
                        if (kq < 3u || kc + 1u < kc1_u) {
                            cur[0] = nxt[0];
                            cur[1] = nxt[1];
                            cur[2] = nxt[2];
                        }
                    }
                    acci += __shfl_xor(acci, 16u);
                    acc += static_cast<float>(acci) * row_scale;
                }
            } else {
                for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                    const uint32_t qk = kc - q_kc_base_u;
                    const uint32_t qw = q_codes_u32[qk * 32u + lane];
                    const float row_scale = q_scales[qk];
                    int32_t acci = 0;
#pragma clang loop unroll(disable)
                    for (uint32_t ks = 0u; ks < 8u; ++ks) {
                        const int32x2_t a = decode_exl3_tile_a(wp, rate_u, lane);
                        wp += kt_stride;
                        const uint32_t bw0 = __shfl(qw, ks * 4u + lane_high * 2u);
                        const uint32_t bw1 = __shfl(qw, ks * 4u + lane_high * 2u + 1u);
                        acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                        acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                    }
                    acci += __shfl_xor(acci, 16u);
                    acc += static_cast<float>(acci) * row_scale;
                }
            }
        } else {
            uint32_t step_v = kt_stride;
            asm("" : "+v"(step_v));
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t qk = kc - q_kc_base_u;
                const uint32_t qw = q_codes_u32[qk * 32u + lane];
                const float row_scale = q_scales[qk];
                int32_t acci = 0;
                uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    int32x2_t a;
                    if (rate_u == 10u) {
                        if ((ks & 3u) == 0u) {
                            uint32_t cur[5];
                            load4_rate10(wp_fast, step_v, lane, true, cur);
                            wp_fast += static_cast<uint64_t>(step_v) * 4u;
                            w0 = cur[0]; w1 = cur[1]; w2 = cur[2]; w3 = cur[3]; w4 = cur[4];
                        }
                        a = decode_exl3_tile_a_rate10_step<false>(w0, w1, lane, (ks & 3u) << 3u);
                        w0 = w1; w1 = w2; w2 = w3; w3 = w4;
                    } else {
                        if ((ks & 1u) == 0u) {
                            uint32_t cur[3];
                            load2_rate12(wp_fast, step_v, lane_high, nm_u, true, cur);
                            wp_fast += static_cast<uint64_t>(step_v) * 2u;
                            w0 = cur[0]; w1 = cur[1]; w2 = cur[2];
                        }
                        a = decode_exl3_tile_a_rate12_step<false>(w0, w1, lane, (ks & 1u) << 4u);
                        w0 = w1; w1 = w2;
                    }
                    const uint32_t bw0 = __shfl(qw, ks * 4u + lane_high * 2u);
                    const uint32_t bw1 = __shfl(qw, ks * 4u + lane_high * 2u + 1u);
                    acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                    acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                }
                acci += __shfl_xor(acci, 16u);
                acc += static_cast<float>(acci) * row_scale;
            }
        }
    }

    if (lane_high == 0u) {
        const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
        partial_out128[warp * 16u + lane16] = acc * grid_step;
    }
    lds_barrier();
}

template <bool kIncludeFallback = true>
__device__ __forceinline__ void gemm_exl3_prequant_f32_dot2(
    bool nmajor,
    const uint32_t* trellis_base,
    uint32_t rate_x2,
    uint32_t local_nt_base,
    const uint32_t* __restrict__ q_codes_all,
    const float* __restrict__ q_scales_all,
    const uint32_t* q_base_pair,
    uint32_t n,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    float* partial_out_m,
    uint32_t partial_m_stride,
    uint32_t tid) {
    const bool nm_u = uniform_bool(nmajor);
    const uint32_t rate_u = uniform_u32(rate_x2);
    const uint32_t kc0_u = uniform_u32(kc0);
    const uint32_t kc1_u = uniform_u32(kc1);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane16 = lane & 15u;
    const uint32_t lane_high = lane >> 4u;
    const uint32_t k_tiles_total = k >> 4u;
    const uint32_t n_tiles_total = n >> 4u;
    const uint32_t local_nt = local_nt_base + warp;
    const uint32_t kWords = 4u * rate_u;
    const uint32_t kt_stride = nm_u ? kWords : (n_tiles_total * kWords);
    const uint64_t base_tile = nm_u
        ? (static_cast<uint64_t>(local_nt) * k_tiles_total + static_cast<uint64_t>(kc0_u) * 8u)
        : (static_cast<uint64_t>(kc0_u) * 8u * n_tiles_total + local_nt);
    ConstGlobalPtr<uint32_t> qc_g = as_global(q_codes_all);
    ConstGlobalPtr<float> qs_g = as_global(q_scales_all);
    const uint32_t qb0 = uniform_u32(q_base_pair[0u]);
    const uint32_t qb1 = uniform_u32(q_base_pair[1u]);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (kc0_u < kc1_u) {
        ConstGlobalPtr<uint32_t> wp = as_global(trellis_base) + base_tile * kWords;
        if (rate_u == 8u) {
            uint32_t cur[4]{};
            uint32_t nxt[4]{};
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            auto load4 = [&](uint32_t dst[4]) {
                if (nm_u) {
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                        dst[s_i] = load_nt_u32(wp_fast + s_i * 32u);
                    }
                    wp_fast += 128u;
                } else {
#pragma unroll
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) {
                        dst[s_i] = load_nt_u32(wp_fast);
                        wp_fast += kt_stride;
                    }
                }
            };
            load4(cur);
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t q0 = qb0 + kc;
                const uint32_t q1 = qb1 + kc;
                const uint32_t qw0 = qc_g[static_cast<size_t>(q0) * 32u + lane];
                const uint32_t qw1 = qc_g[static_cast<size_t>(q1) * 32u + lane];
                const float rs0 = qs_g[q0];
                const float rs1 = qs_g[q1];
                int32_t acci0 = 0;
                int32_t acci1 = 0;
#pragma clang loop unroll(disable)
                for (uint32_t kh = 0u; kh < 2u; ++kh) {
                    if (kh == 0u || kc + 1u < kc1_u) {
                        load4(nxt);
                    }
#pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const int32x2_t a = decode_exl3_tile_a_rate8(cur[ks], lane);
                        const uint32_t kh_lane = kh * 16u + lane_high * 2u;
                        const uint32_t b0_0 = __shfl(qw0, kh_lane + ks * 4u);
                        const uint32_t b0_1 = __shfl(qw0, kh_lane + ks * 4u + 1u);
                        const uint32_t b1_0 = __shfl(qw1, kh_lane + ks * 4u);
                        const uint32_t b1_1 = __shfl(qw1, kh_lane + ks * 4u + 1u);
                        acci0 = signed_dot4(a[0], static_cast<int32_t>(b0_0), acci0);
                        acci0 = signed_dot4(a[1], static_cast<int32_t>(b0_1), acci0);
                        acci1 = signed_dot4(a[0], static_cast<int32_t>(b1_0), acci1);
                        acci1 = signed_dot4(a[1], static_cast<int32_t>(b1_1), acci1);
                    }
                    if (kh == 0u || kc + 1u < kc1_u) {
#pragma unroll
                        for (uint32_t s_i = 0u; s_i < 4u; ++s_i) cur[s_i] = nxt[s_i];
                    }
                }
                acci0 += __shfl_xor(acci0, 16u);
                acci1 += __shfl_xor(acci1, 16u);
                acc0 += static_cast<float>(acci0) * rs0;
                acc1 += static_cast<float>(acci1) * rs1;
            }
        } else {
            uint32_t step_v = kt_stride;
            asm("" : "+v"(step_v));
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t q0 = qb0 + kc;
                const uint32_t q1 = qb1 + kc;
                const uint32_t qw0 = qc_g[static_cast<size_t>(q0) * 32u + lane];
                const uint32_t qw1 = qc_g[static_cast<size_t>(q1) * 32u + lane];
                const float rs0 = qs_g[q0];
                const float rs1 = qs_g[q1];
                int32_t acci0 = 0;
                int32_t acci1 = 0;
                uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u, w4 = 0u;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    int32x2_t a;
                    if (rate_u == 10u) {
                        if ((ks & 3u) == 0u) {
                            uint32_t cur[5];
                            load4_rate10(wp_fast, step_v, lane, true, cur);
                            wp_fast += static_cast<uint64_t>(step_v) * 4u;
                            w0 = cur[0]; w1 = cur[1]; w2 = cur[2]; w3 = cur[3]; w4 = cur[4];
                        }
                        a = decode_exl3_tile_a_rate10_step<false>(w0, w1, lane, (ks & 3u) << 3u);
                        w0 = w1; w1 = w2; w2 = w3; w3 = w4;
                    } else if (rate_u == 12u || !kIncludeFallback) {
                        if ((ks & 1u) == 0u) {
                            uint32_t cur[3];
                            load2_rate12(wp_fast, step_v, lane_high, nm_u, true, cur);
                            wp_fast += static_cast<uint64_t>(step_v) * 2u;
                            w0 = cur[0]; w1 = cur[1]; w2 = cur[2];
                        }
                        a = decode_exl3_tile_a_rate12_step<false>(w0, w1, lane, (ks & 1u) << 4u);
                        w0 = w1; w1 = w2;
                    } else if constexpr (kIncludeFallback) {
                        uint32_t rate_v = rate_u;
                        asm("" : "+v"(rate_v));
                        a = decode_exl3_tile_a(wp, rate_v, lane);
                        wp += step_v;
                    }
                    const uint32_t b0_0 = __shfl(qw0, ks * 4u + lane_high * 2u);
                    const uint32_t b0_1 = __shfl(qw0, ks * 4u + lane_high * 2u + 1u);
                    const uint32_t b1_0 = __shfl(qw1, ks * 4u + lane_high * 2u);
                    const uint32_t b1_1 = __shfl(qw1, ks * 4u + lane_high * 2u + 1u);
                    acci0 = signed_dot4(a[0], static_cast<int32_t>(b0_0), acci0);
                    acci0 = signed_dot4(a[1], static_cast<int32_t>(b0_1), acci0);
                    acci1 = signed_dot4(a[0], static_cast<int32_t>(b1_0), acci1);
                    acci1 = signed_dot4(a[1], static_cast<int32_t>(b1_1), acci1);
                }
                acci0 += __shfl_xor(acci0, 16u);
                acci1 += __shfl_xor(acci1, 16u);
                acc0 += static_cast<float>(acci0) * rs0;
                acc1 += static_cast<float>(acci1) * rs1;
            }
        }
    }

    if (lane_high == 0u) {
        const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
        partial_out_m[warp * 16u + lane16] = acc0 * grid_step;
        partial_out_m[static_cast<size_t>(partial_m_stride) + warp * 16u + lane16] =
            acc1 * grid_step;
    }
    lds_barrier();
}

__device__ __forceinline__ void rotate_out_128_bf16(
    const float* yprime128, const uint16_t* svh128, bf16_t* out128, uint32_t tid) {
    if (tid < 32u) {
        const uint32_t lane = tid;
        float v0 = yprime128[lane * 4u + 0u];
        float v1 = yprime128[lane * 4u + 1u];
        float v2 = yprime128[lane * 4u + 2u];
        float v3 = yprime128[lane * 4u + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 = (v0 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 0u]);
        v1 = (v1 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 1u]);
        v2 = (v2 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 2u]);
        v3 = (v3 * kInvSqrt128) * f16_bits_to_f32(svh128[lane * 4u + 3u]);
        out128[lane * 4u + 0u] = to_bf16(v0);
        out128[lane * 4u + 1u] = to_bf16(v1);
        out128[lane * 4u + 2u] = to_bf16(v2);
        out128[lane * 4u + 3u] = to_bf16(v3);
    }
    lds_barrier();
}

template <typename SharedT>
__device__ __forceinline__ float block_reduce_sum_256(float val, SharedT& s, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) val += __shfl_down(val, off, 32);
    if (lane == 0u) s.red[warp] = val;
    lds_barrier();
    if (warp == 0u) {
        float b = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) b += __shfl_down(b, off, 32);
        if (lane == 0u) s.red[0] = b;
    }
    lds_barrier();
    const float result = s.red[0];
    lds_barrier();
    return result;
}

template <typename SharedT>
__device__ __forceinline__ float block_reduce_max_256(float val, SharedT& s, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) val = fmaxf(val, __shfl_down(val, off, 32));
    if (lane == 0u) s.red[warp] = val;
    lds_barrier();
    if (warp == 0u) {
        float b = (lane < 8u) ? s.red[lane] : -FLT_MAX;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) b = fmaxf(b, __shfl_down(b, off, 32));
        if (lane == 0u) s.red[0] = b;
    }
    lds_barrier();
    const float result = s.red[0];
    lds_barrier();
    return result;
}

template <typename SharedT>
__device__ __forceinline__ void rmsnorm_2560_from_regs(
    const float xv0[4], const float xv1[4], const float xv2[2],
    short4_t wv0, short4_t wv1, short2_t wv2,
    bf16_t* normed, uint32_t b0, uint32_t b1, uint32_t b2,
    float eps, SharedT& s, uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const float sum0 = xv0[0] * xv0[0] + xv0[2] * xv0[2] +
                       xv1[0] * xv1[0] + xv1[2] * xv1[2] + xv2[0] * xv2[0];
    const float sum1 = xv0[1] * xv0[1] + xv0[3] * xv0[3] +
                       xv1[1] * xv1[1] + xv1[3] * xv1[3] + xv2[1] * xv2[1];
    float wave_sum = sum0 + sum1;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
    if (lane == 0u) s.red[wave] = wave_sum;
    lds_barrier();
    if (wave == 0u) {
        float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
        if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(kH) + eps);
    }
    lds_barrier();
    const float inv = s.red[0];
    short4_t ov0, ov1;
    short2_t ov2;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        ov0[j] = static_cast<short>(to_bf16((xv0[j] * inv) * (1.0f + bf16_short(wv0[j]))).data);
        ov1[j] = static_cast<short>(to_bf16((xv1[j] * inv) * (1.0f + bf16_short(wv1[j]))).data);
    }
    ov2[0] = static_cast<short>(to_bf16((xv2[0] * inv) * (1.0f + bf16_short(wv2[0]))).data);
    ov2[1] = static_cast<short>(to_bf16((xv2[1] * inv) * (1.0f + bf16_short(wv2[1]))).data);
    *reinterpret_cast<short4_t*>(normed + b0) = ov0;
    *reinterpret_cast<short4_t*>(normed + b1) = ov1;
    *reinterpret_cast<short2_t*>(normed + b2) = ov2;
}

template <typename SharedT>
__device__ __forceinline__ void rmsnorm_groups_bf16_all_ctas(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* output,
    uint32_t num_groups,
    uint32_t group_size,
    float eps,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    SharedT& s,
    uint32_t cta,
    uint32_t tid) {
    if (cta < num_groups) {
        const uint32_t g = cta;
        const bf16_t* xi = input + g * group_size;
        const bf16_t* wi = weight + g * group_size;
        bf16_t* oi = output + g * group_size;
        if (group_size == kH) {
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const uint32_t b2 = 2048u + tid * 2u;
            const short4_t x0r = *reinterpret_cast<const short4_t*>(xi + b0);
            const short4_t x1r = *reinterpret_cast<const short4_t*>(xi + b1);
            const short2_t x2r = *reinterpret_cast<const short2_t*>(xi + b2);
            const short4_t w0r = *reinterpret_cast<const short4_t*>(wi + b0);
            const short4_t w1r = *reinterpret_cast<const short4_t*>(wi + b1);
            const short2_t w2r = *reinterpret_cast<const short2_t*>(wi + b2);
            float xv0[4], xv1[4], xv2[2];
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                xv0[j] = bf16_short(x0r[j]);
                xv1[j] = bf16_short(x1r[j]);
            }
            xv2[0] = bf16_short(x2r[0]);
            xv2[1] = bf16_short(x2r[1]);
            rmsnorm_2560_from_regs(xv0, xv1, xv2, w0r, w1r, w2r, oi, b0, b1, b2, eps, s, tid);
        } else {
            const uint32_t lane = tid & 31u;
            const uint32_t wave = tid >> 5u;
            float sum0 = 0.0f, sum1 = 0.0f;
            for (uint32_t base = tid * 4u; base < group_size; base += kThreads * 4u) {
                const float x0 = (base + 0u < group_size) ? bf16_ptr(xi + base + 0u) : 0.0f;
                const float x1 = (base + 1u < group_size) ? bf16_ptr(xi + base + 1u) : 0.0f;
                const float x2 = (base + 2u < group_size) ? bf16_ptr(xi + base + 2u) : 0.0f;
                const float x3 = (base + 3u < group_size) ? bf16_ptr(xi + base + 3u) : 0.0f;
                sum0 += x0 * x0 + x2 * x2;
                sum1 += x1 * x1 + x3 * x3;
            }
            float wave_sum = sum0 + sum1;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
            if (lane == 0u) s.red[wave] = wave_sum;
            lds_barrier();
            if (wave == 0u) {
                float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
                if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(group_size) + eps);
            }
            lds_barrier();
            const float inv = s.red[0];
            for (uint32_t base = tid * 4u; base < group_size; base += kThreads * 4u) {
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t i = base + j;
                    if (i < group_size) {
                        oi[i] = to_bf16((bf16_ptr(xi + i) * inv) * (1.0f + bf16_ptr(wi + i)));
                    }
                }
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

template <typename SharedT>
__device__ __forceinline__ void hc_inject_direct_m1(
    const runtime::WeightSlot& inject_w,
    const bf16_t* normed,
    bf16_t* inject_out,
    SharedT& s,
    uint32_t cta,
    uint32_t cta_base,
    uint32_t tid) {
    if (cta >= cta_base && cta < cta_base + kHc) {
        const uint32_t row = cta - cta_base;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        ConstGlobalPtr<bf16_t> wrow = as_global(
            static_cast<const bf16_t*>(inject_w.payload.bf16.data) +
            static_cast<uint64_t>(row) * kW);
        ConstGlobalPtr<bf16_t> ng = as_global(normed);
        float acc = 0.0f;
        for (uint32_t c = tid * 4u; c < kW; c += kThreads * 4u) {
            const short4_t wv = *reinterpret_cast<ConstGlobalPtr<short4_t>>(wrow + c);
            const short4_t xv = *reinterpret_cast<ConstGlobalPtr<short4_t>>(ng + c);
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        lds_barrier();
        if (warp == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) {
                const float inj_bf = __bfloat162float(__float2bfloat16(bsum)) *
                                     (1.0f / static_cast<float>(kHc));
                inject_out[row] = to_bf16(2.0f / (1.0f + __expf(-inj_bf)));
            }
        }
    }
}

__device__ __forceinline__ void hc_mix_reduce(
    const bf16_t* hc_up,
    const bf16_t* normed,
    bf16_t* mixed_out,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    if (cta < 10u) {
        const uint32_t i = cta * kThreads + tid;
        if (i < kH) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                const uint32_t off = h * kH + i;
                const float g = 1.0f / (1.0f + __expf(-bf16_ptr(hc_up + off)));
                acc += g * bf16_ptr(normed + off);
            }
            mixed_out[i] = to_bf16(acc / static_cast<float>(kHc));
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_ple_tail(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    bf16_t* hyper_cur,
    bf16_t* hyper_nxt,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    FlashNextSharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot) {
    uint8_t* sc = args.scratch;
    bf16_t* ple_key = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffPleKey);
    bf16_t* ple_val = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffPleVal);
    bf16_t* ple_kn = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffPleKeyNorm);
    bf16_t* ple_qn = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffPleQueryNorm);
    bf16_t* ple_dot = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffPleDotGate);
    bf16_t* ple_bcast = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffPleBcast);
    bf16_t* ple_cn = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffPleConvNorm);
    bf16_t* ple_sc = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffPleShortConv);

    const bf16_t* nk_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_key].device_ptr);
    const bf16_t* nq_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_query].device_ptr);
    rmsnorm_groups_bf16_all_ctas(ple_key, nk_w, ple_kn, kHc, kH, args.eps, ctrl, next_epoch, s, cta, tid);
    rmsnorm_groups_bf16_all_ctas(hyper_cur, nq_w, ple_qn, kHc, kH, args.eps, ctrl, next_epoch, s, cta, tid);

    if (cta < kHc) {
        const bf16_t* kp = ple_kn + cta * kH;
        const bf16_t* qp = ple_qn + cta * kH;
        float acc = 0.0f;
        for (uint32_t i = tid; i < kH; i += kThreads) acc += bf16_ptr(kp + i) * bf16_ptr(qp + i);
        const float dot = block_reduce_sum_256(acc, s, tid);
        if (tid == 0u) {
            const float dot_bf = __bfloat162float(__float2bfloat16(dot));
            const float scaled = __bfloat162float(
                __float2bfloat16(dot_bf * (1.0f / sqrtf(static_cast<float>(kH)))));
            const float mag = fabsf(scaled);
            const float root = sqrtf(mag > 1.0e-6f ? mag : 1.0e-6f);
            const float sign = scaled < 0.0f ? -1.0f : (scaled > 0.0f ? 1.0f : 0.0f);
            ple_dot[cta] = to_bf16(sign * root);
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 10u) {
        const uint32_t i = cta * kThreads + tid;
        const float v = bf16_ptr(ple_val + i);
#pragma unroll
        for (uint32_t h = 0u; h < kHc; ++h) {
            const float sig = 1.0f / (1.0f + expf(-bf16_ptr(ple_dot + h)));
            ple_bcast[h * kH + i] = to_bf16(v * sig);
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    const bf16_t* nc_w = static_cast<const bf16_t*>(args.params[ld.p_ple_norm_conv].device_ptr);
    rmsnorm_groups_bf16_all_ctas(ple_bcast, nc_w, ple_cn, kHc, kH, args.eps, ctrl, next_epoch, s, cta, tid);

    if (cta < 40u && slot < args.ple_conv_max_sequences && args.ple_conv_state_base != nullptr) {
        const uint32_t ch = cta * kThreads + tid;
        bf16_t* state = args.ple_conv_state_base +
            static_cast<uint64_t>(slot) * args.ple_conv_slot_stride +
            static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_layer_stride;
        float hist[kQwen4FlashNextPleConvHist];
#pragma unroll
        for (uint32_t i = 0u; i < kQwen4FlashNextPleConvHist; ++i)
            hist[i] = bf16_ptr(state + static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch);
        const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_ple_conv].device_ptr) +
                           static_cast<uint64_t>(ch) * 4u;
        const float x = bf16_ptr(ple_cn + ch);
        const float y = bf16_ptr(cw + 0u) * hist[0] + bf16_ptr(cw + 1u) * hist[3] +
                        bf16_ptr(cw + 2u) * hist[6] + bf16_ptr(cw + 3u) * x;
        ple_sc[ch] = to_bf16(y / (1.0f + expf(-y)));
#pragma unroll
        for (uint32_t i = 0u; i + 1u < kQwen4FlashNextPleConvHist; ++i)
            state[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i + 1u]);
        state[static_cast<uint64_t>(kQwen4FlashNextPleConvHist - 1u) * args.ple_conv_history_stride + ch] =
            to_bf16(x);
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 40u) {
        const uint32_t ch = cta * kThreads + tid;
        const float out_val =
            __bfloat162float(__float2bfloat16(bf16_ptr(ple_bcast + ch) + bf16_ptr(ple_sc + ch)));
        hyper_nxt[ch] = to_bf16(bf16_ptr(hyper_cur + ch) + out_val);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

template <uint32_t kTpSize = 4u>
__device__ __forceinline__ void run_gdn_core(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    FlashNextSharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot,
    bool gdn_tp4_split4) {
    uint8_t* sc = args.scratch;
    bf16_t* qkv = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffGdnQkv);
    bf16_t* z = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffGdnZ);
    const uint32_t gdn_val_heads = args.gdn_val_heads;
    const uint32_t gdn_key_heads = args.gdn_key_heads;
    const uint32_t gdn_key_feat = gdn_key_heads * kQwen4FlashNextGdnHeadDim;
    const uint32_t gdn_val_feat = gdn_val_heads * kQwen4FlashNextGdnHeadDim;
    const uint32_t gdn_conv_dim = 2u * gdn_key_feat + gdn_val_feat;
    bf16_t* b_buf = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffGdnAB);
    bf16_t* a_buf = b_buf + gdn_val_heads;
    bf16_t* act = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffGdnAct);
    float* nq = reinterpret_cast<float*>(sc + kQwen4FlashNextOffGdnNq);
    float* nk = reinterpret_cast<float*>(sc + kQwen4FlashNextOffGdnNk);
    float* rec = reinterpret_cast<float*>(sc + kQwen4FlashNextOffGdnRec);
    bf16_t* gated = reinterpret_cast<bf16_t*>(sc + kQwen4FlashNextOffGdnGated);

    if constexpr (kTpSize == 4u || kTpSize == 2u) {
        if (gdn_tp4_split4) {
            constexpr uint32_t qkv_nb = (kTpSize == 4u) ? 20u : 40u;
            constexpr uint32_t z_nb = (kTpSize == 4u) ? 12u : 24u;
            constexpr uint32_t splits = (kTpSize == 4u) ? 4u : 2u;
            const float* yprime_split =
                reinterpret_cast<const float*>(sc + kQwen4FlashNextScratchOffYprime);
            if (cta < qkv_nb + z_nb) {
                const bool is_z = (cta >= qkv_nb);
                const uint32_t nb = is_z ? (cta - qkv_nb) : cta;
                if (tid < 128u) {
                    float sum = 0.0f;
                    if (!is_z) {
#pragma unroll
                        for (uint32_t sp = 0u; sp < splits; ++sp)
                            sum += yprime_split[(sp * qkv_nb + nb) * 128u + tid];
                    } else {
#pragma unroll
                        for (uint32_t sp = 0u; sp < splits; ++sp)
                            sum += yprime_split[(80u + sp * z_nb + nb) * 128u + tid];
                    }
                    s.u.exl3.accum[tid] = sum;
                }
                lds_barrier();
                const uint32_t w_i = is_z ? ld.w_attn1 : ld.w_attn0;
                const uint16_t* svh =
                    static_cast<const uint16_t*>(args.weights[w_i].payload.exl3.svh);
                rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u,
                                    (is_z ? z : qkv) + nb * 128u, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }
    }

    if (slot < args.gdn_state.max_sequences) {
        const uint32_t conv_ctas = gdn_conv_dim >> 8u;
        const uint32_t k_cta_start = gdn_key_feat >> 8u;
        const uint32_t qk_ctas = k_cta_start * 2u;
        if (cta < conv_ctas) {
            const uint32_t ch = cta * kThreads + tid;
            bf16_t* cstate = args.gdn_state.conv_base +
                static_cast<uint64_t>(slot) * args.gdn_state.conv_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
            const float s0 = bf16_ptr(cstate + ch);
            const float s1 = bf16_ptr(cstate + args.gdn_state.conv_history_stride + ch);
            const float s2 = bf16_ptr(cstate + 2ull * args.gdn_state.conv_history_stride + ch);
            const bf16_t x_b = qkv[ch];
            const float x = bf16_ptr(&x_b);
            const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_attn0].device_ptr) +
                               static_cast<uint64_t>(ch) * 4u;
            const float y = bf16_ptr(cw + 0u) * s0 + bf16_ptr(cw + 1u) * s1 +
                            bf16_ptr(cw + 2u) * s2 + bf16_ptr(cw + 3u) * x;
            const bf16_t act_bf = to_bf16(y / (1.0f + expf(-y)));
            cstate[ch] = to_bf16(s1);
            cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
            cstate[2ull * args.gdn_state.conv_history_stride + ch] = x_b;
            if (cta >= qk_ctas) {
                act[ch] = act_bf;
            } else {
                const bool is_k = (cta >= k_cta_start);
                const uint32_t half = tid >> 7u;
                const uint32_t head = (cta & (k_cta_start - 1u)) * 2u + half;
                const uint32_t d = tid & 127u;
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const float xf = bf16_ptr(&act_bf);
                float ss = xf * xf;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
                if (lane == 0u) s.red[warp] = ss;
                lds_barrier();
                const uint32_t hbase = half * 4u;
                const float hss =
                    s.red[hbase] + s.red[hbase + 1u] + s.red[hbase + 2u] + s.red[hbase + 3u];
                const float inv = rsqrtf(hss + 1e-6f);
                const float post = is_k ? 1.0f : kInvSqrt128;
                float* dst = (is_k ? nk : nq) + head * kQwen4FlashNextGdnHeadDim;
                dst[d] = (xf * inv) * post;
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (slot < args.gdn_state.max_sequences) {
        auto run_rec = [&](auto vtile_tag) {
            constexpr uint32_t kVTile = decltype(vtile_tag)::value;
            constexpr uint32_t kV4 = kVTile / 4u;
            constexpr uint32_t kWk = 128u;
            constexpr uint32_t kWarps = 8u;
            constexpr uint32_t kRowsPerWave = kWk / kWarps;
            constexpr uint32_t kKStride = 32u / kV4;
            constexpr uint32_t kReps = kRowsPerWave / kKStride;
            constexpr uint32_t kCtaShift = (kVTile == 16u) ? 3u : 2u;
            constexpr uint32_t kCtaMask = (1u << kCtaShift) - 1u;
            const uint32_t total_tasks = gdn_val_heads << kCtaShift;

            const uint32_t grid_n = active_grid_size();
            for (uint32_t task = cta; task < total_tasks; task += grid_n) {
                const uint32_t v_head = task >> kCtaShift;
                const uint32_t vg = task & kCtaMask;
                const uint32_t v0 = vg * kVTile;
                const uint32_t qk_head = v_head / kGdnRep;
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t lane_v4 = lane & (kV4 - 1u);
                const uint32_t lane_k = lane / kV4;

                if (tid == 0u) {
                    const float dt_b = bf16_ptr(
                        static_cast<const bf16_t*>(args.params[ld.p_attn1].device_ptr) + v_head);
                    const float neg_exp_a = -__expf(bf16_ptr(
                        static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr) + v_head));
                    const float bv = bf16_ptr(b_buf + v_head);
                    const float av = bf16_ptr(a_buf + v_head);
                    s.u.gdn.beta = 1.0f / (1.0f + __expf(-bv));
                    s.u.gdn.d_t = __expf(neg_exp_a * __logf(1.0f + __expf(av + dt_b)));
                }

                const float* __restrict__ k_row = nk + qk_head * kWk;
                const float* __restrict__ q_row = nq + qk_head * kWk;
                float kq_local = 0.0f;
                float kl = 0.0f, ql = 0.0f;
                {
                    const uint32_t k_wave_base = warp * kRowsPerWave;
                    if (lane < kRowsPerWave) {
                        kl = k_row[k_wave_base + lane];
                        ql = q_row[k_wave_base + lane];
                        kq_local = kl * ql;
                    }
#pragma unroll
                    for (uint32_t off = 8u; off >= 1u; off >>= 1u)
                        kq_local += __shfl_xor(kq_local, off);
                }

                float* state_head = args.gdn_state.recurrent_base +
                    static_cast<uint64_t>(slot) * args.gdn_state.recurrent_slot_stride +
                    static_cast<uint64_t>(ld.state_index) * args.gdn_state.recurrent_layer_stride +
                    static_cast<uint64_t>(v_head) * kWk * 128u + v0 + lane_v4 * 4u;
                GlobalPtr<float> state_head_g = as_global(state_head);

                float4 s_reg[kReps];
                float4 kv_loc{0.f, 0.f, 0.f, 0.f};
                float4 sq_loc{0.f, 0.f, 0.f, 0.f};
                {
                    const uint32_t k_wave_base = warp * kRowsPerWave;
#pragma unroll
                    for (uint32_t r = 0u; r < kReps; ++r) {
                        const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                        const float4 sr = load_nt_f4(reinterpret_cast<ConstGlobalPtr<float4>>(
                            state_head_g + static_cast<size_t>(kk) * 128u));
                        s_reg[r] = sr;
                        const float kr = __shfl(kl, r * kKStride + lane_k);
                        const float qr = __shfl(ql, r * kKStride + lane_k);
                        kv_loc.x = __fmaf_rn(sr.x, kr, kv_loc.x);
                        kv_loc.y = __fmaf_rn(sr.y, kr, kv_loc.y);
                        kv_loc.z = __fmaf_rn(sr.z, kr, kv_loc.z);
                        kv_loc.w = __fmaf_rn(sr.w, kr, kv_loc.w);
                        sq_loc.x = __fmaf_rn(sr.x, qr, sq_loc.x);
                        sq_loc.y = __fmaf_rn(sr.y, qr, sq_loc.y);
                        sq_loc.z = __fmaf_rn(sr.z, qr, sq_loc.z);
                        sq_loc.w = __fmaf_rn(sr.w, qr, sq_loc.w);
                    }
                }
#pragma unroll
                for (uint32_t off = 16u; off >= kV4; off >>= 1u) {
                    kv_loc.x += __shfl_down(kv_loc.x, off);
                    kv_loc.y += __shfl_down(kv_loc.y, off);
                    kv_loc.z += __shfl_down(kv_loc.z, off);
                    kv_loc.w += __shfl_down(kv_loc.w, off);
                    sq_loc.x += __shfl_down(sq_loc.x, off);
                    sq_loc.y += __shfl_down(sq_loc.y, off);
                    sq_loc.z += __shfl_down(sq_loc.z, off);
                    sq_loc.w += __shfl_down(sq_loc.w, off);
                }
                if (lane_k == 0u) {
                    s.u.gdn.kv[warp][lane_v4] = kv_loc;
                    s.u.gdn.sq[warp][lane_v4] = sq_loc;
                    if (lane_v4 == 0u) s.u.gdn.kq[warp] = kq_local;
                }
                lds_barrier();

                float4 kv_sum{0.f, 0.f, 0.f, 0.f};
                float4 sq_sum{0.f, 0.f, 0.f, 0.f};
                float kq_dot = 0.0f;
#pragma unroll
                for (uint32_t w = 0u; w < kWarps; ++w) {
                    kv_sum.x += s.u.gdn.kv[w][lane_v4].x;
                    kv_sum.y += s.u.gdn.kv[w][lane_v4].y;
                    kv_sum.z += s.u.gdn.kv[w][lane_v4].z;
                    kv_sum.w += s.u.gdn.kv[w][lane_v4].w;
                    sq_sum.x += s.u.gdn.sq[w][lane_v4].x;
                    sq_sum.y += s.u.gdn.sq[w][lane_v4].y;
                    sq_sum.z += s.u.gdn.sq[w][lane_v4].z;
                    sq_sum.w += s.u.gdn.sq[w][lane_v4].w;
                    kq_dot += s.u.gdn.kq[w];
                }
                const float d_t = s.u.gdn.d_t;
                const float beta = s.u.gdn.beta;
                const bf16_t* vp = act + 2u * gdn_key_feat + v_head * 128u + v0 + lane_v4 * 4u;
                float4 delta;
                delta.x = (bf16_ptr(vp + 0u) - kv_sum.x * d_t) * beta;
                delta.y = (bf16_ptr(vp + 1u) - kv_sum.y * d_t) * beta;
                delta.z = (bf16_ptr(vp + 2u) - kv_sum.z * d_t) * beta;
                delta.w = (bf16_ptr(vp + 3u) - kv_sum.w * d_t) * beta;

                if (warp == 0u && lane_k == 0u) {
                    float4 out4;
                    out4.x = __fmaf_rn(sq_sum.x, d_t, delta.x * kq_dot);
                    out4.y = __fmaf_rn(sq_sum.y, d_t, delta.y * kq_dot);
                    out4.z = __fmaf_rn(sq_sum.z, d_t, delta.z * kq_dot);
                    out4.w = __fmaf_rn(sq_sum.w, d_t, delta.w * kq_dot);
                    *reinterpret_cast<float4*>(rec + v_head * 128u + v0 + lane_v4 * 4u) = out4;
                }
                const uint32_t k_wave_base = warp * kRowsPerWave;
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                    const float kr = __shfl(kl, r * kKStride + lane_k);
                    float4 s_new;
                    s_new.x = __fmaf_rn(s_reg[r].x, d_t, kr * delta.x);
                    s_new.y = __fmaf_rn(s_reg[r].y, d_t, kr * delta.y);
                    s_new.z = __fmaf_rn(s_reg[r].z, d_t, kr * delta.z);
                    s_new.w = __fmaf_rn(s_reg[r].w, d_t, kr * delta.w);
                    store_nt_f4(reinterpret_cast<GlobalPtr<float4>>(
                        state_head_g + static_cast<size_t>(kk) * 128u), s_new);
                }
                if (task + grid_n < total_tasks) lds_barrier();
            }
        };
        if constexpr (kTpSize == 4u) {
            run_rec(std::integral_constant<uint32_t, 16u>{});
        } else {
            run_rec(std::integral_constant<uint32_t, 32u>{});
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < gdn_val_heads) {
        const uint32_t v_head = cta;
        const float* rv = rec + v_head * 128u;
        const bf16_t* zv = z + v_head * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
        bf16_t* dst = gated + v_head * 128u;
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        if (warp == 0u) {
            float x0 = rv[lane * 4u + 0u], x1 = rv[lane * 4u + 1u];
            float x2 = rv[lane * 4u + 2u], x3 = rv[lane * 4u + 3u];
            float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
            const float inv = rsqrtf(ss / 128.0f + args.eps);
            auto apply = [&](uint32_t k, float x) -> bf16_t {
                const float x_norm = __bfloat162float(__float2bfloat16(x * inv));
                const float rn = x_norm * bf16_ptr(nw + k);
                const float gz = 1.0f / (1.0f + __expf(-bf16_ptr(zv + k)));
                return to_bf16(rn * gz);
            };
            const bf16_t b0 = apply(lane * 4u + 0u, x0);
            const bf16_t b1 = apply(lane * 4u + 1u, x1);
            const bf16_t b2 = apply(lane * 4u + 2u, x2);
            const bf16_t b3 = apply(lane * 4u + 3u, x3);
            dst[lane * 4u + 0u] = b0;
            dst[lane * 4u + 1u] = b1;
            dst[lane * 4u + 2u] = b2;
            dst[lane * 4u + 3u] = b3;
            const auto& w_out = args.weights[ld.w_attn4];
            if (w_out.format != kEncBf16) {
                const uint16_t* suh =
                    static_cast<const uint16_t*>(w_out.payload.exl3.suh) + v_head * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    bf16_ptr(&b0) * f16_bits_to_f32(suh[0]),
                    bf16_ptr(&b1) * f16_bits_to_f32(suh[1]),
                    bf16_ptr(&b2) * f16_bits_to_f32(suh[2]),
                    bf16_ptr(&b3) * f16_bits_to_f32(suh[3]),
                    lane, qsc, true);
                uint32_t* q_codes = reinterpret_cast<uint32_t*>(sc + kQwen4FlashNextScratchOffQCodes);
                float* q_scales = reinterpret_cast<float*>(sc + kQwen4FlashNextScratchOffQScales);
                q_codes[v_head * 32u + lane] = packed;
                if (lane == 0u) q_scales[v_head] = qsc;
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ bool better_router(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

template <typename SharedT>
__device__ __forceinline__ void top10_select_one_cta(
    const float* router_logits,
    int32_t* sel_expert,
    float* sel_weight,
    uint32_t* error_word,
    SharedT& s,
    uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;
    const float raw0 = router_logits[tid];
    const float raw1 = router_logits[tid + kThreads];
    uint32_t non_finite = (!isfinite(raw0) ? 1u : 0u) + (!isfinite(raw1) ? 1u : 0u);
    float v0 = isfinite(raw0) ? raw0 : -INFINITY;
    float v1 = isfinite(raw1) ? raw1 : -INFINITY;
    float best = block_reduce_max_256(fmaxf(v0, v1), s, tid);
    const float nf_f = block_reduce_sum_256(static_cast<float>(non_finite), s, tid);
#if defined(SHELF_GPU_MCU_HSACO)
    if (tid == 0u && nf_f > 0.0f) {
        fn_set_error_word(error_word, ::shelf::runtime::ProgramStatus::NUMERIC_ERROR);
    }
#else
    if (tid == 0u && nf_f > 0.0f && error_word != nullptr) {
        atomicCAS(error_word,
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR));
    }
#endif
    if (!isfinite(best)) best = 0.0f;
    v0 = expf(v0 - best);
    v1 = expf(v1 - best);
    const float sum = block_reduce_sum_256(v0 + v1, s, tid);
    const float inv_sum = sum > 0.0f ? (1.0f / sum) : 0.0f;
    v0 *= inv_sum;
    v1 *= inv_sum;

    float win_val[kTopK];
    int32_t win_idx[kTopK];
#pragma unroll
    for (uint32_t j = 0u; j < kTopK; ++j) {
        float lv = v0;
        int32_t li = static_cast<int32_t>(tid);
        if (better_router(v1, static_cast<int32_t>(tid + kThreads), lv, li)) {
            lv = v1;
            li = static_cast<int32_t>(tid + kThreads);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            const float ov = __shfl_down(lv, off, 32);
            const int32_t oi = __shfl_down(li, off, 32);
            if (better_router(ov, oi, lv, li)) {
                lv = ov;
                li = oi;
            }
        }
        if (lane == 0u) {
            s.red[warp] = lv;
            s.red[8u + warp] = __int_as_float(li);
        }
        lds_barrier();
        if (warp == 0u) {
            float bv = (lane < 8u) ? s.red[lane] : -1.0f;
            int32_t bi = (lane < 8u) ? __float_as_int(s.red[8u + lane]) : static_cast<int32_t>(kE);
#pragma unroll
            for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                const float ov = __shfl_down(bv, off, 32);
                const int32_t oi = __shfl_down(bi, off, 32);
                if (better_router(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0u) {
                s.red[16u] = bv;
                s.red[17u] = __int_as_float(bi);
            }
        }
        lds_barrier();
        const float wv = s.red[16u];
        const int32_t wi = __float_as_int(s.red[17u]);
        if (tid == 0u) {
            win_val[j] = wv;
            win_idx[j] = wi;
        }
        if (static_cast<int32_t>(tid) == wi) v0 = -1.0f;
        if (static_cast<int32_t>(tid + kThreads) == wi) v1 = -1.0f;
    }
    if (tid == 0u) {
        float sel_sum = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) sel_sum += win_val[j];
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) {
            sel_expert[j] = win_idx[j];
            sel_weight[j] = sel_sum > 0.0f ? (win_val[j] / sel_sum) : 0.0f;
        }

        for (uint32_t i = 1u; i < kTopK; ++i) {
            const int32_t key_e = sel_expert[i];
            const float key_w = sel_weight[i];
            int32_t j = static_cast<int32_t>(i) - 1;
            while (j >= 0 && sel_expert[j] > key_e) {
                sel_expert[j + 1] = sel_expert[j];
                sel_weight[j + 1] = sel_weight[j];
                --j;
            }
            sel_expert[j + 1] = key_e;
            sel_weight[j + 1] = key_w;
        }
    }
    lds_barrier();
}

__device__ __forceinline__ void run_moe_router_and_prequant_shared(
    const Qwen4FlashNextMegakernelArgs& args,
    const Qwen4FlashNextLayerDesc& ld,
    const bf16_t* post_norm,
    uint32_t* q_codes_u32,
    float* q_scales,
    Qwen4FlashNextCtrl* ctrl,
    uint64_t& next_epoch,
    FlashNextSharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
#if defined(SHELF_GPU_MCU_HSACO)
    const uint32_t lane = tid & 31u;
    ConstGlobalPtr<bf16_t> pn = as_global(post_norm);
    const uint32_t sp = warp & 1u;
    const uint32_t c_start = sp * 1280u + lane * 8u;

    for (uint32_t r_cta = cta; r_cta < 128u; r_cta += active_grid_size()) {
        const uint32_t e = r_cta * 4u + (warp >> 1u);
        ConstGlobalPtr<bf16_t> wr = as_global(
            static_cast<const bf16_t*>(args.weights[ld.w_router].payload.bf16.data) +
            static_cast<uint64_t>(e) * kH);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t iter = 0u; iter < 5u; ++iter) {
            const uint32_t c = c_start + iter * 256u;
            const short8_t wv = load_nt_s8(wr + c);
            const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(pn + c);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        lds_barrier();
        if (tid < 4u) {
            ctrl->router_logits[r_cta * 4u + tid] = s.red[tid * 2u] + s.red[tid * 2u + 1u];
        }
        if (r_cta + active_grid_size() < 128u) lds_barrier();
    }

#else
    const uint32_t lane = tid & 31u;

    const uint32_t e = cta * 4u + (warp >> 1u);
    const uint32_t sp = warp & 1u;
    ConstGlobalPtr<bf16_t> wr = as_global(
        static_cast<const bf16_t*>(args.weights[ld.w_router].payload.bf16.data) +
        static_cast<uint64_t>(e) * kH);
    ConstGlobalPtr<bf16_t> pn = as_global(post_norm);
    float acc = 0.0f;
    const uint32_t c_start = sp * 1280u + lane * 8u;
#pragma unroll
    for (uint32_t iter = 0u; iter < 5u; ++iter) {
        const uint32_t c = c_start + iter * 256u;
        const short8_t wv = load_nt_s8(wr + c);
        const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(pn + c);
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
    if (lane == 0u) s.red[warp] = acc;
    lds_barrier();
    if (tid < 4u) {
        ctrl->router_logits[cta * 4u + tid] = s.red[tid * 2u] + s.red[tid * 2u + 1u];
    }

#endif
    if (cta < 5u && ld.w_shared_gate_proj != runtime::kNoWeight) {

        const uint32_t gw = cta * 8u + warp;
        const bool is_up = (gw >= 20u);
        const uint32_t kc = is_up ? (gw - 20u) : gw;
        const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
        if (sw.format != kEncBf16) {
            const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
            quantize_128_chunk_suh(post_norm, nullptr, suh, kc, lane, true,
                                   q_codes_u32 + gw * 32u, q_scales + gw);
        }
    } else if (cta == 5u && warp == 0u && ld.w_shared_gate != runtime::kNoWeight) {
        ConstGlobalPtr<bf16_t> ws = as_global(
            static_cast<const bf16_t*>(args.weights[ld.w_shared_gate].payload.bf16.data));
        float sg_acc = 0.0f;
        for (uint32_t c = lane * 8u; c < kH; c += 256u) {
            const short8_t wv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(ws + c);
            const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(pn + c);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) sg_acc += bf16_short(wv[j]) * bf16_short(xv[j]);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) sg_acc += __shfl_down(sg_acc, off, 32);
        if (lane == 0u) ctrl->shared_logit = sg_acc;
    }
    grid_barrier(ctrl, next_epoch, tid);
}

}
