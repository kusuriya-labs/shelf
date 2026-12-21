#pragma once
#include <shelf/components/tp/p2p_protocol_contract.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/kernels/arch/qsa/detail/qsa_common.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/rotg4_far_lru_device.h>
#include <shelf/kernels/fused/exl3/group_body.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/runtime/program/device_program.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace shelf::kernel {

inline bool valid_tp4_geometry(const Qwen4_35bMegakernelArgs& args) {
    return args.tp_rank < 4u && args.fg_aborted != nullptr &&
           args.local_experts == kQwen4_35bExperts && args.expert_begin == 0u &&
           args.moe_inter == kQwen4_35bMoeInter / 4u &&
           args.gdn_val_heads == kQwen4_35bGdnValHeads / 4u &&
           args.gdn_key_heads == kQwen4_35bGdnKeyHeads / 4u &&
           args.qsa_num_heads == kQwen4_35bQHeads / 4u && args.qsa_kv_heads == 1u &&
           (args.kv_dtype == KVCacheDType::BF16 || args.kv_dtype == KVCacheDType::ROTG4);
}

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

__device__ __forceinline__ uint2 load_g_u2(ConstGlobalPtr<uint8_t> p) {
    const u32x2_t v = *reinterpret_cast<ConstGlobalPtr<u32x2_t>>(p);
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ uint4 load_g_u4_bf16(ConstGlobalPtr<bf16_t> p) {
    const u32x4_t v = *reinterpret_cast<ConstGlobalPtr<u32x4_t>>(p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint32_t load_nt_u32(ConstGlobalPtr<uint32_t> p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ uint2 load_nt_u2(ConstGlobalPtr<uint8_t> p) {
    const u32x2_t v = __builtin_nontemporal_load(reinterpret_cast<ConstGlobalPtr<u32x2_t>>(p));
    return make_uint2(v[0], v[1]);
}

__device__ __forceinline__ uint4 load_nt_u4(ConstGlobalPtr<uint8_t> p) {
    const u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<ConstGlobalPtr<u32x4_t>>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint4 load_nt_u4_bf16(ConstGlobalPtr<bf16_t> p) {
    const u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<ConstGlobalPtr<u32x4_t>>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float hc_fdot2_bf16(uint32_t a, uint32_t b, float acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_fdot2_f32_bf16(
        __builtin_bit_cast(short2_t, a), __builtin_bit_cast(short2_t, b), acc, false);
#else
    acc = __fmaf_rn(__uint_as_float(a << 16u), __uint_as_float(b << 16u), acc);
    return __fmaf_rn(__uint_as_float(a & 0xFFFF0000u), __uint_as_float(b & 0xFFFF0000u), acc);
#endif
}

__device__ __forceinline__ uint32_t hc_i8x2_to_bf16x2_u32(int32_t a, int32_t b) {
    const uint32_t fa = __float_as_uint(static_cast<float>(a));
    const uint32_t fb = __float_as_uint(static_cast<float>(b));
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_perm(fb, fa, 0x07060302u);
#else
    return (fa >> 16u) | (fb & 0xFFFF0000u);
#endif
}

__device__ __forceinline__ short8_t hc_unpack_i8x8_to_short8(uint32_t c0, uint32_t c1) {
    const uint32_t b0 = hc_i8x2_to_bf16x2_u32(
        static_cast<int8_t>(c0 & 0xFFu), static_cast<int8_t>((c0 >> 8u) & 0xFFu));
    const uint32_t b1 = hc_i8x2_to_bf16x2_u32(
        static_cast<int8_t>((c0 >> 16u) & 0xFFu), static_cast<int8_t>((c0 >> 24u) & 0xFFu));
    const uint32_t b2 = hc_i8x2_to_bf16x2_u32(
        static_cast<int8_t>(c1 & 0xFFu), static_cast<int8_t>((c1 >> 8u) & 0xFFu));
    const uint32_t b3 = hc_i8x2_to_bf16x2_u32(
        static_cast<int8_t>((c1 >> 16u) & 0xFFu), static_cast<int8_t>((c1 >> 24u) & 0xFFu));
    return __builtin_bit_cast(short8_t, make_uint4(b0, b1, b2, b3));
}

__device__ __forceinline__ void hc_unpack_i8x16_to_bf16x2(uint4 w, uint32_t (&wb)[8]) {
    wb[0] = hc_i8x2_to_bf16x2_u32(static_cast<int8_t>(w.x & 0xFFu),
                                  static_cast<int8_t>((w.x >> 8u) & 0xFFu));
    wb[1] = hc_i8x2_to_bf16x2_u32(static_cast<int8_t>((w.x >> 16u) & 0xFFu),
                                  static_cast<int8_t>((w.x >> 24u) & 0xFFu));
    wb[2] = hc_i8x2_to_bf16x2_u32(static_cast<int8_t>(w.y & 0xFFu),
                                  static_cast<int8_t>((w.y >> 8u) & 0xFFu));
    wb[3] = hc_i8x2_to_bf16x2_u32(static_cast<int8_t>((w.y >> 16u) & 0xFFu),
                                  static_cast<int8_t>((w.y >> 24u) & 0xFFu));
    wb[4] = hc_i8x2_to_bf16x2_u32(static_cast<int8_t>(w.z & 0xFFu),
                                  static_cast<int8_t>((w.z >> 8u) & 0xFFu));
    wb[5] = hc_i8x2_to_bf16x2_u32(static_cast<int8_t>((w.z >> 16u) & 0xFFu),
                                  static_cast<int8_t>((w.z >> 24u) & 0xFFu));
    wb[6] = hc_i8x2_to_bf16x2_u32(static_cast<int8_t>(w.w & 0xFFu),
                                  static_cast<int8_t>((w.w >> 8u) & 0xFFu));
    wb[7] = hc_i8x2_to_bf16x2_u32(static_cast<int8_t>((w.w >> 16u) & 0xFFu),
                                  static_cast<int8_t>((w.w >> 24u) & 0xFFu));
}

__device__ __forceinline__ float hc_dot8_bf16x2_acc(uint4 a, uint4 b, float acc) {
    acc = hc_fdot2_bf16(a.x, b.x, acc);
    acc = hc_fdot2_bf16(a.y, b.y, acc);
    acc = hc_fdot2_bf16(a.z, b.z, acc);
    return hc_fdot2_bf16(a.w, b.w, acc);
}

__device__ __forceinline__ float hc_dot16_bf16x2(const uint32_t (&wb)[8], uint4 x0, uint4 x1) {
    float acc = 0.0f;
    acc = hc_fdot2_bf16(wb[0], x0.x, acc);
    acc = hc_fdot2_bf16(wb[1], x0.y, acc);
    acc = hc_fdot2_bf16(wb[2], x0.z, acc);
    acc = hc_fdot2_bf16(wb[3], x0.w, acc);
    acc = hc_fdot2_bf16(wb[4], x1.x, acc);
    acc = hc_fdot2_bf16(wb[5], x1.y, acc);
    acc = hc_fdot2_bf16(wb[6], x1.z, acc);
    return hc_fdot2_bf16(wb[7], x1.w, acc);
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

constexpr uint32_t kGrid = kQwen4_35bGrid;
__device__ __forceinline__ uint32_t active_grid() {
#if defined(SHELF_GPU_MCU_HSACO)
    return __builtin_amdgcn_readfirstlane(gridDim.x);
#else
    return kGrid;
#endif
}
constexpr uint32_t kThreads = kQwen4_35bThreads;  // 256
constexpr uint32_t kH = kQwen4_35bHidden;         // 2048
constexpr uint32_t kHc = kQwen4_35bHc;            // 4
constexpr uint32_t kW = kQwen4_35bWidth;          // 8192
constexpr uint32_t kE = kQwen4_35bExperts;        // 256
constexpr uint32_t kTopK = kQwen4_35bTopK;        // 8
constexpr uint32_t kI = kQwen4_35bMoeInter;       // 512

static_assert(kQwen4_35bScratchOffQCodes - kQwen4_35bScratchOffYprime >=
                  8u * kQwen4_35bHidden * sizeof(float),
              "yprime_split scratch capacity exceeded");
static_assert(kQwen4_35bScratchOffQScales - kQwen4_35bScratchOffQCodes >= 320u * 128u,
              "q_codes scratch capacity exceeded");
static_assert(kQwen4_35bScratchOffUnion - kQwen4_35bScratchOffQScales >= 1024u * sizeof(float),
              "q_scales scratch capacity exceeded");

constexpr uint32_t kRotG4PartialFloats = 258u;
constexpr size_t kQsaPartialFloats = static_cast<size_t>(kQwen4_35bGrid) * 8u * kRotG4PartialFloats;
constexpr size_t kQsaQueryBytes = static_cast<size_t>(kQwen4_35bGrid) * 8u * 256u * sizeof(_Float16);
constexpr size_t kQsaMetaOffset = kQwen4_35bVerifyOffAttnPartials - 1024u;
constexpr size_t kQsaTopkBytes = (16u * 2048u + 2u * kGrid + 32u) * sizeof(uint32_t);
static_assert(kGrid <= kQwen4_35bGrid && kQwen4_35bVerifyMaxM <= 64u);
static_assert(kQsaTopkBytes <= kQsaPartialFloats * sizeof(float));
static_assert(kQwen4_35bVerifyOffAttnPartials + kQsaPartialFloats * sizeof(float) + kQsaQueryBytes <=
              kQwen4_35bVerifyTotalFixedScratchBytes);
static_assert(kQwen4_35bVerifyQsaSharedOffAttnOut + kQwen4_35bVerifyMaxM * 16384u <= kQsaMetaOffset);
static_assert(kQsaMetaOffset + 704u + 5u * sizeof(uint32_t) <= kQwen4_35bVerifyOffAttnPartials);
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

struct alignas(16) Qwen4SharedMem {
    alignas(16) uint8_t args_buf[sizeof(Qwen4_35bMegakernelArgs)];
    alignas(16) uint8_t ld_buf[sizeof(Qwen4_35bLayerDesc)];
    uint64_t base_epoch;
    uint64_t tp_ar_target;
    uint32_t cta_lds;
    uint32_t tile;
    uint32_t moe_waited;
    uint32_t tp_seq;
    uint32_t fused_o_proj_splits;
    uint32_t fused_o_proj_w;
    int32_t sel_expert[kTopK];
    alignas(16) float red[256];
    union {
        struct {
            alignas(16) float accum[256];
            alignas(16) uint32_t shared_q_codes[512];
            float shared_q_scales[16];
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

static_assert(sizeof(Qwen4SharedMem) <= 16384u, "SharedMem must stay within 16 KiB for gfx1201");

struct alignas(16) Qwen4VerifyQCache {
    alignas(16) uint32_t codes[64u * 34u];
    float scales[64u];
};

struct Qwen4VerifyRoutes {
    static constexpr uint32_t kGroups = kQwen4_35bVerifyMaxM * kTopK / 32u;
    uint32_t row_mask[2][kE];
    uint32_t first_pair[kE];
    uint32_t expert_rank[kE];
    uint32_t first_mask[kGroups];
    uint32_t group_base[kGroups];
    uint16_t pair_expert[kQwen4_35bVerifyMaxM * kTopK];
};

static_assert(kThreads == kE && kQwen4_35bVerifyMaxM == 64u);
static_assert(sizeof(Qwen4VerifyQCache) <= 8u * 16u * 36u * sizeof(bf16_t));

__device__ __forceinline__ void group_verify_routes(
    Qwen4_35bVerifyCtrl& ctrl, Qwen4VerifyRoutes& routes, uint32_t rows,
    uint32_t tid) {
    routes.row_mask[0][tid] = 0u;
    routes.row_mask[1][tid] = 0u;
    routes.first_pair[tid] = UINT32_MAX;
    if (tid < Qwen4VerifyRoutes::kGroups) routes.first_mask[tid] = 0u;
    __syncthreads();
    for (uint32_t idx = tid; idx < rows * kTopK; idx += kThreads) {
        const uint32_t m = idx / kTopK;
        const uint32_t eid = static_cast<uint32_t>(ctrl.sel_expert[m][idx % kTopK]);
        atomicOr(&routes.row_mask[m >> 5u][eid], 1u << (m & 31u));
        atomicMin(&routes.first_pair[eid], idx);
        routes.pair_expert[idx] = static_cast<uint16_t>(eid);
    }
    lds_barrier();
    const uint32_t first = routes.first_pair[tid];
    if (first != UINT32_MAX) atomicOr(&routes.first_mask[first >> 5u], 1u << (first & 31u));
    lds_barrier();
    if (tid < 32u) {
        const uint32_t count = tid < Qwen4VerifyRoutes::kGroups ? __popc(routes.first_mask[tid]) : 0u;
        uint32_t prefix = count;
#pragma unroll
        for (uint32_t off = 1u; off < Qwen4VerifyRoutes::kGroups; off <<= 1u) {
            const uint32_t prev = __shfl_up(prefix, off, 32);
            if (tid >= off) prefix += prev;
        }
        if (tid < Qwen4VerifyRoutes::kGroups) routes.group_base[tid] = prefix - count;
        if (tid == Qwen4VerifyRoutes::kGroups - 1u) ctrl.unique_count = prefix;
    }
    lds_barrier();
    if (first != UINT32_MAX) {
        const uint32_t group = first >> 5u;
        const uint32_t before = (1u << (first & 31u)) - 1u;
        const uint32_t rank = routes.group_base[group] + __popc(routes.first_mask[group] & before);
        routes.expert_rank[tid] = rank;
        ctrl.unique_expert_id[rank] = static_cast<int32_t>(tid);
        ctrl.unique_pair_count[rank] = __popc(routes.row_mask[0][tid]) + __popc(routes.row_mask[1][tid]);
    }
    lds_barrier();
    for (uint32_t idx = tid; idx < rows * kTopK; idx += kThreads) {
        const uint32_t local = routes.pair_expert[idx];
        if (local == UINT16_MAX) continue;
        const uint32_t m = idx / kTopK;
        const uint32_t rank = routes.expert_rank[local];
        const uint32_t before = (1u << (m & 31u)) - 1u;
        const uint32_t pos = __popc(routes.row_mask[m >> 5u][local] & before) +
                             (m >= 32u ? __popc(routes.row_mask[0][local]) : 0u);
        ctrl.unique_pair_m[rank][pos] = static_cast<uint8_t>(m);
        ctrl.unique_pair_k[rank][pos] = static_cast<uint8_t>(idx % kTopK);
    }
}

struct alignas(16) Qwen4VerifySharedMem {
    alignas(16) uint8_t args_buf[sizeof(Qwen4_35bMegakernelArgs)];
    alignas(16) uint8_t ld_buf[sizeof(Qwen4_35bLayerDesc)];
    uint64_t base_epoch;
    uint32_t cta_lds;
    uint32_t tile;
    uint32_t moe_waited;
    uint32_t tp_seq;
    uint32_t fused_o_proj_splits;
    uint32_t fused_o_proj_w;
    uint32_t cfg_lin_n;
    uint32_t cfg_lin_nblocks;
    uint32_t cfg_lin_kchunks;
    uint32_t cfg_lin_ksplits;
    uint32_t cfg_total_tasks;
    uint32_t cfg_moe_full;
    uint32_t cfg_moe_rem;
    uint32_t cfg_moe_routed_split;
    uint32_t cfg_w_idx;
    uint32_t cfg_lin_in_off;
    uint32_t cfg_lin_in_m_stride;
    uint32_t cfg_lin_out_off;
    uint32_t cfg_lin_out_m_stride;
    alignas(16) float red[256];
    union {
        Qwen4VerifyRoutes routes;
        struct {
            union {
                alignas(16) float accum[kQwen4_35bVerifyTileM * 128u];
                alignas(16) bf16_t w_lds[8u * 16u * 36u];
                Qwen4VerifyQCache qcache;
            };
            uint32_t q_base_lds[kQwen4_35bVerifyMaxM];
            uint32_t in_off_lds[kQwen4_35bVerifyMaxM];
            uint32_t out_off_lds[kQwen4_35bVerifyMaxM];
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
        alignas(16) bf16_t idx_q[512];
        alignas(16) bf16_t idx_q_grp[8][512];
        struct {
            uint32_t hist[2048];
        } sel;
        struct {
            uint32_t scores[2048];
            uint32_t hist[256];
            uint32_t wsum[8];
            uint32_t pick_bin;
            uint32_t pick_rem;
        } sel_fast;
        alignas(16) bf16_t ple_tree_snap[2][kQwen4_35bPleConvHist][kThreads];
        struct {
            union {
                alignas(16) _Float16 tile[16][260];
                alignas(16) float scores_w[8][8][16];
            } kv;
            alignas(16) _Float16 p_tile[16][16];
            float k_svec[16];
            float v_svec[16];
            float m_run[8];
            float l_run[8];
            float alpha[8];
            const uint8_t* k_ptrs[16];
            const uint8_t* v_ptrs[16];
            uint8_t tok_flags[16];
        } attn;
    } u;
};

static_assert(sizeof(Qwen4VerifySharedMem) <= 16384u, "VerifySharedMem must stay within 16 KiB for gfx1201");

__device__ __forceinline__ float bf16_ptr(const bf16_t* p) {
    return __uint_as_float(static_cast<uint32_t>(p->data) << 16u);
}

__device__ __forceinline__ float bf16_short(short s) {
    return __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(s)) << 16u);
}

__device__ __forceinline__ bf16_t to_bf16(float x) {
    return bf16_t{f32_to_bf16_rne_device(x)};
}

__device__ __forceinline__ void grid_barrier(Qwen4_35bCtrl* ctrl, uint64_t& base_epoch,
                                             uint32_t tid, uint32_t grid = active_grid()) {
    GlobalPtr<Qwen4_35bCtrl> gctrl = as_global(ctrl);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (tid == 0u) {
        const uint64_t target = ++base_epoch;
        const uint64_t expected = (grid == kGrid)
            ? (target << 7u)
            : (target * static_cast<uint64_t>(grid));
        const uint64_t old = __scoped_atomic_fetch_add(
            &gctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == expected - 1ull) {
            __scoped_atomic_store_n(&gctrl->flag, target, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&gctrl->flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
                   target) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    lds_barrier();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ void grid_barrier_reset_queues(
    Qwen4_35bCtrl* ctrl, uint64_t& base_epoch, uint32_t tid, uint32_t grid = active_grid()) {
    GlobalPtr<Qwen4_35bCtrl> gctrl = as_global(ctrl);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (tid == 0u) {
        const uint64_t target = ++base_epoch;
        const uint64_t expected = (grid == kGrid)
            ? (target << 7u)
            : (target * static_cast<uint64_t>(grid));
        const uint64_t old = __scoped_atomic_fetch_add(
            &gctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == expected - 1ull) {
            __scoped_atomic_store_n(&gctrl->plan_ready, 0u, __ATOMIC_RELAXED,
                                    __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&gctrl->queue_p1, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&gctrl->queue_p2, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
            __scoped_atomic_store_n(&gctrl->flag, target, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(&gctrl->flag, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) <
                   target) {
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    lds_barrier();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ uint32_t bf16x2_add_packed(uint32_t ov, uint32_t pv) {
    const float lo =
        __uint_as_float((ov & 0xffffu) << 16u) + __uint_as_float((pv & 0xffffu) << 16u);
    const float hi =
        __uint_as_float(ov & 0xffff0000u) + __uint_as_float(pv & 0xffff0000u);
    const uint32_t b0 = static_cast<uint32_t>(to_bf16(lo).data);
    const uint32_t b1 = static_cast<uint32_t>(to_bf16(hi).data);
    return b0 | (b1 << 16u);
}

__device__ __forceinline__ uint4 bf16x8_add_u4(uint4 a, uint4 b) {
    uint4 out;
    out.x = bf16x2_add_packed(a.x, b.x);
    out.y = bf16x2_add_packed(a.y, b.y);
    out.z = bf16x2_add_packed(a.z, b.z);
    out.w = bf16x2_add_packed(a.w, b.w);
    return out;
}

__device__ __forceinline__ uint64_t tp_ld64_sys(const uint64_t* p) {
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ void tp_st64_sys(uint64_t* p, uint64_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}

__device__ __forceinline__ uint32_t tp_ld32_sys(const uint32_t* p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    uint32_t v;
    asm volatile("global_load_b32 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0"
                 : "=v"(v) : "v"(p) : "memory");
    return v;
#else
    return __hip_atomic_load(p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void tp_st32_sys(uint32_t* p, uint32_t v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("global_store_b32 %0, %1, off scope:SCOPE_SYS"
                 :: "v"(p), "v"(v) : "memory");
#else
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
}

__device__ __forceinline__ void tp_st128_sys(uint4* p, uint4 v) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 vv = {v.x, v.y, v.z, v.w};
    asm volatile("global_store_b128 %0, %1, off scope:SCOPE_SYS" :: "v"(p), "v"(vv) : "memory");
#else
    uint64_t* const q = reinterpret_cast<uint64_t*>(p);
    tp_st64_sys(q, static_cast<uint64_t>(v.x) | (static_cast<uint64_t>(v.y) << 32u));
    tp_st64_sys(q + 1, static_cast<uint64_t>(v.z) | (static_cast<uint64_t>(v.w) << 32u));
#endif
}

__device__ __forceinline__ uint4 tp_ld128_sys(const uint4* p) {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));
    u32x4 vv;
    asm volatile("global_load_b128 %0, %1, off scope:SCOPE_SYS\n\ts_wait_loadcnt 0" : "=v"(vv) : "v"(p) : "memory");
    return make_uint4(vv[0], vv[1], vv[2], vv[3]);
#else
    const uint64_t* const q = reinterpret_cast<const uint64_t*>(p);
    const uint64_t lo = tp_ld64_sys(q);
    const uint64_t hi = tp_ld64_sys(q + 1);
    return make_uint4(
        static_cast<uint32_t>(lo),
        static_cast<uint32_t>(lo >> 32u),
        static_cast<uint32_t>(hi),
        static_cast<uint32_t>(hi >> 32u));
#endif
}

__device__ __forceinline__ void tp_ar_link_wake(const Qwen4_35bMegakernelArgs& args, uint32_t seq) {
    if (args.fg_peer_flags != nullptr) {
        tp_st32_sys(&args.fg_peer_flags[6u], seq);
    }
}

__device__ __forceinline__ void tp_wait_stores() {
#if defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12__)
    asm volatile("s_wait_storecnt 0" ::: "memory");
#else
    __threadfence_system();
#endif
}

__device__ __forceinline__ uint32_t tp_zero_lanes(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return ::shelf::runtime::p2p_zero_lane_mask(a, b, c, d);
}

__device__ __forceinline__ void tp_fg_slot_ptrs_raw(
    void* fg_my_inbox,
    void* fg_peer_inbox,
    uint32_t slot,
    uint4*& peer_w,
    uint32_t*& peer_m,
    uint4*& my_w,
    uint32_t*& my_m) {
    const size_t slot_off = static_cast<size_t>(slot) * kQwen4_35bFgSlotBytes;
    uint8_t* const peer_base = static_cast<uint8_t*>(fg_peer_inbox) + slot_off;
    uint8_t* const my_base = static_cast<uint8_t*>(fg_my_inbox) + slot_off;
    peer_w = reinterpret_cast<uint4*>(peer_base);
    peer_m = reinterpret_cast<uint32_t*>(peer_base + kQwen4_35bFgSlotPayloadBytes);
    my_w = reinterpret_cast<uint4*>(my_base);
    my_m = reinterpret_cast<uint32_t*>(my_base + kQwen4_35bFgSlotPayloadBytes);
}

__device__ __forceinline__ void tp_fg_slot_ptrs(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t slot,
    uint4*& peer_w,
    uint32_t*& peer_m,
    uint4*& my_w,
    uint32_t*& my_m) {
    tp_fg_slot_ptrs_raw(args.fg_my_inbox, args.fg_peer_inbox, slot, peer_w, peer_m, my_w, my_m);
}

__device__ __forceinline__ void tp_ll_send(uint4* peer_w, uint32_t* peer_m, uint32_t k, uint4 v) {
    const uint32_t e0 = ::shelf::runtime::p2p_ll_encode_word(v.x);
    const uint32_t e1 = ::shelf::runtime::p2p_ll_encode_word(v.y);
    const uint32_t e2 = ::shelf::runtime::p2p_ll_encode_word(v.z);
    const uint32_t e3 = ::shelf::runtime::p2p_ll_encode_word(v.w);
    const uint32_t z = tp_zero_lanes(e0, e1, e2, e3);
    if (z == 0u) {
        tp_st128_sys(peer_w + k, make_uint4(e0, e1, e2, e3));
    } else {
        auto* dst = reinterpret_cast<uint32_t*>(peer_w + k);
        if (e0) tp_st32_sys(dst, e0);
        if (e1) tp_st32_sys(dst + 1, e1);
        if (e2) tp_st32_sys(dst + 2, e2);
        if (e3) tp_st32_sys(dst + 3, e3);
        tp_st32_sys(peer_m + k, ::shelf::runtime::p2p_ll_mask_word(z));
    }
}

__device__ __forceinline__ uint4 tp_ll_recv_ptrs(
    uint32_t* fg_aborted, uint32_t* error_word, uint4* my_w, uint32_t* my_m, uint32_t k) {
    uint4 w = make_uint4(0u, 0u, 0u, 0u);
    constexpr uint32_t kTpLlWatchdogTicks = 500000000u;
    uint32_t start_ts = 0u;
    bool used_mask = false;
    for (uint32_t spins = 1u;; ++spins) {
        w = tp_ld128_sys(my_w + k);
        const uint32_t zl = tp_zero_lanes(w.x, w.y, w.z, w.w);
        if (zl == 0u) break;
        const uint32_t m = tp_ld32_sys(my_m + k);
        if (::shelf::runtime::p2p_ll_is_complete(w.x, w.y, w.z, w.w, m, used_mask)) {
            break;
        }
        if ((spins & 255u) == 0u) {
            bool timed_out = false;
            const uint32_t now_ts = static_cast<uint32_t>(wall_clock64());
            if (spins == 256u) {
                start_ts = now_ts;
            } else if (static_cast<uint32_t>(now_ts - start_ts) >= kTpLlWatchdogTicks) {
                timed_out = true;
            }
            if (timed_out || (fg_aborted && tp_ld32_sys(fg_aborted))) {
                if (timed_out && fg_aborted) {
                    tp_st32_sys(fg_aborted, 1u);
                }
                if (error_word) {
                    tp_st32_sys(error_word,
                                static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
                }
                return make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    tp_st128_sys(my_w + k, make_uint4(0u, 0u, 0u, 0u));
    if (used_mask) {
        tp_st32_sys(my_m + k, 0u);
    }
    return make_uint4(::shelf::runtime::p2p_ll_decode_word(w.x),
                      ::shelf::runtime::p2p_ll_decode_word(w.y),
                      ::shelf::runtime::p2p_ll_decode_word(w.z),
                      ::shelf::runtime::p2p_ll_decode_word(w.w));
}

__device__ __forceinline__ uint4 tp_ll_recv(
    const Qwen4_35bMegakernelArgs& args, uint4* my_w, uint32_t* my_m, uint32_t k) {
    return tp_ll_recv_ptrs(args.fg_aborted, args.error_word, my_w, my_m, k);
}

__device__ __forceinline__ void tp_allreduce_store_f32(float4* out4, uint32_t i, uint4 own, uint4 peer) {
    auto add_lo = [](uint32_t a, uint32_t b) -> float {
        return __uint_as_float((a & 0xffffu) << 16u) + __uint_as_float((b & 0xffffu) << 16u);
    };
    auto add_hi = [](uint32_t a, uint32_t b) -> float {
        return __uint_as_float(a & 0xffff0000u) + __uint_as_float(b & 0xffff0000u);
    };
    out4[i * 2u + 0u] = make_float4(add_lo(own.x, peer.x), add_hi(own.x, peer.x),
                                    add_lo(own.y, peer.y), add_hi(own.y, peer.y));
    out4[i * 2u + 1u] = make_float4(add_lo(own.z, peer.z), add_hi(own.z, peer.z),
                                    add_lo(own.w, peer.w), add_hi(own.w, peer.w));
}

template <typename SmemT>
__device__ __forceinline__ void tp_allreduce_bf16_rows_ptrs(
    uint32_t tp_size,
    void* fg_my_inbox,
    void* fg_peer_inbox,
    uint32_t* fg_aborted,
    uint32_t* error_word,
    Qwen4_35bCtrl* ctrl,
    bf16_t* buf,
    uint32_t rows,
    uint64_t& next_epoch,
    SmemT& s,
    uint32_t cta,
    uint32_t tid) {
    if (tp_size <= 1u) return;
    const uint32_t seq = s.tp_seq + 1u;
    const uint32_t slot = seq & 1u;
    const uint32_t n_u4 = rows * 256u;
    const uint32_t grid = active_grid();
    const uint32_t words_per_cta =
        (n_u4 <= grid * 16u) ? 16u : ((n_u4 <= grid * 32u) ? 32u : kThreads);
    if (tid < words_per_cta) {
        uint4* peer_w = nullptr;
        uint32_t* peer_m = nullptr;
        uint4* my_w = nullptr;
        uint32_t* my_m = nullptr;
        tp_fg_slot_ptrs_raw(fg_my_inbox, fg_peer_inbox, slot, peer_w, peer_m, my_w, my_m);
        uint4* const buf4 = reinterpret_cast<uint4*>(buf);
        for (uint32_t idx = cta * words_per_cta + tid; idx < n_u4; idx += grid * words_per_cta) {
            const uint4 own = buf4[idx];
            tp_ll_send(peer_w, peer_m, idx, own);
            const uint4 peer = tp_ll_recv_ptrs(fg_aborted, error_word, my_w, my_m, idx);
            buf4[idx] = bf16x8_add_u4(own, peer);
        }
        tp_wait_stores();
    }
    lds_barrier();
    if (tid == 0u) s.tp_seq = seq;
    grid_barrier(ctrl, next_epoch, tid);
}

template <typename SmemT>
__device__ __forceinline__ void tp_allreduce_bf16_rows(
    const Qwen4_35bMegakernelArgs& args,
    bf16_t* buf,
    uint32_t rows,
    uint64_t& next_epoch,
    SmemT& s,
    uint32_t cta,
    uint32_t tid) {
    tp_allreduce_bf16_rows_ptrs(
        args.tp_size, args.fg_my_inbox, args.fg_peer_inbox, args.fg_aborted, args.error_word,
        args.ctrl, buf, rows, next_epoch, s, cta, tid);
}
template <typename SmemT>
__device__ __forceinline__ void tp_allreduce_bf16_rows_f32(
    const Qwen4_35bMegakernelArgs& args,
    const bf16_t* buf,
    float* out_f32,
    uint32_t rows,
    uint64_t& next_epoch,
    SmemT& s,
    uint32_t cta,
    uint32_t tid) {
    if (args.tp_size <= 1u) return;
    const uint32_t seq = s.tp_seq + 1u;
    const uint32_t slot = seq & 1u;
    const uint32_t n_u4 = rows * 256u;
    const uint32_t grid = active_grid();
    const uint32_t words_per_cta =
        (n_u4 <= grid * 16u) ? 16u : ((n_u4 <= grid * 32u) ? 32u : kThreads);
    if (tid < words_per_cta) {
        uint4* peer_w = nullptr;
        uint32_t* peer_m = nullptr;
        uint4* my_w = nullptr;
        uint32_t* my_m = nullptr;
        tp_fg_slot_ptrs(args, slot, peer_w, peer_m, my_w, my_m);
        const uint4* const src4 = reinterpret_cast<const uint4*>(buf);
        for (uint32_t idx = cta * words_per_cta + tid; idx < n_u4; idx += grid * words_per_cta) {
            const uint4 own = src4[idx];
            tp_ll_send(peer_w, peer_m, idx, own);
            const uint4 peer = tp_ll_recv(args, my_w, my_m, idx);
            tp_allreduce_store_f32(reinterpret_cast<float4*>(out_f32), idx, own, peer);
        }
        tp_wait_stores();
    }
    lds_barrier();
    if (tid == 0u) s.tp_seq = seq;
    grid_barrier(args.ctrl, next_epoch, tid);
}

__device__ __forceinline__ bool tp_mcu_aux_exchange_argmax(
    uint32_t count,
    float* sh_vals,
    int32_t* sh_ids,
    void* my_aux_void,
    void* peer_aux_void,
    uint32_t* my_flags,
    uint32_t* aborted_ptr,
    uint32_t* error_word,
    uint32_t tid) {
    __shared__ uint32_t sh_seq;
    __shared__ uint32_t sh_ok;
    if (tid == 0u) {
        sh_seq = (my_flags != nullptr)
            ? (tp_ld32_sys(&my_flags[::shelf::runtime::kMcuTpAuxSeqFlagIndex]) + 1u)
            : 0u;
        sh_ok = (my_aux_void != nullptr && peer_aux_void != nullptr &&
                 my_flags != nullptr && count != 0u && count <= ::shelf::runtime::kMcuTpAuxMaxRows) ? 1u : 0u;
    }
    __syncthreads();
    if (sh_ok == 0u) return false;
    const uint32_t seq = sh_seq;
    const uint32_t slot = seq & 1u;
    auto* const peer_slot =
        reinterpret_cast<::shelf::runtime::McuTpAuxSlot*>(peer_aux_void) + slot;
    auto* const my_slot =
        reinterpret_cast<::shelf::runtime::McuTpAuxSlot*>(my_aux_void) + slot;
    if (tid < count) {
        tp_st32_sys(reinterpret_cast<uint32_t*>(&peer_slot->vals[tid]),
                    __float_as_uint(sh_vals[tid]));
        tp_st32_sys(reinterpret_cast<uint32_t*>(&peer_slot->ids[tid]),
                    static_cast<uint32_t>(sh_ids[tid]));
        tp_wait_stores();
    }
    if (tid == 0u) {
        tp_st32_sys(&peer_slot->count, count);
        tp_wait_stores();
    }
    __syncthreads();
    if (tid == 0u) {
        tp_st32_sys(&peer_slot->ready_seq, seq);
        tp_wait_stores();
        constexpr uint64_t kAuxWatchdogTicks = 500000000ull;
        uint64_t start_ts = 0ull;
        for (uint32_t spins = 1u;; ++spins) {
            const uint32_t seen = tp_ld32_sys(&my_slot->ready_seq);
            if (::shelf::runtime::p2p_generation_reached(seen, seq)) {
                if (!::shelf::runtime::mcu_tp_aux_matches(seen, seq, tp_ld32_sys(&my_slot->count), count)) {
                    sh_ok = 0u;
                }
                break;
            }
            if ((spins & 255u) == 0u) {
                bool timed_out = false;
                if (start_ts == 0ull) {
                    start_ts = wall_clock64();
                } else if ((wall_clock64() - start_ts) >= kAuxWatchdogTicks) {
                    timed_out = true;
                }
                if (timed_out || (aborted_ptr != nullptr && tp_ld32_sys(aborted_ptr) != 0u)) {
                    sh_ok = 0u;
                    break;
                }
            }
        }
        if (sh_ok == 0u) {
            if (aborted_ptr) tp_st32_sys(aborted_ptr, 1u);
            if (error_word) {
                tp_st32_sys(error_word, static_cast<uint32_t>(::shelf::runtime::ProgramStatus::INVALID_BINDING));
            }
        } else {
            tp_st32_sys(&my_flags[::shelf::runtime::kMcuTpAuxSeqFlagIndex], seq);
        }
        tp_wait_stores();
    }
    __syncthreads();
    if (sh_ok == 0u) return false;
    if (tid < count) {
        const float peer_val = __uint_as_float(
            tp_ld32_sys(reinterpret_cast<const uint32_t*>(&my_slot->vals[tid])));
        const int32_t peer_id = static_cast<int32_t>(
            tp_ld32_sys(reinterpret_cast<const uint32_t*>(&my_slot->ids[tid])));
        if (::shelf::runtime::p2p_argmax_peer_wins(sh_vals[tid], sh_ids[tid], peer_val, peer_id)) {
            sh_vals[tid] = peer_val;
            sh_ids[tid] = peer_id;
        }
    }
    __syncthreads();
    return true;
}

__device__ __forceinline__ void tp4_add_u4_bf16x8(uint4 v, float (&acc)[8]) {
    acc[0] += __uint_as_float((v.x & 0xffffu) << 16u);
    acc[1] += __uint_as_float(v.x & 0xffff0000u);
    acc[2] += __uint_as_float((v.y & 0xffffu) << 16u);
    acc[3] += __uint_as_float(v.y & 0xffff0000u);
    acc[4] += __uint_as_float((v.z & 0xffffu) << 16u);
    acc[5] += __uint_as_float(v.z & 0xffff0000u);
    acc[6] += __uint_as_float((v.w & 0xffffu) << 16u);
    acc[7] += __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ bool tp4_wait_aborted(
    const Qwen4_35bMegakernelArgs& args, uint32_t spin) {
    if (spin >= (1u << 25u)) {
        if (args.fg_aborted != nullptr) {
            tp_st32_sys(args.fg_aborted, 1u);
            tp_wait_stores();
        }
    } else if (args.fg_aborted == nullptr || tp_ld32_sys(args.fg_aborted) == 0u) {
        return false;
    }
    if (args.error_word != nullptr) {
        atomicCAS(args.error_word,
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE),
                  static_cast<uint32_t>(::shelf::runtime::ProgramStatus::DISPATCH_FAILED));
    }
    return true;
}

template <typename SmemT>
__device__ __forceinline__ void tp4_cta0_o_proj_split_to_lds(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t splits,
    uint32_t w_idx,
    SmemT& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const float* const yps =
        reinterpret_cast<const float*>(args.scratch + kQwen4_35bScratchOffYprime);
    const uint16_t* const svh =
        static_cast<const uint16_t*>(args.weights[w_idx].payload.exl3.svh);
    bf16_t* const lds_bf = reinterpret_cast<bf16_t*>(s.u.sel.hist);
#pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t nb = pass * 8u + warp;
        const uint32_t c = nb * 128u + lane * 4u;
        float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            const float4 p = *reinterpret_cast<const float4*>(yps + sp * kH + c);
            acc.x += p.x;
            acc.y += p.y;
            acc.z += p.z;
            acc.w += p.w;
        }
        exl3_detail::fwht128(acc.x, acc.y, acc.z, acc.w, lane);
        lds_bf[c + 0u] = to_bf16((acc.x * kInvSqrt128) * f16_bits_to_f32(svh[c + 0u]));
        lds_bf[c + 1u] = to_bf16((acc.y * kInvSqrt128) * f16_bits_to_f32(svh[c + 1u]));
        lds_bf[c + 2u] = to_bf16((acc.z * kInvSqrt128) * f16_bits_to_f32(svh[c + 2u]));
        lds_bf[c + 3u] = to_bf16((acc.w * kInvSqrt128) * f16_bits_to_f32(svh[c + 3u]));
    }
    lds_barrier();
}

template <typename SmemT>
__device__ __forceinline__ void tp4_cta0_exchange_and_signal(
    const Qwen4_35bMegakernelArgs& args,
    uint4 local_u4,
    float* ar_f32_out,
    SmemT& s,
    uint32_t tid) {
    constexpr uint64_t kFg4SlotStrideU4 = 4ull * 64ull * 512ull;
    constexpr uint64_t kFg4RankStrideU4 = 64ull * 512ull;
    const uint32_t self_rank = uniform_u32(args.tp_rank);
    const Qwen4_35bTp4P2p& tp4 = args.ctrl->tp4;
    if (tid == 0u) {
        s.tile = tp_ld32_sys(&tp4.seq[0]) + 1u;
        s.moe_waited = 0u;
    }
    lds_barrier();
    const uint32_t seq = s.tile;
    const uint32_t slot = seq & 3u;
    const uint64_t dst_off =
        static_cast<uint64_t>(slot) * kFg4SlotStrideU4 +
        static_cast<uint64_t>(self_rank) * kFg4RankStrideU4 + tid;
#pragma unroll
    for (uint32_t rk = 0u; rk < 4u; ++rk) {
        if (rk != self_rank) {
            tp_st128_sys(reinterpret_cast<uint4*>(tp4.inbox[rk]) + dst_off, local_u4);
        }
    }
    tp_wait_stores();
    lds_barrier();
    if (tid == 0u) {
        const uint64_t row_slot_base = static_cast<uint64_t>(slot) * 4ull;
        const uint64_t send_flag_idx = (row_slot_base + self_rank) * 16ull;
#pragma unroll
        for (uint32_t rk = 0u; rk < 4u; ++rk) {
            if (rk != self_rank) {
                tp_st32_sys(tp4.flags[rk] + send_flag_idx, seq);
            }
        }
        tp_wait_stores();
        uint32_t spin = 0u;
        const uint32_t* const my_flags = tp4.flags[self_rank];
#pragma clang loop unroll(disable)
        for (uint32_t rk = 0u; rk < 4u; ++rk) {
            if (rk == self_rank) continue;
            const uint32_t* const fptr = my_flags + (row_slot_base + rk) * 16ull;
            while (tp_ld32_sys(fptr) != seq) {
                if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                    s.moe_waited = 1u;
                    __scoped_atomic_store_n(&args.ctrl->tp_ar_aborted, 1u,
                                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            if (s.moe_waited != 0u) break;
        }
        if (s.moe_waited == 0u) {
            tp_st32_sys(&tp4.seq[0], seq);
            tp_wait_stores();
        }
    }
    lds_barrier();
    if (s.moe_waited == 0u) {
        const uint4* const my_inbox4 = reinterpret_cast<const uint4*>(tp4.inbox[self_rank]);
        const uint64_t base_u4 = static_cast<uint64_t>(slot) * kFg4SlotStrideU4 + tid;
        float yv[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (uint32_t rk = 0u; rk < 4u; ++rk) {
            const uint4 pv = (rk == self_rank)
                ? local_u4
                : tp_ld128_sys(my_inbox4 + base_u4 + static_cast<uint64_t>(rk) * kFg4RankStrideU4);
            tp4_add_u4_bf16x8(pv, yv);
        }
        float4* const dst4 = reinterpret_cast<float4*>(ar_f32_out);
        dst4[tid * 2u + 0u] = make_float4(yv[0], yv[1], yv[2], yv[3]);
        dst4[tid * 2u + 1u] = make_float4(yv[4], yv[5], yv[6], yv[7]);
        __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    if (tid == 0u) {
        GlobalPtr<Qwen4_35bCtrl> gctrl = as_global(args.ctrl);
        __scoped_atomic_fetch_add(
            &gctrl->tp_ar_arrived, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    }
}

template <typename SmemT>
__device__ __forceinline__ void tp4_verify_exchange_row_f32(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t row,
    uint4 local_u4,
    float* ar_f32_row,
    SmemT& s,
    uint32_t tid) {
    constexpr uint64_t kFg4SlotStrideU4 = 4ull * 64ull * 512ull;
    constexpr uint64_t kFg4RankStrideU4 = 64ull * 512ull;
    constexpr uint64_t kFg4RowStrideU4 = 512ull;
    const uint32_t self_rank = uniform_u32(args.tp_rank);
    const Qwen4_35bTp4P2p& tp4 = args.ctrl->tp4;
    if (tid == 0u) {
        s.tile = tp_ld32_sys(&tp4.seq[row]) + 1u;
        s.moe_waited = 0u;
    }
    lds_barrier();
    const uint32_t seq = s.tile;
    const uint32_t slot = seq & 3u;
    const uint64_t dst_off =
        static_cast<uint64_t>(slot) * kFg4SlotStrideU4 +
        static_cast<uint64_t>(self_rank) * kFg4RankStrideU4 +
        static_cast<uint64_t>(row) * kFg4RowStrideU4 + tid;
#pragma unroll
    for (uint32_t rk = 0u; rk < 4u; ++rk) {
        if (rk != self_rank) {
            tp_st128_sys(reinterpret_cast<uint4*>(tp4.inbox[rk]) + dst_off, local_u4);
        }
    }
    tp_wait_stores();
    lds_barrier();
    if (tid == 0u) {
        const uint64_t row_slot_base = (static_cast<uint64_t>(row) * 4ull + slot) * 4ull;
        const uint64_t send_flag_idx = (row_slot_base + self_rank) * 16ull;
#pragma unroll
        for (uint32_t rk = 0u; rk < 4u; ++rk) {
            if (rk != self_rank) {
                tp_st32_sys(tp4.flags[rk] + send_flag_idx, seq);
            }
        }
        tp_wait_stores();
        uint32_t spin = 0u;
        const uint32_t* const my_flags = tp4.flags[self_rank];
#pragma clang loop unroll(disable)
        for (uint32_t rk = 0u; rk < 4u; ++rk) {
            if (rk == self_rank) continue;
            const uint32_t* const fptr = my_flags + (row_slot_base + rk) * 16ull;
            while (tp_ld32_sys(fptr) != seq) {
                if ((++spin & 63u) == 0u && tp4_wait_aborted(args, spin)) {
                    s.moe_waited = 1u;
                    __scoped_atomic_store_n(&args.ctrl->tp_ar_aborted, 1u,
                                            __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
            if (s.moe_waited != 0u) break;
        }
        if (s.moe_waited == 0u) {
            tp_st32_sys(&tp4.seq[row], seq);
            tp_wait_stores();
        }
    }
    lds_barrier();
    if (s.moe_waited == 0u) {
        const uint4* const my_inbox4 = reinterpret_cast<const uint4*>(tp4.inbox[self_rank]);
        const uint64_t base_u4 =
            static_cast<uint64_t>(slot) * kFg4SlotStrideU4 +
            static_cast<uint64_t>(row) * kFg4RowStrideU4 + tid;
        float yv[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (uint32_t rk = 0u; rk < 4u; ++rk) {
            const uint4 pv = (rk == self_rank)
                ? local_u4
                : tp_ld128_sys(my_inbox4 + base_u4 + static_cast<uint64_t>(rk) * kFg4RankStrideU4);
            tp4_add_u4_bf16x8(pv, yv);
        }
        float4* const dst4 = reinterpret_cast<float4*>(ar_f32_row);
        dst4[tid * 2u + 0u] = make_float4(yv[0], yv[1], yv[2], yv[3]);
        dst4[tid * 2u + 1u] = make_float4(yv[4], yv[5], yv[6], yv[7]);
    }
}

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
    const uint32_t*& trellis_out, uint32_t& rate_x2_out, uint32_t& local_nt_out) {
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
        const uint32_t* base = reinterpret_cast<const uint32_t*>(
            static_cast<const uint8_t*>(w.payload.exl3.codes) +
            static_cast<uint64_t>(expert_idx) * w.payload.exl3.codes_batch_stride_bytes);
        trellis_out = base;
        rate_x2_out = 2u * w.payload.exl3.ka + static_cast<uint32_t>(w.payload.exl3.half_rate);
        local_nt_out = n_block * 8u;
    }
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

template <typename SmemT>
__device__ __forceinline__ void tp_cta8_o_proj_split_to_lds(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t splits,
    uint32_t w_idx,
    uint32_t cta,
    SmemT& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (warp < 2u) {
        const float* const yps =
            reinterpret_cast<const float*>(args.scratch + kQwen4_35bScratchOffYprime);
        const uint16_t* const svh =
            static_cast<const uint16_t*>(args.weights[w_idx].payload.exl3.svh);
        bf16_t* const lds_bf = reinterpret_cast<bf16_t*>(s.u.sel.hist);
        const uint32_t nb = cta * 2u + warp;
        const uint32_t c = nb * 128u + lane * 4u;
        float4 acc{0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            const float4 p = *reinterpret_cast<const float4*>(yps + sp * kH + c);
            acc.x += p.x;
            acc.y += p.y;
            acc.z += p.z;
            acc.w += p.w;
        }
        exl3_detail::fwht128(acc.x, acc.y, acc.z, acc.w, lane);
        const uint32_t dst_c = warp * 128u + lane * 4u;
        lds_bf[dst_c + 0u] = to_bf16((acc.x * kInvSqrt128) * f16_bits_to_f32(svh[c + 0u]));
        lds_bf[dst_c + 1u] = to_bf16((acc.y * kInvSqrt128) * f16_bits_to_f32(svh[c + 1u]));
        lds_bf[dst_c + 2u] = to_bf16((acc.z * kInvSqrt128) * f16_bits_to_f32(svh[c + 2u]));
        lds_bf[dst_c + 3u] = to_bf16((acc.w * kInvSqrt128) * f16_bits_to_f32(svh[c + 3u]));
    }
    lds_barrier();
}

__device__ __forceinline__ void tp_cta8_exchange_and_signal(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t slot_ar,
    uint4 local_u4,
    bf16_t* sublayer,
    uint32_t cta,
    uint32_t tid) {
    if (tid < 32u) {
        uint4 *peer_w, *my_w;
        uint32_t *peer_m, *my_m;
        tp_fg_slot_ptrs(args, slot_ar, peer_w, peer_m, my_w, my_m);
        const uint32_t word_idx = cta * 32u + tid;
        tp_ll_send(peer_w, peer_m, word_idx, local_u4);
        const uint4 peer_u4 = tp_ll_recv(args, my_w, my_m, word_idx);
        reinterpret_cast<uint4*>(sublayer)[word_idx] = bf16x8_add_u4(local_u4, peer_u4);
        tp_wait_stores();
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (tid == 0u) {
        GlobalPtr<Qwen4_35bCtrl> gctrl = as_global(args.ctrl);
        __scoped_atomic_fetch_add(
            &gctrl->tp_ar_arrived, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
    }
}

template <typename SmemT>
__device__ __forceinline__ void cvec_project_2048_in_regs(
    short4_t& n0,
    short4_t& n1,
    uint32_t b0,
    uint32_t b1,
    const float* cvec_v,
    float cvec_s,
    SmemT& s,
    uint32_t tid) {
    lds_barrier();
    float dot = 0.0f;
    {
        const float4 v0 = *reinterpret_cast<const float4*>(cvec_v + b0);
        const float4 v1 = *reinterpret_cast<const float4*>(cvec_v + b1);
        dot = bf16_short(n0[0]) * v0.x + bf16_short(n0[1]) * v0.y +
              bf16_short(n0[2]) * v0.z + bf16_short(n0[3]) * v0.w +
              bf16_short(n1[0]) * v1.x + bf16_short(n1[1]) * v1.y +
              bf16_short(n1[2]) * v1.z + bf16_short(n1[3]) * v1.w;
    }
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_down(dot, off, 32);
    if (lane == 0u) s.red[wave] = dot;
    lds_barrier();
    if (wave == 0u) {
        float bdot = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) bdot += __shfl_down(bdot, off, 32);
        if (lane == 0u) s.red[0] = bdot * cvec_s;
    }
    lds_barrier();
    const float alpha = s.red[0];
    const float4 v0 = *reinterpret_cast<const float4*>(cvec_v + b0);
    const float4 v1 = *reinterpret_cast<const float4*>(cvec_v + b1);
    n0[0] = static_cast<short>(to_bf16(bf16_short(n0[0]) - alpha * v0.x).data);
    n0[1] = static_cast<short>(to_bf16(bf16_short(n0[1]) - alpha * v0.y).data);
    n0[2] = static_cast<short>(to_bf16(bf16_short(n0[2]) - alpha * v0.z).data);
    n0[3] = static_cast<short>(to_bf16(bf16_short(n0[3]) - alpha * v0.w).data);
    n1[0] = static_cast<short>(to_bf16(bf16_short(n1[0]) - alpha * v1.x).data);
    n1[1] = static_cast<short>(to_bf16(bf16_short(n1[1]) - alpha * v1.y).data);
    n1[2] = static_cast<short>(to_bf16(bf16_short(n1[2]) - alpha * v1.z).data);
    n1[3] = static_cast<short>(to_bf16(bf16_short(n1[3]) - alpha * v1.w).data);
    lds_barrier();
}

__device__ __forceinline__ bool cvec_layer_active_uniform(
    const Qwen4_35bCvecArgs& args,
    uint32_t li,
    float& scale_out) {
    if (uniform_u32(li) < uniform_u32(args.cvec_layer_count)) {
        const float* const scales = args.cvec_scales;
        const float* const dirs = args.cvec_dirs;
        if (uniform_bool(scales != nullptr && dirs != nullptr)) {
            const float s_val = scales[li];
            uint32_t s_bits = 0u;
            __builtin_memcpy(&s_bits, &s_val, sizeof(s_bits));
            if (uniform_u32(s_bits & 0x7fffffffu) != 0u) {
                scale_out = s_val;
                return true;
            }
        }
    }
    return false;
}

template <bool kApplyCvec = false, typename SmemT>
__device__ __forceinline__ void tp4_cta4_wait_and_apply_hc_rmsnorm(
    const Qwen4_35bMegakernelArgs& args,
    uint64_t target,
    const float* ar_f32,
    uint32_t h_cur_off,
    uint32_t h_nxt_off,
    uint32_t norm_param_idx,
    bool write_wide,
    bool do_rmsnorm,
    uint32_t h,
    SmemT& s,
    uint32_t tid,
    uint32_t layer_idx = 0u,
    Qwen4_35bCvecArgs cvec = {}) {
    if (tid == 0u) {
        GlobalPtr<Qwen4_35bCtrl> gctrl = as_global(args.ctrl);
        while (__scoped_atomic_load_n(
                   &gctrl->tp_ar_arrived, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) != target) {
            __builtin_amdgcn_s_sleep(1);
        }
        s.moe_waited = __scoped_atomic_load_n(
            &gctrl->tp_ar_aborted, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    }
    lds_barrier();
    if (s.moe_waited != 0u) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    const uint32_t b0 = tid * 4u;
    const uint32_t b1 = b0 + kThreads * 4u;
    const bf16_t* const h_cur = reinterpret_cast<const bf16_t*>(args.scratch + h_cur_off) + h * kH;
    bf16_t* const h_nxt = reinterpret_cast<bf16_t*>(args.scratch + h_nxt_off) + h * kH;
    const float inj_h = bf16_ptr(reinterpret_cast<const bf16_t*>(args.scratch + kQwen4_35bScratchOffInject) + h);
    const float4 sf0 = *reinterpret_cast<const float4*>(ar_f32 + b0);
    const float4 sf1 = *reinterpret_cast<const float4*>(ar_f32 + b1);
    const float sub0_f[4] = {sf0.x, sf0.y, sf0.z, sf0.w};
    const float sub1_f[4] = {sf1.x, sf1.y, sf1.z, sf1.w};
    const short4_t raw0 = *reinterpret_cast<const short4_t*>(h_cur + b0);
    const short4_t raw1 = *reinterpret_cast<const short4_t*>(h_cur + b1);
    short4_t n0, n1;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + sub0_f[j] * inj_h);
        const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + sub1_f[j] * inj_h);
        n0[j] = static_cast<short>(a0.data);
        n1[j] = static_cast<short>(a1.data);
    }
    if constexpr (kApplyCvec) {
        float cvec_s = 0.0f;
        if (cvec_layer_active_uniform(cvec, layer_idx, cvec_s)) {
            const float* const cvec_v = cvec.cvec_dirs + static_cast<size_t>(layer_idx) * kH;
            cvec_project_2048_in_regs(n0, n1, b0, b1, cvec_v, cvec_s, s, tid);
        }
    }
    *reinterpret_cast<short4_t*>(h_nxt + b0) = n0;
    *reinterpret_cast<short4_t*>(h_nxt + b1) = n1;
    if (write_wide && args.wide_hidden_out != nullptr) {
        bf16_t* const wo = args.wide_hidden_out + h * kH;
        *reinterpret_cast<short4_t*>(wo + b0) = n0;
        *reinterpret_cast<short4_t*>(wo + b1) = n1;
    }
    if (do_rmsnorm) {
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5u;
        const float x00 = bf16_short(n0[0]);
        const float x02 = bf16_short(n0[2]);
        const float x10 = bf16_short(n1[0]);
        const float x12 = bf16_short(n1[2]);
        const float x01 = bf16_short(n0[1]);
        const float x03 = bf16_short(n0[3]);
        const float x11 = bf16_short(n1[1]);
        const float x13 = bf16_short(n1[3]);
        const float sum0 = x00 * x00 + x02 * x02 + x10 * x10 + x12 * x12;
        const float sum1 = x01 * x01 + x03 * x03 + x11 * x11 + x13 * x13;
        float wave_sum = sum0 + sum1;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
        if (lane == 0u) s.red[wave] = wave_sum;
        lds_barrier();
        if (wave == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(kH) + args.eps);
        }
        lds_barrier();
        const float inv = s.red[0];
        const bf16_t* const nw =
            static_cast<const bf16_t*>(args.params[norm_param_idx].device_ptr) + h * kH;
        const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
        const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
        short4_t ov0, ov1;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            ov0[j] = static_cast<short>(to_bf16((bf16_short(n0[j]) * inv) * (1.0f + bf16_short(wv0[j]))).data);
            ov1[j] = static_cast<short>(to_bf16((bf16_short(n1[j]) * inv) * (1.0f + bf16_short(wv1[j]))).data);
        }
        bf16_t* const normed =
            reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bScratchOffNormed) + h * kH;
        *reinterpret_cast<short4_t*>(normed + b0) = ov0;
        *reinterpret_cast<short4_t*>(normed + b1) = ov1;
        lds_barrier();
    }
}

template <bool kApplyCvec = false, typename SmemT>
__device__ __forceinline__ void tp_cta4_wait_and_apply_hc_rmsnorm(
    const Qwen4_35bMegakernelArgs& args,
    uint64_t target,
    const bf16_t* sublayer,
    uint32_t h_cur_off,
    uint32_t h_nxt_off,
    uint32_t norm_param_idx,
    bool write_wide,
    bool do_rmsnorm,
    uint32_t h,
    SmemT& s,
    uint32_t tid,
    uint32_t layer_idx = 0u,
    Qwen4_35bCvecArgs cvec = {}) {
    if (tid == 0u) {
        GlobalPtr<Qwen4_35bCtrl> gctrl = as_global(args.ctrl);
        while (__scoped_atomic_load_n(
                   &gctrl->tp_ar_arrived, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) != target) {
            __builtin_amdgcn_s_sleep(1);
        }
    }
    lds_barrier();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    const uint32_t b0 = tid * 4u;
    const uint32_t b1 = b0 + kThreads * 4u;
    const bf16_t* const h_cur = reinterpret_cast<const bf16_t*>(args.scratch + h_cur_off) + h * kH;
    bf16_t* const h_nxt = reinterpret_cast<bf16_t*>(args.scratch + h_nxt_off) + h * kH;
    const float inj_h = bf16_ptr(reinterpret_cast<const bf16_t*>(args.scratch + kQwen4_35bScratchOffInject) + h);
    const short4_t sub0 = *reinterpret_cast<const short4_t*>(sublayer + b0);
    const short4_t sub1 = *reinterpret_cast<const short4_t*>(sublayer + b1);
    const short4_t raw0 = *reinterpret_cast<const short4_t*>(h_cur + b0);
    const short4_t raw1 = *reinterpret_cast<const short4_t*>(h_cur + b1);
    short4_t n0, n1;
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const bf16_t a0 = to_bf16(bf16_short(raw0[j]) + bf16_short(sub0[j]) * inj_h);
        const bf16_t a1 = to_bf16(bf16_short(raw1[j]) + bf16_short(sub1[j]) * inj_h);
        n0[j] = static_cast<short>(a0.data);
        n1[j] = static_cast<short>(a1.data);
    }
    if constexpr (kApplyCvec) {
        float cvec_s = 0.0f;
        if (cvec_layer_active_uniform(cvec, layer_idx, cvec_s)) {
            const float* const cvec_v = cvec.cvec_dirs + static_cast<size_t>(layer_idx) * kH;
            cvec_project_2048_in_regs(n0, n1, b0, b1, cvec_v, cvec_s, s, tid);
        }
    }
    *reinterpret_cast<short4_t*>(h_nxt + b0) = n0;
    *reinterpret_cast<short4_t*>(h_nxt + b1) = n1;
    if (write_wide && args.wide_hidden_out != nullptr) {
        bf16_t* const wo = args.wide_hidden_out + h * kH;
        *reinterpret_cast<short4_t*>(wo + b0) = n0;
        *reinterpret_cast<short4_t*>(wo + b1) = n1;
    }
    if (do_rmsnorm) {
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5u;
        const float x00 = bf16_short(n0[0]);
        const float x02 = bf16_short(n0[2]);
        const float x10 = bf16_short(n1[0]);
        const float x12 = bf16_short(n1[2]);
        const float x01 = bf16_short(n0[1]);
        const float x03 = bf16_short(n0[3]);
        const float x11 = bf16_short(n1[1]);
        const float x13 = bf16_short(n1[3]);
        const float sum0 = x00 * x00 + x02 * x02 + x10 * x10 + x12 * x12;
        const float sum1 = x01 * x01 + x03 * x03 + x11 * x11 + x13 * x13;
        float wave_sum = sum0 + sum1;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) wave_sum += __shfl_down(wave_sum, off, 32);
        if (lane == 0u) s.red[wave] = wave_sum;
        lds_barrier();
        if (wave == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) s.red[0] = rsqrtf(bsum / static_cast<float>(kH) + args.eps);
        }
        lds_barrier();
        const float inv = s.red[0];
        const bf16_t* const nw =
            static_cast<const bf16_t*>(args.params[norm_param_idx].device_ptr) + h * kH;
        const short4_t wv0 = *reinterpret_cast<const short4_t*>(nw + b0);
        const short4_t wv1 = *reinterpret_cast<const short4_t*>(nw + b1);
        short4_t ov0, ov1;
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            ov0[j] = static_cast<short>(to_bf16((bf16_short(n0[j]) * inv) * (1.0f + bf16_short(wv0[j]))).data);
            ov1[j] = static_cast<short>(to_bf16((bf16_short(n1[j]) * inv) * (1.0f + bf16_short(wv1[j]))).data);
        }
        bf16_t* const normed =
            reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bScratchOffNormed) + h * kH;
        *reinterpret_cast<short4_t*>(normed + b0) = ov0;
        *reinterpret_cast<short4_t*>(normed + b1) = ov1;
        lds_barrier();
    }
}

template <typename SharedT>
__device__ __forceinline__ float block_reduce_sum_256(float val, SharedT& s, uint32_t tid) {
    s.red[tid] = val;
    lds_barrier();
    if (tid < 128u) s.red[tid] += s.red[tid + 128u];
    lds_barrier();
    if (tid < 64u) s.red[tid] += s.red[tid + 64u];
    lds_barrier();
    if (tid < 32u) {
        float x = s.red[tid] + s.red[tid + 32u];
        x += __shfl_xor(x, 16u);
        x += __shfl_xor(x, 8u);
        x += __shfl_xor(x, 4u);
        x += __shfl_xor(x, 2u);
        x += __shfl_xor(x, 1u);
        if (tid == 0u) s.red[0] = x;
    }
    lds_barrier();
    const float sum = s.red[0];
    lds_barrier();
    return sum;
}

template <typename SharedT>
__device__ __forceinline__ float block_reduce_max_256(float val, SharedT& s, uint32_t tid) {
    s.red[tid] = val;
    lds_barrier();
    if (tid < 128u) s.red[tid] = fmaxf(s.red[tid], s.red[tid + 128u]);
    lds_barrier();
    if (tid < 64u) s.red[tid] = fmaxf(s.red[tid], s.red[tid + 64u]);
    lds_barrier();
    if (tid < 32u) {
        float x = fmaxf(s.red[tid], s.red[tid + 32u]);
        x = fmaxf(x, __shfl_xor(x, 16u));
        x = fmaxf(x, __shfl_xor(x, 8u));
        x = fmaxf(x, __shfl_xor(x, 4u));
        x = fmaxf(x, __shfl_xor(x, 2u));
        x = fmaxf(x, __shfl_xor(x, 1u));
        if (tid == 0u) s.red[0] = x;
    }
    lds_barrier();
    const float mx = s.red[0];
    lds_barrier();
    return mx;
}

template <typename SharedT>
__device__ __forceinline__ void qsa_mk_store_pooled_block(
    const state::QsaKeyStatePoolDeviceView& qsa,
    uint32_t slot, uint32_t state_index, uint32_t pool_cnt,
    float val, SharedT& s, uint32_t tid) {
    uint64_t blk_idx =
        (static_cast<uint64_t>(slot) * qsa.num_qsa_states + state_index) *
            qsa.max_blocks + pool_cnt;
    asm("" : "+v"(blk_idx));
    uint32_t dt = static_cast<uint32_t>(qsa.index_dtype);
    asm("" : "+v"(dt));
    if (dt == detail::qsa::kQsaIndexBf16) {
        if (tid < 128u) qsa.pooled_base[blk_idx * 128u + tid] = to_bf16(val);
        return;
    }
    uint8_t* dst_u8 = reinterpret_cast<uint8_t*>(qsa.pooled_base) + blk_idx * 128u;
    asm("" : "+v"(dst_u8));
    val = isfinite(val) ? val : 0.0f;
    const float max_abs = block_reduce_max_256(tid < 128u ? fabsf(val) : 0.0f, s, tid);
    if (tid < 128u) {
        uint16_t scale_bits = 0u;
        float inv_scale = 1.0f;
        detail::qsa::qsa_make_fp16_scale(max_abs, scale_bits, inv_scale);
        dst_u8[tid] = detail::qsa::qsa_encode_int8(val * inv_scale);
        if (tid == 0u) {
            uint16_t* sp = qsa.pooled_scales_base + blk_idx;
            asm("" : "+v"(sp));
            *sp = scale_bits;
        }
    }
}

__device__ __forceinline__ void qsa_mk_update_coarse_block(
    const state::QsaKeyStatePoolDeviceView& qsa,
    uint32_t slot, uint32_t state_index, uint32_t pool_cnt,
    uint32_t tid) {
    if (qsa.coarse_base == nullptr || (pool_cnt & 15u) != 0u) return;
    const uint32_t cg = (pool_cnt >> 4u) - 1u;
    if (cg >= qsa.max_coarse_blocks) return;
    __threadfence_block();
    lds_barrier();
    if (tid < 128u) {
        const uint64_t pooled_elem_off =
            static_cast<uint64_t>(slot) * qsa.pooled_slot_stride +
            static_cast<uint64_t>(state_index) * qsa.pooled_layer_stride;
        const uint32_t idx_dt = static_cast<uint32_t>(qsa.index_dtype);
        const bf16_t* pooled = idx_dt == detail::qsa::kQsaIndexBf16
            ? (qsa.pooled_base + pooled_elem_off)
            : reinterpret_cast<const bf16_t*>(
                  reinterpret_cast<const uint8_t*>(qsa.pooled_base) + pooled_elem_off);
        const uint16_t* scales_layer = qsa.pooled_scales_base != nullptr
            ? (qsa.pooled_scales_base +
               (static_cast<uint64_t>(slot) * qsa.num_qsa_states + state_index) *
                   qsa.max_blocks)
            : nullptr;
        bf16_t* coarse_layer = qsa.coarse_base +
            static_cast<uint64_t>(slot) * qsa.coarse_slot_stride +
            static_cast<uint64_t>(state_index) * qsa.coarse_layer_stride;
        const uint32_t b0 = cg << 4u;
        float kmax = detail::qsa::qsa_load_pooled_elem(pooled, scales_layer, b0, 128u, idx_dt, tid);
        float kmin = kmax;
        for (uint32_t bi = 1u; bi < 16u; ++bi) {
            const float kv = detail::qsa::qsa_load_pooled_elem(
                pooled, scales_layer, b0 + bi, 128u, idx_dt, tid);
            kmax = fmaxf(kmax, kv);
            kmin = fminf(kmin, kv);
        }
        bf16_t* cdst = coarse_layer + static_cast<uint64_t>(cg) * 256u;
        cdst[tid] = to_bf16(kmax);
        cdst[128u + tid] = to_bf16(kmin);
    }
}

template <typename SharedT>
__device__ __forceinline__ void rmsnorm_groups_bf16_all_ctas(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* output,
    uint32_t num_groups,
    uint32_t group_size,
    float eps,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    SharedT& s,
    uint32_t cta,
    uint32_t tid) {
    if (cta < num_groups) {
        const uint32_t g = cta;
        const bf16_t* xi = input + g * group_size;
        const bf16_t* wi = weight + g * group_size;
        bf16_t* oi = output + g * group_size;
        const uint32_t lane = tid & 31u;
        const uint32_t wave = tid >> 5u;
        if (group_size == kThreads * 8u) {
            const uint32_t b0 = tid * 4u;
            const uint32_t b1 = b0 + kThreads * 4u;
            const short4_t xv0_raw = *reinterpret_cast<const short4_t*>(xi + b0);
            const short4_t xv1_raw = *reinterpret_cast<const short4_t*>(xi + b1);
            const short4_t wv0_raw = *reinterpret_cast<const short4_t*>(wi + b0);
            const short4_t wv1_raw = *reinterpret_cast<const short4_t*>(wi + b1);
            float xv0[4], xv1[4];
            float sum0 = 0.0f;
            float sum1 = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                xv0[j] = bf16_short(xv0_raw[j]);
                xv1[j] = bf16_short(xv1_raw[j]);
            }
            sum0 += xv0[0] * xv0[0];
            sum1 += xv0[1] * xv0[1];
            sum0 += xv0[2] * xv0[2];
            sum1 += xv0[3] * xv0[3];
            sum0 += xv1[0] * xv1[0];
            sum1 += xv1[1] * xv1[1];
            sum0 += xv1[2] * xv1[2];
            sum1 += xv1[3] * xv1[3];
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
            short4_t ov0, ov1;
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                ov0[j] = static_cast<short>(to_bf16((xv0[j] * inv) * (1.0f + bf16_short(wv0_raw[j]))).data);
                ov1[j] = static_cast<short>(to_bf16((xv1[j] * inv) * (1.0f + bf16_short(wv1_raw[j]))).data);
            }
            *reinterpret_cast<short4_t*>(oi + b0) = ov0;
            *reinterpret_cast<short4_t*>(oi + b1) = ov1;
        } else {
            float sum0 = 0.0f;
            float sum1 = 0.0f;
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
                        const float x = bf16_ptr(xi + i);
                        const float w = 1.0f + bf16_ptr(wi + i);
                        oi[i] = to_bf16((x * inv) * w);
                    }
                }
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_inject_partials_vec_m(
    const runtime::WeightSlot& inject_w,
    const bf16_t* normed_m,
    float* q_scales,
    uint32_t scale_off,
    uint32_t m_count,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (cta < 64u && warp == 0u) {
        const uint32_t row = cta >> 4u;
        const uint32_t kblk = cta & 15u;
        const uint32_t c = kblk * 512u + lane * 16u;
        ConstGlobalPtr<bf16_t> wrow = as_global(
            static_cast<const bf16_t*>(inject_w.payload.bf16.data) + static_cast<uint64_t>(row) * kW);
        ConstGlobalPtr<bf16_t> nm_g = as_global(normed_m);
        const uint4 w0 = load_nt_u4_bf16(wrow + c);
        const uint4 w1 = load_nt_u4_bf16(wrow + c + 8u);
#pragma clang loop unroll(disable)
        for (uint32_t m = 0u; m < m_count; ++m) {
            ConstGlobalPtr<bf16_t> nm = nm_g + static_cast<uint64_t>(m) * kW + c;
            const uint4 x0 = load_g_u4_bf16(nm);
            const uint4 x1 = load_g_u4_bf16(nm + 8u);
            float acc = hc_dot8_bf16x2_acc(w0, x0, 0.0f);
            acc = hc_dot8_bf16x2_acc(w1, x1, acc);
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
            if (lane == 0u) q_scales[scale_off + m * 64u + cta] = acc;
        }
    }
}

template <typename SharedT>
__device__ __forceinline__ void hc_inject_partials(
    const runtime::WeightSlot& inject_w,
    const bf16_t* normed,
    float* q_scales,
    SharedT& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (cta >= 64u && cta < 128u) {
        const uint32_t u = cta - 64u;
        const uint32_t row = u >> 4u;
        const uint32_t kblk = u & 15u;
        const uint32_t c = kblk * 512u + tid * 2u;
        const bf16_t* wrow = static_cast<const bf16_t*>(inject_w.payload.bf16.data) + static_cast<uint64_t>(row) * kW;
        float acc = bf16_ptr(wrow + c) * bf16_ptr(normed + c) +
                    bf16_ptr(wrow + c + 1u) * bf16_ptr(normed + c + 1u);
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        lds_barrier();
        if (warp == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) {
                q_scales[512u + row * 16u + kblk] = bsum;
            }
        }
        lds_barrier();
    }
}

__device__ __forceinline__ void hc_inject_finish_warp_common(
    const float* q_scales,
    uint32_t scale_off,
    bf16_t* inject_out,
    uint32_t inject_stride,
    uint32_t m,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (warp < kHc && lane < 16u) {
        float acc = q_scales[scale_off + m * 64u + warp * 16u + lane];
#pragma unroll
        for (uint32_t off = 8u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) {
            const float inj_bf = __bfloat162float(__float2bfloat16(acc)) *
                                 (1.0f / static_cast<float>(kHc));
            inject_out[m * inject_stride + warp] = to_bf16(2.0f / (1.0f + __expf(-inj_bf)));
        }
    }
}

__device__ __forceinline__ void hc_inject_finish_warp(
    const float* q_scales,
    bf16_t* inject_out,
    uint32_t tid) {
    hc_inject_finish_warp_common(q_scales, 512u, inject_out, 256u, 0u, tid);
}

template <uint32_t kMaxM, bool kExact, typename SharedT>
__device__ __forceinline__ void hc_down_fast_common_m(
    const runtime::WeightSlot& lw,
    const bf16_t* in_base,
    bf16_t* out_base,
    float* yprime_split,
    uint32_t m_count,
    SharedT& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sp = warp & 3u;
    const bool is_i8 = uniform_bool(lw.format == kEncInt8W32);
    ConstGlobalPtr<bf16_t> in_g = as_global(in_base);

    if (cta < 128u) {
        const uint32_t r = cta * 2u + (warp >> 2u);
        float acc[kMaxM];
#pragma unroll
        for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) acc[m_i] = 0.0f;

        if (is_i8) {
            const uint32_t c0 = sp * 2048u + lane * 16u;
            ConstGlobalPtr<uint8_t> wcodes = as_global(
                static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(r) * kW);
            ConstGlobalPtr<uint16_t> wscales = as_global(
                static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(r) * 256u);
            uint4 w_cur = load_nt_u4(wcodes + c0);
            uint16_t s_cur = wscales[c0 >> 5u];
#pragma clang loop unroll(disable)
            for (uint32_t iter = 0u; iter < 4u; ++iter) {
                const uint32_t c = c0 + iter * 512u;
                uint4 w_nxt{};
                uint16_t s_nxt = 0u;
                if (iter + 1u < 4u) {
                    const uint32_t cn = c + 512u;
                    w_nxt = load_nt_u4(wcodes + cn);
                    s_nxt = wscales[cn >> 5u];
                }
                uint32_t wb[8];
                hc_unpack_i8x16_to_bf16x2(w_cur, wb);
                const float sw = f16_bits_to_f32(s_cur);
#pragma unroll
                for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) {
                    if (kExact || m_i < m_count) {
                        ConstGlobalPtr<bf16_t> in_m = in_g + static_cast<uint64_t>(m_i) * kW + c;
                        const uint4 x0 = load_g_u4_bf16(in_m);
                        const uint4 x1 = load_g_u4_bf16(in_m + 8u);
                        acc[m_i] = __fmaf_rn(hc_dot16_bf16x2(wb, x0, x1), sw, acc[m_i]);
                    }
                }
                w_cur = w_nxt;
                s_cur = s_nxt;
            }
        } else {
            const uint32_t c0 = sp * 2048u + lane * 8u;
            ConstGlobalPtr<bf16_t> wrow = as_global(
                static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(r) * kW);
            uint4 w_cur = load_nt_u4_bf16(wrow + c0);
#pragma clang loop unroll(disable)
            for (uint32_t iter = 0u; iter < 8u; ++iter) {
                const uint32_t c = c0 + iter * 256u;
                uint4 w_nxt{};
                if (iter + 1u < 8u) {
                    w_nxt = load_nt_u4_bf16(wrow + c + 256u);
                }
#pragma unroll
                for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) {
                    if (kExact || m_i < m_count) {
                        const uint4 x0 = load_g_u4_bf16(
                            in_g + static_cast<uint64_t>(m_i) * kW + c);
                        acc[m_i] = hc_dot8_bf16x2_acc(w_cur, x0, acc[m_i]);
                    }
                }
                w_cur = w_nxt;
            }
        }

#pragma unroll
        for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) {
            if (kExact || m_i < m_count) {
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                    acc[m_i] += __shfl_down(acc[m_i], off, 32);
                }
                if (lane == 0u) s.red[m_i * 8u + warp] = acc[m_i];
            }
        }
        lds_barrier();
        if (tid < m_count * 2u) {
            const uint32_t m_i = tid >> 1u;
            const uint32_t sub = tid & 1u;
            const uint32_t base = m_i * 8u + sub * 4u;
            const float raw = __bfloat162float(__float2bfloat16(
                s.red[base + 0u] + s.red[base + 1u] +
                s.red[base + 2u] + s.red[base + 3u]));
            const float v = raw * (1.0f / static_cast<float>(kHc));
            out_base[m_i * 256u + cta * 2u + sub] = to_bf16(v / (1.0f + __expf(-v)));
        }
    }

    const uint32_t grid = active_grid();
    if (uniform_bool(grid < 128u)) {
        const uint32_t main_rows = grid * 2u;
        const uint32_t tail_rows = 256u - main_rows;
        const uint32_t tail_tasks = tail_rows * 16u;
        for (uint32_t w_task = warp * grid + cta; w_task < tail_tasks; w_task += grid * 8u) {
            const uint32_t tail_idx = w_task >> 4u;
            const uint32_t kblk = w_task & 15u;
            const uint32_t tr = main_rows + tail_idx;
            if (is_i8) {
                const uint32_t c = kblk * 512u + lane * 16u;
                ConstGlobalPtr<uint8_t> wcodes = as_global(
                    static_cast<const uint8_t*>(lw.payload.block.codes) + static_cast<uint64_t>(tr) * kW);
                ConstGlobalPtr<uint16_t> wscales = as_global(
                    static_cast<const uint16_t*>(lw.payload.block.scales) + static_cast<uint64_t>(tr) * 256u);
                const uint4 wv = load_nt_u4(wcodes + c);
                const float sw = f16_bits_to_f32(wscales[c >> 5u]);
                uint32_t wb[8];
                hc_unpack_i8x16_to_bf16x2(wv, wb);
#pragma clang loop unroll(disable)
                for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
                    ConstGlobalPtr<bf16_t> in_m = in_g + static_cast<uint64_t>(m_i) * kW + c;
                    const uint4 x0 = load_g_u4_bf16(in_m);
                    const uint4 x1 = load_g_u4_bf16(in_m + 8u);
                    float d = hc_dot16_bf16x2(wb, x0, x1) * sw;
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) d += __shfl_down(d, off, 32);
                    if (lane == 0u) yprime_split[(m_i * tail_rows + tail_idx) * 16u + kblk] = d;
                }
            } else {
                const uint32_t ca = kblk * 512u + lane * 8u;
                const uint32_t cb = ca + 256u;
                ConstGlobalPtr<bf16_t> wrow = as_global(
                    static_cast<const bf16_t*>(lw.payload.bf16.data) + static_cast<uint64_t>(tr) * kW);
                const uint4 wa = load_nt_u4_bf16(wrow + ca);
                const uint4 wb_v = load_nt_u4_bf16(wrow + cb);
#pragma clang loop unroll(disable)
                for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
                    ConstGlobalPtr<bf16_t> in_m = in_g + static_cast<uint64_t>(m_i) * kW;
                    const uint4 xa = load_g_u4_bf16(in_m + ca);
                    const uint4 xb = load_g_u4_bf16(in_m + cb);
                    float d = hc_dot8_bf16x2_acc(wa, xa, 0.0f);
                    d = hc_dot8_bf16x2_acc(wb_v, xb, d);
#pragma unroll
                    for (uint32_t off = 16u; off > 0u; off >>= 1u) d += __shfl_down(d, off, 32);
                    if (lane == 0u) yprime_split[(m_i * tail_rows + tail_idx) * 16u + kblk] = d;
                }
            }
        }
    }
}

template <uint32_t kMaxM, bool kExact, typename SharedT>
__device__ __forceinline__ void hc_up_mix_fast_common_m(
    const runtime::WeightSlot& up_w,
    const bf16_t* hc_low,
    const float* yprime_split,
    const bf16_t* normed,
    const float* q_scales,
    uint32_t scale_off,
    bf16_t* inject_out,
    uint32_t inject_stride,
    bf16_t* mixed_out,
    bool with_inject,
    uint32_t m_count,
    SharedT& s,
    uint32_t cta,
    uint32_t tid) {
    short* hcl_lds = reinterpret_cast<short*>(s.u.exl3.accum);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const bool is_i8 = uniform_bool(up_w.format == kEncInt8W32);

    const uint32_t grid = active_grid();
    if (uniform_bool(grid < 128u)) {
        const uint32_t main_rows = grid * 2u;
        const uint32_t tail_rows = 256u - main_rows;
        for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
            if (tid < main_rows) {
                hcl_lds[m_i * 256u + tid] = static_cast<short>(hc_low[m_i * 256u + tid].data);
            }
        }
        for (uint32_t t = tid; t < tail_rows * 16u; t += kThreads) {
            const uint32_t tail_idx = t >> 4u;
            const uint32_t kblk = t & 15u;
            for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
                float v = yprime_split[(m_i * tail_rows + tail_idx) * 16u + kblk];
#pragma unroll
                for (uint32_t off = 8u; off > 0u; off >>= 1u) v += __shfl_down(v, off, 16);
                if (kblk == 0u) {
                    const float raw = __bfloat162float(__float2bfloat16(v));
                    const float scaled = raw * (1.0f / static_cast<float>(kHc));
                    const bf16_t act = to_bf16(scaled / (1.0f + __expf(-scaled)));
                    hcl_lds[m_i * 256u + main_rows + tail_idx] = static_cast<short>(act.data);
                }
            }
        }
    } else {
        for (uint32_t m_i = 0u; m_i < m_count; ++m_i) {
            hcl_lds[m_i * 256u + tid] = static_cast<short>(hc_low[m_i * 256u + tid].data);
        }
    }
    lds_barrier();

    if (is_i8) {
        const uint32_t half = lane >> 4u;
        const uint32_t lane16 = lane & 15u;
        const uint32_t k_off = lane16 * 16u;
        const uint32_t g = lane16 >> 1u;
        ConstGlobalPtr<uint8_t> wcodes_base = as_global(
            static_cast<const uint8_t*>(up_w.payload.block.codes) + k_off);
        ConstGlobalPtr<uint16_t> wscales_base = as_global(
            static_cast<const uint16_t*>(up_w.payload.block.scales) + g);

        auto run_col_i8 = [&](uint32_t i) __attribute__((always_inline)) {
            float mix[kMaxM];
#pragma unroll
            for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) mix[m_i] = 0.0f;
            uint4 w_cur = load_nt_u4(wcodes_base + static_cast<uint64_t>(i) * 256u);
            uint16_t s_cur = wscales_base[static_cast<uint64_t>(i) * 8u];
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                uint4 w_nxt{};
                uint16_t s_nxt = 0u;
                if (h + 1u < kHc) {
                    const uint64_t nr = static_cast<uint64_t>(h + 1u) * kH + i;
                    w_nxt = load_nt_u4(wcodes_base + nr * 256u);
                    s_nxt = wscales_base[nr * 8u];
                }
                uint32_t wb[8];
                hc_unpack_i8x16_to_bf16x2(w_cur, wb);
                const float sw = f16_bits_to_f32(s_cur);
                const uint32_t r = h * kH + i;
#pragma unroll
                for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) {
                    if (kExact || m_i < m_count) {
                        const uint4 x0 = *reinterpret_cast<const uint4*>(hcl_lds + m_i * 256u + k_off);
                        const uint4 x1 = *reinterpret_cast<const uint4*>(hcl_lds + m_i * 256u + k_off + 8u);
                        float d = hc_dot16_bf16x2(wb, x0, x1) * sw;
#pragma unroll
                        for (uint32_t off = 8u; off > 0u; off >>= 1u) d += __shfl_down(d, off, 16);
                        if (lane16 == 0u) {
                            const bf16_t up_bf = to_bf16(d);
                            const float gt = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                            mix[m_i] = __fmaf_rn(gt, bf16_ptr(normed + m_i * kW + r), mix[m_i]);
                        }
                    }
                }
                w_cur = w_nxt;
                s_cur = s_nxt;
            }
            if (lane16 == 0u) {
#pragma unroll
                for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) {
                    if (kExact || m_i < m_count) {
                        mixed_out[m_i * kH + i] = to_bf16(mix[m_i] * (1.0f / static_cast<float>(kHc)));
                    }
                }
            }
        };

        const uint32_t stride_i8 = grid * 16u;
        for (uint32_t i = (cta * 8u + warp) * 2u + half; i < kH; i += stride_i8) {
            run_col_i8(i);
        }
    } else {
        ConstGlobalPtr<bf16_t> wbf_base = as_global(
            static_cast<const bf16_t*>(up_w.payload.bf16.data) + lane * 8u);

        auto run_col_bf16 = [&](uint32_t i) __attribute__((always_inline)) {
            float mix[kMaxM];
#pragma unroll
            for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) mix[m_i] = 0.0f;
            uint4 w_cur = load_nt_u4_bf16(wbf_base + static_cast<uint64_t>(i) * 256u);
#pragma unroll
            for (uint32_t h = 0u; h < kHc; ++h) {
                uint4 w_nxt{};
                if (h + 1u < kHc) {
                    w_nxt = load_nt_u4_bf16(wbf_base + static_cast<uint64_t>((h + 1u) * kH + i) * 256u);
                }
                const uint32_t r = h * kH + i;
#pragma unroll
                for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) {
                    if (kExact || m_i < m_count) {
                        const uint4 xv = *reinterpret_cast<const uint4*>(hcl_lds + m_i * 256u + lane * 8u);
                        float d = hc_dot8_bf16x2_acc(w_cur, xv, 0.0f);
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) d += __shfl_down(d, off, 32);
                        if (lane == 0u) {
                            const bf16_t up_bf = to_bf16(d);
                            const float gt = 1.0f / (1.0f + __expf(-bf16_ptr(&up_bf)));
                            mix[m_i] = __fmaf_rn(gt, bf16_ptr(normed + m_i * kW + r), mix[m_i]);
                        }
                    }
                }
                w_cur = w_nxt;
            }
            if (lane == 0u) {
#pragma unroll
                for (uint32_t m_i = 0u; m_i < kMaxM; ++m_i) {
                    if (kExact || m_i < m_count) {
                        mixed_out[m_i * kH + i] = to_bf16(mix[m_i] * (1.0f / static_cast<float>(kHc)));
                    }
                }
            }
        };

        const uint32_t stride_bf16 = grid * 8u;
        for (uint32_t i = cta * 8u + warp; i < kH; i += stride_bf16) {
            run_col_bf16(i);
        }
    }

    if (with_inject && cta < m_count) {
        hc_inject_finish_warp_common(q_scales, scale_off, inject_out, inject_stride, cta, tid);
    }
}

__device__ __forceinline__ void hc_inject_finish_and_silu(
    bool with_inject,
    bool already_silu,
    const runtime::WeightSlot& hc_up_w,
    bf16_t* hc_low,
    bf16_t* inject_out,
    uint32_t* q_codes_u32,
    float* q_scales,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    if (cta == 0u) {
        if (!already_silu) {
            const float v = bf16_ptr(hc_low + tid) * (1.0f / static_cast<float>(kHc));
            hc_low[tid] = to_bf16(v / (1.0f + __expf(-v)));
            __syncthreads();
        }
        if (!is_hc_fast_enc(hc_up_w.format)) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (warp < 2u) {
                const uint16_t* suh = static_cast<const uint16_t*>(hc_up_w.payload.exl3.suh);
                quantize_128_chunk_suh(hc_low, nullptr, suh, warp, lane, true,
                                       q_codes_u32 + warp * 32u, q_scales + warp);
            }
        }
    }
    if (with_inject && cta == 1u) {
        hc_inject_finish_warp(q_scales, inject_out, tid);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void hc_mix_reduce(
    bool finish_inject,
    const float* q_scales,
    bf16_t* inject_out,
    const bf16_t* hc_up,
    const bf16_t* normed,
    bf16_t* mixed_out,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid) {
    if (cta < 8u) {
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
    } else if (finish_inject && cta == 8u) {
        hc_inject_finish_warp(q_scales, inject_out, tid);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_ple_tail(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    bf16_t* hyper_cur,
    bf16_t* hyper_nxt,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot) {
    uint8_t* sc = args.scratch;
    bf16_t* ple_key = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleKey);
    bf16_t* ple_val = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleVal);
    bf16_t* ple_kn = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleKeyNorm);
    bf16_t* ple_qn = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleQueryNorm);
    bf16_t* ple_dot = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleDotGate);
    bf16_t* ple_bcast = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleBcast);
    bf16_t* ple_cn = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleConvNorm);
    bf16_t* ple_sc = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffPleShortConv);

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
            const float scaled = __bfloat162float(__float2bfloat16(dot_bf * (1.0f / sqrtf(2048.0f))));
            const float mag = fabsf(scaled);
            const float root = sqrtf(mag > 1.0e-6f ? mag : 1.0e-6f);
            const float sign = scaled < 0.0f ? -1.0f : (scaled > 0.0f ? 1.0f : 0.0f);
            ple_dot[cta] = to_bf16(sign * root);
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 8u) {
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

    if (cta < 32u && slot < args.ple_conv_max_sequences && args.ple_conv_state_base != nullptr) {
        const uint32_t ch = cta * kThreads + tid;
        bf16_t* state = args.ple_conv_state_base +
            static_cast<uint64_t>(slot) * args.ple_conv_slot_stride +
            static_cast<uint64_t>(ld.ple_state_index) * args.ple_conv_layer_stride;
        float hist[kQwen4_35bPleConvHist];
#pragma unroll
        for (uint32_t i = 0u; i < kQwen4_35bPleConvHist; ++i)
            hist[i] = bf16_ptr(state + static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch);
        const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_ple_conv].device_ptr) +
                           static_cast<uint64_t>(ch) * 4u;
        const float x = bf16_ptr(ple_cn + ch);
        const float y = bf16_ptr(cw + 0u) * hist[0] + bf16_ptr(cw + 1u) * hist[3] +
                        bf16_ptr(cw + 2u) * hist[6] + bf16_ptr(cw + 3u) * x;
        ple_sc[ch] = to_bf16(y / (1.0f + expf(-y)));
#pragma unroll
        for (uint32_t i = 0u; i + 1u < kQwen4_35bPleConvHist; ++i)
            state[static_cast<uint64_t>(i) * args.ple_conv_history_stride + ch] = to_bf16(hist[i + 1u]);
        state[static_cast<uint64_t>(kQwen4_35bPleConvHist - 1u) * args.ple_conv_history_stride + ch] =
            to_bf16(x);
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < 32u) {
        const uint32_t ch = cta * kThreads + tid;
        const float out_val =
            __bfloat162float(__float2bfloat16(bf16_ptr(ple_bcast + ch) + bf16_ptr(ple_sc + ch)));
        hyper_nxt[ch] = to_bf16(bf16_ptr(hyper_cur + ch) + out_val);
    }
    grid_barrier(ctrl, next_epoch, tid);
}

template <uint32_t kTpSize = 1u>
__device__ __forceinline__ void run_gdn_core(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot,
    bool fused_gdn_ab = false,
    bool skip_phase3 = false) {
    uint8_t* sc = args.scratch;
    const uint32_t gdn_val_heads = args.gdn_val_heads;
    const uint32_t gdn_key_feat = args.gdn_key_heads * 128u;
    const uint32_t qk_ctas = (2u * gdn_key_feat) >> 8u;
    const uint32_t k_cta_start = qk_ctas >> 1u;
    const uint32_t conv_ctas = (2u * gdn_key_feat + gdn_val_heads * 128u) >> 8u;
    bf16_t* qkv = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnQkv);
    bf16_t* z = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnZ);
    bf16_t* b_buf = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnAB);
    bf16_t* a_buf = b_buf + gdn_val_heads;
    bf16_t* act = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnAct);
    float* nq = reinterpret_cast<float*>(sc + kQwen4_35bOffGdnNq);
    float* nk = reinterpret_cast<float*>(sc + kQwen4_35bOffGdnNk);
    float* rec = reinterpret_cast<float*>(sc + kQwen4_35bOffGdnRec);
    bf16_t* gated = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffGdnGated);
    const float* yprime_split = reinterpret_cast<const float*>(sc + kQwen4_35bScratchOffYprime);

    bool handled_tp_conv = false;
    if constexpr (kTpSize == 2u) {
        const bool gdn_exl3_cols =
            args.weights[ld.w_attn0].format != kEncBf16 &&
            args.weights[ld.w_attn1].format != kEncBf16 &&
            args.weights[ld.w_attn0].cols == kH &&
            args.weights[ld.w_attn1].cols == kH;
        const bool gdn_tp2_split =
            gdn_exl3_cols && gdn_val_heads == 16u && args.gdn_key_heads == 8u &&
            args.weights[ld.w_attn0].rows == 4096u && args.weights[ld.w_attn1].rows == 2048u;
        if (gdn_tp2_split) {
            handled_tp_conv = true;
            if (cta < 32u && slot < args.gdn_state.max_sequences) {
                const uint32_t nb = cta;
                if (tid < 128u) {
                    s.u.exl3.accum[tid] =
                        yprime_split[nb * 128u + tid] + yprime_split[(32u + nb) * 128u + tid];
                }
                lds_barrier();
                const uint16_t* svh = static_cast<const uint16_t*>(args.weights[ld.w_attn0].payload.exl3.svh);
                bf16_t* qkv_lds = reinterpret_cast<bf16_t*>(s.red + 16u);
                rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, qkv_lds, tid);
                float xf = 0.0f;
                if (tid < 128u) {
                    const uint32_t ch = nb * 128u + tid;
                    bf16_t* cstate = args.gdn_state.conv_base +
                        static_cast<uint64_t>(slot) * args.gdn_state.conv_slot_stride +
                        static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
                    const float s0 = bf16_ptr(cstate + ch);
                    const float s1 = bf16_ptr(cstate + args.gdn_state.conv_history_stride + ch);
                    const float s2 = bf16_ptr(cstate + 2ull * args.gdn_state.conv_history_stride + ch);
                    const bf16_t x_b = qkv_lds[tid];
                    const float x = bf16_ptr(&x_b);
                    const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_attn0].device_ptr) +
                                       static_cast<uint64_t>(ch) * 4u;
                    const float y = bf16_ptr(cw + 0u) * s0 + bf16_ptr(cw + 1u) * s1 +
                                    bf16_ptr(cw + 2u) * s2 + bf16_ptr(cw + 3u) * x;
                    const bf16_t act_bf = to_bf16(y / (1.0f + expf(-y)));
                    cstate[ch] = to_bf16(s1);
                    cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
                    cstate[2ull * args.gdn_state.conv_history_stride + ch] = x_b;
                    if (nb >= 16u) {
                        act[ch] = act_bf;
                    } else {
                        const uint32_t warp = tid >> 5u;
                        const uint32_t lane = tid & 31u;
                        xf = bf16_ptr(&act_bf);
                        float ss = xf * xf;
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
                        if (lane == 0u) s.red[warp] = ss;
                    }
                }
                lds_barrier();
                if (nb < 16u && tid < 128u) {
                    const bool is_k = (nb >= 8u);
                    const uint32_t head = is_k ? (nb - 8u) : nb;
                    const float hss = s.red[0] + s.red[1] + s.red[2] + s.red[3];
                    const float inv = rsqrtf(hss + 1e-6f);
                    const float post = is_k ? 1.0f : kInvSqrt128;
                    float* dst = (is_k ? nk : nq) + head * kQwen4_35bGdnHeadDim;
                    dst[tid] = (xf * inv) * post;
                }
            } else if (cta >= 32u && cta < 48u) {
                const uint32_t nb = cta - 32u;
                if (tid < 128u) {
                    s.u.exl3.accum[tid] =
                        yprime_split[(64u + nb) * 128u + tid] +
                        yprime_split[(80u + nb) * 128u + tid] +
                        yprime_split[(96u + nb) * 128u + tid] +
                        yprime_split[(112u + nb) * 128u + tid];
                }
                lds_barrier();
                const uint16_t* svh = static_cast<const uint16_t*>(args.weights[ld.w_attn1].payload.exl3.svh);
                rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, z + nb * 128u, tid);
            }
        }
    } else if constexpr (kTpSize == 4u) {
        const bool gdn_exl3_cols =
            args.weights[ld.w_attn0].format != kEncBf16 &&
            args.weights[ld.w_attn1].format != kEncBf16 &&
            args.weights[ld.w_attn0].cols == kH &&
            args.weights[ld.w_attn1].cols == kH;
        const bool gdn_tp4_split =
            gdn_exl3_cols && gdn_val_heads == 8u && args.gdn_key_heads == 4u &&
            args.weights[ld.w_attn0].rows == 2048u && args.weights[ld.w_attn1].rows == 1024u;
        if (gdn_tp4_split) {
            handled_tp_conv = true;
            if (cta < 16u && slot < args.gdn_state.max_sequences) {
                const uint32_t nb = cta;
                if (tid < 128u) {
                    s.u.exl3.accum[tid] =
                        yprime_split[nb * 128u + tid] +
                        yprime_split[(16u + nb) * 128u + tid] +
                        yprime_split[(32u + nb) * 128u + tid] +
                        yprime_split[(48u + nb) * 128u + tid];
                }
                lds_barrier();
                const uint16_t* svh = static_cast<const uint16_t*>(args.weights[ld.w_attn0].payload.exl3.svh);
                bf16_t* qkv_lds = reinterpret_cast<bf16_t*>(s.red + 16u);
                rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, qkv_lds, tid);
                float xf = 0.0f;
                if (tid < 128u) {
                    const uint32_t ch = nb * 128u + tid;
                    bf16_t* cstate = args.gdn_state.conv_base +
                        static_cast<uint64_t>(slot) * args.gdn_state.conv_slot_stride +
                        static_cast<uint64_t>(ld.state_index) * args.gdn_state.conv_layer_stride;
                    const float s0 = bf16_ptr(cstate + ch);
                    const float s1 = bf16_ptr(cstate + args.gdn_state.conv_history_stride + ch);
                    const float s2 = bf16_ptr(cstate + 2ull * args.gdn_state.conv_history_stride + ch);
                    const bf16_t x_b = qkv_lds[tid];
                    const float x = bf16_ptr(&x_b);
                    const bf16_t* cw = static_cast<const bf16_t*>(args.params[ld.p_attn0].device_ptr) +
                                       static_cast<uint64_t>(ch) * 4u;
                    const float y = bf16_ptr(cw + 0u) * s0 + bf16_ptr(cw + 1u) * s1 +
                                    bf16_ptr(cw + 2u) * s2 + bf16_ptr(cw + 3u) * x;
                    const bf16_t act_bf = to_bf16(y / (1.0f + expf(-y)));
                    cstate[ch] = to_bf16(s1);
                    cstate[args.gdn_state.conv_history_stride + ch] = to_bf16(s2);
                    cstate[2ull * args.gdn_state.conv_history_stride + ch] = x_b;
                    if (nb >= 8u) {
                        act[ch] = act_bf;
                    } else {
                        const uint32_t warp = tid >> 5u;
                        const uint32_t lane = tid & 31u;
                        xf = bf16_ptr(&act_bf);
                        float ss = xf * xf;
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) ss += __shfl_xor(ss, off);
                        if (lane == 0u) s.red[warp] = ss;
                    }
                }
                lds_barrier();
                if (nb < 8u && tid < 128u) {
                    const bool is_k = (nb >= 4u);
                    const uint32_t head = is_k ? (nb - 4u) : nb;
                    const float hss = s.red[0] + s.red[1] + s.red[2] + s.red[3];
                    const float inv = rsqrtf(hss + 1e-6f);
                    const float post = is_k ? 1.0f : kInvSqrt128;
                    float* dst = (is_k ? nk : nq) + head * kQwen4_35bGdnHeadDim;
                    dst[tid] = (xf * inv) * post;
                }
            } else if (cta >= 16u && cta < 24u) {
                const uint32_t nb = cta - 16u;
                if (tid < 128u) {
                    float sum = 0.0f;
#pragma unroll
                    for (uint32_t sp = 0u; sp < 8u; ++sp) {
                        sum += yprime_split[(64u + sp * 8u + nb) * 128u + tid];
                    }
                    s.u.exl3.accum[tid] = sum;
                }
                lds_barrier();
                const uint16_t* svh = static_cast<const uint16_t*>(args.weights[ld.w_attn1].payload.exl3.svh);
                rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, z + nb * 128u, tid);
            }
        }
    }
    if (!handled_tp_conv) {
        if (cta < conv_ctas && slot < args.gdn_state.max_sequences) {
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
                float* dst = (is_k ? nk : nq) + head * kQwen4_35bGdnHeadDim;
                dst[d] = (xf * inv) * post;
            }
        } else if (cta >= 32u && cta < 64u && args.weights[ld.w_attn1].format != kEncBf16 &&
                   args.weights[ld.w_attn1].rows == kQwen4_35bGdnValFeat) {
            const uint32_t nb = cta - 32u;
            const float* yprime_split = reinterpret_cast<const float*>(sc + kQwen4_35bScratchOffYprime);
            if (tid < 128u) {
                s.u.exl3.accum[tid] =
                    yprime_split[nb * 128u + tid] + yprime_split[(32u + nb) * 128u + tid];
            }
            lds_barrier();
            const uint16_t* svh = static_cast<const uint16_t*>(args.weights[ld.w_attn1].payload.exl3.svh);
            rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, z + nb * 128u, tid);
        }
    }
    if (fused_gdn_ab && cta >= 64u && cta < 64u + 2u * gdn_val_heads) {
        const uint32_t idx_ab = cta - 64u;
        const bool is_a = (idx_ab >= gdn_val_heads);
        const uint32_t row = is_a ? (idx_ab - gdn_val_heads) : idx_ab;
        const auto& abw = args.weights[is_a ? ld.w_attn3 : ld.w_attn2];
        ConstGlobalPtr<bf16_t> wrow = as_global(
            static_cast<const bf16_t*>(abw.payload.bf16.data) +
            static_cast<uint64_t>(row) * kH);
        ConstGlobalPtr<bf16_t> mx = as_global(
            reinterpret_cast<const bf16_t*>(sc + kQwen4_35bScratchOffMixed));
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        const uint32_t c = warp * 256u + lane * 8u;
        const short8_t wv = load_nt_s8(wrow + c);
        const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(mx + c);
        float acc = 0.0f;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        lds_barrier();
        if (warp == 0u) {
            float bsum = (lane < 8u) ? s.red[lane] : 0.0f;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) bsum += __shfl_down(bsum, off, 32);
            if (lane == 0u) {
                (is_a ? a_buf : b_buf)[row] = to_bf16(bsum);
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (slot < args.gdn_state.max_sequences &&
        ((kTpSize == 4u && gdn_val_heads == 8u && cta < 128u) ||
         (kTpSize == 2u && gdn_val_heads == 16u && cta < 128u) ||
         ((kTpSize != 4u || gdn_val_heads != 8u) &&
          (kTpSize != 2u || gdn_val_heads != 16u) && cta < gdn_val_heads * 4u))) {
        auto run_rec = [&](auto vtile_tag) {
            constexpr uint32_t kVTile = decltype(vtile_tag)::value;
            constexpr uint32_t kV4 = kVTile / 4u;
            constexpr uint32_t kWk = 128u;
            constexpr uint32_t kWarps = 8u;
            constexpr uint32_t kRowsPerWave = kWk / kWarps;
            constexpr uint32_t kKStride = 32u / kV4;
            constexpr uint32_t kReps = kRowsPerWave / kKStride;
            constexpr uint32_t kCtaShift = (kVTile == 8u) ? 4u : ((kVTile == 16u) ? 3u : 2u);
            constexpr uint32_t kCtaMask = (1u << kCtaShift) - 1u;

            const uint32_t v_head = cta >> kCtaShift;
            const uint32_t vg = cta & kCtaMask;
            const uint32_t v0 = vg * kVTile;
            const uint32_t qk_head = v_head >> 1u;
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t lane_v4 = lane & (kV4 - 1u);
            const uint32_t lane_k = lane / kV4;

            if (tid == 0u) {
                const float dt_b = bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn1].device_ptr) + v_head);
                const float neg_exp_a = -__expf(
                    bf16_ptr(static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr) + v_head));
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

            float* const state_head = args.gdn_state.recurrent_base +
                static_cast<uint64_t>(slot) * args.gdn_state.recurrent_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.gdn_state.recurrent_layer_stride +
                static_cast<uint64_t>(v_head) * kWk * 128u + v0 + lane_v4 * 4u;
            GlobalPtr<float> state_head_g = as_global(state_head);

            float4 s_reg[kReps];
            float4 kv_acc{0.0f, 0.0f, 0.0f, 0.0f};
            float4 sq_acc{0.0f, 0.0f, 0.0f, 0.0f};
            {
                const uint32_t k_wave_base = warp * kRowsPerWave;
#pragma unroll
                for (uint32_t r = 0u; r < kReps; ++r) {
                    const uint32_t kk = k_wave_base + r * kKStride + lane_k;
                    const float4 sv = load_nt_f4(reinterpret_cast<ConstGlobalPtr<float4>>(
                        state_head_g + static_cast<size_t>(kk) * 128u));
                    s_reg[r] = sv;
                    const float kr = __shfl(kl, r * kKStride + lane_k);
                    const float qr = __shfl(ql, r * kKStride + lane_k);
                    kv_acc.x = __fmaf_rn(sv.x, kr, kv_acc.x);
                    kv_acc.y = __fmaf_rn(sv.y, kr, kv_acc.y);
                    kv_acc.z = __fmaf_rn(sv.z, kr, kv_acc.z);
                    kv_acc.w = __fmaf_rn(sv.w, kr, kv_acc.w);
                    sq_acc.x = __fmaf_rn(sv.x, qr, sq_acc.x);
                    sq_acc.y = __fmaf_rn(sv.y, qr, sq_acc.y);
                    sq_acc.z = __fmaf_rn(sv.z, qr, sq_acc.z);
                    sq_acc.w = __fmaf_rn(sv.w, qr, sq_acc.w);
                }
#pragma unroll
                for (uint32_t off = kV4; off < 32u; off <<= 1u) {
                    kv_acc.x += __shfl_xor(kv_acc.x, off);
                    kv_acc.y += __shfl_xor(kv_acc.y, off);
                    kv_acc.z += __shfl_xor(kv_acc.z, off);
                    kv_acc.w += __shfl_xor(kv_acc.w, off);
                    sq_acc.x += __shfl_xor(sq_acc.x, off);
                    sq_acc.y += __shfl_xor(sq_acc.y, off);
                    sq_acc.z += __shfl_xor(sq_acc.z, off);
                    sq_acc.w += __shfl_xor(sq_acc.w, off);
                }
                if (lane_k == 0u) {
                    s.u.gdn.kv[warp][lane_v4] = kv_acc;
                    s.u.gdn.sq[warp][lane_v4] = sq_acc;
                }
                if (lane == 0u) s.u.gdn.kq[warp] = kq_local;
            }
            lds_barrier();

            {
                float4 kv_sum = s.u.gdn.kv[0][lane_v4];
                float4 sq_sum = s.u.gdn.sq[0][lane_v4];
                float kq_dot = s.u.gdn.kq[0];
#pragma unroll
                for (uint32_t w = 1u; w < kWarps; ++w) {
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
            }
        };
        if constexpr (kTpSize == 4u) {
            if (gdn_val_heads == 8u) {
                run_rec(std::integral_constant<uint32_t, 8u>{});
            } else {
                run_rec(std::integral_constant<uint32_t, 32u>{});
            }
        } else if constexpr (kTpSize == 2u) {
            if (gdn_val_heads == 16u) {
                run_rec(std::integral_constant<uint32_t, 16u>{});
            } else {
                run_rec(std::integral_constant<uint32_t, 32u>{});
            }
        } else {
            run_rec(std::integral_constant<uint32_t, 32u>{});
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
    if (skip_phase3) return;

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
                uint32_t* q_codes = reinterpret_cast<uint32_t*>(sc + kQwen4_35bScratchOffQCodes);
                float* q_scales = reinterpret_cast<float*>(sc + kQwen4_35bScratchOffQScales);
                q_codes[v_head * 32u + lane] = packed;
                if (lane == 0u) q_scales[v_head] = qsc;
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);
}

template <typename SharedT>
__device__ __forceinline__ void qsa_pick_bin_and_zero(
    uint32_t* hist,
    uint32_t num_bins,
    uint32_t bins_per_thread,
    uint32_t shift,
    uint32_t rem_in,
    Qwen4_35bCtrl* ctrl,
    SharedT& s,
    uint32_t tid) {
    uint32_t local_cnt = 0u;
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        local_cnt += hist[(num_bins - 1u) - (tid * bins_per_thread + k)];
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t w_incl = local_cnt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t v = __shfl_up(w_incl, off, 32);
        if (lane >= off) w_incl += v;
    }
    if (lane == 31u) s.red[warp] = w_incl;
    lds_barrier();
    if (warp == 0u) {
        uint32_t ws = (lane < 8u) ? s.red[lane] : 0u;
#pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t v = __shfl_up(ws, off, 32);
            if (lane >= off) ws += v;
        }
        if (lane < 8u) s.red[8u + lane] = ws;
    }
    lds_barrier();
    const uint32_t warp_base = (warp > 0u) ? s.red[8u + warp - 1u] : 0u;
    const uint32_t incl = warp_base + w_incl;
    const uint32_t excl = incl - local_cnt;
    if (excl < rem_in && incl >= rem_in) {
        uint32_t r = rem_in - excl;
        for (uint32_t k = 0u; k < bins_per_thread; ++k) {
            const uint32_t bin = (num_bins - 1u) - (tid * bins_per_thread + k);
            const uint32_t c = hist[bin];
            if (c >= r) {
                if (shift == 20u) ctrl->qsa_select_threshold = bin << 20u;
                else ctrl->qsa_select_threshold |= bin << shift;
                ctrl->qsa_selected_count = r;
                break;
            }
            r -= c;
        }
    }
    __syncthreads();
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        hist[tid * bins_per_thread + k] = 0u;
    }
}

template <typename SharedT>
__device__ __forceinline__ void qsa_pick_bin_and_zero_ptr(
    uint32_t* hist,
    uint32_t num_bins,
    uint32_t bins_per_thread,
    uint32_t shift,
    uint32_t rem_in,
    uint32_t* thresh_out,
    uint32_t* rem_out,
    SharedT& s,
    uint32_t tid) {
    uint32_t local_cnt = 0u;
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        local_cnt += hist[(num_bins - 1u) - (tid * bins_per_thread + k)];
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t w_incl = local_cnt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t v = __shfl_up(w_incl, off, 32);
        if (lane >= off) w_incl += v;
    }
    if (lane == 31u) s.red[warp] = __uint_as_float(w_incl);
    lds_barrier();
    if (warp == 0u) {
        uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t v = __shfl_up(ws, off, 32);
            if (lane >= off) ws += v;
        }
        if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
    }
    lds_barrier();
    const uint32_t total = __float_as_uint(s.red[15u]);
    const uint32_t warp_base = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
    const uint32_t incl = warp_base + w_incl;
    const uint32_t excl = incl - local_cnt;
    if (total < rem_in) {
        if (tid == 0u) {
            if (shift == 20u) *thresh_out = 0u;
            *rem_out = rem_in - total;
        }
    } else if (excl < rem_in && incl >= rem_in) {
        uint32_t r = rem_in - excl;
        for (uint32_t k = 0u; k < bins_per_thread; ++k) {
            const uint32_t bin = (num_bins - 1u) - (tid * bins_per_thread + k);
            const uint32_t c = hist[bin];
            if (c >= r) {
                if (shift == 20u) *thresh_out = bin << 20u;
                else *thresh_out |= bin << shift;
                *rem_out = r;
                break;
            }
            r -= c;
        }
    }
    __syncthreads();
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        hist[tid * bins_per_thread + k] = 0u;
    }
}

template <typename SharedT>
__device__ __forceinline__ void qsa_pick_bin_local(
    const uint32_t* hist,
    uint32_t num_bins,
    uint32_t bins_per_thread,
    uint32_t shift,
    uint32_t prefix_in,
    uint32_t rem_in,
    uint32_t& prefix_out,
    uint32_t& rem_out,
    SharedT& s,
    uint32_t tid) {
    uint32_t local_cnt = 0u;
    for (uint32_t k = 0u; k < bins_per_thread; ++k) {
        local_cnt += hist[(num_bins - 1u) - (tid * bins_per_thread + k)];
    }
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    uint32_t w_incl = local_cnt;
#pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1u) {
        const uint32_t v = __shfl_up(w_incl, off, 32);
        if (lane >= off) w_incl += v;
    }
    if (lane == 31u) s.red[warp] = __uint_as_float(w_incl);
    lds_barrier();
    if (warp == 0u) {
        uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1u) {
            const uint32_t v = __shfl_up(ws, off, 32);
            if (lane >= off) ws += v;
        }
        if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
    }
    lds_barrier();
    const uint32_t warp_base = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
    const uint32_t incl = warp_base + w_incl;
    const uint32_t excl = incl - local_cnt;
    if (excl < rem_in && incl >= rem_in) {
        uint32_t r = rem_in - excl;
        for (uint32_t k = 0u; k < bins_per_thread; ++k) {
            const uint32_t bin = (num_bins - 1u) - (tid * bins_per_thread + k);
            const uint32_t c = hist[bin];
            if (c >= r) {
                s.red[16u] = __uint_as_float(shift == 20u ? (bin << 20u) : (prefix_in | (bin << shift)));
                s.red[17u] = __uint_as_float(r);
                break;
            }
            r -= c;
        }
    }
    lds_barrier();
    prefix_out = __float_as_uint(s.red[16u]);
    rem_out = __float_as_uint(s.red[17u]);
    lds_barrier();
}

template <typename SharedT>
__device__ __forceinline__ void qsa_cta_local_topk(
    const uint32_t* row_scores,
    uint32_t visible_blocks,
    uint32_t complete,
    uint32_t max_blocks,
    uint32_t top_k,
    uint32_t* dst_blocks,
    uint32_t* dst_cnt,
    SharedT& s,
    uint32_t tid) {
    const uint32_t eff_top_k = (top_k < kQwen4_35bIdxTopK) ? top_k : kQwen4_35bIdxTopK;
    if (eff_top_k == 0u) {
        if (tid == 0u) {
            uint32_t sel_cnt = 0u;
            if (complete < max_blocks && sel_cnt < kQwen4_35bIdxTopK + 1u) {
                dst_blocks[sel_cnt++] = complete;
            }
            *dst_cnt = sel_cnt;
        }
        return;
    }

    for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
    lds_barrier();
    for (uint32_t blk = tid; blk < visible_blocks; blk += kThreads) {
        atomicAdd(&s.u.sel.hist[(row_scores[blk] >> 20u) & 0x7FFu], 1u);
    }
    lds_barrier();
    uint32_t prefix = 0u;
    uint32_t rem = eff_top_k;
    qsa_pick_bin_local(s.u.sel.hist, 2048u, 8u, 20u, 0u, rem, prefix, rem, s, tid);

    for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
    lds_barrier();
    for (uint32_t blk = tid; blk < visible_blocks; blk += kThreads) {
        const uint32_t bits = row_scores[blk];
        if ((bits & 0xFFF00000u) == prefix) {
            atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
        }
    }
    lds_barrier();
    qsa_pick_bin_local(s.u.sel.hist, 1024u, 4u, 10u, prefix, rem, prefix, rem, s, tid);

    for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
    lds_barrier();
    for (uint32_t blk = tid; blk < visible_blocks; blk += kThreads) {
        const uint32_t bits = row_scores[blk];
        if ((bits & 0xFFFFFC00u) == prefix) {
            atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
        }
    }
    lds_barrier();
    uint32_t thresh = 0u;
    uint32_t eq_rem = 0u;
    qsa_pick_bin_local(s.u.sel.hist, 1024u, 4u, 0u, prefix, rem, thresh, eq_rem, s, tid);

    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_mask = (1u << lane) - 1u;
    uint32_t out_base = 0u;
    uint32_t eq_left = eq_rem;
    for (uint32_t chunk = 0u; chunk < visible_blocks; chunk += kThreads) {
        const uint32_t blk = chunk + tid;
        uint32_t is_gt = 0u;
        uint32_t is_eq = 0u;
        if (blk < visible_blocks) {
            const uint32_t bits = row_scores[blk];
            is_gt = (bits > thresh) ? 1u : 0u;
            is_eq = (bits == thresh) ? 1u : 0u;
        }
        const uint32_t gt_mask = static_cast<uint32_t>(__ballot(is_gt != 0u));
        const uint32_t eq_mask = static_cast<uint32_t>(__ballot(is_eq != 0u));
        const uint32_t w_gt_excl = __popc(gt_mask & lane_mask);
        const uint32_t w_eq_excl = __popc(eq_mask & lane_mask);
        if (lane == 0u) {
            s.red[warp] = __uint_as_float((__popc(gt_mask) << 16u) | __popc(eq_mask));
        }
        lds_barrier();
        if (warp == 0u) {
            uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
            for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                const uint32_t v = __shfl_up(ws, off, 32);
                if (lane >= off) ws += v;
            }
            if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
        }
        lds_barrier();
        const uint32_t wbase = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
        const uint32_t gt_excl = (wbase >> 16u) + w_gt_excl;
        const uint32_t eq_excl = (wbase & 0xFFFFu) + w_eq_excl;
        const uint32_t tot = __float_as_uint(s.red[15u]);
        const uint32_t chunk_gt = tot >> 16u;
        const uint32_t chunk_eq = tot & 0xFFFFu;
        const uint32_t chunk_eq_taken = (chunk_eq < eq_left) ? chunk_eq : eq_left;
        if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_left)) {
            const uint32_t eq_before_me = (eq_excl < eq_left) ? eq_excl : eq_left;
            const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
            if (dst_idx < kQwen4_35bIdxTopK + 1u) {
                dst_blocks[dst_idx] = blk;
            }
        }
        out_base += chunk_gt + chunk_eq_taken;
        eq_left -= chunk_eq_taken;
        lds_barrier();
    }
    if (tid == 0u) {
        uint32_t sel_cnt = eff_top_k;
        if (sel_cnt > visible_blocks) sel_cnt = visible_blocks;
        if (complete < max_blocks && sel_cnt < kQwen4_35bIdxTopK + 1u) {
            dst_blocks[sel_cnt++] = complete;
        }
        *dst_cnt = sel_cnt;
    }
}

__device__ __forceinline__ uint64_t rotg4_tiered_gvec(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t state_index,
    uint32_t phys,
    uint32_t pt,
    uint32_t tok_in_pg,
    uint32_t kv_head,
    bool& is_host_out) {
    const uint32_t vram_pages =
        args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
    is_host_out = (args.k_rotg4_host_pool != nullptr) && (phys >= vram_pages);
    const uint32_t local_phys = is_host_out ? (phys - vram_pages) : phys;
    const uint32_t stride_pages = is_host_out ? args.rotg4_host_num_pages : vram_pages;
    return (static_cast<uint64_t>(state_index) * stride_pages + local_phys) *
               pt * args.rotg4_kv_heads +
           static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head;
}

template <bool kQFromLds = false>
__device__ __forceinline__ void rotg4_attn_step(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t state_index,
    uint32_t kv_head,
    uint32_t lane,
    uint32_t g,
    uint32_t k_slot_bytes,
    uint64_t sink_elems_tok,
    uint64_t sink_elems_slot,
    uint32_t tok_in_pg,
    uint32_t sid,
    bool use_sink,
    const uint8_t* ks,
    const uint8_t* vs,
    float g4_lut,
    const float* q_src,
    float& m_run,
    float& l_run,
    float (&o_acc)[8]) {
    constexpr uint32_t kQStep = kQFromLds ? 32u : 1u;
    float dot = 0.0f;
    float k_svec = 1.0f;
    uint64_t soff = 0ull;
    if (use_sink) {
        soff =
            static_cast<uint64_t>(state_index) * args.rotg4_sink_slots * sink_elems_slot +
            static_cast<uint64_t>(sid) * sink_elems_slot +
            static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
        uint16_t h[8];
        __builtin_memcpy(h, args.k_rotg4_sink_pool + soff, sizeof(h));
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            dot = __fmaf_rn(q_src[j * kQStep], __half2float(__ushort_as_half(h[j])), dot);
        }
    } else {
        const uint64_t khdr = rot::load_rotg4_hdr(ks, k_slot_bytes);
        const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
        k_svec = rot::unpack_rotg4_eff_svec(khdr);
        const uint32_t rgu = rot::unpack_rotg4_rg(khdr, g);
        const float krg = (kmode != 0u)
            ? static_cast<float>(rgu)
            : (static_cast<float>(rgu) * rot::kInv63);
        const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[lane];
        if (args.rotg4_format.k_bits == 5u) {
            const uint32_t mw = reinterpret_cast<const uint32_t*>(ks + 128u)[g];
            const uint32_t m8 = (mw >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = rot::kG5F32[((kw4 >> (j * 4u)) & 0xFu) | (((m8 >> j) & 1u) << 4u)];
                dot = __fmaf_rn(q_src[j * kQStep], kv, dot);
            }
        } else if (kmode != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = static_cast<float>(static_cast<int>((kw4 >> (j * 4u)) & 0xFu) * 2 - 15);
                dot = __fmaf_rn(q_src[j * kQStep], kv, dot);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float kv = __shfl(g4_lut, static_cast<int>((kw4 >> (j * 4u)) & 0xFu), 32);
                dot = __fmaf_rn(q_src[j * kQStep], kv, dot);
            }
        }
        dot *= krg;
    }

#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off, 32);
    dot *= k_svec;

    const float m_new = fmaxf(m_run, dot);
    const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
    const float p = expf(dot - m_new);
    l_run = l_run * alpha + p;
    m_run = m_new;

    if (use_sink) {
        uint16_t h[8];
        __builtin_memcpy(h, args.v_rotg4_sink_pool + soff, sizeof(h));
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            o_acc[j] = __fmaf_rn(p, __half2float(__ushort_as_half(h[j])), o_acc[j] * alpha);
        }
    } else {
        const uint64_t vhdr = rot::load_rotg4_hdr(vs, 136u);
        const uint32_t vmode = rot::unpack_rotg4_mode(vhdr);
        const float v_svec = rot::unpack_rotg4_eff_svec(vhdr);
        const uint32_t rgu = rot::unpack_rotg4_rg(vhdr, g);
        const float vrg = (vmode != 0u)
            ? static_cast<float>(rgu)
            : (static_cast<float>(rgu) * rot::kInv63);
        const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[lane];
        const float pv_rg = (p * v_svec) * vrg;
        if (vmode != 0u) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float vv = static_cast<float>(static_cast<int>((vw4 >> (j * 4u)) & 0xFu) * 2 - 15);
                o_acc[j] = __fmaf_rn(pv_rg, vv, o_acc[j] * alpha);
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                const float vv = __shfl(g4_lut, static_cast<int>((vw4 >> (j * 4u)) & 0xFu), 32);
                o_acc[j] = __fmaf_rn(pv_rg, vv, o_acc[j] * alpha);
            }
        }
    }
}

struct QsaPhysSplit {
    uint32_t group;
    uint32_t split;
    uint32_t splits;
};

__host__ __device__ constexpr QsaPhysSplit qsa_phys_split(
    uint32_t head_groups, uint32_t cta, uint32_t grid) {
    const uint32_t base = grid / head_groups;
    const uint32_t rem = grid - head_groups * base;
    const uint32_t big_ctas = rem * (base + 1u);
    if (cta < big_ctas) {
        const uint32_t sp = base + 1u;
        const uint32_t g = cta / sp;
        return {g, cta - g * sp, sp};
    }
    const uint32_t c = cta - big_ctas;
    const uint32_t g = rem + c / base;
    return {g, c - (g - rem) * base, base};
}

__device__ __forceinline__ bool tree_m13_kpos_visible(uint32_t root_pos, uint32_t m, uint32_t kpos) {
    if (kpos < root_pos) return true;
    const uint32_t d = kpos - root_pos;
    return d < kQwen4_35bTreeM13Rows && ((kQwen4_35bTreeM13AncMask[m] & (1u << d)) != 0u);
}

__device__ __forceinline__ uint32_t tree_m13_base_complete(const Qwen4_35bMegakernelArgs& args) {
    const uint32_t root_pos = args.positions != nullptr ? args.positions[0] : 0u;
    return root_pos / args.qsa_compress_ratio;
}

__device__ __forceinline__ uint32_t tree_m13_tail_blocks(
    uint32_t root_pos,
    uint32_t m,
    uint32_t ratio,
    uint32_t max_blocks,
    uint32_t out[3]) {
    uint32_t cnt = 0u;
    const uint32_t b0 = root_pos / ratio;
    if (b0 < max_blocks) out[cnt++] = b0;
    if (m >= 4u) {
        const uint32_t b1 = (root_pos + kQwen4_35bTreeM13Parent[m]) / ratio;
        if (b1 < max_blocks && (cnt == 0u || b1 != out[cnt - 1u])) out[cnt++] = b1;
    }
    if (m >= 1u) {
        const uint32_t b2 = (root_pos + m) / ratio;
        if (b2 < max_blocks && (cnt == 0u || b2 != out[cnt - 1u])) out[cnt++] = b2;
    }
    return cnt;
}

__device__ __forceinline__ uint32_t tree_m13_all_vis_blk(
    uint32_t root_pos,
    uint32_t m,
    uint32_t ratio,
    uint32_t max_blocks,
    uint32_t visible_blocks,
    uint32_t sb) {
    if (sb < visible_blocks) return sb;
    uint32_t tb[3];
    const uint32_t tcnt = tree_m13_tail_blocks(root_pos, m, ratio, max_blocks, tb);
    const uint32_t idx = sb - visible_blocks;
    return idx < tcnt ? tb[idx] : tb[tcnt > 0u ? (tcnt - 1u) : 0u];
}

__device__ __forceinline__ void tree_m13_append_tail_blocks(
    uint32_t root_pos,
    uint32_t m,
    uint32_t ratio,
    uint32_t max_blocks,
    uint32_t* dst_blocks,
    uint32_t* dst_cnt) {
    uint32_t tb[3];
    const uint32_t tcnt = tree_m13_tail_blocks(root_pos, m, ratio, max_blocks, tb);
    const uint32_t b0 = root_pos / ratio;
    uint32_t sel_cnt = *dst_cnt;
    for (uint32_t i = 0u; i < tcnt; ++i) {
        if (tb[i] != b0 && sel_cnt < kQwen4_35bIdxTopK + 3u) {
            dst_blocks[sel_cnt++] = tb[i];
        }
    }
    *dst_cnt = sel_cnt;
}

template <bool kTreeLeaf = false, bool kLowVgpr = false, bool kTreeM13 = false>
__device__ __forceinline__ void rotg4_scalar_attn_cta(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* q_rot,
    float* attn_partials,
    uint32_t cta,
    uint32_t b,
    uint32_t m,
    uint32_t kv_head,
    uint32_t slot,
    uint32_t visible_tok,
    uint32_t complete,
    uint32_t visible_blocks,
    bool all_vis,
    uint32_t sb_begin,
    uint32_t sb_end,
    bool slot_valid,
    float attn_scale,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t qh = kv_head * 8u + warp;
    float* dst = attn_partials +
        (static_cast<size_t>(cta) * 8u + warp) * kRotG4PartialFloats;
    if (!slot_valid || sb_begin >= sb_end) {
        if (lane == 0u) { dst[0] = -1e30f; dst[1] = 0.0f; }
    } else {
        float q_reg[8];
        const bf16_t* qp = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j)
            q_reg[j] = bf16_ptr(qp + j) * rot::sign_of((lane + s.tile) * 8u + j, rot::kSaltKQ);
        rot::wht32_warp(q_reg, lane);
        float* const q_lds = reinterpret_cast<float*>(&s.u.attn.kv.tile[0][0]) + warp * 256u + lane;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float qv = q_reg[j] * attn_scale;
            if constexpr (kLowVgpr) {
                q_lds[j * 32u] = qv;
            } else {
                q_reg[j] = qv;
            }
        }

        const uint32_t pt = args.rotg4_page_tokens;
        const uint32_t* bt = args.table.block_tables +
            static_cast<size_t>(slot) * args.table.block_table_stride;
        const uint32_t g = lane >> 2u;
        const float g4_lut = rot::kG4F32[lane & 15u];
        const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
        const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
        const uint64_t sink_elems_slot =
            static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
        const bool has_sink_pools =
            (args.rotg4_format.sink_tokens > 0u) &&
            (args.rotg4_page_sink_ids != nullptr) && (args.rotg4_sink_slots > 0u) &&
            (args.k_rotg4_sink_pool != nullptr) && (args.v_rotg4_sink_pool != nullptr);
        const bool has_far_lru =
            (args.far_lru.num_sets != 0u) && (args.k_rotg4_host_pool != nullptr);
        const uint64_t lru_layer_base = has_far_lru
            ? static_cast<uint64_t>(ld.state_index) * args.far_lru.slots_per_layer
            : 0ull;
        const uint32_t lru_row_base = b * (kQwen4_35bIdxTopK + 1u);

        float o_acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float m_run = -1e30f;
        float l_run = 0.0f;
        for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
            const uint32_t root_pos = args.positions != nullptr ? args.positions[0] : 0u;
            const uint32_t blk = all_vis
                ? (kTreeM13
                       ? tree_m13_all_vis_blk(
                             root_pos, m, args.qsa_compress_ratio, args.qsa_max_blocks, visible_blocks, sb)
                       : ((sb < visible_blocks) ? sb : complete))
                : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
            const uint32_t tok0 = blk * args.qsa_compress_ratio;
            if (tok0 >= visible_tok) continue;
            const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                ? (visible_tok - tok0) : args.qsa_compress_ratio;
            const int32_t lru_slot = has_far_lru ? args.far_lru.slot_map[lru_row_base + sb] : -1;
            for (uint32_t c = 0u; c < cells; ++c) {
                const uint32_t kpos = tok0 + c;
                if constexpr (kTreeM13) {
                    if (!tree_m13_kpos_visible(root_pos, m, kpos)) {
                        continue;
                    }
                } else if constexpr (kTreeLeaf) {
                    if (args.tree_branch_leaf != 0u && args.rows >= 3u &&
                        m + 1u == args.rows && kpos + 2u == visible_tok) {
                        continue;
                    }
                }
                uint32_t tok_in_pg = 0u;
                uint32_t sid = 0xFFFFFFFFu;
                const uint8_t* ks;
                const uint8_t* vs;
                if (lru_slot >= 0) {
                    const uint64_t cslot = lru_layer_base + static_cast<uint32_t>(lru_slot);
                    const uint64_t so = static_cast<uint64_t>(c) * args.rotg4_kv_heads + kv_head;
                    ks = args.far_lru.k_cache + cslot * args.far_lru.k_blk_bytes + so * k_slot_bytes;
                    vs = args.far_lru.v_cache + cslot * args.far_lru.v_blk_bytes + so * 136u;
                } else {
                    const uint32_t pg_idx = kpos / pt;
                    tok_in_pg = kpos % pt;
                    const uint32_t phys = pg_idx < args.table.block_table_stride
                        ? bt[pg_idx] : args.rotg4_num_pages;
                    if (phys >= args.rotg4_num_pages) continue;
                    bool is_host = false;
                    const uint64_t gvec = rotg4_tiered_gvec(
                        args, ld.state_index, phys, pt, tok_in_pg, kv_head, is_host);
                    if (has_sink_pools && kpos < args.rotg4_format.sink_tokens &&
                        tok_in_pg < args.rotg4_sink_slot_tokens) {
                        sid = args.rotg4_page_sink_ids[phys];
                    }
                    ks = (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) + gvec * k_slot_bytes;
                    vs = (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) + gvec * 136u;
                }
                rotg4_attn_step<kLowVgpr>(
                    args, ld.state_index, kv_head, lane, g, k_slot_bytes,
                    sink_elems_tok, sink_elems_slot, tok_in_pg, sid, sid < args.rotg4_sink_slots,
                    ks, vs, g4_lut, kLowVgpr ? q_lds : q_reg, m_run, l_run, o_acc);
            }
        }
        if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
        if (l_run > 0.0f) {
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[2u + lane * 8u + j] = o_acc[j];
        }
    }
}

template <bool kLowVgpr = false, bool kTreeLeaf = false, uint32_t kQPerKv = 8u, bool kTreeM13 = false>
__device__ __forceinline__ void rotg4_wmma_attn_cta(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* q_rot,
    float* attn_partials,
    uint32_t cta,
    uint32_t b,
    uint32_t m,
    uint32_t kv_head,
    uint32_t slot,
    uint32_t visible_tok,
    uint32_t complete,
    uint32_t visible_blocks,
    bool all_vis,
    uint32_t sb_begin,
    uint32_t sb_end,
    bool slot_valid,
    float attn_scale,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    if (!slot_valid || sb_begin >= sb_end) {
        if (tid < 8u) {
            float* dst = attn_partials +
                (static_cast<size_t>(cta) * 8u + tid) * kRotG4PartialFloats;
            dst[0] = -1e30f;
            dst[1] = 0.0f;
        }
        return;
    }

    const uint32_t wave = uniform_u32(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    {
        const uint32_t q_active = (kQPerKv < 8u) ? ((wave < kQPerKv) ? 1u : 0u) : 1u;
        const uint32_t qh = kv_head * kQPerKv + ((kQPerKv < 8u && wave >= kQPerKv) ? 0u : wave);
        const bf16_t* qp = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
        float qx[8];
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            qx[j] = bf16_ptr(qp + j) * rot::sign_of((lane + s.tile) * 8u + j, rot::kSaltKQ);
        }
        rot::wht32_warp(qx, lane);
        uint32_t qh_out[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            const __half2 h2 = __halves2half2(
                __float2half(qx[j * 2u]), __float2half(qx[j * 2u + 1u]));
            uint32_t packed = 0u;
            __builtin_memcpy(&packed, &h2, sizeof(uint32_t));
            qh_out[j] = q_active ? packed : 0u;
        }
        if constexpr (kLowVgpr) {
            _Float16* const q_l1 =
                reinterpret_cast<_Float16*>(
                    attn_partials + kQsaPartialFloats) +
                static_cast<size_t>(cta) * 8u * 256u;
            __builtin_memcpy(q_l1 + wave * 256u + lane * 8u, qh_out, 16u);
        } else {
            __builtin_memcpy(&s.u.attn.kv.tile[wave][lane * 8u], qh_out, 16u);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            __builtin_memcpy(&s.u.attn.kv.tile[wave + 8u][lane * 8u], &z4, 16u);
        }
        if (lane < 16u) {
            s.u.attn.p_tile[wave + 8u][lane] = static_cast<_Float16>(0.0f);
        }
    }
    if constexpr (kLowVgpr) {
        __syncthreads();
    } else {
        lds_barrier();
    }

    f16x8_t q_frag[2];
    if constexpr (!kLowVgpr) {
#pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t d_base = (wave * 2u + ks) * 16u;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                q_frag[ks][e] = s.u.attn.kv.tile[lo][d_base + hi * 4u + e];
                q_frag[ks][4u + e] = s.u.attn.kv.tile[lo][d_base + hi * 4u + 8u + e];
            }
        }
    }
    if (tid < 8u) {
        s.u.attn.m_run[tid] = -1e30f;
        s.u.attn.l_run[tid] = 0.0f;
    }
    if constexpr (kLowVgpr) {
        if (hi == 0u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                float* dst = attn_partials +
                    (static_cast<size_t>(cta) * 8u + e) * kRotG4PartialFloats;
                dst[2u + wave * 32u + lo] = 0.0f;
                dst[2u + wave * 32u + 16u + lo] = 0.0f;
            }
        }
    }
    lds_barrier();

    f32x8_t o_acc[2]{};

    const uint32_t total_slots = uniform_u32((sb_end - sb_begin) * args.qsa_compress_ratio);
    const uint32_t rot_f16_lut = (lane < 16u)
        ? static_cast<uint32_t>(rot::kG4F16[lane])
        : static_cast<uint32_t>(rot::kM4OddF16[lane - 16u]);
    constexpr float kLog2E = 1.44269504088896340736f;
    constexpr float kLn2 = 0.69314718055994530942f;
    const float scale_log2e = attn_scale * kLog2E;

#pragma clang loop unroll(disable)
    for (uint32_t slot0 = 0u; slot0 < total_slots; slot0 += 16u) {
        if (tid < 16u) {
            const uint32_t ratio = args.qsa_compress_ratio;
            const bool ratio4 = (ratio == 4u);
            const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
            uint8_t flags = 0u;
            const uint8_t* kp = nullptr;
            const uint8_t* vp = nullptr;
            const uint32_t s_idx = slot0 + tid;
            if (s_idx < total_slots) {
                const uint32_t sb = sb_begin + (ratio4 ? (s_idx >> 2u) : (s_idx / ratio));
                const uint32_t c = ratio4 ? (s_idx & 3u) : (s_idx % ratio);
                const uint32_t root_pos = args.positions != nullptr ? args.positions[0] : 0u;
                const uint32_t blk = all_vis
                    ? (kTreeM13
                           ? tree_m13_all_vis_blk(
                                 root_pos, m, ratio, args.qsa_max_blocks, visible_blocks, sb)
                           : ((sb < visible_blocks) ? sb : complete))
                    : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                const uint32_t kpos = blk * ratio + c;
                bool skip_tree_sib = false;
                if constexpr (kTreeM13) {
                    skip_tree_sib = !tree_m13_kpos_visible(root_pos, m, kpos);
                } else if constexpr (kTreeLeaf) {
                    skip_tree_sib =
                        (args.tree_branch_leaf != 0u && args.rows >= 3u &&
                         m + 1u == args.rows && kpos + 2u == visible_tok);
                }
                if (kpos < visible_tok && !skip_tree_sib) {
                    const bool has_far_lru =
                        (args.far_lru.num_sets != 0u) && (args.k_rotg4_host_pool != nullptr);
                    const int32_t lru_slot = has_far_lru
                        ? args.far_lru.slot_map[b * (kQwen4_35bIdxTopK + 1u) + sb] : -1;
                    if (lru_slot >= 0) {
                        const uint64_t cslot =
                            static_cast<uint64_t>(ld.state_index) * args.far_lru.slots_per_layer +
                            static_cast<uint32_t>(lru_slot);
                        const uint64_t k_off =
                            (static_cast<uint64_t>(c) * args.rotg4_kv_heads + kv_head) * k_slot_bytes;
                        const uint64_t v_off =
                            (static_cast<uint64_t>(c) * args.rotg4_kv_heads + kv_head) * 136u;
                        kp = args.far_lru.k_cache + cslot * args.far_lru.k_blk_bytes + k_off;
                        vp = args.far_lru.v_cache + cslot * args.far_lru.v_blk_bytes + v_off;
                        flags = 1u;
                    } else {
                        const uint32_t pt = args.rotg4_page_tokens;
                        const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                        const uint32_t pg_idx = pt_pow2 ? (kpos >> (__ffs(pt) - 1u)) : (kpos / pt);
                        const uint32_t tok_in_pg = pt_pow2 ? (kpos & (pt - 1u)) : (kpos % pt);
                        const uint32_t* bt = args.table.block_tables +
                            static_cast<size_t>(slot) * args.table.block_table_stride;
                        const uint32_t phys = pg_idx < args.table.block_table_stride
                            ? bt[pg_idx] : args.rotg4_num_pages;
                        if (phys < args.rotg4_num_pages) {
                            const bool has_sink_pools =
                                (args.rotg4_format.sink_tokens > 0u) &&
                                (args.rotg4_page_sink_ids != nullptr) && (args.rotg4_sink_slots > 0u) &&
                                (args.k_rotg4_sink_pool != nullptr) && (args.v_rotg4_sink_pool != nullptr);
                            uint32_t sid = 0xFFFFFFFFu;
                            if (has_sink_pools && kpos < args.rotg4_format.sink_tokens &&
                                tok_in_pg < args.rotg4_sink_slot_tokens) {
                                sid = args.rotg4_page_sink_ids[phys];
                            }
                            if (has_sink_pools && sid < args.rotg4_sink_slots) {
                                const uint64_t sink_elems_tok =
                                    static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
                                const uint64_t sink_elems_slot =
                                    static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
                                const uint64_t soff =
                                    static_cast<uint64_t>(ld.state_index) * args.rotg4_sink_slots * sink_elems_slot +
                                    static_cast<uint64_t>(sid) * sink_elems_slot +
                                    static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
                                    static_cast<uint64_t>(kv_head) * 256u;
                                kp = reinterpret_cast<const uint8_t*>(args.k_rotg4_sink_pool + soff);
                                vp = reinterpret_cast<const uint8_t*>(args.v_rotg4_sink_pool + soff);
                                flags = 2u;
                            } else {
                                bool is_host = false;
                                const uint64_t gvec = rotg4_tiered_gvec(
                                    args, ld.state_index, phys, pt, tok_in_pg, kv_head, is_host);
                                kp = (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) +
                                     gvec * k_slot_bytes;
                                vp = (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) +
                                     gvec * 136u;
                                flags = 1u;
                            }
                        }
                    }
                }
            }
            s.u.attn.k_ptrs[tid] = kp;
            s.u.attn.v_ptrs[tid] = vp;
            s.u.attn.tok_flags[tid] = flags;
        }
        lds_barrier();

#pragma clang loop unroll(disable)
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t t = wave + it * 8u;
            const uint32_t flags = uniform_u32(static_cast<uint32_t>(s.u.attn.tok_flags[t]));
            uint32_t* const dst_u32 = reinterpret_cast<uint32_t*>(&s.u.attn.kv.tile[t][lane * 8u]);
            if (flags == 2u) {
                uint32_t kh_out[4];
                __builtin_memcpy(kh_out, s.u.attn.k_ptrs[t] + lane * 16u, 16u);
                dst_u32[0] = kh_out[0]; dst_u32[1] = kh_out[1];
                dst_u32[2] = kh_out[2]; dst_u32[3] = kh_out[3];
                if (lane == 0u) {
                    s.u.attn.k_svec[t] = 1.0f;
                    s.u.attn.v_svec[t] = 1.0f;
                }
            } else if (flags == 1u) {
                const bool is_k5 = uniform_bool(args.rotg4_format.k_bits == 5u);
                const uint32_t k_slot_bytes = is_k5 ? 168u : 136u;
                const uint32_t g = lane >> 2u;
                const uint8_t* ks = s.u.attn.k_ptrs[t];
                const uint64_t khdr = rot::load_rotg4_hdr(ks, k_slot_bytes);
                const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
                if (lane == 0u) {
                    s.u.attn.k_svec[t] = rot::unpack_rotg4_eff_svec(khdr);
                    const uint64_t vhdr = rot::load_rotg4_hdr(s.u.attn.v_ptrs[t], 136u);
                    s.u.attn.v_svec[t] = __half2float(
                        __ushort_as_half(static_cast<uint16_t>(vhdr & 0x7FFFull)));
                }
                const __half2 krg2 = __half2half2(
                    rot::make_rg_scale_f16(rot::unpack_rotg4_rg(khdr, g), kmode));
                const uint32_t kw4 = reinterpret_cast<const uint32_t*>(ks)[lane];
                if (is_k5) {
                    const uint32_t g5_lut = static_cast<uint32_t>(rot::kG5F16[lane]);
                    const uint32_t mw = reinterpret_cast<const uint32_t*>(ks + 128u)[g];
                    const uint32_t m8 = (mw >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t j0 = j * 2u;
                        const uint32_t j1 = j0 + 1u;
                        const uint32_t c0 = ((kw4 >> (j0 * 4u)) & 0xFu) | (((m8 >> j0) & 1u) << 4u);
                        const uint32_t c1 = ((kw4 >> (j1 * 4u)) & 0xFu) | (((m8 >> j1) & 1u) << 4u);
                        const uint16_t h0 = static_cast<uint16_t>(__shfl(g5_lut, static_cast<int>(c0), 32));
                        const uint16_t h1 = static_cast<uint16_t>(__shfl(g5_lut, static_cast<int>(c1), 32));
                        const __half2 prod = __hmul2(
                            __halves2half2(__ushort_as_half(h0), __ushort_as_half(h1)), krg2);
                        uint32_t packed;
                        __builtin_memcpy(&packed, &prod, sizeof(uint32_t));
                        dst_u32[j] = packed;
                    }
                } else {
                    const uint32_t lbase = kmode << 4u;
#pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t c0 = lbase | ((kw4 >> (j * 8u)) & 0xFu);
                        const uint32_t c1 = lbase | ((kw4 >> (j * 8u + 4u)) & 0xFu);
                        const uint16_t h0 = static_cast<uint16_t>(
                            __shfl(rot_f16_lut, static_cast<int>(c0), 32));
                        const uint16_t h1 = static_cast<uint16_t>(
                            __shfl(rot_f16_lut, static_cast<int>(c1), 32));
                        const __half2 prod = __hmul2(
                            __halves2half2(__ushort_as_half(h0), __ushort_as_half(h1)), krg2);
                        uint32_t packed;
                        __builtin_memcpy(&packed, &prod, sizeof(uint32_t));
                        dst_u32[j] = packed;
                    }
                }
            } else {
                dst_u32[0] = 0u; dst_u32[1] = 0u; dst_u32[2] = 0u; dst_u32[3] = 0u;
                if (lane == 0u) {
                    s.u.attn.k_svec[t] = 0.0f;
                    s.u.attn.v_svec[t] = 0.0f;
                }
            }
        }
        lds_barrier();

        f32x8_t s_acc{};
        if constexpr (kLowVgpr) {
            const _Float16* const q_l1 =
                reinterpret_cast<const _Float16*>(
                    attn_partials + kQsaPartialFloats) +
                static_cast<size_t>(cta) * 8u * 256u;
#pragma clang loop unroll(disable)
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t d_base = (wave * 2u + ks) * 16u;
                f16x8_t qf{};
                if (lo < 8u) {
                    const _Float16* qp = q_l1 + lo * 256u + d_base + hi * 4u;
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        qf[e] = qp[e];
                        qf[4u + e] = qp[8u + e];
                    }
                }
                f16x8_t kf;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    kf[e] = s.u.attn.kv.tile[lo][d_base + hi * 4u + e];
                    kf[4u + e] = s.u.attn.kv.tile[lo][d_base + hi * 4u + 8u + e];
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(qf, kf, s_acc);
            }
        } else {
#pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t d_base = (wave * 2u + ks) * 16u;
                f16x8_t kf;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    kf[e] = s.u.attn.kv.tile[lo][d_base + hi * 4u + e];
                    kf[4u + e] = s.u.attn.kv.tile[lo][d_base + hi * 4u + 8u + e];
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(q_frag[ks], kf, s_acc);
            }
        }
        lds_barrier();

        if (hi == 0u) {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                s.u.attn.kv.scores_w[wave][e][lo] = s_acc[e];
            }
        }
        lds_barrier();

        if (wave == 0u && hi == 0u) {
            const bool tok_ok = (s.u.attn.tok_flags[lo] != 0u);
            const float kscale = scale_log2e * s.u.attn.k_svec[lo];
            const float vscale = s.u.attn.v_svec[lo];
#pragma clang loop unroll(disable)
            for (uint32_t e = 0u; e < 8u; ++e) {
                const float sc_raw =
                    s.u.attn.kv.scores_w[0][e][lo] + s.u.attn.kv.scores_w[1][e][lo] +
                    s.u.attn.kv.scores_w[2][e][lo] + s.u.attn.kv.scores_w[3][e][lo] +
                    s.u.attn.kv.scores_w[4][e][lo] + s.u.attn.kv.scores_w[5][e][lo] +
                    s.u.attn.kv.scores_w[6][e][lo] + s.u.attn.kv.scores_w[7][e][lo];
                const float scaled = sc_raw * kscale;
                const bool valid = tok_ok && isfinite(scaled) && scaled > -1e29f;
                const float sc = valid ? scaled : -1e30f;

                float m_tile = sc;
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 1, 32));
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 2, 32));
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 4, 32));
                m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 8, 32));

                const float m_prev = s.u.attn.m_run[e];
                const float m_new = fmaxf(m_prev, m_tile);
                const float alpha = (m_prev > -1e29f)
                    ? ((m_tile > -1e29f) ? __builtin_amdgcn_exp2f(m_prev - m_new) : 1.0f)
                    : 0.0f;
                const float p = valid ? __builtin_amdgcn_exp2f(sc - m_new) : 0.0f;

                float l_tile = p;
                l_tile += __shfl_xor(l_tile, 1, 32);
                l_tile += __shfl_xor(l_tile, 2, 32);
                l_tile += __shfl_xor(l_tile, 4, 32);
                l_tile += __shfl_xor(l_tile, 8, 32);

                if (lo == 0u) {
                    s.u.attn.m_run[e] = m_new;
                    s.u.attn.l_run[e] = s.u.attn.l_run[e] * alpha + l_tile;
                    s.u.attn.alpha[e] = alpha;
                }
                s.u.attn.p_tile[e][lo] = static_cast<_Float16>(p * vscale);
            }
        }
        lds_barrier();

        if constexpr (!kLowVgpr) {
            if (hi == 0u) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const float alpha = s.u.attn.alpha[e];
                    o_acc[0][e] *= alpha;
                    o_acc[1][e] *= alpha;
                }
            }
        }

#pragma clang loop unroll(disable)
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t t = wave + it * 8u;
            const uint32_t flags = uniform_u32(static_cast<uint32_t>(s.u.attn.tok_flags[t]));
            uint32_t* const dst_u32 = reinterpret_cast<uint32_t*>(&s.u.attn.kv.tile[t][lane * 8u]);
            if (flags == 2u) {
                uint32_t vh_out[4];
                __builtin_memcpy(vh_out, s.u.attn.v_ptrs[t] + lane * 16u, 16u);
                dst_u32[0] = vh_out[0]; dst_u32[1] = vh_out[1];
                dst_u32[2] = vh_out[2]; dst_u32[3] = vh_out[3];
            } else if (flags == 1u) {
                const uint32_t g = lane >> 2u;
                const uint8_t* vs = s.u.attn.v_ptrs[t];
                const uint64_t vhdr = rot::load_rotg4_hdr(vs, 136u);
                const uint32_t vmode = rot::unpack_rotg4_mode(vhdr);
                const uint32_t vrgu = rot::unpack_rotg4_rg(vhdr, g);
                const float vrg_f = (vmode != 0u)
                    ? (static_cast<float>(vrgu) * (rot::kInv63 * rot::kInv55))
                    : (static_cast<float>(vrgu) * rot::kInv63);
                const __half2 vrg2 = __half2half2(__float2half(vrg_f));
                const uint32_t vw4 = reinterpret_cast<const uint32_t*>(vs)[lane];
                const uint32_t lbase = vmode << 4u;
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t c0 = lbase | ((vw4 >> (j * 8u)) & 0xFu);
                    const uint32_t c1 = lbase | ((vw4 >> (j * 8u + 4u)) & 0xFu);
                    const uint16_t h0 = static_cast<uint16_t>(
                        __shfl(rot_f16_lut, static_cast<int>(c0), 32));
                    const uint16_t h1 = static_cast<uint16_t>(
                        __shfl(rot_f16_lut, static_cast<int>(c1), 32));
                    const __half2 prod = __hmul2(
                        __halves2half2(__ushort_as_half(h0), __ushort_as_half(h1)), vrg2);
                    uint32_t packed;
                    __builtin_memcpy(&packed, &prod, sizeof(uint32_t));
                    dst_u32[j] = packed;
                }
            } else {
                dst_u32[0] = 0u; dst_u32[1] = 0u; dst_u32[2] = 0u; dst_u32[3] = 0u;
            }
        }
        lds_barrier();

        f16x8_t pf;
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            pf[e] = s.u.attn.p_tile[lo][hi * 4u + e];
            pf[4u + e] = s.u.attn.p_tile[lo][hi * 4u + 8u + e];
        }
        if constexpr (kLowVgpr) {
#pragma clang loop unroll(disable)
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                const uint32_t d_base = (wave * 2u + ns) * 16u;
                f32x8_t o_ns{};
                if (hi == 0u) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        const float* src = attn_partials +
                            (static_cast<size_t>(cta) * 8u + e) * kRotG4PartialFloats;
                        o_ns[e] = src[2u + d_base + lo] * s.u.attn.alpha[e];
                    }
                }
                f16x8_t vf;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    vf[e] = s.u.attn.kv.tile[hi * 4u + e][d_base + lo];
                    vf[4u + e] = s.u.attn.kv.tile[hi * 4u + 8u + e][d_base + lo];
                }
                o_ns = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, o_ns);
                if (hi == 0u) {
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        float* dst = attn_partials +
                            (static_cast<size_t>(cta) * 8u + e) * kRotG4PartialFloats;
                        dst[2u + d_base + lo] = o_ns[e];
                    }
                }
            }
        } else {
#pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                const uint32_t d_base = (wave * 2u + ns) * 16u;
                f16x8_t vf;
#pragma unroll
                for (uint32_t e = 0u; e < 4u; ++e) {
                    vf[e] = s.u.attn.kv.tile[hi * 4u + e][d_base + lo];
                    vf[4u + e] = s.u.attn.kv.tile[hi * 4u + 8u + e][d_base + lo];
                }
                o_acc[ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, o_acc[ns]);
            }
        }
    }

    if constexpr (kLowVgpr) {
        if (tid < 8u) {
            float* dst = attn_partials +
                (static_cast<size_t>(cta) * 8u + tid) * kRotG4PartialFloats;
            const float mv = s.u.attn.m_run[tid];
            dst[0] = (mv > -1e29f) ? (mv * kLn2) : -1e30f;
            dst[1] = s.u.attn.l_run[tid];
        }
    } else if (hi == 0u) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            float* dst = attn_partials +
                (static_cast<size_t>(cta) * 8u + e) * kRotG4PartialFloats;
            const float mv = s.u.attn.m_run[e];
            const float lv = s.u.attn.l_run[e];
            if (wave == 0u && lo == 0u) {
                dst[0] = (mv > -1e29f) ? (mv * kLn2) : -1e30f;
                dst[1] = lv;
            }
            if (lv > 0.0f) {
                dst[2u + wave * 32u + lo] = o_acc[0][e];
                dst[2u + wave * 32u + 16u + lo] = o_acc[1][e];
            }
        }
    }
}

template <typename SharedT>
__device__ __forceinline__ void rotg4_far_lru_run_ar(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t state_index,
    uint32_t slot,
    uint32_t visible_tok,
    uint32_t sel_cnt,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    SharedT& s,
    uint32_t cta,
    uint32_t tid) {
    const auto& lru = args.far_lru;
    const uint32_t pt = args.rotg4_page_tokens;
    const uint32_t vram_pages =
        args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
    const bool valid_geom = (pt >= 4u) && ((pt & 3u) == 0u) &&
        (args.qsa_compress_ratio == 4u) && (state_index < lru.num_layers);
    const uint32_t bpg = pt >> 2u;
    const uint32_t* const bt = args.table.block_tables +
        static_cast<size_t>(slot) * args.table.block_table_stride;

    if (cta == 0u && tid == 0u) {
        lru.miss_count[0] = 0u;
        if (state_index < lru.num_layers) {
            lru.layer_tick[state_index] = lru.layer_tick[state_index] + 1u;
        }
    }
    for (uint32_t idx = cta * kThreads + tid; idx < sel_cnt; idx += active_grid() * kThreads) {
        lru.slot_map[idx] = -1;
        uint16_t set_out = 0xFFFFu;
        if (valid_geom) {
            const uint32_t blk = ctrl->qsa_sel_blocks[idx];
            const uint32_t tok0 = blk * 4u;
            if (tok0 + 8u <= visible_tok && tok0 >= args.rotg4_format.sink_tokens) {
                const uint32_t pg_idx = tok0 / pt;
                if (pg_idx < args.table.block_table_stride) {
                    const uint32_t phys = bt[pg_idx];
                    if (phys >= vram_pages && phys < args.rotg4_num_pages) {
                        const uint32_t local_pg = phys - vram_pages;
                        if (local_pg < args.rotg4_host_num_pages) {
                            const uint32_t sub_blk = (tok0 % pt) >> 2u;
                            const uint32_t phys_blk =
                                detail::rotg4_far_lru_phys_blk(local_pg, sub_blk, bpg);
                            const uint32_t ep = args.rotg4_host_page_epoch != nullptr
                                ? args.rotg4_host_page_epoch[local_pg]
                                : 1u;
                            const uint64_t tag =
                                (static_cast<uint64_t>(ep) << 32u) | static_cast<uint64_t>(phys_blk);
                            const uint32_t set =
                                detail::rotg4_far_lru_hash(phys_blk) & (lru.num_sets - 1u);
                            lru.lookup_tag[idx] = tag;
                            set_out = static_cast<uint16_t>(set);
                        }
                    }
                }
            }
        }
        lru.lookup_set[idx] = set_out;
    }
    grid_barrier(ctrl, next_epoch, tid);

    detail::rotg4_far_lru_step_a2(
        lru, state_index, sel_cnt, cta, active_grid(), tid,
        s.u.sel.hist, reinterpret_cast<uint32_t*>(s.red));
    grid_barrier(ctrl, next_epoch, tid);

    const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
    detail::rotg4_far_lru_step_b(
        lru, args.k_rotg4_host_pool, args.v_rotg4_host_pool,
        args.rotg4_host_num_pages, pt, args.rotg4_kv_heads, k_slot_bytes,
        state_index, cta, active_grid(), tid);
    grid_barrier(ctrl, next_epoch, tid);
}

template <KVCacheDType kKvDType, bool kSpecCapture, uint32_t kTpSize, typename SharedT>
__device__ __forceinline__ void run_qsa_core_impl(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    SharedT& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot,
    uint32_t pos,
    bf16_t* qproj,
    bf16_t* k_raw,
    bf16_t* v_raw,
    bf16_t* idx_qk,
    bf16_t* idx_q,
    bf16_t* q_rot,
    bf16_t* k_rot,
    bf16_t* attn_gated,
    float* attn_partials,
    uint32_t* q_codes_dst,
    float* q_scales_dst,
    const float* rope_cos,
    const float* rope_sin,
    uint32_t spec_row) {

    if (tid == 0u) s.tile = 0u;
    lds_barrier();

    const uint32_t qsa_q_heads = args.qsa_num_heads;
    const uint32_t qsa_kv_heads = args.qsa_kv_heads;
    if (cta < qsa_q_heads + qsa_kv_heads) {
        const bool is_k = (cta >= qsa_q_heads);
        const uint32_t head = is_k ? (cta - qsa_q_heads) : cta;
        const bf16_t* src = is_k ? (k_raw + head * 256u) : (qproj + head * 512u);
        const bf16_t* nw = static_cast<const bf16_t*>(
            args.params[is_k ? ld.p_attn1 : ld.p_attn0].device_ptr);
        bf16_t* dst = (is_k ? k_rot : q_rot) + head * 256u;
        const float x = bf16_ptr(src + tid);
        const float sum_sq = block_reduce_sum_256(x * x, s, tid);
        const float inv = rsqrtf(sum_sq / 256.0f + args.eps);
        const float normed = (x * inv) * (1.0f + bf16_ptr(nw + tid));
        s.red[tid] = normed;
        lds_barrier();
        float y = normed;
        if (tid < 64u) {
            const uint32_t pi = tid < 32u ? tid : (tid - 32u);
            const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
            const float c = rope_cos[pi];
            const float sn = rope_sin[pi];
            y = tid < 32u ? __fmaf_rn(normed, c, -__fmul_rn(s.red[partner], sn))
                          : __fmaf_rn(normed, c, __fmul_rn(s.red[partner], sn));
        }
        dst[tid] = to_bf16(y);
    }

    if (cta >= 18u && cta < 22u) {
        const uint32_t ih = cta - 18u;
        const bf16_t* src = idx_qk + ih * 128u;
        const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr);
        const float x = tid < 128u ? bf16_ptr(src + tid) : 0.0f;
        const float sum_sq = block_reduce_sum_256(x * x, s, tid);
        const float inv = rsqrtf(sum_sq / 128.0f + args.eps);
        const float normed = tid < 128u
            ? __bfloat162float(__float2bfloat16((x * inv) * (1.0f + bf16_ptr(nw + tid))))
            : 0.0f;
        if (tid < 128u) s.red[tid] = normed;
        lds_barrier();
        if (tid < 128u) {
            float y = normed;
            if (tid < 64u) {
                const uint32_t j = tid & 31u;
                const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                    ? static_cast<float>(args.rope_inv_freq[j])
                    : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                const float angle = static_cast<float>(pos) * frequency;
                const float c = cosf(angle);
                const float fsn = sinf(angle);
                y = tid < 32u ? (normed * c - s.red[tid + 32u] * fsn)
                              : (normed * c + s.red[tid - 32u] * fsn);
            }
            idx_q[ih * 128u + tid] = to_bf16(y);
        }
    } else if (cta == 22u && slot < args.qsa_state.max_sequences) {
        bf16_t* partial = args.qsa_state.partial_base +
            static_cast<uint64_t>(slot) * args.qsa_state.partial_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.partial_layer_stride;
        uint32_t* pool_cnt_p = args.qsa_state.pool_count_base +
            static_cast<uint64_t>(slot) * args.qsa_state.count_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
        uint32_t* part_cnt_p = args.qsa_state.partial_count_base +
            static_cast<uint64_t>(slot) * args.qsa_state.count_slot_stride +
            static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
        uint32_t part_cnt = *part_cnt_p;
        uint32_t pool_cnt = *pool_cnt_p;
        if constexpr (kSpecCapture) {
            if (spec_row < args.qsa_history_rows && args.qsa_partial_history != nullptr) {
                bf16_t* hp = args.qsa_partial_history +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_history_partial_state_stride +
                    static_cast<uint64_t>(spec_row) * args.qsa_compress_ratio * 128u;
                if (tid < 128u) {
                    for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i) {
                        hp[static_cast<uint64_t>(i) * 128u + tid] =
                            partial[static_cast<uint64_t>(i) * 128u + tid];
                    }
                }
            }
            if (spec_row < args.qsa_history_rows && tid == 0u && args.qsa_count_history != nullptr) {
                uint32_t* hcp = args.qsa_count_history +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_history_count_state_stride +
                    static_cast<uint64_t>(spec_row) * 2u;
                hcp[0] = pool_cnt;
                hcp[1] = part_cnt;
            }
        }
        const bf16_t* k_in = idx_qk + 512u;
        if (tid < 128u) partial[static_cast<uint64_t>(part_cnt) * 128u + tid] = k_in[tid];
        ++part_cnt;
        __syncthreads();
        if (part_cnt == args.qsa_compress_ratio) {
            float mean = 0.0f;
            if (tid < 128u) {
                for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i)
                    mean += bf16_ptr(partial + static_cast<uint64_t>(i) * 128u + tid);
                mean /= static_cast<float>(args.qsa_compress_ratio);
            }
            const float sq = block_reduce_sum_256(mean * mean, s, tid);
            const float inv = detail::qsa::qsa_pooled_key_inv_rms(
                sq, kQwen4_35bIdxHeadDim, kQsaKeyCacheEps);
            const bf16_t* kw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
            const float k_normed = tid < 128u
                ? detail::qsa::qsa_pooled_key_norm_elem(mean, inv, kw, tid)
                : 0.0f;
            if (tid < 128u) s.u.rope.pooled_norm[tid] = k_normed;
            lds_barrier();
            if (pool_cnt < args.qsa_max_blocks) {
                float val = 0.0f;
                if (tid < 128u) {
                    if (tid < 64u) {
                        const uint32_t start = pos >= args.qsa_compress_ratio - 1u
                            ? pos - (args.qsa_compress_ratio - 1u) : 0u;
                        const uint32_t j = tid & 31u;
                        const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                            ? static_cast<float>(args.rope_inv_freq[j])
                            : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                        const float angle = static_cast<float>(start) * frequency;
                        const float c = cosf(angle);
                        const float fsn = sinf(angle);
                        val = tid < 32u
                            ? (s.u.rope.pooled_norm[tid] * c - s.u.rope.pooled_norm[tid + 32u] * fsn)
                            : (s.u.rope.pooled_norm[tid] * c + s.u.rope.pooled_norm[tid - 32u] * fsn);
                    } else {
                        val = k_normed;
                    }
                }
                qsa_mk_store_pooled_block(args.qsa_state, slot, ld.state_index, pool_cnt, val, s, tid);
                ++pool_cnt;
                qsa_mk_update_coarse_block(args.qsa_state, slot, ld.state_index, pool_cnt, tid);
            }
            part_cnt = 0u;
        }
        if (tid == 0u) {
            *part_cnt_p = part_cnt;
            *pool_cnt_p = pool_cnt;
        }
    } else if constexpr (kKvDType == KVCacheDType::BF16) {
        if (cta == 23u && slot < args.table.max_sequences) {
            const uint32_t page_tokens = args.kv_bf16.page_tokens;
            const uint32_t pg_idx = pos / page_tokens;
            const uint32_t phys = pg_idx < args.table.block_table_stride
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                : args.kv_bf16.num_pages;
            if (phys < args.kv_bf16.num_pages) {
                const size_t tok_off = static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                    static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                    static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token;
                args.kv_bf16.v_pool[tok_off + tid] = v_raw[tid];
                if constexpr (kTpSize == 1u) {
                    args.kv_bf16.v_pool[tok_off + 256u + tid] = v_raw[256u + tid];
                }
            }
        }
    }
    grid_barrier(ctrl, next_epoch, tid);

    if (cta < qsa_kv_heads && slot < args.table.max_sequences) {
        const uint32_t kv_head = cta;
        if constexpr (kKvDType == KVCacheDType::BF16) {
            const uint32_t page_tokens = args.kv_bf16.page_tokens;
            const uint32_t pg_idx = pos / page_tokens;
            const uint32_t phys = pg_idx < args.table.block_table_stride
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                : args.kv_bf16.num_pages;
            if (phys < args.kv_bf16.num_pages) {
                const size_t tok_off =
                    static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                    static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                    static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token +
                    kv_head * 256u;
                args.kv_bf16.k_pool[tok_off + tid] = k_rot[kv_head * 256u + tid];
            }
        } else {
            const uint32_t page_tokens = args.rotg4_page_tokens;
            const uint32_t logical = pos / page_tokens;
            const uint32_t tok_in_pg = pos % page_tokens;
            const uint32_t phys = (logical < args.table.block_table_stride)
                ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + logical]
                : args.rotg4_num_pages;
            if (phys < args.rotg4_num_pages) {
                const uint32_t warp = tid >> 5u;
                const uint32_t lane = tid & 31u;
                const uint32_t vram_pages =
                    args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
                uint32_t sid = 0xFFFFFFFFu;
                if (args.rotg4_format.sink_tokens > 0u &&
                    pos < args.rotg4_format.sink_tokens &&
                    args.rotg4_page_sink_ids != nullptr && args.rotg4_sink_slots > 0u &&
                    tok_in_pg < args.rotg4_sink_slot_tokens) {
                    sid = args.rotg4_page_sink_ids[phys];
                }
                if (warp < 2u) {
                    const bool is_k = (warp == 0u);
                    float x[8];
                    const bf16_t* src = (is_k ? k_rot : v_raw) + kv_head * 256u + lane * 8u;
                    const uint32_t salt = is_k ? rot::kSaltKQ : rot::kSaltVO;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        x[j] = fminf(65504.0f, fmaxf(-65504.0f, bf16_ptr(src + j))) *
                            rot::sign_of((lane + s.tile) * 8u + j, salt);
                    rot::wht32_warp(x, lane);
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j)
                        x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
                    if (sid < args.rotg4_sink_slots && args.k_rotg4_sink_pool_mut != nullptr &&
                        args.v_rotg4_sink_pool_mut != nullptr) {
                        const uint64_t soff =
                            (static_cast<uint64_t>(ld.state_index) * args.rotg4_sink_slots + sid) *
                                args.rotg4_sink_slot_tokens * args.rotg4_kv_heads * 256u +
                            (static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head) * 256u +
                            lane * 8u;
                        uint16_t* dst = (is_k ? args.k_rotg4_sink_pool_mut : args.v_rotg4_sink_pool_mut) + soff;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            dst[j] = __half_as_ushort(__float2half(x[j]));
                    } else {
                        bool is_host = false;
                        const uint64_t global_vec = rotg4_tiered_gvec(
                            args, ld.state_index, phys, page_tokens, tok_in_pg, kv_head, is_host);
                        if (is_host && is_k && lane == 0u && kv_head == 0u) {
                            detail::rotg4_far_lru_invalidate_host_blk<GlobalPtr<uint64_t>>(
                                args.far_lru, ld.state_index, phys - vram_pages, tok_in_pg, page_tokens);
                        }
                        const uint32_t k_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                        uint8_t* k_mut = is_host ? args.k_rotg4_host_pool_mut : args.k_rotg4_pool_mut;
                        uint8_t* v_mut = is_host ? args.v_rotg4_host_pool_mut : args.v_rotg4_pool_mut;
                        uint8_t* slot_ptr = is_k
                            ? (k_mut + global_vec * k_bytes)
                            : (v_mut + global_vec * 136u);
                        const uint32_t bits = is_k ? args.rotg4_format.k_bits : 4u;
                        const uint32_t g = lane >> 2u;
                        float sq = 0.0f, amax = 0.0f;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j) {
                            sq += x[j] * x[j];
                            amax = fmaxf(amax, fabsf(x[j]));
                        }
                        const float rms_g = sqrtf(rot::sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
                        const float amax_g = rot::sub4_max(amax);
                        constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};
                        uint32_t p4 = 0u, m8 = 0u;
                        uint32_t final_rg = 0u, final_mode = 0u;
                        uint16_t final_h16 = 0u;
                        if (bits == 5u) {
                            float best_s = 0.0f, best_score = -1.0f;
                            if (amax_g > 0.0f) {
                                for (int ci = 0; ci < 4; ++ci) {
                                    const float s0 = kGaussCands[ci] * rms_g;
                                    const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                    float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        const uint32_t code = rot::nearest_g5(x[j] * inv_s);
                                        const float qv = rot::kG5F32[code];
                                        xc += x[j] * qv;
                                        cc += qv * qv;
                                    }
                                    xc = rot::sub4_sum(xc);
                                    cc = rot::sub4_sum(cc);
                                    const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                    const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                    if (sc_val > best_score) { best_score = sc_val; best_s = s1; }
                                }
                            }
                            const float sv = rot::groups_max(best_s);
                            const __half hv = __float2half(fminf(sv, 65504.0f));
                            const float svq = __half2float(hv);
                            if (svq > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (best_s / svq)));
                                final_rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float inv_sq = 1.0f / fmaxf(svq * (static_cast<float>(final_rg) * rot::kInv63), 1e-12f);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_g5(x[j] * inv_sq);
                                p4 |= (c & 0xFu) << (j * 4u);
                                m8 |= ((c >> 4u) & 1u) << j;
                            }
                            final_h16 = static_cast<uint16_t>(__half_as_ushort(hv) & 0x7FFFu);
                        } else {
                            float best_s0 = 0.0f, best_score0 = -1.0f;
                            if (amax_g > 0.0f) {
                                for (int ci = 0; ci < 4; ++ci) {
                                    const float s0 = kGaussCands[ci] * rms_g;
                                    const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                    float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                    for (uint32_t j = 0u; j < 8u; ++j) {
                                        const uint32_t code = rot::nearest_g4(x[j] * inv_s);
                                        const float qv = rot::kG4F32[code];
                                        xc += x[j] * qv;
                                        cc += qv * qv;
                                    }
                                    xc = rot::sub4_sum(xc);
                                    cc = rot::sub4_sum(cc);
                                    const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                    const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                    if (sc_val > best_score0) { best_score0 = sc_val; best_s0 = s1; }
                                }
                            }
                            const float sv0 = rot::groups_max(best_s0);
                            const __half hv0 = __float2half(fminf(sv0, 65504.0f));
                            const float sv0q = __half2float(hv0);
                            uint32_t rg0 = 0u;
                            if (sv0q > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (best_s0 / sv0q)));
                                rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float sq0 = sv0q * (static_cast<float>(rg0) * rot::kInv63);
                            const float inv0 = 1.0f / fmaxf(sq0, 1e-12f);
                            float err0 = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_g4(x[j] * inv0);
                                const float d = x[j] - rot::kG4F32[c] * sq0;
                                err0 += d * d;
                            }
                            err0 = rot::groups_sum(rot::sub4_sum(err0));

                            const float s1 = amax_g / rot::kMidRiseMaxF32;
                            const float sv1 = rot::groups_max(s1);
                            const __half hv1 = __float2half(fminf(sv1, 65504.0f));
                            const float sv1q = __half2float(hv1);
                            uint32_t rg1 = 0u;
                            if (sv1q > 0.0f) {
                                const int r = static_cast<int>(lrintf(63.0f * (s1 / sv1q)));
                                rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                            }
                            const float step1 = (sv1q * (static_cast<float>(rg1) * rot::kInv63)) * rot::kInv55;
                            const float inv1 = 1.0f / fmaxf(step1, 1e-12f);
                            float err1 = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = rot::nearest_m4(x[j] * inv1);
                                const float d = x[j] - (2.0f * static_cast<float>(c) - 15.0f) * step1;
                                err1 += d * d;
                            }
                            err1 = rot::groups_sum(rot::sub4_sum(err1));
                            const bool use_mr = (err1 < err0);
                            final_mode = use_mr ? 1u : 0u;
                            final_rg = use_mr ? rg1 : rg0;
                            final_h16 = static_cast<uint16_t>(__half_as_ushort(use_mr ? hv1 : hv0) & 0x7FFFu);
                            const float fscale = use_mr ? step1 : sq0;
                            const float invf = 1.0f / fmaxf(fscale, 1e-12f);
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                const uint32_t c = use_mr ? rot::nearest_m4(x[j] * invf)
                                                          : rot::nearest_g4(x[j] * invf);
                                p4 |= (c & 0xFu) << (j * 4u);
                            }
                        }
                        reinterpret_cast<uint32_t*>(slot_ptr)[lane] = p4;
                        if (bits == 5u) {
                            const uint32_t sub = lane & 3u;
                            uint32_t mw = m8 << (sub * 8u);
                            mw |= __shfl_xor(mw, 1, 32);
                            mw |= __shfl_xor(mw, 2, 32);
                            if (sub == 0u) reinterpret_cast<uint32_t*>(slot_ptr + 128u)[g] = mw;
                        }
                        const uint64_t rc = ((lane & 3u) == 0u)
                            ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u)) : 0ull;
                        uint32_t rlo = static_cast<uint32_t>(rc), rhi = static_cast<uint32_t>(rc >> 32u);
                        rlo |= __shfl_xor(rlo, 4, 32); rlo |= __shfl_xor(rlo, 8, 32); rlo |= __shfl_xor(rlo, 16, 32);
                        rhi |= __shfl_xor(rhi, 4, 32); rhi |= __shfl_xor(rhi, 8, 32); rhi |= __shfl_xor(rhi, 16, 32);
                        if (lane == 0u) {
                            const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                                (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                                ((static_cast<uint64_t>(rlo) | (static_cast<uint64_t>(rhi) << 32u)) << 16u);
                            rot::store_rotg4_hdr(slot_ptr, bits == 5u ? 168u : 136u, hdr);
                        }
                    }
                }
            }
        }
    }

    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const uint32_t mask_words = (args.qsa_max_blocks + 31u) / 32u;
    uint32_t* mask_u32 = reinterpret_cast<uint32_t*>(args.block_mask);
    if (visible_blocks <= args.qsa_top_k) {
        if (cta == 0u) {
            for (uint32_t b = tid; b < visible_blocks; b += kThreads) {
                ctrl->qsa_sel_blocks[b] = b;
            }
            if (tid == 0u) {
                uint32_t sel_cnt = visible_blocks;
                if (complete < args.qsa_max_blocks && sel_cnt < kQwen4_35bIdxTopK + 1u) {
                    ctrl->qsa_sel_blocks[sel_cnt++] = complete;
                }
                ctrl->qsa_selected_count = sel_cnt;
            }
        } else if (cta == 2u) {
            const uint32_t set_end =
                (complete < args.qsa_max_blocks && visible_blocks < kQwen4_35bIdxTopK + 1u)
                    ? (complete + 1u)
                    : visible_blocks;
            for (uint32_t i = tid; i < mask_words; i += kThreads) {
                const uint32_t base_b = i * 32u;
                uint32_t mval = 0u;
                if (base_b < visible_blocks) {
                    const uint32_t cnt = (visible_blocks - base_b >= 32u) ? 32u : (visible_blocks - base_b);
                    mval = (cnt == 32u) ? 0xFFFFFFFFu : ((1u << cnt) - 1u);
                }
                if (set_end > visible_blocks && complete >= base_b && complete < base_b + 32u) {
                    mval |= (1u << (complete - base_b));
                }
                mask_u32[i] = mval;
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    } else if (args.qsa_two_stage != 0u &&
               args.qsa_state.coarse_base != nullptr &&
               slot < args.qsa_state.max_sequences &&
               visible_blocks >= args.qsa_two_stage_min_blocks &&
               (visible_blocks >> 4u) > args.qsa_coarse_top_m &&
               (visible_blocks >> 4u) <= args.qsa_state.max_coarse_blocks) {
        const uint32_t num_coarse = visible_blocks >> 4u;
        const uint32_t top_m = args.qsa_coarse_top_m < kQwen4_35bIdxTopK
            ? args.qsa_coarse_top_m
            : kQwen4_35bIdxTopK;
        if (cta == 0u && tid == 0u) {
            ctrl->qsa_select_threshold = 0u;
            ctrl->qsa_selected_count = top_m;
        }
        if (cta >= 3u) {
            for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const bf16_t* coarse = args.qsa_state.coarse_base +
                static_cast<uint64_t>(slot) * args.qsa_state.coarse_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.coarse_layer_stride;
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t lane_dim = lane * 4u;
            const float lam = lane_dim < 64u ? args.qsa_coarse_lambda_rope : args.qsa_coarse_lambda_nope;
            const float alpha = 0.5f * (1.0f + lam);
            const float beta = 0.5f * (1.0f - lam);
            const uint32_t scorer_ctas = active_grid() - 3u;
            const uint32_t gw = (cta - 3u) * 8u + warp;
            for (uint32_t cg = gw; cg < num_coarse; cg += scorer_ctas * 8u) {
                const bf16_t* kmax_p = coarse + static_cast<uint64_t>(cg) * 256u + lane_dim;
                const bf16_t* kmin_p = kmax_p + 128u;
                const float kx0 = bf16_ptr(kmax_p + 0u), kx1 = bf16_ptr(kmax_p + 1u);
                const float kx2 = bf16_ptr(kmax_p + 2u), kx3 = bf16_ptr(kmax_p + 3u);
                const float kn0 = bf16_ptr(kmin_p + 0u), kn1 = bf16_ptr(kmin_p + 1u);
                const float kn2 = bf16_ptr(kmin_p + 2u), kn3 = bf16_ptr(kmin_p + 3u);
                float total = 0.0f;
#pragma unroll
                for (uint32_t h = 0u; h < 4u; ++h) {
                    const bf16_t* qp = idx_q + h * 128u + lane_dim;
                    const float q0 = bf16_ptr(qp + 0u), q1 = bf16_ptr(qp + 1u);
                    const float q2 = bf16_ptr(qp + 2u), q3 = bf16_ptr(qp + 3u);
                    float dot = (q0 >= 0.0f ? (alpha * q0 * kx0 + beta * q0 * kn0) : (beta * q0 * kx0 + alpha * q0 * kn0)) +
                                (q1 >= 0.0f ? (alpha * q1 * kx1 + beta * q1 * kn1) : (beta * q1 * kx1 + alpha * q1 * kn1)) +
                                (q2 >= 0.0f ? (alpha * q2 * kx2 + beta * q2 * kn2) : (beta * q2 * kx2 + alpha * q2 * kn2)) +
                                (q3 >= 0.0f ? (alpha * q3 * kx3 + beta * q3 * kn3) : (beta * q3 * kx3 + alpha * q3 * kn3));
                    dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                    dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                    total += fmaxf(dot, 0.0f);
                }
                if (lane == 0u) {
                    const float sc_val = total * args.qsa_scale;
                    args.qsa_scores[cg] = sc_val;
                    const uint32_t bits = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                    atomicAdd(&s.u.sel.hist[(bits >> 20u) & 0x7FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 2048u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
        if (cta == 0u) {
            qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 2048u, 8u, 20u, top_m, ctrl, s, tid);
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            for (uint32_t b = cta * kThreads + tid; b < num_coarse; b += active_grid() * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFF00000u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_b[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_b, 1024u, 4u, 10u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            for (uint32_t b = cta * kThreads + tid; b < num_coarse; b += active_grid() * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFFFFC00u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 1024u, 4u, 0u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        const uint32_t thresh = ctrl->qsa_select_threshold;
        const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(cta) * num_coarse) / active_grid());
        const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(cta + 1u) * num_coarse) / active_grid());
        {
            uint32_t l_gt = 0u, l_eq = 0u;
            for (uint32_t b = b0 + tid; b < b1; b += kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if (bits > thresh) ++l_gt;
                else if (bits == thresh) ++l_eq;
            }
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                l_gt += __shfl_down(l_gt, off, 32);
                l_eq += __shfl_down(l_eq, off, 32);
            }
            if (lane == 0u) {
                s.red[warp] = __uint_as_float(l_gt);
                s.red[8u + warp] = __uint_as_float(l_eq);
            }
            lds_barrier();
            if (warp == 0u) {
                uint32_t wg = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
                uint32_t we = (lane < 8u) ? __float_as_uint(s.red[8u + lane]) : 0u;
#pragma unroll
                for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                    wg += __shfl_down(wg, off, 32);
                    we += __shfl_down(we, off, 32);
                }
                if (lane == 0u) {
                    ctrl->qsa_cta_gt[cta] = wg;
                    ctrl->qsa_cta_eq[cta] = we;
                }
            }
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            const uint32_t grid = active_grid();
            const uint32_t grid_warps = (grid + 31u) >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t warp = tid >> 5u;
            const uint32_t cg_cnt = (tid < grid) ? ctrl->qsa_cta_gt[tid] : 0u;
            const uint32_t ce_cnt = (tid < grid) ? ctrl->qsa_cta_eq[tid] : 0u;
            uint32_t wg = cg_cnt, we = ce_cnt;
            if (tid < grid) {
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wg, off, 32);
                    const uint32_t ve = __shfl_up(we, off, 32);
                    if (lane >= off) { wg += vg; we += ve; }
                }
                if (lane == 31u || tid + 1u == grid) {
                    s.red[warp] = __uint_as_float(wg);
                    s.red[8u + warp] = __uint_as_float(we);
                }
            }
            lds_barrier();
            if (warp == 0u && lane < grid_warps) {
                uint32_t wsg = __float_as_uint(s.red[lane]);
                uint32_t wse = __float_as_uint(s.red[8u + lane]);
#pragma unroll
                for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wsg, off, 32);
                    const uint32_t ve = __shfl_up(wse, off, 32);
                    if (lane >= off) { wsg += vg; wse += ve; }
                }
                s.red[16u + lane] = __uint_as_float(wsg);
                s.red[24u + lane] = __uint_as_float(wse);
            }
            lds_barrier();
            if (tid < grid) {
                const uint32_t excl_g =
                    ((warp > 0u) ? __float_as_uint(s.red[16u + warp - 1u]) : 0u) + wg - cg_cnt;
                const uint32_t excl_e =
                    ((warp > 0u) ? __float_as_uint(s.red[24u + warp - 1u]) : 0u) + we - ce_cnt;
                const uint32_t total_gt = __float_as_uint(s.red[16u + grid_warps - 1u]);
                const uint32_t total_eq = __float_as_uint(s.red[24u + grid_warps - 1u]);
                const uint32_t need = (total_gt < top_m) ? (top_m - total_gt) : 0u;
                if (tid == cta) {
                    const uint32_t eq_avail = (need > excl_e) ? (need - excl_e) : 0u;
                    const uint32_t take_eq = (ce_cnt < eq_avail) ? ce_cnt : eq_avail;
                    const uint32_t eq_taken_before = (excl_e < need) ? excl_e : need;
                    s.red[32u] = __uint_as_float(excl_g + eq_taken_before);
                    s.red[33u] = __uint_as_float(take_eq);
                }
                if (cta == 0u && tid == 0u) {
                    const uint32_t eq_tot_taken = (total_eq < need) ? total_eq : need;
                    uint32_t c_cnt = total_gt + eq_tot_taken;
                    if (c_cnt > top_m) c_cnt = top_m;
                    if ((visible_blocks & 15u) != 0u && c_cnt < kQwen4_35bIdxTopK + 1u) {
                        ctrl->qsa_sel_coarse[c_cnt++] = num_coarse;
                    }
                    ctrl->qsa_sel_coarse_cnt = c_cnt;
                }
            }
            lds_barrier();
            uint32_t out_base = __float_as_uint(s.red[32u]);
            uint32_t eq_rem = __float_as_uint(s.red[33u]);
            for (uint32_t chunk = b0; chunk < b1; chunk += kThreads) {
                const uint32_t b = chunk + tid;
                uint32_t is_gt = 0u, is_eq = 0u;
                if (b < b1) {
                    const float sv = args.qsa_scores[b];
                    const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                    is_gt = (bits > thresh) ? 1u : 0u;
                    is_eq = (bits == thresh) ? 1u : 0u;
                }
                uint32_t p = (is_gt << 16u) | is_eq;
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t v = __shfl_up(p, off, 32);
                    if (lane >= off) p += v;
                }
                if (lane == 31u) s.red[warp] = __uint_as_float(p);
                lds_barrier();
                if (warp == 0u) {
                    uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
                    for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                        const uint32_t v = __shfl_up(ws, off, 32);
                        if (lane >= off) ws += v;
                    }
                    if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
                }
                lds_barrier();
                const uint32_t wbase = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
                const uint32_t incl = wbase + p;
                const uint32_t excl = incl - ((is_gt << 16u) | is_eq);
                const uint32_t gt_excl = excl >> 16u;
                const uint32_t eq_excl = excl & 0xFFFFu;
                const uint32_t tot = __float_as_uint(s.red[15u]);
                const uint32_t chunk_gt = tot >> 16u;
                const uint32_t chunk_eq = tot & 0xFFFFu;
                const uint32_t chunk_eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
                if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_rem)) {
                    const uint32_t eq_before_me = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                    const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
                    if (dst_idx < kQwen4_35bIdxTopK + 1u) {
                        ctrl->qsa_sel_coarse[dst_idx] = b;
                    }
                }
                out_base += chunk_gt + chunk_eq_taken;
                eq_rem -= chunk_eq_taken;
                lds_barrier();
            }
        }
        grid_barrier(ctrl, next_epoch, tid);

        const uint32_t c_cnt = ctrl->qsa_sel_coarse_cnt;
        const uint32_t last_valid = ((visible_blocks & 15u) != 0u) ? (visible_blocks & 15u) : 16u;
        const uint32_t valid_fine = c_cnt > 0u ? ((c_cnt - 1u) * 16u + last_valid) : 0u;
        uint32_t* fine_scores_u32 = reinterpret_cast<uint32_t*>(args.qsa_scores);
        {
            const uint64_t pooled_elem_off =
                static_cast<uint64_t>(slot) * args.qsa_state.pooled_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.pooled_layer_stride;
            const uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t gw = cta * 8u + warp;
            if (idx_dt == detail::qsa::kQsaIndexBf16) {
                const bf16_t* pooled = args.qsa_state.pooled_base + pooled_elem_off;
                for (uint32_t f = gw; f < valid_fine; f += active_grid() * 8u) {
                    const uint32_t cg = ctrl->qsa_sel_coarse[f >> 4u];
                    const uint32_t b = (cg << 4u) + (f & 15u);
                    const bf16_t* kp = pooled + static_cast<uint64_t>(b) * 128u + lane * 4u;
                    const float k0 = bf16_ptr(kp + 0u), k1 = bf16_ptr(kp + 1u);
                    const float k2 = bf16_ptr(kp + 2u), k3 = bf16_ptr(kp + 3u);
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                        float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                                    bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                        dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                        dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                        total += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0u) {
                        const float sc_val = total * args.qsa_scale;
                        fine_scores_u32[f] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                    }
                }
            } else {
                const uint8_t* pooled_u8 =
                    reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) + pooled_elem_off;
                const uint16_t* scales_layer =
                    args.qsa_state.pooled_scales_base +
                    (static_cast<uint64_t>(slot) * args.qsa_state.num_qsa_states +
                     ld.state_index) *
                        args.qsa_state.max_blocks;
                for (uint32_t f = gw; f < valid_fine; f += active_grid() * 8u) {
                    const uint32_t cg = ctrl->qsa_sel_coarse[f >> 4u];
                    const uint32_t b = (cg << 4u) + (f & 15u);
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                        pooled_u8 + static_cast<uint64_t>(b) * 128u + lane * 4u);
                    const uint16_t raw_scale = lane == 0u ? scales_layer[b] : 0u;
                    float k0, k1, k2, k3;
                    detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                        float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                                    bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                        dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                        dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                        total += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0u) {
                        const float sc_val =
                            total * args.qsa_scale * __half2float(__ushort_as_half(raw_scale));
                        fine_scores_u32[f] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                    }
                }
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
        if (cta == 0u) {
            qsa_cta_local_topk(
                fine_scores_u32, valid_fine, complete, args.qsa_max_blocks, args.qsa_top_k,
                ctrl->qsa_sel_blocks, &ctrl->qsa_selected_count, s, tid);
            lds_barrier();
            const uint32_t eff_k = (args.qsa_top_k < valid_fine) ? args.qsa_top_k : valid_fine;
            const uint32_t capped_k = eff_k < kQwen4_35bIdxTopK ? eff_k : kQwen4_35bIdxTopK;
            for (uint32_t i = tid; i < capped_k; i += kThreads) {
                const uint32_t cand = ctrl->qsa_sel_blocks[i];
                ctrl->qsa_sel_blocks[i] =
                    (ctrl->qsa_sel_coarse[cand >> 4u] << 4u) + (cand & 15u);
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    } else {
        if (cta == 0u && tid == 0u) {
            ctrl->qsa_select_threshold = 0u;
            ctrl->qsa_selected_count = args.qsa_top_k;
        } else if (cta == 2u) {
            for (uint32_t i = tid; i < mask_words; i += kThreads) mask_u32[i] = 0u;
        }
        if (slot < args.qsa_state.max_sequences && cta >= 3u) {
            for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint64_t pooled_elem_off =
                static_cast<uint64_t>(slot) * args.qsa_state.pooled_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.pooled_layer_stride;
            const uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t scorer_ctas = active_grid() - 3u;
            const uint32_t gw = (cta - 3u) * 8u + warp;
            if (idx_dt == detail::qsa::kQsaIndexBf16) {
                const bf16_t* pooled = args.qsa_state.pooled_base + pooled_elem_off;
                for (uint32_t b = gw; b < visible_blocks; b += scorer_ctas * 8u) {
                    const bf16_t* kp = pooled + static_cast<uint64_t>(b) * 128u + lane * 4u;
                    const float k0 = bf16_ptr(kp + 0u), k1 = bf16_ptr(kp + 1u);
                    const float k2 = bf16_ptr(kp + 2u), k3 = bf16_ptr(kp + 3u);
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                        float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                                    bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                        dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                        dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                        total += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0u) {
                        const float sc_val = total * args.qsa_scale;
                        args.qsa_scores[b] = sc_val;
                        const uint32_t bits = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                        atomicAdd(&s.u.sel.hist[(bits >> 20u) & 0x7FFu], 1u);
                    }
                }
            } else {
                const uint8_t* pooled_u8 =
                    reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) + pooled_elem_off;
                const uint16_t* scales_layer =
                    args.qsa_state.pooled_scales_base +
                    (static_cast<uint64_t>(slot) * args.qsa_state.num_qsa_states +
                     ld.state_index) *
                        args.qsa_state.max_blocks;
                for (uint32_t b = gw; b < visible_blocks; b += scorer_ctas * 8u) {
                    const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                        pooled_u8 + static_cast<uint64_t>(b) * 128u + lane * 4u);
                    const uint16_t raw_scale = lane == 0u ? scales_layer[b] : 0u;
                    float k0, k1, k2, k3;
                    detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
                    float total = 0.0f;
#pragma unroll
                    for (uint32_t h = 0u; h < 4u; ++h) {
                        const bf16_t* qp = idx_q + h * 128u + lane * 4u;
                        float dot = bf16_ptr(qp + 0u) * k0 + bf16_ptr(qp + 1u) * k1 +
                                    bf16_ptr(qp + 2u) * k2 + bf16_ptr(qp + 3u) * k3;
                        dot += __shfl_xor(dot, 16u); dot += __shfl_xor(dot, 8u);
                        dot += __shfl_xor(dot, 4u); dot += __shfl_xor(dot, 2u); dot += __shfl_xor(dot, 1u);
                        total += fmaxf(dot, 0.0f);
                    }
                    if (lane == 0u) {
                        const float sc_val =
                            total * args.qsa_scale * __half2float(__ushort_as_half(raw_scale));
                        args.qsa_scores[b] = sc_val;
                        const uint32_t bits = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
                        atomicAdd(&s.u.sel.hist[(bits >> 20u) & 0x7FFu], 1u);
                    }
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 2048u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
        if (cta == 0u) {
            qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 2048u, 8u, 20u, args.qsa_top_k, ctrl, s, tid);
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            for (uint32_t b = cta * kThreads + tid; b < visible_blocks; b += active_grid() * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFF00000u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_b[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_b, 1024u, 4u, 10u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        {
            for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
            lds_barrier();
            const uint32_t prefix_val = ctrl->qsa_select_threshold;
            for (uint32_t b = cta * kThreads + tid; b < visible_blocks; b += active_grid() * kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if ((bits & 0xFFFFFC00u) == prefix_val) {
                    atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
                }
            }
            lds_barrier();
            for (uint32_t i = tid; i < 1024u; i += kThreads) {
                const uint32_t v = s.u.sel.hist[i];
                if (v != 0u) atomicAdd(&ctrl->qsa_hist_a[i], v);
            }
            grid_barrier(ctrl, next_epoch, tid);
            if (cta == 0u) {
                qsa_pick_bin_and_zero(ctrl->qsa_hist_a, 1024u, 4u, 0u,
                                      ctrl->qsa_selected_count, ctrl, s, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }

        const uint32_t thresh = ctrl->qsa_select_threshold;
        const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(cta) * visible_blocks) / active_grid());
        const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(cta + 1u) * visible_blocks) / active_grid());
        {
            uint32_t l_gt = 0u, l_eq = 0u;
            for (uint32_t b = b0 + tid; b < b1; b += kThreads) {
                const float sv = args.qsa_scores[b];
                const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                if (bits > thresh) ++l_gt;
                else if (bits == thresh) ++l_eq;
            }
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                l_gt += __shfl_down(l_gt, off, 32);
                l_eq += __shfl_down(l_eq, off, 32);
            }
            if (lane == 0u) {
                s.red[warp] = __uint_as_float(l_gt);
                s.red[8u + warp] = __uint_as_float(l_eq);
            }
            lds_barrier();
            if (warp == 0u) {
                uint32_t wg = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
                uint32_t we = (lane < 8u) ? __float_as_uint(s.red[8u + lane]) : 0u;
#pragma unroll
                for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                    wg += __shfl_down(wg, off, 32);
                    we += __shfl_down(we, off, 32);
                }
                if (lane == 0u) {
                    ctrl->qsa_cta_gt[cta] = wg;
                    ctrl->qsa_cta_eq[cta] = we;
                }
            }
        }
        grid_barrier(ctrl, next_epoch, tid);

        {
            static_assert(kGrid <= 256u, "qsa cta prefix sum expects kGrid <= 256");
            const uint32_t grid = active_grid();
            const uint32_t grid_warps = (grid + 31u) >> 5u;
            const uint32_t lane = tid & 31u;
            const uint32_t warp = tid >> 5u;
            const uint32_t cg = (tid < grid) ? ctrl->qsa_cta_gt[tid] : 0u;
            const uint32_t ce = (tid < grid) ? ctrl->qsa_cta_eq[tid] : 0u;
            uint32_t wg = cg, we = ce;
            if (tid < grid) {
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wg, off, 32);
                    const uint32_t ve = __shfl_up(we, off, 32);
                    if (lane >= off) { wg += vg; we += ve; }
                }
                if (lane == 31u || tid + 1u == grid) {
                    s.red[warp] = __uint_as_float(wg);
                    s.red[8u + warp] = __uint_as_float(we);
                }
            }
            lds_barrier();
            if (warp == 0u && lane < grid_warps) {
                uint32_t wsg = __float_as_uint(s.red[lane]);
                uint32_t wse = __float_as_uint(s.red[8u + lane]);
#pragma unroll
                for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                    const uint32_t vg = __shfl_up(wsg, off, 32);
                    const uint32_t ve = __shfl_up(wse, off, 32);
                    if (lane >= off) { wsg += vg; wse += ve; }
                }
                s.red[16u + lane] = __uint_as_float(wsg);
                s.red[24u + lane] = __uint_as_float(wse);
            }
            lds_barrier();
            if (tid < grid) {
                const uint32_t excl_g =
                    ((warp > 0u) ? __float_as_uint(s.red[16u + warp - 1u]) : 0u) + wg - cg;
                const uint32_t excl_e =
                    ((warp > 0u) ? __float_as_uint(s.red[24u + warp - 1u]) : 0u) + we - ce;
                const uint32_t total_gt = __float_as_uint(s.red[16u + grid_warps - 1u]);
                const uint32_t need =
                    (total_gt < args.qsa_top_k) ? (args.qsa_top_k - total_gt) : 0u;
                if (tid == cta) {
                    const uint32_t eq_avail = (need > excl_e) ? (need - excl_e) : 0u;
                    const uint32_t take_eq = (ce < eq_avail) ? ce : eq_avail;
                    const uint32_t eq_taken_before = (excl_e < need) ? excl_e : need;
                    s.red[32u] = __uint_as_float(excl_g + eq_taken_before);
                    s.red[33u] = __uint_as_float(take_eq);
                }
                if (cta == 0u && tid == 0u) {
                    uint32_t sel_cnt = total_gt + need;
                    if (sel_cnt > visible_blocks) sel_cnt = visible_blocks;
                    if (sel_cnt > kQwen4_35bIdxTopK) sel_cnt = kQwen4_35bIdxTopK;
                    if (complete < args.qsa_max_blocks && sel_cnt < kQwen4_35bIdxTopK + 1u) {
                        atomicOr(&mask_u32[complete >> 5u], 1u << (complete & 31u));
                        ctrl->qsa_sel_blocks[sel_cnt++] = complete;
                    }
                    ctrl->qsa_selected_count =
                        (sel_cnt < (kQwen4_35bIdxTopK + 1u)) ? sel_cnt : (kQwen4_35bIdxTopK + 1u);
                }
            }
            lds_barrier();
            uint32_t out_base = __float_as_uint(s.red[32u]);
            uint32_t eq_rem = __float_as_uint(s.red[33u]);
            for (uint32_t chunk = b0; chunk < b1; chunk += kThreads) {
                const uint32_t b = chunk + tid;
                uint32_t is_gt = 0u, is_eq = 0u;
                if (b < b1) {
                    const float sv = args.qsa_scores[b];
                    const uint32_t bits = sv > 0.0f ? __float_as_uint(sv) : 0u;
                    is_gt = (bits > thresh) ? 1u : 0u;
                    is_eq = (bits == thresh) ? 1u : 0u;
                }
                uint32_t p = (is_gt << 16u) | is_eq;
#pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                    const uint32_t v = __shfl_up(p, off, 32);
                    if (lane >= off) p += v;
                }
                if (lane == 31u) s.red[warp] = __uint_as_float(p);
                lds_barrier();
                if (warp == 0u) {
                    uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
                    for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                        const uint32_t v = __shfl_up(ws, off, 32);
                        if (lane >= off) ws += v;
                    }
                    if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
                }
                lds_barrier();
                const uint32_t wbase =
                    (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
                const uint32_t incl = wbase + p;
                const uint32_t excl = incl - ((is_gt << 16u) | is_eq);
                const uint32_t gt_excl = excl >> 16u;
                const uint32_t eq_excl = excl & 0xFFFFu;
                const uint32_t tot = __float_as_uint(s.red[15u]);
                const uint32_t chunk_gt = tot >> 16u;
                const uint32_t chunk_eq = tot & 0xFFFFu;
                const uint32_t chunk_eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
                if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_rem)) {
                    const uint32_t eq_before_me = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                    const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
                    if (dst_idx < kQwen4_35bIdxTopK + 1u) {
                        ctrl->qsa_sel_blocks[dst_idx] = b;
                    }
                    atomicOr(&mask_u32[b >> 5u], 1u << (b & 31u));
                }
                out_base += chunk_gt + chunk_eq_taken;
                eq_rem -= chunk_eq_taken;
                lds_barrier();
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    }

    const uint32_t visible_tok = pos + 1u;
    const uint32_t raw_sel_cnt = ctrl->qsa_selected_count;
    const uint32_t sel_cnt =
        raw_sel_cnt < (kQwen4_35bIdxTopK + 1u) ? raw_sel_cnt : (kQwen4_35bIdxTopK + 1u);
    const uint32_t kv_head = cta / kQwen4_35bAttnSplits;
    const uint32_t split = cta % kQwen4_35bAttnSplits;
    const float attn_scale = 1.0f / sqrtf(256.0f);
    const uint32_t sb_begin = (split * sel_cnt) / kQwen4_35bAttnSplits;
    const uint32_t sb_end = ((split + 1u) * sel_cnt) / kQwen4_35bAttnSplits;

    constexpr uint32_t q_per_kv = kTpSize == 4u ? 4u : 8u;
    if constexpr (kKvDType == KVCacheDType::BF16) {
        if (cta < qsa_kv_heads * kQwen4_35bAttnSplits) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (warp < q_per_kv) {
            const uint32_t qh = kv_head * q_per_kv + warp;
            float q_reg[8];
            const bf16_t* q_ptr = q_rot + qh * 256u + lane * 8u;
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) q_reg[d] = bf16_ptr(q_ptr + d) * attn_scale;

            float o_reg[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (slot < args.table.max_sequences) {
                const uint32_t pt = args.kv_bf16.page_tokens;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = ctrl->qsa_sel_blocks[sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    if (tok0 >= visible_tok) continue;
                    const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                        ? (visible_tok - tok0) : args.qsa_compress_ratio;
                    for (uint32_t c = 0u; c < cells; ++c) {
                        const uint32_t k_idx = tok0 + c;
                        const uint32_t pg_idx = k_idx / pt;
                        const uint32_t phys = pg_idx < args.table.block_table_stride
                            ? bt[pg_idx] : args.kv_bf16.num_pages;
                        if (phys >= args.kv_bf16.num_pages) continue;
                        const size_t base =
                            static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                            static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                            static_cast<size_t>(k_idx % pt) * args.kv_bf16.elems_per_token +
                            kv_head * 256u + lane * 8u;
                        const uint4 kw = *reinterpret_cast<const uint4*>(args.kv_bf16.k_pool + base);
                        const short* kp = reinterpret_cast<const short*>(&kw);
                        float dot = 0.0f;
#pragma unroll
                        for (uint32_t d = 0u; d < 8u; ++d) dot += q_reg[d] * bf16_short(kp[d]);
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off);

                        const float m_new = fmaxf(m_run, dot);
                        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                        const float p = expf(dot - m_new);
                        l_run = l_run * alpha + p;
                        m_run = m_new;

                        const uint4 vw = *reinterpret_cast<const uint4*>(args.kv_bf16.v_pool + base);
                        const short* vp = reinterpret_cast<const short*>(&vw);
#pragma unroll
                        for (uint32_t d = 0u; d < 8u; ++d) o_reg[d] = o_reg[d] * alpha + p * bf16_short(vp[d]);
                    }
                }
            }

            float* dst = attn_partials +
                ((static_cast<size_t>(qh) * kQwen4_35bAttnSplits + split) * kRotG4PartialFloats);
            if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
#pragma unroll
            for (uint32_t d = 0u; d < 8u; ++d) dst[2u + lane * 8u + d] = o_reg[d];
            }
        }

        grid_barrier(ctrl, next_epoch, tid);

        if (cta < qsa_q_heads) {
            const uint32_t reduce_qh = cta;
            const float* pbase = attn_partials +
                static_cast<size_t>(reduce_qh) * kQwen4_35bAttnSplits * kRotG4PartialFloats;
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t sp = 0u; sp < kQwen4_35bAttnSplits; ++sp) {
                const float* p = pbase + static_cast<size_t>(sp) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = expf(gm - mn), as = expf(ms - mn);
                    go = go * ao + os * as;
                    gl = gl * ao + ls * as;
                    gm = mn;
                }
            }
            const float a_val = gl > 0.0f ? (go / gl) : 0.0f;
            const float gs = 1.0f / (1.0f + __expf(-bf16_ptr(qproj + reduce_qh * 512u + 256u + tid)));
            const bf16_t gb = to_bf16(a_val * gs);
            attn_gated[reduce_qh * 256u + tid] = gb;
            s.u.exl3.accum[tid] = bf16_ptr(&gb);
            lds_barrier();
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const auto& w_out = args.weights[ld.w_attn3];
            if (warp < 2u && w_out.format != kEncBf16) {
                const uint32_t chunk = reduce_qh * 2u + warp;
                const uint16_t* suh =
                    static_cast<const uint16_t*>(w_out.payload.exl3.suh) + chunk * 128u + lane * 4u;
                const float* ga = s.u.exl3.accum + warp * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    ga[0] * f16_bits_to_f32(suh[0]),
                    ga[1] * f16_bits_to_f32(suh[1]),
                    ga[2] * f16_bits_to_f32(suh[2]),
                    ga[3] * f16_bits_to_f32(suh[3]),
                    lane, qsc, true);
                q_codes_dst[chunk * 32u + lane] = packed;
                if (lane == 0u) q_scales_dst[chunk] = qsc;
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    } else {
        if (args.far_lru.num_sets != 0u && args.k_rotg4_host_pool != nullptr &&
            slot < args.table.max_sequences) {
            rotg4_far_lru_run_ar(
                args, ld.state_index, slot, visible_tok, sel_cnt,
                ctrl, next_epoch, s, cta, tid);
        }
        if (cta < qsa_kv_heads * kQwen4_35bAttnSplits) {
            const uint32_t wave = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (wave < q_per_kv) {
            const uint32_t qh = kv_head * q_per_kv + wave;

            float q_reg[8];
            if (slot < args.table.max_sequences) {
                const bf16_t* qp = q_rot + static_cast<size_t>(qh) * 256u + lane * 8u;
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j)
                    q_reg[j] = bf16_ptr(qp + j) * rot::sign_of((lane + s.tile) * 8u + j, rot::kSaltKQ);
                rot::wht32_warp(q_reg, lane);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) q_reg[j] *= attn_scale;
            }

            float o_acc[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float m_run = -1e30f;
            float l_run = 0.0f;

            if (slot < args.table.max_sequences) {
                const uint32_t pt = args.rotg4_page_tokens;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                const uint32_t g = lane >> 2u;
                const float g4_lut = rot::kG4F32[lane & 15u];
                const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
                const bool has_sink_pools =
                    (args.rotg4_format.sink_tokens > 0u) &&
                    (args.rotg4_page_sink_ids != nullptr) && (args.rotg4_sink_slots > 0u) &&
                    (args.k_rotg4_sink_pool != nullptr) && (args.v_rotg4_sink_pool != nullptr);
                const bool has_far_lru =
                    (args.far_lru.num_sets != 0u) && (args.k_rotg4_host_pool != nullptr);

                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = ctrl->qsa_sel_blocks[sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    if (tok0 >= visible_tok) continue;
                    const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                        ? (visible_tok - tok0) : args.qsa_compress_ratio;
                    const int32_t lru_slot = has_far_lru ? args.far_lru.slot_map[sb] : -1;
                    for (uint32_t c = 0u; c < cells; ++c) {
                        uint32_t tok_in_pg = 0u;
                        uint32_t sid = 0xFFFFFFFFu;
                        bool use_sink = false;
                        const uint8_t* ks = nullptr;
                        const uint8_t* vs = nullptr;
                        if (lru_slot >= 0) {
                            const uint64_t cslot =
                                static_cast<uint64_t>(ld.state_index) * args.far_lru.slots_per_layer +
                                static_cast<uint32_t>(lru_slot);
                            const uint64_t so = static_cast<uint64_t>(c) * args.rotg4_kv_heads + kv_head;
                            ks = args.far_lru.k_cache + cslot * args.far_lru.k_blk_bytes + so * k_slot_bytes;
                            vs = args.far_lru.v_cache + cslot * args.far_lru.v_blk_bytes + so * 136u;
                        } else {
                            const uint32_t kpos = tok0 + c;
                            const uint32_t pg_idx = kpos / pt;
                            tok_in_pg = kpos % pt;
                            const uint32_t phys = pg_idx < args.table.block_table_stride
                                ? bt[pg_idx] : args.rotg4_num_pages;
                            if (phys >= args.rotg4_num_pages) continue;
                            bool is_host = false;
                            const uint64_t gvec = rotg4_tiered_gvec(
                                args, ld.state_index, phys, pt, tok_in_pg, kv_head, is_host);
                            if (has_sink_pools && kpos < args.rotg4_format.sink_tokens &&
                                tok_in_pg < args.rotg4_sink_slot_tokens) {
                                sid = args.rotg4_page_sink_ids[phys];
                            }
                            use_sink = has_sink_pools && (sid < args.rotg4_sink_slots);
                            ks = (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) + gvec * k_slot_bytes;
                            vs = (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) + gvec * 136u;
                        }
                        rotg4_attn_step(
                            args, ld.state_index, kv_head, lane, g, k_slot_bytes,
                            sink_elems_tok, sink_elems_slot, tok_in_pg, sid, use_sink,
                            ks, vs, g4_lut, q_reg, m_run, l_run, o_acc);
                    }
                }
            }

            float* dst = attn_partials +
                ((static_cast<uint64_t>(qh) * kQwen4_35bAttnSplits + split) * kRotG4PartialFloats);
            if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) dst[2u + lane * 8u + j] = o_acc[j];
            }
        }
        grid_barrier(ctrl, next_epoch, tid);

        if (cta < qsa_q_heads) {
            const uint32_t reduce_qh = cta;
            const float* pbase = attn_partials +
                static_cast<uint64_t>(reduce_qh) * kQwen4_35bAttnSplits * kRotG4PartialFloats;
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t sp = 0u; sp < kQwen4_35bAttnSplits; ++sp) {
                const float* p = pbase + static_cast<size_t>(sp) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = expf(gm - mn), as = expf(ms - mn);
                    go = go * ao + os * as;
                    gl = gl * ao + ls * as;
                    gm = mn;
                }
            }
            float val = gl > 0.0f ? (go / gl) : 0.0f;
#pragma unroll
            for (uint32_t half = 1u; half < 32u; half <<= 1u) {
                const float other = __shfl_xor(val, half, 32);
                val = ((tid & half) != 0u) ? (other - val) : (val + other);
            }
            for (uint32_t half = 32u; half < 256u; half <<= 1u) {
                s.red[tid] = val;
                lds_barrier();
                const float other = s.red[tid ^ half];
                lds_barrier();
                val = ((tid & half) != 0u) ? (other - val) : (val + other);
            }
            const float a_val = (val * rot::kInvSqrt256) * rot::sign_of(tid + s.tile, rot::kSaltVO);
            const float gs = 1.0f / (1.0f + __expf(-bf16_ptr(qproj + reduce_qh * 512u + 256u + tid)));
            const bf16_t gb = to_bf16(a_val * gs);
            attn_gated[reduce_qh * 256u + tid] = gb;
            s.u.exl3.accum[tid] = bf16_ptr(&gb);
            lds_barrier();
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            const auto& w_out = args.weights[ld.w_attn3];
            if (warp < 2u && w_out.format != kEncBf16) {
                const uint32_t chunk = reduce_qh * 2u + warp;
                const uint16_t* suh =
                    static_cast<const uint16_t*>(w_out.payload.exl3.suh) + chunk * 128u + lane * 4u;
                const float* ga = s.u.exl3.accum + warp * 128u + lane * 4u;
                float qsc = 0.0f;
                const uint32_t packed = quantize_128_chunk(
                    ga[0] * f16_bits_to_f32(suh[0]),
                    ga[1] * f16_bits_to_f32(suh[1]),
                    ga[2] * f16_bits_to_f32(suh[2]),
                    ga[3] * f16_bits_to_f32(suh[3]),
                    lane, qsc, true);
                q_codes_dst[chunk * 32u + lane] = packed;
                if (lane == 0u) q_scales_dst[chunk] = qsc;
            }
        }
        grid_barrier(ctrl, next_epoch, tid);
    }
}

template <KVCacheDType kKvDType, uint32_t kTpSize = 1u>
__device__ __forceinline__ void run_qsa_core(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid,
    uint32_t slot,
    uint32_t pos) {
    uint8_t* sc = args.scratch;
    if constexpr (kTpSize == 2u || kTpSize == 4u) {
        const uint32_t qsa_q_nb = args.qsa_num_heads * 4u;
        const uint32_t qsa_kv_nb = args.qsa_kv_heads * 2u;
        const uint32_t qsa_k_end = qsa_q_nb + qsa_kv_nb;
        const uint32_t qsa_v_end = qsa_k_end + qsa_kv_nb;
        const uint32_t qsa_end = qsa_v_end + 5u;
        constexpr uint32_t kExpectedEnd = (kTpSize == 4u) ? 25u : 41u;
        constexpr uint32_t kQsaSplits = (kTpSize == 4u) ? 4u : 2u;
        const bool qsa_tp_split =
            qsa_end == kExpectedEnd &&
            args.weights[ld.w_attn0].format != kEncBf16 &&
            args.weights[ld.w_attn1].format != kEncBf16 &&
            args.weights[ld.w_attn2].format != kEncBf16 &&
            args.weights[ld.w_attn4].format != kEncBf16 &&
            args.weights[ld.w_attn0].cols == kH &&
            args.weights[ld.w_attn1].cols == kH &&
            args.weights[ld.w_attn2].cols == kH &&
            args.weights[ld.w_attn4].cols == kH;
        if (qsa_tp_split) {
            if (cta < kExpectedEnd) {
                const float* yp0 = reinterpret_cast<const float*>(sc + kQwen4_35bScratchOffYprime);
                if (tid < 128u) {
                    float sum = yp0[cta * 128u + tid];
#pragma unroll
                    for (uint32_t sp = 1u; sp < kQsaSplits; ++sp) {
                        sum += yp0[(sp * kExpectedEnd + cta) * 128u + tid];
                    }
                    s.u.exl3.accum[tid] = sum;
                }
                lds_barrier();
                uint32_t w_i = ld.w_attn0;
                uint32_t nb = cta;
                bf16_t* dst = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaQproj);
                if (cta >= qsa_q_nb && cta < qsa_k_end) {
                    w_i = ld.w_attn1;
                    nb = cta - qsa_q_nb;
                    dst = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaKRaw);
                } else if (cta >= qsa_k_end && cta < qsa_v_end) {
                    w_i = ld.w_attn2;
                    nb = cta - qsa_k_end;
                    dst = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaVRaw);
                } else if (cta >= qsa_v_end) {
                    w_i = ld.w_attn4;
                    nb = cta - qsa_v_end;
                    dst = reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaIdxQk);
                }
                const uint16_t* svh = static_cast<const uint16_t*>(args.weights[w_i].payload.exl3.svh);
                rotate_out_128_bf16(s.u.exl3.accum, svh + nb * 128u, dst + nb * 128u, tid);
            }
            grid_barrier(ctrl, next_epoch, tid);
        }
    }
    run_qsa_core_impl<kKvDType, false, kTpSize>(
        args, ld, ctrl, next_epoch, s, cta, tid, slot, pos,
        reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaQproj),
        reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaKRaw),
        reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaVRaw),
        reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaIdxQk),
        reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaIdxQ),
        reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaQRot),
        reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaKRot),
        reinterpret_cast<bf16_t*>(sc + kQwen4_35bOffQsaAttnGated),
        reinterpret_cast<float*>(sc + kQwen4_35bOffAttnPartials),
        reinterpret_cast<uint32_t*>(sc + kQwen4_35bScratchOffQCodes),
        reinterpret_cast<float*>(sc + kQwen4_35bScratchOffQScales),
        ctrl->qsa_rope_cos, ctrl->qsa_rope_sin, 0u);
}

__device__ __forceinline__ uint32_t unpack_qsa_active_m(
    uint64_t active_lo,
    uint64_t active_hi,
    uint32_t b) {
    const uint64_t word = (b < 8u) ? active_lo : active_hi;
    return static_cast<uint32_t>((word >> ((b & 7u) * 8u)) & 0xFFu);
}

template <bool kTreeM13 = false>
__device__ __forceinline__ void qsa_score_rows_parallel(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* shared_idx_q,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint64_t sparse_lo,
    uint64_t sparse_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t scta,
    uint32_t sgrid,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    if (scta >= sgrid || wave_n == 0u) return;
    const uint32_t wi = (scta * wave_n) / sgrid;
    const uint32_t cta_begin = (wi * sgrid + wave_n - 1u) / wave_n;
    const uint32_t cta_end = ((wi + 1u) * sgrid + wave_n - 1u) / wave_n;
    const uint32_t local_cta = scta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;
    const uint32_t m = unpack_qsa_active_m(sparse_lo, sparse_hi, w0 + wi);
    const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
    const uint32_t complete = kTreeM13 ? tree_m13_base_complete(args) : ((pos + 1u) / args.qsa_compress_ratio);
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const bf16_t* const idx_q = shared_idx_q + m * 512u;
    __builtin_memcpy(s.u.idx_q + tid * 2u, idx_q + tid * 2u, 2u * sizeof(bf16_t));
    lds_barrier();
    uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
    asm("" : "+v"(idx_dt));
    uint32_t* const dst_scores = scores_base + static_cast<size_t>(wi) * row_stride;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gw = local_cta * 8u + warp;
    const uint32_t gstride = local_grid * 8u;
    uint64_t blk_base =
        (static_cast<uint64_t>(slot) * args.qsa_state.num_qsa_states + ld.state_index) *
        args.qsa_state.max_blocks;
    asm("" : "+v"(blk_base));
    const uint8_t* pooled_layer =
        reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) +
        blk_base * (idx_dt == detail::qsa::kQsaIndexBf16 ? 256u : 128u);
    asm("" : "+v"(pooled_layer));

    for (uint32_t blk = gw; blk < visible_blocks; blk += gstride) {
        uint16_t raw_scale = 0u;
        if (idx_dt == detail::qsa::kQsaIndexInt8Scaled && lane == 0u) {
            const uint16_t* sp = args.qsa_state.pooled_scales_base + blk_base + blk;
            asm("" : "+v"(sp));
            raw_scale = *sp;
        }
        float k0, k1, k2, k3;
        if (idx_dt == detail::qsa::kQsaIndexBf16) {
            const short4_t kv = *reinterpret_cast<const short4_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 256u + lane * 8u);
            k0 = bf16_short(kv[0]);
            k1 = bf16_short(kv[1]);
            k2 = bf16_short(kv[2]);
            k3 = bf16_short(kv[3]);
        } else {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 128u + lane * 4u);
            detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
        }
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            short4_t qv;
            __builtin_memcpy(&qv, s.u.idx_q + h * 128u + lane * 4u, sizeof(qv));
            float dot = bf16_short(qv[0]) * k0 + bf16_short(qv[1]) * k1 +
                        bf16_short(qv[2]) * k2 + bf16_short(qv[3]) * k3;
            dot += __shfl_xor(dot, 16u);
            dot += __shfl_xor(dot, 8u);
            dot += __shfl_xor(dot, 4u);
            dot += __shfl_xor(dot, 2u);
            dot += __shfl_xor(dot, 1u);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0u) {
            float sc_val = total * args.qsa_scale;
            if (idx_dt == detail::qsa::kQsaIndexInt8Scaled) {
                sc_val *= __half2float(__ushort_as_half(raw_scale));
            }
            dst_scores[blk] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
        }
    }
}

template <bool kTreeM13 = false>
__device__ __forceinline__ void qsa_score_grouped_rows_parallel(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* shared_idx_q,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint64_t sparse_lo,
    uint64_t sparse_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t scta,
    uint32_t sgrid,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    if (scta >= sgrid || wave_n == 0u) return;
    bool all_same = (wave_n <= 8u);
    const uint32_t m0 = unpack_qsa_active_m(sparse_lo, sparse_hi, w0);
    const uint32_t slot0 = args.slots != nullptr ? args.slots[m0] : 0u;
    if (all_same && wave_n > 1u) {
        for (uint32_t wi = 1u; wi < wave_n; ++wi) {
            const uint32_t m = unpack_qsa_active_m(sparse_lo, sparse_hi, w0 + wi);
            const uint32_t sl = args.slots != nullptr ? args.slots[m] : 0u;
            if (sl != slot0) {
                all_same = false;
                break;
            }
        }
    }
    if (!all_same) {
        qsa_score_rows_parallel<kTreeM13>(
            args, ld, shared_idx_q, scores_base, row_stride,
            sparse_lo, sparse_hi, w0, wave_n, scta, sgrid, s, tid);
        return;
    }

    uint32_t max_vis = 0u;
    for (uint32_t wi = 0u; wi < wave_n; ++wi) {
        const uint32_t m = unpack_qsa_active_m(sparse_lo, sparse_hi, w0 + wi);
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        const uint32_t comp = kTreeM13
            ? tree_m13_base_complete(args)
            : ((pos + 1u) / args.qsa_compress_ratio);
        const uint32_t vis = comp < args.qsa_max_blocks ? comp : args.qsa_max_blocks;
        if (vis > max_vis) max_vis = vis;
        if (tid == 0u) s.red[wi] = __uint_as_float(vis);
        const bf16_t* const idx_q = shared_idx_q + m * 512u;
        __builtin_memcpy(s.u.idx_q_grp[wi] + tid * 2u, idx_q + tid * 2u, 2u * sizeof(bf16_t));
    }
    lds_barrier();

    uint32_t nq = wave_n;
    uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
    asm("" : "+v"(idx_dt), "+v"(nq), "+v"(max_vis));
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gw = scta * 8u + warp;
    const uint32_t gstride = sgrid * 8u;
    uint64_t blk_base =
        (static_cast<uint64_t>(slot0) * args.qsa_state.num_qsa_states + ld.state_index) *
        args.qsa_state.max_blocks;
    asm("" : "+v"(blk_base));
    const uint8_t* pooled_layer =
        reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) +
        blk_base * (idx_dt == detail::qsa::kQsaIndexBf16 ? 256u : 128u);
    asm("" : "+v"(pooled_layer));

    for (uint32_t blk = gw; blk < max_vis; blk += gstride) {
        uint16_t raw_scale = 0u;
        if (idx_dt == detail::qsa::kQsaIndexInt8Scaled && lane == 0u) {
            const uint16_t* sp = args.qsa_state.pooled_scales_base + blk_base + blk;
            asm("" : "+v"(sp));
            raw_scale = *sp;
        }
        float k0, k1, k2, k3;
        if (idx_dt == detail::qsa::kQsaIndexBf16) {
            const short4_t kv = *reinterpret_cast<const short4_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 256u + lane * 8u);
            k0 = bf16_short(kv[0]);
            k1 = bf16_short(kv[1]);
            k2 = bf16_short(kv[2]);
            k3 = bf16_short(kv[3]);
        } else {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 128u + lane * 4u);
            detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
        }
        const float eff_scale = (idx_dt == detail::qsa::kQsaIndexInt8Scaled)
            ? (args.qsa_scale * __half2float(__ushort_as_half(raw_scale)))
            : args.qsa_scale;
        for (uint32_t qi = 0u; qi < nq; ++qi) {
            const uint32_t qvis = __float_as_uint(s.red[qi]);
            if (blk >= qvis) continue;
            float total = 0.0f;
#pragma unroll
            for (uint32_t h = 0u; h < 4u; ++h) {
                short4_t qv;
                __builtin_memcpy(&qv, s.u.idx_q_grp[qi] + h * 128u + lane * 4u, sizeof(qv));
                float dot = bf16_short(qv[0]) * k0 + bf16_short(qv[1]) * k1 +
                            bf16_short(qv[2]) * k2 + bf16_short(qv[3]) * k3;
                dot += __shfl_xor(dot, 16u);
                dot += __shfl_xor(dot, 8u);
                dot += __shfl_xor(dot, 4u);
                dot += __shfl_xor(dot, 2u);
                dot += __shfl_xor(dot, 1u);
                total += fmaxf(dot, 0.0f);
            }
            if (lane == 0u) {
                const float sc_val = total * eff_scale;
                scores_base[static_cast<size_t>(qi) * row_stride + blk] =
                    sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
            }
        }
    }
}

template <bool kTreeM13 = false>
__device__ __forceinline__ void qsa_coarse_score_rows_parallel(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* shared_idx_q,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint64_t list_lo,
    uint64_t list_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t scta,
    uint32_t sgrid,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    if (scta >= sgrid || wave_n == 0u) return;
    const uint32_t wi = (scta * wave_n) / sgrid;
    const uint32_t cta_begin = (wi * sgrid + wave_n - 1u) / wave_n;
    const uint32_t cta_end = ((wi + 1u) * sgrid + wave_n - 1u) / wave_n;
    const uint32_t local_cta = scta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;
    const uint32_t m = unpack_qsa_active_m(list_lo, list_hi, w0 + wi);
    const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
    const uint32_t complete = kTreeM13 ? tree_m13_base_complete(args) : ((pos + 1u) / args.qsa_compress_ratio);
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const uint32_t num_coarse = visible_blocks >> 4u;
    const bf16_t* const idx_q = shared_idx_q + m * 512u;
    __builtin_memcpy(s.u.idx_q + tid * 2u, idx_q + tid * 2u, 2u * sizeof(bf16_t));
    lds_barrier();
    const bf16_t* const coarse = args.qsa_state.coarse_base +
        static_cast<uint64_t>(slot) * args.qsa_state.coarse_slot_stride +
        static_cast<uint64_t>(ld.state_index) * args.qsa_state.coarse_layer_stride;
    uint32_t* const dst_scores = scores_base + static_cast<size_t>(wi) * row_stride;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lane_dim = lane * 4u;
    const float lam = lane_dim < 64u ? args.qsa_coarse_lambda_rope : args.qsa_coarse_lambda_nope;
    const float alpha = 0.5f * (1.0f + lam);
    const float beta = 0.5f * (1.0f - lam);
    const uint32_t gw = local_cta * 8u + warp;
    const uint32_t gstride = local_grid * 8u;
    for (uint32_t cg = gw; cg < num_coarse; cg += gstride) {
        const bf16_t* kmax_p = coarse + static_cast<uint64_t>(cg) * 256u + lane_dim;
        const bf16_t* kmin_p = kmax_p + 128u;
        const float kx0 = bf16_ptr(kmax_p + 0u), kx1 = bf16_ptr(kmax_p + 1u);
        const float kx2 = bf16_ptr(kmax_p + 2u), kx3 = bf16_ptr(kmax_p + 3u);
        const float kn0 = bf16_ptr(kmin_p + 0u), kn1 = bf16_ptr(kmin_p + 1u);
        const float kn2 = bf16_ptr(kmin_p + 2u), kn3 = bf16_ptr(kmin_p + 3u);
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            short4_t qv;
            __builtin_memcpy(&qv, s.u.idx_q + h * 128u + lane_dim, sizeof(qv));
            const float q0 = bf16_short(qv[0]), q1 = bf16_short(qv[1]);
            const float q2 = bf16_short(qv[2]), q3 = bf16_short(qv[3]);
            float dot = (q0 >= 0.0f ? (alpha * q0 * kx0 + beta * q0 * kn0) : (beta * q0 * kx0 + alpha * q0 * kn0)) +
                        (q1 >= 0.0f ? (alpha * q1 * kx1 + beta * q1 * kn1) : (beta * q1 * kx1 + alpha * q1 * kn1)) +
                        (q2 >= 0.0f ? (alpha * q2 * kx2 + beta * q2 * kn2) : (beta * q2 * kx2 + alpha * q2 * kn2)) +
                        (q3 >= 0.0f ? (alpha * q3 * kx3 + beta * q3 * kn3) : (beta * q3 * kx3 + alpha * q3 * kn3));
            dot += __shfl_xor(dot, 16u);
            dot += __shfl_xor(dot, 8u);
            dot += __shfl_xor(dot, 4u);
            dot += __shfl_xor(dot, 2u);
            dot += __shfl_xor(dot, 1u);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0u) {
            const float sc_val = total * args.qsa_scale;
            dst_scores[cg] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
        }
    }
}

template <bool kTreeM13 = false>
__device__ __forceinline__ void qsa_fine_score_rows_parallel(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* shared_idx_q,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint64_t list_lo,
    uint64_t list_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t scta,
    uint32_t sgrid,
    Qwen4VerifySharedMem& s,
    uint32_t tid) {
    if (scta >= sgrid || wave_n == 0u) return;
    const uint32_t wi = (scta * wave_n) / sgrid;
    const uint32_t cta_begin = (wi * sgrid + wave_n - 1u) / wave_n;
    const uint32_t cta_end = ((wi + 1u) * sgrid + wave_n - 1u) / wave_n;
    const uint32_t local_cta = scta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;
    const uint32_t m = unpack_qsa_active_m(list_lo, list_hi, w0 + wi);
    const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
    const uint32_t complete = kTreeM13 ? tree_m13_base_complete(args) : ((pos + 1u) / args.qsa_compress_ratio);
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
    const uint32_t c_cnt = args.verify_ctrl->qsa_batch_sel_coarse_cnt[m];
    const uint32_t last_valid = ((visible_blocks & 15u) != 0u) ? (visible_blocks & 15u) : 16u;
    const uint32_t valid_fine = c_cnt > 0u ? ((c_cnt - 1u) * 16u + last_valid) : 0u;
    const bf16_t* const idx_q = shared_idx_q + m * 512u;
    __builtin_memcpy(s.u.idx_q + tid * 2u, idx_q + tid * 2u, 2u * sizeof(bf16_t));
    lds_barrier();
    uint32_t idx_dt = static_cast<uint32_t>(args.qsa_state.index_dtype);
    asm("" : "+v"(idx_dt));
    uint32_t* const dst_scores = scores_base + static_cast<size_t>(wi) * row_stride;
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t gw = local_cta * 8u + warp;
    const uint32_t gstride = local_grid * 8u;
    uint64_t blk_base =
        (static_cast<uint64_t>(slot) * args.qsa_state.num_qsa_states + ld.state_index) *
        args.qsa_state.max_blocks;
    asm("" : "+v"(blk_base));
    const uint8_t* pooled_layer =
        reinterpret_cast<const uint8_t*>(args.qsa_state.pooled_base) +
        blk_base * (idx_dt == detail::qsa::kQsaIndexBf16 ? 256u : 128u);
    asm("" : "+v"(pooled_layer));
    const uint32_t* const coarse_sel = args.verify_ctrl->qsa_batch_sel_coarse[m];

    for (uint32_t f = gw; f < valid_fine; f += gstride) {
        const uint32_t cg = coarse_sel[f >> 4u];
        const uint32_t blk = (cg << 4u) + (f & 15u);
        uint16_t raw_scale = 0u;
        if (idx_dt == detail::qsa::kQsaIndexInt8Scaled && lane == 0u) {
            const uint16_t* sp = args.qsa_state.pooled_scales_base + blk_base + blk;
            asm("" : "+v"(sp));
            raw_scale = *sp;
        }
        float k0, k1, k2, k3;
        if (idx_dt == detail::qsa::kQsaIndexBf16) {
            const short4_t kv = *reinterpret_cast<const short4_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 256u + lane * 8u);
            k0 = bf16_short(kv[0]);
            k1 = bf16_short(kv[1]);
            k2 = bf16_short(kv[2]);
            k3 = bf16_short(kv[3]);
        } else {
            const uint32_t packed = *reinterpret_cast<const uint32_t*>(
                pooled_layer + static_cast<uint64_t>(blk) * 128u + lane * 4u);
            detail::qsa::qsa_decode_int8_x4(packed, k0, k1, k2, k3);
        }
        float total = 0.0f;
#pragma unroll
        for (uint32_t h = 0u; h < 4u; ++h) {
            short4_t qv;
            __builtin_memcpy(&qv, s.u.idx_q + h * 128u + lane * 4u, sizeof(qv));
            float dot = bf16_short(qv[0]) * k0 + bf16_short(qv[1]) * k1 +
                        bf16_short(qv[2]) * k2 + bf16_short(qv[3]) * k3;
            dot += __shfl_xor(dot, 16u);
            dot += __shfl_xor(dot, 8u);
            dot += __shfl_xor(dot, 4u);
            dot += __shfl_xor(dot, 2u);
            dot += __shfl_xor(dot, 1u);
            total += fmaxf(dot, 0.0f);
        }
        if (lane == 0u) {
            float sc_val = total * args.qsa_scale;
            if (idx_dt == detail::qsa::kQsaIndexInt8Scaled) {
                sc_val *= __half2float(__ushort_as_half(raw_scale));
            }
            dst_scores[f] = sc_val > 0.0f ? __float_as_uint(sc_val) : 0u;
        }
    }
}

template <uint32_t kStageMode, bool kTreeM13 = false>
__device__ __forceinline__ void qsa_multi_cta_topk_wave(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t* scores_base,
    uint32_t row_stride,
    uint32_t* topk_ws,
    uint64_t list_lo,
    uint64_t list_hi,
    uint32_t w0,
    uint32_t wave_n,
    uint32_t k_target,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (wave_n == 0u) return;
    uint32_t* const hist_all = topk_ws;
    uint32_t* const cta_gt = topk_ws + 16u * 2048u;
    uint32_t* const cta_eq = cta_gt + kGrid;
    uint32_t* const row_thresh = cta_eq + kGrid;
    uint32_t* const row_rem = row_thresh + 16u;

    const uint32_t wi = (cta * wave_n) / active_grid();
    const uint32_t cta_begin = (wi * active_grid() + wave_n - 1u) / wave_n;
    const uint32_t cta_end = ((wi + 1u) * active_grid() + wave_n - 1u) / wave_n;
    const uint32_t local_cta = cta - cta_begin;
    const uint32_t local_grid = cta_end - cta_begin;
    const uint32_t m = unpack_qsa_active_m(list_lo, list_hi, w0 + wi);
    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
    const uint32_t complete = kTreeM13 ? tree_m13_base_complete(args) : ((pos + 1u) / args.qsa_compress_ratio);
    const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;

    uint32_t n_items = 0u;
    bool append_partial = false;
    uint32_t partial_id = 0u;
    uint32_t* out_blocks = nullptr;
    uint32_t* out_cnt = nullptr;
    const uint32_t* coarse_sel = nullptr;
    if constexpr (kStageMode == 1u) {
        const uint32_t num_coarse = visible_blocks >> 4u;
        n_items = num_coarse;
        append_partial = ((visible_blocks & 15u) != 0u);
        partial_id = num_coarse;
        out_blocks = args.verify_ctrl->qsa_batch_sel_coarse[m];
        out_cnt = &args.verify_ctrl->qsa_batch_sel_coarse_cnt[m];
    } else if constexpr (kStageMode == 2u) {
        const uint32_t c_cnt = args.verify_ctrl->qsa_batch_sel_coarse_cnt[m];
        const uint32_t last_valid = ((visible_blocks & 15u) != 0u) ? (visible_blocks & 15u) : 16u;
        n_items = c_cnt > 0u ? ((c_cnt - 1u) * 16u + last_valid) : 0u;
        append_partial = (complete < args.qsa_max_blocks);
        partial_id = complete;
        out_blocks = args.verify_ctrl->qsa_batch_sel_blocks[m];
        out_cnt = &args.verify_ctrl->qsa_batch_sel_cnt[m];
        coarse_sel = args.verify_ctrl->qsa_batch_sel_coarse[m];
    } else {
        n_items = visible_blocks;
        append_partial = (complete < args.qsa_max_blocks);
        partial_id = complete;
        out_blocks = args.verify_ctrl->qsa_batch_sel_blocks[m];
        out_cnt = &args.verify_ctrl->qsa_batch_sel_cnt[m];
    }

    const uint32_t* const row_scores = scores_base + static_cast<size_t>(wi) * row_stride;
    uint32_t* const row_hist = hist_all + static_cast<size_t>(wi) * 2048u;

    const uint32_t hist_total = wave_n * 2048u;
    for (uint32_t i = cta * kThreads + tid; i < hist_total; i += active_grid() * kThreads) {
        hist_all[i] = 0u;
    }
    if (local_cta == 0u && tid == 0u) {
        row_thresh[wi] = 0u;
        row_rem[wi] = k_target;
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    {
        for (uint32_t i = tid; i < 2048u; i += kThreads) s.u.sel.hist[i] = 0u;
        lds_barrier();
        for (uint32_t i = local_cta * kThreads + tid; i < n_items; i += local_grid * kThreads) {
            atomicAdd(&s.u.sel.hist[(row_scores[i] >> 20u) & 0x7FFu], 1u);
        }
        lds_barrier();
        for (uint32_t i = tid; i < 2048u; i += kThreads) {
            const uint32_t v = s.u.sel.hist[i];
            if (v != 0u) atomicAdd(&row_hist[i], v);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
        if (local_cta == 0u) {
            qsa_pick_bin_and_zero_ptr(
                row_hist, 2048u, 8u, 20u, k_target, &row_thresh[wi], &row_rem[wi], s, tid);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
    }

    {
        for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
        lds_barrier();
        const uint32_t prefix = row_thresh[wi];
        for (uint32_t i = local_cta * kThreads + tid; i < n_items; i += local_grid * kThreads) {
            const uint32_t bits = row_scores[i];
            if ((bits & 0xFFF00000u) == prefix) {
                atomicAdd(&s.u.sel.hist[(bits >> 10u) & 0x3FFu], 1u);
            }
        }
        lds_barrier();
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            const uint32_t v = s.u.sel.hist[i];
            if (v != 0u) atomicAdd(&row_hist[i], v);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
        if (local_cta == 0u) {
            qsa_pick_bin_and_zero_ptr(
                row_hist, 1024u, 4u, 10u, row_rem[wi], &row_thresh[wi], &row_rem[wi], s, tid);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
    }

    {
        for (uint32_t i = tid; i < 1024u; i += kThreads) s.u.sel.hist[i] = 0u;
        lds_barrier();
        const uint32_t prefix = row_thresh[wi];
        for (uint32_t i = local_cta * kThreads + tid; i < n_items; i += local_grid * kThreads) {
            const uint32_t bits = row_scores[i];
            if ((bits & 0xFFFFFC00u) == prefix) {
                atomicAdd(&s.u.sel.hist[bits & 0x3FFu], 1u);
            }
        }
        lds_barrier();
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            const uint32_t v = s.u.sel.hist[i];
            if (v != 0u) atomicAdd(&row_hist[i], v);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
        if (local_cta == 0u) {
            qsa_pick_bin_and_zero_ptr(
                row_hist, 1024u, 4u, 0u, row_rem[wi], &row_thresh[wi], &row_rem[wi], s, tid);
        }
        grid_barrier(args.ctrl, next_epoch, tid);
    }

    const uint32_t thresh = row_thresh[wi];
    const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(local_cta) * n_items) / local_grid);
    const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(local_cta + 1u) * n_items) / local_grid);
    {
        uint32_t l_gt = 0u, l_eq = 0u;
        for (uint32_t b = b0 + tid; b < b1; b += kThreads) {
            const uint32_t bits = row_scores[b];
            if (bits > thresh) ++l_gt;
            else if (bits == thresh) ++l_eq;
        }
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            l_gt += __shfl_down(l_gt, off, 32);
            l_eq += __shfl_down(l_eq, off, 32);
        }
        if (lane == 0u) {
            s.red[warp] = __uint_as_float(l_gt);
            s.red[8u + warp] = __uint_as_float(l_eq);
        }
        lds_barrier();
        if (warp == 0u) {
            uint32_t wg = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
            uint32_t we = (lane < 8u) ? __float_as_uint(s.red[8u + lane]) : 0u;
#pragma unroll
            for (uint32_t off = 4u; off > 0u; off >>= 1u) {
                wg += __shfl_down(wg, off, 32);
                we += __shfl_down(we, off, 32);
            }
            if (lane == 0u) {
                cta_gt[cta] = wg;
                cta_eq[cta] = we;
            }
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    {
        const uint32_t lg_warps = (local_grid + 31u) / 32u;
        const uint32_t lane = tid & 31u;
        const uint32_t warp = tid >> 5u;
        const uint32_t cg_cnt = (tid < local_grid) ? cta_gt[cta_begin + tid] : 0u;
        const uint32_t ce_cnt = (tid < local_grid) ? cta_eq[cta_begin + tid] : 0u;
        uint32_t wg = cg_cnt, we = ce_cnt;
        if (tid < local_grid) {
#pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t vg = __shfl_up(wg, off, 32);
                const uint32_t ve = __shfl_up(we, off, 32);
                if (lane >= off) { wg += vg; we += ve; }
            }
            if (lane == 31u || tid + 1u == local_grid) {
                s.red[warp] = __uint_as_float(wg);
                s.red[8u + warp] = __uint_as_float(we);
            }
        }
        lds_barrier();
        if (warp == 0u && lane < lg_warps) {
            uint32_t wsg = __float_as_uint(s.red[lane]);
            uint32_t wse = __float_as_uint(s.red[8u + lane]);
#pragma unroll
            for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                const uint32_t vg = __shfl_up(wsg, off, 32);
                const uint32_t ve = __shfl_up(wse, off, 32);
                if (lane >= off) { wsg += vg; wse += ve; }
            }
            s.red[16u + lane] = __uint_as_float(wsg);
            s.red[24u + lane] = __uint_as_float(wse);
        }
        lds_barrier();
        if (tid < local_grid) {
            const uint32_t excl_g =
                ((warp > 0u) ? __float_as_uint(s.red[16u + warp - 1u]) : 0u) + wg - cg_cnt;
            const uint32_t excl_e =
                ((warp > 0u) ? __float_as_uint(s.red[24u + warp - 1u]) : 0u) + we - ce_cnt;
            const uint32_t total_gt = __float_as_uint(s.red[16u + lg_warps - 1u]);
            const uint32_t total_eq = __float_as_uint(s.red[24u + lg_warps - 1u]);
            const uint32_t need = (total_gt < k_target) ? (k_target - total_gt) : 0u;
            if (tid == local_cta) {
                const uint32_t eq_avail = (need > excl_e) ? (need - excl_e) : 0u;
                const uint32_t take_eq = (ce_cnt < eq_avail) ? ce_cnt : eq_avail;
                const uint32_t eq_taken_before = (excl_e < need) ? excl_e : need;
                s.red[32u] = __uint_as_float(excl_g + eq_taken_before);
                s.red[33u] = __uint_as_float(take_eq);
            }
            if (local_cta == 0u && tid == 0u) {
                const uint32_t eq_tot_taken = (total_eq < need) ? total_eq : need;
                uint32_t sel_cnt = total_gt + eq_tot_taken;
                if (sel_cnt > k_target) sel_cnt = k_target;
                if (append_partial && sel_cnt < kQwen4_35bIdxTopK + 1u) {
                    out_blocks[sel_cnt++] = partial_id;
                }
                *out_cnt = sel_cnt;
                if constexpr (kTreeM13 && kStageMode != 1u) {
                    const uint32_t root_pos = args.positions != nullptr ? args.positions[0] : 0u;
                    tree_m13_append_tail_blocks(
                        root_pos, m, args.qsa_compress_ratio, args.qsa_max_blocks, out_blocks, out_cnt);
                }
            }
        }
        lds_barrier();
        uint32_t out_base = __float_as_uint(s.red[32u]);
        uint32_t eq_rem = __float_as_uint(s.red[33u]);
        for (uint32_t chunk = b0; chunk < b1; chunk += kThreads) {
            const uint32_t b = chunk + tid;
            uint32_t is_gt = 0u, is_eq = 0u;
            if (b < b1) {
                const uint32_t bits = row_scores[b];
                is_gt = (bits > thresh) ? 1u : 0u;
                is_eq = (bits == thresh) ? 1u : 0u;
            }
            uint32_t p = (is_gt << 16u) | is_eq;
#pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t v = __shfl_up(p, off, 32);
                if (lane >= off) p += v;
            }
            if (lane == 31u) s.red[warp] = __uint_as_float(p);
            lds_barrier();
            if (warp == 0u) {
                uint32_t ws = (lane < 8u) ? __float_as_uint(s.red[lane]) : 0u;
#pragma unroll
                for (uint32_t off = 1u; off < 8u; off <<= 1u) {
                    const uint32_t v = __shfl_up(ws, off, 32);
                    if (lane >= off) ws += v;
                }
                if (lane < 8u) s.red[8u + lane] = __uint_as_float(ws);
            }
            lds_barrier();
            const uint32_t wbase = (warp > 0u) ? __float_as_uint(s.red[8u + warp - 1u]) : 0u;
            const uint32_t incl = wbase + p;
            const uint32_t excl = incl - ((is_gt << 16u) | is_eq);
            const uint32_t gt_excl = excl >> 16u;
            const uint32_t eq_excl = excl & 0xFFFFu;
            const uint32_t tot = __float_as_uint(s.red[15u]);
            const uint32_t chunk_gt = tot >> 16u;
            const uint32_t chunk_eq = tot & 0xFFFFu;
            const uint32_t chunk_eq_taken = (chunk_eq < eq_rem) ? chunk_eq : eq_rem;
            if ((is_gt != 0u) || (is_eq != 0u && eq_excl < eq_rem)) {
                const uint32_t eq_before_me = (eq_excl < eq_rem) ? eq_excl : eq_rem;
                const uint32_t dst_idx = out_base + gt_excl + eq_before_me;
                if (dst_idx < kQwen4_35bIdxTopK + 1u) {
                    if constexpr (kStageMode == 2u) {
                        out_blocks[dst_idx] = (coarse_sel[b >> 4u] << 4u) | (b & 15u);
                    } else {
                        out_blocks[dst_idx] = b;
                    }
                }
            }
            out_base += chunk_gt + chunk_eq_taken;
            eq_rem -= chunk_eq_taken;
            lds_barrier();
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

__device__ __forceinline__ void rotg4_far_lru_run_batch(
    const Qwen4_35bMegakernelArgs& args,
    uint32_t state_index,
    uint32_t batch_n,
    uint64_t active_lo,
    uint64_t active_hi,
    uint64_t& next_epoch,
    Qwen4VerifySharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const auto& lru = args.far_lru;
    const uint32_t pt = args.rotg4_page_tokens;
    const uint32_t vram_pages =
        args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
    const bool valid_geom = (pt >= 4u) && ((pt & 3u) == 0u) &&
        (args.qsa_compress_ratio == 4u) && (state_index < lru.num_layers);
    const uint32_t bpg = pt >> 2u;
    constexpr uint32_t kRowStride = kQwen4_35bIdxTopK + 1u;
    const uint32_t total_lookups = batch_n * kRowStride;

    if (cta == 0u && tid == 0u) {
        lru.miss_count[0] = 0u;
        if (state_index < lru.num_layers) {
            lru.layer_tick[state_index] = lru.layer_tick[state_index] + 1u;
        }
    }
    for (uint32_t idx = cta * kThreads + tid; idx < total_lookups; idx += active_grid() * kThreads) {
        lru.slot_map[idx] = -1;
        uint16_t set_out = 0xFFFFu;
        if (valid_geom) {
            const uint32_t b = idx / kRowStride;
            const uint32_t sb = idx - b * kRowStride;
            const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
            const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
            if (slot < args.table.max_sequences) {
                const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
                const uint32_t visible_blocks =
                    complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                const bool all_vis = (visible_blocks <= args.qsa_top_k);
                uint32_t sel_cnt = 0u;
                if (all_vis) {
                    sel_cnt = visible_blocks + ((complete < args.qsa_max_blocks) ? 1u : 0u);
                } else if (slot < args.qsa_state.max_sequences) {
                    sel_cnt = args.verify_ctrl->qsa_batch_sel_cnt[m];
                }
                if (sel_cnt > kRowStride) sel_cnt = kRowStride;
                if (sb < sel_cnt) {
                    const uint32_t blk = all_vis
                        ? ((sb < visible_blocks) ? sb : complete)
                        : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                    const uint32_t tok0 = blk * 4u;
                    const uint32_t visible_tok = pos + 1u;
                    if (tok0 + 12u <= visible_tok && tok0 >= args.rotg4_format.sink_tokens) {
                        const uint32_t pg_idx = tok0 / pt;
                        if (pg_idx < args.table.block_table_stride) {
                            const uint32_t* const bt = args.table.block_tables +
                                static_cast<size_t>(slot) * args.table.block_table_stride;
                            const uint32_t phys = bt[pg_idx];
                            if (phys >= vram_pages && phys < args.rotg4_num_pages) {
                                const uint32_t local_pg = phys - vram_pages;
                                if (local_pg < args.rotg4_host_num_pages) {
                                    const uint32_t sub_blk = (tok0 % pt) >> 2u;
                                    const uint32_t phys_blk =
                                        detail::rotg4_far_lru_phys_blk(local_pg, sub_blk, bpg);
                                    const uint32_t ep = args.rotg4_host_page_epoch != nullptr
                                        ? args.rotg4_host_page_epoch[local_pg]
                                        : 1u;
                                    const uint64_t tag = (static_cast<uint64_t>(ep) << 32u) |
                                        static_cast<uint64_t>(phys_blk);
                                    const uint32_t set =
                                        detail::rotg4_far_lru_hash(phys_blk) & (lru.num_sets - 1u);
                                    lru.lookup_tag[idx] = tag;
                                    set_out = static_cast<uint16_t>(set);
                                }
                            }
                        }
                    }
                }
            }
        }
        lru.lookup_set[idx] = set_out;
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    detail::rotg4_far_lru_step_a2(
        lru, state_index, total_lookups, cta, active_grid(), tid,
        s.u.sel.hist, reinterpret_cast<uint32_t*>(s.red));
    grid_barrier(args.ctrl, next_epoch, tid);

    const uint32_t k_slot_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
    detail::rotg4_far_lru_step_b(
        lru, args.k_rotg4_host_pool, args.v_rotg4_host_pool,
        args.rotg4_host_num_pages, pt, args.rotg4_kv_heads, k_slot_bytes,
        state_index, cta, active_grid(), tid);
    grid_barrier(args.ctrl, next_epoch, tid);
}

}
#include "qsa_indexer_batch.h"
namespace shelf::kernel {

template <KVCacheDType kKvDType, uint32_t kTpSize = 1u, bool kQsaWmma = true, bool kSkipPrep = false,
          bool kMcuLocal = false, bool kTreeM13 = false>
__device__ __forceinline__ void run_qsa_core_batch(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    Qwen4VerifySharedMem& s,
    uint64_t& next_epoch,
    uint32_t cta,
    uint32_t tid,
    uint32_t batch_n,
    uint64_t active_lo,
    uint64_t active_hi,
    uint32_t qsa_run_mode = 0u) {

    if (tid == 0u) s.tile = 0u;
    lds_barrier();

    uint8_t* const qsa_u = args.scratch + kQwen4_35bVerifyOffUnion;
    bf16_t* const shared_idx_q = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffIdxQ);
    bf16_t* const shared_q_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffQRot);
    bf16_t* const shared_k_rot = reinterpret_cast<bf16_t*>(args.scratch + kQwen4_35bVerifyQsaSharedOffKRot);
    float* const attn_partials = reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffAttnPartials);
    uint32_t* const qc_base = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffQCodes);
    float* const qs_base = reinterpret_cast<float*>(args.scratch + kQwen4_35bVerifyOffQScales);

    if constexpr (!kSkipPrep) {
    {
        constexpr uint32_t q_heads = kQwen4_35bQHeads / kTpSize;
        constexpr uint32_t kv_heads = (kTpSize == 1u) ? 2u : 1u;
        constexpr uint32_t qk_subs = q_heads + kv_heads;
        constexpr uint32_t p1_subs_legacy = qk_subs + 6u;
        constexpr uint32_t p1_subs_batched = qk_subs + 4u + (kKvDType == KVCacheDType::BF16 ? 1u : 0u);
        const bool batched_runs = (qsa_run_mode != 0u);
        const uint32_t run_tasks = (qsa_run_mode == 1u) ? args.verify_ctrl->run_count : 0u;
        const uint32_t tok_tasks = batch_n * (batched_runs ? p1_subs_batched : p1_subs_legacy);
        const uint32_t p1_tasks = tok_tasks + run_tasks;
        for (uint32_t t = cta; t < p1_tasks; t += active_grid()) {
        if (t < tok_tasks) {
        const uint32_t b = batched_runs ? (t / p1_subs_batched) : (t / p1_subs_legacy);
        const uint32_t sub = t - b * (batched_runs ? p1_subs_batched : p1_subs_legacy);
        const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
        bf16_t* const qproj = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffQproj);
        bf16_t* const k_raw = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffKRaw);
        bf16_t* const v_raw = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffVRaw);
        bf16_t* const idx_qk = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffIdxQk);
        bf16_t* const idx_q = shared_idx_q + m * 512u;
        bf16_t* const q_rot = shared_q_rot + m * 4096u;
        bf16_t* const k_rot = shared_k_rot + m * 512u;

        if (sub < qk_subs) {
            const bool is_k = (sub >= q_heads);
            const uint32_t head = is_k ? (sub - q_heads) : sub;
            const bf16_t* src = is_k ? (k_raw + head * 256u) : (qproj + head * 512u);
            const bf16_t* nw = static_cast<const bf16_t*>(
                args.params[is_k ? ld.p_attn1 : ld.p_attn0].device_ptr);
            bf16_t* dst = (is_k ? k_rot : q_rot) + head * 256u;
            const float x = bf16_ptr(src + tid);
            const float sum_sq = block_reduce_sum_256(x * x, s, tid);
            const float inv = rsqrtf(sum_sq / 256.0f + args.eps);
            const float normed = (x * inv) * (1.0f + bf16_ptr(nw + tid));
            s.red[tid] = normed;
            lds_barrier();
            float y = normed;
            if (tid < 64u) {
                const uint32_t pi = tid < 32u ? tid : (tid - 32u);
                const uint32_t partner = tid < 32u ? (tid + 32u) : (tid - 32u);
                const float c = args.verify_ctrl->qsa_rope_cos[m][pi];
                const float sn = args.verify_ctrl->qsa_rope_sin[m][pi];
                y = tid < 32u ? __fmaf_rn(normed, c, -__fmul_rn(s.red[partner], sn))
                              : __fmaf_rn(normed, c, __fmul_rn(s.red[partner], sn));
            }
            dst[tid] = to_bf16(y);
        } else if (sub < qk_subs + 4u) {
            const uint32_t ih = sub - qk_subs;
            const bf16_t* src = idx_qk + ih * 128u;
            const bf16_t* nw = static_cast<const bf16_t*>(args.params[ld.p_attn2].device_ptr);
            const float x = tid < 128u ? bf16_ptr(src + tid) : 0.0f;
            const float sum_sq = block_reduce_sum_256(x * x, s, tid);
            const float inv = rsqrtf(sum_sq / 128.0f + args.eps);
            const float normed = tid < 128u
                ? __bfloat162float(__float2bfloat16((x * inv) * (1.0f + bf16_ptr(nw + tid))))
                : 0.0f;
            if (tid < 128u) s.red[tid] = normed;
            lds_barrier();
            if (tid < 128u) {
                float y = normed;
                if (tid < 64u) {
                    const uint32_t j = tid & 31u;
                    const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                        ? static_cast<float>(args.rope_inv_freq[j])
                        : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                    const float angle = static_cast<float>(pos) * frequency;
                    const float c = cosf(angle);
                    const float fsn = sinf(angle);
                    y = tid < 32u ? (normed * c - s.red[tid + 32u] * fsn)
                                  : (normed * c + s.red[tid - 32u] * fsn);
                }
                idx_q[ih * 128u + tid] = to_bf16(y);
            }
        } else if (!batched_runs && sub == qk_subs + 4u && slot < args.qsa_state.max_sequences) {
            bf16_t* partial = args.qsa_state.partial_base +
                static_cast<uint64_t>(slot) * args.qsa_state.partial_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.partial_layer_stride;
            uint32_t* pool_cnt_p = args.qsa_state.pool_count_base +
                static_cast<uint64_t>(slot) * args.qsa_state.count_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
            uint32_t* part_cnt_p = args.qsa_state.partial_count_base +
                static_cast<uint64_t>(slot) * args.qsa_state.count_slot_stride +
                static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
            uint32_t part_cnt = *part_cnt_p;
            uint32_t pool_cnt = *pool_cnt_p;
            if (args.qsa_partial_history != nullptr || args.qsa_count_history != nullptr) {
                if (m < args.qsa_history_rows && args.qsa_partial_history != nullptr) {
                    bf16_t* hp = args.qsa_partial_history +
                        static_cast<uint64_t>(ld.state_index) * args.qsa_history_partial_state_stride +
                        static_cast<uint64_t>(m) * args.qsa_compress_ratio * 128u;
                    if (tid < 128u) {
                        for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i) {
                            hp[static_cast<uint64_t>(i) * 128u + tid] =
                                partial[static_cast<uint64_t>(i) * 128u + tid];
                        }
                    }
                }
                if (m < args.qsa_history_rows && tid == 0u && args.qsa_count_history != nullptr) {
                    uint32_t* hcp = args.qsa_count_history +
                        static_cast<uint64_t>(ld.state_index) * args.qsa_history_count_state_stride +
                        static_cast<uint64_t>(m) * 2u;
                    hcp[0] = pool_cnt;
                    hcp[1] = part_cnt;
                }
            }
            const bf16_t* k_in = idx_qk + 512u;
            if (tid < 128u) partial[static_cast<uint64_t>(part_cnt) * 128u + tid] = k_in[tid];
            ++part_cnt;
            __syncthreads();
            if (part_cnt == args.qsa_compress_ratio) {
                float mean = 0.0f;
                if (tid < 128u) {
                    for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i)
                        mean += bf16_ptr(partial + static_cast<uint64_t>(i) * 128u + tid);
                    mean /= static_cast<float>(args.qsa_compress_ratio);
                }
                const float sq = block_reduce_sum_256(mean * mean, s, tid);
                const float inv = detail::qsa::qsa_pooled_key_inv_rms(
                    sq, kQwen4_35bIdxHeadDim, kQsaKeyCacheEps);
                const bf16_t* kw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
                const float k_normed = tid < 128u
                    ? detail::qsa::qsa_pooled_key_norm_elem(mean, inv, kw, tid)
                    : 0.0f;
                if (tid < 128u) s.u.rope.pooled_norm[tid] = k_normed;
                lds_barrier();
                if (pool_cnt < args.qsa_max_blocks) {
                    float val = 0.0f;
                    if (tid < 128u) {
                        if (tid < 64u) {
                            const uint32_t start = pos >= args.qsa_compress_ratio - 1u
                                ? pos - (args.qsa_compress_ratio - 1u) : 0u;
                            const uint32_t j = tid & 31u;
                            const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                                ? static_cast<float>(args.rope_inv_freq[j])
                                : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                            const float angle = static_cast<float>(start) * frequency;
                            const float c = cosf(angle);
                            const float fsn = sinf(angle);
                            val = tid < 32u
                                ? (s.u.rope.pooled_norm[tid] * c - s.u.rope.pooled_norm[tid + 32u] * fsn)
                                : (s.u.rope.pooled_norm[tid] * c + s.u.rope.pooled_norm[tid - 32u] * fsn);
                        } else {
                            val = k_normed;
                        }
                    }
                    qsa_mk_store_pooled_block(args.qsa_state, slot, ld.state_index, pool_cnt, val, s, tid);
                    ++pool_cnt;
                    qsa_mk_update_coarse_block(args.qsa_state, slot, ld.state_index, pool_cnt, tid);
                }
                part_cnt = 0u;
            }
            if (tid == 0u) {
                *part_cnt_p = part_cnt;
                *pool_cnt_p = pool_cnt;
            }
        } else if constexpr (kKvDType == KVCacheDType::BF16) {
            const uint32_t v_sub = batched_runs ? (qk_subs + 4u) : (qk_subs + 5u);
            if (sub == v_sub && slot < args.table.max_sequences) {
                const uint32_t page_tokens = args.kv_bf16.page_tokens;
                const uint32_t pg_idx = pos / page_tokens;
                const uint32_t phys = pg_idx < args.table.block_table_stride
                    ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                    : args.kv_bf16.num_pages;
                if (phys < args.kv_bf16.num_pages) {
                    const size_t tok_off = static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                        static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                        static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token;
                    for (uint32_t kh = 0u; kh < kv_heads; ++kh) {
                        args.kv_bf16.v_pool[tok_off + kh * 256u + tid] = v_raw[kh * 256u + tid];
                    }
                }
            }
        }
        } else {
            const uint32_t r_idx = t - tok_tasks;
            const uint32_t m_beg = args.verify_ctrl->run_begin[r_idx];
            const uint32_t m_len = args.verify_ctrl->run_len[r_idx];
            const uint32_t run_slot = args.slots != nullptr ? args.slots[m_beg] : 0u;
            if (run_slot < args.qsa_state.max_sequences) {
                bf16_t* partial = args.qsa_state.partial_base +
                    static_cast<uint64_t>(run_slot) * args.qsa_state.partial_slot_stride +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_state.partial_layer_stride;
                uint32_t* pool_cnt_p = args.qsa_state.pool_count_base +
                    static_cast<uint64_t>(run_slot) * args.qsa_state.count_slot_stride +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
                uint32_t* part_cnt_p = args.qsa_state.partial_count_base +
                    static_cast<uint64_t>(run_slot) * args.qsa_state.count_slot_stride +
                    static_cast<uint64_t>(ld.state_index) * args.qsa_state.count_layer_stride;
                uint32_t part_cnt = *part_cnt_p;
                uint32_t pool_cnt = *pool_cnt_p;
                for (uint32_t k_i = 0u; k_i < m_len; ++k_i) {
                    const uint32_t m = m_beg + k_i;
                    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                    uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
                    const bf16_t* const idx_qk =
                        reinterpret_cast<const bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffIdxQk);
                    if (args.qsa_partial_history != nullptr || args.qsa_count_history != nullptr) {
                        if (m < args.qsa_history_rows && args.qsa_partial_history != nullptr) {
                            bf16_t* hp = args.qsa_partial_history +
                                static_cast<uint64_t>(ld.state_index) * args.qsa_history_partial_state_stride +
                                static_cast<uint64_t>(m) * args.qsa_compress_ratio * 128u;
                            if (tid < 128u) {
                                for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i) {
                                    hp[static_cast<uint64_t>(i) * 128u + tid] =
                                        partial[static_cast<uint64_t>(i) * 128u + tid];
                                }
                            }
                        }
                        if (m < args.qsa_history_rows && tid == 0u && args.qsa_count_history != nullptr) {
                            uint32_t* hcp = args.qsa_count_history +
                                static_cast<uint64_t>(ld.state_index) * args.qsa_history_count_state_stride +
                                static_cast<uint64_t>(m) * 2u;
                            hcp[0] = pool_cnt;
                            hcp[1] = part_cnt;
                        }
                    }
                    const bf16_t* k_in = idx_qk + 512u;
                    if (tid < 128u) partial[static_cast<uint64_t>(part_cnt) * 128u + tid] = k_in[tid];
                    ++part_cnt;
                    __syncthreads();
                    if (part_cnt == args.qsa_compress_ratio) {
                        float mean = 0.0f;
                        if (tid < 128u) {
                            for (uint32_t i = 0u; i < args.qsa_compress_ratio; ++i)
                                mean += bf16_ptr(partial + static_cast<uint64_t>(i) * 128u + tid);
                            mean /= static_cast<float>(args.qsa_compress_ratio);
                        }
                        const float sq = block_reduce_sum_256(mean * mean, s, tid);
                        const float inv = detail::qsa::qsa_pooled_key_inv_rms(
                            sq, kQwen4_35bIdxHeadDim, kQsaKeyCacheEps);
                        const bf16_t* kw = static_cast<const bf16_t*>(args.params[ld.p_attn3].device_ptr);
                        const float k_normed = tid < 128u
                            ? detail::qsa::qsa_pooled_key_norm_elem(mean, inv, kw, tid)
                            : 0.0f;
                        if (tid < 128u) s.u.rope.pooled_norm[tid] = k_normed;
                        lds_barrier();
                        if (pool_cnt < args.qsa_max_blocks) {
                            float val = 0.0f;
                            if (tid < 128u) {
                                if (tid < 64u) {
                                    const uint32_t start = pos >= args.qsa_compress_ratio - 1u
                                        ? pos - (args.qsa_compress_ratio - 1u) : 0u;
                                    const uint32_t j = tid & 31u;
                                    const float frequency = args.rope_has_inv_freq && args.rope_inv_freq != nullptr
                                        ? static_cast<float>(args.rope_inv_freq[j])
                                        : powf(args.rope_theta, -2.0f * static_cast<float>(j) / 64.0f);
                                    const float angle = static_cast<float>(start) * frequency;
                                    const float c = cosf(angle);
                                    const float fsn = sinf(angle);
                                    val = tid < 32u
                                        ? (s.u.rope.pooled_norm[tid] * c - s.u.rope.pooled_norm[tid + 32u] * fsn)
                                        : (s.u.rope.pooled_norm[tid] * c + s.u.rope.pooled_norm[tid - 32u] * fsn);
                                } else {
                                    val = k_normed;
                                }
                            }
                            qsa_mk_store_pooled_block(args.qsa_state, run_slot, ld.state_index, pool_cnt, val, s, tid);
                            ++pool_cnt;
                            qsa_mk_update_coarse_block(args.qsa_state, run_slot, ld.state_index, pool_cnt, tid);
                        }
                        part_cnt = 0u;
                    }
                    if (k_i + 1u < m_len) lds_barrier();
                }
                if (tid == 0u) {
                    *part_cnt_p = part_cnt;
                    *pool_cnt_p = pool_cnt;
                }
            }
        }
        if (t + active_grid() < p1_tasks) lds_barrier();
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    uint64_t ts_lo = 0ull, ts_hi = 0ull;
    uint32_t ts_cnt = 0u, ts_max_coarse = 0u;
    uint64_t os_lo = 0ull, os_hi = 0ull;
    uint32_t os_cnt = 0u, os_max_vis = 0u;
    for (uint32_t b = 0u; b < batch_n; ++b) {
        const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
        const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
        if (visible_blocks > args.qsa_top_k && slot < args.qsa_state.max_sequences) {
            const uint64_t mv = static_cast<uint64_t>(m);
            const uint32_t num_coarse = visible_blocks >> 4u;
            const bool use_ts =
                (args.qsa_two_stage != 0u) &&
                (args.qsa_state.coarse_base != nullptr) &&
                (visible_blocks >= args.qsa_two_stage_min_blocks) &&
                (num_coarse > args.qsa_coarse_top_m) &&
                (num_coarse <= args.qsa_state.max_coarse_blocks);
            if (use_ts) {
                if (ts_cnt < 8u) ts_lo |= mv << (ts_cnt * 8u);
                else ts_hi |= mv << ((ts_cnt - 8u) * 8u);
                ++ts_cnt;
                if (num_coarse > ts_max_coarse) ts_max_coarse = num_coarse;
            } else {
                if (os_cnt < 8u) os_lo |= mv << (os_cnt * 8u);
                else os_hi |= mv << ((os_cnt - 8u) * 8u);
                ++os_cnt;
                if (visible_blocks > os_max_vis) os_max_vis = visible_blocks;
            }
        }
    }
    constexpr size_t kYprimeFloats = static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u;
    uint32_t* const yprime_u32 = reinterpret_cast<uint32_t*>(args.scratch + kQwen4_35bVerifyOffYprime);
    uint32_t* const topk_ws = reinterpret_cast<uint32_t*>(attn_partials);
    const uint32_t ts_row_stride = (ts_max_coarse + 31u) & ~31u;
    const uint32_t ts_wave_cap = (ts_cnt > 0u && ts_row_stride > 0u && ts_row_stride <= kYprimeFloats)
        ? static_cast<uint32_t>(kYprimeFloats / ts_row_stride)
        : 0u;
    const uint32_t ts_wave0_n = (ts_wave_cap > 0u)
        ? (ts_cnt < ts_wave_cap ? ts_cnt : ts_wave_cap)
        : (ts_cnt > 0u && args.qsa_scores != nullptr ? 1u : 0u);
    uint32_t* const ts_scores_buf = (ts_wave_cap > 0u)
        ? yprime_u32
        : reinterpret_cast<uint32_t*>(args.qsa_scores);

    const uint32_t os_row_stride = (os_max_vis + 31u) & ~31u;
    const uint32_t os_wave_cap = (os_cnt > 0u && os_row_stride > 0u && os_row_stride <= kYprimeFloats)
        ? static_cast<uint32_t>(kYprimeFloats / os_row_stride)
        : 0u;
    const uint32_t os_wave0_n = (os_wave_cap > 0u)
        ? (os_cnt < os_wave_cap ? os_cnt : os_wave_cap)
        : (os_cnt > 0u && args.qsa_scores != nullptr ? 1u : 0u);
    uint32_t* const os_scores_buf = (os_wave_cap > 0u)
        ? yprime_u32
        : reinterpret_cast<uint32_t*>(args.qsa_scores);
    const bool overlap_ts = (ts_wave0_n > 0u);
    const bool overlap_os = (!overlap_ts && os_wave0_n > 0u);
    const uint32_t kv_ctas = batch_n * (kTpSize > 1u ? 1u : 2u);

    if (cta < kv_ctas) {
        constexpr bool kSingleKv = (kTpSize > 1u);
        const uint32_t b = kSingleKv ? cta : (cta >> 1u);
        const uint32_t kv_head = kSingleKv ? 0u : (cta & 1u);
        const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        if (slot < args.table.max_sequences) {
            uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
            const bf16_t* const v_raw = reinterpret_cast<const bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffVRaw);
            const bf16_t* const k_rot = shared_k_rot + m * 512u;
            if constexpr (kKvDType == KVCacheDType::BF16) {
                const uint32_t page_tokens = args.kv_bf16.page_tokens;
                const uint32_t pg_idx = pos / page_tokens;
                const uint32_t phys = pg_idx < args.table.block_table_stride
                    ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + pg_idx]
                    : args.kv_bf16.num_pages;
                if (phys < args.kv_bf16.num_pages) {
                    const size_t tok_off =
                        static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                        static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                        static_cast<size_t>(pos % page_tokens) * args.kv_bf16.elems_per_token +
                        kv_head * 256u;
                    args.kv_bf16.k_pool[tok_off + tid] = k_rot[kv_head * 256u + tid];
                }
            } else {
                const uint32_t page_tokens = args.rotg4_page_tokens;
                const uint32_t logical = pos / page_tokens;
                const uint32_t tok_in_pg = pos % page_tokens;
                const uint32_t phys = (logical < args.table.block_table_stride)
                    ? args.table.block_tables[static_cast<size_t>(slot) * args.table.block_table_stride + logical]
                    : args.rotg4_num_pages;
                if (phys < args.rotg4_num_pages) {
                    const uint32_t warp = tid >> 5u;
                    const uint32_t lane = tid & 31u;
                    bool is_host = false;
                    const uint64_t global_vec = rotg4_tiered_gvec(
                        args, ld.state_index, phys, page_tokens, tok_in_pg, kv_head, is_host);
                    uint32_t sid = 0xFFFFFFFFu;
                    if (args.rotg4_format.sink_tokens > 0u && pos < args.rotg4_format.sink_tokens &&
                        args.rotg4_page_sink_ids != nullptr && args.rotg4_sink_slots > 0u &&
                        tok_in_pg < args.rotg4_sink_slot_tokens) {
                        sid = args.rotg4_page_sink_ids[phys];
                    }
                    if (is_host && tid == 0u && args.far_lru.num_sets != 0u) {
                        const uint32_t vram_pages = args.rotg4_vram_num_pages != 0u
                            ? args.rotg4_vram_num_pages
                            : args.rotg4_num_pages;
                        detail::rotg4_far_lru_invalidate_host_blk<GlobalPtr<uint64_t>>(
                            args.far_lru, ld.state_index, phys - vram_pages, tok_in_pg, page_tokens);
                    }
                    if (warp < 2u) {
                        const bool is_k = (warp == 0u);
                        float x[8];
                        const bf16_t* src = (is_k ? k_rot : v_raw) + kv_head * 256u + lane * 8u;
                        const uint32_t salt = is_k ? rot::kSaltKQ : rot::kSaltVO;
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            x[j] = fminf(65504.0f, fmaxf(-65504.0f, bf16_ptr(src + j))) *
                                rot::sign_of((lane + s.tile) * 8u + j, salt);
                        rot::wht32_warp(x, lane);
#pragma unroll
                        for (uint32_t j = 0u; j < 8u; ++j)
                            x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
                        if (sid < args.rotg4_sink_slots && args.k_rotg4_sink_pool_mut != nullptr &&
                            args.v_rotg4_sink_pool_mut != nullptr) {
                            const uint64_t soff =
                                (static_cast<uint64_t>(ld.state_index) * args.rotg4_sink_slots + sid) *
                                    args.rotg4_sink_slot_tokens * args.rotg4_kv_heads * 256u +
                                (static_cast<uint64_t>(tok_in_pg) * args.rotg4_kv_heads + kv_head) * 256u +
                                lane * 8u;
                            uint16_t* dst = (is_k ? args.k_rotg4_sink_pool_mut : args.v_rotg4_sink_pool_mut) + soff;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j)
                                dst[j] = __half_as_ushort(__float2half(x[j]));
                        } else {
                            const uint32_t k_bytes = (args.rotg4_format.k_bits == 5u) ? 168u : 136u;
                            uint8_t* slot_ptr = is_k
                                ? ((is_host ? args.k_rotg4_host_pool_mut : args.k_rotg4_pool_mut) + global_vec * k_bytes)
                                : ((is_host ? args.v_rotg4_host_pool_mut : args.v_rotg4_pool_mut) + global_vec * 136u);
                            const uint32_t bits = is_k ? args.rotg4_format.k_bits : 4u;
                            const uint32_t g = lane >> 2u;
                            float sq = 0.0f, amax = 0.0f;
#pragma unroll
                            for (uint32_t j = 0u; j < 8u; ++j) {
                                sq += x[j] * x[j];
                                amax = fmaxf(amax, fabsf(x[j]));
                            }
                            const float rms_g = sqrtf(rot::sub4_sum(sq) * (1.0f / 32.0f) + 1e-12f);
                            const float amax_g = rot::sub4_max(amax);
                            constexpr float kGaussCands[4] = {0.84f, 0.96f, 1.09f, 1.22f};
                            uint32_t p4 = 0u, m8 = 0u;
                            uint32_t final_rg = 0u, final_mode = 0u;
                            uint16_t final_h16 = 0u;
                            if (bits == 5u) {
                                float best_s = 0.0f, best_score = -1.0f;
                                if (amax_g > 0.0f) {
                                    for (int ci = 0; ci < 4; ++ci) {
                                        const float s0 = kGaussCands[ci] * rms_g;
                                        const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                        float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const uint32_t code = rot::nearest_g5(x[j] * inv_s);
                                            const float qv = rot::kG5F32[code];
                                            xc += x[j] * qv;
                                            cc += qv * qv;
                                        }
                                        xc = rot::sub4_sum(xc);
                                        cc = rot::sub4_sum(cc);
                                        const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                        const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                        if (sc_val > best_score) { best_score = sc_val; best_s = s1; }
                                    }
                                }
                                const float sv = rot::groups_max(best_s);
                                const __half hv = __float2half(fminf(sv, 65504.0f));
                                const float svq = __half2float(hv);
                                uint32_t rg = 0u;
                                if (svq > 0.0f) {
                                    const int r = static_cast<int>(lrintf(63.0f * (best_s / svq)));
                                    rg = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                                }
                                final_rg = rg;
                                final_mode = 0u;
                                final_h16 = static_cast<uint16_t>(__half_as_ushort(hv) & 0x7FFFu);
                                const float fscale = svq * (static_cast<float>(rg) * rot::kInv63);
                                const float invf = 1.0f / fmaxf(fscale, 1e-12f);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t c = rot::nearest_g5(x[j] * invf);
                                    p4 |= (c & 0xFu) << (j * 4u);
                                    m8 |= ((c >> 4u) & 1u) << j;
                                }
                            } else {
                                float best_s0 = 0.0f, best_sc0 = -1.0f;
                                if (amax_g > 0.0f) {
                                    for (int ci = 0; ci < 4; ++ci) {
                                        const float s0 = kGaussCands[ci] * rms_g;
                                        const float inv_s = 1.0f / fmaxf(s0, 1e-12f);
                                        float xc = 0.0f, cc = 0.0f;
#pragma unroll
                                        for (uint32_t j = 0u; j < 8u; ++j) {
                                            const uint32_t c = rot::nearest_g4(x[j] * inv_s);
                                            const float qv = rot::kG4F32[c];
                                            xc += x[j] * qv;
                                            cc += qv * qv;
                                        }
                                        xc = rot::sub4_sum(xc);
                                        cc = rot::sub4_sum(cc);
                                        const float s1 = (cc > 0.0f && xc > 0.0f) ? (xc / cc) : s0;
                                        const float sc_val = cc > 0.0f ? (xc * xc) / cc : 0.0f;
                                        if (sc_val > best_sc0) { best_sc0 = sc_val; best_s0 = s1; }
                                    }
                                }
                                const float sv0 = rot::groups_max(best_s0);
                                const __half hv0 = __float2half(fminf(sv0, 65504.0f));
                                const float sv0q = __half2float(hv0);
                                uint32_t rg0 = 0u;
                                if (sv0q > 0.0f) {
                                    const int r = static_cast<int>(lrintf(63.0f * (best_s0 / sv0q)));
                                    rg0 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                                }
                                const float sq0 = sv0q * (static_cast<float>(rg0) * rot::kInv63);
                                const float inv0 = 1.0f / fmaxf(sq0, 1e-12f);
                                float err0 = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t c = rot::nearest_g4(x[j] * inv0);
                                    const float d = x[j] - rot::kG4F32[c] * sq0;
                                    err0 += d * d;
                                }
                                err0 = rot::groups_sum(rot::sub4_sum(err0));

                                const float s1 = amax_g / rot::kMidRiseMaxF32;
                                const float sv1 = rot::groups_max(s1);
                                const __half hv1 = __float2half(fminf(sv1, 65504.0f));
                                const float sv1q = __half2float(hv1);
                                uint32_t rg1 = 0u;
                                if (sv1q > 0.0f) {
                                    const int r = static_cast<int>(lrintf(63.0f * (s1 / sv1q)));
                                    rg1 = static_cast<uint32_t>(r < 0 ? 0 : (r > 63 ? 63 : r));
                                }
                                const float step1 = (sv1q * (static_cast<float>(rg1) * rot::kInv63)) * rot::kInv55;
                                const float inv1 = 1.0f / fmaxf(step1, 1e-12f);
                                float err1 = 0.0f;
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t c = rot::nearest_m4(x[j] * inv1);
                                    const float d = x[j] - (2.0f * static_cast<float>(c) - 15.0f) * step1;
                                    err1 += d * d;
                                }
                                err1 = rot::groups_sum(rot::sub4_sum(err1));
                                const bool use_mr = (err1 < err0);
                                final_mode = use_mr ? 1u : 0u;
                                final_rg = use_mr ? rg1 : rg0;
                                final_h16 = static_cast<uint16_t>(__half_as_ushort(use_mr ? hv1 : hv0) & 0x7FFFu);
                                const float fscale = use_mr ? step1 : sq0;
                                const float invf = 1.0f / fmaxf(fscale, 1e-12f);
#pragma unroll
                                for (uint32_t j = 0u; j < 8u; ++j) {
                                    const uint32_t c = use_mr ? rot::nearest_m4(x[j] * invf)
                                                              : rot::nearest_g4(x[j] * invf);
                                    p4 |= (c & 0xFu) << (j * 4u);
                                }
                            }
                            reinterpret_cast<uint32_t*>(slot_ptr)[lane] = p4;
                            if (bits == 5u) {
                                const uint32_t sub_l = lane & 3u;
                                uint32_t mw = m8 << (sub_l * 8u);
                                mw |= __shfl_xor(mw, 1, 32);
                                mw |= __shfl_xor(mw, 2, 32);
                                if (sub_l == 0u) reinterpret_cast<uint32_t*>(slot_ptr + 128u)[g] = mw;
                            }
                            const uint64_t rc = ((lane & 3u) == 0u)
                                ? (static_cast<uint64_t>(final_rg & 0x3Full) << (g * 6u)) : 0ull;
                            uint32_t rlo = static_cast<uint32_t>(rc), rhi = static_cast<uint32_t>(rc >> 32u);
                            rlo |= __shfl_xor(rlo, 4, 32); rlo |= __shfl_xor(rlo, 8, 32); rlo |= __shfl_xor(rlo, 16, 32);
                            rhi |= __shfl_xor(rhi, 4, 32); rhi |= __shfl_xor(rhi, 8, 32); rhi |= __shfl_xor(rhi, 16, 32);
                            if (lane == 0u) {
                                const uint64_t hdr = static_cast<uint64_t>(final_h16) |
                                    (static_cast<uint64_t>(final_mode & 1u) << 15u) |
                                    ((static_cast<uint64_t>(rlo) | (static_cast<uint64_t>(rhi) << 32u)) << 16u);
                                rot::store_rotg4_hdr(slot_ptr, bits == 5u ? 168u : 136u, hdr);
                            }
                        }
                    }
                }
            }
        }
    } else if (overlap_ts) {
        qsa_coarse_score_rows_parallel(
            args, ld, shared_idx_q, ts_scores_buf, ts_row_stride,
            ts_lo, ts_hi, 0u, ts_wave0_n,
            cta - kv_ctas, active_grid() - kv_ctas, s, tid);
    } else if (overlap_os) {
        qsa_score_grouped_rows_parallel(
            args, ld, shared_idx_q, os_scores_buf, os_row_stride,
            os_lo, os_hi, 0u, os_wave0_n,
            cta - kv_ctas, active_grid() - kv_ctas, s, tid);
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    if (ts_wave0_n > 0u) {
        const uint32_t top_m = args.qsa_coarse_top_m < kQwen4_35bIdxTopK
            ? args.qsa_coarse_top_m
            : kQwen4_35bIdxTopK;
        qsa_multi_cta_topk_wave<1u>(
            args, ts_scores_buf, ts_row_stride, topk_ws,
            ts_lo, ts_hi, 0u, ts_wave0_n, top_m, next_epoch, s, cta, tid);

        const uint32_t ts_step = ts_wave_cap > 0u ? ts_wave_cap : 1u;
        for (uint32_t w0 = ts_wave0_n; w0 < ts_cnt; w0 += ts_step) {
            const uint32_t wn = (ts_cnt - w0) < ts_step ? (ts_cnt - w0) : ts_step;
            qsa_coarse_score_rows_parallel(
                args, ld, shared_idx_q, ts_scores_buf, ts_row_stride,
                ts_lo, ts_hi, w0, wn, cta, active_grid(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            qsa_multi_cta_topk_wave<1u>(
                args, ts_scores_buf, ts_row_stride, topk_ws,
                ts_lo, ts_hi, w0, wn, top_m, next_epoch, s, cta, tid);
        }

        const uint32_t fine_row_stride = (((top_m + 1u) * 16u) + 31u) & ~31u;
        qsa_fine_score_rows_parallel(
            args, ld, shared_idx_q, yprime_u32, fine_row_stride,
            ts_lo, ts_hi, 0u, ts_cnt, cta, active_grid(), s, tid);
        grid_barrier(args.ctrl, next_epoch, tid);
        qsa_multi_cta_topk_wave<2u>(
            args, yprime_u32, fine_row_stride, topk_ws,
            ts_lo, ts_hi, 0u, ts_cnt, args.qsa_top_k, next_epoch, s, cta, tid);
    }

    if (os_wave0_n > 0u) {
        if (!overlap_os) {
            qsa_score_grouped_rows_parallel(
                args, ld, shared_idx_q, os_scores_buf, os_row_stride,
                os_lo, os_hi, 0u, os_wave0_n, cta, active_grid(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
        }
        if (os_max_vis > 4096u || (os_max_vis > 2048u && os_wave0_n < 2u)) {
            qsa_multi_cta_topk_wave<0u>(
                args, os_scores_buf, os_row_stride, topk_ws,
                os_lo, os_hi, 0u, os_wave0_n, args.qsa_top_k, next_epoch, s, cta, tid);
        } else {
            if (cta < os_wave0_n) {
                const uint32_t m = unpack_qsa_active_m(os_lo, os_hi, cta);
                const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
                const uint32_t visible_blocks =
                    complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                const uint32_t* const row_scores = os_scores_buf + static_cast<size_t>(cta) * os_row_stride;
                qsa_cta_local_topk_fast<true>(
                    row_scores, visible_blocks, complete, args.qsa_max_blocks, args.qsa_top_k,
                    args.verify_ctrl->qsa_batch_sel_blocks[m],
                    &args.verify_ctrl->qsa_batch_sel_cnt[m], s, tid);
            }
            grid_barrier(args.ctrl, next_epoch, tid);
        }

        const uint32_t step = os_wave_cap > 0u ? os_wave_cap : 1u;
        for (uint32_t w0 = os_wave0_n; w0 < os_cnt; w0 += step) {
            const uint32_t wn = (os_cnt - w0) < step ? (os_cnt - w0) : step;
            qsa_score_grouped_rows_parallel(
                args, ld, shared_idx_q, os_scores_buf, os_row_stride,
                os_lo, os_hi, w0, wn, cta, active_grid(), s, tid);
            grid_barrier(args.ctrl, next_epoch, tid);
            if (os_max_vis > 4096u || (os_max_vis > 2048u && wn < 2u)) {
                qsa_multi_cta_topk_wave<0u>(
                    args, os_scores_buf, os_row_stride, topk_ws,
                    os_lo, os_hi, w0, wn, args.qsa_top_k, next_epoch, s, cta, tid);
            } else {
                if (cta < wn) {
                    const uint32_t m = unpack_qsa_active_m(os_lo, os_hi, w0 + cta);
                    const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
                    const uint32_t complete = (pos + 1u) / args.qsa_compress_ratio;
                    const uint32_t visible_blocks =
                        complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
                    const uint32_t* const row_scores =
                        os_scores_buf + static_cast<size_t>(cta) * os_row_stride;
                    qsa_cta_local_topk_fast<true>(
                        row_scores, visible_blocks, complete, args.qsa_max_blocks, args.qsa_top_k,
                        args.verify_ctrl->qsa_batch_sel_blocks[m],
                        &args.verify_ctrl->qsa_batch_sel_cnt[m], s, tid);
                }
                grid_barrier(args.ctrl, next_epoch, tid);
            }
        }
    }
    }

    if constexpr (!kMcuLocal && kKvDType != KVCacheDType::BF16) {
        if (args.far_lru.num_sets != 0u && args.k_rotg4_host_pool != nullptr) {
            rotg4_far_lru_run_batch(
                args, ld.state_index, batch_n, active_lo, active_hi,
                next_epoch, s, cta, tid);
        }
    }

    constexpr bool kSingleKvAttn = (kTpSize > 1u);
    constexpr uint32_t kv_heads_attn = kSingleKvAttn ? 1u : 2u;
    constexpr uint32_t kQPerKvAttn = (kTpSize == 4u) ? 4u : 8u;
    static_assert(kQwen4_35bVerifyQsaTileM > 0u && kQwen4_35bVerifyQsaTileM * kv_heads_attn <= kGrid);
    static_assert(kGrid <= kQwen4_35bVerifyAttnPartialSlots);
    static_assert(kQwen4_35bVerifyOffAttnPartials +
                      kQwen4_35bVerifyAttnPartialSlots * 8u * kRotG4PartialFloats * sizeof(float) <=
                  kQwen4_35bVerifyTotalFixedScratchBytes);
    const uint32_t head_groups = batch_n * kv_heads_attn;
    const float attn_scale = 1.0f / sqrtf(256.0f);
    for (uint32_t vcta = cta; vcta < kGrid; vcta += active_grid()) {
        const QsaPhysSplit ps = qsa_phys_split(head_groups, vcta, kGrid);
        const uint32_t q_sp = ps.group;
        const uint32_t split = ps.split;
        const uint32_t my_splits = ps.splits;
        const uint32_t b = kSingleKvAttn ? q_sp : (q_sp >> 1u);
        const uint32_t kv_head = kSingleKvAttn ? 0u : (q_sp & 1u);
        const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
        const uint32_t slot = args.slots != nullptr ? args.slots[m] : 0u;
        const uint32_t pos = args.positions != nullptr ? args.positions[m] : m;
        const bf16_t* const q_rot = shared_q_rot + m * 4096u;
        const uint32_t root_pos = args.positions != nullptr ? args.positions[0] : 0u;
        const uint32_t complete = kTreeM13
            ? (root_pos / args.qsa_compress_ratio)
            : ((pos + 1u) / args.qsa_compress_ratio);
        const uint32_t visible_blocks = complete < args.qsa_max_blocks ? complete : args.qsa_max_blocks;
        const bool all_vis = (visible_blocks <= args.qsa_top_k);
        uint32_t sel_cnt = 0u;
        if (all_vis) {
            if constexpr (kTreeM13) {
                uint32_t tb[3];
                const uint32_t tcnt = tree_m13_tail_blocks(
                    root_pos, m, args.qsa_compress_ratio, args.qsa_max_blocks, tb);
                sel_cnt = visible_blocks + tcnt;
            } else {
                sel_cnt = visible_blocks + ((complete < args.qsa_max_blocks) ? 1u : 0u);
            }
        } else if (slot < args.qsa_state.max_sequences) {
            sel_cnt = args.verify_ctrl->qsa_batch_sel_cnt[m];
        }
        constexpr uint32_t kMaxSel = kTreeM13 ? (kQwen4_35bIdxTopK + 3u) : (kQwen4_35bIdxTopK + 1u);
        if (sel_cnt > kMaxSel) sel_cnt = kMaxSel;
        const uint32_t visible_tok = pos + 1u;
        const bool slot_valid = (slot < args.table.max_sequences);
        const uint32_t sb_begin = (split * sel_cnt) / my_splits;
        const uint32_t sb_end = ((split + 1u) * sel_cnt) / my_splits;

        if constexpr (kKvDType == KVCacheDType::BF16) {
            const uint32_t warp = tid >> 5u;
            const uint32_t lane = tid & 31u;
            if (warp < kQPerKvAttn) {
            const uint32_t qh = kv_head * kQPerKvAttn + warp;
            float* dst = attn_partials +
                (static_cast<size_t>(vcta) * 8u + warp) * kRotG4PartialFloats;
            if (!slot_valid || sb_begin >= sb_end) {
                if (lane == 0u) { dst[0] = -1e30f; dst[1] = 0.0f; }
            } else {
                float q_reg[8];
                const bf16_t* q_ptr = q_rot + qh * 256u + lane * 8u;
#pragma unroll
                for (uint32_t d = 0u; d < 8u; ++d) q_reg[d] = bf16_ptr(q_ptr + d) * attn_scale;
                const uint32_t pt = args.kv_bf16.page_tokens;
                const bool pt_pow2 = (pt > 0u) && ((pt & (pt - 1u)) == 0u);
                const uint32_t pt_shift = pt_pow2 ? (__ffs(pt) - 1u) : 0u;
                const uint32_t pt_mask = pt - 1u;
                const uint32_t* bt = args.table.block_tables +
                    static_cast<size_t>(slot) * args.table.block_table_stride;
                float o_reg[8]{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                float m_run = -1e30f;
                float l_run = 0.0f;
                for (uint32_t sb = sb_begin; sb < sb_end; ++sb) {
                    const uint32_t blk = all_vis
                        ? (kTreeM13
                               ? tree_m13_all_vis_blk(
                                     root_pos, m, args.qsa_compress_ratio, args.qsa_max_blocks, visible_blocks, sb)
                               : ((sb < visible_blocks) ? sb : complete))
                        : args.verify_ctrl->qsa_batch_sel_blocks[m][sb];
                    const uint32_t tok0 = blk * args.qsa_compress_ratio;
                    if (tok0 >= visible_tok) continue;
                    const uint32_t cells = (visible_tok - tok0 < args.qsa_compress_ratio)
                        ? (visible_tok - tok0) : args.qsa_compress_ratio;
                    for (uint32_t c = 0u; c < cells; ++c) {
                        const uint32_t k_idx = tok0 + c;
                        if constexpr (kTreeM13) {
                            if (!tree_m13_kpos_visible(root_pos, m, k_idx)) continue;
                        }
                        const uint32_t pg_idx = pt_pow2 ? (k_idx >> pt_shift) : (k_idx / pt);
                        const uint32_t tok_in_pg = pt_pow2 ? (k_idx & pt_mask) : (k_idx % pt);
                        const uint32_t phys = pg_idx < args.table.block_table_stride
                            ? bt[pg_idx] : args.kv_bf16.num_pages;
                        if (phys >= args.kv_bf16.num_pages) continue;
                        const size_t base =
                            static_cast<size_t>(ld.state_index) * args.kv_bf16.elems_per_layer +
                            static_cast<size_t>(phys) * args.kv_bf16.elems_per_page +
                            static_cast<size_t>(tok_in_pg) * args.kv_bf16.elems_per_token +
                            kv_head * 256u + lane * 8u;
                        const uint4 kw = *reinterpret_cast<const uint4*>(args.kv_bf16.k_pool + base);
                        const short* kp = reinterpret_cast<const short*>(&kw);
                        float dot = 0.0f;
#pragma unroll
                        for (uint32_t d = 0u; d < 8u; ++d) dot += q_reg[d] * bf16_short(kp[d]);
#pragma unroll
                        for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off);

                        const float m_new = fmaxf(m_run, dot);
                        const float alpha = (l_run > 0.0f) ? expf(m_run - m_new) : 0.0f;
                        const float p = expf(dot - m_new);
                        l_run = l_run * alpha + p;
                        m_run = m_new;

                        const uint4 vw = *reinterpret_cast<const uint4*>(args.kv_bf16.v_pool + base);
                        const short* vp = reinterpret_cast<const short*>(&vw);
#pragma unroll
                        for (uint32_t d = 0u; d < 8u; ++d) o_reg[d] = o_reg[d] * alpha + p * bf16_short(vp[d]);
                    }
                }
                if (lane == 0u) { dst[0] = m_run; dst[1] = l_run; }
                if (l_run > 0.0f) {
#pragma unroll
                    for (uint32_t d = 0u; d < 8u; ++d) dst[2u + lane * 8u + d] = o_reg[d];
                }
            }
            }
        } else if constexpr (kQsaWmma) {
            rotg4_wmma_attn_cta<kMcuLocal, false, kQPerKvAttn, kTreeM13>(
                args, ld, q_rot, attn_partials, vcta, b, m, kv_head, slot,
                visible_tok, complete, visible_blocks, all_vis,
                sb_begin, sb_end, slot_valid, attn_scale, s, tid);
        } else {
            static_assert(kTpSize == 1u);
            for (uint32_t sp = split; sp < kQwen4_35bAttnSplits; sp += my_splits) {
                rotg4_scalar_attn_cta<false, false, kTreeM13>(
                    args, ld, q_rot, attn_partials, q_sp * kQwen4_35bAttnSplits + sp, b, m, kv_head, slot,
                    visible_tok, complete, visible_blocks, all_vis,
                    sp * sel_cnt / kQwen4_35bAttnSplits, (sp + 1u) * sel_cnt / kQwen4_35bAttnSplits,
                    slot_valid, attn_scale, s, tid);
            }
        }
        if (vcta + active_grid() < kGrid) lds_barrier();
    }
    grid_barrier(args.ctrl, next_epoch, tid);

    {
        constexpr uint32_t q_heads = kQwen4_35bQHeads / kTpSize;
        constexpr uint32_t q_chunks = q_heads * 2u;
        constexpr uint32_t q_head_shift = (kTpSize == 4u) ? 2u : ((kTpSize == 2u) ? 3u : 4u);
        constexpr uint32_t q_per_kv_shift = (kTpSize == 4u) ? 2u : 3u;
        const uint32_t phys_splits = kQsaWmma ? kGrid / head_groups : kQwen4_35bAttnSplits;
        const uint32_t phys_rem = kQsaWmma ? kGrid - head_groups * phys_splits : 0u;
        const uint32_t phys_big_ctas = phys_rem * (phys_splits + 1u);
        const auto& w_out = args.weights[ld.w_attn3];
        const uint32_t warp = tid >> 5u;
        const uint32_t lane = tid & 31u;
        for (uint32_t rt = cta; rt < batch_n * q_heads; rt += active_grid()) {
            const uint32_t b = rt >> q_head_shift;
            const uint32_t reduce_qh = rt & (q_heads - 1u);
            const uint32_t kv_head = reduce_qh >> q_per_kv_shift;
            const uint32_t warp_qh = reduce_qh & ((1u << q_per_kv_shift) - 1u);
            const uint32_t m = unpack_qsa_active_m(active_lo, active_hi, b);
            const uint32_t g_idx = b * kv_heads_attn + kv_head;
            const uint32_t g_splits = (g_idx < phys_rem) ? (phys_splits + 1u) : phys_splits;
            const uint32_t first_part = (g_idx < phys_rem)
                ? (g_idx * (phys_splits + 1u))
                : (phys_big_ctas + (g_idx - phys_rem) * phys_splits);
            float gm = -1e30f, gl = 0.0f, go = 0.0f;
            for (uint32_t part = first_part; part < first_part + g_splits; ++part) {
                const float* p = attn_partials +
                    (static_cast<size_t>(part) * 8u + warp_qh) * kRotG4PartialFloats;
                const float ms = p[0], ls = p[1];
                if (ls <= 0.0f || ms <= -1e29f) continue;
                const float os = p[2u + tid];
                if (gl == 0.0f) { gm = ms; gl = ls; go = os; }
                else {
                    const float mn = fmaxf(gm, ms);
                    const float ao = expf(gm - mn), as = expf(ms - mn);
                    go = go * ao + os * as;
                    gl = gl * ao + ls * as;
                    gm = mn;
                }
            }
            float a_val = gl > 0.0f ? (go / gl) : 0.0f;
            if constexpr (kKvDType != KVCacheDType::BF16) {
                float val = a_val;
#pragma unroll
                for (uint32_t half = 1u; half < 32u; half <<= 1u) {
                    const float other = __shfl_xor(val, half, 32);
                    val = ((tid & half) != 0u) ? (other - val) : (val + other);
                }
                for (uint32_t half = 32u; half < 256u; half <<= 1u) {
                    s.red[tid] = val;
                    lds_barrier();
                    const float other = s.red[tid ^ half];
                    lds_barrier();
                    val = ((tid & half) != 0u) ? (other - val) : (val + other);
                }
                a_val = (val * rot::kInvSqrt256) * rot::sign_of(tid + s.tile, rot::kSaltVO);
            }
            uint8_t* const tok_u = qsa_u + m * kQwen4_35bVerifyQsaTokStride;
            const bf16_t* const qproj = reinterpret_cast<const bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffQproj);
            bf16_t* const attn_gated = reinterpret_cast<bf16_t*>(tok_u + kQwen4_35bVerifyQsaTokOffAttnGated);
            const float gs = 1.0f / (1.0f + __expf(-bf16_ptr(qproj + reduce_qh * 512u + 256u + tid)));
            const bf16_t gb = to_bf16(a_val * gs);
            attn_gated[reduce_qh * 256u + tid] = gb;
            if (w_out.format != kEncBf16) {
                s.red[tid] = bf16_ptr(&gb);
                lds_barrier();
                if (warp < 2u) {
                    const uint32_t chunk = reduce_qh * 2u + warp;
                    const uint16_t* suh =
                        static_cast<const uint16_t*>(w_out.payload.exl3.suh) + chunk * 128u + lane * 4u;
                    const float* ga = s.red + warp * 128u + lane * 4u;
                    float qsc = 0.0f;
                    const uint32_t packed = quantize_128_chunk(
                        ga[0] * f16_bits_to_f32(suh[0]),
                        ga[1] * f16_bits_to_f32(suh[1]),
                        ga[2] * f16_bits_to_f32(suh[2]),
                        ga[3] * f16_bits_to_f32(suh[3]),
                        lane, qsc, true);
                    uint32_t* const q_codes_dst = qc_base + m * q_chunks * 32u;
                    float* const q_scales_dst = qs_base + m * q_chunks;
                    q_codes_dst[chunk * 32u + lane] = packed;
                    if (lane == 0u) q_scales_dst[chunk] = qsc;
                }
            }
            if (rt + active_grid() < batch_n * q_heads) lds_barrier();
        }
    }
    grid_barrier(args.ctrl, next_epoch, tid);
}

__device__ __forceinline__ bool better_router(float av, int32_t ai, float bv, int32_t bi) {
    return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ void run_moe_router_and_prequant_shared(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* post_norm,
    uint32_t* q_codes_u32,
    float* q_scales,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t sub = warp >> 2u;
    const uint32_t sub_w = warp & 3u;
    if (cta < 128u) {
        const uint32_t e = cta * 2u + sub;
        ConstGlobalPtr<bf16_t> wr = as_global(
            static_cast<const bf16_t*>(args.weights[ld.w_router].payload.bf16.data) +
            static_cast<uint64_t>(e) * kH);
        ConstGlobalPtr<bf16_t> pn = as_global(post_norm);
        const uint32_t c0 = sub_w * 512u + lane * 8u;
        float acc = 0.0f;
#pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t c = c0 + it * 256u;
            const short8_t wv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(wr + c);
            const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(pn + c);
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
        if (lane == 0u) s.red[warp] = acc;
        lds_barrier();
        if (tid < 2u) {
            const uint32_t b = tid * 4u;
            ctrl->router_logits[cta * 2u + tid] = s.red[b] + s.red[b + 1u] + s.red[b + 2u] + s.red[b + 3u];
        }
    }
    if (cta == 0u && warp == 0u && ld.w_shared_gate != runtime::kNoWeight) {
        ConstGlobalPtr<bf16_t> ws = as_global(
            static_cast<const bf16_t*>(args.weights[ld.w_shared_gate].payload.bf16.data));
        ConstGlobalPtr<bf16_t> pn = as_global(post_norm);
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
    } else if (cta >= 1u && cta <= 4u && ld.w_shared_gate_proj != runtime::kNoWeight) {
        const bool is_up = (cta > 2u);
        const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
        if (sw.format != kEncBf16) {
            const uint32_t kc = ((cta - 1u) & 1u) * 8u + warp;
            const uint32_t slot_off = (is_up ? 16u : 0u) + kc;
            const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
            quantize_128_chunk_suh(post_norm, nullptr, suh, kc, lane, true,
                                   q_codes_u32 + slot_off * 32u, q_scales + slot_off);
        }
    }
    grid_barrier_reset_queues(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_moe_router_and_shared_p1_fused(
    const Qwen4_35bMegakernelArgs& args,
    const Qwen4_35bLayerDesc& ld,
    const bf16_t* post_norm,
    float* shared_yprime,
    Qwen4_35bCtrl* ctrl,
    uint64_t& next_epoch,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (cta < 64u) {
        const uint32_t sub = warp >> 1u;
        const uint32_t sub_w = warp & 1u;
        const uint32_t e = cta * 4u + sub;
        ConstGlobalPtr<bf16_t> wr = as_global(
            static_cast<const bf16_t*>(args.weights[ld.w_router].payload.bf16.data) +
            static_cast<uint64_t>(e) * kH);
        ConstGlobalPtr<bf16_t> pn = as_global(post_norm);
        const uint32_t c_base = sub_w * 1024u + lane * 8u;
#pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            float acc = 0.0f;
#pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t c = c_base + half * 512u + it * 256u;
                const short8_t wv = load_nt_s8(wr + c);
                const short8_t xv = *reinterpret_cast<ConstGlobalPtr<short8_t>>(pn + c);
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) acc += bf16_short(wv[j]) * bf16_short(xv[j]);
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_down(acc, off, 32);
            if (lane == 0u) s.red[warp * 2u + half] = acc;
        }
        lds_barrier();
        if (tid < 4u) {
            const uint32_t b = tid * 4u;
            ctrl->router_logits[cta * 4u + tid] = s.red[b] + s.red[b + 1u] + s.red[b + 2u] + s.red[b + 3u];
        }
        if (cta == 0u && warp == 0u && ld.w_shared_gate != runtime::kNoWeight) {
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
    } else {
        const uint32_t u = cta - 64u;
        const bool is_up = (u >= 32u);
        const uint32_t uu = u & 31u;
        const uint32_t sp = uu >> 2u;
        const uint32_t task_nb = uu & 3u;
        const uint32_t kc0 = sp * 2u;
        const auto& sw = args.weights[is_up ? ld.w_shared_up_proj : ld.w_shared_gate_proj];
        if (task_nb < (sw.rows >> 7u)) {
            if (warp < 2u) {
                const uint32_t kc = kc0 + warp;
                const uint16_t* suh = static_cast<const uint16_t*>(sw.payload.exl3.suh);
                quantize_128_chunk_suh(
                    post_norm, nullptr, suh, kc, lane, true,
                    s.u.exl3.shared_q_codes + kc * 32u, s.u.exl3.shared_q_scales + kc);
            }
            lds_barrier();
            const uint32_t* tbase = nullptr;
            uint32_t rate_x2 = 0u, local_nt = 0u;
            resolve_exl3_expert_block(sw, 0u, task_nb, tbase, rate_x2, local_nt);
            gemm_exl3_prequant_f32(
                true, tbase, rate_x2, local_nt,
                s.u.exl3.shared_q_codes, s.u.exl3.shared_q_scales,
                sw.rows, sw.cols, kc0, kc0 + 2u,
                shared_yprime + (is_up ? 4096u : 0u) + sp * 512u + task_nb * 128u, tid);
        }
    }
    grid_barrier_reset_queues(ctrl, next_epoch, tid);
}

__device__ __forceinline__ void run_moe_top8_select_local(
    const Qwen4_35bMegakernelArgs& args,
    Qwen4_35bCtrl* ctrl,
    Qwen4SharedMem& s,
    uint32_t cta,
    uint32_t tid) {
    if (tid < 32u) {
        const uint32_t lane = tid;
        float v[8];
        uint32_t non_finite = 0u;
        float best = -INFINITY;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            const float raw = ctrl->router_logits[e];
            if (!isfinite(raw)) ++non_finite;
            const float x = isfinite(raw) ? raw : -INFINITY;
            v[i] = x;
            if (x > best) best = x;
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            non_finite += __shfl_xor(non_finite, off, 32);
            best = fmaxf(best, __shfl_xor(best, off, 32));
        }
        if (cta == 0u && non_finite != 0u && lane == 0u && args.error_word != nullptr) {
            uint32_t err_ok = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE);
            uint32_t err_num = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR);
            asm("" : "+v"(err_ok), "+v"(err_num));
            atomicCAS(args.error_word, err_ok, err_num);
        }
        if (!isfinite(best)) best = 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            v[i] = expf(v[i] - best);
            sum += v[i];
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) sum += __shfl_xor(sum, off, 32);
        const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) v[i] *= inv_sum;

        int32_t win_idx[kTopK];
        float win_val[kTopK];
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) {
            float lv = -1.0f;
            int32_t li = static_cast<int32_t>(kE);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const int32_t e = static_cast<int32_t>(lane + i * 32u);
                if (better_router(v[i], e, lv, li)) {
                    lv = v[i];
                    li = e;
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                const float ov = __shfl_xor(lv, off, 32);
                const int32_t oi = __shfl_xor(li, off, 32);
                if (better_router(ov, oi, lv, li)) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0u) {
                win_idx[j] = li;
                win_val[j] = lv;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i)
                if (static_cast<int32_t>(lane + i * 32u) == li) v[i] = -1.0f;
        }
        if (lane == 0u) {
            float sel_sum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) sel_sum += win_val[j];
            const float inv_sel = sel_sum > 0.0f ? (1.0f / sel_sum) : 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) win_val[j] *= inv_sel;
            for (uint32_t i = 1u; i < kTopK; ++i) {
                const int32_t key_e = win_idx[i];
                const float key_w = win_val[i];
                int32_t j = static_cast<int32_t>(i) - 1;
                while (j >= 0 && win_idx[j] > key_e) {
                    win_idx[j + 1] = win_idx[j];
                    win_val[j + 1] = win_val[j];
                    --j;
                }
                win_idx[j + 1] = key_e;
                win_val[j + 1] = key_w;
            }
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) {
                s.sel_expert[j] = win_idx[j];
                if (cta == 0u) {
                    ctrl->sel_expert[j] = win_idx[j];
                    ctrl->sel_weight[j] = win_val[j];
                }
            }
        }
    }
    lds_barrier();
}

__device__ __forceinline__ void run_moe_top8_select(
    const Qwen4_35bMegakernelArgs& args,
    Qwen4_35bCtrl* ctrl,
    Qwen4SharedMem&,
    uint32_t tid) {
    if (tid < 32u) {
        const uint32_t lane = tid;
        float v[8];
        uint32_t non_finite = 0u;
        float best = -INFINITY;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t e = lane + i * 32u;
            const float raw = ctrl->router_logits[e];
            if (!isfinite(raw)) ++non_finite;
            const float x = isfinite(raw) ? raw : -INFINITY;
            v[i] = x;
            if (x > best) best = x;
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) {
            non_finite += __shfl_xor(non_finite, off, 32);
            best = fmaxf(best, __shfl_xor(best, off, 32));
        }
        if (non_finite != 0u && lane == 0u && args.error_word != nullptr) {
            uint32_t err_ok = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE);
            uint32_t err_num = static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR);
            asm("" : "+v"(err_ok), "+v"(err_num));
            atomicCAS(args.error_word, err_ok, err_num);
        }
        if (!isfinite(best)) best = 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            v[i] = expf(v[i] - best);
            sum += v[i];
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) sum += __shfl_xor(sum, off, 32);
        const float inv_sum = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) v[i] *= inv_sum;

        int32_t win_idx[kTopK];
        float win_val[kTopK];
#pragma unroll
        for (uint32_t j = 0u; j < kTopK; ++j) {
            float lv = -1.0f;
            int32_t li = static_cast<int32_t>(kE);
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const int32_t e = static_cast<int32_t>(lane + i * 32u);
                if (better_router(v[i], e, lv, li)) {
                    lv = v[i];
                    li = e;
                }
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) {
                const float ov = __shfl_xor(lv, off, 32);
                const int32_t oi = __shfl_xor(li, off, 32);
                if (better_router(ov, oi, lv, li)) {
                    lv = ov;
                    li = oi;
                }
            }
            if (lane == 0u) {
                win_idx[j] = li;
                win_val[j] = lv;
            }
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i)
                if (static_cast<int32_t>(lane + i * 32u) == li) v[i] = -1.0f;
        }
        if (lane == 0u) {
            float sel_sum = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) sel_sum += win_val[j];
            const float inv_sel = sel_sum > 0.0f ? (1.0f / sel_sum) : 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) win_val[j] *= inv_sel;
            for (uint32_t i = 1u; i < kTopK; ++i) {
                const int32_t key_e = win_idx[i];
                const float key_w = win_val[i];
                int32_t j = static_cast<int32_t>(i) - 1;
                while (j >= 0 && win_idx[j] > key_e) {
                    win_idx[j + 1] = win_idx[j];
                    win_val[j + 1] = win_val[j];
                    --j;
                }
                win_idx[j + 1] = key_e;
                win_val[j + 1] = key_w;
            }
#pragma unroll
            for (uint32_t j = 0u; j < kTopK; ++j) {
                ctrl->sel_expert[j] = win_idx[j];
                ctrl->sel_weight[j] = win_val[j];
            }
        }
    }
}

template <typename SharedT>
__device__ __forceinline__ void rmsnorm_2048_from_regs(
    const float (&xv0)[4],
    const float (&xv1)[4],
    const short4_t& wv0,
    const short4_t& wv1,
    bf16_t* normed,
    uint32_t b0,
    uint32_t b1,
    float eps,
    SharedT& s,
    uint32_t tid) {
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const float sum0 = xv0[0] * xv0[0] + xv0[2] * xv0[2] + xv1[0] * xv1[0] + xv1[2] * xv1[2];
    const float sum1 = xv0[1] * xv0[1] + xv0[3] * xv0[3] + xv1[1] * xv1[1] + xv1[3] * xv1[3];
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
#pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        ov0[j] = static_cast<short>(to_bf16((xv0[j] * inv) * (1.0f + bf16_short(wv0[j]))).data);
        ov1[j] = static_cast<short>(to_bf16((xv1[j] * inv) * (1.0f + bf16_short(wv1[j]))).data);
    }
    *reinterpret_cast<short4_t*>(normed + b0) = ov0;
    *reinterpret_cast<short4_t*>(normed + b1) = ov1;
}

}
