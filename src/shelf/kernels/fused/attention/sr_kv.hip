#include <shelf/kernels/fused/attention/sr_kv.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/sr_kv_tables.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace shelf::kernel {
namespace {

using namespace detail::sr_kv;

using I2 = int32_t __attribute__((ext_vector_type(2)));
using I8 = int32_t __attribute__((ext_vector_type(8)));
using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));

inline constexpr uint32_t kSrKvMaxSplits = 128u;
inline constexpr uint32_t kSrKvWmmaQueries = 16u;
inline constexpr uint32_t kSrKvWmmaThreads = 128u;
inline constexpr float kSrKvLog2E = 1.4426950408889634f;
inline constexpr float kSrKvLn2 = 0.6931471805599453f;

#define SR_KV_X8(A, b) A[b+0],A[b+1],A[b+2],A[b+3],A[b+4],A[b+5],A[b+6],A[b+7]
#define SR_KV_X16(A, b) SR_KV_X8(A, b+0), SR_KV_X8(A, b+8)
#define SR_KV_X32(A, b) SR_KV_X16(A, b+0), SR_KV_X16(A, b+16)
#define SR_KV_X64(A, b) SR_KV_X32(A, b+0), SR_KV_X32(A, b+32)
#define SR_KV_X128(A, b) SR_KV_X64(A, b+0), SR_KV_X64(A, b+64)
#define SR_KV_X256(A, b) SR_KV_X128(A, b+0), SR_KV_X128(A, b+128)

__device__ __constant__ uint16_t c_k_tp_3_indep5[32] = { SR_KV_X32(kTpU16_k3_indep5, 0) };
__device__ __constant__ uint16_t c_k_tp_3_ov424[32] = { SR_KV_X32(kTpU16_k3_ov424, 0) };
__device__ __constant__ uint16_t c_k_tp_4_indep5[128] = { SR_KV_X128(kTpU16_k4_indep5, 0) };
__device__ __constant__ uint16_t c_k_tp_4_ov424[128] = { SR_KV_X128(kTpU16_k4_ov424, 0) };

__device__ __constant__ uint32_t c_k_td_3_indep5[64] = { SR_KV_X64(kTdU32_k3_indep5, 0) };
__device__ __constant__ uint32_t c_k_td_3_ov424[128] = { SR_KV_X128(kTdU32_k3_ov424, 0) };
__device__ __constant__ uint32_t c_k_td_4_indep5[64] = { SR_KV_X64(kTdU32_k4_indep5, 0) };
__device__ __constant__ uint32_t c_k_td_4_ov424[128] = { SR_KV_X128(kTdU32_k4_ov424, 0) };

__device__ __constant__ uint32_t c_v_tp_3_indep5[32] = { SR_KV_X32(kTpH2_v3_indep5, 0) };
__device__ __constant__ uint32_t c_v_tp_3_ov424[32] = { SR_KV_X32(kTpH2_v3_ov424, 0) };
__device__ __constant__ uint32_t c_v_tp_4_indep5[128] = { SR_KV_X128(kTpH2_v4_indep5, 0) };
__device__ __constant__ uint32_t c_v_tp_4_ov424[128] = { SR_KV_X128(kTpH2_v4_ov424, 0) };

__device__ __constant__ uint32_t c_v_td_3_indep5[128] = { SR_KV_X128(kTdH8_v3_indep5, 0) };
__device__ __constant__ uint32_t c_v_td_3_ov424[256] = { SR_KV_X256(kTdH8_v3_ov424, 0) };
__device__ __constant__ uint32_t c_v_td_4_indep5[128] = { SR_KV_X128(kTdH8_v4_indep5, 0) };
__device__ __constant__ uint32_t c_v_td_4_ov424[256] = { SR_KV_X256(kTdH8_v4_ov424, 0) };

#undef SR_KV_X256
#undef SR_KV_X128
#undef SR_KV_X64
#undef SR_KV_X32
#undef SR_KV_X16
#undef SR_KV_X8

__device__ __forceinline__ void sr_kv_wave_lds_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

__device__ __forceinline__ float sr_kv_fast_exp2(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

template <uint32_t kBits, SrKVSeedMode kMode>
struct SrKvKDecTraits;

template <> struct SrKvKDecTraits<3u, SrKVSeedMode::Indep5> {
    static constexpr uint32_t kKp = 32u;
    static constexpr uint32_t kS = 32u;
    static __device__ __forceinline__ const uint16_t* tp() { return c_k_tp_3_indep5; }
    static __device__ __forceinline__ const uint32_t* td() { return c_k_td_3_indep5; }
};
template <> struct SrKvKDecTraits<3u, SrKVSeedMode::Ov424> {
    static constexpr uint32_t kKp = 32u;
    static constexpr uint32_t kS = 64u;
    static __device__ __forceinline__ const uint16_t* tp() { return c_k_tp_3_ov424; }
    static __device__ __forceinline__ const uint32_t* td() { return c_k_td_3_ov424; }
};
template <> struct SrKvKDecTraits<4u, SrKVSeedMode::Indep5> {
    static constexpr uint32_t kKp = 128u;
    static constexpr uint32_t kS = 32u;
    static __device__ __forceinline__ const uint16_t* tp() { return c_k_tp_4_indep5; }
    static __device__ __forceinline__ const uint32_t* td() { return c_k_td_4_indep5; }
};
template <> struct SrKvKDecTraits<4u, SrKVSeedMode::Ov424> {
    static constexpr uint32_t kKp = 128u;
    static constexpr uint32_t kS = 64u;
    static __device__ __forceinline__ const uint16_t* tp() { return c_k_tp_4_ov424; }
    static __device__ __forceinline__ const uint32_t* td() { return c_k_td_4_ov424; }
};

template <uint32_t kBits, SrKVSeedMode kMode>
struct SrKvVDecTraits;

template <> struct SrKvVDecTraits<3u, SrKVSeedMode::Indep5> {
    static constexpr uint32_t kKp = 32u;
    static constexpr uint32_t kS = 32u;
    static __device__ __forceinline__ const uint32_t* tp() { return c_v_tp_3_indep5; }
    static __device__ __forceinline__ const uint32_t* td() { return c_v_td_3_indep5; }
};
template <> struct SrKvVDecTraits<3u, SrKVSeedMode::Ov424> {
    static constexpr uint32_t kKp = 32u;
    static constexpr uint32_t kS = 64u;
    static __device__ __forceinline__ const uint32_t* tp() { return c_v_tp_3_ov424; }
    static __device__ __forceinline__ const uint32_t* td() { return c_v_td_3_ov424; }
};
template <> struct SrKvVDecTraits<4u, SrKVSeedMode::Indep5> {
    static constexpr uint32_t kKp = 128u;
    static constexpr uint32_t kS = 32u;
    static __device__ __forceinline__ const uint32_t* tp() { return c_v_tp_4_indep5; }
    static __device__ __forceinline__ const uint32_t* td() { return c_v_td_4_indep5; }
};
template <> struct SrKvVDecTraits<4u, SrKVSeedMode::Ov424> {
    static constexpr uint32_t kKp = 128u;
    static constexpr uint32_t kS = 64u;
    static __device__ __forceinline__ const uint32_t* tp() { return c_v_tp_4_ov424; }
    static __device__ __forceinline__ const uint32_t* td() { return c_v_td_4_ov424; }
};

template <uint32_t kBits, uint32_t kD32, SrKVSeedMode kMode>
__device__ __forceinline__ void decode_k_slice32_to_i2(
    const uint8_t* __restrict__ k_page,
    const uint16_t* __restrict__ s_k_tp,
    const uint2* __restrict__ s_k_td,
    uint32_t d32,
    uint32_t sub,
    uint32_t tok,
    I2& fragA,
    I2& fragB) {
    const uint32_t blk_idx = (d32 * 2u + sub) * 16u + tok;
    uint32_t cA0, cA1, cA2, cA3, cB0, cB1, cB2, cB3, snA, snB;
    if constexpr (kBits == 3u) {
        const uint32_t lo32 = reinterpret_cast<const uint32_t*>(k_page)[blk_idx];
        const uint32_t hi16 =
            static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(k_page + kD32 * 128u)[blk_idx]);
        const uint32_t segA = lo32 & 0xFFFFFFu;
        const uint32_t segB = (lo32 >> 24u) | (hi16 << 8u);
        cA0 = segA & 0x1Fu;
        cA1 = (segA >> 5u) & 0x1Fu;
        cA2 = (segA >> 10u) & 0x1Fu;
        cA3 = (segA >> 15u) & 0x1Fu;
        snA = (segA >> 20u) & 0xFu;
        cB0 = segB & 0x1Fu;
        cB1 = (segB >> 5u) & 0x1Fu;
        cB2 = (segB >> 10u) & 0x1Fu;
        cB3 = (segB >> 15u) & 0x1Fu;
        snB = (segB >> 20u) & 0xFu;
    } else {
        const uint2 w = reinterpret_cast<const uint2*>(k_page)[blk_idx];
        cA0 = w.x & 0x7Fu;
        cA1 = (w.x >> 7u) & 0x7Fu;
        cA2 = (w.x >> 14u) & 0x7Fu;
        cA3 = (w.x >> 21u) & 0x7Fu;
        snA = (w.x >> 28u) & 0xFu;
        cB0 = w.y & 0x7Fu;
        cB1 = (w.y >> 7u) & 0x7Fu;
        cB2 = (w.y >> 14u) & 0x7Fu;
        cB3 = (w.y >> 21u) & 0x7Fu;
        snB = (w.y >> 28u) & 0xFu;
    }
    constexpr uint32_t kSeedHi2Base = (kBits == 3u) ? (kD32 * 192u) : (kD32 * 256u);
    const uint32_t hi2_word =
        reinterpret_cast<const uint32_t*>(k_page + kSeedHi2Base)[d32 * 2u + sub];
    const uint32_t hi2 = (hi2_word >> (2u * tok)) & 3u;
    const uint32_t sA = (kMode == SrKVSeedMode::Indep5)
        ? (snA | ((hi2 & 1u) << 4u))
        : (snA | ((snB & 3u) << 4u));
    const uint32_t sB = (kMode == SrKVSeedMode::Indep5)
        ? (snB | ((hi2 >> 1u) << 4u))
        : (snB | (hi2 << 4u));

    const uint2 tdA = s_k_td[sA];
    const uint2 tdB = s_k_td[sB];
    const uint32_t uA0 =
        (static_cast<uint32_t>(s_k_tp[cA0]) | (static_cast<uint32_t>(s_k_tp[cA1]) << 16u)) + tdA.x;
    const uint32_t uA1 =
        (static_cast<uint32_t>(s_k_tp[cA2]) | (static_cast<uint32_t>(s_k_tp[cA3]) << 16u)) + tdA.y;
    const uint32_t uB0 =
        (static_cast<uint32_t>(s_k_tp[cB0]) | (static_cast<uint32_t>(s_k_tp[cB1]) << 16u)) + tdB.x;
    const uint32_t uB1 =
        (static_cast<uint32_t>(s_k_tp[cB2]) | (static_cast<uint32_t>(s_k_tp[cB3]) << 16u)) + tdB.y;
    fragA = I2{static_cast<int32_t>(uA0), static_cast<int32_t>(uA1)};
    fragB = I2{static_cast<int32_t>(uB0), static_cast<int32_t>(uB1)};
}

__device__ __forceinline__ uint32_t add_h2_u32(uint32_t a, uint32_t b) {
    const __half2 ha = __builtin_bit_cast(__half2, a);
    const __half2 hb = __builtin_bit_cast(__half2, b);
    return __builtin_bit_cast(uint32_t, __hadd2(ha, hb));
}

template <uint32_t kBits, uint32_t kD32, SrKVSeedMode kMode>
__device__ __forceinline__ void decode_v_slice32_to_tr_lds(
    const uint8_t* __restrict__ v_page,
    const uint32_t* __restrict__ s_v_tp,
    const uint4* __restrict__ s_v_td,
    uint32_t d32,
    uint32_t sub,
    uint32_t tok,
    short (&v_tr)[32][18]) {
    const uint32_t blk_idx = (d32 * 2u + sub) * 16u + tok;
    uint32_t cA0, cA1, cA2, cA3, cB0, cB1, cB2, cB3, snA, snB;
    if constexpr (kBits == 3u) {
        const uint32_t lo32 = reinterpret_cast<const uint32_t*>(v_page)[blk_idx];
        const uint32_t hi16 =
            static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(v_page + kD32 * 128u)[blk_idx]);
        const uint32_t segA = lo32 & 0xFFFFFFu;
        const uint32_t segB = (lo32 >> 24u) | (hi16 << 8u);
        cA0 = segA & 0x1Fu;
        cA1 = (segA >> 5u) & 0x1Fu;
        cA2 = (segA >> 10u) & 0x1Fu;
        cA3 = (segA >> 15u) & 0x1Fu;
        snA = (segA >> 20u) & 0xFu;
        cB0 = segB & 0x1Fu;
        cB1 = (segB >> 5u) & 0x1Fu;
        cB2 = (segB >> 10u) & 0x1Fu;
        cB3 = (segB >> 15u) & 0x1Fu;
        snB = (segB >> 20u) & 0xFu;
    } else {
        const uint2 w = reinterpret_cast<const uint2*>(v_page)[blk_idx];
        cA0 = w.x & 0x7Fu;
        cA1 = (w.x >> 7u) & 0x7Fu;
        cA2 = (w.x >> 14u) & 0x7Fu;
        cA3 = (w.x >> 21u) & 0x7Fu;
        snA = (w.x >> 28u) & 0xFu;
        cB0 = w.y & 0x7Fu;
        cB1 = (w.y >> 7u) & 0x7Fu;
        cB2 = (w.y >> 14u) & 0x7Fu;
        cB3 = (w.y >> 21u) & 0x7Fu;
        snB = (w.y >> 28u) & 0xFu;
    }
    constexpr uint32_t kSeedHi2Base = (kBits == 3u) ? (kD32 * 192u) : (kD32 * 256u);
    const uint32_t hi2_word =
        reinterpret_cast<const uint32_t*>(v_page + kSeedHi2Base)[d32 * 2u + sub];
    const uint32_t hi2 = (hi2_word >> (2u * tok)) & 3u;
    const uint32_t sA = (kMode == SrKVSeedMode::Indep5)
        ? (snA | ((hi2 & 1u) << 4u))
        : (snA | ((snB & 3u) << 4u));
    const uint32_t sB = (kMode == SrKVSeedMode::Indep5)
        ? (snB | ((hi2 >> 1u) << 4u))
        : (snB | (hi2 << 4u));

    const uint4 tdA = s_v_td[sA];
    const uint4 tdB = s_v_td[sB];
    const uint32_t a0 = add_h2_u32(s_v_tp[cA0], tdA.x);
    const uint32_t a1 = add_h2_u32(s_v_tp[cA1], tdA.y);
    const uint32_t a2 = add_h2_u32(s_v_tp[cA2], tdA.z);
    const uint32_t a3 = add_h2_u32(s_v_tp[cA3], tdA.w);
    const uint32_t b0 = add_h2_u32(s_v_tp[cB0], tdB.x);
    const uint32_t b1 = add_h2_u32(s_v_tp[cB1], tdB.y);
    const uint32_t b2 = add_h2_u32(s_v_tp[cB2], tdB.z);
    const uint32_t b3 = add_h2_u32(s_v_tp[cB3], tdB.w);

    const uint32_t rA = sub * 8u;
    v_tr[rA + 0u][tok] = static_cast<short>(a0 & 0xFFFFu);
    v_tr[rA + 1u][tok] = static_cast<short>(a0 >> 16u);
    v_tr[rA + 2u][tok] = static_cast<short>(a1 & 0xFFFFu);
    v_tr[rA + 3u][tok] = static_cast<short>(a1 >> 16u);
    v_tr[rA + 4u][tok] = static_cast<short>(a2 & 0xFFFFu);
    v_tr[rA + 5u][tok] = static_cast<short>(a2 >> 16u);
    v_tr[rA + 6u][tok] = static_cast<short>(a3 & 0xFFFFu);
    v_tr[rA + 7u][tok] = static_cast<short>(a3 >> 16u);

    const uint32_t rB = 16u + sub * 8u;
    v_tr[rB + 0u][tok] = static_cast<short>(b0 & 0xFFFFu);
    v_tr[rB + 1u][tok] = static_cast<short>(b0 >> 16u);
    v_tr[rB + 2u][tok] = static_cast<short>(b1 & 0xFFFFu);
    v_tr[rB + 3u][tok] = static_cast<short>(b1 >> 16u);
    v_tr[rB + 4u][tok] = static_cast<short>(b2 & 0xFFFFu);
    v_tr[rB + 5u][tok] = static_cast<short>(b2 >> 16u);
    v_tr[rB + 6u][tok] = static_cast<short>(b3 & 0xFFFFu);
    v_tr[rB + 7u][tok] = static_cast<short>(b3 >> 16u);
}

template <uint32_t kHeadDim, uint32_t kKBits, uint32_t kVBits, SrKVSeedMode kMode>
__global__ __launch_bounds__(kSrKvWmmaThreads)
void sr_kv_split_wmma_kernel(
    PagedAttentionCommonArgs args,
    SrKvAttentionDeviceView view,
    float* __restrict__ partials,
    uint32_t splits,
    uint32_t q_head_base,
    uint32_t q_per_kv_total) {
    using KTr = SrKvKDecTraits<kKBits, kMode>;
    using VTr = SrKvVDecTraits<kVBits, kMode>;
    constexpr uint32_t kD16 = kHeadDim / 16u;
    constexpr uint32_t kD32 = kHeadDim / 32u;
    constexpr uint32_t kElemsPerLane = kHeadDim / 32u;
    constexpr uint32_t kPartialFloats = kHeadDim + 2u;
    constexpr uint32_t kKPlaneBytes = sr_kv_plane_page_bytes(kKBits, kHeadDim);
    constexpr uint32_t kVPlaneBytes = sr_kv_plane_page_bytes(kVBits, kHeadDim);
    constexpr uint32_t kKSvecOff = (kKBits == 3u) ? (kD32 * 200u) : (kD32 * 264u);
    constexpr uint32_t kVSvecOff = (kVBits == 3u) ? (kD32 * 200u) : (kD32 * 264u);

    __shared__ uint16_t s_k_tp[KTr::kKp];
    __shared__ uint2 s_k_td[KTr::kS];
    __shared__ uint32_t s_v_tp[VTr::kKp];
    __shared__ uint4 s_v_td[VTr::kS];
    __shared__ _Float16 s_q_f16[16][kHeadDim];
    __shared__ int8_t s_q_i8[16][kHeadDim];
    __shared__ float s_q_scale[16];
    __shared__ int32_t s_q_rsum[16];
    __shared__ union {
        short v_tr[4][32][18];
        float merge[4][16][16];
    } s;
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const uint16_t* c_ktp = KTr::tp();
    for (uint32_t i = tid; i < KTr::kKp; i += kSrKvWmmaThreads) s_k_tp[i] = c_ktp[i];
    const uint32_t* c_ktd = KTr::td();
    for (uint32_t i = tid; i < KTr::kS; i += kSrKvWmmaThreads) {
        s_k_td[i] = make_uint2(c_ktd[i * 2u], c_ktd[i * 2u + 1u]);
    }
    const uint32_t* c_vtp = VTr::tp();
    for (uint32_t i = tid; i < VTr::kKp; i += kSrKvWmmaThreads) s_v_tp[i] = c_vtp[i];
    const uint32_t* c_vtd = VTr::td();
    for (uint32_t i = tid; i < VTr::kS; i += kSrKvWmmaThreads) {
        s_v_td[i] = make_uint4(c_vtd[i * 4u], c_vtd[i * 4u + 1u],
                               c_vtd[i * 4u + 2u], c_vtd[i * 4u + 3u]);
    }

    const uint32_t split = static_cast<uint32_t>(blockIdx.x) % splits;
    const uint32_t task = static_cast<uint32_t>(blockIdx.x) / splits;
    const uint32_t kv_head = task % args.kv_heads;
    const uint32_t row = task / args.kv_heads;
    if (row >= args.rows) return;

    const uint32_t group_heads =
        (q_per_kv_total - q_head_base < kSrKvWmmaQueries)
            ? (q_per_kv_total - q_head_base)
            : kSrKvWmmaQueries;

    const uint32_t slot = args.row_sequence_slots[row];
    const bool row_valid = (slot < args.max_sequences);
    const uint32_t* block_table = row_valid
        ? (args.block_tables + static_cast<uint64_t>(slot) * args.block_table_stride)
        : nullptr;
    const uint32_t visible = row_valid ? (args.row_positions[row] + 1u) : 0u;

    const uint32_t page0 = (row_valid && args.block_table_stride > 0u) ? block_table[0] : args.num_pages;
    const uint32_t sid0 =
        (page0 < args.num_pages && view.page_sink_ids != nullptr)
            ? view.page_sink_ids[page0]
            : 0xFFFFFFFFu;
    const bool use_stats =
        sid0 < view.sink_slots && view.stats_pool != nullptr && view.stats_state != nullptr &&
        view.stats_state[(static_cast<uint64_t>(sid0) * args.num_attention_layers + args.layer) *
                             args.kv_heads +
                         kv_head] != 0u;
    const float* u_k_ptr = use_stats
        ? (view.stats_pool +
           ((static_cast<uint64_t>(sid0) * args.num_attention_layers + args.layer) * args.kv_heads +
            kv_head) *
               (4u * kHeadDim) +
           kHeadDim)
        : nullptr;

#pragma unroll
    for (uint32_t qi = 0u; qi < 4u; ++qi) {
        const uint32_t q_idx = qi * 4u + wave;
        if (q_idx < group_heads && row_valid) {
            const uint32_t global_qh = kv_head * q_per_kv_total + q_head_base + q_idx;
            const bf16_t* q_ptr = args.q +
                static_cast<uint64_t>(row) * args.q_row_stride +
                static_cast<uint64_t>(global_qh) * kHeadDim + lane * kElemsPerLane;
            float qx[kElemsPerLane];
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                const uint32_t dim = lane * kElemsPerLane + j;
                const float v = __bfloat162float(__ushort_as_bfloat16(q_ptr[j].data));
                const float vk = use_stats ? (1.0f / u_k_ptr[dim])
                                           : detail::rotg4::sign_of(dim, detail::rotg4::kSaltKQ);
                qx[j] = v * vk;
            }
            if constexpr (kHeadDim == 256u) {
                detail::rotg4::wht32_warp(qx, lane);
            } else {
                detail::rotg4::wht128_warp(qx, lane);
            }
            float q_amax = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                s_q_f16[q_idx][lane * kElemsPerLane + j] = static_cast<_Float16>(qx[j]);
                q_amax = fmaxf(q_amax, fabsf(qx[j]));
            }
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 4, 32));
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 8, 32));
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 16, 32));

            const float sq_val = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sq = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
            int32_t rsum = 0;
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                int qi8 = (q_amax > 0.0f) ? static_cast<int>(lrintf(qx[j] * inv_sq)) : 0;
                qi8 = qi8 < -127 ? -127 : (qi8 > 127 ? 127 : qi8);
                s_q_i8[q_idx][lane * kElemsPerLane + j] = static_cast<int8_t>(qi8);
                rsum += qi8;
            }
            rsum += __shfl_xor(rsum, 1, 32);
            rsum += __shfl_xor(rsum, 2, 32);
            rsum += __shfl_xor(rsum, 4, 32);
            rsum += __shfl_xor(rsum, 8, 32);
            rsum += __shfl_xor(rsum, 16, 32);
            if (lane == 0u) {
                s_q_scale[q_idx] = sq_val;
                s_q_rsum[q_idx] = rsum;
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                s_q_f16[q_idx][lane * kElemsPerLane + j] = static_cast<_Float16>(0.0f);
                s_q_i8[q_idx][lane * kElemsPerLane + j] = 0;
            }
            if (lane == 0u) {
                s_q_scale[q_idx] = 0.0f;
                s_q_rsum[q_idx] = 0;
            }
        }
    }
    __syncthreads();

    const float q_scale_lo = s_q_scale[lo] * args.scale * kSrKvLog2E;
    const int32_t q_rsum_lo = s_q_rsum[lo];
    const float scale_log2e = args.scale * kSrKvLog2E;

    f32x8_t o_acc[kD16]{};
    float m_run = -1e30f;
    float l_run = 0.0f;

    const uint32_t q_pos = row_valid ? args.row_positions[row] : 0u;
    const uint32_t min_pos =
        (row_valid && args.sliding_window != 0u && q_pos + 1u > args.sliding_window)
            ? (q_pos + 1u - args.sliding_window)
            : 0u;

    const uint64_t sink_elems_tok = static_cast<uint64_t>(args.kv_heads) * kHeadDim;
    const uint64_t sink_elems_slot =
        static_cast<uint64_t>(view.sink_slot_tokens) * sink_elems_tok;
    const uint64_t sink_elems_layer =
        static_cast<uint64_t>(view.sink_slots) * sink_elems_slot;
    const uint64_t sink_layer_base =
        static_cast<uint64_t>(args.layer) * sink_elems_layer;

    auto run_softmax_and_pf = [&](f32x8_t scores, float v_svec_lo, uint32_t vis_mask,
                                  bool tvis, f16x8_t& pf_out, float& s_v_blk_out) {
        float sv_blk = tvis ? v_svec_lo : 0.0f;
        sv_blk = fmaxf(sv_blk, __shfl_xor(sv_blk, 1, 32));
        sv_blk = fmaxf(sv_blk, __shfl_xor(sv_blk, 2, 32));
        sv_blk = fmaxf(sv_blk, __shfl_xor(sv_blk, 4, 32));
        sv_blk = fmaxf(sv_blk, __shfl_xor(sv_blk, 8, 32));
        s_v_blk_out = sv_blk;
        const float inv_sv_blk = (sv_blk > 0.0f) ? (1.0f / sv_blk) : 0.0f;

        float m_tile = -1e30f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t = hi * 8u + e;
            const bool tok_ok = ((vis_mask >> t) & 1u) != 0u;
            scores[e] = tok_ok ? scores[e] : -1e30f;
            m_tile = fmaxf(m_tile, scores[e]);
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = (m_run > -1e29f)
            ? ((m_tile > -1e29f) ? ((m_new == m_run) ? 1.0f : sr_kv_fast_exp2(m_run - m_new))
                                 : 1.0f)
            : 0.0f;

        float l_sub = 0.0f;
        short p_h[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t = hi * 8u + e;
            const float vs_t = __shfl(v_svec_lo, static_cast<int>(t), 32);
            const float p = (scores[e] > -1e29f) ? sr_kv_fast_exp2(scores[e] - m_new) : 0.0f;
            l_sub += p;
            p_h[e] = __builtin_bit_cast(short, static_cast<_Float16>(p * (vs_t * inv_sv_blk)));
        }
        const float l_tile = l_sub + __shfl_xor(l_sub, 16, 32);
        l_run = l_run * alpha + l_tile;
        m_run = m_new;
#pragma unroll
        for (uint32_t ns = 0u; ns < kD16; ++ns) {
            o_acc[ns] *= alpha;
        }
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const int other = __shfl_xor(static_cast<int>(hi != 0u ? p_h[e] : p_h[e + 4u]), 16, 32);
            pf_out[e] = __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? other : p_h[e]));
            pf_out[4u + e] =
                __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? p_h[e + 4u] : other));
        }
    };

    if (row_valid) {
        const uint32_t page_count = (visible + 15u) >> 4u;
        const uint32_t min_page = min_pos >> 4u;
        const uint32_t active_pages = (page_count > min_page) ? (page_count - min_page) : 0u;
        const uint32_t pages_per_split = (active_pages + splits - 1u) / splits;
        const uint32_t pg_begin = min_page + split * pages_per_split;
        const uint32_t pg_end_raw = pg_begin + pages_per_split;
        const uint32_t pg_end = (pg_end_raw < page_count) ? pg_end_raw : page_count;

        for (uint32_t pg = pg_begin + wave; pg < pg_end; pg += 4u) {
            const uint32_t phys =
                (pg < args.block_table_stride) ? block_table[pg] : args.num_pages;
            if (phys >= args.num_pages) continue;
            const uint32_t page_start = pg << 4u;
            const uint32_t pos = page_start + lo;
            const bool tvis = (pos >= min_pos) && (pos < visible);
            const uint32_t vis_mask = static_cast<uint32_t>(__ballot(tvis)) & 0xFFFFu;
            if (vis_mask == 0u) continue;

            const uint32_t sid =
                (view.format.sink_tokens > 0u && page_start < view.format.sink_tokens &&
                 view.page_sink_ids != nullptr && view.sink_slots > 0u &&
                 view.k_sink_pool != nullptr && view.v_sink_pool != nullptr)
                    ? view.page_sink_ids[phys]
                    : 0xFFFFFFFFu;

            if (sid < view.sink_slots) {
                const uint64_t soff_base = sink_layer_base +
                    static_cast<uint64_t>(sid) * sink_elems_slot +
                    static_cast<uint64_t>(lo) * sink_elems_tok +
                    static_cast<uint64_t>(kv_head) * kHeadDim;
                f32x8_t scores{};
#pragma unroll
                for (uint32_t ks = 0u; ks < kD16; ++ks) {
                    f16x8_t kf{};
                    if (tvis) {
                        const uint16_t* kp = view.k_sink_pool + soff_base + ks * 16u + hi * 4u;
                        const uint2 ka = *reinterpret_cast<const uint2*>(kp);
                        const uint2 kb = *reinterpret_cast<const uint2*>(kp + 8u);
                        kf = __builtin_bit_cast(f16x8_t, make_uint4(ka.x, ka.y, kb.x, kb.y));
                    }
                    f16x8_t qf;
                    const uint32_t d_base = ks * 16u;
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        qf[e] = s_q_f16[lo][d_base + hi * 4u + e];
                        qf[4u + e] = s_q_f16[lo][d_base + hi * 4u + 8u + e];
                    }
                    scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf, scores);
                }
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) scores[e] *= scale_log2e;
                f16x8_t pf;
                float s_v_blk = 1.0f;
                run_softmax_and_pf(scores, tvis ? 1.0f : 0.0f, vis_mask, tvis, pf, s_v_blk);

#pragma unroll
                for (uint32_t d32 = 0u; d32 < kD32; ++d32) {
                    if (tvis) {
                        const uint16_t* vp = view.v_sink_pool + soff_base + d32 * 32u + hi * 16u;
#pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            s.v_tr[wave][hi * 16u + i][lo] = static_cast<short>(vp[i]);
                        }
                    } else {
#pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            s.v_tr[wave][hi * 16u + i][lo] = 0;
                        }
                    }
                    sr_kv_wave_lds_fence();
#pragma unroll
                    for (uint32_t ns = 0u; ns < 2u; ++ns) {
                        const short* vrow = &s.v_tr[wave][ns * 16u + lo][0];
                        const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                        const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                        const f16x8_t vf =
                            __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                        o_acc[d32 * 2u + ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            vf, pf, o_acc[d32 * 2u + ns]);
                    }
                    sr_kv_wave_lds_fence();
                }
            } else {
                const uint64_t plane_idx =
                    (static_cast<uint64_t>(args.layer) * args.num_pages + phys) * args.kv_heads +
                    kv_head;
                const uint8_t* k_page = view.k_pool + plane_idx * kKPlaneBytes;
                const uint8_t* v_page = view.v_pool + plane_idx * kVPlaneBytes;

                const float k_svec_lo = tvis
                    ? __half2float(__ushort_as_half(
                          reinterpret_cast<const uint16_t*>(k_page + kKSvecOff)[lo]))
                    : 0.0f;
                const float v_svec_lo = tvis
                    ? __half2float(__ushort_as_half(
                          reinterpret_cast<const uint16_t*>(v_page + kVSvecOff)[lo]))
                    : 0.0f;

                I8 scores_i32{};
#pragma unroll
                for (uint32_t d32 = 0u; d32 < kD32; ++d32) {
                    I2 kA, kB;
                    decode_k_slice32_to_i2<kKBits, kD32, kMode>(
                        k_page, s_k_tp, s_k_td, d32, hi, lo, kA, kB);
                    const int8_t* qpA = &s_q_i8[lo][d32 * 32u + hi * 8u];
                    const int8_t* qpB = &s_q_i8[lo][d32 * 32u + 16u + hi * 8u];
                    uint32_t qa0, qa1, qb0, qb1;
                    __builtin_memcpy(&qa0, qpA, 4u);
                    __builtin_memcpy(&qa1, qpA + 4u, 4u);
                    __builtin_memcpy(&qb0, qpB, 4u);
                    __builtin_memcpy(&qb1, qpB + 4u, 4u);
                    const I2 qA{static_cast<int32_t>(qa0), static_cast<int32_t>(qa1)};
                    const I2 qB{static_cast<int32_t>(qb0), static_cast<int32_t>(qb1)};
                    scores_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        false, kA, true, qA, scores_i32, false);
                    scores_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        false, kB, true, qB, scores_i32, false);
                }

                f32x8_t scores;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t t = hi * 8u + e;
                    const float ks_t = __shfl(k_svec_lo, static_cast<int>(t), 32);
                    const int32_t dot = scores_i32[e] - (q_rsum_lo << 7);
                    scores[e] = static_cast<float>(dot) * (q_scale_lo * ks_t);
                }

                f16x8_t pf;
                float s_v_blk = 0.0f;
                run_softmax_and_pf(scores, v_svec_lo, vis_mask, tvis, pf, s_v_blk);

                if (s_v_blk > 0.0f) {
#pragma unroll
                    for (uint32_t d32 = 0u; d32 < kD32; ++d32) {
                        decode_v_slice32_to_tr_lds<kVBits, kD32, kMode>(
                            v_page, s_v_tp, s_v_td, d32, hi, lo, s.v_tr[wave]);
                        sr_kv_wave_lds_fence();
#pragma unroll
                        for (uint32_t ns = 0u; ns < 2u; ++ns) {
                            const short* vrow = &s.v_tr[wave][ns * 16u + lo][0];
                            const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                            const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                            const f16x8_t vf =
                                __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                            const f32x8_t tile_o =
                                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, f32x8_t{});
                            o_acc[d32 * 2u + ns] += tile_o * s_v_blk;
                        }
                        sr_kv_wave_lds_fence();
                    }
                }
            }
        }
    }

    const float m_nat = (l_run > 0.0f && m_run > -1e29f) ? (m_run * kSrKvLn2) : -1e30f;
    if (hi == 0u) {
        s_m[wave][lo] = m_nat;
        s_l[wave][lo] = l_run;
    }
    __syncthreads();

    float m_g = -1e30f;
#pragma unroll
    for (uint32_t w = 0u; w < 4u; ++w) {
        if (s_l[w][lo] > 0.0f && s_m[w][lo] > -1e29f) {
            m_g = fmaxf(m_g, s_m[w][lo]);
        }
    }
    const float w_self = (l_run > 0.0f && m_g > -1e29f)
        ? sr_kv_fast_exp2((m_nat - m_g) * kSrKvLog2E)
        : 0.0f;

    if (wave == 0u && hi == 0u && lo < group_heads) {
        float l_g = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if (s_l[w][lo] > 0.0f && s_m[w][lo] > -1e29f) {
                l_g += s_l[w][lo] * sr_kv_fast_exp2((s_m[w][lo] - m_g) * kSrKvLog2E);
            }
        }
        const uint32_t global_qh = kv_head * q_per_kv_total + q_head_base + lo;
        float* dst = partials +
            ((static_cast<uint64_t>(row) * args.q_heads + global_qh) * splits + split) *
                kPartialFloats;
        dst[0] = (l_g > 0.0f) ? m_g : -1e30f;
        dst[1] = l_g;
    }

#pragma unroll
    for (uint32_t ns = 0u; ns < kD16; ++ns) {
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            s.merge[wave][lo][hi * 8u + e] = o_acc[ns][e] * w_self;
        }
        __syncthreads();
#pragma unroll
        for (uint32_t pass = 0u; pass < 2u; ++pass) {
            const uint32_t idx = tid + pass * 128u;
            const uint32_t q_local = idx >> 4u;
            const uint32_t d_in_16 = idx & 15u;
            if (q_local < group_heads) {
                const float total = s.merge[0][q_local][d_in_16] +
                                    s.merge[1][q_local][d_in_16] +
                                    s.merge[2][q_local][d_in_16] +
                                    s.merge[3][q_local][d_in_16];
                const uint32_t global_qh = kv_head * q_per_kv_total + q_head_base + q_local;
                float* dst = partials +
                    ((static_cast<uint64_t>(row) * args.q_heads + global_qh) * splits + split) *
                        kPartialFloats;
                dst[2u + ns * 16u + d_in_16] = total;
            }
        }
        __syncthreads();
    }
}

template <uint32_t kHeadDim>
__global__ __launch_bounds__(kHeadDim)
void sr_kv_reduce_kernel(
    PagedAttentionCommonArgs args,
    SrKvAttentionDeviceView view,
    const float* __restrict__ partials,
    uint32_t splits) {
    constexpr uint32_t kPartialFloats = kHeadDim + 2u;
    __shared__ float shared[kHeadDim];
    __shared__ float w_lds[kSrKvMaxSplits];
    __shared__ float w_max[kHeadDim / 32u];
    __shared__ float w_sum[kHeadDim / 32u];
    __shared__ float l_total_lds;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t job = static_cast<uint32_t>(blockIdx.x);
    const uint32_t q_head = job % args.q_heads;
    const uint32_t row = job / args.q_heads;
    if (row >= args.rows) return;

    const float* base = partials + static_cast<uint64_t>(job) * splits * kPartialFloats;

    float m_sp = -1e30f;
    float l_sp = 0.0f;
    if (tid < splits) {
        const float* p = base + static_cast<uint64_t>(tid) * kPartialFloats;
        m_sp = p[0];
        l_sp = p[1];
    }
    float local_m = (l_sp > 0.0f && m_sp > -1e29f) ? m_sp : -1e30f;
    local_m = fmaxf(local_m, __shfl_xor(local_m, 16, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 8, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 4, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 2, 32));
    local_m = fmaxf(local_m, __shfl_xor(local_m, 1, 32));
    if (lane == 0u) w_max[wave] = local_m;
    __syncthreads();

    float m_max = -1e30f;
#pragma unroll
    for (uint32_t w = 0u; w < kHeadDim / 32u; ++w) m_max = fmaxf(m_max, w_max[w]);

    const float w_val = (tid < splits && l_sp > 0.0f && m_sp > -1e29f && m_max > -1e29f)
        ? sr_kv_fast_exp2((m_sp - m_max) * kSrKvLog2E)
        : 0.0f;
    if (tid < splits) w_lds[tid] = w_val;
    float l_part = l_sp * w_val;
    l_part += __shfl_xor(l_part, 16, 32);
    l_part += __shfl_xor(l_part, 8, 32);
    l_part += __shfl_xor(l_part, 4, 32);
    l_part += __shfl_xor(l_part, 2, 32);
    l_part += __shfl_xor(l_part, 1, 32);
    if (lane == 0u) w_sum[wave] = l_part;
    __syncthreads();
    if (tid == 0u) {
        float s_all = 0.0f;
#pragma unroll
        for (uint32_t w = 0u; w < kHeadDim / 32u; ++w) s_all += w_sum[w];
        l_total_lds = s_all;
    }
    __syncthreads();

    const float l_total = l_total_lds;
    float o_sum = 0.0f;
    if (l_total > 0.0f) {
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            const float w = w_lds[sp];
            if (w != 0.0f) {
                o_sum = fmaf(base[static_cast<uint64_t>(sp) * kPartialFloats + 2u + tid], w, o_sum);
            }
        }
    }

    float val = (l_total > 0.0f) ? (o_sum / l_total) : 0.0f;
#pragma unroll
    for (uint32_t half = 1u; half < 32u; half <<= 1u) {
        const float other = __shfl_xor(val, static_cast<int>(half), 32);
        val = ((tid & half) != 0u) ? (other - val) : (val + other);
    }
    for (uint32_t half = 32u; half < kHeadDim; half <<= 1u) {
        shared[tid] = val;
        __syncthreads();
        const float other = shared[tid ^ half];
        __syncthreads();
        val = ((tid & half) != 0u) ? (other - val) : (val + other);
    }
    val *= (kHeadDim == 128u ? detail::rotg4::kInvSqrt128 : detail::rotg4::kInvSqrt256);

    const uint32_t q_per_kv = args.q_heads / args.kv_heads;
    const uint32_t kv_head = q_head / q_per_kv;
    const uint32_t slot = args.row_sequence_slots[row];
    bool use_stats = false;
    uint32_t sid0 = 0xFFFFFFFFu;
    if (slot < args.max_sequences && args.block_table_stride > 0u &&
        view.page_sink_ids != nullptr && view.stats_pool != nullptr &&
        view.stats_state != nullptr) {
        const uint32_t page0 =
            args.block_tables[static_cast<uint64_t>(slot) * args.block_table_stride];
        if (page0 < args.num_pages) {
            sid0 = view.page_sink_ids[page0];
            if (sid0 < view.sink_slots) {
                use_stats =
                    view.stats_state[(static_cast<uint64_t>(sid0) * args.num_attention_layers +
                                      args.layer) *
                                         args.kv_heads +
                                     kv_head] != 0u;
            }
        }
    }
    if (use_stats) {
        const uint64_t sbase =
            ((static_cast<uint64_t>(sid0) * args.num_attention_layers + args.layer) *
                 args.kv_heads +
             kv_head) *
            (4u * kHeadDim);
        const float mu_v = view.stats_pool[sbase + 2u * kHeadDim + tid];
        const float u_v = view.stats_pool[sbase + 3u * kHeadDim + tid];
        val = fmaf(val, 1.0f / u_v, mu_v);
    } else {
        val *= detail::rotg4::sign_of(tid, detail::rotg4::kSaltVO);
    }

    const uint64_t out_idx =
        static_cast<uint64_t>(row) * args.output_row_stride +
        static_cast<uint64_t>(q_head) * kHeadDim + tid;
    if (args.output_dtype == PagedAttentionOutputDType::F32) {
        static_cast<float*>(args.output)[out_idx] = val;
    } else {
        static_cast<bf16_t*>(args.output)[out_idx] =
            bf16_t{__bfloat16_as_ushort(__float2bfloat16(val))};
    }
}

template <uint32_t kHeadDim, uint32_t kKBits, uint32_t kVBits, SrKVSeedMode kMode>
__global__ __launch_bounds__(kSrKvWmmaThreads)
void sr_kv_prefill_wmma_kernel(
    PagedAttentionCommonArgs args,
    SrKvAttentionDeviceView view) {
    using KTr = SrKvKDecTraits<kKBits, kMode>;
    using VTr = SrKvVDecTraits<kVBits, kMode>;
    constexpr uint32_t kD16 = kHeadDim / 16u;
    constexpr uint32_t kD32 = kHeadDim / 32u;
    constexpr uint32_t kVHalves = kD32 / 4u;
    constexpr uint32_t kElemsPerLane = kHeadDim / 32u;
    constexpr uint32_t kKPlaneBytes = sr_kv_plane_page_bytes(kKBits, kHeadDim);
    constexpr uint32_t kVPlaneBytes = sr_kv_plane_page_bytes(kVBits, kHeadDim);
    constexpr uint32_t kKSvecOff = (kKBits == 3u) ? (kD32 * 200u) : (kD32 * 264u);
    constexpr uint32_t kVSvecOff = (kVBits == 3u) ? (kD32 * 200u) : (kD32 * 264u);
    constexpr uint32_t kQStride = kHeadDim + 8u;
    constexpr uint32_t kOutStride = kHeadDim + 4u;

    __shared__ uint16_t s_k_tp[KTr::kKp];
    __shared__ uint2 s_k_td[KTr::kS];
    __shared__ uint32_t s_v_tp[VTr::kKp];
    __shared__ uint4 s_v_td[VTr::kS];
    __shared__ union {
        int8_t q_i8[4][16][kQStride];
        _Float16 q_f16_pair[2][16][kQStride];
        float out_rot[16][kOutStride];
    } main_s;
    __shared__ union {
        uint2 k_frag[kD32][2][32];
        short v_tr[4][32][18];
    } kv_s;
    __shared__ float s_q_scale[64];
    __shared__ int32_t s_q_rsum[64];
    __shared__ uint32_t s_q_pos[64];
    __shared__ uint32_t s_q_min_pos[64];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const uint32_t row_base = static_cast<uint32_t>(blockIdx.x) * 64u;
    const uint32_t q_head = static_cast<uint32_t>(blockIdx.y);
    if (row_base >= args.rows || q_head >= args.q_heads) return;
    const uint32_t q_per_kv = args.q_heads / args.kv_heads;
    const uint32_t kv_head = q_head / q_per_kv;
    const uint32_t tile_rows =
        (args.rows - row_base < 64u) ? (args.rows - row_base) : 64u;

    const uint16_t* c_ktp = KTr::tp();
    for (uint32_t i = tid; i < KTr::kKp; i += kSrKvWmmaThreads) s_k_tp[i] = c_ktp[i];
    const uint32_t* c_ktd = KTr::td();
    for (uint32_t i = tid; i < KTr::kS; i += kSrKvWmmaThreads) {
        s_k_td[i] = make_uint2(c_ktd[i * 2u], c_ktd[i * 2u + 1u]);
    }
    const uint32_t* c_vtp = VTr::tp();
    for (uint32_t i = tid; i < VTr::kKp; i += kSrKvWmmaThreads) s_v_tp[i] = c_vtp[i];
    const uint32_t* c_vtd = VTr::td();
    for (uint32_t i = tid; i < VTr::kS; i += kSrKvWmmaThreads) {
        s_v_td[i] = make_uint4(c_vtd[i * 4u], c_vtd[i * 4u + 1u],
                               c_vtd[i * 4u + 2u], c_vtd[i * 4u + 3u]);
    }

    const uint32_t slot = args.row_sequence_slots[row_base];
    const bool slot_ok = (slot < args.max_sequences);
    const uint32_t* block_table = slot_ok
        ? (args.block_tables + static_cast<uint64_t>(slot) * args.block_table_stride)
        : nullptr;
    const uint32_t page0 =
        (slot_ok && args.block_table_stride > 0u) ? block_table[0] : args.num_pages;
    const uint32_t sid0 =
        (page0 < args.num_pages && view.page_sink_ids != nullptr)
            ? view.page_sink_ids[page0]
            : 0xFFFFFFFFu;
    const bool use_stats =
        sid0 < view.sink_slots && view.stats_pool != nullptr && view.stats_state != nullptr &&
        view.stats_state[(static_cast<uint64_t>(sid0) * args.num_attention_layers + args.layer) *
                             args.kv_heads +
                         kv_head] != 0u;
    const uint64_t sbase = use_stats
        ? (((static_cast<uint64_t>(sid0) * args.num_attention_layers + args.layer) * args.kv_heads +
            kv_head) *
           (4u * kHeadDim))
        : 0ull;
    const float* u_k_ptr = use_stats ? (view.stats_pool + sbase + kHeadDim) : nullptr;
    const float* mu_v_ptr = use_stats ? (view.stats_pool + sbase + 2u * kHeadDim) : nullptr;
    const float* u_v_ptr = use_stats ? (view.stats_pool + sbase + 3u * kHeadDim) : nullptr;

    if (tid < 64u) {
        if (tid < tile_rows && slot_ok) {
            const uint32_t qp = args.row_positions[row_base + tid];
            s_q_pos[tid] = qp;
            s_q_min_pos[tid] =
                (args.sliding_window != 0u && qp + 1u > args.sliding_window)
                    ? (qp + 1u - args.sliding_window)
                    : 0u;
        } else {
            s_q_pos[tid] = 0u;
            s_q_min_pos[tid] = 1u;
        }
    }
    __syncthreads();

    uint32_t max_vis = 0u;
    uint32_t min_vis = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < tile_rows; ++i) {
        if (s_q_pos[i] + 1u > max_vis) max_vis = s_q_pos[i] + 1u;
        if (s_q_min_pos[i] < min_vis) min_vis = s_q_min_pos[i];
    }
    if (min_vis > max_vis) min_vis = max_vis;

    const uint32_t q_row_idx = wave * 16u + lo;
    const uint32_t q_pos_lo = s_q_pos[q_row_idx];
    const uint32_t q_min_lo = s_q_min_pos[q_row_idx];
    const bool q_active_lo = (q_row_idx < tile_rows) && slot_ok;
    const float scale_log2e = args.scale * kSrKvLog2E;

    f32x8_t o_acc[kD16]{};
    float m_run = -1e30f;
    float l_run = 0.0f;

    auto run_causal_softmax_and_pf = [&](f32x8_t scores, float v_svec_lo, uint32_t page_start,
                                         bool page_tok_in_range, f16x8_t& pf_out,
                                         float& s_v_blk_out) {
        float sv_blk = page_tok_in_range ? v_svec_lo : 0.0f;
        sv_blk = fmaxf(sv_blk, __shfl_xor(sv_blk, 1, 32));
        sv_blk = fmaxf(sv_blk, __shfl_xor(sv_blk, 2, 32));
        sv_blk = fmaxf(sv_blk, __shfl_xor(sv_blk, 4, 32));
        sv_blk = fmaxf(sv_blk, __shfl_xor(sv_blk, 8, 32));
        s_v_blk_out = sv_blk;
        const float inv_sv_blk = (sv_blk > 0.0f) ? (1.0f / sv_blk) : 0.0f;

        float m_tile = -1e30f;
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t = hi * 8u + e;
            const uint32_t tpos = page_start + t;
            const bool tok_ok = q_active_lo && (tpos >= q_min_lo) && (tpos <= q_pos_lo);
            scores[e] = tok_ok ? scores[e] : -1e30f;
            m_tile = fmaxf(m_tile, scores[e]);
        }
        m_tile = fmaxf(m_tile, __shfl_xor(m_tile, 16, 32));

        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = (m_run > -1e29f)
            ? ((m_tile > -1e29f) ? ((m_new == m_run) ? 1.0f : sr_kv_fast_exp2(m_run - m_new))
                                 : 1.0f)
            : 0.0f;

        float l_sub = 0.0f;
        short p_h[8];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t t = hi * 8u + e;
            const float vs_t = __shfl(v_svec_lo, static_cast<int>(t), 32);
            const float p = (scores[e] > -1e29f) ? sr_kv_fast_exp2(scores[e] - m_new) : 0.0f;
            l_sub += p;
            p_h[e] = __builtin_bit_cast(short, static_cast<_Float16>(p * (vs_t * inv_sv_blk)));
        }
        const float l_tile = l_sub + __shfl_xor(l_sub, 16, 32);
        l_run = l_run * alpha + l_tile;
        m_run = m_new;
#pragma unroll
        for (uint32_t ns = 0u; ns < kD16; ++ns) {
            o_acc[ns] *= alpha;
        }
#pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const int other =
                __shfl_xor(static_cast<int>(hi != 0u ? p_h[e] : p_h[e + 4u]), 16, 32);
            pf_out[e] = __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? other : p_h[e]));
            pf_out[4u + e] =
                __builtin_bit_cast(_Float16, static_cast<short>(hi != 0u ? p_h[e + 4u] : other));
        }
    };

    const uint32_t pg_begin = min_vis >> 4u;
    const uint32_t pg_end = (max_vis + 15u) >> 4u;
    uint32_t pg_start = pg_begin;

    const bool has_sink_page0 =
        slot_ok && max_vis > 0u && pg_begin == 0u && pg_end > 0u &&
        view.format.sink_tokens > 0u && sid0 < view.sink_slots &&
        view.k_sink_pool != nullptr && view.v_sink_pool != nullptr;

    if (has_sink_page0) {
        const uint64_t sink_elems_tok = static_cast<uint64_t>(args.kv_heads) * kHeadDim;
        const uint64_t sink_elems_slot =
            static_cast<uint64_t>(view.sink_slot_tokens) * sink_elems_tok;
        const uint64_t sink_elems_layer =
            static_cast<uint64_t>(view.sink_slots) * sink_elems_slot;
        const uint64_t soff_base =
            static_cast<uint64_t>(args.layer) * sink_elems_layer +
            static_cast<uint64_t>(sid0) * sink_elems_slot +
            static_cast<uint64_t>(lo) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * kHeadDim;
        const bool tvis0 = (lo >= min_vis) && (lo < max_vis);

        for (uint32_t half_w = 0u; half_w < 2u; ++half_w) {
            if ((wave >> 1u) == half_w) {
                const uint32_t pair_slot = wave & 1u;
                for (uint32_t ql = 0u; ql < 16u; ++ql) {
                    const uint32_t gq = wave * 16u + ql;
                    if (gq < tile_rows) {
                        const bf16_t* q_ptr = args.q +
                            static_cast<uint64_t>(row_base + gq) * args.q_row_stride +
                            static_cast<uint64_t>(q_head) * kHeadDim + lane * kElemsPerLane;
                        float qx[kElemsPerLane];
#pragma unroll
                        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                            const uint32_t dim = lane * kElemsPerLane + j;
                            const float v = __bfloat162float(__ushort_as_bfloat16(q_ptr[j].data));
                            const float vk = use_stats
                                ? (1.0f / u_k_ptr[dim])
                                : detail::rotg4::sign_of(dim, detail::rotg4::kSaltKQ);
                            qx[j] = v * vk;
                        }
                        if constexpr (kHeadDim == 256u) {
                            detail::rotg4::wht32_warp(qx, lane);
                        } else {
                            detail::rotg4::wht128_warp(qx, lane);
                        }
#pragma unroll
                        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                            main_s.q_f16_pair[pair_slot][ql][lane * kElemsPerLane + j] =
                                static_cast<_Float16>(qx[j]);
                        }
                    } else {
#pragma unroll
                        for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                            main_s.q_f16_pair[pair_slot][ql][lane * kElemsPerLane + j] =
                                static_cast<_Float16>(0.0f);
                        }
                    }
                }
                sr_kv_wave_lds_fence();
                f32x8_t scores{};
#pragma unroll
                for (uint32_t ks = 0u; ks < kD16; ++ks) {
                    f16x8_t kf{};
                    if (tvis0) {
                        const uint16_t* kp = view.k_sink_pool + soff_base + ks * 16u + hi * 4u;
                        const uint2 ka = *reinterpret_cast<const uint2*>(kp);
                        const uint2 kb = *reinterpret_cast<const uint2*>(kp + 8u);
                        kf = __builtin_bit_cast(f16x8_t, make_uint4(ka.x, ka.y, kb.x, kb.y));
                    }
                    f16x8_t qf;
                    const uint32_t d_base = ks * 16u;
#pragma unroll
                    for (uint32_t e = 0u; e < 4u; ++e) {
                        qf[e] = main_s.q_f16_pair[pair_slot][lo][d_base + hi * 4u + e];
                        qf[4u + e] = main_s.q_f16_pair[pair_slot][lo][d_base + hi * 4u + 8u + e];
                    }
                    scores = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(kf, qf, scores);
                }
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) scores[e] *= scale_log2e;
                f16x8_t pf;
                float s_v_blk = 1.0f;
                run_causal_softmax_and_pf(scores, tvis0 ? 1.0f : 0.0f, 0u, tvis0, pf, s_v_blk);

#pragma unroll
                for (uint32_t d32 = 0u; d32 < kD32; ++d32) {
                    if (tvis0) {
                        const uint16_t* vp = view.v_sink_pool + soff_base + d32 * 32u + hi * 16u;
#pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            kv_s.v_tr[wave][hi * 16u + i][lo] = static_cast<short>(vp[i]);
                        }
                    } else {
#pragma unroll
                        for (uint32_t i = 0u; i < 16u; ++i) {
                            kv_s.v_tr[wave][hi * 16u + i][lo] = 0;
                        }
                    }
                    sr_kv_wave_lds_fence();
#pragma unroll
                    for (uint32_t ns = 0u; ns < 2u; ++ns) {
                        const short* vrow = &kv_s.v_tr[wave][ns * 16u + lo][0];
                        const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                        const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                        const f16x8_t vf =
                            __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                        o_acc[d32 * 2u + ns] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                            vf, pf, o_acc[d32 * 2u + ns]);
                    }
                    sr_kv_wave_lds_fence();
                }
            }
            __syncthreads();
        }
        pg_start = 1u;
    }

    if (slot_ok && pg_start < pg_end) {
        for (uint32_t ql = 0u; ql < 16u; ++ql) {
            const uint32_t gq = wave * 16u + ql;
            if (gq < tile_rows) {
                const bf16_t* q_ptr = args.q +
                    static_cast<uint64_t>(row_base + gq) * args.q_row_stride +
                    static_cast<uint64_t>(q_head) * kHeadDim + lane * kElemsPerLane;
                float qx[kElemsPerLane];
#pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                    const uint32_t dim = lane * kElemsPerLane + j;
                    const float v = __bfloat162float(__ushort_as_bfloat16(q_ptr[j].data));
                    const float vk = use_stats
                        ? (1.0f / u_k_ptr[dim])
                        : detail::rotg4::sign_of(dim, detail::rotg4::kSaltKQ);
                    qx[j] = v * vk;
                }
                if constexpr (kHeadDim == 256u) {
                    detail::rotg4::wht32_warp(qx, lane);
                } else {
                    detail::rotg4::wht128_warp(qx, lane);
                }
                float q_amax = 0.0f;
#pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                    q_amax = fmaxf(q_amax, fabsf(qx[j]));
                }
                q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
                q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
                q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 4, 32));
                q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 8, 32));
                q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 16, 32));

                const float sq_val = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
                const float inv_sq = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
                int32_t rsum = 0;
#pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                    int qi8 = (q_amax > 0.0f) ? static_cast<int>(lrintf(qx[j] * inv_sq)) : 0;
                    qi8 = qi8 < -127 ? -127 : (qi8 > 127 ? 127 : qi8);
                    main_s.q_i8[wave][ql][lane * kElemsPerLane + j] = static_cast<int8_t>(qi8);
                    rsum += qi8;
                }
                rsum += __shfl_xor(rsum, 1, 32);
                rsum += __shfl_xor(rsum, 2, 32);
                rsum += __shfl_xor(rsum, 4, 32);
                rsum += __shfl_xor(rsum, 8, 32);
                rsum += __shfl_xor(rsum, 16, 32);
                if (lane == 0u) {
                    s_q_scale[gq] = sq_val;
                    s_q_rsum[gq] = rsum;
                }
            } else {
#pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                    main_s.q_i8[wave][ql][lane * kElemsPerLane + j] = 0;
                }
                if (lane == 0u) {
                    s_q_scale[gq] = 0.0f;
                    s_q_rsum[gq] = 0;
                }
            }
        }
        __syncthreads();

        const float q_scale_lo = s_q_scale[q_row_idx] * args.scale * kSrKvLog2E;
        const int32_t q_rsum_lo = s_q_rsum[q_row_idx];

        for (uint32_t pg = pg_start; pg < pg_end; ++pg) {
            const uint32_t phys =
                (pg < args.block_table_stride) ? block_table[pg] : args.num_pages;
            if (phys >= args.num_pages) continue;
            const uint32_t page_start = pg << 4u;
            const uint32_t pos = page_start + lo;
            const bool tvis = (pos >= min_vis) && (pos < max_vis);
            const uint64_t plane_idx =
                (static_cast<uint64_t>(args.layer) * args.num_pages + phys) * args.kv_heads +
                kv_head;
            const uint8_t* k_page = view.k_pool + plane_idx * kKPlaneBytes;
            const uint8_t* v_page = view.v_pool + plane_idx * kVPlaneBytes;

#pragma unroll
            for (uint32_t hd4 = 0u; hd4 < kVHalves; ++hd4) {
                const uint32_t d32 = hd4 * 4u + wave;
                I2 kA, kB;
                decode_k_slice32_to_i2<kKBits, kD32, kMode>(
                    k_page, s_k_tp, s_k_td, d32, hi, lo, kA, kB);
                kv_s.k_frag[d32][0][lane] =
                    make_uint2(static_cast<uint32_t>(kA[0]), static_cast<uint32_t>(kA[1]));
                kv_s.k_frag[d32][1][lane] =
                    make_uint2(static_cast<uint32_t>(kB[0]), static_cast<uint32_t>(kB[1]));
            }
            const float k_svec_lo = tvis
                ? __half2float(__ushort_as_half(
                      reinterpret_cast<const uint16_t*>(k_page + kKSvecOff)[lo]))
                : 0.0f;
            const float v_svec_lo = tvis
                ? __half2float(__ushort_as_half(
                      reinterpret_cast<const uint16_t*>(v_page + kVSvecOff)[lo]))
                : 0.0f;
            __syncthreads();

            I8 scores_i32{};
#pragma unroll
            for (uint32_t d32 = 0u; d32 < kD32; ++d32) {
                const uint2 ka_u = kv_s.k_frag[d32][0][lane];
                const uint2 kb_u = kv_s.k_frag[d32][1][lane];
                const I2 kA{static_cast<int32_t>(ka_u.x), static_cast<int32_t>(ka_u.y)};
                const I2 kB{static_cast<int32_t>(kb_u.x), static_cast<int32_t>(kb_u.y)};
                const int8_t* qpA = &main_s.q_i8[wave][lo][d32 * 32u + hi * 8u];
                const int8_t* qpB = &main_s.q_i8[wave][lo][d32 * 32u + 16u + hi * 8u];
                uint32_t qa0, qa1, qb0, qb1;
                __builtin_memcpy(&qa0, qpA, 4u);
                __builtin_memcpy(&qa1, qpA + 4u, 4u);
                __builtin_memcpy(&qb0, qpB, 4u);
                __builtin_memcpy(&qb1, qpB + 4u, 4u);
                const I2 qA{static_cast<int32_t>(qa0), static_cast<int32_t>(qa1)};
                const I2 qB{static_cast<int32_t>(qb0), static_cast<int32_t>(qb1)};
                scores_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    false, kA, true, qA, scores_i32, false);
                scores_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    false, kB, true, qB, scores_i32, false);
            }

            f32x8_t scores;
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = hi * 8u + e;
                const float ks_t = __shfl(k_svec_lo, static_cast<int>(t), 32);
                const int32_t dot = scores_i32[e] - (q_rsum_lo << 7);
                scores[e] = static_cast<float>(dot) * (q_scale_lo * ks_t);
            }

            f16x8_t pf;
            float s_v_blk = 0.0f;
            run_causal_softmax_and_pf(scores, v_svec_lo, page_start, tvis, pf, s_v_blk);
            __syncthreads();

            if (s_v_blk > 0.0f) {
#pragma unroll
                for (uint32_t hd4 = 0u; hd4 < kVHalves; ++hd4) {
                    decode_v_slice32_to_tr_lds<kVBits, kD32, kMode>(
                        v_page, s_v_tp, s_v_td, hd4 * 4u + wave, hi, lo, kv_s.v_tr[wave]);
                    __syncthreads();
#pragma unroll
                    for (uint32_t dw = 0u; dw < 4u; ++dw) {
#pragma unroll
                        for (uint32_t ns = 0u; ns < 2u; ++ns) {
                            const short* vrow = &kv_s.v_tr[dw][ns * 16u + lo][0];
                            const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                            const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                            const f16x8_t vf =
                                __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
                            const f32x8_t tile_o =
                                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(
                                    vf, pf, f32x8_t{});
                            o_acc[(hd4 * 4u + dw) * 2u + ns] += tile_o * s_v_blk;
                        }
                    }
                    __syncthreads();
                }
            }
        }
    }

    const float inv_l_lo = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    __syncthreads();

    for (uint32_t w_out = 0u; w_out < 4u; ++w_out) {
        if (wave == w_out) {
#pragma unroll
            for (uint32_t ns = 0u; ns < kD16; ++ns) {
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    main_s.out_rot[lo][ns * 16u + hi * 8u + e] = o_acc[ns][e] * inv_l_lo;
                }
            }
        }
        __syncthreads();
#pragma unroll
        for (uint32_t qi = 0u; qi < 4u; ++qi) {
            const uint32_t ql = qi * 4u + wave;
            const uint32_t gq = w_out * 16u + ql;
            if (gq < tile_rows) {
                float ox[kElemsPerLane];
#pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                    ox[j] = main_s.out_rot[ql][lane * kElemsPerLane + j];
                }
                if constexpr (kHeadDim == 256u) {
                    detail::rotg4::wht32_warp(ox, lane);
                } else {
                    detail::rotg4::wht128_warp(ox, lane);
                }
                const uint64_t out_base =
                    static_cast<uint64_t>(row_base + gq) * args.output_row_stride +
                    static_cast<uint64_t>(q_head) * kHeadDim + lane * kElemsPerLane;
#pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                    const uint32_t dim = lane * kElemsPerLane + j;
                    const float val = use_stats
                        ? fmaf(ox[j], 1.0f / u_v_ptr[dim], mu_v_ptr[dim])
                        : (ox[j] * detail::rotg4::sign_of(dim, detail::rotg4::kSaltVO));
                    if (args.output_dtype == PagedAttentionOutputDType::F32) {
                        static_cast<float*>(args.output)[out_base + j] = val;
                    } else {
                        static_cast<bf16_t*>(args.output)[out_base + j] =
                            bf16_t{__bfloat16_as_ushort(__float2bfloat16(val))};
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t kHeadDim, uint32_t kKBits, SrKVSeedMode kMode>
__global__ __launch_bounds__(32)
void sr_kv_qk_parity_kernel(
    const int8_t* __restrict__ q_i8,
    const int32_t* __restrict__ q_row_sum,
    const uint8_t* __restrict__ k_plane_page,
    int32_t* __restrict__ out_dots_16x16) {
    using KTr = SrKvKDecTraits<kKBits, kMode>;
    constexpr uint32_t kD32 = kHeadDim / 32u;

    __shared__ uint16_t s_k_tp[KTr::kKp];
    __shared__ uint2 s_k_td[KTr::kS];

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const uint16_t* c_ktp = KTr::tp();
    for (uint32_t i = lane; i < KTr::kKp; i += 32u) s_k_tp[i] = c_ktp[i];
    const uint32_t* c_ktd = KTr::td();
    for (uint32_t i = lane; i < KTr::kS; i += 32u) {
        s_k_td[i] = make_uint2(c_ktd[i * 2u], c_ktd[i * 2u + 1u]);
    }
    sr_kv_wave_lds_fence();

    I8 acc{};
#pragma unroll
    for (uint32_t d32 = 0u; d32 < kD32; ++d32) {
        I2 kA, kB;
        decode_k_slice32_to_i2<kKBits, kD32, kMode>(
            k_plane_page, s_k_tp, s_k_td, d32, hi, lo, kA, kB);
        const int8_t* qpA = q_i8 + lo * kHeadDim + d32 * 32u + hi * 8u;
        const int8_t* qpB = q_i8 + lo * kHeadDim + d32 * 32u + 16u + hi * 8u;
        uint32_t qa0, qa1, qb0, qb1;
        __builtin_memcpy(&qa0, qpA, 4u);
        __builtin_memcpy(&qa1, qpA + 4u, 4u);
        __builtin_memcpy(&qb0, qpB, 4u);
        __builtin_memcpy(&qb1, qpB + 4u, 4u);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, kA, true, I2{static_cast<int32_t>(qa0), static_cast<int32_t>(qa1)}, acc, false);
        acc = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
            false, kB, true, I2{static_cast<int32_t>(qb0), static_cast<int32_t>(qb1)}, acc, false);
    }

    const int32_t bias = q_row_sum[lo] << 7;
#pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t tok = hi * 8u + e;
        out_dots_16x16[lo * 16u + tok] = acc[e] - bias;
    }
}

template <uint32_t kHeadDim, uint32_t kVBits, SrKVSeedMode kMode>
__global__ __launch_bounds__(32)
void sr_kv_pv_parity_kernel(
    const _Float16* __restrict__ p_f16_16x16,
    const uint8_t* __restrict__ v_plane_page,
    float* __restrict__ out_16xd) {
    using VTr = SrKvVDecTraits<kVBits, kMode>;
    constexpr uint32_t kD32 = kHeadDim / 32u;

    __shared__ uint32_t s_v_tp[VTr::kKp];
    __shared__ uint4 s_v_td[VTr::kS];
    __shared__ short s_v_tr[32][18];

    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const uint32_t* c_vtp = VTr::tp();
    for (uint32_t i = lane; i < VTr::kKp; i += 32u) s_v_tp[i] = c_vtp[i];
    const uint32_t* c_vtd = VTr::td();
    for (uint32_t i = lane; i < VTr::kS; i += 32u) {
        s_v_td[i] = make_uint4(c_vtd[i * 4u], c_vtd[i * 4u + 1u],
                               c_vtd[i * 4u + 2u], c_vtd[i * 4u + 3u]);
    }
    sr_kv_wave_lds_fence();

    f16x8_t pf;
#pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        pf[e] = p_f16_16x16[lo * 16u + hi * 4u + e];
        pf[4u + e] = p_f16_16x16[lo * 16u + hi * 4u + 8u + e];
    }

    for (uint32_t d32 = 0u; d32 < kD32; ++d32) {
        decode_v_slice32_to_tr_lds<kVBits, kD32, kMode>(
            v_plane_page, s_v_tp, s_v_td, d32, hi, lo, s_v_tr);
        sr_kv_wave_lds_fence();
#pragma unroll
        for (uint32_t ns = 0u; ns < 2u; ++ns) {
            const short* vrow = &s_v_tr[ns * 16u + lo][0];
            const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
            const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
            const f16x8_t vf = __builtin_bit_cast(f16x8_t, make_uint4(va.x, va.y, vb.x, vb.y));
            const f32x8_t tile_o =
                __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf, pf, f32x8_t{});
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                out_16xd[lo * kHeadDim + d32 * 32u + ns * 16u + hi * 8u + e] = tile_o[e];
            }
        }
        sr_kv_wave_lds_fence();
    }
}

template <uint32_t kHeadDim>
hipError_t dispatch_split_dim(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    float* partials,
    uint32_t splits,
    hipStream_t stream) {
    const uint64_t grid = static_cast<uint64_t>(common.rows) * common.kv_heads * splits;
    if (grid > UINT32_MAX) return hipErrorInvalidValue;
    const uint32_t q_per_kv = common.q_heads / common.kv_heads;
    const uint32_t kb = view.format.k_bits;
    const uint32_t vb = view.format.v_bits;
    const SrKVSeedMode mode = view.format.seed_mode;

    for (uint32_t q_base = 0u; q_base < q_per_kv; q_base += kSrKvWmmaQueries) {
        if (kb == 4u && vb == 3u && mode == SrKVSeedMode::Indep5) {
            sr_kv_split_wmma_kernel<kHeadDim, 4u, 3u, SrKVSeedMode::Indep5>
                <<<static_cast<uint32_t>(grid), kSrKvWmmaThreads, 0u, stream>>>(
                    common, view, partials, splits, q_base, q_per_kv);
        } else if (kb == 4u && vb == 3u && mode == SrKVSeedMode::Ov424) {
            sr_kv_split_wmma_kernel<kHeadDim, 4u, 3u, SrKVSeedMode::Ov424>
                <<<static_cast<uint32_t>(grid), kSrKvWmmaThreads, 0u, stream>>>(
                    common, view, partials, splits, q_base, q_per_kv);
        } else if (kb == 4u && vb == 4u && mode == SrKVSeedMode::Indep5) {
            sr_kv_split_wmma_kernel<kHeadDim, 4u, 4u, SrKVSeedMode::Indep5>
                <<<static_cast<uint32_t>(grid), kSrKvWmmaThreads, 0u, stream>>>(
                    common, view, partials, splits, q_base, q_per_kv);
        } else if (kb == 4u && vb == 4u && mode == SrKVSeedMode::Ov424) {
            sr_kv_split_wmma_kernel<kHeadDim, 4u, 4u, SrKVSeedMode::Ov424>
                <<<static_cast<uint32_t>(grid), kSrKvWmmaThreads, 0u, stream>>>(
                    common, view, partials, splits, q_base, q_per_kv);
        } else if (kb == 3u && vb == 3u && mode == SrKVSeedMode::Indep5) {
            sr_kv_split_wmma_kernel<kHeadDim, 3u, 3u, SrKVSeedMode::Indep5>
                <<<static_cast<uint32_t>(grid), kSrKvWmmaThreads, 0u, stream>>>(
                    common, view, partials, splits, q_base, q_per_kv);
        } else if (kb == 3u && vb == 3u && mode == SrKVSeedMode::Ov424) {
            sr_kv_split_wmma_kernel<kHeadDim, 3u, 3u, SrKVSeedMode::Ov424>
                <<<static_cast<uint32_t>(grid), kSrKvWmmaThreads, 0u, stream>>>(
                    common, view, partials, splits, q_base, q_per_kv);
        } else if (kb == 3u && vb == 4u && mode == SrKVSeedMode::Indep5) {
            sr_kv_split_wmma_kernel<kHeadDim, 3u, 4u, SrKVSeedMode::Indep5>
                <<<static_cast<uint32_t>(grid), kSrKvWmmaThreads, 0u, stream>>>(
                    common, view, partials, splits, q_base, q_per_kv);
        } else {
            sr_kv_split_wmma_kernel<kHeadDim, 3u, 4u, SrKVSeedMode::Ov424>
                <<<static_cast<uint32_t>(grid), kSrKvWmmaThreads, 0u, stream>>>(
                    common, view, partials, splits, q_base, q_per_kv);
        }
    }
    return hipGetLastError();
}

template <uint32_t kHeadDim>
hipError_t dispatch_prefill_dim(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    hipStream_t stream) {
    const dim3 grid((common.rows + 63u) / 64u, common.q_heads);
    const uint32_t kb = view.format.k_bits;
    const uint32_t vb = view.format.v_bits;
    const SrKVSeedMode mode = view.format.seed_mode;

    if (kb == 4u && vb == 3u && mode == SrKVSeedMode::Indep5) {
        sr_kv_prefill_wmma_kernel<kHeadDim, 4u, 3u, SrKVSeedMode::Indep5>
            <<<grid, kSrKvWmmaThreads, 0u, stream>>>(common, view);
    } else if (kb == 4u && vb == 3u && mode == SrKVSeedMode::Ov424) {
        sr_kv_prefill_wmma_kernel<kHeadDim, 4u, 3u, SrKVSeedMode::Ov424>
            <<<grid, kSrKvWmmaThreads, 0u, stream>>>(common, view);
    } else if (kb == 4u && vb == 4u && mode == SrKVSeedMode::Indep5) {
        sr_kv_prefill_wmma_kernel<kHeadDim, 4u, 4u, SrKVSeedMode::Indep5>
            <<<grid, kSrKvWmmaThreads, 0u, stream>>>(common, view);
    } else if (kb == 4u && vb == 4u && mode == SrKVSeedMode::Ov424) {
        sr_kv_prefill_wmma_kernel<kHeadDim, 4u, 4u, SrKVSeedMode::Ov424>
            <<<grid, kSrKvWmmaThreads, 0u, stream>>>(common, view);
    } else if (kb == 3u && vb == 3u && mode == SrKVSeedMode::Indep5) {
        sr_kv_prefill_wmma_kernel<kHeadDim, 3u, 3u, SrKVSeedMode::Indep5>
            <<<grid, kSrKvWmmaThreads, 0u, stream>>>(common, view);
    } else if (kb == 3u && vb == 3u && mode == SrKVSeedMode::Ov424) {
        sr_kv_prefill_wmma_kernel<kHeadDim, 3u, 3u, SrKVSeedMode::Ov424>
            <<<grid, kSrKvWmmaThreads, 0u, stream>>>(common, view);
    } else if (kb == 3u && vb == 4u && mode == SrKVSeedMode::Indep5) {
        sr_kv_prefill_wmma_kernel<kHeadDim, 3u, 4u, SrKVSeedMode::Indep5>
            <<<grid, kSrKvWmmaThreads, 0u, stream>>>(common, view);
    } else {
        sr_kv_prefill_wmma_kernel<kHeadDim, 3u, 4u, SrKVSeedMode::Ov424>
            <<<grid, kSrKvWmmaThreads, 0u, stream>>>(common, view);
    }
    return hipGetLastError();
}

template <uint32_t kHeadDim, uint32_t kKBits, uint32_t kVBits, SrKVSeedMode kMode>
__global__ __launch_bounds__(128)
void sr_kv_unpack_rot_block_kernel(
    PagedAttentionCommonArgs args,
    SrKvAttentionDeviceView view,
    uint32_t block_start,
    uint32_t block_pages,
    uint32_t max_visible_tokens,
    uint2* __restrict__ k_frag_out,
    uint4* __restrict__ v_frag_out,
    float* __restrict__ k_scale_out) {
    using KTr = SrKvKDecTraits<kKBits, kMode>;
    using VTr = SrKvVDecTraits<kVBits, kMode>;
    constexpr uint32_t kD16 = kHeadDim / 16u;
    constexpr uint32_t kD32 = kHeadDim / 32u;
    constexpr uint32_t kVHalves = kD32 / 4u;
    constexpr uint32_t kKPlaneBytes = sr_kv_plane_page_bytes(kKBits, kHeadDim);
    constexpr uint32_t kVPlaneBytes = sr_kv_plane_page_bytes(kVBits, kHeadDim);
    constexpr uint32_t kKSvecOff = (kKBits == 3u) ? (kD32 * 200u) : (kD32 * 264u);
    constexpr uint32_t kVSvecOff = (kVBits == 3u) ? (kD32 * 200u) : (kD32 * 264u);

    __shared__ uint16_t s_k_tp[KTr::kKp];
    __shared__ uint2 s_k_td[KTr::kS];
    __shared__ uint32_t s_v_tp[VTr::kKp];
    __shared__ uint4 s_v_td[VTr::kS];
    __shared__ short s_v_tr[4][32][18];
    __shared__ float s_v_svec[16];
    __shared__ float s_k_amax[4][16];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;

    const uint32_t local_pg = static_cast<uint32_t>(blockIdx.x);
    const uint32_t kv_head = static_cast<uint32_t>(blockIdx.y);
    if (local_pg >= block_pages || kv_head >= args.kv_heads) return;

    const uint32_t pg = (block_start >> 4u) + local_pg;
    const uint32_t page_start = pg << 4u;
    const uint32_t slot = args.row_sequence_slots[0];
    const uint32_t phys =
        (slot < args.max_sequences && pg < args.block_table_stride && page_start < max_visible_tokens)
            ? args.block_tables[static_cast<uint64_t>(slot) * args.block_table_stride + pg]
            : args.num_pages;

    const uint64_t frag_pg_base =
        (static_cast<uint64_t>(kv_head) * block_pages + local_pg) * kD16 * 32u;
    uint2* k_dst = k_frag_out + frag_pg_base;
    uint4* v_dst = v_frag_out + frag_pg_base;
    float* ks_dst =
        k_scale_out + (static_cast<uint64_t>(kv_head) * block_pages + local_pg) * 16u;

    if (phys >= args.num_pages) {
        if (wave == 0u && hi == 0u) {
            ks_dst[lo] = 0.0f;
        }
#pragma unroll
        for (uint32_t hd4 = 0u; hd4 < kVHalves; ++hd4) {
            const uint32_t d32 = hd4 * 4u + wave;
            k_dst[(d32 * 2u + 0u) * 32u + lane] = make_uint2(0x80808080u, 0x80808080u);
            k_dst[(d32 * 2u + 1u) * 32u + lane] = make_uint2(0x80808080u, 0x80808080u);
            v_dst[(d32 * 2u + 0u) * 32u + lane] = make_uint4(0u, 0u, 0u, 0u);
            v_dst[(d32 * 2u + 1u) * 32u + lane] = make_uint4(0u, 0u, 0u, 0u);
        }
        return;
    }

    const uint32_t sid =
        (view.format.sink_tokens > 0u && page_start < view.format.sink_tokens &&
         view.page_sink_ids != nullptr && view.sink_slots > 0u &&
         view.k_sink_pool != nullptr && view.v_sink_pool != nullptr)
            ? view.page_sink_ids[phys]
            : 0xFFFFFFFFu;

    if (sid < view.sink_slots) {
        const uint64_t sink_elems_tok = static_cast<uint64_t>(args.kv_heads) * kHeadDim;
        const uint64_t sink_elems_slot =
            static_cast<uint64_t>(view.sink_slot_tokens) * sink_elems_tok;
        const uint64_t sink_elems_layer =
            static_cast<uint64_t>(view.sink_slots) * sink_elems_slot;
        const uint64_t soff_base =
            static_cast<uint64_t>(args.layer) * sink_elems_layer +
            static_cast<uint64_t>(sid) * sink_elems_slot +
            static_cast<uint64_t>(lo) * sink_elems_tok +
            static_cast<uint64_t>(kv_head) * kHeadDim;
        const bool tok_ok = (page_start + lo) < max_visible_tokens;

        float amax_w = 0.0f;
#pragma unroll
        for (uint32_t hd4 = 0u; hd4 < kVHalves; ++hd4) {
            const uint32_t d32 = hd4 * 4u + wave;
            if (tok_ok) {
                const uint16_t* kpA = view.k_sink_pool + soff_base + d32 * 32u + hi * 8u;
                const uint16_t* kpB = kpA + 16u;
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    amax_w = fmaxf(amax_w, fabsf(__half2float(__ushort_as_half(kpA[i]))));
                    amax_w = fmaxf(amax_w, fabsf(__half2float(__ushort_as_half(kpB[i]))));
                }
            }
        }
        amax_w = fmaxf(amax_w, __shfl_xor(amax_w, 16, 32));
        if (hi == 0u) s_k_amax[wave][lo] = amax_w;
        __syncthreads();

        float amax = fmaxf(fmaxf(s_k_amax[0][lo], s_k_amax[1][lo]),
                           fmaxf(s_k_amax[2][lo], s_k_amax[3][lo]));
        const float s_k = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv_sk = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        if (wave == 0u && hi == 0u) {
            ks_dst[lo] = tok_ok ? s_k : 0.0f;
        }

        auto pack_u8_4 = [&](const uint16_t* p) -> uint32_t {
            uint32_t out = 0u;
#pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                int q = (tok_ok && amax > 0.0f)
                    ? static_cast<int>(lrintf(__half2float(__ushort_as_half(p[i])) * inv_sk))
                    : 0;
                q = q < -127 ? -127 : (q > 127 ? 127 : q);
                out |= static_cast<uint32_t>(q + 128) << (8u * i);
            }
            return out;
        };

#pragma unroll
        for (uint32_t hd4 = 0u; hd4 < kVHalves; ++hd4) {
            const uint32_t d32 = hd4 * 4u + wave;
            const uint16_t* kpA = view.k_sink_pool + soff_base + d32 * 32u + hi * 8u;
            const uint16_t* kpB = kpA + 16u;
            k_dst[(d32 * 2u + 0u) * 32u + lane] =
                make_uint2(pack_u8_4(kpA), pack_u8_4(kpA + 4u));
            k_dst[(d32 * 2u + 1u) * 32u + lane] =
                make_uint2(pack_u8_4(kpB), pack_u8_4(kpB + 4u));

            if (tok_ok) {
                const uint16_t* vp = view.v_sink_pool + soff_base + d32 * 32u + hi * 16u;
#pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    s_v_tr[wave][hi * 16u + i][lo] = static_cast<short>(vp[i]);
                }
            } else {
#pragma unroll
                for (uint32_t i = 0u; i < 16u; ++i) {
                    s_v_tr[wave][hi * 16u + i][lo] = 0;
                }
            }
            sr_kv_wave_lds_fence();
#pragma unroll
            for (uint32_t ns = 0u; ns < 2u; ++ns) {
                const short* vrow = &s_v_tr[wave][ns * 16u + lo][0];
                const uint2 va = *reinterpret_cast<const uint2*>(vrow + hi * 4u);
                const uint2 vb = *reinterpret_cast<const uint2*>(vrow + hi * 4u + 8u);
                v_dst[(d32 * 2u + ns) * 32u + lane] = make_uint4(va.x, va.y, vb.x, vb.y);
            }
            sr_kv_wave_lds_fence();
        }
        return;
    }

    const uint16_t* c_ktp = KTr::tp();
    for (uint32_t i = tid; i < KTr::kKp; i += 128u) s_k_tp[i] = c_ktp[i];
    const uint32_t* c_ktd = KTr::td();
    for (uint32_t i = tid; i < KTr::kS; i += 128u) {
        s_k_td[i] = make_uint2(c_ktd[i * 2u], c_ktd[i * 2u + 1u]);
    }
    const uint32_t* c_vtp = VTr::tp();
    for (uint32_t i = tid; i < VTr::kKp; i += 128u) s_v_tp[i] = c_vtp[i];
    const uint32_t* c_vtd = VTr::td();
    for (uint32_t i = tid; i < VTr::kS; i += 128u) {
        s_v_td[i] = make_uint4(c_vtd[i * 4u], c_vtd[i * 4u + 1u],
                               c_vtd[i * 4u + 2u], c_vtd[i * 4u + 3u]);
    }

    const uint64_t plane_idx =
        (static_cast<uint64_t>(args.layer) * args.num_pages + phys) * args.kv_heads + kv_head;
    const uint8_t* k_page = view.k_pool + plane_idx * kKPlaneBytes;
    const uint8_t* v_page = view.v_pool + plane_idx * kVPlaneBytes;

    if (tid < 16u) {
        const bool tok_ok = (page_start + tid) < max_visible_tokens;
        ks_dst[tid] = tok_ok
            ? __half2float(__ushort_as_half(
                  reinterpret_cast<const uint16_t*>(k_page + kKSvecOff)[tid]))
            : 0.0f;
        s_v_svec[tid] = tok_ok
            ? __half2float(__ushort_as_half(
                  reinterpret_cast<const uint16_t*>(v_page + kVSvecOff)[tid]))
            : 0.0f;
    }
    __syncthreads();

#pragma unroll
    for (uint32_t hd4 = 0u; hd4 < kVHalves; ++hd4) {
        const uint32_t d32 = hd4 * 4u + wave;
        I2 kA, kB;
        decode_k_slice32_to_i2<kKBits, kD32, kMode>(
            k_page, s_k_tp, s_k_td, d32, hi, lo, kA, kB);
        k_dst[(d32 * 2u + 0u) * 32u + lane] =
            make_uint2(static_cast<uint32_t>(kA[0]), static_cast<uint32_t>(kA[1]));
        k_dst[(d32 * 2u + 1u) * 32u + lane] =
            make_uint2(static_cast<uint32_t>(kB[0]), static_cast<uint32_t>(kB[1]));

        decode_v_slice32_to_tr_lds<kVBits, kD32, kMode>(
            v_page, s_v_tp, s_v_td, d32, hi, lo, s_v_tr[wave]);
        sr_kv_wave_lds_fence();
#pragma unroll
        for (uint32_t ns = 0u; ns < 2u; ++ns) {
            const short* vrow = &s_v_tr[wave][ns * 16u + lo][0];
            f16x8_t vf;
#pragma unroll
            for (uint32_t e = 0u; e < 4u; ++e) {
                const uint32_t t0 = hi * 4u + e;
                const uint32_t t1 = t0 + 8u;
                const float v0 = __half2float(__ushort_as_half(static_cast<uint16_t>(vrow[t0]))) *
                                 s_v_svec[t0];
                const float v1 = __half2float(__ushort_as_half(static_cast<uint16_t>(vrow[t1]))) *
                                 s_v_svec[t1];
                vf[e] = static_cast<_Float16>(fminf(65504.0f, fmaxf(-65504.0f, v0)));
                vf[4u + e] = static_cast<_Float16>(fminf(65504.0f, fmaxf(-65504.0f, v1)));
            }
            v_dst[(d32 * 2u + ns) * 32u + lane] = __builtin_bit_cast(uint4, vf);
        }
        sr_kv_wave_lds_fence();
    }
}

template <uint32_t kHeadDim, bool kPair>
__global__ __launch_bounds__(256, 2)
void sr_kv_prefill_rot_splitkv_kernel(
    PagedAttentionCommonArgs args,
    SrKvAttentionDeviceView view,
    const uint2* __restrict__ k_frag_pool,
    const uint4* __restrict__ v_frag_pool,
    const float* __restrict__ k_scale_pool,
    float* __restrict__ state_max,
    float* __restrict__ state_sum,
    uint32_t block_start,
    uint32_t block_pages,
    uint32_t start_block) {
    constexpr uint32_t kD16 = kHeadDim / 16u;
    constexpr uint32_t kOFrags = kD16 / 2u;
    constexpr uint32_t kDimsHalf = kHeadDim / 2u;
    constexpr uint32_t kElemsPerLane = kHeadDim / 32u;
    constexpr uint32_t kTileRows = kPair ? 32u : 64u;
    constexpr uint32_t kQStride = kHeadDim + 8u;
    constexpr uint32_t kOutStride = kHeadDim + 4u;
    constexpr uint32_t kPStride = 34u;

    __shared__ union {
        int8_t q_i8[4][16][kQStride];
        float out_rot[16][kOutStride];
    } main_s;
    __shared__ uint2 s_k_frag[2][kD16][32];
    __shared__ _Float16 s_p[4][16][kPStride];
    __shared__ float s_m_half[4][2][16];
    __shared__ float s_l_half[4][2][16];
    __shared__ float s_q_scale[64];
    __shared__ int32_t s_q_rsum[64];
    __shared__ uint32_t s_q_pos[kTileRows];
    __shared__ uint32_t s_q_min_pos[kTileRows];
    __shared__ float s_k_scale[32];

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;
    const uint32_t qt = wave >> 1u;
    const uint32_t nq = wave & 1u;

    const uint32_t row_base = static_cast<uint32_t>(blockIdx.x) * kTileRows;
    const uint32_t q_head0 = kPair ? (static_cast<uint32_t>(blockIdx.y) * 2u)
                                   : static_cast<uint32_t>(blockIdx.y);
    if (row_base >= args.rows || q_head0 >= args.q_heads) return;

    const uint32_t q_per_kv = args.q_heads / args.kv_heads;
    const uint32_t kv_head = q_head0 / q_per_kv;
    const uint32_t tile_rows =
        (args.rows - row_base < kTileRows) ? (args.rows - row_base) : kTileRows;
    const uint32_t slot = args.row_sequence_slots[row_base];
    const bool slot_ok = (slot < args.max_sequences);
    if (!slot_ok) return;

    if (tid < kTileRows) {
        if (tid < tile_rows) {
            const uint32_t qp = args.row_positions[row_base + tid];
            s_q_pos[tid] = qp;
            s_q_min_pos[tid] =
                (args.sliding_window != 0u && qp + 1u > args.sliding_window)
                    ? (qp + 1u - args.sliding_window)
                    : 0u;
        } else {
            s_q_pos[tid] = 0u;
            s_q_min_pos[tid] = 1u;
        }
    }
    __syncthreads();

    uint32_t max_vis = 0u;
    uint32_t min_vis = 0xFFFFFFFFu;
    for (uint32_t i = 0u; i < tile_rows; ++i) {
        if (s_q_pos[i] + 1u > max_vis) max_vis = s_q_pos[i] + 1u;
        if (s_q_min_pos[i] < min_vis) min_vis = s_q_min_pos[i];
    }
    if (min_vis > max_vis) min_vis = max_vis;

    const uint32_t block_end = block_start + block_pages * 16u;
    if (block_start >= max_vis || block_end <= min_vis) return;

    const bool first_for_tile = (block_start == start_block) || (block_start <= min_vis);
    const bool final_block = (block_end >= max_vis);

    const uint32_t page0 = (args.block_table_stride > 0u)
        ? args.block_tables[static_cast<uint64_t>(slot) * args.block_table_stride]
        : args.num_pages;
    const uint32_t sid0 =
        (page0 < args.num_pages && view.page_sink_ids != nullptr)
            ? view.page_sink_ids[page0]
            : 0xFFFFFFFFu;
    const bool use_stats =
        sid0 < view.sink_slots && view.stats_pool != nullptr && view.stats_state != nullptr &&
        view.stats_state[(static_cast<uint64_t>(sid0) * args.num_attention_layers + args.layer) *
                             args.kv_heads +
                         kv_head] != 0u;
    const uint64_t sbase = use_stats
        ? (((static_cast<uint64_t>(sid0) * args.num_attention_layers + args.layer) * args.kv_heads +
            kv_head) *
           (4u * kHeadDim))
        : 0ull;
    const float* u_k_ptr = use_stats ? (view.stats_pool + sbase + kHeadDim) : nullptr;
    const float* mu_v_ptr = use_stats ? (view.stats_pool + sbase + 2u * kHeadDim) : nullptr;
    const float* u_v_ptr = use_stats ? (view.stats_pool + sbase + 3u * kHeadDim) : nullptr;

#pragma unroll
    for (uint32_t qi = 0u; qi < 8u; ++qi) {
        const uint32_t q_idx = qi * 8u + wave;
        const uint32_t qt_i = q_idx >> 4u;
        const uint32_t ql_i = q_idx & 15u;
        const uint32_t qh_i = q_head0 + (kPair ? (qt_i >> 1u) : 0u);
        const uint32_t r_in_tile = kPair ? ((qt_i & 1u) * 16u + ql_i) : q_idx;
        if (r_in_tile < tile_rows && qh_i < args.q_heads) {
            const bf16_t* q_ptr = args.q +
                static_cast<uint64_t>(row_base + r_in_tile) * args.q_row_stride +
                static_cast<uint64_t>(qh_i) * kHeadDim + lane * kElemsPerLane;
            float qx[kElemsPerLane];
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                const uint32_t dim = lane * kElemsPerLane + j;
                const float v = __bfloat162float(__ushort_as_bfloat16(q_ptr[j].data));
                const float vk = use_stats
                    ? (1.0f / u_k_ptr[dim])
                    : detail::rotg4::sign_of(dim, detail::rotg4::kSaltKQ);
                qx[j] = v * vk;
            }
            if constexpr (kHeadDim == 256u) {
                detail::rotg4::wht32_warp(qx, lane);
            } else {
                detail::rotg4::wht128_warp(qx, lane);
            }
            float q_amax = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                q_amax = fmaxf(q_amax, fabsf(qx[j]));
            }
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 1, 32));
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 2, 32));
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 4, 32));
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 8, 32));
            q_amax = fmaxf(q_amax, __shfl_xor(q_amax, 16, 32));

            const float sq_val = (q_amax > 0.0f) ? (q_amax * (1.0f / 127.0f)) : 0.0f;
            const float inv_sq = (q_amax > 0.0f) ? (127.0f / q_amax) : 0.0f;
            int32_t rsum = 0;
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                int qi8 = (q_amax > 0.0f) ? static_cast<int>(lrintf(qx[j] * inv_sq)) : 0;
                qi8 = qi8 < -127 ? -127 : (qi8 > 127 ? 127 : qi8);
                main_s.q_i8[qt_i][ql_i][lane * kElemsPerLane + j] = static_cast<int8_t>(qi8);
                rsum += qi8;
            }
            rsum += __shfl_xor(rsum, 1, 32);
            rsum += __shfl_xor(rsum, 2, 32);
            rsum += __shfl_xor(rsum, 4, 32);
            rsum += __shfl_xor(rsum, 8, 32);
            rsum += __shfl_xor(rsum, 16, 32);
            if (lane == 0u) {
                s_q_scale[q_idx] = sq_val;
                s_q_rsum[q_idx] = rsum;
            }
        } else {
#pragma unroll
            for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                main_s.q_i8[qt_i][ql_i][lane * kElemsPerLane + j] = 0;
            }
            if (lane == 0u) {
                s_q_scale[q_idx] = 0.0f;
                s_q_rsum[q_idx] = 0;
            }
        }
    }
    __syncthreads();

    const uint32_t my_q_idx = qt * 16u + lo;
    const uint32_t my_qh = q_head0 + (kPair ? (qt >> 1u) : 0u);
    const uint32_t my_r_in_tile = kPair ? ((qt & 1u) * 16u + lo) : my_q_idx;
    const bool my_active = (my_r_in_tile < tile_rows) && (my_qh < args.q_heads);
    const uint32_t q_pos_lo = my_active ? s_q_pos[my_r_in_tile] : 0u;
    const uint32_t q_min_lo = my_active ? s_q_min_pos[my_r_in_tile] : 1u;
    const float q_scale_lo = s_q_scale[my_q_idx] * args.scale * kSrKvLog2E;
    const int32_t q_rsum_lo = s_q_rsum[my_q_idx];

    f32x8_t o_acc[kOFrags]{};
    float m_run = -1e30f;
    float l_run = 0.0f;

    if (!first_for_tile && my_active) {
        const uint64_t st_idx =
            static_cast<uint64_t>(row_base + my_r_in_tile) * args.q_heads + my_qh;
        m_run = state_max[st_idx];
        l_run = state_sum[st_idx];
        if (l_run > 0.0f) {
            const uint64_t out_row_base =
                static_cast<uint64_t>(row_base + my_r_in_tile) * args.output_row_stride +
                static_cast<uint64_t>(my_qh) * kHeadDim;
            if (args.output_dtype == PagedAttentionOutputDType::F32) {
                const float* op = static_cast<const float*>(args.output) + out_row_base;
#pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t d0 = nq * kDimsHalf + nt * 16u + hi * 8u;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        o_acc[nt][e] = op[d0 + e];
                    }
                }
            } else {
                const bf16_t* op = static_cast<const bf16_t*>(args.output) + out_row_base;
#pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t d0 = nq * kDimsHalf + nt * 16u + hi * 8u;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        o_acc[nt][e] = __bfloat162float(__ushort_as_bfloat16(op[d0 + e].data));
                    }
                }
            }
        }
    }

    const uint32_t vis_begin = (block_start > min_vis) ? block_start : min_vis;
    const uint32_t vis_end = (block_end < max_vis) ? block_end : max_vis;
    const uint32_t pg_begin = vis_begin >> 4u;
    const uint32_t pg_end = (vis_end + 15u) >> 4u;
    const uint32_t blk_pg0 = block_start >> 4u;

    const uint64_t kv_frag_head_base =
        static_cast<uint64_t>(kv_head) * block_pages * kD16 * 32u;
    const uint2* k_head_pool = k_frag_pool + kv_frag_head_base;
    const uint4* v_head_pool = v_frag_pool + kv_frag_head_base;
    const float* ks_head_pool =
        k_scale_pool + static_cast<uint64_t>(kv_head) * block_pages * 16u;

    constexpr uint32_t kKLoadCount = 2u * kD16 * 32u;

    for (uint32_t pg0 = pg_begin; pg0 < pg_end; pg0 += 2u) {
        const bool has_pg1 = (pg0 + 1u) < pg_end;
        const uint32_t lpg0 = pg0 - blk_pg0;
        const uint32_t lpg1 = lpg0 + 1u;
        const uint2* kp0 = k_head_pool + static_cast<uint64_t>(lpg0) * kD16 * 32u;
        const uint2* kp1 = k_head_pool + static_cast<uint64_t>(lpg1) * kD16 * 32u;

#pragma unroll
        for (uint32_t i = tid; i < kKLoadCount; i += 256u) {
            const uint32_t p_sel = i / (kD16 * 32u);
            const uint32_t rem = i - p_sel * (kD16 * 32u);
            const uint32_t d16 = rem >> 5u;
            const uint32_t ln = rem & 31u;
            s_k_frag[p_sel][d16][ln] = (p_sel == 0u)
                ? kp0[rem]
                : (has_pg1 ? kp1[rem] : make_uint2(0x80808080u, 0x80808080u));
        }
        if (tid < 32u) {
            s_k_scale[tid] = (tid < 16u)
                ? ks_head_pool[lpg0 * 16u + tid]
                : (has_pg1 ? ks_head_pool[lpg1 * 16u + (tid - 16u)] : 0.0f);
        }
        __syncthreads();

        const bool my_pg_valid = (nq == 0u) || has_pg1;
        const uint32_t my_page_start = (pg0 + nq) << 4u;
        f32x8_t scores{};
        float m_pg = -1e30f;

        if (my_pg_valid) {
            I8 scores_i32{};
#pragma unroll
            for (uint32_t d16 = 0u; d16 < kD16; ++d16) {
                const uint2 ku = s_k_frag[nq][d16][lane];
                const I2 kf{static_cast<int32_t>(ku.x), static_cast<int32_t>(ku.y)};
                const int8_t* qp = &main_s.q_i8[qt][lo][d16 * 16u + hi * 8u];
                uint32_t q0, q1;
                __builtin_memcpy(&q0, qp, 4u);
                __builtin_memcpy(&q1, qp + 4u, 4u);
                const I2 qf{static_cast<int32_t>(q0), static_cast<int32_t>(q1)};
                scores_i32 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    false, kf, true, qf, scores_i32, false);
            }
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) {
                const uint32_t t = hi * 8u + e;
                const uint32_t tpos = my_page_start + t;
                const bool tok_ok = my_active && (tpos >= q_min_lo) && (tpos <= q_pos_lo);
                const int32_t dot = scores_i32[e] - (q_rsum_lo << 7);
                const float sc =
                    static_cast<float>(dot) * (q_scale_lo * s_k_scale[nq * 16u + t]);
                scores[e] = tok_ok ? sc : -1e30f;
                m_pg = fmaxf(m_pg, scores[e]);
            }
            m_pg = fmaxf(m_pg, __shfl_xor(m_pg, 16, 32));
        } else {
#pragma unroll
            for (uint32_t e = 0u; e < 8u; ++e) scores[e] = -1e30f;
        }
        if (hi == 0u) s_m_half[qt][nq][lo] = m_pg;
        __syncthreads();

        const float m_tile = fmaxf(s_m_half[qt][0][lo], s_m_half[qt][1][lo]);
        const float m_new = fmaxf(m_run, m_tile);
        const float alpha = (m_run > -1e29f)
            ? ((m_tile > -1e29f) ? ((m_new == m_run) ? 1.0f : sr_kv_fast_exp2(m_run - m_new))
                                 : 1.0f)
            : 0.0f;

#pragma unroll
        for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
            o_acc[nt] *= alpha;
        }

        float l_sub = 0.0f;
        _Float16* p_dst = &s_p[qt][lo][nq * 16u + hi * 8u];
#pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const float p = (scores[e] > -1e29f) ? sr_kv_fast_exp2(scores[e] - m_new) : 0.0f;
            l_sub += p;
            p_dst[e] = static_cast<_Float16>(p);
        }
        const float l_pg = l_sub + __shfl_xor(l_sub, 16, 32);
        if (hi == 0u) s_l_half[qt][nq][lo] = l_pg;
        __syncthreads();

        l_run = l_run * alpha + (s_l_half[qt][0][lo] + s_l_half[qt][1][lo]);
        m_run = m_new;

        const _Float16* p_row = &s_p[qt][lo][0];
        const uint2 p0a = *reinterpret_cast<const uint2*>(p_row + hi * 4u);
        const uint2 p0b = *reinterpret_cast<const uint2*>(p_row + hi * 4u + 8u);
        const f16x8_t pf0 = __builtin_bit_cast(f16x8_t, make_uint4(p0a.x, p0a.y, p0b.x, p0b.y));

        const uint4* vp0 = v_head_pool + static_cast<uint64_t>(lpg0) * kD16 * 32u;
#pragma unroll
        for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
            const uint32_t d16 = nq * kOFrags + nt;
            const f16x8_t vf0 = __builtin_bit_cast(f16x8_t, vp0[d16 * 32u + lane]);
            o_acc[nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf0, pf0, o_acc[nt]);
        }

        if (has_pg1) {
            const uint2 p1a = *reinterpret_cast<const uint2*>(p_row + 16u + hi * 4u);
            const uint2 p1b = *reinterpret_cast<const uint2*>(p_row + 16u + hi * 4u + 8u);
            const f16x8_t pf1 =
                __builtin_bit_cast(f16x8_t, make_uint4(p1a.x, p1a.y, p1b.x, p1b.y));
            const uint4* vp1 = v_head_pool + static_cast<uint64_t>(lpg1) * kD16 * 32u;
#pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                const uint32_t d16 = nq * kOFrags + nt;
                const f16x8_t vf1 = __builtin_bit_cast(f16x8_t, vp1[d16 * 32u + lane]);
                o_acc[nt] =
                    __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(vf1, pf1, o_acc[nt]);
            }
        }
    }

    if (!final_block) {
        if (my_active) {
            if (nq == 0u && hi == 0u) {
                const uint64_t st_idx =
                    static_cast<uint64_t>(row_base + my_r_in_tile) * args.q_heads + my_qh;
                state_max[st_idx] = m_run;
                state_sum[st_idx] = l_run;
            }
            const uint64_t out_row_base =
                static_cast<uint64_t>(row_base + my_r_in_tile) * args.output_row_stride +
                static_cast<uint64_t>(my_qh) * kHeadDim;
            if (args.output_dtype == PagedAttentionOutputDType::F32) {
                float* op = static_cast<float*>(args.output) + out_row_base;
#pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t d0 = nq * kDimsHalf + nt * 16u + hi * 8u;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        op[d0 + e] = o_acc[nt][e];
                    }
                }
            } else {
                bf16_t* op = static_cast<bf16_t*>(args.output) + out_row_base;
#pragma unroll
                for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                    const uint32_t d0 = nq * kDimsHalf + nt * 16u + hi * 8u;
#pragma unroll
                    for (uint32_t e = 0u; e < 8u; ++e) {
                        op[d0 + e] = bf16_t{__bfloat16_as_ushort(__float2bfloat16(o_acc[nt][e]))};
                    }
                }
            }
        }
        return;
    }

    const float inv_l_lo = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    __syncthreads();

    for (uint32_t qt_out = 0u; qt_out < 4u; ++qt_out) {
        if (qt == qt_out) {
#pragma unroll
            for (uint32_t nt = 0u; nt < kOFrags; ++nt) {
                const uint32_t d0 = nq * kDimsHalf + nt * 16u + hi * 8u;
#pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    main_s.out_rot[lo][d0 + e] = o_acc[nt][e] * inv_l_lo;
                }
            }
        }
        __syncthreads();

        const uint32_t out_qh = q_head0 + (kPair ? (qt_out >> 1u) : 0u);
        const uint32_t out_r_off = kPair ? ((qt_out & 1u) * 16u) : (qt_out * 16u);
#pragma unroll
        for (uint32_t qi = 0u; qi < 2u; ++qi) {
            const uint32_t ql = qi * 8u + wave;
            const uint32_t r_in_tile = out_r_off + ql;
            if (r_in_tile < tile_rows && out_qh < args.q_heads) {
                float ox[kElemsPerLane];
#pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                    ox[j] = main_s.out_rot[ql][lane * kElemsPerLane + j];
                }
                if constexpr (kHeadDim == 256u) {
                    detail::rotg4::wht32_warp(ox, lane);
                } else {
                    detail::rotg4::wht128_warp(ox, lane);
                }
                const uint64_t out_base =
                    static_cast<uint64_t>(row_base + r_in_tile) * args.output_row_stride +
                    static_cast<uint64_t>(out_qh) * kHeadDim + lane * kElemsPerLane;
#pragma unroll
                for (uint32_t j = 0u; j < kElemsPerLane; ++j) {
                    const uint32_t dim = lane * kElemsPerLane + j;
                    const float val = use_stats
                        ? fmaf(ox[j], 1.0f / u_v_ptr[dim], mu_v_ptr[dim])
                        : (ox[j] * detail::rotg4::sign_of(dim, detail::rotg4::kSaltVO));
                    if (args.output_dtype == PagedAttentionOutputDType::F32) {
                        static_cast<float*>(args.output)[out_base + j] = val;
                    } else {
                        static_cast<bf16_t*>(args.output)[out_base + j] =
                            bf16_t{__bfloat16_as_ushort(__float2bfloat16(val))};
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <uint32_t kHeadDim>
hipError_t dispatch_unpack_rot_block(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    uint32_t block_start,
    uint32_t block_pages,
    uint32_t max_visible_tokens,
    uint2* k_frag_out,
    uint4* v_frag_out,
    float* k_scale_out,
    hipStream_t stream) {
    const dim3 grid(block_pages, common.kv_heads);
    const uint32_t kb = view.format.k_bits;
    const uint32_t vb = view.format.v_bits;
    const SrKVSeedMode mode = view.format.seed_mode;
    if (kb == 4u && vb == 3u && mode == SrKVSeedMode::Indep5) {
        sr_kv_unpack_rot_block_kernel<kHeadDim, 4u, 3u, SrKVSeedMode::Indep5>
            <<<grid, 128u, 0u, stream>>>(common, view, block_start, block_pages,
                                         max_visible_tokens, k_frag_out, v_frag_out, k_scale_out);
    } else if (kb == 4u && vb == 3u && mode == SrKVSeedMode::Ov424) {
        sr_kv_unpack_rot_block_kernel<kHeadDim, 4u, 3u, SrKVSeedMode::Ov424>
            <<<grid, 128u, 0u, stream>>>(common, view, block_start, block_pages,
                                         max_visible_tokens, k_frag_out, v_frag_out, k_scale_out);
    } else if (kb == 4u && vb == 4u && mode == SrKVSeedMode::Indep5) {
        sr_kv_unpack_rot_block_kernel<kHeadDim, 4u, 4u, SrKVSeedMode::Indep5>
            <<<grid, 128u, 0u, stream>>>(common, view, block_start, block_pages,
                                         max_visible_tokens, k_frag_out, v_frag_out, k_scale_out);
    } else if (kb == 4u && vb == 4u && mode == SrKVSeedMode::Ov424) {
        sr_kv_unpack_rot_block_kernel<kHeadDim, 4u, 4u, SrKVSeedMode::Ov424>
            <<<grid, 128u, 0u, stream>>>(common, view, block_start, block_pages,
                                         max_visible_tokens, k_frag_out, v_frag_out, k_scale_out);
    } else if (kb == 3u && vb == 3u && mode == SrKVSeedMode::Indep5) {
        sr_kv_unpack_rot_block_kernel<kHeadDim, 3u, 3u, SrKVSeedMode::Indep5>
            <<<grid, 128u, 0u, stream>>>(common, view, block_start, block_pages,
                                         max_visible_tokens, k_frag_out, v_frag_out, k_scale_out);
    } else if (kb == 3u && vb == 3u && mode == SrKVSeedMode::Ov424) {
        sr_kv_unpack_rot_block_kernel<kHeadDim, 3u, 3u, SrKVSeedMode::Ov424>
            <<<grid, 128u, 0u, stream>>>(common, view, block_start, block_pages,
                                         max_visible_tokens, k_frag_out, v_frag_out, k_scale_out);
    } else if (kb == 3u && vb == 4u && mode == SrKVSeedMode::Indep5) {
        sr_kv_unpack_rot_block_kernel<kHeadDim, 3u, 4u, SrKVSeedMode::Indep5>
            <<<grid, 128u, 0u, stream>>>(common, view, block_start, block_pages,
                                         max_visible_tokens, k_frag_out, v_frag_out, k_scale_out);
    } else {
        sr_kv_unpack_rot_block_kernel<kHeadDim, 3u, 4u, SrKVSeedMode::Ov424>
            <<<grid, 128u, 0u, stream>>>(common, view, block_start, block_pages,
                                         max_visible_tokens, k_frag_out, v_frag_out, k_scale_out);
    }
    return hipGetLastError();
}

}

hipError_t launch_attention_paged_sr_kv_split(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    float* partials,
    uint32_t splits,
    hipStream_t stream) {
    if (common.rows == 0u) return hipSuccess;
    if (!sr_kv_head_dim_supported(common.head_dim) || !sr_kv_format_valid(view.format) ||
        common.page_tokens != 16u || common.q_heads == 0u || common.kv_heads == 0u ||
        (common.q_heads % common.kv_heads) != 0u || common.q == nullptr ||
        view.k_pool == nullptr || view.v_pool == nullptr || partials == nullptr ||
        splits == 0u || splits > kSrKvMaxSplits) {
        return hipErrorInvalidValue;
    }
    if (common.head_dim == 128u) {
        return dispatch_split_dim<128u>(common, view, partials, splits, stream);
    }
    return dispatch_split_dim<256u>(common, view, partials, splits, stream);
}

hipError_t launch_attention_paged_sr_kv_reduce(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    const float* partials,
    uint32_t splits,
    hipStream_t stream) {
    if (common.rows == 0u) return hipSuccess;
    if (!sr_kv_head_dim_supported(common.head_dim) || common.output == nullptr ||
        partials == nullptr || splits == 0u || splits > kSrKvMaxSplits) {
        return hipErrorInvalidValue;
    }
    const uint64_t grid = static_cast<uint64_t>(common.rows) * common.q_heads;
    if (grid > UINT32_MAX) return hipErrorInvalidValue;
    if (common.head_dim == 128u) {
        sr_kv_reduce_kernel<128u><<<static_cast<uint32_t>(grid), 128u, 0u, stream>>>(
            common, view, partials, splits);
    } else {
        sr_kv_reduce_kernel<256u><<<static_cast<uint32_t>(grid), 256u, 0u, stream>>>(
            common, view, partials, splits);
    }
    return hipGetLastError();
}

hipError_t launch_attention_paged_sr_kv_prefill(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    hipStream_t stream) {
    if (common.rows == 0u) return hipSuccess;
    if (!sr_kv_head_dim_supported(common.head_dim) || !sr_kv_format_valid(view.format) ||
        common.page_tokens != 16u || common.q_heads == 0u || common.kv_heads == 0u ||
        (common.q_heads % common.kv_heads) != 0u || common.q == nullptr ||
        common.output == nullptr || view.k_pool == nullptr || view.v_pool == nullptr) {
        return hipErrorInvalidValue;
    }
    if (common.head_dim == 128u) {
        return dispatch_prefill_dim<128u>(common, view, stream);
    }
    return dispatch_prefill_dim<256u>(common, view, stream);
}

hipError_t launch_attention_paged_sr_kv_prefill_splitkv(
    const PagedAttentionCommonArgs& common,
    const SrKvAttentionDeviceView& view,
    void* scratch,
    uint64_t scratch_bytes,
    uint32_t max_visible_tokens,
    uint32_t min_visible_tokens,
    hipStream_t stream) {
    if (common.rows == 0u) return hipSuccess;
    if (!sr_kv_head_dim_supported(common.head_dim) || !sr_kv_format_valid(view.format) ||
        common.page_tokens != 16u || common.q_heads == 0u || common.kv_heads == 0u ||
        (common.q_heads % common.kv_heads) != 0u || common.q == nullptr ||
        common.output == nullptr || view.k_pool == nullptr || view.v_pool == nullptr) {
        return hipErrorInvalidValue;
    }
    if (scratch == nullptr || max_visible_tokens == 0u || common.block_mask != nullptr) {
        return launch_attention_paged_sr_kv_prefill(common, view, stream);
    }

    uint32_t block_tokens = kSrKvPrefillKvBlockTokens;
    while (block_tokens >= 128u &&
           sr_kv_prefill_splitkv_scratch_bytes(
               common.rows, common.q_heads, common.kv_heads, common.head_dim, block_tokens) >
               scratch_bytes) {
        block_tokens >>= 1u;
    }
    if (block_tokens < 128u) {
        return launch_attention_paged_sr_kv_prefill(common, view, stream);
    }

    const auto align256 = [](uint64_t x) noexcept -> uint64_t {
        return (x + 255ull) & ~255ull;
    };
    const uint64_t k_bytes =
        align256(static_cast<uint64_t>(common.kv_heads) * block_tokens * common.head_dim);
    const uint64_t v_bytes =
        align256(static_cast<uint64_t>(common.kv_heads) * block_tokens * common.head_dim * 2ull);
    const uint64_t ks_bytes =
        align256(static_cast<uint64_t>(common.kv_heads) * block_tokens * sizeof(float));
    const uint64_t state_bytes =
        align256(static_cast<uint64_t>(common.rows) * common.q_heads * sizeof(float));

    auto* base = static_cast<uint8_t*>(scratch);
    auto* k_frag = reinterpret_cast<uint2*>(base);
    auto* v_frag = reinterpret_cast<uint4*>(base + k_bytes);
    auto* k_scale = reinterpret_cast<float*>(base + k_bytes + v_bytes);
    auto* state_max = reinterpret_cast<float*>(base + k_bytes + v_bytes + ks_bytes);
    auto* state_sum = reinterpret_cast<float*>(base + k_bytes + v_bytes + ks_bytes + state_bytes);

    const uint32_t block_pages = block_tokens >> 4u;
    const uint32_t first_block_start =
        (common.sliding_window != 0u && min_visible_tokens > common.sliding_window)
            ? (((min_visible_tokens - common.sliding_window) / block_tokens) * block_tokens)
            : 0u;
    const uint32_t start_block =
        first_block_start < max_visible_tokens ? first_block_start : 0u;

    const uint32_t q_per_kv = common.q_heads / common.kv_heads;
    const bool use_pair = ((q_per_kv & 1u) == 0u) && (common.rows >= 32u);
    const dim3 attn_grid = use_pair
        ? dim3((common.rows + 31u) / 32u, common.q_heads / 2u)
        : dim3((common.rows + 63u) / 64u, common.q_heads);

    for (uint32_t block_start = start_block; block_start < max_visible_tokens;
         block_start += block_tokens) {
        const uint32_t rem_tokens = max_visible_tokens - block_start;
        const uint32_t cur_pages =
            (rem_tokens < block_tokens) ? ((rem_tokens + 15u) >> 4u) : block_pages;
        hipError_t uerr = (common.head_dim == 128u)
            ? dispatch_unpack_rot_block<128u>(
                  common, view, block_start, cur_pages, max_visible_tokens,
                  k_frag, v_frag, k_scale, stream)
            : dispatch_unpack_rot_block<256u>(
                  common, view, block_start, cur_pages, max_visible_tokens,
                  k_frag, v_frag, k_scale, stream);
        if (uerr != hipSuccess) return uerr;

        if (common.head_dim == 128u) {
            if (use_pair) {
                sr_kv_prefill_rot_splitkv_kernel<128u, true>
                    <<<attn_grid, 256u, 0u, stream>>>(
                        common, view, k_frag, v_frag, k_scale, state_max, state_sum,
                        block_start, cur_pages, start_block);
            } else {
                sr_kv_prefill_rot_splitkv_kernel<128u, false>
                    <<<attn_grid, 256u, 0u, stream>>>(
                        common, view, k_frag, v_frag, k_scale, state_max, state_sum,
                        block_start, cur_pages, start_block);
            }
        } else {
            if (use_pair) {
                sr_kv_prefill_rot_splitkv_kernel<256u, true>
                    <<<attn_grid, 256u, 0u, stream>>>(
                        common, view, k_frag, v_frag, k_scale, state_max, state_sum,
                        block_start, cur_pages, start_block);
            } else {
                sr_kv_prefill_rot_splitkv_kernel<256u, false>
                    <<<attn_grid, 256u, 0u, stream>>>(
                        common, view, k_frag, v_frag, k_scale, state_max, state_sum,
                        block_start, cur_pages, start_block);
            }
        }
        const hipError_t aerr = hipGetLastError();
        if (aerr != hipSuccess) return aerr;
    }
    return hipSuccess;
}

hipError_t launch_sr_kv_qk_parity_probe(
    const int8_t* q_i8,
    const int32_t* q_row_sum,
    const uint8_t* k_plane_page,
    int32_t* out_dots_16x16,
    uint32_t head_dim,
    uint32_t k_bits,
    SrKVSeedMode seed_mode,
    hipStream_t stream) {
    if (!sr_kv_head_dim_supported(head_dim) || !sr_kv_bits_supported(k_bits)) {
        return hipErrorInvalidValue;
    }
    if (head_dim == 128u) {
        if (k_bits == 3u && seed_mode == SrKVSeedMode::Indep5)
            sr_kv_qk_parity_kernel<128u, 3u, SrKVSeedMode::Indep5><<<1u, 32u, 0u, stream>>>(
                q_i8, q_row_sum, k_plane_page, out_dots_16x16);
        else if (k_bits == 3u)
            sr_kv_qk_parity_kernel<128u, 3u, SrKVSeedMode::Ov424><<<1u, 32u, 0u, stream>>>(
                q_i8, q_row_sum, k_plane_page, out_dots_16x16);
        else if (seed_mode == SrKVSeedMode::Indep5)
            sr_kv_qk_parity_kernel<128u, 4u, SrKVSeedMode::Indep5><<<1u, 32u, 0u, stream>>>(
                q_i8, q_row_sum, k_plane_page, out_dots_16x16);
        else
            sr_kv_qk_parity_kernel<128u, 4u, SrKVSeedMode::Ov424><<<1u, 32u, 0u, stream>>>(
                q_i8, q_row_sum, k_plane_page, out_dots_16x16);
    } else {
        if (k_bits == 3u && seed_mode == SrKVSeedMode::Indep5)
            sr_kv_qk_parity_kernel<256u, 3u, SrKVSeedMode::Indep5><<<1u, 32u, 0u, stream>>>(
                q_i8, q_row_sum, k_plane_page, out_dots_16x16);
        else if (k_bits == 3u)
            sr_kv_qk_parity_kernel<256u, 3u, SrKVSeedMode::Ov424><<<1u, 32u, 0u, stream>>>(
                q_i8, q_row_sum, k_plane_page, out_dots_16x16);
        else if (seed_mode == SrKVSeedMode::Indep5)
            sr_kv_qk_parity_kernel<256u, 4u, SrKVSeedMode::Indep5><<<1u, 32u, 0u, stream>>>(
                q_i8, q_row_sum, k_plane_page, out_dots_16x16);
        else
            sr_kv_qk_parity_kernel<256u, 4u, SrKVSeedMode::Ov424><<<1u, 32u, 0u, stream>>>(
                q_i8, q_row_sum, k_plane_page, out_dots_16x16);
    }
    return hipGetLastError();
}

hipError_t launch_sr_kv_pv_parity_probe(
    const _Float16* p_f16_16x16,
    const uint8_t* v_plane_page,
    float* out_16xd,
    uint32_t head_dim,
    uint32_t v_bits,
    SrKVSeedMode seed_mode,
    hipStream_t stream) {
    if (!sr_kv_head_dim_supported(head_dim) || !sr_kv_bits_supported(v_bits)) {
        return hipErrorInvalidValue;
    }
    if (head_dim == 128u) {
        if (v_bits == 3u && seed_mode == SrKVSeedMode::Indep5)
            sr_kv_pv_parity_kernel<128u, 3u, SrKVSeedMode::Indep5><<<1u, 32u, 0u, stream>>>(
                p_f16_16x16, v_plane_page, out_16xd);
        else if (v_bits == 3u)
            sr_kv_pv_parity_kernel<128u, 3u, SrKVSeedMode::Ov424><<<1u, 32u, 0u, stream>>>(
                p_f16_16x16, v_plane_page, out_16xd);
        else if (seed_mode == SrKVSeedMode::Indep5)
            sr_kv_pv_parity_kernel<128u, 4u, SrKVSeedMode::Indep5><<<1u, 32u, 0u, stream>>>(
                p_f16_16x16, v_plane_page, out_16xd);
        else
            sr_kv_pv_parity_kernel<128u, 4u, SrKVSeedMode::Ov424><<<1u, 32u, 0u, stream>>>(
                p_f16_16x16, v_plane_page, out_16xd);
    } else {
        if (v_bits == 3u && seed_mode == SrKVSeedMode::Indep5)
            sr_kv_pv_parity_kernel<256u, 3u, SrKVSeedMode::Indep5><<<1u, 32u, 0u, stream>>>(
                p_f16_16x16, v_plane_page, out_16xd);
        else if (v_bits == 3u)
            sr_kv_pv_parity_kernel<256u, 3u, SrKVSeedMode::Ov424><<<1u, 32u, 0u, stream>>>(
                p_f16_16x16, v_plane_page, out_16xd);
        else if (seed_mode == SrKVSeedMode::Indep5)
            sr_kv_pv_parity_kernel<256u, 4u, SrKVSeedMode::Indep5><<<1u, 32u, 0u, stream>>>(
                p_f16_16x16, v_plane_page, out_16xd);
        else
            sr_kv_pv_parity_kernel<256u, 4u, SrKVSeedMode::Ov424><<<1u, 32u, 0u, stream>>>(
                p_f16_16x16, v_plane_page, out_16xd);
    }
    return hipGetLastError();
}

}
