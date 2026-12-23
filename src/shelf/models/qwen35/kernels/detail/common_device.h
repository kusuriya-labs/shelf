#pragma once

#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/rotg4_encode.h>
#include <shelf/kernels/fused/detail/rotg4_far_lru_device.h>
#include <shelf/kernels/fused/exl3/group_body.h>
#include <shelf/models/qwen35/kernels/megakernel.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_half.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/fp8/fp8_frag.h>
#include <shelf/kernels/types/program_status.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace shelf::kernel::gdn_dense_detail {

using namespace exl3_detail;
using namespace exl3_detail::mul24;
namespace rot = detail::rotg4;

using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x4_t = float __attribute__((ext_vector_type(4)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using i32x4_t = int32_t __attribute__((ext_vector_type(4)));
using u32x2_t = uint32_t __attribute__((ext_vector_type(2)));
using u32x4_t = uint32_t __attribute__((ext_vector_type(4)));
using short2_t = short __attribute__((ext_vector_type(2)));
using short8_t = short __attribute__((ext_vector_type(8)));

template <typename T>
using GlobalPtr = T __attribute__((address_space(1)))*;
template <typename T>
using ConstGlobalPtr = const T __attribute__((address_space(1)))*;

constexpr uint32_t kGrid = kGdnDenseGrid;
constexpr uint32_t kThreads = kGdnDenseThreads;
constexpr quantization::WeightFormat kEncBf16 = quantization::WeightFormat::Bf16;
constexpr quantization::WeightFormat kEncFp8 = quantization::WeightFormat::Fp8Block128;
constexpr quantization::WeightFormat kEncInt8W32 = quantization::WeightFormat::Int8W32;
constexpr float kFp8E4M3Max = 448.0f;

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

__device__ __forceinline__ uint32_t load_nt_u32(ConstGlobalPtr<uint32_t> p) {
    return __builtin_nontemporal_load(p);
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

__device__ __forceinline__ float bf16_ptr(const bf16_t* p) {
    return __bfloat162float(__ushort_as_bfloat16(p->data));
}

__device__ __forceinline__ float bf16_short(short s) {
    return __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(s)));
}

__device__ __forceinline__ bf16_t to_bf16(float x) {
    return bf16_t{__bfloat16_as_ushort(__float2bfloat16(x))};
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void grid_barrier(GdnDenseCtrl* ctrl, uint64_t& base_epoch, uint32_t tid) {
    GlobalPtr<GdnDenseCtrl> gctrl = as_global(ctrl);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (tid == 0u) {
        const uint64_t target = ++base_epoch;
        const uint64_t expected = target << 7u;
        const uint64_t prev =
            __scoped_atomic_fetch_add(&gctrl->arrival, 1ull, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (prev == expected - 1ull) {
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

__device__ __forceinline__ int32_t signed_dot4(int32_t weights, int32_t codes, int32_t accum) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, weights, true, codes, accum, false);
#else
    (void)weights;
    (void)codes;
    return accum;
#endif
}

__device__ __forceinline__ uint32_t fp8_encode_x4(float x0, float x1, float x2, float x3) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    auto sat = [](float x) -> float {
        const uint32_t bits = __float_as_uint(x);
        const bool is_nan = (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        return is_nan ? x : __builtin_amdgcn_fmed3f(x, kFp8E4M3Max, -kFp8E4M3Max);
    };
    uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(sat(x0), sat(x1), 0u, false);
    packed = __builtin_amdgcn_cvt_pk_fp8_f32(sat(x2), sat(x3), packed, true);
    return packed;
#else
    return static_cast<uint32_t>(::shelf::quantization::codec::device::e4m3_encode_u8(x0)) |
           (static_cast<uint32_t>(::shelf::quantization::codec::device::e4m3_encode_u8(x1)) << 8u) |
           (static_cast<uint32_t>(::shelf::quantization::codec::device::e4m3_encode_u8(x2)) << 16u) |
           (static_cast<uint32_t>(::shelf::quantization::codec::device::e4m3_encode_u8(x3)) << 24u);
#endif
}

__device__ __forceinline__ float4 fp8_decode_x4(uint32_t w) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    using float2_t = float __attribute__((ext_vector_type(2)));
    const float2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), false);
    const float2_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(static_cast<int>(w), true);
    return make_float4(lo[0], lo[1], hi[0], hi[1]);
#else
    return make_float4(
        ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w & 0xFFu)),
        ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 8u) & 0xFFu)),
        ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>((w >> 16u) & 0xFFu)),
        ::shelf::quantization::codec::device::e4m3_decode_f32(static_cast<uint8_t>(w >> 24u)));
#endif
}

__device__ __forceinline__ uint32_t quantize_128_chunk(
    float v0, float v1, float v2, float v3, uint32_t lane, float& scale_out) {
    exl3_detail::fwht128(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128;
    v1 *= kInvSqrt128;
    v2 *= kInvSqrt128;
    v3 *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        peak = fmaxf(peak, __shfl_xor(peak, off, 32));
    }
    const float scale = peak / 127.0f;
    scale_out = scale;
    auto enc = [&](float x) -> uint32_t {
        if (scale <= 0.0f) return 0u;
        const float q = __fdiv_rn(x, scale);
        return static_cast<uint32_t>(static_cast<int32_t>(
                   fminf(127.0f, fmaxf(-128.0f, rintf(q))))) & 0xFFu;
    };
    return enc(v0) | (enc(v1) << 8u) | (enc(v2) << 16u) | (enc(v3) << 24u);
}

__device__ __forceinline__ void quantize_128_chunk_suh(
    const bf16_t* src128, const uint16_t* suh128, uint32_t lane,
    uint32_t* q_codes32, float* q_scale_out) {
    const uint32_t col = lane * 4u;
    const float v0 = bf16_ptr(src128 + col + 0u) * f16_bits_to_f32(suh128[col + 0u]);
    const float v1 = bf16_ptr(src128 + col + 1u) * f16_bits_to_f32(suh128[col + 1u]);
    const float v2 = bf16_ptr(src128 + col + 2u) * f16_bits_to_f32(suh128[col + 2u]);
    const float v3 = bf16_ptr(src128 + col + 3u) * f16_bits_to_f32(suh128[col + 3u]);
    float scale = 0.0f;
    q_codes32[lane] = quantize_128_chunk(v0, v1, v2, v3, lane, scale);
    if (lane == 0u) *q_scale_out = scale;
}

__device__ __forceinline__ uint32_t quantize_128_chunk_fp8(
    float v0, float v1, float v2, float v3, uint32_t lane, float& scale_out) {
    (void)lane;
    const float f0 = isfinite(v0) ? v0 : 0.0f;
    const float f1 = isfinite(v1) ? v1 : 0.0f;
    const float f2 = isfinite(v2) ? v2 : 0.0f;
    const float f3 = isfinite(v3) ? v3 : 0.0f;
    float peak = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        peak = fmaxf(peak, __shfl_xor(peak, off, 32));
    }
    const float scale = peak > 0.0f ? (peak / kFp8E4M3Max) : 0.0f;
    if (scale <= 0.0f) {
        scale_out = 0.0f;
        return 0u;
    }
    const float inv = 1.0f / scale;
    if (!isfinite(inv)) {
        scale_out = 0.0f;
        return 0u;
    }
    scale_out = scale;
    return fp8_encode_x4(f0 * inv, f1 * inv, f2 * inv, f3 * inv);
}

__device__ __forceinline__ void quantize_128_chunk_fp8_bf16(
    const bf16_t* src128, uint32_t lane, uint32_t* q_codes32, float* q_scale_out) {
    const uint32_t col = lane * 4u;
    float scale = 0.0f;
    q_codes32[lane] = quantize_128_chunk_fp8(
        bf16_ptr(src128 + col + 0u),
        bf16_ptr(src128 + col + 1u),
        bf16_ptr(src128 + col + 2u),
        bf16_ptr(src128 + col + 3u),
        lane, scale);
    if (lane == 0u) *q_scale_out = scale;
}

__device__ __forceinline__ f32x8_t wmma_f32_16x16x16_fp8(
    int32x2_t a, int32x2_t b, f32x8_t acc) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, acc);
#else
    (void)a;
    (void)b;
    return acc;
#endif
}

__device__ __forceinline__ void rotate_out_128_bf16(
    const float* yprime128, const uint16_t* svh128, bf16_t* dst128, uint32_t tid) {
    if (tid < 32u) {
        const uint32_t lane = tid;
        const uint32_t col = lane * 4u;
        float v0 = yprime128[col + 0u];
        float v1 = yprime128[col + 1u];
        float v2 = yprime128[col + 2u];
        float v3 = yprime128[col + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        dst128[col + 0u] = to_bf16((v0 * kInvSqrt128) * f16_bits_to_f32(svh128[col + 0u]));
        dst128[col + 1u] = to_bf16((v1 * kInvSqrt128) * f16_bits_to_f32(svh128[col + 1u]));
        dst128[col + 2u] = to_bf16((v2 * kInvSqrt128) * f16_bits_to_f32(svh128[col + 2u]));
        dst128[col + 3u] = to_bf16((v3 * kInvSqrt128) * f16_bits_to_f32(svh128[col + 3u]));
    }
    lds_barrier();
}

__device__ __forceinline__ void rotate_out_128_bf16_m(
    const float* yprime_m, uint32_t yprime_m_stride, const uint16_t* svh128,
    bf16_t* dst_base, uint32_t dst_row_stride, uint32_t m_count, uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col = lane * 4u;
    const float sv0 = f16_bits_to_f32(svh128[col + 0u]);
    const float sv1 = f16_bits_to_f32(svh128[col + 1u]);
    const float sv2 = f16_bits_to_f32(svh128[col + 2u]);
    const float sv3 = f16_bits_to_f32(svh128[col + 3u]);
    for (uint32_t m = warp; m < m_count; m += 8u) {
        const float* yp = yprime_m + static_cast<size_t>(m) * yprime_m_stride;
        float v0 = yp[col + 0u];
        float v1 = yp[col + 1u];
        float v2 = yp[col + 2u];
        float v3 = yp[col + 3u];
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        bf16_t* dst = dst_base + static_cast<size_t>(m) * dst_row_stride;
        dst[col + 0u] = to_bf16((v0 * kInvSqrt128) * sv0);
        dst[col + 1u] = to_bf16((v1 * kInvSqrt128) * sv1);
        dst[col + 2u] = to_bf16((v2 * kInvSqrt128) * sv2);
        dst[col + 3u] = to_bf16((v3 * kInvSqrt128) * sv3);
    }
    lds_barrier();
}

__device__ __forceinline__ void resolve_exl3_block(
    const runtime::WeightSlot& w, uint32_t nb,
    const uint32_t*& trellis_out, uint32_t& rate_x2_out,
    uint32_t& local_nt_base_out, bool& nmajor_out) {
    const uint32_t* base = static_cast<const uint32_t*>(w.payload.exl3.codes);
    if (w.payload.exl3.ka == 0u && w.payload.exl3.rate_blocks != nullptr) {
        const auto* rbs =
            static_cast<const ::shelf::quantization::exl3::RateBlock*>(w.payload.exl3.rate_blocks);
        const auto& rb = rbs[nb];
        trellis_out = base + rb.word_offset;
        rate_x2_out = rb.rate_x2;
        local_nt_base_out = 0u;
        nmajor_out = true;
    } else {
        trellis_out = base;
        rate_x2_out = 2u * w.payload.exl3.ka + static_cast<uint32_t>(w.payload.exl3.half_rate);
        local_nt_base_out = nb * 8u;
        nmajor_out = (w.payload.exl3.cpu_nmajor == 0u);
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
    const uint32_t max_rel_end = (7u * rate_x2 + (rate_x2 & 1u)) / 2u + 16u;
    const uint32_t w2 = (off + max_rel_end > 64u) ? tile[i2] : 0u;
    const uint64_t u01 = prepare_dynamic_u01(w0, w1, w2, off);
    uint32_t packed0 = 0u;
    uint32_t packed1 = 0u;
#pragma clang loop unroll(disable)
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t state = trellis_state_dynamic64(u01, w2, off, rate_x2, i);
        const uint32_t b = __builtin_amdgcn_udot4(__umul24(state, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
        if (i < 4u) packed0 |= b << (i * 8u);
        else packed1 |= b << ((i - 4u) * 8u);
    }
    int32x2_t a;
    a[0] = static_cast<int32_t>(packed0 ^ 0x80808080u);
    a[1] = static_cast<int32_t>(packed1 ^ 0x80808080u);
    return a;
}

template <bool kFastBias = true>
__device__ __forceinline__ int32x2_t decode_exl3_tile_a_rate9_step(
    uint32_t r_a, uint32_t r_b, uint32_t lane, uint32_t shift) {
    const uint32_t base_bit = (lane * 36u + 1140u) % 1152u;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 == 35u) ? 0u : (i0 + 1u);
    const uint32_t i2 = (i1 == 35u) ? 0u : (i1 + 1u);
    auto pick = [&](uint32_t idx) -> uint32_t {
        const uint32_t p = idx + shift;
        const uint32_t lo = static_cast<uint32_t>(__shfl(static_cast<int>(r_a), static_cast<int>(p & 31u)));
        const uint32_t hi = static_cast<uint32_t>(__shfl(static_cast<int>(r_b), static_cast<int>(p & 31u)));
        return (p >= 32u) ? hi : lo;
    };
    const uint32_t w0 = pick(i0);
    const uint32_t w1 = pick(i1);
    const uint32_t w2 = pick(i2);
    uint32_t ua = 0u, ub = 0u;
    prepare_half_windows<9u>(w0, w1, w2, off, lane, ua, ub);
    uint32_t bias_c = 0x80C0u;
    if constexpr (!kFastBias) {
        asm("" : "+v"(bias_c));
    }
    int32x2_t a;
    a[0] = fast_pack4_b3_signed(
        trellis_state_half9(ua, ub, 0u),
        trellis_state_half9(ua, ub, 1u),
        trellis_state_half9(ua, ub, 2u),
        trellis_state_half9(ua, ub, 3u), bias_c);
    a[1] = fast_pack4_b3_signed(
        trellis_state_half9(ua, ub, 4u),
        trellis_state_half9(ua, ub, 5u),
        trellis_state_half9(ua, ub, 6u),
        trellis_state_half9(ua, ub, 7u), bias_c);
    return a;
}

template <bool kFastBias = true>
__device__ __forceinline__ int32x2_t decode_exl3_tile_a_rate7_step(
    uint32_t r_a, uint32_t r_b, uint32_t lane, uint32_t shift) {
    const uint32_t base_bit = (lane * 28u + 883u) % 896u;
    const uint32_t off = base_bit & 31u;
    const uint32_t i0 = base_bit >> 5u;
    const uint32_t i1 = (i0 == 27u) ? 0u : (i0 + 1u);
    auto pick = [&](uint32_t idx) -> uint32_t {
        const uint32_t p = idx + shift;
        const uint32_t lo = static_cast<uint32_t>(__shfl(static_cast<int>(r_a), static_cast<int>(p & 31u)));
        const uint32_t hi = static_cast<uint32_t>(__shfl(static_cast<int>(r_b), static_cast<int>(p & 31u)));
        return (p >= 32u) ? hi : lo;
    };
    const uint32_t w0 = pick(i0);
    const uint32_t w1 = pick(i1);
    uint32_t ua = 0u, ub = 0u;
    prepare_half_windows<7u>(w0, w1, 0u, off, lane, ua, ub);
    uint32_t bias_c = 0x80C0u;
    if constexpr (!kFastBias) {
        asm("" : "+v"(bias_c));
    }
    int32x2_t a;
    a[0] = fast_pack4_b3_signed(
        trellis_state_half7(ua, ub, 0u),
        trellis_state_half7(ua, ub, 1u),
        trellis_state_half7(ua, ub, 2u),
        trellis_state_half7(ua, ub, 3u), bias_c);
    a[1] = fast_pack4_b3_signed(
        trellis_state_half7(ua, ub, 4u),
        trellis_state_half7(ua, ub, 5u),
        trellis_state_half7(ua, ub, 6u),
        trellis_state_half7(ua, ub, 7u), bias_c);
    return a;
}

__device__ __forceinline__ void gemv_exl3_prequant_f32(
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
    asm("" : "+v"(tid));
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
                    for (uint32_t s_i = 0u; s_i < 4u; ++s_i) dst[s_i] = load_nt_u32(wp_fast + s_i * 32u);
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
                    if (kh == 0u || kc + 1u < kc1_u) load4(nxt);
#pragma unroll
                    for (uint32_t ks = 0u; ks < 4u; ++ks) {
                        const int32x2_t a = fast_decode_tile_rate8<true>(cur[ks], lane);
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
        } else if (rate_u == 9u && nm_u) {
            ConstGlobalPtr<uint32_t> wp_fast = wp + lane;
            uint32_t c0 = load_nt_u32(wp_fast + 0u);
            uint32_t c1 = load_nt_u32(wp_fast + 32u);
            uint32_t c2 = load_nt_u32(wp_fast + 64u);
            uint32_t c3 = load_nt_u32(wp_fast + 96u);
            uint32_t c4 = load_nt_u32(wp_fast + 128u);
            wp_fast += 160u;
            const uint32_t lbase = lane_high * 2u;
            for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
                const uint32_t qk = kc - q_kc_base_u;
                const uint32_t qw = q_codes_u32[qk * 32u + lane];
                const float row_scale = q_scales[qk];
                int32_t acci = 0;
                uint32_t n0 = load_nt_u32(wp_fast + 0u);
                uint32_t n1 = load_nt_u32(wp_fast + 32u);
                uint32_t n2 = load_nt_u32(wp_fast + 64u);
                uint32_t n3 = load_nt_u32(wp_fast + 96u);
                wp_fast += 128u;
                uint32_t r0 = c0, r1 = c1, r2 = c2, r3 = c3, r4 = c4;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 4u; ++ks) {
                    const int32x2_t a = decode_exl3_tile_a_rate9_step<true>(r0, r1, lane, ks << 2u);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4;
                    const uint32_t bw0 = __shfl(qw, ks * 4u + lbase);
                    const uint32_t bw1 = __shfl(qw, ks * 4u + lbase + 1u);
                    acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                    acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                }
                if (kc + 1u < kc1_u) {
                    c0 = load_nt_u32(wp_fast + 0u);
                    c1 = load_nt_u32(wp_fast + 32u);
                    c2 = load_nt_u32(wp_fast + 64u);
                    c3 = load_nt_u32(wp_fast + 96u);
                    c4 = load_nt_u32(wp_fast + 128u);
                    wp_fast += 160u;
                }
                r1 = n0; r2 = n1; r3 = n2; r4 = n3;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 4u; ks < 8u; ++ks) {
                    const int32x2_t a = decode_exl3_tile_a_rate9_step<true>(r0, r1, lane, ks << 2u);
                    r0 = r1; r1 = r2; r2 = r3; r3 = r4;
                    const uint32_t bw0 = __shfl(qw, ks * 4u + lbase);
                    const uint32_t bw1 = __shfl(qw, ks * 4u + lbase + 1u);
                    acci = signed_dot4(a[0], static_cast<int32_t>(bw0), acci);
                    acci = signed_dot4(a[1], static_cast<int32_t>(bw1), acci);
                }
                acci += __shfl_xor(acci, 16u);
                acc += static_cast<float>(acci) * row_scale;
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
                uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
#pragma clang loop unroll(disable)
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    int32x2_t a;
                    if (rate_u == 7u && nm_u) {
                        if (ks == 0u) {
                            w0 = load_nt_u32(wp_fast + 0u);
                            w1 = load_nt_u32(wp_fast + 32u);
                            w2 = load_nt_u32(wp_fast + 64u);
                            w3 = load_nt_u32(wp_fast + 96u);
                            wp_fast += 128u;
                            a = decode_exl3_tile_a_rate7_step<true>(w0, w0, lane, 0u);
                        } else {
                            if (ks == 4u) {
                                w1 = load_nt_u32(wp_fast + 0u);
                                w2 = load_nt_u32(wp_fast + 32u);
                                w3 = load_nt_u32(wp_fast + 64u);
                                wp_fast += 96u;
                            }
                            a = decode_exl3_tile_a_rate7_step<true>(w0, w1, lane, (32u - (ks << 2u)) & 31u);
                            w0 = w1; w1 = w2; w2 = w3;
                        }
                    } else {
                        uint32_t rate_v = rate_u;
                        asm("" : "+v"(rate_v));
                        a = decode_exl3_tile_a(wp, rate_v, lane);
                        wp += step_v;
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

__device__ __forceinline__ void gemv_fp8_prequant_f32(
    const uint8_t* w_codes,
    const float* w_scales,
    uint32_t w_scale_stride_bytes,
    uint32_t w_scale_group,
    const uint32_t* __restrict__ q_codes_u32,
    const float* __restrict__ q_scales,
    uint32_t nb,
    uint32_t k,
    uint32_t kc0,
    uint32_t kc1,
    float* partial_out128,
    uint32_t tid) {
    const uint32_t kc0_u = uniform_u32(kc0);
    const uint32_t kc1_u = uniform_u32(kc1);
    const uint32_t scale_col_shift = uniform_u32(w_scale_group == 128u ? 1u : 0u);
    asm("" : "+v"(tid));
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m_lane = lane & 15u;
    const uint32_t k_group = lane >> 4u;
    const uint32_t kg2 = k_group * 2u;

    const uint8_t* wrow = w_codes +
        static_cast<uint64_t>(nb * 8u + warp) * (static_cast<uint64_t>(k) * 16u) +
        static_cast<uint64_t>(lane) * ::shelf::quantization::fp8::kFragLaneBytes;
    const float* wsrow = w_scales +
        static_cast<uint64_t>(nb) * (w_scale_stride_bytes >> 2u);

    float acc = 0.0f;
    for (uint32_t kc = kc0_u; kc < kc1_u; ++kc) {
        const float as = q_scales[kc];
        const uint32_t* qc = q_codes_u32 + static_cast<size_t>(kc) * 32u;
#pragma unroll
        for (uint32_t bj = 0u; bj < 2u; ++bj) {
            const uint32_t blk = kc * 2u + bj;
            ConstGlobalPtr<i32x4_t> wp = reinterpret_cast<ConstGlobalPtr<i32x4_t>>(
                as_global(wrow + static_cast<size_t>(blk) * ::shelf::quantization::fp8::kFragBlockBytes));
            const i32x4_t wl = __builtin_nontemporal_load(wp);
            const i32x4_t wh = __builtin_nontemporal_load(wp + 1);
            const float ws = wsrow[blk >> scale_col_shift];
            const uint32_t base = bj * 16u + kg2;
            const u32x2_t q0 = *reinterpret_cast<const u32x2_t*>(qc + base + 0u);
            const u32x2_t q1 = *reinterpret_cast<const u32x2_t*>(qc + base + 4u);
            const u32x2_t q2 = *reinterpret_cast<const u32x2_t*>(qc + base + 8u);
            const u32x2_t q3 = *reinterpret_cast<const u32x2_t*>(qc + base + 12u);
            f32x8_t c{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            c = wmma_f32_16x16x16_fp8(
                int32x2_t{static_cast<int32_t>(q0[0]), static_cast<int32_t>(q0[1])},
                int32x2_t{wl[0], wl[1]}, c);
            c = wmma_f32_16x16x16_fp8(
                int32x2_t{static_cast<int32_t>(q1[0]), static_cast<int32_t>(q1[1])},
                int32x2_t{wl[2], wl[3]}, c);
            c = wmma_f32_16x16x16_fp8(
                int32x2_t{static_cast<int32_t>(q2[0]), static_cast<int32_t>(q2[1])},
                int32x2_t{wh[0], wh[1]}, c);
            c = wmma_f32_16x16x16_fp8(
                int32x2_t{static_cast<int32_t>(q3[0]), static_cast<int32_t>(q3[1])},
                int32x2_t{wh[2], wh[3]}, c);
            acc = __fmaf_rn(c[0], ws * as, acc);
        }
    }

    if (k_group == 0u) {
        partial_out128[warp * 16u + m_lane] = acc;
    }
    lds_barrier();
}

__device__ __forceinline__ void gemv_bf16_block_f32(
    const bf16_t* w_base, const bf16_t* x_in,
    uint32_t nb, uint32_t k, uint32_t kc0, uint32_t kc1,
    float* partial_out128, uint32_t tid) {
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t row0 = nb * 128u + warp * 16u;
    const uint32_t k0 = kc0 * 128u;
    const uint32_t k1 = kc1 * 128u;
    for (uint32_t r = 0u; r < 16u; ++r) {
        const bf16_t* wr = w_base + static_cast<uint64_t>(row0 + r) * k;
        float acc = 0.0f;
        for (uint32_t c = k0 + lane * 4u; c < k1; c += 128u) {
            acc = __fmaf_rn(bf16_ptr(wr + c + 0u), bf16_ptr(x_in + c + 0u), acc);
            acc = __fmaf_rn(bf16_ptr(wr + c + 1u), bf16_ptr(x_in + c + 1u), acc);
            acc = __fmaf_rn(bf16_ptr(wr + c + 2u), bf16_ptr(x_in + c + 2u), acc);
            acc = __fmaf_rn(bf16_ptr(wr + c + 3u), bf16_ptr(x_in + c + 3u), acc);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) acc += __shfl_xor(acc, off, 32);
        if (lane == 0u) partial_out128[warp * 16u + r] = acc;
    }
    lds_barrier();
}

__device__ __forceinline__ uint64_t rotg4_tiered_gvec(
    const GdnDenseMegakernelArgs& args, uint32_t layer, uint32_t phys,
    uint32_t pt, uint32_t tok_in_pg, uint32_t kv_head, bool& is_host_out) {
    const uint32_t vram_pages =
        args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
    is_host_out = (phys >= vram_pages);
    const uint32_t local_page = is_host_out ? (phys - vram_pages) : phys;
    const uint32_t stride_pages = is_host_out ? args.rotg4_host_num_pages : vram_pages;
    const uint64_t vecs_per_layer =
        static_cast<uint64_t>(stride_pages) * pt * args.rotg4_kv_heads;
    return static_cast<uint64_t>(layer) * vecs_per_layer +
           (static_cast<uint64_t>(local_page) * pt + tok_in_pg) * args.rotg4_kv_heads + kv_head;
}

__device__ __forceinline__ float rotg4_sign_nohoist(uint32_t idx, uint32_t salt) {
    uint32_t v = idx;
    asm volatile("" : "+v"(v));
    return rot::sign_of(v, salt);
}

__device__ __forceinline__ void rotg4_append_warp(
    const GdnDenseMegakernelArgs& args, uint32_t layer, uint32_t slot, uint32_t pos,
    uint32_t kv_head, bool is_v, const bf16_t* src_vec256, uint32_t lane) {
    if (slot >= args.table.max_sequences) return;
    const uint32_t pt = args.rotg4_page_tokens;
    const uint32_t pg_idx = pos / pt;
    if (pg_idx >= args.table.block_table_stride) return;
    const uint32_t phys = args.table.block_tables[
        static_cast<uint64_t>(slot) * args.table.block_table_stride + pg_idx];
    if (phys >= args.rotg4_num_pages) return;
    const uint32_t vram_pages =
        args.rotg4_vram_num_pages != 0u ? args.rotg4_vram_num_pages : args.rotg4_num_pages;
    const bool is_host = (phys >= vram_pages);
    const uint32_t local_page = is_host ? (phys - vram_pages) : phys;
    const uint32_t tok_in_pg = pos % pt;
    if (is_host && local_page < args.rotg4_host_num_pages && kv_head == 0u && !is_v && lane == 0u) {
        detail::rotg4_far_lru_invalidate_host_blk(args.far_lru, layer, local_page, tok_in_pg, pt);
    }
    if (is_host && (args.k_rotg4_host_pool_mut == nullptr || args.v_rotg4_host_pool_mut == nullptr ||
                    local_page >= args.rotg4_host_num_pages)) {
        return;
    }

    const uint32_t salt = is_v ? rot::kSaltVO : rot::kSaltKQ;
    const bf16_t* sv = src_vec256 + lane * 8u;
    float x[8];
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        const float raw = bf16_ptr(sv + j);
        const float val = (sv[j].data & 0x7F80u) == 0x7F80u
            ? 0.0f : fminf(65504.0f, fmaxf(-65504.0f, raw));
        x[j] = val * rotg4_sign_nohoist(lane * 8u + j, salt);
    }
    rot::wht32_warp(x, lane);
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
    }

    if (pos < args.rotg4_format.sink_tokens && args.rotg4_page_sink_ids != nullptr &&
        args.rotg4_sink_slots > 0u && tok_in_pg < args.rotg4_sink_slot_tokens) {
        const uint32_t sid = args.rotg4_page_sink_ids[phys];
        if (sid < args.rotg4_sink_slots) {
            uint16_t* sink_base = is_v ? args.v_rotg4_sink_pool_mut : args.k_rotg4_sink_pool_mut;
            if (sink_base != nullptr) {
                const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
                const uint64_t sink_elems_layer =
                    static_cast<uint64_t>(args.rotg4_sink_slots) * sink_elems_slot;
                uint16_t* dst = sink_base +
                    static_cast<uint64_t>(layer) * sink_elems_layer +
                    static_cast<uint64_t>(sid) * sink_elems_slot +
                    static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
                    static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
                uint16_t hbuf[8];
#pragma unroll
                for (uint32_t j = 0u; j < 8u; ++j) {
                    hbuf[j] = __half_as_ushort(__float2half(x[j]));
                }
                __builtin_memcpy(dst, hbuf, sizeof(hbuf));
            }
        }
    }

    bool dummy_host = false;
    const uint64_t gvec = rotg4_tiered_gvec(args, layer, phys, pt, tok_in_pg, kv_head, dummy_host);
    if (!is_v && args.rotg4_format.k_bits == 5u) {
        uint8_t* dst_k = (is_host ? args.k_rotg4_host_pool_mut : args.k_rotg4_pool_mut) + gvec * 168ull;
        rot::encode_rotg4_warp<5u>(x, lane, dst_k);
    } else {
        uint8_t* dst = is_v
            ? ((is_host ? args.v_rotg4_host_pool_mut : args.v_rotg4_pool_mut) + gvec * 136ull)
            : ((is_host ? args.k_rotg4_host_pool_mut : args.k_rotg4_pool_mut) + gvec * 136ull);
        rot::encode_rotg4_warp<4u>(x, lane, dst);
    }
}

__device__ __forceinline__ void fp8_append_warp(
    const GdnDenseMegakernelArgs& args, uint32_t layer, uint32_t slot, uint32_t pos,
    uint32_t kv_head, bool is_v, const bf16_t* src_vec256, uint32_t lane) {
    if (slot >= args.table.max_sequences) return;
    const auto& kv = args.kv_fp8;
    const uint32_t pg_idx = pos / kv.page_tokens;
    if (pg_idx >= args.table.block_table_stride) return;
    const uint32_t phys = args.table.block_tables[
        static_cast<uint64_t>(slot) * args.table.block_table_stride + pg_idx];
    if (phys >= kv.num_pages) return;
    const uint32_t off = pos % kv.page_tokens;
    const uint64_t dst_base =
        static_cast<uint64_t>(layer) * kv.elems_per_layer +
        static_cast<uint64_t>(phys) * kv.elems_per_page +
        static_cast<uint64_t>(off) * kv.elems_per_token +
        static_cast<uint64_t>(kv_head) * 256u;
    const uint64_t si =
        ((static_cast<uint64_t>(layer) * kv.num_pages + phys) * kv.page_tokens + off) *
        kv.kv_heads + kv_head;

    const bf16_t* sv = src_vec256 + lane * 8u;
    float x[8];
    float peak = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < 8u; ++j) {
        x[j] = bf16_ptr(sv + j);
        peak = fmaxf(peak, fabsf(x[j]));
    }
#pragma unroll
    for (uint32_t s = 16u; s > 0u; s >>= 1u) peak = fmaxf(peak, __shfl_xor(peak, s, 32));
    float scale = peak / kFp8E4M3Max;
    if (scale == 0.0f) scale = 1.0f;
    const float inv = 1.0f / scale;
    const uint32_t p0 = fp8_encode_x4(x[0] * inv, x[1] * inv, x[2] * inv, x[3] * inv);
    const uint32_t p1 = fp8_encode_x4(x[4] * inv, x[5] * inv, x[6] * inv, x[7] * inv);
    uint8_t* dst = reinterpret_cast<uint8_t*>(is_v ? kv.v_pool : kv.k_pool) + dst_base + lane * 8u;
    *reinterpret_cast<uint2*>(dst) = make_uint2(p0, p1);
    if (lane == 0u) {
        (is_v ? kv.v_scale_pool : kv.k_scale_pool)[si] = scale;
    }
}

__device__ __forceinline__ void bf16_append_warp(
    const GdnDenseMegakernelArgs& args, uint32_t layer, uint32_t slot, uint32_t pos,
    uint32_t kv_head, bool is_v, const bf16_t* src_vec256, uint32_t lane) {
    if (slot >= args.table.max_sequences) return;
    const auto& kv = args.kv_bf16;
    const uint32_t pg_idx = pos / kv.page_tokens;
    if (pg_idx >= args.table.block_table_stride) return;
    const uint32_t phys = args.table.block_tables[
        static_cast<uint64_t>(slot) * args.table.block_table_stride + pg_idx];
    if (phys >= kv.num_pages) return;
    const uint32_t off = pos % kv.page_tokens;
    const uint64_t dst_base =
        static_cast<uint64_t>(layer) * kv.elems_per_layer +
        static_cast<uint64_t>(phys) * kv.elems_per_page +
        static_cast<uint64_t>(off) * kv.elems_per_token +
        static_cast<uint64_t>(kv_head) * 256u;
    const uint4 v4 = *reinterpret_cast<const uint4*>(src_vec256 + lane * 8u);
    bf16_t* dst = (is_v ? kv.v_pool : kv.k_pool) + dst_base + lane * 8u;
    *reinterpret_cast<uint4*>(dst) = v4;
}

__device__ __forceinline__ void rotg4_attn_step_scalar(
    const GdnDenseMegakernelArgs& args, uint32_t layer, uint32_t phys, uint32_t pt,
    uint32_t kpos, uint32_t tok_in_pg, uint32_t kv_head, uint32_t lane,
    uint32_t g, uint32_t k_slot_bytes, float g4_lut,
    const float (&q_reg)[8], float& m_run, float& l_run, float (&o_acc)[8]) {
    if (kpos < args.rotg4_format.sink_tokens && args.rotg4_page_sink_ids != nullptr &&
        args.rotg4_sink_slots > 0u && tok_in_pg < args.rotg4_sink_slot_tokens &&
        args.k_rotg4_sink_pool != nullptr && args.v_rotg4_sink_pool != nullptr) {
        const uint32_t sid = args.rotg4_page_sink_ids[phys];
        if (sid < args.rotg4_sink_slots) {
            const uint64_t sink_elems_tok = static_cast<uint64_t>(args.rotg4_kv_heads) * 256u;
            const uint64_t sink_elems_slot =
                static_cast<uint64_t>(args.rotg4_sink_slot_tokens) * sink_elems_tok;
            const uint64_t sink_elems_layer =
                static_cast<uint64_t>(args.rotg4_sink_slots) * sink_elems_slot;
            const uint64_t sink_off = static_cast<uint64_t>(layer) * sink_elems_layer +
                                      static_cast<uint64_t>(sid) * sink_elems_slot +
                                      static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
                                      static_cast<uint64_t>(kv_head) * 256u + lane * 8u;
            uint16_t hk[8];
            __builtin_memcpy(hk, args.k_rotg4_sink_pool + sink_off, sizeof(hk));
            float dot = 0.0f;
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                dot = __fmaf_rn(q_reg[j], __half2float(__ushort_as_half(hk[j])), dot);
            }
#pragma unroll
            for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off, 32);
            const float m_new = fmaxf(m_run, dot);
            const float alpha = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;
            const float w = __expf(dot - m_new);
            m_run = m_new;
            l_run = l_run * alpha + w;
            uint16_t hv[8];
            __builtin_memcpy(hv, args.v_rotg4_sink_pool + sink_off, sizeof(hv));
#pragma unroll
            for (uint32_t j = 0u; j < 8u; ++j) {
                o_acc[j] = __fmaf_rn(o_acc[j], alpha, w * __half2float(__ushort_as_half(hv[j])));
            }
            return;
        }
    }

    bool is_host = false;
    const uint64_t gvec = rotg4_tiered_gvec(args, layer, phys, pt, tok_in_pg, kv_head, is_host);
    const uint8_t* ks = (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) + gvec * k_slot_bytes;
    const uint8_t* vs = (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) + gvec * 136u;

    const uint64_t khdr = rot::load_rotg4_hdr(ks, k_slot_bytes);
    const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
    const uint32_t krg = rot::unpack_rotg4_rg(khdr, g);
    const float krg_scale = (kmode != 0u) ? static_cast<float>(krg)
                                          : (static_cast<float>(krg) * rot::kInv63);
    const float k_eff = rot::unpack_rotg4_eff_svec(khdr) * krg_scale;
    const uint32_t kw = reinterpret_cast<const uint32_t*>(ks)[lane];
    float kdot = 0.0f;
    if (k_slot_bytes == 168u) {
        const uint32_t msb_w = reinterpret_cast<const uint32_t*>(ks + 128u)[g];
        const uint32_t msb8 = (msb_w >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t c5 = ((kw >> (j * 4u)) & 0xFu) | (((msb8 >> j) & 1u) << 4u);
            kdot = __fmaf_rn(q_reg[j], rot::kG5F32[c5], kdot);
        }
    } else if (kmode == 0u) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float kv = __shfl(g4_lut, static_cast<int>((kw >> (j * 4u)) & 0xFu), 32);
            kdot = __fmaf_rn(q_reg[j], kv, kdot);
        }
    } else {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float kv = static_cast<float>(static_cast<int32_t>((kw >> (j * 4u)) & 0xFu) * 2 - 15);
            kdot = __fmaf_rn(q_reg[j], kv, kdot);
        }
    }
    float dot = kdot * k_eff;
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off, 32);
    const float m_new = fmaxf(m_run, dot);
    const float alpha = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;
    const float w = __expf(dot - m_new);
    m_run = m_new;
    l_run = l_run * alpha + w;

    const uint64_t vhdr = rot::load_rotg4_hdr(vs, 136u);
    const uint32_t v_mode = rot::unpack_rotg4_mode(vhdr);
    const uint32_t vrg = rot::unpack_rotg4_rg(vhdr, g);
    const float vrg_scale = (v_mode != 0u) ? static_cast<float>(vrg)
                                           : (static_cast<float>(vrg) * rot::kInv63);
    const float wv = w * rot::unpack_rotg4_eff_svec(vhdr) * vrg_scale;
    const uint32_t v_nib = reinterpret_cast<const uint32_t*>(vs)[lane];
    if (v_mode == 0u) {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float vv = __shfl(g4_lut, static_cast<int>((v_nib >> (j * 4u)) & 0xFu), 32);
            o_acc[j] = __fmaf_rn(o_acc[j], alpha, wv * vv);
        }
    } else {
#pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float vv = static_cast<float>(static_cast<int32_t>((v_nib >> (j * 4u)) & 0xFu) * 2 - 15);
            o_acc[j] = __fmaf_rn(o_acc[j], alpha, wv * vv);
        }
    }
}

__device__ __forceinline__ void rotg4_attn_range_fast(
    const GdnDenseMegakernelArgs& args, uint32_t layer,
    const uint32_t* bt, uint32_t pt, uint32_t t_beg, uint32_t t_end,
    uint32_t kv_head, uint32_t lane, uint32_t g,
    uint32_t k_slot_bytes, float g4_lut,
    const float (&q_reg)[8], float& m_run, float& l_run, float (&o_acc)[8]) {
    uint32_t t = t_beg;
    const uint32_t sink_end =
        (args.rotg4_format.sink_tokens > 0u && args.rotg4_page_sink_ids != nullptr &&
         args.rotg4_sink_slots > 0u && args.k_rotg4_sink_pool != nullptr &&
         args.v_rotg4_sink_pool != nullptr)
            ? (t_end < args.rotg4_format.sink_tokens ? t_end : args.rotg4_format.sink_tokens)
            : t_beg;
    for (; t < sink_end; ++t) {
        const uint32_t pg_idx = t / pt;
        const uint32_t tip = t % pt;
        const uint32_t phys = pg_idx < args.table.block_table_stride
            ? bt[pg_idx] : args.rotg4_num_pages;
        if (phys >= args.rotg4_num_pages) continue;
        rotg4_attn_step_scalar(
            args, layer, phys, pt, t, tip, kv_head, lane, g,
            k_slot_bytes, g4_lut, q_reg, m_run, l_run, o_acc);
    }

    const uint64_t k_step = static_cast<uint64_t>(args.rotg4_kv_heads) * k_slot_bytes;
    const uint64_t v_step = static_cast<uint64_t>(args.rotg4_kv_heads) * 136u;
    const bool is_k5 = (k_slot_bytes == 168u);

    while (t < t_end) {
        const uint32_t pg_idx = t / pt;
        const uint32_t tip0 = t % pt;
        const uint32_t rem = t_end - t;
        const uint32_t count = (pt - tip0 < rem) ? (pt - tip0) : rem;
        const uint32_t phys = pg_idx < args.table.block_table_stride
            ? bt[pg_idx] : args.rotg4_num_pages;
        if (phys < args.rotg4_num_pages) {
            bool is_host = false;
            const uint64_t gvec0 = rotg4_tiered_gvec(args, layer, phys, pt, tip0, kv_head, is_host);
            const uint8_t* ks = (is_host ? args.k_rotg4_host_pool : args.k_rotg4_pool) + gvec0 * k_slot_bytes;
            const uint8_t* vs = (is_host ? args.v_rotg4_host_pool : args.v_rotg4_pool) + gvec0 * 136u;
#pragma clang loop unroll(disable)
            for (uint32_t s_i = 0u; s_i < count; ++s_i) {
                const uint64_t khdr = rot::load_rotg4_hdr(ks, k_slot_bytes);
                const uint32_t kw = reinterpret_cast<const uint32_t*>(ks)[lane];
                const uint64_t vhdr = rot::load_rotg4_hdr(vs, 136u);
                const uint32_t v_nib = reinterpret_cast<const uint32_t*>(vs)[lane];
                const uint32_t msb_w = is_k5 ? reinterpret_cast<const uint32_t*>(ks + 128u)[g] : 0u;

                const uint32_t kmode = rot::unpack_rotg4_mode(khdr);
                const uint32_t krg = rot::unpack_rotg4_rg(khdr, g);
                const float krg_scale = (kmode != 0u) ? static_cast<float>(krg)
                                                      : (static_cast<float>(krg) * rot::kInv63);
                const float k_eff = rot::unpack_rotg4_eff_svec(khdr) * krg_scale;
                float kdot = 0.0f;
                if (is_k5) {
                    const uint32_t msb8 = (msb_w >> ((lane & 3u) * 8u)) & 0xFFu;
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const uint32_t c5 = ((kw >> (j * 4u)) & 0xFu) | (((msb8 >> j) & 1u) << 4u);
                        kdot = __fmaf_rn(q_reg[j], rot::kG5F32[c5], kdot);
                    }
                } else if (kmode == 0u) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float kv = __shfl(g4_lut, static_cast<int>((kw >> (j * 4u)) & 0xFu), 32);
                        kdot = __fmaf_rn(q_reg[j], kv, kdot);
                    }
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float kv = static_cast<float>(static_cast<int32_t>((kw >> (j * 4u)) & 0xFu) * 2 - 15);
                        kdot = __fmaf_rn(q_reg[j], kv, kdot);
                    }
                }
                float dot = kdot * k_eff;
#pragma unroll
                for (uint32_t off = 16u; off > 0u; off >>= 1u) dot += __shfl_xor(dot, off, 32);
                const float m_new = fmaxf(m_run, dot);
                const float alpha = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;
                const float w = __expf(dot - m_new);
                m_run = m_new;
                l_run = l_run * alpha + w;

                const uint32_t v_mode = rot::unpack_rotg4_mode(vhdr);
                const uint32_t vrg = rot::unpack_rotg4_rg(vhdr, g);
                const float vrg_scale = (v_mode != 0u) ? static_cast<float>(vrg)
                                                       : (static_cast<float>(vrg) * rot::kInv63);
                const float wv = w * rot::unpack_rotg4_eff_svec(vhdr) * vrg_scale;
                if (v_mode == 0u) {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float vv = __shfl(g4_lut, static_cast<int>((v_nib >> (j * 4u)) & 0xFu), 32);
                        o_acc[j] = __fmaf_rn(o_acc[j], alpha, wv * vv);
                    }
                } else {
#pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float vv = static_cast<float>(static_cast<int32_t>((v_nib >> (j * 4u)) & 0xFu) * 2 - 15);
                        o_acc[j] = __fmaf_rn(o_acc[j], alpha, wv * vv);
                    }
                }
                ks += k_step;
                vs += v_step;
            }
        }
        t += count;
    }
}

}
