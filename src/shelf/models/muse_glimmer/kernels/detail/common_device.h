#pragma once

#include <shelf/core/gpu/gfx_arch.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/rotg4_encode.h>
#include <shelf/kernels/fused/exl3/group_body.h>
#include <shelf/models/muse_glimmer/kernels/verify_megakernel.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/quantization/codec/e4m3_detail.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace shelf::kernel::muse_glimmer_detail {

using namespace exl3_detail;
using namespace exl3_detail::mul24;
namespace rot = detail::rotg4;

using f16x2_t = _Float16 __attribute__((ext_vector_type(2)));
using f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using f32x8_t = float __attribute__((ext_vector_type(8)));
using short8_t = short __attribute__((ext_vector_type(8)));
using i32x2_t = int32_t __attribute__((ext_vector_type(2)));
using i32x8_t = int32_t __attribute__((ext_vector_type(8)));

template <typename T>
using GlobalPtr = T __attribute__((address_space(1)))*;
template <typename T>
using ConstGlobalPtr = const T __attribute__((address_space(1)))*;

inline constexpr float kFp8Max = 448.0f;
inline constexpr float kInvFp8Max = 1.0f / 448.0f;
inline constexpr float kLog2E = 1.4426950408889634f;
inline constexpr float kLn2 = 0.6931471805599453f;

template <typename T>
__device__ __forceinline__ ConstGlobalPtr<T> as_global(const T* p) {
    return (ConstGlobalPtr<T>)(p);
}

template <typename T>
__device__ __forceinline__ GlobalPtr<T> as_global(T* p) {
    return (GlobalPtr<T>)(p);
}

template <typename T>
__device__ __forceinline__ T* readfirstlane_ptr(T* p) {
#if defined(__HIP_DEVICE_COMPILE__)
    const uint64_t u = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(u >> 32u));
    return reinterpret_cast<T*>(static_cast<uint64_t>(lo) | (static_cast<uint64_t>(hi) << 32u));
#else
    return p;
#endif
}

template <typename T>
__device__ __forceinline__ T vector_live(T value) {
    asm volatile("" : "+v"(value));
    return value;
}

__device__ __forceinline__ uint32_t load_nt_u32(ConstGlobalPtr<uint32_t> p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ void wave_lds_fence() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront", "local");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront", "local");
}

__device__ __forceinline__ float fast_exp2(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    float y;
    asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
    return y;
#else
    return exp2f(x);
#endif
}

__device__ __forceinline__ float fast_rcp(float x) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_rcpf(x);
#else
    return 1.0f / x;
#endif
}

__device__ __forceinline__ _Float16 bits_to_f16(uint16_t bits) {
    return __builtin_bit_cast(_Float16, bits);
}

__device__ __forceinline__ uint16_t shfl_lut(int lut_reg, uint32_t idx) {
    return static_cast<uint16_t>(__shfl(lut_reg, static_cast<int>(idx), 32));
}

__device__ __forceinline__ short bf16_pack(float x) {
    return static_cast<short>(f32_to_bf16_rne_device(x));
}

__device__ __forceinline__ float bf16_to_f(bf16_t x) {
    return bf16_bits_to_f32(x.data);
}

__device__ __forceinline__ float wave_sum_f32(float x) {
#pragma unroll
    for (uint32_t s = 16u; s > 0u; s >>= 1u) x += __shfl_xor(x, s, 32);
    return x;
}

__device__ __forceinline__ float wave_max_f32(float x) {
#pragma unroll
    for (uint32_t s = 16u; s > 0u; s >>= 1u) x = fmaxf(x, __shfl_xor(x, s, 32));
    return x;
}

__device__ __forceinline__ int32_t sdot4(int32_t a, int32_t b, int32_t c) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ uint32_t fp8_encode_x4(float x0, float x1, float x2, float x3) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    auto sat = [](float x) -> float {
        const uint32_t bits = __float_as_uint(x);
        const bool is_nan = (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        return is_nan ? x : __builtin_amdgcn_fmed3f(x, kFp8Max, -kFp8Max);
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

__device__ __forceinline__ void grid_barrier(
    uint32_t* arrival_ptr, uint32_t* epoch_ptr, uint32_t grid_size, uint32_t epoch) {
    auto* g_arr = as_global(arrival_ptr);
    auto* g_ep = as_global(epoch_ptr);
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    lds_barrier();
    if (threadIdx.x == 0u) {
        const uint32_t old = __scoped_atomic_fetch_add(
            g_arr, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE);
        if (old == epoch * grid_size - 1u) {
            __scoped_atomic_store_n(g_ep, epoch, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
        } else {
            while (__scoped_atomic_load_n(g_ep, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) < epoch) {
                __builtin_amdgcn_s_sleep(1);
            }
            __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
        }
    }
    lds_barrier();
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

__device__ __forceinline__ void rotate_quant_group(
    const uint16_t* suh, int8_t* codes, float* scales, uint32_t group, float4 v) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = group * 128u + lane * 4u;
    v.x *= f16_bits_to_f32(suh[col + 0u]);
    v.y *= f16_bits_to_f32(suh[col + 1u]);
    v.z *= f16_bits_to_f32(suh[col + 2u]);
    v.w *= f16_bits_to_f32(suh[col + 3u]);
    asm("" : "+v"(v.x), "+v"(v.y), "+v"(v.z), "+v"(v.w));
    exl3_detail::fwht128(v.x, v.y, v.z, v.w, lane);
    v.x *= kInvSqrt128;
    v.y *= kInvSqrt128;
    v.z *= kInvSqrt128;
    v.w *= kInvSqrt128;
    float peak = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    peak = wave_max_f32(peak);
    const float scale = peak / 127.0f;
    auto code = [=](float x) -> uint32_t {
        return scale > 0.0f
            ? static_cast<uint32_t>(static_cast<int32_t>(
                  fminf(127.0f, fmaxf(-128.0f, rintf(__fdiv_rn(x, scale)))))) & 255u
            : 0u;
    };
    *reinterpret_cast<uint32_t*>(codes + col) =
        code(v.x) | (code(v.y) << 8u) | (code(v.z) << 16u) | (code(v.w) << 24u);
    if (lane == 0u) scales[group] = scale;
}

__device__ __forceinline__ float4 restore_exl3_group(
    const float* yprime, const uint16_t* svh, uint32_t n, uint32_t rows,
    uint32_t row, uint32_t splits, uint32_t group) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t col = group * 128u + lane * 4u;
    float4 v{};
    for (uint32_t z = 0u; z < splits; ++z) {
        const float4 t = *reinterpret_cast<const float4*>(
            yprime + (static_cast<size_t>(z) * rows + row) * n + col);
        v.x += t.x;
        v.y += t.y;
        v.z += t.z;
        v.w += t.w;
    }
    exl3_detail::fwht128(v.x, v.y, v.z, v.w, lane);
    v.x = round_bf16((v.x * kInvSqrt128) * f16_bits_to_f32(svh[col + 0u]));
    v.y = round_bf16((v.y * kInvSqrt128) * f16_bits_to_f32(svh[col + 1u]));
    v.z = round_bf16((v.z * kInvSqrt128) * f16_bits_to_f32(svh[col + 2u]));
    v.w = round_bf16((v.w * kInvSqrt128) * f16_bits_to_f32(svh[col + 3u]));
    return v;
}

__device__ __forceinline__ void split_k_bounds(
    uint32_t k_groups, uint32_t splits, uint32_t split_idx,
    uint32_t& g0_out, uint32_t& g1_out) {
    g0_out = (k_groups * split_idx) / splits;
    g1_out = (k_groups * (split_idx + 1u)) / splits;
}

__device__ __forceinline__ void gemv_exl3_m1_wave(
    const int8_t* __restrict__ codes_in,
    const float* __restrict__ scales_in,
    const uint32_t* __restrict__ trellis_in,
    float* __restrict__ yprime_in,
    uint32_t bits,
    uint32_t n,
    uint32_t k,
    uint32_t splits,
    uint32_t tile_x,
    uint32_t tile_z) {
    const auto* __restrict__ codes = as_global(readfirstlane_ptr(codes_in));
    const auto* __restrict__ scales = as_global(readfirstlane_ptr(scales_in));
    const auto* __restrict__ trellis = as_global(readfirstlane_ptr(trellis_in));
    auto* __restrict__ yprime = as_global(readfirstlane_ptr(yprime_in));
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t nt = __builtin_amdgcn_readfirstlane(tile_x * 8u + wave);
    const uint32_t n0 = nt * 16u;
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t k_groups = __builtin_amdgcn_readfirstlane(k >> 7u);
    uint32_t g0_raw = 0u, g1_raw = 0u;
    split_k_bounds(k_groups, __builtin_amdgcn_readfirstlane(splits),
                   __builtin_amdgcn_readfirstlane(tile_z), g0_raw, g1_raw);
    const uint32_t g0 = __builtin_amdgcn_readfirstlane(g0_raw);
    const uint32_t g1 = __builtin_amdgcn_readfirstlane(g1_raw);
    if (g0 >= g1) {
        if (half == 0u) yprime[static_cast<size_t>(tile_z) * n + n0 + col] = 0.0f;
        return;
    }

    const uint32_t bits_u = __builtin_amdgcn_readfirstlane(bits);
    float accf = 0.0f;

    if (bits_u == 4u) {
        uint32_t bias_c = 0x80C0u;
        asm("" : "+v"(bias_c));
        const uint32_t prev_lane = (lane + 31u) & 31u;
        const auto* tile_base = trellis + static_cast<size_t>(nt) * (k >> 4u) * 32u;
        const auto* wp1 = tile_base + static_cast<size_t>(g0 * 8u) * 32u + lane;
        uint32_t cur[4];
        uint32_t nxt[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) {
            cur[s] = load_nt_u32(wp1 + s * 32u);
        }
        for (uint32_t g = g0; g < g1; ++g) {
            const int32_t my_a = reinterpret_cast<ConstGlobalPtr<int32_t>>(
                codes + static_cast<size_t>(g) * 128u)[lane];
            const float sc = scales[g];
            int32_t dot = 0;
#pragma clang loop unroll(disable)
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                if (kh == 0u || g + 1u < g1) {
                    wp1 += 128u;
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) {
                        nxt[s] = load_nt_u32(wp1 + s * 32u);
                    }
                }
                const uint32_t kh_lane = kh * 16u + half * 2u;
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t w1 = cur[s];
                    const uint32_t w0 = static_cast<uint32_t>(
                        __shfl(static_cast<int>(w1), static_cast<int>(prev_lane)));
                    const int32_t a0 = __shfl(my_a, static_cast<int>(kh_lane + s * 4u));
                    const int32_t a1 = __shfl(my_a, static_cast<int>(kh_lane + s * 4u + 1u));
                    const int32_t b1 = fast_pack4_b3_signed(
                        __builtin_amdgcn_ubfe(w1, 12u, 16u),
                        __builtin_amdgcn_ubfe(w1, 8u, 16u),
                        __builtin_amdgcn_ubfe(w1, 4u, 16u),
                        w1 & 0xFFFFu, bias_c);
                    const uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
                    const int32_t b0 = fast_pack4_b3_signed(
                        __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
                        __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
                        u_hi & 0xFFFFu,
                        w1 >> 16u, bias_c);
                    dot = sdot4(a0, b0, dot);
                    dot = sdot4(a1, b1, dot);
                }
                if (kh == 0u || g + 1u < g1) {
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) cur[s] = nxt[s];
                }
            }
            dot += __shfl_xor(dot, 16, 32);
            accf += static_cast<float>(dot) * sc;
        }
    } else if (bits_u == 5u) {
        const auto* tile_base = trellis + static_cast<size_t>(nt) * (k >> 4u) * 40u;
        const auto* wp = tile_base + static_cast<size_t>(g0) * 320u + lane;
        uint32_t cur[5];
        uint32_t nxt[5];
#pragma unroll
        for (uint32_t s = 0u; s < 5u; ++s) {
            cur[s] = load_nt_u32(wp + s * 32u);
        }
        for (uint32_t g = g0; g < g1; ++g) {
            const int32_t my_a = reinterpret_cast<ConstGlobalPtr<int32_t>>(
                codes + static_cast<size_t>(g) * 128u)[lane];
            const float sc = scales[g];
            int32_t dot = 0;
#pragma clang loop unroll(disable)
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                if (kh == 0u || g + 1u < g1) {
                    wp += 160u;
#pragma unroll
                    for (uint32_t s = 0u; s < 5u; ++s) {
                        nxt[s] = load_nt_u32(wp + s * 32u);
                    }
                }
                const uint32_t kh_lane = kh * 16u + half * 2u;
                {
                    const fast_i32x2_t b = fast_decode_tile_rate10<0u, false>(cur[0], cur[1], lane);
                    const int32_t a0 = __shfl(my_a, static_cast<int>(kh_lane + 0u));
                    const int32_t a1 = __shfl(my_a, static_cast<int>(kh_lane + 1u));
                    dot = sdot4(a0, b[0], dot);
                    dot = sdot4(a1, b[1], dot);
                }
                {
                    const fast_i32x2_t b = fast_decode_tile_rate10<1u, false>(cur[1], cur[2], lane);
                    const int32_t a0 = __shfl(my_a, static_cast<int>(kh_lane + 4u));
                    const int32_t a1 = __shfl(my_a, static_cast<int>(kh_lane + 5u));
                    dot = sdot4(a0, b[0], dot);
                    dot = sdot4(a1, b[1], dot);
                }
                {
                    const fast_i32x2_t b = fast_decode_tile_rate10<2u, false>(cur[2], cur[3], lane);
                    const int32_t a0 = __shfl(my_a, static_cast<int>(kh_lane + 8u));
                    const int32_t a1 = __shfl(my_a, static_cast<int>(kh_lane + 9u));
                    dot = sdot4(a0, b[0], dot);
                    dot = sdot4(a1, b[1], dot);
                }
                {
                    const fast_i32x2_t b = fast_decode_tile_rate10<3u, false>(cur[3], cur[4], lane);
                    const int32_t a0 = __shfl(my_a, static_cast<int>(kh_lane + 12u));
                    const int32_t a1 = __shfl(my_a, static_cast<int>(kh_lane + 13u));
                    dot = sdot4(a0, b[0], dot);
                    dot = sdot4(a1, b[1], dot);
                }
                if (kh == 0u || g + 1u < g1) {
#pragma unroll
                    for (uint32_t s = 0u; s < 5u; ++s) cur[s] = nxt[s];
                }
            }
            dot += __shfl_xor(dot, 16, 32);
            accf += static_cast<float>(dot) * sc;
        }
    } else {
        const auto* tile_base = trellis + static_cast<size_t>(nt) * (k >> 4u) * 48u;
        const auto* wp = tile_base + static_cast<size_t>(g0) * 384u + lane;
        for (uint32_t g = g0; g < g1; ++g) {
            const int32_t my_a = reinterpret_cast<ConstGlobalPtr<int32_t>>(
                codes + static_cast<size_t>(g) * 128u)[lane];
            const float sc = scales[g];
            int32_t dot = 0;
#pragma clang loop unroll(disable)
            for (uint32_t kh = 0u; kh < 4u; ++kh) {
                const uint32_t w0 = load_nt_u32(wp + 0u);
                const uint32_t w1 = load_nt_u32(wp + 32u);
                const uint32_t w2 = load_nt_u32(wp + 64u);
                wp += 96u;
                const uint32_t kh_lane = kh * 8u + half * 2u;
                const fast_i32x2_t b0 = fast_decode_tile_rate12<false, false>(w0, w1, lane);
                dot = sdot4(__shfl(my_a, static_cast<int>(kh_lane + 0u)), b0[0], dot);
                dot = sdot4(__shfl(my_a, static_cast<int>(kh_lane + 1u)), b0[1], dot);
                const fast_i32x2_t b1 = fast_decode_tile_rate12<true, false>(w1, w2, lane);
                dot = sdot4(__shfl(my_a, static_cast<int>(kh_lane + 4u)), b1[0], dot);
                dot = sdot4(__shfl(my_a, static_cast<int>(kh_lane + 5u)), b1[1], dot);
            }
            dot += __shfl_xor(dot, 16, 32);
            accf += static_cast<float>(dot) * sc;
        }
    }

    if (half == 0u) {
        yprime[static_cast<size_t>(tile_z) * n + n0 + col] =
            accf * ::shelf::quantization::exl3::kExl3Int8GridStep;
    }
}

template <int kMT>
__device__ __forceinline__ void gemm_exl3_wmma_wave(
    const int8_t* __restrict__ codes_in,
    const float* __restrict__ scales_in,
    const uint32_t* __restrict__ trellis_in,
    float* __restrict__ yprime_in,
    uint32_t bits,
    uint32_t rows,
    uint32_t n,
    uint32_t k,
    uint32_t splits,
    uint32_t rb,
    uint32_t nb,
    uint32_t tile_z) {
    const auto* __restrict__ codes = as_global(readfirstlane_ptr(codes_in));
    const auto* __restrict__ scales = as_global(readfirstlane_ptr(scales_in));
    const auto* __restrict__ trellis = as_global(readfirstlane_ptr(trellis_in));
    auto* __restrict__ yprime = as_global(readfirstlane_ptr(yprime_in));
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t nt = __builtin_amdgcn_readfirstlane(nb * 8u + wave);
    const uint32_t n0 = nt * 16u;
    const uint32_t m0 = __builtin_amdgcn_readfirstlane(rb * (16u * kMT));
    const uint32_t col = lane & 15u;
    const uint32_t half = lane >> 4u;
    const uint32_t k_groups = __builtin_amdgcn_readfirstlane(k >> 7u);
    const uint32_t rows_u = __builtin_amdgcn_readfirstlane(rows);

    uint32_t g0_raw = 0u, g1_raw = 0u;
    split_k_bounds(k_groups, __builtin_amdgcn_readfirstlane(splits),
                   __builtin_amdgcn_readfirstlane(tile_z), g0_raw, g1_raw);
    const uint32_t g0 = __builtin_amdgcn_readfirstlane(g0_raw);
    const uint32_t g1 = __builtin_amdgcn_readfirstlane(g1_raw);

    auto* yslice = yprime + static_cast<size_t>(tile_z) * rows_u * n;
    if (g0 >= g1) {
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) {
                const uint32_t m = m0 + mt * 16u + half * 8u + i;
                if (m < rows_u) yslice[static_cast<size_t>(m) * n + n0 + col] = 0.0f;
            }
        }
        return;
    }

    ConstGlobalPtr<int8_t> arow[kMT];
    uint32_t arow_ok[kMT];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
        const uint32_t m = m0 + mt * 16u + col;
        arow_ok[mt] = m < rows_u ? 1u : 0u;
        arow[mt] = codes + static_cast<size_t>(arow_ok[mt] ? m : 0u) * k + half * 8u;
    }

    float accf[kMT][8];
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (int i = 0; i < 8; ++i) accf[mt][i] = 0.0f;
    }

    auto preload_a4 = [&](uint32_t g, uint32_t kh, i32x2_t (&af)[kMT][4]) {
        const size_t base_off = static_cast<size_t>(g) * 128u + static_cast<size_t>(kh) * 64u;
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
            for (uint32_t s = 0u; s < 4u; ++s) {
                af[mt][s] = *reinterpret_cast<ConstGlobalPtr<i32x2_t>>(
                    arow[mt] + base_off + s * 16u);
                if (!arow_ok[mt]) {
                    af[mt][s][0] = 0;
                    af[mt][s][1] = 0;
                }
            }
        }
    };

    auto mma_step4 = [&](const i32x2_t (&af)[kMT][4], uint32_t s, const fast_i32x2_t b, i32x8_t (&acc)[kMT]) {
        const i32x2_t bv{b[0], b[1]};
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, af[mt][s], true, bv, acc[mt], false);
        }
    };

    auto mma_step = [&](uint32_t g, uint32_t s, const fast_i32x2_t b, i32x8_t (&acc)[kMT]) {
        const i32x2_t bv{b[0], b[1]};
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            i32x2_t av = *reinterpret_cast<ConstGlobalPtr<i32x2_t>>(
                arow[mt] + static_cast<size_t>(g) * 128u + s * 16u);
            if (!arow_ok[mt]) {
                av[0] = 0;
                av[1] = 0;
            }
            acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                true, av, true, bv, acc[mt], false);
        }
    };

    const uint32_t bits_u = __builtin_amdgcn_readfirstlane(bits);
    if (bits_u == 4u) {
        uint32_t bias_c = 0x80C0u;
        asm("" : "+v"(bias_c));
        const uint32_t prev_lane = (lane + 31u) & 31u;
        const auto* tile_base = trellis + static_cast<size_t>(nt) * (k >> 4u) * 32u;
        const auto* wp1 = tile_base + static_cast<size_t>(g0 * 8u) * 32u + lane;
        uint32_t cur[4];
        uint32_t nxt[4];
#pragma unroll
        for (uint32_t s = 0u; s < 4u; ++s) cur[s] = load_nt_u32(wp1 + s * 32u);
        for (uint32_t g = g0; g < g1; ++g) {
            i32x8_t acc[kMT];
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] = 0;
            }
#pragma clang loop unroll(disable)
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                i32x2_t af[kMT == 1 ? 1 : 1][kMT == 1 ? 4 : 1];
                if constexpr (kMT == 1) preload_a4(g, kh, af);
                if (kh == 0u || g + 1u < g1) {
                    wp1 += 128u;
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) nxt[s] = load_nt_u32(wp1 + s * 32u);
                }
#pragma unroll
                for (uint32_t s = 0u; s < 4u; ++s) {
                    const uint32_t w1 = cur[s];
                    const uint32_t w0 = static_cast<uint32_t>(
                        __shfl(static_cast<int>(w1), static_cast<int>(prev_lane)));
                    const uint32_t u_hi = __builtin_amdgcn_alignbit(w0, w1, 20u);
                    fast_i32x2_t b;
                    b[0] = fast_pack4_b3_signed(
                        __builtin_amdgcn_ubfe(u_hi, 8u, 16u),
                        __builtin_amdgcn_ubfe(u_hi, 4u, 16u),
                        u_hi & 0xFFFFu,
                        w1 >> 16u, bias_c);
                    b[1] = fast_pack4_b3_signed(
                        __builtin_amdgcn_ubfe(w1, 12u, 16u),
                        __builtin_amdgcn_ubfe(w1, 8u, 16u),
                        __builtin_amdgcn_ubfe(w1, 4u, 16u),
                        w1 & 0xFFFFu, bias_c);
                    if constexpr (kMT == 1) {
                        mma_step4(af, s, b, acc);
                    } else {
                        mma_step(g, kh * 4u + s, b, acc);
                    }
                }
                if (kh == 0u || g + 1u < g1) {
#pragma unroll
                    for (uint32_t s = 0u; s < 4u; ++s) cur[s] = nxt[s];
                }
            }
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                const uint32_t m_base = m0 + mt * 16u + half * 8u;
                if (m_base < rows_u) {
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint32_t m = m_base + i;
                        const float sa = m < rows_u ? scales[static_cast<size_t>(m) * k_groups + g] : 0.0f;
                        accf[mt][i] += static_cast<float>(acc[mt][i]) * sa;
                    }
                }
            }
        }
    } else if (bits_u == 5u) {
        const auto* tile_base = trellis + static_cast<size_t>(nt) * (k >> 4u) * 40u;
        const auto* wp = tile_base + static_cast<size_t>(g0) * 320u + lane;
        uint32_t cur[5];
        uint32_t nxt[5];
#pragma unroll
        for (uint32_t s = 0u; s < 5u; ++s) cur[s] = load_nt_u32(wp + s * 32u);
        for (uint32_t g = g0; g < g1; ++g) {
            i32x8_t acc[kMT];
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] = 0;
            }
#pragma clang loop unroll(disable)
            for (uint32_t kh = 0u; kh < 2u; ++kh) {
                i32x2_t af[1][kMT == 1 ? 4 : 1];
                if constexpr (kMT == 1) preload_a4(g, kh, af);
                if (kh == 0u || g + 1u < g1) {
                    wp += 160u;
#pragma unroll
                    for (uint32_t s = 0u; s < 5u; ++s) nxt[s] = load_nt_u32(wp + s * 32u);
                }
                if constexpr (kMT == 1) {
                    mma_step4(af, 0u, fast_decode_tile_rate10<0u, false>(cur[0], cur[1], lane), acc);
                    mma_step4(af, 1u, fast_decode_tile_rate10<1u, false>(cur[1], cur[2], lane), acc);
                    mma_step4(af, 2u, fast_decode_tile_rate10<2u, false>(cur[2], cur[3], lane), acc);
                    mma_step4(af, 3u, fast_decode_tile_rate10<3u, false>(cur[3], cur[4], lane), acc);
                } else {
                    mma_step(g, kh * 4u + 0u, fast_decode_tile_rate10<0u, false>(cur[0], cur[1], lane), acc);
                    mma_step(g, kh * 4u + 1u, fast_decode_tile_rate10<1u, false>(cur[1], cur[2], lane), acc);
                    mma_step(g, kh * 4u + 2u, fast_decode_tile_rate10<2u, false>(cur[2], cur[3], lane), acc);
                    mma_step(g, kh * 4u + 3u, fast_decode_tile_rate10<3u, false>(cur[3], cur[4], lane), acc);
                }
                if (kh == 0u || g + 1u < g1) {
#pragma unroll
                    for (uint32_t s = 0u; s < 5u; ++s) cur[s] = nxt[s];
                }
            }
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                const uint32_t m_base = m0 + mt * 16u + half * 8u;
                if (m_base < rows_u) {
#pragma unroll
                    for (uint32_t i = 0u; i < 8u; ++i) {
                        const uint32_t m = m_base + i;
                        const float sa = m < rows_u ? scales[static_cast<size_t>(m) * k_groups + g] : 0.0f;
                        accf[mt][i] += static_cast<float>(acc[mt][i]) * sa;
                    }
                }
            }
        }
    } else {
        const auto* tile_base = trellis + static_cast<size_t>(nt) * (k >> 4u) * 48u;
        const auto* wp = tile_base + static_cast<size_t>(g0) * 384u + lane;
        for (uint32_t g = g0; g < g1; ++g) {
            i32x8_t acc[kMT];
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][i] = 0;
            }
#pragma clang loop unroll(disable)
            for (uint32_t kh = 0u; kh < 4u; ++kh) {
                const uint32_t w0 = load_nt_u32(wp + 0u);
                const uint32_t w1 = load_nt_u32(wp + 32u);
                const uint32_t w2 = load_nt_u32(wp + 64u);
                wp += 96u;
                mma_step(g, kh * 2u + 0u, fast_decode_tile_rate12<false, false>(w0, w1, lane), acc);
                mma_step(g, kh * 2u + 1u, fast_decode_tile_rate12<true, false>(w1, w2, lane), acc);
            }
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint32_t m = m0 + mt * 16u + half * 8u + i;
                    const float sa = m < rows_u ? scales[static_cast<size_t>(m) * k_groups + g] : 0.0f;
                    accf[mt][i] += static_cast<float>(acc[mt][i]) * sa;
                }
            }
        }
    }

    const float grid_step = ::shelf::quantization::exl3::kExl3Int8GridStep;
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m = m0 + mt * 16u + half * 8u + i;
            if (m < rows_u) {
                yslice[static_cast<size_t>(m) * n + n0 + col] = accf[mt][i] * grid_step;
            }
        }
    }
}

__device__ __forceinline__ void apply_weightless_norm_and_rope_warp(
    float4 v, uint32_t lane, float eps, bool has_rope, const double* inv_freq,
    uint32_t rope_pos, float (&out4)[4]) {
    const float vx = round_bf16(v.x);
    const float vy = round_bf16(v.y);
    const float vz = round_bf16(v.z);
    const float vw = round_bf16(v.w);
    const float sq = wave_sum_f32(vx * vx + vy * vy + vz * vz + vw * vw);
    const float inv = rsqrtf(sq * (1.0f / 128.0f) + eps);
    float n0 = vx * inv;
    float n1 = vy * inv;
    float n2 = vz * inv;
    float n3 = vw * inv;
    if (!has_rope) {
        out4[0] = round_bf16(n0);
        out4[1] = round_bf16(n1);
        out4[2] = round_bf16(n2);
        out4[3] = round_bf16(n3);
        return;
    }
    const float o0 = __shfl_xor(n0, 16, 32);
    const float o1 = __shfl_xor(n1, 16, 32);
    const float o2 = __shfl_xor(n2, 16, 32);
    const float o3 = __shfl_xor(n3, 16, 32);
    const bool hi_half = lane >= 16u;
    const uint32_t fbase = (lane & 15u) * 4u;
    const double p = static_cast<double>(rope_pos);
    constexpr double kInvTwoPi = 0.15915494309189533577;
    constexpr double kTwoPi = 6.28318530717958647692;
    auto rot_pair = [&](float nv, float ov, uint32_t j) -> float {
        const double ang = p * inv_freq[fbase + j];
        const float red = static_cast<float>(ang - kTwoPi * rint(ang * kInvTwoPi));
        float sf = 0.0f, cf = 0.0f;
        sincosf(red, &sf, &cf);
        return round_bf16(hi_half ? (nv * cf + ov * sf) : (nv * cf - ov * sf));
    };
    out4[0] = rot_pair(n0, o0, 0u);
    out4[1] = rot_pair(n1, o1, 1u);
    out4[2] = rot_pair(n2, o2, 2u);
    out4[3] = rot_pair(n3, o3, 3u);
}

template <KVCacheDType kKvDtype, uint32_t kKBits>
__device__ __forceinline__ void store_kv_head_warp(
    const MuseGlimmerVerifyArgs& a, bool is_swa, uint32_t layer, uint32_t kv_head,
    uint32_t pos, uint32_t phys, const float (&k4)[4], float4 v4, uint32_t lane) {
    if constexpr (kKvDtype == KVCacheDType::BF16) {
        const auto& kv = is_swa ? a.swa_kv_bf16 : a.kv_bf16;
        const uint32_t tok_in_pg = pos % kv.page_tokens;
        const size_t dst = static_cast<size_t>(layer) * kv.elems_per_layer +
                           static_cast<size_t>(phys) * kv.elems_per_page +
                           static_cast<size_t>(tok_in_pg) * kv.elems_per_token +
                           static_cast<size_t>(kv_head) * 128u + lane * 4u;
        const uint2 kp = make_uint2(
            static_cast<uint32_t>(f32_to_bf16_rne_device(k4[0])) |
                (static_cast<uint32_t>(f32_to_bf16_rne_device(k4[1])) << 16u),
            static_cast<uint32_t>(f32_to_bf16_rne_device(k4[2])) |
                (static_cast<uint32_t>(f32_to_bf16_rne_device(k4[3])) << 16u));
        const uint2 vp = make_uint2(
            static_cast<uint32_t>(f32_to_bf16_rne_device(v4.x)) |
                (static_cast<uint32_t>(f32_to_bf16_rne_device(v4.y)) << 16u),
            static_cast<uint32_t>(f32_to_bf16_rne_device(v4.z)) |
                (static_cast<uint32_t>(f32_to_bf16_rne_device(v4.w)) << 16u));
        *reinterpret_cast<uint2*>(kv.k_pool + dst) = kp;
        *reinterpret_cast<uint2*>(kv.v_pool + dst) = vp;
    } else if constexpr (kKvDtype == KVCacheDType::FP8_E4M3) {
        const auto& kv = is_swa ? a.swa_kv_fp8 : a.kv_fp8;
        const float4 vb{round_bf16(v4.x), round_bf16(v4.y), round_bf16(v4.z), round_bf16(v4.w)};
        const uint32_t pt = kv.page_tokens;
        const uint32_t tok_in_pg = pos % pt;
        const float kpeak = wave_max_f32(fmaxf(fmaxf(fabsf(k4[0]), fabsf(k4[1])),
                                               fmaxf(fabsf(k4[2]), fabsf(k4[3]))));
        const float vpeak = wave_max_f32(fmaxf(fmaxf(fabsf(vb.x), fabsf(vb.y)),
                                               fmaxf(fabsf(vb.z), fabsf(vb.w))));
        constexpr float kMinPeak = kFp8Max * 1.17549435e-38f;
        const float ks = (kpeak < kMinPeak) ? 1.0f : (kpeak * kInvFp8Max);
        const float vs = (vpeak < kMinPeak) ? 1.0f : (vpeak * kInvFp8Max);
        const float inv_ks = (kpeak < kMinPeak) ? 1.0f : (kFp8Max * fast_rcp(kpeak));
        const float inv_vs = (vpeak < kMinPeak) ? 1.0f : (kFp8Max * fast_rcp(vpeak));
        const uint32_t kq = fp8_encode_x4(k4[0] * inv_ks, k4[1] * inv_ks,
                                          k4[2] * inv_ks, k4[3] * inv_ks);
        const uint32_t vq = fp8_encode_x4(vb.x * inv_vs, vb.y * inv_vs,
                                          vb.z * inv_vs, vb.w * inv_vs);
        const size_t dst = static_cast<size_t>(layer) * kv.elems_per_layer +
                           static_cast<size_t>(phys) * kv.elems_per_page +
                           static_cast<size_t>(tok_in_pg) * kv.elems_per_token +
                           static_cast<size_t>(kv_head) * 128u + lane * 4u;
        *reinterpret_cast<uint32_t*>(kv.k_pool + dst) = kq;
        *reinterpret_cast<uint32_t*>(kv.v_pool + dst) = vq;
        if (lane == 0u) {
            const size_t si =
                ((static_cast<size_t>(layer) * kv.num_pages + phys) * pt + tok_in_pg) *
                    kv.kv_heads +
                kv_head;
            kv.k_scale_pool[si] = ks;
            kv.v_scale_pool[si] = vs;
        }
    } else {
        const auto& kv = is_swa ? a.swa_kv_rotg4 : a.kv_rotg4;
        const uint32_t pt = kv.page_tokens;
        const uint32_t tok_in_pg = pos % pt;
        const uint32_t vram_pages = kv.vram_num_pages != 0u ? kv.vram_num_pages : kv.num_pages;
        const bool is_host = (kv.k_host_pool != nullptr && kv.v_host_pool != nullptr && phys >= vram_pages);
        const uint32_t local_phys = is_host ? (phys - vram_pages) : phys;
        const uint32_t stride_pages = is_host ? kv.host_num_pages : vram_pages;
        const uint64_t vecs_per_layer = static_cast<uint64_t>(stride_pages) * pt * kv.kv_heads;
        const uint64_t global_vec = static_cast<uint64_t>(layer) * vecs_per_layer +
                                    (static_cast<uint64_t>(local_phys) * pt + tok_in_pg) * kv.kv_heads +
                                    kv_head;

        auto clamp_f16 = [](float x) -> float {
            const uint32_t bits = __float_as_uint(x);
            if ((bits & 0x7F800000u) == 0x7F800000u) return 0.0f;
            return fminf(65504.0f, fmaxf(-65504.0f, x));
        };

        float kx[4];
        float vx[4];
        const float vraw[4] = {round_bf16(v4.x), round_bf16(v4.y),
                               round_bf16(v4.z), round_bf16(v4.w)};
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            kx[j] = clamp_f16(k4[j]) * rot::sign_of(lane * 4u + j, rot::kSaltKQ);
            vx[j] = clamp_f16(vraw[j]) * rot::sign_of(lane * 4u + j, rot::kSaltVO);
        }
        rot::wht128_warp(kx, lane);
        rot::wht128_warp(vx, lane);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            kx[j] = fminf(65504.0f, fmaxf(-65504.0f, kx[j]));
            vx[j] = fminf(65504.0f, fmaxf(-65504.0f, vx[j]));
        }

        if (kv.format.sink_tokens > 0u && pos < kv.format.sink_tokens &&
            kv.page_sink_ids != nullptr && kv.sink_slots > 0u &&
            tok_in_pg < kv.sink_slot_tokens) {
            const uint32_t sid = kv.page_sink_ids[phys];
            if (sid < kv.sink_slots && kv.k_sink_pool != nullptr && kv.v_sink_pool != nullptr) {
                const uint64_t sink_elems_tok = static_cast<uint64_t>(kv.kv_heads) * 128u;
                const uint64_t sink_elems_slot =
                    static_cast<uint64_t>(kv.sink_slot_tokens) * sink_elems_tok;
                const uint64_t sink_elems_layer =
                    static_cast<uint64_t>(kv.sink_slots) * sink_elems_slot;
                const uint64_t soff = static_cast<uint64_t>(layer) * sink_elems_layer +
                                      static_cast<uint64_t>(sid) * sink_elems_slot +
                                      static_cast<uint64_t>(tok_in_pg) * sink_elems_tok +
                                      static_cast<uint64_t>(kv_head) * 128u + lane * 4u;
                uint16_t kh[4], vh[4];
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    kh[j] = __half_as_ushort(__float2half(kx[j]));
                    vh[j] = __half_as_ushort(__float2half(vx[j]));
                }
                __builtin_memcpy(kv.k_sink_pool + soff, kh, sizeof(kh));
                __builtin_memcpy(kv.v_sink_pool + soff, vh, sizeof(vh));
            }
        }

        constexpr uint32_t kKSlotBytes = (kKBits == 5u) ? 88u : 72u;
        uint8_t* dst_k = (is_host ? kv.k_host_pool : kv.k_pool) + global_vec * kKSlotBytes;
        uint8_t* dst_v = (is_host ? kv.v_host_pool : kv.v_pool) + global_vec * 72ull;
        rot::encode_rotg4_128_warp<kKBits>(kx, lane, dst_k);
        rot::encode_rotg4_128_warp<4u>(vx, lane, dst_v);
    }
}

template <KVCacheDType kKvDtype>
__device__ __forceinline__ void store_q_head_warp(
    uint16_t* q_dst, const float (&q4)[4], uint32_t lane) {
    if constexpr (kKvDtype == KVCacheDType::ROTG4) {
        float qx[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            qx[j] = q4[j] * rot::sign_of(lane * 4u + j, rot::kSaltKQ);
        }
        rot::wht128_warp(qx, lane);
        uint16_t h[4];
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            h[j] = __half_as_ushort(__float2half(qx[j]));
        }
        __builtin_memcpy(q_dst + lane * 4u, h, sizeof(h));
    } else {
        const uint2 qp = make_uint2(
            static_cast<uint32_t>(f32_to_bf16_rne_device(q4[0])) |
                (static_cast<uint32_t>(f32_to_bf16_rne_device(q4[1])) << 16u),
            static_cast<uint32_t>(f32_to_bf16_rne_device(q4[2])) |
                (static_cast<uint32_t>(f32_to_bf16_rne_device(q4[3])) << 16u));
        *reinterpret_cast<uint2*>(q_dst + lane * 4u) = qp;
    }
}

template <KVCacheDType kKvDtype>
__device__ __forceinline__ void reduce_attn_head_and_rotate_o(
    const float* partials, uint32_t splits, const bf16_t* gate_head,
    const uint16_t* o_suh, int8_t* o_codes, float* o_scales,
    uint32_t q_head, uint32_t lane) {
    float m_max = -1e30f;
    for (uint32_t sp = 0u; sp < splits; ++sp) {
        const float* p = partials + static_cast<size_t>(sp) * kMuseGlimmerPartialFloats;
        if (p[1] > 0.0f && p[0] > -1e29f) m_max = fmaxf(m_max, p[0]);
    }
    float total_l = 0.0f;
    float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (m_max > -1e29f) {
        for (uint32_t sp = 0u; sp < splits; ++sp) {
            const float* p = partials + static_cast<size_t>(sp) * kMuseGlimmerPartialFloats;
            const float l_sp = p[1];
            if (l_sp <= 0.0f || p[0] <= -1e29f) continue;
            const float wt = fast_exp2((p[0] - m_max) * kLog2E);
            total_l += l_sp * wt;
            const float4 ov = *reinterpret_cast<const float4*>(p + 2u + lane * 4u);
            o[0] = fmaf(ov.x, wt, o[0]);
            o[1] = fmaf(ov.y, wt, o[1]);
            o[2] = fmaf(ov.z, wt, o[2]);
            o[3] = fmaf(ov.w, wt, o[3]);
        }
    }
    const float inv_l = total_l > 0.0f ? (1.0f / total_l) : 0.0f;
    o[0] *= inv_l;
    o[1] *= inv_l;
    o[2] *= inv_l;
    o[3] *= inv_l;
    if constexpr (kKvDtype == KVCacheDType::ROTG4) {
        rot::wht128_warp(o, lane);
#pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) {
            o[j] *= rot::sign_of(lane * 4u + j, rot::kSaltVO);
        }
    }
    const uint2 gr = *reinterpret_cast<const uint2*>(gate_head + lane * 4u);
    auto sig = [](uint16_t b) -> float {
        const float g = bf16_bits_to_f32(b);
        return 1.0f / (1.0f + __expf(-g));
    };
    const float4 gated{
        round_bf16(o[0] * sig(static_cast<uint16_t>(gr.x & 0xFFFFu))),
        round_bf16(o[1] * sig(static_cast<uint16_t>(gr.x >> 16u))),
        round_bf16(o[2] * sig(static_cast<uint16_t>(gr.y & 0xFFFFu))),
        round_bf16(o[3] * sig(static_cast<uint16_t>(gr.y >> 16u)))};
    rotate_quant_group(o_suh, o_codes, o_scales, q_head, gated);
}

}
