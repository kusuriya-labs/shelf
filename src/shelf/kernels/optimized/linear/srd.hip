#include <shelf/kernels/optimized/detail/lds_barrier_device.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>
#include <shelf/kernels/optimized/linear/srd.h>
#include <shelf/quantization/srd/srd.h>

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace shelf::kernel {
namespace {

using I2 = int32_t __attribute__((ext_vector_type(2)));
using I8 = int32_t __attribute__((ext_vector_type(8)));

constexpr uint32_t kSuperK = 64u;
constexpr uint32_t kBlockM = 128u;
constexpr uint32_t kTilesM = 4u;
constexpr uint32_t kTilesN = 4u;
constexpr uint32_t kWavesM = 2u;
constexpr uint32_t kWavesN = 4u;
constexpr uint32_t kSuperWaves = kWavesM * kWavesN;
constexpr uint32_t kSuperThreads = kSuperWaves * 32u;
constexpr uint32_t kSuperSteps = kSuperK / 16u;
constexpr uint32_t kSuperStride = kSuperK + 8u;
constexpr uint32_t kSuperASize = kBlockM * kSuperStride;
constexpr uint32_t kSuperChunks = kSuperK / 16u;
constexpr uint32_t kSuperPassA = (kBlockM * kSuperChunks + kSuperThreads - 1u) / kSuperThreads;
constexpr uint32_t kSuperGroupM = 4u;
constexpr float kSuperMsPerCtaK = 3.0e-7f;
constexpr float kSuperMaxLaunchMs = 0.84f;

constexpr uint32_t kGemmdPTW = 2u;
constexpr uint32_t kGemmdPTA = 4u;
constexpr uint32_t kGemmdPWW = 4u;
constexpr uint32_t kGemmdBM = 128u;
constexpr uint32_t kGemmdBN = 128u;
constexpr uint32_t kGemmdFK = 64u;
constexpr uint32_t kGemmdPad = 72u;

constexpr uint32_t kFusedM1SmallKMax = 6144u;
constexpr uint32_t kFusedM1MidKMax = 18432u;
constexpr uint32_t kFusedM1LargeKMax = 32768u;

struct Stage8 {
    uint4 v;
    uint4 w;
};

__device__ __forceinline__ I2 frag_of(const Stage8& s, uint32_t t) {
    const uint2 g[4] = {
        make_uint2(s.v.x, s.v.y),
        make_uint2(s.v.z, s.v.w),
        make_uint2(s.w.x, s.w.y),
        make_uint2(s.w.z, s.w.w),
    };
    return I2{static_cast<int32_t>(g[t].x), static_cast<int32_t>(g[t].y)};
}

__device__ __forceinline__ Stage8 stage8_load(const uint8_t* __restrict__ src) {
    Stage8 r;
    r.v = *reinterpret_cast<const uint4*>(src);
    r.w = *reinterpret_cast<const uint4*>(src + 16u);
    return r;
}

__device__ __forceinline__ void stage8_store(
    uint8_t* __restrict__ lds_a,
    uint32_t row,
    uint32_t k0,
    const Stage8& r) {
    const uint4 v = r.v;
    const uint4 w = r.w;
    uint8_t* dst = lds_a + static_cast<uint64_t>(row) * kGemmdPad + k0;
    *reinterpret_cast<uint2*>(dst + 0u) = make_uint2(v.x, v.y);
    *reinterpret_cast<uint2*>(dst + 8u) = make_uint2(v.z, v.w);
    *reinterpret_cast<uint2*>(dst + 16u) = make_uint2(w.x, w.y);
    *reinterpret_cast<uint2*>(dst + 24u) = make_uint2(w.z, w.w);
}

__device__ __forceinline__ I2 frag_lds(
    const uint8_t* __restrict__ lds_a,
    uint32_t row0,
    uint32_t k0,
    uint32_t lane) {
    const uint2 v = *reinterpret_cast<const uint2*>(
        lds_a + static_cast<uint64_t>(row0 + (lane & 15u)) * kGemmdPad + k0 + ((lane >> 4u) << 3u));
    return I2{static_cast<int32_t>(v.x), static_cast<int32_t>(v.y)};
}

__device__ __forceinline__ float load_bf16_bits_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ float load_bf16_f32(const uint16_t* ptr) {
    return load_bf16_bits_f32(*ptr);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float val) {
    return static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(val)));
}

__device__ __forceinline__ void store_bf16x4(
    uint16_t* ptr,
    uint16_t b0,
    uint16_t b1,
    uint16_t b2,
    uint16_t b3) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 packed = make_uint2(
            static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
            static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
        *reinterpret_cast<uint2*>(ptr) = packed;
    } else {
        ptr[0] = b0;
        ptr[1] = b1;
        ptr[2] = b2;
        ptr[3] = b3;
    }
}

__device__ __forceinline__ float load_fp16_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint16_t f32_to_fp16_clamped_bits(float v) {
    return static_cast<uint16_t>(
        __half_as_ushort(__float2half_rn(fminf(fmaxf(v, -65504.0f), 65504.0f))));
}

__device__ __forceinline__ void store_output(
    void* output,
    uint64_t index,
    float val,
    bool out_bf16) {
    if (out_bf16) {
        reinterpret_cast<uint16_t*>(output)[index] =
            static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16(val)));
    } else {
        reinterpret_cast<float*>(output)[index] = val;
    }
}

__device__ __forceinline__ uint32_t pack_i8x4(float a, float b, float c, float d, float inv_s) {
    const int32_t q0 = __float2int_rn(fminf(fmaxf(a * inv_s, -127.0f), 127.0f));
    const int32_t q1 = __float2int_rn(fminf(fmaxf(b * inv_s, -127.0f), 127.0f));
    const int32_t q2 = __float2int_rn(fminf(fmaxf(c * inv_s, -127.0f), 127.0f));
    const int32_t q3 = __float2int_rn(fminf(fmaxf(d * inv_s, -127.0f), 127.0f));
    return (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0)))) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q2))) << 16u) |
           (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q3))) << 24u);
}

__device__ __forceinline__ float srd_swiglu_val(float g, float u, bool bf16_inter) {
    float act = bf16_inter ? (g / (1.0f + __expf(-g))) : (g / (1.0f + expf(-g)));
    if (bf16_inter) {
        act = __bfloat162float(__float2bfloat16(act));
    }
    return __bfloat162float(__float2bfloat16(u * act));
}

__device__ __forceinline__ void load_bf16x4(
    const uint16_t* ptr,
    float& v0,
    float& v1,
    float& v2,
    float& v3) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 7u) == 0u) {
        const uint2 x2 = *reinterpret_cast<const uint2*>(ptr);
        v0 = load_bf16_bits_f32(static_cast<uint16_t>(x2.x & 0xFFFFu));
        v1 = load_bf16_bits_f32(static_cast<uint16_t>(x2.x >> 16u));
        v2 = load_bf16_bits_f32(static_cast<uint16_t>(x2.y & 0xFFFFu));
        v3 = load_bf16_bits_f32(static_cast<uint16_t>(x2.y >> 16u));
    } else {
        v0 = load_bf16_f32(ptr + 0u);
        v1 = load_bf16_f32(ptr + 1u);
        v2 = load_bf16_f32(ptr + 2u);
        v3 = load_bf16_f32(ptr + 3u);
    }
}

__device__ __forceinline__ void load_f32x4(
    const float* ptr,
    float& v0,
    float& v1,
    float& v2,
    float& v3) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const float4 f4 = *reinterpret_cast<const float4*>(ptr);
        v0 = f4.x;
        v1 = f4.y;
        v2 = f4.z;
        v3 = f4.w;
    } else {
        v0 = ptr[0];
        v1 = ptr[1];
        v2 = ptr[2];
        v3 = ptr[3];
    }
}

__device__ __forceinline__ void rotate_4(
    const uint16_t* su,
    const float* act_mu,
    uint32_t k,
    uint32_t had_k,
    uint32_t lane,
    float& v0,
    float& v1,
    float& v2,
    float& v3) {
    if (act_mu != nullptr) {
        float m0, m1, m2, m3;
        load_f32x4(act_mu + k, m0, m1, m2, m3);
        v0 -= m0;
        v1 -= m1;
        v2 -= m2;
        v3 -= m3;
    }
    if (had_k > 1u) {
        if (su != nullptr) {
            const uint2 su2 = *reinterpret_cast<const uint2*>(su + k);
            v0 *= load_fp16_f32(static_cast<uint16_t>(su2.x & 0xFFFFu));
            v1 *= load_fp16_f32(static_cast<uint16_t>(su2.x >> 16u));
            v2 *= load_fp16_f32(static_cast<uint16_t>(su2.y & 0xFFFFu));
            v3 *= load_fp16_f32(static_cast<uint16_t>(su2.y >> 16u));
        }

        const float a0 = v0 + v1;
        const float a1 = v0 - v1;
        const float a2 = v2 + v3;
        const float a3 = v2 - v3;
        v0 = a0 + a2;
        v2 = a0 - a2;
        v1 = a1 + a3;
        v3 = a1 - a3;

        const int shfl_w = (had_k == 128u) ? 32 : 16;
        const int max_d = (had_k == 128u) ? 16 : 8;
        #pragma unroll
        for (int d = 1; d <= 16; d <<= 1) {
            if (d <= max_d) {
                const float p0 = __shfl_xor(v0, d, shfl_w);
                const float p1 = __shfl_xor(v1, d, shfl_w);
                const float p2 = __shfl_xor(v2, d, shfl_w);
                const float p3 = __shfl_xor(v3, d, shfl_w);
                const bool hi = (lane & static_cast<uint32_t>(d)) != 0u;
                v0 = hi ? (p0 - v0) : (v0 + p0);
                v1 = hi ? (p1 - v1) : (v1 + p1);
                v2 = hi ? (p2 - v2) : (v2 + p2);
                v3 = hi ? (p3 - v3) : (v3 + p3);
            }
        }
    }
}

template <int IN_MODE>
__device__ __forceinline__ void load_and_rotate_4(
    const void* x_row,
    const uint16_t* aux_row,
    const uint16_t* gdn_norm_weight,
    float gdn_norm_eps,
    bool aux_flag,
    const uint16_t* su,
    const float* act_mu,
    uint32_t k,
    uint32_t had_k,
    uint32_t lane,
    float& v0,
    float& v1,
    float& v2,
    float& v3) {
    if constexpr (IN_MODE == 0) {
        (void)aux_row;
        (void)gdn_norm_weight;
        (void)gdn_norm_eps;
        (void)aux_flag;
        load_bf16x4(static_cast<const uint16_t*>(x_row) + k, v0, v1, v2, v3);
    } else if constexpr (IN_MODE == 1) {
        (void)gdn_norm_weight;
        (void)gdn_norm_eps;
        load_bf16x4(static_cast<const uint16_t*>(x_row) + k, v0, v1, v2, v3);
        float u0, u1, u2, u3;
        load_bf16x4(aux_row + k, u0, u1, u2, u3);
        v0 = srd_swiglu_val(v0, u0, aux_flag);
        v1 = srd_swiglu_val(v1, u1, aux_flag);
        v2 = srd_swiglu_val(v2, u2, aux_flag);
        v3 = srd_swiglu_val(v3, u3, aux_flag);
    } else if constexpr (IN_MODE == 2) {
        (void)gdn_norm_weight;
        (void)gdn_norm_eps;
        (void)aux_flag;
        load_f32x4(static_cast<const float*>(x_row) + k, v0, v1, v2, v3);
        float g0, g1, g2, g3;
        load_bf16x4(aux_row + k, g0, g1, g2, g3);
        v0 = __bfloat162float(__float2bfloat16(v0 * (1.0f / (1.0f + __expf(-g0)))));
        v1 = __bfloat162float(__float2bfloat16(v1 * (1.0f / (1.0f + __expf(-g1)))));
        v2 = __bfloat162float(__float2bfloat16(v2 * (1.0f / (1.0f + __expf(-g2)))));
        v3 = __bfloat162float(__float2bfloat16(v3 * (1.0f / (1.0f + __expf(-g3)))));
    } else {
        load_f32x4(static_cast<const float*>(x_row) + k, v0, v1, v2, v3);
        const float inv = detail::rms_wave_inverse_128({v0, v1, v2, v3}, gdn_norm_eps);
        float w0, w1, w2, w3;
        load_bf16x4(gdn_norm_weight + (lane << 2u), w0, w1, w2, w3);
        float z0, z1, z2, z3;
        load_bf16x4(aux_row + k, z0, z1, z2, z3);
        const float n0 = __bfloat162float(__float2bfloat16(v0 * inv)) * w0;
        const float n1 = __bfloat162float(__float2bfloat16(v1 * inv)) * w1;
        const float n2 = __bfloat162float(__float2bfloat16(v2 * inv)) * w2;
        const float n3 = __bfloat162float(__float2bfloat16(v3 * inv)) * w3;
        const float g0 = aux_flag ? (1.0f / (1.0f + __expf(-z0))) : (z0 / (1.0f + expf(-z0)));
        const float g1 = aux_flag ? (1.0f / (1.0f + __expf(-z1))) : (z1 / (1.0f + expf(-z1)));
        const float g2 = aux_flag ? (1.0f / (1.0f + __expf(-z2))) : (z2 / (1.0f + expf(-z2)));
        const float g3 = aux_flag ? (1.0f / (1.0f + __expf(-z3))) : (z3 / (1.0f + expf(-z3)));
        v0 = __bfloat162float(__float2bfloat16(n0 * g0));
        v1 = __bfloat162float(__float2bfloat16(n1 * g1));
        v2 = __bfloat162float(__float2bfloat16(n2 * g2));
        v3 = __bfloat162float(__float2bfloat16(n3 * g3));
    }

    rotate_4(su, act_mu, k, had_k, lane, v0, v1, v2, v3);
}

template <int THREADS, int ITERS_CAP, bool PAD128, int IN_MODE, bool HAS_SWIGLU_PERM = false>
__global__ void __launch_bounds__(THREADS) srd_input_rotate_quant_2pass_kernel(
    const void* __restrict__ x,
    const uint16_t* __restrict__ aux,
    const int32_t* __restrict__ gate_perm,
    const int32_t* __restrict__ up_perm,
    const uint16_t* __restrict__ gdn_norm_weight,
    float gdn_norm_eps,
    const uint16_t* __restrict__ su,
    const float* __restrict__ act_mu,
    int8_t* __restrict__ x_q,
    float* __restrict__ scale_a,
    uint32_t* __restrict__ ctl,
    uint32_t ctl_words,
    uint32_t K,
    uint32_t input_row_stride,
    uint32_t aux_row_stride,
    bool aux_flag) {
    constexpr uint32_t kWaves = static_cast<uint32_t>(THREADS) >> 5u;
    constexpr uint64_t kInElemBytes = (IN_MODE >= 2) ? 4ull : 2ull;
    constexpr float kInvSqrt128 = 0.08838834764831844f;
    constexpr uint32_t kBlockStride = PAD128 ? 130u : 128u;

    extern __shared__ uint16_t s_lds[];
    __shared__ float s_amax[kWaves];
    __shared__ float s_inv_scale;

    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t B = K >> 7u;

    const void* x_row =
        static_cast<const uint8_t*>(x) + static_cast<uint64_t>(m) * input_row_stride * kInElemBytes;
    const uint16_t* aux_row =
        (IN_MODE != 0) ? (aux + static_cast<uint64_t>(m) * aux_row_stride) : nullptr;
    uint32_t* xq_row = reinterpret_cast<uint32_t*>(x_q + static_cast<uint64_t>(m) * K);

    if (m == 0u && ctl != nullptr) {
        for (uint32_t i = tid; i < ctl_words; i += static_cast<uint32_t>(THREADS)) {
            ctl[i] = 0u;
        }
    }

    if constexpr (IN_MODE == 1 && HAS_SWIGLU_PERM) {
        const auto* gate_row = static_cast<const uint16_t*>(x_row);
        uint2 g_packed[ITERS_CAP];
        uint2 u_packed[ITERS_CAP];
        if (gate_perm != nullptr) {
            if ((reinterpret_cast<uintptr_t>(gate_row) & 7u) == 0u &&
                (reinterpret_cast<uintptr_t>(gate_perm) & 15u) == 0u) {
                const uint2* src4 = reinterpret_cast<const uint2*>(gate_row);
                const int4* perm4 = reinterpret_cast<const int4*>(gate_perm);
                const uint32_t n4 = K >> 2u;
                for (uint32_t i = tid; i < n4; i += static_cast<uint32_t>(THREADS)) {
                    const uint2 v = src4[i];
                    const int4 p = perm4[i];
                    s_lds[static_cast<uint32_t>(p.x)] = static_cast<uint16_t>(v.x & 0xFFFFu);
                    s_lds[static_cast<uint32_t>(p.y)] = static_cast<uint16_t>(v.x >> 16u);
                    s_lds[static_cast<uint32_t>(p.z)] = static_cast<uint16_t>(v.y & 0xFFFFu);
                    s_lds[static_cast<uint32_t>(p.w)] = static_cast<uint16_t>(v.y >> 16u);
                }
            } else {
                for (uint32_t i = tid; i < K; i += static_cast<uint32_t>(THREADS)) {
                    s_lds[static_cast<uint32_t>(gate_perm[i])] = gate_row[i];
                }
            }
            detail::lds_barrier();
            #pragma unroll
            for (int it = 0; it < ITERS_CAP; ++it) {
                const uint32_t b = static_cast<uint32_t>(it) * kWaves + wave_id;
                if (b < B) {
                    g_packed[it] = *reinterpret_cast<const uint2*>(s_lds + (b << 7u) + (lane << 2u));
                }
            }
            detail::lds_barrier();
        } else {
            #pragma unroll
            for (int it = 0; it < ITERS_CAP; ++it) {
                const uint32_t b = static_cast<uint32_t>(it) * kWaves + wave_id;
                if (b < B) {
                    const uint32_t k = (b << 7u) + (lane << 2u);
                    const uint32_t lo = static_cast<uint32_t>(gate_row[k + 0u]) |
                                        (static_cast<uint32_t>(gate_row[k + 1u]) << 16u);
                    const uint32_t hi = static_cast<uint32_t>(gate_row[k + 2u]) |
                                        (static_cast<uint32_t>(gate_row[k + 3u]) << 16u);
                    g_packed[it] = make_uint2(lo, hi);
                }
            }
        }
        if (up_perm != nullptr) {
            if ((reinterpret_cast<uintptr_t>(aux_row) & 7u) == 0u &&
                (reinterpret_cast<uintptr_t>(up_perm) & 15u) == 0u) {
                const uint2* src4 = reinterpret_cast<const uint2*>(aux_row);
                const int4* perm4 = reinterpret_cast<const int4*>(up_perm);
                const uint32_t n4 = K >> 2u;
                for (uint32_t i = tid; i < n4; i += static_cast<uint32_t>(THREADS)) {
                    const uint2 v = src4[i];
                    const int4 p = perm4[i];
                    s_lds[static_cast<uint32_t>(p.x)] = static_cast<uint16_t>(v.x & 0xFFFFu);
                    s_lds[static_cast<uint32_t>(p.y)] = static_cast<uint16_t>(v.x >> 16u);
                    s_lds[static_cast<uint32_t>(p.z)] = static_cast<uint16_t>(v.y & 0xFFFFu);
                    s_lds[static_cast<uint32_t>(p.w)] = static_cast<uint16_t>(v.y >> 16u);
                }
            } else {
                for (uint32_t i = tid; i < K; i += static_cast<uint32_t>(THREADS)) {
                    s_lds[static_cast<uint32_t>(up_perm[i])] = aux_row[i];
                }
            }
            detail::lds_barrier();
            #pragma unroll
            for (int it = 0; it < ITERS_CAP; ++it) {
                const uint32_t b = static_cast<uint32_t>(it) * kWaves + wave_id;
                if (b < B) {
                    u_packed[it] = *reinterpret_cast<const uint2*>(s_lds + (b << 7u) + (lane << 2u));
                }
            }
            detail::lds_barrier();
        } else {
            #pragma unroll
            for (int it = 0; it < ITERS_CAP; ++it) {
                const uint32_t b = static_cast<uint32_t>(it) * kWaves + wave_id;
                if (b < B) {
                    const uint32_t k = (b << 7u) + (lane << 2u);
                    const uint32_t lo = static_cast<uint32_t>(aux_row[k + 0u]) |
                                        (static_cast<uint32_t>(aux_row[k + 1u]) << 16u);
                    const uint32_t hi = static_cast<uint32_t>(aux_row[k + 2u]) |
                                        (static_cast<uint32_t>(aux_row[k + 3u]) << 16u);
                    u_packed[it] = make_uint2(lo, hi);
                }
            }
        }
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t b = static_cast<uint32_t>(it) * kWaves + wave_id;
            if (b < B) {
                const uint32_t k = (b << 7u) + (lane << 2u);
                const uint2 gp = g_packed[it];
                const uint2 up = u_packed[it];
                float v0 = srd_swiglu_val(load_bf16_bits_f32(static_cast<uint16_t>(gp.x & 0xFFFFu)),
                                          load_bf16_bits_f32(static_cast<uint16_t>(up.x & 0xFFFFu)), aux_flag);
                float v1 = srd_swiglu_val(load_bf16_bits_f32(static_cast<uint16_t>(gp.x >> 16u)),
                                          load_bf16_bits_f32(static_cast<uint16_t>(up.x >> 16u)), aux_flag);
                float v2 = srd_swiglu_val(load_bf16_bits_f32(static_cast<uint16_t>(gp.y & 0xFFFFu)),
                                          load_bf16_bits_f32(static_cast<uint16_t>(up.y & 0xFFFFu)), aux_flag);
                float v3 = srd_swiglu_val(load_bf16_bits_f32(static_cast<uint16_t>(gp.y >> 16u)),
                                          load_bf16_bits_f32(static_cast<uint16_t>(up.y >> 16u)), aux_flag);
                rotate_4(su, act_mu, k, 128u, lane, v0, v1, v2, v3);
                const uint32_t j0 = lane << 2u;
                const uint32_t q0 = (j0 + 0u) * B + b;
                const uint32_t q1 = q0 + B;
                const uint32_t q2 = q1 + B;
                const uint32_t q3 = q2 + B;
                if constexpr (PAD128) {
                    s_lds[q0 + ((q0 >> 7u) << 1u)] = f32_to_fp16_clamped_bits(v0 * kInvSqrt128);
                    s_lds[q1 + ((q1 >> 7u) << 1u)] = f32_to_fp16_clamped_bits(v1 * kInvSqrt128);
                    s_lds[q2 + ((q2 >> 7u) << 1u)] = f32_to_fp16_clamped_bits(v2 * kInvSqrt128);
                    s_lds[q3 + ((q3 >> 7u) << 1u)] = f32_to_fp16_clamped_bits(v3 * kInvSqrt128);
                } else {
                    s_lds[q0] = f32_to_fp16_clamped_bits(v0 * kInvSqrt128);
                    s_lds[q1] = f32_to_fp16_clamped_bits(v1 * kInvSqrt128);
                    s_lds[q2] = f32_to_fp16_clamped_bits(v2 * kInvSqrt128);
                    s_lds[q3] = f32_to_fp16_clamped_bits(v3 * kInvSqrt128);
                }
            }
        }
    } else {
        (void)gate_perm;
        (void)up_perm;
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t b = static_cast<uint32_t>(it) * kWaves + wave_id;
            if (b < B) {
                const uint32_t k = (b << 7u) + (lane << 2u);
                float v0, v1, v2, v3;
                load_and_rotate_4<IN_MODE>(x_row, aux_row, gdn_norm_weight, gdn_norm_eps, aux_flag,
                                           su, act_mu, k, 128u, lane, v0, v1, v2, v3);
                const uint32_t j0 = lane << 2u;
                const uint32_t q0 = (j0 + 0u) * B + b;
                const uint32_t q1 = q0 + B;
                const uint32_t q2 = q1 + B;
                const uint32_t q3 = q2 + B;
                if constexpr (PAD128) {
                    s_lds[q0 + ((q0 >> 7u) << 1u)] = f32_to_fp16_clamped_bits(v0 * kInvSqrt128);
                    s_lds[q1 + ((q1 >> 7u) << 1u)] = f32_to_fp16_clamped_bits(v1 * kInvSqrt128);
                    s_lds[q2 + ((q2 >> 7u) << 1u)] = f32_to_fp16_clamped_bits(v2 * kInvSqrt128);
                    s_lds[q3 + ((q3 >> 7u) << 1u)] = f32_to_fp16_clamped_bits(v3 * kInvSqrt128);
                } else {
                    s_lds[q0] = f32_to_fp16_clamped_bits(v0 * kInvSqrt128);
                    s_lds[q1] = f32_to_fp16_clamped_bits(v1 * kInvSqrt128);
                    s_lds[q2] = f32_to_fp16_clamped_bits(v2 * kInvSqrt128);
                    s_lds[q3] = f32_to_fp16_clamped_bits(v3 * kInvSqrt128);
                }
            }
        }
    }
    detail::lds_barrier();

    float local_amax = 0.0f;
    uint32_t h_lo[ITERS_CAP];
    uint32_t h_hi[ITERS_CAP];
    #pragma unroll
    for (int it = 0; it < ITERS_CAP; ++it) {
        const uint32_t b = static_cast<uint32_t>(it) * kWaves + wave_id;
        if (b < B) {
            const uint32_t k = (b << 7u) + (lane << 2u);
            const uint32_t* p32 =
                reinterpret_cast<const uint32_t*>(s_lds + b * kBlockStride + (lane << 2u));
            const uint32_t w0 = p32[0];
            const uint32_t w1 = p32[1];
            float v0 = load_fp16_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
            float v1 = load_fp16_f32(static_cast<uint16_t>(w0 >> 16u));
            float v2 = load_fp16_f32(static_cast<uint16_t>(w1 & 0xFFFFu));
            float v3 = load_fp16_f32(static_cast<uint16_t>(w1 >> 16u));
            rotate_4(nullptr, nullptr, k, 128u, lane, v0, v1, v2, v3);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            const uint16_t h0 = f32_to_fp16_clamped_bits(v0);
            const uint16_t h1 = f32_to_fp16_clamped_bits(v1);
            const uint16_t h2 = f32_to_fp16_clamped_bits(v2);
            const uint16_t h3 = f32_to_fp16_clamped_bits(v3);
            h_lo[it] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16u);
            h_hi[it] = static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16u);
            const float qf0 = load_fp16_f32(h0);
            const float qf1 = load_fp16_f32(h1);
            const float qf2 = load_fp16_f32(h2);
            const float qf3 = load_fp16_f32(h3);
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(qf0), fabsf(qf1)),
                                                 fmaxf(fabsf(qf2), fabsf(qf3))));
        }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
    }
    if (lane == 0u) s_amax[wave_id] = local_amax;
    detail::lds_barrier();

    if (wave_id == 0u) {
        float bmax = (lane < kWaves) ? s_amax[lane] : 0.0f;
        #pragma unroll
        for (int d = static_cast<int>(kWaves >> 1u); d > 0; d >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor(bmax, d, static_cast<int>(kWaves)));
        }
        if (lane == 0u) {
            const float amax = fmaxf(bmax, 1e-8f);
            const float sa = amax * (1.0f / 127.0f);
            scale_a[m] = sa;
            s_inv_scale = 1.0f / sa;
        }
    }
    detail::lds_barrier();

    const float inv_s = s_inv_scale;
    #pragma unroll
    for (int it = 0; it < ITERS_CAP; ++it) {
        const uint32_t b = static_cast<uint32_t>(it) * kWaves + wave_id;
        if (b < B) {
            const uint32_t k = (b << 7u) + (lane << 2u);
            const float v0 = load_fp16_f32(static_cast<uint16_t>(h_lo[it] & 0xFFFFu));
            const float v1 = load_fp16_f32(static_cast<uint16_t>(h_lo[it] >> 16u));
            const float v2 = load_fp16_f32(static_cast<uint16_t>(h_hi[it] & 0xFFFFu));
            const float v3 = load_fp16_f32(static_cast<uint16_t>(h_hi[it] >> 16u));
            xq_row[k >> 2u] = pack_i8x4(v0, v1, v2, v3, inv_s);
        }
    }
}

template <int THREADS, int ITERS_CAP, int IN_MODE>
__global__ void __launch_bounds__(THREADS) srd_input_rotate_quant_kernel(
    const void* __restrict__ x,
    const uint16_t* __restrict__ aux,
    const uint16_t* __restrict__ gdn_norm_weight,
    float gdn_norm_eps,
    const uint16_t* __restrict__ su,
    const float* __restrict__ act_mu,
    int8_t* __restrict__ x_q,
    float* __restrict__ scale_a,
    uint32_t* __restrict__ ctl,
    uint32_t ctl_words,
    uint32_t K,
    uint32_t had_k,
    uint32_t input_row_stride,
    uint32_t aux_row_stride,
    bool aux_flag) {
    constexpr uint32_t kWaves = static_cast<uint32_t>(THREADS) >> 5u;
    constexpr uint32_t kIterElems = kWaves * 128u;
    constexpr uint64_t kInElemBytes = (IN_MODE >= 2) ? 4ull : 2ull;
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const void* x_row =
        static_cast<const uint8_t*>(x) + static_cast<uint64_t>(m) * input_row_stride * kInElemBytes;
    const uint16_t* aux_row =
        (IN_MODE != 0) ? (aux + static_cast<uint64_t>(m) * aux_row_stride) : nullptr;
    uint32_t* xq_row = reinterpret_cast<uint32_t*>(x_q + static_cast<uint64_t>(m) * K);
    const float inv_sqrt = (had_k == 128u)
                               ? 0.08838834764831844f
                               : ((had_k == 64u) ? 0.125f : 1.0f);

    if (m == 0u && ctl != nullptr) {
        for (uint32_t i = tid; i < ctl_words; i += static_cast<uint32_t>(THREADS)) {
            ctl[i] = 0u;
        }
    }

    __shared__ float s_amax[kWaves];
    __shared__ float s_inv_scale;

    float local_amax = 0.0f;

    if constexpr (ITERS_CAP > 0) {
        float r0[ITERS_CAP];
        float r1[ITERS_CAP];
        float r2[ITERS_CAP];
        float r3[ITERS_CAP];

        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float v0, v1, v2, v3;
                load_and_rotate_4<IN_MODE>(x_row, aux_row, gdn_norm_weight, gdn_norm_eps, aux_flag,
                                           su, act_mu, k, had_k, lane, v0, v1, v2, v3);
                r0[it] = v0;
                r1[it] = v1;
                r2[it] = v2;
                r3[it] = v3;
                local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                     fmaxf(fabsf(v2), fabsf(v3))));
            }
        }

        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
        }
        if (lane == 0u) s_amax[wave_id] = local_amax;
        detail::lds_barrier();

        if (wave_id == 0u) {
            float bmax = (lane < kWaves) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int d = static_cast<int>(kWaves >> 1u); d > 0; d >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor(bmax, d, static_cast<int>(kWaves)));
            }
            if (lane == 0u) {
                const float amax = fmaxf(bmax * inv_sqrt, 1e-8f);
                const float sa = amax * (1.0f / 127.0f);
                scale_a[m] = sa;
                s_inv_scale = inv_sqrt / sa;
            }
        }
        detail::lds_barrier();

        const float inv_s = s_inv_scale;
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                xq_row[k >> 2u] = pack_i8x4(r0[it], r1[it], r2[it], r3[it], inv_s);
            }
        }
    } else {
        for (uint32_t k_base = 0u; k_base < K; k_base += kIterElems) {
            const uint32_t k = k_base + wave_id * 128u + lane * 4u;
            if (k < K) {
                float v0, v1, v2, v3;
                load_and_rotate_4<IN_MODE>(x_row, aux_row, gdn_norm_weight, gdn_norm_eps, aux_flag,
                                           su, act_mu, k, had_k, lane, v0, v1, v2, v3);
                local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                     fmaxf(fabsf(v2), fabsf(v3))));
            }
        }

        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
        }
        if (lane == 0u) s_amax[wave_id] = local_amax;
        detail::lds_barrier();

        if (wave_id == 0u) {
            float bmax = (lane < kWaves) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int d = static_cast<int>(kWaves >> 1u); d > 0; d >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor(bmax, d, static_cast<int>(kWaves)));
            }
            if (lane == 0u) {
                const float amax = fmaxf(bmax * inv_sqrt, 1e-8f);
                const float sa = amax * (1.0f / 127.0f);
                scale_a[m] = sa;
                s_inv_scale = inv_sqrt / sa;
            }
        }
        detail::lds_barrier();

        const float inv_s = s_inv_scale;
        for (uint32_t k_base = 0u; k_base < K; k_base += kIterElems) {
            const uint32_t k = k_base + wave_id * 128u + lane * 4u;
            if (k < K) {
                float v0, v1, v2, v3;
                load_and_rotate_4<IN_MODE>(x_row, aux_row, gdn_norm_weight, gdn_norm_eps, aux_flag,
                                           su, act_mu, k, had_k, lane, v0, v1, v2, v3);
                xq_row[k >> 2u] = pack_i8x4(v0, v1, v2, v3, inv_s);
            }
        }
    }
}

template <int THREADS, int ITERS_CAP>
__global__ void __launch_bounds__(THREADS) srd_input_rotate_quant_swiglu_perm_kernel(
    const uint16_t* __restrict__ gate,
    const uint16_t* __restrict__ up,
    const int32_t* __restrict__ gate_perm,
    const int32_t* __restrict__ up_perm,
    const uint16_t* __restrict__ su,
    const float* __restrict__ act_mu,
    int8_t* __restrict__ x_q,
    float* __restrict__ scale_a,
    uint32_t* __restrict__ ctl,
    uint32_t ctl_words,
    uint32_t K,
    uint32_t had_k,
    uint32_t gate_row_stride,
    uint32_t up_row_stride,
    bool swiglu_bf16_inter) {
    extern __shared__ uint16_t s_row[];
    constexpr uint32_t kWaves = static_cast<uint32_t>(THREADS) >> 5u;
    constexpr uint32_t kIterElems = kWaves * 128u;
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint16_t* gate_row = gate + static_cast<uint64_t>(m) * gate_row_stride;
    const uint16_t* up_row = up + static_cast<uint64_t>(m) * up_row_stride;
    uint32_t* xq_row = reinterpret_cast<uint32_t*>(x_q + static_cast<uint64_t>(m) * K);
    const float inv_sqrt = (had_k == 128u)
                               ? 0.08838834764831844f
                               : ((had_k == 64u) ? 0.125f : 1.0f);

    if (m == 0u && ctl != nullptr) {
        for (uint32_t i = tid; i < ctl_words; i += static_cast<uint32_t>(THREADS)) {
            ctl[i] = 0u;
        }
    }

    __shared__ float s_amax[kWaves];
    __shared__ float s_inv_scale;

    uint2 g_packed[ITERS_CAP];
    if (gate_perm != nullptr) {
        if ((reinterpret_cast<uintptr_t>(gate_row) & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(gate_perm) & 15u) == 0u) {
            const uint2* src4 = reinterpret_cast<const uint2*>(gate_row);
            const int4* perm4 = reinterpret_cast<const int4*>(gate_perm);
            const uint32_t n4 = K >> 2u;
            for (uint32_t i = tid; i < n4; i += static_cast<uint32_t>(THREADS)) {
                const uint2 v = src4[i];
                const int4 p = perm4[i];
                s_row[static_cast<uint32_t>(p.x)] = static_cast<uint16_t>(v.x & 0xFFFFu);
                s_row[static_cast<uint32_t>(p.y)] = static_cast<uint16_t>(v.x >> 16u);
                s_row[static_cast<uint32_t>(p.z)] = static_cast<uint16_t>(v.y & 0xFFFFu);
                s_row[static_cast<uint32_t>(p.w)] = static_cast<uint16_t>(v.y >> 16u);
            }
        } else {
            for (uint32_t i = tid; i < K; i += static_cast<uint32_t>(THREADS)) {
                s_row[static_cast<uint32_t>(gate_perm[i])] = gate_row[i];
            }
        }
        detail::lds_barrier();
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                g_packed[it] = *reinterpret_cast<const uint2*>(s_row + k);
            }
        }
        detail::lds_barrier();
    } else {
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                if ((reinterpret_cast<uintptr_t>(gate_row + k) & 7u) == 0u) {
                    g_packed[it] = *reinterpret_cast<const uint2*>(gate_row + k);
                } else {
                    const uint32_t lo = static_cast<uint32_t>(gate_row[k + 0u]) |
                                        (static_cast<uint32_t>(gate_row[k + 1u]) << 16u);
                    const uint32_t hi = static_cast<uint32_t>(gate_row[k + 2u]) |
                                        (static_cast<uint32_t>(gate_row[k + 3u]) << 16u);
                    g_packed[it] = make_uint2(lo, hi);
                }
            }
        }
    }

    const uint16_t* up_src = up_row;
    if (up_perm != nullptr) {
        if ((reinterpret_cast<uintptr_t>(up_row) & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(up_perm) & 15u) == 0u) {
            const uint2* src4 = reinterpret_cast<const uint2*>(up_row);
            const int4* perm4 = reinterpret_cast<const int4*>(up_perm);
            const uint32_t n4 = K >> 2u;
            for (uint32_t i = tid; i < n4; i += static_cast<uint32_t>(THREADS)) {
                const uint2 v = src4[i];
                const int4 p = perm4[i];
                s_row[static_cast<uint32_t>(p.x)] = static_cast<uint16_t>(v.x & 0xFFFFu);
                s_row[static_cast<uint32_t>(p.y)] = static_cast<uint16_t>(v.x >> 16u);
                s_row[static_cast<uint32_t>(p.z)] = static_cast<uint16_t>(v.y & 0xFFFFu);
                s_row[static_cast<uint32_t>(p.w)] = static_cast<uint16_t>(v.y >> 16u);
            }
        } else {
            for (uint32_t i = tid; i < K; i += static_cast<uint32_t>(THREADS)) {
                s_row[static_cast<uint32_t>(up_perm[i])] = up_row[i];
            }
        }
        detail::lds_barrier();
        up_src = s_row;
    }

    float local_amax = 0.0f;
    float r0[ITERS_CAP];
    float r1[ITERS_CAP];
    float r2[ITERS_CAP];
    float r3[ITERS_CAP];

    #pragma unroll
    for (int it = 0; it < ITERS_CAP; ++it) {
        const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
        if (k < K) {
            const uint2 gp = g_packed[it];
            float v0 = load_bf16_bits_f32(static_cast<uint16_t>(gp.x & 0xFFFFu));
            float v1 = load_bf16_bits_f32(static_cast<uint16_t>(gp.x >> 16u));
            float v2 = load_bf16_bits_f32(static_cast<uint16_t>(gp.y & 0xFFFFu));
            float v3 = load_bf16_bits_f32(static_cast<uint16_t>(gp.y >> 16u));
            float u0, u1, u2, u3;
            load_bf16x4(up_src + k, u0, u1, u2, u3);
            v0 = srd_swiglu_val(v0, u0, swiglu_bf16_inter);
            v1 = srd_swiglu_val(v1, u1, swiglu_bf16_inter);
            v2 = srd_swiglu_val(v2, u2, swiglu_bf16_inter);
            v3 = srd_swiglu_val(v3, u3, swiglu_bf16_inter);
            rotate_4(su, act_mu, k, had_k, lane, v0, v1, v2, v3);
            r0[it] = v0;
            r1[it] = v1;
            r2[it] = v2;
            r3[it] = v3;
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                 fmaxf(fabsf(v2), fabsf(v3))));
        }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
    }
    if (lane == 0u) s_amax[wave_id] = local_amax;
    detail::lds_barrier();

    if (wave_id == 0u) {
        float bmax = (lane < kWaves) ? s_amax[lane] : 0.0f;
        #pragma unroll
        for (int d = static_cast<int>(kWaves >> 1u); d > 0; d >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor(bmax, d, static_cast<int>(kWaves)));
        }
        if (lane == 0u) {
            const float amax = fmaxf(bmax * inv_sqrt, 1e-8f);
            const float sa = amax * (1.0f / 127.0f);
            scale_a[m] = sa;
            s_inv_scale = inv_sqrt / sa;
        }
    }
    detail::lds_barrier();

    const float inv_s = s_inv_scale;
    #pragma unroll
    for (int it = 0; it < ITERS_CAP; ++it) {
        const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
        if (k < K) {
            xq_row[k >> 2u] = pack_i8x4(r0[it], r1[it], r2[it], r3[it], inv_s);
        }
    }
}


template <int THREADS, int ITERS_CAP>
__global__ void __launch_bounds__(THREADS) srd_input_rotate_quant_gdn_perm_kernel(
    const void* __restrict__ x,
    const uint16_t* __restrict__ aux,
    const int32_t* __restrict__ gdn_z_perm,
    const uint16_t* __restrict__ gdn_norm_weight,
    float gdn_norm_eps,
    const uint16_t* __restrict__ su,
    const float* __restrict__ act_mu,
    int8_t* __restrict__ x_q,
    float* __restrict__ scale_a,
    uint32_t* __restrict__ ctl,
    uint32_t ctl_words,
    uint32_t K,
    uint32_t had_k,
    uint32_t input_row_stride,
    uint32_t aux_row_stride,
    bool aux_flag) {
    extern __shared__ uint16_t s_z[];
    constexpr uint32_t kWaves = static_cast<uint32_t>(THREADS) >> 5u;
    constexpr uint32_t kIterElems = kWaves * 128u;
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const void* x_row =
        static_cast<const uint8_t*>(x) + static_cast<uint64_t>(m) * input_row_stride * 4ull;
    const uint16_t* aux_row = aux + static_cast<uint64_t>(m) * aux_row_stride;
    uint32_t* xq_row = reinterpret_cast<uint32_t*>(x_q + static_cast<uint64_t>(m) * K);
    const float inv_sqrt = (had_k == 128u)
                               ? 0.08838834764831844f
                               : ((had_k == 64u) ? 0.125f : 1.0f);

    if (m == 0u && ctl != nullptr) {
        for (uint32_t i = tid; i < ctl_words; i += static_cast<uint32_t>(THREADS)) {
            ctl[i] = 0u;
        }
    }

    if ((reinterpret_cast<uintptr_t>(aux_row) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(gdn_z_perm) & 15u) == 0u) {
        const uint2* src4 = reinterpret_cast<const uint2*>(aux_row);
        const int4* perm4 = reinterpret_cast<const int4*>(gdn_z_perm);
        const uint32_t n4 = K >> 2u;
        for (uint32_t i = tid; i < n4; i += static_cast<uint32_t>(THREADS)) {
            const uint2 v = src4[i];
            const int4 pm = perm4[i];
            s_z[static_cast<uint32_t>(pm.x)] = static_cast<uint16_t>(v.x & 0xFFFFu);
            s_z[static_cast<uint32_t>(pm.y)] = static_cast<uint16_t>(v.x >> 16u);
            s_z[static_cast<uint32_t>(pm.z)] = static_cast<uint16_t>(v.y & 0xFFFFu);
            s_z[static_cast<uint32_t>(pm.w)] = static_cast<uint16_t>(v.y >> 16u);
        }
    } else {
        for (uint32_t i = tid; i < K; i += static_cast<uint32_t>(THREADS)) {
            s_z[static_cast<uint32_t>(gdn_z_perm[i])] = aux_row[i];
        }
    }
    detail::lds_barrier();

    __shared__ float s_amax[kWaves];
    __shared__ float s_inv_scale;

    float local_amax = 0.0f;
    float r0[ITERS_CAP];
    float r1[ITERS_CAP];
    float r2[ITERS_CAP];
    float r3[ITERS_CAP];

    #pragma unroll
    for (int it = 0; it < ITERS_CAP; ++it) {
        const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
        if (k < K) {
            float v0, v1, v2, v3;
            load_and_rotate_4<3>(x_row, s_z, gdn_norm_weight, gdn_norm_eps, aux_flag,
                                 su, act_mu, k, had_k, lane, v0, v1, v2, v3);
            r0[it] = v0;
            r1[it] = v1;
            r2[it] = v2;
            r3[it] = v3;
            local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                 fmaxf(fabsf(v2), fabsf(v3))));
        }
    }

    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
    }
    if (lane == 0u) s_amax[wave_id] = local_amax;
    detail::lds_barrier();

    if (wave_id == 0u) {
        float bmax = (lane < kWaves) ? s_amax[lane] : 0.0f;
        #pragma unroll
        for (int d = static_cast<int>(kWaves >> 1u); d > 0; d >>= 1) {
            bmax = fmaxf(bmax, __shfl_xor(bmax, d, static_cast<int>(kWaves)));
        }
        if (lane == 0u) {
            const float amax = fmaxf(bmax * inv_sqrt, 1e-8f);
            const float sa = amax * (1.0f / 127.0f);
            scale_a[m] = sa;
            s_inv_scale = inv_sqrt / sa;
        }
    }
    detail::lds_barrier();

    const float inv_s = s_inv_scale;
    #pragma unroll
    for (int it = 0; it < ITERS_CAP; ++it) {
        const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
        if (k < K) {
            xq_row[k >> 2u] = pack_i8x4(r0[it], r1[it], r2[it], r3[it], inv_s);
        }
    }
}

template <uint32_t WAVES, int ITERS_CAP>
__device__ __forceinline__ float srd_block_inv_rms(
    float sum0,
    float sum1,
    const float (&r0)[ITERS_CAP],
    const float (&r1)[ITERS_CAP],
    const float (&r2)[ITERS_CAP],
    const float (&r3)[ITERS_CAP],
    uint32_t K,
    float eps,
    float* s_wave,
    float& s_scalar,
    uint32_t wave_id,
    uint32_t lane) {
    constexpr uint32_t kIterElems = WAVES * 128u;
    if (wave_id < WAVES) {
        float wsum = detail::rms_wave_reduce_sum(sum0 + sum1);
        if (lane == 0u) s_wave[wave_id] = wsum;
    }
    detail::lds_barrier();
    if (wave_id == 0u) {
        float bsum = (lane < WAVES) ? s_wave[lane] : 0.0f;
        bsum = detail::rms_wave_reduce_sum(bsum);
        if (lane == 0u) s_scalar = bsum;
    }
    detail::lds_barrier();
    const float total = s_scalar;
    if (__builtin_expect(!detail::rms_needs_scaling(total, K, eps), 1)) {
        return rsqrtf(total / static_cast<float>(K) + eps);
    }
    if (wave_id < WAVES) {
        float local_max = 0.0f;
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(r0[it]), fabsf(r1[it])),
                                                   fmaxf(fabsf(r2[it]), fabsf(r3[it]))));
            }
        }
        float wmax = detail::rms_wave_reduce_max(local_max);
        if (lane == 0u) s_wave[wave_id] = wmax;
    }
    detail::lds_barrier();
    if (wave_id == 0u) {
        float bmax = (lane < WAVES) ? s_wave[lane] : 0.0f;
        bmax = detail::rms_wave_reduce_max(bmax);
        if (lane == 0u) s_scalar = detail::rms_scale(bmax, eps);
    }
    detail::lds_barrier();
    const float max_abs = s_scalar;
    if (!isfinite(max_abs) || max_abs <= 0.0f) {
        return rsqrtf(total / static_cast<float>(K) + eps);
    }
    if (wave_id < WAVES) {
        float s0 = 0.0f;
        float s1 = 0.0f;
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                const float x0 = r0[it] / max_abs;
                const float x1 = r1[it] / max_abs;
                const float x2 = r2[it] / max_abs;
                const float x3 = r3[it] / max_abs;
                s0 = __fmaf_rn(x0, x0, s0);
                s1 = __fmaf_rn(x1, x1, s1);
                s0 = __fmaf_rn(x2, x2, s0);
                s1 = __fmaf_rn(x3, x3, s1);
            }
        }
        float sw = detail::rms_wave_reduce_sum(s0 + s1);
        if (lane == 0u) s_wave[wave_id] = sw;
    }
    detail::lds_barrier();
    if (wave_id == 0u) {
        float sb = (lane < WAVES) ? s_wave[lane] : 0.0f;
        sb = detail::rms_wave_reduce_sum(sb);
        if (lane == 0u) s_scalar = sb;
    }
    detail::lds_barrier();
    const float scaled_total = s_scalar;
    const float scaled_eps = (eps / max_abs) / max_abs;
    return rsqrtf(scaled_total / static_cast<float>(K) + scaled_eps) / max_abs;
}

template <int THREADS, int ITERS_CAP, int COUNT, bool HAS_RESIDUAL, bool HAS_B_PERM, bool HAS_POST_NORM = false>
__global__ void __launch_bounds__(THREADS) srd_norm_rotate_quant_multi_kernel(
    const uint16_t* __restrict__ input_a,
    const uint16_t* __restrict__ input_b,
    const int32_t* __restrict__ b_row_perm,
    uint16_t* __restrict__ residual_out,
    const uint16_t* __restrict__ post_norm_weight,
    float post_eps,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ norm_out,
    float eps,
    uint32_t a_stride,
    uint32_t b_stride,
    uint32_t res_stride,
    uint32_t norm_out_stride,
    uint32_t K,
    const uint16_t* __restrict__ su0,
    const float* __restrict__ act_mu0,
    uint32_t had_k0,
    int8_t* __restrict__ xq0,
    float* __restrict__ sa0,
    const uint16_t* __restrict__ su1,
    const float* __restrict__ act_mu1,
    uint32_t had_k1,
    int8_t* __restrict__ xq1,
    float* __restrict__ sa1,
    const uint16_t* __restrict__ su2,
    const float* __restrict__ act_mu2,
    uint32_t had_k2,
    int8_t* __restrict__ xq2,
    float* __restrict__ sa2,
    uint32_t* __restrict__ reset_ctl,
    uint32_t reset_ctl_words) {
    extern __shared__ uint16_t s_b[];
    constexpr uint32_t kWaves = static_cast<uint32_t>(THREADS) >> 5u;
    constexpr uint32_t kIterElems = kWaves * 128u;
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (m == 0u && reset_ctl != nullptr) {
        for (uint32_t i = tid; i < reset_ctl_words; i += static_cast<uint32_t>(THREADS)) {
            reset_ctl[i] = 0u;
        }
    }

    const uint16_t* a_row = input_a + static_cast<uint64_t>(m) * a_stride;
    const uint16_t* b_row = HAS_RESIDUAL ? (input_b + static_cast<uint64_t>(m) * b_stride) : nullptr;
    uint16_t* res_row =
        (HAS_RESIDUAL && residual_out != nullptr) ? (residual_out + static_cast<uint64_t>(m) * res_stride) : nullptr;
    uint16_t* norm_out_row =
        (norm_out != nullptr) ? (norm_out + static_cast<uint64_t>(m) * norm_out_stride) : nullptr;

    if constexpr (HAS_RESIDUAL && HAS_B_PERM) {
        if ((reinterpret_cast<uintptr_t>(b_row) & 7u) == 0u &&
            (reinterpret_cast<uintptr_t>(b_row_perm) & 15u) == 0u) {
            const uint2* src4 = reinterpret_cast<const uint2*>(b_row);
            const int4* perm4 = reinterpret_cast<const int4*>(b_row_perm);
            const uint32_t n4 = K >> 2u;
            for (uint32_t i = tid; i < n4; i += static_cast<uint32_t>(THREADS)) {
                const uint2 v = src4[i];
                const int4 p = perm4[i];
                s_b[static_cast<uint32_t>(p.x)] = static_cast<uint16_t>(v.x & 0xFFFFu);
                s_b[static_cast<uint32_t>(p.y)] = static_cast<uint16_t>(v.x >> 16u);
                s_b[static_cast<uint32_t>(p.z)] = static_cast<uint16_t>(v.y & 0xFFFFu);
                s_b[static_cast<uint32_t>(p.w)] = static_cast<uint16_t>(v.y >> 16u);
            }
        } else {
            for (uint32_t col = tid; col < K; col += static_cast<uint32_t>(THREADS)) {
                s_b[static_cast<uint32_t>(b_row_perm[col])] = b_row[col];
            }
        }
        detail::lds_barrier();
    }

    __shared__ float s_wave[kWaves];
    __shared__ float s_scalar;

    float r0[ITERS_CAP];
    float r1[ITERS_CAP];
    float r2[ITERS_CAP];
    float r3[ITERS_CAP];
    float sum0 = 0.0f;
    float sum1 = 0.0f;

    if constexpr (HAS_RESIDUAL && HAS_POST_NORM) {
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float u0, u1, u2, u3;
                if constexpr (HAS_B_PERM) {
                    load_bf16x4(s_b + k, u0, u1, u2, u3);
                } else {
                    load_bf16x4(b_row + k, u0, u1, u2, u3);
                }
                r0[it] = u0;
                r1[it] = u1;
                r2[it] = u2;
                r3[it] = u3;
                sum0 = __fmaf_rn(u0, u0, sum0);
                sum1 = __fmaf_rn(u1, u1, sum1);
                sum0 = __fmaf_rn(u2, u2, sum0);
                sum1 = __fmaf_rn(u3, u3, sum1);
            }
        }
        const float inv_rms_post = srd_block_inv_rms<kWaves, ITERS_CAP>(
            sum0, sum1, r0, r1, r2, r3, K, post_eps, s_wave, s_scalar, wave_id, lane);
        sum0 = 0.0f;
        sum1 = 0.0f;
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float pw0, pw1, pw2, pw3;
                load_bf16x4(post_norm_weight + k, pw0, pw1, pw2, pw3);
                const uint16_t bn0 = f32_to_bf16_bits((r0[it] * inv_rms_post) * (1.0f + pw0));
                const uint16_t bn1 = f32_to_bf16_bits((r1[it] * inv_rms_post) * (1.0f + pw1));
                const uint16_t bn2 = f32_to_bf16_bits((r2[it] * inv_rms_post) * (1.0f + pw2));
                const uint16_t bn3 = f32_to_bf16_bits((r3[it] * inv_rms_post) * (1.0f + pw3));
                float a0, a1, a2, a3;
                load_bf16x4(a_row + k, a0, a1, a2, a3);
                const uint16_t rv0 = f32_to_bf16_bits(a0 + load_bf16_bits_f32(bn0));
                const uint16_t rv1 = f32_to_bf16_bits(a1 + load_bf16_bits_f32(bn1));
                const uint16_t rv2 = f32_to_bf16_bits(a2 + load_bf16_bits_f32(bn2));
                const uint16_t rv3 = f32_to_bf16_bits(a3 + load_bf16_bits_f32(bn3));
                if (res_row != nullptr) {
                    store_bf16x4(res_row + k, rv0, rv1, rv2, rv3);
                }
                const float v0 = load_bf16_bits_f32(rv0);
                const float v1 = load_bf16_bits_f32(rv1);
                const float v2 = load_bf16_bits_f32(rv2);
                const float v3 = load_bf16_bits_f32(rv3);
                r0[it] = v0;
                r1[it] = v1;
                r2[it] = v2;
                r3[it] = v3;
                sum0 = __fmaf_rn(v0, v0, sum0);
                sum1 = __fmaf_rn(v1, v1, sum1);
                sum0 = __fmaf_rn(v2, v2, sum0);
                sum1 = __fmaf_rn(v3, v3, sum1);
            }
        }
    } else {
        (void)post_norm_weight;
        (void)post_eps;
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float v0, v1, v2, v3;
                load_bf16x4(a_row + k, v0, v1, v2, v3);
                if constexpr (HAS_RESIDUAL) {
                    float u0, u1, u2, u3;
                    if constexpr (HAS_B_PERM) {
                        load_bf16x4(s_b + k, u0, u1, u2, u3);
                    } else {
                        load_bf16x4(b_row + k, u0, u1, u2, u3);
                    }
                    const uint16_t rv0 = f32_to_bf16_bits(v0 + u0);
                    const uint16_t rv1 = f32_to_bf16_bits(v1 + u1);
                    const uint16_t rv2 = f32_to_bf16_bits(v2 + u2);
                    const uint16_t rv3 = f32_to_bf16_bits(v3 + u3);
                    if (res_row != nullptr) {
                        store_bf16x4(res_row + k, rv0, rv1, rv2, rv3);
                    }
                    v0 = load_bf16_bits_f32(rv0);
                    v1 = load_bf16_bits_f32(rv1);
                    v2 = load_bf16_bits_f32(rv2);
                    v3 = load_bf16_bits_f32(rv3);
                }
                r0[it] = v0;
                r1[it] = v1;
                r2[it] = v2;
                r3[it] = v3;
                sum0 = __fmaf_rn(v0, v0, sum0);
                sum1 = __fmaf_rn(v1, v1, sum1);
                sum0 = __fmaf_rn(v2, v2, sum0);
                sum1 = __fmaf_rn(v3, v3, sum1);
            }
        }
    }

    const float inv_rms = srd_block_inv_rms<kWaves, ITERS_CAP>(
        sum0, sum1, r0, r1, r2, r3, K, eps, s_wave, s_scalar, wave_id, lane);

    #pragma unroll
    for (int it = 0; it < ITERS_CAP; ++it) {
        const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
        if (k < K) {
            float w0, w1, w2, w3;
            load_bf16x4(norm_weight + k, w0, w1, w2, w3);
            const uint16_t nv0 = f32_to_bf16_bits((r0[it] * inv_rms) * (1.0f + w0));
            const uint16_t nv1 = f32_to_bf16_bits((r1[it] * inv_rms) * (1.0f + w1));
            const uint16_t nv2 = f32_to_bf16_bits((r2[it] * inv_rms) * (1.0f + w2));
            const uint16_t nv3 = f32_to_bf16_bits((r3[it] * inv_rms) * (1.0f + w3));
            if (norm_out_row != nullptr) {
                store_bf16x4(norm_out_row + k, nv0, nv1, nv2, nv3);
            }
            r0[it] = load_bf16_bits_f32(nv0);
            r1[it] = load_bf16_bits_f32(nv1);
            r2[it] = load_bf16_bits_f32(nv2);
            r3[it] = load_bf16_bits_f32(nv3);
        }
    }

    auto emit_plane = [&](const uint16_t* su_p, const float* act_mu_p, uint32_t had_k_p, int8_t* xq_p, float* sa_p) {
        const float inv_sqrt_p = (had_k_p == 128u)
                                     ? 0.08838834764831844f
                                     : ((had_k_p == 64u) ? 0.125f : 1.0f);
        float t0[ITERS_CAP];
        float t1[ITERS_CAP];
        float t2[ITERS_CAP];
        float t3[ITERS_CAP];
        float local_amax = 0.0f;
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float v0 = r0[it];
                float v1 = r1[it];
                float v2 = r2[it];
                float v3 = r3[it];
                rotate_4(su_p, act_mu_p, k, had_k_p, lane, v0, v1, v2, v3);
                t0[it] = v0;
                t1[it] = v1;
                t2[it] = v2;
                t3[it] = v3;
                local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                     fmaxf(fabsf(v2), fabsf(v3))));
            }
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
        }
        if (lane == 0u) s_wave[wave_id] = local_amax;
        detail::lds_barrier();
        if (wave_id == 0u) {
            float bmax = (lane < kWaves) ? s_wave[lane] : 0.0f;
            #pragma unroll
            for (int d = static_cast<int>(kWaves >> 1u); d > 0; d >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor(bmax, d, static_cast<int>(kWaves)));
            }
            if (lane == 0u) {
                const float amax = fmaxf(bmax * inv_sqrt_p, 1e-8f);
                const float sa = amax * (1.0f / 127.0f);
                sa_p[m] = sa;
                s_scalar = inv_sqrt_p / sa;
            }
        }
        detail::lds_barrier();
        const float inv_s = s_scalar;
        uint32_t* xq_row = reinterpret_cast<uint32_t*>(xq_p + static_cast<uint64_t>(m) * K);
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                xq_row[k >> 2u] = pack_i8x4(t0[it], t1[it], t2[it], t3[it], inv_s);
            }
        }
    };

    emit_plane(su0, act_mu0, had_k0, xq0, sa0);
    if constexpr (COUNT >= 2) {
        emit_plane(su1, act_mu1, had_k1, xq1, sa1);
    }
    if constexpr (COUNT >= 3) {
        emit_plane(su2, act_mu2, had_k2, xq2, sa2);
    }
}

template <int DMODE>
__device__ __forceinline__ void srd_decode_lane(
    uint4 w_raw,
    const uint32_t* __restrict__ s_tp,
    uint32_t sub_half,
    uint32_t& q0,
    uint32_t& q1,
    uint32_t& q2,
    uint32_t& q3) {
    const uint32_t s_a = w_raw.x & 0x3FFFFFu;
    const uint32_t s_b = w_raw.x >> 10u;
    const uint32_t lo_w = sub_half ? w_raw.w : w_raw.y;
    const uint32_t hi_w = sub_half ? (w_raw.z >> 16u) : w_raw.z;
    const uint32_t m0 = sub_half ? 0xC2B2AFu : 0x9E3779u;
    const uint32_t m1 = sub_half ? 0x6B43A9u : 0x85EBCDu;

    const uint32_t idx0 = lo_w & 0xFFFu;
    const uint32_t idx1 = (lo_w >> 12u) & 0xFFFu;
    const uint32_t idx2 = ((lo_w >> 24u) | ((hi_w & 0xFu) << 8u)) & 0xFFFu;
    const uint32_t idx3 = (hi_w >> 4u) & 0xFFFu;

    uint32_t d0 = __umul24(s_a, m0);
    uint32_t d1 = __umul24(s_a, m1);
    uint32_t d2 = __umul24(s_b, m0);
    uint32_t d3 = __umul24(s_b, m1);
    if constexpr (DMODE == 1) {
        d0 >>= 2u;
        d1 >>= 2u;
        d2 >>= 2u;
        d3 >>= 2u;
    }
    d0 &= 0x3F3F3F3Fu;
    d1 &= 0x3F3F3F3Fu;
    d2 &= 0x3F3F3F3Fu;
    d3 &= 0x3F3F3F3Fu;

    q0 = (s_tp[idx0] + d0) ^ 0x80808080u;
    q1 = (s_tp[idx1] + d1) ^ 0x80808080u;
    q2 = (s_tp[idx2] + d2) ^ 0x80808080u;
    q3 = (s_tp[idx3] + d3) ^ 0x80808080u;
}

template <int DMODE>
__device__ __forceinline__ void srd_wdec_strip(
    const uint4* __restrict__ codes,
    const uint4* __restrict__ dense_codes,
    const uint32_t* __restrict__ s_tp,
    int8_t* __restrict__ wshuf,
    uint32_t n_tile,
    uint32_t ksuper,
    uint32_t dense_tiles,
    uint32_t wave_id,
    uint32_t lane) {
    const uint32_t n_lane = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t k_blocks = ksuper << 1u;
    uint4* dst_tile = reinterpret_cast<uint4*>(
        wshuf + static_cast<uint64_t>(n_tile) * ksuper * 1024u);
    if (n_tile < dense_tiles) {
        const uint4* src_tile = dense_codes + static_cast<uint64_t>(n_tile) * k_blocks * 32u;
        for (uint32_t s = wave_id; s < ksuper; s += 8u) {
            const uint32_t kb0 = s << 1u;
            uint4* dst_s = dst_tile + static_cast<uint64_t>(s) * 64u + static_cast<uint64_t>(lane) * 2u;
            dst_s[0] = src_tile[static_cast<uint64_t>(kb0) * 32u + lane];
            dst_s[1] = src_tile[static_cast<uint64_t>(kb0 + 1u) * 32u + lane];
        }
    } else {
        const uint32_t rd_tile = n_tile - dense_tiles;
        const uint4* src_tile = codes + static_cast<uint64_t>(rd_tile) * k_blocks * 16u;
        for (uint32_t s = wave_id; s < ksuper; s += 8u) {
            const uint32_t kb0 = s << 1u;
            const uint4 w0 = src_tile[static_cast<uint64_t>(kb0) * 16u + n_lane];
            const uint4 w1 = src_tile[static_cast<uint64_t>(kb0 + 1u) * 16u + n_lane];
            uint32_t q0, q1, q2, q3;
            srd_decode_lane<DMODE>(w0, s_tp, sub_half, q0, q1, q2, q3);
            uint4* dst_s = dst_tile + static_cast<uint64_t>(s) * 64u + static_cast<uint64_t>(lane) * 2u;
            dst_s[0] = make_uint4(q0, q1, q2, q3);
            srd_decode_lane<DMODE>(w1, s_tp, sub_half, q0, q1, q2, q3);
            dst_s[1] = make_uint4(q0, q1, q2, q3);
        }
    }
}

struct SrdEmptyXfer {};

struct SrdNormXferStorage {
    uint32_t words[3][8][32];
};

__device__ __forceinline__ uint32_t srd_preperm_xq(uint32_t xq, uint32_t sub_half) {
    const uint32_t shuf = static_cast<uint32_t>(
        __builtin_amdgcn_permlane16(xq, xq, 0x54761032u, 0xdcfe98bau, false, false));
    return sub_half ? shuf : xq;
}

__device__ __forceinline__ void srd_unpack_xq_chunk(
    uint32_t xq_pre,
    uint32_t sub_half,
    uint32_t& r01,
    uint32_t& r23) {
    const uint32_t cross = static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(xq_pre, xq_pre, 0x54761032u, 0xdcfe98bau, false, false));
    r01 = sub_half ? cross : xq_pre;
    r23 = sub_half ? xq_pre : cross;
}

template <uint32_t OFF>
__device__ __forceinline__ int32_t srd_dense_step_vgpr(
    const uint4& d_raw,
    uint32_t r,
    int32_t acc) {
    constexpr uint32_t kS0 = 0x11111111u * (OFF + 0u);
    constexpr uint32_t kS1 = 0x11111111u * (OFF + 1u);
    constexpr uint32_t kS2 = 0x11111111u * (OFF + 4u);
    constexpr uint32_t kS3 = 0x11111111u * (OFF + 5u);
    const int32_t a0 = static_cast<int32_t>(__builtin_amdgcn_permlane16(r, r, kS0, kS0, false, false));
    const int32_t a1 = static_cast<int32_t>(__builtin_amdgcn_permlane16(r, r, kS1, kS1, false, false));
    const int32_t a2 = static_cast<int32_t>(__builtin_amdgcn_permlane16(r, r, kS2, kS2, false, false));
    const int32_t a3 = static_cast<int32_t>(__builtin_amdgcn_permlane16(r, r, kS3, kS3, false, false));
    acc = __builtin_amdgcn_sudot4(true, a0, true, static_cast<int32_t>(d_raw.x), acc, false);
    acc = __builtin_amdgcn_sudot4(true, a1, true, static_cast<int32_t>(d_raw.y), acc, false);
    acc = __builtin_amdgcn_sudot4(true, a2, true, static_cast<int32_t>(d_raw.z), acc, false);
    acc = __builtin_amdgcn_sudot4(true, a3, true, static_cast<int32_t>(d_raw.w), acc, false);
    return acc;
}

template <int DMODE, uint32_t OFF>
__device__ __forceinline__ int32_t srd_rd4vq_step_vgpr(
    const uint4& w_cur,
    uint32_t r,
    const uint32_t* __restrict__ s_tp,
    uint32_t sub_half,
    int32_t acc) {
    uint32_t q0, q1, q2, q3;
    srd_decode_lane<DMODE>(w_cur, s_tp, sub_half, q0, q1, q2, q3);
    constexpr uint32_t kS0 = 0x11111111u * (OFF + 0u);
    constexpr uint32_t kS1 = 0x11111111u * (OFF + 1u);
    constexpr uint32_t kS2 = 0x11111111u * (OFF + 4u);
    constexpr uint32_t kS3 = 0x11111111u * (OFF + 5u);
    const int32_t a0 = static_cast<int32_t>(__builtin_amdgcn_permlane16(r, r, kS0, kS0, false, false));
    const int32_t a1 = static_cast<int32_t>(__builtin_amdgcn_permlane16(r, r, kS1, kS1, false, false));
    const int32_t a2 = static_cast<int32_t>(__builtin_amdgcn_permlane16(r, r, kS2, kS2, false, false));
    const int32_t a3 = static_cast<int32_t>(__builtin_amdgcn_permlane16(r, r, kS3, kS3, false, false));
    acc = __builtin_amdgcn_sudot4(true, a0, true, static_cast<int32_t>(q0), acc, false);
    acc = __builtin_amdgcn_sudot4(true, a1, true, static_cast<int32_t>(q1), acc, false);
    acc = __builtin_amdgcn_sudot4(true, a2, true, static_cast<int32_t>(q2), acc, false);
    acc = __builtin_amdgcn_sudot4(true, a3, true, static_cast<int32_t>(q3), acc, false);
    return acc;
}

struct SrdXqRegs {
    uint32_t v0 = 0u;
    uint32_t v1 = 0u;
    uint32_t v2 = 0u;
    uint32_t v3 = 0u;
    uint32_t v4 = 0u;
    uint32_t v5 = 0u;
    uint32_t v6 = 0u;
    uint32_t v7 = 0u;
    uint32_t v8 = 0u;
};

template <int N>
__device__ __forceinline__ uint32_t srd_load_xq_reg(const SrdXqRegs& r, int idx) {
    static_assert(N >= 1 && N <= 9);
    uint32_t res = r.v0;
    if constexpr (N > 1) res = (idx == 1) ? r.v1 : res;
    if constexpr (N > 2) res = (idx == 2) ? r.v2 : res;
    if constexpr (N > 3) res = (idx == 3) ? r.v3 : res;
    if constexpr (N > 4) res = (idx == 4) ? r.v4 : res;
    if constexpr (N > 5) res = (idx == 5) ? r.v5 : res;
    if constexpr (N > 6) res = (idx == 6) ? r.v6 : res;
    if constexpr (N > 7) res = (idx == 7) ? r.v7 : res;
    if constexpr (N > 8) res = (idx == 8) ? r.v8 : res;
    return res;
}

template <int N>
__device__ __forceinline__ void srd_store_xq_reg(SrdXqRegs& r, int idx, uint32_t val) {
    static_assert(N >= 1 && N <= 9);
    r.v0 = (idx == 0) ? val : r.v0;
    if constexpr (N > 1) r.v1 = (idx == 1) ? val : r.v1;
    if constexpr (N > 2) r.v2 = (idx == 2) ? val : r.v2;
    if constexpr (N > 3) r.v3 = (idx == 3) ? val : r.v3;
    if constexpr (N > 4) r.v4 = (idx == 4) ? val : r.v4;
    if constexpr (N > 5) r.v5 = (idx == 5) ? val : r.v5;
    if constexpr (N > 6) r.v6 = (idx == 6) ? val : r.v6;
    if constexpr (N > 7) r.v7 = (idx == 7) ? val : r.v7;
    if constexpr (N > 8) r.v8 = (idx == 8) ? val : r.v8;
}

template <int N>
__device__ __forceinline__ void srd_shift_in_xq(SrdXqRegs& r, uint32_t val) {
    static_assert(N >= 1 && N <= 9);
    if constexpr (N == 1) {
        r.v0 = val;
    } else {
        r.v0 = r.v1;
        if constexpr (N > 2) r.v1 = r.v2;
        if constexpr (N > 3) r.v2 = r.v3;
        if constexpr (N > 4) r.v3 = r.v4;
        if constexpr (N > 5) r.v4 = r.v5;
        if constexpr (N > 6) r.v5 = r.v6;
        if constexpr (N > 7) r.v6 = r.v7;
        if constexpr (N > 8) r.v7 = r.v8;
        if constexpr (N == 2) r.v1 = val;
        else if constexpr (N == 3) r.v2 = val;
        else if constexpr (N == 4) r.v3 = val;
        else if constexpr (N == 5) r.v4 = val;
        else if constexpr (N == 6) r.v5 = val;
        else if constexpr (N == 7) r.v6 = val;
        else if constexpr (N == 8) r.v7 = val;
        else if constexpr (N == 9) r.v8 = val;
    }
}

template <int N>
__device__ __forceinline__ uint32_t srd_rotate_pop_xq(SrdXqRegs& r) {
    static_assert(N >= 1 && N <= 9);
    const uint32_t cur = r.v0;
    if constexpr (N > 1) {
        r.v0 = r.v1;
        if constexpr (N > 2) r.v1 = r.v2;
        if constexpr (N > 3) r.v2 = r.v3;
        if constexpr (N > 4) r.v3 = r.v4;
        if constexpr (N > 5) r.v4 = r.v5;
        if constexpr (N > 6) r.v5 = r.v6;
        if constexpr (N > 7) r.v6 = r.v7;
        if constexpr (N > 8) r.v7 = r.v8;
        if constexpr (N == 2) r.v1 = cur;
        else if constexpr (N == 3) r.v2 = cur;
        else if constexpr (N == 4) r.v3 = cur;
        else if constexpr (N == 5) r.v4 = cur;
        else if constexpr (N == 6) r.v5 = cur;
        else if constexpr (N == 7) r.v6 = cur;
        else if constexpr (N == 8) r.v7 = cur;
        else if constexpr (N == 9) r.v8 = cur;
    }
    return cur;
}

template <int NWAVES, int ITERS_CAP>
__device__ __forceinline__ int32_t srd_m1_dense_tile_dot(
    const uint4* __restrict__ tile_ptr,
    SrdXqRegs& my_xq,
    uint32_t k_blocks,
    uint32_t wave_id,
    uint32_t lane,
    uint32_t sub_half) {
    int32_t acc = 0;
    auto body = [&](int it, uint32_t xq_word) {
        const uint32_t kb_base =
            (static_cast<uint32_t>(it) * static_cast<uint32_t>(NWAVES) + wave_id) * 4u;
        uint32_t r01, r23;
        srd_unpack_xq_chunk(xq_word, sub_half, r01, r23);
        acc = srd_dense_step_vgpr<0u>(
            tile_ptr[static_cast<uint64_t>(kb_base + 0u) * 32u + lane], r01, acc);
        if (kb_base + 1u < k_blocks) {
            acc = srd_dense_step_vgpr<8u>(
                tile_ptr[static_cast<uint64_t>(kb_base + 1u) * 32u + lane], r01, acc);
        }
        if (kb_base + 2u < k_blocks) {
            acc = srd_dense_step_vgpr<0u>(
                tile_ptr[static_cast<uint64_t>(kb_base + 2u) * 32u + lane], r23, acc);
        }
        if (kb_base + 3u < k_blocks) {
            acc = srd_dense_step_vgpr<8u>(
                tile_ptr[static_cast<uint64_t>(kb_base + 3u) * 32u + lane], r23, acc);
        }
    };
    if constexpr (ITERS_CAP <= 3) {
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t kb_base =
                (static_cast<uint32_t>(it) * static_cast<uint32_t>(NWAVES) + wave_id) * 4u;
            if (kb_base >= k_blocks) break;
            body(it, srd_load_xq_reg<ITERS_CAP>(my_xq, it));
        }
    } else {
        #pragma nounroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t xq_word = srd_rotate_pop_xq<ITERS_CAP>(my_xq);
            const uint32_t kb_base =
                (static_cast<uint32_t>(it) * static_cast<uint32_t>(NWAVES) + wave_id) * 4u;
            if (kb_base < k_blocks) {
                body(it, xq_word);
            }
        }
    }
    return acc;
}

template <int DMODE, int NWAVES, int ITERS_CAP>
__device__ __forceinline__ int32_t srd_m1_rd4vq_tile_dot(
    const uint4* __restrict__ tile_ptr,
    SrdXqRegs& my_xq,
    const uint32_t* __restrict__ s_tp,
    uint32_t k_blocks,
    uint32_t wave_id,
    uint32_t n_lane,
    uint32_t sub_half) {
    int32_t acc = 0;
    const uint32_t kb0 = wave_id * 4u;
    if (kb0 >= k_blocks) return 0;

    uint4 w_cur = tile_ptr[static_cast<uint64_t>(kb0) * 16u + n_lane];
    auto body = [&](int it, uint32_t xq_word) {
        const uint32_t kb_base =
            (static_cast<uint32_t>(it) * static_cast<uint32_t>(NWAVES) + wave_id) * 4u;
        uint32_t r01, r23;
        srd_unpack_xq_chunk(xq_word, sub_half, r01, r23);

        {
            uint4 w_nxt;
            if (kb_base + 1u < k_blocks) {
                w_nxt = tile_ptr[static_cast<uint64_t>(kb_base + 1u) * 16u + n_lane];
            }
            acc = srd_rd4vq_step_vgpr<DMODE, 0u>(w_cur, r01, s_tp, sub_half, acc);
            w_cur = w_nxt;
        }
        if (kb_base + 1u < k_blocks) {
            uint4 w_nxt;
            if (kb_base + 2u < k_blocks) {
                w_nxt = tile_ptr[static_cast<uint64_t>(kb_base + 2u) * 16u + n_lane];
            }
            acc = srd_rd4vq_step_vgpr<DMODE, 8u>(w_cur, r01, s_tp, sub_half, acc);
            w_cur = w_nxt;
        }
        if (kb_base + 2u < k_blocks) {
            uint4 w_nxt;
            if (kb_base + 3u < k_blocks) {
                w_nxt = tile_ptr[static_cast<uint64_t>(kb_base + 3u) * 16u + n_lane];
            }
            acc = srd_rd4vq_step_vgpr<DMODE, 0u>(w_cur, r23, s_tp, sub_half, acc);
            w_cur = w_nxt;
        }
        if (kb_base + 3u < k_blocks) {
            uint4 w_nxt;
            const uint32_t kb_next =
                (static_cast<uint32_t>(it + 1) * static_cast<uint32_t>(NWAVES) + wave_id) * 4u;
            if ((it + 1 < ITERS_CAP) && (kb_next < k_blocks)) {
                w_nxt = tile_ptr[static_cast<uint64_t>(kb_next) * 16u + n_lane];
            }
            acc = srd_rd4vq_step_vgpr<DMODE, 8u>(w_cur, r23, s_tp, sub_half, acc);
            w_cur = w_nxt;
        }
    };
    if constexpr (ITERS_CAP <= 3) {
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t kb_base =
                (static_cast<uint32_t>(it) * static_cast<uint32_t>(NWAVES) + wave_id) * 4u;
            if (kb_base >= k_blocks) break;
            body(it, srd_load_xq_reg<ITERS_CAP>(my_xq, it));
        }
    } else {
        #pragma nounroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t xq_word = srd_rotate_pop_xq<ITERS_CAP>(my_xq);
            const uint32_t kb_base =
                (static_cast<uint32_t>(it) * static_cast<uint32_t>(NWAVES) + wave_id) * 4u;
            if (kb_base < k_blocks) {
                body(it, xq_word);
            }
        }
    }
    return acc;
}

template <int DMODE, int NWAVES, int ITERS_CAP, int IN_MODE>
__global__ void __launch_bounds__(NWAVES * 32) srd_fused_decode_m1_kernel(
    const void* __restrict__ x,
    const uint16_t* __restrict__ aux,
    const uint16_t* __restrict__ gdn_norm_weight,
    float gdn_norm_eps,
    uint16_t* __restrict__ residual_out,
    uint16_t* __restrict__ norm_out,
    const uint16_t* __restrict__ su,
    const float* __restrict__ act_mu,
    const uint4* __restrict__ codes,
    const uint4* __restrict__ dense_codes,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    const uint32_t* __restrict__ tp_biased,
    const uint16_t* __restrict__ residual_add_input,
    void* __restrict__ output,
    float* __restrict__ tmp_accum,
    uint32_t N,
    uint32_t K,
    uint32_t dense_tiles,
    uint32_t had_k,
    uint32_t had_n_mode,
    bool out_bf16,
    bool aux_flag) {
    static_assert(ITERS_CAP > 0, "srd_fused_decode_m1_kernel requires positive ITERS_CAP");
    constexpr uint32_t kThreads = static_cast<uint32_t>(NWAVES) * 32u;
    constexpr uint32_t kIterElems = static_cast<uint32_t>(NWAVES) * 128u;
    using XferStorage = std::conditional_t<IN_MODE == 4, SrdNormXferStorage, SrdEmptyXfer>;

    alignas(16) __shared__ uint32_t s_tp[4096];
    __shared__ int32_t s_red[2][NWAVES][16];
    __shared__ float s_amax[NWAVES];
    __shared__ float s_scale_a;
    __shared__ float s_inv_scale;
    __shared__ XferStorage s_xfer;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_lane = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t total_n_tiles = N >> 4u;
    const uint32_t k_blocks = K >> 5u;
    const float inv_sqrt = (had_k == 128u)
                               ? 0.08838834764831844f
                               : ((had_k == 64u) ? 0.125f : 1.0f);

    if (total_n_tiles > dense_tiles) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(tp_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            stp4[i] = tp4[i];
        }
    }

    SrdXqRegs my_xq{};
    float local_amax = 0.0f;

    if constexpr (IN_MODE == 4) {
        static_assert(NWAVES == 16 && ITERS_CAP == 3,
                      "IN_MODE == 4 requires NWAVES == 16 and ITERS_CAP == 3");
        constexpr uint32_t kNormWaves = 8u;
        constexpr uint32_t kNormIterElems = kNormWaves * 128u;
        constexpr int kNormIters = 6;
        float r0[kNormIters];
        float r1[kNormIters];
        float r2[kNormIters];
        float r3[kNormIters];
        float sum0 = 0.0f;
        float sum1 = 0.0f;
        const uint16_t* a16 = static_cast<const uint16_t*>(x);
        if (wave_id < kNormWaves) {
            #pragma unroll
            for (int it = 0; it < kNormIters; ++it) {
                const uint32_t k = static_cast<uint32_t>(it) * kNormIterElems + wave_id * 128u + lane * 4u;
                if (k < K) {
                    float v0, v1, v2, v3;
                    load_bf16x4(a16 + k, v0, v1, v2, v3);
                    if (aux != nullptr) {
                        float u0, u1, u2, u3;
                        load_bf16x4(aux + k, u0, u1, u2, u3);
                        const uint16_t rv0 = f32_to_bf16_bits(v0 + u0);
                        const uint16_t rv1 = f32_to_bf16_bits(v1 + u1);
                        const uint16_t rv2 = f32_to_bf16_bits(v2 + u2);
                        const uint16_t rv3 = f32_to_bf16_bits(v3 + u3);
                        if (blockIdx.x == 0u && residual_out != nullptr) {
                            store_bf16x4(residual_out + k, rv0, rv1, rv2, rv3);
                        }
                        v0 = load_bf16_bits_f32(rv0);
                        v1 = load_bf16_bits_f32(rv1);
                        v2 = load_bf16_bits_f32(rv2);
                        v3 = load_bf16_bits_f32(rv3);
                    }
                    r0[it] = v0;
                    r1[it] = v1;
                    r2[it] = v2;
                    r3[it] = v3;
                    sum0 = __fmaf_rn(v0, v0, sum0);
                    sum1 = __fmaf_rn(v1, v1, sum1);
                    sum0 = __fmaf_rn(v2, v2, sum0);
                    sum1 = __fmaf_rn(v3, v3, sum1);
                }
            }
        }
        const float inv_rms = srd_block_inv_rms<kNormWaves, kNormIters>(
            sum0, sum1, r0, r1, r2, r3, K, gdn_norm_eps, s_amax, s_scale_a, wave_id, lane);
        if (wave_id < kNormWaves) {
            #pragma unroll
            for (int it = 0; it < kNormIters; ++it) {
                const uint32_t k = static_cast<uint32_t>(it) * kNormIterElems + wave_id * 128u + lane * 4u;
                if (k < K) {
                    float w0, w1, w2, w3;
                    load_bf16x4(gdn_norm_weight + k, w0, w1, w2, w3);
                    const uint16_t nv0 = f32_to_bf16_bits((r0[it] * inv_rms) * (1.0f + w0));
                    const uint16_t nv1 = f32_to_bf16_bits((r1[it] * inv_rms) * (1.0f + w1));
                    const uint16_t nv2 = f32_to_bf16_bits((r2[it] * inv_rms) * (1.0f + w2));
                    const uint16_t nv3 = f32_to_bf16_bits((r3[it] * inv_rms) * (1.0f + w3));
                    if (blockIdx.x == 0u && norm_out != nullptr) {
                        store_bf16x4(norm_out + k, nv0, nv1, nv2, nv3);
                    }
                    float v0 = load_bf16_bits_f32(nv0);
                    float v1 = load_bf16_bits_f32(nv1);
                    float v2 = load_bf16_bits_f32(nv2);
                    float v3 = load_bf16_bits_f32(nv3);
                    rotate_4(su, act_mu, k, had_k, lane, v0, v1, v2, v3);
                    r0[it] = v0;
                    r1[it] = v1;
                    r2[it] = v2;
                    r3[it] = v3;
                    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                         fmaxf(fabsf(v2), fabsf(v3))));
                }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
            }
            if (lane == 0u) s_amax[wave_id] = local_amax;
        }
        detail::lds_barrier();
        if (wave_id == 0u) {
            float bmax = (lane < kNormWaves) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int d = static_cast<int>(kNormWaves >> 1u); d > 0; d >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor(bmax, d, static_cast<int>(kNormWaves)));
            }
            if (lane == 0u) {
                const float amax = fmaxf(bmax * inv_sqrt, 1e-8f);
                const float sa = amax * (1.0f / 127.0f);
                s_scale_a = sa;
                s_inv_scale = inv_sqrt / sa;
            }
        }
        detail::lds_barrier();
        const float inv_s = s_inv_scale;
        if (wave_id < kNormWaves) {
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                const int it_even = g * 2;
                const uint32_t k_even =
                    static_cast<uint32_t>(it_even) * kNormIterElems + wave_id * 128u + lane * 4u;
                const uint32_t raw_even =
                    (k_even < K) ? pack_i8x4(r0[it_even], r1[it_even], r2[it_even], r3[it_even], inv_s) : 0u;
                srd_store_xq_reg<ITERS_CAP>(my_xq, g, srd_preperm_xq(raw_even, sub_half));

                const int it_odd = g * 2 + 1;
                const uint32_t k_odd =
                    static_cast<uint32_t>(it_odd) * kNormIterElems + wave_id * 128u + lane * 4u;
                const uint32_t raw_odd =
                    (k_odd < K) ? pack_i8x4(r0[it_odd], r1[it_odd], r2[it_odd], r3[it_odd], inv_s) : 0u;
                s_xfer.words[g][wave_id][lane] = srd_preperm_xq(raw_odd, sub_half);
            }
        }
        detail::lds_barrier();
        if (wave_id >= kNormWaves) {
            #pragma unroll
            for (int g = 0; g < 3; ++g) {
                srd_store_xq_reg<ITERS_CAP>(my_xq, g, s_xfer.words[g][wave_id - kNormWaves][lane]);
            }
        }
    } else if constexpr (ITERS_CAP <= 3) {
        float r0[ITERS_CAP];
        float r1[ITERS_CAP];
        float r2[ITERS_CAP];
        float r3[ITERS_CAP];

        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float v0, v1, v2, v3;
                load_and_rotate_4<IN_MODE>(x, aux, gdn_norm_weight, gdn_norm_eps, aux_flag, su, act_mu, k, had_k, lane, v0, v1, v2, v3);
                r0[it] = v0;
                r1[it] = v1;
                r2[it] = v2;
                r3[it] = v3;
                local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                     fmaxf(fabsf(v2), fabsf(v3))));
            }
        }

        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
        }
        if (lane == 0u) s_amax[wave_id] = local_amax;
        detail::lds_barrier();

        if (wave_id == 0u) {
            float bmax = (lane < static_cast<uint32_t>(NWAVES)) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int d = (NWAVES >> 1); d > 0; d >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor(bmax, d, NWAVES));
            }
            if (lane == 0u) {
                const float amax = fmaxf(bmax * inv_sqrt, 1e-8f);
                const float sa = amax * (1.0f / 127.0f);
                s_scale_a = sa;
                s_inv_scale = inv_sqrt / sa;
            }
        }
        detail::lds_barrier();

        const float inv_s = s_inv_scale;
        #pragma unroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            const uint32_t raw_xq = (k < K) ? pack_i8x4(r0[it], r1[it], r2[it], r3[it], inv_s) : 0u;
            srd_store_xq_reg<ITERS_CAP>(my_xq, it, srd_preperm_xq(raw_xq, sub_half));
        }
    } else {
        #pragma nounroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float v0, v1, v2, v3;
                load_and_rotate_4<IN_MODE>(x, aux, gdn_norm_weight, gdn_norm_eps, aux_flag, su, act_mu, k, had_k, lane, v0, v1, v2, v3);
                local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                     fmaxf(fabsf(v2), fabsf(v3))));
            }
        }

        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
        }
        if (lane == 0u) s_amax[wave_id] = local_amax;
        detail::lds_barrier();

        if (wave_id == 0u) {
            float bmax = (lane < static_cast<uint32_t>(NWAVES)) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int d = (NWAVES >> 1); d > 0; d >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor(bmax, d, NWAVES));
            }
            if (lane == 0u) {
                const float amax = fmaxf(bmax * inv_sqrt, 1e-8f);
                const float sa = amax * (1.0f / 127.0f);
                s_scale_a = sa;
                s_inv_scale = inv_sqrt / sa;
            }
        }
        detail::lds_barrier();

        const float inv_s = s_inv_scale;
        #pragma nounroll
        for (int it = 0; it < ITERS_CAP; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kIterElems + wave_id * 128u + lane * 4u;
            uint32_t raw_xq = 0u;
            if (k < K) {
                float v0, v1, v2, v3;
                load_and_rotate_4<IN_MODE>(x, aux, gdn_norm_weight, gdn_norm_eps, aux_flag, su, act_mu, k, had_k, lane, v0, v1, v2, v3);
                raw_xq = pack_i8x4(v0, v1, v2, v3, inv_s);
            }
            srd_shift_in_xq<ITERS_CAP>(my_xq, srd_preperm_xq(raw_xq, sub_half));
        }
    }

    const float sa = s_scale_a;

    uint32_t iter = 0u;
    for (uint32_t n_tile = blockIdx.x; n_tile < total_n_tiles; n_tile += gridDim.x, ++iter) {
        const uint32_t buf = iter & 1u;
        int32_t acc = 0;

        if (n_tile < dense_tiles) {
            const uint4* tile_ptr = dense_codes + static_cast<uint64_t>(n_tile) * k_blocks * 32u;
            acc = srd_m1_dense_tile_dot<NWAVES, ITERS_CAP>(
                tile_ptr, my_xq, k_blocks, wave_id, lane, sub_half);
        } else {
            const uint32_t rd_tile = n_tile - dense_tiles;
            const uint4* tile_ptr = codes + static_cast<uint64_t>(rd_tile) * k_blocks * 16u;
            acc = srd_m1_rd4vq_tile_dot<DMODE, NWAVES, ITERS_CAP>(
                tile_ptr, my_xq, s_tp, k_blocks, wave_id, n_lane, sub_half);
        }

        acc += __shfl_xor(acc, 16, 32);
        if (sub_half == 0u) {
            s_red[buf][wave_id][n_lane] = acc;
        }
        detail::lds_barrier();

        if (wave_id == 0u) {
            const uint32_t n_idx = n_tile * 16u + n_lane;
            const float scale_w = load_fp16_f32(scales[n_idx]);
            const float sv_val = (had_n_mode == 1u && sv != nullptr) ? load_fp16_f32(sv[n_idx]) : 1.0f;
            const uint32_t out_col = row_perm != nullptr ? static_cast<uint32_t>(row_perm[n_idx]) : n_idx;

            int32_t sum = 0;
            #pragma unroll
            for (int w = 0; w < NWAVES; ++w) {
                sum += s_red[buf][w][n_lane];
            }
            float val = static_cast<float>(sum) * sa * scale_w;
            if (had_n_mode == 1u) {
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    const float peer = __shfl_xor(val, d, 16);
                    val = (n_lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
                }
                val = val * 0.25f * sv_val;
                if (sub_half == 0u) {
                    if (mean_bias != nullptr) {
                        val += mean_bias[n_idx];
                    }
                    if (residual_add_input != nullptr) {
                        const uint16_t v16 = f32_to_bf16_bits(val);
                        const float sr =
                            load_bf16_f32(residual_add_input + out_col) + load_bf16_bits_f32(v16);
                        reinterpret_cast<uint16_t*>(output)[out_col] = f32_to_bf16_bits(sr);
                    } else {
                        store_output(output, out_col, val, out_bf16);
                    }
                }
            } else if (had_n_mode == 0u) {
                if (sub_half == 0u) {
                    if (mean_bias != nullptr) {
                        val += mean_bias[n_idx];
                    }
                    if (residual_add_input != nullptr) {
                        const uint16_t v16 = f32_to_bf16_bits(val);
                        const float sr =
                            load_bf16_f32(residual_add_input + out_col) + load_bf16_bits_f32(v16);
                        reinterpret_cast<uint16_t*>(output)[out_col] = f32_to_bf16_bits(sr);
                    } else {
                        store_output(output, out_col, val, out_bf16);
                    }
                }
            } else {
                if (sub_half == 0u) {
                    tmp_accum[n_idx] = val;
                }
            }
        }
    }
}

struct SrdM1MultiKernelProj {
    const uint4* codes;
    const uint4* dense_codes;
    const uint16_t* scales;
    const uint16_t* su;
    const uint16_t* sv;
    const float* act_mu;
    const float* mean_bias;
    const int32_t* row_perm;
    void* output;
    uint32_t tiles_packed;
    uint32_t flags;
};

template <int DMODE, int COUNT>
__global__ void __launch_bounds__(512) srd_fused_decode_m1_multi_kernel(
    const uint16_t* __restrict__ input_a,
    const uint16_t* __restrict__ input_b,
    uint16_t* __restrict__ residual_out,
    const uint16_t* __restrict__ norm_weight,
    uint16_t* __restrict__ norm_out,
    float eps,
    const uint32_t* __restrict__ tp_biased,
    uint32_t K,
    SrdM1MultiKernelProj p0,
    SrdM1MultiKernelProj p1,
    SrdM1MultiKernelProj p2) {
    constexpr int kWaves = 16;
    constexpr int kItersCap = 3;
    constexpr uint32_t kThreads = 512u;
    constexpr uint32_t kNormWaves = 8u;
    constexpr uint32_t kNormIterElems = kNormWaves * 128u;
    constexpr int kNormIters = 6;

    alignas(16) __shared__ uint32_t s_tp[4096];
    __shared__ int32_t s_red[2][kWaves][16];
    __shared__ float s_amax[kWaves];
    __shared__ float s_scale_a;
    __shared__ float s_inv_scale;
    __shared__ uint32_t s_xfer[kItersCap][kNormWaves][32];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_lane = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t k_blocks = K >> 5u;

    bool need_tp = (p0.tiles_packed & 0xFFFFu) > (p0.tiles_packed >> 16u);
    if constexpr (COUNT >= 2) need_tp = need_tp || ((p1.tiles_packed & 0xFFFFu) > (p1.tiles_packed >> 16u));
    if constexpr (COUNT >= 3) need_tp = need_tp || ((p2.tiles_packed & 0xFFFFu) > (p2.tiles_packed >> 16u));
    if (need_tp) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(tp_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            stp4[i] = tp4[i];
        }
    }

    float r0[kNormIters];
    float r1[kNormIters];
    float r2[kNormIters];
    float r3[kNormIters];
    float sum0 = 0.0f;
    float sum1 = 0.0f;
    if (wave_id < kNormWaves) {
        #pragma unroll
        for (int it = 0; it < kNormIters; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kNormIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float v0, v1, v2, v3;
                load_bf16x4(input_a + k, v0, v1, v2, v3);
                if (input_b != nullptr) {
                    float u0, u1, u2, u3;
                    load_bf16x4(input_b + k, u0, u1, u2, u3);
                    const uint16_t rv0 = f32_to_bf16_bits(v0 + u0);
                    const uint16_t rv1 = f32_to_bf16_bits(v1 + u1);
                    const uint16_t rv2 = f32_to_bf16_bits(v2 + u2);
                    const uint16_t rv3 = f32_to_bf16_bits(v3 + u3);
                    if (blockIdx.x == 0u && residual_out != nullptr) {
                        store_bf16x4(residual_out + k, rv0, rv1, rv2, rv3);
                    }
                    v0 = load_bf16_bits_f32(rv0);
                    v1 = load_bf16_bits_f32(rv1);
                    v2 = load_bf16_bits_f32(rv2);
                    v3 = load_bf16_bits_f32(rv3);
                }
                r0[it] = v0;
                r1[it] = v1;
                r2[it] = v2;
                r3[it] = v3;
                sum0 = __fmaf_rn(v0, v0, sum0);
                sum1 = __fmaf_rn(v1, v1, sum1);
                sum0 = __fmaf_rn(v2, v2, sum0);
                sum1 = __fmaf_rn(v3, v3, sum1);
            }
        }
    }
    const float inv_rms = srd_block_inv_rms<kNormWaves, kNormIters>(
        sum0, sum1, r0, r1, r2, r3, K, eps, s_amax, s_scale_a, wave_id, lane);

    uint2 norm_bf16[kNormIters];
    if (wave_id < kNormWaves) {
        #pragma unroll
        for (int it = 0; it < kNormIters; ++it) {
            const uint32_t k = static_cast<uint32_t>(it) * kNormIterElems + wave_id * 128u + lane * 4u;
            if (k < K) {
                float w0, w1, w2, w3;
                load_bf16x4(norm_weight + k, w0, w1, w2, w3);
                const uint16_t nv0 = f32_to_bf16_bits((r0[it] * inv_rms) * (1.0f + w0));
                const uint16_t nv1 = f32_to_bf16_bits((r1[it] * inv_rms) * (1.0f + w1));
                const uint16_t nv2 = f32_to_bf16_bits((r2[it] * inv_rms) * (1.0f + w2));
                const uint16_t nv3 = f32_to_bf16_bits((r3[it] * inv_rms) * (1.0f + w3));
                if (blockIdx.x == 0u && norm_out != nullptr) {
                    store_bf16x4(norm_out + k, nv0, nv1, nv2, nv3);
                }
                norm_bf16[it] = make_uint2(
                    static_cast<uint32_t>(nv0) | (static_cast<uint32_t>(nv1) << 16u),
                    static_cast<uint32_t>(nv2) | (static_cast<uint32_t>(nv3) << 16u));
            }
        }
    }

    uint32_t tile_shift = 0u;

    auto run_proj = [&](const SrdM1MultiKernelProj& proj, bool need_pre_barrier) {
        const uint32_t total_n_tiles = proj.tiles_packed & 0xFFFFu;
        const uint32_t dense_tiles = proj.tiles_packed >> 16u;
        const uint32_t had_k = proj.flags & 0xFFFFu;
        const uint32_t had_n_mode = (proj.flags >> 16u) & 1u;
        const bool out_bf16 = ((proj.flags >> 17u) & 1u) != 0u;
        const uint32_t start_tile = (blockIdx.x + tile_shift) % gridDim.x;
        const uint32_t rem = total_n_tiles % gridDim.x;
        tile_shift = (tile_shift + gridDim.x - rem) % gridDim.x;
        if (start_tile >= total_n_tiles) return;

        if (need_pre_barrier) {
            detail::lds_barrier();
        }
        const float inv_sqrt = (had_k == 128u)
                                   ? 0.08838834764831844f
                                   : ((had_k == 64u) ? 0.125f : 1.0f);
        float t0[kNormIters];
        float t1[kNormIters];
        float t2[kNormIters];
        float t3[kNormIters];
        if (wave_id < kNormWaves) {
            float local_amax = 0.0f;
            #pragma unroll
            for (int it = 0; it < kNormIters; ++it) {
                const uint32_t k =
                    static_cast<uint32_t>(it) * kNormIterElems + wave_id * 128u + lane * 4u;
                if (k < K) {
                    const uint2 nb = norm_bf16[it];
                    float v0 = load_bf16_bits_f32(static_cast<uint16_t>(nb.x & 0xFFFFu));
                    float v1 = load_bf16_bits_f32(static_cast<uint16_t>(nb.x >> 16u));
                    float v2 = load_bf16_bits_f32(static_cast<uint16_t>(nb.y & 0xFFFFu));
                    float v3 = load_bf16_bits_f32(static_cast<uint16_t>(nb.y >> 16u));
                    rotate_4(proj.su, proj.act_mu, k, had_k, lane, v0, v1, v2, v3);
                    t0[it] = v0;
                    t1[it] = v1;
                    t2[it] = v2;
                    t3[it] = v3;
                    local_amax = fmaxf(local_amax, fmaxf(fmaxf(fabsf(v0), fabsf(v1)),
                                                         fmaxf(fabsf(v2), fabsf(v3))));
                }
            }
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                local_amax = fmaxf(local_amax, __shfl_xor(local_amax, d, 32));
            }
            if (lane == 0u) s_amax[wave_id] = local_amax;
        }
        detail::lds_barrier();
        if (wave_id == 0u) {
            float bmax = (lane < kNormWaves) ? s_amax[lane] : 0.0f;
            #pragma unroll
            for (int d = static_cast<int>(kNormWaves >> 1u); d > 0; d >>= 1) {
                bmax = fmaxf(bmax, __shfl_xor(bmax, d, static_cast<int>(kNormWaves)));
            }
            if (lane == 0u) {
                const float amax = fmaxf(bmax * inv_sqrt, 1e-8f);
                const float sa = amax * (1.0f / 127.0f);
                s_scale_a = sa;
                s_inv_scale = inv_sqrt / sa;
            }
        }
        detail::lds_barrier();

        SrdXqRegs my_xq{};
        const float inv_s = s_inv_scale;
        if (wave_id < kNormWaves) {
            #pragma unroll
            for (int g = 0; g < kItersCap; ++g) {
                const int it_even = g * 2;
                const uint32_t k_even =
                    static_cast<uint32_t>(it_even) * kNormIterElems + wave_id * 128u + lane * 4u;
                const uint32_t raw_even =
                    (k_even < K) ? pack_i8x4(t0[it_even], t1[it_even], t2[it_even], t3[it_even], inv_s) : 0u;
                srd_store_xq_reg<kItersCap>(my_xq, g, srd_preperm_xq(raw_even, sub_half));

                const int it_odd = g * 2 + 1;
                const uint32_t k_odd =
                    static_cast<uint32_t>(it_odd) * kNormIterElems + wave_id * 128u + lane * 4u;
                const uint32_t raw_odd =
                    (k_odd < K) ? pack_i8x4(t0[it_odd], t1[it_odd], t2[it_odd], t3[it_odd], inv_s) : 0u;
                s_xfer[g][wave_id][lane] = srd_preperm_xq(raw_odd, sub_half);
            }
        }
        detail::lds_barrier();
        if (wave_id >= kNormWaves) {
            #pragma unroll
            for (int g = 0; g < kItersCap; ++g) {
                srd_store_xq_reg<kItersCap>(my_xq, g, s_xfer[g][wave_id - kNormWaves][lane]);
            }
        }

        const float sa = s_scale_a;
        uint32_t iter = 0u;
        for (uint32_t n_tile = start_tile; n_tile < total_n_tiles; n_tile += gridDim.x, ++iter) {
            const uint32_t buf = iter & 1u;
            int32_t acc = 0;

            if (n_tile < dense_tiles) {
                const uint4* tile_ptr =
                    proj.dense_codes + static_cast<uint64_t>(n_tile) * k_blocks * 32u;
                acc = srd_m1_dense_tile_dot<kWaves, kItersCap>(
                    tile_ptr, my_xq, k_blocks, wave_id, lane, sub_half);
            } else {
                const uint32_t rd_tile = n_tile - dense_tiles;
                const uint4* tile_ptr =
                    proj.codes + static_cast<uint64_t>(rd_tile) * k_blocks * 16u;
                acc = srd_m1_rd4vq_tile_dot<DMODE, kWaves, kItersCap>(
                    tile_ptr, my_xq, s_tp, k_blocks, wave_id, n_lane, sub_half);
            }

            acc += __shfl_xor(acc, 16, 32);
            if (sub_half == 0u) {
                s_red[buf][wave_id][n_lane] = acc;
            }
            detail::lds_barrier();

            if (wave_id == 0u) {
                const uint32_t n_idx = n_tile * 16u + n_lane;
                const float scale_w = load_fp16_f32(proj.scales[n_idx]);
                const float sv_val =
                    (had_n_mode == 1u && proj.sv != nullptr) ? load_fp16_f32(proj.sv[n_idx]) : 1.0f;
                const uint32_t out_col =
                    proj.row_perm != nullptr ? static_cast<uint32_t>(proj.row_perm[n_idx]) : n_idx;

                int32_t sum = 0;
                #pragma unroll
                for (int w = 0; w < kWaves; ++w) {
                    sum += s_red[buf][w][n_lane];
                }
                float val = static_cast<float>(sum) * sa * scale_w;
                if (had_n_mode == 1u) {
                    #pragma unroll
                    for (int d = 1; d < 16; d <<= 1) {
                        const float peer = __shfl_xor(val, d, 16);
                        val = (n_lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
                    }
                    val = val * 0.25f * sv_val;
                }
                if (sub_half == 0u) {
                    if (proj.mean_bias != nullptr) {
                        val += proj.mean_bias[n_idx];
                    }
                    store_output(proj.output, out_col, val, out_bf16);
                }
            }
        }
    };

    run_proj(p0, false);
    if constexpr (COUNT >= 2) {
        run_proj(p1, true);
    }
    if constexpr (COUNT >= 3) {
        run_proj(p2, true);
    }
}

template <int DMODE, int NWAVES, int M_TILE>
__global__ void __launch_bounds__(NWAVES * 32) srd_decode_gemv_kernel(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    const uint4* __restrict__ codes,
    const uint4* __restrict__ dense_codes,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    const uint32_t* __restrict__ tp_biased,
    void* __restrict__ output,
    float* __restrict__ tmp_accum,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t dense_tiles,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    constexpr uint32_t kThreads = static_cast<uint32_t>(NWAVES) * 32u;
    constexpr int kRedBufs = (M_TILE <= 4) ? 2 : 1;

    alignas(16) __shared__ uint32_t s_tp[4096];
    __shared__ int32_t s_red[kRedBufs][NWAVES][M_TILE][16];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_lane = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t total_n_tiles = N >> 4u;
    const uint32_t k_blocks = K >> 5u;

    if (total_n_tiles > dense_tiles) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(tp_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            stp4[i] = tp4[i];
        }
        detail::lds_barrier();
    }

    const uint32_t kb_begin = (wave_id * k_blocks) / static_cast<uint32_t>(NWAVES);
    const uint32_t kb_end = ((wave_id + 1u) * k_blocks) / static_cast<uint32_t>(NWAVES);

    uint32_t iter = 0u;
    for (uint32_t n_tile = blockIdx.x; n_tile < total_n_tiles; n_tile += gridDim.x, ++iter) {
        const uint32_t buf = (kRedBufs == 2) ? (iter & 1u) : 0u;
        int32_t acc[M_TILE];
        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) acc[m] = 0;

        if (n_tile < dense_tiles) {
            const uint4* tile_ptr = dense_codes + static_cast<uint64_t>(n_tile) * k_blocks * 32u;
            for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
                const uint4 d_raw = tile_ptr[static_cast<uint64_t>(kb) * 32u + lane];
                const uint32_t k_lo = (kb << 5u) + (sub_half << 3u);
                const uint32_t k_hi = k_lo + 16u;
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (static_cast<uint32_t>(m) < M) {
                        const int8_t* x_row = x_q + static_cast<uint64_t>(m) * K;
                        const uint2 a_lo = *reinterpret_cast<const uint2*>(x_row + k_lo);
                        const uint2 a_hi = *reinterpret_cast<const uint2*>(x_row + k_hi);
                        acc[m] = __builtin_amdgcn_sudot4(
                            true, static_cast<int32_t>(a_lo.x), true, static_cast<int32_t>(d_raw.x), acc[m], false);
                        acc[m] = __builtin_amdgcn_sudot4(
                            true, static_cast<int32_t>(a_lo.y), true, static_cast<int32_t>(d_raw.y), acc[m], false);
                        acc[m] = __builtin_amdgcn_sudot4(
                            true, static_cast<int32_t>(a_hi.x), true, static_cast<int32_t>(d_raw.z), acc[m], false);
                        acc[m] = __builtin_amdgcn_sudot4(
                            true, static_cast<int32_t>(a_hi.y), true, static_cast<int32_t>(d_raw.w), acc[m], false);
                    }
                }
            }
        } else if (kb_begin < kb_end) {
            const uint32_t rd_tile = n_tile - dense_tiles;
            const uint4* tile_ptr = codes + static_cast<uint64_t>(rd_tile) * k_blocks * 16u;
            uint4 w_cur = tile_ptr[static_cast<uint64_t>(kb_begin) * 16u + n_lane];
            for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
                uint4 w_nxt;
                if (kb + 1u < kb_end) {
                    w_nxt = tile_ptr[static_cast<uint64_t>(kb + 1u) * 16u + n_lane];
                }
                uint32_t q0, q1, q2, q3;
                srd_decode_lane<DMODE>(w_cur, s_tp, sub_half, q0, q1, q2, q3);
                const uint32_t k_lo = (kb << 5u) + (sub_half << 3u);
                const uint32_t k_hi = k_lo + 16u;
                #pragma unroll
                for (int m = 0; m < M_TILE; ++m) {
                    if (static_cast<uint32_t>(m) < M) {
                        const int8_t* x_row = x_q + static_cast<uint64_t>(m) * K;
                        const uint2 a_lo = *reinterpret_cast<const uint2*>(x_row + k_lo);
                        const uint2 a_hi = *reinterpret_cast<const uint2*>(x_row + k_hi);
                        acc[m] = __builtin_amdgcn_sudot4(
                            true, static_cast<int32_t>(a_lo.x), true, static_cast<int32_t>(q0), acc[m], false);
                        acc[m] = __builtin_amdgcn_sudot4(
                            true, static_cast<int32_t>(a_lo.y), true, static_cast<int32_t>(q1), acc[m], false);
                        acc[m] = __builtin_amdgcn_sudot4(
                            true, static_cast<int32_t>(a_hi.x), true, static_cast<int32_t>(q2), acc[m], false);
                        acc[m] = __builtin_amdgcn_sudot4(
                            true, static_cast<int32_t>(a_hi.y), true, static_cast<int32_t>(q3), acc[m], false);
                    }
                }
                w_cur = w_nxt;
            }
        }

        #pragma unroll
        for (int m = 0; m < M_TILE; ++m) {
            acc[m] += __shfl_xor(acc[m], 16, 32);
            if (sub_half == 0u) {
                s_red[buf][wave_id][m][n_lane] = acc[m];
            }
        }
        detail::lds_barrier();

        if (wave_id == 0u) {
            const uint32_t n_idx = n_tile * 16u + n_lane;
            const float scale_w = load_fp16_f32(scales[n_idx]);
            const float sv_val = (had_n_mode == 1u && sv != nullptr) ? load_fp16_f32(sv[n_idx]) : 1.0f;
            const float mb_val =
                (had_n_mode <= 1u && mean_bias != nullptr && sub_half == 0u) ? mean_bias[n_idx] : 0.0f;
            const uint32_t out_col = row_perm != nullptr ? static_cast<uint32_t>(row_perm[n_idx]) : n_idx;

            #pragma unroll
            for (int m = 0; m < M_TILE; ++m) {
                if (static_cast<uint32_t>(m) < M) {
                    int32_t sum = 0;
                    #pragma unroll
                    for (int w = 0; w < NWAVES; ++w) {
                        sum += s_red[buf][w][m][n_lane];
                    }
                    float val = static_cast<float>(sum) * scale_a[m] * scale_w;
                    if (had_n_mode == 1u) {
                        #pragma unroll
                        for (int d = 1; d < 16; d <<= 1) {
                            const float peer = __shfl_xor(val, d, 16);
                            val = (n_lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
                        }
                        val = val * 0.25f * sv_val;
                        if (sub_half == 0u) {
                            store_output(output, static_cast<uint64_t>(m) * output_row_stride + out_col,
                                         val + mb_val, out_bf16);
                        }
                    } else if (had_n_mode == 0u) {
                        if (sub_half == 0u) {
                            store_output(output, static_cast<uint64_t>(m) * output_row_stride + out_col,
                                         val + mb_val, out_bf16);
                        }
                    } else {
                        if (sub_half == 0u) {
                            tmp_accum[static_cast<uint64_t>(m) * N + n_idx] = val;
                        }
                    }
                }
            }
        }
        if constexpr (kRedBufs == 1) {
            detail::lds_barrier();
        }
    }
}

__device__ __forceinline__ void srd_gemmd_store_epilogue(
    const I8 (&acc)[kGemmdPTW][kGemmdPTA],
    const float* __restrict__ scale_a,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    void* __restrict__ output,
    uint32_t rows,
    uint32_t m0,
    uint32_t arow,
    uint32_t wt0,
    uint32_t lane,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;
    const bool has_sv = sv != nullptr;
    float scale_w[kGemmdPTW];
    float sv_val[kGemmdPTW];
    float mb_val[kGemmdPTW];
    uint32_t out_col[kGemmdPTW];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        const uint32_t ni = (wt0 + i) * 16u + row;
        scale_w[i] = load_fp16_f32(scales[ni]);
        sv_val[i] = has_sv ? load_fp16_f32(sv[ni]) : 1.0f;
        mb_val[i] = (mean_bias != nullptr) ? mean_bias[ni] : 0.0f;
        out_col[i] = row_perm != nullptr ? static_cast<uint32_t>(row_perm[ni]) : ni;
    }

    #pragma unroll
    for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
        #pragma unroll
        for (uint32_t t = 0u; t < 8u; ++t) {
            const uint32_t m_row = m0 + arow + j * 16u + (half << 3u) + t;
            const bool m_ok = m_row < rows;
            const float sa = m_ok ? scale_a[m_row] : 0.0f;
            if (had_n_mode == 2u) {
                float v0 = m_ok ? (static_cast<float>(acc[0][j][t]) * sa * scale_w[0]) : 0.0f;
                float v1 = m_ok ? (static_cast<float>(acc[1][j][t]) * sa * scale_w[1]) : 0.0f;
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    const float p0 = __shfl_xor(v0, d, 16);
                    const float p1 = __shfl_xor(v1, d, 16);
                    const bool hi = (row & static_cast<uint32_t>(d)) != 0u;
                    v0 = hi ? (p0 - v0) : (v0 + p0);
                    v1 = hi ? (p1 - v1) : (v1 + p1);
                }
                float u0 = (v0 + v1) * 0.17677669529663689f;
                float u1 = (v0 - v1) * 0.17677669529663689f;
                if (has_sv) {
                    u0 *= sv_val[0];
                    u1 *= sv_val[1];
                }
                if (m_ok) {
                    store_output(output, static_cast<uint64_t>(m_row) * output_row_stride + out_col[0],
                                 u0 + mb_val[0], out_bf16);
                    store_output(output, static_cast<uint64_t>(m_row) * output_row_stride + out_col[1],
                                 u1 + mb_val[1], out_bf16);
                }
            } else {
                #pragma unroll
                for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
                    float val = m_ok ? (static_cast<float>(acc[i][j][t]) * sa * scale_w[i]) : 0.0f;
                    if (had_n_mode == 1u) {
                        #pragma unroll
                        for (int d = 1; d < 16; d <<= 1) {
                            const float peer = __shfl_xor(val, d, 16);
                            val = (row & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
                        }
                        val *= 0.25f;
                    }
                    if (has_sv) {
                        val *= sv_val[i];
                    }
                    if (m_ok) {
                        store_output(output, static_cast<uint64_t>(m_row) * output_row_stride + out_col[i],
                                     val + mb_val[i], out_bf16);
                    }
                }
            }
        }
    }
}

template <int DMODE, int WPE, uint32_t GROUP_M>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(WPE, WPE)))
srd_prefill_gemmd_kernel(
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    const uint4* __restrict__ codes,
    const uint4* __restrict__ dense_codes,
    const uint32_t* __restrict__ tp_biased,
    int8_t* __restrict__ wshuf,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    void* __restrict__ output,
    uint32_t* __restrict__ ctl,
    uint32_t rows,
    uint32_t N,
    uint32_t K,
    uint32_t n_base_tile,
    uint32_t dense_tiles,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    (void)N;
    uint32_t bm = blockIdx.x;
    uint32_t bn = blockIdx.y;
    if (gridDim.x > GROUP_M) {
        const uint32_t per = GROUP_M * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * GROUP_M;
        const uint32_t r = lin % per;
        const uint32_t gm = min(gridDim.x - first, GROUP_M);
        bm = first + r % gm;
        bn = r / gm;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t m0 = bm * kGemmdBM;
    const uint32_t n0_tile = n_base_tile + bn * 8u;
    const uint32_t ksuper = K / kGemmdFK;

    __shared__ union {
        alignas(16) uint32_t s_tp[4096];
        alignas(16) uint8_t s_a[2][kGemmdBM * kGemmdPad];
    } lds;
    __shared__ uint32_t s_v;

    {
        uint32_t* const c = ctl + 3u * (n0_tile >> 3u);
        bool tp_loaded = false;
        for (;;) {
            if (tid == 0u) {
                uint32_t v = __hip_atomic_load(c + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (v < 8u) {
                    v = __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                s_v = v < 8u ? v : 8u;
            }
            __syncthreads();
            const uint32_t st = __builtin_amdgcn_readfirstlane(s_v);
            __syncthreads();
            if (st >= 8u) break;
            const uint32_t tile_idx = n0_tile + st;
            if (tile_idx >= dense_tiles && !tp_loaded) {
                const uint4* tp4 = reinterpret_cast<const uint4*>(tp_biased);
                uint4* stp4 = reinterpret_cast<uint4*>(lds.s_tp);
                #pragma unroll
                for (uint32_t i = tid; i < 1024u; i += 256u) {
                    stp4[i] = tp4[i];
                }
                detail::lds_barrier();
                tp_loaded = true;
            }
            srd_wdec_strip<DMODE>(codes, dense_codes, lds.s_tp, wshuf,
                                    tile_idx, ksuper, dense_tiles, wave, lane);
            __threadfence();
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_fetch_add(c + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (tid == 0u) {
            while (__hip_atomic_load(c + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 8u) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        __threadfence();
    }

    const uint32_t ww = wave % kGemmdPWW;
    const uint32_t wa = wave / kGemmdPWW;
    const uint32_t nkb = K >> 7u;
    const uint32_t sr = tid >> 1u;
    const uint32_t sc = (tid & 1u) << 5u;
    const uint8_t* const asrc = x_q + static_cast<uint64_t>(min(m0 + sr, rows - 1u)) * K + sc;
    const uint32_t wt0 = n0_tile + ww * kGemmdPTW;
    const uint8_t* const wsrc = reinterpret_cast<const uint8_t*>(wshuf) +
                                static_cast<uint64_t>(wt0) * ksuper * 1024u +
                                static_cast<uint64_t>(lane) * 32u;
    const uint32_t arow = wa * kGemmdPTA * 16u;

    I8 acc[kGemmdPTW][kGemmdPTA];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
            acc[i][j] = I8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    Stage8 pa = stage8_load(asrc);
    Stage8 w0[kGemmdPTW];
    Stage8 w1[kGemmdPTW];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        w0[i] = stage8_load(wsrc + static_cast<uint64_t>(i) * ksuper * 1024u);
    }

    auto step = [&](uint32_t kb, uint32_t half_k, Stage8 (&cur)[kGemmdPTW], Stage8 (&nxt)[kGemmdPTW]) {
        stage8_store(lds.s_a[half_k], sr, sc, pa);
        detail::lds_barrier();
        const uint32_t c1 = min(kb * 128u + (half_k + 1u) * kGemmdFK, K - kGemmdFK);
        pa = stage8_load(asrc + c1);
        const uint32_t s_nxt = c1 / kGemmdFK;
        #pragma unroll
        for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
            nxt[i] = stage8_load(wsrc + (static_cast<uint64_t>(i) * ksuper + s_nxt) * 1024u);
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            I2 af[kGemmdPTA];
            #pragma unroll
            for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                af[j] = frag_lds(lds.s_a[half_k], arow + j * 16u, ks * 16u, lane);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
                const I2 bf = frag_of(cur[i], ks);
                #pragma unroll
                for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, af[j], true, bf, acc[i][j], false);
                }
            }
        }
    };

    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        step(kb, 0u, w0, w1);
        step(kb, 1u, w1, w0);
    }

    srd_gemmd_store_epilogue(
        acc, scale_a, scales, sv, mean_bias, row_perm, output,
        rows, m0, arow, wt0, lane, output_row_stride, had_n_mode, out_bf16);

    {
        uint32_t* const c = ctl + 3u * (n0_tile >> 3u);
        __syncthreads();
        if (tid == 0u &&
            __hip_atomic_fetch_add(c + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                gridDim.x - 1u) {
            __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <int DMODE, int WPE, uint32_t GROUP_M>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(WPE, WPE)))
srd_prefill_gemmd_splitk_kernel(
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    const uint4* __restrict__ codes,
    const uint4* __restrict__ dense_codes,
    const uint32_t* __restrict__ tp_biased,
    int8_t* __restrict__ wshuf,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    void* __restrict__ output,
    uint32_t* __restrict__ ctl,
    int32_t* __restrict__ sk_partials,
    uint32_t* __restrict__ sk_flags,
    uint32_t rows,
    uint32_t N,
    uint32_t K,
    uint32_t n_base_tile,
    uint32_t dense_tiles,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    (void)N;
    uint32_t bm = blockIdx.x;
    uint32_t bn = blockIdx.y;
    const uint32_t sk_id = blockIdx.z;
    const uint32_t sk_cnt = gridDim.z;
    if (gridDim.x > GROUP_M) {
        const uint32_t per = GROUP_M * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * GROUP_M;
        const uint32_t r = lin % per;
        const uint32_t gm = min(gridDim.x - first, GROUP_M);
        bm = first + r % gm;
        bn = r / gm;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t m0 = bm * kGemmdBM;
    const uint32_t n0_tile = n_base_tile + bn * 8u;
    const uint32_t ksuper = K / kGemmdFK;

    __shared__ union {
        alignas(16) uint32_t s_tp[4096];
        alignas(16) uint8_t s_a[2][kGemmdBM * kGemmdPad];
    } lds;
    __shared__ uint32_t s_v;

    {
        uint32_t* const c = ctl + 3u * (n0_tile >> 3u);
        bool tp_loaded = false;
        for (;;) {
            if (tid == 0u) {
                uint32_t v = __hip_atomic_load(c + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (v < 8u) {
                    v = __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                s_v = v < 8u ? v : 8u;
            }
            __syncthreads();
            const uint32_t st = __builtin_amdgcn_readfirstlane(s_v);
            __syncthreads();
            if (st >= 8u) break;
            const uint32_t tile_idx = n0_tile + st;
            if (tile_idx >= dense_tiles && !tp_loaded) {
                const uint4* tp4 = reinterpret_cast<const uint4*>(tp_biased);
                uint4* stp4 = reinterpret_cast<uint4*>(lds.s_tp);
                #pragma unroll
                for (uint32_t i = tid; i < 1024u; i += 256u) {
                    stp4[i] = tp4[i];
                }
                detail::lds_barrier();
                tp_loaded = true;
            }
            srd_wdec_strip<DMODE>(codes, dense_codes, lds.s_tp, wshuf,
                                    tile_idx, ksuper, dense_tiles, wave, lane);
            __threadfence();
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_fetch_add(c + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (tid == 0u) {
            while (__hip_atomic_load(c + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 8u) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        __threadfence();
    }

    const uint32_t ww = wave % kGemmdPWW;
    const uint32_t wa = wave / kGemmdPWW;
    const uint32_t nkb = K >> 7u;
    const uint32_t base_kb = nkb / sk_cnt;
    const uint32_t extra_kb = nkb % sk_cnt;
    const uint32_t kb_begin = sk_id * base_kb + min(sk_id, extra_kb);
    const uint32_t kb_end = kb_begin + base_kb + (sk_id < extra_kb ? 1u : 0u);

    const uint32_t sr = tid >> 1u;
    const uint32_t sc = (tid & 1u) << 5u;
    const uint8_t* const asrc = x_q + static_cast<uint64_t>(min(m0 + sr, rows - 1u)) * K + sc;
    const uint32_t wt0 = n0_tile + ww * kGemmdPTW;
    const uint8_t* const wsrc = reinterpret_cast<const uint8_t*>(wshuf) +
                                static_cast<uint64_t>(wt0) * ksuper * 1024u +
                                static_cast<uint64_t>(lane) * 32u;
    const uint32_t arow = wa * kGemmdPTA * 16u;

    I8 acc[kGemmdPTW][kGemmdPTA];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
            acc[i][j] = I8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t c0 = kb_begin * 128u;
    const uint32_t s0 = kb_begin * 2u;
    Stage8 pa = stage8_load(asrc + c0);
    Stage8 w0[kGemmdPTW];
    Stage8 w1[kGemmdPTW];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        w0[i] = stage8_load(wsrc + (static_cast<uint64_t>(i) * ksuper + s0) * 1024u);
    }

    auto step = [&](uint32_t kb, uint32_t half_k, Stage8 (&cur)[kGemmdPTW], Stage8 (&nxt)[kGemmdPTW]) {
        stage8_store(lds.s_a[half_k], sr, sc, pa);
        detail::lds_barrier();
        const uint32_t c1 = min(kb * 128u + (half_k + 1u) * kGemmdFK, K - kGemmdFK);
        pa = stage8_load(asrc + c1);
        const uint32_t s_nxt = c1 / kGemmdFK;
        #pragma unroll
        for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
            nxt[i] = stage8_load(wsrc + (static_cast<uint64_t>(i) * ksuper + s_nxt) * 1024u);
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            I2 af[kGemmdPTA];
            #pragma unroll
            for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                af[j] = frag_lds(lds.s_a[half_k], arow + j * 16u, ks * 16u, lane);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
                const I2 bf = frag_of(cur[i], ks);
                #pragma unroll
                for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, af[j], true, bf, acc[i][j], false);
                }
            }
        }
    };

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        step(kb, 0u, w0, w1);
        step(kb, 1u, w1, w0);
    }

    const uint32_t tile_linear = bn * gridDim.x + bm;
    if (sk_id > 0u) {
        const uint32_t slot_idx = tile_linear * (sk_cnt - 1u) + (sk_id - 1u);
        int4* const dst4 =
            reinterpret_cast<int4*>(sk_partials + static_cast<uint64_t>(slot_idx) * 16384u);
        uint32_t s = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                dst4[(s + 0u) * 256u + tid] = make_int4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                dst4[(s + 1u) * 256u + tid] = make_int4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                s += 2u;
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(sk_flags + slot_idx, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        for (uint32_t peer = 1u; peer < sk_cnt; ++peer) {
            const uint32_t slot_idx = tile_linear * (sk_cnt - 1u) + (peer - 1u);
            if (tid == 0u) {
                while (__hip_atomic_load(sk_flags + slot_idx, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                    __builtin_amdgcn_s_sleep(2);
                }
            }
            __syncthreads();
            __threadfence();
            const int4* const src4 =
                reinterpret_cast<const int4*>(sk_partials + static_cast<uint64_t>(slot_idx) * 16384u);
            uint32_t s = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
                #pragma unroll
                for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                    const int4 v0 = src4[(s + 0u) * 256u + tid];
                    const int4 v1 = src4[(s + 1u) * 256u + tid];
                    acc[i][j][0] += v0.x;
                    acc[i][j][1] += v0.y;
                    acc[i][j][2] += v0.z;
                    acc[i][j][3] += v0.w;
                    acc[i][j][4] += v1.x;
                    acc[i][j][5] += v1.y;
                    acc[i][j][6] += v1.z;
                    acc[i][j][7] += v1.w;
                    s += 2u;
                }
            }
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_store(sk_flags + slot_idx, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }

        srd_gemmd_store_epilogue(
            acc, scale_a, scales, sv, mean_bias, row_perm, output,
            rows, m0, arow, wt0, lane, output_row_stride, had_n_mode, out_bf16);
    }

    {
        uint32_t* const c = ctl + 3u * (n0_tile >> 3u);
        __syncthreads();
        if (tid == 0u &&
            __hip_atomic_fetch_add(c + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                gridDim.x * sk_cnt - 1u) {
            __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

__global__ void __launch_bounds__(512) srd_row_lds_permute_bf16_kernel(
    const uint16_t* __restrict__ src,
    const int32_t* __restrict__ row_perm,
    uint16_t* __restrict__ dst,
    uint32_t N,
    uint32_t output_row_stride) {
    extern __shared__ uint16_t s_row_u16[];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint16_t* src_row = src + static_cast<uint64_t>(m) * N;
    if ((reinterpret_cast<uintptr_t>(row_perm) & 15u) == 0u) {
        const uint2* src4 = reinterpret_cast<const uint2*>(src_row);
        const int4* perm4 = reinterpret_cast<const int4*>(row_perm);
        const uint32_t n4 = N >> 2u;
        for (uint32_t i = tid; i < n4; i += 512u) {
            const uint2 v = src4[i];
            const int4 p = perm4[i];
            s_row_u16[static_cast<uint32_t>(p.x)] = static_cast<uint16_t>(v.x & 0xFFFFu);
            s_row_u16[static_cast<uint32_t>(p.y)] = static_cast<uint16_t>(v.x >> 16u);
            s_row_u16[static_cast<uint32_t>(p.z)] = static_cast<uint16_t>(v.y & 0xFFFFu);
            s_row_u16[static_cast<uint32_t>(p.w)] = static_cast<uint16_t>(v.y >> 16u);
        }
    } else {
        for (uint32_t i = tid; i < N; i += 512u) {
            s_row_u16[static_cast<uint32_t>(row_perm[i])] = src_row[i];
        }
    }
    detail::lds_barrier();
    uint16_t* dst_row = dst + static_cast<uint64_t>(m) * output_row_stride;
    if ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u) {
        uint4* dst8 = reinterpret_cast<uint4*>(dst_row);
        const uint4* s8 = reinterpret_cast<const uint4*>(s_row_u16);
        const uint32_t n8 = N >> 3u;
        for (uint32_t i = tid; i < n8; i += 512u) {
            dst8[i] = s8[i];
        }
    } else {
        for (uint32_t i = tid; i < N; i += 512u) {
            dst_row[i] = s_row_u16[i];
        }
    }
}

__global__ void __launch_bounds__(512) srd_row_lds_permute_f32_kernel(
    const float* __restrict__ src,
    const int32_t* __restrict__ row_perm,
    float* __restrict__ dst,
    uint32_t N,
    uint32_t output_row_stride) {
    extern __shared__ float s_row_f32[];
    const uint32_t m = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const float* src_row = src + static_cast<uint64_t>(m) * N;
    if ((reinterpret_cast<uintptr_t>(row_perm) & 15u) == 0u) {
        const float4* src4 = reinterpret_cast<const float4*>(src_row);
        const int4* perm4 = reinterpret_cast<const int4*>(row_perm);
        const uint32_t n4 = N >> 2u;
        for (uint32_t i = tid; i < n4; i += 512u) {
            const float4 v = src4[i];
            const int4 p = perm4[i];
            s_row_f32[static_cast<uint32_t>(p.x)] = v.x;
            s_row_f32[static_cast<uint32_t>(p.y)] = v.y;
            s_row_f32[static_cast<uint32_t>(p.z)] = v.z;
            s_row_f32[static_cast<uint32_t>(p.w)] = v.w;
        }
    } else {
        for (uint32_t i = tid; i < N; i += 512u) {
            s_row_f32[static_cast<uint32_t>(row_perm[i])] = src_row[i];
        }
    }
    detail::lds_barrier();
    float* dst_row = dst + static_cast<uint64_t>(m) * output_row_stride;
    if ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u) {
        float4* dst4 = reinterpret_cast<float4*>(dst_row);
        const float4* s4 = reinterpret_cast<const float4*>(s_row_f32);
        const uint32_t n4 = N >> 2u;
        for (uint32_t i = tid; i < n4; i += 512u) {
            dst4[i] = s4[i];
        }
    } else {
        for (uint32_t i = tid; i < N; i += 512u) {
            dst_row[i] = s_row_f32[i];
        }
    }
}

template <int DMODE>
__global__ void __launch_bounds__(256) srd_recon_super64_kernel(
    const uint4* __restrict__ codes,
    const uint4* __restrict__ dense_codes,
    const uint32_t* __restrict__ tp_biased,
    int8_t* __restrict__ wshuf,
    uint32_t total_n_tiles,
    uint32_t ksuper,
    uint32_t dense_tiles) {
    alignas(16) __shared__ uint32_t s_tp[4096];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;

    if (total_n_tiles > dense_tiles) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(tp_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += 256u) {
            stp4[i] = tp4[i];
        }
        detail::lds_barrier();
    }

    for (uint32_t n_tile = blockIdx.x; n_tile < total_n_tiles; n_tile += gridDim.x) {
        srd_wdec_strip<DMODE>(codes, dense_codes, s_tp, wshuf,
                                n_tile, ksuper, dense_tiles, wave_id, lane);
    }
}

template <bool FULL_M, bool FULL_N>
__global__ void __launch_bounds__(kSuperThreads) srd_prefill_super64_kernel(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    const int8_t* __restrict__ wshuf,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    void* __restrict__ output,
    float* __restrict__ tmp_accum,
    uint32_t rows,
    uint32_t N,
    uint32_t n_base_tile,
    uint32_t K,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    alignas(16) __shared__ int8_t s_A[2u * kSuperASize];

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5u;
    const uint32_t row = lane & 15u;
    const uint32_t half = lane >> 4u;

    uint32_t bm = blockIdx.x;
    uint32_t bn = blockIdx.y;
    if (gridDim.x > kSuperGroupM) {
        const uint32_t per = kSuperGroupM * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * kSuperGroupM;
        const uint32_t r = lin % per;
        const uint32_t gm = min(gridDim.x - first, kSuperGroupM);
        bm = first + r % gm;
        bn = r / gm;
    }

    const uint32_t m0 = bm * kBlockM;
    const uint32_t total_n_tiles = N >> 4u;
    const uint32_t wm = wave % kWavesM;
    const uint32_t wn = wave / kWavesM;
    const uint32_t ntile = n_base_tile + bn * 16u + wn * kTilesN;
    const uint32_t ksuper = K / kSuperK;

    I8 acc[kTilesM][kTilesN];
    #pragma unroll
    for (uint32_t mt = 0u; mt < kTilesM; ++mt) {
        #pragma unroll
        for (uint32_t nt = 0u; nt < kTilesN; ++nt) {
            acc[mt][nt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    uint4 ar[kSuperPassA];
    const uint32_t ar0 = tid / kSuperChunks;
    const uint32_t ac0 = (tid % kSuperChunks) * 16u;
    auto load_a = [&](uint32_t s) {
        const uint64_t k0 = static_cast<uint64_t>(s) * kSuperK;
        #pragma unroll
        for (uint32_t p = 0u; p < kSuperPassA; ++p) {
            const uint32_t m = m0 + ar0 + p * (kSuperThreads / kSuperChunks);
            const uint64_t offset = static_cast<uint64_t>(FULL_M ? m : min(m, rows - 1u)) * K;
            ar[p] = *reinterpret_cast<const uint4*>(x_q + offset + ac0 + k0);
        }
    };
    auto store_a = [&](uint32_t buf) {
        int8_t* da = s_A + buf * kSuperASize;
        #pragma unroll
        for (uint32_t p = 0u; p < kSuperPassA; ++p) {
            const uint32_t r = ar0 + p * (kSuperThreads / kSuperChunks);
            uint2* d = reinterpret_cast<uint2*>(da + r * kSuperStride + ac0);
            const uint2* v = reinterpret_cast<const uint2*>(&ar[p]);
            d[0] = v[0];
            d[1] = v[1];
        }
    };

    I2 w[kTilesN][4];
    const uint64_t w_nt_stride = static_cast<uint64_t>(ksuper) * 1024u;
    const int8_t* const w_base =
        wshuf + static_cast<uint64_t>(ntile) * w_nt_stride + static_cast<uint64_t>(lane) * 32u;
    auto load_w_half = [&](uint32_t s, uint32_t h) {
        const uint64_t s_off = static_cast<uint64_t>(s) * 1024u + static_cast<uint64_t>(h) * 16u;
        #pragma unroll
        for (uint32_t nt = 0u; nt < kTilesN; ++nt) {
            if (FULL_N || (ntile + nt < total_n_tiles)) {
                const uint4 lo = *reinterpret_cast<const uint4*>(
                    w_base + static_cast<uint64_t>(nt) * w_nt_stride + s_off);
                w[nt][h * 2u + 0u][0] = static_cast<int32_t>(lo.x);
                w[nt][h * 2u + 0u][1] = static_cast<int32_t>(lo.y);
                w[nt][h * 2u + 1u][0] = static_cast<int32_t>(lo.z);
                w[nt][h * 2u + 1u][1] = static_cast<int32_t>(lo.w);
            } else {
                w[nt][h * 2u + 0u] = I2{0, 0};
                w[nt][h * 2u + 1u] = I2{0, 0};
            }
        }
    };

    load_a(0u);
    load_w_half(0u, 0u);
    load_w_half(0u, 1u);
    store_a(0u);
    detail::lds_barrier();

    for (uint32_t s = 0u; s < ksuper; ++s) {
        const uint32_t sn = (s + 1u < ksuper) ? (s + 1u) : s;
        load_a(sn);

        const int8_t* pa = s_A + (s & 1u) * kSuperASize;
        #pragma unroll
        for (uint32_t ks = 0u; ks < kSuperSteps; ++ks) {
            #pragma unroll
            for (uint32_t mt = 0u; mt < kTilesM; ++mt) {
                const I2 af = *reinterpret_cast<const I2*>(
                    pa + (wm * (kTilesM * 16u) + mt * 16u + row) * kSuperStride + ks * 16u + half * 8u);
                #pragma unroll
                for (uint32_t nt = 0u; nt < kTilesN; ++nt) {
                    acc[mt][nt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, af, true, w[nt][ks], acc[mt][nt], false);
                }
            }
            if (ks == 1u) load_w_half(sn, 0u);
            if (ks + 1u == kSuperSteps) load_w_half(sn, 1u);
        }

        store_a((s + 1u) & 1u);
        detail::lds_barrier();
    }

    float scale_w[kTilesN];
    float sv_val[kTilesN];
    float mb_val[kTilesN];
    uint32_t out_col[kTilesN];
    uint32_t n_idx_arr[kTilesN];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kTilesN; ++nt) {
        if (FULL_N || (ntile + nt < total_n_tiles)) {
            const uint32_t ni = (ntile + nt) * 16u + row;
            n_idx_arr[nt] = ni;
            scale_w[nt] = load_fp16_f32(scales[ni]);
            sv_val[nt] = (had_n_mode == 1u && sv != nullptr) ? load_fp16_f32(sv[ni]) : 1.0f;
            mb_val[nt] = (had_n_mode <= 1u && mean_bias != nullptr) ? mean_bias[ni] : 0.0f;
            out_col[nt] = row_perm != nullptr ? static_cast<uint32_t>(row_perm[ni]) : ni;
        } else {
            n_idx_arr[nt] = 0u;
            scale_w[nt] = 0.0f;
            sv_val[nt] = 1.0f;
            mb_val[nt] = 0.0f;
            out_col[nt] = 0u;
        }
    }

    auto emit_val = [&](uint32_t m_row, bool m_ok, float sa, uint32_t nt, int32_t acc_val) {
        if (!FULL_N && (ntile + nt >= total_n_tiles)) return;
        float val = m_ok ? (static_cast<float>(acc_val) * sa * scale_w[nt]) : 0.0f;
        if (had_n_mode == 1u) {
            #pragma unroll
            for (int d = 1; d < 16; d <<= 1) {
                const float peer = __shfl_xor(val, d, 16);
                val = (row & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
            }
            val = val * 0.25f * sv_val[nt];
        }
        if (m_ok) {
            if (had_n_mode <= 1u) {
                store_output(output, static_cast<uint64_t>(m_row) * output_row_stride + out_col[nt],
                             val + mb_val[nt], out_bf16);
            } else {
                tmp_accum[static_cast<uint64_t>(m_row) * N + n_idx_arr[nt]] = val;
            }
        }
    };
    auto emit_mt = [&](auto mt_tag) {
        constexpr uint32_t MT_IDX = decltype(mt_tag)::value;
        #pragma clang loop unroll(full)
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m_row = m0 + wm * (kTilesM * 16u) + MT_IDX * 16u + (half << 3u) + i;
            const bool m_ok = FULL_M || (m_row < rows);
            const float sa = m_ok ? scale_a[m_row] : 0.0f;
            emit_val(m_row, m_ok, sa, 0u, acc[MT_IDX][0u][i]);
            emit_val(m_row, m_ok, sa, 1u, acc[MT_IDX][1u][i]);
            emit_val(m_row, m_ok, sa, 2u, acc[MT_IDX][2u][i]);
            emit_val(m_row, m_ok, sa, 3u, acc[MT_IDX][3u][i]);
        }
    };
    emit_mt(std::integral_constant<uint32_t, 0u>{});
    emit_mt(std::integral_constant<uint32_t, 1u>{});
    emit_mt(std::integral_constant<uint32_t, 2u>{});
    emit_mt(std::integral_constant<uint32_t, 3u>{});
}

template <int DMODE, int MT, int NWAVES>
__global__ void __launch_bounds__(NWAVES * 32) srd_wmma_gemm_kernel(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    const uint4* __restrict__ codes,
    const uint4* __restrict__ dense_codes,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    const uint32_t* __restrict__ tp_biased,
    void* __restrict__ output,
    float* __restrict__ tmp_accum,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t dense_tiles,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    constexpr uint32_t kBM = static_cast<uint32_t>(MT) * 16u;
    constexpr uint32_t kStageStride = 40u;
    constexpr uint32_t kThreads = static_cast<uint32_t>(NWAVES) * 32u;

    __shared__ uint32_t s_tp[4096];
    alignas(16) __shared__ uint8_t s_A[2][kBM][kStageStride];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_lane = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t total_n_tiles = N >> 4u;
    const uint32_t n_tile = blockIdx.x * static_cast<uint32_t>(NWAVES) + wave_id;
    const uint32_t m_base = blockIdx.y * kBM;
    const uint32_t k_blocks = K >> 5u;

    const uint32_t block_tile_end =
        min((blockIdx.x + 1u) * static_cast<uint32_t>(NWAVES), total_n_tiles);
    if (block_tile_end > dense_tiles) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(tp_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            stp4[i] = tp4[i];
        }
    }

    const bool load_a_active = tid < (kBM * 2u);
    const uint32_t load_r = tid >> 1u;
    const uint32_t load_c16 = tid & 1u;
    const uint32_t load_m_row = m_base + load_r;
    const bool load_m_valid = load_a_active && (load_m_row < M);
    const int8_t* load_x_row =
        load_m_valid ? (x_q + static_cast<uint64_t>(load_m_row) * K + (load_c16 << 4u)) : nullptr;

    if (load_a_active) {
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
        if (load_m_valid) {
            a0 = *reinterpret_cast<const uint4*>(load_x_row);
        }
        uint2* dst = reinterpret_cast<uint2*>(&s_A[0][load_r][load_c16 << 4u]);
        dst[0] = make_uint2(a0.x, a0.y);
        dst[1] = make_uint2(a0.z, a0.w);
    }
    detail::lds_barrier();

    I8 acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const bool active_wave = n_tile < total_n_tiles;
    const bool is_dense = active_wave && (n_tile < dense_tiles);
    const uint4* dense_tile_ptr =
        is_dense ? (dense_codes + static_cast<uint64_t>(n_tile) * k_blocks * 32u) : nullptr;
    const uint4* rd_tile_ptr =
        (active_wave && !is_dense)
            ? (codes + static_cast<uint64_t>(n_tile - dense_tiles) * k_blocks * 16u)
            : nullptr;

    for (uint32_t kb = 0u; kb < k_blocks; ++kb) {
        const uint32_t cur = kb & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (kb + 1u) < k_blocks;

        uint4 next_a = make_uint4(0u, 0u, 0u, 0u);
        if (has_next && load_m_valid) {
            next_a = *reinterpret_cast<const uint4*>(load_x_row + ((kb + 1u) << 5u));
        }

        if (active_wave) {
            I2 b_lo;
            I2 b_hi;
            if (is_dense) {
                const uint4 d_raw = dense_tile_ptr[static_cast<uint64_t>(kb) * 32u + lane];
                b_lo = I2{static_cast<int32_t>(d_raw.x), static_cast<int32_t>(d_raw.y)};
                b_hi = I2{static_cast<int32_t>(d_raw.z), static_cast<int32_t>(d_raw.w)};
            } else {
                const uint4 w_raw = rd_tile_ptr[static_cast<uint64_t>(kb) * 16u + n_lane];
                uint32_t q0, q1, q2, q3;
                srd_decode_lane<DMODE>(w_raw, s_tp, sub_half, q0, q1, q2, q3);
                b_lo = I2{static_cast<int32_t>(q0), static_cast<int32_t>(q1)};
                b_hi = I2{static_cast<int32_t>(q2), static_cast<int32_t>(q3)};
            }

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t r = static_cast<uint32_t>(mt) * 16u + n_lane;
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&s_A[cur][r][sub_half << 3u]);
                const uint2 a_hi = *reinterpret_cast<const uint2*>(&s_A[cur][r][16u + (sub_half << 3u)]);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, I2{static_cast<int32_t>(a_lo.x), static_cast<int32_t>(a_lo.y)},
                    true, b_lo, acc[mt], false);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, I2{static_cast<int32_t>(a_hi.x), static_cast<int32_t>(a_hi.y)},
                    true, b_hi, acc[mt], false);
            }
        }

        if (has_next) {
            if (load_a_active) {
                uint2* dst = reinterpret_cast<uint2*>(&s_A[nxt][load_r][load_c16 << 4u]);
                dst[0] = make_uint2(next_a.x, next_a.y);
                dst[1] = make_uint2(next_a.z, next_a.w);
            }
            detail::lds_barrier();
        }
    }

    if (!active_wave) return;

    const uint32_t n_idx = n_tile * 16u + n_lane;
    const float scale_w = load_fp16_f32(scales[n_idx]);
    const float sv_val = (had_n_mode == 1u && sv != nullptr) ? load_fp16_f32(sv[n_idx]) : 1.0f;
    const float mb_val = (had_n_mode <= 1u && mean_bias != nullptr) ? mean_bias[n_idx] : 0.0f;
    const uint32_t out_col = row_perm != nullptr ? static_cast<uint32_t>(row_perm[n_idx]) : n_idx;

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m_row = m_base + static_cast<uint32_t>(mt) * 16u + (sub_half << 3u) + i;
            float val = (m_row < M)
                            ? (static_cast<float>(acc[mt][i]) * scale_a[m_row] * scale_w)
                            : 0.0f;
            if (had_n_mode == 1u) {
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    const float peer = __shfl_xor(val, d, 16);
                    val = (n_lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
                }
                val = val * 0.25f * sv_val;
                if (m_row < M) {
                    store_output(output, static_cast<uint64_t>(m_row) * output_row_stride + out_col,
                                 val + mb_val, out_bf16);
                }
            } else if (had_n_mode == 0u) {
                if (m_row < M) {
                    store_output(output, static_cast<uint64_t>(m_row) * output_row_stride + out_col,
                                 val + mb_val, out_bf16);
                }
            } else {
                if (m_row < M) {
                    tmp_accum[static_cast<uint64_t>(m_row) * N + n_idx] = val;
                }
            }
        }
    }
}

template <int DMODE, int MT, int NWAVES>
__global__ void __launch_bounds__(NWAVES * 32) srd_wmma_gemm_splitk_kernel(
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    const uint4* __restrict__ codes,
    const uint4* __restrict__ dense_codes,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    const uint32_t* __restrict__ tp_biased,
    void* __restrict__ output,
    float* __restrict__ tmp_accum,
    int32_t* __restrict__ sk_partials,
    uint32_t* __restrict__ sk_flags,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    uint32_t dense_tiles,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    constexpr uint32_t kBM = static_cast<uint32_t>(MT) * 16u;
    constexpr uint32_t kStageStride = 40u;
    constexpr uint32_t kThreads = static_cast<uint32_t>(NWAVES) * 32u;
    constexpr uint32_t kTileInt32s = static_cast<uint32_t>(MT) * 8u * kThreads;

    __shared__ uint32_t s_tp[4096];
    alignas(16) __shared__ uint8_t s_A[2][kBM][kStageStride];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t n_lane = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t total_n_tiles = N >> 4u;
    const uint32_t n_tile = blockIdx.x * static_cast<uint32_t>(NWAVES) + wave_id;
    const uint32_t m_base = blockIdx.y * kBM;
    const uint32_t k_blocks = K >> 5u;
    const uint32_t sk_id = blockIdx.z;
    const uint32_t sk_cnt = gridDim.z;

    const uint32_t base_kb = k_blocks / sk_cnt;
    const uint32_t extra_kb = k_blocks % sk_cnt;
    const uint32_t kb_begin = sk_id * base_kb + min(sk_id, extra_kb);
    const uint32_t kb_end = kb_begin + base_kb + (sk_id < extra_kb ? 1u : 0u);

    const uint32_t block_tile_end =
        min((blockIdx.x + 1u) * static_cast<uint32_t>(NWAVES), total_n_tiles);
    if (block_tile_end > dense_tiles) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(tp_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += kThreads) {
            stp4[i] = tp4[i];
        }
    }

    const bool load_a_active = tid < (kBM * 2u);
    const uint32_t load_r = tid >> 1u;
    const uint32_t load_c16 = tid & 1u;
    const uint32_t load_m_row = m_base + load_r;
    const bool load_m_valid = load_a_active && (load_m_row < M);
    const int8_t* load_x_row =
        load_m_valid ? (x_q + static_cast<uint64_t>(load_m_row) * K + (load_c16 << 4u)) : nullptr;

    if (load_a_active) {
        uint4 a0 = make_uint4(0u, 0u, 0u, 0u);
        if (load_m_valid && kb_begin < kb_end) {
            a0 = *reinterpret_cast<const uint4*>(load_x_row + (kb_begin << 5u));
        }
        uint2* dst = reinterpret_cast<uint2*>(&s_A[0][load_r][load_c16 << 4u]);
        dst[0] = make_uint2(a0.x, a0.y);
        dst[1] = make_uint2(a0.z, a0.w);
    }
    detail::lds_barrier();

    I8 acc[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc[mt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const bool active_wave = n_tile < total_n_tiles;
    const bool is_dense = active_wave && (n_tile < dense_tiles);
    const uint4* dense_tile_ptr =
        is_dense ? (dense_codes + static_cast<uint64_t>(n_tile) * k_blocks * 32u) : nullptr;
    const uint4* rd_tile_ptr =
        (active_wave && !is_dense)
            ? (codes + static_cast<uint64_t>(n_tile - dense_tiles) * k_blocks * 16u)
            : nullptr;

    for (uint32_t step_i = 0u; step_i < (kb_end - kb_begin); ++step_i) {
        const uint32_t kb = kb_begin + step_i;
        const uint32_t cur = step_i & 1u;
        const uint32_t nxt = cur ^ 1u;
        const bool has_next = (kb + 1u) < kb_end;

        uint4 next_a = make_uint4(0u, 0u, 0u, 0u);
        if (has_next && load_m_valid) {
            next_a = *reinterpret_cast<const uint4*>(load_x_row + ((kb + 1u) << 5u));
        }

        if (active_wave) {
            I2 b_lo;
            I2 b_hi;
            if (is_dense) {
                const uint4 d_raw = dense_tile_ptr[static_cast<uint64_t>(kb) * 32u + lane];
                b_lo = I2{static_cast<int32_t>(d_raw.x), static_cast<int32_t>(d_raw.y)};
                b_hi = I2{static_cast<int32_t>(d_raw.z), static_cast<int32_t>(d_raw.w)};
            } else {
                const uint4 w_raw = rd_tile_ptr[static_cast<uint64_t>(kb) * 16u + n_lane];
                uint32_t q0, q1, q2, q3;
                srd_decode_lane<DMODE>(w_raw, s_tp, sub_half, q0, q1, q2, q3);
                b_lo = I2{static_cast<int32_t>(q0), static_cast<int32_t>(q1)};
                b_hi = I2{static_cast<int32_t>(q2), static_cast<int32_t>(q3)};
            }

            #pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const uint32_t r = static_cast<uint32_t>(mt) * 16u + n_lane;
                const uint2 a_lo = *reinterpret_cast<const uint2*>(&s_A[cur][r][sub_half << 3u]);
                const uint2 a_hi = *reinterpret_cast<const uint2*>(&s_A[cur][r][16u + (sub_half << 3u)]);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, I2{static_cast<int32_t>(a_lo.x), static_cast<int32_t>(a_lo.y)},
                    true, b_lo, acc[mt], false);
                acc[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    true, I2{static_cast<int32_t>(a_hi.x), static_cast<int32_t>(a_hi.y)},
                    true, b_hi, acc[mt], false);
            }
        }

        if (has_next) {
            if (load_a_active) {
                uint2* dst = reinterpret_cast<uint2*>(&s_A[nxt][load_r][load_c16 << 4u]);
                dst[0] = make_uint2(next_a.x, next_a.y);
                dst[1] = make_uint2(next_a.z, next_a.w);
            }
            detail::lds_barrier();
        }
    }

    const uint32_t tile_linear = blockIdx.y * gridDim.x + blockIdx.x;
    if (sk_id > 0u) {
        const uint32_t slot_idx = tile_linear * (sk_cnt - 1u) + (sk_id - 1u);
        int4* const dst4 =
            reinterpret_cast<int4*>(sk_partials + static_cast<uint64_t>(slot_idx) * kTileInt32s);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            dst4[(static_cast<uint32_t>(mt) * 2u + 0u) * kThreads + tid] =
                make_int4(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3]);
            dst4[(static_cast<uint32_t>(mt) * 2u + 1u) * kThreads + tid] =
                make_int4(acc[mt][4], acc[mt][5], acc[mt][6], acc[mt][7]);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(sk_flags + slot_idx, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    for (uint32_t peer = 1u; peer < sk_cnt; ++peer) {
        const uint32_t slot_idx = tile_linear * (sk_cnt - 1u) + (peer - 1u);
        if (tid == 0u) {
            while (__hip_atomic_load(sk_flags + slot_idx, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        __threadfence();
        const int4* const src4 =
            reinterpret_cast<const int4*>(sk_partials + static_cast<uint64_t>(slot_idx) * kTileInt32s);
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const int4 v0 = src4[(static_cast<uint32_t>(mt) * 2u + 0u) * kThreads + tid];
            const int4 v1 = src4[(static_cast<uint32_t>(mt) * 2u + 1u) * kThreads + tid];
            acc[mt][0] += v0.x;
            acc[mt][1] += v0.y;
            acc[mt][2] += v0.z;
            acc[mt][3] += v0.w;
            acc[mt][4] += v1.x;
            acc[mt][5] += v1.y;
            acc[mt][6] += v1.z;
            acc[mt][7] += v1.w;
        }
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(sk_flags + slot_idx, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }

    if (!active_wave) return;

    const uint32_t n_idx = n_tile * 16u + n_lane;
    const float scale_w = load_fp16_f32(scales[n_idx]);
    const float sv_val = (had_n_mode == 1u && sv != nullptr) ? load_fp16_f32(sv[n_idx]) : 1.0f;
    const float mb_val = (had_n_mode <= 1u && mean_bias != nullptr) ? mean_bias[n_idx] : 0.0f;
    const uint32_t out_col = row_perm != nullptr ? static_cast<uint32_t>(row_perm[n_idx]) : n_idx;

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint32_t m_row = m_base + static_cast<uint32_t>(mt) * 16u + (sub_half << 3u) + i;
            float val = (m_row < M)
                            ? (static_cast<float>(acc[mt][i]) * scale_a[m_row] * scale_w)
                            : 0.0f;
            if (had_n_mode == 1u) {
                #pragma unroll
                for (int d = 1; d < 16; d <<= 1) {
                    const float peer = __shfl_xor(val, d, 16);
                    val = (n_lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
                }
                val = val * 0.25f * sv_val;
                if (m_row < M) {
                    store_output(output, static_cast<uint64_t>(m_row) * output_row_stride + out_col,
                                 val + mb_val, out_bf16);
                }
            } else if (had_n_mode == 0u) {
                if (m_row < M) {
                    store_output(output, static_cast<uint64_t>(m_row) * output_row_stride + out_col,
                                 val + mb_val, out_bf16);
                }
            } else {
                if (m_row < M) {
                    tmp_accum[static_cast<uint64_t>(m_row) * N + n_idx] = val;
                }
            }
        }
    }
}

__global__ void srd_output_unrot_perm_kernel(
    const float* __restrict__ tmp_accum,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    void* __restrict__ output,
    uint32_t N,
    uint32_t had_n,
    uint32_t output_row_stride,
    bool out_bf16) {
    __shared__ float s_buf[128];

    const uint32_t block_idx = blockIdx.x;
    const uint32_t m = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t n_idx = block_idx * had_n + tid;

    float val = tmp_accum[static_cast<uint64_t>(m) * N + n_idx];
    const uint32_t lane = tid & 31u;

    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float peer = __shfl_xor(val, d, 32);
        val = (lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
    }

    if (had_n >= 64u) {
        s_buf[tid] = val;
        detail::lds_barrier();
        const float p32 = s_buf[tid ^ 32u];
        val = (tid & 32u) ? (p32 - val) : (val + p32);
        if (had_n == 128u) {
            detail::lds_barrier();
            s_buf[tid] = val;
            detail::lds_barrier();
            const float p64 = s_buf[tid ^ 64u];
            val = (tid & 64u) ? (p64 - val) : (val + p64);
        }
    }

    const float inv_sqrt = (had_n == 32u) ? 0.17677669529663689f
                                          : ((had_n == 64u) ? 0.125f : 0.08838834764831844f);
    val *= inv_sqrt;
    if (sv != nullptr) {
        val *= load_fp16_f32(sv[n_idx]);
    }
    if (mean_bias != nullptr) {
        val += mean_bias[n_idx];
    }
    const uint32_t out_col = row_perm != nullptr ? static_cast<uint32_t>(row_perm[n_idx]) : n_idx;
    store_output(output, static_cast<uint64_t>(m) * output_row_stride + out_col, val, out_bf16);
}

inline SrdInputMode effective_input_mode(const SrdLinearParams& p) {
    if (p.input_mode != SrdInputMode::Direct) return p.input_mode;
    return p.swiglu_up != nullptr ? SrdInputMode::Swiglu : SrdInputMode::Direct;
}

inline bool use_fused_decode_m1(const SrdLinearParams& p) {
    if (p.rows != 1u || p.in_features > kFusedM1LargeKMax || p.skip_input_quant) return false;
    if (p.swiglu_gate_perm != nullptr || p.swiglu_up_perm != nullptr || p.gdn_z_perm != nullptr) return false;
    const SrdInputMode mode = effective_input_mode(p);
    if (mode == SrdInputMode::RmsNorm && p.in_features > kFusedM1SmallKMax) {
        return false;
    }
    return true;
}

inline uint64_t gemmd_ctl_aligned_bytes(uint32_t out_features) {
    const uint64_t raw =
        static_cast<uint64_t>(out_features / kGemmdBN) * 3u * sizeof(uint32_t);
    return (raw + 255ull) & ~255ull;
}

inline bool use_gemmd_prefill(const SrdLinearParams& p) {
    const uint64_t need_wshuf =
        static_cast<uint64_t>(p.out_features) * static_cast<uint64_t>(p.in_features);
    const uint64_t need_ctl =
        static_cast<uint64_t>(p.out_features / kGemmdBN) * 3u * sizeof(uint32_t);
    return p.rows > 128u &&
           (p.had_n <= 16u || p.had_n == 32u) &&
           (p.out_features & (kGemmdBN - 1u)) == 0u &&
           (p.in_features & 127u) == 0u &&
           p.wshuf_scratch != nullptr &&
           p.wshuf_scratch_bytes >= need_wshuf &&
           p.gemmd_ctl_scratch != nullptr &&
           p.gemmd_ctl_scratch_bytes >= need_ctl;
}

inline uint64_t gemmd_out_scratch_offset(const SrdLinearParams& p) {
    const uint64_t ctl_bytes = gemmd_ctl_aligned_bytes(p.out_features);
    return p.gemmd_ctl_reserved_bytes > ctl_bytes ? p.gemmd_ctl_reserved_bytes : ctl_bytes;
}

inline bool use_gemmd_lds_permute(const SrdLinearParams& p) {
    if (p.row_perm == nullptr) return false;
    const uint64_t elem_bytes = (p.output_dtype == SrdOutputDType::BF16) ? 2ull : 4ull;
    const uint64_t row_bytes = static_cast<uint64_t>(p.out_features) * elem_bytes;
    if (row_bytes > 64512ull) return false;
    if ((reinterpret_cast<uintptr_t>(p.gemmd_ctl_scratch) & 15u) != 0u) return false;
    const uint64_t need_bytes =
        gemmd_out_scratch_offset(p) +
        static_cast<uint64_t>(p.rows) * row_bytes;
    return p.gemmd_ctl_scratch != nullptr && p.gemmd_ctl_scratch_bytes >= need_bytes;
}

inline bool use_super64_prefill(const SrdLinearParams& p) {
    const uint64_t need_bytes =
        static_cast<uint64_t>(p.out_features) * static_cast<uint64_t>(p.in_features);
    return p.rows > 128u &&
           (p.in_features & (kSuperK - 1u)) == 0u &&
           p.wshuf_scratch != nullptr &&
           p.wshuf_scratch_bytes >= need_bytes;
}

struct GemmdSplitKPlan {
    uint32_t sk = 1u;
    uint32_t flag_words = 0u;
    uint64_t out_offset = 0u;
    int32_t* sk_partials = nullptr;
};

inline GemmdSplitKPlan choose_gemmd_splitk(
    const SrdLinearParams& p,
    bool lds_perm,
    bool out_bf16) {
    GemmdSplitKPlan plan{};
    plan.out_offset = gemmd_out_scratch_offset(p);
    if (p.gemmd_ctl_scratch == nullptr || (reinterpret_cast<uintptr_t>(p.gemmd_ctl_scratch) & 15u) != 0u) {
        return plan;
    }
    const uint32_t nb = p.out_features / kGemmdBN;
    const uint32_t gm = (p.rows + kGemmdBM - 1u) / kGemmdBM;
    const uint32_t total_tiles = gm * nb;
    const uint32_t nkb = p.in_features >> 7u;
    if (total_tiles == 0u || total_tiles > 48u || nkb < 8u) {
        return plan;
    }
    uint32_t sk = 128u / total_tiles;
    const uint32_t max_by_k = nkb / 4u;
    if (sk > max_by_k) sk = max_by_k;
    if (sk > 16u) sk = 16u;
    const uint32_t ctl_base_words = nb * 3u;
    const uint64_t out_bytes =
        lds_perm ? ((static_cast<uint64_t>(p.rows) * p.out_features * (out_bf16 ? 2ull : 4ull) + 255ull) & ~255ull)
                 : 0ull;
    while (sk >= 2u) {
        const uint32_t flag_words = total_tiles * (sk - 1u);
        const uint64_t ctl_total_bytes =
            ((static_cast<uint64_t>(ctl_base_words + flag_words) * sizeof(uint32_t)) + 255ull) & ~255ull;
        if (!p.skip_input_quant || p.gemmd_ctl_reserved_bytes >= ctl_total_bytes) {
            const uint64_t out_off =
                p.gemmd_ctl_reserved_bytes > ctl_total_bytes ? p.gemmd_ctl_reserved_bytes : ctl_total_bytes;
            const uint64_t partials_off = out_off + out_bytes;
            const uint64_t partials_bytes = static_cast<uint64_t>(flag_words) * 65536ull;
            if (partials_off + partials_bytes <= p.gemmd_ctl_scratch_bytes) {
                plan.sk = sk;
                plan.flag_words = flag_words;
                plan.out_offset = out_off;
                plan.sk_partials = reinterpret_cast<int32_t*>(
                    reinterpret_cast<uint8_t*>(p.gemmd_ctl_scratch) + partials_off);
                return plan;
            }
        }
        --sk;
    }
    return plan;
}

struct WmmaSplitKPlan {
    uint32_t sk = 1u;
    uint32_t flag_words = 0u;
    uint32_t* sk_flags = nullptr;
    int32_t* sk_partials = nullptr;
};

inline WmmaSplitKPlan choose_wmma_splitk(
    const SrdLinearParams& p,
    uint32_t had_n_mode) {
    WmmaSplitKPlan plan{};
    if (p.rows <= 8u || p.rows > 128u || had_n_mode > 1u) {
        return plan;
    }
    if (p.gemmd_ctl_scratch == nullptr || (reinterpret_cast<uintptr_t>(p.gemmd_ctl_scratch) & 15u) != 0u) {
        return plan;
    }
    const uint32_t k_blocks = p.in_features >> 5u;
    if (k_blocks < 32u) {
        return plan;
    }
    uint32_t tiles_x = 0u;
    uint32_t target_ctas = 0u;
    uint64_t tile_bytes = 0u;
    if (p.rows <= 16u) {
        tiles_x = (p.out_features + 63u) >> 6u;
        target_ctas = 224u;
        tile_bytes = 4096ull;
    } else if (p.rows <= 32u) {
        tiles_x = (p.out_features + 63u) >> 6u;
        target_ctas = 192u;
        tile_bytes = 8192ull;
    } else if (p.rows <= 64u) {
        tiles_x = (p.out_features + 127u) >> 7u;
        target_ctas = 192u;
        tile_bytes = 32768ull;
    } else {
        tiles_x = (p.out_features + 127u) >> 7u;
        target_ctas = 128u;
        tile_bytes = 65536ull;
    }
    if (tiles_x == 0u || tiles_x >= target_ctas) {
        return plan;
    }
    uint32_t sk = target_ctas / tiles_x;
    const uint32_t max_by_k = k_blocks / 16u;
    if (sk > max_by_k) sk = max_by_k;
    if (sk > 16u) sk = 16u;
    const uint64_t max_flag_bytes =
        p.skip_input_quant
            ? (p.gemmd_ctl_reserved_bytes < 1024ull ? p.gemmd_ctl_reserved_bytes : 1024ull)
            : (p.gemmd_ctl_scratch_bytes < 1024ull ? p.gemmd_ctl_scratch_bytes : 1024ull);
    const bool wshuf_aligned =
        p.wshuf_scratch != nullptr && (reinterpret_cast<uintptr_t>(p.wshuf_scratch) & 15u) == 0u;
    while (sk >= 2u) {
        const uint32_t flag_words = tiles_x * (sk - 1u);
        const uint64_t flag_raw_bytes = static_cast<uint64_t>(flag_words) * sizeof(uint32_t);
        if (flag_raw_bytes <= max_flag_bytes) {
            const uint64_t flag_aligned = (flag_raw_bytes + 255ull) & ~255ull;
            const uint64_t partials_bytes = static_cast<uint64_t>(flag_words) * tile_bytes;
            if (wshuf_aligned && p.wshuf_scratch_bytes >= partials_bytes) {
                plan.sk = sk;
                plan.flag_words = flag_words;
                plan.sk_flags = p.gemmd_ctl_scratch;
                plan.sk_partials = reinterpret_cast<int32_t*>(p.wshuf_scratch);
                return plan;
            }
            const uint64_t partials_off =
                p.gemmd_ctl_reserved_bytes > flag_aligned ? p.gemmd_ctl_reserved_bytes : flag_aligned;
            if (partials_off + partials_bytes <= p.gemmd_ctl_scratch_bytes) {
                plan.sk = sk;
                plan.flag_words = flag_words;
                plan.sk_flags = p.gemmd_ctl_scratch;
                plan.sk_partials = reinterpret_cast<int32_t*>(
                    reinterpret_cast<uint8_t*>(p.gemmd_ctl_scratch) + partials_off);
                return plan;
            }
        }
        --sk;
    }
    return plan;
}

inline uint32_t super64_launch_parts(uint32_t row_blocks, uint32_t n_blocks, uint32_t k) {
    const float ms = static_cast<float>(row_blocks) * static_cast<float>(n_blocks) *
                     static_cast<float>(k) * kSuperMsPerCtaK;
    uint32_t parts = static_cast<uint32_t>(ms / kSuperMaxLaunchMs) + 1u;
    if (parts > n_blocks) parts = n_blocks;
    return parts == 0u ? 1u : parts;
}

template <int DMODE>
void dispatch_fused_decode_m1(
    const SrdLinearParams& p,
    uint32_t dense_tiles,
    uint32_t had_n_mode,
    bool out_bf16,
    hipStream_t stream) {
    const uint32_t total_n_tiles = p.out_features >> 4u;
    const auto* aux_u16 = static_cast<const uint16_t*>(p.swiglu_up);
    const auto* codes = static_cast<const uint4*>(p.codes);
    const auto* dense = static_cast<const uint4*>(p.dense_codes);
    const auto* tp = reinterpret_cast<const uint32_t*>(p.tp_biased);
    const SrdInputMode mode = effective_input_mode(p);

    auto* res_u16 = static_cast<uint16_t*>(p.residual_output);
    auto* norm_u16 = static_cast<uint16_t*>(p.norm_output);
    const auto* res_add_u16 = static_cast<const uint16_t*>(p.residual_add_input);
    if (p.in_features <= kFusedM1SmallKMax) {
        const uint32_t grid_x = total_n_tiles < 128u ? total_n_tiles : 128u;
        const dim3 grid(grid_x, 1u, 1u);
        const dim3 block(512u, 1u, 1u);
        if (mode == SrdInputMode::Swiglu) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 3, 1>),
                               grid, block, 0, stream,
                               p.input, aux_u16, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16,
                               p.swiglu_bf16_intermediate);
        } else if (mode == SrdInputMode::AttnGate) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 3, 2>),
                               grid, block, 0, stream,
                               p.input, aux_u16, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16, false);
        } else if (mode == SrdInputMode::GdnNormGate) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 3, 3>),
                               grid, block, 0, stream,
                               p.input, aux_u16, p.gdn_norm_weight, p.gdn_norm_eps, nullptr, nullptr, p.su, p.act_mu, codes,
                               dense, p.scales, p.sv, p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch,
                               p.out_features, p.in_features, dense_tiles, p.had_k, had_n_mode,
                               out_bf16, p.swiglu_bf16_intermediate);
        } else if (mode == SrdInputMode::RmsNorm) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 3, 4>),
                               grid, block, 0, stream,
                               p.input, aux_u16, p.gdn_norm_weight, p.gdn_norm_eps, res_u16, norm_u16, p.su, p.act_mu, codes,
                               dense, p.scales, p.sv, p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch,
                               p.out_features, p.in_features, dense_tiles, p.had_k, had_n_mode,
                               out_bf16, false);
        } else {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 3, 0>),
                               grid, block, 0, stream,
                               p.input, nullptr, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16, false);
        }
    } else if (p.in_features <= kFusedM1MidKMax) {
        const uint32_t grid_x = total_n_tiles < 128u ? total_n_tiles : 128u;
        const dim3 grid(grid_x, 1u, 1u);
        const dim3 block(512u, 1u, 1u);
        if (mode == SrdInputMode::Swiglu) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 9, 1>),
                               grid, block, 0, stream,
                               p.input, aux_u16, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16,
                               p.swiglu_bf16_intermediate);
        } else if (mode == SrdInputMode::AttnGate) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 9, 2>),
                               grid, block, 0, stream,
                               p.input, aux_u16, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16, false);
        } else if (mode == SrdInputMode::GdnNormGate) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 9, 3>),
                               grid, block, 0, stream,
                               p.input, aux_u16, p.gdn_norm_weight, p.gdn_norm_eps, nullptr, nullptr, p.su, p.act_mu, codes,
                               dense, p.scales, p.sv, p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch,
                               p.out_features, p.in_features, dense_tiles, p.had_k, had_n_mode,
                               out_bf16, p.swiglu_bf16_intermediate);
        } else {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 16, 9, 0>),
                               grid, block, 0, stream,
                               p.input, nullptr, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16, false);
        }
    } else {
        const uint32_t grid_x = total_n_tiles < 64u ? total_n_tiles : 64u;
        const dim3 grid(grid_x, 1u, 1u);
        const dim3 block(1024u, 1u, 1u);
        if (mode == SrdInputMode::Swiglu) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 32, 8, 1>),
                               grid, block, 0, stream,
                               p.input, aux_u16, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16,
                               p.swiglu_bf16_intermediate);
        } else if (mode == SrdInputMode::AttnGate) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 32, 8, 2>),
                               grid, block, 0, stream,
                               p.input, aux_u16, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16, false);
        } else if (mode == SrdInputMode::GdnNormGate) {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 32, 8, 3>),
                               grid, block, 0, stream,
                               p.input, aux_u16, p.gdn_norm_weight, p.gdn_norm_eps, nullptr, nullptr, p.su, p.act_mu, codes,
                               dense, p.scales, p.sv, p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch,
                               p.out_features, p.in_features, dense_tiles, p.had_k, had_n_mode,
                               out_bf16, p.swiglu_bf16_intermediate);
        } else {
            hipLaunchKernelGGL((srd_fused_decode_m1_kernel<DMODE, 32, 8, 0>),
                               grid, block, 0, stream,
                               p.input, nullptr, nullptr, 0.0f, nullptr, nullptr, p.su, p.act_mu, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, res_add_u16, p.output, p.tmp_accum_scratch, p.out_features,
                               p.in_features, dense_tiles, p.had_k, had_n_mode, out_bf16, false);
        }
    }
}

template <int IN_MODE>
void dispatch_input_rotate_quant(
    const SrdLinearParams& params,
    uint32_t* ctl_ptr,
    uint32_t ctl_words,
    hipStream_t stream) {
    const auto* aux_u16 = static_cast<const uint16_t*>(params.swiglu_up);
    const dim3 s1_grid(params.rows, 1u, 1u);
    if (params.two_pass_h128) {
        const uint32_t B = params.in_features >> 7u;
        const bool pad128 = (static_cast<uint64_t>(B) * 130ull * sizeof(uint16_t)) <= 64512ull;
        const size_t lds_bytes = pad128
            ? (static_cast<size_t>(B) * 130u * sizeof(uint16_t))
            : (static_cast<size_t>(params.in_features) * sizeof(uint16_t));
        const bool has_sw_perm =
            (IN_MODE == 1) && (params.swiglu_gate_perm != nullptr || params.swiglu_up_perm != nullptr);
        auto launch_2p = [&](auto thr_tag, auto it_tag, auto pad_tag, auto perm_tag) {
            constexpr int kThr = decltype(thr_tag)::value;
            constexpr int kIt = decltype(it_tag)::value;
            constexpr bool kPad = decltype(pad_tag)::value;
            constexpr bool kPerm = decltype(perm_tag)::value;
            hipLaunchKernelGGL((srd_input_rotate_quant_2pass_kernel<kThr, kIt, kPad, IN_MODE, kPerm>),
                               s1_grid, dim3(static_cast<uint32_t>(kThr), 1u, 1u), lds_bytes, stream,
                               params.input, aux_u16, params.swiglu_gate_perm, params.swiglu_up_perm,
                               params.gdn_norm_weight, params.gdn_norm_eps,
                               params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                               ctl_ptr, ctl_words, params.in_features,
                               params.input_row_stride, params.swiglu_up_row_stride,
                               params.swiglu_bf16_intermediate);
        };
        auto launch_2p_tier = [&](auto perm_tag) {
            if (B <= 32u) {
                if (params.rows <= 4u) {
                    launch_2p(std::integral_constant<int, 1024>{}, std::integral_constant<int, 1>{}, std::true_type{}, perm_tag);
                } else {
                    launch_2p(std::integral_constant<int, 512>{}, std::integral_constant<int, 2>{}, std::true_type{}, perm_tag);
                }
            } else if (B <= 64u) {
                launch_2p(std::integral_constant<int, 1024>{}, std::integral_constant<int, 2>{}, std::true_type{}, perm_tag);
            } else if (B <= 160u) {
                launch_2p(std::integral_constant<int, 1024>{}, std::integral_constant<int, 5>{}, std::true_type{}, perm_tag);
            } else if (pad128) {
                launch_2p(std::integral_constant<int, 1024>{}, std::integral_constant<int, 8>{}, std::true_type{}, perm_tag);
            } else {
                launch_2p(std::integral_constant<int, 1024>{}, std::integral_constant<int, 8>{}, std::false_type{}, perm_tag);
            }
        };
        if (has_sw_perm) {
            launch_2p_tier(std::true_type{});
        } else {
            launch_2p_tier(std::false_type{});
        }
        return;
    }
    if (params.in_features <= 6144u) {
        hipLaunchKernelGGL((srd_input_rotate_quant_kernel<512, 3, IN_MODE>),
                           s1_grid, dim3(512u, 1u, 1u), 0, stream,
                           params.input, aux_u16, params.gdn_norm_weight, params.gdn_norm_eps,
                           params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                           ctl_ptr, ctl_words, params.in_features, params.had_k,
                           params.input_row_stride, params.swiglu_up_row_stride,
                           params.swiglu_bf16_intermediate);
    } else if (params.in_features <= 20480u) {
        hipLaunchKernelGGL((srd_input_rotate_quant_kernel<1024, 5, IN_MODE>),
                           s1_grid, dim3(1024u, 1u, 1u), 0, stream,
                           params.input, aux_u16, params.gdn_norm_weight, params.gdn_norm_eps,
                           params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                           ctl_ptr, ctl_words, params.in_features, params.had_k,
                           params.input_row_stride, params.swiglu_up_row_stride,
                           params.swiglu_bf16_intermediate);
    } else {
        hipLaunchKernelGGL((srd_input_rotate_quant_kernel<512, 0, IN_MODE>),
                           s1_grid, dim3(512u, 1u, 1u), 0, stream,
                           params.input, aux_u16, params.gdn_norm_weight, params.gdn_norm_eps,
                           params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                           ctl_ptr, ctl_words, params.in_features, params.had_k,
                           params.input_row_stride, params.swiglu_up_row_stride,
                           params.swiglu_bf16_intermediate);
    }
}

template <int DMODE, int NWAVES>
void dispatch_decode_m(
    const SrdLinearParams& p,
    uint32_t dense_tiles,
    uint32_t had_n_mode,
    bool out_bf16,
    hipStream_t stream) {
    const uint32_t total_n_tiles = p.out_features >> 4u;
    const uint32_t max_ctas = (p.rows <= 4u) ? 192u : 128u;
    const dim3 grid(total_n_tiles < max_ctas ? total_n_tiles : max_ctas, 1u, 1u);
    const dim3 block(NWAVES * 32u, 1u, 1u);
    const auto* codes = static_cast<const uint4*>(p.codes);
    const auto* dense = static_cast<const uint4*>(p.dense_codes);
    const auto* tp = reinterpret_cast<const uint32_t*>(p.tp_biased);

    if (p.rows == 1u) {
        hipLaunchKernelGGL((srd_decode_gemv_kernel<DMODE, NWAVES, 1>), grid, block, 0, stream,
                           p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                           p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch, p.rows, p.out_features,
                           p.in_features, dense_tiles, p.output_row_stride, had_n_mode, out_bf16);
    } else if (p.rows <= 2u) {
        hipLaunchKernelGGL((srd_decode_gemv_kernel<DMODE, NWAVES, 2>), grid, block, 0, stream,
                           p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                           p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch, p.rows, p.out_features,
                           p.in_features, dense_tiles, p.output_row_stride, had_n_mode, out_bf16);
    } else if (p.rows <= 4u) {
        hipLaunchKernelGGL((srd_decode_gemv_kernel<DMODE, NWAVES, 4>), grid, block, 0, stream,
                           p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                           p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch, p.rows, p.out_features,
                           p.in_features, dense_tiles, p.output_row_stride, had_n_mode, out_bf16);
    } else {
        hipLaunchKernelGGL((srd_decode_gemv_kernel<DMODE, NWAVES, 8>), grid, block, 0, stream,
                           p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                           p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch, p.rows, p.out_features,
                           p.in_features, dense_tiles, p.output_row_stride, had_n_mode, out_bf16);
    }
}

template <int DMODE>
hipError_t dispatch_gemmd_prefill(
    const SrdLinearParams& p,
    uint32_t dense_tiles,
    uint32_t had_n_mode,
    bool out_bf16,
    const GemmdSplitKPlan& sk_plan,
    hipStream_t stream) {
    const uint32_t nb = p.out_features / kGemmdBN;
    const uint32_t gm = (p.rows + kGemmdBM - 1u) / kGemmdBM;
    const auto* codes = static_cast<const uint4*>(p.codes);
    const auto* dense = static_cast<const uint4*>(p.dense_codes);
    const auto* tp = reinterpret_cast<const uint32_t*>(p.tp_biased);
    const bool lds_perm = use_gemmd_lds_permute(p);
    void* gemmd_out = p.output;
    uint32_t gemmd_out_stride = p.output_row_stride;
    const int32_t* gemmd_perm = p.row_perm;
    if (lds_perm) {
        gemmd_out = reinterpret_cast<uint8_t*>(p.gemmd_ctl_scratch) +
                    sk_plan.out_offset;
        gemmd_out_stride = p.out_features;
        gemmd_perm = nullptr;
    }
    if (sk_plan.sk >= 2u) {
        uint32_t* const sk_flags = p.gemmd_ctl_scratch + nb * 3u;
        hipLaunchKernelGGL((srd_prefill_gemmd_splitk_kernel<DMODE, 8, 16u>),
                           dim3(gm, nb, sk_plan.sk), dim3(256u, 1u, 1u), 0, stream,
                           reinterpret_cast<const uint8_t*>(p.x_q_scratch),
                           p.scale_a_scratch, codes, dense, tp, p.wshuf_scratch,
                           p.scales, p.sv, p.mean_bias, gemmd_perm, gemmd_out, p.gemmd_ctl_scratch,
                           sk_plan.sk_partials, sk_flags,
                           p.rows, p.out_features, p.in_features, 0u, dense_tiles,
                           gemmd_out_stride, had_n_mode, out_bf16);
    } else {
        hipLaunchKernelGGL((srd_prefill_gemmd_kernel<DMODE, 8, 16u>),
                           dim3(gm, nb, 1u), dim3(256u, 1u, 1u), 0, stream,
                           reinterpret_cast<const uint8_t*>(p.x_q_scratch),
                           p.scale_a_scratch, codes, dense, tp, p.wshuf_scratch,
                           p.scales, p.sv, p.mean_bias, gemmd_perm, gemmd_out, p.gemmd_ctl_scratch,
                           p.rows, p.out_features, p.in_features, 0u, dense_tiles,
                           gemmd_out_stride, had_n_mode, out_bf16);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess || !lds_perm) return err;
    const size_t lds_bytes =
        static_cast<size_t>(p.out_features) * (out_bf16 ? sizeof(uint16_t) : sizeof(float));
    if (out_bf16) {
        hipLaunchKernelGGL(srd_row_lds_permute_bf16_kernel,
                           dim3(p.rows, 1u, 1u), dim3(512u, 1u, 1u), lds_bytes, stream,
                           static_cast<const uint16_t*>(gemmd_out), p.row_perm,
                           static_cast<uint16_t*>(p.output), p.out_features,
                           p.output_row_stride);
    } else {
        hipLaunchKernelGGL(srd_row_lds_permute_f32_kernel,
                           dim3(p.rows, 1u, 1u), dim3(512u, 1u, 1u), lds_bytes, stream,
                           static_cast<const float*>(gemmd_out), p.row_perm,
                           static_cast<float*>(p.output), p.out_features,
                           p.output_row_stride);
    }
    return hipGetLastError();
}

template <int DMODE>
hipError_t dispatch_super64_prefill(
    const SrdLinearParams& p,
    uint32_t dense_tiles,
    uint32_t had_n_mode,
    bool out_bf16,
    hipStream_t stream) {
    const uint32_t total_n_tiles = p.out_features >> 4u;
    const uint32_t ksuper = p.in_features / kSuperK;
    const auto* codes = static_cast<const uint4*>(p.codes);
    const auto* dense = static_cast<const uint4*>(p.dense_codes);
    const auto* tp = reinterpret_cast<const uint32_t*>(p.tp_biased);

    const uint32_t recon_grid_x = total_n_tiles < 256u ? total_n_tiles : 256u;
    hipLaunchKernelGGL((srd_recon_super64_kernel<DMODE>), dim3(recon_grid_x, 1u, 1u),
                       dim3(256u, 1u, 1u), 0, stream,
                       codes, dense, tp, p.wshuf_scratch, total_n_tiles, ksuper, dense_tiles);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const uint32_t n_blocks = (total_n_tiles + 15u) >> 4u;
    const bool full_n = (total_n_tiles & 15u) == 0u;
    const uint32_t full_m_blocks = p.rows / kBlockM;
    const uint32_t tail_rows = p.rows % kBlockM;

    if (full_m_blocks != 0u) {
        const uint32_t parts = super64_launch_parts(full_m_blocks, n_blocks, p.in_features);
        const uint32_t nb_part = (n_blocks + parts - 1u) / parts;
        for (uint32_t b0 = 0u; b0 < n_blocks; b0 += nb_part) {
            const uint32_t nb_cur = (n_blocks - b0) < nb_part ? (n_blocks - b0) : nb_part;
            const dim3 grid(full_m_blocks, nb_cur, 1u);
            if (full_n) {
                hipLaunchKernelGGL((srd_prefill_super64_kernel<true, true>),
                                   grid, dim3(kSuperThreads, 1u, 1u), 0, stream,
                                   p.x_q_scratch, p.scale_a_scratch, p.wshuf_scratch,
                                   p.scales, p.sv, p.mean_bias, p.row_perm, p.output, p.tmp_accum_scratch,
                                   p.rows, p.out_features, b0 * 16u, p.in_features,
                                   p.output_row_stride, had_n_mode, out_bf16);
            } else {
                hipLaunchKernelGGL((srd_prefill_super64_kernel<true, false>),
                                   grid, dim3(kSuperThreads, 1u, 1u), 0, stream,
                                   p.x_q_scratch, p.scale_a_scratch, p.wshuf_scratch,
                                   p.scales, p.sv, p.mean_bias, p.row_perm, p.output, p.tmp_accum_scratch,
                                   p.rows, p.out_features, b0 * 16u, p.in_features,
                                   p.output_row_stride, had_n_mode, out_bf16);
            }
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
    }

    if (tail_rows != 0u) {
        const uint64_t base_row = static_cast<uint64_t>(full_m_blocks) * kBlockM;
        const uint64_t out_elem_bytes = out_bf16 ? 2u : 4u;
        const int8_t* tail_xq = p.x_q_scratch + base_row * p.in_features;
        const float* tail_sa = p.scale_a_scratch + base_row;
        void* tail_out =
            static_cast<uint8_t*>(p.output) + base_row * p.output_row_stride * out_elem_bytes;
        float* tail_tmp =
            p.tmp_accum_scratch != nullptr ? (p.tmp_accum_scratch + base_row * p.out_features) : nullptr;
        const dim3 grid(1u, n_blocks, 1u);
        if (full_n) {
            hipLaunchKernelGGL((srd_prefill_super64_kernel<false, true>),
                               grid, dim3(kSuperThreads, 1u, 1u), 0, stream,
                               tail_xq, tail_sa, p.wshuf_scratch,
                               p.scales, p.sv, p.mean_bias, p.row_perm, tail_out, tail_tmp,
                               tail_rows, p.out_features, 0u, p.in_features,
                               p.output_row_stride, had_n_mode, out_bf16);
        } else {
            hipLaunchKernelGGL((srd_prefill_super64_kernel<false, false>),
                               grid, dim3(kSuperThreads, 1u, 1u), 0, stream,
                               tail_xq, tail_sa, p.wshuf_scratch,
                               p.scales, p.sv, p.mean_bias, p.row_perm, tail_out, tail_tmp,
                               tail_rows, p.out_features, 0u, p.in_features,
                               p.output_row_stride, had_n_mode, out_bf16);
        }
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    return hipSuccess;
}

template <int DMODE>
void dispatch_wmma_m(
    const SrdLinearParams& p,
    uint32_t dense_tiles,
    uint32_t had_n_mode,
    bool out_bf16,
    const WmmaSplitKPlan& sk_plan,
    hipStream_t stream) {
    const auto* codes = static_cast<const uint4*>(p.codes);
    const auto* dense = static_cast<const uint4*>(p.dense_codes);
    const auto* tp = reinterpret_cast<const uint32_t*>(p.tp_biased);

    if (p.rows <= 16u) {
        const dim3 grid((p.out_features + 63u) >> 6u, (p.rows + 15u) >> 4u, sk_plan.sk);
        const dim3 block(128u, 1u, 1u);
        if (sk_plan.sk >= 2u) {
            hipLaunchKernelGGL((srd_wmma_gemm_splitk_kernel<DMODE, 1, 4>), grid, block, 0, stream,
                               p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch,
                               sk_plan.sk_partials, sk_plan.sk_flags,
                               p.rows, p.out_features, p.in_features, dense_tiles,
                               p.output_row_stride, had_n_mode, out_bf16);
        } else {
            hipLaunchKernelGGL((srd_wmma_gemm_kernel<DMODE, 1, 4>), grid, block, 0, stream,
                               p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch, p.rows, p.out_features,
                               p.in_features, dense_tiles, p.output_row_stride, had_n_mode, out_bf16);
        }
    } else if (p.rows <= 32u) {
        const dim3 grid((p.out_features + 63u) >> 6u, (p.rows + 31u) >> 5u, sk_plan.sk);
        const dim3 block(128u, 1u, 1u);
        if (sk_plan.sk >= 2u) {
            hipLaunchKernelGGL((srd_wmma_gemm_splitk_kernel<DMODE, 2, 4>), grid, block, 0, stream,
                               p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch,
                               sk_plan.sk_partials, sk_plan.sk_flags,
                               p.rows, p.out_features, p.in_features, dense_tiles,
                               p.output_row_stride, had_n_mode, out_bf16);
        } else {
            hipLaunchKernelGGL((srd_wmma_gemm_kernel<DMODE, 2, 4>), grid, block, 0, stream,
                               p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch, p.rows, p.out_features,
                               p.in_features, dense_tiles, p.output_row_stride, had_n_mode, out_bf16);
        }
    } else if (p.rows <= 64u) {
        const dim3 grid((p.out_features + 127u) >> 7u, (p.rows + 63u) >> 6u, sk_plan.sk);
        const dim3 block(256u, 1u, 1u);
        if (sk_plan.sk >= 2u) {
            hipLaunchKernelGGL((srd_wmma_gemm_splitk_kernel<DMODE, 4, 8>), grid, block, 0, stream,
                               p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch,
                               sk_plan.sk_partials, sk_plan.sk_flags,
                               p.rows, p.out_features, p.in_features, dense_tiles,
                               p.output_row_stride, had_n_mode, out_bf16);
        } else {
            hipLaunchKernelGGL((srd_wmma_gemm_kernel<DMODE, 4, 8>), grid, block, 0, stream,
                               p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch, p.rows, p.out_features,
                               p.in_features, dense_tiles, p.output_row_stride, had_n_mode, out_bf16);
        }
    } else {
        const dim3 grid((p.out_features + 127u) >> 7u, (p.rows + 127u) >> 7u, sk_plan.sk);
        const dim3 block(256u, 1u, 1u);
        if (sk_plan.sk >= 2u) {
            hipLaunchKernelGGL((srd_wmma_gemm_splitk_kernel<DMODE, 8, 8>), grid, block, 0, stream,
                               p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch,
                               sk_plan.sk_partials, sk_plan.sk_flags,
                               p.rows, p.out_features, p.in_features, dense_tiles,
                               p.output_row_stride, had_n_mode, out_bf16);
        } else {
            hipLaunchKernelGGL((srd_wmma_gemm_kernel<DMODE, 8, 8>), grid, block, 0, stream,
                               p.x_q_scratch, p.scale_a_scratch, codes, dense, p.scales, p.sv,
                               p.mean_bias, p.row_perm, tp, p.output, p.tmp_accum_scratch, p.rows, p.out_features,
                               p.in_features, dense_tiles, p.output_row_stride, had_n_mode, out_bf16);
        }
    }
}

}

constexpr uint32_t kSrdtV3KSalt0 = 0x85EBCDu;
constexpr uint32_t kSrdtV3KSalt1 = 0x0BD79Au;
constexpr uint32_t kSrdtV3KSalt2 = 0x91C367u;
constexpr uint32_t kSrdtV3KSalt3 = 0x17AF34u;
constexpr uint32_t kSrdtV3KSalt4 = 0x9D9B01u;
constexpr uint32_t kSrdtV3KSalt5 = 0x2386CEu;
constexpr uint32_t kSrdtV3KSalt6 = 0xA9729Bu;
constexpr uint32_t kSrdtV3KSalt7 = 0x2F5E68u;

__device__ __forceinline__ uint32_t srdt_v3_dither6x4(
    uint32_t st_raw, uint32_t lane_salt, uint32_t k_salt) {
    const uint32_t u = st_raw ^ lane_salt ^ k_salt;
    uint32_t h = __umul24(u, 0x9E3779u);
    h = __umul24(h ^ (h >> 16u), 0x85EBCDu);
    return h & 0x3F3F3F3Fu;
}

__device__ __forceinline__ int32_t srdt_v3_permlanex16_swap(int32_t v) {
    const uint32_t u = static_cast<uint32_t>(v);
    return static_cast<int32_t>(
        __builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xFEDCBA98u, false, false));
}

template <bool SIGNED_OUT>
__device__ __forceinline__ void srdt_v3_decode_row_3b(
    uint32_t lo, uint2 pv, uint32_t lane, uint32_t lane_salt,
    const uint32_t* __restrict__ s_tp4, int32_t out_q[8]) {
    uint32_t hi = __shfl_up(lo, 1, 32);
    if (lane == 0u) hi = 0u;

    const uint32_t st0 = __builtin_amdgcn_alignbit(hi, lo, 28) & 0xFFFFu;
    const uint32_t st1 = __builtin_amdgcn_alignbit(hi, lo, 24) & 0xFFFFu;
    const uint32_t st2 = __builtin_amdgcn_alignbit(hi, lo, 20) & 0xFFFFu;
    const uint32_t st3 = lo >> 16u;
    const uint32_t st4 = __builtin_amdgcn_ubfe(lo, 12, 16);
    const uint32_t st5 = __builtin_amdgcn_ubfe(lo, 8, 16);
    const uint32_t st6 = __builtin_amdgcn_ubfe(lo, 4, 16);
    const uint32_t st7 = lo & 0xFFFFu;

    uint32_t w0 = s_tp4[pv.x & 0xFFu] + srdt_v3_dither6x4(st0, lane_salt, kSrdtV3KSalt0);
    uint32_t w1 = s_tp4[(pv.x >> 8u) & 0xFFu] + srdt_v3_dither6x4(st1, lane_salt, kSrdtV3KSalt1);
    uint32_t w2 = s_tp4[(pv.x >> 16u) & 0xFFu] + srdt_v3_dither6x4(st2, lane_salt, kSrdtV3KSalt2);
    uint32_t w3 = s_tp4[pv.x >> 24u] + srdt_v3_dither6x4(st3, lane_salt, kSrdtV3KSalt3);
    uint32_t w4 = s_tp4[pv.y & 0xFFu] + srdt_v3_dither6x4(st4, lane_salt, kSrdtV3KSalt4);
    uint32_t w5 = s_tp4[(pv.y >> 8u) & 0xFFu] + srdt_v3_dither6x4(st5, lane_salt, kSrdtV3KSalt5);
    uint32_t w6 = s_tp4[(pv.y >> 16u) & 0xFFu] + srdt_v3_dither6x4(st6, lane_salt, kSrdtV3KSalt6);
    uint32_t w7 = s_tp4[pv.y >> 24u] + srdt_v3_dither6x4(st7, lane_salt, kSrdtV3KSalt7);

    if constexpr (SIGNED_OUT) {
        w0 ^= 0x80808080u; w1 ^= 0x80808080u; w2 ^= 0x80808080u; w3 ^= 0x80808080u;
        w4 ^= 0x80808080u; w5 ^= 0x80808080u; w6 ^= 0x80808080u; w7 ^= 0x80808080u;
    }
    out_q[0] = static_cast<int32_t>(w0); out_q[1] = static_cast<int32_t>(w1);
    out_q[2] = static_cast<int32_t>(w2); out_q[3] = static_cast<int32_t>(w3);
    out_q[4] = static_cast<int32_t>(w4); out_q[5] = static_cast<int32_t>(w5);
    out_q[6] = static_cast<int32_t>(w6); out_q[7] = static_cast<int32_t>(w7);
}

template <bool SIGNED_OUT>
__device__ __forceinline__ void srdt_v3_decode_row_4b(
    uint4 pkt, uint32_t lane, uint32_t lane_salt,
    const uint32_t* __restrict__ s_tp4, int32_t out_q[8]) {
    const uint32_t lo = pkt.x;
    const uint32_t m0 = pkt.y;
    const uint32_t m1 = pkt.z;
    const uint32_t m2 = pkt.w;
    uint32_t hi = __shfl_up(lo, 1, 32);
    if (lane == 0u) hi = 0u;

    const uint32_t st0 = __builtin_amdgcn_alignbit(hi, lo, 28) & 0xFFFFu;
    const uint32_t st1 = __builtin_amdgcn_alignbit(hi, lo, 24) & 0xFFFFu;
    const uint32_t st2 = __builtin_amdgcn_alignbit(hi, lo, 20) & 0xFFFFu;
    const uint32_t st3 = lo >> 16u;
    const uint32_t st4 = __builtin_amdgcn_ubfe(lo, 12, 16);
    const uint32_t st5 = __builtin_amdgcn_ubfe(lo, 8, 16);
    const uint32_t st6 = __builtin_amdgcn_ubfe(lo, 4, 16);
    const uint32_t st7 = lo & 0xFFFFu;

    const uint32_t p0 = m0 & 0xFFFu;
    const uint32_t p1 = (m0 >> 12u) & 0xFFFu;
    const uint32_t p2 = __builtin_amdgcn_alignbit(m1, m0, 24) & 0xFFFu;
    const uint32_t p3 = (m1 >> 4u) & 0xFFFu;
    const uint32_t p4 = (m1 >> 16u) & 0xFFFu;
    const uint32_t p5 = __builtin_amdgcn_alignbit(m2, m1, 28) & 0xFFFu;
    const uint32_t p6 = (m2 >> 8u) & 0xFFFu;
    const uint32_t p7 = m2 >> 20u;

    uint32_t w0 = s_tp4[p0] + srdt_v3_dither6x4(st0, lane_salt, kSrdtV3KSalt0);
    uint32_t w1 = s_tp4[p1] + srdt_v3_dither6x4(st1, lane_salt, kSrdtV3KSalt1);
    uint32_t w2 = s_tp4[p2] + srdt_v3_dither6x4(st2, lane_salt, kSrdtV3KSalt2);
    uint32_t w3 = s_tp4[p3] + srdt_v3_dither6x4(st3, lane_salt, kSrdtV3KSalt3);
    uint32_t w4 = s_tp4[p4] + srdt_v3_dither6x4(st4, lane_salt, kSrdtV3KSalt4);
    uint32_t w5 = s_tp4[p5] + srdt_v3_dither6x4(st5, lane_salt, kSrdtV3KSalt5);
    uint32_t w6 = s_tp4[p6] + srdt_v3_dither6x4(st6, lane_salt, kSrdtV3KSalt6);
    uint32_t w7 = s_tp4[p7] + srdt_v3_dither6x4(st7, lane_salt, kSrdtV3KSalt7);

    if constexpr (SIGNED_OUT) {
        w0 ^= 0x80808080u; w1 ^= 0x80808080u; w2 ^= 0x80808080u; w3 ^= 0x80808080u;
        w4 ^= 0x80808080u; w5 ^= 0x80808080u; w6 ^= 0x80808080u; w7 ^= 0x80808080u;
    }
    out_q[0] = static_cast<int32_t>(w0); out_q[1] = static_cast<int32_t>(w1);
    out_q[2] = static_cast<int32_t>(w2); out_q[3] = static_cast<int32_t>(w3);
    out_q[4] = static_cast<int32_t>(w4); out_q[5] = static_cast<int32_t>(w5);
    out_q[6] = static_cast<int32_t>(w6); out_q[7] = static_cast<int32_t>(w7);
}

template <bool SIGNED_OUT>
__device__ __forceinline__ void srdt_v3_decode_row_5b(
    uint2 st2, uint32_t m0, uint2 m12, uint32_t lane, uint32_t lane_salt,
    const uint32_t* __restrict__ s_tp4, int32_t out_q[8]) {
    const uint32_t m1 = m12.x;
    const uint32_t m2 = m12.y;
    uint32_t hi = __shfl_up(st2.y, 1, 32);
    if (lane == 0u) hi = 0u;

    const uint32_t st0 = __builtin_amdgcn_alignbyte(hi, st2.x, 3);
    const uint32_t st1 = __builtin_amdgcn_alignbyte(hi, st2.x, 2);
    const uint32_t st2_w = st2.x >> 8u;
    const uint32_t st3 = st2.x;
    const uint32_t st4 = __builtin_amdgcn_alignbyte(st2.x, st2.y, 3);
    const uint32_t st5 = __builtin_amdgcn_alignbyte(st2.x, st2.y, 2);
    const uint32_t st6 = st2.y >> 8u;
    const uint32_t st7 = st2.y;

    const uint32_t p0 = m0 & 0xFFFu;
    const uint32_t p1 = (m0 >> 12u) & 0xFFFu;
    const uint32_t p2 = __builtin_amdgcn_alignbit(m1, m0, 24) & 0xFFFu;
    const uint32_t p3 = (m1 >> 4u) & 0xFFFu;
    const uint32_t p4 = (m1 >> 16u) & 0xFFFu;
    const uint32_t p5 = __builtin_amdgcn_alignbit(m2, m1, 28) & 0xFFFu;
    const uint32_t p6 = (m2 >> 8u) & 0xFFFu;
    const uint32_t p7 = m2 >> 20u;

    uint32_t w0 = s_tp4[p0] + srdt_v3_dither6x4(st0, lane_salt, kSrdtV3KSalt0);
    uint32_t w1 = s_tp4[p1] + srdt_v3_dither6x4(st1, lane_salt, kSrdtV3KSalt1);
    uint32_t w2 = s_tp4[p2] + srdt_v3_dither6x4(st2_w, lane_salt, kSrdtV3KSalt2);
    uint32_t w3 = s_tp4[p3] + srdt_v3_dither6x4(st3, lane_salt, kSrdtV3KSalt3);
    uint32_t w4 = s_tp4[p4] + srdt_v3_dither6x4(st4, lane_salt, kSrdtV3KSalt4);
    uint32_t w5 = s_tp4[p5] + srdt_v3_dither6x4(st5, lane_salt, kSrdtV3KSalt5);
    uint32_t w6 = s_tp4[p6] + srdt_v3_dither6x4(st6, lane_salt, kSrdtV3KSalt6);
    uint32_t w7 = s_tp4[p7] + srdt_v3_dither6x4(st7, lane_salt, kSrdtV3KSalt7);

    if constexpr (SIGNED_OUT) {
        w0 ^= 0x80808080u; w1 ^= 0x80808080u; w2 ^= 0x80808080u; w3 ^= 0x80808080u;
        w4 ^= 0x80808080u; w5 ^= 0x80808080u; w6 ^= 0x80808080u; w7 ^= 0x80808080u;
    }
    out_q[0] = static_cast<int32_t>(w0); out_q[1] = static_cast<int32_t>(w1);
    out_q[2] = static_cast<int32_t>(w2); out_q[3] = static_cast<int32_t>(w3);
    out_q[4] = static_cast<int32_t>(w4); out_q[5] = static_cast<int32_t>(w5);
    out_q[6] = static_cast<int32_t>(w6); out_q[7] = static_cast<int32_t>(w7);
}

struct SrdtV3BandPtrs {
    const uint4* den_lo = nullptr;
    const uint4* den_hi = nullptr;
    const uint2* s5_st2 = nullptr;
    const uint32_t* s5_m0 = nullptr;
    const uint2* s5_m12 = nullptr;
    const uint4* s4_u4 = nullptr;
    const uint32_t* s3_st = nullptr;
    const uint2* s3_pv = nullptr;
};

inline SrdtV3BandPtrs unpack_srdt_v3_ptrs(
    const void* base_ptr, uint32_t K, uint32_t n_den, uint32_t n_mid, uint32_t n_base, uint32_t base_bits) {
    SrdtV3BandPtrs p{};
    const auto* raw = static_cast<const uint8_t*>(base_ptr);
    const uint64_t n_words = K >> 5u;
    uint64_t off = 0u;
    if (n_den > 0u) {
        p.den_lo = reinterpret_cast<const uint4*>(raw + off);
        off += n_words * n_den * 16ull;
        p.den_hi = reinterpret_cast<const uint4*>(raw + off);
        off += n_words * n_den * 16ull;
    }
    if (n_mid > 0u) {
        if (base_bits == 4u) {
            p.s5_st2 = reinterpret_cast<const uint2*>(raw + off);
            off += n_words * n_mid * 8ull;
            p.s5_m0 = reinterpret_cast<const uint32_t*>(raw + off);
            off += n_words * n_mid * 4ull;
            p.s5_m12 = reinterpret_cast<const uint2*>(raw + off);
            off += n_words * n_mid * 8ull;
        } else {
            p.s4_u4 = reinterpret_cast<const uint4*>(raw + off);
            off += n_words * n_mid * 16ull;
        }
    }
    if (n_base > 0u) {
        if (base_bits == 4u) {
            p.s4_u4 = reinterpret_cast<const uint4*>(raw + off);
        } else {
            p.s3_st = reinterpret_cast<const uint32_t*>(raw + off);
            off += n_words * n_base * 4ull;
            p.s3_pv = reinterpret_cast<const uint2*>(raw + off);
        }
    }
    return p;
}

template <int BASE_BITS>
__global__ void __launch_bounds__(256) srdt_v3_gemv_3band_kernel(
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint16_t* __restrict__ row_scales_fp16,
    const int32_t* __restrict__ x_i8x4_all,
    const float* __restrict__ scale_a,
    float* __restrict__ y_out,
    uint32_t n_den, uint32_t n_mid, uint32_t n_base, uint32_t K, uint32_t split_k) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_xsum_warp[8];
    for (uint32_t i = threadIdx.x; i < 4096u; i += 256u) s_tp4[i] = g_tp4_biased[i];

    const uint32_t m = blockIdx.z;
    const uint32_t n_words = K >> 5u;
    const uint32_t sk_id = blockIdx.y;
    const uint32_t wps = (n_words + split_k - 1u) / split_k;
    const uint32_t w_start = sk_id * wps;
    uint32_t w_end = w_start + wps;
    if (w_end > n_words) w_end = n_words;

    const int32_t* x_i8x4 = x_i8x4_all + static_cast<uint64_t>(m) * (K >> 2u);
    int32_t my_xsum = 0;
    if (w_start < w_end) {
        const uint32_t i_end = w_end << 3u;
        for (uint32_t i = (w_start << 3u) + threadIdx.x; i < i_end; i += 256u) {
            my_xsum = __builtin_amdgcn_sudot4(false, 0x01010101, true, x_i8x4[i], my_xsum, false);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) my_xsum += __shfl_xor(my_xsum, off, 32);
    if ((threadIdx.x & 31u) == 0u) s_xsum_warp[threadIdx.x >> 5u] = my_xsum;
    detail::lds_barrier();

    const uint32_t N = n_den + n_mid + n_base;
    const uint32_t n = blockIdx.x * 256u + threadIdx.x;
    if (n >= N || w_start >= w_end) return;

    int32_t slice_xsum = 0;
    #pragma unroll
    for (uint32_t wv = 0u; wv < 8u; ++wv) slice_xsum += s_xsum_warp[wv];

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;
    int32_t acc = 0;

    if (n < n_den) {
        for (uint32_t w = w_start; w < w_end; ++w) {
            const uint64_t idx = static_cast<uint64_t>(w) * n_den + n;
            const uint4 lo = bp.den_lo[idx];
            const uint4 hi = bp.den_hi[idx];
            const int32_t* xp4 = x_i8x4 + (w << 3u);
            acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(lo.x), true, xp4[0], acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(lo.y), true, xp4[1], acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(lo.z), true, xp4[2], acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(lo.w), true, xp4[3], acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(hi.x), true, xp4[4], acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(hi.y), true, xp4[5], acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(hi.z), true, xp4[6], acc, false);
            acc = __builtin_amdgcn_sudot4(true, static_cast<int32_t>(hi.w), true, xp4[7], acc, false);
        }
    } else if (n < n_den + n_mid) {
        const uint32_t nm = n - n_den;
        for (uint32_t w = w_start; w < w_end; ++w) {
            const uint64_t idx = static_cast<uint64_t>(w) * n_mid + nm;
            int32_t qv[8];
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_5b<false>(bp.s5_st2[idx], bp.s5_m0[idx], bp.s5_m12[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            }
            const int32_t* xp4 = x_i8x4 + (w << 3u);
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc = __builtin_amdgcn_sudot4(false, qv[q], true, xp4[q], acc, false);
        }
        acc -= (slice_xsum << 7);
    } else {
        const uint32_t nb = n - n_den - n_mid;
        for (uint32_t w = w_start; w < w_end; ++w) {
            const uint64_t idx = static_cast<uint64_t>(w) * n_base + nb;
            int32_t qv[8];
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_3b<false>(bp.s3_st[idx], bp.s3_pv[idx], lane, lane_salt, s_tp4, qv);
            }
            const int32_t* xp4 = x_i8x4 + (w << 3u);
            #pragma unroll
            for (int q = 0; q < 8; ++q) acc = __builtin_amdgcn_sudot4(false, qv[q], true, xp4[q], acc, false);
        }
        acc -= (slice_xsum << 7);
    }

    const float scaled = static_cast<float>(acc) * scale_a[m] * load_fp16_f32(row_scales_fp16[n]);
    float* dst = y_out + static_cast<uint64_t>(m) * N + n;
    if (split_k == 1u) *dst = scaled;
    else atomicAdd(dst, scaled);
}

template <int BASE_BITS, int MT>
__global__ void __launch_bounds__(128) srdt_v3_wmma_3band_kernel(
    const int8_t* __restrict__ A,
    const float* __restrict__ scale_a,
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint16_t* __restrict__ row_scales_fp16,
    float* __restrict__ y_out,
    uint32_t M, uint32_t n_den, uint32_t n_mid, uint32_t n_base, uint32_t K) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_row_sum_a[MT * 16];
    for (uint32_t i = threadIdx.x; i < 4096u; i += 128u) s_tp4[i] = g_tp4_biased[i];

    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t m_block = blockIdx.y * (static_cast<uint32_t>(MT) * 16u);
    const uint32_t K4 = K >> 2u;
    const int32_t* A_i32 = reinterpret_cast<const int32_t*>(A);

    for (uint32_t r = wave_id; r < static_cast<uint32_t>(MT * 16); r += 4u) {
        const uint32_t rg = m_block + r;
        int32_t rsum = 0;
        if (rg < M) {
            const int32_t* a_row = A_i32 + static_cast<uint64_t>(rg) * K4;
            for (uint32_t c = lane; c < K4; c += 32u) {
                rsum = __builtin_amdgcn_sudot4(false, 0x01010101, true, a_row[c], rsum, false);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor(rsum, off, 32);
        if (lane == 0u) s_row_sum_a[r] = rsum;
    }
    detail::lds_barrier();

    const uint32_t N = n_den + n_mid + n_base;
    const uint32_t n_base_w = (blockIdx.x * 4u + wave_id) * 32u;
    if (n_base_w >= N) return;

    const uint32_t col_in_tile = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;

    const uint32_t n = n_base_w + lane;
    const uint32_t band = (n_base_w < n_den) ? 0u : ((n_base_w < n_den + n_mid) ? 1u : 2u);
    const uint32_t n_local = (band == 0u) ? n : ((band == 1u) ? (n - n_den) : (n - n_den - n_mid));

    I8 acc_lo[MT];
    I8 acc_hi[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc_lo[mt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
        acc_hi[mt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t K32 = K >> 5u;
    for (uint32_t k32 = 0u; k32 < K32; ++k32) {
        int32_t qv[8];
        if (band == 0u) {
            const uint64_t idx = static_cast<uint64_t>(k32) * n_den + n_local;
            const uint4 lo = bp.den_lo[idx];
            const uint4 hi = bp.den_hi[idx];
            qv[0] = static_cast<int32_t>(lo.x ^ 0x80808080u);
            qv[1] = static_cast<int32_t>(lo.y ^ 0x80808080u);
            qv[2] = static_cast<int32_t>(lo.z ^ 0x80808080u);
            qv[3] = static_cast<int32_t>(lo.w ^ 0x80808080u);
            qv[4] = static_cast<int32_t>(hi.x ^ 0x80808080u);
            qv[5] = static_cast<int32_t>(hi.y ^ 0x80808080u);
            qv[6] = static_cast<int32_t>(hi.z ^ 0x80808080u);
            qv[7] = static_cast<int32_t>(hi.w ^ 0x80808080u);
        } else if (band == 1u) {
            const uint64_t idx = static_cast<uint64_t>(k32) * n_mid + n_local;
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_5b<false>(bp.s5_st2[idx], bp.s5_m0[idx], bp.s5_m12[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            }
        } else {
            const uint64_t idx = static_cast<uint64_t>(k32) * n_base + n_local;
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_3b<false>(bp.s3_st[idx], bp.s3_pv[idx], lane, lane_salt, s_tp4, qv);
            }
        }

        const int32_t x0 = srdt_v3_permlanex16_swap(sub_half ? qv[0] : qv[2]);
        const int32_t x1 = srdt_v3_permlanex16_swap(sub_half ? qv[1] : qv[3]);
        const int32_t x4 = srdt_v3_permlanex16_swap(sub_half ? qv[4] : qv[6]);
        const int32_t x5 = srdt_v3_permlanex16_swap(sub_half ? qv[5] : qv[7]);

        const I2 b0_lo = sub_half ? I2{x0, x1} : I2{qv[0], qv[1]};
        const I2 b1_lo = sub_half ? I2{x4, x5} : I2{qv[4], qv[5]};
        const I2 b0_hi = sub_half ? I2{qv[2], qv[3]} : I2{x0, x1};
        const I2 b1_hi = sub_half ? I2{qv[6], qv[7]} : I2{x4, x5};

        const uint32_t k_base = k32 << 5u;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint32_t row = m_block + static_cast<uint32_t>(mt * 16) + col_in_tile;
            I2 a0{0, 0};
            if (row < M) {
                const int32_t* ap0 = reinterpret_cast<const int32_t*>(
                    A + static_cast<uint64_t>(row) * K + k_base + sub_half * 8u);
                a0 = I2{ap0[0], ap0[1]};
            }
            acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0_lo, acc_lo[mt], false);
            acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0_hi, acc_hi[mt], false);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint32_t row = m_block + static_cast<uint32_t>(mt * 16) + col_in_tile;
            I2 a1{0, 0};
            if (row < M) {
                const int32_t* ap1 = reinterpret_cast<const int32_t*>(
                    A + static_cast<uint64_t>(row) * K + k_base + 16u + sub_half * 8u);
                a1 = I2{ap1[0], ap1[1]};
            }
            acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, false, b1_lo, acc_lo[mt], false);
            acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, false, b1_hi, acc_hi[mt], false);
        }
    }

    const uint32_t col_lo = n_base_w + col_in_tile;
    const uint32_t col_hi = n_base_w + 16u + col_in_tile;
    const float sc_lo = load_fp16_f32(row_scales_fp16[col_lo]);
    const float sc_hi = load_fp16_f32(row_scales_fp16[col_hi]);
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_loc = static_cast<uint32_t>(mt * 16) + sub_half * 8u + static_cast<uint32_t>(i);
            const uint32_t rg = m_block + r_loc;
            if (rg < M) {
                const int32_t corr = s_row_sum_a[r_loc] << 7;
                const float sa = scale_a[rg];
                y_out[static_cast<uint64_t>(rg) * N + col_lo] = static_cast<float>(acc_lo[mt][i] - corr) * sa * sc_lo;
                y_out[static_cast<uint64_t>(rg) * N + col_hi] = static_cast<float>(acc_hi[mt][i] - corr) * sa * sc_hi;
            }
        }
    }
}

template <int BASE_BITS>
__global__ void __launch_bounds__(256) srdt_v3_wmma_dual_lds_128x128_kernel(
    const int8_t* __restrict__ A,
    const float* __restrict__ scale_a,
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint16_t* __restrict__ row_scales_fp16,
    float* __restrict__ y_out,
    uint32_t M, uint32_t n_den, uint32_t n_mid, uint32_t n_base, uint32_t K) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_B[128 * 9];
    __shared__ int32_t s_A[128 * 9];
    for (uint32_t i = threadIdx.x; i < 4096u; i += 256u) s_tp4[i] = g_tp4_biased[i];
    detail::lds_barrier();

    const uint32_t N = n_den + n_mid + n_base;
    const uint32_t wave_id = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nw = wave_id & 3u;
    const uint32_t mw = wave_id >> 2u;
    const uint32_t col_in_tile = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;

    const uint32_t n_blk = blockIdx.x * 128u;
    const uint32_t m_blk = blockIdx.y * 128u;
    const uint32_t n_wave_base = n_blk + nw * 32u;

    const uint32_t n_dec = n_wave_base + lane;
    const uint32_t band = (n_wave_base < n_den) ? 0u : ((n_wave_base < n_den + n_mid) ? 1u : 2u);
    const uint32_t n_local = (band == 0u) ? n_dec : ((band == 1u) ? (n_dec - n_den) : (n_dec - n_den - n_mid));

    I8 acc_lo[4];
    I8 acc_hi[4];
    #pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
        acc_lo[mt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
        acc_hi[mt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t K32 = K >> 5u;
    const uint32_t K4 = K >> 2u;
    const int32_t* A_i32 = reinterpret_cast<const int32_t*>(A);
    const uint32_t tid_a = threadIdx.x - 128u;
    const uint32_t a_row_base = tid_a >> 1u;
    const uint32_t a_half = tid_a & 1u;
    int32_t rsum0 = 0;
    int32_t rsum1 = 0;

    for (uint32_t k32 = 0u; k32 < K32; ++k32) {
        if (mw == 0u) {
            if (n_wave_base < N) {
                int32_t qv[8];
                if (band == 0u) {
                    const uint64_t idx = static_cast<uint64_t>(k32) * n_den + n_local;
                    const uint4 lo = bp.den_lo[idx];
                    const uint4 hi = bp.den_hi[idx];
                    qv[0] = static_cast<int32_t>(lo.x ^ 0x80808080u);
                    qv[1] = static_cast<int32_t>(lo.y ^ 0x80808080u);
                    qv[2] = static_cast<int32_t>(lo.z ^ 0x80808080u);
                    qv[3] = static_cast<int32_t>(lo.w ^ 0x80808080u);
                    qv[4] = static_cast<int32_t>(hi.x ^ 0x80808080u);
                    qv[5] = static_cast<int32_t>(hi.y ^ 0x80808080u);
                    qv[6] = static_cast<int32_t>(hi.z ^ 0x80808080u);
                    qv[7] = static_cast<int32_t>(hi.w ^ 0x80808080u);
                } else if (band == 1u) {
                    const uint64_t idx = static_cast<uint64_t>(k32) * n_mid + n_local;
                    if constexpr (BASE_BITS == 4) {
                        srdt_v3_decode_row_5b<false>(bp.s5_st2[idx], bp.s5_m0[idx], bp.s5_m12[idx], lane, lane_salt, s_tp4, qv);
                    } else {
                        srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
                    }
                } else {
                    const uint64_t idx = static_cast<uint64_t>(k32) * n_base + n_local;
                    if constexpr (BASE_BITS == 4) {
                        srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
                    } else {
                        srdt_v3_decode_row_3b<false>(bp.s3_st[idx], bp.s3_pv[idx], lane, lane_salt, s_tp4, qv);
                    }
                }
                int32_t* sb = s_B + (nw * 32u + lane) * 9u;
                #pragma unroll
                for (int q = 0; q < 8; ++q) sb[q] = qv[q];
            }
        } else {
            const uint32_t k_u4 = (k32 << 3u) + (a_half << 2u);
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t r_loc = a_row_base + step * 64u;
                const uint32_t r_glb = m_blk + r_loc;
                int32_t* sa = s_A + r_loc * 9u + (a_half << 2u);
                if (r_glb < M) {
                    const uint4 av = *reinterpret_cast<const uint4*>(
                        A_i32 + static_cast<uint64_t>(r_glb) * K4 + k_u4);
                    sa[0] = static_cast<int32_t>(av.x);
                    sa[1] = static_cast<int32_t>(av.y);
                    sa[2] = static_cast<int32_t>(av.z);
                    sa[3] = static_cast<int32_t>(av.w);
                    int32_t s4 = __builtin_amdgcn_sudot4(false, 0x01010101, true, static_cast<int32_t>(av.x), 0, false);
                    s4 = __builtin_amdgcn_sudot4(false, 0x01010101, true, static_cast<int32_t>(av.y), s4, false);
                    s4 = __builtin_amdgcn_sudot4(false, 0x01010101, true, static_cast<int32_t>(av.z), s4, false);
                    s4 = __builtin_amdgcn_sudot4(false, 0x01010101, true, static_cast<int32_t>(av.w), s4, false);
                    if (step == 0u) rsum0 += s4;
                    else rsum1 += s4;
                } else {
                    sa[0] = 0; sa[1] = 0; sa[2] = 0; sa[3] = 0;
                }
            }
        }
        detail::lds_barrier();

        if (n_wave_base < N) {
            const uint32_t r_lo = nw * 32u + col_in_tile;
            const uint32_t r_hi = r_lo + 16u;
            const uint32_t q0 = sub_half * 2u;
            const uint32_t q1 = 4u + sub_half * 2u;
            const I2 b0_lo{s_B[r_lo * 9u + q0], s_B[r_lo * 9u + q0 + 1u]};
            const I2 b1_lo{s_B[r_lo * 9u + q1], s_B[r_lo * 9u + q1 + 1u]};
            const I2 b0_hi{s_B[r_hi * 9u + q0], s_B[r_hi * 9u + q0 + 1u]};
            const I2 b1_hi{s_B[r_hi * 9u + q1], s_B[r_hi * 9u + q1 + 1u]};

            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const uint32_t ra = mw * 64u + static_cast<uint32_t>(mt * 16) + col_in_tile;
                const I2 a0{s_A[ra * 9u + q0], s_A[ra * 9u + q0 + 1u]};
                acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0_lo, acc_lo[mt], false);
                acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0_hi, acc_hi[mt], false);
            }
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const uint32_t ra = mw * 64u + static_cast<uint32_t>(mt * 16) + col_in_tile;
                const I2 a1{s_A[ra * 9u + q1], s_A[ra * 9u + q1 + 1u]};
                acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, false, b1_lo, acc_lo[mt], false);
                acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, false, b1_hi, acc_hi[mt], false);
            }
        }
        detail::lds_barrier();
    }

    if (mw == 1u) {
        rsum0 += __shfl_xor(rsum0, 1, 32);
        rsum1 += __shfl_xor(rsum1, 1, 32);
        if (a_half == 0u) {
            s_A[a_row_base] = rsum0;
            s_A[a_row_base + 64u] = rsum1;
        }
    }
    detail::lds_barrier();

    if (n_wave_base < N) {
        const uint32_t col_lo = n_wave_base + col_in_tile;
        const uint32_t col_hi = n_wave_base + 16u + col_in_tile;
        const float sc_lo = load_fp16_f32(row_scales_fp16[col_lo]);
        const float sc_hi = load_fp16_f32(row_scales_fp16[col_hi]);
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t r_loc = mw * 64u + static_cast<uint32_t>(mt * 16) + sub_half * 8u + static_cast<uint32_t>(i);
                const uint32_t rg = m_blk + r_loc;
                if (rg < M) {
                    const int32_t corr = s_A[r_loc] << 7;
                    const float sa = scale_a[rg];
                    y_out[static_cast<uint64_t>(rg) * N + col_lo] = static_cast<float>(acc_lo[mt][i] - corr) * sa * sc_lo;
                    y_out[static_cast<uint64_t>(rg) * N + col_hi] = static_cast<float>(acc_hi[mt][i] - corr) * sa * sc_hi;
                }
            }
        }
    }
}

__global__ void srdt_v3_output_copy_perm_kernel(
    const float* __restrict__ tmp_accum,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    void* __restrict__ output,
    uint32_t N,
    uint32_t output_row_stride,
    bool out_bf16) {
    const uint32_t n_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (n_idx >= N) return;
    float val = tmp_accum[static_cast<uint64_t>(m) * N + n_idx];
    if (sv != nullptr) val *= load_fp16_f32(sv[n_idx]);
    if (mean_bias != nullptr) val += mean_bias[n_idx];
    const uint32_t out_col = row_perm != nullptr ? static_cast<uint32_t>(row_perm[n_idx]) : n_idx;
    store_output(output, static_cast<uint64_t>(m) * output_row_stride + out_col, val, out_bf16);
}

template <int BASE_BITS>
__global__ void __launch_bounds__(256) srdt_v3_decode_m1_kcoop_kernel(
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint16_t* __restrict__ row_scales_fp16,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    const int32_t* __restrict__ x_i8x4_all,
    const float* __restrict__ scale_a,
    void* __restrict__ output,
    uint32_t n_den, uint32_t n_mid, uint32_t n_base, uint32_t K,
    uint32_t had_n, uint32_t output_row_stride, bool out_bf16) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_red[8][32];
    __shared__ int32_t s_xsum[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m = blockIdx.y;
    const uint32_t n_base_row = blockIdx.x << 5u;
    const uint32_t band = (n_base_row < n_den) ? 0u : ((n_base_row < n_den + n_mid) ? 1u : 2u);

    if (band != 0u) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(g_tp4_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp4);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += 256u) {
            stp4[i] = tp4[i];
        }
        detail::lds_barrier();
    }

    const uint32_t n_words = K >> 5u;
    const int32_t* x_i8x4 = x_i8x4_all + static_cast<uint64_t>(m) * (K >> 2u);
    const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;
    int32_t acc = 0;
    int32_t x_sum = 0;

    if (band == 0u) {
        const uint32_t n_local = n_base_row + lane;
        for (uint32_t w = wave_id; w < n_words; w += 8u) {
            const uint64_t idx = static_cast<uint64_t>(w) * n_den + n_local;
            const uint4 lo = bp.den_lo[idx];
            const uint4 hi = bp.den_hi[idx];
            const int32_t* xw = x_i8x4 + (w << 3u);
            acc = __builtin_amdgcn_sudot4(true, xw[0], true, static_cast<int32_t>(lo.x), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[1], true, static_cast<int32_t>(lo.y), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[2], true, static_cast<int32_t>(lo.z), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[3], true, static_cast<int32_t>(lo.w), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[4], true, static_cast<int32_t>(hi.x), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[5], true, static_cast<int32_t>(hi.y), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[6], true, static_cast<int32_t>(hi.z), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[7], true, static_cast<int32_t>(hi.w), acc, false);
        }
    } else if (band == 1u) {
        const uint32_t n_local = n_base_row - n_den + lane;
        for (uint32_t w = wave_id; w < n_words; w += 8u) {
            const uint64_t idx = static_cast<uint64_t>(w) * n_mid + n_local;
            const int32_t* xw = x_i8x4 + (w << 3u);
            if (lane < 8u) {
                x_sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xw[lane], x_sum, false);
            }
            int32_t qv[8];
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_5b<false>(bp.s5_st2[idx], bp.s5_m0[idx], bp.s5_m12[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            }
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                acc = __builtin_amdgcn_sudot4(true, xw[q], false, qv[q], acc, false);
            }
        }
    } else {
        const uint32_t n_local = n_base_row - n_den - n_mid + lane;
        for (uint32_t w = wave_id; w < n_words; w += 8u) {
            const uint64_t idx = static_cast<uint64_t>(w) * n_base + n_local;
            const int32_t* xw = x_i8x4 + (w << 3u);
            if (lane < 8u) {
                x_sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xw[lane], x_sum, false);
            }
            int32_t qv[8];
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_3b<false>(bp.s3_st[idx], bp.s3_pv[idx], lane, lane_salt, s_tp4, qv);
            }
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                acc = __builtin_amdgcn_sudot4(true, xw[q], false, qv[q], acc, false);
            }
        }
    }

    if (band != 0u) {
        x_sum += __shfl_xor(x_sum, 4, 8);
        x_sum += __shfl_xor(x_sum, 2, 8);
        x_sum += __shfl_xor(x_sum, 1, 8);
        if (lane == 0u) s_xsum[wave_id] = x_sum;
    }
    s_red[wave_id][lane] = acc;
    detail::lds_barrier();

    if (wave_id == 0u) {
        int32_t tot_acc = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane] +
                          s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
        if (band != 0u) {
            const int32_t tot_xsum = s_xsum[0] + s_xsum[1] + s_xsum[2] + s_xsum[3] +
                                     s_xsum[4] + s_xsum[5] + s_xsum[6] + s_xsum[7];
            tot_acc -= (tot_xsum << 7);
        }
        const uint32_t n = n_base_row + lane;
        float val = static_cast<float>(tot_acc) * scale_a[m] * load_fp16_f32(row_scales_fp16[n]);
        if (had_n == 32u) {
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const float peer = __shfl_xor(val, d, 32);
                val = (lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
            }
            val *= 0.1767766952966369f;
        }
        if (sv != nullptr) val *= load_fp16_f32(sv[n]);
        if (mean_bias != nullptr) val += mean_bias[n];
        const uint32_t out_col = row_perm != nullptr ? static_cast<uint32_t>(row_perm[n]) : n;
        store_output(output, static_cast<uint64_t>(m) * output_row_stride + out_col, val, out_bf16);
    }
}

struct SrdtV3DecodeProjArg {
    SrdtV3BandPtrs bp;
    const uint16_t* row_scales_fp16;
    const uint16_t* sv;
    const float* mean_bias;
    const int32_t* row_perm;
    void* output;
    uint32_t n_den;
    uint32_t n_mid;
    uint32_t n_base;
    uint32_t had_n;
    uint32_t output_row_stride;
    uint32_t block_end;
    uint32_t out_bf16;
};

template <int BASE_BITS, int MT>
__device__ __forceinline__ void srdt_v3_wmma_kcoop_body(
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint16_t* __restrict__ row_scales_fp16,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    void* __restrict__ output,
    uint32_t M,
    uint32_t n_base_row,
    uint32_t n_den,
    uint32_t n_mid,
    uint32_t n_base,
    uint32_t K,
    uint32_t had_n,
    uint32_t output_row_stride,
    bool out_bf16,
    uint32_t* __restrict__ s_tp4,
    int32_t* __restrict__ s_row_sum_a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t col_in_tile = lane & 15u;
    const uint32_t sub_half = lane >> 4u;
    const uint32_t band =
        (n_base_row < n_den) ? 0u : ((n_base_row < n_den + n_mid) ? 1u : 2u);

    const uint32_t K4 = K >> 2u;
    const int32_t* A_i32 = reinterpret_cast<const int32_t*>(x_q);
    for (uint32_t r = wave_id; r < static_cast<uint32_t>(MT * 16); r += 8u) {
        int32_t rsum = 0;
        if (r < M) {
            const int32_t* a_row = A_i32 + static_cast<uint64_t>(r) * K4;
            for (uint32_t c = lane; c < K4; c += 32u) {
                rsum = __builtin_amdgcn_sudot4(false, 0x01010101, true, a_row[c], rsum, false);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rsum += __shfl_xor(rsum, off, 32);
        if (lane == 0u) s_row_sum_a[r] = rsum;
    }
    if (band != 0u) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(g_tp4_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp4);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += 256u) {
            stp4[i] = tp4[i];
        }
    }
    detail::lds_barrier();

    const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;
    const uint32_t n = n_base_row + lane;
    const uint32_t n_local =
        (band == 0u) ? n : ((band == 1u) ? (n - n_den) : (n - n_den - n_mid));

    I8 acc_lo[MT];
    I8 acc_hi[MT];
    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        acc_lo[mt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
        acc_hi[mt] = I8{0, 0, 0, 0, 0, 0, 0, 0};
    }

    const uint32_t K32 = K >> 5u;
    for (uint32_t k32 = wave_id; k32 < K32; k32 += 8u) {
        int32_t qv[8];
        if (band == 0u) {
            const uint64_t idx = static_cast<uint64_t>(k32) * n_den + n_local;
            const uint4 lo = bp.den_lo[idx];
            const uint4 hi = bp.den_hi[idx];
            qv[0] = static_cast<int32_t>(lo.x ^ 0x80808080u);
            qv[1] = static_cast<int32_t>(lo.y ^ 0x80808080u);
            qv[2] = static_cast<int32_t>(lo.z ^ 0x80808080u);
            qv[3] = static_cast<int32_t>(lo.w ^ 0x80808080u);
            qv[4] = static_cast<int32_t>(hi.x ^ 0x80808080u);
            qv[5] = static_cast<int32_t>(hi.y ^ 0x80808080u);
            qv[6] = static_cast<int32_t>(hi.z ^ 0x80808080u);
            qv[7] = static_cast<int32_t>(hi.w ^ 0x80808080u);
        } else if (band == 1u) {
            const uint64_t idx = static_cast<uint64_t>(k32) * n_mid + n_local;
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_5b<false>(bp.s5_st2[idx], bp.s5_m0[idx], bp.s5_m12[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            }
        } else {
            const uint64_t idx = static_cast<uint64_t>(k32) * n_base + n_local;
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_4b<false>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_3b<false>(bp.s3_st[idx], bp.s3_pv[idx], lane, lane_salt, s_tp4, qv);
            }
        }

        const int32_t x0 = srdt_v3_permlanex16_swap(sub_half ? qv[0] : qv[2]);
        const int32_t x1 = srdt_v3_permlanex16_swap(sub_half ? qv[1] : qv[3]);
        const int32_t x4 = srdt_v3_permlanex16_swap(sub_half ? qv[4] : qv[6]);
        const int32_t x5 = srdt_v3_permlanex16_swap(sub_half ? qv[5] : qv[7]);

        const I2 b0_lo = sub_half ? I2{x0, x1} : I2{qv[0], qv[1]};
        const I2 b1_lo = sub_half ? I2{x4, x5} : I2{qv[4], qv[5]};
        const I2 b0_hi = sub_half ? I2{qv[2], qv[3]} : I2{x0, x1};
        const I2 b1_hi = sub_half ? I2{qv[6], qv[7]} : I2{x4, x5};

        const uint32_t k_base = k32 << 5u;
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint32_t row = static_cast<uint32_t>(mt * 16) + col_in_tile;
            I2 a0{0, 0};
            if (row < M) {
                const int32_t* ap0 = reinterpret_cast<const int32_t*>(
                    x_q + static_cast<uint64_t>(row) * K + k_base + sub_half * 8u);
                a0 = I2{ap0[0], ap0[1]};
            }
            acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0_lo, acc_lo[mt], false);
            acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, false, b0_hi, acc_hi[mt], false);
        }
        #pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            const uint32_t row = static_cast<uint32_t>(mt * 16) + col_in_tile;
            I2 a1{0, 0};
            if (row < M) {
                const int32_t* ap1 = reinterpret_cast<const int32_t*>(
                    x_q + static_cast<uint64_t>(row) * K + k_base + 16u + sub_half * 8u);
                a1 = I2{ap1[0], ap1[1]};
            }
            acc_lo[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, false, b1_lo, acc_lo[mt], false);
            acc_hi[mt] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, false, b1_hi, acc_hi[mt], false);
        }
    }

    detail::lds_barrier();
    int32_t* s_red = reinterpret_cast<int32_t*>(s_tp4);
    const float rscale = load_fp16_f32(row_scales_fp16[n]);
    const float sv_val = (sv != nullptr) ? load_fp16_f32(sv[n]) : 1.0f;
    const float mb_val = (mean_bias != nullptr) ? mean_bias[n] : 0.0f;
    const uint32_t out_col = (row_perm != nullptr) ? static_cast<uint32_t>(row_perm[n]) : n;

    #pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        if (mt > 0) detail::lds_barrier();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t r_in = sub_half * 8u + static_cast<uint32_t>(i);
            const uint32_t base_idx = (wave_id * 16u + r_in) * 32u;
            s_red[base_idx + col_in_tile] = acc_lo[mt][i];
            s_red[base_idx + 16u + col_in_tile] = acc_hi[mt][i];
        }
        detail::lds_barrier();

        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t r_in = wave_id * 2u + step;
            const uint32_t rg = static_cast<uint32_t>(mt * 16) + r_in;
            float val = 0.0f;
            if (rg < M) {
                int32_t tot_acc = 0;
                #pragma unroll
                for (uint32_t wv = 0u; wv < 8u; ++wv) {
                    tot_acc += s_red[(wv * 16u + r_in) * 32u + lane];
                }
                tot_acc -= (s_row_sum_a[rg] << 7);
                val = static_cast<float>(tot_acc) * scale_a[rg] * rscale;
            }
            if (had_n == 32u) {
                #pragma unroll
                for (int d = 1; d < 32; d <<= 1) {
                    const float peer = __shfl_xor(val, d, 32);
                    val = (lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
                }
                val *= 0.1767766952966369f;
            }
            if (rg < M) {
                val = val * sv_val + mb_val;
                store_output(output, static_cast<uint64_t>(rg) * output_row_stride + out_col, val, out_bf16);
            }
        }
    }
}

template <int BASE_BITS, int MT>
__global__ void __launch_bounds__(256) srdt_v3_wmma_kcoop_kernel(
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    const uint16_t* __restrict__ row_scales_fp16,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    void* __restrict__ output,
    uint32_t M,
    uint32_t n_den, uint32_t n_mid, uint32_t n_base, uint32_t K,
    uint32_t had_n, uint32_t output_row_stride, bool out_bf16) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_row_sum_a[MT * 16];
    srdt_v3_wmma_kcoop_body<BASE_BITS, MT>(
        bp, g_tp4_biased, row_scales_fp16, sv, mean_bias, row_perm,
        x_q, scale_a, output, M, blockIdx.x << 5u,
        n_den, n_mid, n_base, K, had_n, output_row_stride, out_bf16,
        s_tp4, s_row_sum_a);
}

template <int BASE_BITS, int COUNT, int MT>
__global__ void __launch_bounds__(256) srdt_v3_wmma_kcoop_multi_kernel(
    const uint32_t* __restrict__ g_tp4_biased,
    const int8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    uint32_t M,
    uint32_t K,
    SrdtV3DecodeProjArg p0,
    SrdtV3DecodeProjArg p1,
    SrdtV3DecodeProjArg p2,
    SrdtV3DecodeProjArg p3) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_row_sum_a[MT * 16];
    const uint32_t b = blockIdx.x;
    SrdtV3DecodeProjArg pr = p0;
    uint32_t local_blk = b;
    if constexpr (COUNT >= 2) {
        if (b >= p0.block_end) {
            pr = p1;
            local_blk = b - p0.block_end;
        }
    }
    if constexpr (COUNT >= 3) {
        if (b >= p1.block_end) {
            pr = p2;
            local_blk = b - p1.block_end;
        }
    }
    if constexpr (COUNT >= 4) {
        if (b >= p2.block_end) {
            pr = p3;
            local_blk = b - p2.block_end;
        }
    }
    srdt_v3_wmma_kcoop_body<BASE_BITS, MT>(
        pr.bp, g_tp4_biased, pr.row_scales_fp16, pr.sv, pr.mean_bias, pr.row_perm,
        x_q, scale_a, pr.output, M, local_blk << 5u,
        pr.n_den, pr.n_mid, pr.n_base, K, pr.had_n, pr.output_row_stride, pr.out_bf16 != 0u,
        s_tp4, s_row_sum_a);
}

template <int BASE_BITS, int COUNT>
__global__ void __launch_bounds__(256) srdt_v3_decode_m1_kcoop_multi_kernel(
    const uint32_t* __restrict__ g_tp4_biased,
    const int32_t* __restrict__ x_i8x4_all,
    const float* __restrict__ scale_a,
    uint32_t K,
    SrdtV3DecodeProjArg p0,
    SrdtV3DecodeProjArg p1,
    SrdtV3DecodeProjArg p2,
    SrdtV3DecodeProjArg p3) {
    __shared__ uint32_t s_tp4[4096];
    __shared__ int32_t s_red[8][32];
    __shared__ int32_t s_xsum[8];

    const uint32_t b = blockIdx.x;
    SrdtV3DecodeProjArg pr = p0;
    uint32_t local_blk = b;
    if constexpr (COUNT >= 2) {
        if (b >= p0.block_end) {
            pr = p1;
            local_blk = b - p0.block_end;
        }
    }
    if constexpr (COUNT >= 3) {
        if (b >= p1.block_end) {
            pr = p2;
            local_blk = b - p1.block_end;
        }
    }
    if constexpr (COUNT >= 4) {
        if (b >= p2.block_end) {
            pr = p3;
            local_blk = b - p2.block_end;
        }
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t m = blockIdx.y;
    const uint32_t n_base_row = local_blk << 5u;
    const uint32_t band =
        (n_base_row < pr.n_den) ? 0u : ((n_base_row < pr.n_den + pr.n_mid) ? 1u : 2u);

    if (band != 0u) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(g_tp4_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp4);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += 256u) {
            stp4[i] = tp4[i];
        }
        detail::lds_barrier();
    }

    const uint32_t n_words = K >> 5u;
    const int32_t* x_i8x4 = x_i8x4_all + static_cast<uint64_t>(m) * (K >> 2u);
    const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;
    int32_t acc = 0;
    int32_t x_sum = 0;

    if (band == 0u) {
        const uint32_t n_local = n_base_row + lane;
        for (uint32_t w = wave_id; w < n_words; w += 8u) {
            const uint64_t idx = static_cast<uint64_t>(w) * pr.n_den + n_local;
            const uint4 lo = pr.bp.den_lo[idx];
            const uint4 hi = pr.bp.den_hi[idx];
            const int32_t* xw = x_i8x4 + (w << 3u);
            acc = __builtin_amdgcn_sudot4(true, xw[0], true, static_cast<int32_t>(lo.x), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[1], true, static_cast<int32_t>(lo.y), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[2], true, static_cast<int32_t>(lo.z), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[3], true, static_cast<int32_t>(lo.w), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[4], true, static_cast<int32_t>(hi.x), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[5], true, static_cast<int32_t>(hi.y), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[6], true, static_cast<int32_t>(hi.z), acc, false);
            acc = __builtin_amdgcn_sudot4(true, xw[7], true, static_cast<int32_t>(hi.w), acc, false);
        }
    } else if (band == 1u) {
        const uint32_t n_local = n_base_row - pr.n_den + lane;
        for (uint32_t w = wave_id; w < n_words; w += 8u) {
            const uint64_t idx = static_cast<uint64_t>(w) * pr.n_mid + n_local;
            const int32_t* xw = x_i8x4 + (w << 3u);
            if (lane < 8u) {
                x_sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xw[lane], x_sum, false);
            }
            int32_t qv[8];
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_5b<false>(
                    pr.bp.s5_st2[idx], pr.bp.s5_m0[idx], pr.bp.s5_m12[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_4b<false>(pr.bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            }
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                acc = __builtin_amdgcn_sudot4(true, xw[q], false, qv[q], acc, false);
            }
        }
    } else {
        const uint32_t n_local = n_base_row - pr.n_den - pr.n_mid + lane;
        for (uint32_t w = wave_id; w < n_words; w += 8u) {
            const uint64_t idx = static_cast<uint64_t>(w) * pr.n_base + n_local;
            const int32_t* xw = x_i8x4 + (w << 3u);
            if (lane < 8u) {
                x_sum = __builtin_amdgcn_sudot4(false, 0x01010101, true, xw[lane], x_sum, false);
            }
            int32_t qv[8];
            if constexpr (BASE_BITS == 4) {
                srdt_v3_decode_row_4b<false>(pr.bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
            } else {
                srdt_v3_decode_row_3b<false>(
                    pr.bp.s3_st[idx], pr.bp.s3_pv[idx], lane, lane_salt, s_tp4, qv);
            }
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                acc = __builtin_amdgcn_sudot4(true, xw[q], false, qv[q], acc, false);
            }
        }
    }

    if (band != 0u) {
        x_sum += __shfl_xor(x_sum, 4, 8);
        x_sum += __shfl_xor(x_sum, 2, 8);
        x_sum += __shfl_xor(x_sum, 1, 8);
        if (lane == 0u) s_xsum[wave_id] = x_sum;
    }
    s_red[wave_id][lane] = acc;
    detail::lds_barrier();

    if (wave_id == 0u) {
        int32_t tot_acc = s_red[0][lane] + s_red[1][lane] + s_red[2][lane] + s_red[3][lane] +
                          s_red[4][lane] + s_red[5][lane] + s_red[6][lane] + s_red[7][lane];
        if (band != 0u) {
            const int32_t tot_xsum = s_xsum[0] + s_xsum[1] + s_xsum[2] + s_xsum[3] +
                                     s_xsum[4] + s_xsum[5] + s_xsum[6] + s_xsum[7];
            tot_acc -= (tot_xsum << 7);
        }
        const uint32_t n = n_base_row + lane;
        float val = static_cast<float>(tot_acc) * scale_a[m] * load_fp16_f32(pr.row_scales_fp16[n]);
        if (pr.had_n == 32u) {
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const float peer = __shfl_xor(val, d, 32);
                val = (lane & static_cast<uint32_t>(d)) ? (peer - val) : (val + peer);
            }
            val *= 0.1767766952966369f;
        }
        if (pr.sv != nullptr) val *= load_fp16_f32(pr.sv[n]);
        if (pr.mean_bias != nullptr) val += pr.mean_bias[n];
        const uint32_t out_col = pr.row_perm != nullptr ? static_cast<uint32_t>(pr.row_perm[n]) : n;
        store_output(
            pr.output,
            static_cast<uint64_t>(m) * pr.output_row_stride + out_col,
            val,
            pr.out_bf16 != 0u);
    }
}

template <int BASE_BITS>
__device__ __forceinline__ void srdt_v3_wdec_strip_pair(
    const SrdtV3BandPtrs& bp,
    const uint32_t* __restrict__ s_tp4,
    int8_t* __restrict__ wshuf,
    uint32_t pair,
    uint32_t n_den,
    uint32_t n_mid,
    uint32_t n_base,
    uint32_t ksuper,
    uint32_t wave_id,
    uint32_t lane) {
    const uint32_t sub_half = lane >> 4u;
    const uint32_t lane_salt = (lane * 0x9E3779u) & 0xFFFFFFu;
    const uint32_t n_base_row = pair << 5u;
    const uint32_t band = (n_base_row < n_den) ? 0u : ((n_base_row < n_den + n_mid) ? 1u : 2u);
    const uint32_t n_local = (band == 0u)
                                 ? (n_base_row + lane)
                                 : ((band == 1u) ? (n_base_row - n_den + lane)
                                                 : (n_base_row - n_den - n_mid + lane));
    uint4* dst_even = reinterpret_cast<uint4*>(
        wshuf + static_cast<uint64_t>(pair * 2u) * ksuper * 1024ull);
    uint4* dst_odd = reinterpret_cast<uint4*>(
        wshuf + static_cast<uint64_t>(pair * 2u + 1u) * ksuper * 1024ull);

    for (uint32_t s = wave_id; s < ksuper; s += 8u) {
        const uint32_t kb0 = s << 1u;
        #pragma unroll
        for (uint32_t sub = 0u; sub < 2u; ++sub) {
            const uint32_t k32 = kb0 + sub;
            int32_t qv[8];
            if (band == 0u) {
                const uint64_t idx = static_cast<uint64_t>(k32) * n_den + n_local;
                const uint4 lo = bp.den_lo[idx];
                const uint4 hi = bp.den_hi[idx];
                qv[0] = static_cast<int32_t>(lo.x);
                qv[1] = static_cast<int32_t>(lo.y);
                qv[2] = static_cast<int32_t>(lo.z);
                qv[3] = static_cast<int32_t>(lo.w);
                qv[4] = static_cast<int32_t>(hi.x);
                qv[5] = static_cast<int32_t>(hi.y);
                qv[6] = static_cast<int32_t>(hi.z);
                qv[7] = static_cast<int32_t>(hi.w);
            } else if (band == 1u) {
                const uint64_t idx = static_cast<uint64_t>(k32) * n_mid + n_local;
                if constexpr (BASE_BITS == 4) {
                    srdt_v3_decode_row_5b<true>(
                        bp.s5_st2[idx], bp.s5_m0[idx], bp.s5_m12[idx], lane, lane_salt, s_tp4, qv);
                } else {
                    srdt_v3_decode_row_4b<true>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
                }
            } else {
                const uint64_t idx = static_cast<uint64_t>(k32) * n_base + n_local;
                if constexpr (BASE_BITS == 4) {
                    srdt_v3_decode_row_4b<true>(bp.s4_u4[idx], lane, lane_salt, s_tp4, qv);
                } else {
                    srdt_v3_decode_row_3b<true>(
                        bp.s3_st[idx], bp.s3_pv[idx], lane, lane_salt, s_tp4, qv);
                }
            }
            const uint32_t sw0 = static_cast<uint32_t>(srdt_v3_permlanex16_swap(qv[0]));
            const uint32_t sw1 = static_cast<uint32_t>(srdt_v3_permlanex16_swap(qv[1]));
            const uint32_t sw2 = static_cast<uint32_t>(srdt_v3_permlanex16_swap(qv[2]));
            const uint32_t sw3 = static_cast<uint32_t>(srdt_v3_permlanex16_swap(qv[3]));
            const uint32_t sw4 = static_cast<uint32_t>(srdt_v3_permlanex16_swap(qv[4]));
            const uint32_t sw5 = static_cast<uint32_t>(srdt_v3_permlanex16_swap(qv[5]));
            const uint32_t sw6 = static_cast<uint32_t>(srdt_v3_permlanex16_swap(qv[6]));
            const uint32_t sw7 = static_cast<uint32_t>(srdt_v3_permlanex16_swap(qv[7]));
            const uint4 ev = sub_half
                                 ? make_uint4(sw2, sw3, sw6, sw7)
                                 : make_uint4(static_cast<uint32_t>(qv[0]), static_cast<uint32_t>(qv[1]),
                                              static_cast<uint32_t>(qv[4]), static_cast<uint32_t>(qv[5]));
            const uint4 od = sub_half
                                 ? make_uint4(static_cast<uint32_t>(qv[2]), static_cast<uint32_t>(qv[3]),
                                              static_cast<uint32_t>(qv[6]), static_cast<uint32_t>(qv[7]))
                                 : make_uint4(sw0, sw1, sw4, sw5);
            const uint64_t dst_off =
                static_cast<uint64_t>(s) * 64ull + static_cast<uint64_t>(lane) * 2ull + sub;
            dst_even[dst_off] = ev;
            dst_odd[dst_off] = od;
        }
    }
}

template <int BASE_BITS, int WPE, uint32_t GROUP_M>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(WPE, WPE)))
srdt_v3_prefill_gemmd_kernel(
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    int8_t* __restrict__ wshuf,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    void* __restrict__ output,
    uint32_t* __restrict__ ctl,
    uint32_t rows,
    uint32_t n_den,
    uint32_t n_mid,
    uint32_t n_base,
    uint32_t K,
    uint32_t n_base_tile,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    uint32_t bm = blockIdx.x;
    uint32_t bn = blockIdx.y;
    if (gridDim.x > GROUP_M) {
        const uint32_t per = GROUP_M * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * GROUP_M;
        const uint32_t r = lin % per;
        const uint32_t gm = min(gridDim.x - first, GROUP_M);
        bm = first + r % gm;
        bn = r / gm;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t m0 = bm * kGemmdBM;
    const uint32_t n0_tile = n_base_tile + bn * 8u;
    const uint32_t ksuper = K / kGemmdFK;

    __shared__ union {
        alignas(16) uint32_t s_tp[4096];
        alignas(16) uint8_t s_a[2][kGemmdBM * kGemmdPad];
    } lds;
    __shared__ uint32_t s_v;

    {
        uint32_t* const c = ctl + 3u * (n0_tile >> 3u);
        bool tp_loaded = false;
        for (;;) {
            if (tid == 0u) {
                uint32_t v = __hip_atomic_load(c + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (v < 4u) {
                    v = __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                s_v = v < 4u ? v : 4u;
            }
            __syncthreads();
            const uint32_t st = __builtin_amdgcn_readfirstlane(s_v);
            __syncthreads();
            if (st >= 4u) break;
            const uint32_t pair = (n0_tile >> 1u) + st;
            if ((pair << 5u) >= n_den && !tp_loaded) {
                const uint4* tp4 = reinterpret_cast<const uint4*>(g_tp4_biased);
                uint4* stp4 = reinterpret_cast<uint4*>(lds.s_tp);
                #pragma unroll
                for (uint32_t i = tid; i < 1024u; i += 256u) {
                    stp4[i] = tp4[i];
                }
                detail::lds_barrier();
                tp_loaded = true;
            }
            srdt_v3_wdec_strip_pair<BASE_BITS>(
                bp, lds.s_tp, wshuf, pair, n_den, n_mid, n_base, ksuper, wave, lane);
            __threadfence();
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_fetch_add(c + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (tid == 0u) {
            while (__hip_atomic_load(c + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 4u) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        __threadfence();
    }

    const uint32_t ww = wave % kGemmdPWW;
    const uint32_t wa = wave / kGemmdPWW;
    const uint32_t nkb = K >> 7u;
    const uint32_t sr = tid >> 1u;
    const uint32_t sc = (tid & 1u) << 5u;
    const uint8_t* const asrc = x_q + static_cast<uint64_t>(min(m0 + sr, rows - 1u)) * K + sc;
    const uint32_t wt0 = n0_tile + ww * kGemmdPTW;
    const uint8_t* const wsrc = reinterpret_cast<const uint8_t*>(wshuf) +
                                static_cast<uint64_t>(wt0) * ksuper * 1024u +
                                static_cast<uint64_t>(lane) * 32u;
    const uint32_t arow = wa * kGemmdPTA * 16u;

    I8 acc[kGemmdPTW][kGemmdPTA];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
            acc[i][j] = I8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    Stage8 pa = stage8_load(asrc);
    Stage8 w0[kGemmdPTW];
    Stage8 w1[kGemmdPTW];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        w0[i] = stage8_load(wsrc + static_cast<uint64_t>(i) * ksuper * 1024u);
    }

    auto step = [&](uint32_t kb, uint32_t half_k, Stage8 (&cur)[kGemmdPTW], Stage8 (&nxt)[kGemmdPTW]) {
        stage8_store(lds.s_a[half_k], sr, sc, pa);
        detail::lds_barrier();
        const uint32_t c1 = min(kb * 128u + (half_k + 1u) * kGemmdFK, K - kGemmdFK);
        pa = stage8_load(asrc + c1);
        const uint32_t s_nxt = c1 / kGemmdFK;
        #pragma unroll
        for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
            nxt[i] = stage8_load(wsrc + (static_cast<uint64_t>(i) * ksuper + s_nxt) * 1024u);
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            I2 af[kGemmdPTA];
            #pragma unroll
            for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                af[j] = frag_lds(lds.s_a[half_k], arow + j * 16u, ks * 16u, lane);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
                const I2 bf = frag_of(cur[i], ks);
                #pragma unroll
                for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, af[j], true, bf, acc[i][j], false);
                }
            }
        }
    };

    for (uint32_t kb = 0u; kb < nkb; ++kb) {
        step(kb, 0u, w0, w1);
        step(kb, 1u, w1, w0);
    }

    srd_gemmd_store_epilogue(
        acc, scale_a, scales, sv, mean_bias, row_perm, output,
        rows, m0, arow, wt0, lane, output_row_stride, had_n_mode, out_bf16);

    {
        uint32_t* const c = ctl + 3u * (n0_tile >> 3u);
        __syncthreads();
        if (tid == 0u &&
            __hip_atomic_fetch_add(c + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                gridDim.x - 1u) {
            __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <int BASE_BITS, int WPE, uint32_t GROUP_M>
__global__ void __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(WPE, WPE)))
srdt_v3_prefill_gemmd_splitk_kernel(
    const uint8_t* __restrict__ x_q,
    const float* __restrict__ scale_a,
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    int8_t* __restrict__ wshuf,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ sv,
    const float* __restrict__ mean_bias,
    const int32_t* __restrict__ row_perm,
    void* __restrict__ output,
    uint32_t* __restrict__ ctl,
    int32_t* __restrict__ sk_partials,
    uint32_t* __restrict__ sk_flags,
    uint32_t rows,
    uint32_t n_den,
    uint32_t n_mid,
    uint32_t n_base,
    uint32_t K,
    uint32_t n_base_tile,
    uint32_t output_row_stride,
    uint32_t had_n_mode,
    bool out_bf16) {
    uint32_t bm = blockIdx.x;
    uint32_t bn = blockIdx.y;
    const uint32_t sk_id = blockIdx.z;
    const uint32_t sk_cnt = gridDim.z;
    if (gridDim.x > GROUP_M) {
        const uint32_t per = GROUP_M * gridDim.y;
        const uint32_t lin = blockIdx.y * gridDim.x + blockIdx.x;
        const uint32_t first = (lin / per) * GROUP_M;
        const uint32_t r = lin % per;
        const uint32_t gm = min(gridDim.x - first, GROUP_M);
        bm = first + r % gm;
        bn = r / gm;
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t m0 = bm * kGemmdBM;
    const uint32_t n0_tile = n_base_tile + bn * 8u;
    const uint32_t ksuper = K / kGemmdFK;

    __shared__ union {
        alignas(16) uint32_t s_tp[4096];
        alignas(16) uint8_t s_a[2][kGemmdBM * kGemmdPad];
    } lds;
    __shared__ uint32_t s_v;

    {
        uint32_t* const c = ctl + 3u * (n0_tile >> 3u);
        bool tp_loaded = false;
        for (;;) {
            if (tid == 0u) {
                uint32_t v = __hip_atomic_load(c + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                if (v < 4u) {
                    v = __hip_atomic_fetch_add(c, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                }
                s_v = v < 4u ? v : 4u;
            }
            __syncthreads();
            const uint32_t st = __builtin_amdgcn_readfirstlane(s_v);
            __syncthreads();
            if (st >= 4u) break;
            const uint32_t pair = (n0_tile >> 1u) + st;
            if ((pair << 5u) >= n_den && !tp_loaded) {
                const uint4* tp4 = reinterpret_cast<const uint4*>(g_tp4_biased);
                uint4* stp4 = reinterpret_cast<uint4*>(lds.s_tp);
                #pragma unroll
                for (uint32_t i = tid; i < 1024u; i += 256u) {
                    stp4[i] = tp4[i];
                }
                detail::lds_barrier();
                tp_loaded = true;
            }
            srdt_v3_wdec_strip_pair<BASE_BITS>(
                bp, lds.s_tp, wshuf, pair, n_den, n_mid, n_base, ksuper, wave, lane);
            __threadfence();
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_fetch_add(c + 1, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        if (tid == 0u) {
            while (__hip_atomic_load(c + 1, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) < 4u) {
                __builtin_amdgcn_s_sleep(2);
            }
        }
        __syncthreads();
        __threadfence();
    }

    const uint32_t ww = wave % kGemmdPWW;
    const uint32_t wa = wave / kGemmdPWW;
    const uint32_t nkb = K >> 7u;
    const uint32_t base_kb = nkb / sk_cnt;
    const uint32_t extra_kb = nkb % sk_cnt;
    const uint32_t kb_begin = sk_id * base_kb + min(sk_id, extra_kb);
    const uint32_t kb_end = kb_begin + base_kb + (sk_id < extra_kb ? 1u : 0u);

    const uint32_t sr = tid >> 1u;
    const uint32_t sc = (tid & 1u) << 5u;
    const uint8_t* const asrc = x_q + static_cast<uint64_t>(min(m0 + sr, rows - 1u)) * K + sc;
    const uint32_t wt0 = n0_tile + ww * kGemmdPTW;
    const uint8_t* const wsrc = reinterpret_cast<const uint8_t*>(wshuf) +
                                static_cast<uint64_t>(wt0) * ksuper * 1024u +
                                static_cast<uint64_t>(lane) * 32u;
    const uint32_t arow = wa * kGemmdPTA * 16u;

    I8 acc[kGemmdPTW][kGemmdPTA];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
            acc[i][j] = I8{0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    const uint32_t c0 = kb_begin * 128u;
    const uint32_t s0 = kb_begin * 2u;
    Stage8 pa = stage8_load(asrc + c0);
    Stage8 w0[kGemmdPTW];
    Stage8 w1[kGemmdPTW];
    #pragma unroll
    for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
        w0[i] = stage8_load(wsrc + (static_cast<uint64_t>(i) * ksuper + s0) * 1024u);
    }

    auto step = [&](uint32_t kb, uint32_t half_k, Stage8 (&cur)[kGemmdPTW], Stage8 (&nxt)[kGemmdPTW]) {
        stage8_store(lds.s_a[half_k], sr, sc, pa);
        detail::lds_barrier();
        const uint32_t c1 = min(kb * 128u + (half_k + 1u) * kGemmdFK, K - kGemmdFK);
        pa = stage8_load(asrc + c1);
        const uint32_t s_nxt = c1 / kGemmdFK;
        #pragma unroll
        for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
            nxt[i] = stage8_load(wsrc + (static_cast<uint64_t>(i) * ksuper + s_nxt) * 1024u);
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            I2 af[kGemmdPTA];
            #pragma unroll
            for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                af[j] = frag_lds(lds.s_a[half_k], arow + j * 16u, ks * 16u, lane);
            }
            #pragma unroll
            for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
                const I2 bf = frag_of(cur[i], ks);
                #pragma unroll
                for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                    acc[i][j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                        true, af[j], true, bf, acc[i][j], false);
                }
            }
        }
    };

    for (uint32_t kb = kb_begin; kb < kb_end; ++kb) {
        step(kb, 0u, w0, w1);
        step(kb, 1u, w1, w0);
    }

    const uint32_t tile_linear = bn * gridDim.x + bm;
    if (sk_id > 0u) {
        const uint32_t slot_idx = tile_linear * (sk_cnt - 1u) + (sk_id - 1u);
        int4* const dst4 =
            reinterpret_cast<int4*>(sk_partials + static_cast<uint64_t>(slot_idx) * 16384u);
        uint32_t s = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
            #pragma unroll
            for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                dst4[(s + 0u) * 256u + tid] = make_int4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]);
                dst4[(s + 1u) * 256u + tid] = make_int4(acc[i][j][4], acc[i][j][5], acc[i][j][6], acc[i][j][7]);
                s += 2u;
            }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(sk_flags + slot_idx, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
    } else {
        for (uint32_t peer = 1u; peer < sk_cnt; ++peer) {
            const uint32_t slot_idx = tile_linear * (sk_cnt - 1u) + (peer - 1u);
            if (tid == 0u) {
                while (__hip_atomic_load(sk_flags + slot_idx, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) == 0u) {
                    __builtin_amdgcn_s_sleep(2);
                }
            }
            __syncthreads();
            __threadfence();
            const int4* const src4 =
                reinterpret_cast<const int4*>(sk_partials + static_cast<uint64_t>(slot_idx) * 16384u);
            uint32_t s = 0u;
            #pragma unroll
            for (uint32_t i = 0u; i < kGemmdPTW; ++i) {
                #pragma unroll
                for (uint32_t j = 0u; j < kGemmdPTA; ++j) {
                    const int4 v0 = src4[(s + 0u) * 256u + tid];
                    const int4 v1 = src4[(s + 1u) * 256u + tid];
                    acc[i][j][0] += v0.x;
                    acc[i][j][1] += v0.y;
                    acc[i][j][2] += v0.z;
                    acc[i][j][3] += v0.w;
                    acc[i][j][4] += v1.x;
                    acc[i][j][5] += v1.y;
                    acc[i][j][6] += v1.z;
                    acc[i][j][7] += v1.w;
                    s += 2u;
                }
            }
            __syncthreads();
            if (tid == 0u) {
                __hip_atomic_store(sk_flags + slot_idx, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
        srd_gemmd_store_epilogue(
            acc, scale_a, scales, sv, mean_bias, row_perm, output,
            rows, m0, arow, wt0, lane, output_row_stride, had_n_mode, out_bf16);
    }

    {
        uint32_t* const c = ctl + 3u * (n0_tile >> 3u);
        __syncthreads();
        if (tid == 0u &&
            __hip_atomic_fetch_add(c + 2, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) ==
                gridDim.x * sk_cnt - 1u) {
            __hip_atomic_store(c, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 1, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(c + 2, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
}

template <int BASE_BITS>
hipError_t dispatch_srdt_v3_gemmd_prefill(
    const SrdLinearParams& p,
    const SrdtV3BandPtrs& bp,
    uint32_t had_n_mode,
    bool out_bf16,
    const GemmdSplitKPlan& sk_plan,
    hipStream_t stream) {
    const uint32_t nb = p.out_features / kGemmdBN;
    const uint32_t gm = (p.rows + kGemmdBM - 1u) / kGemmdBM;
    const auto* tp = reinterpret_cast<const uint32_t*>(p.tp_biased);
    const bool lds_perm = use_gemmd_lds_permute(p);
    void* gemmd_out = p.output;
    uint32_t gemmd_out_stride = p.output_row_stride;
    const int32_t* gemmd_perm = p.row_perm;
    if (lds_perm) {
        gemmd_out = reinterpret_cast<uint8_t*>(p.gemmd_ctl_scratch) + sk_plan.out_offset;
        gemmd_out_stride = p.out_features;
        gemmd_perm = nullptr;
    }
    if (sk_plan.sk >= 2u) {
        uint32_t* const sk_flags = p.gemmd_ctl_scratch + nb * 3u;
        hipLaunchKernelGGL((srdt_v3_prefill_gemmd_splitk_kernel<BASE_BITS, 8, 16u>),
                           dim3(gm, nb, sk_plan.sk), dim3(256u, 1u, 1u), 0, stream,
                           reinterpret_cast<const uint8_t*>(p.x_q_scratch),
                           p.scale_a_scratch, bp, tp, p.wshuf_scratch,
                           p.scales, p.sv, p.mean_bias, gemmd_perm, gemmd_out, p.gemmd_ctl_scratch,
                           sk_plan.sk_partials, sk_flags,
                           p.rows, p.dense_rows, p.trellis_mid_rows, p.trellis_base_rows,
                           p.in_features, 0u, gemmd_out_stride, had_n_mode, out_bf16);
    } else {
        hipLaunchKernelGGL((srdt_v3_prefill_gemmd_kernel<BASE_BITS, 8, 16u>),
                           dim3(gm, nb, 1u), dim3(256u, 1u, 1u), 0, stream,
                           reinterpret_cast<const uint8_t*>(p.x_q_scratch),
                           p.scale_a_scratch, bp, tp, p.wshuf_scratch,
                           p.scales, p.sv, p.mean_bias, gemmd_perm, gemmd_out, p.gemmd_ctl_scratch,
                           p.rows, p.dense_rows, p.trellis_mid_rows, p.trellis_base_rows,
                           p.in_features, 0u, gemmd_out_stride, had_n_mode, out_bf16);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess || !lds_perm) return err;
    const size_t lds_bytes =
        static_cast<size_t>(p.out_features) * (out_bf16 ? sizeof(uint16_t) : sizeof(float));
    if (out_bf16) {
        hipLaunchKernelGGL(srd_row_lds_permute_bf16_kernel,
                           dim3(p.rows, 1u, 1u), dim3(512u, 1u, 1u), lds_bytes, stream,
                           static_cast<const uint16_t*>(gemmd_out), p.row_perm,
                           static_cast<uint16_t*>(p.output), p.out_features,
                           p.output_row_stride);
    } else {
        hipLaunchKernelGGL(srd_row_lds_permute_f32_kernel,
                           dim3(p.rows, 1u, 1u), dim3(512u, 1u, 1u), lds_bytes, stream,
                           static_cast<const float*>(gemmd_out), p.row_perm,
                           static_cast<float*>(p.output), p.out_features,
                           p.output_row_stride);
    }
    return hipGetLastError();
}

template <int BASE_BITS>
__global__ void __launch_bounds__(256) srdt_v3_recon_super64_kernel(
    SrdtV3BandPtrs bp,
    const uint32_t* __restrict__ g_tp4_biased,
    int8_t* __restrict__ wshuf,
    uint32_t n_den, uint32_t n_mid, uint32_t n_base, uint32_t ksuper) {
    alignas(16) __shared__ uint32_t s_tp4[4096];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t total_pairs = (n_den + n_mid + n_base) >> 5u;

    if (n_mid + n_base > 0u) {
        const uint4* tp4 = reinterpret_cast<const uint4*>(g_tp4_biased);
        uint4* stp4 = reinterpret_cast<uint4*>(s_tp4);
        #pragma unroll
        for (uint32_t i = tid; i < 1024u; i += 256u) {
            stp4[i] = tp4[i];
        }
        detail::lds_barrier();
    }

    for (uint32_t pair = blockIdx.x; pair < total_pairs; pair += gridDim.x) {
        srdt_v3_wdec_strip_pair<BASE_BITS>(
            bp, s_tp4, wshuf, pair, n_den, n_mid, n_base, ksuper, wave_id, lane);
    }
}

template <int BASE_BITS>
hipError_t dispatch_srdt_v3_super64_prefill(
    const SrdLinearParams& p,
    const SrdtV3BandPtrs& bp,
    uint32_t had_n_mode,
    bool out_bf16,
    hipStream_t stream) {
    const uint32_t total_n_tiles = p.out_features >> 4u;
    const uint32_t total_pairs = p.out_features >> 5u;
    const uint32_t ksuper = p.in_features / kSuperK;
    const auto* tp = reinterpret_cast<const uint32_t*>(p.tp_biased);

    const uint32_t recon_grid_x = total_pairs < 256u ? total_pairs : 256u;
    hipLaunchKernelGGL((srdt_v3_recon_super64_kernel<BASE_BITS>), dim3(recon_grid_x, 1u, 1u),
                       dim3(256u, 1u, 1u), 0, stream,
                       bp, tp, p.wshuf_scratch,
                       p.dense_rows, p.trellis_mid_rows, p.trellis_base_rows, ksuper);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const uint32_t n_blocks = (total_n_tiles + 15u) >> 4u;
    const bool full_n = (total_n_tiles & 15u) == 0u;
    const uint32_t full_m_blocks = p.rows / kBlockM;
    const uint32_t tail_rows = p.rows % kBlockM;

    if (full_m_blocks != 0u) {
        const uint32_t parts = super64_launch_parts(full_m_blocks, n_blocks, p.in_features);
        const uint32_t nb_part = (n_blocks + parts - 1u) / parts;
        for (uint32_t b0 = 0u; b0 < n_blocks; b0 += nb_part) {
            const uint32_t nb_cur = (n_blocks - b0) < nb_part ? (n_blocks - b0) : nb_part;
            const dim3 grid(full_m_blocks, nb_cur, 1u);
            if (full_n) {
                hipLaunchKernelGGL((srd_prefill_super64_kernel<true, true>),
                                   grid, dim3(kSuperThreads, 1u, 1u), 0, stream,
                                   p.x_q_scratch, p.scale_a_scratch, p.wshuf_scratch,
                                   p.scales, p.sv, p.mean_bias, p.row_perm, p.output, p.tmp_accum_scratch,
                                   p.rows, p.out_features, b0 * 16u, p.in_features,
                                   p.output_row_stride, had_n_mode, out_bf16);
            } else {
                hipLaunchKernelGGL((srd_prefill_super64_kernel<true, false>),
                                   grid, dim3(kSuperThreads, 1u, 1u), 0, stream,
                                   p.x_q_scratch, p.scale_a_scratch, p.wshuf_scratch,
                                   p.scales, p.sv, p.mean_bias, p.row_perm, p.output, p.tmp_accum_scratch,
                                   p.rows, p.out_features, b0 * 16u, p.in_features,
                                   p.output_row_stride, had_n_mode, out_bf16);
            }
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
    }

    if (tail_rows != 0u) {
        const uint64_t base_row = static_cast<uint64_t>(full_m_blocks) * kBlockM;
        const uint64_t out_elem_bytes = out_bf16 ? 2u : 4u;
        const int8_t* tail_xq = p.x_q_scratch + base_row * p.in_features;
        const float* tail_sa = p.scale_a_scratch + base_row;
        void* tail_out =
            static_cast<uint8_t*>(p.output) + base_row * p.output_row_stride * out_elem_bytes;
        float* tail_tmp =
            p.tmp_accum_scratch != nullptr ? (p.tmp_accum_scratch + base_row * p.out_features) : nullptr;
        const dim3 grid(1u, n_blocks, 1u);
        if (full_n) {
            hipLaunchKernelGGL((srd_prefill_super64_kernel<false, true>),
                               grid, dim3(kSuperThreads, 1u, 1u), 0, stream,
                               tail_xq, tail_sa, p.wshuf_scratch,
                               p.scales, p.sv, p.mean_bias, p.row_perm, tail_out, tail_tmp,
                               tail_rows, p.out_features, 0u, p.in_features,
                               p.output_row_stride, had_n_mode, out_bf16);
        } else {
            hipLaunchKernelGGL((srd_prefill_super64_kernel<false, false>),
                               grid, dim3(kSuperThreads, 1u, 1u), 0, stream,
                               tail_xq, tail_sa, p.wshuf_scratch,
                               p.scales, p.sv, p.mean_bias, p.row_perm, tail_out, tail_tmp,
                               tail_rows, p.out_features, 0u, p.in_features,
                               p.output_row_stride, had_n_mode, out_bf16);
        }
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    return hipSuccess;
}

hipError_t launch_linear_srdt_v3(const SrdLinearParams& params, hipStream_t stream) {
    using namespace quantization::srd;
    if (params.rows == 0u) return hipSuccess;
    if (params.input == nullptr || params.output == nullptr || params.scales == nullptr ||
        params.tp_biased == nullptr || params.codes == nullptr ||
        params.x_q_scratch == nullptr || params.scale_a_scratch == nullptr) {
        return hipErrorInvalidValue;
    }
    const uint32_t n = params.out_features;
    const uint32_t k = params.in_features;
    const uint32_t n_den = params.dense_rows;
    const uint32_t n_mid = params.trellis_mid_rows;
    const uint32_t n_base = params.trellis_base_rows;
    const uint32_t base_bits = params.trellis_base_bits;
    if (n == 0u || k == 0u || (n % kSrdtV3TileN) != 0u || (k % kSrdBlockWeights) != 0u ||
        (base_bits != 3u && base_bits != 4u) ||
        (n_den % kSrdtV3TileN) != 0u || (n_mid % kSrdtV3TileN) != 0u || (n_base % kSrdtV3TileN) != 0u ||
        n_den + n_mid + n_base != n ||
        !srd_valid_had_k(params.had_k) || !srd_valid_had_n(params.had_n) ||
        (k % params.had_k) != 0u || (n % params.had_n) != 0u) {
        return hipErrorInvalidValue;
    }
    if (params.two_pass_h128 &&
        (params.had_k != 128u || static_cast<uint64_t>(k) * sizeof(uint16_t) > 64512ull)) {
        return hipErrorInvalidValue;
    }

    const SrdInputMode input_mode = effective_input_mode(params);
    if ((input_mode == SrdInputMode::Swiglu || input_mode == SrdInputMode::AttnGate ||
         input_mode == SrdInputMode::GdnNormGate) &&
        params.swiglu_up == nullptr) {
        return hipErrorInvalidValue;
    }

    const bool has_swiglu_perm_v3 =
        params.swiglu_gate_perm != nullptr || params.swiglu_up_perm != nullptr;
    if (has_swiglu_perm_v3 &&
        (input_mode != SrdInputMode::Swiglu || (!params.two_pass_h128 && k > 20480u) ||
         (k & 7u) != 0u || static_cast<uint64_t>(k) * sizeof(uint16_t) > 64512ull)) {
        return hipErrorInvalidValue;
    }

    const uint32_t M = params.rows;
    const bool out_bf16 = params.output_dtype == SrdOutputDType::BF16;
    const bool use_kcoop_m4 = M <= 4u && (params.had_n == 32u || params.had_n <= 1u);
    const bool use_kcoop_wmma = M > 4u && M <= 32u && (params.had_n == 32u || params.had_n <= 1u);
    const bool use_kcoop_decode = use_kcoop_m4 || use_kcoop_wmma;
    const bool use_gemmd = !use_kcoop_decode && use_gemmd_prefill(params);
    const bool use_super64 = !use_kcoop_decode && !use_gemmd && use_super64_prefill(params);
    const uint32_t had_n_mode =
        (params.had_n <= 1u) ? 0u : ((params.had_n == 16u) ? 1u : ((params.had_n == 32u) ? 2u : 3u));
    const bool need_tmp_now = !use_kcoop_decode && !use_gemmd && (!use_super64 || had_n_mode >= 2u);
    if (need_tmp_now && params.tmp_accum_scratch == nullptr) {
        return hipErrorInvalidValue;
    }

    const GemmdSplitKPlan gemmd_sk =
        use_gemmd ? choose_gemmd_splitk(params, use_gemmd_lds_permute(params), out_bf16) : GemmdSplitKPlan{};
    uint32_t* const ctl_ptr = use_gemmd ? params.gemmd_ctl_scratch : nullptr;
    const uint32_t ctl_words =
        use_gemmd ? ((n / kGemmdBN) * 3u + gemmd_sk.flag_words) : 0u;

    hipError_t err = hipSuccess;
    if (!params.skip_input_quant) {
        if (has_swiglu_perm_v3 && !params.two_pass_h128) {
            const auto* gate_u16 = static_cast<const uint16_t*>(params.input);
            const auto* up_u16 = static_cast<const uint16_t*>(params.swiglu_up);
            const dim3 s1_grid(params.rows, 1u, 1u);
            const size_t lds_bytes = static_cast<size_t>(k) * sizeof(uint16_t);
            if (k <= 6144u) {
                hipLaunchKernelGGL((srd_input_rotate_quant_swiglu_perm_kernel<512, 3>),
                                   s1_grid, dim3(512u, 1u, 1u), lds_bytes, stream,
                                   gate_u16, up_u16, params.swiglu_gate_perm, params.swiglu_up_perm,
                                   params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                                   ctl_ptr, ctl_words, k, params.had_k,
                                   params.input_row_stride, params.swiglu_up_row_stride,
                                   params.swiglu_bf16_intermediate);
            } else {
                hipLaunchKernelGGL((srd_input_rotate_quant_swiglu_perm_kernel<1024, 5>),
                                   s1_grid, dim3(1024u, 1u, 1u), lds_bytes, stream,
                                   gate_u16, up_u16, params.swiglu_gate_perm, params.swiglu_up_perm,
                                   params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                                   ctl_ptr, ctl_words, k, params.had_k,
                                   params.input_row_stride, params.swiglu_up_row_stride,
                                   params.swiglu_bf16_intermediate);
            }
        } else if (input_mode == SrdInputMode::Swiglu) {
            dispatch_input_rotate_quant<1>(params, ctl_ptr, ctl_words, stream);
        } else if (input_mode == SrdInputMode::AttnGate) {
            dispatch_input_rotate_quant<2>(params, ctl_ptr, ctl_words, stream);
        } else if (input_mode == SrdInputMode::GdnNormGate) {
            dispatch_input_rotate_quant<3>(params, ctl_ptr, ctl_words, stream);
        } else {
            dispatch_input_rotate_quant<0>(params, ctl_ptr, ctl_words, stream);
        }
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    const SrdtV3BandPtrs bp = unpack_srdt_v3_ptrs(params.codes, k, n_den, n_mid, n_base, base_bits);
    const auto* tp4 = reinterpret_cast<const uint32_t*>(params.tp_biased);

    if (use_kcoop_m4) {
        const dim3 grid(n >> 5u, M, 1u);
        const dim3 block(256u, 1u, 1u);
        const auto* x_i32 = reinterpret_cast<const int32_t*>(params.x_q_scratch);
        if (base_bits == 4u) {
            hipLaunchKernelGGL((srdt_v3_decode_m1_kcoop_kernel<4>), grid, block, 0, stream,
                               bp, tp4, params.scales, params.sv, params.mean_bias, params.row_perm,
                               x_i32, params.scale_a_scratch, params.output,
                               n_den, n_mid, n_base, k, params.had_n, params.output_row_stride, out_bf16);
        } else {
            hipLaunchKernelGGL((srdt_v3_decode_m1_kcoop_kernel<3>), grid, block, 0, stream,
                               bp, tp4, params.scales, params.sv, params.mean_bias, params.row_perm,
                               x_i32, params.scale_a_scratch, params.output,
                               n_den, n_mid, n_base, k, params.had_n, params.output_row_stride, out_bf16);
        }
        return hipGetLastError();
    }

    if (use_kcoop_wmma) {
        const dim3 grid(n >> 5u, 1u, 1u);
        const dim3 block(256u, 1u, 1u);
        if (M <= 16u) {
            if (base_bits == 4u) {
                hipLaunchKernelGGL((srdt_v3_wmma_kcoop_kernel<4, 1>), grid, block, 0, stream,
                                   bp, tp4, params.scales, params.sv, params.mean_bias, params.row_perm,
                                   params.x_q_scratch, params.scale_a_scratch, params.output,
                                   M, n_den, n_mid, n_base, k, params.had_n, params.output_row_stride, out_bf16);
            } else {
                hipLaunchKernelGGL((srdt_v3_wmma_kcoop_kernel<3, 1>), grid, block, 0, stream,
                                   bp, tp4, params.scales, params.sv, params.mean_bias, params.row_perm,
                                   params.x_q_scratch, params.scale_a_scratch, params.output,
                                   M, n_den, n_mid, n_base, k, params.had_n, params.output_row_stride, out_bf16);
            }
        } else {
            if (base_bits == 4u) {
                hipLaunchKernelGGL((srdt_v3_wmma_kcoop_kernel<4, 2>), grid, block, 0, stream,
                                   bp, tp4, params.scales, params.sv, params.mean_bias, params.row_perm,
                                   params.x_q_scratch, params.scale_a_scratch, params.output,
                                   M, n_den, n_mid, n_base, k, params.had_n, params.output_row_stride, out_bf16);
            } else {
                hipLaunchKernelGGL((srdt_v3_wmma_kcoop_kernel<3, 2>), grid, block, 0, stream,
                                   bp, tp4, params.scales, params.sv, params.mean_bias, params.row_perm,
                                   params.x_q_scratch, params.scale_a_scratch, params.output,
                                   M, n_den, n_mid, n_base, k, params.had_n, params.output_row_stride, out_bf16);
            }
        }
        return hipGetLastError();
    }

    if (use_gemmd) {
        if (base_bits == 4u) {
            return dispatch_srdt_v3_gemmd_prefill<4>(params, bp, had_n_mode, out_bf16, gemmd_sk, stream);
        }
        return dispatch_srdt_v3_gemmd_prefill<3>(params, bp, had_n_mode, out_bf16, gemmd_sk, stream);
    }

    if (use_super64) {
        if (base_bits == 4u) {
            err = dispatch_srdt_v3_super64_prefill<4>(params, bp, had_n_mode, out_bf16, stream);
        } else {
            err = dispatch_srdt_v3_super64_prefill<3>(params, bp, had_n_mode, out_bf16, stream);
        }
        if (err != hipSuccess) return err;
        if (had_n_mode >= 2u) {
            const dim3 epi_grid(n / params.had_n, M, 1u);
            const dim3 epi_block(params.had_n, 1u, 1u);
            hipLaunchKernelGGL(srd_output_unrot_perm_kernel, epi_grid, epi_block, 0, stream,
                               params.tmp_accum_scratch, params.sv, params.mean_bias, params.row_perm,
                               params.output, n, params.had_n, params.output_row_stride, out_bf16);
        }
        return hipGetLastError();
    }

    if (M <= 8u) {
        uint32_t sk = 1u;
        if (M == 1u) {
            const uint32_t n_blocks = (n + 255u) / 256u;
            const uint32_t n_words = k >> 5u;
            while (sk < 8u && n_blocks * sk < 128u && (sk * 2u) <= n_words) {
                sk <<= 1u;
            }
        }
        if (sk > 1u) {
            err = hipMemsetAsync(params.tmp_accum_scratch, 0,
                                 static_cast<size_t>(M) * n * sizeof(float), stream);
            if (err != hipSuccess) return err;
        }
        const dim3 grid((n + 255u) / 256u, sk, M);
        const dim3 block(256u, 1u, 1u);
        const auto* x_i32 = reinterpret_cast<const int32_t*>(params.x_q_scratch);
        if (base_bits == 4u) {
            hipLaunchKernelGGL((srdt_v3_gemv_3band_kernel<4>), grid, block, 0, stream,
                               bp, tp4, params.scales, x_i32, params.scale_a_scratch,
                               params.tmp_accum_scratch, n_den, n_mid, n_base, k, sk);
        } else {
            hipLaunchKernelGGL((srdt_v3_gemv_3band_kernel<3>), grid, block, 0, stream,
                               bp, tp4, params.scales, x_i32, params.scale_a_scratch,
                               params.tmp_accum_scratch, n_den, n_mid, n_base, k, sk);
        }
    } else if (M >= 128u) {
        const dim3 grid((n + 127u) / 128u, (M + 127u) / 128u, 1u);
        const dim3 block(256u, 1u, 1u);
        if (base_bits == 4u) {
            hipLaunchKernelGGL((srdt_v3_wmma_dual_lds_128x128_kernel<4>), grid, block, 0, stream,
                               params.x_q_scratch, params.scale_a_scratch, bp, tp4, params.scales,
                               params.tmp_accum_scratch, M, n_den, n_mid, n_base, k);
        } else {
            hipLaunchKernelGGL((srdt_v3_wmma_dual_lds_128x128_kernel<3>), grid, block, 0, stream,
                               params.x_q_scratch, params.scale_a_scratch, bp, tp4, params.scales,
                               params.tmp_accum_scratch, M, n_den, n_mid, n_base, k);
        }
    } else if (M <= 16u) {
        const dim3 grid((n + 127u) / 128u, 1u, 1u);
        const dim3 block(128u, 1u, 1u);
        if (base_bits == 4u) {
            hipLaunchKernelGGL((srdt_v3_wmma_3band_kernel<4, 1>), grid, block, 0, stream,
                               params.x_q_scratch, params.scale_a_scratch, bp, tp4, params.scales,
                               params.tmp_accum_scratch, M, n_den, n_mid, n_base, k);
        } else {
            hipLaunchKernelGGL((srdt_v3_wmma_3band_kernel<3, 1>), grid, block, 0, stream,
                               params.x_q_scratch, params.scale_a_scratch, bp, tp4, params.scales,
                               params.tmp_accum_scratch, M, n_den, n_mid, n_base, k);
        }
    } else if (M <= 32u) {
        const dim3 grid((n + 127u) / 128u, 1u, 1u);
        const dim3 block(128u, 1u, 1u);
        if (base_bits == 4u) {
            hipLaunchKernelGGL((srdt_v3_wmma_3band_kernel<4, 2>), grid, block, 0, stream,
                               params.x_q_scratch, params.scale_a_scratch, bp, tp4, params.scales,
                               params.tmp_accum_scratch, M, n_den, n_mid, n_base, k);
        } else {
            hipLaunchKernelGGL((srdt_v3_wmma_3band_kernel<3, 2>), grid, block, 0, stream,
                               params.x_q_scratch, params.scale_a_scratch, bp, tp4, params.scales,
                               params.tmp_accum_scratch, M, n_den, n_mid, n_base, k);
        }
    } else {
        const dim3 grid((n + 127u) / 128u, (M + 63u) / 64u, 1u);
        const dim3 block(128u, 1u, 1u);
        if (base_bits == 4u) {
            hipLaunchKernelGGL((srdt_v3_wmma_3band_kernel<4, 4>), grid, block, 0, stream,
                               params.x_q_scratch, params.scale_a_scratch, bp, tp4, params.scales,
                               params.tmp_accum_scratch, M, n_den, n_mid, n_base, k);
        } else {
            hipLaunchKernelGGL((srdt_v3_wmma_3band_kernel<3, 4>), grid, block, 0, stream,
                               params.x_q_scratch, params.scale_a_scratch, bp, tp4, params.scales,
                               params.tmp_accum_scratch, M, n_den, n_mid, n_base, k);
        }
    }
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    if (params.had_n >= 32u) {
        const dim3 epi_grid(n / params.had_n, M, 1u);
        const dim3 epi_block(params.had_n, 1u, 1u);
        hipLaunchKernelGGL(srd_output_unrot_perm_kernel, epi_grid, epi_block, 0, stream,
                           params.tmp_accum_scratch, params.sv, params.mean_bias, params.row_perm,
                           params.output, n, params.had_n, params.output_row_stride, out_bf16);
    } else {
        const dim3 epi_grid((n + 255u) / 256u, M, 1u);
        const dim3 epi_block(256u, 1u, 1u);
        hipLaunchKernelGGL(srdt_v3_output_copy_perm_kernel, epi_grid, epi_block, 0, stream,
                           params.tmp_accum_scratch, params.sv, params.mean_bias, params.row_perm,
                           params.output, n, params.output_row_stride, out_bf16);
    }
    return hipGetLastError();
}

uint32_t srd_launch_count(const SrdLinearParams& params) {
    if (params.rows == 0u) return 0u;
    const uint32_t s1 = params.skip_input_quant ? 0u : 1u;
    if (params.trellis_version == 3u) {
        if (params.rows <= 32u && (params.had_n == 32u || params.had_n <= 1u)) {
            return s1 + 1u;
        }
        if (use_gemmd_prefill(params)) {
            return s1 + (use_gemmd_lds_permute(params) ? 2u : 1u);
        }
        if (use_super64_prefill(params)) {
            const uint32_t total_n_tiles = params.out_features >> 4u;
            const uint32_t n_blocks = (total_n_tiles + 15u) >> 4u;
            const uint32_t full_m_blocks = params.rows / kBlockM;
            const uint32_t tail_rows = params.rows % kBlockM;
            uint32_t gemm_launches = 0u;
            if (full_m_blocks != 0u) {
                const uint32_t parts = super64_launch_parts(full_m_blocks, n_blocks, params.in_features);
                const uint32_t nb_part = (n_blocks + parts - 1u) / parts;
                gemm_launches += (n_blocks + nb_part - 1u) / nb_part;
            }
            if (tail_rows != 0u) {
                gemm_launches += 1u;
            }
            const uint32_t epi = params.had_n > 16u ? 1u : 0u;
            return s1 + 1u + gemm_launches + epi;
        }
        return s1 + 2u;
    }
    const uint32_t epi = params.had_n > 16u ? 1u : 0u;
    if (use_fused_decode_m1(params)) {
        return 1u + epi;
    }
    if (use_gemmd_prefill(params)) {
        return s1 + (use_gemmd_lds_permute(params) ? 2u : 1u);
    }
    if (use_super64_prefill(params)) {
        const uint32_t total_n_tiles = params.out_features >> 4u;
        const uint32_t n_blocks = (total_n_tiles + 15u) >> 4u;
        const uint32_t full_m_blocks = params.rows / kBlockM;
        const uint32_t tail_rows = params.rows % kBlockM;
        uint32_t gemm_launches = 0u;
        if (full_m_blocks != 0u) {
            const uint32_t parts = super64_launch_parts(full_m_blocks, n_blocks, params.in_features);
            const uint32_t nb_part = (n_blocks + parts - 1u) / parts;
            gemm_launches += (n_blocks + nb_part - 1u) / nb_part;
        }
        if (tail_rows != 0u) {
            gemm_launches += 1u;
        }
        return s1 + 1u + gemm_launches + epi;
    }
    return s1 + 1u + epi;
}

hipError_t launch_linear_srd(const SrdLinearParams& params, hipStream_t stream) {
    if (params.trellis_version == 3u) {
        return launch_linear_srdt_v3(params, stream);
    }
    using namespace quantization::srd;
    if (params.rows == 0u) return hipSuccess;
    if (params.input == nullptr || params.output == nullptr || params.scales == nullptr ||
        params.tp_biased == nullptr) {
        return hipErrorInvalidValue;
    }
    if (params.out_features == 0u || params.in_features == 0u ||
        (params.out_features % kSrdTileN) != 0u ||
        (params.in_features % kSrdBlockWeights) != 0u ||
        params.dense_rows > params.out_features ||
        (params.dense_rows % kSrdTileN) != 0u ||
        params.dmode > 1u ||
        !srd_valid_had_k(params.had_k) || !srd_valid_had_n(params.had_n) ||
        (params.in_features % params.had_k) != 0u ||
        (params.out_features % params.had_n) != 0u) {
        return hipErrorInvalidValue;
    }
    if (params.dense_rows < params.out_features && params.codes == nullptr) {
        return hipErrorInvalidValue;
    }
    if (params.dense_rows > 0u && params.dense_codes == nullptr) {
        return hipErrorInvalidValue;
    }
    const SrdInputMode input_mode = effective_input_mode(params);
    if ((input_mode == SrdInputMode::Swiglu || input_mode == SrdInputMode::AttnGate ||
         input_mode == SrdInputMode::GdnNormGate) &&
        params.swiglu_up == nullptr) {
        return hipErrorInvalidValue;
    }
    if (input_mode == SrdInputMode::GdnNormGate &&
        (params.gdn_norm_weight == nullptr || (params.in_features & 127u) != 0u)) {
        return hipErrorInvalidValue;
    }
    if (input_mode == SrdInputMode::RmsNorm &&
        (params.rows != 1u || params.in_features > kFusedM1SmallKMax ||
         (params.in_features & 127u) != 0u || params.gdn_norm_weight == nullptr ||
         params.skip_input_quant)) {
        return hipErrorInvalidValue;
    }
    const bool has_swiglu_perm =
        params.swiglu_gate_perm != nullptr || params.swiglu_up_perm != nullptr;
    if (has_swiglu_perm &&
        (input_mode != SrdInputMode::Swiglu || params.in_features > 20480u ||
         (params.in_features & 7u) != 0u ||
         static_cast<uint64_t>(params.in_features) * sizeof(uint16_t) > 64512ull)) {
        return hipErrorInvalidValue;
    }
    if (params.gdn_z_perm != nullptr &&
        (input_mode != SrdInputMode::GdnNormGate || params.in_features > 6144u ||
         (params.in_features & 127u) != 0u ||
         static_cast<uint64_t>(params.in_features) * sizeof(uint16_t) > 64512ull)) {
        return hipErrorInvalidValue;
    }
    if (params.residual_add_input != nullptr &&
        (!use_fused_decode_m1(params) || params.had_n > 16u ||
         params.output_dtype != SrdOutputDType::BF16)) {
        return hipErrorInvalidValue;
    }

    const bool gemmd_no_tmp = !use_fused_decode_m1(params) && use_gemmd_prefill(params);
    const uint32_t had_n_mode =
        (params.had_n <= 1u) ? 0u : ((params.had_n == 16u) ? 1u : ((params.had_n == 32u) ? 2u : 3u));
    if (had_n_mode >= 2u && !gemmd_no_tmp && params.tmp_accum_scratch == nullptr) {
        return hipErrorInvalidValue;
    }

    const uint32_t dense_tiles = params.dense_rows >> 4u;
    const bool out_bf16 = params.output_dtype == SrdOutputDType::BF16;

    if (use_fused_decode_m1(params)) {
        if (params.dmode == 0u) {
            dispatch_fused_decode_m1<0>(params, dense_tiles, had_n_mode, out_bf16, stream);
        } else {
            dispatch_fused_decode_m1<1>(params, dense_tiles, had_n_mode, out_bf16, stream);
        }
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;
    } else {
        if (params.x_q_scratch == nullptr || params.scale_a_scratch == nullptr) {
            return hipErrorInvalidValue;
        }
        const bool gemmd = use_gemmd_prefill(params);
        const bool super64 = !gemmd && use_super64_prefill(params);
        const GemmdSplitKPlan gemmd_sk =
            gemmd ? choose_gemmd_splitk(params, use_gemmd_lds_permute(params), out_bf16) : GemmdSplitKPlan{};
        const WmmaSplitKPlan wmma_sk =
            (!gemmd && !super64 && params.rows > 8u) ? choose_wmma_splitk(params, had_n_mode) : WmmaSplitKPlan{};
        uint32_t* ctl_ptr = nullptr;
        uint32_t ctl_words = 0u;
        if (gemmd) {
            ctl_ptr = params.gemmd_ctl_scratch;
            ctl_words = (params.out_features / kGemmdBN) * 3u + gemmd_sk.flag_words;
        } else if (wmma_sk.sk >= 2u) {
            ctl_ptr = wmma_sk.sk_flags;
            ctl_words = wmma_sk.flag_words;
        }

        hipError_t err = hipSuccess;
        if (!params.skip_input_quant) {
            if (has_swiglu_perm) {
                const auto* gate_u16 = static_cast<const uint16_t*>(params.input);
                const auto* up_u16 = static_cast<const uint16_t*>(params.swiglu_up);
                const dim3 s1_grid(params.rows, 1u, 1u);
                const size_t lds_bytes = static_cast<size_t>(params.in_features) * sizeof(uint16_t);
                if (params.in_features <= 6144u) {
                    hipLaunchKernelGGL((srd_input_rotate_quant_swiglu_perm_kernel<512, 3>),
                                       s1_grid, dim3(512u, 1u, 1u), lds_bytes, stream,
                                       gate_u16, up_u16, params.swiglu_gate_perm, params.swiglu_up_perm,
                                       params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                                       ctl_ptr, ctl_words, params.in_features, params.had_k,
                                       params.input_row_stride, params.swiglu_up_row_stride,
                                       params.swiglu_bf16_intermediate);
                } else {
                    hipLaunchKernelGGL((srd_input_rotate_quant_swiglu_perm_kernel<1024, 5>),
                                       s1_grid, dim3(1024u, 1u, 1u), lds_bytes, stream,
                                       gate_u16, up_u16, params.swiglu_gate_perm, params.swiglu_up_perm,
                                       params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                                       ctl_ptr, ctl_words, params.in_features, params.had_k,
                                       params.input_row_stride, params.swiglu_up_row_stride,
                                       params.swiglu_bf16_intermediate);
                }
            } else if (input_mode == SrdInputMode::Swiglu) {
                dispatch_input_rotate_quant<1>(params, ctl_ptr, ctl_words, stream);
            } else if (input_mode == SrdInputMode::AttnGate) {
                dispatch_input_rotate_quant<2>(params, ctl_ptr, ctl_words, stream);
            } else if (params.gdn_z_perm != nullptr) {
                const auto* aux_u16 = static_cast<const uint16_t*>(params.swiglu_up);
                const dim3 s1_grid(params.rows, 1u, 1u);
                const size_t lds_bytes = static_cast<size_t>(params.in_features) * sizeof(uint16_t);
                hipLaunchKernelGGL((srd_input_rotate_quant_gdn_perm_kernel<512, 3>),
                                   s1_grid, dim3(512u, 1u, 1u), lds_bytes, stream,
                                   params.input, aux_u16, params.gdn_z_perm,
                                   params.gdn_norm_weight, params.gdn_norm_eps,
                                   params.su, params.act_mu, params.x_q_scratch, params.scale_a_scratch,
                                   ctl_ptr, ctl_words, params.in_features, params.had_k,
                                   params.input_row_stride, params.swiglu_up_row_stride,
                                   params.swiglu_bf16_intermediate);
            } else if (input_mode == SrdInputMode::GdnNormGate) {
                dispatch_input_rotate_quant<3>(params, ctl_ptr, ctl_words, stream);
            } else {
                dispatch_input_rotate_quant<0>(params, ctl_ptr, ctl_words, stream);
            }
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        }

        if (params.rows <= 8u) {
            if (params.dmode == 0u) {
                dispatch_decode_m<0, 8>(params, dense_tiles, had_n_mode, out_bf16, stream);
            } else {
                dispatch_decode_m<1, 8>(params, dense_tiles, had_n_mode, out_bf16, stream);
            }
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        } else if (gemmd) {
            if (params.dmode == 0u) {
                err = dispatch_gemmd_prefill<0>(params, dense_tiles, had_n_mode, out_bf16, gemmd_sk, stream);
            } else {
                err = dispatch_gemmd_prefill<1>(params, dense_tiles, had_n_mode, out_bf16, gemmd_sk, stream);
            }
            if (err != hipSuccess) return err;
        } else if (super64) {
            if (params.dmode == 0u) {
                err = dispatch_super64_prefill<0>(params, dense_tiles, had_n_mode, out_bf16, stream);
            } else {
                err = dispatch_super64_prefill<1>(params, dense_tiles, had_n_mode, out_bf16, stream);
            }
            if (err != hipSuccess) return err;
        } else {
            if (params.dmode == 0u) {
                dispatch_wmma_m<0>(params, dense_tiles, had_n_mode, out_bf16, wmma_sk, stream);
            } else {
                dispatch_wmma_m<1>(params, dense_tiles, had_n_mode, out_bf16, wmma_sk, stream);
            }
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
    }

    if (had_n_mode >= 2u && !gemmd_no_tmp) {
        const dim3 epi_grid(params.out_features / params.had_n, params.rows, 1u);
        const dim3 epi_block(params.had_n, 1u, 1u);
        hipLaunchKernelGGL(srd_output_unrot_perm_kernel, epi_grid, epi_block, 0, stream,
                           params.tmp_accum_scratch, params.sv, params.mean_bias, params.row_perm, params.output,
                           params.out_features, params.had_n, params.output_row_stride, out_bf16);
    }

    return hipGetLastError();
}

hipError_t launch_srd_norm_rotate_quant_multi(const SrdMultiNormParams& p, hipStream_t stream) {
    constexpr uint32_t kMultiNormMaxK = 8192u;
    if (p.rows == 0u) return hipSuccess;
    if (p.input_a == nullptr || p.norm_weight == nullptr ||
        p.plane_count == 0u || p.plane_count > 3u ||
        p.features == 0u || p.features > kMultiNormMaxK || (p.features & 127u) != 0u ||
        p.a_row_stride < p.features) {
        return hipErrorInvalidValue;
    }
    if (p.post_norm_weight != nullptr && p.input_b == nullptr) {
        return hipErrorInvalidValue;
    }
    if (p.input_b != nullptr && p.b_row_stride < p.features) {
        return hipErrorInvalidValue;
    }
    if (p.b_row_perm != nullptr &&
        (p.input_b == nullptr || static_cast<uint64_t>(p.features) * sizeof(uint16_t) > 64512ull)) {
        return hipErrorInvalidValue;
    }
    if (p.residual_output != nullptr && p.residual_row_stride < p.features) {
        return hipErrorInvalidValue;
    }
    if (p.norm_output != nullptr && p.norm_out_row_stride < p.features) {
        return hipErrorInvalidValue;
    }
    for (uint32_t i = 0u; i < p.plane_count; ++i) {
        if (p.planes[i].x_q == nullptr || p.planes[i].scale_a == nullptr) {
            return hipErrorInvalidValue;
        }
    }
    const auto* a16 = static_cast<const uint16_t*>(p.input_a);
    const auto* b16 = static_cast<const uint16_t*>(p.input_b);
    auto* r16 = static_cast<uint16_t*>(p.residual_output);
    auto* no16 = static_cast<uint16_t*>(p.norm_output);
    const dim3 grid(p.rows, 1u, 1u);
    const size_t lds_bytes =
        (p.b_row_perm != nullptr) ? static_cast<size_t>(p.features) * sizeof(uint16_t) : 0u;

    auto dispatch_arch = [&](auto threads_tag, auto iters_tag, auto has_res_tag, auto has_perm_tag, auto has_post_tag) {
        constexpr int kThr = decltype(threads_tag)::value;
        constexpr int kIt = decltype(iters_tag)::value;
        constexpr bool kHasRes = decltype(has_res_tag)::value;
        constexpr bool kHasPerm = decltype(has_perm_tag)::value;
        constexpr bool kHasPost = decltype(has_post_tag)::value;
        const dim3 block(static_cast<uint32_t>(kThr), 1u, 1u);
        if (p.plane_count == 1u) {
            hipLaunchKernelGGL(
                (srd_norm_rotate_quant_multi_kernel<kThr, kIt, 1, kHasRes, kHasPerm, kHasPost>),
                grid, block, lds_bytes, stream,
                a16, b16, p.b_row_perm, r16, p.post_norm_weight, p.post_eps, p.norm_weight, no16, p.eps,
                p.a_row_stride, p.b_row_stride, p.residual_row_stride, p.norm_out_row_stride,
                p.features,
                p.planes[0].su, p.planes[0].act_mu, p.planes[0].had_k, p.planes[0].x_q, p.planes[0].scale_a,
                nullptr, nullptr, 1u, nullptr, nullptr,
                nullptr, nullptr, 1u, nullptr, nullptr,
                p.reset_ctl, p.reset_ctl_words);
        } else if (p.plane_count == 2u) {
            hipLaunchKernelGGL(
                (srd_norm_rotate_quant_multi_kernel<kThr, kIt, 2, kHasRes, kHasPerm, kHasPost>),
                grid, block, lds_bytes, stream,
                a16, b16, p.b_row_perm, r16, p.post_norm_weight, p.post_eps, p.norm_weight, no16, p.eps,
                p.a_row_stride, p.b_row_stride, p.residual_row_stride, p.norm_out_row_stride,
                p.features,
                p.planes[0].su, p.planes[0].act_mu, p.planes[0].had_k, p.planes[0].x_q, p.planes[0].scale_a,
                p.planes[1].su, p.planes[1].act_mu, p.planes[1].had_k, p.planes[1].x_q, p.planes[1].scale_a,
                nullptr, nullptr, 1u, nullptr, nullptr,
                p.reset_ctl, p.reset_ctl_words);
        } else {
            hipLaunchKernelGGL(
                (srd_norm_rotate_quant_multi_kernel<kThr, kIt, 3, kHasRes, kHasPerm, kHasPost>),
                grid, block, lds_bytes, stream,
                a16, b16, p.b_row_perm, r16, p.post_norm_weight, p.post_eps, p.norm_weight, no16, p.eps,
                p.a_row_stride, p.b_row_stride, p.residual_row_stride, p.norm_out_row_stride,
                p.features,
                p.planes[0].su, p.planes[0].act_mu, p.planes[0].had_k, p.planes[0].x_q, p.planes[0].scale_a,
                p.planes[1].su, p.planes[1].act_mu, p.planes[1].had_k, p.planes[1].x_q, p.planes[1].scale_a,
                p.planes[2].su, p.planes[2].act_mu, p.planes[2].had_k, p.planes[2].x_q, p.planes[2].scale_a,
                p.reset_ctl, p.reset_ctl_words);
        }
    };

    auto dispatch_flags = [&](auto threads_tag, auto iters_tag) {
        if (p.input_b != nullptr) {
            if (p.post_norm_weight != nullptr) {
                if (p.b_row_perm != nullptr) {
                    dispatch_arch(threads_tag, iters_tag, std::true_type{}, std::true_type{}, std::true_type{});
                } else {
                    dispatch_arch(threads_tag, iters_tag, std::true_type{}, std::false_type{}, std::true_type{});
                }
            } else {
                if (p.b_row_perm != nullptr) {
                    dispatch_arch(threads_tag, iters_tag, std::true_type{}, std::true_type{}, std::false_type{});
                } else {
                    dispatch_arch(threads_tag, iters_tag, std::true_type{}, std::false_type{}, std::false_type{});
                }
            }
        } else {
            dispatch_arch(threads_tag, iters_tag, std::false_type{}, std::false_type{}, std::false_type{});
        }
    };

    if (p.features <= 6144u) {
        dispatch_flags(std::integral_constant<int, 256>{}, std::integral_constant<int, 6>{});
    } else {
        dispatch_flags(std::integral_constant<int, 512>{}, std::integral_constant<int, 4>{});
    }
    return hipGetLastError();
}

hipError_t launch_srd_input_rotate_quant(const SrdLinearParams& params, hipStream_t stream) {
    using namespace quantization::srd;
    if (params.rows == 0u) return hipSuccess;
    if (params.input == nullptr || params.x_q_scratch == nullptr || params.scale_a_scratch == nullptr ||
        params.in_features == 0u || (params.in_features % kSrdBlockWeights) != 0u ||
        !srd_valid_had_k(params.had_k) || (params.in_features % params.had_k) != 0u) {
        return hipErrorInvalidValue;
    }
    if (params.two_pass_h128 &&
        (params.had_k != 128u || static_cast<uint64_t>(params.in_features) * sizeof(uint16_t) > 64512ull)) {
        return hipErrorInvalidValue;
    }
    const SrdInputMode input_mode = effective_input_mode(params);
    if ((input_mode == SrdInputMode::Swiglu || input_mode == SrdInputMode::AttnGate ||
         input_mode == SrdInputMode::GdnNormGate) &&
        params.swiglu_up == nullptr) {
        return hipErrorInvalidValue;
    }
    if (input_mode == SrdInputMode::Swiglu) {
        dispatch_input_rotate_quant<1>(params, nullptr, 0u, stream);
    } else if (input_mode == SrdInputMode::AttnGate) {
        dispatch_input_rotate_quant<2>(params, nullptr, 0u, stream);
    } else if (input_mode == SrdInputMode::GdnNormGate) {
        dispatch_input_rotate_quant<3>(params, nullptr, 0u, stream);
    } else {
        dispatch_input_rotate_quant<0>(params, nullptr, 0u, stream);
    }
    return hipGetLastError();
}

hipError_t launch_srdt_v3_decode_multi(const SrdtV3DecodeMultiParams& p, hipStream_t stream) {
    using namespace quantization::srd;
    if (p.rows == 0u) return hipSuccess;
    if (p.rows > 32u || p.x_q == nullptr || p.scale_a == nullptr || p.tp_biased == nullptr ||
        p.in_features == 0u || (p.in_features % kSrdBlockWeights) != 0u ||
        (p.base_bits != 3u && p.base_bits != 4u) ||
        p.proj_count < 2u || p.proj_count > 4u) {
        return hipErrorInvalidValue;
    }
    SrdtV3DecodeProjArg args[4]{};
    uint32_t total_blocks = 0u;
    for (uint32_t i = 0u; i < p.proj_count; ++i) {
        const auto& pr = p.projs[i];
        if (pr.codes == nullptr || pr.scales == nullptr || pr.output == nullptr ||
            pr.out_features == 0u || (pr.out_features % kSrdtV3TileN) != 0u ||
            (pr.dense_rows % kSrdtV3TileN) != 0u ||
            (pr.mid_rows % kSrdtV3TileN) != 0u ||
            (pr.base_rows % kSrdtV3TileN) != 0u ||
            pr.dense_rows + pr.mid_rows + pr.base_rows != pr.out_features ||
            (pr.had_n != 32u && pr.had_n > 1u) ||
            pr.output_row_stride < pr.out_features) {
            return hipErrorInvalidValue;
        }
        args[i].bp = unpack_srdt_v3_ptrs(
            pr.codes, p.in_features, pr.dense_rows, pr.mid_rows, pr.base_rows, p.base_bits);
        args[i].row_scales_fp16 = pr.scales;
        args[i].sv = pr.sv;
        args[i].mean_bias = pr.mean_bias;
        args[i].row_perm = pr.row_perm;
        args[i].output = pr.output;
        args[i].n_den = pr.dense_rows;
        args[i].n_mid = pr.mid_rows;
        args[i].n_base = pr.base_rows;
        args[i].had_n = pr.had_n;
        args[i].output_row_stride = pr.output_row_stride;
        total_blocks += (pr.out_features >> 5u);
        args[i].block_end = total_blocks;
        args[i].out_bf16 = (pr.output_dtype == SrdOutputDType::BF16) ? 1u : 0u;
    }
    const dim3 block(256u, 1u, 1u);
    const auto* tp4 = reinterpret_cast<const uint32_t*>(p.tp_biased);
    if (p.rows <= 4u) {
        const dim3 grid(total_blocks, p.rows, 1u);
        const auto* x_i32 = reinterpret_cast<const int32_t*>(p.x_q);
        if (p.base_bits == 4u) {
            if (p.proj_count == 2u) {
                hipLaunchKernelGGL((srdt_v3_decode_m1_kcoop_multi_kernel<4, 2>), grid, block, 0, stream,
                                   tp4, x_i32, p.scale_a, p.in_features,
                                   args[0], args[1], args[2], args[3]);
            } else if (p.proj_count == 3u) {
                hipLaunchKernelGGL((srdt_v3_decode_m1_kcoop_multi_kernel<4, 3>), grid, block, 0, stream,
                                   tp4, x_i32, p.scale_a, p.in_features,
                                   args[0], args[1], args[2], args[3]);
            } else {
                hipLaunchKernelGGL((srdt_v3_decode_m1_kcoop_multi_kernel<4, 4>), grid, block, 0, stream,
                                   tp4, x_i32, p.scale_a, p.in_features,
                                   args[0], args[1], args[2], args[3]);
            }
        } else {
            if (p.proj_count == 2u) {
                hipLaunchKernelGGL((srdt_v3_decode_m1_kcoop_multi_kernel<3, 2>), grid, block, 0, stream,
                                   tp4, x_i32, p.scale_a, p.in_features,
                                   args[0], args[1], args[2], args[3]);
            } else if (p.proj_count == 3u) {
                hipLaunchKernelGGL((srdt_v3_decode_m1_kcoop_multi_kernel<3, 3>), grid, block, 0, stream,
                                   tp4, x_i32, p.scale_a, p.in_features,
                                   args[0], args[1], args[2], args[3]);
            } else {
                hipLaunchKernelGGL((srdt_v3_decode_m1_kcoop_multi_kernel<3, 4>), grid, block, 0, stream,
                                   tp4, x_i32, p.scale_a, p.in_features,
                                   args[0], args[1], args[2], args[3]);
            }
        }
        return hipGetLastError();
    }

    const dim3 grid(total_blocks, 1u, 1u);
    auto launch_wmma_multi = [&](auto base_tag, auto mt_tag) {
        constexpr int kBase = decltype(base_tag)::value;
        constexpr int kMt = decltype(mt_tag)::value;
        if (p.proj_count == 2u) {
            hipLaunchKernelGGL((srdt_v3_wmma_kcoop_multi_kernel<kBase, 2, kMt>), grid, block, 0, stream,
                               tp4, p.x_q, p.scale_a, p.rows, p.in_features,
                               args[0], args[1], args[2], args[3]);
        } else if (p.proj_count == 3u) {
            hipLaunchKernelGGL((srdt_v3_wmma_kcoop_multi_kernel<kBase, 3, kMt>), grid, block, 0, stream,
                               tp4, p.x_q, p.scale_a, p.rows, p.in_features,
                               args[0], args[1], args[2], args[3]);
        } else {
            hipLaunchKernelGGL((srdt_v3_wmma_kcoop_multi_kernel<kBase, 4, kMt>), grid, block, 0, stream,
                               tp4, p.x_q, p.scale_a, p.rows, p.in_features,
                               args[0], args[1], args[2], args[3]);
        }
    };
    if (p.rows <= 16u) {
        if (p.base_bits == 4u) launch_wmma_multi(std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
        else launch_wmma_multi(std::integral_constant<int, 3>{}, std::integral_constant<int, 1>{});
    } else {
        if (p.base_bits == 4u) launch_wmma_multi(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
        else launch_wmma_multi(std::integral_constant<int, 3>{}, std::integral_constant<int, 2>{});
    }
    return hipGetLastError();
}


hipError_t launch_srd_norm_decode_m1_multi(const SrdM1MultiParams& p, hipStream_t stream) {
    using namespace quantization::srd;
    if (p.input_a == nullptr || p.norm_weight == nullptr || p.tp_biased == nullptr ||
        p.proj_count < 2u || p.proj_count > 3u ||
        p.in_features == 0u || p.in_features > kFusedM1SmallKMax ||
        (p.in_features & 127u) != 0u || p.dmode > 1u) {
        return hipErrorInvalidValue;
    }
    SrdM1MultiKernelProj kp[3]{};
    uint32_t sum_tiles = 0u;
    for (uint32_t i = 0u; i < p.proj_count; ++i) {
        const auto& pr = p.projs[i];
        if (pr.output == nullptr || pr.scales == nullptr ||
            pr.out_features == 0u || (pr.out_features % kSrdTileN) != 0u ||
            (pr.out_features >> 4u) > 0xFFFFu ||
            pr.dense_rows > pr.out_features || (pr.dense_rows % kSrdTileN) != 0u ||
            !srd_valid_had_k(pr.had_k) || !srd_valid_had_n(pr.had_n) ||
            pr.had_n > 16u || (p.in_features % pr.had_k) != 0u ||
            (pr.out_features % pr.had_n) != 0u) {
            return hipErrorInvalidValue;
        }
        if (pr.dense_rows < pr.out_features && pr.codes == nullptr) return hipErrorInvalidValue;
        if (pr.dense_rows > 0u && pr.dense_codes == nullptr) return hipErrorInvalidValue;
        kp[i].codes = static_cast<const uint4*>(pr.codes);
        kp[i].dense_codes = static_cast<const uint4*>(pr.dense_codes);
        kp[i].scales = pr.scales;
        kp[i].su = pr.su;
        kp[i].sv = pr.sv;
        kp[i].act_mu = pr.act_mu;
        kp[i].mean_bias = pr.mean_bias;
        kp[i].row_perm = pr.row_perm;
        kp[i].output = pr.output;
        kp[i].tiles_packed = ((pr.out_features >> 4u) & 0xFFFFu) | (((pr.dense_rows >> 4u) & 0xFFFFu) << 16u);
        kp[i].flags = (pr.had_k & 0xFFFFu) |
                      (((pr.had_n <= 1u) ? 0u : 1u) << 16u) |
                      ((pr.output_dtype == SrdOutputDType::BF16 ? 1u : 0u) << 17u);
        sum_tiles += (pr.out_features >> 4u);
    }
    const uint32_t grid_x = sum_tiles < 128u ? sum_tiles : 128u;
    const dim3 grid(grid_x, 1u, 1u);
    const dim3 block(512u, 1u, 1u);
    const auto* a16 = static_cast<const uint16_t*>(p.input_a);
    const auto* b16 = static_cast<const uint16_t*>(p.input_b);
    auto* r16 = static_cast<uint16_t*>(p.residual_output);
    auto* no16 = static_cast<uint16_t*>(p.norm_output);
    const auto* tp = reinterpret_cast<const uint32_t*>(p.tp_biased);

    if (p.dmode == 0u) {
        if (p.proj_count == 2u) {
            hipLaunchKernelGGL((srd_fused_decode_m1_multi_kernel<0, 2>), grid, block, 0, stream,
                               a16, b16, r16, p.norm_weight, no16, p.eps, tp, p.in_features,
                               kp[0], kp[1], kp[2]);
        } else {
            hipLaunchKernelGGL((srd_fused_decode_m1_multi_kernel<0, 3>), grid, block, 0, stream,
                               a16, b16, r16, p.norm_weight, no16, p.eps, tp, p.in_features,
                               kp[0], kp[1], kp[2]);
        }
    } else {
        if (p.proj_count == 2u) {
            hipLaunchKernelGGL((srd_fused_decode_m1_multi_kernel<1, 2>), grid, block, 0, stream,
                               a16, b16, r16, p.norm_weight, no16, p.eps, tp, p.in_features,
                               kp[0], kp[1], kp[2]);
        } else {
            hipLaunchKernelGGL((srd_fused_decode_m1_multi_kernel<1, 3>), grid, block, 0, stream,
                               a16, b16, r16, p.norm_weight, no16, p.eps, tp, p.in_features,
                               kp[0], kp[1], kp[2]);
        }
    }
    return hipGetLastError();
}

}
