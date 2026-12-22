#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using WmmaBf16Frag = short __attribute__((ext_vector_type(8)));
using WmmaFp8Frag = std::int32_t __attribute__((ext_vector_type(2)));
using WmmaInt8Frag = std::int32_t __attribute__((ext_vector_type(2)));
using WmmaF32Accum = float __attribute__((ext_vector_type(8)));
using WmmaI32Accum = std::int32_t __attribute__((ext_vector_type(8)));
using Half2 = _Float16 __attribute__((ext_vector_type(2)));

#define HIP_CHECK(expr)                                                             \
    do {                                                                            \
        hipError_t err__ = (expr);                                                  \
        if (err__ != hipSuccess) {                                                  \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d\n",                    \
                         static_cast<int>(err__), hipGetErrorString(err__),         \
                         __FILE__, __LINE__);                                       \
            std::exit(2);                                                           \
        }                                                                           \
    } while (0)

__global__ void k_empty(std::uint32_t* sink) {
    if (threadIdx.x == 0xFFFFFFFFu) {
        sink[0] = 1u;
    }
}

__global__ void k_stream_read(const uint4* __restrict__ src, std::size_t n_vec, std::uint32_t* sink) {
    std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::uint32_t acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    for (std::size_t i = tid; i < n_vec; i += stride) {
        uint4 v = src[i];
        acc0 ^= v.x;
        acc1 ^= v.y;
        acc2 ^= v.z;
        acc3 ^= v.w;
    }
    std::uint32_t out = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (out == 0xDEADBEEFu) {
        sink[tid & 255u] = out;
    }
}

__global__ void k_stream_write(uint4* __restrict__ dst, std::size_t n_vec, std::uint32_t val) {
    std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    uint4 v = make_uint4(val, val + 1u, val + 2u, val + 3u);
    for (std::size_t i = tid; i < n_vec; i += stride) {
        dst[i] = v;
    }
}

__global__ void k_stream_copy(const uint4* __restrict__ src, uint4* __restrict__ dst, std::size_t n_vec) {
    std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = tid; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_cache_read(const uint4* __restrict__ src, std::uint32_t mask, int reps, std::uint32_t* sink) {
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t stride = gridDim.x * blockDim.x;
    std::uint32_t acc = 0u;
    std::uint32_t idx = tid & mask;
    for (int r = 0; r < reps; ++r) {
        uint4 v0 = src[idx];
        idx = (idx + stride) & mask;
        uint4 v1 = src[idx];
        idx = (idx + stride) & mask;
        uint4 v2 = src[idx];
        idx = (idx + stride) & mask;
        uint4 v3 = src[idx];
        idx = (idx + stride) & mask;
        acc ^= (v0.x ^ v1.y ^ v2.z ^ v3.w);
    }
    if (acc == 0xCAFEBABEu) {
        sink[tid & 255u] = acc;
    }
}

__global__ void k_l1_read(const uint4* __restrict__ src, std::uint32_t mask, int reps, std::uint32_t* sink) {
    std::uint32_t local_tid = threadIdx.x;
    std::uint32_t acc = 0u;
    std::uint32_t idx = local_tid & mask;
    for (int r = 0; r < reps; ++r) {
        uint4 v0 = src[idx];
        idx = (idx + blockDim.x) & mask;
        uint4 v1 = src[idx];
        idx = (idx + blockDim.x) & mask;
        uint4 v2 = src[idx];
        idx = (idx + blockDim.x) & mask;
        uint4 v3 = src[idx];
        idx = (idx + blockDim.x) & mask;
        acc ^= (v0.x ^ v1.y ^ v2.z ^ v3.w);
    }
    if (acc == 0xCAFEBABEu) {
        sink[local_tid & 255u] = acc;
    }
}

__global__ void k_ptr_chase(const std::uint32_t* __restrict__ next_arr, int hops, std::uint32_t* sink) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    std::uint32_t cur = 0u;
    for (int i = 0; i < hops; ++i) {
        cur = next_arr[cur];
    }
    sink[0] = cur;
}

__global__ void k_lds_bw(int reps, int write_flag, std::uint32_t* sink) {
    __shared__ uint4 smem[1024];
    std::uint32_t tid = threadIdx.x;
    for (std::uint32_t i = tid; i < 1024u; i += blockDim.x) {
        smem[i] = make_uint4(i, i + 1u, i + 2u, i + 3u);
    }
    __syncthreads();
    uint4 a0 = make_uint4(0, 0, 0, 0);
    uint4 a1 = make_uint4(0, 0, 0, 0);
    std::uint32_t idx0 = tid;
    std::uint32_t idx1 = (tid + 256u) & 1023u;
    for (int r = 0; r < reps; ++r) {
        std::uint32_t r_off = static_cast<std::uint32_t>(r * 16);
        #pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            uint4 v0 = smem[(idx0 + r_off + static_cast<std::uint32_t>(k * 32)) & 1023u];
            uint4 v1 = smem[(idx1 + r_off + static_cast<std::uint32_t>(k * 32)) & 1023u];
            a0.x ^= v0.x; a0.y ^= v0.y; a0.z ^= v0.z; a0.w ^= v0.w;
            a1.x ^= v1.x; a1.y ^= v1.y; a1.z ^= v1.z; a1.w ^= v1.w;
        }
    }
    if (write_flag) {
        sink[tid & 255u] = a0.x ^ a0.y ^ a0.z ^ a0.w ^ a1.x ^ a1.y ^ a1.z ^ a1.w;
    }
}

__global__ void k_lds_bank_stride(std::uint32_t stride, int reps, std::uint32_t* sink) {
    __shared__ std::uint32_t smem[4096];
    std::uint32_t tid = threadIdx.x;
    for (std::uint32_t i = tid; i < 4096u; i += blockDim.x) {
        smem[i] = (i * 2654435761u) ^ 0x5A5A5A5Au;
    }
    __syncthreads();
    std::uint32_t lane = tid & 31u;
    std::uint32_t base = (lane * stride) & 4095u;
    std::uint32_t acc = 0u;
    for (int r = 0; r < reps; ++r) {
        #pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            std::uint32_t idx = (base + static_cast<std::uint32_t>(k * 32) + (acc & 1u)) & 4095u;
            acc ^= smem[idx];
        }
    }
    if (acc == 0xDEADBEEFu) {
        sink[tid & 255u] = acc;
    }
}

__global__ void k_valu_fp32(int iters, float b, int write_flag, float* sink) {
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 1.0001f + static_cast<float>(tid & 31u) * 1e-4f;
    float c0 = a, c1 = a + 0.1f, c2 = a + 0.2f, c3 = a + 0.3f;
    float c4 = a + 0.4f, c5 = a + 0.5f, c6 = a + 0.6f, c7 = a + 0.7f;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            c0 = fmaf(c0, b, a);
            c1 = fmaf(c1, b, a);
            c2 = fmaf(c2, b, a);
            c3 = fmaf(c3, b, a);
            c4 = fmaf(c4, b, a);
            c5 = fmaf(c5, b, a);
            c6 = fmaf(c6, b, a);
            c7 = fmaf(c7, b, a);
        }
    }
    if (write_flag) {
        sink[tid & 255u] = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
    }
}

__global__ void k_valu_fp16(int iters, float b_in, int write_flag, float* sink) {
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    _Float16 h = static_cast<_Float16>(1.0005f + static_cast<float>(tid & 15u) * 1e-3f);
    _Float16 s = static_cast<_Float16>(b_in);
    Half2 a = {h, static_cast<_Float16>(h + static_cast<_Float16>(0.001f))};
    Half2 b = {s, s};
    Half2 c0 = a, c1 = a + b, c2 = a - b, c3 = a + a;
    Half2 c4 = c1 + a, c5 = c2 + a, c6 = c3 + b, c7 = c1 + c2;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            c0 = c0 * b + a;
            c1 = c1 * b + a;
            c2 = c2 * b + a;
            c3 = c3 * b + a;
            c4 = c4 * b + a;
            c5 = c5 * b + a;
            c6 = c6 * b + a;
            c7 = c7 * b + a;
        }
    }
    if (write_flag) {
        Half2 sum = c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7;
        sink[tid & 255u] = static_cast<float>(sum[0]) + static_cast<float>(sum[1]);
    }
}

__global__ void k_valu_mul24(int iters, std::uint32_t b, int write_flag, std::uint32_t* sink) {
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    std::uint32_t a = (tid & 0xFFFFu) | 1u;
    std::uint32_t c0 = a, c1 = a + 3u, c2 = a + 5u, c3 = a + 7u;
    std::uint32_t c4 = a + 11u, c5 = a + 13u, c6 = a + 17u, c7 = a + 19u;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            c0 = __umul24(c0, b) + a;
            c1 = __umul24(c1, b) + a;
            c2 = __umul24(c2, b) + a;
            c3 = __umul24(c3, b) + a;
            c4 = __umul24(c4, b) + a;
            c5 = __umul24(c5, b) + a;
            c6 = __umul24(c6, b) + a;
            c7 = __umul24(c7, b) + a;
        }
    }
    if (write_flag) {
        sink[tid & 255u] = c0 ^ c1 ^ c2 ^ c3 ^ c4 ^ c5 ^ c6 ^ c7;
    }
}

__global__ void k_wmma_bf16(int iters, float* sink) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    short v = static_cast<short>(0x3F80 + (tid & 7u));
    WmmaBf16Frag a = {v, v, v, v, v, v, v, v};
    WmmaBf16Frag b = {v, v, v, v, v, v, v, v};
    WmmaF32Accum c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    WmmaF32Accum c1 = c0, c2 = c0, c3 = c0;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c3);
        }
    }
    float out = c0[0] + c1[0] + c2[0] + c3[0];
    if (out == -123456.0f) {
        sink[tid & 255u] = out;
    }
#else
    (void)iters;
    (void)sink;
#endif
}

__global__ void k_wmma_fp8(int iters, float* sink) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    std::int32_t p = static_cast<std::int32_t>(0x38383838u + (tid & 3u));
    WmmaFp8Frag a = {p, p};
    WmmaFp8Frag b = {p, p};
    WmmaF32Accum c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    WmmaF32Accum c1 = c0, c2 = c0, c3 = c0;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c3);
        }
    }
    float out = c0[0] + c1[0] + c2[0] + c3[0];
    if (out == -123456.0f) {
        sink[tid & 255u] = out;
    }
#else
    (void)iters;
    (void)sink;
#endif
}

__global__ void k_wmma_i8(int iters, std::uint32_t* sink) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    std::int32_t p = static_cast<std::int32_t>(0x01020304u + (tid & 7u));
    WmmaInt8Frag a = {p, p};
    WmmaInt8Frag b = {p, p};
    WmmaI32Accum c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    WmmaI32Accum c1 = c0, c2 = c0, c3 = c0;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            c0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c0, false);
            c1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c1, false);
            c2 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c2, false);
            c3 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c3, false);
        }
    }
    std::uint32_t out = static_cast<std::uint32_t>(c0[0] ^ c1[0] ^ c2[0] ^ c3[0]);
    if (out == 0xDEADBEEFu) {
        sink[tid & 255u] = out;
    }
#else
    (void)iters;
    (void)sink;
#endif
}

__global__ void k_salu(int iters, std::uint32_t seed, std::uint32_t* sink) {
    std::uint32_t s0 = seed + blockIdx.x;
    std::uint32_t s1 = s0 ^ 0x9E3779B9u;
    std::uint32_t s2 = s1 + 17u;
    std::uint32_t s3 = s2 ^ 0x517CC1B7u;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll 8
        for (int k = 0; k < 8; ++k) {
            s0 = s0 * 1664525u + 1013904223u;
            s1 = s1 * 1664525u + 1013904223u;
            s2 = s2 * 1664525u + 1013904223u;
            s3 = s3 * 1664525u + 1013904223u;
        }
    }
    std::uint32_t out = s0 ^ s1 ^ s2 ^ s3;
    if (out == 0xDEADBEEFu && threadIdx.x == 0) {
        sink[blockIdx.x & 255u] = out;
    }
}

__global__ void k_barrier_lat(int iters, std::uint32_t* sink) {
    __shared__ std::uint32_t s[32];
    std::uint32_t tid = threadIdx.x;
    if (tid < 32u) {
        s[tid] = tid;
    }
    for (int i = 0; i < iters; ++i) {
        __syncthreads();
    }
    if (s[tid & 31u] == 0xDEADBEEFu) {
        sink[0] = s[0];
    }
}

__global__ void k_ov_wmma_only(int outer_iters, int wmma_per_iter, float* sink) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    short v = static_cast<short>(0x3F80 + (tid & 7u));
    WmmaBf16Frag a = {v, v, v, v, v, v, v, v};
    WmmaBf16Frag b = {v, v, v, v, v, v, v, v};
    WmmaF32Accum c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    WmmaF32Accum c1 = c0, c2 = c0, c3 = c0;
    for (int it = 0; it < outer_iters; ++it) {
        for (int w = 0; w < wmma_per_iter; ++w) {
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c3);
        }
    }
    float out = c0[0] + c1[0] + c2[0] + c3[0];
    if (out == -123456.0f) {
        sink[tid & 255u] = out;
    }
#else
    (void)outer_iters; (void)wmma_per_iter; (void)sink;
#endif
}

__global__ void k_ov_hbm_only(const uint4* __restrict__ src, std::size_t n_vec, int outer_iters, float* sink) {
    std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    std::uint32_t acc = 0u;
    std::size_t idx = tid % n_vec;
    for (int it = 0; it < outer_iters; ++it) {
        uint4 v = src[idx];
        acc ^= (v.x ^ v.y ^ v.z ^ v.w);
        idx += stride;
        if (idx >= n_vec) {
            idx -= n_vec;
        }
    }
    if (acc == 0xDEADBEEFu) {
        sink[tid & 255u] = static_cast<float>(acc);
    }
}

__global__ void k_ov_wmma_hbm_both(
    const uint4* __restrict__ src,
    std::size_t n_vec,
    int outer_iters,
    int wmma_per_iter,
    float* sink) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    short v = static_cast<short>(0x3F80 + (tid & 7u));
    WmmaBf16Frag a = {v, v, v, v, v, v, v, v};
    WmmaBf16Frag b = {v, v, v, v, v, v, v, v};
    WmmaF32Accum c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    WmmaF32Accum c1 = c0, c2 = c0, c3 = c0;
    std::uint32_t acc = 0u;
    std::size_t idx = tid % n_vec;
    for (int it = 0; it < outer_iters; ++it) {
        uint4 ld = src[idx];
        idx += stride;
        if (idx >= n_vec) {
            idx -= n_vec;
        }
        for (int w = 0; w < wmma_per_iter; ++w) {
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c1);
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c3);
        }
        acc ^= (ld.x ^ ld.y ^ ld.z ^ ld.w);
    }
    float out = c0[0] + c1[0] + c2[0] + c3[0] + static_cast<float>(acc & 1u);
    if (out == -123456.0f) {
        sink[tid & 255u] = out;
    }
#else
    (void)src; (void)n_vec; (void)outer_iters; (void)wmma_per_iter; (void)sink;
#endif
}

__global__ void k_ov_valu_only(int outer_iters, int valu_per_iter, float* sink) {
    std::uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    float a = 1.0001f + static_cast<float>(tid & 15u) * 1e-4f;
    float b = 0.9999f;
    float c0 = a, c1 = a + 0.1f, c2 = a + 0.2f, c3 = a + 0.3f;
    for (int it = 0; it < outer_iters; ++it) {
        for (int w = 0; w < valu_per_iter; ++w) {
            c0 = fmaf(c0, b, a);
            c1 = fmaf(c1, b, a);
            c2 = fmaf(c2, b, a);
            c3 = fmaf(c3, b, a);
        }
    }
    float out = c0 + c1 + c2 + c3;
    if (out == -123456.0f) {
        sink[tid & 255u] = out;
    }
}

__global__ void k_ov_valu_hbm_both(
    const uint4* __restrict__ src,
    std::size_t n_vec,
    int outer_iters,
    int valu_per_iter,
    float* sink) {
    std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    float a = 1.0001f + static_cast<float>(tid & 15u) * 1e-4f;
    float b = 0.9999f;
    float c0 = a, c1 = a + 0.1f, c2 = a + 0.2f, c3 = a + 0.3f;
    std::uint32_t acc = 0u;
    std::size_t idx = tid % n_vec;
    for (int it = 0; it < outer_iters; ++it) {
        uint4 ld = src[idx];
        idx += stride;
        if (idx >= n_vec) {
            idx -= n_vec;
        }
        for (int w = 0; w < valu_per_iter; ++w) {
            c0 = fmaf(c0, b, a);
            c1 = fmaf(c1, b, a);
            c2 = fmaf(c2, b, a);
            c3 = fmaf(c3, b, a);
        }
        acc ^= (ld.x ^ ld.y ^ ld.z ^ ld.w);
    }
    float out = c0 + c1 + c2 + c3 + static_cast<float>(acc & 1u);
    if (out == -123456.0f) {
        sink[tid & 255u] = out;
    }
}

__global__ void k_ov_lds_only(int outer_iters, int lds_per_iter, float* sink) {
    __shared__ uint4 smem[1024];
    std::uint32_t tid = threadIdx.x;
    for (std::uint32_t i = tid; i < 1024u; i += blockDim.x) {
        smem[i] = make_uint4(i, i + 1u, i + 2u, i + 3u);
    }
    __syncthreads();
    std::uint32_t acc = 0u;
    for (int it = 0; it < outer_iters; ++it) {
        for (int k = 0; k < lds_per_iter; ++k) {
            uint4 v = smem[(tid + static_cast<std::uint32_t>((it + k) * 32)) & 1023u];
            acc ^= (v.x ^ v.y ^ v.z ^ v.w);
        }
    }
    if (acc == 0xDEADBEEFu) {
        sink[tid & 255u] = static_cast<float>(acc);
    }
}

__global__ void k_ov_wmma_lds_both(int outer_iters, int write_flag, float* sink) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    __shared__ uint4 smem[1024];
    std::uint32_t tid = threadIdx.x;
    for (std::uint32_t i = tid; i < 1024u; i += blockDim.x) {
        smem[i] = make_uint4(0x3F803F80u + i, 0x3F803F80u, 0x3F803F80u, 0x3F803F80u);
    }
    __syncthreads();
    short v = static_cast<short>(0x3F80 + (tid & 7u));
    WmmaBf16Frag a = {v, v, v, v, v, v, v, v};
    WmmaBf16Frag b = {v, v, v, v, v, v, v, v};
    WmmaF32Accum c0 = {0, 0, 0, 0, 0, 0, 0, 0};
    WmmaF32Accum c1 = c0, c2 = c0, c3 = c0;
    std::uint32_t acc = 0u;
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            uint4 ld0 = smem[(tid + static_cast<std::uint32_t>((it + k * 2) * 32)) & 1023u];
            c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c0);
            c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c1);
            uint4 ld1 = smem[(tid + static_cast<std::uint32_t>((it + k * 2 + 1) * 32)) & 1023u];
            c2 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c2);
            c3 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c3);
            acc ^= (ld0.x ^ ld0.y ^ ld0.z ^ ld0.w ^ ld1.x ^ ld1.y ^ ld1.z ^ ld1.w);
        }
    }
    if (write_flag) {
        sink[tid & 255u] = c0[0] + c1[0] + c2[0] + c3[0] + static_cast<float>(acc & 1u);
    }
#else
    (void)outer_iters; (void)write_flag; (void)sink;
#endif
}

__global__ void k_ov_valu_lds_both(int outer_iters, float b, int write_flag, float* sink) {
    __shared__ uint4 smem[1024];
    std::uint32_t tid = threadIdx.x;
    for (std::uint32_t i = tid; i < 1024u; i += blockDim.x) {
        smem[i] = make_uint4(i, i + 1u, i + 2u, i + 3u);
    }
    __syncthreads();
    float a = 1.0001f + static_cast<float>(tid & 15u) * 1e-4f;
    float c0 = a, c1 = a + 0.1f, c2 = a + 0.2f, c3 = a + 0.3f;
    std::uint32_t acc = 0u;
    for (int it = 0; it < outer_iters; ++it) {
        #pragma unroll 4
        for (int k = 0; k < 4; ++k) {
            uint4 ld0 = smem[(tid + static_cast<std::uint32_t>((it + k * 2) * 32)) & 1023u];
            c0 = fmaf(c0, b, a); c1 = fmaf(c1, b, a); c2 = fmaf(c2, b, a); c3 = fmaf(c3, b, a);
            c0 = fmaf(c0, b, a); c1 = fmaf(c1, b, a); c2 = fmaf(c2, b, a); c3 = fmaf(c3, b, a);
            uint4 ld1 = smem[(tid + static_cast<std::uint32_t>((it + k * 2 + 1) * 32)) & 1023u];
            c0 = fmaf(c0, b, a); c1 = fmaf(c1, b, a); c2 = fmaf(c2, b, a); c3 = fmaf(c3, b, a);
            c0 = fmaf(c0, b, a); c1 = fmaf(c1, b, a); c2 = fmaf(c2, b, a); c3 = fmaf(c3, b, a);
            acc ^= (ld0.x ^ ld0.y ^ ld0.z ^ ld0.w ^ ld1.x ^ ld1.y ^ ld1.z ^ ld1.w);
        }
    }
    if (write_flag) {
        sink[tid & 255u] = c0 + c1 + c2 + c3 + static_cast<float>(acc & 1u);
    }
}

struct alignas(128) CoopBarrierState {
    std::uint32_t arrival;
    std::uint32_t pad0[31];
    std::uint32_t epoch;
    std::uint32_t pad1[31];
};

__global__ void k_coop_grid_barrier(
    CoopBarrierState* state,
    float* __restrict__ sync_buf,
    int do_mem_sync,
    int iters,
    std::uint32_t* sink) {
    std::uint32_t cta = blockIdx.x;
    std::uint32_t n_ctas = gridDim.x;
    std::uint32_t tid = threadIdx.x;
    std::uint32_t peer = (cta + 1u) % n_ctas;
    float acc = static_cast<float>(tid) * 0.001f;
    for (int i = 0; i < iters; ++i) {
        if (do_mem_sync) {
            __scoped_atomic_store_n(&sync_buf[cta * 256u + tid], acc + static_cast<float>(i), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
        }
        __syncthreads();
        if (tid == 0u) {
            std::uint32_t expected = static_cast<std::uint32_t>(i + 1);
            std::uint32_t arrived = __scoped_atomic_fetch_add(
                &state->arrival, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1u;
            if (arrived == n_ctas) {
                __scoped_atomic_store_n(&state->arrival, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&state->epoch, expected, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                while (__scoped_atomic_load_n(&state->epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < expected) {
                }
            }
        }
        __syncthreads();
        if (do_mem_sync) {
            acc = __scoped_atomic_load_n(&sync_buf[peer * 256u + tid], __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE) * 0.5f;
        }
    }
    if (cta == 0u && tid == 0u) {
        sink[0] = state->epoch + static_cast<std::uint32_t>(acc == -999999.0f);
    }
}

template <int kM>
__global__ void k_quant_gemv_mul24(
    const uint4* __restrict__ w_pool,
    const uint4* __restrict__ x_vec,
    float* __restrict__ y_ptr,
    CoopBarrierState* state,
    std::size_t mat_vecs,
    std::size_t pool_vecs,
    int n_mats) {
    int wave = static_cast<int>(threadIdx.x >> 5u);
    int lane = static_cast<int>(threadIdx.x & 31u);
    int total_waves = static_cast<int>(gridDim.x) * 8;
    int wid = static_cast<int>(blockIdx.x) * 8 + wave;
    std::size_t n_banks = pool_vecs / mat_vecs;
    if (n_banks < 1u) {
        n_banks = 1u;
    }
    float out_sum = 0.0f;
    for (int mi = 0; mi < n_mats; ++mi) {
        std::size_t bank_off = (static_cast<std::size_t>(mi) % n_banks) * mat_vecs;
        const uint4* wp = w_pool + bank_off;
        if constexpr (kM <= 4) {
            std::int32_t acc[kM];
            #pragma unroll
            for (int m = 0; m < kM; ++m) {
                acc[m] = 0;
            }
            for (std::size_t idx = static_cast<std::size_t>(wid) * 32u + static_cast<std::size_t>(lane);
                 idx < mat_vecs;
                 idx += static_cast<std::size_t>(total_waves) * 32u) {
                uint4 pack = wp[idx];
                std::uint32_t h0 = __umul24((pack.x & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h1 = __umul24(((pack.x >> 16) & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h2 = __umul24((pack.y & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h3 = __umul24(((pack.y >> 16) & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h4 = __umul24((pack.z & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h5 = __umul24(((pack.z >> 16) & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h6 = __umul24((pack.w & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h7 = __umul24(((pack.w >> 16) & 0xFFFFu) + 1u, 0x00DCD12Du);
                int kpair = static_cast<int>((idx & 511u) * 2u);
                #pragma unroll
                for (int m = 0; m < kM; ++m) {
                    uint4 x0 = x_vec[m * 1024 + kpair];
                    uint4 x1 = x_vec[m * 1024 + kpair + 1];
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
                    acc[m] = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h0), true, static_cast<std::int32_t>(x0.x), acc[m], false);
                    acc[m] = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h1), true, static_cast<std::int32_t>(x0.y), acc[m], false);
                    acc[m] = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h2), true, static_cast<std::int32_t>(x0.z), acc[m], false);
                    acc[m] = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h3), true, static_cast<std::int32_t>(x0.w), acc[m], false);
                    acc[m] = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h4), true, static_cast<std::int32_t>(x1.x), acc[m], false);
                    acc[m] = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h5), true, static_cast<std::int32_t>(x1.y), acc[m], false);
                    acc[m] = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h6), true, static_cast<std::int32_t>(x1.z), acc[m], false);
                    acc[m] = __builtin_amdgcn_sudot4(true, static_cast<std::int32_t>(h7), true, static_cast<std::int32_t>(x1.w), acc[m], false);
#else
                    acc[m] += static_cast<std::int32_t>(h0 ^ h1 ^ h2 ^ h3 ^ h4 ^ h5 ^ h6 ^ h7 ^ x0.x ^ x1.x);
#endif
                }
            }
            #pragma unroll
            for (int m = 0; m < kM; ++m) {
                out_sum += static_cast<float>(acc[m]);
            }
        } else {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
            constexpr int kTiles = (kM + 15) / 16;
            WmmaI32Accum acc[kTiles];
            #pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                acc[t] = WmmaI32Accum{0, 0, 0, 0, 0, 0, 0, 0};
            }
            for (std::size_t idx = static_cast<std::size_t>(wid) * 32u + static_cast<std::size_t>(lane);
                 idx < mat_vecs;
                 idx += static_cast<std::size_t>(total_waves) * 32u) {
                uint4 pack = wp[idx];
                std::uint32_t h0 = __umul24((pack.x & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h1 = __umul24(((pack.x >> 16) & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h2 = __umul24((pack.y & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h3 = __umul24(((pack.y >> 16) & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h4 = __umul24((pack.z & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h5 = __umul24(((pack.z >> 16) & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h6 = __umul24((pack.w & 0xFFFFu) + 1u, 0x00DCD12Du);
                std::uint32_t h7 = __umul24(((pack.w >> 16) & 0xFFFFu) + 1u, 0x00DCD12Du);
                WmmaInt8Frag bf0 = {static_cast<std::int32_t>(h0), static_cast<std::int32_t>(h1)};
                WmmaInt8Frag bf1 = {static_cast<std::int32_t>(h2), static_cast<std::int32_t>(h3)};
                WmmaInt8Frag bf2 = {static_cast<std::int32_t>(h4), static_cast<std::int32_t>(h5)};
                WmmaInt8Frag bf3 = {static_cast<std::int32_t>(h6), static_cast<std::int32_t>(h7)};
                int kpair = static_cast<int>((idx & 511u) * 2u);
                #pragma unroll
                for (int t = 0; t < kTiles; ++t) {
                    uint4 x0 = x_vec[(t * 16 + (lane & 15)) * 1024 + kpair];
                    uint4 x1 = x_vec[(t * 16 + (lane & 15)) * 1024 + kpair + 1];
                    WmmaInt8Frag af0 = {static_cast<std::int32_t>(x0.x), static_cast<std::int32_t>(x0.y)};
                    WmmaInt8Frag af1 = {static_cast<std::int32_t>(x0.z), static_cast<std::int32_t>(x0.w)};
                    WmmaInt8Frag af2 = {static_cast<std::int32_t>(x1.x), static_cast<std::int32_t>(x1.y)};
                    WmmaInt8Frag af3 = {static_cast<std::int32_t>(x1.z), static_cast<std::int32_t>(x1.w)};
                    acc[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af0, true, bf0, acc[t], false);
                    acc[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af1, true, bf1, acc[t], false);
                    acc[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af2, true, bf2, acc[t], false);
                    acc[t] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, af3, true, bf3, acc[t], false);
                }
            }
            #pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                out_sum += static_cast<float>(acc[t][lane & 7]);
            }
#else
            (void)wp;
            (void)x_vec;
#endif
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            std::uint32_t expected = static_cast<std::uint32_t>(mi + 1);
            std::uint32_t arrived = __scoped_atomic_fetch_add(
                &state->arrival, 1u, __ATOMIC_ACQ_REL, __MEMORY_SCOPE_DEVICE) + 1u;
            if (arrived == gridDim.x) {
                __scoped_atomic_store_n(&state->arrival, 0u, __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);
                __scoped_atomic_store_n(&state->epoch, expected, __ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
            } else {
                while (__scoped_atomic_load_n(&state->epoch, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE) < expected) {
                }
            }
        }
        __syncthreads();
    }
    if (out_sum == -999999.0f) {
        y_ptr[wid & 1023] = out_sum;
    }
}

__global__ void k_kv_decode_bf16(
    const uint4* __restrict__ kv_pool,
    const std::uint32_t* __restrict__ page_table,
    int num_pages,
    float* __restrict__ out) {
    int tid = static_cast<int>(threadIdx.x);
    int lane = tid & 31;
    int wave = tid >> 5;
    int total_waves = static_cast<int>(gridDim.x) * 8;
    int wid = static_cast<int>(blockIdx.x) * 8 + wave;
    float q0 = 0.1f + static_cast<float>(lane) * 0.01f;
    float acc_v = 0.0f;
    float acc_s = 0.0f;
    for (int p = wid; p < num_pages; p += total_waves) {
        std::size_t pg = static_cast<std::size_t>(page_table[p]);
        const uint4* base = kv_pool + pg * 512u;
        for (int tok = 0; tok < 16; ++tok) {
            uint4 kv_k = base[tok * 32 + lane];
            uint4 kv_v = base[tok * 32 + (lane ^ 16)];
            float k0 = __int_as_float((kv_k.x & 0xFFFFu) << 16);
            float k1 = __int_as_float(kv_k.x & 0xFFFF0000u);
            float k2 = __int_as_float((kv_k.y & 0xFFFFu) << 16);
            float k3 = __int_as_float(kv_k.y & 0xFFFF0000u);
            float dot = (k0 + k1 + k2 + k3) * q0;
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor(dot, off, 32);
            }
            float w = 1.0f / (1.0f + fabsf(dot));
            float v0 = __int_as_float((kv_v.x & 0xFFFFu) << 16);
            float v1 = __int_as_float(kv_v.z & 0xFFFF0000u);
            acc_v = fmaf(w, v0 + v1, acc_v);
            acc_s += w;
        }
    }
    if (acc_s == -999999.0f) {
        out[wid & 1023] = acc_v;
    }
}

__global__ void k_kv_decode_fp8(
    const uint2* __restrict__ kv_pool,
    const std::uint32_t* __restrict__ page_table,
    int num_pages,
    float* __restrict__ out) {
    int tid = static_cast<int>(threadIdx.x);
    int lane = tid & 31;
    int wave = tid >> 5;
    int total_waves = static_cast<int>(gridDim.x) * 8;
    int wid = static_cast<int>(blockIdx.x) * 8 + wave;
    float q0 = 0.1f + static_cast<float>(lane) * 0.01f;
    float acc_v = 0.0f;
    float acc_s = 0.0f;
    for (int p = wid; p < num_pages; p += total_waves) {
        std::size_t pg = static_cast<std::size_t>(page_table[p]);
        const uint2* base = kv_pool + pg * 512u;
        for (int tok = 0; tok < 16; ++tok) {
            uint2 kv_k = base[tok * 32 + lane];
            uint2 kv_v = base[tok * 32 + (lane ^ 16)];
            std::uint32_t bk = kv_k.x;
            float k0 = static_cast<float>(static_cast<int>(bk & 0xFFu) - 128) * 0.015625f;
            float k1 = static_cast<float>(static_cast<int>((bk >> 8) & 0xFFu) - 128) * 0.015625f;
            float k2 = static_cast<float>(static_cast<int>((bk >> 16) & 0xFFu) - 128) * 0.015625f;
            float k3 = static_cast<float>(static_cast<int>((bk >> 24) & 0xFFu) - 128) * 0.015625f;
            float dot = (k0 + k1 + k2 + k3) * q0;
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor(dot, off, 32);
            }
            float w = 1.0f / (1.0f + fabsf(dot));
            float v0 = static_cast<float>(static_cast<int>(kv_v.x & 0xFFu) - 128) * 0.015625f;
            float v1 = static_cast<float>(static_cast<int>((kv_v.y >> 8) & 0xFFu) - 128) * 0.015625f;
            acc_v = fmaf(w, v0 + v1, acc_v);
            acc_s += w;
        }
    }
    if (acc_s == -999999.0f) {
        out[wid & 1023] = acc_v;
    }
}

__global__ void k_kv_decode_rotg4(
    const std::uint32_t* __restrict__ kv_pool,
    const std::uint32_t* __restrict__ page_table,
    int num_pages,
    float* __restrict__ out) {
    int tid = static_cast<int>(threadIdx.x);
    int lane = tid & 31;
    int wave = tid >> 5;
    int total_waves = static_cast<int>(gridDim.x) * 8;
    int wid = static_cast<int>(blockIdx.x) * 8 + wave;
    float q0 = 0.1f + static_cast<float>(lane) * 0.01f;
    float acc_v = 0.0f;
    float acc_s = 0.0f;
    for (int p = wid; p < num_pages; p += total_waves) {
        std::size_t pg = static_cast<std::size_t>(page_table[p]);
        const std::uint32_t* base = kv_pool + pg * 576u;
        for (int tok = 0; tok < 16; ++tok) {
            const std::uint32_t* slot = base + tok * 36;
            std::uint32_t kword = slot[lane & 15];
            std::uint32_t khdr = slot[16 + (lane & 1)];
            std::uint32_t vword = slot[18 + (lane & 15)];
            std::uint32_t vhdr = slot[34 + (lane & 1)];
            float kscale = static_cast<float>((khdr & 0xFFu) + 1u) * 0.00390625f;
            float vscale = static_cast<float>((vhdr & 0xFFu) + 1u) * 0.00390625f;
            float k0 = static_cast<float>(static_cast<int>(kword & 0xFu) - 8) * kscale;
            float k1 = static_cast<float>(static_cast<int>((kword >> 4) & 0xFu) - 8) * kscale;
            float k2 = static_cast<float>(static_cast<int>((kword >> 8) & 0xFu) - 8) * kscale;
            float k3 = static_cast<float>(static_cast<int>((kword >> 12) & 0xFu) - 8) * kscale;
            float dot = (k0 + k1 + k2 + k3) * q0;
            float partner = __shfl_xor(dot, 1, 32);
            dot = (lane & 1) ? (partner - dot) : (dot + partner);
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor(dot, off, 32);
            }
            float w = 1.0f / (1.0f + fabsf(dot));
            float v0 = static_cast<float>(static_cast<int>(vword & 0xFu) - 8) * vscale;
            float v1 = static_cast<float>(static_cast<int>((vword >> 8) & 0xFu) - 8) * vscale;
            float vp = __shfl_xor(v0 + v1, 1, 32);
            float vrot = (lane & 1) ? (vp - (v0 + v1)) : ((v0 + v1) + vp);
            acc_v = fmaf(w, vrot, acc_v);
            acc_s += w;
        }
    }
    if (acc_s == -999999.0f) {
        out[wid & 1023] = acc_v;
    }
}

template <typename Fn>
static double time_kernel_ms(Fn&& launch, int warmup, int iters, hipStream_t stream) {
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    hipEvent_t ev0, ev1;
    HIP_CHECK(hipEventCreate(&ev0));
    HIP_CHECK(hipEventCreate(&ev1));
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        HIP_CHECK(hipEventRecord(ev0, stream));
        launch();
        HIP_CHECK(hipEventRecord(ev1, stream));
        HIP_CHECK(hipEventSynchronize(ev1));
        float ms = 0.0f;
        HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms));
    }
    HIP_CHECK(hipEventDestroy(ev0));
    HIP_CHECK(hipEventDestroy(ev1));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static double measure_ptr_chase_ns(std::size_t bytes, int hops, std::uint32_t* d_sink, hipStream_t stream) {
    std::size_t n_u32 = bytes / sizeof(std::uint32_t);
    std::size_t stride_u32 = 32u;
    std::size_t nodes = n_u32 / stride_u32;
    if (nodes < 8u) {
        nodes = 8u;
    }
    std::vector<std::size_t> perm(nodes);
    for (std::size_t i = 0; i < nodes; ++i) {
        perm[i] = i;
    }
    std::uint64_t rng = 0x9E3779B97F4A7C15ULL ^ bytes;
    for (std::size_t i = nodes - 1; i > 0; --i) {
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        std::size_t j = static_cast<std::size_t>((rng * 2685821657736338717ULL) % (i + 1));
        std::swap(perm[i], perm[j]);
    }
    std::vector<std::uint32_t> h_next(n_u32, 0u);
    for (std::size_t i = 0; i < nodes; ++i) {
        std::size_t cur = perm[i] * stride_u32;
        std::size_t nxt = perm[(i + 1) % nodes] * stride_u32;
        h_next[cur] = static_cast<std::uint32_t>(nxt);
    }
    std::uint32_t* d_next = nullptr;
    HIP_CHECK(hipMalloc(&d_next, bytes));
    HIP_CHECK(hipMemcpy(d_next, h_next.data(), bytes, hipMemcpyHostToDevice));
    double ms_short = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ptr_chase, dim3(1), dim3(32), 0, stream, d_next, hops / 4, d_sink);
    }, 2, 5, stream);
    double ms_long = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ptr_chase, dim3(1), dim3(32), 0, stream, d_next, hops, d_sink);
    }, 2, 5, stream);
    HIP_CHECK(hipFree(d_next));
    double delta_ns = (ms_long - ms_short) * 1.0e6;
    double delta_hops = static_cast<double>(hops - hops / 4);
    return std::max(0.5, delta_ns / delta_hops);
}

static double compute_alpha(double ta, double tb, double tab) {
    double denom = ta + tb - std::max(ta, tb);
    if (denom <= 1e-9) {
        return 0.0;
    }
    double a = (ta + tb - tab) / denom;
    if (a < 0.0) return 0.0;
    if (a > 1.0) return 1.0;
    return a;
}

int main() {
    int dev = 0;
    HIP_CHECK(hipSetDevice(dev));
    hipDeviceProp_t prop{};
    HIP_CHECK(hipGetDeviceProperties(&prop, dev));
    hipStream_t stream = nullptr;
    HIP_CHECK(hipStreamCreate(&stream));

    std::uint32_t* d_u32_sink = nullptr;
    float* d_f32_sink = nullptr;
    HIP_CHECK(hipMalloc(&d_u32_sink, 4096));
    HIP_CHECK(hipMalloc(&d_f32_sink, 4096));

    const std::size_t hbm_bytes = 512ULL * 1024ULL * 1024ULL;
    const std::size_t hbm_vecs = hbm_bytes / sizeof(uint4);
    const std::size_t copy_bytes = 256ULL * 1024ULL * 1024ULL;
    const std::size_t copy_vecs = copy_bytes / sizeof(uint4);
    uint4* d_buf_a = nullptr;
    uint4* d_buf_b = nullptr;
    HIP_CHECK(hipMalloc(&d_buf_a, hbm_bytes));
    HIP_CHECK(hipMalloc(&d_buf_b, copy_bytes));
    HIP_CHECK(hipMemset(d_buf_a, 0x3C, hbm_bytes));
    HIP_CHECK(hipMemset(d_buf_b, 0x1A, copy_bytes));
    HIP_CHECK(hipStreamSynchronize(stream));

    double t_hbm_read = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_stream_read, dim3(2048), dim3(256), 0, stream, d_buf_a, hbm_vecs, d_u32_sink);
    }, 3, 9, stream);
    double hbm_read_gbps = (static_cast<double>(hbm_bytes) / 1.0e9) / (t_hbm_read / 1.0e3);

    double t_hbm_write = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_stream_write, dim3(2048), dim3(256), 0, stream, d_buf_a, hbm_vecs, 0x12345678u);
    }, 3, 9, stream);
    double hbm_write_gbps = (static_cast<double>(hbm_bytes) / 1.0e9) / (t_hbm_write / 1.0e3);

    double t_hbm_copy = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_stream_copy, dim3(2048), dim3(256), 0, stream, d_buf_a, d_buf_b, copy_vecs);
    }, 3, 9, stream);
    double hbm_copy_gbps = (2.0 * static_cast<double>(copy_bytes) / 1.0e9) / (t_hbm_copy / 1.0e3);

    const std::uint32_t l3_vecs = (32u * 1024u * 1024u) / 16u;
    const int l3_reps = 32;
    const std::uint32_t l3_grid = 256u;
    const std::uint32_t l3_blk = 256u;
    double t_l3 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_cache_read, dim3(l3_grid), dim3(l3_blk), 0, stream, d_buf_a, l3_vecs - 1u, l3_reps, d_u32_sink);
    }, 4, 9, stream);
    double l3_bytes = static_cast<double>(l3_grid) * l3_blk * l3_reps * 4.0 * 16.0;
    double l3_bw_gbps = (l3_bytes / 1.0e9) / (t_l3 / 1.0e3);

    const std::uint32_t l2_vecs = (2u * 1024u * 1024u) / 16u;
    const int l2_reps = 128;
    double t_l2 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_cache_read, dim3(256), dim3(256), 0, stream, d_buf_a, l2_vecs - 1u, l2_reps, d_u32_sink);
    }, 4, 9, stream);
    double l2_bytes = 256.0 * 256.0 * l2_reps * 4.0 * 16.0;
    double l2_bw_gbps = (l2_bytes / 1.0e9) / (t_l2 / 1.0e3);

    const std::uint32_t l1_vecs = (16u * 1024u) / 16u;
    const int l1_reps = 512;
    double t_l1 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_l1_read, dim3(256), dim3(256), 0, stream, d_buf_a, l1_vecs - 1u, l1_reps, d_u32_sink);
    }, 4, 9, stream);
    double l1_bytes = 256.0 * 256.0 * l1_reps * 4.0 * 16.0;
    double l1_bw_gbps = (l1_bytes / 1.0e9) / (t_l1 / 1.0e3);

    double l1_lat_ns = measure_ptr_chase_ns(4u * 1024u, 262144, d_u32_sink, stream);
    double l2_lat_ns = measure_ptr_chase_ns(2u * 1024u * 1024u, 131072, d_u32_sink, stream);
    double l3_lat_ns = measure_ptr_chase_ns(32u * 1024u * 1024u, 131072, d_u32_sink, stream);
    double hbm_lat_ns = measure_ptr_chase_ns(256u * 1024u * 1024u, 65536, d_u32_sink, stream);

    const int lds_reps = 512;
    const int lds_grid = 256;
    const int lds_blk = 256;
    double t_lds = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_lds_bw, dim3(lds_grid), dim3(lds_blk), 0, stream, lds_reps, 0, d_u32_sink);
    }, 4, 9, stream);
    double lds_total_bytes = static_cast<double>(lds_grid) * lds_blk * lds_reps * 16.0 * 16.0;
    double lds_bw_total_gbps = (lds_total_bytes / 1.0e9) / (t_lds / 1.0e3);
    double wgp_count = static_cast<double>(prop.multiProcessorCount);
    double lds_bw_per_wgp_gbps = lds_bw_total_gbps / std::max(1.0, wgp_count);

    const std::uint32_t strides[6] = {1u, 2u, 4u, 8u, 16u, 32u};
    double bank_ms[6] = {};
    for (int si = 0; si < 6; ++si) {
        bank_ms[si] = time_kernel_ms([&]() {
            hipLaunchKernelGGL(k_lds_bank_stride, dim3(256), dim3(256), 0, stream, strides[si], 512, d_u32_sink);
        }, 3, 7, stream);
    }

    const int comp_grid = 512;
    const int comp_blk = 256;
    const int valu_iters = 512;
    double t_valu_fp32 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_valu_fp32, dim3(comp_grid), dim3(comp_blk), 0, stream, valu_iters, 0.9999f, 0, d_f32_sink);
    }, 4, 9, stream);
    double valu_fp32_flops = static_cast<double>(comp_grid) * comp_blk * valu_iters * 32.0 * 2.0;
    double valu_fp32_tflops = (valu_fp32_flops / 1.0e12) / (t_valu_fp32 / 1.0e3);

    double t_valu_fp16 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_valu_fp16, dim3(comp_grid), dim3(comp_blk), 0, stream, valu_iters, 0.9995f, 0, d_f32_sink);
    }, 4, 9, stream);
    double valu_fp16_flops = static_cast<double>(comp_grid) * comp_blk * valu_iters * 32.0 * 4.0;
    double valu_fp16_tflops = (valu_fp16_flops / 1.0e12) / (t_valu_fp16 / 1.0e3);

    double t_valu_mul24 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_valu_mul24, dim3(comp_grid), dim3(comp_blk), 0, stream, valu_iters, 0x00DCD12Du, 0, d_u32_sink);
    }, 4, 9, stream);
    double valu_mul24_ops = static_cast<double>(comp_grid) * comp_blk * valu_iters * 32.0 * 2.0;
    double valu_mul24_tops = (valu_mul24_ops / 1.0e12) / (t_valu_mul24 / 1.0e3);

    const int wmma_iters = 512;
    const double wmma_waves = static_cast<double>(comp_grid) * (comp_blk / 32.0);
    const double wmma_insts = wmma_waves * wmma_iters * 16.0;
    const double wmma_ops = wmma_insts * 8192.0;

    double t_wmma_bf16 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_wmma_bf16, dim3(comp_grid), dim3(comp_blk), 0, stream, wmma_iters, d_f32_sink);
    }, 4, 9, stream);
    double wmma_bf16_tflops = (wmma_ops / 1.0e12) / (t_wmma_bf16 / 1.0e3);

    double t_wmma_fp8 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_wmma_fp8, dim3(comp_grid), dim3(comp_blk), 0, stream, wmma_iters, d_f32_sink);
    }, 4, 9, stream);
    double wmma_fp8_tflops = (wmma_ops / 1.0e12) / (t_wmma_fp8 / 1.0e3);

    double t_wmma_i8 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_wmma_i8, dim3(comp_grid), dim3(comp_blk), 0, stream, wmma_iters, d_u32_sink);
    }, 4, 9, stream);
    double wmma_i8_tops = (wmma_ops / 1.0e12) / (t_wmma_i8 / 1.0e3);

    const int salu_iters = 2048;
    double t_salu = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_salu, dim3(comp_grid), dim3(comp_blk), 0, stream, salu_iters, 42u, d_u32_sink);
    }, 3, 7, stream);
    double salu_insts = wmma_waves * salu_iters * 64.0;
    double salu_ginst_s = (salu_insts / 1.0e9) / (t_salu / 1.0e3);

    const int bar_iters = 4096;
    double t_bar4 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_barrier_lat, dim3(prop.multiProcessorCount), dim3(128), 0, stream, bar_iters, d_u32_sink);
    }, 3, 7, stream);
    double t_bar8 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_barrier_lat, dim3(prop.multiProcessorCount), dim3(256), 0, stream, bar_iters, d_u32_sink);
    }, 3, 7, stream);
    double bar4_ns = (t_bar4 * 1.0e6) / bar_iters;
    double bar8_ns = (t_bar8 * 1.0e6) / bar_iters;

    const int ov_grid = 512;
    const int ov_blk = 256;
    const int ov_hbm_iters = 256;
    double t_ov_hbm = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_hbm_only, dim3(ov_grid), dim3(ov_blk), 0, stream, d_buf_a, hbm_vecs, ov_hbm_iters, d_f32_sink);
    }, 3, 9, stream);
    double t_ov_wmma_h = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_wmma_only, dim3(ov_grid), dim3(ov_blk), 0, stream, ov_hbm_iters, 6, d_f32_sink);
    }, 3, 9, stream);
    double t_ov_wmma_hbm = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_wmma_hbm_both, dim3(ov_grid), dim3(ov_blk), 0, stream, d_buf_a, hbm_vecs, ov_hbm_iters, 6, d_f32_sink);
    }, 3, 9, stream);
    double alpha_wmma_hbm = compute_alpha(t_ov_wmma_h, t_ov_hbm, t_ov_wmma_hbm);

    double t_ov_valu_h = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_valu_only, dim3(ov_grid), dim3(ov_blk), 0, stream, ov_hbm_iters, 24, d_f32_sink);
    }, 3, 9, stream);
    double t_ov_valu_hbm = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_valu_hbm_both, dim3(ov_grid), dim3(ov_blk), 0, stream, d_buf_a, hbm_vecs, ov_hbm_iters, 24, d_f32_sink);
    }, 3, 9, stream);
    double alpha_valu_hbm = compute_alpha(t_ov_valu_h, t_ov_hbm, t_ov_valu_hbm);

    const int ov_lds_iters = 512;
    double t_ov_lds = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_lds_only, dim3(ov_grid), dim3(ov_blk), 0, stream, ov_lds_iters, 8, d_f32_sink);
    }, 3, 9, stream);
    double t_ov_wmma_l = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_wmma_only, dim3(ov_grid), dim3(ov_blk), 0, stream, ov_lds_iters, 4, d_f32_sink);
    }, 3, 9, stream);
    double t_ov_wmma_lds = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_wmma_lds_both, dim3(ov_grid), dim3(ov_blk), 0, stream, ov_lds_iters, 0, d_f32_sink);
    }, 3, 9, stream);
    double alpha_wmma_lds = compute_alpha(t_ov_wmma_l, t_ov_lds, t_ov_wmma_lds);

    double t_ov_valu_l = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_valu_only, dim3(ov_grid), dim3(ov_blk), 0, stream, ov_lds_iters, 16, d_f32_sink);
    }, 3, 9, stream);
    double t_ov_valu_lds = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_ov_valu_lds_both, dim3(ov_grid), dim3(ov_blk), 0, stream, ov_lds_iters, 0.9999f, 0, d_f32_sink);
    }, 3, 9, stream);
    double alpha_valu_lds = compute_alpha(t_ov_valu_l, t_ov_lds, t_ov_valu_lds);

    for (int i = 0; i < 50; ++i) {
        hipLaunchKernelGGL(k_empty, dim3(1), dim3(32), 0, stream, d_u32_sink);
    }
    HIP_CHECK(hipStreamSynchronize(stream));

    const int n_async = 2000;
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < n_async; ++i) {
        hipLaunchKernelGGL(k_empty, dim3(1), dim3(32), 0, stream, d_u32_sink);
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    auto t1 = std::chrono::steady_clock::now();
    double empty_launch_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / n_async;

    std::vector<double> sync_samples;
    sync_samples.reserve(300);
    for (int i = 0; i < 300; ++i) {
        auto s0 = std::chrono::steady_clock::now();
        hipLaunchKernelGGL(k_empty, dim3(1), dim3(32), 0, stream, d_u32_sink);
        HIP_CHECK(hipStreamSynchronize(stream));
        auto s1 = std::chrono::steady_clock::now();
        sync_samples.push_back(std::chrono::duration<double, std::micro>(s1 - s0).count());
    }
    std::sort(sync_samples.begin(), sync_samples.end());
    double stream_sync_roundtrip_us = sync_samples[sync_samples.size() / 2];

    auto measure_graph_us = [&](int n_nodes) -> double {
        hipGraph_t graph = nullptr;
        hipGraphExec_t exec = nullptr;
        HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
        for (int i = 0; i < n_nodes; ++i) {
            hipLaunchKernelGGL(k_empty, dim3(1), dim3(32), 0, stream, d_u32_sink);
        }
        HIP_CHECK(hipStreamEndCapture(stream, &graph));
        HIP_CHECK(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int i = 0; i < 10; ++i) {
            HIP_CHECK(hipGraphLaunch(exec, stream));
        }
        HIP_CHECK(hipStreamSynchronize(stream));
        std::vector<double> gs;
        gs.reserve(100);
        for (int i = 0; i < 100; ++i) {
            auto g0 = std::chrono::steady_clock::now();
            HIP_CHECK(hipGraphLaunch(exec, stream));
            HIP_CHECK(hipStreamSynchronize(stream));
            auto g1 = std::chrono::steady_clock::now();
            gs.push_back(std::chrono::duration<double, std::micro>(g1 - g0).count());
        }
        HIP_CHECK(hipGraphExecDestroy(exec));
        HIP_CHECK(hipGraphDestroy(graph));
        std::sort(gs.begin(), gs.end());
        return gs[gs.size() / 2];
    };
    double graph_1_us = measure_graph_us(1);
    double graph_256_us = measure_graph_us(256);
    double graph_per_node_us = std::max(0.05, (graph_256_us - graph_1_us) / 255.0);

    void* coop_args[] = { &d_u32_sink };
    std::vector<double> coop_sync_samples;
    coop_sync_samples.reserve(200);
    for (int i = 0; i < 20; ++i) {
        HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<void*>(k_empty), dim3(128), dim3(256), coop_args, 0, stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    for (int i = 0; i < 200; ++i) {
        auto c0 = std::chrono::steady_clock::now();
        HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<void*>(k_empty), dim3(128), dim3(256), coop_args, 0, stream));
        HIP_CHECK(hipStreamSynchronize(stream));
        auto c1 = std::chrono::steady_clock::now();
        coop_sync_samples.push_back(std::chrono::duration<double, std::micro>(c1 - c0).count());
    }
    std::sort(coop_sync_samples.begin(), coop_sync_samples.end());
    double coop_launch_sync_us = coop_sync_samples[coop_sync_samples.size() / 2];

    auto ca0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 500; ++i) {
        HIP_CHECK(hipLaunchCooperativeKernel(reinterpret_cast<void*>(k_empty), dim3(128), dim3(256), coop_args, 0, stream));
    }
    HIP_CHECK(hipStreamSynchronize(stream));
    auto ca1 = std::chrono::steady_clock::now();
    double coop_launch_async_us = std::chrono::duration<double, std::micro>(ca1 - ca0).count() / 500.0;

    CoopBarrierState* d_bar_state = nullptr;
    float* d_sync_buf = nullptr;
    HIP_CHECK(hipMalloc(&d_bar_state, sizeof(CoopBarrierState)));
    HIP_CHECK(hipMalloc(&d_sync_buf, 128ULL * 256ULL * sizeof(float)));
    HIP_CHECK(hipMemset(d_sync_buf, 0, 128ULL * 256ULL * sizeof(float)));
    auto measure_coop_barrier_us = [&](int grid_ctas, int do_mem_sync) -> double {
        auto run_iters = [&](int iters) -> double {
            std::vector<double> samples;
            samples.reserve(7);
            for (int r = 0; r < 9; ++r) {
                HIP_CHECK(hipMemsetAsync(d_bar_state, 0, sizeof(CoopBarrierState), stream));
                hipEvent_t e0, e1;
                HIP_CHECK(hipEventCreate(&e0));
                HIP_CHECK(hipEventCreate(&e1));
                void* args[] = { &d_bar_state, &d_sync_buf, &do_mem_sync, &iters, &d_u32_sink };
                HIP_CHECK(hipEventRecord(e0, stream));
                HIP_CHECK(hipLaunchCooperativeKernel(
                    reinterpret_cast<void*>(k_coop_grid_barrier),
                    dim3(static_cast<unsigned int>(grid_ctas)), dim3(256), args, 0, stream));
                HIP_CHECK(hipEventRecord(e1, stream));
                HIP_CHECK(hipEventSynchronize(e1));
                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                HIP_CHECK(hipEventDestroy(e0));
                HIP_CHECK(hipEventDestroy(e1));
                if (r >= 2) {
                    samples.push_back(static_cast<double>(ms) * 1000.0);
                }
            }
            std::sort(samples.begin(), samples.end());
            return samples[samples.size() / 2];
        };
        double t_lo = run_iters(256);
        double t_hi = run_iters(1024);
        return std::max(0.1, (t_hi - t_lo) / 768.0);
    };
    double grid_barrier_64cta_us = measure_coop_barrier_us(64, 1);
    double grid_barrier_128cta_us = measure_coop_barrier_us(128, 1);
    double grid_barrier_128cta_empty_us = measure_coop_barrier_us(128, 0);

    uint4* d_gemv_x = nullptr;
    float* d_gemv_y = nullptr;
    HIP_CHECK(hipMalloc(&d_gemv_x, 32ULL * 1024ULL * sizeof(uint4)));
    HIP_CHECK(hipMalloc(&d_gemv_y, 32ULL * 16384ULL * sizeof(float)));
    HIP_CHECK(hipMemset(d_gemv_x, 0x15, 32ULL * 1024ULL * sizeof(uint4)));
    HIP_CHECK(hipMemset(d_gemv_y, 0, 32ULL * 16384ULL * sizeof(float)));

    const int m_vals[5] = {1, 4, 8, 16, 32};
    const double fp_mb[4] = {0.5, 2.0, 8.0, 32.0};
    double quant_bw[5][4] = {};
    for (int fi = 0; fi < 4; ++fi) {
        std::size_t mat_bytes = static_cast<std::size_t>(fp_mb[fi] * 1024.0 * 1024.0);
        std::size_t mat_vecs = mat_bytes / sizeof(uint4);
        int n_mats = static_cast<int>((128ULL * 1024ULL * 1024ULL) / mat_bytes);
        if (n_mats < 4) n_mats = 4;
        auto measure_m = [&](void* kern_fn) -> double {
            std::vector<double> ts;
            ts.reserve(9);
            for (int it = 0; it < 11; ++it) {
                HIP_CHECK(hipMemsetAsync(d_bar_state, 0, sizeof(CoopBarrierState), stream));
                hipEvent_t e0, e1;
                HIP_CHECK(hipEventCreate(&e0));
                HIP_CHECK(hipEventCreate(&e1));
                std::size_t pool_vecs = hbm_vecs;
                void* args[] = { &d_buf_a, &d_gemv_x, &d_gemv_y, &d_bar_state, &mat_vecs, &pool_vecs, &n_mats };
                HIP_CHECK(hipEventRecord(e0, stream));
                HIP_CHECK(hipLaunchCooperativeKernel(kern_fn, dim3(128), dim3(256), args, 0, stream));
                HIP_CHECK(hipEventRecord(e1, stream));
                HIP_CHECK(hipEventSynchronize(e1));
                float ms = 0.0f;
                HIP_CHECK(hipEventElapsedTime(&ms, e0, e1));
                HIP_CHECK(hipEventDestroy(e0));
                HIP_CHECK(hipEventDestroy(e1));
                if (it >= 2) {
                    ts.push_back(static_cast<double>(ms));
                }
            }
            std::sort(ts.begin(), ts.end());
            double med_ms = ts[ts.size() / 2];
            double total_bytes = static_cast<double>(n_mats) * static_cast<double>(mat_bytes);
            return (total_bytes / 1.0e9) / std::max(1e-9, med_ms / 1.0e3);
        };
        quant_bw[0][fi] = measure_m(reinterpret_cast<void*>(k_quant_gemv_mul24<1>));
        quant_bw[1][fi] = measure_m(reinterpret_cast<void*>(k_quant_gemv_mul24<4>));
        quant_bw[2][fi] = measure_m(reinterpret_cast<void*>(k_quant_gemv_mul24<8>));
        quant_bw[3][fi] = measure_m(reinterpret_cast<void*>(k_quant_gemv_mul24<16>));
        quant_bw[4][fi] = measure_m(reinterpret_cast<void*>(k_quant_gemv_mul24<32>));
    }
    double large_m1_bw_gbps = quant_bw[0][3];
    double large_m1_hbm_eff = large_m1_bw_gbps / std::max(1.0, hbm_read_gbps);
    double s_half_num = 0.0;
    double s_half_den = 0.0;
    for (int fi = 0; fi < 3; ++fi) {
        double ratio = quant_bw[0][fi] / std::max(1.0, large_m1_bw_gbps);
        if (ratio > 0.05 && ratio < 0.95) {
            double est = fp_mb[fi] * (1.0 - ratio) / ratio;
            s_half_num += est;
            s_half_den += 1.0;
        }
    }
    double s_half_mb = (s_half_den > 0.0) ? std::max(0.15, std::min(8.0, s_half_num / s_half_den)) : 1.0;

    const int kv_pages_bf16 = 32768;
    const int kv_pages_fp8 = 65536;
    const int kv_pages_rotg4 = 114688;
    std::vector<std::uint32_t> h_pt(static_cast<std::size_t>(kv_pages_rotg4));
    for (int i = 0; i < kv_pages_rotg4; ++i) {
        h_pt[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    }
    std::uint64_t pt_rng = 0x123456789ABCDEF0ULL;
    for (int i = kv_pages_bf16 - 1; i > 0; --i) {
        pt_rng = pt_rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int j = static_cast<int>(pt_rng % static_cast<std::uint64_t>(i + 1));
        std::swap(h_pt[static_cast<std::size_t>(i)], h_pt[static_cast<std::size_t>(j)]);
    }
    std::uint32_t* d_pt = nullptr;
    HIP_CHECK(hipMalloc(&d_pt, static_cast<std::size_t>(kv_pages_rotg4) * sizeof(std::uint32_t)));
    HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), static_cast<std::size_t>(kv_pages_rotg4) * sizeof(std::uint32_t), hipMemcpyHostToDevice));
    HIP_CHECK(hipStreamSynchronize(stream));

    double t_kv_bf16 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_kv_decode_bf16, dim3(512), dim3(256), 0, stream, d_buf_a, d_pt, kv_pages_bf16, d_f32_sink);
    }, 3, 9, stream);
    double kv_bf16_bytes = static_cast<double>(kv_pages_bf16) * 16.0 * 512.0;
    double kv_bf16_gbps = (kv_bf16_bytes / 1.0e9) / std::max(1e-9, t_kv_bf16 / 1.0e3);

    for (int i = 0; i < kv_pages_fp8; ++i) {
        h_pt[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    }
    for (int i = kv_pages_fp8 - 1; i > 0; --i) {
        pt_rng = pt_rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int j = static_cast<int>(pt_rng % static_cast<std::uint64_t>(i + 1));
        std::swap(h_pt[static_cast<std::size_t>(i)], h_pt[static_cast<std::size_t>(j)]);
    }
    HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), static_cast<std::size_t>(kv_pages_fp8) * sizeof(std::uint32_t), hipMemcpyHostToDevice));
    double t_kv_fp8 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_kv_decode_fp8, dim3(512), dim3(256), 0, stream, reinterpret_cast<const uint2*>(d_buf_a), d_pt, kv_pages_fp8, d_f32_sink);
    }, 3, 9, stream);
    double kv_fp8_bytes = static_cast<double>(kv_pages_fp8) * 16.0 * 256.0;
    double kv_fp8_gbps = (kv_fp8_bytes / 1.0e9) / std::max(1e-9, t_kv_fp8 / 1.0e3);

    for (int i = 0; i < kv_pages_rotg4; ++i) {
        h_pt[static_cast<std::size_t>(i)] = static_cast<std::uint32_t>(i);
    }
    for (int i = kv_pages_rotg4 - 1; i > 0; --i) {
        pt_rng = pt_rng * 6364136223846793005ULL + 1442695040888963407ULL;
        int j = static_cast<int>(pt_rng % static_cast<std::uint64_t>(i + 1));
        std::swap(h_pt[static_cast<std::size_t>(i)], h_pt[static_cast<std::size_t>(j)]);
    }
    HIP_CHECK(hipMemcpy(d_pt, h_pt.data(), static_cast<std::size_t>(kv_pages_rotg4) * sizeof(std::uint32_t), hipMemcpyHostToDevice));
    double t_kv_rotg4 = time_kernel_ms([&]() {
        hipLaunchKernelGGL(k_kv_decode_rotg4, dim3(512), dim3(256), 0, stream, reinterpret_cast<const std::uint32_t*>(d_buf_a), d_pt, kv_pages_rotg4, d_f32_sink);
    }, 3, 9, stream);
    double kv_rotg4_bytes = static_cast<double>(kv_pages_rotg4) * 16.0 * 144.0;
    double kv_rotg4_gbps = (kv_rotg4_bytes / 1.0e9) / std::max(1e-9, t_kv_rotg4 / 1.0e3);

    HIP_CHECK(hipFree(d_pt));
    HIP_CHECK(hipFree(d_gemv_y));
    HIP_CHECK(hipFree(d_gemv_x));
    HIP_CHECK(hipFree(d_sync_buf));
    HIP_CHECK(hipFree(d_bar_state));

    double clock_ghz = static_cast<double>(prop.clockRate) / 1.0e6;
    double wmma_bf16_ginst_s_per_wgp = (wmma_insts / 1.0e9) / (t_wmma_bf16 / 1.0e3) / std::max(1.0, wgp_count);
    double wmma_i8_ginst_s_per_wgp = (wmma_insts / 1.0e9) / (t_wmma_i8 / 1.0e3) / std::max(1.0, wgp_count);
    double wmma_fp8_ginst_s_per_wgp = (wmma_insts / 1.0e9) / (t_wmma_fp8 / 1.0e3) / std::max(1.0, wgp_count);
    double valu_wave_insts = wmma_waves * valu_iters * 32.0;
    double valu_ginst_s_per_wgp = (valu_wave_insts / 1.0e9) / (t_valu_fp32 / 1.0e3) / std::max(1.0, wgp_count);
    double salu_ginst_s_per_wgp = salu_ginst_s / std::max(1.0, wgp_count);

    std::printf("{\n");
    std::printf("  \"device\": {\n");
    std::printf("    \"name\": \"%s\",\n", prop.name);
    std::printf("    \"gcn_arch_name\": \"%s\",\n", prop.gcnArchName);
    std::printf("    \"wgps\": %d,\n", prop.multiProcessorCount);
    std::printf("    \"cus\": %d,\n", prop.multiProcessorCount * 2);
    std::printf("    \"simds_per_wgp\": 4,\n");
    std::printf("    \"wave_size\": %d,\n", prop.warpSize);
    std::printf("    \"max_threads_per_wgp\": %d,\n", prop.maxThreadsPerMultiProcessor);
    std::printf("    \"lds_per_wgp_bytes\": 131072,\n");
    std::printf("    \"l2_cache_bytes\": %d,\n", prop.l2CacheSize);
    std::printf("    \"l3_mall_bytes\": 67108864,\n");
    std::printf("    \"total_vram_bytes\": %llu,\n", static_cast<unsigned long long>(prop.totalGlobalMem));
    std::printf("    \"clock_ghz\": %.4f,\n", clock_ghz);
    std::printf("    \"memory_clock_ghz\": %.4f,\n", static_cast<double>(prop.memoryClockRate) / 1.0e6);
    std::printf("    \"memory_bus_width_bits\": %d\n", prop.memoryBusWidth);
    std::printf("  },\n");
    std::printf("  \"memory\": {\n");
    std::printf("    \"hbm_read_gbps\": %.3f,\n", hbm_read_gbps);
    std::printf("    \"hbm_write_gbps\": %.3f,\n", hbm_write_gbps);
    std::printf("    \"hbm_copy_gbps\": %.3f,\n", hbm_copy_gbps);
    std::printf("    \"l3_mall_bw_gbps\": %.3f,\n", l3_bw_gbps);
    std::printf("    \"l2_bw_gbps\": %.3f,\n", l2_bw_gbps);
    std::printf("    \"l1_bw_gbps\": %.3f,\n", l1_bw_gbps);
    std::printf("    \"l1_lat_ns\": %.3f,\n", l1_lat_ns);
    std::printf("    \"l2_lat_ns\": %.3f,\n", l2_lat_ns);
    std::printf("    \"l3_lat_ns\": %.3f,\n", l3_lat_ns);
    std::printf("    \"hbm_lat_ns\": %.3f\n", hbm_lat_ns);
    std::printf("  },\n");
    std::printf("  \"lds\": {\n");
    std::printf("    \"bw_gbps_total\": %.3f,\n", lds_bw_total_gbps);
    std::printf("    \"bw_gbps_per_wgp\": %.3f,\n", lds_bw_per_wgp_gbps);
    std::printf("    \"bank_conflict_curve\": {\n");
    for (int si = 0; si < 6; ++si) {
        double ratio = bank_ms[si] / std::max(1e-9, bank_ms[0]);
        std::printf("      \"%u\": %.4f%s\n", strides[si], ratio, (si == 5 ? "" : ","));
    }
    std::printf("    }\n");
    std::printf("  },\n");
    std::printf("  \"compute\": {\n");
    std::printf("    \"valu_fp32_tflops\": %.3f,\n", valu_fp32_tflops);
    std::printf("    \"valu_fp16_tflops\": %.3f,\n", valu_fp16_tflops);
    std::printf("    \"valu_int32_mul24_tops\": %.3f,\n", valu_mul24_tops);
    std::printf("    \"wmma_bf16_tflops\": %.3f,\n", wmma_bf16_tflops);
    std::printf("    \"wmma_fp8_tflops\": %.3f,\n", wmma_fp8_tflops);
    std::printf("    \"wmma_i8_tops\": %.3f,\n", wmma_i8_tops);
    std::printf("    \"salu_ginst_per_s\": %.3f,\n", salu_ginst_s);
    std::printf("    \"wmma_bf16_cycles_per_wave_inst_per_wgp\": %.4f,\n", clock_ghz / std::max(1e-6, wmma_bf16_ginst_s_per_wgp));
    std::printf("    \"wmma_fp8_cycles_per_wave_inst_per_wgp\": %.4f,\n", clock_ghz / std::max(1e-6, wmma_fp8_ginst_s_per_wgp));
    std::printf("    \"wmma_i8_cycles_per_wave_inst_per_wgp\": %.4f,\n", clock_ghz / std::max(1e-6, wmma_i8_ginst_s_per_wgp));
    std::printf("    \"valu_cycles_per_wave_inst_per_wgp\": %.4f,\n", clock_ghz / std::max(1e-6, valu_ginst_s_per_wgp));
    std::printf("    \"salu_cycles_per_wave_inst_per_wgp\": %.4f,\n", clock_ghz / std::max(1e-6, salu_ginst_s_per_wgp));
    std::printf("    \"barrier_4wave_ns\": %.3f,\n", bar4_ns);
    std::printf("    \"barrier_8wave_ns\": %.3f\n", bar8_ns);
    std::printf("  },\n");
    std::printf("  \"pair_overlap\": {\n");
    std::printf("    \"definition\": \"T_ab = max(T_a, T_b) + (1 - alpha) * min(T_a, T_b); alpha=1 full overlap, alpha=0 serialized\",\n");
    std::printf("    \"wmma_hbm\": { \"alpha\": %.4f, \"beta\": %.4f, \"ta_ms\": %.4f, \"tb_ms\": %.4f, \"tab_ms\": %.4f },\n",
                alpha_wmma_hbm, 1.0 - alpha_wmma_hbm, t_ov_wmma_h, t_ov_hbm, t_ov_wmma_hbm);
    std::printf("    \"valu_hbm\": { \"alpha\": %.4f, \"beta\": %.4f, \"ta_ms\": %.4f, \"tb_ms\": %.4f, \"tab_ms\": %.4f },\n",
                alpha_valu_hbm, 1.0 - alpha_valu_hbm, t_ov_valu_h, t_ov_hbm, t_ov_valu_hbm);
    std::printf("    \"wmma_lds\": { \"alpha\": %.4f, \"beta\": %.4f, \"ta_ms\": %.4f, \"tb_ms\": %.4f, \"tab_ms\": %.4f },\n",
                alpha_wmma_lds, 1.0 - alpha_wmma_lds, t_ov_wmma_l, t_ov_lds, t_ov_wmma_lds);
    std::printf("    \"valu_lds\": { \"alpha\": %.4f, \"beta\": %.4f, \"ta_ms\": %.4f, \"tb_ms\": %.4f, \"tab_ms\": %.4f }\n",
                alpha_valu_lds, 1.0 - alpha_valu_lds, t_ov_valu_l, t_ov_lds, t_ov_valu_lds);
    std::printf("  },\n");
    std::printf("  \"launch_sync\": {\n");
    std::printf("    \"empty_launch_us\": %.3f,\n", empty_launch_us);
    std::printf("    \"stream_sync_roundtrip_us\": %.3f,\n", stream_sync_roundtrip_us);
    std::printf("    \"hip_graph_1node_sync_us\": %.3f,\n", graph_1_us);
    std::printf("    \"hip_graph_256node_sync_us\": %.3f,\n", graph_256_us);
    std::printf("    \"hip_graph_per_node_us\": %.4f,\n", graph_per_node_us);
    std::printf("    \"coop_launch_sync_us\": %.3f,\n", coop_launch_sync_us);
    std::printf("    \"coop_launch_async_us\": %.3f\n", coop_launch_async_us);
    std::printf("  },\n");
    std::printf("  \"coop_grid_barrier\": {\n");
    std::printf("    \"grid_barrier_64cta_us\": %.4f,\n", grid_barrier_64cta_us);
    std::printf("    \"grid_barrier_128cta_us\": %.4f,\n", grid_barrier_128cta_us);
    std::printf("    \"grid_barrier_128cta_empty_us\": %.4f\n", grid_barrier_128cta_empty_us);
    std::printf("  },\n");
    std::printf("  \"quant_gemv_bw\": {\n");
    std::printf("    \"m_values\": [1, 4, 8, 16, 32],\n");
    std::printf("    \"footprint_mb\": [0.5, 2.0, 8.0, 32.0],\n");
    std::printf("    \"large_m1_bw_gbps\": %.3f,\n", large_m1_bw_gbps);
    std::printf("    \"large_m1_hbm_eff\": %.4f,\n", large_m1_hbm_eff);
    std::printf("    \"s_half_mb\": %.4f,\n", s_half_mb);
    std::printf("    \"bw_gbps\": {\n");
    for (int mi = 0; mi < 5; ++mi) {
        std::printf("      \"%d\": {\"0.5\": %.3f, \"2.0\": %.3f, \"8.0\": %.3f, \"32.0\": %.3f}%s\n",
                    m_vals[mi], quant_bw[mi][0], quant_bw[mi][1], quant_bw[mi][2], quant_bw[mi][3],
                    (mi == 4 ? "" : ","));
    }
    std::printf("    }\n");
    std::printf("  },\n");
    std::printf("  \"kv_decode_bw\": {\n");
    std::printf("    \"bf16_gbps\": %.3f,\n", kv_bf16_gbps);
    std::printf("    \"fp8_gbps\": %.3f,\n", kv_fp8_gbps);
    std::printf("    \"rotg4_k4v4_gbps\": %.3f,\n", kv_rotg4_gbps);
    std::printf("    \"bf16_eff\": %.4f,\n", kv_bf16_gbps / std::max(1.0, hbm_read_gbps));
    std::printf("    \"fp8_eff\": %.4f,\n", kv_fp8_gbps / std::max(1.0, hbm_read_gbps));
    std::printf("    \"rotg4_k4v4_eff\": %.4f\n", kv_rotg4_gbps / std::max(1.0, hbm_read_gbps));
    std::printf("  }\n");
    std::printf("}\n");

    HIP_CHECK(hipFree(d_buf_a));
    HIP_CHECK(hipFree(d_buf_b));
    HIP_CHECK(hipFree(d_u32_sink));
    HIP_CHECK(hipFree(d_f32_sink));
    HIP_CHECK(hipStreamDestroy(stream));
    return 0;
}
