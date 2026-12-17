#include "shelf/models/qwen4/vision/vision_encoder.h"

#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/config.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace shelf::models::qwen4::vision {

namespace {

constexpr uint32_t kAttnBr = 64u;
constexpr uint32_t kAttnBc = 32u;
constexpr uint32_t kAttnKvPitch = 88u;
constexpr uint32_t kAttnPPitch = 36u;
constexpr float kLayerNormEps = 1e-6f;
constexpr float kRopeTheta = 10000.0f;

using wbf8_t = short __attribute__((ext_vector_type(8)));
using wf8_t = float __attribute__((ext_vector_type(8)));

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

__device__ __forceinline__ wf8_t wmma_bf16_16x16x16(wbf8_t a, wbf8_t b, wf8_t c) noexcept {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ wbf8_t wmma_pack_frag(uint2 a, uint2 b) noexcept {
    union { uint32_t w[4]; wbf8_t f; } u;
    u.w[0] = a.x; u.w[1] = a.y; u.w[2] = b.x; u.w[3] = b.y;
    return u.f;
}

__device__ __forceinline__ wbf8_t wmma_frag_nk(
    const uint16_t* src, uint32_t pitch, uint32_t row_base, uint32_t k_base, uint32_t lane) noexcept {
    const uint16_t* p = src + static_cast<std::size_t>(row_base + (lane & 15u)) * pitch
        + 4u * (lane >> 4u) + k_base;
    const uint2 a = *reinterpret_cast<const uint2*>(p);
    const uint2 b = *reinterpret_cast<const uint2*>(p + 8u);
    return wmma_pack_frag(a, b);
}

__device__ __forceinline__ wbf8_t wmma_frag_kn(
    const uint16_t* src, uint32_t pitch, uint32_t col_base, uint32_t k_base, uint32_t lane) noexcept {
    const uint32_t col = col_base + (lane & 15u);
    const uint32_t k0 = k_base + 4u * (lane >> 4u);
    union { uint16_t h[8]; wbf8_t f; } u;
    #pragma unroll
    for (uint32_t e = 0u; e < 4u; ++e) {
        u.h[e] = src[static_cast<std::size_t>(k0 + e) * pitch + col];
        u.h[4u + e] = src[static_cast<std::size_t>(k0 + 8u + e) * pitch + col];
    }
    return u.f;
}

__device__ __forceinline__ float halfwave16_max(float v) noexcept {
    v = fmaxf(v, __shfl_xor(v, 8, 16));
    v = fmaxf(v, __shfl_xor(v, 4, 16));
    v = fmaxf(v, __shfl_xor(v, 2, 16));
    v = fmaxf(v, __shfl_xor(v, 1, 16));
    return v;
}

__device__ __forceinline__ float halfwave16_sum(float v) noexcept {
    v += __shfl_xor(v, 8, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 1, 16);
    return v;
}

inline std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

__device__ __forceinline__ float bf16_to_f32_dev(uint16_t bits) noexcept {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_dev(float f) noexcept {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0u) return 0x7FC0u;
        return static_cast<uint16_t>(u >> 16u);
    }
    const uint32_t rounding_bias = 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16u);
}

__device__ __forceinline__ float wave32_sum(float v) noexcept {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__global__ void __launch_bounds__(256) vision_add_bias_pos_embed_kernel(
    const float* __restrict__ projected,
    bf16_t* __restrict__ hidden,
    const float* __restrict__ patch_bias,
    const bf16_t* __restrict__ pos_embed,
    const int32_t* __restrict__ pos_idx,
    const float* __restrict__ pos_w,
    uint32_t hidden_size) {
    const uint32_t row = blockIdx.x;
    const int32_t i0 = pos_idx[row * 4u + 0u];
    const int32_t i1 = pos_idx[row * 4u + 1u];
    const int32_t i2 = pos_idx[row * 4u + 2u];
    const int32_t i3 = pos_idx[row * 4u + 3u];
    const float w0 = pos_w[row * 4u + 0u];
    const float w1 = pos_w[row * 4u + 1u];
    const float w2 = pos_w[row * 4u + 2u];
    const float w3 = pos_w[row * 4u + 3u];

    const std::size_t row_off = static_cast<std::size_t>(row) * hidden_size;
    const bf16_t* p0 = pos_embed + static_cast<std::size_t>(i0) * hidden_size;
    const bf16_t* p1 = pos_embed + static_cast<std::size_t>(i1) * hidden_size;
    const bf16_t* p2 = pos_embed + static_cast<std::size_t>(i2) * hidden_size;
    const bf16_t* p3 = pos_embed + static_cast<std::size_t>(i3) * hidden_size;

    for (uint32_t d = threadIdx.x; d < hidden_size; d += 256u) {
        const float h = bf16_to_f32_dev(f32_to_bf16_dev(projected[row_off + d] + patch_bias[d]));
        const float pe =
            w0 * bf16_to_f32_dev(p0[d].data) +
            w1 * bf16_to_f32_dev(p1[d].data) +
            w2 * bf16_to_f32_dev(p2[d].data) +
            w3 * bf16_to_f32_dev(p3[d].data);
        hidden[row_off + d].data = f32_to_bf16_dev(h + bf16_to_f32_dev(f32_to_bf16_dev(pe)));
    }
}

__global__ void __launch_bounds__(256) vision_layernorm_kernel(
    const bf16_t* __restrict__ in,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    bf16_t* __restrict__ out,
    uint32_t hidden_size,
    float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const bf16_t* x_row = in + static_cast<std::size_t>(row) * hidden_size;
    bf16_t* y_row = out + static_cast<std::size_t>(row) * hidden_size;

    float local_vals[5];
    uint32_t n_cached = 0u;
    float sum = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = bf16_to_f32_dev(x_row[d].data);
        if (n_cached < 5u) local_vals[n_cached++] = v;
        sum += v;
    }

    __shared__ float s_buf[8];
    __shared__ float s_mean;
    __shared__ float s_inv_std;
    sum = wave32_sum(sum);
    if (lane == 0u) s_buf[wave] = sum;
    __syncthreads();
    if (wave == 0u) {
        float total_sum = (lane < 8u) ? s_buf[lane] : 0.0f;
        total_sum = wave32_sum(total_sum);
        if (lane == 0u) s_mean = total_sum / static_cast<float>(hidden_size);
    }
    __syncthreads();
    const float mean = s_mean;

    float var_sum = 0.0f;
    if (hidden_size <= 1280u) {
        for (uint32_t i = 0u; i < n_cached; ++i) {
            const float diff = local_vals[i] - mean;
            var_sum += diff * diff;
        }
    } else {
        for (uint32_t d = tid; d < hidden_size; d += 256u) {
            const float diff = bf16_to_f32_dev(x_row[d].data) - mean;
            var_sum += diff * diff;
        }
    }

    var_sum = wave32_sum(var_sum);
    if (lane == 0u) s_buf[wave] = var_sum;
    __syncthreads();
    if (wave == 0u) {
        float total_var = (lane < 8u) ? s_buf[lane] : 0.0f;
        total_var = wave32_sum(total_var);
        if (lane == 0u) s_inv_std = rsqrtf(total_var / static_cast<float>(hidden_size) + eps);
    }
    __syncthreads();
    const float inv_std = s_inv_std;

    if (hidden_size <= 1280u) {
        uint32_t idx = 0u;
        for (uint32_t d = tid; d < hidden_size; d += 256u) {
            const float v = (local_vals[idx++] - mean) * inv_std * weight[d] + bias[d];
            y_row[d].data = f32_to_bf16_dev(v);
        }
    } else {
        for (uint32_t d = tid; d < hidden_size; d += 256u) {
            const float v = (bf16_to_f32_dev(x_row[d].data) - mean) * inv_std * weight[d] + bias[d];
            y_row[d].data = f32_to_bf16_dev(v);
        }
    }
}

__global__ void __launch_bounds__(64) vision_qkv_bias_rope_kernel(
    bf16_t* __restrict__ q,
    bf16_t* __restrict__ k,
    bf16_t* __restrict__ v,
    const float* __restrict__ q_bias,
    const float* __restrict__ k_bias,
    const float* __restrict__ v_bias,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    uint32_t hidden_size,
    uint32_t head_dim) {
    const uint32_t row = blockIdx.x;
    const uint32_t head = blockIdx.y;
    const uint32_t half_d = head_dim >> 1u;
    const uint32_t d = threadIdx.x;
    if (d >= half_d) return;

    const std::size_t boff = static_cast<std::size_t>(head) * head_dim;
    const std::size_t off = static_cast<std::size_t>(row) * hidden_size + boff;
    const float c = cos_tab[static_cast<std::size_t>(row) * half_d + d];
    const float s = sin_tab[static_cast<std::size_t>(row) * half_d + d];

    const float q1 = bf16_to_f32_dev(q[off + d].data) + q_bias[boff + d];
    const float q2 = bf16_to_f32_dev(q[off + d + half_d].data) + q_bias[boff + d + half_d];
    q[off + d].data = f32_to_bf16_dev(q1 * c - q2 * s);
    q[off + d + half_d].data = f32_to_bf16_dev(q2 * c + q1 * s);

    const float k1 = bf16_to_f32_dev(k[off + d].data) + k_bias[boff + d];
    const float k2 = bf16_to_f32_dev(k[off + d + half_d].data) + k_bias[boff + d + half_d];
    k[off + d].data = f32_to_bf16_dev(k1 * c - k2 * s);
    k[off + d + half_d].data = f32_to_bf16_dev(k2 * c + k1 * s);

    const float v1 = bf16_to_f32_dev(v[off + d].data) + v_bias[boff + d];
    const float v2 = bf16_to_f32_dev(v[off + d + half_d].data) + v_bias[boff + d + half_d];
    v[off + d].data = f32_to_bf16_dev(v1);
    v[off + d + half_d].data = f32_to_bf16_dev(v2);
}

__global__ void __launch_bounds__(128) vision_flash_attn_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    const uint32_t* __restrict__ block_descs,
    uint32_t hidden_size,
    uint32_t head_dim,
    float scale) {
    constexpr uint32_t kDimTiles = 5u;
    const uint32_t head = blockIdx.x;
    const uint32_t blk = blockIdx.y;
    const uint32_t q_start = block_descs[blk * 4u + 0u];
    const uint32_t q_end = block_descs[blk * 4u + 1u];
    const uint32_t kv_start = block_descs[blk * 4u + 2u];
    const uint32_t kv_end = block_descs[blk * 4u + 3u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t lo = lane & 15u;
    const uint32_t hi = lane >> 4u;
    const uint32_t head_off = head * head_dim;

    const uint32_t q_row = q_start + wave * 16u + lo;
    const bool q_row_valid = q_row < q_end;
    const bf16_t* q_ptr = q_row_valid
        ? (q + static_cast<std::size_t>(q_row) * hidden_size + head_off)
        : nullptr;
    wbf8_t q_frag[kDimTiles];
    #pragma unroll
    for (uint32_t kt = 0u; kt < kDimTiles; ++kt) {
        const uint32_t k0 = kt * 16u + 4u * hi;
        union { uint16_t h[8]; wbf8_t f; } u;
        #pragma unroll
        for (uint32_t e = 0u; e < 4u; ++e) {
            const uint32_t d0 = k0 + e;
            const uint32_t d1 = k0 + 8u + e;
            u.h[e] = (q_row_valid && d0 < head_dim) ? q_ptr[d0].data : 0u;
            u.h[4u + e] = (q_row_valid && d1 < head_dim) ? q_ptr[d1].data : 0u;
        }
        q_frag[kt] = u.f;
    }

    wf8_t o_acc[kDimTiles];
    #pragma unroll
    for (uint32_t nt = 0u; nt < kDimTiles; ++nt) {
        o_acc[nt] = wf8_t{};
    }
    float row_m[8];
    float row_l[8];
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        row_m[e] = -INFINITY;
        row_l[e] = 0.0f;
    }

    __shared__ __attribute__((aligned(16))) uint16_t s_kv[kAttnBc][kAttnKvPitch];
    __shared__ __attribute__((aligned(16))) uint16_t s_p[4][16][kAttnPPitch];

    const uint32_t load_row = tid >> 2u;
    const uint32_t load_sub = tid & 3u;

    for (uint32_t kv_base = kv_start; kv_base < kv_end; kv_base += kAttnBc) {
        const uint32_t tile_len = min(kAttnBc, kv_end - kv_base);

        if (load_row < tile_len) {
            const bf16_t* k_ptr = k + static_cast<std::size_t>(kv_base + load_row) * hidden_size + head_off;
            #pragma unroll
            for (uint32_t c = load_sub * 4u; c < 80u; c += 16u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t d = c + j;
                    s_kv[load_row][d] = (d < head_dim) ? k_ptr[d].data : 0u;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t c = load_sub * 4u; c < 80u; c += 16u) {
                *reinterpret_cast<uint2*>(&s_kv[load_row][c]) = uint2{0u, 0u};
            }
        }
        __syncthreads();

        wf8_t s0 = wf8_t{};
        wf8_t s1 = wf8_t{};
        #pragma unroll
        for (uint32_t kt = 0u; kt < kDimTiles; ++kt) {
            const wbf8_t kb0 = wmma_frag_nk(&s_kv[0][0], kAttnKvPitch, 0u, kt * 16u, lane);
            const wbf8_t kb1 = wmma_frag_nk(&s_kv[0][0], kAttnKvPitch, 16u, kt * 16u, lane);
            s0 = wmma_bf16_16x16x16(q_frag[kt], kb0, s0);
            s1 = wmma_bf16_16x16x16(q_frag[kt], kb1, s1);
        }

        const bool col0_valid = lo < tile_len;
        const bool col1_valid = (16u + lo) < tile_len;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const float a = col0_valid ? (s0[e] * scale) : -INFINITY;
            const float b = col1_valid ? (s1[e] * scale) : -INFINITY;
            const float m_tile = halfwave16_max(fmaxf(a, b));
            const float m_old = row_m[e];
            const float m_new = fmaxf(m_old, m_tile);
            const float alpha = (m_old == -INFINITY) ? 0.0f : __expf(m_old - m_new);
            const float pa = col0_valid ? __expf(a - m_new) : 0.0f;
            const float pb = col1_valid ? __expf(b - m_new) : 0.0f;
            const float l_tile = halfwave16_sum(pa + pb);
            row_l[e] = row_l[e] * alpha + l_tile;
            row_m[e] = m_new;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kDimTiles; ++nt) {
                o_acc[nt][e] *= alpha;
            }
            const uint32_t r = 8u * hi + e;
            s_p[wave][r][lo] = f32_to_bf16_dev(pa);
            s_p[wave][r][16u + lo] = f32_to_bf16_dev(pb);
        }
        __syncthreads();

        if (load_row < tile_len) {
            const bf16_t* v_ptr = v + static_cast<std::size_t>(kv_base + load_row) * hidden_size + head_off;
            #pragma unroll
            for (uint32_t c = load_sub * 4u; c < 80u; c += 16u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t d = c + j;
                    s_kv[load_row][d] = (d < head_dim) ? v_ptr[d].data : 0u;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t c = load_sub * 4u; c < 80u; c += 16u) {
                *reinterpret_cast<uint2*>(&s_kv[load_row][c]) = uint2{0u, 0u};
            }
        }
        __syncthreads();

        const wbf8_t pa0 = wmma_frag_nk(&s_p[wave][0][0], kAttnPPitch, 0u, 0u, lane);
        const wbf8_t pa1 = wmma_frag_nk(&s_p[wave][0][0], kAttnPPitch, 0u, 16u, lane);
        #pragma unroll
        for (uint32_t nt = 0u; nt < kDimTiles; ++nt) {
            const wbf8_t vb0 = wmma_frag_kn(&s_kv[0][0], kAttnKvPitch, nt * 16u, 0u, lane);
            const wbf8_t vb1 = wmma_frag_kn(&s_kv[0][0], kAttnKvPitch, nt * 16u, 16u, lane);
            o_acc[nt] = wmma_bf16_16x16x16(pa0, vb0, o_acc[nt]);
            o_acc[nt] = wmma_bf16_16x16x16(pa1, vb1, o_acc[nt]);
        }
        __syncthreads();
    }

    const uint32_t row_base = q_start + wave * 16u + 8u * hi;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t r = row_base + e;
        if (r < q_end) {
            const float inv_l = (row_l[e] > 0.0f) ? (1.0f / row_l[e]) : 0.0f;
            bf16_t* out_ptr = out + static_cast<std::size_t>(r) * hidden_size + head_off;
            #pragma unroll
            for (uint32_t nt = 0u; nt < kDimTiles; ++nt) {
                const uint32_t d = nt * 16u + lo;
                if (d < head_dim) {
                    out_ptr[d].data = f32_to_bf16_dev(o_acc[nt][e] * inv_l);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) vision_add_bias_residual_kernel(
    bf16_t* __restrict__ residual,
    const bf16_t* __restrict__ addend,
    const float* __restrict__ bias,
    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const std::size_t off = static_cast<std::size_t>(row) * cols;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float v =
            bf16_to_f32_dev(residual[off + c].data) +
            bf16_to_f32_dev(addend[off + c].data) +
            bias[c];
        residual[off + c].data = f32_to_bf16_dev(v);
    }
}

__global__ void __launch_bounds__(256) vision_bias_gelu_tanh_pad_kernel(
    bf16_t* __restrict__ data,
    const float* __restrict__ bias,
    uint32_t valid_cols,
    uint32_t padded_cols) {
    const uint32_t row = blockIdx.x;
    const std::size_t off = static_cast<std::size_t>(row) * padded_cols;
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCubic = 0.044715f;
    for (uint32_t c = threadIdx.x; c < padded_cols; c += 256u) {
        if (c < valid_cols) {
            const float x = bf16_to_f32_dev(data[off + c].data) + bias[c];
            const float inner = kSqrt2OverPi * (x + kCubic * x * x * x);
            const float y = 0.5f * x * (1.0f + tanhf(inner));
            data[off + c].data = f32_to_bf16_dev(y);
        } else {
            data[off + c].data = 0u;
        }
    }
}

__global__ void __launch_bounds__(256) vision_bias_gelu_exact_kernel(
    bf16_t* __restrict__ data,
    const float* __restrict__ bias,
    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const std::size_t off = static_cast<std::size_t>(row) * cols;
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float x = bf16_to_f32_dev(data[off + c].data) + bias[c];
        const float y = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
        data[off + c].data = f32_to_bf16_dev(y);
    }
}

__global__ void __launch_bounds__(256) vision_add_bias_inplace_kernel(
    bf16_t* __restrict__ data,
    const float* __restrict__ bias,
    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const std::size_t off = static_cast<std::size_t>(row) * cols;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float v = bf16_to_f32_dev(data[off + c].data) + bias[c];
        data[off + c].data = f32_to_bf16_dev(v);
    }
}

template <typename Output>
Status run_bf16_gemm(
    const bf16_t* weight,
    const bf16_t* input,
    Output* output,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    static_assert(std::is_same_v<Output, bf16_t> || std::is_same_v<Output, float>);
    constexpr auto dtype = std::is_same_v<Output, float>
        ? kernel::Bf16GemmOutputDType::F32 : kernel::Bf16GemmOutputDType::BF16;
    constexpr uint32_t kWideRowBlock = kernel::kBf16WmmaWideRowTiles * kernel::kBf16WmmaRowTile;
    if (rows >= 512u && (rows % kWideRowBlock) != 0u) {
        const uint32_t aligned_rows = rows & ~(kWideRowBlock - 1u);
        Status st = run_bf16_gemm(weight, input, output, aligned_rows, out_features, k, stream);
        if (!st.ok()) return st;
        return run_bf16_gemm(
            weight,
            input + static_cast<std::size_t>(aligned_rows) * k,
            output + static_cast<std::size_t>(aligned_rows) * out_features,
            rows - aligned_rows, out_features, k, stream);
    }
    kernel::Bf16GemmConfig cfg{};
    cfg.id = (rows >= kernel::kBf16GemmWideMinRows)
        ? kernel::Bf16GemmConfigId::WmmaWide
        : kernel::Bf16GemmConfigId::Wmma;
    const hipError_t herr = kernel::launch_gemm_bf16(
        cfg, weight, input, output, dtype,
        rows, out_features, k, k, out_features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("vision bf16 gemm", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status run_vision_linear(
    const VisionLinearWeights& w,
    const bf16_t* input,
    bf16_t* output,
    uint32_t rows,
    const VisionWorkspace& ws,
    hipStream_t stream) {
    if (!w.is_exl3) {
        return run_bf16_gemm(w.weight_bf16, input, output, rows, w.out_features, w.in_features, stream);
    }
    const uint32_t k = w.in_padded;
    const uint32_t n = w.out_padded;
    const uint32_t ctl_words = (n / 128u) * 3u;
    const uint32_t scale_stride_bytes = (k / 128u) * 4u;

    hipError_t herr = kernel::launch_exl3_mul24_rotate_quantize_fast(
        input, k, w.suh, ws.exl3_codes, ws.exl3_scales,
        rows, k, k, scale_stride_bytes, stream, ws.exl3_ctl, ctl_words);
    if (herr != hipSuccess) {
        return Status::hip_error("vision exl3 rotate_quantize", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    herr = kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
        ws.exl3_codes, ws.exl3_scales, k, scale_stride_bytes,
        w.trellis, w.bits, ws.exl3_dense, ws.exl3_ctl,
        w.svh, output, n, rows, n, k, stream,
        /*split_cols=*/false, /*half=*/false, /*rate_blocks=*/nullptr, /*peer_out=*/nullptr);
    if (herr != hipSuccess) {
        return Status::hip_error("vision exl3 gemmd", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

struct WorkspaceSizing {
    std::size_t pixel_bytes = 0u;
    std::size_t hidden_bytes = 0u;
    std::size_t normed_bytes = 0u;
    std::size_t work_a_bytes = 0u;
    std::size_t dense_bytes = 0u;
    std::size_t codes_bytes = 0u;
    std::size_t scales_bytes = 0u;
    std::size_t ctl_bytes = 0u;
    std::size_t cos_sin_bytes = 0u;
    std::size_t pos_idx_bytes = 0u;
    std::size_t pos_w_bytes = 0u;
    std::size_t attn_blocks_bytes = 0u;
    uint32_t max_attn_blocks = 0u;
    std::size_t total_bytes = 0u;
};

WorkspaceSizing compute_workspace_sizing_from_bounds(
    const VisionConfig& cfg,
    uint32_t max_patches,
    uint32_t fc1_out_pad,
    uint32_t max_out_pad,
    std::size_t max_dense) {
    const uint32_t h = cfg.hidden_size;
    const uint32_t m2 = cfg.spatial_merge_size * cfg.spatial_merge_size;
    const uint32_t max_merged = std::max(1u, max_patches / m2);
    const uint32_t max_merger_k = cfg.merged_dim();
    const uint32_t max_block_k = std::max(h, fc1_out_pad);

    WorkspaceSizing s{};
    s.pixel_bytes = align_up(static_cast<std::size_t>(max_patches) * cfg.patch_dim() * sizeof(bf16_t), 256u);
    s.hidden_bytes = align_up(static_cast<std::size_t>(max_patches) * h * sizeof(bf16_t), 256u);
    s.normed_bytes = align_up(static_cast<std::size_t>(max_patches) * h * sizeof(bf16_t), 256u);

    const std::size_t qkv_slice_elems = align_up(static_cast<std::size_t>(max_patches) * h, 128u);
    const std::size_t work_a_elems = std::max<std::size_t>(
        3u * qkv_slice_elems,
        static_cast<std::size_t>(max_patches) * fc1_out_pad);
    s.work_a_bytes = align_up(work_a_elems * sizeof(bf16_t), 256u);

    s.dense_bytes = align_up(std::max<std::size_t>(max_dense, 256u), 256u);
    const std::size_t codes_needed = std::max(
        static_cast<std::size_t>(max_patches) * max_block_k,
        static_cast<std::size_t>(max_merged) * max_merger_k);
    s.codes_bytes = align_up(codes_needed, 256u);
    const std::size_t scales_needed = std::max(
        static_cast<std::size_t>(max_patches) * std::max<std::size_t>(1u, max_block_k / 128u),
        static_cast<std::size_t>(max_merged) * std::max<std::size_t>(1u, max_merger_k / 128u));
    s.scales_bytes = align_up(scales_needed * sizeof(float), 256u);
    const uint32_t ctl_words = std::max<uint32_t>(256u, ((max_out_pad + 127u) / 128u) * 3u);
    s.ctl_bytes = align_up(static_cast<std::size_t>(ctl_words) * sizeof(uint32_t), 256u);

    const uint32_t half_d = cfg.head_dim() >> 1u;
    s.cos_sin_bytes = align_up(2u * static_cast<std::size_t>(max_patches) * half_d * sizeof(float), 256u);
    s.pos_idx_bytes = align_up(4u * static_cast<std::size_t>(max_patches) * sizeof(int32_t), 256u);
    s.pos_w_bytes = align_up(4u * static_cast<std::size_t>(max_patches) * sizeof(float), 256u);

    s.max_attn_blocks = std::max<uint32_t>(max_patches / 4u + 64u, 256u);
    s.attn_blocks_bytes = align_up(4u * static_cast<std::size_t>(s.max_attn_blocks) * sizeof(uint32_t), 256u);

    s.total_bytes = s.pixel_bytes + s.hidden_bytes + s.normed_bytes + s.work_a_bytes +
                    s.dense_bytes + s.codes_bytes + s.scales_bytes + s.ctl_bytes +
                    s.cos_sin_bytes + s.pos_idx_bytes + s.pos_w_bytes + s.attn_blocks_bytes;
    return s;
}

WorkspaceSizing compute_workspace_sizing(const VisionWeights& weights, uint32_t max_patches) {
    const VisionConfig& cfg = weights.config;
    uint32_t fc1_out_pad = cfg.intermediate_size;
    uint32_t max_out_pad = std::max({cfg.hidden_size, cfg.intermediate_size,
                                     cfg.merged_dim(), cfg.out_hidden_size});
    std::size_t max_dense = 0u;
    auto consider_lin = [&](const VisionLinearWeights& lin) {
        max_out_pad = std::max(max_out_pad, lin.out_padded);
        if (lin.is_exl3) {
            max_dense = std::max(max_dense, static_cast<std::size_t>(lin.in_padded) * lin.out_padded);
        }
    };
    for (const auto& blk : weights.blocks) {
        fc1_out_pad = std::max(fc1_out_pad, blk.fc1.out_padded);
        consider_lin(blk.q_proj);
        consider_lin(blk.k_proj);
        consider_lin(blk.v_proj);
        consider_lin(blk.proj);
        consider_lin(blk.fc1);
        consider_lin(blk.fc2);
    }
    consider_lin(weights.merger_fc1);
    consider_lin(weights.merger_fc2);
    return compute_workspace_sizing_from_bounds(cfg, max_patches, fc1_out_pad, max_out_pad, max_dense);
}

VisionWorkspace slice_workspace(uint8_t* base, const WorkspaceSizing& s, uint32_t max_patches) {
    VisionWorkspace ws{};
    ws.max_patches = max_patches;
    ws.max_attn_blocks = s.max_attn_blocks;
    ws.total_bytes = s.total_bytes;

    std::size_t off = 0u;
    auto take = [&](std::size_t bytes) -> uint8_t* {
        uint8_t* ptr = base + off;
        off += bytes;
        return ptr;
    };
    ws.pixel_values = reinterpret_cast<bf16_t*>(take(s.pixel_bytes));
    ws.hidden = reinterpret_cast<bf16_t*>(take(s.hidden_bytes));
    ws.normed = reinterpret_cast<bf16_t*>(take(s.normed_bytes));
    ws.work_a = reinterpret_cast<bf16_t*>(take(s.work_a_bytes));
    ws.exl3_dense = reinterpret_cast<int8_t*>(take(s.dense_bytes));
    ws.exl3_codes = reinterpret_cast<int8_t*>(take(s.codes_bytes));
    ws.exl3_scales = reinterpret_cast<float*>(take(s.scales_bytes));
    ws.exl3_ctl = reinterpret_cast<uint32_t*>(take(s.ctl_bytes));
    ws.cos_sin = reinterpret_cast<float*>(take(s.cos_sin_bytes));
    ws.pos_idx = reinterpret_cast<int32_t*>(take(s.pos_idx_bytes));
    ws.pos_w = reinterpret_cast<float*>(take(s.pos_w_bytes));
    ws.attn_blocks = reinterpret_cast<uint32_t*>(take(s.attn_blocks_bytes));
    return ws;
}

struct ScopedStreamSync {
    hipStream_t stream = nullptr;
    bool active = true;
    ~ScopedStreamSync() {
        if (active) {
            (void)hipStreamSynchronize(stream);
        }
    }
};

struct ScopedVisionProfileEvents {
    bool enabled = false;
    bool failed = false;
    hipEvent_t ev[8]{};
    bool created[8]{};

    Status init(bool want_profile) {
        if (!want_profile) return Status::make_ok();
        for (int e = 0; e < 8; ++e) {
            const hipError_t err = hipEventCreate(&ev[e]);
            if (err != hipSuccess) {
                destroy_all();
                return Status::hip_error("vision profile hipEventCreate", hipGetErrorString(err), __FILE__, __LINE__);
            }
            created[e] = true;
        }
        enabled = true;
        return Status::make_ok();
    }

    Status record(int idx, hipStream_t stream) {
        if (!enabled) return Status::make_ok();
        const hipError_t err = hipEventRecord(ev[idx], stream);
        if (err != hipSuccess) {
            failed = true;
            return Status::hip_error("vision profile hipEventRecord", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Status add_elapsed(int a, int b, float& acc) {
        if (!enabled) return Status::make_ok();
        hipError_t err = hipEventSynchronize(ev[b]);
        if (err != hipSuccess) {
            failed = true;
            return Status::hip_error("vision profile hipEventSynchronize", hipGetErrorString(err), __FILE__, __LINE__);
        }
        float ms = 0.0f;
        err = hipEventElapsedTime(&ms, ev[a], ev[b]);
        if (err != hipSuccess) {
            failed = true;
            return Status::hip_error("vision profile hipEventElapsedTime", hipGetErrorString(err), __FILE__, __LINE__);
        }
        acc += ms;
        return Status::make_ok();
    }

    Status destroy_all() {
        Status first_err = Status::make_ok();
        for (int e = 0; e < 8; ++e) {
            if (!created[e]) continue;
            created[e] = false;
            const hipError_t err = hipEventDestroy(ev[e]);
            ev[e] = nullptr;
            if (err != hipSuccess && first_err.ok()) {
                first_err = Status::hip_error(
                    "vision profile hipEventDestroy", hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        enabled = false;
        return first_err;
    }

    ~ScopedVisionProfileEvents() {
        Status st = destroy_all();
        if (!st.ok()) {
            fprintf(stderr, "VISION_PROFILE_CLEANUP_ERROR: %s\n", st.message().c_str());
        }
    }
};

}  // namespace

Result<std::size_t> VisionEncoder::estimate_total_arena_bytes(
    const std::string& model_dir,
    const VisionConfig& config,
    uint32_t chunk_max_patches) {
    auto est_res = estimate_vision_weights(model_dir, config);
    if (!est_res.ok()) return est_res.status();
    const VisionWeightsEstimate& est = est_res.value();
    const WorkspaceSizing ws = compute_workspace_sizing_from_bounds(
        config, chunk_max_patches, est.max_fc1_out_padded,
        est.max_out_padded, est.max_exl3_dense_bytes);
    constexpr std::size_t kReserveCushion = 1024u * 1024u;
    return est.weights_arena_bytes + align_up(ws.total_bytes, 256u) + kReserveCushion;
}

Result<std::unique_ptr<VisionEncoder>> VisionEncoder::create(
    const std::string& model_dir,
    const VisionConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream,
    uint32_t chunk_max_patches) {
    auto weights_res = load_vision_weights(model_dir, config, arena, stream);
    if (!weights_res.ok()) return weights_res.status();

    auto enc = std::unique_ptr<VisionEncoder>(new VisionEncoder());
    enc->weights_ = weights_res.release();

    const WorkspaceSizing sizing = compute_workspace_sizing(enc->weights_, chunk_max_patches);
    auto ws_alloc = arena.allocate_aligned(sizing.total_bytes, 256u);
    if (!ws_alloc.ok()) return ws_alloc.status();
    enc->workspace_ = slice_workspace(
        static_cast<uint8_t*>(ws_alloc.value().data()), sizing, chunk_max_patches);
    return enc;
}

Status VisionEncoder::encode_chunk(
    const bf16_t* chunk_pixels_host,
    uint32_t chunk_patches,
    const uint32_t* chunk_grids,
    uint32_t chunk_images,
    bf16_t* chunk_out_dev,
    const VisionWorkspace& ws,
    hipStream_t stream) {
    const VisionConfig& cfg = weights_.config;
    const uint32_t h_dim = cfg.hidden_size;
    const uint32_t head_dim = cfg.head_dim();
    const uint32_t half_d = head_dim >> 1u;
    const uint32_t quarter_d = half_d >> 1u;
    const uint32_t side = cfg.num_grid_per_side();
    const uint32_t merge = cfg.spatial_merge_size;
    const uint32_t m2 = merge * merge;

    std::vector<float> inv_freq(quarter_d);
    for (uint32_t k = 0u; k < quarter_d; ++k) {
        inv_freq[k] = 1.0f / std::pow(kRopeTheta, static_cast<float>(2u * k) / static_cast<float>(half_d));
    }

    std::vector<int32_t> pos_idx_host(static_cast<std::size_t>(chunk_patches) * 4u);
    std::vector<float> pos_w_host(static_cast<std::size_t>(chunk_patches) * 4u);
    std::vector<float> cos_sin_host(static_cast<std::size_t>(chunk_patches) * half_d * 2u);
    float* cos_host = cos_sin_host.data();
    float* sin_host = cos_sin_host.data() + static_cast<std::size_t>(chunk_patches) * half_d;
    std::vector<uint32_t> attn_blocks_host;
    attn_blocks_host.reserve(static_cast<std::size_t>(ws.max_attn_blocks) * 4u);

    uint32_t patch_cursor = 0u;
    for (uint32_t img = 0u; img < chunk_images; ++img) {
        const uint32_t gt = chunk_grids[img * 3u + 0u];
        const uint32_t gh = chunk_grids[img * 3u + 1u];
        const uint32_t gw = chunk_grids[img * 3u + 2u];
        if (gt == 0u || gh == 0u || gw == 0u || (gh % merge) != 0u || (gw % merge) != 0u) {
            return Status::invalid_argument("invalid vision grid_thw dimensions", __FILE__, __LINE__);
        }
        uint64_t frame_len64 = 0u;
        uint64_t img_patches64 = 0u;
        if (!checked_mul_u64(gh, gw, frame_len64) ||
            !checked_mul_u64(gt, frame_len64, img_patches64) ||
            img_patches64 > chunk_patches - patch_cursor) {
            return Status::invalid_argument("vision grid_thw exceeds chunk_patches", __FILE__, __LINE__);
        }

        std::vector<int32_t> hf(gh), hc(gh), wf(gw), wc(gw);
        std::vector<float> hfrac(gh), wfrac(gw);
        for (uint32_t r = 0u; r < gh; ++r) {
            const float g = (gh > 1u) ? (static_cast<float>(r) * static_cast<float>(side - 1u) / static_cast<float>(gh - 1u)) : 0.0f;
            const int32_t fl = static_cast<int32_t>(g);
            hf[r] = fl;
            hc[r] = std::min(fl + 1, static_cast<int32_t>(side - 1u));
            hfrac[r] = g - static_cast<float>(fl);
        }
        for (uint32_t c = 0u; c < gw; ++c) {
            const float g = (gw > 1u) ? (static_cast<float>(c) * static_cast<float>(side - 1u) / static_cast<float>(gw - 1u)) : 0.0f;
            const int32_t fl = static_cast<int32_t>(g);
            wf[c] = fl;
            wc[c] = std::min(fl + 1, static_cast<int32_t>(side - 1u));
            wfrac[c] = g - static_cast<float>(fl);
        }

        const uint32_t bh_cnt = gh / merge;
        const uint32_t bw_cnt = gw / merge;
        const uint32_t frame_len = static_cast<uint32_t>(frame_len64);

        for (uint32_t f = 0u; f < gt; ++f) {
            const uint32_t frame_start = patch_cursor;
            const uint32_t frame_end = frame_start + frame_len;
            for (uint32_t qs = frame_start; qs < frame_end; qs += kAttnBr) {
                attn_blocks_host.push_back(qs);
                attn_blocks_host.push_back(std::min(qs + kAttnBr, frame_end));
                attn_blocks_host.push_back(frame_start);
                attn_blocks_host.push_back(frame_end);
            }

            for (uint32_t bh = 0u; bh < bh_cnt; ++bh) {
                for (uint32_t bw = 0u; bw < bw_cnt; ++bw) {
                    for (uint32_t mh = 0u; mh < merge; ++mh) {
                        for (uint32_t mw = 0u; mw < merge; ++mw) {
                            const uint32_t r = bh * merge + mh;
                            const uint32_t c = bw * merge + mw;
                            const std::size_t p4 = static_cast<std::size_t>(patch_cursor) * 4u;
                            pos_idx_host[p4 + 0u] = hf[r] * static_cast<int32_t>(side) + wf[c];
                            pos_idx_host[p4 + 1u] = hf[r] * static_cast<int32_t>(side) + wc[c];
                            pos_idx_host[p4 + 2u] = hc[r] * static_cast<int32_t>(side) + wf[c];
                            pos_idx_host[p4 + 3u] = hc[r] * static_cast<int32_t>(side) + wc[c];

                            pos_w_host[p4 + 0u] = (1.0f - hfrac[r]) * (1.0f - wfrac[c]);
                            pos_w_host[p4 + 1u] = (1.0f - hfrac[r]) * wfrac[c];
                            pos_w_host[p4 + 2u] = hfrac[r] * (1.0f - wfrac[c]);
                            pos_w_host[p4 + 3u] = hfrac[r] * wfrac[c];

                            const std::size_t roff = static_cast<std::size_t>(patch_cursor) * half_d;
                            const float rf = static_cast<float>(r);
                            const float cf = static_cast<float>(c);
                            for (uint32_t k = 0u; k < quarter_d; ++k) {
                                const float ah = rf * inv_freq[k];
                                const float aw = cf * inv_freq[k];
                                cos_host[roff + k] = std::cos(ah);
                                sin_host[roff + k] = std::sin(ah);
                                cos_host[roff + quarter_d + k] = std::cos(aw);
                                sin_host[roff + quarter_d + k] = std::sin(aw);
                            }
                            ++patch_cursor;
                        }
                    }
                }
            }
        }
    }
    if (patch_cursor != chunk_patches) {
        return Status::invalid_argument("vision chunk patch count mismatch", __FILE__, __LINE__);
    }
    const uint32_t num_attn_blocks = static_cast<uint32_t>(attn_blocks_host.size() / 4u);
    if (num_attn_blocks > ws.max_attn_blocks) {
        return Status::insufficient_memory("vision attention block table overflow", __FILE__, __LINE__);
    }

    ScopedStreamSync host_staging_sync{stream, true};

    auto h2d = [&](void* dst, const void* src, std::size_t bytes) -> Status {
        const hipError_t herr = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("vision chunk H2D", hipGetErrorString(herr), __FILE__, __LINE__);
        }
        return Status::make_ok();
    };
    Status st = h2d(ws.pixel_values, chunk_pixels_host,
                    static_cast<std::size_t>(chunk_patches) * cfg.patch_dim() * sizeof(bf16_t));
    if (!st.ok()) return st;
    st = h2d(ws.pos_idx, pos_idx_host.data(), pos_idx_host.size() * sizeof(int32_t));
    if (!st.ok()) return st;
    st = h2d(ws.pos_w, pos_w_host.data(), pos_w_host.size() * sizeof(float));
    if (!st.ok()) return st;
    st = h2d(ws.cos_sin, cos_sin_host.data(), cos_sin_host.size() * sizeof(float));
    if (!st.ok()) return st;
    st = h2d(ws.attn_blocks, attn_blocks_host.data(), attn_blocks_host.size() * sizeof(uint32_t));
    if (!st.ok()) return st;

    const float* cos_dev = ws.cos_sin;
    const float* sin_dev = ws.cos_sin + static_cast<std::size_t>(chunk_patches) * half_d;

    auto* projected = reinterpret_cast<float*>(ws.work_a);
    st = run_bf16_gemm(
        weights_.patch_embed_w, ws.pixel_values, projected,
        chunk_patches, h_dim, cfg.patch_dim(), stream);
    if (!st.ok()) return st;

    vision_add_bias_pos_embed_kernel<<<chunk_patches, 256, 0, stream>>>(
        projected, ws.hidden, weights_.patch_embed_b, weights_.pos_embed,
        ws.pos_idx, ws.pos_w, h_dim);
    if (hipError_t err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("vision pos_embed", hipGetErrorString(err), __FILE__, __LINE__);
    }

    const std::size_t qkv_slice_elems = align_up(static_cast<std::size_t>(chunk_patches) * h_dim, 128u);
    bf16_t* const q_buf = ws.work_a;
    bf16_t* const k_buf = ws.work_a + qkv_slice_elems;
    bf16_t* const v_buf = ws.work_a + 2u * qkv_slice_elems;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const char* prof_env = std::getenv("SHELF_VISION_PROFILE");
    const bool want_prof = (prof_env != nullptr && prof_env[0] != '\0' && std::strcmp(prof_env, "0") != 0);
    ScopedVisionProfileEvents prof;
    st = prof.init(want_prof);
    if (!st.ok()) return st;
    float t_ln = 0.0f, t_qkv = 0.0f, t_rope = 0.0f, t_attn = 0.0f, t_proj = 0.0f, t_mlp = 0.0f;

    for (uint32_t i = 0u; i < cfg.depth; ++i) {
        st = prof.record(0, stream);
        if (!st.ok()) return st;
        const VisionBlockWeights& blk = weights_.blocks[i];

        vision_layernorm_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.hidden, blk.norm1_w, blk.norm1_b, ws.normed, h_dim, kLayerNormEps);
        st = prof.record(1, stream);
        if (!st.ok()) return st;

        st = run_vision_linear(blk.q_proj, ws.normed, q_buf, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        st = run_vision_linear(blk.k_proj, ws.normed, k_buf, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        st = run_vision_linear(blk.v_proj, ws.normed, v_buf, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        st = prof.record(2, stream);
        if (!st.ok()) return st;

        vision_qkv_bias_rope_kernel<<<dim3(chunk_patches, cfg.num_heads), 64, 0, stream>>>(
            q_buf, k_buf, v_buf,
            blk.q_proj.bias, blk.k_proj.bias, blk.v_proj.bias,
            cos_dev, sin_dev, h_dim, head_dim);
        st = prof.record(3, stream);
        if (!st.ok()) return st;

        vision_flash_attn_kernel<<<dim3(cfg.num_heads, num_attn_blocks), 128, 0, stream>>>(
            q_buf, k_buf, v_buf, ws.normed,
            ws.attn_blocks, h_dim, head_dim, attn_scale);
        st = prof.record(4, stream);
        if (!st.ok()) return st;

        st = run_vision_linear(blk.proj, ws.normed, ws.work_a, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        vision_add_bias_residual_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.hidden, ws.work_a, blk.proj.bias, h_dim);
        st = prof.record(5, stream);
        if (!st.ok()) return st;

        vision_layernorm_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.hidden, blk.norm2_w, blk.norm2_b, ws.normed, h_dim, kLayerNormEps);

        st = run_vision_linear(blk.fc1, ws.normed, ws.work_a, chunk_patches, ws, stream);
        if (!st.ok()) return st;

        vision_bias_gelu_tanh_pad_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.work_a, blk.fc1.bias, cfg.intermediate_size, blk.fc1.out_padded);

        st = run_vision_linear(blk.fc2, ws.work_a, ws.normed, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        vision_add_bias_residual_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.hidden, ws.normed, blk.fc2.bias, h_dim);
        st = prof.record(6, stream);
        if (!st.ok()) return st;
        if (prof.enabled) {
            if (!(st = prof.add_elapsed(0, 1, t_ln)).ok()) return st;
            if (!(st = prof.add_elapsed(1, 2, t_qkv)).ok()) return st;
            if (!(st = prof.add_elapsed(2, 3, t_rope)).ok()) return st;
            if (!(st = prof.add_elapsed(3, 4, t_attn)).ok()) return st;
            if (!(st = prof.add_elapsed(4, 5, t_proj)).ok()) return st;
            if (!(st = prof.add_elapsed(5, 6, t_mlp)).ok()) return st;
        }

        if (hipError_t err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error("vision block kernel", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    if (prof.enabled) {
        fprintf(stderr, "PROF(M=%u): ln1=%.2f qkv=%.2f rope=%.2f attn=%.2f proj=%.2f mlp=%.2f sum=%.2f ms\n",
                chunk_patches, t_ln, t_qkv, t_rope, t_attn, t_proj, t_mlp,
                t_ln + t_qkv + t_rope + t_attn + t_proj + t_mlp);
        st = prof.destroy_all();
        if (!st.ok()) return st;
    }

    const uint32_t merged_rows = chunk_patches / m2;
    const uint32_t merged_dim = cfg.merged_dim();
    bf16_t* const merged_in = ws.work_a;
    bf16_t* const merged_h = ws.work_a + qkv_slice_elems;

    vision_layernorm_kernel<<<chunk_patches, 256, 0, stream>>>(
        ws.hidden, weights_.merger_norm_w, weights_.merger_norm_b, merged_in, h_dim, kLayerNormEps);

    st = run_vision_linear(weights_.merger_fc1, merged_in, merged_h, merged_rows, ws, stream);
    if (!st.ok()) return st;

    vision_bias_gelu_exact_kernel<<<merged_rows, 256, 0, stream>>>(
        merged_h, weights_.merger_fc1.bias, merged_dim);

    if (weights_.merger_fc2.out_padded != cfg.out_hidden_size) {
        return Status::unsupported("vision merger_fc2 padded out_dim mismatch", __FILE__, __LINE__);
    }
    st = run_vision_linear(weights_.merger_fc2, merged_h, chunk_out_dev, merged_rows, ws, stream);
    if (!st.ok()) return st;

    vision_add_bias_inplace_kernel<<<merged_rows, 256, 0, stream>>>(
        chunk_out_dev, weights_.merger_fc2.bias, cfg.out_hidden_size);

    if (hipError_t err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error("vision merger kernel", hipGetErrorString(err), __FILE__, __LINE__);
    }
    if (hipError_t err = hipStreamSynchronize(stream); err != hipSuccess) {
        return Status::hip_error("vision chunk sync", hipGetErrorString(err), __FILE__, __LINE__);
    }
    host_staging_sync.active = false;
    return Status::make_ok();
}

Status VisionEncoder::encode(
    const bf16_t* pixel_values_host,
    uint32_t num_patches,
    const uint32_t* grid_thw_host,
    uint32_t num_images,
    bf16_t* out_embeds_dev,
    uint32_t out_embed_rows,
    hipStream_t stream,
    double* encode_ms_out) {
    if (num_images == 0u || num_patches == 0u) {
        if (num_images != 0u || num_patches != 0u || out_embed_rows != 0u) {
            return Status::invalid_argument("inconsistent empty VisionEncoder::encode arguments", __FILE__, __LINE__);
        }
        if (encode_ms_out != nullptr) *encode_ms_out = 0.0;
        return Status::make_ok();
    }
    if (pixel_values_host == nullptr || grid_thw_host == nullptr || out_embeds_dev == nullptr) {
        return Status::invalid_argument("null pointer passed to VisionEncoder::encode", __FILE__, __LINE__);
    }
    const VisionConfig& cfg = weights_.config;
    const uint32_t merge = cfg.spatial_merge_size;
    if (merge == 0u) {
        return Status::invalid_state("invalid vision spatial_merge_size", __FILE__, __LINE__);
    }
    const uint32_t m2 = merge * merge;
    const uint32_t patch_dim = cfg.patch_dim();

    uint64_t total_patches = 0u;
    uint64_t total_merged = 0u;
    for (uint32_t i = 0u; i < num_images; ++i) {
        const uint32_t gt = grid_thw_host[static_cast<std::size_t>(i) * 3u + 0u];
        const uint32_t gh = grid_thw_host[static_cast<std::size_t>(i) * 3u + 1u];
        const uint32_t gw = grid_thw_host[static_cast<std::size_t>(i) * 3u + 2u];
        if (gt == 0u || gh == 0u || gw == 0u || (gh % merge) != 0u || (gw % merge) != 0u) {
            return Status::invalid_argument("invalid vision grid_thw dimensions", __FILE__, __LINE__);
        }
        uint64_t hw = 0u;
        uint64_t img_p = 0u;
        uint64_t mhw = 0u;
        uint64_t img_m = 0u;
        if (!checked_mul_u64(gh, gw, hw) ||
            !checked_mul_u64(gt, hw, img_p) ||
            !checked_add_u64(total_patches, img_p, total_patches) ||
            !checked_mul_u64(gh / merge, gw / merge, mhw) ||
            !checked_mul_u64(gt, mhw, img_m) ||
            !checked_add_u64(total_merged, img_m, total_merged)) {
            return Status::invalid_argument("vision grid_thw overflow", __FILE__, __LINE__);
        }
    }
    if (total_patches != num_patches) {
        return Status::invalid_argument("vision grid_thw sum does not match num_patches", __FILE__, __LINE__);
    }
    if (total_merged != out_embed_rows) {
        return Status::invalid_argument("vision out_embed_rows does not match merged grid rows", __FILE__, __LINE__);
    }

    const auto t0 = std::chrono::steady_clock::now();

    uint32_t img_begin = 0u;
    uint32_t patch_offset = 0u;
    uint32_t merged_offset = 0u;

    while (img_begin < num_images) {
        uint32_t img_end = img_begin;
        uint32_t chunk_patches = 0u;
        while (img_end < num_images) {
            const uint32_t gt = grid_thw_host[static_cast<std::size_t>(img_end) * 3u + 0u];
            const uint32_t gh = grid_thw_host[static_cast<std::size_t>(img_end) * 3u + 1u];
            const uint32_t gw = grid_thw_host[static_cast<std::size_t>(img_end) * 3u + 2u];
            const uint32_t img_p = gt * gh * gw;
            if (img_end > img_begin && img_p > workspace_.max_patches - chunk_patches) {
                break;
            }
            chunk_patches += img_p;
            ++img_end;
            if (chunk_patches >= workspace_.max_patches) break;
        }

        const bf16_t* chunk_pixels = pixel_values_host + static_cast<std::size_t>(patch_offset) * patch_dim;
        bf16_t* chunk_out = out_embeds_dev + static_cast<std::size_t>(merged_offset) * cfg.out_hidden_size;

        if (chunk_patches <= workspace_.max_patches) {
            Status st = encode_chunk(
                chunk_pixels, chunk_patches,
                grid_thw_host + static_cast<std::size_t>(img_begin) * 3u, img_end - img_begin,
                chunk_out, workspace_, stream);
            if (!st.ok()) return st;
        } else {
            const WorkspaceSizing sizing = compute_workspace_sizing(weights_, chunk_patches);
            void* tmp_buf = nullptr;
            hipError_t herr = hipMalloc(&tmp_buf, sizing.total_bytes);
            if (herr != hipSuccess) {
                return Status::insufficient_memory("vision oversized image temp workspace OOM", __FILE__, __LINE__);
            }
            const VisionWorkspace tmp_ws = slice_workspace(static_cast<uint8_t*>(tmp_buf), sizing, chunk_patches);
            Status st = encode_chunk(
                chunk_pixels, chunk_patches,
                grid_thw_host + static_cast<std::size_t>(img_begin) * 3u, img_end - img_begin,
                chunk_out, tmp_ws, stream);
            if (!st.ok()) {
                (void)hipStreamSynchronize(stream);
            }
            const hipError_t free_err = hipFree(tmp_buf);
            if (!st.ok()) {
                if (free_err != hipSuccess) {
                    fprintf(stderr, "VISION_TMP_WORKSPACE_FREE_ERROR: %s\n", hipGetErrorString(free_err));
                }
                return st;
            }
            if (free_err != hipSuccess) {
                return Status::hip_error("vision temp workspace hipFree", hipGetErrorString(free_err), __FILE__, __LINE__);
            }
        }

        patch_offset += chunk_patches;
        merged_offset += chunk_patches / m2;
        img_begin = img_end;
    }

    if (encode_ms_out != nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        *encode_ms_out = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return Status::make_ok();
}

}  // namespace shelf::models::qwen4::vision
