#include "shelf/models/muse_glimmer/vision/vision_encoder.h"

#include <shelf/core/gpu/scoped_device.h>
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

namespace shelf::models::muse_glimmer::vision {

namespace {

constexpr uint32_t kAttnBr = 64u;
constexpr uint32_t kAttnBc = 32u;
constexpr uint32_t kAttnKvPitch = 104u;  // 96 + 8 (208 bytes, 16-byte aligned)
constexpr uint32_t kAttnPPitch = 36u;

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

inline std::size_t align_up(std::size_t v, std::size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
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
    const uint16_t* p = src + static_cast<std::size_t>(row_base + (lane & 15u)) * pitch +
                        4u * (lane >> 4u) + k_base;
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

__device__ __forceinline__ float wave32_sum(float v) noexcept {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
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

// Gather projected[sp_perm[row]], add bilinear pos_embed (also indexed in sp_perm order),
// and store into hidden[row] in BF16.
__global__ void __launch_bounds__(256) muse_vision_pos_embed_permute_kernel(
    const float* __restrict__ projected,
    bf16_t* __restrict__ hidden,
    const bf16_t* __restrict__ pos_embed,
    const int32_t* __restrict__ sp_perm,
    const int32_t* __restrict__ pos_idx,
    const float* __restrict__ pos_w,
    uint32_t hidden_size) {
    const uint32_t row = blockIdx.x;
    const uint32_t orig_row = static_cast<uint32_t>(sp_perm[row]);
    const int32_t i0 = pos_idx[row * 4u + 0u];
    const int32_t i1 = pos_idx[row * 4u + 1u];
    const int32_t i2 = pos_idx[row * 4u + 2u];
    const int32_t i3 = pos_idx[row * 4u + 3u];
    const float w0 = pos_w[row * 4u + 0u];
    const float w1 = pos_w[row * 4u + 1u];
    const float w2 = pos_w[row * 4u + 2u];
    const float w3 = pos_w[row * 4u + 3u];

    const std::size_t src_off = static_cast<std::size_t>(orig_row) * hidden_size;
    const std::size_t dst_off = static_cast<std::size_t>(row) * hidden_size;
    const bf16_t* p0 = pos_embed + static_cast<std::size_t>(i0) * hidden_size;
    const bf16_t* p1 = pos_embed + static_cast<std::size_t>(i1) * hidden_size;
    const bf16_t* p2 = pos_embed + static_cast<std::size_t>(i2) * hidden_size;
    const bf16_t* p3 = pos_embed + static_cast<std::size_t>(i3) * hidden_size;

    for (uint32_t d = threadIdx.x; d < hidden_size; d += 256u) {
        const float h = projected[src_off + d];
        const float pe =
            w0 * bf16_to_f32_dev(p0[d].data) +
            w1 * bf16_to_f32_dev(p1[d].data) +
            w2 * bf16_to_f32_dev(p2[d].data) +
            w3 * bf16_to_f32_dev(p3[d].data);
        hidden[dst_off + d].data = f32_to_bf16_dev(h + pe);
    }
}

__global__ void __launch_bounds__(256) muse_vision_layernorm_kernel(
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

    float sum = 0.0f;
    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        sum += bf16_to_f32_dev(x_row[d].data);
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
    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        const float diff = bf16_to_f32_dev(x_row[d].data) - mean;
        var_sum += diff * diff;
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

    for (uint32_t d = tid; d < hidden_size; d += 256u) {
        const float v = (bf16_to_f32_dev(x_row[d].data) - mean) * inv_std * weight[d] + bias[d];
        y_row[d].data = f32_to_bf16_dev(v);
    }
}

__global__ void __launch_bounds__(64) muse_vision_qkv_bias_rope_kernel(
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

// Bidirectional WMMA Flash Attention supporting head_dim <= 96 (6 x 16 tiles).
__global__ void __launch_bounds__(128) muse_vision_flash_attn_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ out,
    const uint32_t* __restrict__ block_descs,
    uint32_t hidden_size,
    uint32_t head_dim,
    float scale) {
    constexpr uint32_t kDimTiles = 6u;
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
            const bf16_t* k_ptr =
                k + static_cast<std::size_t>(kv_base + load_row) * hidden_size + head_off;
            #pragma unroll
            for (uint32_t c = load_sub * 4u; c < 96u; c += 16u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t d = c + j;
                    s_kv[load_row][d] = (d < head_dim) ? k_ptr[d].data : 0u;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t c = load_sub * 4u; c < 96u; c += 16u) {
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
            const bf16_t* v_ptr =
                v + static_cast<std::size_t>(kv_base + load_row) * hidden_size + head_off;
            #pragma unroll
            for (uint32_t c = load_sub * 4u; c < 96u; c += 16u) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t d = c + j;
                    s_kv[load_row][d] = (d < head_dim) ? v_ptr[d].data : 0u;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t c = load_sub * 4u; c < 96u; c += 16u) {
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

__global__ void __launch_bounds__(256) muse_vision_add_bias_residual_kernel(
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

__global__ void __launch_bounds__(256) muse_vision_bias_gelu_exact_pad_kernel(
    bf16_t* __restrict__ data,
    const float* __restrict__ bias,
    uint32_t valid_cols,
    uint32_t padded_cols) {
    const uint32_t row = blockIdx.x;
    const std::size_t off = static_cast<std::size_t>(row) * padded_cols;
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    for (uint32_t c = threadIdx.x; c < padded_cols; c += 256u) {
        if (c < valid_cols) {
            const float x = bf16_to_f32_dev(data[off + c].data) + bias[c];
            const float y = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
            data[off + c].data = f32_to_bf16_dev(y);
        } else {
            data[off + c].data = 0u;
        }
    }
}

__global__ void __launch_bounds__(256) muse_vision_gelu_exact_inplace_kernel(
    bf16_t* __restrict__ data,
    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const std::size_t off = static_cast<std::size_t>(row) * cols;
    constexpr float kInvSqrt2 = 0.7071067811865475244f;
    for (uint32_t c = threadIdx.x; c < cols; c += 256u) {
        const float x = bf16_to_f32_dev(data[off + c].data);
        const float y = 0.5f * x * (1.0f + erff(x * kInvSqrt2));
        data[off + c].data = f32_to_bf16_dev(y);
    }
}

// Fused inverse window permutation + pixel-shuffle downsample (channel-outer, spatial-inner):
// out[o, c * m2 + s] = in[ds_sp_idx[o * m2 + s], c]
__global__ void __launch_bounds__(256) muse_vision_pixel_shuffle_kernel(
    const bf16_t* __restrict__ in,
    const int32_t* __restrict__ ds_sp_idx,
    bf16_t* __restrict__ out,
    uint32_t hidden_size,
    uint32_t m2) {
    const uint32_t o = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    __shared__ int32_t s_idx[16];
    if (tid < m2) {
        s_idx[tid] = ds_sp_idx[static_cast<std::size_t>(o) * m2 + tid];
    }
    __syncthreads();

    bf16_t* out_row = out + static_cast<std::size_t>(o) * hidden_size * m2;
    for (uint32_t c = tid; c < hidden_size; c += 256u) {
        const std::size_t base = static_cast<std::size_t>(c) * m2;
        for (uint32_t s = 0u; s < m2; ++s) {
            const std::size_t src_row = static_cast<std::size_t>(s_idx[s]);
            out_row[base + s] = in[src_row * hidden_size + c];
        }
    }
}

// Scaleless RMSNorm (perception_emb_norm) applied in-place on projected image embeddings.
__global__ void __launch_bounds__(256) muse_vision_rmsnorm_inplace_kernel(
    bf16_t* __restrict__ data,
    uint32_t cols,
    float eps) {
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    bf16_t* x_row = data + static_cast<std::size_t>(row) * cols;
    float sum_sq = 0.0f;
    for (uint32_t d = tid; d < cols; d += 256u) {
        const float v = bf16_to_f32_dev(x_row[d].data);
        sum_sq += v * v;
    }

    __shared__ float s_buf[8];
    __shared__ float s_inv_rms;
    sum_sq = wave32_sum(sum_sq);
    if (lane == 0u) s_buf[wave] = sum_sq;
    __syncthreads();
    if (wave == 0u) {
        float total_sq = (lane < 8u) ? s_buf[lane] : 0.0f;
        total_sq = wave32_sum(total_sq);
        if (lane == 0u) s_inv_rms = rsqrtf(total_sq / static_cast<float>(cols) + eps);
    }
    __syncthreads();
    const float inv_rms = s_inv_rms;

    for (uint32_t d = tid; d < cols; d += 256u) {
        const float v = bf16_to_f32_dev(x_row[d].data) * inv_rms;
        x_row[d].data = f32_to_bf16_dev(v);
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
        ? kernel::Bf16GemmOutputDType::F32
        : kernel::Bf16GemmOutputDType::BF16;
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
        return Status::hip_error(
            "muse_glimmer vision bf16 gemm", hipGetErrorString(herr), __FILE__, __LINE__);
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
        return run_bf16_gemm(
            w.weight_bf16, input, output, rows, w.out_features, w.in_features, stream);
    }
    const uint32_t k = w.in_padded;
    const uint32_t n = w.out_padded;
    const uint32_t ctl_words = (n / 128u) * 3u;
    const uint32_t scale_stride_bytes = (k / 128u) * 4u;

    hipError_t herr = kernel::launch_exl3_mul24_rotate_quantize_fast(
        input, k, w.suh, ws.exl3_codes, ws.exl3_scales,
        rows, k, k, scale_stride_bytes, stream, ws.exl3_ctl, ctl_words);
    if (herr != hipSuccess) {
        return Status::hip_error(
            "muse_glimmer vision exl3 rotate_quantize", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    herr = kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
        ws.exl3_codes, ws.exl3_scales, k, scale_stride_bytes,
        w.trellis, w.bits, ws.exl3_dense, ws.exl3_ctl,
        w.svh, output, n, rows, n, k, stream,
        /*split_cols=*/false, /*half=*/false, /*rate_blocks=*/nullptr, /*peer_out=*/nullptr);
    if (herr != hipSuccess) {
        return Status::hip_error(
            "muse_glimmer vision exl3 gemmd", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

struct WorkspaceSizing {
    std::size_t pixel_bytes = 0u;
    std::size_t hidden_bytes = 0u;
    std::size_t normed_bytes = 0u;
    std::size_t work_a_bytes = 0u;
    std::size_t output_bytes = 0u;
    std::size_t dense_bytes = 0u;
    std::size_t codes_bytes = 0u;
    std::size_t scales_bytes = 0u;
    std::size_t ctl_bytes = 0u;
    std::size_t cos_sin_bytes = 0u;
    std::size_t pos_idx_bytes = 0u;
    std::size_t pos_w_bytes = 0u;
    std::size_t sp_perm_bytes = 0u;
    std::size_t ds_sp_idx_bytes = 0u;
    std::size_t window_attn_blocks_bytes = 0u;
    std::size_t full_attn_blocks_bytes = 0u;
    uint32_t max_window_blocks = 0u;
    uint32_t max_full_blocks = 0u;
    std::size_t total_bytes = 0u;
};

WorkspaceSizing compute_workspace_sizing_from_bounds(
    const VisionConfig& cfg,
    uint32_t max_patches,
    uint32_t fc1_out_pad,
    uint32_t max_out_pad,
    std::size_t max_dense,
    bool include_stem = true,
    bool include_tail = true,
    bool include_output_buf = false) {
    const uint32_t h = cfg.hidden_size;
    const uint32_t m2 = cfg.merge_size * cfg.merge_size;
    const uint32_t max_merged = std::max(1u, max_patches / m2);
    const uint32_t max_proj_k = std::max(cfg.out_hidden_size, cfg.projector_hidden_size);
    const uint32_t max_block_k = std::max(h, fc1_out_pad);

    WorkspaceSizing s{};
    if (include_stem) {
        s.pixel_bytes = align_up(
            static_cast<std::size_t>(max_patches) * cfg.patch_dim_padded() * sizeof(bf16_t), 256u);
    }
    s.hidden_bytes = align_up(
        static_cast<std::size_t>(max_patches) * h * sizeof(bf16_t), 256u);
    s.normed_bytes = align_up(
        static_cast<std::size_t>(max_patches) * h * sizeof(bf16_t), 256u);

    const std::size_t qkv_slice_elems = align_up(static_cast<std::size_t>(max_patches) * h, 128u);
    const std::size_t adapter_slice_elems =
        align_up(static_cast<std::size_t>(max_merged) * cfg.projector_hidden_size, 128u);
    std::size_t work_a_elems = std::max<std::size_t>(
        3u * qkv_slice_elems,
        static_cast<std::size_t>(max_patches) * fc1_out_pad);
    if (include_stem) {
        // projected_f32 uses 2 bf16 slots per float element
        work_a_elems = std::max<std::size_t>(
            work_a_elems, 2u * static_cast<std::size_t>(max_patches) * h);
    }
    if (include_tail) {
        work_a_elems = std::max<std::size_t>(work_a_elems, 2u * adapter_slice_elems);
    }
    s.work_a_bytes = align_up(work_a_elems * sizeof(bf16_t), 256u);
    if (include_output_buf) {
        s.output_bytes = align_up(
            static_cast<std::size_t>(max_merged) * cfg.text_hidden_size * sizeof(bf16_t), 256u);
    }

    s.dense_bytes = align_up(std::max<std::size_t>(max_dense, 256u), 256u);
    const std::size_t codes_needed = include_tail
        ? std::max(
              static_cast<std::size_t>(max_patches) * max_block_k,
              static_cast<std::size_t>(max_merged) * max_proj_k)
        : static_cast<std::size_t>(max_patches) * max_block_k;
    s.codes_bytes = align_up(codes_needed, 256u);
    const std::size_t scales_needed = include_tail
        ? std::max(
              static_cast<std::size_t>(max_patches) * std::max<std::size_t>(1u, max_block_k / 128u),
              static_cast<std::size_t>(max_merged) * std::max<std::size_t>(1u, max_proj_k / 128u))
        : static_cast<std::size_t>(max_patches) * std::max<std::size_t>(1u, max_block_k / 128u);
    s.scales_bytes = align_up(scales_needed * sizeof(float), 256u);
    const uint32_t ctl_words = std::max<uint32_t>(256u, ((max_out_pad + 127u) / 128u) * 3u);
    s.ctl_bytes = align_up(static_cast<std::size_t>(ctl_words) * sizeof(uint32_t), 256u);

    const uint32_t half_d = cfg.head_dim() >> 1u;
    s.cos_sin_bytes = align_up(
        2u * static_cast<std::size_t>(max_patches) * half_d * sizeof(float), 256u);
    if (include_stem) {
        s.pos_idx_bytes = align_up(
            4u * static_cast<std::size_t>(max_patches) * sizeof(int32_t), 256u);
        s.pos_w_bytes = align_up(
            4u * static_cast<std::size_t>(max_patches) * sizeof(float), 256u);
        s.sp_perm_bytes = align_up(static_cast<std::size_t>(max_patches) * sizeof(int32_t), 256u);
    }
    if (include_tail) {
        s.ds_sp_idx_bytes = align_up(static_cast<std::size_t>(max_patches) * sizeof(int32_t), 256u);
    }

    if (m2 == 1u) {
        s.max_window_blocks = std::max<uint32_t>(max_patches + 128u, 512u);
        s.max_full_blocks = std::max<uint32_t>(max_patches + 128u, 256u);
    } else {
        s.max_window_blocks = std::max<uint32_t>(max_patches / 2u + 128u, 512u);
        s.max_full_blocks = std::max<uint32_t>(max_patches / 4u + 128u, 256u);
    }
    s.window_attn_blocks_bytes =
        align_up(4u * static_cast<std::size_t>(s.max_window_blocks) * sizeof(uint32_t), 256u);
    s.full_attn_blocks_bytes =
        align_up(4u * static_cast<std::size_t>(s.max_full_blocks) * sizeof(uint32_t), 256u);

    s.total_bytes = s.pixel_bytes + s.hidden_bytes + s.normed_bytes + s.work_a_bytes +
                    s.output_bytes +
                    s.dense_bytes + s.codes_bytes + s.scales_bytes + s.ctl_bytes +
                    s.cos_sin_bytes + s.pos_idx_bytes + s.pos_w_bytes +
                    s.sp_perm_bytes + s.ds_sp_idx_bytes +
                    s.window_attn_blocks_bytes + s.full_attn_blocks_bytes;
    return s;
}

WorkspaceSizing compute_workspace_sizing(
    const VisionWeights& weights,
    uint32_t max_patches,
    bool include_output_buf = false) {
    const VisionConfig& cfg = weights.config;
    uint32_t fc1_out_pad = cfg.intermediate_size;
    uint32_t max_out_pad = weights.stage.has_tail
        ? std::max({
              cfg.hidden_size,
              cfg.intermediate_size,
              cfg.out_hidden_size,
              cfg.projector_hidden_size,
              cfg.text_hidden_size,
          })
        : std::max(cfg.hidden_size, cfg.intermediate_size);
    std::size_t max_dense = 0u;
    auto consider_lin = [&](const VisionLinearWeights& lin) {
        max_out_pad = std::max(max_out_pad, lin.out_padded);
        if (lin.is_exl3) {
            max_dense = std::max(
                max_dense, static_cast<std::size_t>(lin.in_padded) * lin.out_padded);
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
    if (weights.stage.has_tail) {
        consider_lin(weights.adapter_fc1);
        consider_lin(weights.adapter_fc2);
        consider_lin(weights.vision_projection);
    }
    return compute_workspace_sizing_from_bounds(
        cfg, max_patches, fc1_out_pad, max_out_pad, max_dense,
        weights.stage.has_stem, weights.stage.has_tail, include_output_buf);
}

VisionWorkspace slice_workspace(uint8_t* base, const WorkspaceSizing& s, uint32_t max_patches) {
    VisionWorkspace ws{};
    ws.max_patches = max_patches;
    ws.max_window_blocks = s.max_window_blocks;
    ws.max_full_blocks = s.max_full_blocks;
    ws.total_bytes = s.total_bytes;

    std::size_t off = 0u;
    auto take = [&](std::size_t bytes) -> uint8_t* {
        if (bytes == 0u) return nullptr;
        uint8_t* ptr = base + off;
        off += bytes;
        return ptr;
    };
    ws.pixel_values = reinterpret_cast<bf16_t*>(take(s.pixel_bytes));
    ws.hidden = reinterpret_cast<bf16_t*>(take(s.hidden_bytes));
    ws.normed = reinterpret_cast<bf16_t*>(take(s.normed_bytes));
    ws.work_a = reinterpret_cast<bf16_t*>(take(s.work_a_bytes));
    ws.output_buf = reinterpret_cast<bf16_t*>(take(s.output_bytes));
    ws.exl3_dense = reinterpret_cast<int8_t*>(take(s.dense_bytes));
    ws.exl3_codes = reinterpret_cast<int8_t*>(take(s.codes_bytes));
    ws.exl3_scales = reinterpret_cast<float*>(take(s.scales_bytes));
    ws.exl3_ctl = reinterpret_cast<uint32_t*>(take(s.ctl_bytes));
    ws.cos_sin = reinterpret_cast<float*>(take(s.cos_sin_bytes));
    ws.pos_idx = reinterpret_cast<int32_t*>(take(s.pos_idx_bytes));
    ws.pos_w = reinterpret_cast<float*>(take(s.pos_w_bytes));
    ws.sp_perm = reinterpret_cast<int32_t*>(take(s.sp_perm_bytes));
    ws.ds_sp_idx = reinterpret_cast<int32_t*>(take(s.ds_sp_idx_bytes));
    ws.window_attn_blocks = reinterpret_cast<uint32_t*>(take(s.window_attn_blocks_bytes));
    ws.full_attn_blocks = reinterpret_cast<uint32_t*>(take(s.full_attn_blocks_bytes));
    return ws;
}

Status copy_between_devices(
    void* dst, int dst_dev, const void* src, int src_dev,
    std::size_t bytes, hipStream_t dst_stream) {
    if (bytes == 0u) return Status::make_ok();
    if (dst_dev == src_dev) {
        auto scope = gpu::ScopedDevice::create(dst_dev);
        if (!scope.ok()) return scope.status();
        const hipError_t herr = hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, dst_stream);
        if (herr != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision D2D copy", hipGetErrorString(herr), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    const hipError_t peer_err = hipMemcpyPeerAsync(dst, dst_dev, src, src_dev, bytes, dst_stream);
    if (peer_err == hipSuccess) {
        return Status::make_ok();
    }
    // Clear sticky peer error and fall back to host-staged copy.
    (void)hipGetLastError();
    std::vector<uint8_t> staging(bytes);
    {
        auto src_scope = gpu::ScopedDevice::create(src_dev);
        if (!src_scope.ok()) return src_scope.status();
        const hipError_t d2h = hipMemcpy(staging.data(), src, bytes, hipMemcpyDeviceToHost);
        if (d2h != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision stage D2H", hipGetErrorString(d2h), __FILE__, __LINE__);
        }
    }
    {
        auto dst_scope = gpu::ScopedDevice::create(dst_dev);
        if (!dst_scope.ok()) return dst_scope.status();
        const hipError_t h2d = hipMemcpy(dst, staging.data(), bytes, hipMemcpyHostToDevice);
        if (h2d != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision stage H2D", hipGetErrorString(h2d), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status run_vit_blocks(
    const VisionWeights& weights,
    const VisionWorkspace& ws,
    uint32_t chunk_patches,
    uint32_t num_window_blocks,
    uint32_t num_full_blocks,
    hipStream_t stream) {
    const VisionConfig& cfg = weights.config;
    const uint32_t h_dim = cfg.hidden_size;
    const uint32_t head_dim = cfg.head_dim();
    const uint32_t half_d = head_dim >> 1u;
    const float* cos_dev = ws.cos_sin;
    const float* sin_dev = ws.cos_sin + static_cast<std::size_t>(chunk_patches) * half_d;

    const std::size_t qkv_slice_elems = align_up(static_cast<std::size_t>(chunk_patches) * h_dim, 128u);
    bf16_t* const q_buf = ws.work_a;
    bf16_t* const k_buf = ws.work_a + qkv_slice_elems;
    bf16_t* const v_buf = ws.work_a + 2u * qkv_slice_elems;
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    for (uint32_t local_i = 0u; local_i < weights.blocks.size(); ++local_i) {
        const uint32_t global_i = weights.stage.layer_begin + local_i;
        const VisionBlockWeights& blk = weights.blocks[local_i];

        muse_vision_layernorm_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.hidden, blk.norm1_w, blk.norm1_b, ws.normed, h_dim, cfg.layer_norm_eps);

        Status st = run_vision_linear(blk.q_proj, ws.normed, q_buf, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        st = run_vision_linear(blk.k_proj, ws.normed, k_buf, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        st = run_vision_linear(blk.v_proj, ws.normed, v_buf, chunk_patches, ws, stream);
        if (!st.ok()) return st;

        muse_vision_qkv_bias_rope_kernel<<<dim3(chunk_patches, cfg.num_attention_heads), 64, 0, stream>>>(
            q_buf, k_buf, v_buf,
            blk.q_proj.bias, blk.k_proj.bias, blk.v_proj.bias,
            cos_dev, sin_dev, h_dim, head_dim);

        const bool is_full = cfg.is_full_attention[global_i] != 0u;
        const uint32_t* attn_descs = is_full ? ws.full_attn_blocks : ws.window_attn_blocks;
        const uint32_t num_blocks = is_full ? num_full_blocks : num_window_blocks;
        muse_vision_flash_attn_kernel<<<dim3(cfg.num_attention_heads, num_blocks), 128, 0, stream>>>(
            q_buf, k_buf, v_buf, ws.normed,
            attn_descs, h_dim, head_dim, attn_scale);

        st = run_vision_linear(blk.proj, ws.normed, ws.work_a, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        muse_vision_add_bias_residual_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.hidden, ws.work_a, blk.proj.bias, h_dim);

        muse_vision_layernorm_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.hidden, blk.norm2_w, blk.norm2_b, ws.normed, h_dim, cfg.layer_norm_eps);

        st = run_vision_linear(blk.fc1, ws.normed, ws.work_a, chunk_patches, ws, stream);
        if (!st.ok()) return st;

        muse_vision_bias_gelu_exact_pad_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.work_a, blk.fc1.bias, cfg.intermediate_size, blk.fc1.out_padded);

        st = run_vision_linear(blk.fc2, ws.work_a, ws.normed, chunk_patches, ws, stream);
        if (!st.ok()) return st;
        muse_vision_add_bias_residual_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.hidden, ws.normed, blk.fc2.bias, h_dim);

        if (hipError_t err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision block kernel", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status run_vit_tail(
    const VisionWeights& weights,
    const VisionWorkspace& ws,
    uint32_t chunk_patches,
    bf16_t* out_dev,
    hipStream_t stream) {
    const VisionConfig& cfg = weights.config;
    const uint32_t h_dim = cfg.hidden_size;
    const uint32_t m2 = cfg.merge_size * cfg.merge_size;

    // 5. ln_post (token-wise, commutes with inv_perm) -> ws.normed
    muse_vision_layernorm_kernel<<<chunk_patches, 256, 0, stream>>>(
        ws.hidden, weights.ln_post_w, weights.ln_post_b, ws.normed, h_dim, cfg.layer_norm_eps);

    // 6. Fused inverse window permutation + pixel-shuffle downsample -> ws.hidden [merged_rows, out_hidden_size]
    const uint32_t merged_rows = chunk_patches / m2;
    muse_vision_pixel_shuffle_kernel<<<merged_rows, 256, 0, stream>>>(
        ws.normed, ws.ds_sp_idx, ws.hidden, h_dim, m2);

    // 7. vision_adapter (fc1 -> gelu -> fc2 -> gelu) + vision_projection -> out_dev
    const std::size_t adapter_slice_elems =
        align_up(static_cast<std::size_t>(merged_rows) * cfg.projector_hidden_size, 128u);
    bf16_t* const adapter_h1 = ws.work_a;
    bf16_t* const adapter_h2 = ws.work_a + adapter_slice_elems;

    Status st = run_vision_linear(weights.adapter_fc1, ws.hidden, adapter_h1, merged_rows, ws, stream);
    if (!st.ok()) return st;
    muse_vision_gelu_exact_inplace_kernel<<<merged_rows, 256, 0, stream>>>(
        adapter_h1, cfg.projector_hidden_size);

    st = run_vision_linear(weights.adapter_fc2, adapter_h1, adapter_h2, merged_rows, ws, stream);
    if (!st.ok()) return st;
    muse_vision_gelu_exact_inplace_kernel<<<merged_rows, 256, 0, stream>>>(
        adapter_h2, cfg.projector_hidden_size);

    if (weights.vision_projection.out_padded != cfg.text_hidden_size) {
        return Status::unsupported(
            "muse_glimmer vision_projection padded out_dim mismatch", __FILE__, __LINE__);
    }
    st = run_vision_linear(
        weights.vision_projection, adapter_h2, out_dev, merged_rows, ws, stream);
    if (!st.ok()) return st;

    // 8. perception_emb_norm (scaleless RMSNorm, eps = text_config.rms_norm_eps)
    muse_vision_rmsnorm_inplace_kernel<<<merged_rows, 256, 0, stream>>>(
        out_dev, cfg.text_hidden_size, cfg.text_rms_norm_eps);

    if (hipError_t err = hipGetLastError(); err != hipSuccess) {
        return Status::hip_error(
            "muse_glimmer vision projector kernel", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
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

Result<VisionPipelineEstimate> VisionEncoder::estimate_pipeline_arena_bytes(
    const std::string& model_dir,
    const VisionConfig& config,
    uint32_t chunk_max_patches) {
    auto split_res = estimate_vision_weights_split(model_dir, config);
    if (!split_res.ok()) return split_res.status();
    const VisionSplitPlan& sp = split_res.value();
    constexpr std::size_t kReserveCushion = 1024u * 1024u;

    VisionPipelineEstimate out{};
    out.split_layer = sp.split_layer;
    if (config.num_hidden_layers < 2u || sp.split_layer == 0u ||
        sp.split_layer >= config.num_hidden_layers) {
        const WorkspaceSizing ws = compute_workspace_sizing_from_bounds(
            config, chunk_max_patches, sp.stage0.max_fc1_out_padded,
            sp.stage0.max_out_padded, sp.stage0.max_exl3_dense_bytes,
            /*include_stem=*/true, /*include_tail=*/true, /*include_output_buf=*/false);
        out.stage0_arena_bytes =
            sp.stage0.weights_arena_bytes + align_up(ws.total_bytes, 256u) + kReserveCushion;
        out.stage1_arena_bytes = 0u;
        return out;
    }

    const WorkspaceSizing ws0 = compute_workspace_sizing_from_bounds(
        config, chunk_max_patches, sp.stage0.max_fc1_out_padded,
        sp.stage0.max_out_padded, sp.stage0.max_exl3_dense_bytes,
        /*include_stem=*/true, /*include_tail=*/false, /*include_output_buf=*/false);
    const WorkspaceSizing ws1 = compute_workspace_sizing_from_bounds(
        config, chunk_max_patches, sp.stage1.max_fc1_out_padded,
        sp.stage1.max_out_padded, sp.stage1.max_exl3_dense_bytes,
        /*include_stem=*/false, /*include_tail=*/true, /*include_output_buf=*/true);
    out.stage0_arena_bytes =
        sp.stage0.weights_arena_bytes + align_up(ws0.total_bytes, 256u) + kReserveCushion;
    out.stage1_arena_bytes =
        sp.stage1.weights_arena_bytes + align_up(ws1.total_bytes, 256u) + kReserveCushion;
    return out;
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

Result<std::unique_ptr<VisionEncoder>> VisionEncoder::create_pipelined(
    const std::string& model_dir,
    const VisionConfig& config,
    const VisionStageDevice& stage0,
    const VisionStageDevice& stage1,
    uint32_t chunk_max_patches) {
    if (stage0.arena == nullptr || stage1.arena == nullptr) {
        return Status::invalid_argument(
            "muse_glimmer pipelined vision requires valid arenas for both stages",
            __FILE__, __LINE__);
    }
    auto split_res = estimate_vision_weights_split(model_dir, config);
    if (!split_res.ok()) return split_res.status();
    const uint32_t split_layer = split_res.value().split_layer;
    if (config.num_hidden_layers < 2u || split_layer == 0u ||
        split_layer >= config.num_hidden_layers) {
        auto scope = gpu::ScopedDevice::create(stage0.device_id);
        if (!scope.ok()) return scope.status();
        return create(model_dir, config, *stage0.arena, stage0.stream, chunk_max_patches);
    }

    auto enc = std::unique_ptr<VisionEncoder>(new VisionEncoder());
    {
        auto scope0 = gpu::ScopedDevice::create(stage0.device_id);
        if (!scope0.ok()) return scope0.status();
        const VisionStageSlice slice0{0u, split_layer, /*has_stem=*/true, /*has_tail=*/false};
        auto w0_res = load_vision_weights_stage(
            model_dir, config, slice0, *stage0.arena, stage0.stream);
        if (!w0_res.ok()) return w0_res.status();
        enc->weights_ = w0_res.release();

        const WorkspaceSizing sizing0 = compute_workspace_sizing(
            enc->weights_, chunk_max_patches, /*include_output_buf=*/false);
        auto ws0_alloc = stage0.arena->allocate_aligned(sizing0.total_bytes, 256u);
        if (!ws0_alloc.ok()) return ws0_alloc.status();
        enc->workspace_ = slice_workspace(
            static_cast<uint8_t*>(ws0_alloc.value().data()), sizing0, chunk_max_patches);
    }
    {
        auto scope1 = gpu::ScopedDevice::create(stage1.device_id);
        if (!scope1.ok()) return scope1.status();
        const VisionStageSlice slice1{
            split_layer, config.num_hidden_layers, /*has_stem=*/false, /*has_tail=*/true};
        auto w1_res = load_vision_weights_stage(
            model_dir, config, slice1, *stage1.arena, stage1.stream);
        if (!w1_res.ok()) return w1_res.status();
        enc->stage1_weights_ = w1_res.release();

        const WorkspaceSizing sizing1 = compute_workspace_sizing(
            enc->stage1_weights_, chunk_max_patches, /*include_output_buf=*/true);
        auto ws1_alloc = stage1.arena->allocate_aligned(sizing1.total_bytes, 256u);
        if (!ws1_alloc.ok()) return ws1_alloc.status();
        enc->stage1_workspace_ = slice_workspace(
            static_cast<uint8_t*>(ws1_alloc.value().data()), sizing1, chunk_max_patches);
    }
    enc->pipelined_ = true;
    enc->stage0_device_ = stage0.device_id;
    enc->stage1_device_ = stage1.device_id;
    enc->stage1_stream_ = stage1.stream;
    return enc;
}

Status VisionEncoder::encode_chunk(
    const bf16_t* chunk_pixels_host,
    uint32_t chunk_patches,
    const uint32_t* chunk_grids,
    uint32_t chunk_images,
    bf16_t* chunk_out_dev,
    const VisionWorkspace& ws,
    const VisionWorkspace* stage1_ws,
    hipStream_t stream) {
    const VisionConfig& cfg = weights_.config;
    const uint32_t h_dim = cfg.hidden_size;
    const uint32_t head_dim = cfg.head_dim();
    const uint32_t half_d = head_dim >> 1u;
    const uint32_t quarter_d = half_d >> 1u;
    const uint32_t merge = cfg.merge_size;
    const uint32_t m2 = merge * merge;
    const uint32_t win_h = cfg.pos_emb_height;
    const uint32_t win_w = cfg.pos_emb_width;
    const uint32_t patch_dim = cfg.patch_dim();
    const uint32_t patch_dim_padded = cfg.patch_dim_padded();

    std::vector<float> inv_freq(quarter_d);
    for (uint32_t k = 0u; k < quarter_d; ++k) {
        inv_freq[k] = 1.0f / std::pow(
            cfg.rope_theta, static_cast<float>(2u * k) / static_cast<float>(half_d));
    }

    std::vector<int32_t> sp_perm_host(chunk_patches, 0);
    std::vector<int32_t> ds_sp_idx_host(chunk_patches, 0);
    std::vector<int32_t> pos_idx_host(static_cast<std::size_t>(chunk_patches) * 4u, 0);
    std::vector<float> pos_w_host(static_cast<std::size_t>(chunk_patches) * 4u, 0.0f);
    std::vector<float> cos_sin_host(static_cast<std::size_t>(chunk_patches) * half_d * 2u, 0.0f);
    float* cos_host = cos_sin_host.data();
    float* sin_host = cos_sin_host.data() + static_cast<std::size_t>(chunk_patches) * half_d;
    std::vector<uint32_t> window_attn_blocks_host;
    std::vector<uint32_t> full_attn_blocks_host;
    window_attn_blocks_host.reserve(static_cast<std::size_t>(ws.max_window_blocks) * 4u);
    full_attn_blocks_host.reserve(static_cast<std::size_t>(ws.max_full_blocks) * 4u);

    uint32_t frame_offset = 0u;
    uint32_t merged_cursor = 0u;

    for (uint32_t img = 0u; img < chunk_images; ++img) {
        const uint32_t gt = chunk_grids[img * 3u + 0u];
        const uint32_t gh = chunk_grids[img * 3u + 1u];
        const uint32_t gw = chunk_grids[img * 3u + 2u];
        if (gt != 1u) {
            return Status::unsupported(
                "muse_glimmer vision video frames (grid_t > 1) are not supported",
                __FILE__, __LINE__);
        }
        if (gh == 0u || gw == 0u || (gh % merge) != 0u || (gw % merge) != 0u) {
            return Status::invalid_argument(
                "invalid muse_glimmer vision grid_thw dimensions", __FILE__, __LINE__);
        }
        uint64_t frame_len64 = 0u;
        if (!checked_mul_u64(gh, gw, frame_len64) ||
            frame_len64 > chunk_patches - frame_offset) {
            return Status::invalid_argument(
                "muse_glimmer vision grid_thw exceeds chunk_patches", __FILE__, __LINE__);
        }
        const uint32_t frame_len = static_cast<uint32_t>(frame_len64);

        // Precompute bilinear position embedding indices & weights in raster order (0..frame_len-1).
        // Matches F.grid_sample(align_corners=False, padding_mode="zeros").
        // use_ij_pos_encoding=true (MuseGlimmer 1.5): eff_h=gh, eff_w=gw.
        // use_ij_pos_encoding=false (MuseGlimmer 1.0): eff_h=gw, eff_w=gh (swapped xy meshgrid).
        const uint32_t eff_h = cfg.use_ij_pos_encoding ? gh : gw;
        const uint32_t eff_w = cfg.use_ij_pos_encoding ? gw : gh;
        std::vector<int32_t> raster_pos_idx(static_cast<std::size_t>(frame_len) * 4u);
        std::vector<float> raster_pos_w(static_cast<std::size_t>(frame_len) * 4u);
        {
            const int32_t ph = static_cast<int32_t>(cfg.pos_emb_height);
            const int32_t pw = static_cast<int32_t>(cfg.pos_emb_width);
            const float scale_h = static_cast<float>(static_cast<double>(ph) / static_cast<double>(eff_h));
            const float scale_w = static_cast<float>(static_cast<double>(pw) / static_cast<double>(eff_w));

            std::vector<int32_t> hf(eff_h), hc(eff_h), wf(eff_w), wc(eff_w);
            std::vector<float> hfrac(eff_h), wfrac(eff_w);
            std::vector<uint8_t> hf_ok(eff_h), hc_ok(eff_h), wf_ok(eff_w), wc_ok(eff_w);

            for (uint32_t r = 0u; r < eff_h; ++r) {
                const float g = (static_cast<float>(r) + 0.5f) * scale_h - 0.5f;
                const int32_t fl = static_cast<int32_t>(std::floor(g));
                const int32_t cl = fl + 1;
                hfrac[r] = g - static_cast<float>(fl);
                hf_ok[r] = (fl >= 0 && fl < ph) ? 1u : 0u;
                hc_ok[r] = (cl >= 0 && cl < ph) ? 1u : 0u;
                hf[r] = std::clamp(fl, 0, ph - 1);
                hc[r] = std::clamp(cl, 0, ph - 1);
            }
            for (uint32_t c = 0u; c < eff_w; ++c) {
                const float g = (static_cast<float>(c) + 0.5f) * scale_w - 0.5f;
                const int32_t fl = static_cast<int32_t>(std::floor(g));
                const int32_t cl = fl + 1;
                wfrac[c] = g - static_cast<float>(fl);
                wf_ok[c] = (fl >= 0 && fl < pw) ? 1u : 0u;
                wc_ok[c] = (cl >= 0 && cl < pw) ? 1u : 0u;
                wf[c] = std::clamp(fl, 0, pw - 1);
                wc[c] = std::clamp(cl, 0, pw - 1);
            }

            uint32_t flat = 0u;
            for (uint32_t r = 0u; r < eff_h; ++r) {
                const int32_t r0 = hf[r] * pw;
                const int32_t r1 = hc[r] * pw;
                const float wy0 = 1.0f - hfrac[r];
                const float wy1 = hfrac[r];
                for (uint32_t c = 0u; c < eff_w; ++c, ++flat) {
                    const std::size_t p4 = static_cast<std::size_t>(flat) * 4u;
                    raster_pos_idx[p4 + 0u] = r0 + wf[c];
                    raster_pos_idx[p4 + 1u] = r0 + wc[c];
                    raster_pos_idx[p4 + 2u] = r1 + wf[c];
                    raster_pos_idx[p4 + 3u] = r1 + wc[c];

                    const float wx0 = 1.0f - wfrac[c];
                    const float wx1 = wfrac[c];
                    raster_pos_w[p4 + 0u] = (hf_ok[r] && wf_ok[c]) ? (wy0 * wx0) : 0.0f;
                    raster_pos_w[p4 + 1u] = (hf_ok[r] && wc_ok[c]) ? (wy0 * wx1) : 0.0f;
                    raster_pos_w[p4 + 2u] = (hc_ok[r] && wf_ok[c]) ? (wy1 * wx0) : 0.0f;
                    raster_pos_w[p4 + 3u] = (hc_ok[r] && wc_ok[c]) ? (wy1 * wx1) : 0.0f;
                }
            }
        }

        // Sparse window grouping (win_h x win_w) + inverse permutation + 2D RoPE [w, h] 1-indexed.
        const uint32_t nwin_h = (gh + win_h - 1u) / win_h;
        const uint32_t nwin_w = (gw + win_w - 1u) / win_w;
        std::vector<int32_t> inv_perm_local(frame_len, 0);
        uint32_t sp_cursor = frame_offset;

        for (uint32_t wy = 0u; wy < nwin_h; ++wy) {
            for (uint32_t wx = 0u; wx < nwin_w; ++wx) {
                const uint32_t seg_start = sp_cursor;
                for (uint32_t hh = 0u; hh < win_h; ++hh) {
                    const uint32_t gy = wy * win_h + hh;
                    if (gy >= gh) break;
                    for (uint32_t ww = 0u; ww < win_w; ++ww) {
                        const uint32_t gx = wx * win_w + ww;
                        if (gx >= gw) break;
                        const uint32_t orig_local = gy * gw + gx;
                        sp_perm_host[sp_cursor] = static_cast<int32_t>(frame_offset + orig_local);
                        inv_perm_local[orig_local] = static_cast<int32_t>(sp_cursor);

                        const std::size_t dst4 = static_cast<std::size_t>(sp_cursor) * 4u;
                        const std::size_t src4 = static_cast<std::size_t>(orig_local) * 4u;
                        for (uint32_t k = 0u; k < 4u; ++k) {
                            pos_idx_host[dst4 + k] = raster_pos_idx[src4 + k];
                            pos_w_host[dst4 + k] = raster_pos_w[src4 + k];
                        }

                        // 2D RoPE: 1-indexed [freq_w, freq_h]
                        const std::size_t roff = static_cast<std::size_t>(sp_cursor) * half_d;
                        const float wf_pos = static_cast<float>(gx + 1u);
                        const float hf_pos = static_cast<float>(gy + 1u);
                        for (uint32_t k = 0u; k < quarter_d; ++k) {
                            const float aw = wf_pos * inv_freq[k];
                            const float ah = hf_pos * inv_freq[k];
                            cos_host[roff + k] = std::cos(aw);
                            sin_host[roff + k] = std::sin(aw);
                            cos_host[roff + quarter_d + k] = std::cos(ah);
                            sin_host[roff + quarter_d + k] = std::sin(ah);
                        }
                        ++sp_cursor;
                    }
                }
                const uint32_t seg_end = sp_cursor;
                for (uint32_t qs = seg_start; qs < seg_end; qs += kAttnBr) {
                    window_attn_blocks_host.push_back(qs);
                    window_attn_blocks_host.push_back(std::min(qs + kAttnBr, seg_end));
                    window_attn_blocks_host.push_back(seg_start);
                    window_attn_blocks_host.push_back(seg_end);
                }
            }
        }

        const uint32_t frame_end = frame_offset + frame_len;
        for (uint32_t qs = frame_offset; qs < frame_end; qs += kAttnBr) {
            full_attn_blocks_host.push_back(qs);
            full_attn_blocks_host.push_back(std::min(qs + kAttnBr, frame_end));
            full_attn_blocks_host.push_back(frame_offset);
            full_attn_blocks_host.push_back(frame_end);
        }

        // Fused inverse-perm + pixel-shuffle index map:
        // For merged output token o = bh * (gw/merge) + bw and sub-patch s = mh * merge + mw,
        // ds_sp_idx[o * m2 + s] = inv_perm[raster_idx(bh*merge + mh, bw*merge + mw)].
        const uint32_t bh_cnt = gh / merge;
        const uint32_t bw_cnt = gw / merge;
        for (uint32_t bh = 0u; bh < bh_cnt; ++bh) {
            for (uint32_t bw = 0u; bw < bw_cnt; ++bw) {
                for (uint32_t mh = 0u; mh < merge; ++mh) {
                    for (uint32_t mw = 0u; mw < merge; ++mw) {
                        const uint32_t gy = bh * merge + mh;
                        const uint32_t gx = bw * merge + mw;
                        const uint32_t orig_local = gy * gw + gx;
                        ds_sp_idx_host[static_cast<std::size_t>(merged_cursor) * m2 +
                                       mh * merge + mw] = inv_perm_local[orig_local];
                    }
                }
                ++merged_cursor;
            }
        }

        frame_offset += frame_len;
    }

    if (frame_offset != chunk_patches) {
        return Status::invalid_argument(
            "muse_glimmer vision chunk patch count mismatch", __FILE__, __LINE__);
    }
    const uint32_t num_window_blocks = static_cast<uint32_t>(window_attn_blocks_host.size() / 4u);
    const uint32_t num_full_blocks = static_cast<uint32_t>(full_attn_blocks_host.size() / 4u);
    if (num_window_blocks > ws.max_window_blocks || num_full_blocks > ws.max_full_blocks) {
        return Status::insufficient_memory(
            "muse_glimmer vision attention block table overflow", __FILE__, __LINE__);
    }
    if (num_window_blocks > 65535u || num_full_blocks > 65535u) {
        return Status::unsupported(
            "muse_glimmer vision attention block count exceeds gridDim.y limit",
            __FILE__, __LINE__);
    }

    std::vector<bf16_t> padded_pixels_host;
    const bf16_t* pixels_upload_ptr = chunk_pixels_host;
    if (patch_dim != patch_dim_padded) {
        padded_pixels_host.assign(
            static_cast<std::size_t>(chunk_patches) * patch_dim_padded, bf16_t{0u});
        for (uint32_t r = 0u; r < chunk_patches; ++r) {
            std::memcpy(
                padded_pixels_host.data() + static_cast<std::size_t>(r) * patch_dim_padded,
                chunk_pixels_host + static_cast<std::size_t>(r) * patch_dim,
                static_cast<std::size_t>(patch_dim) * sizeof(bf16_t));
        }
        pixels_upload_ptr = padded_pixels_host.data();
    }

    auto h2d = [](void* dst, const void* src, std::size_t bytes, hipStream_t s) -> Status {
        if (bytes == 0u || dst == nullptr) return Status::make_ok();
        const hipError_t herr = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, s);
        if (herr != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision chunk H2D", hipGetErrorString(herr), __FILE__, __LINE__);
        }
        return Status::make_ok();
    };

    const bool run_pipelined = pipelined_ && stage1_ws != nullptr;
    {
        std::optional<gpu::ScopedDevice> scope0;
        if (run_pipelined) {
            auto s0 = gpu::ScopedDevice::create(stage0_device_);
            if (!s0.ok()) return s0.status();
            scope0.emplace(s0.release());
        }
        ScopedStreamSync host_staging_sync{stream, true};

        Status st = h2d(ws.pixel_values, pixels_upload_ptr,
                        static_cast<std::size_t>(chunk_patches) * patch_dim_padded * sizeof(bf16_t),
                        stream);
        if (!st.ok()) return st;
        st = h2d(ws.sp_perm, sp_perm_host.data(), sp_perm_host.size() * sizeof(int32_t), stream);
        if (!st.ok()) return st;
        if (!run_pipelined) {
            st = h2d(ws.ds_sp_idx, ds_sp_idx_host.data(), ds_sp_idx_host.size() * sizeof(int32_t),
                     stream);
            if (!st.ok()) return st;
        }
        st = h2d(ws.pos_idx, pos_idx_host.data(), pos_idx_host.size() * sizeof(int32_t), stream);
        if (!st.ok()) return st;
        st = h2d(ws.pos_w, pos_w_host.data(), pos_w_host.size() * sizeof(float), stream);
        if (!st.ok()) return st;
        st = h2d(ws.cos_sin, cos_sin_host.data(), cos_sin_host.size() * sizeof(float), stream);
        if (!st.ok()) return st;
        st = h2d(ws.window_attn_blocks, window_attn_blocks_host.data(),
                 window_attn_blocks_host.size() * sizeof(uint32_t), stream);
        if (!st.ok()) return st;
        st = h2d(ws.full_attn_blocks, full_attn_blocks_host.data(),
                 full_attn_blocks_host.size() * sizeof(uint32_t), stream);
        if (!st.ok()) return st;

        // 1. Patch embedding GEMM (raster order, F32 output)
        auto* projected = reinterpret_cast<float*>(ws.work_a);
        st = run_bf16_gemm(
            weights_.patch_embed_w, ws.pixel_values, projected,
            chunk_patches, h_dim, patch_dim_padded, stream);
        if (!st.ok()) return st;

        // 2. Add bilinear pos_embed + permute into sparse window order -> ws.normed
        muse_vision_pos_embed_permute_kernel<<<chunk_patches, 256, 0, stream>>>(
            projected, ws.normed, weights_.pos_embed, ws.sp_perm, ws.pos_idx, ws.pos_w, h_dim);
        if (hipError_t err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision pos_embed", hipGetErrorString(err), __FILE__, __LINE__);
        }

        // 3. ln_pre -> ws.hidden
        muse_vision_layernorm_kernel<<<chunk_patches, 256, 0, stream>>>(
            ws.normed, weights_.ln_pre_w, weights_.ln_pre_b, ws.hidden, h_dim, cfg.layer_norm_eps);
        if (hipError_t err = hipGetLastError(); err != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision ln_pre", hipGetErrorString(err), __FILE__, __LINE__);
        }

        // 4. ViT transformer blocks owned by stage 0
        st = run_vit_blocks(
            weights_, ws, chunk_patches, num_window_blocks, num_full_blocks, stream);
        if (!st.ok()) return st;

        if (!run_pipelined) {
            st = run_vit_tail(weights_, ws, chunk_patches, chunk_out_dev, stream);
            if (!st.ok()) return st;
        }
        if (hipError_t err = hipStreamSynchronize(stream); err != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision chunk sync", hipGetErrorString(err), __FILE__, __LINE__);
        }
        host_staging_sync.active = false;
    }

    if (!run_pipelined) {
        return Status::make_ok();
    }

    // Stage 0 -> Stage 1 activation transfer ([chunk_patches, h_dim] BF16)
    const std::size_t hidden_bytes =
        static_cast<std::size_t>(chunk_patches) * h_dim * sizeof(bf16_t);
    Status xfer_st = copy_between_devices(
        stage1_ws->hidden, stage1_device_, ws.hidden, stage0_device_, hidden_bytes, stage1_stream_);
    if (!xfer_st.ok()) return xfer_st;

    const uint32_t merged_rows = chunk_patches / m2;
    {
        auto scope1 = gpu::ScopedDevice::create(stage1_device_);
        if (!scope1.ok()) return scope1.status();
        ScopedStreamSync stage1_sync{stage1_stream_, true};

        Status st = h2d(stage1_ws->ds_sp_idx, ds_sp_idx_host.data(),
                        ds_sp_idx_host.size() * sizeof(int32_t), stage1_stream_);
        if (!st.ok()) return st;
        st = h2d(stage1_ws->cos_sin, cos_sin_host.data(),
                 cos_sin_host.size() * sizeof(float), stage1_stream_);
        if (!st.ok()) return st;
        st = h2d(stage1_ws->window_attn_blocks, window_attn_blocks_host.data(),
                 window_attn_blocks_host.size() * sizeof(uint32_t), stage1_stream_);
        if (!st.ok()) return st;
        st = h2d(stage1_ws->full_attn_blocks, full_attn_blocks_host.data(),
                 full_attn_blocks_host.size() * sizeof(uint32_t), stage1_stream_);
        if (!st.ok()) return st;

        st = run_vit_blocks(
            stage1_weights_, *stage1_ws, chunk_patches,
            num_window_blocks, num_full_blocks, stage1_stream_);
        if (!st.ok()) return st;

        st = run_vit_tail(
            stage1_weights_, *stage1_ws, chunk_patches, stage1_ws->output_buf, stage1_stream_);
        if (!st.ok()) return st;

        if (hipError_t err = hipStreamSynchronize(stage1_stream_); err != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision stage1 sync", hipGetErrorString(err), __FILE__, __LINE__);
        }
        stage1_sync.active = false;
    }

    // Stage 1 -> Stage 0 final embeddings transfer ([merged_rows, text_hidden_size] BF16)
    const std::size_t out_bytes =
        static_cast<std::size_t>(merged_rows) * cfg.text_hidden_size * sizeof(bf16_t);
    xfer_st = copy_between_devices(
        chunk_out_dev, stage0_device_, stage1_ws->output_buf, stage1_device_, out_bytes, stream);
    if (!xfer_st.ok()) return xfer_st;
    {
        auto scope0 = gpu::ScopedDevice::create(stage0_device_);
        if (!scope0.ok()) return scope0.status();
        if (hipError_t err = hipStreamSynchronize(stream); err != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision output sync", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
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
            return Status::invalid_argument(
                "inconsistent empty MuseGlimmer VisionEncoder::encode arguments",
                __FILE__, __LINE__);
        }
        if (encode_ms_out != nullptr) *encode_ms_out = 0.0;
        return Status::make_ok();
    }
    if (pixel_values_host == nullptr || grid_thw_host == nullptr || out_embeds_dev == nullptr) {
        return Status::invalid_argument(
            "null pointer passed to MuseGlimmer VisionEncoder::encode", __FILE__, __LINE__);
    }
    const VisionConfig& cfg = weights_.config;
    const uint32_t merge = cfg.merge_size;
    if (merge == 0u) {
        return Status::invalid_state("invalid muse_glimmer vision merge_size", __FILE__, __LINE__);
    }
    const uint32_t m2 = merge * merge;
    const uint32_t patch_dim = cfg.patch_dim();

    uint64_t total_patches = 0u;
    uint64_t total_merged = 0u;
    for (uint32_t i = 0u; i < num_images; ++i) {
        const uint32_t gt = grid_thw_host[static_cast<std::size_t>(i) * 3u + 0u];
        const uint32_t gh = grid_thw_host[static_cast<std::size_t>(i) * 3u + 1u];
        const uint32_t gw = grid_thw_host[static_cast<std::size_t>(i) * 3u + 2u];
        if (gt != 1u) {
            return Status::unsupported(
                "muse_glimmer vision video frames (grid_t > 1) are not supported",
                __FILE__, __LINE__);
        }
        if (gh == 0u || gw == 0u || (gh % merge) != 0u || (gw % merge) != 0u) {
            return Status::invalid_argument(
                "invalid muse_glimmer vision grid_thw dimensions", __FILE__, __LINE__);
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
            return Status::invalid_argument(
                "muse_glimmer vision grid_thw overflow", __FILE__, __LINE__);
        }
    }
    if (total_patches != num_patches) {
        return Status::invalid_argument(
            "muse_glimmer vision grid_thw sum does not match num_patches", __FILE__, __LINE__);
    }
    if (total_merged != out_embed_rows) {
        return Status::invalid_argument(
            "muse_glimmer vision out_embed_rows does not match merged grid rows",
            __FILE__, __LINE__);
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

        const bf16_t* chunk_pixels =
            pixel_values_host + static_cast<std::size_t>(patch_offset) * patch_dim;
        bf16_t* chunk_out =
            out_embeds_dev + static_cast<std::size_t>(merged_offset) * cfg.text_hidden_size;

        if (chunk_patches <= workspace_.max_patches) {
            Status st = encode_chunk(
                chunk_pixels, chunk_patches,
                grid_thw_host + static_cast<std::size_t>(img_begin) * 3u, img_end - img_begin,
                chunk_out, workspace_, pipelined_ ? &stage1_workspace_ : nullptr, stream);
            if (!st.ok()) return st;
        } else {
            const WorkspaceSizing sizing0 =
                compute_workspace_sizing(weights_, chunk_patches, /*include_output_buf=*/false);
            void* tmp_buf0 = nullptr;
            void* tmp_buf1 = nullptr;
            {
                std::optional<gpu::ScopedDevice> s0;
                if (pipelined_) {
                    auto sr = gpu::ScopedDevice::create(stage0_device_);
                    if (!sr.ok()) return sr.status();
                    s0.emplace(sr.release());
                }
                hipError_t herr = hipMalloc(&tmp_buf0, sizing0.total_bytes);
                if (herr != hipSuccess) {
                    return Status::insufficient_memory(
                        "muse_glimmer vision oversized image temp workspace OOM",
                        __FILE__, __LINE__);
                }
            }
            VisionWorkspace tmp_ws1{};
            if (pipelined_) {
                const WorkspaceSizing sizing1 = compute_workspace_sizing(
                    stage1_weights_, chunk_patches, /*include_output_buf=*/true);
                auto sr1 = gpu::ScopedDevice::create(stage1_device_);
                if (!sr1.ok()) {
                    auto sr0 = gpu::ScopedDevice::create(stage0_device_);
                    (void)hipFree(tmp_buf0);
                    return sr1.status();
                }
                hipError_t herr = hipMalloc(&tmp_buf1, sizing1.total_bytes);
                if (herr != hipSuccess) {
                    auto sr0 = gpu::ScopedDevice::create(stage0_device_);
                    (void)hipFree(tmp_buf0);
                    return Status::insufficient_memory(
                        "muse_glimmer vision oversized image stage1 temp workspace OOM",
                        __FILE__, __LINE__);
                }
                tmp_ws1 = slice_workspace(
                    static_cast<uint8_t*>(tmp_buf1), sizing1, chunk_patches);
            }
            const VisionWorkspace tmp_ws0 =
                slice_workspace(static_cast<uint8_t*>(tmp_buf0), sizing0, chunk_patches);
            Status st = encode_chunk(
                chunk_pixels, chunk_patches,
                grid_thw_host + static_cast<std::size_t>(img_begin) * 3u, img_end - img_begin,
                chunk_out, tmp_ws0, pipelined_ ? &tmp_ws1 : nullptr, stream);
            hipError_t free_err0 = hipSuccess;
            hipError_t free_err1 = hipSuccess;
            {
                std::optional<gpu::ScopedDevice> s0;
                if (pipelined_) {
                    auto sr = gpu::ScopedDevice::create(stage0_device_);
                    if (sr.ok()) s0.emplace(sr.release());
                }
                if (!st.ok()) (void)hipStreamSynchronize(stream);
                free_err0 = hipFree(tmp_buf0);
            }
            if (tmp_buf1 != nullptr) {
                auto sr1 = gpu::ScopedDevice::create(stage1_device_);
                if (!st.ok()) (void)hipStreamSynchronize(stage1_stream_);
                free_err1 = hipFree(tmp_buf1);
            }
            if (!st.ok()) {
                if (free_err0 != hipSuccess) {
                    fprintf(stderr, "MUSE_VISION_TMP_WORKSPACE_FREE_ERROR: %s\n",
                            hipGetErrorString(free_err0));
                }
                if (free_err1 != hipSuccess) {
                    fprintf(stderr, "MUSE_VISION_STAGE1_TMP_WORKSPACE_FREE_ERROR: %s\n",
                            hipGetErrorString(free_err1));
                }
                return st;
            }
            if (free_err0 != hipSuccess) {
                return Status::hip_error(
                    "muse_glimmer vision temp workspace hipFree",
                    hipGetErrorString(free_err0), __FILE__, __LINE__);
            }
            if (free_err1 != hipSuccess) {
                return Status::hip_error(
                    "muse_glimmer vision stage1 temp workspace hipFree",
                    hipGetErrorString(free_err1), __FILE__, __LINE__);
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

}  // namespace shelf::models::muse_glimmer::vision
