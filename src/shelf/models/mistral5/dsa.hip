#include <shelf/models/mistral5/dsa.h>

#include <cmath>
#include <cstdint>

namespace shelf::mistral5 {
namespace {

__device__ __forceinline__ float bf16_to_f32_dsa(bf16_t v) {
    return __uint_as_float(static_cast<std::uint32_t>(v.data) << 16u);
}

__device__ __forceinline__ bf16_t f32_to_bf16_dsa(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

__device__ __forceinline__ float wave32_sum_dsa(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ float wave32_max_dsa(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__device__ __forceinline__ std::uint8_t f32_to_e4m3fn_dev(float x) {
    if (isnan(x)) return 0x7fu;
    const std::uint32_t sign = (x < 0.0f) ? 0x80u : 0x00u;
    float ax = fabsf(x);
    if (ax > 448.0f) ax = 448.0f;
    if (ax == 0.0f) return static_cast<std::uint8_t>(sign);
    const std::uint32_t bits = __float_as_uint(ax);
    const std::int32_t exp_unbiased = static_cast<std::int32_t>((bits >> 23u) & 0xffu) - 127;
    const std::uint32_t mant23 = bits & 0x7fffffu;
    if (exp_unbiased < -6) {
        const float scaled = ax * 512.0f;
        const std::uint32_t m = static_cast<std::uint32_t>(rintf(scaled));
        if (m >= 8u) return static_cast<std::uint8_t>(sign | 0x08u);
        return static_cast<std::uint8_t>(sign | (m & 0x7u));
    }
    std::int32_t e4 = exp_unbiased + 7;
    const std::uint32_t m3 = mant23 >> 20u;
    const std::uint32_t rem = mant23 & 0xfffffu;
    std::uint32_t rounded_m = m3;
    if (rem > 0x80000u || (rem == 0x80000u && (m3 & 1u) != 0u)) {
        ++rounded_m;
        if (rounded_m == 8u) {
            rounded_m = 0u;
            ++e4;
        }
    }
    if (e4 >= 15) {
        e4 = 15;
        if (rounded_m >= 7u) rounded_m = 6u;
    }
    return static_cast<std::uint8_t>(sign | (static_cast<std::uint32_t>(e4) << 3u) | (rounded_m & 0x7u));
}

__device__ __forceinline__ float e4m3fn_to_f32_dev(std::uint8_t code) {
    const std::uint32_t sign = (code & 0x80u) ? 0x80000000u : 0u;
    const std::uint32_t exp4 = (code >> 3u) & 0xfu;
    const std::uint32_t mant3 = code & 0x7u;
    if (exp4 == 15u && mant3 == 7u) {
        return __uint_as_float(sign | 0x7fc00000u);
    }
    if (exp4 == 0u) {
        const float val = static_cast<float>(mant3) * (1.0f / 512.0f);
        return sign != 0u ? -val : val;
    }
    const std::uint32_t f_bits = sign | ((exp4 + 120u) << 23u) | (mant3 << 20u);
    return __uint_as_float(f_bits);
}

__device__ __forceinline__ float pow2_ceil_scale(float amax) {
    const float raw = amax * (1.0f / 448.0f);
    if (raw <= 0.0f) return 0.0f;
    const std::uint32_t bits = __float_as_uint(raw);
    const std::uint32_t rounded = (bits + 0x7fffffu) & 0x7f800000u;
    return __uint_as_float(rounded);
}

__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float v) {
    const std::uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__global__ void __launch_bounds__(128) mistral5_kv_write_fp8_kernel(
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    std::uint8_t* __restrict__ kv_cache,
    std::uint32_t base_pos,
    std::uint32_t num_kv_heads) {
    __shared__ float s_max[4];
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t kh = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::size_t src_base = (static_cast<std::size_t>(row) * num_kv_heads + kh) * 256u;
    const std::size_t dst_slot = static_cast<std::size_t>(base_pos + row) * num_kv_heads + kh;
    std::uint8_t* row_ptr = kv_cache + dst_slot * kFp8KvRowBytes;
    float* scale_ptr = reinterpret_cast<float*>(row_ptr + 512u);

    for (std::uint32_t part = 0u; part < 2u; ++part) {
        const bf16_t* src = (part == 0u ? k : v) + src_base;
        for (std::uint32_t grp = 0u; grp < 2u; ++grp) {
            const float x = bf16_to_f32_dsa(src[grp * 128u + tid]);
            const float wmax = wave32_max_dsa(fabsf(x));
            if (lane == 0u) s_max[wid] = wmax;
            __syncthreads();
            float amax = 0.0f;
            if (wid == 0u) {
                amax = (lane < 4u) ? s_max[lane] : 0.0f;
                amax = wave32_max_dsa(amax);
                if (lane == 0u) s_max[0] = amax;
            }
            __syncthreads();
            amax = s_max[0];
            const float sc = pow2_ceil_scale(amax);
            const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
            row_ptr[part * 256u + grp * 128u + tid] = f32_to_e4m3fn_dev(x * inv);
            if (tid == 0u) {
                scale_ptr[part * 2u + grp] = sc;
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_kv_write_bf16_kernel(
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    bf16_t* __restrict__ k_cache,
    bf16_t* __restrict__ v_cache,
    std::uint32_t base_pos,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t kh = blockIdx.z;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    const std::size_t src_idx = (static_cast<std::size_t>(row) * num_kv_heads + kh) * head_dim + d;
    const std::size_t dst_idx = (static_cast<std::size_t>(base_pos + row) * num_kv_heads + kh) * head_dim + d;
    k_cache[dst_idx] = k[src_idx];
    v_cache[dst_idx] = v[src_idx];
}

__global__ void __launch_bounds__(128) mistral5_dsa_k_write_fp8_kernel(
    const bf16_t* __restrict__ k_normed,
    std::uint8_t* __restrict__ k_cache_fp8,
    float* __restrict__ k_cache_scales,
    std::uint32_t base_pos,
    std::uint32_t head_dim) {
    __shared__ float s_max[4];
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const bf16_t* src = k_normed + static_cast<std::size_t>(row) * head_dim;
    float local_max = 0.0f;
    for (std::uint32_t d = tid; d < head_dim; d += 128u) {
        local_max = fmaxf(local_max, fabsf(bf16_to_f32_dsa(src[d])));
    }
    const float wmax = wave32_max_dsa(local_max);
    if (lane == 0u) s_max[wid] = wmax;
    __syncthreads();
    if (wid == 0u) {
        float gmax = (lane < 4u) ? s_max[lane] : 0.0f;
        gmax = wave32_max_dsa(gmax);
        if (lane == 0u) s_max[0] = gmax;
    }
    __syncthreads();
    const float sc = pow2_ceil_scale(s_max[0]);
    const float inv = sc > 0.0f ? (1.0f / sc) : 0.0f;
    std::uint8_t* dst = k_cache_fp8 + static_cast<std::size_t>(base_pos + row) * head_dim;
    for (std::uint32_t d = tid; d < head_dim; d += 128u) {
        dst[d] = f32_to_e4m3fn_dev(bf16_to_f32_dsa(src[d]) * inv);
    }
    if (tid == 0u) {
        k_cache_scales[base_pos + row] = sc;
    }
}

__global__ void __launch_bounds__(128) mistral5_dsa_k_write_bf16_kernel(
    const bf16_t* __restrict__ k_normed,
    bf16_t* __restrict__ k_cache_bf16,
    std::uint32_t base_pos,
    std::uint32_t head_dim) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    k_cache_bf16[static_cast<std::size_t>(base_pos + row) * head_dim + d] =
        k_normed[static_cast<std::size_t>(row) * head_dim + d];
}

__global__ void __launch_bounds__(128) mistral5_dsa_score_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ weights,
    const std::uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scales,
    const bf16_t* __restrict__ k_cache_bf16,
    std::uint32_t fp8_indexer,
    float* __restrict__ scores,
    std::uint32_t base_pos,
    std::uint32_t total_len,
    std::uint32_t max_seq_len,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    float weights_scale) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t key_pos = blockIdx.x * 4u + wave;
    if (key_pos >= total_len) return;

    const std::uint32_t q_pos = base_pos + row;
    float* out_row = scores + static_cast<std::size_t>(row) * max_seq_len;
    if (key_pos > q_pos) {
        if (lane == 0u) out_row[key_pos] = -3.402823466e+38f;
        return;
    }

    const float k_scale = fp8_indexer != 0u ? k_cache_scales[key_pos] : 1.0f;
    const std::uint8_t* kp8 = fp8_indexer != 0u
        ? (k_cache_fp8 + static_cast<std::size_t>(key_pos) * head_dim)
        : nullptr;
    const bf16_t* kp16 = fp8_indexer == 0u
        ? (k_cache_bf16 + static_cast<std::size_t>(key_pos) * head_dim)
        : nullptr;

    float total_score = 0.0f;
    for (std::uint32_t h = 0u; h < n_heads; ++h) {
        const bf16_t* qh = q + (static_cast<std::size_t>(row) * n_heads + h) * head_dim;
        float dot = 0.0f;
        for (std::uint32_t d = lane; d < head_dim; d += 32u) {
            const float kv = fp8_indexer != 0u
                ? (e4m3fn_to_f32_dev(kp8[d]) * k_scale)
                : bf16_to_f32_dsa(kp16[d]);
            dot += bf16_to_f32_dsa(qh[d]) * kv;
        }
        dot = wave32_sum_dsa(dot);
        const float r = dot > 0.0f ? dot : 0.0f;
        const float wh = bf16_to_f32_dsa(weights[static_cast<std::size_t>(row) * n_heads + h]) * weights_scale;
        total_score += wh * r;
    }
    if (lane == 0u) {
        out_row[key_pos] = total_score;
    }
}

__global__ void __launch_bounds__(256) mistral5_dsa_topk_kernel(
    const float* __restrict__ scores,
    std::int32_t* __restrict__ topk_indices,
    std::uint32_t* __restrict__ topk_counts,
    std::uint32_t base_pos,
    std::uint32_t max_seq_len,
    std::uint32_t topk) {
    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_remaining;
    __shared__ std::uint32_t s_write_gt;

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t valid_len = base_pos + row + 1u;
    std::int32_t* out_idx = topk_indices + static_cast<std::size_t>(row) * topk;

    if (valid_len <= topk) {
        for (std::uint32_t j = tid; j < valid_len; j += 256u) {
            out_idx[j] = static_cast<std::int32_t>(j);
        }
        if (tid == 0u) topk_counts[row] = valid_len;
        return;
    }

    const float* row_scores = scores + static_cast<std::size_t>(row) * max_seq_len;
    if (tid == 0u) {
        s_prefix = 0u;
        s_remaining = topk;
    }
    __syncthreads();

    for (std::uint32_t pass = 0u; pass < 4u; ++pass) {
        const std::uint32_t shift = 24u - pass * 8u;
        const std::uint32_t mask = pass == 0u ? 0u : (~0u << (shift + 8u));
        s_hist[tid] = 0u;
        __syncthreads();

        const std::uint32_t cur_prefix = s_prefix;
        for (std::uint32_t j = tid; j < valid_len; j += 256u) {
            const std::uint32_t key = float_to_ordered_u32(row_scores[j]);
            if ((key & mask) == cur_prefix) {
                const std::uint32_t bucket = (key >> shift) & 0xffu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        if (tid == 0u) {
            std::uint32_t rem = s_remaining;
            std::uint32_t chosen = 0u;
            for (int b = 255; b >= 0; --b) {
                const std::uint32_t cnt = s_hist[b];
                if (rem <= cnt) {
                    chosen = static_cast<std::uint32_t>(b);
                    break;
                }
                rem -= cnt;
            }
            s_prefix = cur_prefix | (chosen << shift);
            s_remaining = rem;
        }
        __syncthreads();
    }

    const std::uint32_t thresh = s_prefix;
    if (tid == 0u) {
        s_write_gt = 0u;
    }
    __syncthreads();

    for (std::uint32_t j = tid; j < valid_len; j += 256u) {
        const std::uint32_t key = float_to_ordered_u32(row_scores[j]);
        if (key > thresh) {
            const std::uint32_t pos = atomicAdd(&s_write_gt, 1u);
            if (pos < topk) {
                out_idx[pos] = static_cast<std::int32_t>(j);
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t cur = s_write_gt;
        for (std::uint32_t j = 0u; j < valid_len && cur < topk; ++j) {
            const std::uint32_t key = float_to_ordered_u32(row_scores[j]);
            if (key == thresh) {
                out_idx[cur++] = static_cast<std::int32_t>(j);
            }
        }
        topk_counts[row] = cur;
    }
}

__global__ void __launch_bounds__(32) mistral5_sparse_mqa_attn_hd256_kernel(
    const bf16_t* __restrict__ q,
    const std::uint8_t* __restrict__ kv_cache_fp8,
    const bf16_t* __restrict__ k_cache_bf16,
    const bf16_t* __restrict__ v_cache_bf16,
    std::uint32_t fp8_kv_cache,
    const std::int32_t* __restrict__ topk_indices,
    const std::uint32_t* __restrict__ topk_counts,
    std::uint32_t has_indexer,
    bf16_t* __restrict__ output,
    std::uint32_t base_pos,
    std::uint32_t topk_stride,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t kh = (qh * num_kv_heads) / num_q_heads;

    const bf16_t* q_ptr = q + (static_cast<std::size_t>(row) * num_q_heads + qh) * head_dim;
    const std::uint32_t d0 = lane;
    const std::uint32_t d1 = lane + 32u;
    const std::uint32_t d2 = lane + 64u;
    const std::uint32_t d3 = lane + 96u;
    const std::uint32_t d4 = lane + 128u;
    const std::uint32_t d5 = lane + 160u;
    const std::uint32_t d6 = lane + 192u;
    const std::uint32_t d7 = lane + 224u;

    const float scale = rsqrtf(static_cast<float>(head_dim));
    const float q0 = d0 < head_dim ? bf16_to_f32_dsa(q_ptr[d0]) * scale : 0.0f;
    const float q1 = d1 < head_dim ? bf16_to_f32_dsa(q_ptr[d1]) * scale : 0.0f;
    const float q2 = d2 < head_dim ? bf16_to_f32_dsa(q_ptr[d2]) * scale : 0.0f;
    const float q3 = d3 < head_dim ? bf16_to_f32_dsa(q_ptr[d3]) * scale : 0.0f;
    const float q4 = d4 < head_dim ? bf16_to_f32_dsa(q_ptr[d4]) * scale : 0.0f;
    const float q5 = d5 < head_dim ? bf16_to_f32_dsa(q_ptr[d5]) * scale : 0.0f;
    const float q6 = d6 < head_dim ? bf16_to_f32_dsa(q_ptr[d6]) * scale : 0.0f;
    const float q7 = d7 < head_dim ? bf16_to_f32_dsa(q_ptr[d7]) * scale : 0.0f;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float max_logit = -3.402823466e+38f;
    float sum_exp = 0.0f;

    const std::uint32_t count = has_indexer != 0u ? topk_counts[row] : (base_pos + row + 1u);
    const std::int32_t* idx_row = has_indexer != 0u
        ? (topk_indices + static_cast<std::size_t>(row) * topk_stride)
        : nullptr;

    for (std::uint32_t m = 0u; m < count; ++m) {
        const std::uint32_t pos = has_indexer != 0u ? static_cast<std::uint32_t>(idx_row[m]) : m;
        float k0 = 0.0f, k1 = 0.0f, k2 = 0.0f, k3 = 0.0f;
        float k4 = 0.0f, k5 = 0.0f, k6 = 0.0f, k7 = 0.0f;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;

        if (fp8_kv_cache != 0u) {
            const std::uint8_t* kv_row =
                kv_cache_fp8 + (static_cast<std::size_t>(pos) * num_kv_heads + kh) * kFp8KvRowBytes;
            const float* sc = reinterpret_cast<const float*>(kv_row + 512u);
            const float ks0 = sc[0];
            const float ks1 = sc[1];
            const float vs0 = sc[2];
            const float vs1 = sc[3];
            k0 = e4m3fn_to_f32_dev(kv_row[d0]) * ks0;
            k1 = e4m3fn_to_f32_dev(kv_row[d1]) * ks0;
            k2 = e4m3fn_to_f32_dev(kv_row[d2]) * ks0;
            k3 = e4m3fn_to_f32_dev(kv_row[d3]) * ks0;
            k4 = e4m3fn_to_f32_dev(kv_row[d4]) * ks1;
            k5 = e4m3fn_to_f32_dev(kv_row[d5]) * ks1;
            k6 = e4m3fn_to_f32_dev(kv_row[d6]) * ks1;
            k7 = e4m3fn_to_f32_dev(kv_row[d7]) * ks1;
            const std::uint8_t* v_row = kv_row + 256u;
            v0 = e4m3fn_to_f32_dev(v_row[d0]) * vs0;
            v1 = e4m3fn_to_f32_dev(v_row[d1]) * vs0;
            v2 = e4m3fn_to_f32_dev(v_row[d2]) * vs0;
            v3 = e4m3fn_to_f32_dev(v_row[d3]) * vs0;
            v4 = e4m3fn_to_f32_dev(v_row[d4]) * vs1;
            v5 = e4m3fn_to_f32_dev(v_row[d5]) * vs1;
            v6 = e4m3fn_to_f32_dev(v_row[d6]) * vs1;
            v7 = e4m3fn_to_f32_dev(v_row[d7]) * vs1;
        } else {
            const std::size_t off = (static_cast<std::size_t>(pos) * num_kv_heads + kh) * head_dim;
            const bf16_t* kp = k_cache_bf16 + off;
            const bf16_t* vp = v_cache_bf16 + off;
            k0 = d0 < head_dim ? bf16_to_f32_dsa(kp[d0]) : 0.0f;
            k1 = d1 < head_dim ? bf16_to_f32_dsa(kp[d1]) : 0.0f;
            k2 = d2 < head_dim ? bf16_to_f32_dsa(kp[d2]) : 0.0f;
            k3 = d3 < head_dim ? bf16_to_f32_dsa(kp[d3]) : 0.0f;
            k4 = d4 < head_dim ? bf16_to_f32_dsa(kp[d4]) : 0.0f;
            k5 = d5 < head_dim ? bf16_to_f32_dsa(kp[d5]) : 0.0f;
            k6 = d6 < head_dim ? bf16_to_f32_dsa(kp[d6]) : 0.0f;
            k7 = d7 < head_dim ? bf16_to_f32_dsa(kp[d7]) : 0.0f;
            v0 = d0 < head_dim ? bf16_to_f32_dsa(vp[d0]) : 0.0f;
            v1 = d1 < head_dim ? bf16_to_f32_dsa(vp[d1]) : 0.0f;
            v2 = d2 < head_dim ? bf16_to_f32_dsa(vp[d2]) : 0.0f;
            v3 = d3 < head_dim ? bf16_to_f32_dsa(vp[d3]) : 0.0f;
            v4 = d4 < head_dim ? bf16_to_f32_dsa(vp[d4]) : 0.0f;
            v5 = d5 < head_dim ? bf16_to_f32_dsa(vp[d5]) : 0.0f;
            v6 = d6 < head_dim ? bf16_to_f32_dsa(vp[d6]) : 0.0f;
            v7 = d7 < head_dim ? bf16_to_f32_dsa(vp[d7]) : 0.0f;
        }

        const float logit = wave32_sum_dsa(
            q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3 +
            q4 * k4 + q5 * k5 + q6 * k6 + q7 * k7);

        const float new_max = fmaxf(max_logit, logit);
        const float corr = expf(max_logit - new_max);
        const float p = expf(logit - new_max);
        sum_exp = sum_exp * corr + p;
        a0 = a0 * corr + p * v0;
        a1 = a1 * corr + p * v1;
        a2 = a2 * corr + p * v2;
        a3 = a3 * corr + p * v3;
        a4 = a4 * corr + p * v4;
        a5 = a5 * corr + p * v5;
        a6 = a6 * corr + p * v6;
        a7 = a7 * corr + p * v7;
        max_logit = new_max;
    }

    const float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;
    bf16_t* dst = output + (static_cast<std::size_t>(row) * num_q_heads + qh) * head_dim;
    if (d0 < head_dim) dst[d0] = f32_to_bf16_dsa(a0 * inv_sum);
    if (d1 < head_dim) dst[d1] = f32_to_bf16_dsa(a1 * inv_sum);
    if (d2 < head_dim) dst[d2] = f32_to_bf16_dsa(a2 * inv_sum);
    if (d3 < head_dim) dst[d3] = f32_to_bf16_dsa(a3 * inv_sum);
    if (d4 < head_dim) dst[d4] = f32_to_bf16_dsa(a4 * inv_sum);
    if (d5 < head_dim) dst[d5] = f32_to_bf16_dsa(a5 * inv_sum);
    if (d6 < head_dim) dst[d6] = f32_to_bf16_dsa(a6 * inv_sum);
    if (d7 < head_dim) dst[d7] = f32_to_bf16_dsa(a7 * inv_sum);
}

}

hipError_t launch_kv_write_fp8(
    const bf16_t* k,
    const bf16_t* v,
    std::uint8_t* kv_cache,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t num_kv_heads,
    hipStream_t stream) {
    if (rows == 0u || num_kv_heads == 0u) return hipSuccess;
    const dim3 grid(rows, num_kv_heads, 1u);
    hipLaunchKernelGGL(
        mistral5_kv_write_fp8_kernel, grid, dim3(128u), 0u, stream,
        k, v, kv_cache, base_pos, num_kv_heads);
    return hipGetLastError();
}

hipError_t launch_kv_write_bf16(
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* k_cache,
    bf16_t* v_cache,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    hipStream_t stream) {
    if (rows == 0u || num_kv_heads == 0u || head_dim == 0u) return hipSuccess;
    const dim3 grid((head_dim + 255u) / 256u, rows, num_kv_heads);
    hipLaunchKernelGGL(
        mistral5_kv_write_bf16_kernel, grid, dim3(256u), 0u, stream,
        k, v, k_cache, v_cache, base_pos, num_kv_heads, head_dim);
    return hipGetLastError();
}

hipError_t launch_dsa_k_write_fp8(
    const bf16_t* k_normed,
    std::uint8_t* k_cache_fp8,
    float* k_cache_scales,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t head_dim,
    hipStream_t stream) {
    if (rows == 0u || head_dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_dsa_k_write_fp8_kernel, dim3(rows), dim3(128u), 0u, stream,
        k_normed, k_cache_fp8, k_cache_scales, base_pos, head_dim);
    return hipGetLastError();
}

hipError_t launch_dsa_k_write_bf16(
    const bf16_t* k_normed,
    bf16_t* k_cache_bf16,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t head_dim,
    hipStream_t stream) {
    if (rows == 0u || head_dim == 0u) return hipSuccess;
    const dim3 grid((head_dim + 127u) / 128u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_dsa_k_write_bf16_kernel, grid, dim3(128u), 0u, stream,
        k_normed, k_cache_bf16, base_pos, head_dim);
    return hipGetLastError();
}

hipError_t launch_dsa_scores(
    const bf16_t* q,
    const bf16_t* weights,
    const std::uint8_t* k_cache_fp8,
    const float* k_cache_scales,
    const bf16_t* k_cache_bf16,
    bool fp8_indexer,
    float* scores,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t total_len,
    std::uint32_t max_seq_len,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    hipStream_t stream) {
    if (rows == 0u || total_len == 0u) return hipSuccess;
    const float weights_scale = 1.0f / std::sqrt(static_cast<float>(n_heads * head_dim));
    const dim3 grid((total_len + 3u) / 4u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_dsa_score_kernel, grid, dim3(128u), 0u, stream,
        q, weights, k_cache_fp8, k_cache_scales, k_cache_bf16,
        fp8_indexer ? 1u : 0u, scores, base_pos, total_len, max_seq_len,
        n_heads, head_dim, weights_scale);
    return hipGetLastError();
}

hipError_t launch_dsa_topk(
    const float* scores,
    std::int32_t* topk_indices,
    std::uint32_t* topk_counts,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t max_seq_len,
    std::uint32_t topk,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_dsa_topk_kernel, dim3(rows), dim3(256u), 0u, stream,
        scores, topk_indices, topk_counts, base_pos, max_seq_len, topk);
    return hipGetLastError();
}

hipError_t launch_sparse_mqa_attention(
    const bf16_t* q,
    const std::uint8_t* kv_cache_fp8,
    const bf16_t* k_cache_bf16,
    const bf16_t* v_cache_bf16,
    bool fp8_kv_cache,
    const std::int32_t* topk_indices,
    const std::uint32_t* topk_counts,
    bool has_indexer,
    bf16_t* output,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t topk_stride,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    hipStream_t stream) {
    if (rows == 0u || num_q_heads == 0u) return hipSuccess;
    const dim3 grid(num_q_heads, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_sparse_mqa_attn_hd256_kernel, grid, dim3(32u), 0u, stream,
        q, kv_cache_fp8, k_cache_bf16, v_cache_bf16,
        fp8_kv_cache ? 1u : 0u, topk_indices, topk_counts,
        has_indexer ? 1u : 0u, output, base_pos, topk_stride,
        num_q_heads, num_kv_heads, head_dim);
    return hipGetLastError();
}

}
