#include <shelf/models/mistral5/moe.h>

#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/models/mistral5/ops.h>
#include <shelf/quantization/codec/e2m1_detail.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/quantization/fp8/fp8_frag.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>

#include <cmath>
#include <cstdint>

namespace shelf::mistral5 {
namespace {

__device__ __forceinline__ float bf16_to_f32_moe(bf16_t v) {
    return __uint_as_float(static_cast<std::uint32_t>(v.data) << 16u);
}

__device__ __forceinline__ bf16_t f32_to_bf16_moe(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

__device__ __forceinline__ float sigmoid_moe(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float wave32_sum_moe(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ float e2m1_decode_dev(std::uint8_t nibble) {
    const std::uint32_t mag = nibble & 0x7u;
    float v = 0.0f;
    if (mag == 1u) v = 0.5f;
    else if (mag == 2u) v = 1.0f;
    else if (mag == 3u) v = 1.5f;
    else if (mag == 4u) v = 2.0f;
    else if (mag == 5u) v = 3.0f;
    else if (mag == 6u) v = 4.0f;
    else if (mag == 7u) v = 6.0f;
    return (nibble & 0x8u) ? -v : v;
}

__device__ __forceinline__ float e8m0_decode_dev(std::uint8_t byte) {
    if (byte == 0u) return __uint_as_float(0x00400000u);
    if (byte == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<std::uint32_t>(byte) << 23u);
}

__device__ __forceinline__ std::int32_t e8m0_exponent_for_peak_safe(float peak) {
    const std::uint32_t bits = __float_as_uint(peak);
    if (!(peak > 0.0f) || bits < 0x00800000u || bits >= 0x7f800000u) return -127;
    const std::int32_t e_field = static_cast<std::int32_t>((bits >> 23u) & 0xffu) - 127;
    const float unit = __uint_as_float(static_cast<std::uint32_t>(e_field + 127) << 23u);
    std::int32_t e = (peak <= 1.75f * unit) ? (e_field - 8) : (e_field - 7);
    if (e < -127) e = -127;
    if (e > 127) e = 127;
    return e;
}

__device__ __forceinline__ float clamped_sqrelu_dev(
    float x, float clamp_scale, float inv_clamp_scale) {
    if (!(x > 0.0f)) return 0.0f;
    const float c = clamp_scale * tanhf(x * inv_clamp_scale);
    return c * c;
}

__device__ __forceinline__ float wave32_max_moe(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__device__ __forceinline__ std::int32_t wave32_max_i32_moe(std::int32_t x) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const std::int32_t o = __shfl_xor(x, off, 32);
        if (o > x) x = o;
    }
    return x;
}

__global__ void __launch_bounds__(256) mistral5_router_sigmoid_topk_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    std::int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    std::uint32_t num_experts,
    std::uint32_t topk,
    float routed_scale,
    std::uint32_t bias_on_logits) {
    __shared__ float s_keys[1024];
    __shared__ float s_wave_val[8];
    __shared__ std::int32_t s_wave_id[8];
    __shared__ float s_wsum;

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const float* logits_row = router_logits + static_cast<std::size_t>(row) * num_experts;
    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        const float l = logits_row[e];
        const float b = router_biases != nullptr ? router_biases[e] : 0.0f;
        const float key = bias_on_logits != 0u ? (l + b) : (sigmoid_moe(l) + b);
        s_keys[e] = fmaxf(key, -3.402823466e+38f);
    }
    if (tid == 0u) s_wsum = 0.0f;
    __syncthreads();

    std::int32_t* out_ids = topk_ids + static_cast<std::size_t>(row) * topk;
    float* out_w = topk_weights + static_cast<std::size_t>(row) * topk;

    for (std::uint32_t k = 0u; k < topk; ++k) {
        float best_v = -3.402823466e+38f;
        std::int32_t best_id = 0x7fffffff;
        for (std::uint32_t e = tid; e < num_experts; e += 256u) {
            const float kv = s_keys[e];
            const std::int32_t ei = static_cast<std::int32_t>(e);
            if (kv > best_v || (kv == best_v && ei < best_id)) {
                best_v = kv;
                best_id = ei;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_id, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_id)) {
                best_v = ov;
                best_id = oi;
            }
        }
        if (lane == 0u) {
            s_wave_val[wid] = best_v;
            s_wave_id[wid] = best_id;
        }
        __syncthreads();
        if (wid == 0u) {
            best_v = (lane < 8u) ? s_wave_val[lane] : -3.402823466e+38f;
            best_id = (lane < 8u) ? s_wave_id[lane] : 0x7fffffff;
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor(best_v, off, 32);
                const std::int32_t oi = __shfl_xor(best_id, off, 32);
                if (ov > best_v || (ov == best_v && oi < best_id)) {
                    best_v = ov;
                    best_id = oi;
                }
            }
            if (lane == 0u) {
                out_ids[k] = best_id;
                const float w = sigmoid_moe(logits_row[best_id]);
                out_w[k] = w;
                s_wsum += w;
                s_keys[best_id] = -__int_as_float(0x7f800000);
            }
        }
        __syncthreads();
    }

    const float denom = s_wsum > 0.0f ? s_wsum : 1.0f;
    const float scale = routed_scale / denom;
    if (tid < topk) {
        out_w[tid] *= scale;
    }
}

__global__ void __launch_bounds__(256) mistral5_moe_build_groups_fast_kernel(
    const std::int32_t* __restrict__ topk_ids,
    std::uint32_t* __restrict__ group_expert,
    std::uint32_t* __restrict__ group_rows,
    std::uint32_t* __restrict__ group_count,
    std::int32_t* __restrict__ w1_row_index,
    std::int32_t* __restrict__ token_slot_row,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts,
    std::uint32_t group_cap) {
    __shared__ std::uint32_t s_cnt[1024];
    __shared__ std::uint32_t s_gbase[1024];
    __shared__ std::uint32_t s_fill[1024];
    __shared__ std::uint32_t s_total_groups;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t total = rows * topk;
    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        s_cnt[e] = 0u;
        s_fill[e] = 0u;
    }
    __syncthreads();

    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t e = static_cast<std::uint32_t>(topk_ids[idx]);
        if (e < num_experts) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t g = 0u;
        for (std::uint32_t e = 0u; e < num_experts; ++e) {
            const std::uint32_t c = s_cnt[e];
            s_gbase[e] = g;
            if (c > 0u) {
                const std::uint32_t ng = (c + 15u) >> 4u;
                for (std::uint32_t k = 0u; k < ng; ++k) {
                    const std::uint32_t rem = c - (k << 4u);
                    group_expert[g + k] = e;
                    group_rows[g + k] = rem < 16u ? rem : 16u;
                }
                g += ng;
            }
        }
        s_total_groups = g;
        *group_count = g;
    }
    __syncthreads();

    const std::uint32_t tg = s_total_groups;
    const std::uint32_t total_group_rows = group_cap * 16u;
    for (std::uint32_t i = tid; i < total_group_rows; i += 256u) {
        w1_row_index[i] = -1;
    }
    for (std::uint32_t g = tg + tid; g < group_cap; g += 256u) {
        group_rows[g] = 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        for (std::uint32_t idx = 0u; idx < total; ++idx) {
            const std::uint32_t e = static_cast<std::uint32_t>(topk_ids[idx]);
            if (e >= num_experts) {
                token_slot_row[idx] = -1;
                continue;
            }
            const std::uint32_t pos = s_fill[e]++;
            const std::uint32_t g = s_gbase[e] + (pos >> 4u);
            const std::uint32_t gr = (g << 4u) + (pos & 15u);
            w1_row_index[gr] = static_cast<std::int32_t>(idx / topk);
            token_slot_row[idx] = static_cast<std::int32_t>(gr);
        }
    }
}

__global__ void __launch_bounds__(32) mistral5_moe_build_groups_kernel(
    const std::int32_t* __restrict__ topk_ids,
    std::uint32_t* __restrict__ group_expert,
    std::uint32_t* __restrict__ group_rows,
    std::uint32_t* __restrict__ group_count,
    std::int32_t* __restrict__ w1_row_index,
    std::int32_t* __restrict__ token_slot_row,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t group_cap) {
    const std::uint32_t total = rows * topk;
    const std::uint32_t total_group_rows = group_cap * 16u;
    for (std::uint32_t i = threadIdx.x; i < total_group_rows; i += 32u) {
        w1_row_index[i] = -1;
    }
    for (std::uint32_t g = threadIdx.x; g < group_cap; g += 32u) {
        group_rows[g] = 0u;
    }
    for (std::uint32_t idx = threadIdx.x; idx < total; idx += 32u) {
        token_slot_row[idx] = -1;
    }
    __syncthreads();
    if (threadIdx.x != 0u) return;
    std::uint32_t gcount = 0u;
    for (std::uint32_t idx = 0u; idx < total; ++idx) {
        if (token_slot_row[idx] >= 0) continue;
        const std::uint32_t expert = static_cast<std::uint32_t>(topk_ids[idx]);
        std::uint32_t cur_g = gcount++;
        group_expert[cur_g] = expert;
        std::uint32_t r_in_g = 0u;
        for (std::uint32_t j = idx; j < total; ++j) {
            if (token_slot_row[j] >= 0) continue;
            if (static_cast<std::uint32_t>(topk_ids[j]) != expert) continue;
            if (r_in_g == 16u) {
                group_rows[cur_g] = 16u;
                cur_g = gcount++;
                group_expert[cur_g] = expert;
                r_in_g = 0u;
            }
            const std::uint32_t gr = cur_g * 16u + r_in_g;
            w1_row_index[gr] = static_cast<std::int32_t>(j / topk);
            token_slot_row[j] = static_cast<std::int32_t>(gr);
            ++r_in_g;
        }
        group_rows[cur_g] = r_in_g;
    }
    *group_count = gcount;
}

__global__ void __launch_bounds__(256) mistral5_moe_weighted_combine_kernel(
    const bf16_t* __restrict__ moe_w2_out,
    const std::int32_t* __restrict__ token_slot_row,
    const float* __restrict__ topk_weights,
    bf16_t* __restrict__ latent_acc,
    std::uint32_t topk,
    std::uint32_t latent_dim) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= latent_dim) return;

    float acc = 0.0f;
    for (std::uint32_t k = 0u; k < topk; ++k) {
        const std::int32_t gr = token_slot_row[static_cast<std::size_t>(row) * topk + k];
        if (gr < 0) continue;
        const float w = topk_weights[static_cast<std::size_t>(row) * topk + k];
        acc += w * bf16_to_f32_moe(moe_w2_out[static_cast<std::size_t>(gr) * latent_dim + d]);
    }
    latent_acc[static_cast<std::size_t>(row) * latent_dim + d] = f32_to_bf16_moe(acc);
}

__global__ void __launch_bounds__(256) mistral5_moe_mxfp4_native_small_gemm_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint64_t codes_batch_stride,
    std::uint64_t scales_batch_stride,
    std::uint32_t scale_row_stride,
    const bf16_t* __restrict__ input,
    const std::int32_t* __restrict__ row_index,
    const std::uint32_t* __restrict__ group_expert,
    const std::uint32_t* __restrict__ group_rows,
    const std::uint32_t* __restrict__ group_count,
    bf16_t* __restrict__ output,
    std::uint32_t out_features,
    std::uint32_t padded_k,
    std::uint32_t apply_clamped_relu2,
    float clamp_scale,
    float inv_clamp_scale) {
    const std::uint32_t g = blockIdx.y;
    if (g >= *group_count) return;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t n = blockIdx.x * 8u + wave;
    if (n >= out_features) return;

    const std::uint32_t expert = group_expert[g];
    const std::uint32_t nrows = group_rows[g];
    const std::uint8_t* e_codes = codes + static_cast<std::uint64_t>(expert) * codes_batch_stride;
    const std::uint8_t* e_scales = scales + static_cast<std::uint64_t>(expert) * scales_batch_stride;

    const std::uint32_t n_tile = n >> 4u;
    const std::uint32_t ol = n & 15u;
    const std::uint32_t k_blocks = padded_k >> 5u;

    for (std::uint32_t r = 0u; r < nrows; ++r) {
        const std::uint32_t gr = g * 16u + r;
        const std::int32_t src_row = row_index != nullptr ? row_index[gr] : static_cast<std::int32_t>(gr);
        if (src_row < 0) continue;
        const bf16_t* x_row = input + static_cast<std::size_t>(src_row) * padded_k;

        float acc = 0.0f;
        for (std::uint32_t kb = 0u; kb < k_blocks; ++kb) {
            const float sc = e8m0_decode_dev(e_scales[static_cast<std::size_t>(n) * scale_row_stride + kb]);
            const std::size_t blk_off =
                (static_cast<std::size_t>(n_tile) * k_blocks + kb) * 256u + ol * 16u;
            const std::uint32_t b_idx = lane & 15u;
            const std::uint8_t packed = e_codes[blk_off + b_idx];
            const std::uint8_t nib = (lane < 16u) ? (packed & 0xfu) : (packed >> 4u);
            const float wv = e2m1_decode_dev(nib) * sc;
            const float xv = bf16_to_f32_moe(x_row[kb * 32u + lane]);
            acc += xv * wv;
        }
        acc = wave32_sum_moe(acc);
        if (lane == 0u) {
            if (apply_clamped_relu2 != 0u) {
                const float x_bf16 = bf16_to_f32_moe(f32_to_bf16_moe(acc));
                acc = clamped_sqrelu_dev(x_bf16, clamp_scale, inv_clamp_scale);
            }
            output[static_cast<std::size_t>(gr) * out_features + n] = f32_to_bf16_moe(acc);
        }
    }
}

// S3-D: Fused Clamped SqReLU + MXFP4 Row-Ref FP8 Activation Quantizer.
// Eliminates the intermediate BF16 write+read pass between MoE w1 and w2, and skips
// all empty groups beyond *group_count. Produces bit-exact fp8_frag_offset layout for
// launch_gemm_mxfp4_w4a8_grouped.
__global__ void __launch_bounds__(256) mistral5_moe_w1_mxfp4_rowref_kernel(
    const bf16_t* __restrict__ latent_in,
    const std::int32_t* __restrict__ row_index,
    const std::uint32_t* __restrict__ group_rows,
    const std::uint32_t* __restrict__ group_count,
    std::uint8_t* __restrict__ act_codes,
    float* __restrict__ act_scales,
    std::uint32_t k,
    std::uint32_t k_padded,
    std::uint32_t code_stride,
    std::uint32_t scale_stride) {
    using ::shelf::quantization::codec::device::e4m3_decode_f32;
    using ::shelf::quantization::codec::device::e4m3_encode_u8;
    using ::shelf::quantization::codec::device::pow2_f32;

    const std::uint32_t g_idx = blockIdx.y;
    if (g_idx >= *group_count) return;
    const std::uint32_t r_in_g = blockIdx.x;
    const std::uint32_t row = g_idx * 16u + r_in_g;
    const std::uint32_t groups = (k_padded + 127u) / 128u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t waves = 8u;

    std::uint8_t* crow = act_codes +
        static_cast<std::size_t>(g_idx) * (static_cast<std::size_t>(code_stride) * 16u);
    float* row_scales = act_scales + static_cast<std::size_t>(row) * (scale_stride / 4u);

    const std::int32_t src_idx = (r_in_g < group_rows[g_idx]) ? row_index[row] : -1;
    if (src_idx < 0) {
        if (threadIdx.x == 0u) {
            for (std::uint32_t g = 0u; g < groups; ++g) row_scales[g] = 0.0f;
        }
        for (std::uint32_t g = wave; g < groups; g += waves) {
            const std::uint32_t i0 = g * 128u + lane * 4u;
            if (i0 + 4u <= k_padded) {
                const std::uint32_t off = (i0 >> 6u) * ::shelf::quantization::fp8::kFragBlockBytes +
                                          ::shelf::quantization::fp8::fp8_frag_offset(r_in_g, i0 & 63u);
                *reinterpret_cast<std::uint32_t*>(crow + off) = 0u;
            }
        }
        return;
    }

    extern __shared__ __align__(16) std::uint32_t smem[];
    std::uint32_t* s_pack = smem;
    std::int32_t* s_exp = reinterpret_cast<std::int32_t*>(s_pack + groups * 32u);
    std::int32_t* s_wmax = s_exp + groups;

    const bf16_t* src_row = latent_in + static_cast<std::size_t>(src_idx) * k;
    for (std::uint32_t g = wave; g < groups; g += waves) {
        const std::uint32_t i0 = g * 128u + lane * 4u;
        float vals[4];
        float peak = 0.0f;
        #pragma unroll
        for (std::uint32_t l = 0u; l < 4u; ++l) {
            const std::uint32_t i = i0 + l;
            const float v = (i < k) ? bf16_to_f32_moe(src_row[i]) : 0.0f;
            vals[l] = isfinite(v) ? v : 0.0f;
            const float av = fabsf(vals[l]);
            if (av > peak) peak = av;
        }
        peak = wave32_max_moe(peak);
        const std::int32_t e = e8m0_exponent_for_peak_safe(peak);
        const float inv = pow2_f32(-e);
        std::uint32_t packed = 0u;
        #pragma unroll
        for (std::uint32_t l = 0u; l < 4u; ++l) {
            packed |= static_cast<std::uint32_t>(e4m3_encode_u8(vals[l] * inv)) << (8u * l);
        }
        s_pack[g * 32u + lane] = packed;
        if (lane == 0u) s_exp[g] = e;
    }
    __syncthreads();

    std::int32_t wmax = -127;
    for (std::uint32_t g = wave; g < groups; g += waves) {
        if (s_exp[g] > wmax) wmax = s_exp[g];
    }
    wmax = wave32_max_i32_moe(wmax);
    if (lane == 0u) s_wmax[wave] = wmax;
    __syncthreads();

    std::int32_t ref = -127;
    for (std::uint32_t w = 0u; w < waves; ++w) {
        if (s_wmax[w] > ref) ref = s_wmax[w];
    }
    if (threadIdx.x == 0u) {
        row_scales[0] = pow2_f32(ref);
        for (std::uint32_t g = 1u; g < groups; ++g) row_scales[g] = 0.0f;
    }
    for (std::uint32_t g = wave; g < groups; g += waves) {
        const std::uint32_t i0 = g * 128u + lane * 4u;
        const std::uint32_t packed = s_pack[g * 32u + lane];
        const std::int32_t d = ref - s_exp[g];
        std::uint32_t out = 0u;
        if (d <= 120) {
            const float fold = pow2_f32(-d);
            #pragma unroll
            for (std::uint32_t l = 0u; l < 4u; ++l) {
                const std::uint8_t c = static_cast<std::uint8_t>((packed >> (8u * l)) & 0xffu);
                out |= static_cast<std::uint32_t>(e4m3_encode_u8(e4m3_decode_f32(c) * fold)) << (8u * l);
            }
        }
        if (i0 + 4u <= k_padded) {
            const std::uint32_t off = (i0 >> 6u) * ::shelf::quantization::fp8::kFragBlockBytes +
                                      ::shelf::quantization::fp8::fp8_frag_offset(r_in_g, i0 & 63u);
            *reinterpret_cast<std::uint32_t*>(crow + off) = out;
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_moe_clamped_relu2_mxfp4_rowref_kernel(
    const bf16_t* __restrict__ w1_out,
    const std::uint32_t* __restrict__ group_rows,
    const std::uint32_t* __restrict__ group_count,
    std::uint8_t* __restrict__ act_codes,
    float* __restrict__ act_scales,
    std::uint32_t k,
    std::uint32_t k_padded,
    std::uint32_t code_stride,
    std::uint32_t scale_stride,
    float clamp_scale,
    float inv_clamp_scale) {
    using ::shelf::quantization::codec::device::e4m3_decode_f32;
    using ::shelf::quantization::codec::device::e4m3_encode_u8;
    using ::shelf::quantization::codec::device::pow2_f32;

    const std::uint32_t g_idx = blockIdx.y;
    if (g_idx >= *group_count) return;
    const std::uint32_t r_in_g = blockIdx.x;
    const std::uint32_t row = g_idx * 16u + r_in_g;
    const std::uint32_t groups = (k_padded + 127u) / 128u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t waves = 8u;

    std::uint8_t* crow = act_codes +
        static_cast<std::size_t>(g_idx) * (static_cast<std::size_t>(code_stride) * 16u);
    float* row_scales = act_scales + static_cast<std::size_t>(row) * (scale_stride / 4u);

    if (r_in_g >= group_rows[g_idx]) {
        if (threadIdx.x == 0u) {
            for (std::uint32_t g = 0u; g < groups; ++g) row_scales[g] = 0.0f;
        }
        for (std::uint32_t g = wave; g < groups; g += waves) {
            const std::uint32_t i0 = g * 128u + lane * 4u;
            if (i0 + 4u <= k_padded) {
                const std::uint32_t off = (i0 >> 6u) * ::shelf::quantization::fp8::kFragBlockBytes +
                                          ::shelf::quantization::fp8::fp8_frag_offset(r_in_g, i0 & 63u);
                *reinterpret_cast<std::uint32_t*>(crow + off) = 0u;
            }
        }
        return;
    }

    extern __shared__ __align__(16) std::uint32_t smem[];
    std::uint32_t* s_pack = smem;
    std::int32_t* s_exp = reinterpret_cast<std::int32_t*>(s_pack + groups * 32u);
    std::int32_t* s_wmax = s_exp + groups;

    const bf16_t* src_row = w1_out + static_cast<std::size_t>(row) * k;
    for (std::uint32_t g = wave; g < groups; g += waves) {
        const std::uint32_t i0 = g * 128u + lane * 4u;
        float vals[4];
        float peak = 0.0f;
        #pragma unroll
        for (std::uint32_t l = 0u; l < 4u; ++l) {
            const std::uint32_t i = i0 + l;
            float v = 0.0f;
            if (i < k) {
                const float raw = bf16_to_f32_moe(src_row[i]);
                v = bf16_to_f32_moe(f32_to_bf16_moe(clamped_sqrelu_dev(raw, clamp_scale, inv_clamp_scale)));
            }
            vals[l] = isfinite(v) ? v : 0.0f;
            const float av = fabsf(vals[l]);
            if (av > peak) peak = av;
        }
        peak = wave32_max_moe(peak);
        const std::int32_t e = e8m0_exponent_for_peak_safe(peak);
        const float inv = pow2_f32(-e);
        std::uint32_t packed = 0u;
        #pragma unroll
        for (std::uint32_t l = 0u; l < 4u; ++l) {
            packed |= static_cast<std::uint32_t>(e4m3_encode_u8(vals[l] * inv)) << (8u * l);
        }
        s_pack[g * 32u + lane] = packed;
        if (lane == 0u) s_exp[g] = e;
    }
    __syncthreads();

    std::int32_t wmax = -127;
    for (std::uint32_t g = wave; g < groups; g += waves) {
        if (s_exp[g] > wmax) wmax = s_exp[g];
    }
    wmax = wave32_max_i32_moe(wmax);
    if (lane == 0u) s_wmax[wave] = wmax;
    __syncthreads();

    std::int32_t ref = -127;
    for (std::uint32_t w = 0u; w < waves; ++w) {
        if (s_wmax[w] > ref) ref = s_wmax[w];
    }
    if (threadIdx.x == 0u) {
        row_scales[0] = pow2_f32(ref);
        for (std::uint32_t g = 1u; g < groups; ++g) row_scales[g] = 0.0f;
    }
    for (std::uint32_t g = wave; g < groups; g += waves) {
        const std::uint32_t i0 = g * 128u + lane * 4u;
        const std::uint32_t packed = s_pack[g * 32u + lane];
        const std::int32_t d = ref - s_exp[g];
        std::uint32_t out = 0u;
        if (d <= 120) {
            const float fold = pow2_f32(-d);
            #pragma unroll
            for (std::uint32_t l = 0u; l < 4u; ++l) {
                const std::uint8_t c = static_cast<std::uint8_t>((packed >> (8u * l)) & 0xffu);
                out |= static_cast<std::uint32_t>(e4m3_encode_u8(e4m3_decode_f32(c) * fold)) << (8u * l);
            }
        }
        if (i0 + 4u <= k_padded) {
            const std::uint32_t off = (i0 >> 6u) * ::shelf::quantization::fp8::kFragBlockBytes +
                                      ::shelf::quantization::fp8::fp8_frag_offset(r_in_g, i0 & 63u);
            *reinterpret_cast<std::uint32_t*>(crow + off) = out;
        }
    }
}

// S3-D: Active-group-only Clamped SqReLU for EXL3 MoE (skips unused groups and padded rows,
// cutting M=1 decode activation memory traffic by up to 16x).
__global__ void __launch_bounds__(256) mistral5_moe_clamped_relu2_active_groups_kernel(
    bf16_t* __restrict__ data,
    const std::uint32_t* __restrict__ group_rows,
    const std::uint32_t* __restrict__ group_count,
    std::uint32_t hidden_dim,
    float clamp_scale,
    float inv_clamp_scale) {
    const std::uint32_t g = blockIdx.y;
    if (g >= *group_count) return;
    const std::uint32_t nrows = group_rows[g];
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_dim) return;
    for (std::uint32_t r = 0u; r < nrows; ++r) {
        const std::size_t idx = static_cast<std::size_t>(g * 16u + r) * hidden_dim + d;
        const float x = bf16_to_f32_moe(data[idx]);
        data[idx] = f32_to_bf16_moe(clamped_sqrelu_dev(x, clamp_scale, inv_clamp_scale));
    }
}

}

hipError_t launch_router_sigmoid_topk(
    const float* router_logits,
    const float* router_biases,
    std::int32_t* topk_ids,
    float* topk_weights,
    std::uint32_t rows,
    std::uint32_t num_experts,
    std::uint32_t topk,
    float routed_scale,
    RouterBiasSpace bias_space,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (num_experts > 1024u || topk > 256u || topk > num_experts || topk == 0u) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL(
        mistral5_router_sigmoid_topk_kernel, dim3(rows), dim3(256u), 0u, stream,
        router_logits, router_biases, topk_ids, topk_weights,
        num_experts, topk, routed_scale,
        bias_space == RouterBiasSpace::Logit ? 1u : 0u);
    return hipGetLastError();
}

hipError_t launch_moe_routed_mxfp4_forward(
    const Mxfp4DeviceExpertPlane& w1,
    const Mxfp4DeviceExpertPlane& w2,
    const bf16_t* latent_in,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    bf16_t* latent_acc,
    RankWorkspace& ws,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t local_expert_hidden,
    float clamp_scale,
    hipStream_t stream) {
    if (rows == 0u || topk == 0u) return hipSuccess;
    if (rows > ws.max_batch_rows || rows > ws.moe_group_capacity / topk ||
        rows > 65535u / topk || w1.num_experts != w2.num_experts || topk > w1.num_experts || topk > 256u ||
        w1.out_features != local_expert_hidden || w2.out_features != latent_dim) {
        return hipErrorInvalidValue;
    }
    const std::uint32_t group_cap = rows * topk;

    if (w1.num_experts <= 1024u) {
        hipLaunchKernelGGL(
            mistral5_moe_build_groups_fast_kernel, dim3(1u), dim3(256u), 0u, stream,
            topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            ws.moe_w1_row_index, ws.moe_token_slot_row, rows, topk, w1.num_experts, group_cap);
    } else {
        hipLaunchKernelGGL(
            mistral5_moe_build_groups_kernel, dim3(1u), dim3(32u), 0u, stream,
            topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            ws.moe_w1_row_index, ws.moe_token_slot_row, rows, topk, group_cap);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const bool use_wmma_w1 =
        (w1.padded_k >= 128u) && ((w1.padded_k % 128u) == 0u) &&
        (w1.out_features >= 16u) && ((w1.out_features % 16u) == 0u);
    const bool use_wmma_w2 =
        (w2.padded_k >= 128u) && ((w2.padded_k % 128u) == 0u) &&
        (w2.out_features >= 16u) && ((w2.out_features % 16u) == 0u);
    const float inv_clamp = 1.0f / clamp_scale;

    if (use_wmma_w1) {
        const std::uint32_t groups_w1 = (w1.padded_k + 127u) / 128u;
        const std::size_t smem_w1 =
            (static_cast<std::size_t>(groups_w1) * 32u + groups_w1 + 8u) * sizeof(std::uint32_t);
        const dim3 qgrid_w1(16u, group_cap, 1u);
        hipLaunchKernelGGL(
            mistral5_moe_w1_mxfp4_rowref_kernel, qgrid_w1, dim3(256u), smem_w1, stream,
            latent_in, ws.moe_w1_row_index, ws.moe_group_rows, ws.moe_group_count,
            ws.mxfp4_act_codes, ws.mxfp4_act_scales,
            latent_dim, w1.padded_k,
            ws.mxfp4_w1_code_stride, ws.mxfp4_w1_scale_stride);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        err = kernel::launch_gemm_mxfp4_w4a8_grouped(
            w1.codes, w1.scales, w1.row_ref_exact ? w1.row_ref : nullptr,
            reinterpret_cast<const std::int8_t*>(ws.mxfp4_act_codes),
            ws.mxfp4_act_scales,
            ws.moe_w1_out, kernel::Mxfp4GemmOutputDType::BF16,
            w1.out_features, w1.padded_k, w1.weight_rows,
            w1.codes_batch_stride_bytes, w1.scales_batch_stride_bytes,
            w1.scale_row_stride_bytes,
            ws.mxfp4_w1_code_stride, ws.mxfp4_w1_scale_stride,
            local_expert_hidden,
            ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            group_cap, stream);
        if (err != hipSuccess) return err;
    } else {
        // S3-D: Fuse Clamped SqReLU directly into w1 epilogue when w2 doesn't fuse it.
        const std::uint32_t fuse_act = use_wmma_w2 ? 0u : 1u;
        const dim3 grid1((w1.out_features + 7u) / 8u, group_cap, 1u);
        hipLaunchKernelGGL(
            mistral5_moe_mxfp4_native_small_gemm_kernel, grid1, dim3(256u), 0u, stream,
            w1.codes, w1.scales, w1.codes_batch_stride_bytes, w1.scales_batch_stride_bytes,
            w1.scale_row_stride_bytes, latent_in, ws.moe_w1_row_index,
            ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            ws.moe_w1_out, w1.out_features, w1.padded_k,
            fuse_act, clamp_scale, inv_clamp);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    if (use_wmma_w2) {
        // S3-D: Fused Clamped SqReLU + MXFP4 rowref activation quantizer (eliminates
        // intermediate BF16 round-trip and skips empty groups).
        const std::uint32_t groups = (w2.padded_k + 127u) / 128u;
        const std::size_t smem_bytes =
            (static_cast<std::size_t>(groups) * 32u + groups + 8u) * sizeof(std::uint32_t);
        const dim3 qgrid(16u, group_cap, 1u);
        hipLaunchKernelGGL(
            mistral5_moe_clamped_relu2_mxfp4_rowref_kernel, qgrid, dim3(256u), smem_bytes, stream,
            ws.moe_w1_out, ws.moe_group_rows, ws.moe_group_count,
            ws.mxfp4_act_codes, ws.mxfp4_act_scales,
            local_expert_hidden, w2.padded_k,
            ws.mxfp4_w2_code_stride, ws.mxfp4_w2_scale_stride,
            clamp_scale, inv_clamp);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        err = kernel::launch_gemm_mxfp4_w4a8_grouped(
            w2.codes, w2.scales, w2.row_ref_exact ? w2.row_ref : nullptr,
            reinterpret_cast<const std::int8_t*>(ws.mxfp4_act_codes),
            ws.mxfp4_act_scales,
            ws.moe_w2_out, kernel::Mxfp4GemmOutputDType::BF16,
            w2.out_features, w2.padded_k, w2.weight_rows,
            w2.codes_batch_stride_bytes, w2.scales_batch_stride_bytes,
            w2.scale_row_stride_bytes,
            ws.mxfp4_w2_code_stride, ws.mxfp4_w2_scale_stride,
            latent_dim,
            ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            group_cap, stream);
        if (err != hipSuccess) return err;
    } else {
        if (use_wmma_w1) {
            const dim3 agrid((local_expert_hidden + 255u) / 256u, group_cap, 1u);
            hipLaunchKernelGGL(
                mistral5_moe_clamped_relu2_active_groups_kernel, agrid, dim3(256u), 0u, stream,
                ws.moe_w1_out, ws.moe_group_rows, ws.moe_group_count,
                local_expert_hidden, clamp_scale, inv_clamp);
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
        const dim3 grid2((w2.out_features + 7u) / 8u, group_cap, 1u);
        hipLaunchKernelGGL(
            mistral5_moe_mxfp4_native_small_gemm_kernel, grid2, dim3(256u), 0u, stream,
            w2.codes, w2.scales, w2.codes_batch_stride_bytes, w2.scales_batch_stride_bytes,
            w2.scale_row_stride_bytes, ws.moe_w1_out, nullptr,
            ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            ws.moe_w2_out, w2.out_features, w2.padded_k,
            0u, clamp_scale, inv_clamp);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    const dim3 cgrid((latent_dim + 255u) / 256u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_moe_weighted_combine_kernel, cgrid, dim3(256u), 0u, stream,
        ws.moe_w2_out, ws.moe_token_slot_row, topk_weights, latent_acc, topk, latent_dim);
    return hipGetLastError();
}

hipError_t launch_moe_routed_exl3_forward(
    const Exl3DeviceExpertPlane& w1,
    const Exl3DeviceExpertPlane& w2,
    const bf16_t* latent_in,
    const std::int32_t* topk_ids,
    const float* topk_weights,
    bf16_t* latent_acc,
    RankWorkspace& ws,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t local_expert_hidden,
    float clamp_scale,
    hipStream_t stream) {
    if (rows == 0u || topk == 0u) return hipSuccess;
    if (rows > ws.max_batch_rows || rows > ws.moe_group_capacity / topk || rows > 65535u / topk ||
        w1.num_experts != w2.num_experts || topk > w1.num_experts || topk > 256u ||
        w1.out_features != local_expert_hidden || w1.in_features != latent_dim ||
        w2.out_features != latent_dim || w2.in_features != local_expert_hidden) {
        return hipErrorInvalidValue;
    }
    if (w1.padded_out != local_expert_hidden || w1.padded_in != latent_dim ||
        w2.padded_out != latent_dim || w2.padded_in != local_expert_hidden) {
        return hipErrorNotSupported;
    }
    const std::uint32_t group_cap = rows * topk;

    if (w1.num_experts <= 1024u) {
        hipLaunchKernelGGL(
            mistral5_moe_build_groups_fast_kernel, dim3(1u), dim3(256u), 0u, stream,
            topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            ws.moe_w1_row_index, ws.moe_token_slot_row, rows, topk, w1.num_experts, group_cap);
    } else {
        hipLaunchKernelGGL(
            mistral5_moe_build_groups_kernel, dim3(1u), dim3(32u), 0u, stream,
            topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            ws.moe_w1_row_index, ws.moe_token_slot_row, rows, topk, group_cap);
    }
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    kernel::Exl3GroupedArgs args1{};
    args1.nmajor = false;
    args1.trellis = w1.trellis;
    args1.suh = w1.suh;
    args1.svh = w1.svh;
    args1.input = latent_in;
    args1.output = ws.moe_w1_out;
    args1.out_features = w1.padded_out;
    args1.k = w1.padded_in;
    args1.input_row_stride = latent_dim;
    args1.output_row_stride = local_expert_hidden;
    args1.output_dtype = 0u;
    args1.ka = w1.expert_rates != nullptr ? 0u : w1.ka;
    args1.half = w1.expert_rates != nullptr ? 0u : (w1.half ? 1u : 0u);
    args1.trellis_batch_stride = w1.expert_rates != nullptr ? 0u : w1.trellis_batch_stride_bytes;
    args1.suh_batch_stride = w1.suh_batch_stride_bytes;
    args1.svh_batch_stride = w1.svh_batch_stride_bytes;
    args1.group_expert = ws.moe_group_expert;
    args1.group_rows = ws.moe_group_rows;
    args1.group_count = ws.moe_group_count;
    args1.row_token = ws.moe_w1_row_index;
    args1.group_capacity = group_cap;
    args1.expert_rates = w1.expert_rates;
    err = kernel::launch_gemm_exl3_int8_grouped(args1, stream);
    if (err != hipSuccess) return err;

    // S3-D: Active-group-only Clamped SqReLU (skips unused groups and padded rows).
    {
        const dim3 agrid((local_expert_hidden + 255u) / 256u, group_cap, 1u);
        hipLaunchKernelGGL(
            mistral5_moe_clamped_relu2_active_groups_kernel, agrid, dim3(256u), 0u, stream,
            ws.moe_w1_out, ws.moe_group_rows, ws.moe_group_count,
            local_expert_hidden, clamp_scale, 1.0f / clamp_scale);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }

    kernel::Exl3GroupedArgs args2{};
    args2.nmajor = false;
    args2.trellis = w2.trellis;
    args2.suh = w2.suh;
    args2.svh = w2.svh;
    args2.input = ws.moe_w1_out;
    args2.output = ws.moe_w2_out;
    args2.out_features = w2.padded_out;
    args2.k = w2.padded_in;
    args2.input_row_stride = local_expert_hidden;
    args2.output_row_stride = latent_dim;
    args2.output_dtype = 0u;
    args2.ka = w2.expert_rates != nullptr ? 0u : w2.ka;
    args2.half = w2.expert_rates != nullptr ? 0u : (w2.half ? 1u : 0u);
    args2.trellis_batch_stride = w2.expert_rates != nullptr ? 0u : w2.trellis_batch_stride_bytes;
    args2.suh_batch_stride = w2.suh_batch_stride_bytes;
    args2.svh_batch_stride = w2.svh_batch_stride_bytes;
    args2.group_expert = ws.moe_group_expert;
    args2.group_rows = ws.moe_group_rows;
    args2.group_count = ws.moe_group_count;
    args2.row_token = nullptr;
    args2.group_capacity = group_cap;
    args2.expert_rates = w2.expert_rates;
    err = kernel::launch_gemm_exl3_int8_grouped(args2, stream);
    if (err != hipSuccess) return err;

    const dim3 cgrid((latent_dim + 255u) / 256u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_moe_weighted_combine_kernel, cgrid, dim3(256u), 0u, stream,
        ws.moe_w2_out, ws.moe_token_slot_row, topk_weights, latent_acc, topk, latent_dim);
    return hipGetLastError();
}

}
