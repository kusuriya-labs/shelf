#include <shelf/models/mistral5/moe.h>

#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_half.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/models/mistral5/ops.h>
#include <shelf/quantization/codec/e2m1_detail.h>
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/fp8/fp8_frag.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace shelf::mistral5 {
namespace {

using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using float8_t = float __attribute__((ext_vector_type(8)));

#if defined(__gfx1200__) || defined(__gfx1201__)
constexpr std::uint32_t kMxfp4FoldMag[16][2] = {
    {0x3C383000u, 0x4C484440u}, {0x34302800u, 0x44403C38u},
    {0x2C282000u, 0x3C383430u}, {0x24201800u, 0x34302C28u},
    {0x1C181000u, 0x2C282420u}, {0x14100800u, 0x24201C18u},
    {0x0C080400u, 0x1C181410u}, {0x06040200u, 0x14100C08u},
    {0x03020100u, 0x0C080604u}, {0x02010000u, 0x06040302u},
    {0x01000000u, 0x03020201u}, {0x00000000u, 0x02010100u},
    {0x00000000u, 0x01000000u}, {0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u},
};

__device__ __forceinline__ int32x2_t mxfp4_expand_moe(std::uint32_t q4, std::uint32_t t0, std::uint32_t t1) {
    const std::uint32_t even = q4;
    const std::uint32_t odd = q4 >> 4u;
    const std::int32_t lo = static_cast<std::int32_t>(
        __builtin_amdgcn_perm(t1, t0, even & 0x07070707u) | ((even & 0x08080808u) << 4u));
    const std::int32_t hi = static_cast<std::int32_t>(
        __builtin_amdgcn_perm(t1, t0, odd & 0x07070707u) | ((odd & 0x08080808u) << 4u));
    return int32x2_t{lo, hi};
}

__device__ __forceinline__ void mxfp4_weight_pair_moe(
    const std::uint8_t* wp, std::uint32_t t0, std::uint32_t t1,
    int32x2_t& w0, int32x2_t& w1) {
    const std::uint64_t packed = *reinterpret_cast<const std::uint64_t*>(wp);
    const int32x2_t lo = mxfp4_expand_moe(static_cast<std::uint32_t>(packed), t0, t1);
    const int32x2_t hi = mxfp4_expand_moe(static_cast<std::uint32_t>(packed >> 32u), t0, t1);
    w0 = int32x2_t{lo[0], hi[0]};
    w1 = int32x2_t{lo[1], hi[1]};
}

__device__ __forceinline__ std::uint32_t mxfp4_fold_d_moe(int ref, int e8m0) {
    const int d = ref - e8m0;
    return d < 0 ? 0u : (d > 15 ? 15u : static_cast<std::uint32_t>(d));
}

__device__ __forceinline__ float mxfp4_e8m0_f32_moe(std::uint8_t byte) {
    const std::uint32_t bits = static_cast<std::uint32_t>(byte) << 23u;
    return __uint_as_float(bits != 0u ? bits : 0x00400000u);
}
#endif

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

__global__ void __launch_bounds__(256) mistral5_moe_build_groups_parallel_kernel(
    const std::int32_t* __restrict__ topk_ids,
    std::uint32_t* __restrict__ group_expert,
    std::uint32_t* __restrict__ group_rows,
    std::uint32_t* __restrict__ group_count,
    std::uint32_t* __restrict__ expert_group_begin,
    std::int32_t* __restrict__ w1_row_index,
    std::int32_t* __restrict__ token_slot_row,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts) {
    __shared__ std::uint32_t s_cnt[1024];
    __shared__ std::uint32_t s_gbegin[1024];
    __shared__ std::uint32_t s_off[1024];
    __shared__ std::uint32_t s_wsum[8];
    __shared__ std::uint32_t s_total_groups;

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        s_cnt[e] = 0u;
        s_off[e] = 0u;
    }
    __syncthreads();

    const std::uint32_t total = rows * topk;
    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t e = static_cast<std::uint32_t>(topk_ids[idx]);
        if (e < num_experts) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    std::uint32_t g_loc[4];
    std::uint32_t loc_sum = 0u;
    #pragma unroll
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const std::uint32_t e = tid * 4u + q;
        const std::uint32_t ng = (e < num_experts) ? ((s_cnt[e] + 15u) >> 4u) : 0u;
        g_loc[q] = ng;
        loc_sum += ng;
    }

    std::uint32_t w_inc = loc_sum;
    #pragma unroll
    for (std::uint32_t off = 1u; off < 32u; off <<= 1u) {
        const std::uint32_t n = __shfl_up(w_inc, off, 32);
        if (lane >= off) w_inc += n;
    }
    if (lane == 31u) s_wsum[wave] = w_inc;
    __syncthreads();

    if (wave == 0u) {
        std::uint32_t v = lane < 8u ? s_wsum[lane] : 0u;
        #pragma unroll
        for (std::uint32_t off = 1u; off < 8u; off <<= 1u) {
            const std::uint32_t n = __shfl_up(v, off, 32);
            if (lane >= off) v += n;
        }
        if (lane < 8u) s_wsum[lane] = v;
        if (lane == 7u) {
            s_total_groups = v;
            *group_count = v;
        }
    }
    __syncthreads();

    const std::uint32_t wave_excl = wave > 0u ? s_wsum[wave - 1u] : 0u;
    std::uint32_t base = wave_excl + (w_inc - loc_sum);
    #pragma unroll
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const std::uint32_t e = tid * 4u + q;
        if (e < num_experts) {
            s_gbegin[e] = base;
            if (expert_group_begin != nullptr) {
                expert_group_begin[e] = base;
            }
            base += g_loc[q];
        }
    }
    __syncthreads();

    const std::uint32_t active_group_rows = s_total_groups * 16u;
    for (std::uint32_t i = tid; i < active_group_rows; i += 256u) {
        w1_row_index[i] = -1;
    }
    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        const std::uint32_t cnt = s_cnt[e];
        if (cnt == 0u) continue;
        const std::uint32_t g0 = s_gbegin[e];
        const std::uint32_t ng = (cnt + 15u) >> 4u;
        for (std::uint32_t gi = 0u; gi < ng; ++gi) {
            group_expert[g0 + gi] = e;
            const std::uint32_t rem = cnt - gi * 16u;
            group_rows[g0 + gi] = rem < 16u ? rem : 16u;
        }
    }
    __syncthreads();

    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t e = static_cast<std::uint32_t>(topk_ids[idx]);
        if (e >= num_experts) {
            token_slot_row[idx] = -1;
            continue;
        }
        const std::uint32_t pos = atomicAdd(&s_off[e], 1u);
        const std::uint32_t gr = s_gbegin[e] * 16u + pos;
        w1_row_index[gr] = static_cast<std::int32_t>(idx / topk);
        token_slot_row[idx] = static_cast<std::int32_t>(gr);
    }
}

template <bool kFold>
__global__ void __launch_bounds__(256) mistral5_moe_mxfp4_w4a8_grouped_prefill_kernel(
    const std::uint8_t* __restrict__ weight_codes,
    const std::uint8_t* __restrict__ weight_scales,
    const std::uint8_t* __restrict__ weight_ref,
    const std::uint8_t* __restrict__ activation_codes,
    const float* __restrict__ activation_scales,
    bf16_t* __restrict__ output,
    std::uint32_t out_features,
    std::uint32_t k_padded,
    std::uint64_t codes_batch_stride,
    std::uint64_t scales_batch_stride,
    std::uint32_t weight_rows,
    std::uint32_t weight_scale_stride,
    std::uint32_t activation_code_stride,
    std::uint32_t activation_scale_stride,
    std::uint32_t output_row_stride,
    const std::uint32_t* __restrict__ group_expert,
    const std::uint32_t* __restrict__ group_rows,
    const std::uint32_t* __restrict__ expert_group_begin,
    const std::uint32_t* __restrict__ group_count) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    constexpr std::uint32_t kMaxGroups = 4u;
    constexpr std::uint32_t kWeightBlockBytes = ::shelf::quantization::mxfp4::mxfp4_native_block_bytes;
    constexpr std::uint32_t kFragBlockBytes = 1024u;
    constexpr std::uint32_t kFragLaneBytes = 32u;

    const std::uint32_t g0 = blockIdx.y;
    const std::uint32_t gcount = group_count[0];
    if (g0 >= gcount) return;
    const std::uint32_t expert = __builtin_amdgcn_readfirstlane(group_expert[g0]);
    const std::uint32_t begin = __builtin_amdgcn_readfirstlane(expert_group_begin[expert]);
    if (((g0 - begin) & (kMaxGroups - 1u)) != 0u) return;

    std::uint32_t active_groups = 1u;
    std::uint32_t g_rows[kMaxGroups];
    g_rows[0] = group_rows[g0];
    #pragma unroll
    for (std::uint32_t t = 1u; t < kMaxGroups; ++t) {
        if (g0 + t < gcount &&
            static_cast<std::uint32_t>(__builtin_amdgcn_readfirstlane(group_expert[g0 + t])) == expert) {
            g_rows[t] = group_rows[g0 + t];
            active_groups = t + 1u;
        } else {
            g_rows[t] = 0u;
            break;
        }
    }

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t m_lane = lane & 15u;
    const std::uint32_t k_group = lane >> 4u;

    const std::uint32_t out_start = blockIdx.x * 128u + wave * 16u;
    const std::uint32_t o_self = out_start + m_lane;
    const bool out_valid = o_self < out_features;

    const std::uint32_t nb = k_padded >> 5u;
    const std::uint32_t as_row_floats = activation_scale_stride >> 2u;

    const std::uint8_t* wrow = weight_codes +
        static_cast<std::size_t>(expert) * static_cast<std::size_t>(codes_batch_stride) +
        static_cast<std::size_t>(o_self >> 4u) * (static_cast<std::size_t>(nb) * kWeightBlockBytes) +
        static_cast<std::size_t>(o_self & 15u) * 16u + k_group * 8u;
    const std::uint8_t* wsrow = weight_scales +
        static_cast<std::size_t>(expert) * static_cast<std::size_t>(scales_batch_stride) +
        static_cast<std::size_t>(o_self) * weight_scale_stride;

    const std::size_t act_group_bytes = static_cast<std::size_t>(activation_code_stride) * 16u;
    const std::uint8_t* arow_base = activation_codes +
        static_cast<std::size_t>(g0) * act_group_bytes +
        static_cast<std::size_t>(lane) * kFragLaneBytes;

    __shared__ uint2 mag_lds[16];
    int ref = 0;
    float epi = 1.0f;
    if constexpr (kFold) {
        if (tid < 16u) {
            mag_lds[tid] = make_uint2(kMxfp4FoldMag[tid][0], kMxfp4FoldMag[tid][1]);
        }
        if (out_valid) {
            ref = static_cast<int>(weight_ref[static_cast<std::size_t>(expert) * weight_rows + o_self]);
            epi = mxfp4_e8m0_f32_moe(static_cast<std::uint8_t>(ref));
        }
        __syncthreads();
    }

    float8_t acc[kMaxGroups];
    #pragma unroll
    for (std::uint32_t t = 0u; t < kMaxGroups; ++t) {
        acc[t] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    for (std::uint32_t ib = 0u; ib < nb; ++ib) {
        std::uint32_t t0 = kMxfp4FoldMag[0][0];
        std::uint32_t t1 = kMxfp4FoldMag[0][1];
        float ws_val = 0.0f;
        int32x2_t w0 = {};
        int32x2_t w1 = {};
        if (out_valid) {
            if constexpr (kFold) {
                const uint2 mg = mag_lds[mxfp4_fold_d_moe(ref, wsrow[ib])];
                t0 = mg.x;
                t1 = mg.y;
            } else {
                ws_val = mxfp4_e8m0_f32_moe(wsrow[ib]);
            }
            mxfp4_weight_pair_moe(wrow + static_cast<std::size_t>(ib) * kWeightBlockBytes, t0, t1, w0, w1);
        }
        const std::uint32_t aoff = (ib >> 1u) * kFragBlockBytes + (ib & 1u) * 16u;
        #pragma unroll
        for (std::uint32_t t = 0u; t < kMaxGroups; ++t) {
            if (t >= active_groups) break;
            const std::uint8_t* ap = arow_base + static_cast<std::size_t>(t) * act_group_bytes + aoff;
            const int32x2_t a0 = *reinterpret_cast<const int32x2_t*>(ap);
            const int32x2_t a1 = *reinterpret_cast<const int32x2_t*>(ap + 8u);
            if constexpr (kFold) {
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, acc[t]);
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, acc[t]);
            } else {
                float8_t c = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a0, w0, c);
                c = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a1, w1, c);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    acc[t][j] = fmaf(c[j], ws_val, acc[t][j]);
                }
            }
        }
    }

    if (!out_valid) return;
    #pragma unroll
    for (std::uint32_t t = 0u; t < kMaxGroups; ++t) {
        if (t >= active_groups) break;
        const std::uint32_t nrows = g_rows[t];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const std::uint32_t inside = 8u * k_group + static_cast<std::uint32_t>(j);
            if (inside >= nrows) continue;
            const std::uint32_t r = (g0 + t) * 16u + inside;
            float v = acc[t][j];
            if constexpr (kFold) v *= epi;
            v *= activation_scales[static_cast<std::size_t>(r) * as_row_floats];
            output[static_cast<std::size_t>(r) * output_row_stride + o_self] = f32_to_bf16_moe(v);
        }
    }
#else
    (void)weight_codes; (void)weight_scales; (void)weight_ref;
    (void)activation_codes; (void)activation_scales; (void)output;
    (void)out_features; (void)k_padded; (void)codes_batch_stride; (void)scales_batch_stride;
    (void)weight_rows; (void)weight_scale_stride; (void)activation_code_stride;
    (void)activation_scale_stride; (void)output_row_stride;
    (void)group_expert; (void)group_rows; (void)expert_group_begin; (void)group_count;
#endif
}

__global__ void __launch_bounds__(256) mistral5_moe_clamped_relu2_exl3_activate_kernel(
    const bf16_t* __restrict__ w1_out,
    const std::uint16_t* __restrict__ suh,
    std::uint8_t* __restrict__ codes,
    float* __restrict__ scales,
    const std::uint32_t* __restrict__ group_expert,
    const std::uint32_t* __restrict__ group_rows,
    const std::uint32_t* __restrict__ group_count,
    std::uint32_t k,
    std::uint64_t suh_batch_stride_bytes,
    float clamp_scale,
    float inv_clamp_scale) {
    const std::uint32_t g_idx = blockIdx.y;
    if (g_idx >= group_count[0]) return;
    const std::uint32_t r_in_g = blockIdx.x;
    const std::uint32_t row = g_idx * 16u + r_in_g;
    const std::uint32_t chunks = k >> 7u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;

    std::uint8_t* c_dst = codes + static_cast<std::size_t>(row) * k;
    float* s_dst = scales + static_cast<std::size_t>(row) * chunks;

    if (r_in_g >= group_rows[g_idx]) {
        for (std::uint32_t c = wave; c < chunks; c += 8u) {
            *reinterpret_cast<std::uint32_t*>(c_dst + c * 128u + lane * 4u) = 0u;
            if (lane == 0u) s_dst[c] = 0.0f;
        }
        return;
    }

    const std::uint32_t expert = __builtin_amdgcn_readfirstlane(group_expert[g_idx]);
    const std::uint16_t* suh_e = suh + static_cast<std::size_t>(expert) * (suh_batch_stride_bytes >> 1u);
    const bf16_t* src_row = w1_out + static_cast<std::size_t>(row) * k;
    constexpr float kInvSqrt128 = 0.08838834764831844055f;

    for (std::uint32_t c = wave; c < chunks; c += 8u) {
        const std::uint32_t off = c * 128u + lane * 4u;
        const uint2 raw_x = *reinterpret_cast<const uint2*>(src_row + off);
        const uint2 raw_s = *reinterpret_cast<const uint2*>(suh_e + off);
        auto act_val = [&](std::uint16_t bits) -> float {
            const float r = bf16_to_f32_moe(bf16_t{bits});
            return bf16_to_f32_moe(f32_to_bf16_moe(clamped_sqrelu_dev(r, clamp_scale, inv_clamp_scale)));
        };
        float v0 = act_val(static_cast<std::uint16_t>(raw_x.x & 0xFFFFu)) *
                   __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw_s.x & 0xFFFFu)));
        float v1 = act_val(static_cast<std::uint16_t>(raw_x.x >> 16u)) *
                   __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw_s.x >> 16u)));
        float v2 = act_val(static_cast<std::uint16_t>(raw_x.y & 0xFFFFu)) *
                   __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw_s.y & 0xFFFFu)));
        float v3 = act_val(static_cast<std::uint16_t>(raw_x.y >> 16u)) *
                   __half2float(__ushort_as_half(static_cast<std::uint16_t>(raw_s.y >> 16u)));
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = wave32_max_moe(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float scale = peak / 127.0f;
        auto q8 = [&](float v) -> std::uint32_t {
            if (!(scale > 0.0f)) return 0u;
            const float q = fminf(fmaxf(rintf(v / scale), -128.0f), 127.0f);
            return static_cast<std::uint32_t>(static_cast<std::int32_t>(q)) & 0xFFu;
        };
        const std::uint32_t packed = q8(v0) | (q8(v1) << 8u) | (q8(v2) << 16u) | (q8(v3) << 24u);
        *reinterpret_cast<std::uint32_t*>(c_dst + off) = packed;
        if (lane == 0u) s_dst[c] = scale;
    }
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

template <bool kApplyClampedRelu2>
__global__ void __launch_bounds__(256) mistral5_moe_mxfp4_rowref_grouped_kernel(
    const bf16_t* __restrict__ src_buf,
    const std::int32_t* __restrict__ row_index,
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

    const std::int32_t src_row_id = (r_in_g < group_rows[g_idx])
        ? (row_index != nullptr ? row_index[row] : static_cast<std::int32_t>(row))
        : -1;
    if (src_row_id < 0) {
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

    const bf16_t* src_row = src_buf + static_cast<std::size_t>(src_row_id) * k;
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
                if constexpr (kApplyClampedRelu2) {
                    v = bf16_to_f32_moe(f32_to_bf16_moe(clamped_sqrelu_dev(raw, clamp_scale, inv_clamp_scale)));
                } else {
                    v = raw;
                }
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

__device__ __forceinline__ float fp16_bits_to_f32_moe(std::uint16_t bits) {
    fp16_t h{};
    *reinterpret_cast<std::uint16_t*>(&h) = bits;
    return static_cast<float>(h.value);
}

__device__ __forceinline__ std::int32_t moe_sudot4(
    std::int32_t a, std::int32_t b, std::int32_t c) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

template <std::uint32_t RateX2>
__device__ __forceinline__ void moe_decode_exl3_tile(
    const std::uint32_t* tile,
    std::uint32_t lane,
    std::uint32_t off,
    std::uint32_t i0,
    std::uint32_t i1,
    std::uint32_t i2,
    std::uint32_t rate_x2,
    std::int32_t& out0,
    std::int32_t& out1) {
    using namespace ::shelf::kernel::exl3_detail::mul24;
    if constexpr (RateX2 == 8u) {
        const auto b = fast_decode_tile_rate8<true>(tile[lane], lane);
        out0 = b[0];
        out1 = b[1];
    } else if constexpr (RateX2 == 6u) {
        const std::uint32_t w0 = tile[i0];
        const std::uint32_t w1 = tile[i1];
        const std::uint64_t u64 = ((static_cast<std::uint64_t>(w0) << 32u) | w1) << off;
        std::uint32_t packed0 = 0u;
        std::uint32_t packed1 = 0u;
        #pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t st = static_cast<std::uint32_t>((u64 >> (48u - 3u * i)) & 0xFFFFu);
            const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
            packed0 |= (b3 >> 2u) << (i * 8u);
        }
        #pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t st = static_cast<std::uint32_t>((u64 >> (36u - 3u * i)) & 0xFFFFu);
            const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
            packed1 |= (b3 >> 2u) << (i * 8u);
        }
        out0 = static_cast<std::int32_t>(packed0 ^ 0x80808080u);
        out1 = static_cast<std::int32_t>(packed1 ^ 0x80808080u);
    } else if constexpr (RateX2 == 7u) {
        const std::uint32_t w0 = tile[i0];
        const std::uint32_t w1 = tile[i1];
        std::uint32_t ua = 0u;
        std::uint32_t ub = 0u;
        prepare_half_windows<7u>(w0, w1, 0u, off, lane, ua, ub);
        std::uint32_t packed0 = 0u;
        std::uint32_t packed1 = 0u;
        #pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t st = trellis_state_half7(ua, ub, i);
            const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
            packed0 |= (b3 >> 2u) << (i * 8u);
        }
        #pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t st = trellis_state_half7(ua, ub, i + 4u);
            const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
            packed1 |= (b3 >> 2u) << (i * 8u);
        }
        out0 = static_cast<std::int32_t>(packed0 ^ 0x80808080u);
        out1 = static_cast<std::int32_t>(packed1 ^ 0x80808080u);
    } else {
        const std::uint32_t w0 = tile[i0];
        const std::uint32_t w1 = tile[i1];
        const std::uint32_t w2 = load_w2_dynamic(tile, i2, off, rate_x2);
        const std::uint64_t u01 = prepare_dynamic_u01(w0, w1, w2, off);
        std::uint32_t packed0 = 0u;
        std::uint32_t packed1 = 0u;
        #pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t st = trellis_state_dynamic64(u01, w2, off, rate_x2, i);
            const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
            packed0 |= (b3 >> 2u) << (i * 8u);
        }
        #pragma unroll
        for (std::uint32_t i = 0u; i < 4u; ++i) {
            const std::uint32_t st = trellis_state_dynamic64(u01, w2, off, rate_x2, i + 4u);
            const std::uint32_t b3 = __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false);
            packed1 |= (b3 >> 2u) << (i * 8u);
        }
        out0 = static_cast<std::int32_t>(packed0 ^ 0x80808080u);
        out1 = static_cast<std::int32_t>(packed1 ^ 0x80808080u);
    }
}

template <std::uint32_t RateX2>
__global__ void __launch_bounds__(256) mistral5_moe_exl3_w1_sqrelu_rotq_kernel(
    const std::uint8_t* __restrict__ w1_trellis_bytes,
    const std::uint8_t* __restrict__ w1_suh_bytes,
    const std::uint8_t* __restrict__ w1_svh_bytes,
    const ::shelf::quantization::exl3::RateBlock* __restrict__ w1_expert_rates,
    std::uint64_t w1_trellis_stride,
    std::uint64_t w1_suh_stride,
    std::uint64_t w1_svh_stride,
    const std::uint8_t* __restrict__ w2_suh_bytes,
    std::uint64_t w2_suh_stride,
    const bf16_t* __restrict__ latent_in,
    const std::int32_t* __restrict__ topk_ids,
    std::int8_t* __restrict__ w2_codes_out,
    float* __restrict__ w2_scales_out,
    std::uint32_t num_experts,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t local_expert_hidden,
    float clamp_scale,
    float inv_clamp_scale) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    __shared__ std::int8_t s_codes[4096];
    __shared__ float s_scales[32];
    __shared__ float s_y[128];

    const std::uint32_t nb = blockIdx.x;
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t row = blockIdx.z;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::int32_t exp_i = topk_ids[static_cast<std::size_t>(row) * topk + slot];
    if (exp_i < 0 || static_cast<std::uint32_t>(exp_i) >= num_experts) return;
    const std::uint32_t expert = static_cast<std::uint32_t>(exp_i);

    const std::uint32_t groups = latent_dim >> 7u;
    const bf16_t* x_row = latent_in + static_cast<std::size_t>(row) * latent_dim;
    const std::uint16_t* suh1 =
        reinterpret_cast<const std::uint16_t*>(w1_suh_bytes + static_cast<std::uint64_t>(expert) * w1_suh_stride);

    for (std::uint32_t g = wave; g < groups; g += 8u) {
        const std::uint32_t c = g * 128u + lane * 4u;
        float v0 = bf16_to_f32_moe(x_row[c + 0u]) * fp16_bits_to_f32_moe(suh1[c + 0u]);
        float v1 = bf16_to_f32_moe(x_row[c + 1u]) * fp16_bits_to_f32_moe(suh1[c + 1u]);
        float v2 = bf16_to_f32_moe(x_row[c + 2u]) * fp16_bits_to_f32_moe(suh1[c + 2u]);
        float v3 = bf16_to_f32_moe(x_row[c + 3u]) * fp16_bits_to_f32_moe(suh1[c + 3u]);
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        peak = wave32_max_moe(peak);
        const float sc = peak / 127.0f;
        std::uint32_t packed = 0u;
        if (sc > 0.0f) {
            const std::int8_t q0 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v0 / sc), -128.0f), 127.0f)));
            const std::int8_t q1 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v1 / sc), -128.0f), 127.0f)));
            const std::int8_t q2 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v2 / sc), -128.0f), 127.0f)));
            const std::int8_t q3 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v3 / sc), -128.0f), 127.0f)));
            packed = (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8u) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16u) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24u);
        }
        *reinterpret_cast<std::uint32_t*>(s_codes + c) = packed;
        if (lane == 0u) s_scales[g] = sc;
    }
    __syncthreads();

    const std::uint32_t rate_x2 = RateX2 != 0u ? RateX2 : w1_expert_rates[expert].rate_x2;
    const std::uint32_t* trellis_e = RateX2 != 0u
        ? reinterpret_cast<const std::uint32_t*>(
              w1_trellis_bytes + static_cast<std::uint64_t>(expert) * w1_trellis_stride)
        : (reinterpret_cast<const std::uint32_t*>(w1_trellis_bytes) +
           w1_expert_rates[expert].word_offset);

    const std::uint32_t kWords = 4u * rate_x2;
    const std::uint32_t kBits = 128u * rate_x2;
    const std::uint32_t nt_total = local_expert_hidden >> 4u;
    const std::uint32_t kt_stride = nt_total * kWords;
    const std::uint32_t nt = nb * 8u + wave;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;

    const std::uint32_t base_bit = (lane * 4u * rate_x2 + (rate_x2 >> 1u) + kBits - 16u) % kBits;
    const std::uint32_t off = base_bit & 31u;
    const std::uint32_t i0 = base_bit >> 5u;
    const std::uint32_t i1 = (i0 + 1u) % kWords;
    const std::uint32_t i2 = (i0 + 2u) % kWords;

    const std::uint32_t* tile_base = trellis_e + static_cast<std::size_t>(nt) * kWords;
    float accf = 0.0f;
    for (std::uint32_t g = 0u; g < groups; ++g) {
        std::int32_t acc = 0;
        const std::int8_t* x_grp = s_codes + g * 128u + half * 8u;
        const std::uint32_t* kt_ptr = tile_base + static_cast<std::size_t>(g * 8u) * kt_stride;
        #pragma unroll
        for (std::uint32_t s = 0u; s < 8u; ++s) {
            std::int32_t b0 = 0;
            std::int32_t b1 = 0;
            moe_decode_exl3_tile<RateX2>(
                kt_ptr + static_cast<std::size_t>(s) * kt_stride,
                lane, off, i0, i1, i2, rate_x2, b0, b1);
            const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 0u);
            const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 4u);
            acc = moe_sudot4(x0, b0, acc);
            acc = moe_sudot4(x1, b1, acc);
        }
        accf += static_cast<float>(acc) * s_scales[g];
    }
    accf += __shfl_xor(accf, 16, 32);
    if (half == 0u) {
        s_y[wave * 16u + col] = accf * ::shelf::quantization::exl3::kExl3Int8GridStep;
    }
    __syncthreads();

    if (wave == 0u) {
        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        float v0 = s_y[d + 0u];
        float v1 = s_y[d + 1u];
        float v2 = s_y[d + 2u];
        float v3 = s_y[d + 3u];
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);

        const std::uint16_t* svh1 = reinterpret_cast<const std::uint16_t*>(
            w1_svh_bytes + static_cast<std::uint64_t>(expert) * w1_svh_stride) + n_off;
        const std::uint16_t* suh2 = reinterpret_cast<const std::uint16_t*>(
            w2_suh_bytes + static_cast<std::uint64_t>(expert) * w2_suh_stride) + n_off;

        auto act_prep = [&](float v, std::uint16_t sv, std::uint16_t su) -> float {
            const float y = bf16_to_f32_moe(f32_to_bf16_moe(v * kInvSqrt128 * fp16_bits_to_f32_moe(sv)));
            const float a = bf16_to_f32_moe(f32_to_bf16_moe(clamped_sqrelu_dev(y, clamp_scale, inv_clamp_scale)));
            return a * fp16_bits_to_f32_moe(su);
        };
        v0 = act_prep(v0, svh1[0], suh2[0]);
        v1 = act_prep(v1, svh1[1], suh2[1]);
        v2 = act_prep(v2, svh1[2], suh2[2]);
        v3 = act_prep(v3, svh1[3], suh2[3]);

        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        peak = wave32_max_moe(peak);
        const float sc = peak / 127.0f;
        std::uint32_t packed = 0u;
        if (sc > 0.0f) {
            const std::int8_t q0 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v0 / sc), -128.0f), 127.0f)));
            const std::int8_t q1 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v1 / sc), -128.0f), 127.0f)));
            const std::int8_t q2 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v2 / sc), -128.0f), 127.0f)));
            const std::int8_t q3 = static_cast<std::int8_t>(static_cast<std::int32_t>(fminf(fmaxf(rintf(v3 / sc), -128.0f), 127.0f)));
            packed = (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q0))) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q1)) << 8u) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q2)) << 16u) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(q3)) << 24u);
        }
        const std::size_t assign = static_cast<std::size_t>(row) * topk + slot;
        *reinterpret_cast<std::uint32_t*>(
            w2_codes_out + assign * local_expert_hidden + n_off) = packed;
        if (lane == 0u) {
            w2_scales_out[assign * (local_expert_hidden >> 7u) + nb] = sc;
        }
    }
}

template <std::uint32_t RateX2>
__global__ void __launch_bounds__(256) mistral5_moe_exl3_w2_kernel(
    const std::uint8_t* __restrict__ w2_trellis_bytes,
    const std::uint8_t* __restrict__ w2_svh_bytes,
    const ::shelf::quantization::exl3::RateBlock* __restrict__ w2_expert_rates,
    std::uint64_t w2_trellis_stride,
    std::uint64_t w2_svh_stride,
    const std::int8_t* __restrict__ w2_codes_in,
    const float* __restrict__ w2_scales_in,
    const std::int32_t* __restrict__ topk_ids,
    bf16_t* __restrict__ moe_w2_compact,
    std::uint32_t num_experts,
    std::uint32_t topk,
    std::uint32_t local_expert_hidden,
    std::uint32_t latent_dim) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    __shared__ std::int8_t s_codes[4096];
    __shared__ float s_scales[32];
    __shared__ float s_y[128];

    const std::uint32_t nb = blockIdx.x;
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t row = blockIdx.z;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::size_t assign = static_cast<std::size_t>(row) * topk + slot;
    const std::int32_t exp_i = topk_ids[assign];
    if (exp_i < 0 || static_cast<std::uint32_t>(exp_i) >= num_experts) return;
    const std::uint32_t expert = static_cast<std::uint32_t>(exp_i);

    const std::uint32_t groups = local_expert_hidden >> 7u;
    const std::uint32_t code_words = local_expert_hidden >> 2u;
    const std::uint32_t* src_words =
        reinterpret_cast<const std::uint32_t*>(w2_codes_in + assign * local_expert_hidden);
    for (std::uint32_t i = tid; i < code_words; i += 256u) {
        reinterpret_cast<std::uint32_t*>(s_codes)[i] = src_words[i];
    }
    if (tid < groups) {
        s_scales[tid] = w2_scales_in[assign * groups + tid];
    }
    __syncthreads();

    const std::uint32_t rate_x2 = RateX2 != 0u ? RateX2 : w2_expert_rates[expert].rate_x2;
    const std::uint32_t* trellis_e = RateX2 != 0u
        ? reinterpret_cast<const std::uint32_t*>(
              w2_trellis_bytes + static_cast<std::uint64_t>(expert) * w2_trellis_stride)
        : (reinterpret_cast<const std::uint32_t*>(w2_trellis_bytes) +
           w2_expert_rates[expert].word_offset);

    const std::uint32_t kWords = 4u * rate_x2;
    const std::uint32_t kBits = 128u * rate_x2;
    const std::uint32_t nt_total = latent_dim >> 4u;
    const std::uint32_t kt_stride = nt_total * kWords;
    const std::uint32_t nt = nb * 8u + wave;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;

    const std::uint32_t base_bit = (lane * 4u * rate_x2 + (rate_x2 >> 1u) + kBits - 16u) % kBits;
    const std::uint32_t off = base_bit & 31u;
    const std::uint32_t i0 = base_bit >> 5u;
    const std::uint32_t i1 = (i0 + 1u) % kWords;
    const std::uint32_t i2 = (i0 + 2u) % kWords;

    const std::uint32_t* tile_base = trellis_e + static_cast<std::size_t>(nt) * kWords;
    float accf = 0.0f;
    for (std::uint32_t g = 0u; g < groups; ++g) {
        std::int32_t acc = 0;
        const std::int8_t* x_grp = s_codes + g * 128u + half * 8u;
        const std::uint32_t* kt_ptr = tile_base + static_cast<std::size_t>(g * 8u) * kt_stride;
        #pragma unroll
        for (std::uint32_t s = 0u; s < 8u; ++s) {
            std::int32_t b0 = 0;
            std::int32_t b1 = 0;
            moe_decode_exl3_tile<RateX2>(
                kt_ptr + static_cast<std::size_t>(s) * kt_stride,
                lane, off, i0, i1, i2, rate_x2, b0, b1);
            const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 0u);
            const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 4u);
            acc = moe_sudot4(x0, b0, acc);
            acc = moe_sudot4(x1, b1, acc);
        }
        accf += static_cast<float>(acc) * s_scales[g];
    }
    accf += __shfl_xor(accf, 16, 32);
    if (half == 0u) {
        s_y[wave * 16u + col] = accf * ::shelf::quantization::exl3::kExl3Int8GridStep;
    }
    __syncthreads();

    if (wave == 0u) {
        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        float v0 = s_y[d + 0u];
        float v1 = s_y[d + 1u];
        float v2 = s_y[d + 2u];
        float v3 = s_y[d + 3u];
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);

        const std::uint16_t* svh2 = reinterpret_cast<const std::uint16_t*>(
            w2_svh_bytes + static_cast<std::uint64_t>(expert) * w2_svh_stride) + n_off;
        bf16_t* dst = moe_w2_compact + assign * latent_dim + n_off;
        dst[0] = f32_to_bf16_moe(v0 * kInvSqrt128 * fp16_bits_to_f32_moe(svh2[0]));
        dst[1] = f32_to_bf16_moe(v1 * kInvSqrt128 * fp16_bits_to_f32_moe(svh2[1]));
        dst[2] = f32_to_bf16_moe(v2 * kInvSqrt128 * fp16_bits_to_f32_moe(svh2[2]));
        dst[3] = f32_to_bf16_moe(v3 * kInvSqrt128 * fp16_bits_to_f32_moe(svh2[3]));
    }
}

template <bool kApplySqRelu, bool kInputPerSlot>
__global__ void __launch_bounds__(128) mistral5_moe_mxfp4_mk_gemv_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint64_t codes_batch_stride,
    std::uint64_t scales_batch_stride,
    std::uint32_t scale_row_stride,
    const bf16_t* __restrict__ input,
    const std::int32_t* __restrict__ topk_ids,
    bf16_t* __restrict__ output,
    std::uint32_t num_experts,
    std::uint32_t topk,
    std::uint32_t in_features,
    std::uint32_t padded_k,
    std::uint32_t out_features,
    float clamp_scale,
    float inv_clamp_scale) {
    extern __shared__ float s_x[];
    __shared__ float s_lut[16];
    const std::uint32_t tid = threadIdx.x;
    if (tid < 16u) {
        s_lut[tid] = e2m1_decode_dev(static_cast<std::uint8_t>(tid));
    }

    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t row = blockIdx.z;
    const std::size_t assign = static_cast<std::size_t>(row) * topk + slot;
    const std::int32_t exp_i = topk_ids[assign];
    if (exp_i < 0 || static_cast<std::uint32_t>(exp_i) >= num_experts) return;
    const std::uint32_t expert = static_cast<std::uint32_t>(exp_i);

    const bf16_t* x_row = input + (kInputPerSlot ? assign : static_cast<std::size_t>(row)) * in_features;
    for (std::uint32_t k = tid; k < padded_k; k += 128u) {
        s_x[k] = k < in_features ? bf16_to_f32_moe(x_row[k]) : 0.0f;
    }
    __syncthreads();

    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t n_tile = blockIdx.x * 4u + wave;
    const std::uint32_t ol = lane >> 1u;
    const std::uint32_t h = lane & 1u;
    const std::uint32_t n = n_tile * 16u + ol;
    const bool valid = n < out_features;

    const std::uint32_t k_blocks = padded_k >> 5u;
    const std::uint8_t* e_codes = codes + static_cast<std::uint64_t>(expert) * codes_batch_stride;
    const std::uint8_t* e_scales = scales + static_cast<std::uint64_t>(expert) * scales_batch_stride;

    float acc = 0.0f;
    if (valid) {
        const std::uint8_t* ws_row = e_scales + static_cast<std::size_t>(n) * scale_row_stride;
        const std::uint8_t* w_base =
            e_codes + (static_cast<std::size_t>(n_tile) * k_blocks) * 256u + ol * 16u + h * 8u;
        for (std::uint32_t kb = 0u; kb < k_blocks; ++kb) {
            const uint2 p = *reinterpret_cast<const uint2*>(w_base + static_cast<std::size_t>(kb) * 256u);
            const float sc = e8m0_decode_dev(ws_row[kb]);
            const float* x_lo = s_x + kb * 32u + h * 8u;
            const float* x_hi = x_lo + 16u;
            float sub = 0.0f;
            std::uint32_t w0 = p.x;
            std::uint32_t w1 = p.y;
            #pragma unroll
            for (std::uint32_t b = 0u; b < 4u; ++b) {
                const std::uint32_t byte0 = (w0 >> (b * 8u)) & 0xffu;
                sub = fmaf(s_lut[byte0 & 0xfu], x_lo[b], sub);
                sub = fmaf(s_lut[byte0 >> 4u], x_hi[b], sub);
                const std::uint32_t byte1 = (w1 >> (b * 8u)) & 0xffu;
                sub = fmaf(s_lut[byte1 & 0xfu], x_lo[b + 4u], sub);
                sub = fmaf(s_lut[byte1 >> 4u], x_hi[b + 4u], sub);
            }
            acc = fmaf(sub, sc, acc);
        }
    }
    acc += __shfl_xor(acc, 1, 32);
    if (h == 0u && valid) {
        float val = acc;
        if constexpr (kApplySqRelu) {
            const float y = bf16_to_f32_moe(f32_to_bf16_moe(val));
            val = clamped_sqrelu_dev(y, clamp_scale, inv_clamp_scale);
        }
        output[assign * out_features + n] = f32_to_bf16_moe(val);
    }
}

__global__ void __launch_bounds__(256) mistral5_moe_weighted_combine_compact_kernel(
    const bf16_t* __restrict__ moe_w2_compact,
    const float* __restrict__ topk_weights,
    bf16_t* __restrict__ latent_acc,
    std::uint32_t topk,
    std::uint32_t latent_dim) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= latent_dim) return;
    const float* w_row = topk_weights + static_cast<std::size_t>(row) * topk;
    const std::size_t slot_base = static_cast<std::size_t>(row) * topk;
    float acc = 0.0f;
    for (std::uint32_t k = 0u; k < topk; ++k) {
        acc += w_row[k] * bf16_to_f32_moe(moe_w2_compact[(slot_base + k) * latent_dim + d]);
    }
    latent_acc[static_cast<std::size_t>(row) * latent_dim + d] = f32_to_bf16_moe(acc);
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

static bool uses_mxfp4_w4a8(const Mxfp4DeviceExpertPlane& w) noexcept {
    return w.padded_k >= 128u && w.padded_k % 128u == 0u &&
           w.out_features >= 16u && w.out_features % 16u == 0u;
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
    const std::uint32_t group_cap = moe_max_group_capacity(rows, topk, w1.num_experts);
    if (rows > ws.max_batch_rows || group_cap > ws.moe_group_capacity || group_cap > 65535u ||
        w1.num_experts != w2.num_experts || w1.num_experts > 1024u || topk > w1.num_experts || topk > 256u ||
        w1.out_features != local_expert_hidden || w2.out_features != latent_dim) {
        return hipErrorInvalidValue;
    }

    hipLaunchKernelGGL(
        mistral5_moe_build_groups_parallel_kernel, dim3(1u), dim3(256u), 0u, stream,
        topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
        ws.moe_expert_group_begin, ws.moe_w1_row_index, ws.moe_token_slot_row,
        rows, topk, w1.num_experts);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const bool use_wmma_w1 = uses_mxfp4_w4a8(w1);
    const bool use_wmma_w2 = uses_mxfp4_w4a8(w2);
    const bool use_prefill_mxfp4 = (rows >= 32u) && (ws.moe_expert_group_begin != nullptr);
    const float inv_clamp = 1.0f / clamp_scale;

    if (use_wmma_w1) {
        const std::uint32_t groups_w1 = (w1.padded_k + 127u) / 128u;
        const std::size_t smem_w1 =
            (static_cast<std::size_t>(groups_w1) * 32u + groups_w1 + 8u) * sizeof(std::uint32_t);
        hipLaunchKernelGGL(
            (mistral5_moe_mxfp4_rowref_grouped_kernel<false>),
            dim3(16u, group_cap, 1u), dim3(256u), smem_w1, stream,
            latent_in, ws.moe_w1_row_index, ws.moe_group_rows, ws.moe_group_count,
            ws.mxfp4_act_codes, ws.mxfp4_act_scales,
            latent_dim, w1.padded_k,
            ws.mxfp4_w1_code_stride, ws.mxfp4_w1_scale_stride,
            clamp_scale, inv_clamp);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        if (use_prefill_mxfp4) {
            const dim3 grid1((w1.out_features + 127u) / 128u, group_cap, 1u);
            if (w1.row_ref_exact && w1.row_ref != nullptr) {
                hipLaunchKernelGGL(
                    (mistral5_moe_mxfp4_w4a8_grouped_prefill_kernel<true>),
                    grid1, dim3(256u), 0u, stream,
                    w1.codes, w1.scales, w1.row_ref,
                    ws.mxfp4_act_codes, ws.mxfp4_act_scales, ws.moe_w1_out,
                    w1.out_features, w1.padded_k,
                    w1.codes_batch_stride_bytes, w1.scales_batch_stride_bytes,
                    w1.weight_rows, w1.scale_row_stride_bytes,
                    ws.mxfp4_w1_code_stride, ws.mxfp4_w1_scale_stride, local_expert_hidden,
                    ws.moe_group_expert, ws.moe_group_rows, ws.moe_expert_group_begin, ws.moe_group_count);
            } else {
                hipLaunchKernelGGL(
                    (mistral5_moe_mxfp4_w4a8_grouped_prefill_kernel<false>),
                    grid1, dim3(256u), 0u, stream,
                    w1.codes, w1.scales, nullptr,
                    ws.mxfp4_act_codes, ws.mxfp4_act_scales, ws.moe_w1_out,
                    w1.out_features, w1.padded_k,
                    w1.codes_batch_stride_bytes, w1.scales_batch_stride_bytes,
                    w1.weight_rows, w1.scale_row_stride_bytes,
                    ws.mxfp4_w1_code_stride, ws.mxfp4_w1_scale_stride, local_expert_hidden,
                    ws.moe_group_expert, ws.moe_group_rows, ws.moe_expert_group_begin, ws.moe_group_count);
            }
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        } else {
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
        }
    } else {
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
        const std::uint32_t groups = (w2.padded_k + 127u) / 128u;
        const std::size_t smem_bytes =
            (static_cast<std::size_t>(groups) * 32u + groups + 8u) * sizeof(std::uint32_t);
        const dim3 qgrid(16u, group_cap, 1u);
        hipLaunchKernelGGL(
            (mistral5_moe_mxfp4_rowref_grouped_kernel<true>), qgrid, dim3(256u), smem_bytes, stream,
            ws.moe_w1_out, nullptr, ws.moe_group_rows, ws.moe_group_count,
            ws.mxfp4_act_codes, ws.mxfp4_act_scales,
            local_expert_hidden, w2.padded_k,
            ws.mxfp4_w2_code_stride, ws.mxfp4_w2_scale_stride,
            clamp_scale, inv_clamp);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        if (use_prefill_mxfp4) {
            const dim3 grid2((w2.out_features + 127u) / 128u, group_cap, 1u);
            if (w2.row_ref_exact && w2.row_ref != nullptr) {
                hipLaunchKernelGGL(
                    (mistral5_moe_mxfp4_w4a8_grouped_prefill_kernel<true>),
                    grid2, dim3(256u), 0u, stream,
                    w2.codes, w2.scales, w2.row_ref,
                    ws.mxfp4_act_codes, ws.mxfp4_act_scales, ws.moe_w2_out,
                    w2.out_features, w2.padded_k,
                    w2.codes_batch_stride_bytes, w2.scales_batch_stride_bytes,
                    w2.weight_rows, w2.scale_row_stride_bytes,
                    ws.mxfp4_w2_code_stride, ws.mxfp4_w2_scale_stride, latent_dim,
                    ws.moe_group_expert, ws.moe_group_rows, ws.moe_expert_group_begin, ws.moe_group_count);
            } else {
                hipLaunchKernelGGL(
                    (mistral5_moe_mxfp4_w4a8_grouped_prefill_kernel<false>),
                    grid2, dim3(256u), 0u, stream,
                    w2.codes, w2.scales, nullptr,
                    ws.mxfp4_act_codes, ws.mxfp4_act_scales, ws.moe_w2_out,
                    w2.out_features, w2.padded_k,
                    w2.codes_batch_stride_bytes, w2.scales_batch_stride_bytes,
                    w2.weight_rows, w2.scale_row_stride_bytes,
                    ws.mxfp4_w2_code_stride, ws.mxfp4_w2_scale_stride, latent_dim,
                    ws.moe_group_expert, ws.moe_group_rows, ws.moe_expert_group_begin, ws.moe_group_count);
            }
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        } else {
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
        }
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
    const std::uint32_t group_cap = moe_max_group_capacity(rows, topk, w1.num_experts);
    if (rows > ws.max_batch_rows || group_cap > ws.moe_group_capacity || group_cap > 65535u ||
        w1.num_experts != w2.num_experts || w1.num_experts > 1024u || topk > w1.num_experts || topk > 256u ||
        w1.out_features != local_expert_hidden || w1.in_features != latent_dim ||
        w2.out_features != latent_dim || w2.in_features != local_expert_hidden) {
        return hipErrorInvalidValue;
    }
    if (w1.padded_out != local_expert_hidden || w1.padded_in != latent_dim ||
        w2.padded_out != latent_dim || w2.padded_in != local_expert_hidden) {
        return hipErrorNotSupported;
    }
    const std::uint32_t row_capacity = group_cap * 16u;

    hipLaunchKernelGGL(
        mistral5_moe_build_groups_parallel_kernel, dim3(1u), dim3(256u), 0u, stream,
        topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
        ws.moe_expert_group_begin, ws.moe_w1_row_index, ws.moe_token_slot_row,
        rows, topk, w1.num_experts);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const bool use_prerot =
        (rows >= 32u) &&
        ws.exl3_moe_act_codes != nullptr &&
        ws.exl3_moe_act_scales != nullptr &&
        ws.moe_expert_group_begin != nullptr &&
        w1.padded_in <= ws.exl3_moe_max_k &&
        w2.padded_in <= ws.exl3_moe_max_k &&
        ((reinterpret_cast<std::uintptr_t>(ws.exl3_moe_act_codes) & 15u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w1.svh) | w1.svh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w2.svh) | w2.svh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w2.suh) | w2.suh_batch_stride_bytes) & 7u) == 0u);
    const std::uint32_t avg_rows = std::max<std::uint32_t>(
        16u, (rows * topk) / std::max<std::uint32_t>(1u, w1.num_experts));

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
    if (use_prerot) {
        err = kernel::launch_exl3_grouped_activate(
            latent_in, w1.suh, ws.exl3_moe_act_codes, ws.exl3_moe_act_scales,
            ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count, nullptr,
            ws.moe_w1_row_index, row_capacity, w1.padded_in, latent_dim,
            w1.suh_batch_stride_bytes, stream);
        if (err != hipSuccess) return err;
        args1.pre_rotated_codes = ws.exl3_moe_act_codes;
        args1.pre_rotated_scales = ws.exl3_moe_act_scales;
        args1.expert_group_begin = ws.moe_expert_group_begin;
        args1.avg_expert_rows = avg_rows;
    }
    err = kernel::launch_gemm_exl3_int8_grouped(args1, stream);
    if (err != hipSuccess) return err;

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
    if (use_prerot) {
        hipLaunchKernelGGL(
            mistral5_moe_clamped_relu2_exl3_activate_kernel,
            dim3(16u, group_cap, 1u), dim3(256u), 0u, stream,
            ws.moe_w1_out, w2.suh, ws.exl3_moe_act_codes, ws.exl3_moe_act_scales,
            ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            w2.padded_in, w2.suh_batch_stride_bytes, clamp_scale, 1.0f / clamp_scale);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
        args2.pre_rotated_codes = ws.exl3_moe_act_codes;
        args2.pre_rotated_scales = ws.exl3_moe_act_scales;
        args2.expert_group_begin = ws.moe_expert_group_begin;
        args2.avg_expert_rows = avg_rows;
    } else {
        const dim3 agrid((local_expert_hidden + 255u) / 256u, group_cap, 1u);
        hipLaunchKernelGGL(
            mistral5_moe_clamped_relu2_active_groups_kernel, agrid, dim3(256u), 0u, stream,
            ws.moe_w1_out, ws.moe_group_rows, ws.moe_group_count,
            local_expert_hidden, clamp_scale, 1.0f / clamp_scale);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    err = kernel::launch_gemm_exl3_int8_grouped(args2, stream);
    if (err != hipSuccess) return err;

    const dim3 cgrid((latent_dim + 255u) / 256u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_moe_weighted_combine_kernel, cgrid, dim3(256u), 0u, stream,
        ws.moe_w2_out, ws.moe_token_slot_row, topk_weights, latent_acc, topk, latent_dim);
    return hipGetLastError();
}

hipError_t launch_moe_routed_exl3_mk_forward(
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
    bool skip_combine,
    hipStream_t stream) {
    if (rows == 0u || topk == 0u) return hipSuccess;
    const std::size_t assign_total = static_cast<std::size_t>(rows) * topk;
    const std::size_t max_compact_rows = static_cast<std::size_t>(ws.moe_group_capacity) * 16u;
    if (rows > 4u || latent_dim > 4096u || local_expert_hidden > 4096u ||
        (latent_dim % 128u) != 0u || (local_expert_hidden % 128u) != 0u ||
        rows > ws.max_batch_rows || assign_total > max_compact_rows ||
        w1.num_experts != w2.num_experts || topk > w1.num_experts || topk > 256u ||
        w1.out_features != local_expert_hidden || w1.in_features != latent_dim ||
        w2.out_features != latent_dim || w2.in_features != local_expert_hidden ||
        w1.padded_out != local_expert_hidden || w1.padded_in != latent_dim ||
        w2.padded_out != latent_dim || w2.padded_in != local_expert_hidden) {
        return hipErrorNotSupported;
    }

    const std::size_t codes_bytes = (assign_total * local_expert_hidden + 255u) & ~std::size_t{255u};
    const std::size_t scales_bytes = assign_total * (local_expert_hidden >> 7u) * sizeof(float);
    const std::size_t w1_out_bytes = max_compact_rows * local_expert_hidden * sizeof(bf16_t);
    if (codes_bytes + scales_bytes > w1_out_bytes) {
        return hipErrorNotSupported;
    }
    std::int8_t* w2_codes = reinterpret_cast<std::int8_t*>(ws.moe_w1_out);
    float* w2_scales = reinterpret_cast<float*>(reinterpret_cast<std::uint8_t*>(ws.moe_w1_out) + codes_bytes);

    const std::uint32_t r1 = w1.expert_rates != nullptr ? 0u : (2u * w1.ka + (w1.half ? 1u : 0u));
    const std::uint32_t r2 = w2.expert_rates != nullptr ? 0u : (2u * w2.ka + (w2.half ? 1u : 0u));
    const float inv_clamp = 1.0f / clamp_scale;

    const dim3 g1(local_expert_hidden >> 7u, topk, rows);
    auto launch_w1 = [&](auto rate_tag) -> hipError_t {
        constexpr std::uint32_t kRate = decltype(rate_tag)::value;
        hipLaunchKernelGGL(
            (mistral5_moe_exl3_w1_sqrelu_rotq_kernel<kRate>),
            g1, dim3(256u), 0u, stream,
            reinterpret_cast<const std::uint8_t*>(w1.trellis),
            reinterpret_cast<const std::uint8_t*>(w1.suh),
            reinterpret_cast<const std::uint8_t*>(w1.svh),
            w1.expert_rates,
            w1.trellis_batch_stride_bytes,
            w1.suh_batch_stride_bytes,
            w1.svh_batch_stride_bytes,
            reinterpret_cast<const std::uint8_t*>(w2.suh),
            w2.suh_batch_stride_bytes,
            latent_in, topk_ids, w2_codes, w2_scales,
            w1.num_experts, topk, latent_dim, local_expert_hidden,
            clamp_scale, inv_clamp);
        return hipGetLastError();
    };
    hipError_t err = hipSuccess;
    if (r1 == 6u) err = launch_w1(std::integral_constant<std::uint32_t, 6u>{});
    else if (r1 == 7u) err = launch_w1(std::integral_constant<std::uint32_t, 7u>{});
    else if (r1 == 8u) err = launch_w1(std::integral_constant<std::uint32_t, 8u>{});
    else err = launch_w1(std::integral_constant<std::uint32_t, 0u>{});
    if (err != hipSuccess) return err;

    const dim3 g2(latent_dim >> 7u, topk, rows);
    auto launch_w2 = [&](auto rate_tag) -> hipError_t {
        constexpr std::uint32_t kRate = decltype(rate_tag)::value;
        hipLaunchKernelGGL(
            (mistral5_moe_exl3_w2_kernel<kRate>),
            g2, dim3(256u), 0u, stream,
            reinterpret_cast<const std::uint8_t*>(w2.trellis),
            reinterpret_cast<const std::uint8_t*>(w2.svh),
            w2.expert_rates,
            w2.trellis_batch_stride_bytes,
            w2.svh_batch_stride_bytes,
            w2_codes, w2_scales, topk_ids, ws.moe_w2_out,
            w2.num_experts, topk, local_expert_hidden, latent_dim);
        return hipGetLastError();
    };
    if (r2 == 7u) err = launch_w2(std::integral_constant<std::uint32_t, 7u>{});
    else if (r2 == 6u) err = launch_w2(std::integral_constant<std::uint32_t, 6u>{});
    else if (r2 == 8u) err = launch_w2(std::integral_constant<std::uint32_t, 8u>{});
    else err = launch_w2(std::integral_constant<std::uint32_t, 0u>{});
    if (err != hipSuccess) return err;

    if (skip_combine) return hipSuccess;
    const dim3 cg((latent_dim + 255u) / 256u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_moe_weighted_combine_compact_kernel, cg, dim3(256u), 0u, stream,
        ws.moe_w2_out, topk_weights, latent_acc, topk, latent_dim);
    return hipGetLastError();
}

hipError_t launch_moe_routed_mxfp4_mk_forward(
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
    bool skip_combine,
    hipStream_t stream) {
    if (rows == 0u || topk == 0u) return hipSuccess;
    const std::size_t assign_total = static_cast<std::size_t>(rows) * topk;
    const std::size_t max_compact_rows = static_cast<std::size_t>(ws.moe_group_capacity) * 16u;
    // 直接 GEMV は活性値を FP8 に丸めない。複数行で W4A8 を使う層は
    // 単独生成でも同じ量子化を行い、検証行数の違いによる分岐を防ぐ。
    if (rows > 1u || uses_mxfp4_w4a8(w1) || uses_mxfp4_w4a8(w2) ||
        w1.padded_k > 4096u || w2.padded_k > 4096u ||
        (w1.padded_k % 32u) != 0u || (w2.padded_k % 32u) != 0u ||
        rows > ws.max_batch_rows || assign_total > max_compact_rows ||
        w1.num_experts != w2.num_experts || topk > w1.num_experts || topk > 256u ||
        w1.out_features != local_expert_hidden || w2.out_features != latent_dim) {
        return hipErrorNotSupported;
    }

    const float inv_clamp = 1.0f / clamp_scale;
    const dim3 g1((local_expert_hidden + 63u) / 64u, topk, rows);
    hipLaunchKernelGGL(
        (mistral5_moe_mxfp4_mk_gemv_kernel<true, false>),
        g1, dim3(128u), static_cast<std::size_t>(w1.padded_k) * sizeof(float), stream,
        w1.codes, w1.scales, w1.codes_batch_stride_bytes, w1.scales_batch_stride_bytes,
        w1.scale_row_stride_bytes, latent_in, topk_ids, ws.moe_w1_out,
        w1.num_experts, topk, latent_dim, w1.padded_k, local_expert_hidden,
        clamp_scale, inv_clamp);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const dim3 g2((latent_dim + 63u) / 64u, topk, rows);
    hipLaunchKernelGGL(
        (mistral5_moe_mxfp4_mk_gemv_kernel<false, true>),
        g2, dim3(128u), static_cast<std::size_t>(w2.padded_k) * sizeof(float), stream,
        w2.codes, w2.scales, w2.codes_batch_stride_bytes, w2.scales_batch_stride_bytes,
        w2.scale_row_stride_bytes, ws.moe_w1_out, topk_ids, ws.moe_w2_out,
        w2.num_experts, topk, local_expert_hidden, w2.padded_k, latent_dim,
        clamp_scale, inv_clamp);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    if (skip_combine) return hipSuccess;
    const dim3 cg((latent_dim + 255u) / 256u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_moe_weighted_combine_compact_kernel, cg, dim3(256u), 0u, stream,
        ws.moe_w2_out, topk_weights, latent_acc, topk, latent_dim);
    return hipGetLastError();
}

}
