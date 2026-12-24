#include <shelf/models/mistral5/kernels/moe.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>

#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_fast.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/unpack_half.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/models/mistral5/kernels/ops.h>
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
SHELF_M5_KERNEL_NS_BEGIN

using int32x2_t = int32_t __attribute__((ext_vector_type(2)));
using int32x8_t = int32_t __attribute__((ext_vector_type(8)));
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

__device__ __forceinline__ float moe_int8_scale(float peak) {
    const float scale = peak / 127.0f;
    const std::uint32_t bits = __float_as_uint(scale);
    return bits >= 0x00800000u && bits < 0x7f800000u ? scale : 0.0f;
}

__global__ void __launch_bounds__(32) mistral5_router_sigmoid_topk_wave32_kernel(
    const float* __restrict__ router_logits,
    const float* __restrict__ router_biases,
    std::int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    std::uint32_t num_experts,
    std::uint32_t topk,
    float routed_scale,
    std::uint32_t bias_on_logits) {
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    const float* logits_row = router_logits + static_cast<std::size_t>(row) * num_experts;
    const float neg_inf = -__int_as_float(0x7f800000);

    float keys[16];
    #pragma unroll
    for (std::uint32_t j = 0u; j < 16u; ++j) {
        const std::uint32_t e = j * 32u + lane;
        if (e < num_experts) {
            const float l = logits_row[e];
            const float b = router_biases != nullptr ? router_biases[e] : 0.0f;
            const float key = bias_on_logits != 0u ? (l + b) : (sigmoid_moe(l) + b);
            keys[j] = fmaxf(key, -3.402823466e+38f);
        } else {
            keys[j] = neg_inf;
        }
    }

    std::int32_t* out_ids = topk_ids + static_cast<std::size_t>(row) * topk;
    float* out_w = topk_weights + static_cast<std::size_t>(row) * topk;
    float wsum = 0.0f;
    float my_w = 0.0f;

    for (std::uint32_t k = 0u; k < topk; ++k) {
        float best_v = -3.402823466e+38f;
        std::int32_t best_id = 0x7fffffff;
        #pragma unroll
        for (std::uint32_t j = 0u; j < 16u; ++j) {
            const float kv = keys[j];
            const std::int32_t ei = static_cast<std::int32_t>(j * 32u + lane);
            if (kv > best_v || (kv == best_v && ei < best_id)) {
                best_v = kv;
                best_id = ei;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_id, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_id)) {
                best_v = ov;
                best_id = oi;
            }
        }
        const std::int32_t win_id = __shfl(best_id, 0, 32);
        float w = 0.0f;
        if (lane == 0u) {
            out_ids[k] = win_id;
            w = sigmoid_moe(logits_row[win_id]);
            wsum += w;
        }
        const float w_bcast = __shfl(w, 0, 32);
        if (lane == k) {
            my_w = w_bcast;
        }
        #pragma unroll
        for (std::uint32_t j = 0u; j < 16u; ++j) {
            if (static_cast<std::int32_t>(j * 32u + lane) == win_id) {
                keys[j] = neg_inf;
            }
        }
    }

    const float denom = __shfl(wsum > 0.0f ? wsum : 1.0f, 0, 32);
    const float scale = routed_scale / denom;
    if (lane < topk) {
        out_w[lane] = my_w * scale;
    }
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

__device__ __forceinline__ std::int32_t mistral5_map_expert_slot(
    std::uint32_t raw_e,
    std::uint32_t num_experts,
    std::uint32_t expert_offset,
    const std::int32_t* __restrict__ split_slots,
    const std::int32_t* __restrict__ slot_map,
    std::uint32_t select_cold) {
    if (slot_map != nullptr) {
        if (raw_e >= 1024u) return -1;
        const std::int32_t s = slot_map[raw_e];
        if (select_cold == 0u) {
            return (s >= 0 && static_cast<std::uint32_t>(s) < num_experts) ? s : -1;
        }
        if (s < 0 && (split_slots == nullptr || split_slots[raw_e] >= 0)) {
            const std::uint32_t ce = static_cast<std::uint32_t>(-1 - s);
            return (ce < num_experts) ? static_cast<std::int32_t>(ce) : -1;
        }
        return -1;
    }
    if (raw_e >= expert_offset && raw_e < expert_offset + num_experts &&
        (split_slots == nullptr || split_slots[raw_e] >= 0)) {
        return static_cast<std::int32_t>(raw_e - expert_offset);
    }
    return -1;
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
    std::uint32_t num_experts,
    std::uint32_t expert_offset = 0u,
    const std::int32_t* __restrict__ split_slots = nullptr,
    const std::int32_t* __restrict__ slot_map = nullptr,
    std::uint32_t select_cold = 0u) {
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
        const std::uint32_t raw_e = static_cast<std::uint32_t>(topk_ids[idx]);
        const std::int32_t e = mistral5_map_expert_slot(raw_e, num_experts, expert_offset, split_slots, slot_map, select_cold);
        if (e >= 0) {
            atomicAdd(&s_cnt[static_cast<std::uint32_t>(e)], 1u);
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
        const std::uint32_t raw_e = static_cast<std::uint32_t>(topk_ids[idx]);
        const std::int32_t le = mistral5_map_expert_slot(raw_e, num_experts, expert_offset, split_slots, slot_map, select_cold);
        if (le < 0) {
            token_slot_row[idx] = -1;
            continue;
        }
        const std::uint32_t e = static_cast<std::uint32_t>(le);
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
    constexpr std::uint32_t kMaxGroups = 2u;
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
        const float scale = moe_int8_scale(peak);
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
    std::uint32_t latent_dim,
    std::uint32_t accumulate = 0u) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= latent_dim) return;

    float acc = accumulate ? bf16_to_f32_moe(latent_acc[static_cast<std::size_t>(row) * latent_dim + d]) : 0.0f;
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
        const std::int32_t e = ::shelf::quantization::codec::device::e8m0_exponent_for_peak(peak);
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

[[maybe_unused]] __device__ __forceinline__ int32x8_t moe_wmma_iu8(
    int32x2_t a, int32x2_t b, int32x8_t c) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a;
    (void)b;
    return c;
#endif
}

__device__ __forceinline__ std::uint32_t moe_trellis_byte(std::uint32_t st) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_udot4(__umul24(st, 0xDCD12Du), 0x01010101u, 3u, false) >> 2u;
#else
    (void)st;
    return 0u;
#endif
}

__device__ __forceinline__ std::int32_t moe_pack_4bytes_xor80(
    std::uint32_t b0, std::uint32_t b1, std::uint32_t b2, std::uint32_t b3) {
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t p01 = __builtin_amdgcn_perm(b1, b0, 0x00000400u);
    const std::uint32_t p23 = __builtin_amdgcn_perm(b3, b2, 0x00000400u);
    return static_cast<std::int32_t>(__builtin_amdgcn_perm(p23, p01, 0x05040100u) ^ 0x80808080u);
#else
    return static_cast<std::int32_t>(
        ((b0 & 0xFFu) | ((b1 & 0xFFu) << 8u) | ((b2 & 0xFFu) << 16u) | ((b3 & 0xFFu) << 24u)) ^
        0x80808080u);
#endif
}

struct MoeTrellisRaw {
    std::uint32_t w0;
    std::uint32_t w1;
    std::uint32_t w2;
};

template <std::uint32_t RateX2>
__device__ __forceinline__ MoeTrellisRaw moe_load_exl3_raw(
    const std::uint32_t* tile,
    std::uint32_t lane,
    std::uint32_t off,
    std::uint32_t i0,
    std::uint32_t i1,
    std::uint32_t i2,
    std::uint32_t rate_x2) {
    using namespace ::shelf::kernel::exl3_detail::mul24;
    if constexpr (RateX2 == 8u) {
        (void)off; (void)i0; (void)i1; (void)i2; (void)rate_x2;
        return MoeTrellisRaw{tile[lane], 0u, 0u};
    } else if constexpr (RateX2 == 6u) {
        (void)off; (void)i0; (void)i1; (void)i2; (void)rate_x2;
        const std::uint32_t w = (lane < 24u) ? tile[lane] : 0u;
        return MoeTrellisRaw{w, 0u, 0u};
    } else if constexpr (RateX2 == 7u) {
        (void)off; (void)i0; (void)i1; (void)i2; (void)rate_x2;
        const std::uint32_t w = (lane < 28u) ? tile[lane] : 0u;
        return MoeTrellisRaw{w, 0u, 0u};
    } else {
        (void)lane;
        return MoeTrellisRaw{tile[i0], tile[i1], load_w2_dynamic(tile, i2, off, rate_x2)};
    }
}

template <std::uint32_t RateX2>
__device__ __forceinline__ int32x2_t moe_decode_exl3_from_raw(
    MoeTrellisRaw raw,
    std::uint32_t lane,
    std::uint32_t off,
    std::uint32_t i0,
    std::uint32_t i1,
    std::uint32_t rate_x2) {
    using namespace ::shelf::kernel::exl3_detail::mul24;
    if constexpr (RateX2 == 8u) {
        (void)off; (void)i0; (void)i1; (void)rate_x2;
        const auto b = fast_decode_tile_rate8<true>(raw.w0, lane);
        return int32x2_t{b[0], b[1]};
    } else if constexpr (RateX2 == 6u) {
        (void)lane; (void)rate_x2;
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
        const std::uint32_t w0 = static_cast<std::uint32_t>(
            __shfl(static_cast<int>(raw.w0), static_cast<int>(i0), 32));
        const std::uint32_t w1 = static_cast<std::uint32_t>(
            __shfl(static_cast<int>(raw.w0), static_cast<int>(i1), 32));
        constexpr std::uint32_t kBiasC = 0x80C0u;
        const std::uint32_t u0 = __builtin_amdgcn_alignbit(w0, w1, 32u - off);
        const std::uint32_t u1 = w1 << off;
        const std::int32_t p0 = fast_pack4_b3_signed(
            (u0 >> 16u) & 0xFFFFu,
            (u0 >> 13u) & 0xFFFFu,
            (u0 >> 10u) & 0xFFFFu,
            (u0 >> 7u) & 0xFFFFu, kBiasC);
        const std::int32_t p1 = fast_pack4_b3_signed(
            (u0 >> 4u) & 0xFFFFu,
            (u0 >> 1u) & 0xFFFFu,
            __builtin_amdgcn_alignbit(u0, u1, 30u) & 0xFFFFu,
            __builtin_amdgcn_alignbit(u0, u1, 27u) & 0xFFFFu, kBiasC);
        return int32x2_t{p0, p1};
#else
        (void)raw; (void)off; (void)i0; (void)i1;
        return int32x2_t{0, 0};
#endif
    } else if constexpr (RateX2 == 7u) {
        (void)rate_x2;
#if !defined(__HIP_DEVICE_COMPILE__) || defined(__gfx1200__) || defined(__gfx1201__)
        const std::uint32_t w0 = static_cast<std::uint32_t>(
            __shfl(static_cast<int>(raw.w0), static_cast<int>(i0), 32));
        const std::uint32_t w1 = static_cast<std::uint32_t>(
            __shfl(static_cast<int>(raw.w0), static_cast<int>(i1), 32));
        constexpr std::uint32_t kBiasC = 0x80C0u;
        std::uint32_t ua = 0u;
        std::uint32_t ub = 0u;
        prepare_half_windows<7u>(w0, w1, 0u, off, lane, ua, ub);
        const std::int32_t p0 = fast_pack4_b3_signed(
            trellis_state_half7(ua, ub, 0u),
            trellis_state_half7(ua, ub, 1u),
            trellis_state_half7(ua, ub, 2u),
            trellis_state_half7(ua, ub, 3u), kBiasC);
        const std::int32_t p1 = fast_pack4_b3_signed(
            trellis_state_half7(ua, ub, 4u),
            trellis_state_half7(ua, ub, 5u),
            trellis_state_half7(ua, ub, 6u),
            trellis_state_half7(ua, ub, 7u), kBiasC);
        return int32x2_t{p0, p1};
#else
        (void)raw; (void)lane; (void)off; (void)i0; (void)i1;
        return int32x2_t{0, 0};
#endif
    } else {
        (void)lane; (void)i0; (void)i1;
        const std::uint64_t u01 = prepare_dynamic_u01(raw.w0, raw.w1, raw.w2, off);
        const std::uint32_t b0 = moe_trellis_byte(trellis_state_dynamic64(u01, raw.w2, off, rate_x2, 0u));
        const std::uint32_t b1 = moe_trellis_byte(trellis_state_dynamic64(u01, raw.w2, off, rate_x2, 1u));
        const std::uint32_t b2 = moe_trellis_byte(trellis_state_dynamic64(u01, raw.w2, off, rate_x2, 2u));
        const std::uint32_t b3 = moe_trellis_byte(trellis_state_dynamic64(u01, raw.w2, off, rate_x2, 3u));
        const std::uint32_t b4 = moe_trellis_byte(trellis_state_dynamic64(u01, raw.w2, off, rate_x2, 4u));
        const std::uint32_t b5 = moe_trellis_byte(trellis_state_dynamic64(u01, raw.w2, off, rate_x2, 5u));
        const std::uint32_t b6 = moe_trellis_byte(trellis_state_dynamic64(u01, raw.w2, off, rate_x2, 6u));
        const std::uint32_t b7 = moe_trellis_byte(trellis_state_dynamic64(u01, raw.w2, off, rate_x2, 7u));
        return int32x2_t{
            moe_pack_4bytes_xor80(b0, b1, b2, b3),
            moe_pack_4bytes_xor80(b4, b5, b6, b7)};
    }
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
    const MoeTrellisRaw raw = moe_load_exl3_raw<RateX2>(tile, lane, off, i0, i1, i2, rate_x2);
    const int32x2_t b = moe_decode_exl3_from_raw<RateX2>(raw, lane, off, i0, i1, rate_x2);
    out0 = b[0];
    out1 = b[1];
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
        const float sc = moe_int8_scale(peak);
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
    MoeTrellisRaw tw_cur = moe_load_exl3_raw<RateX2>(tile_base, lane, off, i0, i1, i2, rate_x2);
    for (std::uint32_t g = 0u; g < groups; ++g) {
        std::int32_t acc = 0;
        const std::int8_t* x_grp = s_codes + g * 128u + half * 8u;
        const std::uint32_t* kt_ptr = tile_base + static_cast<std::size_t>(g * 8u) * kt_stride;
        #pragma unroll
        for (std::uint32_t s = 0u; s < 8u; ++s) {
            MoeTrellisRaw tw_next{};
            if (s < 7u) {
                tw_next = moe_load_exl3_raw<RateX2>(
                    kt_ptr + static_cast<std::size_t>(s + 1u) * kt_stride,
                    lane, off, i0, i1, i2, rate_x2);
            } else if (g + 1u < groups) {
                tw_next = moe_load_exl3_raw<RateX2>(
                    kt_ptr + static_cast<std::size_t>(8u) * kt_stride,
                    lane, off, i0, i1, i2, rate_x2);
            }
            const int32x2_t bw = moe_decode_exl3_from_raw<RateX2>(tw_cur, lane, off, i0, i1, rate_x2);
            const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 0u);
            const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 4u);
            acc = moe_sudot4(x0, bw[0], acc);
            acc = moe_sudot4(x1, bw[1], acc);
            tw_cur = tw_next;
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
        const float sc = moe_int8_scale(peak);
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
    MoeTrellisRaw tw_cur = moe_load_exl3_raw<RateX2>(tile_base, lane, off, i0, i1, i2, rate_x2);
    for (std::uint32_t g = 0u; g < groups; ++g) {
        std::int32_t acc = 0;
        const std::int8_t* x_grp = s_codes + g * 128u + half * 8u;
        const std::uint32_t* kt_ptr = tile_base + static_cast<std::size_t>(g * 8u) * kt_stride;
        #pragma unroll
        for (std::uint32_t s = 0u; s < 8u; ++s) {
            MoeTrellisRaw tw_next{};
            if (s < 7u) {
                tw_next = moe_load_exl3_raw<RateX2>(
                    kt_ptr + static_cast<std::size_t>(s + 1u) * kt_stride,
                    lane, off, i0, i1, i2, rate_x2);
            } else if (g + 1u < groups) {
                tw_next = moe_load_exl3_raw<RateX2>(
                    kt_ptr + static_cast<std::size_t>(8u) * kt_stride,
                    lane, off, i0, i1, i2, rate_x2);
            }
            const int32x2_t bw = moe_decode_exl3_from_raw<RateX2>(tw_cur, lane, off, i0, i1, rate_x2);
            const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 0u);
            const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 4u);
            acc = moe_sudot4(x0, bw[0], acc);
            acc = moe_sudot4(x1, bw[1], acc);
            tw_cur = tw_next;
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

template <std::uint32_t RateX2>
__global__ void __launch_bounds__(256) mistral5_moe_exl3_w2_splitk_kernel(
    const std::uint8_t* __restrict__ w2_trellis_bytes,
    const std::uint8_t* __restrict__ w2_svh_bytes,
    const ::shelf::quantization::exl3::RateBlock* __restrict__ w2_expert_rates,
    std::uint64_t w2_trellis_stride,
    std::uint64_t w2_svh_stride,
    const std::int8_t* __restrict__ w2_codes_in,
    const float* __restrict__ w2_scales_in,
    const std::int32_t* __restrict__ topk_ids,
    bf16_t* __restrict__ moe_w2_compact,
    float* __restrict__ splitk_yprime,
    std::uint32_t* __restrict__ splitk_ctl,
    std::uint32_t num_experts,
    std::uint32_t local_expert_hidden,
    std::uint32_t latent_dim,
    std::uint32_t split_k,
    std::uint32_t groups_per_split) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    extern __shared__ __align__(16) std::uint8_t smem_w2_sk[];
    __shared__ std::uint32_t s_is_last;

    const std::uint32_t nb = blockIdx.x;
    const std::uint32_t slot = blockIdx.y;
    const std::uint32_t sk = blockIdx.z;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::int32_t exp_i = topk_ids[slot];
    if (exp_i < 0 || static_cast<std::uint32_t>(exp_i) >= num_experts) return;
    const std::uint32_t expert = static_cast<std::uint32_t>(exp_i);

    const std::uint32_t groups = local_expert_hidden >> 7u;
    const std::uint32_t g_begin = sk * groups_per_split;
    const std::uint32_t g_end = g_begin + groups_per_split < groups ? g_begin + groups_per_split : groups;
    const std::uint32_t g_cnt = g_begin < g_end ? (g_end - g_begin) : 0u;

    std::int8_t* s_codes = reinterpret_cast<std::int8_t*>(smem_w2_sk);
    float* s_scales = reinterpret_cast<float*>(smem_w2_sk + static_cast<std::size_t>(groups_per_split) * 128u);

    const std::uint32_t code_words = g_cnt * 32u;
    const std::uint32_t* src_words = reinterpret_cast<const std::uint32_t*>(
        w2_codes_in + static_cast<std::size_t>(slot) * local_expert_hidden + static_cast<std::size_t>(g_begin) * 128u);
    for (std::uint32_t i = tid; i < code_words; i += 256u) {
        reinterpret_cast<std::uint32_t*>(s_codes)[i] = src_words[i];
    }
    if (tid < g_cnt) {
        s_scales[tid] = w2_scales_in[static_cast<std::size_t>(slot) * groups + g_begin + tid];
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
    MoeTrellisRaw tw_cur{};
    if (g_cnt > 0u) {
        tw_cur = moe_load_exl3_raw<RateX2>(
            tile_base + static_cast<std::size_t>(g_begin * 8u) * kt_stride,
            lane, off, i0, i1, i2, rate_x2);
    }
    for (std::uint32_t lg = 0u; lg < g_cnt; ++lg) {
        const std::uint32_t g = g_begin + lg;
        std::int32_t acc = 0;
        const std::int8_t* x_grp = s_codes + lg * 128u + half * 8u;
        const std::uint32_t* kt_ptr = tile_base + static_cast<std::size_t>(g * 8u) * kt_stride;
        #pragma unroll
        for (std::uint32_t s = 0u; s < 8u; ++s) {
            MoeTrellisRaw tw_next{};
            if (s < 7u) {
                tw_next = moe_load_exl3_raw<RateX2>(
                    kt_ptr + static_cast<std::size_t>(s + 1u) * kt_stride,
                    lane, off, i0, i1, i2, rate_x2);
            } else if (lg + 1u < g_cnt) {
                tw_next = moe_load_exl3_raw<RateX2>(
                    kt_ptr + static_cast<std::size_t>(8u) * kt_stride,
                    lane, off, i0, i1, i2, rate_x2);
            }
            const int32x2_t bw = moe_decode_exl3_from_raw<RateX2>(tw_cur, lane, off, i0, i1, rate_x2);
            const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 0u);
            const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(x_grp + s * 16u + 4u);
            acc = moe_sudot4(x0, bw[0], acc);
            acc = moe_sudot4(x1, bw[1], acc);
            tw_cur = tw_next;
        }
        accf += static_cast<float>(acc) * s_scales[lg];
    }
    accf += __shfl_xor(accf, 16, 32);

    const std::uint32_t num_nb = latent_dim >> 7u;
    const std::uint32_t ctl_idx = slot * num_nb + nb;
    const std::size_t base_off = static_cast<std::size_t>(ctl_idx) * split_k * 128u;
    if (half == 0u) {
        splitk_yprime[base_off + static_cast<std::size_t>(sk) * 128u + wave * 16u + col] =
            accf * ::shelf::quantization::exl3::kExl3Int8GridStep;
    }
    __scoped_atomic_thread_fence(__ATOMIC_RELEASE, __MEMORY_SCOPE_DEVICE);
    __syncthreads();
    if (tid == 0u) {
        const std::uint32_t prev = __hip_atomic_fetch_add(
            splitk_ctl + ctl_idx, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const bool last = (prev + 1u == split_k);
        if (last) {
            __hip_atomic_store(splitk_ctl + ctl_idx, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        s_is_last = last ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last == 0u) return;

    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
    if (wave == 0u) {
        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (std::uint32_t sp = 0u; sp < split_k; ++sp) {
            const float4 p = *reinterpret_cast<const float4*>(
                splitk_yprime + base_off + static_cast<std::size_t>(sp) * 128u + d);
            v0 += p.x;
            v1 += p.y;
            v2 += p.z;
            v3 += p.w;
        }
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);

        const std::uint16_t* svh2 = reinterpret_cast<const std::uint16_t*>(
            w2_svh_bytes + static_cast<std::uint64_t>(expert) * w2_svh_stride) + n_off;
        const uint2 sv_p = *reinterpret_cast<const uint2*>(svh2);
        const std::uint32_t b0 = f32_to_bf16_moe(v0 * kInvSqrt128 * fp16_bits_to_f32_moe(static_cast<std::uint16_t>(sv_p.x & 0xFFFFu))).data;
        const std::uint32_t b1 = f32_to_bf16_moe(v1 * kInvSqrt128 * fp16_bits_to_f32_moe(static_cast<std::uint16_t>(sv_p.x >> 16u))).data;
        const std::uint32_t b2 = f32_to_bf16_moe(v2 * kInvSqrt128 * fp16_bits_to_f32_moe(static_cast<std::uint16_t>(sv_p.y & 0xFFFFu))).data;
        const std::uint32_t b3 = f32_to_bf16_moe(v3 * kInvSqrt128 * fp16_bits_to_f32_moe(static_cast<std::uint16_t>(sv_p.y >> 16u))).data;
        *reinterpret_cast<uint2*>(moe_w2_compact + static_cast<std::size_t>(slot) * latent_dim + n_off) =
            make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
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

__global__ void __launch_bounds__(256) mistral5_moe_build_prefill_chunks_kernel(
    const std::int32_t* __restrict__ topk_ids,
    std::uint32_t* __restrict__ chunk_meta,
    std::uint32_t* __restrict__ chunk_row_base,
    std::uint32_t* __restrict__ chunk_count,
    std::int32_t* __restrict__ w1_row_index,
    std::int32_t* __restrict__ token_slot_row,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts,
    std::uint32_t expert_offset,
    const std::int32_t* __restrict__ split_slots,
    const std::int32_t* __restrict__ slot_map,
    std::uint32_t select_cold) {
    __shared__ std::uint32_t s_cnt[1024];
    __shared__ std::uint32_t s_cbegin[1024];
    __shared__ std::uint32_t s_rbegin[1024];
    __shared__ std::uint32_t s_off[1024];
    __shared__ std::uint32_t s_cwsum[8];
    __shared__ std::uint32_t s_rwsum[8];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        s_cnt[e] = 0u;
        s_off[e] = 0u;
    }
    const std::uint32_t total = rows * topk;
    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        w1_row_index[idx] = -1;
    }
    __syncthreads();

    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t raw_e = static_cast<std::uint32_t>(topk_ids[idx]);
        const std::int32_t e = mistral5_map_expert_slot(raw_e, num_experts, expert_offset, split_slots, slot_map, select_cold);
        if (e >= 0) {
            atomicAdd(&s_cnt[static_cast<std::uint32_t>(e)], 1u);
        }
    }
    __syncthreads();

    std::uint32_t c_loc[4];
    std::uint32_t r_loc[4];
    std::uint32_t c_sum = 0u;
    std::uint32_t r_sum = 0u;
    #pragma unroll
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const std::uint32_t e = tid * 4u + q;
        const std::uint32_t cnt = (e < num_experts) ? s_cnt[e] : 0u;
        const std::uint32_t nc = (cnt + 31u) >> 5u;
        c_loc[q] = nc;
        r_loc[q] = cnt;
        c_sum += nc;
        r_sum += cnt;
    }

    std::uint32_t cw_inc = c_sum;
    std::uint32_t rw_inc = r_sum;
    #pragma unroll
    for (std::uint32_t off = 1u; off < 32u; off <<= 1u) {
        const std::uint32_t cn = __shfl_up(cw_inc, off, 32);
        const std::uint32_t rn = __shfl_up(rw_inc, off, 32);
        if (lane >= off) {
            cw_inc += cn;
            rw_inc += rn;
        }
    }
    if (lane == 31u) {
        s_cwsum[wave] = cw_inc;
        s_rwsum[wave] = rw_inc;
    }
    __syncthreads();

    if (wave == 0u) {
        std::uint32_t cv = lane < 8u ? s_cwsum[lane] : 0u;
        std::uint32_t rv = lane < 8u ? s_rwsum[lane] : 0u;
        #pragma unroll
        for (std::uint32_t off = 1u; off < 8u; off <<= 1u) {
            const std::uint32_t cn = __shfl_up(cv, off, 32);
            const std::uint32_t rn = __shfl_up(rv, off, 32);
            if (lane >= off) {
                cv += cn;
                rv += rn;
            }
        }
        if (lane < 8u) {
            s_cwsum[lane] = cv;
            s_rwsum[lane] = rv;
        }
        if (lane == 7u) {
            *chunk_count = cv;
        }
    }
    __syncthreads();

    const std::uint32_t c_wave_excl = wave > 0u ? s_cwsum[wave - 1u] : 0u;
    const std::uint32_t r_wave_excl = wave > 0u ? s_rwsum[wave - 1u] : 0u;
    std::uint32_t c_base = c_wave_excl + (cw_inc - c_sum);
    std::uint32_t r_base = r_wave_excl + (rw_inc - r_sum);
    #pragma unroll
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const std::uint32_t e = tid * 4u + q;
        if (e < num_experts) {
            s_cbegin[e] = c_base;
            s_rbegin[e] = r_base;
            c_base += c_loc[q];
            r_base += r_loc[q];
        }
    }
    __syncthreads();

    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        const std::uint32_t cnt = s_cnt[e];
        if (cnt == 0u) continue;
        const std::uint32_t c0 = s_cbegin[e];
        const std::uint32_t r0 = s_rbegin[e];
        const std::uint32_t nc = (cnt + 31u) >> 5u;
        for (std::uint32_t ci = 0u; ci < nc; ++ci) {
            const std::uint32_t rem = cnt - ci * 32u;
            const std::uint32_t cr = rem < 32u ? rem : 32u;
            chunk_meta[c0 + ci] = (cr << 16u) | e;
            chunk_row_base[c0 + ci] = r0 + ci * 32u;
        }
    }
    __syncthreads();

    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t raw_e = static_cast<std::uint32_t>(topk_ids[idx]);
        const std::int32_t le = mistral5_map_expert_slot(raw_e, num_experts, expert_offset, split_slots, slot_map, select_cold);
        if (le < 0) {
            token_slot_row[idx] = -1;
            continue;
        }
        const std::uint32_t e = static_cast<std::uint32_t>(le);
        const std::uint32_t pos = atomicAdd(&s_off[e], 1u);
        const std::uint32_t dr = s_rbegin[e] + pos;
        w1_row_index[dr] = static_cast<std::int32_t>((e << 16u) | (idx / topk));
        token_slot_row[idx] = static_cast<std::int32_t>(dr);
    }
}

__global__ void __launch_bounds__(256) mistral5_moe_exl3_prerot_w1_dense_kernel(
    const bf16_t* __restrict__ latent_in,
    const std::uint16_t* __restrict__ w1_suh,
    const std::int32_t* __restrict__ w1_row_index,
    std::uint8_t* __restrict__ act_codes,
    float* __restrict__ act_scales,
    std::uint32_t total_rows,
    std::uint32_t k,
    std::uint64_t suh_batch_stride_bytes) {
    const std::uint32_t dense_row = blockIdx.x;
    if (dense_row >= total_rows) return;
    const std::int32_t packed = w1_row_index[dense_row];
    if (packed < 0) return;

    const std::uint32_t expert = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(packed) >> 16u);
    const std::uint32_t src_row = __builtin_amdgcn_readfirstlane(static_cast<std::uint32_t>(packed) & 0xFFFFu);
    const std::uint32_t k_chunks = k >> 7u;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t waves = blockDim.x >> 5u;

    const bf16_t* src = latent_in + static_cast<std::size_t>(src_row) * k;
    const std::uint16_t* suh_e = w1_suh + static_cast<std::size_t>(expert) * (suh_batch_stride_bytes >> 1u);
    std::uint8_t* c_dst = act_codes + static_cast<std::size_t>(dense_row) * k;
    float* s_dst = act_scales + static_cast<std::size_t>(dense_row) * k_chunks;
    constexpr float kInvSqrt128 = 0.08838834764831844055f;

    for (std::uint32_t c = wave; c < k_chunks; c += waves) {
        const std::uint32_t off = c * 128u + lane * 4u;
        const uint2 raw_x = *reinterpret_cast<const uint2*>(src + off);
        const uint2 raw_s = *reinterpret_cast<const uint2*>(suh_e + off);
        float v0 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.x & 0xFFFFu)}) *
                   fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.x & 0xFFFFu));
        float v1 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.x >> 16u)}) *
                   fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.x >> 16u));
        float v2 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.y & 0xFFFFu)}) *
                   fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.y & 0xFFFFu));
        float v3 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.y >> 16u)}) *
                   fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.y >> 16u));
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = wave32_max_moe(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float sc = moe_int8_scale(peak);
        std::uint32_t qpacked = 0u;
        if (sc > 0.0f) {
            const float inv = 1.0f / sc;
            auto q8 = [&](float v) -> std::uint32_t {
                const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                return static_cast<std::uint32_t>(static_cast<std::int32_t>(q)) & 0xFFu;
            };
            qpacked = q8(v0) | (q8(v1) << 8u) | (q8(v2) << 16u) | (q8(v3) << 24u);
        }
        *reinterpret_cast<std::uint32_t*>(c_dst + off) = qpacked;
        if (lane == 0u) s_dst[c] = sc;
    }
}

struct MoePrefillAccPair {
    float8_t acc0;
    float8_t acc1;
};

template <std::uint32_t kR>
__device__ __forceinline__ MoePrefillAccPair moe_exl3_prefill_k_loop(
    const std::uint32_t* trellis_e,
    const std::uint8_t* xcodes_base,
    const float* xscales_base,
    int32x2_t* s_xbuf,
    std::uint32_t k_dim,
    std::uint32_t k_chunks,
    std::uint32_t nt_total,
    std::uint32_t nt,
    std::uint32_t active_rows,
    std::uint32_t rate_x2,
    std::uint32_t tid,
    std::uint32_t lane,
    std::uint32_t lane16,
    std::uint32_t lane_high) {
    float8_t acc0 = float8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float8_t acc1 = float8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const std::uint32_t rx = kR != 0u ? kR : rate_x2;
    const std::uint32_t kWords = 4u * rx;
    const std::uint32_t kBits = 128u * rx;
    const std::uint32_t base_bit = (lane * 4u * rx + (rx >> 1u) + kBits - 16u) % kBits;
    const std::uint32_t off = base_bit & 31u;
    const std::uint32_t i0 = base_bit >> 5u;
    const std::uint32_t i1 = (i0 + 1u) % kWords;
    const std::uint32_t i2 = (i0 + 2u) % kWords;
    const std::uint64_t kt_stride = static_cast<std::uint64_t>(nt_total) * kWords;
    const std::uint32_t* tile_base = trellis_e + static_cast<std::size_t>(nt) * kWords;
    const int32x8_t zero_v = int32x8_t{0, 0, 0, 0, 0, 0, 0, 0};

    const std::uint32_t row_load = tid >> 3u;
    const std::uint32_t sub = tid & 7u;
    const bool load_valid = row_load < active_rows;
    const std::uint32_t r_load_safe = load_valid ? row_load : 0u;
    const std::uint32_t r0_safe = lane16 < active_rows ? lane16 : 0u;
    const std::uint32_t r1_safe = (16u + lane16) < active_rows ? (16u + lane16) : 0u;
    const bool two_groups = active_rows > 16u;

    for (std::uint32_t kc = 0u; kc < k_chunks; ++kc) {
        uint4 raw_x = make_uint4(0u, 0u, 0u, 0u);
        if (load_valid) {
            raw_x = *reinterpret_cast<const uint4*>(
                xcodes_base + static_cast<std::size_t>(r_load_safe) * k_dim + kc * 128u + sub * 16u);
        }
        const std::uint32_t* kt_ptr = tile_base + static_cast<std::size_t>(kc * 8u) * kt_stride;
        MoeTrellisRaw tw_cur = moe_load_exl3_raw<kR>(kt_ptr, lane, off, i0, i1, i2, rx);
        if (kc != 0u) __syncthreads();
        const std::uint32_t r_swiz = row_load & 15u;
        const std::uint32_t q0 = sub * 2u;
        s_xbuf[row_load * 16u + (q0 ^ r_swiz)] =
            int32x2_t{static_cast<std::int32_t>(raw_x.x), static_cast<std::int32_t>(raw_x.y)};
        s_xbuf[row_load * 16u + ((q0 + 1u) ^ r_swiz)] =
            int32x2_t{static_cast<std::int32_t>(raw_x.z), static_cast<std::int32_t>(raw_x.w)};
        __syncthreads();

        int32x8_t acci0 = zero_v;
        if (!two_groups) {
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                MoeTrellisRaw tw_next{};
                if (ks < 7u) {
                    tw_next = moe_load_exl3_raw<kR>(
                        kt_ptr + static_cast<std::size_t>(ks + 1u) * kt_stride,
                        lane, off, i0, i1, i2, rx);
                }
                const int32x2_t a_w = moe_decode_exl3_from_raw<kR>(tw_cur, lane, off, i0, i1, rx);
                const std::uint32_t swiz = (ks * 2u + lane_high) ^ lane16;
                const int32x2_t b0 = s_xbuf[lane16 * 16u + swiz];
                acci0 = moe_wmma_iu8(a_w, b0, acci0);
                if (ks < 7u) tw_cur = tw_next;
            }
            const float s0 = lane16 < active_rows ? xscales_base[r0_safe * k_chunks + kc] : 0.0f;
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                acc0[j] += static_cast<float>(acci0[j]) * s0;
            }
        } else {
            int32x8_t acci1 = zero_v;
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                MoeTrellisRaw tw_next{};
                if (ks < 7u) {
                    tw_next = moe_load_exl3_raw<kR>(
                        kt_ptr + static_cast<std::size_t>(ks + 1u) * kt_stride,
                        lane, off, i0, i1, i2, rx);
                }
                const int32x2_t a_w = moe_decode_exl3_from_raw<kR>(tw_cur, lane, off, i0, i1, rx);
                const std::uint32_t swiz = (ks * 2u + lane_high) ^ lane16;
                const int32x2_t b0 = s_xbuf[lane16 * 16u + swiz];
                const int32x2_t b1 = s_xbuf[(16u + lane16) * 16u + swiz];
                acci0 = moe_wmma_iu8(a_w, b0, acci0);
                acci1 = moe_wmma_iu8(a_w, b1, acci1);
                if (ks < 7u) tw_cur = tw_next;
            }
            const float s0 = xscales_base[r0_safe * k_chunks + kc];
            const float s1 = (16u + lane16) < active_rows ? xscales_base[r1_safe * k_chunks + kc] : 0.0f;
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                acc0[j] += static_cast<float>(acci0[j]) * s0;
                acc1[j] += static_cast<float>(acci1[j]) * s1;
            }
        }
    }
    return MoePrefillAccPair{acc0, acc1};
}

template <std::uint32_t RateX2, bool kFusedW1Act>
__global__ void __launch_bounds__(256) mistral5_moe_exl3_prefill_gemm_kernel(
    const std::uint8_t* __restrict__ trellis_bytes,
    const std::uint8_t* __restrict__ svh_bytes,
    const ::shelf::quantization::exl3::RateBlock* __restrict__ expert_rates,
    std::uint64_t trellis_stride,
    std::uint64_t svh_stride,
    const std::uint8_t* __restrict__ act_codes,
    const float* __restrict__ act_scales,
    const std::uint32_t* __restrict__ chunk_meta,
    const std::uint32_t* __restrict__ chunk_row_base,
    const std::uint32_t* __restrict__ chunk_count,
    const std::uint8_t* __restrict__ w2_suh_bytes,
    std::uint64_t w2_suh_stride,
    std::uint8_t* __restrict__ out_codes,
    float* __restrict__ out_scales,
    bf16_t* __restrict__ out_bf16,
    std::uint32_t out_features,
    std::uint32_t k_dim,
    float clamp_scale,
    float inv_clamp_scale) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t c_idx = blockIdx.y;
    if (c_idx >= chunk_count[0]) return;
    const std::uint32_t meta = __builtin_amdgcn_readfirstlane(chunk_meta[c_idx]);
    const std::uint32_t expert = __builtin_amdgcn_readfirstlane(meta & 0xFFFFu);
    const std::uint32_t active_rows = __builtin_amdgcn_readfirstlane(meta >> 16u);
    if (active_rows == 0u) return;
    const std::uint32_t row_base = __builtin_amdgcn_readfirstlane(chunk_row_base[c_idx]);

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t warp = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane16 = lane & 15u;
    const std::uint32_t lane_high = lane >> 4u;
    const std::uint32_t nb = blockIdx.x;
    const std::uint32_t n0 = nb * 128u;
    if (n0 >= out_features) return;

    union PrefillSmem {
        int32x2_t xbuf[32u * 16u];
        float accum[16u * 128u];
    };
    __shared__ __align__(16) PrefillSmem stage;

    const std::uint32_t rate_x2 = RateX2 != 0u
        ? RateX2
        : __builtin_amdgcn_readfirstlane(expert_rates[expert].rate_x2);
    const std::uint32_t* trellis_e = RateX2 != 0u
        ? reinterpret_cast<const std::uint32_t*>(
              trellis_bytes + static_cast<std::uint64_t>(expert) * trellis_stride)
        : (reinterpret_cast<const std::uint32_t*>(trellis_bytes) +
           __builtin_amdgcn_readfirstlane(expert_rates[expert].word_offset));

    const std::uint32_t k_chunks = k_dim >> 7u;
    const std::uint32_t nt_total = out_features >> 4u;
    const std::uint32_t nt = nb * 8u + warp;
    const bool two_groups = active_rows > 16u;

    const std::uint8_t* xcodes_base =
        act_codes + static_cast<std::size_t>(row_base) * k_dim;
    const float* xscales_base =
        act_scales + static_cast<std::size_t>(row_base) * k_chunks;

    MoePrefillAccPair accs = moe_exl3_prefill_k_loop<RateX2>(
        trellis_e, xcodes_base, xscales_base, stage.xbuf,
        k_dim, k_chunks, nt_total, nt, active_rows, rate_x2,
        tid, lane, lane16, lane_high);

    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    const float out_scale = kInvSqrt128 * ::shelf::quantization::exl3::kExl3Int8GridStep;
    const std::uint32_t col = n0 + lane * 4u;
    const std::uint16_t* svh_e = reinterpret_cast<const std::uint16_t*>(
        svh_bytes + static_cast<std::uint64_t>(expert) * svh_stride);
    const uint2 svh_p = *reinterpret_cast<const uint2*>(svh_e + col);
    const float sv0 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(svh_p.x & 0xFFFFu));
    const float sv1 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(svh_p.x >> 16u));
    const float sv2 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(svh_p.y & 0xFFFFu));
    const float sv3 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(svh_p.y >> 16u));

    float su0 = 0.0f, su1 = 0.0f, su2 = 0.0f, su3 = 0.0f;
    if constexpr (kFusedW1Act) {
        const std::uint16_t* suh2_e = reinterpret_cast<const std::uint16_t*>(
            w2_suh_bytes + static_cast<std::uint64_t>(expert) * w2_suh_stride);
        const uint2 su_p = *reinterpret_cast<const uint2*>(suh2_e + col);
        su0 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(su_p.x & 0xFFFFu));
        su1 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(su_p.x >> 16u));
        su2 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(su_p.y & 0xFFFFu));
        su3 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(su_p.y >> 16u));
    }

    const std::uint32_t lane16_swiz = lane16 & 7u;
    const std::uint32_t base_c4 = warp * 4u + lane_high * 2u;
    const std::uint32_t s0 = (base_c4 + 0u) ^ lane16_swiz;
    const std::uint32_t s1 = (base_c4 + 1u) ^ lane16_swiz;
    const std::uint32_t out_chunks = out_features >> 7u;

    #pragma unroll
    for (std::uint32_t g = 0u; g < 2u; ++g) {
        if (g == 1u && !two_groups) break;
        __syncthreads();
        if (g == 0u) {
            *reinterpret_cast<float4*>(stage.accum + lane16 * 128u + (s0 << 2u)) =
                make_float4(accs.acc0[0], accs.acc0[1], accs.acc0[2], accs.acc0[3]);
            *reinterpret_cast<float4*>(stage.accum + lane16 * 128u + (s1 << 2u)) =
                make_float4(accs.acc0[4], accs.acc0[5], accs.acc0[6], accs.acc0[7]);
        } else {
            *reinterpret_cast<float4*>(stage.accum + lane16 * 128u + (s0 << 2u)) =
                make_float4(accs.acc1[0], accs.acc1[1], accs.acc1[2], accs.acc1[3]);
            *reinterpret_cast<float4*>(stage.accum + lane16 * 128u + (s1 << 2u)) =
                make_float4(accs.acc1[4], accs.acc1[5], accs.acc1[6], accs.acc1[7]);
        }
        __syncthreads();

        const std::uint32_t g_off = g * 16u;
        #pragma unroll
        for (std::uint32_t ri = 0u; ri < 2u; ++ri) {
            const std::uint32_t r_local = warp * 2u + ri;
            const std::uint32_t r_in_chunk = g_off + r_local;
            if (r_in_chunk >= active_rows) continue;
            const std::uint32_t c4 = lane ^ (r_local & 7u);
            const float4 vv = *reinterpret_cast<const float4*>(
                stage.accum + r_local * 128u + (c4 << 2u));
            float v0 = vv.x;
            float v1 = vv.y;
            float v2 = vv.z;
            float v3 = vv.w;
            ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
            const std::size_t out_row = static_cast<std::size_t>(row_base + r_in_chunk);
            if constexpr (kFusedW1Act) {
                auto act_prep = [&](float v, float sv, float su) -> float {
                    const float y = bf16_to_f32_moe(f32_to_bf16_moe(v * out_scale * sv));
                    const float a = bf16_to_f32_moe(f32_to_bf16_moe(clamped_sqrelu_dev(y, clamp_scale, inv_clamp_scale)));
                    return a * su;
                };
                v0 = act_prep(v0, sv0, su0);
                v1 = act_prep(v1, sv1, su1);
                v2 = act_prep(v2, sv2, su2);
                v3 = act_prep(v3, sv3, su3);
                ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
                v0 *= kInvSqrt128;
                v1 *= kInvSqrt128;
                v2 *= kInvSqrt128;
                v3 *= kInvSqrt128;
                float peak = wave32_max_moe(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                const float qsc = moe_int8_scale(peak);
                std::uint32_t qpacked = 0u;
                if (qsc > 0.0f) {
                    const float inv = 1.0f / qsc;
                    auto q8 = [&](float v) -> std::uint32_t {
                        const float q = fminf(fmaxf(rintf(v * inv), -128.0f), 127.0f);
                        return static_cast<std::uint32_t>(static_cast<std::int32_t>(q)) & 0xFFu;
                    };
                    qpacked = q8(v0) | (q8(v1) << 8u) | (q8(v2) << 16u) | (q8(v3) << 24u);
                }
                *reinterpret_cast<std::uint32_t*>(out_codes + out_row * out_features + col) = qpacked;
                if (lane == 0u) {
                    out_scales[out_row * out_chunks + nb] = qsc;
                }
            } else {
                const std::uint32_t b0 = f32_to_bf16_moe(v0 * out_scale * sv0).data;
                const std::uint32_t b1 = f32_to_bf16_moe(v1 * out_scale * sv1).data;
                const std::uint32_t b2 = f32_to_bf16_moe(v2 * out_scale * sv2).data;
                const std::uint32_t b3 = f32_to_bf16_moe(v3 * out_scale * sv3).data;
                *reinterpret_cast<uint2*>(out_bf16 + out_row * out_features + col) =
                    make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
            }
        }
    }
#else
    (void)trellis_bytes; (void)svh_bytes; (void)expert_rates;
    (void)trellis_stride; (void)svh_stride; (void)act_codes; (void)act_scales;
    (void)chunk_meta; (void)chunk_row_base; (void)chunk_count;
    (void)w2_suh_bytes; (void)w2_suh_stride; (void)out_codes; (void)out_scales;
    (void)out_bf16; (void)out_features; (void)k_dim; (void)clamp_scale; (void)inv_clamp_scale;
#endif
}

__global__ void __launch_bounds__(256) mistral5_moe_decode_group_small_kernel(
    const std::int32_t* __restrict__ topk_ids,
    std::uint32_t* __restrict__ chunk_expert,
    std::uint32_t* __restrict__ chunk_rows,
    std::uint32_t* __restrict__ chunk_count,
    std::int32_t* __restrict__ chunk_packed_assigns,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts) {
    __shared__ std::uint32_t s_cnt[1024];
    __shared__ std::uint32_t s_cbegin[1024];
    __shared__ std::uint32_t s_off[1024];
    __shared__ std::uint32_t s_wsum[8];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        s_cnt[e] = 0u;
        s_off[e] = 0u;
    }
    __syncthreads();

    const std::uint32_t total = rows * topk;
    const std::uint32_t width = min(rows, 4u);
    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t e = static_cast<std::uint32_t>(topk_ids[idx]);
        if (e < num_experts) {
            atomicAdd(&s_cnt[e], 1u);
        }
    }
    __syncthreads();

    std::uint32_t c_loc[4];
    std::uint32_t loc_sum = 0u;
    #pragma unroll
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const std::uint32_t e = tid * 4u + q;
        const std::uint32_t nc = (e < num_experts) ? ((s_cnt[e] + width - 1u) / width) : 0u;
        c_loc[q] = nc;
        loc_sum += nc;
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
        if (lane == 7u) *chunk_count = v;
    }
    __syncthreads();

    const std::uint32_t wave_excl = wave > 0u ? s_wsum[wave - 1u] : 0u;
    std::uint32_t base = wave_excl + (w_inc - loc_sum);
    #pragma unroll
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const std::uint32_t e = tid * 4u + q;
        if (e < num_experts) {
            s_cbegin[e] = base;
            base += c_loc[q];
        }
    }
    __syncthreads();

    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        const std::uint32_t cnt = s_cnt[e];
        if (cnt == 0u) continue;
        const std::uint32_t c0 = s_cbegin[e];
        const std::uint32_t nc = (cnt + width - 1u) / width;
        for (std::uint32_t ci = 0u; ci < nc; ++ci) {
            chunk_expert[c0 + ci] = e;
            const std::uint32_t rem = cnt - ci * width;
            chunk_rows[c0 + ci] = min(rem, width);
        }
    }
    __syncthreads();

    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t e = static_cast<std::uint32_t>(topk_ids[idx]);
        if (e >= num_experts) continue;
        const std::uint32_t pos = atomicAdd(&s_off[e], 1u);
        const std::uint32_t slot = (s_cbegin[e] + pos / width) * 4u + pos % width;
        chunk_packed_assigns[slot] = static_cast<std::int32_t>((idx << 4u) | (idx / topk));
    }
}

__global__ void __launch_bounds__(256) mistral5_moe_exl3_prerot_w1_grouped_kernel(
    const std::uint8_t* __restrict__ w1_suh_bytes,
    std::uint64_t w1_suh_stride,
    const bf16_t* __restrict__ latent_in,
    const std::uint32_t* __restrict__ chunk_expert,
    const std::uint32_t* __restrict__ chunk_rows,
    const std::uint32_t* __restrict__ chunk_count,
    const std::int32_t* __restrict__ chunk_packed_assigns,
    std::int8_t* __restrict__ pre_codes_out,
    float* __restrict__ pre_scales_out,
    std::uint32_t latent_dim,
    std::uint32_t max_m) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    const std::uint32_t c_idx = blockIdx.x;
    if (c_idx >= chunk_count[0]) return;
    const std::uint32_t expert = __builtin_amdgcn_readfirstlane(chunk_expert[c_idx]);
    const std::uint32_t m_cnt = __builtin_amdgcn_readfirstlane(chunk_rows[c_idx]);
    if (m_cnt == 0u) return;

    std::uint32_t src_rows[4];
    #pragma unroll
    for (std::uint32_t m = 0u; m < 4u; ++m) {
        if (m < m_cnt) {
            const std::uint32_t p = __builtin_amdgcn_readfirstlane(
                static_cast<std::uint32_t>(chunk_packed_assigns[c_idx * 4u + m]));
            src_rows[m] = p & 0xFu;
        } else {
            src_rows[m] = 0u;
        }
    }

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t groups = latent_dim >> 7u;
    const std::uint16_t* suh1 =
        reinterpret_cast<const std::uint16_t*>(w1_suh_bytes + static_cast<std::uint64_t>(expert) * w1_suh_stride);
    const std::size_t row_base = static_cast<std::size_t>(c_idx) * max_m;

    for (std::uint32_t g = wave; g < groups; g += 8u) {
        const std::uint32_t c = g * 128u + lane * 4u;
        const uint2 raw_s = *reinterpret_cast<const uint2*>(suh1 + c);
        const float su0 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.x & 0xFFFFu));
        const float su1 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.x >> 16u));
        const float su2 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.y & 0xFFFFu));
        const float su3 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.y >> 16u));
        for (std::uint32_t m = 0u; m < m_cnt; ++m) {
            const bf16_t* x_row = latent_in + static_cast<std::size_t>(src_rows[m]) * latent_dim;
            const uint2 raw_x = *reinterpret_cast<const uint2*>(x_row + c);
            float v0 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.x & 0xFFFFu)}) * su0;
            float v1 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.x >> 16u)}) * su1;
            float v2 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.y & 0xFFFFu)}) * su2;
            float v3 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.y >> 16u)}) * su3;
            ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
            v0 *= kInvSqrt128;
            v1 *= kInvSqrt128;
            v2 *= kInvSqrt128;
            v3 *= kInvSqrt128;
            float peak = wave32_max_moe(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            const float sc = moe_int8_scale(peak);
            std::uint32_t qpacked = 0u;
            if (sc > 0.0f) {
                auto q8 = [&](float v) -> std::uint32_t {
                    const float q = fminf(fmaxf(rintf(v / sc), -128.0f), 127.0f);
                    return static_cast<std::uint32_t>(static_cast<std::int32_t>(q)) & 0xFFu;
                };
                qpacked = q8(v0) | (q8(v1) << 8u) | (q8(v2) << 16u) | (q8(v3) << 24u);
            }
            *reinterpret_cast<std::uint32_t*>(pre_codes_out + (row_base + m) * latent_dim + c) = qpacked;
            if (lane == 0u) pre_scales_out[(row_base + m) * groups + g] = sc;
        }
    }
}

template <std::uint32_t RateX2, std::uint32_t kMaxM>
__global__ void __launch_bounds__(256) mistral5_moe_exl3_w1_grouped_decode_kernel(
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
    const std::int8_t* __restrict__ pre_codes_in,
    const float* __restrict__ pre_scales_in,
    const std::uint32_t* __restrict__ chunk_expert,
    const std::uint32_t* __restrict__ chunk_rows,
    const std::uint32_t* __restrict__ chunk_count,
    const std::int32_t* __restrict__ chunk_packed_assigns,
    std::int8_t* __restrict__ w2_codes_out,
    float* __restrict__ w2_scales_out,
    std::uint32_t latent_dim,
    std::uint32_t local_expert_hidden,
    std::uint32_t max_m,
    float clamp_scale,
    float inv_clamp_scale) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    extern __shared__ __align__(16) std::uint8_t smem_w1_dec[];

    const std::uint32_t c_idx = blockIdx.y;
    if (c_idx >= chunk_count[0]) return;
    const std::uint32_t expert = __builtin_amdgcn_readfirstlane(chunk_expert[c_idx]);
    const std::uint32_t m_cnt = __builtin_amdgcn_readfirstlane(chunk_rows[c_idx]);
    if (m_cnt == 0u) return;

    std::uint32_t src_rows[kMaxM];
    std::uint32_t assigns[kMaxM];
    #pragma unroll
    for (std::uint32_t m = 0u; m < kMaxM; ++m) {
        if (m < m_cnt) {
            const std::uint32_t p = __builtin_amdgcn_readfirstlane(
                static_cast<std::uint32_t>(chunk_packed_assigns[c_idx * 4u + m]));
            src_rows[m] = p & 0xFu;
            assigns[m] = p >> 4u;
        } else {
            src_rows[m] = 0u;
            assigns[m] = 0u;
        }
    }

    const std::uint32_t nb = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t groups = latent_dim >> 7u;

    std::int8_t* s_codes = reinterpret_cast<std::int8_t*>(smem_w1_dec);
    float* s_scales = reinterpret_cast<float*>(smem_w1_dec + static_cast<std::size_t>(max_m) * latent_dim);
    float* s_y = s_scales + static_cast<std::size_t>(max_m) * groups;

    if (pre_codes_in != nullptr) {
        const std::size_t row_base = static_cast<std::size_t>(c_idx) * max_m;
        const std::uint32_t total_u4 = (m_cnt * latent_dim) >> 4u;
        const uint4* src_v = reinterpret_cast<const uint4*>(pre_codes_in + row_base * latent_dim);
        uint4* dst_v = reinterpret_cast<uint4*>(s_codes);
        for (std::uint32_t i = tid; i < total_u4; i += 256u) {
            dst_v[i] = src_v[i];
        }
        const std::uint32_t total_sc = m_cnt * groups;
        for (std::uint32_t i = tid; i < total_sc; i += 256u) {
            s_scales[i] = pre_scales_in[row_base * groups + i];
        }
    } else {
        const std::uint16_t* suh1 =
            reinterpret_cast<const std::uint16_t*>(w1_suh_bytes + static_cast<std::uint64_t>(expert) * w1_suh_stride);
        for (std::uint32_t g = wave; g < groups; g += 8u) {
            const std::uint32_t c = g * 128u + lane * 4u;
            const uint2 raw_s = *reinterpret_cast<const uint2*>(suh1 + c);
            const float su0 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.x & 0xFFFFu));
            const float su1 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.x >> 16u));
            const float su2 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.y & 0xFFFFu));
            const float su3 = fp16_bits_to_f32_moe(static_cast<std::uint16_t>(raw_s.y >> 16u));
            for (std::uint32_t m = 0u; m < m_cnt; ++m) {
                const bf16_t* x_row = latent_in + static_cast<std::size_t>(src_rows[m]) * latent_dim;
                const uint2 raw_x = *reinterpret_cast<const uint2*>(x_row + c);
                float v0 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.x & 0xFFFFu)}) * su0;
                float v1 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.x >> 16u)}) * su1;
                float v2 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.y & 0xFFFFu)}) * su2;
                float v3 = bf16_to_f32_moe(bf16_t{static_cast<std::uint16_t>(raw_x.y >> 16u)}) * su3;
                ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
                v0 *= kInvSqrt128;
                v1 *= kInvSqrt128;
                v2 *= kInvSqrt128;
                v3 *= kInvSqrt128;
                float peak = wave32_max_moe(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
                const float sc = moe_int8_scale(peak);
                std::uint32_t qpacked = 0u;
                if (sc > 0.0f) {
                    auto q8 = [&](float v) -> std::uint32_t {
                        const float q = fminf(fmaxf(rintf(v / sc), -128.0f), 127.0f);
                        return static_cast<std::uint32_t>(static_cast<std::int32_t>(q)) & 0xFFu;
                    };
                    qpacked = q8(v0) | (q8(v1) << 8u) | (q8(v2) << 16u) | (q8(v3) << 24u);
                }
                *reinterpret_cast<std::uint32_t*>(s_codes + static_cast<std::size_t>(m) * latent_dim + c) = qpacked;
                if (lane == 0u) s_scales[m * groups + g] = sc;
            }
        }
    }
    __syncthreads();

    const std::uint32_t rate_x2 = RateX2 != 0u
        ? RateX2
        : __builtin_amdgcn_readfirstlane(w1_expert_rates[expert].rate_x2);
    const std::uint32_t* trellis_e = RateX2 != 0u
        ? reinterpret_cast<const std::uint32_t*>(
              w1_trellis_bytes + static_cast<std::uint64_t>(expert) * w1_trellis_stride)
        : (reinterpret_cast<const std::uint32_t*>(w1_trellis_bytes) +
           __builtin_amdgcn_readfirstlane(w1_expert_rates[expert].word_offset));

    const std::uint32_t nt_total = local_expert_hidden >> 4u;
    const std::uint32_t nt = nb * 8u + wave;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;

    auto run_k_m = [&](auto rate_tag, auto m_tag) {
        constexpr std::uint32_t kR = decltype(rate_tag)::value;
        constexpr std::uint32_t kM = decltype(m_tag)::value;
        const std::uint32_t rx = kR != 0u ? kR : rate_x2;
        const std::uint32_t kWords = 4u * rx;
        const std::uint32_t kBits = 128u * rx;
        const std::uint32_t base_bit = (lane * 4u * rx + (rx >> 1u) + kBits - 16u) % kBits;
        const std::uint32_t off = base_bit & 31u;
        const std::uint32_t i0 = base_bit >> 5u;
        const std::uint32_t i1 = (i0 + 1u) % kWords;
        const std::uint32_t i2 = (i0 + 2u) % kWords;
        const std::uint32_t kt_stride = nt_total * kWords;
        const std::uint32_t* tile_base = trellis_e + static_cast<std::size_t>(nt) * kWords;

        float accf[kM];
        #pragma unroll
        for (std::uint32_t m = 0u; m < kM; ++m) accf[m] = 0.0f;

        MoeTrellisRaw tw_cur = moe_load_exl3_raw<kR>(tile_base, lane, off, i0, i1, i2, rx);
        for (std::uint32_t g = 0u; g < groups; ++g) {
            std::int32_t acc[kM];
            #pragma unroll
            for (std::uint32_t m = 0u; m < kM; ++m) acc[m] = 0;
            const std::uint32_t* kt_ptr = tile_base + static_cast<std::size_t>(g * 8u) * kt_stride;
            #pragma unroll
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                MoeTrellisRaw tw_next{};
                if (s < 7u) {
                    tw_next = moe_load_exl3_raw<kR>(
                        kt_ptr + static_cast<std::size_t>(s + 1u) * kt_stride,
                        lane, off, i0, i1, i2, rx);
                } else if (g + 1u < groups) {
                    tw_next = moe_load_exl3_raw<kR>(
                        kt_ptr + static_cast<std::size_t>(8u) * kt_stride,
                        lane, off, i0, i1, i2, rx);
                }
                const int32x2_t bw = moe_decode_exl3_from_raw<kR>(tw_cur, lane, off, i0, i1, rx);
                const std::uint32_t x_off = g * 128u + s * 16u + half * 8u;
                #pragma unroll
                for (std::uint32_t m = 0u; m < kM; ++m) {
                    const std::int8_t* xp = s_codes + static_cast<std::size_t>(m) * latent_dim + x_off;
                    const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(xp);
                    const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(xp + 4u);
                    acc[m] = moe_sudot4(x0, bw[0], acc[m]);
                    acc[m] = moe_sudot4(x1, bw[1], acc[m]);
                }
                tw_cur = tw_next;
            }
            #pragma unroll
            for (std::uint32_t m = 0u; m < kM; ++m) {
                accf[m] += static_cast<float>(acc[m]) * s_scales[m * groups + g];
            }
        }
        #pragma unroll
        for (std::uint32_t m = 0u; m < kM; ++m) {
            accf[m] += __shfl_xor(accf[m], 16, 32);
            if (half == 0u) {
                s_y[m * 128u + wave * 16u + col] = accf[m] * ::shelf::quantization::exl3::kExl3Int8GridStep;
            }
        }
    };

    if constexpr (kMaxM == 2u) {
        if (m_cnt == 1u) run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 1u>{});
        else run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 2u>{});
    } else {
        if (m_cnt == 1u) run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 1u>{});
        else if (m_cnt == 2u) run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 2u>{});
        else if (m_cnt == 3u) run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 3u>{});
        else run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 4u>{});
    }
    __syncthreads();

    if (wave < m_cnt) {
        const std::uint32_t m = wave;
        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        float v0 = s_y[m * 128u + d + 0u];
        float v1 = s_y[m * 128u + d + 1u];
        float v2 = s_y[m * 128u + d + 2u];
        float v3 = s_y[m * 128u + d + 3u];
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);

        const std::uint16_t* svh1 = reinterpret_cast<const std::uint16_t*>(
            w1_svh_bytes + static_cast<std::uint64_t>(expert) * w1_svh_stride) + n_off;
        const std::uint16_t* suh2 = reinterpret_cast<const std::uint16_t*>(
            w2_suh_bytes + static_cast<std::uint64_t>(expert) * w2_suh_stride) + n_off;
        const uint2 sv_p = *reinterpret_cast<const uint2*>(svh1);
        const uint2 su_p = *reinterpret_cast<const uint2*>(suh2);

        auto act_prep = [&](float v, std::uint16_t sv, std::uint16_t su) -> float {
            const float y = bf16_to_f32_moe(f32_to_bf16_moe(v * kInvSqrt128 * fp16_bits_to_f32_moe(sv)));
            const float a = bf16_to_f32_moe(f32_to_bf16_moe(clamped_sqrelu_dev(y, clamp_scale, inv_clamp_scale)));
            return a * fp16_bits_to_f32_moe(su);
        };
        v0 = act_prep(v0, static_cast<std::uint16_t>(sv_p.x & 0xFFFFu), static_cast<std::uint16_t>(su_p.x & 0xFFFFu));
        v1 = act_prep(v1, static_cast<std::uint16_t>(sv_p.x >> 16u), static_cast<std::uint16_t>(su_p.x >> 16u));
        v2 = act_prep(v2, static_cast<std::uint16_t>(sv_p.y & 0xFFFFu), static_cast<std::uint16_t>(su_p.y & 0xFFFFu));
        v3 = act_prep(v3, static_cast<std::uint16_t>(sv_p.y >> 16u), static_cast<std::uint16_t>(su_p.y >> 16u));

        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = wave32_max_moe(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        const float sc = moe_int8_scale(peak);
        std::uint32_t qpacked = 0u;
        if (sc > 0.0f) {
            auto q8 = [&](float v) -> std::uint32_t {
                const float q = fminf(fmaxf(rintf(v / sc), -128.0f), 127.0f);
                return static_cast<std::uint32_t>(static_cast<std::int32_t>(q)) & 0xFFu;
            };
            qpacked = q8(v0) | (q8(v1) << 8u) | (q8(v2) << 16u) | (q8(v3) << 24u);
        }
        const std::size_t assign = static_cast<std::size_t>(assigns[m]);
        *reinterpret_cast<std::uint32_t*>(
            w2_codes_out + assign * local_expert_hidden + n_off) = qpacked;
        if (lane == 0u) {
            w2_scales_out[assign * (local_expert_hidden >> 7u) + nb] = sc;
        }
    }
}

template <std::uint32_t RateX2, std::uint32_t kMaxM>
__global__ void __launch_bounds__(256) mistral5_moe_exl3_w2_grouped_decode_kernel(
    const std::uint8_t* __restrict__ w2_trellis_bytes,
    const std::uint8_t* __restrict__ w2_svh_bytes,
    const ::shelf::quantization::exl3::RateBlock* __restrict__ w2_expert_rates,
    std::uint64_t w2_trellis_stride,
    std::uint64_t w2_svh_stride,
    const std::int8_t* __restrict__ w2_codes_in,
    const float* __restrict__ w2_scales_in,
    const std::uint32_t* __restrict__ chunk_expert,
    const std::uint32_t* __restrict__ chunk_rows,
    const std::uint32_t* __restrict__ chunk_count,
    const std::int32_t* __restrict__ chunk_packed_assigns,
    bf16_t* __restrict__ moe_w2_compact,
    std::uint32_t local_expert_hidden,
    std::uint32_t latent_dim,
    std::uint32_t max_m) {
    constexpr float kInvSqrt128 = 0.08838834764831844055f;
    extern __shared__ __align__(16) std::uint8_t smem_w2_dec[];

    const std::uint32_t c_idx = blockIdx.y;
    if (c_idx >= chunk_count[0]) return;
    const std::uint32_t expert = __builtin_amdgcn_readfirstlane(chunk_expert[c_idx]);
    const std::uint32_t m_cnt = __builtin_amdgcn_readfirstlane(chunk_rows[c_idx]);
    if (m_cnt == 0u) return;

    std::uint32_t assigns[kMaxM];
    #pragma unroll
    for (std::uint32_t m = 0u; m < kMaxM; ++m) {
        if (m < m_cnt) {
            assigns[m] = __builtin_amdgcn_readfirstlane(
                static_cast<std::uint32_t>(chunk_packed_assigns[c_idx * 4u + m]) >> 4u);
        } else {
            assigns[m] = 0u;
        }
    }

    const std::uint32_t nb = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t groups = local_expert_hidden >> 7u;

    std::int8_t* s_codes = reinterpret_cast<std::int8_t*>(smem_w2_dec);
    float* s_scales = reinterpret_cast<float*>(smem_w2_dec + static_cast<std::size_t>(max_m) * local_expert_hidden);
    float* s_y = s_scales + static_cast<std::size_t>(max_m) * groups;

    const std::uint32_t code_u4 = local_expert_hidden >> 4u;
    for (std::uint32_t m = 0u; m < m_cnt; ++m) {
        const std::size_t assign = static_cast<std::size_t>(assigns[m]);
        const uint4* src_v = reinterpret_cast<const uint4*>(w2_codes_in + assign * local_expert_hidden);
        uint4* dst_v = reinterpret_cast<uint4*>(s_codes + static_cast<std::size_t>(m) * local_expert_hidden);
        for (std::uint32_t i = tid; i < code_u4; i += 256u) {
            dst_v[i] = src_v[i];
        }
        if (tid < groups) {
            s_scales[m * groups + tid] = w2_scales_in[assign * groups + tid];
        }
    }
    __syncthreads();

    const std::uint32_t rate_x2 = RateX2 != 0u
        ? RateX2
        : __builtin_amdgcn_readfirstlane(w2_expert_rates[expert].rate_x2);
    const std::uint32_t* trellis_e = RateX2 != 0u
        ? reinterpret_cast<const std::uint32_t*>(
              w2_trellis_bytes + static_cast<std::uint64_t>(expert) * w2_trellis_stride)
        : (reinterpret_cast<const std::uint32_t*>(w2_trellis_bytes) +
           __builtin_amdgcn_readfirstlane(w2_expert_rates[expert].word_offset));

    const std::uint32_t nt_total = latent_dim >> 4u;
    const std::uint32_t nt = nb * 8u + wave;
    const std::uint32_t col = lane & 15u;
    const std::uint32_t half = lane >> 4u;

    auto run_k_m = [&](auto rate_tag, auto m_tag) {
        constexpr std::uint32_t kR = decltype(rate_tag)::value;
        constexpr std::uint32_t kM = decltype(m_tag)::value;
        const std::uint32_t rx = kR != 0u ? kR : rate_x2;
        const std::uint32_t kWords = 4u * rx;
        const std::uint32_t kBits = 128u * rx;
        const std::uint32_t base_bit = (lane * 4u * rx + (rx >> 1u) + kBits - 16u) % kBits;
        const std::uint32_t off = base_bit & 31u;
        const std::uint32_t i0 = base_bit >> 5u;
        const std::uint32_t i1 = (i0 + 1u) % kWords;
        const std::uint32_t i2 = (i0 + 2u) % kWords;
        const std::uint32_t kt_stride = nt_total * kWords;
        const std::uint32_t* tile_base = trellis_e + static_cast<std::size_t>(nt) * kWords;

        float accf[kM];
        #pragma unroll
        for (std::uint32_t m = 0u; m < kM; ++m) accf[m] = 0.0f;

        MoeTrellisRaw tw_cur = moe_load_exl3_raw<kR>(tile_base, lane, off, i0, i1, i2, rx);
        for (std::uint32_t g = 0u; g < groups; ++g) {
            std::int32_t acc[kM];
            #pragma unroll
            for (std::uint32_t m = 0u; m < kM; ++m) acc[m] = 0;
            const std::uint32_t* kt_ptr = tile_base + static_cast<std::size_t>(g * 8u) * kt_stride;
            #pragma unroll
            for (std::uint32_t s = 0u; s < 8u; ++s) {
                MoeTrellisRaw tw_next{};
                if (s < 7u) {
                    tw_next = moe_load_exl3_raw<kR>(
                        kt_ptr + static_cast<std::size_t>(s + 1u) * kt_stride,
                        lane, off, i0, i1, i2, rx);
                } else if (g + 1u < groups) {
                    tw_next = moe_load_exl3_raw<kR>(
                        kt_ptr + static_cast<std::size_t>(8u) * kt_stride,
                        lane, off, i0, i1, i2, rx);
                }
                const int32x2_t bw = moe_decode_exl3_from_raw<kR>(tw_cur, lane, off, i0, i1, rx);
                const std::uint32_t x_off = g * 128u + s * 16u + half * 8u;
                #pragma unroll
                for (std::uint32_t m = 0u; m < kM; ++m) {
                    const std::int8_t* xp = s_codes + static_cast<std::size_t>(m) * local_expert_hidden + x_off;
                    const std::int32_t x0 = *reinterpret_cast<const std::int32_t*>(xp);
                    const std::int32_t x1 = *reinterpret_cast<const std::int32_t*>(xp + 4u);
                    acc[m] = moe_sudot4(x0, bw[0], acc[m]);
                    acc[m] = moe_sudot4(x1, bw[1], acc[m]);
                }
                tw_cur = tw_next;
            }
            #pragma unroll
            for (std::uint32_t m = 0u; m < kM; ++m) {
                accf[m] += static_cast<float>(acc[m]) * s_scales[m * groups + g];
            }
        }
        #pragma unroll
        for (std::uint32_t m = 0u; m < kM; ++m) {
            accf[m] += __shfl_xor(accf[m], 16, 32);
            if (half == 0u) {
                s_y[m * 128u + wave * 16u + col] = accf[m] * ::shelf::quantization::exl3::kExl3Int8GridStep;
            }
        }
    };

    if constexpr (kMaxM == 2u) {
        if (m_cnt == 1u) run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 1u>{});
        else run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 2u>{});
    } else {
        if (m_cnt == 1u) run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 1u>{});
        else if (m_cnt == 2u) run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 2u>{});
        else if (m_cnt == 3u) run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 3u>{});
        else run_k_m(std::integral_constant<std::uint32_t, RateX2>{}, std::integral_constant<std::uint32_t, 4u>{});
    }
    __syncthreads();

    if (wave < m_cnt) {
        const std::uint32_t m = wave;
        const std::uint32_t d = lane * 4u;
        const std::uint32_t n_off = nb * 128u + d;
        float v0 = s_y[m * 128u + d + 0u];
        float v1 = s_y[m * 128u + d + 1u];
        float v2 = s_y[m * 128u + d + 2u];
        float v3 = s_y[m * 128u + d + 3u];
        ::shelf::kernel::exl3_detail::fwht128(v0, v1, v2, v3, lane);

        const std::uint16_t* svh2 = reinterpret_cast<const std::uint16_t*>(
            w2_svh_bytes + static_cast<std::uint64_t>(expert) * w2_svh_stride) + n_off;
        const uint2 sv_p = *reinterpret_cast<const uint2*>(svh2);
        const std::uint32_t b0 = f32_to_bf16_moe(v0 * kInvSqrt128 * fp16_bits_to_f32_moe(static_cast<std::uint16_t>(sv_p.x & 0xFFFFu))).data;
        const std::uint32_t b1 = f32_to_bf16_moe(v1 * kInvSqrt128 * fp16_bits_to_f32_moe(static_cast<std::uint16_t>(sv_p.x >> 16u))).data;
        const std::uint32_t b2 = f32_to_bf16_moe(v2 * kInvSqrt128 * fp16_bits_to_f32_moe(static_cast<std::uint16_t>(sv_p.y & 0xFFFFu))).data;
        const std::uint32_t b3 = f32_to_bf16_moe(v3 * kInvSqrt128 * fp16_bits_to_f32_moe(static_cast<std::uint16_t>(sv_p.y >> 16u))).data;
        const std::size_t assign = static_cast<std::size_t>(assigns[m]);
        *reinterpret_cast<uint2*>(moe_w2_compact + assign * latent_dim + n_off) =
            make_uint2(b0 | (b1 << 16u), b2 | (b3 << 16u));
    }
}

SHELF_M5_KERNEL_NS_END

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
    const std::uint32_t bias_flag = bias_space == RouterBiasSpace::Logit ? 1u : 0u;
    if (num_experts <= 512u && topk <= 32u) {
        SHELF_M5_LAUNCH(
            mistral5_router_sigmoid_topk_wave32_kernel, dim3(rows), dim3(32u), 0u, stream,
            router_logits, router_biases, topk_ids, topk_weights,
            num_experts, topk, routed_scale, bias_flag);
        return hipGetLastError();
    }
    SHELF_M5_LAUNCH(
        mistral5_router_sigmoid_topk_kernel, dim3(rows), dim3(256u), 0u, stream,
        router_logits, router_biases, topk_ids, topk_weights,
        num_experts, topk, routed_scale, bias_flag);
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

    SHELF_M5_LAUNCH(
        mistral5_moe_build_groups_parallel_kernel, dim3(1u), dim3(256u), 0u, stream,
        topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
        ws.moe_expert_group_begin, ws.moe_w1_row_index, ws.moe_token_slot_row,
        rows, topk, w1.num_experts, 0u, nullptr, nullptr, 0u);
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
        SHELF_M5_LAUNCH(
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
                SHELF_M5_LAUNCH(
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
                SHELF_M5_LAUNCH(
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
        SHELF_M5_LAUNCH(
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
        SHELF_M5_LAUNCH(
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
                SHELF_M5_LAUNCH(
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
                SHELF_M5_LAUNCH(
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
            SHELF_M5_LAUNCH(
                mistral5_moe_clamped_relu2_active_groups_kernel, agrid, dim3(256u), 0u, stream,
                ws.moe_w1_out, ws.moe_group_rows, ws.moe_group_count,
                local_expert_hidden, clamp_scale, inv_clamp);
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        }
        const dim3 grid2((w2.out_features + 7u) / 8u, group_cap, 1u);
        SHELF_M5_LAUNCH(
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
    SHELF_M5_LAUNCH(
        mistral5_moe_weighted_combine_kernel, cgrid, dim3(256u), 0u, stream,
        ws.moe_w2_out, ws.moe_token_slot_row, topk_weights, latent_acc, topk, latent_dim, 0u);
    return hipGetLastError();
}

static bool moe_exl3_fused_rate(const Exl3DeviceExpertPlane& plane) noexcept {
    if (plane.expert_rates != nullptr) return true;
    return plane.ka == 3u || (plane.ka == 4u && !plane.half);
}

__global__ void __launch_bounds__(256) mistral5_add_f32_to_bf16_kernel(
    bf16_t* __restrict__ dst,
    const float* __restrict__ src,
    std::size_t count) {
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    dst[idx] = f32_to_bf16_moe(bf16_to_f32_moe(dst[idx]) + src[idx]);
}

hipError_t launch_add_f32_to_bf16(
    bf16_t* dst,
    const float* src,
    std::size_t count,
    hipStream_t stream) {
    if (count == 0u) return hipSuccess;
    const dim3 grid(static_cast<std::uint32_t>((count + 255u) / 256u), 1u, 1u);
    hipLaunchKernelGGL(mistral5_add_f32_to_bf16_kernel, grid, dim3(256u), 0u, stream, dst, src, count);
    return hipGetLastError();
}

__global__ void __launch_bounds__(256) mistral5_moe_record_routing_stats_kernel(
    const std::int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    const std::int32_t* __restrict__ slot_map,
    std::uint64_t* __restrict__ profile_counts_dev,
    MoeRuntimeStats* __restrict__ stats_dev,
    std::uint32_t moe_layer_ordinal,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts) {
    __shared__ std::uint32_t s_cold_mask[32];
    const std::uint32_t tid = threadIdx.x;
    if (tid < 32u) s_cold_mask[tid] = 0u;
    __syncthreads();

    const std::uint32_t total = rows * topk;
    unsigned long long l_routes = 0ULL;
    unsigned long long l_hot_routes = 0ULL;
    unsigned long long l_weight = 0ULL;
    unsigned long long l_hot_weight = 0ULL;

    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t raw_e = static_cast<std::uint32_t>(topk_ids[idx]);
        if (raw_e >= num_experts) continue;
        if (profile_counts_dev != nullptr) {
            atomicAdd(reinterpret_cast<unsigned long long*>(
                &profile_counts_dev[static_cast<std::size_t>(moe_layer_ordinal) * num_experts + raw_e]), 1ULL);
        }
        if (stats_dev != nullptr) {
            const float w = topk_weights[idx];
            const unsigned long long wu = (w > 0.0f) ? static_cast<unsigned long long>(w * 1000000.0f + 0.5f) : 0ULL;
            const bool is_hot = (slot_map == nullptr) ? true : (slot_map[raw_e] >= 0);
            l_routes += 1ULL;
            l_weight += wu;
            if (is_hot) {
                l_hot_routes += 1ULL;
                l_hot_weight += wu;
            } else if (raw_e < 1024u) {
                atomicOr(&s_cold_mask[raw_e >> 5u], 1u << (raw_e & 31u));
            }
        }
    }
    __syncthreads();

    if (stats_dev != nullptr) {
        const bool is_dec = (rows < 17u);
        if (l_routes > 0ULL) {
            atomicAdd(reinterpret_cast<unsigned long long*>(is_dec ? &stats_dev->dec_routes : &stats_dev->pf_routes), l_routes);
            atomicAdd(reinterpret_cast<unsigned long long*>(is_dec ? &stats_dev->dec_hot_routes : &stats_dev->pf_hot_routes), l_hot_routes);
            atomicAdd(reinterpret_cast<unsigned long long*>(is_dec ? &stats_dev->dec_weight_u64 : &stats_dev->pf_weight_u64), l_weight);
            atomicAdd(reinterpret_cast<unsigned long long*>(is_dec ? &stats_dev->dec_hot_weight_u64 : &stats_dev->pf_hot_weight_u64), l_hot_weight);
        }
        if (tid == 0u) {
            unsigned long long cold_u = 0ULL;
            for (std::uint32_t i = 0u; i < 32u; ++i) {
                cold_u += static_cast<unsigned long long>(__popc(s_cold_mask[i]));
            }
            atomicAdd(reinterpret_cast<unsigned long long*>(is_dec ? &stats_dev->dec_cold_unique : &stats_dev->pf_cold_unique), cold_u);
            atomicAdd(reinterpret_cast<unsigned long long*>(is_dec ? &stats_dev->dec_tokens : &stats_dev->pf_tokens), static_cast<unsigned long long>(rows));
            atomicAdd(reinterpret_cast<unsigned long long*>(is_dec ? &stats_dev->dec_calls : &stats_dev->pf_calls), 1ULL);
        }
    }
}

hipError_t launch_moe_record_routing_stats(
    const std::int32_t* topk_ids,
    const float* topk_weights,
    const std::int32_t* slot_map,
    std::uint64_t* profile_counts_dev,
    MoeRuntimeStats* stats_dev,
    std::uint32_t moe_layer_ordinal,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts,
    hipStream_t stream) {
    if (rows == 0u || topk == 0u || (profile_counts_dev == nullptr && stats_dev == nullptr)) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_moe_record_routing_stats_kernel, dim3(1u), dim3(256u), 0u, stream,
        topk_ids, topk_weights, slot_map, profile_counts_dev, stats_dev,
        moe_layer_ordinal, rows, topk, num_experts);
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
    hipStream_t stream,
    std::uint32_t expert_offset,
    const std::int32_t* split_slots,
    bool accumulate,
    const std::int32_t* slot_map,
    bool select_cold) {
    if (rows == 0u || topk == 0u) return hipSuccess;
    if (w1.num_experts == 0u) {
        if (accumulate) return hipSuccess;
        return hipMemsetAsync(latent_acc, 0, static_cast<std::size_t>(rows) * latent_dim * sizeof(bf16_t), stream);
    }
    const std::uint32_t group_cap = moe_max_group_capacity(rows, topk, w1.num_experts);
    if (rows > ws.max_batch_rows || group_cap > ws.moe_group_capacity || group_cap > 65535u ||
        w1.num_experts != w2.num_experts || w1.num_experts > 1024u || topk > 256u ||
        w1.out_features != local_expert_hidden || w1.in_features != latent_dim ||
        w2.out_features != latent_dim || w2.in_features != local_expert_hidden) {
        return hipErrorInvalidValue;
    }
    if (w1.padded_out != local_expert_hidden || w1.padded_in != latent_dim ||
        w2.padded_out != latent_dim || w2.padded_in != local_expert_hidden) {
        return hipErrorNotSupported;
    }
    const std::uint32_t row_capacity = group_cap * 16u;
    const std::size_t assign_total = static_cast<std::size_t>(rows) * topk;
    const std::size_t w2_codes_bytes = (assign_total * local_expert_hidden + 255u) & ~std::size_t{255u};
    const std::size_t w2_scales_bytes = assign_total * (local_expert_hidden >> 7u) * sizeof(float);
    const std::size_t w1_out_bytes = static_cast<std::size_t>(row_capacity) * local_expert_hidden * sizeof(bf16_t);
    const bool use_dense_prefill =
        rows >= 17u && assign_total <= 65535u &&
        latent_dim >= 128u && local_expert_hidden >= 128u &&
        (latent_dim % 128u) == 0u && (local_expert_hidden % 128u) == 0u &&
        moe_exl3_fused_rate(w1) && moe_exl3_fused_rate(w2) &&
        ws.exl3_moe_act_codes != nullptr &&
        ws.exl3_moe_act_scales != nullptr &&
        w1.padded_in <= ws.exl3_moe_max_k &&
        w2.padded_in <= ws.exl3_moe_max_k &&
        (w2_codes_bytes + w2_scales_bytes <= w1_out_bytes) &&
        ((reinterpret_cast<std::uintptr_t>(latent_in) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.exl3_moe_act_codes) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.moe_w1_out) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.moe_w2_out) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w1.suh) | w1.suh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w1.svh) | w1.svh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w2.suh) | w2.suh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w2.svh) | w2.svh_batch_stride_bytes) & 7u) == 0u);

    if (use_dense_prefill) {
        const std::uint64_t k_max = w1.num_experts < assign_total ? static_cast<std::uint64_t>(w1.num_experts) : assign_total;
        const std::uint32_t chunk_cap = std::min<std::uint32_t>(
            group_cap, static_cast<std::uint32_t>((31ull * k_max + assign_total) / 32ull));
        SHELF_M5_LAUNCH(
            mistral5_moe_build_prefill_chunks_kernel, dim3(1u), dim3(256u), 0u, stream,
            topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
            ws.moe_w1_row_index, ws.moe_token_slot_row,
            rows, topk, w1.num_experts, expert_offset, split_slots,
            slot_map, select_cold ? 1u : 0u);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;

        const std::uint32_t w1_k_chunks = w1.padded_in >> 7u;
        const std::uint32_t prerot_threads = std::min<std::uint32_t>(w1_k_chunks, 8u) * 32u;
        SHELF_M5_LAUNCH(
            mistral5_moe_exl3_prerot_w1_dense_kernel,
            dim3(static_cast<std::uint32_t>(assign_total)), dim3(prerot_threads), 0u, stream,
            latent_in, w1.suh, ws.moe_w1_row_index,
            ws.exl3_moe_act_codes, ws.exl3_moe_act_scales,
            static_cast<std::uint32_t>(assign_total), w1.padded_in, w1.suh_batch_stride_bytes);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        std::uint8_t* w2_codes = reinterpret_cast<std::uint8_t*>(ws.moe_w1_out);
        float* w2_scales = reinterpret_cast<float*>(w2_codes + w2_codes_bytes);
        const std::uint32_t r1 = w1.expert_rates != nullptr ? 0u : (2u * w1.ka + (w1.half ? 1u : 0u));
        const std::uint32_t r2 = w2.expert_rates != nullptr ? 0u : (2u * w2.ka + (w2.half ? 1u : 0u));
        const float inv_clamp = 1.0f / clamp_scale;

        const dim3 g1(w1.padded_out >> 7u, chunk_cap, 1u);
        auto launch_pf_w1 = [&](auto rate_tag) -> hipError_t {
            constexpr std::uint32_t kRate = decltype(rate_tag)::value;
            SHELF_M5_LAUNCH(
                (mistral5_moe_exl3_prefill_gemm_kernel<kRate, true>),
                g1, dim3(256u), 0u, stream,
                reinterpret_cast<const std::uint8_t*>(w1.trellis),
                reinterpret_cast<const std::uint8_t*>(w1.svh),
                w1.expert_rates, w1.trellis_batch_stride_bytes, w1.svh_batch_stride_bytes,
                ws.exl3_moe_act_codes, ws.exl3_moe_act_scales,
                ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                reinterpret_cast<const std::uint8_t*>(w2.suh), w2.suh_batch_stride_bytes,
                w2_codes, w2_scales, nullptr,
                w1.padded_out, w1.padded_in, clamp_scale, inv_clamp);
            return hipGetLastError();
        };
        if (r1 == 6u) err = launch_pf_w1(std::integral_constant<std::uint32_t, 6u>{});
        else if (r1 == 7u) err = launch_pf_w1(std::integral_constant<std::uint32_t, 7u>{});
        else if (r1 == 8u) err = launch_pf_w1(std::integral_constant<std::uint32_t, 8u>{});
        else err = launch_pf_w1(std::integral_constant<std::uint32_t, 0u>{});
        if (err != hipSuccess) return err;

        const dim3 g2(w2.padded_out >> 7u, chunk_cap, 1u);
        auto launch_pf_w2 = [&](auto rate_tag) -> hipError_t {
            constexpr std::uint32_t kRate = decltype(rate_tag)::value;
            SHELF_M5_LAUNCH(
                (mistral5_moe_exl3_prefill_gemm_kernel<kRate, false>),
                g2, dim3(256u), 0u, stream,
                reinterpret_cast<const std::uint8_t*>(w2.trellis),
                reinterpret_cast<const std::uint8_t*>(w2.svh),
                w2.expert_rates, w2.trellis_batch_stride_bytes, w2.svh_batch_stride_bytes,
                w2_codes, w2_scales,
                ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                nullptr, 0u, nullptr, nullptr, ws.moe_w2_out,
                w2.padded_out, w2.padded_in, clamp_scale, inv_clamp);
            return hipGetLastError();
        };
        if (r2 == 7u) err = launch_pf_w2(std::integral_constant<std::uint32_t, 7u>{});
        else if (r2 == 6u) err = launch_pf_w2(std::integral_constant<std::uint32_t, 6u>{});
        else if (r2 == 8u) err = launch_pf_w2(std::integral_constant<std::uint32_t, 8u>{});
        else err = launch_pf_w2(std::integral_constant<std::uint32_t, 0u>{});
        if (err != hipSuccess) return err;

        const dim3 cgrid((latent_dim + 255u) / 256u, rows, 1u);
        SHELF_M5_LAUNCH(
            mistral5_moe_weighted_combine_kernel, cgrid, dim3(256u), 0u, stream,
            ws.moe_w2_out, ws.moe_token_slot_row, topk_weights, latent_acc, topk, latent_dim,
            accumulate ? 1u : 0u);
        return hipGetLastError();
    }

    SHELF_M5_LAUNCH(
        mistral5_moe_build_groups_parallel_kernel, dim3(1u), dim3(256u), 0u, stream,
        topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
        ws.moe_expert_group_begin, ws.moe_w1_row_index, ws.moe_token_slot_row,
        rows, topk, w1.num_experts, expert_offset, split_slots,
        slot_map, select_cold ? 1u : 0u);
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
        SHELF_M5_LAUNCH(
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
        SHELF_M5_LAUNCH(
            mistral5_moe_clamped_relu2_active_groups_kernel, agrid, dim3(256u), 0u, stream,
            ws.moe_w1_out, ws.moe_group_rows, ws.moe_group_count,
            local_expert_hidden, clamp_scale, 1.0f / clamp_scale);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    err = kernel::launch_gemm_exl3_int8_grouped(args2, stream);
    if (err != hipSuccess) return err;

    const dim3 cgrid((latent_dim + 255u) / 256u, rows, 1u);
    SHELF_M5_LAUNCH(
        mistral5_moe_weighted_combine_kernel, cgrid, dim3(256u), 0u, stream,
        ws.moe_w2_out, ws.moe_token_slot_row, topk_weights, latent_acc, topk, latent_dim,
        accumulate ? 1u : 0u);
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
    if (rows > 16u || latent_dim == 0u || local_expert_hidden == 0u ||
        latent_dim > 4096u || local_expert_hidden > 4096u ||
        !moe_exl3_fused_rate(w1) || !moe_exl3_fused_rate(w2) ||
        (latent_dim % 128u) != 0u || (local_expert_hidden % 128u) != 0u ||
        rows > ws.max_batch_rows || assign_total > max_compact_rows || assign_total > 4096u ||
        w1.num_experts != w2.num_experts || w1.num_experts > 1024u || topk > w1.num_experts || topk > 256u ||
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

    const bool can_group_decode =
        rows >= 2u && ws.moe_group_expert != nullptr && ws.moe_group_rows != nullptr &&
        ws.moe_group_count != nullptr && ws.moe_w1_row_index != nullptr &&
        ((reinterpret_cast<std::uintptr_t>(latent_in) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.moe_w1_out) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.moe_w2_out) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w1.suh) | w1.suh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w1.svh) | w1.svh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w2.suh) | w2.suh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w2.svh) | w2.svh_batch_stride_bytes) & 7u) == 0u);

    if (can_group_decode) {
        const std::uint64_t k_max = w1.num_experts < assign_total ? static_cast<std::uint64_t>(w1.num_experts) : assign_total;
        const std::uint32_t max_m = std::min<std::uint32_t>(4u, rows);
        const std::uint32_t max_chunks = static_cast<std::uint32_t>(((max_m - 1u) * k_max + assign_total) / max_m);
        const std::size_t w1_smem =
            static_cast<std::size_t>(max_m) * latent_dim +
            static_cast<std::size_t>(max_m) * (latent_dim >> 7u) * sizeof(float) +
            static_cast<std::size_t>(max_m) * 128u * sizeof(float);
        const std::size_t w2_smem =
            static_cast<std::size_t>(max_m) * local_expert_hidden +
            static_cast<std::size_t>(max_m) * (local_expert_hidden >> 7u) * sizeof(float) +
            static_cast<std::size_t>(max_m) * 128u * sizeof(float);
        if (max_chunks <= ws.moe_group_capacity &&
            static_cast<std::size_t>(max_chunks) * 4u <= max_compact_rows &&
            w1_smem <= 56u * 1024u && w2_smem <= 56u * 1024u) {
            SHELF_M5_LAUNCH(
                mistral5_moe_decode_group_small_kernel, dim3(1u), dim3(256u), 0u, stream,
                topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                ws.moe_w1_row_index, rows, topk, w1.num_experts);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;

            const bool use_prerot_w1 =
                (local_expert_hidden >> 7u) >= 4u &&
                ws.exl3_moe_act_codes != nullptr && ws.exl3_moe_act_scales != nullptr &&
                latent_dim <= ws.exl3_moe_max_k &&
                ((reinterpret_cast<std::uintptr_t>(ws.exl3_moe_act_codes) & 15u) == 0u) &&
                static_cast<std::size_t>(max_chunks) * max_m <= max_compact_rows;
            std::int8_t* pre_codes = use_prerot_w1 ? reinterpret_cast<std::int8_t*>(ws.exl3_moe_act_codes) : nullptr;
            float* pre_scales = use_prerot_w1 ? ws.exl3_moe_act_scales : nullptr;
            if (use_prerot_w1) {
                SHELF_M5_LAUNCH(
                    mistral5_moe_exl3_prerot_w1_grouped_kernel,
                    dim3(max_chunks), dim3(256u), 0u, stream,
                    reinterpret_cast<const std::uint8_t*>(w1.suh), w1.suh_batch_stride_bytes,
                    latent_in, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                    ws.moe_w1_row_index, pre_codes, pre_scales, latent_dim, max_m);
                err = hipGetLastError();
                if (err != hipSuccess) return err;
            }

            const dim3 g1(local_expert_hidden >> 7u, max_chunks, 1u);
            auto launch_gw1 = [&](auto rate_tag) -> hipError_t {
                constexpr std::uint32_t kRate = decltype(rate_tag)::value;
                if (max_m <= 2u) {
                    SHELF_M5_LAUNCH(
                        (mistral5_moe_exl3_w1_grouped_decode_kernel<kRate, 2u>),
                        g1, dim3(256u), w1_smem, stream,
                        reinterpret_cast<const std::uint8_t*>(w1.trellis),
                        reinterpret_cast<const std::uint8_t*>(w1.suh),
                        reinterpret_cast<const std::uint8_t*>(w1.svh),
                        w1.expert_rates, w1.trellis_batch_stride_bytes,
                        w1.suh_batch_stride_bytes, w1.svh_batch_stride_bytes,
                        reinterpret_cast<const std::uint8_t*>(w2.suh), w2.suh_batch_stride_bytes,
                        latent_in, pre_codes, pre_scales,
                        ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                        ws.moe_w1_row_index, w2_codes, w2_scales,
                        latent_dim, local_expert_hidden, max_m, clamp_scale, inv_clamp);
                } else {
                    SHELF_M5_LAUNCH(
                        (mistral5_moe_exl3_w1_grouped_decode_kernel<kRate, 4u>),
                        g1, dim3(256u), w1_smem, stream,
                        reinterpret_cast<const std::uint8_t*>(w1.trellis),
                        reinterpret_cast<const std::uint8_t*>(w1.suh),
                        reinterpret_cast<const std::uint8_t*>(w1.svh),
                        w1.expert_rates, w1.trellis_batch_stride_bytes,
                        w1.suh_batch_stride_bytes, w1.svh_batch_stride_bytes,
                        reinterpret_cast<const std::uint8_t*>(w2.suh), w2.suh_batch_stride_bytes,
                        latent_in, pre_codes, pre_scales,
                        ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                        ws.moe_w1_row_index, w2_codes, w2_scales,
                        latent_dim, local_expert_hidden, max_m, clamp_scale, inv_clamp);
                }
                return hipGetLastError();
            };
            if (r1 == 6u) err = launch_gw1(std::integral_constant<std::uint32_t, 6u>{});
            else if (r1 == 7u) err = launch_gw1(std::integral_constant<std::uint32_t, 7u>{});
            else if (r1 == 8u) err = launch_gw1(std::integral_constant<std::uint32_t, 8u>{});
            else err = launch_gw1(std::integral_constant<std::uint32_t, 0u>{});
            if (err != hipSuccess) return err;

            const std::uint32_t w2_num_nb = latent_dim >> 7u;
            const dim3 g2(w2_num_nb, max_chunks, 1u);
            auto launch_gw2 = [&](auto rate_tag) -> hipError_t {
                constexpr std::uint32_t kRate = decltype(rate_tag)::value;
                if (max_m <= 2u) {
                    SHELF_M5_LAUNCH(
                        (mistral5_moe_exl3_w2_grouped_decode_kernel<kRate, 2u>),
                        g2, dim3(256u), w2_smem, stream,
                        reinterpret_cast<const std::uint8_t*>(w2.trellis),
                        reinterpret_cast<const std::uint8_t*>(w2.svh),
                        w2.expert_rates, w2.trellis_batch_stride_bytes, w2.svh_batch_stride_bytes,
                        w2_codes, w2_scales,
                        ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                        ws.moe_w1_row_index, ws.moe_w2_out,
                        local_expert_hidden, latent_dim, max_m);
                } else {
                    SHELF_M5_LAUNCH(
                        (mistral5_moe_exl3_w2_grouped_decode_kernel<kRate, 4u>),
                        g2, dim3(256u), w2_smem, stream,
                        reinterpret_cast<const std::uint8_t*>(w2.trellis),
                        reinterpret_cast<const std::uint8_t*>(w2.svh),
                        w2.expert_rates, w2.trellis_batch_stride_bytes, w2.svh_batch_stride_bytes,
                        w2_codes, w2_scales,
                        ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                        ws.moe_w1_row_index, ws.moe_w2_out,
                        local_expert_hidden, latent_dim, max_m);
                }
                return hipGetLastError();
            };
            if (r2 == 7u) err = launch_gw2(std::integral_constant<std::uint32_t, 7u>{});
            else if (r2 == 6u) err = launch_gw2(std::integral_constant<std::uint32_t, 6u>{});
            else if (r2 == 8u) err = launch_gw2(std::integral_constant<std::uint32_t, 8u>{});
            else err = launch_gw2(std::integral_constant<std::uint32_t, 0u>{});
            if (err != hipSuccess) return err;

            if (skip_combine) return hipSuccess;
            const dim3 cg((latent_dim + 255u) / 256u, rows, 1u);
            SHELF_M5_LAUNCH(
                mistral5_moe_weighted_combine_compact_kernel, cg, dim3(256u), 0u, stream,
                ws.moe_w2_out, topk_weights, latent_acc, topk, latent_dim);
            return hipGetLastError();
        }
    }

    if (rows > 4u) {
        return hipErrorNotSupported;
    }

    const dim3 g1(local_expert_hidden >> 7u, topk, rows);
    auto launch_w1 = [&](auto rate_tag) -> hipError_t {
        constexpr std::uint32_t kRate = decltype(rate_tag)::value;
        SHELF_M5_LAUNCH(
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

    const std::uint32_t w2_num_nb = latent_dim >> 7u;
    const std::uint32_t w2_groups = local_expert_hidden >> 7u;
    const std::uint32_t w2_split_k =
        (rows == 1u && w2_groups >= 8u && w2_num_nb * topk <= 80u &&
         ws.exl3_yprime != nullptr && ws.exl3_decode_ctl != nullptr &&
         (reinterpret_cast<std::uintptr_t>(ws.exl3_yprime) & 15u) == 0u &&
         ((reinterpret_cast<std::uintptr_t>(w2.svh) | w2.svh_batch_stride_bytes) & 7u) == 0u &&
         ((reinterpret_cast<std::uintptr_t>(ws.moe_w2_out) & 7u) == 0u) &&
         static_cast<std::uint64_t>(w2_num_nb) * topk <= ws.exl3_decode_ctl_words &&
         static_cast<std::size_t>(w2_num_nb) * topk * 2u * 128u <= ws.exl3_yprime_floats)
            ? 2u
            : 1u;

    if (w2_split_k > 1u) {
        const std::uint32_t gps = (w2_groups + w2_split_k - 1u) / w2_split_k;
        const std::size_t sk_smem = static_cast<std::size_t>(gps) * (128u + sizeof(float));
        const dim3 g2_sk(w2_num_nb, topk, w2_split_k);
        auto launch_w2_sk = [&](auto rate_tag) -> hipError_t {
            constexpr std::uint32_t kRate = decltype(rate_tag)::value;
            SHELF_M5_LAUNCH(
                (mistral5_moe_exl3_w2_splitk_kernel<kRate>),
                g2_sk, dim3(256u), sk_smem, stream,
                reinterpret_cast<const std::uint8_t*>(w2.trellis),
                reinterpret_cast<const std::uint8_t*>(w2.svh),
                w2.expert_rates,
                w2.trellis_batch_stride_bytes,
                w2.svh_batch_stride_bytes,
                w2_codes, w2_scales, topk_ids, ws.moe_w2_out,
                ws.exl3_yprime, ws.exl3_decode_ctl,
                w2.num_experts, local_expert_hidden, latent_dim,
                w2_split_k, gps);
            return hipGetLastError();
        };
        if (r2 == 7u) err = launch_w2_sk(std::integral_constant<std::uint32_t, 7u>{});
        else if (r2 == 6u) err = launch_w2_sk(std::integral_constant<std::uint32_t, 6u>{});
        else if (r2 == 8u) err = launch_w2_sk(std::integral_constant<std::uint32_t, 8u>{});
        else err = launch_w2_sk(std::integral_constant<std::uint32_t, 0u>{});
        if (err != hipSuccess) return err;
    } else {
        const dim3 g2(w2_num_nb, topk, rows);
        auto launch_w2 = [&](auto rate_tag) -> hipError_t {
            constexpr std::uint32_t kRate = decltype(rate_tag)::value;
            SHELF_M5_LAUNCH(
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
    }

    if (skip_combine) return hipSuccess;
    const dim3 cg((latent_dim + 255u) / 256u, rows, 1u);
    SHELF_M5_LAUNCH(
        mistral5_moe_weighted_combine_compact_kernel, cg, dim3(256u), 0u, stream,
        ws.moe_w2_out, topk_weights, latent_acc, topk, latent_dim);
    return hipGetLastError();
}

__global__ void __launch_bounds__(256) mistral5_moe_decode_group_small_offload_kernel(
    const std::int32_t* __restrict__ topk_ids,
    std::uint32_t* __restrict__ chunk_expert,
    std::uint32_t* __restrict__ chunk_rows,
    std::uint32_t* __restrict__ chunk_count,
    std::int32_t* __restrict__ chunk_packed_assigns,
    std::int32_t* __restrict__ token_slot_active,
    std::uint32_t rows,
    std::uint32_t topk,
    std::uint32_t num_experts,
    std::uint32_t expert_offset,
    const std::int32_t* __restrict__ slot_map,
    std::uint32_t select_cold) {
    __shared__ std::uint32_t s_cnt[1024];
    __shared__ std::uint32_t s_cbegin[1024];
    __shared__ std::uint32_t s_off[1024];
    __shared__ std::uint32_t s_wsum[8];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        s_cnt[e] = 0u;
        s_off[e] = 0u;
    }
    const std::uint32_t total = rows * topk;
    for (std::uint32_t idx = tid; idx < total; idx += 256u) { token_slot_active[idx] = -1; }
    __syncthreads();
    const std::uint32_t width = min(rows, 4u);
    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t raw_e = static_cast<std::uint32_t>(topk_ids[idx]);
        const std::int32_t e = mistral5_map_expert_slot(raw_e, num_experts, expert_offset, nullptr, slot_map, select_cold);
        if (e >= 0) atomicAdd(&s_cnt[static_cast<std::uint32_t>(e)], 1u);
    }
    __syncthreads();

    std::uint32_t c_loc[4];
    std::uint32_t loc_sum = 0u;
    #pragma unroll
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const std::uint32_t e = tid * 4u + q;
        const std::uint32_t nc = (e < num_experts) ? ((s_cnt[e] + width - 1u) / width) : 0u;
        c_loc[q] = nc;
        loc_sum += nc;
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
        if (lane == 7u) *chunk_count = v;
    }
    __syncthreads();

    const std::uint32_t wave_excl = wave > 0u ? s_wsum[wave - 1u] : 0u;
    std::uint32_t base = wave_excl + (w_inc - loc_sum);
    #pragma unroll
    for (std::uint32_t q = 0u; q < 4u; ++q) {
        const std::uint32_t e = tid * 4u + q;
        if (e < num_experts) {
            s_cbegin[e] = base;
            base += c_loc[q];
        }
    }
    __syncthreads();

    for (std::uint32_t e = tid; e < num_experts; e += 256u) {
        const std::uint32_t cnt = s_cnt[e];
        if (cnt == 0u) continue;
        const std::uint32_t c0 = s_cbegin[e];
        const std::uint32_t nc = (cnt + width - 1u) / width;
        for (std::uint32_t ci = 0u; ci < nc; ++ci) {
            chunk_expert[c0 + ci] = e;
            const std::uint32_t rem = cnt - ci * width;
            chunk_rows[c0 + ci] = min(rem, width);
        }
    }
    __syncthreads();

    for (std::uint32_t idx = tid; idx < total; idx += 256u) {
        const std::uint32_t raw_e = static_cast<std::uint32_t>(topk_ids[idx]);
        const std::int32_t e = mistral5_map_expert_slot(raw_e, num_experts, expert_offset, nullptr, slot_map, select_cold);
        if (e < 0) continue;
        const std::uint32_t ue = static_cast<std::uint32_t>(e);
        const std::uint32_t pos = atomicAdd(&s_off[ue], 1u);
        const std::uint32_t slot = (s_cbegin[ue] + pos / width) * 4u + pos % width;
        chunk_packed_assigns[slot] = static_cast<std::int32_t>((idx << 4u) | (idx / topk));
        token_slot_active[idx] = 1;
    }
}

__global__ void __launch_bounds__(256) mistral5_moe_weighted_combine_compact_offload_kernel(
    const bf16_t* __restrict__ moe_w2_compact,
    const std::int32_t* __restrict__ token_slot_active,
    const float* __restrict__ topk_weights,
    bf16_t* __restrict__ latent_acc,
    std::uint32_t topk,
    std::uint32_t latent_dim,
    std::uint32_t accumulate) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= latent_dim) return;
    const float* w_row = topk_weights + static_cast<std::size_t>(row) * topk;
    const std::size_t slot_base = static_cast<std::size_t>(row) * topk;
    const std::size_t out_idx = static_cast<std::size_t>(row) * latent_dim + d;
    float acc = accumulate ? bf16_to_f32_moe(latent_acc[out_idx]) : 0.0f;
    for (std::uint32_t k = 0u; k < topk; ++k) {
        if (token_slot_active[slot_base + k] < 0) continue;
        acc += w_row[k] * bf16_to_f32_moe(moe_w2_compact[(slot_base + k) * latent_dim + d]);
    }
    latent_acc[out_idx] = f32_to_bf16_moe(acc);
}

hipError_t launch_moe_routed_exl3_mk_offload_forward(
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
    std::uint32_t expert_offset,
    const std::int32_t* slot_map,
    bool select_cold,
    bool accumulate,
    hipStream_t stream) {
    if (rows == 0u || topk == 0u) return hipSuccess;
    const std::size_t assign_total = static_cast<std::size_t>(rows) * topk;
    const std::size_t max_compact_rows = static_cast<std::size_t>(ws.moe_group_capacity) * 16u;
    if (rows < 2u || rows > 16u || ws.moe_token_slot_row == nullptr || latent_dim == 0u || local_expert_hidden == 0u ||
        latent_dim > 4096u || local_expert_hidden > 4096u ||
        !moe_exl3_fused_rate(w1) || !moe_exl3_fused_rate(w2) ||
        (latent_dim % 128u) != 0u || (local_expert_hidden % 128u) != 0u ||
        rows > ws.max_batch_rows || assign_total > max_compact_rows || assign_total > 4096u ||
        w1.num_experts != w2.num_experts || w1.num_experts > 1024u || topk > 256u ||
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

    const bool can_group_decode =
        rows >= 2u && ws.moe_group_expert != nullptr && ws.moe_group_rows != nullptr &&
        ws.moe_group_count != nullptr && ws.moe_w1_row_index != nullptr &&
        ((reinterpret_cast<std::uintptr_t>(latent_in) & 7u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.moe_w1_out) & 15u) == 0u) &&
        ((reinterpret_cast<std::uintptr_t>(ws.moe_w2_out) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w1.suh) | w1.suh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w1.svh) | w1.svh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w2.suh) | w2.suh_batch_stride_bytes) & 7u) == 0u) &&
        (((reinterpret_cast<std::uintptr_t>(w2.svh) | w2.svh_batch_stride_bytes) & 7u) == 0u);

    if (can_group_decode) {
        const std::uint64_t k_max = w1.num_experts < assign_total ? static_cast<std::uint64_t>(w1.num_experts) : assign_total;
        const std::uint32_t max_m = std::min<std::uint32_t>(4u, rows);
        const std::uint32_t max_chunks = static_cast<std::uint32_t>(((max_m - 1u) * k_max + assign_total) / max_m);
        const std::size_t w1_smem =
            static_cast<std::size_t>(max_m) * latent_dim +
            static_cast<std::size_t>(max_m) * (latent_dim >> 7u) * sizeof(float) +
            static_cast<std::size_t>(max_m) * 128u * sizeof(float);
        const std::size_t w2_smem =
            static_cast<std::size_t>(max_m) * local_expert_hidden +
            static_cast<std::size_t>(max_m) * (local_expert_hidden >> 7u) * sizeof(float) +
            static_cast<std::size_t>(max_m) * 128u * sizeof(float);
        if (max_chunks <= ws.moe_group_capacity &&
            static_cast<std::size_t>(max_chunks) * 4u <= max_compact_rows &&
            w1_smem <= 56u * 1024u && w2_smem <= 56u * 1024u) {
            hipLaunchKernelGGL(
                mistral5_moe_decode_group_small_offload_kernel, dim3(1u), dim3(256u), 0u, stream,
                topk_ids, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                ws.moe_w1_row_index, ws.moe_token_slot_row, rows, topk, w1.num_experts, expert_offset, slot_map, select_cold ? 1u : 0u);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;

            const bool use_prerot_w1 =
                (local_expert_hidden >> 7u) >= 4u &&
                ws.exl3_moe_act_codes != nullptr && ws.exl3_moe_act_scales != nullptr &&
                latent_dim <= ws.exl3_moe_max_k &&
                ((reinterpret_cast<std::uintptr_t>(ws.exl3_moe_act_codes) & 15u) == 0u) &&
                static_cast<std::size_t>(max_chunks) * max_m <= max_compact_rows;
            std::int8_t* pre_codes = use_prerot_w1 ? reinterpret_cast<std::int8_t*>(ws.exl3_moe_act_codes) : nullptr;
            float* pre_scales = use_prerot_w1 ? ws.exl3_moe_act_scales : nullptr;
            if (use_prerot_w1) {
                hipLaunchKernelGGL(
                    mistral5_moe_exl3_prerot_w1_grouped_kernel,
                    dim3(max_chunks), dim3(256u), 0u, stream,
                    reinterpret_cast<const std::uint8_t*>(w1.suh), w1.suh_batch_stride_bytes,
                    latent_in, ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                    ws.moe_w1_row_index, pre_codes, pre_scales, latent_dim, max_m);
                err = hipGetLastError();
                if (err != hipSuccess) return err;
            }

            const dim3 g1(local_expert_hidden >> 7u, max_chunks, 1u);
            auto launch_gw1 = [&](auto rate_tag) -> hipError_t {
                constexpr std::uint32_t kRate = decltype(rate_tag)::value;
                if (max_m <= 2u) {
                    hipLaunchKernelGGL(
                        (mistral5_moe_exl3_w1_grouped_decode_kernel<kRate, 2u>),
                        g1, dim3(256u), w1_smem, stream,
                        reinterpret_cast<const std::uint8_t*>(w1.trellis),
                        reinterpret_cast<const std::uint8_t*>(w1.suh),
                        reinterpret_cast<const std::uint8_t*>(w1.svh),
                        w1.expert_rates, w1.trellis_batch_stride_bytes,
                        w1.suh_batch_stride_bytes, w1.svh_batch_stride_bytes,
                        reinterpret_cast<const std::uint8_t*>(w2.suh), w2.suh_batch_stride_bytes,
                        latent_in, pre_codes, pre_scales,
                        ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                        ws.moe_w1_row_index, w2_codes, w2_scales,
                        latent_dim, local_expert_hidden, max_m, clamp_scale, inv_clamp);
                } else {
                    hipLaunchKernelGGL(
                        (mistral5_moe_exl3_w1_grouped_decode_kernel<kRate, 4u>),
                        g1, dim3(256u), w1_smem, stream,
                        reinterpret_cast<const std::uint8_t*>(w1.trellis),
                        reinterpret_cast<const std::uint8_t*>(w1.suh),
                        reinterpret_cast<const std::uint8_t*>(w1.svh),
                        w1.expert_rates, w1.trellis_batch_stride_bytes,
                        w1.suh_batch_stride_bytes, w1.svh_batch_stride_bytes,
                        reinterpret_cast<const std::uint8_t*>(w2.suh), w2.suh_batch_stride_bytes,
                        latent_in, pre_codes, pre_scales,
                        ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                        ws.moe_w1_row_index, w2_codes, w2_scales,
                        latent_dim, local_expert_hidden, max_m, clamp_scale, inv_clamp);
                }
                return hipGetLastError();
            };
            if (r1 == 6u) err = launch_gw1(std::integral_constant<std::uint32_t, 6u>{});
            else if (r1 == 7u) err = launch_gw1(std::integral_constant<std::uint32_t, 7u>{});
            else if (r1 == 8u) err = launch_gw1(std::integral_constant<std::uint32_t, 8u>{});
            else err = launch_gw1(std::integral_constant<std::uint32_t, 0u>{});
            if (err != hipSuccess) return err;

            const std::uint32_t w2_num_nb = latent_dim >> 7u;
            const dim3 g2(w2_num_nb, max_chunks, 1u);
            auto launch_gw2 = [&](auto rate_tag) -> hipError_t {
                constexpr std::uint32_t kRate = decltype(rate_tag)::value;
                if (max_m <= 2u) {
                    hipLaunchKernelGGL(
                        (mistral5_moe_exl3_w2_grouped_decode_kernel<kRate, 2u>),
                        g2, dim3(256u), w2_smem, stream,
                        reinterpret_cast<const std::uint8_t*>(w2.trellis),
                        reinterpret_cast<const std::uint8_t*>(w2.svh),
                        w2.expert_rates, w2.trellis_batch_stride_bytes, w2.svh_batch_stride_bytes,
                        w2_codes, w2_scales,
                        ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                        ws.moe_w1_row_index, ws.moe_w2_out,
                        local_expert_hidden, latent_dim, max_m);
                } else {
                    hipLaunchKernelGGL(
                        (mistral5_moe_exl3_w2_grouped_decode_kernel<kRate, 4u>),
                        g2, dim3(256u), w2_smem, stream,
                        reinterpret_cast<const std::uint8_t*>(w2.trellis),
                        reinterpret_cast<const std::uint8_t*>(w2.svh),
                        w2.expert_rates, w2.trellis_batch_stride_bytes, w2.svh_batch_stride_bytes,
                        w2_codes, w2_scales,
                        ws.moe_group_expert, ws.moe_group_rows, ws.moe_group_count,
                        ws.moe_w1_row_index, ws.moe_w2_out,
                        local_expert_hidden, latent_dim, max_m);
                }
                return hipGetLastError();
            };
            if (r2 == 7u) err = launch_gw2(std::integral_constant<std::uint32_t, 7u>{});
            else if (r2 == 6u) err = launch_gw2(std::integral_constant<std::uint32_t, 6u>{});
            else if (r2 == 8u) err = launch_gw2(std::integral_constant<std::uint32_t, 8u>{});
            else err = launch_gw2(std::integral_constant<std::uint32_t, 0u>{});
            if (err != hipSuccess) return err;

            const dim3 cg((latent_dim + 255u) / 256u, rows, 1u);
            hipLaunchKernelGGL(
                mistral5_moe_weighted_combine_compact_offload_kernel, cg, dim3(256u), 0u, stream,
                ws.moe_w2_out, ws.moe_token_slot_row, topk_weights, latent_acc, topk, latent_dim, accumulate ? 1u : 0u);
            return hipGetLastError();
        }
    }

    return hipErrorNotSupported;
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
    SHELF_M5_LAUNCH(
        (mistral5_moe_mxfp4_mk_gemv_kernel<true, false>),
        g1, dim3(128u), static_cast<std::size_t>(w1.padded_k) * sizeof(float), stream,
        w1.codes, w1.scales, w1.codes_batch_stride_bytes, w1.scales_batch_stride_bytes,
        w1.scale_row_stride_bytes, latent_in, topk_ids, ws.moe_w1_out,
        w1.num_experts, topk, latent_dim, w1.padded_k, local_expert_hidden,
        clamp_scale, inv_clamp);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const dim3 g2((latent_dim + 63u) / 64u, topk, rows);
    SHELF_M5_LAUNCH(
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
    SHELF_M5_LAUNCH(
        mistral5_moe_weighted_combine_compact_kernel, cg, dim3(256u), 0u, stream,
        ws.moe_w2_out, topk_weights, latent_acc, topk, latent_dim);
    return hipGetLastError();
}

}
