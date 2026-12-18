#include <shelf/models/mistral5/dsa.h>

#include <cmath>
#include <cstdint>

namespace shelf::mistral5 {
namespace {

using short8_t = short __attribute__((ext_vector_type(8)));
using float8_t = float __attribute__((ext_vector_type(8)));
using int32x2_t = int __attribute__((ext_vector_type(2)));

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

// Canonical IEEE-754 total-order key: NaN -> 0, -0.0/+0.0 -> 0x80000000,
// negative floats bit-inverted, positive floats sign-bit flipped.
__device__ __forceinline__ std::uint32_t float_to_ordered_u32(float v) {
    if (v != v) return 0u;
    if (v == 0.0f) return 0x80000000u;
    const std::uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __forceinline__ std::uint32_t dcp_page_owner_dev(
    std::uint32_t gpos, std::uint32_t dcp_world, std::uint32_t page_size) {
    return dcp_world <= 1u ? 0u : ((gpos / page_size) % dcp_world);
}

__device__ __forceinline__ std::uint32_t dcp_local_slot_dev(
    std::uint32_t gpos, std::uint32_t dcp_world, std::uint32_t page_size) {
    if (dcp_world <= 1u) return gpos;
    const std::uint32_t pid = gpos / page_size;
    const std::uint32_t off = gpos - pid * page_size;
    return (pid / dcp_world) * page_size + off;
}

__device__ __forceinline__ std::uint32_t dcp_global_pos_dev(
    std::uint32_t lslot, std::uint32_t dcp_rank, std::uint32_t dcp_world, std::uint32_t page_size) {
    if (dcp_world <= 1u) return lslot;
    const std::uint32_t lpage = lslot / page_size;
    const std::uint32_t off = lslot - lpage * page_size;
    return (lpage * dcp_world + dcp_rank) * page_size + off;
}

__device__ __forceinline__ std::uint32_t dcp_local_valid_len_dev(
    std::uint32_t global_valid_len,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t page_size) {
    if (dcp_world <= 1u || global_valid_len == 0u) return global_valid_len;
    const std::uint32_t last_pos = global_valid_len - 1u;
    const std::uint32_t gpage = last_pos / page_size;
    const std::uint32_t off = last_pos - gpage * page_size;
    const std::uint32_t full_cycles = gpage / dcp_world;
    const std::uint32_t rem_pages = gpage - full_cycles * dcp_world;
    if (dcp_rank < rem_pages) return (full_cycles + 1u) * page_size;
    if (dcp_rank == rem_pages) return full_cycles * page_size + off + 1u;
    return full_cycles * page_size;
}

__device__ __forceinline__ std::uint32_t paged_phys_slot_dev(
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id,
    std::uint32_t lslot,
    std::uint32_t page_size) {
    if (page_table == nullptr) return lslot;
    const std::uint32_t lpage = lslot / page_size;
    const std::uint32_t off = lslot - lpage * page_size;
    const std::uint32_t ppage = static_cast<std::uint32_t>(
        page_table[static_cast<std::size_t>(slot_id) * max_local_pages + lpage]);
    return ppage * page_size + off;
}

__global__ void __launch_bounds__(128) mistral5_kv_write_fp8_kernel(
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    std::uint8_t* __restrict__ kv_cache,
    std::uint32_t base_pos,
    std::uint32_t num_kv_heads,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    __shared__ float s_max[4];
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t gpos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    if (eff_slot == 0xffffffffu) return;
    if (dcp_page_owner_dev(gpos, dcp_world, dcp_page_size) != dcp_rank) return;

    const std::uint32_t lslot = dcp_local_slot_dev(gpos, dcp_world, dcp_page_size);
    const std::uint32_t pslot = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lslot, dcp_page_size);
    const std::uint32_t kh = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::size_t src_base = (static_cast<std::size_t>(row) * num_kv_heads + kh) * 256u;
    const std::size_t dst_slot = static_cast<std::size_t>(pslot) * num_kv_heads + kh;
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
    std::uint32_t head_dim,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t gpos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    if (eff_slot == 0xffffffffu) return;
    if (dcp_page_owner_dev(gpos, dcp_world, dcp_page_size) != dcp_rank) return;
    const std::uint32_t lslot = dcp_local_slot_dev(gpos, dcp_world, dcp_page_size);
    const std::uint32_t pslot = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lslot, dcp_page_size);
    const std::uint32_t kh = blockIdx.z;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    const std::size_t src_idx = (static_cast<std::size_t>(row) * num_kv_heads + kh) * head_dim + d;
    const std::size_t dst_idx = (static_cast<std::size_t>(pslot) * num_kv_heads + kh) * head_dim + d;
    k_cache[dst_idx] = k[src_idx];
    v_cache[dst_idx] = v[src_idx];
}

__global__ void __launch_bounds__(128) mistral5_dsa_k_write_fp8_kernel(
    const bf16_t* __restrict__ k_normed,
    std::uint8_t* __restrict__ k_cache_fp8,
    float* __restrict__ k_cache_scales,
    std::uint32_t base_pos,
    std::uint32_t head_dim,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    __shared__ float s_max[4];
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t gpos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    if (eff_slot == 0xffffffffu) return;
    if (dcp_page_owner_dev(gpos, dcp_world, dcp_page_size) != dcp_rank) return;
    const std::uint32_t lslot = dcp_local_slot_dev(gpos, dcp_world, dcp_page_size);
    const std::uint32_t pslot = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lslot, dcp_page_size);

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
    std::uint8_t* dst = k_cache_fp8 + static_cast<std::size_t>(pslot) * head_dim;
    for (std::uint32_t d = tid; d < head_dim; d += 128u) {
        dst[d] = f32_to_e4m3fn_dev(bf16_to_f32_dsa(src[d]) * inv);
    }
    if (tid == 0u) {
        k_cache_scales[pslot] = sc;
    }
}

__global__ void __launch_bounds__(128) mistral5_dsa_k_write_bf16_kernel(
    const bf16_t* __restrict__ k_normed,
    bf16_t* __restrict__ k_cache_bf16,
    std::uint32_t base_pos,
    std::uint32_t head_dim,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t gpos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    if (eff_slot == 0xffffffffu) return;
    if (dcp_page_owner_dev(gpos, dcp_world, dcp_page_size) != dcp_rank) return;
    const std::uint32_t lslot = dcp_local_slot_dev(gpos, dcp_world, dcp_page_size);
    const std::uint32_t pslot = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lslot, dcp_page_size);
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    k_cache_bf16[static_cast<std::size_t>(pslot) * head_dim + d] =
        k_normed[static_cast<std::size_t>(row) * head_dim + d];
}

// S3-C: Single-pass vectorized uint32 (4x FP8) DSA Indexer Scorer (head_dim=128, n_heads=4).
// Reads k_cache_fp8 ONCE per key slot, decodes 4 FP8 bytes per lane into VGPRs,
// and computes ReLU(q_h . k) across all 4 Q heads in registers (DCP-sharded over owned slots).
__global__ void __launch_bounds__(128) mistral5_dsa_score_fp8_vec4_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ weights,
    const std::uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scales,
    float* __restrict__ scores,
    std::uint32_t base_pos,
    std::uint32_t local_total_len,
    std::uint32_t score_stride,
    float weights_scale,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::uint32_t row_offset,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    __shared__ float s_q[4][128];
    __shared__ float s_w[4];

    const std::uint32_t row = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row_offset + row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row_offset + row] : slot_id;
    if (eff_slot == 0xffffffffu) return;
    const std::uint32_t local_len = batch_desc != nullptr
        ? dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size)
        : (step_desc != nullptr ? step_desc->dcp_owned_tokens : local_total_len);

    const bf16_t* q_row = q + static_cast<std::size_t>(row) * 512u;
    #pragma unroll
    for (std::uint32_t h = 0u; h < 4u; ++h) {
        s_q[h][tid] = bf16_to_f32_dsa(q_row[h * 128u + tid]);
    }
    if (tid < 4u) {
        s_w[tid] = bf16_to_f32_dsa(weights[static_cast<std::size_t>(row) * 4u + tid]) * weights_scale;
    }
    __syncthreads();

    float* out_row = scores + static_cast<std::size_t>(row) * score_stride;
    const std::uint32_t d0 = lane * 4u;
    const std::uint32_t slot_stride = gridDim.x * 4u;
    for (std::uint32_t lslot = blockIdx.x * 4u + wave; lslot < local_len; lslot += slot_stride) {
        const std::uint32_t gpos = dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size);
        if (gpos > q_pos) {
            if (lane == 0u) out_row[lslot] = -3.402823466e+38f;
            continue;
        }

        const std::uint32_t pslot = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lslot, dcp_page_size);
        const float k_scale = k_cache_scales[pslot];
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(k_cache_fp8 + static_cast<std::size_t>(pslot) * 128u + d0);
        const float k0 = e4m3fn_to_f32_dev(static_cast<std::uint8_t>(packed & 0xffu)) * k_scale;
        const float k1 = e4m3fn_to_f32_dev(static_cast<std::uint8_t>((packed >> 8u) & 0xffu)) * k_scale;
        const float k2 = e4m3fn_to_f32_dev(static_cast<std::uint8_t>((packed >> 16u) & 0xffu)) * k_scale;
        const float k3 = e4m3fn_to_f32_dev(static_cast<std::uint8_t>((packed >> 24u) & 0xffu)) * k_scale;

        float total_score = 0.0f;
        #pragma unroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            const float4 qv = *reinterpret_cast<const float4*>(&s_q[h][d0]);
            float dot = fmaf(qv.x, k0, fmaf(qv.y, k1, fmaf(qv.z, k2, qv.w * k3)));
            dot = wave32_sum_dsa(dot);
            const float r = dot > 0.0f ? dot : 0.0f;
            total_score = fmaf(s_w[h], r, total_score);
        }
        if (lane == 0u) {
            out_row[lslot] = total_score;
        }
    }
}

// S3-C Prefill: RDNA4 gfx12 FP8 16x16x16 WMMA DSA Indexer Scorer (16 query rows x 16 keys x 128D).
// Each of the 4 waves computes one indexer head h in {0..3} with 8 FP8 WMMA ops.
__global__ void __launch_bounds__(128) mistral5_dsa_score_fp8_wmma_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ weights,
    const std::uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scales,
    float* __restrict__ scores,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t local_total_len,
    std::uint32_t score_stride,
    float weights_scale,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ std::uint8_t s_Q_fp8[4][16][128];
    __shared__ float s_Q_wscale[4][16];
    __shared__ std::uint8_t s_K_fp8[16][128];
    __shared__ float s_K_scale[16];
    __shared__ std::uint32_t s_K_gpos[16];
    __shared__ float s_part[4][16][16];

    const std::uint32_t ls_base = blockIdx.x * 16u;
    const std::uint32_t r_base = blockIdx.y * 16u;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    // 1. Wave `wave` quantizes Q head `wave` for 16 query rows into s_Q_fp8[wave][qr][0..127].
    for (std::uint32_t qr = 0u; qr < 16u; ++qr) {
        const std::uint32_t r = r_base + qr;
        const std::uint32_t d0 = lane * 4u;
        if (r < rows) {
            const bf16_t* qh = q + (static_cast<std::size_t>(r) * 4u + wave) * 128u;
            const float x0 = bf16_to_f32_dsa(qh[d0]);
            const float x1 = bf16_to_f32_dsa(qh[d0 + 1u]);
            const float x2 = bf16_to_f32_dsa(qh[d0 + 2u]);
            const float x3 = bf16_to_f32_dsa(qh[d0 + 3u]);
            const float amax = wave32_max_dsa(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
            const float qsc = pow2_ceil_scale(amax);
            const float inv = qsc > 0.0f ? (1.0f / qsc) : 0.0f;
            s_Q_fp8[wave][qr][d0 + 0u] = f32_to_e4m3fn_dev(x0 * inv);
            s_Q_fp8[wave][qr][d0 + 1u] = f32_to_e4m3fn_dev(x1 * inv);
            s_Q_fp8[wave][qr][d0 + 2u] = f32_to_e4m3fn_dev(x2 * inv);
            s_Q_fp8[wave][qr][d0 + 3u] = f32_to_e4m3fn_dev(x3 * inv);
            if (lane == 0u) {
                s_Q_wscale[wave][qr] =
                    bf16_to_f32_dsa(weights[static_cast<std::size_t>(r) * 4u + wave]) * weights_scale * qsc;
            }
        } else {
            *reinterpret_cast<std::uint32_t*>(&s_Q_fp8[wave][qr][d0]) = 0u;
            if (lane == 0u) s_Q_wscale[wave][qr] = 0.0f;
        }
    }

    // 2. Cooperatively load 16 key slots (16 x 128 B = 2 KiB) into s_K_fp8.
    for (std::uint32_t tk = wave; tk < 16u; tk += 4u) {
        const std::uint32_t lslot = ls_base + tk;
        const std::uint32_t d0 = lane * 4u;
        if (lslot < local_total_len) {
            const std::uint32_t pslot = paged_phys_slot_dev(page_table, max_local_pages, slot_id, lslot, dcp_page_size);
            *reinterpret_cast<std::uint32_t*>(&s_K_fp8[tk][d0]) =
                *reinterpret_cast<const std::uint32_t*>(k_cache_fp8 + static_cast<std::size_t>(pslot) * 128u + d0);
            if (lane == 0u) {
                s_K_scale[tk] = k_cache_scales[pslot];
                s_K_gpos[tk] = dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size);
            }
        } else {
            *reinterpret_cast<std::uint32_t*>(&s_K_fp8[tk][d0]) = 0u;
            if (lane == 0u) {
                s_K_scale[tk] = 0.0f;
                s_K_gpos[tk] = 0xffffffffu;
            }
        }
    }
    __syncthreads();

    // 3. Wave `wave` runs 8 gfx12 FP8 16x16x16 WMMA instructions over K=128.
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
        const std::uint32_t k_off = ks * 16u + k_half * 8u;
        const int32x2_t fa = *reinterpret_cast<const int32x2_t*>(&s_Q_fp8[wave][lane_lo][k_off]);
        const int32x2_t fb = *reinterpret_cast<const int32x2_t*>(&s_K_fp8[lane_lo][k_off]);
        acc = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb, acc);
    }

    const float ksc = s_K_scale[lane_lo];
    #pragma unroll
    for (std::uint32_t e = 0u; e < 8u; ++e) {
        const std::uint32_t qr = 8u * k_half + e;
        const float rel = acc[e] > 0.0f ? acc[e] : 0.0f;
        s_part[wave][qr][lane_lo] = rel * s_Q_wscale[wave][qr] * ksc;
    }
    __syncthreads();

    // 4. Sum across the 4 heads and apply causal mask.
    for (std::uint32_t idx = tid; idx < 256u; idx += 128u) {
        const std::uint32_t qr = idx >> 4u;
        const std::uint32_t tk = idx & 15u;
        const std::uint32_t r = r_base + qr;
        const std::uint32_t lslot = ls_base + tk;
        if (r < rows && lslot < local_total_len) {
            const std::uint32_t q_pos = base_pos + r;
            const float val = (s_K_gpos[tk] > q_pos)
                ? -3.402823466e+38f
                : (s_part[0][qr][tk] + s_part[1][qr][tk] + s_part[2][qr][tk] + s_part[3][qr][tk]);
            scores[static_cast<std::size_t>(r) * score_stride + lslot] = val;
        }
    }
#else
    (void)q; (void)weights; (void)k_cache_fp8; (void)k_cache_scales; (void)scores;
    (void)base_pos; (void)rows; (void)local_total_len; (void)score_stride;
    (void)weights_scale; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)page_table; (void)max_local_pages; (void)slot_id;
#endif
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
    std::uint32_t local_total_len,
    std::uint32_t score_stride,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    float weights_scale,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::uint32_t row_offset,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row_offset + row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row_offset + row] : slot_id;
    if (eff_slot == 0xffffffffu) return;
    const std::uint32_t local_len = batch_desc != nullptr
        ? dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size)
        : (step_desc != nullptr ? step_desc->dcp_owned_tokens : local_total_len);
    float* out_row = scores + static_cast<std::size_t>(row) * score_stride;
    const std::uint32_t slot_stride = gridDim.x * 4u;

    for (std::uint32_t lslot = blockIdx.x * 4u + wave; lslot < local_len; lslot += slot_stride) {
        const std::uint32_t gpos = dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size);
        if (gpos > q_pos) {
            if (lane == 0u) out_row[lslot] = -3.402823466e+38f;
            continue;
        }

        const std::uint32_t pslot = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lslot, dcp_page_size);
        const float k_scale = fp8_indexer != 0u ? k_cache_scales[pslot] : 1.0f;
        const std::uint8_t* kp8 = fp8_indexer != 0u
            ? (k_cache_fp8 + static_cast<std::size_t>(pslot) * head_dim)
            : nullptr;
        const bf16_t* kp16 = fp8_indexer == 0u
            ? (k_cache_bf16 + static_cast<std::size_t>(pslot) * head_dim)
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
            out_row[lslot] = total_score;
        }
    }
}

// S3-C: Parallel 4-pass IEEE-754 Radix Select Top-2048 (fixed grid, HIP Graph ready).
// Uses parallel 256-thread ballot/prefix-sum for deterministic lowest-index tie-breaking
// (eliminating the V1 single-thread linear scan over up to 1M elements) and supports DCP
// local_slot -> global_pos conversion + optional score output.
__global__ void __launch_bounds__(256) mistral5_dsa_topk_kernel(
    const float* __restrict__ scores,
    std::int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_scores_out,
    std::uint32_t* __restrict__ topk_counts,
    std::uint32_t base_pos,
    std::uint32_t score_stride,
    std::uint32_t topk,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::uint32_t row_offset) {
    __shared__ std::uint32_t s_hist[256];
    __shared__ std::uint32_t s_wave_cnt[8];
    __shared__ std::uint32_t s_wave_off[8];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_remaining;
    __shared__ std::uint32_t s_write_gt;
    __shared__ std::uint32_t s_tie_written;

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    if (batch_desc != nullptr && batch_desc->row_slot[row_offset + row] == 0xffffffffu) {
        if (tid == 0u) topk_counts[row] = 0u;
        return;
    }
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row_offset + row] : (bp + row);
    const std::uint32_t global_valid = q_pos + 1u;
    const std::uint32_t valid_len = dcp_local_valid_len_dev(global_valid, dcp_rank, dcp_world, dcp_page_size);
    std::int32_t* out_idx = topk_indices + static_cast<std::size_t>(row) * topk;
    float* out_sc = topk_scores_out != nullptr
        ? (topk_scores_out + static_cast<std::size_t>(row) * topk)
        : nullptr;
    const float* row_scores = scores + static_cast<std::size_t>(row) * score_stride;

    if (valid_len <= topk) {
        for (std::uint32_t j = tid; j < valid_len; j += 256u) {
            const std::uint32_t pos_out = dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size);
            out_idx[j] = static_cast<std::int32_t>(pos_out);
            if (out_sc != nullptr) {
                out_sc[j] = row_scores[j];
            }
        }
        if (tid == 0u) topk_counts[row] = valid_len;
        return;
    }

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
        s_tie_written = 0u;
    }
    __syncthreads();

    // Pass A: deterministic 256-thread ballot/prefix-sum scatter of all strictly greater keys
    // in exact increasing index order (zero non-deterministic atomics, 100% bit-identical).
    for (std::uint32_t chunk = 0u; chunk < valid_len; chunk += 256u) {
        const std::uint32_t already = s_write_gt;
        if (already >= topk) break;
        const std::uint32_t j = chunk + tid;
        const float sc = (j < valid_len) ? row_scores[j] : 0.0f;
        const bool is_gt = (j < valid_len) && (float_to_ordered_u32(sc) > thresh);
        const std::uint64_t mask = __ballot(is_gt);
        const std::uint32_t lane_mask = static_cast<std::uint32_t>(mask & 0xffffffffull);
        const std::uint32_t w_cnt = __popc(lane_mask);
        const std::uint32_t lane_off = __popc(lane_mask & ((1u << lane) - 1u));
        if (lane == 0u) s_wave_cnt[wid] = w_cnt;
        __syncthreads();
        if (tid == 0u) {
            std::uint32_t acc = 0u;
            for (std::uint32_t w = 0u; w < 8u; ++w) {
                s_wave_off[w] = acc;
                acc += s_wave_cnt[w];
            }
            s_write_gt = already + acc;
        }
        __syncthreads();
        if (is_gt) {
            const std::uint32_t dst = already + s_wave_off[wid] + lane_off;
            if (dst < topk) {
                out_idx[dst] = static_cast<std::int32_t>(
                    dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
                if (out_sc != nullptr) out_sc[dst] = sc;
            }
        }
        __syncthreads();
    }

    // Pass B: parallel 256-thread ballot/prefix-sum tie-breaking in exact increasing index order.
    const std::uint32_t base_written = s_write_gt < topk ? s_write_gt : topk;
    const std::uint32_t need = topk - base_written;
    if (need > 0u) {
        for (std::uint32_t chunk = 0u; chunk < valid_len; chunk += 256u) {
            const std::uint32_t already = s_tie_written;
            if (already >= need) break;
            const std::uint32_t j = chunk + tid;
            const float sc = (j < valid_len) ? row_scores[j] : 0.0f;
            const bool is_tie = (j < valid_len) && (float_to_ordered_u32(sc) == thresh);
            const std::uint64_t mask = __ballot(is_tie);
            const std::uint32_t lane_mask = static_cast<std::uint32_t>(mask & 0xffffffffull);
            const std::uint32_t w_cnt = __popc(lane_mask);
            const std::uint32_t lane_off = __popc(lane_mask & ((1u << lane) - 1u));
            if (lane == 0u) s_wave_cnt[wid] = w_cnt;
            __syncthreads();
            if (tid == 0u) {
                std::uint32_t acc = 0u;
                for (std::uint32_t w = 0u; w < 8u; ++w) {
                    s_wave_off[w] = acc;
                    acc += s_wave_cnt[w];
                }
                s_tie_written = already + acc;
            }
            __syncthreads();
            if (is_tie) {
                const std::uint32_t tie_rank = already + s_wave_off[wid] + lane_off;
                if (tie_rank < need) {
                    const std::uint32_t dst = base_written + tie_rank;
                    out_idx[dst] = static_cast<std::int32_t>(
                        dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
                    if (out_sc != nullptr) out_sc[dst] = sc;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        const std::uint32_t final_cnt = base_written + (s_tie_written < need ? s_tie_written : need);
        topk_counts[row] = final_cnt;
    }
}

// S3-C: 16Q-WMMA Sparse Paged Attention exploiting Mistral 5 NoPE MQA (16 Q heads / 1 KV head, HD=256).
// Maps M=16 Q heads 1:1 onto RDNA4 16x16x16 BF16 WMMA for both QK^T and PV, keeping persistent
// O_acc[4] (32 VGPRs/wave) in registers across all 16-token KV tiles. Supports both final BF16
// output and S3-F DCP partial FP32 (O_r, lse_r) output.
template <bool kPartialLse, bool kReplicated = false>
__global__ void __launch_bounds__(128) mistral5_sparse_mqa_attn_16q_wmma_kernel(
    const bf16_t* __restrict__ q,
    const std::uint8_t* __restrict__ kv_cache_fp8,
    const bf16_t* __restrict__ k_cache_bf16,
    const bf16_t* __restrict__ v_cache_bf16,
    std::uint32_t fp8_kv_cache,
    const std::int32_t* __restrict__ topk_indices,
    const std::uint32_t* __restrict__ topk_counts,
    std::uint32_t has_indexer,
    bf16_t* __restrict__ output_bf16,
    float* __restrict__ partial_o_f32,
    float* __restrict__ partial_lse_f32,
    std::uint32_t base_pos,
    std::uint32_t topk_stride,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ std::uint16_t s_Q[16][256];
    __shared__ std::uint16_t s_K[16][256];
    __shared__ std::uint16_t s_VT[256][16];
    __shared__ float s_S_part[4][16][16];
    __shared__ std::uint16_t s_P[16][16];
    __shared__ float s_row_max[16];
    __shared__ float s_row_sum[16];
    __shared__ float s_corr[16];
    __shared__ std::int32_t positions[kReplicated ? 2048 : 1];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;

    constexpr float kScale = 0.0625f; // 1 / sqrt(256)
    constexpr std::uint32_t heads = kReplicated ? 8u : 16u;
    const std::size_t out_row = row + static_cast<std::size_t>(blockIdx.y) * gridDim.x;
    const bf16_t* q_row = q + static_cast<std::size_t>(row) * heads * 256u;

    // 1. Preload scaled Q[16][256] into LDS once.
    for (std::uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        const std::uint32_t qh = idx >> 8u;
        const std::uint32_t d = idx & 255u;
        s_Q[qh][d] = qh < heads ? f32_to_bf16_dsa(bf16_to_f32_dsa(q_row[idx]) * kScale).data : 0u;
    }
    if (tid < 16u) {
        s_row_max[tid] = -__int_as_float(0x7f800000);
        s_row_sum[tid] = 0.0f;
        s_corr[tid] = 1.0f;
    }
    __syncthreads();

    float8_t O_acc[4];
    #pragma unroll
    for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
        O_acc[dt] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    std::uint32_t count = eff_slot == 0xffffffffu
        ? 0u
        : (has_indexer != 0u
            ? topk_counts[row]
            : dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size));
    const std::int32_t* idx_row = has_indexer != 0u
        ? (topk_indices + static_cast<std::size_t>(row) * topk_stride)
        : nullptr;

    if constexpr (kReplicated) {
        if (eff_slot == 0xffffffffu) {
            count = 0u;
        } else if (has_indexer != 0u && q_pos + 1u > topk_stride) {
            __shared__ std::uint32_t selected;
            if (wave == 0u) {
                std::uint32_t n = 0u;
                const auto valid = min(count, topk_stride);
                for (std::uint32_t i = 0u; i < valid; i += 32u) {
                    const auto pos = i + lane < valid ? idx_row[i + lane] : -1;
                    const bool keep = pos >= 0 && dcp_page_owner_dev(pos, 2u, dcp_page_size) == blockIdx.y;
                    const auto mask = static_cast<std::uint32_t>(__ballot(keep));
                    if (keep) positions[n + __popc(mask & ((1u << lane) - 1u))] = pos;
                    n += __popc(mask);
                }
                if (lane == 0u) selected = n;
            }
            __syncthreads();
            count = selected;
            idx_row = positions;
        } else {
            count = dcp_local_valid_len_dev(q_pos + 1u, blockIdx.y, 2u, dcp_page_size);
            idx_row = nullptr;
        }
    }

    for (std::uint32_t tile_base = 0u; tile_base < count; tile_base += 16u) {
        const std::uint32_t valid_in_tile =
            (count - tile_base) < 16u ? (count - tile_base) : 16u;

        for (std::uint32_t tk = wave; tk < 16u; tk += 4u) {
            if (tk < valid_in_tile) {
                const std::uint32_t lpos = idx_row != nullptr
                    ? static_cast<std::uint32_t>(idx_row[tile_base + tk])
                    : (kReplicated ? dcp_global_pos_dev(tile_base + tk, blockIdx.y, 2u, dcp_page_size)
                                   : tile_base + tk);
                const std::uint32_t pos = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lpos, dcp_page_size);
                if (fp8_kv_cache != 0u) {
                    const std::uint8_t* kv_row = kv_cache_fp8 + static_cast<std::size_t>(pos) * kFp8KvRowBytes;
                    const float* sc = reinterpret_cast<const float*>(kv_row + 512u);
                    const float ks0 = sc[0];
                    const float ks1 = sc[1];
                    const float vs0 = sc[2];
                    const float vs1 = sc[3];
                    const std::uint8_t* v_row = kv_row + 256u;
                    #pragma unroll
                    for (std::uint32_t s = 0u; s < 8u; ++s) {
                        const std::uint32_t d = s * 32u + lane;
                        const float ks = (d < 128u) ? ks0 : ks1;
                        const float vs = (d < 128u) ? vs0 : vs1;
                        s_K[tk][d] = f32_to_bf16_dsa(e4m3fn_to_f32_dev(kv_row[d]) * ks).data;
                        s_VT[d][tk] = f32_to_bf16_dsa(e4m3fn_to_f32_dev(v_row[d]) * vs).data;
                    }
                } else {
                    const bf16_t* kp = k_cache_bf16 + static_cast<std::size_t>(pos) * 256u;
                    const bf16_t* vp = v_cache_bf16 + static_cast<std::size_t>(pos) * 256u;
                    #pragma unroll
                    for (std::uint32_t s = 0u; s < 8u; ++s) {
                        const std::uint32_t d = s * 32u + lane;
                        s_K[tk][d] = kp[d].data;
                        s_VT[d][tk] = vp[d].data;
                    }
                }
            } else {
                #pragma unroll
                for (std::uint32_t s = 0u; s < 8u; ++s) {
                    const std::uint32_t d = s * 32u + lane;
                    s_K[tk][d] = 0u;
                    s_VT[d][tk] = 0u;
                }
            }
        }
        __syncthreads();

        // 3. QK^T via 16x16x16 BF16 WMMA (4 waves split K=256 into 64-dim slices).
        float8_t s_acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t ks = 0u; ks < 4u; ++ks) {
            const std::uint32_t k_off = (wave * 4u + ks) * 16u + k_half * 8u;
            const short8_t af = __builtin_bit_cast(
                short8_t, *reinterpret_cast<const uint4*>(&s_Q[lane_lo][k_off]));
            const short8_t bf = __builtin_bit_cast(
                short8_t, *reinterpret_cast<const uint4*>(&s_K[lane_lo][k_off]));
            s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
        }
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            s_S_part[wave][8u * k_half + e][lane_lo] = s_acc[e];
        }
        __syncthreads();

        // 4. Online Softmax across the 16 Q heads in strict FP32 (in-place in s_S_part[0]).
        if (tid < 16u) {
            const std::uint32_t qh = tid;
            float tile_max = -__int_as_float(0x7f800000);
            for (std::uint32_t tk = 0u; tk < valid_in_tile; ++tk) {
                const float lg = s_S_part[0][qh][tk] + s_S_part[1][qh][tk] +
                                 s_S_part[2][qh][tk] + s_S_part[3][qh][tk];
                s_S_part[0][qh][tk] = lg;
                if (lg > tile_max) tile_max = lg;
            }
            const float prev_max = s_row_max[qh];
            const float new_max = fmaxf(prev_max, tile_max);
            const float corr = isfinite(prev_max) ? expf(prev_max - new_max) : 0.0f;
            float tile_sum = 0.0f;
            for (std::uint32_t tk = 0u; tk < 16u; ++tk) {
                float p = 0.0f;
                if (tk < valid_in_tile) {
                    p = expf(s_S_part[0][qh][tk] - new_max);
                    tile_sum += p;
                }
                s_P[qh][tk] = f32_to_bf16_dsa(p).data;
            }
            s_row_sum[qh] = s_row_sum[qh] * corr + tile_sum;
            s_row_max[qh] = new_max;
            s_corr[qh] = corr;
        }
        __syncthreads();

        // 5. PV via 16x16x16 BF16 WMMA (wave owns 64 output dims = 4 x 16 tiles).
        const short8_t pf = __builtin_bit_cast(
            short8_t, *reinterpret_cast<const uint4*>(&s_P[lane_lo][k_half * 8u]));
        #pragma unroll
        for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                O_acc[dt][e] *= s_corr[8u * k_half + e];
            }
            const std::uint32_t d_row = wave * 64u + dt * 16u + lane_lo;
            const short8_t vf = __builtin_bit_cast(
                short8_t, *reinterpret_cast<const uint4*>(&s_VT[d_row][k_half * 8u]));
            O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf, vf, O_acc[dt]);
        }
        __syncthreads();
    }

    // 6. Epilogue: write final BF16 output or DCP partial FP32 (O_r, lse_r).
    #pragma unroll
    for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
        const std::uint32_t d = wave * 64u + dt * 16u + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qh = 8u * k_half + e;
            const float rsum = s_row_sum[qh];
            const float inv_sum = rsum > 0.0f ? (1.0f / rsum) : 0.0f;
            const float val = O_acc[dt][e] * inv_sum;
            if (qh >= heads) continue;
            const std::size_t out_idx = (out_row * heads + qh) * 256u + d;
            if constexpr (kPartialLse) {
                partial_o_f32[out_idx] = (rsum > 0.0f) ? val : 0.0f;
            } else {
                output_bf16[out_idx] = f32_to_bf16_dsa(val);
            }
        }
    }
    if constexpr (kPartialLse) {
        if (tid < heads) {
            const float rsum = s_row_sum[tid];
            partial_lse_f32[out_row * heads + tid] =
                (rsum > 0.0f) ? (s_row_max[tid] + logf(rsum)) : -__int_as_float(0x7f800000);
        }
    }
#else
    (void)q; (void)kv_cache_fp8; (void)k_cache_bf16; (void)v_cache_bf16;
    (void)fp8_kv_cache; (void)topk_indices; (void)topk_counts; (void)has_indexer;
    (void)output_bf16; (void)partial_o_f32; (void)partial_lse_f32;
    (void)base_pos; (void)topk_stride; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)step_desc; (void)batch_desc; (void)page_table; (void)max_local_pages; (void)slot_id;
#endif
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
    float* __restrict__ partial_o_f32,
    float* __restrict__ partial_lse_f32,
    std::uint32_t base_pos,
    std::uint32_t topk_stride,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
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
    float max_logit = -__int_as_float(0x7f800000);
    float sum_exp = 0.0f;

    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    const std::uint32_t count = eff_slot == 0xffffffffu
        ? 0u
        : (has_indexer != 0u
            ? topk_counts[row]
            : dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size));
    const std::int32_t* idx_row = has_indexer != 0u
        ? (topk_indices + static_cast<std::size_t>(row) * topk_stride)
        : nullptr;

    for (std::uint32_t m = 0u; m < count; ++m) {
        const std::uint32_t lpos = has_indexer != 0u ? static_cast<std::uint32_t>(idx_row[m]) : m;
        const std::uint32_t pos = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lpos, dcp_page_size);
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
        const float corr = isfinite(max_logit) ? expf(max_logit - new_max) : 0.0f;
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
    const std::size_t head_base = (static_cast<std::size_t>(row) * num_q_heads + qh) * head_dim;
    if (partial_o_f32 != nullptr && partial_lse_f32 != nullptr) {
        float* dst_f = partial_o_f32 + head_base;
        const float z = sum_exp > 0.0f ? inv_sum : 0.0f;
        if (d0 < head_dim) dst_f[d0] = a0 * z;
        if (d1 < head_dim) dst_f[d1] = a1 * z;
        if (d2 < head_dim) dst_f[d2] = a2 * z;
        if (d3 < head_dim) dst_f[d3] = a3 * z;
        if (d4 < head_dim) dst_f[d4] = a4 * z;
        if (d5 < head_dim) dst_f[d5] = a5 * z;
        if (d6 < head_dim) dst_f[d6] = a6 * z;
        if (d7 < head_dim) dst_f[d7] = a7 * z;
        if (lane == 0u) {
            partial_lse_f32[static_cast<std::size_t>(row) * num_q_heads + qh] =
                (sum_exp > 0.0f) ? (max_logit + logf(sum_exp)) : -__int_as_float(0x7f800000);
        }
    } else {
        bf16_t* dst = output + head_base;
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

}

hipError_t launch_kv_write_fp8(
    const bf16_t* k,
    const bf16_t* v,
    std::uint8_t* kv_cache,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t num_kv_heads,
    hipStream_t stream,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* step_desc,
    const Mistral5BatchDescriptor* batch_desc,
    const std::int32_t* page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    if (rows == 0u || num_kv_heads == 0u) return hipSuccess;
    const dim3 grid(rows, num_kv_heads, 1u);
    hipLaunchKernelGGL(
        mistral5_kv_write_fp8_kernel, grid, dim3(128u), 0u, stream,
        k, v, kv_cache, base_pos, num_kv_heads, dcp_rank, dcp_world, dcp_page_size,
        step_desc, batch_desc, page_table, max_local_pages, slot_id);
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
    hipStream_t stream,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* step_desc,
    const Mistral5BatchDescriptor* batch_desc,
    const std::int32_t* page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    if (rows == 0u || num_kv_heads == 0u || head_dim == 0u) return hipSuccess;
    const dim3 grid((head_dim + 255u) / 256u, rows, num_kv_heads);
    hipLaunchKernelGGL(
        mistral5_kv_write_bf16_kernel, grid, dim3(256u), 0u, stream,
        k, v, k_cache, v_cache, base_pos, num_kv_heads, head_dim,
        dcp_rank, dcp_world, dcp_page_size,
        step_desc, batch_desc, page_table, max_local_pages, slot_id);
    return hipGetLastError();
}

hipError_t launch_dsa_k_write_fp8(
    const bf16_t* k_normed,
    std::uint8_t* k_cache_fp8,
    float* k_cache_scales,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* step_desc,
    const Mistral5BatchDescriptor* batch_desc,
    const std::int32_t* page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    if (rows == 0u || head_dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_dsa_k_write_fp8_kernel, dim3(rows), dim3(128u), 0u, stream,
        k_normed, k_cache_fp8, k_cache_scales, base_pos, head_dim,
        dcp_rank, dcp_world, dcp_page_size,
        step_desc, batch_desc, page_table, max_local_pages, slot_id);
    return hipGetLastError();
}

hipError_t launch_dsa_k_write_bf16(
    const bf16_t* k_normed,
    bf16_t* k_cache_bf16,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* step_desc,
    const Mistral5BatchDescriptor* batch_desc,
    const std::int32_t* page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    if (rows == 0u || head_dim == 0u) return hipSuccess;
    const dim3 grid((head_dim + 127u) / 128u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_dsa_k_write_bf16_kernel, grid, dim3(128u), 0u, stream,
        k_normed, k_cache_bf16, base_pos, head_dim, dcp_rank, dcp_world, dcp_page_size,
        step_desc, batch_desc, page_table, max_local_pages, slot_id);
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
    std::uint32_t score_stride,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* step_desc,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t row_offset,
    const std::int32_t* page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    if (rows == 0u) return hipSuccess;
    const bool use_desc = (step_desc != nullptr || batch_desc != nullptr);
    const std::uint32_t local_total = use_desc
        ? score_stride
        : dcp_local_valid_len(total_len, dcp_rank, dcp_world, dcp_page_size);
    if (!use_desc && (total_len == 0u || local_total == 0u)) return hipSuccess;
    const float weights_scale = 1.0f / std::sqrt(static_cast<float>(n_heads * head_dim));
    const std::uint32_t raw_gx = (local_total + 3u) / 4u;
    const std::uint32_t fixed_gx = raw_gx == 0u ? 1u : (raw_gx > 512u ? 512u : raw_gx);
    const std::uint32_t gx = use_desc ? fixed_gx : raw_gx;

    if (fp8_indexer && n_heads == 4u && head_dim == 128u) {
        if (!use_desc && rows >= 16u) {
            const dim3 grid((local_total + 15u) / 16u, (rows + 15u) / 16u, 1u);
            hipLaunchKernelGGL(
                mistral5_dsa_score_fp8_wmma_kernel, grid, dim3(128u), 0u, stream,
                q, weights, k_cache_fp8, k_cache_scales, scores,
                base_pos, rows, local_total, score_stride, weights_scale,
                dcp_rank, dcp_world, dcp_page_size, page_table, max_local_pages, slot_id);
            return hipGetLastError();
        }
        const dim3 grid(gx, rows, 1u);
        hipLaunchKernelGGL(
            mistral5_dsa_score_fp8_vec4_kernel, grid, dim3(128u), 0u, stream,
            q, weights, k_cache_fp8, k_cache_scales, scores,
            base_pos, local_total, score_stride, weights_scale,
            dcp_rank, dcp_world, dcp_page_size, step_desc, batch_desc, row_offset,
            page_table, max_local_pages, slot_id);
        return hipGetLastError();
    }

    const dim3 grid(gx, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_dsa_score_kernel, grid, dim3(128u), 0u, stream,
        q, weights, k_cache_fp8, k_cache_scales, k_cache_bf16,
        fp8_indexer ? 1u : 0u, scores, base_pos, local_total, score_stride,
        n_heads, head_dim, weights_scale, dcp_rank, dcp_world, dcp_page_size,
        step_desc, batch_desc, row_offset, page_table, max_local_pages, slot_id);
    return hipGetLastError();
}

hipError_t launch_dsa_topk(
    const float* scores,
    std::int32_t* topk_indices,
    std::uint32_t* topk_counts,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t score_stride,
    std::uint32_t topk,
    hipStream_t stream,
    float* topk_scores_out,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* step_desc,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t row_offset) {
    if (rows == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_dsa_topk_kernel, dim3(rows), dim3(256u), 0u, stream,
        scores, topk_indices, topk_scores_out, topk_counts,
        base_pos, score_stride, topk, dcp_rank, dcp_world, dcp_page_size,
        step_desc, batch_desc, row_offset);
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
    hipStream_t stream,
    float* partial_o_f32,
    float* partial_lse_f32,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* step_desc,
    bool split_replicated,
    const Mistral5BatchDescriptor* batch_desc,
    const std::int32_t* page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    if (rows == 0u || num_q_heads == 0u) return hipSuccess;

    if (split_replicated) {
        if (num_q_heads != 8u || num_kv_heads != 1u || head_dim != 256u || dcp_world != 1u ||
            !dcp_page_size || !partial_o_f32 || !partial_lse_f32 || !output ||
            (has_indexer && (!topk_indices || !topk_counts || !topk_stride || topk_stride > 2048u))) {
            return hipErrorInvalidValue;
        }
        hipLaunchKernelGGL(
            (mistral5_sparse_mqa_attn_16q_wmma_kernel<true, true>),
            dim3(rows, 2u), dim3(128u), 0u, stream,
            q, kv_cache_fp8, k_cache_bf16, v_cache_bf16,
            fp8_kv_cache ? 1u : 0u, topk_indices, topk_counts,
            has_indexer ? 1u : 0u, nullptr, partial_o_f32, partial_lse_f32,
            base_pos, topk_stride, 0u, 1u, dcp_page_size, step_desc,
            batch_desc, page_table, max_local_pages, slot_id);
        if (const auto err = hipGetLastError(); err != hipSuccess) return err;
        return launch_tp2_local_merge(partial_o_f32, partial_lse_f32, output, rows, stream);
    }
    const bool is_partial = (partial_o_f32 != nullptr && partial_lse_f32 != nullptr);
    if (num_q_heads == 16u && num_kv_heads == 1u && head_dim == 256u) {
        if (is_partial) {
            hipLaunchKernelGGL(
                (mistral5_sparse_mqa_attn_16q_wmma_kernel<true>),
                dim3(rows), dim3(128u), 0u, stream,
                q, kv_cache_fp8, k_cache_bf16, v_cache_bf16,
                fp8_kv_cache ? 1u : 0u, topk_indices, topk_counts,
                has_indexer ? 1u : 0u, output, partial_o_f32, partial_lse_f32,
                base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size, step_desc,
                batch_desc, page_table, max_local_pages, slot_id);
        } else {
            hipLaunchKernelGGL(
                (mistral5_sparse_mqa_attn_16q_wmma_kernel<false>),
                dim3(rows), dim3(128u), 0u, stream,
                q, kv_cache_fp8, k_cache_bf16, v_cache_bf16,
                fp8_kv_cache ? 1u : 0u, topk_indices, topk_counts,
                has_indexer ? 1u : 0u, output, partial_o_f32, partial_lse_f32,
                base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size, step_desc,
                batch_desc, page_table, max_local_pages, slot_id);
        }
        return hipGetLastError();
    }

    const dim3 grid(num_q_heads, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_sparse_mqa_attn_hd256_kernel, grid, dim3(32u), 0u, stream,
        q, kv_cache_fp8, k_cache_bf16, v_cache_bf16,
        fp8_kv_cache ? 1u : 0u, topk_indices, topk_counts,
        has_indexer ? 1u : 0u, output,
        is_partial ? partial_o_f32 : nullptr,
        is_partial ? partial_lse_f32 : nullptr,
        base_pos, topk_stride, num_q_heads, num_kv_heads, head_dim,
        dcp_rank, dcp_world, dcp_page_size, step_desc,
        batch_desc, page_table, max_local_pages, slot_id);
    return hipGetLastError();
}

}
