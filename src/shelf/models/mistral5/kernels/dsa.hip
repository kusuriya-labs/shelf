#include <shelf/models/mistral5/kernels/dsa.h>
#include <shelf/components/gpu_mcu/infrastructure/launch_recorder.h>
#include <shelf/kernels/fused/detail/rotg4_common.h>
#include <shelf/kernels/fused/detail/rotg4_encode.h>

#include <hip/hip_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace shelf::mistral5 {
SHELF_M5_KERNEL_NS_BEGIN

using short8_t = short __attribute__((ext_vector_type(8)));
using half8_t = _Float16 __attribute__((ext_vector_type(8)));
using float8_t = float __attribute__((ext_vector_type(8)));
using float2_t = float __attribute__((ext_vector_type(2)));
using int32x2_t = int __attribute__((ext_vector_type(2)));

bool env_flag_default_on(const char* name) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return true;
    return !(v[0] == '0' && v[1] == '\0');
}

#if defined(__gfx1200__) || defined(__gfx1201__)
__device__ __forceinline__ std::uint16_t f32_to_bf16_fast_dsa(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    return static_cast<std::uint16_t>((bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u);
}

__device__ __forceinline__ uint2 fp8_x4_to_bf16_u2_gfx12(std::uint32_t w, float sc) {
    const float2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const float2_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    const std::uint32_t u0 = __float_as_uint(lo[0] * sc);
    const std::uint32_t u1 = __float_as_uint(lo[1] * sc);
    const std::uint32_t u2 = __float_as_uint(hi[0] * sc);
    const std::uint32_t u3 = __float_as_uint(hi[1] * sc);
    const std::uint32_t r0 = u0 + 0x7fffu + ((u0 >> 16u) & 1u);
    const std::uint32_t r1 = u1 + 0x7fffu + ((u1 >> 16u) & 1u);
    const std::uint32_t r2 = u2 + 0x7fffu + ((u2 >> 16u) & 1u);
    const std::uint32_t r3 = u3 + 0x7fffu + ((u3 >> 16u) & 1u);
    return make_uint2(
        __builtin_amdgcn_perm(r1, r0, 0x07060302u),
        __builtin_amdgcn_perm(r3, r2, 0x07060302u));
}

__device__ __forceinline__ uint2 fp8_x4_to_bf16_exact_u2_gfx12(std::uint32_t w) {
    const float2_t lo = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const float2_t hi = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    return make_uint2(
        __builtin_amdgcn_perm(__float_as_uint(lo[1]), __float_as_uint(lo[0]), 0x07060302u),
        __builtin_amdgcn_perm(__float_as_uint(hi[1]), __float_as_uint(hi[0]), 0x07060302u));
}

__device__ __forceinline__ std::uint32_t f32x4_to_fp8_packed_gfx12(
    float x0, float x1, float x2, float x3) {
    const float c0 = isnan(x0) ? x0 : __builtin_amdgcn_fmed3f(x0, 448.0f, -448.0f);
    const float c1 = isnan(x1) ? x1 : __builtin_amdgcn_fmed3f(x1, 448.0f, -448.0f);
    const float c2 = isnan(x2) ? x2 : __builtin_amdgcn_fmed3f(x2, 448.0f, -448.0f);
    const float c3 = isnan(x3) ? x3 : __builtin_amdgcn_fmed3f(x3, 448.0f, -448.0f);
    std::uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(c0, c1, 0u, false);
    packed = __builtin_amdgcn_cvt_pk_fp8_f32(c2, c3, packed, true);
    return packed;
}
#endif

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

__device__ __forceinline__ std::uint32_t wave32_sum_u32_dsa(std::uint32_t x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ std::uint32_t wave32_scan_excl_u32_dsa(std::uint32_t x, std::uint32_t lane) {
    std::uint32_t v = x;
    std::uint32_t n = __shfl_up(v, 1, 32);
    if (lane >= 1u) v += n;
    n = __shfl_up(v, 2, 32);
    if (lane >= 2u) v += n;
    n = __shfl_up(v, 4, 32);
    if (lane >= 4u) v += n;
    n = __shfl_up(v, 8, 32);
    if (lane >= 8u) v += n;
    n = __shfl_up(v, 16, 32);
    if (lane >= 16u) v += n;
    return v - x;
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
    if (!isfinite(raw) || raw <= 0.0f) return 0.0f;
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

__device__ __forceinline__ float ordered_u32_to_float(std::uint32_t u) {
    const std::uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(bits);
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

__device__ __forceinline__ void find_radix_bucket_desc_256(
    const std::uint32_t* s_hist,
    std::uint32_t nbuckets,
    std::uint32_t tid,
    std::uint32_t wid,
    std::uint32_t lane,
    std::uint32_t* s_block,
    std::uint32_t* s_wave_sum,
    std::uint32_t remaining,
    std::uint32_t& out_chosen,
    std::uint32_t& out_gt,
    std::uint32_t& out_eq,
    std::uint32_t& out_rem) {
    const std::uint32_t grp_size = nbuckets >> 8u;
    const std::uint32_t gbase = tid * grp_size;
    std::uint32_t gsum = 0u;
    for (std::uint32_t k = 0u; k < grp_size; ++k) {
        gsum += s_hist[gbase + k];
    }
    s_block[tid] = gsum;
    const std::uint32_t wsum = wave32_sum_u32_dsa(gsum);
    if (lane == 0u) s_wave_sum[wid] = wsum;
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t rem = remaining;
        std::uint32_t gt = 0u;
        std::uint32_t chosen_w = 0u;
        for (int w = 7; w >= 0; --w) {
            const std::uint32_t cnt = s_wave_sum[w];
            if (rem <= cnt) {
                chosen_w = static_cast<std::uint32_t>(w);
                break;
            }
            rem -= cnt;
            gt += cnt;
        }
        std::uint32_t chosen_g = chosen_w * 32u;
        for (int o = 31; o >= 0; --o) {
            const std::uint32_t g = chosen_w * 32u + static_cast<std::uint32_t>(o);
            const std::uint32_t cnt = s_block[g];
            if (rem <= cnt) {
                chosen_g = g;
                break;
            }
            rem -= cnt;
            gt += cnt;
        }
        std::uint32_t chosen = chosen_g * grp_size;
        std::uint32_t eq = 0u;
        for (int k = static_cast<int>(grp_size) - 1; k >= 0; --k) {
            const std::uint32_t idx = chosen_g * grp_size + static_cast<std::uint32_t>(k);
            const std::uint32_t cnt = s_hist[idx];
            if (rem <= cnt) {
                chosen = idx;
                eq = cnt;
                break;
            }
            rem -= cnt;
            gt += cnt;
        }
        out_chosen = chosen;
        out_gt = gt;
        out_eq = eq;
        out_rem = rem;
    }
}

__global__ void __launch_bounds__(128) mistral5_dsa_q_quant_fp8_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ weights,
    std::uint8_t* __restrict__ q_fp8_out,
    float* __restrict__ q_wscale_out,
    std::uint32_t rows,
    float weights_scale) {
    const std::uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t d0 = lane * 4u;

    const bf16_t* qh = q + (static_cast<std::size_t>(row) * 4u + wave) * 128u;
    const uint2 packed_bf16 = *reinterpret_cast<const uint2*>(qh + d0);
    const float x0 = bf16_to_f32_dsa(bf16_t{static_cast<std::uint16_t>(packed_bf16.x & 0xffffu)});
    const float x1 = bf16_to_f32_dsa(bf16_t{static_cast<std::uint16_t>(packed_bf16.x >> 16u)});
    const float x2 = bf16_to_f32_dsa(bf16_t{static_cast<std::uint16_t>(packed_bf16.y & 0xffffu)});
    const float x3 = bf16_to_f32_dsa(bf16_t{static_cast<std::uint16_t>(packed_bf16.y >> 16u)});

    const float amax = wave32_max_dsa(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))));
    const float qsc = pow2_ceil_scale(amax);
    const float inv = qsc > 0.0f ? (1.0f / qsc) : 0.0f;

#if defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t packed_fp8 = f32x4_to_fp8_packed_gfx12(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
#else
    const std::uint32_t b0 = static_cast<std::uint32_t>(f32_to_e4m3fn_dev(x0 * inv));
    const std::uint32_t b1 = static_cast<std::uint32_t>(f32_to_e4m3fn_dev(x1 * inv));
    const std::uint32_t b2 = static_cast<std::uint32_t>(f32_to_e4m3fn_dev(x2 * inv));
    const std::uint32_t b3 = static_cast<std::uint32_t>(f32_to_e4m3fn_dev(x3 * inv));
    const std::uint32_t packed_fp8 = b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
#endif

    std::uint8_t* dst = q_fp8_out + (static_cast<std::size_t>(row) * 4u + wave) * 128u;
    *reinterpret_cast<std::uint32_t*>(dst + d0) = packed_fp8;
    if (lane == 0u) {
        q_wscale_out[static_cast<std::size_t>(row) * 4u + wave] =
            bf16_to_f32_dsa(weights[static_cast<std::size_t>(row) * 4u + wave]) * weights_scale * qsc;
    }
}

__device__ __forceinline__ float dsa_key_scale(float scale) {
    return isfinite(scale) && scale > 0.0f ? scale : 0.0f;
}

// 未割り当てのページと範囲外の位置は、キャッシュを参照せず因果マスクと同じ扱いにする。
struct DsaScorePages {
    const std::int32_t* table;
    std::uint32_t per_slot;
    std::uint32_t slots;
    std::uint32_t physical;

    __device__ __forceinline__ std::uint32_t lookup(
        std::uint32_t slot, std::uint32_t pos, std::uint32_t page_size) const {
        if (table == nullptr) return pos;
        const std::uint32_t page = pos / page_size;
        if (slot >= slots || page >= per_slot) return 0xffffffffu;
        const auto phys = static_cast<std::uint32_t>(table[static_cast<std::size_t>(slot) * per_slot + page]);
        if (phys >= physical) return 0xffffffffu;
        return phys * page_size + pos % page_size;
    }
};

__global__ void __launch_bounds__(128) mistral5_dsa_score_fp8_wmma_small_kernel(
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
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::uint32_t row_offset,
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ union alignas(16) {
        std::uint16_t q[16][128];
        std::uint8_t k[64][128];
    } s_tile;
    __shared__ float s_Q_wscale[16];
    __shared__ float s_K_scale[64];
    __shared__ std::uint32_t s_K_gpos[64];

    const std::uint32_t r_base = blockIdx.y * 4u;
    if (r_base >= rows) return;
    const std::uint32_t r_cnt = (rows - r_base < 4u) ? (rows - r_base) : 4u;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos + row_offset : base_pos;

    std::uint32_t q_pos[4];
    std::uint32_t eff_slot[4];
    std::uint32_t row_len[4];
    #pragma unroll
    for (std::uint32_t i = 0u; i < 4u; ++i) {
        if (i < r_cnt) {
            const std::uint32_t r = r_base + i;
            q_pos[i] = batch_desc != nullptr ? batch_desc->row_pos[row_offset + r] : (bp + r);
            eff_slot[i] = batch_desc != nullptr ? batch_desc->row_slot[row_offset + r] : slot_id;
            row_len[i] = eff_slot[i] == 0xffffffffu
                ? 0u
                : (batch_desc != nullptr
                    ? dcp_local_valid_len_dev(q_pos[i] + 1u, dcp_rank, dcp_world, dcp_page_size)
                    : (step_desc != nullptr ? step_desc->dcp_owned_tokens : local_total_len));
            row_len[i] = min(row_len[i], score_stride);
        } else {
            q_pos[i] = 0u;
            eff_slot[i] = 0xffffffffu;
            row_len[i] = 0u;
        }
    }

    if ((eff_slot[0] & eff_slot[1] & eff_slot[2] & eff_slot[3]) == 0xffffffffu) return;

    const std::uint32_t d0 = lane * 4u;
    #pragma unroll
    for (std::uint32_t qr = 0u; qr < 4u; ++qr) {
        const std::uint32_t q_row_id = qr * 4u + wave;
        if (qr < r_cnt && eff_slot[qr] != 0xffffffffu) {
            const std::uint32_t r = r_base + qr;
            const bf16_t* qh = q + (static_cast<std::size_t>(r) * 4u + wave) * 128u;
            *reinterpret_cast<uint2*>(&s_tile.q[q_row_id][d0]) =
                *reinterpret_cast<const uint2*>(qh + d0);
            if (lane == 0u) {
                s_Q_wscale[q_row_id] =
                    bf16_to_f32_dsa(weights[static_cast<std::size_t>(r) * 4u + wave]) * weights_scale;
            }
        } else {
            *reinterpret_cast<uint2*>(&s_tile.q[q_row_id][d0]) = make_uint2(0u, 0u);
            if (lane == 0u) s_Q_wscale[q_row_id] = 0.0f;
        }
    }
    __syncthreads();

    short8_t fa[8];
    #pragma unroll
    for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
        fa[ks] = __builtin_bit_cast(
            short8_t, *reinterpret_cast<const uint4*>(&s_tile.q[lane_lo][ks * 16u + k_half * 8u]));
    }
    const std::uint32_t ra = k_half * 2u;
    const std::uint32_t rb = ra + 1u;
    const float wa0 = s_Q_wscale[ra * 4u + 0u];
    const float wa1 = s_Q_wscale[ra * 4u + 1u];
    const float wa2 = s_Q_wscale[ra * 4u + 2u];
    const float wa3 = s_Q_wscale[ra * 4u + 3u];
    const float wb0 = s_Q_wscale[rb * 4u + 0u];
    const float wb1 = s_Q_wscale[rb * 4u + 1u];
    const float wb2 = s_Q_wscale[rb * 4u + 2u];
    const float wb3 = s_Q_wscale[rb * 4u + 3u];
    __syncthreads();

    const std::uint32_t k_vec = tid & 7u;
    const std::uint32_t k_row_off = tid >> 3u;
    const std::uint32_t row_k = wave * 16u + lane_lo;
    const std::uint32_t row_k_xor = row_k & 7u;
    const std::uint32_t kh_swiz = k_half ^ ((row_k >> 3u) & 1u);
    const std::uint32_t slot_stride = gridDim.x * 64u;

    std::uint32_t visited = 0u;
    for (std::uint32_t u = 0u; u < r_cnt; ++u) {
        if ((visited & (1u << u)) != 0u || eff_slot[u] == 0xffffffffu) continue;
        const std::uint32_t cur_slot = eff_slot[u];
        std::uint32_t grp_mask = 0u;
        std::uint32_t max_len = 0u;
        for (std::uint32_t v = u; v < r_cnt; ++v) {
            if (eff_slot[v] == cur_slot) {
                grp_mask |= (1u << v);
                visited |= (1u << v);
                if (row_len[v] > max_len) max_len = row_len[v];
            }
        }
        const bool do_a = (grp_mask & (1u << ra)) != 0u;
        const bool do_b = (grp_mask & (1u << rb)) != 0u;
        float* out_a = do_a ? (scores + static_cast<std::size_t>(r_base + ra) * score_stride) : nullptr;
        float* out_b = do_b ? (scores + static_cast<std::size_t>(r_base + rb) * score_stride) : nullptr;
        const std::uint32_t qp_a = q_pos[ra];
        const std::uint32_t qp_b = q_pos[rb];
        const std::uint32_t len_a = row_len[ra];
        const std::uint32_t len_b = row_len[rb];

        for (std::uint32_t ls_base = blockIdx.x * 64u; ls_base < max_len; ls_base += slot_stride) {
            #pragma unroll
            for (std::uint32_t step = 0u; step < 4u; ++step) {
                const std::uint32_t tk = step * 16u + k_row_off;
                const std::uint32_t lslot = ls_base + tk;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                const std::uint32_t pslot = lslot < max_len
                    ? pages.lookup(cur_slot, lslot, dcp_page_size) : 0xffffffffu;
                if (pslot != 0xffffffffu) {
                    v = *reinterpret_cast<const uint4*>(
                        k_cache_fp8 + static_cast<std::size_t>(pslot) * 128u + k_vec * 16u);
                }
                if ((tk & 8u) != 0u) {
                    v = make_uint4(v.z, v.w, v.x, v.y);
                }
                *reinterpret_cast<uint4*>(&s_tile.k[tk][(k_vec ^ (tk & 7u)) * 16u]) = v;
            }
            if (tid < 64u) {
                const std::uint32_t lslot = ls_base + tid;
                if (lslot < max_len) {
                    const std::uint32_t pslot = pages.lookup(cur_slot, lslot, dcp_page_size);
                    s_K_scale[tid] = pslot != 0xffffffffu ? dsa_key_scale(k_cache_scales[pslot]) : 0.0f;
                    s_K_gpos[tid] = pslot != 0xffffffffu ? dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size) : 0xffffffffu;
                } else {
                    s_K_scale[tid] = 0.0f;
                    s_K_gpos[tid] = 0xffffffffu;
                }
            }
            __syncthreads();

            float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                const std::uint32_t c16 = ks ^ row_k_xor;
                const uint2 kp = *reinterpret_cast<const uint2*>(
                    &s_tile.k[row_k][c16 * 16u + kh_swiz * 8u]);
                const uint2 b01 = fp8_x4_to_bf16_exact_u2_gfx12(kp.x);
                const uint2 b23 = fp8_x4_to_bf16_exact_u2_gfx12(kp.y);
                const short8_t fb = __builtin_bit_cast(
                    short8_t, make_uint4(b01.x, b01.y, b23.x, b23.y));
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa[ks], fb, acc);
            }

            const std::uint32_t lslot = ls_base + row_k;
            if (lslot < max_len) {
                const float ksc = s_K_scale[row_k];
                const std::uint32_t gpos = s_K_gpos[row_k];
                if (do_a && lslot < len_a) {
                    const float r0 = acc[0] > 0.0f ? acc[0] : 0.0f;
                    const float r1 = acc[1] > 0.0f ? acc[1] : 0.0f;
                    const float r2 = acc[2] > 0.0f ? acc[2] : 0.0f;
                    const float r3 = acc[3] > 0.0f ? acc[3] : 0.0f;
                    const float s = fmaf(wa3, r3, fmaf(wa2, r2, fmaf(wa1, r1, wa0 * r0)));
                    out_a[lslot] = (gpos > qp_a) ? -3.402823466e+38f : (s * ksc);
                }
                if (do_b && lslot < len_b) {
                    const float r4 = acc[4] > 0.0f ? acc[4] : 0.0f;
                    const float r5 = acc[5] > 0.0f ? acc[5] : 0.0f;
                    const float r6 = acc[6] > 0.0f ? acc[6] : 0.0f;
                    const float r7 = acc[7] > 0.0f ? acc[7] : 0.0f;
                    const float s = fmaf(wb3, r7, fmaf(wb2, r6, fmaf(wb1, r5, wb0 * r4)));
                    out_b[lslot] = (gpos > qp_b) ? -3.402823466e+38f : (s * ksc);
                }
            }
            __syncthreads();
        }
    }
#else
    (void)q; (void)weights; (void)k_cache_fp8; (void)k_cache_scales; (void)scores;
    (void)base_pos; (void)rows; (void)local_total_len; (void)score_stride;
    (void)weights_scale; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)step_desc; (void)batch_desc; (void)row_offset;
    (void)pages; (void)slot_id;
#endif
}

__global__ void __launch_bounds__(128) mistral5_dsa_score_fp8_wmma_tiled_kernel(
    const std::uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_wscale,
    const std::uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scales,
    float* __restrict__ scores,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t local_total_len,
    std::uint32_t score_stride,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t r_base = blockIdx.y * 32u;
    if (r_base >= rows) return;
    const std::uint32_t r_end = (r_base + 32u < rows) ? (r_base + 32u) : rows;
    const std::uint32_t max_valid_local = dcp_local_valid_len_dev(
        base_pos + r_end, dcp_rank, dcp_world, dcp_page_size);
    const std::uint32_t eff_local_end =
        (max_valid_local < local_total_len) ? max_valid_local : local_total_len;
    if (blockIdx.x * 64u >= eff_local_end) return;

    __shared__ __align__(16) std::uint8_t s_Q_fp8[4][32][128];
    __shared__ __align__(16) std::uint8_t s_K_fp8[64][128];
    __shared__ float s_K_scale[64];
    __shared__ std::uint32_t s_K_gpos[64];
    __shared__ float s_Q_wscale[4][32];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wm = wave >> 1u;
    const std::uint32_t wn = wave & 1u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t k_vec = tid & 7u;
    const std::uint32_t k_row_off = tid >> 3u;

    {
        const std::uint32_t h = tid >> 5u;
        const std::uint32_t qr = tid & 31u;
        const std::uint32_t r = r_base + qr;
        s_Q_wscale[h][qr] = (r < rows) ? q_wscale[static_cast<std::size_t>(r) * 4u + h] : 0.0f;
    }

    for (std::uint32_t h = 0u; h < 4u; ++h) {
        #pragma unroll
        for (std::uint32_t step = 0u; step < 2u; ++step) {
            const std::uint32_t qr = step * 16u + k_row_off;
            const std::uint32_t r = r_base + qr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < rows) {
                v = *reinterpret_cast<const uint4*>(
                    q_fp8 + (static_cast<std::size_t>(r) * 4u + h) * 128u + k_vec * 16u);
            }
            if ((qr & 8u) != 0u) {
                v = make_uint4(v.z, v.w, v.x, v.y);
            }
            *reinterpret_cast<uint4*>(&s_Q_fp8[h][qr][(k_vec ^ (qr & 7u)) * 16u]) = v;
        }
    }

    const std::uint32_t q_row_l = wm * 16u + lane_lo;
    const std::uint32_t q_xor = q_row_l & 7u;
    const std::uint32_t q_kh_swiz = k_half ^ ((q_row_l >> 3u) & 1u);
    const std::uint32_t k_row0 = wn * 32u + lane_lo;
    const std::uint32_t k_row1 = wn * 32u + 16u + lane_lo;
    const std::uint32_t k0_xor = k_row0 & 7u;
    const std::uint32_t k1_xor = k_row1 & 7u;
    const std::uint32_t k0_kh_swiz = k_half ^ ((k_row0 >> 3u) & 1u);
    const std::uint32_t k1_kh_swiz = k_half ^ ((k_row1 >> 3u) & 1u);
    const std::uint32_t slot_stride = gridDim.x * 64u;

    for (std::uint32_t ls_base = blockIdx.x * 64u; ls_base < eff_local_end; ls_base += slot_stride) {
        #pragma unroll
        for (std::uint32_t step = 0u; step < 4u; ++step) {
            const std::uint32_t tk = step * 16u + k_row_off;
            const std::uint32_t lslot = ls_base + tk;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const std::uint32_t pslot = lslot < local_total_len
                ? pages.lookup(slot_id, lslot, dcp_page_size) : 0xffffffffu;
            if (pslot != 0xffffffffu) {
                v = *reinterpret_cast<const uint4*>(
                    k_cache_fp8 + static_cast<std::size_t>(pslot) * 128u + k_vec * 16u);
            }
            if ((tk & 8u) != 0u) {
                v = make_uint4(v.z, v.w, v.x, v.y);
            }
            *reinterpret_cast<uint4*>(&s_K_fp8[tk][(k_vec ^ (tk & 7u)) * 16u]) = v;
        }
        if (tid < 64u) {
            const std::uint32_t lslot = ls_base + tid;
            if (lslot < local_total_len) {
                const std::uint32_t pslot = pages.lookup(slot_id, lslot, dcp_page_size);
                s_K_scale[tid] = pslot != 0xffffffffu ? dsa_key_scale(k_cache_scales[pslot]) : 0.0f;
                s_K_gpos[tid] = pslot != 0xffffffffu ? dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size) : 0xffffffffu;
            } else {
                s_K_scale[tid] = 0.0f;
                s_K_gpos[tid] = 0xffffffffu;
            }
        }
        __syncthreads();

        float8_t total0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8_t total1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma nounroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            float8_t acc0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float8_t acc1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                const int32x2_t fa = *reinterpret_cast<const int32x2_t*>(
                    &s_Q_fp8[h][q_row_l][(ks ^ q_xor) * 16u + q_kh_swiz * 8u]);
                const int32x2_t fb0 = *reinterpret_cast<const int32x2_t*>(
                    &s_K_fp8[k_row0][(ks ^ k0_xor) * 16u + k0_kh_swiz * 8u]);
                const int32x2_t fb1 = *reinterpret_cast<const int32x2_t*>(
                    &s_K_fp8[k_row1][(ks ^ k1_xor) * 16u + k1_kh_swiz * 8u]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb1, acc1);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const float qw = s_Q_wscale[h][wm * 16u + 8u * k_half + e];
                const float r0 = acc0[e] > 0.0f ? acc0[e] : 0.0f;
                const float r1 = acc1[e] > 0.0f ? acc1[e] : 0.0f;
                total0[e] = fmaf(r0, qw, total0[e]);
                total1[e] = fmaf(r1, qw, total1[e]);
            }
        }

        const std::uint32_t lslot0 = ls_base + k_row0;
        const std::uint32_t lslot1 = ls_base + k_row1;
        const float ksc0 = s_K_scale[k_row0];
        const float ksc1 = s_K_scale[k_row1];
        const std::uint32_t gpos0 = s_K_gpos[k_row0];
        const std::uint32_t gpos1 = s_K_gpos[k_row1];
        const bool valid0 = (lslot0 < local_total_len);
        const bool valid1 = (lslot1 < local_total_len);

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t r = r_base + wm * 16u + 8u * k_half + e;
            if (r < rows) {
                const std::uint32_t q_pos = base_pos + r;
                float* out_row = scores + static_cast<std::size_t>(r) * score_stride;
                if (valid0) {
                    out_row[lslot0] = (gpos0 > q_pos) ? -3.402823466e+38f : (total0[e] * ksc0);
                }
                if (valid1) {
                    out_row[lslot1] = (gpos1 > q_pos) ? -3.402823466e+38f : (total1[e] * ksc1);
                }
            }
        }
        __syncthreads();
    }
#else
    (void)q_fp8; (void)q_wscale; (void)k_cache_fp8; (void)k_cache_scales; (void)scores;
    (void)base_pos; (void)rows; (void)local_total_len; (void)score_stride;
    (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)pages; (void)slot_id;
#endif
}

__global__ void __launch_bounds__(128) mistral5_dsa_score_bf16_wmma_small_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ weights,
    const bf16_t* __restrict__ k_cache_bf16,
    float* __restrict__ scores,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t local_total_len,
    std::uint32_t score_stride,
    float weights_scale,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::uint32_t row_offset,
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ union alignas(16) {
        std::uint16_t q[16][128];
        std::uint16_t k[64][128];
    } s_tile;
    __shared__ float s_Q_wscale[16];
    __shared__ std::uint32_t s_K_gpos[64];

    const std::uint32_t r_base = blockIdx.y * 4u;
    if (r_base >= rows) return;
    const std::uint32_t r_cnt = (rows - r_base < 4u) ? (rows - r_base) : 4u;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos + row_offset : base_pos;

    std::uint32_t q_pos[4];
    std::uint32_t eff_slot[4];
    std::uint32_t row_len[4];
    #pragma unroll
    for (std::uint32_t i = 0u; i < 4u; ++i) {
        if (i < r_cnt) {
            const std::uint32_t r = r_base + i;
            q_pos[i] = batch_desc != nullptr ? batch_desc->row_pos[row_offset + r] : (bp + r);
            eff_slot[i] = batch_desc != nullptr ? batch_desc->row_slot[row_offset + r] : slot_id;
            row_len[i] = eff_slot[i] == 0xffffffffu
                ? 0u
                : (batch_desc != nullptr
                    ? dcp_local_valid_len_dev(q_pos[i] + 1u, dcp_rank, dcp_world, dcp_page_size)
                    : (step_desc != nullptr ? step_desc->dcp_owned_tokens : local_total_len));
            row_len[i] = min(row_len[i], score_stride);
        } else {
            q_pos[i] = 0u;
            eff_slot[i] = 0xffffffffu;
            row_len[i] = 0u;
        }
    }

    if ((eff_slot[0] & eff_slot[1] & eff_slot[2] & eff_slot[3]) == 0xffffffffu) return;

    const std::uint32_t d0 = lane * 4u;
    #pragma unroll
    for (std::uint32_t qr = 0u; qr < 4u; ++qr) {
        const std::uint32_t q_row_id = qr * 4u + wave;
        if (qr < r_cnt && eff_slot[qr] != 0xffffffffu) {
            const std::uint32_t r = r_base + qr;
            const bf16_t* qh = q + (static_cast<std::size_t>(r) * 4u + wave) * 128u;
            *reinterpret_cast<uint2*>(&s_tile.q[q_row_id][d0]) =
                *reinterpret_cast<const uint2*>(qh + d0);
            if (lane == 0u) {
                s_Q_wscale[q_row_id] =
                    bf16_to_f32_dsa(weights[static_cast<std::size_t>(r) * 4u + wave]) * weights_scale;
            }
        } else {
            *reinterpret_cast<uint2*>(&s_tile.q[q_row_id][d0]) = make_uint2(0u, 0u);
            if (lane == 0u) s_Q_wscale[q_row_id] = 0.0f;
        }
    }
    __syncthreads();

    short8_t fa[8];
    #pragma unroll
    for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
        fa[ks] = __builtin_bit_cast(
            short8_t, *reinterpret_cast<const uint4*>(&s_tile.q[lane_lo][ks * 16u + k_half * 8u]));
    }
    const std::uint32_t ra = k_half * 2u;
    const std::uint32_t rb = ra + 1u;
    const float wa0 = s_Q_wscale[ra * 4u + 0u];
    const float wa1 = s_Q_wscale[ra * 4u + 1u];
    const float wa2 = s_Q_wscale[ra * 4u + 2u];
    const float wa3 = s_Q_wscale[ra * 4u + 3u];
    const float wb0 = s_Q_wscale[rb * 4u + 0u];
    const float wb1 = s_Q_wscale[rb * 4u + 1u];
    const float wb2 = s_Q_wscale[rb * 4u + 2u];
    const float wb3 = s_Q_wscale[rb * 4u + 3u];
    __syncthreads();

    const std::uint32_t k_vec = tid & 15u;
    const std::uint32_t k_row_off = tid >> 4u;
    const std::uint32_t row_k = wave * 16u + lane_lo;
    const std::uint32_t row_k_xor = row_k & 7u;
    const std::uint32_t slot_stride = gridDim.x * 64u;

    std::uint32_t visited = 0u;
    for (std::uint32_t u = 0u; u < r_cnt; ++u) {
        if ((visited & (1u << u)) != 0u || eff_slot[u] == 0xffffffffu) continue;
        const std::uint32_t cur_slot = eff_slot[u];
        std::uint32_t grp_mask = 0u;
        std::uint32_t max_len = 0u;
        for (std::uint32_t v = u; v < r_cnt; ++v) {
            if (eff_slot[v] == cur_slot) {
                grp_mask |= (1u << v);
                visited |= (1u << v);
                if (row_len[v] > max_len) max_len = row_len[v];
            }
        }
        const bool do_a = (grp_mask & (1u << ra)) != 0u;
        const bool do_b = (grp_mask & (1u << rb)) != 0u;
        float* out_a = do_a ? (scores + static_cast<std::size_t>(r_base + ra) * score_stride) : nullptr;
        float* out_b = do_b ? (scores + static_cast<std::size_t>(r_base + rb) * score_stride) : nullptr;
        const std::uint32_t qp_a = q_pos[ra];
        const std::uint32_t qp_b = q_pos[rb];
        const std::uint32_t len_a = row_len[ra];
        const std::uint32_t len_b = row_len[rb];

        for (std::uint32_t ls_base = blockIdx.x * 64u; ls_base < max_len; ls_base += slot_stride) {
            #pragma unroll
            for (std::uint32_t step = 0u; step < 8u; ++step) {
                const std::uint32_t tk = step * 8u + k_row_off;
                const std::uint32_t lslot = ls_base + tk;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                const std::uint32_t pslot = lslot < max_len
                    ? pages.lookup(cur_slot, lslot, dcp_page_size) : 0xffffffffu;
                if (pslot != 0xffffffffu) {
                    v = *reinterpret_cast<const uint4*>(
                        k_cache_bf16 + static_cast<std::size_t>(pslot) * 128u + k_vec * 8u);
                }
                if (k_vec == 0u) {
                    s_K_gpos[tk] = pslot != 0xffffffffu
                        ? dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size) : 0xffffffffu;
                }
                *reinterpret_cast<uint4*>(&s_tile.k[tk][(k_vec ^ (tk & 7u)) * 8u]) = v;
            }
            __syncthreads();

            float8_t acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                const std::uint32_t c16 = (ks * 2u + k_half) ^ row_k_xor;
                const short8_t fb = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_tile.k[row_k][c16 * 8u]));
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa[ks], fb, acc);
            }

            const std::uint32_t lslot = ls_base + row_k;
            if (lslot < max_len) {
                const std::uint32_t gpos = s_K_gpos[row_k];
                if (do_a && lslot < len_a) {
                    const float r0 = acc[0] > 0.0f ? acc[0] : 0.0f;
                    const float r1 = acc[1] > 0.0f ? acc[1] : 0.0f;
                    const float r2 = acc[2] > 0.0f ? acc[2] : 0.0f;
                    const float r3 = acc[3] > 0.0f ? acc[3] : 0.0f;
                    const float s = fmaf(r0, wa0, fmaf(r1, wa1, fmaf(r2, wa2, r3 * wa3)));
                    out_a[lslot] = (gpos > qp_a) ? -3.402823466e+38f : s;
                }
                if (do_b && lslot < len_b) {
                    const float r4 = acc[4] > 0.0f ? acc[4] : 0.0f;
                    const float r5 = acc[5] > 0.0f ? acc[5] : 0.0f;
                    const float r6 = acc[6] > 0.0f ? acc[6] : 0.0f;
                    const float r7 = acc[7] > 0.0f ? acc[7] : 0.0f;
                    const float s = fmaf(r4, wb0, fmaf(r5, wb1, fmaf(r6, wb2, r7 * wb3)));
                    out_b[lslot] = (gpos > qp_b) ? -3.402823466e+38f : s;
                }
            }
            __syncthreads();
        }
    }
#else
    (void)q; (void)weights; (void)k_cache_bf16; (void)scores;
    (void)base_pos; (void)rows; (void)local_total_len; (void)score_stride;
    (void)weights_scale; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)step_desc; (void)batch_desc; (void)row_offset;
    (void)pages; (void)slot_id;
#endif
}

__global__ void __launch_bounds__(128) mistral5_dsa_score_bf16_wmma_tiled_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ weights,
    const bf16_t* __restrict__ k_cache_bf16,
    float* __restrict__ scores,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t local_total_len,
    std::uint32_t score_stride,
    float weights_scale,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t r_base = blockIdx.y * 32u;
    if (r_base >= rows) return;
    const std::uint32_t r_end = (r_base + 32u < rows) ? (r_base + 32u) : rows;
    const std::uint32_t max_valid_local = dcp_local_valid_len_dev(
        base_pos + r_end, dcp_rank, dcp_world, dcp_page_size);
    const std::uint32_t eff_local_end =
        (max_valid_local < local_total_len) ? max_valid_local : local_total_len;
    if (blockIdx.x * 64u >= eff_local_end) return;

    __shared__ __align__(16) std::uint16_t s_Q_bf16[32][128];
    __shared__ __align__(16) std::uint16_t s_K_bf16[64][128];
    __shared__ std::uint32_t s_K_gpos[64];
    __shared__ float s_Q_wscale[4][32];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wm = wave >> 1u;
    const std::uint32_t wn = wave & 1u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t k_vec = tid & 15u;
    const std::uint32_t k_row_off = tid >> 4u;

    {
        const std::uint32_t h = tid >> 5u;
        const std::uint32_t qr = tid & 31u;
        const std::uint32_t r = r_base + qr;
        s_Q_wscale[h][qr] = (r < rows)
            ? (bf16_to_f32_dsa(weights[static_cast<std::size_t>(r) * 4u + h]) * weights_scale)
            : 0.0f;
    }

    const std::uint32_t q_row_l = wm * 16u + lane_lo;
    const std::uint32_t q_xor = q_row_l & 7u;
    const std::uint32_t k_row0 = wn * 32u + lane_lo;
    const std::uint32_t k_row1 = wn * 32u + 16u + lane_lo;
    const std::uint32_t k0_xor = k_row0 & 7u;
    const std::uint32_t k1_xor = k_row1 & 7u;
    const std::uint32_t slot_stride = gridDim.x * 64u;

    for (std::uint32_t ls_base = blockIdx.x * 64u; ls_base < eff_local_end; ls_base += slot_stride) {
        #pragma unroll
        for (std::uint32_t step = 0u; step < 8u; ++step) {
            const std::uint32_t tk = step * 8u + k_row_off;
            const std::uint32_t lslot = ls_base + tk;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const std::uint32_t pslot = lslot < local_total_len
                ? pages.lookup(slot_id, lslot, dcp_page_size) : 0xffffffffu;
            if (pslot != 0xffffffffu) {
                v = *reinterpret_cast<const uint4*>(
                    k_cache_bf16 + static_cast<std::size_t>(pslot) * 128u + k_vec * 8u);
            }
            if (k_vec == 0u) {
                s_K_gpos[tk] = pslot != 0xffffffffu
                    ? dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size) : 0xffffffffu;
            }
            *reinterpret_cast<uint4*>(&s_K_bf16[tk][(k_vec ^ (tk & 7u)) * 8u]) = v;
        }

        float8_t total0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8_t total1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma nounroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            #pragma unroll
            for (std::uint32_t step = 0u; step < 4u; ++step) {
                const std::uint32_t qr = step * 8u + k_row_off;
                const std::uint32_t r = r_base + qr;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < rows) {
                    v = *reinterpret_cast<const uint4*>(
                        q + (static_cast<std::size_t>(r) * 4u + h) * 128u + k_vec * 8u);
                }
                *reinterpret_cast<uint4*>(&s_Q_bf16[qr][(k_vec ^ (qr & 7u)) * 8u]) = v;
            }
            __syncthreads();

            float8_t acc0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float8_t acc1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                const std::uint32_t c_base = ks * 2u + k_half;
                const short8_t fa = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_Q_bf16[q_row_l][(c_base ^ q_xor) * 8u]));
                const short8_t fb0 = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_K_bf16[k_row0][(c_base ^ k0_xor) * 8u]));
                const short8_t fb1 = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_K_bf16[k_row1][(c_base ^ k1_xor) * 8u]));
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa, fb0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa, fb1, acc1);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const float qw = s_Q_wscale[h][wm * 16u + 8u * k_half + e];
                const float r0 = acc0[e] > 0.0f ? acc0[e] : 0.0f;
                const float r1 = acc1[e] > 0.0f ? acc1[e] : 0.0f;
                total0[e] = fmaf(r0, qw, total0[e]);
                total1[e] = fmaf(r1, qw, total1[e]);
            }
            __syncthreads();
        }

        const std::uint32_t lslot0 = ls_base + k_row0;
        const std::uint32_t lslot1 = ls_base + k_row1;
        const std::uint32_t gpos0 = s_K_gpos[k_row0];
        const std::uint32_t gpos1 = s_K_gpos[k_row1];
        const bool valid0 = (lslot0 < local_total_len);
        const bool valid1 = (lslot1 < local_total_len);

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t r = r_base + wm * 16u + 8u * k_half + e;
            if (r < rows) {
                const std::uint32_t q_pos = base_pos + r;
                float* out_row = scores + static_cast<std::size_t>(r) * score_stride;
                if (valid0) {
                    out_row[lslot0] = (gpos0 > q_pos) ? -3.402823466e+38f : total0[e];
                }
                if (valid1) {
                    out_row[lslot1] = (gpos1 > q_pos) ? -3.402823466e+38f : total1[e];
                }
            }
        }
        // 全 wave が位置情報を読み終えてから次のタイルで上書きする。
        __syncthreads();
    }
#else
    (void)q; (void)weights; (void)k_cache_bf16; (void)scores;
    (void)base_pos; (void)rows; (void)local_total_len; (void)score_stride;
    (void)weights_scale; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)pages; (void)slot_id;
#endif
}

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
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    __shared__ __align__(16) std::uint8_t s_Q_fp8[4][16][128];
    __shared__ float s_Q_wscale[4][16];
    __shared__ __align__(16) std::uint8_t s_K_fp8[16][128];
    __shared__ float s_K_scale[16];
    __shared__ std::uint32_t s_K_gpos[16];
    __shared__ float s_part[4][16][16];

    const std::uint32_t ls_base = blockIdx.x * 16u;
    const std::uint32_t r_base = blockIdx.y * 16u;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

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

    for (std::uint32_t tk = wave; tk < 16u; tk += 4u) {
        const std::uint32_t lslot = ls_base + tk;
        const std::uint32_t d0 = lane * 4u;
        const std::uint32_t pslot = lslot < local_total_len
            ? pages.lookup(slot_id, lslot, dcp_page_size) : 0xffffffffu;
        if (pslot != 0xffffffffu) {
            *reinterpret_cast<std::uint32_t*>(&s_K_fp8[tk][d0]) =
                *reinterpret_cast<const std::uint32_t*>(k_cache_fp8 + static_cast<std::size_t>(pslot) * 128u + d0);
            if (lane == 0u) {
                s_K_scale[tk] = dsa_key_scale(k_cache_scales[pslot]);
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
    (void)pages; (void)slot_id;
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
    DsaScorePages pages,
    std::uint32_t slot_id) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos + row_offset : base_pos;
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row_offset + row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row_offset + row] : slot_id;
    if (eff_slot == 0xffffffffu) return;
    const std::uint32_t local_len = batch_desc != nullptr
        ? dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size)
        : (step_desc != nullptr ? step_desc->dcp_owned_tokens : local_total_len);
    float* out_row = scores + static_cast<std::size_t>(row) * score_stride;
    const std::uint32_t slot_stride = gridDim.x * 4u;

    for (std::uint32_t lslot = blockIdx.x * 4u + wave; lslot < min(local_len, score_stride); lslot += slot_stride) {
        const std::uint32_t gpos = dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size);
        if (gpos > q_pos) {
            if (lane == 0u) out_row[lslot] = -3.402823466e+38f;
            continue;
        }

        const std::uint32_t pslot = pages.lookup(eff_slot, lslot, dcp_page_size);
        if (pslot == 0xffffffffu) {
            if (lane == 0u) out_row[lslot] = -3.402823466e+38f;
            continue;
        }
        const float k_scale = fp8_indexer != 0u ? dsa_key_scale(k_cache_scales[pslot]) : 1.0f;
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
    constexpr std::uint32_t kLdsCandCap = 3584u;
    __shared__ union {
        std::uint32_t hist[4096];
        struct {
            std::uint32_t idx[kLdsCandCap];
            std::uint32_t key[kLdsCandCap];
        } cand;
    } s_u;
    __shared__ std::uint32_t s_subhist[256];
    __shared__ std::uint32_t s_block[256];
    __shared__ std::uint32_t s_wave_cnt[8];
    __shared__ std::uint32_t s_wave_off[8];
    __shared__ std::uint32_t s_b0;
    __shared__ std::uint32_t s_gt0;
    __shared__ std::uint32_t s_eq0;
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_remaining;
    __shared__ std::uint32_t s_write_gt;
    __shared__ std::uint32_t s_write_eq;
    __shared__ std::uint32_t s_tie_written;

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos + row_offset : base_pos;
    if (batch_desc != nullptr && batch_desc->row_slot[row_offset + row] == 0xffffffffu) {
        if (tid == 0u) topk_counts[row] = 0u;
        return;
    }
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row_offset + row] : (bp + row);
    const std::uint32_t global_valid = q_pos + 1u;
    const std::uint32_t valid_len = min(
        dcp_local_valid_len_dev(global_valid, dcp_rank, dcp_world, dcp_page_size),
        step_desc != nullptr && batch_desc == nullptr ? min(score_stride, step_desc->dcp_owned_tokens) : score_stride);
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

    for (std::uint32_t b = tid; b < 4096u; b += 256u) {
        s_u.hist[b] = 0u;
    }
    __syncthreads();

    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(row_scores) & 15u) == 0u);
    if (aligned16) {
        const std::uint32_t vlen = valid_len >> 2u;
        const float4* __restrict__ vscores = reinterpret_cast<const float4*>(row_scores);
        for (std::uint32_t v = tid; v < vlen; v += 256u) {
            const float4 f = vscores[v];
            atomicAdd(&s_u.hist[float_to_ordered_u32(f.x) >> 20u], 1u);
            atomicAdd(&s_u.hist[float_to_ordered_u32(f.y) >> 20u], 1u);
            atomicAdd(&s_u.hist[float_to_ordered_u32(f.z) >> 20u], 1u);
            atomicAdd(&s_u.hist[float_to_ordered_u32(f.w) >> 20u], 1u);
        }
        const std::uint32_t tail = vlen << 2u;
        if (tail + tid < valid_len) {
            atomicAdd(&s_u.hist[float_to_ordered_u32(row_scores[tail + tid]) >> 20u], 1u);
        }
    } else {
        for (std::uint32_t j = tid; j < valid_len; j += 256u) {
            atomicAdd(&s_u.hist[float_to_ordered_u32(row_scores[j]) >> 20u], 1u);
        }
    }
    __syncthreads();

    find_radix_bucket_desc_256(
        s_u.hist, 4096u, tid, wid, lane, s_block, s_wave_cnt, topk,
        s_b0, s_gt0, s_eq0, s_remaining);
    if (tid == 0u) {
        s_prefix = s_b0 << 20u;
        s_write_gt = 0u;
        s_write_eq = 0u;
        s_tie_written = 0u;
    }
    __syncthreads();

    auto refine_lds_cands = [&](std::uint32_t cand_n, std::uint32_t base_gt, std::uint32_t rem_in,
                                std::uint32_t start_shift) {
        if (rem_in == cand_n) {
            for (std::uint32_t k = tid; k < cand_n; k += 256u) {
                const std::uint32_t j = s_u.cand.idx[k];
                const std::uint32_t dst = base_gt + k;
                if (dst < topk) {
                    out_idx[dst] = static_cast<std::int32_t>(
                        dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
                    if (out_sc != nullptr) out_sc[dst] = row_scores[j];
                }
            }
            if (tid == 0u) topk_counts[row] = topk;
            return;
        }

        std::uint32_t bits_left = start_shift;
        while (bits_left > 0u) {
            const std::uint32_t step_bits = (bits_left >= 8u) ? 8u : bits_left;
            const std::uint32_t shift = bits_left - step_bits;
            const std::uint32_t nbuckets = 1u << step_bits;
            const std::uint32_t bmask = nbuckets - 1u;
            const std::uint32_t pmask = ~((1u << bits_left) - 1u);
            if (tid < nbuckets) s_subhist[tid] = 0u;
            __syncthreads();
            const std::uint32_t cur_prefix = s_prefix;
            for (std::uint32_t k = tid; k < cand_n; k += 256u) {
                const std::uint32_t key = s_u.cand.key[k];
                if ((key & pmask) == cur_prefix) {
                    atomicAdd(&s_subhist[(key >> shift) & bmask], 1u);
                }
            }
            __syncthreads();
            if (nbuckets == 256u) {
                std::uint32_t chosen_loc = 0u, gt_loc = 0u, eq_loc = 0u, rem_loc = 0u;
                find_radix_bucket_desc_256(
                    s_subhist, 256u, tid, wid, lane, s_block, s_wave_cnt, s_remaining,
                    chosen_loc, gt_loc, eq_loc, rem_loc);
                if (tid == 0u) {
                    s_prefix = cur_prefix | (chosen_loc << shift);
                    s_remaining = rem_loc;
                }
            } else {
                if (tid == 0u) {
                    std::uint32_t rem = s_remaining;
                    std::uint32_t chosen = 0u;
                    for (int b = static_cast<int>(nbuckets) - 1; b >= 0; --b) {
                        const std::uint32_t cnt = s_subhist[b];
                        if (rem <= cnt) {
                            chosen = static_cast<std::uint32_t>(b);
                            break;
                        }
                        rem -= cnt;
                    }
                    s_prefix = cur_prefix | (chosen << shift);
                    s_remaining = rem;
                }
            }
            __syncthreads();
            bits_left = shift;
        }

        const std::uint32_t thresh = s_prefix;
        if (tid == 0u) {
            s_write_gt = 0u;
            s_tie_written = 0u;
        }
        __syncthreads();

        for (std::uint32_t chunk = 0u; chunk < cand_n; chunk += 256u) {
            const std::uint32_t already = s_write_gt;
            if (already >= rem_in) break;
            const std::uint32_t k = chunk + tid;
            const bool is_gt = (k < cand_n) && (s_u.cand.key[k] > thresh);
            if (__syncthreads_or(is_gt) == 0) continue;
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
                const std::uint32_t rel = already + s_wave_off[wid] + lane_off;
                if (rel < rem_in) {
                    const std::uint32_t j = s_u.cand.idx[k];
                    const std::uint32_t dst = base_gt + rel;
                    out_idx[dst] = static_cast<std::int32_t>(
                        dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
                    if (out_sc != nullptr) out_sc[dst] = row_scores[j];
                }
            }
            __syncthreads();
        }

        const std::uint32_t gt_in_b = s_write_gt < rem_in ? s_write_gt : rem_in;
        const std::uint32_t need = rem_in - gt_in_b;
        if (need > 0u) {
            for (std::uint32_t chunk = 0u; chunk < cand_n; chunk += 256u) {
                const std::uint32_t already = s_tie_written;
                if (already >= need) break;
                const std::uint32_t k = chunk + tid;
                const bool is_tie = (k < cand_n) && (s_u.cand.key[k] == thresh);
                if (__syncthreads_or(is_tie) == 0) continue;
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
                        const std::uint32_t j = s_u.cand.idx[k];
                        const std::uint32_t dst = base_gt + gt_in_b + tie_rank;
                        out_idx[dst] = static_cast<std::int32_t>(
                            dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
                        if (out_sc != nullptr) out_sc[dst] = row_scores[j];
                    }
                }
                __syncthreads();
            }
        }
        if (tid == 0u) {
            topk_counts[row] = base_gt + gt_in_b + (s_tie_written < need ? s_tie_written : need);
        }
    };

    auto scatter_and_collect_prefix = [&](std::uint32_t prefix_shift, std::uint32_t target_bucket) {
        for (std::uint32_t chunk = 0u; chunk < valid_len; chunk += 1024u) {
            const std::uint32_t j0 = chunk + tid * 4u;
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::uint32_t keys[4] = {0u, 0u, 0u, 0u};
            std::uint32_t gt_mask = 0u;
            std::uint32_t eq_mask = 0u;
            if (aligned16 && j0 + 4u <= valid_len) {
                const float4 f = *reinterpret_cast<const float4*>(row_scores + j0);
                sc[0] = f.x; sc[1] = f.y; sc[2] = f.z; sc[3] = f.w;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    const std::uint32_t k = float_to_ordered_u32(sc[e]);
                    keys[e] = k;
                    const std::uint32_t bk = k >> prefix_shift;
                    if (bk > target_bucket) gt_mask |= (1u << e);
                    else if (bk == target_bucket) eq_mask |= (1u << e);
                }
            } else {
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    if (j0 + e < valid_len) {
                        sc[e] = row_scores[j0 + e];
                        const std::uint32_t k = float_to_ordered_u32(sc[e]);
                        keys[e] = k;
                        const std::uint32_t bk = k >> prefix_shift;
                        if (bk > target_bucket) gt_mask |= (1u << e);
                        else if (bk == target_bucket) eq_mask |= (1u << e);
                    }
                }
            }

            if (__syncthreads_or(gt_mask != 0u) != 0) {
                const std::uint32_t already = s_write_gt;
                const std::uint32_t cnt = __popc(gt_mask);
                const std::uint32_t loff = wave32_scan_excl_u32_dsa(cnt, lane);
                const std::uint32_t wtot = __shfl(loff + cnt, 31, 32);
                if (lane == 0u) s_wave_cnt[wid] = wtot;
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
                if (gt_mask != 0u) {
                    std::uint32_t dst = already + s_wave_off[wid] + loff;
                    #pragma unroll
                    for (std::uint32_t e = 0u; e < 4u; ++e) {
                        if ((gt_mask & (1u << e)) != 0u) {
                            if (dst < topk) {
                                out_idx[dst] = static_cast<std::int32_t>(
                                    dcp_global_pos_dev(j0 + e, dcp_rank, dcp_world, dcp_page_size));
                                if (out_sc != nullptr) out_sc[dst] = sc[e];
                            }
                            ++dst;
                        }
                    }
                }
                __syncthreads();
            }

            if (__syncthreads_or(eq_mask != 0u) != 0) {
                const std::uint32_t already = s_write_eq;
                const std::uint32_t cnt = __popc(eq_mask);
                const std::uint32_t loff = wave32_scan_excl_u32_dsa(cnt, lane);
                const std::uint32_t wtot = __shfl(loff + cnt, 31, 32);
                if (lane == 0u) s_wave_cnt[wid] = wtot;
                __syncthreads();
                if (tid == 0u) {
                    std::uint32_t acc = 0u;
                    for (std::uint32_t w = 0u; w < 8u; ++w) {
                        s_wave_off[w] = acc;
                        acc += s_wave_cnt[w];
                    }
                    s_write_eq = already + acc;
                }
                __syncthreads();
                if (eq_mask != 0u) {
                    std::uint32_t dst = already + s_wave_off[wid] + loff;
                    #pragma unroll
                    for (std::uint32_t e = 0u; e < 4u; ++e) {
                        if ((eq_mask & (1u << e)) != 0u) {
                            if (dst < kLdsCandCap) {
                                s_u.cand.idx[dst] = j0 + e;
                                s_u.cand.key[dst] = keys[e];
                            }
                            ++dst;
                        }
                    }
                }
                __syncthreads();
            }
        }
    };

    const std::uint32_t b0 = s_b0;
    const std::uint32_t gt0 = s_gt0;
    const std::uint32_t eq0 = s_eq0;
    const std::uint32_t rem0 = s_remaining;

    if (eq0 <= kLdsCandCap) {
        scatter_and_collect_prefix(20u, b0);
        refine_lds_cands(eq0, gt0, rem0, 20u);
        return;
    }

    for (std::uint32_t b = tid; b < 1024u; b += 256u) {
        s_u.hist[b] = 0u;
    }
    __syncthreads();

    const std::uint32_t prefix0 = s_prefix;
    if (aligned16) {
        const std::uint32_t vlen = valid_len >> 2u;
        const float4* __restrict__ vscores = reinterpret_cast<const float4*>(row_scores);
        for (std::uint32_t v = tid; v < vlen; v += 256u) {
            const float4 f = vscores[v];
            const std::uint32_t k0 = float_to_ordered_u32(f.x);
            const std::uint32_t k1 = float_to_ordered_u32(f.y);
            const std::uint32_t k2 = float_to_ordered_u32(f.z);
            const std::uint32_t k3 = float_to_ordered_u32(f.w);
            if ((k0 & 0xfff00000u) == prefix0) atomicAdd(&s_u.hist[(k0 >> 10u) & 0x3ffu], 1u);
            if ((k1 & 0xfff00000u) == prefix0) atomicAdd(&s_u.hist[(k1 >> 10u) & 0x3ffu], 1u);
            if ((k2 & 0xfff00000u) == prefix0) atomicAdd(&s_u.hist[(k2 >> 10u) & 0x3ffu], 1u);
            if ((k3 & 0xfff00000u) == prefix0) atomicAdd(&s_u.hist[(k3 >> 10u) & 0x3ffu], 1u);
        }
        const std::uint32_t tail = vlen << 2u;
        if (tail + tid < valid_len) {
            const std::uint32_t k = float_to_ordered_u32(row_scores[tail + tid]);
            if ((k & 0xfff00000u) == prefix0) atomicAdd(&s_u.hist[(k >> 10u) & 0x3ffu], 1u);
        }
    } else {
        for (std::uint32_t j = tid; j < valid_len; j += 256u) {
            const std::uint32_t k = float_to_ordered_u32(row_scores[j]);
            if ((k & 0xfff00000u) == prefix0) atomicAdd(&s_u.hist[(k >> 10u) & 0x3ffu], 1u);
        }
    }
    __syncthreads();

    {
        std::uint32_t b1_loc = 0u, gt1_loc = 0u, eq1_loc = 0u, rem1_loc = 0u;
        find_radix_bucket_desc_256(
            s_u.hist, 1024u, tid, wid, lane, s_block, s_wave_cnt, s_remaining,
            b1_loc, gt1_loc, eq1_loc, rem1_loc);
        if (tid == 0u) {
            s_prefix = prefix0 | (b1_loc << 10u);
            s_gt0 = gt0 + gt1_loc;
            s_eq0 = eq1_loc;
            s_remaining = rem1_loc;
        }
        __syncthreads();
    }

    const std::uint32_t gt1_tot = s_gt0;
    const std::uint32_t eq1 = s_eq0;
    const std::uint32_t rem1 = s_remaining;
    const std::uint32_t prefix1 = s_prefix;

    if (eq1 <= kLdsCandCap) {
        scatter_and_collect_prefix(10u, prefix1 >> 10u);
        refine_lds_cands(eq1, gt1_tot, rem1, 10u);
        return;
    }

    for (std::uint32_t b = tid; b < 1024u; b += 256u) {
        s_u.hist[b] = 0u;
    }
    __syncthreads();
    if (aligned16) {
        const std::uint32_t vlen = valid_len >> 2u;
        const float4* __restrict__ vscores = reinterpret_cast<const float4*>(row_scores);
        for (std::uint32_t v = tid; v < vlen; v += 256u) {
            const float4 f = vscores[v];
            const std::uint32_t k0 = float_to_ordered_u32(f.x);
            const std::uint32_t k1 = float_to_ordered_u32(f.y);
            const std::uint32_t k2 = float_to_ordered_u32(f.z);
            const std::uint32_t k3 = float_to_ordered_u32(f.w);
            if ((k0 & 0xfffffc00u) == prefix1) atomicAdd(&s_u.hist[k0 & 0x3ffu], 1u);
            if ((k1 & 0xfffffc00u) == prefix1) atomicAdd(&s_u.hist[k1 & 0x3ffu], 1u);
            if ((k2 & 0xfffffc00u) == prefix1) atomicAdd(&s_u.hist[k2 & 0x3ffu], 1u);
            if ((k3 & 0xfffffc00u) == prefix1) atomicAdd(&s_u.hist[k3 & 0x3ffu], 1u);
        }
        const std::uint32_t tail = vlen << 2u;
        if (tail + tid < valid_len) {
            const std::uint32_t k = float_to_ordered_u32(row_scores[tail + tid]);
            if ((k & 0xfffffc00u) == prefix1) atomicAdd(&s_u.hist[k & 0x3ffu], 1u);
        }
    } else {
        for (std::uint32_t j = tid; j < valid_len; j += 256u) {
            const std::uint32_t k = float_to_ordered_u32(row_scores[j]);
            if ((k & 0xfffffc00u) == prefix1) atomicAdd(&s_u.hist[k & 0x3ffu], 1u);
        }
    }
    __syncthreads();

    {
        std::uint32_t b2_loc = 0u, gt2_loc = 0u, eq2_loc = 0u, rem2_loc = 0u;
        find_radix_bucket_desc_256(
            s_u.hist, 1024u, tid, wid, lane, s_block, s_wave_cnt, s_remaining,
            b2_loc, gt2_loc, eq2_loc, rem2_loc);
        if (tid == 0u) {
            s_prefix = prefix1 | b2_loc;
            s_remaining = rem2_loc;
            s_write_gt = 0u;
            s_tie_written = 0u;
        }
        __syncthreads();
    }

    const std::uint32_t thresh = s_prefix;
    for (std::uint32_t chunk = 0u; chunk < valid_len; chunk += 1024u) {
        const std::uint32_t already = s_write_gt;
        if (already >= topk) break;
        const std::uint32_t j0 = chunk + tid * 4u;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        std::uint32_t gt_mask = 0u;
        if (aligned16 && j0 + 4u <= valid_len) {
            const float4 f = *reinterpret_cast<const float4*>(row_scores + j0);
            sc[0] = f.x; sc[1] = f.y; sc[2] = f.z; sc[3] = f.w;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                if (float_to_ordered_u32(sc[e]) > thresh) gt_mask |= (1u << e);
            }
        } else {
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                if (j0 + e < valid_len) {
                    sc[e] = row_scores[j0 + e];
                    if (float_to_ordered_u32(sc[e]) > thresh) gt_mask |= (1u << e);
                }
            }
        }
        if (__syncthreads_or(gt_mask != 0u) == 0) continue;
        const std::uint32_t cnt = __popc(gt_mask);
        const std::uint32_t loff = wave32_scan_excl_u32_dsa(cnt, lane);
        const std::uint32_t wtot = __shfl(loff + cnt, 31, 32);
        if (lane == 0u) s_wave_cnt[wid] = wtot;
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
        if (gt_mask != 0u) {
            std::uint32_t dst = already + s_wave_off[wid] + loff;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                if ((gt_mask & (1u << e)) != 0u) {
                    if (dst < topk) {
                        out_idx[dst] = static_cast<std::int32_t>(
                            dcp_global_pos_dev(j0 + e, dcp_rank, dcp_world, dcp_page_size));
                        if (out_sc != nullptr) out_sc[dst] = sc[e];
                    }
                    ++dst;
                }
            }
        }
        __syncthreads();
    }

    const std::uint32_t base_written = s_write_gt < topk ? s_write_gt : topk;
    const std::uint32_t need = topk - base_written;
    if (need > 0u) {
        for (std::uint32_t chunk = 0u; chunk < valid_len; chunk += 1024u) {
            const std::uint32_t already = s_tie_written;
            if (already >= need) break;
            const std::uint32_t j0 = chunk + tid * 4u;
            float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::uint32_t tie_mask = 0u;
            if (aligned16 && j0 + 4u <= valid_len) {
                const float4 f = *reinterpret_cast<const float4*>(row_scores + j0);
                sc[0] = f.x; sc[1] = f.y; sc[2] = f.z; sc[3] = f.w;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    if (float_to_ordered_u32(sc[e]) == thresh) tie_mask |= (1u << e);
                }
            } else {
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    if (j0 + e < valid_len) {
                        sc[e] = row_scores[j0 + e];
                        if (float_to_ordered_u32(sc[e]) == thresh) tie_mask |= (1u << e);
                    }
                }
            }
            if (__syncthreads_or(tie_mask != 0u) == 0) continue;
            const std::uint32_t cnt = __popc(tie_mask);
            const std::uint32_t loff = wave32_scan_excl_u32_dsa(cnt, lane);
            const std::uint32_t wtot = __shfl(loff + cnt, 31, 32);
            if (lane == 0u) s_wave_cnt[wid] = wtot;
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
            if (tie_mask != 0u) {
                std::uint32_t tie_rank = already + s_wave_off[wid] + loff;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    if ((tie_mask & (1u << e)) != 0u) {
                        if (tie_rank < need) {
                            const std::uint32_t dst = base_written + tie_rank;
                            out_idx[dst] = static_cast<std::int32_t>(
                                dcp_global_pos_dev(j0 + e, dcp_rank, dcp_world, dcp_page_size));
                            if (out_sc != nullptr) out_sc[dst] = sc[e];
                        }
                        ++tie_rank;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        topk_counts[row] = base_written + (s_tie_written < need ? s_tie_written : need);
    }
}

// ============================================================================
// Pillar 3.2: 4-step Deterministic Multi-CTA Radix Top-K (L > 2048, small rows)
// Produces the 100% identical Top-K index set (including lowest-index ties)
// as mistral5_dsa_topk_kernel while saturating R9700 CUs across chunks of L.
// ============================================================================

__global__ void __launch_bounds__(256) mistral5_dsa_topk_multi_hist_kernel(
    const float* __restrict__ scores,
    std::int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_scores_out,
    std::uint32_t* __restrict__ topk_counts,
    std::uint32_t* __restrict__ part_hist,
    std::uint32_t* __restrict__ state,
    std::uint32_t base_pos,
    std::uint32_t score_stride,
    std::uint32_t topk,
    std::uint32_t num_ctas,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    std::uint32_t row_offset) {
    __shared__ __align__(16) std::uint32_t s_hist[2048];
    const std::uint32_t cta = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;

    std::uint32_t* st = state + static_cast<std::size_t>(row) * kDsaTopkMultiCtaStateWords;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos + row_offset : base_pos;
    if (batch_desc != nullptr && batch_desc->row_slot[row_offset + row] == 0xffffffffu) {
        if (cta == 0u && tid == 0u) {
            topk_counts[row] = 0u;
            st[0] = 1u;
            st[1] = 0u;
        }
        return;
    }
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row_offset + row] : (bp + row);
    const std::uint32_t valid_len = min(
        dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size),
        step_desc != nullptr && batch_desc == nullptr ? min(score_stride, step_desc->dcp_owned_tokens) : score_stride);
    const float* row_scores = scores + static_cast<std::size_t>(row) * score_stride;

    if (valid_len <= topk) {
        std::int32_t* out_idx = topk_indices + static_cast<std::size_t>(row) * topk;
        float* out_sc = topk_scores_out != nullptr
            ? (topk_scores_out + static_cast<std::size_t>(row) * topk)
            : nullptr;
        const std::uint32_t stride = num_ctas * 256u;
        for (std::uint32_t j = cta * 256u + tid; j < valid_len; j += stride) {
            out_idx[j] = static_cast<std::int32_t>(
                dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
            if (out_sc != nullptr) out_sc[j] = row_scores[j];
        }
        if (cta == 0u && tid == 0u) {
            topk_counts[row] = valid_len;
            st[0] = 1u;
            st[1] = valid_len;
        }
        return;
    }

    if (cta == 0u && tid == 0u) {
        st[0] = 0u;
        st[1] = valid_len;
    }

    for (std::uint32_t b = tid; b < 2048u; b += 256u) {
        s_hist[b] = 0u;
    }
    __syncthreads();

    const std::uint32_t raw_chunk = (valid_len + num_ctas - 1u) / num_ctas;
    const std::uint32_t chunk = (raw_chunk + 3u) & ~3u;
    const std::uint32_t j_start = cta * chunk;
    const std::uint32_t j_end = (j_start < valid_len)
        ? ((j_start + chunk < valid_len) ? (j_start + chunk) : valid_len)
        : j_start;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(row_scores) & 15u) == 0u);
    if (aligned16 && j_start < j_end) {
        const std::uint32_t span = j_end - j_start;
        const std::uint32_t vlen = span >> 2u;
        const float4* __restrict__ vscores = reinterpret_cast<const float4*>(row_scores + j_start);
        for (std::uint32_t v = tid; v < vlen; v += 256u) {
            const float4 f = vscores[v];
            atomicAdd(&s_hist[float_to_ordered_u32(f.x) >> 21u], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(f.y) >> 21u], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(f.z) >> 21u], 1u);
            atomicAdd(&s_hist[float_to_ordered_u32(f.w) >> 21u], 1u);
        }
        const std::uint32_t tail = j_start + (vlen << 2u);
        if (tail + tid < j_end) {
            atomicAdd(&s_hist[float_to_ordered_u32(row_scores[tail + tid]) >> 21u], 1u);
        }
    } else {
        for (std::uint32_t j = j_start + tid; j < j_end; j += 256u) {
            const std::uint32_t key = float_to_ordered_u32(row_scores[j]);
            atomicAdd(&s_hist[key >> 21u], 1u);
        }
    }
    __syncthreads();

    std::uint32_t* dst_hist =
        part_hist + static_cast<std::size_t>(row * num_ctas + cta) * 2048u;
    for (std::uint32_t b = tid; b < 512u; b += 256u) {
        reinterpret_cast<uint4*>(dst_hist)[b] = reinterpret_cast<const uint4*>(s_hist)[b];
    }
}

__global__ void __launch_bounds__(256) mistral5_dsa_topk_multi_select_b0_kernel(
    const std::uint32_t* __restrict__ part_hist,
    std::uint32_t* __restrict__ state,
    std::uint32_t topk,
    std::uint32_t num_ctas,
    std::uint32_t cand_cap) {
    __shared__ __align__(16) std::uint32_t s_total[2048];
    __shared__ std::uint32_t s_block[256];
    __shared__ std::uint32_t s_wave_sum[8];
    __shared__ std::uint32_t s_gt_cnt[32];
    __shared__ std::uint32_t s_eq_cnt[32];
    __shared__ std::uint32_t s_b0;

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    std::uint32_t* st = state + static_cast<std::size_t>(row) * kDsaTopkMultiCtaStateWords;
    if (st[0] != 0u) return;

    const uint4* row_hist_v = reinterpret_cast<const uint4*>(
        part_hist + static_cast<std::size_t>(row * num_ctas) * 2048u);
    for (std::uint32_t bv = tid; bv < 512u; bv += 256u) {
        std::uint32_t s0 = 0u, s1 = 0u, s2 = 0u, s3 = 0u;
        for (std::uint32_t c = 0u; c < num_ctas; ++c) {
            const uint4 v = row_hist_v[static_cast<std::size_t>(c) * 512u + bv];
            s0 += v.x;
            s1 += v.y;
            s2 += v.z;
            s3 += v.w;
        }
        reinterpret_cast<uint4*>(s_total)[bv] = make_uint4(s0, s1, s2, s3);
    }
    __syncthreads();

    std::uint32_t b0_loc = 0u, gt0_loc = 0u, eq0_loc = 0u, rem_loc = 0u;
    find_radix_bucket_desc_256(
        s_total, 2048u, tid, wid, lane, s_block, s_wave_sum, topk,
        b0_loc, gt0_loc, eq0_loc, rem_loc);
    if (tid == 0u) {
        s_b0 = b0_loc;
        st[2] = b0_loc;
        st[3] = gt0_loc;
        st[4] = eq0_loc;
        st[5] = rem_loc;
        st[6] = (eq0_loc <= cand_cap) ? 1u : 0u;
    }
    __syncthreads();

    const std::uint32_t b0 = s_b0;
    const std::uint32_t* row_hist = part_hist + static_cast<std::size_t>(row * num_ctas) * 2048u;
    for (std::uint32_t c = wid; c < num_ctas; c += 8u) {
        const std::uint32_t* ch = row_hist + static_cast<std::size_t>(c) * 2048u;
        std::uint32_t gt_c = 0u;
        for (std::uint32_t b = b0 + 1u + lane; b < 2048u; b += 32u) {
            gt_c += ch[b];
        }
        gt_c = wave32_sum_u32_dsa(gt_c);
        if (lane == 0u) {
            s_gt_cnt[c] = gt_c;
            s_eq_cnt[c] = ch[b0];
        }
    }
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t gt_off = 0u;
        std::uint32_t eq_off = 0u;
        for (std::uint32_t c = 0u; c < num_ctas; ++c) {
            st[8u + c] = gt_off;
            st[40u + c] = eq_off;
            gt_off += s_gt_cnt[c];
            eq_off += s_eq_cnt[c];
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_dsa_topk_multi_scatter_kernel(
    const float* __restrict__ scores,
    std::int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_scores_out,
    const std::uint32_t* __restrict__ state,
    std::uint32_t* __restrict__ cand_idx,
    std::uint32_t* __restrict__ cand_key,
    std::uint32_t score_stride,
    std::uint32_t topk,
    std::uint32_t num_ctas,
    std::uint32_t cand_cap,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size) {
    __shared__ std::uint32_t s_wave_cnt[8];
    __shared__ std::uint32_t s_wave_off[8];
    __shared__ std::uint32_t s_gt_cur;
    __shared__ std::uint32_t s_eq_cur;

    const std::uint32_t cta = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::uint32_t* st = state + static_cast<std::size_t>(row) * kDsaTopkMultiCtaStateWords;
    if (st[0] != 0u) return;

    const std::uint32_t valid_len = st[1];
    const std::uint32_t b0 = st[2];
    const std::uint32_t gt_total = st[3];
    const std::uint32_t eq_total = st[4];
    const bool use_cand = (st[6] != 0u);

    const std::uint32_t gt_start = st[8u + cta];
    const std::uint32_t gt_end = (cta + 1u < num_ctas) ? st[8u + cta + 1u] : gt_total;
    const std::uint32_t eq_start = st[40u + cta];
    const std::uint32_t eq_end = (cta + 1u < num_ctas) ? st[40u + cta + 1u] : eq_total;
    const bool need_gt = (gt_start < gt_end);
    const bool need_eq = use_cand && (eq_start < eq_end);
    if (!need_gt && !need_eq) return;

    if (tid == 0u) {
        s_gt_cur = gt_start;
        s_eq_cur = eq_start;
    }
    __syncthreads();

    const float* row_scores = scores + static_cast<std::size_t>(row) * score_stride;
    std::int32_t* out_idx = topk_indices + static_cast<std::size_t>(row) * topk;
    float* out_sc = topk_scores_out != nullptr
        ? (topk_scores_out + static_cast<std::size_t>(row) * topk)
        : nullptr;
    std::uint32_t* row_cidx = cand_idx + static_cast<std::size_t>(row) * cand_cap;
    std::uint32_t* row_ckey = cand_key + static_cast<std::size_t>(row) * cand_cap;

    const std::uint32_t raw_chunk = (valid_len + num_ctas - 1u) / num_ctas;
    const std::uint32_t chunk = (raw_chunk + 3u) & ~3u;
    const std::uint32_t j_start = cta * chunk;
    const std::uint32_t j_end = (j_start < valid_len)
        ? ((j_start + chunk < valid_len) ? (j_start + chunk) : valid_len)
        : j_start;
    const bool aligned16 = ((reinterpret_cast<std::uintptr_t>(row_scores) & 15u) == 0u);

    for (std::uint32_t base = j_start; base < j_end; base += 1024u) {
        const std::uint32_t j0 = base + tid * 4u;
        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        std::uint32_t keys[4] = {0u, 0u, 0u, 0u};
        std::uint32_t gt_mask = 0u;
        std::uint32_t eq_mask = 0u;
        if (aligned16 && j0 + 4u <= j_end) {
            const float4 f = *reinterpret_cast<const float4*>(row_scores + j0);
            sc[0] = f.x; sc[1] = f.y; sc[2] = f.z; sc[3] = f.w;
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                const std::uint32_t k = float_to_ordered_u32(sc[e]);
                keys[e] = k;
                const std::uint32_t bk = k >> 21u;
                if (need_gt && bk > b0) gt_mask |= (1u << e);
                else if (need_eq && bk == b0) eq_mask |= (1u << e);
            }
        } else {
            #pragma unroll
            for (std::uint32_t e = 0u; e < 4u; ++e) {
                if (j0 + e < j_end) {
                    sc[e] = row_scores[j0 + e];
                    const std::uint32_t k = float_to_ordered_u32(sc[e]);
                    keys[e] = k;
                    const std::uint32_t bk = k >> 21u;
                    if (need_gt && bk > b0) gt_mask |= (1u << e);
                    else if (need_eq && bk == b0) eq_mask |= (1u << e);
                }
            }
        }

        if (need_gt && __syncthreads_or(gt_mask != 0u) != 0) {
            const std::uint32_t cur = s_gt_cur;
            const std::uint32_t cnt = __popc(gt_mask);
            const std::uint32_t loff = wave32_scan_excl_u32_dsa(cnt, lane);
            const std::uint32_t wtot = __shfl(loff + cnt, 31, 32);
            if (lane == 0u) s_wave_cnt[wid] = wtot;
            __syncthreads();
            if (tid == 0u) {
                std::uint32_t acc = 0u;
                for (std::uint32_t w = 0u; w < 8u; ++w) {
                    s_wave_off[w] = acc;
                    acc += s_wave_cnt[w];
                }
                s_gt_cur = cur + acc;
            }
            __syncthreads();
            if (gt_mask != 0u) {
                std::uint32_t dst = cur + s_wave_off[wid] + loff;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    if ((gt_mask & (1u << e)) != 0u) {
                        if (dst < topk) {
                            out_idx[dst] = static_cast<std::int32_t>(
                                dcp_global_pos_dev(j0 + e, dcp_rank, dcp_world, dcp_page_size));
                            if (out_sc != nullptr) out_sc[dst] = sc[e];
                        }
                        ++dst;
                    }
                }
            }
            __syncthreads();
        }

        if (need_eq && __syncthreads_or(eq_mask != 0u) != 0) {
            const std::uint32_t cur = s_eq_cur;
            const std::uint32_t cnt = __popc(eq_mask);
            const std::uint32_t loff = wave32_scan_excl_u32_dsa(cnt, lane);
            const std::uint32_t wtot = __shfl(loff + cnt, 31, 32);
            if (lane == 0u) s_wave_cnt[wid] = wtot;
            __syncthreads();
            if (tid == 0u) {
                std::uint32_t acc = 0u;
                for (std::uint32_t w = 0u; w < 8u; ++w) {
                    s_wave_off[w] = acc;
                    acc += s_wave_cnt[w];
                }
                s_eq_cur = cur + acc;
            }
            __syncthreads();
            if (eq_mask != 0u) {
                std::uint32_t dst = cur + s_wave_off[wid] + loff;
                #pragma unroll
                for (std::uint32_t e = 0u; e < 4u; ++e) {
                    if ((eq_mask & (1u << e)) != 0u) {
                        if (dst < cand_cap) {
                            row_cidx[dst] = j0 + e;
                            row_ckey[dst] = keys[e];
                        }
                        ++dst;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_dsa_topk_multi_finalize_kernel(
    const float* __restrict__ scores,
    std::int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_scores_out,
    std::uint32_t* __restrict__ topk_counts,
    const std::uint32_t* __restrict__ state,
    const std::uint32_t* __restrict__ cand_idx,
    const std::uint32_t* __restrict__ cand_key,
    std::uint32_t score_stride,
    std::uint32_t topk,
    std::uint32_t cand_cap,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size) {
    __shared__ std::uint32_t s_hist[2048];
    __shared__ std::uint32_t s_block[256];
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

    const std::uint32_t* st = state + static_cast<std::size_t>(row) * kDsaTopkMultiCtaStateWords;
    if (st[0] != 0u) return;

    const std::uint32_t valid_len = st[1];
    const std::uint32_t b0 = st[2];
    const std::uint32_t gt0 = st[3];
    const std::uint32_t eq0 = st[4];
    const std::uint32_t rem0 = st[5];
    const bool use_cand = (st[6] != 0u);

    const float* row_scores = scores + static_cast<std::size_t>(row) * score_stride;
    std::int32_t* out_idx = topk_indices + static_cast<std::size_t>(row) * topk;
    float* out_sc = topk_scores_out != nullptr
        ? (topk_scores_out + static_cast<std::size_t>(row) * topk)
        : nullptr;
    const std::uint32_t* row_cidx = cand_idx + static_cast<std::size_t>(row) * cand_cap;
    const std::uint32_t* row_ckey = cand_key + static_cast<std::size_t>(row) * cand_cap;

    if (rem0 == eq0 && use_cand) {
        for (std::uint32_t k = tid; k < eq0; k += 256u) {
            const std::uint32_t j = row_cidx[k];
            const std::uint32_t dst = gt0 + k;
            if (dst < topk) {
                out_idx[dst] = static_cast<std::int32_t>(
                    dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
                if (out_sc != nullptr) out_sc[dst] = row_scores[j];
            }
        }
        if (tid == 0u) topk_counts[row] = topk;
        return;
    }

    if (tid == 0u) {
        s_prefix = b0 << 21u;
        s_remaining = rem0;
    }
    __syncthreads();

    constexpr std::uint32_t kShifts[2] = {10u, 0u};
    constexpr std::uint32_t kBucketMask[2] = {0x7ffu, 0x3ffu};
    constexpr std::uint32_t kPrefixMask[2] = {0xffe00000u, 0xfffffc00u};
    constexpr std::uint32_t kBuckets[2] = {2048u, 1024u};

    for (std::uint32_t pass = 0u; pass < 2u; ++pass) {
        const std::uint32_t shift = kShifts[pass];
        const std::uint32_t bmask = kBucketMask[pass];
        const std::uint32_t pmask = kPrefixMask[pass];
        const std::uint32_t nbuckets = kBuckets[pass];
        for (std::uint32_t b = tid; b < nbuckets; b += 256u) {
            s_hist[b] = 0u;
        }
        __syncthreads();

        const std::uint32_t cur_prefix = s_prefix;
        if (use_cand) {
            for (std::uint32_t k = tid; k < eq0; k += 256u) {
                const std::uint32_t key = row_ckey[k];
                if (pass == 0u || (key & pmask) == cur_prefix) {
                    atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
                }
            }
        } else {
            for (std::uint32_t j = tid; j < valid_len; j += 256u) {
                const std::uint32_t key = float_to_ordered_u32(row_scores[j]);
                if ((key & pmask) == cur_prefix) {
                    atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
                }
            }
        }
        __syncthreads();

        std::uint32_t chosen_loc = 0u, gt_loc = 0u, eq_loc = 0u, rem_loc = 0u;
        find_radix_bucket_desc_256(
            s_hist, nbuckets, tid, wid, lane, s_block, s_wave_cnt, s_remaining,
            chosen_loc, gt_loc, eq_loc, rem_loc);
        if (tid == 0u) {
            s_prefix = cur_prefix | (chosen_loc << shift);
            s_remaining = rem_loc;
        }
        __syncthreads();
    }

    const std::uint32_t thresh = s_prefix;
    if (tid == 0u) {
        s_write_gt = 0u;
        s_tie_written = 0u;
    }
    __syncthreads();

    const std::uint32_t scan_len = use_cand ? eq0 : valid_len;
    for (std::uint32_t chunk = 0u; chunk < scan_len; chunk += 256u) {
        const std::uint32_t already = s_write_gt;
        if (already >= rem0) break;
        const std::uint32_t idx = chunk + tid;
        const bool in_range = (idx < scan_len);
        std::uint32_t j = 0u;
        float sc = 0.0f;
        bool is_gt = false;
        if (in_range) {
            if (use_cand) {
                j = row_cidx[idx];
                const std::uint32_t key = row_ckey[idx];
                is_gt = (key > thresh);
                if (is_gt && out_sc != nullptr) sc = row_scores[j];
            } else {
                j = idx;
                sc = row_scores[j];
                const std::uint32_t key = float_to_ordered_u32(sc);
                is_gt = ((key >> 21u) == b0) && (key > thresh);
            }
        }
        if (__syncthreads_or(is_gt) == 0) continue;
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
            const std::uint32_t rel = already + s_wave_off[wid] + lane_off;
            if (rel < rem0) {
                const std::uint32_t dst = gt0 + rel;
                out_idx[dst] = static_cast<std::int32_t>(
                    dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
                if (out_sc != nullptr) out_sc[dst] = sc;
            }
        }
        __syncthreads();
    }

    const std::uint32_t gt_in_b0 = s_write_gt < rem0 ? s_write_gt : rem0;
    const std::uint32_t need = rem0 - gt_in_b0;
    if (need > 0u) {
        for (std::uint32_t chunk = 0u; chunk < scan_len; chunk += 256u) {
            const std::uint32_t already = s_tie_written;
            if (already >= need) break;
            const std::uint32_t idx = chunk + tid;
            const bool in_range = (idx < scan_len);
            std::uint32_t j = 0u;
            float sc = 0.0f;
            bool is_tie = false;
            if (in_range) {
                if (use_cand) {
                    j = row_cidx[idx];
                    const std::uint32_t key = row_ckey[idx];
                    is_tie = (key == thresh);
                    if (is_tie && out_sc != nullptr) sc = row_scores[j];
                } else {
                    j = idx;
                    sc = row_scores[j];
                    const std::uint32_t key = float_to_ordered_u32(sc);
                    is_tie = (key == thresh);
                }
            }
            if (__syncthreads_or(is_tie) == 0) continue;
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
                    const std::uint32_t dst = gt0 + gt_in_b0 + tie_rank;
                    out_idx[dst] = static_cast<std::int32_t>(
                        dcp_global_pos_dev(j, dcp_rank, dcp_world, dcp_page_size));
                    if (out_sc != nullptr) out_sc[dst] = sc;
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        const std::uint32_t final_cnt =
            gt0 + gt_in_b0 + (s_tie_written < need ? s_tie_written : need);
        topk_counts[row] = final_cnt;
    }
}

// ============================================================================
// A-908: Lossless DoSA Fused Indexer (Exact Seed-Threshold Certificate +
// In-Register Exact-Score Filtering + Sparse Writeback + Compact Exact Top-K)
// ============================================================================

__device__ __forceinline__ void find_radix_bucket_asc_256(
    const std::uint32_t* s_hist,
    std::uint32_t nbuckets,
    std::uint32_t tid,
    std::uint32_t wid,
    std::uint32_t lane,
    std::uint32_t* s_block,
    std::uint32_t* s_wave_sum,
    std::uint32_t remaining,
    std::uint32_t& out_chosen,
    std::uint32_t& out_lt,
    std::uint32_t& out_eq,
    std::uint32_t& out_rem) {
    const std::uint32_t grp_size = nbuckets >> 8u;
    const std::uint32_t gbase = tid * grp_size;
    std::uint32_t gsum = 0u;
    for (std::uint32_t k = 0u; k < grp_size; ++k) {
        gsum += s_hist[gbase + k];
    }
    s_block[tid] = gsum;
    const std::uint32_t wsum = wave32_sum_u32_dsa(gsum);
    if (lane == 0u) s_wave_sum[wid] = wsum;
    __syncthreads();

    if (tid == 0u) {
        std::uint32_t rem = remaining;
        std::uint32_t lt = 0u;
        std::uint32_t chosen_w = 7u;
        for (std::uint32_t w = 0u; w < 8u; ++w) {
            const std::uint32_t cnt = s_wave_sum[w];
            if (rem <= cnt) {
                chosen_w = w;
                break;
            }
            rem -= cnt;
            lt += cnt;
        }
        std::uint32_t chosen_g = chosen_w * 32u + 31u;
        for (std::uint32_t o = 0u; o < 32u; ++o) {
            const std::uint32_t g = chosen_w * 32u + o;
            const std::uint32_t cnt = s_block[g];
            if (rem <= cnt) {
                chosen_g = g;
                break;
            }
            rem -= cnt;
            lt += cnt;
        }
        std::uint32_t chosen = chosen_g * grp_size + (grp_size - 1u);
        std::uint32_t eq = 0u;
        for (std::uint32_t k = 0u; k < grp_size; ++k) {
            const std::uint32_t idx = chosen_g * grp_size + k;
            const std::uint32_t cnt = s_hist[idx];
            if (rem <= cnt) {
                chosen = idx;
                eq = cnt;
                break;
            }
            rem -= cnt;
            lt += cnt;
        }
        out_chosen = chosen;
        out_lt = lt;
        out_eq = eq;
        out_rem = rem;
    }
}

__device__ __forceinline__ void bitonic_sort_2048_lds(
    std::uint32_t* s_key,
    float* s_val,
    std::uint32_t tid) {
    for (std::uint32_t k = 2u; k <= 2048u; k <<= 1u) {
        for (std::uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const std::uint32_t lo_mask = j - 1u;
            #pragma unroll
            for (std::uint32_t p = 0u; p < 4u; ++p) {
                const std::uint32_t pair_id = tid + p * 256u;
                const std::uint32_t i = ((pair_id & ~lo_mask) << 1u) | (pair_id & lo_mask);
                const std::uint32_t ixj = i | j;
                const bool asc = ((i & k) == 0u);
                const std::uint32_t a = s_key[i];
                const std::uint32_t b = s_key[ixj];
                if (asc ? (a > b) : (a < b)) {
                    s_key[i] = b;
                    s_key[ixj] = a;
                    const float sa = s_val[i];
                    s_val[i] = s_val[ixj];
                    s_val[ixj] = sa;
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(128) mistral5_dsa_dosa_seed_fp8_wmma_kernel(
    const std::uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_wscale,
    const std::uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scales,
    float* __restrict__ cand_score,
    std::uint32_t cand_cap,
    std::uint32_t recent_start,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t local_total_len,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t r_base = blockIdx.y * 32u;
    if (r_base >= rows) return;
    constexpr std::uint32_t n_tiles = kDsaDosaSeedTotal >> 6u;  // 64 tiles = 32 AnchorA + 32 AnchorB
    if (blockIdx.x >= n_tiles) return;

    __shared__ __align__(16) std::uint8_t s_Q_fp8[4][32][128];
    __shared__ __align__(16) std::uint8_t s_K_fp8[64][128];
    __shared__ float s_K_scale[64];
    __shared__ std::uint32_t s_K_gpos[64];
    __shared__ float s_Q_wscale[4][32];
    __shared__ std::uint32_t s_row_valid[32];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wm = wave >> 1u;
    const std::uint32_t wn = wave & 1u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t k_vec = tid & 7u;
    const std::uint32_t k_row_off = tid >> 3u;

    {
        const std::uint32_t h = tid >> 5u;
        const std::uint32_t qr = tid & 31u;
        const std::uint32_t r = r_base + qr;
        s_Q_wscale[h][qr] = (r < rows) ? q_wscale[static_cast<std::size_t>(r) * 4u + h] : 0.0f;
        if (h == 0u) {
            s_row_valid[qr] = (r < rows)
                ? min(dcp_local_valid_len_dev(base_pos + r + 1u, dcp_rank, dcp_world, dcp_page_size),
                      local_total_len)
                : 0u;
        }
    }

    for (std::uint32_t h = 0u; h < 4u; ++h) {
        #pragma unroll
        for (std::uint32_t step = 0u; step < 2u; ++step) {
            const std::uint32_t qr = step * 16u + k_row_off;
            const std::uint32_t r = r_base + qr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < rows) {
                v = *reinterpret_cast<const uint4*>(
                    q_fp8 + (static_cast<std::size_t>(r) * 4u + h) * 128u + k_vec * 16u);
            }
            if ((qr & 8u) != 0u) {
                v = make_uint4(v.z, v.w, v.x, v.y);
            }
            *reinterpret_cast<uint4*>(&s_Q_fp8[h][qr][(k_vec ^ (qr & 7u)) * 16u]) = v;
        }
    }

    const std::uint32_t q_row_l = wm * 16u + lane_lo;
    const std::uint32_t q_xor = q_row_l & 7u;
    const std::uint32_t q_kh_swiz = k_half ^ ((q_row_l >> 3u) & 1u);
    const std::uint32_t k_row0 = wn * 32u + lane_lo;
    const std::uint32_t k_row1 = wn * 32u + 16u + lane_lo;
    const std::uint32_t k0_xor = k_row0 & 7u;
    const std::uint32_t k1_xor = k_row1 & 7u;
    const std::uint32_t k0_kh_swiz = k_half ^ ((k_row0 >> 3u) & 1u);
    const std::uint32_t k1_kh_swiz = k_half ^ ((k_row1 >> 3u) & 1u);
    const float kPadKey = __uint_as_float(0x7fc00000u);  // canonical key 0u < -inf

    for (std::uint32_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const std::uint32_t ls_base =
            (t < 32u) ? (t << 6u) : (recent_start + ((t - 32u) << 6u));
        const std::uint32_t out_base = t << 6u;
        #pragma unroll
        for (std::uint32_t step = 0u; step < 4u; ++step) {
            const std::uint32_t tk = step * 16u + k_row_off;
            const std::uint32_t lslot = ls_base + tk;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const std::uint32_t pslot = lslot < local_total_len
                ? pages.lookup(slot_id, lslot, dcp_page_size) : 0xffffffffu;
            if (pslot != 0xffffffffu) {
                v = *reinterpret_cast<const uint4*>(
                    k_cache_fp8 + static_cast<std::size_t>(pslot) * 128u + k_vec * 16u);
            }
            if ((tk & 8u) != 0u) {
                v = make_uint4(v.z, v.w, v.x, v.y);
            }
            *reinterpret_cast<uint4*>(&s_K_fp8[tk][(k_vec ^ (tk & 7u)) * 16u]) = v;
        }
        if (tid < 64u) {
            const std::uint32_t lslot = ls_base + tid;
            if (lslot < local_total_len) {
                const std::uint32_t pslot = pages.lookup(slot_id, lslot, dcp_page_size);
                s_K_scale[tid] = pslot != 0xffffffffu ? dsa_key_scale(k_cache_scales[pslot]) : 0.0f;
                s_K_gpos[tid] = pslot != 0xffffffffu
                    ? dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size) : 0xffffffffu;
            } else {
                s_K_scale[tid] = 0.0f;
                s_K_gpos[tid] = 0xffffffffu;
            }
        }
        __syncthreads();

        float8_t total0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8_t total1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma nounroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            float8_t acc0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float8_t acc1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                const int32x2_t fa = *reinterpret_cast<const int32x2_t*>(
                    &s_Q_fp8[h][q_row_l][(ks ^ q_xor) * 16u + q_kh_swiz * 8u]);
                const int32x2_t fb0 = *reinterpret_cast<const int32x2_t*>(
                    &s_K_fp8[k_row0][(ks ^ k0_xor) * 16u + k0_kh_swiz * 8u]);
                const int32x2_t fb1 = *reinterpret_cast<const int32x2_t*>(
                    &s_K_fp8[k_row1][(ks ^ k1_xor) * 16u + k1_kh_swiz * 8u]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb1, acc1);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const float qw = s_Q_wscale[h][wm * 16u + 8u * k_half + e];
                const float r0 = acc0[e] > 0.0f ? acc0[e] : 0.0f;
                const float r1 = acc1[e] > 0.0f ? acc1[e] : 0.0f;
                total0[e] = fmaf(r0, qw, total0[e]);
                total1[e] = fmaf(r1, qw, total1[e]);
            }
        }

        const std::uint32_t lslot0 = ls_base + k_row0;
        const std::uint32_t lslot1 = ls_base + k_row1;
        const std::uint32_t out0 = out_base + k_row0;
        const std::uint32_t out1 = out_base + k_row1;
        const float ksc0 = s_K_scale[k_row0];
        const float ksc1 = s_K_scale[k_row1];
        const std::uint32_t gpos0 = s_K_gpos[k_row0];
        const std::uint32_t gpos1 = s_K_gpos[k_row1];

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qr = wm * 16u + 8u * k_half + e;
            const std::uint32_t r = r_base + qr;
            if (r < rows) {
                const std::uint32_t q_pos = base_pos + r;
                const std::uint32_t row_valid = s_row_valid[qr];
                float* row_sc = cand_score + static_cast<std::size_t>(r) * cand_cap;
                row_sc[out0] = (lslot0 >= row_valid)
                    ? kPadKey
                    : ((gpos0 > q_pos) ? -3.402823466e+38f : (total0[e] * ksc0));
                row_sc[out1] = (lslot1 >= row_valid)
                    ? kPadKey
                    : ((gpos1 > q_pos) ? -3.402823466e+38f : (total1[e] * ksc1));
            }
        }
        __syncthreads();
    }
#else
    (void)q_fp8; (void)q_wscale; (void)k_cache_fp8; (void)k_cache_scales;
    (void)cand_score; (void)cand_cap; (void)recent_start; (void)base_pos; (void)rows;
    (void)local_total_len; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)pages; (void)slot_id;
#endif
}

__global__ void __launch_bounds__(128) mistral5_dsa_dosa_seed_bf16_wmma_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ weights,
    const bf16_t* __restrict__ k_cache_bf16,
    float* __restrict__ cand_score,
    std::uint32_t cand_cap,
    std::uint32_t recent_start,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t local_total_len,
    float weights_scale,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t r_base = blockIdx.y * 32u;
    if (r_base >= rows) return;
    constexpr std::uint32_t n_tiles = kDsaDosaSeedTotal >> 6u;
    if (blockIdx.x >= n_tiles) return;

    __shared__ __align__(16) bf16_t s_Q[4][32][32];
    __shared__ __align__(16) bf16_t s_K[64][32];
    __shared__ std::uint32_t s_K_gpos[64];
    __shared__ float s_W[4][32];
    __shared__ std::uint32_t s_row_valid[32];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wm = wave >> 1u;
    const std::uint32_t wn = wave & 1u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t g_vec = tid & 3u;
    const std::uint32_t g_row = tid >> 2u;

    {
        const std::uint32_t h = tid >> 5u;
        const std::uint32_t qr = tid & 31u;
        const std::uint32_t r = r_base + qr;
        s_W[h][qr] = (r < rows)
            ? (bf16_to_f32_dsa(weights[static_cast<std::size_t>(r) * 4u + h]) * weights_scale)
            : 0.0f;
        if (h == 0u) {
            s_row_valid[qr] = (r < rows)
                ? min(dcp_local_valid_len_dev(base_pos + r + 1u, dcp_rank, dcp_world, dcp_page_size),
                      local_total_len)
                : 0u;
        }
    }

    const std::uint32_t q_row_l = wm * 16u + lane_lo;
    const std::uint32_t k_row0 = wn * 32u + lane_lo;
    const std::uint32_t k_row1 = wn * 32u + 16u + lane_lo;
    const float kPadKey = __uint_as_float(0x7fc00000u);  // canonical key 0u < -inf

    for (std::uint32_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const std::uint32_t ls_base =
            (t < 32u) ? (t << 6u) : (recent_start + ((t - 32u) << 6u));
        const std::uint32_t out_base = t << 6u;
        if (tid < 64u) {
            const std::uint32_t lslot = ls_base + tid;
            if (lslot < local_total_len) {
                const std::uint32_t pslot = pages.lookup(slot_id, lslot, dcp_page_size);
                s_K_gpos[tid] = pslot != 0xffffffffu
                    ? dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size) : 0xffffffffu;
            } else {
                s_K_gpos[tid] = 0xffffffffu;
            }
        }

        float8_t acc0[4];
        float8_t acc1[4];
        #pragma unroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            acc0[h] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            acc1[h] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        for (std::uint32_t d_blk = 0u; d_blk < 128u; d_blk += 32u) {
            #pragma unroll
            for (std::uint32_t h = 0u; h < 4u; ++h) {
                const std::uint32_t r = r_base + g_row;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < rows) {
                    v = *reinterpret_cast<const uint4*>(
                        q + (static_cast<std::size_t>(r) * 4u + h) * 128u + d_blk + g_vec * 8u);
                }
                *reinterpret_cast<uint4*>(&s_Q[h][g_row][g_vec * 8u]) = v;
            }
            #pragma unroll
            for (std::uint32_t step = 0u; step < 2u; ++step) {
                const std::uint32_t tk = step * 32u + g_row;
                const std::uint32_t lslot = ls_base + tk;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                const std::uint32_t pslot = lslot < local_total_len
                    ? pages.lookup(slot_id, lslot, dcp_page_size) : 0xffffffffu;
                if (pslot != 0xffffffffu) {
                    v = *reinterpret_cast<const uint4*>(
                        k_cache_bf16 + static_cast<std::size_t>(pslot) * 128u + d_blk + g_vec * 8u);
                }
                *reinterpret_cast<uint4*>(&s_K[tk][g_vec * 8u]) = v;
            }
            __syncthreads();

            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 2u; ++ks) {
                const std::uint32_t d_off = ks * 16u + k_half * 8u;
                const short8_t fb0 = *reinterpret_cast<const short8_t*>(&s_K[k_row0][d_off]);
                const short8_t fb1 = *reinterpret_cast<const short8_t*>(&s_K[k_row1][d_off]);
                #pragma unroll
                for (std::uint32_t h = 0u; h < 4u; ++h) {
                    const short8_t fa = *reinterpret_cast<const short8_t*>(&s_Q[h][q_row_l][d_off]);
                    acc0[h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa, fb0, acc0[h]);
                    acc1[h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa, fb1, acc1[h]);
                }
            }
            __syncthreads();
        }

        float8_t total0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8_t total1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const float w = s_W[h][wm * 16u + 8u * k_half + e];
                const float r0 = acc0[h][e] > 0.0f ? acc0[h][e] : 0.0f;
                const float r1 = acc1[h][e] > 0.0f ? acc1[h][e] : 0.0f;
                total0[e] = fmaf(r0, w, total0[e]);
                total1[e] = fmaf(r1, w, total1[e]);
            }
        }

        const std::uint32_t lslot0 = ls_base + k_row0;
        const std::uint32_t lslot1 = ls_base + k_row1;
        const std::uint32_t out0 = out_base + k_row0;
        const std::uint32_t out1 = out_base + k_row1;
        const std::uint32_t gpos0 = s_K_gpos[k_row0];
        const std::uint32_t gpos1 = s_K_gpos[k_row1];

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qr = wm * 16u + 8u * k_half + e;
            const std::uint32_t r = r_base + qr;
            if (r < rows) {
                const std::uint32_t q_pos = base_pos + r;
                const std::uint32_t row_valid = s_row_valid[qr];
                float* row_sc = cand_score + static_cast<std::size_t>(r) * cand_cap;
                row_sc[out0] = (lslot0 >= row_valid)
                    ? kPadKey
                    : ((gpos0 > q_pos) ? -3.402823466e+38f : total0[e]);
                row_sc[out1] = (lslot1 >= row_valid)
                    ? kPadKey
                    : ((gpos1 > q_pos) ? -3.402823466e+38f : total1[e]);
            }
        }
        __syncthreads();
    }
#else
    (void)q; (void)weights; (void)k_cache_bf16; (void)cand_score; (void)cand_cap;
    (void)recent_start; (void)base_pos; (void)rows; (void)local_total_len; (void)weights_scale;
    (void)dcp_rank; (void)dcp_world; (void)dcp_page_size; (void)pages; (void)slot_id;
#endif
}

__global__ void __launch_bounds__(256) mistral5_dsa_dosa_seed_thresh_kernel(
    std::uint32_t* __restrict__ cand_idx,
    float* __restrict__ cand_score,
    std::uint32_t* __restrict__ seed_tau_u32,
    std::uint32_t* __restrict__ seed_max_tie_lslot,
    std::uint32_t* __restrict__ cand_counts,
    std::uint32_t cand_cap,
    std::uint32_t recent_start,
    std::uint32_t topk) {
    __shared__ __align__(16) float s_seed[kDsaDosaSeedTotal];
    __shared__ std::uint32_t s_hist[2048];
    __shared__ std::uint32_t s_block[256];
    __shared__ std::uint32_t s_wave_cnt[8];
    __shared__ std::uint32_t s_wave_off[8];
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_rem;
    __shared__ std::uint32_t s_gt_total;
    __shared__ std::uint32_t s_write_gt;
    __shared__ std::uint32_t s_write_tie;
    __shared__ std::uint32_t s_max_tie_lslot;

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    float* row_sc = cand_score + static_cast<std::size_t>(row) * cand_cap;
    std::uint32_t* row_ci = cand_idx + static_cast<std::size_t>(row) * cand_cap;

    const float4* src_v = reinterpret_cast<const float4*>(row_sc);
    float4* dst_v = reinterpret_cast<float4*>(s_seed);
    #pragma unroll
    for (std::uint32_t i = 0u; i < 4u; ++i) {
        dst_v[i * 256u + tid] = src_v[i * 256u + tid];
    }
    if (tid == 0u) {
        s_prefix = 0u;
        s_rem = topk;
        s_gt_total = 0u;
        s_write_gt = 0u;
        s_write_tie = 0u;
        s_max_tie_lslot = 0u;
    }
    __syncthreads();

    constexpr std::uint32_t kShifts[3] = {21u, 10u, 0u};
    constexpr std::uint32_t kBucketMask[3] = {0x7ffu, 0x7ffu, 0x3ffu};
    constexpr std::uint32_t kPrefixMask[3] = {0u, 0xffe00000u, 0xfffffc00u};
    constexpr std::uint32_t kBuckets[3] = {2048u, 2048u, 1024u};

    for (std::uint32_t pass = 0u; pass < 3u; ++pass) {
        const std::uint32_t nbuckets = kBuckets[pass];
        const std::uint32_t shift = kShifts[pass];
        const std::uint32_t bmask = kBucketMask[pass];
        const std::uint32_t pmask = kPrefixMask[pass];
        for (std::uint32_t b = tid; b < nbuckets; b += 256u) s_hist[b] = 0u;
        __syncthreads();

        const std::uint32_t cur_prefix = s_prefix;
        for (std::uint32_t i = tid; i < kDsaDosaSeedTotal; i += 256u) {
            const std::uint32_t key = float_to_ordered_u32(s_seed[i]);
            if (pass == 0u || (key & pmask) == cur_prefix) {
                atomicAdd(&s_hist[(key >> shift) & bmask], 1u);
            }
        }
        __syncthreads();

        std::uint32_t chosen = 0u, gt = 0u, eq = 0u, rem = 0u;
        find_radix_bucket_desc_256(
            s_hist, nbuckets, tid, wid, lane, s_block, s_wave_cnt, s_rem,
            chosen, gt, eq, rem);
        if (tid == 0u) {
            s_prefix = cur_prefix | (chosen << shift);
            s_gt_total += gt;
            s_rem = rem;
        }
        __syncthreads();
    }

    const std::uint32_t tau_u32 = s_prefix;
    const std::uint32_t gt_total = s_gt_total;
    const std::uint32_t need = (topk > gt_total) ? (topk - gt_total) : 0u;

    // Emit exact Top-K of Dual-Anchor seed ([0, 2048) U [recent_start, local_total)).
    // Because lslot(i) is strictly increasing with i, the first `need` ties in increasing i
    // are the exact `need` lowest-index ties, and the (need-1)-th emitted tie gives the
    // exact maximum tie witness lslot for lossless filtering of arbitrary wave orders.
    for (std::uint32_t chunk = 0u; chunk < kDsaDosaSeedTotal; chunk += 256u) {
        const std::uint32_t i = chunk + tid;
        const std::uint32_t lslot =
            (i < kDsaDosaAnchorA) ? i : (recent_start + (i - kDsaDosaAnchorA));
        const float sc = s_seed[i];
        const std::uint32_t key = float_to_ordered_u32(sc);
        const bool is_gt = (key > tau_u32);
        const bool is_tie = (key == tau_u32);

        if (__syncthreads_or(is_gt) != 0) {
            const std::uint32_t already = s_write_gt;
            const std::uint32_t lane_mask = static_cast<std::uint32_t>(__ballot(is_gt) & 0xffffffffull);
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
                if (dst < gt_total) {
                    row_ci[dst] = lslot;
                    row_sc[dst] = sc;
                }
            }
            __syncthreads();
        }

        if (need > 0u && s_write_tie < need && __syncthreads_or(is_tie) != 0) {
            const std::uint32_t already = s_write_tie;
            const std::uint32_t lane_mask = static_cast<std::uint32_t>(__ballot(is_tie) & 0xffffffffull);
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
                s_write_tie = already + acc;
            }
            __syncthreads();
            if (is_tie) {
                const std::uint32_t tie_rank = already + s_wave_off[wid] + lane_off;
                if (tie_rank < need) {
                    const std::uint32_t dst = gt_total + tie_rank;
                    row_ci[dst] = lslot;
                    row_sc[dst] = sc;
                    if (tie_rank + 1u == need) {
                        s_max_tie_lslot = lslot;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        seed_tau_u32[row] = tau_u32;
        seed_max_tie_lslot[row] = s_max_tie_lslot;
        cand_counts[row * kDsaDosaCountStride] = topk;
    }
}

__global__ void __launch_bounds__(128) mistral5_dsa_dosa_scan_fp8_wmma_kernel(
    const std::uint8_t* __restrict__ q_fp8,
    const float* __restrict__ q_wscale,
    const std::uint8_t* __restrict__ k_cache_fp8,
    const float* __restrict__ k_cache_scales,
    const std::uint32_t* __restrict__ seed_tau_u32,
    const std::uint32_t* __restrict__ seed_max_tie_lslot,
    std::uint32_t* __restrict__ cand_idx,
    float* __restrict__ cand_score,
    std::uint32_t* __restrict__ cand_counts,
    std::uint32_t cand_cap,
    std::uint32_t wave_start,
    std::uint32_t wave_end,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t local_total_len,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t r_base = blockIdx.y * 32u;
    if (r_base >= rows) return;
    const std::uint32_t r_end = (r_base + 32u < rows) ? (r_base + 32u) : rows;
    const std::uint32_t max_valid_local = dcp_local_valid_len_dev(
        base_pos + r_end, dcp_rank, dcp_world, dcp_page_size);
    const std::uint32_t eff_end =
        min(wave_end, min(max_valid_local, local_total_len));
    if (eff_end <= wave_start) return;
    const std::uint32_t n_tiles = (eff_end - wave_start + 63u) >> 6u;
    if (blockIdx.x >= n_tiles) return;

    __shared__ __align__(16) std::uint8_t s_Q_fp8[4][32][128];
    __shared__ __align__(16) std::uint8_t s_K_fp8[64][128];
    __shared__ float s_K_scale[64];
    __shared__ std::uint32_t s_K_gpos[64];
    __shared__ float s_Q_wscale[4][32];
    __shared__ std::uint32_t s_tau_u32[32];
    __shared__ std::uint32_t s_max_tie[32];
    __shared__ std::uint32_t s_row_valid[32];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wm = wave >> 1u;
    const std::uint32_t wn = wave & 1u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t k_vec = tid & 7u;
    const std::uint32_t k_row_off = tid >> 3u;

    {
        const std::uint32_t h = tid >> 5u;
        const std::uint32_t qr = tid & 31u;
        const std::uint32_t r = r_base + qr;
        s_Q_wscale[h][qr] = (r < rows) ? q_wscale[static_cast<std::size_t>(r) * 4u + h] : 0.0f;
        if (h == 0u) {
            if (r < rows) {
                s_tau_u32[qr] = seed_tau_u32[r];
                s_max_tie[qr] = seed_max_tie_lslot[r];
                s_row_valid[qr] = min(
                    wave_end,
                    min(dcp_local_valid_len_dev(base_pos + r + 1u, dcp_rank, dcp_world, dcp_page_size),
                        local_total_len));
            } else {
                s_tau_u32[qr] = 0xffffffffu;
                s_max_tie[qr] = 0u;
                s_row_valid[qr] = 0u;
            }
        }
    }

    for (std::uint32_t h = 0u; h < 4u; ++h) {
        #pragma unroll
        for (std::uint32_t step = 0u; step < 2u; ++step) {
            const std::uint32_t qr = step * 16u + k_row_off;
            const std::uint32_t r = r_base + qr;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (r < rows) {
                v = *reinterpret_cast<const uint4*>(
                    q_fp8 + (static_cast<std::size_t>(r) * 4u + h) * 128u + k_vec * 16u);
            }
            if ((qr & 8u) != 0u) {
                v = make_uint4(v.z, v.w, v.x, v.y);
            }
            *reinterpret_cast<uint4*>(&s_Q_fp8[h][qr][(k_vec ^ (qr & 7u)) * 16u]) = v;
        }
    }

    const std::uint32_t q_row_l = wm * 16u + lane_lo;
    const std::uint32_t q_xor = q_row_l & 7u;
    const std::uint32_t q_kh_swiz = k_half ^ ((q_row_l >> 3u) & 1u);
    const std::uint32_t k_row0 = wn * 32u + lane_lo;
    const std::uint32_t k_row1 = wn * 32u + 16u + lane_lo;
    const std::uint32_t k0_xor = k_row0 & 7u;
    const std::uint32_t k1_xor = k_row1 & 7u;
    const std::uint32_t k0_kh_swiz = k_half ^ ((k_row0 >> 3u) & 1u);
    const std::uint32_t k1_kh_swiz = k_half ^ ((k_row1 >> 3u) & 1u);
    const std::uint32_t hshift = k_half * 16u;
    const std::uint32_t bit_below = (1u << lane_lo) - 1u;

    for (std::uint32_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const std::uint32_t ls_base = wave_start + (t << 6u);
        #pragma unroll
        for (std::uint32_t step = 0u; step < 4u; ++step) {
            const std::uint32_t tk = step * 16u + k_row_off;
            const std::uint32_t lslot = ls_base + tk;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            const std::uint32_t pslot = lslot < eff_end
                ? pages.lookup(slot_id, lslot, dcp_page_size) : 0xffffffffu;
            if (pslot != 0xffffffffu) {
                v = *reinterpret_cast<const uint4*>(
                    k_cache_fp8 + static_cast<std::size_t>(pslot) * 128u + k_vec * 16u);
            }
            if ((tk & 8u) != 0u) {
                v = make_uint4(v.z, v.w, v.x, v.y);
            }
            *reinterpret_cast<uint4*>(&s_K_fp8[tk][(k_vec ^ (tk & 7u)) * 16u]) = v;
        }
        if (tid < 64u) {
            const std::uint32_t lslot = ls_base + tid;
            if (lslot < eff_end) {
                const std::uint32_t pslot = pages.lookup(slot_id, lslot, dcp_page_size);
                s_K_scale[tid] = pslot != 0xffffffffu ? dsa_key_scale(k_cache_scales[pslot]) : 0.0f;
                s_K_gpos[tid] = pslot != 0xffffffffu
                    ? dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size) : 0xffffffffu;
            } else {
                s_K_scale[tid] = 0.0f;
                s_K_gpos[tid] = 0xffffffffu;
            }
        }
        __syncthreads();

        float8_t total0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8_t total1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma nounroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            float8_t acc0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            float8_t acc1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 8u; ++ks) {
                const int32x2_t fa = *reinterpret_cast<const int32x2_t*>(
                    &s_Q_fp8[h][q_row_l][(ks ^ q_xor) * 16u + q_kh_swiz * 8u]);
                const int32x2_t fb0 = *reinterpret_cast<const int32x2_t*>(
                    &s_K_fp8[k_row0][(ks ^ k0_xor) * 16u + k0_kh_swiz * 8u]);
                const int32x2_t fb1 = *reinterpret_cast<const int32x2_t*>(
                    &s_K_fp8[k_row1][(ks ^ k1_xor) * 16u + k1_kh_swiz * 8u]);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb0, acc0);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(fa, fb1, acc1);
            }
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const float qw = s_Q_wscale[h][wm * 16u + 8u * k_half + e];
                const float r0 = acc0[e] > 0.0f ? acc0[e] : 0.0f;
                const float r1 = acc1[e] > 0.0f ? acc1[e] : 0.0f;
                total0[e] = fmaf(r0, qw, total0[e]);
                total1[e] = fmaf(r1, qw, total1[e]);
            }
        }

        const std::uint32_t lslot0 = ls_base + k_row0;
        const std::uint32_t lslot1 = ls_base + k_row1;
        const float ksc0 = s_K_scale[k_row0];
        const float ksc1 = s_K_scale[k_row1];
        const std::uint32_t gpos0 = s_K_gpos[k_row0];
        const std::uint32_t gpos1 = s_K_gpos[k_row1];

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qr = wm * 16u + 8u * k_half + e;
            const std::uint32_t r = r_base + qr;
            const std::uint32_t row_valid = s_row_valid[qr];
            const std::uint32_t tau = s_tau_u32[qr];
            const std::uint32_t max_tie = s_max_tie[qr];
            bool keep0 = false;
            bool keep1 = false;
            float sc0 = -3.402823466e+38f;
            float sc1 = -3.402823466e+38f;
            if (r < rows) {
                const std::uint32_t q_pos = base_pos + r;
                if (lslot0 < row_valid) {
                    sc0 = (gpos0 > q_pos) ? -3.402823466e+38f : (total0[e] * ksc0);
                    const std::uint32_t ku0 = float_to_ordered_u32(sc0);
                    keep0 = (ku0 > tau) || (ku0 == tau && lslot0 < max_tie);
                }
                if (lslot1 < row_valid) {
                    sc1 = (gpos1 > q_pos) ? -3.402823466e+38f : (total1[e] * ksc1);
                    const std::uint32_t ku1 = float_to_ordered_u32(sc1);
                    keep1 = (ku1 > tau) || (ku1 == tau && lslot1 < max_tie);
                }
            }
            const std::uint32_t b0 = static_cast<std::uint32_t>(__ballot(keep0) & 0xffffffffull);
            const std::uint32_t b1 = static_cast<std::uint32_t>(__ballot(keep1) & 0xffffffffull);
            const std::uint32_t m0 = (b0 >> hshift) & 0xffffu;
            const std::uint32_t m1 = (b1 >> hshift) & 0xffffu;
            const std::uint32_t tot_cnt = __popc(m0) + __popc(m1);
            if (tot_cnt != 0u) {
                std::uint32_t base_off = 0u;
                if (lane_lo == 0u) {
                    base_off = atomicAdd(&cand_counts[r * kDsaDosaCountStride], tot_cnt);
                }
                base_off = __shfl(base_off, hshift, 32);
                const std::uint32_t c0 = __popc(m0);
                const std::size_t row_off = static_cast<std::size_t>(r) * cand_cap;
                if (keep0) {
                    const std::uint32_t dst = base_off + __popc(m0 & bit_below);
                    if (dst < cand_cap) {
                        cand_idx[row_off + dst] = lslot0;
                        cand_score[row_off + dst] = sc0;
                    }
                }
                if (keep1) {
                    const std::uint32_t dst = base_off + c0 + __popc(m1 & bit_below);
                    if (dst < cand_cap) {
                        cand_idx[row_off + dst] = lslot1;
                        cand_score[row_off + dst] = sc1;
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)q_fp8; (void)q_wscale; (void)k_cache_fp8; (void)k_cache_scales;
    (void)seed_tau_u32; (void)seed_max_tie_lslot; (void)cand_idx; (void)cand_score; (void)cand_counts;
    (void)cand_cap; (void)wave_start; (void)wave_end; (void)base_pos; (void)rows; (void)local_total_len;
    (void)dcp_rank; (void)dcp_world; (void)dcp_page_size; (void)pages; (void)slot_id;
#endif
}

__global__ void __launch_bounds__(128) mistral5_dsa_dosa_scan_bf16_wmma_kernel(
    const bf16_t* __restrict__ q,
    const bf16_t* __restrict__ weights,
    const bf16_t* __restrict__ k_cache_bf16,
    const std::uint32_t* __restrict__ seed_tau_u32,
    const std::uint32_t* __restrict__ seed_max_tie_lslot,
    std::uint32_t* __restrict__ cand_idx,
    float* __restrict__ cand_score,
    std::uint32_t* __restrict__ cand_counts,
    std::uint32_t cand_cap,
    std::uint32_t wave_start,
    std::uint32_t wave_end,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t local_total_len,
    float weights_scale,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    DsaScorePages pages,
    std::uint32_t slot_id) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    const std::uint32_t r_base = blockIdx.y * 32u;
    if (r_base >= rows) return;
    const std::uint32_t r_end = (r_base + 32u < rows) ? (r_base + 32u) : rows;
    const std::uint32_t max_valid_local = dcp_local_valid_len_dev(
        base_pos + r_end, dcp_rank, dcp_world, dcp_page_size);
    const std::uint32_t eff_end =
        min(wave_end, min(max_valid_local, local_total_len));
    if (eff_end <= wave_start) return;
    const std::uint32_t n_tiles = (eff_end - wave_start + 63u) >> 6u;
    if (blockIdx.x >= n_tiles) return;

    __shared__ __align__(16) bf16_t s_Q[4][32][32];
    __shared__ __align__(16) bf16_t s_K[64][32];
    __shared__ std::uint32_t s_K_gpos[64];
    __shared__ float s_W[4][32];
    __shared__ std::uint32_t s_tau_u32[32];
    __shared__ std::uint32_t s_max_tie[32];
    __shared__ std::uint32_t s_row_valid[32];

    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t wm = wave >> 1u;
    const std::uint32_t wn = wave & 1u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;
    const std::uint32_t g_vec = tid & 3u;
    const std::uint32_t g_row = tid >> 2u;

    {
        const std::uint32_t h = tid >> 5u;
        const std::uint32_t qr = tid & 31u;
        const std::uint32_t r = r_base + qr;
        s_W[h][qr] = (r < rows)
            ? (bf16_to_f32_dsa(weights[static_cast<std::size_t>(r) * 4u + h]) * weights_scale)
            : 0.0f;
        if (h == 0u) {
            if (r < rows) {
                s_tau_u32[qr] = seed_tau_u32[r];
                s_max_tie[qr] = seed_max_tie_lslot[r];
                s_row_valid[qr] = min(
                    wave_end,
                    min(dcp_local_valid_len_dev(base_pos + r + 1u, dcp_rank, dcp_world, dcp_page_size),
                        local_total_len));
            } else {
                s_tau_u32[qr] = 0xffffffffu;
                s_max_tie[qr] = 0u;
                s_row_valid[qr] = 0u;
            }
        }
    }

    const std::uint32_t q_row_l = wm * 16u + lane_lo;
    const std::uint32_t k_row0 = wn * 32u + lane_lo;
    const std::uint32_t k_row1 = wn * 32u + 16u + lane_lo;
    const std::uint32_t hshift = k_half * 16u;
    const std::uint32_t bit_below = (1u << lane_lo) - 1u;

    for (std::uint32_t t = blockIdx.x; t < n_tiles; t += gridDim.x) {
        const std::uint32_t ls_base = wave_start + (t << 6u);
        if (tid < 64u) {
            const std::uint32_t lslot = ls_base + tid;
            if (lslot < eff_end) {
                const std::uint32_t pslot = pages.lookup(slot_id, lslot, dcp_page_size);
                s_K_gpos[tid] = pslot != 0xffffffffu
                    ? dcp_global_pos_dev(lslot, dcp_rank, dcp_world, dcp_page_size) : 0xffffffffu;
            } else {
                s_K_gpos[tid] = 0xffffffffu;
            }
        }

        float8_t acc0[4];
        float8_t acc1[4];
        #pragma unroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            acc0[h] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            acc1[h] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        for (std::uint32_t d_blk = 0u; d_blk < 128u; d_blk += 32u) {
            #pragma unroll
            for (std::uint32_t h = 0u; h < 4u; ++h) {
                const std::uint32_t r = r_base + g_row;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (r < rows) {
                    v = *reinterpret_cast<const uint4*>(
                        q + (static_cast<std::size_t>(r) * 4u + h) * 128u + d_blk + g_vec * 8u);
                }
                *reinterpret_cast<uint4*>(&s_Q[h][g_row][g_vec * 8u]) = v;
            }
            #pragma unroll
            for (std::uint32_t step = 0u; step < 2u; ++step) {
                const std::uint32_t tk = step * 32u + g_row;
                const std::uint32_t lslot = ls_base + tk;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                const std::uint32_t pslot = lslot < eff_end
                    ? pages.lookup(slot_id, lslot, dcp_page_size) : 0xffffffffu;
                if (pslot != 0xffffffffu) {
                    v = *reinterpret_cast<const uint4*>(
                        k_cache_bf16 + static_cast<std::size_t>(pslot) * 128u + d_blk + g_vec * 8u);
                }
                *reinterpret_cast<uint4*>(&s_K[tk][g_vec * 8u]) = v;
            }
            __syncthreads();

            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 2u; ++ks) {
                const std::uint32_t d_off = ks * 16u + k_half * 8u;
                const short8_t fb0 = *reinterpret_cast<const short8_t*>(&s_K[k_row0][d_off]);
                const short8_t fb1 = *reinterpret_cast<const short8_t*>(&s_K[k_row1][d_off]);
                #pragma unroll
                for (std::uint32_t h = 0u; h < 4u; ++h) {
                    const short8_t fa = *reinterpret_cast<const short8_t*>(&s_Q[h][q_row_l][d_off]);
                    acc0[h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa, fb0, acc0[h]);
                    acc1[h] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(fa, fb1, acc1[h]);
                }
            }
            __syncthreads();
        }

        float8_t total0 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float8_t total1 = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t h = 0u; h < 4u; ++h) {
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                const float w = s_W[h][wm * 16u + 8u * k_half + e];
                const float r0 = acc0[h][e] > 0.0f ? acc0[h][e] : 0.0f;
                const float r1 = acc1[h][e] > 0.0f ? acc1[h][e] : 0.0f;
                total0[e] = fmaf(r0, w, total0[e]);
                total1[e] = fmaf(r1, w, total1[e]);
            }
        }

        const std::uint32_t lslot0 = ls_base + k_row0;
        const std::uint32_t lslot1 = ls_base + k_row1;
        const std::uint32_t gpos0 = s_K_gpos[k_row0];
        const std::uint32_t gpos1 = s_K_gpos[k_row1];

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qr = wm * 16u + 8u * k_half + e;
            const std::uint32_t r = r_base + qr;
            const std::uint32_t row_valid = s_row_valid[qr];
            const std::uint32_t tau = s_tau_u32[qr];
            const std::uint32_t max_tie = s_max_tie[qr];
            bool keep0 = false;
            bool keep1 = false;
            float sc0 = -3.402823466e+38f;
            float sc1 = -3.402823466e+38f;
            if (r < rows) {
                const std::uint32_t q_pos = base_pos + r;
                if (lslot0 < row_valid) {
                    sc0 = (gpos0 > q_pos) ? -3.402823466e+38f : total0[e];
                    const std::uint32_t ku0 = float_to_ordered_u32(sc0);
                    keep0 = (ku0 > tau) || (ku0 == tau && lslot0 < max_tie);
                }
                if (lslot1 < row_valid) {
                    sc1 = (gpos1 > q_pos) ? -3.402823466e+38f : total1[e];
                    const std::uint32_t ku1 = float_to_ordered_u32(sc1);
                    keep1 = (ku1 > tau) || (ku1 == tau && lslot1 < max_tie);
                }
            }
            const std::uint32_t b0 = static_cast<std::uint32_t>(__ballot(keep0) & 0xffffffffull);
            const std::uint32_t b1 = static_cast<std::uint32_t>(__ballot(keep1) & 0xffffffffull);
            const std::uint32_t m0 = (b0 >> hshift) & 0xffffu;
            const std::uint32_t m1 = (b1 >> hshift) & 0xffffu;
            const std::uint32_t tot_cnt = __popc(m0) + __popc(m1);
            if (tot_cnt != 0u) {
                std::uint32_t base_off = 0u;
                if (lane_lo == 0u) {
                    base_off = atomicAdd(&cand_counts[r * kDsaDosaCountStride], tot_cnt);
                }
                base_off = __shfl(base_off, hshift, 32);
                const std::uint32_t c0 = __popc(m0);
                const std::size_t row_off = static_cast<std::size_t>(r) * cand_cap;
                if (keep0) {
                    const std::uint32_t dst = base_off + __popc(m0 & bit_below);
                    if (dst < cand_cap) {
                        cand_idx[row_off + dst] = lslot0;
                        cand_score[row_off + dst] = sc0;
                    }
                }
                if (keep1) {
                    const std::uint32_t dst = base_off + c0 + __popc(m1 & bit_below);
                    if (dst < cand_cap) {
                        cand_idx[row_off + dst] = lslot1;
                        cand_score[row_off + dst] = sc1;
                    }
                }
            }
        }
        __syncthreads();
    }
#else
    (void)q; (void)weights; (void)k_cache_bf16;
    (void)seed_tau_u32; (void)seed_max_tie_lslot; (void)cand_idx; (void)cand_score; (void)cand_counts;
    (void)cand_cap; (void)wave_start; (void)wave_end; (void)base_pos; (void)rows; (void)local_total_len;
    (void)weights_scale; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size; (void)pages; (void)slot_id;
#endif
}

template <bool kFinal>
__global__ void __launch_bounds__(256) mistral5_dsa_dosa_compact_topk_kernel(
    std::uint32_t* __restrict__ cand_idx,
    float* __restrict__ cand_score,
    std::uint32_t* __restrict__ seed_tau_u32,
    std::uint32_t* __restrict__ seed_max_tie_lslot,
    std::uint32_t* __restrict__ cand_counts,
    std::int32_t* __restrict__ topk_indices,
    float* __restrict__ topk_scores_out,
    std::uint32_t* __restrict__ topk_counts,
    std::uint32_t cand_cap,
    std::uint32_t base_pos,
    std::uint32_t local_total_len,
    std::uint32_t topk,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    std::uint64_t* __restrict__ diag_stats) {
    constexpr std::uint32_t kFastB0Cap = 1536u;
    __shared__ union {
        std::uint32_t hist[4096];
        struct {
            std::uint32_t key[2048];
            float val[2048];
        } win;
    } s_u;
    __shared__ std::uint32_t s_b0_key[kFastB0Cap];
    __shared__ std::uint32_t s_b0_ls[kFastB0Cap];
    __shared__ std::uint32_t s_subhist[256];
    __shared__ std::uint32_t s_block[256];
    __shared__ std::uint32_t s_wave_cnt[8];
    __shared__ std::uint32_t s_wave_off[8];
    __shared__ std::uint32_t s_b0;
    __shared__ std::uint32_t s_gt0;
    __shared__ std::uint32_t s_eq0;
    __shared__ std::uint32_t s_rem0;
    __shared__ std::uint32_t s_prefix;
    __shared__ std::uint32_t s_rem;
    __shared__ std::uint32_t s_gt_total;
    __shared__ std::uint32_t s_eq_total;
    __shared__ std::uint32_t s_lslot_prefix;
    __shared__ std::uint32_t s_lslot_rem;
    __shared__ std::uint32_t s_write_cnt;
    __shared__ std::uint32_t s_b0_cnt;
    __shared__ std::uint32_t s_max_tie_lslot;

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wid = tid >> 5u;
    const std::uint32_t lane = tid & 31u;

    const std::uint32_t cnt = cand_counts[row * kDsaDosaCountStride];
    if (diag_stats != nullptr && tid == 0u) {
        if constexpr (kFinal) {
            const std::uint32_t valid_len = min(
                dcp_local_valid_len_dev(base_pos + row + 1u, dcp_rank, dcp_world, dcp_page_size),
                local_total_len);
            atomicAdd(reinterpret_cast<unsigned long long*>(&diag_stats[0]),
                      static_cast<unsigned long long>(valid_len));
            atomicAdd(reinterpret_cast<unsigned long long*>(&diag_stats[1]),
                      static_cast<unsigned long long>(cnt <= cand_cap ? cnt : cand_cap));
            if (cnt > cand_cap) {
                atomicAdd(reinterpret_cast<unsigned long long*>(&diag_stats[2]), 1ull);
            }
            atomicAdd(reinterpret_cast<unsigned long long*>(&diag_stats[3]), 1ull);
        } else if (cnt > topk) {
            atomicAdd(reinterpret_cast<unsigned long long*>(&diag_stats[1]),
                      static_cast<unsigned long long>(cnt - topk));
        }
    }
    if constexpr (!kFinal) {
        if (cnt <= topk) return;
    }

    std::uint32_t* row_ci = cand_idx + static_cast<std::size_t>(row) * cand_cap;
    float* row_sc = cand_score + static_cast<std::size_t>(row) * cand_cap;

    // Pass 0: single 12-bit upper radix histogram over row_sc.
    for (std::uint32_t b = tid; b < 4096u; b += 256u) s_u.hist[b] = 0u;
    if (tid == 0u) {
        s_write_cnt = 0u;
        s_b0_cnt = 0u;
        s_max_tie_lslot = 0u;
    }
    __syncthreads();

    const std::uint32_t vlen = cnt >> 2u;
    const float4* vsc = reinterpret_cast<const float4*>(row_sc);
    for (std::uint32_t v = tid; v < vlen; v += 256u) {
        const float4 f = vsc[v];
        atomicAdd(&s_u.hist[float_to_ordered_u32(f.x) >> 20u], 1u);
        atomicAdd(&s_u.hist[float_to_ordered_u32(f.y) >> 20u], 1u);
        atomicAdd(&s_u.hist[float_to_ordered_u32(f.z) >> 20u], 1u);
        atomicAdd(&s_u.hist[float_to_ordered_u32(f.w) >> 20u], 1u);
    }
    const std::uint32_t tail = vlen << 2u;
    if (tail + tid < cnt) {
        atomicAdd(&s_u.hist[float_to_ordered_u32(row_sc[tail + tid]) >> 20u], 1u);
    }
    __syncthreads();

    find_radix_bucket_desc_256(
        s_u.hist, 4096u, tid, wid, lane, s_block, s_wave_cnt, topk,
        s_b0, s_gt0, s_eq0, s_rem0);
    __syncthreads();

    const std::uint32_t b0 = s_b0;
    const std::uint32_t eq0 = s_eq0;
    std::uint32_t final_thresh = 0u;

    if (eq0 <= kFastB0Cap) {
        // Fast path (99.9% of rows): single global pass collects > b0 into s_u.win and == b0 into LDS,
        // then resolves exact 32-bit threshold and lowest-index tie-breaking 100% in LDS.
        for (std::uint32_t chunk = 0u; chunk < cnt; chunk += 256u) {
            const std::uint32_t k = chunk + tid;
            bool is_gt = false;
            bool is_eq = false;
            std::uint32_t key = 0u;
            std::uint32_t ls = 0u;
            float sc = 0.0f;
            if (k < cnt) {
                sc = row_sc[k];
                key = float_to_ordered_u32(sc);
                const std::uint32_t bk = key >> 20u;
                if (bk > b0) {
                    is_gt = true;
                    ls = row_ci[k];
                } else if (bk == b0) {
                    is_eq = true;
                    ls = row_ci[k];
                }
            }
            if (__syncthreads_or(is_gt) != 0) {
                const std::uint32_t already = s_write_cnt;
                const std::uint32_t lane_mask = static_cast<std::uint32_t>(__ballot(is_gt) & 0xffffffffull);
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
                    s_write_cnt = already + acc;
                }
                __syncthreads();
                if (is_gt) {
                    const std::uint32_t dst = already + s_wave_off[wid] + lane_off;
                    if (dst < topk) {
                        s_u.win.key[dst] = kFinal ? (ls & 0xffffffu) : ls;
                        s_u.win.val[dst] = sc;
                    }
                }
                __syncthreads();
            }
            if (__syncthreads_or(is_eq) != 0) {
                const std::uint32_t already = s_b0_cnt;
                const std::uint32_t lane_mask = static_cast<std::uint32_t>(__ballot(is_eq) & 0xffffffffull);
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
                    s_b0_cnt = already + acc;
                }
                __syncthreads();
                if (is_eq) {
                    const std::uint32_t dst = already + s_wave_off[wid] + lane_off;
                    if (dst < kFastB0Cap) {
                        s_b0_key[dst] = key;
                        s_b0_ls[dst] = ls;
                    }
                }
                __syncthreads();
            }
        }

        const std::uint32_t b0_n = s_b0_cnt;
        if (tid == 0u) {
            s_prefix = b0 << 20u;
            s_rem = s_rem0;
            s_gt_total = 0u;
            s_eq_total = b0_n;
        }
        __syncthreads();

        // Refine lower 20 bits (8 + 8 + 4) entirely in LDS.
        constexpr std::uint32_t kSubShift[3] = {12u, 4u, 0u};
        constexpr std::uint32_t kSubMask[3] = {0xffu, 0xffu, 0x0fu};
        constexpr std::uint32_t kSubPMask[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
        constexpr std::uint32_t kSubBins[3] = {256u, 256u, 16u};

        for (std::uint32_t pass = 0u; pass < 3u; ++pass) {
            const std::uint32_t nb = kSubBins[pass];
            const std::uint32_t shift = kSubShift[pass];
            const std::uint32_t bmask = kSubMask[pass];
            const std::uint32_t pmask = kSubPMask[pass];
            if (tid < nb) s_subhist[tid] = 0u;
            __syncthreads();
            const std::uint32_t cur_prefix = s_prefix;
            for (std::uint32_t k = tid; k < b0_n; k += 256u) {
                const std::uint32_t key = s_b0_key[k];
                if ((key & pmask) == cur_prefix) {
                    atomicAdd(&s_subhist[(key >> shift) & bmask], 1u);
                }
            }
            __syncthreads();
            if (nb == 256u) {
                std::uint32_t chosen = 0u, gt = 0u, eq = 0u, rem = 0u;
                find_radix_bucket_desc_256(
                    s_subhist, 256u, tid, wid, lane, s_block, s_wave_cnt, s_rem,
                    chosen, gt, eq, rem);
                if (tid == 0u) {
                    s_prefix = cur_prefix | (chosen << shift);
                    s_gt_total += gt;
                    s_eq_total = eq;
                    s_rem = rem;
                }
            } else {
                if (tid == 0u) {
                    std::uint32_t rem = s_rem;
                    std::uint32_t gt = 0u;
                    std::uint32_t chosen = 0u;
                    std::uint32_t eq = 0u;
                    for (int b = 15; b >= 0; --b) {
                        const std::uint32_t c = s_subhist[b];
                        if (rem <= c) {
                            chosen = static_cast<std::uint32_t>(b);
                            eq = c;
                            break;
                        }
                        rem -= c;
                        gt += c;
                    }
                    s_prefix = cur_prefix | chosen;
                    s_gt_total += gt;
                    s_eq_total = eq;
                    s_rem = rem;
                }
            }
            __syncthreads();
        }

        final_thresh = s_prefix;
        const std::uint32_t need = (s_rem0 > s_gt_total) ? (s_rem0 - s_gt_total) : 0u;
        const std::uint32_t eq_b0 = s_eq_total;

        std::uint32_t lslot_cut = 0xffffffffu;
        if (need == 0u) {
            lslot_cut = 0u;
        } else if (eq_b0 > need) {
            if (tid == 0u) {
                s_lslot_prefix = 0u;
                s_lslot_rem = need;
            }
            __syncthreads();
            constexpr std::uint32_t kLShift[3] = {16u, 8u, 0u};
            constexpr std::uint32_t kLPMask[3] = {0u, 0xff0000u, 0xffff00u};
            for (std::uint32_t pass = 0u; pass < 3u; ++pass) {
                s_subhist[tid] = 0u;
                __syncthreads();
                const std::uint32_t cur_lp = s_lslot_prefix;
                const std::uint32_t shift = kLShift[pass];
                const std::uint32_t pmask = kLPMask[pass];
                for (std::uint32_t k = tid; k < b0_n; k += 256u) {
                    if (s_b0_key[k] == final_thresh) {
                        const std::uint32_t ls = s_b0_ls[k];
                        if (pass == 0u || (ls & pmask) == cur_lp) {
                            atomicAdd(&s_subhist[(ls >> shift) & 0xffu], 1u);
                        }
                    }
                }
                __syncthreads();
                std::uint32_t chosen = 0u, lt = 0u, eq = 0u, rem = 0u;
                find_radix_bucket_asc_256(
                    s_subhist, 256u, tid, wid, lane, s_block, s_wave_cnt, s_lslot_rem,
                    chosen, lt, eq, rem);
                if (tid == 0u) {
                    s_lslot_prefix = cur_lp | (chosen << shift);
                    s_lslot_rem = rem;
                }
                __syncthreads();
            }
            lslot_cut = s_lslot_prefix;
        }

        for (std::uint32_t chunk = 0u; chunk < b0_n; chunk += 256u) {
            const std::uint32_t k = chunk + tid;
            bool win = false;
            std::uint32_t sortkey = 0xffffffffu;
            float sc = 0.0f;
            if (k < b0_n) {
                const std::uint32_t key = s_b0_key[k];
                const std::uint32_t ls = s_b0_ls[k];
                if (key > final_thresh) {
                    win = true;
                    sc = ordered_u32_to_float(key);
                    sortkey = kFinal ? ((1u << 24u) | (ls & 0xffffffu)) : ls;
                } else if (key == final_thresh && need > 0u && ls <= lslot_cut) {
                    win = true;
                    sc = ordered_u32_to_float(key);
                    sortkey = kFinal ? ((2u << 24u) | (ls & 0xffffffu)) : ls;
                    if constexpr (!kFinal) {
                        atomicMax(&s_max_tie_lslot, ls);
                    }
                }
            }
            if (__syncthreads_or(win) == 0) continue;
            const std::uint32_t already = s_write_cnt;
            const std::uint32_t lane_mask = static_cast<std::uint32_t>(__ballot(win) & 0xffffffffull);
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
                s_write_cnt = already + acc;
            }
            __syncthreads();
            if (win) {
                const std::uint32_t dst = already + s_wave_off[wid] + lane_off;
                if (dst < topk) {
                    s_u.win.key[dst] = sortkey;
                    s_u.win.val[dst] = sc;
                }
            }
            __syncthreads();
        }
    } else {
        // Fallback path (rare tie spike > 1536 in bucket b0): exact lower-bit global radix passes.
        if (tid == 0u) {
            s_prefix = b0 << 20u;
            s_rem = s_rem0;
            s_gt_total = s_gt0;
            s_eq_total = eq0;
        }
        __syncthreads();

        constexpr std::uint32_t kShifts[2] = {10u, 0u};
        constexpr std::uint32_t kPrefixMask[2] = {0xfff00000u, 0xfffffc00u};

        for (std::uint32_t pass = 0u; pass < 2u; ++pass) {
            const std::uint32_t shift = kShifts[pass];
            const std::uint32_t pmask = kPrefixMask[pass];
            for (std::uint32_t b = tid; b < 1024u; b += 256u) s_u.hist[b] = 0u;
            __syncthreads();

            const std::uint32_t cur_prefix = s_prefix;
            for (std::uint32_t v = tid; v < vlen; v += 256u) {
                const float4 f = vsc[v];
                const std::uint32_t k0 = float_to_ordered_u32(f.x);
                const std::uint32_t k1 = float_to_ordered_u32(f.y);
                const std::uint32_t k2 = float_to_ordered_u32(f.z);
                const std::uint32_t k3 = float_to_ordered_u32(f.w);
                if ((k0 & pmask) == cur_prefix) atomicAdd(&s_u.hist[(k0 >> shift) & 0x3ffu], 1u);
                if ((k1 & pmask) == cur_prefix) atomicAdd(&s_u.hist[(k1 >> shift) & 0x3ffu], 1u);
                if ((k2 & pmask) == cur_prefix) atomicAdd(&s_u.hist[(k2 >> shift) & 0x3ffu], 1u);
                if ((k3 & pmask) == cur_prefix) atomicAdd(&s_u.hist[(k3 >> shift) & 0x3ffu], 1u);
            }
            if (tail + tid < cnt) {
                const std::uint32_t k = float_to_ordered_u32(row_sc[tail + tid]);
                if ((k & pmask) == cur_prefix) atomicAdd(&s_u.hist[(k >> shift) & 0x3ffu], 1u);
            }
            __syncthreads();

            std::uint32_t chosen = 0u, gt = 0u, eq = 0u, rem = 0u;
            find_radix_bucket_desc_256(
                s_u.hist, 1024u, tid, wid, lane, s_block, s_wave_cnt, s_rem,
                chosen, gt, eq, rem);
            if (tid == 0u) {
                s_prefix = cur_prefix | (chosen << shift);
                s_gt_total += gt;
                s_eq_total = eq;
                s_rem = rem;
            }
            __syncthreads();
        }

        final_thresh = s_prefix;
        const std::uint32_t gt_total = s_gt_total;
        const std::uint32_t eq_total = s_eq_total;
        const std::uint32_t need = (topk > gt_total) ? (topk - gt_total) : 0u;

        std::uint32_t lslot_cut = 0xffffffffu;
        if (need == 0u) {
            lslot_cut = 0u;
        } else if (eq_total > need) {
            if (tid == 0u) {
                s_lslot_prefix = 0u;
                s_lslot_rem = need;
            }
            __syncthreads();
            for (std::uint32_t pass = 0u; pass < 2u; ++pass) {
                const std::uint32_t shift = (pass == 0u) ? 12u : 0u;
                for (std::uint32_t b = tid; b < 4096u; b += 256u) s_u.hist[b] = 0u;
                __syncthreads();
                const std::uint32_t cur_lp = s_lslot_prefix;
                for (std::uint32_t k = tid; k < cnt; k += 256u) {
                    if (float_to_ordered_u32(row_sc[k]) == final_thresh) {
                        const std::uint32_t ls = row_ci[k];
                        if (pass == 0u || (ls & 0xfff000u) == cur_lp) {
                            atomicAdd(&s_u.hist[(ls >> shift) & 0xfffu], 1u);
                        }
                    }
                }
                __syncthreads();
                std::uint32_t chosen = 0u, lt = 0u, eq = 0u, rem = 0u;
                find_radix_bucket_asc_256(
                    s_u.hist, 4096u, tid, wid, lane, s_block, s_wave_cnt, s_lslot_rem,
                    chosen, lt, eq, rem);
                if (tid == 0u) {
                    s_lslot_prefix = cur_lp | (chosen << shift);
                    s_lslot_rem = rem;
                }
                __syncthreads();
            }
            lslot_cut = s_lslot_prefix;
        }
        __syncthreads();

        for (std::uint32_t chunk = 0u; chunk < cnt; chunk += 256u) {
            const std::uint32_t k = chunk + tid;
            bool win = false;
            std::uint32_t sortkey = 0xffffffffu;
            float sc = 0.0f;
            if (k < cnt) {
                sc = row_sc[k];
                const std::uint32_t key = float_to_ordered_u32(sc);
                const std::uint32_t ls = row_ci[k];
                if (key > final_thresh) {
                    win = true;
                    if constexpr (kFinal) {
                        const std::uint32_t grp = ((key >> 20u) > b0) ? 0u : 1u;
                        sortkey = (grp << 24u) | (ls & 0xffffffu);
                    } else {
                        sortkey = ls;
                    }
                } else if (key == final_thresh && need > 0u && ls <= lslot_cut) {
                    win = true;
                    if constexpr (kFinal) {
                        sortkey = (2u << 24u) | (ls & 0xffffffu);
                    } else {
                        sortkey = ls;
                        atomicMax(&s_max_tie_lslot, ls);
                    }
                }
            }
            if (__syncthreads_or(win) == 0) continue;
            const std::uint32_t already = s_write_cnt;
            const std::uint32_t lane_mask = static_cast<std::uint32_t>(__ballot(win) & 0xffffffffull);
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
                s_write_cnt = already + acc;
            }
            __syncthreads();
            if (win) {
                const std::uint32_t dst = already + s_wave_off[wid] + lane_off;
                if (dst < topk) {
                    s_u.win.key[dst] = sortkey;
                    s_u.win.val[dst] = sc;
                }
            }
            __syncthreads();
        }
    }

    if constexpr (!kFinal) {
        __syncthreads();
        for (std::uint32_t j = tid; j < topk; j += 256u) {
            row_ci[j] = s_u.win.key[j];
            row_sc[j] = s_u.win.val[j];
        }
        if (tid == 0u) {
            seed_tau_u32[row] = final_thresh;
            seed_max_tie_lslot[row] = s_max_tie_lslot;
            cand_counts[row * kDsaDosaCountStride] = topk;
        }
        return;
    }

    for (std::uint32_t j = tid; j < 2048u; j += 256u) {
        if (j >= topk) {
            s_u.win.key[j] = 0xffffffffu;
            s_u.win.val[j] = 0.0f;
        }
    }
    __syncthreads();

    bitonic_sort_2048_lds(s_u.win.key, s_u.win.val, tid);

    std::int32_t* out_idx = topk_indices + static_cast<std::size_t>(row) * topk;
    float* out_sc = topk_scores_out != nullptr
        ? (topk_scores_out + static_cast<std::size_t>(row) * topk)
        : nullptr;
    for (std::uint32_t j = tid; j < topk; j += 256u) {
        const std::uint32_t ls = s_u.win.key[j] & 0xffffffu;
        out_idx[j] = static_cast<std::int32_t>(
            dcp_global_pos_dev(ls, dcp_rank, dcp_world, dcp_page_size));
        if (out_sc != nullptr) out_sc[j] = s_u.win.val[j];
    }
    if (tid == 0u) {
        topk_counts[row] = topk;
    }
}

// ============================================================================
// A-646 64-key Register-Direct MQA WMMA Attention (Slot-Aware)
// ============================================================================

template <bool kPartialLse>
__global__ void __launch_bounds__(128) mistral5_sparse_mqa_attn_16q_wmma64_kernel(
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
    __shared__ std::uint16_t s_Q[16][264];
    __shared__ __align__(16) std::uint16_t s_P[16][72];
    __shared__ union {
        float s_S[16][66];
        std::uint16_t s_VT[256][40];
    } s_buf;
    __shared__ std::uint32_t s_pos[64];
    __shared__ float s_row_max[16];
    __shared__ float s_row_sum[16];
    __shared__ float s_corr[16];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;

    constexpr float kScale = 0.0625f;
    const bf16_t* q_row = q + static_cast<std::size_t>(row) * 16u * 256u;

    for (std::uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        const std::uint32_t qh = idx >> 8u;
        const std::uint32_t d = idx & 255u;
        s_Q[qh][d] = f32_to_bf16_fast_dsa(bf16_to_f32_dsa(q_row[idx]) * kScale);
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
    const std::uint32_t count = eff_slot == 0xffffffffu
        ? 0u
        : (has_indexer != 0u
            ? topk_counts[row]
            : dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size));
    const std::int32_t* idx_row = has_indexer != 0u
        ? (topk_indices + static_cast<std::size_t>(row) * topk_stride)
        : nullptr;

    for (std::uint32_t tile_base = 0u; tile_base < count; tile_base += 64u) {
        const std::uint32_t valid_in_tile =
            (count - tile_base) < 64u ? (count - tile_base) : 64u;

        const std::uint32_t tk_k = wave * 16u + lane_lo;
        const bool valid_k = tk_k < valid_in_tile;
        const std::uint32_t lpos_k = valid_k
            ? (idx_row != nullptr
                ? static_cast<std::uint32_t>(idx_row[tile_base + tk_k])
                : (tile_base + tk_k))
            : 0u;
        const std::uint32_t pos_k = valid_k
            ? paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lpos_k, dcp_page_size)
            : 0u;
        if (k_half == 0u) {
            s_pos[tk_k] = pos_k;
        }

        float8_t s_acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (fp8_kv_cache != 0u) {
            const std::uint8_t* kv_row = kv_cache_fp8 + static_cast<std::size_t>(pos_k) * kFp8KvRowBytes;
            const float ks0 = valid_k ? *reinterpret_cast<const float*>(kv_row + 512u) : 0.0f;
            const float ks1 = valid_k ? *reinterpret_cast<const float*>(kv_row + 516u) : 0.0f;
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 16u; ++ks) {
                const std::uint32_t k_off = ks * 16u + k_half * 8u;
                const short8_t af = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_Q[lane_lo][k_off]));
                short8_t bf = short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                if (valid_k) {
                    const uint2 kp = *reinterpret_cast<const uint2*>(kv_row + k_off);
                    const float sc = ks < 8u ? ks0 : ks1;
                    const uint2 b01 = fp8_x4_to_bf16_u2_gfx12(kp.x, sc);
                    const uint2 b23 = fp8_x4_to_bf16_u2_gfx12(kp.y, sc);
                    bf = __builtin_bit_cast(short8_t, make_uint4(b01.x, b01.y, b23.x, b23.y));
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
            }
        } else {
            const bf16_t* k_row = k_cache_bf16 + static_cast<std::size_t>(pos_k) * 256u;
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 16u; ++ks) {
                const std::uint32_t k_off = ks * 16u + k_half * 8u;
                const short8_t af = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_Q[lane_lo][k_off]));
                short8_t bf = short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                if (valid_k) {
                    bf = __builtin_bit_cast(
                        short8_t, *reinterpret_cast<const uint4*>(k_row + k_off));
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
            }
        }

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            s_buf.s_S[8u * k_half + e][tk_k] = s_acc[e];
        }
        __syncthreads();

        #pragma unroll
        for (std::uint32_t qh_off = 0u; qh_off < 4u; ++qh_off) {
            const std::uint32_t qh = wave * 4u + qh_off;
            const std::uint32_t tk0 = lane;
            const std::uint32_t tk1 = lane + 32u;
            const float v0 = (tk0 < valid_in_tile) ? s_buf.s_S[qh][tk0] : -__int_as_float(0x7f800000);
            const float v1 = (tk1 < valid_in_tile) ? s_buf.s_S[qh][tk1] : -__int_as_float(0x7f800000);
            float tmax = fmaxf(v0, v1);
            tmax = wave32_max_dsa(tmax);
            const float prev_max = s_row_max[qh];
            const float new_max = fmaxf(prev_max, tmax);
            const float corr = isfinite(prev_max) ? expf(prev_max - new_max) : 0.0f;
            const float p0 = (tk0 < valid_in_tile) ? expf(v0 - new_max) : 0.0f;
            const float p1 = (tk1 < valid_in_tile) ? expf(v1 - new_max) : 0.0f;
            s_P[qh][tk0] = f32_to_bf16_fast_dsa(p0);
            s_P[qh][tk1] = f32_to_bf16_fast_dsa(p1);
            float tsum = wave32_sum_dsa(p0 + p1);
            if (lane == 0u) {
                s_row_sum[qh] = s_row_sum[qh] * corr + tsum;
                s_row_max[qh] = new_max;
                s_corr[qh] = corr;
            }
        }
        __syncthreads();

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const float c = s_corr[8u * k_half + e];
            O_acc[0][e] *= c;
            O_acc[1][e] *= c;
            O_acc[2][e] *= c;
            O_acc[3][e] *= c;
        }

        const std::uint32_t lane_k = lane & 15u;
        const std::uint32_t lane_d = lane >> 4u;
        const std::uint32_t tk_local = (wave >> 1u) * 16u + lane_k;
        const std::uint32_t d_wave_base = (wave & 1u) * 128u;
        const std::uint32_t o0 = lane_d;
        const std::uint32_t o1 = lane_d ^ 1u;

        for (std::uint32_t half = 0u; half < 2u; ++half) {
            const std::uint32_t tk_base = half * 32u;
            if (tk_base >= valid_in_tile) break;
            const std::uint32_t tk = tk_base + tk_local;
            const bool valid_v = tk < valid_in_tile;
            const std::uint32_t pos_v = valid_v ? s_pos[tk] : 0u;

            if (fp8_kv_cache != 0u) {
                const std::uint8_t* kv_row = kv_cache_fp8 + static_cast<std::size_t>(pos_v) * kFp8KvRowBytes;
                const float vs = valid_v
                    ? *reinterpret_cast<const float*>(kv_row + 512u + ((wave & 1u) ? 12u : 8u))
                    : 0.0f;
                #pragma unroll
                for (std::uint32_t d_blk = 0u; d_blk < 8u; ++d_blk) {
                    const std::uint32_t d0 = d_wave_base + d_blk * 16u + lane_d * 8u;
                    uint2 v01 = make_uint2(0u, 0u);
                    uint2 v23 = make_uint2(0u, 0u);
                    if (valid_v) {
                        const uint2 vp = *reinterpret_cast<const uint2*>(kv_row + 256u + d0);
                        v01 = fp8_x4_to_bf16_u2_gfx12(vp.x, vs);
                        v23 = fp8_x4_to_bf16_u2_gfx12(vp.y, vs);
                    }
                    const std::uint16_t a0 = static_cast<std::uint16_t>(v01.x & 0xffffu);
                    const std::uint16_t a1 = static_cast<std::uint16_t>(v01.x >> 16u);
                    const std::uint16_t a2 = static_cast<std::uint16_t>(v01.y & 0xffffu);
                    const std::uint16_t a3 = static_cast<std::uint16_t>(v01.y >> 16u);
                    const std::uint16_t a4 = static_cast<std::uint16_t>(v23.x & 0xffffu);
                    const std::uint16_t a5 = static_cast<std::uint16_t>(v23.x >> 16u);
                    const std::uint16_t a6 = static_cast<std::uint16_t>(v23.y & 0xffffu);
                    const std::uint16_t a7 = static_cast<std::uint16_t>(v23.y >> 16u);
                    s_buf.s_VT[d0 + o0][tk_local] = lane_d ? a1 : a0;
                    s_buf.s_VT[d0 + o1][tk_local] = lane_d ? a0 : a1;
                    s_buf.s_VT[d0 + 2u + o0][tk_local] = lane_d ? a3 : a2;
                    s_buf.s_VT[d0 + 2u + o1][tk_local] = lane_d ? a2 : a3;
                    s_buf.s_VT[d0 + 4u + o0][tk_local] = lane_d ? a5 : a4;
                    s_buf.s_VT[d0 + 4u + o1][tk_local] = lane_d ? a4 : a5;
                    s_buf.s_VT[d0 + 6u + o0][tk_local] = lane_d ? a7 : a6;
                    s_buf.s_VT[d0 + 6u + o1][tk_local] = lane_d ? a6 : a7;
                }
            } else {
                const bf16_t* v_row = v_cache_bf16 + static_cast<std::size_t>(pos_v) * 256u;
                #pragma unroll
                for (std::uint32_t d_blk = 0u; d_blk < 8u; ++d_blk) {
                    const std::uint32_t d0 = d_wave_base + d_blk * 16u + lane_d * 8u;
                    const uint4 vv = valid_v
                        ? *reinterpret_cast<const uint4*>(v_row + d0)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const std::uint16_t a0 = static_cast<std::uint16_t>(vv.x & 0xffffu);
                    const std::uint16_t a1 = static_cast<std::uint16_t>(vv.x >> 16u);
                    const std::uint16_t a2 = static_cast<std::uint16_t>(vv.y & 0xffffu);
                    const std::uint16_t a3 = static_cast<std::uint16_t>(vv.y >> 16u);
                    const std::uint16_t a4 = static_cast<std::uint16_t>(vv.z & 0xffffu);
                    const std::uint16_t a5 = static_cast<std::uint16_t>(vv.z >> 16u);
                    const std::uint16_t a6 = static_cast<std::uint16_t>(vv.w & 0xffffu);
                    const std::uint16_t a7 = static_cast<std::uint16_t>(vv.w >> 16u);
                    s_buf.s_VT[d0 + o0][tk_local] = lane_d ? a1 : a0;
                    s_buf.s_VT[d0 + o1][tk_local] = lane_d ? a0 : a1;
                    s_buf.s_VT[d0 + 2u + o0][tk_local] = lane_d ? a3 : a2;
                    s_buf.s_VT[d0 + 2u + o1][tk_local] = lane_d ? a2 : a3;
                    s_buf.s_VT[d0 + 4u + o0][tk_local] = lane_d ? a5 : a4;
                    s_buf.s_VT[d0 + 4u + o1][tk_local] = lane_d ? a4 : a5;
                    s_buf.s_VT[d0 + 6u + o0][tk_local] = lane_d ? a7 : a6;
                    s_buf.s_VT[d0 + 6u + o1][tk_local] = lane_d ? a6 : a7;
                }
            }
            __syncthreads();

            const std::uint32_t sub_steps = (valid_in_tile - tk_base > 16u) ? 2u : 1u;
            for (std::uint32_t ks = 0u; ks < sub_steps; ++ks) {
                const short8_t pf = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_P[lane_lo][tk_base + ks * 16u + k_half * 8u]));
                #pragma unroll
                for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
                    const std::uint32_t d_row = wave * 64u + dt * 16u + lane_lo;
                    const short8_t vf = __builtin_bit_cast(
                        short8_t, *reinterpret_cast<const uint4*>(&s_buf.s_VT[d_row][ks * 16u + k_half * 8u]));
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf, vf, O_acc[dt]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
        const std::uint32_t d = wave * 64u + dt * 16u + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qh = 8u * k_half + e;
            const float rsum = s_row_sum[qh];
            const float inv_sum = rsum > 0.0f ? (1.0f / rsum) : 0.0f;
            const float val = O_acc[dt][e] * inv_sum;
            const std::size_t out_idx = (static_cast<std::size_t>(row) * 16u + qh) * 256u + d;
            if constexpr (kPartialLse) {
                partial_o_f32[out_idx] = (rsum > 0.0f) ? val : 0.0f;
            } else {
                output_bf16[out_idx] = f32_to_bf16_dsa(val);
            }
        }
    }
    if constexpr (kPartialLse) {
        if (tid < 16u) {
            const float rsum = s_row_sum[tid];
            partial_lse_f32[static_cast<std::size_t>(row) * 16u + tid] =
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

// ============================================================================
// Pillar 3.1: Slot-Aware Decode Split-K FlashDecoding (wmma64 + online merge)
// ============================================================================

__global__ void __launch_bounds__(128) mistral5_sparse_mqa_attn_16q_wmma64_splitk_kernel(
    const bf16_t* __restrict__ q,
    const std::uint8_t* __restrict__ kv_cache_fp8,
    const bf16_t* __restrict__ k_cache_bf16,
    const bf16_t* __restrict__ v_cache_bf16,
    std::uint32_t fp8_kv_cache,
    const std::int32_t* __restrict__ topk_indices,
    const std::uint32_t* __restrict__ topk_counts,
    std::uint32_t has_indexer,
    float* __restrict__ split_o_f32,
    float* __restrict__ split_lse_f32,
    std::uint32_t num_splits,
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
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t split_id = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::size_t split_slot = static_cast<std::size_t>(row) * num_splits + split_id;

    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    const std::uint32_t count = eff_slot == 0xffffffffu
        ? 0u
        : (has_indexer != 0u
            ? topk_counts[row]
            : dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size));

    const std::uint32_t raw_per_split = (count + num_splits - 1u) / num_splits;
    const std::uint32_t per_split = (raw_per_split + 63u) & ~63u;
    const std::uint32_t key_start = split_id * per_split;
    const std::uint32_t key_end = (key_start < count)
        ? ((key_start + per_split < count) ? (key_start + per_split) : count)
        : key_start;

    if (key_start >= key_end) {
        if (tid < 16u) {
            split_lse_f32[split_slot * 16u + tid] = -__int_as_float(0x7f800000);
        }
        return;
    }

    __shared__ std::uint16_t s_Q[16][264];
    __shared__ __align__(16) std::uint16_t s_P[16][72];
    __shared__ union {
        float s_S[16][66];
        std::uint16_t s_VT[256][40];
    } s_buf;
    __shared__ std::uint32_t s_pos[64];
    __shared__ float s_row_max[16];
    __shared__ float s_row_sum[16];
    __shared__ float s_corr[16];

    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;

    constexpr float kScale = 0.0625f;
    const bf16_t* q_row = q + static_cast<std::size_t>(row) * 16u * 256u;

    for (std::uint32_t idx = tid; idx < 16u * 256u; idx += 128u) {
        const std::uint32_t qh = idx >> 8u;
        const std::uint32_t d = idx & 255u;
        s_Q[qh][d] = f32_to_bf16_fast_dsa(bf16_to_f32_dsa(q_row[idx]) * kScale);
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

    const std::int32_t* idx_row = has_indexer != 0u
        ? (topk_indices + static_cast<std::size_t>(row) * topk_stride)
        : nullptr;

    for (std::uint32_t tile_base = key_start; tile_base < key_end; tile_base += 64u) {
        const std::uint32_t valid_in_tile =
            (key_end - tile_base) < 64u ? (key_end - tile_base) : 64u;

        const std::uint32_t tk_k = wave * 16u + lane_lo;
        const bool valid_k = tk_k < valid_in_tile;
        const std::uint32_t lpos_k = valid_k
            ? (idx_row != nullptr
                ? static_cast<std::uint32_t>(idx_row[tile_base + tk_k])
                : (tile_base + tk_k))
            : 0u;
        const std::uint32_t pos_k = valid_k
            ? paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lpos_k, dcp_page_size)
            : 0u;
        if (k_half == 0u) {
            s_pos[tk_k] = pos_k;
        }

        float8_t s_acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (fp8_kv_cache != 0u) {
            const std::uint8_t* kv_row = kv_cache_fp8 + static_cast<std::size_t>(pos_k) * kFp8KvRowBytes;
            const float ks0 = valid_k ? *reinterpret_cast<const float*>(kv_row + 512u) : 0.0f;
            const float ks1 = valid_k ? *reinterpret_cast<const float*>(kv_row + 516u) : 0.0f;
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 16u; ++ks) {
                const std::uint32_t k_off = ks * 16u + k_half * 8u;
                const short8_t af = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_Q[lane_lo][k_off]));
                short8_t bf = short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                if (valid_k) {
                    const uint2 kp = *reinterpret_cast<const uint2*>(kv_row + k_off);
                    const float sc = ks < 8u ? ks0 : ks1;
                    const uint2 b01 = fp8_x4_to_bf16_u2_gfx12(kp.x, sc);
                    const uint2 b23 = fp8_x4_to_bf16_u2_gfx12(kp.y, sc);
                    bf = __builtin_bit_cast(short8_t, make_uint4(b01.x, b01.y, b23.x, b23.y));
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
            }
        } else {
            const bf16_t* k_row = k_cache_bf16 + static_cast<std::size_t>(pos_k) * 256u;
            #pragma unroll
            for (std::uint32_t ks = 0u; ks < 16u; ++ks) {
                const std::uint32_t k_off = ks * 16u + k_half * 8u;
                const short8_t af = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_Q[lane_lo][k_off]));
                short8_t bf = short8_t{0, 0, 0, 0, 0, 0, 0, 0};
                if (valid_k) {
                    bf = __builtin_bit_cast(
                        short8_t, *reinterpret_cast<const uint4*>(k_row + k_off));
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af, bf, s_acc);
            }
        }

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            s_buf.s_S[8u * k_half + e][tk_k] = s_acc[e];
        }
        __syncthreads();

        #pragma unroll
        for (std::uint32_t qh_off = 0u; qh_off < 4u; ++qh_off) {
            const std::uint32_t qh = wave * 4u + qh_off;
            const std::uint32_t tk0 = lane;
            const std::uint32_t tk1 = lane + 32u;
            const float v0 = (tk0 < valid_in_tile) ? s_buf.s_S[qh][tk0] : -__int_as_float(0x7f800000);
            const float v1 = (tk1 < valid_in_tile) ? s_buf.s_S[qh][tk1] : -__int_as_float(0x7f800000);
            float tmax = wave32_max_dsa(fmaxf(v0, v1));
            const float prev_max = s_row_max[qh];
            const float new_max = fmaxf(prev_max, tmax);
            const float corr = isfinite(prev_max) ? expf(prev_max - new_max) : 0.0f;
            const float p0 = (tk0 < valid_in_tile) ? expf(v0 - new_max) : 0.0f;
            const float p1 = (tk1 < valid_in_tile) ? expf(v1 - new_max) : 0.0f;
            s_P[qh][tk0] = f32_to_bf16_fast_dsa(p0);
            s_P[qh][tk1] = f32_to_bf16_fast_dsa(p1);
            float tsum = wave32_sum_dsa(p0 + p1);
            if (lane == 0u) {
                s_row_sum[qh] = s_row_sum[qh] * corr + tsum;
                s_row_max[qh] = new_max;
                s_corr[qh] = corr;
            }
        }
        __syncthreads();

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const float c = s_corr[8u * k_half + e];
            O_acc[0][e] *= c;
            O_acc[1][e] *= c;
            O_acc[2][e] *= c;
            O_acc[3][e] *= c;
        }

        const std::uint32_t lane_k = lane & 15u;
        const std::uint32_t lane_d = lane >> 4u;
        const std::uint32_t tk_local = (wave >> 1u) * 16u + lane_k;
        const std::uint32_t d_wave_base = (wave & 1u) * 128u;
        const std::uint32_t o0 = lane_d;
        const std::uint32_t o1 = lane_d ^ 1u;

        for (std::uint32_t half = 0u; half < 2u; ++half) {
            const std::uint32_t tk_base = half * 32u;
            if (tk_base >= valid_in_tile) break;
            const std::uint32_t tk = tk_base + tk_local;
            const bool valid_v = tk < valid_in_tile;
            const std::uint32_t pos_v = valid_v ? s_pos[tk] : 0u;

            if (fp8_kv_cache != 0u) {
                const std::uint8_t* kv_row = kv_cache_fp8 + static_cast<std::size_t>(pos_v) * kFp8KvRowBytes;
                const float vs = valid_v
                    ? *reinterpret_cast<const float*>(kv_row + 512u + ((wave & 1u) ? 12u : 8u))
                    : 0.0f;
                #pragma unroll
                for (std::uint32_t d_blk = 0u; d_blk < 8u; ++d_blk) {
                    const std::uint32_t d0 = d_wave_base + d_blk * 16u + lane_d * 8u;
                    uint2 v01 = make_uint2(0u, 0u);
                    uint2 v23 = make_uint2(0u, 0u);
                    if (valid_v) {
                        const uint2 vp = *reinterpret_cast<const uint2*>(kv_row + 256u + d0);
                        v01 = fp8_x4_to_bf16_u2_gfx12(vp.x, vs);
                        v23 = fp8_x4_to_bf16_u2_gfx12(vp.y, vs);
                    }
                    const std::uint16_t a0 = static_cast<std::uint16_t>(v01.x & 0xffffu);
                    const std::uint16_t a1 = static_cast<std::uint16_t>(v01.x >> 16u);
                    const std::uint16_t a2 = static_cast<std::uint16_t>(v01.y & 0xffffu);
                    const std::uint16_t a3 = static_cast<std::uint16_t>(v01.y >> 16u);
                    const std::uint16_t a4 = static_cast<std::uint16_t>(v23.x & 0xffffu);
                    const std::uint16_t a5 = static_cast<std::uint16_t>(v23.x >> 16u);
                    const std::uint16_t a6 = static_cast<std::uint16_t>(v23.y & 0xffffu);
                    const std::uint16_t a7 = static_cast<std::uint16_t>(v23.y >> 16u);
                    s_buf.s_VT[d0 + o0][tk_local] = lane_d ? a1 : a0;
                    s_buf.s_VT[d0 + o1][tk_local] = lane_d ? a0 : a1;
                    s_buf.s_VT[d0 + 2u + o0][tk_local] = lane_d ? a3 : a2;
                    s_buf.s_VT[d0 + 2u + o1][tk_local] = lane_d ? a2 : a3;
                    s_buf.s_VT[d0 + 4u + o0][tk_local] = lane_d ? a5 : a4;
                    s_buf.s_VT[d0 + 4u + o1][tk_local] = lane_d ? a4 : a5;
                    s_buf.s_VT[d0 + 6u + o0][tk_local] = lane_d ? a7 : a6;
                    s_buf.s_VT[d0 + 6u + o1][tk_local] = lane_d ? a6 : a7;
                }
            } else {
                const bf16_t* v_row = v_cache_bf16 + static_cast<std::size_t>(pos_v) * 256u;
                #pragma unroll
                for (std::uint32_t d_blk = 0u; d_blk < 8u; ++d_blk) {
                    const std::uint32_t d0 = d_wave_base + d_blk * 16u + lane_d * 8u;
                    const uint4 vv = valid_v
                        ? *reinterpret_cast<const uint4*>(v_row + d0)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const std::uint16_t a0 = static_cast<std::uint16_t>(vv.x & 0xffffu);
                    const std::uint16_t a1 = static_cast<std::uint16_t>(vv.x >> 16u);
                    const std::uint16_t a2 = static_cast<std::uint16_t>(vv.y & 0xffffu);
                    const std::uint16_t a3 = static_cast<std::uint16_t>(vv.y >> 16u);
                    const std::uint16_t a4 = static_cast<std::uint16_t>(vv.z & 0xffffu);
                    const std::uint16_t a5 = static_cast<std::uint16_t>(vv.z >> 16u);
                    const std::uint16_t a6 = static_cast<std::uint16_t>(vv.w & 0xffffu);
                    const std::uint16_t a7 = static_cast<std::uint16_t>(vv.w >> 16u);
                    s_buf.s_VT[d0 + o0][tk_local] = lane_d ? a1 : a0;
                    s_buf.s_VT[d0 + o1][tk_local] = lane_d ? a0 : a1;
                    s_buf.s_VT[d0 + 2u + o0][tk_local] = lane_d ? a3 : a2;
                    s_buf.s_VT[d0 + 2u + o1][tk_local] = lane_d ? a2 : a3;
                    s_buf.s_VT[d0 + 4u + o0][tk_local] = lane_d ? a5 : a4;
                    s_buf.s_VT[d0 + 4u + o1][tk_local] = lane_d ? a4 : a5;
                    s_buf.s_VT[d0 + 6u + o0][tk_local] = lane_d ? a7 : a6;
                    s_buf.s_VT[d0 + 6u + o1][tk_local] = lane_d ? a6 : a7;
                }
            }
            __syncthreads();

            const std::uint32_t sub_steps = (valid_in_tile - tk_base > 16u) ? 2u : 1u;
            for (std::uint32_t ks = 0u; ks < sub_steps; ++ks) {
                const short8_t pf = __builtin_bit_cast(
                    short8_t, *reinterpret_cast<const uint4*>(&s_P[lane_lo][tk_base + ks * 16u + k_half * 8u]));
                #pragma unroll
                for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
                    const std::uint32_t d_row = wave * 64u + dt * 16u + lane_lo;
                    const short8_t vf = __builtin_bit_cast(
                        short8_t, *reinterpret_cast<const uint4*>(&s_buf.s_VT[d_row][ks * 16u + k_half * 8u]));
                    O_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(pf, vf, O_acc[dt]);
                }
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
        const std::uint32_t d = wave * 64u + dt * 16u + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qh = 8u * k_half + e;
            const float rsum = s_row_sum[qh];
            const float inv_sum = rsum > 0.0f ? (1.0f / rsum) : 0.0f;
            const float val = (rsum > 0.0f) ? (O_acc[dt][e] * inv_sum) : 0.0f;
            split_o_f32[(split_slot * 16u + qh) * 256u + d] = val;
        }
    }
    if (tid < 16u) {
        const float rsum = s_row_sum[tid];
        split_lse_f32[split_slot * 16u + tid] =
            (rsum > 0.0f) ? (s_row_max[tid] + logf(rsum)) : -__int_as_float(0x7f800000);
    }
#else
    (void)q; (void)kv_cache_fp8; (void)k_cache_bf16; (void)v_cache_bf16;
    (void)fp8_kv_cache; (void)topk_indices; (void)topk_counts; (void)has_indexer;
    (void)split_o_f32; (void)split_lse_f32; (void)num_splits;
    (void)base_pos; (void)topk_stride; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)step_desc; (void)batch_desc; (void)page_table; (void)max_local_pages; (void)slot_id;
#endif
}

template <bool kPartialLse>
__global__ void __launch_bounds__(256) mistral5_sparse_mqa_splitk_merge_kernel(
    const float* __restrict__ split_o_f32,
    const float* __restrict__ split_lse_f32,
    bf16_t* __restrict__ output_bf16,
    float* __restrict__ partial_o_f32,
    float* __restrict__ partial_lse_f32,
    std::uint32_t num_splits) {
    __shared__ float s_lse[32];
    __shared__ float s_w[32];
    __shared__ float s_global_lse;

    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = threadIdx.x;

    if (d < num_splits) {
        const std::size_t split_slot = static_cast<std::size_t>(row) * num_splits + d;
        s_lse[d] = split_lse_f32[split_slot * 16u + qh];
    }
    __syncthreads();

    if (d < 32u) {
        const float lse_s = (d < num_splits) ? s_lse[d] : -__int_as_float(0x7f800000);
        const float max_lse = wave32_max_dsa(lse_s);
        const float w = (d < num_splits && isfinite(lse_s) && isfinite(max_lse))
            ? expf(lse_s - max_lse)
            : 0.0f;
        const float sum_w = wave32_sum_dsa(w);
        if (d < num_splits) {
            s_w[d] = (sum_w > 0.0f) ? (w / sum_w) : 0.0f;
        }
        if (d == 0u) {
            s_global_lse = (sum_w > 0.0f && isfinite(max_lse))
                ? (max_lse + logf(sum_w))
                : -__int_as_float(0x7f800000);
        }
    }
    __syncthreads();

    float acc = 0.0f;
    for (std::uint32_t s = 0u; s < num_splits; ++s) {
        const float w = s_w[s];
        if (w == 0.0f) continue;
        const std::size_t split_slot = static_cast<std::size_t>(row) * num_splits + s;
        acc = fmaf(w, split_o_f32[(split_slot * 16u + qh) * 256u + d], acc);
    }

    const std::size_t out_idx = (static_cast<std::size_t>(row) * 16u + qh) * 256u + d;
    if constexpr (kPartialLse) {
        partial_o_f32[out_idx] = acc;
        if (d == 0u) {
            partial_lse_f32[static_cast<std::size_t>(row) * 16u + qh] = s_global_lse;
        }
    } else {
        output_bf16[out_idx] = f32_to_bf16_dsa(acc);
    }
}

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
    __shared__ std::uint16_t s_Q[16][264];
    __shared__ std::uint16_t s_K[16][264];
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

    constexpr float kScale = 0.0625f;
    constexpr std::uint32_t heads = kReplicated ? 8u : 16u;
    const std::size_t out_row = row + static_cast<std::size_t>(blockIdx.y) * gridDim.x;
    const bf16_t* q_row = q + static_cast<std::size_t>(row) * heads * 256u;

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
            const std::uint32_t d_base = lane * 8u;
            if (tk < valid_in_tile) {
                const std::uint32_t lpos = idx_row != nullptr
                    ? static_cast<std::uint32_t>(idx_row[tile_base + tk])
                    : (kReplicated ? dcp_global_pos_dev(tile_base + tk, blockIdx.y, 2u, dcp_page_size)
                                   : tile_base + tk);
                const std::uint32_t pos = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lpos, dcp_page_size);
                if (fp8_kv_cache != 0u) {
                    const std::uint8_t* kv_row = kv_cache_fp8 + static_cast<std::size_t>(pos) * kFp8KvRowBytes;
                    const float* sc = reinterpret_cast<const float*>(kv_row + 512u);
                    const float ks = (lane < 16u) ? sc[0] : sc[1];
                    const float vs = (lane < 16u) ? sc[2] : sc[3];
                    const uint2 kp = *reinterpret_cast<const uint2*>(kv_row + d_base);
                    const uint2 vp = *reinterpret_cast<const uint2*>(kv_row + 256u + d_base);
                    const uint2 k01 = fp8_x4_to_bf16_u2_gfx12(kp.x, ks);
                    const uint2 k23 = fp8_x4_to_bf16_u2_gfx12(kp.y, ks);
                    *reinterpret_cast<uint4*>(&s_K[tk][d_base]) =
                        make_uint4(k01.x, k01.y, k23.x, k23.y);
                    const uint2 v01 = fp8_x4_to_bf16_u2_gfx12(vp.x, vs);
                    const uint2 v23 = fp8_x4_to_bf16_u2_gfx12(vp.y, vs);
                    s_VT[d_base + 0u][tk] = static_cast<std::uint16_t>(v01.x & 0xffffu);
                    s_VT[d_base + 1u][tk] = static_cast<std::uint16_t>(v01.x >> 16u);
                    s_VT[d_base + 2u][tk] = static_cast<std::uint16_t>(v01.y & 0xffffu);
                    s_VT[d_base + 3u][tk] = static_cast<std::uint16_t>(v01.y >> 16u);
                    s_VT[d_base + 4u][tk] = static_cast<std::uint16_t>(v23.x & 0xffffu);
                    s_VT[d_base + 5u][tk] = static_cast<std::uint16_t>(v23.x >> 16u);
                    s_VT[d_base + 6u][tk] = static_cast<std::uint16_t>(v23.y & 0xffffu);
                    s_VT[d_base + 7u][tk] = static_cast<std::uint16_t>(v23.y >> 16u);
                } else {
                    const bf16_t* kp = k_cache_bf16 + static_cast<std::size_t>(pos) * 256u;
                    const bf16_t* vp = v_cache_bf16 + static_cast<std::size_t>(pos) * 256u;
                    *reinterpret_cast<uint4*>(&s_K[tk][d_base]) =
                        *reinterpret_cast<const uint4*>(kp + d_base);
                    const uint4 vv = *reinterpret_cast<const uint4*>(vp + d_base);
                    s_VT[d_base + 0u][tk] = static_cast<std::uint16_t>(vv.x & 0xffffu);
                    s_VT[d_base + 1u][tk] = static_cast<std::uint16_t>(vv.x >> 16u);
                    s_VT[d_base + 2u][tk] = static_cast<std::uint16_t>(vv.y & 0xffffu);
                    s_VT[d_base + 3u][tk] = static_cast<std::uint16_t>(vv.y >> 16u);
                    s_VT[d_base + 4u][tk] = static_cast<std::uint16_t>(vv.z & 0xffffu);
                    s_VT[d_base + 5u][tk] = static_cast<std::uint16_t>(vv.z >> 16u);
                    s_VT[d_base + 6u][tk] = static_cast<std::uint16_t>(vv.w & 0xffffu);
                    s_VT[d_base + 7u][tk] = static_cast<std::uint16_t>(vv.w >> 16u);
                }
            } else {
                *reinterpret_cast<uint4*>(&s_K[tk][d_base]) = make_uint4(0u, 0u, 0u, 0u);
                #pragma unroll
                for (std::uint32_t b = 0u; b < 8u; ++b) {
                    s_VT[d_base + b][tk] = 0u;
                }
            }
        }
        __syncthreads();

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

        #pragma unroll
        for (std::uint32_t pass = 0u; pass < 2u; ++pass) {
            const std::uint32_t qh = wave * 4u + pass * 2u + k_half;
            const std::uint32_t tk = lane_lo;
            float lg = -__int_as_float(0x7f800000);
            if (tk < valid_in_tile) {
                lg = s_S_part[0][qh][tk] + s_S_part[1][qh][tk] +
                     s_S_part[2][qh][tk] + s_S_part[3][qh][tk];
            }
            float tmax = lg;
            tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 16));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 16));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 16));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 16));
            const float prev_max = s_row_max[qh];
            const float new_max = fmaxf(prev_max, tmax);
            const float corr = isfinite(prev_max) ? expf(prev_max - new_max) : 0.0f;
            const float p = (tk < valid_in_tile) ? expf(lg - new_max) : 0.0f;
            s_P[qh][tk] = f32_to_bf16_dsa(p).data;
            float tsum = p;
            tsum += __shfl_xor(tsum, 8, 16);
            tsum += __shfl_xor(tsum, 4, 16);
            tsum += __shfl_xor(tsum, 2, 16);
            tsum += __shfl_xor(tsum, 1, 16);
            if (tk == 0u) {
                s_row_sum[qh] = s_row_sum[qh] * corr + tsum;
                s_row_max[qh] = new_max;
                s_corr[qh] = corr;
            }
        }
        __syncthreads();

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

std::uint32_t select_mqa_splitk_count(std::uint32_t rows, std::uint32_t max_slots) noexcept {
    std::uint32_t s = 0u;
    if (rows <= 4u) s = 32u;
    else if (rows <= 16u) s = 16u;
    else if (rows <= 32u) s = 8u;
    else if (rows <= 64u) s = 4u;
    while (s > 1u && rows * s > max_slots) {
        s >>= 1u;
    }
    return s;
}

SHELF_M5_KERNEL_NS_END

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
    SHELF_M5_LAUNCH(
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
    SHELF_M5_LAUNCH(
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
    SHELF_M5_LAUNCH(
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
    SHELF_M5_LAUNCH(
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
    std::uint32_t slot_id,
    std::uint8_t* q_fp8_scratch,
    float* q_wscale_scratch,
    std::uint32_t slot_count,
    std::uint32_t physical_pages) {
    if (rows == 0u) return hipSuccess;
    if (dcp_world == 0u || dcp_rank >= dcp_world || dcp_page_size == 0u ||
        (batch_desc && (rows > kMistral5MaxBatchRows || row_offset > kMistral5MaxBatchRows - rows)) ||
        (step_desc && (rows > kMistral5GraphMaxRows || row_offset > kMistral5GraphMaxRows - rows)) ||
        n_heads == 0u || head_dim == 0u || score_stride == 0u ||
        (page_table && (!max_local_pages || !slot_count || !physical_pages ||
                        (!batch_desc && slot_id >= slot_count)))) {
        return hipErrorInvalidValue;
    }
    const DsaScorePages pages{page_table, max_local_pages, slot_count, physical_pages};
    const bool use_desc = (step_desc != nullptr || batch_desc != nullptr);
    const std::uint32_t local_total = use_desc
        ? score_stride
        : dcp_local_valid_len(total_len, dcp_rank, dcp_world, dcp_page_size);
    if (!use_desc && (total_len == 0u || local_total == 0u)) return hipSuccess;
    if (local_total > score_stride) return hipErrorInvalidValue;
    const float weights_scale = 1.0f / std::sqrt(static_cast<float>(n_heads) * static_cast<float>(head_dim));
    const std::uint32_t raw_gx = (local_total + 3u) / 4u;
    const std::uint32_t fixed_gx = raw_gx == 0u ? 1u : (raw_gx > 512u ? 512u : raw_gx);
    const std::uint32_t gx = use_desc ? fixed_gx : raw_gx;

    const auto aligned16 = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u; };
    if (n_heads == 4u && head_dim == 128u && aligned16(q) &&
        (fp8_indexer ? aligned16(k_cache_fp8) && aligned16(q_fp8_scratch) : aligned16(k_cache_bf16))) {
        const std::uint32_t raw_k64 = (local_total + 63u) / 64u;
        const std::uint32_t k64_tiles = raw_k64 == 0u ? 1u : raw_k64;
        if (fp8_indexer) {
            if (!use_desc && rows >= 16u) {
                if (q_fp8_scratch != nullptr && q_wscale_scratch != nullptr) {
                    SHELF_M5_LAUNCH(
                        mistral5_dsa_q_quant_fp8_kernel, dim3(rows), dim3(128u), 0u, stream,
                        q, weights, q_fp8_scratch, q_wscale_scratch, rows, weights_scale);
                    const hipError_t qerr = hipGetLastError();
                    if (qerr != hipSuccess) return qerr;
                    const std::uint32_t gy = (rows + 31u) / 32u;
                    const std::uint32_t gx_cap = (512u + gy - 1u) / gy;
                    const std::uint32_t gx_t = k64_tiles < gx_cap ? k64_tiles : gx_cap;
                    const dim3 grid(gx_t == 0u ? 1u : gx_t, gy, 1u);
                    SHELF_M5_LAUNCH(
                        mistral5_dsa_score_fp8_wmma_tiled_kernel, grid, dim3(128u), 0u, stream,
                        q_fp8_scratch, q_wscale_scratch, k_cache_fp8, k_cache_scales, scores,
                        base_pos, rows, local_total, score_stride, dcp_rank, dcp_world, dcp_page_size,
                        pages, slot_id);
                    return hipGetLastError();
                }
                const dim3 grid((local_total + 15u) / 16u, (rows + 15u) / 16u, 1u);
                SHELF_M5_LAUNCH(
                    mistral5_dsa_score_fp8_wmma_kernel, grid, dim3(128u), 0u, stream,
                    q, weights, k_cache_fp8, k_cache_scales, scores,
                    base_pos, rows, local_total, score_stride, weights_scale,
                    dcp_rank, dcp_world, dcp_page_size, pages, slot_id);
                return hipGetLastError();
            }
            const std::uint32_t gy = (rows + 3u) / 4u;
            const std::uint32_t gx_cap = 256u / gy > 0u ? 256u / gy : 1u;
            const std::uint32_t gx_s = k64_tiles < gx_cap ? k64_tiles : gx_cap;
            const dim3 grid(gx_s == 0u ? 1u : gx_s, gy, 1u);
            SHELF_M5_LAUNCH(
                mistral5_dsa_score_fp8_wmma_small_kernel, grid, dim3(128u), 0u, stream,
                q, weights, k_cache_fp8, k_cache_scales, scores,
                base_pos, rows, local_total, score_stride, weights_scale,
                dcp_rank, dcp_world, dcp_page_size, step_desc, batch_desc, row_offset,
                pages, slot_id);
            return hipGetLastError();
        }
        if (!use_desc && rows >= 32u) {
            const std::uint32_t gy = (rows + 31u) / 32u;
            const std::uint32_t gx_cap = (512u + gy - 1u) / gy;
            const std::uint32_t gx_t = k64_tiles < gx_cap ? k64_tiles : gx_cap;
            const dim3 grid(gx_t == 0u ? 1u : gx_t, gy, 1u);
            SHELF_M5_LAUNCH(
                mistral5_dsa_score_bf16_wmma_tiled_kernel, grid, dim3(128u), 0u, stream,
                q, weights, k_cache_bf16, scores,
                base_pos, rows, local_total, score_stride, weights_scale,
                dcp_rank, dcp_world, dcp_page_size, pages, slot_id);
            return hipGetLastError();
        }
        const std::uint32_t gy = (rows + 3u) / 4u;
        const std::uint32_t gx_cap = 256u / gy > 0u ? 256u / gy : 1u;
        const std::uint32_t gx_s = k64_tiles < gx_cap ? k64_tiles : gx_cap;
        const dim3 grid(gx_s == 0u ? 1u : gx_s, gy, 1u);
        SHELF_M5_LAUNCH(
            mistral5_dsa_score_bf16_wmma_small_kernel, grid, dim3(128u), 0u, stream,
            q, weights, k_cache_bf16, scores,
            base_pos, rows, local_total, score_stride, weights_scale,
            dcp_rank, dcp_world, dcp_page_size, step_desc, batch_desc, row_offset,
            pages, slot_id);
        return hipGetLastError();
    }

    const dim3 grid(gx, rows, 1u);
    SHELF_M5_LAUNCH(
        mistral5_dsa_score_kernel, grid, dim3(128u), 0u, stream,
        q, weights, k_cache_fp8, k_cache_scales, k_cache_bf16,
        fp8_indexer ? 1u : 0u, scores, base_pos, local_total, score_stride,
        n_heads, head_dim, weights_scale, dcp_rank, dcp_world, dcp_page_size,
        step_desc, batch_desc, row_offset, pages, slot_id);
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
    std::uint32_t row_offset,
    std::uint32_t* multi_part_hist,
    std::uint32_t* multi_state,
    std::uint32_t* multi_cand_idx,
    std::uint32_t* multi_cand_key,
    std::uint32_t multi_cand_cap,
    int force_multicta_mode) {
    if (rows == 0u) return hipSuccess;

    if (dcp_world == 0u || dcp_rank >= dcp_world || dcp_page_size == 0u ||
        (batch_desc && (rows > kMistral5MaxBatchRows || row_offset > kMistral5MaxBatchRows - rows)) ||
        (step_desc && (rows > kMistral5GraphMaxRows || row_offset > kMistral5GraphMaxRows - rows)) ||
        !score_stride || !topk || topk > 2048u) {
        return hipErrorInvalidValue;
    }
    const bool has_multi_ws =
        rows <= kDsaTopkMultiCtaMaxRows &&
        multi_part_hist != nullptr && (reinterpret_cast<std::uintptr_t>(multi_part_hist) & 15u) == 0u &&
        multi_state != nullptr &&
        multi_cand_idx != nullptr &&
        multi_cand_key != nullptr &&
        multi_cand_cap > 0u;
    const bool use_desc = (step_desc != nullptr || batch_desc != nullptr);
    const std::uint32_t eager_local_len = !use_desc
        ? dcp_local_valid_len(base_pos + rows, dcp_rank, dcp_world, dcp_page_size)
        : 0u;
    if (eager_local_len > score_stride) return hipErrorInvalidValue;
    const bool eager_long = !use_desc && eager_local_len > 8192u && eager_local_len > topk;
    const bool use_multi = has_multi_ws &&
        ((force_multicta_mode > 0) ||
         (force_multicta_mode < 0 && env_flag_default_on("SHELF_MISTRAL5_MULTICTA_TOPK") &&
          (use_desc || eager_long)));

    if (use_multi) {
        const std::uint32_t num_ctas = (rows <= 4u) ? 16u : 8u;
        SHELF_M5_LAUNCH(
            mistral5_dsa_topk_multi_hist_kernel,
            dim3(num_ctas, rows, 1u), dim3(256u), 0u, stream,
            scores, topk_indices, topk_scores_out, topk_counts,
            multi_part_hist, multi_state,
            base_pos, score_stride, topk, num_ctas,
            dcp_rank, dcp_world, dcp_page_size,
            step_desc, batch_desc, row_offset);
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;

        SHELF_M5_LAUNCH(
            mistral5_dsa_topk_multi_select_b0_kernel,
            dim3(rows), dim3(256u), 0u, stream,
            multi_part_hist, multi_state, topk, num_ctas, multi_cand_cap);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        SHELF_M5_LAUNCH(
            mistral5_dsa_topk_multi_scatter_kernel,
            dim3(num_ctas, rows, 1u), dim3(256u), 0u, stream,
            scores, topk_indices, topk_scores_out, multi_state,
            multi_cand_idx, multi_cand_key,
            score_stride, topk, num_ctas, multi_cand_cap,
            dcp_rank, dcp_world, dcp_page_size);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        SHELF_M5_LAUNCH(
            mistral5_dsa_topk_multi_finalize_kernel,
            dim3(rows), dim3(256u), 0u, stream,
            scores, topk_indices, topk_scores_out, topk_counts,
            multi_state, multi_cand_idx, multi_cand_key,
            score_stride, topk, multi_cand_cap,
            dcp_rank, dcp_world, dcp_page_size);
        return hipGetLastError();
    }

    SHELF_M5_LAUNCH(
        mistral5_dsa_topk_kernel, dim3(rows), dim3(256u), 0u, stream,
        scores, topk_indices, topk_scores_out, topk_counts,
        base_pos, score_stride, topk, dcp_rank, dcp_world, dcp_page_size,
        step_desc, batch_desc, row_offset);
    return hipGetLastError();
}

DsaDosaBatchPlan plan_dsa_dosa_batch(
    std::size_t workspace_floats,
    std::uint32_t rows,
    std::uint32_t base_pos,
    std::uint32_t total_len,
    std::uint32_t topk,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    bool fp8_indexer,
    bool has_q_fp8_scratch,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    int force_dosa_mode) noexcept {
    DsaDosaBatchPlan plan{};
    if (force_dosa_mode == 0) return plan;
    if (rows < 16u || n_heads != 4u || head_dim != 128u || topk == 0u || topk > 2048u ||
        dcp_world == 0u || dcp_rank >= dcp_world || dcp_page_size == 0u) {
        return plan;
    }
    if (fp8_indexer && !has_q_fp8_scratch) return plan;
    if (!fp8_indexer && rows < 32u && force_dosa_mode < 0) return plan;
    const std::uint32_t min_valid = dcp_local_valid_len(base_pos + 1u, dcp_rank, dcp_world, dcp_page_size);
    const std::uint32_t local_total = dcp_local_valid_len(total_len, dcp_rank, dcp_world, dcp_page_size);
    const std::uint32_t min_gate =
        (force_dosa_mode > 0) ? kDsaDosaMinLocalLen : kDsaDosaAutoLocalLenGate;
    if (min_valid < min_gate || local_total < min_valid || local_total > 0x00ffffffu) {
        return plan;
    }

    auto try_cap = [&](std::uint32_t req_cap) -> bool {
        std::uint32_t cand_cap = req_cap < kDsaDosaSeedTotal ? kDsaDosaSeedTotal : req_cap;
        cand_cap = (cand_cap + 15u) & ~15u;
        const std::uint32_t max_wave =
            cand_cap > topk ? (((cand_cap - topk) & ~63u) < kDsaDosaMaxWaveLenCap
                                   ? ((cand_cap - topk) & ~63u)
                                   : kDsaDosaMaxWaveLenCap)
                            : 0u;
        if (local_total > kDsaDosaSeedTotal && max_wave < 2048u) return false;
        const DsaDosaWavePlan wp = dsa_dosa_make_wave_plan(local_total, max_wave);
        if (local_total > kDsaDosaSeedTotal &&
            (wp.num_waves == 0u || wp.waves[wp.num_waves - 1u].start != kDsaDosaAnchorA)) {
            return false;
        }
        const std::size_t per_row_words = 2ull * static_cast<std::size_t>(cand_cap);
        constexpr std::size_t kHeaderReserve = 16384ull;
        if (workspace_floats <= kHeaderReserve + per_row_words * 16ull) return false;
        const std::size_t raw_rows = (workspace_floats - kHeaderReserve) / per_row_words;
        std::uint32_t b_rows = static_cast<std::uint32_t>(raw_rows > rows ? rows : raw_rows);
        if (b_rows > 512u) b_rows = 512u;
        if (b_rows >= 32u && b_rows < rows) b_rows &= ~31u;
        if (b_rows < 16u) return false;
        const std::uint32_t r_pad = (b_rows + 15u) & ~15u;
        const std::size_t hdr =
            ((static_cast<std::size_t>(2u * r_pad) +
              static_cast<std::size_t>(b_rows) * kDsaDosaCountStride) + 63ull) & ~63ull;
        if (hdr + static_cast<std::size_t>(b_rows) * per_row_words > workspace_floats) return false;
        plan.eligible = true;
        plan.batch_rows = b_rows;
        plan.cand_cap = cand_cap;
        plan.header_words = static_cast<std::uint32_t>(hdr);
        plan.max_wave_len = max_wave;
        return true;
    };

    // For moderate local lengths (<= 18K), cand_cap <= 16320 fits the entire gap in 1 wave at batch_rows=512.
    // For longer contexts (> 18K), cand_cap = 32704 guarantees max_wave = 28672 <= cand_cap - topk (zero overflow!).
    const std::uint32_t primary_cap =
        (local_total <= 18368u) ? (local_total < 16320u ? local_total : 16320u) : 32704u;
    if (try_cap(primary_cap)) return plan;
    const std::uint32_t fallback_cap = local_total < 8192u ? local_total : 8192u;
    (void)try_cap(fallback_cap);
    return plan;
}

hipError_t launch_dsa_scores_and_topk_dosa(
    const bf16_t* q,
    const bf16_t* weights,
    const std::uint8_t* k_cache_fp8,
    const float* k_cache_scales,
    const bf16_t* k_cache_bf16,
    bool fp8_indexer,
    float* workspace_f32,
    std::size_t workspace_floats,
    std::int32_t* topk_indices,
    std::uint32_t* topk_counts,
    float* topk_scores_out,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t total_len,
    std::uint32_t topk,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const std::int32_t* page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id,
    std::uint8_t* q_fp8_scratch,
    float* q_wscale_scratch,
    std::uint32_t slot_count,
    std::uint32_t physical_pages,
    int force_dosa_mode,
    std::uint64_t* diag_stats) {
    if (rows == 0u) return hipSuccess;
    const auto aligned16 = [](const void* p) {
        return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0u;
    };
    if (q == nullptr || weights == nullptr || workspace_f32 == nullptr ||
        topk_indices == nullptr || topk_counts == nullptr ||
        !aligned16(q) || !aligned16(workspace_f32) ||
        (fp8_indexer ? (k_cache_fp8 == nullptr || k_cache_scales == nullptr ||
                        !aligned16(k_cache_fp8) || q_fp8_scratch == nullptr ||
                        q_wscale_scratch == nullptr || !aligned16(q_fp8_scratch))
                     : (k_cache_bf16 == nullptr || !aligned16(k_cache_bf16))) ||
        (page_table != nullptr && (!max_local_pages || !slot_count || !physical_pages || slot_id >= slot_count))) {
        return hipErrorInvalidValue;
    }

    const DsaDosaBatchPlan plan = plan_dsa_dosa_batch(
        workspace_floats, rows, base_pos, total_len, topk, n_heads, head_dim,
        fp8_indexer, (q_fp8_scratch != nullptr && q_wscale_scratch != nullptr),
        dcp_rank, dcp_world, dcp_page_size, force_dosa_mode);
    if (!plan.eligible) return hipErrorInvalidValue;

    const DsaScorePages pages{page_table, max_local_pages, slot_count, physical_pages};
    const float weights_scale = 1.0f / std::sqrt(static_cast<float>(n_heads) * static_cast<float>(head_dim));
    const std::uint32_t cand_cap = plan.cand_cap;

    for (std::uint32_t r_off = 0u; r_off < rows; r_off += plan.batch_rows) {
        const std::uint32_t r_cnt = (rows - r_off) < plan.batch_rows ? (rows - r_off) : plan.batch_rows;
        const std::uint32_t cur_base_pos = base_pos + r_off;
        const std::uint32_t sub_total_len =
            (cur_base_pos + r_cnt) < total_len ? (cur_base_pos + r_cnt) : total_len;
        const std::uint32_t sub_local_total =
            dcp_local_valid_len(sub_total_len, dcp_rank, dcp_world, dcp_page_size);
        const bf16_t* cur_q = q + static_cast<std::size_t>(r_off) * n_heads * head_dim;
        const bf16_t* cur_w = weights + static_cast<std::size_t>(r_off) * n_heads;
        std::int32_t* cur_out_idx = topk_indices + static_cast<std::size_t>(r_off) * topk;
        float* cur_out_sc = topk_scores_out != nullptr
            ? (topk_scores_out + static_cast<std::size_t>(r_off) * topk)
            : nullptr;
        std::uint32_t* cur_out_cnt = topk_counts + r_off;

        const std::uint32_t r_pad = (r_cnt + 15u) & ~15u;
        const std::size_t hdr_words =
            ((static_cast<std::size_t>(2u * r_pad) +
              static_cast<std::size_t>(r_cnt) * kDsaDosaCountStride) + 63ull) & ~63ull;
        const std::size_t row_arr_words = static_cast<std::size_t>(r_cnt) * cand_cap;
        auto* ws_u32 = reinterpret_cast<std::uint32_t*>(workspace_f32);
        std::uint32_t* seed_tau_u32 = ws_u32;
        std::uint32_t* seed_max_tie_lslot = ws_u32 + r_pad;
        std::uint32_t* cand_counts = ws_u32 + 2u * r_pad;
        std::uint32_t* cand_idx = ws_u32 + hdr_words;
        float* cand_score = reinterpret_cast<float*>(ws_u32 + hdr_words + row_arr_words);

        if (fp8_indexer) {
            SHELF_M5_LAUNCH(
                mistral5_dsa_q_quant_fp8_kernel, dim3(r_cnt), dim3(128u), 0u, stream,
                cur_q, cur_w, q_fp8_scratch, q_wscale_scratch, r_cnt, weights_scale);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;
        }

        const DsaDosaWavePlan wp = dsa_dosa_make_wave_plan(sub_local_total, plan.max_wave_len);
        const std::uint32_t recent_start = wp.recent_start;

        const std::uint32_t gy = (r_cnt + 31u) / 32u;
        const std::uint32_t gx_seed_cap = (512u + gy - 1u) / gy;
        constexpr std::uint32_t kSeedTiles = kDsaDosaSeedTotal >> 6u;
        const std::uint32_t gx_seed = kSeedTiles < gx_seed_cap ? kSeedTiles : gx_seed_cap;

        if (fp8_indexer) {
            SHELF_M5_LAUNCH(
                mistral5_dsa_dosa_seed_fp8_wmma_kernel,
                dim3(gx_seed == 0u ? 1u : gx_seed, gy, 1u), dim3(128u), 0u, stream,
                q_fp8_scratch, q_wscale_scratch, k_cache_fp8, k_cache_scales,
                cand_score, cand_cap, recent_start, cur_base_pos, r_cnt, sub_local_total,
                dcp_rank, dcp_world, dcp_page_size, pages, slot_id);
        } else {
            SHELF_M5_LAUNCH(
                mistral5_dsa_dosa_seed_bf16_wmma_kernel,
                dim3(gx_seed == 0u ? 1u : gx_seed, gy, 1u), dim3(128u), 0u, stream,
                cur_q, cur_w, k_cache_bf16,
                cand_score, cand_cap, recent_start, cur_base_pos, r_cnt, sub_local_total, weights_scale,
                dcp_rank, dcp_world, dcp_page_size, pages, slot_id);
        }
        hipError_t err = hipGetLastError();
        if (err != hipSuccess) return err;

        SHELF_M5_LAUNCH(
            mistral5_dsa_dosa_seed_thresh_kernel, dim3(r_cnt), dim3(256u), 0u, stream,
            cand_idx, cand_score, seed_tau_u32, seed_max_tie_lslot, cand_counts,
            cand_cap, recent_start, topk);
        err = hipGetLastError();
        if (err != hipSuccess) return err;

        const std::uint32_t gx_scan_cap = (512u + gy - 1u) / gy;
        if (wp.num_waves == 0u) {
            SHELF_M5_LAUNCH(
                (mistral5_dsa_dosa_compact_topk_kernel<true>), dim3(r_cnt), dim3(256u), 0u, stream,
                cand_idx, cand_score, seed_tau_u32, seed_max_tie_lslot, cand_counts,
                cur_out_idx, cur_out_sc, cur_out_cnt,
                cand_cap, cur_base_pos, sub_local_total, topk,
                dcp_rank, dcp_world, dcp_page_size, diag_stats);
            err = hipGetLastError();
            if (err != hipSuccess) return err;
        } else {
            for (std::uint32_t wi = 0u; wi < wp.num_waves; ++wi) {
                const std::uint32_t w_start = wp.waves[wi].start;
                const std::uint32_t w_end = wp.waves[wi].end;
                const std::uint32_t w_tiles = (w_end - w_start + 63u) >> 6u;
                const std::uint32_t gx_scan = w_tiles < gx_scan_cap ? w_tiles : gx_scan_cap;
                if (fp8_indexer) {
                    SHELF_M5_LAUNCH(
                        mistral5_dsa_dosa_scan_fp8_wmma_kernel,
                        dim3(gx_scan == 0u ? 1u : gx_scan, gy, 1u), dim3(128u), 0u, stream,
                        q_fp8_scratch, q_wscale_scratch, k_cache_fp8, k_cache_scales,
                        seed_tau_u32, seed_max_tie_lslot, cand_idx, cand_score, cand_counts, cand_cap,
                        w_start, w_end, cur_base_pos, r_cnt, sub_local_total,
                        dcp_rank, dcp_world, dcp_page_size, pages, slot_id);
                } else {
                    SHELF_M5_LAUNCH(
                        mistral5_dsa_dosa_scan_bf16_wmma_kernel,
                        dim3(gx_scan == 0u ? 1u : gx_scan, gy, 1u), dim3(128u), 0u, stream,
                        cur_q, cur_w, k_cache_bf16,
                        seed_tau_u32, seed_max_tie_lslot, cand_idx, cand_score, cand_counts, cand_cap,
                        w_start, w_end, cur_base_pos, r_cnt, sub_local_total, weights_scale,
                        dcp_rank, dcp_world, dcp_page_size, pages, slot_id);
                }
                err = hipGetLastError();
                if (err != hipSuccess) return err;

                const bool is_final = (wi + 1u == wp.num_waves);
                if (is_final) {
                    SHELF_M5_LAUNCH(
                        (mistral5_dsa_dosa_compact_topk_kernel<true>), dim3(r_cnt), dim3(256u), 0u, stream,
                        cand_idx, cand_score, seed_tau_u32, seed_max_tie_lslot, cand_counts,
                        cur_out_idx, cur_out_sc, cur_out_cnt,
                        cand_cap, cur_base_pos, sub_local_total, topk,
                        dcp_rank, dcp_world, dcp_page_size, diag_stats);
                } else {
                    SHELF_M5_LAUNCH(
                        (mistral5_dsa_dosa_compact_topk_kernel<false>), dim3(r_cnt), dim3(256u), 0u, stream,
                        cand_idx, cand_score, seed_tau_u32, seed_max_tie_lslot, cand_counts,
                        cur_out_idx, cur_out_sc, cur_out_cnt,
                        cand_cap, cur_base_pos, sub_local_total, topk,
                        dcp_rank, dcp_world, dcp_page_size, diag_stats);
                }
                err = hipGetLastError();
                if (err != hipSuccess) return err;
            }
        }
    }
    return hipSuccess;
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
    std::uint32_t slot_id,
    float* splitk_o,
    float* splitk_lse,
    std::uint32_t splitk_max_slots,
    int force_splitk_mode) {
    if (rows == 0u || num_q_heads == 0u) return hipSuccess;

    if (split_replicated) {
        if (num_q_heads != 8u || num_kv_heads != 1u || head_dim != 256u || dcp_world != 1u ||
            !dcp_page_size || !partial_o_f32 || !partial_lse_f32 || !output ||
            (has_indexer && (!topk_indices || !topk_counts || !topk_stride || topk_stride > 2048u))) {
            return hipErrorInvalidValue;
        }
        SHELF_M5_LAUNCH(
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
        const std::uint32_t num_splits = (splitk_o != nullptr && splitk_lse != nullptr && splitk_max_slots > 0u)
            ? select_mqa_splitk_count(rows, splitk_max_slots)
            : 0u;
        const bool use_desc = (step_desc != nullptr || batch_desc != nullptr);
        const std::uint32_t eager_max_keys = has_indexer
            ? topk_stride
            : dcp_local_valid_len(base_pos + rows, dcp_rank, dcp_world, dcp_page_size);
        const bool use_splitk =
            (num_splits >= 2u) &&
            ((force_splitk_mode > 0) ||
             (force_splitk_mode < 0 && env_flag_default_on("SHELF_MISTRAL5_SPLITK_MQA") &&
              (use_desc || eager_max_keys >= 256u)));

        if (use_splitk) {
            SHELF_M5_LAUNCH(
                mistral5_sparse_mqa_attn_16q_wmma64_splitk_kernel,
                dim3(rows, num_splits, 1u), dim3(128u), 0u, stream,
                q, kv_cache_fp8, k_cache_bf16, v_cache_bf16,
                fp8_kv_cache ? 1u : 0u, topk_indices, topk_counts,
                has_indexer ? 1u : 0u, splitk_o, splitk_lse, num_splits,
                base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size,
                step_desc, batch_desc, page_table, max_local_pages, slot_id);
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;

            if (is_partial) {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_splitk_merge_kernel<true>),
                    dim3(16u, rows, 1u), dim3(256u), 0u, stream,
                    splitk_o, splitk_lse, output, partial_o_f32, partial_lse_f32, num_splits);
            } else {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_splitk_merge_kernel<false>),
                    dim3(16u, rows, 1u), dim3(256u), 0u, stream,
                    splitk_o, splitk_lse, output, partial_o_f32, partial_lse_f32, num_splits);
            }
            return hipGetLastError();
        }

        if (is_partial) {
            SHELF_M5_LAUNCH(
                (mistral5_sparse_mqa_attn_16q_wmma64_kernel<true>),
                dim3(rows), dim3(128u), 0u, stream,
                q, kv_cache_fp8, k_cache_bf16, v_cache_bf16,
                fp8_kv_cache ? 1u : 0u, topk_indices, topk_counts,
                has_indexer ? 1u : 0u, output, partial_o_f32, partial_lse_f32,
                base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size, step_desc,
                batch_desc, page_table, max_local_pages, slot_id);
        } else {
            SHELF_M5_LAUNCH(
                (mistral5_sparse_mqa_attn_16q_wmma64_kernel<false>),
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
    SHELF_M5_LAUNCH(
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

SHELF_M5_KERNEL_NS_BEGIN

template <std::uint32_t kKBits>
__global__ void __launch_bounds__(64) mistral5_kv_write_rotg4_kernel(
    const bf16_t* __restrict__ k,
    const bf16_t* __restrict__ v,
    std::uint8_t* __restrict__ k_cache,
    std::uint8_t* __restrict__ v_cache,
    std::uint16_t* __restrict__ k_sink,
    std::uint16_t* __restrict__ v_sink,
    std::uint32_t sink_tokens,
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
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t gpos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    if (eff_slot == 0xffffffffu || (step_desc && !batch_desc && gpos >= step_desc->seq_len)) return;
    if (dcp_page_owner_dev(gpos, dcp_world, dcp_page_size) != dcp_rank) return;

    const std::uint32_t lslot = dcp_local_slot_dev(gpos, dcp_world, dcp_page_size);
    const std::uint32_t pslot = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lslot, dcp_page_size);
    const std::uint32_t kh = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::uint32_t warp = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const bool is_v = (warp == 1u);
    const std::uint32_t salt = is_v ? kSaltVO : kSaltKQ;

    const bf16_t* src_vec = (is_v ? v : k) +
        (static_cast<std::size_t>(row) * num_kv_heads + kh) * 256u + lane * 8u;
    float x[8];
    #pragma unroll
    for (std::uint32_t j = 0u; j < 8u; ++j) {
        const std::uint16_t bits = src_vec[j].data;
        const float raw = bf16_to_f32_dsa(src_vec[j]);
        const float val = ((bits & 0x7f80u) == 0x7f80u)
            ? 0.0f
            : fminf(65504.0f, fmaxf(-65504.0f, raw));
        x[j] = val * sign_of(lane * 8u + j, salt);
    }
    wht32_warp(x, lane);
    #pragma unroll
    for (std::uint32_t j = 0u; j < 8u; ++j) {
        x[j] = fminf(65504.0f, fmaxf(-65504.0f, x[j]));
    }

    if (sink_tokens > 0u && gpos < sink_tokens) {
        std::uint16_t* sink_base = is_v ? v_sink : k_sink;
        if (sink_base != nullptr) {
            const std::size_t soff =
                ((static_cast<std::size_t>(eff_slot) * sink_tokens + gpos) * num_kv_heads + kh) * 256u +
                lane * 8u;
            std::uint16_t hbuf[8];
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                hbuf[j] = __half_as_ushort(__float2half(x[j]));
            }
            __builtin_memcpy(sink_base + soff, hbuf, sizeof(hbuf));
        }
    }

    const std::size_t dst_slot = static_cast<std::size_t>(pslot) * num_kv_heads + kh;
    if (is_v) {
        encode_rotg4_warp<4u>(x, lane, v_cache + dst_slot * 136u);
    } else {
        constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 168u : 136u;
        encode_rotg4_warp<kKBits>(x, lane, k_cache + dst_slot * kKSlotBytes);
    }
}

template <std::uint32_t kBits>
__device__ __forceinline__ half8_t decode_rotg4_word_to_half8(
    std::uint32_t w4,
    std::uint32_t msb8,
    std::uint32_t mode,
    __half2 rg2,
    std::uint32_t rot_f16_lut,
    std::uint32_t g5_f16_lut) {
    std::uint32_t packed[4];
    if constexpr (kBits == 5u) {
        #pragma unroll
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            const std::uint32_t j0 = j * 2u;
            const std::uint32_t j1 = j0 + 1u;
            const std::uint32_t c0 = ((w4 >> (j0 * 4u)) & 0xFu) | (((msb8 >> j0) & 1u) << 4u);
            const std::uint32_t c1 = ((w4 >> (j1 * 4u)) & 0xFu) | (((msb8 >> j1) & 1u) << 4u);
            const std::uint16_t h0 = static_cast<std::uint16_t>(__shfl(g5_f16_lut, static_cast<int>(c0), 32));
            const std::uint16_t h1 = static_cast<std::uint16_t>(__shfl(g5_f16_lut, static_cast<int>(c1), 32));
            const __half2 prod = __hmul2(__halves2half2(__ushort_as_half(h0), __ushort_as_half(h1)), rg2);
            __builtin_memcpy(&packed[j], &prod, sizeof(std::uint32_t));
        }
    } else {
        const std::uint32_t lbase = (mode != 0u) ? 16u : 0u;
        #pragma unroll
        for (std::uint32_t j = 0u; j < 4u; ++j) {
            const std::uint32_t c0 = lbase | ((w4 >> (j * 8u)) & 0xFu);
            const std::uint32_t c1 = lbase | ((w4 >> (j * 8u + 4u)) & 0xFu);
            const std::uint16_t h0 = static_cast<std::uint16_t>(__shfl(rot_f16_lut, static_cast<int>(c0), 32));
            const std::uint16_t h1 = static_cast<std::uint16_t>(__shfl(rot_f16_lut, static_cast<int>(c1), 32));
            const __half2 prod = __hmul2(__halves2half2(__ushort_as_half(h0), __ushort_as_half(h1)), rg2);
            __builtin_memcpy(&packed[j], &prod, sizeof(std::uint32_t));
        }
    }
    return __builtin_bit_cast(half8_t, packed);
}

template <std::uint32_t kKBits, bool kPartialLse, bool kReplicated = false>
__global__ void __launch_bounds__(128) mistral5_sparse_mqa_rotg4_16q_kernel(
    const bf16_t* __restrict__ q,
    const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache,
    const std::uint16_t* __restrict__ k_sink,
    const std::uint16_t* __restrict__ v_sink,
    std::uint32_t sink_tokens,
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
    using namespace shelf::kernel::detail::rotg4;
    __shared__ _Float16 s_Q[16][264];
    __shared__ _Float16 s_P[16][64];
    __shared__ union {
        float s_S[16][66];
        _Float16 s_VT[256][40];
        float o_lds[16][256];
    } s_buf;
    __shared__ std::uint32_t s_pslot[64];
    __shared__ std::uint32_t s_gpos[64];
    __shared__ std::uint64_t s_vhdr[64];
    __shared__ float s_v_svec[64];
    __shared__ float s_q_scale[16];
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

    const std::uint32_t rot_f16_lut = (lane < 16u)
        ? static_cast<std::uint32_t>(kG4F16[lane])
        : static_cast<std::uint32_t>(kM4OddF16[lane - 16u]);
    const std::uint32_t g5_f16_lut = (kKBits == 5u) ? static_cast<std::uint32_t>(kG5F16[lane]) : 0u;

    constexpr float kScale = 0.0625f;
    constexpr std::uint32_t heads = kReplicated ? 8u : 16u;
    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 168u : 136u;
    const std::size_t out_row = row + static_cast<std::size_t>(blockIdx.y) * gridDim.x;
    const bf16_t* q_row = q + static_cast<std::size_t>(row) * heads * 256u;

    #pragma unroll
    for (std::uint32_t qi = 0u; qi < 4u; ++qi) {
        const std::uint32_t qh = qi * 4u + wave;
        if (qh < heads) {
            const bf16_t* qp = q_row + static_cast<std::size_t>(qh) * 256u + lane * 8u;
            float qx[8];
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                qx[j] = bf16_to_f32_dsa(qp[j]) * sign_of(lane * 8u + j, kSaltKQ);
            }
            wht32_warp(qx, lane);
            float amax = 0.0f;
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                amax = fmaxf(amax, fabsf(qx[j]));
            }
            amax = wave32_max_dsa(amax);
            const float inv = amax > 0.0f ? (1.0f / amax) : 0.0f;
            if (lane == 0u) s_q_scale[qh] = amax * kScale;
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                s_Q[qh][lane * 8u + j] = static_cast<_Float16>(qx[j] * inv);
            }
        } else {
            if (lane == 0u) s_q_scale[qh] = 0.0f;
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                s_Q[qh][lane * 8u + j] = static_cast<_Float16>(0.0f);
            }
        }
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
    std::uint32_t count = (eff_slot == 0xffffffffu || (step_desc && !batch_desc && q_pos >= step_desc->seq_len))
        ? 0u
        : (has_indexer != 0u
            ? min(topk_counts[row], topk_stride)
            : dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size));
    const std::int32_t* idx_row = has_indexer != 0u
        ? (topk_indices + static_cast<std::size_t>(row) * topk_stride)
        : nullptr;

    if constexpr (kReplicated) {
        if (eff_slot == 0xffffffffu || (step_desc && !batch_desc && q_pos >= step_desc->seq_len)) {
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

    const std::uint32_t lane_k = lane & 15u;
    const std::uint32_t lane_d = lane >> 4u;
    const std::uint32_t tk_local = (wave >> 1u) * 16u + lane_k;
    const std::uint32_t d_wave_base = (wave & 1u) * 128u;
    const std::uint32_t o0 = lane_d;
    const std::uint32_t o1 = lane_d ^ 1u;

    for (std::uint32_t tile_base = 0u; tile_base < count; tile_base += 64u) {
        const std::uint32_t valid_in_tile =
            (count - tile_base) < 64u ? (count - tile_base) : 64u;

        const std::uint32_t tk_k = wave * 16u + lane_lo;
        const bool valid_k = tk_k < valid_in_tile;
        const std::uint32_t lpos_k = valid_k
            ? (idx_row != nullptr
                ? static_cast<std::uint32_t>(idx_row[tile_base + tk_k])
                : (kReplicated ? dcp_global_pos_dev(tile_base + tk_k, blockIdx.y, 2u, dcp_page_size)
                               : (tile_base + tk_k)))
            : 0u;
        const std::uint32_t gpos_k = valid_k
            ? dcp_global_pos_dev(lpos_k, dcp_rank, dcp_world, dcp_page_size)
            : 0u;
        const std::uint32_t pos_k = valid_k
            ? paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lpos_k, dcp_page_size)
            : 0u;
        const bool is_sink_k = valid_k && sink_tokens > 0u && gpos_k < sink_tokens && k_sink != nullptr;
        const std::uint8_t* k_row = k_cache + static_cast<std::size_t>(pos_k) * kKSlotBytes;
        const std::uint16_t* k_sink_ptr = is_sink_k
            ? (k_sink + (static_cast<std::size_t>(eff_slot) * sink_tokens + gpos_k) * 256u)
            : nullptr;

        std::uint64_t khdr = 0ull;
        std::uint32_t kmode = 0u;
        float k_svec = 0.0f;
        if (valid_k) {
            if (is_sink_k) {
                k_svec = 1.0f;
            } else {
                khdr = load_rotg4_hdr(k_row, kKSlotBytes);
                kmode = unpack_rotg4_mode(khdr);
                k_svec = unpack_rotg4_eff_svec(khdr);
            }
        }
        if (k_half == 0u) {
            s_pslot[tk_k] = pos_k;
            s_gpos[tk_k] = gpos_k;
            if (!valid_k) {
                s_vhdr[tk_k] = 0ull;
                s_v_svec[tk_k] = 0.0f;
            } else if (sink_tokens > 0u && gpos_k < sink_tokens && v_sink != nullptr) {
                s_vhdr[tk_k] = 0ull;
                s_v_svec[tk_k] = 1.0f;
            } else {
                const std::uint64_t vhdr = load_rotg4_hdr(v_cache + static_cast<std::size_t>(pos_k) * 136u, 136u);
                s_vhdr[tk_k] = vhdr;
                s_v_svec[tk_k] = unpack_rotg4_eff_svec(vhdr);
            }
        }

        float8_t s_acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t g = 0u; g < 8u; ++g) {
            const __half2 krg2 = __half2half2(make_rg_scale_f16(unpack_rotg4_rg(khdr, g), kmode));
            std::uint32_t msb_w = 0u;
            if constexpr (kKBits == 5u) {
                if (valid_k && !is_sink_k) {
                    msb_w = reinterpret_cast<const std::uint32_t*>(k_row + 128u)[g];
                }
            }
            #pragma unroll
            for (std::uint32_t sub_g = 0u; sub_g < 2u; ++sub_g) {
                const std::uint32_t ks = g * 2u + sub_g;
                const std::uint32_t k_off = ks * 16u + k_half * 8u;
                const std::uint32_t d_lane = ks * 2u + k_half;
                const half8_t af = *reinterpret_cast<const half8_t*>(&s_Q[lane_lo][k_off]);
                const std::uint32_t w4 = (valid_k && !is_sink_k)
                    ? reinterpret_cast<const std::uint32_t*>(k_row)[d_lane]
                    : 0u;
                std::uint32_t msb8 = 0u;
                if constexpr (kKBits == 5u) {
                    msb8 = (msb_w >> ((d_lane & 3u) * 8u)) & 0xFFu;
                }
                half8_t bf = decode_rotg4_word_to_half8<kKBits>(
                    w4, msb8, kmode, krg2, rot_f16_lut, g5_f16_lut);
                if (!valid_k) {
                    bf = half8_t{0, 0, 0, 0, 0, 0, 0, 0};
                } else if (is_sink_k) {
                    bf = __builtin_bit_cast(half8_t, *reinterpret_cast<const uint4*>(k_sink_ptr + k_off));
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, s_acc);
            }
        }

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qh = 8u * k_half + e;
            s_buf.s_S[qh][tk_k] = valid_k
                ? (s_acc[e] * (s_q_scale[qh] * k_svec))
                : -__int_as_float(0x7f800000);
        }
        __syncthreads();

        const float vs0 = (lane < valid_in_tile) ? s_v_svec[lane] : 0.0f;
        const float vs1 = (lane + 32u < valid_in_tile) ? s_v_svec[lane + 32u] : 0.0f;
        const float tile_vmax = wave32_max_dsa(fmaxf(vs0, vs1));
        const float inv_vmax = tile_vmax > 0.0f ? (1.0f / tile_vmax) : 0.0f;
        const float v_norm0 = vs0 * inv_vmax;
        const float v_norm1 = vs1 * inv_vmax;

        #pragma unroll
        for (std::uint32_t qh_off = 0u; qh_off < 4u; ++qh_off) {
            const std::uint32_t qh = wave * 4u + qh_off;
            const std::uint32_t tk0 = lane;
            const std::uint32_t tk1 = lane + 32u;
            const float v0 = (tk0 < valid_in_tile) ? s_buf.s_S[qh][tk0] : -__int_as_float(0x7f800000);
            const float v1 = (tk1 < valid_in_tile) ? s_buf.s_S[qh][tk1] : -__int_as_float(0x7f800000);
            const float tmax = wave32_max_dsa(fmaxf(v0, v1));
            const float prev_max = s_row_max[qh];
            const float new_max = fmaxf(prev_max, tmax);
            const float corr = isfinite(prev_max) ? (isfinite(new_max) ? expf(prev_max - new_max) : 1.0f) : 0.0f;
            const float p0 = (tk0 < valid_in_tile && isfinite(v0)) ? expf(v0 - new_max) : 0.0f;
            const float p1 = (tk1 < valid_in_tile && isfinite(v1)) ? expf(v1 - new_max) : 0.0f;
            s_P[qh][tk0] = static_cast<_Float16>(p0 * v_norm0);
            s_P[qh][tk1] = static_cast<_Float16>(p1 * v_norm1);
            const float tsum = wave32_sum_dsa(p0 + p1);
            if (lane == 0u) {
                s_row_sum[qh] = s_row_sum[qh] * corr + tsum;
                s_row_max[qh] = new_max;
                s_corr[qh] = corr;
            }
        }
        __syncthreads();

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const float c = s_corr[8u * k_half + e];
            O_acc[0][e] *= c;
            O_acc[1][e] *= c;
            O_acc[2][e] *= c;
            O_acc[3][e] *= c;
        }

        float8_t tile_acc[4];
        #pragma unroll
        for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
            tile_acc[dt] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        for (std::uint32_t half = 0u; half < 2u; ++half) {
            const std::uint32_t tk_base = half * 32u;
            if (tk_base >= valid_in_tile) break;
            const std::uint32_t tk = tk_base + tk_local;
            const bool valid_v = tk < valid_in_tile;
            const std::uint32_t pos_v = valid_v ? s_pslot[tk] : 0u;
            const std::uint32_t gpos_v = valid_v ? s_gpos[tk] : 0u;
            const bool is_sink_v = valid_v && sink_tokens > 0u && gpos_v < sink_tokens && v_sink != nullptr;
            const std::uint8_t* v_row = v_cache + static_cast<std::size_t>(pos_v) * 136u;
            const std::uint16_t* v_sink_ptr = is_sink_v
                ? (v_sink + (static_cast<std::size_t>(eff_slot) * sink_tokens + gpos_v) * 256u)
                : nullptr;
            const std::uint64_t vhdr = (valid_v && !is_sink_v) ? s_vhdr[tk] : 0ull;
            const std::uint32_t vmode = unpack_rotg4_mode(vhdr);

            #pragma unroll
            for (std::uint32_t g_off = 0u; g_off < 4u; ++g_off) {
                const std::uint32_t g = (wave & 1u) * 4u + g_off;
                const __half2 vrg2 = __half2half2(make_rg_scale_f16(unpack_rotg4_rg(vhdr, g), vmode));
                #pragma unroll
                for (std::uint32_t sub_g = 0u; sub_g < 2u; ++sub_g) {
                    const std::uint32_t d_blk = g_off * 2u + sub_g;
                    const std::uint32_t d0 = d_wave_base + d_blk * 16u + lane_d * 8u;
                    const std::uint32_t w4 = (valid_v && !is_sink_v)
                        ? reinterpret_cast<const std::uint32_t*>(v_row)[d0 >> 3u]
                        : 0u;
                    half8_t vh = decode_rotg4_word_to_half8<4u>(
                        w4, 0u, vmode, vrg2, rot_f16_lut, 0u);
                    if (!valid_v) {
                        vh = half8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    } else if (is_sink_v) {
                        vh = __builtin_bit_cast(half8_t, *reinterpret_cast<const uint4*>(v_sink_ptr + d0));
                    }
                    s_buf.s_VT[d0 + o0][tk_local] = lane_d ? vh[1] : vh[0];
                    s_buf.s_VT[d0 + o1][tk_local] = lane_d ? vh[0] : vh[1];
                    s_buf.s_VT[d0 + 2u + o0][tk_local] = lane_d ? vh[3] : vh[2];
                    s_buf.s_VT[d0 + 2u + o1][tk_local] = lane_d ? vh[2] : vh[3];
                    s_buf.s_VT[d0 + 4u + o0][tk_local] = lane_d ? vh[5] : vh[4];
                    s_buf.s_VT[d0 + 4u + o1][tk_local] = lane_d ? vh[4] : vh[5];
                    s_buf.s_VT[d0 + 6u + o0][tk_local] = lane_d ? vh[7] : vh[6];
                    s_buf.s_VT[d0 + 6u + o1][tk_local] = lane_d ? vh[6] : vh[7];
                }
            }
            __syncthreads();

            const std::uint32_t sub_steps = (valid_in_tile - tk_base > 16u) ? 2u : 1u;
            for (std::uint32_t sub = 0u; sub < sub_steps; ++sub) {
                const half8_t pf = *reinterpret_cast<const half8_t*>(
                    &s_P[lane_lo][tk_base + sub * 16u + k_half * 8u]);
                #pragma unroll
                for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
                    const std::uint32_t d_row = wave * 64u + dt * 16u + lane_lo;
                    const half8_t vf = *reinterpret_cast<const half8_t*>(
                        &s_buf.s_VT[d_row][sub * 16u + k_half * 8u]);
                    tile_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, tile_acc[dt]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                O_acc[dt][e] = fmaf(tile_vmax, tile_acc[dt][e], O_acc[dt][e]);
            }
        }
    }

    #pragma unroll
    for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
        const std::uint32_t d = wave * 64u + dt * 16u + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qh = 8u * k_half + e;
            const float rsum = s_row_sum[qh];
            const float inv_sum = rsum > 0.0f ? (1.0f / rsum) : 0.0f;
            s_buf.o_lds[qh][d] = (rsum > 0.0f) ? (O_acc[dt][e] * inv_sum) : 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (std::uint32_t qi = 0u; qi < 4u; ++qi) {
        const std::uint32_t qh = qi * 4u + wave;
        if (qh < heads) {
            float ov[8];
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                ov[j] = s_buf.o_lds[qh][lane * 8u + j];
            }
            wht32_warp(ov, lane);
            const std::size_t base_out = (out_row * heads + qh) * 256u + lane * 8u;
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                const float v = ov[j] * sign_of(lane * 8u + j, kSaltVO);
                if constexpr (kPartialLse) {
                    partial_o_f32[base_out + j] = v;
                } else {
                    output_bf16[base_out + j] = f32_to_bf16_dsa(v);
                }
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
    (void)q; (void)k_cache; (void)v_cache; (void)k_sink; (void)v_sink; (void)sink_tokens;
    (void)topk_indices; (void)topk_counts; (void)has_indexer;
    (void)output_bf16; (void)partial_o_f32; (void)partial_lse_f32;
    (void)base_pos; (void)topk_stride; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)step_desc; (void)batch_desc; (void)page_table; (void)max_local_pages; (void)slot_id;
#endif
}

template <std::uint32_t kKBits>
__global__ void __launch_bounds__(128) mistral5_sparse_mqa_rotg4_16q_splitk_kernel(
    const bf16_t* __restrict__ q,
    const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache,
    const std::uint16_t* __restrict__ k_sink,
    const std::uint16_t* __restrict__ v_sink,
    std::uint32_t sink_tokens,
    const std::int32_t* __restrict__ topk_indices,
    const std::uint32_t* __restrict__ topk_counts,
    std::uint32_t has_indexer,
    float* __restrict__ split_o_f32,
    float* __restrict__ split_lse_f32,
    std::uint32_t num_splits,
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
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t row = blockIdx.x;
    const std::uint32_t split_id = blockIdx.y;
    const std::uint32_t tid = threadIdx.x;
    const std::size_t split_slot = static_cast<std::size_t>(row) * num_splits + split_id;

    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    const std::uint32_t count = (eff_slot == 0xffffffffu || (step_desc && !batch_desc && q_pos >= step_desc->seq_len))
        ? 0u
        : (has_indexer != 0u
            ? min(topk_counts[row], topk_stride)
            : dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size));

    const std::uint32_t raw_per_split = (count + num_splits - 1u) / num_splits;
    const std::uint32_t per_split = (raw_per_split + 63u) & ~63u;
    const std::uint32_t key_start = split_id * per_split;
    const std::uint32_t key_end = (key_start < count)
        ? ((key_start + per_split < count) ? (key_start + per_split) : count)
        : key_start;

    if (key_start >= key_end) {
        if (tid < 16u) {
            split_lse_f32[split_slot * 16u + tid] = -__int_as_float(0x7f800000);
        }
        return;
    }

    __shared__ _Float16 s_Q[16][264];
    __shared__ _Float16 s_P[16][64];
    __shared__ union {
        float s_S[16][66];
        _Float16 s_VT[256][40];
    } s_buf;
    __shared__ std::uint32_t s_pslot[64];
    __shared__ std::uint32_t s_gpos[64];
    __shared__ std::uint64_t s_vhdr[64];
    __shared__ float s_v_svec[64];
    __shared__ float s_q_scale[16];
    __shared__ float s_row_max[16];
    __shared__ float s_row_sum[16];
    __shared__ float s_corr[16];

    const std::uint32_t wave = tid >> 5u;
    const std::uint32_t lane = tid & 31u;
    const std::uint32_t lane_lo = lane & 15u;
    const std::uint32_t k_half = lane >> 4u;

    const std::uint32_t rot_f16_lut = (lane < 16u)
        ? static_cast<std::uint32_t>(kG4F16[lane])
        : static_cast<std::uint32_t>(kM4OddF16[lane - 16u]);
    const std::uint32_t g5_f16_lut = (kKBits == 5u) ? static_cast<std::uint32_t>(kG5F16[lane]) : 0u;

    constexpr float kScale = 0.0625f;
    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 168u : 136u;
    const bf16_t* q_row = q + static_cast<std::size_t>(row) * 16u * 256u;

    #pragma unroll
    for (std::uint32_t qi = 0u; qi < 4u; ++qi) {
        const std::uint32_t qh = qi * 4u + wave;
        const bf16_t* qp = q_row + static_cast<std::size_t>(qh) * 256u + lane * 8u;
        float qx[8];
        #pragma unroll
        for (std::uint32_t j = 0u; j < 8u; ++j) {
            qx[j] = bf16_to_f32_dsa(qp[j]) * sign_of(lane * 8u + j, kSaltKQ);
        }
        wht32_warp(qx, lane);
        float amax = 0.0f;
        #pragma unroll
        for (std::uint32_t j = 0u; j < 8u; ++j) {
            amax = fmaxf(amax, fabsf(qx[j]));
        }
        amax = wave32_max_dsa(amax);
        const float inv = amax > 0.0f ? (1.0f / amax) : 0.0f;
        if (lane == 0u) s_q_scale[qh] = amax * kScale;
        #pragma unroll
        for (std::uint32_t j = 0u; j < 8u; ++j) {
            s_Q[qh][lane * 8u + j] = static_cast<_Float16>(qx[j] * inv);
        }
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

    const std::int32_t* idx_row = has_indexer != 0u
        ? (topk_indices + static_cast<std::size_t>(row) * topk_stride)
        : nullptr;

    const std::uint32_t lane_k = lane & 15u;
    const std::uint32_t lane_d = lane >> 4u;
    const std::uint32_t tk_local = (wave >> 1u) * 16u + lane_k;
    const std::uint32_t d_wave_base = (wave & 1u) * 128u;
    const std::uint32_t o0 = lane_d;
    const std::uint32_t o1 = lane_d ^ 1u;

    for (std::uint32_t tile_base = key_start; tile_base < key_end; tile_base += 64u) {
        const std::uint32_t valid_in_tile =
            (key_end - tile_base) < 64u ? (key_end - tile_base) : 64u;

        const std::uint32_t tk_k = wave * 16u + lane_lo;
        const bool valid_k = tk_k < valid_in_tile;
        const std::uint32_t lpos_k = valid_k
            ? (idx_row != nullptr
                ? static_cast<std::uint32_t>(idx_row[tile_base + tk_k])
                : (tile_base + tk_k))
            : 0u;
        const std::uint32_t gpos_k = valid_k
            ? dcp_global_pos_dev(lpos_k, dcp_rank, dcp_world, dcp_page_size)
            : 0u;
        const std::uint32_t pos_k = valid_k
            ? paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lpos_k, dcp_page_size)
            : 0u;
        const bool is_sink_k = valid_k && sink_tokens > 0u && gpos_k < sink_tokens && k_sink != nullptr;
        const std::uint8_t* k_row = k_cache + static_cast<std::size_t>(pos_k) * kKSlotBytes;
        const std::uint16_t* k_sink_ptr = is_sink_k
            ? (k_sink + (static_cast<std::size_t>(eff_slot) * sink_tokens + gpos_k) * 256u)
            : nullptr;

        std::uint64_t khdr = 0ull;
        std::uint32_t kmode = 0u;
        float k_svec = 0.0f;
        if (valid_k) {
            if (is_sink_k) {
                k_svec = 1.0f;
            } else {
                khdr = load_rotg4_hdr(k_row, kKSlotBytes);
                kmode = unpack_rotg4_mode(khdr);
                k_svec = unpack_rotg4_eff_svec(khdr);
            }
        }
        if (k_half == 0u) {
            s_pslot[tk_k] = pos_k;
            s_gpos[tk_k] = gpos_k;
            if (!valid_k) {
                s_vhdr[tk_k] = 0ull;
                s_v_svec[tk_k] = 0.0f;
            } else if (sink_tokens > 0u && gpos_k < sink_tokens && v_sink != nullptr) {
                s_vhdr[tk_k] = 0ull;
                s_v_svec[tk_k] = 1.0f;
            } else {
                const std::uint64_t vhdr = load_rotg4_hdr(v_cache + static_cast<std::size_t>(pos_k) * 136u, 136u);
                s_vhdr[tk_k] = vhdr;
                s_v_svec[tk_k] = unpack_rotg4_eff_svec(vhdr);
            }
        }

        float8_t s_acc = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (std::uint32_t g = 0u; g < 8u; ++g) {
            const __half2 krg2 = __half2half2(make_rg_scale_f16(unpack_rotg4_rg(khdr, g), kmode));
            std::uint32_t msb_w = 0u;
            if constexpr (kKBits == 5u) {
                if (valid_k && !is_sink_k) {
                    msb_w = reinterpret_cast<const std::uint32_t*>(k_row + 128u)[g];
                }
            }
            #pragma unroll
            for (std::uint32_t sub_g = 0u; sub_g < 2u; ++sub_g) {
                const std::uint32_t ks = g * 2u + sub_g;
                const std::uint32_t k_off = ks * 16u + k_half * 8u;
                const std::uint32_t d_lane = ks * 2u + k_half;
                const half8_t af = *reinterpret_cast<const half8_t*>(&s_Q[lane_lo][k_off]);
                const std::uint32_t w4 = (valid_k && !is_sink_k)
                    ? reinterpret_cast<const std::uint32_t*>(k_row)[d_lane]
                    : 0u;
                std::uint32_t msb8 = 0u;
                if constexpr (kKBits == 5u) {
                    msb8 = (msb_w >> ((d_lane & 3u) * 8u)) & 0xFFu;
                }
                half8_t bf = decode_rotg4_word_to_half8<kKBits>(
                    w4, msb8, kmode, krg2, rot_f16_lut, g5_f16_lut);
                if (!valid_k) {
                    bf = half8_t{0, 0, 0, 0, 0, 0, 0, 0};
                } else if (is_sink_k) {
                    bf = __builtin_bit_cast(half8_t, *reinterpret_cast<const uint4*>(k_sink_ptr + k_off));
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(af, bf, s_acc);
            }
        }

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qh = 8u * k_half + e;
            s_buf.s_S[qh][tk_k] = valid_k
                ? (s_acc[e] * (s_q_scale[qh] * k_svec))
                : -__int_as_float(0x7f800000);
        }
        __syncthreads();

        const float vs0 = (lane < valid_in_tile) ? s_v_svec[lane] : 0.0f;
        const float vs1 = (lane + 32u < valid_in_tile) ? s_v_svec[lane + 32u] : 0.0f;
        const float tile_vmax = wave32_max_dsa(fmaxf(vs0, vs1));
        const float inv_vmax = tile_vmax > 0.0f ? (1.0f / tile_vmax) : 0.0f;
        const float v_norm0 = vs0 * inv_vmax;
        const float v_norm1 = vs1 * inv_vmax;

        #pragma unroll
        for (std::uint32_t qh_off = 0u; qh_off < 4u; ++qh_off) {
            const std::uint32_t qh = wave * 4u + qh_off;
            const std::uint32_t tk0 = lane;
            const std::uint32_t tk1 = lane + 32u;
            const float v0 = (tk0 < valid_in_tile) ? s_buf.s_S[qh][tk0] : -__int_as_float(0x7f800000);
            const float v1 = (tk1 < valid_in_tile) ? s_buf.s_S[qh][tk1] : -__int_as_float(0x7f800000);
            const float tmax = wave32_max_dsa(fmaxf(v0, v1));
            const float prev_max = s_row_max[qh];
            const float new_max = fmaxf(prev_max, tmax);
            const float corr = isfinite(prev_max) ? (isfinite(new_max) ? expf(prev_max - new_max) : 1.0f) : 0.0f;
            const float p0 = (tk0 < valid_in_tile && isfinite(v0)) ? expf(v0 - new_max) : 0.0f;
            const float p1 = (tk1 < valid_in_tile && isfinite(v1)) ? expf(v1 - new_max) : 0.0f;
            s_P[qh][tk0] = static_cast<_Float16>(p0 * v_norm0);
            s_P[qh][tk1] = static_cast<_Float16>(p1 * v_norm1);
            const float tsum = wave32_sum_dsa(p0 + p1);
            if (lane == 0u) {
                s_row_sum[qh] = s_row_sum[qh] * corr + tsum;
                s_row_max[qh] = new_max;
                s_corr[qh] = corr;
            }
        }
        __syncthreads();

        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const float c = s_corr[8u * k_half + e];
            O_acc[0][e] *= c;
            O_acc[1][e] *= c;
            O_acc[2][e] *= c;
            O_acc[3][e] *= c;
        }

        float8_t tile_acc[4];
        #pragma unroll
        for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
            tile_acc[dt] = float8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        }

        for (std::uint32_t half = 0u; half < 2u; ++half) {
            const std::uint32_t tk_base = half * 32u;
            if (tk_base >= valid_in_tile) break;
            const std::uint32_t tk = tk_base + tk_local;
            const bool valid_v = tk < valid_in_tile;
            const std::uint32_t pos_v = valid_v ? s_pslot[tk] : 0u;
            const std::uint32_t gpos_v = valid_v ? s_gpos[tk] : 0u;
            const bool is_sink_v = valid_v && sink_tokens > 0u && gpos_v < sink_tokens && v_sink != nullptr;
            const std::uint8_t* v_row = v_cache + static_cast<std::size_t>(pos_v) * 136u;
            const std::uint16_t* v_sink_ptr = is_sink_v
                ? (v_sink + (static_cast<std::size_t>(eff_slot) * sink_tokens + gpos_v) * 256u)
                : nullptr;
            const std::uint64_t vhdr = (valid_v && !is_sink_v) ? s_vhdr[tk] : 0ull;
            const std::uint32_t vmode = unpack_rotg4_mode(vhdr);

            #pragma unroll
            for (std::uint32_t g_off = 0u; g_off < 4u; ++g_off) {
                const std::uint32_t g = (wave & 1u) * 4u + g_off;
                const __half2 vrg2 = __half2half2(make_rg_scale_f16(unpack_rotg4_rg(vhdr, g), vmode));
                #pragma unroll
                for (std::uint32_t sub_g = 0u; sub_g < 2u; ++sub_g) {
                    const std::uint32_t d_blk = g_off * 2u + sub_g;
                    const std::uint32_t d0 = d_wave_base + d_blk * 16u + lane_d * 8u;
                    const std::uint32_t w4 = (valid_v && !is_sink_v)
                        ? reinterpret_cast<const std::uint32_t*>(v_row)[d0 >> 3u]
                        : 0u;
                    half8_t vh = decode_rotg4_word_to_half8<4u>(
                        w4, 0u, vmode, vrg2, rot_f16_lut, 0u);
                    if (!valid_v) {
                        vh = half8_t{0, 0, 0, 0, 0, 0, 0, 0};
                    } else if (is_sink_v) {
                        vh = __builtin_bit_cast(half8_t, *reinterpret_cast<const uint4*>(v_sink_ptr + d0));
                    }
                    s_buf.s_VT[d0 + o0][tk_local] = lane_d ? vh[1] : vh[0];
                    s_buf.s_VT[d0 + o1][tk_local] = lane_d ? vh[0] : vh[1];
                    s_buf.s_VT[d0 + 2u + o0][tk_local] = lane_d ? vh[3] : vh[2];
                    s_buf.s_VT[d0 + 2u + o1][tk_local] = lane_d ? vh[2] : vh[3];
                    s_buf.s_VT[d0 + 4u + o0][tk_local] = lane_d ? vh[5] : vh[4];
                    s_buf.s_VT[d0 + 4u + o1][tk_local] = lane_d ? vh[4] : vh[5];
                    s_buf.s_VT[d0 + 6u + o0][tk_local] = lane_d ? vh[7] : vh[6];
                    s_buf.s_VT[d0 + 6u + o1][tk_local] = lane_d ? vh[6] : vh[7];
                }
            }
            __syncthreads();

            const std::uint32_t sub_steps = (valid_in_tile - tk_base > 16u) ? 2u : 1u;
            for (std::uint32_t sub = 0u; sub < sub_steps; ++sub) {
                const half8_t pf = *reinterpret_cast<const half8_t*>(
                    &s_P[lane_lo][tk_base + sub * 16u + k_half * 8u]);
                #pragma unroll
                for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
                    const std::uint32_t d_row = wave * 64u + dt * 16u + lane_lo;
                    const half8_t vf = *reinterpret_cast<const half8_t*>(
                        &s_buf.s_VT[d_row][sub * 16u + k_half * 8u]);
                    tile_acc[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(pf, vf, tile_acc[dt]);
                }
            }
            __syncthreads();
        }

        #pragma unroll
        for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
            #pragma unroll
            for (std::uint32_t e = 0u; e < 8u; ++e) {
                O_acc[dt][e] = fmaf(tile_vmax, tile_acc[dt][e], O_acc[dt][e]);
            }
        }
    }

    #pragma unroll
    for (std::uint32_t dt = 0u; dt < 4u; ++dt) {
        const std::uint32_t d = wave * 64u + dt * 16u + lane_lo;
        #pragma unroll
        for (std::uint32_t e = 0u; e < 8u; ++e) {
            const std::uint32_t qh = 8u * k_half + e;
            const float rsum = s_row_sum[qh];
            const float inv_sum = rsum > 0.0f ? (1.0f / rsum) : 0.0f;
            split_o_f32[(split_slot * 16u + qh) * 256u + d] = (rsum > 0.0f) ? (O_acc[dt][e] * inv_sum) : 0.0f;
        }
    }
    if (tid < 16u) {
        const float rsum = s_row_sum[tid];
        split_lse_f32[split_slot * 16u + tid] =
            (rsum > 0.0f) ? (s_row_max[tid] + logf(rsum)) : -__int_as_float(0x7f800000);
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)k_sink; (void)v_sink; (void)sink_tokens;
    (void)topk_indices; (void)topk_counts; (void)has_indexer;
    (void)split_o_f32; (void)split_lse_f32; (void)num_splits;
    (void)base_pos; (void)topk_stride; (void)dcp_rank; (void)dcp_world; (void)dcp_page_size;
    (void)step_desc; (void)batch_desc; (void)page_table; (void)max_local_pages; (void)slot_id;
#endif
}

template <bool kPartialLse>
__global__ void __launch_bounds__(256) mistral5_sparse_mqa_rotg4_splitk_merge_kernel(
    const float* __restrict__ split_o_f32,
    const float* __restrict__ split_lse_f32,
    bf16_t* __restrict__ output_bf16,
    float* __restrict__ partial_o_f32,
    float* __restrict__ partial_lse_f32,
    std::uint32_t num_splits) {
    using namespace shelf::kernel::detail::rotg4;
    __shared__ float s_lse[32];
    __shared__ float s_w[32];
    __shared__ float s_wht[256];
    __shared__ float s_global_lse;

    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = threadIdx.x;

    if (d < num_splits) {
        const std::size_t split_slot = static_cast<std::size_t>(row) * num_splits + d;
        s_lse[d] = split_lse_f32[split_slot * 16u + qh];
    }
    __syncthreads();

    if (d < 32u) {
        const float lse_s = (d < num_splits) ? s_lse[d] : -__int_as_float(0x7f800000);
        const float max_lse = wave32_max_dsa(lse_s);
        const float w = (d < num_splits && isfinite(lse_s) && isfinite(max_lse))
            ? expf(lse_s - max_lse)
            : 0.0f;
        const float sum_w = wave32_sum_dsa(w);
        if (d < num_splits) {
            s_w[d] = (sum_w > 0.0f) ? (w / sum_w) : 0.0f;
        }
        if (d == 0u) {
            s_global_lse = (sum_w > 0.0f && isfinite(max_lse))
                ? (max_lse + logf(sum_w))
                : -__int_as_float(0x7f800000);
        }
    }
    __syncthreads();

    float val = 0.0f;
    for (std::uint32_t s_idx = 0u; s_idx < num_splits; ++s_idx) {
        const float w = s_w[s_idx];
        if (w == 0.0f) continue;
        const std::size_t split_slot = static_cast<std::size_t>(row) * num_splits + s_idx;
        val = fmaf(w, split_o_f32[(split_slot * 16u + qh) * 256u + d], val);
    }

    #pragma unroll
    for (std::uint32_t h = 1u; h < 32u; h <<= 1u) {
        const float other = __shfl_xor(val, static_cast<int>(h), 32);
        val = ((d & h) != 0u) ? (other - val) : (val + other);
    }
    #pragma unroll
    for (std::uint32_t h = 32u; h < 256u; h <<= 1u) {
        s_wht[d] = val;
        __syncthreads();
        const float other = s_wht[d ^ h];
        __syncthreads();
        val = ((d & h) != 0u) ? (other - val) : (val + other);
    }
    val *= (kInvSqrt256 * sign_of(d, kSaltVO));

    const std::size_t out_idx = (static_cast<std::size_t>(row) * 16u + qh) * 256u + d;
    if constexpr (kPartialLse) {
        partial_o_f32[out_idx] = val;
        if (d == 0u) {
            partial_lse_f32[static_cast<std::size_t>(row) * 16u + qh] = s_global_lse;
        }
    } else {
        output_bf16[out_idx] = f32_to_bf16_dsa(val);
    }
}

template <std::uint32_t kKBits>
__global__ void __launch_bounds__(32) mistral5_sparse_mqa_rotg4_hd256_kernel(
    const bf16_t* __restrict__ q,
    const std::uint8_t* __restrict__ k_cache,
    const std::uint8_t* __restrict__ v_cache,
    const std::uint16_t* __restrict__ k_sink,
    const std::uint16_t* __restrict__ v_sink,
    std::uint32_t sink_tokens,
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
    std::uint32_t dcp_rank,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    const Mistral5StepDescriptor* __restrict__ step_desc,
    const Mistral5BatchDescriptor* __restrict__ batch_desc,
    const std::int32_t* __restrict__ page_table,
    std::uint32_t max_local_pages,
    std::uint32_t slot_id) {
    using namespace shelf::kernel::detail::rotg4;
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t qh = blockIdx.x;
    const std::uint32_t lane = threadIdx.x;
    const std::uint32_t kh = (qh * num_kv_heads) / num_q_heads;

    const bf16_t* q_ptr = q + (static_cast<std::size_t>(row) * num_q_heads + qh) * 256u + lane * 8u;
    constexpr float kScale = 0.0625f;
    float qv[8];
    #pragma unroll
    for (std::uint32_t j = 0u; j < 8u; ++j) {
        qv[j] = bf16_to_f32_dsa(q_ptr[j]) * kScale * sign_of(lane * 8u + j, kSaltKQ);
    }
    wht32_warp(qv, lane);

    float acc[8]{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float max_logit = -__int_as_float(0x7f800000);
    float sum_exp = 0.0f;

    const std::uint32_t bp = step_desc != nullptr ? step_desc->base_pos : base_pos;
    const std::uint32_t q_pos = batch_desc != nullptr ? batch_desc->row_pos[row] : (bp + row);
    const std::uint32_t eff_slot = batch_desc != nullptr ? batch_desc->row_slot[row] : slot_id;
    const std::uint32_t count = (eff_slot == 0xffffffffu || (step_desc && !batch_desc && q_pos >= step_desc->seq_len))
        ? 0u
        : (has_indexer != 0u
            ? min(topk_counts[row], topk_stride)
            : dcp_local_valid_len_dev(q_pos + 1u, dcp_rank, dcp_world, dcp_page_size));
    const std::int32_t* idx_row = has_indexer != 0u
        ? (topk_indices + static_cast<std::size_t>(row) * topk_stride)
        : nullptr;

    constexpr std::uint32_t kKSlotBytes = (kKBits == 5u) ? 168u : 136u;
    for (std::uint32_t m = 0u; m < count; ++m) {
        const std::uint32_t lpos = has_indexer != 0u ? static_cast<std::uint32_t>(idx_row[m]) : m;
        const std::uint32_t gpos = dcp_global_pos_dev(lpos, dcp_rank, dcp_world, dcp_page_size);
        const std::uint32_t pos = paged_phys_slot_dev(page_table, max_local_pages, eff_slot, lpos, dcp_page_size);
        float kv[8];
        float vv[8];
        if (sink_tokens > 0u && gpos < sink_tokens && k_sink != nullptr && v_sink != nullptr) {
            const std::size_t soff =
                ((static_cast<std::size_t>(eff_slot) * sink_tokens + gpos) * num_kv_heads + kh) * 256u + lane * 8u;
            #pragma unroll
            for (std::uint32_t j = 0u; j < 8u; ++j) {
                kv[j] = __half2float(__ushort_as_half(k_sink[soff + j]));
                vv[j] = __half2float(__ushort_as_half(v_sink[soff + j]));
            }
        } else {
            const std::size_t slot_idx = static_cast<std::size_t>(pos) * num_kv_heads + kh;
            decode_rotg4_rot8(k_cache + slot_idx * kKSlotBytes, kKBits, lane, kv);
            decode_rotg4_rot8(v_cache + slot_idx * 136u, 4u, lane, vv);
        }

        float dot = 0.0f;
        #pragma unroll
        for (std::uint32_t j = 0u; j < 8u; ++j) {
            dot = fmaf(qv[j], kv[j], dot);
        }
        const float logit = wave32_sum_dsa(dot);
        const float new_max = fmaxf(max_logit, logit);
        const float corr = isfinite(max_logit) ? expf(max_logit - new_max) : 0.0f;
        const float p = expf(logit - new_max);
        sum_exp = sum_exp * corr + p;
        #pragma unroll
        for (std::uint32_t j = 0u; j < 8u; ++j) {
            acc[j] = fmaf(p, vv[j], acc[j] * corr);
        }
        max_logit = new_max;
    }

    const float inv_sum = sum_exp > 0.0f ? (1.0f / sum_exp) : 0.0f;
    #pragma unroll
    for (std::uint32_t j = 0u; j < 8u; ++j) {
        acc[j] = (sum_exp > 0.0f) ? (acc[j] * inv_sum) : 0.0f;
    }
    wht32_warp(acc, lane);
    const std::size_t head_base = (static_cast<std::size_t>(row) * num_q_heads + qh) * 256u + lane * 8u;
    if (partial_o_f32 != nullptr && partial_lse_f32 != nullptr) {
        #pragma unroll
        for (std::uint32_t j = 0u; j < 8u; ++j) {
            partial_o_f32[head_base + j] = acc[j] * sign_of(lane * 8u + j, kSaltVO);
        }
        if (lane == 0u) {
            partial_lse_f32[static_cast<std::size_t>(row) * num_q_heads + qh] =
                (sum_exp > 0.0f) ? (max_logit + logf(sum_exp)) : -__int_as_float(0x7f800000);
        }
    } else {
        #pragma unroll
        for (std::uint32_t j = 0u; j < 8u; ++j) {
            output[head_base + j] = f32_to_bf16_dsa(acc[j] * sign_of(lane * 8u + j, kSaltVO));
        }
    }
}

SHELF_M5_KERNEL_NS_END

hipError_t launch_kv_write_rotg4(
    const bf16_t* k,
    const bf16_t* v,
    std::uint8_t* k_cache,
    std::uint8_t* v_cache,
    std::uint16_t* k_sink,
    std::uint16_t* v_sink,
    kernel::RotG4KVCacheFormat format,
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
    if (!kernel::rotg4_format_valid(format) || !k || !v || !k_cache || !v_cache ||
        (format.sink_tokens && (!k_sink || !v_sink)) || !dcp_page_size || dcp_rank >= dcp_world ||
        (page_table && !max_local_pages) || (!batch_desc && !step_desc && base_pos > UINT32_MAX - rows)) {
        return hipErrorInvalidValue;
    }
    const dim3 grid(rows, num_kv_heads, 1u);
    if (format.k_bits == 5u) {
        SHELF_M5_LAUNCH(
            (mistral5_kv_write_rotg4_kernel<5u>), grid, dim3(64u), 0u, stream,
            k, v, k_cache, v_cache, k_sink, v_sink, static_cast<std::uint32_t>(format.sink_tokens),
            base_pos, num_kv_heads, dcp_rank, dcp_world, dcp_page_size,
            step_desc, batch_desc, page_table, max_local_pages, slot_id);
    } else {
        SHELF_M5_LAUNCH(
            (mistral5_kv_write_rotg4_kernel<4u>), grid, dim3(64u), 0u, stream,
            k, v, k_cache, v_cache, k_sink, v_sink, static_cast<std::uint32_t>(format.sink_tokens),
            base_pos, num_kv_heads, dcp_rank, dcp_world, dcp_page_size,
            step_desc, batch_desc, page_table, max_local_pages, slot_id);
    }
    return hipGetLastError();
}

hipError_t launch_sparse_mqa_attention_rotg4(
    const bf16_t* q,
    const std::uint8_t* k_cache,
    const std::uint8_t* v_cache,
    const std::uint16_t* k_sink,
    const std::uint16_t* v_sink,
    kernel::RotG4KVCacheFormat format,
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
    std::uint32_t slot_id,
    float* splitk_o,
    float* splitk_lse,
    std::uint32_t splitk_max_slots,
    int force_splitk_mode) {
    if (rows == 0u || num_q_heads == 0u) return hipSuccess;
    if (head_dim != 256u || !kernel::rotg4_format_valid(format) || !q || !k_cache || !v_cache ||
        (format.sink_tokens && (!k_sink || !v_sink)) || !num_kv_heads || !dcp_page_size ||
        dcp_rank >= dcp_world || (page_table && !max_local_pages) ||
        (has_indexer && (!topk_indices || !topk_counts || !topk_stride)) ||
        (!batch_desc && !step_desc && base_pos > UINT32_MAX - rows) ||
        (!partial_o_f32 != !partial_lse_f32) || (!output && !partial_o_f32)) {
        return hipErrorInvalidValue;
    }
    const std::uint32_t sink_tokens = static_cast<std::uint32_t>(format.sink_tokens);

    if (split_replicated) {
        if (num_q_heads != 8u || num_kv_heads != 1u || dcp_world != 1u ||
            !dcp_page_size || !partial_o_f32 || !partial_lse_f32 || !output ||
            (has_indexer && (!topk_indices || !topk_counts || !topk_stride || topk_stride > 2048u))) {
            return hipErrorInvalidValue;
        }
        if (format.k_bits == 5u) {
            SHELF_M5_LAUNCH(
                (mistral5_sparse_mqa_rotg4_16q_kernel<5u, true, true>),
                dim3(rows, 2u), dim3(128u), 0u, stream,
                q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
                topk_indices, topk_counts, has_indexer ? 1u : 0u,
                nullptr, partial_o_f32, partial_lse_f32,
                base_pos, topk_stride, 0u, 1u, dcp_page_size, step_desc,
                batch_desc, page_table, max_local_pages, slot_id);
        } else {
            SHELF_M5_LAUNCH(
                (mistral5_sparse_mqa_rotg4_16q_kernel<4u, true, true>),
                dim3(rows, 2u), dim3(128u), 0u, stream,
                q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
                topk_indices, topk_counts, has_indexer ? 1u : 0u,
                nullptr, partial_o_f32, partial_lse_f32,
                base_pos, topk_stride, 0u, 1u, dcp_page_size, step_desc,
                batch_desc, page_table, max_local_pages, slot_id);
        }
        if (const auto err = hipGetLastError(); err != hipSuccess) return err;
        return launch_tp2_local_merge(partial_o_f32, partial_lse_f32, output, rows, stream);
    }

    const bool is_partial = (partial_o_f32 != nullptr && partial_lse_f32 != nullptr);
    if (num_q_heads == 16u && num_kv_heads == 1u) {
        const std::uint32_t num_splits = (splitk_o != nullptr && splitk_lse != nullptr && splitk_max_slots > 0u)
            ? select_mqa_splitk_count(rows, splitk_max_slots)
            : 0u;
        const bool use_desc = (step_desc != nullptr || batch_desc != nullptr);
        const std::uint32_t eager_max_keys = has_indexer
            ? topk_stride
            : dcp_local_valid_len(base_pos + rows, dcp_rank, dcp_world, dcp_page_size);
        const bool use_splitk =
            (num_splits >= 2u) &&
            ((force_splitk_mode > 0) ||
             (force_splitk_mode < 0 && env_flag_default_on("SHELF_MISTRAL5_SPLITK_MQA") &&
              (use_desc || eager_max_keys >= 256u)));

        if (use_splitk) {
            if (format.k_bits == 5u) {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_rotg4_16q_splitk_kernel<5u>),
                    dim3(rows, num_splits, 1u), dim3(128u), 0u, stream,
                    q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
                    topk_indices, topk_counts, has_indexer ? 1u : 0u,
                    splitk_o, splitk_lse, num_splits,
                    base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size,
                    step_desc, batch_desc, page_table, max_local_pages, slot_id);
            } else {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_rotg4_16q_splitk_kernel<4u>),
                    dim3(rows, num_splits, 1u), dim3(128u), 0u, stream,
                    q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
                    topk_indices, topk_counts, has_indexer ? 1u : 0u,
                    splitk_o, splitk_lse, num_splits,
                    base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size,
                    step_desc, batch_desc, page_table, max_local_pages, slot_id);
            }
            hipError_t err = hipGetLastError();
            if (err != hipSuccess) return err;

            if (is_partial) {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_rotg4_splitk_merge_kernel<true>),
                    dim3(16u, rows, 1u), dim3(256u), 0u, stream,
                    splitk_o, splitk_lse, output, partial_o_f32, partial_lse_f32, num_splits);
            } else {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_rotg4_splitk_merge_kernel<false>),
                    dim3(16u, rows, 1u), dim3(256u), 0u, stream,
                    splitk_o, splitk_lse, output, partial_o_f32, partial_lse_f32, num_splits);
            }
            return hipGetLastError();
        }

        if (format.k_bits == 5u) {
            if (is_partial) {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_rotg4_16q_kernel<5u, true, false>),
                    dim3(rows), dim3(128u), 0u, stream,
                    q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
                    topk_indices, topk_counts, has_indexer ? 1u : 0u,
                    output, partial_o_f32, partial_lse_f32,
                    base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size, step_desc,
                    batch_desc, page_table, max_local_pages, slot_id);
            } else {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_rotg4_16q_kernel<5u, false, false>),
                    dim3(rows), dim3(128u), 0u, stream,
                    q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
                    topk_indices, topk_counts, has_indexer ? 1u : 0u,
                    output, partial_o_f32, partial_lse_f32,
                    base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size, step_desc,
                    batch_desc, page_table, max_local_pages, slot_id);
            }
        } else {
            if (is_partial) {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_rotg4_16q_kernel<4u, true, false>),
                    dim3(rows), dim3(128u), 0u, stream,
                    q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
                    topk_indices, topk_counts, has_indexer ? 1u : 0u,
                    output, partial_o_f32, partial_lse_f32,
                    base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size, step_desc,
                    batch_desc, page_table, max_local_pages, slot_id);
            } else {
                SHELF_M5_LAUNCH(
                    (mistral5_sparse_mqa_rotg4_16q_kernel<4u, false, false>),
                    dim3(rows), dim3(128u), 0u, stream,
                    q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
                    topk_indices, topk_counts, has_indexer ? 1u : 0u,
                    output, partial_o_f32, partial_lse_f32,
                    base_pos, topk_stride, dcp_rank, dcp_world, dcp_page_size, step_desc,
                    batch_desc, page_table, max_local_pages, slot_id);
            }
        }
        return hipGetLastError();
    }

    const dim3 grid(num_q_heads, rows, 1u);
    if (format.k_bits == 5u) {
        SHELF_M5_LAUNCH(
            (mistral5_sparse_mqa_rotg4_hd256_kernel<5u>), grid, dim3(32u), 0u, stream,
            q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
            topk_indices, topk_counts, has_indexer ? 1u : 0u, output,
            is_partial ? partial_o_f32 : nullptr,
            is_partial ? partial_lse_f32 : nullptr,
            base_pos, topk_stride, num_q_heads, num_kv_heads,
            dcp_rank, dcp_world, dcp_page_size, step_desc,
            batch_desc, page_table, max_local_pages, slot_id);
    } else {
        SHELF_M5_LAUNCH(
            (mistral5_sparse_mqa_rotg4_hd256_kernel<4u>), grid, dim3(32u), 0u, stream,
            q, k_cache, v_cache, k_sink, v_sink, sink_tokens,
            topk_indices, topk_counts, has_indexer ? 1u : 0u, output,
            is_partial ? partial_o_f32 : nullptr,
            is_partial ? partial_lse_f32 : nullptr,
            base_pos, topk_stride, num_q_heads, num_kv_heads,
            dcp_rank, dcp_world, dcp_page_size, step_desc,
            batch_desc, page_table, max_local_pages, slot_id);
    }
    return hipGetLastError();
}

}
