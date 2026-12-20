#include <shelf/kernels/optimized/kv_append.h>
#include <shelf/kernels/kv_types.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp8.h>

#include <cstdint>
#include <cstddef>
#include <cmath>
#include <cfloat>

namespace shelf::kernel {

namespace {
namespace op_kv_append_bf16 {

using bf16 = __hip_bfloat16;

__device__ __forceinline__ void kv_append_bf16_body(const KvAppendCommonArgs& a,
                                                   bf16* k_pool, bf16* v_pool) {
    const uint32_t head_dim = a.head_dim;
    const uint32_t row = blockIdx.x / a.kv_heads;
    const uint32_t head = blockIdx.x % a.kv_heads;

    __shared__ uint64_t token_base_shared;
    __shared__ uint32_t valid_shared;

    if (threadIdx.x == 0u) {
        uint64_t token_base = 0;
        uint32_t valid = 1u;
        const uint32_t slot = a.row_sequence_slots[row];
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint32_t pos = a.row_positions[row];
            const uint32_t logical_block = pos / a.page_tokens;
            const uint32_t offset = pos % a.page_tokens;
            if (logical_block >= a.block_table_stride) {
                valid = 0u;
            } else {
                const uint32_t page = a.block_tables[static_cast<size_t>(slot) * a.block_table_stride + logical_block];
                if (page >= a.num_pages) {
                    valid = 0u;
                } else {
                    token_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer
                               + static_cast<uint64_t>(page) * a.elems_per_page
                               + static_cast<uint64_t>(offset) * a.elems_per_token;
                }
            }
        }
        token_base_shared = token_base;
        valid_shared = valid;
    }
    __syncthreads();
    if (valid_shared == 0u) return;

    const uint64_t dst_base = token_base_shared + static_cast<uint64_t>(head) * head_dim;
    const bf16* k_src = reinterpret_cast<const bf16*>(a.k_input) + static_cast<size_t>(row) * a.k_row_stride + static_cast<size_t>(head) * head_dim;
    const bf16* v_src = reinterpret_cast<const bf16*>(a.v_input) + static_cast<size_t>(row) * a.v_row_stride + static_cast<size_t>(head) * head_dim;
    bf16* k_dst = k_pool + dst_base;
    bf16* v_dst = v_pool + dst_base;

    const uint32_t full = head_dim >> 2;
    const uint32_t rem = head_dim & 3u;
    const bool aligned8 =
        (reinterpret_cast<uintptr_t>(k_src) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(k_dst) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(v_src) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(v_dst) & 7u) == 0u;

    if (static_cast<uint32_t>(threadIdx.x) < full) {
        const uint32_t i = static_cast<uint32_t>(threadIdx.x) << 2;
        if (aligned8) {
            const uint64_t kb = *reinterpret_cast<const uint64_t*>(k_src + i);
            const uint64_t vb = *reinterpret_cast<const uint64_t*>(v_src + i);
            *reinterpret_cast<uint64_t*>(k_dst + i) = kb;
            *reinterpret_cast<uint64_t*>(v_dst + i) = vb;
        } else {
            k_dst[i] = k_src[i]; k_dst[i + 1] = k_src[i + 1];
            k_dst[i + 2] = k_src[i + 2]; k_dst[i + 3] = k_src[i + 3];
            v_dst[i] = v_src[i]; v_dst[i + 1] = v_src[i + 1];
            v_dst[i + 2] = v_src[i + 2]; v_dst[i + 3] = v_src[i + 3];
        }
    } else if (static_cast<uint32_t>(threadIdx.x) == full && rem != 0u) {
        const uint32_t i = full << 2;
        for (uint32_t j = 0; j < rem; ++j) {
            k_dst[i + j] = k_src[i + j];
            v_dst[i + j] = v_src[i + j];
        }
    }
}

}  // namespace op_kv_append_bf16
}  // namespace

extern "C" __global__ __launch_bounds__(256)
void shelf_kv_append_bf16(::shelf::kernel::KvAppendBf16Args args) {
    op_kv_append_bf16::kv_append_bf16_body(
        args.common, reinterpret_cast<op_kv_append_bf16::bf16*>(args.k_pool),
        reinterpret_cast<op_kv_append_bf16::bf16*>(args.v_pool));
}

hipError_t launch_kv_append_bf16(const KvAppendCommonArgs& common, bf16_t* k_pool, bf16_t* v_pool, hipStream_t stream) {
    if (common.rows == 0u || common.head_dim == 0u || common.kv_heads == 0u)
        return hipErrorInvalidValue;
    if (common.page_tokens == 0u || common.block_table_stride == 0u || common.num_pages == 0u)
        return hipErrorInvalidValue;
    if (common.k_input == nullptr || common.v_input == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr)
        return hipErrorInvalidValue;
    const uint64_t grid_x = static_cast<uint64_t>(common.rows) * common.kv_heads;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const uint32_t chunks = (common.head_dim + 3u) / 4u;
    const uint32_t block = chunks <= 32u ? 32u : chunks <= 64u ? 64u : chunks <= 128u ? 128u : 256u;
    KvAppendBf16Args args{};
    args.common = common;
    args.k_pool = k_pool;
    args.v_pool = v_pool;
    shelf_kv_append_bf16<<<dim3(static_cast<uint32_t>(grid_x)), block,
                                        0, stream>>>(args);
    return hipGetLastError();
}

namespace {
namespace op_kv_append_fp8 {

using bf16 = __hip_bfloat16;
using fp8 = ::shelf::kernel::fp8e4m3_storage_t;

constexpr float kFp8E4M3Max = 448.0f;

__device__ __forceinline__ float wave_reduce_max(float x) {
    x = fmaxf(x, __shfl_down(x, 16, 32));
    x = fmaxf(x, __shfl_down(x, 8, 32));
    x = fmaxf(x, __shfl_down(x, 4, 32));
    x = fmaxf(x, __shfl_down(x, 2, 32));
    x = fmaxf(x, __shfl_down(x, 1, 32));
    return x;
}

__device__ __forceinline__ float wave_reduce_max_xor(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    x = fmaxf(x, __shfl_xor(x, 1, 32));
    return x;
}

__device__ __forceinline__ fp8 cvt_fp8(float v) {
    return __hip_cvt_float_to_fp8(v, __HIP_SATFINITE, __HIP_E4M3);
}

__device__ __forceinline__ uint32_t cvt_fp8x4_packed(float x0, float x1, float x2, float x3) {
#if defined(__gfx1200__) || defined(__gfx1201__)
    auto sat = [](float x) -> float {
        const uint32_t bits = __float_as_uint(x);
        const bool is_nan = (bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u;
        return is_nan ? x : __builtin_amdgcn_fmed3f(x, kFp8E4M3Max, -kFp8E4M3Max);
    };
    uint32_t packed = __builtin_amdgcn_cvt_pk_fp8_f32(sat(x0), sat(x1), 0u, false);
    packed = __builtin_amdgcn_cvt_pk_fp8_f32(sat(x2), sat(x3), packed, true);
    return packed;
#else
    return static_cast<uint32_t>(cvt_fp8(x0)) |
           (static_cast<uint32_t>(cvt_fp8(x1)) << 8u) |
           (static_cast<uint32_t>(cvt_fp8(x2)) << 16u) |
           (static_cast<uint32_t>(cvt_fp8(x3)) << 24u);
#endif
}

__global__ __launch_bounds__(32)
void impl_d128(const KvAppendCommonArgs a, fp8* __restrict__ k_pool, fp8* __restrict__ v_pool,
               float* __restrict__ k_scale_pool, float* __restrict__ v_scale_pool) {
    const uint32_t row = blockIdx.x / a.kv_heads;
    const uint32_t head = blockIdx.x % a.kv_heads;
    const uint32_t lane = threadIdx.x;

    uint32_t valid = 0u;
    uint32_t base_lo = 0u, base_hi = 0u;
    uint32_t si_lo = 0u, si_hi = 0u;
    if (lane == 0u) {
        const uint32_t slot = a.row_sequence_slots[row];
        if (slot < a.max_sequences) {
            const uint32_t pos = a.row_positions[row];
            const uint32_t logical_block = pos / a.page_tokens;
            const uint32_t off = pos % a.page_tokens;
            if (logical_block < a.block_table_stride) {
                const uint32_t pg = a.block_tables[static_cast<size_t>(slot) * a.block_table_stride + logical_block];
                if (pg < a.num_pages) {
                    valid = 1u;
                    const uint64_t dst_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer
                                            + static_cast<uint64_t>(pg) * a.elems_per_page
                                            + static_cast<uint64_t>(off) * a.elems_per_token
                                            + static_cast<uint64_t>(head) * 128u;
                    const uint64_t si = ((static_cast<uint64_t>(a.layer) * a.num_pages + pg) * a.page_tokens + off) * a.kv_heads + head;
                    base_lo = static_cast<uint32_t>(dst_base);
                    base_hi = static_cast<uint32_t>(dst_base >> 32u);
                    si_lo = static_cast<uint32_t>(si);
                    si_hi = static_cast<uint32_t>(si >> 32u);
                }
            }
        }
    }
    valid = __shfl(valid, 0, 32);
    if (valid == 0u) return;
    const uint64_t dst_base = static_cast<uint64_t>(__shfl(base_lo, 0, 32)) |
                              (static_cast<uint64_t>(__shfl(base_hi, 0, 32)) << 32u);
    const uint64_t si = static_cast<uint64_t>(__shfl(si_lo, 0, 32)) |
                        (static_cast<uint64_t>(__shfl(si_hi, 0, 32)) << 32u);

    const uint32_t col = lane << 2u;
    const bf16* k_src = reinterpret_cast<const bf16*>(a.k_input) + static_cast<size_t>(row) * a.k_row_stride + static_cast<size_t>(head) * 128u + col;
    const bf16* v_src = reinterpret_cast<const bf16*>(a.v_input) + static_cast<size_t>(row) * a.v_row_stride + static_cast<size_t>(head) * 128u + col;
    float kf0, kf1, kf2, kf3;
    float vf0, vf1, vf2, vf3;
    if ((reinterpret_cast<uintptr_t>(k_src) & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(v_src) & 7u) == 0u) {
        const uint2 kr = *reinterpret_cast<const uint2*>(k_src);
        const uint2 vr = *reinterpret_cast<const uint2*>(v_src);
        kf0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(kr.x & 0xFFFFu)));
        kf1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(kr.x >> 16u)));
        kf2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(kr.y & 0xFFFFu)));
        kf3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(kr.y >> 16u)));
        vf0 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(vr.x & 0xFFFFu)));
        vf1 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(vr.x >> 16u)));
        vf2 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(vr.y & 0xFFFFu)));
        vf3 = __bfloat162float(__ushort_as_bfloat16(static_cast<uint16_t>(vr.y >> 16u)));
    } else {
        kf0 = __bfloat162float(k_src[0]); kf1 = __bfloat162float(k_src[1]);
        kf2 = __bfloat162float(k_src[2]); kf3 = __bfloat162float(k_src[3]);
        vf0 = __bfloat162float(v_src[0]); vf1 = __bfloat162float(v_src[1]);
        vf2 = __bfloat162float(v_src[2]); vf3 = __bfloat162float(v_src[3]);
    }

    const float kpeak = wave_reduce_max_xor(fmaxf(fmaxf(fabsf(kf0), fabsf(kf1)), fmaxf(fabsf(kf2), fabsf(kf3))));
    const float vpeak = wave_reduce_max_xor(fmaxf(fmaxf(fabsf(vf0), fabsf(vf1)), fmaxf(fabsf(vf2), fabsf(vf3))));
    float k_scale = kpeak / kFp8E4M3Max;
    float v_scale = vpeak / kFp8E4M3Max;
    if (k_scale == 0.0f) k_scale = 1.0f;
    if (v_scale == 0.0f) v_scale = 1.0f;

    if (lane == 0u) {
        k_scale_pool[si] = k_scale;
        v_scale_pool[si] = v_scale;
    }

    const uint32_t kp = cvt_fp8x4_packed(kf0 / k_scale, kf1 / k_scale, kf2 / k_scale, kf3 / k_scale);
    const uint32_t vp = cvt_fp8x4_packed(vf0 / v_scale, vf1 / v_scale, vf2 / v_scale, vf3 / v_scale);
    fp8* k_dst = k_pool + dst_base + col;
    fp8* v_dst = v_pool + dst_base + col;
    if ((reinterpret_cast<uintptr_t>(k_dst) & 3u) == 0u &&
        (reinterpret_cast<uintptr_t>(v_dst) & 3u) == 0u) {
        *reinterpret_cast<uint32_t*>(k_dst) = kp;
        *reinterpret_cast<uint32_t*>(v_dst) = vp;
    } else {
        k_dst[0] = static_cast<fp8>(kp & 0xFFu);
        k_dst[1] = static_cast<fp8>((kp >> 8u) & 0xFFu);
        k_dst[2] = static_cast<fp8>((kp >> 16u) & 0xFFu);
        k_dst[3] = static_cast<fp8>(kp >> 24u);
        v_dst[0] = static_cast<fp8>(vp & 0xFFu);
        v_dst[1] = static_cast<fp8>((vp >> 8u) & 0xFFu);
        v_dst[2] = static_cast<fp8>((vp >> 16u) & 0xFFu);
        v_dst[3] = static_cast<fp8>(vp >> 24u);
    }
}

__global__ __launch_bounds__(256)
void impl(const KvAppendCommonArgs a, fp8* k_pool, fp8* v_pool, float* k_scale_pool, float* v_scale_pool) {
    const uint32_t head_dim = a.head_dim;
    const uint32_t row = blockIdx.x / a.kv_heads;
    const uint32_t head = blockIdx.x % a.kv_heads;

    __shared__ uint64_t token_base_shared;
    __shared__ uint32_t page_shared;
    __shared__ uint32_t offset_shared;
    __shared__ uint32_t valid_shared;
    __shared__ float k_wave_max[8];
    __shared__ float v_wave_max[8];
    __shared__ float k_scale_shared;
    __shared__ float v_scale_shared;

    if (threadIdx.x == 0u) {
        uint64_t token_base = 0;
        uint32_t page = 0, offset = 0, valid = 1u;
        const uint32_t slot = a.row_sequence_slots[row];
        if (slot >= a.max_sequences) {
            valid = 0u;
        } else {
            const uint32_t pos = a.row_positions[row];
            const uint32_t logical_block = pos / a.page_tokens;
            const uint32_t off = pos % a.page_tokens;
            if (logical_block >= a.block_table_stride) {
                valid = 0u;
            } else {
                const uint32_t pg = a.block_tables[static_cast<size_t>(slot) * a.block_table_stride + logical_block];
                if (pg >= a.num_pages) {
                    valid = 0u;
                } else {
                    page = pg;
                    offset = off;
                    token_base = static_cast<uint64_t>(a.layer) * a.elems_per_layer
                               + static_cast<uint64_t>(page) * a.elems_per_page
                               + static_cast<uint64_t>(offset) * a.elems_per_token;
                }
            }
        }
        token_base_shared = token_base;
        page_shared = page;
        offset_shared = offset;
        valid_shared = valid;
    }
    __syncthreads();
    if (valid_shared == 0u) return;

    const uint64_t dst_base = token_base_shared + static_cast<uint64_t>(head) * head_dim;
    const bf16* k_src = reinterpret_cast<const bf16*>(a.k_input) + static_cast<size_t>(row) * a.k_row_stride + static_cast<size_t>(head) * head_dim;
    const bf16* v_src = reinterpret_cast<const bf16*>(a.v_input) + static_cast<size_t>(row) * a.v_row_stride + static_cast<size_t>(head) * head_dim;
    fp8* k_dst = k_pool + dst_base;
    fp8* v_dst = v_pool + dst_base;

    float k_max = 0.0f;
    float v_max = 0.0f;
    const uint32_t step = static_cast<uint32_t>(blockDim.x) << 2;
    for (uint32_t base = static_cast<uint32_t>(threadIdx.x) << 2; base < head_dim; base += step) {
        const uint32_t n = base + 4u <= head_dim ? 4u : (head_dim - base);
        for (uint32_t j = 0; j < n; ++j) {
            const float kf = __bfloat162float(k_src[base + j]);
            const float vf = __bfloat162float(v_src[base + j]);
            k_max = fmaxf(k_max, fabsf(kf));
            v_max = fmaxf(v_max, fabsf(vf));
        }
    }
    const uint32_t num_waves = static_cast<uint32_t>(blockDim.x) >> 5;
    const uint32_t wave_id = static_cast<uint32_t>(threadIdx.x) >> 5;
    k_max = wave_reduce_max(k_max);
    v_max = wave_reduce_max(v_max);
    if ((static_cast<uint32_t>(threadIdx.x) & 31u) == 0u) {
        k_wave_max[wave_id] = k_max;
        v_wave_max[wave_id] = v_max;
    }
    __syncthreads();
    if (wave_id == 0u) {
        const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
        float kf = (tid < num_waves) ? k_wave_max[tid] : 0.0f;
        float vf = (tid < num_waves) ? v_wave_max[tid] : 0.0f;
        kf = wave_reduce_max(kf);
        vf = wave_reduce_max(vf);
        if (threadIdx.x == 0u) {
            k_scale_shared = (kf == 0.0f) ? 1.0f : kf / kFp8E4M3Max;
            v_scale_shared = (vf == 0.0f) ? 1.0f : vf / kFp8E4M3Max;
        }
    }
    __syncthreads();
    const float k_scale = k_scale_shared;
    const float v_scale = v_scale_shared;

    if (threadIdx.x == 0u) {
        const size_t si = ((static_cast<size_t>(a.layer) * a.num_pages + page_shared) * a.page_tokens + offset_shared) * a.kv_heads + head;
        k_scale_pool[si] = k_scale;
        v_scale_pool[si] = v_scale;
    }

    for (uint32_t base = static_cast<uint32_t>(threadIdx.x) << 2; base < head_dim; base += step) {
        const uint32_t n = base + 4u <= head_dim ? 4u : (head_dim - base);
        fp8 kb[4];
        fp8 vb[4];
        for (uint32_t j = 0; j < n; ++j) {
            kb[j] = cvt_fp8(__bfloat162float(k_src[base + j]) / k_scale);
            vb[j] = cvt_fp8(__bfloat162float(v_src[base + j]) / v_scale);
        }
        if (n == 4u &&
            (reinterpret_cast<uintptr_t>(k_dst + base) & 3u) == 0u &&
            (reinterpret_cast<uintptr_t>(v_dst + base) & 3u) == 0u) {
            const uint32_t kp = static_cast<uint32_t>(kb[0])
                | (static_cast<uint32_t>(kb[1]) << 8)
                | (static_cast<uint32_t>(kb[2]) << 16)
                | (static_cast<uint32_t>(kb[3]) << 24);
            const uint32_t vp = static_cast<uint32_t>(vb[0])
                | (static_cast<uint32_t>(vb[1]) << 8)
                | (static_cast<uint32_t>(vb[2]) << 16)
                | (static_cast<uint32_t>(vb[3]) << 24);
            *reinterpret_cast<uint32_t*>(k_dst + base) = kp;
            *reinterpret_cast<uint32_t*>(v_dst + base) = vp;
        } else {
            for (uint32_t j = 0; j < n; ++j) {
                k_dst[base + j] = kb[j];
                v_dst[base + j] = vb[j];
            }
        }
    }
}

}  // namespace op_kv_append_fp8


}  // namespace

hipError_t launch_kv_append_fp8_e4m3(const KvAppendCommonArgs& common,
    ::shelf::kernel::fp8e4m3_storage_t* k_pool, ::shelf::kernel::fp8e4m3_storage_t* v_pool,
    float* k_scale_pool, float* v_scale_pool, hipStream_t stream) {
    if (common.rows == 0u || common.head_dim == 0u || common.kv_heads == 0u)
        return hipErrorInvalidValue;
    if (common.page_tokens == 0u || common.block_table_stride == 0u || common.num_pages == 0u)
        return hipErrorInvalidValue;
    if (common.k_input == nullptr || common.v_input == nullptr ||
        common.row_sequence_slots == nullptr || common.row_positions == nullptr ||
        common.block_tables == nullptr || k_pool == nullptr || v_pool == nullptr ||
        k_scale_pool == nullptr || v_scale_pool == nullptr)
        return hipErrorInvalidValue;
    const uint64_t grid_x = static_cast<uint64_t>(common.rows) * common.kv_heads;
    if (grid_x == 0u) return hipErrorInvalidValue;
    const KvAppendCommonArgs a = common;
    if (common.head_dim == 128u) {
        op_kv_append_fp8::impl_d128<<<dim3(static_cast<uint32_t>(grid_x)), 32u, 0, stream>>>(
            a, reinterpret_cast<op_kv_append_fp8::fp8*>(k_pool),
            reinterpret_cast<op_kv_append_fp8::fp8*>(v_pool), k_scale_pool, v_scale_pool);
        return hipGetLastError();
    }
    const uint32_t block = common.head_dim <= 128u ? 32u
                        : common.head_dim <= 256u ? 64u
                        : common.head_dim <= 512u ? 128u
                        : 256u;
    op_kv_append_fp8::impl<<<dim3(static_cast<uint32_t>(grid_x)), block, 0, stream>>>(
        a, reinterpret_cast<op_kv_append_fp8::fp8*>(k_pool),
        reinterpret_cast<op_kv_append_fp8::fp8*>(v_pool), k_scale_pool, v_scale_pool);
    return hipGetLastError();
}


}  // namespace shelf::kernel
