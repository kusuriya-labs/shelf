#include <shelf/kernels/fused/exl3/row_prepare.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {
namespace {
using namespace exl3_detail::mul24;

__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__global__ void exl3_mul24_reset_slots(int32_t* slots, uint32_t* count, uint32_t rows) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) slots[row] = kExl3RowSlotPending;
    if (row == 0u) *count = 0u;
}

__device__ __forceinline__ uint32_t next_row(uint32_t* count) {
    __shared__ uint32_t row;
    if (threadIdx.x == 0u)
        row = __hip_atomic_fetch_add(count, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    lds_barrier();
    return row;
}

__device__ __forceinline__ int32_t ordered_slot(
    uint32_t m, uint32_t rows, uint32_t cap, int32_t* slots, uint32_t* count, bool flagged) {
    __shared__ uint32_t s_cnt[8];
    __shared__ int32_t s_slot;
    const uint32_t t = threadIdx.x;
    if (t == 0u)
        __hip_atomic_store(&slots[m], flagged ? 1 : -1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    if (flagged || m == rows - 1u) {
        uint32_t below;
        for (;;) {
            below = 0u;
            bool pending = false;
            for (size_t j = t; j < m; j += 256u) {
                const int32_t v = __hip_atomic_load(&slots[j], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                pending |= v == kExl3RowSlotPending;
                below += v >= 0;
            }
            if (!__syncthreads_or(pending)) break;
            __builtin_amdgcn_s_sleep(2);
        }
#pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) below += __shfl_xor(below, off, 32);
        if ((t & 31u) == 0u) s_cnt[t >> 5u] = below;
        lds_barrier();
        if (t == 0u) {
            uint32_t rank = 0u;
            for (uint32_t i = 0u; i < 8u; ++i) rank += s_cnt[i];
            const int32_t slot = flagged && rank < cap ? static_cast<int32_t>(rank) : -1;
            if (flagged) __hip_atomic_store(&slots[m], slot, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            if (m == rows - 1u) {
                const uint32_t total = rank + flagged;
                __hip_atomic_store(count, total < cap ? total : cap, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            }
            s_slot = slot;
        }
    } else if (t == 0u) {
        s_slot = -1;
    }
    lds_barrier();
    return s_slot;
}

__global__ void __launch_bounds__(256) exl3_mul24_rowprepare_ordered_kernel(
    int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    float* __restrict__ rowscale,
    int32_t* __restrict__ slots,
    uint32_t* __restrict__ count,
    int8_t* __restrict__ codes_f,
    float* __restrict__ scales_f,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride_floats,
    const uint32_t groups,
    const uint32_t k,
    const uint32_t rows,
    const uint32_t cap,
    const float share) {
    __shared__ float red[2][8];
    __shared__ uint32_t s_flag;
    __shared__ float s_peak;
    const uint32_t t = threadIdx.x;
    const uint32_t m = next_row(count);
    float peak = 0.0f, sq = 0.0f;
    for (uint32_t g = t; g < groups; g += 256u) {
        const float sg = scales[static_cast<size_t>(m) * scale_row_stride_floats + g];
        peak = fmaxf(peak, sg);
        sq += sg * sg;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        peak = fmaxf(peak, __shfl_xor(peak, off));
        sq += __shfl_xor(sq, off);
    }
    if ((t & 31u) == 0u) { red[0][t >> 5u] = peak; red[1][t >> 5u] = sq; }
    __syncthreads();
    if (t == 0u) {
        float pk = red[0][0], sm = red[1][0];
        for (uint32_t i = 1u; i < 8u; ++i) { pk = fmaxf(pk, red[0][i]); sm += red[1][i]; }
        const bool flagged = pk > 0.0f && pk * pk > share * sm;
        rowscale[m] = pk;
        s_peak = pk;
        s_flag = flagged ? 1u : 0u;
    }
    __syncthreads();
    const bool flagged = s_flag != 0u;
    const int32_t slot = ordered_slot(m, rows, cap, slots, count, flagged);
    const float pk = s_peak;
    int8_t* row = codes + static_cast<size_t>(m) * code_row_stride;
    const float* srow = scales + static_cast<size_t>(m) * scale_row_stride_floats;
    const uint32_t vecs = k / 16u;
    if (slot >= 0) {
        int8_t* dst = codes_f + static_cast<size_t>(slot) * code_row_stride;
        const uint4* src4 = reinterpret_cast<const uint4*>(row);
        uint4* dst4 = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = t; i < vecs; i += 256u) dst4[i] = src4[i];
        float* sdst = scales_f + static_cast<size_t>(slot) * scale_row_stride_floats;
        for (uint32_t g = t; g < groups; g += 256u) sdst[g] = srow[g];
        return;
    }
    if (pk <= 0.0f) return;
    uint4* row4 = reinterpret_cast<uint4*>(row);
    for (uint32_t i = t; i < vecs; i += 256u) {
        const float ratio = srow[i / 8u] / pk;
        if (ratio == 1.0f) continue;
        uint4 v = row4[i];
        uint32_t* w = reinterpret_cast<uint32_t*>(&v);
        for (uint32_t j = 0u; j < 4u; ++j) {
            uint32_t x = w[j];
            for (uint32_t b = 0u; b < 4u; ++b) {
                const uint32_t shift = b * 8u;
                const int8_t c = static_cast<int8_t>((x >> shift) & 0xFFu);
                const int8_t q = static_cast<int8_t>(static_cast<int>(rintf(static_cast<float>(c) * ratio)));
                x = (x & ~(0xFFu << shift)) | (static_cast<uint32_t>(static_cast<uint8_t>(q)) << shift);
            }
            w[j] = x;
        }
        row4[i] = v;
    }
}

bool row_prepare_layout_ok(
    uint32_t k, uint32_t input_stride, const int8_t* codes, const int8_t* codes_f,
    uint32_t code_stride, uint32_t scale_stride) {
    return k != 0u && k <= 32768u && k % kBlock == 0u &&
           input_stride >= k && input_stride % 4u == 0u &&
           code_stride >= k && code_stride % 16u == 0u &&
           scale_stride % 4u == 0u && scale_stride / 4u >= k / kBlock &&
           (reinterpret_cast<uintptr_t>(codes) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(codes_f) & 15u) == 0u;
}

enum class RowPrepareMode : uint32_t {
    Bf16 = 0u,
    AttnSigmoidMul = 1u,
    GdnSilu = 2u,
    GdnSigmoid = 3u,
};

template <RowPrepareMode kMode>
__global__ void __launch_bounds__(256) exl3_mul24_rotate_quantize_rowprepare_kernel(
    const void* __restrict__ input,
    const uint32_t input_row_stride,
    const ::shelf::bf16_t* __restrict__ weight,
    const ::shelf::bf16_t* __restrict__ gate,
    const uint32_t gate_row_stride,
    const float eps,
    const uint16_t* __restrict__ suh,
    int8_t* __restrict__ codes,
    float* __restrict__ scales,
    float* __restrict__ rowscale,
    int32_t* __restrict__ slots,
    uint32_t* __restrict__ count,
    int8_t* __restrict__ codes_f,
    float* __restrict__ scales_f,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride_floats,
    const uint32_t groups,
    const uint32_t k,
    const uint32_t cap,
    const float share) {
    extern __shared__ __align__(16) uint8_t smem[];
    __shared__ float red[2][8];
    __shared__ float s_peak;
    __shared__ bool s_flag;
    int8_t* const s_codes = reinterpret_cast<int8_t*>(smem);
    float* const s_scales = reinterpret_cast<float*>(smem + k);

    const uint32_t m = next_row(count);
    const uint32_t t = threadIdx.x;
    const uint32_t wave = t >> 5u;
    const uint32_t lane = t & 31u;

    for (uint32_t g = wave; g < groups; g += 8u) {
        const uint32_t col = g * kBlock + lane * 4u;
        float x0, x1, x2, x3;
        if constexpr (kMode == RowPrepareMode::Bf16) {
            const uint2 raw = *reinterpret_cast<const uint2*>(
                static_cast<const ::shelf::bf16_t*>(input) +
                static_cast<size_t>(m) * input_row_stride + col);
            x0 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
            x1 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16u));
            x2 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
            x3 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16u));
        } else if constexpr (kMode == RowPrepareMode::AttnSigmoidMul) {
            const float4 av = *reinterpret_cast<const float4*>(
                static_cast<const float*>(input) +
                static_cast<size_t>(m) * input_row_stride + col);
            const uint2 gv = *reinterpret_cast<const uint2*>(
                gate + static_cast<size_t>(m) * gate_row_stride + col);
            auto attn_fn = [&](float aval, uint16_t gb) -> float {
                const float gf = bf16_bits_to_f32(gb);
                const float sig = 1.0f / (1.0f + __expf(-gf));
                return __bfloat162float(__float2bfloat16(aval * sig));
            };
            x0 = attn_fn(av.x, static_cast<uint16_t>(gv.x & 0xFFFFu));
            x1 = attn_fn(av.y, static_cast<uint16_t>(gv.x >> 16u));
            x2 = attn_fn(av.z, static_cast<uint16_t>(gv.y & 0xFFFFu));
            x3 = attn_fn(av.w, static_cast<uint16_t>(gv.y >> 16u));
        } else {
            const float4 xv = *reinterpret_cast<const float4*>(
                static_cast<const float*>(input) +
                static_cast<size_t>(m) * input_row_stride + col);
            const float inv = detail::rms_wave_inverse_128({xv.x, xv.y, xv.z, xv.w}, eps);
            const uint2 wt = *reinterpret_cast<const uint2*>(weight + lane * 4u);
            const uint2 gt = *reinterpret_cast<const uint2*>(
                gate + static_cast<size_t>(m) * gate_row_stride + col);
            auto gdn_fn = [&](float xval, uint16_t wb, uint16_t gb) -> float {
                const float rounded = __bfloat162float(__float2bfloat16(xval * inv));
                const float norm = rounded * bf16_bits_to_f32(wb);
                const float z = bf16_bits_to_f32(gb);
                const float gval = (kMode == RowPrepareMode::GdnSigmoid)
                    ? (1.0f / (1.0f + __expf(-z)))
                    : (z / (1.0f + expf(-z)));
                return __bfloat162float(__float2bfloat16(norm * gval));
            };
            x0 = gdn_fn(xv.x, static_cast<uint16_t>(wt.x & 0xFFFFu), static_cast<uint16_t>(gt.x & 0xFFFFu));
            x1 = gdn_fn(xv.y, static_cast<uint16_t>(wt.x >> 16u), static_cast<uint16_t>(gt.x >> 16u));
            x2 = gdn_fn(xv.z, static_cast<uint16_t>(wt.y & 0xFFFFu), static_cast<uint16_t>(gt.y & 0xFFFFu));
            x3 = gdn_fn(xv.w, static_cast<uint16_t>(wt.y >> 16u), static_cast<uint16_t>(gt.y >> 16u));
        }
        float v0 = x0 * f16_bits_to_f32(suh[col + 0u]);
        float v1 = x1 * f16_bits_to_f32(suh[col + 1u]);
        float v2 = x2 * f16_bits_to_f32(suh[col + 2u]);
        float v3 = x3 * f16_bits_to_f32(suh[col + 3u]);
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u)
            peak = fmaxf(peak, __shfl_xor(peak, off, 32));
        const float scale = peak / 127.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (scale > 0.0f) {
            q0 = fminf(fmaxf(rintf(v0 / scale), -128.0f), 127.0f);
            q1 = fminf(fmaxf(rintf(v1 / scale), -128.0f), 127.0f);
            q2 = fminf(fmaxf(rintf(v2 / scale), -128.0f), 127.0f);
            q3 = fminf(fmaxf(rintf(v3 / scale), -128.0f), 127.0f);
        }
        const uint32_t packed =
            (static_cast<uint32_t>(static_cast<int32_t>(q0)) & 0xFFu) |
            ((static_cast<uint32_t>(static_cast<int32_t>(q1)) & 0xFFu) << 8u) |
            ((static_cast<uint32_t>(static_cast<int32_t>(q2)) & 0xFFu) << 16u) |
            ((static_cast<uint32_t>(static_cast<int32_t>(q3)) & 0xFFu) << 24u);
        *reinterpret_cast<uint32_t*>(s_codes + col) = packed;
        if (lane == 0u) {
            s_scales[g] = scale;
            scales[static_cast<size_t>(m) * scale_row_stride_floats + g] = scale;
        }
    }
    lds_barrier();

    float peak = 0.0f, sq = 0.0f;
    for (uint32_t g = t; g < groups; g += 256u) {
        const float sg = s_scales[g];
        peak = fmaxf(peak, sg);
        sq += sg * sg;
    }
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        peak = fmaxf(peak, __shfl_xor(peak, off));
        sq += __shfl_xor(sq, off);
    }
    if (lane == 0u) {
        red[0][wave] = peak;
        red[1][wave] = sq;
    }
    lds_barrier();

    if (t == 0u) {
        float pk = red[0][0], sm = red[1][0];
        for (uint32_t i = 1u; i < 8u; ++i) {
            pk = fmaxf(pk, red[0][i]);
            sm += red[1][i];
        }
        rowscale[m] = pk;
        s_peak = pk;
        s_flag = pk > 0.0f && pk * pk > share * sm;
    }
    lds_barrier();

    const int32_t slot = ordered_slot(m, gridDim.x, cap, slots, count, s_flag);
    const float pk = s_peak;
    const uint4* const src4 = reinterpret_cast<const uint4*>(s_codes);
    uint4* const dst4 = reinterpret_cast<uint4*>(codes + static_cast<size_t>(m) * code_row_stride);
    const uint32_t vecs = k / 16u;
    if (slot >= 0) {
        uint4* const fdst4 =
            reinterpret_cast<uint4*>(codes_f + static_cast<size_t>(slot) * code_row_stride);
        for (uint32_t i = t; i < vecs; i += 256u) {
            const uint4 v = src4[i];
            dst4[i] = v;
            fdst4[i] = v;
        }
        float* const fsdst = scales_f + static_cast<size_t>(slot) * scale_row_stride_floats;
        for (uint32_t g = t; g < groups; g += 256u) fsdst[g] = s_scales[g];
        return;
    }
    if (pk <= 0.0f) {
        for (uint32_t i = t; i < vecs; i += 256u) dst4[i] = src4[i];
        return;
    }
    for (uint32_t i = t; i < vecs; i += 256u) {
        uint4 v = src4[i];
        const float ratio = s_scales[i / 8u] / pk;
        if (ratio != 1.0f) {
            uint32_t* w = reinterpret_cast<uint32_t*>(&v);
            for (uint32_t j = 0u; j < 4u; ++j) {
                uint32_t x = w[j];
                for (uint32_t b = 0u; b < 4u; ++b) {
                    const uint32_t shift = b * 8u;
                    const int8_t c = static_cast<int8_t>((x >> shift) & 0xFFu);
                    const int8_t q =
                        static_cast<int8_t>(static_cast<int>(rintf(static_cast<float>(c) * ratio)));
                    x = (x & ~(0xFFu << shift)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(q)) << shift);
                }
                w[j] = x;
            }
        }
        dst4[i] = v;
    }
}

}  // namespace

hipError_t launch_exl3_mul24_rowscale_fused(
    int8_t* codes, const float* scales, float* rowscale, int32_t* slots, uint32_t* count,
    int8_t* codes_f, float* scales_f, uint32_t rows, uint32_t cap, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, float share,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (count == nullptr || codes == nullptr || scales == nullptr || rowscale == nullptr ||
        slots == nullptr || codes_f == nullptr || scales_f == nullptr || cap == 0u)
        return hipErrorInvalidValue;
    if (k == 0u || (k % kBlock) != 0u || (scale_row_stride_bytes % 4u) != 0u ||
        (code_row_stride_bytes % 16u) != 0u || code_row_stride_bytes < k ||
        scale_row_stride_bytes / 4u < k / kBlock)
        return hipErrorInvalidValue;
    const uint32_t groups = k / kBlock;
    const uint32_t scale_row_stride_floats = scale_row_stride_bytes / 4u;
    exl3_mul24_rowprepare_ordered_kernel<<<rows, 256, 0, stream>>>(
        codes, scales, rowscale, slots, count, codes_f, scales_f, code_row_stride_bytes,
        scale_row_stride_floats, groups, k, rows, cap, share);
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_rotate_quantize_rowscale(
    const ::shelf::bf16_t* input, uint32_t input_row_stride, const uint16_t* suh,
    int8_t* codes, float* scales, float* rowscale, int32_t* slots, uint32_t* count,
    int8_t* codes_f, float* scales_f, uint32_t rows, uint32_t cap, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, float share,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (input == nullptr || suh == nullptr || codes == nullptr || scales == nullptr ||
        rowscale == nullptr || slots == nullptr || count == nullptr || codes_f == nullptr ||
        scales_f == nullptr || cap == 0u)
        return hipErrorInvalidValue;
    if (!row_prepare_layout_ok(k, input_row_stride, codes, codes_f,
                               code_row_stride_bytes, scale_row_stride_bytes) ||
        (reinterpret_cast<uintptr_t>(input) & 7u) != 0u)
        return hipErrorInvalidValue;
    exl3_mul24_reset_slots<<<1u + (rows - 1u) / 256u, 256, 0, stream>>>(slots, count, rows);
    const hipError_t memset_err = hipGetLastError();
    if (memset_err != hipSuccess) return memset_err;
    const uint32_t groups = k / kBlock;
    const size_t smem_bytes = static_cast<size_t>(k) + static_cast<size_t>(groups) * sizeof(float);
    exl3_mul24_rotate_quantize_rowprepare_kernel<RowPrepareMode::Bf16><<<rows, 256, smem_bytes, stream>>>(
        input, input_row_stride, nullptr, nullptr, 0u, 0.0f, suh, codes, scales, rowscale, slots,
        count, codes_f, scales_f, code_row_stride_bytes, scale_row_stride_bytes / 4u, groups, k,
        cap, share);
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_attn_sigmoid_mul_rotate_quantize_rowscale(
    const float* attn_out, uint32_t attn_row_stride,
    const ::shelf::bf16_t* gate, uint32_t gate_row_stride, const uint16_t* suh,
    int8_t* codes, float* scales, float* rowscale, int32_t* slots, uint32_t* count,
    int8_t* codes_f, float* scales_f, uint32_t rows, uint32_t cap, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, float share,
    hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (attn_out == nullptr || gate == nullptr || suh == nullptr || codes == nullptr ||
        scales == nullptr || rowscale == nullptr || slots == nullptr || count == nullptr ||
        codes_f == nullptr || scales_f == nullptr || cap == 0u)
        return hipErrorInvalidValue;
    if (!row_prepare_layout_ok(k, attn_row_stride, codes, codes_f,
                               code_row_stride_bytes, scale_row_stride_bytes) ||
        (reinterpret_cast<uintptr_t>(attn_out) & 15u) != 0u ||
        gate_row_stride < k || gate_row_stride % 4u != 0u ||
        (reinterpret_cast<uintptr_t>(gate) & 7u) != 0u)
        return hipErrorInvalidValue;
    exl3_mul24_reset_slots<<<1u + (rows - 1u) / 256u, 256, 0, stream>>>(slots, count, rows);
    const hipError_t memset_err = hipGetLastError();
    if (memset_err != hipSuccess) return memset_err;
    const uint32_t groups = k / kBlock;
    const size_t smem_bytes = static_cast<size_t>(k) + static_cast<size_t>(groups) * sizeof(float);
    exl3_mul24_rotate_quantize_rowprepare_kernel<RowPrepareMode::AttnSigmoidMul><<<rows, 256, smem_bytes, stream>>>(
        attn_out, attn_row_stride, nullptr, gate, gate_row_stride, 0.0f, suh, codes, scales,
        rowscale, slots, count, codes_f, scales_f, code_row_stride_bytes,
        scale_row_stride_bytes / 4u, groups, k, cap, share);
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_gdn_norm_gate_rotate_quantize_rowscale(
    const float* input, uint32_t input_row_stride,
    const ::shelf::bf16_t* weight, const ::shelf::bf16_t* gate, uint32_t gate_row_stride,
    const uint16_t* suh, int8_t* codes, float* scales, float* rowscale, int32_t* slots,
    uint32_t* count, int8_t* codes_f, float* scales_f, float eps, bool sigmoid_gate,
    uint32_t rows, uint32_t cap, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, float share, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    if (input == nullptr || weight == nullptr || gate == nullptr || suh == nullptr ||
        codes == nullptr || scales == nullptr || rowscale == nullptr || slots == nullptr ||
        count == nullptr || codes_f == nullptr || scales_f == nullptr || cap == 0u)
        return hipErrorInvalidValue;
    if (!row_prepare_layout_ok(k, input_row_stride, codes, codes_f,
                               code_row_stride_bytes, scale_row_stride_bytes) ||
        (reinterpret_cast<uintptr_t>(input) & 15u) != 0u ||
        gate_row_stride < k || gate_row_stride % 4u != 0u ||
        (reinterpret_cast<uintptr_t>(gate) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(weight) & 7u) != 0u)
        return hipErrorInvalidValue;
    exl3_mul24_reset_slots<<<1u + (rows - 1u) / 256u, 256, 0, stream>>>(slots, count, rows);
    const hipError_t memset_err = hipGetLastError();
    if (memset_err != hipSuccess) return memset_err;
    const uint32_t groups = k / kBlock;
    const size_t smem_bytes = static_cast<size_t>(k) + static_cast<size_t>(groups) * sizeof(float);
    if (sigmoid_gate) {
        exl3_mul24_rotate_quantize_rowprepare_kernel<RowPrepareMode::GdnSigmoid><<<rows, 256, smem_bytes, stream>>>(
            input, input_row_stride, weight, gate, gate_row_stride, eps, suh, codes, scales,
            rowscale, slots, count, codes_f, scales_f, code_row_stride_bytes,
            scale_row_stride_bytes / 4u, groups, k, cap, share);
    } else {
        exl3_mul24_rotate_quantize_rowprepare_kernel<RowPrepareMode::GdnSilu><<<rows, 256, smem_bytes, stream>>>(
            input, input_row_stride, weight, gate, gate_row_stride, eps, suh, codes, scales,
            rowscale, slots, count, codes_f, scales_f, code_row_stride_bytes,
            scale_row_stride_bytes / 4u, groups, k, cap, share);
    }
    return hipGetLastError();
}

}  // namespace shelf::kernel
