#include <shelf/kernels/fused/exl3/row_prepare.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {
namespace {
using namespace exl3_detail::mul24;

__global__ void __launch_bounds__(256) exl3_mul24_rowstat_warp_kernel(
    const float* __restrict__ scales,
    float* __restrict__ rowscale,
    int32_t* __restrict__ slots,
    const uint32_t rows,
    const uint32_t scale_row_stride_floats,
    const uint32_t groups,
    const float share) {
    const uint32_t m = blockIdx.x * 8u + (threadIdx.x >> 5u);
    if (m >= rows) return;
    const uint32_t lane = threadIdx.x & 31u;
    const float* srow = scales + static_cast<size_t>(m) * scale_row_stride_floats;
    float peak = 0.0f;
    float sq = 0.0f;
    for (uint32_t g = lane; g < groups; g += 32u) {
        const float sg = srow[g];
        peak = fmaxf(peak, sg);
        sq += sg * sg;
    }
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        peak = fmaxf(peak, __shfl_xor(peak, off, 32));
        sq += __shfl_xor(sq, off, 32);
    }
    if (lane == 0u) {
        rowscale[m] = peak;
        slots[m] = (peak > 0.0f && peak * peak > share * sq) ? 1 : -1;
    }
}

__global__ void __launch_bounds__(1024) exl3_mul24_rowslot_fast_kernel(
    int32_t* __restrict__ slots,
    uint32_t* __restrict__ count,
    const uint32_t rows,
    const uint32_t cap) {
    __shared__ uint32_t s_wave[2][32];
    __shared__ uint32_t s_total[2];
    const uint32_t t = threadIdx.x;
    const uint32_t w = t >> 5u;
    const uint32_t lane = t & 31u;
    uint32_t running = 0u;
    for (uint32_t iter = 0u; iter <= (rows - 1u) / 1024u; ++iter) {
        const uint32_t buf = iter & 1u;
        const uint32_t m = iter * 1024u + t;
        const bool valid = m < rows;
        const uint32_t f = (valid && slots[m] >= 0) ? 1u : 0u;
        uint32_t wp = f;
#pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1u) {
            const uint32_t up = __shfl_up(wp, off, 32);
            if (lane >= off) wp += up;
        }
        if (lane == 31u) s_wave[buf][w] = wp;
        __syncthreads();
        if (w == 0u) {
            const uint32_t wsum = s_wave[buf][lane];
            uint32_t ws = wsum;
#pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1u) {
                const uint32_t up = __shfl_up(ws, off, 32);
                if (lane >= off) ws += up;
            }
            s_wave[buf][lane] = ws - wsum;
            if (lane == 31u) s_total[buf] = ws;
        }
        __syncthreads();
        const uint32_t idx = running + s_wave[buf][w] + (wp - f);
        if (valid) slots[m] = (f != 0u && idx < cap) ? static_cast<int32_t>(idx) : -1;
        running += s_total[buf];
    }
    if (t == 0u) *count = (running < cap) ? running : cap;
}

__global__ void __launch_bounds__(256) exl3_mul24_rowfinish_f4_kernel(
    int8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ rowscale,
    const int32_t* __restrict__ slots,
    int8_t* __restrict__ codes_f,
    float* __restrict__ scales_f,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride_floats,
    const uint32_t groups,
    const uint32_t k) {
    const uint32_t m = blockIdx.x;
    const uint32_t t = threadIdx.x;
    const int32_t slot = slots[m];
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
    const float pk = rowscale[m];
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
    exl3_mul24_rowstat_warp_kernel<<<1u + (rows - 1u) / 8u, 256, 0, stream>>>(
        scales, rowscale, slots, rows, scale_row_stride_floats, groups, share);
    const hipError_t stat_err = hipGetLastError();
    if (stat_err != hipSuccess) return stat_err;
    exl3_mul24_rowslot_fast_kernel<<<1, 1024, 0, stream>>>(slots, count, rows, cap);
    const hipError_t slot_err = hipGetLastError();
    if (slot_err != hipSuccess) return slot_err;
    exl3_mul24_rowfinish_f4_kernel<<<rows, 256, 0, stream>>>(
        codes, scales, rowscale, slots, codes_f, scales_f, code_row_stride_bytes,
        scale_row_stride_floats, groups, k);
    return hipGetLastError();
}

}  // namespace shelf::kernel
