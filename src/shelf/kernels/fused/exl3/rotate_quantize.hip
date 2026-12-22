#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/exl3/row_prepare.h>
#include <shelf/kernels/optimized/detail/rmsnorm_device.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/fwht.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>


namespace shelf::kernel {
namespace {
using namespace exl3_detail;
using namespace exl3_detail::mul24;

__global__ void __launch_bounds__(kBlock) exl3_mul24_rotate_quantize_kernel(
    const ::shelf::bf16_t* __restrict__ input,
    const uint32_t input_row_stride,
    const uint16_t* __restrict__ suh,
    int8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride_floats,
    uint32_t* __restrict__ reset_count,
    int32_t* __restrict__ reset_slots) {
    __shared__ float smem[kBlock];
    __shared__ float wave_peak[kBlock / 32u];
    const uint32_t t = threadIdx.x;
    const uint32_t m = blockIdx.x;
    const uint32_t g = blockIdx.y;
    if (reset_count != nullptr && m == 0u && g == 0u && t == 0u) *reset_count = 0u;
    if (reset_slots != nullptr && g == 0u && t == 0u) reset_slots[m] = kExl3RowSlotPending;
    const uint32_t col = g * kBlock + t;
    float v = bf16_to_f32(input[static_cast<size_t>(m) * input_row_stride + col]) * f16_bits_to_f32(suh[col]);
    v = fwht128_smem(v, smem, t) * kInvSqrt128;

    float peak = fabsf(v);
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) peak = fmaxf(peak, __shfl_xor(peak, off));
    if ((t & 31u) == 0u) wave_peak[t >> 5u] = peak;
    __syncthreads();
    peak = fmaxf(fmaxf(wave_peak[0], wave_peak[1]), fmaxf(wave_peak[2], wave_peak[3]));

    const float scale = peak / 127.0f;
    float q = 0.0f;
    if (scale > 0.0f) q = fminf(fmaxf(rintf(v / scale), -128.0f), 127.0f);
    codes[static_cast<size_t>(m) * code_row_stride + col] = static_cast<int8_t>(static_cast<int>(q));
    if (t == 0u) scales[static_cast<size_t>(m) * scale_row_stride_floats + g] = scale;
}

// Same math, float4 form: one CTA per row, 8 waves, one wave per 128-K group (the rotate_exl3_kernel
// structure). H128 stays inside one wave, so there is no shared memory and no barrier; the amax is a
// warp shuffle and each quartet is one 64-bit input load / one 32-bit code store.
__global__ void __launch_bounds__(256) exl3_mul24_rotate_quantize_f4_kernel(
    const ::shelf::bf16_t* __restrict__ input,
    const uint32_t input_row_stride,
    const uint16_t* __restrict__ suh,
    int8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride_floats,
    const uint32_t groups,
    uint32_t* __restrict__ reset_count,
    int32_t* __restrict__ reset_slots) {
    const uint32_t m = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5u;
    if (reset_count != nullptr && m == 0u && threadIdx.x == 0u) *reset_count = 0u;
    if (reset_slots != nullptr && threadIdx.x == 0u) reset_slots[m] = kExl3RowSlotPending;
    const uint32_t lane = threadIdx.x & 31u;
    for (uint32_t g = wave; g < groups; g += 8u) {
        const uint32_t col = g * kBlock + lane * 4u;
        const uint2 raw = *reinterpret_cast<const uint2*>(input + static_cast<size_t>(m) * input_row_stride + col);
        float v0 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)) * f16_bits_to_f32(suh[col + 0u]);
        float v1 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16u)) * f16_bits_to_f32(suh[col + 1u]);
        float v2 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)) * f16_bits_to_f32(suh[col + 2u]);
        float v3 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16u)) * f16_bits_to_f32(suh[col + 3u]);
        exl3_detail::fwht128(v0, v1, v2, v3, lane);
        v0 *= kInvSqrt128;
        v1 *= kInvSqrt128;
        v2 *= kInvSqrt128;
        v3 *= kInvSqrt128;
        float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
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
        *reinterpret_cast<uint32_t*>(codes + static_cast<size_t>(m) * code_row_stride + col) = packed;
        if (lane == 0u) scales[static_cast<size_t>(m) * scale_row_stride_floats + g] = scale;
    }
}

// Weights stay in the EXL3 trellis (mul24 format, rocm_exl3 research/codebook) and are decoded to int8 on
// every read:
//   state = 16-bit window of the tile's circular MSB-first bit stream,
//   x = state * 0xDCD12D (uint32, one v_mul_u32_u24), B = byte sum of x, q = (B - 509) >> 2.
// q + 128 = (B + 3) >> 2 is taken unsigned (the +3 rides on the dot4 accumulator) and four of them
// are flipped to signed with one xor.
//
// A 16x16 trellis tile holds 256 weights in the WMMA B-fragment order: lane l of 32 decodes
// t = 8l..8l+7, which are column n = l % 16 at the input rows 8 * (l / 16) .. +7. Those eight bytes are
// the lane's iu8 B fragment as decoded, so there is no LDS and no k reordering; the activation codes
// are in natural k order.
//
// One wave owns a 16-wide output tile and MT 16-row tiles; a block has 4 waves along N.
}  // namespace

template <bool kF4>
hipError_t launch_rotate_quantize_impl(const ::shelf::bf16_t* input, uint32_t input_row_stride, const uint16_t* suh,
                                       int8_t* codes, float* scales, uint32_t rows, uint32_t k,
                                       uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes,
                                       hipStream_t stream, uint32_t* reset_count, int32_t* reset_slots) {
    if constexpr (kF4) {
        exl3_mul24_rotate_quantize_f4_kernel<<<rows, 256, 0, stream>>>(
            input, input_row_stride, suh, codes, scales, code_row_stride_bytes,
            scale_row_stride_bytes / 4u, k / kBlock, reset_count, reset_slots);
    } else {
        exl3_mul24_rotate_quantize_kernel<<<dim3(rows, k / kBlock), kBlock, 0, stream>>>(
            input, input_row_stride, suh, codes, scales, code_row_stride_bytes,
            scale_row_stride_bytes / 4u, reset_count, reset_slots);
    }
    return hipGetLastError();
}

hipError_t launch_exl3_mul24_rotate_quantize(
    const ::shelf::bf16_t* input, uint32_t input_row_stride, const uint16_t* suh, int8_t* codes,
    float* scales, uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, hipStream_t stream, uint32_t* reset_count,
    int32_t* reset_slots) {
    if (rows == 0u) return hipSuccess;
    if (k == 0u || (k % kBlock) != 0u || (scale_row_stride_bytes % 4u) != 0u) return hipErrorInvalidValue;
    const bool f4 = rotate_f4_enabled() && rows >= kRotateQuantizeF4MinRows &&
                    (input_row_stride % 4u) == 0u && (code_row_stride_bytes % 4u) == 0u;
    return f4 ? launch_rotate_quantize_impl<true>(input, input_row_stride, suh, codes, scales, rows, k,
                                                  code_row_stride_bytes, scale_row_stride_bytes, stream,
                                                  reset_count, reset_slots)
              : launch_rotate_quantize_impl<false>(input, input_row_stride, suh, codes, scales, rows, k,
                                                   code_row_stride_bytes, scale_row_stride_bytes, stream,
                                                   reset_count, reset_slots);
}

namespace producer_f4_detail {

constexpr float kInvSqrt128P = 0.08838834764831845f;

__device__ __forceinline__ float bf16_bits_to_f32_p(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_p(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u)
        return (u & 0x007FFFFFu) != 0u ? 0x7FC0u : static_cast<uint16_t>(u >> 16u);
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return static_cast<uint16_t>(u >> 16u);
}

__device__ __forceinline__ float f16_bits_to_f32_p(uint16_t bits) {
    return static_cast<float>(__builtin_bit_cast(_Float16, bits));
}

__device__ __forceinline__ void fwht128_p(float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    const float a = v0 + v1, b = v0 - v1, c = v2 + v3, d = v2 - v3;
    v0 = a + c; v1 = b + d; v2 = a - c; v3 = b - d;
#pragma unroll
    for (uint32_t step = 1u; step < 32u; step <<= 1u) {
        const float w0 = __shfl_xor(v0, step, 32), w1 = __shfl_xor(v1, step, 32);
        const float w2 = __shfl_xor(v2, step, 32), w3 = __shfl_xor(v3, step, 32);
        if ((lane & step) != 0u) { v0 = w0 - v0; v1 = w1 - v1; v2 = w2 - v2; v3 = w3 - v3; }
        else { v0 += w0; v1 += w1; v2 += w2; v3 += w3; }
    }
}

__device__ __forceinline__ void quantize_store_group_p(
    float v0, float v1, float v2, float v3, const uint16_t* suh_ptr,
    int8_t* code_dst, float* scale_dst, uint32_t lane) {
    const uint2 sh = *reinterpret_cast<const uint2*>(suh_ptr);
    v0 *= f16_bits_to_f32_p(static_cast<uint16_t>(sh.x & 0xFFFFu));
    v1 *= f16_bits_to_f32_p(static_cast<uint16_t>(sh.x >> 16u));
    v2 *= f16_bits_to_f32_p(static_cast<uint16_t>(sh.y & 0xFFFFu));
    v3 *= f16_bits_to_f32_p(static_cast<uint16_t>(sh.y >> 16u));
    fwht128_p(v0, v1, v2, v3, lane);
    v0 *= kInvSqrt128P; v1 *= kInvSqrt128P; v2 *= kInvSqrt128P; v3 *= kInvSqrt128P;
    float peak = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) peak = fmaxf(peak, __shfl_xor(peak, off, 32));
    const float scale = peak / 127.0f;
    if (lane == 0u) *scale_dst = scale;
    uint32_t packed = 0u;
    if (scale > 0.0f) {
        const float inv = 1.0f / scale;
        const int c0 = min(max(static_cast<int>(nearbyintf(v0 * inv)), -128), 127);
        const int c1 = min(max(static_cast<int>(nearbyintf(v1 * inv)), -128), 127);
        const int c2 = min(max(static_cast<int>(nearbyintf(v2 * inv)), -128), 127);
        const int c3 = min(max(static_cast<int>(nearbyintf(v3 * inv)), -128), 127);
        packed = static_cast<uint32_t>(static_cast<uint8_t>(c0)) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8u) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16u) |
                 (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24u);
    }
    *reinterpret_cast<uint32_t*>(code_dst) = packed;
}

__device__ __forceinline__ void reset_ctl_if_first_block(uint32_t* reset_ctl, uint32_t words) {
    if (reset_ctl != nullptr && blockIdx.x == 0u) {
        for (uint32_t i = threadIdx.x; i < words; i += 256u) reset_ctl[i] = 0u;
    }
}

__global__ void __launch_bounds__(256) exl3_mul24_rotate_quantize_fast_f4_kernel(
    const uint16_t* __restrict__ input, uint32_t in_stride,
    const uint16_t* __restrict__ suh,
    int8_t* __restrict__ codes, uint32_t code_stride,
    float* __restrict__ scales, uint32_t scale_stride_f,
    uint32_t rows, uint32_t groups, uint32_t* __restrict__ reset_ctl, uint32_t reset_words) {
    reset_ctl_if_first_block(reset_ctl, reset_words);
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const size_t wg = static_cast<size_t>(blockIdx.x) * 8u + wave;
    if (wg >= static_cast<size_t>(rows) * groups) return;
    const uint32_t m = static_cast<uint32_t>(wg / groups);
    const uint32_t g = static_cast<uint32_t>(wg % groups);
    const uint32_t col = g * 128u + lane * 4u;
    const uint2 xv = *reinterpret_cast<const uint2*>(input + static_cast<size_t>(m) * in_stride + col);
    quantize_store_group_p(
        bf16_bits_to_f32_p(static_cast<uint16_t>(xv.x & 0xFFFFu)),
        bf16_bits_to_f32_p(static_cast<uint16_t>(xv.x >> 16u)),
        bf16_bits_to_f32_p(static_cast<uint16_t>(xv.y & 0xFFFFu)),
        bf16_bits_to_f32_p(static_cast<uint16_t>(xv.y >> 16u)),
        suh + col,
        codes + static_cast<size_t>(m) * code_stride + col,
        scales + static_cast<size_t>(m) * scale_stride_f + g,
        lane);
}

template <bool BF16_MID>
__global__ void __launch_bounds__(256) exl3_mul24_swiglu_rotate_f4_kernel(
    const uint16_t* __restrict__ gate, uint32_t gate_stride,
    const uint16_t* __restrict__ up, uint32_t up_stride,
    const uint16_t* __restrict__ suh,
    int8_t* __restrict__ codes, uint32_t code_stride,
    float* __restrict__ scales, uint32_t scale_stride_f,
    uint32_t rows, uint32_t groups, uint32_t* __restrict__ reset_ctl, uint32_t reset_words) {
    reset_ctl_if_first_block(reset_ctl, reset_words);
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const size_t wg = static_cast<size_t>(blockIdx.x) * 8u + wave;
    if (wg >= static_cast<size_t>(rows) * groups) return;
    const uint32_t m = static_cast<uint32_t>(wg / groups);
    const uint32_t g = static_cast<uint32_t>(wg % groups);
    const uint32_t col = g * 128u + lane * 4u;
    const uint2 gv = *reinterpret_cast<const uint2*>(gate + static_cast<size_t>(m) * gate_stride + col);
    const uint2 uv = *reinterpret_cast<const uint2*>(up + static_cast<size_t>(m) * up_stride + col);
    auto sw = [](uint16_t gb, uint16_t ub) {
        const float gf = bf16_bits_to_f32_p(gb), uf = bf16_bits_to_f32_p(ub);
        if constexpr (BF16_MID) {
            const float act = bf16_bits_to_f32_p(f32_to_bf16_bits_p(gf / (1.0f + __expf(-gf))));
            return bf16_bits_to_f32_p(f32_to_bf16_bits_p(uf * act));
        } else {
            return bf16_bits_to_f32_p(f32_to_bf16_bits_p(uf * (gf / (1.0f + expf(-gf)))));
        }
    };
    quantize_store_group_p(
        sw(static_cast<uint16_t>(gv.x & 0xFFFFu), static_cast<uint16_t>(uv.x & 0xFFFFu)),
        sw(static_cast<uint16_t>(gv.x >> 16u), static_cast<uint16_t>(uv.x >> 16u)),
        sw(static_cast<uint16_t>(gv.y & 0xFFFFu), static_cast<uint16_t>(uv.y & 0xFFFFu)),
        sw(static_cast<uint16_t>(gv.y >> 16u), static_cast<uint16_t>(uv.y >> 16u)),
        suh + col,
        codes + static_cast<size_t>(m) * code_stride + col,
        scales + static_cast<size_t>(m) * scale_stride_f + g,
        lane);
}

template <int PLANES, bool HAS_RESIDUAL, bool ZERO_OFFSET = false>
__global__ void __launch_bounds__(256) exl3_mul24_norm_rotate_multi_kernel(
    const uint16_t* a, uint32_t a_stride,
    const uint16_t* b, uint32_t b_stride,
    uint16_t* residual, uint32_t res_stride,
    const uint16_t* __restrict__ weight, float eps,
    const uint16_t* __restrict__ suh0, int8_t* __restrict__ codes0, float* __restrict__ scales0,
    const uint16_t* __restrict__ suh1, int8_t* __restrict__ codes1, float* __restrict__ scales1,
    const uint16_t* __restrict__ suh2, int8_t* __restrict__ codes2, float* __restrict__ scales2,
    const uint16_t* __restrict__ suh3, int8_t* __restrict__ codes3, float* __restrict__ scales3,
    uint32_t k, uint32_t code_stride, uint32_t scale_stride_f,
    uint32_t* __restrict__ reset_ctl, uint32_t reset_words,
    uint16_t* __restrict__ norm_out, uint32_t norm_stride) {
    reset_ctl_if_first_block(reset_ctl, reset_words);
    __shared__ __align__(16) uint16_t s_x[8192];
    __shared__ float s_sums[8];
    const uint32_t m = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5u;
    const uint16_t* const a_row = a + static_cast<size_t>(m) * a_stride;
    const uint16_t* const b_row = HAS_RESIDUAL ? (b + static_cast<size_t>(m) * b_stride) : nullptr;
    uint16_t* const r_row = (HAS_RESIDUAL && residual) ? (residual + static_cast<size_t>(m) * res_stride) : nullptr;
    float sum0 = 0.0f, sum1 = 0.0f;
    for (uint32_t base = tid * 4u; base < k; base += 1024u) {
        const uint2 xa = *reinterpret_cast<const uint2*>(a_row + base);
        uint2 xr;
        if constexpr (HAS_RESIDUAL) {
            const uint2 xb = *reinterpret_cast<const uint2*>(b_row + base);
            const uint16_t r0 = f32_to_bf16_bits_p(bf16_bits_to_f32_p(xa.x & 0xFFFFu) + bf16_bits_to_f32_p(xb.x & 0xFFFFu));
            const uint16_t r1 = f32_to_bf16_bits_p(bf16_bits_to_f32_p(xa.x >> 16u) + bf16_bits_to_f32_p(xb.x >> 16u));
            const uint16_t r2 = f32_to_bf16_bits_p(bf16_bits_to_f32_p(xa.y & 0xFFFFu) + bf16_bits_to_f32_p(xb.y & 0xFFFFu));
            const uint16_t r3 = f32_to_bf16_bits_p(bf16_bits_to_f32_p(xa.y >> 16u) + bf16_bits_to_f32_p(xb.y >> 16u));
            xr = make_uint2(static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u),
                            static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16u));
            if (r_row) *reinterpret_cast<uint2*>(r_row + base) = xr;
        } else {
            xr = xa;
        }
        *reinterpret_cast<uint2*>(s_x + base) = xr;
        const float f0 = bf16_bits_to_f32_p(xr.x & 0xFFFFu);
        const float f1 = bf16_bits_to_f32_p(xr.x >> 16u);
        const float f2 = bf16_bits_to_f32_p(xr.y & 0xFFFFu);
        const float f3 = bf16_bits_to_f32_p(xr.y >> 16u);
        sum0 += f0 * f0 + f2 * f2;
        sum1 += f1 * f1 + f3 * f3;
    }
    float total = sum0 + sum1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) total += __shfl_xor(total, off, 32);
    if (lane == 0u) s_sums[wave] = total;
    __syncthreads();
    if (wave == 0u) {
        float bs = lane < 8u ? s_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) bs += __shfl_xor(bs, off, 32);
        if (lane == 0u) s_sums[0] = rsqrtf(bs / static_cast<float>(k) + eps);
    }
    __syncthreads();
    const float inv = s_sums[0];
    for (uint32_t base = tid * 4u; base < k; base += 1024u) {
        const uint2 xr = *reinterpret_cast<const uint2*>(s_x + base);
        const uint2 wt = *reinterpret_cast<const uint2*>(weight + base);
        auto norm_one = [&](uint16_t xb, uint16_t wb) -> uint16_t {
            if constexpr (ZERO_OFFSET) {
                const float nr = bf16_bits_to_f32_p(f32_to_bf16_bits_p(bf16_bits_to_f32_p(xb) * inv));
                return f32_to_bf16_bits_p(nr * bf16_bits_to_f32_p(wb));
            } else {
                return f32_to_bf16_bits_p(bf16_bits_to_f32_p(xb) * inv * (1.0f + bf16_bits_to_f32_p(wb)));
            }
        };
        const uint16_t y0 = norm_one(static_cast<uint16_t>(xr.x & 0xFFFFu), static_cast<uint16_t>(wt.x & 0xFFFFu));
        const uint16_t y1 = norm_one(static_cast<uint16_t>(xr.x >> 16u), static_cast<uint16_t>(wt.x >> 16u));
        const uint16_t y2 = norm_one(static_cast<uint16_t>(xr.y & 0xFFFFu), static_cast<uint16_t>(wt.y & 0xFFFFu));
        const uint16_t y3 = norm_one(static_cast<uint16_t>(xr.y >> 16u), static_cast<uint16_t>(wt.y >> 16u));
        const uint2 yv = make_uint2(
            static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16u),
            static_cast<uint32_t>(y2) | (static_cast<uint32_t>(y3) << 16u));
        *reinterpret_cast<uint2*>(s_x + base) = yv;
        if (norm_out != nullptr)
            *reinterpret_cast<uint2*>(norm_out + static_cast<size_t>(m) * norm_stride + base) = yv;
    }
    __syncthreads();
    const uint32_t groups = k / 128u;
    for (uint32_t g = wave; g < groups; g += 8u) {
        const uint32_t col = g * 128u + lane * 4u;
        const uint2 xv = *reinterpret_cast<const uint2*>(s_x + col);
        const float v0 = bf16_bits_to_f32_p(xv.x & 0xFFFFu);
        const float v1 = bf16_bits_to_f32_p(xv.x >> 16u);
        const float v2 = bf16_bits_to_f32_p(xv.y & 0xFFFFu);
        const float v3 = bf16_bits_to_f32_p(xv.y >> 16u);
        quantize_store_group_p(v0, v1, v2, v3, suh0 + col,
            codes0 + static_cast<size_t>(m) * code_stride + col,
            scales0 + static_cast<size_t>(m) * scale_stride_f + g, lane);
        if constexpr (PLANES >= 2)
            quantize_store_group_p(v0, v1, v2, v3, suh1 + col,
                codes1 + static_cast<size_t>(m) * code_stride + col,
                scales1 + static_cast<size_t>(m) * scale_stride_f + g, lane);
        if constexpr (PLANES >= 3)
            quantize_store_group_p(v0, v1, v2, v3, suh2 + col,
                codes2 + static_cast<size_t>(m) * code_stride + col,
                scales2 + static_cast<size_t>(m) * scale_stride_f + g, lane);
        if constexpr (PLANES >= 4)
            quantize_store_group_p(v0, v1, v2, v3, suh3 + col,
                codes3 + static_cast<size_t>(m) * code_stride + col,
                scales3 + static_cast<size_t>(m) * scale_stride_f + g, lane);
    }
}

template <int PLANES>
__global__ void __launch_bounds__(256) exl3_mul24_post_norm_res_pre_norm_rotate_multi_kernel(
    const uint16_t* __restrict__ a, uint32_t a_stride,
    const uint16_t* __restrict__ b_raw, uint32_t b_stride,
    uint16_t* __restrict__ residual, uint32_t res_stride,
    const uint16_t* __restrict__ post_weight, float post_eps,
    const uint16_t* __restrict__ pre_weight, float pre_eps,
    const uint16_t* __restrict__ suh0, int8_t* __restrict__ codes0, float* __restrict__ scales0,
    const uint16_t* __restrict__ suh1, int8_t* __restrict__ codes1, float* __restrict__ scales1,
    const uint16_t* __restrict__ suh2, int8_t* __restrict__ codes2, float* __restrict__ scales2,
    const uint16_t* __restrict__ suh3, int8_t* __restrict__ codes3, float* __restrict__ scales3,
    uint32_t k, uint32_t code_stride, uint32_t scale_stride_f,
    uint32_t* __restrict__ reset_ctl, uint32_t reset_words) {
    reset_ctl_if_first_block(reset_ctl, reset_words);
    __shared__ __align__(16) uint16_t s_x[8192];
    __shared__ float s_sums[8];
    const uint32_t m = blockIdx.x, tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5u;
    const uint16_t* const a_row = a + static_cast<size_t>(m) * a_stride;
    const uint16_t* const b_row = b_raw + static_cast<size_t>(m) * b_stride;
    uint16_t* const r_row = residual ? (residual + static_cast<size_t>(m) * res_stride) : nullptr;

    float bsum0 = 0.0f, bsum1 = 0.0f;
    for (uint32_t base = tid * 4u; base < k; base += 1024u) {
        const uint2 xb = *reinterpret_cast<const uint2*>(b_row + base);
        *reinterpret_cast<uint2*>(s_x + base) = xb;
        const float f0 = bf16_bits_to_f32_p(xb.x & 0xFFFFu);
        const float f1 = bf16_bits_to_f32_p(xb.x >> 16u);
        const float f2 = bf16_bits_to_f32_p(xb.y & 0xFFFFu);
        const float f3 = bf16_bits_to_f32_p(xb.y >> 16u);
        bsum0 += f0 * f0 + f2 * f2;
        bsum1 += f1 * f1 + f3 * f3;
    }
    float btot = bsum0 + bsum1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) btot += __shfl_xor(btot, off, 32);
    if (lane == 0u) s_sums[wave] = btot;
    __syncthreads();
    if (wave == 0u) {
        float bs = lane < 8u ? s_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) bs += __shfl_xor(bs, off, 32);
        if (lane == 0u) s_sums[0] = rsqrtf(bs / static_cast<float>(k) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_sums[0];

    float rsum0 = 0.0f, rsum1 = 0.0f;
    for (uint32_t base = tid * 4u; base < k; base += 1024u) {
        const uint2 xb = *reinterpret_cast<const uint2*>(s_x + base);
        const uint2 pw = *reinterpret_cast<const uint2*>(post_weight + base);
        const uint2 xa = *reinterpret_cast<const uint2*>(a_row + base);
        auto post_add = [&](uint16_t ab, uint16_t bb, uint16_t wb) -> uint16_t {
            const uint16_t pb = f32_to_bf16_bits_p(
                bf16_bits_to_f32_p(bb) * inv_post * (1.0f + bf16_bits_to_f32_p(wb)));
            return f32_to_bf16_bits_p(bf16_bits_to_f32_p(ab) + bf16_bits_to_f32_p(pb));
        };
        const uint16_t r0 = post_add(xa.x & 0xFFFFu, xb.x & 0xFFFFu, pw.x & 0xFFFFu);
        const uint16_t r1 = post_add(xa.x >> 16u, xb.x >> 16u, pw.x >> 16u);
        const uint16_t r2 = post_add(xa.y & 0xFFFFu, xb.y & 0xFFFFu, pw.y & 0xFFFFu);
        const uint16_t r3 = post_add(xa.y >> 16u, xb.y >> 16u, pw.y >> 16u);
        const uint2 xr = make_uint2(
            static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u),
            static_cast<uint32_t>(r2) | (static_cast<uint32_t>(r3) << 16u));
        if (r_row) *reinterpret_cast<uint2*>(r_row + base) = xr;
        *reinterpret_cast<uint2*>(s_x + base) = xr;
        const float f0 = bf16_bits_to_f32_p(r0);
        const float f1 = bf16_bits_to_f32_p(r1);
        const float f2 = bf16_bits_to_f32_p(r2);
        const float f3 = bf16_bits_to_f32_p(r3);
        rsum0 += f0 * f0 + f2 * f2;
        rsum1 += f1 * f1 + f3 * f3;
    }
    float rtot = rsum0 + rsum1;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) rtot += __shfl_xor(rtot, off, 32);
    if (lane == 0u) s_sums[wave] = rtot;
    __syncthreads();
    if (wave == 0u) {
        float rs = lane < 8u ? s_sums[lane] : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) rs += __shfl_xor(rs, off, 32);
        if (lane == 0u) s_sums[0] = rsqrtf(rs / static_cast<float>(k) + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_sums[0];

    for (uint32_t base = tid * 4u; base < k; base += 1024u) {
        const uint2 xr = *reinterpret_cast<const uint2*>(s_x + base);
        const uint2 wt = *reinterpret_cast<const uint2*>(pre_weight + base);
        auto norm_one = [&](uint16_t xb, uint16_t wb) -> uint16_t {
            return f32_to_bf16_bits_p(bf16_bits_to_f32_p(xb) * inv_pre * (1.0f + bf16_bits_to_f32_p(wb)));
        };
        const uint16_t y0 = norm_one(static_cast<uint16_t>(xr.x & 0xFFFFu), static_cast<uint16_t>(wt.x & 0xFFFFu));
        const uint16_t y1 = norm_one(static_cast<uint16_t>(xr.x >> 16u), static_cast<uint16_t>(wt.x >> 16u));
        const uint16_t y2 = norm_one(static_cast<uint16_t>(xr.y & 0xFFFFu), static_cast<uint16_t>(wt.y & 0xFFFFu));
        const uint16_t y3 = norm_one(static_cast<uint16_t>(xr.y >> 16u), static_cast<uint16_t>(wt.y >> 16u));
        *reinterpret_cast<uint2*>(s_x + base) = make_uint2(
            static_cast<uint32_t>(y0) | (static_cast<uint32_t>(y1) << 16u),
            static_cast<uint32_t>(y2) | (static_cast<uint32_t>(y3) << 16u));
    }
    __syncthreads();
    const uint32_t groups = k / 128u;
    for (uint32_t g = wave; g < groups; g += 8u) {
        const uint32_t col = g * 128u + lane * 4u;
        const uint2 xv = *reinterpret_cast<const uint2*>(s_x + col);
        const float v0 = bf16_bits_to_f32_p(xv.x & 0xFFFFu);
        const float v1 = bf16_bits_to_f32_p(xv.x >> 16u);
        const float v2 = bf16_bits_to_f32_p(xv.y & 0xFFFFu);
        const float v3 = bf16_bits_to_f32_p(xv.y >> 16u);
        quantize_store_group_p(v0, v1, v2, v3, suh0 + col,
            codes0 + static_cast<size_t>(m) * code_stride + col,
            scales0 + static_cast<size_t>(m) * scale_stride_f + g, lane);
        if constexpr (PLANES >= 2)
            quantize_store_group_p(v0, v1, v2, v3, suh1 + col,
                codes1 + static_cast<size_t>(m) * code_stride + col,
                scales1 + static_cast<size_t>(m) * scale_stride_f + g, lane);
        if constexpr (PLANES >= 3)
            quantize_store_group_p(v0, v1, v2, v3, suh2 + col,
                codes2 + static_cast<size_t>(m) * code_stride + col,
                scales2 + static_cast<size_t>(m) * scale_stride_f + g, lane);
        if constexpr (PLANES >= 4)
            quantize_store_group_p(v0, v1, v2, v3, suh3 + col,
                codes3 + static_cast<size_t>(m) * code_stride + col,
                scales3 + static_cast<size_t>(m) * scale_stride_f + g, lane);
    }
}

template <bool kSigmoidGate>
__global__ void __launch_bounds__(256) exl3_mul24_gdn_norm_gate_rotate_f4_kernel(
    const float* __restrict__ input, uint32_t in_stride,
    const uint16_t* __restrict__ weight,
    const uint16_t* __restrict__ gate, uint32_t gate_stride,
    const uint16_t* __restrict__ suh,
    int8_t* __restrict__ codes, uint32_t code_stride,
    float* __restrict__ scales, uint32_t scale_stride_f,
    float eps, uint32_t rows, uint32_t groups, uint32_t* __restrict__ reset_ctl, uint32_t reset_words) {
    reset_ctl_if_first_block(reset_ctl, reset_words);
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const size_t wg = static_cast<size_t>(blockIdx.x) * 8u + wave;
    if (wg >= static_cast<size_t>(rows) * groups) return;
    const uint32_t m = static_cast<uint32_t>(wg / groups);
    const uint32_t g = static_cast<uint32_t>(wg % groups);
    const uint32_t col = g * 128u + lane * 4u;
    const float4 xv = *reinterpret_cast<const float4*>(input + static_cast<size_t>(m) * in_stride + col);
    const float inv = detail::rms_wave_inverse_128({xv.x, xv.y, xv.z, xv.w}, eps);
    const uint2 wt = *reinterpret_cast<const uint2*>(weight + lane * 4u);
    const uint2 gt = *reinterpret_cast<const uint2*>(gate + static_cast<size_t>(m) * gate_stride + col);
    auto fn = [&](float xval, uint16_t wb, uint16_t gb) {
        const float rounded = bf16_bits_to_f32_p(f32_to_bf16_bits_p(xval * inv));
        const float norm = rounded * bf16_bits_to_f32_p(wb);
        const float z = bf16_bits_to_f32_p(gb);
        const float gval = kSigmoidGate ? (1.0f / (1.0f + __expf(-z))) : (z / (1.0f + expf(-z)));
        return bf16_bits_to_f32_p(f32_to_bf16_bits_p(norm * gval));
    };
    quantize_store_group_p(
        fn(xv.x, wt.x & 0xFFFFu, gt.x & 0xFFFFu),
        fn(xv.y, wt.x >> 16u, gt.x >> 16u),
        fn(xv.z, wt.y & 0xFFFFu, gt.y & 0xFFFFu),
        fn(xv.w, wt.y >> 16u, gt.y >> 16u),
        suh + col,
        codes + static_cast<size_t>(m) * code_stride + col,
        scales + static_cast<size_t>(m) * scale_stride_f + g,
        lane);
}

__global__ void __launch_bounds__(256) exl3_mul24_attn_sigmoid_mul_rotate_f4_kernel(
    const float* __restrict__ attn_out, uint32_t attn_stride,
    const uint16_t* __restrict__ gate, uint32_t gate_stride,
    const uint16_t* __restrict__ suh,
    int8_t* __restrict__ codes, uint32_t code_stride,
    float* __restrict__ scales, uint32_t scale_stride_f,
    uint32_t rows, uint32_t groups, uint32_t* __restrict__ reset_ctl, uint32_t reset_words) {
    reset_ctl_if_first_block(reset_ctl, reset_words);
    const uint32_t wave = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const size_t wg = static_cast<size_t>(blockIdx.x) * 8u + wave;
    if (wg >= static_cast<size_t>(rows) * groups) return;
    const uint32_t m = static_cast<uint32_t>(wg / groups);
    const uint32_t g = static_cast<uint32_t>(wg % groups);
    const uint32_t col = g * 128u + lane * 4u;
    const float4 av = *reinterpret_cast<const float4*>(attn_out + static_cast<size_t>(m) * attn_stride + col);
    const uint2 gt = *reinterpret_cast<const uint2*>(gate + static_cast<size_t>(m) * gate_stride + col);
    auto fn = [&](float aval, uint16_t gb) {
        const float gf = bf16_bits_to_f32_p(gb);
        const float sig = 1.0f / (1.0f + __expf(-gf));
        return bf16_bits_to_f32_p(f32_to_bf16_bits_p(aval * sig));
    };
    quantize_store_group_p(
        fn(av.x, gt.x & 0xFFFFu), fn(av.y, gt.x >> 16u),
        fn(av.z, gt.y & 0xFFFFu), fn(av.w, gt.y >> 16u),
        suh + col,
        codes + static_cast<size_t>(m) * code_stride + col,
        scales + static_cast<size_t>(m) * scale_stride_f + g,
        lane);
}

}

hipError_t launch_exl3_mul24_rotate_quantize_fast(
    const ::shelf::bf16_t* input, uint32_t input_row_stride, const uint16_t* suh, int8_t* codes,
    float* scales, uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl, uint32_t reset_ctl_words) {
    if (rows == 0u) return hipSuccess;
    if (!input || !suh || !codes || !scales || k == 0u || (k % kBlock) != 0u ||
        input_row_stride < k || (input_row_stride % 4u) != 0u || code_row_stride_bytes < k || (code_row_stride_bytes % 4u) != 0u ||
        scale_row_stride_bytes / 4u < k / kBlock || (scale_row_stride_bytes % 4u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t groups = k / kBlock;
    const size_t total = static_cast<size_t>(rows) * groups;
    producer_f4_detail::exl3_mul24_rotate_quantize_fast_f4_kernel<<<(total + 7u) / 8u, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(input), input_row_stride, suh, codes,
        code_row_stride_bytes, scales, scale_row_stride_bytes / 4u, rows, groups, reset_ctl, reset_ctl_words);
    return hipGetLastError();
}

hipError_t launch_exl3_swiglu_rotate_quantize_f4(
    const ::shelf::bf16_t* gate, uint32_t gate_stride,
    const ::shelf::bf16_t* up, uint32_t up_stride,
    const uint16_t* suh, int8_t* codes, float* scales,
    uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, bool bf16_intermediate, hipStream_t stream,
    uint32_t* reset_ctl, uint32_t reset_ctl_words) {
    if (rows == 0u) return hipSuccess;
    if (!gate || !up || !suh || !codes || !scales || k == 0u || (k % kBlock) != 0u ||
        gate_stride < k || (gate_stride % 4u) != 0u || up_stride < k || (up_stride % 4u) != 0u ||
        code_row_stride_bytes < k || (code_row_stride_bytes % 4u) != 0u ||
        scale_row_stride_bytes / 4u < k / kBlock || (scale_row_stride_bytes % 4u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t groups = k / kBlock;
    const size_t total = static_cast<size_t>(rows) * groups;
    const uint32_t grid = static_cast<uint32_t>((total + 7u) / 8u);
    if (bf16_intermediate) {
        producer_f4_detail::exl3_mul24_swiglu_rotate_f4_kernel<true><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(gate), gate_stride,
            reinterpret_cast<const uint16_t*>(up), up_stride, suh, codes,
            code_row_stride_bytes, scales, scale_row_stride_bytes / 4u, rows, groups, reset_ctl, reset_ctl_words);
    } else {
        producer_f4_detail::exl3_mul24_swiglu_rotate_f4_kernel<false><<<grid, 256, 0, stream>>>(
            reinterpret_cast<const uint16_t*>(gate), gate_stride,
            reinterpret_cast<const uint16_t*>(up), up_stride, suh, codes,
            code_row_stride_bytes, scales, scale_row_stride_bytes / 4u, rows, groups, reset_ctl, reset_ctl_words);
    }
    return hipGetLastError();
}

hipError_t launch_exl3_norm_rotate_quantize_multi(
    const ::shelf::bf16_t* a, uint32_t a_stride,
    const ::shelf::bf16_t* b, uint32_t b_stride,
    ::shelf::bf16_t* residual, uint32_t residual_stride,
    const ::shelf::bf16_t* weight, float eps,
    const Exl3MultiRotatePlane* planes, uint32_t plane_count,
    uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl, uint32_t reset_ctl_words,
    ::shelf::bf16_t* norm_out, uint32_t norm_out_stride,
    bool zero_offset) {
    if (rows == 0u) return hipSuccess;
    if (!a || !weight || !planes || plane_count == 0u || plane_count > 4u ||
        k == 0u || k > 8192u || (k % kBlock) != 0u ||
        a_stride < k || (a_stride % 4u) != 0u || (b != nullptr && (b_stride < k || (b_stride % 4u) != 0u)) ||
        (residual != nullptr && (residual_stride < k || (residual_stride % 4u) != 0u)) ||
        (norm_out != nullptr && (norm_out_stride < k || (norm_out_stride % 4u) != 0u)) ||
        code_row_stride_bytes < k || (code_row_stride_bytes % 4u) != 0u ||
        scale_row_stride_bytes / 4u < k / kBlock || (scale_row_stride_bytes % 4u) != 0u)
        return hipErrorInvalidValue;
    for (uint32_t p = 0u; p < plane_count; ++p)
        if (!planes[p].suh || !planes[p].codes || !planes[p].scales) return hipErrorInvalidValue;
    const uint16_t* s0 = planes[0].suh;
    int8_t* c0 = planes[0].codes;
    float* sc0 = planes[0].scales;
    const uint16_t* s1 = plane_count > 1u ? planes[1].suh : nullptr;
    int8_t* c1 = plane_count > 1u ? planes[1].codes : nullptr;
    float* sc1 = plane_count > 1u ? planes[1].scales : nullptr;
    const uint16_t* s2 = plane_count > 2u ? planes[2].suh : nullptr;
    int8_t* c2 = plane_count > 2u ? planes[2].codes : nullptr;
    float* sc2 = plane_count > 2u ? planes[2].scales : nullptr;
    const uint16_t* s3 = plane_count > 3u ? planes[3].suh : nullptr;
    int8_t* c3 = plane_count > 3u ? planes[3].codes : nullptr;
    float* sc3 = plane_count > 3u ? planes[3].scales : nullptr;
    const uint32_t ss_f = scale_row_stride_bytes / 4u;
    const uint16_t* a16 = reinterpret_cast<const uint16_t*>(a);
    const uint16_t* b16 = reinterpret_cast<const uint16_t*>(b);
    uint16_t* r16 = reinterpret_cast<uint16_t*>(residual);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(weight);
    uint16_t* no16 = reinterpret_cast<uint16_t*>(norm_out);
    auto dispatch = [&]<bool HAS_RES, bool ZERO_OFF>() {
        if (plane_count == 1u)
            producer_f4_detail::exl3_mul24_norm_rotate_multi_kernel<1, HAS_RES, ZERO_OFF><<<rows, 256, 0, stream>>>(
                a16, a_stride, b16, b_stride, r16, residual_stride, w16, eps,
                s0, c0, sc0, s1, c1, sc1, s2, c2, sc2, s3, c3, sc3, k, code_row_stride_bytes, ss_f, reset_ctl, reset_ctl_words, no16, norm_out_stride);
        else if (plane_count == 2u)
            producer_f4_detail::exl3_mul24_norm_rotate_multi_kernel<2, HAS_RES, ZERO_OFF><<<rows, 256, 0, stream>>>(
                a16, a_stride, b16, b_stride, r16, residual_stride, w16, eps,
                s0, c0, sc0, s1, c1, sc1, s2, c2, sc2, s3, c3, sc3, k, code_row_stride_bytes, ss_f, reset_ctl, reset_ctl_words, no16, norm_out_stride);
        else if (plane_count == 3u)
            producer_f4_detail::exl3_mul24_norm_rotate_multi_kernel<3, HAS_RES, ZERO_OFF><<<rows, 256, 0, stream>>>(
                a16, a_stride, b16, b_stride, r16, residual_stride, w16, eps,
                s0, c0, sc0, s1, c1, sc1, s2, c2, sc2, s3, c3, sc3, k, code_row_stride_bytes, ss_f, reset_ctl, reset_ctl_words, no16, norm_out_stride);
        else
            producer_f4_detail::exl3_mul24_norm_rotate_multi_kernel<4, HAS_RES, ZERO_OFF><<<rows, 256, 0, stream>>>(
                a16, a_stride, b16, b_stride, r16, residual_stride, w16, eps,
                s0, c0, sc0, s1, c1, sc1, s2, c2, sc2, s3, c3, sc3, k, code_row_stride_bytes, ss_f, reset_ctl, reset_ctl_words, no16, norm_out_stride);
    };
    if (b != nullptr) {
        if (zero_offset) dispatch.template operator()<true, true>();
        else dispatch.template operator()<true, false>();
    } else {
        if (zero_offset) dispatch.template operator()<false, true>();
        else dispatch.template operator()<false, false>();
    }
    return hipGetLastError();
}

hipError_t launch_exl3_post_norm_res_pre_norm_rotate_multi(
    const ::shelf::bf16_t* a, uint32_t a_stride,
    const ::shelf::bf16_t* b_raw, uint32_t b_stride,
    ::shelf::bf16_t* residual, uint32_t residual_stride,
    const ::shelf::bf16_t* post_weight, float post_eps,
    const ::shelf::bf16_t* pre_weight, float pre_eps,
    const Exl3MultiRotatePlane* planes, uint32_t plane_count,
    uint32_t rows, uint32_t k, uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl, uint32_t reset_ctl_words) {
    if (rows == 0u) return hipSuccess;
    if (!a || !b_raw || !post_weight || !pre_weight || !planes || plane_count == 0u || plane_count > 4u ||
        k == 0u || k > 8192u || (k % kBlock) != 0u ||
        a_stride < k || (a_stride % 4u) != 0u || b_stride < k || (b_stride % 4u) != 0u ||
        (residual != nullptr && (residual_stride < k || (residual_stride % 4u) != 0u)) ||
        code_row_stride_bytes < k || (code_row_stride_bytes % 4u) != 0u ||
        scale_row_stride_bytes / 4u < k / kBlock || (scale_row_stride_bytes % 4u) != 0u)
        return hipErrorInvalidValue;
    for (uint32_t p = 0u; p < plane_count; ++p)
        if (!planes[p].suh || !planes[p].codes || !planes[p].scales) return hipErrorInvalidValue;
    const uint16_t* s0 = planes[0].suh;
    int8_t* c0 = planes[0].codes;
    float* sc0 = planes[0].scales;
    const uint16_t* s1 = plane_count > 1u ? planes[1].suh : nullptr;
    int8_t* c1 = plane_count > 1u ? planes[1].codes : nullptr;
    float* sc1 = plane_count > 1u ? planes[1].scales : nullptr;
    const uint16_t* s2 = plane_count > 2u ? planes[2].suh : nullptr;
    int8_t* c2 = plane_count > 2u ? planes[2].codes : nullptr;
    float* sc2 = plane_count > 2u ? planes[2].scales : nullptr;
    const uint16_t* s3 = plane_count > 3u ? planes[3].suh : nullptr;
    int8_t* c3 = plane_count > 3u ? planes[3].codes : nullptr;
    float* sc3 = plane_count > 3u ? planes[3].scales : nullptr;
    const uint32_t ss_f = scale_row_stride_bytes / 4u;
    const uint16_t* a16 = reinterpret_cast<const uint16_t*>(a);
    const uint16_t* b16 = reinterpret_cast<const uint16_t*>(b_raw);
    uint16_t* r16 = reinterpret_cast<uint16_t*>(residual);
    const uint16_t* pw16 = reinterpret_cast<const uint16_t*>(post_weight);
    const uint16_t* w16 = reinterpret_cast<const uint16_t*>(pre_weight);
    if (plane_count == 1u)
        producer_f4_detail::exl3_mul24_post_norm_res_pre_norm_rotate_multi_kernel<1><<<rows, 256, 0, stream>>>(
            a16, a_stride, b16, b_stride, r16, residual_stride, pw16, post_eps, w16, pre_eps,
            s0, c0, sc0, s1, c1, sc1, s2, c2, sc2, s3, c3, sc3, k, code_row_stride_bytes, ss_f, reset_ctl, reset_ctl_words);
    else if (plane_count == 2u)
        producer_f4_detail::exl3_mul24_post_norm_res_pre_norm_rotate_multi_kernel<2><<<rows, 256, 0, stream>>>(
            a16, a_stride, b16, b_stride, r16, residual_stride, pw16, post_eps, w16, pre_eps,
            s0, c0, sc0, s1, c1, sc1, s2, c2, sc2, s3, c3, sc3, k, code_row_stride_bytes, ss_f, reset_ctl, reset_ctl_words);
    else if (plane_count == 3u)
        producer_f4_detail::exl3_mul24_post_norm_res_pre_norm_rotate_multi_kernel<3><<<rows, 256, 0, stream>>>(
            a16, a_stride, b16, b_stride, r16, residual_stride, pw16, post_eps, w16, pre_eps,
            s0, c0, sc0, s1, c1, sc1, s2, c2, sc2, s3, c3, sc3, k, code_row_stride_bytes, ss_f, reset_ctl, reset_ctl_words);
    else
        producer_f4_detail::exl3_mul24_post_norm_res_pre_norm_rotate_multi_kernel<4><<<rows, 256, 0, stream>>>(
            a16, a_stride, b16, b_stride, r16, residual_stride, pw16, post_eps, w16, pre_eps,
            s0, c0, sc0, s1, c1, sc1, s2, c2, sc2, s3, c3, sc3, k, code_row_stride_bytes, ss_f, reset_ctl, reset_ctl_words);
    return hipGetLastError();
}

hipError_t launch_exl3_gdn_norm_gate_rotate_quantize_f4(
    const float* input, uint32_t input_stride,
    const ::shelf::bf16_t* weight, const ::shelf::bf16_t* gate, uint32_t gate_stride,
    const uint16_t* suh, int8_t* codes, float* scales, float eps,
    uint32_t rows, uint32_t k, uint32_t group_size,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl, uint32_t reset_ctl_words, bool sigmoid_gate) {
    if (rows == 0u) return hipSuccess;
    if (!input || !weight || !gate || !suh || !codes || !scales ||
        group_size != kBlock || k == 0u || (k % kBlock) != 0u ||
        input_stride < k || (input_stride % 4u) != 0u || gate_stride < k || (gate_stride % 4u) != 0u ||
        code_row_stride_bytes < k || (code_row_stride_bytes % 4u) != 0u ||
        scale_row_stride_bytes / 4u < k / kBlock || (scale_row_stride_bytes % 4u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t groups = k / kBlock;
    const size_t total = static_cast<size_t>(rows) * groups;
    if (sigmoid_gate) {
        producer_f4_detail::exl3_mul24_gdn_norm_gate_rotate_f4_kernel<true><<<(total + 7u) / 8u, 256, 0, stream>>>(
            input, input_stride, reinterpret_cast<const uint16_t*>(weight),
            reinterpret_cast<const uint16_t*>(gate), gate_stride, suh, codes,
            code_row_stride_bytes, scales, scale_row_stride_bytes / 4u, eps, rows, groups, reset_ctl, reset_ctl_words);
    } else {
        producer_f4_detail::exl3_mul24_gdn_norm_gate_rotate_f4_kernel<false><<<(total + 7u) / 8u, 256, 0, stream>>>(
            input, input_stride, reinterpret_cast<const uint16_t*>(weight),
            reinterpret_cast<const uint16_t*>(gate), gate_stride, suh, codes,
            code_row_stride_bytes, scales, scale_row_stride_bytes / 4u, eps, rows, groups, reset_ctl, reset_ctl_words);
    }
    return hipGetLastError();
}

hipError_t launch_exl3_attn_sigmoid_mul_rotate_quantize_f4(
    const float* attn_out, uint32_t attn_stride,
    const ::shelf::bf16_t* gate, uint32_t gate_stride,
    const uint16_t* suh, int8_t* codes, float* scales,
    uint32_t rows, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, hipStream_t stream,
    uint32_t* reset_ctl, uint32_t reset_ctl_words) {
    if (rows == 0u) return hipSuccess;
    if (!attn_out || !gate || !suh || !codes || !scales || k == 0u || (k % kBlock) != 0u ||
        attn_stride < k || (attn_stride % 4u) != 0u || gate_stride < k || (gate_stride % 4u) != 0u ||
        code_row_stride_bytes < k || (code_row_stride_bytes % 4u) != 0u ||
        scale_row_stride_bytes / 4u < k / kBlock || (scale_row_stride_bytes % 4u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t groups = k / kBlock;
    const size_t total = static_cast<size_t>(rows) * groups;
    producer_f4_detail::exl3_mul24_attn_sigmoid_mul_rotate_f4_kernel<<<(total + 7u) / 8u, 256, 0, stream>>>(
        attn_out, attn_stride, reinterpret_cast<const uint16_t*>(gate), gate_stride, suh, codes,
        code_row_stride_bytes, scales, scale_row_stride_bytes / 4u, rows, groups, reset_ctl, reset_ctl_words);
    return hipGetLastError();
}

}  // namespace shelf::kernel