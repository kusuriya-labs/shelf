#include <shelf/kernels/optimized/activation_quantize.h>
#include "detail/activation_quantize_device.h"
#include <shelf/quantization/codec/e4m3_detail.h>
#include <shelf/quantization/codec/e2m1_detail.h>
#include <shelf/quantization/fp8/fp8_frag.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstddef>

namespace shelf::kernel {

namespace {

constexpr uint32_t kThreadsPerRow = 256u;
constexpr uint32_t kMxfp4ThreadsPerRow = 256u;
constexpr uint32_t kMxfp4DecodeThreadsPerRow = 1024u;

__global__ void __launch_bounds__(kThreadsPerRow) activation_quantize_fp8_finegrained_kernel(
    const ::shelf::bf16_t* __restrict__ input,
    uint8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t k,
    const uint32_t k_padded,
    const uint32_t input_row_stride,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride,
    const int32_t* __restrict__ row_index) {
    constexpr uint32_t kGroup = 128u;
    constexpr uint32_t kElemsPerLane = kGroup / 32u;
    const uint32_t kWaves = blockDim.x >> 5u;
    const uint32_t m = blockIdx.x;
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const int32_t src = row_index != nullptr ? row_index[m] : static_cast<int32_t>(m);
    const __hip_bfloat16* xb = reinterpret_cast<const __hip_bfloat16*>(input) +
        static_cast<size_t>(src > 0 ? src : 0) * input_row_stride;
    uint8_t* crow = codes +
        static_cast<size_t>(m >> 4u) * (static_cast<size_t>(code_row_stride) * 16u);
    const uint32_t m_tile = m & 15u;
    float* row_scales = scales + static_cast<size_t>(m) * (scale_row_stride / 4u);
    const uint32_t groups = (k_padded + kGroup - 1u) / kGroup;

    if (src < 0) {
        for (uint32_t g = wave; g < groups; g += kWaves) {
            const uint32_t i0 = g * kGroup + lane * kElemsPerLane;
            if (i0 + kElemsPerLane <= k_padded) {
                const uint32_t off = (i0 >> 6u) * ::shelf::quantization::fp8::kFragBlockBytes +
                                     ::shelf::quantization::fp8::fp8_frag_offset(m_tile,
                                                                                i0 & 63u);
                *reinterpret_cast<uint32_t*>(crow + off) = 0u;
            }
            if (lane == 0u) row_scales[g] = 0.0f;
        }
        return;
    }

    for (uint32_t g = wave; g < groups; g += kWaves) {
        const uint32_t base = g * kGroup;
        const uint32_t i0 = base + lane * kElemsPerLane;
        const bool full4 = (i0 + kElemsPerLane <= k);
        uint64_t raw = 0u;
        if (full4)
            raw = *reinterpret_cast<const uint64_t*>(xb + i0);
        float peak = 0.0f;
        #pragma unroll
        for (uint32_t l = 0u; l < kElemsPerLane; ++l) {
            float v;
            if (full4) {
                const uint32_t word =
                    static_cast<uint32_t>((raw >> (16u * l)) & 0xffffu);
                v = __uint_as_float(word << 16);
            } else {
                v = (i0 + l < k) ? __bfloat162float(xb[i0 + l]) : 0.0f;
            }
            if (isfinite(v)) {
                const float av = std::fabs(v);
                if (av > peak) peak = av;
            }
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffULL, peak, off));
        const float scale = __shfl_sync(0xffffffffULL, peak, 0u);
        const float s = scale > 0.0f ? scale / 448.0f : 0.0f;
        const float inv = s > 0.0f ? 1.0f / s : 0.0f;
        if (lane == 0u) row_scales[g] = s;
        uint32_t packed = 0u;
        #pragma unroll
        for (uint32_t l = 0u; l < kElemsPerLane; ++l) {
            float v = 0.0f;
            if (i0 + l < k) {
                if (full4) {
                    const uint32_t word =
                        static_cast<uint32_t>((raw >> (16u * l)) & 0xffffu);
                    const float x = __uint_as_float(word << 16);
                    v = isfinite(x) ? x : 0.0f;
                } else {
                    const float x = __bfloat162float(xb[i0 + l]);
                    v = isfinite(x) ? x : 0.0f;
                }
            }
            const uint8_t c = s > 0.0f
                ? ::shelf::quantization::codec::device::e4m3_encode_u8(v * inv)
                : 0u;
            packed |= static_cast<uint32_t>(c) << (8u * l);
        }
        if (i0 + kElemsPerLane <= k_padded) {
            const uint32_t off = (i0 >> 6u) * ::shelf::quantization::fp8::kFragBlockBytes +
                                 ::shelf::quantization::fp8::fp8_frag_offset(m_tile, i0 & 63u);
            *reinterpret_cast<uint32_t*>(crow + off) = packed;
        }
    }
}


// Activation form for the MXFP4 W4A8 family: every 128 K group is quantized with an
// E8M0 scale (2^e, the smallest one whose 448 ceiling covers the group peak), then
// that exponent is folded into the E4M3 code relative to the row's maximum group
// exponent, so the GEMM applies no activation scale inside the K loop. The row
// reference 2^ref goes to scales[row * scale_stride_floats + 0]; the group codes are
// staged in LDS between the two sweeps, so global traffic stays one BF16 read and
// one code write per element, the same as the group quantizer. Design and
// measurements: docs/research/20261103/mxfp4_gate_a_prime.md sec.15-17.
template <uint32_t kThreads>
__global__ void __launch_bounds__(kThreads) activation_quantize_mxfp4_rowref_kernel(
    const ::shelf::bf16_t* __restrict__ input,
    uint8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t k,
    const uint32_t k_padded,
    const uint32_t input_row_stride,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride,
    const int32_t* __restrict__ row_index) {
    constexpr uint32_t kGroup = 128u;
    constexpr uint32_t kWaves = kThreads / 32u;
    constexpr uint32_t kElemsPerLane = kGroup / 32u;
    const uint32_t m = blockIdx.x;
    const int32_t src_row = row_index != nullptr ? row_index[m] : static_cast<int32_t>(m);
    const uint32_t wave = threadIdx.x >> 5u;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t groups = (k_padded + kGroup - 1u) / kGroup;
    const __hip_bfloat16* xb = reinterpret_cast<const __hip_bfloat16*>(input) +
        static_cast<size_t>(src_row > 0 ? src_row : 0) * input_row_stride;
    uint8_t* crow = codes +
        static_cast<size_t>(m >> 4u) * (static_cast<size_t>(code_row_stride) * 16u);
    const uint32_t m_tile = m & 15u;
    float* row_scales = scales + static_cast<size_t>(m) * (scale_row_stride / 4u);

    if (src_row < 0) {
        for (uint32_t g = wave; g < groups; g += kWaves) {
            const uint32_t i0 = g * kGroup + lane * kElemsPerLane;
            if (i0 < k_padded) {
                const uint32_t off = (i0 >> 6u) * ::shelf::quantization::fp8::kFragBlockBytes +
                                     ::shelf::quantization::fp8::fp8_frag_offset(m_tile, i0 & 63u);
                *reinterpret_cast<uint32_t*>(crow + off) = 0u;
            }
        }
        if (threadIdx.x == 0u) {
            row_scales[0] = 1.0f;
            for (uint32_t g = 1u; g < groups; ++g)
                row_scales[g] = 0.0f;
        }
        return;
    }

    // One packed dword per (group, lane): the four E4M3 codes that lane owns.
    extern __shared__ uint32_t lds[];
    uint32_t* s_pack = lds;
    int32_t* s_exp = reinterpret_cast<int32_t*>(lds + groups * 32u);
    int32_t* s_wmax = s_exp + groups;

    for (uint32_t g = wave; g < groups; g += kWaves) {
        const uint32_t i0 = g * kGroup + lane * kElemsPerLane;
        const bool full4 = (i0 + kElemsPerLane <= k);
        uint64_t raw = 0u;
        if (full4)
            raw = *reinterpret_cast<const uint64_t*>(xb + i0);
        float vals[kElemsPerLane];
        float peak = 0.0f;
        #pragma unroll
        for (uint32_t l = 0u; l < kElemsPerLane; ++l) {
            const uint32_t word = full4 ? static_cast<uint32_t>((raw >> (16u * l)) & 0xffffu)
                                        : (i0 + l < k ? __bfloat16_as_ushort(xb[i0 + l]) : 0u);
            const float v = __uint_as_float(word << 16);
            vals[l] = isfinite(v) ? v : 0.0f;
            const float av = std::fabs(vals[l]);
            if (av > peak)
                peak = av;
        }
        #pragma unroll
        for (uint32_t off = 16u; off > 0u; off >>= 1u)
            peak = fmaxf(peak, __shfl_xor_sync(0xffffffffULL, peak, off));
        peak = __shfl_sync(0xffffffffULL, peak, 0u);
        const int32_t e = ::shelf::quantization::codec::device::e8m0_exponent_for_peak(peak);
        const float inv = ::shelf::quantization::codec::device::pow2_f32(-e);
        uint32_t packed = 0u;
        #pragma unroll
        for (uint32_t l = 0u; l < kElemsPerLane; ++l)
            packed |= static_cast<uint32_t>(
                ::shelf::quantization::codec::device::e4m3_encode_u8(vals[l] * inv)) << (8u * l);
        s_pack[g * 32u + lane] = packed;
        if (lane == 0u)
            s_exp[g] = e;
    }
    __syncthreads();

    int32_t wmax = -127;
    for (uint32_t g = wave; g < groups; g += kWaves)
        if (s_exp[g] > wmax)
            wmax = s_exp[g];
    #pragma unroll
    for (uint32_t off = 16u; off > 0u; off >>= 1u) {
        const int32_t other = __shfl_xor_sync(0xffffffffULL, wmax, off);
        if (other > wmax)
            wmax = other;
    }
    if (lane == 0u)
        s_wmax[wave] = wmax;
    __syncthreads();
    int32_t ref = -127;
    #pragma unroll
    for (uint32_t w = 0u; w < kWaves; ++w)
        if (s_wmax[w] > ref)
            ref = s_wmax[w];

    if (threadIdx.x == 0u) {
        row_scales[0] = ::shelf::quantization::codec::device::pow2_f32(ref);
        for (uint32_t g = 1u; g < groups; ++g)
            row_scales[g] = 0.0f;
    }

    for (uint32_t g = wave; g < groups; g += kWaves) {
        const uint32_t i0 = g * kGroup + lane * kElemsPerLane;
        const uint32_t packed = s_pack[g * 32u + lane];
        const int32_t d = ref - s_exp[g];
        uint32_t out = 0u;
        if (d <= 120) {
            const float fold = ::shelf::quantization::codec::device::pow2_f32(-d);
            #pragma unroll
            for (uint32_t l = 0u; l < kElemsPerLane; ++l) {
                const uint8_t c = static_cast<uint8_t>((packed >> (8u * l)) & 0xffu);
                const float folded = ::shelf::quantization::codec::device::e4m3_decode_f32(c) * fold;
                out |= static_cast<uint32_t>(
                    ::shelf::quantization::codec::device::e4m3_encode_u8(folded)) << (8u * l);
            }
        }
        if (i0 + kElemsPerLane <= k_padded) {
            const uint32_t off = (i0 >> 6u) * ::shelf::quantization::fp8::kFragBlockBytes +
                                 ::shelf::quantization::fp8::fp8_frag_offset(m_tile, i0 & 63u);
            *reinterpret_cast<uint32_t*>(crow + off) = out;
        }
    }
}

template <uint32_t K, uint32_t KP>
__global__ void __launch_bounds__(kThreadsPerRow)
activation_quantize_fp8_finegrained_vec_kernel(
    const ::shelf::bf16_t* __restrict__ input,
    uint8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t input_row_stride,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride) {
    detail::activation_quantize_fp8_finegrained_vec_row_body<K, KP>(
        input, codes, scales, blockIdx.x, input_row_stride, code_row_stride,
        scale_row_stride);
}

__global__ __launch_bounds__(kThreadsPerRow) void activation_quantize_fp8_pertoken_kernel(
    const ::shelf::bf16_t* __restrict__ input,
    uint8_t* __restrict__ codes,
    float* __restrict__ scales,
    const uint32_t rows,
    const uint32_t padded_rows,
    const uint32_t k,
    const uint32_t input_row_stride,
    const uint32_t code_row_stride,
    const uint32_t scale_row_stride) {
    const uint32_t row = blockIdx.x;
    if (row >= padded_rows) return;
    __shared__ float scratch[kThreadsPerRow];
    const bool valid = row < rows;

    float scale = 1.0f;
    const ::shelf::bf16_t* input_row =
        valid ? input + static_cast<std::uint64_t>(row) * input_row_stride : nullptr;
    if (valid) {
        float amax = 0.0f;
        for (uint32_t i = threadIdx.x; i < k; i += blockDim.x)
            amax = fmaxf(amax, fabsf(__bfloat162float(
                                   reinterpret_cast<const __hip_bfloat16*>(input_row)[i])));
        scratch[threadIdx.x] = amax;
        __syncthreads();
        for (uint32_t stride = kThreadsPerRow / 2u; stride > 0u; stride >>= 1u) {
            if (threadIdx.x < stride)
                scratch[threadIdx.x] =
                    fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + stride]);
            __syncthreads();
        }
        scale = scratch[0] > 0.0f ? scratch[0] / 448.0f : 1.0f;
    }
    if (threadIdx.x == 0u) {
        scales[static_cast<std::uint64_t>(row) * (scale_row_stride / sizeof(float))] =
            scale;
    }

    const std::uint64_t tile_base =
        static_cast<std::uint64_t>(row >> 4u) * code_row_stride * 16u;
    uint8_t* tile = codes + tile_base;
    const uint32_t tile_row = row & 15u;
    for (uint32_t i = threadIdx.x; i < k; i += blockDim.x) {
        const uint32_t k_block = i >> 6u;
        const std::size_t offset =
            static_cast<std::size_t>(k_block) *
                ::shelf::quantization::fp8::kFragBlockBytes +
            ::shelf::quantization::fp8::fp8_frag_offset(tile_row, i & 63u);
        tile[offset] =
            valid ? ::shelf::quantization::codec::device::e4m3_encode_u8(
                        __bfloat162float(
                            reinterpret_cast<const __hip_bfloat16*>(input_row)[i]) /
                        scale)
                  : 0u;
    }
}

}  // namespace

bool activation_quantize_fp8_finegrained_vec_supported(
    const ::shelf::bf16_t* input, const uint8_t* codes,
    uint32_t k, uint32_t k_padded, uint32_t input_row_stride) {
    if (k != k_padded || (k & 7u) != 0u)
        return false;
    if (k != 4096u && k != 5120u && k != 6144u && k != 12288u && k != 17408u && k != 8704u && k != 3072u)
        return false;
    if ((reinterpret_cast<uintptr_t>(input) & 15u) != 0u)
        return false;
    if ((reinterpret_cast<uintptr_t>(codes) & 7u) != 0u)
        return false;
    if ((input_row_stride & 7u) != 0u)
        return false;
    return true;
}

hipError_t launch_activation_quantize_mxfp4_rowref(
    const ::shelf::bf16_t* input,
    uint8_t* codes,
    float* scales,
    uint32_t rows,
    uint32_t k,
    uint32_t k_padded,
    uint32_t input_row_stride,
    uint32_t code_row_stride,
    uint32_t scale_row_stride,
    const int32_t* row_index,
    hipStream_t stream) {
    if (rows == 0u || k == 0u || k_padded < k)
        return hipErrorInvalidValue;
    if ((scale_row_stride % 4u) != 0u)
        return hipErrorInvalidValue;
    const uint32_t groups = (k_padded + 127u) / 128u;
    if (groups > 256u)
        return hipErrorNotSupported;
    const uint32_t lds_bytes = groups * 128u + groups * 4u + 8u * 4u;
    if (rows <= 32u) {
        activation_quantize_mxfp4_rowref_kernel<kMxfp4DecodeThreadsPerRow>
            <<<rows, kMxfp4DecodeThreadsPerRow, lds_bytes, stream>>>(
                input, codes, scales, k, k_padded, input_row_stride, code_row_stride,
                scale_row_stride, row_index);
    } else {
        activation_quantize_mxfp4_rowref_kernel<kMxfp4ThreadsPerRow>
            <<<rows, kMxfp4ThreadsPerRow, lds_bytes, stream>>>(
                input, codes, scales, k, k_padded, input_row_stride, code_row_stride,
                scale_row_stride, row_index);
    }
    return hipGetLastError();
}

hipError_t launch_activation_quantize_fp8_finegrained_generic(
    const ::shelf::bf16_t* input,
    uint8_t* codes,
    float* scales,
    uint32_t rows,
    uint32_t k,
    uint32_t k_padded,
    uint32_t input_row_stride,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    hipStream_t stream,
    const int32_t* row_index) {
    if (rows == 0 || k_padded == 0)
        return hipSuccess;
    if ((k_padded % ::shelf::quantization::fp8::kFragBlockK) != 0u ||
        (code_row_stride_bytes % ::shelf::quantization::fp8::kFragBlockK) != 0u)
        return hipErrorNotSupported;
    activation_quantize_fp8_finegrained_kernel<<<rows, kThreadsPerRow, 0, stream>>>(
        input, codes, scales, k, k_padded,
        input_row_stride, code_row_stride_bytes, scale_row_stride_bytes, row_index);
    return hipGetLastError();
}

extern "C" __global__ __launch_bounds__(256)
void shelf_activation_quantize_fp8_finegrained_k5120(
    ActivationQuantizeFp8FinegrainedK5120Args args);

hipError_t launch_activation_quantize_fp8_pertoken(
    const ::shelf::bf16_t* input,
    uint8_t* codes,
    float* scales,
    uint32_t rows,
    uint32_t padded_rows,
    uint32_t max_rows,
    uint32_t k,
    uint32_t input_row_stride,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    hipStream_t stream) {
    if (input == nullptr || codes == nullptr || scales == nullptr)
        return hipErrorInvalidValue;
    if (rows == 0u || padded_rows < rows || padded_rows > max_rows || k == 0u ||
        input_row_stride < k || code_row_stride_bytes < k ||
        scale_row_stride_bytes < sizeof(float) ||
        (code_row_stride_bytes % ::shelf::quantization::fp8::kFragBlockK) != 0u)
        return hipErrorInvalidValue;
    activation_quantize_fp8_pertoken_kernel<<<padded_rows, kThreadsPerRow, 0, stream>>>(
        input, codes, scales, rows, padded_rows, k, input_row_stride,
        code_row_stride_bytes, scale_row_stride_bytes);
    return hipGetLastError();
}

hipError_t launch_activation_quantize_fp8_finegrained(
    const ::shelf::bf16_t* input,
    uint8_t* codes,
    float* scales,
    uint32_t rows,
    uint32_t k,
    uint32_t k_padded,
    uint32_t input_row_stride,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    hipStream_t stream,
    bool* specialized,
    const int32_t* row_index) {
    if (specialized != nullptr) *specialized = false;
    if (rows == 0 || k_padded == 0)
        return hipSuccess;
    if ((k_padded % ::shelf::quantization::fp8::kFragBlockK) != 0u ||
        (code_row_stride_bytes % ::shelf::quantization::fp8::kFragBlockK) != 0u)
        return hipErrorNotSupported;
    if (row_index == nullptr &&
        activation_quantize_fp8_finegrained_vec_supported(input, codes, k, k_padded, input_row_stride)) {
        switch (k) {
            case 4096u:
                activation_quantize_fp8_finegrained_vec_kernel<4096u, 4096u>
                    <<<rows, kThreadsPerRow, 0, stream>>>(
                        input, codes, scales, input_row_stride,
                        code_row_stride_bytes, scale_row_stride_bytes);
                if (specialized != nullptr) *specialized = true;
                return hipGetLastError();
            case 5120u: {
                ActivationQuantizeFp8FinegrainedK5120Args k5120{};
                k5120.input = input;
                k5120.codes = codes;
                k5120.scales = scales;
                k5120.input_row_stride = input_row_stride;
                k5120.code_row_stride = code_row_stride_bytes;
                k5120.scale_row_stride = scale_row_stride_bytes;
                shelf_activation_quantize_fp8_finegrained_k5120
                    <<<rows, 256, 0, stream>>>(k5120);
                if (specialized != nullptr) *specialized = true;
                return hipGetLastError();
            }
            case 6144u:
                activation_quantize_fp8_finegrained_vec_kernel<6144u, 6144u>
                    <<<rows, kThreadsPerRow, 0, stream>>>(
                        input, codes, scales, input_row_stride,
                        code_row_stride_bytes, scale_row_stride_bytes);
                if (specialized != nullptr) *specialized = true;
                return hipGetLastError();
            case 12288u:
                activation_quantize_fp8_finegrained_vec_kernel<12288u, 12288u>
                    <<<rows, kThreadsPerRow, 0, stream>>>(
                        input, codes, scales, input_row_stride,
                        code_row_stride_bytes, scale_row_stride_bytes);
                if (specialized != nullptr) *specialized = true;
                return hipGetLastError();
            case 17408u:
                activation_quantize_fp8_finegrained_vec_kernel<17408u, 17408u>
                    <<<rows, kThreadsPerRow, 0, stream>>>(
                        input, codes, scales, input_row_stride,
                        code_row_stride_bytes, scale_row_stride_bytes);
                if (specialized != nullptr) *specialized = true;
                return hipGetLastError();
            case 8704u:
                activation_quantize_fp8_finegrained_vec_kernel<8704u, 8704u>
                    <<<rows, kThreadsPerRow, 0, stream>>>(
                        input, codes, scales, input_row_stride,
                        code_row_stride_bytes, scale_row_stride_bytes);
                if (specialized != nullptr) *specialized = true;
                return hipGetLastError();
            case 3072u:
                activation_quantize_fp8_finegrained_vec_kernel<3072u, 3072u>
                    <<<rows, kThreadsPerRow, 0, stream>>>(
                        input, codes, scales, input_row_stride,
                        code_row_stride_bytes, scale_row_stride_bytes);
                if (specialized != nullptr) *specialized = true;
                return hipGetLastError();
            default:
                break;
        }
    }
    return launch_activation_quantize_fp8_finegrained_generic(
        input, codes, scales, rows, k, k_padded,
        input_row_stride, code_row_stride_bytes, scale_row_stride_bytes, stream,
        row_index);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_activation_quantize_fp8_finegrained_k5120(
    ActivationQuantizeFp8FinegrainedK5120Args args) {
    detail::activation_quantize_fp8_finegrained_vec_row_body<5120u, 5120u>(
        reinterpret_cast<const ::shelf::bf16_t*>(args.input),
        reinterpret_cast<uint8_t*>(args.codes),
        reinterpret_cast<float*>(args.scales), blockIdx.x, args.input_row_stride,
        args.code_row_stride, args.scale_row_stride);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_activation_quantize_fp8_finegrained_k6144(
    ActivationQuantizeFp8FinegrainedKArgs args) {
    detail::activation_quantize_fp8_finegrained_vec_row_body<6144u, 6144u>(
        reinterpret_cast<const ::shelf::bf16_t*>(args.input),
        reinterpret_cast<uint8_t*>(args.codes),
        reinterpret_cast<float*>(args.scales), blockIdx.x, args.input_row_stride,
        args.code_row_stride, args.scale_row_stride);
}

extern "C" __global__ __launch_bounds__(256)
void shelf_activation_quantize_fp8_finegrained_k17408(
    ActivationQuantizeFp8FinegrainedKArgs args) {
    detail::activation_quantize_fp8_finegrained_vec_row_body<17408u, 17408u>(
        reinterpret_cast<const ::shelf::bf16_t*>(args.input),
        reinterpret_cast<uint8_t*>(args.codes),
        reinterpret_cast<float*>(args.scales), blockIdx.x, args.input_row_stride,
        args.code_row_stride, args.scale_row_stride);
}


}
