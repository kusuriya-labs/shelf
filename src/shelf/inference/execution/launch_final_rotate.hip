#include <shelf/inference/execution/final_producer.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/decode.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include "../../kernels/optimized/detail/rmsnorm_device.h"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

namespace shelf::execution {
namespace {
using bf16 = __hip_bfloat16;
using namespace ::shelf::kernel::exl3_detail;
using namespace ::shelf::kernel::exl3_detail::mul24;

template<uint32_t K, uint32_t GroupsPerBlock, bool WithNorm>
__global__ void final_gather_norm_rotate(FinalProducer p, const uint16_t* suh,
                                         int8_t* codes, float* scales,
                                         uint32_t code_stride, uint32_t scale_stride,
                                         uint32_t* reset_ctl, uint32_t reset_ctl_words) {
    if (reset_ctl != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        for (uint32_t i = threadIdx.x; i < reset_ctl_words; i += 256u) reset_ctl[i] = 0u;
    }
    __shared__ float sums[8];
    __shared__ float smem[256];
    __shared__ float peaks[8];
    const uint32_t row = blockIdx.x, tid = threadIdx.x;
    const uint32_t g = blockIdx.y * GroupsPerBlock + (GroupsPerBlock == 2u ? tid / 128u : 0u);
    const uint32_t lane = tid & 31u, wave = tid >> 5u;
    const auto* input = reinterpret_cast<const bf16*>(p.input) +
        static_cast<size_t>(p.batch->output_rows[row]) * p.input_stride;
    if (blockIdx.y == 0u) {
        auto* gathered = reinterpret_cast<bf16*>(p.gathered) + static_cast<size_t>(row) * p.gathered_stride;
        for (uint32_t i = tid; i < K; i += 256u) gathered[i] = input[i];
    }
    const uint32_t t = tid & 127u, col = g * 128u + t;
    float v;
    if constexpr (WithNorm) {
        float sum0 = 0.f, sum1 = 0.f;
        for (uint32_t base = tid * 4u; base < K; base += 1024u) {
            const auto iv = ::shelf::kernel::detail::rms_load_bf16_x4(input + base);
            sum0 += iv.x0 * iv.x0; sum1 += iv.x1 * iv.x1;
            sum0 += iv.x2 * iv.x2; sum1 += iv.x3 * iv.x3;
        }
        float sum = ::shelf::kernel::detail::rms_wave_reduce_sum(sum0 + sum1);
        if (lane == 0u) sums[wave] = sum;
        __syncthreads();
        if (wave == 0u) {
            sum = lane < 8u ? sums[lane] : 0.f;
            sum = ::shelf::kernel::detail::rms_wave_reduce_sum(sum);
            if (lane == 0u) sums[0] = rsqrtf(sum / static_cast<float>(K) + p.eps);
        }
        __syncthreads();
        const auto* weight = reinterpret_cast<const bf16*>(p.weight);
        float norm;
        if (p.zero_offset) {
            const float nr = __bfloat162float(__float2bfloat16(__bfloat162float(input[col]) * sums[0]));
            norm = nr * __bfloat162float(weight[col]);
        } else {
            norm = __bfloat162float(input[col]) * sums[0] * (1.f + __bfloat162float(weight[col]));
        }
        const bf16 rounded = __float2bfloat16(norm);
        v = __bfloat162float(rounded) * f16_bits_to_f32(suh[col]);
    } else {
        v = __bfloat162float(input[col]) * f16_bits_to_f32(suh[col]);
    }
    v = fwht128_smem(v, smem + (tid / 128u) * 128u, t) * kInvSqrt128;
    float peak = fabsf(v);
    for (uint32_t off = 16u; off; off >>= 1u) peak = fmaxf(peak, __shfl_xor(peak, off));
    if (lane == 0u) peaks[wave] = peak;
    __syncthreads();
    const uint32_t base = (tid / 128u) * 4u;
    peak = fmaxf(fmaxf(peaks[base], peaks[base + 1u]), fmaxf(peaks[base + 2u], peaks[base + 3u]));
    const float scale = peak / 127.f;
    const float q = scale > 0.f ? fminf(fmaxf(rintf(v / scale), -128.f), 127.f) : 0.f;
    if (GroupsPerBlock == 2u || tid < 128u) {
        codes[static_cast<size_t>(row) * code_stride + col] = static_cast<int8_t>(static_cast<int>(q));
        if (t == 0u) scales[static_cast<size_t>(row) * scale_stride + g] = scale;
    }
}
}
hipError_t launch_final_gather_norm_rotate(const FinalProducer& producer, const uint16_t* suh,
                                          int8_t* codes, float* scales, uint32_t rows,
                                          uint32_t code_stride, uint32_t scale_stride_bytes, hipStream_t stream,
                                          uint32_t* reset_ctl, uint32_t reset_ctl_words) {
    if (producer.features == 2048u) {
        if (producer.weight != nullptr) {
            final_gather_norm_rotate<2048u, 2u, true><<<dim3(rows, 8u), 256, 0, stream>>>(
                producer, suh, codes, scales, code_stride, scale_stride_bytes / 4u, reset_ctl, reset_ctl_words);
        } else {
            final_gather_norm_rotate<2048u, 2u, false><<<dim3(rows, 8u), 256, 0, stream>>>(
                producer, suh, codes, scales, code_stride, scale_stride_bytes / 4u, reset_ctl, reset_ctl_words);
        }
    } else if (producer.features == 2560u) {
        if (producer.weight != nullptr) {
            final_gather_norm_rotate<2560u, 2u, true><<<dim3(rows, 10u), 256, 0, stream>>>(
                producer, suh, codes, scales, code_stride, scale_stride_bytes / 4u, reset_ctl, reset_ctl_words);
        } else {
            final_gather_norm_rotate<2560u, 2u, false><<<dim3(rows, 10u), 256, 0, stream>>>(
                producer, suh, codes, scales, code_stride, scale_stride_bytes / 4u, reset_ctl, reset_ctl_words);
        }
    } else if (producer.features == 5120u && producer.weight != nullptr) {
        final_gather_norm_rotate<5120u, 1u, true><<<dim3(rows, 40u), 256, 0, stream>>>(
            producer, suh, codes, scales, code_stride, scale_stride_bytes / 4u, reset_ctl, reset_ctl_words);
    } else if (producer.features == 6656u) {
        if (producer.weight != nullptr) {
            final_gather_norm_rotate<6656u, 2u, true><<<dim3(rows, 26u), 256, 0, stream>>>(
                producer, suh, codes, scales, code_stride, scale_stride_bytes / 4u, reset_ctl, reset_ctl_words);
        } else {
            final_gather_norm_rotate<6656u, 2u, false><<<dim3(rows, 26u), 256, 0, stream>>>(
                producer, suh, codes, scales, code_stride, scale_stride_bytes / 4u, reset_ctl, reset_ctl_words);
        }
    } else {
        return hipErrorInvalidValue;
    }
    return hipGetLastError();
}
}
