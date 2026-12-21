#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/kernels/fused/exl3/producer_rotate_rows.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/workspace.h>
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdlib>

namespace shelf::execution {
namespace {
using namespace ::shelf::runtime;
using bf16 = __hip_bfloat16;

__global__ void gdn_norm_gate(const float* input, const bf16* weight, const bf16* gate,
                              bf16* output, uint32_t features, uint32_t group_size,
                              uint32_t input_stride, uint32_t gate_stride, uint32_t output_stride,
                              float eps, bool sigmoid_gate) {
    const uint32_t lane = threadIdx.x;
    const size_t row = blockIdx.x / (features / group_size);
    const uint32_t base = (blockIdx.x % (features / group_size)) * group_size;
    input += row * input_stride;
    gate += row * gate_stride;
    output += row * output_stride;
    if (group_size == 128u) {
        const uint32_t col = lane * 4u;
        const float x0 = input[base + col + 0u];
        const float x1 = input[base + col + 1u];
        const float x2 = input[base + col + 2u];
        const float x3 = input[base + col + 3u];
        float sum0 = __fmaf_rn(x0, x0, 0.0f);
        float sum1 = __fmaf_rn(x1, x1, 0.0f);
        sum0 = __fmaf_rn(x2, x2, sum0);
        sum1 = __fmaf_rn(x3, x3, sum1);
        float s = sum0 + sum1;
        s += __shfl_down(s, 16, 32);
        s += __shfl_down(s, 8, 32);
        s += __shfl_down(s, 4, 32);
        s += __shfl_down(s, 2, 32);
        s += __shfl_down(s, 1, 32);
        const float total = __shfl(s, 0, 32);
        const float inv = rsqrtf(total / 128.0f + eps);
        const float xs[4] = {x0, x1, x2, x3};
        for (uint32_t j = 0u; j < 4u; ++j) {
            const uint32_t idx = col + j;
            const float z = __bfloat162float(gate[base + idx]);
            const float rounded = __bfloat162float(__float2bfloat16(xs[j] * inv));
            const float norm = rounded * __bfloat162float(weight[idx]);
            const float g = sigmoid_gate ? (1.f / (1.f + __expf(-z))) : (z / (1.f + expf(-z)));
            output[base + idx] = __float2bfloat16(norm * g);
        }
        return;
    }
    float sum = 0.f;
    for (uint32_t i = lane; i < group_size; i += 32) {
        const float x = input[base + i];
        sum += x * x;
    }
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_xor(sum, offset, 32);
    const float inv = rsqrtf(sum / group_size + eps);
    for (uint32_t i = lane; i < group_size; i += 32) {
        const float z = __bfloat162float(gate[base + i]);
        const float rounded = __bfloat162float(__float2bfloat16(input[base + i] * inv));
        const float norm = rounded * __bfloat162float(weight[i]);
        const float g = sigmoid_gate ? (1.f / (1.f + __expf(-z))) : (z / (1.f + expf(-z)));
        output[base + i] = __float2bfloat16(norm * g);
    }
}
__global__ void gdn_qk_norm(const bf16* q, const bf16* k, float* qout, float* kout,
                            uint32_t features, uint32_t q_stride, uint32_t k_stride,
                            uint32_t qo_stride, uint32_t ko_stride, float eps, float scale) {
    const size_t row = blockIdx.x / (2 * (features / 128));
    const uint32_t head = blockIdx.x % (2 * (features / 128));
    q += row * q_stride;
    k += row * k_stride;
    qout += row * qo_stride;
    kout += row * ko_stride;
    const uint32_t lane = threadIdx.x;
    const bool is_key = head >= features / 128;
    const uint32_t base = (is_key ? head - features / 128 : head) * 128;
    const bf16* input = (is_key ? k : q) + base;
    float sum = 0.f;
    float x[4];
    for (uint32_t j = 0; j < 4; ++j) {
        x[j] = __bfloat162float(input[lane * 4 + j]);
        sum += x[j] * x[j];
    }
    for (int offset = 16; offset; offset >>= 1) sum += __shfl_xor(sum, offset, 32);
    const float inv = rsqrtf(sum + eps);
    float* out = (is_key ? kout : qout) + base;
    for (uint32_t j = 0; j < 4; ++j) out[lane * 4 + j] = (x[j] * inv) * (is_key ? 1.f : scale);
}

}

hipError_t launch_gdn_norm_gate_direct(
    const float* input, const ::shelf::bf16_t* weight, const ::shelf::bf16_t* gate,
    ::shelf::bf16_t* output, uint32_t rows, uint32_t features, uint32_t group_size,
    uint32_t input_stride, uint32_t gate_stride, uint32_t output_stride,
    float eps, bool sigmoid_gate, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    gdn_norm_gate<<<rows * (features / group_size), 32, 0, stream>>>(
        input, reinterpret_cast<const bf16*>(weight),
        reinterpret_cast<const bf16*>(gate), reinterpret_cast<bf16*>(output),
        features, group_size, input_stride, gate_stride, output_stride,
        eps, sigmoid_gate);
    return hipGetLastError();
}

hipError_t launch_gdn_qk_norm_direct(
    const ::shelf::bf16_t* q, const ::shelf::bf16_t* k, float* qout, float* kout,
    uint32_t rows, uint32_t features, uint32_t q_stride, uint32_t k_stride,
    uint32_t qo_stride, uint32_t ko_stride, float eps, float scale, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    gdn_qk_norm<<<rows * (2u * features / 128u), 32, 0, stream>>>(
        reinterpret_cast<const bf16*>(q), reinterpret_cast<const bf16*>(k),
        qout, kout, features, q_stride, k_stride, qo_stride, ko_stride, eps, scale);
    return hipGetLastError();
}

}
