#include <shelf/kernels/dflash2/grouped_dynamic_conv.h>
#include <shelf/kernels/optimized/detail/vector_io.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

using namespace ::shelf::kernel::detail;
constexpr uint32_t kDynamicConvThreads = 256u;

namespace {

__device__ __forceinline__ float round_to_bf16_f32(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7F800000u) == 0x7F800000u) {
        u = ((u & 0x007FFFFFu) != 0u) ? 0x7FC00000u : (u & 0xFF800000u);
        return __uint_as_float(u);
    }
    u += 0x7FFFu + ((u >> 16u) & 1u);
    return __uint_as_float(u & 0xFFFF0000u);
}

__global__ void grouped_dynamic_conv_kernel(
    const bf16* input,
    const bf16* dynamic,
    const bf16* base_kernel,
    bf16* output,
    const uint32_t* row_has_prev,
    uint32_t rows,
    uint32_t hidden,
    uint32_t groups,
    uint32_t group_size,
    uint32_t phase) {
    const uint32_t total = rows * hidden;
    const uint32_t phase_stride = kDFlash2ConvKernelSize * groups;
    const uint32_t row_stride = kDFlash2ConvKernelSize * phase_stride;
    const bf16* base_phase = base_kernel + static_cast<std::size_t>(phase) * 2u * hidden;

    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += gridDim.x * blockDim.x) {
        const uint32_t row = i / hidden;
        const uint32_t f = i % hidden;
        const uint32_t group = f / group_size;
        const bf16* dyn = dynamic + static_cast<std::size_t>(row) * row_stride +
                          static_cast<std::size_t>(phase) * phase_stride + group;

        const bf16 v0 = input[static_cast<std::size_t>(row) * hidden + f];
        const float v0f = bf16_to_f32(v0);
        const float t0 = round_to_bf16_f32(bf16_to_f32(base_phase[f]) * v0f);
        const float o0 = round_to_bf16_f32(t0 + bf16_to_f32(dyn[0]) * v0f);
        float acc = o0;
        const bool has_prev = row != 0u && (!row_has_prev || row_has_prev[row] != 0u);
        if (has_prev) {
            const bf16 v1 = input[static_cast<std::size_t>(row - 1u) * hidden + f];
            const float v1f = bf16_to_f32(v1);
            const float t1 = round_to_bf16_f32(bf16_to_f32(base_phase[hidden + f]) * v1f);
            const float o1 = round_to_bf16_f32(acc + t1);
            acc = round_to_bf16_f32(o1 + bf16_to_f32(dyn[groups]) * v1f);
        }
        output[i] = f32_to_bf16(acc);
    }
}

__global__ void conv_finish_residual_rmsnorm_kernel(
    const bf16* input,
    const bf16* dynamic,
    const bf16* base_kernel,
    const bf16* residual_in,
    bf16* residual_out,
    const bf16* norm_weight,
    bf16* norm_out,
    const uint32_t* row_has_prev,
    uint32_t rows,
    uint32_t hidden,
    uint32_t groups,
    uint32_t group_size,
    float eps) {
    const uint32_t row = blockIdx.x;
    if (row >= rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5u;

    const uint32_t phase = 1u;
    const uint32_t phase_stride = kDFlash2ConvKernelSize * groups;
    const uint32_t row_stride = kDFlash2ConvKernelSize * phase_stride;
    const bf16* base_phase = base_kernel + static_cast<std::size_t>(phase) * 2u * hidden;
    const bf16* dyn_row = dynamic + static_cast<std::size_t>(row) * row_stride +
                          static_cast<std::size_t>(phase) * phase_stride;
    const bool has_prev = row != 0u && (!row_has_prev || row_has_prev[row] != 0u);
    const std::size_t row_off = static_cast<std::size_t>(row) * hidden;
    const std::size_t prev_off = has_prev ? (static_cast<std::size_t>(row - 1u) * hidden) : 0u;
    const bool do_norm = (norm_weight != nullptr && norm_out != nullptr);

    float sum = 0.0f;
    for (uint32_t f = tid; f < hidden; f += kDynamicConvThreads) {
        const uint32_t group = f / group_size;
        const float v0f = bf16_to_f32(input[row_off + f]);
        const float t0 = round_to_bf16_f32(bf16_to_f32(base_phase[f]) * v0f);
        float acc = round_to_bf16_f32(t0 + bf16_to_f32(dyn_row[group]) * v0f);
        if (has_prev) {
            const float v1f = bf16_to_f32(input[prev_off + f]);
            const float t1 = round_to_bf16_f32(bf16_to_f32(base_phase[hidden + f]) * v1f);
            const float o1 = round_to_bf16_f32(acc + t1);
            acc = round_to_bf16_f32(o1 + bf16_to_f32(dyn_row[groups + group]) * v1f);
        }
        const bf16 conv_b = f32_to_bf16(acc);
        const bf16 res_b = f32_to_bf16(bf16_to_f32(residual_in[row_off + f]) + bf16_to_f32(conv_b));
        residual_out[row_off + f] = res_b;
        if (do_norm) {
            const float rf = bf16_to_f32(res_b);
            sum += rf * rf;
        }
    }
    if (!do_norm) return;

    __shared__ float warp_sums[kDynamicConvThreads / 32u];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 32);
    if (lane == 0u) warp_sums[warp] = sum;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (uint32_t w = 0u; w < kDynamicConvThreads / 32u; ++w) total += warp_sums[w];
    const float inv = rsqrtf(total / static_cast<float>(hidden) + eps);
    for (uint32_t f = tid; f < hidden; f += kDynamicConvThreads) {
        const float rf = bf16_to_f32(residual_out[row_off + f]);
        const float norm_r = __bfloat162float(__float2bfloat16(rf * inv));
        norm_out[row_off + f] = __float2bfloat16(bf16_to_f32(norm_weight[f]) * norm_r);
    }
}

}  // namespace

hipError_t launch_dflash2_grouped_dynamic_conv(
    const bf16_t* input,
    const bf16_t* dynamic,
    const bf16_t* base_kernel,
    bf16_t* output,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t group_size,
    uint32_t phase,
    hipStream_t stream) {
    return launch_dflash2_grouped_dynamic_conv_rows(input, dynamic, base_kernel, output, rows,
                                                    hidden_size, group_size, phase, nullptr,
                                                    stream);
}

hipError_t launch_dflash2_grouped_dynamic_conv_rows(
    const bf16_t* input,
    const bf16_t* dynamic,
    const bf16_t* base_kernel,
    bf16_t* output,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t group_size,
    uint32_t phase,
    const uint32_t* row_has_prev,
    hipStream_t stream) {
    if (input == nullptr || dynamic == nullptr || base_kernel == nullptr ||
        output == nullptr) {
        return hipErrorInvalidValue;
    }
    if (phase >= kDFlash2ConvKernelSize) {
        return hipErrorInvalidValue;
    }
    if (hidden_size == 0u || group_size == 0u || hidden_size % group_size != 0u) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u) {
        return hipSuccess;
    }
    const uint32_t groups = hidden_size / group_size;
    const uint32_t total = rows * hidden_size;
    const uint32_t blocks = (total + kDynamicConvThreads - 1u) / kDynamicConvThreads;
    grouped_dynamic_conv_kernel<<<blocks, kDynamicConvThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(input),
        reinterpret_cast<const bf16*>(dynamic),
        reinterpret_cast<const bf16*>(base_kernel),
        reinterpret_cast<bf16*>(output),
        row_has_prev,
        rows,
        hidden_size,
        groups,
        group_size,
        phase);
    return hipGetLastError();
}

hipError_t launch_dflash2_conv_finish_residual_rmsnorm_bf16(
    const bf16_t* input,
    const bf16_t* dynamic,
    const bf16_t* base_kernel,
    const bf16_t* residual_in,
    bf16_t* residual_out,
    const bf16_t* norm_weight,
    bf16_t* norm_out,
    uint32_t rows,
    uint32_t hidden_size,
    uint32_t group_size,
    float eps,
    const uint32_t* row_has_prev,
    hipStream_t stream) {
    if (!input || !dynamic || !base_kernel || !residual_in || !residual_out ||
        (norm_weight == nullptr) != (norm_out == nullptr)) {
        return hipErrorInvalidValue;
    }
    if (hidden_size == 0u || group_size == 0u || hidden_size % group_size != 0u) {
        return hipErrorInvalidValue;
    }
    if (rows == 0u) return hipSuccess;
    const uint32_t groups = hidden_size / group_size;
    conv_finish_residual_rmsnorm_kernel<<<rows, kDynamicConvThreads, 0, stream>>>(
        reinterpret_cast<const bf16*>(input),
        reinterpret_cast<const bf16*>(dynamic),
        reinterpret_cast<const bf16*>(base_kernel),
        reinterpret_cast<const bf16*>(residual_in),
        reinterpret_cast<bf16*>(residual_out),
        reinterpret_cast<const bf16*>(norm_weight),
        reinterpret_cast<bf16*>(norm_out),
        row_has_prev,
        rows,
        hidden_size,
        groups,
        group_size,
        eps);
    return hipGetLastError();
}

}
