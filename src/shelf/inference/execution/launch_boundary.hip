#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/boundary_deferred.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include "../../kernels/optimized/detail/rmsnorm_device.h"
#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>
#include <cstdlib>

namespace shelf::execution {
namespace {
using namespace ::shelf::runtime;
using bf16 = __hip_bfloat16;

__global__ void residual_norm(const bf16* a, const bf16* b, bf16* residual,
                              const bf16* weight, bf16* output, uint32_t as,
                              uint32_t bs, uint32_t rs, uint32_t os, float eps) {
    __shared__ bf16 x[5120];
    __shared__ bf16 y[5120];
    const uint32_t row = blockIdx.y;
    for (uint32_t i = threadIdx.x; i < 5120; i += blockDim.x)
        x[i] = __float2bfloat16(__bfloat162float(a[row * as + i]) +
                                __bfloat162float(b[row * bs + i]));
    __syncthreads();
    ::shelf::kernel::detail::rmsnorm_row_body<
        ::shelf::kernel::RmsNormDataType::BF16, ::shelf::kernel::RmsNormDataType::BF16,
        ::shelf::kernel::RmsNormDataType::BF16, ::shelf::kernel::RmsNormWeightLayout::PER_FEATURE,
        ::shelf::kernel::RmsNormWeightMode::ONE_PLUS>(x, weight, y, 0, 0, 5120, 5120, 5120, eps);
    __syncthreads();
    for (uint32_t i = blockIdx.x * 1024 + threadIdx.x; i < (blockIdx.x + 1) * 1024; i += blockDim.x) {
        residual[row * rs + i] = x[i];
        output[row * os + i] = y[i];
    }
}
}

hipError_t launch_boundary_rotate_fast(const ::shelf::kernel::PlamoExl3ProjectionGroup&,
    const bf16*, const bf16*, bf16*, const bf16*, bf16*, uint32_t, uint32_t, uint32_t, uint32_t, float, hipStream_t);

hipError_t launch_boundary_out_rotate_fast(const ::shelf::kernel::PlamoExl3ProjectionGroup&, const BoundaryDeferred&,
    const bf16*, bf16*, const bf16*, bf16*, uint32_t, uint32_t, uint32_t, float, bool, hipStream_t);

hipError_t launch_boundary_residual_norm_direct(
    const ::shelf::bf16_t* a, const ::shelf::bf16_t* b, ::shelf::bf16_t* residual,
    const ::shelf::bf16_t* weight, ::shelf::bf16_t* output,
    uint32_t rows, uint32_t a_stride, uint32_t b_stride,
    uint32_t residual_stride, uint32_t output_stride, float eps, hipStream_t stream) {
    if (rows == 0u) return hipSuccess;
    residual_norm<<<dim3(5, rows), 256, 0, stream>>>(
        reinterpret_cast<const bf16*>(a), reinterpret_cast<const bf16*>(b),
        reinterpret_cast<bf16*>(residual), reinterpret_cast<const bf16*>(weight),
        reinterpret_cast<bf16*>(output), a_stride, b_stride, residual_stride,
        output_stride, eps);
    return hipGetLastError();
}

}
