#pragma once

#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/weights/matrix_weight.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::execution {

struct LinearWorkspace {
    gpu::Tensor codes;
    gpu::Tensor scales;
    gpu::Tensor accum;
};

Status quantized_linear(const weights::MatrixWeight& weight, const bf16_t* input,
                        uint32_t input_stride, bf16_t* output, uint32_t output_stride,
                        uint32_t rows, LinearWorkspace& workspace, hipStream_t stream);

Status quantized_linear_fp8_quantize(const bf16_t* input, uint32_t input_stride,
                                     uint32_t cols, uint32_t k_padded, uint32_t rows,
                                     LinearWorkspace& workspace, hipStream_t stream);

Status quantized_linear_fp8_qkv(const weights::MatrixWeight* w0, bf16_t* out0, uint32_t out0_stride,
                                const weights::MatrixWeight& w1, bf16_t* out1, uint32_t out1_stride,
                                const weights::MatrixWeight& w2, bf16_t* out2, uint32_t out2_stride,
                                uint32_t rows, LinearWorkspace& workspace, hipStream_t stream);

Status quantized_linear_fp8_gate_up_swiglu(const weights::MatrixWeight& gate,
                                           const weights::MatrixWeight& up,
                                           const bf16_t* input, uint32_t input_stride,
                                           bf16_t* output, uint32_t output_stride,
                                           uint32_t rows, LinearWorkspace& workspace,
                                           hipStream_t stream);

}
