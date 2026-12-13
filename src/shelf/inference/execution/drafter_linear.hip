#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/inference/execution/drafter_linear.h>
#include <shelf/inference/execution/selectors/linear_selector.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/runtime/program/int8_activation_workspace.h>
#include <algorithm>

namespace shelf::execution {

Status quantized_linear(const weights::MatrixWeight& w, const bf16_t* input,
                        uint32_t input_stride, bf16_t* output, uint32_t output_stride,
                        uint32_t rows, LinearWorkspace& workspace, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (!input || !output || input_stride < w.cols || output_stride < w.rows ||
        w.k_padded < w.cols || w.k_padded % 128u || !w.codes.ndim())
        return Status::invalid_argument("drafter linear: invalid arguments", __FILE__, __LINE__);
    const auto layout = runtime::Int8ActivationWorkspaceLayout::make(w.k_padded, rows);
    if (!workspace.codes.ndim() || !workspace.scales.ndim() ||
        workspace.codes.dim(0) < layout.codes_bytes() ||
        workspace.scales.dim(0) * sizeof(float) < layout.scales_bytes())
        return Status::insufficient_memory("drafter linear: activation workspace", __FILE__, __LINE__);
    auto* codes = workspace.codes.data<int8_t>();
    auto* scales = workspace.scales.data<float>();
    hipError_t err = hipSuccess;
    if (w.encoding == weights::MatrixEncoding::Exl3 &&
        w.quant_spec == quantization::QuantSpecId::EXL3_MUL24_INT8_V1) {
        if (w.k_padded != w.cols || w.rows % 128u || !w.exl3_suh.ndim() ||
            !w.exl3_svh.ndim() || !workspace.accum.ndim() || (!w.exl3_rate_blocks.ndim() && w.exl3_ka < 1u) || w.exl3_ka > 8u)
            return Status::invalid_argument("drafter linear: invalid EXL3-INT8 layout", __FILE__, __LINE__);
        const uint32_t scratch_rows = static_cast<uint32_t>(workspace.accum.dim(0) / w.rows);
        if (scratch_rows < rows)
            return Status::insufficient_memory("drafter linear: EXL3 workspace", __FILE__, __LINE__);
        const uint32_t splits = kernel::exl3_mul24_gemm_splits(rows, w.rows, w.cols, scratch_rows);
        err = kernel::launch_exl3_mul24_rotate_quantize(input, input_stride, w.exl3_suh.data<uint16_t>(),
            codes, scales, rows, w.cols, layout.code_row_stride_bytes, layout.scale_row_stride_bytes, stream);
        if (err == hipSuccess) err = kernel::launch_exl3_mul24_gemm(codes, scales,
            layout.code_row_stride_bytes, layout.scale_row_stride_bytes, w.codes.data<uint16_t>(),
            w.exl3_ka, workspace.accum.data<float>(), rows, w.rows, w.cols, splits, stream, nullptr, w.exl3_half,
                w.exl3_rate_blocks.ndim() ? w.exl3_rate_blocks.data<::shelf::quantization::exl3::RateBlock>() : nullptr);
        if (err == hipSuccess) err = kernel::launch_exl3_mul24_rotate_out(workspace.accum.data<float>(),
            w.exl3_svh.data<uint16_t>(), output, kernel::Exl3OutputDType::BF16,
            rows, w.rows, output_stride, splits, stream);
    } else if (w.encoding == weights::MatrixEncoding::Fp8Finegrained) {
        if (!w.preshuffled || !w.scales.ndim() || w.weight_scale_group != 128u)
            return Status::invalid_argument("drafter linear: invalid FP8 layout", __FILE__, __LINE__);
        const auto config = execution::select_fp8_finegrained_gemm_config(
            {rows, w.rows, w.cols, w.k_padded});
        if (!config) return Status::unsupported("drafter linear: unsupported FP8 geometry", __FILE__, __LINE__);
        err = kernel::launch_activation_quantize_fp8_finegrained(input, reinterpret_cast<uint8_t*>(codes),
            scales, rows, w.cols, w.k_padded, input_stride, layout.code_row_stride_bytes,
            layout.scale_row_stride_bytes, stream);
        if (err == hipSuccess) err = kernel::launch_gemm_fp8_finegrained_w8a8_wmma_auto(
            *config, w.codes.data<uint8_t>(), w.scales.data<float>(), codes, scales, output,
            kernel::Fp8FinegrainedGemmOutputDType::BF16, rows, w.rows, w.k_padded,
            w.storage_scale_stride_bytes, layout.code_row_stride_bytes, layout.scale_row_stride_bytes,
            output_stride, stream);
    } else {
        return Status::unsupported("drafter linear: unsupported encoding", __FILE__, __LINE__);
    }
    if (err != hipSuccess) return Status::hip_error("drafter linear launch", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

Status quantized_linear_fp8_quantize(const bf16_t* input, uint32_t input_stride,
                                     uint32_t cols, uint32_t k_padded, uint32_t rows,
                                     LinearWorkspace& workspace, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (!input || input_stride < cols || k_padded < cols || (k_padded % 128u) != 0u)
        return Status::invalid_argument("drafter fp8 quantize: invalid arguments", __FILE__, __LINE__);
    const auto layout = runtime::Int8ActivationWorkspaceLayout::make(k_padded, rows);
    if (!workspace.codes.ndim() || !workspace.scales.ndim() ||
        workspace.codes.dim(0) < layout.codes_bytes() ||
        workspace.scales.dim(0) * sizeof(float) < layout.scales_bytes())
        return Status::insufficient_memory("drafter fp8 quantize: activation workspace", __FILE__, __LINE__);
    const hipError_t err = kernel::launch_activation_quantize_fp8_finegrained(
        input, reinterpret_cast<uint8_t*>(workspace.codes.data<int8_t>()),
        workspace.scales.data<float>(), rows, cols, k_padded, input_stride,
        layout.code_row_stride_bytes, layout.scale_row_stride_bytes, stream);
    if (err != hipSuccess)
        return Status::hip_error("drafter fp8 quantize launch", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

Status quantized_linear_fp8_qkv(const weights::MatrixWeight* w0, bf16_t* out0, uint32_t out0_stride,
                                const weights::MatrixWeight& w1, bf16_t* out1, uint32_t out1_stride,
                                const weights::MatrixWeight& w2, bf16_t* out2, uint32_t out2_stride,
                                uint32_t rows, LinearWorkspace& workspace, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const uint32_t k_padded = w1.k_padded;
    const auto valid = [&](const weights::MatrixWeight& w, uint32_t stride) {
        return w.codes.ndim() && w.scales.ndim() && w.cols == w1.cols &&
               w.cols > 0u && w.cols <= k_padded && w.rows != 0u && stride >= w.rows;
    };
    if (!valid(w1, out1_stride) || !valid(w2, out2_stride) || (w0 && !valid(*w0, out0_stride)))
        return Status::invalid_argument("drafter fp8 qkv: invalid dimensions", __FILE__, __LINE__);
    if (!out1 || !out2 || w2.k_padded != k_padded || (k_padded % 128u) != 0u ||
        w1.encoding != weights::MatrixEncoding::Fp8Finegrained ||
        w2.encoding != weights::MatrixEncoding::Fp8Finegrained ||
        !w1.preshuffled || !w2.preshuffled || w1.weight_scale_group != 128u ||
        w2.weight_scale_group != 128u)
        return Status::invalid_argument("drafter fp8 qkv: invalid layout", __FILE__, __LINE__);
    if (w0 != nullptr) {
        if (!out0 || w0->k_padded != k_padded ||
            w0->encoding != weights::MatrixEncoding::Fp8Finegrained ||
            !w0->preshuffled || w0->weight_scale_group != 128u)
            return Status::invalid_argument("drafter fp8 qkv: invalid w0 layout", __FILE__, __LINE__);
    }
    const auto layout = runtime::Int8ActivationWorkspaceLayout::make(k_padded, rows);
    if (!workspace.codes.ndim() || !workspace.scales.ndim() ||
        workspace.codes.dim(0) < layout.codes_bytes() ||
        workspace.scales.dim(0) * sizeof(float) < layout.scales_bytes())
        return Status::insufficient_memory("drafter fp8 qkv: activation workspace", __FILE__, __LINE__);
    const hipError_t err = kernel::launch_gemm_fp8_finegrained_w8a8_qkv_bf16(
        w0 ? w0->codes.data<uint8_t>() : nullptr,
        w0 ? w0->scales.data<float>() : nullptr,
        w0 ? w0->rows : 0u,
        w0 ? w0->storage_scale_stride_bytes : 0u,
        out0, out0_stride,
        w1.codes.data<uint8_t>(), w1.scales.data<float>(), w1.rows,
        w1.storage_scale_stride_bytes, out1, out1_stride,
        w2.codes.data<uint8_t>(), w2.scales.data<float>(), w2.rows,
        w2.storage_scale_stride_bytes, out2, out2_stride,
        workspace.codes.data<int8_t>(), workspace.scales.data<float>(),
        rows, k_padded, layout.code_row_stride_bytes, layout.scale_row_stride_bytes, stream);
    if (err != hipSuccess)
        return Status::hip_error("drafter fp8 qkv launch", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

Status quantized_linear_fp8_gate_up_swiglu(const weights::MatrixWeight& gate,
                                           const weights::MatrixWeight& up,
                                           const bf16_t* input, uint32_t input_stride,
                                           bf16_t* output, uint32_t output_stride,
                                           uint32_t rows, LinearWorkspace& workspace,
                                           hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (!input || !output || gate.rows != up.rows || gate.cols != up.cols ||
        gate.rows == 0u || gate.cols == 0u || output_stride < gate.rows ||
        !gate.codes.ndim() || !up.codes.ndim() || !gate.scales.ndim() || !up.scales.ndim() ||
        gate.k_padded != up.k_padded || (gate.k_padded % 128u) != 0u ||
        gate.encoding != weights::MatrixEncoding::Fp8Finegrained ||
        up.encoding != weights::MatrixEncoding::Fp8Finegrained ||
        !gate.preshuffled || !up.preshuffled || gate.weight_scale_group != 128u ||
        up.weight_scale_group != 128u)
        return Status::invalid_argument("drafter fp8 gate_up_swiglu: invalid layout", __FILE__, __LINE__);
    Status st = quantized_linear_fp8_quantize(input, input_stride, gate.cols, gate.k_padded,
                                              rows, workspace, stream);
    if (!st.ok()) return st;
    const auto layout = runtime::Int8ActivationWorkspaceLayout::make(gate.k_padded, rows);
    const hipError_t err = kernel::launch_gemm_fp8_finegrained_w8a8_gate_up_swiglu_bf16(
        gate.codes.data<uint8_t>(), gate.scales.data<float>(), gate.storage_scale_stride_bytes,
        up.codes.data<uint8_t>(), up.scales.data<float>(), up.storage_scale_stride_bytes,
        workspace.codes.data<int8_t>(), workspace.scales.data<float>(),
        output, rows, gate.rows, gate.k_padded,
        layout.code_row_stride_bytes, layout.scale_row_stride_bytes,
        output_stride, stream);
    if (err != hipSuccess)
        return Status::hip_error("drafter fp8 gate_up_swiglu launch", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

}
