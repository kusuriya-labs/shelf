#include <shelf/inference/execution/fp8_ptpc_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/linear/fp8_ptpc.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>

namespace shelf::execution {
namespace {

using ::shelf::runtime::Int8ActivationWorkspaceLayout;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueRowDomain;

Status bad(const char* msg) {
    return Status::invalid_state(msg, __FILE__, __LINE__);
}

constexpr uint32_t kRowTile = 16u;

uint32_t padded_row_count(uint32_t rows) noexcept {
    return (rows + kRowTile - 1u) & ~(kRowTile - 1u);
}

}  // namespace

Status direct_activation_quantize_fp8_pertoken(
    const ::shelf::bf16_t* input, uint32_t input_row_stride, uint8_t* workspace,
    uint32_t k_padded, uint32_t max_rows, uint32_t rows, hipStream_t stream) {
    if (input == nullptr || workspace == nullptr || k_padded == 0u || max_rows == 0u)
        return bad("fp8 pertoken: invalid args");
    if (rows == 0u) return Status::make_ok();
    const uint32_t padded_rows = padded_row_count(rows);
    if (padded_rows > max_rows)
        return bad("fp8 pertoken: row tile exceeds the workspace");
    const auto layout = Int8ActivationWorkspaceLayout::make(k_padded, max_rows);
    const hipError_t error = ::shelf::kernel::launch_activation_quantize_fp8_pertoken(
        input, workspace + layout.codes_offset,
        reinterpret_cast<float*>(workspace + layout.scales_offset), rows, padded_rows,
        max_rows, k_padded, input_row_stride, layout.code_row_stride_bytes,
        layout.scale_row_stride_bytes, stream);
    if (error != hipSuccess)
        return Status::hip_error("fp8 pertoken quant launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_linear_fp8_ptpc(
    const ::shelf::runtime::WeightSlot& w, const uint8_t* workspace, uint32_t k_padded,
    uint32_t max_rows, void* output, ValueDType output_dtype_val, uint32_t output_row_stride,
    uint32_t rows, hipStream_t stream) {
    if (w.format != ::shelf::quantization::WeightFormat::Fp8PerChannel ||
        w.payload.block.codes == nullptr || w.payload.block.scales == nullptr ||
        w.rows == 0u || w.cols == 0u) {
        return bad("fp8 ptpc: weight view");
    }
    if (workspace == nullptr || output == nullptr || max_rows == 0u)
        return bad("fp8 ptpc: workspace or output");
    if (rows == 0u) return Status::make_ok();
    if (output_dtype_val != ValueDType::BF16 && output_dtype_val != ValueDType::F32)
        return bad("fp8 ptpc: output dtype");
    const auto layout = Int8ActivationWorkspaceLayout::make(k_padded, max_rows);
    const ::shelf::kernel::Fp8PertokenGemmOutputDType output_dtype =
        output_dtype_val == ValueDType::F32
            ? ::shelf::kernel::Fp8PertokenGemmOutputDType::F32
            : ::shelf::kernel::Fp8PertokenGemmOutputDType::BF16;
    const hipError_t error = ::shelf::kernel::launch_gemm_fp8_ptpc(
        static_cast<const uint8_t*>(w.payload.block.codes),
        static_cast<const float*>(w.payload.block.scales),
        workspace + layout.codes_offset,
        reinterpret_cast<const float*>(workspace + layout.scales_offset), output,
        output_dtype, rows, w.rows, w.cols, layout.code_row_stride_bytes,
        layout.scale_row_stride_bytes, output_row_stride, stream);
    if (error != hipSuccess)
        return Status::hip_error("fp8 ptpc gemm launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

}  // namespace shelf::execution
