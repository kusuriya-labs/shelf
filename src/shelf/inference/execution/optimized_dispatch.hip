#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/kernels/fused/exl3/rotate_out.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/exl3/row_prepare.h>
#include <shelf/kernels/fused/exl3/grouped.h>
#include <shelf/kernels/fused/exl3/group_gemm.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/inference/execution/boundary_deferred.h>
#include <shelf/inference/execution/final_producer.h>
#include <shelf/inference/execution/exl3_dispatch_decision.h>
#include <shelf/kernels/fused/fp8_activation_producer.h>
#include <shelf/kernels/fused/mxfp4_activation_producer.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/quantization/quant_contract.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/kernels/fused/bf16_linear_pair.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/srd.h>
#include <shelf/inference/execution/hyper_connection_dispatch.h>
#include <shelf/inference/execution/ple_dispatch.h>
#include <shelf/inference/execution/qsa_dispatch.h>
#include <shelf/inference/execution/fp8_ptpc_dispatch.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/workspace.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include <shelf/kernels/fused/exl3/producer_rotate.h>
#include <shelf/kernels/fused/exl3/producer_rotate_rows.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/gemm_lt.h>
#include <shelf/inference/execution/kv_append_dispatch.h>
#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/gdn_recurrence_dispatch.h>
#include <shelf/inference/execution/sampling_dispatch.h>
#include <shelf/inference/execution/gdn_conv_dispatch.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/kernels/optimized/output_gather.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>
#include <shelf/inference/execution/selectors/elementwise_selector.h>
#include <shelf/inference/execution/selectors/embedding_selector.h>
#include <shelf/inference/execution/selectors/gdn_conv_selector.h>
#include <shelf/inference/execution/selectors/gdn_recurrence_selector.h>
#include <shelf/inference/execution/selectors/kv_append_selector.h>
#include <shelf/inference/execution/selectors/l2_normalize_selector.h>
#include <shelf/inference/execution/selectors/linear_selector.h>
#include <shelf/inference/execution/selectors/paged_attention_selector.h>
#include <shelf/inference/execution/selectors/rmsnorm_selector.h>
#include <shelf/inference/execution/selectors/rope_selector.h>
#include <shelf/inference/execution/selectors/sampling_selector.h>
#include <shelf/inference/execution/selectors/selector_limits.h>
#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstdint>

namespace shelf::execution {

using ::shelf::runtime::KernelId;
using ::shelf::runtime::Int8ActivationWorkspaceLayout;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueRowDomain;

namespace {
}  // namespace

Status direct_linear_fp8_block128(
    const ::shelf::runtime::WeightSlot& e,
    const uint8_t* act_codes,
    const float* act_scales,
    uint32_t act_code_stride,
    uint32_t act_scale_stride,
    void* output,
    ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (e.format != ::shelf::quantization::WeightFormat::Fp8Block128 ||
        e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
        e.rows == 0u || e.cols == 0u) {
        return Status::invalid_state("fp8 linear: invalid weight slot", __FILE__, __LINE__);
    }
    if (!e.payload.block.preshuffled) {
        return Status::invalid_state("fp8 linear: weight not preshuffled to native layout",
                                     __FILE__, __LINE__);
    }
    const uint32_t wkp = e.k_padded;
    if (wkp < e.cols || (wkp & 127u) != 0u) {
        return Status::invalid_state("fp8 linear: weight k_padded invalid", __FILE__, __LINE__);
    }
    if (!quantization::weight_scale_group_matches(
            e.payload.block.weight_scale_group,
            quantization::QuantKernelKind::LinearFp8Finegrained)) {
        return Status::invalid_state("fp8 linear: weight_scale_group unsupported", __FILE__, __LINE__);
    }
    const uint32_t sstride = e.payload.block.storage_scale_stride_bytes;
    if (sstride != (wkp / e.payload.block.weight_scale_group) * 4u) {
        return Status::invalid_state("fp8 linear: storage_scale_stride invalid", __FILE__, __LINE__);
    }
    if (output == nullptr || act_codes == nullptr || act_scales == nullptr) {
        return Status::invalid_state("fp8 linear: null buffer", __FILE__, __LINE__);
    }
    if (output_row_stride != e.rows || e.output_col_offset != 0u) {
        return Status::unsupported("fp8 linear: padded row stride or column offset unsupported",
                                   __FILE__, __LINE__);
    }
    const bool out_bf16 = output_dtype == ValueDType::BF16;
    const bool out_f32 = output_dtype == ValueDType::F32;
    if (!out_bf16 && !out_f32) {
        return Status::invalid_state("fp8 linear: output dtype not BF16/F32", __FILE__, __LINE__);
    }
    const Fp8FinegrainedGemmSelectorInput lin{rows, e.rows, e.cols, wkp};
    const auto config = select_fp8_finegrained_gemm_config(lin);
    if (!config) {
        return Status::unsupported("fp8 linear: selector declined shape", __FILE__, __LINE__);
    }
    const ::shelf::kernel::Fp8FinegrainedGemmOutputDType odt =
        out_bf16 ? ::shelf::kernel::Fp8FinegrainedGemmOutputDType::BF16
                 : ::shelf::kernel::Fp8FinegrainedGemmOutputDType::F32;
    const hipError_t herr = ::shelf::kernel::launch_gemm_fp8_finegrained_w8a8_wmma_auto(
        *config,
        static_cast<const uint8_t*>(e.payload.block.codes),
        static_cast<const float*>(e.payload.block.scales),
        reinterpret_cast<const int8_t*>(act_codes), act_scales,
        output, odt, rows, e.rows, wkp,
        sstride, act_code_stride, act_scale_stride,
        output_row_stride, stream, e.payload.block.weight_scale_group);
    if (herr != hipSuccess) {
        return Status::hip_error("fp8 gemm launch", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_linear_mxfp4(
    const ::shelf::runtime::WeightSlot& e,
    const uint8_t* act_codes,
    const float* act_scales,
    uint32_t act_code_stride,
    uint32_t act_scale_stride,
    void* output,
    ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (e.format != ::shelf::quantization::WeightFormat::Mxfp4G32 ||
        e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
        e.rows == 0u || e.cols == 0u) {
        return Status::invalid_state("mxfp4 linear: invalid weight slot", __FILE__, __LINE__);
    }
    if (!e.payload.block.preshuffled) {
        return Status::invalid_state("mxfp4 linear: weight not preshuffled to native layout",
                                     __FILE__, __LINE__);
    }
    const uint32_t wkp = e.k_padded;
    if (wkp < e.cols || (wkp & 127u) != 0u || e.payload.block.weight_scale_group != 32u) {
        return Status::invalid_state("mxfp4 linear: weight contract invalid", __FILE__, __LINE__);
    }
    const uint32_t nb = wkp >> 5;
    if (e.payload.block.codes_row_stride_bytes != nb * 256u ||
        e.payload.block.scale_row_stride_bytes != nb ||
        e.payload.block.storage_scale_stride_bytes != nb) {
        return Status::invalid_state("mxfp4 linear: weight strides are not the native layout",
                                     __FILE__, __LINE__);
    }
    if (output == nullptr || act_codes == nullptr || act_scales == nullptr) {
        return Status::invalid_state("mxfp4 linear: null buffer", __FILE__, __LINE__);
    }
    if (output_row_stride != e.rows || e.output_col_offset != 0u) {
        return Status::unsupported("mxfp4 linear: padded row stride or column offset unsupported",
                                   __FILE__, __LINE__);
    }
    const bool out_bf16 = output_dtype == ValueDType::BF16;
    const bool out_f32 = output_dtype == ValueDType::F32;
    if (!out_bf16 && !out_f32) {
        return Status::invalid_state("mxfp4 linear: output dtype not BF16/F32", __FILE__, __LINE__);
    }
    const Mxfp4GemmSelectorInput sel{rows, e.rows, e.cols, wkp};
    const auto config = select_mxfp4_gemm_config(sel);
    if (!config) {
        return Status::unsupported("mxfp4 linear: selector declined shape", __FILE__, __LINE__);
    }
    const ::shelf::kernel::Mxfp4GemmOutputDType odt =
        out_bf16 ? ::shelf::kernel::Mxfp4GemmOutputDType::BF16
                 : ::shelf::kernel::Mxfp4GemmOutputDType::F32;
    const hipError_t herr = ::shelf::kernel::launch_gemm_mxfp4_w4a8_auto(
        *config,
        static_cast<const uint8_t*>(e.payload.block.codes),
        static_cast<const uint8_t*>(e.payload.block.scales),
        shelf::kernel::mxfp4_gemm_folds_row_ref(config->id) && e.payload.block.row_ref_exact &&
                e.payload.block.row_ref != nullptr
            ? static_cast<const uint8_t*>(e.payload.block.row_ref)
            : nullptr,
        reinterpret_cast<const int8_t*>(act_codes), act_scales,
        output, odt, rows, e.rows, wkp,
        e.payload.block.scale_row_stride_bytes, act_code_stride, act_scale_stride,
        output_row_stride, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("mxfp4 gemm launch", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_linear_bf16(
    const ::shelf::runtime::WeightSlot& e,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    void* output,
    ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (e.format != ::shelf::quantization::WeightFormat::Bf16 ||
        e.payload.bf16.data == nullptr || e.rows == 0u || e.cols == 0u ||
        input == nullptr || output == nullptr) {
        return Status::invalid_state("bf16 linear: invalid args", __FILE__, __LINE__);
    }
    const bool out_bf16 = output_dtype == ValueDType::BF16;
    const bool out_f32 = output_dtype == ValueDType::F32;
    if (!out_bf16 && !out_f32) {
        return Status::invalid_state("bf16 linear: output dtype not BF16/F32", __FILE__, __LINE__);
    }
    const ::shelf::bf16_t* weight = static_cast<const ::shelf::bf16_t*>(e.payload.bf16.data);
    void* out_ptr = static_cast<uint8_t*>(output) +
                    static_cast<std::size_t>(e.output_col_offset) * value_dtype_bytes(output_dtype);
    Bf16GemmSelectorInput lin;
    lin.rows = rows;
    lin.out_features = e.rows;
    lin.k = e.cols;
    lin.input_row_stride = input_row_stride;
    lin.weight_aligned16 = (reinterpret_cast<uintptr_t>(weight) & 15u) == 0u;
    lin.input_aligned16 = (reinterpret_cast<uintptr_t>(input) & 15u) == 0u;
    const auto config = select_bf16_gemm_config(lin);
    if (!config) {
        return Status::unsupported("bf16 linear: selector declined shape", __FILE__, __LINE__);
    }
    const ::shelf::kernel::Bf16GemmOutputDType odt =
        out_bf16 ? ::shelf::kernel::Bf16GemmOutputDType::BF16
                 : ::shelf::kernel::Bf16GemmOutputDType::F32;
    constexpr uint32_t kLtMinRows = 128u;
    hipError_t herr = hipErrorNotSupported;
    if (rows >= kLtMinRows) {
        herr = shelf::execution::gemm_bf16_lt(
            weight, input, out_ptr, rows, e.rows, e.cols,
            input_row_stride, output_row_stride, out_bf16, stream);
    }
    if (herr == hipErrorNotSupported) {
        herr = ::shelf::kernel::launch_gemm_bf16(
            *config, weight, input, out_ptr, odt,
            rows, e.rows, e.cols, input_row_stride, output_row_stride, stream);
    }
    if (herr != hipSuccess) {
        return Status::hip_error("bf16 gemm launch", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Result<bool> direct_linear_bf16_pair(
    const ::shelf::runtime::WeightSlot& w0,
    void* out0,
    ValueDType out0_dtype,
    uint32_t out0_row_stride,
    const ::shelf::runtime::WeightSlot& w1,
    void* out1,
    ValueDType out1_dtype,
    uint32_t out1_row_stride,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    uint32_t rows,
    hipStream_t stream) {
    if (rows == 0u || rows > ::shelf::kernel::kBf16GemmExactRowsKernelMax) return false;
    if (w0.format != ::shelf::quantization::WeightFormat::Bf16 ||
        w1.format != ::shelf::quantization::WeightFormat::Bf16 ||
        w0.payload.bf16.data == nullptr || w1.payload.bf16.data == nullptr ||
        w0.rows == 0u || w1.rows == 0u || w0.cols == 0u || w0.cols != w1.cols ||
        input == nullptr || out0 == nullptr || out1 == nullptr) {
        return false;
    }
    const bool o0_bf16 = out0_dtype == ValueDType::BF16;
    const bool o1_bf16 = out1_dtype == ValueDType::BF16;
    if ((!o0_bf16 && out0_dtype != ValueDType::F32) ||
        (!o1_bf16 && out1_dtype != ValueDType::F32)) {
        return false;
    }
    const ::shelf::bf16_t* wt0 = static_cast<const ::shelf::bf16_t*>(w0.payload.bf16.data);
    const ::shelf::bf16_t* wt1 = static_cast<const ::shelf::bf16_t*>(w1.payload.bf16.data);
    Bf16GemmSelectorInput s0{rows, w0.rows, w0.cols, input_row_stride,
                             (reinterpret_cast<uintptr_t>(wt0) & 15u) == 0u,
                             (reinterpret_cast<uintptr_t>(input) & 15u) == 0u};
    Bf16GemmSelectorInput s1{rows, w1.rows, w1.cols, input_row_stride,
                             (reinterpret_cast<uintptr_t>(wt1) & 15u) == 0u,
                             (reinterpret_cast<uintptr_t>(input) & 15u) == 0u};
    const auto c0 = select_bf16_gemm_config(s0);
    const auto c1 = select_bf16_gemm_config(s1);
    if (!c0 || !c1 ||
        c0->id != ::shelf::kernel::Bf16GemmConfigId::ExactRows ||
        c1->id != ::shelf::kernel::Bf16GemmConfigId::ExactRows) {
        return false;
    }
    void* p0 = static_cast<uint8_t*>(out0) +
               static_cast<std::size_t>(w0.output_col_offset) * value_dtype_bytes(out0_dtype);
    void* p1 = static_cast<uint8_t*>(out1) +
               static_cast<std::size_t>(w1.output_col_offset) * value_dtype_bytes(out1_dtype);
    const auto d0 = o0_bf16 ? ::shelf::kernel::Bf16GemmOutputDType::BF16
                            : ::shelf::kernel::Bf16GemmOutputDType::F32;
    const auto d1 = o1_bf16 ? ::shelf::kernel::Bf16GemmOutputDType::BF16
                            : ::shelf::kernel::Bf16GemmOutputDType::F32;
    const hipError_t herr = ::shelf::kernel::launch_gemm_bf16_exact_rows_pair(
        wt0, p0, d0, w0.rows, out0_row_stride,
        wt1, p1, d1, w1.rows, out1_row_stride,
        input, input_row_stride, rows, w0.cols, false, stream);
    if (herr == hipErrorNotSupported) return false;
    if (herr != hipSuccess) {
        return Status::hip_error("direct bf16 pair gemm launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return true;
}

Status direct_linear_int8_w32(
    const ::shelf::runtime::WeightSlot& e,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    void* output,
    ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (e.format != ::shelf::quantization::WeightFormat::Int8W32 ||
        e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
        e.rows == 0u || e.cols == 0u || (e.cols % 32u) != 0u || e.k_padded != e.cols ||
        input == nullptr || output == nullptr) {
        return Status::invalid_state("int8_w32 linear: invalid args", __FILE__, __LINE__);
    }
    const bool out_bf16 = output_dtype == ValueDType::BF16;
    const bool out_f32 = output_dtype == ValueDType::F32;
    if (!out_bf16 && !out_f32) {
        return Status::invalid_state("int8_w32 linear: output dtype not BF16/F32",
                                     __FILE__, __LINE__);
    }
    const uint64_t out_elem_bytes = out_bf16 ? sizeof(::shelf::bf16_t) : sizeof(float);
    void* out_ptr = static_cast<uint8_t*>(output) +
                    static_cast<std::size_t>(e.output_col_offset) * out_elem_bytes;
    if (e.prefill_w8a8 && out_bf16 && rows > ::shelf::kernel::kBf16GemmExactRowsKernelMax &&
        ::shelf::kernel::detail::device_supports_gfx12_wmma() &&
        (reinterpret_cast<uintptr_t>(input) & 15u) == 0u && (input_row_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(e.payload.block.codes) & 15u) == 0u) {
        const uint64_t codes_bytes = (static_cast<uint64_t>(rows) * e.cols + 255ull) & ~255ull;
        const uint64_t scales_bytes =
            static_cast<uint64_t>(rows) * (e.cols >> 5u) * sizeof(float);
        const uint64_t total_scratch = codes_bytes + scales_bytes;
        const uint64_t split_offset = (total_scratch + 255ull) & ~255ull;
        const uint64_t max_split_bytes =
            ::shelf::kernel::int8_w32_splitk_workspace_bytes(rows, e.rows, e.cols);
        const uint64_t in_bytes =
            (static_cast<uint64_t>(rows - 1u) * input_row_stride + e.cols) * sizeof(::shelf::bf16_t);
        const uint64_t out_bytes =
            (static_cast<uint64_t>(rows - 1u) * output_row_stride + e.rows) * sizeof(::shelf::bf16_t);
        auto disjoint = [](const void* a, uint64_t ab, const void* b, uint64_t bb) -> bool {
            const uint64_t pa = reinterpret_cast<uintptr_t>(a);
            const uint64_t pb = reinterpret_cast<uintptr_t>(b);
            return pa + ab <= pb || pb + bb <= pa;
        };
        uint8_t* scratch = nullptr;
        uint64_t scratch_cap = 0ull;
        const void* cands[3] = {ctx.exl3_accum, ctx.exl3_dense, ctx.exl3_xrot};
        const uint64_t caps[3] = {ctx.exl3_accum_bytes, ctx.exl3_dense_bytes,
                                  static_cast<uint64_t>(ctx.exl3_xrot_bytes)};
        const uint64_t full_scratch = max_split_bytes ? split_offset + max_split_bytes : total_scratch;
        for (uint64_t probe_bytes : {full_scratch, total_scratch}) {
            for (uint32_t ci = 0u; ci < 3u; ++ci) {
                if (cands[ci] == nullptr || caps[ci] < probe_bytes) continue;
                if ((reinterpret_cast<uintptr_t>(cands[ci]) & 15u) != 0u) continue;
                if (disjoint(cands[ci], probe_bytes, input, in_bytes) &&
                    disjoint(cands[ci], probe_bytes, output, out_bytes)) {
                    scratch = static_cast<uint8_t*>(const_cast<void*>(cands[ci]));
                    scratch_cap = probe_bytes;
                    break;
                }
            }
            if (scratch != nullptr || full_scratch == total_scratch) break;
        }
        if (scratch != nullptr) {
            float* scales_ptr = reinterpret_cast<float*>(scratch + codes_bytes);
            const hipError_t qerr = ::shelf::kernel::launch_quantize_bf16_to_int8_g32(
                input, input_row_stride, scratch, e.cols,
                scales_ptr, e.cols >> 5u, rows, e.cols, stream);
            if (qerr != hipSuccess) {
                return Status::hip_error("int8 g32 quantize launch", hipGetErrorString(qerr),
                                         __FILE__, __LINE__);
            }
            int32_t* split_ptr =
                scratch_cap > split_offset
                    ? reinterpret_cast<int32_t*>(scratch + split_offset)
                    : nullptr;
            const std::size_t split_bytes =
                scratch_cap > split_offset
                    ? static_cast<std::size_t>(scratch_cap - split_offset)
                    : 0u;
            const hipError_t derr = ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
                scratch, e.cols, scales_ptr, e.cols >> 5u,
                static_cast<const uint8_t*>(e.payload.block.codes),
                static_cast<const ::shelf::fp16_t*>(e.payload.block.scales), out_ptr,
                output_row_stride, ::shelf::kernel::Int8W32GemmOutputDType::BF16, rows, e.rows,
                e.cols, stream, split_ptr, split_bytes);
            if (derr != hipSuccess) {
                return Status::hip_error("int8 w32 w8a8 prequant launch", hipGetErrorString(derr),
                                         __FILE__, __LINE__);
            }
            record_physical_launch(2u);
            record_optimized_op();
            return Status::make_ok();
        }
    }
    const hipError_t herr = ::shelf::kernel::launch_linear_int8_w32(
        input, input_row_stride,
        static_cast<const uint8_t*>(e.payload.block.codes),
        static_cast<const ::shelf::fp16_t*>(e.payload.block.scales), out_ptr, output_row_stride,
        out_bf16 ? ::shelf::kernel::Int8W32GemmOutputDType::BF16
                 : ::shelf::kernel::Int8W32GemmOutputDType::F32,
        rows, e.rows, e.cols, stream, e.prefill_w8a8);
    if (herr != hipSuccess)
        return Status::hip_error("int8 w32 linear launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

bool exl3_mul24_use_dense(bool dense_ok, uint32_t n_rows, uint32_t dense_min_rows,
                          uint64_t rowsum_bytes) {
    return dense_ok && n_rows >= dense_min_rows &&
           static_cast<uint64_t>(n_rows) * sizeof(float) <= rowsum_bytes;
}

constexpr uint32_t kExl3DenseMinRows = 256u;
constexpr uint32_t kExl3Rb32MinRows = 64u;
constexpr float kExl3Int8FlagShare = 0.5f;

bool exl3_prefill_rb32_weight_ok(const ::shelf::runtime::WeightSlot& w) {
    return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
           w.payload.exl3.codes != nullptr &&
           w.payload.exl3.suh != nullptr && w.payload.exl3.svh != nullptr &&
           !w.has_exl3_linear_dense2b() &&
           (w.exl3_rate_blocks() || w.payload.exl3.half_rate ||
            w.payload.exl3.ka == 4u || w.payload.exl3.ka == 5u || w.payload.exl3.ka == 6u) &&
           w.experts == 1u && w.output_col_total == 0u && w.output_col_offset == 0u &&
           w.rows != 0u && w.cols != 0u && w.k_padded == w.cols &&
           (w.rows % 128u) == 0u && (w.cols % 128u) == 0u;
}

bool exl3_prefill_dense_producer_ok(
    const ::shelf::runtime::WeightSlot& w, uint32_t rows, const HostExecutionContext& ctx,
    const ::shelf::kernel::exl3_detail::mul24::WorkspaceLayout& layout) {
    return !ctx.tp_active && !ctx.tp_peer_armed &&
           w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
           w.payload.exl3.codes != nullptr &&
           w.payload.exl3.suh != nullptr && w.payload.exl3.svh != nullptr &&
           !w.exl3_rate_blocks() && !w.payload.exl3.half_rate &&
           !w.has_exl3_linear_dense2b() &&
           w.experts == 1u && w.output_col_total == 0u && w.output_col_offset == 0u &&
           w.rows != 0u && w.cols != 0u && w.k_padded == w.cols &&
           (w.rows % 256u) == 0u && (w.cols % 128u) == 0u && w.cols <= 32768u &&
           rows >= 32u && ctx.exl3_dense != nullptr && ctx.exl3_rowsum != nullptr &&
           layout.fits && layout.chunk_rows == rows &&
           (layout.code_stride % 16u) == 0u && (layout.scale_stride_bytes % 4u) == 0u &&
           exl3_mul24_use_dense(true, rows, kExl3DenseMinRows, ctx.exl3_rowsum_bytes);
}

bool exl3_grouped_projection_bits_match(uint32_t first_bits, uint32_t other_bits, uint32_t rows) {
    if (first_bits != 3u && other_bits != 3u) return first_bits == other_bits;
    return rows <= 16u && first_bits >= 3u && first_bits <= 4u && other_bits >= 3u && other_bits <= 4u;
}
// EXL3-INT8 (mul24): rotate + int8-quantize the activations, run the int8 WMMA GEMM that decodes the resident
// trellis on every read, then rotate the output back. The three launches share the EXL3 workspace of the executor:
// the xrot region holds the int8 codes and their scales, the accum region the F32 pre-rotation output.
Result<OptimizedLaunchResult> launch_linear_exl3_mul24_resolved(
    const ::shelf::runtime::WeightSlot& e,
    const HostResolvedValue& in,
    const HostResolvedValue& dst,
    uint32_t rows,
    bool out_bf16,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::kernel::Exl3SwigluProducer* producer,
    const ::shelf::kernel::Exl3GdnProducer* gdn_producer,
    const ::shelf::kernel::Exl3AttnProducer* attn_producer,
    BoundaryDeferred* deferred,
    const FinalProducer* final_producer,
    uint32_t output_slot) {
    if (rows == 0u) return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
    if (ctx.exl3_xrot == nullptr || ctx.exl3_accum == nullptr)
        return Status::invalid_state("exl3 int8 linear: no EXL3 workspace", __FILE__, __LINE__);

    const uint32_t n = e.rows, k = e.cols;
    const uint16_t* suh = static_cast<const uint16_t*>(e.payload.exl3.suh);
    const uint16_t* svh = static_cast<const uint16_t*>(e.payload.exl3.svh);
    const auto rotate = [&](const ::shelf::bf16_t* x, int8_t* codes, float* scales, uint32_t n_rows,
                            uint32_t code_stride, uint32_t scale_stride_bytes) {
        return final_producer ? launch_final_gather_norm_rotate(
            *final_producer, suh, codes, scales, n_rows, code_stride, scale_stride_bytes, stream) :
            attn_producer ? ::shelf::kernel::launch_exl3_attn_rotate_rows(
                *attn_producer, suh, codes, scales, n_rows, k, code_stride, scale_stride_bytes, stream) :
            gdn_producer ? ::shelf::kernel::launch_exl3_gdn_rotate_rows(
                *gdn_producer, suh, codes, scales, n_rows, k, code_stride, scale_stride_bytes, stream) :
            producer ? ::shelf::kernel::launch_exl3_swiglu_rotate_rows(
                *producer, suh, codes, scales, n_rows, k, code_stride, scale_stride_bytes, stream) :
            ::shelf::kernel::launch_exl3_mul24_rotate_quantize(
                x, in.row_stride, suh, codes, scales, n_rows, k, code_stride, scale_stride_bytes, stream);
    };
    const uint32_t screen_hot = std::min(ctx.head_screen_hot, n / 128u);
    const uint32_t screen_code_stride = k;
    const uint32_t screen_scale_stride_bytes = ((k / 128u) * 4u + 15u) & ~15u;
    const uint64_t screen_scales_offset =
        (static_cast<uint64_t>(rows) * screen_code_stride + 255ull) & ~255ull;
    const uint64_t screen_xrot_bytes =
        screen_scales_offset + static_cast<uint64_t>(rows) * screen_scale_stride_bytes;
    const std::size_t screen_scratch =
        (!out_bf16 &&
         ctx.head_screen_codes != nullptr &&
         ctx.head_screen_scales != nullptr &&
         ctx.head_screen_mode != ::shelf::kernel::HeadScreenMode::Off &&
         e.payload.exl3.codes == ctx.head_screen_source &&
         !e.vocab_sharded && e.output_col_total == 0u &&
         e.payload.exl3.ka == 6u && !e.payload.exl3.half_rate &&
         e.exl3_rate_blocks() == nullptr &&
         rows <= ::shelf::kernel::kHeadScreenMaxRows &&
         n <= ::shelf::kernel::kHeadScreenMaxBlocks * 128u &&
         dst.row_stride >= n && (dst.row_stride % 4u) == 0u &&
         e.output_col_offset == 0u && e.output_col_total == 0u &&
         screen_xrot_bytes <= ctx.exl3_xrot_bytes)
        ? ::shelf::kernel::head_screen_scratch_bytes(rows, n, k, screen_hot)
        : 0u;
    if (screen_scratch != 0u && ctx.exl3_accum_bytes >= screen_scratch) {
        int8_t* codes = reinterpret_cast<int8_t*>(ctx.exl3_xrot);
        float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_xrot) + screen_scales_offset);
        const ::shelf::bf16_t* x = reinterpret_cast<const ::shelf::bf16_t*>(in.ptr);
        hipError_t herr = rotate(x, codes, scales, rows, screen_code_stride, screen_scale_stride_bytes);
        if (herr == hipSuccess) {
            ::shelf::kernel::HeadScreenArgs screen_args{
                ctx.head_screen_codes,
                ctx.head_screen_scales,
                static_cast<const uint16_t*>(e.payload.exl3.codes),
                svh,
                codes,
                scales,
                static_cast<float*>(dst.ptr),
                ctx.exl3_accum,
                rows,
                n,
                k,
                screen_code_stride,
                screen_scale_stride_bytes / 4u,
                dst.row_stride,
                screen_hot,
                ctx.head_screen_mode,
                false,
                ctx.mtp_draft};
            herr = ::shelf::kernel::launch_head_screen_exl3_mul24(screen_args, stream);
        }
        if (herr != hipSuccess)
            return Status::hip_error("exl3 int8 launch", hipGetErrorString(herr), __FILE__, __LINE__);
        record_physical_launch(screen_hot == 0u ? 3u : (rows == 1u ? 5u : 6u));
        record_optimized_op();
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
    }

    const uint32_t out_elem_bytes = out_bf16 ? 2u : 4u;
    constexpr uint32_t dense_min_rows = kExl3DenseMinRows;
    constexpr float flag_share = kExl3Int8FlagShare;
    const bool super64 = (n % 256u) == 0u && (k % 64u) == 0u;
    const bool plamo_prefill = e.has_exl3_linear_dense2b();
    if (ctx.use_batched_exl3 && !ctx.tp_peer_armed && !gdn_producer &&
        rows >= kExl3Rb32MinRows) {
        const uint32_t rb32_code_stride = k;
        const uint32_t rb32_scale_stride_bytes = ((k / 128u) * 4u + 15u) & ~15u;
        const uint64_t rb32_scales_offset =
            (static_cast<uint64_t>(rows) * rb32_code_stride + 255ull) & ~255ull;
        const uint64_t rb32_xrot_bytes =
            rb32_scales_offset + static_cast<uint64_t>(rows) * rb32_scale_stride_bytes;
        const uint64_t bytes_per_nb = 128ull * static_cast<uint64_t>(k);
        const uint32_t rb32_max_nbc = (ctx.exl3_dense != nullptr && bytes_per_nb != 0u)
            ? static_cast<uint32_t>(std::min<uint64_t>(n / 128u, ctx.exl3_dense_bytes / bytes_per_nb))
            : 0u;
        const uint32_t rb32_ctl_words = rb32_max_nbc * 3u;
        const bool rb32_f32_ok = !out_bf16 && !e.exl3_rate_blocks() && !e.payload.exl3.half_rate &&
            (e.payload.exl3.ka == 4u || e.payload.exl3.ka == 6u) && !ctx.tp_peer_armed &&
            (dst.row_stride % 4u) == 0u;
        const bool rb32_attn_ok = attn_producer == nullptr ||
            ((attn_producer->input_stride % 4u) == 0u && (attn_producer->gate_stride % 4u) == 0u);
        const bool rb32_full_ok = (out_bf16 || rb32_f32_ok) && !plamo_prefill &&
            rb32_attn_ok &&
            exl3_prefill_rb32_weight_ok(e) &&
            (rb32_code_stride % 16u) == 0u && (rb32_scale_stride_bytes % 4u) == 0u &&
            rb32_xrot_bytes <= ctx.exl3_xrot_bytes &&
            (!out_bf16 || (dst.row_stride % 2u) == 0u) &&
            rb32_max_nbc > 0u && ctx.exl3_accum != nullptr &&
            ctx.exl3_accum_bytes >= static_cast<uint64_t>(rb32_ctl_words) * 4u &&
            deferred == nullptr;
        if (rb32_full_ok) {
            int8_t* rb_codes = reinterpret_cast<int8_t*>(ctx.exl3_xrot);
            float* rb_scales = reinterpret_cast<float*>(
                static_cast<uint8_t*>(ctx.exl3_xrot) + rb32_scales_offset);
            uint32_t* const ctl = reinterpret_cast<uint32_t*>(ctx.exl3_accum);
            const ::shelf::bf16_t* x = reinterpret_cast<const ::shelf::bf16_t*>(in.ptr);
            void* out_ptr = static_cast<uint8_t*>(dst.ptr) +
                static_cast<uint64_t>(e.output_col_offset) * out_elem_bytes;
            hipError_t herr = hipSuccess;
            if (final_producer) {
                herr = launch_final_gather_norm_rotate(
                    *final_producer, suh, rb_codes, rb_scales, rows, rb32_code_stride,
                    rb32_scale_stride_bytes, stream, ctl, rb32_ctl_words);
            } else if (attn_producer) {
                herr = ::shelf::kernel::launch_exl3_attn_sigmoid_mul_rotate_quantize_f4(
                    attn_producer->input, attn_producer->input_stride, attn_producer->gate,
                    attn_producer->gate_stride, suh, rb_codes, rb_scales, rows, k,
                    rb32_code_stride, rb32_scale_stride_bytes, stream, ctl, rb32_ctl_words);
            } else if (producer) {
                herr = ::shelf::kernel::launch_exl3_swiglu_rotate_quantize_f4(
                    producer->gate, producer->gate_stride, producer->up, producer->up_stride,
                    suh, rb_codes, rb_scales, rows, k, rb32_code_stride, rb32_scale_stride_bytes,
                    producer->intermediate, stream, ctl, rb32_ctl_words);
            } else if ((in.row_stride % 4u) == 0u) {
                herr = ::shelf::kernel::launch_exl3_mul24_rotate_quantize_fast(
                    x, in.row_stride, suh, rb_codes, rb_scales, rows, k, rb32_code_stride,
                    rb32_scale_stride_bytes, stream, ctl, rb32_ctl_words);
            } else {
                herr = ::shelf::kernel::launch_exl3_mul24_rotate_quantize(
                    x, in.row_stride, suh, rb_codes, rb_scales, rows, k, rb32_code_stride,
                    rb32_scale_stride_bytes, stream);
                if (herr == hipSuccess)
                    herr = hipMemsetAsync(ctl, 0, static_cast<size_t>(rb32_ctl_words) * 4u, stream);
            }
            if (herr == hipSuccess) {
                herr = ::shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
                    rb_codes, rb_scales, rb32_code_stride, rb32_scale_stride_bytes,
                    static_cast<const uint16_t*>(e.payload.exl3.codes), e.payload.exl3.ka,
                    static_cast<int8_t*>(ctx.exl3_dense), ctl, svh, out_ptr, dst.row_stride,
                    rows, n, k, stream, false, e.payload.exl3.half_rate, e.exl3_rate_blocks(),
                    nullptr, !out_bf16, ctx.exl3_dense_bytes);
                if (herr == hipSuccess) {
                    record_physical_launch(2u);
                    record_optimized_op();
                    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
                }
            }
            return Status::hip_error("exl3 int8 rb32 launch", hipGetErrorString(herr), __FILE__, __LINE__);
        }
    }

    const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
        rows, n, k, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
    if (layout.chunk_rows == 0u)
        return Status::insufficient_memory(
            "exl3 int8 linear: workspace smaller than one row (n=" +
                std::to_string(n) + " k=" + std::to_string(k) + ")", __FILE__, __LINE__);
    const uint32_t chunk = layout.chunk_rows;
    if ((producer || gdn_producer || attn_producer || final_producer) && chunk != rows)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    const uint32_t scratch_rows = layout.scratch_rows;
    const uint32_t code_stride = layout.code_stride;
    const uint32_t scale_stride_bytes = layout.scale_stride_bytes;
    int8_t* codes = reinterpret_cast<int8_t*>(static_cast<uint8_t*>(ctx.exl3_xrot) + layout.codes_offset);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_xrot) + layout.scales_offset);
    float* yprime = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_accum) + layout.yprime_offset);
    const bool dense_ok = ctx.exl3_dense != nullptr && ctx.exl3_rowsum != nullptr && layout.fits;
    uint32_t launches = 0;
    for (uint32_t r0 = 0; r0 < rows; r0 += chunk) {
        const uint32_t n_rows = std::min(chunk, rows - r0);
        const bool rb32_ok = n_rows >= dense_min_rows &&
            out_bf16 && !plamo_prefill && exl3_prefill_rb32_weight_ok(e) &&
            (code_stride % 16u) == 0u && (scale_stride_bytes % 4u) == 0u &&
            layout.scales_offset + static_cast<uint64_t>(n_rows) * scale_stride_bytes <= ctx.exl3_xrot_bytes &&
            (dst.row_stride % 2u) == 0u && ctx.exl3_dense != nullptr && ctx.exl3_accum != nullptr &&
            static_cast<uint64_t>(n) * k <= ctx.exl3_dense_bytes &&
            ctx.exl3_accum_bytes >= static_cast<uint64_t>(n / 128u) * 12u &&
            final_producer == nullptr && deferred == nullptr;
        const bool super64_fused = super64 && out_bf16 && !plamo_prefill;
        const bool prod_dense_ok =
            !ctx.tp_active && !ctx.tp_peer_armed && n_rows >= 32u && k <= 32768u &&
            (code_stride % 16u) == 0u && (scale_stride_bytes % 4u) == 0u &&
            ((attn_producer != nullptr &&
              (attn_producer->input_stride % 4u) == 0u && (attn_producer->gate_stride % 4u) == 0u) ||
             (gdn_producer != nullptr &&
              (gdn_producer->input_stride % 4u) == 0u && (gdn_producer->gate_stride % 4u) == 0u));
        const bool use_dense =
            !e.exl3_rate_blocks() && !e.payload.exl3.half_rate && !producer && !final_producer &&
            ((!gdn_producer && !attn_producer) || prod_dense_ok) &&
            super64 && exl3_mul24_use_dense(dense_ok, n_rows, dense_min_rows, ctx.exl3_rowsum_bytes);
        const ::shelf::bf16_t* x = reinterpret_cast<const ::shelf::bf16_t*>(in.ptr) + static_cast<size_t>(r0) * in.row_stride;
        void* out_ptr = static_cast<uint8_t*>(dst.ptr) +
            (static_cast<uint64_t>(e.output_col_offset) + static_cast<uint64_t>(r0) * dst.row_stride) * out_elem_bytes;
        const auto out_dtype =
            out_bf16 ? ::shelf::kernel::Exl3OutputDType::BF16 : ::shelf::kernel::Exl3OutputDType::F32;
        hipError_t herr = hipSuccess;
        bool done = false;
        if (rb32_ok) {
            uint32_t* const ctl = reinterpret_cast<uint32_t*>(ctx.exl3_accum);
            const uint32_t ctl_words = (n / 128u) * 3u;
            if (attn_producer) {
                herr = ::shelf::kernel::launch_exl3_attn_sigmoid_mul_rotate_quantize_f4(
                    attn_producer->input, attn_producer->input_stride, attn_producer->gate,
                    attn_producer->gate_stride, suh, codes, scales, n_rows, k,
                    code_stride, scale_stride_bytes, stream, ctl, ctl_words);
            } else if (gdn_producer) {
                herr = ::shelf::kernel::launch_exl3_gdn_norm_gate_rotate_quantize_f4(
                    gdn_producer->input, gdn_producer->input_stride, gdn_producer->weight,
                    gdn_producer->gate, gdn_producer->gate_stride, suh, codes, scales,
                    gdn_producer->eps, n_rows, k, 128u, code_stride, scale_stride_bytes,
                    stream, ctl, ctl_words, gdn_producer->sigmoid_gate);
            } else if (producer) {
                herr = ::shelf::kernel::launch_exl3_swiglu_rotate_quantize_f4(
                    producer->gate, producer->gate_stride, producer->up, producer->up_stride,
                    suh, codes, scales, n_rows, k, code_stride, scale_stride_bytes,
                    producer->intermediate, stream, ctl, ctl_words);
            } else if ((in.row_stride % 4u) == 0u) {
                herr = ::shelf::kernel::launch_exl3_mul24_rotate_quantize_fast(
                    x, in.row_stride, suh, codes, scales, n_rows, k, code_stride,
                    scale_stride_bytes, stream, ctl, ctl_words);
            } else {
                herr = ::shelf::kernel::launch_exl3_mul24_rotate_quantize(
                    x, in.row_stride, suh, codes, scales, n_rows, k, code_stride,
                    scale_stride_bytes, stream);
                if (herr == hipSuccess)
                    herr = hipMemsetAsync(ctl, 0, static_cast<size_t>(ctl_words) * 4u, stream);
            }
            if (herr == hipSuccess) {
                ++launches;
                const bool peer_write =
                    ctx.tp_peer_armed && ctx.tp_peer_out != nullptr &&
                    output_slot != UINT32_MAX && output_slot == ctx.tp_peer_value &&
                    r0 == 0u && n_rows == rows && rows == ctx.actual_rows &&
                    e.output_col_offset == 0u && e.output_col_total == 0u &&
                    dst.row_stride == n && (dst.row_stride & 7u) == 0u &&
                    (reinterpret_cast<uintptr_t>(dst.ptr) & 15u) == 0u &&
                    (reinterpret_cast<uintptr_t>(ctx.tp_peer_out) & 15u) == 0u;
                herr = ::shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
                    codes, scales, code_stride, scale_stride_bytes,
                    static_cast<const uint16_t*>(e.payload.exl3.codes), e.payload.exl3.ka,
                    static_cast<int8_t*>(ctx.exl3_dense), ctl, svh, out_ptr, dst.row_stride,
                    n_rows, n, k, stream, false, e.payload.exl3.half_rate, e.exl3_rate_blocks(),
                    peer_write ? ctx.tp_peer_out : nullptr);
                if (herr == hipSuccess) {
                    if (peer_write) ctx.tp_peer_written = true;
                    ++launches;
                    done = true;
                }
            }
        } else if (use_dense) {
            float* rowscale = static_cast<float*>(ctx.exl3_rowsum);
            int8_t* dense = static_cast<int8_t*>(ctx.exl3_dense);
            uint8_t* xr = static_cast<uint8_t*>(ctx.exl3_xrot);
            int32_t* slots = reinterpret_cast<int32_t*>(xr + layout.slots_offset);
            uint32_t* count = reinterpret_cast<uint32_t*>(xr + layout.count_offset);
            int8_t* codes_f = reinterpret_cast<int8_t*>(xr + layout.flagged_codes_offset);
            float* scales_f = reinterpret_cast<float*>(xr + layout.flagged_scales_offset);
            float* yprime2 = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_accum) + layout.flagged_yprime_offset);
            const uint32_t cap = static_cast<uint32_t>(::shelf::kernel::exl3_mul24_flag_cap(n_rows));
            const bool row_rq_fuse = n_rows >= 32u && k <= 32768u &&
                (code_stride % 16u) == 0u && (scale_stride_bytes % 4u) == 0u &&
                (attn_producer != nullptr || gdn_producer != nullptr ||
                 ((in.row_stride % 4u) == 0u && (reinterpret_cast<uintptr_t>(x) & 7u) == 0u));
            if (row_rq_fuse) {
                const uint32_t timing = semantic_timing_enabled() ? semantic_timing_start(stream) : 0xffffffffu;
                if (attn_producer != nullptr) {
                    herr = ::shelf::kernel::launch_exl3_mul24_attn_sigmoid_mul_rotate_quantize_rowscale(
                        attn_producer->input, attn_producer->input_stride, attn_producer->gate,
                        attn_producer->gate_stride, suh, codes, scales, rowscale, slots, count,
                        codes_f, scales_f, n_rows, cap, k, code_stride, scale_stride_bytes,
                        flag_share, stream);
                } else if (gdn_producer != nullptr) {
                    herr = ::shelf::kernel::launch_exl3_mul24_gdn_norm_gate_rotate_quantize_rowscale(
                        gdn_producer->input, gdn_producer->input_stride, gdn_producer->weight,
                        gdn_producer->gate, gdn_producer->gate_stride, suh, codes, scales,
                        rowscale, slots, count, codes_f, scales_f, gdn_producer->eps,
                        gdn_producer->sigmoid_gate, n_rows, cap, k, code_stride,
                        scale_stride_bytes, flag_share, stream);
                } else {
                    herr = ::shelf::kernel::launch_exl3_mul24_rotate_quantize_rowscale(
                        x, in.row_stride, suh, codes, scales, rowscale, slots, count, codes_f, scales_f,
                        n_rows, cap, k, code_stride, scale_stride_bytes, flag_share, stream);
                }
                if (semantic_timing_enabled())
                    semantic_timing_finish(stream, timing, 0xffff0000u,
                                           static_cast<uint32_t>(SemPath::Optimized), 0);
            } else {
                {
                    const uint32_t timing = semantic_timing_enabled() ? semantic_timing_start(stream) : 0xffffffffu;
                    herr = ::shelf::kernel::launch_exl3_mul24_rotate_quantize(
                        x, in.row_stride, suh, codes, scales, n_rows, k, code_stride,
                        scale_stride_bytes, stream, count, slots);
                    if (semantic_timing_enabled())
                        semantic_timing_finish(stream, timing, 0xffff0000u,
                                               static_cast<uint32_t>(SemPath::Optimized), 0);
                }
                if (herr == hipSuccess) {
                    const uint32_t timing = semantic_timing_enabled() ? semantic_timing_start(stream) : 0xffffffffu;
                    herr = ::shelf::kernel::launch_exl3_mul24_rowscale_fused(
                        codes, scales, rowscale, slots, count, codes_f, scales_f, n_rows, cap, k, code_stride,
                        scale_stride_bytes, flag_share, stream);
                    if (semantic_timing_enabled())
                        semantic_timing_finish(stream, timing, 0xffff0001u,
                                               static_cast<uint32_t>(SemPath::Optimized), 0);
                }
            }
            if (herr == hipSuccess) {
                herr = ::shelf::kernel::launch_exl3_mul24_recon_super64(
                    static_cast<const uint16_t*>(e.payload.exl3.codes), e.payload.exl3.ka, dense, n, k, stream);
            }
            if (herr == hipSuccess) {
                herr = super64_fused
                    ? ::shelf::kernel::launch_exl3_mul24_prefill_super64_fused(
                          codes, static_cast<const int8_t*>(dense), rowscale, slots, svh,
                          out_ptr, dst.row_stride, n_rows, n, k, stream)
                    : ::shelf::kernel::launch_exl3_mul24_prefill_super64(
                          codes, static_cast<const int8_t*>(dense),
                          reinterpret_cast<int32_t*>(yprime), n_rows, n, k, stream);
            }
            // The flagged rows (count of them, at most cap) go through the fused per-group kernel.
            if (herr == hipSuccess) {
                const uint32_t timing = semantic_timing_enabled() ? semantic_timing_start(stream) : 0xffffffffu;
                if (plamo_prefill)
                    herr = ::shelf::kernel::launch_plamo_exl3_flagged_gemm(
                        codes_f, scales_f, code_stride, scale_stride_bytes,
                        static_cast<const uint16_t *>(e.payload.exl3.codes), e.payload.exl3.ka,
                        yprime2, cap, count, n, k, stream);
                else
                    herr = ::shelf::kernel::launch_exl3_mul24_gemm(
                        codes_f, scales_f, code_stride, scale_stride_bytes,
                        static_cast<const uint16_t *>(e.payload.exl3.codes), e.payload.exl3.ka,
                        yprime2, cap, n, k, 1u, stream, count);
                if (semantic_timing_enabled())
                    semantic_timing_finish(stream, timing, 0xffff0004u,
                                           static_cast<uint32_t>(SemPath::Optimized), 0);
            }
            if (herr == hipSuccess) {
                const uint32_t timing = semantic_timing_enabled() ? semantic_timing_start(stream) : 0xffffffffu;
                if (super64_fused)
                    herr = ::shelf::kernel::launch_exl3_mul24_rotate_out_i32_flagged(
                        rowscale, slots, yprime2, svh, out_ptr, n_rows, n,
                        dst.row_stride, stream);
                else if (plamo_prefill)
                    herr = ::shelf::kernel::launch_plamo_exl3_rotate_out_i32(
                        static_cast<const int32_t *>(ctx.exl3_accum), rowscale, slots, yprime2, svh,
                        out_ptr, out_bf16, n_rows, n, dst.row_stride, stream);
                else
                    herr = ::shelf::kernel::launch_exl3_mul24_rotate_out_i32(
                        static_cast<const int32_t *>(ctx.exl3_accum), rowscale, slots, yprime2, svh,
                        out_ptr, out_dtype, n_rows, n, dst.row_stride, stream);
                if (semantic_timing_enabled())
                    semantic_timing_finish(stream, timing, 0xffff0005u,
                                           static_cast<uint32_t>(SemPath::Optimized), 0);
            }
            done = herr == hipSuccess;
            launches += done ? (row_rq_fuse ? 5u : 6u) : 0u;
        }
        if (!done && herr == hipSuccess) {
            const uint32_t split_rows =
                ctx.splitk_tuning_rows != 0u ? ctx.splitk_tuning_rows : n_rows;
            uint32_t splits = ::shelf::kernel::exl3_mul24_gemm_splits(split_rows, n, k, scratch_rows, e.payload.exl3.ka);
            if (e.has_exl3_split4() && ctx.num_prefill_requests == 0u && ctx.splitk_tuning_rows == 0u &&
                n_rows > 16u && n_rows <= 64u && scratch_rows >= 4u * n_rows)
                splits = 4u;
            herr = rotate(x, codes, scales, n_rows, code_stride, scale_stride_bytes);
            if (herr == hipSuccess)
                herr = ::shelf::kernel::launch_exl3_mul24_gemm(
                    codes, scales, code_stride, scale_stride_bytes,
                    static_cast<const uint16_t*>(e.payload.exl3.codes), e.payload.exl3.ka,
                    yprime, n_rows, n, k, splits, stream, nullptr, e.payload.exl3.half_rate, e.exl3_rate_blocks());
            const bool can_defer = deferred && r0 == 0u && n_rows == rows && n == 5120u &&
                out_bf16 && e.output_col_total == 0u && !e.has_exl3_linear_dense2b() && rows <= 16u;
            if (herr == hipSuccess && can_defer) {
                *deferred = {yprime, svh, out_ptr, rows, n, dst.row_stride, splits};
            } else if (herr == hipSuccess) {
                herr = ::shelf::kernel::launch_exl3_mul24_rotate_out(
                    yprime, svh, out_ptr, out_dtype, n_rows, n, dst.row_stride, splits, stream);
            }
            launches += can_defer ? 2u : 3u;
        }
        if (herr != hipSuccess)
            return Status::hip_error("exl3 int8 launch", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(launches);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

namespace {

thread_local bool g_kernel_mode_override_active = false;
thread_local KernelMode g_kernel_mode_override = KernelMode::Auto;

}

KernelMode current_kernel_mode() noexcept {
    return g_kernel_mode_override_active ? g_kernel_mode_override : KernelMode::Auto;
}

Result<KernelMode> read_kernel_mode() {
    return current_kernel_mode();
}

ScopedKernelModeOverride::ScopedKernelModeOverride(KernelMode mode) noexcept
    : had_previous_(g_kernel_mode_override_active), previous_(g_kernel_mode_override) {
    g_kernel_mode_override_active = true;
    g_kernel_mode_override = mode;
}

ScopedKernelModeOverride::~ScopedKernelModeOverride() noexcept {
    g_kernel_mode_override_active = had_previous_;
    g_kernel_mode_override = previous_;
}

hipError_t launch_boundary_rotate_fast(const ::shelf::kernel::PlamoExl3ProjectionGroup&,
    const __hip_bfloat16*, const __hip_bfloat16*, __hip_bfloat16*,
    const __hip_bfloat16*, __hip_bfloat16*, uint32_t, uint32_t, uint32_t, uint32_t, float, hipStream_t);

hipError_t launch_boundary_out_rotate_fast(const ::shelf::kernel::PlamoExl3ProjectionGroup&, const BoundaryDeferred&,
    const __hip_bfloat16*, __hip_bfloat16*, const __hip_bfloat16*, __hip_bfloat16*,
    uint32_t, uint32_t, uint32_t, float, bool, hipStream_t);

Result<bool> direct_exl3_grouped_projections(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    uint32_t rows,
    uint32_t count,
    const DirectExl3GroupTarget* targets,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const DirectExl3BoundaryFusion* boundary,
    ::shelf::bf16_t* b1_swiglu_out,
    uint32_t b1_swiglu_stride) {
    if (rows == 0u || count < 2u || count > 4u || targets == nullptr ||
        input == nullptr || ctx.exl3_xrot == nullptr || ctx.exl3_accum == nullptr ||
        ctx.layer_override_count != 0u || ctx.value_trace != nullptr) {
        return false;
    }
    auto valid_proj_weight = [](const ::shelf::runtime::WeightSlot& w, uint32_t r) {
        if (w.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
            w.has_exl3_linear_dense2b() || w.experts != 1u || w.k_padded != w.cols ||
            w.rows == 0u || (w.rows % 128u) != 0u ||
            w.output_col_total != 0u || w.output_col_offset != 0u ||
            !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh) {
            return false;
        }
        if (r > 16u) {
            return !w.exl3_rate_blocks() && !w.payload.exl3.half_rate &&
                   (w.payload.exl3.ka == 4u || w.payload.exl3.ka == 5u || w.payload.exl3.ka == 6u);
        }
        if (w.exl3_rate_blocks()) return w.payload.exl3.ka == 0u && !w.payload.exl3.half_rate;
        return w.payload.exl3.half_rate ? (w.payload.exl3.ka >= 2u && w.payload.exl3.ka <= 4u)
                                        : (w.payload.exl3.ka >= 3u && w.payload.exl3.ka <= 6u);
    };
    const auto& w0 = *targets[0].weight;
    const bool small_batch_only = w0.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
        (w0.exl3_rate_blocks() != nullptr || w0.payload.exl3.half_rate || w0.payload.exl3.ka == 3u);
    if (!valid_proj_weight(w0, rows) || rows > (small_batch_only ? 16u : 64u)) return false;
    const bool custom_prefill =
        (rows > 16u && ctx.num_prefill_requests != 0u) ||
        (ctx.use_batched_exl3 && rows >= kExl3Rb32MinRows && exl3_prefill_rb32_weight_ok(w0) &&
         ctx.exl3_dense != nullptr && ctx.exl3_dense_bytes >= 128ull * w0.cols);
    if (custom_prefill) return false;
    const bool allow_mixed_group = rows <= 16u;
    auto bits_match = [&](const ::shelf::runtime::WeightSlot& w) {
        if (allow_mixed_group) return valid_proj_weight(w, rows);
        return valid_proj_weight(w, rows) &&
               w0.payload.exl3.ka == w.payload.exl3.ka &&
               w0.payload.exl3.half_rate == w.payload.exl3.half_rate &&
               w0.exl3_rate_blocks() == w.exl3_rate_blocks();
    };
    if (boundary != nullptr) {
        if (ctx.tp_active || rows > 16u || w0.cols != 5120u ||
            boundary->res_a == nullptr || boundary->res_b == nullptr ||
            boundary->residual_out == nullptr || boundary->norm_weight == nullptr ||
            boundary->norm_output == nullptr || boundary->norm_output != input) {
            return false;
        }
        if (boundary->deferred != nullptr &&
            (boundary->deferred->splits == 12u || boundary->deferred->rows != rows ||
             boundary->deferred->features != 5120u || !boundary->deferred->yprime ||
             !boundary->deferred->svh)) {
            return false;
        }
    }

    ::shelf::kernel::PlamoExl3ProjectionGroup group{};
    ::shelf::kernel::PlamoExl3ProjectionRates proj_rates{};
    group.input = input;
    group.rows = rows;
    group.k = w0.cols;
    group.input_stride = input_stride;
    group.scale_stride_bytes = (group.k / 128u * 4u + 15u) & ~15u;
    group.count = count;
    uint64_t xoffset = 0u;
    uint64_t yoffset = 0u;
    auto align256 = [](uint64_t offset) { return (offset + 255u) & ~uint64_t{255u}; };

    for (uint32_t j = 0u; j < count; ++j) {
        if (targets[j].weight == nullptr || targets[j].output == nullptr ||
            (targets[j].output_stride % 4u) != 0u) {
            return false;
        }
        const auto& w = *targets[j].weight;
        if (!bits_match(w) || w.cols != group.k) return false;
        if (w.payload.exl3.ka == 3u && !w.payload.exl3.half_rate) group.three_bit_mask |= 1u << j;
        proj_rates.rate_x2[j] = w.exl3_rate_blocks()
            ? 0u
            : static_cast<uint8_t>(2u * w.payload.exl3.ka + (w.payload.exl3.half_rate ? 1u : 0u));
        proj_rates.rate_blocks[j] = w.exl3_rate_blocks();
        const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
            rows, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
        if (layout.chunk_rows != rows) return false;
        auto& p = group.p[j];
        p.n = w.rows;
        p.out_stride = targets[j].output_stride;
        p.out = targets[j].output;
        p.trellis = static_cast<const uint16_t*>(w.payload.exl3.codes);
        p.suh = static_cast<const uint16_t*>(w.payload.exl3.suh);
        p.svh = static_cast<const uint16_t*>(w.payload.exl3.svh);
        const uint32_t scratch_rows = static_cast<uint32_t>(std::min<uint64_t>(
            ctx.exl3_accum_bytes / (static_cast<uint64_t>(p.n) * 4u), UINT32_MAX));
        const uint32_t split_rows =
            ctx.splitk_tuning_rows != 0u ? ctx.splitk_tuning_rows : rows;
        p.splits = ::shelf::kernel::exl3_mul24_gemm_splits(
            split_rows, p.n, group.k, scratch_rows, w.payload.exl3.ka);
        xoffset = align256(xoffset);
        p.codes = reinterpret_cast<int8_t*>(static_cast<uint8_t*>(ctx.exl3_xrot) + xoffset);
        xoffset += static_cast<uint64_t>(rows) * group.k;
        xoffset = align256(xoffset);
        p.scales = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_xrot) + xoffset);
        xoffset += static_cast<uint64_t>(rows) * group.scale_stride_bytes;
        yoffset = align256(yoffset);
        p.yprime = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_accum) + yoffset);
        yoffset += static_cast<uint64_t>(rows) * p.n * p.splits * 4u;
        if (xoffset > ctx.exl3_xrot_bytes || yoffset > ctx.exl3_accum_bytes) return false;
    }
    if (group.three_bit_mask == (1u << count) - 1u) group.three_bit_mask = 0u;
    if (b1_swiglu_out != nullptr &&
        (boundary != nullptr || rows > 16u || count != 2u ||
         group.p[0].splits != group.p[1].splits || group.p[0].n != group.p[1].n)) {
        b1_swiglu_out = nullptr;
        b1_swiglu_stride = 0u;
    }
    hipError_t err = hipSuccess;
    if (boundary != nullptr) {
        if (boundary->deferred != nullptr) {
            const auto* other_in = reinterpret_cast<const __hip_bfloat16*>(
                boundary->deferred_is_first ? boundary->res_b : boundary->res_a);
            const uint32_t other_stride =
                boundary->deferred_is_first ? boundary->res_b_stride : boundary->res_a_stride;
            err = launch_boundary_out_rotate_fast(
                group, *boundary->deferred, other_in,
                reinterpret_cast<__hip_bfloat16*>(boundary->residual_out),
                reinterpret_cast<const __hip_bfloat16*>(boundary->norm_weight),
                reinterpret_cast<__hip_bfloat16*>(boundary->norm_output),
                other_stride, boundary->residual_out_stride, boundary->norm_output_stride,
                boundary->eps, boundary->deferred_is_first, stream);
        } else {
            err = launch_boundary_rotate_fast(
                group,
                reinterpret_cast<const __hip_bfloat16*>(boundary->res_a),
                reinterpret_cast<const __hip_bfloat16*>(boundary->res_b),
                reinterpret_cast<__hip_bfloat16*>(boundary->residual_out),
                reinterpret_cast<const __hip_bfloat16*>(boundary->norm_weight),
                reinterpret_cast<__hip_bfloat16*>(boundary->norm_output),
                boundary->res_a_stride, boundary->res_b_stride,
                boundary->residual_out_stride, boundary->norm_output_stride,
                boundary->eps, stream);
        }
        if (err != hipSuccess) {
            return Status::hip_error("direct exl3 boundary rotate", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    uint32_t launch_count = 0u;
    err = ::shelf::kernel::launch_plamo_exl3_projection(
        group, w0.payload.exl3.ka, stream, &launch_count,
        false, boundary != nullptr, b1_swiglu_out, b1_swiglu_stride, &proj_rates);
    if (err != hipSuccess) {
        return Status::hip_error("direct exl3 grouped projection", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    if (boundary != nullptr) ++launch_count;
    record_physical_launch(launch_count);
    for (uint32_t j = 0u; j < count; ++j) record_optimized_op();
    return true;
}

Result<bool> direct_exl3_norm_prefill_multi(
    const ::shelf::bf16_t* a_ptr,
    uint32_t a_stride,
    const ::shelf::bf16_t* b_ptr,
    uint32_t b_stride,
    ::shelf::bf16_t* res_out,
    uint32_t res_out_stride,
    const ::shelf::bf16_t* norm_weight,
    float eps,
    bool norm_zero_offset,
    ::shelf::bf16_t* norm_out_optional,
    uint32_t norm_out_stride,
    uint32_t rows,
    uint32_t features,
    uint32_t count,
    const DirectExl3GroupTarget* targets,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u || count == 0u || count > 4u || targets == nullptr ||
        a_ptr == nullptr || norm_weight == nullptr ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.exl3_xrot == nullptr || ctx.exl3_dense == nullptr || ctx.exl3_accum == nullptr) {
        return false;
    }
    const uint32_t rb32_min_rows = ctx.use_batched_exl3 ? kExl3Rb32MinRows : kExl3DenseMinRows;
    if (rows < rb32_min_rows || features == 0u || features > 8192u || (features % 128u) != 0u ||
        (a_stride % 4u) != 0u) {
        return false;
    }
    if (b_ptr != nullptr && (res_out == nullptr || (b_stride % 4u) != 0u || (res_out_stride % 4u) != 0u)) {
        return false;
    }
    if (norm_out_optional != nullptr && (norm_out_stride % 4u) != 0u) {
        return false;
    }
    uint32_t max_n = 0u;
    for (uint32_t p = 0u; p < count; ++p) {
        if (targets[p].weight == nullptr || targets[p].output == nullptr ||
            (targets[p].output_stride % 2u) != 0u) {
            return false;
        }
        const auto& w = *targets[p].weight;
        if (!exl3_prefill_rb32_weight_ok(w) || w.cols != features ||
            static_cast<uint64_t>(w.rows) * w.cols > ctx.exl3_dense_bytes) {
            return false;
        }
        if (w.rows > max_n) max_n = w.rows;
    }
    const uint32_t code_stride = (features + 15u) & ~15u;
    const uint32_t scale_stride_bytes = (((features / 128u) * 4u) + 15u) & ~15u;
    const uint32_t ctl_words = (max_n / 128u) * 3u;
    if (ctx.exl3_accum_bytes < static_cast<uint64_t>(ctl_words) * 4u) return false;

    ::shelf::kernel::Exl3MultiRotatePlane planes[4]{};
    uint64_t xoffset = 0u;
    auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
    for (uint32_t p = 0u; p < count; ++p) {
        const auto& w = *targets[p].weight;
        xoffset = align256(xoffset);
        const uint64_t code_offset = xoffset;
        xoffset += static_cast<uint64_t>(rows) * code_stride;
        xoffset = align256(xoffset);
        const uint64_t scale_offset = xoffset;
        xoffset += static_cast<uint64_t>(rows) * scale_stride_bytes;
        if (xoffset > ctx.exl3_xrot_bytes) return false;
        planes[p].codes = static_cast<int8_t*>(ctx.exl3_xrot) + code_offset;
        planes[p].scales = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_xrot) + scale_offset);
        planes[p].suh = static_cast<const uint16_t*>(w.payload.exl3.suh);
    }

    uint32_t* const ctl = reinterpret_cast<uint32_t*>(ctx.exl3_accum);
    hipError_t err = ::shelf::kernel::launch_exl3_norm_rotate_quantize_multi(
        a_ptr, a_stride, b_ptr, b_stride, res_out, res_out_stride,
        norm_weight, eps, planes, count, rows, features, code_stride, scale_stride_bytes,
        stream, ctl, ctl_words, norm_out_optional, norm_out_stride, norm_zero_offset);
    if (err != hipSuccess) {
        return Status::hip_error("direct exl3 norm rotate multi launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    for (uint32_t p = 0u; p < count; ++p) {
        const auto& w = *targets[p].weight;
        err = ::shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
            planes[p].codes, planes[p].scales, code_stride, scale_stride_bytes,
            static_cast<const uint16_t*>(w.payload.exl3.codes), w.payload.exl3.ka,
            static_cast<int8_t*>(ctx.exl3_dense), ctl,
            static_cast<const uint16_t*>(w.payload.exl3.svh),
            targets[p].output, targets[p].output_stride, rows, w.rows, w.cols,
            stream, false, w.payload.exl3.half_rate, w.exl3_rate_blocks(), nullptr, false,
            ctx.use_batched_exl3 ? ctx.exl3_dense_bytes : 0u);
        if (err != hipSuccess) {
            return Status::hip_error("direct exl3 rb32 multi linear launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    record_physical_launch(1u + count);
    for (uint32_t p = 0u; p < count; ++p) record_optimized_op();
    return true;
}

bool srd_fusion_allowed(const HostExecutionContext& ctx) noexcept {
    static const bool env_ok =
        std::getenv("SHELF_OP_DUMP") == nullptr &&
        std::getenv("SHELF_OP_SYNC") == nullptr &&
        std::getenv("SHELF_LINEAR_INPUT_DUMP") == nullptr;
    return env_ok && ctx.value_trace == nullptr && ctx.layer_override_count == 0u;
}

Status direct_linear_srd(
    const ::shelf::runtime::WeightSlot& e,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::kernel::Exl3SwigluProducer* swiglu,
    const ::shelf::kernel::Exl3GdnProducer* gdn,
    const ::shelf::kernel::Exl3AttnProducer* attn,
    bool skip_row_perm,
    const int32_t* swiglu_gate_perm,
    const int32_t* swiglu_up_perm,
    const SrdRmsNormProducer* rms_norm,
    const SrdPrequantOverride* prequant,
    const int32_t* gdn_z_perm,
    const SrdM1ResidualEpilogue* m1_res_epi) {
    if (rows == 0u) return Status::make_ok();
    if (e.format != ::shelf::quantization::WeightFormat::Srd) {
        return Status::invalid_state("srd linear: encoding != Srd", __FILE__, __LINE__);
    }
    if (e.rows == 0u || e.cols == 0u || output == nullptr) {
        return Status::invalid_state("srd linear: invalid dimensions or null output",
                                     __FILE__, __LINE__);
    }
    if (e.output_col_total != 0u &&
        static_cast<uint64_t>(e.output_col_offset) + e.rows >
            static_cast<uint64_t>(e.output_col_total)) {
        return Status::invalid_state("srd linear: column offset out of range",
                                     __FILE__, __LINE__);
    }
    const bool out_bf16 = output_dtype == ::shelf::runtime::ValueDType::BF16;
    const bool out_f32 = output_dtype == ::shelf::runtime::ValueDType::F32;
    if (!out_bf16 && !out_f32) {
        return Status::invalid_state("srd linear: output dtype not BF16/F32",
                                     __FILE__, __LINE__);
    }
    if (ctx.exl3_xrot == nullptr || ctx.exl3_rowsum == nullptr) {
        return Status::invalid_state("srd linear: missing exl3 scratch workspace",
                                     __FILE__, __LINE__);
    }
    const uint64_t max_rows_xrot = ctx.exl3_xrot_bytes / e.cols;
    const uint64_t max_rows_scale = ctx.exl3_rowsum_bytes / sizeof(float);
    const uint64_t max_rows_in = std::min(max_rows_xrot, max_rows_scale);
    const uint64_t max_rows_tmp =
        ctx.exl3_accum != nullptr
            ? (ctx.exl3_accum_bytes / (static_cast<uint64_t>(e.rows) * sizeof(float)))
            : 0ull;
    const uint64_t gemmd_wshuf_need =
        static_cast<uint64_t>(e.rows) * static_cast<uint64_t>(e.cols);
    const uint64_t gemmd_ctl_need =
        static_cast<uint64_t>(e.rows / 128u) * 3ull * sizeof(uint32_t);
    const bool gemmd_shape_ok =
        (e.payload.srd.had_n <= 16u || e.payload.srd.had_n == 32u) &&
        (e.rows != 0u && (e.rows & 127u) == 0u) &&
        (e.cols != 0u && (e.cols & 127u) == 0u) &&
        ctx.exl3_dense != nullptr && ctx.exl3_dense_bytes >= gemmd_wshuf_need &&
        ctx.exl3_accum != nullptr && ctx.exl3_accum_bytes >= gemmd_ctl_need;
    const bool v1_no_tmp =
        e.payload.srd.trellis_version == 0u && e.payload.srd.had_n <= 16u;
    const bool kcoop_no_tmp =
        e.payload.srd.trellis_version == 3u && rows <= 32u &&
        (e.payload.srd.had_n <= 1u || e.payload.srd.had_n == 32u);
    const bool gemmd_all_no_tmp =
        rows > 128u && gemmd_shape_ok && (rows <= max_rows_in || max_rows_tmp >= 128ull);
    const bool need_tmp = !v1_no_tmp && !kcoop_no_tmp && !gemmd_all_no_tmp;
    if (need_tmp && ctx.exl3_accum == nullptr) {
        return Status::invalid_state("srd linear: missing exl3 accum workspace",
                                     __FILE__, __LINE__);
    }

    uint64_t chunk64 = std::min<uint64_t>(rows, max_rows_in);
    if (need_tmp) {
        chunk64 = std::min(chunk64, max_rows_tmp);
    }
    if (chunk64 == 0u) {
        return Status::insufficient_memory("srd linear: workspace smaller than one row",
                                           __FILE__, __LINE__);
    }
    const uint32_t chunk = static_cast<uint32_t>(chunk64);
    const uint64_t out_elem_bytes = out_bf16 ? 2u : 4u;

    ::shelf::kernel::SrdInputMode input_mode = ::shelf::kernel::SrdInputMode::Direct;
    const uint8_t* in_base = reinterpret_cast<const uint8_t*>(input);
    uint32_t in_stride = input_row_stride;
    uint64_t in_elem_bytes = 2u;
    const uint8_t* aux_base = nullptr;
    uint32_t aux_stride = 0u;
    bool aux_flag = false;
    const uint16_t* gdn_norm_weight = nullptr;
    float gdn_norm_eps = 1e-6f;
    if (gdn != nullptr) {
        input_mode = ::shelf::kernel::SrdInputMode::GdnNormGate;
        in_base = reinterpret_cast<const uint8_t*>(gdn->input);
        in_stride = gdn->input_stride;
        in_elem_bytes = 4u;
        aux_base = reinterpret_cast<const uint8_t*>(gdn->gate);
        aux_stride = gdn->gate_stride;
        aux_flag = gdn->sigmoid_gate;
        gdn_norm_weight = reinterpret_cast<const uint16_t*>(gdn->weight);
        gdn_norm_eps = gdn->eps;
    } else if (attn != nullptr) {
        input_mode = ::shelf::kernel::SrdInputMode::AttnGate;
        in_base = reinterpret_cast<const uint8_t*>(attn->input);
        in_stride = attn->input_stride;
        in_elem_bytes = 4u;
        aux_base = reinterpret_cast<const uint8_t*>(attn->gate);
        aux_stride = attn->gate_stride;
    } else if (rms_norm != nullptr) {
        input_mode = ::shelf::kernel::SrdInputMode::RmsNorm;
        in_base = reinterpret_cast<const uint8_t*>(rms_norm->a);
        in_stride = rms_norm->a_stride;
        aux_base = reinterpret_cast<const uint8_t*>(rms_norm->b);
        aux_stride = rms_norm->b_stride;
        gdn_norm_weight = reinterpret_cast<const uint16_t*>(rms_norm->weight);
        gdn_norm_eps = rms_norm->eps;
    } else if (swiglu != nullptr) {
        input_mode = ::shelf::kernel::SrdInputMode::Swiglu;
        in_base = reinterpret_cast<const uint8_t*>(swiglu->gate);
        in_stride = swiglu->gate_stride;
        aux_base = reinterpret_cast<const uint8_t*>(swiglu->up);
        aux_stride = swiglu->up_stride;
        aux_flag = swiglu->intermediate;
    }
    if (in_base == nullptr && prequant == nullptr) {
        return Status::invalid_state("srd linear: null input buffer", __FILE__, __LINE__);
    }

    auto* out_base =
        static_cast<uint8_t*>(output) + static_cast<uint64_t>(e.output_col_offset) * out_elem_bytes;

    uint32_t launches = 0u;
    for (uint32_t r0 = 0u; r0 < rows; r0 += chunk) {
        const uint32_t cur = std::min(chunk, rows - r0);
        ::shelf::kernel::SrdLinearParams params{};
        params.input = in_base != nullptr
                           ? (in_base + static_cast<uint64_t>(r0) * in_stride * in_elem_bytes)
                           : reinterpret_cast<const uint8_t*>(prequant->x_q);
        params.codes = e.payload.srd.codes;
        params.dense_codes = e.payload.srd.dense_codes;
        params.scales = static_cast<const uint16_t*>(e.payload.srd.scales);
        params.su = static_cast<const uint16_t*>(e.payload.srd.su);
        params.sv = static_cast<const uint16_t*>(e.payload.srd.sv);
        params.act_mu = static_cast<const float*>(e.payload.srd.act_mu);
        params.mean_bias = static_cast<const float*>(e.payload.srd.mean_bias);
        params.row_perm =
            skip_row_perm ? nullptr : static_cast<const int32_t*>(e.payload.srd.row_perm);
        params.tp_biased = static_cast<const int32_t*>(e.payload.srd.tp_biased);
        params.output = (m1_res_epi != nullptr)
                            ? m1_res_epi->output
                            : (out_base + static_cast<uint64_t>(r0) * output_row_stride * out_elem_bytes);
        params.residual_add_input = (m1_res_epi != nullptr) ? m1_res_epi->add_input : nullptr;
        const bool cur_no_tmp =
            v1_no_tmp ||
            (e.payload.srd.trellis_version == 3u && cur <= 32u &&
             (e.payload.srd.had_n <= 1u || e.payload.srd.had_n == 32u)) ||
            (cur > 128u && gemmd_shape_ok);
        if (prequant != nullptr) {
            if (rows > chunk) {
                return Status::invalid_state("srd linear: prequant chunk mismatch",
                                             __FILE__, __LINE__);
            }
            params.x_q_scratch = prequant->x_q;
            params.scale_a_scratch = prequant->scale_a;
            params.skip_input_quant = true;
            if (cur_no_tmp && ctx.exl3_accum != nullptr) {
                params.gemmd_ctl_scratch = reinterpret_cast<uint32_t*>(
                    static_cast<uint8_t*>(ctx.exl3_accum) + prequant->ctl_offset);
                params.gemmd_ctl_scratch_bytes =
                    ctx.exl3_accum_bytes > prequant->ctl_offset
                        ? (ctx.exl3_accum_bytes - prequant->ctl_offset)
                        : 0u;
                params.gemmd_ctl_reserved_bytes = prequant->ctl_reserved;
            }
        } else {
            params.x_q_scratch = static_cast<int8_t*>(ctx.exl3_xrot);
            params.scale_a_scratch = static_cast<float*>(ctx.exl3_rowsum);
            params.gemmd_ctl_scratch =
                cur_no_tmp ? static_cast<uint32_t*>(ctx.exl3_accum) : nullptr;
            params.gemmd_ctl_scratch_bytes = cur_no_tmp ? ctx.exl3_accum_bytes : 0u;
        }
        params.tmp_accum_scratch = cur_no_tmp ? nullptr : static_cast<float*>(ctx.exl3_accum);
        params.wshuf_scratch = static_cast<int8_t*>(ctx.exl3_dense);
        params.wshuf_scratch_bytes = ctx.exl3_dense_bytes;
        params.swiglu_up =
            aux_base != nullptr ? (aux_base + static_cast<uint64_t>(r0) * aux_stride * 2u) : nullptr;
        params.swiglu_up_row_stride = aux_stride;
        params.swiglu_bf16_intermediate = aux_flag;
        params.input_mode = input_mode;
        params.gdn_norm_weight = gdn_norm_weight;
        params.gdn_norm_eps = gdn_norm_eps;
        params.residual_output = rms_norm != nullptr ? rms_norm->residual_out : nullptr;
        params.norm_output = rms_norm != nullptr ? rms_norm->norm_out : nullptr;
        params.swiglu_gate_perm = swiglu_gate_perm;
        params.swiglu_up_perm = swiglu_up_perm;
        params.gdn_z_perm = gdn_z_perm;
        params.rows = cur;
        params.out_features = e.rows;
        params.in_features = e.cols;
        params.dense_rows = e.payload.srd.dense_rows;
        params.had_k = e.payload.srd.had_k;
        params.had_n = e.payload.srd.had_n;
        params.dmode = e.payload.srd.dmode;
        params.trellis_version = e.payload.srd.trellis_version;
        params.trellis_base_bits = e.payload.srd.base_bits;
        params.trellis_mid_rows = e.payload.srd.mid_rows;
        params.trellis_base_rows = e.payload.srd.base_rows;
        params.two_pass_h128 = e.payload.srd.two_pass_h128;
        params.input_row_stride = in_stride;
        params.output_row_stride = output_row_stride;
        params.output_dtype = out_bf16 ? ::shelf::kernel::SrdOutputDType::BF16
                                       : ::shelf::kernel::SrdOutputDType::F32;
        const hipError_t herr = ::shelf::kernel::launch_linear_srd(params, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("srd linear launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
        launches += ::shelf::kernel::srd_launch_count(params);
    }
    record_physical_launch(launches);
    record_optimized_op();
    return Status::make_ok();
}

uint32_t direct_srd_norm_decode_m1_count(
    uint32_t rows,
    uint32_t features,
    uint32_t total_consumers,
    const DirectSrdGroupTarget* targets,
    const HostExecutionContext& ctx) noexcept {
    static const bool enabled = std::getenv("SHELF_DISABLE_SRD_NORM_M1") == nullptr;
    static const bool multi_enabled = std::getenv("SHELF_DISABLE_SRD_M1_MULTI") == nullptr;
    if (!enabled || !srd_fusion_allowed(ctx) ||
        rows != 1u || features == 0u || features > 6144u || (features & 127u) != 0u ||
        total_consumers == 0u || targets == nullptr ||
        ctx.exl3_xrot == nullptr || ctx.exl3_rowsum == nullptr) {
        return 0u;
    }
    if (targets[0].weight == nullptr) return 0u;
    const auto& w0 = *targets[0].weight;
    if (w0.format != ::shelf::quantization::WeightFormat::Srd ||
        w0.payload.srd.trellis_version != 0u ||
        w0.cols != features || w0.payload.srd.had_n > 16u ||
        w0.output_col_total != 0u || w0.output_col_offset != 0u ||
        w0.payload.srd.tp_biased == nullptr || w0.payload.srd.scales == nullptr) {
        return 0u;
    }
    const uint32_t max_count = std::min<uint32_t>(total_consumers, multi_enabled ? 3u : 1u);
    uint32_t count = 0u;
    while (count < max_count) {
        const auto& t = targets[count];
        if (t.weight == nullptr || t.output == nullptr || t.skip_row_perm) break;
        const bool dtype_ok =
            t.output_dtype == ::shelf::runtime::ValueDType::BF16 ||
            t.output_dtype == ::shelf::runtime::ValueDType::F32;
        if (!dtype_ok) break;
        const auto& w = *t.weight;
        if (w.format != ::shelf::quantization::WeightFormat::Srd ||
            w.payload.srd.trellis_version != 0u ||
            w.cols != features || w.rows == 0u || (w.rows & 15u) != 0u ||
            w.payload.srd.had_n > 16u ||
            w.output_col_total != 0u || w.output_col_offset != 0u ||
            w.payload.srd.dmode != w0.payload.srd.dmode ||
            w.payload.srd.tp_biased == nullptr ||
            w.payload.srd.tp_biased != w0.payload.srd.tp_biased ||
            w.payload.srd.scales == nullptr) {
            break;
        }
        ++count;
    }
    return count;
}

Result<bool> direct_srd_norm_decode_m1(
    const ::shelf::bf16_t* a_ptr,
    uint32_t a_stride,
    const ::shelf::bf16_t* b_ptr,
    uint32_t b_stride,
    ::shelf::bf16_t* res_out,
    const ::shelf::bf16_t* norm_weight,
    float eps,
    ::shelf::bf16_t* norm_buf,
    uint32_t rows,
    uint32_t features,
    uint32_t total_consumers,
    const DirectSrdGroupTarget* targets,
    uint32_t& out_launched_count,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    out_launched_count = 0u;
    if (a_ptr == nullptr || norm_weight == nullptr) return false;
    if (b_ptr != nullptr && res_out == nullptr) return false;
    const uint32_t count =
        direct_srd_norm_decode_m1_count(rows, features, total_consumers, targets, ctx);
    if (count == 0u) return false;
    if (count < total_consumers && norm_buf == nullptr) return false;
    ::shelf::bf16_t* const norm_out = (count < total_consumers) ? norm_buf : nullptr;

    if (count >= 2u) {
        const auto& w0 = *targets[0].weight;
        ::shelf::kernel::SrdM1MultiParams mp{};
        mp.input_a = a_ptr;
        mp.input_b = b_ptr;
        mp.residual_output = res_out;
        mp.norm_weight = reinterpret_cast<const uint16_t*>(norm_weight);
        mp.norm_output = norm_out;
        mp.eps = eps;
        mp.tp_biased = static_cast<const int32_t*>(w0.payload.srd.tp_biased);
        mp.in_features = features;
        mp.dmode = w0.payload.srd.dmode;
        mp.proj_count = count;
        for (uint32_t p = 0u; p < count; ++p) {
            const auto& t = targets[p];
            const auto& w = *t.weight;
            mp.projs[p].codes = w.payload.srd.codes;
            mp.projs[p].dense_codes = w.payload.srd.dense_codes;
            mp.projs[p].scales = static_cast<const uint16_t*>(w.payload.srd.scales);
            mp.projs[p].su = static_cast<const uint16_t*>(w.payload.srd.su);
            mp.projs[p].sv = static_cast<const uint16_t*>(w.payload.srd.sv);
            mp.projs[p].act_mu = static_cast<const float*>(w.payload.srd.act_mu);
            mp.projs[p].mean_bias = static_cast<const float*>(w.payload.srd.mean_bias);
            mp.projs[p].row_perm = static_cast<const int32_t*>(w.payload.srd.row_perm);
            mp.projs[p].output = t.output;
            mp.projs[p].out_features = w.rows;
            mp.projs[p].dense_rows = w.payload.srd.dense_rows;
            mp.projs[p].had_k = w.payload.srd.had_k;
            mp.projs[p].had_n = w.payload.srd.had_n;
            mp.projs[p].output_dtype =
                t.output_dtype == ::shelf::runtime::ValueDType::BF16
                    ? ::shelf::kernel::SrdOutputDType::BF16
                    : ::shelf::kernel::SrdOutputDType::F32;
        }
        const hipError_t herr = ::shelf::kernel::launch_srd_norm_decode_m1_multi(mp, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("direct srd norm m1 multi launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
        record_physical_launch(1u);
        for (uint32_t p = 0u; p < count; ++p) record_optimized_op();
        out_launched_count = count;
        return true;
    }

    SrdRmsNormProducer prod{};
    prod.a = a_ptr;
    prod.b = b_ptr;
    prod.residual_out = res_out;
    prod.weight = norm_weight;
    prod.norm_out = norm_out;
    prod.eps = eps;
    prod.a_stride = a_stride;
    prod.b_stride = b_stride;
    const auto& t0 = targets[0];
    Status st = direct_linear_srd(
        *t0.weight, a_ptr, a_stride, t0.output, t0.output_dtype,
        t0.output_stride, rows, ctx, stream,
        nullptr, nullptr, nullptr, false, nullptr, nullptr, &prod);
    if (!st.ok()) return st;
    out_launched_count = 1u;
    return true;
}

uint32_t direct_srd_norm_prefill_multi_count(
    uint32_t rows,
    uint32_t features,
    uint32_t max_targets,
    const ::shelf::runtime::WeightSlot* const* target_weights,
    bool has_b_perm,
    const HostExecutionContext& ctx) noexcept {
    static const bool enabled = std::getenv("SHELF_DISABLE_SRD_NORM_PF") == nullptr;
    if (!enabled || !srd_fusion_allowed(ctx) ||
        rows < 64u || features == 0u || features > 6144u || (features & 127u) != 0u ||
        max_targets == 0u || target_weights == nullptr ||
        ctx.exl3_xrot == nullptr || ctx.exl3_dense == nullptr ||
        ctx.exl3_rowsum == nullptr || ctx.exl3_accum == nullptr) {
        return 0u;
    }
    if (has_b_perm && static_cast<uint64_t>(features) * 2ull > 64512ull) return 0u;
    if (static_cast<uint64_t>(rows) * sizeof(float) > ctx.exl3_rowsum_bytes) return 0u;

    const uint32_t cap = std::min<uint32_t>(max_targets, 3u);
    uint32_t count = 0u;
    uint32_t max_n = 0u;
    while (count < cap) {
        const auto* wp = target_weights[count];
        if (wp == nullptr) break;
        const auto& w = *wp;
        if (w.format != ::shelf::quantization::WeightFormat::Srd ||
            w.payload.srd.trellis_version != 0u ||
            w.payload.srd.had_n > 16u ||
            w.output_col_total != 0u || w.output_col_offset != 0u ||
            w.cols != features || w.rows == 0u || (w.rows & 127u) != 0u ||
            static_cast<uint64_t>(w.rows) * static_cast<uint64_t>(w.cols) > ctx.exl3_dense_bytes) {
            break;
        }
        if (w.rows > max_n) max_n = w.rows;
        ++count;
    }
    if (count == 0u) return 0u;

    const uint64_t ctl_stride_bytes =
        (((static_cast<uint64_t>(max_n / 128u) * 3ull + 256ull) * sizeof(uint32_t)) + 255ull) & ~255ull;
    const uint64_t total_ctl_bytes = static_cast<uint64_t>(count) * ctl_stride_bytes;
    if (ctx.exl3_accum_bytes < total_ctl_bytes) return 0u;

    auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
    uint64_t xoffset = 0u;
    for (uint32_t p = 0u; p < count; ++p) {
        xoffset = align256(xoffset) + static_cast<uint64_t>(rows) * features;
        xoffset = align256(xoffset) + static_cast<uint64_t>(rows) * sizeof(float);
        if (xoffset > ctx.exl3_xrot_bytes) return 0u;
    }
    return count;
}

Result<bool> direct_srd_norm_prefill_multi(
    const ::shelf::bf16_t* a_ptr,
    uint32_t a_stride,
    const ::shelf::bf16_t* b_ptr,
    uint32_t b_stride,
    const int32_t* b_row_perm,
    ::shelf::bf16_t* res_out,
    uint32_t res_out_stride,
    const ::shelf::bf16_t* norm_weight,
    float eps,
    ::shelf::bf16_t* norm_buf,
    uint32_t norm_out_stride,
    uint32_t rows,
    uint32_t features,
    uint32_t total_consumers,
    const DirectSrdGroupTarget* targets,
    uint32_t& out_launched_count,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    out_launched_count = 0u;
    if (a_ptr == nullptr || norm_weight == nullptr || targets == nullptr || total_consumers == 0u) {
        return false;
    }
    if (b_ptr != nullptr && res_out == nullptr) return false;
    if (b_row_perm != nullptr && b_ptr == nullptr) return false;

    const ::shelf::runtime::WeightSlot* target_ws[3] = {nullptr, nullptr, nullptr};
    const uint32_t cap = std::min<uint32_t>(total_consumers, 3u);
    for (uint32_t p = 0u; p < cap; ++p) {
        if (targets[p].output == nullptr) break;
        target_ws[p] = targets[p].weight;
    }
    const uint32_t count = direct_srd_norm_prefill_multi_count(
        rows, features, cap, target_ws, b_row_perm != nullptr, ctx);
    if (count == 0u) return false;
    if (count < total_consumers && norm_buf == nullptr) return false;

    uint32_t max_n = 0u;
    for (uint32_t p = 0u; p < count; ++p) {
        if (targets[p].weight->rows > max_n) max_n = targets[p].weight->rows;
    }
    const uint64_t ctl_stride_bytes =
        (((static_cast<uint64_t>(max_n / 128u) * 3ull + 256ull) * sizeof(uint32_t)) + 255ull) & ~255ull;
    const uint64_t total_ctl_bytes = static_cast<uint64_t>(count) * ctl_stride_bytes;

    ::shelf::kernel::SrdMultiNormParams multi{};
    SrdPrequantOverride prequant[3]{};
    auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
    uint64_t xoffset = 0u;
    for (uint32_t p = 0u; p < count; ++p) {
        const auto& w = *targets[p].weight;
        xoffset = align256(xoffset);
        const uint64_t xq_off = xoffset;
        xoffset += static_cast<uint64_t>(rows) * features;
        xoffset = align256(xoffset);
        const uint64_t sa_off = xoffset;
        xoffset += static_cast<uint64_t>(rows) * sizeof(float);
        multi.planes[p].su = static_cast<const uint16_t*>(w.payload.srd.su);
        multi.planes[p].act_mu = static_cast<const float*>(w.payload.srd.act_mu);
        multi.planes[p].had_k = w.payload.srd.had_k;
        multi.planes[p].x_q = static_cast<int8_t*>(ctx.exl3_xrot) + xq_off;
        multi.planes[p].scale_a =
            reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_xrot) + sa_off);
        prequant[p].x_q = multi.planes[p].x_q;
        prequant[p].scale_a = multi.planes[p].scale_a;
        prequant[p].ctl_offset = static_cast<uint64_t>(p) * ctl_stride_bytes;
        prequant[p].ctl_reserved = static_cast<uint64_t>(count - p) * ctl_stride_bytes;
    }

    ::shelf::bf16_t* const norm_out = (count < total_consumers) ? norm_buf : nullptr;
    multi.input_a = a_ptr;
    multi.input_b = b_ptr;
    multi.b_row_perm = b_row_perm;
    multi.residual_output = res_out;
    multi.norm_weight = reinterpret_cast<const uint16_t*>(norm_weight);
    multi.norm_output = norm_out;
    multi.eps = eps;
    multi.a_row_stride = a_stride;
    multi.b_row_stride = b_stride;
    multi.residual_row_stride = res_out_stride;
    multi.norm_out_row_stride = norm_out != nullptr ? norm_out_stride : 0u;
    multi.rows = rows;
    multi.features = features;
    multi.plane_count = count;
    multi.reset_ctl = static_cast<uint32_t*>(ctx.exl3_accum);
    multi.reset_ctl_words = static_cast<uint32_t>(total_ctl_bytes / sizeof(uint32_t));

    const hipError_t err = ::shelf::kernel::launch_srd_norm_rotate_quant_multi(multi, stream);
    if (err != hipSuccess) {
        return Status::hip_error("direct srd norm prefill multi launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    for (uint32_t p = 0u; p < count; ++p) {
        const auto& t = targets[p];
        Status lst = direct_linear_srd(
            *t.weight, nullptr, features, t.output, t.output_dtype,
            t.output_stride, rows, ctx, stream,
            nullptr, nullptr, nullptr, t.skip_row_perm,
            nullptr, nullptr, nullptr, &prequant[p]);
        if (!lst.ok()) return lst;
    }
    out_launched_count = count;
    return true;
}

bool srd_shared_norm_eligible(
    uint32_t rows,
    uint32_t features,
    uint32_t max_out_features,
    uint32_t consumer_count,
    const HostExecutionContext& ctx) noexcept {
    static const bool enabled = std::getenv("SHELF_DISABLE_SRD_SHARED_NORM") == nullptr;
    if (!enabled || !srd_fusion_allowed(ctx) ||
        rows == 0u || features == 0u || features > 8192u || (features & 127u) != 0u ||
        consumer_count == 0u || consumer_count > 4u ||
        ctx.exl3_xrot == nullptr || ctx.exl3_rowsum == nullptr) {
        return false;
    }
    if (static_cast<uint64_t>(rows) * features > ctx.exl3_xrot_bytes) return false;
    if (static_cast<uint64_t>(rows) * sizeof(float) > ctx.exl3_rowsum_bytes) return false;
    if (rows > 128u) {
        const uint64_t ctl_stride =
            (((static_cast<uint64_t>((max_out_features + 127u) / 128u) * 3ull + 256ull) *
              sizeof(uint32_t)) + 255ull) & ~255ull;
        if (ctx.exl3_accum == nullptr ||
            ctx.exl3_accum_bytes < static_cast<uint64_t>(consumer_count) * ctl_stride) {
            return false;
        }
    } else if (rows > 4u) {
        if (ctx.exl3_accum == nullptr ||
            ctx.exl3_accum_bytes < static_cast<uint64_t>(rows) * max_out_features * sizeof(float)) {
            return false;
        }
    }
    return true;
}

Result<bool> direct_srd_shared_norm_quant(
    const DirectSrdSharedNormFusion& norm,
    const ::shelf::runtime::WeightSlot& ref_weight,
    uint32_t max_out_features,
    uint32_t consumer_count,
    uint32_t rows,
    uint32_t features,
    SrdPrequantOverride (&out_prequant)[4],
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (!srd_shared_norm_eligible(rows, features, max_out_features, consumer_count, ctx)) {
        return false;
    }
    if (norm.res_base == nullptr || norm.pre_norm_weight == nullptr ||
        ref_weight.format != ::shelf::quantization::WeightFormat::Srd ||
        ref_weight.payload.srd.two_pass_h128 ||
        ref_weight.cols != features) {
        return false;
    }
    if (norm.post_in != nullptr &&
        (norm.post_norm_weight == nullptr || norm.res_out == nullptr)) {
        return false;
    }
    if (norm.post_in_row_perm != nullptr &&
        (norm.post_in == nullptr || static_cast<uint64_t>(features) * 2ull > 64512ull)) {
        return false;
    }

    const uint64_t ctl_stride =
        (rows > 128u)
            ? ((((static_cast<uint64_t>((max_out_features + 127u) / 128u) * 3ull + 256ull) *
                 sizeof(uint32_t)) + 255ull) & ~255ull)
            : 0ull;
    const uint64_t total_ctl_bytes = static_cast<uint64_t>(consumer_count) * ctl_stride;

    ::shelf::kernel::SrdMultiNormParams multi{};
    multi.input_a = norm.res_base;
    multi.a_row_stride = norm.res_base_stride;
    multi.input_b = norm.post_in;
    multi.b_row_stride = norm.post_in_stride;
    multi.b_row_perm = norm.post_in_row_perm;
    multi.residual_output = norm.res_out;
    multi.residual_row_stride = norm.res_out_stride;
    multi.post_norm_weight = reinterpret_cast<const uint16_t*>(norm.post_norm_weight);
    multi.post_eps = norm.post_eps;
    multi.norm_weight = reinterpret_cast<const uint16_t*>(norm.pre_norm_weight);
    multi.eps = norm.pre_eps;
    multi.rows = rows;
    multi.features = features;
    multi.plane_count = 1u;
    multi.planes[0].su = static_cast<const uint16_t*>(ref_weight.payload.srd.su);
    multi.planes[0].act_mu = static_cast<const float*>(ref_weight.payload.srd.act_mu);
    multi.planes[0].had_k = ref_weight.payload.srd.had_k;
    multi.planes[0].x_q = static_cast<int8_t*>(ctx.exl3_xrot);
    multi.planes[0].scale_a = static_cast<float*>(ctx.exl3_rowsum);
    if (rows > 128u) {
        multi.reset_ctl = static_cast<uint32_t*>(ctx.exl3_accum);
        multi.reset_ctl_words = static_cast<uint32_t>(total_ctl_bytes / sizeof(uint32_t));
    }

    const hipError_t err = ::shelf::kernel::launch_srd_norm_rotate_quant_multi(multi, stream);
    if (err != hipSuccess) {
        return Status::hip_error("direct srd shared norm quant launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();

    for (uint32_t p = 0u; p < consumer_count; ++p) {
        out_prequant[p].x_q = multi.planes[0].x_q;
        out_prequant[p].scale_a = multi.planes[0].scale_a;
        out_prequant[p].ctl_offset = static_cast<uint64_t>(p) * ctl_stride;
        out_prequant[p].ctl_reserved = static_cast<uint64_t>(consumer_count - p) * ctl_stride;
    }
    return true;
}

Status direct_srd_prequant_projections(
    uint32_t rows,
    uint32_t features,
    uint32_t count,
    const DirectSrdGroupTarget* targets,
    const SrdPrequantOverride* prequant,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u || count == 0u) return Status::make_ok();
    static const bool multi_dec_enabled =
        std::getenv("SHELF_DISABLE_SRDT_V3_DECODE_MULTI") == nullptr;
    if (multi_dec_enabled && srd_fusion_allowed(ctx) &&
        rows <= 32u && count >= 2u && count <= 4u &&
        targets != nullptr && prequant != nullptr && targets[0].weight != nullptr) {
        const auto& w0 = *targets[0].weight;
        bool multi_ok =
            w0.format == ::shelf::quantization::WeightFormat::Srd &&
            w0.payload.srd.trellis_version == 3u &&
            w0.payload.srd.tp_biased != nullptr &&
            (w0.payload.srd.base_bits == 3u || w0.payload.srd.base_bits == 4u) &&
            prequant[0].x_q != nullptr && prequant[0].scale_a != nullptr;
        ::shelf::kernel::SrdtV3DecodeMultiParams mp{};
        mp.x_q = prequant[0].x_q;
        mp.scale_a = prequant[0].scale_a;
        mp.tp_biased = static_cast<const int32_t*>(w0.payload.srd.tp_biased);
        mp.rows = rows;
        mp.in_features = features;
        mp.base_bits = w0.payload.srd.base_bits;
        mp.proj_count = count;
        for (uint32_t p = 0u; p < count && multi_ok; ++p) {
            const auto& t = targets[p];
            if (t.weight == nullptr || t.output == nullptr || t.skip_row_perm) {
                multi_ok = false;
                break;
            }
            const bool out_bf16 = t.output_dtype == ::shelf::runtime::ValueDType::BF16;
            const bool out_f32 = t.output_dtype == ::shelf::runtime::ValueDType::F32;
            const auto& w = *t.weight;
            if ((!out_bf16 && !out_f32) ||
                w.format != ::shelf::quantization::WeightFormat::Srd ||
                w.payload.srd.trellis_version != 3u ||
                w.cols != features ||
                w.rows == 0u || (w.rows & 31u) != 0u ||
                (w.payload.srd.had_n != 32u && w.payload.srd.had_n > 1u) ||
                w.output_col_total != 0u || w.output_col_offset != 0u ||
                w.payload.srd.base_bits != w0.payload.srd.base_bits ||
                w.payload.srd.tp_biased != w0.payload.srd.tp_biased ||
                w.payload.srd.codes == nullptr || w.payload.srd.scales == nullptr ||
                prequant[p].x_q != prequant[0].x_q ||
                prequant[p].scale_a != prequant[0].scale_a) {
                multi_ok = false;
                break;
            }
            mp.projs[p].codes = w.payload.srd.codes;
            mp.projs[p].scales = static_cast<const uint16_t*>(w.payload.srd.scales);
            mp.projs[p].sv = static_cast<const uint16_t*>(w.payload.srd.sv);
            mp.projs[p].mean_bias = static_cast<const float*>(w.payload.srd.mean_bias);
            mp.projs[p].row_perm = static_cast<const int32_t*>(w.payload.srd.row_perm);
            mp.projs[p].output = t.output;
            mp.projs[p].out_features = w.rows;
            mp.projs[p].dense_rows = w.payload.srd.dense_rows;
            mp.projs[p].mid_rows = w.payload.srd.mid_rows;
            mp.projs[p].base_rows = w.payload.srd.base_rows;
            mp.projs[p].had_n = w.payload.srd.had_n;
            mp.projs[p].output_row_stride = t.output_stride;
            mp.projs[p].output_dtype =
                out_bf16 ? ::shelf::kernel::SrdOutputDType::BF16
                         : ::shelf::kernel::SrdOutputDType::F32;
        }
        if (multi_ok) {
            const hipError_t herr = ::shelf::kernel::launch_srdt_v3_decode_multi(mp, stream);
            if (herr != hipSuccess) {
                return Status::hip_error("direct srdt v3 decode multi launch",
                                         hipGetErrorString(herr), __FILE__, __LINE__);
            }
            record_physical_launch(1u);
            for (uint32_t p = 0u; p < count; ++p) record_optimized_op();
            return Status::make_ok();
        }
    }

    for (uint32_t p = 0u; p < count; ++p) {
        const auto& t = targets[p];
        Status st = direct_linear_srd(
            *t.weight, nullptr, features, t.output, t.output_dtype,
            t.output_stride, rows, ctx, stream,
            nullptr, nullptr, nullptr, t.skip_row_perm,
            nullptr, nullptr, nullptr, &prequant[p]);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}
