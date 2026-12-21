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
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/kernels/optimized/linear/mxfp4.h>
#include <shelf/kernels/fused/bf16_linear_pair.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/inference/execution/hyper_connection_dispatch.h>
#include <shelf/inference/execution/looped_qwen_dispatch.h>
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
#include <shelf/inference/execution/elementwise_dispatch.h>
#include <shelf/inference/execution/embedding_dispatch.h>
#include <shelf/inference/execution/sampling_dispatch.h>
#include <shelf/inference/execution/l2_normalize_dispatch.h>
#include <shelf/inference/execution/gdn_conv_dispatch.h>
#include <shelf/inference/execution/rope_dispatch.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/kernels/optimized/output_gather.h>
#include <shelf/runtime/program/int8_activation_workspace.h>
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

uint32_t rows_for(const HostResolvedValue& v, const HostExecutionContext& ctx) {
    if (v.row_domain == ValueRowDomain::OUTPUT_ROWS)
        return ctx.actual_outputs;
    return ctx.actual_rows != 0 ? ctx.actual_rows : 1u;
}

bool b1_shared_out_swiglu_target(
    const ::shelf::runtime::Program& program, size_t first, size_t end,
    HostExecutionContext& ctx, const ::shelf::kernel::PlamoExl3ProjectionGroup& group,
    ::shelf::bf16_t*& act_out, uint32_t& act_stride) {
    if (ctx.tp_active ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.num_prefill_requests != 0u || ctx.num_verify_requests != 0u ||
        ctx.actual_rows != 1u ||
        !::shelf::runtime::is_target_execution_class(program.execution_class) ||
        program.execution_class == ::shelf::runtime::ExecutionClass::PREFILL)
        return false;
    if (first + 2u >= end || group.count != 2u || group.rows != 1u ||
        group.k != 2048u || group.p[0].n != 512u || group.p[1].n != 512u ||
        group.p[0].splits != group.p[1].splits || group.p[0].splits == 0u ||
        group.p[0].splits > 16u)
        return false;
    const auto& gd = program.dispatches[first];
    const auto& ud = program.dispatches[first + 1u];
    const auto& sd = program.dispatches[first + 2u];
    if (gd.kernel_id != KernelId::LINEAR_EXL3_INT8 ||
        ud.kernel_id != KernelId::LINEAR_EXL3_INT8 ||
        sd.kernel_id != KernelId::SWIGLU || sd.input_count != 2u ||
        sd.output_count != 1u || gd.output_count != 1u || ud.output_count != 1u ||
        sd.input_slots[0] != gd.output_slots[0] ||
        sd.input_slots[1] != ud.output_slots[0] || sd.flags != 0u)
        return false;
    if (gd.output_slots[0] == ud.output_slots[0] ||
        gd.output_slots[0] == sd.output_slots[0] ||
        ud.output_slots[0] == sd.output_slots[0])
        return false;
    for (size_t j = first + 3u; j < program.dispatches.size(); ++j) {
        const auto& d = program.dispatches[j];
        for (uint32_t k = 0u; k < d.input_count; ++k)
            if (d.input_slots[k] == gd.output_slots[0] ||
                d.input_slots[k] == ud.output_slots[0])
                return false;
    }
    auto gate = resolve_host_value(program, ::shelf::runtime::ValueId{gd.output_slots[0]}, ctx);
    auto up = resolve_host_value(program, ::shelf::runtime::ValueId{ud.output_slots[0]}, ctx);
    auto act = resolve_host_value(program, ::shelf::runtime::ValueId{sd.output_slots[0]}, ctx);
    if (!gate.ok() || !up.ok() || !act.ok()) return false;
    auto out_ok = [](const HostResolvedValue& v) {
        return v.dtype == ValueDType::BF16 && v.row_domain == ValueRowDomain::TOKEN_ROWS &&
            v.feature_count == 512u && v.row_stride >= 512u && v.ptr != nullptr;
    };
    if (!out_ok(gate.value()) || !out_ok(up.value()) || !out_ok(act.value())) return false;
    const uintptr_t g0 = reinterpret_cast<uintptr_t>(gate.value().ptr);
    const uintptr_t u0 = reinterpret_cast<uintptr_t>(up.value().ptr);
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(act.value().ptr);
    constexpr uint64_t bytes = 512u * 2u;
    auto overlap = [](uintptr_t x, uintptr_t y) { return x < y + bytes && y < x + bytes; };
    if (a0 % alignof(uint2) != 0u || overlap(g0, u0) || overlap(g0, a0) || overlap(u0, a0))
        return false;
    act_out = static_cast<::shelf::bf16_t*>(act.value().ptr);
    act_stride = act.value().row_stride;
    return true;
}

}  // namespace

Result<OptimizedLaunchResult> try_launch_activation_quantize(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    PhysicalActivationQuantizeLaunch launch{};
    const Result<PhysicalResolveStatus> resolved =
        resolve_activation_quantize_physical(program, b, ctx, launch);
    if (!resolved.ok())
        return resolved.status();
    if (resolved.value() != PhysicalResolveStatus::Applicable)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    bool specialized = true;
    const hipError_t herr =
        b.kernel_id == KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF
            ? ::shelf::kernel::launch_activation_quantize_mxfp4_rowref(
                  reinterpret_cast<const ::shelf::bf16_t*>(launch.input),
                  reinterpret_cast<uint8_t*>(launch.codes),
                  reinterpret_cast<float*>(launch.scales), launch.rows, launch.k,
                  launch.k_padded, launch.input_row_stride, launch.code_row_stride,
                  launch.scale_row_stride,
                  launch.row_index != 0u
                      ? reinterpret_cast<const int32_t*>(launch.row_index)
                      : nullptr, stream)
            : ::shelf::kernel::launch_activation_quantize_fp8_finegrained(
                  reinterpret_cast<const ::shelf::bf16_t*>(launch.input),
                  reinterpret_cast<uint8_t*>(launch.codes),
                  reinterpret_cast<float*>(launch.scales), launch.rows, launch.k,
                  launch.k_padded, launch.input_row_stride, launch.code_row_stride,
                  launch.scale_row_stride, stream, &specialized,
                  launch.row_index != 0u
                      ? reinterpret_cast<const int32_t*>(launch.row_index)
                      : nullptr);
    if (herr != hipSuccess)
        return Status::hip_error("act-quant optimized launch", hipGetErrorString(herr),
                                   __FILE__, __LINE__);
    if (!specialized)
        record_degraded_dispatch(b.kernel_id);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

::shelf::kernel::RmsNormDataType rmsnorm_kd(ValueDType d);

Result<OptimizedLaunchResult> try_launch_rmsnorm(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    PhysicalRmsNormLaunch launch{};
    const Result<PhysicalResolveStatus> resolved =
        resolve_rmsnorm_physical(program, b, ctx, launch);
    if (!resolved.ok()) return resolved.status();
    if (resolved.value() == PhysicalResolveStatus::NotApplicable)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (resolved.value() == PhysicalResolveStatus::Skipped)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    const bool small_group = b.flags == static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::OFFSET_BF16_SMALL_GROUP);
    const hipError_t herr = (b.flags == static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::OFFSET_BF16) || small_group)
        ? ::shelf::kernel::launch_rmsnorm_offset_bf16(
            reinterpret_cast<const void*>(launch.input), reinterpret_cast<const void*>(launch.weight),
            reinterpret_cast<void*>(launch.output), launch.rows, launch.features, launch.group_size,
            launch.input_row_stride, launch.output_row_stride,
            launch.weight_layout == ::shelf::kernel::RmsNormWeightLayout::PER_FEATURE,
            launch.eps, launch.weight_offset, stream, small_group)
        : ::shelf::kernel::launch_rmsnorm(
        reinterpret_cast<const void*>(launch.input), launch.input_dtype,
        reinterpret_cast<const void*>(launch.weight), launch.weight_dtype,
        launch.weight_layout, launch.weight_mode,
        reinterpret_cast<void*>(launch.output), launch.output_dtype,
        launch.rows, launch.features, launch.group_size,
        launch.input_row_stride, launch.output_row_stride, launch.eps, stream);
    if (herr != hipSuccess)
        return Status::hip_error("rmsnorm optimized launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_output_gather(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (b.input_count != 1u || b.output_count != 1u)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    auto in_res = resolve_host_value(program, ::shelf::runtime::ValueId{b.input_slots[0]}, ctx);
    if (!in_res.ok()) return in_res.status();
    const HostResolvedValue in = in_res.value();
    auto out_res = resolve_host_value(program, ::shelf::runtime::ValueId{b.output_slots[0]}, ctx);
    if (!out_res.ok()) return out_res.status();
    const HostResolvedValue out = out_res.value();
    if (in.dtype != out.dtype || in.feature_count != out.feature_count ||
        in.feature_count == 0u)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (out.row_domain != ValueRowDomain::OUTPUT_ROWS)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (in.ptr == nullptr || out.ptr == nullptr)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (in.row_stride < in.feature_count || out.row_stride < out.feature_count)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (ctx.actual_outputs == 0u)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (ctx.batch_context == nullptr)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (in.dtype != ValueDType::BF16 && in.dtype != ValueDType::F32 &&
        in.dtype != ValueDType::I32)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    const hipError_t herr = ::shelf::kernel::launch_output_gather(
        in.ptr, in.row_stride, out.ptr, out.row_stride, ctx.batch_context,
        ctx.actual_outputs, in.feature_count, in.dtype, stream);
    if (herr != hipSuccess)
        return Status::hip_error("output_gather optimized launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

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

Result<OptimizedLaunchResult> try_launch_linear_fp8(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (b.output_count != 1 || b.input_count != 0)
        return Status::invalid_state("fp8 linear: bad io count", __FILE__, __LINE__);
    if (b.compute_spec != static_cast<uint32_t>(::shelf::quantization::ComputePolicy::W8A8AccumF32))
        return Status::invalid_state("fp8 linear: compute_spec != W8A8AccumF32", __FILE__, __LINE__);
    if (b.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return Status::invalid_state("fp8 linear: weight_index invalid", __FILE__, __LINE__);
    if (b.workspace_slot >= program.workspace.ranges.size())
        return Status::invalid_state("fp8 linear: workspace_slot invalid", __FILE__, __LINE__);
    const ::shelf::runtime::WeightSlot e = ctx.weights[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Fp8Block128)
        return Status::invalid_state("fp8 linear: encoding != Fp8", __FILE__, __LINE__);
    if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr)
        return Status::invalid_state("fp8 linear: weight view missing", __FILE__, __LINE__);
    if (e.rows == 0 || e.cols == 0)
        return Status::invalid_state("fp8 linear: weight dims == 0", __FILE__, __LINE__);
    const uint32_t wkp = e.k_padded;
    if (wkp < e.cols || (wkp & 127u) != 0u)
        return Status::invalid_state("fp8 linear: weight k_padded invalid", __FILE__, __LINE__);
    if (!quantization::weight_scale_group_matches(
            e.payload.block.weight_scale_group,
            quantization::QuantKernelKind::LinearFp8Finegrained))
        return Status::invalid_state("fp8 linear: weight_scale_group unsupported", __FILE__, __LINE__);
    const uint32_t sstride = e.payload.block.storage_scale_stride_bytes;
    if (sstride != (wkp / e.payload.block.weight_scale_group) * 4u)
        return Status::invalid_state("fp8 linear: storage_scale_stride invalid", __FILE__, __LINE__);
    const uint32_t akp = b.activation_kp;
    if (akp != wkp)
        return Status::invalid_state("fp8 linear: activation_kp != weight k_padded", __FILE__, __LINE__);
    if (b.activation_code_stride < akp || (b.activation_code_stride & 15u) != 0u)
        return Status::invalid_state("fp8 linear: activation_code_stride invalid", __FILE__, __LINE__);
    if (b.activation_scale_stride < 4u || (b.activation_scale_stride & 15u) != 0u)
        return Status::invalid_state("fp8 linear: activation_scale_stride invalid", __FILE__, __LINE__);
    if (b.activation_max_rows == 0)
        return Status::invalid_state("fp8 linear: activation_max_rows == 0", __FILE__, __LINE__);
    if (ctx.workspace == nullptr)
        return Status::invalid_state("fp8 linear: workspace not bound", __FILE__, __LINE__);
    const Int8ActivationWorkspaceLayout layout =
        Int8ActivationWorkspaceLayout::make(akp, b.activation_max_rows);
    if (layout.k_padded != akp ||
        layout.code_row_stride_bytes != b.activation_code_stride ||
        layout.scale_row_stride_bytes != b.activation_scale_stride)
        return Status::invalid_state("fp8 linear: workspace layout mismatch", __FILE__, __LINE__);
    const uint32_t out_vid = b.output_slots[0];
    auto out_res = resolve_host_value(program, ::shelf::runtime::ValueId{out_vid}, ctx);
    if (!out_res.ok())
        return out_res.status();
    const HostResolvedValue out = out_res.value();
    if (out.feature_count != e.rows)
        return Status::invalid_state(
            "fp8 linear: output features != weight rows", __FILE__, __LINE__);
    if (out.row_stride != out.feature_count || e.output_col_offset != 0u)
        return Status::unsupported(
            "fp8 linear: padded row stride or column offset requires optimized path",
            __FILE__, __LINE__);
    const bool out_bf16 = out.dtype == ValueDType::BF16;
    const bool out_f32 = out.dtype == ValueDType::F32;
    if (!out_bf16 && !out_f32)
        return Status::invalid_state("fp8 linear: output dtype not BF16/F32", __FILE__, __LINE__);
    const uint32_t rows = rows_for(out, ctx);
    if (rows == 0)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (rows > b.activation_max_rows)
        return Status::invalid_state("fp8 linear: rows out of range", __FILE__, __LINE__);
    const Fp8FinegrainedGemmSelectorInput lin{rows, e.rows, e.cols, wkp};
    const auto config = select_fp8_finegrained_gemm_config(lin);
    if (!config) {
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    }
    if (!e.payload.block.preshuffled)
        return Status::invalid_state("fp8 linear: weight not preshuffled to native layout",
                                   __FILE__, __LINE__);
    const uint64_t range_off = program.workspace.ranges[b.workspace_slot].offset;
    uint8_t* range_base = ctx.workspace + range_off;
    const uint8_t* acodes =
        reinterpret_cast<const uint8_t*>(range_base + layout.codes_offset);
    const float* ascales =
        reinterpret_cast<const float*>(range_base + layout.scales_offset);
    const ::shelf::kernel::Fp8FinegrainedGemmOutputDType odt =
        out_bf16 ? ::shelf::kernel::Fp8FinegrainedGemmOutputDType::BF16
                 : ::shelf::kernel::Fp8FinegrainedGemmOutputDType::F32;
    hipError_t herr = ::shelf::kernel::launch_gemm_fp8_finegrained_w8a8_wmma_auto(
            *config,
            static_cast<const uint8_t*>(e.payload.block.codes),
            static_cast<const float*>(e.payload.block.scales),
            reinterpret_cast<const int8_t*>(acodes), ascales,
            out.ptr, odt,
            rows, e.rows, wkp,
            sstride, b.activation_code_stride, b.activation_scale_stride,
            out.row_stride, stream, e.payload.block.weight_scale_group);
    if (herr == hipErrorNotSupported)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (herr != hipSuccess)
        return Status::hip_error("fp8 gemm launch", hipGetErrorString(herr),
                                   __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_linear_mxfp4(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (b.output_count != 1 || b.input_count != 0)
        return Status::invalid_state("mxfp4 linear: bad io count", __FILE__, __LINE__);
    if (b.compute_spec != static_cast<uint32_t>(::shelf::quantization::ComputePolicy::W4A8AccumF32))
        return Status::invalid_state("mxfp4 linear: compute_spec != W4A8AccumF32", __FILE__, __LINE__);
    if (b.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return Status::invalid_state("mxfp4 linear: weight_index invalid", __FILE__, __LINE__);
    if (b.workspace_slot >= program.workspace.ranges.size())
        return Status::invalid_state("mxfp4 linear: workspace_slot invalid", __FILE__, __LINE__);
    const ::shelf::runtime::WeightSlot e = ctx.weights[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Mxfp4G32)
        return Status::invalid_state("mxfp4 linear: encoding != Mxfp4", __FILE__, __LINE__);
    if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr)
        return Status::invalid_state("mxfp4 linear: weight view missing", __FILE__, __LINE__);

    if (e.rows == 0 || e.cols == 0)
        return Status::invalid_state("mxfp4 linear: weight dims == 0", __FILE__, __LINE__);
    if (!e.payload.block.preshuffled)
        return Status::invalid_state("mxfp4 linear: weight not preshuffled to native layout",
                                     __FILE__, __LINE__);
    const uint32_t wkp = e.k_padded;
    if (wkp < e.cols || (wkp & 127u) != 0u)
        return Status::invalid_state("mxfp4 linear: weight k_padded invalid", __FILE__, __LINE__);
    if (e.payload.block.weight_scale_group != 32u)
        return Status::invalid_state("mxfp4 linear: weight_scale_group must be 32",
                                     __FILE__, __LINE__);
    const uint32_t nb = wkp >> 5;
    if (e.payload.block.codes_row_stride_bytes != nb * 256u ||
        e.payload.block.scale_row_stride_bytes != nb ||
        e.payload.block.storage_scale_stride_bytes != nb) {
        return Status::invalid_state("mxfp4 linear: weight strides are not the native layout",
                                     __FILE__, __LINE__);
    }
    const uint32_t akp = b.activation_kp;
    if (akp != wkp)
        return Status::invalid_state("mxfp4 linear: activation_kp != weight k_padded",
                                     __FILE__, __LINE__);
    if (b.activation_code_stride < akp || (b.activation_code_stride & 15u) != 0u)
        return Status::invalid_state("mxfp4 linear: activation_code_stride invalid",
                                     __FILE__, __LINE__);
    if (b.activation_scale_stride < 4u || (b.activation_scale_stride & 15u) != 0u)
        return Status::invalid_state("mxfp4 linear: activation_scale_stride invalid",
                                     __FILE__, __LINE__);
    if (b.activation_max_rows == 0)
        return Status::invalid_state("mxfp4 linear: activation_max_rows == 0", __FILE__, __LINE__);
    if (ctx.workspace == nullptr)
        return Status::invalid_state("mxfp4 linear: workspace not bound", __FILE__, __LINE__);
    const Int8ActivationWorkspaceLayout layout =
        Int8ActivationWorkspaceLayout::make(akp, b.activation_max_rows);
    if (layout.k_padded != akp ||
        layout.code_row_stride_bytes != b.activation_code_stride ||
        layout.scale_row_stride_bytes != b.activation_scale_stride)
        return Status::invalid_state("mxfp4 linear: workspace layout mismatch", __FILE__, __LINE__);
    const uint32_t out_vid = b.output_slots[0];
    auto out_res = resolve_host_value(program, ::shelf::runtime::ValueId{out_vid}, ctx);
    if (!out_res.ok())
        return out_res.status();
    const HostResolvedValue out = out_res.value();
    if (out.feature_count != e.rows)
        return Status::invalid_state(
            "mxfp4 linear: output features != weight rows", __FILE__, __LINE__);
    if (out.row_stride != out.feature_count || e.output_col_offset != 0u)
        return Status::unsupported(
            "mxfp4 linear: padded row stride or column offset requires optimized path",
            __FILE__, __LINE__);
    const bool out_bf16 = out.dtype == ValueDType::BF16;
    const bool out_f32 = out.dtype == ValueDType::F32;
    if (!out_bf16 && !out_f32)
        return Status::invalid_state("mxfp4 linear: output dtype not BF16/F32", __FILE__, __LINE__);
    const uint32_t rows = rows_for(out, ctx);
    if (rows == 0)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (rows > b.activation_max_rows)
        return Status::invalid_state("mxfp4 linear: rows out of range", __FILE__, __LINE__);
    const Mxfp4GemmSelectorInput sel{rows, e.rows, e.cols, wkp};
    const auto config = select_mxfp4_gemm_config(sel);
    if (!config) {
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    }
    const uint64_t range_off = program.workspace.ranges[b.workspace_slot].offset;
    uint8_t* range_base = ctx.workspace + range_off;
    const uint8_t* acodes =
        reinterpret_cast<const uint8_t*>(range_base + layout.codes_offset);
    const float* ascales =
        reinterpret_cast<const float*>(range_base + layout.scales_offset);
    const ::shelf::kernel::Mxfp4GemmOutputDType odt =
        out_bf16 ? ::shelf::kernel::Mxfp4GemmOutputDType::BF16
                 : ::shelf::kernel::Mxfp4GemmOutputDType::F32;
    hipError_t herr = ::shelf::kernel::launch_gemm_mxfp4_w4a8_auto(
        *config,
        static_cast<const uint8_t*>(e.payload.block.codes),
        static_cast<const uint8_t*>(e.payload.block.scales),
        shelf::kernel::mxfp4_gemm_folds_row_ref(config->id) && e.payload.block.row_ref_exact &&
                e.payload.block.row_ref != nullptr
            ? static_cast<const uint8_t*>(e.payload.block.row_ref) : nullptr,
        reinterpret_cast<const int8_t*>(acodes), ascales,
        out.ptr, odt,
        rows, e.rows, wkp,
        e.payload.block.scale_row_stride_bytes, b.activation_code_stride, b.activation_scale_stride,
        out.row_stride, stream);
    if (herr == hipErrorNotSupported)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (herr != hipSuccess)
        return Status::hip_error("mxfp4 gemm launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<PhysicalResolveStatus> resolve_bf16_physical(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    const HostExecutionContext& ctx,
    PhysicalBf16Launch& out) {
    out = PhysicalBf16Launch{};
    if (b.output_count != 1 || b.input_count != 1)
        return Status::invalid_state("bf16 linear: bad io count", __FILE__, __LINE__);
    if (b.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return Status::invalid_state("bf16 gemv: weight_index invalid", __FILE__, __LINE__);
    const ::shelf::runtime::WeightSlot e = ctx.weights[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Bf16)
        return Status::invalid_state("bf16 gemv: encoding != 0", __FILE__, __LINE__);
    if (e.payload.bf16.data == nullptr)
        return Status::invalid_state("bf16 gemv: bad weight slot", __FILE__, __LINE__);
    if (e.rows == 0 || e.cols == 0)
        return Status::invalid_state("bf16 gemv: weight dims == 0", __FILE__, __LINE__);
    auto in_res = resolve_host_value(program, ::shelf::runtime::ValueId{b.input_slots[0]}, ctx);
    if (!in_res.ok())
        return in_res.status();
    const HostResolvedValue in = in_res.value();
    if (in.dtype != ValueDType::BF16)
        return PhysicalResolveStatus::NotApplicable;
    if (in.feature_count != e.cols)
        return Status::invalid_state("bf16 gemv: input features != weight cols", __FILE__, __LINE__);
    auto out_res = resolve_host_value(program, ::shelf::runtime::ValueId{b.output_slots[0]}, ctx);
    if (!out_res.ok())
        return out_res.status();
    const HostResolvedValue dst = out_res.value();
    const uint64_t expected_out_features =
        e.output_col_total != 0u ? static_cast<uint64_t>(e.output_col_total)
                                 : static_cast<uint64_t>(e.rows);
    if (static_cast<uint64_t>(dst.feature_count) != expected_out_features)
        return Status::invalid_state("bf16 gemv: output features != weight column width",
                                     __FILE__, __LINE__);
    if (e.output_col_total != 0u &&
        static_cast<uint64_t>(e.output_col_offset) + e.rows >
            static_cast<uint64_t>(e.output_col_total))
        return Status::invalid_state("bf16 gemv: column offset out of range", __FILE__,
                                     __LINE__);
    const bool out_bf16 = dst.dtype == ValueDType::BF16;
    const bool out_f32 = dst.dtype == ValueDType::F32;
    if (!out_bf16 && !out_f32)
        return Status::invalid_state("bf16 gemv: output dtype not BF16/F32", __FILE__, __LINE__);
    const uint32_t rows = rows_for(dst, ctx);
    if (rows == 0)
        return PhysicalResolveStatus::Skipped;
    const ::shelf::bf16_t* weight = static_cast<const ::shelf::bf16_t*>(e.payload.bf16.data);
    const ::shelf::bf16_t* input = static_cast<const ::shelf::bf16_t*>(in.ptr);
    const uint64_t output_offset_bytes =
        static_cast<uint64_t>(e.output_col_offset) * value_dtype_bytes(dst.dtype);
    Bf16GemmSelectorInput lin;
    lin.rows = rows;
    lin.out_features = e.rows;
    lin.k = e.cols;
    lin.input_row_stride = in.row_stride;
    lin.weight_aligned16 =
        (reinterpret_cast<uintptr_t>(weight) & 15u) == 0u;
    lin.input_aligned16 =
        (reinterpret_cast<uintptr_t>(input) & 15u) == 0u;
    const auto config = select_bf16_gemm_config(lin);
    if (!config) {
        return PhysicalResolveStatus::NotApplicable;
    }

    out.weight = reinterpret_cast<uint64_t>(e.payload.bf16.data);
    out.input = reinterpret_cast<uint64_t>(in.ptr);
    out.output = reinterpret_cast<uint64_t>(dst.ptr) + output_offset_bytes;
    out.rows = rows;
    out.out_features = e.rows;
    out.k = e.cols;
    out.input_row_stride = in.row_stride;
    out.output_row_stride = dst.row_stride;
    out.output_dtype = out_bf16 ? ::shelf::kernel::Bf16GemmOutputDType::BF16
                                : ::shelf::kernel::Bf16GemmOutputDType::F32;
    out.config = *config;
    out.output_rows_domain =
        dst.row_domain == ValueRowDomain::OUTPUT_ROWS;
    switch (config->id) {
        case ::shelf::kernel::Bf16GemmConfigId::ExactRows:
            out.variant = PhysicalBf16Variant::ExactRows;
            out.grid_x = ::shelf::kernel::bf16_exact_rows_grid_x(e.rows);
            out.grid_y = 1u;
            out.workgroup = ::shelf::kernel::kBf16GemmExactRowsThreads;
            break;
        case ::shelf::kernel::Bf16GemmConfigId::ExactRowsDot2:
            out.variant = PhysicalBf16Variant::ExactRowsDot2;
            out.grid_x = ::shelf::kernel::bf16_exact_rows_grid_x(e.rows);
            out.grid_y = 1u;
            out.workgroup = ::shelf::kernel::kBf16GemmExactRowsThreads;
            break;
        case ::shelf::kernel::Bf16GemmConfigId::SmallRows:
            out.variant = PhysicalBf16Variant::SmallRows;
            out.grid_x = e.rows;
            out.grid_y = 1u;
            out.workgroup = ::shelf::kernel::kBf16GemmExactRowsThreads;
            break;
        case ::shelf::kernel::Bf16GemmConfigId::WmmaSmallM:
            out.variant = PhysicalBf16Variant::WmmaSmallM;
            out.grid_x = (e.rows + ::shelf::kernel::kBf16WmmaOutTile * config->out_tiles - 1u) /
                         (::shelf::kernel::kBf16WmmaOutTile * config->out_tiles);
            out.grid_y = 1u;
            out.workgroup = ::shelf::kernel::kBf16WmmaThreads * config->k_waves;
            break;
        case ::shelf::kernel::Bf16GemmConfigId::WmmaKPartition:
            out.variant = PhysicalBf16Variant::WmmaKPartition;
            out.grid_x = ::shelf::kernel::bf16_wmma_grid_x(e.rows);
            out.grid_y = ::shelf::kernel::bf16_wmma_grid_y(rows, 1u);
            out.workgroup = ::shelf::kernel::kBf16SplitKWmmaThreads;
            break;
        case ::shelf::kernel::Bf16GemmConfigId::WmmaWide:
            out.variant = PhysicalBf16Variant::WmmaWide;
            out.grid_x = rows >= 512u
                             ? ::shelf::kernel::bf16_wmma_grid_x_wide(e.rows)
                             : ::shelf::kernel::bf16_wmma_grid_x(e.rows);
            out.grid_y = ::shelf::kernel::bf16_wmma_grid_y(
                rows, ::shelf::kernel::kBf16WmmaWideRowTiles);
            out.workgroup = ::shelf::kernel::kBf16WmmaThreads;
            break;
        case ::shelf::kernel::Bf16GemmConfigId::Wmma:
            out.variant = PhysicalBf16Variant::Wmma;
            out.grid_x = ::shelf::kernel::bf16_wmma_grid_x(e.rows);
            out.grid_y = ::shelf::kernel::bf16_wmma_grid_y(rows, 1u);
            out.workgroup = ::shelf::kernel::kBf16WmmaThreads;
            break;
    }
    return PhysicalResolveStatus::Applicable;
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
    if (ctx.use_batched_exl3 && !ctx.tp_peer_armed && !attn_producer && !gdn_producer &&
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
        const bool rb32_full_ok = (out_bf16 || rb32_f32_ok) && !plamo_prefill &&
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

Result<OptimizedLaunchResult> try_launch_linear_exl3_mul24(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream, const ::shelf::kernel::Exl3SwigluProducer* producer,
    const ::shelf::kernel::Exl3GdnProducer* gdn_producer,
    const ::shelf::kernel::Exl3AttnProducer* attn_producer, BoundaryDeferred* deferred,
    const FinalProducer* final_producer) {
    if (deferred) *deferred = {};
    if (b.output_count != 1 || b.input_count != 1)
        return Status::invalid_state("exl3 int8 linear: bad io count", __FILE__, __LINE__);
    if (b.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return Status::invalid_state("exl3 int8 linear: weight_index invalid", __FILE__, __LINE__);
    const ::shelf::runtime::WeightSlot e = ctx.weights[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
        e.payload.exl3.codes == nullptr || e.payload.exl3.suh == nullptr ||
        e.payload.exl3.svh == nullptr) {
        return Status::invalid_state("exl3 int8 linear: bad weight slot", __FILE__, __LINE__);
    }
    if (e.rows == 0 || e.cols == 0 || e.k_padded != e.cols || (e.cols % 128u) != 0u || (e.rows % 128u) != 0u)
        return Status::invalid_state("exl3 int8 linear: weight dims invalid", __FILE__, __LINE__);
    auto in_res = resolve_host_value(program, ::shelf::runtime::ValueId{b.input_slots[0]}, ctx);
    if (!in_res.ok()) return in_res.status();
    const HostResolvedValue in = in_res.value();
    if (in.dtype != ValueDType::BF16) return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (in.feature_count != e.cols)
        return Status::invalid_state("exl3 int8 linear: input features != weight cols", __FILE__, __LINE__);
    auto out_res = resolve_host_value(program, ::shelf::runtime::ValueId{b.output_slots[0]}, ctx);
    if (!out_res.ok()) return out_res.status();
    const HostResolvedValue dst = out_res.value();
    const uint64_t expected_out_features =
        e.output_col_total != 0u ? static_cast<uint64_t>(e.output_col_total) : static_cast<uint64_t>(e.rows);
    if (static_cast<uint64_t>(dst.feature_count) != expected_out_features)
        return Status::invalid_state("exl3 int8 linear: output features mismatch", __FILE__, __LINE__);
    if (e.output_col_total != 0u &&
        static_cast<uint64_t>(e.output_col_offset) + e.rows > static_cast<uint64_t>(e.output_col_total))
        return Status::invalid_state("exl3 int8 linear: column offset out of range", __FILE__, __LINE__);
    const bool out_bf16 = dst.dtype == ValueDType::BF16;
    if (!out_bf16 && dst.dtype != ValueDType::F32)
        return Status::invalid_state("exl3 int8 linear: output dtype not BF16/F32", __FILE__, __LINE__);
    const uint32_t rows = rows_for(dst, ctx);
    return launch_linear_exl3_mul24_resolved(
        e, in, dst, rows, out_bf16, ctx, stream,
        producer, gdn_producer, attn_producer, deferred, final_producer,
        b.output_slots[0]);
}

Result<OptimizedLaunchResult> try_launch_mtp_fc_hidden_combine(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    constexpr OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (dispatch_index + 4u >= dispatch_end) return miss;
    const auto& d0 = program.dispatches[dispatch_index];
    if (d0.kernel_id != KernelId::LINEAR_EXL3_INT8 || d0.input_count != 1u ||
        d0.output_count != 1u || d0.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return miss;
    const auto& d1 = program.dispatches[dispatch_index + 1u];
    if (d1.kernel_id != KernelId::RESIDUAL_ADD || d1.input_count != 2u || d1.output_count != 1u)
        return miss;
    uint32_t emb_slot = UINT32_MAX;
    if (d1.input_slots[1] == d0.output_slots[0]) emb_slot = d1.input_slots[0];
    else if (d1.input_slots[0] == d0.output_slots[0]) emb_slot = d1.input_slots[1];
    else return miss;
    const uint32_t weight_idx = d0.weight_index;
    const ::shelf::runtime::WeightSlot& w = ctx.weights[weight_idx];
    if (w.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
        w.payload.exl3.codes == nullptr || w.payload.exl3.suh == nullptr ||
        w.payload.exl3.svh == nullptr ||
        w.output_col_total != 0u || w.output_col_offset != 0u ||
        w.rows == 0u || w.cols == 0u || w.k_padded != w.cols ||
        (w.cols % 128u) != 0u || (w.rows % 128u) != 0u)
        return miss;

    auto in0_res = resolve_host_value(program, ::shelf::runtime::ValueId{d0.input_slots[0]}, ctx);
    if (!in0_res.ok()) return in0_res.status();
    const HostResolvedValue in0 = in0_res.value();
    if (in0.dtype != ValueDType::BF16 || in0.feature_count != w.cols) return miss;
    auto emb_res = resolve_host_value(program, ::shelf::runtime::ValueId{emb_slot}, ctx);
    if (!emb_res.ok()) return emb_res.status();
    const HostResolvedValue emb = emb_res.value();
    if (emb.dtype != ValueDType::BF16 || emb.feature_count != w.rows) return miss;
    const uint32_t rows = rows_for(emb, ctx);
    if (rows == 0u || rows_for(in0, ctx) != rows) return miss;

    const uint32_t hidden = w.rows;
    size_t pos = dispatch_index + 2u;
    uint32_t prev_cat_slot = d1.output_slots[0];
    uint32_t hc = 1u;
    while (pos + 2u < dispatch_end) {
        const auto& fc = program.dispatches[pos];
        const auto& add = program.dispatches[pos + 1u];
        const auto& cat = program.dispatches[pos + 2u];
        if (fc.kernel_id != KernelId::LINEAR_EXL3_INT8 || fc.input_count != 1u ||
            fc.output_count != 1u || fc.weight_index != weight_idx)
            break;
        if (add.kernel_id != KernelId::RESIDUAL_ADD || add.input_count != 2u || add.output_count != 1u)
            break;
        const bool add_ok =
            (add.input_slots[0] == emb_slot && add.input_slots[1] == fc.output_slots[0]) ||
            (add.input_slots[1] == emb_slot && add.input_slots[0] == fc.output_slots[0]);
        if (!add_ok) break;
        if (cat.kernel_id != KernelId::CONCAT || cat.input_count != 2u || cat.output_count != 1u)
            break;
        if (cat.input_slots[0] != prev_cat_slot || cat.input_slots[1] != add.output_slots[0])
            break;
        auto ins_res = resolve_host_value(program, ::shelf::runtime::ValueId{fc.input_slots[0]}, ctx);
        if (!ins_res.ok()) return ins_res.status();
        const HostResolvedValue ins = ins_res.value();
        if (ins.dtype != ValueDType::BF16 || ins.feature_count != w.cols || ins.row_stride != in0.row_stride)
            break;
        if (reinterpret_cast<uintptr_t>(ins.ptr) !=
            reinterpret_cast<uintptr_t>(in0.ptr) + static_cast<size_t>(hc) * w.cols * sizeof(bf16_t))
            break;
        prev_cat_slot = cat.output_slots[0];
        pos += 3u;
        ++hc;
    }
    if (hc < 2u || in0.row_stride != static_cast<uint32_t>(hc) * w.cols) return miss;
    auto hyper_res = resolve_host_value(program, ::shelf::runtime::ValueId{prev_cat_slot}, ctx);
    if (!hyper_res.ok()) return hyper_res.status();
    const HostResolvedValue hyper = hyper_res.value();
    if (hyper.dtype != ValueDType::BF16 || hyper.feature_count != hc * hidden ||
        hyper.row_stride != hc * hidden || rows_for(hyper, ctx) != rows)
        return miss;

    auto overlaps = [](const void* a_ptr, size_t a_bytes, const void* b_ptr, size_t b_bytes) -> bool {
        const uintptr_t a0 = reinterpret_cast<uintptr_t>(a_ptr);
        const uintptr_t b0 = reinterpret_cast<uintptr_t>(b_ptr);
        return a0 < b0 + b_bytes && b0 < a0 + a_bytes;
    };
    const uint32_t total_rows = rows * hc;
    const size_t in_bytes = static_cast<size_t>(total_rows) * w.cols * sizeof(bf16_t);
    const size_t hyper_bytes = static_cast<size_t>(total_rows) * hidden * sizeof(bf16_t);
    const size_t emb_bytes = static_cast<size_t>(rows) * emb.row_stride * sizeof(bf16_t);
    const bool overlap_in = overlaps(hyper.ptr, hyper_bytes, in0.ptr, in_bytes);
    const bool overlap_emb = overlaps(hyper.ptr, hyper_bytes, emb.ptr, emb_bytes);
    const bool use_scratch = overlap_in || overlap_emb;
    void* gemm_dst_ptr = hyper.ptr;
    const void* add_emb_ptr = emb.ptr;
    uint32_t add_emb_stride = emb.row_stride;
    if (use_scratch) {
        const size_t aligned_hyper = (hyper_bytes + 255u) & ~size_t{255u};
        const size_t emb_copy_bytes = overlap_emb ? static_cast<size_t>(rows) * hidden * sizeof(bf16_t) : 0u;
        if (ctx.scratch == nullptr ||
            static_cast<size_t>(ctx.scratch_floats) * sizeof(float) < aligned_hyper + emb_copy_bytes)
            return miss;
        gemm_dst_ptr = static_cast<void*>(ctx.scratch);
        if (overlap_emb) {
            bf16_t* emb_tmp = reinterpret_cast<bf16_t*>(reinterpret_cast<uint8_t*>(ctx.scratch) + aligned_hyper);
            const hipError_t cerr = hipMemcpy2DAsync(
                emb_tmp, static_cast<size_t>(hidden) * sizeof(bf16_t),
                emb.ptr, static_cast<size_t>(emb.row_stride) * sizeof(bf16_t),
                static_cast<size_t>(hidden) * sizeof(bf16_t), rows,
                hipMemcpyDeviceToDevice, stream);
            if (cerr != hipSuccess)
                return Status::hip_error("mtp fc_hidden emb copy", hipGetErrorString(cerr), __FILE__, __LINE__);
            add_emb_ptr = emb_tmp;
            add_emb_stride = hidden;
        }
    }

    HostResolvedValue flat_in = in0;
    flat_in.row_stride = w.cols;
    flat_in.feature_count = w.cols;
    HostResolvedValue flat_dst = hyper;
    flat_dst.ptr = gemm_dst_ptr;
    flat_dst.row_stride = hidden;
    flat_dst.feature_count = hidden;

    auto launched = launch_linear_exl3_mul24_resolved(
        w, flat_in, flat_dst, total_rows, true, ctx, stream,
        nullptr, nullptr, nullptr, nullptr, nullptr);
    if (!launched.ok() || launched.value().kind != OptimizedLaunchKind::Launched)
        return launched;

    const hipError_t herr = ::shelf::kernel::launch_broadcast_residual_add_bf16(
        static_cast<const bf16_t*>(add_emb_ptr), add_emb_stride,
        static_cast<const bf16_t*>(gemm_dst_ptr), hidden,
        static_cast<bf16_t*>(hyper.ptr), hidden,
        rows, hc, hidden, stream);
    if (herr != hipSuccess)
        return Status::hip_error("mtp fc_hidden broadcast add", hipGetErrorString(herr), __FILE__, __LINE__);
    record_physical_launch(1u);
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, static_cast<uint32_t>(pos - dispatch_index)};
}

Result<OptimizedLaunchResult> try_launch_linear_bf16(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    PhysicalBf16Launch launch{};
    const Result<PhysicalResolveStatus> resolved =
        resolve_bf16_physical(program, b, ctx, launch);
    if (!resolved.ok())
        return resolved.status();
    if (resolved.value() == PhysicalResolveStatus::NotApplicable)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (resolved.value() == PhysicalResolveStatus::Skipped)
        return OptimizedLaunchResult{OptimizedLaunchKind::Skipped, 1u};
    constexpr uint32_t kLtMinRows = 128u;
    hipError_t herr = hipErrorNotSupported;
    if (launch.rows >= kLtMinRows) {
        herr = shelf::execution::gemm_bf16_lt(
            reinterpret_cast<const ::shelf::bf16_t*>(launch.weight),
            reinterpret_cast<const ::shelf::bf16_t*>(launch.input),
            reinterpret_cast<void*>(launch.output), launch.rows, launch.out_features,
            launch.k, launch.input_row_stride, launch.output_row_stride,
            launch.output_dtype == ::shelf::kernel::Bf16GemmOutputDType::BF16, stream);
    }
    if (herr == hipErrorNotSupported) {
        herr = ::shelf::kernel::launch_gemm_bf16(
            launch.config, reinterpret_cast<const ::shelf::bf16_t*>(launch.weight),
            reinterpret_cast<const ::shelf::bf16_t*>(launch.input),
            reinterpret_cast<void*>(launch.output), launch.output_dtype,
            launch.rows, launch.out_features, launch.k, launch.input_row_stride,
            launch.output_row_stride, stream);
    }
    if (herr == hipErrorNotSupported)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (herr != hipSuccess)
        return Status::hip_error("bf16 gemm launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}


Result<OptimizedLaunchResult> try_launch_linear_bf16_pair(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto miss = OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};

    if (dispatch_index + 1u >= program.dispatches.size()) return miss;
    const auto& b0 = program.dispatches[dispatch_index];
    const auto& b1 = program.dispatches[dispatch_index + 1u];
    if (b0.kernel_id != ::shelf::runtime::KernelId::LINEAR_BF16 ||
        b1.kernel_id != ::shelf::runtime::KernelId::LINEAR_BF16 ||
        b0.input_count != 1u || b0.output_count != 1u || b1.input_count != 1u ||
        b1.output_count != 1u)
        return miss;
    if (b0.input_slots[0] != b1.input_slots[0]) return miss;
    PhysicalBf16Launch l0{};
    PhysicalBf16Launch l1{};
    const Result<PhysicalResolveStatus> r0 = resolve_bf16_physical(program, b0, ctx, l0);
    if (!r0.ok()) return r0.status();
    if (r0.value() != PhysicalResolveStatus::Applicable) return miss;
    const Result<PhysicalResolveStatus> r1 = resolve_bf16_physical(program, b1, ctx, l1);
    if (!r1.ok()) return r1.status();
    if (r1.value() != PhysicalResolveStatus::Applicable) return miss;
    if (l0.variant != PhysicalBf16Variant::ExactRows ||
        l1.variant != PhysicalBf16Variant::ExactRows)
        return miss;
    if (l0.rows == 0u || l0.rows != l1.rows ||
        l0.rows > ::shelf::kernel::kBf16GemmExactRowsKernelMax)
        return miss;
    if (l0.k != l1.k || l0.input != l1.input ||
        l0.input_row_stride != l1.input_row_stride)
        return miss;
    const hipError_t herr = ::shelf::kernel::launch_gemm_bf16_exact_rows_pair(
        reinterpret_cast<const ::shelf::bf16_t*>(l0.weight),
        reinterpret_cast<void*>(l0.output), l0.output_dtype, l0.out_features,
        l0.output_row_stride,
        reinterpret_cast<const ::shelf::bf16_t*>(l1.weight),
        reinterpret_cast<void*>(l1.output), l1.output_dtype, l1.out_features,
        l1.output_row_stride,
        reinterpret_cast<const ::shelf::bf16_t*>(l0.input), l0.input_row_stride, l0.rows,
        l0.k, false, stream);
    if (herr == hipErrorNotSupported) return miss;
    if (herr != hipSuccess)
        return Status::hip_error("bf16 pair gemm launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
}


Result<OptimizedLaunchResult> try_launch_linear_hyper_up_mix(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto miss = OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    constexpr bool wide_enabled = true;
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u) return miss;
    if (dispatch_index + 1u >= dispatch_end || dispatch_end > program.dispatches.size()) return miss;
    const auto& b0 = program.dispatches[dispatch_index];
    const auto& b1 = program.dispatches[dispatch_index + 1u];
    const bool is_bf16 = b0.kernel_id == ::shelf::runtime::KernelId::LINEAR_BF16;
    const bool is_int8_w32 = b0.kernel_id == ::shelf::runtime::KernelId::LINEAR_INT8_W32;
    if ((!is_bf16 && !is_int8_w32) || b1.kernel_id != ::shelf::runtime::KernelId::HYPER_MIX)
        return miss;
    if (b0.input_count != 1u || b0.output_count != 1u || b1.input_count != 2u ||
        b1.output_count != 1u)
        return miss;
    if (b1.input_slots[0] != b0.output_slots[0]) return miss;
    const uint32_t hc = b1.group_size;
    const uint32_t hidden = b1.flags;
    if (hc == 0u || hidden == 0u || hc > ::shelf::kernel::kHyperUpMixMaxHc) return miss;

    if (static_cast<uint64_t>(hc) * hidden > UINT32_MAX ||
        (ctx.tp_peer_armed && ctx.tp_peer_value == b0.output_slots[0]) ||
        !program.has_exclusive_workspace_input(dispatch_index + 1u, 0u)) return miss;

    const void* up_weight = nullptr;
    const void* up_scales = nullptr;
    const void* input_ptr = nullptr;
    uint32_t rows = 0u;
    uint32_t k = 0u;
    uint32_t input_stride = 0u;
    const void* gate_expected_ptr = nullptr;

    if (is_bf16) {
        if (b0.weight_index >= ctx.weight_count || ctx.weights == nullptr) return miss;
        const auto& e = ctx.weights[b0.weight_index];
        if (e.format != ::shelf::quantization::WeightFormat::Bf16) return miss;
        if (e.payload.bf16.data == nullptr || e.rows == 0u || e.cols == 0u) return miss;
        if (e.rows != hc * hidden || e.output_col_offset != 0u || e.output_col_total != 0u)
            return miss;
        auto in_res = resolve_host_value(program, ::shelf::runtime::ValueId{b0.input_slots[0]}, ctx);
        if (!in_res.ok()) return in_res.status();
        auto out0_res = resolve_host_value(program, ::shelf::runtime::ValueId{b0.output_slots[0]}, ctx);
        if (!out0_res.ok()) return out0_res.status();
        const HostResolvedValue& inv = in_res.value();
        const HostResolvedValue& out0v = out0_res.value();
        if (inv.ptr == nullptr || out0v.ptr == nullptr) return miss;
        if (inv.dtype != ValueDType::BF16 || out0v.dtype != ValueDType::BF16) return miss;
        if (inv.row_domain != out0v.row_domain) return miss;
        if (inv.feature_count != e.cols || out0v.feature_count != e.rows) return miss;
        if (inv.row_stride < e.cols || out0v.row_stride < e.rows) return miss;
        rows = rows_for(out0v, ctx);
        if (rows == 0u) return miss;
        if (rows <= ::shelf::kernel::kBf16GemmExactRowsKernelMax) {
            PhysicalBf16Launch l{};
            const Result<PhysicalResolveStatus> resolved =
                resolve_bf16_physical(program, b0, ctx, l);
            if (!resolved.ok()) return resolved.status();
            if (resolved.value() != PhysicalResolveStatus::Applicable) return miss;
            if (l.variant != PhysicalBf16Variant::ExactRows) return miss;
        }
        up_weight = e.payload.bf16.data;
        input_ptr = inv.ptr;
        k = e.cols;
        input_stride = inv.row_stride;
        gate_expected_ptr = out0v.ptr;
    } else {
        if (b0.weight_index >= ctx.weight_count || ctx.weights == nullptr) return miss;
        const auto& e = ctx.weights[b0.weight_index];
        if (e.format != ::shelf::quantization::WeightFormat::Int8W32) return miss;
        if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
            e.rows == 0u || e.cols == 0u) return miss;
        if ((e.cols % 32u) != 0u || e.k_padded != e.cols) return miss;
        if (e.rows != hc * hidden || e.output_col_offset != 0u || e.output_col_total != 0u) return miss;
        auto in_res = resolve_host_value(program, ::shelf::runtime::ValueId{b0.input_slots[0]}, ctx);
        if (!in_res.ok()) return in_res.status();
        auto out0_res = resolve_host_value(program, ::shelf::runtime::ValueId{b0.output_slots[0]}, ctx);
        if (!out0_res.ok()) return out0_res.status();
        const HostResolvedValue& inv = in_res.value();
        const HostResolvedValue& out0v = out0_res.value();
        if (inv.ptr == nullptr || out0v.ptr == nullptr) return miss;
        if (inv.dtype != ValueDType::BF16 || out0v.dtype != ValueDType::BF16) return miss;
        if (inv.row_domain != out0v.row_domain) return miss;
        if (inv.feature_count != e.cols || out0v.feature_count != e.rows) return miss;
        if (inv.row_stride < e.cols || out0v.row_stride < e.rows) return miss;
        rows = rows_for(out0v, ctx);
        if (rows == 0u) return miss;
        if (rows > ::shelf::kernel::kBf16GemmExactRowsKernelMax && !e.prefill_w8a8) return miss;
        up_weight = e.payload.block.codes;
        up_scales = e.payload.block.scales;
        input_ptr = inv.ptr;
        k = e.cols;
        input_stride = inv.row_stride;
        gate_expected_ptr = out0v.ptr;
    }

    auto gate = resolve_host_value(program, ::shelf::runtime::ValueId{b1.input_slots[0]}, ctx);
    if (!gate.ok()) return gate.status();
    auto normed = resolve_host_value(program, ::shelf::runtime::ValueId{b1.input_slots[1]}, ctx);
    if (!normed.ok()) return normed.status();
    auto out = resolve_host_value(program, ::shelf::runtime::ValueId{b1.output_slots[0]}, ctx);
    if (!out.ok()) return out.status();
    if (gate.value().dtype != ValueDType::BF16 || normed.value().dtype != ValueDType::BF16 ||
        out.value().dtype != ValueDType::BF16)
        return miss;
    if (gate.value().feature_count != hc * hidden || normed.value().feature_count != hc * hidden ||
        out.value().feature_count != hidden)
        return miss;
    if (gate.value().row_domain != normed.value().row_domain ||
        gate.value().row_domain != out.value().row_domain)
        return miss;
    if (gate.value().ptr != gate_expected_ptr ||
        normed.value().ptr == nullptr || out.value().ptr == nullptr)
        return miss;
    if (rows_for(out.value(), ctx) != rows) return miss;

    auto spans_disjoint = [](const void* a, uint64_t a_bytes,
                             const void* b, uint64_t b_bytes) -> bool {
        const uint64_t pa = reinterpret_cast<uintptr_t>(a);
        const uint64_t pb = reinterpret_cast<uintptr_t>(b);
        return pa + a_bytes <= pb || pb + b_bytes <= pa;
    };
    const uint64_t out_bytes =
        (static_cast<uint64_t>(rows - 1u) * out.value().row_stride + hidden) * 2u;
    const uint64_t in_bytes =
        (static_cast<uint64_t>(rows - 1u) * input_stride + k) * 2u;
    const uint64_t normed_bytes =
        (static_cast<uint64_t>(rows - 1u) * normed.value().row_stride +
         static_cast<uint64_t>(hc) * hidden) * 2u;
    if (!spans_disjoint(out.value().ptr, out_bytes, input_ptr, in_bytes) ||
        !spans_disjoint(out.value().ptr, out_bytes, normed.value().ptr, normed_bytes)) {
        return miss;
    }

    ::shelf::kernel::HyperUpMixArgs args{};
    args.up_weight = up_weight;
    args.input = input_ptr;
    args.normed = normed.value().ptr;
    args.output = out.value().ptr;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.k = k;
    args.input_stride = input_stride;
    args.normed_stride = normed.value().row_stride;
    args.output_stride = out.value().row_stride;
    args.sigmoid_gate = b1.compute_spec != 0u ? 1u : 0u;
    args.up_scales = up_scales;
    args.up_is_int8_w32 = is_int8_w32 ? 1u : 0u;
    if (rows > ::shelf::kernel::kBf16GemmExactRowsKernelMax &&
        (!wide_enabled || !::shelf::kernel::hyper_up_mix_wide_eligible(args))) {
        return miss;
    }
    const bool allow_small_wmma = ctx.mtp_draft && ctx.head_screen_mode == ::shelf::kernel::HeadScreenMode::Bit2;
    const hipError_t herr = ::shelf::kernel::launch_hyper_up_mix(args, stream, allow_small_wmma);
    if (herr == hipErrorNotSupported) return miss;
    if (herr != hipSuccess)
        return Status::hip_error("hyper up+mix launch", hipGetErrorString(herr), __FILE__,
                                 __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
}


Result<OptimizedLaunchResult> try_launch_linear_int8_w32(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto miss = OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (b.input_count != 1u || b.output_count != 1u) return miss;
    if (b.weight_index >= ctx.weight_count || ctx.weights == nullptr)
        return miss;
    const auto& e = ctx.weights[b.weight_index];
    if (e.format != ::shelf::quantization::WeightFormat::Int8W32) return miss;
    if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
        e.rows == 0u || e.cols == 0u) return miss;
    if ((e.cols % 32u) != 0u || e.k_padded != e.cols) return miss;
    auto input = resolve_host_value(program, ::shelf::runtime::ValueId{b.input_slots[0]}, ctx);
    if (!input.ok()) return input.status();
    auto output = resolve_host_value(program, ::shelf::runtime::ValueId{b.output_slots[0]}, ctx);
    if (!output.ok()) return output.status();
    const HostResolvedValue& inv = input.value();
    const HostResolvedValue& outv = output.value();
    const uint32_t rows = rows_for(outv, ctx);
    // A zero-row context still walks the head dispatch; there is nothing to compute,
    // and the device interpreter has no int8 w32 opcode to fall back to.
    if (rows == 0u) return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
    if (inv.ptr == nullptr || outv.ptr == nullptr) return miss;
    const bool out_bf16 = outv.dtype == ::shelf::runtime::ValueDType::BF16;
    const bool out_f32 = outv.dtype == ::shelf::runtime::ValueDType::F32;
    if (inv.dtype != ::shelf::runtime::ValueDType::BF16 || (!out_bf16 && !out_f32))
        return miss;
    if (inv.feature_count != e.cols || outv.feature_count < e.rows) return miss;
    if (inv.row_stride < e.cols || outv.row_stride < outv.feature_count) return miss;
    if (static_cast<uint64_t>(e.output_col_offset) + e.rows > outv.feature_count) return miss;
    const uint64_t out_elem_bytes = out_bf16 ? sizeof(::shelf::bf16_t) : sizeof(float);
    void* out_ptr = static_cast<uint8_t*>(outv.ptr) +
                    static_cast<std::size_t>(e.output_col_offset) * out_elem_bytes;
    if (e.prefill_w8a8 && out_bf16 && rows > ::shelf::kernel::kBf16GemmExactRowsKernelMax &&
        ::shelf::kernel::detail::device_supports_gfx12_wmma() &&
        (reinterpret_cast<uintptr_t>(inv.ptr) & 15u) == 0u && (inv.row_stride & 7u) == 0u &&
        (reinterpret_cast<uintptr_t>(e.payload.block.codes) & 15u) == 0u) {
        const uint64_t codes_bytes = (static_cast<uint64_t>(rows) * e.cols + 255ull) & ~255ull;
        const uint64_t scales_bytes =
            static_cast<uint64_t>(rows) * (e.cols >> 5u) * sizeof(float);
        const uint64_t total_scratch = codes_bytes + scales_bytes;
        const uint64_t split_offset = (total_scratch + 255ull) & ~255ull;
        const uint64_t max_split_bytes =
            ::shelf::kernel::int8_w32_splitk_workspace_bytes(rows, e.rows, e.cols);
        const uint64_t in_bytes =
            (static_cast<uint64_t>(rows - 1u) * inv.row_stride + e.cols) * sizeof(::shelf::bf16_t);
        const uint64_t out_bytes =
            (static_cast<uint64_t>(rows - 1u) * outv.row_stride + outv.feature_count) *
            sizeof(::shelf::bf16_t);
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
                if (disjoint(cands[ci], probe_bytes, inv.ptr, in_bytes) &&
                    disjoint(cands[ci], probe_bytes, outv.ptr, out_bytes)) {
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
                static_cast<const ::shelf::bf16_t*>(inv.ptr), inv.row_stride, scratch, e.cols,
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
                outv.row_stride, ::shelf::kernel::Int8W32GemmOutputDType::BF16, rows, e.rows,
                e.cols, stream, split_ptr, split_bytes);
            if (derr != hipSuccess) {
                return Status::hip_error("int8 w32 w8a8 prequant launch", hipGetErrorString(derr),
                                         __FILE__, __LINE__);
            }
            record_physical_launch(2u);
            record_optimized_op();
            return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
        }
    }
    const hipError_t herr = ::shelf::kernel::launch_linear_int8_w32(
        static_cast<const ::shelf::bf16_t*>(inv.ptr), inv.row_stride,
        static_cast<const uint8_t*>(e.payload.block.codes),
        static_cast<const ::shelf::fp16_t*>(e.payload.block.scales), out_ptr, outv.row_stride,
        out_bf16 ? ::shelf::kernel::Int8W32GemmOutputDType::BF16
                 : ::shelf::kernel::Int8W32GemmOutputDType::F32,
        rows, e.rows, e.cols, stream, e.prefill_w8a8);
    if (herr != hipSuccess)
        return Status::hip_error("int8 w32 linear launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_silu_linear_hyper_up_mix(
    const ::shelf::runtime::Program& program,
    std::size_t dispatch_index,
    std::size_t dispatch_end,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto miss = OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u)
        return miss;
    if (dispatch_index + 2u >= dispatch_end || dispatch_end > program.dispatches.size())
        return miss;
    const auto& b0 = program.dispatches[dispatch_index];
    const auto& b1 = program.dispatches[dispatch_index + 1u];
    const auto& b2 = program.dispatches[dispatch_index + 2u];
    if (b0.kernel_id != ::shelf::runtime::KernelId::SILU ||
        b1.kernel_id != ::shelf::runtime::KernelId::LINEAR_INT8_W32 ||
        b2.kernel_id != ::shelf::runtime::KernelId::HYPER_MIX) {
        return miss;
    }
    if (b0.input_count != 1u || b0.output_count != 1u || b1.input_count != 1u ||
        b1.output_count != 1u || b2.input_count != 2u || b2.output_count != 1u) {
        return miss;
    }
    if (b1.input_slots[0] != b0.output_slots[0] || b2.input_slots[0] != b1.output_slots[0]) {
        return miss;
    }
    if (ctx.tp_peer_armed && (ctx.tp_peer_value == b0.output_slots[0] ||
                              ctx.tp_peer_value == b1.output_slots[0])) {
        return miss;
    }
    if (!program.has_exclusive_workspace_input(dispatch_index + 1u, 0u) ||
        !program.has_exclusive_workspace_input(dispatch_index + 2u, 0u)) {
        return miss;
    }
    const uint32_t hc = b2.group_size;
    const uint32_t hidden = b2.flags;
    if (hc != 4u || hidden == 0u || static_cast<uint64_t>(hc) * hidden > UINT32_MAX) return miss;
    if (b1.weight_index >= ctx.weight_count || ctx.weights == nullptr) return miss;
    const auto& e = ctx.weights[b1.weight_index];
    if (!e.prefill_w8a8 || e.format != ::shelf::quantization::WeightFormat::Int8W32) return miss;
    if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
        e.rows != hc * hidden || e.cols == 0u || (e.cols % 32u) != 0u || e.k_padded != e.cols ||
        e.output_col_offset != 0u || e.output_col_total != 0u) {
        return miss;
    }

    auto in_res = resolve_host_value(program, ::shelf::runtime::ValueId{b0.input_slots[0]}, ctx);
    if (!in_res.ok()) return in_res.status();
    auto mid_res = resolve_host_value(program, ::shelf::runtime::ValueId{b0.output_slots[0]}, ctx);
    if (!mid_res.ok()) return mid_res.status();
    auto normed_res =
        resolve_host_value(program, ::shelf::runtime::ValueId{b2.input_slots[1]}, ctx);
    if (!normed_res.ok()) return normed_res.status();
    auto out_res = resolve_host_value(program, ::shelf::runtime::ValueId{b2.output_slots[0]}, ctx);
    if (!out_res.ok()) return out_res.status();

    const HostResolvedValue& inv = in_res.value();
    const HostResolvedValue& midv = mid_res.value();
    const HostResolvedValue& normed = normed_res.value();
    const HostResolvedValue& out = out_res.value();
    if (inv.ptr == nullptr || normed.ptr == nullptr || out.ptr == nullptr) return miss;
    if (inv.dtype != ValueDType::BF16 || midv.dtype != ValueDType::BF16 ||
        normed.dtype != ValueDType::BF16 || out.dtype != ValueDType::BF16) {
        return miss;
    }
    if (inv.row_domain != midv.row_domain || inv.row_domain != normed.row_domain ||
        inv.row_domain != out.row_domain) {
        return miss;
    }
    if (inv.feature_count != e.cols || midv.feature_count != e.cols ||
        normed.feature_count != hc * hidden || out.feature_count != hidden) {
        return miss;
    }
    if (inv.row_stride < e.cols || (inv.row_stride & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(inv.ptr) & 15u) != 0u) {
        return miss;
    }
    const uint32_t rows = rows_for(out, ctx);
    if (rows <= ::shelf::kernel::kBf16GemmExactRowsKernelMax) return miss;

    auto disjoint = [](const void* a, uint64_t ab, const void* b, uint64_t bb) -> bool {
        const uint64_t pa = reinterpret_cast<uintptr_t>(a);
        const uint64_t pb = reinterpret_cast<uintptr_t>(b);
        return pa + ab <= pb || pb + bb <= pa;
    };
    const uint64_t in_bytes =
        (static_cast<uint64_t>(rows - 1u) * inv.row_stride + e.cols) * sizeof(::shelf::bf16_t);
    const uint64_t normed_bytes =
        (static_cast<uint64_t>(rows - 1u) * normed.row_stride + static_cast<uint64_t>(hc) * hidden) *
        sizeof(::shelf::bf16_t);
    const uint64_t out_bytes =
        (static_cast<uint64_t>(rows - 1u) * out.row_stride + hidden) * sizeof(::shelf::bf16_t);
    if (!disjoint(out.ptr, out_bytes, normed.ptr, normed_bytes)) return miss;

    const uint64_t codes_bytes = (static_cast<uint64_t>(rows) * e.cols + 255ull) & ~255ull;
    const uint64_t scales_bytes = static_cast<uint64_t>(rows) * (e.cols >> 5u) * sizeof(float);
    const uint64_t total_scratch = codes_bytes + scales_bytes;
    uint8_t* scratch = nullptr;
    const void* cands[3] = {ctx.exl3_xrot, ctx.exl3_accum, ctx.exl3_dense};
    const uint64_t caps[3] = {static_cast<uint64_t>(ctx.exl3_xrot_bytes), ctx.exl3_accum_bytes,
                              ctx.exl3_dense_bytes};
    for (uint32_t ci = 0u; ci < 3u; ++ci) {
        if (cands[ci] == nullptr || caps[ci] < total_scratch) continue;
        if ((reinterpret_cast<uintptr_t>(cands[ci]) & 15u) != 0u) continue;
        if (disjoint(cands[ci], total_scratch, inv.ptr, in_bytes) &&
            disjoint(cands[ci], total_scratch, normed.ptr, normed_bytes) &&
            disjoint(cands[ci], total_scratch, out.ptr, out_bytes)) {
            scratch = static_cast<uint8_t*>(const_cast<void*>(cands[ci]));
            break;
        }
    }
    if (scratch == nullptr) return miss;

    float* scales_ptr = reinterpret_cast<float*>(scratch + codes_bytes);
    ::shelf::kernel::HyperUpMixArgs args{};
    args.up_weight = e.payload.block.codes;
    args.input = scratch;
    args.normed = normed.ptr;
    args.output = out.ptr;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.k = e.cols;
    args.input_stride = e.cols;
    args.normed_stride = normed.row_stride;
    args.output_stride = out.row_stride;
    args.sigmoid_gate = b2.compute_spec != 0u ? 1u : 0u;
    args.up_scales = e.payload.block.scales;
    args.up_is_int8_w32 = 1u;
    args.act_scales = scales_ptr;
    args.act_scales_stride = e.cols >> 5u;
    args.act_is_int8_g32 = 1u;
    if (!::shelf::kernel::hyper_up_mix_wide_eligible(args)) return miss;

    const hipError_t qerr = ::shelf::kernel::launch_silu_scale_quant_int8_g32(
        static_cast<const ::shelf::bf16_t*>(inv.ptr), inv.row_stride, scratch, e.cols, scales_ptr,
        e.cols >> 5u, b0.scalar_a, rows, e.cols, stream);
    if (qerr != hipSuccess) {
        return Status::hip_error("silu scale quant launch", hipGetErrorString(qerr), __FILE__,
                                 __LINE__);
    }
    const hipError_t herr = ::shelf::kernel::launch_hyper_up_mix(args, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("hyper up+mix w8a8 pq launch", hipGetErrorString(herr), __FILE__,
                                 __LINE__);
    }
    record_physical_launch(2u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
}

Result<OptimizedLaunchResult> try_launch_boundary_i8(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t,
    const ::shelf::kernel::PlamoExl3ProjectionGroup&);
Result<OptimizedLaunchResult> try_launch_boundary_i9(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t,
    const ::shelf::kernel::PlamoExl3ProjectionGroup&, const BoundaryDeferred&);

bool mxfp4_value_is_exclusive(const ::shelf::runtime::Program& program, uint32_t slot, size_t from,
                              size_t until);

Result<OptimizedLaunchResult> try_launch_weightless_qk_norm_rope(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.mrope_pos_3d != nullptr || i + 1u >= end) return miss;
    const auto& qn_d = program.dispatches[i];
    const auto& kn_d = program.dispatches[i + 1u];
    if (qn_d.kernel_id != KernelId::RMS_NORM || kn_d.kernel_id != KernelId::RMS_NORM ||
        qn_d.input_count != 1u || qn_d.output_count != 1u ||
        kn_d.input_count != 1u || kn_d.output_count != 1u) return miss;
    PhysicalRmsNormLaunch qn{}, kn{};
    auto rq = resolve_rmsnorm_physical(program, qn_d, ctx, qn);
    if (!rq.ok()) return rq.status();
    if (rq.value() != PhysicalResolveStatus::Applicable ||
        qn.weight_layout != ::shelf::kernel::RmsNormWeightLayout::NONE ||
        qn.input_dtype != ::shelf::kernel::RmsNormDataType::BF16 ||
        qn.group_size != 128u || qn.features == 0u || (qn.features % 128u) != 0u ||
        qn.rows == 0u || qn.rows > 65535u) return miss;
    auto rk = resolve_rmsnorm_physical(program, kn_d, ctx, kn);
    if (!rk.ok()) return rk.status();
    if (rk.value() != PhysicalResolveStatus::Applicable ||
        kn.weight_layout != ::shelf::kernel::RmsNormWeightLayout::NONE ||
        kn.input_dtype != ::shelf::kernel::RmsNormDataType::BF16 ||
        kn.output_dtype != qn.output_dtype ||
        kn.group_size != 128u || kn.features == 0u || (kn.features % 128u) != 0u ||
        kn.rows != qn.rows || kn.eps != qn.eps) return miss;

    auto span_overlap = [](uint64_t p0, uint32_t s0, uint32_t f0,
                           uint64_t p1, uint32_t s1, uint32_t f1, uint32_t rows) {
        const uint64_t e0 = p0 + (static_cast<uint64_t>(rows - 1u) * s0 + f0) * 2u;
        const uint64_t e1 = p1 + (static_cast<uint64_t>(rows - 1u) * s1 + f1) * 2u;
        return p0 < e1 && p1 < e0;
    };
    auto io_safe = [&](uint64_t qi, uint32_t qis, uint64_t qo, uint32_t qos,
                       uint64_t ki, uint32_t kis, uint64_t ko, uint32_t kos) {
        if (qi == 0u || qo == 0u || ki == 0u || ko == 0u) return false;
        const bool q_ok = !span_overlap(qo, qos, qn.features, qi, qis, qn.features, qn.rows) ||
            (qo == qi && qos == qis);
        const bool k_ok = !span_overlap(ko, kos, kn.features, ki, kis, kn.features, kn.rows) ||
            (ko == ki && kos == kis);
        return q_ok && k_ok &&
            !span_overlap(qo, qos, qn.features, ki, kis, kn.features, qn.rows) &&
            !span_overlap(ko, kos, kn.features, qi, qis, qn.features, kn.rows) &&
            !span_overlap(qo, qos, qn.features, ko, kos, kn.features, qn.rows);
    };

    if (qn.output_dtype == ::shelf::kernel::RmsNormDataType::F32 &&
        i + 3u < end &&
        program.dispatches[i + 2u].kernel_id == KernelId::ROPE &&
        program.dispatches[i + 3u].kernel_id == KernelId::ROPE) {
        const auto& qr_d = program.dispatches[i + 2u];
        const auto& kr_d = program.dispatches[i + 3u];
        if (qr_d.input_count == 1u && qr_d.output_count == 1u &&
            kr_d.input_count == 1u && kr_d.output_count == 1u &&
            qr_d.input_slots[0] == qn_d.output_slots[0] &&
            kr_d.input_slots[0] == kn_d.output_slots[0] &&
            mxfp4_value_is_exclusive(program, qn_d.output_slots[0], i + 3u, program.dispatches.size()) &&
            mxfp4_value_is_exclusive(program, kn_d.output_slots[0], i + 4u, program.dispatches.size())) {
            PhysicalRopeLaunch qr{}, kr{};
            auto rqr = resolve_rope_physical(program, qr_d, ctx, qr);
            if (!rqr.ok()) return rqr.status();
            auto rkr = resolve_rope_physical(program, kr_d, ctx, kr);
            if (!rkr.ok()) return rkr.status();
            if (rqr.value() == PhysicalResolveStatus::Applicable &&
                rkr.value() == PhysicalResolveStatus::Applicable &&
                qr.variant != PhysicalRopeVariant::Bf16Rounded &&
                kr.variant != PhysicalRopeVariant::Bf16Rounded &&
                qr.rows == qn.rows && kr.rows == kn.rows &&
                qr.head_dim == 128u && kr.head_dim == 128u &&
                qr.rotary_dim == 128u && kr.rotary_dim == 128u &&
                qr.features == qn.features && kr.features == kn.features &&
                qr.positions == kr.positions && qr.inv_freq == kr.inv_freq &&
                qr.theta == kr.theta && qr.attention_factor == kr.attention_factor &&
                qr.output_row_stride >= qn.features && kr.output_row_stride >= kn.features &&
                io_safe(qn.input, qn.input_row_stride, qr.output, qr.output_row_stride,
                        kn.input, kn.input_row_stride, kr.output, kr.output_row_stride)) {
                const hipError_t err = ::shelf::kernel::launch_weightless_qk_norm_rope_d128_bf16(
                    reinterpret_cast<const ::shelf::bf16_t*>(qn.input), qn.input_row_stride,
                    reinterpret_cast<::shelf::bf16_t*>(qr.output), qr.output_row_stride,
                    qn.features / 128u,
                    reinterpret_cast<const ::shelf::bf16_t*>(kn.input), kn.input_row_stride,
                    reinterpret_cast<::shelf::bf16_t*>(kr.output), kr.output_row_stride,
                    kn.features / 128u,
                    reinterpret_cast<const uint32_t*>(qr.positions),
                    qn.rows, qn.eps, true, qr.theta,
                    reinterpret_cast<const double*>(qr.inv_freq), qr.attention_factor, stream);
                if (err != hipSuccess)
                    return Status::hip_error("weightless qk norm rope", hipGetErrorString(err), __FILE__, __LINE__);
                record_physical_launch();
                for (uint32_t k = 0u; k < 4u; ++k) record_optimized_op();
                return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 4u};
            }
        }
        return miss;
    }

    if (qn.output_dtype == ::shelf::kernel::RmsNormDataType::BF16 &&
        io_safe(qn.input, qn.input_row_stride, qn.output, qn.output_row_stride,
                kn.input, kn.input_row_stride, kn.output, kn.output_row_stride)) {
        const hipError_t err = ::shelf::kernel::launch_weightless_qk_norm_rope_d128_bf16(
            reinterpret_cast<const ::shelf::bf16_t*>(qn.input), qn.input_row_stride,
            reinterpret_cast<::shelf::bf16_t*>(qn.output), qn.output_row_stride,
            qn.features / 128u,
            reinterpret_cast<const ::shelf::bf16_t*>(kn.input), kn.input_row_stride,
            reinterpret_cast<::shelf::bf16_t*>(kn.output), kn.output_row_stride,
            kn.features / 128u,
            nullptr, qn.rows, qn.eps, false, 0.0f, nullptr, 1.0f, stream);
        if (err != hipSuccess)
            return Status::hip_error("weightless qk norm", hipGetErrorString(err), __FILE__, __LINE__);
        record_physical_launch();
        record_optimized_op();
        record_optimized_op();
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
    }
    return miss;
}

Result<OptimizedLaunchResult> try_launch_exl3_projection(
    const ::shelf::runtime::Program& program, size_t first, size_t end,
    HostExecutionContext& ctx, hipStream_t stream,
    const ::shelf::runtime::DispatchBinding* producer = nullptr,
    const BoundaryDeferred* deferred = nullptr) {
    const auto miss = OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    const auto& binding = program.dispatches[first];
    if (binding.weight_index >= ctx.weight_count || ctx.weights == nullptr) return miss;
    const auto& weight = ctx.weights[binding.weight_index];
    const bool is_plamo = weight.has_exl3_linear_dense2b();
    constexpr bool generic_enabled = true;
    auto valid_proj_weight = [&](const ::shelf::runtime::WeightSlot& w, uint32_t r) {
        if (w.format != ::shelf::quantization::WeightFormat::Exl3Mul24) return false;
        if (r > 16u)
            return !w.exl3_rate_blocks() && !w.payload.exl3.half_rate &&
                   (w.payload.exl3.ka == 4u || w.payload.exl3.ka == 5u || w.payload.exl3.ka == 6u);
        if (w.exl3_rate_blocks()) return w.payload.exl3.ka == 0u && !w.payload.exl3.half_rate;
        return w.payload.exl3.half_rate ? (w.payload.exl3.ka >= 2u && w.payload.exl3.ka <= 4u)
                                   : (w.payload.exl3.ka >= 3u && w.payload.exl3.ka <= 6u);
    };
    const bool small_batch_only = weight.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
        (weight.exl3_rate_blocks() != nullptr || weight.payload.exl3.half_rate || weight.payload.exl3.ka == 3u);
    if (!is_plamo && (!valid_proj_weight(weight, 1u) ||
                      ctx.layer_override_count != 0u || !generic_enabled))
        return miss;
    if (binding.input_count != 1u || binding.output_count != 1u) return miss;
    auto input = resolve_host_value(program, ::shelf::runtime::ValueId{binding.input_slots[0]}, ctx);
    if (!input.ok()) return input.status();
    auto output = resolve_host_value(program, ::shelf::runtime::ValueId{binding.output_slots[0]}, ctx);
    if (!output.ok()) return output.status();
    const uint32_t rows = rows_for(output.value(), ctx);
    const bool use_prefill = is_plamo && rows >= 65u &&
        weight.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
        (weight.payload.exl3.ka == 4u || weight.payload.exl3.ka == 5u);
    if (rows == 0u || (!is_plamo && (!valid_proj_weight(weight, rows) || rows > (small_batch_only ? 16u : 64u))) || (rows >= 256u && !use_prefill) || input.value().dtype != ValueDType::BF16 ||
        output.value().dtype != ValueDType::BF16 ||
        ctx.exl3_xrot == nullptr || ctx.exl3_accum == nullptr)
        return miss;
    const bool custom_prefill =
        (!is_plamo && rows > 16u && ctx.num_prefill_requests != 0u) ||
        (ctx.use_batched_exl3 && !is_plamo &&
         rows >= kExl3Rb32MinRows && exl3_prefill_rb32_weight_ok(weight) &&
         ctx.exl3_dense != nullptr && ctx.exl3_dense_bytes >= 128ull * weight.cols);
    if (custom_prefill)
        return miss;
    const bool allow_mixed_group = !is_plamo && !use_prefill && rows <= 16u &&
        (producer == nullptr || producer->kernel_id == KernelId::RESIDUAL_ADD);
    auto bits_match = [&](const ::shelf::runtime::WeightSlot& w) {
        if (allow_mixed_group)
            return valid_proj_weight(w, rows);
        return w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
               weight.payload.exl3.ka == w.payload.exl3.ka &&
               weight.payload.exl3.half_rate == w.payload.exl3.half_rate &&
               weight.exl3_rate_blocks() == w.exl3_rate_blocks();
    };
    uint32_t count = 0u;
    if (is_plamo) {
        count = weight.rows == 3072u && weight.cols == 2560u ? 3u :
                weight.rows == 10240u && weight.cols == 2560u ? 2u : 1u;
        if (count > end - first) return miss;
    } else {
        while (count < 4u && first + count < end) {
            const auto& b = program.dispatches[first + count];
            if (b.kernel_id != KernelId::LINEAR_EXL3_INT8 || b.input_count != 1u ||
                b.output_count != 1u || b.input_slots[0] != binding.input_slots[0] ||
                b.weight_index >= ctx.weight_count) break;
            const auto& w = ctx.weights[b.weight_index];
            if (w.has_exl3_linear_dense2b() ||
                w.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
                !bits_match(w) || w.cols != weight.cols || w.k_padded != w.cols || w.experts != 1u ||
                w.rows == 0u || w.rows % 128u != 0u || w.output_col_total != 0u || w.output_col_offset != 0u ||
                !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh) break;
            ++count;
        }
        if (count < 2u) return miss;
    }
    ::shelf::kernel::PlamoExl3ProjectionGroup group{};
    ::shelf::kernel::PlamoExl3ProjectionRates proj_rates{};
    group.input = static_cast<const ::shelf::bf16_t*>(input.value().ptr);
    group.rows = rows;
    group.k = weight.cols;
    group.input_stride = input.value().row_stride;
    group.scale_stride_bytes = (group.k / 128u * 4u + 15u) & ~15u;
    group.count = count;
    uint64_t xoffset = 0u, yoffset = 0u;
    auto align = [](uint64_t offset) { return (offset + 255u) & ~uint64_t{255u}; };
    for (uint32_t j = 0u; j < count; ++j) {
        const auto& b = program.dispatches[first + j];
        if (b.kernel_id != KernelId::LINEAR_EXL3_INT8 || b.input_count != 1u ||
            b.output_count != 1u || b.input_slots[0] != binding.input_slots[0] ||
            b.weight_index >= ctx.weight_count) return miss;
        const auto& w = ctx.weights[b.weight_index];
        if (w.format != ::shelf::quantization::WeightFormat::Exl3Mul24) return miss;
        if (w.payload.exl3.ka == 3u && !w.payload.exl3.half_rate) group.three_bit_mask |= 1u << j;
        if (!is_plamo) {
            proj_rates.rate_x2[j] = w.exl3_rate_blocks()
                ? 0u
                : static_cast<uint8_t>(2u * w.payload.exl3.ka + (w.payload.exl3.half_rate ? 1u : 0u));
            proj_rates.rate_blocks[j] = w.exl3_rate_blocks();
        }
        const uint32_t expected_n = count == 3u && j != 0u ? 512u : weight.rows;
        if (w.has_exl3_linear_dense2b() != is_plamo ||
            !(is_plamo ? (w.payload.exl3.ka == weight.payload.exl3.ka && !w.payload.exl3.half_rate &&
                          !w.exl3_rate_blocks())
                       : bits_match(w)) ||
            w.cols != group.k || (is_plamo && w.rows != expected_n) ||
            w.output_col_total != 0u ||
            w.payload.exl3.codes == nullptr || w.payload.exl3.suh == nullptr ||
            w.payload.exl3.svh == nullptr)
            return miss;
        auto dst = resolve_host_value(program, ::shelf::runtime::ValueId{b.output_slots[0]}, ctx);
        if (!dst.ok()) return dst.status();
        if (dst.value().dtype != ValueDType::BF16 || dst.value().row_stride % 4u != 0u ||
            dst.value().feature_count != w.rows || rows_for(dst.value(), ctx) != rows ||
            input.value().feature_count != group.k)
            return miss;
        if (!is_plamo) {
            const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
                rows, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
            if (layout.chunk_rows != rows) return miss;
            const uintptr_t begin = reinterpret_cast<uintptr_t>(dst.value().ptr);
            const uintptr_t end_out = begin + (static_cast<uint64_t>(rows - 1u) * dst.value().row_stride + w.rows) * 2u;
            const uintptr_t in_begin = reinterpret_cast<uintptr_t>(input.value().ptr);
            const uintptr_t in_end = in_begin + (static_cast<uint64_t>(rows - 1u) * input.value().row_stride + group.k) * 2u;
            if (begin < in_end && in_begin < end_out) return miss;
            for (uint32_t i = 0; i < j; ++i) {
                const auto& prev = group.p[i];
                const uintptr_t prev_begin = reinterpret_cast<uintptr_t>(prev.out);
                const uintptr_t prev_end = prev_begin + (static_cast<uint64_t>(rows - 1u) * prev.out_stride + prev.n) * 2u;
                if (begin < prev_end && prev_begin < end_out) return miss;
            }
        }
        auto& p = group.p[j];
        p.n = w.rows;
        p.out_stride = dst.value().row_stride;
        p.out = static_cast<::shelf::bf16_t*>(dst.value().ptr);
        p.trellis = static_cast<const uint16_t*>(w.payload.exl3.codes);
        p.suh = static_cast<const uint16_t*>(w.payload.exl3.suh);
        p.svh = static_cast<const uint16_t*>(w.payload.exl3.svh);
        const uint32_t scratch_rows = static_cast<uint32_t>(std::min<uint64_t>(
            ctx.exl3_accum_bytes / (static_cast<uint64_t>(p.n) * 4u), UINT32_MAX));
        const uint32_t split_rows =
            ctx.splitk_tuning_rows != 0u ? ctx.splitk_tuning_rows : rows;
        p.splits = ::shelf::kernel::exl3_mul24_gemm_splits(split_rows, p.n, group.k, scratch_rows, w.payload.exl3.ka);
        if (w.has_exl3_split4() && ctx.num_prefill_requests == 0u && ctx.splitk_tuning_rows == 0u &&
            rows > 16u && rows <= 64u && scratch_rows >= 4u * rows) p.splits = 4u;
        xoffset = align(xoffset);
        p.codes = reinterpret_cast<int8_t*>(static_cast<uint8_t*>(ctx.exl3_xrot) + xoffset);
        xoffset += static_cast<uint64_t>(rows) * group.k;
        xoffset = align(xoffset);
        p.scales = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_xrot) + xoffset);
        xoffset += static_cast<uint64_t>(rows) * group.scale_stride_bytes;
        yoffset = align(yoffset);
        p.yprime = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_accum) + yoffset);
        yoffset += static_cast<uint64_t>(rows) * p.n * p.splits * 4u;
        if (xoffset > ctx.exl3_xrot_bytes || yoffset > ctx.exl3_accum_bytes) return miss;
    }
    ::shelf::bf16_t* b1_act = nullptr;
    uint32_t b1_act_stride = 0u;
    if ((producer == nullptr || group.k == 6656u) && deferred == nullptr && !is_plamo && !use_prefill &&
        rows <= 16u && count == 2u && group.p[0].splits == group.p[1].splits)
        b1_shared_out_swiglu_target(program, first, end, ctx, group, b1_act, b1_act_stride);
    uint32_t launch_count = 0u;
    hipError_t err = hipSuccess;
    if (group.three_bit_mask == (1u << count) - 1u) group.three_bit_mask = 0u;
    if (producer != nullptr && producer->kernel_id == KernelId::SWIGLU) {
        const auto* swiglu = producer;
        if (!is_plamo || rows != 1u || count != 1u || weight.cols != 10240u ||
            weight.rows != 2560u || swiglu->input_count != 2u || swiglu->output_count != 1u ||
            swiglu->output_slots[0] != binding.input_slots[0]) return miss;
        auto gate = resolve_host_value(program, ::shelf::runtime::ValueId{swiglu->input_slots[0]}, ctx);
        auto up = resolve_host_value(program, ::shelf::runtime::ValueId{swiglu->input_slots[1]}, ctx);
        if (!gate.ok()) return gate.status();
        if (!up.ok()) return up.status();
        if (gate.value().dtype != ValueDType::BF16 || up.value().dtype != ValueDType::BF16 ||
            gate.value().feature_count != group.k || up.value().feature_count != group.k ||
            rows_for(gate.value(), ctx) != 1u || rows_for(up.value(), ctx) != 1u) return miss;
        const uintptr_t out = reinterpret_cast<uintptr_t>(input.value().ptr);
        const auto safe = [&](const void* p) {
            const uintptr_t x = reinterpret_cast<uintptr_t>(p);
            return x == out || x + group.k * 2u <= out || out + group.k * 2u <= x;
        };
        if (!safe(gate.value().ptr) || !safe(up.value().ptr)) return miss;
        err = ::shelf::kernel::launch_plamo_exl3_swiglu_rotate(
            group, static_cast<const ::shelf::bf16_t*>(gate.value().ptr),
            static_cast<const ::shelf::bf16_t*>(up.value().ptr),
            static_cast<::shelf::bf16_t*>(input.value().ptr), swiglu->flags != 0u, stream);
        if (err != hipSuccess)
            return Status::hip_error("plamo swiglu rotate", hipGetErrorString(err), __FILE__, __LINE__);
    }
    if (producer != nullptr && producer->kernel_id == KernelId::RMS_NORM) {
        if (producer->output_count != 1u || producer->output_slots[0] != binding.input_slots[0]) return miss;
        if (is_plamo) {
            if (rows != 1u || group.k != 2560u ||
                producer->flags != static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::OFFSET_BF16)) return miss;
            PhysicalRmsNormLaunch norm{};
            auto resolved = resolve_rmsnorm_physical(program, *producer, ctx, norm);
            if (!resolved.ok()) return resolved.status();
            if (resolved.value() != PhysicalResolveStatus::Applicable || norm.rows != 1u ||
                norm.features != group.k || norm.group_size != group.k ||
                norm.weight_layout != ::shelf::kernel::RmsNormWeightLayout::PER_FEATURE ||
                norm.input_dtype != ::shelf::kernel::RmsNormDataType::BF16 ||
                norm.output_dtype != ::shelf::kernel::RmsNormDataType::BF16 ||
                (norm.input + group.k * 2u > norm.output && norm.output + group.k * 2u > norm.input))
                return miss;
            err = ::shelf::kernel::launch_plamo_exl3_norm_rotate(
                group, reinterpret_cast<const ::shelf::bf16_t*>(norm.input),
                reinterpret_cast<const ::shelf::bf16_t*>(norm.weight),
                reinterpret_cast<::shelf::bf16_t*>(norm.output), norm.eps, norm.weight_offset, stream);
            if (err != hipSuccess)
                return Status::hip_error("plamo norm rotate", hipGetErrorString(err), __FILE__, __LINE__);
        } else {
            if (group.k != 6656u || rows > 64u || use_prefill) return miss;
            PhysicalRmsNormLaunch norm{};
            auto resolved = resolve_rmsnorm_physical(program, *producer, ctx, norm);
            if (!resolved.ok()) return resolved.status();
            if (resolved.value() != PhysicalResolveStatus::Applicable ||
                norm.variant != PhysicalRmsNormVariant::Bf16PfOnePlus ||
                norm.rows != rows || norm.features != group.k || norm.group_size != group.k ||
                norm.weight == 0u || (norm.input_row_stride % 4u) != 0u ||
                (norm.output_row_stride % 4u) != 0u)
                return miss;
            const bool norm_exclusive = mxfp4_value_is_exclusive(
                program, producer->output_slots[0], first + count, program.dispatches.size());
            ::shelf::bf16_t* norm_out_ptr = norm_exclusive
                ? nullptr : reinterpret_cast<::shelf::bf16_t*>(norm.output);
            const uint32_t norm_out_stride = norm_exclusive ? 0u : norm.output_row_stride;
            const uintptr_t in_b = norm.input;
            const uintptr_t in_e = in_b + (static_cast<uint64_t>(rows - 1u) * norm.input_row_stride + group.k) * 2u;
            const uintptr_t no_b = norm_out_ptr ? norm.output : 0u;
            const uintptr_t no_e = norm_out_ptr ? (no_b + (static_cast<uint64_t>(rows - 1u) * norm_out_stride + group.k) * 2u) : 0u;
            if (norm_out_ptr && in_b < no_e && no_b < in_e) return miss;
            for (uint32_t j = 0u; j < count; ++j) {
                const uintptr_t ob = reinterpret_cast<uintptr_t>(group.p[j].out);
                const uintptr_t oe = ob + (static_cast<uint64_t>(rows - 1u) * group.p[j].out_stride + group.p[j].n) * 2u;
                if (norm_out_ptr && ob < no_e && no_b < oe) return miss;
            }
            ::shelf::kernel::Exl3MultiRotatePlane planes[4]{};
            for (uint32_t j = 0u; j < count; ++j) {
                planes[j].suh = group.p[j].suh;
                planes[j].codes = group.p[j].codes;
                planes[j].scales = group.p[j].scales;
            }
            err = ::shelf::kernel::launch_exl3_norm_rotate_quantize_multi(
                reinterpret_cast<const ::shelf::bf16_t*>(norm.input), norm.input_row_stride,
                nullptr, 0u, nullptr, 0u,
                reinterpret_cast<const ::shelf::bf16_t*>(norm.weight), norm.eps,
                planes, count, rows, group.k, group.k, group.scale_stride_bytes, stream,
                nullptr, 0u, norm_out_ptr, norm_out_stride, false);
            if (err != hipSuccess)
                return Status::hip_error("exl3 norm rotate multi decode", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    if (producer != nullptr && producer->kernel_id == KernelId::RESIDUAL_ADD) {
        if (is_plamo || first < 2u || use_prefill) return miss;
        if (group.k == 5120u && rows <= 16u) {
            auto fused = deferred ? try_launch_boundary_i9(program, first - 2u, end, ctx, stream, group, *deferred)
                                  : try_launch_boundary_i8(program, first - 2u, end, ctx, stream, group);
            if (!fused.ok()) return fused.status();
            if (fused.value().kind != OptimizedLaunchKind::Launched) return miss;
        } else if (group.k == 6656u && rows <= 64u && deferred == nullptr) {
            const auto& add = program.dispatches[first - 2u];
            const auto& norm_d = program.dispatches[first - 1u];
            if (add.kernel_id != KernelId::RESIDUAL_ADD || norm_d.kernel_id != KernelId::RMS_NORM ||
                add.input_count != 2u || add.output_count != 1u ||
                norm_d.input_count != 1u || norm_d.output_count != 1u ||
                add.output_slots[0] != norm_d.input_slots[0] ||
                norm_d.output_slots[0] != binding.input_slots[0])
                return miss;
            PhysicalElementwiseLaunch add_phys{};
            PhysicalRmsNormLaunch norm{};
            auto ra = resolve_elementwise_physical(program, add, ctx, add_phys);
            auto rn = resolve_rmsnorm_physical(program, norm_d, ctx, norm);
            if (!ra.ok()) return ra.status();
            if (!rn.ok()) return rn.status();
            if (ra.value() != PhysicalResolveStatus::Applicable ||
                rn.value() != PhysicalResolveStatus::Applicable ||
                add_phys.profile != ElementwiseProfile::ResidualBf16 ||
                add_phys.rows != rows || add_phys.features != group.k ||
                add_phys.out0 != norm.input ||
                (add_phys.in0_stride % 4u) != 0u || (add_phys.in1_stride % 4u) != 0u ||
                (add_phys.out0_stride % 4u) != 0u ||
                norm.variant != PhysicalRmsNormVariant::Bf16PfOnePlus ||
                norm.rows != rows || norm.features != group.k || norm.group_size != group.k ||
                norm.weight == 0u || (norm.output_row_stride % 4u) != 0u)
                return miss;
            const bool norm_exclusive = mxfp4_value_is_exclusive(
                program, norm_d.output_slots[0], first + count, program.dispatches.size());
            ::shelf::bf16_t* norm_out_ptr = norm_exclusive
                ? nullptr : reinterpret_cast<::shelf::bf16_t*>(norm.output);
            const uint32_t norm_out_stride = norm_exclusive ? 0u : norm.output_row_stride;
            const uintptr_t a_b = add_phys.in0;
            const uintptr_t a_e = a_b + (static_cast<uint64_t>(rows - 1u) * add_phys.in0_stride + group.k) * 2u;
            const uintptr_t b_b = add_phys.in1;
            const uintptr_t b_e = b_b + (static_cast<uint64_t>(rows - 1u) * add_phys.in1_stride + group.k) * 2u;
            const uintptr_t r_b = add_phys.out0;
            const uintptr_t r_e = r_b + (static_cast<uint64_t>(rows - 1u) * add_phys.out0_stride + group.k) * 2u;
            const uintptr_t no_b = norm_out_ptr ? norm.output : 0u;
            const uintptr_t no_e = norm_out_ptr ? (no_b + (static_cast<uint64_t>(rows - 1u) * norm_out_stride + group.k) * 2u) : 0u;
            auto ov = [](uintptr_t x0, uintptr_t x1, uintptr_t y0, uintptr_t y1) {
                return x0 != 0u && y0 != 0u && x0 < y1 && y0 < x1;
            };
            const bool r_safe_a = !ov(r_b, r_e, a_b, a_e) || (r_b == a_b && add_phys.out0_stride == add_phys.in0_stride);
            const bool r_safe_b = !ov(r_b, r_e, b_b, b_e) || (r_b == b_b && add_phys.out0_stride == add_phys.in1_stride);
            if (!r_safe_a || !r_safe_b ||
                ov(no_b, no_e, a_b, a_e) || ov(no_b, no_e, b_b, b_e) || ov(no_b, no_e, r_b, r_e))
                return miss;
            for (uint32_t j = 0u; j < count; ++j) {
                const uintptr_t ob = reinterpret_cast<uintptr_t>(group.p[j].out);
                const uintptr_t oe = ob + (static_cast<uint64_t>(rows - 1u) * group.p[j].out_stride + group.p[j].n) * 2u;
                if (ov(ob, oe, r_b, r_e) || ov(ob, oe, no_b, no_e))
                    return miss;
            }
            ::shelf::kernel::Exl3MultiRotatePlane planes[4]{};
            for (uint32_t j = 0u; j < count; ++j) {
                planes[j].suh = group.p[j].suh;
                planes[j].codes = group.p[j].codes;
                planes[j].scales = group.p[j].scales;
            }
            err = ::shelf::kernel::launch_exl3_norm_rotate_quantize_multi(
                reinterpret_cast<const ::shelf::bf16_t*>(add_phys.in0), add_phys.in0_stride,
                reinterpret_cast<const ::shelf::bf16_t*>(add_phys.in1), add_phys.in1_stride,
                reinterpret_cast<::shelf::bf16_t*>(add_phys.out0), add_phys.out0_stride,
                reinterpret_cast<const ::shelf::bf16_t*>(norm.weight), norm.eps,
                planes, count, rows, group.k, group.k, group.scale_stride_bytes, stream,
                nullptr, 0u, norm_out_ptr, norm_out_stride, false);
            if (err != hipSuccess)
                return Status::hip_error("exl3 res norm rotate multi decode", hipGetErrorString(err), __FILE__, __LINE__);
        } else {
            return miss;
        }
    }
    if (use_prefill) {
        ::shelf::kernel::PlamoExl3PrefillGroup prefill{};
        prefill.projection = group;
        prefill.cached = weight.payload.exl3.ka == 5u;
        prefill.rowscaled = rows >= 256u;
        prefill.flag_share = kExl3Int8FlagShare;
        for (uint32_t j = 0u; j < count; ++j) {
            prefill.rowscale[j] = group.p[j].yprime;
            prefill.row_flags[j] = reinterpret_cast<int32_t*>(group.p[j].yprime + rows);
        }
        if (prefill.cached) {
            if (ctx.exl3_dense == nullptr) return miss;
            uint64_t offset = 0u;
            for (uint32_t j = 0u; j < count; ++j) {
                offset = align(offset);
                prefill.packed[j] = static_cast<int8_t*>(ctx.exl3_dense) + offset;
                offset += static_cast<uint64_t>(group.p[j].n) * group.k;
            }
            if (offset > ctx.exl3_dense_bytes) return miss;
        }
        auto stage = [&](uint32_t id, auto launch) {
            const uint32_t timing = semantic_timing_enabled() ? semantic_timing_start(stream) : 0xffffffffu;
            const hipError_t result = launch();
            if (semantic_timing_enabled()) semantic_timing_finish(
                stream, timing, id, static_cast<uint32_t>(SemPath::Optimized), 0);
            return result;
        };
        err = stage(0xffff0010u, [&] {
            return ::shelf::kernel::launch_plamo_exl3_projection_rotate(group, stream);
        });
        launch_count = 1u;
        if (err == hipSuccess && prefill.rowscaled) {
            err = stage(0xffff0001u, [&] {
                return ::shelf::kernel::launch_plamo_exl3_prefill_rowscale(prefill, stream);
            });
            launch_count += 2u;
        }
        if (err == hipSuccess && prefill.cached) {
            err = stage(0xffff0011u, [&] {
                return ::shelf::kernel::launch_plamo_exl3_prefill_recon(prefill, weight.payload.exl3.ka, stream);
            });
            ++launch_count;
        }
        if (err == hipSuccess) {
            err = stage(0xffff0012u, [&] {
                return ::shelf::kernel::launch_plamo_exl3_prefill_gemm(prefill, weight.payload.exl3.ka, stream);
            });
            ++launch_count;
        }
    } else {
        err = ::shelf::kernel::launch_plamo_exl3_projection(group, weight.payload.exl3.ka, stream, &launch_count,
                                                            is_plamo, producer != nullptr,
                                                            b1_act, b1_act_stride,
                                                            is_plamo ? nullptr : &proj_rates);
        if (producer != nullptr) ++launch_count;
    }
    if (err != hipSuccess)
        return Status::hip_error(is_plamo ? "plamo exl3 projection" : "exl3 grouped projection",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    record_physical_launch(launch_count);
    const uint32_t consumed = count + (b1_act != nullptr ? 1u : 0u);
    for (uint32_t j = 0u; j < consumed; ++j) record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, consumed};
}

Result<KernelMode> read_kernel_mode() {
    const char* e = std::getenv("SHELF_QWEN35_KERNEL_MODE");
    if (e == nullptr || e[0] == '\0')
        return KernelMode::Auto;
    if (std::strcmp(e, "auto") == 0)
        return KernelMode::Auto;
    if (std::strcmp(e, "correctness") == 0)
        return KernelMode::Correctness;
    return Status::invalid_argument("invalid SHELF_QWEN35_KERNEL_MODE", __FILE__, __LINE__);
}

Result<OptimizedLaunchResult> try_launch_boundary_i1(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t);

Result<OptimizedLaunchResult> try_fixedcost_lucebox(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t);

Result<OptimizedLaunchResult> try_fixedcost_lucebox_qk(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t);

Result<OptimizedLaunchResult> try_launch_attn_q(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t);

Result<OptimizedLaunchResult> try_launch_attn_kv(
    const ::shelf::runtime::Program&, size_t, size_t, HostExecutionContext&, hipStream_t);

Result<OptimizedLaunchResult> try_launch_fp8_swiglu_quantize(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace || ctx.layer_override_count ||
        i + 2u >= end || ctx.workspace == nullptr || ctx.weights == nullptr) return miss;
    const auto& swiglu = program.dispatches[i];
    if (swiglu.prematched_fusion_validated &&
        swiglu.prematched_fusion != ::shelf::runtime::DispatchFusionKind::SWIGLU_FP8_QUANT)
        return miss;
    const auto& quant = program.dispatches[i + 1u];
    const auto& linear = program.dispatches[i + 2u];
    if (swiglu.kernel_id != KernelId::SWIGLU ||
        quant.kernel_id != KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED ||
        linear.kernel_id != KernelId::LINEAR_FP8_FINEGRAINED) return miss;
    if (swiglu.input_count != 2u || swiglu.output_count != 1u ||
        quant.input_count != 1u || linear.input_count != 0u ||
        linear.output_count != 1u ||
        swiglu.output_slots[0] != quant.input_slots[0] ||
        quant.workspace_slot == ::shelf::runtime::kNoWorkspace ||
        quant.workspace_slot != linear.workspace_slot) return miss;
    if (linear.weight_index >= ctx.weight_count) return miss;
    const auto& w = ctx.weights[linear.weight_index];
    if (w.format != ::shelf::quantization::WeightFormat::Fp8Block128) return miss;
    const auto* out_binding =
        program.find_value(::shelf::runtime::ValueId{swiglu.output_slots[0]});
    if (out_binding == nullptr ||
        (out_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
         out_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
        return miss;
    if (!swiglu.prematched_fusion_validated) {
        for (size_t j = i + 2u; j < program.dispatches.size(); ++j)
            for (uint32_t k = 0; k < program.dispatches[j].input_count; ++k)
                if (program.dispatches[j].input_slots[k] == swiglu.output_slots[0]) return miss;
    }
    PhysicalElementwiseLaunch elem{};
    auto resolved_elem = resolve_elementwise_physical(program, swiglu, ctx, elem);
    if (!resolved_elem.ok()) return resolved_elem.status();
    if (resolved_elem.value() != PhysicalResolveStatus::Applicable ||
        elem.profile != ElementwiseProfile::SwigluBf16 ||
        elem.rows == 0u || elem.features == 0u || !elem.in0 || !elem.in1 ||
        elem.in0_stride < elem.features || elem.in1_stride < elem.features)
        return miss;
    PhysicalActivationQuantizeLaunch q{};
    auto resolved_quant = resolve_activation_quantize_physical(program, quant, ctx, q);
    if (!resolved_quant.ok()) return resolved_quant.status();
    if (resolved_quant.value() != PhysicalResolveStatus::Applicable ||
        q.k != elem.features || q.rows != elem.rows || q.k_padded < q.k ||
        w.cols != q.k || w.k_padded != q.k_padded ||
        q.code_row_stride == 0u || q.scale_row_stride == 0u ||
        q.codes == 0u || q.scales == 0u) return miss;
    ::shelf::execution::Fp8SwigluArgs args{};
    args.gate = reinterpret_cast<const ::shelf::bf16_t*>(elem.in0);
    args.up = reinterpret_cast<const ::shelf::bf16_t*>(elem.in1);
    args.codes = reinterpret_cast<uint8_t*>(q.codes);
    args.scales = reinterpret_cast<float*>(q.scales);
    args.rows = elem.rows;
    args.k = q.k;
    args.k_padded = q.k_padded;
    args.gate_stride = elem.in0_stride;
    args.up_stride = elem.in1_stride;
    args.code_stride = q.code_row_stride;
    args.scale_stride = q.scale_row_stride;
    args.bf16_intermediate = elem.aux != 0u;
    const hipError_t herr = ::shelf::execution::launch_fp8_swiglu_quantize(args, stream);
    if (herr != hipSuccess)
        return Status::hip_error("fp8 swiglu quantize launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
}

Result<OptimizedLaunchResult> try_launch_fp8_norm_quantize(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace || ctx.layer_override_count ||
        i + 2u >= end || ctx.workspace == nullptr || ctx.weights == nullptr) return miss;
    const auto& norm = program.dispatches[i];
    if (norm.prematched_fusion_validated &&
        norm.prematched_fusion != ::shelf::runtime::DispatchFusionKind::RMS_NORM_FP8_QUANT)
        return miss;
    const auto& quant = program.dispatches[i + 1u];
    const auto& linear = program.dispatches[i + 2u];
    if (norm.kernel_id != KernelId::RMS_NORM ||
        quant.kernel_id != KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED ||
        linear.kernel_id != KernelId::LINEAR_FP8_FINEGRAINED) return miss;
    if (norm.input_count != 1u || norm.output_count != 1u ||
        quant.input_count != 1u || linear.input_count != 0u ||
        linear.output_count != 1u ||
        norm.output_slots[0] != quant.input_slots[0] ||
        quant.workspace_slot == ::shelf::runtime::kNoWorkspace ||
        quant.workspace_slot != linear.workspace_slot) return miss;
    if (linear.weight_index >= ctx.weight_count) return miss;
    const auto& w = ctx.weights[linear.weight_index];
    if (w.format != ::shelf::quantization::WeightFormat::Fp8Block128 || w.cols != 5120u || w.k_padded != 5120u) return miss;
    const auto* norm_binding =
        program.find_value(::shelf::runtime::ValueId{norm.output_slots[0]});
    if (norm_binding == nullptr ||
        (norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
         norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
        return miss;
    if (!norm.prematched_fusion_validated) {
        for (size_t j = i + 2u; j < program.dispatches.size(); ++j)
            for (uint32_t k = 0; k < program.dispatches[j].input_count; ++k)
                if (program.dispatches[j].input_slots[k] == norm.output_slots[0]) return miss;
    }
    PhysicalRmsNormLaunch n{};
    auto resolved_norm = resolve_rmsnorm_physical(program, norm, ctx, n);
    if (!resolved_norm.ok()) return resolved_norm.status();
    if (resolved_norm.value() != PhysicalResolveStatus::Applicable ||
        n.variant != PhysicalRmsNormVariant::Bf16PfOnePlus ||
        n.features != 5120u || n.group_size != 5120u || n.rows == 0u || !n.weight)
        return miss;
    PhysicalActivationQuantizeLaunch q{};
    auto resolved_quant = resolve_activation_quantize_physical(program, quant, ctx, q);
    if (!resolved_quant.ok()) return resolved_quant.status();
    if (resolved_quant.value() != PhysicalResolveStatus::Applicable ||
        q.k != 5120u || q.k_padded != 5120u || q.rows != n.rows ||
        q.code_row_stride == 0u || q.scale_row_stride == 0u ||
        q.codes == 0u || q.scales == 0u) return miss;
    auto input = resolve_host_value(program, ::shelf::runtime::ValueId{norm.input_slots[0]}, ctx);
    if (!input.ok()) return input.status();
    if (input.value().dtype != ValueDType::BF16 ||
        input.value().feature_count != 5120u || input.value().ptr == nullptr)
        return miss;
    ::shelf::execution::Fp8NormArgs args{};
    args.input = static_cast<const ::shelf::bf16_t*>(input.value().ptr);
    args.weight = reinterpret_cast<const ::shelf::bf16_t*>(n.weight);
    args.codes = reinterpret_cast<uint8_t*>(q.codes);
    args.scales = reinterpret_cast<float*>(q.scales);
    args.rows = q.rows;
    args.k = q.k;
    args.k_padded = q.k_padded;
    args.input_stride = input.value().row_stride;
    args.code_stride = q.code_row_stride;
    args.scale_stride = q.scale_row_stride;
    args.eps = n.eps;
    const hipError_t herr = ::shelf::execution::launch_fp8_norm_quantize(args, stream);
    if (herr != hipSuccess)
        return Status::hip_error("fp8 norm quantize launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
}

Result<OptimizedLaunchResult> try_launch_fp8_residual_norm_quantize(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace || ctx.layer_override_count ||
        i + 3u >= end || ctx.workspace == nullptr || ctx.weights == nullptr) return miss;
    const auto& add = program.dispatches[i];
    if (add.prematched_fusion_validated &&
        add.prematched_fusion != ::shelf::runtime::DispatchFusionKind::RESIDUAL_RMS_NORM_FP8_QUANT)
        return miss;
    const auto& norm = program.dispatches[i + 1u];
    const auto& quant = program.dispatches[i + 2u];
    const auto& linear = program.dispatches[i + 3u];
    if (add.kernel_id != KernelId::RESIDUAL_ADD || norm.kernel_id != KernelId::RMS_NORM ||
        quant.kernel_id != KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED ||
        linear.kernel_id != KernelId::LINEAR_FP8_FINEGRAINED) return miss;
    if (add.input_count != 2u || add.output_count != 1u ||
        norm.input_count != 1u || norm.output_count != 1u ||
        quant.input_count != 1u || linear.input_count != 0u ||
        linear.output_count != 1u ||
        add.output_slots[0] != norm.input_slots[0] ||
        norm.output_slots[0] != quant.input_slots[0] ||
        quant.workspace_slot == ::shelf::runtime::kNoWorkspace ||
        quant.workspace_slot != linear.workspace_slot) return miss;
    if (linear.weight_index >= ctx.weight_count) return miss;
    const auto& w = ctx.weights[linear.weight_index];
    if (w.format != ::shelf::quantization::WeightFormat::Fp8Block128 || w.cols != 5120u || w.k_padded != 5120u) return miss;
    if (!add.prematched_fusion_validated) {
        const auto* norm_binding =
            program.find_value(::shelf::runtime::ValueId{norm.output_slots[0]});
        if (norm_binding == nullptr ||
            (norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
             norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
            return miss;
        for (size_t j = i + 3u; j < program.dispatches.size(); ++j)
            for (uint32_t k = 0; k < program.dispatches[j].input_count; ++k)
                if (program.dispatches[j].input_slots[k] == norm.output_slots[0]) return miss;
    }
    PhysicalRmsNormLaunch n{};
    auto resolved_norm = resolve_rmsnorm_physical(program, norm, ctx, n);
    if (!resolved_norm.ok()) return resolved_norm.status();
    if (resolved_norm.value() != PhysicalResolveStatus::Applicable ||
        n.variant != PhysicalRmsNormVariant::Bf16PfOnePlus ||
        n.features != 5120u || n.group_size != 5120u || n.rows == 0u || !n.weight)
        return miss;
    PhysicalActivationQuantizeLaunch q{};
    auto resolved_quant = resolve_activation_quantize_physical(program, quant, ctx, q);
    if (!resolved_quant.ok()) return resolved_quant.status();
    if (resolved_quant.value() != PhysicalResolveStatus::Applicable ||
        q.k != 5120u || q.k_padded != 5120u || q.rows != n.rows ||
        q.code_row_stride == 0u || q.scale_row_stride == 0u ||
        q.codes == 0u || q.scales == 0u) return miss;
    auto a = resolve_host_value(program, ::shelf::runtime::ValueId{add.input_slots[0]}, ctx);
    auto b = resolve_host_value(program, ::shelf::runtime::ValueId{add.input_slots[1]}, ctx);
    auto r = resolve_host_value(program, ::shelf::runtime::ValueId{add.output_slots[0]}, ctx);
    if (!a.ok()) return a.status();
    if (!b.ok()) return b.status();
    if (!r.ok()) return r.status();
    if (a.value().dtype != ValueDType::BF16 || b.value().dtype != ValueDType::BF16 ||
        r.value().dtype != ValueDType::BF16 ||
        a.value().feature_count != 5120u || b.value().feature_count != 5120u ||
        r.value().feature_count != 5120u || a.value().ptr == nullptr ||
        b.value().ptr == nullptr || r.value().ptr == nullptr ||
        rows_for(r.value(), ctx) != q.rows) return miss;
    ::shelf::execution::Fp8ResidualNormArgs args{};
    args.a = static_cast<const ::shelf::bf16_t*>(a.value().ptr);
    args.b = static_cast<const ::shelf::bf16_t*>(b.value().ptr);
    args.residual = static_cast<::shelf::bf16_t*>(r.value().ptr);
    args.weight = reinterpret_cast<const ::shelf::bf16_t*>(n.weight);
    args.codes = reinterpret_cast<uint8_t*>(q.codes);
    args.scales = reinterpret_cast<float*>(q.scales);
    args.rows = q.rows;
    args.k = q.k;
    args.k_padded = q.k_padded;
    args.a_stride = a.value().row_stride;
    args.b_stride = b.value().row_stride;
    args.residual_stride = r.value().row_stride;
    args.code_stride = q.code_row_stride;
    args.scale_stride = q.scale_row_stride;
    args.eps = n.eps;
    const hipError_t herr =
        ::shelf::execution::launch_fp8_residual_norm_quantize(args, stream);
    if (herr != hipSuccess)
        return Status::hip_error("fp8 residual norm quantize launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
}

constexpr bool mxfp4_producer_enabled() { return true; }

bool mxfp4_quant_consumer_matches(const ::shelf::runtime::Program& program, size_t qi,
                                  size_t li, const HostExecutionContext& ctx,
                                  PhysicalActivationQuantizeLaunch& q) {
    const auto& quant = program.dispatches[qi];
    const auto& linear = program.dispatches[li];
    if (quant.kernel_id != KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF ||
        linear.kernel_id != KernelId::LINEAR_MXFP4_W4A8)
        return false;
    if (quant.input_count != 1u || quant.workspace_slot == ::shelf::runtime::kNoWorkspace ||
        quant.workspace_slot != linear.workspace_slot || linear.input_count != 0u ||
        linear.output_count != 1u)
        return false;
    if (linear.weight_index >= ctx.weight_count) return false;
    const auto& w = ctx.weights[linear.weight_index];
    if (w.format != ::shelf::quantization::WeightFormat::Mxfp4G32)
        return false;
    auto resolved = resolve_activation_quantize_physical(program, quant, ctx, q);
    if (!resolved.ok() || resolved.value() != PhysicalResolveStatus::Applicable)
        return false;
    if (q.row_index != 0u || q.codes == 0u || q.scales == 0u || q.rows == 0u ||
        q.k == 0u || q.k_padded < q.k || q.code_row_stride < q.k_padded ||
        q.scale_row_stride == 0u)
        return false;
    {
        const uint32_t groups = (q.k_padded + 127u) / 128u;
        if (q.scale_row_stride < groups * static_cast<uint32_t>(sizeof(float)))
            return false;
    }
    return w.cols == q.k && w.k_padded == q.k_padded;
}

bool mxfp4_value_is_exclusive(const ::shelf::runtime::Program& program, uint32_t slot, size_t from,
                              size_t until) {
    for (size_t j = from; j < until; ++j)
        for (uint32_t n = 0; n < program.dispatches[j].input_count; ++n)
            if (program.dispatches[j].input_slots[n] == slot) return false;
    return true;
}

Result<OptimizedLaunchResult> try_launch_mxfp4_swiglu_quantize(
    const ::shelf::runtime::Program& program, size_t i, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (!mxfp4_producer_enabled() || ctx.value_trace || ctx.layer_override_count ||
        i + 2u >= end || ctx.workspace == nullptr || ctx.weights == nullptr) return miss;
    const auto& swiglu = program.dispatches[i];
    if (swiglu.prematched_fusion_validated &&
        swiglu.prematched_fusion != ::shelf::runtime::DispatchFusionKind::SWIGLU_MXFP4_QUANT)
        return miss;
    const auto& quant = program.dispatches[i + 1u];
    if (swiglu.kernel_id != KernelId::SWIGLU || swiglu.input_count != 2u ||
        swiglu.output_count != 1u)
        return miss;
    PhysicalActivationQuantizeLaunch q{};
    if (!mxfp4_quant_consumer_matches(program, i + 1u, i + 2u, ctx, q)) return miss;
    if (swiglu.output_slots[0] != quant.input_slots[0]) return miss;
    if (!swiglu.prematched_fusion_validated &&
        !mxfp4_value_is_exclusive(program, swiglu.output_slots[0], i + 2u,
                                  program.dispatches.size()))
        return miss;
    PhysicalElementwiseLaunch elem{};
    auto resolved = resolve_elementwise_physical(program, swiglu, ctx, elem);
    if (!resolved.ok()) return resolved.status();
    if (resolved.value() != PhysicalResolveStatus::Applicable ||
        elem.profile != ElementwiseProfile::SwigluBf16 || elem.rows != q.rows ||
        elem.features != q.k || !elem.in0 || !elem.in1 ||
        elem.in0_stride < elem.features || elem.in1_stride < elem.features)
        return miss;
    ::shelf::execution::Mxfp4SwigluArgs args{};
    args.gate = reinterpret_cast<const ::shelf::bf16_t*>(elem.in0);
    args.up = reinterpret_cast<const ::shelf::bf16_t*>(elem.in1);
    args.codes = reinterpret_cast<uint8_t*>(q.codes);
    args.scales = reinterpret_cast<float*>(q.scales);
    args.rows = q.rows;
    args.k = q.k;
    args.k_padded = q.k_padded;
    args.gate_stride = elem.in0_stride;
    args.up_stride = elem.in1_stride;
    args.code_stride = q.code_row_stride;
    args.scale_stride = q.scale_row_stride;
    args.bf16_intermediate = elem.aux != 0u;
    const hipError_t herr = ::shelf::execution::launch_mxfp4_swiglu_quantize(args, stream);
    if (herr != hipSuccess)
        return Status::hip_error("mxfp4 swiglu quantize launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
}

Result<OptimizedLaunchResult> try_launch_mxfp4_norm_quantize(
    const ::shelf::runtime::Program& program, size_t i, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (!mxfp4_producer_enabled() || ctx.value_trace || ctx.layer_override_count ||
        i + 2u >= end || ctx.workspace == nullptr || ctx.weights == nullptr) return miss;
    const auto& norm = program.dispatches[i];
    if (norm.prematched_fusion_validated &&
        norm.prematched_fusion != ::shelf::runtime::DispatchFusionKind::RMS_NORM_MXFP4_QUANT)
        return miss;
    const auto& quant = program.dispatches[i + 1u];
    if (norm.kernel_id != KernelId::RMS_NORM || norm.input_count != 1u ||
        norm.output_count != 1u)
        return miss;
    PhysicalActivationQuantizeLaunch q{};
    if (!mxfp4_quant_consumer_matches(program, i + 1u, i + 2u, ctx, q)) return miss;
    if (norm.output_slots[0] != quant.input_slots[0]) return miss;
    if (!norm.prematched_fusion_validated) {
        const auto* binding = program.find_value(::shelf::runtime::ValueId{norm.output_slots[0]});
        if (binding == nullptr ||
            (binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
             binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
            return miss;
        if (!mxfp4_value_is_exclusive(program, norm.output_slots[0], i + 2u,
                                      program.dispatches.size()))
            return miss;
    }
    PhysicalRmsNormLaunch n{};
    auto resolved_norm = resolve_rmsnorm_physical(program, norm, ctx, n);
    if (!resolved_norm.ok()) return resolved_norm.status();
    if (resolved_norm.value() != PhysicalResolveStatus::Applicable ||
        n.variant != PhysicalRmsNormVariant::Bf16PfOnePlus || n.rows != q.rows ||
        n.features != q.k || n.group_size != q.k || !n.weight)
        return miss;
    auto input = resolve_host_value(program, ::shelf::runtime::ValueId{norm.input_slots[0]}, ctx);
    if (!input.ok()) return input.status();
    if (input.value().dtype != ValueDType::BF16 || input.value().feature_count != q.k ||
        input.value().row_stride < q.k || input.value().ptr == nullptr)
        return miss;
    ::shelf::execution::Mxfp4NormArgs args{};
    args.input = static_cast<const ::shelf::bf16_t*>(input.value().ptr);
    args.weight = reinterpret_cast<const ::shelf::bf16_t*>(n.weight);
    args.codes = reinterpret_cast<uint8_t*>(q.codes);
    args.scales = reinterpret_cast<float*>(q.scales);
    args.rows = q.rows;
    args.k = q.k;
    args.k_padded = q.k_padded;
    args.input_stride = input.value().row_stride;
    args.code_stride = q.code_row_stride;
    args.scale_stride = q.scale_row_stride;
    args.eps = n.eps;
    const hipError_t herr = ::shelf::execution::launch_mxfp4_norm_quantize(args, stream);
    if (herr != hipSuccess)
        return Status::hip_error("mxfp4 norm quantize launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
}

Result<OptimizedLaunchResult> try_launch_mxfp4_residual_norm_quantize(
    const ::shelf::runtime::Program& program, size_t i, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (!mxfp4_producer_enabled() || ctx.value_trace || ctx.layer_override_count ||
        i + 3u >= end || ctx.workspace == nullptr || ctx.weights == nullptr) return miss;
    const auto& add = program.dispatches[i];
    if (add.prematched_fusion_validated &&
        add.prematched_fusion != ::shelf::runtime::DispatchFusionKind::RESIDUAL_RMS_NORM_MXFP4_QUANT)
        return miss;
    const auto& norm = program.dispatches[i + 1u];
    const auto& quant = program.dispatches[i + 2u];
    if (add.kernel_id != KernelId::RESIDUAL_ADD || add.input_count != 2u ||
        add.output_count != 1u || norm.kernel_id != KernelId::RMS_NORM ||
        norm.input_count != 1u || norm.output_count != 1u)
        return miss;
    PhysicalActivationQuantizeLaunch q{};
    if (!mxfp4_quant_consumer_matches(program, i + 2u, i + 3u, ctx, q)) return miss;
    if (add.output_slots[0] != norm.input_slots[0] ||
        norm.output_slots[0] != quant.input_slots[0])
        return miss;
    if (!add.prematched_fusion_validated) {
        const auto* binding = program.find_value(::shelf::runtime::ValueId{norm.output_slots[0]});
        if (binding == nullptr ||
            (binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
             binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
            return miss;
        if (!mxfp4_value_is_exclusive(program, norm.output_slots[0], i + 3u,
                                      program.dispatches.size()))
            return miss;
    }
    PhysicalRmsNormLaunch n{};
    auto resolved_norm = resolve_rmsnorm_physical(program, norm, ctx, n);
    if (!resolved_norm.ok()) return resolved_norm.status();
    if (resolved_norm.value() != PhysicalResolveStatus::Applicable ||
        n.variant != PhysicalRmsNormVariant::Bf16PfOnePlus || n.rows != q.rows ||
        n.features != q.k || n.group_size != q.k || !n.weight)
        return miss;
    auto a = resolve_host_value(program, ::shelf::runtime::ValueId{add.input_slots[0]}, ctx);
    auto b = resolve_host_value(program, ::shelf::runtime::ValueId{add.input_slots[1]}, ctx);
    auto r = resolve_host_value(program, ::shelf::runtime::ValueId{add.output_slots[0]}, ctx);
    if (!a.ok()) return a.status();
    if (!b.ok()) return b.status();
    if (!r.ok()) return r.status();
    if (a.value().dtype != ValueDType::BF16 || b.value().dtype != ValueDType::BF16 ||
        r.value().dtype != ValueDType::BF16 || a.value().feature_count != q.k ||
        b.value().feature_count != q.k || r.value().feature_count != q.k ||
        a.value().row_stride < q.k || b.value().row_stride < q.k ||
        r.value().row_stride < q.k ||
        a.value().ptr == nullptr || b.value().ptr == nullptr || r.value().ptr == nullptr ||
        rows_for(r.value(), ctx) != q.rows)
        return miss;
    ::shelf::execution::Mxfp4ResidualNormArgs args{};
    args.a = static_cast<const ::shelf::bf16_t*>(a.value().ptr);
    args.b = static_cast<const ::shelf::bf16_t*>(b.value().ptr);
    args.residual = static_cast<::shelf::bf16_t*>(r.value().ptr);
    args.weight = reinterpret_cast<const ::shelf::bf16_t*>(n.weight);
    args.codes = reinterpret_cast<uint8_t*>(q.codes);
    args.scales = reinterpret_cast<float*>(q.scales);
    args.rows = q.rows;
    args.k = q.k;
    args.k_padded = q.k_padded;
    args.a_stride = a.value().row_stride;
    args.b_stride = b.value().row_stride;
    args.residual_stride = r.value().row_stride;
    args.code_stride = q.code_row_stride;
    args.scale_stride = q.scale_row_stride;
    args.eps = n.eps;
    const hipError_t herr =
        ::shelf::execution::launch_mxfp4_residual_norm_quantize(args, stream);
    if (herr != hipSuccess)
        return Status::hip_error("mxfp4 residual norm quantize launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
}

Result<OptimizedLaunchResult> try_launch_mxfp4_gdn_gated_quantize(
    const ::shelf::runtime::Program& program, size_t i, size_t end, HostExecutionContext& ctx,
    hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (!mxfp4_producer_enabled() || ctx.value_trace || ctx.layer_override_count ||
        i + 4u >= end || ctx.workspace == nullptr || ctx.weights == nullptr) return miss;
    const auto& norm = program.dispatches[i];
    const auto& silu = program.dispatches[i + 1u];
    const auto& mul = program.dispatches[i + 2u];
    const auto& quant = program.dispatches[i + 3u];
    if (norm.kernel_id != KernelId::RMS_NORM || silu.kernel_id != KernelId::SILU ||
        mul.kernel_id != KernelId::MUL || norm.output_count != 1u ||
        silu.output_count != 1u || mul.input_count != 2u || mul.output_count != 1u)
        return miss;
    PhysicalActivationQuantizeLaunch q{};
    if (!mxfp4_quant_consumer_matches(program, i + 3u, i + 4u, ctx, q)) return miss;
    if (norm.output_slots[0] != mul.input_slots[0] ||
        silu.output_slots[0] != mul.input_slots[1] ||
        mul.output_slots[0] != quant.input_slots[0]) {
        return miss;
    }
    if (!mxfp4_value_is_exclusive(program, norm.output_slots[0], i + 4u,
                                  program.dispatches.size()) ||
        !mxfp4_value_is_exclusive(program, silu.output_slots[0], i + 4u,
                                  program.dispatches.size()) ||
        !mxfp4_value_is_exclusive(program, mul.output_slots[0], i + 4u,
                                  program.dispatches.size()))
        return miss;
    PhysicalRmsNormLaunch n{};
    auto resolved_norm = resolve_rmsnorm_physical(program, norm, ctx, n);
    if (!resolved_norm.ok()) return resolved_norm.status();
    if (resolved_norm.value() != PhysicalResolveStatus::Applicable ||
        n.variant != PhysicalRmsNormVariant::F32PgDirect || n.rows != q.rows ||
        n.features != q.k || n.group_size != 128u || !n.weight) {
        return miss;
    }
    PhysicalElementwiseLaunch z{};
    auto resolved_silu = resolve_elementwise_physical(program, silu, ctx, z);
    if (!resolved_silu.ok()) return resolved_silu.status();
    if (resolved_silu.value() != PhysicalResolveStatus::Applicable ||
        z.profile != ElementwiseProfile::SiluBf16ToF32 || z.rows != q.rows ||
        z.features != q.k)
        return miss;
    PhysicalElementwiseLaunch m{};
    auto resolved_mul = resolve_elementwise_physical(program, mul, ctx, m);
    if (!resolved_mul.ok()) return resolved_mul.status();
    if (resolved_mul.value() != PhysicalResolveStatus::Applicable ||
        m.profile != ElementwiseProfile::MulF32F32ToBf16 || m.rows != q.rows ||
        m.features != q.k || z.in0_stride < q.k)
        return miss;
    auto rec = resolve_host_value(program, ::shelf::runtime::ValueId{norm.input_slots[0]}, ctx);
    if (!rec.ok()) return rec.status();
    if (rec.value().dtype != ValueDType::F32 || rec.value().feature_count != q.k ||
        rec.value().row_stride < q.k || rec.value().ptr == nullptr)
        return miss;
    ::shelf::execution::Mxfp4GdnGatedArgs args{};
    args.rec = static_cast<const float*>(rec.value().ptr);
    args.z = reinterpret_cast<const ::shelf::bf16_t*>(z.in0);
    args.weight = reinterpret_cast<const ::shelf::bf16_t*>(n.weight);
    args.codes = reinterpret_cast<uint8_t*>(q.codes);
    args.scales = reinterpret_cast<float*>(q.scales);
    args.rows = q.rows;
    args.features = q.k;
    args.group_size = n.group_size;
    args.rec_stride = rec.value().row_stride;
    args.z_stride = z.in0_stride;
    args.code_stride = q.code_row_stride;
    args.scale_stride = q.scale_row_stride;
    args.eps = n.eps;
    const hipError_t herr =
        ::shelf::execution::launch_mxfp4_gdn_gated_quantize(args, stream);
    if (herr != hipSuccess)
        return Status::hip_error("mxfp4 gdn gated quantize launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 4u};
}

Result<OptimizedLaunchResult> try_launch_fp8_final_gather(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace || ctx.layer_override_count ||
        ctx.num_prefill_requests || ctx.num_requests > 1u || ctx.batch_context == nullptr ||
        ctx.actual_rows == 0u || ctx.actual_outputs == 0u || ctx.actual_outputs > 16u ||
        i + 3u >= end || ctx.workspace == nullptr || ctx.weights == nullptr) return miss;
    const auto& gather = program.dispatches[i];
    const auto& norm = program.dispatches[i + 1u];
    const auto& quant = program.dispatches[i + 2u];
    const auto& linear = program.dispatches[i + 3u];
    if (gather.kernel_id != KernelId::OUTPUT_GATHER || norm.kernel_id != KernelId::RMS_NORM ||
        quant.kernel_id != KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED ||
        linear.kernel_id != KernelId::LINEAR_FP8_FINEGRAINED) return miss;
    if (gather.input_count != 1u || gather.output_count != 1u ||
        norm.input_count != 1u || norm.output_count != 1u ||
        quant.input_count != 1u || linear.input_count != 0u ||
        linear.output_count != 1u ||
        gather.output_slots[0] != norm.input_slots[0] ||
        norm.output_slots[0] != quant.input_slots[0] ||
        quant.workspace_slot == ::shelf::runtime::kNoWorkspace ||
        quant.workspace_slot != linear.workspace_slot) return miss;
    if (linear.weight_index >= ctx.weight_count) return miss;
    const auto& w = ctx.weights[linear.weight_index];
    if (w.format != ::shelf::quantization::WeightFormat::Fp8Block128 || w.cols != 5120u || w.k_padded != 5120u) return miss;
    const auto* gathered_binding =
        program.find_value(::shelf::runtime::ValueId{gather.output_slots[0]});
    const auto* norm_binding =
        program.find_value(::shelf::runtime::ValueId{norm.output_slots[0]});
    if (gathered_binding == nullptr || norm_binding == nullptr ||
        (gathered_binding->storage != ::shelf::runtime::ValueStorage::EXTERNAL_OUTPUT &&
         gathered_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
         gathered_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW) ||
        (norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
         norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
        return miss;
    for (size_t j = i + 3u; j < program.dispatches.size(); ++j)
        for (uint32_t k = 0; k < program.dispatches[j].input_count; ++k)
            if (program.dispatches[j].input_slots[k] == norm.output_slots[0]) return miss;
    PhysicalRmsNormLaunch n{};
    auto resolved_norm = resolve_rmsnorm_physical(program, norm, ctx, n);
    if (!resolved_norm.ok()) return resolved_norm.status();
    if (resolved_norm.value() != PhysicalResolveStatus::Applicable ||
        n.variant != PhysicalRmsNormVariant::Bf16PfOnePlus ||
        n.features != 5120u || n.group_size != 5120u || !n.weight) return miss;
    PhysicalActivationQuantizeLaunch q{};
    auto resolved_quant = resolve_activation_quantize_physical(program, quant, ctx, q);
    if (!resolved_quant.ok()) return resolved_quant.status();
    if (resolved_quant.value() != PhysicalResolveStatus::Applicable ||
        q.k != 5120u || q.k_padded != 5120u || q.rows != ctx.actual_outputs ||
        q.code_row_stride == 0u || q.scale_row_stride == 0u ||
        q.codes == 0u || q.scales == 0u) return miss;
    auto input = resolve_host_value(program, ::shelf::runtime::ValueId{gather.input_slots[0]}, ctx);
    auto gathered = resolve_host_value(program, ::shelf::runtime::ValueId{gather.output_slots[0]}, ctx);
    if (!input.ok()) return input.status();
    if (!gathered.ok()) return gathered.status();
    if (input.value().dtype != ValueDType::BF16 || gathered.value().dtype != ValueDType::BF16 ||
        input.value().feature_count != 5120u || gathered.value().feature_count != 5120u ||
        input.value().ptr == nullptr || gathered.value().ptr == nullptr ||
        input.value().row_stride < 5120u || gathered.value().row_stride < 5120u ||
        input.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        gathered.value().row_domain != ValueRowDomain::OUTPUT_ROWS) return miss;
    const auto src_start = reinterpret_cast<uintptr_t>(input.value().ptr);
    const auto dst_start = reinterpret_cast<uintptr_t>(gathered.value().ptr);
    const size_t src_size =
        (size_t(ctx.actual_rows - 1u) * input.value().row_stride + 5120u) * 2u;
    const size_t dst_size =
        (size_t(ctx.actual_outputs - 1u) * gathered.value().row_stride + 5120u) * 2u;
    if (src_start < dst_start + dst_size && dst_start < src_start + src_size) return miss;
    ::shelf::execution::Fp8FinalProducer args{};
    args.input = static_cast<const ::shelf::bf16_t*>(input.value().ptr);
    args.weight = reinterpret_cast<const ::shelf::bf16_t*>(n.weight);
    args.gathered = static_cast<::shelf::bf16_t*>(gathered.value().ptr);
    args.codes = reinterpret_cast<uint8_t*>(q.codes);
    args.scales = reinterpret_cast<float*>(q.scales);
    args.batch = ctx.batch_context;
    args.rows = ctx.actual_outputs;
    args.k = q.k;
    args.k_padded = q.k_padded;
    args.input_stride = input.value().row_stride;
    args.gathered_stride = gathered.value().row_stride;
    args.code_stride = q.code_row_stride;
    args.scale_stride = q.scale_row_stride;
    args.eps = n.eps;
    const hipError_t herr =
        ::shelf::execution::launch_fp8_final_gather_norm_quantize(args, stream);
    if (herr != hipSuccess)
        return Status::hip_error("fp8 final gather norm quantize launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    record_physical_launch(1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
}

Result<OptimizedLaunchResult> try_launch_final_gather(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace || ctx.layer_override_count ||
        ctx.num_prefill_requests || !ctx.batch_context ||
        ctx.actual_rows == 0u || ctx.actual_outputs == 0u ||
        i + 1u >= end || !ctx.weights) return miss;
    const auto& gather = program.dispatches[i];
    const bool has_norm =
        (i + 2u < end) && (program.dispatches[i + 1u].kernel_id == KernelId::RMS_NORM);
    const auto& linear = program.dispatches[has_norm ? (i + 2u) : (i + 1u)];
    if (gather.input_count != 1u || gather.output_count != 1u ||
        linear.kernel_id != KernelId::LINEAR_EXL3_INT8 || linear.input_count != 1u || linear.output_count != 1u ||
        linear.weight_index >= ctx.weight_count) return miss;
    if (has_norm) {
        const auto& norm = program.dispatches[i + 1u];
        if (norm.input_count != 1u || norm.output_count != 1u ||
            gather.output_slots[0] != norm.input_slots[0] ||
            norm.output_slots[0] != linear.input_slots[0]) return miss;
    } else if (gather.output_slots[0] != linear.input_slots[0]) {
        return miss;
    }
    const auto& w = ctx.weights[linear.weight_index];
    const uint32_t features = w.cols;
    const bool batched_head = ctx.use_batched_exl3 && w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
        has_norm && features == 2048u &&
        w.rows == 120832u && !w.exl3_rate_blocks() && !w.payload.exl3.half_rate &&
        w.payload.exl3.ka == 6u && ctx.actual_rows == ctx.actual_outputs && ctx.actual_rows <= 2048u;
    if (!batched_head && (ctx.actual_rows > 32u || ctx.actual_outputs > 32u)) return miss;
    if (w.format != ::shelf::quantization::WeightFormat::Exl3Mul24 ||
        (!batched_head && (has_norm ? ((w.rows != 248320u && w.rows != 202112u) || w.payload.exl3.ka != 6u || w.payload.exl3.half_rate)
                  : ((w.rows % 128u) != 0u || w.payload.exl3.ka == 0u))) ||
        (!batched_head && features != 5120u && features != 2560u && features != 6656u) ||
        (!has_norm && features != 2048u && features != 2560u) ||
        (ctx.tp_active && (features != 2560u || ctx.tp_peer_armed)) ||
        w.k_padded != w.cols ||
        w.experts != 1u || w.has_exl3_linear_dense2b() ||
        !w.payload.exl3.codes || !w.payload.exl3.suh || !w.payload.exl3.svh ||
        w.output_col_total || w.output_col_offset) return miss;
    auto input = resolve_host_value(program, ::shelf::runtime::ValueId{gather.input_slots[0]}, ctx);
    auto gathered = resolve_host_value(program, ::shelf::runtime::ValueId{gather.output_slots[0]}, ctx);
    auto output = resolve_host_value(program, ::shelf::runtime::ValueId{linear.output_slots[0]}, ctx);
    if (!input.ok() || !gathered.ok() || !output.ok()) return miss;
    if (input.value().dtype != ValueDType::BF16 || gathered.value().dtype != ValueDType::BF16 ||
        input.value().feature_count != features ||
        gathered.value().feature_count != features ||
        input.value().row_stride < features || (input.value().row_stride % 4u) != 0u ||
        input.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        gathered.value().row_domain != ValueRowDomain::OUTPUT_ROWS ||
        output.value().row_domain != ValueRowDomain::OUTPUT_ROWS || !input.value().ptr) return miss;
    const auto* gathered_binding = program.find_value(::shelf::runtime::ValueId{gather.output_slots[0]});
    if (!gathered_binding ||
        (gathered_binding->storage != ::shelf::runtime::ValueStorage::EXTERNAL_OUTPUT &&
         gathered_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
         gathered_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW)) return miss;
    if (!gathered.value().ptr || gathered.value().row_stride < features) return miss;
    const auto src_start = reinterpret_cast<uintptr_t>(input.value().ptr);
    const auto dst_start = reinterpret_cast<uintptr_t>(gathered.value().ptr);
    const size_t src_size = (size_t(ctx.actual_rows - 1u) * input.value().row_stride + features) * 2u;
    const size_t dst_size = (size_t(ctx.actual_outputs - 1u) * gathered.value().row_stride + features) * 2u;
    if (src_start < dst_start + dst_size && dst_start < src_start + src_size) return miss;
    PhysicalRmsNormLaunch n{};
    bool final_zero_offset = false;
    if (has_norm) {
        const auto& norm = program.dispatches[i + 1u];
        auto normalized = resolve_host_value(program, ::shelf::runtime::ValueId{norm.output_slots[0]}, ctx);
        if (!normalized.ok() || normalized.value().dtype != ValueDType::BF16 ||
            normalized.value().feature_count != features) return miss;
        const auto* norm_binding = program.find_value(::shelf::runtime::ValueId{norm.output_slots[0]});
        if (!norm_binding ||
            (norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
             norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW)) return miss;
        for (size_t j = i + 3u; j < program.dispatches.size(); ++j)
            for (uint32_t k = 0; k < program.dispatches[j].input_count; ++k)
                if (program.dispatches[j].input_slots[k] == norm.output_slots[0]) return miss;
        auto resolved = resolve_rmsnorm_physical(program, norm, ctx, n);
        if (!resolved.ok()) return resolved.status();
        const bool norm_one_plus = n.variant == PhysicalRmsNormVariant::Bf16PfOnePlus;
        const bool norm_direct_bf16 =
            (norm.flags == static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::DIRECT) ||
             (norm.flags == static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::OFFSET_BF16) &&
              n.weight_offset == 0.0f)) &&
            n.input_dtype == ::shelf::kernel::RmsNormDataType::BF16 &&
            n.weight_dtype == ::shelf::kernel::RmsNormDataType::BF16 &&
            n.output_dtype == ::shelf::kernel::RmsNormDataType::BF16 &&
            n.weight_layout == ::shelf::kernel::RmsNormWeightLayout::PER_FEATURE;
        final_zero_offset = (batched_head || features == 6656u) && norm_direct_bf16;
        if (resolved.value() != PhysicalResolveStatus::Applicable ||
            (!norm_one_plus && !final_zero_offset) || n.rows != ctx.actual_outputs ||
            n.features != features || n.group_size != features || !n.weight) return miss;
        if (norm_one_plus && n.workgroup != 256u) return miss;
    }
    const bool rb32_handles_final = batched_head &&
        ctx.actual_outputs >= kExl3Rb32MinRows &&
        exl3_prefill_rb32_weight_ok(w) &&
        !w.exl3_rate_blocks() && !w.payload.exl3.half_rate &&
        (w.payload.exl3.ka == 4u || w.payload.exl3.ka == 6u) &&
        ctx.exl3_dense != nullptr && ctx.exl3_dense_bytes >= 128ull * w.cols;
    if (!rb32_handles_final) {
        const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
            ctx.actual_outputs, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
        if (layout.chunk_rows != ctx.actual_outputs) return miss;
    }
    FinalProducer producer{static_cast<const ::shelf::bf16_t*>(input.value().ptr),
        has_norm ? reinterpret_cast<const ::shelf::bf16_t*>(n.weight) : nullptr,
        static_cast<::shelf::bf16_t*>(gathered.value().ptr), ctx.batch_context,
        input.value().row_stride, gathered.value().row_stride, has_norm ? n.eps : 0.0f, features,
        final_zero_offset};
    auto result = try_launch_linear_exl3_mul24(program, linear, ctx, stream, nullptr, nullptr, nullptr, nullptr, &producer);
    if (!result.ok()) return result;
    if (result.value().kind == OptimizedLaunchKind::Launched)
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched, has_norm ? 3u : 2u};
    return miss;
}

Result<OptimizedLaunchResult> try_launch_exl3_norm_prefill_multi(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream, bool has_residual) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.exl3_xrot == nullptr || ctx.exl3_dense == nullptr ||
        ctx.exl3_accum == nullptr || ctx.weights == nullptr)
        return miss;
    const size_t min_len = has_residual ? 3u : 2u;
    if (i + min_len > end) return miss;
    const size_t norm_idx = has_residual ? i + 1u : i;
    const size_t lin_first = has_residual ? i + 2u : i + 1u;
    const auto& norm = program.dispatches[norm_idx];
    if (norm.kernel_id != KernelId::RMS_NORM || norm.input_count != 1u || norm.output_count != 1u)
        return miss;
    if (has_residual) {
        const auto& add = program.dispatches[i];
        if (add.kernel_id != KernelId::RESIDUAL_ADD || add.input_count != 2u ||
            add.output_count != 1u || add.output_slots[0] != norm.input_slots[0])
            return miss;
    }
    const auto* norm_binding = program.find_value(::shelf::runtime::ValueId{norm.output_slots[0]});
    if (norm_binding == nullptr ||
        (norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
         norm_binding->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
        return miss;

    uint32_t count = 0u;
    uint32_t first_k = 0u;
    uint32_t max_n = 0u;
    while (count < 4u && lin_first + count < end) {
        const auto& lin = program.dispatches[lin_first + count];
        if (lin.kernel_id != KernelId::LINEAR_EXL3_INT8 || lin.input_count != 1u ||
            lin.output_count != 1u || lin.input_slots[0] != norm.output_slots[0] ||
            lin.weight_index >= ctx.weight_count)
            break;
        const auto& w = ctx.weights[lin.weight_index];
        if (!exl3_prefill_rb32_weight_ok(w)) break;
        if (count == 0u) first_k = w.cols;
        else if (w.cols != first_k) break;
        if (static_cast<uint64_t>(w.rows) * w.cols > ctx.exl3_dense_bytes) break;
        if (w.rows > max_n) max_n = w.rows;
        ++count;
    }
    if (count == 0u) return miss;
    const bool norm_exclusive = mxfp4_value_is_exclusive(
        program, norm.output_slots[0], lin_first + count, program.dispatches.size());

    PhysicalRmsNormLaunch n{};
    auto resolved_norm = resolve_rmsnorm_physical(program, norm, ctx, n);
    if (!resolved_norm.ok()) return resolved_norm.status();
    const uint32_t rb32_min_rows = ctx.use_batched_exl3 ? kExl3Rb32MinRows : kExl3DenseMinRows;
    const bool norm_one_plus = n.variant == PhysicalRmsNormVariant::Bf16PfOnePlus;
    const bool norm_zero_offset = ctx.use_batched_exl3 &&
        norm.flags == static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::OFFSET_BF16) &&
        n.weight_offset == 0.0f &&
        n.input_dtype == ::shelf::kernel::RmsNormDataType::BF16 &&
        n.weight_dtype == ::shelf::kernel::RmsNormDataType::BF16 &&
        n.output_dtype == ::shelf::kernel::RmsNormDataType::BF16 &&
        n.weight_layout == ::shelf::kernel::RmsNormWeightLayout::PER_FEATURE;
    if (resolved_norm.value() != PhysicalResolveStatus::Applicable ||
        (!norm_one_plus && !norm_zero_offset) ||
        n.rows < rb32_min_rows || n.features != first_k ||
        n.features > 8192u || (n.features % 128u) != 0u ||
        n.group_size != n.features || n.weight == 0u)
        return miss;

    const ::shelf::bf16_t* a_ptr = nullptr;
    const ::shelf::bf16_t* b_ptr = nullptr;
    ::shelf::bf16_t* res_ptr = nullptr;
    uint32_t a_stride = 0u, b_stride = 0u, res_stride = 0u;
    uintptr_t src_b0 = 0u, src_e0 = 0u, src_b1 = 0u, src_e1 = 0u, src_b2 = 0u, src_e2 = 0u;
    if (has_residual) {
        const auto& add = program.dispatches[i];
        PhysicalElementwiseLaunch add_phys{};
        auto resolved_add = resolve_elementwise_physical(program, add, ctx, add_phys);
        if (!resolved_add.ok()) return resolved_add.status();
        if (resolved_add.value() != PhysicalResolveStatus::Applicable ||
            add_phys.profile != ElementwiseProfile::ResidualBf16 ||
            add_phys.rows != n.rows || add_phys.features != n.features ||
            add_phys.out0 != n.input ||
            (add_phys.in0_stride % 4u) != 0u || (add_phys.in1_stride % 4u) != 0u ||
            (add_phys.out0_stride % 4u) != 0u)
            return miss;
        auto av = resolve_host_value(program, ::shelf::runtime::ValueId{add.input_slots[0]}, ctx);
        auto bv = resolve_host_value(program, ::shelf::runtime::ValueId{add.input_slots[1]}, ctx);
        auto rv = resolve_host_value(program, ::shelf::runtime::ValueId{add.output_slots[0]}, ctx);
        if (!av.ok()) return av.status();
        if (!bv.ok()) return bv.status();
        if (!rv.ok()) return rv.status();
        if (av.value().dtype != ValueDType::BF16 || bv.value().dtype != ValueDType::BF16 ||
            rv.value().dtype != ValueDType::BF16 ||
            rows_for(av.value(), ctx) != n.rows || rows_for(bv.value(), ctx) != n.rows ||
            rows_for(rv.value(), ctx) != n.rows)
            return miss;
        a_ptr = static_cast<const ::shelf::bf16_t*>(av.value().ptr);
        b_ptr = static_cast<const ::shelf::bf16_t*>(bv.value().ptr);
        res_ptr = static_cast<::shelf::bf16_t*>(rv.value().ptr);
        a_stride = av.value().row_stride;
        b_stride = bv.value().row_stride;
        res_stride = rv.value().row_stride;
        src_b0 = reinterpret_cast<uintptr_t>(a_ptr);
        src_e0 = src_b0 + (static_cast<uint64_t>(n.rows - 1u) * a_stride + n.features) * 2u;
        src_b1 = reinterpret_cast<uintptr_t>(b_ptr);
        src_e1 = src_b1 + (static_cast<uint64_t>(n.rows - 1u) * b_stride + n.features) * 2u;
        src_b2 = reinterpret_cast<uintptr_t>(res_ptr);
        src_e2 = src_b2 + (static_cast<uint64_t>(n.rows - 1u) * res_stride + n.features) * 2u;
    } else {
        auto iv = resolve_host_value(program, ::shelf::runtime::ValueId{norm.input_slots[0]}, ctx);
        if (!iv.ok()) return iv.status();
        if (iv.value().dtype != ValueDType::BF16 || iv.value().feature_count != n.features ||
            rows_for(iv.value(), ctx) != n.rows || (iv.value().row_stride % 4u) != 0u ||
            iv.value().ptr == nullptr)
            return miss;
        a_ptr = static_cast<const ::shelf::bf16_t*>(iv.value().ptr);
        a_stride = iv.value().row_stride;
        src_b0 = reinterpret_cast<uintptr_t>(a_ptr);
        src_e0 = src_b0 + (static_cast<uint64_t>(n.rows - 1u) * a_stride + n.features) * 2u;
    }

    ::shelf::bf16_t* norm_out_ptr = nullptr;
    uint32_t norm_out_stride = 0u;
    uintptr_t src_b3 = 0u, src_e3 = 0u;
    if (!norm_exclusive) {
        auto nv = resolve_host_value(program, ::shelf::runtime::ValueId{norm.output_slots[0]}, ctx);
        if (!nv.ok()) return nv.status();
        if (nv.value().dtype != ValueDType::BF16 || nv.value().feature_count != n.features ||
            rows_for(nv.value(), ctx) != n.rows || (nv.value().row_stride % 4u) != 0u ||
            nv.value().ptr == nullptr)
            return miss;
        norm_out_ptr = static_cast<::shelf::bf16_t*>(nv.value().ptr);
        norm_out_stride = nv.value().row_stride;
        src_b3 = reinterpret_cast<uintptr_t>(norm_out_ptr);
        src_e3 = src_b3 + (static_cast<uint64_t>(n.rows - 1u) * norm_out_stride + n.features) * 2u;
        const auto ov_src = [&](uintptr_t sb, uintptr_t se) { return sb != 0u && src_b3 < se && sb < src_e3; };
        if (ov_src(src_b0, src_e0) || ov_src(src_b1, src_e1) || ov_src(src_b2, src_e2)) return miss;
    }

    const uint32_t code_stride = (n.features + 15u) & ~15u;
    const uint32_t scale_stride_bytes = (((n.features / 128u) * 4u) + 15u) & ~15u;
    const uint32_t ctl_words = (max_n / 128u) * 3u;
    if (ctx.exl3_accum_bytes < static_cast<uint64_t>(ctl_words) * 4u) return miss;

    ::shelf::kernel::Exl3MultiRotatePlane planes[4]{};
    struct LinearTarget {
        const ::shelf::runtime::WeightSlot* w;
        void* out_ptr;
        uint32_t out_stride;
    } targets[4]{};

    uint64_t xoffset = 0u;
    auto align256 = [](uint64_t v) { return (v + 255ull) & ~255ull; };
    for (uint32_t p = 0u; p < count; ++p) {
        const auto& lin = program.dispatches[lin_first + p];
        const auto& w = ctx.weights[lin.weight_index];
        auto dst = resolve_host_value(program, ::shelf::runtime::ValueId{lin.output_slots[0]}, ctx);
        if (!dst.ok()) return dst.status();
        if (dst.value().dtype != ValueDType::BF16 || dst.value().feature_count != w.rows ||
            rows_for(dst.value(), ctx) != n.rows || (dst.value().row_stride % 2u) != 0u ||
            dst.value().ptr == nullptr)
            return miss;
        const uintptr_t db = reinterpret_cast<uintptr_t>(dst.value().ptr);
        const uintptr_t de = db + (static_cast<uint64_t>(n.rows - 1u) * dst.value().row_stride + w.rows) * 2u;
        const auto ov = [&](uintptr_t sb, uintptr_t se) { return sb != 0u && db < se && sb < de; };
        if (ov(src_b2, src_e2) || ov(src_b3, src_e3))
            return miss;

        xoffset = align256(xoffset);
        const uint64_t code_offset = xoffset;
        xoffset += static_cast<uint64_t>(n.rows) * code_stride;
        xoffset = align256(xoffset);
        const uint64_t scale_offset = xoffset;
        xoffset += static_cast<uint64_t>(n.rows) * scale_stride_bytes;
        if (xoffset > ctx.exl3_xrot_bytes) return miss;
        planes[p].codes = static_cast<int8_t*>(ctx.exl3_xrot) + code_offset;
        planes[p].scales = reinterpret_cast<float*>(static_cast<uint8_t*>(ctx.exl3_xrot) + scale_offset);
        planes[p].suh = static_cast<const uint16_t*>(w.payload.exl3.suh);
        targets[p] = {&w, dst.value().ptr, dst.value().row_stride};
    }

    uint32_t* const ctl = reinterpret_cast<uint32_t*>(ctx.exl3_accum);
    hipError_t err = ::shelf::kernel::launch_exl3_norm_rotate_quantize_multi(
        a_ptr, a_stride, b_ptr, b_stride, res_ptr, res_stride,
        reinterpret_cast<const ::shelf::bf16_t*>(n.weight), n.eps, planes, count,
        n.rows, n.features, code_stride, scale_stride_bytes, stream, ctl, ctl_words,
        norm_out_ptr, norm_out_stride, norm_zero_offset);
    if (err != hipSuccess)
        return Status::hip_error("exl3 norm rotate multi launch", hipGetErrorString(err), __FILE__, __LINE__);
    for (uint32_t p = 0u; p < count; ++p) {
        const auto& w = *targets[p].w;
        err = ::shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
            planes[p].codes, planes[p].scales, code_stride, scale_stride_bytes,
            static_cast<const uint16_t*>(w.payload.exl3.codes), w.payload.exl3.ka,
            static_cast<int8_t*>(ctx.exl3_dense), ctl, static_cast<const uint16_t*>(w.payload.exl3.svh),
            targets[p].out_ptr, targets[p].out_stride, n.rows, w.rows, w.cols, stream, false,
            w.payload.exl3.half_rate, w.exl3_rate_blocks(), nullptr, false, ctx.use_batched_exl3 ? ctx.exl3_dense_bytes : 0u);
        if (err != hipSuccess)
            return Status::hip_error("exl3 rb32 multi linear launch", hipGetErrorString(err), __FILE__, __LINE__);
    }
    record_physical_launch(1u + count);
    for (uint32_t p = 0u; p < count; ++p) record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, static_cast<uint32_t>(has_residual ? 2u : 1u) + count};
}

Result<OptimizedLaunchResult> try_launch_exl3_gdn_prefill_producer(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        i == 0u || i + 3u >= end ||
        ctx.exl3_xrot == nullptr || ctx.exl3_dense == nullptr ||
        ctx.exl3_accum == nullptr || ctx.weights == nullptr)
        return miss;
    const auto& a = program.dispatches[i];
    const auto& b = program.dispatches[i + 1u];
    const auto& c = program.dispatches[i + 2u];
    const auto& d = program.dispatches[i + 3u];
    const bool sigmoid_gate = b.kernel_id == KernelId::SIGMOID;
    if (program.dispatches[i - 1u].kernel_id != KernelId::GDN_RECURRENCE ||
        a.kernel_id != KernelId::RMS_NORM ||
        (b.kernel_id != KernelId::SILU && !sigmoid_gate) ||
        c.kernel_id != KernelId::MUL || d.kernel_id != KernelId::LINEAR_EXL3_INT8 ||
        a.input_count != 1u || a.output_count != 1u || b.input_count != 1u ||
        b.output_count != 1u || c.input_count != 2u || c.output_count != 1u ||
        c.input_slots[0] != a.output_slots[0] || c.input_slots[1] != b.output_slots[0] ||
        d.input_count != 1u || d.output_count != 1u || d.input_slots[0] != c.output_slots[0] ||
        d.weight_index >= ctx.weight_count)
        return miss;
    if (!mxfp4_value_is_exclusive(program, a.output_slots[0], i + 3u, program.dispatches.size()) ||
        !mxfp4_value_is_exclusive(program, b.output_slots[0], i + 3u, program.dispatches.size()) ||
        !mxfp4_value_is_exclusive(program, c.output_slots[0], i + 4u, program.dispatches.size()))
        return miss;
    const auto& w = ctx.weights[d.weight_index];
    const bool rb32_w_ok = exl3_prefill_rb32_weight_ok(w);
    PhysicalRmsNormLaunch norm{};
    auto resolved = resolve_rmsnorm_physical(program, a, ctx, norm);
    if (!resolved.ok()) return resolved.status();
    const uint32_t dense_min_rows = exl3_dense_min_rows_setting();
    if (resolved.value() != PhysicalResolveStatus::Applicable ||
        norm.variant != PhysicalRmsNormVariant::F32PgDirect ||
        norm.weight_dtype != ::shelf::kernel::RmsNormDataType::BF16 ||
        norm.group_size != 128u || norm.rows < dense_min_rows ||
        norm.features != w.cols || !norm.weight || (norm.input_row_stride % 4u) != 0u ||
        (norm.input & 15u) != 0u || (norm.weight & 7u) != 0u)
        return miss;
    const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
        norm.rows, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
    if (layout.chunk_rows != norm.rows) return miss;
    if (!rb32_w_ok && !exl3_prefill_dense_producer_ok(w, norm.rows, ctx, layout)) return miss;
    for (const auto* op : {&a, &b, &c}) {
        const auto* value = program.find_value(::shelf::runtime::ValueId{op->output_slots[0]});
        if (!value || (value->storage != ::shelf::runtime::ValueStorage::WORKSPACE &&
                       value->storage != ::shelf::runtime::ValueStorage::WORKSPACE_VIEW))
            return miss;
    }
    PhysicalElementwiseLaunch silu{}, product{};
    auto rs = resolve_elementwise_physical(program, b, ctx, silu);
    auto rm = resolve_elementwise_physical(program, c, ctx, product);
    if (!rs.ok()) return rs.status();
    if (!rm.ok()) return rm.status();
    const ElementwiseProfile expected_gate_profile =
        sigmoid_gate ? ElementwiseProfile::SigmoidBf16ToF32 : ElementwiseProfile::SiluBf16ToF32;
    if (rs.value() != PhysicalResolveStatus::Applicable || rm.value() != PhysicalResolveStatus::Applicable ||
        silu.profile != expected_gate_profile ||
        product.profile != ElementwiseProfile::MulF32F32ToBf16 ||
        silu.rows != norm.rows || product.rows != norm.rows ||
        silu.features != w.cols || product.features != w.cols || (silu.in0_stride % 4u) != 0u ||
        (silu.in0 & 7u) != 0u)
        return miss;
    ::shelf::kernel::Exl3GdnProducer gdn_producer{
        reinterpret_cast<const float*>(norm.input),
        reinterpret_cast<const ::shelf::bf16_t*>(silu.in0),
        reinterpret_cast<const ::shelf::bf16_t*>(norm.weight),
        norm.input_row_stride, silu.in0_stride, norm.eps, sigmoid_gate};
    auto result = try_launch_linear_exl3_mul24(program, d, ctx, stream, nullptr, &gdn_producer);
    if (!result.ok()) return result;
    if (result.value().kind == OptimizedLaunchKind::Launched)
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched, result.value().dispatch_count + 3u};
    return miss;
}

Result<OptimizedLaunchResult> try_launch_linear_exl3_with_boundary(
    const ::shelf::runtime::Program& program, size_t index, size_t dispatch_end,
    HostExecutionContext& ctx, hipStream_t stream,
    const ::shelf::kernel::Exl3SwigluProducer* producer,
    const ::shelf::kernel::Exl3GdnProducer* gdn_producer,
    const ::shelf::kernel::Exl3AttnProducer* attn_producer) {
    const auto& b = program.dispatches[index];
    if (!ctx.tp_active && !ctx.value_trace && !ctx.layer_override_count &&
        ctx.actual_rows > 0 && ctx.actual_rows <= 16 && index + 4u < dispatch_end &&
        program.dispatches[index + 1u].kernel_id == KernelId::RESIDUAL_ADD &&
        program.dispatches[index + 2u].kernel_id == KernelId::RMS_NORM &&
        program.dispatches[index + 3u].kernel_id == KernelId::LINEAR_EXL3_INT8 &&
        program.dispatches[index + 4u].kernel_id == KernelId::LINEAR_EXL3_INT8) {
        BoundaryDeferred deferred{};
        auto linear = try_launch_linear_exl3_mul24(program, b, ctx, stream, producer, gdn_producer, attn_producer, &deferred);
        if (!linear.ok() || !deferred.yprime) return linear;
        auto fused = try_launch_exl3_projection(program, index + 3u, dispatch_end, ctx, stream,
                          &program.dispatches[index + 1u], &deferred);
        if (!fused.ok()) return fused;
        if (fused.value().kind == OptimizedLaunchKind::Launched)
            return OptimizedLaunchResult{OptimizedLaunchKind::Launched, fused.value().dispatch_count + 3u};
        const auto err = ::shelf::kernel::launch_exl3_mul24_rotate_out(
            deferred.yprime, deferred.svh, deferred.output, ::shelf::kernel::Exl3OutputDType::BF16,
            deferred.rows, deferred.features, deferred.output_stride, deferred.splits, stream);
        if (err != hipSuccess) return Status::hip_error("boundary rotate fallback", hipGetErrorString(err), __FILE__, __LINE__);
        record_physical_launch(1);
        return linear;
    }
    return try_launch_linear_exl3_mul24(program, b, ctx, stream, producer, gdn_producer, attn_producer);
}

Result<OptimizedLaunchResult> try_launch_swiglu_moe_down(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (i + 1u >= end) return miss;
    const auto& swiglu = program.dispatches[i];
    const auto& down = program.dispatches[i + 1u];
    if (swiglu.kernel_id != ::shelf::runtime::KernelId::SWIGLU ||
        down.kernel_id != ::shelf::runtime::KernelId::LINEAR_EXL3_INT8_GROUPED)
        return miss;
    if (swiglu.input_count != 2u || swiglu.output_count != 1u ||
        down.input_count != 1u || down.output_count != 1u ||
        down.input_slots[0] != swiglu.output_slots[0])
        return miss;
    if (!moe_swiglu_fusion_available(program, down, ctx)) return miss;
    return OptimizedLaunchResult{OptimizedLaunchKind::Skipped, 1u};
}

Result<OptimizedLaunchResult> try_launch_moe_combine_sigmoid(
    const ::shelf::runtime::Program& program, size_t i, size_t end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    if (ctx.value_trace || ctx.layer_override_count || i + 1u >= end) return miss;
    const auto& sig = program.dispatches[i];
    const auto& comb = program.dispatches[i + 1u];
    if (sig.kernel_id != ::shelf::runtime::KernelId::SIGMOID ||
        comb.kernel_id != ::shelf::runtime::KernelId::MOE_COMBINE)
        return miss;
    if (sig.input_count != 1u || sig.output_count != 1u || comb.input_count != 3u ||
        comb.output_count != 1u || comb.input_slots[2] != sig.output_slots[0])
        return miss;
    const ::shelf::runtime::ValueBinding* out_binding =
        program.find_value(::shelf::runtime::ValueId{sig.output_slots[0]});
    if (out_binding == nullptr || out_binding->dtype != ValueDType::F32 ||
        (ctx.tp_peer_armed && ctx.tp_peer_value == sig.output_slots[0]) ||
        !program.has_exclusive_workspace_input(i + 1u, 2u))
        return miss;
    const auto logits =
        resolve_host_value(program, ::shelf::runtime::ValueId{sig.input_slots[0]}, ctx);
    if (!logits.ok() ||
        (logits.value().dtype != ::shelf::runtime::ValueDType::F32 &&
         logits.value().dtype != ::shelf::runtime::ValueDType::BF16) ||
        logits.value().row_domain != ::shelf::runtime::ValueRowDomain::TOKEN_ROWS ||
        logits.value().feature_count != 1u || logits.value().row_stride == 0u ||
        logits.value().ptr == nullptr)
        return miss;
    const bool gate_bf16 = logits.value().dtype == ::shelf::runtime::ValueDType::BF16;
    auto fused_hc = try_launch_moe_combine_hyper_apply(
        program, i + 1u, end, ctx, stream, logits.value().ptr, logits.value().row_stride,
        gate_bf16);
    if (!fused_hc.ok()) return fused_hc;
    if (fused_hc.value().kind == OptimizedLaunchKind::Launched)
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched,
                                     1u + fused_hc.value().dispatch_count};
    auto result = try_launch_moe_combine_gate(program, comb, ctx, stream, logits.value().ptr,
                                              logits.value().row_stride, gate_bf16);
    if (!result.ok()) return result;
    if (result.value().kind == OptimizedLaunchKind::Launched)
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
    return miss;
}

uint32_t exl3_dense_min_rows_setting() {
    return kExl3DenseMinRows;
}

Result<OptimizedLaunchResult> try_launch_optimized(
    const ::shelf::runtime::Program& program,
    size_t dispatch_index,
    HostExecutionContext& ctx,
    hipStream_t stream,
    size_t dispatch_end) {
    if (dispatch_index >= program.dispatches.size())
        return Status::invalid_state("dispatch_index out of range", __FILE__, __LINE__);
    const auto& b = program.dispatches[dispatch_index];
    switch (b.kernel_id) {
        case KernelId::EMBEDDING_LOOKUP:
            return try_launch_embedding(program, dispatch_index, ctx, stream);
        case KernelId::SAMPLING:
            return try_launch_sampling(program, dispatch_index, ctx, stream);
        case KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED:
        case KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF:
            return try_launch_activation_quantize(program, b, ctx, stream);
        case KernelId::ACTIVATION_QUANTIZE_FP8_PERTOKEN:
            return try_launch_activation_quantize_fp8_pertoken(program, b, ctx, stream);
        case KernelId::LINEAR_FP8_FINEGRAINED:
            return try_launch_linear_fp8(program, b, ctx, stream);
        case KernelId::LINEAR_FP8_FINEGRAINED_GROUPED:
            return try_launch_moe_grouped_fp8(program, b, ctx, stream);
        case KernelId::LINEAR_FP8_PTPC:
            return try_launch_linear_fp8_ptpc(program, b, ctx, stream);
        case KernelId::LINEAR_MXFP4_W4A8:
            return try_launch_linear_mxfp4(program, b, ctx, stream);
        case KernelId::MOE_ROUTER: {
            auto fused = try_launch_moe_router_plan_fused(program, dispatch_index, dispatch_end,
                                                          ctx, stream);
            if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched) return fused;
            return try_launch_moe_router(program, dispatch_index, dispatch_end, ctx, stream);
        }
        case KernelId::MOE_PLAN_SCAN: {
            auto fused = try_launch_moe_plan_scan_scatter(program, dispatch_index, dispatch_end,
                                                          ctx, stream);
            if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched)
                return fused;
            return try_launch_moe_plan_scan(program, b, ctx, stream);
        }
        case KernelId::MOE_PLAN_SCATTER:
            return try_launch_moe_plan_scatter(program, b, ctx, stream);
        case KernelId::LINEAR_MXFP4_W4A8_GROUPED:
            return try_launch_moe_grouped_linear(program, b, ctx, stream);
        case KernelId::LINEAR_BF16_GROUPED:
            return try_launch_moe_grouped_bf16(program, b, ctx, stream);
        case KernelId::LINEAR_EXL3_INT8_GROUPED: {
            if (ctx.actual_rows == 1u) {
                auto fused = try_launch_moe_gate_up_swiglu(program, dispatch_index, dispatch_end,
                                                           ctx, stream);
                if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched)
                    return fused;
            }
            if (ctx.actual_rows >= 1u &&
                (ctx.actual_rows <= 16u ||
                 (ctx.actual_rows <= 64u && ctx.num_prefill_requests == 0u))) {
                auto fused = try_launch_moe_grouped_gate_up_swiglu(
                    program, dispatch_index, dispatch_end, ctx, stream);
                if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched)
                    return fused;
            }
            if (ctx.actual_rows > 16u) {
                auto fused = try_launch_moe_grouped_prefill_fused(
                    program, dispatch_index, dispatch_end, ctx, stream);
                if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched)
                    return fused;
            }
            return try_launch_moe_grouped_exl3(program, b, ctx, stream);
        }
        case KernelId::MOE_COMBINE: {
            auto fused_hc = try_launch_moe_combine_hyper_apply(
                program, dispatch_index, dispatch_end, ctx, stream, nullptr, 0u, false);
            if (!fused_hc.ok() || fused_hc.value().kind == OptimizedLaunchKind::Launched)
                return fused_hc;
            return try_launch_moe_combine(program, b, ctx, stream);
        }
        case KernelId::LINEAR_EXL3_INT8: {
            auto mtp_fc = try_launch_mtp_fc_hidden_combine(program, dispatch_index, dispatch_end, ctx, stream);
            if (!mtp_fc.ok() || mtp_fc.value().kind == OptimizedLaunchKind::Launched) return mtp_fc;
            auto projected = try_launch_exl3_projection(program, dispatch_index, dispatch_end, ctx, stream);
            if (!projected.ok() || projected.value().kind == OptimizedLaunchKind::Launched) return projected;
            return try_launch_linear_exl3_with_boundary(program, dispatch_index, dispatch_end, ctx, stream);
        }
        case KernelId::LINEAR_BF16: {
            if (ctx.actual_rows == 1u) {
                auto persistent = try_launch_moe_b1_persistent(program, dispatch_index,
                                                               dispatch_end, ctx, stream);
                if (!persistent.ok() || persistent.value().kind == OptimizedLaunchKind::Launched)
                    return persistent;
            }
            auto pair = try_launch_linear_bf16_pair(program, dispatch_index, ctx, stream);
            if (!pair.ok() || pair.value().kind == OptimizedLaunchKind::Launched)
                return pair;
            auto up_mix = try_launch_linear_hyper_up_mix(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!up_mix.ok() || up_mix.value().kind == OptimizedLaunchKind::Launched)
                return up_mix;
            return try_launch_linear_bf16(program, b, ctx, stream);
        }
        case KernelId::LINEAR_INT8_W32: {
            auto hc_read = try_launch_hyper_read_fused(
                program, dispatch_index, dispatch_end, ctx, stream, false);
            if (!hc_read.ok() || hc_read.value().kind == OptimizedLaunchKind::Launched)
                return hc_read;
            auto up_mix = try_launch_linear_hyper_up_mix(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!up_mix.ok() || up_mix.value().kind == OptimizedLaunchKind::Launched)
                return up_mix;
            return try_launch_linear_int8_w32(program, b, ctx, stream);
        }
        case KernelId::RMS_NORM: {
            if (dispatch_index + 2u < dispatch_end &&
                program.dispatches[dispatch_index + 1u].kernel_id == KernelId::QSA_ROPE &&
                program.dispatches[dispatch_index + 2u].kernel_id == KernelId::QSA_KEY_CACHE) {
                auto prep = try_launch_qsa_decode_prep(program, dispatch_index, ctx, stream);
                if (!prep.ok() || prep.value().kind == OptimizedLaunchKind::Launched) return prep;
            }
            if (ctx.custom_layer_dispatch != nullptr && ctx.actual_rows == 1u) {
                auto fused = ctx.custom_layer_dispatch(program, dispatch_index, dispatch_end, ctx, stream);
                if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched) return fused;
            }
            auto qk_norm = try_launch_weightless_qk_norm_rope(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!qk_norm.ok() || qk_norm.value().kind == OptimizedLaunchKind::Launched)
                return qk_norm;
            auto hc_read = try_launch_hyper_read_fused(
                program, dispatch_index, dispatch_end, ctx, stream, true);
            if (!hc_read.ok() || hc_read.value().kind == OptimizedLaunchKind::Launched)
                return hc_read;
            auto hc_pf = try_launch_rmsnorm_linear_int8_w32_w8a8(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!hc_pf.ok() || hc_pf.value().kind == OptimizedLaunchKind::Launched)
                return hc_pf;
            auto fp8 = try_launch_fp8_norm_quantize(program, dispatch_index, dispatch_end, ctx, stream);
            if (!fp8.ok() || fp8.value().kind == OptimizedLaunchKind::Launched) return fp8;
            auto gdn_mxfp4 = try_launch_mxfp4_gdn_gated_quantize(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!gdn_mxfp4.ok() || gdn_mxfp4.value().kind == OptimizedLaunchKind::Launched)
                return gdn_mxfp4;
            auto mxfp4 = try_launch_mxfp4_norm_quantize(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!mxfp4.ok() || mxfp4.value().kind == OptimizedLaunchKind::Launched)
                return mxfp4;
            if (ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
                ctx.num_prefill_requests == 0u &&
                dispatch_index + 1u < dispatch_end &&
                program.dispatches[dispatch_index + 1u].kernel_id == KernelId::LINEAR_EXL3_INT8) {
                auto projected = try_launch_exl3_projection(program, dispatch_index + 1u, dispatch_end,
                                                             ctx, stream, &b);
                if (!projected.ok()) return projected;
                if (projected.value().kind == OptimizedLaunchKind::Launched)
                    return OptimizedLaunchResult{OptimizedLaunchKind::Launched,
                                                 projected.value().dispatch_count + 1u};
            }
            auto gdn_exl3_pf = try_launch_exl3_gdn_prefill_producer(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!gdn_exl3_pf.ok() || gdn_exl3_pf.value().kind == OptimizedLaunchKind::Launched)
                return gdn_exl3_pf;
            auto norm_exl3_pf = try_launch_exl3_norm_prefill_multi(
                program, dispatch_index, dispatch_end, ctx, stream, false);
            if (!norm_exl3_pf.ok() || norm_exl3_pf.value().kind == OptimizedLaunchKind::Launched)
                return norm_exl3_pf;
            auto attn = try_launch_attn_kv(program, dispatch_index, dispatch_end, ctx, stream);
            if (!attn.ok() || attn.value().kind == OptimizedLaunchKind::Launched) return attn;
            auto fused = try_fixedcost_lucebox(program, dispatch_index, dispatch_end, ctx, stream);
            if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched) return fused;
            return try_launch_rmsnorm(program, b, ctx, stream);
        }
        case KernelId::ROPE: {
            if (ctx.custom_layer_dispatch != nullptr) {
                auto fused = ctx.custom_layer_dispatch(program, dispatch_index, dispatch_end, ctx, stream);
                if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched) return fused;
            }
            return try_launch_rope(program, dispatch_index, ctx, stream);
        }
        case KernelId::OUTPUT_GATHER: {
            auto fp8 = try_launch_fp8_final_gather(program, dispatch_index, dispatch_end, ctx, stream);
            if (!fp8.ok() || fp8.value().kind == OptimizedLaunchKind::Launched) return fp8;
            auto fused = try_launch_final_gather(program, dispatch_index, dispatch_end, ctx, stream);
            if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched) return fused;
            return try_launch_output_gather(program, b, ctx, stream);
        }
        case KernelId::L2_NORMALIZE: {
            auto fused = try_fixedcost_lucebox_qk(program, dispatch_index, dispatch_end, ctx, stream);
            if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched) return fused;
            return try_launch_l2_normalize(program, dispatch_index, ctx, stream);
        }
        case KernelId::SWIGLU: {
            auto fp8 = try_launch_fp8_swiglu_quantize(program, dispatch_index, dispatch_end, ctx, stream);
            if (!fp8.ok() || fp8.value().kind == OptimizedLaunchKind::Launched) return fp8;
            auto mxfp4 = try_launch_mxfp4_swiglu_quantize(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!mxfp4.ok() || mxfp4.value().kind == OptimizedLaunchKind::Launched)
                return mxfp4;
            auto moe_down = try_launch_swiglu_moe_down(program, dispatch_index,
                                                       dispatch_end, ctx, stream);
            if (!moe_down.ok() || moe_down.value().kind != OptimizedLaunchKind::NotApplicable)
                return moe_down;
            if (                ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
                dispatch_index + 1u < dispatch_end &&
                program.dispatches[dispatch_index + 1u].kernel_id == KernelId::LINEAR_EXL3_INT8 &&
                b.input_count == 2u && b.output_count == 1u) {
                const auto& linear = program.dispatches[dispatch_index + 1u];
                if (linear.input_count == 1u && linear.output_count == 1u &&
                    linear.input_slots[0] == b.output_slots[0] &&
                    linear.weight_index < ctx.weight_count && ctx.weights &&
                    mxfp4_value_is_exclusive(program, b.output_slots[0], dispatch_index + 2u,
                                             program.dispatches.size())) {
                    const auto* out_b = program.find_value(::shelf::runtime::ValueId{b.output_slots[0]});
                    const auto& w = ctx.weights[linear.weight_index];
                    PhysicalElementwiseLaunch elem{};
                    auto resolved = resolve_elementwise_physical(program, b, ctx, elem);
                    if (!resolved.ok()) return resolved.status();
                    const uint32_t rb32_min_rows = ctx.use_batched_exl3 ? kExl3Rb32MinRows : kExl3DenseMinRows;
                    if (resolved.value() == PhysicalResolveStatus::Applicable &&
                        elem.rows >= rb32_min_rows && exl3_prefill_rb32_weight_ok(w) &&
                        elem.features == w.cols && (elem.in0_stride % 4u) == 0u &&
                        (elem.in1_stride % 4u) == 0u && out_b &&
                        (out_b->storage == ::shelf::runtime::ValueStorage::WORKSPACE ||
                         out_b->storage == ::shelf::runtime::ValueStorage::WORKSPACE_VIEW)) {
                        const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
                            elem.rows, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
                        if (layout.chunk_rows == elem.rows) {
                            ::shelf::kernel::Exl3SwigluProducer producer{
                                reinterpret_cast<const ::shelf::bf16_t*>(elem.in0),
                                reinterpret_cast<const ::shelf::bf16_t*>(elem.in1), elem.in0_stride,
                                elem.in1_stride, elem.aux != 0u};
                            auto result = try_launch_linear_exl3_mul24(
                                program, linear, ctx, stream, &producer);
                            if (!result.ok()) return result;
                            if (result.value().kind == OptimizedLaunchKind::Launched)
                                return OptimizedLaunchResult{OptimizedLaunchKind::Launched,
                                                             result.value().dispatch_count + 1u};
                        }
                    }
                }
            }
            if (ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
                ::shelf::runtime::is_target_execution_class(program.execution_class) &&
                program.execution_class != ::shelf::runtime::ExecutionClass::PREFILL &&
                ctx.num_prefill_requests == 0u && dispatch_index >= 2u && dispatch_index + 1u < dispatch_end &&
                program.dispatches[dispatch_index - 1u].kernel_id == KernelId::LINEAR_EXL3_INT8 &&
                program.dispatches[dispatch_index - 2u].kernel_id == KernelId::LINEAR_EXL3_INT8 &&
                b.input_count == 2u && b.output_count == 1u) {
                const auto& linear = program.dispatches[dispatch_index + 1u];
                const auto& gate_linear = program.dispatches[dispatch_index - 2u];
                const auto& up_linear = program.dispatches[dispatch_index - 1u];
                bool exclusive = linear.kernel_id == KernelId::LINEAR_EXL3_INT8 && linear.input_count == 1u &&
                    linear.output_count == 1u && linear.input_slots[0] == b.output_slots[0] &&
                    gate_linear.input_count == 1u && up_linear.input_count == 1u &&
                    gate_linear.output_count == 1u && up_linear.output_count == 1u &&
                    gate_linear.output_slots[0] == b.input_slots[0] && up_linear.output_slots[0] == b.input_slots[1] &&
                    gate_linear.input_slots[0] == up_linear.input_slots[0] &&
                    gate_linear.weight_index < ctx.weight_count && up_linear.weight_index < ctx.weight_count &&
                    linear.weight_index < ctx.weight_count && ctx.weights;
                for (size_t j = dispatch_index + 2u; exclusive && j < program.dispatches.size(); ++j)
                    for (uint32_t n = 0; n < program.dispatches[j].input_count; ++n)
                        if (program.dispatches[j].input_slots[n] == b.output_slots[0] ||
                            program.dispatches[j].input_slots[n] == b.input_slots[0] ||
                            program.dispatches[j].input_slots[n] == b.input_slots[1]) exclusive = false;
                if (exclusive) {
                    const auto& w = ctx.weights[linear.weight_index];
                    const auto& gw = ctx.weights[gate_linear.weight_index];
                    const auto& uw = ctx.weights[up_linear.weight_index];
                    auto linear_out = resolve_host_value(program, ::shelf::runtime::ValueId{linear.output_slots[0]}, ctx);
                    auto gate = resolve_host_value(program, ::shelf::runtime::ValueId{b.input_slots[0]}, ctx);
                    PhysicalElementwiseLaunch elem{};
                    auto resolved = resolve_elementwise_physical(program, b, ctx, elem);
                    if (!resolved.ok()) return resolved.status();
                    const auto* binding = program.find_value(::shelf::runtime::ValueId{b.output_slots[0]});
                    const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
                        elem.rows, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
                    const bool shape_ok =
                        (gw.rows == 17408u && gw.cols == 5120u &&
                         uw.rows == 17408u && uw.cols == 5120u &&
                         w.rows == 5120u && w.cols == 17408u) ||
                        (gw.rows == 19968u && gw.cols == 6656u &&
                         uw.rows == 19968u && uw.cols == 6656u &&
                         w.rows == 6656u && w.cols == 19968u) ||
                        (gw.cols == 2560u &&
                         (gw.rows == 640u || gw.rows == 384u || gw.rows == 256u || gw.rows == 128u) &&
                         uw.rows == gw.rows && uw.cols == gw.cols &&
                         w.rows == gw.cols && w.cols == gw.rows);
                    const uint32_t max_swiglu_rows = ctx.num_prefill_requests == 0u ? 64u : 16u;
                    if (resolved.value() == PhysicalResolveStatus::Applicable && elem.rows >= 1u && elem.rows <= max_swiglu_rows &&
                        shape_ok &&
                        (!ctx.tp_peer_armed || linear.output_slots[0] != ctx.tp_peer_value) &&
                        gw.experts == 1u && uw.experts == 1u && !gw.has_exl3_linear_dense2b() && !uw.has_exl3_linear_dense2b() &&
                        w.k_padded == w.cols &&
                        w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
                        (w.exl3_rate_blocks() || (w.payload.exl3.ka >= 2u && w.payload.exl3.ka <= 4u)) &&
                        w.experts == 1u && !w.has_exl3_linear_dense2b() &&
                        w.payload.exl3.codes && w.payload.exl3.suh && w.payload.exl3.svh &&
                        (!w.payload.exl3.half_rate || (w.payload.exl3.ka >= 2u && w.payload.exl3.ka <= 4u)) &&
                        !w.output_col_total && !w.output_col_offset && binding &&
                        binding->storage == ::shelf::runtime::ValueStorage::WORKSPACE &&
                        linear_out.ok() && gate.ok() && linear_out.value().row_domain == gate.value().row_domain &&
                        elem.features == w.cols && layout.chunk_rows == elem.rows) {
                        ::shelf::kernel::Exl3SwigluProducer producer{
                            reinterpret_cast<const ::shelf::bf16_t*>(elem.in0),
                            reinterpret_cast<const ::shelf::bf16_t*>(elem.in1), elem.in0_stride, elem.in1_stride,
                            elem.aux != 0u};
                        auto result = try_launch_linear_exl3_with_boundary(program, dispatch_index + 1u, dispatch_end, ctx, stream, &producer);
                        if (!result.ok()) return result;
                        if (result.value().kind == OptimizedLaunchKind::Launched)
                            return OptimizedLaunchResult{OptimizedLaunchKind::Launched, result.value().dispatch_count + 1u};
                    }
                }
            }
            if (ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
                ctx.num_prefill_requests == 0u && ctx.num_verify_requests == 0u &&
                dispatch_index + 1u < dispatch_end &&
                program.dispatches[dispatch_index + 1u].kernel_id == KernelId::LINEAR_EXL3_INT8) {
                auto projected = try_launch_exl3_projection(program, dispatch_index + 1u, dispatch_end,
                                                             ctx, stream, &b);
                if (!projected.ok()) return projected;
                if (projected.value().kind == OptimizedLaunchKind::Launched)
                    return OptimizedLaunchResult{OptimizedLaunchKind::Launched,
                                                 projected.value().dispatch_count + 1u};
            }
            return try_launch_elementwise(program, dispatch_index, ctx, stream);
        }
        case KernelId::SPLIT: {
            auto fused = try_launch_attn_q(program, dispatch_index, dispatch_end, ctx, stream);
            if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched) return fused;
            return try_launch_elementwise(program, dispatch_index, ctx, stream);
        }
        case KernelId::SIGMOID: {
            auto combine = try_launch_moe_combine_sigmoid(program, dispatch_index,
                                                          dispatch_end, ctx, stream);
            if (!combine.ok() || combine.value().kind == OptimizedLaunchKind::Launched)
                return combine;
            if (ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
                dispatch_index + 2u < dispatch_end &&
                b.input_count == 1u && b.output_count == 1u) {
                const auto& mul = program.dispatches[dispatch_index + 1u];
                const auto& linear = program.dispatches[dispatch_index + 2u];
                if (mul.kernel_id == KernelId::MUL && mul.input_count == 2u && mul.output_count == 1u &&
                    mul.input_slots[1] == b.output_slots[0] &&
                    linear.kernel_id == KernelId::LINEAR_EXL3_INT8 && linear.input_count == 1u &&
                    linear.output_count == 1u && linear.input_slots[0] == mul.output_slots[0] &&
                    linear.weight_index < ctx.weight_count && ctx.weights &&
                    mxfp4_value_is_exclusive(program, b.output_slots[0], dispatch_index + 2u,
                                             program.dispatches.size()) &&
                    mxfp4_value_is_exclusive(program, mul.output_slots[0], dispatch_index + 3u,
                                             program.dispatches.size())) {
                    PhysicalElementwiseLaunch sigmoid{}, product{};
                    auto rs = resolve_elementwise_physical(program, b, ctx, sigmoid);
                    auto rm = resolve_elementwise_physical(program, mul, ctx, product);
                    if (!rs.ok()) return rs.status();
                    if (!rm.ok()) return rm.status();
                    const auto* sb = program.find_value(::shelf::runtime::ValueId{b.output_slots[0]});
                    const auto* mb = program.find_value(::shelf::runtime::ValueId{mul.output_slots[0]});
                    const auto& w = ctx.weights[linear.weight_index];
                    const uint32_t dense_min_rows = exl3_dense_min_rows_setting();
                    const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
                        product.rows, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
                    const bool rb32_w_ok = exl3_prefill_rb32_weight_ok(w);
                    const bool dense_w_ok =
                        !rb32_w_ok && exl3_prefill_dense_producer_ok(w, product.rows, ctx, layout);
                    if (rs.value() == PhysicalResolveStatus::Applicable &&
                        rm.value() == PhysicalResolveStatus::Applicable &&
                        sigmoid.profile == ElementwiseProfile::SigmoidBf16ToF32 &&
                        product.profile == ElementwiseProfile::MulF32F32ToBf16 &&
                        product.rows >= dense_min_rows && sigmoid.rows == product.rows &&
                        (rb32_w_ok || dense_w_ok) &&
                        sigmoid.features == w.cols && product.features == w.cols &&
                        (product.in0_stride % 4u) == 0u && (sigmoid.in0_stride % 4u) == 0u &&
                        (product.in0 & 15u) == 0u && (sigmoid.in0 & 7u) == 0u &&
                        sb && mb &&
                        (sb->storage == ::shelf::runtime::ValueStorage::WORKSPACE ||
                         sb->storage == ::shelf::runtime::ValueStorage::WORKSPACE_VIEW) &&
                        (mb->storage == ::shelf::runtime::ValueStorage::WORKSPACE ||
                         mb->storage == ::shelf::runtime::ValueStorage::WORKSPACE_VIEW) &&
                        layout.chunk_rows == product.rows) {
                        ::shelf::kernel::Exl3AttnProducer producer{
                            reinterpret_cast<const float*>(product.in0),
                            reinterpret_cast<const ::shelf::bf16_t*>(sigmoid.in0),
                            product.in0_stride, sigmoid.in0_stride};
                        auto result = try_launch_linear_exl3_mul24(
                            program, linear, ctx, stream, nullptr, nullptr, &producer);
                        if (!result.ok()) return result;
                        if (result.value().kind == OptimizedLaunchKind::Launched)
                            return OptimizedLaunchResult{OptimizedLaunchKind::Launched,
                                                         result.value().dispatch_count + 2u};
                    }
                }
            }
            if (ctx.value_trace == nullptr && ctx.layer_override_count == 0u &&
                ::shelf::runtime::is_target_execution_class(program.execution_class) &&
                program.execution_class != ::shelf::runtime::ExecutionClass::PREFILL &&
                ctx.num_prefill_requests == 0u && dispatch_index > 0u && dispatch_index + 2u < dispatch_end &&
                program.dispatches[dispatch_index - 1u].kernel_id == KernelId::PAGED_ATTENTION &&
                b.input_count == 1u && b.output_count == 1u) {
                const auto& attn = program.dispatches[dispatch_index - 1u];
                const auto& mul = program.dispatches[dispatch_index + 1u];
                const auto& linear = program.dispatches[dispatch_index + 2u];
                bool exclusive = attn.output_count == 1u && mul.kernel_id == KernelId::MUL &&
                    mul.input_count == 2u && mul.output_count == 1u && mul.input_slots[0] == attn.output_slots[0] &&
                    mul.input_slots[1] == b.output_slots[0] && linear.kernel_id == KernelId::LINEAR_EXL3_INT8 &&
                    linear.input_count == 1u && linear.output_count == 1u && linear.input_slots[0] == mul.output_slots[0] &&
                    linear.weight_index < ctx.weight_count && ctx.weights;
                for (size_t j = dispatch_index + 2u; exclusive && j < program.dispatches.size(); ++j)
                    for (uint32_t n = 0; n < program.dispatches[j].input_count; ++n)
                        if (program.dispatches[j].input_slots[n] == b.output_slots[0] ||
                            (j > dispatch_index + 2u && program.dispatches[j].input_slots[n] == mul.output_slots[0])) exclusive = false;
                if (exclusive) {
                    PhysicalElementwiseLaunch sigmoid{}, product{};
                    auto rs = resolve_elementwise_physical(program, b, ctx, sigmoid);
                    auto rm = resolve_elementwise_physical(program, mul, ctx, product);
                    if (!rs.ok()) return rs.status();
                    if (!rm.ok()) return rm.status();
                    auto linear_out = resolve_host_value(program, ::shelf::runtime::ValueId{linear.output_slots[0]}, ctx);
                    auto gate = resolve_host_value(program, ::shelf::runtime::ValueId{b.input_slots[0]}, ctx);
                    const auto* sb = program.find_value(::shelf::runtime::ValueId{b.output_slots[0]});
                    const auto* mb = program.find_value(::shelf::runtime::ValueId{mul.output_slots[0]});
                    const auto& w = ctx.weights[linear.weight_index];
                    const auto layout = ::shelf::kernel::exl3_detail::mul24::make_workspace_layout(
                        product.rows, w.rows, w.cols, ctx.exl3_xrot_bytes, ctx.exl3_accum_bytes, ctx.exl3_dense_bytes);
                    const auto disjoint = [](uint64_t a, size_t an, uint64_t x, size_t xn) {
                        return a + an <= x || x + xn <= a;
                    };
                    const size_t sig_bytes = ((size_t(sigmoid.rows - 1u) * sigmoid.out0_stride) + sigmoid.features) * 4u;
                    const size_t attn_bytes = ((size_t(product.rows - 1u) * product.in0_stride) + product.features) * 4u;
                    const uint32_t max_attn_rows =
                        (ctx.num_prefill_requests == 0u) ? 64u : 16u;
                    if (rs.value() == PhysicalResolveStatus::Applicable && rm.value() == PhysicalResolveStatus::Applicable &&
                        sigmoid.profile == ElementwiseProfile::SigmoidBf16ToF32 &&
                        product.profile == ElementwiseProfile::MulF32F32ToBf16 &&
                        product.rows >= 1u && product.rows <= max_attn_rows && sigmoid.rows == product.rows &&
                         sigmoid.features == w.cols && product.features == w.cols &&
                        disjoint(sigmoid.out0, sig_bytes, product.in0, attn_bytes) &&
                        gate.ok() && linear_out.ok() && gate.value().row_domain == linear_out.value().row_domain &&
                        sb && mb && sb->storage == ::shelf::runtime::ValueStorage::WORKSPACE &&
                        mb->storage == ::shelf::runtime::ValueStorage::WORKSPACE &&
                         (((w.rows == 5120u || w.rows == 2560u) && w.cols == 6144u) ||
                          (w.rows == 6656u && w.cols == 4096u) ||
                          (w.rows == 2560u && (w.cols == 3072u || w.cols == 1536u))) &&
                         (!ctx.tp_peer_armed || linear.output_slots[0] != ctx.tp_peer_value) &&
                         w.k_padded == w.cols &&
                         w.format == ::shelf::quantization::WeightFormat::Exl3Mul24 &&
                         (w.exl3_rate_blocks() || (w.payload.exl3.ka >= 2u && w.payload.exl3.ka <= 4u)) &&
                        w.experts == 1u && !w.has_exl3_linear_dense2b() &&
                        w.payload.exl3.codes && w.payload.exl3.suh && w.payload.exl3.svh &&
                        (!w.payload.exl3.half_rate || (w.payload.exl3.ka >= 2u && w.payload.exl3.ka <= 4u)) &&
                        !w.output_col_total && !w.output_col_offset && layout.chunk_rows == product.rows) {
                        ::shelf::kernel::Exl3AttnProducer producer{reinterpret_cast<const float*>(product.in0),
                             reinterpret_cast<const ::shelf::bf16_t*>(sigmoid.in0), product.in0_stride,
                             sigmoid.in0_stride};
                        auto result = try_launch_linear_exl3_with_boundary(program, dispatch_index + 2u, dispatch_end, ctx, stream, nullptr, nullptr, &producer);
                        if (!result.ok()) return result;
                        if (result.value().kind == OptimizedLaunchKind::Launched)
                            return OptimizedLaunchResult{OptimizedLaunchKind::Launched, result.value().dispatch_count + 2u};
                    }
                }
            }
            return try_launch_elementwise(program, dispatch_index, ctx, stream);
        }
        case KernelId::RESIDUAL_ADD: {
            auto fp8 = try_launch_fp8_residual_norm_quantize(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!fp8.ok() || fp8.value().kind == OptimizedLaunchKind::Launched) return fp8;
            auto mxfp4 = try_launch_mxfp4_residual_norm_quantize(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!mxfp4.ok() || mxfp4.value().kind == OptimizedLaunchKind::Launched)
                return mxfp4;
            auto exl3_res_norm = try_launch_exl3_norm_prefill_multi(
                program, dispatch_index, dispatch_end, ctx, stream, true);
            if (!exl3_res_norm.ok() || exl3_res_norm.value().kind == OptimizedLaunchKind::Launched)
                return exl3_res_norm;
            if (dispatch_index + 2u < dispatch_end &&
                program.dispatches[dispatch_index + 1u].kernel_id == KernelId::RMS_NORM &&
                program.dispatches[dispatch_index + 2u].kernel_id == KernelId::LINEAR_EXL3_INT8) {
                auto projected = try_launch_exl3_projection(program, dispatch_index + 2u, dispatch_end, ctx, stream, &b);
                if (!projected.ok()) return projected;
                if (projected.value().kind == OptimizedLaunchKind::Launched)
                    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, projected.value().dispatch_count + 2u};
            }
            auto fused = try_launch_boundary_i1(program, dispatch_index, dispatch_end, ctx, stream);
            if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched) return fused;
            return try_launch_elementwise(program, dispatch_index, ctx, stream);
        }
        case KernelId::SILU: {
            auto hc_up = try_launch_silu_linear_hyper_up_mix(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!hc_up.ok() || hc_up.value().kind == OptimizedLaunchKind::Launched) return hc_up;
            return try_launch_elementwise(program, dispatch_index, ctx, stream);
        }
        case KernelId::MUL:
        case KernelId::SCALE:
        case KernelId::CONCAT:
            return try_launch_elementwise(program, dispatch_index, ctx, stream);
        case KernelId::KV_APPEND:
            return try_launch_kv_append(program, dispatch_index, ctx, stream);
        case KernelId::PAGED_ATTENTION:
            return try_launch_paged_attention(program, dispatch_index, ctx, stream);
        case KernelId::STATEFUL_CAUSAL_CONV1D: {
            auto gdn_fused = try_launch_gdn_conv1d_silu_qk_fused(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!gdn_fused.ok() || gdn_fused.value().kind == OptimizedLaunchKind::Launched)
                return gdn_fused;
            return try_launch_gdn_conv1d(program, dispatch_index, ctx, stream);
        }
        case KernelId::GDN_RECURRENCE:
            return try_launch_gdn_recurrence(program, dispatch_index, ctx, stream);
        case KernelId::HYPER_MIX:
            return try_launch_hyper_mix(program, b, ctx, stream);
        case KernelId::HYPER_INJECT:
            return try_launch_hyper_inject(program, b, ctx, stream);
        case KernelId::HYPER_APPLY: {
            auto fused = try_launch_hyper_apply_rmsnorm(
                program, dispatch_index, dispatch_end, ctx, stream);
            if (!fused.ok() || fused.value().kind == OptimizedLaunchKind::Launched)
                return fused;
            return try_launch_hyper_apply(program, b, ctx, stream);
        }
        case KernelId::MEAN_STREAMS:
            return try_launch_mean_streams(program, b, ctx, stream);
        case KernelId::PLE_STREAM_DOT:
            return try_launch_ple_stream_dot(program, b, ctx, stream);
        case KernelId::REPEAT_STREAMS:
            return try_launch_repeat_streams(program, b, ctx, stream);
        case KernelId::PLE_GATE:
            return try_launch_ple_gate(program, b, ctx, stream);
        case KernelId::PLE_BROADCAST_MUL:
            return try_launch_ple_broadcast_mul(program, b, ctx, stream);
        case KernelId::PLE_CONV:
            return try_launch_ple_conv(program, b, ctx, stream);
        case KernelId::QSA_KEY_CACHE:
            return try_launch_qsa_key_cache(program, b, ctx, stream);
        case KernelId::QSA_SELECT:
            return try_launch_qsa_select(program, b, ctx, stream);
        case KernelId::QSA_ROPE:
            return try_launch_qsa_rope(program, b, ctx, stream);
        case KernelId::LOOPED_WORKSPACE_ENTRY:
            return try_launch_looped_workspace_entry(program, b, ctx, stream);
        case KernelId::LOOPED_CROSS_PASS_MIXER:
            return try_launch_looped_cross_pass_mixer(program, b, ctx, stream);
        case KernelId::LOOPED_LORA_ADD:
            return try_launch_looped_lora_add(program, b, ctx, stream);
        case KernelId::LOOPED_CD_HIDDEN:
            return try_launch_looped_cd_hidden(program, b, ctx, stream);
        default:
            return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    }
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

}
