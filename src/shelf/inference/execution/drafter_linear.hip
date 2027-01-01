#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/inference/execution/drafter_linear.h>
#include <shelf/inference/execution/selectors/linear_selector.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/kernels/optimized/linear/srd.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>
#include <algorithm>

namespace shelf::execution {

namespace {

void fill_srd_linear_params(
    const weights::MatrixWeight& w,
    const void* input,
    uint32_t input_stride,
    bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    LinearWorkspace& workspace,
    bool need_tmp,
    kernel::SrdLinearParams& params) noexcept {
    params = kernel::SrdLinearParams{};
    params.input = input;
    params.codes = w.codes.ndim() != 0u ? w.codes.data<void>() : nullptr;
    params.dense_codes = w.srd_dense_codes.ndim() != 0u ? w.srd_dense_codes.data<void>() : nullptr;
    params.scales = w.scales.ndim() != 0u ? w.scales.data<uint16_t>() : nullptr;
    params.su = w.srd_su.ndim() != 0u ? w.srd_su.data<uint16_t>() : nullptr;
    params.sv = w.srd_sv.ndim() != 0u ? w.srd_sv.data<uint16_t>() : nullptr;
    params.act_mu = w.srd_act_mu.ndim() != 0u ? w.srd_act_mu.data<float>() : nullptr;
    params.mean_bias = w.srd_mean_bias.ndim() != 0u ? w.srd_mean_bias.data<float>() : nullptr;
    params.row_perm = w.srd_row_perm.ndim() != 0u ? w.srd_row_perm.data<int32_t>() : nullptr;
    params.tp_biased = w.srd_tp_biased.ndim() != 0u ? w.srd_tp_biased.data<int32_t>() : nullptr;
    params.output = output;
    params.x_q_scratch = workspace.codes.data<int8_t>();
    params.scale_a_scratch = workspace.scales.data<float>();
    params.tmp_accum_scratch = need_tmp ? workspace.accum.data<float>() : nullptr;
    params.rows = rows;
    params.out_features = w.rows;
    params.in_features = w.cols;
    params.dense_rows = w.srd_dense_rows;
    params.had_k = w.srd_had_k;
    params.had_n = w.srd_had_n;
    params.dmode = w.srd_dmode;
    params.trellis_version = w.srd_trellis_version;
    params.trellis_base_bits = w.srd_base_bits;
    params.trellis_mid_rows = w.srd_mid_rows;
    params.trellis_base_rows = w.srd_base_rows;
    params.two_pass_h128 = w.srd_two_pass_h128;
    params.input_row_stride = input_stride;
    params.output_row_stride = output_stride;
    params.output_dtype = kernel::SrdOutputDType::BF16;
}

bool srd_linear_needs_tmp(const weights::MatrixWeight& w, uint32_t rows) noexcept {
    if (w.srd_trellis_version == 0u && w.srd_had_n <= 16u) return false;
    if (w.srd_trellis_version == 3u && rows <= 32u &&
        (w.srd_had_n <= 1u || w.srd_had_n == 32u)) {
        return false;
    }
    return true;
}

}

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
    } else if (w.encoding == weights::MatrixEncoding::Srd) {
        if (w.k_padded != w.cols || !w.scales.ndim() || !w.srd_tp_biased.ndim())
            return Status::invalid_argument("drafter linear: invalid SRD layout", __FILE__, __LINE__);
        const bool need_tmp = srd_linear_needs_tmp(w, rows);
        if (need_tmp && (!workspace.accum.ndim() ||
                         workspace.accum.dim(0) < static_cast<std::size_t>(rows) * w.rows)) {
            return Status::insufficient_memory("drafter linear: SRD accum workspace", __FILE__, __LINE__);
        }
        kernel::SrdLinearParams params{};
        fill_srd_linear_params(w, input, input_stride, output, output_stride, rows,
                               workspace, need_tmp, params);
        err = kernel::launch_linear_srd(params, stream);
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

Status quantized_linear_exl3_multi(const weights::MatrixWeight* const* weights,
                                   bf16_t* const* outputs,
                                   const uint32_t* output_strides,
                                   uint32_t count,
                                   const bf16_t* input, uint32_t input_stride,
                                   uint32_t rows, LinearWorkspace& workspace,
                                   hipStream_t stream) {
    if (rows == 0u || count == 0u) return Status::make_ok();
    if (!weights || !outputs || !output_strides || !input || count > 4u)
        return Status::invalid_argument("drafter exl3 multi: invalid arguments", __FILE__, __LINE__);
    const uint32_t k = weights[0] ? weights[0]->cols : 0u;
    bool grouped_ok = rows <= 64u && k != 0u && (k % 128u) == 0u && input_stride >= k &&
                      workspace.codes.ndim() != 0u && workspace.scales.ndim() != 0u &&
                      workspace.accum.ndim() != 0u;
    bool any_custom = false;
    uint32_t base_bits = 0u;
    for (uint32_t i = 0u; i < count && grouped_ok; ++i) {
        const auto* w = weights[i];
        if (!w || !outputs[i] || w->encoding != weights::MatrixEncoding::Exl3 ||
            w->quant_spec != quantization::QuantSpecId::EXL3_MUL24_INT8_V1 ||
            w->cols != k || w->k_padded != k || w->rows == 0u || (w->rows % 128u) != 0u ||
            output_strides[i] < w->rows || (output_strides[i] % 4u) != 0u ||
            !w->codes.ndim() || !w->exl3_suh.ndim() || !w->exl3_svh.ndim()) {
            grouped_ok = false;
            break;
        }
        const bool custom = w->exl3_rate_blocks.ndim() != 0u || w->exl3_half ||
                            (w->exl3_ka != 4u && w->exl3_ka != 5u && w->exl3_ka != 6u && w->exl3_ka != 8u);
        if (custom) any_custom = true;
        if (i == 0u) base_bits = w->exl3_ka;
        else if (w->exl3_ka != base_bits) any_custom = true;
    }
    if (grouped_ok && any_custom && rows > 16u) grouped_ok = false;
    const auto layout = runtime::Int8ActivationWorkspaceLayout::make(k, rows);
    const std::size_t codes_stride = (layout.codes_bytes() + 127u) & ~std::size_t{127u};
    const std::size_t scales_stride = ((layout.scales_bytes() / sizeof(float)) + 31u) & ~std::size_t{31u};
    if (grouped_ok) {
        if (workspace.codes.dim(0) < codes_stride * count ||
            workspace.scales.dim(0) < scales_stride * count) {
            grouped_ok = false;
        }
    }
    if (grouped_ok) {
        kernel::PlamoExl3ProjectionGroup group{};
        kernel::PlamoExl3ProjectionRates rates{};
        group.input = input;
        group.rows = rows;
        group.k = k;
        group.input_stride = input_stride;
        group.scale_stride_bytes = layout.scale_row_stride_bytes;
        group.count = count;
        const std::size_t accum_cap = workspace.accum.dim(0);
        std::size_t accum_off = 0u;
        for (uint32_t i = 0u; i < count; ++i) {
            const auto& w = *weights[i];
            const std::size_t rem_elems = accum_cap > accum_off ? (accum_cap - accum_off) : 0u;
            const uint32_t max_scratch_rows = static_cast<uint32_t>(rem_elems / w.rows);
            if (max_scratch_rows < rows) {
                grouped_ok = false;
                break;
            }
            const uint32_t splits = kernel::exl3_mul24_gemm_splits(rows, w.rows, k, max_scratch_rows);
            auto& p = group.p[i];
            p.trellis = w.codes.data<uint16_t>();
            p.suh = w.exl3_suh.data<uint16_t>();
            p.svh = w.exl3_svh.data<uint16_t>();
            p.codes = workspace.codes.data<int8_t>() + codes_stride * i;
            p.scales = workspace.scales.data<float>() + scales_stride * i;
            p.yprime = workspace.accum.data<float>() + accum_off;
            p.out = outputs[i];
            p.n = w.rows;
            p.splits = splits;
            p.out_stride = output_strides[i];
            accum_off += static_cast<std::size_t>(splits) * rows * w.rows;
            if (w.exl3_rate_blocks.ndim() != 0u) {
                rates.rate_blocks[i] = w.exl3_rate_blocks.data<::shelf::quantization::exl3::RateBlock>();
            } else {
                rates.rate_x2[i] = static_cast<uint8_t>(w.exl3_ka * 2u + (w.exl3_half ? 1u : 0u));
            }
        }
        if (grouped_ok) {
            const uint32_t bits = base_bits != 0u ? base_bits : 4u;
            const hipError_t err = kernel::launch_plamo_exl3_projection(
                group, bits, stream, nullptr, false, false, nullptr, 0u, &rates);
            if (err != hipSuccess)
                return Status::hip_error("drafter exl3 multi launch", hipGetErrorString(err), __FILE__, __LINE__);
            return Status::make_ok();
        }
    }
    for (uint32_t i = 0u; i < count; ++i) {
        if (!weights[i] || !outputs[i])
            return Status::invalid_argument("drafter exl3 multi: invalid arguments", __FILE__, __LINE__);
        Status st = quantized_linear(*weights[i], input, input_stride, outputs[i],
                                     output_strides[i], rows, workspace, stream);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

Status quantized_linear_exl3_swiglu_down(const weights::MatrixWeight& w,
                                         const bf16_t* gate, uint32_t gate_stride,
                                         const bf16_t* up, uint32_t up_stride,
                                         bf16_t* output, uint32_t output_stride,
                                         uint32_t rows, LinearWorkspace& workspace,
                                         hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (!gate || !up || !output || gate_stride < w.cols || up_stride < w.cols ||
        (gate_stride % 4u) != 0u || (up_stride % 4u) != 0u || output_stride < w.rows ||
        w.encoding != weights::MatrixEncoding::Exl3 ||
        w.quant_spec != quantization::QuantSpecId::EXL3_MUL24_INT8_V1 ||
        w.k_padded != w.cols || (w.cols % 128u) != 0u || (w.rows % 128u) != 0u ||
        !w.codes.ndim() || !w.exl3_suh.ndim() || !w.exl3_svh.ndim() ||
        !workspace.codes.ndim() || !workspace.scales.ndim() || !workspace.accum.ndim())
        return Status::invalid_argument("drafter exl3 swiglu down: invalid arguments", __FILE__, __LINE__);
    const auto layout = runtime::Int8ActivationWorkspaceLayout::make(w.k_padded, rows);
    const uint32_t scratch_rows = static_cast<uint32_t>(workspace.accum.dim(0) / w.rows);
    if (workspace.codes.dim(0) < layout.codes_bytes() ||
        workspace.scales.dim(0) * sizeof(float) < layout.scales_bytes() ||
        scratch_rows < rows)
        return Status::insufficient_memory("drafter exl3 swiglu down: workspace", __FILE__, __LINE__);
    const uint32_t splits = kernel::exl3_mul24_gemm_splits(rows, w.rows, w.cols, scratch_rows);
    auto* codes = workspace.codes.data<int8_t>();
    auto* scales = workspace.scales.data<float>();
    hipError_t err = kernel::launch_exl3_swiglu_rotate_quantize_f4(
        gate, gate_stride, up, up_stride, w.exl3_suh.data<uint16_t>(),
        codes, scales, rows, w.cols, layout.code_row_stride_bytes,
        layout.scale_row_stride_bytes, false, stream);
    if (err == hipSuccess) {
        err = kernel::launch_exl3_mul24_gemm(
            codes, scales, layout.code_row_stride_bytes, layout.scale_row_stride_bytes,
            w.codes.data<uint16_t>(), w.exl3_ka, workspace.accum.data<float>(),
            rows, w.rows, w.cols, splits, stream, nullptr, w.exl3_half,
            w.exl3_rate_blocks.ndim() ? w.exl3_rate_blocks.data<::shelf::quantization::exl3::RateBlock>() : nullptr);
    }
    if (err == hipSuccess) {
        err = kernel::launch_exl3_mul24_rotate_out(
            workspace.accum.data<float>(), w.exl3_svh.data<uint16_t>(), output,
            kernel::Exl3OutputDType::BF16, rows, w.rows, output_stride, splits, stream);
    }
    if (err != hipSuccess)
        return Status::hip_error("drafter exl3 swiglu down launch", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

Status quantized_linear_srd_multi(const weights::MatrixWeight* const* weights,
                                  bf16_t* const* outputs,
                                  const uint32_t* output_strides,
                                  uint32_t count,
                                  bool shared_su,
                                  const bf16_t* input, uint32_t input_stride,
                                  uint32_t rows, LinearWorkspace& workspace,
                                  hipStream_t stream) {
    if (rows == 0u || count == 0u) return Status::make_ok();
    if (!weights || !outputs || !output_strides || !input || count > 4u)
        return Status::invalid_argument("drafter srd multi: invalid arguments", __FILE__, __LINE__);
    if (!shared_su || count < 2u || !weights[0]) {
        for (uint32_t i = 0u; i < count; ++i) {
            if (!weights[i] || !outputs[i])
                return Status::invalid_argument("drafter srd multi: null target", __FILE__, __LINE__);
            Status st = quantized_linear(*weights[i], input, input_stride, outputs[i],
                                         output_strides[i], rows, workspace, stream);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    }

    const auto& w0 = *weights[0];
    const uint32_t k = w0.cols;
    const auto layout = runtime::Int8ActivationWorkspaceLayout::make(k, rows);
    if (!workspace.codes.ndim() || !workspace.scales.ndim() ||
        workspace.codes.dim(0) < layout.codes_bytes() ||
        workspace.scales.dim(0) * sizeof(float) < layout.scales_bytes()) {
        return Status::insufficient_memory("drafter srd multi: activation workspace", __FILE__, __LINE__);
    }

    bool can_prequant =
        w0.encoding == weights::MatrixEncoding::Srd && w0.k_padded == k &&
        input_stride >= k && w0.scales.ndim() != 0u && w0.srd_tp_biased.ndim() != 0u;
    bool can_multi_gemm =
        can_prequant && rows <= 32u && w0.srd_trellis_version == 3u &&
        (w0.srd_base_bits == 3u || w0.srd_base_bits == 4u);

    for (uint32_t i = 0u; i < count && can_prequant; ++i) {
        const auto* w = weights[i];
        if (!w || !outputs[i] || w->encoding != weights::MatrixEncoding::Srd ||
            w->cols != k || w->k_padded != k || w->srd_had_k != w0.srd_had_k ||
            w->srd_two_pass_h128 != w0.srd_two_pass_h128 ||
            w->srd_act_mu.ndim() != 0u || output_strides[i] < w->rows ||
            !w->scales.ndim() || !w->srd_tp_biased.ndim()) {
            can_prequant = false;
            can_multi_gemm = false;
            break;
        }
        if (can_multi_gemm) {
            if (w->srd_trellis_version != 3u || w->srd_base_bits != w0.srd_base_bits ||
                (w->rows & 31u) != 0u || (w->srd_had_n != 32u && w->srd_had_n > 1u) ||
                !w->codes.ndim() || w->srd_tp_biased.data<void>() != w0.srd_tp_biased.data<void>()) {
                can_multi_gemm = false;
            }
        }
    }

    if (!can_prequant) {
        for (uint32_t i = 0u; i < count; ++i) {
            Status st = quantized_linear(*weights[i], input, input_stride, outputs[i],
                                         output_strides[i], rows, workspace, stream);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    }

    kernel::SrdLinearParams qparams{};
    fill_srd_linear_params(w0, input, input_stride, outputs[0], output_strides[0], rows,
                           workspace, false, qparams);
    hipError_t err = kernel::launch_srd_input_rotate_quant(qparams, stream);
    if (err != hipSuccess) {
        return Status::hip_error("drafter srd multi quant launch", hipGetErrorString(err), __FILE__, __LINE__);
    }

    if (can_multi_gemm) {
        kernel::SrdtV3DecodeMultiParams mp{};
        mp.x_q = workspace.codes.data<int8_t>();
        mp.scale_a = workspace.scales.data<float>();
        mp.tp_biased = w0.srd_tp_biased.data<int32_t>();
        mp.rows = rows;
        mp.in_features = k;
        mp.base_bits = w0.srd_base_bits;
        mp.proj_count = count;
        for (uint32_t i = 0u; i < count; ++i) {
            const auto& w = *weights[i];
            mp.projs[i].codes = w.codes.data<void>();
            mp.projs[i].scales = w.scales.data<uint16_t>();
            mp.projs[i].sv = w.srd_sv.ndim() != 0u ? w.srd_sv.data<uint16_t>() : nullptr;
            mp.projs[i].mean_bias = w.srd_mean_bias.ndim() != 0u ? w.srd_mean_bias.data<float>() : nullptr;
            mp.projs[i].row_perm = w.srd_row_perm.ndim() != 0u ? w.srd_row_perm.data<int32_t>() : nullptr;
            mp.projs[i].output = outputs[i];
            mp.projs[i].out_features = w.rows;
            mp.projs[i].dense_rows = w.srd_dense_rows;
            mp.projs[i].mid_rows = w.srd_mid_rows;
            mp.projs[i].base_rows = w.srd_base_rows;
            mp.projs[i].had_n = w.srd_had_n;
            mp.projs[i].output_row_stride = output_strides[i];
            mp.projs[i].output_dtype = kernel::SrdOutputDType::BF16;
        }
        err = kernel::launch_srdt_v3_decode_multi(mp, stream);
        if (err != hipSuccess) {
            return Status::hip_error("drafter srd multi gemm launch", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    for (uint32_t i = 0u; i < count; ++i) {
        const auto& w = *weights[i];
        const bool need_tmp = srd_linear_needs_tmp(w, rows);
        if (need_tmp && (!workspace.accum.ndim() ||
                         workspace.accum.dim(0) < static_cast<std::size_t>(rows) * w.rows)) {
            return Status::insufficient_memory("drafter srd multi: accum workspace", __FILE__, __LINE__);
        }
        kernel::SrdLinearParams lparams{};
        fill_srd_linear_params(w, input, input_stride, outputs[i], output_strides[i], rows,
                               workspace, need_tmp, lparams);
        lparams.skip_input_quant = true;
        err = kernel::launch_linear_srd(lparams, stream);
        if (err != hipSuccess) {
            return Status::hip_error("drafter srd prequant linear launch", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Status quantized_linear_srd_swiglu_down(const weights::MatrixWeight& w,
                                        const bf16_t* gate, uint32_t gate_stride,
                                        const bf16_t* up, uint32_t up_stride,
                                        bf16_t* output, uint32_t output_stride,
                                        uint32_t rows, LinearWorkspace& workspace,
                                        hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (!gate || !up || !output || gate_stride < w.cols || up_stride < w.cols ||
        (gate_stride % 4u) != 0u || (up_stride % 4u) != 0u || output_stride < w.rows ||
        w.encoding != weights::MatrixEncoding::Srd || w.k_padded != w.cols ||
        !w.scales.ndim() || !w.srd_tp_biased.ndim() ||
        !workspace.codes.ndim() || !workspace.scales.ndim()) {
        return Status::invalid_argument("drafter srd swiglu down: invalid arguments", __FILE__, __LINE__);
    }
    const auto layout = runtime::Int8ActivationWorkspaceLayout::make(w.k_padded, rows);
    const bool need_tmp = srd_linear_needs_tmp(w, rows);
    if (workspace.codes.dim(0) < layout.codes_bytes() ||
        workspace.scales.dim(0) * sizeof(float) < layout.scales_bytes() ||
        (need_tmp && (!workspace.accum.ndim() ||
                      workspace.accum.dim(0) < static_cast<std::size_t>(rows) * w.rows))) {
        return Status::insufficient_memory("drafter srd swiglu down: workspace", __FILE__, __LINE__);
    }
    kernel::SrdLinearParams params{};
    fill_srd_linear_params(w, gate, gate_stride, output, output_stride, rows,
                           workspace, need_tmp, params);
    params.swiglu_up = up;
    params.swiglu_up_row_stride = up_stride;
    params.swiglu_bf16_intermediate = false;
    params.input_mode = kernel::SrdInputMode::Swiglu;
    const hipError_t err = kernel::launch_linear_srd(params, stream);
    if (err != hipSuccess) {
        return Status::hip_error("drafter srd swiglu down launch", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}
