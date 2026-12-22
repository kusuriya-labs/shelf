#include <shelf/inference/execution/hyper_connection_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/optimized/linear/config.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/arch/hyper_connection/mean_streams.h>

#include <cstdlib>

namespace shelf::execution {

using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueRowDomain;

namespace {

Status bad(const char* msg) {
    return Status::invalid_state(msg, __FILE__, __LINE__);
}

bool bf16_spans_disjoint(const void* a, uint32_t a_stride, uint32_t a_features,
                         const void* b, uint32_t b_stride, uint32_t b_features,
                         uint32_t rows) noexcept {
    const uint64_t pa = reinterpret_cast<uintptr_t>(a);
    const uint64_t pb = reinterpret_cast<uintptr_t>(b);
    const uint64_t ba =
        (static_cast<uint64_t>(rows - 1u) * a_stride + a_features) * sizeof(uint16_t);
    const uint64_t bb =
        (static_cast<uint64_t>(rows - 1u) * b_stride + b_features) * sizeof(uint16_t);
    return pa + ba <= pb || pb + bb <= pa;
}

bool byte_spans_disjoint(const void* a, uint64_t a_bytes,
                         const void* b, uint64_t b_bytes) noexcept {
    if (a == nullptr || b == nullptr || a_bytes == 0u || b_bytes == 0u) return true;
    const uint64_t pa = reinterpret_cast<uintptr_t>(a);
    const uint64_t pb = reinterpret_cast<uintptr_t>(b);
    return pa + a_bytes <= pb || pb + b_bytes <= pa;
}

}  // namespace

Status direct_hyper_mix(
    const ::shelf::bf16_t* gate,
    uint32_t gate_stride,
    const ::shelf::bf16_t* normed,
    uint32_t normed_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    bool sigmoid_gate,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (gate == nullptr || normed == nullptr || output == nullptr || hc == 0u || hidden == 0u) {
        return bad("direct hyper mix: invalid arguments");
    }
    ::shelf::kernel::HyperMixArgs args;
    args.gate = gate;
    args.normed = normed;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.gate_stride = gate_stride;
    args.normed_stride = normed_stride;
    args.output_stride = output_stride;
    args.sigmoid_gate = sigmoid_gate ? 1u : 0u;
    const hipError_t error = ::shelf::kernel::launch_hyper_mix(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct hyper mix launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_hyper_inject(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    float scale,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (input == nullptr || output == nullptr || hc == 0u) {
        return bad("direct hyper inject: invalid arguments");
    }
    ::shelf::kernel::HyperInjectArgs args;
    args.input = input;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.input_stride = input_stride;
    args.output_stride = output_stride;
    args.scale = scale;
    args.inverse_hc = 1.0f / static_cast<float>(hc);
    const hipError_t error = ::shelf::kernel::launch_hyper_inject(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct hyper inject launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_mean_streams(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (input == nullptr || output == nullptr || hc == 0u || hidden == 0u) {
        return bad("direct mean streams: invalid arguments");
    }
    ::shelf::kernel::MeanStreamsArgs args;
    args.input = input;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.input_stride = input_stride;
    args.output_stride = output_stride;
    const hipError_t error = ::shelf::kernel::launch_mean_streams_bf16(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct mean streams launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_hyper_apply(
    const ::shelf::bf16_t* raw,
    uint32_t raw_stride,
    const ::shelf::bf16_t* y,
    uint32_t y_stride,
    const ::shelf::bf16_t* injection,
    uint32_t injection_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    uint32_t cvec_layer,
    const HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (raw == nullptr || y == nullptr || injection == nullptr || output == nullptr ||
        hc == 0u || hidden == 0u) {
        return bad("direct hyper apply: invalid arguments");
    }
    ::shelf::kernel::HyperApplyArgs args;
    args.raw = raw;
    args.y = y;
    args.injection = injection;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.raw_stride = raw_stride;
    args.y_stride = y_stride;
    args.injection_stride = injection_stride;
    args.output_stride = output_stride;
    const hipError_t error = ::shelf::kernel::launch_hyper_apply(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct hyper apply launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    if (cvec_layer != UINT32_MAX && ctx.cvec.covers(cvec_layer, hidden)) {
        const float s_l = ctx.cvec.host_scales[cvec_layer];
        const hipError_t cerr = ::shelf::kernel::launch_cvec_project_bf16(
            output, rows, hc, hidden, output_stride,
            ctx.cvec.dirs + static_cast<size_t>(cvec_layer) * hidden, s_l, stream);
        if (cerr != hipSuccess) {
            return Status::hip_error("direct cvec project launch", hipGetErrorString(cerr),
                                     __FILE__, __LINE__);
        }
        record_physical_launch(1u);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Result<bool> direct_hyper_read_fused(
    const ::shelf::bf16_t* raw_or_null,
    uint32_t raw_stride,
    ::shelf::bf16_t* normed,
    uint32_t normed_stride,
    ::shelf::bf16_t* down_act_scratch,
    uint32_t down_act_stride,
    ::shelf::bf16_t* mixed_out,
    uint32_t mixed_stride,
    ::shelf::bf16_t* inject_out,
    uint32_t inject_stride,
    uint32_t rows,
    const DirectHyperMixSiteParams& site,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.hc_work == nullptr || ctx.hc_stream != stream ||
        rows == 0u || rows > 16u) {
        return false;
    }
    const uint32_t hc = site.hc;
    const uint32_t hidden = site.hidden;
    if (hc != 4u || hidden == 0u || (hidden & 31u) != 0u) return false;
    const uint64_t width64 = static_cast<uint64_t>(hc) * hidden;
    if (width64 > UINT32_MAX || (width64 & 127u) != 0u) return false;
    const uint32_t width = static_cast<uint32_t>(width64);
    if (site.w_down == nullptr || site.w_up == nullptr ||
        normed == nullptr || down_act_scratch == nullptr || mixed_out == nullptr) {
        return false;
    }
    const auto& e_down = *site.w_down;
    const auto& e_up = *site.w_up;
    if (!e_down.prefill_w8a8 || !e_up.prefill_w8a8 ||
        e_down.format != ::shelf::quantization::WeightFormat::Int8W32 ||
        e_up.format != ::shelf::quantization::WeightFormat::Int8W32) {
        return false;
    }
    const uint32_t lowrank = e_down.rows;
    if (lowrank == 0u || (lowrank & 31u) != 0u || e_down.cols != width ||
        e_down.k_padded != width || e_down.output_col_offset != 0u ||
        e_down.output_col_total != 0u || e_down.payload.block.codes == nullptr ||
        e_down.payload.block.scales == nullptr) {
        return false;
    }
    if (e_up.rows != width || e_up.cols != lowrank || e_up.k_padded != lowrank ||
        e_up.output_col_offset != 0u || e_up.output_col_total != 0u ||
        e_up.payload.block.codes == nullptr || e_up.payload.block.scales == nullptr) {
        return false;
    }
    const uint64_t normed_bytes =
        (static_cast<uint64_t>(rows - 1u) * normed_stride + width) * 2ull;
    const uint64_t out_bytes =
        (static_cast<uint64_t>(rows - 1u) * mixed_stride + hidden) * 2ull;
    const uint64_t act_bytes =
        (static_cast<uint64_t>(rows - 1u) * down_act_stride + lowrank) * 2ull;
    if (!byte_spans_disjoint(mixed_out, out_bytes, normed, normed_bytes) ||
        !byte_spans_disjoint(down_act_scratch, act_bytes, normed, normed_bytes) ||
        !byte_spans_disjoint(down_act_scratch, act_bytes, mixed_out, out_bytes)) {
        return false;
    }

    ::shelf::kernel::HyperReadFusedArgs args{};
    args.work = ctx.hc_work;
    args.normed = normed;
    args.down_codes = e_down.payload.block.codes;
    args.down_scales = e_down.payload.block.scales;
    args.down_act = down_act_scratch;
    args.up_codes = e_up.payload.block.codes;
    args.up_scales = e_up.payload.block.scales;
    args.output = mixed_out;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.lowrank = lowrank;
    args.normed_stride = normed_stride;
    args.down_act_stride = down_act_stride;
    args.output_stride = mixed_stride;
    args.silu_scale = 1.0f / static_cast<float>(hc);
    args.sigmoid_gate = site.sigmoid_gate ? 1u : 0u;

    uint64_t raw_bytes = 0ull;
    if (raw_or_null != nullptr) {
        if (site.norm_weight == nullptr || raw_stride < width) return false;
        raw_bytes = (static_cast<uint64_t>(rows - 1u) * raw_stride + width) * 2ull;
        if (!byte_spans_disjoint(normed, normed_bytes, raw_or_null, raw_bytes) ||
            !byte_spans_disjoint(down_act_scratch, act_bytes, raw_or_null, raw_bytes) ||
            !byte_spans_disjoint(mixed_out, out_bytes, raw_or_null, raw_bytes)) {
            return false;
        }
        args.raw_input = raw_or_null;
        args.norm_weight = site.norm_weight;
        args.raw_stride = raw_stride;
        args.eps = site.eps;
    }
    if (site.with_inject) {
        if (site.w_inject == nullptr || inject_out == nullptr || inject_stride < hc) return false;
        const auto& e_inj = *site.w_inject;
        if (e_inj.format != ::shelf::quantization::WeightFormat::Bf16 ||
            e_inj.payload.bf16.data == nullptr || e_inj.rows != hc || e_inj.cols != width ||
            e_inj.output_col_offset != 0u || e_inj.output_col_total != 0u) {
            return false;
        }
        const uint64_t inj_bytes =
            (static_cast<uint64_t>(rows - 1u) * inject_stride + hc) * 2ull;
        if (!byte_spans_disjoint(inject_out, inj_bytes, normed, normed_bytes) ||
            !byte_spans_disjoint(inject_out, inj_bytes, down_act_scratch, act_bytes) ||
            !byte_spans_disjoint(inject_out, inj_bytes, mixed_out, out_bytes) ||
            (raw_or_null != nullptr &&
             !byte_spans_disjoint(inject_out, inj_bytes, raw_or_null, raw_bytes))) {
            return false;
        }
        args.inject_weight = e_inj.payload.bf16.data;
        args.injection = inject_out;
        args.injection_stride = inject_stride;
        args.inject_scale = 2.0f;
        args.inject_inv_hc = 1.0f / static_cast<float>(hc);
    }
    if (!::shelf::kernel::hyper_read_fused_eligible(args)) return false;
    const hipError_t herr =
        ::shelf::kernel::launch_hyper_read_fused_int8_w32(args, stream, true);
    if (herr == hipErrorNotSupported) return false;
    if (herr != hipSuccess) {
        return Status::hip_error("direct hyper read fused launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return true;
}

Result<bool> direct_rmsnorm_linear_int8_w32_w8a8(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    const ::shelf::bf16_t* norm_weight,
    ::shelf::bf16_t* norm_out,
    uint32_t norm_out_stride,
    const ::shelf::runtime::WeightSlot& e,
    ::shelf::bf16_t* down_out,
    uint32_t down_out_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    float eps,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        !::shelf::kernel::detail::device_supports_gfx12_wmma() ||
        rows <= 16u || hc == 0u || hidden == 0u || (hidden % 32u) != 0u) {
        return false;
    }
    const uint32_t width = hc * hidden;
    if (!e.prefill_w8a8 || e.format != ::shelf::quantization::WeightFormat::Int8W32 ||
        e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
        e.rows == 0u || e.cols != width || e.k_padded != width ||
        (reinterpret_cast<uintptr_t>(e.payload.block.codes) & 15u) != 0u ||
        input == nullptr || norm_weight == nullptr || norm_out == nullptr || down_out == nullptr ||
        input_stride < width || norm_out_stride < width || down_out_stride < e.rows) {
        return false;
    }
    const uint64_t codes_bytes = (static_cast<uint64_t>(rows) * width + 255ull) & ~255ull;
    const uint64_t scales_bytes = static_cast<uint64_t>(rows) * (width >> 5u) * sizeof(float);
    const uint64_t total_scratch = codes_bytes + scales_bytes;
    const uint64_t in_bytes = (static_cast<uint64_t>(rows - 1u) * input_stride + width) * 2ull;
    const uint64_t norm_bytes = (static_cast<uint64_t>(rows - 1u) * norm_out_stride + width) * 2ull;
    const uint64_t down_bytes =
        (static_cast<uint64_t>(rows - 1u) * down_out_stride + e.rows) * 2ull;
    if (!byte_spans_disjoint(down_out, down_bytes, norm_out, norm_bytes)) return false;

    uint8_t* scratch = nullptr;
    uint64_t scratch_cap = 0ull;
    const uint64_t split_offset = (total_scratch + 255ull) & ~255ull;
    const uint64_t max_split_bytes =
        ::shelf::kernel::int8_w32_splitk_workspace_bytes(rows, e.rows, e.cols);
    const void* cands[3] = {ctx.exl3_accum, ctx.exl3_dense, ctx.exl3_xrot};
    const uint64_t caps[3] = {ctx.exl3_accum_bytes, ctx.exl3_dense_bytes,
                              static_cast<uint64_t>(ctx.exl3_xrot_bytes)};
    const uint64_t full_scratch = max_split_bytes ? split_offset + max_split_bytes : total_scratch;
    for (uint64_t probe_bytes : {full_scratch, total_scratch}) {
        for (uint32_t ci = 0u; ci < 3u; ++ci) {
            if (cands[ci] == nullptr || caps[ci] < probe_bytes) continue;
            if ((reinterpret_cast<uintptr_t>(cands[ci]) & 15u) != 0u) continue;
            if (byte_spans_disjoint(cands[ci], probe_bytes, input, in_bytes) &&
                byte_spans_disjoint(cands[ci], probe_bytes, norm_out, norm_bytes) &&
                byte_spans_disjoint(cands[ci], probe_bytes, down_out, down_bytes)) {
                scratch = static_cast<uint8_t*>(const_cast<void*>(cands[ci]));
                scratch_cap = probe_bytes;
                break;
            }
        }
        if (scratch != nullptr || full_scratch == total_scratch) break;
    }
    if (scratch == nullptr) return false;

    float* scales_ptr = reinterpret_cast<float*>(scratch + codes_bytes);
    ::shelf::kernel::RmsNormQuantInt8G32Args rargs{};
    rargs.input = input;
    rargs.weight = norm_weight;
    rargs.norm_output = norm_out;
    rargs.quant_codes = scratch;
    rargs.quant_scales = scales_ptr;
    rargs.rows = rows;
    rargs.hc = hc;
    rargs.hidden = hidden;
    rargs.input_stride = input_stride;
    rargs.norm_output_stride = norm_out_stride;
    rargs.quant_codes_stride = width;
    rargs.quant_scales_stride = width >> 5u;
    rargs.eps = eps;
    const hipError_t rerr = ::shelf::kernel::launch_rmsnorm_oneplus_quant_int8_g32(rargs, stream);
    if (rerr != hipSuccess) {
        return Status::hip_error("direct rmsnorm+quant int8 g32 launch", hipGetErrorString(rerr),
                                 __FILE__, __LINE__);
    }
    void* down_ptr = reinterpret_cast<uint8_t*>(down_out) +
                     static_cast<std::size_t>(e.output_col_offset) * sizeof(::shelf::bf16_t);
    int32_t* split_ptr =
        scratch_cap > split_offset ? reinterpret_cast<int32_t*>(scratch + split_offset) : nullptr;
    const std::size_t split_bytes =
        scratch_cap > split_offset ? static_cast<std::size_t>(scratch_cap - split_offset) : 0u;
    const hipError_t derr = ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
        scratch, width, scales_ptr, width >> 5u,
        static_cast<const uint8_t*>(e.payload.block.codes),
        static_cast<const ::shelf::fp16_t*>(e.payload.block.scales),
        down_ptr, down_out_stride,
        ::shelf::kernel::Int8W32GemmOutputDType::BF16, rows, e.rows, e.cols, stream,
        split_ptr, split_bytes);
    if (derr != hipSuccess) {
        return Status::hip_error("direct int8 w32 w8a8 prequant launch", hipGetErrorString(derr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(2u);
    record_optimized_op();
    return true;
}

Result<bool> direct_silu_linear_hyper_up_mix(
    const ::shelf::bf16_t* down_in,
    uint32_t down_stride,
    const ::shelf::bf16_t* normed,
    uint32_t normed_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    float silu_scale,
    const DirectHyperMixSiteParams& site,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        rows <= ::shelf::kernel::kBf16GemmExactRowsKernelMax ||
        site.hc != 4u || site.hidden == 0u || site.w_up == nullptr ||
        down_in == nullptr || normed == nullptr || output == nullptr) {
        return false;
    }
    const uint32_t hc = site.hc;
    const uint32_t hidden = site.hidden;
    if (static_cast<uint64_t>(hc) * hidden > UINT32_MAX) return false;
    const auto& e = *site.w_up;
    if (!e.prefill_w8a8 || e.format != ::shelf::quantization::WeightFormat::Int8W32 ||
        e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
        e.rows != hc * hidden || e.cols == 0u || (e.cols % 32u) != 0u ||
        e.k_padded != e.cols || e.output_col_offset != 0u || e.output_col_total != 0u) {
        return false;
    }
    if (down_stride < e.cols || (down_stride & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(down_in) & 15u) != 0u ||
        normed_stride < hc * hidden || output_stride < hidden) {
        return false;
    }
    const uint64_t in_bytes =
        (static_cast<uint64_t>(rows - 1u) * down_stride + e.cols) * sizeof(::shelf::bf16_t);
    const uint64_t normed_bytes =
        (static_cast<uint64_t>(rows - 1u) * normed_stride + static_cast<uint64_t>(hc) * hidden) *
        sizeof(::shelf::bf16_t);
    const uint64_t out_bytes =
        (static_cast<uint64_t>(rows - 1u) * output_stride + hidden) * sizeof(::shelf::bf16_t);
    if (!byte_spans_disjoint(output, out_bytes, normed, normed_bytes)) return false;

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
        if (byte_spans_disjoint(cands[ci], total_scratch, down_in, in_bytes) &&
            byte_spans_disjoint(cands[ci], total_scratch, normed, normed_bytes) &&
            byte_spans_disjoint(cands[ci], total_scratch, output, out_bytes)) {
            scratch = static_cast<uint8_t*>(const_cast<void*>(cands[ci]));
            break;
        }
    }
    if (scratch == nullptr) return false;

    float* scales_ptr = reinterpret_cast<float*>(scratch + codes_bytes);
    ::shelf::kernel::HyperUpMixArgs args{};
    args.up_weight = e.payload.block.codes;
    args.input = scratch;
    args.normed = normed;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.k = e.cols;
    args.input_stride = e.cols;
    args.normed_stride = normed_stride;
    args.output_stride = output_stride;
    args.sigmoid_gate = site.sigmoid_gate ? 1u : 0u;
    args.up_scales = e.payload.block.scales;
    args.up_is_int8_w32 = 1u;
    args.act_scales = scales_ptr;
    args.act_scales_stride = e.cols >> 5u;
    args.act_is_int8_g32 = 1u;
    if (!::shelf::kernel::hyper_up_mix_wide_eligible(args)) return false;

    const hipError_t qerr = ::shelf::kernel::launch_silu_scale_quant_int8_g32(
        down_in, down_stride, scratch, e.cols, scales_ptr, e.cols >> 5u,
        silu_scale, rows, e.cols, stream);
    if (qerr != hipSuccess) {
        return Status::hip_error("direct silu scale quant launch", hipGetErrorString(qerr),
                                 __FILE__, __LINE__);
    }
    const hipError_t herr = ::shelf::kernel::launch_hyper_up_mix(args, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct hyper up+mix w8a8 pq launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(2u);
    record_optimized_op();
    return true;
}

Result<bool> direct_linear_hyper_up_mix(
    const ::shelf::bf16_t* act_in,
    uint32_t act_stride,
    const ::shelf::bf16_t* normed,
    uint32_t normed_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    const DirectHyperMixSiteParams& site,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        rows == 0u || site.hc == 0u || site.hidden == 0u || site.w_up == nullptr ||
        act_in == nullptr || normed == nullptr || output == nullptr) {
        return false;
    }
    const uint32_t hc = site.hc;
    const uint32_t hidden = site.hidden;
    if (static_cast<uint64_t>(hc) * hidden > UINT32_MAX) return false;
    const auto& e = *site.w_up;
    const bool is_int8 = e.format == ::shelf::quantization::WeightFormat::Int8W32;
    const bool is_bf16 = e.format == ::shelf::quantization::WeightFormat::Bf16;
    if (!is_int8 && !is_bf16) return false;
    if (e.rows != hc * hidden || e.cols == 0u || e.output_col_offset != 0u ||
        e.output_col_total != 0u) {
        return false;
    }
    const void* up_weight = nullptr;
    const void* up_scales = nullptr;
    if (is_bf16) {
        if (e.payload.bf16.data == nullptr) return false;
        up_weight = e.payload.bf16.data;
    } else {
        if (e.payload.block.codes == nullptr || e.payload.block.scales == nullptr ||
            (e.cols % 32u) != 0u || e.k_padded != e.cols) {
            return false;
        }
        if (rows > ::shelf::kernel::kBf16GemmExactRowsKernelMax && !e.prefill_w8a8) return false;
        up_weight = e.payload.block.codes;
        up_scales = e.payload.block.scales;
    }
    if (act_stride < e.cols || normed_stride < hc * hidden || output_stride < hidden) return false;
    const uint64_t out_bytes =
        (static_cast<uint64_t>(rows - 1u) * output_stride + hidden) * sizeof(::shelf::bf16_t);
    const uint64_t in_bytes =
        (static_cast<uint64_t>(rows - 1u) * act_stride + e.cols) * sizeof(::shelf::bf16_t);
    const uint64_t normed_bytes =
        (static_cast<uint64_t>(rows - 1u) * normed_stride + static_cast<uint64_t>(hc) * hidden) *
        sizeof(::shelf::bf16_t);
    if (!byte_spans_disjoint(output, out_bytes, act_in, in_bytes) ||
        !byte_spans_disjoint(output, out_bytes, normed, normed_bytes)) {
        return false;
    }
    ::shelf::kernel::HyperUpMixArgs args{};
    args.up_weight = up_weight;
    args.input = act_in;
    args.normed = normed;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.k = e.cols;
    args.input_stride = act_stride;
    args.normed_stride = normed_stride;
    args.output_stride = output_stride;
    args.sigmoid_gate = site.sigmoid_gate ? 1u : 0u;
    args.up_scales = up_scales;
    args.up_is_int8_w32 = is_int8 ? 1u : 0u;
    if (rows > ::shelf::kernel::kBf16GemmExactRowsKernelMax &&
        !::shelf::kernel::hyper_up_mix_wide_eligible(args)) {
        return false;
    }
    const bool allow_small_wmma =
        ctx.mtp_draft && ctx.head_screen_mode == ::shelf::kernel::HeadScreenMode::Bit2;
    const hipError_t herr = ::shelf::kernel::launch_hyper_up_mix(args, stream, allow_small_wmma);
    if (herr == hipErrorNotSupported) return false;
    if (herr != hipSuccess) {
        return Status::hip_error("direct hyper up+mix launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return true;
}

Result<DirectHyperApplyMixStage> direct_hyper_apply_rmsnorm_mix_fused(
    const ::shelf::bf16_t* raw,
    uint32_t raw_stride,
    const ::shelf::bf16_t* y,
    uint32_t y_stride,
    const ::shelf::bf16_t* prev_injection,
    uint32_t prev_injection_stride,
    ::shelf::bf16_t* apply_out,
    uint32_t apply_out_stride,
    ::shelf::bf16_t* norm_out,
    uint32_t norm_out_stride,
    ::shelf::bf16_t* down_scratch,
    uint32_t down_scratch_stride,
    ::shelf::bf16_t* inject_linear_scratch,
    uint32_t inject_linear_stride,
    ::shelf::bf16_t* next_mixed_out,
    uint32_t next_mixed_stride,
    ::shelf::bf16_t* next_inject_out,
    uint32_t next_inject_stride,
    uint32_t rows,
    uint32_t cvec_layer,
    const DirectHyperMixSiteParams& next_site,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.value_trace != nullptr || ctx.layer_override_count != 0u || rows == 0u) {
        return DirectHyperApplyMixStage::None;
    }
    const uint32_t hc = next_site.hc;
    const uint32_t hidden = next_site.hidden;
    if (hc == 0u || hidden == 0u || next_site.norm_weight == nullptr) {
        return DirectHyperApplyMixStage::None;
    }
    if (cvec_layer != UINT32_MAX && ctx.cvec.covers(cvec_layer, hidden)) {
        return DirectHyperApplyMixStage::None;
    }
    const uint32_t width = hc * hidden;
    if (raw == nullptr || y == nullptr || prev_injection == nullptr ||
        apply_out == nullptr || norm_out == nullptr ||
        raw_stride < width || y_stride < hidden || prev_injection_stride < hc ||
        apply_out_stride < width || norm_out_stride < width) {
        return DirectHyperApplyMixStage::None;
    }
    const bool raw_alias_ok =
        bf16_spans_disjoint(apply_out, apply_out_stride, width, raw, raw_stride, width, rows) ||
        (apply_out == raw && apply_out_stride == raw_stride);
    if (!raw_alias_ok ||
        !bf16_spans_disjoint(apply_out, apply_out_stride, width, y, y_stride, hidden, rows) ||
        !bf16_spans_disjoint(apply_out, apply_out_stride, width, prev_injection,
                             prev_injection_stride, hc, rows) ||
        !bf16_spans_disjoint(norm_out, norm_out_stride, width, raw, raw_stride, width, rows) ||
        !bf16_spans_disjoint(norm_out, norm_out_stride, width, y, y_stride, hidden, rows) ||
        !bf16_spans_disjoint(norm_out, norm_out_stride, width, prev_injection,
                             prev_injection_stride, hc, rows) ||
        !bf16_spans_disjoint(norm_out, norm_out_stride, width, apply_out,
                             apply_out_stride, width, rows)) {
        return DirectHyperApplyMixStage::None;
    }

    ::shelf::kernel::HyperApplyRmsNormArgs args{};
    args.raw = raw;
    args.y = y;
    args.injection = prev_injection;
    args.weight = next_site.norm_weight;
    args.apply_output = apply_out;
    args.norm_output = norm_out;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.raw_stride = raw_stride;
    args.y_stride = y_stride;
    args.injection_stride = prev_injection_stride;
    args.apply_output_stride = apply_out_stride;
    args.norm_output_stride = norm_out_stride;
    args.eps = next_site.eps;

    if (rows > 16u && (hidden % 32u) == 0u && (width % 32u) == 0u &&
        ::shelf::kernel::detail::device_supports_gfx12_wmma() &&
        next_site.w_down != nullptr && down_scratch != nullptr) {
        const auto& e = *next_site.w_down;
        if (e.prefill_w8a8 && e.format == ::shelf::quantization::WeightFormat::Int8W32 &&
            e.payload.block.codes != nullptr && e.payload.block.scales != nullptr &&
            e.rows > 0u && e.cols == width && e.k_padded == width &&
            down_scratch_stride >= e.rows &&
            (reinterpret_cast<uintptr_t>(e.payload.block.codes) & 15u) == 0u) {
            const uint64_t codes_bytes = (static_cast<uint64_t>(rows) * width + 255ull) & ~255ull;
            const uint64_t scales_bytes = static_cast<uint64_t>(rows) * (width >> 5u) * sizeof(float);
            const uint64_t total_scratch = codes_bytes + scales_bytes;
            const uint64_t raw_bytes = (static_cast<uint64_t>(rows - 1u) * raw_stride + width) * 2ull;
            const uint64_t y_bytes = (static_cast<uint64_t>(rows - 1u) * y_stride + hidden) * 2ull;
            const uint64_t inj_bytes =
                (static_cast<uint64_t>(rows - 1u) * prev_injection_stride + hc) * 2ull;
            const uint64_t apply_bytes =
                (static_cast<uint64_t>(rows - 1u) * apply_out_stride + width) * 2ull;
            const uint64_t norm_bytes =
                (static_cast<uint64_t>(rows - 1u) * norm_out_stride + width) * 2ull;
            const uint64_t down_bytes =
                (static_cast<uint64_t>(rows - 1u) * down_scratch_stride + e.rows) * 2ull;

            uint8_t* scratch = nullptr;
            uint64_t scratch_cap = 0ull;
            const uint64_t split_offset = (total_scratch + 255ull) & ~255ull;
            const uint64_t max_split_bytes =
                ::shelf::kernel::int8_w32_splitk_workspace_bytes(rows, e.rows, e.cols);
            const void* cands[3] = {ctx.exl3_accum, ctx.exl3_dense, ctx.exl3_xrot};
            const uint64_t caps[3] = {ctx.exl3_accum_bytes, ctx.exl3_dense_bytes,
                                      static_cast<uint64_t>(ctx.exl3_xrot_bytes)};
            const uint64_t full_scratch =
                max_split_bytes ? split_offset + max_split_bytes : total_scratch;
            for (uint64_t probe_bytes : {full_scratch, total_scratch}) {
                for (uint32_t ci = 0u; ci < 3u; ++ci) {
                    if (cands[ci] == nullptr || caps[ci] < probe_bytes) continue;
                    if ((reinterpret_cast<uintptr_t>(cands[ci]) & 15u) != 0u) continue;
                    if (byte_spans_disjoint(cands[ci], probe_bytes, raw, raw_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, y, y_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, prev_injection, inj_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, apply_out, apply_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, norm_out, norm_bytes) &&
                        byte_spans_disjoint(cands[ci], probe_bytes, down_scratch, down_bytes)) {
                        scratch = static_cast<uint8_t*>(const_cast<void*>(cands[ci]));
                        scratch_cap = probe_bytes;
                        break;
                    }
                }
                if (scratch != nullptr || full_scratch == total_scratch) break;
            }

            if (scratch != nullptr &&
                byte_spans_disjoint(down_scratch, down_bytes, apply_out, apply_bytes) &&
                byte_spans_disjoint(down_scratch, down_bytes, norm_out, norm_bytes)) {
                args.quant_codes = scratch;
                args.quant_scales = reinterpret_cast<float*>(scratch + codes_bytes);
                args.quant_codes_stride = width;
                args.quant_scales_stride = width >> 5u;

                const bool prefill = !ctx.tp_active && !ctx.tp_peer_armed &&
                                     ctx.num_prefill_requests != 0u;
                bool fused_inject = false;
                if (prefill && next_site.with_inject && next_site.w_inject != nullptr &&
                    inject_linear_scratch != nullptr && inject_linear_stride >= hc &&
                    hc == 4u && hidden > 512u && hidden <= 2048u &&
                    (hidden & 31u) == 0u &&
                    (raw_stride & 7u) == 0u && (y_stride & 7u) == 0u &&
                    (apply_out_stride & 7u) == 0u && (norm_out_stride & 7u) == 0u &&
                    (reinterpret_cast<uintptr_t>(raw) & 15u) == 0u &&
                    (reinterpret_cast<uintptr_t>(y) & 15u) == 0u &&
                    (reinterpret_cast<uintptr_t>(next_site.norm_weight) & 15u) == 0u &&
                    (reinterpret_cast<uintptr_t>(apply_out) & 15u) == 0u &&
                    (reinterpret_cast<uintptr_t>(norm_out) & 15u) == 0u) {
                    const auto& e_inj = *next_site.w_inject;
                    if (e_inj.format == ::shelf::quantization::WeightFormat::Bf16 &&
                        e_inj.payload.bf16.data != nullptr &&
                        e_inj.rows == hc && e_inj.cols == width &&
                        e_inj.output_col_offset == 0u && e_inj.output_col_total == 0u &&
                        (reinterpret_cast<uintptr_t>(e_inj.payload.bf16.data) & 15u) == 0u) {
                        const uint64_t inj_out_bytes =
                            (static_cast<uint64_t>(rows - 1u) * inject_linear_stride + hc) * 2ull;
                        if (byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, raw, raw_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, y, y_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, prev_injection, inj_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, apply_out, apply_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, norm_out, norm_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, down_scratch, down_bytes) &&
                            byte_spans_disjoint(inject_linear_scratch, inj_out_bytes, scratch, scratch_cap)) {
                            args.inject_weight = e_inj.payload.bf16.data;
                            args.inject_output = inject_linear_scratch;
                            args.inject_output_stride = inject_linear_stride;
                            fused_inject = true;
                        }
                    }
                }

                bool fused_up_mix = false;
                bool fused_hyper_inject = false;
                ::shelf::kernel::HyperUpMixArgs up_args{};
                uint8_t* silu_codes_ptr = nullptr;
                float* silu_scales_ptr = nullptr;
                const float silu_scale_in = 1.0f / static_cast<float>(hc);
                if (prefill && rows > 512u && hc == 4u &&
                    e.output_col_offset == 0u && e.output_col_total == 0u &&
                    (e.rows % 32u) == 0u &&
                    (reinterpret_cast<uintptr_t>(down_scratch) & 15u) == 0u &&
                    next_site.w_up != nullptr && next_mixed_out != nullptr &&
                    next_mixed_stride >= hidden) {
                    const auto& e_up = *next_site.w_up;
                    if (e_up.prefill_w8a8 &&
                        e_up.format == ::shelf::quantization::WeightFormat::Int8W32 &&
                        e_up.payload.block.codes != nullptr &&
                        e_up.payload.block.scales != nullptr &&
                        e_up.rows == width && e_up.cols == e.rows &&
                        e_up.k_padded == e_up.cols &&
                        e_up.output_col_offset == 0u && e_up.output_col_total == 0u) {
                        const uint64_t silu_codes_bytes =
                            (static_cast<uint64_t>(rows) * e.rows + 255ull) & ~255ull;
                        const uint64_t silu_scales_bytes =
                            static_cast<uint64_t>(rows) * (e.rows >> 5u) * sizeof(float);
                        const uint64_t mix_out_bytes =
                            (static_cast<uint64_t>(rows - 1u) * next_mixed_stride + hidden) * 2ull;
                        if (down_bytes >= silu_codes_bytes + silu_scales_bytes &&
                            byte_spans_disjoint(next_mixed_out, mix_out_bytes, norm_out, norm_bytes) &&
                            byte_spans_disjoint(next_mixed_out, mix_out_bytes, down_scratch, down_bytes) &&
                            byte_spans_disjoint(next_mixed_out, mix_out_bytes, scratch, scratch_cap)) {
                            silu_codes_ptr = reinterpret_cast<uint8_t*>(down_scratch);
                            silu_scales_ptr =
                                reinterpret_cast<float*>(silu_codes_ptr + silu_codes_bytes);
                            up_args.up_weight = e_up.payload.block.codes;
                            up_args.input = silu_codes_ptr;
                            up_args.normed = norm_out;
                            up_args.output = next_mixed_out;
                            up_args.rows = rows;
                            up_args.hc = hc;
                            up_args.hidden = hidden;
                            up_args.k = e_up.cols;
                            up_args.input_stride = e_up.cols;
                            up_args.normed_stride = norm_out_stride;
                            up_args.output_stride = next_mixed_stride;
                            up_args.sigmoid_gate = next_site.sigmoid_gate ? 1u : 0u;
                            up_args.up_scales = e_up.payload.block.scales;
                            up_args.up_is_int8_w32 = 1u;
                            up_args.act_scales = silu_scales_ptr;
                            up_args.act_scales_stride = e_up.cols >> 5u;
                            up_args.act_is_int8_g32 = 1u;
                            if (::shelf::kernel::hyper_up_mix_wide_eligible(up_args)) {
                                fused_up_mix = true;
                                if (fused_inject && next_inject_out != nullptr &&
                                    next_inject_stride >= hc) {
                                    const uint64_t hinj_out_bytes =
                                        (static_cast<uint64_t>(rows - 1u) * next_inject_stride + hc) *
                                        2ull;
                                    const uint64_t silu_total_bytes =
                                        silu_codes_bytes + silu_scales_bytes;
                                    const bool inj_alias_ok =
                                        byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                            prev_injection, inj_bytes) ||
                                        (next_inject_out == prev_injection &&
                                         next_inject_stride == prev_injection_stride);
                                    if (inj_alias_ok &&
                                        byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                            silu_codes_ptr, silu_total_bytes) &&
                                        byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                            raw, raw_bytes) &&
                                        byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                            y, y_bytes) &&
                                        byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                            apply_out, apply_bytes) &&
                                        byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                            norm_out, norm_bytes) &&
                                        byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                            next_mixed_out, mix_out_bytes) &&
                                        byte_spans_disjoint(next_inject_out, hinj_out_bytes,
                                                            scratch, scratch_cap)) {
                                        up_args.inject_input = args.inject_output;
                                        up_args.inject_output = next_inject_out;
                                        up_args.inject_input_stride = args.inject_output_stride;
                                        up_args.inject_output_stride = next_inject_stride;
                                        up_args.inject_scale = 2.0f;
                                        up_args.inject_inv_hc = 1.0f / static_cast<float>(hc);
                                        fused_hyper_inject = true;
                                    }
                                }
                            }
                        }
                    }
                }

                const hipError_t herr = ::shelf::kernel::launch_hyper_apply_rmsnorm(args, stream);
                if (herr != hipSuccess) {
                    if (herr == hipErrorNotSupported) return DirectHyperApplyMixStage::None;
                    return Status::hip_error("direct hyper apply+rmsnorm+quant launch",
                                             hipGetErrorString(herr), __FILE__, __LINE__);
                }
                if (fused_up_mix) {
                    const hipError_t derr =
                        ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant_silu_quant(
                            scratch, width, args.quant_scales, width >> 5u,
                            static_cast<const uint8_t*>(e.payload.block.codes),
                            static_cast<const ::shelf::fp16_t*>(e.payload.block.scales),
                            silu_codes_ptr, e.rows, silu_scales_ptr, e.rows >> 5u,
                            silu_scale_in, rows, e.rows, e.cols, stream);
                    if (derr != hipSuccess) {
                        return Status::hip_error("direct int8 w32 w8a8 prequant silu quant",
                                                 hipGetErrorString(derr), __FILE__, __LINE__);
                    }
                    const hipError_t uerr = ::shelf::kernel::launch_hyper_up_mix(up_args, stream);
                    if (uerr != hipSuccess) {
                        return Status::hip_error("direct hyper up+mix w8a8 pq",
                                                 hipGetErrorString(uerr), __FILE__, __LINE__);
                    }
                    record_physical_launch(3u);
                    record_optimized_op();
                    if (fused_hyper_inject || !next_site.with_inject) {
                        return DirectHyperApplyMixStage::Complete;
                    }
                    return fused_inject ? DirectHyperApplyMixStage::ApplyNormMixInject
                                        : DirectHyperApplyMixStage::ApplyNormMix;
                }
                void* down_ptr = reinterpret_cast<uint8_t*>(down_scratch) +
                                 static_cast<std::size_t>(e.output_col_offset) *
                                     sizeof(::shelf::bf16_t);
                int32_t* split_ptr =
                    scratch_cap > split_offset
                        ? reinterpret_cast<int32_t*>(scratch + split_offset)
                        : nullptr;
                const std::size_t split_bytes =
                    scratch_cap > split_offset
                        ? static_cast<std::size_t>(scratch_cap - split_offset)
                        : 0u;
                const hipError_t derr = ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
                    scratch, width, args.quant_scales, width >> 5u,
                    static_cast<const uint8_t*>(e.payload.block.codes),
                    static_cast<const ::shelf::fp16_t*>(e.payload.block.scales),
                    down_ptr, down_scratch_stride,
                    ::shelf::kernel::Int8W32GemmOutputDType::BF16, rows, e.rows, e.cols,
                    stream, split_ptr, split_bytes);
                if (derr != hipSuccess) {
                    return Status::hip_error("direct int8 w32 w8a8 prequant",
                                             hipGetErrorString(derr), __FILE__, __LINE__);
                }
                record_physical_launch(2u);
                record_optimized_op();
                return fused_inject ? DirectHyperApplyMixStage::ApplyNormDownInject
                                    : DirectHyperApplyMixStage::ApplyNormDown;
            }
        }
    }

    const hipError_t herr = ::shelf::kernel::launch_hyper_apply_rmsnorm(args, stream);
    if (herr == hipErrorNotSupported) return DirectHyperApplyMixStage::None;
    if (herr != hipSuccess) {
        return Status::hip_error("direct hyper apply+rmsnorm launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return DirectHyperApplyMixStage::ApplyNorm;
}

}  // namespace shelf::execution
