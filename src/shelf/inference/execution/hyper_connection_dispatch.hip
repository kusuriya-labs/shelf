#include <shelf/inference/execution/hyper_connection_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/fused/hyper_connection.h>
#include <shelf/kernels/optimized/detail/device_arch.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/optimized/mean_streams.h>

#include <cstdlib>

namespace shelf::execution {

using ::shelf::runtime::DispatchBinding;
using ::shelf::runtime::Program;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueId;
using ::shelf::runtime::ValueRowDomain;

namespace {

Status bad(const char* msg) {
    return Status::invalid_state(msg, __FILE__, __LINE__);
}

uint32_t token_rows(const HostExecutionContext& ctx) noexcept {
    return ctx.actual_rows != 0u ? ctx.actual_rows : 1u;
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

Result<OptimizedLaunchResult> try_launch_hyper_mix(const Program& program,
                                                   const DispatchBinding& b,
                                                   HostExecutionContext& ctx,
                                                   hipStream_t stream) {
    (void)program;
    if (b.input_count != 2u) return bad("hyper mix: input_count != 2");
    const uint32_t hc = b.group_size;
    const uint32_t hidden = b.flags;
    if (hc == 0u || hidden == 0u) return bad("hyper mix: geometry is empty");
    const uint32_t width = hc * hidden;

    auto gate = resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!gate.ok()) return gate.status();
    auto normed = resolve_host_value(program, ValueId{b.input_slots[1]}, ctx);
    if (!normed.ok()) return normed.status();
    auto out = resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out.ok()) return out.status();

    if (gate.value().dtype != ValueDType::BF16 ||
        normed.value().dtype != ValueDType::BF16 ||
        out.value().dtype != ValueDType::BF16) {
        return bad("hyper mix: dtypes must be BF16");
    }
    if (gate.value().feature_count != width || normed.value().feature_count != width ||
        out.value().feature_count != hidden) {
        return bad("hyper mix: feature counts are invalid");
    }
    if (gate.value().row_domain != normed.value().row_domain ||
        gate.value().row_domain != out.value().row_domain) {
        return bad("hyper mix: row domains disagree");
    }
    if (gate.value().ptr == nullptr || normed.value().ptr == nullptr ||
        out.value().ptr == nullptr) {
        return bad("hyper mix: value is unbound");
    }

    ::shelf::kernel::HyperMixArgs args;
    args.gate = gate.value().ptr;
    args.normed = normed.value().ptr;
    args.output = out.value().ptr;
    args.rows = token_rows(ctx);
    args.hc = hc;
    args.hidden = hidden;
    args.gate_stride = gate.value().row_stride;
    args.normed_stride = normed.value().row_stride;
    args.output_stride = out.value().row_stride;
    args.sigmoid_gate = b.compute_spec != 0u ? 1u : 0u;
    const hipError_t error = ::shelf::kernel::launch_hyper_mix(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("hyper mix launch", hipGetErrorString(error), __FILE__,
                                 __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_hyper_inject(
    const Program& program, const DispatchBinding& b, HostExecutionContext& ctx,
    hipStream_t stream) {
    auto in = resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!in.ok()) return in.status();
    auto out = resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out.ok()) return out.status();
    const uint32_t hc = b.group_size;
    if (hc == 0u || in.value().dtype != ValueDType::BF16 ||
        out.value().dtype != ValueDType::BF16 ||
        in.value().feature_count != hc || out.value().feature_count != hc ||
        in.value().ptr == nullptr || out.value().ptr == nullptr) {
        return bad("hyper inject: value contract mismatch");
    }
    ::shelf::kernel::HyperInjectArgs args;
    args.input = in.value().ptr;
    args.output = out.value().ptr;
    args.rows = token_rows(ctx);
    args.hc = hc;
    args.input_stride = in.value().row_stride;
    args.output_stride = out.value().row_stride;
    args.scale = 2.0f;
    args.inverse_hc = 1.0f / static_cast<float>(hc);
    const hipError_t error = ::shelf::kernel::launch_hyper_inject(args, stream);
    if (error != hipSuccess)
        return Status::hip_error("hyper inject launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_mean_streams(
    const Program& program, const DispatchBinding& b, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (b.input_count != 1u || b.output_count != 1u)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    const uint32_t hc = b.group_size;
    const uint32_t hidden = b.flags;
    if (hc == 0u || hidden == 0u)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    auto in = resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    auto out = resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!in.ok() || !out.ok())
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (in.value().dtype != ValueDType::BF16 || out.value().dtype != ValueDType::BF16 ||
        in.value().feature_count != hc * hidden || out.value().feature_count != hidden)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    ::shelf::kernel::MeanStreamsArgs args;
    args.input = in.value().ptr;
    args.output = out.value().ptr;
    args.rows = token_rows(ctx);
    args.hc = hc;
    args.hidden = hidden;
    args.input_stride = in.value().row_stride;
    args.output_stride = out.value().row_stride;
    const hipError_t error = ::shelf::kernel::launch_mean_streams_bf16(args, stream);
    if (error != hipSuccess)
        return Status::hip_error("mean streams launch", hipGetErrorString(error), __FILE__,
                                 __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_hyper_apply(const Program& program,
                                                     const DispatchBinding& b,
                                                     HostExecutionContext& ctx,
                                                     hipStream_t stream) {
    (void)program;
    if (b.input_count != 3u) return bad("hyper apply: input_count != 3");
    const uint32_t hc = b.group_size;
    const uint32_t hidden = b.flags;
    if (hc == 0u || hidden == 0u) return bad("hyper apply: geometry is empty");
    const uint32_t width = hc * hidden;

    auto raw = resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!raw.ok()) return raw.status();
    auto y = resolve_host_value(program, ValueId{b.input_slots[1]}, ctx);
    if (!y.ok()) return y.status();
    auto injection = resolve_host_value(program, ValueId{b.input_slots[2]}, ctx);
    if (!injection.ok()) return injection.status();
    auto out = resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out.ok()) return out.status();

    if (raw.value().dtype != ValueDType::BF16 || y.value().dtype != ValueDType::BF16 ||
        injection.value().dtype != ValueDType::BF16 ||
        out.value().dtype != ValueDType::BF16) {
        return bad("hyper apply: dtypes must be BF16");
    }
    if (raw.value().feature_count != width || y.value().feature_count != hidden ||
        injection.value().feature_count != hc || out.value().feature_count != width) {
        return bad("hyper apply: feature counts are invalid");
    }
    if (raw.value().row_domain != y.value().row_domain ||
        raw.value().row_domain != injection.value().row_domain ||
        raw.value().row_domain != out.value().row_domain) {
        return bad("hyper apply: row domains disagree");
    }
    if (raw.value().ptr == nullptr || y.value().ptr == nullptr ||
        injection.value().ptr == nullptr || out.value().ptr == nullptr) {
        return bad("hyper apply: value is unbound");
    }

    ::shelf::kernel::HyperApplyArgs args;
    args.raw = raw.value().ptr;
    args.y = y.value().ptr;
    args.injection = injection.value().ptr;
    args.output = out.value().ptr;
    args.rows = token_rows(ctx);
    args.hc = hc;
    args.hidden = hidden;
    args.raw_stride = raw.value().row_stride;
    args.y_stride = y.value().row_stride;
    args.injection_stride = injection.value().row_stride;
    args.output_stride = out.value().row_stride;
    const hipError_t error = ::shelf::kernel::launch_hyper_apply(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("hyper apply launch", hipGetErrorString(error), __FILE__,
                                 __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_hyper_apply_rmsnorm(
    const Program& program, std::size_t dispatch_index, std::size_t dispatch_end,
    HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult miss{OptimizedLaunchKind::NotApplicable};
    static const bool enabled =
        std::getenv("SHELF_DISABLE_HYPER_APPLY_RMSNORM") == nullptr &&
        std::getenv("SHELF_OP_DUMP") == nullptr &&
        std::getenv("SHELF_OP_SYNC") == nullptr &&
        std::getenv("SHELF_LINEAR_INPUT_DUMP") == nullptr;
    if (!enabled || ctx.value_trace != nullptr || ctx.layer_override_count != 0u)
        return miss;
    if (dispatch_index + 1u >= dispatch_end ||
        dispatch_end > program.dispatches.size())
        return miss;
    const auto& b0 = program.dispatches[dispatch_index];
    const auto& b1 = program.dispatches[dispatch_index + 1u];
    if (b0.kernel_id != ::shelf::runtime::KernelId::HYPER_APPLY ||
        b1.kernel_id != ::shelf::runtime::KernelId::RMS_NORM)
        return miss;
    if (b0.input_count != 3u || b0.output_count != 1u ||
        b1.input_count != 1u || b1.output_count != 1u)
        return miss;
    if (b1.input_slots[0] != b0.output_slots[0]) return miss;

    const uint32_t hc = b0.group_size;
    const uint32_t hidden = b0.flags;
    if (hc == 0u || hidden == 0u) return miss;
    const uint64_t width64 = static_cast<uint64_t>(hc) * hidden;
    if (width64 > UINT32_MAX) return miss;
    const uint32_t width = static_cast<uint32_t>(width64);

    auto raw_res = resolve_host_value(program, ValueId{b0.input_slots[0]}, ctx);
    if (!raw_res.ok()) return raw_res.status();
    auto y_res = resolve_host_value(program, ValueId{b0.input_slots[1]}, ctx);
    if (!y_res.ok()) return y_res.status();
    auto inj_res = resolve_host_value(program, ValueId{b0.input_slots[2]}, ctx);
    if (!inj_res.ok()) return inj_res.status();
    auto apply_res = resolve_host_value(program, ValueId{b0.output_slots[0]}, ctx);
    if (!apply_res.ok()) return apply_res.status();

    const HostResolvedValue& raw = raw_res.value();
    const HostResolvedValue& y = y_res.value();
    const HostResolvedValue& injection = inj_res.value();
    const HostResolvedValue& apply_out = apply_res.value();
    if (raw.dtype != ValueDType::BF16 || y.dtype != ValueDType::BF16 ||
        injection.dtype != ValueDType::BF16 || apply_out.dtype != ValueDType::BF16)
        return miss;
    if (raw.feature_count != width || y.feature_count != hidden ||
        injection.feature_count != hc || apply_out.feature_count != width)
        return miss;
    if (raw.row_domain != y.row_domain || raw.row_domain != injection.row_domain ||
        raw.row_domain != apply_out.row_domain ||
        raw.row_domain == ValueRowDomain::GROUPED_ROWS)
        return miss;
    const auto* norm_spec = program.find_value(ValueId{b1.output_slots[0]});
    if (norm_spec == nullptr || norm_spec->row_domain != apply_out.row_domain)
        return miss;
    if (raw.ptr == nullptr || y.ptr == nullptr || injection.ptr == nullptr ||
        apply_out.ptr == nullptr)
        return miss;

    const uint32_t rows = apply_out.row_domain == ValueRowDomain::OUTPUT_ROWS
                              ? ctx.actual_outputs
                              : token_rows(ctx);
    if (rows == 0u) return miss;
    if (raw.row_stride < width || y.row_stride < hidden ||
        injection.row_stride < hc || apply_out.row_stride < width)
        return miss;

    PhysicalRmsNormLaunch norm{};
    const Result<PhysicalResolveStatus> resolved =
        resolve_rmsnorm_physical(program, b1, ctx, norm);
    if (!resolved.ok()) return resolved.status();
    if (resolved.value() != PhysicalResolveStatus::Applicable) return miss;
    if (b1.flags != static_cast<uint32_t>(::shelf::runtime::RmsNormWeightMode::ONE_PLUS))
        return miss;
    if (norm.variant != PhysicalRmsNormVariant::Bf16PfOnePlus) return miss;
    if (norm.rows != rows || norm.features != width || norm.group_size != hidden)
        return miss;
    if (norm.input != reinterpret_cast<uint64_t>(apply_out.ptr) ||
        norm.input_row_stride != apply_out.row_stride)
        return miss;
    if (norm.weight == 0u || norm.output == 0u || norm.output_row_stride < width)
        return miss;

    const void* norm_ptr = reinterpret_cast<const void*>(norm.output);
    const bool raw_alias_ok =
        bf16_spans_disjoint(apply_out.ptr, apply_out.row_stride, width, raw.ptr,
                            raw.row_stride, width, rows) ||
        (apply_out.ptr == raw.ptr && apply_out.row_stride == raw.row_stride);
    if (!raw_alias_ok) return miss;
    if (!bf16_spans_disjoint(apply_out.ptr, apply_out.row_stride, width, y.ptr,
                             y.row_stride, hidden, rows) ||
        !bf16_spans_disjoint(apply_out.ptr, apply_out.row_stride, width,
                             injection.ptr, injection.row_stride, hc, rows))
        return miss;
    if (!bf16_spans_disjoint(norm_ptr, norm.output_row_stride, width, raw.ptr,
                             raw.row_stride, width, rows) ||
        !bf16_spans_disjoint(norm_ptr, norm.output_row_stride, width, y.ptr,
                             y.row_stride, hidden, rows) ||
        !bf16_spans_disjoint(norm_ptr, norm.output_row_stride, width,
                             injection.ptr, injection.row_stride, hc, rows) ||
        !bf16_spans_disjoint(norm_ptr, norm.output_row_stride, width,
                             apply_out.ptr, apply_out.row_stride, width, rows))
        return miss;

    ::shelf::kernel::HyperApplyRmsNormArgs args;
    args.raw = raw.ptr;
    args.y = y.ptr;
    args.injection = injection.ptr;
    args.weight = reinterpret_cast<const void*>(norm.weight);
    args.apply_output = apply_out.ptr;
    args.norm_output = reinterpret_cast<void*>(norm.output);
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.raw_stride = raw.row_stride;
    args.y_stride = y.row_stride;
    args.injection_stride = injection.row_stride;
    args.apply_output_stride = apply_out.row_stride;
    args.norm_output_stride = norm.output_row_stride;
    args.eps = norm.eps;

    if (dispatch_index + 2u < dispatch_end && rows > 16u && (hidden % 32u) == 0u &&
        (width % 32u) == 0u && ::shelf::kernel::detail::device_supports_gfx12_wmma()) {
        const auto& b2 = program.dispatches[dispatch_index + 2u];
        const bool tp_ok = !ctx.tp_peer_armed ||
                           (ctx.tp_peer_value != b0.output_slots[0] &&
                            ctx.tp_peer_value != b1.output_slots[0] &&
                            ctx.tp_peer_value != b2.output_slots[0]);
        if (tp_ok && b2.kernel_id == ::shelf::runtime::KernelId::LINEAR_INT8_W32 &&
            b2.input_count == 1u && b2.output_count == 1u &&
            b2.input_slots[0] == b1.output_slots[0] &&
            b2.weight_index < ctx.weight_count && ctx.weights != nullptr) {
            const auto& e = ctx.weights[b2.weight_index];
            if (e.prefill_w8a8 && e.format == ::shelf::quantization::WeightFormat::Int8W32 &&
                e.payload.block.codes != nullptr && e.payload.block.scales != nullptr &&
                e.rows > 0u && e.cols == width && e.k_padded == width &&
                (reinterpret_cast<uintptr_t>(e.payload.block.codes) & 15u) == 0u) {
                auto down_res = resolve_host_value(program, ValueId{b2.output_slots[0]}, ctx);
                if (!down_res.ok()) return down_res.status();
                const HostResolvedValue& down_out = down_res.value();
                if (down_out.ptr != nullptr && down_out.dtype == ValueDType::BF16 &&
                    down_out.row_domain == apply_out.row_domain &&
                    down_out.feature_count >= e.rows &&
                    down_out.row_stride >= down_out.feature_count &&
                    static_cast<uint64_t>(e.output_col_offset) + e.rows <=
                        down_out.feature_count) {
                    const uint64_t codes_bytes =
                        (static_cast<uint64_t>(rows) * width + 255ull) & ~255ull;
                    const uint64_t scales_bytes =
                        static_cast<uint64_t>(rows) * (width >> 5u) * sizeof(float);
                    const uint64_t total_scratch = codes_bytes + scales_bytes;
                    const uint64_t raw_bytes =
                        (static_cast<uint64_t>(rows - 1u) * raw.row_stride + width) * 2ull;
                    const uint64_t y_bytes =
                        (static_cast<uint64_t>(rows - 1u) * y.row_stride + hidden) * 2ull;
                    const uint64_t inj_bytes =
                        (static_cast<uint64_t>(rows - 1u) * injection.row_stride + hc) * 2ull;
                    const uint64_t apply_bytes =
                        (static_cast<uint64_t>(rows - 1u) * apply_out.row_stride + width) * 2ull;
                    const uint64_t norm_bytes =
                        (static_cast<uint64_t>(rows - 1u) * norm.output_row_stride + width) * 2ull;
                    const uint64_t down_bytes =
                        (static_cast<uint64_t>(rows - 1u) * down_out.row_stride +
                         down_out.feature_count) *
                        2ull;

                    uint8_t* scratch = nullptr;
                    const void* cands[3] = {ctx.exl3_accum, ctx.exl3_dense, ctx.exl3_xrot};
                    const uint64_t caps[3] = {ctx.exl3_accum_bytes, ctx.exl3_dense_bytes,
                                              static_cast<uint64_t>(ctx.exl3_xrot_bytes)};
                    for (uint32_t ci = 0u; ci < 3u; ++ci) {
                        if (cands[ci] == nullptr || caps[ci] < total_scratch) continue;
                        if ((reinterpret_cast<uintptr_t>(cands[ci]) & 15u) != 0u) continue;
                        if (byte_spans_disjoint(cands[ci], total_scratch, raw.ptr, raw_bytes) &&
                            byte_spans_disjoint(cands[ci], total_scratch, y.ptr, y_bytes) &&
                            byte_spans_disjoint(cands[ci], total_scratch, injection.ptr,
                                                inj_bytes) &&
                            byte_spans_disjoint(cands[ci], total_scratch, apply_out.ptr,
                                                apply_bytes) &&
                            byte_spans_disjoint(cands[ci], total_scratch, norm_ptr, norm_bytes) &&
                            byte_spans_disjoint(cands[ci], total_scratch, down_out.ptr,
                                                down_bytes)) {
                            scratch = static_cast<uint8_t*>(const_cast<void*>(cands[ci]));
                            break;
                        }
                    }

                    if (scratch != nullptr &&
                        byte_spans_disjoint(down_out.ptr, down_bytes, apply_out.ptr, apply_bytes) &&
                        byte_spans_disjoint(down_out.ptr, down_bytes, norm_ptr, norm_bytes)) {
                        args.quant_codes = scratch;
                        args.quant_scales = reinterpret_cast<float*>(scratch + codes_bytes);
                        args.quant_codes_stride = width;
                        args.quant_scales_stride = width >> 5u;
                        const hipError_t herr =
                            ::shelf::kernel::launch_hyper_apply_rmsnorm(args, stream);
                        if (herr != hipSuccess) {
                            return Status::hip_error("hyper apply+rmsnorm+quant launch",
                                                     hipGetErrorString(herr), __FILE__, __LINE__);
                        }
                        void* down_ptr =
                            static_cast<uint8_t*>(down_out.ptr) +
                            static_cast<std::size_t>(e.output_col_offset) * sizeof(::shelf::bf16_t);
                        const hipError_t derr =
                            ::shelf::kernel::launch_linear_int8_w32_w8a8_prequant(
                                scratch, width, args.quant_scales, width >> 5u,
                                static_cast<const uint8_t*>(e.payload.block.codes),
                                static_cast<const ::shelf::fp16_t*>(e.payload.block.scales),
                                down_ptr, down_out.row_stride,
                                ::shelf::kernel::Int8W32GemmOutputDType::BF16, rows, e.rows, e.cols,
                                stream);
                        if (derr != hipSuccess) {
                            return Status::hip_error("int8 w32 w8a8 prequant launch",
                                                     hipGetErrorString(derr), __FILE__, __LINE__);
                        }
                        record_physical_launch(2u);
                        record_optimized_op();
                        return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
                    }
                }
            }
        }
    }

    const hipError_t herr = ::shelf::kernel::launch_hyper_apply_rmsnorm(args, stream);
    if (herr == hipErrorNotSupported) return miss;
    if (herr != hipSuccess) {
        return Status::hip_error("hyper apply+rmsnorm launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 2u};
}

}  // namespace shelf::execution
