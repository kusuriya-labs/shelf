#include <shelf/inference/execution/ple_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/inference/execution/model_dispatch_state.h>
#include <shelf/kernels/arch/ple/ple.h>
#include <shelf/kernels/arch/ple/ple_conv.h>
#include <shelf/kernels/arch/hyper_connection/repeat_streams.h>

namespace shelf::execution {

using ::shelf::runtime::KernelId;
using ::shelf::runtime::PrimitiveStateKind;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueRowDomain;

namespace {

Status bad(const char* msg) {
    return Status::invalid_state(msg, __FILE__, __LINE__);
}

}  // namespace

Status direct_repeat_streams(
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
        return bad("direct repeat streams: invalid arguments");
    }
    ::shelf::kernel::RepeatStreamsArgs args;
    args.input = input;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.input_stride = input_stride;
    args.output_stride = output_stride;
    const hipError_t error = ::shelf::kernel::launch_repeat_streams(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct repeat streams launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_ple_stream_dot(
    const ::shelf::bf16_t* key,
    uint32_t key_stride,
    const ::shelf::bf16_t* query,
    uint32_t query_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (key == nullptr || query == nullptr || output == nullptr || hc == 0u || hidden == 0u) {
        return bad("direct ple stream dot: invalid arguments");
    }
    ::shelf::kernel::PleStreamDotArgs args;
    args.key = key;
    args.query = query;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.key_stride = key_stride;
    args.query_stride = query_stride;
    args.output_stride = output_stride;
    const hipError_t error = ::shelf::kernel::launch_ple_stream_dot(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct ple stream dot launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_ple_gate(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (input == nullptr || output == nullptr || features == 0u) {
        return bad("direct ple gate: invalid arguments");
    }
    ::shelf::kernel::PleGateArgs args;
    args.input = input;
    args.output = output;
    args.rows = rows;
    args.hidden = features;
    args.input_stride = input_stride;
    args.output_stride = output_stride;
    const hipError_t error = ::shelf::kernel::launch_ple_gate(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct ple gate launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_ple_broadcast_mul(
    const ::shelf::bf16_t* gate,
    uint32_t gate_stride,
    const ::shelf::bf16_t* value,
    uint32_t value_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t hc,
    uint32_t hidden,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (gate == nullptr || value == nullptr || output == nullptr || hc == 0u || hidden == 0u) {
        return bad("direct ple broadcast: invalid arguments");
    }
    ::shelf::kernel::PleBroadcastMulArgs args;
    args.gate = gate;
    args.value = value;
    args.output = output;
    args.rows = rows;
    args.hc = hc;
    args.hidden = hidden;
    args.gate_stride = gate_stride;
    args.value_stride = value_stride;
    args.output_stride = output_stride;
    const hipError_t error = ::shelf::kernel::launch_ple_broadcast_mul(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct ple broadcast launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_ple_conv(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    const ::shelf::bf16_t* weight,
    uint32_t weight_elements,
    uint32_t state_index,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto* ple_table_view =
        ctx.state_views.device_view_as<::shelf::state::PleConvStatePoolDeviceView>(
            ::shelf::state::kStateIdPleConv);
    ::shelf::kernel::PleConvStateView view = ctx.model_state.ple_conv;
    if (ple_table_view != nullptr) {
        view.base = ple_table_view->base;
        view.max_sequences = ple_table_view->max_sequences;
        view.channels = ple_table_view->channels;
        view.slot_stride = ple_table_view->slot_stride;
        view.layer_stride = ple_table_view->layer_stride;
        view.history_stride = ple_table_view->history_stride;
    }
    if (view.base == nullptr || view.max_sequences == 0u || view.channels == 0u ||
        view.slot_stride == 0u || view.layer_stride == 0u ||
        view.history_stride < view.channels) {
        return bad("direct ple conv: state pool missing");
    }
    if (input == nullptr || output == nullptr || weight == nullptr ||
        weight_elements < static_cast<std::uint64_t>(view.channels) * 4u) {
        return bad("direct ple conv: invalid arguments");
    }
    auto run_once = [&](HostExecutionContext& c) -> Status {
        const auto* requests = c.device_requests;
        const uint32_t num_requests =
            c.staged_request_count != 0u ? c.staged_request_count : c.num_requests;
        if (requests == nullptr || num_requests == 0u || c.actual_rows == 0u) {
            return bad("direct ple conv: requests missing");
        }
        ::shelf::kernel::PleConvArgs args;
        args.input = input;
        args.output = output;
        args.weight = weight;
        args.state = view.base;
        args.requests = requests;
        args.num_requests = num_requests;
        args.actual_rows = c.actual_rows;
        args.channels = view.channels;
        args.max_sequences = view.max_sequences;
        args.state_index = state_index;
        args.input_row_stride = input_stride;
        args.output_row_stride = output_stride;
        args.state_slot_stride = view.slot_stride;
        args.state_layer_stride = view.layer_stride;
        args.state_history_stride = view.history_stride;
        args.state_history_store = c.spec.ple_conv_history.store;
        args.history_rows = c.spec.ple_conv_history.rows;
        args.history_state_stride = c.spec.ple_conv_history.state_stride;
        const hipError_t error = ::shelf::kernel::launch_ple_conv(args, stream);
        if (error != hipSuccess) {
            return Status::hip_error("direct ple conv launch", hipGetErrorString(error),
                                     __FILE__, __LINE__);
        }
        record_physical_launch(1u);
        record_optimized_op();
        return Status::make_ok();
    };
    auto capture = [&](HostExecutionContext& c) -> Status {
        if (c.prefix_capture_targets == nullptr) return Status::make_ok();
        const auto& src_ple = c.model_state.ple_conv;
        const auto& dst_ple = c.prefix_capture_ple_conv;
        if (src_ple.base == nullptr || dst_ple.base == nullptr ||
            src_ple.layer_stride == 0u || dst_ple.layer_stride != src_ple.layer_stride) {
            return bad("direct prefix capture ple state unavailable");
        }
        const std::size_t bytes =
            static_cast<std::size_t>(src_ple.layer_stride) * sizeof(::shelf::bf16_t);
        for (uint32_t k = 0u; k < c.prefix_capture_count; ++k) {
            const uint32_t src_slot = c.prefix_capture_targets[k].source_slot;
            const uint32_t dst_slot = c.prefix_capture_targets[k].destination_slot;
            if (src_slot >= src_ple.max_sequences || dst_slot >= dst_ple.max_sequences) {
                return bad("direct prefix capture ple slot out of range");
            }
            const auto* src = src_ple.base +
                static_cast<uint64_t>(src_slot) * src_ple.slot_stride +
                static_cast<uint64_t>(state_index) * src_ple.layer_stride;
            auto* dst = dst_ple.base +
                static_cast<uint64_t>(dst_slot) * dst_ple.slot_stride +
                static_cast<uint64_t>(state_index) * dst_ple.layer_stride;
            const hipError_t err =
                hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("direct prefix capture ple conv",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        return Status::make_ok();
    };
    return direct_prefix_capture_two_phase(ctx, run_once, capture);
}

}  // namespace shelf::execution
