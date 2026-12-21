#include <shelf/inference/execution/gdn_conv_dispatch.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/kernels/arch/gdn/conv1d.h>
#include <shelf/inference/execution/decode_perf_stats.h>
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

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cmath>

namespace shelf::execution {
namespace {

bool gdn_conv_ranges_disjoint(const void* a, size_t a_bytes,
                              const void* b, size_t b_bytes) {
    const uintptr_t ab = reinterpret_cast<uintptr_t>(a);
    const uintptr_t bb = reinterpret_cast<uintptr_t>(b);
    return ab + a_bytes <= bb || bb + b_bytes <= ab;
}

Result<::shelf::kernel::GdnConv1dArgs> build_gdn_conv1d_args_direct(
    uint32_t state_index,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    const ::shelf::bf16_t* conv_weight,
    uint32_t conv_dim,
    float* output,
    uint32_t output_row_stride,
    const HostExecutionContext& ctx) {
    const auto* gdn_table_view =
        ctx.state_views.device_view_as<::shelf::state::GdnStatePoolDeviceView>(
            ::shelf::state::kStateIdGdn);
    const ::shelf::state::GdnStatePoolDeviceView& gdn =
        gdn_table_view != nullptr ? *gdn_table_view : ctx.model_state.gdn;
    if (gdn.conv_base == nullptr || gdn.num_gdn_states == 0u ||
        gdn.max_sequences == 0u || gdn.conv_dim == 0u || gdn.conv_history != 3u ||
        state_index >= gdn.num_gdn_states || gdn.conv_dim != conv_dim ||
        gdn.conv_slot_stride == 0u || gdn.conv_layer_stride == 0u ||
        gdn.conv_history_stride < gdn.conv_dim) {
        return Status::invalid_state("direct gdn conv1d: invalid gdn state pool",
                                     __FILE__, __LINE__);
    }
    if (input == nullptr || conv_weight == nullptr ||
        input_row_stride < conv_dim || (output != nullptr && output_row_stride < conv_dim)) {
        return Status::invalid_argument("direct gdn conv1d: invalid tensor args",
                                        __FILE__, __LINE__);
    }
    const ::shelf::runtime::DeviceRequestDescriptor* requests = ctx.staged_requests;
    const uint32_t num_requests = ctx.staged_request_count;
    const uint32_t verify_requests = ctx.staged_verify_request_count;
    const bool all_verify_requests =
        verify_requests != 0u && verify_requests == num_requests;
    const uint32_t actual_rows = ctx.actual_rows;
    if (requests == nullptr || ctx.device_requests == nullptr ||
        num_requests == 0u || actual_rows == 0u) {
        return Status::invalid_state("direct gdn conv1d: missing requests",
                                     __FILE__, __LINE__);
    }
    uint32_t max_request_rows = 0u;
    for (uint32_t r = 0u; r < num_requests; ++r) {
        if (requests[r].request_handle.slot >= gdn.max_sequences) {
            return Status::invalid_state("direct gdn conv1d: sequence slot out of range",
                                         __FILE__, __LINE__);
        }
        if (requests[r].row_count > max_request_rows) max_request_rows = requests[r].row_count;
    }

    ::shelf::kernel::GdnConv1dArgs args{};
    args.input = input;
    args.output = output;
    args.conv_weight = conv_weight;
    args.conv_state = gdn.conv_base;
    args.requests = ctx.device_requests;
    args.num_requests = num_requests;
    args.actual_rows = actual_rows;
    args.max_request_rows = max_request_rows;
    args.input_row_stride = input_row_stride;
    args.output_row_stride = output_row_stride;
    args.conv_dim = gdn.conv_dim;
    args.conv_history = gdn.conv_history;
    args.state_index = state_index;
    args.max_sequences = gdn.max_sequences;
    args.conv_slot_stride = gdn.conv_slot_stride;
    args.conv_layer_stride = gdn.conv_layer_stride;
    args.conv_history_stride = gdn.conv_history_stride;
    const GdnSpecHistoryDeviceView& hist = ctx.spec.gdn_spec_history;
    const bool mixed_verify = verify_requests != 0u && !all_verify_requests;
    if ((ctx.role == ::shelf::runtime::ExecutionRole::Verify || mixed_verify) &&
        hist.conv_history != nullptr && hist.capture_rows != 0u) {
        args.conv_history_store = hist.conv_history;
        args.conv_history_row_stride = hist.conv_row_stride;
        args.capture_rows = hist.capture_rows;
        args.capture_verify_only = mixed_verify ? 1u : 0u;
    }
    args.row_parent = ctx.spec.tree_row_parent;
    if (ctx.spec.tree_row_parent != nullptr) {
        if (args.conv_history_store == nullptr) {
            return Status::invalid_state("gdn-conv tree requires spec history capture",
                                         __FILE__, __LINE__);
        }
        if (args.capture_rows < actual_rows) {
            return Status::invalid_state("gdn-conv tree capture rows too small",
                                         __FILE__, __LINE__);
        }
    }
    return args;
}

Status capture_gdn_conv_prefix_state(
    uint32_t state_index, const HostExecutionContext& ctx, hipStream_t stream) {
    if (ctx.prefix_capture_count == 0u || ctx.prefix_capture_targets == nullptr) {
        return Status::make_ok();
    }
    const auto& src_gdn = ctx.model_state.gdn;
    const auto& dst_gdn = ctx.prefix_capture_gdn;
    if (src_gdn.conv_base == nullptr || dst_gdn.conv_base == nullptr ||
        state_index >= src_gdn.num_gdn_states) {
        return Status::invalid_state("prefix capture conv state unavailable",
                                     __FILE__, __LINE__);
    }
    const std::size_t bytes =
        static_cast<std::size_t>(src_gdn.conv_history) *
        src_gdn.conv_history_stride * sizeof(shelf::bf16_t);
    for (uint32_t k = 0u; k < ctx.prefix_capture_count; ++k) {
        const uint32_t src_slot = ctx.prefix_capture_targets[k].source_slot;
        const uint32_t dst_slot = ctx.prefix_capture_targets[k].destination_slot;
        if (src_slot >= src_gdn.max_sequences || dst_slot >= dst_gdn.max_sequences) {
            return Status::invalid_state("prefix capture conv slot out of range",
                                         __FILE__, __LINE__);
        }
        const auto* src = src_gdn.conv_base +
            static_cast<uint64_t>(src_slot) * src_gdn.conv_slot_stride +
            static_cast<uint64_t>(state_index) * src_gdn.conv_layer_stride;
        auto* dst = dst_gdn.conv_base +
            static_cast<uint64_t>(dst_slot) * dst_gdn.conv_slot_stride +
            static_cast<uint64_t>(state_index) * dst_gdn.conv_layer_stride;
        const hipError_t err = hipMemcpyAsync(dst, src, bytes, hipMemcpyDeviceToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("prefix capture gdn conv", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

}

Status direct_gdn_conv1d(
    uint32_t state_index,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    const ::shelf::bf16_t* conv_weight,
    uint32_t conv_dim,
    float* output,
    uint32_t output_row_stride,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.actual_rows == 0u) return Status::make_ok();
    auto run_once = [&](HostExecutionContext& cur_ctx) -> Status {
        auto args_res = build_gdn_conv1d_args_direct(
            state_index, input, input_row_stride, conv_weight, conv_dim,
            output, output_row_stride, cur_ctx);
        if (!args_res.ok()) return args_res.status();
        const hipError_t herr =
            ::shelf::kernel::launch_gdn_conv1d_bf16_f32(args_res.value(), stream);
        if (herr != hipSuccess) {
            return Status::hip_error("direct gdn-conv1d launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
        record_physical_launch(1);
        record_optimized_op();
        return Status::make_ok();
    };
    if (ctx.prefix_capture_count == 0u) return run_once(ctx);

    struct Guard {
        HostExecutionContext& c;
        const ::shelf::runtime::DeviceRequestDescriptor* dev_req;
        const ::shelf::runtime::DeviceRequestDescriptor* stg_req;
        ::shelf::runtime::DeviceBatchContext* bctx;
        uint32_t num_req;
        uint32_t stg_count;
        uint32_t stg_verify;
        ~Guard() {
            c.device_requests = dev_req;
            c.staged_requests = stg_req;
            c.batch_context = bctx;
            c.num_requests = num_req;
            c.staged_request_count = stg_count;
            c.staged_verify_request_count = stg_verify;
        }
    } guard{ctx, ctx.device_requests, ctx.staged_requests, ctx.batch_context,
            ctx.num_requests, ctx.staged_request_count, ctx.staged_verify_request_count};
    ctx.device_requests = ctx.prefix_capture_phase1_device_requests;
    ctx.staged_requests = ctx.prefix_capture_phase1_staged_requests;
    ctx.batch_context = ctx.prefix_capture_phase1_batch_context;
    Status st = run_once(ctx);
    if (!st.ok()) return st;
    st = capture_gdn_conv_prefix_state(state_index, ctx, stream);
    if (!st.ok()) return st;
    ctx.device_requests = ctx.prefix_capture_phase2_device_requests;
    ctx.staged_requests = ctx.prefix_capture_phase2_staged_requests;
    ctx.batch_context = ctx.prefix_capture_phase2_batch_context;
    ctx.num_requests = ctx.prefix_capture_count;
    ctx.staged_request_count = ctx.prefix_capture_count;
    ctx.staged_verify_request_count = ctx.prefix_capture_phase2_verify_count;
    return run_once(ctx);
}

Result<bool> direct_gdn_conv1d_silu_qk_fused(
    uint32_t state_index,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    const ::shelf::bf16_t* conv_weight,
    uint32_t conv_dim,
    uint32_t qk_dim,
    float* q_out,
    uint32_t q_out_stride,
    float* k_out,
    uint32_t k_out_stride,
    ::shelf::bf16_t* v_out,
    uint32_t v_out_stride,
    float q_eps,
    float k_eps,
    float q_scale,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.actual_rows == 0u) return true;
    if (ctx.prefix_capture_count != 0u || ctx.value_trace != nullptr ||
        ctx.layer_override_count != 0u || ctx.model_state.gdn.head_k != 128u ||
        (conv_dim & 127u) != 0u || qk_dim == 0u || (qk_dim & 127u) != 0u ||
        qk_dim > conv_dim / 2u ||
        q_out == nullptr || k_out == nullptr || v_out == nullptr ||
        q_out_stride < qk_dim || (q_out_stride & 3u) != 0u ||
        k_out_stride < qk_dim || (k_out_stride & 3u) != 0u ||
        v_out_stride < (conv_dim - 2u * qk_dim) || (v_out_stride & 3u) != 0u ||
        !std::isfinite(q_eps) || !std::isfinite(k_eps) || !std::isfinite(q_scale)) {
        return false;
    }
    auto args_res = build_gdn_conv1d_args_direct(
        state_index, input, input_row_stride, conv_weight, conv_dim, nullptr, 0u, ctx);
    if (!args_res.ok()) return false;
    const auto& cargs = args_res.value();
    if (cargs.row_parent != nullptr || cargs.conv_history_store != nullptr ||
        cargs.conv_history != 3u) {
        return false;
    }
    const size_t rows = cargs.actual_rows;
    const size_t in_bytes =
        (static_cast<size_t>(rows - 1u) * cargs.input_row_stride + conv_dim) * 2u;
    const size_t q_bytes =
        (static_cast<size_t>(rows - 1u) * q_out_stride + qk_dim) * 4u;
    const size_t k_bytes =
        (static_cast<size_t>(rows - 1u) * k_out_stride + qk_dim) * 4u;
    const size_t v_dim = conv_dim - 2u * qk_dim;
    const size_t v_bytes =
        v_dim == 0u ? 0u : (static_cast<size_t>(rows - 1u) * v_out_stride + v_dim) * 2u;
    if (!gdn_conv_ranges_disjoint(cargs.input, in_bytes, q_out, q_bytes) ||
        !gdn_conv_ranges_disjoint(cargs.input, in_bytes, k_out, k_bytes) ||
        !gdn_conv_ranges_disjoint(cargs.input, in_bytes, v_out, v_bytes) ||
        !gdn_conv_ranges_disjoint(q_out, q_bytes, k_out, k_bytes) ||
        !gdn_conv_ranges_disjoint(q_out, q_bytes, v_out, v_bytes) ||
        !gdn_conv_ranges_disjoint(k_out, k_bytes, v_out, v_bytes)) {
        return false;
    }

    ::shelf::kernel::GdnConv1dSiluQkFusedArgs fargs{};
    fargs.input = cargs.input;
    fargs.conv_weight = cargs.conv_weight;
    fargs.conv_state = cargs.conv_state;
    fargs.q_out = q_out;
    fargs.k_out = k_out;
    fargs.v_out = v_out;
    fargs.requests = cargs.requests;
    fargs.num_requests = cargs.num_requests;
    fargs.actual_rows = cargs.actual_rows;
    fargs.max_request_rows = cargs.max_request_rows;
    fargs.input_row_stride = cargs.input_row_stride;
    fargs.q_out_stride = q_out_stride;
    fargs.k_out_stride = k_out_stride;
    fargs.v_out_stride = v_out_stride;
    fargs.conv_dim = conv_dim;
    fargs.qk_dim = qk_dim;
    fargs.group_size = 128u;
    fargs.conv_history = cargs.conv_history;
    fargs.state_index = cargs.state_index;
    fargs.max_sequences = cargs.max_sequences;
    fargs.conv_slot_stride = cargs.conv_slot_stride;
    fargs.conv_layer_stride = cargs.conv_layer_stride;
    fargs.conv_history_stride = cargs.conv_history_stride;
    fargs.q_eps = q_eps;
    fargs.k_eps = k_eps;
    fargs.q_scale = q_scale;

    const hipError_t herr =
        ::shelf::kernel::launch_gdn_conv1d_silu_qk_fused(fargs, stream);
    if (herr == hipErrorInvalidValue) return false;
    if (herr != hipSuccess) {
        return Status::hip_error("direct gdn-conv1d-silu-qk fused launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1);
    for (uint32_t k = 0u; k < 5u; ++k) record_optimized_op();
    return true;
}

}
