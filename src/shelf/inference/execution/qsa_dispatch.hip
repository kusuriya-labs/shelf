#include <shelf/inference/execution/qsa_dispatch.h>

#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/state/state_spec.h>
#include <shelf/inference/execution/model_dispatch_state.h>
#include <shelf/kernels/arch/qsa/qsa_key_cache.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/kernels/arch/qsa/qsa_sparse.h>
#include <shelf/runtime/program/qsa_mask_policy.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace shelf::execution {

using ::shelf::runtime::DispatchBinding;
using ::shelf::runtime::KernelId;
using ::shelf::runtime::PrimitiveStateKind;
using ::shelf::runtime::Program;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueId;
using ::shelf::runtime::ValueRowDomain;

QsaTwoStageGraphKey qsa_two_stage_graph_key(const HostExecutionContext& ctx) noexcept {
    QsaTwoStageGraphKey key{};
    const auto& qsa = ctx.model_state.qsa;
    if (!qsa.coarse_base || !qsa.compress_ratio) return key;
    key.config = kernel::qsa_two_stage_config();
    if (!ctx.staged_requests || !ctx.staged_request_count || !key.config.enabled) return key;
    uint32_t min_prefix = UINT32_MAX;
    for (uint32_t i = 0; i < ctx.staged_request_count; ++i) {
        const auto& req = ctx.staged_requests[i];
        if (req.row_count) min_prefix = std::min(min_prefix, req.prefix_length);
    }
    key.all_prefixes_long = min_prefix != UINT32_MAX && min_prefix / qsa.compress_ratio >= key.config.min_blocks;
    return key;
}

namespace {

static_assert(::shelf::runtime::kQsaSelectHeadDim == ::shelf::kernel::kQsaHeadDim);
static_assert(::shelf::runtime::kQsaSelectChunkBlocks == ::shelf::kernel::kQsaSelectChunk);
static_assert(::shelf::runtime::kQsaSelectMaxTopK == ::shelf::kernel::kQsaSelectMaxTopK);
static_assert(::shelf::runtime::kQsaScoreRowTileMax == ::shelf::kernel::kQsaScoreRowTile);
static_assert(::shelf::runtime::kQsaSparseBlockTokens == ::shelf::kernel::kQsaSparseBlockTokens);
static_assert(::shelf::runtime::kQsaTopkWorkspaceBytes ==
              static_cast<uint64_t>(::shelf::kernel::kQsaScoreRowTile) * 2u *
                  ::shelf::kernel::kQsaSelectMaxTopK *
                  (sizeof(float) + sizeof(int32_t)));

Status bad(const char* msg) {
    return Status::invalid_state(msg, __FILE__, __LINE__);
}

uint32_t qsa_active_block_limit(const ::shelf::kernel::QsaSelectBatchArgs& args,
                                const HostExecutionContext& ctx,
                                uint32_t tile_max_seq_len) {
    uint32_t max_vis = ctx.capturing_graph ? ctx.spec.max_visible_tokens : tile_max_seq_len;
    if (max_vis == 0u) max_vis = ctx.spec.max_visible_tokens;
    return ::shelf::execution::qsa_active_block_limit(
        args.blocks, args.compress_ratio, max_vis, ctx.capturing_graph);
}

const ::shelf::runtime::StateBinding* find_state_binding(const Program& program,
                                                         uint32_t descriptor_slot) {
    if (descriptor_slot == 0u) return nullptr;
    for (const auto& state : program.states) {
        if (state.slot + 1u == descriptor_slot) return &state;
    }
    return nullptr;
}

bool qsa_view_ready(const ::shelf::state::QsaKeyStatePoolDeviceView& view) {
    if (::shelf::state::qsa_index_has_scale(view.index_dtype) &&
        view.pooled_scales_base == nullptr) {
        return false;
    }
    return view.pooled_base != nullptr && view.partial_base != nullptr &&
           view.pool_count_base != nullptr && view.partial_count_base != nullptr &&
           view.max_sequences != 0u && view.max_blocks != 0u &&
           view.compress_ratio != 0u && view.head_dim != 0u;
}

}  // namespace

static Result<OptimizedLaunchResult> launch_key_cache(
    const Program& program, const DispatchBinding& b, HostExecutionContext& ctx,
    hipStream_t stream, const ::shelf::kernel::QsaDecodePrep* prep) {
    if (b.input_count != 1u || b.output_count != 0u)
        return bad("qsa key cache: bad io count");
    const auto* state = find_state_binding(program, b.descriptor_slot);
    if (state == nullptr || state->kind != PrimitiveStateKind::QSA_KEY_STATE)
        return bad("qsa key cache: state binding missing");
    const auto* qsa_table_view = ctx.state_views.device_view_as<::shelf::state::QsaKeyStatePoolDeviceView>(
        ::shelf::state::kStateIdQsaKey);
    const ::shelf::state::QsaKeyStatePoolDeviceView& view =
        qsa_table_view != nullptr ? *qsa_table_view : ctx.model_state.qsa;
    if (!qsa_view_ready(view)) return bad("qsa key cache: state pool missing");
    if (b.group_size != view.compress_ratio || b.flags != view.max_blocks)
        return bad("qsa key cache: geometry differs from the state pool");
    if (b.parameter_index0 >= ctx.host_parameter_count || ctx.host_parameters == nullptr)
        return bad("qsa key cache: norm parameter missing");
    const auto& weight = ctx.host_parameters[b.parameter_index0];
    if (weight.device_ptr == nullptr || weight.dtype != ValueDType::BF16 ||
        weight.elements < view.head_dim) {
        return bad("qsa key cache: norm parameter invalid");
    }

    ::shelf::kernel::QsaKeyCacheBatchArgs args;
    args.norm_weight = static_cast<const ::shelf::bf16_t*>(weight.device_ptr);
    args.pooled_base = view.pooled_base;
    args.pooled_scales_base = view.pooled_scales_base;
    args.coarse_base = view.coarse_base;
    args.partial_base = view.partial_base;
    args.pool_count_base = view.pool_count_base;
    args.partial_count_base = view.partial_count_base;
    args.partial_history = ctx.spec.qsa_spec_history.partial;
    args.count_history = ctx.spec.qsa_spec_history.counts;
    args.history_rows = ctx.spec.qsa_spec_history.rows;
    args.history_partial_state_stride =
        ctx.spec.qsa_spec_history.partial_state_stride;
    args.history_count_state_stride = ctx.spec.qsa_spec_history.count_state_stride;
    args.max_sequences = view.max_sequences;
    if (state->state_index >= view.num_qsa_states)
        return bad("qsa state_index out of range");
    args.state_index = state->state_index;
    args.max_blocks = view.max_blocks;
    args.max_coarse_blocks = view.max_coarse_blocks;
    args.head_dim = view.head_dim;
    args.compress_ratio = b.group_size;
    args.rotary_dim = b.rotary_dim;
    args.pooled_slot_stride = view.pooled_slot_stride;
    args.pooled_layer_stride = view.pooled_layer_stride;
    args.pooled_scale_slot_stride = view.scale_slot_stride();
    args.pooled_scale_layer_stride = view.scale_layer_stride();
    args.coarse_slot_stride = view.coarse_slot_stride;
    args.coarse_layer_stride = view.coarse_layer_stride;
    args.partial_slot_stride = view.partial_slot_stride;
    args.partial_layer_stride = view.partial_layer_stride;
    args.count_slot_stride = view.count_slot_stride;
    args.count_layer_stride = view.count_layer_stride;
    args.index_dtype = static_cast<uint32_t>(view.index_dtype);
    args.theta = b.scalar_a;
    args.position_scale = b.scalar_b;
    args.inv_freq = ctx.rope_inv_freq;

    const auto& replay = ctx.spec.qsa_replay;
    if (replay.rows != 0u) {
        const auto& history = ctx.spec.qsa_spec_history;
        if (history.key_journal == nullptr || history.journal_state_stride == 0u)
            return bad("qsa key cache: replay journal missing");
        if (replay.row_map == nullptr || replay.positions == nullptr)
            return bad("qsa key cache: replay inputs missing");
        if (state->state_index >= view.num_qsa_states)
            return bad("qsa key cache: state index out of range");
        args.raw_keys = history.key_journal +
            static_cast<std::uint64_t>(state->state_index) *
                history.journal_state_stride;
        args.positions = replay.positions;
        args.requests = nullptr;
        args.raw_row_map = replay.row_map;
        args.raw_row_stride = view.head_dim;
        args.num_requests = 1u;
        args.actual_rows = replay.rows;
        args.replay_slot = replay.slot;
        args.replay_rows = replay.rows;
        const hipError_t error = ::shelf::kernel::launch_qsa_key_cache_batch(args, stream);
        if (error != hipSuccess)
            return Status::hip_error("qsa key cache replay launch",
                                     hipGetErrorString(error), __FILE__, __LINE__);
        record_physical_launch(1u);
        record_optimized_op();
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
    }

    auto in = resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!in.ok()) return in.status();
    if (in.value().dtype != ValueDType::BF16 ||
        in.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        in.value().feature_count != view.head_dim || in.value().ptr == nullptr) {
        return bad("qsa key cache: value contract mismatch");
    }
    const auto* requests =
        ctx.device_requests != nullptr ? ctx.device_requests : ctx.staged_requests;
    const uint32_t num_requests = ctx.staged_request_count != 0u ? ctx.staged_request_count
                                                                : ctx.num_requests;
    if (requests == nullptr || num_requests == 0u || ctx.actual_rows == 0u ||
        ctx.row_positions == nullptr) {
        return bad("qsa key cache: requests missing");
    }
    args.raw_keys = static_cast<const ::shelf::bf16_t*>(in.value().ptr);
    args.positions = ctx.row_positions;
    args.requests = requests;
    args.num_requests = num_requests;
    args.actual_rows = ctx.actual_rows;
    args.raw_row_stride = in.value().row_stride;
    if (ctx.spec.qsa_spec_history.key_journal != nullptr &&
        ctx.spec.qsa_spec_history.journal_state_stride != 0u) {
        args.key_journal = ctx.spec.qsa_spec_history.key_journal +
            static_cast<std::uint64_t>(state->state_index) *
                ctx.spec.qsa_spec_history.journal_state_stride;
        args.journal_rows = ctx.spec.qsa_spec_history.rows;
    }
    if (prep != nullptr) {
        const hipError_t error = ::shelf::kernel::launch_qsa_decode_prep(args, *prep, stream);
        if (error != hipSuccess)
            return Status::hip_error("qsa decode prep", hipGetErrorString(error),
                                     __FILE__, __LINE__);
        record_physical_launch(1u);
        record_optimized_op(3u);
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched, 3u};
    }
    // Prefill blocks are independent: one CTA per compressed block removes the serial
    // per-token loop. Speculative snapshots still need the ordered path, and the block
    // kernel needs a compress ratio >= 2 to form a block. Measured on R9700 the block
    // path (2 launches) beats the serial path from ~64 rows and is flat in rows; below
    // that the extra launch dominates.
    const bool parallel_blocks = args.partial_history == nullptr &&
                                 args.compress_ratio >= 2u &&
                                 args.actual_rows >= 64u;
    const hipError_t error = parallel_blocks
                                 ? ::shelf::kernel::launch_qsa_key_cache_blocks(args, stream)
                                 : ::shelf::kernel::launch_qsa_key_cache_batch(args, stream);
    if (error != hipSuccess)
        return Status::hip_error("qsa key cache launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_qsa_key_cache(
    const Program& program, const DispatchBinding& b, HostExecutionContext& ctx,
    hipStream_t stream) {
    return launch_key_cache(program, b, ctx, stream, nullptr);
}

Result<OptimizedLaunchResult> try_launch_qsa_decode_prep(
    const Program& program, size_t index, HostExecutionContext& ctx, hipStream_t stream) {
    const OptimizedLaunchResult skip{};
    if (index + 2u >= program.dispatches.size()) return skip;
    const auto& q = program.dispatches[index];
    const auto& rope = program.dispatches[index + 1u];
    const auto& cache = program.dispatches[index + 2u];
    if (q.kernel_id != KernelId::RMS_NORM || rope.kernel_id != KernelId::QSA_ROPE ||
        cache.kernel_id != KernelId::QSA_KEY_CACHE) {
        return skip;
    }
    if (ctx.num_prefill_requests != 0u || ctx.num_verify_requests != 0u ||
        ctx.prefix_capture_count != 0u || ctx.spec.qsa_replay.rows != 0u ||
        ctx.staged_requests == nullptr || ctx.device_requests == nullptr ||
        ctx.actual_rows == 0u || ctx.actual_rows != ctx.staged_request_count ||
        (ctx.num_requests != 0u && ctx.num_requests != ctx.staged_request_count) ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        q.input_count != 1u || q.output_count != 1u ||
        rope.input_count != 1u || rope.output_count != 1u ||
        cache.input_count != 1u || cache.output_count != 0u ||
        q.output_slots[0] != rope.input_slots[0] ||
        rope.flags != ::shelf::kernel::kQsaHeadDim || rope.group_size != 4u ||
        cache.group_size == 0u || cache.group_size > 4u ||
        rope.rotary_dim != cache.rotary_dim ||
        rope.scalar_a != cache.scalar_a || rope.scalar_b != cache.scalar_b) {
        return skip;
    }
    for (uint32_t r = 0u; r < ctx.staged_request_count; ++r) {
        if (ctx.staged_requests[r].row_count != 1u) return skip;
    }
    const auto* q_normed_val = program.find_value(ValueId{q.output_slots[0]});
    if (q_normed_val == nullptr ||
        q_normed_val->storage != ::shelf::runtime::ValueStorage::WORKSPACE ||
        q_normed_val->row_domain != ValueRowDomain::TOKEN_ROWS ||
        q_normed_val->slot >= program.workspace.ranges.size() ||
        program.workspace.ranges[q_normed_val->slot].last_command != index + 1u) {
        return skip;
    }
    PhysicalRmsNormLaunch qn{};
    auto qs = resolve_rmsnorm_physical(program, q, ctx, qn);
    if (!qs.ok()) return qs.status();
    if (qs.value() != PhysicalResolveStatus::Applicable ||
        qn.variant != PhysicalRmsNormVariant::Bf16PgOnePlus ||
        qn.rows != ctx.actual_rows ||
        qn.features != 4u * ::shelf::kernel::kQsaHeadDim ||
        qn.group_size != ::shelf::kernel::kQsaHeadDim ||
        qn.input_row_stride < 4u * ::shelf::kernel::kQsaHeadDim) {
        return skip;
    }
    auto k_in = resolve_host_value(program, ValueId{cache.input_slots[0]}, ctx);
    if (!k_in.ok()) return k_in.status();
    if (k_in.value().ptr == nullptr || k_in.value().dtype != ValueDType::BF16 ||
        k_in.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        k_in.value().feature_count != ::shelf::kernel::kQsaHeadDim ||
        k_in.value().row_stride < ::shelf::kernel::kQsaHeadDim) {
        return skip;
    }
    auto out = resolve_host_value(program, ValueId{rope.output_slots[0]}, ctx);
    if (!out.ok()) return out.status();
    if (out.value().ptr == nullptr || out.value().dtype != ValueDType::BF16 ||
        out.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        out.value().feature_count != 4u * ::shelf::kernel::kQsaHeadDim ||
        out.value().row_stride < 4u * ::shelf::kernel::kQsaHeadDim) {
        return skip;
    }
    const auto dest = reinterpret_cast<uintptr_t>(out.value().ptr);
    const auto k_ptr = reinterpret_cast<uintptr_t>(k_in.value().ptr);
    const size_t rows = ctx.actual_rows;
    const auto overlaps = [&](uintptr_t input, size_t stride, size_t features) {
        return dest < input + ((rows - 1u) * stride + features) * sizeof(bf16_t) &&
               input < dest + ((rows - 1u) * out.value().row_stride +
                               4u * ::shelf::kernel::kQsaHeadDim) * sizeof(bf16_t);
    };
    if (overlaps(k_ptr, k_in.value().row_stride, ::shelf::kernel::kQsaHeadDim) ||
        (overlaps(qn.input, qn.input_row_stride, 4u * ::shelf::kernel::kQsaHeadDim) &&
         (qn.input != dest || qn.input_row_stride != out.value().row_stride))) {
        return skip;
    }
    const ::shelf::kernel::QsaDecodePrep prep{
        reinterpret_cast<const bf16_t*>(qn.input),
        reinterpret_cast<const bf16_t*>(qn.weight),
        static_cast<bf16_t*>(out.value().ptr),
        qn.input_row_stride,
        out.value().row_stride,
        qn.eps};
    return launch_key_cache(program, cache, ctx, stream, &prep);
}

Result<OptimizedLaunchResult> try_launch_qsa_select(
    const Program& program, const DispatchBinding& b, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (b.input_count != 1u || b.output_count != 1u)
        return bad("qsa select: bad io count");
    const auto* state = find_state_binding(program, b.descriptor_slot);
    if (state == nullptr || state->kind != PrimitiveStateKind::QSA_KEY_STATE)
        return bad("qsa select: state binding missing");
    const auto* qsa_table_view = ctx.state_views.device_view_as<::shelf::state::QsaKeyStatePoolDeviceView>(
        ::shelf::state::kStateIdQsaKey);
    const ::shelf::state::QsaKeyStatePoolDeviceView& view =
        qsa_table_view != nullptr ? *qsa_table_view : ctx.model_state.qsa;
    if (!qsa_view_ready(view)) return bad("qsa select: state pool missing");
    if (b.flags != view.max_blocks ||
        static_cast<uint32_t>(b.scalar_b) != view.compress_ratio)
        return bad("qsa select: geometry differs from the state pool");
    auto q = resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!q.ok()) return q.status();
    auto mask = resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!mask.ok()) return mask.status();
    if (q.value().dtype != ValueDType::BF16 ||
        q.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        q.value().feature_count !=
            static_cast<uint64_t>(b.group_size) * b.rotary_dim ||
        mask.value().dtype != ValueDType::U8 ||
        mask.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        mask.value().feature_count == 0u ||
        q.value().ptr == nullptr || mask.value().ptr == nullptr) {
        return bad("qsa select: value contract mismatch");
    }
    const uint64_t mask_capacity_blocks =
        static_cast<uint64_t>(mask.value().feature_count) * 8u;
    const bool mask_covers_all_blocks = mask_capacity_blocks >= b.flags;
    if (ctx.row_sequence_slots == nullptr || ctx.row_positions == nullptr)
        return bad("qsa select: row metadata missing");
    const uint32_t rows = ctx.actual_rows;
    ctx.qsa_dense_blocks = nullptr;
    ctx.qsa_dense_counts = nullptr;
    ctx.qsa_dense_mask_ptr = nullptr;
    ctx.qsa_dense_row_stride = 0u;
    ctx.qsa_dense_rows = 0u;
    if (rows == 0u) return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (b.compute_spec != 0u && ctx.spec.max_visible_tokens != 0u &&
        (ctx.spec.max_visible_tokens + ::shelf::kernel::kQsaSparseBlockTokens - 1u) /
                ::shelf::kernel::kQsaSparseBlockTokens <=
            b.compute_spec) {
        const uint32_t vis_blocks =
            (ctx.spec.max_visible_tokens + ::shelf::kernel::kQsaSparseBlockTokens - 1u) /
            ::shelf::kernel::kQsaSparseBlockTokens;
        if (mask_capacity_blocks < vis_blocks) {
            return bad("qsa select: block mask smaller than budget");
        }
        const hipError_t error = hipMemsetAsync(
            mask.value().ptr, 0xFF,
            static_cast<std::size_t>(rows) * mask.value().row_stride, stream);
        if (error != hipSuccess)
            return Status::hip_error("qsa select budget mask", hipGetErrorString(error),
                                     __FILE__, __LINE__);
        record_physical_launch(1u);
        record_optimized_op();
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
    }

    ::shelf::kernel::QsaSelectBatchArgs args;
    args.q = static_cast<const ::shelf::bf16_t*>(q.value().ptr);
    args.pooled_base = view.pooled_base;
    args.pooled_scales_base = view.pooled_scales_base;
    args.block_mask = static_cast<uint8_t*>(mask.value().ptr);
    args.row_sequence_slots = ctx.row_sequence_slots;
    args.positions = ctx.row_positions;
    args.rows = rows;
    args.blocks = b.flags;
    args.n_heads = b.group_size;
    args.head_dim = b.rotary_dim;
    args.compress_ratio = static_cast<uint32_t>(b.scalar_b);
    if (state->state_index >= view.num_qsa_states)
        return bad("qsa state_index out of range");
    args.state_index = state->state_index;
    args.max_sequences = view.max_sequences;
    args.top_k = b.compute_spec;
    args.q_row_stride = q.value().row_stride;
    args.mask_row_bytes = mask.value().row_stride;
    args.pooled_slot_stride = view.pooled_slot_stride;
    args.pooled_layer_stride = view.pooled_layer_stride;
    args.pooled_scale_slot_stride = view.scale_slot_stride();
    args.pooled_scale_layer_stride = view.scale_layer_stride();
    args.index_dtype = static_cast<uint32_t>(view.index_dtype);
    args.scale = b.scalar_a;
    // The tiled path scores and selects per staged request slice, so it needs the staged
    // descriptors to cover every actual row. A padded tail has no slice, and its stale
    // positions would select blocks that were never scored.
    uint64_t staged_rows = 0u;
    if (ctx.staged_requests != nullptr) {
        for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
            staged_rows += ctx.staged_requests[i].row_count;
        }
    }
    const bool staged_covers_rows =
        ctx.staged_requests != nullptr && ctx.staged_request_count != 0u &&
        staged_rows == args.rows;
    if (staged_covers_rows &&
        ctx.qsa_scores != nullptr && ctx.qsa_topk_scores != nullptr &&
        ctx.qsa_topk_indices != nullptr && ctx.staged_requests != nullptr &&
        ctx.staged_request_count != 0u && args.rows >= 1u &&
        args.n_heads == 4u && args.head_dim == ::shelf::kernel::kQsaHeadDim) {
        constexpr uint32_t kMaxSlices = 65535u;
        const auto* reqs = ctx.staged_requests;
        const uint32_t req_count = ctx.staged_request_count;
        if (req_count <= kMaxSlices) {
            uint32_t batch_max_seq_len = 0u;
            for (uint32_t i = 0u; i < req_count; ++i) {
                if (reqs[i].row_count == 0u) continue;
                if (reqs[i].sequence_length > batch_max_seq_len)
                    batch_max_seq_len = reqs[i].sequence_length;
            }
            const uint32_t batch_active_blocks =
                qsa_active_block_limit(args, ctx, batch_max_seq_len);
            const auto stage_key = qsa_two_stage_graph_key(ctx);
            const auto& two_stage_cfg = stage_key.config;
            const uint32_t batch_coarse_blocks = batch_active_blocks >> 4u;
            const uint32_t coarse_top_m = two_stage_cfg.coarse_top_m;
            const uint32_t coarse_stride =
                batch_coarse_blocks != 0u ? ((batch_coarse_blocks + 31u) & ~31u) : 0u;
            const uint64_t score_floats =
                static_cast<uint64_t>(::shelf::kernel::kQsaScoreRowTile) *
                ::shelf::kernel::kQsaScoreBlockTile;
            const uint32_t fine_stride = ((coarse_top_m + 1u) * 16u + 31u) & ~31u;
            const uint32_t coarse_sel_stride = (coarse_top_m + 1u + 3u) & ~3u;
            const uint32_t two_stage_row_tile =
                (coarse_stride != 0u && fine_stride != 0u)
                    ? static_cast<uint32_t>(std::min<uint64_t>(
                          ::shelf::kernel::kQsaScoreRowTile,
                          score_floats / std::max(coarse_stride, fine_stride)))
                    : 0u;

            const uint32_t dense_stride = ::shelf::runtime::qsa_dense_row_stride(args.top_k);
            const uint64_t dense_counts_bytes =
                (static_cast<uint64_t>(args.rows) * sizeof(uint32_t) + 255ull) & ~255ull;
            const uint64_t dense_blocks_bytes =
                static_cast<uint64_t>(args.rows) * dense_stride * sizeof(int32_t);
            const uint64_t dense_total_bytes =
                (dense_counts_bytes + dense_blocks_bytes + 255ull) & ~255ull;
            const uint64_t coarse_scratch_bytes =
                ((static_cast<uint64_t>(two_stage_row_tile) * sizeof(uint32_t) + 255ull) & ~255ull) +
                static_cast<uint64_t>(two_stage_row_tile) * coarse_sel_stride * sizeof(int32_t);
            const bool use_two_stage =
                two_stage_cfg.enabled &&
                view.coarse_base != nullptr &&
                view.max_coarse_blocks > 0u &&
                stage_key.all_prefixes_long &&
                batch_coarse_blocks > coarse_top_m &&
                two_stage_row_tile >= 16u &&
                args.top_k != 0u &&
                dense_total_bytes + coarse_scratch_bytes <= ctx.qsa_topk_workspace_bytes;

            if (use_two_stage) {
                const uint32_t max_vis =
                    ctx.spec.max_visible_tokens != 0u ? ctx.spec.max_visible_tokens : batch_max_seq_len;
                const bool write_bitmask = mask_covers_all_blocks ||
                    static_cast<uint64_t>(max_vis) <= mask_capacity_blocks * args.compress_ratio;
                uint8_t* dense_base = reinterpret_cast<uint8_t*>(ctx.qsa_topk_scores);
                uint32_t* dense_counts_base = reinterpret_cast<uint32_t*>(dense_base);
                int32_t* dense_blocks_base =
                    reinterpret_cast<int32_t*>(dense_base + dense_counts_bytes);
                uint32_t* coarse_counts_buf =
                    reinterpret_cast<uint32_t*>(dense_base + dense_total_bytes);
                const uint64_t coarse_counts_pad =
                    (static_cast<uint64_t>(two_stage_row_tile) * sizeof(uint32_t) + 255ull) & ~255ull;
                int32_t* coarse_sel_buf =
                    reinterpret_cast<int32_t*>(dense_base + dense_total_bytes + coarse_counts_pad);

                uint32_t launches = 0u;
                for (uint32_t rc = 0u; rc < args.rows; rc += two_stage_row_tile) {
                    const uint32_t rc_rows = args.rows - rc < two_stage_row_tile
                        ? args.rows - rc
                        : two_stage_row_tile;
                    uint32_t slice_count = 0u;
                    uint32_t tile_max_seq_len = 0u;
                    uint32_t max_row_groups = 0u;
                    for (uint32_t i = 0u; i < req_count; ++i) {
                        const auto& req = reqs[i];
                        const uint32_t begin = std::max(req.row_begin, rc);
                        const uint32_t end = std::min(req.row_begin + req.row_count, rc + rc_rows);
                        if (end <= begin) continue;
                        ++slice_count;
                        const uint32_t groups =
                            (end - begin + ::shelf::kernel::kQsaScoreRowsPerCta - 1u) /
                            ::shelf::kernel::kQsaScoreRowsPerCta;
                        if (groups > max_row_groups) max_row_groups = groups;
                        if (req.sequence_length > tile_max_seq_len)
                            tile_max_seq_len = req.sequence_length;
                    }
                    const uint32_t tile_active_blocks =
                        qsa_active_block_limit(args, ctx, tile_max_seq_len);
                    const uint32_t tile_coarse =
                        std::min(tile_active_blocks >> 4u, view.max_coarse_blocks);
                    const uint32_t tile_coarse_stride =
                        tile_coarse != 0u ? ((tile_coarse + 31u) & ~31u) : 32u;
                    const uint32_t block_tile =
                        rc_rows < 64u ? 64u : (rc_rows < 256u ? 256u : ::shelf::kernel::kQsaScoreBlocksPerCta);
                    if (slice_count != 0u && tile_coarse != 0u) {
                        ::shelf::kernel::QsaCoarseScoreBatchedArgs ca{};
                        ca.q = args.q;
                        ca.coarse_base = view.coarse_base;
                        ca.scores = ctx.qsa_scores;
                        ca.row_sequence_slots = args.row_sequence_slots;
                        ca.requests = reqs;
                        ca.request_count = req_count;
                        ca.row_tile_begin = rc;
                        ca.row_tile_rows = rc_rows;
                        ca.coarse_begin = 0u;
                        ca.coarse_count = tile_coarse;
                        ca.block_tile = block_tile;
                        ca.max_row_groups = max_row_groups;
                        ca.max_block_tiles = (tile_coarse + block_tile - 1u) / block_tile;
                        ca.max_coarse_blocks = view.max_coarse_blocks;
                        ca.score_row_stride = tile_coarse_stride;
                        ca.n_heads = args.n_heads;
                        ca.head_dim = args.head_dim;
                        ca.compress_ratio = args.compress_ratio;
                        ca.state_index = args.state_index;
                        ca.max_sequences = args.max_sequences;
                        ca.q_row_stride = args.q_row_stride;
                        ca.coarse_slot_stride = view.coarse_slot_stride;
                        ca.coarse_layer_stride = view.coarse_layer_stride;
                        ca.scale = args.scale;
                        ca.lambda_rope = two_stage_cfg.lambda_rope;
                        ca.lambda_nope = two_stage_cfg.lambda_nope;
                        const hipError_t error =
                            ::shelf::kernel::launch_qsa_coarse_score_wmma_batched(ca, stream);
                        if (error != hipSuccess)
                            return Status::hip_error("qsa coarse score launch",
                                                     hipGetErrorString(error), __FILE__, __LINE__);
                        ++launches;
                    }
                    ::shelf::kernel::QsaCoarseTopkArgs cta{};
                    cta.scores = ctx.qsa_scores;
                    cta.positions = args.positions + rc;
                    cta.coarse_selected = coarse_sel_buf;
                    cta.coarse_counts = coarse_counts_buf;
                    cta.rows = rc_rows;
                    cta.coarse_count = tile_coarse;
                    cta.score_row_stride = tile_coarse_stride;
                    cta.max_blocks = args.blocks;
                    cta.max_coarse_blocks = view.max_coarse_blocks;
                    cta.compress_ratio = args.compress_ratio;
                    cta.top_m = coarse_top_m;
                    cta.selected_row_stride = coarse_sel_stride;
                    hipError_t error = ::shelf::kernel::launch_qsa_coarse_topk(cta, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("qsa coarse topk launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;

                    ::shelf::kernel::QsaFineStage2Args fa{};
                    fa.q = args.q + static_cast<uint64_t>(rc) * args.q_row_stride;
                    fa.pooled_base = args.pooled_base;
                    fa.pooled_scales_base = args.pooled_scales_base;
                    fa.coarse_selected = coarse_sel_buf;
                    fa.coarse_counts = coarse_counts_buf;
                    fa.row_sequence_slots = args.row_sequence_slots + rc;
                    fa.positions = args.positions + rc;
                    fa.fine_scores = ctx.qsa_scores;
                    fa.block_mask = write_bitmask
                        ? args.block_mask + static_cast<uint64_t>(rc) * args.mask_row_bytes
                        : nullptr;
                    fa.selected = args.selected != nullptr
                        ? args.selected + static_cast<uint64_t>(rc) * args.selected_row_stride
                        : nullptr;
                    fa.dense_blocks = dense_blocks_base + static_cast<uint64_t>(rc) * dense_stride;
                    fa.dense_counts = dense_counts_base + rc;
                    fa.rows = rc_rows;
                    fa.max_blocks = args.blocks;
                    fa.compress_ratio = args.compress_ratio;
                    fa.top_k = args.top_k;
                    fa.state_index = args.state_index;
                    fa.max_sequences = args.max_sequences;
                    fa.q_row_stride = args.q_row_stride;
                    fa.coarse_row_stride = coarse_sel_stride;
                    fa.fine_score_row_stride = fine_stride;
                    fa.mask_row_bytes = args.mask_row_bytes;
                    fa.selected_row_stride = args.selected_row_stride;
                    fa.dense_row_stride = dense_stride;
                    fa.pooled_slot_stride = args.pooled_slot_stride;
                    fa.pooled_layer_stride = args.pooled_layer_stride;
                    fa.pooled_scale_slot_stride = args.pooled_scale_slot_stride;
                    fa.pooled_scale_layer_stride = args.pooled_scale_layer_stride;
                    fa.index_dtype = args.index_dtype;
                    fa.scale = args.scale;
                    error = ::shelf::kernel::launch_qsa_fine_score_selected(fa, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("qsa fine score launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;
                    error = ::shelf::kernel::launch_qsa_fine_topk_selected(fa, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("qsa fine topk launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;
                }
                ctx.qsa_dense_blocks = dense_blocks_base;
                ctx.qsa_dense_counts = dense_counts_base;
                ctx.qsa_dense_mask_ptr = mask.value().ptr;
                ctx.qsa_dense_row_stride = dense_stride;
                ctx.qsa_dense_rows = args.rows;
                record_physical_launch(launches);
                record_optimized_op();
                return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
            }

            const uint32_t single_pass_stride =
                batch_active_blocks != 0u ? ((batch_active_blocks + 31u) & ~31u) : 0u;
            const uint32_t single_pass_row_tile =
                single_pass_stride != 0u
                    ? static_cast<uint32_t>(std::min<uint64_t>(
                          ::shelf::kernel::kQsaScoreRowTile,
                          score_floats / single_pass_stride))
                    : 0u;
            const bool use_single_pass =
                batch_active_blocks != 0u && single_pass_row_tile >= 16u;
            const uint32_t mw_dense_row_tile = use_single_pass
                ? 0u
                : ::shelf::runtime::qsa_multi_window_dense_row_tile(
                      args.rows, args.top_k, ctx.qsa_topk_workspace_bytes);
            const bool emit_dense = use_single_pass
                ? (args.top_k != 0u &&
                   (dense_counts_bytes + dense_blocks_bytes) <= ctx.qsa_topk_workspace_bytes)
                : (mw_dense_row_tile != 0u);
            const uint32_t row_tile = use_single_pass
                ? single_pass_row_tile
                : (emit_dense ? mw_dense_row_tile : ::shelf::kernel::kQsaScoreRowTile);

            const uint32_t max_vis =
                ctx.spec.max_visible_tokens != 0u ? ctx.spec.max_visible_tokens : batch_max_seq_len;
            const bool write_bitmask = mask_covers_all_blocks ||
                static_cast<uint64_t>(max_vis) <= mask_capacity_blocks * args.compress_ratio;
            if (!write_bitmask && !emit_dense) {
                return bad("qsa select: capped block mask requires dense output");
            }

            uint8_t* dense_base = emit_dense
                ? reinterpret_cast<uint8_t*>(ctx.qsa_topk_scores)
                : nullptr;
            uint32_t* dense_counts_base =
                emit_dense ? reinterpret_cast<uint32_t*>(dense_base) : nullptr;
            int32_t* dense_blocks_base =
                emit_dense ? reinterpret_cast<int32_t*>(dense_base + dense_counts_bytes) : nullptr;
            float* mw_state_scores = ctx.qsa_topk_scores;
            int32_t* mw_state_indices = ctx.qsa_topk_indices;
            if (!use_single_pass && emit_dense) {
                uint32_t half = ::shelf::kernel::kQsaSelectChunk;
                while (half < args.top_k) half <<= 1u;
                const uint64_t count = static_cast<uint64_t>(half) * 2u;
                const uint64_t mw_scores_bytes =
                    (static_cast<uint64_t>(mw_dense_row_tile) * count * sizeof(float) + 255ull) &
                    ~255ull;
                mw_state_scores = reinterpret_cast<float*>(dense_base + dense_total_bytes);
                mw_state_indices =
                    reinterpret_cast<int32_t*>(dense_base + dense_total_bytes + mw_scores_bytes);
            }
            bool all_dense_emitted = emit_dense;

            uint32_t launches = 0u;
            for (uint32_t rc = 0u; rc < args.rows; rc += row_tile) {
                const uint32_t rc_rows = args.rows - rc < row_tile
                    ? args.rows - rc
                    : row_tile;
                uint32_t slice_count = 0u;
                uint32_t tile_max_seq_len = 0u;
                uint32_t max_row_groups = 0u;
                for (uint32_t i = 0u; i < req_count; ++i) {
                    const auto& req = reqs[i];
                    const uint32_t begin = std::max(req.row_begin, rc);
                    const uint32_t end = std::min(req.row_begin + req.row_count, rc + rc_rows);
                    if (end <= begin) continue;
                    ++slice_count;
                    const uint32_t groups =
                        (end - begin + ::shelf::kernel::kQsaScoreRowsPerCta - 1u) /
                        ::shelf::kernel::kQsaScoreRowsPerCta;
                    if (groups > max_row_groups) max_row_groups = groups;
                    if (req.sequence_length > tile_max_seq_len)
                        tile_max_seq_len = req.sequence_length;
                }
                if (slice_count == 0u) {
                    ::shelf::kernel::QsaTopkArgs ta{};
                    ta.scores = ctx.qsa_scores;
                    ta.state_scores = ctx.qsa_topk_scores;
                    ta.state_indices = ctx.qsa_topk_indices;
                    ta.block_mask = write_bitmask
                        ? args.block_mask + static_cast<uint64_t>(rc) * args.mask_row_bytes
                        : nullptr;
                    ta.selected = args.selected != nullptr
                        ? args.selected +
                              static_cast<uint64_t>(rc) * args.selected_row_stride
                        : nullptr;
                    ta.positions = args.positions + rc;
                    ta.rows = rc_rows;
                    ta.block_begin = 0u;
                    ta.block_count = 0u;
                    ta.score_row_stride = ::shelf::kernel::kQsaScoreBlockTile;
                    ta.blocks = args.blocks;
                    ta.compress_ratio = args.compress_ratio;
                    ta.top_k = args.top_k;
                    ta.mask_row_bytes = args.mask_row_bytes;
                    ta.selected_row_stride = args.selected_row_stride;
                    ta.first = 1u;
                    ta.last = 1u;
                    if (emit_dense) {
                        ta.dense_blocks =
                            dense_blocks_base + static_cast<uint64_t>(rc) * dense_stride;
                        ta.dense_counts = dense_counts_base + rc;
                        ta.dense_row_stride = dense_stride;
                    }
                    const hipError_t error =
                        ::shelf::kernel::launch_qsa_topk_single_pass(ta, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("qsa topk launch",
                                                 hipGetErrorString(error), __FILE__,
                                                 __LINE__);
                    ++launches;
                    continue;
                }
                const uint32_t block_tile =
                    rc_rows < 64u
                        ? 64u
                        : (rc_rows < 256u
                               ? 256u
                               : ::shelf::kernel::kQsaScoreBlocksPerCta);
                const uint32_t active_blocks =
                    qsa_active_block_limit(args, ctx, tile_max_seq_len);
                if (use_single_pass && active_blocks <= single_pass_stride) {
                    const uint32_t max_block_tiles =
                        (active_blocks + block_tile - 1u) / block_tile;
                    if (max_block_tiles != 0u) {
                        ::shelf::kernel::QsaScoreBatchedArgs ba{};
                        ba.q = args.q;
                        ba.pooled_base = args.pooled_base;
                        ba.pooled_scales_base = args.pooled_scales_base;
                        ba.scores = ctx.qsa_scores;
                        ba.row_sequence_slots = args.row_sequence_slots;
                        ba.requests = reqs;
                        ba.request_count = req_count;
                        ba.row_tile_begin = rc;
                        ba.row_tile_rows = rc_rows;
                        ba.block_begin = 0u;
                        ba.block_count = active_blocks;
                        ba.block_tile = block_tile;
                        ba.max_row_groups = max_row_groups;
                        ba.max_block_tiles = max_block_tiles;
                        ba.max_blocks = args.blocks;
                        ba.score_row_stride = single_pass_stride;
                        ba.n_heads = args.n_heads;
                        ba.head_dim = args.head_dim;
                        ba.compress_ratio = args.compress_ratio;
                        ba.state_index = args.state_index;
                        ba.max_sequences = args.max_sequences;
                        ba.q_row_stride = args.q_row_stride;
                        ba.pooled_slot_stride = args.pooled_slot_stride;
                        ba.pooled_layer_stride = args.pooled_layer_stride;
                        ba.pooled_scale_slot_stride = args.pooled_scale_slot_stride;
                        ba.pooled_scale_layer_stride = args.pooled_scale_layer_stride;
                        ba.index_dtype = args.index_dtype;
                        ba.scale = args.scale;
                        const hipError_t error =
                            ::shelf::kernel::launch_qsa_score_wmma_batched(ba, stream);
                        if (error != hipSuccess)
                            return Status::hip_error("qsa score launch",
                                                     hipGetErrorString(error), __FILE__,
                                                     __LINE__);
                        ++launches;
                    }
                    ::shelf::kernel::QsaTopkArgs ta{};
                    ta.scores = ctx.qsa_scores;
                    ta.state_scores = ctx.qsa_topk_scores;
                    ta.state_indices = ctx.qsa_topk_indices;
                    ta.block_mask = write_bitmask
                        ? args.block_mask + static_cast<uint64_t>(rc) * args.mask_row_bytes
                        : nullptr;
                    ta.selected = args.selected != nullptr
                        ? args.selected +
                              static_cast<uint64_t>(rc) * args.selected_row_stride
                        : nullptr;
                    ta.positions = args.positions + rc;
                    ta.rows = rc_rows;
                    ta.block_begin = 0u;
                    ta.block_count = active_blocks;
                    ta.score_row_stride = single_pass_stride;
                    ta.blocks = args.blocks;
                    ta.compress_ratio = args.compress_ratio;
                    ta.top_k = args.top_k;
                    ta.mask_row_bytes = args.mask_row_bytes;
                    ta.selected_row_stride = args.selected_row_stride;
                    ta.first = 1u;
                    ta.last = 1u;
                    if (emit_dense) {
                        ta.dense_blocks =
                            dense_blocks_base + static_cast<uint64_t>(rc) * dense_stride;
                        ta.dense_counts = dense_counts_base + rc;
                        ta.dense_row_stride = dense_stride;
                    }
                    const hipError_t error =
                        ::shelf::kernel::launch_qsa_topk_single_pass(ta, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("qsa topk launch",
                                                 hipGetErrorString(error), __FILE__,
                                                 __LINE__);
                    ++launches;
                    continue;
                }
                if (use_single_pass || !emit_dense) {
                    if (!write_bitmask) {
                        return bad("qsa select: capped block mask requires dense output");
                    }
                    all_dense_emitted = false;
                }
                const bool mw_emit_dense = !use_single_pass && emit_dense;
                for (uint32_t bt = 0u; bt < active_blocks;
                     bt += ::shelf::kernel::kQsaScoreBlockTile) {
                    const uint32_t tile_blocks =
                        active_blocks - bt < ::shelf::kernel::kQsaScoreBlockTile
                            ? active_blocks - bt
                            : ::shelf::kernel::kQsaScoreBlockTile;
                    const uint32_t max_block_tiles =
                        (tile_blocks + block_tile - 1u) / block_tile;
                    if (max_block_tiles != 0u) {
                        ::shelf::kernel::QsaScoreBatchedArgs ba{};
                        ba.q = args.q;
                        ba.pooled_base = args.pooled_base;
                        ba.pooled_scales_base = args.pooled_scales_base;
                        ba.scores = ctx.qsa_scores;
                        ba.row_sequence_slots = args.row_sequence_slots;
                        ba.requests = reqs;
                        ba.request_count = req_count;
                        ba.row_tile_begin = rc;
                        ba.row_tile_rows = rc_rows;
                        ba.block_begin = bt;
                        ba.block_count = tile_blocks;
                        ba.block_tile = block_tile;
                        ba.max_row_groups = max_row_groups;
                        ba.max_block_tiles = max_block_tiles;
                        ba.max_blocks = args.blocks;
                        ba.score_row_stride = ::shelf::kernel::kQsaScoreBlockTile;
                        ba.n_heads = args.n_heads;
                        ba.head_dim = args.head_dim;
                        ba.compress_ratio = args.compress_ratio;
                        ba.state_index = args.state_index;
                        ba.max_sequences = args.max_sequences;
                        ba.q_row_stride = args.q_row_stride;
                        ba.pooled_slot_stride = args.pooled_slot_stride;
                        ba.pooled_layer_stride = args.pooled_layer_stride;
                        ba.pooled_scale_slot_stride = args.pooled_scale_slot_stride;
                        ba.pooled_scale_layer_stride = args.pooled_scale_layer_stride;
                        ba.index_dtype = args.index_dtype;
                        ba.scale = args.scale;
                        const hipError_t error =
                            ::shelf::kernel::launch_qsa_score_wmma_batched(ba, stream);
                        if (error != hipSuccess)
                            return Status::hip_error("qsa score launch",
                                                     hipGetErrorString(error), __FILE__,
                                                     __LINE__);
                        ++launches;
                    }
                    ::shelf::kernel::QsaTopkArgs ta{};
                    ta.scores = ctx.qsa_scores;
                    ta.state_scores = mw_emit_dense ? mw_state_scores : ctx.qsa_topk_scores;
                    ta.state_indices = mw_emit_dense ? mw_state_indices : ctx.qsa_topk_indices;
                    ta.block_mask = write_bitmask
                        ? args.block_mask + static_cast<uint64_t>(rc) * args.mask_row_bytes
                        : nullptr;
                    ta.selected = args.selected != nullptr
                        ? args.selected +
                              static_cast<uint64_t>(rc) * args.selected_row_stride
                        : nullptr;
                    ta.positions = args.positions + rc;
                    ta.rows = rc_rows;
                    ta.block_begin = bt;
                    ta.block_count = tile_blocks;
                    ta.score_row_stride = ::shelf::kernel::kQsaScoreBlockTile;
                    ta.blocks = args.blocks;
                    ta.compress_ratio = args.compress_ratio;
                    ta.top_k = args.top_k;
                    ta.mask_row_bytes = args.mask_row_bytes;
                    ta.selected_row_stride = args.selected_row_stride;
                    ta.first = bt == 0u ? 1u : 0u;
                    ta.last = bt + tile_blocks >= active_blocks ? 1u : 0u;
                    if (mw_emit_dense) {
                        ta.dense_blocks =
                            dense_blocks_base + static_cast<uint64_t>(rc) * dense_stride;
                        ta.dense_counts = dense_counts_base + rc;
                        ta.dense_row_stride = dense_stride;
                    }
                    const hipError_t error =
                        ::shelf::kernel::launch_qsa_topk(ta, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("qsa topk launch",
                                                 hipGetErrorString(error), __FILE__,
                                                 __LINE__);
                    ++launches;
                }
            }
            if (all_dense_emitted) {
                ctx.qsa_dense_blocks = dense_blocks_base;
                ctx.qsa_dense_counts = dense_counts_base;
                ctx.qsa_dense_mask_ptr = mask.value().ptr;
                ctx.qsa_dense_row_stride = dense_stride;
                ctx.qsa_dense_rows = args.rows;
            }
            record_physical_launch(launches);
            record_optimized_op();
            return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
        }
    }
    if (!mask_covers_all_blocks) {
        if (ctx.qsa_topk_scores == nullptr ||
            ::shelf::runtime::qsa_dense_table_bytes(rows, args.top_k) >
                ctx.qsa_topk_workspace_bytes) {
            return bad("qsa select: dense fallback workspace missing");
        }
        args.dense_counts = reinterpret_cast<uint32_t*>(ctx.qsa_topk_scores);
        args.selected = reinterpret_cast<int32_t*>(args.dense_counts +
            ((static_cast<uint64_t>(rows) + 63u) & ~63ull));
        args.selected_row_stride = ::shelf::runtime::qsa_dense_row_stride(args.top_k);
    }
    const hipError_t error = ::shelf::kernel::launch_qsa_select_batch(args, stream);
    if (error != hipSuccess)
        return Status::hip_error("qsa select launch", hipGetErrorString(error), __FILE__,
                                 __LINE__);
    if (args.dense_counts != nullptr) {
        ctx.qsa_dense_blocks = args.selected;
        ctx.qsa_dense_counts = args.dense_counts;
        ctx.qsa_dense_mask_ptr = mask.value().ptr;
        ctx.qsa_dense_row_stride = args.selected_row_stride;
        ctx.qsa_dense_rows = rows;
    }
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> try_launch_qsa_rope(
    const Program& program, const DispatchBinding& b, HostExecutionContext& ctx,
    hipStream_t stream) {
    if (b.input_count != 1u || b.output_count != 1u)
        return bad("qsa rope: bad io count");
    auto in = resolve_host_value(program, ValueId{b.input_slots[0]}, ctx);
    if (!in.ok()) return in.status();
    auto out = resolve_host_value(program, ValueId{b.output_slots[0]}, ctx);
    if (!out.ok()) return out.status();
    if (in.value().dtype != ValueDType::BF16 || out.value().dtype != ValueDType::BF16 ||
        in.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        out.value().row_domain != ValueRowDomain::TOKEN_ROWS ||
        in.value().feature_count != static_cast<uint64_t>(b.group_size) * b.flags ||
        out.value().feature_count != in.value().feature_count ||
        in.value().ptr == nullptr || out.value().ptr == nullptr) {
        return bad("qsa rope: value contract mismatch");
    }
    if (ctx.row_positions == nullptr) return bad("qsa rope: positions missing");
    const uint32_t rows = ctx.actual_rows;
    if (rows == 0u) return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    // The kernel rotates in place; the graph gives the rope its own output buffer, so the
    // caller hands the source over by copying it first. The two rows can have different
    // aligned strides.
    if (in.value().ptr != out.value().ptr) {
        const std::size_t width = static_cast<std::size_t>(in.value().feature_count) *
                                  sizeof(::shelf::bf16_t);
        const hipError_t copy_error = hipMemcpy2DAsync(
            out.value().ptr, static_cast<std::size_t>(out.value().row_stride) *
                                 sizeof(::shelf::bf16_t),
            in.value().ptr,
            static_cast<std::size_t>(in.value().row_stride) * sizeof(::shelf::bf16_t),
            width, rows, hipMemcpyDeviceToDevice, stream);
        if (copy_error != hipSuccess)
            return Status::hip_error("qsa rope copy", hipGetErrorString(copy_error),
                                     __FILE__, __LINE__);
    }

    ::shelf::kernel::QsaRopeArgs args;
    args.x = static_cast<::shelf::bf16_t*>(out.value().ptr);
    args.positions = ctx.row_positions;
    args.inv_freq = ctx.rope_inv_freq;
    args.rows = rows;
    args.heads = b.group_size;
    args.head_dim = b.flags;
    args.rotary_dim = b.rotary_dim;
    args.theta = b.scalar_a;
    args.position_scale = b.scalar_b;
    const hipError_t error = ::shelf::kernel::launch_qsa_rope(args, stream);
    if (error != hipSuccess)
        return Status::hip_error("qsa rope launch", hipGetErrorString(error), __FILE__,
                                 __LINE__);
    record_physical_launch(1u);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

namespace {

Status launch_qsa_key_cache_core(
    const ::shelf::bf16_t* raw_keys,
    uint32_t raw_key_stride,
    const ::shelf::bf16_t* norm_weight,
    uint32_t norm_weight_elements,
    uint32_t state_index,
    uint32_t compress_ratio,
    uint32_t max_blocks,
    uint32_t rotary_dim,
    float theta,
    float position_scale,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::kernel::QsaDecodePrep* prep) {
    const auto* qsa_table_view =
        ctx.state_views.device_view_as<::shelf::state::QsaKeyStatePoolDeviceView>(
            ::shelf::state::kStateIdQsaKey);
    const ::shelf::state::QsaKeyStatePoolDeviceView& view =
        qsa_table_view != nullptr ? *qsa_table_view : ctx.model_state.qsa;
    if (!qsa_view_ready(view)) return bad("direct qsa key cache: state pool missing");
    if (compress_ratio != view.compress_ratio || max_blocks != view.max_blocks) {
        return bad("direct qsa key cache: geometry differs from the state pool");
    }
    if (norm_weight == nullptr || norm_weight_elements < view.head_dim) {
        return bad("direct qsa key cache: norm parameter invalid");
    }
    if (state_index >= view.num_qsa_states) {
        return bad("direct qsa key cache: state_index out of range");
    }

    ::shelf::kernel::QsaKeyCacheBatchArgs args;
    args.norm_weight = norm_weight;
    args.pooled_base = view.pooled_base;
    args.pooled_scales_base = view.pooled_scales_base;
    args.coarse_base = view.coarse_base;
    args.partial_base = view.partial_base;
    args.pool_count_base = view.pool_count_base;
    args.partial_count_base = view.partial_count_base;
    args.partial_history = ctx.spec.qsa_spec_history.partial;
    args.count_history = ctx.spec.qsa_spec_history.counts;
    args.history_rows = ctx.spec.qsa_spec_history.rows;
    args.history_partial_state_stride = ctx.spec.qsa_spec_history.partial_state_stride;
    args.history_count_state_stride = ctx.spec.qsa_spec_history.count_state_stride;
    args.max_sequences = view.max_sequences;
    args.state_index = state_index;
    args.max_blocks = view.max_blocks;
    args.max_coarse_blocks = view.max_coarse_blocks;
    args.head_dim = view.head_dim;
    args.compress_ratio = compress_ratio;
    args.rotary_dim = rotary_dim;
    args.pooled_slot_stride = view.pooled_slot_stride;
    args.pooled_layer_stride = view.pooled_layer_stride;
    args.pooled_scale_slot_stride = view.scale_slot_stride();
    args.pooled_scale_layer_stride = view.scale_layer_stride();
    args.coarse_slot_stride = view.coarse_slot_stride;
    args.coarse_layer_stride = view.coarse_layer_stride;
    args.partial_slot_stride = view.partial_slot_stride;
    args.partial_layer_stride = view.partial_layer_stride;
    args.count_slot_stride = view.count_slot_stride;
    args.count_layer_stride = view.count_layer_stride;
    args.index_dtype = static_cast<uint32_t>(view.index_dtype);
    args.theta = theta;
    args.position_scale = position_scale;
    args.inv_freq = ctx.rope_inv_freq;

    const auto& replay = ctx.spec.qsa_replay;
    if (replay.rows != 0u) {
        const auto& history = ctx.spec.qsa_spec_history;
        if (history.key_journal == nullptr || history.journal_state_stride == 0u) {
            return bad("direct qsa key cache: replay journal missing");
        }
        if (replay.row_map == nullptr || replay.positions == nullptr) {
            return bad("direct qsa key cache: replay inputs missing");
        }
        args.raw_keys = history.key_journal +
            static_cast<std::uint64_t>(state_index) * history.journal_state_stride;
        args.positions = replay.positions;
        args.requests = nullptr;
        args.raw_row_map = replay.row_map;
        args.raw_row_stride = view.head_dim;
        args.num_requests = 1u;
        args.actual_rows = replay.rows;
        args.replay_slot = replay.slot;
        args.replay_rows = replay.rows;
        const hipError_t error = ::shelf::kernel::launch_qsa_key_cache_batch(args, stream);
        if (error != hipSuccess) {
            return Status::hip_error("direct qsa key cache replay launch",
                                     hipGetErrorString(error), __FILE__, __LINE__);
        }
        record_physical_launch(1u);
        record_optimized_op();
        return Status::make_ok();
    }

    if (raw_keys == nullptr) {
        return bad("direct qsa key cache: raw_keys null");
    }
    const auto* requests =
        ctx.device_requests != nullptr ? ctx.device_requests : ctx.staged_requests;
    const uint32_t num_requests =
        ctx.staged_request_count != 0u ? ctx.staged_request_count : ctx.num_requests;
    if (requests == nullptr || num_requests == 0u || ctx.actual_rows == 0u ||
        ctx.row_positions == nullptr) {
        return bad("direct qsa key cache: requests missing");
    }
    args.raw_keys = raw_keys;
    args.positions = ctx.row_positions;
    args.requests = requests;
    args.num_requests = num_requests;
    args.actual_rows = ctx.actual_rows;
    args.raw_row_stride = raw_key_stride;
    if (ctx.spec.qsa_spec_history.key_journal != nullptr &&
        ctx.spec.qsa_spec_history.journal_state_stride != 0u) {
        args.key_journal = ctx.spec.qsa_spec_history.key_journal +
            static_cast<std::uint64_t>(state_index) *
                ctx.spec.qsa_spec_history.journal_state_stride;
        args.journal_rows = ctx.spec.qsa_spec_history.rows;
    }
    if (prep != nullptr) {
        const hipError_t error = ::shelf::kernel::launch_qsa_decode_prep(args, *prep, stream);
        if (error != hipSuccess) {
            return Status::hip_error("direct qsa decode prep", hipGetErrorString(error),
                                     __FILE__, __LINE__);
        }
        record_physical_launch(1u);
        record_optimized_op(3u);
        return Status::make_ok();
    }
    const bool parallel_blocks = args.partial_history == nullptr &&
                                 args.compress_ratio >= 2u &&
                                 args.actual_rows >= 64u;
    const hipError_t error = parallel_blocks
                                 ? ::shelf::kernel::launch_qsa_key_cache_blocks(args, stream)
                                 : ::shelf::kernel::launch_qsa_key_cache_batch(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct qsa key cache launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

}  // namespace

Status direct_qsa_rope(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float theta,
    float position_scale,
    const HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (input == nullptr || output == nullptr || ctx.row_positions == nullptr) {
        return bad("direct qsa rope: invalid arguments");
    }
    const uint32_t features = heads * head_dim;
    if (input != output) {
        const std::size_t width = static_cast<std::size_t>(features) * sizeof(::shelf::bf16_t);
        const hipError_t copy_error = hipMemcpy2DAsync(
            output, static_cast<std::size_t>(output_stride) * sizeof(::shelf::bf16_t),
            input, static_cast<std::size_t>(input_stride) * sizeof(::shelf::bf16_t),
            width, rows, hipMemcpyDeviceToDevice, stream);
        if (copy_error != hipSuccess) {
            return Status::hip_error("direct qsa rope copy", hipGetErrorString(copy_error),
                                     __FILE__, __LINE__);
        }
    }
    ::shelf::kernel::QsaRopeArgs args;
    args.x = output;
    args.positions = ctx.row_positions;
    args.inv_freq = ctx.rope_inv_freq;
    args.rows = rows;
    args.heads = heads;
    args.head_dim = head_dim;
    args.rotary_dim = rotary_dim;
    args.theta = theta;
    args.position_scale = position_scale;
    const hipError_t error = ::shelf::kernel::launch_qsa_rope(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct qsa rope launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_qsa_key_cache(
    const ::shelf::bf16_t* raw_keys,
    uint32_t raw_key_stride,
    const ::shelf::bf16_t* norm_weight,
    uint32_t norm_weight_elements,
    uint32_t state_index,
    uint32_t compress_ratio,
    uint32_t max_blocks,
    uint32_t rotary_dim,
    float theta,
    float position_scale,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.spec.qsa_replay.rows != 0u) {
        return launch_qsa_key_cache_core(
            raw_keys, raw_key_stride, norm_weight, norm_weight_elements, state_index,
            compress_ratio, max_blocks, rotary_dim, theta, position_scale, ctx, stream, nullptr);
    }
    auto run_once = [&](HostExecutionContext& c) -> Status {
        return launch_qsa_key_cache_core(
            raw_keys, raw_key_stride, norm_weight, norm_weight_elements, state_index,
            compress_ratio, max_blocks, rotary_dim, theta, position_scale, c, stream, nullptr);
    };
    auto capture = [&](HostExecutionContext& c) -> Status {
        if (c.prefix_capture_targets == nullptr) return Status::make_ok();
        const auto& src_qsa = c.model_state.qsa;
        const auto& dst_qsa = c.prefix_capture_qsa;
        if (src_qsa.partial_base == nullptr || dst_qsa.partial_base == nullptr ||
            src_qsa.pool_count_base == nullptr || dst_qsa.pool_count_base == nullptr ||
            state_index >= src_qsa.num_qsa_states || state_index >= dst_qsa.num_qsa_states) {
            return bad("direct prefix capture qsa state unavailable");
        }
        const std::size_t partial_bytes =
            static_cast<std::size_t>(src_qsa.compress_ratio) * src_qsa.head_dim *
            sizeof(::shelf::bf16_t);
        const std::size_t count_bytes = 2u * sizeof(uint32_t);
        for (uint32_t k = 0u; k < c.prefix_capture_count; ++k) {
            const uint32_t src_slot = c.prefix_capture_targets[k].source_slot;
            const uint32_t dst_slot = c.prefix_capture_targets[k].destination_slot;
            if (src_slot >= src_qsa.max_sequences || dst_slot >= dst_qsa.max_sequences) {
                return bad("direct prefix capture qsa slot out of range");
            }
            const auto* partial_src = src_qsa.partial_base +
                static_cast<uint64_t>(src_slot) * src_qsa.partial_slot_stride +
                static_cast<uint64_t>(state_index) * src_qsa.partial_layer_stride;
            auto* partial_dst = dst_qsa.partial_base +
                static_cast<uint64_t>(dst_slot) * dst_qsa.partial_slot_stride +
                static_cast<uint64_t>(state_index) * dst_qsa.partial_layer_stride;
            hipError_t err =
                hipMemcpyAsync(partial_dst, partial_src, partial_bytes,
                               hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("direct prefix capture qsa partial",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            const auto* count_src = src_qsa.pool_count_base +
                static_cast<uint64_t>(src_slot) * src_qsa.count_slot_stride +
                static_cast<uint64_t>(state_index) * src_qsa.count_layer_stride;
            auto* count_dst = dst_qsa.pool_count_base +
                static_cast<uint64_t>(dst_slot) * dst_qsa.count_slot_stride +
                static_cast<uint64_t>(state_index) * dst_qsa.count_layer_stride;
            err = hipMemcpyAsync(count_dst, count_src, count_bytes,
                                 hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                return Status::hip_error("direct prefix capture qsa counts",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        return Status::make_ok();
    };
    return direct_prefix_capture_two_phase(ctx, run_once, capture);
}

Result<bool> direct_qsa_decode_prep(
    const ::shelf::bf16_t* q_in,
    uint32_t q_in_stride,
    const ::shelf::bf16_t* q_norm_weight,
    float q_norm_eps,
    ::shelf::bf16_t* q_out,
    uint32_t q_out_stride,
    const ::shelf::bf16_t* raw_keys,
    uint32_t raw_key_stride,
    const ::shelf::bf16_t* k_norm_weight,
    uint32_t k_norm_weight_elements,
    uint32_t state_index,
    uint32_t compress_ratio,
    uint32_t max_blocks,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float theta,
    float position_scale,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (ctx.num_prefill_requests != 0u || ctx.num_verify_requests != 0u ||
        ctx.prefix_capture_count != 0u || ctx.spec.qsa_replay.rows != 0u ||
        ctx.staged_requests == nullptr || ctx.device_requests == nullptr ||
        ctx.actual_rows == 0u || ctx.actual_rows != ctx.staged_request_count ||
        (ctx.num_requests != 0u && ctx.num_requests != ctx.staged_request_count) ||
        ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        head_dim != ::shelf::kernel::kQsaHeadDim || heads != 4u ||
        compress_ratio == 0u || compress_ratio > 4u ||
        q_in == nullptr || q_norm_weight == nullptr || q_out == nullptr ||
        raw_keys == nullptr ||
        q_in_stride < 4u * ::shelf::kernel::kQsaHeadDim ||
        q_out_stride < 4u * ::shelf::kernel::kQsaHeadDim ||
        raw_key_stride < ::shelf::kernel::kQsaHeadDim) {
        return false;
    }
    for (uint32_t r = 0u; r < ctx.staged_request_count; ++r) {
        if (ctx.staged_requests[r].row_count != 1u) return false;
    }
    const auto dest = reinterpret_cast<uintptr_t>(q_out);
    const auto q_ptr = reinterpret_cast<uintptr_t>(q_in);
    const auto k_ptr = reinterpret_cast<uintptr_t>(raw_keys);
    const size_t rows = ctx.actual_rows;
    const auto overlaps = [&](uintptr_t input, size_t stride, size_t features) {
        return dest < input + ((rows - 1u) * stride + features) * sizeof(bf16_t) &&
               input < dest + ((rows - 1u) * q_out_stride +
                               4u * ::shelf::kernel::kQsaHeadDim) * sizeof(bf16_t);
    };
    if (overlaps(k_ptr, raw_key_stride, ::shelf::kernel::kQsaHeadDim) ||
        (overlaps(q_ptr, q_in_stride, 4u * ::shelf::kernel::kQsaHeadDim) &&
         (q_ptr != dest || q_in_stride != q_out_stride))) {
        return false;
    }
    const ::shelf::kernel::QsaDecodePrep prep{
        q_in, q_norm_weight, q_out, q_in_stride, q_out_stride, q_norm_eps};
    Status st = launch_qsa_key_cache_core(
        raw_keys, raw_key_stride, k_norm_weight, k_norm_weight_elements, state_index,
        compress_ratio, max_blocks, rotary_dim, theta, position_scale, ctx, stream, &prep);
    if (!st.ok()) return st;
    return true;
}

Status direct_qsa_select(
    const ::shelf::bf16_t* q,
    uint32_t q_stride,
    uint8_t* block_mask,
    uint32_t mask_row_bytes,
    uint32_t mask_feature_bytes,
    uint32_t state_index,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t blocks,
    uint32_t compress_ratio,
    uint32_t top_k,
    float scale,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    const auto* qsa_table_view =
        ctx.state_views.device_view_as<::shelf::state::QsaKeyStatePoolDeviceView>(
            ::shelf::state::kStateIdQsaKey);
    const ::shelf::state::QsaKeyStatePoolDeviceView& view =
        qsa_table_view != nullptr ? *qsa_table_view : ctx.model_state.qsa;
    if (!qsa_view_ready(view)) return bad("direct qsa select: state pool missing");
    if (blocks != view.max_blocks || compress_ratio != view.compress_ratio) {
        return bad("direct qsa select: geometry differs from the state pool");
    }
    if (q == nullptr || block_mask == nullptr || mask_feature_bytes == 0u) {
        return bad("direct qsa select: invalid pointers");
    }
    if (ctx.row_sequence_slots == nullptr || ctx.row_positions == nullptr) {
        return bad("direct qsa select: row metadata missing");
    }
    if (state_index >= view.num_qsa_states) {
        return bad("direct qsa select: state_index out of range");
    }
    const uint32_t rows = ctx.actual_rows;
    ctx.qsa_dense_blocks = nullptr;
    ctx.qsa_dense_counts = nullptr;
    ctx.qsa_dense_mask_ptr = nullptr;
    ctx.qsa_dense_row_stride = 0u;
    ctx.qsa_dense_rows = 0u;
    if (rows == 0u) return Status::make_ok();

    const uint64_t mask_capacity_blocks = static_cast<uint64_t>(mask_feature_bytes) * 8u;
    const bool mask_covers_all_blocks = mask_capacity_blocks >= blocks;
    if (top_k != 0u && ctx.spec.max_visible_tokens != 0u &&
        (ctx.spec.max_visible_tokens + ::shelf::kernel::kQsaSparseBlockTokens - 1u) /
                ::shelf::kernel::kQsaSparseBlockTokens <=
            top_k) {
        const uint32_t vis_blocks =
            (ctx.spec.max_visible_tokens + ::shelf::kernel::kQsaSparseBlockTokens - 1u) /
            ::shelf::kernel::kQsaSparseBlockTokens;
        if (mask_capacity_blocks < vis_blocks) {
            return bad("direct qsa select: block mask smaller than budget");
        }
        const hipError_t error = hipMemsetAsync(
            block_mask, 0xFF, static_cast<std::size_t>(rows) * mask_row_bytes, stream);
        if (error != hipSuccess) {
            return Status::hip_error("direct qsa select budget mask",
                                     hipGetErrorString(error), __FILE__, __LINE__);
        }
        record_physical_launch(1u);
        record_optimized_op();
        return Status::make_ok();
    }

    ::shelf::kernel::QsaSelectBatchArgs args;
    args.q = q;
    args.pooled_base = view.pooled_base;
    args.pooled_scales_base = view.pooled_scales_base;
    args.block_mask = block_mask;
    args.row_sequence_slots = ctx.row_sequence_slots;
    args.positions = ctx.row_positions;
    args.rows = rows;
    args.blocks = blocks;
    args.n_heads = n_heads;
    args.head_dim = head_dim;
    args.compress_ratio = compress_ratio;
    args.state_index = state_index;
    args.max_sequences = view.max_sequences;
    args.top_k = top_k;
    args.q_row_stride = q_stride;
    args.mask_row_bytes = mask_row_bytes;
    args.pooled_slot_stride = view.pooled_slot_stride;
    args.pooled_layer_stride = view.pooled_layer_stride;
    args.pooled_scale_slot_stride = view.scale_slot_stride();
    args.pooled_scale_layer_stride = view.scale_layer_stride();
    args.index_dtype = static_cast<uint32_t>(view.index_dtype);
    args.scale = scale;

    uint64_t staged_rows = 0u;
    if (ctx.staged_requests != nullptr) {
        for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
            staged_rows += ctx.staged_requests[i].row_count;
        }
    }
    const bool staged_covers_rows =
        ctx.staged_requests != nullptr && ctx.staged_request_count != 0u &&
        staged_rows == args.rows;
    if (staged_covers_rows &&
        ctx.qsa_scores != nullptr && ctx.qsa_topk_scores != nullptr &&
        ctx.qsa_topk_indices != nullptr && args.rows >= 1u &&
        args.n_heads == 4u && args.head_dim == ::shelf::kernel::kQsaHeadDim) {
        constexpr uint32_t kMaxSlices = 65535u;
        const auto* reqs = ctx.staged_requests;
        const uint32_t req_count = ctx.staged_request_count;
        if (req_count <= kMaxSlices) {
            uint32_t batch_max_seq_len = 0u;
            for (uint32_t i = 0u; i < req_count; ++i) {
                if (reqs[i].row_count == 0u) continue;
                if (reqs[i].sequence_length > batch_max_seq_len) {
                    batch_max_seq_len = reqs[i].sequence_length;
                }
            }
            const uint32_t batch_active_blocks =
                qsa_active_block_limit(args, ctx, batch_max_seq_len);
            const auto stage_key = qsa_two_stage_graph_key(ctx);
            const auto& two_stage_cfg = stage_key.config;
            const uint32_t batch_coarse_blocks = batch_active_blocks >> 4u;
            const uint32_t coarse_top_m = two_stage_cfg.coarse_top_m;
            const uint32_t coarse_stride =
                batch_coarse_blocks != 0u ? ((batch_coarse_blocks + 31u) & ~31u) : 0u;
            const uint64_t score_floats =
                static_cast<uint64_t>(::shelf::kernel::kQsaScoreRowTile) *
                ::shelf::kernel::kQsaScoreBlockTile;
            const uint32_t fine_stride = ((coarse_top_m + 1u) * 16u + 31u) & ~31u;
            const uint32_t coarse_sel_stride = (coarse_top_m + 1u + 3u) & ~3u;
            const uint32_t two_stage_row_tile =
                (coarse_stride != 0u && fine_stride != 0u)
                    ? static_cast<uint32_t>(std::min<uint64_t>(
                          ::shelf::kernel::kQsaScoreRowTile,
                          score_floats / std::max(coarse_stride, fine_stride)))
                    : 0u;

            const uint32_t dense_stride = ::shelf::runtime::qsa_dense_row_stride(args.top_k);
            const uint64_t dense_counts_bytes =
                (static_cast<uint64_t>(args.rows) * sizeof(uint32_t) + 255ull) & ~255ull;
            const uint64_t dense_blocks_bytes =
                static_cast<uint64_t>(args.rows) * dense_stride * sizeof(int32_t);
            const uint64_t dense_total_bytes =
                (dense_counts_bytes + dense_blocks_bytes + 255ull) & ~255ull;
            const uint64_t coarse_scratch_bytes =
                ((static_cast<uint64_t>(two_stage_row_tile) * sizeof(uint32_t) + 255ull) & ~255ull) +
                static_cast<uint64_t>(two_stage_row_tile) * coarse_sel_stride * sizeof(int32_t);
            const bool use_two_stage =
                two_stage_cfg.enabled &&
                view.coarse_base != nullptr &&
                view.max_coarse_blocks > 0u &&
                stage_key.all_prefixes_long &&
                batch_coarse_blocks > coarse_top_m &&
                two_stage_row_tile >= 16u &&
                args.top_k != 0u &&
                dense_total_bytes + coarse_scratch_bytes <= ctx.qsa_topk_workspace_bytes;

            if (use_two_stage) {
                const uint32_t max_vis =
                    ctx.spec.max_visible_tokens != 0u ? ctx.spec.max_visible_tokens : batch_max_seq_len;
                const bool write_bitmask = mask_covers_all_blocks ||
                    static_cast<uint64_t>(max_vis) <= mask_capacity_blocks * args.compress_ratio;
                uint8_t* dense_base = reinterpret_cast<uint8_t*>(ctx.qsa_topk_scores);
                uint32_t* dense_counts_base = reinterpret_cast<uint32_t*>(dense_base);
                int32_t* dense_blocks_base =
                    reinterpret_cast<int32_t*>(dense_base + dense_counts_bytes);
                uint32_t* coarse_counts_buf =
                    reinterpret_cast<uint32_t*>(dense_base + dense_total_bytes);
                const uint64_t coarse_counts_pad =
                    (static_cast<uint64_t>(two_stage_row_tile) * sizeof(uint32_t) + 255ull) & ~255ull;
                int32_t* coarse_sel_buf =
                    reinterpret_cast<int32_t*>(dense_base + dense_total_bytes + coarse_counts_pad);

                uint32_t launches = 0u;
                for (uint32_t rc = 0u; rc < args.rows; rc += two_stage_row_tile) {
                    const uint32_t rc_rows = args.rows - rc < two_stage_row_tile
                        ? args.rows - rc
                        : two_stage_row_tile;
                    uint32_t slice_count = 0u;
                    uint32_t tile_max_seq_len = 0u;
                    uint32_t max_row_groups = 0u;
                    for (uint32_t i = 0u; i < req_count; ++i) {
                        const auto& req = reqs[i];
                        const uint32_t begin = std::max(req.row_begin, rc);
                        const uint32_t end = std::min(req.row_begin + req.row_count, rc + rc_rows);
                        if (end <= begin) continue;
                        ++slice_count;
                        const uint32_t groups =
                            (end - begin + ::shelf::kernel::kQsaScoreRowsPerCta - 1u) /
                            ::shelf::kernel::kQsaScoreRowsPerCta;
                        if (groups > max_row_groups) max_row_groups = groups;
                        if (req.sequence_length > tile_max_seq_len)
                            tile_max_seq_len = req.sequence_length;
                    }
                    const uint32_t tile_active_blocks =
                        qsa_active_block_limit(args, ctx, tile_max_seq_len);
                    const uint32_t tile_coarse =
                        std::min(tile_active_blocks >> 4u, view.max_coarse_blocks);
                    const uint32_t tile_coarse_stride =
                        tile_coarse != 0u ? ((tile_coarse + 31u) & ~31u) : 32u;
                    const uint32_t block_tile =
                        rc_rows < 64u ? 64u : (rc_rows < 256u ? 256u : ::shelf::kernel::kQsaScoreBlocksPerCta);
                    if (slice_count != 0u && tile_coarse != 0u) {
                        ::shelf::kernel::QsaCoarseScoreBatchedArgs ca{};
                        ca.q = args.q;
                        ca.coarse_base = view.coarse_base;
                        ca.scores = ctx.qsa_scores;
                        ca.row_sequence_slots = args.row_sequence_slots;
                        ca.requests = reqs;
                        ca.request_count = req_count;
                        ca.row_tile_begin = rc;
                        ca.row_tile_rows = rc_rows;
                        ca.coarse_begin = 0u;
                        ca.coarse_count = tile_coarse;
                        ca.block_tile = block_tile;
                        ca.max_row_groups = max_row_groups;
                        ca.max_block_tiles = (tile_coarse + block_tile - 1u) / block_tile;
                        ca.max_coarse_blocks = view.max_coarse_blocks;
                        ca.score_row_stride = tile_coarse_stride;
                        ca.n_heads = args.n_heads;
                        ca.head_dim = args.head_dim;
                        ca.compress_ratio = args.compress_ratio;
                        ca.state_index = args.state_index;
                        ca.max_sequences = args.max_sequences;
                        ca.q_row_stride = args.q_row_stride;
                        ca.coarse_slot_stride = view.coarse_slot_stride;
                        ca.coarse_layer_stride = view.coarse_layer_stride;
                        ca.scale = args.scale;
                        ca.lambda_rope = two_stage_cfg.lambda_rope;
                        ca.lambda_nope = two_stage_cfg.lambda_nope;
                        const hipError_t error =
                            ::shelf::kernel::launch_qsa_coarse_score_wmma_batched(ca, stream);
                        if (error != hipSuccess)
                            return Status::hip_error("direct qsa coarse score launch",
                                                     hipGetErrorString(error), __FILE__, __LINE__);
                        ++launches;
                    }
                    ::shelf::kernel::QsaCoarseTopkArgs cta{};
                    cta.scores = ctx.qsa_scores;
                    cta.positions = args.positions + rc;
                    cta.coarse_selected = coarse_sel_buf;
                    cta.coarse_counts = coarse_counts_buf;
                    cta.rows = rc_rows;
                    cta.coarse_count = tile_coarse;
                    cta.score_row_stride = tile_coarse_stride;
                    cta.max_blocks = args.blocks;
                    cta.max_coarse_blocks = view.max_coarse_blocks;
                    cta.compress_ratio = args.compress_ratio;
                    cta.top_m = coarse_top_m;
                    cta.selected_row_stride = coarse_sel_stride;
                    hipError_t error = ::shelf::kernel::launch_qsa_coarse_topk(cta, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("direct qsa coarse topk launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;

                    ::shelf::kernel::QsaFineStage2Args fa{};
                    fa.q = args.q + static_cast<uint64_t>(rc) * args.q_row_stride;
                    fa.pooled_base = args.pooled_base;
                    fa.pooled_scales_base = args.pooled_scales_base;
                    fa.coarse_selected = coarse_sel_buf;
                    fa.coarse_counts = coarse_counts_buf;
                    fa.row_sequence_slots = args.row_sequence_slots + rc;
                    fa.positions = args.positions + rc;
                    fa.fine_scores = ctx.qsa_scores;
                    fa.block_mask = write_bitmask
                        ? args.block_mask + static_cast<uint64_t>(rc) * args.mask_row_bytes
                        : nullptr;
                    fa.selected = args.selected != nullptr
                        ? args.selected + static_cast<uint64_t>(rc) * args.selected_row_stride
                        : nullptr;
                    fa.dense_blocks = dense_blocks_base + static_cast<uint64_t>(rc) * dense_stride;
                    fa.dense_counts = dense_counts_base + rc;
                    fa.rows = rc_rows;
                    fa.max_blocks = args.blocks;
                    fa.compress_ratio = args.compress_ratio;
                    fa.top_k = args.top_k;
                    fa.state_index = args.state_index;
                    fa.max_sequences = args.max_sequences;
                    fa.q_row_stride = args.q_row_stride;
                    fa.coarse_row_stride = coarse_sel_stride;
                    fa.fine_score_row_stride = fine_stride;
                    fa.mask_row_bytes = args.mask_row_bytes;
                    fa.selected_row_stride = args.selected_row_stride;
                    fa.dense_row_stride = dense_stride;
                    fa.pooled_slot_stride = args.pooled_slot_stride;
                    fa.pooled_layer_stride = args.pooled_layer_stride;
                    fa.pooled_scale_slot_stride = args.pooled_scale_slot_stride;
                    fa.pooled_scale_layer_stride = args.pooled_scale_layer_stride;
                    fa.index_dtype = args.index_dtype;
                    fa.scale = args.scale;
                    error = ::shelf::kernel::launch_qsa_fine_score_selected(fa, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("direct qsa fine score launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;
                    error = ::shelf::kernel::launch_qsa_fine_topk_selected(fa, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("direct qsa fine topk launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;
                }
                ctx.qsa_dense_blocks = dense_blocks_base;
                ctx.qsa_dense_counts = dense_counts_base;
                ctx.qsa_dense_mask_ptr = block_mask;
                ctx.qsa_dense_row_stride = dense_stride;
                ctx.qsa_dense_rows = args.rows;
                record_physical_launch(launches);
                record_optimized_op();
                return Status::make_ok();
            }

            const uint32_t single_pass_stride =
                batch_active_blocks != 0u ? ((batch_active_blocks + 31u) & ~31u) : 0u;
            const uint32_t single_pass_row_tile =
                single_pass_stride != 0u
                    ? static_cast<uint32_t>(std::min<uint64_t>(
                          ::shelf::kernel::kQsaScoreRowTile,
                          score_floats / single_pass_stride))
                    : 0u;
            const bool use_single_pass =
                batch_active_blocks != 0u && single_pass_row_tile >= 16u;
            const uint32_t mw_dense_row_tile = use_single_pass
                ? 0u
                : ::shelf::runtime::qsa_multi_window_dense_row_tile(
                      args.rows, args.top_k, ctx.qsa_topk_workspace_bytes);
            const bool emit_dense = use_single_pass
                ? (args.top_k != 0u &&
                   (dense_counts_bytes + dense_blocks_bytes) <= ctx.qsa_topk_workspace_bytes)
                : (mw_dense_row_tile != 0u);
            const uint32_t row_tile = use_single_pass
                ? single_pass_row_tile
                : (emit_dense ? mw_dense_row_tile : ::shelf::kernel::kQsaScoreRowTile);

            const uint32_t max_vis =
                ctx.spec.max_visible_tokens != 0u ? ctx.spec.max_visible_tokens : batch_max_seq_len;
            const bool write_bitmask = mask_covers_all_blocks ||
                static_cast<uint64_t>(max_vis) <= mask_capacity_blocks * args.compress_ratio;
            if (!write_bitmask && !emit_dense) {
                return bad("direct qsa select: capped block mask requires dense output");
            }

            uint8_t* dense_base = emit_dense
                ? reinterpret_cast<uint8_t*>(ctx.qsa_topk_scores)
                : nullptr;
            uint32_t* dense_counts_base =
                emit_dense ? reinterpret_cast<uint32_t*>(dense_base) : nullptr;
            int32_t* dense_blocks_base =
                emit_dense ? reinterpret_cast<int32_t*>(dense_base + dense_counts_bytes) : nullptr;
            float* mw_state_scores = ctx.qsa_topk_scores;
            int32_t* mw_state_indices = ctx.qsa_topk_indices;
            if (!use_single_pass && emit_dense) {
                uint32_t half = ::shelf::kernel::kQsaSelectChunk;
                while (half < args.top_k) half <<= 1u;
                const uint64_t count = static_cast<uint64_t>(half) * 2u;
                const uint64_t mw_scores_bytes =
                    (static_cast<uint64_t>(mw_dense_row_tile) * count * sizeof(float) + 255ull) &
                    ~255ull;
                mw_state_scores = reinterpret_cast<float*>(dense_base + dense_total_bytes);
                mw_state_indices =
                    reinterpret_cast<int32_t*>(dense_base + dense_total_bytes + mw_scores_bytes);
            }
            bool all_dense_emitted = emit_dense;

            uint32_t launches = 0u;
            for (uint32_t rc = 0u; rc < args.rows; rc += row_tile) {
                const uint32_t rc_rows = args.rows - rc < row_tile
                    ? args.rows - rc
                    : row_tile;
                uint32_t slice_count = 0u;
                uint32_t tile_max_seq_len = 0u;
                uint32_t max_row_groups = 0u;
                for (uint32_t i = 0u; i < req_count; ++i) {
                    const auto& req = reqs[i];
                    const uint32_t begin = std::max(req.row_begin, rc);
                    const uint32_t end = std::min(req.row_begin + req.row_count, rc + rc_rows);
                    if (end <= begin) continue;
                    ++slice_count;
                    const uint32_t groups =
                        (end - begin + ::shelf::kernel::kQsaScoreRowsPerCta - 1u) /
                        ::shelf::kernel::kQsaScoreRowsPerCta;
                    if (groups > max_row_groups) max_row_groups = groups;
                    if (req.sequence_length > tile_max_seq_len)
                        tile_max_seq_len = req.sequence_length;
                }
                if (slice_count == 0u) {
                    ::shelf::kernel::QsaTopkArgs ta{};
                    ta.scores = ctx.qsa_scores;
                    ta.state_scores = ctx.qsa_topk_scores;
                    ta.state_indices = ctx.qsa_topk_indices;
                    ta.block_mask = write_bitmask
                        ? args.block_mask + static_cast<uint64_t>(rc) * args.mask_row_bytes
                        : nullptr;
                    ta.selected = args.selected != nullptr
                        ? args.selected + static_cast<uint64_t>(rc) * args.selected_row_stride
                        : nullptr;
                    ta.positions = args.positions + rc;
                    ta.rows = rc_rows;
                    ta.block_begin = 0u;
                    ta.block_count = 0u;
                    ta.score_row_stride = ::shelf::kernel::kQsaScoreBlockTile;
                    ta.blocks = args.blocks;
                    ta.compress_ratio = args.compress_ratio;
                    ta.top_k = args.top_k;
                    ta.mask_row_bytes = args.mask_row_bytes;
                    ta.selected_row_stride = args.selected_row_stride;
                    ta.first = 1u;
                    ta.last = 1u;
                    if (emit_dense) {
                        ta.dense_blocks =
                            dense_blocks_base + static_cast<uint64_t>(rc) * dense_stride;
                        ta.dense_counts = dense_counts_base + rc;
                        ta.dense_row_stride = dense_stride;
                    }
                    const hipError_t error =
                        ::shelf::kernel::launch_qsa_topk_single_pass(ta, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("direct qsa topk launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;
                    continue;
                }
                const uint32_t block_tile =
                    rc_rows < 64u
                        ? 64u
                        : (rc_rows < 256u
                               ? 256u
                               : ::shelf::kernel::kQsaScoreBlocksPerCta);
                const uint32_t active_blocks =
                    qsa_active_block_limit(args, ctx, tile_max_seq_len);
                if (use_single_pass && active_blocks <= single_pass_stride) {
                    const uint32_t max_block_tiles =
                        (active_blocks + block_tile - 1u) / block_tile;
                    if (max_block_tiles != 0u) {
                        ::shelf::kernel::QsaScoreBatchedArgs ba{};
                        ba.q = args.q;
                        ba.pooled_base = args.pooled_base;
                        ba.pooled_scales_base = args.pooled_scales_base;
                        ba.scores = ctx.qsa_scores;
                        ba.row_sequence_slots = args.row_sequence_slots;
                        ba.requests = reqs;
                        ba.request_count = req_count;
                        ba.row_tile_begin = rc;
                        ba.row_tile_rows = rc_rows;
                        ba.block_begin = 0u;
                        ba.block_count = active_blocks;
                        ba.block_tile = block_tile;
                        ba.max_row_groups = max_row_groups;
                        ba.max_block_tiles = max_block_tiles;
                        ba.max_blocks = args.blocks;
                        ba.score_row_stride = single_pass_stride;
                        ba.n_heads = args.n_heads;
                        ba.head_dim = args.head_dim;
                        ba.compress_ratio = args.compress_ratio;
                        ba.state_index = args.state_index;
                        ba.max_sequences = args.max_sequences;
                        ba.q_row_stride = args.q_row_stride;
                        ba.pooled_slot_stride = args.pooled_slot_stride;
                        ba.pooled_layer_stride = args.pooled_layer_stride;
                        ba.pooled_scale_slot_stride = args.pooled_scale_slot_stride;
                        ba.pooled_scale_layer_stride = args.pooled_scale_layer_stride;
                        ba.index_dtype = args.index_dtype;
                        ba.scale = args.scale;
                        const hipError_t error =
                            ::shelf::kernel::launch_qsa_score_wmma_batched(ba, stream);
                        if (error != hipSuccess)
                            return Status::hip_error("direct qsa score launch",
                                                     hipGetErrorString(error), __FILE__, __LINE__);
                        ++launches;
                    }
                    ::shelf::kernel::QsaTopkArgs ta{};
                    ta.scores = ctx.qsa_scores;
                    ta.state_scores = ctx.qsa_topk_scores;
                    ta.state_indices = ctx.qsa_topk_indices;
                    ta.block_mask = write_bitmask
                        ? args.block_mask + static_cast<uint64_t>(rc) * args.mask_row_bytes
                        : nullptr;
                    ta.selected = args.selected != nullptr
                        ? args.selected + static_cast<uint64_t>(rc) * args.selected_row_stride
                        : nullptr;
                    ta.positions = args.positions + rc;
                    ta.rows = rc_rows;
                    ta.block_begin = 0u;
                    ta.block_count = active_blocks;
                    ta.score_row_stride = single_pass_stride;
                    ta.blocks = args.blocks;
                    ta.compress_ratio = args.compress_ratio;
                    ta.top_k = args.top_k;
                    ta.mask_row_bytes = args.mask_row_bytes;
                    ta.selected_row_stride = args.selected_row_stride;
                    ta.first = 1u;
                    ta.last = 1u;
                    if (emit_dense) {
                        ta.dense_blocks =
                            dense_blocks_base + static_cast<uint64_t>(rc) * dense_stride;
                        ta.dense_counts = dense_counts_base + rc;
                        ta.dense_row_stride = dense_stride;
                    }
                    const hipError_t error =
                        ::shelf::kernel::launch_qsa_topk_single_pass(ta, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("direct qsa topk launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;
                    continue;
                }
                if (use_single_pass || !emit_dense) {
                    if (!write_bitmask) {
                        return bad("direct qsa select: capped block mask requires dense output");
                    }
                    all_dense_emitted = false;
                }
                const bool mw_emit_dense = !use_single_pass && emit_dense;
                for (uint32_t bt = 0u; bt < active_blocks;
                     bt += ::shelf::kernel::kQsaScoreBlockTile) {
                    const uint32_t tile_blocks =
                        active_blocks - bt < ::shelf::kernel::kQsaScoreBlockTile
                            ? active_blocks - bt
                            : ::shelf::kernel::kQsaScoreBlockTile;
                    const uint32_t max_block_tiles =
                        (tile_blocks + block_tile - 1u) / block_tile;
                    if (max_block_tiles != 0u) {
                        ::shelf::kernel::QsaScoreBatchedArgs ba{};
                        ba.q = args.q;
                        ba.pooled_base = args.pooled_base;
                        ba.pooled_scales_base = args.pooled_scales_base;
                        ba.scores = ctx.qsa_scores;
                        ba.row_sequence_slots = args.row_sequence_slots;
                        ba.requests = reqs;
                        ba.request_count = req_count;
                        ba.row_tile_begin = rc;
                        ba.row_tile_rows = rc_rows;
                        ba.block_begin = bt;
                        ba.block_count = tile_blocks;
                        ba.block_tile = block_tile;
                        ba.max_row_groups = max_row_groups;
                        ba.max_block_tiles = max_block_tiles;
                        ba.max_blocks = args.blocks;
                        ba.score_row_stride = ::shelf::kernel::kQsaScoreBlockTile;
                        ba.n_heads = args.n_heads;
                        ba.head_dim = args.head_dim;
                        ba.compress_ratio = args.compress_ratio;
                        ba.state_index = args.state_index;
                        ba.max_sequences = args.max_sequences;
                        ba.q_row_stride = args.q_row_stride;
                        ba.pooled_slot_stride = args.pooled_slot_stride;
                        ba.pooled_layer_stride = args.pooled_layer_stride;
                        ba.pooled_scale_slot_stride = args.pooled_scale_slot_stride;
                        ba.pooled_scale_layer_stride = args.pooled_scale_layer_stride;
                        ba.index_dtype = args.index_dtype;
                        ba.scale = args.scale;
                        const hipError_t error =
                            ::shelf::kernel::launch_qsa_score_wmma_batched(ba, stream);
                        if (error != hipSuccess)
                            return Status::hip_error("direct qsa score launch",
                                                     hipGetErrorString(error), __FILE__, __LINE__);
                        ++launches;
                    }
                    ::shelf::kernel::QsaTopkArgs ta{};
                    ta.scores = ctx.qsa_scores;
                    ta.state_scores = mw_emit_dense ? mw_state_scores : ctx.qsa_topk_scores;
                    ta.state_indices = mw_emit_dense ? mw_state_indices : ctx.qsa_topk_indices;
                    ta.block_mask = write_bitmask
                        ? args.block_mask + static_cast<uint64_t>(rc) * args.mask_row_bytes
                        : nullptr;
                    ta.selected = args.selected != nullptr
                        ? args.selected + static_cast<uint64_t>(rc) * args.selected_row_stride
                        : nullptr;
                    ta.positions = args.positions + rc;
                    ta.rows = rc_rows;
                    ta.block_begin = bt;
                    ta.block_count = tile_blocks;
                    ta.score_row_stride = ::shelf::kernel::kQsaScoreBlockTile;
                    ta.blocks = args.blocks;
                    ta.compress_ratio = args.compress_ratio;
                    ta.top_k = args.top_k;
                    ta.mask_row_bytes = args.mask_row_bytes;
                    ta.selected_row_stride = args.selected_row_stride;
                    ta.first = bt == 0u ? 1u : 0u;
                    ta.last = bt + tile_blocks >= active_blocks ? 1u : 0u;
                    if (mw_emit_dense) {
                        ta.dense_blocks =
                            dense_blocks_base + static_cast<uint64_t>(rc) * dense_stride;
                        ta.dense_counts = dense_counts_base + rc;
                        ta.dense_row_stride = dense_stride;
                    }
                    const hipError_t error = ::shelf::kernel::launch_qsa_topk(ta, stream);
                    if (error != hipSuccess)
                        return Status::hip_error("direct qsa topk launch",
                                                 hipGetErrorString(error), __FILE__, __LINE__);
                    ++launches;
                }
            }
            if (all_dense_emitted) {
                ctx.qsa_dense_blocks = dense_blocks_base;
                ctx.qsa_dense_counts = dense_counts_base;
                ctx.qsa_dense_mask_ptr = block_mask;
                ctx.qsa_dense_row_stride = dense_stride;
                ctx.qsa_dense_rows = args.rows;
            }
            record_physical_launch(launches);
            record_optimized_op();
            return Status::make_ok();
        }
    }
    if (!mask_covers_all_blocks) {
        if (ctx.qsa_topk_scores == nullptr ||
            ::shelf::runtime::qsa_dense_table_bytes(rows, args.top_k) >
                ctx.qsa_topk_workspace_bytes) {
            return bad("direct qsa select: dense fallback workspace missing");
        }
        args.dense_counts = reinterpret_cast<uint32_t*>(ctx.qsa_topk_scores);
        args.selected = reinterpret_cast<int32_t*>(args.dense_counts +
            ((static_cast<uint64_t>(rows) + 63u) & ~63ull));
        args.selected_row_stride = ::shelf::runtime::qsa_dense_row_stride(args.top_k);
    }
    const hipError_t error = ::shelf::kernel::launch_qsa_select_batch(args, stream);
    if (error != hipSuccess) {
        return Status::hip_error("direct qsa select launch", hipGetErrorString(error),
                                 __FILE__, __LINE__);
    }
    if (args.dense_counts != nullptr) {
        ctx.qsa_dense_blocks = args.selected;
        ctx.qsa_dense_counts = args.dense_counts;
        ctx.qsa_dense_mask_ptr = block_mask;
        ctx.qsa_dense_row_stride = args.selected_row_stride;
        ctx.qsa_dense_rows = rows;
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

}  // namespace shelf::execution
