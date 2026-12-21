#include <shelf/inference/execution/cpu_moe.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <utility>
#include <shelf/runtime/executor.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_abi.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>
#include <shelf/components/tp/p2p_protocol_contract.h>
#include <shelf/kernels/arch/looped_qwen/looped_qwen.h>
#include <shelf/kernels/fused/moe/persistent_m1.h>
#include <shelf/runtime/stream_bridge.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/qsa_dispatch.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <cstdlib>
#include <shelf/runtime/execution/row_bucket.h>
#include <shelf/runtime/exl3_dense_workspace.h>
#include <shelf/kernels/arch/gdn/recurrence.h>
#include <shelf/kernels/optimized/sampling.h>
#include <shelf/components/spec/spec_sampling_coupling.h>
#include <shelf/runtime/executor_footprint.h>
#include <shelf/runtime/program/program.h>
#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/types.h>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
#include <shelf/inference/execution/selectors/embedding_selector.h>
#include <shelf/kernels/optimized/radix_topn.h>
#include <shelf/kernels/optimized/stochastic_sampling.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/kernels/optimized/sampling_common.h>

namespace shelf {
namespace runtime {
namespace {

struct PreparedBatch {
    uint32_t num_tokens = 0;
    uint32_t num_requests = 0;
    uint32_t num_outputs = 0;
    uint32_t num_sampled_outputs = 0;
    uint32_t num_stochastic_outputs = 0;
    bool stochastic_topk_eligible = false;
    bool has_token_bitmask = false;
    bool has_presence_penalty = false;
    uint32_t stochastic_top_k = 0;
};

struct ReservationEntry {
    PagedSequenceState* seq = nullptr;
    ::shelf::runtime::RequestHandle handle{};
    uint32_t old_block_size = 0;
};

void poison_if_current(
    PagedSequenceState* sequence,
    ::shelf::runtime::RequestHandle handle) noexcept {
    if (sequence == nullptr) {
        return;
    }
    if (!::shelf::runtime::request_handle_equal(
            sequence->request_handle(), handle)) {
        return;
    }
    sequence->mark_poisoned();
}

constexpr uint32_t kHostExternalCapacity = 16u;
static_assert(4u + kMaxTargetHiddenTaps <= kHostExternalCapacity,
              "host external output capacity must cover the fixed outputs plus taps");
static_assert(kHostExternalCapacity <= execution::kHostExternalValueCapacity,
              "host execution context must own storage for every host external value");

TpFineGrainedP2PView custom_decode_peer_view(const Executor& executor) noexcept {
    const auto* tp = executor.config.tp;
    if (tp == nullptr || (tp->tp_size != 2u && tp->tp_size != 4u) ||
        executor.tp_barrier == nullptr) return {};
    return executor.tp_barrier->fine_grained_p2p_view(static_cast<int>(tp->tp_rank));
}

bool force_legacy_graph_enabled() noexcept {
    const char* v = std::getenv("SHELF_FORCE_LEGACY_GRAPH");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

bool executor_tp_enabled(const Executor& executor) noexcept {
    return !executor.tp_schedules.empty() ||
           (executor.direct_only && executor.config.tp != nullptr && executor.config.tp->tp_size > 1u);
}

Status build_host_execution_context(
    Executor& executor,
    const ::shelf::runtime::Program* program,
    ::shelf::runtime::RowBucket bucket,
    uint32_t* status_ptr,
    uint32_t actual_rows,
    uint32_t actual_outputs,
    uint32_t actual_sampled_outputs,
    uint32_t actual_stochastic_outputs,
    uint32_t request_count,
    const DeviceRequestDescriptor* staged_requests,
    uint32_t num_decode_requests,
    uint32_t num_verify_requests,
    uint32_t num_prefill_requests,
    uint32_t min_visible_tokens,
    uint32_t max_visible_tokens,
    ::shelf::runtime::ExecutionRole role,
    const ExecuteBatchOptions& options,
    bool stochastic_topk_eligible,
    uint32_t stochastic_top_k,
    execution::HostExecutionContext& ctx) {
    if (status_ptr == nullptr) {
        return Status::invalid_argument("status pointer must be non-null", __FILE__, __LINE__);
    }
    if (executor.batch_context == nullptr) {
        return Status::invalid_state("batch context not bound", __FILE__, __LINE__);
    }
    const uint32_t weight_slot_count =
        program != nullptr ? program->weight_slot_count
                           : static_cast<uint32_t>(executor.host_weight_slots.size());
    const uint32_t parameter_slot_count =
        program != nullptr ? program->parameter_slot_count
                           : static_cast<uint32_t>(executor.host_parameter_slots.size());
    const uint32_t external_input_count =
        program != nullptr ? program->external_input_count : executor.direct_external_input_count;
    const uint32_t external_output_count =
        program != nullptr ? program->external_output_count : executor.direct_external_output_count;
    const std::size_t program_workspace_bytes =
        program != nullptr ? program->workspace.total_bytes : executor.direct_workspace_bytes;
    if (executor.host_weight_table == nullptr && weight_slot_count != 0u) {
        return Status::invalid_state("host weight table not uploaded", __FILE__, __LINE__);
    }
    if (executor.host_parameter_table == nullptr && parameter_slot_count != 0u) {
        return Status::invalid_state("host parameter table not uploaded", __FILE__, __LINE__);
    }
    if (external_input_count > kHostExternalCapacity ||
        external_output_count > kHostExternalCapacity) {
        return Status::unsupported("host backend external count exceeds static capacity",
                                   __FILE__, __LINE__);
    }
    if (program != nullptr &&
        (executor.dispatch_staging == nullptr || executor.host_dispatch_staging == nullptr ||
         executor.dispatch_staging_bytes == 0)) {
        return Status::invalid_state("dispatch staging not allocated", __FILE__, __LINE__);
    }
    auto* token_ids = executor.batch_context_storage.token_ids.data<int32_t>();
    for (uint32_t i = 0; i < external_input_count; ++i) {
        if (i == 0u) {
            ctx.external_input_storage[i] = static_cast<void*>(token_ids);
        } else if (i == 1u) {
            void* hidden_in = executor.input_hidden.data<void>();
            if (hidden_in == nullptr) {
                return Status::invalid_state(
                    "external hidden input has no bound buffer", __FILE__, __LINE__);
            }
            ctx.external_input_storage[i] = hidden_in;
        } else if (i == 2u) {
            void* mask_in = executor.input_mask.data<void>();
            if (mask_in == nullptr) {
                return Status::invalid_state(
                    "external mask input has no bound buffer", __FILE__, __LINE__);
            }
            ctx.external_input_storage[i] = mask_in;
        } else {
            return Status::invalid_state("external input has no bound buffer", __FILE__,
                                         __LINE__);
        }
    }
    for (uint32_t i = 0; i < external_output_count; ++i) {
        if (i == 0u) {
            ctx.external_output_storage[i] = executor.output_hidden.data<void>();
        } else if (i == 1u) {
            ctx.external_output_storage[i] = executor.logits.data<void>();
        } else if (i == 2u) {
            ctx.external_output_storage[i] = executor.sampled_tokens.data<void>();
        } else if (i == 3u) {
            ctx.external_output_storage[i] = executor.token_hidden.data<void>();
        } else if (executor.config.emit_normed_token_hidden &&
                   i == 4u + executor.config.target_hidden_tap_count) {
            void* normed = executor.normed_token_hidden.data<void>();
            if (normed == nullptr) {
                return Status::invalid_state(
                    "normed token hidden output has no bound buffer", __FILE__, __LINE__);
            }
            ctx.external_output_storage[i] = normed;
        } else {
            const uint32_t tap = i - 4u;
            if (tap >= executor.config.target_hidden_tap_count) {
                return Status::invalid_state(
                    "external output has no bound buffer", __FILE__, __LINE__);
            }
            ctx.external_output_storage[i] =
                executor.dflash_target_hidden[tap].data<void>();
        }
    }
    ctx.external_inputs = ctx.external_input_storage;
    ctx.external_outputs = ctx.external_output_storage;
    auto* ws_base = executor.execution_workspace.data<uint8_t>();
    if (ws_base == nullptr) {
        return Status::invalid_state("execution workspace not allocated", __FILE__, __LINE__);
    }
    constexpr uint64_t kScratchFloats = 3145728;
    const uint64_t scratch_offset =
        (static_cast<uint64_t>(program_workspace_bytes) + 255ull) & ~255ull;
    if (scratch_offset + kScratchFloats * sizeof(float) >
        executor.execution_workspace.allocation_bytes()) {
        return Status::insufficient_memory("execution workspace too small for scratch",
                                           __FILE__, __LINE__);
    }
    ctx.batch_context = executor.batch_context;
    ctx.value_trace = executor.value_trace;
    ctx.role = role;
    ctx.custom_layer_dispatch = executor.config.custom_decode.layer_dispatch;
    ctx.use_batched_exl3 = executor.config.custom_decode.use_batched_exl3 && !executor.config.tp;
    ctx.tp_graph_replay_only = options.tp_graph_replay_only;
    ctx.spec.gdn_spec_history = options.gdn_spec_history;
    ctx.spec.gdn_compact = options.gdn_compact;
    ctx.spec.qsa_spec_history = options.qsa_spec_history;
    ctx.spec.ple_conv_history = options.ple_conv_history;
    ctx.spec.tree_anc_offsets = options.tree_anc_offsets;
    ctx.spec.tree_anc_positions = options.tree_anc_positions;
    ctx.spec.tree_committed_end = options.tree_committed_end;
    ctx.spec.tree_committed_end_rows = options.tree_committed_end_rows;
    ctx.spec.tree_row_parent = options.tree_row_parent;
    ctx.rope_positions = options.rope_positions;
    ctx.mm_embed_rows = options.mm_embed_rows;
    ctx.mm_embeds = options.mm_embeds;
    ctx.mm_embed_count = options.mm_embed_count;
    ctx.mm_embed_hidden = options.mm_embed_hidden;
    ctx.mrope_pos_3d = options.mrope_pos_3d;
    ctx.mrope_section[0] = options.mrope_section[0];
    ctx.mrope_section[1] = options.mrope_section[1];
    ctx.mrope_section[2] = options.mrope_section[2];
    ctx.block_mask_all_ones = options.mask_all_ones;
    ctx.model_state = executor.host_model_state;
    ctx.state_views = executor.host_model_state.state_table;
    ctx.moe_aux = &executor.moe_aux;
    ctx.cpu_moe = executor.cpu_moe.get();
    if (weight_slot_count > executor.host_weight_slots.size()) {
        return Status::invalid_state(
            "program weight_slot_count exceeds host weight slots", __FILE__, __LINE__);
    }
    if (parameter_slot_count > executor.host_parameter_slots.size()) {
        return Status::invalid_state(
            "program parameter_slot_count exceeds host parameter slots", __FILE__, __LINE__);
    }
    ctx.weights = executor.host_weight_slots.data();
    ctx.device_weights = executor.host_weight_table;
    ctx.custom_decode_cache = &executor.custom_decode_cache;
    ctx.direct_model_state =
        (executor.config.direct_forward.active() &&
         (executor.direct_only || !force_legacy_graph_enabled()))
            ? executor.config.direct_forward.state.get()
            : nullptr;
    ctx.tp_rank = executor.config.tp != nullptr ? executor.config.tp->tp_rank
                                                : static_cast<uint32_t>(executor.tp_rank);
    ctx.tp_size = executor.config.tp != nullptr ? executor.config.tp->tp_size : 1u;
    const auto fg = custom_decode_peer_view(executor);
    ctx.tp_fg_my_inbox = fg.my_inbox;
    ctx.tp_fg_peer_inbox = fg.peer_inbox;
    ctx.tp_fg_my_flags = fg.my_flags;
    ctx.tp_fg_peer_flags = fg.peer_flags;
    for (uint32_t r = 0u; r < 4u; ++r) {
        ctx.tp_fg4_inbox[r] = fg.fg4_inbox[r];
        ctx.tp_fg4_flags[r] = fg.fg4_flags[r];
    }
    ctx.tp_fg4_seq = fg.fg4_seq;
    ctx.tp_fg4_aborted = fg.fg4_aborted;
    ctx.tp_fg_mcu_my_aux = fg.mcu_my_aux;
    ctx.tp_fg_mcu_peer_aux = fg.mcu_peer_aux;
    ctx.cvec = executor.cvec_device.view();
    ctx.weight_count = weight_slot_count;
    ctx.parameters = executor.host_parameter_table;
    ctx.parameter_count = parameter_slot_count;
    ctx.host_parameters = executor.host_parameter_slots.data();
    ctx.host_parameter_count = static_cast<uint32_t>(executor.host_parameter_slots.size());
    ctx.row_positions = executor.batch_context_storage.row_positions.data<uint32_t>();
    ctx.rope_inv_freq = executor.rope_inv_freq.data<double>();
    ctx.rope_table_stride = executor.rope_table_stride;
    ctx.rope_table_count = executor.rope_table_count;
    ctx.row_sequence_slots = executor.batch_context_storage.row_sequence_slots.data<uint32_t>();
    ctx.external_input_count = external_input_count;
    ctx.external_output_count = external_output_count;
    ctx.loop_think_state = executor.loop_think_state.data<uint32_t>();
    ctx.loop_think_mask = executor.loop_think_mask.data<uint32_t>();
    ctx.loop_think_state_capacity =
        executor.loop_think_state.ndim() > 0 ? static_cast<uint32_t>(executor.loop_think_state.dim(0)) : 0u;
    ctx.loop_think_mask_capacity =
        executor.loop_think_mask.ndim() > 0 ? static_cast<uint32_t>(executor.loop_think_mask.dim(0)) : 0u;
    ctx.workspace = ws_base;
    ctx.workspace_bytes = executor.execution_workspace.allocation_bytes();
    ctx.scratch = reinterpret_cast<float*>(ws_base + scratch_offset);
    ctx.scratch_floats = static_cast<uint32_t>(kScratchFloats);
    const uint64_t attn_partial_offset =
        (scratch_offset + kScratchFloats * sizeof(float) + 255ull) & ~255ull;
    if (attn_partial_offset + execution::kDecodeAttnPartialBytes >
        executor.execution_workspace.allocation_bytes()) {
        return Status::insufficient_memory("execution workspace too small for attention partials",
                                           __FILE__, __LINE__);
    }
    ctx.decode_attn_partials = ws_base + attn_partial_offset;
    ctx.decode_attn_partial_bytes = static_cast<uint32_t>(execution::kDecodeAttnPartialBytes);
    uint64_t qsa_end = (attn_partial_offset + execution::kDecodeAttnPartialBytes + 255ull) & ~255ull;
    const bool needs_qsa_ws =
        program != nullptr ? (program_needs_qsa_workspace(*program) || executor.direct_needs_qsa_workspace)
                           : executor.direct_needs_qsa_workspace;
    if (needs_qsa_ws) {
        const uint64_t workspace_bytes = executor.execution_workspace.allocation_bytes();
        const uint64_t score_bytes =
            static_cast<uint64_t>(::shelf::kernel::kQsaScoreRowTile) *
            ::shelf::kernel::kQsaScoreBlockTile * sizeof(float);
        const uint64_t state_bytes =
            static_cast<uint64_t>(::shelf::kernel::kQsaScoreRowTile) * 2u *
            ::shelf::kernel::kQsaSelectMaxTopK * sizeof(float);
        const uint64_t total = score_bytes + 2u * state_bytes;
        if (qsa_end + total > workspace_bytes) {
            return Status::insufficient_memory("execution workspace too small for QSA scores",
                                               __FILE__, __LINE__);
        }
        ctx.qsa_topk_workspace_bytes = total - score_bytes;
        ctx.qsa_scores = reinterpret_cast<float*>(ws_base + qsa_end);
        ctx.qsa_scores_bytes = score_bytes;
        ctx.qsa_topk_scores = reinterpret_cast<float*>(ws_base + qsa_end + score_bytes);
        ctx.qsa_topk_indices = reinterpret_cast<int32_t*>(
            ws_base + qsa_end + score_bytes + state_bytes);
        qsa_end = (qsa_end + total + 255ull) & ~255ull;
    }
    const uint64_t total_ws_bytes = executor.execution_workspace.allocation_bytes();
    constexpr uint64_t kCtrlBytes = (sizeof(::shelf::kernel::MoePersistentCtrl) + 255ull) & ~255ull;
    uint64_t ctrl_bytes = 0ull;
    uint64_t ctrl_offset = 0ull;
    if (total_ws_bytes >= qsa_end + kCtrlBytes) {
        const uint64_t candidate_offset = (total_ws_bytes - kCtrlBytes) & ~255ull;
        if (candidate_offset >= qsa_end) {
            ctrl_offset = candidate_offset;
            ctrl_bytes = kCtrlBytes;
            ctx.moe_persistent_ctrl = ws_base + ctrl_offset;
            ctx.moe_persistent_ctrl_bytes = ctrl_bytes;
        }
    }
    const bool needs_exl3_ws =
        program != nullptr ? (program_needs_exl3_workspace(*program) || executor.direct_needs_exl3_workspace)
                           : executor.direct_needs_exl3_workspace;
    if (needs_exl3_ws) {
        const Exl3WorkspaceBytes exl3 = exl3_workspace_bytes(
            padded_row_count(executor.config.max_batch_rows),
            executor.config.exl3_linear_shape);
        const uint64_t workspace_bytes = ctrl_bytes != 0ull ? ctrl_offset : total_ws_bytes;
        const uint64_t exl3_xrot_offset = qsa_end;
        if (exl3_xrot_offset + exl3.xrot > workspace_bytes) {
            return Status::insufficient_memory("execution workspace too small for EXL3 xrot",
                                               __FILE__, __LINE__);
        }
        ctx.exl3_xrot = ws_base + exl3_xrot_offset;
        ctx.exl3_xrot_bytes = static_cast<uint32_t>(exl3.xrot);
        const uint64_t exl3_dense_offset = (exl3_xrot_offset + exl3.xrot + 255ull) & ~255ull;
        if (exl3_dense_offset + exl3.dense > workspace_bytes) {
            return Status::insufficient_memory("execution workspace too small for EXL3 dense",
                                               __FILE__, __LINE__);
        }
        ctx.exl3_dense = ws_base + exl3_dense_offset;
        ctx.exl3_dense_bytes = static_cast<uint64_t>(exl3.dense);
        const uint64_t exl3_accum_offset = (exl3_dense_offset + exl3.dense + 255ull) & ~255ull;
        if (exl3_accum_offset + exl3.accum > workspace_bytes) {
            return Status::insufficient_memory("execution workspace too small for EXL3 accum",
                                               __FILE__, __LINE__);
        }
        ctx.exl3_accum = ws_base + exl3_accum_offset;
        ctx.exl3_accum_bytes = static_cast<uint64_t>(exl3.accum);
        const uint64_t exl3_rowsum_offset = (exl3_accum_offset + exl3.accum + 255ull) & ~255ull;
        if (exl3_rowsum_offset >= workspace_bytes) {
            return Status::insufficient_memory("execution workspace too small for EXL3 rowsum",
                                               __FILE__, __LINE__);
        }
        ctx.exl3_rowsum = ws_base + exl3_rowsum_offset;
        ctx.exl3_rowsum_bytes = workspace_bytes - exl3_rowsum_offset;
    }
    if (!options.require_exact_logits &&
        executor.head_screen_source != nullptr &&
        executor.head_screen_mode != ::shelf::kernel::HeadScreenMode::Off) {
        ctx.head_screen_codes = executor.head_screen_codes.data<void>();
        ctx.head_screen_scales = executor.head_screen_scales.data<uint16_t>();
        ctx.head_screen_source = executor.head_screen_source;
        ctx.head_screen_mode = executor.head_screen_mode;
        ctx.head_screen_hot = executor.head_screen_hot;
    }
    ctx.mtp_draft = executor.config.mtp_draft;
    ctx.error_word = status_ptr;
    ctx.bucket_m = program != nullptr ? static_cast<uint32_t>(program->row_bucket)
                                      : ::shelf::runtime::row_bucket_limit(bucket);
    ctx.staging = executor.dispatch_staging;
    ctx.staging_bytes = executor.dispatch_staging_bytes;
    ctx.host_staging = executor.host_dispatch_staging;
    ctx.staging_pool = &executor.staging_pool;
    if (program != nullptr) {
        const size_t meta_idx =
            static_cast<size_t>(program - &executor.program_set.programs[0]);
        ctx.program_meta =
            (meta_idx < executor.program_staging_meta.size())
                ? &executor.program_staging_meta[meta_idx]
                : nullptr;
    } else {
        ctx.program_meta = nullptr;
    }
    ctx.actual_rows = actual_rows;
    ctx.actual_outputs = actual_outputs;
    ctx.num_requests = request_count;
    ctx.num_decode_requests = num_decode_requests;
    ctx.num_verify_requests = num_verify_requests;
    ctx.num_prefill_requests = num_prefill_requests;
    ctx.layer_override_count = 0;
    ctx.mcu_mtp_tail = options.mcu_mtp_tail;
    ctx.mcu_batch_burst = options.mcu_batch_burst;
    for (std::size_t oi = 0;
         oi < executor.layer_override_value_ids.size() &&
         oi < sizeof(ctx.layer_override_storage) / sizeof(ctx.layer_override_storage[0]);
         ++oi) {
        ctx.layer_override_storage[oi] = execution::LayerInputOverride{
            ::shelf::runtime::ValueId{executor.layer_override_value_ids[oi]},
            executor.layer_override_host[oi].data(),
            executor.layer_override_rows[oi],
            executor.layer_override_hidden[oi]};
        ++ctx.layer_override_count;
    }
    if (ctx.layer_override_count != 0) {
        ctx.layer_overrides = ctx.layer_override_storage;
    }
    ctx.actual_sampled_outputs = actual_sampled_outputs;
    ctx.actual_stochastic_outputs = actual_stochastic_outputs;
    ctx.staged_requests = staged_requests;
    ctx.staged_request_count = request_count;
    uint32_t staged_verify = 0u;
    if (ctx.staged_requests != nullptr) {
        for (uint32_t i = 0u; i < request_count; ++i) {
            if (ctx.staged_requests[i].execution_class ==
                ::shelf::runtime::ExecutionClass::SPEC_VERIFY) {
                ++staged_verify;
            }
        }
    } else {
        staged_verify = 0u;
    }
    ctx.staged_verify_request_count = staged_verify;
    ctx.output_sampling_params =
        executor.batch_context_storage.output_sampling_params
            .data<::shelf::runtime::DeviceSamplingParams>();
    ctx.device_requests = executor.batch_context_storage.requests
                              .data<::shelf::runtime::DeviceRequestDescriptor>();
    ctx.device_output_rows =
        executor.batch_context_storage.output_rows.data<uint32_t>();
    ctx.batch_token_ids =
        executor.batch_context_storage.token_ids.data<int32_t>();
    ctx.stochastic_topk_eligible = stochastic_topk_eligible;
    ctx.stochastic_top_k = stochastic_top_k;
    ctx.stochastic_topk_ids = executor.stochastic_topk_ids.data<int32_t>();
    ctx.stochastic_topk_logits = executor.stochastic_topk_logits.data<float>();
    ctx.stochastic_topk_scratch = executor.stochastic_topk_scratch.data<uint8_t>();
    ctx.stochastic_topk_partitions = executor.stochastic_topk_partitions;
    ctx.stochastic_topk_scratch_bytes =
        static_cast<uint32_t>(executor.stochastic_topk_scratch_bytes);
    ctx.stochastic_topk_active_counts =
        executor.stochastic_topk_active_counts.data<uint32_t>();
    ctx.spec.min_visible_tokens = min_visible_tokens;
    ctx.spec.max_visible_tokens = max_visible_tokens;
    ctx.splitk_tuning_rows = 0u;
    ctx.attention_tuning_rows =
        role == ::shelf::runtime::ExecutionRole::Verify && request_count == 1u ? 1u : 0u;
    return Status::make_ok();
}

// Debug-only layer output dump (SHELF_LAYER_DUMP_DIR). The values are captured by the
// value trace right after the producing dispatch, because the workspace is reused by later
// layers and a post-run copy would read a different value.
struct LayerOutputDump {
    const std::vector<std::pair<std::string, std::uint32_t>>* entries = nullptr;
    int rank = 0;
    std::uint32_t run = 0;
    std::string dir;

    void on_value(std::uint32_t value_id, const void* device_ptr, std::uint32_t row_stride,
                  std::uint32_t feature_count, ::shelf::runtime::ValueDType dtype,
                  std::uint32_t rows, hipStream_t stream) const {
        if (device_ptr == nullptr ||
            (dtype != ::shelf::runtime::ValueDType::BF16 &&
             dtype != ::shelf::runtime::ValueDType::F32) ||
            rows == 0u || feature_count == 0u || entries == nullptr)
            return;
        const std::string* name = nullptr;
        for (const auto& entry : *entries) {
            if (entry.second == value_id) {
                name = &entry.first;
                break;
            }
        }
        if (name == nullptr) return;
        if (hipStreamSynchronize(stream) != hipSuccess) return;
        char path[512];
        std::snprintf(path, sizeof(path), "%s/tp%d_run%u_%s.bin", dir.c_str(), rank, run,
                      name->c_str());
        FILE* file = std::fopen(path, "wb");
        if (file == nullptr) return;
        const std::size_t element_bytes =
            dtype == ::shelf::runtime::ValueDType::F32 ? 4u : 2u;
        std::vector<std::uint8_t> row(static_cast<std::size_t>(feature_count) *
                                      element_bytes);
        for (std::uint32_t r = 0; r < rows; ++r) {
            const void* src = static_cast<const std::uint8_t*>(device_ptr) +
                              static_cast<std::size_t>(r) * row_stride * element_bytes;
            if (hipMemcpy(row.data(), src, row.size(), hipMemcpyDeviceToHost) != hipSuccess)
                break;
            std::fwrite(row.data(), element_bytes, feature_count, file);
        }
        std::fclose(file);
        std::snprintf(path, sizeof(path), "%s/tp%d_run%u_%s.meta", dir.c_str(), rank,
                      run, name->c_str());
        if (FILE* meta = std::fopen(path, "w")) {
            std::fprintf(meta, "rows %u\nfeatures %u\nstride %u\nelem %zu\nid %u\nptr %p\n",
                         rows, feature_count, row_stride, element_bytes, value_id,
                         device_ptr);
            std::fclose(meta);
        }
    }
};

constexpr bool layer_output_dump_enabled() { return false; }

static bool tp_segment_graph_enabled() {
    const char* env = std::getenv("SHELF_TP_HIP_GRAPH");
    return env == nullptr || env[0] == '\0' || env[0] != '0';
}

static constexpr uint32_t tp_segment_graph_verify_max_rows() { return 64u; }



// One program run starts here, whichever execution path it then takes. The plan scratch of a
// grouped expert FFN is accumulated into by the router, so the run has to be prepared before
// the first op: a multi-rank run is not allowed to skip it, and a rank prepares its own scratch
// on its own stream.
Status launch_program_run(
    Executor& executor,
    const ::shelf::runtime::Program* program,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    uint32_t dispatch_count, bool& model_started, bool poison_workspace) {
    if (ctx.error_word == nullptr) {
        return Status::invalid_state("error word not bound", __FILE__, __LINE__);
    }
    if (program != nullptr) {
        const Status prepared =
            ::shelf::execution::prepare_program_run(*program, ctx, stream, poison_workspace);
        if (!prepared.ok()) return prepared;
    } else if (poison_workspace && ctx.workspace != nullptr && executor.direct_workspace_bytes > 0u) {
        const hipError_t perr =
            hipMemsetAsync(ctx.workspace, 0x7f, executor.direct_workspace_bytes, stream);
        if (perr != hipSuccess) {
            return Status::hip_error("hipMemsetAsync direct workspace poison",
                                     hipGetErrorString(perr), __FILE__, __LINE__);
        }
    }
    const hipError_t word_err =
        hipMemsetAsync(ctx.error_word, 0, sizeof(uint32_t), stream);
    if (word_err != hipSuccess) {
        return Status::hip_error("hipMemsetAsync error word", hipGetErrorString(word_err),
                                 __FILE__, __LINE__);
    }

    const bool use_direct = executor.config.direct_forward.active() &&
                            (program == nullptr || !force_legacy_graph_enabled());
    const size_t program_index =
        program != nullptr ? static_cast<size_t>(program - executor.program_set.programs.data())
                           : 0u;
    const bool dump_layers = program != nullptr && layer_output_dump_enabled() &&
                             (!executor.layer_output_value_ids.empty() ||
                              !executor.trace_value_ids.empty());
    std::vector<std::pair<std::string, std::uint32_t>> dump_entries;
    LayerOutputDump dump;
    ::shelf::execution::ValueTraceSink dump_sink;
    if (dump_layers) {
        for (std::size_t i = 0; i < executor.layer_output_value_ids.size(); ++i) {
            dump_entries.emplace_back("L" + std::to_string(executor.layer_output_layers[i]),
                                      executor.layer_output_value_ids[i]);
        }
        for (std::size_t i = 0; i < executor.trace_value_ids.size(); ++i) {
            std::string name = executor.trace_names[i];
            for (char& c : name)
                if (c == '.' || c == '/') c = '_';
            dump_entries.emplace_back(std::move(name), executor.trace_value_ids[i]);
        }
        static std::atomic<std::uint32_t> dump_run{0};
        dump.entries = &dump_entries;
        dump.rank = executor.tp_rank;
        dump.run = dump_run.fetch_add(1);
        dump.dir = nullptr;
        dump_sink.on_value = [&dump](std::uint32_t value_id, const void* device_ptr,
                                     std::uint32_t row_stride, std::uint32_t feature_count,
                                     ::shelf::runtime::ValueDType dtype, std::uint32_t rows,
                                     hipStream_t value_stream) {
            dump.on_value(value_id, device_ptr, row_stride, feature_count, dtype, rows,
                          value_stream);
        };
        ctx.value_trace = &dump_sink;
    }
    Status run = Status::make_ok();
    if (executor_tp_enabled(executor)) {
        if (executor.tp_barrier == nullptr) {
            return Status::invalid_state(
                "tp execution is active without a barrier hook", __FILE__, __LINE__);
        }
        if (use_direct && executor.config.direct_forward.run_tp != nullptr) {
            const bool tp_graph_role =
                ctx.prefix_capture_count == 0u &&
                (ctx.role == ::shelf::runtime::ExecutionRole::Decode ||
                 (ctx.role == ::shelf::runtime::ExecutionRole::Verify &&
                  ctx.actual_rows != 0u && ctx.actual_rows <= tp_segment_graph_verify_max_rows()));
            const bool tp_graph_ready =
                tp_segment_graph_enabled() && !executor.graph_failed && tp_graph_role &&
                ctx.value_trace == nullptr &&
                program_index < executor.tp_segment_graphs.size();
            if (tp_graph_ready) {
                ctx.tp_segment_graphs = &executor.tp_segment_graphs[program_index];
                ctx.tp_graph_policy = ctx.tp_graph_replay_only
                                          ? ::shelf::execution::TpGraphPolicy::ReplayOnly
                                          : ::shelf::execution::TpGraphPolicy::CaptureAndReplay;
            } else {
                ctx.tp_graph_policy = ::shelf::execution::TpGraphPolicy::Disabled;
            }
            if (!ctx.capturing_graph) model_started = true;
            size_t tp_tail_begin = 0u;
            bool tp_mega_ran = false;
            if (!layer_output_dump_enabled() &&
                executor.config.custom_decode.tp_whole_program_dispatch != nullptr &&
                ((ctx.tp_size == 2u &&
                  (ctx.tp_fg_my_inbox != nullptr || ctx.tp_fg4_seq != nullptr)) ||
                 (ctx.tp_size == 4u && ctx.tp_fg4_seq != nullptr))) {
                static const ::shelf::runtime::Program kEmptyProgram{};
                const ::shelf::runtime::Program& prog_ref =
                    program != nullptr ? *program : kEmptyProgram;
                auto result = executor.config.custom_decode.tp_whole_program_dispatch(
                    prog_ref, ctx, stream, &tp_tail_begin, executor.tp_barrier);
                if (!result.ok()) {
                    ctx.tp_segment_graphs = nullptr;
                    return result.status();
                }
                tp_mega_ran = result.value();
            }
            if (!tp_mega_ran) {
                run = executor.config.direct_forward.run_tp(
                    executor.config.direct_forward.state.get(), ctx, stream,
                    executor.tp_barrier, executor.tp_rank);
            } else if (tp_tail_begin != SIZE_MAX && program != nullptr &&
                       tp_tail_begin < dispatch_count) {
                run = execution::execute_program_tp_ranges(
                    *program, ctx, stream, executor.tp_schedules[program_index],
                    executor.tp_barrier, executor.tp_rank, tp_tail_begin);
            }
            ctx.tp_segment_graphs = nullptr;
        } else {
            if (program == nullptr || program_index >= executor.tp_schedules.size() ||
                !executor.tp_schedules[program_index].active()) {
                return Status::invalid_state(
                    "tp execution schedule is active but cannot be launched",
                    __FILE__, __LINE__);
            }
            const bool tp_graph_role =
                ctx.prefix_capture_count == 0u &&
                (ctx.role == ::shelf::runtime::ExecutionRole::Decode ||
                 (ctx.role == ::shelf::runtime::ExecutionRole::Verify &&
                  ctx.actual_rows != 0u && ctx.actual_rows <= tp_segment_graph_verify_max_rows()));
            const bool tp_graph_ready =
                tp_segment_graph_enabled() && !executor.graph_failed && tp_graph_role &&
                ctx.value_trace == nullptr &&
                program_index < executor.tp_segment_graphs.size();
            if (tp_graph_ready) {
                ctx.tp_segment_graphs = &executor.tp_segment_graphs[program_index];
                ctx.tp_graph_policy = ctx.tp_graph_replay_only
                                          ? ::shelf::execution::TpGraphPolicy::ReplayOnly
                                          : ::shelf::execution::TpGraphPolicy::CaptureAndReplay;
            } else {
                ctx.tp_graph_policy = ::shelf::execution::TpGraphPolicy::Disabled;
            }
            if (!ctx.capturing_graph) model_started = true;
            size_t tp_tail_begin = 0u;
            bool tp_mega_ran = false;
            if (!layer_output_dump_enabled() &&
                executor.config.custom_decode.tp_whole_program_dispatch != nullptr &&
                ((ctx.tp_size == 2u &&
                  (ctx.tp_fg_my_inbox != nullptr || ctx.tp_fg4_seq != nullptr)) ||
                 (ctx.tp_size == 4u && ctx.tp_fg4_seq != nullptr))) {
                auto result = executor.config.custom_decode.tp_whole_program_dispatch(
                    *program, ctx, stream, &tp_tail_begin, executor.tp_barrier);
                if (!result.ok()) {
                    ctx.tp_segment_graphs = nullptr;
                    return result.status();
                }
                tp_mega_ran = result.value();
            }
            if (!tp_mega_ran || tp_tail_begin < dispatch_count) {
                run = execution::execute_program_tp_ranges(
                    *program, ctx, stream, executor.tp_schedules[program_index],
                    executor.tp_barrier, executor.tp_rank,
                    tp_mega_ran ? tp_tail_begin : 0u);
            }
            ctx.tp_segment_graphs = nullptr;
        }
    } else {
        if (!ctx.capturing_graph) model_started = true;
        bool launched = false;
        if (!dump_layers && executor.config.custom_decode.whole_program_dispatch != nullptr) {
            static const ::shelf::runtime::Program kEmptyProgram{};
            const ::shelf::runtime::Program& prog_ref =
                program != nullptr ? *program : kEmptyProgram;
            auto result = executor.config.custom_decode.whole_program_dispatch(
                prog_ref, ctx, stream);
            if (!result.ok()) return result.status();
            launched = result.value();
        }
        if (!launched && ctx.mcu_mtp_tail == nullptr) {
            if (use_direct && executor.config.direct_forward.run != nullptr) {
                run = executor.config.direct_forward.run(
                    executor.config.direct_forward.state.get(), ctx, stream);
            } else if (program != nullptr) {
                run = execution::execute_program_range(*program, ctx, stream, 0u, dispatch_count);
            } else {
                run = Status::invalid_state("no direct forward hook or program bound",
                                            __FILE__, __LINE__);
            }
        }
    }
    if (dump_layers) ctx.value_trace = nullptr;
    return run;
}

template <typename T>
Status allocate_contiguous_tensor(
    gpu::GpuArena& arena,
    const std::vector<std::size_t>& shape,
    gpu::Tensor& out)
{
    if (shape.empty()) {
        return Status::invalid_argument("tensor shape must be non-empty", __FILE__, __LINE__);
    }
    std::size_t count = 1;
    for (std::size_t d : shape) {
        if (std::numeric_limits<std::size_t>::max() / count < d) {
            return Status::invalid_argument("tensor element count overflow", __FILE__, __LINE__);
        }
        count *= d;
    }
    if (std::numeric_limits<std::size_t>::max() / count < sizeof(T)) {
        return Status::invalid_argument("tensor byte count overflow", __FILE__, __LINE__);
    }
    auto view = arena.allocate_aligned(count * sizeof(T), 128);
    if (!view.ok()) return view.status();
    auto backing = view.release();
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    auto result = gpu::Tensor::create<T>(backing, shape, strides);
    if (!result.ok()) return result.status();
    out = result.release();
    return Status::make_ok();
}

}

static int row_bucket_index(::shelf::runtime::RowBucket bucket) {
    switch (bucket) {
        case ::shelf::runtime::RowBucket::R16: return 0;
        case ::shelf::runtime::RowBucket::R32: return 1;
        case ::shelf::runtime::RowBucket::R64: return 2;
        case ::shelf::runtime::RowBucket::R128: return 3;
        case ::shelf::runtime::RowBucket::R256: return 4;
        case ::shelf::runtime::RowBucket::R512: return 5;
        case ::shelf::runtime::RowBucket::R1024: return 6;
        case ::shelf::runtime::RowBucket::R2048: return 7;
        case ::shelf::runtime::RowBucket::R4096: return 8;
        case ::shelf::runtime::RowBucket::R8192: return 9;
    }
    return -1;
}

#ifdef SHELF_HIP_GRAPH
static int graph_slot_index(::shelf::runtime::RowBucket bucket) {
    return row_bucket_index(bucket);
}

static constexpr bool graph_debug_enabled() { return false; }

static bool graph_debug_first(uint32_t bucket_index) {
    static std::array<uint8_t, ::shelf::runtime::ProgramSet::kRowBucketCount> seen{};
    if (!graph_debug_enabled() || bucket_index >= seen.size())
        return false;
    if (seen[bucket_index] != 0)
        return false;
    seen[bucket_index] = 1;
    return true;
}

static bool program_pool_warm(
    const Executor& executor,
    const ::shelf::runtime::Program* program,
    uint32_t bidx) {
    if (program == nullptr ||
        (executor.config.direct_forward.active() && !force_legacy_graph_enabled())) {
        return true;
    }
    if (executor.staging_pool.device == nullptr || executor.staging_pool.max_bindings == 0)
        return false;
    if (bidx >= executor.staging_pool.bucket_ran.size() ||
        executor.staging_pool.bucket_ran[bidx] == 0)
        return false;
    for (uint32_t i = 0; i < static_cast<uint32_t>(program->dispatches.size()); ++i) {
        const uint64_t slot = executor.staging_pool.slot(bidx, i);
        if (slot >= executor.staging_pool.bytes.size())
            return false;
        if (executor.staging_pool.bytes[slot] == 0)
            continue;
        if (slot >= executor.staging_pool.run_seen.size() ||
            executor.staging_pool.run_seen[slot] == 0)
            continue;
        if (executor.staging_pool.uploaded[slot] == 0)
            return false;
    }
    return true;
}

static bool attention_plan_key_for(
    Executor& executor,
    const ::shelf::runtime::Program* program,
    uint32_t actual_rows,
    uint32_t num_requests,
    uint32_t max_visible_tokens,
    bool use_prefill, uint32_t num_verify_requests,
    bool mask_all_ones,
    uint32_t& out_key) {
    if (program == nullptr) {
        if (executor.config.direct_forward.attention_plan_sig == nullptr) {
            out_key = 0u;
            return true;
        }
        execution::HostExecutionContext ctx{};
        ctx.model_state = executor.host_model_state;
        ctx.state_views = executor.host_model_state.state_table;
        ctx.workspace = executor.execution_workspace.data<uint8_t>();
        ctx.row_sequence_slots = executor.batch_context_storage.row_sequence_slots.data<uint32_t>();
        ctx.row_positions = executor.batch_context_storage.row_positions.data<uint32_t>();
        ctx.decode_attn_partials = executor.execution_workspace.data<uint8_t>();
        ctx.decode_attn_partial_bytes = static_cast<uint32_t>(execution::kDecodeAttnPartialBytes);
        ctx.actual_rows = actual_rows;
        ctx.num_requests = num_requests;
        ctx.num_verify_requests = num_verify_requests;
        ctx.spec.max_visible_tokens = max_visible_tokens;
        ctx.block_mask_all_ones = mask_all_ones;
        ctx.batch_context = executor.batch_context;
        ctx.cvec = executor.cvec_device.view();
        return executor.config.direct_forward.attention_plan_sig(
            executor.config.direct_forward.state.get(), ctx, use_prefill, out_key);
    }
    constexpr size_t kMaxDistinctWindows = 8u;
    size_t attention_indices[kMaxDistinctWindows]{};
    uint32_t seen_windows[kMaxDistinctWindows]{};
    size_t seen_count = 0u;
    for (size_t i = 0; i < program->dispatches.size(); ++i) {
        if (program->dispatches[i].kernel_id == ::shelf::runtime::KernelId::PAGED_ATTENTION) {
            const uint32_t win = program->dispatches[i].flags;
            bool found = false;
            for (size_t w = 0u; w < seen_count; ++w) {
                if (seen_windows[w] == win) {
                    found = true;
                    break;
                }
            }
            if (!found) {
                if (seen_count >= kMaxDistinctWindows) return false;
                seen_windows[seen_count] = win;
                attention_indices[seen_count] = i;
                ++seen_count;
            }
        }
    }
    if (seen_count == 0u) {
        out_key = 0u;
        return true;
    }
    if (program->external_input_count > kHostExternalCapacity ||
        program->external_output_count > kHostExternalCapacity)
        return false;
    const void* inputs[kHostExternalCapacity] = {};
    void* outputs[kHostExternalCapacity] = {};
    auto* token_ids = executor.batch_context_storage.token_ids.data<int32_t>();
    for (uint32_t i = 0; i < program->external_input_count; ++i) {
        if (i == 0u) {
            inputs[i] = static_cast<const void*>(token_ids);
        } else if (i == 1u) {
            const void* hidden_in = executor.input_hidden.data<void>();
            if (hidden_in == nullptr) return false;
            inputs[i] = hidden_in;
        } else if (i == 2u) {
            const void* mask_in = executor.input_mask.data<void>();
            if (mask_in == nullptr) return false;
            inputs[i] = mask_in;
        } else {
            return false;
        }
    }
    for (uint32_t i = 0; i < program->external_output_count; ++i) {
        if (i == 0u) {
            outputs[i] = executor.output_hidden.data<void>();
        } else if (i == 1u) {
            outputs[i] = executor.logits.data<void>();
        } else if (i == 2u) {
            outputs[i] = executor.sampled_tokens.data<void>();
        } else if (i == 3u) {
            outputs[i] = executor.token_hidden.data<void>();
        } else if (executor.config.emit_normed_token_hidden &&
                   i == 4u + executor.config.target_hidden_tap_count) {
            outputs[i] = executor.normed_token_hidden.data<void>();
            if (outputs[i] == nullptr) return false;
        } else {
            const uint32_t tap = i - 4u;
            if (tap >= executor.config.target_hidden_tap_count) return false;
            outputs[i] = executor.dflash_target_hidden[tap].data<void>();
        }
    }
    execution::HostExecutionContext ctx{};
    ctx.model_state = executor.host_model_state;
    ctx.state_views = executor.host_model_state.state_table;
    ctx.workspace = executor.execution_workspace.data<uint8_t>();
    ctx.external_inputs = inputs;
    ctx.external_input_count = program->external_input_count;
    ctx.external_outputs = outputs;
    ctx.external_output_count = program->external_output_count;
    ctx.row_sequence_slots = executor.batch_context_storage.row_sequence_slots.data<uint32_t>();
    ctx.row_positions = executor.batch_context_storage.row_positions.data<uint32_t>();
    ctx.decode_attn_partials = executor.execution_workspace.data<uint8_t>();
    ctx.decode_attn_partial_bytes = static_cast<uint32_t>(execution::kDecodeAttnPartialBytes);
    ctx.actual_rows = actual_rows;
    ctx.num_requests = num_requests;
    ctx.num_verify_requests = num_verify_requests;
    ctx.spec.max_visible_tokens = max_visible_tokens;
    ctx.block_mask_all_ones = mask_all_ones;
    ctx.batch_context = executor.batch_context;
    ctx.cvec = executor.cvec_device.view();
    uint32_t key = 0u;
    for (size_t k = 0; k < seen_count; ++k) {
        auto sig = execution::paged_attention_plan_signature(
            *program, attention_indices[k], ctx, use_prefill);
        if (!sig.ok()) return false;
        key = k == 0u ? sig.value() : (key ^ (sig.value() * 2654435761u + static_cast<uint32_t>(k)));
    }
    out_key = key;
    return true;
}
#endif

Status allocate_external_input_staging(Executor& executor) {
    const std::size_t bytes = static_cast<std::size_t>(executor.input_hidden.dim(0)) *
                              executor.input_hidden.dim(1) * sizeof(bf16_t);
    void* host = nullptr;
    const hipError_t err = hipHostMalloc(&host, bytes, hipHostMallocDefault);
    if (err != hipSuccess) {
        return Status::hip_error("hipHostMalloc external input staging", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    executor.external_input_staging = host;
    executor.external_input_staging_bytes = bytes;
    return Status::make_ok();
}

Result<PendingBatch> submit_co_batch(
    Executor& executor,
    const ScheduledBatch& batch,
    hipStream_t stream,
    const ExecuteBatchOptions& options) {

    if (executor.active_submission_id != 0u) {
        return Status::invalid_state(
            "executor already has an in-flight batch", __FILE__, __LINE__);
    }

    if (executor.cpu_moe) {
        auto st = executor.cpu_moe->status();
        if (!st.ok()) return st;
    }

    auto vst = validate_scheduled_batch(batch, executor.config.max_batch_rows, executor.config.max_scheduled_requests);
    if (!vst.ok()) return vst;

    if (executor.external_input_preparer && executor.input_hidden.data<void>() != nullptr &&
        executor.external_input_staging == nullptr && options.prepared_external_input != nullptr &&
        options.prepared_external_input_rows == batch.num_tokens) {
        auto st = allocate_external_input_staging(executor);
        if (!st.ok()) return st;
    }

    uint32_t min_visible_tokens = UINT32_MAX;
    uint32_t max_visible_tokens = 0u;
    for (const ScheduledRequest& req : batch.requests) {
        min_visible_tokens = std::min(min_visible_tokens, req.prefix_tokens + 1u);
        max_visible_tokens = std::max(max_visible_tokens, req.prefix_tokens + req.num_tokens);
    }
    if (executor.uses_qsa_state &&
        max_visible_tokens > executor.host_model_state.qsa.token_capacity()) {
        return Status::invalid_state("QSA key pool does not cover max visible tokens", __FILE__, __LINE__);
    }

    // Qwen4Exp model-level state starts at the first scheduled token of a sequence. A
    // continuing prefill chunk or a decode step leaves it alone.
    if (!executor.state_pools.empty()) {
        for (uint32_t i = 0; i < batch.num_requests; ++i) {
            const auto* sequence = batch.requests[i].sequence;
            if (sequence == nullptr || sequence->position != 0u) continue;
            Status rst = executor.state_pools.reset_where(
                sequence->slot, ::shelf::state::StateTrait::FixedSlotRecurrent, true, stream);
            if (!rst.ok()) return rst;
        }
    }

    const uint32_t N = batch.num_tokens;
    const uint32_t R = batch.num_requests;

    PreparedBatch prep;
    prep.num_tokens = N;
    prep.num_requests = R;

    const uint8_t sslot = options.staging_slot & (executor.config.staging_slots() - 1u);
    auto* input_ids = executor.input_ids.data<int32_t>();
    auto* staging = reinterpret_cast<::shelf::runtime::DeviceRequestDescriptor*>(
                        executor.host_request_staging) +
                    static_cast<std::size_t>(sslot) *
                        executor.config.max_scheduled_requests * 3u;
    auto* pending_commits = static_cast<PendingRequestCommit*>(executor.host_pending_staging);

    uint32_t output_count = 0;
    uint32_t sampled_count = 0;
    uint32_t stochastic_count = 0;
    uint32_t num_decode = 0;
    uint32_t num_verify = 0;
    uint32_t num_prefill = 0;
    uint32_t row_offset = 0;
    for (uint32_t i = 0; i < R; ++i) {
        const ScheduledRequest& req = batch.requests[i];
        prep.has_token_bitmask = prep.has_token_bitmask || req.token_bitmask != nullptr;
        pending_commits[i].sequence = req.sequence;
        pending_commits[i].handle = req.handle;
        pending_commits[i].committed_tokens = req.num_tokens;
        staging[i].request_handle = req.handle;
        staging[i].row_begin = row_offset;
        staging[i].row_count = req.num_tokens;
        staging[i].prefix_length = req.prefix_tokens;
        staging[i].sequence_length = req.prefix_tokens + req.num_tokens;
        staging[i].execution_class = req.execution_class;
        staging[i].compute_logits = req.compute_logits ? 1 : 0;
        staging[i].sampling = ::shelf::runtime::DeviceSamplingParams{};
        if (req.compute_logits) {
            const scheduling::SamplingRequest sampling = scheduling::make_sampling_request(
                req.sampling, req.sample, req.sampling_index);
            staging[i].sampling.token_bitmask = req.token_bitmask;
            staging[i].sampling.token_bitmask_row_stride = req.token_bitmask_row_stride;
            staging[i].sampling.mode = static_cast<uint8_t>(sampling.mode);
            staging[i].sampling.temperature = sampling.temperature;
            staging[i].sampling.top_p = sampling.top_p;
            staging[i].sampling.min_p = sampling.min_p;
            staging[i].sampling.top_k = sampling.top_k;
            staging[i].sampling.seed = sampling.seed;
            staging[i].sampling.sample_index = sampling.sample_index;
            staging[i].sampling.reserved[0] = 0u;
            staging[i].sampling.reserved[1] = sampling.langmix_guard_flags;
            uint32_t oc = req.num_output_rows ? req.num_output_rows : 1u;
            if (oc > 65535u) return Status::invalid_argument("too many output rows", __FILE__, __LINE__);
            staging[i].output_count = static_cast<uint16_t>(oc);
            staging[i].output_index = output_count;
            output_count += oc;
            if (sampling.mode != scheduling::SamplingMode::None) sampled_count += oc;
            if (sampling.mode == scheduling::SamplingMode::Stochastic) stochastic_count += oc;
        } else {
            staging[i].output_count = 0u;
            staging[i].output_index = 0xFFFFFFFFu;
        }
        if (req.execution_class == ::shelf::runtime::ExecutionClass::DECODE) ++num_decode;
        else if (req.execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY) ++num_verify;
        else if (req.execution_class == ::shelf::runtime::ExecutionClass::PREFILL) ++num_prefill;
        row_offset += req.num_tokens;
    }
    if (output_count > executor.config.max_scheduled_output_rows) {
        return Status::invalid_argument(
            "scheduled output rows exceed max_scheduled_output_rows", __FILE__, __LINE__);
    }
    if (sampled_count > output_count) {
        return Status::invalid_argument(
            "sampled output rows exceed output rows", __FILE__, __LINE__);
    }
    if (stochastic_count > sampled_count) {
        return Status::invalid_argument(
            "stochastic output rows exceed sampled output rows", __FILE__, __LINE__);
    }
    prep.num_outputs = output_count;
    prep.num_sampled_outputs = sampled_count;
    prep.num_stochastic_outputs = stochastic_count;

    prep.has_presence_penalty = batch_has_presence_penalty(batch.requests);
    PresenceRow* device_presence_rows = nullptr;
    if (prep.has_presence_penalty && options.mcu_mtp_tail == nullptr) {
        const uint32_t vocab_size =
            static_cast<uint32_t>(executor.model.geometry.vocab_size);
        const uint32_t vocab_words =
            ::shelf::runtime::presence_bitset_words(vocab_size);
        const uint32_t max_slots = executor.sequence_pool != nullptr
            ? executor.sequence_pool->max_sequences()
            : executor.config.max_scheduled_requests;
        if (vocab_words == 0u || max_slots == 0u) {
            return Status::invalid_state("presence penalty requires non-zero vocab and slots",
                                         __FILE__, __LINE__);
        }
        const std::size_t bitset_bytes = static_cast<std::size_t>(max_slots) * vocab_words * sizeof(uint32_t);
        const std::size_t row_offset_bytes = (bitset_bytes + alignof(PresenceRow) - 1u) &
            ~(alignof(PresenceRow) - 1u);
        if (executor.presence_bitsets == nullptr ||
            executor.presence_bitset_slots != max_slots ||
            executor.presence_bitset_words != vocab_words) {
            if (executor.presence_bitsets != nullptr) {
                const hipError_t ferr = hipFree(executor.presence_bitsets);
                executor.presence_bitsets = nullptr;
                executor.presence_bitset_slots = 0u;
                executor.presence_bitset_words = 0u;
                executor.presence_slot_states.clear();
                if (ferr != hipSuccess) {
                    return Status::hip_error("hipFree presence_bitsets",
                                             hipGetErrorString(ferr), __FILE__, __LINE__);
                }
            }
            const std::size_t bytes = row_offset_bytes +
                executor.config.max_scheduled_output_rows * sizeof(PresenceRow);
            const hipError_t merr = hipMalloc(&executor.presence_bitsets, bytes);
            if (merr != hipSuccess) {
                return Status::hip_error("hipMalloc presence_bitsets",
                                         hipGetErrorString(merr), __FILE__, __LINE__);
            }
            const hipError_t zerr = hipMemsetAsync(executor.presence_bitsets, 0, bitset_bytes, stream);
            if (zerr != hipSuccess) {
                return Status::hip_error("hipMemsetAsync presence_bitsets",
                                         hipGetErrorString(zerr), __FILE__, __LINE__);
            }
            executor.presence_bitset_slots = max_slots;
            executor.presence_bitset_words = vocab_words;
            executor.presence_slot_states.assign(max_slots, PresenceSlotSyncState{});
        }
        PresenceSyncPlan presence_plan;
        const Status pst = plan_presence_sync(
            batch.requests, vocab_size, executor.presence_bitset_slots,
            executor.presence_slot_states, presence_plan);
        if (!pst.ok()) {
            return pst;
        }
        for (const uint32_t slot : presence_plan.clear_slots) {
            const hipError_t cerr = hipMemsetAsync(
                executor.presence_bitsets + static_cast<std::size_t>(slot) * vocab_words,
                0, static_cast<std::size_t>(vocab_words) * sizeof(uint32_t), stream);
            if (cerr != hipSuccess) {
                invalidate_presence_sync_states(presence_plan, executor.presence_slot_states);
                return Status::hip_error("hipMemsetAsync presence slot",
                                         hipGetErrorString(cerr), __FILE__, __LINE__);
            }
        }
        if (!presence_plan.updates.empty()) {
            const uint32_t needed = static_cast<uint32_t>(presence_plan.updates.size());
            if (needed > executor.presence_update_capacity ||
                executor.presence_update_device == nullptr) {
                uint32_t new_cap = executor.presence_update_capacity == 0u
                    ? 256u
                    : executor.presence_update_capacity;
                while (new_cap < needed) {
                    if (new_cap > (UINT32_MAX / 2u)) {
                        new_cap = needed;
                        break;
                    }
                    new_cap *= 2u;
                }
                if (executor.presence_update_device != nullptr) {
                    const hipError_t ferr = hipFree(executor.presence_update_device);
                    executor.presence_update_device = nullptr;
                    executor.presence_update_capacity = 0u;
                    if (ferr != hipSuccess) {
                        invalidate_presence_sync_states(presence_plan, executor.presence_slot_states);
                        return Status::hip_error("hipFree presence_update_device",
                                                 hipGetErrorString(ferr), __FILE__, __LINE__);
                    }
                }
                const hipError_t merr = hipMalloc(
                    &executor.presence_update_device,
                    static_cast<std::size_t>(new_cap) * sizeof(PresenceTokenUpdate));
                if (merr != hipSuccess) {
                    invalidate_presence_sync_states(presence_plan, executor.presence_slot_states);
                    return Status::hip_error("hipMalloc presence_update_device",
                                             hipGetErrorString(merr), __FILE__, __LINE__);
                }
                executor.presence_update_capacity = new_cap;
            }
            const hipError_t uerr = hipMemcpyWithStream(
                executor.presence_update_device,
                presence_plan.updates.data(),
                presence_plan.updates.size() * sizeof(PresenceTokenUpdate),
                hipMemcpyHostToDevice,
                stream);
            if (uerr != hipSuccess) {
                invalidate_presence_sync_states(presence_plan, executor.presence_slot_states);
                return Status::hip_error("hipMemcpyWithStream presence_update_device",
                                         hipGetErrorString(uerr), __FILE__, __LINE__);
            }
            const hipError_t kerr = ::shelf::kernel::launch_mark_presence_tokens(
                executor.presence_bitsets,
                executor.presence_update_device,
                needed,
                vocab_words,
                vocab_size,
                stream);
            if (kerr != hipSuccess) {
                invalidate_presence_sync_states(presence_plan, executor.presence_slot_states);
                return Status::hip_error("launch_mark_presence_tokens",
                                         hipGetErrorString(kerr), __FILE__, __LINE__);
            }
        }
        commit_presence_sync_states(presence_plan, executor.presence_slot_states);
        std::vector<PresenceRow> rows(output_count);
        for (uint32_t i = 0u; i < R; ++i) {
            const auto& req = staging[i];
            const float penalty = batch.requests[i].sampling.presence_penalty;
            if (req.sampling.mode == 0u || penalty == 0.0f) continue;
            const auto* bits = executor.presence_bitsets +
                static_cast<std::size_t>(req.request_handle.slot) * vocab_words;
            for (uint32_t j = 0; j < req.output_count; ++j) {
                rows[req.output_index + j] = {bits, penalty, req.row_begin,
                    req.execution_class == ExecutionClass::SPEC_VERIFY
                        ? req.row_count - req.output_count + j : 0u};
            }
        }
        device_presence_rows = reinterpret_cast<PresenceRow*>(
            reinterpret_cast<char*>(executor.presence_bitsets) + row_offset_bytes);
        const auto err = hipMemcpyWithStream(device_presence_rows, rows.data(),
            rows.size() * sizeof(PresenceRow), hipMemcpyHostToDevice, stream);
        if (err != hipSuccess)
            return Status::hip_error("copy presence rows", hipGetErrorString(err), __FILE__, __LINE__);
    }

    bool stochastic_topk_eligible = false;
    uint32_t stochastic_top_k = 0u;
    const bool topk_workspace_ready =
        executor.stochastic_topk_ids.data<int32_t>() != nullptr &&
        executor.stochastic_topk_logits.data<float>() != nullptr &&
        executor.stochastic_topk_scratch.data<uint8_t>() != nullptr &&
        executor.stochastic_topk_scratch_bytes > 0u;
    if (stochastic_count > 0u && sampled_count == output_count &&
        stochastic_count == output_count && topk_workspace_ready) {
        bool ok = true;
        for (uint32_t i = 0u; i < R && ok; ++i) {
            if (staging[i].output_count == 0u) continue;
            if (staging[i].sampling.mode !=
                static_cast<uint8_t>(scheduling::SamplingMode::Stochastic)) {
                ok = false;
                break;
            }
            const uint32_t k = staging[i].sampling.top_k;
            if (k == 0u || k > shelf::kernel::kSamplingMaxTopK) {
                ok = false;
                break;
            }
            if (stochastic_top_k == 0u)
                stochastic_top_k = k;
            else if (stochastic_top_k != k) {
                ok = false;
                break;
            }
        }
        stochastic_topk_eligible = ok && stochastic_top_k > 0u;
    }
    if (stochastic_topk_eligible) {
        for (uint32_t i = 0u; i < R; ++i) {
            if (staging[i].output_count == 0u) continue;
            staging[i].sampling.reserved[0] |= shelf::kernel::kSamplingTopKPathFlag;
        }
    }
    if (stochastic_count > 0u && options.mcu_mtp_tail == nullptr &&
        options.mcu_batch_burst == nullptr) {
        const SpecCouplingPolicy coupling_policy = resolve_spec_coupling_policy();
        const uint32_t vocab_size =
            static_cast<uint32_t>(executor.model.geometry.vocab_size);
        const bool batch_partitioned_topk =
            stochastic_topk_eligible &&
            spec_topk_partitioned_eligible(stochastic_top_k) &&
            ::shelf::kernel::stochastic_partitioned_topk_partitions(
                vocab_size, output_count, stochastic_top_k,
                executor.stochastic_topk_scratch_bytes) > 0u;
        for (uint32_t i = 0u; i < R; ++i) {
            if (staging[i].output_count == 0u) continue;
            staging[i].sampling.reserved[0] |= spec_coupling_pre_filter_flag_for_row(
                batch.requests[i].mtp_coupled ? SpecCouplingBackend::Mtp
                                              : SpecCouplingBackend::None,
                staging[i].sampling.mode,
                staging[i].sampling.temperature,
                staging[i].sampling.top_k,
                coupling_policy,
                batch_partitioned_topk);
        }
    }
    prep.stochastic_topk_eligible = stochastic_topk_eligible;
    prep.stochastic_top_k = stochastic_top_k;
    auto upload = [&](void* dst, const void* src, std::size_t bytes) -> Status {
        hipError_t err = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream);
        if (err != hipSuccess) {
            return Status::hip_error("execute_batch hipMemcpyAsync",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    };
    const bool token_ids_on_device =
        batch.token_ids_location == TokenIdsLocation::Device;
    auto upload_tokens = [&](void* dst, const void* src) -> Status {
        const hipMemcpyKind kind =
            token_ids_on_device ? hipMemcpyDeviceToDevice : hipMemcpyHostToDevice;
        hipError_t err = hipMemcpyAsync(dst, src, N * sizeof(int32_t), kind, stream);
        if (err != hipSuccess) {
            return Status::hip_error("execute_batch token upload",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    };
    ReservationEntry* reservations = static_cast<ReservationEntry*>(__builtin_alloca(sizeof(ReservationEntry) * R));
    uint32_t reservation_count = 0;
    auto rollback_reservations_array = [&](uint32_t count, hipStream_t s) -> Status {
        for (uint32_t r = 0; r < count; ++r) {
            if (!reservations[r].seq) continue;
            if (!::shelf::runtime::request_handle_equal(
                    reservations[r].seq->request_handle(), reservations[r].handle)) {
                return Status::invalid_state(
                    "stale request handle during reservation rollback", __FILE__, __LINE__);
            }
            auto st2 = rollback_sequence_append(*reservations[r].seq, reservations[r].old_block_size, s);
            if (!st2.ok()) return st2;
        }
        return Status::make_ok();
    };
    auto rollback_with_original_array = [&](uint32_t count, hipStream_t s, const Status& orig) -> Status {
        auto st2 = rollback_reservations_array(count, s);
        if (!st2.ok()) {
            return Status::invalid_state(
                (std::string("reservation rollback failed after '") + orig.message() +
                 "': " + st2.message()).c_str(),
                __FILE__, __LINE__);
        }
        return orig;
    };
    for (uint32_t i = 0; i < R; ++i) {
        reservations[reservation_count].seq = batch.requests[i].sequence;
        reservations[reservation_count].handle = batch.requests[i].handle;
        reservations[reservation_count].old_block_size = static_cast<uint32_t>(batch.requests[i].sequence->block_table.size());
        auto reserve_st = reserve_sequence_append(*reservations[reservation_count].seq, batch.requests[i].num_tokens, stream);
        if (!reserve_st.ok()) {
            return rollback_with_original_array(reservation_count, stream, reserve_st);
        }
        ++reservation_count;
    }
    auto* bctx_token_ids = executor.batch_context_storage.token_ids.data<int32_t>();
    auto* bctx_requests = executor.batch_context_storage.requests.data<::shelf::runtime::DeviceRequestDescriptor>();
    ::shelf::runtime::DeviceBatchContext host_ctx{};
    host_ctx.actual_rows = N;
    host_ctx.num_requests = R;
    host_ctx.num_outputs = output_count;
    host_ctx.num_decode_requests = num_decode;
    host_ctx.num_verify_requests = num_verify;
    host_ctx.num_prefill_requests = num_prefill;
    host_ctx.token_ids = bctx_token_ids;
    host_ctx.requests = bctx_requests;
    host_ctx.row_sequence_slots = executor.batch_context_storage.row_sequence_slots.data<uint32_t>();
    host_ctx.row_positions = executor.batch_context_storage.row_positions.data<uint32_t>();
    host_ctx.output_rows = executor.batch_context_storage.output_rows.data<uint32_t>();
    host_ctx.output_sampling_params =
        executor.batch_context_storage.output_sampling_params
            .data<::shelf::runtime::DeviceSamplingParams>();
    host_ctx.rope_inv_freq = executor.rope_inv_freq.data<double>();
    host_ctx.rope_table_stride = executor.rope_table_stride;
    host_ctx.rope_table_count = executor.rope_table_count;
    host_ctx.device_ptr = executor.batch_context;

    const uint32_t capture_count = options.prefix_capture.request_count;
    if (capture_count > 0u && options.prefix_capture.requests == nullptr) {
        return rollback_with_original_array(
            reservation_count, stream,
            Status::invalid_argument("prefix capture requests missing", __FILE__, __LINE__));
    }
    if (capture_count > R) {
        return rollback_with_original_array(
            reservation_count, stream,
            Status::invalid_argument("prefix capture request count out of range", __FILE__, __LINE__));
    }
    ::shelf::runtime::DeviceRequestDescriptor* staging_p1 =
        staging + executor.config.max_scheduled_requests;
    ::shelf::runtime::DeviceRequestDescriptor* staging_p2 =
        staging + 2u * executor.config.max_scheduled_requests;
    std::vector<::shelf::execution::PrefixBoundaryCaptureTarget> capture_targets;
    uint32_t capture_phase2_verify_count = 0u;
    ::shelf::runtime::DeviceBatchContext phase1_ctx = host_ctx;
    ::shelf::runtime::DeviceBatchContext phase2_ctx = host_ctx;
    if (capture_count > 0u) {
        std::memcpy(staging_p1, staging,
                    static_cast<std::size_t>(R) * sizeof(::shelf::runtime::DeviceRequestDescriptor));
        capture_targets.resize(capture_count);
        for (uint32_t k = 0u; k < capture_count; ++k) {
            const PrefixBoundaryCaptureRequest& cap = options.prefix_capture.requests[k];
            if (cap.request_index >= R) {
                return rollback_with_original_array(
                    reservation_count, stream,
                    Status::invalid_argument("prefix capture request index out of range",
                                             __FILE__, __LINE__));
            }
            const auto& orig = staging[cap.request_index];
            if (staging_p1[cap.request_index].row_count != orig.row_count) {
                return rollback_with_original_array(
                    reservation_count, stream,
                    Status::invalid_argument("duplicate prefix capture request index",
                                             __FILE__, __LINE__));
            }
            if (cap.capture_rows == 0u || cap.capture_rows >= orig.row_count) {
                return rollback_with_original_array(
                    reservation_count, stream,
                    Status::invalid_argument("prefix capture rows must split the request",
                                             __FILE__, __LINE__));
            }
            if (options.prefix_capture.gdn_pool != nullptr &&
                cap.destination_slot >= options.prefix_capture.gdn_pool->max_sequences()) {
                return rollback_with_original_array(
                    reservation_count, stream,
                    Status::out_of_range("prefix capture gdn slot out of range",
                                         __FILE__, __LINE__));
            }
            if (options.prefix_capture.qsa_pool != nullptr &&
                cap.destination_slot >= options.prefix_capture.qsa_pool->max_sequences()) {
                return rollback_with_original_array(
                    reservation_count, stream,
                    Status::out_of_range("prefix capture qsa slot out of range",
                                         __FILE__, __LINE__));
            }
            if (options.prefix_capture.ple_pool != nullptr &&
                cap.destination_slot >= options.prefix_capture.ple_pool->max_sequences()) {
                return rollback_with_original_array(
                    reservation_count, stream,
                    Status::out_of_range("prefix capture ple slot out of range",
                                         __FILE__, __LINE__));
            }
            staging_p1[cap.request_index].row_count = cap.capture_rows;
            staging_p1[cap.request_index].sequence_length =
                staging_p1[cap.request_index].prefix_length + cap.capture_rows;
            ::shelf::runtime::DeviceRequestDescriptor d2 = orig;
            d2.row_begin += cap.capture_rows;
            d2.row_count -= cap.capture_rows;
            d2.prefix_length += cap.capture_rows;
            staging_p2[k] = d2;
            if (d2.execution_class == ::shelf::runtime::ExecutionClass::SPEC_VERIFY) {
                ++capture_phase2_verify_count;
            }
            capture_targets[k] = ::shelf::execution::PrefixBoundaryCaptureTarget{
                batch.requests[cap.request_index].sequence->slot,
                cap.destination_slot,
            };
        }
        phase1_ctx.requests = bctx_requests + executor.config.max_scheduled_requests;
        phase1_ctx.device_ptr = executor.batch_context + 1;
        phase2_ctx.num_requests = capture_count;
        phase2_ctx.requests = bctx_requests + 2u * executor.config.max_scheduled_requests;
        phase2_ctx.device_ptr = executor.batch_context + 2;
    }

    bool gpu_started = false;
    const ::shelf::runtime::ExecutionRole exec_role =
        (batch.speculative_verify || num_verify != 0u)
            ? ::shelf::runtime::ExecutionRole::Verify
            : (num_prefill == 0u ? ::shelf::runtime::ExecutionRole::Decode
                                 : ::shelf::runtime::ExecutionRole::Prefill);
    auto on_error = [&](const Status& s) -> Status {
        if (executor.tp_barrier) executor.tp_barrier->abort(s);
        if (gpu_started) {
            const auto sync = hipStreamSynchronize(stream);
            for (uint32_t i = 0; i < R; ++i) {
                poison_if_current(pending_commits[i].sequence, pending_commits[i].handle);
            }
            if (sync != hipSuccess)
                return Status::hip_error("eager stream drain", hipGetErrorString(sync), __FILE__, __LINE__);
            return s;
        }
        return rollback_with_original_array(reservation_count, stream, s);
    };
    if (!executor.program_set_ready && !executor.direct_only) {
        return on_error(Status::invalid_state("program set not ready", __FILE__, __LINE__));
    }
    ::shelf::runtime::RowBucket bucket = ::shelf::runtime::RowBucket::R16;
    if (N != 0) {
        auto br = ::shelf::runtime::resolve_row_bucket(N);
        if (!br.ok()) return on_error(br.status());
        bucket = br.value();
    }
    const ::shelf::runtime::Program* program = nullptr;
    if (executor.program_set_ready) {
        program = executor.program_set.resolve(bucket);
        if (program == nullptr) {
            return on_error(Status::invalid_state("program set not resolved", __FILE__, __LINE__));
        }
    }
    uint32_t* status_ptr = executor.execution_status.data<uint32_t>();
    if (status_ptr == nullptr) {
        return on_error(Status::invalid_state(
            "execution status buffer not allocated", __FILE__, __LINE__));
    }

    execution::HostExecutionContext ctx{};
    {
        const Status ctx_status = build_host_execution_context(
            executor, program, bucket, status_ptr, N, prep.num_outputs,
            prep.num_sampled_outputs, prep.num_stochastic_outputs, R, staging,
            num_decode, num_verify, num_prefill,
            min_visible_tokens, max_visible_tokens, exec_role, options,
            prep.stochastic_topk_eligible, prep.stochastic_top_k, ctx);
        if (!ctx_status.ok()) return on_error(ctx_status);
    }
    bool any_mrope_delta = false;
    bool any_multimodal = false;
    if (executor.config.allocate_rope_positions) {
        for (uint32_t i = 0u; i < R; ++i) {
            const auto& sequence = *batch.requests[i].sequence;
            any_mrope_delta |= sequence.mrope_delta != 0;
            any_multimodal |= sequence.has_multimodal;
        }
    }
    if (any_mrope_delta && ctx.rope_positions == nullptr && ctx.mrope_pos_3d == nullptr && N > 0u) {
        std::vector<uint32_t> host_rope_pos(N, 0u);
        for (uint32_t i = 0u; i < R; ++i) {
            const auto& req = batch.requests[i];
            const int64_t delta = req.sequence != nullptr
                ? static_cast<int64_t>(req.sequence->mrope_delta)
                : 0;
            for (uint32_t t = 0u; t < req.num_tokens; ++t) {
                const uint32_t row = req.token_begin + t;
                if (row >= N) continue;
                const int64_t shifted = static_cast<int64_t>(req.prefix_tokens) +
                                        static_cast<int64_t>(t) + delta;
                host_rope_pos[row] = shifted > 0 ? static_cast<uint32_t>(shifted) : 0u;
            }
        }
        uint32_t* dev_rope_pos = executor.batch_context_storage.rope_positions.data<uint32_t>();
        if (dev_rope_pos == nullptr) {
            return on_error(Status::invalid_state(
                "batch_context rope_positions buffer not allocated", __FILE__, __LINE__));
        }
        const hipError_t rerr = hipMemcpy(
            dev_rope_pos, host_rope_pos.data(),
            static_cast<std::size_t>(N) * sizeof(uint32_t),
            hipMemcpyHostToDevice);
        if (rerr != hipSuccess) {
            return on_error(Status::hip_error(
                "mrope_delta rope_positions upload", hipGetErrorString(rerr), __FILE__, __LINE__));
        }
        ctx.rope_positions = dev_rope_pos;
        host_ctx.rope_positions = dev_rope_pos;
        phase1_ctx.rope_positions = dev_rope_pos;
        phase2_ctx.rope_positions = dev_rope_pos;
    }
    const uint32_t dispatch_count =
        program != nullptr ? static_cast<uint32_t>(program->dispatches.size()) : 0u;

    if (executor.execution_status.dim(0) > 1u) {
        ctx.hc_work = reinterpret_cast<::shelf::kernel::HyperReadWorkState*>(status_ptr + 1);
        ctx.hc_stream = stream;
    }
    const auto& hooks = executor.config.custom_decode;
    if (options.mcu_mtp_tail == nullptr) {
        const Status released_mtp = executor.release_resident_mcu_mtp();
        if (!released_mtp.ok()) return on_error(released_mtp);
    }
    ctx.scheduled_requests = hooks.release_resident ? batch.requests.data() : nullptr;
    const bool resident_decode = hooks.resident_eligible && hooks.resident_eligible(ctx) &&
                                 (!executor_tp_enabled(executor) || ctx.tp_size == 2u) &&
                                 options.mcu_mtp_tail == nullptr &&
                                 !batch.speculative_verify && capture_count == 0u &&
                                 !any_multimodal &&
                                 ctx.mm_embed_count == 0u && ctx.mrope_pos_3d == nullptr &&
                                 ctx.rope_positions == nullptr;
    if (!resident_decode) {
        ctx.scheduled_requests = nullptr;
        const Status released = executor.release_resident_batch_decode();
        if (!released.ok()) return on_error(released);
    }
    ctx.sampled_ids_only = batch.sampled_ids_only;
    ctx.has_presence_penalty = prep.has_presence_penalty;
    ctx.presence_rows = device_presence_rows;
    if (prep.has_presence_penalty && options.mcu_mtp_tail == nullptr) {
        ctx.head_screen_codes = nullptr;
        ctx.head_screen_scales = nullptr;
        ctx.head_screen_source = nullptr;
        ctx.head_screen_mode = ::shelf::kernel::HeadScreenMode::Off;
        ctx.head_screen_hot = 0u;
    }
    if (capture_count > 0u) {
        ctx.prefix_capture_phase1_device_requests =
            bctx_requests + executor.config.max_scheduled_requests;
        ctx.prefix_capture_phase1_staged_requests = staging_p1;
        ctx.prefix_capture_phase1_batch_context = executor.batch_context + 1;
        ctx.prefix_capture_phase2_device_requests =
            bctx_requests + 2u * executor.config.max_scheduled_requests;
        ctx.prefix_capture_phase2_staged_requests = staging_p2;
        ctx.prefix_capture_phase2_batch_context = executor.batch_context + 2;
        ctx.prefix_capture_targets = capture_targets.data();
        ctx.prefix_capture_count = capture_count;
        ctx.prefix_capture_phase2_verify_count = capture_phase2_verify_count;
        if (options.prefix_capture.gdn_pool != nullptr) {
            ctx.prefix_capture_gdn = options.prefix_capture.gdn_pool->device_view();
        }
        if (options.prefix_capture.qsa_pool != nullptr) {
            ctx.prefix_capture_qsa = options.prefix_capture.qsa_pool->device_view();
        }
        if (options.prefix_capture.ple_pool != nullptr) {
            const auto ple_view = options.prefix_capture.ple_pool->device_view();
            ctx.prefix_capture_ple_conv = ::shelf::kernel::PleConvStateView{
                .base = ple_view.base,
                .max_sequences = ple_view.max_sequences,
                .channels = ple_view.channels,
                .slot_stride = ple_view.slot_stride,
                .layer_stride = ple_view.layer_stride,
                .history_stride = ple_view.history_stride,
            };
        }
    }
    BatchExecutionOutput output;
    output.num_outputs = prep.num_outputs;
    output.num_token_rows = N;
    if (N > 0) {
        auto token_hidden_slice = executor.token_hidden.slice(0, 0, N);
        if (!token_hidden_slice.ok()) return on_error(Status::invalid_argument("token_hidden slice", __FILE__, __LINE__));
        output.token_hidden = token_hidden_slice.release();
    }
    if (prep.num_outputs > 0) {
        auto hidden_slice = executor.output_hidden.slice(0, 0, prep.num_outputs);
        if (!hidden_slice.ok()) return on_error(Status::invalid_argument("final_hidden slice", __FILE__, __LINE__));
        if (!batch.sampled_ids_only) {
            auto logits_slice = executor.logits.slice(0, 0, prep.num_outputs);
            if (!logits_slice.ok()) return on_error(Status::invalid_argument("logits slice", __FILE__, __LINE__));
            output.logits = logits_slice.release();
        }
        auto sampled_slice = executor.sampled_tokens.slice(0, 0, prep.num_outputs);
        if (!sampled_slice.ok()) return on_error(Status::invalid_argument("sampled_tokens slice", __FILE__, __LINE__));
        output.final_hidden = hidden_slice.release();
        output.sampled_tokens = sampled_slice.release();
    }

    uint64_t submission_id = ++executor.next_submission_id;
    if (submission_id == 0u) {
        submission_id = ++executor.next_submission_id;
    }

    PendingBatch pending;
    pending.output = std::move(output);
    pending.commits = pending_commits;
    pending.commit_count = R;
    pending.submission_id = submission_id;
    pending.staging_slot = sslot;

    hipEvent_t done = nullptr;
    hipError_t ce2 = hipEventCreateWithFlags(&done, hipEventDisableTiming);
    if (ce2 != hipSuccess) {
        return on_error(Status::hip_error("hipEventCreate", hipGetErrorString(ce2), __FILE__, __LINE__));
    }

    const void* token_src = batch.token_ids;
    const void* ctx_src = &host_ctx;
    auto stage_host_inputs = [&]() {
        if (!token_ids_on_device) {
            auto* token_slot = static_cast<int32_t*>(executor.host_token_graph_staging) +
                               static_cast<std::size_t>(sslot) * executor.config.max_batch_rows;
            std::memcpy(token_slot, batch.token_ids, N * sizeof(int32_t));
            token_src = token_slot;
        }
        auto* ctx_slot = executor.host_ctx_graph_staging + sslot;
        std::memcpy(ctx_slot, &host_ctx, sizeof(host_ctx));
        ctx_src = ctx_slot;
    };
    if (executor.config.pipeline_draft_depths) stage_host_inputs();
    const uint32_t live_ext_in_count =
        std::min<uint32_t>(ctx.external_input_count, ::shelf::execution::kHostExternalValueCapacity);
    const uint32_t live_ext_out_count =
        std::min<uint32_t>(ctx.external_output_count, ::shelf::execution::kHostExternalValueCapacity);
    std::array<const void*, ::shelf::execution::kHostExternalValueCapacity> live_ext_in_ptrs{};
    for (uint32_t i = 0u; i < live_ext_in_count; ++i) {
        live_ext_in_ptrs[i] = ctx.external_input_storage[i];
    }
    std::array<const void*, ::shelf::execution::kHostExternalValueCapacity> live_ext_out_ptrs{};
    for (uint32_t i = 0u; i < live_ext_out_count; ++i) {
        live_ext_out_ptrs[i] = ctx.external_output_storage[i];
    }
    if (program != nullptr) {
        const int ext_bidx = row_bucket_index(bucket);
        if (executor.staging_pool.device != nullptr && executor.staging_pool.max_bindings > 0u &&
            ext_bidx >= 0 &&
            static_cast<size_t>(ext_bidx) < executor.staging_pool.bucket_ext_initialized.size()) {
            const size_t bi = static_cast<size_t>(ext_bidx);
            const bool changed =
                executor.staging_pool.bucket_ext_initialized[bi] != 0u &&
                (executor.staging_pool.bucket_ext_in_ptrs[bi] != live_ext_in_ptrs ||
                 executor.staging_pool.bucket_ext_out_ptrs[bi] != live_ext_out_ptrs);
            executor.staging_pool.bucket_ext_in_ptrs[bi] = live_ext_in_ptrs;
            executor.staging_pool.bucket_ext_out_ptrs[bi] = live_ext_out_ptrs;
            executor.staging_pool.bucket_ext_initialized[bi] = 1u;
            if (changed) {
                for (uint32_t d = 0u; d < static_cast<uint32_t>(program->dispatches.size()); ++d) {
                    const uint64_t slot = executor.staging_pool.slot(static_cast<uint32_t>(ext_bidx), d);
                    if (slot < executor.staging_pool.uploaded.size()) {
                        executor.staging_pool.uploaded[slot] = 0u;
                    }
                }
                if (bi < executor.staging_pool.bucket_ran.size() &&
                    executor.staging_pool.bucket_ran[bi] != 0u) {
                    const Status ref_st =
                        ::shelf::execution::refresh_staging_pool_bucket(*program, ctx, stream);
                    if (!ref_st.ok()) {
                        shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
                        return on_error(ref_st);
                    }
                }
            }
        }
    }
    const bool poison_workspace = ::shelf::execution::workspace_poison_7f_enabled();
#ifdef SHELF_HIP_GRAPH
    // Graph 用 staging は capture / replay を実際に行う時だけ通す。
    const int graph_slot_idx = graph_slot_index(bucket);
    const bool compact_history = options.gdn_spec_history.conv_history != nullptr &&
        options.gdn_compact.delta != nullptr && options.gdn_compact.k != nullptr &&
        options.gdn_compact.a != nullptr;
    const bool has_gdn_states =
        executor.gdn_state_pool != nullptr &&
        executor.gdn_state_pool->layout().num_gdn_states != 0u;
    const bool spec_verify_without_history =
        has_gdn_states &&
        exec_role == ::shelf::runtime::ExecutionRole::Verify &&
        options.gdn_spec_history.recurrent_history == nullptr && !compact_history;
    const bool dflash_target =
        executor.config.default_verify_graph_cache &&
        executor.config.target_hidden_tap_count != 0u;
    const bool use_verify_slot_cache =
        (options.mcu_mtp_tail == nullptr) && (dflash_target || options.use_verify_graph);
    const bool verify_graph_enabled = use_verify_slot_cache;
    const bool single_verify_graph =
        R == 1u && (dflash_target || N <= 64u);
    const bool multi_verify_graph =
        options.use_verify_graph && !dflash_target && R >= 1u && R <= 16u && N <= 64u;
    const bool prefill_graph =
        options.mcu_mtp_tail == nullptr &&
        options.use_verify_graph && !dflash_target &&
        exec_role == ::shelf::runtime::ExecutionRole::Prefill &&
        R >= 1u && R <= 16u && N <= 64u;
    const bool verify_graph = options.mcu_mtp_tail == nullptr && verify_graph_enabled &&
        exec_role == ::shelf::runtime::ExecutionRole::Verify &&
        (single_verify_graph || multi_verify_graph) &&
        (use_verify_slot_cache || prep.num_stochastic_outputs == 0u);
    const bool mm_batch =
        options.mm_embed_count > 0u || options.mrope_pos_3d != nullptr ||
        any_mrope_delta || any_multimodal;
    const bool tree_batch =
        mm_batch ||
        options.tree_anc_offsets != nullptr || options.tree_anc_positions != nullptr ||
        options.tree_committed_end != 0u || options.rope_positions != nullptr ||
        options.tree_row_parent != nullptr || options.tree_committed_end_rows != nullptr;
    const bool graph_tree_supported = !tree_batch ||
        (!mm_batch &&
         use_verify_slot_cache && exec_role == ::shelf::runtime::ExecutionRole::Verify && R == 1u &&
         options.tree_anc_offsets != nullptr && options.tree_anc_positions != nullptr &&
         options.tree_committed_end_rows != nullptr &&
         options.tree_row_parent != nullptr && options.rope_positions != nullptr);
    const bool dflash_verify = dflash_target && verify_graph;
    const bool dflash_verify_rows_supported =
        !dflash_verify || (N >= 2u && N <= 16u);
    const bool use_batch_graph_cache =
        !dflash_verify &&
        (R > 1u || sslot != 0u ||
         batch.token_ids_location == ::shelf::scheduling::TokenIdsLocation::Device ||
         ((verify_graph || prefill_graph) && options.use_verify_graph));
    const auto& custom_decode = executor.config.custom_decode;
    const bool restrict_single_decode = custom_decode.restrict_graph_to_single_decode;
    const char* single_decode_env = custom_decode.single_decode_graph_env_override != nullptr
        ? std::getenv(custom_decode.single_decode_graph_env_override)
        : nullptr;
    const bool single_decode_graph_enabled = single_decode_env == nullptr ||
        (single_decode_env[0] != '\0' && std::strcmp(single_decode_env, "0") != 0);
    constexpr bool qsa_graph_enabled = true;
    const bool custom_batch_eligible =
        custom_decode.whole_program_dispatch != nullptr &&
        (!custom_decode.require_zero_target_taps || executor.config.target_hidden_tap_count == 0u) &&
        !mm_batch &&
        (custom_decode.whole_program_eligible == nullptr ||
         custom_decode.whole_program_eligible(ctx));
    uint64_t graph_custom_fingerprint = 0u;
    bool graph_custom_active = false;
    if (custom_batch_eligible) {
        static const ::shelf::runtime::Program kEmptyProgram{};
        const ::shelf::runtime::Program& prog_ref =
            program != nullptr ? *program : kEmptyProgram;
        if (custom_decode.program_fingerprint != nullptr) {
            graph_custom_fingerprint = custom_decode.program_fingerprint(prog_ref, ctx);
        }
        if (custom_decode.graph_compatible != nullptr) {
            graph_custom_active = custom_decode.graph_compatible(
                prog_ref, ctx, graph_custom_fingerprint);
        } else {
            graph_custom_active = true;
        }
    }
    const uint64_t graph_custom_tag = graph_custom_active ? custom_decode.dispatch_tag : 0u;
    const Status live_plan_scratch_status =
        program != nullptr ? ::shelf::execution::validate_program_plan_scratch(*program, ctx)
                           : Status::make_ok();
    const uint32_t live_plan_scratch_slot =
        program != nullptr ? program->plan_scratch_slot : ::shelf::runtime::kNoWorkspace;
    const size_t live_workspace_total_bytes =
        program != nullptr ? program->workspace.total_bytes : executor.direct_workspace_bytes;
    const size_t live_workspace_range_count =
        program != nullptr ? program->workspace.ranges.size() : 0u;
    uint64_t live_plan_scratch_offset = 0u;
    uint64_t live_plan_scratch_bytes = 0u;
    if (program != nullptr && live_plan_scratch_status.ok() &&
        program->plan_scratch_slot != ::shelf::runtime::kNoWorkspace &&
        program->plan_scratch_slot < program->workspace.ranges.size()) {
        const auto& r = program->workspace.ranges[program->plan_scratch_slot];
        live_plan_scratch_offset = r.offset;
        live_plan_scratch_bytes = r.bytes;
    }
    const bool has_external_input_cfg =
        executor.external_input_preparer && executor.input_hidden.data<void>();
    auto snapshot_kv_pool_ptr = [&]() -> const void* {
        if (ctx.model_state.kv_dtype == static_cast<uint32_t>(::shelf::kernel::KVCacheDType::ROTG4)) {
            return ctx.model_state.kv_rotg4.k_pool;
        }
        if (ctx.model_state.kv_dtype == static_cast<uint32_t>(::shelf::kernel::KVCacheDType::FP8_E4M3)) {
            return ctx.model_state.kv_fp8.k_pool;
        }
        return ctx.model_state.kv_bf16.k_pool;
    };
    const auto live_stage_key = ::shelf::execution::qsa_two_stage_graph_key(ctx);
    const void* const live_kv_pool_ptr = snapshot_kv_pool_ptr();
    const void* const live_ple_conv_base = ctx.model_state.ple_conv.base;
    std::array<uint64_t, ::shelf::execution::kHostExternalValueCapacity> live_ext_in_bytes{};
    for (uint32_t i = 0; i < live_ext_in_count; ++i) {
        if (i == 0u) {
            live_ext_in_bytes[i] = static_cast<uint64_t>(executor.batch_context_storage.token_ids.allocation_bytes());
        } else if (i == 1u) {
            live_ext_in_bytes[i] = static_cast<uint64_t>(executor.input_hidden.allocation_bytes());
        } else if (i == 2u) {
            live_ext_in_bytes[i] = static_cast<uint64_t>(executor.input_mask.allocation_bytes());
        }
    }
    std::array<uint64_t, ::shelf::execution::kHostExternalValueCapacity> live_ext_out_bytes{};
    for (uint32_t i = 0; i < live_ext_out_count; ++i) {
        if (i == 0u) {
            live_ext_out_bytes[i] = static_cast<uint64_t>(executor.output_hidden.allocation_bytes());
        } else if (i == 1u) {
            live_ext_out_bytes[i] = static_cast<uint64_t>(executor.logits.allocation_bytes());
        } else if (i == 2u) {
            live_ext_out_bytes[i] = static_cast<uint64_t>(executor.sampled_tokens.allocation_bytes());
        } else if (i == 3u) {
            live_ext_out_bytes[i] = static_cast<uint64_t>(executor.token_hidden.allocation_bytes());
        } else if (executor.config.emit_normed_token_hidden &&
                   i == 4u + executor.config.target_hidden_tap_count) {
            live_ext_out_bytes[i] =
                static_cast<uint64_t>(executor.normed_token_hidden.allocation_bytes());
        } else {
            const uint32_t tap = i - 4u;
            if (tap < executor.config.target_hidden_tap_count) {
                live_ext_out_bytes[i] =
                    static_cast<uint64_t>(executor.dflash_target_hidden[tap].allocation_bytes());
            }
        }
    }
    const void* const live_input_ids_ptr = executor.input_ids.data<void>();
    const uint64_t live_input_ids_bytes =
        static_cast<uint64_t>(executor.input_ids.allocation_bytes());
    const void* const live_input_hidden_ptr = executor.input_hidden.data<void>();
    const uint64_t live_input_hidden_bytes =
        static_cast<uint64_t>(executor.input_hidden.allocation_bytes());
    const void* const live_input_mask_ptr = executor.input_mask.data<void>();
    const uint64_t live_input_mask_bytes =
        static_cast<uint64_t>(executor.input_mask.allocation_bytes());
    const void* const live_ext_staging_ptr =
        has_external_input_cfg ? executor.external_input_staging : nullptr;
    const uint64_t live_ext_staging_bytes =
        has_external_input_cfg ? static_cast<uint64_t>(executor.external_input_staging_bytes) : 0ull;
    const void* const live_ext_row_ids_dev_ptr =
        has_external_input_cfg ? executor.external_input_row_ids_device : nullptr;
    const uint64_t live_ext_row_ids_bytes =
        has_external_input_cfg ? static_cast<uint64_t>(executor.external_input_row_ids_staging_bytes) : 0ull;
    const void* const live_ext_slices_dev_ptr =
        has_external_input_cfg ? executor.external_input_device_slices_device : nullptr;
    const uint64_t live_ext_slices_bytes =
        has_external_input_cfg ? static_cast<uint64_t>(executor.external_input_device_slices_staging_bytes) : 0ull;
    const uint64_t bitmask_words =
        (static_cast<uint64_t>(executor.model.geometry.vocab_size) + 31ull) / 32ull;
    const uint64_t bitmask_alloc_bytes =
        bitmask_words * executor.config.max_scheduled_output_rows * sizeof(uint32_t);
    auto slot_executor_buffers_match = [&](const GraphCacheSlot& s, bool same_program) -> bool {
        if (s.input_ids_ptr != live_input_ids_ptr ||
            s.input_ids_bytes != live_input_ids_bytes ||
            s.input_hidden_ptr != live_input_hidden_ptr ||
            s.input_hidden_bytes != live_input_hidden_bytes ||
            s.input_mask_ptr != live_input_mask_ptr ||
            s.input_mask_bytes != live_input_mask_bytes ||
            s.batch_context_ptr != executor.batch_context ||
            s.kv_pool_ptr != live_kv_pool_ptr ||
            s.qsa_stage_key != live_stage_key ||
            s.rotg4_view != ctx.model_state.kv_rotg4 ||
            s.qsa_view != ctx.model_state.qsa ||
            s.ple_conv_base != live_ple_conv_base) {
            return false;
        }
        if (s.has_external_input &&
            (s.external_input_staging_ptr != executor.external_input_staging ||
             s.external_input_staging_bytes !=
                 static_cast<uint64_t>(executor.external_input_staging_bytes) ||
             (s.use_device_external_input &&
              (s.external_input_row_ids_device_ptr != executor.external_input_row_ids_device ||
               s.external_input_row_ids_staging_bytes !=
                   static_cast<uint64_t>(executor.external_input_row_ids_staging_bytes))) ||
             (s.use_device_token_external_input &&
              (s.external_input_device_slices_device_ptr != executor.external_input_device_slices_device ||
               s.external_input_device_slices_staging_bytes !=
                   static_cast<uint64_t>(executor.external_input_device_slices_staging_bytes))))) {
            return false;
        }
        if (s.has_token_bitmask != 0 &&
            (s.graph_token_bitmask_staging_ptr != executor.graph_token_bitmask_staging ||
             s.graph_token_bitmask_staging_bytes != bitmask_alloc_bytes)) {
            return false;
        }
        if (s.has_presence_penalty != 0 && prep.has_presence_penalty &&
            (s.presence_rows_ptr != device_presence_rows ||
             s.presence_bitset_words != executor.presence_bitset_words)) {
            return false;
        }
        if (same_program) {
            if (s.external_input_count != live_ext_in_count ||
                s.external_output_count != live_ext_out_count) {
                return false;
            }
            for (uint32_t i = 0u; i < live_ext_in_count; ++i) {
                if (s.external_input_ptrs[i] != live_ext_in_ptrs[i] ||
                    s.external_input_bytes[i] != live_ext_in_bytes[i]) {
                    return false;
                }
            }
            for (uint32_t i = 0u; i < live_ext_out_count; ++i) {
                if (s.external_output_ptrs[i] != live_ext_out_ptrs[i] ||
                    s.external_output_bytes[i] != live_ext_out_bytes[i]) {
                    return false;
                }
            }
        }
        return true;
    };
    bool mega_invalidated_to_standard = false;
    if (graph_slot_idx >= 0) {
        const bool track_fingerprint = custom_decode.program_fingerprint != nullptr;
        if (!dflash_verify || dflash_verify_rows_supported) {
            const uint32_t verify_shape = (N >= 2u && N <= 16u) ? (N - 2u) : 0u;
            const uint32_t verify_slot = 2u * verify_shape + (prep.num_stochastic_outputs != 0u);
            GraphCacheSlot* gslot_check = dflash_verify
                ? &executor.dflash_verify_graph_cache[verify_slot]
                : &executor.graph_cache[graph_slot_idx];
            const bool workspace_changed =
                !live_plan_scratch_status.ok() ||
                gslot_check->plan_scratch_slot != live_plan_scratch_slot ||
                gslot_check->workspace_total_bytes != live_workspace_total_bytes ||
                gslot_check->workspace_range_count != live_workspace_range_count ||
                gslot_check->workspace_ptr != ctx.workspace ||
                gslot_check->workspace_bytes != ctx.workspace_bytes ||
                gslot_check->plan_scratch_range_offset != live_plan_scratch_offset ||
                gslot_check->plan_scratch_range_bytes != live_plan_scratch_bytes;
            const bool ext_buffers_changed = !slot_executor_buffers_match(*gslot_check, true);
            mega_invalidated_to_standard =
                track_fingerprint && gslot_check->valid && gslot_check->custom_program_active &&
                !graph_custom_active;
            if (gslot_check->valid &&
                (workspace_changed ||
                 ext_buffers_changed ||
                 (track_fingerprint && gslot_check->custom_program_active &&
                  (!graph_custom_active ||
                   gslot_check->custom_dispatch_tag != graph_custom_tag ||
                   gslot_check->custom_program_fingerprint != graph_custom_fingerprint)))) {
                shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(gslot_check->exec));
                *gslot_check = GraphCacheSlot{};
            }
        }
        for (auto& bslot : executor.batch_graph_cache) {
            if (!bslot.valid) continue;
            const auto bslot_bucket = ::shelf::runtime::resolve_row_bucket(bslot.token_count);
            const bool same_bucket = !bslot_bucket.ok() || bslot_bucket.value() == bucket;
            const bool bslot_changed =
                !live_plan_scratch_status.ok() ||
                bslot.workspace_ptr != ctx.workspace ||
                bslot.workspace_bytes != ctx.workspace_bytes ||
                !slot_executor_buffers_match(bslot, same_bucket) ||
                (same_bucket &&
                 (bslot.plan_scratch_slot != live_plan_scratch_slot ||
                  bslot.workspace_total_bytes != live_workspace_total_bytes ||
                  bslot.workspace_range_count != live_workspace_range_count ||
                  bslot.plan_scratch_range_offset != live_plan_scratch_offset ||
                  bslot.plan_scratch_range_bytes != live_plan_scratch_bytes));
            if (bslot_changed) {
                shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(bslot.exec));
                bslot = GraphCacheSlot{};
            }
        }
    }
    uint64_t request_shape_sig = 14695981039346656037ull;
    {
        auto mix_u64 = [&](uint64_t v) {
            request_shape_sig ^= v;
            request_shape_sig *= 1099511628211ull;
        };
        mix_u64(R);
        mix_u64(num_verify | (static_cast<uint64_t>(poison_workspace) << 32u));
        for (uint32_t i = 0; i < R; ++i) {
            mix_u64(staging[i].row_count);
            mix_u64(static_cast<uint64_t>(staging[i].execution_class));
            mix_u64(staging[i].compute_logits);
            mix_u64(staging[i].output_count);
            mix_u64(staging[i].sampling.token_bitmask != nullptr ? 1ull : 0ull);
            mix_u64(staging[i].sampling.token_bitmask_row_stride != 0u ? 1ull : 0ull);
        }
    }
    const uint32_t max_decode_graph_r = graph_custom_active
        ? std::max<uint32_t>(16u, custom_decode.max_decode_graph_requests)
        : 16u;
    const bool eager_adaptive_verify = options.adaptive_dflash2_verify && R > 1u &&
        exec_role == ExecutionRole::Verify && graph_custom_active;
    const bool needs_qsa_for_graph =
        program != nullptr ? program_needs_qsa_workspace(*program)
                           : executor.direct_needs_qsa_workspace;
    const bool graph_eligible =
        !resident_decode &&
        !eager_adaptive_verify && !executor.graph_failed &&
        capture_count == 0u &&
        (qsa_graph_enabled || !needs_qsa_for_graph) &&
        (restrict_single_decode
             ? (single_decode_graph_enabled && R == 1u && N == 1u &&
                (custom_decode.single_decode_graph_max_visible == 0u ||
                 max_visible_tokens <= custom_decode.single_decode_graph_max_visible) &&
                exec_role == ::shelf::runtime::ExecutionRole::Decode)
             : (((R >= 1u && R <= max_decode_graph_r && N == R &&
                  exec_role == ::shelf::runtime::ExecutionRole::Decode) ||
                 verify_graph || prefill_graph))) &&
        !executor_tp_enabled(executor) &&
        N > 0 &&
        graph_slot_idx >= 0 &&
        executor.value_trace == nullptr &&
        !spec_verify_without_history &&
        graph_tree_supported &&
        dflash_verify_rows_supported &&
        (exec_role == ::shelf::runtime::ExecutionRole::Decode || verify_graph || prefill_graph);
    uint32_t attention_plan_key = 0u;
    uint32_t graph_qsa_window_count = 0u;
    bool graph_active = graph_eligible;
    if (graph_active) {
        const bool attn_use_prefill =
            exec_role == ::shelf::runtime::ExecutionRole::Prefill && R == 1u &&
            N >= execution::kPagedAttentionPrefillMinRows;
        if (!attention_plan_key_for(
                executor, program, N, R, max_visible_tokens, attn_use_prefill,
                (verify_graph && !tree_batch) ? num_verify : 0u,
                options.mask_all_ones,
                attention_plan_key))
            graph_active = false;
        if (graph_active && max_visible_tokens != 0u) {
            if (program != nullptr) {
                for (const ::shelf::runtime::DispatchBinding& binding : program->dispatches) {
                    if (binding.kernel_id != ::shelf::runtime::KernelId::QSA_SELECT) continue;
                    graph_qsa_window_count = ::shelf::execution::qsa_active_window_count(
                        binding.flags, static_cast<uint32_t>(binding.scalar_b), max_visible_tokens);
                    break;
                }
            } else if (executor.config.direct_forward.plan_spec.qsa_window_size != 0u) {
                graph_qsa_window_count = ::shelf::execution::qsa_active_window_count(
                    executor.config.direct_forward.plan_spec.qsa_window_size,
                    executor.config.direct_forward.plan_spec.qsa_block_size,
                    max_visible_tokens);
            }
        }
    }

    if (graph_active && prep.has_token_bitmask) {
        const size_t words = (static_cast<size_t>(executor.model.geometry.vocab_size) + 31u) / 32u;
        for (uint32_t i = 0; i < R; ++i) {
            const auto& sampling = staging[i].sampling;
            if (sampling.token_bitmask != nullptr && sampling.token_bitmask_row_stride != 0u &&
                sampling.token_bitmask_row_stride < words) {
                shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
                return on_error(Status::invalid_argument("token bitmask row stride is too small", __FILE__, __LINE__));
            }
        }
        if (executor.graph_token_bitmask_staging == nullptr) {
            const hipError_t err = hipMalloc(&executor.graph_token_bitmask_staging,
                words * executor.config.max_scheduled_output_rows * sizeof(uint32_t));
            if (err != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
                return on_error(Status::hip_error("hipMalloc graph token bitmask", hipGetErrorString(err), __FILE__, __LINE__));
            }
        }
        for (uint32_t i = 0; i < R; ++i) {
            auto& sampling = staging[i].sampling;
            if (sampling.token_bitmask == nullptr) continue;
            uint32_t* dst = executor.graph_token_bitmask_staging + staging[i].output_index * words;
            const size_t rows = sampling.token_bitmask_row_stride == 0u ? 1u : staging[i].output_count;
            const size_t src_pitch = sampling.token_bitmask_row_stride == 0u ? words : sampling.token_bitmask_row_stride;
            const hipError_t err = hipMemcpy2DAsync(dst, words * sizeof(uint32_t), sampling.token_bitmask,
                src_pitch * sizeof(uint32_t), words * sizeof(uint32_t), rows, hipMemcpyDeviceToDevice, stream);
            if (err != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
                return on_error(Status::hip_error("hipMemcpy2DAsync graph token bitmask", hipGetErrorString(err), __FILE__, __LINE__));
            }
            sampling.token_bitmask = dst;
            if (sampling.token_bitmask_row_stride != 0u) sampling.token_bitmask_row_stride = static_cast<uint32_t>(words);
        }
    }
    const uint8_t graph_exec_role = static_cast<uint8_t>(exec_role);
    const uint8_t graph_has_spec_history =
        options.gdn_spec_history.recurrent_history != nullptr ? 1u : 0u;
    const uint32_t graph_capture_rows = options.gdn_spec_history.capture_rows;
    const void* graph_gdn_conv_history = options.gdn_spec_history.conv_history;
    const void* graph_gdn_recurrent_history = options.gdn_spec_history.recurrent_history;
#endif
    // ホストで例外が発生しても、キャプチャ終了・要求の取り消し・発行済みの層の合流を通す。
    auto host_step = [](auto&& step) -> Status {
        try {
            return step();
        } catch (const std::bad_alloc&) {
            return Status::insufficient_memory("batch host workspace", __FILE__, __LINE__);
        } catch (const std::exception& e) {
            return Status::invalid_state(e.what(), __FILE__, __LINE__);
        }
    };
    const bool has_external_input = executor.external_input_preparer && executor.input_hidden.data<void>();
    const bool use_device_external_input =
        has_external_input &&
        !(options.prepared_external_input != nullptr &&
          options.prepared_external_input_rows == N) &&
        executor.external_input_device_preparer &&
        executor.external_input_device_launcher &&
        executor.external_input_row_ids_staging != nullptr &&
        executor.external_input_row_ids_device != nullptr &&
        executor.external_input_row_id_stride != 0u;
    const bool use_device_token_external_input =
        use_device_external_input &&
        token_ids_on_device &&
        executor.external_input_device_slice_preparer &&
        executor.external_input_device_row_id_launcher &&
        executor.external_input_device_slices_staging != nullptr &&
        executor.external_input_device_slices_device != nullptr &&
        executor.external_input_device_slice_bytes != 0u;
    const std::size_t ext_row_id_slot_elems =
        use_device_external_input
            ? static_cast<std::size_t>(executor.config.max_batch_rows) *
                  executor.external_input_row_id_stride
            : 0u;
    const std::size_t ext_slice_slot_bytes =
        use_device_token_external_input
            ? static_cast<std::size_t>(executor.config.max_scheduled_requests) *
                  executor.external_input_device_slice_bytes
            : 0u;
    auto stage_external_input = [&]() -> Status {
        if (!has_external_input)
            return Status::make_ok();
        {
            constexpr bool ple_timing = false;
            if (use_device_token_external_input) {
                const std::size_t needed_slice_bytes =
                    executor.config.staging_slots() * ext_slice_slot_bytes;
                if (executor.external_input_device_slices_staging_bytes < needed_slice_bytes ||
                    R > executor.config.max_scheduled_requests ||
                    N > executor.config.max_batch_rows) {
                    return Status::invalid_state(
                        "external input device slice staging is not allocated", __FILE__, __LINE__);
                }
                auto* slices_host =
                    static_cast<uint8_t*>(executor.external_input_device_slices_staging) +
                    static_cast<std::size_t>(sslot) * ext_slice_slot_bytes;
                return executor.external_input_device_slice_preparer(batch, slices_host, R);
            }
            if (use_device_external_input) {
                const std::size_t needed_bytes = executor.config.staging_slots() * ext_row_id_slot_elems * sizeof(uint64_t);
                if (executor.external_input_row_ids_staging_bytes < needed_bytes ||
                    N > executor.config.max_batch_rows) {
                    return Status::invalid_state(
                        "external input row id staging is not allocated", __FILE__, __LINE__);
                }
                auto* row_ids_host =
                    static_cast<uint64_t*>(executor.external_input_row_ids_staging) +
                    static_cast<std::size_t>(sslot) * ext_row_id_slot_elems;
                const std::chrono::steady_clock::time_point ple_t0 =
                    std::chrono::steady_clock::now();
                Status stq = executor.external_input_device_preparer(
                    batch, row_ids_host,
                    static_cast<std::size_t>(N) * executor.external_input_row_id_stride);
                if (ple_timing) {
                    const double ple_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ple_t0).count();
                    std::fprintf(stderr,
                                 "PLE_TIMING rows=%u ple_gather_ms=%.3f (gpu-row-ids)\n",
                                 N, ple_ms);
                }
                return stq;
            }
            const std::size_t expected =
                static_cast<std::size_t>(N) * executor.model.geometry.hidden_size;
            if (executor.external_input_staging == nullptr ||
                executor.external_input_staging_bytes < expected * sizeof(bf16_t)) {
                return Status::invalid_state("external input staging is not allocated",
                                             __FILE__, __LINE__);
            }
            bf16_t* staging = static_cast<bf16_t*>(executor.external_input_staging);
            if (options.prepared_external_input != nullptr &&
                options.prepared_external_input_rows == N) {
                std::memcpy(staging, options.prepared_external_input,
                            expected * sizeof(bf16_t));
                if (ple_timing)
                    std::fprintf(stderr,
                                 "PLE_TIMING rows=%u ple_gather_ms=0.000 (prefetched)\n",
                                 N);
            } else {
                std::vector<bf16_t> host;
                const std::chrono::steady_clock::time_point ple_t0 =
                    std::chrono::steady_clock::now();
                Status stq = executor.external_input_preparer(batch, host);
                if (ple_timing) {
                    const double ple_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - ple_t0).count();
                    std::fprintf(stderr, "PLE_TIMING rows=%u ple_gather_ms=%.3f\n", N,
                                 ple_ms);
                }
                if (!stq.ok()) return stq;
                if (host.size() != expected) {
                    return Status::invalid_state(
                        "external input preparer returned a wrong row count", __FILE__,
                        __LINE__);
                }
                std::memcpy(staging, host.data(), expected * sizeof(bf16_t));
            }
        }
        return Status::make_ok();
    };
    auto enqueue_batch = [&](bool capturing_graph) -> Status {
        ctx.capturing_graph = capturing_graph;
        auto stq = upload_tokens(input_ids, token_src);
        if (!stq.ok()) return stq;
        stq = upload_tokens(bctx_token_ids, token_src);
        if (!stq.ok()) return stq;
        stq = upload(bctx_requests, staging, R * sizeof(::shelf::runtime::DeviceRequestDescriptor));
        if (!stq.ok()) return stq;
        if (capture_count > 0u) {
            stq = upload(bctx_requests + executor.config.max_scheduled_requests, staging_p1,
                         R * sizeof(::shelf::runtime::DeviceRequestDescriptor));
            if (!stq.ok()) return stq;
            stq = upload(bctx_requests + 2u * executor.config.max_scheduled_requests, staging_p2,
                         capture_count * sizeof(::shelf::runtime::DeviceRequestDescriptor));
            if (!stq.ok()) return stq;
            stq = upload(executor.batch_context + 1, &phase1_ctx, sizeof(phase1_ctx));
            if (!stq.ok()) return stq;
            stq = upload(executor.batch_context + 2, &phase2_ctx, sizeof(phase2_ctx));
            if (!stq.ok()) return stq;
        }
        if (ctx_src == &host_ctx) {
            hipError_t ctx_err = hipMemcpyWithStream(
                executor.batch_context, ctx_src, sizeof(host_ctx), hipMemcpyHostToDevice, stream);
            if (ctx_err != hipSuccess) {
                return Status::hip_error("execute_batch hipMemcpyWithStream batch_context",
                                         hipGetErrorString(ctx_err), __FILE__, __LINE__);
            }
        } else {
            stq = upload(executor.batch_context, ctx_src, sizeof(host_ctx));
            if (!stq.ok()) return stq;
        }
        stq = ::shelf::runtime::launch_prepare_batch_descriptor(
            executor.batch_context, executor.config.max_scheduled_requests, stream);
        if (!stq.ok()) return stq;

        if (use_device_external_input) {
            auto* row_ids_dev =
                static_cast<uint64_t*>(executor.external_input_row_ids_device) +
                static_cast<std::size_t>(sslot) * ext_row_id_slot_elems;
            if (use_device_token_external_input) {
                const void* slices_dev =
                    static_cast<const uint8_t*>(executor.external_input_device_slices_device) +
                    static_cast<std::size_t>(sslot) * ext_slice_slot_bytes;
                stq = executor.external_input_device_row_id_launcher(
                    slices_dev, R, bctx_token_ids, row_ids_dev, stream);
                if (!stq.ok()) return stq;
            }
            stq = executor.external_input_device_launcher(
                row_ids_dev, executor.input_hidden.data<bf16_t>(), N, stream);
            if (!stq.ok()) return stq;
        } else if (has_external_input) {
            const std::size_t expected =
                static_cast<std::size_t>(N) * executor.model.geometry.hidden_size;
            const bf16_t* staging = static_cast<const bf16_t*>(executor.external_input_staging);
            const bf16_t* src = staging;
            const hipError_t copy_error =
                hipMemcpyAsync(executor.input_hidden.data<void>(), src,
                               expected * sizeof(bf16_t), hipMemcpyHostToDevice,
                               stream);
            if (copy_error != hipSuccess) {
                return Status::hip_error("external input upload",
                                         hipGetErrorString(copy_error), __FILE__,
                                         __LINE__);
            }
        }

        stq = launch_program_run(executor, program, ctx, stream, dispatch_count, gpu_started,
                                 poison_workspace);
        if (!stq.ok()) return stq;
        auto* host_status = static_cast<uint32_t*>(executor.host_status_staging);
        if (host_status == nullptr) {
            return Status::invalid_state("host status staging not allocated",
                                         __FILE__, __LINE__);
        }
        const hipError_t stage_err = hipMemcpyAsync(
            host_status + sslot, executor.execution_status.data<uint32_t>(),
            sizeof(uint32_t), hipMemcpyDeviceToHost, stream);
        if (stage_err != hipSuccess) {
            return Status::hip_error("hipMemcpyAsync execution_status",
                                     hipGetErrorString(stage_err), __FILE__,
                                     __LINE__);
        }
        return Status::make_ok();
    };
    bool enqueued = false;
    {
        const Status staged = host_step(stage_external_input);
        if (!staged.ok()) {
            shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
            return on_error(staged);
        }
    }
#ifdef SHELF_HIP_GRAPH
    if (graph_active) {
        const int gslot_idx = graph_slot_idx;
        if (gslot_idx >= 0) {
            const uint32_t sampling_top_k = prep.stochastic_topk_eligible ? prep.stochastic_top_k : 0u;
            const uint32_t verify_shape = (N >= 2u && N <= 16u) ? (N - 2u) : 0u;
            const uint32_t verify_slot = 2u * verify_shape + (prep.num_stochastic_outputs != 0u);
            const uint8_t graph_sampled_ids_only = static_cast<uint8_t>(batch.sampled_ids_only);
            const void* const graph_token_dev =
                token_ids_on_device ? batch.token_ids : nullptr;
            const void* const live_bitmask_ptr =
                prep.has_token_bitmask ? executor.graph_token_bitmask_staging : nullptr;
            const uint64_t live_bitmask_bytes =
                prep.has_token_bitmask ? bitmask_alloc_bytes : 0ull;
            const void* const live_presence_ptr = device_presence_rows;
            const uint32_t live_presence_words =
                prep.has_presence_penalty ? executor.presence_bitset_words : 0u;
            auto slot_matches = [&](const GraphCacheSlot& s) -> bool {
                return s.valid && s.token_count == N &&
                    s.request_count == R &&
                    s.verify_request_count == num_verify &&
                    s.request_shape_sig == request_shape_sig &&
                    s.num_outputs == prep.num_outputs &&
                    s.num_sampled == prep.num_sampled_outputs &&
                    s.num_stochastic == prep.num_stochastic_outputs &&
                    s.sampling_top_k == sampling_top_k &&
                    s.attention_plan_key == attention_plan_key &&
                    s.qsa_window_count == graph_qsa_window_count &&
                    s.custom_dispatch_tag == graph_custom_tag &&
                    s.custom_program_active == graph_custom_active &&
                    (!graph_custom_active ||
                     s.custom_program_fingerprint == graph_custom_fingerprint) &&
                    s.plan_scratch_slot == live_plan_scratch_slot &&
                    s.workspace_total_bytes == live_workspace_total_bytes &&
                    s.workspace_range_count == live_workspace_range_count &&
                    s.workspace_ptr == ctx.workspace &&
                    s.workspace_bytes == ctx.workspace_bytes &&
                    s.plan_scratch_range_offset == live_plan_scratch_offset &&
                    s.plan_scratch_range_bytes == live_plan_scratch_bytes &&
                    s.exec_role == graph_exec_role &&
                    s.has_spec_history == graph_has_spec_history &&
                    s.has_token_bitmask == static_cast<uint8_t>(prep.has_token_bitmask) &&
                    s.has_presence_penalty == static_cast<uint8_t>(prep.has_presence_penalty) &&
                    s.sampled_ids_only == graph_sampled_ids_only &&
                    s.has_external_input == has_external_input &&
                    s.use_device_external_input == use_device_external_input &&
                    s.use_device_token_external_input == use_device_token_external_input &&
                    s.block_mask_all_ones == options.mask_all_ones &&
                    s.external_input_staging_ptr == live_ext_staging_ptr &&
                    s.external_input_staging_bytes == live_ext_staging_bytes &&
                    s.external_input_row_ids_device_ptr == live_ext_row_ids_dev_ptr &&
                    s.external_input_row_ids_staging_bytes == live_ext_row_ids_bytes &&
                    s.external_input_device_slices_device_ptr == live_ext_slices_dev_ptr &&
                    s.external_input_device_slices_staging_bytes == live_ext_slices_bytes &&
                    s.graph_token_bitmask_staging_ptr == live_bitmask_ptr &&
                    s.graph_token_bitmask_staging_bytes == live_bitmask_bytes &&
                    s.presence_rows_ptr == live_presence_ptr &&
                    s.presence_bitset_words == live_presence_words &&
                    slot_executor_buffers_match(s, true) &&
                    s.capture_rows == graph_capture_rows &&
                    s.gdn_conv_history == graph_gdn_conv_history &&
                    s.gdn_recurrent_history == graph_gdn_recurrent_history &&
                    s.gdn_recurrent_capture_mask == options.gdn_spec_history.recurrent_capture_mask &&
                    s.gdn_conv_row_stride == options.gdn_spec_history.conv_row_stride &&
                    s.gdn_recurrent_row_stride == options.gdn_spec_history.recurrent_row_stride &&
                    s.gdn_compact.delta == options.gdn_compact.delta &&
                    s.gdn_compact.k == options.gdn_compact.k &&
                    s.gdn_compact.a == options.gdn_compact.a &&
                    s.gdn_compact.delta_layer_stride == options.gdn_compact.delta_layer_stride &&
                    s.gdn_compact.k_layer_stride == options.gdn_compact.k_layer_stride &&
                    s.gdn_compact.a_layer_stride == options.gdn_compact.a_layer_stride &&
                    s.gdn_compact.defer_state_store == options.gdn_compact.defer_state_store &&
                    s.gdn_compact.force_tree_chunk == options.gdn_compact.force_tree_chunk &&
                    s.qsa_partial_history == options.qsa_spec_history.partial &&
                    s.qsa_count_history == options.qsa_spec_history.counts &&
                    s.qsa_key_journal == options.qsa_spec_history.key_journal &&
                    s.qsa_history_rows == options.qsa_spec_history.rows &&
                    s.qsa_partial_state_stride == options.qsa_spec_history.partial_state_stride &&
                    s.qsa_count_state_stride == options.qsa_spec_history.count_state_stride &&
                    s.qsa_journal_state_stride == options.qsa_spec_history.journal_state_stride &&
                    s.ple_conv_history_store == options.ple_conv_history.store &&
                    s.ple_conv_history_rows == options.ple_conv_history.rows &&
                    s.ple_conv_state_stride == options.ple_conv_history.state_stride &&
                    s.tree_anc_offsets == options.tree_anc_offsets &&
                    s.tree_anc_positions == options.tree_anc_positions &&
                    s.tree_committed_end_rows == options.tree_committed_end_rows &&
                    s.tree_row_parent == options.tree_row_parent &&
                    s.rope_positions == options.rope_positions &&
                    s.head_screen_codes_ptr == ctx.head_screen_codes &&
                    s.head_screen_hot == ctx.head_screen_hot &&
                    s.head_screen_mode == static_cast<uint8_t>(ctx.head_screen_mode) &&
                    s.staging_slot == sslot &&
                    s.token_device_src == graph_token_dev;
            };
            GraphCacheSlot* gslot = nullptr;
            if (dflash_verify) {
                gslot = &executor.dflash_verify_graph_cache[verify_slot];
            } else if (use_batch_graph_cache) {
                GraphCacheSlot* free_slot = nullptr;
                for (auto& bslot : executor.batch_graph_cache) {
                    if (slot_matches(bslot)) {
                        gslot = &bslot;
                        break;
                    }
                    if (!bslot.valid && free_slot == nullptr) free_slot = &bslot;
                }
                if (gslot == nullptr) {
                    if (free_slot != nullptr) {
                        gslot = free_slot;
                    } else {
                        gslot = &executor.batch_graph_cache[executor.batch_graph_cursor];
                        executor.batch_graph_cursor =
                            (executor.batch_graph_cursor + 1u) %
                            static_cast<uint32_t>(executor.batch_graph_cache.size());
                    }
                }
            } else {
                gslot = &executor.graph_cache[gslot_idx];
            }
            if (!live_plan_scratch_status.ok()) {
                if (gslot->valid) {
                    shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(gslot->exec));
                    *gslot = GraphCacheSlot{};
                }
                shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
                return on_error(live_plan_scratch_status);
            }
            if (slot_matches(*gslot)) {
                stage_host_inputs();
                if (hipGraphLaunch(gslot->exec, stream) == hipSuccess) {
                    enqueued = true;
                    if (graph_debug_enabled())
                        std::fprintf(stderr, "[graph] replay bucket=%d N=%u R=%u\n", gslot_idx, N, R);
                } else {
                    if (graph_debug_enabled())
                        std::fprintf(stderr, "[graph] replay launch failed bucket=%d N=%u R=%u\n",
                                     gslot_idx, N, R);
                    executor.graph_failed = true;
                }
            }
            const bool graph_warm = !enqueued && !executor.graph_failed &&
                !mega_invalidated_to_standard &&
                program_pool_warm(executor, program, static_cast<uint32_t>(gslot_idx));
            if (!graph_warm && !enqueued && !executor.graph_failed &&
                graph_debug_first(static_cast<uint32_t>(gslot_idx)))
                std::fprintf(stderr,
                             "[graph] skip: staging pool not warm bucket=%d N=%u dispatches=%u\n",
                             gslot_idx, N, dispatch_count);
            if (graph_warm) {
                if (gslot->valid) {
                    if ((dflash_verify || use_batch_graph_cache) && graph_debug_enabled())
                        std::fprintf(stderr,
                                     "[graph] replace bucket=%d N=%u old_N=%u R=%u old_R=%u attention=%u old_attention=%u\n",
                                     gslot_idx, N, gslot->token_count, R, gslot->request_count,
                                     attention_plan_key, gslot->attention_plan_key);
                    shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(gslot->exec));
                    *gslot = GraphCacheSlot{};
                }
                stage_host_inputs();
                const auto capture_start = std::chrono::steady_clock::now();
                if (hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal) == hipSuccess) {
                    Status cap_st = host_step([&] { return enqueue_batch(true); });
                    hipGraph_t graph = nullptr;
                    hipError_t ec = hipStreamEndCapture(stream, &graph);
                    if (!cap_st.ok() && graph_debug_enabled())
                        std::fprintf(stderr, "[graph] capture enqueue failed: %s\n",
                                     cap_st.message().c_str());
                    if (cap_st.ok() && ec == hipSuccess && graph != nullptr) {
                        hipGraphExec_t ge = nullptr;
                        size_t node_count = 0u;
                        if (graph_debug_enabled()) (void)hipGraphGetNodes(graph, nullptr, &node_count);
                        hipError_t ic = hipGraphInstantiate(&ge, graph, nullptr, nullptr, 0);
                        const double capture_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - capture_start).count();
                        shelf::gpu::discard_cleanup_result(hipGraphDestroy(graph));
                        if (ic == hipSuccess && ge != nullptr) {
                            gslot->exec = ge;
                            gslot->token_count = N;
                            gslot->request_count = R;
                            gslot->verify_request_count = num_verify;
                            gslot->request_shape_sig = request_shape_sig;
                            gslot->num_outputs = prep.num_outputs;
                            gslot->num_sampled = prep.num_sampled_outputs;
                            gslot->num_stochastic = prep.num_stochastic_outputs;
                            gslot->sampling_top_k = sampling_top_k;
                            gslot->attention_plan_key = attention_plan_key;
                            gslot->qsa_window_count = graph_qsa_window_count;
                            gslot->custom_dispatch_tag = graph_custom_tag;
                            gslot->custom_program_active = graph_custom_active;
                            gslot->custom_program_fingerprint =
                                graph_custom_active ? graph_custom_fingerprint : 0u;
                            gslot->plan_scratch_slot = live_plan_scratch_slot;
                            gslot->workspace_total_bytes = live_workspace_total_bytes;
                            gslot->workspace_range_count = live_workspace_range_count;
                            gslot->workspace_ptr = ctx.workspace;
                            gslot->workspace_bytes = ctx.workspace_bytes;
                            gslot->plan_scratch_range_offset = live_plan_scratch_offset;
                            gslot->plan_scratch_range_bytes = live_plan_scratch_bytes;
                            gslot->exec_role = graph_exec_role;
                            gslot->has_spec_history = graph_has_spec_history;
                            gslot->has_token_bitmask = static_cast<uint8_t>(prep.has_token_bitmask);
                            gslot->has_presence_penalty = static_cast<uint8_t>(prep.has_presence_penalty);
                            gslot->sampled_ids_only = graph_sampled_ids_only;
                            gslot->has_external_input = has_external_input;
                            gslot->use_device_external_input = use_device_external_input;
                            gslot->use_device_token_external_input = use_device_token_external_input;
                            gslot->block_mask_all_ones = options.mask_all_ones;
                            gslot->capture_rows = graph_capture_rows;
                            gslot->gdn_conv_history = graph_gdn_conv_history;
                            gslot->gdn_recurrent_history = graph_gdn_recurrent_history;
                            gslot->gdn_recurrent_capture_mask = options.gdn_spec_history.recurrent_capture_mask;
                            gslot->gdn_conv_row_stride = options.gdn_spec_history.conv_row_stride;
                            gslot->gdn_recurrent_row_stride = options.gdn_spec_history.recurrent_row_stride;
                            gslot->gdn_compact = options.gdn_compact;
                            gslot->qsa_partial_history = options.qsa_spec_history.partial;
                            gslot->qsa_count_history = options.qsa_spec_history.counts;
                            gslot->qsa_key_journal = options.qsa_spec_history.key_journal;
                            gslot->qsa_history_rows = options.qsa_spec_history.rows;
                            gslot->qsa_partial_state_stride = options.qsa_spec_history.partial_state_stride;
                            gslot->qsa_count_state_stride = options.qsa_spec_history.count_state_stride;
                            gslot->qsa_journal_state_stride = options.qsa_spec_history.journal_state_stride;
                            gslot->ple_conv_history_store = options.ple_conv_history.store;
                            gslot->ple_conv_history_rows = options.ple_conv_history.rows;
                            gslot->ple_conv_state_stride = options.ple_conv_history.state_stride;
                            gslot->external_input_count = live_ext_in_count;
                            gslot->external_input_ptrs = live_ext_in_ptrs;
                            gslot->external_input_bytes = live_ext_in_bytes;
                            gslot->external_output_count = live_ext_out_count;
                            gslot->external_output_ptrs = live_ext_out_ptrs;
                            gslot->external_output_bytes = live_ext_out_bytes;
                            gslot->input_ids_ptr = live_input_ids_ptr;
                            gslot->input_ids_bytes = live_input_ids_bytes;
                            gslot->input_hidden_ptr = live_input_hidden_ptr;
                            gslot->input_hidden_bytes = live_input_hidden_bytes;
                            gslot->input_mask_ptr = live_input_mask_ptr;
                            gslot->input_mask_bytes = live_input_mask_bytes;
                            gslot->external_input_staging_ptr = live_ext_staging_ptr;
                            gslot->external_input_staging_bytes = live_ext_staging_bytes;
                            gslot->external_input_row_ids_device_ptr = live_ext_row_ids_dev_ptr;
                            gslot->external_input_row_ids_staging_bytes = live_ext_row_ids_bytes;
                            gslot->external_input_device_slices_device_ptr = live_ext_slices_dev_ptr;
                            gslot->external_input_device_slices_staging_bytes = live_ext_slices_bytes;
                            gslot->graph_token_bitmask_staging_ptr = live_bitmask_ptr;
                            gslot->graph_token_bitmask_staging_bytes = live_bitmask_bytes;
                            gslot->presence_rows_ptr = live_presence_ptr;
                            gslot->presence_bitset_words = live_presence_words;
                            gslot->batch_context_ptr = executor.batch_context;
                            gslot->kv_pool_ptr = live_kv_pool_ptr;
                            gslot->qsa_stage_key = live_stage_key;
                            gslot->rotg4_view = ctx.model_state.kv_rotg4;
                            gslot->qsa_view = ctx.model_state.qsa;
                            gslot->ple_conv_base = live_ple_conv_base;
                            gslot->tree_anc_offsets = options.tree_anc_offsets;
                            gslot->tree_anc_positions = options.tree_anc_positions;
                            gslot->tree_committed_end_rows = options.tree_committed_end_rows;
                            gslot->tree_row_parent = options.tree_row_parent;
                            gslot->rope_positions = options.rope_positions;
                            gslot->head_screen_codes_ptr = ctx.head_screen_codes;
                            gslot->head_screen_hot = ctx.head_screen_hot;
                            gslot->head_screen_mode = static_cast<uint8_t>(ctx.head_screen_mode);
                            gslot->staging_slot = sslot;
                            gslot->token_device_src = graph_token_dev;
                            gslot->valid = true;
                            if (hipGraphLaunch(ge, stream) == hipSuccess) {
                                enqueued = true;
                                if (graph_debug_enabled()) {
                                    if (dflash_verify || use_batch_graph_cache)
                                        std::fprintf(stderr, "[graph] capture ok bucket=%d N=%u R=%u nodes=%zu host_ms=%.3f attention=%u\n",
                                                     gslot_idx, N, R, node_count, capture_ms,
                                                     attention_plan_key);
                                    else
                                        std::fprintf(stderr, "[graph] capture ok bucket=%d N=%u nodes=%zu host_ms=%.3f\n",
                                                     gslot_idx, N, node_count, capture_ms);
                                }
                            } else {
                                if (graph_debug_enabled())
                                    std::fprintf(stderr, "[graph] capture launch failed bucket=%d N=%u\n",
                                                 gslot_idx, N);
                                executor.graph_failed = true;
                            }
                        } else {
                            if (graph_debug_enabled())
                                std::fprintf(stderr, "[graph] instantiate failed ic=%s\n",
                                             hipGetErrorString(ic));
                            executor.graph_failed = true;
                        }
                    } else {
                        if (graph) shelf::gpu::discard_cleanup_result(hipGraphDestroy(graph));
                        ctx.cpu_projection = 0;
                        ctx.cpu_split = false;
                        if (graph_debug_enabled())
                            std::fprintf(stderr,
                                         "[graph] end capture failed ec=%s cap_ok=%d graph=%p\n",
                                         hipGetErrorString(ec), (int)cap_st.ok(), (void*)graph);
                        executor.graph_failed = true;
                    }
                } else {
                    if (graph_debug_enabled())
                        std::fprintf(stderr, "[graph] begin capture failed bucket=%d N=%u\n",
                                     gslot_idx, N);
                    executor.graph_failed = true;
                }
            }
        }
    }
#endif
    if (!enqueued) {
        Status plain_st = host_step([&] { return enqueue_batch(false); });
        if (!plain_st.ok()) {
            shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
            if (ctx.cpu_moe) {
                // publish の後で投入が中断された場合も、次の要求が共有バッファを上書きする前に合流する。
                gpu_started = true;
                const auto drained = ctx.cpu_moe->drain(stream);
                if (!drained.ok()) return on_error(drained);
            }
            return on_error(plain_st);
        }
    }

    executor.active_submission_id = submission_id;
    gpu_started = true;

    const Status completion_publish =
        ::shelf::runtime::stream_write_value32(
            stream, executor.completion_signal,
            static_cast<uint32_t>(submission_id));
    if (!completion_publish.ok()) {
        executor.active_submission_id = 0u;
        shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
        return on_error(completion_publish);
    }
    pending.generation = submission_id * executor.config.staging_slots() + sslot;

    hipError_t re = hipEventRecord(done, stream);
    if (re != hipSuccess) {
        executor.active_submission_id = 0u;
        shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
        return on_error(Status::hip_error("hipEventRecord", hipGetErrorString(re), __FILE__, __LINE__));
    }

    if (options.mcu_mtp_tail != nullptr && !options.mcu_mtp_tail->executed) {
        pending.commit_count = 0u;
    } else if (options.mcu_batch_burst != nullptr && options.mcu_batch_burst->executed &&
               options.mcu_batch_burst->steps_executed > 1u) {
        for (uint32_t i = 0u; i < pending.commit_count; ++i) {
            pending_commits[i].committed_tokens = options.mcu_batch_burst->steps_executed;
        }
    }
    pending.done = done;
    return pending;
}

Executor::~Executor() noexcept {
    auto st = executor_shutdown(*this);
    (void)st;
}

uint32_t Executor::verify_batch_row_budget() const noexcept {
    const auto& hooks = config.custom_decode;
    if (hooks.verify_batch_row_budget == nullptr || cpu_moe || value_trace != nullptr) return 0u;
    if (!tp_schedules.empty() || (config.tp != nullptr && config.tp->tp_size > 1u)) {
        const uint32_t tp_size = config.tp != nullptr ? config.tp->tp_size : 1u;
        const auto fg = custom_decode_peer_view(*this);
        const bool fg2_ok = tp_size == 2u &&
                            ((fg.my_inbox != nullptr && fg.peer_inbox != nullptr &&
                              fg.my_flags != nullptr && fg.peer_flags != nullptr) ||
                             (fg.fg4_inbox[0] != nullptr && fg.fg4_inbox[1] != nullptr &&
                              fg.fg4_flags[0] != nullptr && fg.fg4_flags[1] != nullptr &&
                              fg.fg4_seq != nullptr && fg.fg4_aborted != nullptr));
        const bool fg4_ok = hooks.tp4_verify_batch && tp_size == 4u &&
                            config.tp->tp_rank < 4u &&
                            fg.fg4_inbox[0] != nullptr && fg.fg4_inbox[1] != nullptr &&
                            fg.fg4_inbox[2] != nullptr && fg.fg4_inbox[3] != nullptr &&
                            fg.fg4_flags[0] != nullptr && fg.fg4_flags[1] != nullptr &&
                            fg.fg4_flags[2] != nullptr && fg.fg4_flags[3] != nullptr &&
                            fg.fg4_seq != nullptr && fg.fg4_aborted != nullptr;
        if (hooks.tp_whole_program_dispatch == nullptr || (!fg2_ok && !fg4_ok)) return 0u;
    } else if (hooks.whole_program_dispatch == nullptr) {
        return 0u;
    }
    return hooks.verify_batch_row_budget(host_model_state.kv_dtype);
}

Executor::Executor() = default;

Executor::Executor(Executor&& other) noexcept
    : model(other.model),
      cpu_moe(std::move(other.cpu_moe)),
      moe_aux(std::exchange(other.moe_aux, {})),
      sequence_pool(other.sequence_pool),
      gdn_state_pool(other.gdn_state_pool),
      kv_pool(other.kv_pool),
      uses_qsa_state(other.uses_qsa_state),
      uses_ple_conv_state(other.uses_ple_conv_state),
      qsa_state_pool(std::move(other.qsa_state_pool)),
      ple_conv_state_pool(std::move(other.ple_conv_state_pool)),
      state_pools(std::move(other.state_pools)),
      external_input_preparer(std::move(other.external_input_preparer)),
      external_prefix_restore(std::move(other.external_prefix_restore)),
      external_input_stateless(std::move(other.external_input_stateless)),
      external_input_device_preparer(std::move(other.external_input_device_preparer)),
      external_input_device_launcher(std::move(other.external_input_device_launcher)),
      external_input_device_slice_preparer(std::move(other.external_input_device_slice_preparer)),
      external_input_device_row_id_launcher(std::move(other.external_input_device_row_id_launcher)),
      external_input_append_history(std::move(other.external_input_append_history)),
      external_input_mcu_ple_provider(std::move(other.external_input_mcu_ple_provider)),
      external_input_mcu_ple_advance(std::move(other.external_input_mcu_ple_advance)),
      external_input_row_id_stride(other.external_input_row_id_stride),
      external_input_device_slice_bytes(other.external_input_device_slice_bytes),
      external_input_history_tokens(other.external_input_history_tokens),
      after_batch(std::move(other.after_batch)),
      config(other.config),
      batch_context_storage(std::move(other.batch_context_storage)),
      batch_context(nullptr),
      cvec_device(std::exchange(other.cvec_device, {})),
      host_request_staging(other.host_request_staging),
      host_staging_bytes(other.host_staging_bytes),
      host_pending_staging(other.host_pending_staging),
      host_pending_staging_bytes(other.host_pending_staging_bytes),
      host_sampled_staging(other.host_sampled_staging),
      host_sampled_staging_bytes(other.host_sampled_staging_bytes),
      host_status_staging(other.host_status_staging),
      next_submission_id(other.next_submission_id),
      active_submission_id(other.active_submission_id),
      program_set(std::move(other.program_set)),
      program_set_ready(other.program_set_ready),
      direct_only(other.direct_only),
      direct_needs_exl3_workspace(other.direct_needs_exl3_workspace),
      direct_needs_qsa_workspace(other.direct_needs_qsa_workspace),
      direct_external_input_count(other.direct_external_input_count),
      direct_external_output_count(other.direct_external_output_count),
      direct_workspace_bytes(other.direct_workspace_bytes),
      tp_schedules(std::move(other.tp_schedules)),
      tp_segment_graphs(std::move(other.tp_segment_graphs)),
      tp_barrier(other.tp_barrier),
      tp_rank(other.tp_rank),
      execution_status(std::move(other.execution_status)),
      execution_workspace(std::move(other.execution_workspace)),
      host_weight_slots(std::move(other.host_weight_slots)),
      host_weight_table(other.host_weight_table),
       host_parameter_table(other.host_parameter_table),
       host_parameter_slots(std::move(other.host_parameter_slots)),
       host_model_state(other.host_model_state),
      dispatch_staging(other.dispatch_staging),
      dispatch_staging_bytes(other.dispatch_staging_bytes),
      host_dispatch_staging(other.host_dispatch_staging),
      staging_pool(std::move(other.staging_pool)),
      program_staging_meta(std::move(other.program_staging_meta)),
      graph_cache(other.graph_cache),
      dflash_verify_graph_cache(other.dflash_verify_graph_cache),
      batch_graph_cache(other.batch_graph_cache),
      batch_graph_cursor(other.batch_graph_cursor),
      graph_token_bitmask_staging(other.graph_token_bitmask_staging),
      presence_bitsets(other.presence_bitsets),
      presence_bitset_slots(other.presence_bitset_slots),
      presence_bitset_words(other.presence_bitset_words),
      presence_update_device(other.presence_update_device),
      presence_update_capacity(other.presence_update_capacity),
      presence_slot_states(std::move(other.presence_slot_states)),
      host_token_graph_staging(other.host_token_graph_staging),
      host_token_graph_staging_bytes(other.host_token_graph_staging_bytes),
      host_ctx_graph_staging(other.host_ctx_graph_staging),
      graph_failed(other.graph_failed),
      custom_decode_cache(other.custom_decode_cache),
      mcu_mtp_runtime(std::exchange(other.mcu_mtp_runtime, nullptr)),
      input_ids(std::move(other.input_ids)),
      loop_think_state(std::move(other.loop_think_state)),
      loop_think_mask(std::move(other.loop_think_mask)),
      input_hidden(std::move(other.input_hidden)),
      external_input_staging(other.external_input_staging),
      external_input_staging_bytes(other.external_input_staging_bytes),
      external_input_row_ids_staging(other.external_input_row_ids_staging),
      external_input_row_ids_device(other.external_input_row_ids_device),
      external_input_row_ids_staging_bytes(other.external_input_row_ids_staging_bytes),
      external_input_device_slices_staging(other.external_input_device_slices_staging),
      external_input_device_slices_device(other.external_input_device_slices_device),
      external_input_device_slices_staging_bytes(other.external_input_device_slices_staging_bytes),
      input_mask(std::move(other.input_mask)),
      rope_inv_freq(std::move(other.rope_inv_freq)),
      rope_table_stride(other.rope_table_stride),
      rope_table_count(other.rope_table_count),
      output_hidden(std::move(other.output_hidden)),
      logits(std::move(other.logits)),
      sampled_tokens(std::move(other.sampled_tokens)),
      token_hidden(std::move(other.token_hidden)),
      normed_token_hidden(std::move(other.normed_token_hidden)),
      head_screen_codes(std::move(other.head_screen_codes)),
      head_screen_scales(std::move(other.head_screen_scales)),
      head_screen_source(other.head_screen_source),
      head_screen_mode(other.head_screen_mode),
      head_screen_hot(other.head_screen_hot),
      dflash_target_hidden(std::move(other.dflash_target_hidden)),
      stochastic_topk_ids(std::move(other.stochastic_topk_ids)),
      stochastic_topk_logits(std::move(other.stochastic_topk_logits)),
      stochastic_topk_scratch(std::move(other.stochastic_topk_scratch)),
      stochastic_topk_active_counts(std::move(other.stochastic_topk_active_counts)),
      stochastic_topk_partitions(other.stochastic_topk_partitions),
      stochastic_topk_scratch_bytes(other.stochastic_topk_scratch_bytes),
      layer_output_layers(std::move(other.layer_output_layers)),
      layer_output_value_ids(std::move(other.layer_output_value_ids)),
      trace_names(std::move(other.trace_names)),
      trace_value_ids(std::move(other.trace_value_ids)),
      layer_override_value_ids(std::move(other.layer_override_value_ids)),
      layer_override_rows(std::move(other.layer_override_rows)),
      layer_override_hidden(std::move(other.layer_override_hidden)),
      layer_override_host(std::move(other.layer_override_host)),
      completion_signal(other.completion_signal) {
    if (batch_context_storage.device_struct.allocation_base() != nullptr) {
        batch_context = batch_context_storage.device_struct.data<::shelf::runtime::DeviceBatchContext>();
    } else {
        batch_context = nullptr;
    }
    other.batch_context = nullptr;
    other.host_request_staging = nullptr;
    other.host_staging_bytes = 0;
    other.host_pending_staging = nullptr;
    other.host_pending_staging_bytes = 0;
    other.host_sampled_staging = nullptr;
    other.host_sampled_staging_bytes = 0;
    other.host_status_staging = nullptr;
    other.completion_signal = ::shelf::runtime::StreamSignal{};
    other.next_submission_id = 0;
    other.active_submission_id = 0;
    other.program_set = ::shelf::runtime::ProgramSet{};
    other.program_set_ready = false;
    other.direct_only = false;
    other.direct_needs_exl3_workspace = false;
    other.direct_needs_qsa_workspace = false;
    other.direct_external_input_count = 0u;
    other.direct_external_output_count = 0u;
    other.direct_workspace_bytes = 0u;
    other.host_weight_table = nullptr;
    other.host_parameter_table = nullptr;
    other.host_model_state = ::shelf::kernel::ModelDispatchStateView{};
    other.dispatch_staging = nullptr;
    other.dispatch_staging_bytes = 0;
    other.host_dispatch_staging = nullptr;
    other.staging_pool = DispatchStagingPool{};
    other.program_staging_meta.clear();
    other.graph_cache = {};
    other.dflash_verify_graph_cache = {};
    other.batch_graph_cache = {};
    other.batch_graph_cursor = 0;
    other.graph_token_bitmask_staging = nullptr;
    other.presence_bitsets = nullptr;
    other.presence_bitset_slots = 0u;
    other.presence_bitset_words = 0u;
    other.presence_update_device = nullptr;
    other.presence_update_capacity = 0u;
    other.presence_slot_states.clear();
    other.host_token_graph_staging = nullptr;
    other.host_token_graph_staging_bytes = 0;
    other.host_ctx_graph_staging = nullptr;
    other.graph_failed = false;
    other.custom_decode_cache = nullptr;
    other.execution_status = gpu::Tensor{};
    other.execution_workspace = gpu::Tensor{};
    other.model = RuntimeModelView{};
    other.sequence_pool = nullptr;
    other.gdn_state_pool = nullptr;
    other.kv_pool = nullptr;
    other.batch_context_storage = ::shelf::runtime::DeviceBatchContextStorage{};
    other.input_ids = gpu::Tensor{};
    other.loop_think_state = gpu::Tensor{};
    other.loop_think_mask = gpu::Tensor{};
    other.input_hidden = gpu::Tensor{};
    other.external_input_staging = nullptr;
    other.external_input_staging_bytes = 0;
    other.external_input_row_ids_staging = nullptr;
    other.external_input_row_ids_device = nullptr;
    other.external_input_row_ids_staging_bytes = 0;
    other.external_input_device_slices_staging = nullptr;
    other.external_input_device_slices_device = nullptr;
    other.external_input_device_slices_staging_bytes = 0;
    other.external_input_row_id_stride = 0u;
    other.external_input_device_slice_bytes = 0u;
    other.input_mask = gpu::Tensor{};
    other.rope_inv_freq = gpu::Tensor{};
    other.output_hidden = gpu::Tensor{};
    other.logits = gpu::Tensor{};
    other.sampled_tokens = gpu::Tensor{};
    other.token_hidden = gpu::Tensor{};
    other.normed_token_hidden = gpu::Tensor{};
    other.head_screen_codes = gpu::Tensor{};
    other.head_screen_scales = gpu::Tensor{};
    other.head_screen_source = nullptr;
    other.head_screen_mode = ::shelf::kernel::HeadScreenMode::Off;
    other.head_screen_hot = 0;
    other.dflash_target_hidden = {};
    other.stochastic_topk_ids = gpu::Tensor{};
    other.stochastic_topk_logits = gpu::Tensor{};
    other.stochastic_topk_scratch = gpu::Tensor{};
    other.stochastic_topk_active_counts = gpu::Tensor{};
    other.stochastic_topk_partitions = 0;
    other.stochastic_topk_scratch_bytes = 0;
}

Executor& Executor::operator=(Executor&& other) noexcept {
    if (this != &other) {
        auto st = executor_shutdown(*this);
        (void)st;
        model = other.model;
        cpu_moe = std::move(other.cpu_moe);
        moe_aux = std::exchange(other.moe_aux, {});
        sequence_pool = other.sequence_pool;
        gdn_state_pool = other.gdn_state_pool;
        kv_pool = other.kv_pool;
        uses_qsa_state = other.uses_qsa_state;
        uses_ple_conv_state = other.uses_ple_conv_state;
        qsa_state_pool = std::move(other.qsa_state_pool);
        ple_conv_state_pool = std::move(other.ple_conv_state_pool);
        state_pools = std::move(other.state_pools);
        external_input_preparer = std::move(other.external_input_preparer);
        external_prefix_restore = std::move(other.external_prefix_restore);
        after_batch = std::move(other.after_batch);
        external_input_stateless = std::move(other.external_input_stateless);
        external_input_device_preparer = std::move(other.external_input_device_preparer);
        external_input_device_launcher = std::move(other.external_input_device_launcher);
        external_input_device_slice_preparer = std::move(other.external_input_device_slice_preparer);
        external_input_device_row_id_launcher = std::move(other.external_input_device_row_id_launcher);
        external_input_append_history = std::move(other.external_input_append_history);
        external_input_mcu_ple_provider = std::move(other.external_input_mcu_ple_provider);
        external_input_mcu_ple_advance = std::move(other.external_input_mcu_ple_advance);
        external_input_row_id_stride = other.external_input_row_id_stride;
        external_input_device_slice_bytes = other.external_input_device_slice_bytes;
        external_input_history_tokens = other.external_input_history_tokens;
        config = other.config;
        cvec_device = std::exchange(other.cvec_device, {});
        batch_context_storage = std::move(other.batch_context_storage);
        if (batch_context_storage.device_struct.allocation_base() != nullptr) {
            batch_context = batch_context_storage.device_struct.data<::shelf::runtime::DeviceBatchContext>();
        } else {
            batch_context = nullptr;
        }
        host_request_staging = other.host_request_staging;
        host_staging_bytes = other.host_staging_bytes;
        other.host_request_staging = nullptr;
        other.host_staging_bytes = 0;
        host_pending_staging = other.host_pending_staging;
        host_pending_staging_bytes = other.host_pending_staging_bytes;
        other.host_pending_staging = nullptr;
        other.host_pending_staging_bytes = 0;
        host_sampled_staging = other.host_sampled_staging;
        host_sampled_staging_bytes = other.host_sampled_staging_bytes;
        other.host_sampled_staging = nullptr;
        other.host_sampled_staging_bytes = 0;
        host_status_staging = other.host_status_staging;
        other.host_status_staging = nullptr;
        completion_signal = other.completion_signal;
        other.completion_signal = ::shelf::runtime::StreamSignal{};
        next_submission_id = other.next_submission_id;
        active_submission_id = other.active_submission_id;
        program_set = std::move(other.program_set);
        program_set_ready = other.program_set_ready;
        direct_only = other.direct_only;
        direct_needs_exl3_workspace = other.direct_needs_exl3_workspace;
        direct_needs_qsa_workspace = other.direct_needs_qsa_workspace;
        direct_external_input_count = other.direct_external_input_count;
        direct_external_output_count = other.direct_external_output_count;
        direct_workspace_bytes = other.direct_workspace_bytes;
        tp_schedules = std::move(other.tp_schedules);
        other.tp_schedules.clear();
        tp_segment_graphs = std::move(other.tp_segment_graphs);
        other.tp_segment_graphs.clear();
        tp_barrier = other.tp_barrier;
        other.tp_barrier = nullptr;
        tp_rank = other.tp_rank;
        other.tp_rank = 0;
        host_weight_slots = std::move(other.host_weight_slots);
        host_weight_table = other.host_weight_table;
        other.host_weight_table = nullptr;
        host_parameter_table = other.host_parameter_table;
        other.host_parameter_table = nullptr;
        host_parameter_slots = std::move(other.host_parameter_slots);
        host_model_state = other.host_model_state;
        dispatch_staging = other.dispatch_staging;
        other.dispatch_staging = nullptr;
        dispatch_staging_bytes = other.dispatch_staging_bytes;
        other.dispatch_staging_bytes = 0;
        host_dispatch_staging = other.host_dispatch_staging;
        other.host_dispatch_staging = nullptr;
        staging_pool = std::move(other.staging_pool);
        other.staging_pool = DispatchStagingPool{};
        program_staging_meta = std::move(other.program_staging_meta);
        other.program_staging_meta.clear();
        graph_cache = other.graph_cache;
        dflash_verify_graph_cache = other.dflash_verify_graph_cache;
        batch_graph_cache = other.batch_graph_cache;
        batch_graph_cursor = other.batch_graph_cursor;
        graph_token_bitmask_staging = other.graph_token_bitmask_staging;
        presence_bitsets = other.presence_bitsets;
        presence_bitset_slots = other.presence_bitset_slots;
        presence_bitset_words = other.presence_bitset_words;
        presence_update_device = other.presence_update_device;
        presence_update_capacity = other.presence_update_capacity;
        presence_slot_states = std::move(other.presence_slot_states);
        host_token_graph_staging = other.host_token_graph_staging;
        host_token_graph_staging_bytes = other.host_token_graph_staging_bytes;
        host_ctx_graph_staging = other.host_ctx_graph_staging;
        graph_failed = other.graph_failed;
        custom_decode_cache = other.custom_decode_cache;
        mcu_mtp_runtime = std::exchange(other.mcu_mtp_runtime, nullptr);
        other.custom_decode_cache = nullptr;
        execution_status = std::move(other.execution_status);
        execution_workspace = std::move(other.execution_workspace);
        input_ids = std::move(other.input_ids);
        loop_think_state = std::move(other.loop_think_state);
        loop_think_mask = std::move(other.loop_think_mask);
        input_hidden = std::move(other.input_hidden);
        external_input_staging = other.external_input_staging;
        external_input_staging_bytes = other.external_input_staging_bytes;
        other.external_input_staging = nullptr;
        other.external_input_staging_bytes = 0;
        external_input_row_ids_staging = other.external_input_row_ids_staging;
        external_input_row_ids_device = other.external_input_row_ids_device;
        external_input_row_ids_staging_bytes = other.external_input_row_ids_staging_bytes;
        other.external_input_row_ids_staging = nullptr;
        other.external_input_row_ids_device = nullptr;
        other.external_input_row_ids_staging_bytes = 0;
        external_input_device_slices_staging = other.external_input_device_slices_staging;
        external_input_device_slices_device = other.external_input_device_slices_device;
        external_input_device_slices_staging_bytes = other.external_input_device_slices_staging_bytes;
        other.external_input_device_slices_staging = nullptr;
        other.external_input_device_slices_device = nullptr;
        other.external_input_device_slices_staging_bytes = 0;
        input_mask = std::move(other.input_mask);
        rope_inv_freq = std::move(other.rope_inv_freq);
        rope_table_stride = other.rope_table_stride;
        rope_table_count = other.rope_table_count;
        output_hidden = std::move(other.output_hidden);
        logits = std::move(other.logits);
        sampled_tokens = std::move(other.sampled_tokens);
        token_hidden = std::move(other.token_hidden);
        normed_token_hidden = std::move(other.normed_token_hidden);
        head_screen_codes = std::move(other.head_screen_codes);
        head_screen_scales = std::move(other.head_screen_scales);
        head_screen_source = other.head_screen_source;
        head_screen_mode = other.head_screen_mode;
        head_screen_hot = other.head_screen_hot;
        dflash_target_hidden = std::move(other.dflash_target_hidden);
        stochastic_topk_ids = std::move(other.stochastic_topk_ids);
        stochastic_topk_logits = std::move(other.stochastic_topk_logits);
        stochastic_topk_scratch = std::move(other.stochastic_topk_scratch);
        stochastic_topk_active_counts = std::move(other.stochastic_topk_active_counts);
        stochastic_topk_partitions = other.stochastic_topk_partitions;
        stochastic_topk_scratch_bytes = other.stochastic_topk_scratch_bytes;
        layer_output_layers = std::move(other.layer_output_layers);
        layer_output_value_ids = std::move(other.layer_output_value_ids);
        trace_names = std::move(other.trace_names);
        trace_value_ids = std::move(other.trace_value_ids);
        layer_override_value_ids = std::move(other.layer_override_value_ids);
        layer_override_rows = std::move(other.layer_override_rows);
        layer_override_hidden = std::move(other.layer_override_hidden);
        layer_override_host = std::move(other.layer_override_host);
        other.batch_context = nullptr;
        other.host_request_staging = nullptr;
        other.host_staging_bytes = 0;
        other.host_pending_staging = nullptr;
        other.host_pending_staging_bytes = 0;
        other.next_submission_id = 0;
        other.active_submission_id = 0;
        other.program_set = ::shelf::runtime::ProgramSet{};
        other.program_set_ready = false;
        other.direct_only = false;
        other.direct_needs_exl3_workspace = false;
        other.direct_needs_qsa_workspace = false;
        other.direct_external_input_count = 0u;
        other.direct_external_output_count = 0u;
        other.direct_workspace_bytes = 0u;
        other.host_weight_table = nullptr;
        other.host_parameter_table = nullptr;
        other.host_model_state = ::shelf::kernel::ModelDispatchStateView{};
        other.dispatch_staging = nullptr;
        other.dispatch_staging_bytes = 0;
        other.host_dispatch_staging = nullptr;
        other.graph_cache = {};
        other.dflash_verify_graph_cache = {};
        other.batch_graph_cache = {};
        other.batch_graph_cursor = 0;
        other.graph_token_bitmask_staging = nullptr;
        other.presence_bitsets = nullptr;
        other.presence_bitset_slots = 0u;
        other.presence_bitset_words = 0u;
        other.presence_update_device = nullptr;
        other.presence_update_capacity = 0u;
        other.presence_slot_states.clear();
        other.host_token_graph_staging = nullptr;
        other.host_token_graph_staging_bytes = 0;
        other.host_ctx_graph_staging = nullptr;
        other.graph_failed = false;
        other.execution_status = gpu::Tensor{};
        other.execution_workspace = gpu::Tensor{};
        other.model = RuntimeModelView{};
        other.sequence_pool = nullptr;
        other.gdn_state_pool = nullptr;
        other.kv_pool = nullptr;
        other.uses_qsa_state = false;
        other.uses_ple_conv_state = false;
        other.qsa_state_pool.reset();
        other.ple_conv_state_pool.reset();
        other.external_input_preparer = nullptr;
        other.external_prefix_restore = nullptr;
        other.after_batch = nullptr;
        other.external_input_stateless = nullptr;
        other.external_input_device_preparer = nullptr;
        other.external_input_device_launcher = nullptr;
        other.external_input_device_slice_preparer = nullptr;
        other.external_input_device_row_id_launcher = nullptr;
        other.external_input_append_history = nullptr;
        other.external_input_mcu_ple_provider = nullptr;
        other.external_input_mcu_ple_advance = nullptr;
        other.external_input_row_id_stride = 0u;
        other.external_input_device_slice_bytes = 0u;
        other.batch_context_storage = ::shelf::runtime::DeviceBatchContextStorage{};
        other.input_ids = gpu::Tensor{};
        other.loop_think_state = gpu::Tensor{};
        other.loop_think_mask = gpu::Tensor{};
        other.input_hidden = gpu::Tensor{};
    other.input_mask = gpu::Tensor{};
        other.rope_inv_freq = gpu::Tensor{};
        other.output_hidden = gpu::Tensor{};
        other.logits = gpu::Tensor{};
        other.sampled_tokens = gpu::Tensor{};
        other.token_hidden = gpu::Tensor{};
        other.normed_token_hidden = gpu::Tensor{};
        other.head_screen_codes = gpu::Tensor{};
        other.head_screen_scales = gpu::Tensor{};
        other.head_screen_source = nullptr;
        other.head_screen_mode = ::shelf::kernel::HeadScreenMode::Off;
        other.head_screen_hot = 0;
        other.dflash_target_hidden = {};
        other.stochastic_topk_ids = gpu::Tensor{};
        other.stochastic_topk_logits = gpu::Tensor{};
        other.stochastic_topk_scratch = gpu::Tensor{};
        other.stochastic_topk_active_counts = gpu::Tensor{};
        other.stochastic_topk_partitions = 0;
        other.stochastic_topk_scratch_bytes = 0;
    }
    return *this;
}

bool Executor::is_shutdown() const noexcept {
    return host_request_staging == nullptr && host_pending_staging == nullptr &&
           batch_context == nullptr && graph_token_bitmask_staging == nullptr &&
           presence_bitsets == nullptr && presence_update_device == nullptr &&
           batch_context_storage.device_struct.allocation_base() == nullptr &&
           cvec_device.d_dirs == nullptr && cvec_device.d_scales == nullptr;
}

Status executor_clear_graphs(Executor& ex) noexcept {
    Status first_error = Status::make_ok();
#ifdef SHELF_HIP_GRAPH
    auto clear_slots = [&](auto& slots) {
        for (auto& slot : slots) {
            if (slot.valid) {
                hipError_t err = hipGraphExecDestroy(slot.exec);
                if (err != hipSuccess && first_error.ok()) {
                    first_error = Status::hip_error("hipGraphExecDestroy", hipGetErrorString(err),
                                                    __FILE__, __LINE__);
                }
            }
            slot = {};
        }
    };
    clear_slots(ex.graph_cache);
    clear_slots(ex.dflash_verify_graph_cache);
    clear_slots(ex.batch_graph_cache);
    ex.batch_graph_cursor = 0;
    ex.graph_failed = false;
    for (auto& cache : ex.tp_segment_graphs) {
        clear_slots(cache.slots);
        clear_slots(cache.whole_slots);
        cache.whole_cursor = 0;
        cache.whole_failed = false;
        cache.run_key = {};
        cache.stable_runs = 0;
        cache.capture_progress = 0;
        cache.capture_allowed = false;
    }
#endif
    if (ex.custom_decode_cache != nullptr) {
        if (ex.config.custom_decode.destroy_cache != nullptr) {
            const Status cache_st = ex.config.custom_decode.destroy_cache(ex.custom_decode_cache);
            if (first_error.ok() && !cache_st.ok()) {
                first_error = cache_st;
            }
        }
        ex.custom_decode_cache = nullptr;
    }
    return first_error;
}

Status executor_shutdown(Executor& ex) noexcept {
    Status first_error = ex.release_resident_decode();
    if (!first_error.ok()) return first_error;
    if (ex.cpu_moe) {
        const Status stopped = ex.cpu_moe->shutdown();
        if (first_error.ok()) first_error = stopped;
    }
    ex.cpu_moe.reset();
    if (ex.mcu_mtp_runtime != nullptr && ex.config.destroy_mcu_mtp != nullptr) {
        const Status st = ex.config.destroy_mcu_mtp(std::exchange(ex.mcu_mtp_runtime, nullptr));
        if (first_error.ok()) first_error = st;
    }
    const Status aux_status = ::shelf::execution::shutdown_moe_aux_streams(ex.moe_aux);
    if (first_error.ok()) first_error = aux_status;
    if (ex.host_sampled_staging != nullptr) {
        hipError_t err = hipHostFree(ex.host_sampled_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree host_sampled_staging",
                                             hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.host_sampled_staging = nullptr;
        ex.host_sampled_staging_bytes = 0;
    } else {
        ex.host_sampled_staging_bytes = 0;
    }
    {
        const Status sig_st =
            ::shelf::runtime::stream_signal_free(ex.completion_signal);
        if (!sig_st.ok() && first_error.ok()) first_error = sig_st;
        ex.completion_signal = ::shelf::runtime::StreamSignal{};
    }
    if (ex.host_status_staging != nullptr) {
        const hipError_t err = hipHostFree(ex.host_status_staging);
        if (err != hipSuccess && first_error.ok()) {
            first_error = Status::hip_error("hipHostFree host_status_staging",
                                            hipGetErrorString(err), __FILE__,
                                            __LINE__);
        }
        ex.host_status_staging = nullptr;
    }
    if (ex.host_weight_table != nullptr) {
        hipError_t err = hipFree(ex.host_weight_table);
        ex.host_weight_table = nullptr;
        if (first_error.ok() && err != hipSuccess)
            first_error = Status::hip_error("hipFree host_weight_table",
                                            hipGetErrorString(err), __FILE__, __LINE__);
    }
    if (ex.host_parameter_table != nullptr) {
        hipError_t err = hipFree(ex.host_parameter_table);
        ex.host_parameter_table = nullptr;
        if (first_error.ok() && err != hipSuccess)
            first_error = Status::hip_error("hipFree host_parameter_table",
                                            hipGetErrorString(err), __FILE__, __LINE__);
    }
    if (ex.dispatch_staging != nullptr) {
        hipError_t err = hipFree(ex.dispatch_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipFree dispatch_staging",
                                            hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.dispatch_staging = nullptr;
        ex.dispatch_staging_bytes = 0;
    } else {
        ex.dispatch_staging_bytes = 0;
    }
    if (ex.host_dispatch_staging != nullptr) {
        hipError_t err = hipHostFree(ex.host_dispatch_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree host_dispatch_staging",
                                            hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.host_dispatch_staging = nullptr;
    }
    if (ex.staging_pool.device != nullptr) {
        hipError_t err = hipFree(ex.staging_pool.device);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipFree staging_pool",
                                             hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.staging_pool.device = nullptr;
        ex.staging_pool.pool_bytes = 0;
    }
    const Status graphs = executor_clear_graphs(ex);
    if (first_error.ok()) first_error = graphs;
    ex.tp_segment_graphs.clear();
    if (ex.graph_token_bitmask_staging != nullptr) {
        const hipError_t err = hipFree(ex.graph_token_bitmask_staging);
        if (first_error.ok() && err != hipSuccess)
            first_error = Status::hip_error("hipFree graph_token_bitmask_staging", hipGetErrorString(err), __FILE__, __LINE__);
        ex.graph_token_bitmask_staging = nullptr;
    }
    if (ex.presence_bitsets != nullptr) {
        const hipError_t err = hipFree(ex.presence_bitsets);
        if (first_error.ok() && err != hipSuccess)
            first_error = Status::hip_error("hipFree presence_bitsets", hipGetErrorString(err), __FILE__, __LINE__);
        ex.presence_bitsets = nullptr;
    }
    ex.presence_bitset_slots = 0u;
    ex.presence_bitset_words = 0u;
    ex.presence_slot_states.clear();
    if (ex.presence_update_device != nullptr) {
        const hipError_t err = hipFree(ex.presence_update_device);
        if (first_error.ok() && err != hipSuccess)
            first_error = Status::hip_error("hipFree presence_update_device", hipGetErrorString(err), __FILE__, __LINE__);
        ex.presence_update_device = nullptr;
    }
    ex.presence_update_capacity = 0u;
    if (ex.host_token_graph_staging != nullptr) {
        hipError_t err = hipHostFree(ex.host_token_graph_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree host_token_graph_staging",
                                             hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.host_token_graph_staging = nullptr;
        ex.host_token_graph_staging_bytes = 0;
    }
    if (ex.host_ctx_graph_staging != nullptr) {
        hipError_t err = hipHostFree(ex.host_ctx_graph_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree host_ctx_graph_staging",
                                             hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.host_ctx_graph_staging = nullptr;
    }
    for (auto& meta : ex.program_staging_meta) {
        if (meta.device_bytes > 0) {
            void* base = meta.ranges != nullptr ? meta.ranges : meta.states;
            hipError_t err = hipFree(base);
            if (first_error.ok() && err != hipSuccess) {
                first_error = Status::hip_error("hipFree program_staging_meta",
                                                 hipGetErrorString(err), __FILE__, __LINE__);
            }
            meta = ProgramStagingMeta{};
        }
    }
    ex.program_staging_meta.clear();
    if (ex.program_set_ready) {
        ex.program_set_ready = false;
    }
    ex.direct_only = false;
    ex.direct_needs_exl3_workspace = false;
    ex.direct_needs_qsa_workspace = false;
    ex.direct_external_input_count = 0u;
    ex.direct_external_output_count = 0u;
    ex.direct_workspace_bytes = 0u;
    ex.config.direct_forward = {};
    if (ex.host_request_staging != nullptr) {
        hipError_t err = hipHostFree(ex.host_request_staging);
        if (err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree host_request_staging", hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.host_request_staging = nullptr;
        ex.host_staging_bytes = 0;
    } else {
        ex.host_staging_bytes = 0;
    }
    if (ex.host_pending_staging != nullptr) {
        hipError_t err = hipHostFree(ex.host_pending_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree host_pending_staging", hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.host_pending_staging = nullptr;
        ex.host_pending_staging_bytes = 0;
    } else {
        ex.host_pending_staging_bytes = 0;
    }
    {
        Status st = ::shelf::runtime::destroy_device_batch_context(ex.batch_context_storage);
        if (first_error.ok() && !st.ok()) {
            first_error = st;
        }
        ex.batch_context = nullptr;
    }
    {
        Status st = ::shelf::cvec::destroy_device_table(ex.cvec_device);
        if (first_error.ok() && !st.ok()) {
            first_error = st;
        }
    }
    ex.sampled_tokens = gpu::Tensor{};
    ex.logits = gpu::Tensor{};
    ex.output_hidden = gpu::Tensor{};
    ex.token_hidden = gpu::Tensor{};
    ex.normed_token_hidden = gpu::Tensor{};
    ex.head_screen_codes = gpu::Tensor{};
    ex.head_screen_scales = gpu::Tensor{};
    ex.head_screen_source = nullptr;
    ex.head_screen_mode = ::shelf::kernel::HeadScreenMode::Off;
    ex.head_screen_hot = 0;
    for (auto& tap : ex.dflash_target_hidden) tap = gpu::Tensor{};
    ex.loop_think_state = gpu::Tensor{};
    ex.loop_think_mask = gpu::Tensor{};
    ex.input_ids = gpu::Tensor{};
    ex.input_hidden = gpu::Tensor{};
    if (ex.external_input_staging != nullptr) {
        const hipError_t err = hipHostFree(ex.external_input_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree external input staging",
                                            hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.external_input_staging = nullptr;
        ex.external_input_staging_bytes = 0;
    }
    if (ex.external_input_row_ids_staging != nullptr) {
        const hipError_t err = hipHostFree(ex.external_input_row_ids_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree external input row id staging",
                                            hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.external_input_row_ids_staging = nullptr;
        ex.external_input_row_ids_device = nullptr;
        ex.external_input_row_ids_staging_bytes = 0;
    }
    if (ex.external_input_device_slices_staging != nullptr) {
        const hipError_t err = hipHostFree(ex.external_input_device_slices_staging);
        if (first_error.ok() && err != hipSuccess) {
            first_error = Status::hip_error("hipHostFree external input device slice staging",
                                            hipGetErrorString(err), __FILE__, __LINE__);
        }
        ex.external_input_device_slices_staging = nullptr;
        ex.external_input_device_slices_device = nullptr;
        ex.external_input_device_slices_staging_bytes = 0;
    }
    ex.input_mask = gpu::Tensor{};
    ex.rope_inv_freq = gpu::Tensor{};
    ex.model = RuntimeModelView{};
    ex.sequence_pool = nullptr;
    ex.gdn_state_pool = nullptr;
    ex.kv_pool = nullptr;
    (void)ex.state_pools.shutdown();
    ex.qsa_state_pool.reset();
    ex.ple_conv_state_pool.reset();
    ex.external_input_preparer = nullptr;
    ex.external_prefix_restore = nullptr;
    ex.external_input_stateless = nullptr;
    ex.external_input_device_preparer = nullptr;
    ex.external_input_device_launcher = nullptr;
    ex.external_input_device_slice_preparer = nullptr;
    ex.external_input_device_row_id_launcher = nullptr;
    ex.external_input_append_history = nullptr;
    ex.external_input_mcu_ple_provider = nullptr;
    ex.external_input_mcu_ple_advance = nullptr;
    ex.external_input_row_id_stride = 0u;
    ex.external_input_device_slice_bytes = 0u;
    ex.host_model_state = ::shelf::kernel::ModelDispatchStateView{};
    ex.execution_status = gpu::Tensor{};
    ex.execution_workspace = gpu::Tensor{};
    return first_error;
}

PendingBatch::~PendingBatch() noexcept {
    destroy();
}

PendingBatch::PendingBatch(PendingBatch&& other) noexcept
    : done(other.done),
      output(std::move(other.output)),
      commits(other.commits),
      commit_count(other.commit_count),
      submission_id(other.submission_id),
      generation(other.generation),
      staging_slot(other.staging_slot) {
    other.done = nullptr;
    other.commits = nullptr;
    other.commit_count = 0;
    other.submission_id = 0;
    other.generation = 0;
    other.staging_slot = 0;
}

PendingBatch& PendingBatch::operator=(PendingBatch&& other) noexcept {
    if (this != &other) {
        destroy();
        done = other.done;
        output = std::move(other.output);
        commits = other.commits;
        commit_count = other.commit_count;
        submission_id = other.submission_id;
        generation = other.generation;
        staging_slot = other.staging_slot;
        other.done = nullptr;
        other.commits = nullptr;
        other.commit_count = 0;
        other.submission_id = 0;
        other.generation = 0;
        other.staging_slot = 0;
    }
    return *this;
}

void PendingBatch::destroy() noexcept {
    if (done != nullptr) {
        shelf::gpu::discard_cleanup_result(hipEventSynchronize(done));
        for (uint32_t i = 0; i < commit_count; ++i) {
            poison_if_current(commits[i].sequence, commits[i].handle);
        }
        shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
    }
    done = nullptr;
    commits = nullptr;
    commit_count = 0;
    submission_id = 0;
    output = BatchExecutionOutput{};
}

std::vector<LayerOverrideSource> read_layer_override_sources(uint32_t) {
    return {};
}

bool program_needs_exl3_workspace(const ::shelf::runtime::Program& program) noexcept {
    for (const ::shelf::runtime::DispatchBinding& binding : program.dispatches) {
        if (binding.kernel_id == ::shelf::runtime::KernelId::LINEAR_EXL3_INT8) return true;
    }
    return false;
}

struct LoweredStateRequirements {
    bool needs_qsa = false;
    bool needs_ple_conv = false;
    uint32_t qsa_layers = 0;
    uint32_t ple_conv_layers = 0;
};

LoweredStateRequirements collect_lowered_state_requirements(
    const ::shelf::runtime::ProgramSet& set) noexcept {
    LoweredStateRequirements out{};
    for (const auto& prog : set.programs) {
        for (const auto& binding : prog.dispatches) {
            if (binding.kernel_id == ::shelf::runtime::KernelId::QSA_KEY_CACHE ||
                binding.kernel_id == ::shelf::runtime::KernelId::QSA_SELECT)
                out.needs_qsa = true;
            if (binding.kernel_id == ::shelf::runtime::KernelId::PLE_CONV)
                out.needs_ple_conv = true;
        }
        for (const auto& state : prog.states) {
            if (state.kind == ::shelf::runtime::PrimitiveStateKind::QSA_KEY_STATE)
                out.qsa_layers = std::max(out.qsa_layers, state.state_index + 1u);
            if (state.kind == ::shelf::runtime::PrimitiveStateKind::PLE_CONV_STATE)
                out.ple_conv_layers =
                    std::max(out.ple_conv_layers, state.state_index + 1u);
        }
    }
    return out;
}

bool program_needs_qsa_workspace(const ::shelf::runtime::Program& program) noexcept {
    for (const ::shelf::runtime::DispatchBinding& binding : program.dispatches) {
        if (binding.kernel_id == ::shelf::runtime::KernelId::QSA_SELECT) return true;
    }
    return false;
}

bool program_set_needs_qsa_workspace(const ::shelf::runtime::ProgramSet& programs) noexcept {
    for (const ::shelf::runtime::Program& prog : programs.programs) {
        if (program_needs_qsa_workspace(prog)) return true;
    }
    return false;
}

bool program_set_needs_exl3_workspace(const ::shelf::runtime::ProgramSet& programs) noexcept {
    for (const ::shelf::runtime::Program& prog : programs.programs) {
        if (program_needs_exl3_workspace(prog)) return true;
    }
    return false;
}

static void add_arena_alloc(std::size_t& total, std::size_t bytes, std::size_t alignment) noexcept {
    if (bytes == 0u) return;
    const auto limit = std::numeric_limits<std::size_t>::max();
    if (total > limit - (alignment - 1u) || bytes > limit - total - (alignment - 1u)) {
        total = limit;
    } else {
        total += (alignment - 1u) + bytes;
    }
}

Result<ExecutorPlan> plan_executor(
    ExecutorModelInput&& input,
    uint32_t max_sequences,
    const ExecutorConfig& config) {

    if (config.max_batch_rows == 0 || config.max_scheduled_requests == 0) {
        return Status::invalid_argument(
            "max_batch_rows and max_scheduled_requests must be > 0",
            __FILE__, __LINE__);
    }
    if (input.model.geometry.hidden_size == 0u || input.model.geometry.vocab_size == 0u ||
        input.model.geometry.num_layers == 0u) {
        return Status::invalid_argument("model geometry must be resolved", __FILE__, __LINE__);
    }
    if (config.target_hidden_tap_count > kMaxTargetHiddenTaps) {
        return Status::invalid_argument(
            "target hidden tap count exceeds capacity", __FILE__, __LINE__);
    }
    const bool direct_only =
        config.direct_forward.active() && input.lowered.graph.nodes.empty();
    const std::size_t ext_in_count =
        direct_only ? config.direct_forward.plan_spec.external_input_count
                    : input.lowered.graph.external_inputs.size();
    const std::size_t ext_out_count =
        direct_only ? config.direct_forward.plan_spec.external_output_count
                    : input.lowered.graph.external_outputs.size();
    if (ext_in_count > 2u && config.external_mask_bytes == 0u) {
        return Status::invalid_argument(
            "third external input needs external_mask_bytes", __FILE__, __LINE__);
    }

    const uint32_t rope_dim = config.rope.rotary_dim;
    if (rope_dim < 2u || rope_dim > 256u || (rope_dim & 1u) != 0u) {
        return Status::invalid_argument("unsupported RoPE dimension", __FILE__, __LINE__);
    }
    const uint32_t rope_half = rope_dim / 2u;
    const uint32_t rope_table_count = config.rope_profiles.empty()
        ? 1u : static_cast<uint32_t>(config.rope_profiles.size());
    for (uint32_t i = 0; i < rope_table_count; ++i) {
        const auto& profile = config.rope_profiles.empty()
            ? config.rope_profile : config.rope_profiles[i];
        if (profile.rotary_dim != 0u && profile.rotary_dim != rope_dim) {
            return Status::invalid_argument("RoPE table dimension mismatch", __FILE__, __LINE__);
        }
        if (profile.type == EffectiveRopeProfile::Type::NtkAlpha) {
            if (!(profile.alpha > 0.0) || rope_dim <= 2u) {
                return Status::invalid_argument("invalid NTK-alpha RoPE profile", __FILE__, __LINE__);
            }
        }
        if (profile.float32_frequencies &&
            profile.type == EffectiveRopeProfile::Type::Yarn && profile.truncate) {
            return Status::invalid_argument("float32 YaRN requires non-truncated ramp", __FILE__, __LINE__);
        }
    }

    const std::size_t H = input.model.geometry.hidden_size;
    const std::size_t V = input.model.geometry.vocab_size;
    std::size_t logits_width = V;
    if (direct_only) {
        if (config.direct_forward.plan_spec.logits_width > logits_width) {
            logits_width = config.direct_forward.plan_spec.logits_width;
        }
    } else if (input.lowered.graph.external_outputs.size() >= 2u) {
        const std::uint32_t eo_width =
            input.lowered.graph.value_features(input.lowered.graph.external_outputs[1]);
        if (eo_width > logits_width) logits_width = eo_width;
    }
    const uint32_t N = config.max_batch_rows;
    const uint32_t R = config.max_scheduled_requests;
    uint32_t Npad = N;
    {
        auto br = ::shelf::runtime::resolve_row_bucket(N);
        if (br.ok()) {
            const uint32_t lim = ::shelf::runtime::row_bucket_limit(br.value());
            if (lim > Npad) Npad = lim;
        }
    }
    uint32_t MO = config.max_scheduled_output_rows > R
                      ? config.max_scheduled_output_rows
                      : R;
    if (MO > N) MO = N;

    ExecutorPlan plan;
    plan.config = config;
    plan.config.max_scheduled_output_rows = MO;
    plan.model = input.model;
    plan.max_batch_rows = N;
    plan.max_batch_rows_padded = Npad;
    plan.max_scheduled_requests = R;
    plan.max_scheduled_output_rows = MO;
    plan.logits_width = logits_width;
    plan.external_input_count = ext_in_count;
    plan.external_output_count = ext_out_count;
    plan.direct_only = direct_only;
    plan.external_hidden_width =
        config.external_hidden_width != 0u ? config.external_hidden_width : H;
    plan.normed_token_hidden_width =
        config.normed_token_hidden_width != 0u ? config.normed_token_hidden_width : H;
    plan.rope_half = rope_half;
    plan.rope_table_count = rope_table_count;
    plan.uses_qsa_state = input.uses_qsa_state;
    plan.qsa_layers = input.qsa_layers;
    plan.qsa_head_dim = input.qsa_head_dim;
    plan.qsa_max_blocks = input.qsa_max_blocks;
    plan.qsa_compress_ratio = input.qsa_compress_ratio;
    plan.uses_ple_conv_state = input.uses_ple_conv_state;
    plan.ple_conv_layers = input.ple_conv_layers;
    plan.ple_conv_channels = input.ple_conv_channels;
    plan.max_sequences = max_sequences;

    if ((plan.uses_qsa_state || plan.uses_ple_conv_state) && max_sequences == 0u) {
        return Status::invalid_argument("max_sequences must be > 0 for executor state pools",
                                        __FILE__, __LINE__);
    }

    auto& lowered = input.lowered;
    for (auto& ov : input.layer_overrides) {
        for (const auto& lv : lowered.layer_input_values) {
            if (lv.first == ov.layer) {
                plan.layer_override_value_ids.push_back(lv.second.id);
                plan.layer_override_rows.push_back(ov.rows);
                plan.layer_override_hidden.push_back(ov.hidden);
                plan.layer_override_host.push_back(std::move(ov.host));
                break;
            }
        }
    }
    for (const auto& lv : lowered.layer_output_values) {
        plan.layer_output_layers.push_back(lv.first);
        plan.layer_output_value_ids.push_back(lv.second.id);
    }
    for (const auto& lv : lowered.trace_values) {
        plan.trace_names.push_back(lv.first);
        plan.trace_value_ids.push_back(lv.second.id);
    }
    plan.host_weight_slots = std::move(lowered.weights);
    plan.host_parameter_slots = std::move(lowered.parameters);
    ::shelf::runtime::PrimitiveGraph lowered_graph = std::move(lowered.graph);
    ::shelf::runtime::WeightTableView weight_view{
        plan.host_weight_slots.data(), plan.host_weight_slots.size()};
    ::shelf::runtime::StaticParameterTableView pview{
        plan.host_parameter_slots.data(), plan.host_parameter_slots.size()};

    std::size_t max_workspace_bytes = config.direct_forward.plan_spec.workspace_bytes;
    uint64_t max_staging_bytes = 0;
    bool exl3_workspace = config.direct_forward.plan_spec.needs_exl3_workspace;
    bool qsa_workspace = config.direct_forward.plan_spec.needs_qsa_workspace;
    if (!direct_only) {
        std::vector<const ::shelf::runtime::IProgramPass*> custom_pass_ptrs;
        custom_pass_ptrs.reserve(config.custom_passes.size());
        for (const auto& p : config.custom_passes) {
            if (p) custom_pass_ptrs.push_back(p.get());
        }
        ::shelf::runtime::ProgramBuildOptions opts;
        opts.validate_workspace = true;
        opts.max_token_rows = Npad;
        opts.max_output_rows = MO;
        if (!custom_pass_ptrs.empty()) opts.custom_passes = &custom_pass_ptrs;
        auto set_res = ::shelf::runtime::build_program_set(
            lowered_graph, weight_view, pview,
            ::shelf::runtime::ExecutionClass::DECODE, opts);
        if (!set_res.ok()) {
            return set_res.status();
        }
        plan.program_set = set_res.release();

        const LoweredStateRequirements state_req =
            collect_lowered_state_requirements(plan.program_set);
        if (state_req.needs_qsa && !plan.uses_qsa_state) {
            return Status::invalid_state(
                "lowered program needs QSA state but the model did not declare it",
                __FILE__, __LINE__);
        }
        if (plan.uses_qsa_state && !state_req.needs_qsa) {
            return Status::invalid_state(
                "model declares QSA state but the lowered program does not use it",
                __FILE__, __LINE__);
        }
        if (state_req.needs_qsa && state_req.qsa_layers != plan.qsa_layers) {
            return Status::invalid_state(
                "QSA state layer count does not match the lowered program",
                __FILE__, __LINE__);
        }
        if (state_req.needs_ple_conv && !plan.uses_ple_conv_state) {
            return Status::invalid_state(
                "lowered program needs PLE conv state but the model did not declare it",
                __FILE__, __LINE__);
        }
        if (plan.uses_ple_conv_state && !state_req.needs_ple_conv) {
            return Status::invalid_state(
                "model declares PLE conv state but the lowered program does not use it",
                __FILE__, __LINE__);
        }
        if (state_req.needs_ple_conv && state_req.ple_conv_layers != plan.ple_conv_layers) {
            return Status::invalid_state(
                "PLE conv state layer count does not match the lowered program",
                __FILE__, __LINE__);
        }

        if (config.tp != nullptr &&
            config.tp->tp_size > 1) {
            plan.tp_schedules.reserve(::shelf::runtime::ProgramSet::kRowBucketCount);
            for (const auto& prog : plan.program_set.programs) {
                auto schedule_res =
                    ::shelf::runtime::build_tp_execution_schedule(
                        lowered_graph, prog,
                        config.tp->tp_size);
                if (!schedule_res.ok()) {
                    return schedule_res.status();
                }
                if (!schedule_res.value().active()) {
                    return Status::invalid_argument(
                        "tp execution schedule has no segments", __FILE__, __LINE__);
                }
                plan.tp_schedules.push_back(schedule_res.release());
            }
        }

        for (const auto& prog : plan.program_set.programs) {
            max_workspace_bytes = std::max(max_workspace_bytes, prog.workspace.total_bytes);
            max_staging_bytes = std::max(max_staging_bytes, ::shelf::runtime::max_host_staging_bytes(prog));
        }
        exl3_workspace = exl3_workspace || program_set_needs_exl3_workspace(plan.program_set);
        qsa_workspace = qsa_workspace || program_set_needs_qsa_workspace(plan.program_set);
    }
    constexpr std::size_t kScratchBytes = 3145728u * sizeof(float);
    plan.direct_needs_exl3_workspace = exl3_workspace;
    plan.direct_needs_qsa_workspace = qsa_workspace;
    plan.max_program_workspace_bytes = max_workspace_bytes;
    plan.max_staging_bytes = max_staging_bytes;
    plan.exec_workspace_bytes =
        max_workspace_bytes + kScratchBytes + execution::kDecodeAttnPartialBytes +
        (exl3_workspace
             ? exl3_workspace_bytes(Npad, config.exl3_linear_shape).total()
             : 0u) +
        (qsa_workspace ? ::shelf::kernel::qsa_select_workspace_bytes() : 0u) +
        512u + ((sizeof(::shelf::kernel::MoePersistentCtrl) + 255u) & ~255u) + 256u;

    if (V > 0u && MO > 0u) {
        plan.stochastic_topk_partitions = shelf::kernel::dflash2_radix_default_partitions(V);
        const std::size_t radix_bytes = shelf::kernel::dflash2_radix_topn_scratch_bytes(
            MO, plan.stochastic_topk_partitions, V);
        const std::size_t partitioned_bytes =
            shelf::kernel::stochastic_partitioned_topk_min_scratch_bytes(MO, V);
        plan.stochastic_topk_scratch_bytes = std::max(radix_bytes, partitioned_bytes);
    }

    std::size_t arena_bytes = 0u;
    add_arena_alloc(arena_bytes, static_cast<std::size_t>(Npad) * sizeof(int32_t), 128u);
    add_arena_alloc(arena_bytes, static_cast<std::size_t>(MO) * sizeof(int32_t), 128u);
    {
        add_arena_alloc(arena_bytes, static_cast<std::size_t>(MO) * H * sizeof(bf16_t), 128u);
        add_arena_alloc(arena_bytes, static_cast<std::size_t>(MO) * logits_width * sizeof(float), 128u);
    }
    if (plan.stochastic_topk_scratch_bytes > 0u) {
        add_arena_alloc(arena_bytes,
                        static_cast<std::size_t>(MO) * shelf::kernel::kSamplingMaxTopK * sizeof(int32_t),
                        128u);
        add_arena_alloc(arena_bytes,
                        static_cast<std::size_t>(MO) * shelf::kernel::kSamplingMaxTopK * sizeof(float),
                        128u);
        add_arena_alloc(arena_bytes, plan.stochastic_topk_scratch_bytes, 128u);
        add_arena_alloc(arena_bytes, static_cast<std::size_t>(MO) * sizeof(uint32_t), 128u);
    }
    add_arena_alloc(arena_bytes, static_cast<std::size_t>(Npad) * H * sizeof(bf16_t), 128u);
    if (config.loop_depth > 1u && config.loop_cd_alpha != 0.0f &&
        config.loop_gate == LoopGateMode::Think) {
        add_arena_alloc(arena_bytes, static_cast<std::size_t>(max_sequences) * sizeof(uint32_t), 128u);
        add_arena_alloc(arena_bytes, static_cast<std::size_t>(Npad) * sizeof(uint32_t), 128u);
    }
    if (plan.external_input_count > 1u) {
        add_arena_alloc(arena_bytes,
                        static_cast<std::size_t>(Npad) * plan.external_hidden_width * sizeof(bf16_t),
                        128u);
    }
    if (plan.external_input_count > 2u) {
        add_arena_alloc(arena_bytes,
                        static_cast<std::size_t>(Npad) * config.external_mask_bytes,
                        128u);
    }
    if (config.emit_normed_token_hidden) {
        add_arena_alloc(arena_bytes,
                        static_cast<std::size_t>(Npad) * plan.normed_token_hidden_width * sizeof(bf16_t),
                        128u);
    }
    for (uint32_t t = 0u; t < config.target_hidden_tap_count; ++t) {
        add_arena_alloc(arena_bytes, static_cast<std::size_t>(Npad) * H * sizeof(bf16_t), 128u);
    }

    const std::size_t out_cap = std::max(R, Npad);
    add_arena_alloc(arena_bytes, static_cast<std::size_t>(Npad) * sizeof(int32_t), 128u);
    add_arena_alloc(arena_bytes,
                    static_cast<std::size_t>(R) * 3u * sizeof(::shelf::runtime::DeviceRequestDescriptor),
                    128u);
    add_arena_alloc(arena_bytes, static_cast<std::size_t>(Npad) * sizeof(uint32_t), 128u);
    add_arena_alloc(arena_bytes, static_cast<std::size_t>(Npad) * sizeof(uint32_t), 128u);
    add_arena_alloc(arena_bytes, out_cap * sizeof(uint32_t), 128u);
    add_arena_alloc(arena_bytes,
                    out_cap * sizeof(::shelf::runtime::DeviceSamplingParams),
                    128u);
    add_arena_alloc(arena_bytes, 3u * sizeof(::shelf::runtime::DeviceBatchContext), 128u);

    if (plan.uses_qsa_state) {
        auto index_dtype = ::shelf::state::resolve_qsa_index_dtype();
        if (!index_dtype.ok()) return index_dtype.status();
        plan.qsa_index_dtype = index_dtype.value();
        const auto qsa_layout = ::shelf::state::QsaKeyStatePoolLayout::make(
            plan.qsa_layers, plan.qsa_head_dim, plan.qsa_compress_ratio,
            plan.qsa_max_blocks, plan.qsa_index_dtype);
        if (qsa_layout.num_qsa_states == 0u || qsa_layout.head_dim == 0u ||
            qsa_layout.compress_ratio == 0u || qsa_layout.max_blocks == 0u) {
            return Status::invalid_argument("QsaKeyStatePoolLayout must be fully specified",
                                            __FILE__, __LINE__);
        }
        const auto qsa_bytes = ::shelf::state::qsa_key_state_pool_bytes(max_sequences, qsa_layout);
        add_arena_alloc(arena_bytes, qsa_bytes.pooled, ::shelf::state::kQsaKeyStatePoolAlignment);
        if (qsa_bytes.pooled_scales != 0u) {
            add_arena_alloc(arena_bytes, qsa_bytes.pooled_scales,
                            ::shelf::state::kQsaKeyStatePoolAlignment);
        }
        if (qsa_bytes.coarse != 0u) {
            add_arena_alloc(arena_bytes, qsa_bytes.coarse,
                            ::shelf::state::kQsaKeyStatePoolAlignment);
        }
        add_arena_alloc(arena_bytes, qsa_bytes.partial, ::shelf::state::kQsaKeyStatePoolAlignment);
        add_arena_alloc(arena_bytes, qsa_bytes.counts, ::shelf::state::kQsaKeyStatePoolAlignment);
    }
    if (plan.uses_ple_conv_state) {
        const auto ple_layout = ::shelf::state::PleConvStatePoolLayout::make(
            plan.ple_conv_layers, plan.ple_conv_channels);
        if (ple_layout.num_ple_states == 0u || ple_layout.channels == 0u ||
            ple_layout.history == 0u) {
            return Status::invalid_argument("PLE conv state layout must be fully specified",
                                            __FILE__, __LINE__);
        }
        const std::size_t ple_bytes =
            ::shelf::state::ple_conv_state_pool_bytes(max_sequences, ple_layout);
        add_arena_alloc(arena_bytes, ple_bytes, ::shelf::state::kPleConvStatePoolAlignment);
    }

    const bool has_hc = config.direct_forward.plan_spec.has_hc_prefill_w8a8 ||
        std::any_of(
            plan.host_weight_slots.begin(), plan.host_weight_slots.end(),
            [](const auto& slot) { return slot.prefill_w8a8; });
    constexpr std::size_t hc_words = sizeof(::shelf::kernel::HyperReadWorkState) / sizeof(uint32_t);
    const std::size_t status_words = 1u + (has_hc ? hc_words : 0u);
    add_arena_alloc(arena_bytes, status_words * sizeof(uint32_t), 128u);
    add_arena_alloc(arena_bytes, plan.exec_workspace_bytes, 128u);
    add_arena_alloc(arena_bytes,
                    static_cast<std::size_t>(rope_half) * rope_table_count * sizeof(double),
                    128u);

    const auto mode = config.mtp_draft
        ? ::shelf::kernel::default_draft_head_screen_mode()
        : ::shelf::kernel::default_head_screen_mode();
    const bool tp2_mcu_head_screen =
        config.tp != nullptr && config.tp->tp_size == 2u && !config.mtp_draft &&
        (::shelf::runtime::gpu_mcu::mcu_batch_decode_resolved_enabled() ||
         ::shelf::runtime::gpu_mcu::mcu_batch_mtp_resolved_enabled());
    auto try_enable_head_screen = [&](uint32_t weight_index) {
        if (weight_index >= plan.host_weight_slots.size()) return;
        const auto& slot = plan.host_weight_slots[weight_index];
        const bool single_vocab_ok =
            config.tp == nullptr && !slot.vocab_sharded &&
            slot.output_col_total == 0u && (slot.rows == V || slot.rows == logits_width);
        const bool tp2_sharded_vocab_ok =
            tp2_mcu_head_screen &&
            slot.output_col_total == V && (slot.rows % 128u) == 0u &&
            (!slot.vocab_sharded || slot.vocab_offset == slot.output_col_offset) &&
            mcu_tp2_vocab_partition(config.tp->tp_rank, slot.rows, slot.output_col_offset, V);
        if (slot.format == quantization::WeightFormat::Exl3Mul24 &&
            slot.exl3_layout_flags == kExl3LayoutNone &&
            (single_vocab_ok || tp2_sharded_vocab_ok) && slot.cols == H &&
            slot.k_padded == slot.cols && slot.payload.exl3.codes != nullptr &&
            slot.payload.exl3.svh != nullptr && slot.payload.exl3.ka == 6u &&
            !slot.payload.exl3.half_rate && !slot.payload.exl3.cpu_nmajor &&
            slot.exl3_rate_blocks() == nullptr) {
            add_arena_alloc(plan.head_screen_bytes,
                ::shelf::kernel::head_screen_table_bytes(slot.rows, slot.cols, mode), 128u);
            plan.head_screen_weight_slot = weight_index;
            plan.head_screen_hot = std::min(::shelf::kernel::default_head_screen_hot(), slot.rows / 128u);
            plan.head_screen_mode = mode;
        }
    };
    if (!config.disable_head_screen && (config.tp == nullptr || tp2_mcu_head_screen) &&
        mode != ::shelf::kernel::HeadScreenMode::Off && ext_out_count >= 2u) {
        if (direct_only) {
            if (config.direct_forward.plan_spec.head_screen_weight_slot != UINT32_MAX) {
                try_enable_head_screen(config.direct_forward.plan_spec.head_screen_weight_slot);
            }
        } else {
            ValueId head_value = lowered_graph.external_outputs[1];
            for (const auto& node : lowered_graph.nodes) {
                if (node.outputs.size() != 1u || node.outputs.front() != head_value) continue;
                if (const auto* sc = std::get_if<ScaleNode>(&node.node)) {
                    if (std::isfinite(sc->scale) && sc->scale > 0.0f &&
                        std::isfinite(sc->softcap) && sc->softcap >= 0.0f &&
                        node.inputs.size() == 1u) {
                        head_value = node.inputs.front();
                    }
                }
                break;
            }
            for (const auto& node : lowered_graph.nodes) {
                if (node.outputs.size() != 1u || node.outputs.front() != head_value) continue;
                const auto* linear = std::get_if<LinearNode>(&node.node);
                if (linear == nullptr || linear->out_dtype != ValueDType::F32) break;
                try_enable_head_screen(linear->weight_index);
                break;
            }
        }
    }

    if (arena_bytes == std::numeric_limits<std::size_t>::max()) {
        return Status::invalid_argument("executor arena size overflow", __FILE__, __LINE__);
    }
    plan.arena_bytes = arena_bytes;
    return plan;
}

Result<ExecutorPlan> plan_executor(ModelDefinition&& definition, uint32_t max_sequences) {
    ExecutorConfig config = std::move(definition.config);
    auto post_create = std::move(definition.post_create);
    auto plan_res = plan_executor(std::move(definition.input), max_sequences, config);
    if (!plan_res.ok()) return plan_res.status();
    plan_res.value().post_create = std::move(post_create);
    return plan_res;
}

Result<Executor> create_executor_from_plan(
    ExecutorPlan&& plan,
    SequenceSlotPool& sequence_pool,
    GdnStatePool& gdn_state_pool,
    PagedKVPool& kv_pool,
    gpu::GpuArena& arena) {

    const ExecutorConfig& config = plan.config;
    if (kv_pool.dtype() != KVCacheDType::BF16
        && kv_pool.dtype() != KVCacheDType::FP8_E4M3
        && kv_pool.dtype() != KVCacheDType::ROTG4) {
        return Status::unsupported(
            "target executor supports BF16, FP8_E4M3 or RotG4 KV only",
            __FILE__, __LINE__);
    }
    if (kv_pool.dtype() == KVCacheDType::FP8_E4M3) {
        const std::size_t body_elems =
            static_cast<std::size_t>(kv_pool.num_attention_layers())
            * static_cast<std::size_t>(kv_pool.num_pages())
            * static_cast<std::size_t>(kv_pool.page_tokens())
            * static_cast<std::size_t>(kv_pool.kv_heads())
            * static_cast<std::size_t>(kv_pool.head_dim());
        const std::size_t scale_elems = body_elems / kv_pool.head_dim();
        if (kv_pool.k_pool().dim(0) != body_elems
            || kv_pool.v_pool().dim(0) != body_elems
            || kv_pool.k_scale_pool().dim(0) != scale_elems
            || kv_pool.v_scale_pool().dim(0) != scale_elems) {
            return Status::invalid_state(
                "FP8 KV pool body/scale element count mismatch",
                __FILE__, __LINE__);
        }
        const int device = kv_pool.k_pool().physical_device();
        if (device != kv_pool.v_pool().physical_device()
            || device != kv_pool.k_scale_pool().physical_device()
            || device != kv_pool.v_scale_pool().physical_device()
            || device != arena.device()) {
            return Status::invalid_state(
                "FP8 KV body/scale pools must share the executor arena device",
                __FILE__, __LINE__);
        }
    }
    if (kv_pool.dtype() == KVCacheDType::ROTG4) {
        if (!::shelf::kernel::rotg4_format_valid(kv_pool.rotg4_format()) ||
            !::shelf::kernel::rotg4_head_dim_supported(kv_pool.head_dim())) {
            return Status::invalid_state(
                "RotG4 KV pool format or head dimension is invalid",
                __FILE__, __LINE__);
        }
        const int device = kv_pool.k_pool().physical_device();
        if (device != kv_pool.v_pool().physical_device() ||
            device != arena.device()) {
            return Status::invalid_state(
                "RotG4 KV pools must share the executor arena device",
                __FILE__, __LINE__);
        }
        if (kv_pool.sink_slots() > 0u) {
            if (device != kv_pool.k_sink_pool().physical_device() ||
                device != kv_pool.v_sink_pool().physical_device() ||
                device != kv_pool.d_page_sink_id().physical_device()) {
                return Status::invalid_state(
                    "RotG4 Sink pools must share the executor arena device",
                    __FILE__, __LINE__);
            }
        }
    }

    const std::uint32_t kv_head_dim = plan.config.kv.head_dim;
    if (kv_pool.dtype() == KVCacheDType::ROTG4 &&
        !::shelf::kernel::rotg4_head_dim_supported(kv_head_dim)) {
        return Status::unsupported(
            "RotG4 KV cache requires head_dim 128 or 256",
            __FILE__, __LINE__);
    }
    if (config.validate_geometry) {
        Status status = config.validate_geometry(gdn_state_pool.layout(), kv_pool);
        if (!status.ok()) return status;
    }
    const bool needs_think_state = config.loop_depth > 1u && config.loop_cd_alpha != 0.0f &&
        config.loop_gate == LoopGateMode::Think;
    if ((plan.uses_qsa_state || plan.uses_ple_conv_state || needs_think_state) &&
        sequence_pool.max_sequences() != plan.max_sequences) {
        return Status::invalid_argument(
            "sequence pool slot count does not match executor plan",
            __FILE__, __LINE__);
    }

    const std::size_t H = plan.model.geometry.hidden_size;
    const std::size_t logits_width = plan.logits_width;
    const uint32_t Npad = plan.max_batch_rows_padded;
    const uint32_t R = plan.max_scheduled_requests;
    const uint32_t MO = plan.max_scheduled_output_rows;

    Executor ex;
    ex.model = plan.model;
    ex.sequence_pool = &sequence_pool;
    ex.gdn_state_pool = &gdn_state_pool;
    ex.kv_pool = &kv_pool;
    ex.config = config;

    auto st = allocate_contiguous_tensor<int32_t>(arena, {Npad}, ex.input_ids);
    if (!st.ok()) return st;

    st = allocate_contiguous_tensor<int32_t>(arena, {MO}, ex.sampled_tokens);
    if (!st.ok()) return st;
    {
        st = allocate_contiguous_tensor<bf16_t>(arena, {MO, H}, ex.output_hidden);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(arena, {MO, logits_width}, ex.logits);
        if (!st.ok()) return st;
    }
    if (plan.stochastic_topk_scratch_bytes > 0u) {
        ex.stochastic_topk_partitions = plan.stochastic_topk_partitions;
        st = allocate_contiguous_tensor<int32_t>(
            arena, {MO, shelf::kernel::kSamplingMaxTopK}, ex.stochastic_topk_ids);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(
            arena, {MO, shelf::kernel::kSamplingMaxTopK}, ex.stochastic_topk_logits);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<uint8_t>(
            arena, {static_cast<uint32_t>(plan.stochastic_topk_scratch_bytes)},
            ex.stochastic_topk_scratch);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<uint32_t>(
            arena, {MO}, ex.stochastic_topk_active_counts);
        if (!st.ok()) return st;
        ex.stochastic_topk_scratch_bytes = plan.stochastic_topk_scratch_bytes;
    }
    st = allocate_contiguous_tensor<bf16_t>(arena, {Npad, H}, ex.token_hidden);
    if (!st.ok()) return st;
    if (needs_think_state) {
        st = allocate_contiguous_tensor<uint32_t>(arena, {sequence_pool.max_sequences()}, ex.loop_think_state);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<uint32_t>(arena, {Npad}, ex.loop_think_mask);
        if (!st.ok()) return st;
        if (hipMemset(ex.loop_think_state.data<uint32_t>(), 0,
                      ex.loop_think_state.dim(0) * sizeof(uint32_t)) != hipSuccess ||
            hipMemset(ex.loop_think_mask.data<uint32_t>(), 0,
                      ex.loop_think_mask.dim(0) * sizeof(uint32_t)) != hipSuccess) {
            return Status::hip_error("loop think buffers zero", "hipMemset", __FILE__, __LINE__);
        }
    }
    if (plan.external_input_count > 1u) {
        st = allocate_contiguous_tensor<bf16_t>(arena, {Npad, plan.external_hidden_width},
                                                ex.input_hidden);
        if (!st.ok()) return st;
    }
    if (plan.external_input_count > 2u) {
        st = allocate_contiguous_tensor<uint8_t>(
            arena, {Npad, config.external_mask_bytes}, ex.input_mask);
        if (!st.ok()) return st;
    }
    if (config.emit_normed_token_hidden) {
        st = allocate_contiguous_tensor<bf16_t>(arena, {Npad, plan.normed_token_hidden_width},
                                                ex.normed_token_hidden);
        if (!st.ok()) return st;
    }
    for (uint32_t t = 0; t < config.target_hidden_tap_count; ++t) {
        st = allocate_contiguous_tensor<bf16_t>(
            arena, {Npad, H}, ex.dflash_target_hidden[t]);
        if (!st.ok()) return st;
    }

    auto bctx_res = ::shelf::runtime::create_device_batch_context(
        arena, R, Npad, config.allocate_rope_positions);
    if (!bctx_res.ok()) return bctx_res.status();
    ex.batch_context_storage = bctx_res.release();
    ex.batch_context = ex.batch_context_storage.device_struct.data<::shelf::runtime::DeviceBatchContext>();

    std::size_t staging_bytes = static_cast<std::size_t>(R) * 3u * config.staging_slots() * sizeof(::shelf::runtime::DeviceRequestDescriptor);
    void* host_ptr = nullptr;
    hipError_t herr = hipHostMalloc(&host_ptr, staging_bytes);
    if (herr != hipSuccess) {
        return Status::hip_error("hipHostMalloc host_request_staging", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    ex.host_request_staging = host_ptr;
    ex.host_staging_bytes = staging_bytes;

    std::size_t pending_bytes = static_cast<std::size_t>(R) * sizeof(PendingRequestCommit);
    void* pending_host = nullptr;
    hipError_t perr = hipHostMalloc(&pending_host, pending_bytes);
    if (perr != hipSuccess) {
        return Status::hip_error("hipHostMalloc host_pending_staging", hipGetErrorString(perr), __FILE__, __LINE__);
    }
    ex.host_pending_staging = pending_host;
    ex.host_pending_staging_bytes = pending_bytes;

    {
        const std::size_t sampled_bytes =
            static_cast<std::size_t>(MO) * sizeof(int32_t);
        void* sampled_host = nullptr;
        hipError_t smerr = hipHostMalloc(&sampled_host, sampled_bytes);
        if (smerr != hipSuccess) {
            return Status::hip_error("hipHostMalloc host_sampled_staging",
                                       hipGetErrorString(smerr), __FILE__, __LINE__);
        }
        ex.host_sampled_staging = sampled_host;
        ex.host_sampled_staging_bytes = sampled_bytes;
    }

    {
        void* status_host = nullptr;
        hipError_t sterr = hipHostMalloc(&status_host, config.staging_slots() * sizeof(uint32_t));
        if (sterr != hipSuccess) {
            return Status::hip_error("hipHostMalloc host_status_staging",
                                     hipGetErrorString(sterr), __FILE__, __LINE__);
        }
        std::fill_n(static_cast<uint32_t*>(status_host), config.staging_slots(), 0u);
        ex.host_status_staging = status_host;
    }
    {
        auto completion = ::shelf::runtime::stream_signal_alloc(64u);
        if (!completion.ok()) return completion.status();
        ex.completion_signal = completion.value();
    }

#ifndef SHELF_HIP_GRAPH
    if (config.pipeline_draft_depths)
#endif
    {
        const std::size_t token_graph_bytes =
            static_cast<std::size_t>(plan.max_batch_rows) * config.staging_slots() * sizeof(int32_t);
        void* token_graph_host = nullptr;
        hipError_t tgrerr = hipHostMalloc(&token_graph_host, token_graph_bytes);
        if (tgrerr != hipSuccess) {
            return Status::hip_error("hipHostMalloc host_token_graph_staging",
                                       hipGetErrorString(tgrerr), __FILE__, __LINE__);
        }
        ex.host_token_graph_staging = token_graph_host;
        ex.host_token_graph_staging_bytes = token_graph_bytes;

        void* ctx_graph_host = nullptr;
        hipError_t cgrerr = hipHostMalloc(&ctx_graph_host,
            config.staging_slots() * sizeof(::shelf::runtime::DeviceBatchContext));
        if (cgrerr != hipSuccess) {
            return Status::hip_error("hipHostMalloc host_ctx_graph_staging",
                                       hipGetErrorString(cgrerr), __FILE__, __LINE__);
        }
        ex.host_ctx_graph_staging =
            static_cast<::shelf::runtime::DeviceBatchContext*>(ctx_graph_host);
    }

    if (plan.uses_qsa_state) {
        auto pool = ::shelf::state::QsaKeyStatePool::create(
            arena, sequence_pool.max_sequences(),
            ::shelf::state::QsaKeyStatePoolLayout::make(
                plan.qsa_layers, plan.qsa_head_dim, plan.qsa_compress_ratio,
                plan.qsa_max_blocks, plan.qsa_index_dtype));
        if (!pool.ok()) return pool.status();
        ex.qsa_state_pool =
            std::make_unique<::shelf::state::QsaKeyStatePool>(pool.release());
    }
    if (plan.uses_ple_conv_state) {
        auto pool = ::shelf::state::PleConvStatePool::create(
            arena, sequence_pool.max_sequences(),
            ::shelf::state::PleConvStatePoolLayout::make(plan.ple_conv_layers,
                                                         plan.ple_conv_channels));
        if (!pool.ok()) return pool.status();
        ex.ple_conv_state_pool =
            std::make_unique<::shelf::state::PleConvStatePool>(pool.release());
    }
    ex.uses_qsa_state = plan.uses_qsa_state;
    ex.uses_ple_conv_state = plan.uses_ple_conv_state;
    {
        ::shelf::kernel::ModelDispatchStateView ms{};
        ms.block_table = sequence_pool.device_view();
        ms.gdn = gdn_state_pool.device_view();
        if (ex.qsa_state_pool != nullptr) ms.qsa = ex.qsa_state_pool->device_view();
        if (ex.ple_conv_state_pool != nullptr) {
            const auto view = ex.ple_conv_state_pool->device_view();
            ms.ple_conv = ::shelf::kernel::PleConvStateView{
                .base = view.base,
                .max_sequences = view.max_sequences,
                .channels = view.channels,
                .slot_stride = view.slot_stride,
                .layer_stride = view.layer_stride,
                .history_stride = view.history_stride,
            };
        }
        if (kv_pool.dtype() == KVCacheDType::FP8_E4M3) {
            ms.kv_fp8 = make_paged_kv_fp8_view(kv_pool);
        } else if (kv_pool.dtype() == KVCacheDType::ROTG4) {
            ms.kv_rotg4 = make_paged_kv_rotg4_view(kv_pool);
        } else {
            ms.kv_bf16 = make_paged_kv_bf16_view(kv_pool);
        }
        ms.kv_dtype = static_cast<uint32_t>(kv_pool.dtype());
        Status reg = ex.state_pools.add_pool(::shelf::state::wrap_paged_kv_pool(kv_pool));
        if (!reg.ok()) return reg;
        reg = ex.state_pools.add_pool(::shelf::state::wrap_gdn_state_pool(gdn_state_pool));
        if (!reg.ok()) return reg;
        if (ex.qsa_state_pool != nullptr) {
            reg = ex.state_pools.add_pool(::shelf::state::wrap_qsa_state_pool(*ex.qsa_state_pool));
            if (!reg.ok()) return reg;
        }
        if (ex.ple_conv_state_pool != nullptr) {
            reg = ex.state_pools.add_pool(::shelf::state::wrap_ple_conv_state_pool(*ex.ple_conv_state_pool));
            if (!reg.ok()) return reg;
        }
        ex.state_pools.populate_device_views(ms.state_table);
        ex.host_model_state = ms;
        ex.kv_pool = &kv_pool;
    }

    const bool has_hc = std::any_of(plan.host_weight_slots.begin(), plan.host_weight_slots.end(),
        [](const auto& slot) { return slot.prefill_w8a8; });
    constexpr std::size_t hc_words = sizeof(::shelf::kernel::HyperReadWorkState) / sizeof(uint32_t);
    const std::size_t status_words = 1u + (has_hc ? hc_words : 0u);
    st = allocate_contiguous_tensor<uint32_t>(arena, {status_words}, ex.execution_status);
    if (!st.ok()) return st;
    {
        uint32_t zeros[1u + hc_words]{};
        hipError_t ce = hipMemcpy(ex.execution_status.data<uint32_t>(), zeros,
                                  status_words * sizeof(uint32_t), hipMemcpyHostToDevice);
        if (ce != hipSuccess) {
            return Status::hip_error("hipMemcpy execution_status init", hipGetErrorString(ce), __FILE__, __LINE__);
        }
    }

    if (std::any_of(
            plan.host_weight_slots.begin(), plan.host_weight_slots.end(),
            [](const auto& w) { return w.format == quantization::WeightFormat::Exl3Mul24 && w.payload.exl3.cpu_nmajor; })) {
        const char* setting = std::getenv("SHELF_MOE_CPU_THREADS");
        char* end = nullptr;
        const auto threads = setting ? std::strtoul(setting, &end, 10) : 64ul;
        if ((end && *end) || !threads || threads > 128u)
            return Status::invalid_argument("SHELF_MOE_CPU_THREADS must be 1..128", __FILE__, __LINE__);
        ex.cpu_moe = std::make_unique<::shelf::execution::CpuMoe>(threads);
        st = ex.cpu_moe->initialize(H);
        if (!st.ok()) return st;
    }
    {
        hipStream_t upload_stream = nullptr;
        hipError_t herr2 = hipStreamCreate(&upload_stream);
        if (herr2 != hipSuccess) {
            return Status::hip_error("hipStreamCreate program upload", hipGetErrorString(herr2), __FILE__, __LINE__);
        }
        ex.layer_override_value_ids = std::move(plan.layer_override_value_ids);
        ex.layer_override_rows = std::move(plan.layer_override_rows);
        ex.layer_override_hidden = std::move(plan.layer_override_hidden);
        ex.layer_override_host = std::move(plan.layer_override_host);
        ex.layer_output_layers = std::move(plan.layer_output_layers);
        ex.layer_output_value_ids = std::move(plan.layer_output_value_ids);
        ex.trace_names = std::move(plan.trace_names);
        ex.trace_value_ids = std::move(plan.trace_value_ids);
        ex.host_weight_slots = std::move(plan.host_weight_slots);
        ex.host_parameter_slots = std::move(plan.host_parameter_slots);

        ::shelf::runtime::WeightTableView weight_view{
            ex.host_weight_slots.data(), ex.host_weight_slots.size()};
        ::shelf::runtime::StaticParameterTableView pview{
            ex.host_parameter_slots.data(), ex.host_parameter_slots.size()};

        ::shelf::runtime::ProgramSet built_set = std::move(plan.program_set);
        ex.direct_only = plan.direct_only;
        ex.direct_needs_exl3_workspace = plan.direct_needs_exl3_workspace;
        ex.direct_needs_qsa_workspace = plan.direct_needs_qsa_workspace;
        ex.direct_external_input_count = static_cast<uint32_t>(plan.external_input_count);
        ex.direct_external_output_count = static_cast<uint32_t>(plan.external_output_count);
        ex.direct_workspace_bytes = plan.max_program_workspace_bytes;
        if (!plan.tp_schedules.empty()) {
            ex.tp_schedules = std::move(plan.tp_schedules);
            ex.tp_segment_graphs.resize(ex.tp_schedules.size());
            for (size_t i = 0; i < ex.tp_schedules.size(); ++i) {
                ex.tp_segment_graphs[i].slots.resize(ex.tp_schedules[i].segments.size());
            }
            ex.tp_rank = static_cast<int>(config.tp->tp_rank);
        } else if (plan.direct_only && config.tp != nullptr && config.tp->tp_size > 1u) {
            ex.tp_segment_graphs.resize(::shelf::runtime::ProgramSet::kRowBucketCount);
            ex.tp_rank = static_cast<int>(config.tp->tp_rank);
        }

        const std::size_t exec_workspace_bytes = plan.exec_workspace_bytes;
        const uint64_t max_staging_bytes = plan.max_staging_bytes;
        if (exec_workspace_bytes > 0) {
            st = allocate_contiguous_tensor<uint8_t>(
                arena, {exec_workspace_bytes}, ex.execution_workspace);
            if (!st.ok()) {
                shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                return st;
            }
            hipError_t werr = hipMemsetAsync(
                ex.execution_workspace.data<uint8_t>(), 0, exec_workspace_bytes, upload_stream);
            if (werr != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                return Status::hip_error("hipMemsetAsync execution_workspace",
                                         hipGetErrorString(werr), __FILE__, __LINE__);
            }
        }

        const uint32_t rope_half = plan.rope_half;
        const uint32_t rope_dim = rope_half * 2u;
        ex.rope_table_stride = rope_half;
        ex.rope_table_count = plan.rope_table_count;
        st = allocate_contiguous_tensor<double>(
            arena, {static_cast<std::size_t>(rope_half) * ex.rope_table_count}, ex.rope_inv_freq);
        if (!st.ok()) {
            shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
            return st;
        }
        for (uint32_t i = 0; i < ex.rope_table_count; ++i) {
            const auto& profile = config.rope_profiles.empty()
                ? config.rope_profile : config.rope_profiles[i];
            float rope_theta = config.rope_profiles.empty()
                ? config.rope.legacy_theta : static_cast<float>(profile.theta);
            if (rope_theta <= 0.0f) rope_theta = 10000000.0f;
            if (profile.type == EffectiveRopeProfile::Type::NtkAlpha) {
                const double ntk_exp =
                    static_cast<double>(rope_dim) / static_cast<double>(rope_dim - 2u);
                rope_theta = static_cast<float>(
                    static_cast<double>(rope_theta) * std::pow(profile.alpha, ntk_exp));
            }
            double* table = ex.rope_inv_freq.data<double>() + i * rope_half;
            hipError_t rerr = hipSuccess;
            if (profile.float32_frequencies) {
                rerr = ::shelf::kernel::launch_rope_inv_freq_f32_init(
                    table, rope_half, rope_theta, static_cast<float>(profile.factor),
                    profile.original_max_position_embeddings, static_cast<float>(profile.beta_fast),
                    static_cast<float>(profile.beta_slow),
                    profile.type == EffectiveRopeProfile::Type::Yarn, upload_stream);
            } else if (profile.type == EffectiveRopeProfile::Type::Yarn) {
                rerr = ::shelf::kernel::launch_rope_inv_freq_yarn_init(
                    table, rope_half, rope_theta, static_cast<float>(profile.factor),
                    profile.original_max_position_embeddings,
                    static_cast<float>(profile.beta_fast), static_cast<float>(profile.beta_slow),
                    profile.truncate, upload_stream);
            } else {
                rerr = ::shelf::kernel::launch_rope_inv_freq_init(
                    table, rope_half, rope_theta, upload_stream);
            }
            if (rerr != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                return Status::hip_error("rope inv_freq init launch",
                                          hipGetErrorString(rerr), __FILE__, __LINE__);
            }
        }

        auto wtable_res = execution::upload_host_weight_table(
            weight_view, &ex.host_weight_table, upload_stream);
        if (!wtable_res.ok()) {
            shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
            return wtable_res;
        }

        {
            auto pres = execution::upload_host_parameter_table(
                pview, &ex.host_parameter_table, upload_stream);
            if (!pres.ok()) {
                if (ex.host_weight_table != nullptr) {
                    shelf::gpu::discard_cleanup_result(hipFree(ex.host_weight_table));
                    ex.host_weight_table = nullptr;
                }
                shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                return pres;
            }
        }

        if (!plan.direct_only) {
            constexpr size_t kMetaBucketCount =
                ::shelf::runtime::ProgramSet::kRowBucketCount;
            ex.program_staging_meta.resize(kMetaBucketCount);
            bool meta_upload_ok = true;
            for (size_t b = 0; b < kMetaBucketCount && meta_upload_ok; ++b) {
                auto& prog = built_set.programs[b];
                const uint64_t rc = prog.workspace.ranges.size();
                const uint64_t sc = prog.states.size();
                const uint64_t mbytes =
                    ::shelf::runtime::program_staging_meta_bytes(
                        static_cast<uint32_t>(rc), static_cast<uint32_t>(sc));
                auto& meta = ex.program_staging_meta[b];
                meta.range_count = static_cast<uint32_t>(rc);
                meta.state_count = static_cast<uint32_t>(sc);
                if (mbytes == 0) continue;
                void* mb = nullptr;
                hipError_t merr = hipMalloc(&mb, mbytes);
                if (merr != hipSuccess) {
                    meta_upload_ok = false;
                    break;
                }
                uint8_t* p = static_cast<uint8_t*>(mb);
                if (rc > 0) {
                    std::vector<::shelf::runtime::DeviceWorkspaceRange> hr(rc);
                    for (uint64_t i = 0; i < rc; ++i) {
                        hr[i].offset = prog.workspace.ranges[i].offset;
                        hr[i].bytes = prog.workspace.ranges[i].bytes;
                    }
                    merr = hipMemcpy(p, hr.data(),
                                     rc * sizeof(::shelf::runtime::DeviceWorkspaceRange),
                                     hipMemcpyHostToDevice);
                    if (merr != hipSuccess) {
                        shelf::gpu::discard_cleanup_result(hipFree(mb));
                        meta_upload_ok = false;
                        break;
                    }
                    p += (rc * sizeof(::shelf::runtime::DeviceWorkspaceRange) + 15ull) & ~15ull;
                }
                if (sc > 0) {
                    std::vector<::shelf::runtime::DeviceStateBinding> hs(sc);
                    for (uint64_t i = 0; i < sc; ++i) {
                        hs[i].slot = prog.states[i].slot;
                        hs[i].kind = static_cast<uint8_t>(prog.states[i].kind);
                        hs[i].state_index = prog.states[i].state_index;
                    }
                    merr = hipMemcpy(p, hs.data(),
                                     sc * sizeof(::shelf::runtime::DeviceStateBinding),
                                     hipMemcpyHostToDevice);
                    if (merr != hipSuccess) {
                        shelf::gpu::discard_cleanup_result(hipFree(mb));
                        meta_upload_ok = false;
                        break;
                    }
                }
                const uint64_t ranges_bytes =
                    (rc * sizeof(::shelf::runtime::DeviceWorkspaceRange) + 15ull) & ~15ull;
                meta.ranges = (rc > 0) ? mb : nullptr;
                meta.states = (rc > 0)
                    ? (static_cast<uint8_t*>(mb) + ranges_bytes)
                    : ((sc > 0) ? mb : nullptr);
                meta.device_bytes = mbytes;
            }
            if (!meta_upload_ok) {
                for (auto& meta : ex.program_staging_meta) {
                    if (meta.device_bytes > 0) {
                        shelf::gpu::discard_cleanup_result(hipFree(meta.ranges != nullptr ? meta.ranges : meta.states));
                        meta = ProgramStagingMeta{};
                    }
                }
                ex.program_staging_meta.clear();
                if (ex.host_parameter_table != nullptr) {
                    shelf::gpu::discard_cleanup_result(hipFree(ex.host_parameter_table));
                    ex.host_parameter_table = nullptr;
                }
                if (ex.host_weight_table != nullptr) {
                    shelf::gpu::discard_cleanup_result(hipFree(ex.host_weight_table));
                    ex.host_weight_table = nullptr;
                }
                shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                return Status::hip_error("program staging meta upload",
                                          hipGetErrorString(hipGetLastError()),
                                          __FILE__, __LINE__);
            }
        }

        if (!plan.direct_only && max_staging_bytes > 0) {
            hipError_t serr2 = hipMalloc(&ex.dispatch_staging, max_staging_bytes);
            if (serr2 != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                return Status::hip_error("hipMalloc dispatch_staging",
                                         hipGetErrorString(serr2), __FILE__, __LINE__);
            }
            ex.dispatch_staging_bytes = max_staging_bytes;
            void* host_stage = nullptr;
            hipError_t herr3 = hipHostMalloc(&host_stage, max_staging_bytes);
            if (herr3 != hipSuccess) {
                shelf::gpu::discard_cleanup_result(hipFree(ex.dispatch_staging));
                ex.dispatch_staging = nullptr;
                ex.dispatch_staging_bytes = 0;
                shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                return Status::hip_error("hipHostMalloc host_dispatch_staging",
                                         hipGetErrorString(herr3), __FILE__, __LINE__);
            }
            ex.host_dispatch_staging = host_stage;
        }

        if (!plan.direct_only) {
            constexpr size_t kBucketCount =
                ::shelf::runtime::ProgramSet::kRowBucketCount;
            uint32_t max_bindings = 0;
            for (size_t b = 0; b < kBucketCount; ++b) {
                max_bindings = std::max<uint32_t>(
                    max_bindings, static_cast<uint32_t>(
                        built_set.programs[b].dispatches.size()));
            }
            if (max_bindings > 0) {
                ex.staging_pool.max_bindings = max_bindings;
                const size_t nslots = kBucketCount * max_bindings;
                ex.staging_pool.offsets.assign(nslots, 0);
                ex.staging_pool.bytes.assign(nslots, 0);
                ex.staging_pool.uploaded.assign(nslots, 0);
                ex.staging_pool.run_seen.assign(nslots, 0);
                ex.staging_pool.bucket_ran.assign(kBucketCount, 0);
                ex.staging_pool.bucket_ext_initialized.assign(kBucketCount, 0);
                ex.staging_pool.bucket_ext_in_ptrs.assign(kBucketCount, {});
                ex.staging_pool.bucket_ext_out_ptrs.assign(kBucketCount, {});
                uint64_t cur = 0;
                for (size_t b = 0; b < kBucketCount; ++b) {
                    auto& prog = built_set.programs[b];
                    for (size_t i = 0; i < prog.dispatches.size(); ++i) {
                        const uint64_t need =
                            ::shelf::runtime::staging_bytes_for(prog.dispatches[i]);
                        const uint64_t slot =
                            ex.staging_pool.slot(static_cast<uint32_t>(b),
                                                 static_cast<uint32_t>(i));
                        ex.staging_pool.offsets[slot] = cur;
                        ex.staging_pool.bytes[slot] = static_cast<uint32_t>(need);
                        cur += (need + 15ull) & ~15ull;
                    }
                }
                if (cur > 0) {
                    hipError_t perr2 = hipMalloc(&ex.staging_pool.device, cur);
                    if (perr2 != hipSuccess) {
                        if (ex.dispatch_staging != nullptr) {
                            shelf::gpu::discard_cleanup_result(hipFree(ex.dispatch_staging));
                            ex.dispatch_staging = nullptr;
                            ex.dispatch_staging_bytes = 0;
                        }
                        if (ex.host_dispatch_staging != nullptr) {
                            shelf::gpu::discard_cleanup_result(hipHostFree(ex.host_dispatch_staging));
                            ex.host_dispatch_staging = nullptr;
                        }
                        shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                        return Status::hip_error("hipMalloc staging_pool",
                                                 hipGetErrorString(perr2), __FILE__, __LINE__);
                    }
                    ex.staging_pool.pool_bytes = cur;
                }
            }
        }

        ex.program_set = std::move(built_set);
        ex.program_set_ready = !plan.direct_only;

        ::shelf::runtime::warm_prepare_batch_descriptor(ex.batch_context, upload_stream);

        if (plan.head_screen_mode != ::shelf::kernel::HeadScreenMode::Off &&
            plan.head_screen_weight_slot < ex.host_weight_slots.size() &&
            plan.head_screen_bytes > 0u &&
            arena.capacity() > arena.used() &&
            (arena.capacity() - arena.used()) >= plan.head_screen_bytes) {
            const WeightSlot& lm_slot = ex.host_weight_slots[plan.head_screen_weight_slot];
            const std::size_t codes_bytes = ::shelf::kernel::head_screen_codes_bytes(
                lm_slot.rows, lm_slot.cols, plan.head_screen_mode);
            const std::size_t scales_bytes = ::shelf::kernel::head_screen_scales_bytes(
                lm_slot.rows, lm_slot.cols);
            const auto checkpoint = arena.used();
            st = allocate_contiguous_tensor<uint32_t>(arena, {codes_bytes / sizeof(uint32_t)}, ex.head_screen_codes);
            if (st.ok()) {
                st = allocate_contiguous_tensor<uint16_t>(arena, {scales_bytes / sizeof(uint16_t)}, ex.head_screen_scales);
            }
            if (st.ok()) {
                const hipError_t err = ::shelf::kernel::build_head_screen_exl3_mul24(
                    static_cast<const uint16_t*>(lm_slot.payload.exl3.codes),
                    static_cast<const uint16_t*>(lm_slot.payload.exl3.svh),
                    ex.head_screen_codes.data<void>(), ex.head_screen_scales.data<uint16_t>(),
                    lm_slot.rows, lm_slot.cols, plan.head_screen_mode, upload_stream);
                if (err != hipSuccess) {
                    shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                    return Status::hip_error("build head screen", hipGetErrorString(err), __FILE__, __LINE__);
                }
                ex.head_screen_source = lm_slot.payload.exl3.codes;
                ex.head_screen_mode = plan.head_screen_mode;
                ex.head_screen_hot = plan.head_screen_hot;
            } else {
                ex.head_screen_codes = {};
                ex.head_screen_scales = {};
                st = arena.rewind(checkpoint, upload_stream);
                if (!st.ok()) {
                    shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
                    return st;
                }
            }
        }

        hipError_t serr = hipStreamSynchronize(upload_stream);
        if (serr != hipSuccess) {
            shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
            return Status::hip_error("hipStreamSynchronize program upload",
                                      hipGetErrorString(serr), __FILE__, __LINE__);
        }
        shelf::gpu::discard_cleanup_result(hipStreamDestroy(upload_stream));
    }

    const auto& cvec_host = ::shelf::cvec::host_table();
    if (cvec_host.loaded) {
        const uint32_t num_layers = ex.model.geometry.num_layers;
        if (cvec_host.last_layer >= num_layers) {
            std::fprintf(stderr, "[cvec] WARNING: layer %u outside model range [0, %u)\n",
                         cvec_host.last_layer, num_layers);
        }
        const bool cvec_intersects =
            ex.direct_only ? (cvec_host.first_layer < num_layers)
                           : cvec_host.intersects(ex.program_set.programs, num_layers);
        if (!cvec_intersects) {
            std::fprintf(stderr, "[cvec] WARNING: no selected layers in this program, skipping upload\n");
        } else if (cvec_host.hidden == static_cast<uint32_t>(ex.model.geometry.hidden_size)) {
            Status cvec_status = ::shelf::cvec::upload_device_table(ex.cvec_device, arena.device());
            if (!cvec_status.ok()) {
                (void)executor_shutdown(ex);
                return cvec_status;
            }
        } else {
            std::fprintf(stderr,
                         "[cvec] WARNING: skipping control vector (hidden=%u != model hidden=%zu)\n",
                         cvec_host.hidden, ex.model.geometry.hidden_size);
        }
    }

    if (plan.post_create) {
        Status post_st = plan.post_create(ex);
        if (!post_st.ok()) return post_st;
    }

    if (ex.external_input_device_preparer && ex.external_input_device_launcher &&
        ex.external_input_row_id_stride != 0u && ex.input_hidden.data<void>() != nullptr) {
        const std::size_t row_id_bytes =
            config.staging_slots() * static_cast<std::size_t>(Npad) * ex.external_input_row_id_stride *
            sizeof(uint64_t);
        auto device = gpu::ScopedDevice::create(ex.input_hidden.physical_device());
        if (!device.ok()) return device.status();
        void* row_ids_host = nullptr;
        void* row_ids_dev = nullptr;
        const hipError_t alloc_err = hipHostMalloc(
            &row_ids_host, row_id_bytes, hipHostMallocMapped | hipHostMallocCoherent);
        if (alloc_err == hipSuccess && row_ids_host != nullptr) {
            const hipError_t ptr_err =
                hipHostGetDevicePointer(&row_ids_dev, row_ids_host, 0);
            if (ptr_err == hipSuccess && row_ids_dev != nullptr) {
                ex.external_input_stateless = nullptr;
                ex.external_input_row_ids_staging = row_ids_host;
                ex.external_input_row_ids_device = row_ids_dev;
                ex.external_input_row_ids_staging_bytes = row_id_bytes;
                if (ex.external_input_device_slice_preparer &&
                    ex.external_input_device_row_id_launcher &&
                    ex.external_input_device_slice_bytes != 0u) {
                    const std::size_t slice_bytes =
                        config.staging_slots() *
                        static_cast<std::size_t>(config.max_scheduled_requests) *
                        ex.external_input_device_slice_bytes;
                    void* slices_host = nullptr;
                    void* slices_dev = nullptr;
                    if (hipHostMalloc(&slices_host, slice_bytes,
                                      hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess &&
                        slices_host != nullptr &&
                        hipHostGetDevicePointer(&slices_dev, slices_host, 0) == hipSuccess &&
                        slices_dev != nullptr) {
                        ex.external_input_device_slices_staging = slices_host;
                        ex.external_input_device_slices_device = slices_dev;
                        ex.external_input_device_slices_staging_bytes = slice_bytes;
                    } else {
                        (void)hipGetLastError();
                        if (slices_host != nullptr) {
                            shelf::gpu::discard_cleanup_result(hipHostFree(slices_host));
                        }
                        ex.external_input_device_slice_preparer = nullptr;
                        ex.external_input_device_row_id_launcher = nullptr;
                        ex.external_input_device_slice_bytes = 0u;
                    }
                }
            } else {
                (void)hipGetLastError();
                shelf::gpu::discard_cleanup_result(hipHostFree(row_ids_host));
                ex.external_input_device_preparer = nullptr;
                ex.external_input_device_launcher = nullptr;
                ex.external_input_device_slice_preparer = nullptr;
                ex.external_input_device_row_id_launcher = nullptr;
                ex.external_input_row_id_stride = 0u;
                ex.external_input_device_slice_bytes = 0u;
            }
        } else {
            (void)hipGetLastError();
            ex.external_input_device_preparer = nullptr;
            ex.external_input_device_launcher = nullptr;
            ex.external_input_device_slice_preparer = nullptr;
            ex.external_input_device_row_id_launcher = nullptr;
            ex.external_input_row_id_stride = 0u;
            ex.external_input_device_slice_bytes = 0u;
        }
    }

    if (ex.input_hidden.data<void>() != nullptr && ex.external_input_row_ids_device == nullptr) {
        auto staging_status = allocate_external_input_staging(ex);
        if (!staging_status.ok()) return staging_status;
    }

    return ex;
}

Result<Executor> create_executor(
    ExecutorModelInput&& input,
    SequenceSlotPool& sequence_pool,
    GdnStatePool& gdn_state_pool,
    PagedKVPool& kv_pool,
    gpu::GpuArena& arena,
    const ExecutorConfig& config) {
    auto plan_res = plan_executor(std::move(input), sequence_pool.max_sequences(), config);
    if (!plan_res.ok()) return plan_res.status();
    return create_executor_from_plan(
        plan_res.release(), sequence_pool, gdn_state_pool, kv_pool, arena);
}

Result<Executor> create_executor(
    ModelDefinition&& definition,
    SequenceSlotPool& sequence_pool,
    GdnStatePool& gdn_state_pool,
    PagedKVPool& kv_pool,
    gpu::GpuArena& arena) {
    auto plan_res = plan_executor(std::move(definition), sequence_pool.max_sequences());
    if (!plan_res.ok()) return plan_res.status();
    return create_executor_from_plan(
        plan_res.release(), sequence_pool, gdn_state_pool, kv_pool, arena);
}

Result<BatchExecutionOutput> complete_batch(
    Executor& executor,
    PendingBatch&& pending,
    hipStream_t stream) {
    (void)stream;
    if (pending.done == nullptr) {
        return Status::invalid_state("pending has no completion", __FILE__, __LINE__);
    }
    if (pending.submission_id == 0u ||
        executor.active_submission_id != pending.submission_id) {
        return Status::invalid_state(
            "pending batch does not belong to active executor submission",
            __FILE__, __LINE__);
    }
    auto poison_pending = [&]() noexcept {
        const auto released = executor.release_resident_decode();
        if (!released.ok()) std::fprintf(stderr, "resident decode shutdown failed: %s\n", released.message().c_str());
        for (uint32_t i = 0; i < pending.commit_count; ++i) {
            poison_if_current(pending.commits[i].sequence, pending.commits[i].handle);
        }
    };
    hipEvent_t done = pending.done;
    if (done == nullptr) {
        return Status::invalid_state("pending has no completion event", __FILE__, __LINE__);
    }
    hipError_t se = executor.cpu_moe ? hipEventSynchronize(done) : hipStreamSynchronize(stream);
    if (se != hipSuccess) {
        poison_pending();
        executor.active_submission_id = 0u;
        shelf::gpu::discard_cleanup_result(hipEventDestroy(done));
        pending.done = nullptr;
        return Status::hip_error("hipEventSynchronize", hipGetErrorString(se), __FILE__, __LINE__);
    }
    hipError_t de = hipEventDestroy(done);
    pending.done = nullptr;
    if (de != hipSuccess) {
        poison_pending();
        executor.active_submission_id = 0u;
        return Status::hip_error("hipEventDestroy", hipGetErrorString(de), __FILE__, __LINE__);
    }

    if (executor.cpu_moe) {
        auto st = executor.cpu_moe->status();
        if (!st.ok()) {
            poison_pending();
            executor.active_submission_id = 0u;
            return st;
        }
    }
    auto* host_status = static_cast<uint32_t*>(executor.host_status_staging);
    if (host_status == nullptr) {
        poison_pending();
        executor.active_submission_id = 0u;
        return Status::invalid_state("host status staging not allocated", __FILE__,
                                     __LINE__);
    }
    const uint32_t status = host_status[pending.staging_slot];
    if (status != static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE)) {
        poison_pending();
        executor.active_submission_id = 0u;
        std::string message = "host program execution failed: status=";
        message += std::to_string(status);
        if (status == static_cast<uint32_t>(::shelf::runtime::ProgramStatus::NUMERIC_ERROR))
            message += " (a kernel reported a non-finite value: the run is stopped)";
        return Status::invalid_state(message.c_str(), __FILE__, __LINE__);
    }

    for (uint32_t i = 0; i < pending.commit_count; ++i) {
        const PendingRequestCommit& c = pending.commits[i];
        if (c.sequence == nullptr) {
            poison_pending();
            executor.active_submission_id = 0u;
            return Status::invalid_state("pending request sequence is null", __FILE__, __LINE__);
        }
        auto st = validate_sequence_append_commit(*c.sequence, c.handle, c.committed_tokens);
        if (!st.ok()) {
            poison_pending();
            executor.active_submission_id = 0u;
            return st;
        }
    }

    for (uint32_t i = 0; i < pending.commit_count; ++i) {
        const PendingRequestCommit& c = pending.commits[i];
        auto st = commit_sequence_append(*c.sequence, c.handle, c.committed_tokens);
        if (!st.ok()) {
            poison_pending();
            executor.active_submission_id = 0u;
            return st;
        }
    }

    executor.active_submission_id = 0u;
    if (executor.after_batch) {
        Status after = executor.after_batch(stream);
        if (!after.ok()) {
            poison_pending();
            return after;
        }
    }
    BatchExecutionOutput out = std::move(pending.output);
    pending.commits = nullptr;
    pending.commit_count = 0;
    pending.submission_id = 0;
    pending.output = BatchExecutionOutput{};
    return out;
}

Result<BatchExecutionOutput> complete_batch_with_samples(
    Executor& executor, PendingBatch&& pending, hipStream_t stream, uint32_t count) {
    const std::size_t bytes = static_cast<std::size_t>(count) * sizeof(int32_t);
    const bool fits = count <= pending.output.num_outputs &&
        bytes <= executor.host_sampled_staging_bytes &&
        (count == 0u || executor.host_sampled_staging != nullptr);
    hipError_t copy = hipSuccess;
    if (fits && count != 0u) {
        copy = hipMemcpyAsync(executor.host_sampled_staging,
                              pending.output.sampled_tokens.data<int32_t>(),
                              bytes, hipMemcpyDeviceToHost, stream);
    }
    auto completed = complete_batch(executor, std::move(pending), stream);
    if (executor.cpu_moe && copy == hipSuccess && fits && count != 0u) {
        copy = hipStreamSynchronize(stream);
    }
    if (!completed.ok()) return completed.status();
    if (!fits) return Status::out_of_range("sample staging size mismatch", __FILE__, __LINE__);
    if (copy != hipSuccess) {
        return Status::hip_error("batch sample copy", hipGetErrorString(copy), __FILE__, __LINE__);
    }
    return completed;
}

Status release_pending_batch_async(
    Executor& executor,
    PendingBatch&& pending) noexcept {
    if (pending.done == nullptr) {
        return Status::invalid_state("pending has no completion", __FILE__, __LINE__);
    }
    if (pending.submission_id == 0u ||
        executor.active_submission_id != pending.submission_id) {
        return Status::invalid_state(
            "pending batch does not belong to active executor submission",
            __FILE__, __LINE__);
    }
    if (executor.cpu_moe || executor.after_batch) {
        return Status::unsupported("async batch release requires direct gpu execution",
                                   __FILE__, __LINE__);
    }
    auto poison_pending = [&]() noexcept {
        const auto released = executor.release_resident_decode();
        if (!released.ok()) std::fprintf(stderr, "resident decode shutdown failed: %s\n", released.message().c_str());
        for (uint32_t i = 0; i < pending.commit_count; ++i) {
            poison_if_current(pending.commits[i].sequence, pending.commits[i].handle);
        }
    };
    if (executor.external_input_preparer || executor.execution_status.dim(0) > 1u) {
        const hipError_t sync = hipEventSynchronize(pending.done);
        if (sync != hipSuccess) {
            poison_pending();
            executor.active_submission_id = 0u;
            return Status::hip_error("wait for executor workspace", hipGetErrorString(sync),
                                     __FILE__, __LINE__);
        }
    }
    hipError_t de = hipEventDestroy(pending.done);
    pending.done = nullptr;
    if (de != hipSuccess) {
        poison_pending();
        executor.active_submission_id = 0u;
        return Status::hip_error("hipEventDestroy", hipGetErrorString(de), __FILE__, __LINE__);
    }
    for (uint32_t i = 0; i < pending.commit_count; ++i) {
        const PendingRequestCommit& c = pending.commits[i];
        if (c.sequence == nullptr) {
            poison_pending();
            executor.active_submission_id = 0u;
            return Status::invalid_state("pending request sequence is null", __FILE__, __LINE__);
        }
        auto st = validate_sequence_append_commit(*c.sequence, c.handle, c.committed_tokens);
        if (!st.ok()) {
            poison_pending();
            executor.active_submission_id = 0u;
            return st;
        }
    }
    for (uint32_t i = 0; i < pending.commit_count; ++i) {
        const PendingRequestCommit& c = pending.commits[i];
        auto st = commit_sequence_append(*c.sequence, c.handle, c.committed_tokens);
        if (!st.ok()) {
            poison_pending();
            executor.active_submission_id = 0u;
            return st;
        }
    }
    executor.active_submission_id = 0u;
    pending.commits = nullptr;
    pending.commit_count = 0;
    pending.submission_id = 0;
    pending.output = BatchExecutionOutput{};
    return Status::make_ok();
}

Result<PendingBatch> submit_batch(
    Executor& executor,
    const ScheduledBatch& batch,
    hipStream_t stream) {
    ExecuteBatchOptions options;
    return submit_batch(executor, batch, stream, options);
}

Result<PendingBatch> submit_batch(
    Executor& executor,
    const ScheduledBatch& batch,
    hipStream_t stream,
    const ExecuteBatchOptions& options) {
    if (executor.kv_pool != nullptr && executor.kv_pool->has_pending_host_epoch_updates()) {
        Status st = executor.kv_pool->sync_host_page_epochs(stream);
        if (!st.ok()) {
            const auto released = executor.release_resident_decode();
            return released.ok() ? st : released;
        }
    }
    auto result = submit_co_batch(executor, batch, stream, options);
    if (!result.ok() && executor.active_submission_id == 0u) {
        const Status released = executor.release_resident_decode();
        if (!released.ok()) return released;
    }
    return result;
}

Result<BatchExecutionOutput> execute_batch(
    Executor& executor,
    const ScheduledBatch& batch,
    hipStream_t stream) {
    ExecuteBatchOptions options;
    return execute_batch(executor, batch, stream, options);
}

Result<BatchExecutionOutput> execute_batch(
    Executor& executor,
    const ScheduledBatch& batch,
    hipStream_t stream,
    const ExecuteBatchOptions& options) {
    auto pr = submit_batch(executor, batch, stream, options);
    if (!pr.ok()) return pr.status();
    PendingBatch pending = pr.release();
    return complete_batch(executor, std::move(pending), stream);
}


Status replay_qsa_spec_state(Executor& executor, const QsaSpecReplayRequest& request,
                             hipStream_t stream) {
    if (request.rows == 0u) return Status::make_ok();
    if (executor.qsa_state_pool == nullptr) {
        return Status::invalid_argument("replay_qsa_spec_state: no QSA state pool",
                                        __FILE__, __LINE__);
    }
    if (!executor.program_set_ready && !executor.direct_only) {
        return Status::invalid_state("replay_qsa_spec_state: program set is not ready",
                                     __FILE__, __LINE__);
    }
    if (request.history == nullptr || request.history->key_journal == nullptr ||
        request.history->journal_state_stride == 0u || request.row_map == nullptr ||
        request.positions == nullptr) {
        return Status::invalid_argument("replay_qsa_spec_state: incomplete request",
                                        __FILE__, __LINE__);
    }
    ::shelf::execution::HostExecutionContext ctx{};
    ctx.model_state = executor.host_model_state;
    ctx.state_views = executor.host_model_state.state_table;
    ctx.host_parameters = executor.host_parameter_slots.data();
    ctx.host_parameter_count = static_cast<uint32_t>(executor.host_parameter_slots.size());
    ctx.rope_inv_freq = executor.rope_inv_freq.data<double>();
    ctx.actual_rows = request.rows;
    ctx.spec.qsa_spec_history = *request.history;
    ctx.spec.qsa_replay.row_map = request.row_map;
    ctx.spec.qsa_replay.positions = request.positions;
    ctx.spec.qsa_replay.rows = request.rows;
    ctx.spec.qsa_replay.slot = request.slot;
    if (executor.config.direct_forward.qsa_replay != nullptr &&
        (executor.direct_only || !force_legacy_graph_enabled())) {
        return executor.config.direct_forward.qsa_replay(
            executor.config.direct_forward.state.get(), ctx, stream);
    }
    if (!executor.program_set_ready) {
        return Status::invalid_state("replay_qsa_spec_state: no direct QSA replay hook",
                                     __FILE__, __LINE__);
    }
    const ::shelf::runtime::Program* program = nullptr;
    for (const auto& candidate : executor.program_set.programs) {
        for (const auto& binding : candidate.dispatches) {
            if (binding.kernel_id == ::shelf::runtime::KernelId::QSA_KEY_CACHE) {
                program = &candidate;
                break;
            }
        }
        if (program != nullptr) break;
    }
    if (program == nullptr)
        return Status::invalid_state(
            "qsa state replay: program has no QSA_KEY_CACHE dispatch", __FILE__, __LINE__);
    for (const auto& binding : program->dispatches) {
        if (binding.kernel_id != ::shelf::runtime::KernelId::QSA_KEY_CACHE) continue;
        auto result = ::shelf::execution::try_launch_qsa_key_cache(*program, binding, ctx,
                                                                  stream);
        if (!result.ok()) return result.status();
        if (result.value().kind != ::shelf::execution::OptimizedLaunchKind::Launched) {
            return Status::unsupported(
                "replay_qsa_spec_state: QSA key cache did not launch", __FILE__,
                __LINE__);
        }
    }
    return Status::make_ok();
}

DecodeStatus poll_decode(const Executor& executor, uint64_t generation) noexcept {
    if (generation == 0u) return DecodeStatus::Pending;
    const uint32_t published = ::shelf::runtime::stream_signal_load(
        executor.completion_signal);
    if (published != static_cast<uint32_t>(generation / executor.config.staging_slots())) {
        return DecodeStatus::Pending;
    }
    const auto* host_status =
        static_cast<const uint32_t*>(executor.host_status_staging);
    if (host_status == nullptr) return DecodeStatus::Error;
    return host_status[generation % executor.config.staging_slots()] ==
                   static_cast<uint32_t>(::shelf::runtime::ProgramStatus::COMPLETE)
               ? DecodeStatus::Complete
               : DecodeStatus::Error;
}

Status set_loop_think_state(
    Executor& executor,
    SequenceSlotId slot,
    uint32_t value,
    hipStream_t stream) {
    uint32_t* state = executor.loop_think_state.data<uint32_t>();
    if (state == nullptr || executor.loop_think_state.ndim() == 0u ||
        slot >= executor.loop_think_state.dim(0)) {
        return Status::make_ok();
    }
    const hipError_t err =
        ::shelf::kernel::launch_looped_think_state_set(state, slot, value, stream);
    if (err != hipSuccess) {
        return Status::hip_error("set_loop_think_state", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status commit_loop_think_row(
    Executor& executor,
    SequenceSlotId slot,
    uint32_t winning_row,
    hipStream_t stream) {
    uint32_t* state = executor.loop_think_state.data<uint32_t>();
    const uint32_t* mask = executor.loop_think_mask.data<uint32_t>();
    if (state == nullptr || mask == nullptr ||
        executor.loop_think_state.ndim() == 0u ||
        executor.loop_think_mask.ndim() == 0u ||
        slot >= executor.loop_think_state.dim(0) ||
        winning_row >= executor.loop_think_mask.dim(0)) {
        return Status::make_ok();
    }
    const hipError_t err = ::shelf::kernel::launch_looped_think_commit_from_mask(
        state, slot, mask, winning_row, stream);
    if (err != hipSuccess) {
        return Status::hip_error("commit_loop_think_row", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace runtime
}  // namespace shelf
