#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/runtime/dflash2/context_state.h>
#include <shelf/runtime/dflash2/executor.h>
#include <shelf/runtime/executor.h>
#include <shelf/inference/state/spec_state_history.h>
#include <shelf/runtime/spec/gdn_spec_history.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/runtime/dflash2/dflash2_spec_config.h>
#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/gdn_conv_dispatch.h>
#include <shelf/inference/execution/gdn_recurrence_dispatch.h>
#include <shelf/inference/execution/kv_append_dispatch.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/inference/execution/sampling_dispatch.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <cstddef>
#include <cstdint>

#include <array>
#include <functional>
#include <span>
#include <vector>

namespace shelf::runtime {

class OnlineNgramMatcher;

Status gather_spec_kv_path(PagedSequenceState& sequence, uint32_t position,
                           std::span<const uint32_t> rows, hipStream_t stream);

constexpr uint32_t kDFlash2SpecMaxVerifyRows = 512u;

constexpr uint32_t dflash2_session_rows(std::size_t block_size, uint32_t drafts,
                                        uint32_t tree_budget = 0u) noexcept {
    const uint32_t wanted = drafts + 1u;
    const uint32_t chain = block_size == 0u ? wanted
        : (wanted < block_size ? wanted : static_cast<uint32_t>(block_size));
    return tree_budget > chain ? tree_budget : chain;
}
constexpr uint32_t dflash2_batch_max_rows(
    std::size_t block_size,
    uint32_t drafts,
    uint32_t sessions,
    uint32_t max_concurrent_requests = 0u,
    uint32_t tree_budget = 0u, uint32_t copy_drafts = 0u) noexcept {
    const uint32_t s = sessions == 0u ? 1u : sessions;
    const uint32_t session_rows = dflash2_session_rows(block_size, drafts, tree_budget);
    const uint32_t extra_decode =
        max_concurrent_requests > s ? max_concurrent_requests - s : 0u;
    const uint64_t base_total = static_cast<uint64_t>(s) * session_rows + extra_decode;
    const uint64_t copy_total =
        copy_drafts > 0u ? static_cast<uint64_t>(copy_drafts) + 1u : 0u;
    const uint64_t total = base_total < copy_total ? copy_total : base_total;
    return total > kDFlash2SpecMaxVerifyRows
        ? kDFlash2SpecMaxVerifyRows
        : static_cast<uint32_t>(total);
}
constexpr uint32_t dflash2_prefill_tail_position(uint32_t prompt_count, uint32_t page_tokens) noexcept {
    return page_tokens != 0u && prompt_count > page_tokens
        ? (prompt_count - 1u) / page_tokens * page_tokens : 0u;
}

constexpr uint32_t dflash2_prefill_chunk_end(
    uint32_t begin, uint32_t count, uint32_t limit, uint32_t last_boundary,
    uint32_t checkpoint, uint32_t second_checkpoint, uint32_t junction) noexcept {
    if (begin >= count) return count;
    uint32_t end = limit < count - begin ? begin + limit : count;
    for (uint32_t pos : {last_boundary, checkpoint, second_checkpoint, junction}) {
        if (pos > begin && pos < end) end = pos;
    }
    return end;
}

constexpr uint64_t kDFlash2SpecHistoryBytesMax = (9ull * 1024ull * 1024ull * 1024ull) / 4ull;
constexpr uint32_t kDFlash2NoSessionSlot = 0xFFFFFFFFu;

constexpr uint32_t kDFlash2NoThinkingAllowance = 0xFFFFFFFFu;

using ::shelf::runtime::DFlash2SpecDecoderConfig;

struct DFlash2SpecTiming;

struct DFlash2GdnRankBinding {
    GdnStatePool* pool = nullptr;
    gpu::GpuArena* arena = nullptr;
    hipStream_t stream = nullptr;
    int device = -1;
    const ::shelf::kernel::ModelDispatchStateView* model_state = nullptr;
    Executor* executor = nullptr;
};

struct DFlash2GdnRankState {
    GdnStatePool* pool = nullptr;
    hipStream_t stream = nullptr;
    int device = -1;
    uint32_t gdn_key_heads = 0u;
    Executor* executor = nullptr;
    ::shelf::state::SpecStatePools spec_pools;
    ::shelf::state::SpecStateHistory spec_state;
    int32_t* replay_rows = nullptr;
    uint32_t* replay_positions = nullptr;
    void* conv_snapshot = nullptr;
    void* rec_snapshot = nullptr;
    std::size_t conv_bytes = 0u;
    std::size_t rec_bytes = 0u;
    GdnSpecHistory history;
    int32_t* tree_parent = nullptr;
    uint32_t* tree_offsets = nullptr;
    uint32_t* tree_ancestors = nullptr;
    uint32_t* tree_rope = nullptr;
    uint32_t* tree_committed_end = nullptr;
    int32_t* tree_predecessors = nullptr;
    int32_t* tree_selected = nullptr;
    float* tree_scores = nullptr;
    shelf::kernel::DFlash2AdaptiveTreeDeviceOut* adaptive_tree_dev = nullptr;
    float* compact_delta = nullptr;
    float* compact_k = nullptr;
    float* compact_a = nullptr;
    uint64_t compact_delta_layer_stride = 0u;
    uint64_t compact_k_layer_stride = 0u;
    uint64_t compact_a_layer_stride = 0u;
    ::shelf::runtime::DeviceRequestDescriptor* commit_request = nullptr;
    const ::shelf::kernel::ModelDispatchStateView* model_state = nullptr;
};

struct DFlash2SpecWorkspace {
    std::vector<DFlash2GdnRankState> gdn_ranks;
    uint64_t gdn_snapshot_bytes = 0u;
    uint64_t gdn_compact_bytes = 0u;
    uint32_t gdn_key_heads = 0u;
    int32_t* verify_token_ids_device = nullptr;
    int32_t* decision_staging_device = nullptr;
    int32_t* verify_upload_host_pinned = nullptr;
    int32_t* decision_host_pinned = nullptr;
    int host_pinned_device = -1;
    hipEvent_t draft_start_event = nullptr;
    hipEvent_t draft_stop_event = nullptr;
    hipEvent_t verify_start_event = nullptr;
    hipEvent_t verify_stop_event = nullptr;
    hipEvent_t adaptive_tree_ready_event = nullptr;
    bool initialized = false;
};

struct DFlash2SpecDecoder {
    Executor* target = nullptr;
    dflash2::DFlash2Executor* draft = nullptr;
    dflash2::DFlash2ContextState* context = nullptr;
    PagedSequenceState* sequence = nullptr;
    hipStream_t stream = nullptr;
    DFlash2SpecDecoderConfig config;

    std::vector<DFlash2GdnRankState> gdn_ranks;
    TpBatchHook* tp_hook = nullptr;
    uint64_t gdn_snapshot_bytes = 0u;
    uint64_t gdn_compact_bytes = 0u;

    uint32_t gdn_key_heads = 0u;

    uint32_t hidden_size = 0u;
    int32_t* verify_token_ids_device = nullptr;
    int32_t* decision_staging_device = nullptr;
    int32_t* verify_upload_host_pinned = nullptr;
    int32_t* decision_host_pinned = nullptr;
    int host_pinned_device = -1;
    bool device_token_bridge = false;
    bool host_proposal_visibility = false;
    std::vector<int32_t> token_history;
    hipEvent_t draft_start_event = nullptr;
    hipEvent_t draft_stop_event = nullptr;
    hipEvent_t verify_start_event = nullptr;
    hipEvent_t verify_stop_event = nullptr;
    hipEvent_t adaptive_tree_ready_event = nullptr;
    bool initialized = false;
    DFlash2SpecTiming* timing = nullptr;
    bool owns_workspace = false;


    SamplingConfig sampling{};
    uint64_t sample_index = 0u;
    const int32_t* presence_tokens = nullptr;
    uint32_t presence_token_count = 0u;
};

Result<DFlash2SpecWorkspace> create_dflash2_spec_workspace_for_drafts(
    Executor& target,
    uint32_t draft_max_drafts,
    GdnStatePool& gdn_pool,
    gpu::GpuArena& arena,
    const DFlash2SpecDecoderConfig& config,
    hipStream_t stream,
    const std::vector<DFlash2GdnRankBinding>* tp_ranks = nullptr,
    // false: skip the decoder-private history / compact log that only
    // dflash2_spec_step uses (batched serve keeps them in the batch context).
    bool step_buffers = true,
    // Per-rank recurrent snapshot buffers owned by another workspace (sessions share
    // one); nullptr allocates a private one.
    const std::vector<void*>* shared_rec_snapshots = nullptr);

Result<DFlash2SpecWorkspace> create_dflash2_spec_workspace(
    Executor& target,
    dflash2::DFlash2Executor& draft,
    GdnStatePool& gdn_pool,
    gpu::GpuArena& arena,
    const DFlash2SpecDecoderConfig& config,
    hipStream_t stream,
    const std::vector<DFlash2GdnRankBinding>* tp_ranks = nullptr);

Status shutdown_dflash2_spec_workspace(DFlash2SpecWorkspace& workspace) noexcept;

Status bind_dflash2_spec_workspace(
    DFlash2SpecDecoder& decoder,
    const DFlash2SpecWorkspace& workspace);

Result<DFlash2SpecDecoder> create_dflash2_spec_decoder(
    Executor& target,
    dflash2::DFlash2Executor& draft,
    dflash2::DFlash2ContextState& context,
    PagedSequenceState& sequence,
    GdnStatePool& gdn_pool,
    gpu::GpuArena& arena,
    const DFlash2SpecDecoderConfig& config,
    hipStream_t stream,
    const std::vector<DFlash2GdnRankBinding>* tp_ranks = nullptr,
    TpBatchHook* tp_hook = nullptr,
    DFlash2SpecWorkspace* workspace = nullptr);

Status dflash2_spec_decoder_shutdown(DFlash2SpecDecoder& decoder) noexcept;

void dflash2_spec_decoder_set_sampling(DFlash2SpecDecoder& decoder,
                                       const SamplingConfig& sampling);

bool dflash2_gdn_rank_chunk_geometry_supported(
    std::size_t rank_count,
    bool tree,
    uint32_t key_heads,
    uint32_t num_v_heads,
    uint32_t head_k,
    uint32_t head_v,
    const TensorParallelContext* tp = nullptr) noexcept;

bool dflash2_chunk_geometry_supported(const DFlash2SpecDecoder& decoder) noexcept;

struct DFlash2PrefillOutput {
    int32_t pending_token = -1;
};

struct DFlash2InlineTailCapture {
    uint32_t tail_position = 0u;
    uint32_t destination_slot = 0u;
    std::span<const PrefixBoundaryCapturePlan> per_rank{};
    std::function<Status(uint32_t)> on_tail_captured{};
};

struct DFlash2MultimodalPrefill {
    const uint32_t* embed_positions = nullptr;
    uint32_t num_embeds = 0u;
    uint32_t hidden_size = 0u;
    const bf16_t* embeds_dev = nullptr;
    std::vector<const bf16_t*> tp_embeds_dev;
};

Result<DFlash2PrefillOutput> dflash2_spec_prefill(
    DFlash2SpecDecoder& decoder,
    const int32_t* prompt_tokens,
    uint32_t prompt_count,
    uint32_t prefix_tokens = 0u,
    uint32_t page_tokens = 0u,
    const std::function<void(uint32_t)>& on_chunk_complete = {},
    uint32_t checkpoint_position = 0u,
    uint32_t second_checkpoint_position = 0u,
    const uint32_t* token_bitmask = nullptr,
    const DFlash2InlineTailCapture* inline_tail_capture = nullptr,
    uint32_t junction_position = 0u,
    bool defer_context = false,
    const DFlash2MultimodalPrefill* mm_prefill = nullptr);

struct DFlash2TargetSnapshot {
    uint32_t position = 0u;
    uint32_t block_count = 0u;
    bool valid = false;
};

struct DFlash2SpecTiming {
    double prompt_sync_ms = 0.0;
    double draft_ms = 0.0;
    double draft_d2h_ms = 0.0;
    double draft_gpu_ms = 0.0;
    double proposal_wait_ms = 0.0;
    double proposal_copy_ms = 0.0;
    double gdn_snapshot_ms = 0.0;
    double tree_select_ms = 0.0;
    double tree_retained_mass = 0.0;
    uint64_t tree_probability_rows = 0u;
    double tree_walk_ms = 0.0;
    double tree_commit_ms = 0.0;
    double tree_restore_ms = 0.0;
    double tree_gather_ms = 0.0;
    double tree_append_ms = 0.0;
    double verify_ms = 0.0;
    double verify_gpu_ms = 0.0;
    double decision_wait_ms = 0.0;
    double decision_copy_ms = 0.0;
    double gdn_restore_ms = 0.0;
    double rerun_ms = 0.0;
    double dflash_commit_ms = 0.0;
    double round_ms = 0.0;
    uint32_t rounds = 0u;
    uint32_t full_accepts = 0u;
    uint32_t partial_accepts = 0u;
    uint32_t tree_replays = 0u;
    uint32_t accepted_drafts = 0u;
    uint32_t generated_tokens = 0u;
    uint32_t dflash_prefix_full_accepts = 0u;
    uint64_t verify_rows_total = 0u;
    uint64_t gdn_history_bytes = 0u;
};

struct DFlash2SpecIterationOutput {
    std::array<int32_t, kDFlash2SpecMaxVerifyRows> emitted{};
    uint32_t emitted_count = 0u;
    int32_t pending_token = -1;
    uint32_t num_drafts = 0u;
    uint32_t num_dflash_drafts = 0u;
    uint32_t num_accepted = 0u;
    bool finished = false;
};

Result<DFlash2SpecIterationOutput> dflash2_spec_step(
    DFlash2SpecDecoder& decoder,
    int32_t pending_token,
    uint32_t remaining_tokens,
    uint32_t proposal_drafts = 0u,
    const int32_t* precomputed_drafts = nullptr,
    uint32_t verify_limit = UINT32_MAX,
    int32_t stop_after_token = -1,
    OnlineNgramMatcher* matcher = nullptr);

Result<DFlash2SpecIterationOutput> dflash2_spec_step_tree(
    DFlash2SpecDecoder& decoder, int32_t pending_token, uint32_t remaining_tokens,
    uint32_t verify_limit = UINT32_MAX, int32_t stop_after_token = -1,
    OnlineNgramMatcher* matcher = nullptr);

struct DFlash2SpecBatchCompact {
    float* delta = nullptr;
    float* k = nullptr;
    float* a = nullptr;
    uint64_t delta_layer_stride = 0u;
    uint64_t k_layer_stride = 0u;
    uint64_t a_layer_stride = 0u;
};

struct DFlash2BatchTreeMetadata {
    int32_t* parent = nullptr;
    uint32_t* depth = nullptr;
    uint32_t* ancestor_offsets = nullptr;
    uint32_t* ancestor_positions = nullptr;
    uint32_t* rope_positions = nullptr;
    uint32_t* committed_end = nullptr;
    int32_t* replay_rows = nullptr;
    float* probability_scratch = nullptr;
};

struct DFlash2SpecBatchContext {
    std::vector<GdnSpecHistory> history;
    std::vector<::shelf::state::SpecStatePools> spec_pools;
    std::vector<::shelf::state::SpecStateHistory> spec_state;
    std::vector<int32_t*> replay_rows;
    std::vector<uint32_t*> replay_positions;
    std::vector<DFlash2SpecBatchCompact> compact;
    std::vector<DFlash2BatchTreeMetadata> tree;
    std::vector<int32_t> tree_parent_host;
    std::vector<uint32_t> tree_depth_host;
    std::vector<uint32_t> tree_offsets_host;
    std::vector<uint32_t> tree_ancestors_host;
    std::vector<uint32_t> tree_rope_host;
    std::vector<uint32_t> tree_committed_end_host;
    std::vector<int32_t> tree_replay_host;
    uint32_t max_rows = 0u;
    uint32_t tree_budget = 0u;
    uint64_t history_bytes = 0u;
    uint64_t compact_bytes = 0u;
    bool initialized = false;
    int32_t* verify_token_ids_device = nullptr;
    int32_t* decision_staging_device = nullptr;
    int32_t* verify_upload_host_pinned = nullptr;
    int32_t* decision_host_pinned = nullptr;
    int host_pinned_device = -1;
    bool tree_budget_auto = false;
    bool adaptive = false;
};

Result<DFlash2SpecBatchContext> create_dflash2_spec_batch_context(
    const std::vector<DFlash2GdnRankBinding>& bindings,
    uint32_t max_rows, uint32_t tree_budget = 0u);

Status shutdown_dflash2_spec_batch_context(DFlash2SpecBatchContext& context) noexcept;

struct DFlash2SpecBatchSlot {
    DFlash2SpecDecoder* decoder = nullptr;
    int32_t anchor_token = 0;
    uint32_t num_drafts = 0u;
    uint32_t proposal_drafts = 0u;
    uint32_t remaining_tokens = 0u;
    uint32_t page_tokens = 0u;
    std::function<void()> capture_boundary;
    uint32_t thinking_allowance = kDFlash2NoThinkingAllowance;
    int32_t thinking_close_token = -1;
    int32_t thinking_forced_token = -1;
    bool thinking_force_unconditional = false;
    const uint32_t* token_bitmask = nullptr;
    uint32_t token_bitmask_row_stride_words = 0u;
    const int32_t* precomputed_drafts = nullptr;
    uint32_t max_accept_drafts = UINT32_MAX;
    int32_t stop_after_token = -1;
    bool disable_tree = false;
    bool batch_anchor_only = false;
    bool skip_context_append = false;
    uint32_t max_verify_rows = UINT32_MAX;
    int32_t phase_boundary = -1;
};

Result<std::vector<int32_t>> dflash2_spec_propose_slot(
    DFlash2SpecBatchContext& context, const DFlash2SpecBatchSlot& slot);

struct DFlash2SpecBatchOutput {
    std::vector<DFlash2SpecIterationOutput> slots;
    uint32_t total_rows = 0u;
    uint32_t rounds = 0u;
    double round_ms = 0.0;
    double draft_gpu_ms = 0.0;
    double verify_gpu_ms = 0.0;
};

struct DFlash2SpecBatchPreview {
    uint32_t verify_requests = 0u;
    uint32_t verify_rows = 0u;
    uint32_t tree_budget = 0u;
    bool tree_mode = false;
    bool bridge = false;
};

struct DFlash2SpecBatchPreparedSlot {
    DFlash2SpecDecoder* decoder = nullptr;
    DFlash2SpecBatchSlot slot{};
    int32_t anchor = 0;
    uint32_t drafts = 0u;
    uint32_t proposal_drafts = 0u;
    uint32_t remaining = 0u;
    uint32_t position = 0u;
    uint32_t max_tree_rows = 0u;
    uint32_t row_begin = 0u;
    uint32_t total_rows = 0u;
    uint64_t sample_index = 0u;
    uint32_t thinking_allowance = kDFlash2NoThinkingAllowance;
    int32_t thinking_close_token = -1;
    int32_t thinking_forced_token = -1;
    bool thinking_force_unconditional = false;
    bool batched = false;
    bool stopped = false;
    DFlash2Tree tree;
    std::array<int32_t, kMaxBlockSize - 1u> draft_tokens{};
};

struct DFlash2SpecBatchPrepared {
    std::vector<DFlash2SpecBatchPreparedSlot> plans;
    uint32_t row_offset = 0u;
    uint32_t verify_requests = 0u;
    uint32_t verify_rows = 0u;
    uint32_t total_rows = 0u;
    uint32_t tree_budget = 0u;
    bool tree_mode = false;
    bool pure_decode_mode = false;
    bool bridge = false;
    bool batch_timing = false;
    bool verify_events_recorded = false;
    std::chrono::steady_clock::time_point round_t0{};
    std::chrono::steady_clock::time_point phase_start{};
    DFlash2SpecDecoder* propose_leader = nullptr;
    DFlash2SpecDecoder* leader = nullptr;
    std::vector<int32_t> token_ids;
    std::vector<ScheduledRequest> requests;
    std::vector<ExecuteBatchOptions> options;
    double setup_ms = 0.0;
    double draft_ms = 0.0;
    double selection_ms = 0.0;
    double metadata_ms = 0.0;
    double verify_submit_ms = 0.0;
    double decision_wait_ms = 0.0;
    double explicit_sync_ms = 0.0;
    unsigned sync_errors = 0u;
};

Result<DFlash2SpecBatchPreview> dflash2_spec_preview_batch(
    const DFlash2SpecBatchContext& context,
    std::span<const DFlash2SpecBatchSlot> slots,
    uint32_t other_decoding_requests = 0u);

Result<DFlash2SpecBatchPrepared> dflash2_spec_prepare_batch(
    DFlash2SpecBatchContext& context,
    std::span<const DFlash2SpecBatchSlot> slots,
    uint32_t other_decoding_requests = 0u,
    uint32_t row_offset = 0u);

Result<DFlash2SpecBatchOutput> dflash2_spec_commit_batch(
    DFlash2SpecBatchContext& context,
    DFlash2SpecBatchPrepared& prepared,
    const int32_t* batch_sampled,
    const int32_t* batch_drafts = nullptr);

Result<DFlash2SpecBatchOutput> dflash2_spec_step_batch(
    DFlash2SpecBatchContext& context,
    std::span<const DFlash2SpecBatchSlot> slots,
    uint32_t other_decoding_requests = 0u);

}  // namespace shelf::runtime
