#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/runtime/online_ngram.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/spec_state_history.h>
#include <shelf/runtime/mtp/draft_geometry.h>
#include <shelf/runtime/graph/lowered_primitives.h>
#include <shelf/runtime/rope_profile.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/gdn_spec_history.h>
#include <shelf/runtime/scheduling_types.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <shelf/weights/matrix_weight.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace shelf {
namespace runtime {
namespace mtp {

constexpr uint32_t kMtpMaxDrafts = 31u;
constexpr uint32_t kMtpMaxPrefillRows = 512u;

enum class AsyncVerifyProfile : uint8_t { Standard, Extended, FlashNext };

struct MtpDrafterConfig {
    bool serial_verify = false;
    bool require_exact_logits = false;
    uint32_t num_drafts = 7;
    uint32_t max_seq_len = 0;
    uint32_t page_tokens = 16;
    uint32_t max_batch_rows = 0;
    // Draft attention window: the drafter sees the first `sink_tokens` plus the last
    // `window_tokens` of its own KV. 0 keeps the full context.
    uint32_t window_tokens = 0;
    uint32_t sink_tokens = 0;
    kernel::KVCacheDType kv_dtype = kernel::KVCacheDType::BF16;
    // Local KV heads for the draft ring. 0 keeps the target's global count.
    uint32_t local_kv_heads = 0;
    EffectiveRopeProfile rope_profile;
    // A batched context shares one history / compact log per rank, so its per-request
    // drafters leave those planes to the context.
    bool allocate_spec_buffers = true;
    uint32_t copy_drafts = 0u;
    uint32_t verify_drafts() const noexcept { return std::max(num_drafts, copy_drafts); }
};

struct MtpPrefillOutput {
    int32_t pending_token = -1;
};

struct MtpPrefillProgress {
    void* context = nullptr;
    void (*report)(void* context, uint32_t processed_tokens,
                   double elapsed_ms) = nullptr;
    // Polled between prefill chunks. Returning true aborts the prefill before the
    // next target forward, so a cancelled request does not finish the whole prompt.
    bool (*should_stop)(void* stop_context) = nullptr;
    void* stop_context = nullptr;
};

struct MtpPrefillBoundary {
    void* context = nullptr;
    Status (*save)(void* context, uint32_t position, hipStream_t stream) = nullptr;
    bool (*save_before_suffix)(void* context, uint32_t position) = nullptr;
};

struct MtpIterationOutput {
    std::array<int32_t, kMtpMaxDrafts + 1u> emitted{};
    uint32_t emitted_count = 0;
    int32_t pending_token = -1;
    uint32_t num_drafts = 0;
    uint32_t num_accepted = 0;
    bool finished = false;
};

struct MtpTiming {
    uint32_t mcu_auto_rounds = 0;
    uint32_t mcu_verify_rounds = 0;
    uint32_t mcu_ngram_replace_hits = 0;
    uint32_t mcu_ngram_extend_hits = 0;
    uint32_t mcu_ngram_full_skip_hits = 0;
    uint32_t rounds = 0;
    uint32_t full_accepts = 0;
    uint32_t partial_accepts = 0;
    uint32_t accepted_drafts = 0;
    uint32_t generated_tokens = 0;
    uint32_t verify_rows = 0;
    uint32_t gdn_restores = 0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double gdn_restore_ms = 0.0;
    double compact_replay_ms = 0.0;
    double round_ms = 0.0;
};


struct MtpDrafterInput;
struct MtpBatchBackend;

struct MtpGdnRankBinding {
    const state::GdnStatePool* pool = nullptr;
    gpu::GpuArena* arena = nullptr;
    hipStream_t stream = nullptr;
    int device = -1;
    Executor* executor = nullptr;
    const MtpDrafterInput* mtp_input = nullptr;
    uint32_t local_kv_heads = 0;
    uint32_t tp_rank = 0;
};

struct MtpGdnRankState {
    const state::GdnStatePool* pool = nullptr;
    hipStream_t stream = nullptr;
    int device = -1;
    GdnSpecHistory history;
    float* compact_delta = nullptr;
    float* compact_k = nullptr;
    float* compact_a = nullptr;
    std::uint64_t compact_delta_layer_stride = 0;
    std::uint64_t compact_k_layer_stride = 0;
    std::uint64_t compact_a_layer_stride = 0;
    ::shelf::runtime::DeviceRequestDescriptor* commit_request = nullptr;
    ::shelf::runtime::DeviceRequestDescriptor commit_request_host{};
    ::shelf::runtime::DeviceRequestDescriptor* commit_request_pinned = nullptr;
    std::uint32_t gdn_key_heads = 0;
    Executor* target = nullptr;
    ::shelf::state::SpecStatePools spec_pools{};
    ::shelf::state::SpecStateHistory spec_state{};
};

struct MtpShardedHeadInfo {
    bool enabled = false;
    uint32_t local_offset = 0u;
    uint32_t local_vocab = 0u;
    uint32_t global_vocab = 0u;
    uint32_t shard_count = 1u;
};

struct MtpShardedArgmaxSync {
    void* host_buffer = nullptr;
    std::array<void*, 8u> device_buffers{};
    uint32_t num_ranks = 0u;
    uint32_t next_slot = 0u;
};

struct MtpRankWorkerPool;
struct MtpRankWorkerPoolDeleter {
    void operator()(MtpRankWorkerPool* pool) const noexcept;
};

struct MtpDraftShared {
    MtpDraftGeometry geometry;
    std::unique_ptr<state::SequenceSlotPool> slot_pool;
    std::unique_ptr<state::GdnStatePool> gdn_pool;
    std::unique_ptr<state::PagedKVPool> kv_pool;
    Executor executor;
    int32_t* draft_proposals_device = nullptr;
    int32_t* draft_step_tokens_device = nullptr;
    uint32_t draft_proposals_stride = 0;
    uint8_t* mask_staging_pinned[2] = {nullptr, nullptr};
    std::size_t mask_staging_bytes = 0u;
    mutable uint8_t* ring_staging_pinned = nullptr;
    mutable std::size_t ring_staging_bytes = 0u;
    int32_t* proposals_pinned = nullptr;
    int32_t* proposals_pinned_device = nullptr;
    std::size_t proposals_pinned_elems = 0u;
    MtpShardedHeadInfo sharded_head{};
    bool initialized = false;
};

struct MtpDrafter;

struct MtpDraftPeer {
    Executor* executor = nullptr;
    state::PagedSequenceState* sequence = nullptr;
    hipStream_t stream = nullptr;
    int device = -1;
    std::unique_ptr<MtpDrafter> owner;
};

struct MtpDrafter {
    uint32_t window_tokens = 0u;
    uint32_t sink_tokens = 0u;
    uint32_t mask_bytes = 0u;
    uint32_t ring_pages = 0u;
    MtpDraftGeometry geometry;
    std::unique_ptr<state::SequenceSlotPool> slot_pool;
    std::unique_ptr<state::GdnStatePool> gdn_pool;
    std::unique_ptr<state::PagedKVPool> kv_pool;
    std::unique_ptr<state::PagedSequenceState> sequence;
    Executor executor;
    MtpDraftShared* shared_draft = nullptr;

    GdnSpecHistory gdn_history;
    float* compact_delta = nullptr;
    float* compact_k = nullptr;
    float* compact_a = nullptr;
    std::uint64_t compact_delta_layer_stride = 0;
    std::uint64_t compact_k_layer_stride = 0;
    std::uint64_t compact_a_layer_stride = 0;
    ::shelf::runtime::DeviceRequestDescriptor* commit_request = nullptr;
    ::shelf::runtime::DeviceRequestDescriptor commit_request_host{};
    ::shelf::runtime::DeviceRequestDescriptor* commit_request_pinned = nullptr;
    int32_t* draft_proposals_device = nullptr;
    int32_t* draft_step_tokens_device = nullptr;
    uint8_t* mask_staging_pinned[2] = {nullptr, nullptr};
    std::size_t mask_staging_bytes = 0u;
    mutable uint8_t* ring_staging_pinned = nullptr;
    mutable std::size_t ring_staging_bytes = 0u;
    int32_t* proposals_pinned = nullptr;
    int32_t* proposals_pinned_device = nullptr;
    MtpShardedHeadInfo sharded_head{};
    MtpShardedArgmaxSync sharded_argmax_sync{};
    std::unique_ptr<MtpRankWorkerPool, MtpRankWorkerPoolDeleter> rank_workers;
    std::uint32_t gdn_key_heads = 0;

    const state::GdnStatePool* target_pool = nullptr;
    hipStream_t target_stream = nullptr;
    int target_device = -1;
    std::vector<MtpGdnRankState> extra_ranks;
    std::vector<MtpDraftPeer> peers;
    ::shelf::runtime::TpBatchHook* tp_hook = nullptr;

    // The target hidden of the tokens the drafter has committed, copied out of the target
    // batch so a request that sits out a round still has its input.
    gpu::Tensor hidden_cache;
    Executor* target_executor = nullptr;
    ::shelf::state::SpecStatePools spec_pools{};
    ::shelf::state::SpecStateHistory spec_state{};

    std::vector<int32_t> last_tokens;
    uint32_t last_position = 0;
    uint32_t last_hidden_offset = 0;
    uint32_t kv_valid_from = 0u;
    bool sink_valid = true;
    bool needs_block_align = false;
    uint64_t sample_index = 0;
    SamplingConfig sampling;
    gpu_mcu::sampling::InWgpSamplingState* constrained_sampling = nullptr;
    uint32_t dfa_version = 0u;
    uint32_t host_sampling_steps = 0u;
    const int32_t* presence_tokens = nullptr;
    uint32_t presence_token_count = 0u;
    uint32_t max_seq_len = 0;
    uint32_t num_drafts = 0;
    uint32_t configured_drafts = 0;
    uint32_t verify_capacity = 0;
    uint32_t hidden_width = 0;
    bool wide_hidden = false;
    bool serial_verify = false;
    MtpTiming timing;
    bool initialized = false;
};

// What a drafter needs from the model it drafts for: the target's geometry, the embedding
// its graph reads (the model's own, not a copy), and the drafter block already lowered by
// that model's family. The drafter does not know how a layer's FFN is built; a model that
// runs on grouped expert rows also names the workspace term those rows add, because the
// shared executor estimate cannot take it from a dense intermediate width.
struct MtpDrafterInput {
    const MtpBatchBackend* batch_backend = nullptr;
    const shelf::weights::MatrixWeight* coarse_lm_head = nullptr;
    MtpDraftGeometry geometry;
    const shelf::weights::MatrixWeight* embed_tokens = nullptr;
    shelf::runtime::LoweredPrimitives lowered;
    std::size_t token_row_intermediate = 0;
    std::size_t grouped_executor_bytes = 0;
    // Largest rotated-domain linear the draft block runs. An empty shape keeps the
    // model-independent upper bound.
    shelf::weights::Exl3LinearShape exl3_linear_shape;
    // The target hidden the drafter consumes. A wide-residual family feeds the pre-mixer residual
    // (hc * hidden); the target families feed the final normed hidden.
    std::uint32_t hidden_width = 0;
    bool wide_hidden = false;
    AsyncVerifyProfile async_verify = AsyncVerifyProfile::Standard;
};

// The row count the drafter's executor runs at: its own batch limit, widened to hold the
// drafts plus the token the target verifies.
inline uint32_t mtp_drafter_rows(const MtpDrafterConfig& options) noexcept {
    const uint32_t verify_rows = options.verify_drafts() + 1u;
    return options.max_batch_rows > verify_rows ? options.max_batch_rows : verify_rows;
}

// Arena bytes the drafter reserves: its own KV cache and executor workspace, plus the
// target's GDN speculative history it drives. The two executor terms are what the model's
// family adds at `mtp_drafter_rows(options)` rows.
std::size_t mtp_drafter_reserve_bytes(const MtpDraftGeometry& geometry,
                                      const MtpDrafterConfig& options,
                                      std::size_t token_row_intermediate,
                                      std::size_t grouped_executor_bytes,
                                      bool exl3_linear_workspace,
                                      const shelf::weights::Exl3LinearShape&
                                          exl3_linear_shape = {},
                                      const state::GdnStatePoolLayout* target_gdn =
                                          nullptr,
                                      std::uint32_t hidden_width = 0u,
                                      bool wide_hidden = false,
                                      std::size_t extra_spec_bytes = 0u) noexcept;

std::size_t mtp_shared_draft_reserve_bytes(
    const MtpDraftGeometry& geometry,
    const MtpDrafterConfig& options,
    std::size_t token_row_intermediate,
    std::size_t grouped_executor_bytes,
    bool exl3_linear_workspace,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape,
    std::uint32_t max_requests,
    std::uint32_t hidden_width = 0u,
    bool wide_hidden = false) noexcept;

Result<std::unique_ptr<MtpDrafter>> create_mtp_drafter(
    const MtpDrafterInput& input,
    Executor* target,
    const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const MtpDrafterConfig& options,
    const std::vector<MtpGdnRankBinding>* extra_ranks = nullptr,
    ::shelf::runtime::TpBatchHook* tp_hook = nullptr,
    MtpDraftShared* shared_draft = nullptr);

Status mtp_drafter_shutdown(MtpDrafter& drafter, hipStream_t stream) noexcept;

Status mtp_warmup_startup_draft(MtpDrafter& drafter, hipStream_t stream);
Status mtp_drafter_reset_sequence(MtpDrafter& drafter, hipStream_t stream) noexcept;

Result<MtpPrefillOutput> mtp_spec_prefill(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    const int32_t* prompt_tokens,
    uint32_t prompt_count,
    const SamplingConfig& sampling,
    const MtpPrefillProgress* progress = nullptr,
    const MtpPrefillBoundary* boundary = nullptr,
    uint32_t start_position = 0u,
    uint32_t tail_position = 0u,
    uint32_t junction_position = 0u);

uint32_t mtp_prefill_chunk_end(uint32_t begin, uint32_t prompt_count, uint32_t chunk_limit,
                               uint32_t tail_position, uint32_t junction_position,
                               uint32_t hint_position = 0u) noexcept;

struct MtpAutonomousOutput {
    bool executed = false;
    bool finished = false;
    int32_t pending_token = -1;
    std::vector<int32_t> emitted;
};

Result<MtpAutonomousOutput> mtp_spec_step_autonomous(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    int32_t stop_after_token = -1,
    std::span<const int32_t> history_prefix = {},
    bool ngram_requested = false,
    std::span<const int32_t> history_suffix = {},
    uint32_t drafts_override = 0u,
    bool dyn_k_default = false,
    uint32_t verify_row_budget = 0u);

Result<MtpIterationOutput> mtp_spec_step(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    int32_t pending_token,
    uint32_t remaining_tokens,
    const int32_t* precomputed_drafts = nullptr,
    int32_t stop_after_token = -1, OnlineNgramMatcher* matcher = nullptr);

// The draft phase of one MTP round: it advances the drafter's own 1-layer state over the
// tokens the target committed last round, samples the draft proposals, and snapshots the
// target GDN state so a partial accept can be rolled back. It does not run the target.
struct MtpDraftResult {
    std::array<int32_t, kMtpMaxDrafts> proposals{};
    uint32_t drafts = 0u;
    uint32_t position = 0u;
    bool decode_only = false;
    bool coupled = false;
};

struct MtpBoundaryCapture;

Result<MtpDraftResult> mtp_draft(
    MtpDrafter& drafter,
    Executor& target,
    state::PagedSequenceState& target_sequence,
    int32_t pending_token,
    uint32_t remaining_tokens, uint32_t page_tokens = 0u,
    MtpBoundaryCapture* boundary = nullptr,
    const int32_t* precomputed_drafts = nullptr,
    uint32_t precomputed_count = 0u,
    bool allow_auto_coupling = true);

struct MtpDraftSnapshot;

// A page-aligned capture point of a batched round. When the slot's position is page
// aligned, the round snapshots the drafter after its draft phase and hands it to
// `capture`, which owns both the drafter snapshot and the target state of that position.
// `page_tokens` of the slot bounds the round so it never passes a boundary without
// landing on it.
struct MtpBoundaryCapture {
    void* context = nullptr;
    void (*capture)(void* context, uint32_t position, MtpDraftSnapshot& snapshot) = nullptr;
};

// One request's place in a batched MTP round. The drafter and the target sequence are the
// request's own; the batch context supplies the shared verify buffer and the target.
struct MtpSpecBatchSlot {
    MtpDrafter* drafter = nullptr;
    state::PagedSequenceState* sequence = nullptr;
    int32_t pending_token = 0;
    uint32_t num_drafts = 0u;
    bool use_slot_drafts = false;
    uint32_t remaining_tokens = 0u;
    uint32_t page_tokens = 0u;
    uint32_t capture_page_tokens = 0u;
    bool ignore_eos = false;
    MtpBoundaryCapture* boundary_capture = nullptr;
    void (*capture_target_boundary)(void* context, uint32_t position) = nullptr;
    void* capture_target_context = nullptr;
    const int32_t* precomputed_drafts = nullptr;
    int32_t stop_after_token = -1;
    OnlineNgramMatcher* matcher = nullptr;
};

struct MtpSpecBatchOutput {
    std::vector<MtpIterationOutput> slots;
    uint32_t total_rows = 0u;
    uint32_t verify_chunks = 0u;
    uint32_t draft_forwards = 0u;
    uint32_t rounds = 0u;
    double round_ms = 0.0;
};

// Shared state for a batched MTP round: the target executor the verifies run on, the
// per-request drafters, and the per-rank GDN history / compact log sized for the whole
// batch. The draft and accept phases stay per-request; only the target verify is fused
// into one forward.
struct MtpDraftSnapshot {
    uint64_t key = 0;
    uint32_t prefix_position = 0;
    uint32_t mtp_position = 0;
    int32_t suffix_token = -1;
    uint32_t kv_valid_from = 0u;
    bool sink_valid = true;
    bool needs_block_align = false;
    uint32_t last_position = 0;
    uint64_t sample_index = 0;
    std::vector<int32_t> last_tokens;
    std::vector<uint8_t> hidden;
    std::vector<std::vector<uint8_t>> ring_k;
    std::vector<std::vector<uint8_t>> ring_v;

    bool matches(uint32_t position, int32_t next_token) const noexcept {
        if (position == 0u || prefix_position != position || needs_block_align) return false;
        if (mtp_position == position) return suffix_token >= 0 && suffix_token == next_token;
        return mtp_position == position - 1u && last_position == mtp_position &&
               last_tokens.size() == 1u && !hidden.empty();
    }

    std::size_t payload_bytes() const noexcept {
        std::size_t bytes = hidden.size() + last_tokens.size() * sizeof(int32_t);
        for (const auto& rank : ring_k) bytes += rank.size();
        for (const auto& rank : ring_v) bytes += rank.size();
        return bytes;
    }
};

class MtpSnapshotCache {
 public:
    MtpSnapshotCache() = default;
    MtpSnapshotCache(const MtpSnapshotCache&) = delete;
    MtpSnapshotCache& operator=(const MtpSnapshotCache&) = delete;

    const MtpDraftSnapshot* lookup(uint64_t key);
    void store(MtpDraftSnapshot snapshot, uint32_t capacity,
               std::size_t byte_limit = 1024ull * 1024ull * 1024ull);
    std::size_t size() const noexcept { return snapshots_.size(); }

 private:
    std::size_t payload_bytes_ = 0u;
    std::list<MtpDraftSnapshot> snapshots_;
    std::unordered_map<uint64_t, std::list<MtpDraftSnapshot>::iterator> by_key_;
};

uint64_t mtp_prefix_key(const std::vector<uint32_t>& tokens, uint32_t position);

Status mtp_seed_drafter_after_restore(MtpDrafter& drafter,
                                      int32_t next_token,
                                      uint32_t start_position,
                                      hipStream_t stream);

Result<MtpDraftSnapshot> mtp_save_draft_snapshot(const MtpDrafter& drafter,
                                                 uint32_t prefix_position,
                                                 hipStream_t stream);

Result<MtpDraftSnapshot> mtp_save_draft_snapshot_at_boundary(
    MtpDrafter& drafter,
    uint32_t boundary,
    uint32_t kv_valid_from,
    bool sink_valid,
    bool needs_block_align,
    uint64_t sample_index,
    hipStream_t stream);

Status mtp_restore_draft_snapshot(MtpDrafter& drafter,
                                  const MtpDraftSnapshot& snapshot,
                                  hipStream_t stream);

struct MtpBatchScratch {
    std::vector<MtpDraftResult> drafts;
    std::vector<char> stopped_slot;
    std::vector<char> batch_stopped;
    std::vector<OnlineNgramHybridPrep> copy_preps;
    std::vector<MtpSpecBatchSlot> hybrid_slots;
    std::vector<uint32_t> base_drafts;
    std::vector<std::size_t> pending;
    std::vector<std::size_t> decode_candidates;
    std::vector<std::size_t> chunk;
    std::vector<uint32_t> chunk_row_begin;
    std::vector<int32_t> token_ids;
    std::vector<ScheduledRequest> requests;
    std::vector<int32_t> sampled;
    std::vector<ExecuteBatchOptions> verify_options;
    std::vector<MtpIterationOutput> chunk_outs;
    std::vector<uint32_t> chunk_accepted;
    std::vector<uint32_t> chunk_committed;
    std::vector<uint32_t> chunk_drafts;
    std::vector<GdnConvRestoreEntry> conv_entries;
    std::vector<std::pair<state::SequenceSlotId, uint32_t>> spec_entries;
    std::vector<DeviceCopyRange> copy_ranges;
    std::vector<std::size_t> decode_pending;
    std::vector<uint32_t> decode_positions;

    std::vector<std::vector<int32_t>> draft_first_tokens;
    std::vector<uint32_t> draft_prefix_rows;
    std::vector<uint32_t> draft_first_prefix;
    std::vector<uint32_t> draft_row_begin;
    std::vector<std::size_t> draft_active;
    std::vector<int32_t> draft_tokens;
    std::vector<uint32_t> draft_row_counts;
    std::vector<uint32_t> draft_prefixes;
    std::vector<ScheduledRequest> draft_requests;
    std::vector<DeviceCopyRange> draft_hidden_copies;
};

struct MtpSpecBatchContext;

struct MtpBatchStepResult {
    bool executed = false;
    MtpSpecBatchOutput output{};
};

struct MtpBatchBackend {
    Result<MtpBatchStepResult> (*step)(MtpSpecBatchContext&, std::span<const MtpSpecBatchSlot>);
    Status (*pause)(MtpSpecBatchContext&) noexcept;
    Status (*shutdown)(MtpSpecBatchContext&) noexcept;
};

struct MtpBatchRuntimeDeleter {
    void (*destroy)(void*) noexcept = nullptr;
    void operator()(void* p) const noexcept { destroy(p); }
};

struct MtpSpecBatchContext {
    Executor* target = nullptr;
    std::vector<std::unique_ptr<MtpDrafter>> drafters;
    std::unique_ptr<MtpDraftShared> shared_draft;
    // Rank-local draft executors and their per-slot sequences when the MTP block is
    // tensor-parallel. Only the leader's drafters appear in `drafters`.
    std::vector<std::unique_ptr<MtpDraftShared>> peer_shared_drafts;
    // One entry per rank: pool / stream / device, the shared history and compact log, and
    // the commit descriptor this rank's accept path uploads.
    std::vector<MtpGdnRankState> ranks;
    uint32_t max_rows = 0u;
    uint32_t max_requests = 0u;
    uint32_t num_drafts = 0u;
    uint32_t verify_row_budget = 0u;
    bool initialized = false;
    MtpShardedArgmaxSync sharded_argmax_sync{};
    std::unique_ptr<MtpRankWorkerPool, MtpRankWorkerPoolDeleter> rank_workers;
    bool gdn_spec_write = false;
    MtpBatchScratch scratch;
    const MtpBatchBackend* batch_backend = nullptr;
    std::unique_ptr<void, MtpBatchRuntimeDeleter> mcu_batch_runtime;
    bool keep_batch_resident = false;

    Status pause_batch() noexcept {
        return batch_backend && mcu_batch_runtime ? batch_backend->pause(*this) : Status::make_ok();
    }
};

// The rows one fused verify round can produce: every request contributes its drafts plus
// the token the target verifies. The batch history / compact log is sized from this, not
// from the drafter's prefill row limit.
inline uint32_t mtp_spec_rows(uint32_t max_requests, uint32_t num_drafts,
                              uint32_t copy_drafts = 0u) noexcept {
    if (max_requests == 0u) return 0u;
    const std::uint64_t drafts = static_cast<std::uint64_t>(num_drafts) + 1u;
    std::uint64_t rows = std::max(static_cast<std::uint64_t>(max_requests) * drafts,
        copy_drafts ? static_cast<std::uint64_t>(copy_drafts) + 1u : 0u);
    const char* m13 = std::getenv("SHELF_MCU_MTP_TREE_M13");
    if (m13 != nullptr && m13[0] != '\0' && std::strcmp(m13, "0") != 0 && rows < 14ull) {
        rows = 14ull;
    }
    return rows < 0xffffffffull ? static_cast<uint32_t>(rows) : 0xffffffffu;
}

// The arena bytes a rank reserves for one fused verify batch: the shared target GDN history
// and compact log. The caller adds the per-request drafters themselves, which only the
// drafter's rank allocates (see mtp_drafter_reserve_bytes).
std::size_t mtp_batch_rank_state_reserve_bytes(
    const state::GdnStatePoolLayout& rank_gdn,
    std::uint32_t spec_rows) noexcept;

Result<MtpSpecBatchContext> create_mtp_spec_batch_context(
    Executor& target,
    const MtpDrafterInput& input,
    const state::GdnStatePool& target_gdn_pool,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const MtpDrafterConfig& options,
    uint32_t max_requests,
    const std::vector<MtpGdnRankBinding>* extra_ranks = nullptr,
    ::shelf::runtime::TpBatchHook* tp_hook = nullptr);

Status shutdown_mtp_spec_batch_context(MtpSpecBatchContext& context) noexcept;

// Runs one batched round: every slot drafts on its own drafter, the target verifies all
// proposals in one forward, and each slot accepts its own prefix. Slots whose room or
// budget leaves no draft fall back to a single decode on their own sequence.
Result<MtpSpecBatchOutput> mtp_spec_step_batch(
    MtpSpecBatchContext& context,
    std::span<const MtpSpecBatchSlot> slots);

Status mtp_warmup_draft_from_hidden(
    MtpDrafter& drafter,
    const gpu::Tensor& target_hidden,
    uint32_t target_row_begin,
    const int32_t* prompt_tokens,
    uint32_t prompt_begin,
    uint32_t prompt_end,
    uint32_t prompt_count,
    hipStream_t stream);

Status mtp_cache_target_hidden(
    MtpDrafter& drafter,
    const Executor& target,
    uint32_t row_base,
    uint32_t rows,
    uint32_t dst_row,
    hipStream_t stream);

bool mtp_coarse_head_enabled() noexcept;

uint32_t mtp_sharded_head_screen_hot(
    uint32_t global_hot,
    uint32_t local_vocab,
    uint32_t shard_count) noexcept;

bool mtp_sharded_head_screen_eligible(
    uint32_t local_vocab,
    uint32_t global_vocab,
    uint32_t hidden_size,
    uint32_t exl3_ka,
    bool half_rate,
    bool has_rate_blocks) noexcept;

kernel::KVCacheDType mtp_drafter_kv_dtype(
    kernel::KVCacheDType target_kv_dtype) noexcept;

uint32_t mtp_adaptive_drafts_for_batch(
    uint32_t configured_drafts,
    uint32_t active_requests,
    uint32_t k1_min = 3u,
    uint32_t ar_min = 7u) noexcept;

bool mtp_drafter_can_draft_now(const MtpDrafter& drafter) noexcept;

uint32_t mtp_adaptive_drafts(
    uint32_t configured_drafts,
    uint32_t active_requests,
    bool wide_verify = false,
    bool multi_rank_async = false,
    uint32_t world_size = 1u,
    AsyncVerifyProfile async_verify = AsyncVerifyProfile::Standard) noexcept;

}  // namespace mtp

namespace detail {

ScheduledBatch make_single_request_batch(
    state::PagedSequenceState& sequence,
    std::vector<ScheduledRequest>& requests,
    const int32_t* tokens,
    uint32_t num_tokens,
    uint32_t prefix_tokens,
    uint32_t num_output_rows,
    bool compute_logits,
    bool sample,
    ::shelf::runtime::ExecutionClass execution_class,
    bool speculative_verify,
    const SamplingConfig* sampling,
    uint64_t sampling_index,
    ::shelf::runtime::TokenIdsLocation token_location =
        ::shelf::runtime::TokenIdsLocation::Host);

Result<BatchExecutionOutput> execute_aux_ranks(
    TpBatchHook& hook,
    const ScheduledBatch& batch,
    std::span<const TpAuxRank> aux,
    const ExecuteBatchOptions& options);

}  // namespace detail
}  // namespace runtime
}  // namespace shelf
