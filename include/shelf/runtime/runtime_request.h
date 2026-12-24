#pragma once

#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/dflash2/dflash2_adaptive_state.h>
#include <shelf/components/spec/speculative_budget.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/muse_reasoning_guard.h>
#include <shelf/runtime/spec/online_ngram.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/core/status.h>
#include <shelf/core/memory/types.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <memory>
#include <vector>

namespace shelf {
namespace runtime {

enum class RequestState : uint8_t {
    Queued,
    Active,
    Finished,
    Releasing,
};

enum class FinishReason : uint8_t {
    None,
    Eos,
    MaxNewTokens,
    Cancelled,
    Error,
};

enum class DraftMaskState : uint8_t { Idle, PendingMask, Ready };

struct DFlash2RequestStats {
    uint32_t final_k = 0;
    uint64_t k_switches = 0;
    uint64_t adaptive_samples = 0;
    double acc_ema = 0;
    uint32_t draft_rounds = 0;
    uint64_t proposed_drafts = 0;
    uint64_t accepted_drafts = 0;
    uint64_t verify_rows = 0;
};

struct DFlash2RequestSession {
    dflash2::DFlash2ContextState* context = nullptr;
    std::unique_ptr<DFlash2SpecDecoder> decoder;
    uint32_t pool_index = kDFlash2NoSessionSlot;
    DFlash2SpecTiming timing{};
    uint32_t adaptive_rows = 0;
    DFlash2AdaptiveController adaptive;
    SpecSessionBudgetState budget_state{};
    int32_t pending_token = -1;
    bool ready = false;
    bool deferred_prefill = false;
};

constexpr uint32_t kMaxReasoningSoftCloseTokens = 64u;

struct ThinkingBudget {
    uint32_t tokens = 0;
    int32_t close_token = -1;
    std::vector<int32_t> soft_close_tokens;
};

struct MultimodalPrefillState {
    std::vector<uint32_t> embed_positions;
    std::vector<bf16_t> embeds_bf16;
    std::vector<uint32_t> grid_thw;
    std::vector<bf16_t> pixel_values_bf16;
    uint32_t num_embeds = 0u;
    uint32_t hidden_size = 0u;
    uint32_t num_images = 0u;
    uint32_t num_patches = 0u;
    uint32_t patch_dim = 0u;
    bool needs_gpu_encode = false;
    bool uses_mrope = false;
    std::vector<uint32_t> pos_3d;
    uint32_t mrope_section[3] = {1u, 0u, 0u};

    bf16_t* embeds_dev = nullptr;
    int embeds_dev_device = -1;
    std::size_t embeds_dev_bytes = 0u;
    std::vector<std::pair<int, bf16_t*>> tp_embeds_dev;

    void release_device() noexcept {
        int prev_dev = -1;
        const bool have_prev = (hipGetDevice(&prev_dev) == hipSuccess);
        if (embeds_dev != nullptr) {
            if (embeds_dev_device >= 0) (void)hipSetDevice(embeds_dev_device);
            (void)hipFree(embeds_dev);
            embeds_dev = nullptr;
            embeds_dev_device = -1;
            embeds_dev_bytes = 0u;
        }
        for (const auto& entry : tp_embeds_dev) {
            if (entry.second != nullptr) {
                if (entry.first >= 0) (void)hipSetDevice(entry.first);
                (void)hipFree(entry.second);
            }
        }
        tp_embeds_dev.clear();
        if (have_prev && prev_dev >= 0) {
            (void)hipSetDevice(prev_dev);
        }
    }

    void release_all() noexcept {
        release_device();
        std::vector<uint32_t>().swap(embed_positions);
        std::vector<bf16_t>().swap(embeds_bf16);
        std::vector<uint32_t>().swap(grid_thw);
        std::vector<bf16_t>().swap(pixel_values_bf16);
        std::vector<uint32_t>().swap(pos_3d);
        num_embeds = 0u;
        needs_gpu_encode = false;
    }

    ~MultimodalPrefillState() noexcept { release_device(); }
    MultimodalPrefillState() = default;
    MultimodalPrefillState(const MultimodalPrefillState&) = delete;
    MultimodalPrefillState& operator=(const MultimodalPrefillState&) = delete;
};

struct RuntimeRequest {
    uint64_t id = 0;
    int64_t external_request_id = 0;

    std::vector<int32_t> input_tokens;
    uint32_t max_new_tokens = 0;
    ThinkingBudget thinking{};
    bool thinking_closed = false;
    uint32_t soft_close_index = 0;

    SamplingConfig sampling{};

    // The caller owns the device mask until the request is retired.  A null
    // pointer preserves the ordinary, unconstrained sampling path.
    const uint32_t* token_bitmask = nullptr;
    bool waiting_for_token_bitmask = false;
    bool structured_dflash = false;
    bool grammar_delayed = false;
    int32_t grammar_close_token = -1;
    DraftMaskState draft_mask_state = DraftMaskState::Idle;
    uint64_t draft_round_id = 0;
    std::vector<int32_t> pending_drafts;
    const uint32_t* draft_bitmask = nullptr;
    uint32_t draft_mask_stride = 0;
    uint32_t draft_valid_prefix = 0;

    uint32_t max_kv_tokens = 0;
    uint32_t max_kv_pages = 0;

    RequestState state = RequestState::Queued;
    bool mirror_registered = false;
    bool claim_registered = false;
    FinishReason finish_reason = FinishReason::None;

    PagedSequenceState sequence;
    int32_t pending_decode_token = -1;

    uint32_t generated_tokens = 0;
    std::vector<int32_t> generated;

    uint32_t restored_tokens = 0;
    uint8_t restore_tier = 0;
    double restore_ms = 0.0;
    uint32_t prefix_capture = 0;
    uint32_t prefix_boundary_pos = 0;
    uint32_t prefix_slot = 0xFFFFFFFFu;
    uint32_t prefix_save_position = 0;
    uint32_t prefix_junction_position = 0;
    uint32_t prefix_hint_position = 0;
    uint32_t prefix_last_save_position = 0;
    uint32_t prefix_tail_position = 0;
    uint32_t prefix_tail_captured_pos = 0;
    double prefill_ms = 0.0;
    double prefill_log_ms = 0.0;
    uint32_t prefill_log_tokens = 0;
    bool ple_history_stale = false;

    bool speculative_decode = false;
    bool dflash_used = false;
    DFlash2RequestStats dflash_stats{};
    bool ignore_eos = false;
    std::unique_ptr<DFlash2RequestSession> dflash;
    OnlineNgramMatcher ngram{};
    OnlineNgramProposal pending_ngram_proposal{};
    bool pending_dstreamer_draft = false;
    double pending_dstreamer_draft_ms = 0.0;
    bool ngram_round_active = false;
    bool ngram_stats_committed = false;
    JaLangMixRequestState langmix{};
    MuseReasoningGuardRequestState muse_guard{};

    std::string error_message;
    scheduling::PostThinkingSamplingState post_thinking{};
    std::shared_ptr<MultimodalPrefillState> mm_prefill;
};

Status admit_request(
    RuntimeRequest& request,
    SequenceSlotPool& seq_pool,
    GdnStatePool& gdn_pool,
    PagedKVPool& kv_pool,
    hipStream_t stream);

Status admit_request(
    RuntimeRequest& request,
    SequenceSlotPool& seq_pool,
    ::shelf::state::StatePoolSet& state_pools,
    PagedKVPool& kv_pool,
    hipStream_t stream);

struct StepResult {
    bool executed = false;
    uint32_t num_tokens = 0;
    uint32_t num_requests = 0;
};

enum class CommitAction : uint8_t {
    Continue,
    Finished,
};

CommitAction commit_sampled_token(
    RuntimeRequest& request,
    int32_t token,
    const shelf::scheduling::StopTokens& stop_tokens);

// Publishes speculative output tokens that the family decoder already sampled. These
// tokens are not re-sampled and their stop/max checks were decided by the decoder, so this
// only records them: it appends to `generated`, advances `generated_tokens`, and tracks the
// thinking-close token. Kept as one function so MTP, DFlash2 and N-gram callers cannot
// diverge on whether `generated_tokens` is a counter or `generated.size()`.
void publish_emitted_tokens(RuntimeRequest& request, const int32_t* tokens,
                            uint32_t count) noexcept;

bool thinking_budget_enabled(const ThinkingBudget& thinking) noexcept;

bool thinking_budget_enabled(const RuntimeRequest& request) noexcept;

Status validate_thinking_budget(const ThinkingBudget& thinking,
                                uint32_t max_new_tokens,
                                uint64_t vocab_size = 0);

bool thinking_soft_close_active(const RuntimeRequest& request) noexcept;

int32_t thinking_next_forced_token(const ThinkingBudget& thinking,
                                   bool closed,
                                   uint32_t soft_close_index) noexcept;

int32_t thinking_next_forced_token(const RuntimeRequest& request) noexcept;

uint32_t thinking_allowance(const RuntimeRequest& request) noexcept;

void note_generated_token(RuntimeRequest& request, int32_t token) noexcept;

SamplingConfig active_sampling(const RuntimeRequest& request) noexcept;

int32_t enforce_thinking_budget(const ThinkingBudget& thinking,
                                bool& closed,
                                uint32_t& soft_close_index,
                                uint32_t generated_tokens,
                                int32_t token) noexcept;

int32_t enforce_thinking_budget(RuntimeRequest& request, int32_t token) noexcept;

CommitAction commit_final_prefill_without_sample(RuntimeRequest& request);

}
}
