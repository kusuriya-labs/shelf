#pragma once

#include <shelf/runtime/runtime_request.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <shelf/runtime/dflash2/dflash2_session_pool.h>
#include <shelf/runtime/spec/gdn_spec_history.h>
#include <shelf/runtime/spec/online_ngram.h>
#include <shelf/runtime/token_budget_scheduler.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/token_prefetcher.h>
#include <shelf/runtime/tp/tp_batch_hook.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/runtime/prefix_cache.h>
#include <shelf/runtime/spec/spec_coordinator.h>
#include <shelf/components/spec/speculative_budget.h>
#include <shelf/core/status.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <unordered_map>
#include <vector>

namespace shelf {
namespace runtime {

using ::shelf::runtime::PrefixCache;

struct ContinuousBatcherConfig {
    uint32_t max_num_batched_tokens = 0;
    uint32_t max_scheduled_requests = 0;
    uint32_t max_seq_len = 0;
    uint32_t page_tokens = 0;
    uint32_t prefill_decode_interval = 0;
    bool sampled_ids_only = false;
    shelf::scheduling::StopTokens eos_token_ids;
    KVAdmissionPolicy admission_policy = KVAdmissionPolicy::BankerSafe;
    OnlineNgramConfig ngram{};
    bool enable_muse_reasoning_guard = false;
};

bool supports_ngram_history(const GdnStatePoolDeviceView& gdn);
bool supports_ngram_history_layout(const GdnStatePoolDeviceView& gdn);

struct NgramVerifyRankBinding {
    GdnStatePool* pool = nullptr;
    gpu::GpuArena* arena = nullptr;
    hipStream_t stream = nullptr;
    int device = 0;
    const DeviceRequestDescriptor* descriptors = nullptr;
};


constexpr uint32_t kDFlash2PositionBuckets = 32u;
constexpr uint32_t kDFlash2PositionBucketTokens = 256u;

struct DFlash2PositionStats {
    uint32_t rounds = 0;
    uint32_t accepted_drafts = 0;
    uint32_t generated_tokens = 0;
    double round_ms = 0.0;
};

struct DFlash2BatcherStats {
    uint32_t rounds = 0;
    uint64_t adaptive_rounds = 0;
    std::vector<uint64_t> adaptive_k_counts;
    double adaptive_actual_tokens = 0.0;
    double adaptive_actual_ms = 0.0;
    uint32_t full_accepts = 0;
    uint32_t partial_accepts = 0;
    uint64_t proposed_drafts = 0u;
    uint32_t accepted_drafts = 0;
    uint32_t generated_tokens = 0;
    uint64_t verify_rows = 0;
    double round_ms = 0.0;
    double draft_gpu_ms = 0.0;
    double verify_gpu_ms = 0.0;
    double draft_ms = 0.0;
    double draft_d2h_ms = 0.0;
    double proposal_wait_ms = 0.0;
    double proposal_copy_ms = 0.0;
    double gdn_snapshot_ms = 0.0;
    double verify_ms = 0.0;
    double decision_wait_ms = 0.0;
    double decision_copy_ms = 0.0;
    double gdn_restore_ms = 0.0;
    double rerun_ms = 0.0;
    double commit_ms = 0.0;
    uint64_t gdn_history_bytes = 0;
    uint64_t gdn_snapshot_bytes = 0;
    uint64_t gdn_compact_bytes = 0;
    DFlash2PositionStats position[kDFlash2PositionBuckets];
};

struct DFlash2BatcherBinding {
    const ::shelf::runtime::DFlash2Config* config = nullptr;
    ::shelf::runtime::dflash2::DFlash2Executor* executor = nullptr;
    DFlash2SpecBatchContext* batch = nullptr;
    gpu::GpuArena* arena = nullptr;
    DFlash2SessionPool* sessions = nullptr;
    uint32_t num_drafts = 7u;
    uint32_t tree_budget = 0u;
    bool adaptive = false;
    uint32_t verify_row_budget_override = 0u;
    SpecBudgetPolicy budget_policy = SpecBudgetPolicy::Auto;
    bool host_token_ids = false;
    DFlash2BatcherStats* stats = nullptr;
    const std::vector<DFlash2GdnRankBinding>* rank_bindings = nullptr;
};

class ContinuousBatcher {
 public:
    ContinuousBatcher(
        Executor& executor,
        SequenceSlotPool& seq_pool,
        GdnStatePool& gdn_pool,
        PagedKVPool& kv_pool,
        ContinuousBatcherConfig config,
        hipStream_t stream);
    ~ContinuousBatcher() noexcept;

    ContinuousBatcher(const ContinuousBatcher&) = delete;
    ContinuousBatcher& operator=(const ContinuousBatcher&) = delete;

    Result<uint64_t> submit(std::vector<int32_t> input_tokens, uint32_t max_new_tokens);

    Result<uint64_t> submit(
        std::vector<int32_t> input_tokens,
        uint32_t max_new_tokens,
        const SamplingConfig& sampling);

    Result<uint64_t> submit(
        std::vector<int32_t> input_tokens,
        uint32_t max_new_tokens,
        const SamplingConfig& sampling,
        bool speculative_decode);

    Result<uint64_t> submit(
        std::vector<int32_t> input_tokens,
        uint32_t max_new_tokens,
        const SamplingConfig& sampling,
        const ThinkingBudget& thinking,
        const scheduling::PostThinkingSampling& post_thinking = {});

    Result<uint64_t> submit(
        std::vector<int32_t> input_tokens,
        uint32_t max_new_tokens,
        const SamplingConfig& sampling,
        bool speculative_decode,
        const ThinkingBudget& thinking,
        const scheduling::PostThinkingSampling& post_thinking = {});

    Status cancel(uint64_t id);

    Status retire(uint64_t id);

    Result<StepResult> step();

    Status cancel_all();

    bool has_pending() const noexcept;

    const RuntimeRequest* request(uint64_t id) const;

    Status set_token_bitmask(uint64_t id, const uint32_t* mask, bool waiting);
    Status set_structured_dflash(uint64_t id, bool delayed, int32_t close_token);
    Status activate_grammar(uint64_t id);
    Status set_draft_masks(uint64_t id, uint64_t round, const uint32_t* mask,
                           uint32_t stride, uint32_t valid_prefix);

    Status set_external_request_id(uint64_t id, int64_t external_request_id);
    Status set_ignore_eos(uint64_t id, bool ignore_eos);
    Status set_prefix_cache_save_hint(uint64_t id, uint32_t hint_position);

    std::size_t queued_count() const noexcept;
    std::size_t active_count() const noexcept;
    std::size_t finished_count() const noexcept;

    KVAdmissionPolicy admission_policy() const noexcept {
        return config_.admission_policy;
    }

    void set_tp_batch_hook(TpBatchHook* hook) noexcept {
        tp_batch_hook_ = hook;
    }

    void set_prefix_cache(PrefixCache* cache) noexcept {
        if (prefix_cache_ != cache) recent_prefill_branches_.fill(0);
        prefix_cache_ = cache;
    }

    using VisionEncodeFn = std::function<Status(
        const bf16_t* pixel_values_host,
        uint32_t num_patches,
        const uint32_t* grid_thw_host,
        uint32_t num_images,
        bf16_t* out_embeds_dev,
        uint32_t out_embed_rows,
        hipStream_t stream,
        double* encode_ms_out)>;

    void set_vision_encoder(VisionEncodeFn fn) noexcept { vision_encode_ = std::move(fn); }

    Status set_multimodal_prefill(
        uint64_t id,
        std::shared_ptr<MultimodalPrefillState> mm,
        int32_t mrope_delta = 0);

    Status set_dflash2(const DFlash2BatcherBinding& binding);
    void clear_dflash2() noexcept { dflash_ = DFlash2BatcherBinding{}; }

    bool dflash2_available() const noexcept { return dflash_.batch != nullptr; }

    Status set_ngram_verify(gpu::GpuArena* arena,
                            const std::vector<NgramVerifyRankBinding>* rank_bindings = nullptr);

    OnlineNgramStats ngram_stats() const noexcept;

    Status set_spec_drafter(std::unique_ptr<spec::ISpecDrafter> drafter);

    spec::SpecDecodeCoordinator& spec_coordinator() noexcept { return spec_coordinator_; }
    const spec::SpecDecodeCoordinator& spec_coordinator() const noexcept { return spec_coordinator_; }

    KVCapacitySnapshot kv_capacity_snapshot() const;

 private:
    struct DFlash2RoundState;

    Status release_all_resident_decode() noexcept;

    Status finish_request(RuntimeRequest& request, FinishReason reason, hipStream_t stream);

    Status ensure_mm_embeds_device(RuntimeRequest& request);

    void prefix_save_prefill(RuntimeRequest& request);

    void prefix_begin_capture(RuntimeRequest& request);

    void prefix_capture_after_step(RuntimeRequest& request);

    void prefix_finish_capture(RuntimeRequest& request, FinishReason reason,
                               hipStream_t stream);

    Status open_dflash2_context(RuntimeRequest& request);

    Status open_dflash2_session(RuntimeRequest& request);

    Status open_dflash2_sessions_batch(std::span<RuntimeRequest*> batch_requests);

    Status collect_dflash2_round(std::vector<RuntimeRequest*>& active,
                                 DFlash2RoundState& state, bool& executed);

    Status commit_dflash2_round_output(const DFlash2RoundState& state,
                                       const DFlash2SpecBatchOutput& results,
                                       bool& executed, uint32_t& tokens,
                                       uint32_t& requests);

    Status execute_dflash2_standalone(const DFlash2RoundState& state,
                                      bool& executed, uint32_t& tokens,
                                      uint32_t& requests);

    Status ensure_ngram_verify_initialized();
    void shutdown_ngram_verify() noexcept;
    Status plan_ngram_round(SchedulePlan& plan, const std::vector<RuntimeRequest*>& active,
                            KVBankerState& kv);
    Status commit_ngram_verify(RuntimeRequest& request, const ScheduledRequest& scheduled,
                               uint32_t request_index, const int32_t* drafts, const int32_t* sampled);

    const uint32_t* prepare_muse_ban_mask(const MuseReasoningGuardRequestState& guard);
    void shutdown_muse_ban_mask() noexcept;
    Status maybe_handle_muse_rollback(RuntimeRequest& request);

    KVBankerState build_kv_banker_state() const;

    Executor& executor_;
    SequenceSlotPool& seq_pool_;
    GdnStatePool& gdn_pool_;
    PagedKVPool& kv_pool_;
    ContinuousBatcherConfig config_;
    hipStream_t stream_;

    KVCapacityManager capacity_;
    TpBatchHook* tp_batch_hook_ = nullptr;
    PrefixCache* prefix_cache_ = nullptr;
    VisionEncodeFn vision_encode_{};
    std::array<uint64_t, 64> recent_prefill_branches_{};
    DFlash2BatcherBinding dflash_{};
    uint64_t adaptive_round_ = 0;
    bool dflash_auto_ar_active_ = false;
    uint32_t dflash_auto_ar_low_rounds_ = 0u;
    uint32_t prefill_chunks_since_decode_ = 0;

    struct NgramTreeMetadata {
        std::array<int32_t, 16> parents;
        std::array<uint32_t, 16> rope;
        std::array<uint32_t, 16> committed;
        std::array<uint32_t, 17> offsets;
        std::array<uint32_t, 136> ancestors;
        std::array<int32_t, 16> replay;
    };
    DFlash2Tree ngram_tree_;
    struct NgramVerifyRankState {
        GdnStatePool* pool = nullptr;
        gpu::GpuArena* arena = nullptr;
        hipStream_t stream = nullptr;
        int device = 0;
        GdnSpecHistory history{};
        GdnCompactLogDeviceView compact{};
        NgramTreeMetadata* tree = nullptr;
        const DeviceRequestDescriptor* descriptors = nullptr;
        uint32_t key_heads = 0u;
    };
    struct NgramVerifyState {
        gpu::GpuArena* arena = nullptr;
        std::vector<NgramVerifyRankBinding> bindings{};
        std::vector<NgramVerifyRankState> ranks{};
        bool initialized = false;
    } ngram_verify_{};
    std::unique_ptr<SharedNgramCache> shared_ngram_cache_;
    OnlineNgramStats completed_ngram_stats_{};
    spec::SpecDecodeCoordinator spec_coordinator_{};
    std::unique_ptr<ITokenPrefetcher> token_prefetcher_;
    uint32_t* muse_ban_mask_dev_ = nullptr;
    uint32_t* muse_ban_mask_host_pinned_ = nullptr;
    uint32_t muse_ban_mask_words_ = 0u;
    int muse_ban_mask_device_ = -1;
    int32_t* dflash_tokens_host_pinned_ = nullptr;
    uint32_t dflash_tokens_host_pinned_cap_ = 0u;
    int dflash_tokens_host_pinned_device_ = -1;

    uint64_t next_id_ = 0;

    using RequestList = std::list<RuntimeRequest>;
    RequestList requests_;
    std::unordered_map<uint64_t, RequestList::iterator> request_index_;
};

}
}
