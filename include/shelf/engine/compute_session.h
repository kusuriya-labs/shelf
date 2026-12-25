#pragma once

#include <shelf/core/status.h>
#include <shelf/engine/muse_kv_fork.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/models/model_info.h>
#include <shelf/models/model_policy.h>
#include <shelf/models/clef_head.h>
#include <shelf/runtime/dflash2/dflash2_config.h>
#include <shelf/runtime/decode_backend.h>
#include <shelf/runtime/spec/online_ngram.h>
#include <shelf/runtime/rope_profile.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/inference/scheduling/schedule_plan.h>
#include <shelf/inference/scheduling/kv_capacity_manager.h>
#include <shelf/inference/scheduling/kv_banker.h>
#include <shelf/components/spec/speculative_budget.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/runtime_request.h>
#include <shelf/runtime/prefix_cache.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace shelf::gpu {
class GpuArena;
}

namespace shelf::models {
class LoadedModel;
}

namespace shelf::runtime {
class KvTierAdapter;
struct KvTierStats;
struct ExecutorPlan;
class TpCoordinator;
}

namespace shelf::engine {

enum class ArenaBudgetMode {
    // Free VRAM at startup minus a small margin.
    Auto,
    // Exactly `arena_bytes`.
    Fixed,
    // Total VRAM minus `arena_bytes` (a margin).
    TotalMinus,
};

// Model-neutral input for the execution layer. Requested options are resolved by
// shelf::models before execution; no family type is part of this header.
struct ComputeConfig {
    std::string model_dir;
    models::ModelRuntimeRequest requested;
    models::ResolvedModelOptions resolved;
    bool resolved_ready = false;

    std::string dflash2_model_dir;
    ::shelf::runtime::DFlash2Config draft_config;
    bool draft_config_ready = false;
    uint32_t dflash2_drafts = 7;
    bool dflash2_tree = false;
    uint32_t dflash2_tree_extra = 0;
    uint32_t dflash2_tree_budget = 0;
    bool dflash2_tree_budget_auto = false;
    uint32_t dflash2_max_sessions = 0;
    uint32_t dflash2_sessions() const noexcept {
        const uint32_t cap = max_concurrent_requests == 0u ? 1u : max_concurrent_requests;
        const uint32_t want = dflash2_max_sessions != 0u ? dflash2_max_sessions
                                                         : (cap < 8u ? cap : 8u);
        return want < cap ? want : cap;
    }
    std::size_t dflash2_coarse_bytes = 0;
    uint32_t dflash2_prefill_rows = 0;
    bool dflash2_host_token_ids = false;
    bool mtp = false;
    bool mtp_auto = false;
    bool mtp_serve = false;
    uint32_t mtp_drafts = 0;
    bool mtp_drafts_explicit = false;
    uint32_t mtp_window = 4096;
    uint32_t mtp_sink = 64;
    uint32_t spec_verify_budget = 0;
    runtime::SpecBudgetPolicy spec_budget_policy = runtime::SpecBudgetPolicy::Auto;
    runtime::OnlineNgramConfig ngram{};
    uint32_t hybrid_copy_drafts() const noexcept {
        if (!ngram.enabled || tp == 0u) return 0u;
        const bool dflash_active = !dflash2_model_dir.empty();
        if (tp != 1u && !(dflash_active && tp == 2u)) return 0u;
        if (dflash2_tree_budget_auto) return 0u;
        if (dflash2_tree || dflash2_tree_budget != 0u) {
            if (!dflash_active || dflash2_tree_budget <= 1u) return 0u;
            const uint32_t limit = dflash2_tree_budget - 1u > 31u ? 31u : dflash2_tree_budget - 1u;
            return ngram.num_drafts == 0u || ngram.num_drafts > limit ? limit : ngram.num_drafts;
        }
        const uint32_t cap = (dflash_active && tp == 2u) ? 31u : 15u;
        return ngram.num_drafts == 0u || ngram.num_drafts > cap ? cap : ngram.num_drafts;
    }
    bool mtp_c1_auto_candidate() const noexcept {
        // モデル既定の 2 と、呼び出し側が明示した 2 を区別する。
        return mtp && !mtp_drafts_explicit && requested.mtp_drafts == 0u &&
               resolved.mtp_drafts == 2u && (mtp_drafts == 0u || mtp_drafts == 2u) &&
               tp == 1u;
    }
    uint32_t mtp_verify_extra_drafts() const noexcept {
        const uint32_t extra = hybrid_copy_drafts();
        return mtp_c1_auto_candidate() && extra < 4u ? 4u : extra;
    }
    uint32_t max_seq_len = 512;
    bool max_seq_len_auto = false;
    bool max_seq_len_requested_auto = false;
    uint32_t max_num_batched_tokens = 0;
    uint32_t max_concurrent_requests = 4;
    uint32_t prefill_decode_interval = 1;
    bool defer_parallel_requests = false;
    bool sampled_ids_only = false;
    bool require_exact_logits = false;
    ArenaBudgetMode arena_mode = ArenaBudgetMode::Auto;
    std::size_t arena_bytes = 0;
    std::size_t draft_bytes = 0;
    bool private_target_weights = false;
    bool private_target_lm_head = true;
    uint32_t page_tokens = 16;
    std::vector<int> devices = {0};
    uint32_t tp = 1;
    kernel::KVCacheDType kv_cache_dtype = kernel::KVCacheDType::BF16;
    kernel::RotG4KVCacheFormat rotg4_kv_format{};
    bool kv_cache_dtype_auto = false;
    uint32_t kv_vram_tokens = state::kv_vram_tokens_override();
    uint32_t kv_vram_sink_tokens = state::kDefaultVramSinkTokens;
    state::FarLruConfig kv_l2_cache = state::default_kv_l2_cache_config();
    bool verify_weights = false;
    uint32_t max_scheduled_output_rows = 0;
    std::array<uint32_t, runtime::kMaxTargetHiddenTaps> target_hidden_taps{};
    uint32_t target_hidden_tap_count = 0;
    uint32_t tp_combine_f32 = 0;
    ::shelf::runtime::DecodeBackend decode_backend =
        ::shelf::runtime::DecodeBackend::Hip;
    bool enable_vision = false;
    bool vision_cpu = false;
    bool prefix_cache = true;
    uint32_t prefix_cache_checkpoints = 0;
    uint32_t prefix_cache_spec_ring_bytes = 0;
    runtime::PrefixCacheStrategy prefix_cache_strategy =
        runtime::PrefixCacheStrategy::Radix;
    runtime::PrefixCachePolicy prefix_cache_policy =
        runtime::PrefixCachePolicy::Geometric;
    uint32_t prefix_cache_slot_count = 0;
    uint32_t prefix_cache_save_interval = 4096;
    std::string kv_tier_dir;
    uint64_t kv_tier_l2_bytes = 1024ull * 1024ull * 1024ull;
    uint64_t kv_tier_l3_bytes = 8ull * 1024ull * 1024ull * 1024ull;
    uint64_t kv_tier_tenant_id = 0u;
    uint64_t kv_tier_shared_namespace = 0u;
    bool kv_tier_two_hit_admission = false;
    bool kv_tier_cleanup_l3_on_drop = false;
    std::shared_ptr<runtime::KvTierAdapter> shared_kv_tier;
    std::size_t working_set_reserve_bytes = 4ull * 1024ull * 1024ull * 1024ull;
    std::size_t sidecar_vram_reserve_bytes = 0u;
    std::optional<runtime::EffectiveRopeProfile> rope_profile;
    bool ja_langmix_guard = false;
    std::string logit_bias_file;
};

struct RequestView {
    bool found = false;
    runtime::RequestState state = runtime::RequestState::Queued;
    runtime::FinishReason finish_reason = runtime::FinishReason::None;
    const int32_t* generated = nullptr;
    std::size_t generated_size = 0;
    const int32_t* input_tokens = nullptr;
    std::size_t input_tokens_size = 0;
    uint32_t sequence_position = 0;
    uint32_t restored_tokens = 0;
    uint8_t restore_tier = 0;
    double restore_ms = 0.0;
    uint32_t generated_tokens = 0;
    bool dflash_used = false;
    const runtime::DFlash2RequestStats* dflash_stats = nullptr;
    bool structured_dflash = false;
    runtime::DraftMaskState draft_mask_state = runtime::DraftMaskState::Idle;
    uint64_t draft_round_id = 0;
    const int32_t* pending_drafts = nullptr;
    std::size_t pending_drafts_size = 0;
    double prefill_ms = 0.0;
    bool hold_emitted = false;
    const char* error_message = nullptr;
};

struct PoolUsage {
    uint64_t arena_used_bytes = 0;
    uint64_t arena_committed_bytes = 0;
    uint64_t arena_capacity_bytes = 0;
    uint64_t kv_reserved_bytes = 0;
    uint32_t kv_used_pages = 0;
    uint32_t kv_total_pages = 0;
    uint32_t sequence_used_slots = 0;
    uint32_t gdn_used_slots = 0;
};

struct MemoryDebugInfo {
    models::DenseWeightBytes dense_weights;
    bool has_dense_weight_view = false;
    uint64_t staging_dispatch_count = 0;
    uint64_t staging_max_image_bytes = 0;
    uint64_t staging_shared_program_bytes = 0;
    uint64_t staging_device_bytes = 0;
    uint64_t staging_host_bytes = 0;
    uint64_t execution_workspace_bytes = 0;
    uint64_t gdn_state_bytes = 0;
    std::vector<uint64_t> row_bucket_workspace_bytes;
};

class ComputeSession {
 public:
    static Result<std::unique_ptr<ComputeSession>> create(const ComputeConfig& config);
    static Result<std::unique_ptr<ComputeSession>> create_borrowed(
        const ComputeConfig& config,
        const models::LoadedModel& model,
        gpu::GpuArena& arena,
        hipStream_t stream);

    ComputeSession(const ComputeSession&) = delete;
    ComputeSession& operator=(const ComputeSession&) = delete;
    ~ComputeSession() noexcept;

    Result<uint64_t> submit(
        std::vector<int32_t> input_ids,
        uint32_t max_new_tokens,
        const scheduling::SamplingConfig& sampling);

    Result<uint64_t> submit(
        std::vector<int32_t> input_ids,
        uint32_t max_new_tokens,
        const scheduling::SamplingConfig& sampling,
        const runtime::ThinkingBudget& thinking,
        const scheduling::PostThinkingSampling& post_thinking = {});

    Result<uint64_t> submit_unconstrained_decode(
        std::vector<int32_t> input_ids, uint32_t max_new_tokens,
        const scheduling::SamplingConfig& sampling,
        const runtime::ThinkingBudget& thinking,
        const scheduling::PostThinkingSampling& post_thinking = {});

    Result<uint64_t> submit_structured_dflash(
        std::vector<int32_t> input_ids, uint32_t max_new_tokens,
        const scheduling::SamplingConfig& sampling,
        const runtime::ThinkingBudget& thinking,
        const scheduling::PostThinkingSampling& post_thinking = {});

    Status set_token_bitmask(uint64_t id, const uint32_t* mask, bool waiting);
    Status set_structured_dflash(uint64_t id, bool delayed, int32_t close_token);
    Status activate_grammar(uint64_t id);
    Status set_draft_masks(uint64_t id, uint64_t round, const uint32_t* mask,
                           uint32_t stride, uint32_t valid_prefix);

    Result<runtime::StepResult> step();
    bool has_pending() const;
    bool has_active_requests() const;

    RequestView request(uint64_t id) const;

    Status set_external_request_id(uint64_t id, int64_t external_request_id);
    Status set_ignore_eos(uint64_t id, bool ignore_eos);
    Status set_prefix_cache_save_hint(uint64_t id, uint32_t hint_position);
    Status set_multimodal_prefill(
        uint64_t id,
        std::shared_ptr<runtime::MultimodalPrefillState> mm,
        int32_t mrope_delta = 0);
    Status cancel(uint64_t id);
    Status retire(uint64_t id);
    Status cancel_all();
    Status mount_muse_kv_bank();
    Status mount_muse_kv_bank_chunks(const std::vector<std::uint64_t>& chunk_ids);
    Status unmount_muse_kv_bank();
    Status clear_muse_kv_bank();
    Result<MuseKvForkResult> run_muse_kv_fork(const MuseKvForkRequest& req);
    Status shutdown();

    bool is_shutdown() const noexcept;
    const ComputeConfig& config() const noexcept;
    double model_load_ms() const noexcept;
    uint32_t max_num_batched_tokens() const noexcept;
    bool dflash2_host_token_ids() const noexcept;
    bool dflash2_batcher_active() const noexcept;
    bool prefix_cache_active() const noexcept;
    uint32_t prefix_cache_checkpoints() const noexcept;
    bool prefix_cache_checkpoints_auto() const noexcept;
    runtime::PrefixCachePolicy prefix_cache_policy() const noexcept;
    std::size_t prefix_cache_host_bytes() const noexcept;
    bool kv_tier_active() const noexcept;
    Result<std::size_t> drain_kv_tier_l2_to_l3();
    Status evict_hot_prefix_cache();
    std::shared_ptr<runtime::KvTierAdapter> kv_tier_adapter() const noexcept;
    Result<runtime::KvTierStats> kv_tier_stats() const;
    runtime::PrefixCacheStats prefix_cache_stats() const;
    runtime::OnlineNgramStats ngram_stats() const noexcept;
    std::string prefix_cache_error() const;
    scheduling::KVCapacitySnapshot kv_capacity_snapshot() const;
    Result<state::FarLruStats> far_lru_stats() const;
    bool far_lru_active() const noexcept;
    std::size_t queued_request_count() const noexcept;
    bool systemone_active() const noexcept;
    bool vision_gpu_active() const noexcept;
    uint32_t clef_max_prompt_tokens() const noexcept;
    Result<runtime::ClefDecideResult> clef_decide(
        const runtime::ClefDecideRequest& request);

    models::ModelInfo model_info() const;
    PoolUsage pool_usage() const;
    MemoryDebugInfo memory_debug();

    // Diagnostics only. The default path performs no device-to-host copy.
    bool has_target_hidden_taps() const noexcept;
    Status begin_parallel_case(const ComputeConfig& config);
    Status finish_parallel_case();
    Status sync_all_ranks() const;
    runtime::TpCoordinator* tp_coordinator() noexcept;
    void sidecar_prealloc_bounds(
        uint32_t& max_sequences,
        uint32_t& max_seq_len,
        uint32_t& max_batch_rows) const noexcept;
    Status release_resident_decode() noexcept;
    Status synchronize() const;
    Status copy_logits(std::vector<float>& out, std::size_t& rows,
                       std::size_t row_limit = SIZE_MAX);
    Status copy_hidden(std::size_t which, std::vector<float>& out, std::size_t& rows,
                       std::size_t& cols);
    Status copy_target_hidden(std::size_t index, std::vector<float>& out,
                              std::size_t& rows, std::size_t& cols,
                              std::size_t& layer);

 private:
    friend class ServeController;
    friend class SpeculationRunner;

    ComputeSession() = default;
    Status initialize(const ComputeConfig& config,
                      const models::LoadedModel* borrowed_model = nullptr,
                      gpu::GpuArena* borrowed_arena = nullptr,
                      hipStream_t borrowed_stream = nullptr);
    Status initialize_parallel_requests();
    Status release_requests();
    Status initialize_single_gpu_runtime();
    Status initialize_tensor_parallel();
    std::size_t drafter_reserve_bytes(const ::shelf::state::GdnStatePoolLayout& layout,
                                     const runtime::ExecutorPlan& target_plan) const;
    std::size_t mtp_batch_requests(uint32_t num_drafts) const;

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace shelf::engine
