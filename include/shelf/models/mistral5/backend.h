#pragma once

#include <shelf/core/status.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/state/graph.h>
#include <shelf/models/mistral5/kernels/mtp.h>
#include <shelf/models/mistral5/state/residency.h>
#include <shelf/models/mistral5/state/slot_pool.h>
#include <shelf/models/mistral5/mcu_v2/runtime.h>
#include <shelf/models/mistral5/state/tp_team.h>
#include <shelf/components/sampling/logit_processor.h>
#include <shelf/components/spec/speculative_budget.h>
#include <shelf/runtime/spec/online_ngram.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf::mistral5 {

inline constexpr std::int32_t kMistral5BosTokenId = 1;
inline constexpr std::int32_t kMistral5EosTokenId = 2;

struct ImageRows {
    std::span<const std::uint32_t> positions{};
    std::span<const bf16_t> embeddings{};

    bool valid_for(std::span<const std::int32_t> prompt, const Mistral5Config& cfg) const noexcept {
        if (positions.empty()) return embeddings.empty();
        if (!cfg.vision_layers || !cfg.dim || positions.size() > prompt.size() ||
            embeddings.size() != positions.size() * cfg.dim) return false;
        std::size_t image = 0;
        for (std::size_t i = 0; i < prompt.size(); ++i) {
            if (prompt[i] == 10 && (image == positions.size() || positions[image++] != i)) return false;
        }
        if (image != positions.size()) return false;
        for (const auto value : embeddings) {
            if ((value.data & 0x7f80u) == 0x7f80u) return false;
        }
        return true;
    }
};

constexpr bool mistral5_mtp_history_fits(
    std::uint32_t used, std::size_t pending, std::uint32_t capacity) noexcept {
    if (capacity > kMistral5MaxBatchRows) capacity = kMistral5MaxBatchRows;
    return used < capacity && pending <= capacity - used && pending <= kGdpSnapshotSlots;
}

bool gpu_gumbel_row_eligible_for_topology(
    const scheduling::SamplingConfig& sampling,
    std::uint32_t tp_size,
    bool p2p_enabled) noexcept;

struct BackendConfig {
    std::vector<int> devices;
    std::uint32_t max_seq_len = 2048u;
    std::uint32_t max_batch_rows = kDefaultMistral5MaxBatchRows;
    std::uint32_t max_concurrent_requests = 1u;
    std::size_t arena_bytes_per_rank = 0u;
    bool force_bf16_kv = false;
    KvCacheSpec kv_cache_spec{};
    bool validate_qscales = true;
    bool enable_mtp = true;
    std::int32_t mtp_drafts = -1;
    DynKMode dyn_k_mode = DynKMode::Auto;
    DcpMode dcp_mode = DcpMode::Auto;
    std::uint32_t dcp_page_size = kDcpPageSize;
    Mxfp8Mode mxfp8_mode = Mxfp8Mode::Auto;
    GraphMode graph_mode = GraphMode::Auto;
    MkMode mk_mode = MkMode::Auto;
    Mistral5McuMode mcu_mode = Mistral5McuMode::Auto;
};

struct MtpRoundSummaryRecord {
    std::uint32_t planned_k = 0u;
    std::uint32_t drafted = 0u;
    std::uint32_t accepted = 0u;
    std::uint32_t emitted_n = 0u;
    bool early_stopped = false;
};

struct SpeculativeRoundResult {
    std::vector<std::int32_t> emitted_tokens;
    std::uint32_t planned_k = 0u;
    std::uint32_t drafted = 0u;
    std::uint32_t accepted = 0u;
    bool early_stopped = false;
    std::vector<MtpRoundSummaryRecord> round_summaries;
    std::uint32_t mtp_src_drafted = 0u;
    std::uint32_t mtp_src_accepted = 0u;
    std::uint32_t ngram_src_drafted = 0u;
    std::uint32_t ngram_src_accepted = 0u;
    bool ngram_consulted = false;
    bool ngram_hit = false;
    bool ngram_skip_mtp = false;
    bool ngram_tail_ext = false;
    bool ngram_replace = false;
};

struct SamplingContext {
    std::span<const std::int32_t> generated{};
    std::span<const std::uint32_t> mask{};

    Status apply(std::span<float> logits, float penalty,
                 std::span<const std::int32_t> drafts = {}) const;
    Status apply(std::span<float> logits, float penalty,
                 std::span<const std::int32_t> drafts,
                 std::vector<std::uint32_t>& scratch_seen_words) const;
};

struct BatchDecodeLaneInput {
    std::uint32_t slot_id = 0u;
    std::int32_t pending_token = 0;
    std::uint32_t max_remaining_tokens = 1u;
    scheduling::SamplingConfig sampling{};
    std::uint64_t sample_index = 0u;
    SamplingContext context{};
    bool ignore_eos = false;
};

struct BatchDecodeLaneOutput {
    std::uint32_t slot_id = 0u;
    std::vector<std::int32_t> emitted_tokens;
    std::uint32_t planned_k = 0u;
    std::uint32_t drafted = 0u;
    std::uint32_t accepted = 0u;
    bool early_stopped = false;
    std::vector<MtpRoundSummaryRecord> round_summaries;
};

class Executor {
public:
    static Result<std::unique_ptr<Executor>> create(std::unique_ptr<Residency> residency);
    ~Executor();

    Executor(const Executor&) = delete;
    Executor& operator=(const Executor&) = delete;

    Status reset();
    Result<std::vector<float>> forward_last_logits(std::span<const std::int32_t> tokens);
    Result<std::vector<float>> forward_all_logits(std::span<const std::int32_t> tokens);
    Result<std::int32_t> forward_last_argmax(std::span<const std::int32_t> tokens);

    // Stage 4: Native MTP speculative prefill & verify round (greedy + exact Gumbel-Max coupling).
    void configure_mtp(std::int32_t requested_drafts, DynKMode dyn_k_mode) noexcept;
    void set_verify_budget(std::uint32_t rows, runtime::SpecBudgetPolicy policy) noexcept {
        verify_budget_ = rows;
        budget_policy_ = policy;
    }
    bool mtp_enabled() const noexcept;
    std::uint32_t max_mtp_drafts() const noexcept { return resolved_mtp_drafts_; }
    bool ngram_enabled() const noexcept { return ngram_enabled_; }
    bool dyn_k_configured() const noexcept { return dyn_k_policy_.enabled; }
    bool dyn_k_enabled() const noexcept { return mtp_enabled() && dyn_k_configured(); }
    bool p2p_aborted() const noexcept;
    bool mcu_poisoned() const noexcept;
    const MtpStats& mtp_stats() const noexcept { return mtp_stats_; }
    void reset_mtp_stats() noexcept { mtp_stats_.reset(); }

    Result<std::int32_t> prefill_speculative(
        std::span<const std::int32_t> prompt,
        const scheduling::SamplingConfig& sampling,
        std::uint64_t sample_index, SamplingContext context = {}, ImageRows images = {});

    Result<SpeculativeRoundResult> speculative_decode_round(
        std::int32_t pending_token,
        std::uint32_t max_remaining_tokens,
        const scheduling::SamplingConfig& sampling,
        std::uint64_t base_sample_index,
        SamplingContext context = {},
        bool ignore_eos = false,
        bool allow_burst = false);

    std::uint32_t max_concurrent_requests() const noexcept;
    void configure_prefix_cache(RadixConfig config) { slot_pool_.configure_prefix_cache(config); }
    void clear_prefix_cache() { slot_pool_.clear_prefix_cache(); }
    const SlotPagePool& slot_pool() const noexcept { return slot_pool_; }
    Result<std::uint32_t> acquire_slot(std::uint32_t prompt_len, std::uint32_t max_new_tokens);
    Status release_slot(std::uint32_t slot_id);
    Result<std::int32_t> prefill_slot(
        std::uint32_t slot_id,
        std::span<const std::int32_t> prompt,
        const scheduling::SamplingConfig& sampling,
        std::uint64_t sample_index,
        bool sync_mtp,
        std::vector<float>* last_logits = nullptr, SamplingContext context = {}, ImageRows images = {});
    Result<std::vector<BatchDecodeLaneOutput>> batched_ar_decode_step(
        std::span<const BatchDecodeLaneInput> lanes,
        bool allow_burst = false);
    Result<std::vector<BatchDecodeLaneOutput>> batched_speculative_decode_round(
        std::span<const BatchDecodeLaneInput> lanes,
        bool allow_burst = false);

    std::uint32_t seq_len() const noexcept;
    std::uint32_t mtp_seq_len() const noexcept;
    const Mistral5Config& config() const noexcept;
    const Residency& residency() const noexcept { return *residency_; }
    const Mistral5GraphCache& graph_cache() const noexcept { return *graph_cache_; }
    bool mcu_v2_enabled() const noexcept;
    mcu_v2::M5McuStats mcu_v2_stats() const noexcept;
    Status shutdown() noexcept;

private:
    explicit Executor(std::unique_ptr<Residency> residency);
    Status validate_tokens(std::span<const std::int32_t> tokens) const;
    Status sync_page_tables();
    Status transfer_prefix(std::uint32_t slot, bool mtp, std::size_t hidden_row,
                           std::span<const std::int32_t> prompt, const PrefixCheckpoint* hit);
    Status detach_mtp_tail(std::uint32_t slot);
    Status forward_chunk(
        std::span<const std::int32_t> chunk,
        bool all_logits = false,
        bool include_argmax = false,
        bool record_gdp_snapshots = false,
        std::uint32_t slot_id = 0u,
        bool compute_logits = true, ImageRows images = {});
    Status forward_batch(
        const Mistral5BatchDescriptor& host_desc,
        bool all_logits,
        bool include_argmax,
        bool record_gdp_snapshots);
    Status run_rank_chunk(
        std::uint32_t rank,
        std::uint32_t rows,
        std::uint32_t base_pos,
        bool all_logits = false,
        bool include_argmax = false,
        bool capturing = false,
        const Mistral5StepDescriptor* step_desc = nullptr,
        bool dcp_sparse_topk = false,
        bool record_gdp_snapshots = false,
        const Mistral5BatchDescriptor* batch_desc = nullptr,
        std::uint32_t num_lanes = 1u,
        std::uint32_t slot_id = 0u,
        bool compute_logits = true,
        bool dcp_packed_topk = false, ImageRows images = {});

    Status forward_mtp_chunk(
        std::span<const std::int32_t> tokens,
        bool compute_last_logits,
        bool compute_last_top2,
        bool use_target_final_hidden_as_prev,
        std::uint32_t slot_id = 0u,
        bool skip_logits_store = false, ImageRows images = {});
    Status forward_mtp_batch(
        const Mistral5BatchDescriptor& host_desc,
        bool compute_last_logits,
        bool compute_last_top2,
        bool gather_last_per_lane,
        bool gather_slot_prev_hidden,
        bool skip_logits_store = false);
    Status run_mtp_rank_chunk(
        std::uint32_t rank,
        std::uint32_t rows,
        std::uint32_t base_mtp_pos,
        bool compute_last_logits,
        bool compute_last_top2,
        bool use_target_final_hidden_as_prev,
        bool capturing,
        const Mistral5StepDescriptor* step_desc,
        bool dcp_sparse_topk,
        const Mistral5BatchDescriptor* batch_desc = nullptr,
        std::uint32_t num_lanes = 1u,
        std::uint32_t slot_id = 0u,
        bool gather_last_per_lane = false,
        bool gather_slot_prev_hidden = false,
        bool skip_logits_store = false,
        bool dcp_packed_topk = false, ImageRows images = {});

    Status commit_verify_state(
        std::uint32_t base_pos,
        std::uint32_t total_rows,
        std::uint32_t accepted_drafts);
    Status rollback_mtp_seq_len(std::uint32_t committed_mtp_len);
    bool gpu_gumbel_row_eligible(const scheduling::SamplingConfig& sampling) noexcept;
    Status sample_rows_gpu_gumbel_coupled(
        std::uint32_t rows,
        std::span<const scheduling::SamplingConfig> samplings,
        std::span<const std::uint64_t> sample_indices,
        std::span<std::int32_t> out_tokens,
        std::span<const float> precomputed_lmax = {},
        std::span<const std::int32_t> precomputed_first_id = {});
    Status sample_rows_gpu_gumbel_coupled_legacy(
        std::uint32_t rows,
        std::span<const scheduling::SamplingConfig> samplings,
        std::span<const std::uint64_t> sample_indices,
        std::span<std::int32_t> out_tokens,
        std::span<const float> precomputed_lmax = {},
        std::uint32_t row_offset = 0u);
    Status sample_rows_gpu_top_p(
        std::uint32_t rows,
        std::span<const scheduling::SamplingConfig> samplings,
        std::span<const std::uint64_t> sample_indices,
        std::span<std::int32_t> out_tokens,
        std::span<const float> precomputed_lmax = {},
        std::span<const std::int32_t> precomputed_first_id = {},
        std::uint32_t row_offset = 0u);
    Status ensure_top_p_workspace(std::uint32_t rows);
    Result<bool> try_mcu_v2_single_slot_ar(
        std::int32_t pending_token,
        std::uint32_t max_remaining_tokens,
        const scheduling::SamplingConfig& sampling,
        std::uint64_t base_sample_index,
        bool ignore_eos,
        bool allow_burst,
        SpeculativeRoundResult& out);
    Result<bool> try_mcu_v2_single_slot_mtp(
        std::int32_t pending_token,
        std::uint32_t max_remaining_tokens,
        std::uint32_t planned_k,
        const scheduling::SamplingConfig& sampling,
        std::uint64_t base_sample_index,
        bool ignore_eos,
        bool allow_burst,
        SpeculativeRoundResult& out);
    Result<bool> try_mcu_v2_batched_ar(
        std::span<const BatchDecodeLaneInput> lanes,
        bool allow_burst,
        std::vector<BatchDecodeLaneOutput>& out);
    Result<bool> try_mcu_v2_batched_mtp(
        std::span<const BatchDecodeLaneInput> lanes,
        std::uint32_t uniform_k,
        bool allow_burst,
        std::vector<BatchDecodeLaneOutput>& out);

    Status check_ready() const;

    std::unique_ptr<Residency> residency_;
    std::unique_ptr<TpTeam> team_;
    std::unique_ptr<Mistral5GraphCache> graph_cache_;
    std::unique_ptr<mcu_v2::Mistral5McuV2Runtime> mcu_v2_;
    bool mcu_hip_stream_dirty_ = true;
    SlotPagePool slot_pool_{};
    std::uint32_t resolved_mtp_drafts_ = 0u;
    DynKPolicyConfig dyn_k_policy_{};
    std::uint32_t verify_budget_ = 0u;
    runtime::SpecBudgetPolicy budget_policy_ = runtime::SpecBudgetPolicy::Auto;
    runtime::SpecSessionBudgetState budget_state_{};
    MtpStats mtp_stats_{};
    std::vector<std::int32_t> pending_mtp_tokens_;
    std::vector<std::uint32_t> logit_scratch_words_;
    std::array<std::uint32_t, kMistral5MaxConcurrentRequests> host_keep_counts_{};
    std::array<std::uint32_t, kMistral5MaxConcurrentRequests> host_gather_rows_{};
    bool ngram_enabled_ = false;
    runtime::OnlineNgramMatcher ngram_matcher_{};
    bool mtp_synced_ = false;
    bool shut_down_ = false;
};

Result<std::int32_t> sample_logits_cpu(
    std::span<const float> logits,
    const scheduling::SamplingConfig& sampling,
    std::uint64_t sample_index, SamplingContext context = {});

}
