#pragma once

#include <shelf/core/status.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/graph.h>
#include <shelf/models/mistral5/mtp.h>
#include <shelf/models/mistral5/residency.h>
#include <shelf/models/mistral5/tp_team.h>
#include <shelf/runtime/inference_backend.h>
#include <shelf/runtime/speculative_budget.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf::mistral5 {

inline constexpr std::int32_t kMistral5BosTokenId = 1;
inline constexpr std::int32_t kMistral5EosTokenId = 2;

struct BackendConfig {
    std::vector<int> devices;
    std::uint32_t max_seq_len = 2048u;
    std::uint32_t max_batch_rows = 64u;
    std::size_t arena_bytes_per_rank = 0u;
    bool force_bf16_kv = false;
    bool validate_qscales = true;
    bool enable_mtp = true;
    std::int32_t mtp_drafts = -1;
    DynKMode dyn_k_mode = DynKMode::Auto;
    DcpMode dcp_mode = DcpMode::Auto;
    std::uint32_t dcp_page_size = kDcpPageSize;
    Mxfp8Mode mxfp8_mode = Mxfp8Mode::Auto;
    GraphMode graph_mode = GraphMode::Auto;
};

struct SpeculativeRoundResult {
    std::vector<std::int32_t> emitted_tokens;
    std::uint32_t planned_k = 0u;
    std::uint32_t drafted = 0u;
    std::uint32_t accepted = 0u;
    bool early_stopped = false;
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
    bool mtp_enabled() const noexcept;
    std::uint32_t max_mtp_drafts() const noexcept { return resolved_mtp_drafts_; }
    bool dyn_k_enabled() const noexcept { return mtp_enabled() && dyn_k_policy_.enabled; }
    const MtpStats& mtp_stats() const noexcept { return mtp_stats_; }
    void reset_mtp_stats() noexcept { mtp_stats_.reset(); }

    Result<std::int32_t> prefill_speculative(
        std::span<const std::int32_t> prompt,
        const runtime::SamplingConfig& sampling,
        std::uint64_t sample_index);

    Result<SpeculativeRoundResult> speculative_decode_round(
        std::int32_t pending_token,
        std::uint32_t max_remaining_tokens,
        const runtime::SamplingConfig& sampling,
        std::uint64_t base_sample_index);

    std::uint32_t seq_len() const noexcept;
    std::uint32_t mtp_seq_len() const noexcept;
    const Mistral5Config& config() const noexcept;
    const Residency& residency() const noexcept { return *residency_; }
    const Mistral5GraphCache& graph_cache() const noexcept { return *graph_cache_; }
    Status shutdown() noexcept;

private:
    explicit Executor(std::unique_ptr<Residency> residency);
    Status validate_tokens(std::span<const std::int32_t> tokens) const;
    Status forward_chunk(
        std::span<const std::int32_t> chunk,
        bool all_logits = false,
        bool include_argmax = false,
        bool record_gdp_snapshots = false,
        bool save_target_hidden = false);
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
        bool save_target_hidden = false);

    Status forward_mtp_chunk(
        std::span<const std::int32_t> tokens,
        bool compute_last_logits,
        bool compute_last_top2,
        bool use_target_readout_as_prev);
    Status run_mtp_rank_chunk(
        std::uint32_t rank,
        std::uint32_t rows,
        std::uint32_t base_mtp_pos,
        bool compute_last_logits,
        bool compute_last_top2,
        bool use_target_readout_as_prev,
        bool capturing,
        const Mistral5StepDescriptor* step_desc,
        bool dcp_sparse_topk);

    Status commit_verify_state(
        std::uint32_t base_pos,
        std::uint32_t total_rows,
        std::uint32_t accepted_drafts);
    Status rollback_mtp_seq_len(std::uint32_t committed_mtp_len);

    std::unique_ptr<Residency> residency_;
    std::unique_ptr<TpTeam> team_;
    std::unique_ptr<Mistral5GraphCache> graph_cache_;
    std::uint32_t resolved_mtp_drafts_ = 0u;
    DynKPolicyConfig dyn_k_policy_{};
    runtime::SpecSessionBudgetState budget_state_{};
    MtpStats mtp_stats_{};
    std::vector<std::int32_t> pending_mtp_tokens_;
    bool mtp_synced_ = false;
    bool shut_down_ = false;
};

std::int32_t sample_logits_cpu(
    std::span<const float> logits,
    const runtime::SamplingConfig& sampling,
    std::uint64_t& rng_state);

Result<std::unique_ptr<runtime::IInferenceBackend>> create_mistral5_backend(
    const std::string& model_dir,
    const BackendConfig& config = {});

}
