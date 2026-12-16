#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/kernels/optimized/sampling_rng.h>
#include <shelf/runtime/logit_bias.h>
#include <shelf/runtime/online_ngram.h>
#include <shelf/runtime/presence_penalty.h>
#include <shelf/runtime/spec_decode.h>

#include <cstdint>
#include <span>
#include <vector>

namespace shelf::runtime {

enum class SpecSamplingCouplingMode : uint8_t {
    Off = 0u,
    GumbelMax = 1u,
    RejectionResidual = 2u,
};

struct SpecCouplingPolicy {
    SpecSamplingCouplingMode coupling_mode = SpecSamplingCouplingMode::Off;
    bool drafter_penalty_align = false;
    float ngram_logit_bias_suppress_threshold = -4.0f;
    float ngram_presence_suppress_threshold = 1.0f;

    bool any_enabled() const noexcept {
        return coupling_mode != SpecSamplingCouplingMode::Off || drafter_penalty_align;
    }
};

SpecSamplingCouplingMode parse_spec_sampling_coupling_mode(const char* value) noexcept;
bool parse_drafter_penalty_align(const char* value) noexcept;
SpecCouplingPolicy resolve_spec_coupling_policy() noexcept;

class ScopedSpecCouplingPolicy {
public:
    explicit ScopedSpecCouplingPolicy(SpecCouplingPolicy policy) noexcept;
    ~ScopedSpecCouplingPolicy() noexcept;
    ScopedSpecCouplingPolicy(const ScopedSpecCouplingPolicy&) = delete;
    ScopedSpecCouplingPolicy& operator=(const ScopedSpecCouplingPolicy&) = delete;

private:
    bool had_previous_ = false;
    SpecCouplingPolicy previous_{};
};

inline uint64_t spec_step_sample_index(uint64_t base_sample_index, uint32_t draft_step) noexcept {
    return base_sample_index + static_cast<uint64_t>(draft_step);
}

inline double spec_coupling_uniform_f64(
    uint64_t seed,
    uint64_t sample_index,
    uint64_t attempt,
    uint64_t token_id) noexcept {
    const uint64_t bits =
        ::shelf::kernel::sampling_rng_bits(seed, sample_index, attempt, token_id);
    return (static_cast<double>(bits >> 11u) + 0.5) * 0x1p-53;
}

inline scheduling::SamplingConfig build_aligned_drafter_sampling(
    const scheduling::SamplingConfig& target_sampling,
    const SpecCouplingPolicy& policy) noexcept {
    scheduling::SamplingConfig out{};
    if (policy.coupling_mode == SpecSamplingCouplingMode::GumbelMax &&
        target_sampling.temperature > 0.0f) {
        out = target_sampling;
        if (!policy.drafter_penalty_align) {
            out.presence_penalty = 0.0f;
            out.langmix_guard_flags = 0u;
        }
    } else if (policy.drafter_penalty_align) {
        out.presence_penalty = target_sampling.presence_penalty;
        out.langmix_guard_flags = target_sampling.langmix_guard_flags;
    }
    return out;
}

inline bool drafter_needs_aligned_execution(
    const scheduling::SamplingConfig& target_sampling,
    const SpecCouplingPolicy& policy) noexcept {
    if (policy.coupling_mode == SpecSamplingCouplingMode::GumbelMax &&
        target_sampling.temperature > 0.0f) {
        return true;
    }
    if (policy.drafter_penalty_align &&
        (target_sampling.presence_penalty != 0.0f || target_sampling.langmix_guard_flags != 0u)) {
        return true;
    }
    return false;
}

struct DrafterLogitModifiers {
    float presence_penalty = 0.0f;
    const uint32_t* presence_bitset = nullptr;
    uint32_t presence_bitset_words = 0u;
    std::span<const int32_t> presence_tokens{};
    std::span<const int32_t> in_flight_draft_tokens{};
    std::span<const LogitBiasEntry> logit_bias{};
    const uint32_t* token_bitmask = nullptr;
};

void apply_drafter_logit_modifiers_host(
    float* logits,
    uint32_t vocab_size,
    const DrafterLogitModifiers& modifiers) noexcept;

void apply_drafter_candidate_modifiers_host(
    std::span<const int32_t> candidate_ids,
    std::span<float> candidate_logits,
    uint32_t vocab_size,
    const DrafterLogitModifiers& modifiers) noexcept;

void filter_ngram_proposal_for_penalties(
    OnlineNgramProposal& proposal,
    const SpecCouplingPolicy& policy,
    const scheduling::SamplingConfig& sampling,
    std::span<const int32_t> presence_tokens,
    std::span<const LogitBiasEntry> logit_bias,
    const uint32_t* token_bitmask,
    uint32_t vocab_size,
    bool has_neural_fallback) noexcept;

struct FilteredDistribution {
    std::vector<int32_t> active_ids;
    std::vector<float> active_scaled_logits;
    std::vector<double> active_probs;
    float max_logit = -3.4e38f;
    bool valid = false;
};

Status build_filtered_distribution_host(
    const float* logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    FilteredDistribution& out);

Status build_filtered_candidate_distribution_host(
    std::span<const int32_t> candidate_ids,
    std::span<const float> candidate_logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    FilteredDistribution& out);

Status sample_gumbel_coupled_from_filtered_host(
    const FilteredDistribution& dist,
    const scheduling::SamplingConfig& sampling,
    uint64_t sample_index,
    int32_t& out_token);

Status sample_gumbel_coupled_host(
    const float* logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    uint64_t sample_index,
    int32_t& out_token);

Status sample_gumbel_coupled_candidates_host(
    std::span<const int32_t> candidate_ids,
    std::span<const float> candidate_logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    uint64_t sample_index,
    int32_t& out_token);

Status expand_filtered_probs_dense_host(
    const FilteredDistribution& dist,
    uint32_t vocab_size,
    std::vector<double>& dense_probs);

Status verify_gumbel_coupled_chain_host(
    const int32_t* drafts,
    uint32_t num_drafts,
    const float* target_logits_rows,
    uint32_t target_row_stride,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& target_sampling,
    uint64_t base_sample_index,
    bool bonus_token_enabled,
    SpecVerifyResult& out);

Status verify_rejection_residual_chain_host(
    const int32_t* drafts,
    uint32_t num_drafts,
    const float* draft_logits_rows,
    uint32_t draft_row_stride,
    const float* target_logits_rows,
    uint32_t target_row_stride,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& draft_sampling,
    const scheduling::SamplingConfig& target_sampling,
    uint64_t base_sample_index,
    bool bonus_token_enabled,
    SpecVerifyResult& out);

Status verify_rejection_residual_probs_host(
    const int32_t* drafts,
    uint32_t num_drafts,
    const double* draft_probs_rows,
    const double* target_probs_rows,
    uint32_t vocab_size,
    uint64_t seed,
    uint64_t base_sample_index,
    bool bonus_token_enabled,
    SpecVerifyResult& out);

}
