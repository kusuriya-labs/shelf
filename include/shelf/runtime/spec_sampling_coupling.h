#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/kernels/optimized/sampling_rng.h>
#include <shelf/runtime/spec_decode.h>

#include <cstdint>
#include <span>
#include <vector>

namespace shelf::runtime {

enum class SpecSamplingCouplingMode : uint8_t {
    Off = 0u,
    GumbelMax = 1u,
};

struct SpecCouplingPolicy {
    SpecSamplingCouplingMode coupling_mode = SpecSamplingCouplingMode::Off;

    bool enabled() const noexcept {
        return coupling_mode == SpecSamplingCouplingMode::GumbelMax;
    }
};

SpecSamplingCouplingMode parse_spec_sampling_coupling_mode(const char* value) noexcept;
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

inline bool drafter_needs_gumbel_coupling(
    const scheduling::SamplingConfig& target_sampling,
    const SpecCouplingPolicy& policy) noexcept {
    return policy.enabled() && target_sampling.temperature > 0.0f;
}

inline scheduling::SamplingConfig build_gumbel_drafter_sampling(
    const scheduling::SamplingConfig& target_sampling,
    const SpecCouplingPolicy& policy) noexcept {
    scheduling::SamplingConfig out{};
    if (drafter_needs_gumbel_coupling(target_sampling, policy)) {
        out = target_sampling;
        out.presence_penalty = 0.0f;
        out.langmix_guard_flags = 0u;
    }
    return out;
}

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

}
