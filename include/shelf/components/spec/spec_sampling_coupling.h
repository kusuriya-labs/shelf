#pragma once

#include <shelf/components/spec/spec_verify_result.h>
#include <shelf/core/status.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/kernels/optimized/sampling_limits.h>
#include <shelf/kernels/optimized/sampling_rng.h>

#include <cmath>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::runtime {

enum class SpecSamplingCouplingMode : uint8_t {
    Off = 0u,
    GumbelMax = 1u,
    Auto = 2u,
};

enum class SpecCouplingBackend : uint8_t {
    None = 0u,
    Mtp = 1u,
    DFlash2 = 2u,
    Hy4Flash = 3u,
};

struct SpecCouplingPolicy {
    SpecSamplingCouplingMode coupling_mode = SpecSamplingCouplingMode::Auto;

    bool is_off() const noexcept {
        return coupling_mode == SpecSamplingCouplingMode::Off;
    }

    bool is_auto() const noexcept {
        return coupling_mode == SpecSamplingCouplingMode::Auto;
    }

    bool is_forced() const noexcept {
        return coupling_mode == SpecSamplingCouplingMode::GumbelMax;
    }

    bool enabled() const noexcept {
        return coupling_mode != SpecSamplingCouplingMode::Off;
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

inline constexpr bool spec_topk_partitioned_eligible(uint32_t top_k) noexcept {
    return top_k >= 1u && top_k <= ::shelf::kernel::kStochasticPartitionedTopKMaxK;
}

inline bool spec_batch_homogeneous_partitioned_topk(
    std::span<const scheduling::SamplingConfig> configs,
    uint32_t& out_top_k) noexcept {
    out_top_k = 0u;
    if (configs.empty()) return false;
    uint32_t uniform_k = 0u;
    for (const auto& cfg : configs) {
        if (!(cfg.temperature > 0.0f) || !std::isfinite(cfg.temperature)) {
            return false;
        }
        if (!spec_topk_partitioned_eligible(cfg.top_k)) {
            return false;
        }
        if (uniform_k == 0u) {
            uniform_k = cfg.top_k;
        } else if (uniform_k != cfg.top_k) {
            return false;
        }
    }
    out_top_k = uniform_k;
    return uniform_k > 0u;
}

inline bool spec_coupling_active_for_request(
    SpecCouplingBackend backend,
    float temperature,
    uint32_t top_k,
    const SpecCouplingPolicy& policy) noexcept {
    if (!(temperature > 0.0f) || !std::isfinite(temperature)) return false;
    switch (policy.coupling_mode) {
        case SpecSamplingCouplingMode::Off:
            return false;
        case SpecSamplingCouplingMode::GumbelMax:
            return true;
        case SpecSamplingCouplingMode::Auto:
            return backend == SpecCouplingBackend::Mtp &&
                   spec_topk_partitioned_eligible(top_k);
    }
    return false;
}

inline bool mtp_batch_auto_coupling_eligible(
    std::span<const scheduling::SamplingConfig> non_stopped_samplings,
    const SpecCouplingPolicy& policy,
    bool has_copy_override = false) noexcept {
    if (!policy.is_auto()) return true;
    if (has_copy_override) return false;
    uint32_t uniform_k = 0u;
    return spec_batch_homogeneous_partitioned_topk(non_stopped_samplings, uniform_k);
}

inline bool mtp_coupling_eligible(
    const scheduling::SamplingConfig& sampling,
    const SpecCouplingPolicy& policy,
    uint32_t configured_drafts,
    bool sharded_head,
    bool multi_rank,
    bool serial_verify,
    bool precomputed) noexcept {
    if (sharded_head || precomputed) return false;
    if (policy.is_auto() && (configured_drafts != 2u || multi_rank || serial_verify)) {
        return false;
    }
    return spec_coupling_active_for_request(
        SpecCouplingBackend::Mtp, sampling.temperature, sampling.top_k, policy);
}

inline bool target_row_needs_pre_filter_gumbel(
    SpecCouplingBackend backend,
    uint8_t sampling_mode,
    float temperature,
    uint32_t top_k,
    const SpecCouplingPolicy& policy,
    bool batch_partitioned_topk_eligible = true) noexcept {
    if (sampling_mode != static_cast<uint8_t>(scheduling::SamplingMode::Stochastic)) {
        return false;
    }
    if (policy.is_auto() && !batch_partitioned_topk_eligible) {
        return false;
    }
    return spec_coupling_active_for_request(backend, temperature, top_k, policy);
}

inline uint32_t spec_coupling_pre_filter_flag_for_row(
    SpecCouplingBackend backend,
    uint8_t sampling_mode,
    float temperature,
    uint32_t top_k,
    const SpecCouplingPolicy& policy,
    bool batch_partitioned_topk_eligible = true) noexcept {
    return target_row_needs_pre_filter_gumbel(
               backend, sampling_mode, temperature, top_k, policy,
               batch_partitioned_topk_eligible)
               ? ::shelf::kernel::kSamplingPreFilterGumbelFlag
               : 0u;
}

inline bool hy4_uses_gumbel_coupling(const SpecCouplingPolicy& policy) noexcept {
    return policy.coupling_mode == SpecSamplingCouplingMode::GumbelMax;
}

inline bool drafter_needs_gumbel_coupling(
    const scheduling::SamplingConfig& target_sampling,
    const SpecCouplingPolicy& policy,
    SpecCouplingBackend backend = SpecCouplingBackend::Mtp) noexcept {
    if (backend == SpecCouplingBackend::None) return false;
    return spec_coupling_active_for_request(
        backend, target_sampling.temperature, target_sampling.top_k, policy);
}

inline scheduling::SamplingConfig build_gumbel_drafter_sampling(
    const scheduling::SamplingConfig& target_sampling,
    const SpecCouplingPolicy& policy,
    SpecCouplingBackend backend = SpecCouplingBackend::Mtp) noexcept {
    scheduling::SamplingConfig out{};
    if (drafter_needs_gumbel_coupling(target_sampling, policy, backend)) {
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

float min_p_logit_delta_floor(float temperature, float min_p) noexcept;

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
