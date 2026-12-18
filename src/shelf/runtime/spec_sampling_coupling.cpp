#include <shelf/runtime/spec_sampling_coupling.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string_view>

namespace shelf::runtime {
namespace {

thread_local bool g_policy_override_active = false;
thread_local SpecCouplingPolicy g_policy_override{};

bool iequals(std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0u; i < a.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(a[i])) !=
            std::tolower(static_cast<unsigned char>(b[i]))) {
            return false;
        }
    }
    return true;
}

struct ScoredToken {
    float logit = 0.0f;
    int32_t token = -1;
};

bool scored_token_better(const ScoredToken& a, const ScoredToken& b) noexcept {
    return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
}

Status build_filtered_from_pairs(
    std::vector<ScoredToken>& items,
    const scheduling::SamplingConfig& sampling,
    FilteredDistribution& out) {
    out.active_ids.clear();
    out.active_scaled_logits.clear();
    out.active_probs.clear();
    out.max_logit = -3.4e38f;
    out.valid = false;

    if (items.empty()) {
        return Status::invalid_argument("no finite logits available for sampling", __FILE__, __LINE__);
    }
    if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.0f) {
        return Status::invalid_argument("invalid sampling temperature", __FILE__, __LINE__);
    }
    if (!std::isfinite(sampling.top_p) || !(sampling.top_p > 0.0f && sampling.top_p <= 1.0f)) {
        return Status::invalid_argument("invalid sampling top_p", __FILE__, __LINE__);
    }
    if (!std::isfinite(sampling.min_p) || sampling.min_p < 0.0f || sampling.min_p > 1.0f) {
        return Status::invalid_argument("invalid sampling min_p", __FILE__, __LINE__);
    }

    if (sampling.temperature == 0.0f) {
        const auto best = std::min_element(items.begin(), items.end(), scored_token_better);
        out.max_logit = best->logit;
        out.active_ids.push_back(best->token);
        out.active_scaled_logits.push_back(0.0f);
        out.active_probs.push_back(1.0);
        out.valid = true;
        return Status::make_ok();
    }

    const std::size_t keep_k =
        (sampling.top_k > 0u && sampling.top_k < items.size())
            ? static_cast<std::size_t>(sampling.top_k)
            : items.size();
    if (keep_k < items.size()) {
        std::partial_sort(items.begin(), items.begin() + static_cast<std::ptrdiff_t>(keep_k),
                          items.end(), scored_token_better);
        items.resize(keep_k);
    } else {
        std::sort(items.begin(), items.end(), scored_token_better);
    }

    const float lmax = items[0].logit;
    if (!std::isfinite(lmax)) {
        return Status::invalid_argument("max logit is non-finite", __FILE__, __LINE__);
    }
    const double inv_temp = 1.0 / static_cast<double>(sampling.temperature);
    std::vector<double> weights(items.size(), 0.0);
    double z_total = 0.0;
    for (std::size_t i = 0u; i < items.size(); ++i) {
        const double scaled = static_cast<double>(items[i].logit - lmax) * inv_temp;
        const double w = std::exp(scaled);
        if (!std::isfinite(w)) {
            return Status::invalid_argument("non-finite softmax weight", __FILE__, __LINE__);
        }
        weights[i] = w;
        z_total += w;
    }
    if (!std::isfinite(z_total) || !(z_total > 0.0)) {
        return Status::invalid_argument("non-positive softmax normalizer", __FILE__, __LINE__);
    }

    const bool top_p_active = sampling.top_p < 1.0f;
    const bool min_p_active = sampling.min_p > 0.0f;
    const double top_p_mass = top_p_active ? static_cast<double>(sampling.top_p) * z_total : 0.0;

    out.max_logit = lmax;
    out.active_ids.reserve(items.size());
    out.active_scaled_logits.reserve(items.size());
    out.active_probs.reserve(items.size());

    double prefix = 0.0;
    double active_z = 0.0;
    for (std::size_t i = 0u; i < items.size(); ++i) {
        const double w = weights[i];
        const bool take = (i == 0u) ||
            ((!top_p_active || prefix < top_p_mass) &&
             (!min_p_active || static_cast<float>(w) >= sampling.min_p));
        if (take) {
            out.active_ids.push_back(items[i].token);
            out.active_scaled_logits.push_back((items[i].logit - lmax) / sampling.temperature);
            out.active_probs.push_back(w);
            active_z += w;
        }
        prefix += w;
    }

    if (out.active_ids.empty() || !std::isfinite(active_z) || !(active_z > 0.0)) {
        return Status::invalid_state("filtered distribution is empty", __FILE__, __LINE__);
    }
    const double inv_active_z = 1.0 / active_z;
    for (double& p : out.active_probs) {
        p *= inv_active_z;
    }
    out.valid = true;
    return Status::make_ok();
}

}

SpecSamplingCouplingMode parse_spec_sampling_coupling_mode(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') {
        return SpecSamplingCouplingMode::Auto;
    }
    const std::string_view sv(value);
    if (iequals(sv, "auto")) {
        return SpecSamplingCouplingMode::Auto;
    }
    if (iequals(sv, "0") || iequals(sv, "off") || iequals(sv, "none") || iequals(sv, "false")) {
        return SpecSamplingCouplingMode::Off;
    }
    if (iequals(sv, "1") || iequals(sv, "on") || iequals(sv, "true") ||
        iequals(sv, "gumbel") || iequals(sv, "gumbel_max") || iequals(sv, "gumbel-max")) {
        return SpecSamplingCouplingMode::GumbelMax;
    }
    return SpecSamplingCouplingMode::Off;
}

SpecCouplingPolicy resolve_spec_coupling_policy() noexcept {
    if (g_policy_override_active) {
        return g_policy_override;
    }
    SpecCouplingPolicy policy{};
    policy.coupling_mode =
        parse_spec_sampling_coupling_mode(std::getenv("SHELF_SPEC_SAMPLING_COUPLING"));
    return policy;
}

ScopedSpecCouplingPolicy::ScopedSpecCouplingPolicy(SpecCouplingPolicy policy) noexcept
    : had_previous_(g_policy_override_active), previous_(g_policy_override) {
    g_policy_override_active = true;
    g_policy_override = policy;
}

ScopedSpecCouplingPolicy::~ScopedSpecCouplingPolicy() noexcept {
    g_policy_override_active = had_previous_;
    g_policy_override = previous_;
}

Status validate_sampling_config_host(const scheduling::SamplingConfig& sampling) {
    if (!std::isfinite(sampling.temperature) || sampling.temperature < 0.0f) {
        return Status::invalid_argument("invalid sampling temperature", __FILE__, __LINE__);
    }
    if (!std::isfinite(sampling.top_p) || !(sampling.top_p > 0.0f && sampling.top_p <= 1.0f)) {
        return Status::invalid_argument("invalid sampling top_p", __FILE__, __LINE__);
    }
    if (!std::isfinite(sampling.min_p) || sampling.min_p < 0.0f || sampling.min_p > 1.0f) {
        return Status::invalid_argument("invalid sampling min_p", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status scan_logits_max_host(
    const float* logits,
    uint32_t vocab_size,
    float& out_lmax,
    int32_t& out_argmax) {
    bool any_finite = false;
    float lmax = -std::numeric_limits<float>::infinity();
    int32_t best_tok = -1;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const float val = logits[v];
        if (std::isnan(val) || val == std::numeric_limits<float>::infinity()) {
            return Status::invalid_argument("NaN or positive infinity in logits", __FILE__, __LINE__);
        }
        if (std::isfinite(val)) {
            if (!any_finite || val > lmax) {
                any_finite = true;
                lmax = val;
                best_tok = static_cast<int32_t>(v);
            }
        }
    }
    if (!any_finite || !std::isfinite(lmax)) {
        return Status::invalid_argument("no finite logits available for sampling", __FILE__, __LINE__);
    }
    out_lmax = lmax;
    out_argmax = best_tok;
    return Status::make_ok();
}

Status build_filtered_distribution_host(
    const float* logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    FilteredDistribution& out) {
    out.active_ids.clear();
    out.active_scaled_logits.clear();
    out.active_probs.clear();
    out.max_logit = -3.4e38f;
    out.valid = false;
    if (logits == nullptr || vocab_size == 0u || vocab_size > 0x7fffffffu) {
        return Status::invalid_argument("invalid logits buffer", __FILE__, __LINE__);
    }
    Status cfg_st = validate_sampling_config_host(sampling);
    if (!cfg_st.ok()) return cfg_st;

    // Fast path for greedy (temperature == 0): single linear pass, zero heap allocations.
    if (sampling.temperature == 0.0f) {
        float lmax = 0.0f;
        int32_t best_tok = -1;
        Status st = scan_logits_max_host(logits, vocab_size, lmax, best_tok);
        if (!st.ok()) return st;
        out.max_logit = lmax;
        out.active_ids.push_back(best_tok);
        out.active_scaled_logits.push_back(0.0f);
        out.active_probs.push_back(1.0);
        out.valid = true;
        return Status::make_ok();
    }

    // Exact O(V) min_p pre-filter when top_k == 0 and min_p > 0:
    // Because exp((logit - lmax)/T) is monotone in logit, every token surviving min_p precedes
    // every rejected token in the globally sorted order, so sorting only survivors is exact.
    if (sampling.top_k == 0u && sampling.min_p > 0.0f) {
        float lmax = 0.0f;
        int32_t best_tok = -1;
        Status st = scan_logits_max_host(logits, vocab_size, lmax, best_tok);
        if (!st.ok()) return st;

        struct WeightedToken {
            float logit = 0.0f;
            int32_t token = -1;
            double weight = 0.0;
        };
        const double inv_temp = 1.0 / static_cast<double>(sampling.temperature);
        const bool top_p_active = sampling.top_p < 1.0f;
        const double log_min_p_floor = std::log(static_cast<double>(sampling.min_p)) - 1e-3;

        std::vector<WeightedToken> survivors;
        survivors.reserve(64u);
        double z_total = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            const float val = logits[v];
            if (!std::isfinite(val)) continue;
            const double scaled = static_cast<double>(val - lmax) * inv_temp;
            if (!top_p_active) {
                if (scaled < log_min_p_floor) continue;
                const double w = std::exp(scaled);
                if (!std::isfinite(w)) {
                    return Status::invalid_argument("non-finite softmax weight", __FILE__, __LINE__);
                }
                if (val == lmax || static_cast<float>(w) >= sampling.min_p) {
                    survivors.push_back(WeightedToken{val, static_cast<int32_t>(v), w});
                }
            } else {
                double w = 0.0;
                if (scaled >= -745.0) {
                    w = std::exp(scaled);
                    if (!std::isfinite(w)) {
                        return Status::invalid_argument("non-finite softmax weight", __FILE__, __LINE__);
                    }
                    z_total += w;
                }
                if (scaled >= log_min_p_floor &&
                    (val == lmax || static_cast<float>(w) >= sampling.min_p)) {
                    survivors.push_back(WeightedToken{val, static_cast<int32_t>(v), w});
                }
            }
        }
        if (top_p_active && (!std::isfinite(z_total) || !(z_total > 0.0))) {
            return Status::invalid_argument("non-positive softmax normalizer", __FILE__, __LINE__);
        }
        std::sort(survivors.begin(), survivors.end(),
                  [](const WeightedToken& a, const WeightedToken& b) noexcept {
                      return a.logit > b.logit || (a.logit == b.logit && a.token < b.token);
                  });

        const double top_p_mass = top_p_active ? static_cast<double>(sampling.top_p) * z_total : 0.0;
        out.max_logit = lmax;
        out.active_ids.reserve(survivors.size());
        out.active_scaled_logits.reserve(survivors.size());
        out.active_probs.reserve(survivors.size());

        double prefix = 0.0;
        double active_z = 0.0;
        for (std::size_t i = 0u; i < survivors.size(); ++i) {
            const auto& s = survivors[i];
            if (i == 0u || !top_p_active || prefix < top_p_mass) {
                out.active_ids.push_back(s.token);
                out.active_scaled_logits.push_back((s.logit - lmax) / sampling.temperature);
                out.active_probs.push_back(s.weight);
                active_z += s.weight;
            }
            prefix += s.weight;
        }
        if (out.active_ids.empty() || !std::isfinite(active_z) || !(active_z > 0.0)) {
            return Status::invalid_state("filtered distribution is empty", __FILE__, __LINE__);
        }
        const double inv_active_z = 1.0 / active_z;
        for (double& p : out.active_probs) {
            p *= inv_active_z;
        }
        out.valid = true;
        return Status::make_ok();
    }

    std::vector<ScoredToken> items;
    items.reserve(vocab_size);
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const float val = logits[v];
        if (std::isnan(val) || val == std::numeric_limits<float>::infinity()) {
            return Status::invalid_argument("NaN or positive infinity in logits", __FILE__, __LINE__);
        }
        if (std::isfinite(val)) {
            items.push_back(ScoredToken{val, static_cast<int32_t>(v)});
        }
    }
    return build_filtered_from_pairs(items, sampling, out);
}

Status build_filtered_candidate_distribution_host(
    std::span<const int32_t> candidate_ids,
    std::span<const float> candidate_logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    FilteredDistribution& out) {
    out.valid = false;
    if (candidate_ids.size() != candidate_logits.size() || candidate_ids.empty()) {
        return Status::invalid_argument("invalid candidate list", __FILE__, __LINE__);
    }
    std::vector<ScoredToken> items;
    items.reserve(candidate_ids.size());
    for (std::size_t i = 0u; i < candidate_ids.size(); ++i) {
        const int32_t id = candidate_ids[i];
        const float val = candidate_logits[i];
        if (std::isnan(val) || val == std::numeric_limits<float>::infinity()) {
            return Status::invalid_argument("NaN or positive infinity in candidate logits", __FILE__, __LINE__);
        }
        if (id < 0 || (vocab_size != 0u && static_cast<uint32_t>(id) >= vocab_size)) {
            continue;
        }
        if (std::isfinite(val)) {
            items.push_back(ScoredToken{val, id});
        }
    }
    return build_filtered_from_pairs(items, sampling, out);
}

Status sample_gumbel_coupled_from_filtered_host(
    const FilteredDistribution& dist,
    const scheduling::SamplingConfig& sampling,
    uint64_t sample_index,
    int32_t& out_token) {
    out_token = -1;
    if (!dist.valid || dist.active_ids.empty() ||
        dist.active_ids.size() != dist.active_scaled_logits.size()) {
        return Status::invalid_argument("filtered distribution is not valid", __FILE__, __LINE__);
    }
    if (sampling.temperature == 0.0f) {
        out_token = dist.active_ids[0];
        return Status::make_ok();
    }
    float best_score = -std::numeric_limits<float>::infinity();
    int32_t best_token = -1;
    for (std::size_t i = 0u; i < dist.active_ids.size(); ++i) {
        const int32_t tok = dist.active_ids[i];
        const float u = ::shelf::kernel::sampling_uniform(
            sampling.seed, sample_index, 0u, static_cast<uint64_t>(static_cast<uint32_t>(tok)));
        const float score = dist.active_scaled_logits[i] + ::shelf::kernel::sampling_gumbel(u);
        if (best_token < 0 || score > best_score || (score == best_score && tok < best_token)) {
            best_score = score;
            best_token = tok;
        }
    }
    if (best_token < 0) {
        return Status::invalid_state("gumbel sampling failed to select a token", __FILE__, __LINE__);
    }
    out_token = best_token;
    return Status::make_ok();
}

Status sample_gumbel_coupled_host(
    const float* logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    uint64_t sample_index,
    int32_t& out_token) {
    out_token = -1;
    if (logits == nullptr || vocab_size == 0u || vocab_size > 0x7fffffffu) {
        return Status::invalid_argument("invalid logits buffer", __FILE__, __LINE__);
    }
    Status cfg_st = validate_sampling_config_host(sampling);
    if (!cfg_st.ok()) return cfg_st;

    // Exact O(V), zero-allocation paths when no top_k / top_p sorting is needed:
    // Gumbel-Max argmax with lowest-id tie-breaking is completely order-independent.
    if (sampling.temperature == 0.0f) {
        float lmax = 0.0f;
        int32_t best_tok = -1;
        Status st = scan_logits_max_host(logits, vocab_size, lmax, best_tok);
        if (!st.ok()) return st;
        out_token = best_tok;
        return Status::make_ok();
    }
    if (sampling.top_k == 0u && sampling.top_p == 1.0f) {
        float lmax = 0.0f;
        int32_t best_tok_dummy = -1;
        Status st = scan_logits_max_host(logits, vocab_size, lmax, best_tok_dummy);
        if (!st.ok()) return st;

        const bool min_p_active = sampling.min_p > 0.0f;
        const double inv_temp = 1.0 / static_cast<double>(sampling.temperature);
        const double log_min_p_floor =
            min_p_active ? (std::log(static_cast<double>(sampling.min_p)) - 1e-3)
                         : -std::numeric_limits<double>::infinity();

        float best_score = -std::numeric_limits<float>::infinity();
        int32_t best_token = -1;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            const float val = logits[v];
            if (!std::isfinite(val)) continue;
            if (min_p_active) {
                const double scaled_d = static_cast<double>(val - lmax) * inv_temp;
                if (scaled_d < log_min_p_floor) continue;
                const double w = std::exp(scaled_d);
                if (!std::isfinite(w)) {
                    return Status::invalid_argument("non-finite softmax weight", __FILE__, __LINE__);
                }
                if (val != lmax && static_cast<float>(w) < sampling.min_p) continue;
            }
            const int32_t tok = static_cast<int32_t>(v);
            const float u = ::shelf::kernel::sampling_uniform(
                sampling.seed, sample_index, 0u, static_cast<uint64_t>(v));
            const float score = ((val - lmax) / sampling.temperature) + ::shelf::kernel::sampling_gumbel(u);
            if (best_token < 0 || score > best_score || (score == best_score && tok < best_token)) {
                best_score = score;
                best_token = tok;
            }
        }
        if (best_token < 0) {
            return Status::invalid_state("gumbel sampling failed to select a token", __FILE__, __LINE__);
        }
        out_token = best_token;
        return Status::make_ok();
    }

    FilteredDistribution dist;
    Status st = build_filtered_distribution_host(logits, vocab_size, sampling, dist);
    if (!st.ok()) return st;
    return sample_gumbel_coupled_from_filtered_host(dist, sampling, sample_index, out_token);
}

Status sample_gumbel_coupled_candidates_host(
    std::span<const int32_t> candidate_ids,
    std::span<const float> candidate_logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    uint64_t sample_index,
    int32_t& out_token) {
    FilteredDistribution dist;
    Status st = build_filtered_candidate_distribution_host(
        candidate_ids, candidate_logits, vocab_size, sampling, dist);
    if (!st.ok()) return st;
    return sample_gumbel_coupled_from_filtered_host(dist, sampling, sample_index, out_token);
}

Status expand_filtered_probs_dense_host(
    const FilteredDistribution& dist,
    uint32_t vocab_size,
    std::vector<double>& dense_probs) {
    if (!dist.valid || vocab_size == 0u || dist.active_ids.empty() ||
        dist.active_ids.size() != dist.active_probs.size()) {
        return Status::invalid_argument("invalid filtered distribution or vocab", __FILE__, __LINE__);
    }
    dense_probs.assign(vocab_size, 0.0);
    for (std::size_t i = 0u; i < dist.active_ids.size(); ++i) {
        const int32_t id = dist.active_ids[i];
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) {
            return Status::out_of_range("filtered token id out of range", __FILE__, __LINE__);
        }
        dense_probs[static_cast<uint32_t>(id)] = dist.active_probs[i];
    }
    return Status::make_ok();
}

Status verify_gumbel_coupled_chain_host(
    const int32_t* drafts,
    uint32_t num_drafts,
    const float* target_logits_rows,
    uint32_t target_row_stride,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& target_sampling,
    uint64_t base_sample_index,
    bool bonus_token_enabled,
    SpecVerifyResult& out) {
    if (target_logits_rows == nullptr || vocab_size == 0u || target_row_stride < vocab_size) {
        return Status::invalid_argument("invalid target logits for gumbel verify", __FILE__, __LINE__);
    }
    if ((bonus_token_enabled && num_drafts == std::numeric_limits<uint32_t>::max()) ||
        (num_drafts > 0u && drafts == nullptr)) {
        return Status::invalid_argument("invalid drafts in gumbel verify", __FILE__, __LINE__);
    }
    const uint32_t total_rows = num_drafts + (bonus_token_enabled ? 1u : 0u);
    std::vector<int32_t> target_tokens(total_rows, -1);
    for (uint32_t step = 0u; step < total_rows; ++step) {
        const float* row = target_logits_rows + static_cast<std::size_t>(step) * target_row_stride;
        Status st = sample_gumbel_coupled_host(
            row, vocab_size, target_sampling,
            spec_step_sample_index(base_sample_index, step), target_tokens[step]);
        if (!st.ok()) return st;
    }
    if (num_drafts == 0u) {
        out = SpecVerifyResult{};
        out.num_drafts = 0u;
        out.first_reject_index = 0u;
        if (bonus_token_enabled) {
            out.bonus_token_valid = true;
            out.bonus_token = target_tokens[0];
            out.emitted_tokens.push_back(target_tokens[0]);
            out.num_emitted_tokens = 1u;
            out.num_committed_target_tokens = 1u;
        }
        return Status::make_ok();
    }
    out = SpecVerifyResult{};
    out.num_drafts = num_drafts;
    uint32_t accepted = 0u;
    while (accepted < num_drafts && drafts[accepted] == target_tokens[accepted]) {
        ++accepted;
    }
    out.num_accepted_drafts = accepted;
    if (accepted == num_drafts) {
        out.first_reject_index = 0xFFFFFFFFu;
        if (bonus_token_enabled) {
            out.bonus_token_valid = true;
            out.bonus_token = target_tokens[num_drafts];
        }
    } else {
        out.first_reject_index = accepted;
        out.correction_valid = true;
        out.correction_token = target_tokens[accepted];
    }
    out.emitted_tokens.reserve(static_cast<std::size_t>(accepted) + 1u);
    for (uint32_t i = 0u; i < accepted; ++i) {
        out.emitted_tokens.push_back(drafts[i]);
    }
    if (out.correction_valid) {
        out.emitted_tokens.push_back(out.correction_token);
    } else if (out.bonus_token_valid) {
        out.emitted_tokens.push_back(out.bonus_token);
    }
    out.num_emitted_tokens = static_cast<uint32_t>(out.emitted_tokens.size());
    out.num_committed_target_tokens = accepted + 1u;
    return Status::make_ok();
}

}
