#include <shelf/runtime/spec_sampling_coupling.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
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

bool token_in_bitset(const uint32_t* bitset, uint32_t words, uint32_t token) noexcept {
    if (bitset == nullptr) return false;
    const uint32_t word = token >> 5u;
    if (word >= words) return false;
    return (bitset[word] & (1u << (token & 31u))) != 0u;
}

bool token_in_span(std::span<const int32_t> tokens, int32_t token) noexcept {
    for (const int32_t t : tokens) {
        if (t == token) return true;
    }
    return false;
}

const LogitBiasEntry* find_logit_bias(std::span<const LogitBiasEntry> entries, uint32_t token) noexcept {
    if (entries.empty()) return nullptr;
    std::size_t lo = 0u;
    std::size_t hi = entries.size();
    while (lo < hi) {
        const std::size_t mid = lo + ((hi - lo) >> 1u);
        if (entries[mid].token_id < token) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    if (lo < entries.size() && entries[lo].token_id == token) {
        return &entries[lo];
    }
    return nullptr;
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

int32_t sample_dense_categorical_host(
    const double* probs,
    uint32_t vocab_size,
    double u) noexcept {
    double total = 0.0;
    int32_t last_positive = -1;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        if (probs[v] > 0.0) {
            total += probs[v];
            last_positive = static_cast<int32_t>(v);
        }
    }
    if (!(total > 0.0) || last_positive < 0) {
        return -1;
    }
    const double target = u * total;
    double acc = 0.0;
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        if (probs[v] <= 0.0) continue;
        acc += probs[v];
        if (acc >= target) {
            return static_cast<int32_t>(v);
        }
    }
    return last_positive;
}

}

SpecSamplingCouplingMode parse_spec_sampling_coupling_mode(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') {
        return SpecSamplingCouplingMode::Off;
    }
    const std::string_view sv(value);
    if (iequals(sv, "0") || iequals(sv, "off") || iequals(sv, "none") || iequals(sv, "false")) {
        return SpecSamplingCouplingMode::Off;
    }
    if (iequals(sv, "1") || iequals(sv, "gumbel") || iequals(sv, "gumbel_max") ||
        iequals(sv, "gumbel-max")) {
        return SpecSamplingCouplingMode::GumbelMax;
    }
    if (iequals(sv, "rejection") || iequals(sv, "exact") || iequals(sv, "residual")) {
        return SpecSamplingCouplingMode::RejectionResidual;
    }
    return SpecSamplingCouplingMode::Off;
}

bool parse_drafter_penalty_align(const char* value) noexcept {
    if (value == nullptr || value[0] == '\0') {
        return false;
    }
    const std::string_view sv(value);
    return iequals(sv, "1") || iequals(sv, "on") || iequals(sv, "true") || iequals(sv, "yes");
}

SpecCouplingPolicy resolve_spec_coupling_policy() noexcept {
    if (g_policy_override_active) {
        return g_policy_override;
    }
    SpecCouplingPolicy policy{};
    policy.coupling_mode =
        parse_spec_sampling_coupling_mode(std::getenv("SHELF_SPEC_SAMPLING_COUPLING"));
    policy.drafter_penalty_align =
        parse_drafter_penalty_align(std::getenv("SHELF_DRAFTER_PENALTY_ALIGN"));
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

void apply_drafter_logit_modifiers_host(
    float* logits,
    uint32_t vocab_size,
    const DrafterLogitModifiers& modifiers) noexcept {
    if (logits == nullptr || vocab_size == 0u) return;

    if (modifiers.token_bitmask != nullptr) {
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            if ((modifiers.token_bitmask[v >> 5u] & (1u << (v & 31u))) == 0u) {
                logits[v] = -std::numeric_limits<float>::infinity();
            }
        }
    }

    for (const LogitBiasEntry& e : modifiers.logit_bias) {
        if (e.token_id >= vocab_size) continue;
        if (e.bias <= kLogitBiasHardBanThreshold || (std::isinf(e.bias) && e.bias < 0.0f)) {
            logits[e.token_id] = -std::numeric_limits<float>::infinity();
        } else if (std::isfinite(logits[e.token_id])) {
            logits[e.token_id] += e.bias;
        }
    }

    if (modifiers.presence_penalty == 0.0f || !std::isfinite(modifiers.presence_penalty)) {
        return;
    }

    const float penalty = modifiers.presence_penalty;
    const uint32_t vocab_words = presence_bitset_words(vocab_size);
    if (modifiers.presence_bitset != nullptr && modifiers.presence_bitset_words >= vocab_words) {
        for (uint32_t w = 0u; w < vocab_words; ++w) {
            uint32_t bits = modifiers.presence_bitset[w];
            const uint32_t base = w << 5u;
            while (bits != 0u) {
                const uint32_t b = static_cast<uint32_t>(__builtin_ctz(bits));
                bits &= (bits - 1u);
                const uint32_t tok = base | b;
                if (tok < vocab_size && std::isfinite(logits[tok])) {
                    logits[tok] -= penalty;
                }
            }
        }
        for (std::size_t i = 0u; i < modifiers.in_flight_draft_tokens.size(); ++i) {
            const int32_t tok = modifiers.in_flight_draft_tokens[i];
            if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) continue;
            const uint32_t utok = static_cast<uint32_t>(tok);
            if (token_in_bitset(modifiers.presence_bitset, modifiers.presence_bitset_words, utok)) {
                continue;
            }
            bool dup = false;
            for (std::size_t j = 0u; j < i; ++j) {
                if (modifiers.in_flight_draft_tokens[j] == tok) {
                    dup = true;
                    break;
                }
            }
            if (!dup && std::isfinite(logits[utok])) {
                logits[utok] -= penalty;
            }
        }
        return;
    }

    std::vector<uint32_t> seen(vocab_words, 0u);
    auto mark_and_subtract = [&](int32_t tok) {
        if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) return;
        const uint32_t utok = static_cast<uint32_t>(tok);
        const uint32_t word = utok >> 5u;
        const uint32_t bit = 1u << (utok & 31u);
        if ((seen[word] & bit) != 0u) return;
        seen[word] |= bit;
        if (std::isfinite(logits[utok])) {
            logits[utok] -= penalty;
        }
    };
    for (const int32_t tok : modifiers.presence_tokens) mark_and_subtract(tok);
    for (const int32_t tok : modifiers.in_flight_draft_tokens) mark_and_subtract(tok);
}

void apply_drafter_candidate_modifiers_host(
    std::span<const int32_t> candidate_ids,
    std::span<float> candidate_logits,
    uint32_t vocab_size,
    const DrafterLogitModifiers& modifiers) noexcept {
    const std::size_t count = std::min(candidate_ids.size(), candidate_logits.size());
    if (count == 0u || vocab_size == 0u) return;

    const bool has_presence =
        modifiers.presence_penalty != 0.0f && std::isfinite(modifiers.presence_penalty);

    for (std::size_t i = 0u; i < count; ++i) {
        const int32_t id = candidate_ids[i];
        if (id < 0 || static_cast<uint32_t>(id) >= vocab_size) {
            candidate_logits[i] = -std::numeric_limits<float>::infinity();
            continue;
        }
        const uint32_t utok = static_cast<uint32_t>(id);
        if (modifiers.token_bitmask != nullptr &&
            (modifiers.token_bitmask[utok >> 5u] & (1u << (utok & 31u))) == 0u) {
            candidate_logits[i] = -std::numeric_limits<float>::infinity();
            continue;
        }
        if (const LogitBiasEntry* bias = find_logit_bias(modifiers.logit_bias, utok)) {
            if (bias->bias <= kLogitBiasHardBanThreshold ||
                (std::isinf(bias->bias) && bias->bias < 0.0f)) {
                candidate_logits[i] = -std::numeric_limits<float>::infinity();
                continue;
            }
            if (std::isfinite(candidate_logits[i])) {
                candidate_logits[i] += bias->bias;
            }
        }
        if (has_presence && std::isfinite(candidate_logits[i])) {
            const bool present =
                (modifiers.presence_bitset != nullptr
                     ? token_in_bitset(modifiers.presence_bitset, modifiers.presence_bitset_words,
                                       utok)
                     : token_in_span(modifiers.presence_tokens, id)) ||
                token_in_span(modifiers.in_flight_draft_tokens, id);
            if (present) {
                candidate_logits[i] -= modifiers.presence_penalty;
            }
        }
    }
}

void filter_ngram_proposal_for_penalties(
    OnlineNgramProposal& proposal,
    const SpecCouplingPolicy& policy,
    const scheduling::SamplingConfig& sampling,
    std::span<const int32_t> presence_tokens,
    std::span<const LogitBiasEntry> logit_bias,
    const uint32_t* token_bitmask,
    uint32_t vocab_size,
    bool has_neural_fallback) noexcept {
    if (!policy.drafter_penalty_align || !proposal.hit || proposal.count == 0u) {
        return;
    }

    const bool check_presence =
        sampling.temperature > 0.0f &&
        std::isfinite(sampling.presence_penalty) &&
        sampling.presence_penalty >= policy.ngram_presence_suppress_threshold &&
        proposal.match_len < 12u;

    uint32_t kept = 0u;
    for (uint32_t j = 0u; j < proposal.count && j < OnlineNgramProposal::kMaxDraftTokens; ++j) {
        const int32_t tok = proposal.tokens[j];
        if (tok < 0 || (vocab_size != 0u && static_cast<uint32_t>(tok) >= vocab_size)) {
            break;
        }
        const uint32_t utok = static_cast<uint32_t>(tok);
        if (token_bitmask != nullptr &&
            (token_bitmask[utok >> 5u] & (1u << (utok & 31u))) == 0u) {
            break;
        }
        if (const LogitBiasEntry* bias = find_logit_bias(logit_bias, utok)) {
            if (bias->bias <= kLogitBiasHardBanThreshold ||
                (std::isinf(bias->bias) && bias->bias < 0.0f) ||
                bias->bias <= policy.ngram_logit_bias_suppress_threshold) {
                break;
            }
        }
        if (check_presence) {
            bool present = token_in_span(presence_tokens, tok);
            if (!present) {
                for (uint32_t prev = 0u; prev < j; ++prev) {
                    if (proposal.tokens[prev] == tok) {
                        present = true;
                        break;
                    }
                }
            }
            if (present && (has_neural_fallback || j > 0u)) {
                break;
            }
        }
        ++kept;
    }

    proposal.count = kept;
    proposal.valid_drafts = std::min(proposal.valid_drafts, kept);
    if (kept == 0u) {
        proposal.hit = false;
    }
}

Status build_filtered_distribution_host(
    const float* logits,
    uint32_t vocab_size,
    const scheduling::SamplingConfig& sampling,
    FilteredDistribution& out) {
    if (logits == nullptr || vocab_size == 0u) {
        return Status::invalid_argument("invalid logits buffer", __FILE__, __LINE__);
    }
    std::vector<ScoredToken> items;
    items.reserve(vocab_size);
    for (uint32_t v = 0u; v < vocab_size; ++v) {
        const float val = logits[v];
        if (std::isnan(val)) {
            return Status::invalid_argument("NaN logit encountered", __FILE__, __LINE__);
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
    if (candidate_ids.size() != candidate_logits.size() || candidate_ids.empty()) {
        return Status::invalid_argument("invalid candidate list", __FILE__, __LINE__);
    }
    std::vector<ScoredToken> items;
    items.reserve(candidate_ids.size());
    for (std::size_t i = 0u; i < candidate_ids.size(); ++i) {
        const int32_t id = candidate_ids[i];
        const float val = candidate_logits[i];
        if (std::isnan(val)) {
            return Status::invalid_argument("NaN candidate logit encountered", __FILE__, __LINE__);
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
    if (!dist.valid || vocab_size == 0u) {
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
    if (num_drafts > 0u && drafts == nullptr) {
        return Status::invalid_argument("null drafts in gumbel verify", __FILE__, __LINE__);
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

Status verify_rejection_residual_probs_host(
    const int32_t* drafts,
    uint32_t num_drafts,
    const double* draft_probs_rows,
    const double* target_probs_rows,
    uint32_t vocab_size,
    uint64_t seed,
    uint64_t base_sample_index,
    bool bonus_token_enabled,
    SpecVerifyResult& out) {
    if (target_probs_rows == nullptr || vocab_size == 0u) {
        return Status::invalid_argument("invalid target_probs in rejection verify", __FILE__, __LINE__);
    }
    if (num_drafts > 0u && (drafts == nullptr || draft_probs_rows == nullptr)) {
        return Status::invalid_argument("null drafts or draft_probs in rejection verify", __FILE__, __LINE__);
    }

    out = SpecVerifyResult{};
    out.num_drafts = num_drafts;

    if (num_drafts == 0u) {
        out.first_reject_index = 0u;
        if (bonus_token_enabled) {
            const double u_bonus = spec_coupling_uniform_f64(
                seed, spec_step_sample_index(base_sample_index, 0u), 0u, 0u);
            const int32_t tok = sample_dense_categorical_host(target_probs_rows, vocab_size, u_bonus);
            if (tok < 0) {
                return Status::invalid_state("failed to sample bonus token", __FILE__, __LINE__);
            }
            out.bonus_token_valid = true;
            out.bonus_token = tok;
            out.emitted_tokens.push_back(tok);
            out.num_emitted_tokens = 1u;
            out.num_committed_target_tokens = 1u;
        }
        return Status::make_ok();
    }

    std::vector<double> residual;
    uint32_t accepted = 0u;
    for (uint32_t step = 0u; step < num_drafts; ++step) {
        const int32_t draft_tok = drafts[step];
        const double* p_row = target_probs_rows + static_cast<std::size_t>(step) * vocab_size;
        const double* q_row = draft_probs_rows + static_cast<std::size_t>(step) * vocab_size;
        const uint64_t sidx = spec_step_sample_index(base_sample_index, step);

        bool accept = false;
        if (draft_tok >= 0 && static_cast<uint32_t>(draft_tok) < vocab_size) {
            const double p_x = p_row[static_cast<uint32_t>(draft_tok)];
            const double q_x = q_row[static_cast<uint32_t>(draft_tok)];
            if (std::isnan(p_x) || std::isnan(q_x)) {
                return Status::invalid_argument("NaN probability in rejection verify", __FILE__, __LINE__);
            }
            if (q_x > 0.0 && p_x > 0.0) {
                const double u_acc = spec_coupling_uniform_f64(seed, sidx, 1u, 0u);
                accept = (u_acc * q_x <= p_x);
            }
        }

        if (accept) {
            out.emitted_tokens.push_back(draft_tok);
            ++accepted;
            continue;
        }

        residual.resize(vocab_size);
        double residual_sum = 0.0;
        for (uint32_t v = 0u; v < vocab_size; ++v) {
            const double diff = p_row[v] - q_row[v];
            const double r = diff > 0.0 ? diff : 0.0;
            residual[v] = r;
            residual_sum += r;
        }
        const double u_res = spec_coupling_uniform_f64(seed, sidx, 2u, 0u);
        int32_t correction = -1;
        if (residual_sum > 0.0) {
            correction = sample_dense_categorical_host(residual.data(), vocab_size, u_res);
        } else {
            correction = sample_dense_categorical_host(p_row, vocab_size, u_res);
        }
        if (correction < 0) {
            return Status::invalid_state("failed to sample residual correction token", __FILE__, __LINE__);
        }
        out.num_accepted_drafts = accepted;
        out.first_reject_index = step;
        out.correction_valid = true;
        out.correction_token = correction;
        out.emitted_tokens.push_back(correction);
        out.num_emitted_tokens = static_cast<uint32_t>(out.emitted_tokens.size());
        out.num_committed_target_tokens = accepted + 1u;
        return Status::make_ok();
    }

    out.num_accepted_drafts = accepted;
    out.first_reject_index = 0xFFFFFFFFu;
    if (bonus_token_enabled) {
        const double* bonus_row = target_probs_rows + static_cast<std::size_t>(num_drafts) * vocab_size;
        const double u_bonus = spec_coupling_uniform_f64(
            seed, spec_step_sample_index(base_sample_index, num_drafts), 0u, 0u);
        const int32_t bonus = sample_dense_categorical_host(bonus_row, vocab_size, u_bonus);
        if (bonus < 0) {
            return Status::invalid_state("failed to sample bonus token", __FILE__, __LINE__);
        }
        out.bonus_token_valid = true;
        out.bonus_token = bonus;
        out.emitted_tokens.push_back(bonus);
    }
    out.num_emitted_tokens = static_cast<uint32_t>(out.emitted_tokens.size());
    out.num_committed_target_tokens = accepted + 1u;
    return Status::make_ok();
}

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
    SpecVerifyResult& out) {
    if (target_logits_rows == nullptr || vocab_size == 0u || target_row_stride < vocab_size) {
        return Status::invalid_argument("invalid target logits in rejection verify", __FILE__, __LINE__);
    }
    if (num_drafts > 0u &&
        (drafts == nullptr || draft_logits_rows == nullptr || draft_row_stride < vocab_size)) {
        return Status::invalid_argument("invalid draft logits in rejection verify", __FILE__, __LINE__);
    }
    const uint32_t target_rows = num_drafts + (bonus_token_enabled ? 1u : 0u);
    std::vector<double> target_probs(static_cast<std::size_t>(target_rows) * vocab_size, 0.0);
    std::vector<double> draft_probs(static_cast<std::size_t>(num_drafts) * vocab_size, 0.0);

    FilteredDistribution dist;
    std::vector<double> row_dense;
    for (uint32_t r = 0u; r < target_rows; ++r) {
        Status st = build_filtered_distribution_host(
            target_logits_rows + static_cast<std::size_t>(r) * target_row_stride,
            vocab_size, target_sampling, dist);
        if (!st.ok()) return st;
        st = expand_filtered_probs_dense_host(dist, vocab_size, row_dense);
        if (!st.ok()) return st;
        std::copy(row_dense.begin(), row_dense.end(),
                  target_probs.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * vocab_size));
    }
    for (uint32_t r = 0u; r < num_drafts; ++r) {
        Status st = build_filtered_distribution_host(
            draft_logits_rows + static_cast<std::size_t>(r) * draft_row_stride,
            vocab_size, draft_sampling, dist);
        if (!st.ok()) return st;
        st = expand_filtered_probs_dense_host(dist, vocab_size, row_dense);
        if (!st.ok()) return st;
        std::copy(row_dense.begin(), row_dense.end(),
                  draft_probs.begin() + static_cast<std::ptrdiff_t>(static_cast<std::size_t>(r) * vocab_size));
    }
    return verify_rejection_residual_probs_host(
        drafts, num_drafts,
        num_drafts > 0u ? draft_probs.data() : nullptr,
        target_probs.data(), vocab_size, target_sampling.seed,
        base_sample_index, bonus_token_enabled, out);
}

}
