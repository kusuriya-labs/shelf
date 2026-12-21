#pragma once

#include <shelf/components/gpu_mcu/sampling/in_wgp_dry.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_json_dfa.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_presence_penalty.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_abi.h>

#include <climits>
#include <cmath>
#include <cstdint>
#if !defined(SHELF_GPU_MCU_HSACO)
#include <algorithm>
#include <vector>
#endif

namespace shelf::runtime::gpu_mcu::sampling {

inline constexpr uint32_t kInWgpMaxSamplingAttempts = 32u;
inline constexpr uint32_t kInWgpStochasticMaxTopK = 128u;
inline constexpr uint32_t kInWgpGumbelCouplingMaxTopK = 64u;
inline constexpr uint32_t kInWgpTopKCandCap = 512u;
inline constexpr uint64_t kInWgpMaxSingleWgpScanOps = 33554432ull;
inline constexpr uint32_t kInWgpMaxRingScanWindowForFullVocab = 64u;

SHELF_IN_WGP_INLINE bool in_wgp_gumbel_coupling_eligible(
    float temperature,
    uint32_t top_k,
    bool dfa_enabled,
    bool dry_enabled,
    bool check_sampling,
    bool coupling_off) noexcept {
    if (coupling_off || dfa_enabled || dry_enabled || check_sampling) return false;
    if (!in_wgp_is_finite_f32(temperature) || !(temperature > 0.0f)) return false;
    return top_k >= 1u && top_k <= kInWgpGumbelCouplingMaxTopK;
}

SHELF_IN_WGP_INLINE uint64_t in_wgp_splitmix64(uint64_t x) noexcept {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30u)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27u)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31u);
}

SHELF_IN_WGP_INLINE uint64_t in_wgp_rng_attempt_base(
    uint64_t seed,
    uint64_t sample_index,
    uint64_t attempt) noexcept {
    uint64_t h = in_wgp_splitmix64(seed + 0x243F6A8885A308D3ull);
    h = in_wgp_splitmix64(h ^ (sample_index * 0x9E3779B97F4A7C15ull));
    h = in_wgp_splitmix64(h ^ (attempt * 0xC2B2AE3D27D4EB4Full));
    return h;
}

SHELF_IN_WGP_INLINE uint64_t in_wgp_rng_bits_from_base(
    uint64_t attempt_base,
    uint64_t token_id) noexcept {
    return in_wgp_splitmix64(attempt_base ^ (token_id + 0x165667B19E3779F9ull));
}

SHELF_IN_WGP_INLINE float in_wgp_uniform_from_base(
    uint64_t attempt_base,
    uint64_t token_id) noexcept {
    const uint32_t bits =
        static_cast<uint32_t>(in_wgp_rng_bits_from_base(attempt_base, token_id));
    const float u = (static_cast<float>(bits) + 0.5f) * 0x1p-32f;
#if defined(__HIP_DEVICE_COMPILE__)
    return ::fminf(u, 0x1.fffffep-1f);
#else
    return u < 0x1.fffffep-1f ? u : 0x1.fffffep-1f;
#endif
}

SHELF_IN_WGP_INLINE uint64_t in_wgp_rng_bits(
    uint64_t seed,
    uint64_t sample_index,
    uint64_t attempt,
    uint64_t token_id) noexcept {
    return in_wgp_rng_bits_from_base(
        in_wgp_rng_attempt_base(seed, sample_index, attempt), token_id);
}

SHELF_IN_WGP_INLINE float in_wgp_uniform(
    uint64_t seed,
    uint64_t sample_index,
    uint64_t attempt,
    uint64_t token_id) noexcept {
    return in_wgp_uniform_from_base(
        in_wgp_rng_attempt_base(seed, sample_index, attempt), token_id);
}

SHELF_IN_WGP_INLINE float in_wgp_gumbel(float u) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return -::logf(-::logf(u));
#else
    return -std::log(-std::log(u));
#endif
}

SHELF_IN_WGP_INLINE float in_wgp_expf(float x) noexcept {
#if defined(__HIP_DEVICE_COMPILE__)
    return ::expf(x);
#else
    return std::exp(x);
#endif
}

SHELF_IN_WGP_INLINE void in_wgp_history_ring_push(
    int32_t* ring,
    uint32_t ring_len,
    uint64_t& total_steps,
    int32_t token_id) noexcept {
    if (ring == nullptr || ring_len == 0u) return;
    const uint32_t idx = static_cast<uint32_t>(total_steps % static_cast<uint64_t>(ring_len));
    ring[idx] = token_id;
    ++total_steps;
}

SHELF_IN_WGP_INLINE bool in_wgp_sampling_work_within_budget(
    const InWgpSamplingState& s) noexcept {
    const bool has_presence =
        s.presence.presence_penalty != 0.0f ||
        s.presence.frequency_penalty != 0.0f ||
        s.presence.repetition_penalty != 1.0f;
    const bool o1_bitset_only =
        !has_presence ||
        (s.presence.frequency_penalty == 0.0f &&
         s.presence.penalty_last_n == 0u &&
         s.presence_bitset != nullptr);
    if (o1_bitset_only) {
        return true;
    }
    const bool full_vocab_stoch =
        s.stochastic.temperature > 0.0f &&
        (s.stochastic.top_k == 0u || s.stochastic.top_k > kInWgpStochasticMaxTopK);
    const uint32_t ring_cap =
        s.history_ring_len != 0u ? s.history_ring_len : s.layout.history_ring_len;
    const uint32_t worst_window =
        (s.presence.penalty_last_n > 0u &&
         (ring_cap == 0u || s.presence.penalty_last_n < ring_cap))
            ? s.presence.penalty_last_n
            : ring_cap;
    if (worst_window == 0u) {
        return true;
    }
    if (full_vocab_stoch && worst_window > kInWgpMaxRingScanWindowForFullVocab) {
        return false;
    }
    const uint64_t est_passes =
        s.stochastic.temperature == 0.0f
            ? 1ull
            : (full_vocab_stoch
                   ? (6ull + 2ull * static_cast<uint64_t>(kInWgpMaxSamplingAttempts))
                   : 8ull);
    const uint64_t vocab = s.vocab_size != 0u ? static_cast<uint64_t>(s.vocab_size) : 1ull;
    const uint64_t max_per_pass = kInWgpMaxSingleWgpScanOps / est_passes;
    if (vocab > max_per_pass) {
        return false;
    }
    return static_cast<uint64_t>(worst_window) <= (max_per_pass / vocab);
}

SHELF_IN_WGP_INLINE bool in_wgp_state_can_execute(
    const InWgpSamplingState& s,
    InWgpSamplingFallbackReason& out_reason) noexcept {
    out_reason = InWgpSamplingFallbackReason::None;
    if (s.unsupported_constraints != 0u || s.in_wgp_execution_allowed == 0u ||
        s.host_fallback_enabled == 0u) {
        out_reason = InWgpSamplingFallbackReason::UnsupportedConstraints;
        return false;
    }
    const bool include_dfa = (s.dfa.enabled != 0u);
    if (!s.layout.fits(include_dfa)) {
        out_reason = InWgpSamplingFallbackReason::LdsBudgetExceeded;
        return false;
    }
    if (!presence_config_valid(s.presence) || !in_wgp_stochastic_config_valid(s.stochastic)) {
        out_reason = InWgpSamplingFallbackReason::InvalidPenaltyConfig;
        return false;
    }
    if (!dry_config_valid(s.dry, s.layout.history_ring_len) ||
        (s.dry.enabled != 0u && s.layout.penalty_table_entries == 0u)) {
        out_reason = InWgpSamplingFallbackReason::DryConfigOverflow;
        return false;
    }
    if (s.dry.enabled != 0u && s.dry.multiplier > 0.0f &&
        (s.history_ring == nullptr || s.history_ring_len == 0u ||
         s.history_ring_len != s.layout.history_ring_len)) {
        out_reason = InWgpSamplingFallbackReason::DryConfigOverflow;
        return false;
    }
    if (s.history_total_steps > 0u &&
        (s.presence.frequency_penalty != 0.0f || s.presence.repetition_penalty != 1.0f ||
         s.presence.presence_penalty != 0.0f)) {
        const bool full_bits = s.presence_bitset != nullptr &&
            s.presence_bitset_words >= (s.vocab_size + 31u) / 32u;
        const bool needs_ring = s.presence.frequency_penalty != 0.0f ||
            s.presence.penalty_last_n != 0u || !full_bits;
        if ((s.presence_bitset != nullptr && !full_bits) ||
            (needs_ring && (s.history_ring == nullptr || s.history_ring_len == 0u ||
             s.history_ring_len != s.layout.history_ring_len ||
             (s.history_total_steps > s.history_ring_len &&
              (s.presence.penalty_last_n == 0u || s.presence.penalty_last_n > s.history_ring_len))))) {
            out_reason = InWgpSamplingFallbackReason::InvalidPenaltyConfig;
            return false;
        }
    }
    if (!in_wgp_sampling_work_within_budget(s)) {
        out_reason = InWgpSamplingFallbackReason::SamplingBudgetExceeded;
        return false;
    }
    if (s.dfa.enabled != 0u) {
        if (s.dfa.actual_table_bytes > s.dfa.max_table_bytes) {
            out_reason = InWgpSamplingFallbackReason::DfaTableOverflow;
            return false;
        }
        if (s.dfa.num_states == 0u || s.dfa.num_token_classes == 0u ||
            s.dfa.transitions == nullptr || s.dfa.token_to_class == nullptr ||
            s.dfa.vocab_size != s.vocab_size || s.dfa.start_state >= s.dfa.num_states ||
            s.dfa.transition_count != static_cast<uint64_t>(s.dfa.num_states) * s.dfa.num_token_classes ||
            s.dfa.transition_count > s.dfa.actual_table_bytes / 4u ||
            s.layout.dfa_table_bytes != s.dfa.actual_table_bytes) {
            out_reason = InWgpSamplingFallbackReason::DfaStateOutOfBounds;
            return false;
        }
        if (s.dfa_current_state >= s.dfa.num_states) {
            out_reason = InWgpSamplingFallbackReason::DfaStateOutOfBounds;
            return false;
        }
    }
    return true;
}

SHELF_IN_WGP_INLINE float in_wgp_score_candidate(
    int32_t token_id,
    float raw_logit,
    const InWgpSamplingState& s,
    uint32_t dfa_state,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    const InWgpDryEntry* dry_entries,
    uint32_t dry_count,
    uint32_t& out_next_dfa_state,
    bool& out_presence_hit,
    bool& out_dry_hit) noexcept {
    out_next_dfa_state = dfa_state;
    out_presence_hit = false;
    out_dry_hit = false;
    if (token_id < 0 || !in_wgp_is_finite_f32(raw_logit)) {
        return -INFINITY;
    }
    if (s.dfa.enabled != 0u) {
        const uint32_t nxt = dfa_token_next_state(s.dfa, dfa_state, token_id);
        if (!dfa_can_finish(s, nxt, spec_count)) {
            return -INFINITY;
        }
        out_next_dfa_state = nxt;
    }
    float score = raw_logit;
    const bool has_presence =
        s.presence.presence_penalty != 0.0f ||
        s.presence.frequency_penalty != 0.0f ||
        s.presence.repetition_penalty != 1.0f;
    if (has_presence) {
        const bool need_count = (s.presence.frequency_penalty != 0.0f);
        bool present = false;
        uint32_t count = 0u;
        lookup_token_history_stats(
            token_id, s.history_ring, s.history_ring_len, s.history_total_steps,
            s.presence_bitset, s.presence_bitset_words,
            spec_tokens, spec_count, s.presence.penalty_last_n,
            need_count, present, count);
        if (present) {
            out_presence_hit = true;
            score = apply_presence_freq_rep_penalties(score, s.presence, present, count);
        }
    }
    if (s.dry.enabled != 0u && s.dry.multiplier > 0.0f && dry_count > 0u) {
        const float dry_pen = dry_lookup_penalty(token_id, dry_entries, dry_count, s.dry);
        if (dry_pen > 0.0f) {
            out_dry_hit = true;
            score = apply_finite_penalty(score, dry_pen);
        }
    }
    return score;
}

#if !defined(SHELF_GPU_MCU_HSACO)

inline InWgpSamplingStepResult in_wgp_sample_candidates_cpu(
    const InWgpSamplingState& s,
    uint32_t dfa_state,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    const float* cand_logits,
    const int32_t* cand_ids,
    uint32_t cand_count) noexcept {
    InWgpSamplingStepResult res{};
    res.next_dfa_state = dfa_state;

    InWgpSamplingFallbackReason reason = InWgpSamplingFallbackReason::None;
    if (!in_wgp_state_can_execute(s, reason)) {
        res.fallback_to_host = 1u;
        res.fallback_reason = static_cast<uint32_t>(reason);
        return res;
    }
    if (s.dfa.enabled != 0u && dfa_state >= s.dfa.num_states) {
        res.fallback_to_host = 1u;
        res.fallback_reason = static_cast<uint32_t>(InWgpSamplingFallbackReason::DfaStateOutOfBounds);
        return res;
    }

    if (cand_logits == nullptr || cand_ids != nullptr || cand_count != s.vocab_size ||
        cand_count == 0u || (spec_count != 0u && spec_tokens == nullptr)) {
        res.fallback_to_host = 1u;
        res.fallback_reason = static_cast<uint32_t>(InWgpSamplingFallbackReason::IncompleteVocabulary);
        return res;
    }
    InWgpDryEntry dry_entries[kInWgpLdsDryTableCap]{};
    uint32_t dry_count = 0u;
    if (s.dry.enabled != 0u && s.dry.multiplier > 0.0f) {
        if (s.dry.allowed_length < 2u) {
            res.fallback_to_host = 1u;
            res.fallback_reason = static_cast<uint32_t>(InWgpSamplingFallbackReason::DryConfigOverflow);
            return res;
        }
        if (!dry_build_penalty_table_host(
                s.history_ring, s.history_ring_len, s.history_total_steps,
                spec_tokens, spec_count, s.dry, dry_entries, kInWgpLdsDryTableCap, dry_count)) {
            res.fallback_to_host = 1u;
            res.fallback_reason = static_cast<uint32_t>(InWgpSamplingFallbackReason::DryTableOverflow);
            return res;
        }
    }

    if (s.stochastic.temperature > 0.0f) {
        const float temp = s.stochastic.temperature;
        const float top_p = s.stochastic.top_p;
        const float min_p = s.stochastic.min_p;
        const uint32_t top_k = s.stochastic.top_k;
        const uint64_t seed = s.stochastic.seed;
        const uint64_t sample_index = s.stochastic.sample_index;

        std::vector<float> scores(cand_count, -INFINITY);
        std::vector<uint32_t> next_states(cand_count, dfa_state);
        std::vector<uint8_t> flags_arr(cand_count, 0u);
        float lmax = -INFINITY;
        uint32_t finite_count = 0u;
        for (uint32_t i = 0u; i < cand_count; ++i) {
            const int32_t tid = static_cast<int32_t>(i);
            uint32_t nxt = dfa_state;
            bool phit = false;
            bool dhit = false;
            const float sc = in_wgp_score_candidate(
                tid, cand_logits[i], s, dfa_state, spec_tokens, spec_count,
                dry_entries, dry_count, nxt, phit, dhit);
            if (in_wgp_is_finite_f32(sc)) {
                scores[i] = sc;
                next_states[i] = nxt;
                flags_arr[i] = static_cast<uint8_t>((phit ? 1u : 0u) | (dhit ? 2u : 0u));
                if (sc > lmax) lmax = sc;
                ++finite_count;
            }
        }
        if (finite_count == 0u || !in_wgp_is_finite_f32(lmax)) {
            res.fallback_to_host = 1u;
            res.fallback_reason = static_cast<uint32_t>(
                s.dfa.enabled != 0u ? InWgpSamplingFallbackReason::DfaDeadEnd
                                    : InWgpSamplingFallbackReason::NoFiniteCandidate);
            return res;
        }

        int32_t chosen = -1;
        bool budget_exhausted = false;
        if (top_k > 0u && top_k <= kInWgpStochasticMaxTopK) {
            struct CandPair {
                float val;
                int32_t id;
            };
            std::vector<CandPair> finite_list;
            finite_list.reserve(finite_count);
            for (uint32_t i = 0u; i < cand_count; ++i) {
                if (in_wgp_is_finite_f32(scores[i])) {
                    finite_list.push_back(CandPair{scores[i], static_cast<int32_t>(i)});
                }
            }
            const uint32_t eff_k = top_k < finite_count ? top_k : finite_count;
            auto cmp = [](const CandPair& a, const CandPair& b) {
                return a.val > b.val || (a.val == b.val && a.id < b.id);
            };
            std::partial_sort(finite_list.begin(), finite_list.begin() + eff_k,
                              finite_list.end(), cmp);
            double z = 0.0;
            if (top_p < 1.0f) {
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    z += static_cast<double>(in_wgp_expf((finite_list[i].val - lmax) / temp));
                }
                if (!std::isfinite(z) || !(z > 0.0)) {
                    res.fallback_to_host = 1u;
                    res.fallback_reason = static_cast<uint32_t>(
                        InWgpSamplingFallbackReason::NoFiniteCandidate);
                    return res;
                }
            }
            const bool top_p_active = top_p < 1.0f;
            const bool min_p_active = min_p > 0.0f;
            const double top_p_mass = top_p_active ? static_cast<double>(top_p) * z : 0.0;
            double prefix = 0.0;
            float best_g = -INFINITY;
            int32_t best_tok = INT32_MAX;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                const float w = in_wgp_expf((finite_list[i].val - lmax) / temp);
                const bool take =
                    (!top_p_active || prefix < top_p_mass) &&
                    (!min_p_active || w >= min_p);
                prefix += static_cast<double>(w);
                if (!take) continue;
                const int32_t tok = finite_list[i].id;
                const float u = in_wgp_uniform(seed, sample_index, 0u, static_cast<uint64_t>(tok));
                const float g = (finite_list[i].val - lmax) / temp + in_wgp_gumbel(u);
                if (in_wgp_is_finite_f32(g) &&
                    (best_tok == INT32_MAX || g > best_g || (g == best_g && tok < best_tok))) {
                    best_g = g;
                    best_tok = tok;
                }
            }
            if (best_tok != INT32_MAX) chosen = best_tok;
        } else {
            double z = 0.0;
            if (top_p < 1.0f) {
                const bool truncated = top_k > 0u && top_k < finite_count;
                float cutoff = -INFINITY;
                if (truncated) {
                    std::vector<float> tmp = scores;
                    std::nth_element(tmp.begin(), tmp.begin() + (top_k - 1u), tmp.end(),
                                     [](float a, float b) { return a > b; });
                    cutoff = tmp[top_k - 1u];
                }
                uint32_t above = 0u;
                for (uint32_t i = 0u; i < cand_count; ++i) {
                    const float val = scores[i];
                    if (!in_wgp_is_finite_f32(val)) continue;
                    if (!truncated || val > cutoff) {
                        z += static_cast<double>(in_wgp_expf((val - lmax) / temp));
                        ++above;
                    }
                }
                if (truncated && in_wgp_is_finite_f32(cutoff) && top_k > above) {
                    z += static_cast<double>(top_k - above) *
                         static_cast<double>(in_wgp_expf((cutoff - lmax) / temp));
                }
                if (!std::isfinite(z) || !(z > 0.0)) {
                    res.fallback_to_host = 1u;
                    res.fallback_reason = static_cast<uint32_t>(
                        InWgpSamplingFallbackReason::NoFiniteCandidate);
                    return res;
                }
            }
            const double top_p_mass = static_cast<double>(top_p) * z;
            for (uint32_t attempt = 0u; attempt < kInWgpMaxSamplingAttempts; ++attempt) {
                const uint64_t att_base = in_wgp_rng_attempt_base(seed, sample_index, attempt);
                float best_g = -INFINITY;
                int32_t cand = INT32_MAX;
                for (uint32_t i = 0u; i < cand_count; ++i) {
                    const float val = scores[i];
                    if (!in_wgp_is_finite_f32(val)) continue;
                    const float u = in_wgp_uniform_from_base(att_base, i);
                    const float g = (val - lmax) / temp + in_wgp_gumbel(u);
                    if (in_wgp_is_finite_f32(g) &&
                        (cand == INT32_MAX || g > best_g ||
                         (g == best_g && static_cast<int32_t>(i) < cand))) {
                        best_g = g;
                        cand = static_cast<int32_t>(i);
                    }
                }
                if (cand == INT32_MAX) continue;
                if (top_k == 0u && top_p >= 1.0f && min_p <= 0.0f) {
                    chosen = cand;
                    break;
                }
                const float cand_logit = scores[static_cast<uint32_t>(cand)];
                const float cand_w = in_wgp_expf((cand_logit - lmax) / temp);
                if (min_p > 0.0f && cand_w < min_p) continue;
                if (top_k > 0u || top_p < 1.0f) {
                    uint32_t better_count = 0u;
                    double better_mass = 0.0;
                    for (uint32_t i = 0u; i < cand_count; ++i) {
                        const float val = scores[i];
                        if (!in_wgp_is_finite_f32(val)) continue;
                        if (val > cand_logit ||
                            (val == cand_logit && static_cast<int32_t>(i) < cand)) {
                            ++better_count;
                            better_mass += static_cast<double>(in_wgp_expf((val - lmax) / temp));
                        }
                    }
                    const bool top_k_ok = (top_k == 0u) || (better_count < top_k);
                    const bool top_p_ok = (top_p >= 1.0f) || (better_mass < top_p_mass);
                    if (!top_k_ok || !top_p_ok) continue;
                }
                chosen = cand;
                break;
            }
            if (chosen < 0) {
                budget_exhausted = true;
            }
        }

        if (chosen < 0) {
            res.fallback_to_host = 1u;
            res.fallback_reason = static_cast<uint32_t>(
                budget_exhausted ? InWgpSamplingFallbackReason::SamplingBudgetExceeded
                                 : InWgpSamplingFallbackReason::NoFiniteCandidate);
            return res;
        }
        const uint32_t uchosen = static_cast<uint32_t>(chosen);
        res.token_id = chosen;
        res.best_logit = scores[uchosen];
        res.next_dfa_state = next_states[uchosen];
        res.fallback_to_host = 0u;
        res.fallback_reason = 0u;
        res.presence_applied = (flags_arr[uchosen] & 1u) != 0u ? 1u : 0u;
        res.dry_applied = (flags_arr[uchosen] & 2u) != 0u ? 1u : 0u;
        return res;
    }

    float best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    uint32_t best_nxt = dfa_state;
    bool best_pres = false;
    bool best_dry = false;
    bool found_any = false;

    for (uint32_t i = 0u; i < cand_count; ++i) {
        const int32_t tid = static_cast<int32_t>(i);
        const float raw = cand_logits[i];
        uint32_t nxt = dfa_state;
        bool phit = false;
        bool dhit = false;
        const float sc = in_wgp_score_candidate(
            tid, raw, s, dfa_state, spec_tokens, spec_count,
            dry_entries, dry_count, nxt, phit, dhit);
        if (!in_wgp_is_finite_f32(sc)) continue;
        if (!found_any || sc > best_v || (sc == best_v && tid < best_id)) {
            found_any = true;
            best_v = sc;
            best_id = tid;
            best_nxt = nxt;
            best_pres = phit;
            best_dry = dhit;
        }
    }

    if (!found_any || best_id == INT32_MAX) {
        res.fallback_to_host = 1u;
        res.fallback_reason = static_cast<uint32_t>(
            s.dfa.enabled != 0u ? InWgpSamplingFallbackReason::DfaDeadEnd
                                : InWgpSamplingFallbackReason::NoFiniteCandidate);
        return res;
    }
    res.token_id = best_id;
    res.best_logit = best_v;
    res.next_dfa_state = best_nxt;
    res.fallback_to_host = 0u;
    res.fallback_reason = 0u;
    res.presence_applied = best_pres ? 1u : 0u;
    res.dry_applied = best_dry ? 1u : 0u;
    return res;
}

inline int32_t in_wgp_sample_screened_topk_gumbel_cpu(
    const float* row_logits,
    uint32_t vocab_size,
    const int32_t* block_ids,
    uint32_t num_blocks,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t sample_index,
    float presence_penalty,
    const uint32_t* presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    float* out_margin = nullptr) noexcept {
    if (out_margin != nullptr) *out_margin = INFINITY;
    if (row_logits == nullptr || vocab_size == 0u ||
        !in_wgp_is_finite_f32(temperature) || !(temperature > 0.0f) ||
        !in_wgp_is_finite_f32(top_p) || !(top_p > 0.0f) || top_p > 1.0f ||
        !in_wgp_is_finite_f32(min_p) || min_p < 0.0f || min_p > 1.0f ||
        top_k == 0u || top_k > kInWgpGumbelCouplingMaxTopK) {
        return -1;
    }
    const bool has_presence = in_wgp_is_finite_f32(presence_penalty) && presence_penalty != 0.0f;
    struct CandPair {
        float val;
        int32_t id;
    };
    std::vector<CandPair> cands;
    auto push_token = [&](uint32_t tok) -> bool {
        if (tok >= vocab_size) return true;
        const float raw = row_logits[tok];
        if (std::isnan(raw) || (std::isinf(raw) && raw > 0.0f)) return false;
        if (!std::isfinite(raw)) return true;
        float sc = raw;
        if (has_presence) {
            const uint32_t widx = tok >> 5u;
            bool present = (presence_bitset != nullptr && widx < presence_bitset_words) &&
                           ((presence_bitset[widx] & (1u << (tok & 31u))) != 0u);
            if (!present && spec_tokens != nullptr) {
                for (uint32_t k = 0u; k < spec_count; ++k) {
                    if (spec_tokens[k] == static_cast<int32_t>(tok)) {
                        present = true;
                        break;
                    }
                }
            }
            if (present) {
                sc -= presence_penalty;
                if (!std::isfinite(sc)) return false;
            }
        }
        cands.push_back(CandPair{sc, static_cast<int32_t>(tok)});
        return true;
    };
    if (block_ids != nullptr) {
        cands.reserve(static_cast<std::size_t>(num_blocks) * 128u);
        for (uint32_t b = 0u; b < num_blocks; ++b) {
            const int32_t blk = block_ids[b];
            if (blk < 0) continue;
            const uint32_t base = static_cast<uint32_t>(blk) * 128u;
            for (uint32_t j = 0u; j < 128u; ++j) {
                if (!push_token(base + j)) return -1;
            }
        }
    } else {
        cands.reserve(vocab_size);
        for (uint32_t tok = 0u; tok < vocab_size; ++tok) {
            if (!push_token(tok)) return -1;
        }
    }
    if (cands.empty()) return -1;
    const uint32_t eff_k = top_k < static_cast<uint32_t>(cands.size())
        ? top_k
        : static_cast<uint32_t>(cands.size());
    auto cmp = [](const CandPair& a, const CandPair& b) {
        return a.val > b.val || (a.val == b.val && a.id < b.id);
    };
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(eff_k),
                      cands.end(), cmp);
    const float lmax = cands[0].val;
    if (!std::isfinite(lmax)) return -1;
    if (out_margin != nullptr) {
        *out_margin = (top_k >= 2u && eff_k >= 2u && std::isfinite(cands[1].val))
            ? (cands[0].val - cands[1].val)
            : INFINITY;
    }
    double z = 0.0;
    const bool top_p_active = top_p < 1.0f;
    const bool min_p_active = min_p > 0.0f;
    if (top_p_active) {
        for (uint32_t i = 0u; i < eff_k; ++i) {
            z += static_cast<double>(in_wgp_expf((cands[i].val - lmax) / temperature));
        }
        if (!std::isfinite(z) || !(z > 0.0)) return -1;
    }
    const double top_p_mass = top_p_active ? static_cast<double>(top_p) * z : 0.0;
    const uint64_t att_base = in_wgp_rng_attempt_base(seed, sample_index, 0u);
    double prefix = 0.0;
    float best_g = -INFINITY;
    int32_t best_tok = INT32_MAX;
    for (uint32_t i = 0u; i < eff_k; ++i) {
        const float w = in_wgp_expf((cands[i].val - lmax) / temperature);
        const bool take =
            (!top_p_active || prefix < top_p_mass) &&
            (!min_p_active || w >= min_p);
        prefix += static_cast<double>(w);
        if (!take) continue;
        const int32_t tok = cands[i].id;
        const float u = in_wgp_uniform_from_base(att_base, static_cast<uint64_t>(tok));
        const float g = (cands[i].val - lmax) / temperature + in_wgp_gumbel(u);
        if (std::isfinite(g) &&
            (best_tok == INT32_MAX || g > best_g || (g == best_g && tok < best_tok))) {
            best_g = g;
            best_tok = tok;
        }
    }
    return best_tok == INT32_MAX ? -1 : best_tok;
}

#endif

#if defined(__HIPCC__)

inline constexpr uint32_t kInWgpDryHashCap = 512u;
inline constexpr uint32_t kInWgpDryHashMask = kInWgpDryHashCap - 1u;
inline constexpr uint32_t kInWgpDryHashMaxProbes = 32u;

__device__ __forceinline__ uint32_t in_wgp_dry_hash(int32_t tok) noexcept {
    return (static_cast<uint32_t>(tok) * 2654435761u) & kInWgpDryHashMask;
}

__device__ __forceinline__ float in_wgp_dry_hash_lookup_penalty(
    int32_t token_id,
    const int32_t* s_ht_tok,
    const uint32_t* s_ht_len,
    uint32_t has_dry,
    const InWgpDryConfig& cfg) noexcept {
    if (has_dry == 0u || token_id < 0) return 0.0f;
    uint32_t h = in_wgp_dry_hash(token_id);
    for (uint32_t p = 0u; p < kInWgpDryHashMaxProbes; ++p) {
        const uint32_t idx = (h + p) & kInWgpDryHashMask;
        const int32_t k = s_ht_tok[idx];
        if (k == -1) return 0.0f;
        if (k == token_id) {
            return dry_penalty_from_match_len(s_ht_len[idx], cfg);
        }
    }
    return 0.0f;
}

__device__ __forceinline__ bool in_wgp_build_dry_hash_wgp(
    const InWgpSamplingState& s,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    int32_t* s_ht_tok,
    uint32_t* s_ht_len,
    uint32_t* s_has_dry,
    uint32_t* s_overflow) noexcept {
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        *s_has_dry = 0u;
        *s_overflow = 0u;
    }
    if (s.dry.enabled == 0u || s.dry.multiplier <= 0.0f) {
        __syncthreads();
        return true;
    }
    if (!dry_config_valid(s.dry, s.layout.history_ring_len) ||
        s.dry.allowed_length < 2u || s.dry.max_match_len < s.dry.allowed_length ||
        s.history_ring == nullptr || s.history_ring_len == 0u) {
        __syncthreads();
        return false;
    }

    for (uint32_t i = tid; i < kInWgpDryHashCap; i += 256u) {
        s_ht_tok[i] = -1;
        s_ht_len[i] = 0u;
    }
    __syncthreads();

    const uint32_t ring_valid =
        s.history_total_steps < static_cast<uint64_t>(s.history_ring_len)
            ? static_cast<uint32_t>(s.history_total_steps)
            : s.history_ring_len;
    const uint32_t base_slot =
        dry_ring_base_slot(s.history_ring_len, s.history_total_steps, ring_valid);
    const uint32_t eff_len = ring_valid + spec_count;
    if (eff_len < 2u) return true;

    const uint32_t window =
        (s.dry.penalty_last_n == 0u || s.dry.penalty_last_n >= eff_len)
            ? eff_len
            : s.dry.penalty_last_n;
    if (window < 2u) return true;

    const uint32_t win_start = eff_len - window;
    const int32_t last_tok = dry_effective_history_at_fast(
        s.history_ring, s.history_ring_len, base_slot,
        spec_tokens, spec_count, ring_valid, eff_len - 1u);
    if (dry_is_sequence_breaker(last_tok, s.dry)) return true;

    const uint32_t max_len = s.dry.max_match_len;
    const uint32_t limit = eff_len - 1u;
    for (uint32_t pos = win_start + tid; pos < limit; pos += 256u) {
        const int32_t cur = dry_effective_history_at_fast(
            s.history_ring, s.history_ring_len, base_slot,
            spec_tokens, spec_count, ring_valid, pos);
        if (cur != last_tok) continue;
        const int32_t nxt = dry_effective_history_at_fast(
            s.history_ring, s.history_ring_len, base_slot,
            spec_tokens, spec_count, ring_valid, pos + 1u);
        if (nxt < 0 || dry_is_sequence_breaker(nxt, s.dry)) continue;
        uint32_t len = 2u;
        while (len < max_len && pos >= (len - 1u) &&
               (pos - (len - 1u)) >= win_start &&
               eff_len >= len) {
            const int32_t prev_hist = dry_effective_history_at_fast(
                s.history_ring, s.history_ring_len, base_slot,
                spec_tokens, spec_count, ring_valid, pos - (len - 1u));
            const int32_t prev_tail = dry_effective_history_at_fast(
                s.history_ring, s.history_ring_len, base_slot,
                spec_tokens, spec_count, ring_valid, eff_len - len);
            if (prev_hist != prev_tail || dry_is_sequence_breaker(prev_tail, s.dry)) {
                break;
            }
            ++len;
        }
        if (len < s.dry.allowed_length) continue;

        uint32_t h = in_wgp_dry_hash(nxt);
        bool inserted = false;
        for (uint32_t p = 0u; p < kInWgpDryHashMaxProbes; ++p) {
            const uint32_t idx = (h + p) & kInWgpDryHashMask;
            const int32_t prev = atomicCAS(&s_ht_tok[idx], -1, nxt);
            if (prev == -1 || prev == nxt) {
                atomicMax(&s_ht_len[idx], len);
                atomicExch(s_has_dry, 1u);
                inserted = true;
                break;
            }
        }
        if (!inserted) {
            atomicExch(s_overflow, 1u);
        }
    }
    __syncthreads();
    return (*s_overflow == 0u);
}

__device__ __noinline__ void in_wgp_sample_stochastic_wgp(
    const InWgpSamplingState* s,
    const float* row_base,
    uint32_t dfa_state,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    const int32_t* s_ht_tok,
    const uint32_t* s_ht_len,
    uint32_t has_dry,
    uint64_t row_sample_index,
    InWgpSamplingStepResult* out_res) noexcept {
    __shared__ float s_cand_val[kInWgpTopKCandCap];
    __shared__ int32_t s_cand_id[kInWgpTopKCandCap];
    __shared__ float s_topk_val[kInWgpStochasticMaxTopK];
    __shared__ int32_t s_topk_id[kInWgpStochasticMaxTopK];
    __shared__ float s_wval[9];
    __shared__ int32_t s_wid[9];
    __shared__ double s_wacc[9];
    __shared__ uint32_t s_wcnt[9];
    __shared__ uint32_t s_cand_cnt;
    __shared__ float s_lb_val;
    __shared__ int32_t s_lb_id;
    __shared__ uint32_t s_sel_bits;
    __shared__ uint32_t s_rem_k;
    __shared__ int32_t s_chosen;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    const uint32_t vocab_size = s->vocab_size;
    const float temp = s->stochastic.temperature;
    const float top_p = s->stochastic.top_p;
    const float min_p = s->stochastic.min_p;
    const uint32_t top_k = s->stochastic.top_k;
    const uint64_t seed = s->stochastic.seed;
    const bool has_presence =
        s->presence.presence_penalty != 0.0f ||
        s->presence.frequency_penalty != 0.0f ||
        s->presence.repetition_penalty != 1.0f;
    const bool need_count = (s->presence.frequency_penalty != 0.0f);
    const bool fast_bitset =
        has_presence && !need_count && s->presence.penalty_last_n == 0u &&
        s->presence_bitset != nullptr && s->dfa.enabled == 0u &&
        has_dry == 0u && spec_count <= 4u;
    const int32_t sp0 = (spec_count >= 1u && spec_tokens != nullptr) ? spec_tokens[0] : -1;
    const int32_t sp1 = (spec_count >= 2u && spec_tokens != nullptr) ? spec_tokens[1] : -1;
    const int32_t sp2 = (spec_count >= 3u && spec_tokens != nullptr) ? spec_tokens[2] : -1;
    const int32_t sp3 = (spec_count >= 4u && spec_tokens != nullptr) ? spec_tokens[3] : -1;

    auto eval_score = [&](int32_t tok, float raw) -> float {
        if (tok < 0 || !in_wgp_is_finite_f32(raw)) return -INFINITY;
        if (fast_bitset) {
            const uint32_t utok = static_cast<uint32_t>(tok);
            const uint32_t widx = utok >> 5u;
            bool present = (widx < s->presence_bitset_words) &&
                           ((s->presence_bitset[widx] & (1u << (utok & 31u))) != 0u);
            if (!present && spec_count > 0u) {
                present = (tok == sp0) || (spec_count >= 2u && tok == sp1) ||
                          (spec_count >= 3u && tok == sp2) || (spec_count >= 4u && tok == sp3);
            }
            if (!present) return raw;
            const float sc = apply_presence_freq_rep_penalties(raw, s->presence, true, 1u);
            return in_wgp_is_finite_f32(sc) ? sc : -INFINITY;
        }
        if (s->dfa.enabled != 0u) {
            const uint32_t nxt = dfa_token_next_state(s->dfa, dfa_state, tok);
            if (!dfa_can_finish(*s, nxt, spec_count)) return -INFINITY;
        }
        float sc = raw;
        if (has_presence) {
            bool present = false;
            uint32_t count = 0u;
            lookup_token_history_stats(
                tok, s->history_ring, s->history_ring_len, s->history_total_steps,
                s->presence_bitset, s->presence_bitset_words,
                spec_tokens, spec_count, s->presence.penalty_last_n,
                need_count, present, count);
            if (present) {
                sc = apply_presence_freq_rep_penalties(sc, s->presence, present, count);
            }
        }
        if (has_dry != 0u) {
            const float dpen =
                in_wgp_dry_hash_lookup_penalty(tok, s_ht_tok, s_ht_len, has_dry, s->dry);
            if (dpen > 0.0f) {
                sc = apply_finite_penalty(sc, dpen);
            }
        }
        return in_wgp_is_finite_f32(sc) ? sc : -INFINITY;
    };

    auto block_argmax = [&](float& bv, int32_t& bi) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            const bool o_valid = (oi != INT32_MAX) && in_wgp_is_finite_f32(ov);
            const bool b_valid = (bi != INT32_MAX) && in_wgp_is_finite_f32(bv);
            if (o_valid && (!b_valid || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            s_wval[wave] = bv;
            s_wid[wave] = bi;
        }
        __syncthreads();
        if (tid == 0u) {
            float fv = -INFINITY;
            int32_t fi = INT32_MAX;
            for (uint32_t w = 0u; w < 8u; ++w) {
                const float wv = s_wval[w];
                const int32_t wi = s_wid[w];
                if (wi == INT32_MAX || !in_wgp_is_finite_f32(wv)) continue;
                if (fi == INT32_MAX || wv > fv || (wv == fv && wi < fi)) {
                    fv = wv;
                    fi = wi;
                }
            }
            s_wval[8] = fv;
            s_wid[8] = fi;
        }
        __syncthreads();
        bv = s_wval[8];
        bi = s_wid[8];
    };

    auto block_sum_u32 = [&](uint32_t v) -> uint32_t {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor(v, o, 32);
        }
        if (lane == 0u) s_wcnt[wave] = v;
        __syncthreads();
        if (tid == 0u) {
            uint32_t total = 0u;
            for (uint32_t w = 0u; w < 8u; ++w) total += s_wcnt[w];
            s_wcnt[8] = total;
        }
        __syncthreads();
        return s_wcnt[8];
    };

    auto block_sum_f64 = [&](double v) -> double {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const uint64_t bits = static_cast<uint64_t>(__double_as_longlong(v));
            const uint32_t lo = __shfl_xor(static_cast<uint32_t>(bits & 0xFFFFFFFFull), o, 32);
            const uint32_t hi = __shfl_xor(static_cast<uint32_t>(bits >> 32u), o, 32);
            const uint64_t obits = (static_cast<uint64_t>(hi) << 32u) | static_cast<uint64_t>(lo);
            v += __longlong_as_double(static_cast<long long>(obits));
        }
        if (lane == 0u) s_wacc[wave] = v;
        __syncthreads();
        if (tid == 0u) {
            double total = 0.0;
            for (uint32_t w = 0u; w < 8u; ++w) total += s_wacc[w];
            s_wacc[8] = total;
        }
        __syncthreads();
        return s_wacc[8];
    };

    auto radix_kth = [&](uint32_t k) -> float {
        auto* hist = reinterpret_cast<uint32_t*>(s_cand_id);
        if (tid == 0u) {
            s_sel_bits = 0u;
            s_rem_k = k;
        }
        __syncthreads();
        uint32_t mask = 0u;
        for (int shift = 24; shift >= 0; shift -= 8) {
            hist[tid] = 0u;
            __syncthreads();
            const uint32_t sel = s_sel_bits;
            for (uint32_t tok = tid; tok < vocab_size; tok += 256u) {
                const float sc = eval_score(static_cast<int32_t>(tok), row_base[tok]);
                const uint32_t bits = sc == 0.0f ? 0u : __float_as_uint(sc);
                const uint32_t key = (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
                if ((key & mask) == sel) {
                    atomicAdd(hist + ((key >> shift) & 255u), 1u);
                }
            }
            __syncthreads();
            if (tid == 0u) {
                uint32_t rem = s_rem_k;
                for (int bin = 255; bin >= 0; --bin) {
                    const uint32_t cnt = hist[bin];
                    if (rem <= cnt) {
                        s_sel_bits |= static_cast<uint32_t>(bin) << shift;
                        break;
                    }
                    rem -= cnt;
                }
                s_rem_k = rem;
            }
            mask |= 255u << shift;
            __syncthreads();
        }
        const uint32_t sel = s_sel_bits;
        return __uint_as_float((sel & 0x80000000u) ? (sel ^ 0x80000000u) : ~sel);
    };

    if (tid == 0u) {
        s_chosen = -1;
        s_lb_val = -INFINITY;
        s_lb_id = INT32_MAX;
    }
    __syncthreads();
    bool budget_exhausted = false;

    float t_max_v = -INFINITY;
    int32_t t_max_i = INT32_MAX;
    uint32_t t_finite = 0u;
    for (uint32_t tok = tid; tok < vocab_size; tok += 256u) {
        const float sc = eval_score(static_cast<int32_t>(tok), row_base[tok]);
        if (in_wgp_is_finite_f32(sc)) {
            ++t_finite;
            if (t_max_i == INT32_MAX || sc > t_max_v ||
                (sc == t_max_v && static_cast<int32_t>(tok) < t_max_i)) {
                t_max_v = sc;
                t_max_i = static_cast<int32_t>(tok);
            }
        }
    }
    const uint32_t total_finite = block_sum_u32(t_finite);

    if (total_finite == 0u) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason = static_cast<uint32_t>(
                s->dfa.enabled != 0u ? InWgpSamplingFallbackReason::DfaDeadEnd
                                     : InWgpSamplingFallbackReason::NoFiniteCandidate);
        }
        __syncthreads();
        return;
    }

    if (top_k > 0u && top_k <= kInWgpStochasticMaxTopK) {
        const uint32_t eff_k = top_k < total_finite ? top_k : total_finite;
        float tv = t_max_v;
        int32_t ti = t_max_i;
        for (uint32_t it = 0u; it < eff_k; ++it) {
            float gv = tv;
            int32_t gi = ti;
            block_argmax(gv, gi);
            if (gi == INT32_MAX) {
                if (tid == 0u) {
                    s_lb_val = -INFINITY;
                    s_lb_id = INT32_MAX;
                }
                break;
            }
            if (it + 1u == eff_k && tid == 0u) {
                s_lb_val = gv;
                s_lb_id = gi;
            }
            if (ti == gi) {
                tv = -INFINITY;
                ti = INT32_MAX;
            }
        }
        if (tid == 0u) s_cand_cnt = 0u;
        __syncthreads();

        const float lb_v = s_lb_val;
        const int32_t lb_i = s_lb_id;
        for (uint32_t tok = tid; tok < vocab_size; tok += 256u) {
            const float sc = eval_score(static_cast<int32_t>(tok), row_base[tok]);
            if (in_wgp_is_finite_f32(sc) &&
                (lb_i == INT32_MAX || sc > lb_v ||
                 (sc == lb_v && static_cast<int32_t>(tok) <= lb_i))) {
                const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
                if (pos < kInWgpTopKCandCap) {
                    s_cand_val[pos] = sc;
                    s_cand_id[pos] = static_cast<int32_t>(tok);
                }
            }
        }
        __syncthreads();

        const uint32_t cand_cnt = s_cand_cnt;
        if (cand_cnt <= kInWgpTopKCandCap) {
            for (uint32_t it = 0u; it < eff_k; ++it) {
                float bv = -INFINITY;
                int32_t bi = INT32_MAX;
                for (uint32_t j = tid; j < cand_cnt; j += 256u) {
                    const float v = s_cand_val[j];
                    const int32_t id = s_cand_id[j];
                    if (in_wgp_is_finite_f32(v) &&
                        (bi == INT32_MAX || v > bv || (v == bv && id < bi))) {
                        bv = v;
                        bi = id;
                    }
                }
                block_argmax(bv, bi);
                if (tid == 0u) {
                    s_topk_val[it] = bv;
                    s_topk_id[it] = bi;
                }
                for (uint32_t j = tid; j < cand_cnt; j += 256u) {
                    if (s_cand_id[j] == bi) s_cand_val[j] = -INFINITY;
                }
                __syncthreads();
            }
        } else {
            const float cutoff = radix_kth(eff_k);
            if (tid == 0u) s_cand_cnt = 0u;
            __syncthreads();
            for (uint32_t tok = tid; tok < vocab_size; tok += 256u) {
                const float sc = eval_score(static_cast<int32_t>(tok), row_base[tok]);
                if (in_wgp_is_finite_f32(sc) && sc > cutoff) {
                    const uint32_t pos = atomicAdd(&s_cand_cnt, 1u);
                    if (pos < eff_k) {
                        s_topk_val[pos] = sc;
                        s_topk_id[pos] = static_cast<int32_t>(tok);
                    }
                }
            }
            __syncthreads();
            if (tid == 0u) {
                const uint32_t n_gt = s_cand_cnt < eff_k ? s_cand_cnt : eff_k;
                for (uint32_t i = 1u; i < n_gt; ++i) {
                    const float kv = s_topk_val[i];
                    const int32_t ki = s_topk_id[i];
                    uint32_t j = i;
                    while (j > 0u &&
                           (kv > s_topk_val[j - 1u] ||
                            (kv == s_topk_val[j - 1u] && ki < s_topk_id[j - 1u]))) {
                        s_topk_val[j] = s_topk_val[j - 1u];
                        s_topk_id[j] = s_topk_id[j - 1u];
                        --j;
                    }
                    s_topk_val[j] = kv;
                    s_topk_id[j] = ki;
                }
                s_cand_cnt = n_gt;
            }
            __syncthreads();
            for (uint32_t base = 0u; base < vocab_size && s_cand_cnt < eff_k; base += 256u) {
                const uint32_t tok = base + tid;
                const bool eq = tok < vocab_size &&
                                eval_score(static_cast<int32_t>(tok), row_base[tok]) == cutoff;
                const uint32_t mask = static_cast<uint32_t>(__ballot(eq));
                if (lane == 0u) s_wcnt[wave] = __popc(mask);
                __syncthreads();
                uint32_t off = __popc(mask & ((1u << lane) - 1u));
                for (uint32_t w = 0u; w < wave; ++w) off += s_wcnt[w];
                const uint32_t dst = s_cand_cnt + off;
                if (eq && dst < eff_k) {
                    s_topk_val[dst] = cutoff;
                    s_topk_id[dst] = static_cast<int32_t>(tok);
                }
                __syncthreads();
                if (tid == 0u) {
                    uint32_t chunk_add = 0u;
                    for (uint32_t w = 0u; w < 8u; ++w) chunk_add += s_wcnt[w];
                    s_cand_cnt += chunk_add;
                    if (s_cand_cnt > eff_k) s_cand_cnt = eff_k;
                }
                __syncthreads();
            }
        }

        const float lmax = s_topk_val[0];
        bool usable = in_wgp_is_finite_f32(lmax);
        double z = 0.0;
        if (usable && top_p < 1.0f) {
            const double term = tid < eff_k
                ? static_cast<double>(::expf((s_topk_val[tid] - lmax) / temp))
                : 0.0;
            z = block_sum_f64(term);
            usable = (isfinite(z) != 0) && z > 0.0;
        }
        if (usable) {
            if (tid == 0u) {
                const bool top_p_active = top_p < 1.0f;
                const bool min_p_active = min_p > 0.0f;
                const double top_p_mass = top_p_active ? static_cast<double>(top_p) * z : 0.0;
                double prefix = 0.0;
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    const float weight = ::expf((s_topk_val[i] - lmax) / temp);
                    const bool take =
                        (!top_p_active || prefix < top_p_mass) &&
                        (!min_p_active || weight >= min_p);
                    s_cand_id[i] = take ? 1 : 0;
                    prefix += static_cast<double>(weight);
                }
            }
            __syncthreads();

            float g_best = -INFINITY;
            int32_t g_tok = INT32_MAX;
            if (tid < eff_k && s_cand_id[tid] != 0) {
                const int32_t tok = s_topk_id[tid];
                const float u = in_wgp_uniform(seed, row_sample_index, 0u, static_cast<uint64_t>(tok));
                const float g = (s_topk_val[tid] - lmax) / temp + in_wgp_gumbel(u);
                if (in_wgp_is_finite_f32(g)) {
                    g_best = g;
                    g_tok = tok;
                }
            }
            block_argmax(g_best, g_tok);
            if (tid == 0u && g_tok != INT32_MAX) {
                s_chosen = g_tok;
            }
            __syncthreads();
        }
    } else {
        float lmax = t_max_v;
        int32_t lmax_id = t_max_i;
        block_argmax(lmax, lmax_id);
        bool usable = (lmax_id != INT32_MAX) && in_wgp_is_finite_f32(lmax);
        double z = 0.0;
        if (usable && top_p < 1.0f) {
            const bool truncated = top_k > 0u && top_k < total_finite;
            const float cutoff = truncated ? radix_kth(top_k) : -INFINITY;
            double z_local = 0.0;
            uint32_t above_local = 0u;
            for (uint32_t tok = tid; tok < vocab_size; tok += 256u) {
                const float sc = eval_score(static_cast<int32_t>(tok), row_base[tok]);
                if (!in_wgp_is_finite_f32(sc)) continue;
                if (!truncated || sc > cutoff) {
                    z_local += static_cast<double>(::expf((sc - lmax) / temp));
                    ++above_local;
                }
            }
            z = block_sum_f64(z_local);
            if (truncated) {
                const uint32_t above = block_sum_u32(above_local);
                if (in_wgp_is_finite_f32(cutoff) && top_k > above) {
                    z += static_cast<double>(top_k - above) *
                         static_cast<double>(::expf((cutoff - lmax) / temp));
                }
            }
            usable = (isfinite(z) != 0) && z > 0.0;
        }
        if (usable) {
            const double top_p_mass = static_cast<double>(top_p) * z;
            for (uint32_t attempt = 0u; attempt < kInWgpMaxSamplingAttempts; ++attempt) {
                const uint64_t att_base = in_wgp_rng_attempt_base(seed, row_sample_index, attempt);
                float best_g = -INFINITY;
                int32_t cand = INT32_MAX;
                for (uint32_t tok = tid; tok < vocab_size; tok += 256u) {
                    const float sc = eval_score(static_cast<int32_t>(tok), row_base[tok]);
                    if (!in_wgp_is_finite_f32(sc)) continue;
                    const float u = in_wgp_uniform_from_base(att_base, tok);
                    const float g = (sc - lmax) / temp + in_wgp_gumbel(u);
                    if (in_wgp_is_finite_f32(g) &&
                        (cand == INT32_MAX || g > best_g ||
                         (g == best_g && static_cast<int32_t>(tok) < cand))) {
                        best_g = g;
                        cand = static_cast<int32_t>(tok);
                    }
                }
                block_argmax(best_g, cand);
                if (cand == INT32_MAX) continue;
                if (top_k == 0u && top_p >= 1.0f && min_p <= 0.0f) {
                    if (tid == 0u) s_chosen = cand;
                    __syncthreads();
                    break;
                }
                if (tid == 0u) {
                    s_lb_val = eval_score(cand, row_base[cand]);
                }
                __syncthreads();
                const float cand_logit = s_lb_val;
                const float cand_w = ::expf((cand_logit - lmax) / temp);
                if (min_p > 0.0f && cand_w < min_p) continue;
                if (top_k > 0u || top_p < 1.0f) {
                    uint32_t bc = 0u;
                    double bm = 0.0;
                    for (uint32_t tok = tid; tok < vocab_size; tok += 256u) {
                        const float sc = eval_score(static_cast<int32_t>(tok), row_base[tok]);
                        if (!in_wgp_is_finite_f32(sc)) continue;
                        if (sc > cand_logit ||
                            (sc == cand_logit && static_cast<int32_t>(tok) < cand)) {
                            ++bc;
                            bm += static_cast<double>(::expf((sc - lmax) / temp));
                        }
                    }
                    const uint32_t better_count = block_sum_u32(bc);
                    const double better_mass = block_sum_f64(bm);
                    const bool top_k_ok = (top_k == 0u) || (better_count < top_k);
                    const bool top_p_ok = (top_p >= 1.0f) || (better_mass < top_p_mass);
                    if (!top_k_ok || !top_p_ok) continue;
                }
                if (tid == 0u) s_chosen = cand;
                __syncthreads();
                break;
            }
            if (s_chosen < 0) {
                budget_exhausted = true;
            }
        }
    }

    if (tid == 0u && out_res != nullptr) {
        *out_res = InWgpSamplingStepResult{};
        const int32_t chosen = s_chosen;
        if (chosen < 0 || static_cast<uint32_t>(chosen) >= vocab_size) {
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason = static_cast<uint32_t>(
                budget_exhausted ? InWgpSamplingFallbackReason::SamplingBudgetExceeded
                                 : InWgpSamplingFallbackReason::NoFiniteCandidate);
        } else {
            uint32_t nxt = dfa_state;
            if (s->dfa.enabled != 0u) {
                nxt = dfa_token_next_state(s->dfa, dfa_state, chosen);
            }
            float sc = row_base[chosen];
            uint32_t pres_hit = 0u;
            uint32_t dry_hit = 0u;
            if (has_presence) {
                bool present = false;
                uint32_t count = 0u;
                lookup_token_history_stats(
                    chosen, s->history_ring, s->history_ring_len, s->history_total_steps,
                    s->presence_bitset, s->presence_bitset_words,
                    spec_tokens, spec_count, s->presence.penalty_last_n,
                    need_count, present, count);
                if (present) {
                    pres_hit = 1u;
                    sc = apply_presence_freq_rep_penalties(sc, s->presence, present, count);
                }
            }
            if (has_dry != 0u) {
                const float dpen =
                    in_wgp_dry_hash_lookup_penalty(chosen, s_ht_tok, s_ht_len, has_dry, s->dry);
                if (dpen > 0.0f) {
                    dry_hit = 1u;
                    sc = apply_finite_penalty(sc, dpen);
                }
            }
            out_res->token_id = chosen;
            out_res->best_logit = sc;
            out_res->next_dfa_state = nxt;
            out_res->fallback_to_host = 0u;
            out_res->fallback_reason = 0u;
            out_res->presence_applied = pres_hit;
            out_res->dry_applied = dry_hit;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void in_wgp_sample_block_candidates_wgp(
    const InWgpSamplingState* s,
    uint32_t row,
    uint32_t dfa_state,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    uint32_t unique_count,
    InWgpSamplingStepResult* out_res,
    uint32_t sample_step = UINT32_MAX) noexcept {
    __shared__ int32_t s_ht_tok[kInWgpDryHashCap];
    __shared__ uint32_t s_ht_len[kInWgpDryHashCap];
    __shared__ uint32_t s_has_dry;
    __shared__ uint32_t s_dry_overflow;
    __shared__ float s_wave_val[8];
    __shared__ int32_t s_wave_id[8];
    __shared__ uint32_t s_wave_nxt[8];
    __shared__ uint32_t s_wave_flags[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    InWgpSamplingFallbackReason reason = InWgpSamplingFallbackReason::None;
    if (s == nullptr || !in_wgp_state_can_execute(*s, reason)) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason = static_cast<uint32_t>(
                s == nullptr ? InWgpSamplingFallbackReason::UnsupportedConstraints : reason);
        }
        __syncthreads();
        return;
    }
    if (s->dfa.enabled != 0u && dfa_state >= s->dfa.num_states) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason =
                static_cast<uint32_t>(InWgpSamplingFallbackReason::DfaStateOutOfBounds);
        }
        __syncthreads();
        return;
    }

    if (s->cand_logits == nullptr || s->vocab_size == 0u || row >= s->max_rows ||
        s->max_unique != unique_count || static_cast<uint64_t>(unique_count) * 128u != s->vocab_size ||
        (spec_count != 0u && spec_tokens == nullptr)) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason =
                static_cast<uint32_t>(InWgpSamplingFallbackReason::IncompleteVocabulary);
        }
        __syncthreads();
        return;
    }
    const bool dry_ok = in_wgp_build_dry_hash_wgp(
        *s, spec_tokens, spec_count, s_ht_tok, s_ht_len, &s_has_dry, &s_dry_overflow);
    if (!dry_ok) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason = static_cast<uint32_t>(
                s_dry_overflow != 0u ? InWgpSamplingFallbackReason::DryTableOverflow
                                     : InWgpSamplingFallbackReason::DryConfigOverflow);
        }
        __syncthreads();
        return;
    }

    const uint32_t has_dry = s_has_dry;
    const uint32_t base = s->trace_rows != 0u ? s->steps_executed : 0u;
    const float* row_base = s->cand_logits + static_cast<size_t>(base + row) * s->vocab_size;

    if (s->stochastic.temperature > 0.0f) {
        const uint32_t s_off = sample_step != UINT32_MAX ? sample_step : row;
        in_wgp_sample_stochastic_wgp(
            s, row_base, dfa_state, spec_tokens, spec_count,
            s_ht_tok, s_ht_len, has_dry,
            s->stochastic.sample_index + static_cast<uint64_t>(s_off), out_res);
        return;
    }

    const bool has_presence =
        s->presence.presence_penalty != 0.0f ||
        s->presence.frequency_penalty != 0.0f ||
        s->presence.repetition_penalty != 1.0f;
    const bool need_count = (s->presence.frequency_penalty != 0.0f);

    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    uint32_t bnxt = dfa_state;
    uint32_t bflags = 0u;
    bool has_cand = false;

    auto eval_candidate = [&](int32_t tok, float raw) {
        if (tok < 0 || !in_wgp_is_finite_f32(raw)) return;
        uint32_t nxt = dfa_state;
        if (s->dfa.enabled != 0u) {
            nxt = dfa_token_next_state(s->dfa, dfa_state, tok);
            if (!dfa_can_finish(*s, nxt, spec_count)) return;
        }
        float sc = raw;
        uint32_t flags = 0u;
        if (has_presence) {
            bool present = false;
            uint32_t count = 0u;
            lookup_token_history_stats(
                tok, s->history_ring, s->history_ring_len, s->history_total_steps,
                s->presence_bitset, s->presence_bitset_words,
                spec_tokens, spec_count, s->presence.penalty_last_n,
                need_count, present, count);
            if (present) {
                flags |= 1u;
                sc = apply_presence_freq_rep_penalties(sc, s->presence, present, count);
            }
        }
        if (has_dry != 0u) {
            const float dpen =
                in_wgp_dry_hash_lookup_penalty(tok, s_ht_tok, s_ht_len, has_dry, s->dry);
            if (dpen > 0.0f) {
                flags |= 2u;
                sc = apply_finite_penalty(sc, dpen);
            }
        }
        if (in_wgp_is_finite_f32(sc)) {
            if (!has_cand || sc > bv || (sc == bv && tok < bi)) {
                has_cand = true;
                bv = sc;
                bi = tok;
                bnxt = nxt;
                bflags = flags;
            }
        }
    };

    for (uint32_t tok = tid; tok < s->vocab_size; tok += 256u) {
        eval_candidate(static_cast<int32_t>(tok), row_base[tok]);
    }

    if (!has_cand) {
        bv = -INFINITY;
        bi = INT32_MAX;
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int32_t oi = __shfl_xor(bi, o, 32);
        const uint32_t onxt = __shfl_xor(bnxt, o, 32);
        const uint32_t oflags = __shfl_xor(bflags, o, 32);
        const bool o_valid = (oi != INT32_MAX) && in_wgp_is_finite_f32(ov);
        const bool b_valid = (bi != INT32_MAX) && in_wgp_is_finite_f32(bv);
        if (o_valid && (!b_valid || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
            bnxt = onxt;
            bflags = oflags;
        }
    }
    if (lane == 0u) {
        s_wave_val[wave] = bv;
        s_wave_id[wave] = bi;
        s_wave_nxt[wave] = bnxt;
        s_wave_flags[wave] = bflags;
    }
    __syncthreads();

    if (tid == 0u && out_res != nullptr) {
        float fv = -INFINITY;
        int32_t fi = INT32_MAX;
        uint32_t fnxt = dfa_state;
        uint32_t fflags = 0u;
        bool found = false;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float wv = s_wave_val[w];
            const int32_t wi = s_wave_id[w];
            if (wi == INT32_MAX || !in_wgp_is_finite_f32(wv)) continue;
            if (!found || wv > fv || (wv == fv && wi < fi)) {
                found = true;
                fv = wv;
                fi = wi;
                fnxt = s_wave_nxt[w];
                fflags = s_wave_flags[w];
            }
        }
        *out_res = InWgpSamplingStepResult{};
        if (!found || fi == INT32_MAX) {
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason = static_cast<uint32_t>(
                s->dfa.enabled != 0u ? InWgpSamplingFallbackReason::DfaDeadEnd
                                     : InWgpSamplingFallbackReason::NoFiniteCandidate);
        } else {
            out_res->token_id = fi;
            out_res->best_logit = fv;
            out_res->next_dfa_state = fnxt;
            out_res->fallback_to_host = 0u;
            out_res->fallback_reason = 0u;
            out_res->presence_applied = (fflags & 1u) != 0u ? 1u : 0u;
            out_res->dry_applied = (fflags & 2u) != 0u ? 1u : 0u;
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool in_wgp_topk_better(
    float va, int32_t ia, float vb, int32_t ib) noexcept {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ bool in_wgp_cand_beats_thresh(
    float val, int32_t id, float thresh_v, int32_t thresh_id) noexcept {
    return in_wgp_is_finite_f32(val) &&
           ((val > thresh_v) || (val == thresh_v && thresh_id != INT32_MAX && id < thresh_id));
}

__device__ __forceinline__ void in_wgp_warp_bitonic_merge32_desc(
    float& v, int32_t& id, uint32_t lane) noexcept {
#pragma unroll
    for (uint32_t j = 16u; j > 0u; j >>= 1u) {
        const float ov = __shfl_xor(v, static_cast<int>(j), 32);
        const int32_t oi = __shfl_xor(id, static_cast<int>(j), 32);
        const bool is_lo = (lane & j) == 0u;
        const bool take_other =
            is_lo ? in_wgp_topk_better(ov, oi, v, id) : in_wgp_topk_better(v, id, ov, oi);
        if (take_other) {
            v = ov;
            id = oi;
        }
    }
}

__device__ __forceinline__ void in_wgp_warp_bitonic_sort32_desc(
    float& v, int32_t& id, uint32_t lane) noexcept {
#pragma unroll
    for (uint32_t k = 2u; k <= 32u; k <<= 1u) {
        const bool dir = (lane & k) == 0u;
#pragma unroll
        for (uint32_t j = k >> 1u; j > 0u; j >>= 1u) {
            const float ov = __shfl_xor(v, static_cast<int>(j), 32);
            const int32_t oi = __shfl_xor(id, static_cast<int>(j), 32);
            const bool is_lo = (lane & j) == 0u;
            const bool want_max = (is_lo == dir);
            const bool take_other =
                want_max ? in_wgp_topk_better(ov, oi, v, id) : in_wgp_topk_better(v, id, ov, oi);
            if (take_other) {
                v = ov;
                id = oi;
            }
        }
    }
}

__device__ __forceinline__ void in_wgp_warp_merge_top32(
    float& av, int32_t& aid, float bv, int32_t bid, uint32_t lane) noexcept {
    const float rbv = __shfl(bv, static_cast<int>(31u - lane), 32);
    const int32_t rbi = __shfl(bid, static_cast<int>(31u - lane), 32);
    if (in_wgp_topk_better(rbv, rbi, av, aid)) {
        av = rbv;
        aid = rbi;
    }
    in_wgp_warp_bitonic_merge32_desc(av, aid, lane);
}

__device__ __forceinline__ void in_wgp_warp_merge_top64(
    float& a0v, int32_t& a0i, float& a1v, int32_t& a1i,
    float b0v, int32_t b0i, float b1v, int32_t b1i, uint32_t lane) noexcept {
    const int rev_lane = static_cast<int>(31u - lane);
    const float rb1v = __shfl(b1v, rev_lane, 32);
    const int32_t rb1i = __shfl(b1i, rev_lane, 32);
    const float rb0v = __shfl(b0v, rev_lane, 32);
    const int32_t rb0i = __shfl(b0i, rev_lane, 32);
    float h0v = a0v;
    int32_t h0i = a0i;
    if (in_wgp_topk_better(rb1v, rb1i, h0v, h0i)) {
        h0v = rb1v;
        h0i = rb1i;
    }
    float h1v = a1v;
    int32_t h1i = a1i;
    if (in_wgp_topk_better(rb0v, rb0i, h1v, h1i)) {
        h1v = rb0v;
        h1i = rb0i;
    }
    if (in_wgp_topk_better(h1v, h1i, h0v, h0i)) {
        a0v = h1v;
        a0i = h1i;
        a1v = h0v;
        a1i = h0i;
    } else {
        a0v = h0v;
        a0i = h0i;
        a1v = h1v;
        a1i = h1i;
    }
    in_wgp_warp_bitonic_merge32_desc(a0v, a0i, lane);
    in_wgp_warp_bitonic_merge32_desc(a1v, a1i, lane);
}

__device__ __forceinline__ void in_wgp_warp_merge_32_into_top64(
    float& a0v, int32_t& a0i, float& a1v, int32_t& a1i,
    float cv, int32_t ci, uint32_t lane) noexcept {
    in_wgp_warp_merge_top32(a1v, a1i, cv, ci, lane);
    const int rev_lane = static_cast<int>(31u - lane);
    const float ra1v = __shfl(a1v, rev_lane, 32);
    const int32_t ra1i = __shfl(a1i, rev_lane, 32);
    if (in_wgp_topk_better(ra1v, ra1i, a0v, a0i)) {
        a1v = a0v;
        a1i = a0i;
        a0v = ra1v;
        a0i = ra1i;
    } else {
        a1v = ra1v;
        a1i = ra1i;
    }
    in_wgp_warp_bitonic_merge32_desc(a0v, a0i, lane);
    in_wgp_warp_bitonic_merge32_desc(a1v, a1i, lane);
}

__device__ __forceinline__ void in_wgp_warp_insert_top32(
    float& top_v, int32_t& top_id, float nv, int32_t nid, uint32_t lane) noexcept {
    const uint32_t b = static_cast<uint32_t>(__ballot(in_wgp_topk_better(nv, nid, top_v, top_id)));
    if (b != 0u) {
        const uint32_t pos = static_cast<uint32_t>(__builtin_ctz(b));
        const float prev_v = __shfl_up(top_v, 1, 32);
        const int32_t prev_id = __shfl_up(top_id, 1, 32);
        if (lane > pos) {
            top_v = prev_v;
            top_id = prev_id;
        } else if (lane == pos) {
            top_v = nv;
            top_id = nid;
        }
    }
}

__device__ __forceinline__ void in_wgp_warp_insert_top64(
    float& top0_v, int32_t& top0_id,
    float& top1_v, int32_t& top1_id,
    float nv, int32_t nid, uint32_t lane) noexcept {
    const uint32_t b0 =
        static_cast<uint32_t>(__ballot(in_wgp_topk_better(nv, nid, top0_v, top0_id)));
    if (b0 != 0u) {
        const uint32_t pos0 = static_cast<uint32_t>(__builtin_ctz(b0));
        const float carry_v = __shfl(top0_v, 31, 32);
        const int32_t carry_id = __shfl(top0_id, 31, 32);
        const float prev1_v = __shfl_up(top1_v, 1, 32);
        const int32_t prev1_id = __shfl_up(top1_id, 1, 32);
        if (lane == 0u) {
            top1_v = carry_v;
            top1_id = carry_id;
        } else {
            top1_v = prev1_v;
            top1_id = prev1_id;
        }
        const float prev0_v = __shfl_up(top0_v, 1, 32);
        const int32_t prev0_id = __shfl_up(top0_id, 1, 32);
        if (lane > pos0) {
            top0_v = prev0_v;
            top0_id = prev0_id;
        } else if (lane == pos0) {
            top0_v = nv;
            top0_id = nid;
        }
        return;
    }
    const uint32_t b1 =
        static_cast<uint32_t>(__ballot(in_wgp_topk_better(nv, nid, top1_v, top1_id)));
    if (b1 != 0u) {
        const uint32_t pos1 = static_cast<uint32_t>(__builtin_ctz(b1));
        const float prev1_v = __shfl_up(top1_v, 1, 32);
        const int32_t prev1_id = __shfl_up(top1_id, 1, 32);
        if (lane > pos1) {
            top1_v = prev1_v;
            top1_id = prev1_id;
        } else if (lane == pos1) {
            top1_v = nv;
            top1_id = nid;
        }
    }
}

template <bool Top64>
__device__ __forceinline__ void in_wgp_warp_process_hits(
    float& top0_v, int32_t& top0_id,
    float& top1_v, int32_t& top1_id,
    float val, int32_t id, uint32_t mask, uint32_t lane,
    int thresh_lane, float& thresh_v, int32_t& thresh_id) noexcept {
    const uint32_t hits = static_cast<uint32_t>(__popc(mask));
    if (hits <= 4u) {
        uint32_t m = mask;
        while (m != 0u) {
            const uint32_t src = static_cast<uint32_t>(__builtin_ctz(m));
            m &= (m - 1u);
            const float nv = __shfl(val, static_cast<int>(src), 32);
            const int32_t nid = __shfl(id, static_cast<int>(src), 32);
            if constexpr (Top64) {
                in_wgp_warp_insert_top64(top0_v, top0_id, top1_v, top1_id, nv, nid, lane);
            } else {
                in_wgp_warp_insert_top32(top0_v, top0_id, nv, nid, lane);
            }
        }
    } else {
        const bool keep = ((mask >> lane) & 1u) != 0u;
        float cv = keep ? val : -INFINITY;
        int32_t ci = keep ? id : INT32_MAX;
        in_wgp_warp_bitonic_sort32_desc(cv, ci, lane);
        if constexpr (Top64) {
            in_wgp_warp_merge_32_into_top64(top0_v, top0_id, top1_v, top1_id, cv, ci, lane);
        } else {
            in_wgp_warp_merge_top32(top0_v, top0_id, cv, ci, lane);
        }
    }
    if constexpr (Top64) {
        thresh_v = __shfl(top1_v, thresh_lane, 32);
        thresh_id = __shfl(top1_id, thresh_lane, 32);
    } else {
        thresh_v = __shfl(top0_v, thresh_lane, 32);
        thresh_id = __shfl(top0_id, thresh_lane, 32);
    }
}

template <bool Top64>
__device__ __forceinline__ void in_wgp_block_merge_8warps(
    float& top0_v, int32_t& top0_id,
    float& top1_v, int32_t& top1_id,
    float* s_val,
    int32_t* s_id,
    uint32_t warp,
    uint32_t lane) noexcept {
    constexpr uint32_t kSlots = Top64 ? 64u : 32u;
    const uint32_t wbase = warp * kSlots;
    s_val[wbase + lane] = top0_v;
    s_id[wbase + lane] = top0_id;
    if constexpr (Top64) {
        s_val[wbase + 32u + lane] = top1_v;
        s_id[wbase + 32u + lane] = top1_id;
    }
    __syncthreads();
#pragma unroll
    for (uint32_t stride = 4u; stride > 0u; stride >>= 1u) {
        if (warp < stride) {
            const uint32_t pbase = (warp + stride) * kSlots;
            const float p0v = s_val[pbase + lane];
            const int32_t p0i = s_id[pbase + lane];
            if constexpr (Top64) {
                const float p1v = s_val[pbase + 32u + lane];
                const int32_t p1i = s_id[pbase + 32u + lane];
                in_wgp_warp_merge_top64(top0_v, top0_id, top1_v, top1_id,
                                        p0v, p0i, p1v, p1i, lane);
            } else {
                in_wgp_warp_merge_top32(top0_v, top0_id, p0v, p0i, lane);
            }
            if (stride > 1u) {
                s_val[wbase + lane] = top0_v;
                s_id[wbase + lane] = top0_id;
                if constexpr (Top64) {
                    s_val[wbase + 32u + lane] = top1_v;
                    s_id[wbase + 32u + lane] = top1_id;
                }
            }
        }
        if (stride > 1u) {
            __syncthreads();
        }
    }
}

__device__ __forceinline__ float in_wgp_apply_o1_presence(
    uint32_t tok,
    float raw,
    bool has_presence,
    float presence_penalty,
    const uint32_t* presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    uint32_t& out_invalid) noexcept {
    if (isnan(raw) != 0 || (isinf(raw) != 0 && raw > 0.0f)) {
        out_invalid = 1u;
        return -INFINITY;
    }
    if (!in_wgp_is_finite_f32(raw)) return -INFINITY;
    if (!has_presence) return raw;
    const uint32_t widx = tok >> 5u;
    bool present = (presence_bitset != nullptr && widx < presence_bitset_words) &&
                   ((presence_bitset[widx] & (1u << (tok & 31u))) != 0u);
    if (!present && spec_count > 0u && spec_tokens != nullptr) {
        const int32_t itok = static_cast<int32_t>(tok);
        for (uint32_t i = 0u; i < spec_count; ++i) {
            if (itok == spec_tokens[i]) {
                present = true;
                break;
            }
        }
    }
    if (!present) return raw;
    const float sc = raw - presence_penalty;
    if (!in_wgp_is_finite_f32(sc)) {
        out_invalid = 1u;
        return -INFINITY;
    }
    return sc;
}

__device__ __forceinline__ int32_t in_wgp_finalize_topk_gumbel_wgp(
    const float* s_topk_val,
    const int32_t* s_topk_id,
    uint32_t* s_take,
    float* s_wval,
    int32_t* s_wid,
    volatile uint32_t* s_eff_k,
    volatile int32_t* s_chosen,
    uint32_t top_k,
    uint32_t any_invalid,
    float temperature,
    float top_p,
    float min_p,
    uint64_t seed,
    uint64_t sample_index) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;
    if (tid == 0u) {
        *s_chosen = -1;
        uint32_t eff_k = 0u;
        if (any_invalid == 0u && in_wgp_is_finite_f32(temperature) && temperature > 0.0f &&
            top_k > 0u && top_k <= kInWgpGumbelCouplingMaxTopK) {
            while (eff_k < top_k && s_topk_id[eff_k] != INT32_MAX &&
                   in_wgp_is_finite_f32(s_topk_val[eff_k])) {
                ++eff_k;
            }
        }
        bool usable = eff_k > 0u;
        const float lmax = usable ? s_topk_val[0] : -INFINITY;
        double z = 0.0;
        const bool top_p_active = top_p < 1.0f;
        const bool min_p_active = min_p > 0.0f;
        if (usable && top_p_active) {
            for (uint32_t i = 0u; i < eff_k; ++i) {
                z += static_cast<double>(::expf((s_topk_val[i] - lmax) / temperature));
            }
            usable = (isfinite(z) != 0) && z > 0.0;
        }
        if (usable) {
            const double top_p_mass = top_p_active ? static_cast<double>(top_p) * z : 0.0;
            double prefix = 0.0;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                const float w = ::expf((s_topk_val[i] - lmax) / temperature);
                const bool take =
                    (!top_p_active || prefix < top_p_mass) &&
                    (!min_p_active || w >= min_p);
                s_take[i] = take ? 1u : 0u;
                prefix += static_cast<double>(w);
            }
            *s_eff_k = eff_k;
        } else {
            *s_eff_k = 0u;
        }
    }
    __syncthreads();
    const uint32_t eff_k = *s_eff_k;
    if (eff_k > 0u) {
        const float lmax = s_topk_val[0];
        const uint64_t att_base = in_wgp_rng_attempt_base(seed, sample_index, 0u);
        float g_best = -INFINITY;
        int32_t g_tok = INT32_MAX;
        if (tid < eff_k && s_take[tid] != 0u) {
            const int32_t tok = s_topk_id[tid];
            const float u = in_wgp_uniform_from_base(att_base, static_cast<uint64_t>(tok));
            const float g = (s_topk_val[tid] - lmax) / temperature + in_wgp_gumbel(u);
            if (in_wgp_is_finite_f32(g)) {
                g_best = g;
                g_tok = tok;
            }
        }
        auto g_better = [](float av, int32_t ai, float bv, int32_t bi) -> bool {
            const bool a_ok = (ai != INT32_MAX) && in_wgp_is_finite_f32(av);
            const bool b_ok = (bi != INT32_MAX) && in_wgp_is_finite_f32(bv);
            return a_ok && (!b_ok || av > bv || (av == bv && ai < bi));
        };
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(g_best, o, 32);
            const int32_t oi = __shfl_xor(g_tok, o, 32);
            if (g_better(ov, oi, g_best, g_tok)) {
                g_best = ov;
                g_tok = oi;
            }
        }
        if (lane == 0u && wave < 2u) {
            s_wval[wave] = g_best;
            s_wid[wave] = g_tok;
        }
        __syncthreads();
        if (tid == 0u) {
            float fv = s_wval[0];
            int32_t fi = s_wid[0];
            const float w1v = s_wval[1];
            const int32_t w1i = s_wid[1];
            if (g_better(w1v, w1i, fv, fi)) {
                fv = w1v;
                fi = w1i;
            }
            *s_chosen = (fi == INT32_MAX) ? -1 : fi;
        }
    }
    __syncthreads();
    return *s_chosen;
}

template <bool Top64>
__device__ __forceinline__ int32_t in_wgp_sample_screened_topk_gumbel_impl(
    const float* __restrict__ row_logits,
    uint32_t vocab_size,
    const int32_t* __restrict__ block_ids,
    uint32_t num_blocks,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t sample_index,
    float presence_penalty,
    const uint32_t* __restrict__ presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* __restrict__ spec_tokens,
    uint32_t spec_count,
    float* s_val,
    int32_t* s_id,
    uint32_t* s_take,
    uint32_t* s_inv,
    float* s_wval,
    int32_t* s_wid,
    volatile uint32_t* s_eff_k,
    volatile int32_t* s_chosen,
    float* out_margin = nullptr) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const bool has_presence = in_wgp_is_finite_f32(presence_penalty) && presence_penalty != 0.0f;

    float top0_v = -INFINITY;
    int32_t top0_id = INT32_MAX;
    float top1_v = -INFINITY;
    int32_t top1_id = INT32_MAX;
    const int thresh_lane = Top64 ? static_cast<int>(top_k - 33u) : static_cast<int>(top_k - 1u);
    float thresh_v = -INFINITY;
    int32_t thresh_id = INT32_MAX;
    uint32_t local_invalid = 0u;

    for (uint32_t u = wave; u < num_blocks; u += 8u) {
        const int32_t blk = __builtin_amdgcn_readfirstlane(block_ids[u]);
        if (blk < 0) continue;
        const uint32_t base = static_cast<uint32_t>(blk) * 128u;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t tok = base + q * 32u + lane;
            const bool valid = tok < vocab_size;
            const float sc = valid
                ? in_wgp_apply_o1_presence(
                      tok, row_logits[tok], has_presence, presence_penalty,
                      presence_bitset, presence_bitset_words,
                      spec_tokens, spec_count, local_invalid)
                : -INFINITY;
            const bool pass = valid &&
                in_wgp_cand_beats_thresh(sc, static_cast<int32_t>(tok), thresh_v, thresh_id);
            const uint32_t mask = static_cast<uint32_t>(__ballot(pass));
            if (mask != 0u) {
                in_wgp_warp_process_hits<Top64>(
                    top0_v, top0_id, top1_v, top1_id,
                    sc, static_cast<int32_t>(tok), mask, lane,
                    thresh_lane, thresh_v, thresh_id);
            }
        }
    }

    const uint32_t wave_inv = static_cast<uint32_t>(__ballot(local_invalid != 0u)) != 0u ? 1u : 0u;
    if (lane == 0u) s_inv[wave] = wave_inv;
    in_wgp_block_merge_8warps<Top64>(top0_v, top0_id, top1_v, top1_id, s_val, s_id, wave, lane);
    if (wave == 0u) {
        s_val[lane] = top0_v;
        s_id[lane] = top0_id;
        if constexpr (Top64) {
            s_val[32u + lane] = top1_v;
            s_id[32u + lane] = top1_id;
        }
    }
    __syncthreads();
    uint32_t any_invalid = 0u;
    if (tid == 0u) {
        for (uint32_t w = 0u; w < 8u; ++w) any_invalid |= s_inv[w];
        s_inv[0] = any_invalid;
        if (out_margin != nullptr) {
            const float m = (any_invalid == 0u && top_k >= 2u &&
                             s_id[0] != INT32_MAX && s_id[1] != INT32_MAX &&
                             in_wgp_is_finite_f32(s_val[0]) && in_wgp_is_finite_f32(s_val[1]))
                ? (s_val[0] - s_val[1])
                : INFINITY;
            *out_margin = m;
        }
    }
    __syncthreads();
    return in_wgp_finalize_topk_gumbel_wgp(
        s_val, s_id, s_take, s_wval, s_wid, s_eff_k, s_chosen,
        top_k, s_inv[0], temperature, top_p, min_p, seed, sample_index);
}

__device__ __forceinline__ int32_t in_wgp_sample_screened_topk_gumbel_wgp(
    const float* __restrict__ row_logits,
    uint32_t vocab_size,
    const int32_t* __restrict__ block_ids,
    uint32_t num_blocks,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t sample_index,
    float presence_penalty,
    const uint32_t* __restrict__ presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* __restrict__ spec_tokens,
    uint32_t spec_count,
    float* out_margin = nullptr) noexcept {
    __shared__ float s_val[8u * kInWgpGumbelCouplingMaxTopK];
    __shared__ int32_t s_id[8u * kInWgpGumbelCouplingMaxTopK];
    __shared__ uint32_t s_take[kInWgpGumbelCouplingMaxTopK];
    __shared__ uint32_t s_inv[8];
    __shared__ float s_wval[2];
    __shared__ int32_t s_wid[2];
    __shared__ volatile uint32_t s_eff_k;
    __shared__ volatile int32_t s_chosen;

    if (row_logits == nullptr || block_ids == nullptr || vocab_size == 0u ||
        num_blocks == 0u || top_k == 0u || top_k > kInWgpGumbelCouplingMaxTopK) {
        if (out_margin != nullptr && threadIdx.x == 0u) *out_margin = INFINITY;
        return -1;
    }
    if (top_k <= 32u) {
        return in_wgp_sample_screened_topk_gumbel_impl<false>(
            row_logits, vocab_size, block_ids, num_blocks,
            temperature, top_p, min_p, top_k, seed, sample_index,
            presence_penalty, presence_bitset, presence_bitset_words,
            spec_tokens, spec_count,
            s_val, s_id, s_take, s_inv, s_wval, s_wid, &s_eff_k, &s_chosen, out_margin);
    }
    return in_wgp_sample_screened_topk_gumbel_impl<true>(
        row_logits, vocab_size, block_ids, num_blocks,
        temperature, top_p, min_p, top_k, seed, sample_index,
        presence_penalty, presence_bitset, presence_bitset_words,
        spec_tokens, spec_count,
        s_val, s_id, s_take, s_inv, s_wval, s_wid, &s_eff_k, &s_chosen, out_margin);
}

__device__ __forceinline__ void in_wgp_sample_screened_greedy_top3_wgp(
    const float* __restrict__ row_logits,
    uint32_t vocab_size,
    const int32_t* __restrict__ block_ids,
    const uint64_t* __restrict__ row_masks,
    uint32_t num_blocks,
    uint64_t row_bit,
    const InWgpSamplingState* samp,
    uint32_t dfa_state,
    const int32_t* __restrict__ spec_tokens,
    uint32_t spec_count,
    int32_t& out_t0,
    int32_t& out_t1,
    int32_t& out_t2) noexcept {
    __shared__ float s_wv[24];
    __shared__ int32_t s_wi[24];
    __shared__ int32_t s_out[3];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;

    const bool has_presence = samp != nullptr && (
        samp->presence.presence_penalty != 0.0f ||
        samp->presence.frequency_penalty != 0.0f ||
        samp->presence.repetition_penalty != 1.0f);
    const bool has_dfa = samp != nullptr && samp->dfa.enabled != 0u;
    const uint32_t* bitset = has_presence ? samp->presence_bitset : nullptr;
    const uint32_t bitset_words = has_presence ? samp->presence_bitset_words : 0u;

    float v0 = -INFINITY;
    float v1 = -INFINITY;
    float v2 = -INFINITY;
    int32_t i0 = INT32_MAX;
    int32_t i1 = INT32_MAX;
    int32_t i2 = INT32_MAX;

    if (row_logits != nullptr && block_ids != nullptr && vocab_size > 0u) {
        for (uint32_t u = wave; u < num_blocks; u += 8u) {
            if (row_masks != nullptr && (row_masks[u] & row_bit) == 0ull) continue;
            const int32_t blk = __builtin_amdgcn_readfirstlane(block_ids[u]);
            if (blk < 0) continue;
            const uint32_t base = static_cast<uint32_t>(blk) * 128u;
#pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t tok = base + q * 32u + lane;
                if (tok >= vocab_size) continue;
                const int32_t itok = static_cast<int32_t>(tok);
                if (has_dfa) {
                    const uint32_t nxt = dfa_token_next_state(samp->dfa, dfa_state, itok);
                    if (!dfa_can_finish(*samp, nxt, spec_count)) continue;
                }
                float sc = row_logits[tok];
                if (!in_wgp_is_finite_f32(sc)) continue;
                if (has_presence) {
                    const uint32_t widx = tok >> 5u;
                    bool present = (bitset != nullptr && widx < bitset_words) &&
                                   ((bitset[widx] & (1u << (tok & 31u))) != 0u);
                    if (!present && spec_count > 0u && spec_tokens != nullptr) {
                        for (uint32_t si = 0u; si < spec_count; ++si) {
                            if (itok == spec_tokens[si]) {
                                present = true;
                                break;
                            }
                        }
                    }
                    if (present) {
                        sc = apply_presence_freq_rep_penalties(sc, samp->presence, true, 1u);
                        if (!in_wgp_is_finite_f32(sc)) continue;
                    }
                }
                if (i0 == INT32_MAX || sc > v0 || (sc == v0 && itok < i0)) {
                    v2 = v1; i2 = i1;
                    v1 = v0; i1 = i0;
                    v0 = sc; i0 = itok;
                } else if (i1 == INT32_MAX || sc > v1 || (sc == v1 && itok < i1)) {
                    v2 = v1; i2 = i1;
                    v1 = sc; i1 = itok;
                } else if (i2 == INT32_MAX || sc > v2 || (sc == v2 && itok < i2)) {
                    v2 = sc; i2 = itok;
                }
            }
        }
    }

    auto warp_pick_max = [&](float cv, int32_t ci, float& out_v, int32_t& out_i) {
        float bv = cv;
        int32_t bi = ci;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor(bv, o, 32);
            const int32_t oi = __shfl_xor(bi, o, 32);
            const bool o_ok = (oi != INT32_MAX) && in_wgp_is_finite_f32(ov);
            const bool b_ok = (bi != INT32_MAX) && in_wgp_is_finite_f32(bv);
            if (o_ok && (!b_ok || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        out_v = bv;
        out_i = bi;
    };

    float wv0 = -INFINITY, wv1 = -INFINITY, wv2 = -INFINITY;
    int32_t wi0 = INT32_MAX, wi1 = INT32_MAX, wi2 = INT32_MAX;
    warp_pick_max(v0, i0, wv0, wi0);
    if (i0 == wi0) { v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = -INFINITY; i2 = INT32_MAX; }
    warp_pick_max(v0, i0, wv1, wi1);
    if (i0 == wi1) { v0 = v1; i0 = i1; v1 = v2; i1 = i2; v2 = -INFINITY; i2 = INT32_MAX; }
    warp_pick_max(v0, i0, wv2, wi2);

    if (lane == 0u) {
        s_wv[wave * 3u + 0u] = wv0; s_wi[wave * 3u + 0u] = wi0;
        s_wv[wave * 3u + 1u] = wv1; s_wi[wave * 3u + 1u] = wi1;
        s_wv[wave * 3u + 2u] = wv2; s_wi[wave * 3u + 2u] = wi2;
    }
    __syncthreads();
    if (tid == 0u) {
        float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY;
        int32_t bi0 = INT32_MAX, bi1 = INT32_MAX, bi2 = INT32_MAX;
        for (uint32_t k = 0u; k < 24u; ++k) {
            const float cv = s_wv[k];
            const int32_t ci = s_wi[k];
            if (ci == INT32_MAX || !in_wgp_is_finite_f32(cv)) continue;
            if (ci == bi0 || ci == bi1 || ci == bi2) continue;
            if (bi0 == INT32_MAX || cv > bv0 || (cv == bv0 && ci < bi0)) {
                bv2 = bv1; bi2 = bi1;
                bv1 = bv0; bi1 = bi0;
                bv0 = cv; bi0 = ci;
            } else if (bi1 == INT32_MAX || cv > bv1 || (cv == bv1 && ci < bi1)) {
                bv2 = bv1; bi2 = bi1;
                bv1 = cv; bi1 = ci;
            } else if (bi2 == INT32_MAX || cv > bv2 || (cv == bv2 && ci < bi2)) {
                bv2 = cv; bi2 = ci;
            }
        }
        const int32_t t0 = (bi0 != INT32_MAX) ? bi0 : 0;
        const int32_t t1 = (bi1 != INT32_MAX) ? bi1 : ((t0 + 1 < static_cast<int32_t>(vocab_size)) ? (t0 + 1) : t0);
        int32_t t2 = (bi2 != INT32_MAX) ? bi2 : ((t1 + 1 < static_cast<int32_t>(vocab_size)) ? (t1 + 1) : t0);
        if (t2 == t0 || t2 == t1) {
            for (int32_t fb = 0; fb < 3 && fb < static_cast<int32_t>(vocab_size); ++fb) {
                if (fb != t0 && fb != t1) {
                    t2 = fb;
                    break;
                }
            }
        }
        s_out[0] = t0;
        s_out[1] = t1;
        s_out[2] = t2;
    }
    __syncthreads();
    out_t0 = s_out[0];
    out_t1 = s_out[1];
    out_t2 = s_out[2];
}

template <bool Top64>
__device__ __forceinline__ bool in_wgp_sample_screened_topk_gumbel_top3_impl(
    const float* __restrict__ row_logits,
    uint32_t vocab_size,
    const int32_t* __restrict__ block_ids,
    const uint64_t* __restrict__ row_masks,
    uint32_t num_blocks,
    uint64_t row_bit,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t sample_index,
    float presence_penalty,
    const uint32_t* __restrict__ presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* __restrict__ spec_tokens,
    uint32_t spec_count,
    float* s_val,
    int32_t* s_id,
    uint32_t* s_take,
    float* s_gval,
    uint32_t* s_inv,
    volatile uint32_t* s_eff_k,
    int32_t* s_out,
    int32_t& out_t0,
    int32_t& out_t1,
    int32_t& out_t2) noexcept {
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const bool has_presence = in_wgp_is_finite_f32(presence_penalty) && presence_penalty != 0.0f;

    float top0_v = -INFINITY;
    int32_t top0_id = INT32_MAX;
    float top1_v = -INFINITY;
    int32_t top1_id = INT32_MAX;
    const int thresh_lane = Top64 ? static_cast<int>(top_k - 33u) : static_cast<int>(top_k - 1u);
    float thresh_v = -INFINITY;
    int32_t thresh_id = INT32_MAX;
    uint32_t local_invalid = 0u;

    for (uint32_t u = wave; u < num_blocks; u += 8u) {
        if (row_masks != nullptr && (row_masks[u] & row_bit) == 0ull) continue;
        const int32_t blk = __builtin_amdgcn_readfirstlane(block_ids[u]);
        if (blk < 0) continue;
        const uint32_t base = static_cast<uint32_t>(blk) * 128u;
#pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t tok = base + q * 32u + lane;
            const bool valid = tok < vocab_size;
            const float sc = valid
                ? in_wgp_apply_o1_presence(
                      tok, row_logits[tok], has_presence, presence_penalty,
                      presence_bitset, presence_bitset_words,
                      spec_tokens, spec_count, local_invalid)
                : -INFINITY;
            const bool pass = valid &&
                in_wgp_cand_beats_thresh(sc, static_cast<int32_t>(tok), thresh_v, thresh_id);
            const uint32_t mask = static_cast<uint32_t>(__ballot(pass));
            if (mask != 0u) {
                in_wgp_warp_process_hits<Top64>(
                    top0_v, top0_id, top1_v, top1_id,
                    sc, static_cast<int32_t>(tok), mask, lane,
                    thresh_lane, thresh_v, thresh_id);
            }
        }
    }

    const uint32_t wave_inv = static_cast<uint32_t>(__ballot(local_invalid != 0u)) != 0u ? 1u : 0u;
    if (lane == 0u) s_inv[wave] = wave_inv;
    in_wgp_block_merge_8warps<Top64>(top0_v, top0_id, top1_v, top1_id, s_val, s_id, wave, lane);
    if (wave == 0u) {
        s_val[lane] = top0_v;
        s_id[lane] = top0_id;
        if constexpr (Top64) {
            s_val[32u + lane] = top1_v;
            s_id[32u + lane] = top1_id;
        }
    }
    __syncthreads();
    if (tid == 0u) {
        uint32_t any_invalid = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) any_invalid |= s_inv[w];
        s_out[0] = -1;
        s_out[1] = -1;
        s_out[2] = -1;
        uint32_t eff_k = 0u;
        if (any_invalid == 0u && in_wgp_is_finite_f32(temperature) && temperature > 0.0f &&
            top_k > 0u && top_k <= kInWgpGumbelCouplingMaxTopK) {
            while (eff_k < top_k && s_id[eff_k] != INT32_MAX &&
                   in_wgp_is_finite_f32(s_val[eff_k])) {
                ++eff_k;
            }
        }
        bool usable = eff_k > 0u;
        const float lmax = usable ? s_val[0] : -INFINITY;
        double z = 0.0;
        const bool top_p_active = top_p < 1.0f;
        const bool min_p_active = min_p > 0.0f;
        if (usable && top_p_active) {
            for (uint32_t i = 0u; i < eff_k; ++i) {
                z += static_cast<double>(::expf((s_val[i] - lmax) / temperature));
            }
            usable = (isfinite(z) != 0) && z > 0.0;
        }
        if (usable) {
            const double top_p_mass = top_p_active ? static_cast<double>(top_p) * z : 0.0;
            double prefix = 0.0;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                const float w = ::expf((s_val[i] - lmax) / temperature);
                const bool take =
                    (!top_p_active || prefix < top_p_mass) &&
                    (!min_p_active || w >= min_p);
                s_take[i] = take ? 1u : 0u;
                prefix += static_cast<double>(w);
            }
            *s_eff_k = eff_k;
        } else {
            *s_eff_k = 0u;
        }
    }
    __syncthreads();
    const uint32_t eff_k = *s_eff_k;
    if (eff_k > 0u) {
        const float lmax = s_val[0];
        const uint64_t att_base = in_wgp_rng_attempt_base(seed, sample_index, 0u);
        if (tid < eff_k) {
            float gv = -INFINITY;
            if (s_take[tid] != 0u) {
                const int32_t tok = s_id[tid];
                const float u = in_wgp_uniform_from_base(att_base, static_cast<uint64_t>(tok));
                const float g = (s_val[tid] - lmax) / temperature + in_wgp_gumbel(u);
                if (in_wgp_is_finite_f32(g)) gv = g;
            }
            s_gval[tid] = gv;
        }
        __syncthreads();
        if (tid == 0u) {
            float bv0 = -INFINITY, bv1 = -INFINITY, bv2 = -INFINITY;
            int32_t bi0 = INT32_MAX, bi1 = INT32_MAX, bi2 = INT32_MAX;
            for (uint32_t i = 0u; i < eff_k; ++i) {
                const float gv = s_gval[i];
                const int32_t tok = s_id[i];
                if (!in_wgp_is_finite_f32(gv)) continue;
                if (bi0 == INT32_MAX || gv > bv0 || (gv == bv0 && tok < bi0)) {
                    bv2 = bv1; bi2 = bi1;
                    bv1 = bv0; bi1 = bi0;
                    bv0 = gv; bi0 = tok;
                } else if (bi1 == INT32_MAX || gv > bv1 || (gv == bv1 && tok < bi1)) {
                    bv2 = bv1; bi2 = bi1;
                    bv1 = gv; bi1 = tok;
                } else if (bi2 == INT32_MAX || gv > bv2 || (gv == bv2 && tok < bi2)) {
                    bv2 = gv; bi2 = tok;
                }
            }
            if (bi0 == INT32_MAX) {
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    if (s_id[i] != INT32_MAX) { bi0 = s_id[i]; break; }
                }
            }
            if (bi1 == INT32_MAX) {
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    if (s_id[i] != INT32_MAX && s_id[i] != bi0) { bi1 = s_id[i]; break; }
                }
            }
            if (bi2 == INT32_MAX) {
                for (uint32_t i = 0u; i < eff_k; ++i) {
                    if (s_id[i] != INT32_MAX && s_id[i] != bi0 && s_id[i] != bi1) { bi2 = s_id[i]; break; }
                }
            }
            if (bi0 != INT32_MAX) {
                const int32_t t0 = bi0;
                const int32_t t1 = (bi1 != INT32_MAX) ? bi1 : ((t0 + 1 < static_cast<int32_t>(vocab_size)) ? (t0 + 1) : t0);
                int32_t t2 = (bi2 != INT32_MAX) ? bi2 : ((t1 + 1 < static_cast<int32_t>(vocab_size)) ? (t1 + 1) : t0);
                if (t2 == t0 || t2 == t1) {
                    for (int32_t fb = 0; fb < 3 && fb < static_cast<int32_t>(vocab_size); ++fb) {
                        if (fb != t0 && fb != t1) {
                            t2 = fb;
                            break;
                        }
                    }
                }
                s_out[0] = t0;
                s_out[1] = t1;
                s_out[2] = t2;
            }
        }
    }
    __syncthreads();
    out_t0 = s_out[0];
    out_t1 = s_out[1];
    out_t2 = s_out[2];
    return s_out[0] >= 0;
}

__device__ __forceinline__ bool in_wgp_sample_screened_topk_gumbel_top3_wgp(
    const float* __restrict__ row_logits,
    uint32_t vocab_size,
    const int32_t* __restrict__ block_ids,
    const uint64_t* __restrict__ row_masks,
    uint32_t num_blocks,
    uint64_t row_bit,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t sample_index,
    float presence_penalty,
    const uint32_t* __restrict__ presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* __restrict__ spec_tokens,
    uint32_t spec_count,
    int32_t& out_t0,
    int32_t& out_t1,
    int32_t& out_t2) noexcept {
    __shared__ float s_val[8u * kInWgpGumbelCouplingMaxTopK];
    __shared__ int32_t s_id[8u * kInWgpGumbelCouplingMaxTopK];
    __shared__ uint32_t s_take[kInWgpGumbelCouplingMaxTopK];
    __shared__ float s_gval[kInWgpGumbelCouplingMaxTopK];
    __shared__ uint32_t s_inv[8];
    __shared__ volatile uint32_t s_eff_k;
    __shared__ int32_t s_out[3];

    if (row_logits == nullptr || block_ids == nullptr || vocab_size == 0u || num_blocks == 0u) {
        return false;
    }
    const uint32_t eff_k = (top_k > 0u && top_k <= kInWgpGumbelCouplingMaxTopK)
        ? top_k
        : kInWgpGumbelCouplingMaxTopK;
    if (eff_k <= 32u) {
        return in_wgp_sample_screened_topk_gumbel_top3_impl<false>(
            row_logits, vocab_size, block_ids, row_masks, num_blocks, row_bit,
            temperature, top_p, min_p, eff_k, seed, sample_index,
            presence_penalty, presence_bitset, presence_bitset_words,
            spec_tokens, spec_count,
            s_val, s_id, s_take, s_gval, s_inv, &s_eff_k, s_out, out_t0, out_t1, out_t2);
    }
    return in_wgp_sample_screened_topk_gumbel_top3_impl<true>(
        row_logits, vocab_size, block_ids, row_masks, num_blocks, row_bit,
        temperature, top_p, min_p, eff_k, seed, sample_index,
        presence_penalty, presence_bitset, presence_bitset_words,
        spec_tokens, spec_count,
        s_val, s_id, s_take, s_gval, s_inv, &s_eff_k, s_out, out_t0, out_t1, out_t2);
}

template <bool Top64>
__device__ __forceinline__ void in_wgp_partition_topk_impl(
    const float* __restrict__ row_logits,
    uint32_t beg,
    uint32_t end,
    uint32_t top_k,
    float presence_penalty,
    const uint32_t* __restrict__ presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* __restrict__ spec_tokens,
    uint32_t spec_count,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    uint32_t* __restrict__ out_invalid) noexcept {
    constexpr uint32_t kSlots = Top64 ? 64u : 32u;
    __shared__ float s_val[8u * kSlots];
    __shared__ int32_t s_id[8u * kSlots];
    __shared__ uint32_t s_inv[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;
    const bool has_presence = in_wgp_is_finite_f32(presence_penalty) && presence_penalty != 0.0f;

    float top0_v = -INFINITY;
    int32_t top0_id = INT32_MAX;
    float top1_v = -INFINITY;
    int32_t top1_id = INT32_MAX;
    const int thresh_lane = Top64 ? static_cast<int>(top_k - 33u) : static_cast<int>(top_k - 1u);
    float thresh_v = -INFINITY;
    int32_t thresh_id = INT32_MAX;
    uint32_t local_invalid = 0u;

    for (uint32_t base = beg + wave * 32u; base < end; base += 256u) {
        const uint32_t tok = base + lane;
        const bool valid = tok < end;
        const float sc = valid
            ? in_wgp_apply_o1_presence(
                  tok, row_logits[tok], has_presence, presence_penalty,
                  presence_bitset, presence_bitset_words,
                  spec_tokens, spec_count, local_invalid)
            : -INFINITY;
        const bool pass = valid &&
            in_wgp_cand_beats_thresh(sc, static_cast<int32_t>(tok), thresh_v, thresh_id);
        const uint32_t mask = static_cast<uint32_t>(__ballot(pass));
        if (mask != 0u) {
            in_wgp_warp_process_hits<Top64>(
                top0_v, top0_id, top1_v, top1_id,
                sc, static_cast<int32_t>(tok), mask, lane,
                thresh_lane, thresh_v, thresh_id);
        }
    }

    const uint32_t wave_inv = static_cast<uint32_t>(__ballot(local_invalid != 0u)) != 0u ? 1u : 0u;
    if (lane == 0u) s_inv[wave] = wave_inv;
    in_wgp_block_merge_8warps<Top64>(top0_v, top0_id, top1_v, top1_id, s_val, s_id, wave, lane);
    if (wave == 0u) {
        if (lane < top_k) {
            out_vals[lane] = top0_v;
            out_ids[lane] = top0_id;
        }
        if constexpr (Top64) {
            if (32u + lane < top_k) {
                out_vals[32u + lane] = top1_v;
                out_ids[32u + lane] = top1_id;
            }
        }
    }
    __syncthreads();
    if (tid == 0u && out_invalid != nullptr) {
        uint32_t any_inv = 0u;
        for (uint32_t w = 0u; w < 8u; ++w) any_inv |= s_inv[w];
        *out_invalid = any_inv;
    }
}

template <bool Top64>
__device__ __forceinline__ int32_t in_wgp_merge_parts_topk_gumbel_impl(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    const uint32_t* __restrict__ part_invalid,
    uint32_t parts,
    uint32_t part_stride,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    uint64_t seed,
    uint64_t sample_index) noexcept {
    constexpr uint32_t kSlots = Top64 ? 64u : 32u;
    __shared__ float s_val[8u * kSlots];
    __shared__ int32_t s_id[8u * kSlots];
    __shared__ uint32_t s_take[kInWgpGumbelCouplingMaxTopK];
    __shared__ float s_wval[2];
    __shared__ int32_t s_wid[2];
    __shared__ volatile uint32_t s_eff_k;
    __shared__ volatile uint32_t s_any_inv;
    __shared__ volatile int32_t s_chosen;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 5u);
    const uint32_t lane = tid & 31u;

    float top0_v = -INFINITY;
    int32_t top0_id = INT32_MAX;
    float top1_v = -INFINITY;
    int32_t top1_id = INT32_MAX;

    for (uint32_t p = wave; p < parts; p += 8u) {
        const size_t base = static_cast<size_t>(p) * part_stride;
        const float b0v = lane < top_k ? part_vals[base + lane] : -INFINITY;
        const int32_t b0i = lane < top_k ? part_ids[base + lane] : INT32_MAX;
        if constexpr (Top64) {
            const float b1v = (32u + lane) < top_k ? part_vals[base + 32u + lane] : -INFINITY;
            const int32_t b1i = (32u + lane) < top_k ? part_ids[base + 32u + lane] : INT32_MAX;
            in_wgp_warp_merge_top64(top0_v, top0_id, top1_v, top1_id, b0v, b0i, b1v, b1i, lane);
        } else {
            in_wgp_warp_merge_top32(top0_v, top0_id, b0v, b0i, lane);
        }
    }

    in_wgp_block_merge_8warps<Top64>(top0_v, top0_id, top1_v, top1_id, s_val, s_id, wave, lane);
    if (wave == 0u) {
        s_val[lane] = top0_v;
        s_id[lane] = top0_id;
        if constexpr (Top64) {
            s_val[32u + lane] = top1_v;
            s_id[32u + lane] = top1_id;
        }
    }
    if (tid == 0u) {
        uint32_t inv = 0u;
        for (uint32_t p = 0u; p < parts; ++p) inv |= part_invalid[p];
        s_any_inv = inv;
    }
    __syncthreads();
    return in_wgp_finalize_topk_gumbel_wgp(
        s_val, s_id, s_take, s_wval, s_wid, &s_eff_k, &s_chosen,
        top_k, s_any_inv, temperature, top_p, min_p, seed, sample_index);
}

#endif

}
