#pragma once

#include <shelf/runtime/dflash2/dflash2_config.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace shelf::runtime {

constexpr uint32_t kDFlash2AdaptiveInitialK = 4u;
constexpr uint32_t kDFlash2AdaptiveSwitchInterval = 4u;
constexpr double kDFlash2AdaptiveEmaAlpha = 0.12;
constexpr double kDFlash2AdaptiveHysteresis = 0.04;
constexpr double kDFlash2AdaptiveArEnterHysteresisSingle = 0.12;
constexpr double kDFlash2AdaptiveArEnterHysteresisBatch = 0.28;
constexpr uint32_t kDFlash2AdaptiveArEnterStreakSingle = 2u;
constexpr uint32_t kDFlash2AdaptiveArEnterStreakBatch = 3u;
constexpr uint32_t kDFlash2AdaptiveArProbeInitial = 12u;
constexpr uint32_t kDFlash2AdaptiveArProbeMax = 32u;
constexpr double kDFlash2AdaptivePhaseDecay = 0.5;
constexpr double kDFlash2AdaptiveProbeStaleWeight = 0.25;

struct DFlash2AdaptiveCostProfile {
    struct CostKnot {
        double c;
        double ar_ms;
        double spec_base_ms;
        double spec_slope_ms;
    };
    uint32_t initial_k = kDFlash2AdaptiveInitialK;
    uint32_t cap_c2 = 3u;
    uint32_t cap_c3_to_4 = 3u;
    uint32_t cap_c5_plus = 2u;
    CostKnot knots[5] = {
        {1.0,  7.17,  9.90, 0.60},
        {2.0,  8.52, 11.30, 1.18},
        {4.0, 10.85, 14.85, 2.01},
        {8.0, 14.24, 17.30, 3.88},
        {16.0, 20.04, 19.25, 7.76},
    };
};

struct DFlash2AdaptiveController {
    uint32_t configured_drafts;
    uint32_t current_k;
    uint32_t min_switch_interval;
    double ema_alpha;
    DFlash2AdaptiveCostProfile cost_profile{};
    double acc_ema = 0.0;
    double mle_num_ema = 0.0;
    double mle_den_ema = 0.0;
    uint64_t rounds = 0;
    uint64_t rounds_since_switch = 0;
    uint64_t switches = 0;
    uint32_t ar_low_streak = 0;
    uint32_t ar_probe_interval = kDFlash2AdaptiveArProbeInitial;
    uint32_t ar_probe_countdown = kDFlash2AdaptiveArProbeInitial;
    bool ar_probe_pending = false;
    uint64_t probe_rounds = 0;

    explicit DFlash2AdaptiveController(uint32_t drafts = kDFlash2AdaptiveInitialK,
                                       uint32_t interval = kDFlash2AdaptiveSwitchInterval,
                                       double alpha = kDFlash2AdaptiveEmaAlpha)
        : configured_drafts(drafts), current_k(std::min(drafts, kDFlash2AdaptiveInitialK)),
          min_switch_interval(interval), ema_alpha(alpha) {
        if (drafts >= kMaxBlockSize) {
            throw std::invalid_argument("DFlash2 adaptive K exceeds the block size");
        }
        if (interval == 0u || !std::isfinite(alpha) || alpha <= 0.0 || alpha > 1.0) {
            throw std::invalid_argument("DFlash2 adaptive K interval or EMA alpha is invalid");
        }
    }

    void set_cost_profile(const DFlash2AdaptiveCostProfile& profile) noexcept {
        cost_profile = profile;
        if (rounds == 0u) {
            current_k = std::min(configured_drafts, profile.initial_k);
        }
    }

    static double clamp_prob(double value) noexcept {
        if (!std::isfinite(value) || value <= 0.0) return 0.0;
        if (value >= 1.0) return 1.0;
        return value;
    }

    static uint32_t verify_budget_draft_cap(uint32_t batch_size, uint32_t verify_row_budget) noexcept {
        if (verify_row_budget == 0u || batch_size == 0u) return UINT32_MAX;
        const uint32_t per_req_rows = verify_row_budget / batch_size;
        return per_req_rows > 1u ? (per_req_rows - 1u) : 0u;
    }

    static uint32_t concurrency_draft_cap_with(
        uint32_t batch_size, uint32_t configured_drafts,
        const DFlash2AdaptiveCostProfile& profile) noexcept {
        if (configured_drafts == 0u) return 0u;
        if (batch_size <= 1u) return configured_drafts;
        if (batch_size == 2u) return std::min(configured_drafts, profile.cap_c2);
        if (batch_size <= 4u) return std::min(configured_drafts, profile.cap_c3_to_4);
        return std::min(configured_drafts, profile.cap_c5_plus);
    }

    static uint32_t concurrency_draft_cap(uint32_t batch_size, uint32_t configured_drafts) noexcept {
        static constexpr DFlash2AdaptiveCostProfile kDefault{};
        return concurrency_draft_cap_with(batch_size, configured_drafts, kDefault);
    }

    static double round_cost_ms_with(
        uint32_t batch_size, uint32_t k,
        const DFlash2AdaptiveCostProfile& profile) noexcept {
        const auto& kKnots = profile.knots;
        const double c = static_cast<double>(batch_size == 0u ? 1u : batch_size);
        double ar_ms = kKnots[0].ar_ms;
        double base_ms = kKnots[0].spec_base_ms;
        double slope_ms = kKnots[0].spec_slope_ms;
        if (c >= kKnots[4].c) {
            const double t = (c - kKnots[4].c) / (kKnots[4].c - kKnots[3].c);
            ar_ms = kKnots[4].ar_ms + t * (kKnots[4].ar_ms - kKnots[3].ar_ms);
            base_ms = kKnots[4].spec_base_ms +
                      t * (kKnots[4].spec_base_ms - kKnots[3].spec_base_ms);
            slope_ms = kKnots[4].spec_slope_ms +
                       t * (kKnots[4].spec_slope_ms - kKnots[3].spec_slope_ms);
        } else if (c > kKnots[0].c) {
            for (std::size_t i = 0u; i + 1u < 5u; ++i) {
                if (c <= kKnots[i + 1u].c) {
                    const double t = (c - kKnots[i].c) / (kKnots[i + 1u].c - kKnots[i].c);
                    ar_ms = kKnots[i].ar_ms + t * (kKnots[i + 1u].ar_ms - kKnots[i].ar_ms);
                    base_ms = kKnots[i].spec_base_ms +
                              t * (kKnots[i + 1u].spec_base_ms - kKnots[i].spec_base_ms);
                    slope_ms = kKnots[i].spec_slope_ms +
                               t * (kKnots[i + 1u].spec_slope_ms - kKnots[i].spec_slope_ms);
                    break;
                }
            }
        }
        return k == 0u ? ar_ms : (base_ms + slope_ms * static_cast<double>(k));
    }

    static double round_cost_ms(uint32_t batch_size, uint32_t k) noexcept {
        static constexpr DFlash2AdaptiveCostProfile kDefault{};
        return round_cost_ms_with(batch_size, k, kDefault);
    }

    static double expected_tokens(double p, uint32_t k) noexcept {
        const double cp = clamp_prob(p);
        double total = 1.0;
        double pj = cp;
        for (uint32_t j = 0u; j < k; ++j) {
            total += pj;
            pj *= cp;
        }
        return total;
    }

    uint32_t min_spec_k() const noexcept {
        return std::min(configured_drafts, 2u);
    }

    uint32_t ceiling(uint32_t batch_size, uint32_t verify_row_budget = 0u) const noexcept {
        if (batch_size == 0u || configured_drafts == 0u) return 0u;
        const uint32_t base = concurrency_draft_cap_with(batch_size, configured_drafts, cost_profile);
        const uint32_t raw = std::min(base, verify_budget_draft_cap(batch_size, verify_row_budget));
        const uint32_t min_k = min_spec_k();
        return raw < min_k ? 0u : raw;
    }

    uint32_t optimal_k(double p, uint32_t batch_size, uint32_t verify_row_budget = 0u) const noexcept {
        const uint32_t cap = ceiling(batch_size, verify_row_budget);
        if (cap == 0u) return 0u;
        const uint32_t min_k = min_spec_k();
        uint32_t best_k = 0u;
        double best_score = expected_tokens(p, 0u) / round_cost_ms_with(batch_size, 0u, cost_profile);
        for (uint32_t k = min_k; k <= cap; ++k) {
            if (verify_row_budget != 0u && batch_size != 0u &&
                static_cast<uint64_t>(batch_size) * (static_cast<uint64_t>(k) + 1ull) >
                    static_cast<uint64_t>(verify_row_budget)) {
                break;
            }
            const double score = expected_tokens(p, k) / round_cost_ms_with(batch_size, k, cost_profile);
            if (score > best_score) {
                best_score = score;
                best_k = k;
            }
        }
        return best_k;
    }

    uint32_t apply_batch_limit(uint32_t batch_size, uint32_t verify_row_budget = 0u) noexcept {
        const uint32_t cap = ceiling(batch_size, verify_row_budget);
        if (cap == 0u) return 0u;
        if (current_k == 0u) {
            return ar_probe_pending ? std::min(cap, min_spec_k()) : 0u;
        }
        if (current_k > cap) {
            set_k(cap);
        }
        return current_k;
    }

    double expected_rate(bool stochastic) const noexcept {
        return rounds == 0u ? (stochastic ? 0.78 : 0.90) : acc_ema;
    }

    void observe_fixed(uint32_t accepted, uint32_t verified) noexcept {
        if (verified == 0u || accepted > verified) return;
        const double num = static_cast<double>(accepted);
        const double den = static_cast<double>(accepted + (accepted < verified ? 1u : 0u));
        update_mle_ema(num, den);
        ++rounds;
    }

    void on_phase_boundary() noexcept {
        ar_low_streak = 0u;
        if (mle_den_ema > 0.0) {
            const double next_den = mle_den_ema * kDFlash2AdaptivePhaseDecay;
            if (!std::isfinite(next_den) || next_den < 1e-6) {
                mle_num_ema = 0.0;
                mle_den_ema = 0.0;
                acc_ema = 0.0;
            } else {
                mle_num_ema *= kDFlash2AdaptivePhaseDecay;
                mle_den_ema = next_den;
                acc_ema = compute_p_hat();
            }
        }
        const uint32_t fast_dwell = min_switch_interval > 2u ? (min_switch_interval - 2u) : 0u;
        if (rounds_since_switch < fast_dwell) {
            rounds_since_switch = fast_dwell;
        }
        if (current_k == 0u) {
            ar_probe_interval = kDFlash2AdaptiveArProbeInitial;
            ar_probe_countdown = 0u;
            ar_probe_pending = true;
        }
    }

    void observe(uint32_t accepted, uint32_t verified, bool used_ngram, uint32_t batch_size,
                 uint32_t verify_row_budget = 0u) noexcept {
        if (used_ngram || batch_size == 0u || accepted > verified || configured_drafts == 0u) return;
        const uint32_t cap = ceiling(batch_size, verify_row_budget);
        if (verified == 0u) {
            if (current_k == 0u && cap > 0u && !ar_probe_pending) {
                if (ar_probe_countdown > 0u) --ar_probe_countdown;
                if (ar_probe_countdown == 0u) ar_probe_pending = true;
            }
            return;
        }
        const double num = static_cast<double>(accepted);
        const double den = static_cast<double>(accepted + (accepted < verified ? 1u : 0u));
        const uint32_t min_k = min_spec_k();

        if (current_k == 0u && ar_probe_pending) {
            ar_probe_pending = false;
            if (mle_den_ema > 0.0 && std::isfinite(mle_den_ema) && std::isfinite(mle_num_ema)) {
                mle_num_ema = mle_num_ema * kDFlash2AdaptiveProbeStaleWeight + num;
                mle_den_ema = mle_den_ema * kDFlash2AdaptiveProbeStaleWeight + den;
            } else {
                mle_num_ema = num;
                mle_den_ema = den;
            }
            acc_ema = compute_p_hat();
            ++rounds;
            ++probe_rounds;
            const uint32_t best_k = optimal_k(acc_ema, batch_size, verify_row_budget);
            if (best_k > 0u) {
                ar_probe_interval = kDFlash2AdaptiveArProbeInitial;
                ar_probe_countdown = ar_probe_interval;
                set_k(best_k);
            } else if (accepted > 0u && cap >= min_k) {
                ar_probe_interval = kDFlash2AdaptiveArProbeInitial;
                ar_probe_countdown = ar_probe_interval;
                set_k(min_k);
            } else {
                ar_probe_interval = std::min(ar_probe_interval * 2u, kDFlash2AdaptiveArProbeMax);
                ar_probe_countdown = ar_probe_interval;
            }
            return;
        }

        update_mle_ema(num, den);
        ++rounds;
        if (cap == 0u) return;
        if (++rounds_since_switch < min_switch_interval) return;

        uint32_t best_k = optimal_k(acc_ema, batch_size, verify_row_budget);
        const bool step_toward_ar = best_k == 0u && current_k > min_k;
        if (step_toward_ar) best_k = min_k;
        if (best_k != 0u) {
            ar_low_streak = 0u;
        }
        if (best_k == current_k) return;

        if (current_k <= cap && (current_k == 0u || current_k >= min_k)) {
            const double cur_score =
                expected_tokens(acc_ema, current_k) / round_cost_ms_with(batch_size, current_k, cost_profile);
            const double best_score =
                expected_tokens(acc_ema, best_k) / round_cost_ms_with(batch_size, best_k, cost_profile);
            const double ar_margin = batch_size >= 2u ? kDFlash2AdaptiveArEnterHysteresisBatch
                                                      : kDFlash2AdaptiveArEnterHysteresisSingle;
            const double margin = best_k == 0u ? ar_margin : kDFlash2AdaptiveHysteresis;
            const bool ar_dominates = step_toward_ar &&
                1.0 / round_cost_ms_with(batch_size, 0u, cost_profile) >
                    std::max(cur_score, best_score) * (1.0 + ar_margin);
            if (!ar_dominates && best_score <= cur_score * (1.0 + margin)) {
                if (best_k == 0u) ar_low_streak = 0u;
                return;
            }
        }
        if (best_k == 0u) {
            ++ar_low_streak;
            const uint32_t required_streak = batch_size >= 2u
                ? kDFlash2AdaptiveArEnterStreakBatch
                : kDFlash2AdaptiveArEnterStreakSingle;
            if (ar_low_streak < required_streak) {
                rounds_since_switch = 0u;
                return;
            }
            ar_probe_interval = kDFlash2AdaptiveArProbeInitial;
            ar_probe_countdown = ar_probe_interval;
            ar_probe_pending = false;
        }
        set_k(best_k);
    }

private:
    double compute_p_hat() const noexcept {
        if (!std::isfinite(mle_num_ema) || !std::isfinite(mle_den_ema) || mle_den_ema <= 0.0) {
            return 0.0;
        }
        return clamp_prob(mle_num_ema / mle_den_ema);
    }

    void update_mle_ema(double num, double den) noexcept {
        if (mle_den_ema <= 0.0 || !std::isfinite(mle_den_ema) || !std::isfinite(mle_num_ema)) {
            mle_num_ema = num;
            mle_den_ema = den;
        } else {
            mle_num_ema += ema_alpha * (num - mle_num_ema);
            mle_den_ema += ema_alpha * (den - mle_den_ema);
        }
        acc_ema = compute_p_hat();
    }

    void set_k(uint32_t k) noexcept {
        if (current_k == k) return;
        current_k = k;
        rounds_since_switch = 0;
        ar_low_streak = 0u;
        ++switches;
    }
};

}
