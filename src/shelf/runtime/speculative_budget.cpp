#include <shelf/runtime/speculative_budget.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace shelf::runtime {
namespace {

constexpr std::size_t kInlineOrderCapacity = 128u;

double clamp_unit(double value, double fallback) noexcept {
    if (!std::isfinite(value)) return fallback;
    if (value < 0.0) return 0.0;
    if (value > 1.0) return 1.0;
    return value;
}

template <typename IndexSpan>
void allocate_concentrate(
    std::span<const SpecBudgetSession> sessions,
    IndexSpan order,
    uint32_t extra_budget,
    std::span<uint32_t> out_drafts) noexcept {
    uint32_t rem = extra_budget;
    for (uint32_t idx : order) {
        if (rem == 0u) break;
        const SpecBudgetSession& s = sessions[idx];
        const uint32_t min_k = std::min(s.desired_k, std::max(1u, s.min_useful_k));
        if (rem < min_k) continue;
        const uint32_t take = std::min(s.desired_k, rem);
        out_drafts[idx] = take;
        rem -= take;
    }
}

template <typename IndexSpan>
void allocate_balanced(
    std::span<const SpecBudgetSession> sessions,
    IndexSpan order,
    uint32_t extra_budget,
    std::span<uint32_t> out_drafts) noexcept {
    uint32_t rem = extra_budget;
    while (rem > 0u) {
        uint32_t needy = 0u;
        for (uint32_t idx : order) {
            if (out_drafts[idx] < sessions[idx].desired_k) ++needy;
        }
        if (needy == 0u) break;
        const uint32_t share = rem / needy;
        if (share == 0u) {
            for (uint32_t idx : order) {
                if (rem == 0u) break;
                if (out_drafts[idx] < sessions[idx].desired_k) {
                    ++out_drafts[idx];
                    --rem;
                }
            }
            break;
        }
        for (uint32_t idx : order) {
            const uint32_t cap = sessions[idx].desired_k - out_drafts[idx];
            const uint32_t add = std::min(cap, share);
            out_drafts[idx] += add;
            rem -= add;
        }
    }
}

}

const char* spec_budget_policy_name(SpecBudgetPolicy policy) noexcept {
    switch (policy) {
        case SpecBudgetPolicy::Auto: return "auto";
        case SpecBudgetPolicy::Concentrate: return "concentrate";
        case SpecBudgetPolicy::Balanced: return "balanced";
    }
    return "auto";
}

bool parse_spec_budget_policy(std::string_view raw, SpecBudgetPolicy& out) noexcept {
    if (raw == "auto") {
        out = SpecBudgetPolicy::Auto;
        return true;
    }
    if (raw == "concentrate") {
        out = SpecBudgetPolicy::Concentrate;
        return true;
    }
    if (raw == "balanced") {
        out = SpecBudgetPolicy::Balanced;
        return true;
    }
    return false;
}

bool spec_auto_ar_fallback_triggered(
    uint32_t active_sessions,
    uint32_t effective_budget,
    SpecEngineKind engine) noexcept {
    if (active_sessions == 0u || effective_budget == 0u) return false;
    const uint64_t min_rows = engine == SpecEngineKind::DFlash2 ? 3ull : 2ull;
    return static_cast<uint64_t>(effective_budget) <
           min_rows * static_cast<uint64_t>(active_sessions);
}

uint32_t default_mtp_auto_verify_budget(
    uint32_t model_verify_row_budget,
    uint32_t tp_size,
    uint32_t ep_size,
    uint32_t pp_size,
    bool serial_verify) noexcept {
    if (serial_verify || pp_size != 1u) return 0u;
    const bool valid_tp = tp_size == 1u || tp_size == 2u || tp_size == 4u;
    const bool valid_ep = ep_size == 1u || ep_size == 2u || ep_size == 4u;
    if (!valid_tp || !valid_ep || tp_size * ep_size > 4u) return 0u;
    return model_verify_row_budget >= 64u ? model_verify_row_budget : 0u;
}

uint32_t default_dflash2_auto_verify_budget(
    uint32_t hw_verify_row_budget,
    uint32_t max_batch_rows) noexcept {
    if (hw_verify_row_budget == 0u || max_batch_rows == 0u) return 0u;
    return std::min(hw_verify_row_budget, max_batch_rows);
}

uint32_t effective_dflash2_verify_budget(
    uint32_t hw_verify_row_budget,
    uint32_t max_batch_rows,
    uint32_t requested_rows) noexcept {
    const uint32_t automatic = default_dflash2_auto_verify_budget(hw_verify_row_budget, max_batch_rows);
    if (requested_rows == 0u) return automatic;
    return std::min(requested_rows, hw_verify_row_budget == 0u ? max_batch_rows : automatic);
}

uint32_t default_dfly2_auto_verify_budget(uint32_t hw_cap) noexcept {
    return hw_cap;
}

SpecBudgetPolicy resolve_spec_budget_policy(
    SpecBudgetPolicy requested,
    SpecEngineKind engine,
    uint32_t eligible_sessions,
    uint32_t extra_budget,
    uint32_t min_useful_k) noexcept {
    if (requested != SpecBudgetPolicy::Auto) return requested;
    if (eligible_sessions == 0u) return SpecBudgetPolicy::Balanced;
    const uint32_t required = engine == SpecEngineKind::DFly2
        ? std::max(1u, min_useful_k)
        : 1u;
    return (extra_budget / eligible_sessions) >= required
               ? SpecBudgetPolicy::Balanced
               : SpecBudgetPolicy::Concentrate;
}

double spec_session_priority_score(
    const SpecBudgetSession& session,
    const SpecBudgetConfig& config) noexcept {
    const double fallback = clamp_unit(config.default_acc_ema, 0.80);
    double score = session.has_acc_sample ? clamp_unit(session.acc_ema, fallback) : fallback;
    if (session.was_active) {
        if (config.fairness_quantum == 0u || session.active_streak < config.fairness_quantum) {
            if (std::isfinite(config.stickiness_bonus) && config.stickiness_bonus > 0.0) {
                score += config.stickiness_bonus;
            }
        }
    } else if (session.idle_streak > 0u) {
        if (std::isfinite(config.aging_per_round) && config.aging_per_round > 0.0 &&
            std::isfinite(config.max_aging_bonus) && config.max_aging_bonus > 0.0) {
            const double bonus =
                static_cast<double>(session.idle_streak) * config.aging_per_round;
            score += std::min(config.max_aging_bonus, bonus);
        }
    }
    return score;
}

SpecBudgetPlan allocate_spec_draft_budget(
    std::span<const SpecBudgetSession> sessions,
    const SpecBudgetConfig& config,
    std::span<uint32_t> out_drafts) {
    SpecBudgetPlan plan{};
    const std::size_t n = std::min(sessions.size(), out_drafts.size());
    for (std::size_t i = 0u; i < out_drafts.size(); ++i) out_drafts[i] = 0u;
    if (n == 0u) {
        plan.resolved_policy = resolve_spec_budget_policy(
            config.policy, config.engine, 0u, 0u, 1u);
        return plan;
    }

    if (n > UINT32_MAX) throw std::length_error("too many speculative sessions");
    const uint32_t active_count = static_cast<uint32_t>(n);
    uint64_t total_desired = 0u;
    uint32_t eligible_count = 0u;
    uint32_t max_min_useful = 1u;
    for (std::size_t i = 0u; i < n; ++i) {
        const SpecBudgetSession& s = sessions[i];
        if (!s.eligible || s.desired_k == 0u) continue;
        total_desired += s.desired_k;
        ++eligible_count;
        const uint32_t eff_min = std::min(s.desired_k, std::max(1u, s.min_useful_k));
        if (eff_min > max_min_useful) max_min_useful = eff_min;
    }

    if (config.verify_row_budget == 0u) {
        plan.resolved_policy = resolve_spec_budget_policy(
            config.policy, config.engine, eligible_count, UINT32_MAX, max_min_useful);
        uint64_t rows = active_count;
        for (std::size_t i = 0u; i < n; ++i) {
            if (!sessions[i].eligible || sessions[i].desired_k == 0u) continue;
            out_drafts[i] = sessions[i].desired_k;
            rows += out_drafts[i];
            ++plan.speculating_sessions;
        }
        plan.total_rows = rows;
        return plan;
    }

    const uint32_t budget = config.verify_row_budget > config.reserved_rows
        ? (config.verify_row_budget - config.reserved_rows)
        : 0u;
    plan.effective_budget = budget;
    if (budget <= active_count || eligible_count == 0u ||
        (config.auto_ar_fallback &&
         spec_auto_ar_fallback_triggered(active_count, budget, config.engine))) {
        plan.resolved_policy = resolve_spec_budget_policy(
            config.policy, config.engine, eligible_count, 0u, max_min_useful);
        plan.total_rows = active_count;
        return plan;
    }

    const uint32_t extra_budget = budget - active_count;
    plan.resolved_policy = resolve_spec_budget_policy(
        config.policy, config.engine, eligible_count, extra_budget, max_min_useful);

    if (total_desired <= extra_budget) {
        uint32_t rows = active_count;
        for (std::size_t i = 0u; i < n; ++i) {
            if (!sessions[i].eligible || sessions[i].desired_k == 0u) continue;
            out_drafts[i] = sessions[i].desired_k;
            rows += out_drafts[i];
            ++plan.speculating_sessions;
        }
        plan.total_rows = rows;
        return plan;
    }

    auto dispatch = [&](std::span<uint32_t> order, std::span<double> scores) noexcept {
        std::size_t count = 0u;
        for (std::size_t i = 0u; i < n; ++i) {
            if (!sessions[i].eligible || sessions[i].desired_k == 0u) continue;
            order[count] = static_cast<uint32_t>(i);
            scores[i] = spec_session_priority_score(sessions[i], config);
            ++count;
        }
        auto active_order = order.first(count);
        std::sort(active_order.begin(), active_order.end(),
                  [&](uint32_t a, uint32_t b) {
                      if (scores[a] != scores[b]) return scores[a] > scores[b];
                      if (sessions[a].order_key != sessions[b].order_key) {
                          return sessions[a].order_key < sessions[b].order_key;
                      }
                      return a < b;
                  });
        if (plan.resolved_policy == SpecBudgetPolicy::Concentrate) {
            allocate_concentrate(sessions, active_order, extra_budget, out_drafts);
        } else {
            allocate_balanced(sessions, active_order, extra_budget, out_drafts);
        }
    };

    if (n <= kInlineOrderCapacity) {
        std::array<uint32_t, kInlineOrderCapacity> order_buf{};
        std::array<double, kInlineOrderCapacity> score_buf{};
        dispatch(std::span<uint32_t>(order_buf.data(), n),
                 std::span<double>(score_buf.data(), n));
    } else {
        std::vector<uint32_t> order_buf(n, 0u);
        std::vector<double> score_buf(n, 0.0);
        dispatch(order_buf, score_buf);
    }

    uint32_t rows = active_count;
    for (std::size_t i = 0u; i < n; ++i) {
        if (out_drafts[i] > 0u) {
            rows += out_drafts[i];
            ++plan.speculating_sessions;
        }
    }
    plan.total_rows = rows;
    return plan;
}

}
