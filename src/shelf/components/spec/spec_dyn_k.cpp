#include <shelf/components/spec/spec_dyn_k.h>

#include <algorithm>
#include <cmath>
#include <limits>

namespace shelf::runtime {

std::uint32_t spec_draft_k_cap(
    std::uint32_t session_count,
    std::uint32_t max_batch_rows) noexcept {
    if (session_count == 0u || max_batch_rows == 0u) return 0u;
    const std::uint32_t rows_per_session = max_batch_rows / session_count;
    return rows_per_session > 0u ? rows_per_session - 1u : 0u;
}

SpecDynKPlan plan_session_dyn_k(
    std::span<const SpecSessionBudgetState> sessions,
    const SpecDynKPolicy& policy,
    std::uint32_t max_batch_rows,
    std::uint32_t max_batch_rows_cap,
    std::uint32_t max_depth_cap,
    SpecEngineKind engine) {
    SpecDynKPlan out{};
    out.per_session_k.assign(sessions.size(), 0u);
    if (sessions.empty()) return out;
    if (policy.max_drafts == 0u) {
        out.ar_fallback = true;
        out.budget_plan.total_rows = static_cast<std::uint32_t>(sessions.size());
        return out;
    }
    const std::uint32_t row_limit = std::min(max_batch_rows, max_batch_rows_cap);
    if (row_limit == 0u || sessions.size() > row_limit) {
        out.ar_fallback = true;
        out.budget_plan.total_rows = sessions.size();
        return out;
    }
    std::uint32_t cap = std::min(policy.max_drafts, max_depth_cap);
    cap = std::min(cap, spec_draft_k_cap(
        static_cast<std::uint32_t>(sessions.size()), row_limit));
    if (!policy.enabled) {
        const bool no_verify_rows = cap == 0u;
        std::fill(out.per_session_k.begin(), out.per_session_k.end(), cap);
        out.ar_fallback = no_verify_rows;
        out.budget_plan.effective_budget = no_verify_rows
            ? 0u
            : static_cast<std::uint32_t>(sessions.size()) * (cap + 1u);
        out.budget_plan.total_rows = no_verify_rows
            ? static_cast<std::uint32_t>(sessions.size())
            : out.budget_plan.effective_budget;
        out.budget_plan.speculating_sessions = no_verify_rows
            ? 0u
            : static_cast<std::uint32_t>(sessions.size());
        return out;
    }

    std::vector<SpecBudgetSession> reqs(sessions.size());
    for (std::size_t i = 0u; i < sessions.size(); ++i) {
        const auto& s = sessions[i];
        std::uint32_t desired = cap;
        if (s.spec_rounds >= policy.min_rounds_for_k0_fallback &&
            s.acc_ema < static_cast<double>(policy.min_acc_ema_for_any_k)) {
            if (policy.k0_probe_interval > 0u && s.idle_streak >= policy.k0_probe_interval) {
                desired = std::min(cap, 1u);
            } else {
                desired = 0u;
            }
        } else if (s.spec_rounds >= policy.min_rounds_for_k_scale) {
            const double low_k1 = std::max(
                static_cast<double>(policy.min_acc_ema_for_any_k),
                static_cast<double>(policy.min_acc_ema_for_full_k) * 0.625);
            if (s.acc_ema < low_k1) {
                desired = std::min(cap, 1u);
            } else if (s.acc_ema < static_cast<double>(policy.min_acc_ema_for_full_k) && cap > 2u) {
                desired = 2u;
            }
        }
        reqs[i].desired_k = desired;
        reqs[i].min_useful_k = 1u;
        reqs[i].acc_ema = s.acc_ema;
        reqs[i].has_acc_sample = (s.spec_rounds > 0u);
        reqs[i].was_active = s.was_active;
        reqs[i].active_streak = s.active_streak;
        reqs[i].idle_streak = s.idle_streak;
        reqs[i].eligible = (desired > 0u);
        reqs[i].order_key = static_cast<std::uint64_t>(i);
    }

    SpecBudgetConfig bcfg{};
    bcfg.verify_row_budget = std::min(policy.verify_row_budget, row_limit);
    bcfg.policy = policy.budget_policy;
    bcfg.engine = engine;
    bcfg.auto_ar_fallback = true;

    out.ar_fallback = spec_auto_ar_fallback_triggered(
        static_cast<std::uint32_t>(sessions.size()),
        bcfg.verify_row_budget,
        engine);
    if (cap == 0u) out.ar_fallback = true;
    out.budget_plan = allocate_spec_draft_budget(reqs, bcfg, out.per_session_k);
    for (std::uint32_t& k : out.per_session_k) {
        if (k > cap) k = cap;
    }
    return out;
}

bool should_early_stop_draft_margin(
    std::uint32_t completed_drafts,
    std::uint32_t planned_k,
    float top1_minus_top2_margin,
    const SpecDynKPolicy& policy) noexcept {
    if (!policy.enabled || completed_drafts == 0u || completed_drafts >= planned_k) {
        return false;
    }
    if (!std::isfinite(top1_minus_top2_margin)) {
        return true;
    }
    const float scaled_thresh =
        policy.margin_stop_threshold * (1.0f + 0.50f * static_cast<float>(completed_drafts - 1u));
    return top1_minus_top2_margin < scaled_thresh;
}

void merge_tp_top2(
    std::span<const float> vals0,
    std::span<const std::int32_t> ids0,
    std::span<const float> vals1,
    std::span<const std::int32_t> ids1,
    float& out_v0,
    std::int32_t& out_id0,
    float& out_v1,
    std::int32_t& out_id1) noexcept {
    out_v0 = -std::numeric_limits<float>::infinity();
    out_id0 = -1;
    out_v1 = -std::numeric_limits<float>::infinity();
    out_id1 = -1;

    auto better = [](float va, std::int32_t ia, float vb, std::int32_t ib) {
        return (va > vb) || (va == vb && ia < ib);
    };
    auto insert = [&](float val, std::int32_t id) {
        if (id < 0) return;
        if (out_id0 < 0 || better(val, id, out_v0, out_id0)) {
            if (id != out_id0) {
                out_v1 = out_v0;
                out_id1 = out_id0;
            }
            out_v0 = val;
            out_id0 = id;
        } else if (id != out_id0 && (out_id1 < 0 || better(val, id, out_v1, out_id1))) {
            out_v1 = val;
            out_id1 = id;
        }
    };

    const std::size_t n = std::min({vals0.size(), ids0.size(), vals1.size(), ids1.size()});
    for (std::size_t r = 0u; r < n; ++r) {
        insert(vals0[r], ids0[r]);
        insert(vals1[r], ids1[r]);
    }
}

int select_adaptive_draft_k(
    int current_k,
    double acc_ema,
    int batch_size,
    int ar_min,
    const AdaptiveDraftKThresholds& limits) noexcept {
    if (ar_min > 0 && batch_size >= ar_min)
        return limits.min_draft_tokens;
    const bool large_batch = batch_size > 16;
    const bool high_batch = batch_size >= 16;
    const bool mid_batch = batch_size >= 8;
    const double up02 = high_batch ? 1.05 : (mid_batch ? 0.70 : 0.20);
    const double down02 = high_batch ? 0.85 : (mid_batch ? 0.55 : 0.10);
    if (current_k == 0)
        return acc_ema >= up02 ? limits.min_configured_draft_tokens : limits.min_draft_tokens;
    if (current_k <= limits.min_configured_draft_tokens && acc_ema < down02)
        return limits.min_draft_tokens;
    const double up23 = large_batch ? 1.50 : 0.90;
    const double down23 = large_batch ? 1.20 : 0.70;
    const double up34 = large_batch ? 2.55 : 1.95;
    const double down34 = large_batch ? 2.25 : 1.65;
    if (acc_ema < (current_k <= 2 ? up23 : down23))
        return 2;
    if (acc_ema < (current_k <= 3 ? up34 : down34))
        return 3;
    const double threshold45 = current_k <= 4 ? 3.35 : 3.05;
    const int target_k = (large_batch || acc_ema < threshold45) ? 4 : limits.max_draft_tokens;
    return std::min(current_k + 1, target_k);
}

void AdaptiveDraftKState::reset(int initial_k) noexcept {
    current_k = initial_k;
    acc_ema = 0.0;
    rounds = 0u;
    rounds_since_switch = 0u;
    ar_steps_since_switch = 0u;
    switches = 0u;
    suspended_k = -1;
    probing = false;
}

int AdaptiveDraftKState::prepare(int batch_size, bool adaptive, int ar_min) noexcept {
    if (adaptive && ar_min > 0 && batch_size >= ar_min) {
        if (suspended_k < 0) {
            suspended_k = current_k;
            switches += current_k != 0 ? 1u : 0u;
            current_k = 0;
        }
    } else if (suspended_k >= 0) {
        current_k = suspended_k;
        switches += current_k != 0 ? 1u : 0u;
        suspended_k = -1;
    }
    return current_k;
}

void AdaptiveDraftKState::start_probe() noexcept {
    current_k = limits.min_configured_draft_tokens;
    ++switches;
    rounds_since_switch = 0u;
    ar_steps_since_switch = 0u;
    probing = true;
}

int AdaptiveDraftKState::observe(double accepted_per_lane,
                                 int batch_size,
                                 bool adaptive,
                                 int ar_min) noexcept {
    if (rounds_since_switch == 0u)
        acc_ema = accepted_per_lane;
    else
        acc_ema += static_cast<double>(ema_alpha) * (accepted_per_lane - acc_ema);
    ++rounds;
    ++rounds_since_switch;
    if (!adaptive || rounds_since_switch < static_cast<std::size_t>(min_switch_interval))
        return current_k;
    int next_k = select_adaptive_draft_k(current_k, acc_ema, batch_size, ar_min, limits);
    if (probing) {
        if (select_adaptive_draft_k(0, acc_ema, batch_size, ar_min, limits) == 0)
            next_k = 0;
        probing = false;
    }
    if (next_k != current_k) {
        current_k = next_k;
        ++switches;
        rounds_since_switch = 0u;
        ar_steps_since_switch = 0u;
    }
    return current_k;
}

int AdaptiveDraftKState::observe_ar(int batch_size, bool adaptive, int ar_min) noexcept {
    if (!adaptive || current_k != limits.min_draft_tokens)
        return current_k;
    if (ar_min > 0 && batch_size >= ar_min) {
        ar_steps_since_switch = 0u;
        return limits.min_draft_tokens;
    }
    ++ar_steps_since_switch;
    if (ar_steps_since_switch >= static_cast<std::size_t>(ar_probe_interval))
        start_probe();
    return current_k;
}

}
