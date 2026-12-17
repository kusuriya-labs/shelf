#pragma once

#include <cstdint>
#include <span>
#include <string_view>

namespace shelf::runtime {

enum class SpecBudgetPolicy : uint8_t {
    Auto,
    Concentrate,
    Balanced,
};

enum class SpecEngineKind : uint8_t {
    Mtp,
    DFlash2,
    DFly2,
};

struct SpecSessionBudgetState {
    double acc_ema = 0.80;
    uint64_t spec_rounds = 0u;
    bool was_active = false;
    uint32_t active_streak = 0u;
    uint32_t idle_streak = 0u;
    double ema_alpha = 0.25;

    void reset(double initial_ema = 0.80) noexcept {
        acc_ema = initial_ema;
        spec_rounds = 0u;
        was_active = false;
        active_streak = 0u;
        idle_streak = 0u;
    }

    void observe_round(uint32_t accepted_drafts, uint32_t verified_drafts) noexcept {
        if (verified_drafts > 0u) {
            const uint32_t clamped =
                accepted_drafts <= verified_drafts ? accepted_drafts : verified_drafts;
            const double rate =
                static_cast<double>(clamped) / static_cast<double>(verified_drafts);
            acc_ema = spec_rounds == 0u ? rate : acc_ema + ema_alpha * (rate - acc_ema);
            ++spec_rounds;
            active_streak = was_active ? (active_streak + 1u) : 1u;
            idle_streak = 0u;
            was_active = true;
        } else {
            idle_streak = was_active ? 1u : (idle_streak + 1u);
            active_streak = 0u;
            was_active = false;
        }
    }
};

struct SpecBudgetSession {
    uint32_t desired_k = 0u;
    uint32_t min_useful_k = 1u;
    double acc_ema = 0.80;
    bool has_acc_sample = false;
    bool was_active = false;
    uint32_t active_streak = 0u;
    uint32_t idle_streak = 0u;
    bool eligible = true;
    uint64_t order_key = 0u;
};

struct SpecBudgetConfig {
    uint32_t verify_row_budget = 0u;
    uint32_t reserved_rows = 0u;
    SpecBudgetPolicy policy = SpecBudgetPolicy::Auto;
    SpecEngineKind engine = SpecEngineKind::Mtp;
    double default_acc_ema = 0.80;
    double stickiness_bonus = 0.12;
    uint32_t fairness_quantum = 16u;
    double aging_per_round = 0.005;
    double max_aging_bonus = 0.20;
    bool auto_ar_fallback = false;
};

struct SpecBudgetPlan {
    SpecBudgetPolicy resolved_policy = SpecBudgetPolicy::Concentrate;
    uint32_t effective_budget = 0u;
    uint64_t total_rows = 0u;
    uint32_t speculating_sessions = 0u;
};

const char* spec_budget_policy_name(SpecBudgetPolicy policy) noexcept;

bool parse_spec_budget_policy(std::string_view raw, SpecBudgetPolicy& out) noexcept;

bool spec_auto_ar_fallback_triggered(
    uint32_t active_sessions,
    uint32_t effective_budget,
    SpecEngineKind engine = SpecEngineKind::Mtp) noexcept;

uint32_t default_mtp_auto_verify_budget(
    uint32_t model_verify_row_budget,
    uint32_t tp_size,
    uint32_t ep_size,
    uint32_t pp_size,
    bool serial_verify) noexcept;

uint32_t default_dflash2_auto_verify_budget(
    uint32_t hw_verify_row_budget,
    uint32_t max_batch_rows) noexcept;

uint32_t effective_dflash2_verify_budget(
    uint32_t hw_verify_row_budget,
    uint32_t max_batch_rows,
    uint32_t requested_rows) noexcept;

uint32_t default_dfly2_auto_verify_budget(uint32_t hw_cap) noexcept;

SpecBudgetPolicy resolve_spec_budget_policy(
    SpecBudgetPolicy requested,
    SpecEngineKind engine,
    uint32_t eligible_sessions,
    uint32_t extra_budget,
    uint32_t min_useful_k) noexcept;

double spec_session_priority_score(
    const SpecBudgetSession& session,
    const SpecBudgetConfig& config) noexcept;

SpecBudgetPlan allocate_spec_draft_budget(
    std::span<const SpecBudgetSession> sessions,
    const SpecBudgetConfig& config,
    std::span<uint32_t> out_drafts);

}
