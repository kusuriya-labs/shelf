#pragma once

#include <shelf/components/spec/speculative_budget.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::runtime {

struct SpecDynKPolicy {
    bool enabled = true;
    std::uint32_t max_drafts = 3u;
    std::uint32_t verify_row_budget = 12u;
    float margin_stop_threshold = 0.50f;
    float min_acc_ema_for_full_k = 0.35f;
    float min_acc_ema_for_any_k = 0.08f;
    std::uint32_t min_rounds_for_k_scale = 4u;
    std::uint32_t min_rounds_for_k0_fallback = 8u;
    std::uint32_t k0_probe_interval = 0u;
    SpecBudgetPolicy budget_policy = SpecBudgetPolicy::Auto;
};

struct SpecDynKPlan {
    std::vector<std::uint32_t> per_session_k;
    SpecBudgetPlan budget_plan{};
    bool ar_fallback = false;
};

std::uint32_t spec_draft_k_cap(
    std::uint32_t session_count,
    std::uint32_t max_batch_rows) noexcept;

SpecDynKPlan plan_session_dyn_k(
    std::span<const SpecSessionBudgetState> sessions,
    const SpecDynKPolicy& policy,
    std::uint32_t max_batch_rows,
    std::uint32_t max_batch_rows_cap,
    std::uint32_t max_depth_cap,
    SpecEngineKind engine = SpecEngineKind::Mtp);

bool should_early_stop_draft_margin(
    std::uint32_t completed_drafts,
    std::uint32_t planned_k,
    float top1_minus_top2_margin,
    const SpecDynKPolicy& policy) noexcept;

void merge_tp_top2(
    std::span<const float> vals0,
    std::span<const std::int32_t> ids0,
    std::span<const float> vals1,
    std::span<const std::int32_t> ids1,
    float& out_v0,
    std::int32_t& out_id0,
    float& out_v1,
    std::int32_t& out_id1) noexcept;

struct AdaptiveDraftKThresholds {
    int min_draft_tokens = 0;
    int min_configured_draft_tokens = 2;
    int max_draft_tokens = 5;
};

int select_adaptive_draft_k(
    int current_k,
    double acc_ema,
    int batch_size,
    int ar_min,
    const AdaptiveDraftKThresholds& limits = {}) noexcept;

struct AdaptiveDraftKState {
    int current_k = 4;
    int min_switch_interval = 8;
    int ar_probe_interval = 16;
    float ema_alpha = 0.25f;
    double acc_ema = 0.0;
    std::size_t rounds = 0u;
    std::size_t rounds_since_switch = 0u;
    std::size_t ar_steps_since_switch = 0u;
    std::size_t switches = 0u;
    int suspended_k = -1;
    bool probing = false;
    AdaptiveDraftKThresholds limits{};

    void reset(int initial_k) noexcept;
    int prepare(int batch_size, bool adaptive, int ar_min) noexcept;
    void start_probe() noexcept;
    int observe(double accepted_per_lane, int batch_size, bool adaptive, int ar_min) noexcept;
    int observe_ar(int batch_size, bool adaptive, int ar_min) noexcept;
};

}
