#include <shelf/runtime/speculative_budget.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace rt = shelf::runtime;

static int g_failures = 0;

static void check(bool condition, const char* name) {
    if (!condition) {
        std::printf("FAIL %s\n", name);
        ++g_failures;
    }
}

static void test_policy_parsing() {
    rt::SpecBudgetPolicy p = rt::SpecBudgetPolicy::Concentrate;
    check(rt::parse_spec_budget_policy("auto", p) && p == rt::SpecBudgetPolicy::Auto,
          "parse auto");
    check(rt::parse_spec_budget_policy("concentrate", p) &&
              p == rt::SpecBudgetPolicy::Concentrate,
          "parse concentrate");
    check(rt::parse_spec_budget_policy("balanced", p) &&
              p == rt::SpecBudgetPolicy::Balanced,
          "parse balanced");
    check(!rt::parse_spec_budget_policy("invalid", p), "reject invalid policy");
    check(!rt::parse_spec_budget_policy("", p), "reject empty policy");
    check(std::strcmp(rt::spec_budget_policy_name(rt::SpecBudgetPolicy::Auto), "auto") == 0,
          "name auto");
    check(std::strcmp(rt::spec_budget_policy_name(rt::SpecBudgetPolicy::Concentrate),
                      "concentrate") == 0,
          "name concentrate");
    check(std::strcmp(rt::spec_budget_policy_name(rt::SpecBudgetPolicy::Balanced),
                      "balanced") == 0,
          "name balanced");
}

static void test_auto_policy_resolution() {
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Auto, rt::SpecEngineKind::Mtp,
                                         16u, 48u, 1u) == rt::SpecBudgetPolicy::Balanced,
          "mtp auto uses balanced when extra >= eligible");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Auto, rt::SpecEngineKind::Mtp,
                                         32u, 32u, 1u) == rt::SpecBudgetPolicy::Balanced,
          "mtp auto uses balanced at exact extra == eligible");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Auto, rt::SpecEngineKind::Mtp,
                                         48u, 16u, 1u) == rt::SpecBudgetPolicy::Concentrate,
          "mtp auto switches to concentrate when extra < eligible");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Auto, rt::SpecEngineKind::DFlash2,
                                         16u, 48u, 2u) == rt::SpecBudgetPolicy::Balanced,
          "dflash2 auto uses balanced when extra >= eligible");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Auto, rt::SpecEngineKind::DFlash2,
                                         16u, 16u, 2u) == rt::SpecBudgetPolicy::Balanced,
          "dflash2 auto keeps balanced at c=16 B=32 (16xK=1)");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Auto, rt::SpecEngineKind::DFlash2,
                                         32u, 31u, 2u) == rt::SpecBudgetPolicy::Concentrate,
          "dflash2 auto switches to concentrate when extra < eligible");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Auto, rt::SpecEngineKind::DFly2,
                                         16u, 32u, 2u) == rt::SpecBudgetPolicy::Balanced,
          "dfly2 auto uses balanced at exact floor == min_useful_k");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Auto, rt::SpecEngineKind::DFly2,
                                         16u, 31u, 2u) == rt::SpecBudgetPolicy::Concentrate,
          "dfly2 auto switches to concentrate below min_useful_k");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Balanced, rt::SpecEngineKind::Mtp,
                                         32u, 16u, 1u) == rt::SpecBudgetPolicy::Balanced,
          "explicit balanced overrides engine default");
    check(rt::resolve_spec_budget_policy(rt::SpecBudgetPolicy::Concentrate,
                                         rt::SpecEngineKind::DFlash2, 8u, 56u, 2u) ==
              rt::SpecBudgetPolicy::Concentrate,
          "explicit concentrate overrides engine default");
}

static void test_engine_auto_defaults_and_ar_guard() {
    check(rt::default_mtp_auto_verify_budget(64u, 1u, 1u, 1u, false) == 64u,
          "1x Qwen4 MTP auto budget is 64");
    check(rt::default_mtp_auto_verify_budget(64u, 1u, 2u, 1u, false) == 64u,
          "2x Qwen4 EP=2 MTP auto budget is 64");
    check(rt::default_mtp_auto_verify_budget(64u, 2u, 1u, 1u, false) == 64u,
          "2x Qwen4 TP=2 MTP auto budget is 64");
    check(rt::default_mtp_auto_verify_budget(64u, 1u, 4u, 1u, false) == 64u,
          "4x Flash-Next EP=4 MTP auto budget is 64");
    check(rt::default_mtp_auto_verify_budget(64u, 4u, 1u, 1u, false) == 64u,
          "4x Flash-Next TP=4 MTP auto budget is 64");
    check(rt::default_mtp_auto_verify_budget(64u, 2u, 2u, 1u, false) == 64u,
          "4x TP=2 EP=2 MTP auto budget is 64");
    check(rt::default_mtp_auto_verify_budget(64u, 4u, 2u, 1u, false) == 0u,
          "world>4 MTP auto budget is 0");
    check(rt::default_mtp_auto_verify_budget(0u, 1u, 4u, 1u, false) == 0u,
          "4x non-budget model MTP auto budget is 0");
    check(rt::default_mtp_auto_verify_budget(64u, 1u, 1u, 2u, false) == 0u,
          "PP>1 MTP auto budget is 0");
    check(rt::default_mtp_auto_verify_budget(64u, 1u, 1u, 1u, true) == 0u,
          "serial verify MTP auto budget is 0");
    check(rt::default_dflash2_auto_verify_budget(64u, 2048u) == 64u,
          "Qwen4 DFlash2 auto budget uses full hw_verify_row_budget 64");
    check(rt::default_dflash2_auto_verify_budget(16u, 2048u) == 16u,
          "DFlash2 auto budget preserves smaller hw_verify_row_budget");
    check(rt::default_dflash2_auto_verify_budget(64u, 12u) == 12u,
          "DFlash2 auto budget respects max_batch_rows");
    check(rt::default_dflash2_auto_verify_budget(0u, 2048u) == 0u,
          "non-megakernel DFlash2 auto budget is 0");
    for (uint32_t hw : {0u, 1u, 2u, 6u, 8u, 16u, 64u, UINT32_MAX}) {
        for (uint32_t rows : {0u, 1u, 7u, 64u, 128u, UINT32_MAX}) {
            for (uint32_t requested : {0u, 1u, 2u, 16u, 64u, 8192u, UINT32_MAX}) {
                const auto b = rt::effective_dflash2_verify_budget(hw, rows, requested);
                check(b <= rows && (!hw || b <= hw) && (!requested || b <= requested),
                      "明示予算でもモデルとバッチの上限を守る");
                check(b == (requested ? std::min({rows, requested, hw ? hw : UINT32_MAX})
                                      : std::min(hw, rows)), "予算なしと自動予算を区別する");
            }
        }
    }
    check(rt::default_dfly2_auto_verify_budget(192u) == 192u,
          "4x Hy4 DFly2 default budget stays unlimited at hw_cap");

    check(!rt::spec_auto_ar_fallback_triggered(32u, 64u, rt::SpecEngineKind::Mtp),
          "MTP B=64 c=32 stays speculative");
    check(rt::spec_auto_ar_fallback_triggered(33u, 64u, rt::SpecEngineKind::Mtp),
          "MTP B=64 c=33 falls back to AR");
    check(rt::spec_auto_ar_fallback_triggered(48u, 64u, rt::SpecEngineKind::Mtp),
          "MTP B=64 c=48 falls back to AR");
    check(!rt::spec_auto_ar_fallback_triggered(4u, 16u, rt::SpecEngineKind::DFlash2),
          "DFlash2 B=16 c=4 stays speculative (K=3)");
    check(!rt::spec_auto_ar_fallback_triggered(5u, 16u, rt::SpecEngineKind::DFlash2),
          "DFlash2 B=16 c=5 stays speculative (K=2)");
    check(rt::spec_auto_ar_fallback_triggered(6u, 16u, rt::SpecEngineKind::DFlash2),
          "DFlash2 B=16 c=6 falls back to AR");
    check(!rt::spec_auto_ar_fallback_triggered(8u, 64u, rt::SpecEngineKind::DFlash2),
          "DFlash2 B=64 c=8 stays speculative (K=2)");
    check(!rt::spec_auto_ar_fallback_triggered(16u, 64u, rt::SpecEngineKind::DFlash2),
          "DFlash2 B=64 c=16 stays speculative (K=2)");
    check(!rt::spec_auto_ar_fallback_triggered(21u, 64u, rt::SpecEngineKind::DFlash2),
          "DFlash2 B=64 c=21 stays speculative (63 <= 64)");
    check(rt::spec_auto_ar_fallback_triggered(22u, 64u, rt::SpecEngineKind::DFlash2),
          "DFlash2 B=64 c=22 falls back to AR (66 > 64)");
    check(rt::spec_auto_ar_fallback_triggered(32u, 64u, rt::SpecEngineKind::DFlash2),
          "DFlash2 B=64 c=32 falls back to AR");

    std::vector<rt::SpecBudgetSession> sessions(48u);
    for (uint32_t i = 0u; i < 48u; ++i) {
        sessions[i].desired_k = 2u;
        sessions[i].min_useful_k = 1u;
        sessions[i].order_key = i + 1u;
    }
    std::vector<uint32_t> out(48u, 0u);
    rt::SpecBudgetConfig auto_cfg{};
    auto_cfg.verify_row_budget = 64u;
    auto_cfg.policy = rt::SpecBudgetPolicy::Auto;
    auto_cfg.engine = rt::SpecEngineKind::Mtp;
    auto_cfg.auto_ar_fallback = true;
    const rt::SpecBudgetPlan auto_plan = rt::allocate_spec_draft_budget(sessions, auto_cfg, out);
    check(auto_plan.speculating_sessions == 0u && auto_plan.total_rows == 48u,
          "MTP auto c=48 falls back cleanly to AR under auto_ar_fallback");

    auto_cfg.auto_ar_fallback = false;
    const rt::SpecBudgetPlan explicit_plan = rt::allocate_spec_draft_budget(sessions, auto_cfg, out);
    check(explicit_plan.speculating_sessions == 8u && explicit_plan.total_rows == 64u &&
              explicit_plan.resolved_policy == rt::SpecBudgetPolicy::Concentrate,
          "explicit budget c=48 bypasses auto_ar_fallback and concentrates K=2 onto 8 sessions");
}

static void test_concurrency_sweeps() {
    for (uint32_t c : {1u, 8u, 16u, 24u, 32u, 48u, 64u, 80u}) {
        std::vector<rt::SpecBudgetSession> sessions(c);
        for (uint32_t i = 0u; i < c; ++i) {
            sessions[i].desired_k = 2u;
            sessions[i].min_useful_k = 1u;
            sessions[i].order_key = i + 1u;
        }
        std::vector<uint32_t> out(c, 0u);
        rt::SpecBudgetConfig cfg{};
        cfg.verify_row_budget = 64u;
        cfg.policy = rt::SpecBudgetPolicy::Auto;
        cfg.engine = rt::SpecEngineKind::Mtp;
        const rt::SpecBudgetPlan plan = rt::allocate_spec_draft_budget(sessions, cfg, out);
        uint32_t sum_rows = 0u;
        uint32_t k2_count = 0u;
        uint32_t k1_count = 0u;
        for (uint32_t i = 0u; i < c; ++i) {
            sum_rows += 1u + out[i];
            if (out[i] == 2u) ++k2_count;
            if (out[i] == 1u) ++k1_count;
        }
        if (c <= 64u) {
            check(sum_rows <= 64u && plan.total_rows == sum_rows,
                  "mtp sweep respects verify row budget");
        } else {
            check(sum_rows == c && k2_count == 0u && k1_count == 0u,
                  "mtp sweep over budget falls back cleanly to AR");
        }
        if (c <= 21u) {
            check(k2_count == c, "mtp low concurrency grants full K=2 to all sessions");
        } else if (c == 24u) {
            check(k2_count == 16u && k1_count == 8u && sum_rows == 64u,
                  "mtp c=24 auto balances 16xK=2 + 8xK=1 within 64 rows");
        } else if (c == 32u) {
            check(k2_count == 0u && k1_count == 32u && sum_rows == 64u,
                  "mtp c=32 auto balances 32xK=1 within 64 rows");
        } else if (c == 48u) {
            check(k2_count == 8u && k1_count == 0u && sum_rows == 64u,
                  "mtp explicit c=48 switches to concentrate onto 8 sessions");
        } else if (c == 64u) {
            check(k2_count == 0u && k1_count == 0u && sum_rows == 64u,
                  "mtp c=64 exact saturation yields AR");
        }

        cfg.policy = rt::SpecBudgetPolicy::Concentrate;
        (void)rt::allocate_spec_draft_budget(sessions, cfg, out);
        uint32_t conc_rows = 0u;
        uint32_t conc_k2 = 0u;
        for (uint32_t i = 0u; i < c; ++i) {
            conc_rows += 1u + out[i];
            if (out[i] == 2u) ++conc_k2;
        }
        if (c == 32u) {
            check(conc_k2 == 16u && conc_rows == 64u, "mtp c=32 concentrate gives K=2 to top 16");
        } else if (c == 48u) {
            check(conc_k2 == 8u && conc_rows == 64u, "mtp c=48 concentrate gives K=2 to top 8");
        }

        cfg.policy = rt::SpecBudgetPolicy::Balanced;
        (void)rt::allocate_spec_draft_budget(sessions, cfg, out);
        uint32_t bal_rows = 0u;
        uint32_t bal_k1 = 0u;
        for (uint32_t i = 0u; i < c; ++i) {
            bal_rows += 1u + out[i];
            if (out[i] == 1u) ++bal_k1;
        }
        if (c == 32u) {
            check(bal_k1 == 32u && bal_rows == 64u, "mtp c=32 balanced gives K=1 to all 32");
        } else if (c == 48u) {
            check(bal_k1 == 16u && bal_rows == 64u, "mtp c=48 balanced gives K=1 to top 16");
        }

        cfg.verify_row_budget = 0u;
        (void)rt::allocate_spec_draft_budget(sessions, cfg, out);
        bool all_full = true;
        for (uint32_t i = 0u; i < c; ++i) {
            if (out[i] != 2u) all_full = false;
        }
        check(all_full, "unlimited budget grants desired_k to all sessions");
    }
}

static void test_ema_concentration_and_hysteresis() {
    std::vector<rt::SpecBudgetSession> sessions(4);
    for (uint32_t i = 0u; i < 4u; ++i) {
        sessions[i].desired_k = 2u;
        sessions[i].min_useful_k = 1u;
        sessions[i].has_acc_sample = true;
        sessions[i].order_key = i + 1u;
    }
    sessions[0].acc_ema = 0.20;
    sessions[1].acc_ema = 0.90;
    sessions[2].acc_ema = 0.30;
    sessions[3].acc_ema = 0.85;

    rt::SpecBudgetConfig cfg{};
    cfg.verify_row_budget = 8u;
    cfg.policy = rt::SpecBudgetPolicy::Concentrate;
    cfg.engine = rt::SpecEngineKind::Mtp;
    std::vector<uint32_t> out(4, 0u);
    (void)rt::allocate_spec_draft_budget(sessions, cfg, out);
    check(out[0] == 0u && out[1] == 2u && out[2] == 0u && out[3] == 2u,
          "high-EMA sessions win concentrated budget over low-EMA sessions");

    std::vector<rt::SpecSessionBudgetState> trackers(2);
    trackers[0].acc_ema = 0.75;
    trackers[0].spec_rounds = 4u;
    trackers[1].acc_ema = 0.75;
    trackers[1].spec_rounds = 4u;
    std::vector<rt::SpecBudgetSession> pair(2);
    pair[0].desired_k = 2u;
    pair[1].desired_k = 2u;
    pair[0].order_key = 1u;
    pair[1].order_key = 2u;
    cfg.verify_row_budget = 4u;
    cfg.fairness_quantum = 16u;
    std::vector<uint32_t> pair_out(2, 0u);
    uint32_t switches = 0u;
    int prev_owner = -1;
    uint32_t owner_zero_rounds = 0u;
    uint32_t owner_one_rounds = 0u;
    for (uint32_t round = 0u; round < 32u; ++round) {
        for (uint32_t i = 0u; i < 2u; ++i) {
            pair[i].acc_ema = trackers[i].acc_ema;
            pair[i].has_acc_sample = trackers[i].spec_rounds > 0u;
            pair[i].was_active = trackers[i].was_active;
            pair[i].active_streak = trackers[i].active_streak;
            pair[i].idle_streak = trackers[i].idle_streak;
        }
        (void)rt::allocate_spec_draft_budget(pair, cfg, pair_out);
        const int owner = pair_out[0] > 0u ? 0 : 1;
        if (prev_owner >= 0 && owner != prev_owner) ++switches;
        prev_owner = owner;
        if (owner == 0) ++owner_zero_rounds;
        else ++owner_one_rounds;
        for (uint32_t i = 0u; i < 2u; ++i) {
            if (pair_out[i] > 0u) {
                trackers[i].active_streak = trackers[i].was_active ? trackers[i].active_streak + 1u : 1u;
                trackers[i].idle_streak = 0u;
                trackers[i].was_active = true;
            } else {
                trackers[i].idle_streak = trackers[i].was_active ? 1u : trackers[i].idle_streak + 1u;
                trackers[i].active_streak = 0u;
                trackers[i].was_active = false;
            }
        }
    }
    check(switches == 1u && owner_zero_rounds == 16u && owner_one_rounds == 16u,
          "equal-EMA stickiness avoids thrashing and rotates cleanly at quantum");

    pair[0].acc_ema = 0.15;
    pair[0].was_active = true;
    pair[0].active_streak = 2u;
    pair[0].idle_streak = 0u;
    pair[1].acc_ema = 0.80;
    pair[1].was_active = false;
    pair[1].active_streak = 0u;
    pair[1].idle_streak = 1u;
    (void)rt::allocate_spec_draft_budget(pair, cfg, pair_out);
    check(pair_out[0] == 0u && pair_out[1] == 2u,
          "sharp EMA drop yields immediately despite stickiness bonus");
}

static void test_soft_close_ineligible_and_reserved() {
    std::vector<rt::SpecBudgetSession> sessions(4);
    for (uint32_t i = 0u; i < 4u; ++i) {
        sessions[i].desired_k = 3u;
        sessions[i].min_useful_k = 2u;
        sessions[i].has_acc_sample = true;
        sessions[i].order_key = i + 1u;
    }
    sessions[0].acc_ema = 0.99;
    sessions[0].desired_k = 0u;
    sessions[1].acc_ema = 0.98;
    sessions[1].eligible = false;
    sessions[2].acc_ema = 0.70;
    sessions[3].acc_ema = 0.60;

    rt::SpecBudgetConfig cfg{};
    cfg.verify_row_budget = 10u;
    cfg.reserved_rows = 2u;
    cfg.policy = rt::SpecBudgetPolicy::Concentrate;
    cfg.engine = rt::SpecEngineKind::DFlash2;
    std::vector<uint32_t> out(4, 0u);
    const rt::SpecBudgetPlan plan = rt::allocate_spec_draft_budget(sessions, cfg, out);
    check(out[0] == 0u, "desired_k == 0 soft-close always receives 0");
    check(out[1] == 0u, "ineligible needs_block_align slot always receives 0");
    check(out[2] == 3u && out[3] == 0u,
          "remaining 4 extra rows give 3 to session 2 and skip min_useful_k=2 for 1 leftover row");
    check(plan.total_rows + cfg.reserved_rows <= cfg.verify_row_budget,
          "reserved rows are respected within total verify budget");
}

static void test_unlimited_row_count() {
    rt::SpecBudgetSession session{};
    session.desired_k = UINT32_MAX;
    uint32_t drafts = 0;
    const auto plan = rt::allocate_spec_draft_budget({&session, 1}, {}, {&drafts, 1});
    check(drafts == UINT32_MAX && plan.total_rows == uint64_t{UINT32_MAX} + 1u,
          "unlimited budget counts the anchor and all drafts without overflow");
}

static void test_budget_state_tracker() {
    rt::SpecSessionBudgetState st{};
    st.observe_round(2u, 2u);
    check(std::fabs(st.acc_ema - 1.0) < 1e-9 && st.spec_rounds == 1u &&
              st.was_active && st.active_streak == 1u && st.idle_streak == 0u,
          "first speculative round seeds EMA and active streak");
    st.observe_round(0u, 2u);
    check(std::fabs(st.acc_ema - 0.75) < 1e-9 && st.spec_rounds == 2u &&
              st.active_streak == 2u,
          "second round applies EMA update");
    st.observe_round(0u, 0u);
    check(std::fabs(st.acc_ema - 0.75) < 1e-9 && !st.was_active &&
              st.active_streak == 0u && st.idle_streak == 1u,
          "AR round preserves acc_ema and increments idle streak");
}

static void test_randomized_invariants() {
    std::mt19937 rng(0x5EED1234u);
    std::uniform_int_distribution<uint32_t> dist_c(1u, 96u);
    std::uniform_int_distribution<uint32_t> dist_b(0u, 160u);
    std::uniform_int_distribution<uint32_t> dist_res(0u, 12u);
    std::uniform_int_distribution<uint32_t> dist_k(0u, 7u);
    std::uniform_int_distribution<uint32_t> dist_mink(1u, 3u);
    std::uniform_int_distribution<uint32_t> dist_pol(0u, 2u);
    std::uniform_int_distribution<uint32_t> dist_eng(0u, 2u);
    std::uniform_real_distribution<double> dist_ema(0.0, 1.0);
    std::uniform_int_distribution<uint32_t> dist_streak(0u, 40u);

    for (int trial = 0; trial < 2000; ++trial) {
        const uint32_t c = dist_c(rng);
        std::vector<rt::SpecBudgetSession> sessions(c);
        for (uint32_t i = 0u; i < c; ++i) {
            sessions[i].desired_k = dist_k(rng);
            sessions[i].min_useful_k = dist_mink(rng);
            sessions[i].acc_ema = dist_ema(rng);
            sessions[i].has_acc_sample = (rng() & 1u) != 0u;
            sessions[i].was_active = (rng() & 1u) != 0u;
            sessions[i].active_streak = sessions[i].was_active ? dist_streak(rng) : 0u;
            sessions[i].idle_streak = sessions[i].was_active ? 0u : dist_streak(rng);
            sessions[i].eligible = (rng() % 5u) != 0u;
            sessions[i].order_key = i + 1u;
        }
        rt::SpecBudgetConfig cfg{};
        cfg.verify_row_budget = dist_b(rng);
        cfg.reserved_rows = dist_res(rng);
        cfg.policy = static_cast<rt::SpecBudgetPolicy>(dist_pol(rng));
        cfg.engine = static_cast<rt::SpecEngineKind>(dist_eng(rng));
        std::vector<uint32_t> out(c, 99u);
        const rt::SpecBudgetPlan plan = rt::allocate_spec_draft_budget(sessions, cfg, out);
        uint32_t sum_rows = 0u;
        uint32_t spec_count = 0u;
        for (uint32_t i = 0u; i < c; ++i) {
            if (out[i] > sessions[i].desired_k) {
                check(false, "fuzz: allocated_k <= desired_k");
                return;
            }
            if ((!sessions[i].eligible || sessions[i].desired_k == 0u) && out[i] != 0u) {
                check(false, "fuzz: ineligible or desired_k==0 gets 0");
                return;
            }
            if (out[i] > 0u) ++spec_count;
            sum_rows += 1u + out[i];
        }
        if (plan.total_rows != sum_rows || plan.speculating_sessions != spec_count) {
            check(false, "fuzz: plan totals match output");
            return;
        }
        if (cfg.verify_row_budget > 0u) {
            const uint32_t avail = cfg.verify_row_budget > cfg.reserved_rows
                ? cfg.verify_row_budget - cfg.reserved_rows : 0u;
            if (avail >= c) {
                if (sum_rows > avail) {
                    check(false, "fuzz: sum(1 + K_i) <= budget - reserved");
                    return;
                }
            } else if (spec_count != 0u) {
                check(false, "fuzz: under-budget saturation forces AR");
                return;
            }
        }
    }
    check(true, "2000 randomized trials satisfy all budget invariants");
}

int main() {
    test_policy_parsing();
    test_auto_policy_resolution();
    test_engine_auto_defaults_and_ar_guard();
    test_concurrency_sweeps();
    test_ema_concentration_and_hysteresis();
    test_soft_close_ineligible_and_reserved();
    test_unlimited_row_count();
    test_budget_state_tracker();
    test_randomized_invariants();
    return g_failures ? 1 : 0;
}
