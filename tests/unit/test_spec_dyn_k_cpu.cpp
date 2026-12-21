#include <shelf/components/spec/spec_dyn_k.h>
#include <shelf/components/spec/spec_stats.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

void test_spec_stats() {
    shelf::runtime::SpecRoundStats<3u> st{};
    check(st.avg_accept_len() == 0.0 && st.accept_rate() == 0.0 && st.pos_accept_rate(0u) == 0.0,
          "empty stats zero safe");
    st.record_round(3u, 3u, 2u, 3u, false);
    st.record_round(2u, 2u, 1u, 2u, true);
    check(st.rounds == 2u && st.draft_tokens == 5u && st.accepted_tokens == 3u &&
              st.emitted_tokens == 5u && st.early_stopped_rounds == 1u,
          "stats counters accumulated");
    check(std::fabs(st.pos_accept_rate(0u) - 1.0) < 1e-9, "pos 0 accept rate 1.0");
    check(std::fabs(st.pos_accept_rate(1u) - 0.5) < 1e-9, "pos 1 accept rate 0.5");
    check(st.pos_accept_rate(99u) == 0.0, "out-of-range pos returns 0");
    st.reset();
    check(st.rounds == 0u, "reset clears stats");
}

void test_dyn_k_and_margin_and_top2() {
    check(shelf::runtime::spec_draft_k_cap(0u, 64u) == 0u, "cap 0 sessions");
    check(shelf::runtime::spec_draft_k_cap(4u, 16u) == 3u, "cap 4 sessions / 16 rows -> 3");

    shelf::runtime::SpecDynKPolicy policy{};
    policy.enabled = true;
    policy.max_drafts = 3u;
    policy.verify_row_budget = 12u;
    policy.margin_stop_threshold = 0.50f;

    std::vector<shelf::runtime::SpecSessionBudgetState> sessions(2u);
    sessions[0].acc_ema = 0.80;
    sessions[0].spec_rounds = 10u;
    sessions[1].acc_ema = 0.05;
    sessions[1].spec_rounds = 10u;
    auto plan = shelf::runtime::plan_session_dyn_k(sessions, policy, 64u, 64u, 3u);
    check(plan.per_session_k[0] == 3u && plan.per_session_k[1] == 0u,
          "low EMA session falls back to k=0 while high EMA keeps k=3");

    check(!shelf::runtime::should_early_stop_draft_margin(0u, 3u, 0.0f, policy),
          "completed_drafts 0 never stops");
    check(!shelf::runtime::should_early_stop_draft_margin(3u, 3u, 0.0f, policy),
          "completed_drafts >= planned_k never stops");
    check(shelf::runtime::should_early_stop_draft_margin(1u, 3u, 0.49f, policy),
          "margin below threshold stops");
    check(!shelf::runtime::should_early_stop_draft_margin(1u, 3u, 0.50f, policy),
          "margin equal to threshold continues");
    check(shelf::runtime::should_early_stop_draft_margin(
              1u, 3u, std::numeric_limits<float>::quiet_NaN(), policy),
          "NaN margin stops");

    const std::vector<float> v0 = {5.0f, 5.0f};
    const std::vector<int32_t> i0 = {10, 4};
    const std::vector<float> v1 = {5.0f, 3.0f};
    const std::vector<int32_t> i1 = {2, 1};
    float rv0 = 0.0f, rv1 = 0.0f;
    int32_t ri0 = -1, ri1 = -1;
    shelf::runtime::merge_tp_top2(v0, i0, v1, i1, rv0, ri0, rv1, ri1);
    check(ri0 == 2 && ri1 == 4 && rv0 == 5.0f && rv1 == 5.0f,
          "merge_tp_top2 breaks ties by smaller vocab id");
}

void test_adaptive_controller() {
    shelf::runtime::AdaptiveDraftKState ctrl{};
    ctrl.reset(4);
    check(ctrl.prepare(1, true, 0) == 4, "prepare keeps initial k");
    for (int i = 0; i < 8; ++i) {
        ctrl.observe(0.0, 1, true, 0);
    }
    check(ctrl.current_k == 2, "low acceptance drops k from 4 to 2 after interval");
    for (int i = 0; i < 8; ++i) {
        ctrl.observe(0.0, 1, true, 0);
    }
    check(ctrl.current_k == 0, "continued zero acceptance suspends to AR (k=0)");
    for (int i = 0; i < 16; ++i) {
        ctrl.observe_ar(1, true, 0);
    }
    check(ctrl.current_k == 2 && ctrl.probing, "AR probe interval triggers probe at k=2");
    check(ctrl.prepare(16, true, 16) == 0 && ctrl.suspended_k == 2, "ar_min suspends k");
    check(ctrl.prepare(4, true, 16) == 2 && ctrl.suspended_k == -1, "leaving ar_min restores k");
}

}

int main() {
    test_spec_stats();
    test_dyn_k_and_margin_and_top2();
    test_adaptive_controller();
    if (g_fail != 0) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_spec_dyn_k_cpu\n");
    return 0;
}
