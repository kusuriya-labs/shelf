#include <shelf/components/sampling/muse_reasoning_guard.h>
#include <shelf/models/muse_glimmer/sidecar_v6.h>
#include <shelf/runtime/runtime_request.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace shelf::runtime;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::vector<int32_t> make_assistant_prompt(bool with_tools) {
    std::vector<int32_t> p{200000, 100, 200, 300};
    if (with_tools) {
        p.push_back(kMuseTokStart);
        p.push_back(kMuseTokAssistant);
        p.push_back(kMuseTokSpaceTo);
        p.push_back(41);
        p.push_back(26652);
        p.push_back(kMuseTokMessage);
        p.push_back(kMuseTokEom);
    }
    p.push_back(kMuseTokStart);
    p.push_back(kMuseTokAssistant);
    return p;
}

}

int main() {
    reset_muse_reasoning_guard_stats();
    clear_muse_sidecar_callbacks();

    {
        const auto def = muse_reasoning_guard_config();
        check(def.stop_to_answer_enabled, "StopToAnswer must default to ON");
        check(std::fabs(def.stop_hard_budget_ratio - 0.94f) < 1e-6f, "default stop_hard_budget_ratio is 0.94");
        check(def.stop_min_answer_reserve == 1024u, "default stop_min_answer_reserve is 1024");
        check(def.stop_repeat_trigger == 0u, "default stop_repeat_trigger is 0 (Budget Guard only)");
        check(def.stop_preserve_tool_choice, "default stop_preserve_tool_choice is true");
        check(!def.rollback_enabled, "rollback must default to OFF");

        const std::vector<int32_t> atem_prompt{
            200000, kMuseTokAtem, kMuseTokColonFunction, kMuseTokUnderscoreCalls,
            kMuseTokStart, kMuseTokAssistant};
        check(detect_muse_prompt_has_tools(atem_prompt), "detects <atem:function_calls> tool declaration");
        check(!detect_muse_prompt_has_tools(make_assistant_prompt(false)), "non-tool prompt returns false");
    }

    {
        MuseReasoningGuardConfig cfg{};
        cfg.stop_to_answer_enabled = false;
        cfg.rollback_enabled = false;
        MuseReasoningGuardRequestState st{};
        st.reset_for_prompt(make_assistant_prompt(false), 512u, false, cfg);
        check(!st.active, "disabled guard is inactive");
        check(!st.has_forced_tokens(), "no forced tokens when disabled");
        check(!st.should_hold_emitted(0u), "never holds emitted when rollback is OFF");
    }

    {
        MuseReasoningGuardConfig cfg{};
        cfg.stop_to_answer_enabled = true;
        cfg.stop_hard_budget_ratio = 0.75f;
        cfg.stop_min_answer_reserve = 64u;
        MuseReasoningGuardRequestState st{};
        std::vector<int32_t> direct_user_prompt = make_assistant_prompt(false);
        direct_user_prompt.push_back(kMuseTokSpaceTo);
        direct_user_prompt.push_back(kMuseTokEqUser);
        direct_user_prompt.push_back(kMuseTokMessage);
        st.reset_for_prompt(direct_user_prompt, 256u, false, cfg);
        check(st.already_answered, "direct user channel marked already_answered");
        for (uint32_t i = 0u; i < 240u; ++i) {
            st.ingest_token(500 + static_cast<int32_t>(i), i + 1u, kMuseSidecarActionContinue);
        }
        check(!st.has_forced_tokens(), "direct user channel never triggers StopToAnswer");
    }

    {
        MuseReasoningGuardConfig cfg{};
        cfg.stop_to_answer_enabled = true;
        cfg.stop_hard_budget_ratio = 0.75f;
        cfg.stop_min_answer_reserve = 64u;
        cfg.stop_repeat_trigger = 0u;
        RuntimeRequest req{};
        req.input_tokens = make_assistant_prompt(false);
        req.max_new_tokens = 256u;
        req.muse_guard.reset_for_prompt(req.input_tokens, req.max_new_tokens, false, cfg);

        const int32_t think_hdr[3] = {kMuseTokSpaceTo, kMuseTokEqSelf, kMuseTokMessage};
        for (int32_t t : think_hdr) {
            (void)enforce_thinking_budget(req, t);
            req.generated.push_back(t);
            req.generated_tokens += 1u;
        }
        check(req.muse_guard.in_thinking, "entered to=self thinking channel");

        uint32_t step = 0u;
        while (!req.muse_guard.has_forced_tokens() && req.generated_tokens < 240u) {
            const int32_t tok = 1000 + static_cast<int32_t>(step++);
            const int32_t c = enforce_thinking_budget(req, tok);
            check(c == tok, "normal thinking tokens untouched before budget");
            req.generated.push_back(c);
            req.generated_tokens += 1u;
        }
        check(req.muse_guard.has_forced_tokens(), "StopToAnswer triggered at budget cap");
        check(req.muse_guard.last_stop_reason == MuseStopReason::Budget, "reason is Budget");
        check(thinking_allowance(req) == 0u, "thinking_allowance drops to 0 during forced bridge");
        check(thinking_soft_close_active(req), "thinking_soft_close_active true during bridge");

        std::vector<int32_t> bridged;
        while (req.muse_guard.has_forced_tokens()) {
            const int32_t forced = thinking_next_forced_token(req);
            const int32_t c = enforce_thinking_budget(req, 9999);
            check(c == forced, "forced bridge token emitted");
            bridged.push_back(c);
            req.generated.push_back(c);
            req.generated_tokens += 1u;
        }
        check(bridged.size() == 6u, "non-tool bridge emits 6 tokens (<|eom|><|start|>assistant to=user<|message|>)");
        check(bridged[0] == kMuseTokEom && bridged[1] == kMuseTokStart &&
              bridged[2] == kMuseTokAssistant && bridged[3] == kMuseTokSpaceTo &&
              bridged[4] == kMuseTokEqUser && bridged[5] == kMuseTokMessage,
              "non-tool bridge exact token sequence");
        check(!req.muse_guard.has_active_ban_tokens(), "non-tool bridge does not need =self ban");
        check(thinking_allowance(req) == kDFlash2NoThinkingAllowance, "DFlash2 allowance restored after bridge");
    }

    {
        MuseReasoningGuardConfig cfg{};
        cfg.stop_to_answer_enabled = true;
        cfg.stop_hard_budget_ratio = 0.75f;
        cfg.stop_min_answer_reserve = 64u;
        cfg.stop_repeat_trigger = 0u;
        cfg.stop_preserve_tool_choice = true;
        RuntimeRequest req{};
        req.input_tokens = make_assistant_prompt(true);
        req.max_new_tokens = 256u;
        req.muse_guard.reset_for_prompt(req.input_tokens, req.max_new_tokens, true, cfg);
        check(req.muse_guard.allow_tools, "tool prompt detected");

        const int32_t think_hdr[3] = {kMuseTokSpaceTo, kMuseTokEqSelf, kMuseTokMessage};
        for (int32_t t : think_hdr) {
            (void)enforce_thinking_budget(req, t);
            req.generated.push_back(t);
            req.generated_tokens += 1u;
        }
        uint32_t step = 0u;
        while (!req.muse_guard.has_forced_tokens() && req.generated_tokens < 240u) {
            const int32_t tok = 2000 + static_cast<int32_t>(step++);
            (void)enforce_thinking_budget(req, tok);
            req.generated.push_back(tok);
            req.generated_tokens += 1u;
        }
        std::vector<int32_t> bridged;
        while (req.muse_guard.has_forced_tokens()) {
            const int32_t c = enforce_thinking_budget(req, 9999);
            bridged.push_back(c);
            req.generated.push_back(c);
            req.generated_tokens += 1u;
        }
        check(bridged.size() == 4u, "tool bridge stops at <|eom|><|start|>assistant to");
        check(bridged[0] == kMuseTokEom && bridged[1] == kMuseTokStart &&
              bridged[2] == kMuseTokAssistant && bridged[3] == kMuseTokSpaceTo,
              "tool bridge exact BPE-safe token sequence");
        check(req.muse_guard.has_active_ban_tokens(), "tool bridge arms =self ban for next 1 token");
        check(req.muse_guard.ban_count == 1u && req.muse_guard.ban_tokens[0] == kMuseTokEqSelf,
              "tool bridge bans kMuseTokEqSelf only");
        check(thinking_allowance(req) == 0u, "allowance=0 for single banned token step");

        (void)enforce_thinking_budget(req, 41);
        req.generated.push_back(41);
        req.generated_tokens += 1u;
        check(!req.muse_guard.has_active_ban_tokens(), "ban clears automatically after 1 step");
        check(thinking_allowance(req) == kDFlash2NoThinkingAllowance, "allowance restored after ban step");
    }

    {
        MuseReasoningGuardConfig cfg{};
        cfg.stop_to_answer_enabled = true;
        cfg.stop_hard_budget_ratio = 0.90f;
        cfg.stop_min_think_steps = 32u;
        cfg.stop_min_t_ratio = 0.05f;
        cfg.stop_repeat_trigger = 4u;
        MuseReasoningGuardRequestState st{};
        st.reset_for_prompt(make_assistant_prompt(false), 1024u, false, cfg);
        st.ingest_token(kMuseTokSpaceTo, 1u, kMuseSidecarActionContinue);
        st.ingest_token(kMuseTokEqSelf, 2u, kMuseSidecarActionContinue);
        st.ingest_token(kMuseTokMessage, 3u, kMuseSidecarActionContinue);
        for (uint32_t i = 0u; i < 80u && !st.has_forced_tokens(); ++i) {
            const int32_t pat = 700 + static_cast<int32_t>(i % 8u);
            st.ingest_token(pat, 4u + i, kMuseSidecarActionContinue);
        }
        check(st.has_forced_tokens(), "8-gram repetition loop triggers StopToAnswer");
        check(st.last_stop_reason == MuseStopReason::Repeat, "stop reason is Repeat");
    }

    {
        MuseReasoningGuardConfig cfg{};
        cfg.stop_to_answer_enabled = false;
        cfg.rollback_enabled = true;
        cfg.rollback_anchor_step = 8u;
        cfg.rollback_min_step = 24u;
        cfg.rollback_max_step = 128u;
        cfg.rollback_max_events = 2u;
        cfg.rollback_temp_boost = 0.35f;
        cfg.rollback_boost_steps = 12u;
        MuseReasoningGuardRequestState st{};
        st.reset_for_prompt(make_assistant_prompt(false), 512u, false, cfg);
        check(st.should_hold_emitted(0u), "rollback holds emitted tokens in early window");

        st.ingest_token(kMuseTokSpaceTo, 1u, kMuseSidecarActionContinue);
        st.ingest_token(kMuseTokEqSelf, 2u, kMuseSidecarActionContinue);
        st.ingest_token(kMuseTokMessage, 3u, kMuseSidecarActionContinue);
        for (uint32_t i = 0u; i < 8u; ++i) {
            st.ingest_token(3000 + static_cast<int32_t>(i), 4u + i, kMuseSidecarActionContinue);
        }
        check(st.should_capture_anchor(11u), "anchor capture armed at anchor_step");
        st.record_anchor(100u, 11u, 3007);
        check(!st.should_capture_anchor(12u), "anchor captured only once");

        for (uint32_t i = 0u; i < 20u; ++i) {
            st.ingest_token(4000 + static_cast<int32_t>(i), 12u + i, kMuseSidecarActionContinue);
        }
        const auto r1 = st.evaluate_rollback_trigger(31u, kMuseSidecarActionRewindFork);
        check(r1 == MuseRollbackReason::Sidecar, "sidecar rewind triggers rollback");
        st.apply_rollback_state(4000, r1);
        check(st.rollback_count == 1u, "rollback_count incremented");
        check(st.has_active_ban_tokens() && st.ban_count == 1u && st.ban_tokens[0] == 4000,
              "rejected branch token banned");
        check(st.boost_steps_remaining == 12u, "boost_steps_remaining initialized");

        shelf::scheduling::SamplingConfig base{};
        base.temperature = 0.0f;
        base.seed = 42u;
        const auto boosted = st.apply_boost_sampling(base);
        check(boosted.temperature >= 0.34f, "temp boosted after rollback");
        check(boosted.seed != base.seed, "seed changed after rollback");

        for (uint32_t i = 0u; i < 12u; ++i) {
            st.ingest_token(5000 + static_cast<int32_t>(i), 12u + i, kMuseSidecarActionContinue);
        }
        check(st.boost_steps_remaining == 0u, "boost expires after 12 steps");
        check(std::fabs(st.apply_boost_sampling(base).temperature) < 1e-6f, "sampling restored after boost");
        check(!st.should_hold_emitted(128u), "hold_emitted releases after rollback_max_step");
    }

    {
        shelf::muse_glimmer::SidecarV6Controller ctrl;
        shelf::muse_glimmer::SidecarV6ControlConfig scfg{};
        scfg.enabled = true;
        scfg.autonomous_fsm = true;
        ctrl.set_config(scfg);
        shelf::muse_glimmer::MuseMcuControlState mcu{};
        mcu.last_top1_val = 10.0f;
        mcu.last_top2_val = 8.0f;
        mcu.last_min_margin = 2.0f;
        mcu.last_approx_entropy = 0.5f;
        mcu.tap_cos_mid_deep = 0.92f;
        mcu.last_top1_id = 111;
        ctrl.on_step_completed(mcu);
        const auto s_anchor = ctrl.snapshot();
        ctrl.capture_anchor_snapshot();
        mcu.last_min_margin = 0.1f;
        mcu.last_approx_entropy = 3.0f;
        mcu.tap_cos_mid_deep = 0.40f;
        mcu.last_top1_id = 222;
        ctrl.on_step_completed(mcu);
        check(ctrl.snapshot().neuromod.step_count == s_anchor.neuromod.step_count + 1u,
              "sidecar advanced after anchor");
        ctrl.restore_anchor_snapshot();
        check(ctrl.snapshot().neuromod.step_count == s_anchor.neuromod.step_count,
              "sidecar anchor snapshot restored step_count");
    }

    std::printf("test_muse_reasoning_guard_cpu: OK\n");
    return 0;
}
