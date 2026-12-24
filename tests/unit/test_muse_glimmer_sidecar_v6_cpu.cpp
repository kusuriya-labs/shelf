#include <shelf/models/muse_glimmer/sidecar_v6.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <vector>

namespace {

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void write_dummy_weights(const std::filesystem::path& path) {
    std::ofstream ofs(path, std::ios::binary);
    check(static_cast<bool>(ofs), "open dummy weights");
    const std::uint32_t magic = shelf::muse_glimmer::kSidecarV6WeightsMagic;
    const std::uint32_t ver = 1u;
    const std::uint32_t dims[5] = {
        shelf::muse_glimmer::kSidecarV6MetaDim,
        shelf::muse_glimmer::kSidecarV6ProjDim,
        shelf::muse_glimmer::kSidecarV6HidDim,
        shelf::muse_glimmer::kSidecarV6ConvK,
        shelf::muse_glimmer::kSidecarV6OutDim,
    };
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    ofs.write(reinterpret_cast<const char*>(dims), sizeof(dims));

    std::vector<float> meta_mean(16u, 0.0f);
    std::vector<float> meta_inv(16u, 1.0f);
    std::vector<float> w_u(64u * 64u, 0.01f);
    std::vector<float> b_u(64u, 0.0f);
    std::vector<float> ln_g(64u, 1.0f);
    std::vector<float> ln_b(64u, 0.0f);
    std::vector<float> w_in(64u * 80u, 0.01f);
    std::vector<float> b_in(64u, 0.0f);
    std::vector<float> w_conv(64u * 64u * 5u, 0.005f);
    std::vector<float> b_conv(64u, 0.0f);
    std::vector<float> w_out(6u * 64u, 0.02f);
    std::vector<float> b_out{0.5f, -0.2f, -1.0f, -1.2f, 0.8f, 0.1f};

    auto wr = [&](const std::vector<float>& v) {
        ofs.write(reinterpret_cast<const char*>(v.data()),
                  static_cast<std::streamsize>(v.size() * sizeof(float)));
    };
    wr(meta_mean);
    wr(meta_inv);
    wr(w_u);
    wr(b_u);
    wr(ln_g);
    wr(ln_b);
    wr(w_in);
    wr(b_in);
    wr(ln_g);
    wr(ln_b);
    wr(w_conv);
    wr(b_conv);
    wr(ln_g);
    wr(ln_b);
    wr(w_out);
    wr(b_out);
    check(static_cast<bool>(ofs), "write dummy weights");
}

void write_dummy_lora(const std::filesystem::path& path, std::uint32_t rank, std::uint32_t slots) {
    std::ofstream ofs(path, std::ios::binary);
    check(static_cast<bool>(ofs), "open dummy lora");
    const std::uint32_t magic = shelf::muse_glimmer::kSidecarV6LoraMagic;
    const std::uint32_t ver = 1u;
    const std::uint32_t h = shelf::muse_glimmer::kMuseMcuHidden;
    const float scale = 0.25f;
    ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
    ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
    ofs.write(reinterpret_cast<const char*>(&rank), sizeof(rank));
    ofs.write(reinterpret_cast<const char*>(&slots), sizeof(slots));
    ofs.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
    const std::size_t elems = static_cast<std::size_t>(slots) * rank * h;
    std::vector<shelf::bf16_t> zeros(elems, shelf::bf16_t{0});
    ofs.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size() * sizeof(shelf::bf16_t)));
    ofs.write(reinterpret_cast<const char*>(zeros.data()),
              static_cast<std::streamsize>(zeros.size() * sizeof(shelf::bf16_t)));
    check(static_cast<bool>(ofs), "write dummy lora");
}

}

int main() {
    using namespace shelf::muse_glimmer;

    SidecarV6Controller ctrl;
    check(!ctrl.fast_active(), "default inactive");
    {
        const auto p = ctrl.resolve_step_params(-1);
        check(p.global_attn_scale_mult == 1.0f, "default scale mult 1.0");
        check(p.ach_prompt_bias == 0.0f, "default ach bias 0.0");
        check(p.kv_mask_span_count == 0u, "default kv mask 0");
        check(p.loop_extra_passes == 0u, "default loop passes 0");
        check(p.sleep_lora_rank == 0u, "default sleep lora 0");
    }

    const auto tmp = std::filesystem::temp_directory_path();
    const auto wpath = tmp / "test_sidecar_v6_weights.sfsv6";
    const auto lpath = tmp / "test_sidecar_v6_lora.sflr";
    write_dummy_weights(wpath);
    write_dummy_lora(lpath, 16u, 2u);

    check(ctrl.load_weights_file(wpath.string()).ok(), "load weights");
    check(ctrl.load_loop_lora_file(lpath.string(), -1).ok(), "load loop lora host");
    check(ctrl.load_sleep_lora_file(lpath.string(), -1).ok(), "load sleep lora host");

    SidecarV6ControlConfig cfg{};
    cfg.enabled = true;
    cfg.neuromod_auto = true;
    cfg.trace_capture = true;
    cfg.dynamic_loop_auto = true;
    cfg.budget_tokens = 128u;
    cfg.ach_prompt_end = 64u;
    cfg.kv_mask_span_count = 1u;
    cfg.kv_mask_begin[0] = 10u;
    cfg.kv_mask_end[0] = 20u;
    ctrl.set_config(cfg);
    check(ctrl.fast_active(), "active when enabled");

    MuseMcuControlState mcu{};
    for (std::uint32_t s = 0u; s < 16u; ++s) {
        mcu.last_min_margin = (s < 8u) ? 0.4f : 4.5f;
        mcu.last_top1_val = 12.0f;
        mcu.last_top2_val = 12.0f - mcu.last_min_margin;
        mcu.last_approx_entropy = (s < 8u) ? 1.9f : 0.2f;
        mcu.last_top1_id = static_cast<std::int32_t>(100u + (s % 4u));
        mcu.tap_l2_mid = 10.0f;
        mcu.tap_l2_deep = 12.0f;
        mcu.tap_cos_mid_deep = (s < 8u) ? 0.65f : 0.96f;
        for (std::uint32_t i = 0u; i < kMuseMcuTapProjDim; ++i) {
            mcu.tap_proj_mid[i] = 0.1f * static_cast<float>((i + s) % 7u);
            mcu.tap_proj_deep[i] = 0.1f * static_cast<float>((i + 2u * s) % 7u);
        }
        mcu.steps_executed = s + 1u;
        const auto ap = ctrl.resolve_step_params(-1);
        check(ap.kv_mask_span_count == 1u && ap.kv_mask_begin[0] == 10u && ap.kv_mask_end[0] == 20u,
              "kv mask propagated");
        check(ap.ach_prompt_bias >= 0.0f, "ach bias non-negative");
        ctrl.on_step_completed(mcu);
    }

    const auto snap1 = ctrl.snapshot();
    check(snap1.steps_observed == 16u, "16 steps observed");
    check(snap1.weights_loaded, "weights loaded");
    check(snap1.trace_size == 16u, "trace size 16");
    check(std::isfinite(snap1.scores.prm_survive) && snap1.scores.prm_survive >= 0.0f &&
              snap1.scores.prm_survive <= 1.0f,
          "scores bounded");

    const float ach_before_err = snap1.neuromod.ach;
    ctrl.apply_feedback(false, true, false);
    const auto snap_err = ctrl.snapshot();
    check(snap_err.neuromod.ach > ach_before_err, "error feedback raises ach");
    check(snap_err.neuromod.error_streak == 1u, "error streak incremented");

    ctrl.reset_episode(true);
    const auto snap_inertia = ctrl.snapshot();
    check(snap_inertia.neuromod.ach > 0.35f, "vigilant inertia carried over");
    check(snap_inertia.neuromod.step_count == 0u, "step count reset");

    ctrl.apply_feedback(true, false, false);
    const auto snap_ok = ctrl.snapshot();
    check(snap_ok.neuromod.last_salience > 0.25f, "salience computed");

    const auto drained = ctrl.drain_trace();
    check(drained.size() == 16u, "drain returns 16 rows");
    check(ctrl.snapshot().trace_size == 0u, "trace emptied");

    {
        const auto lpath26 = tmp / "test_sidecar_v7_loop26.sflr";
        {
            std::ofstream ofs(lpath26, std::ios::binary);
            check(static_cast<bool>(ofs), "open dummy lora26");
            const std::uint32_t magic = shelf::muse_glimmer::kSidecarV6LoraMagic;
            const std::uint32_t ver = 2u;
            const std::uint32_t h = shelf::muse_glimmer::kMuseMcuHidden;
            const std::uint32_t r = 16u;
            const std::uint32_t slots = 26u;
            const float scale = 0.25f;
            ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
            ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
            ofs.write(reinterpret_cast<const char*>(&h), sizeof(h));
            ofs.write(reinterpret_cast<const char*>(&r), sizeof(r));
            ofs.write(reinterpret_cast<const char*>(&slots), sizeof(slots));
            ofs.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
            const std::size_t elems = static_cast<std::size_t>(slots) * r * h;
            std::vector<shelf::bf16_t> zeros(elems, shelf::bf16_t{0});
            ofs.write(reinterpret_cast<const char*>(zeros.data()),
                      static_cast<std::streamsize>(zeros.size() * sizeof(shelf::bf16_t)));
            ofs.write(reinterpret_cast<const char*>(zeros.data()),
                      static_cast<std::streamsize>(zeros.size() * sizeof(shelf::bf16_t)));
        }
        check(ctrl.load_loop_lora_file(lpath26.string(), -1).ok(), "load 26-slot v2 loop lora");
        std::error_code ec2;
        std::filesystem::remove(lpath26, ec2);
    }

    {
        SidecarV6Controller fsm_ctrl;
        const auto wfpath = tmp / "test_sidecar_v7_fsm_weights.sfsv6";
        {
            std::ofstream ofs(wfpath, std::ios::binary);
            const std::uint32_t magic = shelf::muse_glimmer::kSidecarV6WeightsMagic;
            const std::uint32_t ver = 1u;
            const std::uint32_t dims[5] = {16u, 64u, 64u, 5u, 6u};
            ofs.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
            ofs.write(reinterpret_cast<const char*>(&ver), sizeof(ver));
            ofs.write(reinterpret_cast<const char*>(dims), sizeof(dims));
            std::vector<float> z16(16u, 0.0f), o16(16u, 1.0f);
            std::vector<float> z64(64u, 0.0f), o64(64u, 1.0f);
            std::vector<float> z_wu(64u * 64u, 0.0f);
            std::vector<float> z_win(64u * 80u, 0.0f);
            std::vector<float> z_wconv(64u * 64u * 5u, 0.0f);
            std::vector<float> z_wout(6u * 64u, 0.0f);
            std::vector<float> b_out{-2.0f, 3.0f, -3.0f, -3.0f, 0.0f, 0.0f};
            auto wr = [&](const std::vector<float>& v) {
                ofs.write(reinterpret_cast<const char*>(v.data()),
                          static_cast<std::streamsize>(v.size() * sizeof(float)));
            };
            wr(z16); wr(o16);
            wr(z_wu); wr(z64); wr(o64); wr(z64);
            wr(z_win); wr(z64); wr(o64); wr(z64);
            wr(z_wconv); wr(z64); wr(o64); wr(z64);
            wr(z_wout); wr(b_out);
        }
        check(fsm_ctrl.load_weights_file(wfpath.string()).ok(), "load fsm weights");
        SidecarV6ControlConfig fcfg{};
        fcfg.enabled = true;
        fcfg.autonomous_fsm = true;
        fcfg.harness_guard = false;
        fcfg.min_think_steps_for_stop = 64u;
        fsm_ctrl.set_config(fcfg);
        MuseMcuControlState fmcu{};
        fmcu.last_min_margin = 0.2f;
        fmcu.last_approx_entropy = 2.0f;
        for (std::uint32_t s = 0u; s < 50u; ++s) {
            fmcu.last_top1_id = static_cast<std::int32_t>(200u + s);
            fsm_ctrl.on_step_completed(fmcu);
        }
        const auto d_fork = fsm_ctrl.evaluate_autonomous_decision(true);
        check(d_fork.action == SidecarV6AutonomousAction::RequestRewindFork,
              "default profile triggers RequestRewindFork when fork_risk high and prm low");

        fcfg.harness_guard = true;
        fsm_ctrl.set_config(fcfg);
        fsm_ctrl.reset_episode(false);
        for (std::uint32_t s = 0u; s < 50u; ++s) {
            fmcu.last_top1_id = static_cast<std::int32_t>(300u + s);
            fsm_ctrl.on_step_completed(fmcu);
        }
        const auto d_guard = fsm_ctrl.evaluate_autonomous_decision(true);
        check(d_guard.action == SidecarV6AutonomousAction::Continue,
              "harness_guard strictly suppresses RequestRewindFork");

        fcfg.stop_trigger_th = 0.01f;
        fcfg.min_think_steps_for_stop = 16u;
        fsm_ctrl.set_config(fcfg);
        const auto d_stop = fsm_ctrl.evaluate_autonomous_decision(true);
        check(d_stop.action == SidecarV6AutonomousAction::ForceStopThinking,
              "harness_guard preserves ForceStopThinking");

        fcfg.abstain_trigger_th = 0.01f;
        fsm_ctrl.set_config(fcfg);
        const auto d_abs = fsm_ctrl.evaluate_autonomous_decision(false);
        check(d_abs.action == SidecarV6AutonomousAction::FlagAbstain,
              "harness_guard preserves FlagAbstain");

        SidecarV6Controller abst_ctrl;
        SidecarV6ControlConfig acfg{};
        check(std::fabs(acfg.abstain_trigger_th - 0.40f) < 1e-6f,
              "default abstain_trigger_th is 0.40");
        acfg.enabled = true;
        acfg.autonomous_fsm = true;
        acfg.harness_guard = true;
        abst_ctrl.set_config(acfg);
        MuseMcuControlState amcu{};
        amcu.last_top1_val = 10.0f;
        amcu.last_top2_val = 9.8f;
        for (std::uint32_t s = 0u; s < 15u; ++s) {
            amcu.last_min_margin = 0.2f;
            amcu.last_approx_entropy = 2.5f;
            amcu.tap_cos_mid_deep = 0.55f;
            amcu.last_top1_id = static_cast<std::int32_t>(400u + s);
            abst_ctrl.on_step_completed(amcu);
        }
        check(abst_ctrl.evaluate_autonomous_decision(false).action == SidecarV6AutonomousAction::Continue,
              "abstain does not fire before step 16");
        for (std::uint32_t s = 0u; s < 10u; ++s) {
            amcu.last_min_margin = 0.2f;
            amcu.last_approx_entropy = 2.5f;
            amcu.tap_cos_mid_deep = 0.55f;
            amcu.last_top1_id = static_cast<std::int32_t>(500u + s);
            abst_ctrl.on_step_completed(amcu);
        }
        amcu.last_min_margin = 8.0f;
        amcu.last_approx_entropy = 0.05f;
        amcu.tap_cos_mid_deep = 0.99f;
        amcu.last_top1_id = 600;
        abst_ctrl.on_step_completed(amcu);
        const auto asnap = abst_ctrl.snapshot();
        check(asnap.scores.abstain < 0.20f, "last step abstain low");
        check(asnap.abstain_after16_mean >= 0.40f, "after16 mean stays above default threshold");
        const auto d_mean = abst_ctrl.evaluate_autonomous_decision(false);
        check(d_mean.action == SidecarV6AutonomousAction::FlagAbstain,
              "abstain fires on after16 mean even if last step is low");
        check(std::fabs(d_mean.confidence - asnap.abstain_after16_mean) < 1e-5f,
              "abstain confidence matches after16 mean");
        abst_ctrl.reset_episode(false);
        check(abst_ctrl.snapshot().abstain_after16_mean == 0.0f, "reset_episode clears after16 mean");

        std::error_code ec3;
        std::filesystem::remove(wfpath, ec3);
    }

    {
        SidecarV6Controller surg_ctrl;
        SidecarV6ControlConfig scfg{};
        scfg.enabled = true;
        scfg.surgical_loop_mode = true;
        scfg.surgical_margin_th = 0.80f;
        scfg.surgical_tap_cos_th = 0.22f;
        scfg.loop_cooldown_steps = 4u;
        scfg.loop_budget_cutoff = 0.75f;
        scfg.loop_max_extra_passes = 1u;
        surg_ctrl.set_config(scfg);
        check(surg_ctrl.fast_active(), "surgical_loop_mode activates controller");

        surg_ctrl.set_reasoning_context(true, 0u, 100u);
        check(surg_ctrl.resolve_step_params(-1).loop_extra_passes == 0u,
              "surgical loop does not fire on step 0 before telemetry");

        MuseMcuControlState smcu{};
        smcu.last_top1_val = 10.0f;
        smcu.last_top2_val = 9.5f;
        smcu.last_min_margin = 0.50f;
        smcu.tap_cos_mid_deep = 0.15f;
        smcu.last_top1_id = 700;
        surg_ctrl.on_step_completed(smcu);

        surg_ctrl.set_reasoning_context(true, 10u, 100u);
        const auto p_rank0 = surg_ctrl.resolve_step_params(-1);
        const auto p_rank1 = surg_ctrl.resolve_step_params(-1);
        check(p_rank0.loop_extra_passes == 1u && p_rank1.loop_extra_passes == 1u,
              "surgical loop fires +1 idempotently across TP ranks");
        surg_ctrl.on_step_completed(smcu);
        check(surg_ctrl.snapshot().surgical_loop_fires == 1u, "surgical_loop_fires counted once");

        for (std::uint32_t c = 0u; c < 4u; ++c) {
            surg_ctrl.set_reasoning_context(true, 20u + c * 5u, 100u);
            check(surg_ctrl.resolve_step_params(-1).loop_extra_passes == 0u,
                  "surgical loop suppressed during cooldown");
            surg_ctrl.on_step_completed(smcu);
        }

        surg_ctrl.set_reasoning_context(true, 50u, 100u);
        check(surg_ctrl.resolve_step_params(-1).loop_extra_passes == 1u,
              "surgical loop re-arms exactly after cooldown expires");

        surg_ctrl.set_reasoning_context(false, 50u, 100u);
        check(surg_ctrl.resolve_step_params(-1).loop_extra_passes == 0u,
              "surgical loop strictly suppressed outside thinking");

        surg_ctrl.set_reasoning_context(true, 80u, 100u);
        check(surg_ctrl.resolve_step_params(-1).loop_extra_passes == 0u,
              "surgical loop strictly suppressed past loop_budget_cutoff");

        surg_ctrl.set_reasoning_context(true, 0u, 100u);
        check(surg_ctrl.resolve_step_params(-1).loop_extra_passes == 0u,
              "new episode resets stale trigger");
    }

    ctrl.reset_all();
    check(!ctrl.fast_active(), "reset_all restores default inactive");
    check(ctrl.shutdown().ok(), "shutdown ok");

    std::error_code ec;
    std::filesystem::remove(wpath, ec);
    std::filesystem::remove(lpath, ec);
    std::printf("test_muse_glimmer_sidecar_v6_cpu: PASS\n");
    return 0;
}
