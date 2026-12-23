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

    ctrl.reset_all();
    check(!ctrl.fast_active(), "reset_all restores default inactive");
    check(ctrl.shutdown().ok(), "shutdown ok");

    std::error_code ec;
    std::filesystem::remove(wpath, ec);
    std::filesystem::remove(lpath, ec);
    std::printf("test_muse_glimmer_sidecar_v6_cpu: PASS\n");
    return 0;
}
