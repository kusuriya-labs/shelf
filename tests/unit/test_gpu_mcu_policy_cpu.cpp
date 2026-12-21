#include "support/test_harness.h"

#include <shelf/core/gpu/display_output.h>
#include <shelf/components/gpu_mcu/execution/multi_req_batch_options.h>
#include <shelf/components/gpu_mcu/infrastructure/cu_partition.h>
#include <shelf/components/gpu_mcu/mcu_policy.h>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace gpu = shelf::gpu;
namespace mcu = shelf::runtime::gpu_mcu;

struct ScopedTempDir {
    fs::path path;

    ScopedTempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() /
               ("shelf_test_gpu_mcu_policy_" + std::to_string(stamp));
        fs::create_directories(path);
    }

    ~ScopedTempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct ScopedEnvGuard {
    std::string key;
    bool had_prior = false;
    std::string prior;

    explicit ScopedEnvGuard(const char* name) : key(name) {
        if (const char* v = std::getenv(name)) {
            had_prior = true;
            prior = v;
        }
    }

    ~ScopedEnvGuard() {
        if (had_prior) {
            setenv(key.c_str(), prior.c_str(), 1);
        } else {
            unsetenv(key.c_str());
        }
    }
};

void write_file(const fs::path& p, const std::string& content) {
    fs::create_directories(p.parent_path());
    std::ofstream ofs(p, std::ios::out | std::ios::trunc);
    ofs << content;
}

void add_mock_card(
    const fs::path& drm_root,
    const std::string& card_name,
    const std::string& pci_bdf,
    const std::vector<std::pair<std::string, std::string>>& connectors,
    bool use_real_device_target) {
    const fs::path card_dir = drm_root / card_name;
    fs::create_directories(card_dir);

    if (use_real_device_target) {
        const fs::path pci_dir = drm_root.parent_path() / "pci_devices" / pci_bdf;
        fs::create_directories(pci_dir);
        fs::create_directory_symlink(pci_dir, card_dir / "device");
    } else {
        // Dangling relative symlink mirroring sysfs layout ("../../../0000:07:00.0").
        fs::create_symlink(fs::path("../../../" + pci_bdf), card_dir / "device");
    }

    for (const auto& [conn_name, enabled_text] : connectors) {
        const fs::path conn_dir = card_dir / (card_name + "-" + conn_name);
        fs::create_directories(conn_dir);
        if (!enabled_text.empty()) {
            write_file(conn_dir / "enabled", enabled_text);
        }
    }
}

void test_pci_bdf_formatting_and_normalization(shelf_test::TestContext& ctx) {
    ctx.check(gpu::format_pci_bdf(0, 7, 0) == "0000:07:00.0",
              "format_pci_bdf standard R9700 BDF");
    ctx.check(gpu::format_pci_bdf(0x1a, 0xc3, 0x1f, 3) == "001a:c3:1f.3",
              "format_pci_bdf lowercase hex padding");
    ctx.check(gpu::format_pci_bdf(-1, 0, 0).empty(),
              "format_pci_bdf rejects negative domain");
    ctx.check(gpu::format_pci_bdf(0, 256, 0).empty(),
              "format_pci_bdf rejects out-of-range bus");
    ctx.check(gpu::format_pci_bdf(0, 0, 32).empty(),
              "format_pci_bdf rejects out-of-range device");
    ctx.check(gpu::format_pci_bdf(0, 0, 0, 8).empty(),
              "format_pci_bdf rejects out-of-range function");
    ctx.check(gpu::normalize_pci_bdf("  0000:C1:00.0\n") == "0000:c1:00.0",
              "normalize_pci_bdf trims and lowercases");
}

void test_drm_mock_scenarios(shelf_test::TestContext& ctx) {
    // 1. Single-R9700 + V620 headless workstation layout (DP x4 disabled + Writeback-3 disabled).
    {
        ScopedTempDir tmp;
        const fs::path drm = tmp.path / "drm";
        add_mock_card(drm, "card0", "0000:43:00.0", {{"Writeback-1", "disabled\n"}}, false);
        add_mock_card(drm, "card1", "0000:03:00.0", {{"Writeback-2", "disabled\n"}}, false);
        add_mock_card(drm, "card2", "0000:07:00.0", {
            {"DP-1", "disabled\n"},
            {"DP-2", "disabled\n"},
            {"DP-3", "disabled\n"},
            {"DP-4", "disabled\n"},
            {"Writeback-3", "disabled\n"},
        }, true);

        const auto r9700 = gpu::detect_display_output_for_pci_bdf("0000:07:00.0", drm);
        ctx.check(r9700.state == gpu::DisplayOutputState::Headless,
                  "R9700 with DPx4 disabled + Writeback-3 disabled is Headless");
        ctx.check(r9700.card_name == "card2", "matched card2");
        ctx.check(r9700.non_writeback_connectors_checked == 4u,
                  "checked 4 non-Writeback connectors (Writeback excluded)");
        ctx.check(r9700.active_connector.empty(), "no active connector when Headless");

        // Writeback-only card (no physical display connectors) falls back conservatively to Unknown.
        const auto wb_only = gpu::detect_display_output_for_pci_bdf("0000:43:00.0", drm);
        ctx.check(wb_only.state == gpu::DisplayOutputState::Unknown,
                  "Writeback-only card resolves to Unknown");
        ctx.check(wb_only.non_writeback_connectors_checked == 0u,
                  "Writeback-only card has 0 non-Writeback connectors");
    }

    // 2. Multi-GPU server with active iGPU HDMI-A-1 + 4 headless R9700s (strict PCI BDF matching).
    {
        ScopedTempDir tmp;
        const fs::path drm = tmp.path / "drm";
        add_mock_card(drm, "card0", "0000:c1:00.0", {
            {"HDMI-A-1", "enabled\n"},
            {"DP-1", "disabled\n"},
        }, true);
        const std::vector<std::string> r9700_bdfs = {
            "0000:03:00.0", "0000:07:00.0", "0000:43:00.0", "0000:83:00.0"
        };
        for (size_t i = 0u; i < r9700_bdfs.size(); ++i) {
            add_mock_card(drm, "card" + std::to_string(i + 1u), r9700_bdfs[i], {
                {"DP-1", "disabled\n"},
                {"DP-2", "disabled\n"},
                {"Writeback-1", "disabled\n"},
            }, (i % 2u) == 0u);
        }

        for (const auto& bdf : r9700_bdfs) {
            const auto info = gpu::detect_display_output_for_pci_bdf(bdf, drm);
            ctx.check(info.state == gpu::DisplayOutputState::Headless,
                      "multi-GPU headless R9700 unaffected by active iGPU");
        }
        const auto igpu = gpu::detect_display_output_for_pci_bdf("0000:C1:00.0", drm);
        ctx.check(igpu.state == gpu::DisplayOutputState::ConnectedDisplay,
                  "active iGPU detected as ConnectedDisplay (case-insensitive BDF)");
        ctx.check(igpu.active_connector == "HDMI-A-1",
                  "active iGPU records HDMI-A-1 connector");
    }

    // 3. Shared desktop GPU (DP-1 enabled + DP-2 disabled, whitespace trimming).
    {
        ScopedTempDir tmp;
        const fs::path drm = tmp.path / "drm";
        add_mock_card(drm, "card0", "0000:07:00.0", {
            {"DP-1", "  enabled \r\n"},
            {"DP-2", "disabled\n"},
        }, false);

        const auto info = gpu::detect_display_output_for_pci_bdf("0000:07:00.0", drm);
        ctx.check(info.state == gpu::DisplayOutputState::ConnectedDisplay,
                  "shared desktop GPU with DP-1 enabled is ConnectedDisplay");
        ctx.check(info.active_connector == "DP-1", "records DP-1 as active connector");
    }

    // 4. Writeback enabled false-positive guard.
    {
        ScopedTempDir tmp;
        const fs::path drm = tmp.path / "drm";
        add_mock_card(drm, "card0", "0000:07:00.0", {
            {"DP-1", "disabled\n"},
            {"Writeback-1", "enabled\n"},
        }, true);

        const auto info = gpu::detect_display_output_for_pci_bdf("0000:07:00.0", drm);
        ctx.check(info.state == gpu::DisplayOutputState::Headless,
                  "Writeback-1 enabled is ignored and does not trigger false positive");
        ctx.check(info.non_writeback_connectors_checked == 1u,
                  "only DP-1 counted as non-Writeback connector");
    }

    {
        ScopedTempDir tmp;
        const fs::path drm = tmp.path / "drm";
        add_mock_card(drm, "card8", "000A:BC:1F.3", {
            {"DP-1", "disabled"}, {"DP-2", ""}, {"Writeback-2", "enabled"}}, true);
        auto state = [&] {
            return gpu::detect_display_output_for_pci_bdf("000a:bc:1f.3", drm).state;
        };
        ctx.check(state() == gpu::DisplayOutputState::Unknown, "partial DRM visibility");
        write_file(drm / "card8/card8-DP-2/enabled", "unknown");
        ctx.check(state() == gpu::DisplayOutputState::Unknown, "unexpected DRM status");
        write_file(drm / "card8/card8-DP-2/enabled", "disabled");
        ctx.check(state() == gpu::DisplayOutputState::Headless, "nonzero PCI function");
        ctx.check(gpu::detect_display_output_for_pci_bdf("000a:bc:1f.0", drm).state ==
                      gpu::DisplayOutputState::Unknown, "different PCI function");
        for (const auto* bad : {"000a:bc:20.0", "000a:bc:1f.8", "000a:bc:1g.3", "bc:1f.3"}) {
            ctx.check(gpu::normalize_pci_bdf(bad).empty(), "invalid PCI BDF");
        }
    }

    // 5. Missing root, BDF mismatch, empty connectors, missing enabled file, empty BDF -> Unknown.
    {
        ScopedTempDir tmp;
        const fs::path missing_drm = tmp.path / "does_not_exist";
        ctx.check(gpu::detect_display_output_for_pci_bdf("0000:07:00.0", missing_drm).state ==
                      gpu::DisplayOutputState::Unknown,
                  "non-existent sysfs root returns Unknown");

        const fs::path drm = tmp.path / "drm";
        add_mock_card(drm, "card0", "0000:07:00.0", {}, true);
        add_mock_card(drm, "card1", "0000:08:00.0", {{"DP-1", ""}}, true);

        ctx.check(gpu::detect_display_output_for_pci_bdf("0000:99:00.0", drm).state ==
                      gpu::DisplayOutputState::Unknown,
                  "unmatched PCI BDF returns Unknown");
        ctx.check(gpu::detect_display_output_for_pci_bdf("0000:07:00.0", drm).state ==
                      gpu::DisplayOutputState::Unknown,
                  "card with empty connectors returns Unknown");
        ctx.check(gpu::detect_display_output_for_pci_bdf("0000:08:00.0", drm).state ==
                      gpu::DisplayOutputState::Unknown,
                  "connector missing enabled file returns Unknown");
        ctx.check(gpu::detect_display_output_for_pci_bdf("", drm).state ==
                      gpu::DisplayOutputState::Unknown,
                  "empty PCI BDF returns Unknown");
    }
}

void test_real_sysfs_drm_smoke(shelf_test::TestContext& ctx) {
    const fs::path drm_root("/sys/class/drm");
    std::error_code ec;
    if (!fs::exists(drm_root, ec) || ec || !fs::is_directory(drm_root, ec) || ec) {
        // Still validate missing/unaccessible path behavior without failing on container hosts.
        const auto res = gpu::detect_display_output_for_pci_bdf("0000:00:00.0", drm_root);
        ctx.check(res.state == gpu::DisplayOutputState::Unknown,
                  "missing host /sys/class/drm safely returns Unknown");
        return;
    }

    // Dynamically discover any card<N> on the host (no hardcoded host-specific BDF).
    uint32_t cards_inspected = 0u;
    for (const auto& entry : fs::directory_iterator(drm_root, ec)) {
        if (ec) break;
        const std::string name = entry.path().filename().string();
        if (name.size() <= 4u || name.rfind("card", 0u) != 0u ||
            name.find('-') != std::string::npos) {
            continue;
        }
        std::error_code link_ec;
        const fs::path target = fs::read_symlink(entry.path() / "device", link_ec);
        if (link_ec) continue;
        const std::string bdf = target.filename().string();
        if (bdf.empty()) continue;

        const auto info = gpu::detect_display_output_for_pci_bdf(bdf, drm_root);
        const bool valid_state =
            info.state == gpu::DisplayOutputState::Unknown ||
            info.state == gpu::DisplayOutputState::Headless ||
            info.state == gpu::DisplayOutputState::ConnectedDisplay;
        ctx.check(valid_state && info.card_name == name,
                  "host /sys/class/drm card parses without crash");
        ++cards_inspected;
    }
    ctx.check(!ec, "host /sys/class/drm directory iteration completed cleanly");
    (void)cards_inspected;
}

mcu::McuHardwareContext make_hw(
    const std::string& arch,
    gpu::DisplayOutputState state,
    const std::string& bdf = "0000:07:00.0",
    const std::string& connector = "") {
    mcu::McuHardwareContext hw{};
    hw.gcn_arch = arch;
    hw.display.state = state;
    hw.display.pci_bdf = bdf;
    hw.display.active_connector = connector;
    return hw;
}

void test_mcu_policy_matrix(shelf_test::TestContext& ctx) {
    // 1. SHELF_MCU=auto (and unset) x {Headless, ConnectedDisplay, Unknown} x {gfx1201, gfx1200, gfx1030}
    for (const auto& master_opt : std::vector<std::optional<std::string>>{
             std::nullopt, std::string(""), std::string("auto"), std::string("AUTO")}) {
        mcu::McuPolicyEnvInputs env{};
        env.shelf_mcu = master_opt;

        // gfx1201 + Headless -> enabled
        {
            const auto hw = make_hw("gfx1201", gpu::DisplayOutputState::Headless);
            const auto res = mcu::resolve_mcu_policy(env, hw);
            ctx.check(res.master_mode == mcu::McuMasterMode::Auto && !res.master_invalid,
                      "auto mode parsed");
            ctx.check(res.master_enabled && res.disable_reason == mcu::McuAutoDisableReason::None,
                      "auto + gfx1201 + Headless enables master");
            ctx.check(res.mcu_mtp_mode == 2u && res.mcu_batch_decode && res.mcu_shared_wgp &&
                          res.mcu_batch_mtp,
                      "auto + gfx1201 + Headless sets mtp=2, batch_decode=true, shared_wgp=true, batch_mtp=true");
            ctx.check(!res.should_log_auto_disabled && !res.should_log_display_opt_in_warn &&
                          !res.should_log_invalid_master,
                      "auto + gfx1201 + Headless produces no warning");
        }

        // gfx1201 with target feature suffix + Headless -> enabled
        {
            const auto hw = make_hw("gfx1201:sramecc-:xnack-", gpu::DisplayOutputState::Headless);
            const auto res = mcu::resolve_mcu_policy(env, hw);
            ctx.check(res.master_enabled && res.mcu_mtp_mode == 2u,
                      "auto handles gfx1201 feature suffix");
        }

        // gfx1201 + ConnectedDisplay -> disabled + notice
        {
            const auto hw = make_hw("gfx1201", gpu::DisplayOutputState::ConnectedDisplay,
                                    "0000:07:00.0", "DP-1");
            const auto res = mcu::resolve_mcu_policy(env, hw);
            ctx.check(!res.master_enabled &&
                          res.disable_reason == mcu::McuAutoDisableReason::DisplayConnected,
                      "auto + gfx1201 + ConnectedDisplay disables master");
            ctx.check(res.mcu_mtp_mode == 0u && !res.mcu_batch_decode && !res.mcu_shared_wgp &&
                          !res.mcu_batch_mtp,
                      "auto + gfx1201 + ConnectedDisplay turns all MCU features off");
            ctx.check(res.should_log_auto_disabled && !res.should_log_display_opt_in_warn,
                      "auto + gfx1201 + ConnectedDisplay triggers one-time notice");
            const std::string notice = mcu::format_mcu_policy_notice(res, hw);
            ctx.check(notice.find("0000:07:00.0") != std::string::npos &&
                          notice.find("DP-1") != std::string::npos &&
                          notice.find("SHELF_MCU=1") != std::string::npos,
                      "ConnectedDisplay auto-disable notice includes BDF, connector, opt-in hint");
        }

        // gfx1201 + Unknown -> conservative OFF + notice
        {
            const auto hw = make_hw("gfx1201", gpu::DisplayOutputState::Unknown, "0000:07:00.0");
            const auto res = mcu::resolve_mcu_policy(env, hw);
            ctx.check(!res.master_enabled &&
                          res.disable_reason == mcu::McuAutoDisableReason::DisplayUnknown,
                      "auto + gfx1201 + Unknown conservatively disables master");
            ctx.check(res.mcu_mtp_mode == 0u && !res.mcu_batch_decode && !res.mcu_shared_wgp &&
                          !res.mcu_batch_mtp,
                      "auto + gfx1201 + Unknown turns all MCU features off");
            ctx.check(res.should_log_auto_disabled,
                      "auto + gfx1201 + Unknown triggers one-time notice");
            const std::string notice = mcu::format_mcu_policy_notice(res, hw);
            ctx.check(notice.find("0000:07:00.0") != std::string::npos &&
                          notice.find("SHELF_MCU=1") != std::string::npos,
                      "Unknown display notice includes BDF and opt-in hint");
        }

        // gfx1200 (experimental 16-WGP), gfx1030, empty arch -> disabled in auto
        for (const auto& arch : std::vector<std::string>{"gfx1200", "gfx1030", ""}) {
            for (const auto state : {gpu::DisplayOutputState::Headless,
                                     gpu::DisplayOutputState::ConnectedDisplay,
                                     gpu::DisplayOutputState::Unknown}) {
                const auto hw = make_hw(arch, state, "0000:07:00.0", "DP-1");
                const auto res = mcu::resolve_mcu_policy(env, hw);
                ctx.check(!res.master_enabled &&
                              res.disable_reason == mcu::McuAutoDisableReason::UnsupportedArch,
                          "auto disables unsupported arch");
                ctx.check(res.mcu_mtp_mode == 0u && !res.mcu_batch_decode && !res.mcu_shared_wgp &&
                              !res.mcu_batch_mtp,
                          "auto unsupported arch turns all features off");
                ctx.check(!res.should_log_auto_disabled,
                          "auto unsupported arch does not emit display-disabled notice");
            }
        }
    }

    // 2. SHELF_MCU=0 / off / false -> forced OFF
    for (const auto& off_val : {"0", "off", "OFF", "false", "False"}) {
        mcu::McuPolicyEnvInputs env{};
        env.shelf_mcu = std::string(off_val);
        const auto hw = make_hw("gfx1201", gpu::DisplayOutputState::Headless);
        const auto res = mcu::resolve_mcu_policy(env, hw);
        ctx.check(res.master_mode == mcu::McuMasterMode::Off && !res.master_invalid &&
                      !res.master_enabled &&
                      res.disable_reason == mcu::McuAutoDisableReason::MasterOff,
                  "SHELF_MCU=0/off/false forces master OFF");
        ctx.check(res.mcu_mtp_mode == 0u && !res.mcu_batch_decode && !res.mcu_shared_wgp &&
                      !res.mcu_batch_mtp,
                  "SHELF_MCU=0 disables all MCU features");
        ctx.check(!res.should_log_auto_disabled && !res.should_log_invalid_master,
                  "SHELF_MCU=0 emits no warning");
    }

    // 3. SHELF_MCU=1 / on / true -> opt-in enabled (warning on ConnectedDisplay)
    for (const auto& on_val : {"1", "on", "ON", "true", "True"}) {
        mcu::McuPolicyEnvInputs env{};
        env.shelf_mcu = std::string(on_val);

        const auto hw_headless = make_hw("gfx1201", gpu::DisplayOutputState::Headless);
        const auto r_headless = mcu::resolve_mcu_policy(env, hw_headless);
        ctx.check(r_headless.master_mode == mcu::McuMasterMode::On && r_headless.master_enabled &&
                      r_headless.mcu_mtp_mode == 2u && r_headless.mcu_batch_decode &&
                      r_headless.mcu_shared_wgp && r_headless.mcu_batch_mtp &&
                      !r_headless.should_log_display_opt_in_warn,
                  "SHELF_MCU=1 on headless gfx1201 enables without display warning");

        const auto hw_disp = make_hw("gfx1201", gpu::DisplayOutputState::ConnectedDisplay,
                                     "0000:07:00.0", "DP-1");
        const auto r_disp = mcu::resolve_mcu_policy(env, hw_disp);
        ctx.check(r_disp.master_enabled && r_disp.mcu_mtp_mode == 2u &&
                      r_disp.mcu_batch_decode && r_disp.mcu_shared_wgp &&
                      r_disp.mcu_batch_mtp && r_disp.should_log_display_opt_in_warn,
                  "SHELF_MCU=1 on display-attached gfx1201 enables with warning");
        const std::string warn = mcu::format_mcu_policy_notice(r_disp, hw_disp);
        ctx.check(warn.find("warning:") != std::string::npos &&
                      warn.find("0000:07:00.0") != std::string::npos &&
                      warn.find("DP-1") != std::string::npos,
                  "SHELF_MCU=1 display warning includes BDF and connector");

        // gfx1200 opt-in allowed at policy level (runtime 16-WGP guard enforces safety).
        const auto hw_1200 = make_hw("gfx1200", gpu::DisplayOutputState::Headless);
        const auto r_1200 = mcu::resolve_mcu_policy(env, hw_1200);
        ctx.check(r_1200.master_enabled && r_1200.mcu_mtp_mode == 2u && r_1200.mcu_batch_mtp,
                  "SHELF_MCU=1 allows experimental gfx1200 opt-in (16-WGP guard respected)");

        // Non-RDNA4 stays disabled even under SHELF_MCU=1.
        const auto hw_1030 = make_hw("gfx1030", gpu::DisplayOutputState::Headless);
        const auto r_1030 = mcu::resolve_mcu_policy(env, hw_1030);
        ctx.check(!r_1030.master_enabled &&
                      r_1030.disable_reason == mcu::McuAutoDisableReason::UnsupportedArch &&
                      r_1030.mcu_mtp_mode == 0u && !r_1030.mcu_batch_mtp,
                  "SHELF_MCU=1 keeps non-RDNA4 (gfx1030) disabled");
    }

    // 4. Invalid SHELF_MCU values -> safe fallback OFF
    for (const auto& bad_val : {"2", "yes", "no", "disabled", "garbage"}) {
        mcu::McuPolicyEnvInputs env{};
        env.shelf_mcu = std::string(bad_val);
        const auto hw = make_hw("gfx1201", gpu::DisplayOutputState::Headless);
        const auto res = mcu::resolve_mcu_policy(env, hw);
        ctx.check(res.master_mode == mcu::McuMasterMode::Off && res.master_invalid &&
                      !res.master_enabled &&
                      res.disable_reason == mcu::McuAutoDisableReason::InvalidMasterValue &&
                      res.mcu_mtp_mode == 0u && !res.mcu_batch_decode && !res.mcu_shared_wgp &&
                      !res.mcu_batch_mtp && res.should_log_invalid_master,
                  "invalid SHELF_MCU value safely falls back to OFF");
        const std::string notice =
            mcu::format_mcu_policy_notice(res, hw, std::string_view(bad_val));
        ctx.check(notice.find(bad_val) != std::string::npos,
                  "invalid SHELF_MCU notice echoes unrecognized value");
    }

    // 5. Individual env overrides (precedence contract)
    {
        const auto hw_headless = make_hw("gfx1201", gpu::DisplayOutputState::Headless);

        // SHELF_MCU=auto + SHELF_MCU_MTP=0 -> only MTP OFF
        mcu::McuPolicyEnvInputs e1{};
        e1.shelf_mcu = "auto";
        e1.shelf_mcu_mtp = "0";
        const auto r1 = mcu::resolve_mcu_policy(e1, hw_headless);
        ctx.check(r1.mcu_mtp_mode == 0u && r1.mcu_batch_decode && r1.mcu_shared_wgp,
                  "SHELF_MCU=auto + SHELF_MCU_MTP=0 disables only MTP");

        // SHELF_MCU=auto + SHELF_MCU_MTP=1 -> verify-only MTP
        mcu::McuPolicyEnvInputs e2{};
        e2.shelf_mcu = "auto";
        e2.shelf_mcu_mtp = "1";
        const auto r2 = mcu::resolve_mcu_policy(e2, hw_headless);
        ctx.check(r2.mcu_mtp_mode == 1u && r2.mcu_batch_decode && r2.mcu_shared_wgp,
                  "SHELF_MCU=auto + SHELF_MCU_MTP=1 selects verify-only MTP");

        // SHELF_MCU=auto + SHELF_MCU_BATCH_DECODE=0 -> only batch decode OFF
        mcu::McuPolicyEnvInputs e3{};
        e3.shelf_mcu = "auto";
        e3.shelf_mcu_batch_decode = "0";
        const auto r3 = mcu::resolve_mcu_policy(e3, hw_headless);
        ctx.check(r3.mcu_mtp_mode == 2u && !r3.mcu_batch_decode && r3.mcu_shared_wgp,
                  "SHELF_MCU=auto + SHELF_MCU_BATCH_DECODE=0 disables only batch decode");

        // SHELF_MCU=auto + SHELF_MCU_SHARED_WGP=0 -> only shared WGP OFF
        mcu::McuPolicyEnvInputs e4{};
        e4.shelf_mcu = "auto";
        e4.shelf_mcu_shared_wgp = "0";
        const auto r4 = mcu::resolve_mcu_policy(e4, hw_headless);
        ctx.check(r4.mcu_mtp_mode == 2u && r4.mcu_batch_decode && !r4.mcu_shared_wgp,
                  "SHELF_MCU=auto + SHELF_MCU_SHARED_WGP=0 disables only shared WGP");

        // SHELF_MCU=0 + SHELF_MCU_MTP=2 -> explicit individual override takes precedence
        mcu::McuPolicyEnvInputs e5{};
        e5.shelf_mcu = "0";
        e5.shelf_mcu_mtp = "2";
        const auto r5 = mcu::resolve_mcu_policy(e5, hw_headless);
        ctx.check(r5.mcu_mtp_mode == 2u && !r5.mcu_batch_decode && !r5.mcu_shared_wgp,
                  "SHELF_MCU=0 + SHELF_MCU_MTP=2 honors explicit individual MTP=2");

        // SHELF_MCU=0 + SHELF_MCU_BATCH_DECODE=1 -> explicit individual override takes precedence
        mcu::McuPolicyEnvInputs e6{};
        e6.shelf_mcu = "0";
        e6.shelf_mcu_batch_decode = "1";
        const auto r6 = mcu::resolve_mcu_policy(e6, hw_headless);
        ctx.check(r6.mcu_mtp_mode == 0u && r6.mcu_batch_decode && !r6.mcu_shared_wgp,
                  "SHELF_MCU=0 + SHELF_MCU_BATCH_DECODE=1 honors explicit batch decode");

        // SHELF_MCU=1 + SHELF_MCU_MTP=0 -> explicit MTP=0 overrides master=1
        mcu::McuPolicyEnvInputs e7{};
        e7.shelf_mcu = "1";
        e7.shelf_mcu_mtp = "0";
        const auto r7 = mcu::resolve_mcu_policy(e7, hw_headless);
        ctx.check(r7.mcu_mtp_mode == 0u && r7.mcu_batch_decode && r7.mcu_shared_wgp,
                  "SHELF_MCU=1 + SHELF_MCU_MTP=0 overrides only MTP");

        // SHELF_MCU=auto + ConnectedDisplay + explicit SHELF_MCU_MTP=2 -> opt-in with display warning
        const auto hw_disp = make_hw("gfx1201", gpu::DisplayOutputState::ConnectedDisplay,
                                     "0000:07:00.0", "DP-1");
        mcu::McuPolicyEnvInputs e8{};
        e8.shelf_mcu = "auto";
        e8.shelf_mcu_mtp = "2";
        const auto r8 = mcu::resolve_mcu_policy(e8, hw_disp);
        ctx.check(r8.mcu_mtp_mode == 2u && !r8.mcu_batch_decode && !r8.mcu_shared_wgp &&
                      r8.should_log_display_opt_in_warn && !r8.should_log_auto_disabled,
                  "explicit SHELF_MCU_MTP=2 on display-attached GPU emits opt-in warning");

        // SHELF_MCU=auto + SHELF_MCU_BATCH_MTP=0 -> only batch MTP OFF
        mcu::McuPolicyEnvInputs e9{};
        e9.shelf_mcu = "auto";
        e9.shelf_mcu_batch_mtp = "0";
        const auto r9 = mcu::resolve_mcu_policy(e9, hw_headless);
        ctx.check(r9.mcu_mtp_mode == 2u && r9.mcu_batch_decode && r9.mcu_shared_wgp &&
                      !r9.mcu_batch_mtp,
                  "SHELF_MCU=auto + SHELF_MCU_BATCH_MTP=0 disables only batch MTP");

        // SHELF_MCU=0 + SHELF_MCU_BATCH_MTP=1 -> explicit batch MTP override takes precedence
        mcu::McuPolicyEnvInputs e10{};
        e10.shelf_mcu = "0";
        e10.shelf_mcu_batch_mtp = "1";
        const auto r10 = mcu::resolve_mcu_policy(e10, hw_headless);
        ctx.check(r10.mcu_mtp_mode == 0u && !r10.mcu_batch_decode && !r10.mcu_shared_wgp &&
                      r10.mcu_batch_mtp,
                  "SHELF_MCU=0 + SHELF_MCU_BATCH_MTP=1 honors explicit batch MTP");

        // SHELF_MCU=auto + ConnectedDisplay + explicit SHELF_MCU_BATCH_MTP=1 -> opt-in warn
        mcu::McuPolicyEnvInputs e11{};
        e11.shelf_mcu = "auto";
        e11.shelf_mcu_batch_mtp = "1";
        const auto r11 = mcu::resolve_mcu_policy(e11, hw_disp);
        ctx.check(r11.mcu_mtp_mode == 0u && !r11.mcu_batch_decode && !r11.mcu_shared_wgp &&
                      r11.mcu_batch_mtp && r11.should_log_display_opt_in_warn &&
                      !r11.should_log_auto_disabled,
                  "explicit SHELF_MCU_BATCH_MTP=1 on display-attached GPU emits opt-in warning");
    }
}

void test_runtime_env_wrappers_cpu_only(shelf_test::TestContext& ctx) {
    ScopedEnvGuard g_master("SHELF_MCU");
    ScopedEnvGuard g_mtp("SHELF_MCU_MTP");
    ScopedEnvGuard g_batch("SHELF_MCU_BATCH_DECODE");
    ScopedEnvGuard g_shared("SHELF_MCU_SHARED_WGP");
    ScopedEnvGuard g_bmtp("SHELF_MCU_BATCH_MTP");

    // Explicit individual overrides and SHELF_MCU=0 never require GPU access.
    setenv("SHELF_MCU", "0", 1);
    unsetenv("SHELF_MCU_MTP");
    unsetenv("SHELF_MCU_BATCH_DECODE");
    unsetenv("SHELF_MCU_SHARED_WGP");
    unsetenv("SHELF_MCU_BATCH_MTP");
    ctx.check(mcu::mcu_mtp_resolved_mode() == 0u, "runtime SHELF_MCU=0 -> mtp=0");
    ctx.check(!mcu::mcu_batch_decode_enabled(), "runtime SHELF_MCU=0 -> batch_decode=false");
    ctx.check(!mcu::gpu_mcu_shared_wgp_env_enabled(), "runtime SHELF_MCU=0 -> shared_wgp=false");
    ctx.check(!mcu::mcu_batch_mtp_resolved_enabled(), "runtime SHELF_MCU=0 -> batch_mtp=false");

    // Existing test compatibility: explicit SHELF_MCU_MTP=0 forces OFF even when SHELF_MCU=auto/1.
    unsetenv("SHELF_MCU");
    setenv("SHELF_MCU_MTP", "0", 1);
    setenv("SHELF_MCU_BATCH_DECODE", "0", 1);
    setenv("SHELF_MCU_SHARED_WGP", "0", 1);
    setenv("SHELF_MCU_BATCH_MTP", "0", 1);
    ctx.check(mcu::mcu_mtp_resolved_mode() == 0u,
              "explicit SHELF_MCU_MTP=0 forces OFF under unset SHELF_MCU");
    ctx.check(!mcu::mcu_batch_decode_enabled(),
              "explicit SHELF_MCU_BATCH_DECODE=0 forces OFF under unset SHELF_MCU");
    ctx.check(!mcu::gpu_mcu_shared_wgp_env_enabled(),
              "explicit SHELF_MCU_SHARED_WGP=0 forces OFF under unset SHELF_MCU");
    ctx.check(!mcu::mcu_batch_mtp_resolved_enabled(),
              "explicit SHELF_MCU_BATCH_MTP=0 forces OFF under unset SHELF_MCU");

    setenv("SHELF_MCU", "1", 1);
    ctx.check(mcu::mcu_mtp_resolved_mode() == 0u,
              "explicit SHELF_MCU_MTP=0 forces OFF under SHELF_MCU=1");
    ctx.check(!mcu::mcu_batch_decode_enabled(),
              "explicit SHELF_MCU_BATCH_DECODE=0 forces OFF under SHELF_MCU=1");
    ctx.check(!mcu::gpu_mcu_shared_wgp_env_enabled(),
              "explicit SHELF_MCU_SHARED_WGP=0 forces OFF under SHELF_MCU=1");
    ctx.check(!mcu::mcu_batch_mtp_resolved_enabled(),
              "explicit SHELF_MCU_BATCH_MTP=0 forces OFF under SHELF_MCU=1");

    // Explicit individual opt-in under SHELF_MCU=0
    setenv("SHELF_MCU", "0", 1);
    setenv("SHELF_MCU_MTP", "1", 1);
    ctx.check(mcu::mcu_mtp_resolved_mode() == 1u, "explicit SHELF_MCU_MTP=1 -> 1");
    setenv("SHELF_MCU_MTP", "2", 1);
    ctx.check(mcu::mcu_mtp_resolved_mode() == 2u, "explicit SHELF_MCU_MTP=2 -> 2");
    setenv("SHELF_MCU_BATCH_DECODE", "1", 1);
    ctx.check(mcu::mcu_batch_decode_enabled(), "explicit SHELF_MCU_BATCH_DECODE=1 -> true");
    setenv("SHELF_MCU_SHARED_WGP", "1", 1);
    ctx.check(mcu::gpu_mcu_shared_wgp_env_enabled(), "explicit SHELF_MCU_SHARED_WGP=1 -> true");
    setenv("SHELF_MCU_BATCH_MTP", "1", 1);
    ctx.check(mcu::mcu_batch_mtp_resolved_enabled(), "explicit SHELF_MCU_BATCH_MTP=1 -> true");

    // Invalid SHELF_MCU safely falls back to OFF when individual vars are unset.
    setenv("SHELF_MCU", "invalid_value", 1);
    unsetenv("SHELF_MCU_MTP");
    unsetenv("SHELF_MCU_BATCH_DECODE");
    unsetenv("SHELF_MCU_SHARED_WGP");
    unsetenv("SHELF_MCU_BATCH_MTP");
    ctx.check(mcu::mcu_mtp_resolved_mode() == 0u && !mcu::mcu_batch_decode_enabled() &&
                  !mcu::gpu_mcu_shared_wgp_env_enabled() && !mcu::mcu_batch_mtp_resolved_enabled(),
              "invalid SHELF_MCU runtime wrappers safely fall back to OFF");
}

void test_common_wgp_grid_and_capacity_helpers(shelf_test::TestContext& ctx) {
    ctx.check(mcu::gpu_mcu_shared_wgp_grid(32u) == 128u, "32-WGP shared grid == 128");
    ctx.check(mcu::gpu_mcu_isolated_wgp_grid(32u, 1u) == 124u, "32-WGP isolated grid == 124");
    ctx.check(mcu::gpu_mcu_shared_wgp_grid(28u) == 112u, "28-WGP shared grid == 112");
    ctx.check(mcu::gpu_mcu_isolated_wgp_grid(28u, 1u) == 108u, "28-WGP isolated grid == 108");
    ctx.check(mcu::gpu_mcu_shared_wgp_grid(16u) == 64u, "16-WGP shared grid == 64");
    ctx.check(mcu::gpu_mcu_isolated_wgp_grid(16u, 1u) == 60u, "16-WGP isolated grid == 60");
    ctx.check(mcu::gpu_mcu_isolated_wgp_grid(1u, 1u) == 0u, "isolated grid 0 when total <= control");
    ctx.check(mcu::gpu_mcu_isolated_wgp_grid(0u, 1u) == 0u, "isolated grid 0 when total == 0");

    mcu::GpuMcuSharedWgpKernelResource fsm{};
    fsm.threads_per_block = 256u;
    fsm.vgpr_count = 193u;
    fsm.lds_bytes = 18u * 1024u;
    fsm.max_blocks_per_wgp = 3u;

    mcu::GpuMcuSharedWgpKernelResource w120{};
    w120.threads_per_block = 256u;
    w120.vgpr_count = 120u;
    w120.lds_bytes = 12360u;
    w120.max_blocks_per_wgp = 5u;

    const auto cap28_guard = mcu::gpu_mcu_compute_shared_wgp_capacity(
        28u, 1u, fsm, w120, mcu::gpu_mcu_shared_wgp_grid(28u));
    ctx.check(!cap28_guard.safe_for_shared_wgp && cap28_guard.total_coop_capacity == 0u,
              "28-WGP SKU stays safely guarded by kGpuMcuRequiredWgps until enabled");

    mcu::GpuMcuSharedWgpKernelResource w168{};
    w168.threads_per_block = 256u;
    w168.vgpr_count = 168u;
    w168.lds_bytes = 12360u;
    w168.max_blocks_per_wgp = 4u;
    const auto cap32_heavy = mcu::gpu_mcu_compute_shared_wgp_capacity(
        32u, 1u, fsm, w168, mcu::gpu_mcu_shared_wgp_grid(32u));
    ctx.check(!cap32_heavy.safe_for_shared_wgp &&
                  cap32_heavy.total_coop_capacity < mcu::gpu_mcu_shared_wgp_grid(32u),
              "32-WGP SKU heavy VGPR=168 falls back to isolated 31-WGP");

    mcu::GpuMcuSharedWgpKernelResource w_lds64k{};
    w_lds64k.threads_per_block = 256u;
    w_lds64k.vgpr_count = 96u;
    w_lds64k.lds_bytes = 65536u;
    w_lds64k.max_blocks_per_wgp = 2u;
    const auto cap32_lds = mcu::gpu_mcu_compute_shared_wgp_capacity(
        32u, 1u, fsm, w_lds64k, mcu::gpu_mcu_shared_wgp_grid(32u));
    ctx.check(!cap32_lds.safe_for_shared_wgp,
              "32-WGP SKU 64KB LDS falls back to isolated 31-WGP");
}

void test_mcu_mtp_c1_auto_dynk4_policy(shelf_test::TestContext& ctx) {
    using mcu::McuMtpDynKEnvMode;
    using mcu::parse_mcu_mtp_dyn_k_env;
    using mcu::resolve_mcu_mtp_c1_auto_policy;

    ctx.check(parse_mcu_mtp_dyn_k_env(std::nullopt, std::nullopt) == McuMtpDynKEnvMode::Auto,
              "dyn_k env unset -> Auto");
    ctx.check(parse_mcu_mtp_dyn_k_env(" ", "") == McuMtpDynKEnvMode::Auto,
              "dyn_k env blank -> Auto");
    ctx.check(parse_mcu_mtp_dyn_k_env("0", std::nullopt) == McuMtpDynKEnvMode::ForceOff,
              "SHELF_MCU_MTP_DYN_K=0 -> ForceOff");
    ctx.check(parse_mcu_mtp_dyn_k_env("1", std::nullopt) == McuMtpDynKEnvMode::ForceOn,
              "SHELF_MCU_MTP_DYN_K=1 -> ForceOn");
    ctx.check(parse_mcu_mtp_dyn_k_env(std::nullopt, "0") == McuMtpDynKEnvMode::ForceOff,
              "SHELF_MTP_DYN_K=0 alias -> ForceOff");
    ctx.check(parse_mcu_mtp_dyn_k_env(std::nullopt, "1") == McuMtpDynKEnvMode::ForceOn,
              "SHELF_MTP_DYN_K=1 alias -> ForceOn");
    ctx.check(parse_mcu_mtp_dyn_k_env("0", "1") == McuMtpDynKEnvMode::ForceOff,
              "SHELF_MCU_MTP_DYN_K takes precedence over SHELF_MTP_DYN_K");
    ctx.check(parse_mcu_mtp_dyn_k_env("1", "0") == McuMtpDynKEnvMode::ForceOn,
              "SHELF_MCU_MTP_DYN_K=1 overrides SHELF_MTP_DYN_K=0");

    const auto def = resolve_mcu_mtp_c1_auto_policy(2u, false, 2u, McuMtpDynKEnvMode::Auto, 64u);
    ctx.check(def.drafts == 4u && def.dyn_k,
              "auto 1-layer c=1 MCU=2 promotes to K=4 + Dyn-K");

    const auto def_unbounded = resolve_mcu_mtp_c1_auto_policy(2u, false, 2u, McuMtpDynKEnvMode::Auto, 0u);
    ctx.check(def_unbounded.drafts == 4u && def_unbounded.dyn_k,
              "auto 1-layer c=1 MCU=2 with budget=0 promotes to K=4 + Dyn-K");

    const auto env_off = resolve_mcu_mtp_c1_auto_policy(2u, false, 2u, McuMtpDynKEnvMode::ForceOff, 64u);
    ctx.check(env_off.drafts == 2u && !env_off.dyn_k,
              "DYN_K=0 in auto mode reverts to fixed K=2");

    const auto explicit_k2 = resolve_mcu_mtp_c1_auto_policy(2u, true, 2u, McuMtpDynKEnvMode::Auto, 64u);
    ctx.check(explicit_k2.drafts == 2u && !explicit_k2.dyn_k,
              "explicit --mtp-drafts 2 stays fixed K=2 with Dyn-K OFF");

    const auto explicit_k2_on = resolve_mcu_mtp_c1_auto_policy(2u, true, 2u, McuMtpDynKEnvMode::ForceOn, 64u);
    ctx.check(explicit_k2_on.drafts == 2u && explicit_k2_on.dyn_k,
              "explicit --mtp-drafts 2 + DYN_K=1 keeps K=2 with Dyn-K ON");

    const auto explicit_k4 = resolve_mcu_mtp_c1_auto_policy(4u, true, 2u, McuMtpDynKEnvMode::Auto, 64u);
    ctx.check(explicit_k4.drafts == 4u && !explicit_k4.dyn_k,
              "explicit --mtp-drafts 4 keeps fixed K=4 with Dyn-K OFF");

    const auto mode1 = resolve_mcu_mtp_c1_auto_policy(2u, false, 1u, McuMtpDynKEnvMode::Auto, 64u);
    ctx.check(mode1.drafts == 2u && !mode1.dyn_k,
              "MCU mode 1 does not promote to K=4 + Dyn-K");

    const auto tight_budget = resolve_mcu_mtp_c1_auto_policy(2u, false, 2u, McuMtpDynKEnvMode::Auto, 4u);
    ctx.check(tight_budget.drafts == 2u && !tight_budget.dyn_k,
              "spec_verify_budget=4 prevents promoting c=1 to K=4 (M=5)");

    const auto exact_budget = resolve_mcu_mtp_c1_auto_policy(2u, false, 2u, McuMtpDynKEnvMode::Auto, 5u);
    ctx.check(exact_budget.drafts == 4u && exact_budget.dyn_k,
              "five verify rows are sufficient for automatic K=4");
    const auto disabled = resolve_mcu_mtp_c1_auto_policy(2u, false, 0u, McuMtpDynKEnvMode::Auto);
    ctx.check(disabled.drafts == 2u && !disabled.dyn_k, "MCU off keeps the base width");

    const auto multi_layer = resolve_mcu_mtp_c1_auto_policy(7u, false, 2u, McuMtpDynKEnvMode::Auto, 64u);
    ctx.check(multi_layer.drafts == 7u && !multi_layer.dyn_k,
              "non-K2 base drafts remain unchanged");

    ScopedEnvGuard g_primary("SHELF_MCU_MTP_DYN_K");
    ScopedEnvGuard g_alias("SHELF_MTP_DYN_K");
    unsetenv("SHELF_MCU_MTP_DYN_K");
    unsetenv("SHELF_MTP_DYN_K");
    ctx.check(mcu::read_mcu_mtp_dyn_k_env() == McuMtpDynKEnvMode::Auto,
              "read_mcu_mtp_dyn_k_env unset -> Auto");
    setenv("SHELF_MTP_DYN_K", "0", 1);
    ctx.check(mcu::read_mcu_mtp_dyn_k_env() == McuMtpDynKEnvMode::ForceOff,
              "read_mcu_mtp_dyn_k_env SHELF_MTP_DYN_K=0 -> ForceOff");
    setenv("SHELF_MCU_MTP_DYN_K", "1", 1);
    ctx.check(mcu::read_mcu_mtp_dyn_k_env() == McuMtpDynKEnvMode::ForceOn,
              "read_mcu_mtp_dyn_k_env primary overrides alias");
}

}  // namespace

int main() {
    shelf_test::TestContext ctx;
    test_pci_bdf_formatting_and_normalization(ctx);
    test_drm_mock_scenarios(ctx);
    test_real_sysfs_drm_smoke(ctx);
    test_mcu_policy_matrix(ctx);
    test_runtime_env_wrappers_cpu_only(ctx);
    test_common_wgp_grid_and_capacity_helpers(ctx);
    test_mcu_mtp_c1_auto_dynk4_policy(ctx);
    return ctx.finish("test_gpu_mcu_policy_cpu");
}
