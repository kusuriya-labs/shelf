#include <shelf/runtime/gpu_mcu/mcu_policy.h>

#include <hip/hip_runtime.h>

#include <array>
#include <atomic>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace shelf::runtime::gpu_mcu {
namespace {

constexpr size_t kMaxCachedDevices = 32u;

std::string trim_ascii(std::string_view sv) {
    size_t begin = 0u;
    while (begin < sv.size() && std::isspace(static_cast<unsigned char>(sv[begin])) != 0) {
        ++begin;
    }
    size_t end = sv.size();
    while (end > begin && std::isspace(static_cast<unsigned char>(sv[end - 1u])) != 0) {
        --end;
    }
    return std::string(sv.substr(begin, end - begin));
}

std::string to_lower_ascii(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (char ch : sv) {
        out.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    return out;
}

std::string base_gcn_arch(std::string_view arch) {
    const std::string trimmed = trim_ascii(arch);
    const size_t colon = trimmed.find(':');
    return to_lower_ascii(colon == std::string::npos
                              ? std::string_view(trimmed)
                              : std::string_view(trimmed).substr(0u, colon));
}

bool parse_explicit_bool_override(std::string_view raw) noexcept {
    try {
        const std::string lower = to_lower_ascii(trim_ascii(raw));
        return lower == "1" || lower == "on" || lower == "true";
    } catch (...) {
        return false;
    }
}

uint32_t parse_explicit_mtp_override(std::string_view raw) noexcept {
    try {
        const std::string lower = to_lower_ascii(trim_ascii(raw));
        if (lower == "2") return 2u;
        if (lower == "1") return 1u;
        return 0u;
    } catch (...) {
        return 0u;
    }
}

bool has_non_empty_value(const std::optional<std::string>& opt) noexcept {
    if (!opt.has_value()) return false;
    for (char ch : *opt) {
        if (std::isspace(static_cast<unsigned char>(ch)) == 0) {
            return true;
        }
    }
    return false;
}

std::optional<std::string> getenv_optional(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr) return std::nullopt;
    return std::string(raw);
}

bool env_non_empty_raw(const char* raw) noexcept {
    if (raw == nullptr) return false;
    while (*raw != '\0') {
        if (std::isspace(static_cast<unsigned char>(*raw)) == 0) {
            return true;
        }
        ++raw;
    }
    return false;
}

enum StartupLogBit : uint32_t {
    kLogBitInvalidMaster = 1u << 0u,
    kLogBitAutoDisabled = 1u << 1u,
    kLogBitDisplayOptInWarn = 1u << 2u,
};

std::atomic<uint32_t> g_emitted_log_mask{0u};

void maybe_emit_startup_log(
    const McuPolicyResolution& policy,
    const McuHardwareContext& hw,
    std::optional<std::string_view> raw_master_env) noexcept {
    try {
        uint32_t bit = 0u;
        if (policy.should_log_invalid_master) {
            bit = kLogBitInvalidMaster;
        } else if (policy.should_log_auto_disabled) {
            bit = kLogBitAutoDisabled;
        } else if (policy.should_log_display_opt_in_warn) {
            bit = kLogBitDisplayOptInWarn;
        } else {
            return;
        }
        if ((g_emitted_log_mask.fetch_or(bit, std::memory_order_acq_rel) & bit) != 0u) {
            return;
        }
        const std::string msg = format_mcu_policy_notice(policy, hw, raw_master_env);
        if (!msg.empty()) {
            std::fprintf(stderr, "%s\n", msg.c_str());
        }
    } catch (...) {
    }
}

std::mutex g_hw_cache_mutex;
std::array<std::atomic<bool>, kMaxCachedDevices> g_hw_cached{};
std::array<McuHardwareContext, kMaxCachedDevices> g_hw_cache{};

}  // namespace

McuMasterMode parse_mcu_master_mode(
    std::optional<std::string_view> value,
    bool& invalid_out) noexcept {
    invalid_out = false;
    if (!value.has_value()) {
        return McuMasterMode::Auto;
    }
    try {
        const std::string lower = to_lower_ascii(trim_ascii(*value));
        if (lower.empty() || lower == "auto") {
            return McuMasterMode::Auto;
        }
        if (lower == "1" || lower == "on" || lower == "true") {
            return McuMasterMode::On;
        }
        if (lower == "0" || lower == "off" || lower == "false") {
            return McuMasterMode::Off;
        }
        invalid_out = true;
        return McuMasterMode::Off;
    } catch (...) {
        invalid_out = true;
        return McuMasterMode::Off;
    }
}

McuPolicyResolution resolve_mcu_policy(
    const McuPolicyEnvInputs& env,
    const McuHardwareContext& hw) noexcept {
    McuPolicyResolution out{};
    try {
        std::optional<std::string_view> master_sv;
        if (env.shelf_mcu.has_value()) {
            master_sv = std::string_view(*env.shelf_mcu);
        }
        bool invalid_master = false;
        out.master_mode = parse_mcu_master_mode(master_sv, invalid_master);
        out.master_invalid = invalid_master;

        const std::string arch = base_gcn_arch(hw.gcn_arch);
        const bool is_gfx1201 = (arch == "gfx1201");
        const bool is_gfx1200 = (arch == "gfx1200");

        if (out.master_mode == McuMasterMode::Off) {
            out.master_enabled = false;
            if (invalid_master) {
                out.disable_reason = McuAutoDisableReason::InvalidMasterValue;
                out.should_log_invalid_master = true;
            } else {
                out.disable_reason = McuAutoDisableReason::MasterOff;
            }
        } else if (out.master_mode == McuMasterMode::Auto) {
            if (!is_gfx1201) {
                out.master_enabled = false;
                out.disable_reason = McuAutoDisableReason::UnsupportedArch;
            } else if (hw.display.state == shelf::gpu::DisplayOutputState::Headless) {
                out.master_enabled = true;
                out.disable_reason = McuAutoDisableReason::None;
            } else if (hw.display.state == shelf::gpu::DisplayOutputState::ConnectedDisplay) {
                out.master_enabled = false;
                out.disable_reason = McuAutoDisableReason::DisplayConnected;
            } else {
                out.master_enabled = false;
                out.disable_reason = McuAutoDisableReason::DisplayUnknown;
            }
        } else {
            // McuMasterMode::On (explicit opt-in): allow gfx1201 and experimental gfx1200
            // (existing 16-WGP capacity guards remain enforced at runtime); non-RDNA4 stays off.
            if (is_gfx1201 || is_gfx1200) {
                out.master_enabled = true;
                out.disable_reason = McuAutoDisableReason::None;
            } else {
                out.master_enabled = false;
                out.disable_reason = McuAutoDisableReason::UnsupportedArch;
            }
        }

        // Base defaults from master resolution.
        out.mcu_mtp_mode = out.master_enabled ? 2u : 0u;
        out.mcu_batch_decode = out.master_enabled;
        out.mcu_shared_wgp = out.master_enabled;
        out.mcu_batch_mtp = out.master_enabled;
        out.mcu_flashnext = out.master_enabled && out.master_mode == McuMasterMode::On;

        // Explicit individual env overrides take precedence over master defaults.
        if (has_non_empty_value(env.shelf_mcu_mtp)) {
            out.mcu_mtp_mode = parse_explicit_mtp_override(*env.shelf_mcu_mtp);
        }
        if (has_non_empty_value(env.shelf_mcu_batch_decode)) {
            out.mcu_batch_decode = parse_explicit_bool_override(*env.shelf_mcu_batch_decode);
        }
        if (has_non_empty_value(env.shelf_mcu_shared_wgp)) {
            out.mcu_shared_wgp = parse_explicit_bool_override(*env.shelf_mcu_shared_wgp);
        }
        if (has_non_empty_value(env.shelf_mcu_batch_mtp)) {
            out.mcu_batch_mtp = parse_explicit_bool_override(*env.shelf_mcu_batch_mtp);
        }
        if (has_non_empty_value(env.shelf_mcu_flashnext)) {
            out.mcu_flashnext = parse_explicit_bool_override(*env.shelf_mcu_flashnext);
        }

        const bool any_execution_enabled =
            (out.mcu_mtp_mode != 0u) || out.mcu_batch_decode || out.mcu_batch_mtp || out.mcu_flashnext;
        const bool display_connected =
            (hw.display.state == shelf::gpu::DisplayOutputState::ConnectedDisplay);

        if (out.master_mode == McuMasterMode::Auto && is_gfx1201) {
            if (display_connected) {
                if (any_execution_enabled) {
                    out.should_log_display_opt_in_warn = true;
                } else {
                    out.should_log_auto_disabled = true;
                }
            } else if (hw.display.state == shelf::gpu::DisplayOutputState::Unknown) {
                if (!any_execution_enabled) {
                    out.should_log_auto_disabled = true;
                }
            }
        } else if (display_connected && any_execution_enabled) {
            out.should_log_display_opt_in_warn = true;
        }
    } catch (...) {
        out = McuPolicyResolution{};
        out.master_mode = McuMasterMode::Off;
        out.disable_reason = McuAutoDisableReason::MasterOff;
    }
    return out;
}

std::string format_mcu_policy_notice(
    const McuPolicyResolution& policy,
    const McuHardwareContext& hw,
    std::optional<std::string_view> raw_master_env) {
    const std::string bdf = hw.display.pci_bdf.empty() ? "unknown" : hw.display.pci_bdf;
    const std::string connector =
        hw.display.active_connector.empty() ? "unknown" : hw.display.active_connector;

    if (policy.should_log_invalid_master) {
        const std::string raw = raw_master_env.has_value() ? trim_ascii(*raw_master_env) : "";
        return "[shelf][gpu-mcu] warning: unrecognized SHELF_MCU value \"" + raw +
               "\"; falling back to disabled (expected auto|1|0)";
    }
    if (policy.should_log_auto_disabled) {
        if (hw.display.state == shelf::gpu::DisplayOutputState::ConnectedDisplay) {
            return "[shelf][gpu-mcu] SHELF_MCU=auto disabled on display-attached GPU (" +
                   bdf + ", " + connector +
                   "); set SHELF_MCU=1 to opt in (note: persistent GPU-MCU kernels may affect desktop display responsiveness)";
        }
        return "[shelf][gpu-mcu] SHELF_MCU=auto disabled because display output state for GPU (" +
               bdf +
               ") is unknown; set SHELF_MCU=1 to opt in (note: persistent GPU-MCU kernels may affect desktop display responsiveness)";
    }
    if (policy.should_log_display_opt_in_warn) {
        return "[shelf][gpu-mcu] warning: GPU-MCU enabled on display-attached GPU (" +
               bdf + ", " + connector +
               "); persistent GPU-MCU kernels may affect desktop display responsiveness";
    }
    return {};
}

McuPolicyEnvInputs read_mcu_policy_env_inputs() {
    McuPolicyEnvInputs env{};
    env.shelf_mcu = getenv_optional("SHELF_MCU");
    env.shelf_mcu_mtp = getenv_optional("SHELF_MCU_MTP");
    env.shelf_mcu_batch_decode = getenv_optional("SHELF_MCU_BATCH_DECODE");
    env.shelf_mcu_shared_wgp = getenv_optional("SHELF_MCU_SHARED_WGP");
    env.shelf_mcu_batch_mtp = getenv_optional("SHELF_MCU_BATCH_MTP");
    env.shelf_mcu_flashnext = getenv_optional("SHELF_MCU_FLASHNEXT");
    return env;
}

McuHardwareContext probe_mcu_hardware_context(
    int device,
    const std::filesystem::path& sysfs_drm_root) noexcept {
    McuHardwareContext hw{};
    try {
        int resolved_device = device;
        if (resolved_device < 0) {
            if (hipGetDevice(&resolved_device) != hipSuccess || resolved_device < 0) {
                return hw;
            }
        }
        const bool use_cache = (sysfs_drm_root == "/sys/class/drm") &&
                               (resolved_device >= 0) &&
                               (static_cast<size_t>(resolved_device) < kMaxCachedDevices);
        if (use_cache && g_hw_cached[static_cast<size_t>(resolved_device)].load(std::memory_order_acquire)) {
            std::lock_guard<std::mutex> lock(g_hw_cache_mutex);
            return g_hw_cache[static_cast<size_t>(resolved_device)];
        }

        hipDeviceProp_t props{};
        if (hipGetDeviceProperties(&props, resolved_device) != hipSuccess) {
            return hw;
        }
        hw.gcn_arch = props.gcnArchName;
        hw.display = shelf::gpu::detect_display_output_for_hip_device(resolved_device, sysfs_drm_root);

        if (use_cache) {
            std::lock_guard<std::mutex> lock(g_hw_cache_mutex);
            g_hw_cache[static_cast<size_t>(resolved_device)] = hw;
            g_hw_cached[static_cast<size_t>(resolved_device)].store(true, std::memory_order_release);
        }
    } catch (...) {
        hw = McuHardwareContext{};
    }
    return hw;
}

McuPolicyResolution resolve_runtime_mcu_policy(
    int device,
    bool emit_startup_log) noexcept {
    try {
        const McuPolicyEnvInputs env = read_mcu_policy_env_inputs();
        std::optional<std::string_view> master_sv;
        if (env.shelf_mcu.has_value()) {
            master_sv = std::string_view(*env.shelf_mcu);
        }
        bool invalid_master = false;
        const McuMasterMode mode = parse_mcu_master_mode(master_sv, invalid_master);

        // Avoid unnecessary HIP/sysfs probing when master is explicitly OFF (or invalid)
        // and no individual execution override was requested.
        const bool any_individual_env =
            has_non_empty_value(env.shelf_mcu_mtp) ||
            has_non_empty_value(env.shelf_mcu_batch_decode) ||
            has_non_empty_value(env.shelf_mcu_batch_mtp) ||
            has_non_empty_value(env.shelf_mcu_flashnext);
        McuHardwareContext hw{};
        if (mode != McuMasterMode::Off || (any_individual_env && device >= 0)) {
            hw = probe_mcu_hardware_context(device);
        }

        const McuPolicyResolution res = resolve_mcu_policy(env, hw);
        if (emit_startup_log) {
            maybe_emit_startup_log(res, hw, master_sv);
        }
        return res;
    } catch (...) {
        McuPolicyResolution fallback{};
        fallback.master_mode = McuMasterMode::Off;
        fallback.disable_reason = McuAutoDisableReason::MasterOff;
        return fallback;
    }
}

uint32_t mcu_mtp_resolved_mode(int device) noexcept {
    const char* explicit_mtp = std::getenv("SHELF_MCU_MTP");
    if (env_non_empty_raw(explicit_mtp)) {
        return parse_explicit_mtp_override(explicit_mtp);
    }
    const char* raw_master = std::getenv("SHELF_MCU");
    bool invalid = false;
    const McuMasterMode mode = parse_mcu_master_mode(
        raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt,
        invalid);
    if (mode == McuMasterMode::Off) {
        if (invalid) {
            McuPolicyResolution res{};
            res.master_mode = McuMasterMode::Off;
            res.master_invalid = true;
            res.disable_reason = McuAutoDisableReason::InvalidMasterValue;
            res.should_log_invalid_master = true;
            maybe_emit_startup_log(
                res, McuHardwareContext{},
                raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt);
        }
        return 0u;
    }
    return resolve_runtime_mcu_policy(device, /*emit_startup_log=*/true).mcu_mtp_mode;
}

bool mcu_batch_decode_resolved_enabled(int device) noexcept {
    const char* explicit_batch = std::getenv("SHELF_MCU_BATCH_DECODE");
    if (env_non_empty_raw(explicit_batch)) {
        return parse_explicit_bool_override(explicit_batch);
    }
    const char* raw_master = std::getenv("SHELF_MCU");
    bool invalid = false;
    const McuMasterMode mode = parse_mcu_master_mode(
        raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt,
        invalid);
    if (mode == McuMasterMode::Off) {
        if (invalid) {
            McuPolicyResolution res{};
            res.master_mode = McuMasterMode::Off;
            res.master_invalid = true;
            res.disable_reason = McuAutoDisableReason::InvalidMasterValue;
            res.should_log_invalid_master = true;
            maybe_emit_startup_log(
                res, McuHardwareContext{},
                raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt);
        }
        return false;
    }
    return resolve_runtime_mcu_policy(device, /*emit_startup_log=*/true).mcu_batch_decode;
}

bool mcu_shared_wgp_resolved_enabled(int device) noexcept {
    const char* explicit_shared = std::getenv("SHELF_MCU_SHARED_WGP");
    if (env_non_empty_raw(explicit_shared)) {
        return parse_explicit_bool_override(explicit_shared);
    }
    const char* raw_master = std::getenv("SHELF_MCU");
    bool invalid = false;
    const McuMasterMode mode = parse_mcu_master_mode(
        raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt,
        invalid);
    if (mode == McuMasterMode::Off) {
        if (invalid) {
            McuPolicyResolution res{};
            res.master_mode = McuMasterMode::Off;
            res.master_invalid = true;
            res.disable_reason = McuAutoDisableReason::InvalidMasterValue;
            res.should_log_invalid_master = true;
            maybe_emit_startup_log(
                res, McuHardwareContext{},
                raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt);
        }
        return false;
    }
    return resolve_runtime_mcu_policy(device, /*emit_startup_log=*/true).mcu_shared_wgp;
}

bool mcu_batch_mtp_resolved_enabled(int device) noexcept {
    const char* explicit_batch_mtp = std::getenv("SHELF_MCU_BATCH_MTP");
    if (env_non_empty_raw(explicit_batch_mtp)) {
        return parse_explicit_bool_override(explicit_batch_mtp);
    }
    const char* raw_master = std::getenv("SHELF_MCU");
    bool invalid = false;
    const McuMasterMode mode = parse_mcu_master_mode(
        raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt,
        invalid);
    if (mode == McuMasterMode::Off) {
        if (invalid) {
            McuPolicyResolution res{};
            res.master_mode = McuMasterMode::Off;
            res.master_invalid = true;
            res.disable_reason = McuAutoDisableReason::InvalidMasterValue;
            res.should_log_invalid_master = true;
            maybe_emit_startup_log(
                res, McuHardwareContext{},
                raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt);
        }
        return false;
    }
    return resolve_runtime_mcu_policy(device, /*emit_startup_log=*/true).mcu_batch_mtp;
}

bool mcu_flashnext_resolved_enabled(int device) noexcept {
    const char* explicit_fn = std::getenv("SHELF_MCU_FLASHNEXT");
    if (env_non_empty_raw(explicit_fn)) {
        return parse_explicit_bool_override(explicit_fn);
    }
    const char* raw_master = std::getenv("SHELF_MCU");
    bool invalid = false;
    const McuMasterMode mode = parse_mcu_master_mode(
        raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt,
        invalid);
    if (mode == McuMasterMode::Off) {
        if (invalid) {
            McuPolicyResolution res{};
            res.master_mode = McuMasterMode::Off;
            res.master_invalid = true;
            res.disable_reason = McuAutoDisableReason::InvalidMasterValue;
            res.should_log_invalid_master = true;
            maybe_emit_startup_log(
                res, McuHardwareContext{},
                raw_master != nullptr ? std::optional<std::string_view>(raw_master) : std::nullopt);
        }
        return false;
    }
    if (mode != McuMasterMode::On) return false;
    if (device < 0) return true;
    return resolve_runtime_mcu_policy(device, /*emit_startup_log=*/true).mcu_flashnext;
}

McuMtpDynKEnvMode parse_mcu_mtp_dyn_k_env(
    std::optional<std::string_view> shelf_mcu_mtp_dyn_k,
    std::optional<std::string_view> shelf_mtp_dyn_k) noexcept {
    try {
        auto parse_one = [](std::optional<std::string_view> val) -> std::optional<McuMtpDynKEnvMode> {
            if (!val.has_value()) return std::nullopt;
            const std::string t = trim_ascii(*val);
            if (t.empty()) return std::nullopt;
            return (t == "0") ? McuMtpDynKEnvMode::ForceOff : McuMtpDynKEnvMode::ForceOn;
        };
        if (auto primary = parse_one(shelf_mcu_mtp_dyn_k); primary.has_value()) {
            return *primary;
        }
        if (auto alias = parse_one(shelf_mtp_dyn_k); alias.has_value()) {
            return *alias;
        }
        return McuMtpDynKEnvMode::Auto;
    } catch (...) {
        return McuMtpDynKEnvMode::Auto;
    }
}

McuMtpDynKEnvMode read_mcu_mtp_dyn_k_env() noexcept {
    return McuMtpDynKEnvMode::Auto;
}

McuMtpC1AutoPolicy resolve_mcu_mtp_c1_auto_policy(
    uint32_t base_drafts,
    bool explicit_drafts,
    uint32_t mcu_mtp_mode,
    McuMtpDynKEnvMode dyn_k_env,
    uint32_t max_verify_budget) noexcept {
    McuMtpC1AutoPolicy out{};
    out.drafts = base_drafts;
    out.dyn_k = (dyn_k_env == McuMtpDynKEnvMode::ForceOn);
    if (mcu_mtp_mode != 2u || explicit_drafts || base_drafts != 2u) {
        return out;
    }
    if (dyn_k_env == McuMtpDynKEnvMode::ForceOff) {
        return out;
    }
    if (max_verify_budget != 0u && max_verify_budget < 5u) {
        return out;
    }
    out.drafts = 4u;
    out.dyn_k = true;
    return out;
}

}  // namespace shelf::runtime::gpu_mcu
