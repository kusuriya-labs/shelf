#pragma once

#include <shelf/core/gpu/display_output.h>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace shelf::runtime::gpu_mcu {

enum class McuMasterMode : uint8_t {
    Auto = 0,
    On = 1,
    Off = 2,
};

enum class McuAutoDisableReason : uint8_t {
    None = 0,
    MasterOff = 1,
    InvalidMasterValue = 2,
    UnsupportedArch = 3,
    DisplayConnected = 4,
    DisplayUnknown = 5,
};

struct McuPolicyEnvInputs {
    std::optional<std::string> shelf_mcu;
    std::optional<std::string> shelf_mcu_mtp;
    std::optional<std::string> shelf_mcu_batch_decode;
    std::optional<std::string> shelf_mcu_shared_wgp;
    std::optional<std::string> shelf_mcu_batch_mtp;
    std::optional<std::string> shelf_mcu_flashnext;
};

struct McuHardwareContext {
    std::string gcn_arch;
    shelf::gpu::DisplayOutputInfo display;
};

struct McuPolicyResolution {
    McuMasterMode master_mode = McuMasterMode::Auto;
    bool master_invalid = false;
    bool master_enabled = false;
    McuAutoDisableReason disable_reason = McuAutoDisableReason::None;

    uint32_t mcu_mtp_mode = 0u;
    bool mcu_batch_decode = false;
    bool mcu_shared_wgp = false;
    bool mcu_batch_mtp = false;
    bool mcu_flashnext = false;

    bool should_log_auto_disabled = false;
    bool should_log_display_opt_in_warn = false;
    bool should_log_invalid_master = false;
};

// Pure parser for `SHELF_MCU` (`auto` when unset/empty, `1|on|true`, `0|off|false`).
// Any unrecognized value safely falls back to `McuMasterMode::Off` with `invalid_out = true`.
McuMasterMode parse_mcu_master_mode(
    std::optional<std::string_view> value,
    bool& invalid_out) noexcept;

// Pure policy resolver (no getenv, no HIP, no filesystem I/O).
// Precedence: explicit non-empty individual env vars override the resolved `SHELF_MCU`
// master default for that specific feature.
McuPolicyResolution resolve_mcu_policy(
    const McuPolicyEnvInputs& env,
    const McuHardwareContext& hw) noexcept;

// Format the concise one-line stderr startup notice/warning for a resolved policy,
// or an empty string if no notice is needed.
std::string format_mcu_policy_notice(
    const McuPolicyResolution& policy,
    const McuHardwareContext& hw,
    std::optional<std::string_view> raw_master_env = std::nullopt);

// Read `SHELF_MCU*` policy environment variables from the current process.
McuPolicyEnvInputs read_mcu_policy_env_inputs();

// Probe HIP device architecture + Linux DRM display output state (cached per device
// when using the default `/sys/class/drm` root).
McuHardwareContext probe_mcu_hardware_context(
    int device = -1,
    const std::filesystem::path& sysfs_drm_root = "/sys/class/drm") noexcept;

// Resolve unified GPU-MCU policy for the current process and device, optionally
// emitting the one-time stderr startup notice/warning.
McuPolicyResolution resolve_runtime_mcu_policy(
    int device = -1,
    bool emit_startup_log = true) noexcept;

// Fast-path per-feature queries wired through the unified `SHELF_MCU` policy.
uint32_t mcu_mtp_resolved_mode(int device = -1) noexcept;
bool mcu_batch_decode_resolved_enabled(int device = -1) noexcept;
bool mcu_shared_wgp_resolved_enabled(int device = -1) noexcept;
bool mcu_batch_mtp_resolved_enabled(int device = -1) noexcept;
bool mcu_flashnext_resolved_enabled(int device = -1) noexcept;

enum class McuMtpDynKEnvMode : uint8_t {
    Auto = 0,
    ForceOn = 1,
    ForceOff = 2,
};

struct McuMtpC1AutoPolicy {
    uint32_t drafts = 0u;
    bool dyn_k = false;
};

McuMtpDynKEnvMode parse_mcu_mtp_dyn_k_env(
    std::optional<std::string_view> shelf_mcu_mtp_dyn_k,
    std::optional<std::string_view> shelf_mtp_dyn_k = std::nullopt) noexcept;

McuMtpDynKEnvMode read_mcu_mtp_dyn_k_env() noexcept;

McuMtpC1AutoPolicy resolve_mcu_mtp_c1_auto_policy(
    uint32_t base_drafts,
    bool explicit_drafts,
    uint32_t mcu_mtp_mode,
    McuMtpDynKEnvMode dyn_k_env,
    uint32_t max_verify_budget = 0u) noexcept;

}  // namespace shelf::runtime::gpu_mcu
