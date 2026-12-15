#pragma once

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace shelf::gpu {

enum class DisplayOutputState : uint8_t {
    Unknown = 0,
    Headless = 1,
    ConnectedDisplay = 2,
};

struct DisplayOutputInfo {
    DisplayOutputState state = DisplayOutputState::Unknown;
    std::string pci_bdf;
    std::string card_name;
    std::string active_connector;
    uint32_t non_writeback_connectors_checked = 0u;
};

// Format PCI BDF as lowercase "dddd:bb:dd.f" (function defaults to 0).
// Returns empty string if any component is out of range.
std::string format_pci_bdf(
    int pci_domain_id,
    int pci_bus_id,
    int pci_device_id,
    int pci_function = 0);

// Normalize a PCI BDF string (trim ASCII whitespace and lowercase).
std::string normalize_pci_bdf(std::string_view bdf);

// Inspect Linux DRM sysfs under `sysfs_drm_root` (default "/sys/class/drm") for the exact
// GPU matching `pci_bdf`. Writeback connectors (`*-Writeback-*`) are excluded.
// Conservative behavior: returns DisplayOutputState::Unknown whenever sysfs or the
// matching card cannot be inspected or has no readable non-Writeback connectors.
DisplayOutputInfo detect_display_output_for_pci_bdf(
    std::string_view pci_bdf,
    const std::filesystem::path& sysfs_drm_root = "/sys/class/drm") noexcept;

// Query HIP device properties for `device` (or the current HIP device when `device < 0`)
// and inspect Linux DRM sysfs for that GPU's PCI BDF.
DisplayOutputInfo detect_display_output_for_hip_device(
    int device = -1,
    const std::filesystem::path& sysfs_drm_root = "/sys/class/drm") noexcept;

}  // namespace shelf::gpu
