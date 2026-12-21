#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>

namespace shelf::runtime {

struct PcieSwitchTopology4 {
    bool symmetric = false;
    std::array<std::uint8_t, 4u> intra{1u, 0u, 3u, 2u};
    std::array<std::uint8_t, 4u> cross{2u, 3u, 0u, 1u};
    std::array<std::uint8_t, 4u> diag{3u, 2u, 1u, 0u};
    std::array<std::uint8_t, 4u> switch_id{0u, 0u, 1u, 1u};
    std::array<std::uint8_t, 4u> half_owner{0u, 1u, 0u, 1u};
};

PcieSwitchTopology4 resolve_switch_topology_4(
    const std::array<std::string, 4u>& sysfs_paths) noexcept;

PcieSwitchTopology4 detect_switch_topology_4(std::span<const int> devices);

}
