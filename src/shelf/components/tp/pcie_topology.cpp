#include <shelf/components/tp/pcie_topology.h>

#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <cctype>
#include <climits>
#include <cstdlib>

namespace shelf::runtime {

namespace {

std::size_t pcie_common_prefix_depth(const std::string& a, const std::string& b) noexcept {
    if (a.empty() || b.empty()) return 0u;
    const std::size_t lim = std::min(a.size(), b.size());
    std::size_t depth = 0u;
    std::size_t i = 0u;
    while (i < lim && a[i] == b[i]) {
        if (a[i] == '/') ++depth;
        ++i;
    }
    return depth;
}

}

PcieSwitchTopology4 resolve_switch_topology_4(
    const std::array<std::string, 4u>& sysfs_paths) noexcept {
    const std::array<std::array<std::uint8_t, 4u>, 3u> matchings{{
        {{0u, 1u, 2u, 3u}},
        {{0u, 2u, 1u, 3u}},
        {{0u, 3u, 1u, 2u}},
    }};
    std::size_t best_idx = 0u;
    std::size_t best_score = 0u;
    for (std::size_t m = 0u; m < 3u; ++m) {
        const auto& p = matchings[m];
        const std::size_t score =
            pcie_common_prefix_depth(sysfs_paths[p[0]], sysfs_paths[p[1]]) +
            pcie_common_prefix_depth(sysfs_paths[p[2]], sysfs_paths[p[3]]);
        if (score > best_score) {
            best_score = score;
            best_idx = m;
        }
    }
    const auto& chosen = matchings[best_idx];
    const std::uint8_t p0 = chosen[0];
    const std::uint8_t p1 = chosen[1];
    const std::uint8_t q0 = chosen[2];
    const std::uint8_t q1 = chosen[3];

    PcieSwitchTopology4 topo{};
    const auto depth = [&](std::uint8_t a, std::uint8_t b) {
        return pcie_common_prefix_depth(sysfs_paths[a], sysfs_paths[b]);
    };
    const std::size_t across =
        std::max({depth(p0, q0), depth(p0, q1), depth(p1, q0), depth(p1, q1)});
    topo.symmetric =
        depth(p0, p1) == depth(q0, q1) && depth(p0, p1) > across &&
        sysfs_paths[p0] != sysfs_paths[p1] && sysfs_paths[q0] != sysfs_paths[q1];
    topo.intra[p0] = p1;
    topo.intra[p1] = p0;
    topo.intra[q0] = q1;
    topo.intra[q1] = q0;
    topo.cross[p0] = q0;
    topo.cross[q0] = p0;
    topo.cross[p1] = q1;
    topo.cross[q1] = p1;
    topo.diag[p0] = q1;
    topo.diag[q1] = p0;
    topo.diag[p1] = q0;
    topo.diag[q0] = p1;
    topo.switch_id[p0] = 0u;
    topo.switch_id[p1] = 0u;
    topo.switch_id[q0] = 1u;
    topo.switch_id[q1] = 1u;
    topo.half_owner[p0] = 0u;
    topo.half_owner[q0] = 0u;
    topo.half_owner[p1] = 1u;
    topo.half_owner[q1] = 1u;
    return topo;
}

PcieSwitchTopology4 detect_switch_topology_4(std::span<const int> devices) {
    if (devices.size() != 4u) return PcieSwitchTopology4{};
    std::array<std::string, 4u> paths{};
    for (std::size_t r = 0u; r < 4u; ++r) {
        char bdf[64]{};
        if (hipDeviceGetPCIBusId(bdf, static_cast<int>(sizeof(bdf)), devices[r]) != hipSuccess) {
            continue;
        }
        std::string lower(bdf);
        for (char& ch : lower) {
            ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        }
        const std::string sysfs = "/sys/bus/pci/devices/" + lower;
        char resolved[PATH_MAX]{};
        if (realpath(sysfs.c_str(), resolved) != nullptr) {
            paths[r] = resolved;
        }
    }
    return resolve_switch_topology_4(paths);
}

}
