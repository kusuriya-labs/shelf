#include <shelf/core/gpu/display_output.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <vector>

namespace shelf::gpu {
namespace {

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

bool is_drm_card_name(std::string_view name) noexcept {
    if (name.size() <= 4u || name.substr(0u, 4u) != "card") {
        return false;
    }
    for (size_t i = 4u; i < name.size(); ++i) {
        if (std::isdigit(static_cast<unsigned char>(name[i])) == 0) {
            return false;
        }
    }
    return true;
}

bool is_writeback_connector(std::string_view connector_name) {
    const std::string lower = to_lower_ascii(connector_name);
    return lower == "writeback" || lower.rfind("writeback-", 0u) == 0u;
}

std::string path_basename_stripped(const std::filesystem::path& p) {
    std::string raw = p.string();
    while (raw.size() > 1u && raw.back() == '/') {
        raw.pop_back();
    }
    return std::filesystem::path(raw).filename().string();
}

std::string resolve_card_pci_bdf(const std::filesystem::path& card_path) {
    namespace fs = std::filesystem;
    const fs::path device_link = card_path / "device";
    std::error_code ec;

    const fs::path canonical_target = fs::canonical(device_link, ec);
    if (!ec) {
        return normalize_pci_bdf(path_basename_stripped(canonical_target));
    }

    ec.clear();
    const fs::path symlink_target = fs::read_symlink(device_link, ec);
    if (!ec) {
        return normalize_pci_bdf(path_basename_stripped(symlink_target));
    }

    return {};
}

bool read_trimmed_file(const std::filesystem::path& file_path, std::string& out) {
    std::ifstream ifs(file_path);
    if (!ifs.is_open()) {
        return false;
    }
    std::string content(
        (std::istreambuf_iterator<char>(ifs)),
        std::istreambuf_iterator<char>());
    if (ifs.bad()) {
        return false;
    }
    out = trim_ascii(content);
    return true;
}

}  // namespace

std::string format_pci_bdf(
    int pci_domain_id,
    int pci_bus_id,
    int pci_device_id,
    int pci_function) {
    if (pci_domain_id < 0 || pci_domain_id > 0xffff ||
        pci_bus_id < 0 || pci_bus_id > 0xff ||
        pci_device_id < 0 || pci_device_id > 0x1f ||
        pci_function < 0 || pci_function > 7) {
        return {};
    }
    char buf[32];
    const int n = std::snprintf(
        buf, sizeof(buf), "%04x:%02x:%02x.%x",
        pci_domain_id, pci_bus_id, pci_device_id, pci_function);
    if (n <= 0 || static_cast<size_t>(n) >= sizeof(buf)) {
        return {};
    }
    return std::string(buf, static_cast<size_t>(n));
}

std::string normalize_pci_bdf(std::string_view bdf) {
    const std::string value = to_lower_ascii(trim_ascii(bdf));
    if (value.size() != 12u || value[4] != ':' || value[7] != ':' || value[10] != '.' ||
        value[8] > '1' || value[11] > '7') return {};
    for (size_t i = 0; i < value.size(); ++i) {
        if (i != 4u && i != 7u && i != 10u &&
            !std::isxdigit(static_cast<unsigned char>(value[i]))) return {};
    }
    return value;
}

DisplayOutputInfo detect_display_output_for_pci_bdf(
    std::string_view pci_bdf,
    const std::filesystem::path& sysfs_drm_root) noexcept {
    DisplayOutputInfo info{};
    try {
        namespace fs = std::filesystem;
        const std::string target_bdf = normalize_pci_bdf(pci_bdf);
        info.pci_bdf = target_bdf;
        if (target_bdf.empty()) {
            return info;
        }

        std::error_code ec;
        if (!fs::exists(sysfs_drm_root, ec) || ec ||
            !fs::is_directory(sysfs_drm_root, ec) || ec) {
            return info;
        }

        std::vector<fs::path> card_paths;
        for (const auto& entry : fs::directory_iterator(sysfs_drm_root, ec)) {
            if (ec) {
                return info;
            }
            const std::string name = entry.path().filename().string();
            if (is_drm_card_name(name)) {
                card_paths.push_back(entry.path());
            }
        }
        if (ec) {
            return info;
        }

        std::sort(card_paths.begin(), card_paths.end(),
                  [](const fs::path& a, const fs::path& b) {
                      return a.filename().string() < b.filename().string();
                  });

        for (const auto& card_path : card_paths) {
            const std::string card_bdf = resolve_card_pci_bdf(card_path);
            if (card_bdf != target_bdf) {
                continue;
            }

            const std::string card_name = card_path.filename().string();
            info.card_name = card_name;
            const std::string connector_prefix = card_name + "-";

            std::vector<std::pair<std::string, fs::path>> connectors;
            std::error_code card_ec;
            for (const auto& conn_entry : fs::directory_iterator(card_path, card_ec)) {
                if (card_ec) {
                    return info;
                }
                const std::string entry_name = conn_entry.path().filename().string();
                if (entry_name.size() <= connector_prefix.size() ||
                    entry_name.compare(0u, connector_prefix.size(), connector_prefix) != 0) {
                    continue;
                }
                const std::string connector_name = entry_name.substr(connector_prefix.size());
                if (is_writeback_connector(connector_name)) {
                    continue;
                }
                connectors.emplace_back(connector_name, conn_entry.path());
            }
            if (card_ec) {
                return info;
            }

            std::sort(connectors.begin(), connectors.end(),
                      [](const auto& a, const auto& b) { return a.first < b.first; });

            bool any_enabled = false;
            for (const auto& [connector_name, connector_path] : connectors) {
                std::string enabled_value;
                if (!read_trimmed_file(connector_path / "enabled", enabled_value) ||
                    (enabled_value != "enabled" && enabled_value != "disabled")) {
                    continue;
                }
                ++info.non_writeback_connectors_checked;
                if (enabled_value == "enabled") {
                    any_enabled = true;
                    if (info.active_connector.empty()) {
                        info.active_connector = connector_name;
                    }
                }
            }

            if (any_enabled) {
                info.state = DisplayOutputState::ConnectedDisplay;
            } else if (!connectors.empty() &&
                       info.non_writeback_connectors_checked == connectors.size()) {
                info.state = DisplayOutputState::Headless;
            } else {
                info.state = DisplayOutputState::Unknown;
            }
            return info;
        }
    } catch (...) {
        info.state = DisplayOutputState::Unknown;
    }
    return info;
}

DisplayOutputInfo detect_display_output_for_hip_device(
    int device,
    const std::filesystem::path& sysfs_drm_root) noexcept {
    DisplayOutputInfo info{};
    try {
        int resolved_device = device;
        if (resolved_device < 0) {
            if (hipGetDevice(&resolved_device) != hipSuccess || resolved_device < 0) {
                return info;
            }
        }
        char bdf[64]{};
        if (hipDeviceGetPCIBusId(bdf, sizeof(bdf), resolved_device) != hipSuccess) {
            return info;
        }
        return detect_display_output_for_pci_bdf(bdf, sysfs_drm_root);
    } catch (...) {
        info.state = DisplayOutputState::Unknown;
        return info;
    }
}

}  // namespace shelf::gpu
