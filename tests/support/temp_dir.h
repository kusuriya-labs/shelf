#pragma once

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>

namespace shelf_test {

class ScopedTempDir {
public:
    explicit ScopedTempDir(std::string_view prefix = "shelf_test_") {
        std::error_code ec;
        std::filesystem::path base = std::filesystem::temp_directory_path(ec);
        if (ec || base.empty()) {
            base = "/tmp";
        }
        if (base.is_relative()) {
            base = std::filesystem::absolute(base, ec);
            if (ec) return;
        }
        std::string tmpl = (base / (std::string(prefix) + "XXXXXX")).string();
        if (::mkdtemp(tmpl.data()) != nullptr) {
            path_ = std::move(tmpl);
        }
    }

    ~ScopedTempDir() {
        if (!path_.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(path_, ec);
        }
    }

    ScopedTempDir(const ScopedTempDir&) = delete;
    ScopedTempDir& operator=(const ScopedTempDir&) = delete;

    ScopedTempDir(ScopedTempDir&& other) noexcept : path_(std::move(other.path_)) {
        other.path_.clear();
    }

    ScopedTempDir& operator=(ScopedTempDir&& other) noexcept {
        if (this != &other) {
            if (!path_.empty()) {
                std::error_code ec;
                std::filesystem::remove_all(path_, ec);
            }
            path_ = std::move(other.path_);
            other.path_.clear();
        }
        return *this;
    }

    bool ok() const { return !path_.empty(); }
    const std::filesystem::path& path() const { return path_; }
    std::string string() const { return path_.string(); }
    std::filesystem::path child(std::string_view rel) const { return path_ / rel; }

private:
    std::filesystem::path path_;
};

inline bool write_text_file(const std::filesystem::path& path, std::string_view content) {
    std::error_code ec;
    const auto parent = path.parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
        if (ec) {
            return false;
        }
    }
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out.write(content.data(), static_cast<std::streamsize>(content.size()));
    out.close();
    return out.good();
}

[[nodiscard]] inline bool write_config_json(
    const std::filesystem::path& root,
    std::string_view subdir,
    std::string_view json) {
    return write_text_file(root / subdir / "config.json", json);
}

}
