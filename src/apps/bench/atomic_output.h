#pragma once

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <utility>
#include <sys/stat.h>
#include <unistd.h>

namespace shelf::bench {

class AtomicOutput {
public:
    AtomicOutput() = default;
    AtomicOutput(const AtomicOutput&) = delete;
    AtomicOutput& operator=(const AtomicOutput&) = delete;

    ~AtomicOutput() {
        if (file_) std::fclose(file_);
        if (!temporary_.empty()) std::remove(temporary_.c_str());
    }

    FILE* open(const std::filesystem::path& path) {
        namespace fs = std::filesystem;
        if (file_ || !temporary_.empty()) return nullptr;
        std::error_code ec;
        const auto status = fs::symlink_status(path, ec);
        if (ec && ec != std::errc::no_such_file_or_directory) return nullptr;
        target_ = fs::is_symlink(status) ? fs::canonical(path, ec) : path;
        struct stat existing{};
        if (fs::exists(status)) {
            if (stat(target_.c_str(), &existing) != 0 || access(target_.c_str(), W_OK) != 0)
                return nullptr;
            if (!S_ISREG(existing.st_mode)) {
                file_ = std::fopen(target_.c_str(), "wb");
                return file_;
            }
        }
        auto candidate = (target_.parent_path() / ".shelf-XXXXXX").string();
        const int fd = mkstemp(candidate.data());
        if (fd < 0) return nullptr;
        temporary_ = std::move(candidate);
        if (fs::exists(status) && fchmod(fd, existing.st_mode & 0777) != 0) {
            close(fd);
            return nullptr;
        }
        file_ = fdopen(fd, "wb");
        if (!file_) close(fd);
        return file_;
    }

    bool commit() {
        if (!file_) return false;
        const bool written = std::ferror(file_) == 0;
        const bool closed = std::fclose(file_) == 0;
        file_ = nullptr;
        if (!written || !closed) return false;
        if (temporary_.empty()) return true;
        if (std::rename(temporary_.c_str(), target_.c_str()) != 0) return false;
        temporary_.clear();
        return true;
    }

private:
    std::filesystem::path target_;
    std::string temporary_;
    FILE* file_ = nullptr;
};

}
