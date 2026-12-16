#include <shelf/runtime/logit_bias.h>

#include <shelf/core/gpu/scoped_device.h>
#include <hip/hip_runtime.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace shelf::runtime {

struct LogitBiasDeviceTable {
    int device = -1;
    LogitBiasEntry* entries = nullptr;
    Status shutdown() {
        if (!entries) return Status::make_ok();
        auto scope = gpu::ScopedDevice::create(device);
        if (!scope.ok()) return scope.status();
        const auto err = hipFree(std::exchange(entries, nullptr));
        if (err != hipSuccess) {
            return Status::hip_error("hipFree logit bias", hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    ~LogitBiasDeviceTable() { (void)shutdown(); }
};

struct LogitBiasTables {
    uint32_t entry_count = 0u;
    std::size_t vocab_size = 0u;
    std::vector<LogitBiasEntry> host_entries;
    std::vector<std::unique_ptr<LogitBiasDeviceTable>> devices;
};

namespace {

thread_local LogitBiasHandle active_logit_bias;

bool is_space(char c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

std::string_view trim_ascii(std::string_view sv) noexcept {
    while (!sv.empty() && is_space(sv.front())) sv.remove_prefix(1u);
    while (!sv.empty() && is_space(sv.back())) sv.remove_suffix(1u);
    return sv;
}

bool parse_token_id_strict(std::string_view sv, uint32_t& out) noexcept {
    if (sv.empty()) return false;
    uint64_t val = 0u;
    for (char c : sv) {
        if (c < '0' || c > '9') return false;
        val = val * 10u + static_cast<uint64_t>(c - '0');
        if (val > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            return false;
        }
    }
    out = static_cast<uint32_t>(val);
    return true;
}

bool parse_finite_bias_strict(std::string_view sv, float& out) {
    if (sv.empty()) return false;
    for (char c : sv) {
        if (is_space(c)) return false;
    }
    std::string buf(sv);
    errno = 0;
    char* end = nullptr;
    const double d = std::strtod(buf.c_str(), &end);
    if (end == buf.c_str() || end != buf.data() + buf.size() || errno == ERANGE || !std::isfinite(d)) {
        return false;
    }
    const float f = static_cast<float>(d);
    if (!std::isfinite(f)) {
        return false;
    }
    out = (f <= kLogitBiasHardBanThreshold) ? -std::numeric_limits<float>::infinity() : f;
    return true;
}

Status finalize_entries(const std::unordered_map<uint32_t, float>& map,
                        std::vector<LogitBiasEntry>& out) {
    out.clear();
    out.reserve(map.size());
    for (const auto& [tid, bias] : map) {
        if (bias != 0.0f) {
            out.push_back(LogitBiasEntry{tid, bias});
        }
    }
    std::sort(out.begin(), out.end(), [](const LogitBiasEntry& a, const LogitBiasEntry& b) {
        return a.token_id < b.token_id;
    });
    return Status::make_ok();
}

}

Status load_logit_bias_file(const std::string& path, std::vector<LogitBiasEntry>& out,
                            std::size_t vocab_size) {
    if (path.empty()) {
        return Status::invalid_argument("--logit-bias-file requires a non-empty file path",
                                        __FILE__, __LINE__);
    }
    std::error_code fs_ec;
    if (!std::filesystem::is_regular_file(path, fs_ec)) {
        const std::string msg = "logit bias path must be a regular file: " + path;
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    std::ifstream in(path);
    if (!in.is_open()) {
        const std::string msg = "failed to open logit bias file: " + path;
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (in.peek() == 0xef) {
        char bom[3];
        if (!in.read(bom, sizeof(bom)) || std::string_view(bom, sizeof(bom)) != "\xEF\xBB\xBF") {
            return Status::invalid_argument("invalid UTF-8 BOM in logit bias file", __FILE__, __LINE__);
        }
    }
    size_t line_no = 1u;
    while (in && is_space(static_cast<char>(in.peek()))) {
        if (in.get() == '\n') ++line_no;
    }
    std::unordered_map<uint32_t, float> bias_map;
    if (in.peek() == '{') {
        using Json = nlohmann::json;
        using Event = Json::parse_event_t;
        uint32_t tid = 0u;
        auto read_entry = [&](int depth, Event event, Json& value) {
            if (event == Event::object_start && depth == 0) return true;
            if (event == Event::object_end && depth == 0) return true;
            if (event == Event::key && depth == 1) {
                const auto& key = value.get_ref<const std::string&>();
                if (!parse_token_id_strict(key, tid) || tid >= vocab_size) {
                    throw std::invalid_argument("invalid token_id: " + key);
                }
                return false;
            }
            if (event != Event::value || depth != 1 || !value.is_number()) {
                throw std::invalid_argument("expected a numeric bias for token_id " + std::to_string(tid));
            }
            const float bias = value.get<float>();
            if (!std::isfinite(bias)) throw std::invalid_argument("non-finite bias for token_id " + std::to_string(tid));
            bias_map[tid] = bias <= kLogitBiasHardBanThreshold ? -std::numeric_limits<float>::infinity() : bias;
            return false;
        };
        try {
            auto object = Json::parse(in, read_entry);
            if (!in.eof()) throw std::invalid_argument("unexpected trailing bytes");
        } catch (const std::exception& e) {
            const std::string msg = "invalid JSON logit bias file " + path + ": " + e.what();
            return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
        }
    } else {
        std::string buffer;
        for (; std::getline(in, buffer); ++line_no) {
            std::string_view line(buffer);
            const size_t hash = line.find('#');
            if (hash != std::string_view::npos) {
                line = line.substr(0u, hash);
            }
            line = trim_ascii(line);
            if (line.empty()) continue;

            size_t sep = 0u;
            while (sep < line.size() && line[sep] != ':' && !is_space(line[sep])) ++sep;
            const std::string_view id_part = line.substr(0u, sep);
            std::string_view rest = trim_ascii(line.substr(sep));
            if (!rest.empty() && rest.front() == ':') {
                rest.remove_prefix(1u);
                rest = trim_ascii(rest);
            }
            uint32_t tid = 0u;
            float bias = 0.0f;
            if (!parse_token_id_strict(id_part, tid) || tid >= vocab_size) {
                const std::string msg = "invalid token_id at " + path + ":" + std::to_string(line_no);
                return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
            }
            if (!parse_finite_bias_strict(rest, bias)) {
                const std::string msg = "invalid logit bias entry at " + path + ":" +
                                        std::to_string(line_no);
                return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
            }
            if (bias == 0.0f) {
                bias_map.erase(tid);
            } else {
                bias_map[tid] = bias;
            }
        }
    }
    if (in.bad()) {
        const std::string msg = "failed to read logit bias file: " + path;
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    return finalize_entries(bias_map, out);
}

Result<LogitBiasHandle> acquire_logit_bias_tables(const std::string& path,
                                                  const std::vector<int>& devices,
                                                  std::size_t vocab_size) {
    auto tables = std::make_shared<LogitBiasTables>();
    std::vector<LogitBiasEntry> entries;
    Status st = load_logit_bias_file(path, entries, vocab_size);
    if (!st.ok()) return st;
    tables->entry_count = static_cast<uint32_t>(entries.size());
    tables->vocab_size = vocab_size;
    tables->host_entries = entries;
    if (entries.empty()) {
        return LogitBiasHandle(std::move(tables));
    }

    auto requested = devices;
    if (requested.empty()) requested.push_back(0);
    std::sort(requested.begin(), requested.end());
    requested.erase(std::unique(requested.begin(), requested.end()), requested.end());

    const size_t bytes = entries.size() * sizeof(LogitBiasEntry);
    for (int device : requested) {
        if (device < 0) {
            return Status::invalid_argument("invalid logit bias device", __FILE__, __LINE__);
        }
        auto scope = gpu::ScopedDevice::create(device);
        if (!scope.ok()) return scope.status();
        auto table = std::make_unique<LogitBiasDeviceTable>();
        table->device = device;
        hipError_t err = hipMalloc(&table->entries, bytes);
        if (err == hipSuccess) {
            err = hipMemcpy(table->entries, entries.data(), bytes,
                            hipMemcpyHostToDevice);
        }
        if (err != hipSuccess) {
            return Status::hip_error("logit bias table upload", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        tables->devices.push_back(std::move(table));
    }
    return LogitBiasHandle(std::move(tables));
}

Status release_logit_bias_tables(LogitBiasHandle& tables) {
    Status first_error = Status::make_ok();
    if (tables.use_count() == 1) {
        for (const auto& device : tables->devices) {
            auto st = device->shutdown();
            if (first_error.ok() && !st.ok()) first_error = st;
        }
    }
    tables.reset();
    return first_error;
}

LogitBiasHandle current_logit_bias_tables() noexcept { return active_logit_bias; }

ScopedLogitBiasTables::ScopedLogitBiasTables(LogitBiasHandle tables) noexcept
    : previous_(std::exchange(active_logit_bias, std::move(tables))) {}

ScopedLogitBiasTables::~ScopedLogitBiasTables() { active_logit_bias = std::move(previous_); }

bool logit_bias_enabled() noexcept {
    return active_logit_bias && active_logit_bias->entry_count != 0u;
}

bool logit_bias_applies_to_vocab(uint32_t vocab_size) noexcept {
    return logit_bias_enabled() && active_logit_bias->vocab_size == vocab_size;
}

const LogitBiasEntry* logit_bias_device_entries_for_device(int device) noexcept {
    if (active_logit_bias) {
        for (const auto& table : active_logit_bias->devices) {
            if (table->device == device) return table->entries;
        }
    }
    return nullptr;
}

const LogitBiasEntry* logit_bias_device_entries() noexcept {
    int device = -1;
    return active_logit_bias && hipGetDevice(&device) == hipSuccess
        ? logit_bias_device_entries_for_device(device)
        : nullptr;
}

uint32_t logit_bias_entry_count() noexcept {
    return active_logit_bias ? active_logit_bias->entry_count : 0u;
}

std::span<const LogitBiasEntry> logit_bias_host_entries() noexcept {
    if (!active_logit_bias) return {};
    return active_logit_bias->host_entries;
}

}
