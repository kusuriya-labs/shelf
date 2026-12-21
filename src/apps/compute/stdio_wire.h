#pragma once

#include "jsonl_input.h"
#include "stdio_mask.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace shelf::app {

inline void emit_stdio_json(const nlohmann::json& value) {
    const std::string line = value.dump();
    if (std::fwrite(line.data(), 1, line.size(), stdout) != line.size() ||
        std::fputc('\n', stdout) == EOF || std::fflush(stdout) != 0) {
        std::perror("serve stdout");
    }
}

inline void emit_stdio_token_batch(const std::vector<nlohmann::json>& token_events,
                                   bool batch_frames) {
    if (token_events.empty()) return;
    if (batch_frames && token_events.size() > 1u) {
        nlohmann::json arr = nlohmann::json::array();
        for (const auto& ev : token_events) arr.push_back(ev);
        emit_stdio_json(arr);
        return;
    }
    for (const auto& ev : token_events) emit_stdio_json(ev);
}

inline nlohmann::json make_stdio_error_event(const nlohmann::json& request_id,
                                             std::string_view message,
                                             std::string_view code = {},
                                             bool use_id_field = false,
                                             bool also_request_id = false) {
    nlohmann::json ev;
    ev["event"] = "error";
    if (!request_id.is_null()) {
        if (use_id_field) {
            ev["id"] = request_id;
            if (also_request_id) ev["request_id"] = request_id;
        } else {
            ev["request_id"] = request_id;
        }
    }
    if (!code.empty()) ev["code"] = std::string(code);
    ev["message"] = std::string(message);
    return ev;
}

inline bool read_grammar_bitmask_field(const nlohmann::json& req,
                                       std::uint32_t vocab,
                                       std::vector<std::uint32_t>& words) {
    auto it = req.find("bitmask");
    const std::size_t bytes = ((static_cast<std::size_t>(vocab) + 31u) / 32u) * 4u;
    if (it == req.end() || !it->is_string() ||
        it->get_ref<const std::string&>().size() != (bytes + 2u) / 3u * 4u ||
        !decode_mask_words(it->get_ref<const std::string&>(), bytes, words)) {
        return false;
    }
    if (vocab % 32u != 0u) {
        words.back() &= (1u << (vocab % 32u)) - 1u;
    }
    return std::any_of(words.begin(), words.end(), [](std::uint32_t word) { return word != 0u; });
}

class ScopedNonBlockingStdin {
public:
    explicit ScopedNonBlockingStdin(int fd = STDIN_FILENO) noexcept : fd_(fd) {
        orig_flags_ = ::fcntl(fd_, F_GETFL, 0);
        if (orig_flags_ >= 0) {
            (void)::fcntl(fd_, F_SETFL, orig_flags_ | O_NONBLOCK);
        }
        prior_sigpipe_ = std::signal(SIGPIPE, SIG_IGN);
    }

    ~ScopedNonBlockingStdin() { restore(); }

    ScopedNonBlockingStdin(const ScopedNonBlockingStdin&) = delete;
    ScopedNonBlockingStdin& operator=(const ScopedNonBlockingStdin&) = delete;

    void restore() noexcept {
        if (restored_) return;
        restored_ = true;
        if (orig_flags_ >= 0) (void)::fcntl(fd_, F_SETFL, orig_flags_);
        if (prior_sigpipe_ != SIG_ERR) std::signal(SIGPIPE, prior_sigpipe_);
    }

private:
    int fd_ = STDIN_FILENO;
    int orig_flags_ = -1;
    void (*prior_sigpipe_)(int) = SIG_ERR;
    bool restored_ = false;
};

}
