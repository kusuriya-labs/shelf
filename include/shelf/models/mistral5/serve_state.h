#pragma once

#include <shelf/core/status.h>

#include <string>

namespace shelf::mistral5 {

inline bool is_p2p_abort_message(const std::string& message) noexcept {
    return message.find("P2P team aborted") != std::string::npos ||
           message.find("P2P barrier timed out") != std::string::npos;
}

class ServeFatalState {
public:
    bool observe(const Status& status, bool p2p_aborted) {
        if (!fatal_) {
            if (!p2p_aborted && (status.ok() || !is_p2p_abort_message(status.message()))) return false;
            fatal_ = true;
            message_ = status.ok() ? "mistral5: P2P team aborted" : status.message();
            if (p2p_aborted && !is_p2p_abort_message(message_)) {
                message_ += "; mistral5: P2P team aborted";
            }
        }
        return true;
    }

    bool fatal() const noexcept { return fatal_; }
    const std::string& message() const noexcept { return message_; }

private:
    bool fatal_ = false;
    std::string message_;
};

}
