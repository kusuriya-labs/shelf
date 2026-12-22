#pragma once

#include <shelf/core/status.h>
#include <shelf/components/tp/rank_worker_pool.h>

#include <string>

namespace shelf::mistral5 {

inline bool is_p2p_abort_message(const std::string& message) noexcept {
    return runtime::CollectiveFatalState::is_p2p_abort_text(message);
}

class ServeFatalState {
public:
    bool observe(const Status& status, bool p2p_aborted, bool mcu_poisoned = false) {
        if (state_.observe(status, p2p_aborted, "mistral5: P2P team aborted")) {
            return true;
        }
        if (mcu_poisoned) {
            return state_.observe(status, true, "mistral5: MCU poisoned");
        }
        return false;
    }

    bool fatal() const noexcept { return state_.fatal(); }
    const std::string& message() const noexcept { return state_.message(); }

private:
    runtime::CollectiveFatalState state_{};
};

}
