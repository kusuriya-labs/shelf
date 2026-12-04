#pragma once

#include <cstdint>
#include <vector>

namespace shelf {
namespace scheduling {

using StopTokens = std::vector<int32_t>;

inline bool is_stop_token(const StopTokens& stop_tokens, int32_t token) {
    for (const int32_t id : stop_tokens) {
        if (id >= 0 && id == token) {
            return true;
        }
    }
    return false;
}

inline int32_t primary_stop_token(const StopTokens& stop_tokens) {
    return stop_tokens.empty() ? -1 : stop_tokens.front();
}

}  // namespace scheduling
}  // namespace shelf
