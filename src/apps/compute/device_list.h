#pragma once

#include <charconv>
#include <string_view>
#include <vector>

namespace shelf::app {

inline bool parse_devices(std::string_view input, std::vector<int>& out) {
    out.clear();
    constexpr auto space = " \t\n\r\f\v";
    for (;;) {
        const auto end = input.find(',');
        auto token = input.substr(0, end);
        const auto start = token.find_first_not_of(space);
        if (start == std::string_view::npos) return false;
        token = token.substr(start, token.find_last_not_of(space) - start + 1);
        if (token.front() < '0' || token.front() > '9') return false;
        int value = 0;
        const auto result = std::from_chars(token.data(), token.data() + token.size(), value);
        if (result.ec != std::errc{} || result.ptr != token.data() + token.size() || value > 65535)
            return false;
        out.push_back(value);
        if (end == std::string_view::npos) return true;
        input.remove_prefix(end + 1);
    }
}

}
