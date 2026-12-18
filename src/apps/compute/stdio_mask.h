#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace shelf::app {

inline bool decode_mask(const std::string& encoded, std::vector<uint8_t>& bytes) {
    if (encoded.empty() || encoded.size() % 4 != 0) return false;
    auto digit = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    bytes.clear();
    for (size_t i = 0; i < encoded.size(); i += 4) {
        int a = digit(encoded[i]), b = digit(encoded[i + 1]);
        int c = encoded[i + 2] == '=' ? -2 : digit(encoded[i + 2]);
        int d = encoded[i + 3] == '=' ? -2 : digit(encoded[i + 3]);
        if (a < 0 || b < 0 || c == -1 || d == -1 ||
            (c == -2 && d != -2) ||
            ((c == -2 || d == -2) && i + 4 != encoded.size()) ||
            (c == -2 && (b & 15)) || (d == -2 && c >= 0 && (c & 3))) return false;
        bytes.push_back(static_cast<uint8_t>((a << 2) | (b >> 4)));
        if (c >= 0) bytes.push_back(static_cast<uint8_t>((b << 4) | (c >> 2)));
        if (d >= 0) bytes.push_back(static_cast<uint8_t>((c << 6) | d));
    }
    return true;
}

inline bool decode_mask_words(const std::string& encoded, std::size_t expected_bytes,
                       std::vector<uint32_t>& words) {
    std::vector<uint8_t> bytes;
    if (!decode_mask(encoded, bytes) || bytes.size() != expected_bytes ||
        std::none_of(bytes.begin(), bytes.end(), [](uint8_t b) { return b != 0; })) {
        return false;
    }
    words.resize(bytes.size() / sizeof(uint32_t));
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return true;
}

}
