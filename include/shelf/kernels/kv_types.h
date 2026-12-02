#pragma once
#include <hip/hip_fp8.h>
#include <cstdint>
#include <string_view>

namespace shelf {
namespace kernel {

using fp8e4m3_storage_t = __hip_fp8_storage_t;
static_assert(sizeof(fp8e4m3_storage_t) == 1, "FP8 E4M3 storage must be exactly 1 byte");

enum class KVCacheDType : uint8_t {
    BF16 = 0,
    FP8_E4M3 = 1,
    ROTG4 = 2,
};

// RotG4 KV キャッシュ設定（RHT-256 + g=32 6-bit 階層スケール + 2-mode Gauss/MidRise16 + Sink-16）
struct RotG4KVCacheFormat {
    uint8_t k_bits = 4;       // 4 (4.25 bpw, 136B) または 5 (4.75 bpw, 168B)
    uint8_t v_bits = 4;       // 4 (4.25 bpw, 136B)
    uint8_t sink_tokens = 16; // イミュータブル Sink 保護トークン数（0 または 16）
};

constexpr bool operator==(const RotG4KVCacheFormat& a,
                          const RotG4KVCacheFormat& b) noexcept {
    return a.k_bits == b.k_bits && a.v_bits == b.v_bits &&
           a.sink_tokens == b.sink_tokens;
}

constexpr bool operator!=(const RotG4KVCacheFormat& a,
                          const RotG4KVCacheFormat& b) noexcept {
    return !(a == b);
}

constexpr bool rotg4_k_bits_supported(uint32_t bits) noexcept {
    return bits == 4u || bits == 5u;
}

constexpr bool rotg4_v_bits_supported(uint32_t bits) noexcept {
    return bits == 4u;
}

constexpr bool rotg4_sink_tokens_supported(uint32_t sink_tokens) noexcept {
    return sink_tokens == 0u || sink_tokens == 16u;
}

constexpr bool rotg4_format_valid(const RotG4KVCacheFormat& format) noexcept {
    return rotg4_k_bits_supported(format.k_bits) &&
           rotg4_v_bits_supported(format.v_bits) &&
           rotg4_sink_tokens_supported(format.sink_tokens);
}

constexpr uint32_t rotg4_slot_bytes(uint32_t bits) noexcept {
    // 4-bit: 128B (packed 4b) + 8B header = 136B
    // 5-bit: 128B (low 4b) + 32B (1b MSB plane) + 8B header = 168B
    return bits == 5u ? 168u : 136u;
}

constexpr uint32_t rotg4_k_slot_bytes(
    const RotG4KVCacheFormat& format) noexcept {
    return rotg4_slot_bytes(format.k_bits);
}

constexpr uint32_t rotg4_v_slot_bytes(
    const RotG4KVCacheFormat& format) noexcept {
    return rotg4_slot_bytes(format.v_bits);
}

inline bool parse_rotg4_kv_cache_format(std::string_view text,
                                        RotG4KVCacheFormat& out) noexcept {
    if (text == "rotg4") {
        out = RotG4KVCacheFormat{};
        return true;
    }
    constexpr std::string_view prefix = "rotg4:";
    if (!text.starts_with(prefix)) return false;
    text.remove_prefix(prefix.size());
    if (text.empty()) return false;

    RotG4KVCacheFormat parsed{};
    auto parse_sink = [&](std::string_view seg) noexcept -> bool {
        if (seg == "s0") {
            parsed.sink_tokens = 0;
            return true;
        }
        if (seg == "s16") {
            parsed.sink_tokens = 16;
            return true;
        }
        return false;
    };

    const size_t colon = text.find(':');
    const std::string_view first =
        (colon == std::string_view::npos) ? text : text.substr(0, colon);
    if (first.size() == 4u && first[0] == 'k' && first[2] == 'v') {
        parsed.k_bits = static_cast<uint8_t>(first[1] - '0');
        parsed.v_bits = static_cast<uint8_t>(first[3] - '0');
        if (colon != std::string_view::npos) {
            if (!parse_sink(text.substr(colon + 1u))) return false;
        }
    } else if (colon == std::string_view::npos && parse_sink(first)) {
        // rotg4:s0 / rotg4:s16
    } else {
        return false;
    }
    if (!rotg4_format_valid(parsed)) return false;
    out = parsed;
    return true;
}

}
}
