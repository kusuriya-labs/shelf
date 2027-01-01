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
    SR_KV = 3,
};

enum class SrKVSeedMode : uint8_t {
    Indep5 = 0,
    Ov424 = 1,
};

struct SrKVCacheFormat {
    uint8_t k_bits = 4;
    uint8_t v_bits = 3;
    SrKVSeedMode seed_mode = SrKVSeedMode::Ov424;
    uint8_t sink_tokens = 16;
};

constexpr bool operator==(const SrKVCacheFormat& a,
                          const SrKVCacheFormat& b) noexcept {
    return a.k_bits == b.k_bits && a.v_bits == b.v_bits &&
           a.seed_mode == b.seed_mode && a.sink_tokens == b.sink_tokens;
}

constexpr bool operator!=(const SrKVCacheFormat& a,
                          const SrKVCacheFormat& b) noexcept {
    return !(a == b);
}

constexpr bool sr_kv_bits_supported(uint32_t bits) noexcept {
    return bits == 3u || bits == 4u;
}

constexpr bool sr_kv_sink_tokens_supported(uint32_t sink_tokens) noexcept {
    return sink_tokens == 16u;
}

constexpr bool sr_kv_format_valid(const SrKVCacheFormat& format) noexcept {
    return sr_kv_bits_supported(format.k_bits) &&
           sr_kv_bits_supported(format.v_bits) &&
           (format.seed_mode == SrKVSeedMode::Indep5 ||
            format.seed_mode == SrKVSeedMode::Ov424) &&
           sr_kv_sink_tokens_supported(format.sink_tokens);
}

constexpr bool sr_kv_head_dim_supported(uint32_t head_dim) noexcept {
    return head_dim == 128u || head_dim == 256u;
}

constexpr uint32_t sr_kv_plane_page_bytes(uint32_t bits, uint32_t head_dim = 256u) noexcept {
    const uint32_t d32 = head_dim >> 5u;
    if (bits == 3u) return d32 * 200u + 32u;
    if (bits == 4u) return d32 * 264u + 32u;
    return 0u;
}

constexpr uint32_t sr_kv_k_page_bytes(const SrKVCacheFormat& format,
                                       uint32_t kv_heads,
                                       uint32_t head_dim = 256u) noexcept {
    return kv_heads * sr_kv_plane_page_bytes(format.k_bits, head_dim);
}

constexpr uint32_t sr_kv_v_page_bytes(const SrKVCacheFormat& format,
                                       uint32_t kv_heads,
                                       uint32_t head_dim = 256u) noexcept {
    return kv_heads * sr_kv_plane_page_bytes(format.v_bits, head_dim);
}

inline bool parse_sr_kv_cache_format(std::string_view text,
                                      SrKVCacheFormat& out) noexcept {
    if (text != "sr_kv" && !text.starts_with("sr_kv:")) return false;
    SrKVCacheFormat parsed{};
    if (text == "sr_kv") {
        out = parsed;
        return true;
    }
    text.remove_prefix(6u);
    if (text.empty()) return false;
    if (text.ends_with(":s16")) text.remove_suffix(4u);
    bool explicit_mode = false;
    if (text.ends_with(":indep5")) {
        parsed.seed_mode = SrKVSeedMode::Indep5;
        explicit_mode = true;
        text.remove_suffix(7u);
    } else if (text.ends_with(":ov424")) {
        parsed.seed_mode = SrKVSeedMode::Ov424;
        explicit_mode = true;
        text.remove_suffix(6u);
    }
    if (text == "k4v3") {
        parsed.k_bits = 4u;
        parsed.v_bits = 3u;
        if (!explicit_mode) parsed.seed_mode = SrKVSeedMode::Ov424;
    } else if (text == "k4v4") {
        parsed.k_bits = 4u;
        parsed.v_bits = 4u;
        if (!explicit_mode) parsed.seed_mode = SrKVSeedMode::Ov424;
    } else if (text == "k3v3") {
        parsed.k_bits = 3u;
        parsed.v_bits = 3u;
        if (!explicit_mode) parsed.seed_mode = SrKVSeedMode::Ov424;
    } else if (text == "k3v4") {
        parsed.k_bits = 3u;
        parsed.v_bits = 4u;
        if (!explicit_mode) parsed.seed_mode = SrKVSeedMode::Ov424;
    } else {
        return false;
    }
    out = parsed;
    return true;
}

// RotG4 KV キャッシュ設定（RHT-256 + g=32 6-bit 階層スケール + 2-mode Gauss/MidRise16 + Sink-16）
struct RotG4KVCacheFormat {
    uint8_t k_bits = 4;       // 4 (4.25 bpw, 136B) または 5 (4.75 bpw, 168B)
    uint8_t v_bits = 4;       // 4 (4.25 bpw, 136B)
    uint8_t sink_tokens = 16;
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
    return sink_tokens == 16u;
}

constexpr bool rotg4_format_valid(const RotG4KVCacheFormat& format) noexcept {
    return rotg4_k_bits_supported(format.k_bits) &&
           rotg4_v_bits_supported(format.v_bits) &&
           rotg4_sink_tokens_supported(format.sink_tokens);
}

constexpr bool rotg4_head_dim_supported(uint32_t head_dim) noexcept {
    return head_dim == 256u || head_dim == 128u;
}

constexpr uint32_t rotg4_slot_bytes(uint32_t bits, uint32_t head_dim = 256u) noexcept {
    if (head_dim == 128u) return bits == 5u ? 88u : 72u;
    return bits == 5u ? 168u : 136u;
}

constexpr uint32_t rotg4_k_slot_bytes(
    const RotG4KVCacheFormat& format, uint32_t head_dim = 256u) noexcept {
    return rotg4_slot_bytes(format.k_bits, head_dim);
}

constexpr uint32_t rotg4_v_slot_bytes(
    const RotG4KVCacheFormat& format, uint32_t head_dim = 256u) noexcept {
    return rotg4_slot_bytes(format.v_bits, head_dim);
}

inline bool parse_rotg4_kv_cache_format(std::string_view text,
                                        RotG4KVCacheFormat& out) noexcept {
    if (text.ends_with(":s16")) text.remove_suffix(4u);
    RotG4KVCacheFormat parsed{};
    if (text == "rotg4:k5v4") parsed.k_bits = 5u;
    else if (text != "rotg4" && text != "rotg4:k4v4") return false;
    out = parsed;
    return true;
}

}
}
