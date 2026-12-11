#pragma once

#include <shelf/core/memory/alignment.h>
#include <shelf/kernels/kv_types.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace shelf::state {

enum class FarLruMode : uint8_t {
    Auto = 0u,
    Disabled = 1u,
    FixedMb = 2u,
};

struct FarLruConfig {
    FarLruMode mode = FarLruMode::Auto;
    uint32_t max_mb = 0u;
};

inline bool parse_kv_l2_cache_mb(const char* text, FarLruConfig& out) noexcept {
    if (text == nullptr || text[0] == '\0') return false;
    if (std::strcmp(text, "auto") == 0) {
        out.mode = FarLruMode::Auto;
        out.max_mb = 0u;
        return true;
    }
    if (text[0] == '-') return false;
    char* end = nullptr;
    const unsigned long val = std::strtoul(text, &end, 10);
    if (end == text || end == nullptr || *end != '\0') return false;
    if (val == 0ul) {
        out.mode = FarLruMode::Disabled;
        out.max_mb = 0u;
        return true;
    }
    if (val > 65536ul) return false;
    out.mode = FarLruMode::FixedMb;
    out.max_mb = static_cast<uint32_t>(val);
    return true;
}

inline FarLruConfig default_kv_l2_cache_config() noexcept {
    FarLruConfig cfg{};
    const char* env = std::getenv("SHELF_KV_L2_CACHE_MB");
    if (env != nullptr && env[0] != '\0') {
        FarLruConfig parsed{};
        if (parse_kv_l2_cache_mb(env, parsed)) {
            return parsed;
        }
    }
    return cfg;
}

inline const char* far_lru_mode_name(FarLruMode mode) noexcept {
    switch (mode) {
        case FarLruMode::Auto: return "auto";
        case FarLruMode::Disabled: return "off";
        case FarLruMode::FixedMb: return "fixed";
    }
    return "auto";
}

struct alignas(8) FarLruMissEntry {
    uint32_t phys_blk = 0u;
    uint32_t cache_slot = 0u;
};

struct FarLruStats {
    uint64_t hits = 0u;
    uint64_t misses = 0u;
    uint64_t overflow_fallbacks = 0u;
    uint64_t total_lookups = 0u;
};

struct RotG4FarLruDeviceView {
    bool operator==(const RotG4FarLruDeviceView&) const noexcept = default;
    uint8_t* k_cache = nullptr;
    uint8_t* v_cache = nullptr;
    uint64_t* tags = nullptr;
    uint32_t* lru_tick = nullptr;
    uint32_t* layer_tick = nullptr;
    uint64_t* stats = nullptr;
    int32_t* slot_map = nullptr;
    uint64_t* lookup_tag = nullptr;
    uint16_t* lookup_set = nullptr;
    FarLruMissEntry* miss_list = nullptr;
    uint32_t* miss_count = nullptr;
    uint32_t slots_per_layer = 0u;
    uint32_t num_sets = 0u;
    uint32_t num_layers = 0u;
    uint32_t k_blk_bytes = 0u;
    uint32_t v_blk_bytes = 0u;
    uint32_t max_misses = 0u;
};

inline constexpr uint32_t kFarLruWays = 8u;
inline constexpr uint32_t kFarLruMinSlots = 1024u;
inline constexpr uint32_t kFarLruMaxSlots = 4096u;
inline constexpr uint32_t kFarLruMaxRows = 64u;
inline constexpr uint32_t kFarLruMaxBlocksPerRow = 513u;
inline constexpr uint32_t kFarLruMaxLookups = kFarLruMaxRows * kFarLruMaxBlocksPerRow;
inline constexpr std::size_t kFarLruAutoCapBytes = 256ull * 1024ull * 1024ull;
inline constexpr std::size_t kFarLruAlignment = 256u;

struct FarLruPlanInputs {
    uint32_t host_num_pages = 0u;
    uint32_t num_layers = 0u;
    uint32_t active_seqs = 1u;
    uint32_t kv_heads = 0u;
    uint32_t compress_ratio = 4u;
    kernel::RotG4KVCacheFormat rotg4_format{};
    std::size_t free_vram_bytes = 0u;
    FarLruConfig config{};
};

struct FarLruPlan {
    bool enabled = false;
    FarLruMode mode = FarLruMode::Auto;
    uint32_t slots_per_layer = 0u;
    uint32_t num_sets = 0u;
    uint32_t num_layers = 0u;
    uint32_t k_blk_bytes = 0u;
    uint32_t v_blk_bytes = 0u;
    std::size_t total_bytes = 0u;
    const char* reason = "off";
};

inline std::size_t rotg4_far_lru_total_bytes(
    uint32_t num_layers,
    uint32_t slots_per_layer,
    uint32_t k_blk_bytes,
    uint32_t v_blk_bytes) noexcept {
    if (num_layers == 0u || slots_per_layer == 0u || k_blk_bytes == 0u || v_blk_bytes == 0u) {
        return 0u;
    }
    const std::size_t total_slots =
        static_cast<std::size_t>(num_layers) * static_cast<std::size_t>(slots_per_layer);
    const std::size_t k_bytes = gpu::align_up(total_slots * k_blk_bytes, kFarLruAlignment);
    const std::size_t v_bytes = gpu::align_up(total_slots * v_blk_bytes, kFarLruAlignment);
    const std::size_t tag_bytes = gpu::align_up(total_slots * sizeof(uint64_t), kFarLruAlignment);
    const std::size_t tick_bytes = gpu::align_up(total_slots * sizeof(uint32_t), kFarLruAlignment);
    const std::size_t ltick_bytes =
        gpu::align_up(static_cast<std::size_t>(num_layers) * sizeof(uint32_t), kFarLruAlignment);
    const std::size_t stats_bytes = kFarLruAlignment;
    const std::size_t slot_map_bytes =
        gpu::align_up(static_cast<std::size_t>(kFarLruMaxLookups) * sizeof(int32_t), kFarLruAlignment);
    const std::size_t ltag_bytes =
        gpu::align_up(static_cast<std::size_t>(kFarLruMaxLookups) * sizeof(uint64_t), kFarLruAlignment);
    const std::size_t lset_bytes =
        gpu::align_up(static_cast<std::size_t>(kFarLruMaxLookups) * sizeof(uint16_t), kFarLruAlignment);
    const std::size_t miss_bytes =
        gpu::align_up(static_cast<std::size_t>(slots_per_layer) * sizeof(FarLruMissEntry), kFarLruAlignment);
    const std::size_t mcnt_bytes = kFarLruAlignment;
    return k_bytes + v_bytes + tag_bytes + tick_bytes + ltick_bytes + stats_bytes +
           slot_map_bytes + ltag_bytes + lset_bytes + miss_bytes + mcnt_bytes;
}

inline FarLruPlan plan_rotg4_far_lru(const FarLruPlanInputs& in) noexcept {
    FarLruPlan out{};
    out.mode = in.config.mode;
    if (in.host_num_pages == 0u) {
        out.reason = "no_host_kv";
        return out;
    }
    if (in.config.mode == FarLruMode::Disabled) {
        out.reason = "disabled";
        return out;
    }
    if (in.num_layers == 0u || in.kv_heads == 0u || in.compress_ratio == 0u ||
        !kernel::rotg4_format_valid(in.rotg4_format)) {
        out.reason = "invalid_geometry";
        return out;
    }
    const uint32_t k_blk_bytes =
        in.compress_ratio * in.kv_heads * kernel::rotg4_k_slot_bytes(in.rotg4_format);
    const uint32_t v_blk_bytes =
        in.compress_ratio * in.kv_heads * kernel::rotg4_v_slot_bytes(in.rotg4_format);
    const uint32_t seqs = std::clamp<uint32_t>(in.active_seqs, 1u, kFarLruMaxSlots / 1024u);
    const uint32_t want = std::max<uint32_t>(2048u, seqs * 1024u);
    uint32_t target = kFarLruMinSlots;
    while (target < want && target < kFarLruMaxSlots) {
        target <<= 1u;
    }
    std::size_t budget = 0u;
    if (in.config.mode == FarLruMode::Auto) {
        budget = std::min<std::size_t>(in.free_vram_bytes / 50u, kFarLruAutoCapBytes);
    } else {
        const std::size_t cap_bytes =
            static_cast<std::size_t>(in.config.max_mb) * 1024ull * 1024ull;
        budget = std::min<std::size_t>(cap_bytes, in.free_vram_bytes);
    }
    uint32_t slots = target;
    while (slots >= kFarLruMinSlots &&
           rotg4_far_lru_total_bytes(in.num_layers, slots, k_blk_bytes, v_blk_bytes) > budget) {
        slots >>= 1u;
    }
    if (slots < kFarLruMinSlots) {
        out.reason = "insufficient_vram";
        return out;
    }
    out.enabled = true;
    out.slots_per_layer = slots;
    out.num_sets = slots >> 3u;
    out.num_layers = in.num_layers;
    out.k_blk_bytes = k_blk_bytes;
    out.v_blk_bytes = v_blk_bytes;
    out.total_bytes = rotg4_far_lru_total_bytes(in.num_layers, slots, k_blk_bytes, v_blk_bytes);
    out.reason = "ok";
    return out;
}

}
