#pragma once

#include <shelf/core/status.h>

#include <cstddef>

namespace shelf {
namespace gpu {

inline constexpr std::size_t kAutoArenaBaseMarginBytes = 820ull * 1024ull * 1024ull;
inline constexpr std::size_t kAutoArenaRuntimeHeadroomBytes = 332ull * 1024ull * 1024ull;
inline constexpr std::size_t kAutoArenaMarginBytes =
    kAutoArenaBaseMarginBytes + kAutoArenaRuntimeHeadroomBytes;

inline Result<std::size_t> compute_auto_arena_capacity(
    std::size_t free_bytes,
    std::size_t extra_auto_margin_bytes = 0) noexcept {
    if (free_bytes == 0u) {
        return Status::insufficient_memory(
            "no VRAM available for the arena", __FILE__, __LINE__);
    }
    const std::size_t margin =
        extra_auto_margin_bytes <= (static_cast<std::size_t>(-1) - kAutoArenaMarginBytes)
            ? kAutoArenaMarginBytes + extra_auto_margin_bytes
            : static_cast<std::size_t>(-1);
    if (extra_auto_margin_bytes != 0u && free_bytes <= margin) {
        return Status::insufficient_memory("P2P reserve exceeds free VRAM", __FILE__, __LINE__);
    }
    const std::size_t capacity = free_bytes > margin
        ? free_bytes - margin
        : free_bytes / 2u;
    if (capacity == 0u) {
        return Status::insufficient_memory(
            "no VRAM available for the arena", __FILE__, __LINE__);
    }
    return capacity;
}

}
}
