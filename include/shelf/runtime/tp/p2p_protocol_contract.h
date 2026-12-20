#pragma once

#include <cstdint>
#include <shelf/runtime/gpu_mcu/generated/verified_control_plane.h>

namespace shelf::runtime {

#if defined(__HIPCC__)
#define SHELF_P2P_HD __host__ __device__ inline
#else
#define SHELF_P2P_HD inline
#endif

inline constexpr std::uint32_t kP2pLlMaskFlag = 0x80000000u;
inline constexpr std::uint32_t kP2pGenerationWrapHalf =
    gpu_mcu::verified::kVerifiedP2pGenerationWrapHalf;

SHELF_P2P_HD constexpr std::uint32_t p2p_zero_lane_mask(
    std::uint32_t a, std::uint32_t b, std::uint32_t c, std::uint32_t d) noexcept {
    return (a == 0u ? 1u : 0u) | (b == 0u ? 2u : 0u) |
           (c == 0u ? 4u : 0u) | (d == 0u ? 8u : 0u);
}

SHELF_P2P_HD constexpr std::uint32_t p2p_ll_encode_word(std::uint32_t raw) noexcept {
    return ~raw;
}

SHELF_P2P_HD constexpr std::uint32_t p2p_ll_decode_word(std::uint32_t encoded) noexcept {
    return ~encoded;
}

SHELF_P2P_HD constexpr std::uint32_t p2p_ll_mask_word(std::uint32_t zero_mask) noexcept {
    return kP2pLlMaskFlag | (zero_mask & 0xFu);
}

SHELF_P2P_HD constexpr bool p2p_ll_is_complete(
    std::uint32_t w0, std::uint32_t w1, std::uint32_t w2, std::uint32_t w3,
    std::uint32_t mask_word, bool& used_mask) noexcept {
    const std::uint32_t zl = p2p_zero_lane_mask(w0, w1, w2, w3);
    if (zl == 0u) {
        used_mask = false;
        return true;
    }
    if (mask_word == p2p_ll_mask_word(zl)) {
        used_mask = true;
        return true;
    }
    used_mask = false;
    return false;
}

SHELF_P2P_HD constexpr bool p2p_generation_reached(
    std::uint32_t seen, std::uint32_t expected) noexcept {
    return gpu_mcu::verified::p2pGenReached32(seen, expected);
}

SHELF_P2P_HD constexpr std::uint32_t mtp_sharded_argmax_slot(std::uint32_t seq) noexcept {
    return seq & 1u;
}

SHELF_P2P_HD constexpr std::uint32_t mtp_sharded_argmax_generation_tag(std::uint32_t seq) noexcept {
    return (seq >> 1u) + 1u;
}

SHELF_P2P_HD constexpr std::uint64_t mtp_sharded_argmax_generation_hi(std::uint32_t seq) noexcept {
    return static_cast<std::uint64_t>(mtp_sharded_argmax_generation_tag(seq)) << 32u;
}

SHELF_P2P_HD constexpr bool mtp_sharded_argmax_pair_ready(
    std::uint64_t value_word, std::uint64_t id_word, std::uint64_t generation_hi) noexcept {
    return (((value_word ^ generation_hi) | (id_word ^ generation_hi)) >> 32u) == 0u;
}

#undef SHELF_P2P_HD

}
