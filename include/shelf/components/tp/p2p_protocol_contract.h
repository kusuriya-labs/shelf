#pragma once

#include <cstddef>
#include <cstdint>
#include <shelf/components/gpu_mcu/generated/verified_control_plane.h>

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

inline constexpr std::uint32_t kMcuTpAuxMaxRows = 64u;
inline constexpr std::uint32_t kMcuTpAuxSlots = 2u;
inline constexpr std::size_t kMcuTpAuxBytes = 16384u;
inline constexpr std::uint32_t kMcuTpAuxSeqFlagIndex = 8u;
inline constexpr std::size_t kTpFgInboxBytes =
    2u * static_cast<std::size_t>(kMcuTpAuxMaxRows) * 512u * (16u + sizeof(std::uint32_t));

struct alignas(64) McuTpAuxSlot {
    std::uint32_t ready_seq;
    std::uint32_t count;
    std::uint32_t pad[14];
    float vals[kMcuTpAuxMaxRows];
    std::int32_t ids[kMcuTpAuxMaxRows];
};

static_assert(sizeof(McuTpAuxSlot) * kMcuTpAuxSlots <= kMcuTpAuxBytes,
              "McuTpAuxSlot double buffer must fit within kMcuTpAuxBytes");

SHELF_P2P_HD constexpr bool mcu_tp2_vocab_partition(
    std::uint32_t rank, std::uint32_t rows, std::uint32_t offset, std::uint32_t total) noexcept {
    return rank < 2u && rows != 0u && total <= 0x7fffffffu &&
           total % 2u == 0u && rows == total / 2u && offset == rank * rows;
}

SHELF_P2P_HD constexpr bool mcu_tp_aux_matches(
    std::uint32_t seen, std::uint32_t seq, std::uint32_t received, std::uint32_t expected) noexcept {
    return seen == seq && received == expected && expected != 0u && expected <= kMcuTpAuxMaxRows;
}

SHELF_P2P_HD constexpr bool p2p_argmax_peer_wins(
    float my_val, std::int32_t my_id, float peer_val, std::int32_t peer_id) noexcept {
    const bool my_nan = !(my_val == my_val);
    const bool peer_nan = !(peer_val == peer_val);
    if ((my_id < 0) != (peer_id < 0)) return my_id < 0;
    if (peer_nan) return my_nan && peer_id < my_id;
    if (my_nan) return true;
    return (peer_val > my_val) || (peer_val == my_val && peer_id < my_id);
}

#undef SHELF_P2P_HD

}
