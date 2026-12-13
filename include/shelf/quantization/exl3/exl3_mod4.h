#pragma once

#include <cstdint>

namespace shelf::quantization::exl3 {

#if defined(__HIPCC__)
#define SHELF_EXL3_MOD4_HD __host__ __device__ __forceinline__
#else
#define SHELF_EXL3_MOD4_HD inline
#endif

constexpr std::uint32_t kExl3Mod4AxisNone = 0u;
constexpr std::uint32_t kExl3Mod4AxisColN = 1u;
constexpr std::uint32_t kExl3Mod4AxisRowK = 2u;
constexpr std::uint32_t kExl3Mod4BlockElements = 128u;
constexpr std::uint32_t kExl3Mod2Ranks = 2u;
constexpr std::uint32_t kExl3Mod4Ranks = 4u;

SHELF_EXL3_MOD4_HD constexpr bool exl3_mod4_needed(std::uint32_t intermediate,
                                                   std::uint32_t tp_size) noexcept {
    return (tp_size == kExl3Mod2Ranks || tp_size == kExl3Mod4Ranks) &&
           intermediate >= kExl3Mod4BlockElements * tp_size &&
           (intermediate % kExl3Mod4BlockElements) == 0u &&
           ((intermediate / tp_size) % kExl3Mod4BlockElements) != 0u;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_max_local_width(
    std::uint32_t intermediate, std::uint32_t tp_size = kExl3Mod4Ranks) noexcept {
    const std::uint32_t total_blocks = intermediate / kExl3Mod4BlockElements;
    const std::uint32_t base_blocks = total_blocks / tp_size;
    const std::uint32_t rem_blocks = total_blocks % tp_size;
    return (base_blocks + (rem_blocks != 0u ? 1u : 0u)) * kExl3Mod4BlockElements;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_pack(
    std::uint32_t axis,
    std::uint32_t rank,
    std::uint32_t base_blocks,
    std::uint32_t rem_blocks,
    std::uint32_t tp_size = kExl3Mod4Ranks) noexcept {
    const std::uint32_t mode = (tp_size == kExl3Mod2Ranks) ? 1u : 0u;
    return (axis & 3u) | ((rank & 3u) << 2u) | ((rem_blocks & 3u) << 4u) |
           ((mode & 3u) << 6u) | (base_blocks << 8u);
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_pack_for_width(
    std::uint32_t axis,
    std::uint32_t rank,
    std::uint32_t intermediate,
    std::uint32_t tp_size = kExl3Mod4Ranks) noexcept {
    const std::uint32_t total_blocks = intermediate / kExl3Mod4BlockElements;
    return exl3_mod4_pack(axis, rank, total_blocks / tp_size,
                          total_blocks % tp_size, tp_size);
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_axis(std::uint32_t packed) noexcept {
    return packed & 3u;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_rank(std::uint32_t packed) noexcept {
    return (packed >> 2u) & 3u;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_rem_blocks(std::uint32_t packed) noexcept {
    return (packed >> 4u) & 3u;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_ranks(std::uint32_t packed) noexcept {
    return ((packed >> 6u) & 3u) == 1u ? kExl3Mod2Ranks : kExl3Mod4Ranks;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_base_blocks(std::uint32_t packed) noexcept {
    return packed >> 8u;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_rot(
    std::uint32_t expert,
    std::uint32_t rank,
    std::uint32_t ranks = kExl3Mod4Ranks) noexcept {
    return ranks == kExl3Mod2Ranks
               ? ((rank ^ (expert & 1u)) & 1u)
               : ((rank - (expert & 3u) + 4u) & 3u);
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_expert_blocks(
    std::uint32_t expert, std::uint32_t packed) noexcept {
    const std::uint32_t base = exl3_mod4_base_blocks(packed);
    const std::uint32_t rem = exl3_mod4_rem_blocks(packed);
    const std::uint32_t rot = exl3_mod4_rot(expert, exl3_mod4_rank(packed), exl3_mod4_ranks(packed));
    return base + (rot < rem ? 1u : 0u);
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_global_block_offset(
    std::uint32_t expert, std::uint32_t packed) noexcept {
    const std::uint32_t base = exl3_mod4_base_blocks(packed);
    const std::uint32_t rem = exl3_mod4_rem_blocks(packed);
    const std::uint32_t rot = exl3_mod4_rot(expert, exl3_mod4_rank(packed), exl3_mod4_ranks(packed));
    const std::uint32_t extra = rot < rem ? rot : rem;
    return rot * base + extra;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_block_offset(
    std::uint32_t expert, std::uint32_t packed) noexcept {
    const std::uint32_t base = exl3_mod4_base_blocks(packed);
    const std::uint32_t rem = exl3_mod4_rem_blocks(packed);
    const std::uint32_t rank = exl3_mod4_rank(packed);
    if (exl3_mod4_ranks(packed) == kExl3Mod2Ranks) {
        const std::uint32_t q = expert >> 1u;
        const std::uint32_t m = expert & 1u;
        std::uint32_t off = q * (2u * base + rem) + m * base;
        if (m > 0u && (rank & 1u) < rem) ++off;
        return off;
    }
    const std::uint32_t q = expert >> 2u;
    const std::uint32_t m = expert & 3u;
    std::uint32_t off = q * (4u * base + rem) + m * base;
    if (m > 0u && (rank & 3u) < rem) ++off;
    if (m > 1u && ((rank + 3u) & 3u) < rem) ++off;
    if (m > 2u && ((rank + 2u) & 3u) < rem) ++off;
    return off;
}

SHELF_EXL3_MOD4_HD constexpr std::uint32_t exl3_mod4_total_blocks(
    std::uint32_t experts, std::uint32_t packed) noexcept {
    return exl3_mod4_block_offset(experts, packed);
}

#undef SHELF_EXL3_MOD4_HD

}
