#pragma once

#include <cstdint>
#include <type_traits>

namespace shelf::runtime {

constexpr uint32_t kGroupedRowTile = 16u;
constexpr uint32_t kGroupedSlotTileRows = 64u;

struct GroupedRowShape {
    uint32_t experts = 0u;
    uint32_t top_k = 0u;
};

static_assert(std::is_trivially_copyable_v<GroupedRowShape>);

constexpr uint64_t grouped_slot_count(uint32_t rows, GroupedRowShape shape) noexcept {
    return static_cast<uint64_t>(rows) * shape.top_k;
}

constexpr uint32_t grouped_slot_tile_count(uint32_t rows) noexcept {
    return (rows + kGroupedSlotTileRows - 1u) / kGroupedSlotTileRows;
}

constexpr uint32_t grouped_row_tile_count(uint32_t rows, GroupedRowShape shape) noexcept {
    const uint64_t slots = grouped_slot_count(rows, shape);
    const uint64_t waste_bound =
        (slots + static_cast<uint64_t>(shape.experts) * (kGroupedRowTile - 1u)) / kGroupedRowTile;
    const uint64_t per_expert_bound =
        static_cast<uint64_t>(shape.experts) *
        ((rows + kGroupedRowTile - 1u) / kGroupedRowTile);
    uint64_t bound = waste_bound < per_expert_bound ? waste_bound : per_expert_bound;
    if (slots < bound) bound = slots;
    return static_cast<uint32_t>(bound);
}

constexpr uint32_t grouped_row_capacity(uint32_t rows, GroupedRowShape shape) noexcept {
    return grouped_row_tile_count(rows, shape) * kGroupedRowTile;
}

}
