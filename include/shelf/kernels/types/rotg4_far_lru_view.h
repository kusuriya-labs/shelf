#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace shelf::state {

struct alignas(8) FarLruMissEntry {
    uint32_t phys_blk = 0u;
    uint32_t cache_slot = 0u;
};

static_assert(sizeof(FarLruMissEntry) == 8);
static_assert(std::is_trivially_copyable_v<FarLruMissEntry>);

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

static_assert(std::is_trivially_copyable_v<RotG4FarLruDeviceView>);

inline constexpr uint32_t kFarLruWays = 8u;
inline constexpr uint32_t kFarLruMinSlots = 1024u;
inline constexpr uint32_t kFarLruMaxSlots = 4096u;
inline constexpr uint32_t kFarLruMaxRows = 64u;
inline constexpr uint32_t kFarLruMaxBlocksPerRow = 513u;
inline constexpr uint32_t kFarLruMaxLookups = kFarLruMaxRows * kFarLruMaxBlocksPerRow;
inline constexpr std::size_t kFarLruAutoCapBytes = 256ull * 1024ull * 1024ull;
inline constexpr std::size_t kFarLruAlignment = 256u;

}
