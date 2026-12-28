#pragma once

#include <cstdint>

namespace shelf::runtime::gpu_mcu {

#if defined(__HIPCC__) || defined(__CUDACC__)
#define SHELF_MCU_HD __host__ __device__
#else
#define SHELF_MCU_HD
#endif

template <uint32_t MaxSlots>
struct alignas(64) McuActiveSlotTable {
    static constexpr uint32_t kMaxSlots = MaxSlots;

    uint32_t active_count = 0u;
    uint32_t initial_count = 0u;
    uint32_t exited_count = 0u;
    uint32_t host_yield_requested = 0u;
    uint32_t orig_slot[MaxSlots]{};
    uint32_t exited_slots[MaxSlots]{};

    SHELF_MCU_HD void init(uint32_t count) noexcept {
        const uint32_t n = count > MaxSlots ? MaxSlots : count;
        active_count = n;
        initial_count = n;
        exited_count = 0u;
        host_yield_requested = 0u;
        for (uint32_t s = 0u; s < n; ++s) {
            orig_slot[s] = s;
        }
        for (uint32_t s = n; s < MaxSlots; ++s) {
            orig_slot[s] = 0u;
        }
        for (uint32_t s = 0u; s < MaxSlots; ++s) {
            exited_slots[s] = 0u;
        }
    }
};

template <uint32_t MaxSlots>
SHELF_MCU_HD inline uint32_t mcu_repack_active_slots(
    McuActiveSlotTable<MaxSlots>& table,
    uint32_t alive_mask,
    uint32_t* compacted_from) noexcept {
    const uint32_t old_active = table.active_count > MaxSlots ? MaxSlots : table.active_count;
    uint32_t next_active = 0u;
    for (uint32_t s = 0u; s < old_active; ++s) {
        const uint32_t orig = table.orig_slot[s];
        if ((alive_mask & (1u << s)) != 0u) {
            if (compacted_from != nullptr) {
                compacted_from[next_active] = s;
            }
            table.orig_slot[next_active] = orig;
            ++next_active;
        } else {
            if (table.exited_count < MaxSlots) {
                table.exited_slots[table.exited_count++] = orig;
            }
        }
    }
    table.active_count = next_active;
    return next_active;
}

#undef SHELF_MCU_HD

}
