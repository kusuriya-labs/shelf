#include <shelf/components/gpu_mcu/active_slot_table.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using shelf::runtime::gpu_mcu::McuActiveSlotTable;
using shelf::runtime::gpu_mcu::mcu_repack_active_slots;

void check_true(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "CHECK FAILED at line %d: %s\n", line, expr);
        std::exit(1);
    }
}

#define CHECK(expr) check_true((expr), #expr, __LINE__)

void test_init_and_no_exit() {
    McuActiveSlotTable<16u> tbl{};
    tbl.init(4u);
    CHECK(tbl.active_count == 4u);
    CHECK(tbl.initial_count == 4u);
    CHECK(tbl.exited_count == 0u);
    CHECK(tbl.host_yield_requested == 0u);
    for (uint32_t s = 0u; s < 4u; ++s) {
        CHECK(tbl.orig_slot[s] == s);
    }

    uint32_t from[16u]{};
    const uint32_t next = mcu_repack_active_slots(tbl, 0b1111u, from);
    CHECK(next == 4u);
    CHECK(tbl.active_count == 4u);
    CHECK(tbl.exited_count == 0u);
    for (uint32_t s = 0u; s < 4u; ++s) {
        CHECK(from[s] == s);
        CHECK(tbl.orig_slot[s] == s);
    }
}

void test_multi_round_repack() {
    McuActiveSlotTable<16u> tbl{};
    tbl.init(6u);
    uint32_t from[16u]{};

    const uint32_t n1 = mcu_repack_active_slots(tbl, 0b101101u, from);
    CHECK(n1 == 4u);
    CHECK(tbl.active_count == 4u);
    CHECK(from[0] == 0u && tbl.orig_slot[0] == 0u);
    CHECK(from[1] == 2u && tbl.orig_slot[1] == 2u);
    CHECK(from[2] == 3u && tbl.orig_slot[2] == 3u);
    CHECK(from[3] == 5u && tbl.orig_slot[3] == 5u);
    CHECK(tbl.exited_count == 2u);
    CHECK(tbl.exited_slots[0] == 1u);
    CHECK(tbl.exited_slots[1] == 4u);

    const uint32_t n2 = mcu_repack_active_slots(tbl, 0b1010u, from);
    CHECK(n2 == 2u);
    CHECK(tbl.active_count == 2u);
    CHECK(from[0] == 1u && tbl.orig_slot[0] == 2u);
    CHECK(from[1] == 3u && tbl.orig_slot[1] == 5u);
    CHECK(tbl.exited_count == 4u);
    CHECK(tbl.exited_slots[2] == 0u);
    CHECK(tbl.exited_slots[3] == 3u);

    const uint32_t n3 = mcu_repack_active_slots(tbl, 0u, from);
    CHECK(n3 == 0u);
    CHECK(tbl.active_count == 0u);
    CHECK(tbl.exited_count == 6u);
    CHECK(tbl.exited_slots[4] == 2u);
    CHECK(tbl.exited_slots[5] == 5u);
}

void test_clamp_max_slots() {
    McuActiveSlotTable<4u> tbl{};
    tbl.init(99u);
    CHECK(tbl.active_count == 4u);
    CHECK(tbl.initial_count == 4u);
    uint32_t from[4u]{};
    const uint32_t n = mcu_repack_active_slots(tbl, 0b0100u, from);
    CHECK(n == 1u);
    CHECK(from[0] == 2u);
    CHECK(tbl.orig_slot[0] == 2u);
    CHECK(tbl.exited_count == 3u);
    CHECK(tbl.exited_slots[0] == 0u);
    CHECK(tbl.exited_slots[1] == 1u);
    CHECK(tbl.exited_slots[2] == 3u);
}

}

int main() {
    test_init_and_no_exit();
    test_multi_round_repack();
    test_clamp_max_slots();
    return 0;
}
