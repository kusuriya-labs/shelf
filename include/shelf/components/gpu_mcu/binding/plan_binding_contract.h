#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace shelf::runtime::gpu_mcu {

struct alignas(32) McuRuntimeNodeBinding {
    uint16_t enabled = 0;
    uint16_t variant_id = 0;
    uint32_t workgroup_count_x = 0;
    uint32_t workgroup_count_y = 0;
    uint32_t workgroup_count_z = 0;
    uint32_t invocation_index = 0;
    uint32_t variant_override = 0xFFFFFFFFu;
    uint32_t group_segment_size = 0;
};

static_assert(sizeof(McuRuntimeNodeBinding) == 32);
static_assert(alignof(McuRuntimeNodeBinding) == 32);
static_assert(offsetof(McuRuntimeNodeBinding, enabled) == 0);
static_assert(offsetof(McuRuntimeNodeBinding, variant_id) == 2);
static_assert(offsetof(McuRuntimeNodeBinding, workgroup_count_x) == 4);
static_assert(offsetof(McuRuntimeNodeBinding, workgroup_count_y) == 8);
static_assert(offsetof(McuRuntimeNodeBinding, workgroup_count_z) == 12);
static_assert(offsetof(McuRuntimeNodeBinding, invocation_index) == 16);
static_assert(offsetof(McuRuntimeNodeBinding, variant_override) == 20);
static_assert(offsetof(McuRuntimeNodeBinding, group_segment_size) == 24);

struct McuAttentionPathSpan {
    uint32_t node_begin = 0;
    uint32_t prefill_node_end = 0;
    uint32_t direct_node_end = 0;
    uint32_t split_node_end = 0;
    uint32_t split_min_visible = 0;
    uint32_t prefill_min_rows = 0;
};

static_assert(sizeof(McuAttentionPathSpan) == 24);
static_assert(std::is_trivially_copyable_v<McuAttentionPathSpan>);

}
