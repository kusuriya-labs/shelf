#pragma once

#include <cstdint>

namespace shelf::kernel {

struct MoePlanArrays {
    int32_t* sel_expert;
    float* sel_weight;
    uint32_t* tile_counts;
    uint32_t* expert_row_begin;
    uint32_t* tile_base;
    uint32_t* expert_group_begin;
    uint32_t* group_expert;
    uint32_t* group_rows;
    uint32_t* group_count;
    int32_t* row_token;
    int32_t* slot_row_of;
    uint32_t* hit_slot;
    uint32_t* hit_rows;
    uint32_t* hit_base;
    uint32_t* hit_count;
    uint32_t* miss_slot;
    uint32_t* miss_rows;
    uint32_t* miss_base;
    uint32_t* miss_count;
    uint32_t* hit_expert_group_begin;
    uint32_t* miss_expert_group_begin;
};

}
