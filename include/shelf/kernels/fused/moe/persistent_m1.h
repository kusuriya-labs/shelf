#pragma once

#include <shelf/core/memory/types.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

struct alignas(64) MoePersistentCtrl {
    uint64_t arrival;
    uint64_t flag;
    uint32_t plan_ready;
    uint32_t queue_p1;
    uint32_t queue_p2;
    float shared_logit;
    float router_logits[256];
};

struct MoePersistentEp4Workspace {
    float router_logits[512];
    uint32_t ep4_owned_count;
    uint32_t ep4_owned_expert[10];
    float ep4_owned_weight[10];
    alignas(16) shelf::bf16_t ep4_routed_gate[10][640];
    alignas(16) shelf::bf16_t ep4_routed_up[10][640];
    alignas(16) shelf::bf16_t ep4_routed_out[10][2560];
    alignas(16) shelf::bf16_t ep4_shared_gate[640];
    alignas(16) shelf::bf16_t ep4_shared_up[640];
    alignas(16) shelf::bf16_t ep4_shared_out[2560];
};

struct MoePersistentB1Args {
    const shelf::bf16_t* post_norm;
    const shelf::bf16_t* attention_residual;
    shelf::bf16_t* layer_output;
    const shelf::bf16_t* router_weight;
    const shelf::bf16_t* shared_scale_weight;
    const uint8_t* routed_gate_trellis;
    const uint8_t* routed_gate_suh;
    const uint8_t* routed_gate_svh;
    uint64_t routed_gate_trellis_stride;
    uint64_t routed_gate_suh_stride;
    uint64_t routed_gate_svh_stride;
    const uint8_t* routed_up_trellis;
    const uint8_t* routed_up_suh;
    const uint8_t* routed_up_svh;
    uint64_t routed_up_trellis_stride;
    uint64_t routed_up_suh_stride;
    uint64_t routed_up_svh_stride;
    const uint8_t* routed_down_trellis;
    const uint8_t* routed_down_suh;
    const uint8_t* routed_down_svh;
    uint64_t routed_down_trellis_stride;
    uint64_t routed_down_suh_stride;
    uint64_t routed_down_svh_stride;
    const uint32_t* shared_gate_trellis;
    const uint16_t* shared_gate_suh;
    const uint16_t* shared_gate_svh;
    const uint32_t* shared_up_trellis;
    const uint16_t* shared_up_suh;
    const uint16_t* shared_up_svh;
    const uint32_t* shared_down_trellis;
    const uint16_t* shared_down_suh;
    const uint16_t* shared_down_svh;
    shelf::bf16_t* gate_rows;
    shelf::bf16_t* up_rows;
    shelf::bf16_t* expert_out;
    shelf::bf16_t* shared_gate_out;
    shelf::bf16_t* shared_up_out;
    shelf::bf16_t* shared_out;
    uint32_t gate_row_stride;
    uint32_t up_row_stride;
    uint32_t expert_out_stride;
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
    uint32_t* hit_expert_group_begin;
    uint32_t* miss_count;
    uint32_t group_capacity;
    uint32_t shared_logit_bf16;
    uint32_t shared_gate_up_splits;
    uint32_t* error_word;
    MoePersistentCtrl* ctrl;
};

struct MoePersistentEp4B1Args {
    const shelf::bf16_t* post_norm;
    shelf::bf16_t* combine_output;
    const shelf::bf16_t* router_weight;
    const shelf::bf16_t* shared_scale_weight;
    const uint8_t* routed_gate_trellis;
    const uint8_t* routed_gate_suh;
    const uint8_t* routed_gate_svh;
    uint64_t routed_gate_trellis_stride;
    uint64_t routed_gate_suh_stride;
    uint64_t routed_gate_svh_stride;
    const uint8_t* routed_up_trellis;
    const uint8_t* routed_up_suh;
    const uint8_t* routed_up_svh;
    uint64_t routed_up_trellis_stride;
    uint64_t routed_up_suh_stride;
    uint64_t routed_up_svh_stride;
    const uint8_t* routed_down_trellis;
    const uint8_t* routed_down_suh;
    const uint8_t* routed_down_svh;
    uint64_t routed_down_trellis_stride;
    uint64_t routed_down_suh_stride;
    uint64_t routed_down_svh_stride;
    const uint32_t* shared_gate_trellis;
    const uint16_t* shared_gate_suh;
    const uint16_t* shared_gate_svh;
    const uint32_t* shared_up_trellis;
    const uint16_t* shared_up_suh;
    const uint16_t* shared_up_svh;
    const uint32_t* shared_down_trellis;
    const uint16_t* shared_down_suh;
    const uint16_t* shared_down_svh;
    uint32_t expert_begin;
    uint32_t has_shared;
    uint32_t shared_nmajor;
    uint32_t shared_logit_bf16;
    uint32_t shared_gate_up_splits;
    uint32_t swiglu_bf16_intermediate;
    uint32_t* error_word;
    MoePersistentCtrl* ctrl;
    MoePersistentEp4Workspace* workspace;
};

hipError_t try_launch_moe_b1_persistent_m1(const MoePersistentB1Args& args, hipStream_t stream,
                                            bool& launched);
bool moe_b1_persistent_m1_supported();

hipError_t launch_moe_b1_persistent_m1(const MoePersistentB1Args& args, hipStream_t stream);

hipError_t try_launch_moe_b1_persistent_ep4_m1(const MoePersistentEp4B1Args& args,
                                               hipStream_t stream, bool& launched);
bool moe_b1_persistent_ep4_m1_supported();

hipError_t launch_moe_b1_persistent_ep4_m1(const MoePersistentEp4B1Args& args, hipStream_t stream);

}
