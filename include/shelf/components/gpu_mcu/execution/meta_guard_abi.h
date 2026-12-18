#pragma once

#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr uint32_t kMcuMetaH3Win = 16u;
inline constexpr uint32_t kMcuMetaRepHist = 1024u;
inline constexpr uint32_t kMcuMetaBitmapWords = 6300u;

inline constexpr uint32_t kMcuMetaDecisionContinue = 0u;
inline constexpr uint32_t kMcuMetaDecisionAbstainCap = 1u;
inline constexpr uint32_t kMcuMetaDecisionAbstainDrift = 2u;

struct alignas(64) McuMetaGuardPolicy {
    uint32_t enabled;
    uint32_t tok_thinking;
    uint32_t tok_text;
    uint32_t tok_end_msg;
    uint32_t s1_start;
    uint32_t s1_t_cap;
    uint32_t s1_rep_cap;
    uint32_t end_min_t;
    float s1_h_th;
    float s1_h3cos_th;
    float s1_ep_th;
    float end_h_th;
    float end_h3cos_th;
    float end_ep_th;
    uint32_t pad[2];
};

struct alignas(64) McuMetaGuardState {
    uint32_t in_thinking;
    uint32_t think_steps;
    uint32_t h3_count;
    uint32_t h3_ring_pos;
    uint32_t h3cos_count;
    uint32_t ep_count;
    uint32_t rep8_max;
    uint32_t flagged;
    uint32_t decision;
    uint32_t total_steps;
    float h_sum;
    float h3cos_sum;
    float last_h;
    float last_h3cos;
    float last_ep_rate;
    float pad;
};

struct alignas(64) McuMetaGuardArgs {
    const float* block_max_val;
    const float* block_z;
    const float* block_s;
    const float* h3_cur;
    float* h3_ring;
    float* h3_sum;
    uint32_t* tok_hist;
    const uint32_t* ep_bitmap;
    const McuMetaGuardPolicy* policy;
    McuMetaGuardState* state;
    McuMetaGuardState* host_mirror;
    const uint32_t* obs_token_ptr;
    const uint32_t* burst_steps_done;
    const uint32_t* burst_output_ring;
    uint32_t* loop_continue_flag;
    uint32_t hidden_dim;
    uint32_t num_blocks;
    uint32_t obs_mode;
    uint32_t pad;
};

}
