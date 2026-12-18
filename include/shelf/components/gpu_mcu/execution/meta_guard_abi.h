#pragma once

#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr uint32_t kMcuMetaH3Win = 16u;
inline constexpr uint32_t kMcuMetaRepHist = 1024u;
inline constexpr uint32_t kMcuMetaBitmapWords = 6300u;
inline constexpr uint32_t kMcuMetaRingCap = 256u;

inline constexpr uint32_t kMcuMetaFrameFlagThinking = 1u << 0u;
inline constexpr uint32_t kMcuMetaFrameFlagEpHit = 1u << 1u;
inline constexpr uint32_t kMcuMetaFrameFlagFlagged = 1u << 2u;
inline constexpr uint32_t kMcuMetaFrameFlagMidAbort = 1u << 3u;

inline constexpr uint32_t kMcuMetaDecisionContinue = 0u;
inline constexpr uint32_t kMcuMetaDecisionAbstainCap = 1u;
inline constexpr uint32_t kMcuMetaDecisionAbstainDrift = 2u;
inline constexpr uint32_t kMcuMetaDecisionMidProbeAbort = 3u;

struct alignas(32) McuMetaStateFrame {
    uint32_t step;
    uint32_t token;
    uint32_t flags;
    uint32_t decision;
    float entropy;
    float margin;
    float h3cos;
    float aux;
};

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
    uint32_t stop_on_decision;
    uint32_t mid_enabled;
    uint32_t mid_min_t;
    float mid_probe_th;
    float mid_probe_bias;
    uint32_t pad[13];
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
    uint32_t ring_write_pos;
    uint32_t mid_probe_count;
    float h_sum;
    float h3cos_sum;
    float margin_sum;
    float mid_probe_sum;
    float last_h;
    float last_h3cos;
    float last_margin;
    float last_ep_rate;
    float last_aux;
    float last_mid_cos;
    uint32_t pad[10];
};

struct alignas(64) McuMetaGuardArgs {
    const float* block_max_val;
    const float* block_second_val;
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
    McuMetaStateFrame* meta_ring;
    const uint32_t* obs_token_ptr;
    const uint32_t* burst_steps_done;
    const uint32_t* burst_output_ring;
    uint32_t* loop_continue_flag;
    const float* mid_v_prev;
    const float* mid_v_cur;
    const float* mid_probe_w;
    uint32_t* mid_continue_flag;
    uint32_t hidden_dim;
    uint32_t num_blocks;
    uint32_t obs_mode;
    uint32_t ring_cap;
    uint32_t first_token;
    uint32_t pad[2];
};

}
