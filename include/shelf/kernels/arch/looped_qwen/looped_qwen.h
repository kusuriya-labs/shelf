#pragma once

#include <shelf/runtime/batch/device_batch_context.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {

struct LoopedWorkspaceEntryArgs {
    const void* m_prev = nullptr;
    const void* anchor = nullptr;
    const float* norm_s = nullptr;
    const float* norm_a = nullptr;
    const void* entry_a = nullptr;
    const void* entry_b = nullptr;
    const float* gs_eff = nullptr;
    const float* gm_eff = nullptr;
    float* scratch = nullptr;
    void* output = nullptr;
    uint32_t rows = 0;
    uint32_t hidden = 0;
    uint32_t rank = 0;
    uint32_t m_prev_stride = 0;
    uint32_t anchor_stride = 0;
    uint32_t output_stride = 0;
    uint32_t scratch_floats = 0;
    uint32_t hc_count = 1;
    uint32_t s_hat_mode = 0;
    float eps = 1.0e-5f;
};

struct LoopedCrossPassMixerArgs {
    const void* x = nullptr;
    const void* m_prev = nullptr;
    const float* norm_w = nullptr;
    const void* mix_a = nullptr;
    const void* mix_b = nullptr;
    const float* g_eff = nullptr;
    const float* dk_eff = nullptr;
    float* scratch = nullptr;
    void* output = nullptr;
    uint32_t rows = 0;
    uint32_t hidden = 0;
    uint32_t rank = 0;
    uint32_t x_stride = 0;
    uint32_t m_prev_stride = 0;
    uint32_t output_stride = 0;
    uint32_t scratch_floats = 0;
    uint32_t hc_count = 1;
    float eps = 1.0e-5f;
};

struct LoopedLoraAddArgs {
    const void* y_base = nullptr;
    const void* x = nullptr;
    const void* lora_a = nullptr;
    const void* lora_b = nullptr;
    const float* gate_eff = nullptr;
    float* scratch = nullptr;
    void* output = nullptr;
    float uniform_scale = 1.0f;
    uint32_t rows = 0;
    uint32_t in_features = 0;
    uint32_t out_features = 0;
    uint32_t rank = 0;
    uint32_t x_stride = 0;
    uint32_t y_base_stride = 0;
    uint32_t output_stride = 0;
    uint32_t y_base_is_f32 = 0;
    uint32_t output_is_f32 = 0;
    uint32_t scratch_floats = 0;
    bool f32_weights = false;
    bool bf16_intermediates = false;
};

struct LoopedCdHiddenArgs {
    const void* m_last = nullptr;
    const void* m_prev = nullptr;
    void* output = nullptr;
    uint32_t* think_state = nullptr;
    uint32_t* think_mask = nullptr;
    const ::shelf::runtime::DeviceBatchContext* batch_ctx = nullptr;
    const int32_t* tree_row_parent = nullptr;
    float alpha = 0.0f;
    uint32_t gate_mode = 0;
    int32_t think_start_id = 248068;
    int32_t think_end_id = 248069;
    uint32_t rows = 0;
    uint32_t hidden = 0;
    uint32_t m_last_stride = 0;
    uint32_t m_prev_stride = 0;
    uint32_t output_stride = 0;
    uint32_t think_state_capacity = 0;
    uint32_t think_mask_capacity = 0;
    float rms_epsilon = 0.0f;
};

hipError_t launch_looped_workspace_entry(
    const LoopedWorkspaceEntryArgs& args,
    hipStream_t stream);

hipError_t launch_looped_cross_pass_mixer(
    const LoopedCrossPassMixerArgs& args,
    hipStream_t stream);

hipError_t launch_looped_lora_add(
    const LoopedLoraAddArgs& args,
    hipStream_t stream);

hipError_t launch_looped_cd_hidden(
    const LoopedCdHiddenArgs& args,
    hipStream_t stream);

hipError_t launch_looped_think_commit_from_mask(
    uint32_t* think_state,
    uint32_t slot,
    const uint32_t* think_mask,
    uint32_t winning_row,
    hipStream_t stream);

hipError_t launch_looped_think_state_set(
    uint32_t* think_state,
    uint32_t slot,
    uint32_t value,
    hipStream_t stream);

}
