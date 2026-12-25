#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <vector>

namespace shelf::muse_glimmer {

enum class MuseNopeCrystalQMode : std::uint8_t {
    Recent = 0u,
    PromptAndRecent = 1u,
};

enum class MuseNopeCrystalSwaMode : std::uint8_t {
    Floor = 0u,
    Full = 1u,
    Reset = 2u,
};

struct MuseNopeCrystalConfig {
    bool enabled = false;
    std::uint32_t trigger_tokens = 2800u;
    float keep_ratio = 0.10f;
    std::uint32_t w_keep = 192u;
    std::uint32_t w_obs = 64u;
    std::uint32_t prompt_obs = 32u;
    float mass_bias_scale = 0.0f;
    MuseNopeCrystalQMode q_mode = MuseNopeCrystalQMode::Recent;
    MuseNopeCrystalSwaMode swa_mode = MuseNopeCrystalSwaMode::Floor;
    bool log_events = true;
};

MuseNopeCrystalConfig read_nope_crystal_config_from_env() noexcept;

struct MuseNopeCrystalExternalControl {
    bool session_active = false;
    std::uint32_t record_q_slot = UINT32_MAX;
    std::uint32_t w_obs = 64u;
    std::uint32_t expected_ranks = 1u;

    bool pending_arm = false;
    std::uint64_t arm_epoch = 0u;
    std::uint32_t arm_completed_ranks = 0u;
    std::uint32_t arm_dst_slot = UINT32_MAX;
    std::uint32_t arm_src_q_slot = UINT32_MAX;
    std::uint32_t arm_prompt_len = 0u;
    float arm_keep_ratio = 0.10f;
    std::uint32_t arm_w_keep = 192u;
    float arm_mass_bias_scale = 1.0f;
    bool log_events = true;

    bool last_fired = false;
    double last_kept_mass_ratio = 0.0;
    std::uint32_t last_dropped_count = 0u;
    std::uint32_t last_swa_floor = 0u;
};

void muse_nope_crystal_begin_session(
    std::uint32_t record_q_slot,
    std::uint32_t w_obs = 64u,
    std::uint32_t expected_ranks = 1u) noexcept;
void muse_nope_crystal_arm_slot(
    std::uint32_t dst_slot,
    std::uint32_t src_q_slot,
    std::uint32_t prompt_len,
    float keep_ratio,
    std::uint32_t w_keep,
    float mass_bias_scale) noexcept;
void muse_nope_crystal_end_session() noexcept;
bool muse_nope_crystal_any_active() noexcept;
bool muse_nope_crystal_needs_direct_forward() noexcept;
MuseNopeCrystalExternalControl muse_nope_crystal_snapshot_control() noexcept;

struct MuseNopeCrystalMcuView {
    std::uint32_t slot = UINT32_MAX;
    std::uint32_t global_drop = 0u;
    std::uint32_t swa_floor = 0u;
    float mass_bias = 0.0f;
    const float* mass_k = nullptr;
    const float* mass_v = nullptr;
};

struct MuseNopeCrystalStepPlan {
    bool active = false;
    bool is_rotg4 = false;
    bool has_any_compacted = false;
    bool has_any_fire_now = false;
    bool need_custom_swa_attn = false;
    bool need_custom_global_attn = false;
    bool is_prefill_only = false;
    std::uint32_t num_rows = 0u;
    const std::uint32_t* shifted_positions_pre_append = nullptr;
    const std::uint32_t* shifted_positions_post_fire = nullptr;
    std::uint32_t max_vis_reduction = 0u;
};

class MuseNopeCrystalSpikeState {
public:
    MuseNopeCrystalSpikeState() = default;
    ~MuseNopeCrystalSpikeState() noexcept { (void)shutdown(); }

    MuseNopeCrystalSpikeState(const MuseNopeCrystalSpikeState&) = delete;
    MuseNopeCrystalSpikeState& operator=(const MuseNopeCrystalSpikeState&) = delete;

    Status prepare_step(
        const MuseNopeCrystalConfig& cfg,
        std::uint32_t num_global_layers,
        std::uint32_t q_heads,
        std::uint32_t kv_heads,
        std::uint32_t head_dim,
        std::uint32_t default_swa_window,
        const ::shelf::execution::HostExecutionContext& ctx,
        hipStream_t stream,
        MuseNopeCrystalStepPlan& out_plan);

    Status on_global_layer_post_append(
        const MuseNopeCrystalConfig& cfg,
        const MuseNopeCrystalStepPlan& plan,
        std::uint32_t global_layer_idx,
        std::uint32_t kv_layer_idx,
        const bf16_t* q_ready,
        std::uint32_t q_row_stride,
        float sm_scale,
        const ::shelf::execution::HostExecutionContext& ctx,
        hipStream_t stream);

    Status launch_swa_attention(
        const MuseNopeCrystalStepPlan& plan,
        std::uint32_t swa_layer_idx,
        const bf16_t* q_ready,
        std::uint32_t q_row_stride,
        float* output,
        std::uint32_t output_row_stride,
        float sm_scale,
        std::uint32_t default_swa_window,
        const ::shelf::execution::HostExecutionContext& ctx,
        hipStream_t stream);

    Status launch_global_attention(
        const MuseNopeCrystalStepPlan& plan,
        std::uint32_t global_layer_idx,
        std::uint32_t kv_layer_idx,
        const bf16_t* q_ready,
        std::uint32_t q_row_stride,
        float* output,
        std::uint32_t output_row_stride,
        float sm_scale,
        const ::shelf::execution::HostExecutionContext& ctx,
        hipStream_t stream);

    void finish_step(const MuseNopeCrystalConfig& cfg, const MuseNopeCrystalStepPlan& plan) noexcept;

    MuseNopeCrystalMcuView mcu_view() const noexcept;

    Status preallocate(
        std::uint32_t num_global_layers,
        std::uint32_t q_heads,
        std::uint32_t kv_heads,
        std::uint32_t head_dim,
        std::uint32_t max_obs_q,
        std::uint32_t max_prompt_q,
        std::uint32_t max_seq_cap,
        std::uint32_t max_rows);

    Status shutdown() noexcept;

private:
    struct SlotTrack {
        std::uint64_t handle_id = UINT64_MAX;
        std::uint32_t prompt_len = 0u;
        std::uint32_t last_pos = 0u;
        std::uint32_t prompt_q_count = 0u;
        std::uint32_t recent_q_write = 0u;
        std::uint32_t recent_q_count = 0u;
        bool compacted = false;
        std::uint32_t dropped_count = 0u;
        std::uint32_t swa_floor_pos = 0u;
        float mass_bias = 0.0f;
        std::uint32_t mid_len = 0u;
        std::uint32_t keep_len = 0u;
        std::uint32_t w_keep = 192u;
        float keep_ratio = 0.10f;
        float mass_bias_scale = 0.0f;
        std::uint32_t src_q_slot = UINT32_MAX;
        double mass_ratio_sum = 0.0;
        std::uint32_t mass_ratio_layers = 0u;
    };

    struct FireReq {
        std::uint32_t slot = 0u;
        std::uint32_t src_q_slot = 0u;
        std::uint32_t row_idx = 0u;
        std::uint32_t prompt_len = 0u;
        std::uint32_t cur_pos = 0u;
        std::uint32_t w_keep = 192u;
        std::uint32_t keep_len = 0u;
        float mass_bias_scale = 0.0f;
    };

    struct RecordQReq {
        std::uint32_t slot = 0u;
        std::uint32_t row_begin = 0u;
        std::uint32_t row_count = 0u;
        bool is_prefill = false;
    };

    Status ensure_buffers(
        std::uint32_t num_global_layers,
        std::uint32_t q_heads,
        std::uint32_t kv_heads,
        std::uint32_t head_dim,
        std::uint32_t max_obs_q,
        std::uint32_t max_prompt_q,
        std::uint32_t max_seq_cap,
        std::uint32_t max_rows);

    std::uint32_t num_global_layers_ = 0u;
    std::uint32_t q_heads_ = 0u;
    std::uint32_t kv_heads_ = 0u;
    std::uint32_t head_dim_ = 0u;
    std::uint32_t max_obs_q_ = 0u;
    std::uint32_t max_prompt_q_ = 0u;
    std::uint32_t max_seq_cap_ = 0u;
    std::uint32_t max_tmp_cap_ = 0u;
    std::uint32_t max_rows_cap_ = 0u;
    int device_id_ = -1;
    std::uint64_t session_epoch_seen_ = 0u;
    std::uint64_t arm_epoch_seen_ = 0u;

    bf16_t* d_recent_q_ = nullptr;
    bf16_t* d_prompt_q_ = nullptr;
    bf16_t* d_obs_q_ = nullptr;
    float* d_scores_ = nullptr;
    std::uint32_t* d_sel_pos_ = nullptr;
    std::uint32_t* d_drop_pos_ = nullptr;
    bf16_t* d_tmp_k_ = nullptr;
    bf16_t* d_tmp_v_ = nullptr;
    float* d_mass_k_all_ = nullptr;
    float* d_mass_v_all_ = nullptr;
    std::uint32_t* d_shifted_pos_pre_ = nullptr;
    std::uint32_t* d_shifted_pos_post_ = nullptr;
    std::uint32_t* d_row_swa_floor_ = nullptr;
    float* d_row_mass_bias_ = nullptr;
    std::uint32_t* d_row_mass_slot_flag_ = nullptr;

    std::uint32_t* h_row_slots_ = nullptr;
    std::uint32_t* h_row_pos_ = nullptr;
    std::uint32_t* h_shifted_pre_ = nullptr;
    std::uint32_t* h_shifted_post_ = nullptr;
    std::uint32_t* h_row_swa_floor_ = nullptr;
    float* h_row_mass_bias_ = nullptr;
    std::uint32_t* h_row_mass_flag_ = nullptr;
    float* h_scores_ = nullptr;
    std::uint32_t* h_sel_pos_ = nullptr;
    std::uint32_t* h_drop_pos_ = nullptr;

    std::vector<SlotTrack> slots_;
    std::vector<FireReq> step_fires_;
    std::vector<RecordQReq> step_rec_qs_;
};

}
