#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/muse_glimmer/kernels/mcu_abi.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace shelf::muse_glimmer {

inline constexpr std::uint32_t kSidecarV6MetaDim = 16u;
inline constexpr std::uint32_t kSidecarV6ProjDim = kMuseMcuTapProjDim;
inline constexpr std::uint32_t kSidecarV6InDim = kSidecarV6MetaDim + kSidecarV6ProjDim;
inline constexpr std::uint32_t kSidecarV6HidDim = 64u;
inline constexpr std::uint32_t kSidecarV6ConvK = 5u;
inline constexpr std::uint32_t kSidecarV6OutDim = 6u;
inline constexpr std::uint32_t kSidecarV6WeightsMagic = 0x36565346u;
inline constexpr std::uint32_t kSidecarV6LoraMagic = 0x524C4653u;

struct SidecarV6NeuromodState {
    float ne = 0.25f;
    float da = 0.45f;
    float ht5 = 0.45f;
    float ach = 0.35f;
    float cort = 0.05f;
    float ema_entropy = 0.8f;
    float ema_margin = 3.0f;
    float peak_ne = 0.25f;
    float peak_da = 0.45f;
    float last_salience = 0.0f;
    std::uint32_t repeat_streak = 0u;
    std::uint32_t step_count = 0u;
    std::uint32_t error_streak = 0u;
    std::uint32_t success_streak = 0u;
};

struct SidecarV6Scores {
    float prm_survive = 0.5f;
    float fork_risk = 0.0f;
    float stop = 0.0f;
    float abstain = 0.0f;
    float loop_depth = 0.0f;
    float ne_drive = 0.0f;
};

struct SidecarV6Weights {
    bool loaded = false;
    std::array<float, kSidecarV6MetaDim> meta_mean{};
    std::array<float, kSidecarV6MetaDim> meta_inv_std{};
    std::vector<float> w_u;
    std::array<float, kSidecarV6HidDim> b_u{};
    std::array<float, kSidecarV6HidDim> ln_u_g{};
    std::array<float, kSidecarV6HidDim> ln_u_b{};
    std::vector<float> w_in;
    std::array<float, kSidecarV6HidDim> b_in{};
    std::array<float, kSidecarV6HidDim> ln_in_g{};
    std::array<float, kSidecarV6HidDim> ln_in_b{};
    std::vector<float> w_conv;
    std::array<float, kSidecarV6HidDim> b_conv{};
    std::array<float, kSidecarV6HidDim> ln_c_g{};
    std::array<float, kSidecarV6HidDim> ln_c_b{};
    std::vector<float> w_out;
    std::array<float, kSidecarV6OutDim> b_out{};
};

struct SidecarV6LoraBuffer {
    std::uint32_t hidden_size = 0u;
    std::uint32_t rank = 0u;
    std::uint32_t num_slots = 0u;
    float default_scale = 0.0f;
    std::vector<bf16_t> host_a;
    std::vector<bf16_t> host_b;
    struct DeviceCopy {
        bf16_t* dev_a = nullptr;
        bf16_t* dev_b = nullptr;
    };
    static constexpr std::size_t kMaxDevices = 8u;
    std::array<DeviceCopy, kMaxDevices> devs_{};

    Status load_file(const std::string& path);
    Status upload_device(int device_id);
    DeviceCopy device_copy(int device_id) const noexcept;
    Status shutdown() noexcept;
    ~SidecarV6LoraBuffer() noexcept { (void)shutdown(); }
};

struct SidecarV6ControlConfig {
    bool enabled = false;
    bool neuromod_auto = false;
    bool trace_capture = false;
    bool dynamic_loop_auto = false;
    bool surgical_loop_mode = false;
    bool autonomous_fsm = false;
    bool harness_guard = false;
    std::uint32_t budget_tokens = 1024u;
    std::uint32_t min_think_steps_for_stop = 64u;
    std::uint32_t max_rewind_events = 2u;
    float global_attn_scale_mult = 1.0f;
    float ach_prompt_bias = 0.0f;
    std::uint32_t ach_prompt_end = 0u;
    std::uint32_t kv_mask_span_count = 0u;
    std::array<std::uint32_t, kMuseMcuMaxKvMaskSpans> kv_mask_begin{};
    std::array<std::uint32_t, kMuseMcuMaxKvMaskSpans> kv_mask_end{};
    std::uint32_t loop_extra_passes = 0u;
    float loop_lora_scale = 0.0f;
    float sleep_lora_scale = 0.0f;
    float loop_trigger_th = 0.65f;
    float surgical_margin_th = 0.80f;
    float surgical_tap_cos_th = 0.22f;
    std::uint32_t loop_cooldown_steps = 6u;
    float loop_budget_cutoff = 0.75f;
    std::uint32_t loop_max_extra_passes = 1u;
    float fork_trigger_th = 0.60f;
    float stop_trigger_th = 0.85f;
    float abstain_trigger_th = 0.40f;
};

struct SidecarV6TraceRow {
    std::uint32_t step = 0u;
    std::int32_t token_id = 0;
    float margin = 0.0f;
    float entropy = 0.0f;
    float tap_cos_mid_deep = 1.0f;
    float tap_l2_mid = 0.0f;
    float tap_l2_deep = 0.0f;
    std::array<float, kSidecarV6MetaDim> meta{};
    std::array<float, kSidecarV6ProjDim> delta_u{};
    SidecarV6NeuromodState neuromod{};
    SidecarV6Scores scores{};
};

struct SidecarV6AppliedParams {
    float global_attn_scale_mult = 1.0f;
    float ach_prompt_bias = 0.0f;
    std::uint32_t ach_prompt_end = 0u;
    std::uint32_t kv_mask_span_count = 0u;
    std::array<std::uint32_t, kMuseMcuMaxKvMaskSpans> kv_mask_begin{};
    std::array<std::uint32_t, kMuseMcuMaxKvMaskSpans> kv_mask_end{};
    std::uint32_t tap_telemetry_enabled = 0u;
    std::uint32_t loop_extra_passes = 0u;
    const bf16_t* loop_lora_a = nullptr;
    const bf16_t* loop_lora_b = nullptr;
    std::uint32_t loop_lora_rank = 0u;
    std::uint32_t loop_lora_slots = 0u;
    float loop_lora_scale = 0.0f;
    const bf16_t* sleep_lora_a = nullptr;
    const bf16_t* sleep_lora_b = nullptr;
    std::uint32_t sleep_lora_rank = 0u;
    std::uint32_t sleep_lora_slots = 0u;
    float sleep_lora_scale = 0.0f;
};

enum class SidecarV6AutonomousAction : std::uint8_t {
    Continue = 0u,
    ForceStopThinking = 1u,
    RequestRewindFork = 2u,
    FlagAbstain = 3u,
};

struct SidecarV6StepDecision {
    SidecarV6AutonomousAction action = SidecarV6AutonomousAction::Continue;
    float confidence = 0.0f;
    std::uint32_t recommended_loop_passes = 0u;
    std::uint32_t stop_triggers = 0u;
    std::uint32_t rewind_triggers = 0u;
    std::uint32_t abstain_triggers = 0u;
};

struct SidecarV6Snapshot {
    bool enabled = false;
    bool surgical_loop_mode = false;
    bool autonomous_fsm = false;
    bool harness_guard = false;
    bool weights_loaded = false;
    bool loop_lora_loaded = false;
    bool sleep_lora_loaded = false;
    std::uint64_t steps_observed = 0u;
    std::uint64_t loop_extra_steps = 0u;
    std::uint64_t surgical_loop_fires = 0u;
    std::uint32_t stop_triggers = 0u;
    std::uint32_t rewind_triggers = 0u;
    std::uint32_t abstain_triggers = 0u;
    SidecarV6AutonomousAction last_action = SidecarV6AutonomousAction::Continue;
    float last_min_margin = 0.0f;
    float last_top1_val = 0.0f;
    float last_top2_val = 0.0f;
    float last_approx_entropy = 0.0f;
    std::int32_t last_top1_id = 0;
    float tap_l2_mid = 0.0f;
    float tap_l2_deep = 0.0f;
    float tap_cos_mid_deep = 1.0f;
    std::uint32_t active_loop_extra_passes = 0u;
    float active_global_attn_scale_mult = 1.0f;
    float active_ach_prompt_bias = 0.0f;
    SidecarV6NeuromodState neuromod{};
    SidecarV6Scores scores{};
    float abstain_after16_mean = 0.0f;
    float abstain_after16_max = 0.0f;
    std::size_t trace_size = 0u;
};

class SidecarV6Controller {
public:
    SidecarV6Controller() = default;
    ~SidecarV6Controller() noexcept { (void)shutdown(); }

    bool fast_active() const noexcept {
        return active_flag_.load(std::memory_order_acquire);
    }

    bool needs_mcu_route() const noexcept {
        return route_flag_.load(std::memory_order_acquire);
    }

    Status load_weights_file(const std::string& path);
    Status load_loop_lora_file(const std::string& path, int device_id);
    Status load_sleep_lora_file(const std::string& path, int device_id);
    Status load_loop_lora_files(const std::string& path, const std::vector<int>& device_ids);
    Status load_sleep_lora_files(const std::string& path, const std::vector<int>& device_ids);

    void set_config(const SidecarV6ControlConfig& cfg);
    SidecarV6ControlConfig config() const;
    void set_neuromod_state(const SidecarV6NeuromodState& st);
    void set_reasoning_context(bool in_thinking, std::uint32_t generated_tokens, std::uint32_t max_new_tokens);
    void reset_episode(bool keep_inertia);
    void capture_anchor_snapshot();
    void restore_anchor_snapshot();
    void reset_all();
    void apply_feedback(bool passed, bool oracle_error, bool user_correction);

    SidecarV6AppliedParams resolve_step_params(int device_id);
    void on_step_completed(const MuseMcuControlState& ctrl);
    SidecarV6StepDecision evaluate_autonomous_decision(bool in_thinking);

    SidecarV6Snapshot snapshot() const;
    std::vector<SidecarV6TraceRow> drain_trace();
    Status shutdown() noexcept;

    static SidecarV6Scores eval_weights(
        const SidecarV6Weights& w,
        const std::array<float, kSidecarV6MetaDim>& meta,
        const std::array<float, kSidecarV6ProjDim>& delta_u,
        std::array<std::array<float, kSidecarV6HidDim>, kSidecarV6ConvK>& conv_ring,
        std::uint32_t& conv_pos);

private:
    void reset_episode_locked(bool keep_inertia);
    void update_active_flag_locked();

    mutable std::mutex mu_;
    std::atomic<bool> active_flag_{false};
    std::atomic<bool> route_flag_{false};
    SidecarV6ControlConfig cfg_{};
    SidecarV6NeuromodState neuro_{};
    SidecarV6Scores last_scores_{};
    SidecarV6Weights weights_{};
    SidecarV6LoraBuffer loop_lora_{};
    SidecarV6LoraBuffer sleep_lora_{};

    std::uint64_t steps_observed_ = 0u;
    std::uint64_t loop_extra_steps_ = 0u;
    std::uint64_t surgical_loop_fires_ = 0u;
    bool ctx_valid_ = false;
    bool ctx_in_thinking_ = false;
    std::uint32_t ctx_generated_tokens_ = 0u;
    std::uint32_t ctx_max_new_tokens_ = 0u;
    std::uint32_t ctx_steps_in_episode_ = 0u;
    std::uint32_t surgical_cooldown_left_ = 0u;
    std::uint32_t next_surgical_loop_passes_ = 0u;
    std::uint32_t stop_triggers_ = 0u;
    std::uint32_t rewind_triggers_ = 0u;
    std::uint32_t abstain_triggers_ = 0u;
    double abstain_after16_sum_ = 0.0;
    std::uint32_t abstain_after16_count_ = 0u;
    float abstain_after16_max_ = 0.0f;
    std::uint32_t ep_rewind_count_ = 0u;
    std::uint32_t last_rewind_step_ = 0u;
    SidecarV6AutonomousAction last_action_ = SidecarV6AutonomousAction::Continue;
    float last_min_margin_ = 0.0f;
    float last_top1_val_ = 0.0f;
    float last_top2_val_ = 0.0f;
    float last_approx_entropy_ = 0.0f;
    std::int32_t last_top1_id_ = 0;
    float tap_l2_mid_ = 0.0f;
    float tap_l2_deep_ = 0.0f;
    float tap_cos_mid_deep_ = 1.0f;
    std::uint32_t active_loop_extra_passes_ = 0u;
    float active_scale_mult_ = 1.0f;
    float active_ach_bias_ = 0.0f;

    std::array<float, kSidecarV6ProjDim> u_sum_{};
    std::array<float, kSidecarV6ProjDim> prev_u_{};
    std::array<std::array<float, kSidecarV6ProjDim>, 4u> u_hist_{};
    std::uint32_t u_count_ = 0u;
    std::array<std::int32_t, 64u> recent_tokens_{};
    std::uint32_t recent_tok_count_ = 0u;
    std::array<std::array<float, kSidecarV6HidDim>, kSidecarV6ConvK> conv_ring_{};
    std::uint32_t conv_pos_ = 0u;
    bool anchor_valid_ = false;
    SidecarV6NeuromodState anchor_neuro_{};
    SidecarV6Scores anchor_scores_{};
    std::array<float, kSidecarV6ProjDim> anchor_u_sum_{};
    std::array<float, kSidecarV6ProjDim> anchor_prev_u_{};
    std::array<std::array<float, kSidecarV6ProjDim>, 4u> anchor_u_hist_{};
    std::uint32_t anchor_u_count_ = 0u;
    std::array<std::int32_t, 64u> anchor_recent_tokens_{};
    std::uint32_t anchor_recent_tok_count_ = 0u;
    std::array<std::array<float, kSidecarV6HidDim>, kSidecarV6ConvK> anchor_conv_ring_{};
    std::uint32_t anchor_conv_pos_ = 0u;
    double anchor_abstain_sum_ = 0.0;
    std::uint32_t anchor_abstain_count_ = 0u;
    float anchor_abstain_max_ = 0.0f;
    std::uint32_t anchor_surgical_cooldown_ = 0u;
    std::uint32_t anchor_next_surgical_loop_ = 0u;
    std::vector<SidecarV6TraceRow> trace_;
};

SidecarV6Controller& global_muse_sidecar_v6() noexcept;

}
