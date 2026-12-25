#pragma once

#include <shelf/inference/scheduling/sampling_params.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace shelf::runtime {

inline constexpr int32_t kMuseTokEom = 200007;
inline constexpr int32_t kMuseTokEot = 200008;
inline constexpr int32_t kMuseTokStart = 200022;
inline constexpr int32_t kMuseTokMessage = 200023;
inline constexpr int32_t kMuseTokAssistant = 140680;
inline constexpr int32_t kMuseTokSpaceTo = 328;
inline constexpr int32_t kMuseTokEqSelf = 19669;
inline constexpr int32_t kMuseTokEqUser = 76976;
inline constexpr int32_t kMuseTokAtem = 33255;
inline constexpr int32_t kMuseTokColonFunction = 50337;
inline constexpr int32_t kMuseTokUnderscoreCalls = 123688;

inline constexpr uint32_t kMuseGuardMaxForcedTokens = 8u;
inline constexpr uint32_t kMuseGuardMaxBanTokens = 8u;
inline constexpr uint32_t kMuseGuardRepeatWindow = 128u;
inline constexpr uint32_t kMuseGuardRepeatNgram = 8u;

inline constexpr int kMuseSidecarActionContinue = 0;
inline constexpr int kMuseSidecarActionForceStop = 1;
inline constexpr int kMuseSidecarActionRewindFork = 2;
inline constexpr int kMuseSidecarActionAbstain = 3;

struct MuseReasoningGuardConfig {
    bool stop_to_answer_enabled = true;
    float stop_hard_budget_ratio = 0.94f;
    uint32_t stop_min_answer_reserve = 1024u;
    float stop_min_t_ratio = 0.25f;
    uint32_t stop_min_think_steps = 128u;
    uint32_t stop_repeat_trigger = 0u;
    bool stop_preserve_tool_choice = true;

    bool rollback_enabled = false;
    uint32_t rollback_anchor_step = 16u;
    uint32_t rollback_min_step = 64u;
    uint32_t rollback_max_step = 256u;
    uint32_t rollback_max_events = 2u;
    float rollback_temp_boost = 0.35f;
    uint32_t rollback_boost_steps = 12u;
    uint32_t rollback_repeat_trigger = 3u;
    uint32_t rollback_force_at_step = 0u;
};

struct MuseReasoningGuardStats {
    uint64_t stop_hits = 0u;
    uint64_t stop_by_budget = 0u;
    uint64_t stop_by_repeat = 0u;
    uint64_t stop_by_sidecar = 0u;
    uint64_t rollback_anchors = 0u;
    uint64_t rollback_hits = 0u;
    uint64_t rollback_by_sidecar = 0u;
    uint64_t rollback_by_repeat = 0u;
    uint64_t rollback_by_forced = 0u;
    uint64_t rollback_skipped_unsafe = 0u;
};

struct MuseSidecarCallbacks {
    std::function<int(bool in_thinking)> evaluate_decision;
    std::function<void()> capture_anchor;
    std::function<void()> restore_anchor;
    std::function<void(bool in_thinking, uint32_t generated_tokens, uint32_t max_new_tokens)> on_reasoning_context;
};

enum class MuseStopReason : uint8_t {
    None = 0u,
    Budget = 1u,
    Repeat = 2u,
    Sidecar = 3u,
};

enum class MuseRollbackReason : uint8_t {
    None = 0u,
    Sidecar = 1u,
    Repeat = 2u,
    Forced = 3u,
};

struct MuseReasoningGuardRequestState {
    bool active = false;
    bool allow_tools = false;
    uint32_t max_new_tokens = 0u;
    MuseReasoningGuardConfig cfg{};

    bool in_thinking = false;
    bool ever_thought = false;
    bool already_answered = false;
    bool bridged = false;
    uint32_t think_steps = 0u;
    int32_t prev_tok2 = -1;
    int32_t prev_tok1 = -1;

    std::array<int32_t, kMuseGuardRepeatWindow> rep_ring{};
    uint32_t rep_count = 0u;
    uint32_t repeat_streak = 0u;

    std::array<int32_t, kMuseGuardMaxForcedTokens> forced_queue{};
    uint32_t forced_head = 0u;
    uint32_t forced_tail = 0u;
    bool arm_post_bridge_self_ban = false;

    std::array<int32_t, kMuseGuardMaxBanTokens> ban_tokens{};
    uint32_t ban_count = 0u;
    bool ban_active_for_next_step = false;
    bool ban_armed_this_step = false;

    bool anchor_captured = false;
    uint32_t anchor_kv_pos = 0u;
    uint32_t anchor_generated_len = 0u;
    int32_t anchor_pending_decode_token = -1;
    uint32_t anchor_think_steps = 0u;
    int32_t anchor_prev_tok2 = -1;
    int32_t anchor_prev_tok1 = -1;
    std::array<int32_t, kMuseGuardRepeatWindow> anchor_rep_ring{};
    uint32_t anchor_rep_count = 0u;
    uint32_t anchor_repeat_streak = 0u;
    std::vector<std::byte> anchor_swa_buf;

    std::array<int32_t, kMuseGuardMaxBanTokens> rollback_banned{};
    uint32_t rollback_banned_count = 0u;
    uint32_t rollback_count = 0u;
    uint32_t boost_steps_remaining = 0u;

    MuseStopReason last_stop_reason = MuseStopReason::None;
    MuseRollbackReason last_rollback_reason = MuseRollbackReason::None;

    void reset_for_prompt(
        const std::vector<int32_t>& input_tokens,
        uint32_t max_new,
        bool prompt_has_tools,
        const MuseReasoningGuardConfig& config) noexcept;

    void release_buffers() noexcept;

    bool stop_enabled() const noexcept { return active && cfg.stop_to_answer_enabled; }
    bool rollback_enabled() const noexcept { return active && cfg.rollback_enabled; }

    bool has_forced_tokens() const noexcept {
        return active && forced_head < forced_tail;
    }
    int32_t peek_forced_token() const noexcept {
        return has_forced_tokens() ? forced_queue[forced_head] : -1;
    }
    int32_t pop_forced_token() noexcept;
    void on_forced_token_published(int32_t token) noexcept;

    bool has_active_ban_tokens() const noexcept {
        return active && ban_active_for_next_step && ban_count > 0u;
    }

    bool should_hold_emitted(uint32_t generated_tokens) const noexcept;
    bool should_capture_anchor(uint32_t generated_tokens) const noexcept;
    MuseRollbackReason evaluate_rollback_trigger(
        uint32_t generated_tokens,
        int sidecar_action) const noexcept;

    void record_anchor(
        uint32_t kv_pos,
        uint32_t generated_len,
        int32_t pending_decode_token) noexcept;

    void apply_rollback_state(
        int32_t rejected_branch_token,
        MuseRollbackReason reason) noexcept;

    void ingest_token(int32_t token, uint32_t generated_tokens, int sidecar_action) noexcept;

    bool trigger_stop_to_answer(MuseStopReason reason) noexcept;

    scheduling::SamplingConfig apply_boost_sampling(
        const scheduling::SamplingConfig& base) const noexcept;
};

MuseReasoningGuardConfig muse_reasoning_guard_config() noexcept;
void set_muse_reasoning_guard_config(const MuseReasoningGuardConfig& cfg) noexcept;
void reset_muse_reasoning_guard_config() noexcept;

MuseReasoningGuardStats muse_reasoning_guard_stats() noexcept;
void reset_muse_reasoning_guard_stats() noexcept;
void record_muse_stop_stat(MuseStopReason reason) noexcept;
void record_muse_rollback_anchor_stat() noexcept;
void record_muse_rollback_stat(MuseRollbackReason reason) noexcept;
void record_muse_rollback_skipped_unsafe_stat() noexcept;

void register_muse_sidecar_callbacks(MuseSidecarCallbacks callbacks);
void clear_muse_sidecar_callbacks();
int invoke_muse_sidecar_decision(bool in_thinking) noexcept;
void invoke_muse_sidecar_capture_anchor() noexcept;
void invoke_muse_sidecar_restore_anchor() noexcept;
void invoke_muse_sidecar_reasoning_context(
    bool in_thinking, uint32_t generated_tokens, uint32_t max_new_tokens) noexcept;

bool detect_muse_prompt_has_tools(const std::vector<int32_t>& input_tokens) noexcept;

}
