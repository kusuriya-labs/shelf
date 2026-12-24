#include <shelf/components/sampling/muse_reasoning_guard.h>

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace shelf::runtime {
namespace {

std::mutex g_guard_mu;
bool g_guard_initialized = false;
MuseReasoningGuardConfig g_guard_cfg{};
MuseSidecarCallbacks g_sidecar_cb{};

std::atomic<uint64_t> g_stat_stop_hits{0u};
std::atomic<uint64_t> g_stat_stop_budget{0u};
std::atomic<uint64_t> g_stat_stop_repeat{0u};
std::atomic<uint64_t> g_stat_stop_sidecar{0u};
std::atomic<uint64_t> g_stat_rb_anchors{0u};
std::atomic<uint64_t> g_stat_rb_hits{0u};
std::atomic<uint64_t> g_stat_rb_sidecar{0u};
std::atomic<uint64_t> g_stat_rb_repeat{0u};
std::atomic<uint64_t> g_stat_rb_forced{0u};
std::atomic<uint64_t> g_stat_rb_skipped{0u};

bool parse_env_bool(const char* name, bool default_val) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return default_val;
    if (std::strcmp(raw, "1") == 0 || std::strcmp(raw, "true") == 0 ||
        std::strcmp(raw, "TRUE") == 0 || std::strcmp(raw, "on") == 0) {
        return true;
    }
    if (std::strcmp(raw, "0") == 0 || std::strcmp(raw, "false") == 0 ||
        std::strcmp(raw, "FALSE") == 0 || std::strcmp(raw, "off") == 0) {
        return false;
    }
    return default_val;
}

float parse_env_float(const char* name, float default_val, float lo, float hi) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return default_val;
    char* end = nullptr;
    const float v = std::strtof(raw, &end);
    if (end == raw || !(v >= lo && v <= hi)) return default_val;
    return v;
}

uint32_t parse_env_u32(const char* name, uint32_t default_val, uint32_t lo, uint32_t hi) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return default_val;
    char* end = nullptr;
    const unsigned long v = std::strtoul(raw, &end, 10);
    if (end == raw || v < lo || v > hi) return default_val;
    return static_cast<uint32_t>(v);
}

MuseReasoningGuardConfig load_default_config_from_env() noexcept {
    MuseReasoningGuardConfig cfg{};
    cfg.stop_to_answer_enabled = parse_env_bool("SHELF_MUSE_STOP_TO_ANSWER", cfg.stop_to_answer_enabled);
    cfg.stop_hard_budget_ratio = parse_env_float("SHELF_MUSE_STOP_BUDGET_RATIO", cfg.stop_hard_budget_ratio, 0.20f, 0.98f);
    cfg.stop_min_answer_reserve = parse_env_u32("SHELF_MUSE_STOP_RESERVE", cfg.stop_min_answer_reserve, 16u, 4096u);
    cfg.stop_min_t_ratio = parse_env_float("SHELF_MUSE_STOP_MIN_T_RATIO", cfg.stop_min_t_ratio, 0.05f, 0.90f);
    cfg.stop_min_think_steps = parse_env_u32("SHELF_MUSE_STOP_MIN_THINK", cfg.stop_min_think_steps, 16u, 8192u);
    cfg.stop_repeat_trigger = parse_env_u32("SHELF_MUSE_STOP_REPEAT", cfg.stop_repeat_trigger, 0u, 32u);
    cfg.stop_preserve_tool_choice = parse_env_bool("SHELF_MUSE_STOP_PRESERVE_TOOLS", cfg.stop_preserve_tool_choice);

    cfg.rollback_enabled = parse_env_bool("SHELF_MUSE_ROLLBACK", false);
    cfg.rollback_anchor_step = parse_env_u32("SHELF_MUSE_ROLLBACK_ANCHOR", cfg.rollback_anchor_step, 4u, 256u);
    cfg.rollback_min_step = parse_env_u32("SHELF_MUSE_ROLLBACK_MIN_STEP", cfg.rollback_min_step, 16u, 1024u);
    cfg.rollback_max_step = parse_env_u32("SHELF_MUSE_ROLLBACK_MAX_STEP", cfg.rollback_max_step, 32u, 2048u);
    cfg.rollback_max_events = parse_env_u32("SHELF_MUSE_ROLLBACK_MAX_EVENTS", cfg.rollback_max_events, 0u, 4u);
    cfg.rollback_temp_boost = parse_env_float("SHELF_MUSE_ROLLBACK_TEMP_BOOST", cfg.rollback_temp_boost, 0.0f, 1.5f);
    cfg.rollback_boost_steps = parse_env_u32("SHELF_MUSE_ROLLBACK_BOOST_STEPS", cfg.rollback_boost_steps, 0u, 64u);
    cfg.rollback_repeat_trigger = parse_env_u32("SHELF_MUSE_ROLLBACK_REPEAT", cfg.rollback_repeat_trigger, 0u, 32u);
    cfg.rollback_force_at_step = parse_env_u32("SHELF_MUSE_ROLLBACK_FORCE_STEP", 0u, 0u, 2048u);
    return cfg;
}

MuseReasoningGuardConfig clamp_config(MuseReasoningGuardConfig cfg) noexcept {
    cfg.stop_hard_budget_ratio = std::clamp(cfg.stop_hard_budget_ratio, 0.20f, 0.98f);
    cfg.stop_min_answer_reserve = std::clamp(cfg.stop_min_answer_reserve, 16u, 4096u);
    cfg.stop_min_t_ratio = std::clamp(cfg.stop_min_t_ratio, 0.05f, 0.90f);
    cfg.stop_min_think_steps = std::clamp(cfg.stop_min_think_steps, 16u, 8192u);
    cfg.stop_repeat_trigger = std::min(cfg.stop_repeat_trigger, 32u);
    cfg.rollback_anchor_step = std::clamp(cfg.rollback_anchor_step, 4u, 256u);
    cfg.rollback_min_step = std::clamp(cfg.rollback_min_step, 16u, 1024u);
    cfg.rollback_max_step = std::clamp(cfg.rollback_max_step, cfg.rollback_min_step, 2048u);
    cfg.rollback_max_events = std::min(cfg.rollback_max_events, 4u);
    cfg.rollback_temp_boost = std::clamp(cfg.rollback_temp_boost, 0.0f, 1.5f);
    cfg.rollback_boost_steps = std::min(cfg.rollback_boost_steps, 64u);
    cfg.rollback_repeat_trigger = std::min(cfg.rollback_repeat_trigger, 32u);
    return cfg;
}

}

MuseReasoningGuardConfig muse_reasoning_guard_config() noexcept {
    std::lock_guard<std::mutex> lock(g_guard_mu);
    if (!g_guard_initialized) {
        g_guard_cfg = load_default_config_from_env();
        g_guard_initialized = true;
    }
    return g_guard_cfg;
}

void set_muse_reasoning_guard_config(const MuseReasoningGuardConfig& cfg) noexcept {
    std::lock_guard<std::mutex> lock(g_guard_mu);
    g_guard_cfg = clamp_config(cfg);
    g_guard_initialized = true;
}

void reset_muse_reasoning_guard_config() noexcept {
    std::lock_guard<std::mutex> lock(g_guard_mu);
    g_guard_cfg = load_default_config_from_env();
    g_guard_initialized = true;
}

MuseReasoningGuardStats muse_reasoning_guard_stats() noexcept {
    MuseReasoningGuardStats s{};
    s.stop_hits = g_stat_stop_hits.load(std::memory_order_relaxed);
    s.stop_by_budget = g_stat_stop_budget.load(std::memory_order_relaxed);
    s.stop_by_repeat = g_stat_stop_repeat.load(std::memory_order_relaxed);
    s.stop_by_sidecar = g_stat_stop_sidecar.load(std::memory_order_relaxed);
    s.rollback_anchors = g_stat_rb_anchors.load(std::memory_order_relaxed);
    s.rollback_hits = g_stat_rb_hits.load(std::memory_order_relaxed);
    s.rollback_by_sidecar = g_stat_rb_sidecar.load(std::memory_order_relaxed);
    s.rollback_by_repeat = g_stat_rb_repeat.load(std::memory_order_relaxed);
    s.rollback_by_forced = g_stat_rb_forced.load(std::memory_order_relaxed);
    s.rollback_skipped_unsafe = g_stat_rb_skipped.load(std::memory_order_relaxed);
    return s;
}

void reset_muse_reasoning_guard_stats() noexcept {
    g_stat_stop_hits.store(0u, std::memory_order_relaxed);
    g_stat_stop_budget.store(0u, std::memory_order_relaxed);
    g_stat_stop_repeat.store(0u, std::memory_order_relaxed);
    g_stat_stop_sidecar.store(0u, std::memory_order_relaxed);
    g_stat_rb_anchors.store(0u, std::memory_order_relaxed);
    g_stat_rb_hits.store(0u, std::memory_order_relaxed);
    g_stat_rb_sidecar.store(0u, std::memory_order_relaxed);
    g_stat_rb_repeat.store(0u, std::memory_order_relaxed);
    g_stat_rb_forced.store(0u, std::memory_order_relaxed);
    g_stat_rb_skipped.store(0u, std::memory_order_relaxed);
}

void record_muse_stop_stat(MuseStopReason reason) noexcept {
    if (reason == MuseStopReason::None) return;
    g_stat_stop_hits.fetch_add(1u, std::memory_order_relaxed);
    if (reason == MuseStopReason::Budget) g_stat_stop_budget.fetch_add(1u, std::memory_order_relaxed);
    else if (reason == MuseStopReason::Repeat) g_stat_stop_repeat.fetch_add(1u, std::memory_order_relaxed);
    else if (reason == MuseStopReason::Sidecar) g_stat_stop_sidecar.fetch_add(1u, std::memory_order_relaxed);
}

void record_muse_rollback_anchor_stat() noexcept {
    g_stat_rb_anchors.fetch_add(1u, std::memory_order_relaxed);
}

void record_muse_rollback_stat(MuseRollbackReason reason) noexcept {
    if (reason == MuseRollbackReason::None) return;
    g_stat_rb_hits.fetch_add(1u, std::memory_order_relaxed);
    if (reason == MuseRollbackReason::Sidecar) g_stat_rb_sidecar.fetch_add(1u, std::memory_order_relaxed);
    else if (reason == MuseRollbackReason::Repeat) g_stat_rb_repeat.fetch_add(1u, std::memory_order_relaxed);
    else if (reason == MuseRollbackReason::Forced) g_stat_rb_forced.fetch_add(1u, std::memory_order_relaxed);
}

void record_muse_rollback_skipped_unsafe_stat() noexcept {
    g_stat_rb_skipped.fetch_add(1u, std::memory_order_relaxed);
}

void register_muse_sidecar_callbacks(MuseSidecarCallbacks callbacks) {
    std::lock_guard<std::mutex> lock(g_guard_mu);
    g_sidecar_cb = std::move(callbacks);
}

void clear_muse_sidecar_callbacks() {
    std::lock_guard<std::mutex> lock(g_guard_mu);
    g_sidecar_cb = MuseSidecarCallbacks{};
}

int invoke_muse_sidecar_decision(bool in_thinking) noexcept {
    std::function<int(bool)> fn;
    {
        std::lock_guard<std::mutex> lock(g_guard_mu);
        fn = g_sidecar_cb.evaluate_decision;
    }
    if (!fn) return kMuseSidecarActionContinue;
    return fn(in_thinking);
}

void invoke_muse_sidecar_capture_anchor() noexcept {
    std::function<void()> fn;
    {
        std::lock_guard<std::mutex> lock(g_guard_mu);
        fn = g_sidecar_cb.capture_anchor;
    }
    if (fn) fn();
}

void invoke_muse_sidecar_restore_anchor() noexcept {
    std::function<void()> fn;
    {
        std::lock_guard<std::mutex> lock(g_guard_mu);
        fn = g_sidecar_cb.restore_anchor;
    }
    if (fn) fn();
}

void invoke_muse_sidecar_reasoning_context(
    bool in_thinking, uint32_t generated_tokens, uint32_t max_new_tokens) noexcept {
    std::function<void(bool, uint32_t, uint32_t)> fn;
    {
        std::lock_guard<std::mutex> lock(g_guard_mu);
        fn = g_sidecar_cb.on_reasoning_context;
    }
    if (fn) fn(in_thinking, generated_tokens, max_new_tokens);
}

bool detect_muse_prompt_has_tools(const std::vector<int32_t>& input_tokens) noexcept {
    if (input_tokens.size() < 4u) return false;
    for (std::size_t i = 0u; i + 2u < input_tokens.size(); ++i) {
        if (input_tokens[i] == kMuseTokAtem &&
            input_tokens[i + 1u] == kMuseTokColonFunction &&
            input_tokens[i + 2u] == kMuseTokUnderscoreCalls) {
            return true;
        }
        if (input_tokens[i] == kMuseTokStart &&
            input_tokens[i + 1u] == kMuseTokAssistant) {
            if (i + 3u < input_tokens.size() &&
                input_tokens[i + 2u] == kMuseTokSpaceTo &&
                input_tokens[i + 3u] != kMuseTokEqSelf &&
                input_tokens[i + 3u] != kMuseTokEqUser) {
                return true;
            }
        }
    }
    return false;
}

void MuseReasoningGuardRequestState::reset_for_prompt(
    const std::vector<int32_t>& input_tokens,
    uint32_t max_new,
    bool prompt_has_tools,
    const MuseReasoningGuardConfig& config) noexcept {
    release_buffers();
    cfg = clamp_config(config);
    active = cfg.stop_to_answer_enabled || cfg.rollback_enabled;
    allow_tools = prompt_has_tools || detect_muse_prompt_has_tools(input_tokens);
    max_new_tokens = max_new;

    in_thinking = false;
    ever_thought = false;
    already_answered = false;
    bridged = false;
    think_steps = 0u;
    prev_tok2 = -1;
    prev_tok1 = -1;

    rep_ring.fill(-1);
    rep_count = 0u;
    repeat_streak = 0u;

    forced_queue.fill(-1);
    forced_head = 0u;
    forced_tail = 0u;
    arm_post_bridge_self_ban = false;

    ban_tokens.fill(-1);
    ban_count = 0u;
    ban_active_for_next_step = false;
    ban_armed_this_step = false;

    anchor_captured = false;
    anchor_kv_pos = 0u;
    anchor_generated_len = 0u;
    anchor_pending_decode_token = -1;
    anchor_think_steps = 0u;
    anchor_prev_tok2 = -1;
    anchor_prev_tok1 = -1;
    anchor_rep_ring.fill(-1);
    anchor_rep_count = 0u;
    anchor_repeat_streak = 0u;

    rollback_banned.fill(-1);
    rollback_banned_count = 0u;
    rollback_count = 0u;
    boost_steps_remaining = 0u;
    last_stop_reason = MuseStopReason::None;
    last_rollback_reason = MuseRollbackReason::None;

    if (!active || input_tokens.empty()) return;

    const std::size_t n = input_tokens.size();
    if (n >= 2u) {
        prev_tok2 = input_tokens[n - 2u];
        prev_tok1 = input_tokens[n - 1u];
    } else {
        prev_tok1 = input_tokens[0u];
    }

    if (n >= 3u &&
        input_tokens[n - 3u] == kMuseTokSpaceTo &&
        input_tokens[n - 2u] == kMuseTokEqSelf &&
        input_tokens[n - 1u] == kMuseTokMessage) {
        in_thinking = true;
        ever_thought = true;
    } else if (n >= 3u &&
               input_tokens[n - 3u] == kMuseTokSpaceTo &&
               input_tokens[n - 2u] == kMuseTokEqUser &&
               input_tokens[n - 1u] == kMuseTokMessage) {
        already_answered = true;
    } else if (n >= 4u &&
               input_tokens[n - 1u] == kMuseTokMessage) {
        std::size_t back = std::min<std::size_t>(n, 16u);
        for (std::size_t k = 2u; k <= back; ++k) {
            if (input_tokens[n - k] == kMuseTokSpaceTo) {
                if (k != 3u || input_tokens[n - 2u] != kMuseTokEqSelf) {
                    already_answered = true;
                }
                break;
            }
            if (input_tokens[n - k] == kMuseTokStart || input_tokens[n - k] == kMuseTokEom) {
                break;
            }
        }
    }
}

void MuseReasoningGuardRequestState::release_buffers() noexcept {
    std::vector<std::byte>().swap(anchor_swa_buf);
}

int32_t MuseReasoningGuardRequestState::pop_forced_token() noexcept {
    if (!has_forced_tokens()) return -1;
    const int32_t tok = forced_queue[forced_head++];
    if (forced_head >= forced_tail) {
        forced_head = 0u;
        forced_tail = 0u;
        if (arm_post_bridge_self_ban) {
            arm_post_bridge_self_ban = false;
            ban_tokens[0u] = kMuseTokEqSelf;
            ban_count = 1u;
            ban_active_for_next_step = true;
            ban_armed_this_step = true;
        }
    }
    return tok;
}

void MuseReasoningGuardRequestState::on_forced_token_published(int32_t token) noexcept {
    if (has_forced_tokens() && forced_queue[forced_head] == token) {
        (void)pop_forced_token();
    }
}

bool MuseReasoningGuardRequestState::should_hold_emitted(uint32_t generated_tokens) const noexcept {
    if (!rollback_enabled()) return false;
    if (cfg.rollback_max_events == 0u || rollback_count >= cfg.rollback_max_events) return false;
    if (already_answered || bridged) return false;
    if (ever_thought && !in_thinking) return false;
    if (generated_tokens >= cfg.rollback_max_step) return false;
    return true;
}

bool MuseReasoningGuardRequestState::should_capture_anchor(uint32_t generated_tokens) const noexcept {
    if (!rollback_enabled() || anchor_captured) return false;
    if (cfg.rollback_max_events == 0u) return false;
    if (!in_thinking || already_answered || bridged) return false;
    if (think_steps < cfg.rollback_anchor_step) return false;
    if (generated_tokens >= cfg.rollback_max_step) return false;
    return true;
}

MuseRollbackReason MuseReasoningGuardRequestState::evaluate_rollback_trigger(
    uint32_t generated_tokens,
    int sidecar_action) const noexcept {
    if (!rollback_enabled() || !anchor_captured) return MuseRollbackReason::None;
    if (!in_thinking || already_answered || bridged) return MuseRollbackReason::None;
    if (rollback_count >= cfg.rollback_max_events) return MuseRollbackReason::None;
    if (generated_tokens <= anchor_generated_len) return MuseRollbackReason::None;
    if (generated_tokens > cfg.rollback_max_step) return MuseRollbackReason::None;
    if (cfg.rollback_force_at_step > 0u && generated_tokens >= cfg.rollback_force_at_step) {
        return MuseRollbackReason::Forced;
    }
    if (think_steps < cfg.rollback_min_step) return MuseRollbackReason::None;
    if (sidecar_action == kMuseSidecarActionRewindFork) {
        return MuseRollbackReason::Sidecar;
    }
    if (cfg.rollback_repeat_trigger > 0u && repeat_streak >= cfg.rollback_repeat_trigger) {
        return MuseRollbackReason::Repeat;
    }
    return MuseRollbackReason::None;
}

void MuseReasoningGuardRequestState::record_anchor(
    uint32_t kv_pos,
    uint32_t generated_len,
    int32_t pending_decode_token) noexcept {
    anchor_captured = true;
    anchor_kv_pos = kv_pos;
    anchor_generated_len = generated_len;
    anchor_pending_decode_token = pending_decode_token;
    anchor_think_steps = think_steps;
    anchor_prev_tok2 = prev_tok2;
    anchor_prev_tok1 = prev_tok1;
    anchor_rep_ring = rep_ring;
    anchor_rep_count = rep_count;
    anchor_repeat_streak = repeat_streak;
}

void MuseReasoningGuardRequestState::apply_rollback_state(
    int32_t rejected_branch_token,
    MuseRollbackReason reason) noexcept {
    if (rejected_branch_token >= 0) {
        bool exists = false;
        for (uint32_t i = 0u; i < rollback_banned_count; ++i) {
            if (rollback_banned[i] == rejected_branch_token) {
                exists = true;
                break;
            }
        }
        if (!exists && rollback_banned_count < kMuseGuardMaxBanTokens) {
            rollback_banned[rollback_banned_count++] = rejected_branch_token;
        }
    }
    rollback_count += 1u;
    last_rollback_reason = reason;
    in_thinking = true;
    think_steps = anchor_think_steps;
    prev_tok2 = anchor_prev_tok2;
    prev_tok1 = anchor_prev_tok1;
    rep_ring = anchor_rep_ring;
    rep_count = anchor_rep_count;
    repeat_streak = anchor_repeat_streak;
    forced_head = 0u;
    forced_tail = 0u;
    arm_post_bridge_self_ban = false;

    ban_count = rollback_banned_count;
    for (uint32_t i = 0u; i < ban_count; ++i) {
        ban_tokens[i] = rollback_banned[i];
    }
    ban_active_for_next_step = (ban_count > 0u);
    boost_steps_remaining = cfg.rollback_boost_steps;
}

bool MuseReasoningGuardRequestState::trigger_stop_to_answer(MuseStopReason reason) noexcept {
    if (!stop_enabled() || bridged || already_answered || !in_thinking) return false;
    bridged = true;
    in_thinking = false;
    last_stop_reason = reason;
    forced_head = 0u;
    forced_tail = 0u;
    if (allow_tools && cfg.stop_preserve_tool_choice) {
        forced_queue[forced_tail++] = kMuseTokEom;
        forced_queue[forced_tail++] = kMuseTokStart;
        forced_queue[forced_tail++] = kMuseTokAssistant;
        forced_queue[forced_tail++] = kMuseTokSpaceTo;
        arm_post_bridge_self_ban = true;
    } else {
        forced_queue[forced_tail++] = kMuseTokEom;
        forced_queue[forced_tail++] = kMuseTokStart;
        forced_queue[forced_tail++] = kMuseTokAssistant;
        forced_queue[forced_tail++] = kMuseTokSpaceTo;
        forced_queue[forced_tail++] = kMuseTokEqUser;
        forced_queue[forced_tail++] = kMuseTokMessage;
        arm_post_bridge_self_ban = false;
    }
    record_muse_stop_stat(reason);
    return true;
}

void MuseReasoningGuardRequestState::ingest_token(
    int32_t token,
    uint32_t generated_tokens,
    int sidecar_action) noexcept {
    if (!active) return;

    if (ban_armed_this_step) {
        ban_armed_this_step = false;
    } else if (ban_active_for_next_step) {
        ban_active_for_next_step = false;
        ban_count = 0u;
    }
    if (boost_steps_remaining > 0u) {
        boost_steps_remaining -= 1u;
    }

    const int32_t p2 = prev_tok2;
    const int32_t p1 = prev_tok1;
    prev_tok2 = prev_tok1;
    prev_tok1 = token;

    if (in_thinking) {
        if (token == kMuseTokEom || token == kMuseTokEot) {
            in_thinking = false;
            return;
        }
        think_steps += 1u;

        bool rep_hit = false;
        if (rep_count >= kMuseGuardRepeatNgram * 2u) {
            const uint32_t max_off = std::min<uint32_t>(
                rep_count - kMuseGuardRepeatNgram,
                kMuseGuardRepeatWindow - kMuseGuardRepeatNgram);
            for (uint32_t off = kMuseGuardRepeatNgram; off <= max_off; ++off) {
                bool match = true;
                for (uint32_t j = 0u; j < kMuseGuardRepeatNgram; ++j) {
                    const int32_t cur = (j == 0u)
                        ? token
                        : rep_ring[(rep_count - j) & (kMuseGuardRepeatWindow - 1u)];
                    const int32_t prev =
                        rep_ring[(rep_count - off - j) & (kMuseGuardRepeatWindow - 1u)];
                    if (cur != prev) {
                        match = false;
                        break;
                    }
                }
                if (match) {
                    rep_hit = true;
                    break;
                }
            }
        }
        rep_ring[rep_count & (kMuseGuardRepeatWindow - 1u)] = token;
        rep_count += 1u;
        if (rep_hit) {
            repeat_streak = std::min<uint32_t>(32u, repeat_streak + 1u);
        } else if (repeat_streak > 0u) {
            repeat_streak -= 1u;
        }

        if (stop_enabled() && !bridged && !already_answered) {
            const uint32_t reserve = std::min<uint32_t>(
                cfg.stop_min_answer_reserve,
                std::max<uint32_t>(32u, max_new_tokens / 4u));
            const uint32_t cap_by_ratio =
                static_cast<uint32_t>(static_cast<float>(max_new_tokens) * cfg.stop_hard_budget_ratio);
            const uint32_t cap_by_reserve =
                (max_new_tokens > reserve + 8u) ? (max_new_tokens - reserve) : max_new_tokens;
            const uint32_t hard_cap = std::min(cap_by_ratio, cap_by_reserve);
            const uint32_t remaining =
                (max_new_tokens > generated_tokens) ? (max_new_tokens - generated_tokens) : 0u;
            if (max_new_tokens >= 64u && generated_tokens >= hard_cap && remaining >= 16u) {
                (void)trigger_stop_to_answer(MuseStopReason::Budget);
                return;
            }

            const uint32_t min_t = std::max<uint32_t>(
                cfg.stop_min_think_steps,
                static_cast<uint32_t>(static_cast<float>(max_new_tokens) * cfg.stop_min_t_ratio));
            if (think_steps >= min_t && remaining >= 16u) {
                if (sidecar_action == kMuseSidecarActionForceStop) {
                    (void)trigger_stop_to_answer(MuseStopReason::Sidecar);
                    return;
                }
                if (cfg.stop_repeat_trigger > 0u && repeat_streak >= cfg.stop_repeat_trigger) {
                    (void)trigger_stop_to_answer(MuseStopReason::Repeat);
                    return;
                }
            }
        }
        return;
    }

    if (p2 == kMuseTokSpaceTo && p1 == kMuseTokEqSelf && token == kMuseTokMessage) {
        if (!bridged) {
            in_thinking = true;
            ever_thought = true;
            think_steps = 0u;
            rep_count = 0u;
            repeat_streak = 0u;
        }
        return;
    }
    if (p2 == kMuseTokSpaceTo && p1 == kMuseTokEqUser && token == kMuseTokMessage) {
        already_answered = true;
    }
}

scheduling::SamplingConfig MuseReasoningGuardRequestState::apply_boost_sampling(
    const scheduling::SamplingConfig& base) const noexcept {
    if (!active || boost_steps_remaining == 0u || cfg.rollback_temp_boost <= 0.0f) {
        return base;
    }
    scheduling::SamplingConfig out = base;
    out.temperature = std::max(base.temperature + cfg.rollback_temp_boost, cfg.rollback_temp_boost);
    if (out.top_p >= 1.0f) out.top_p = 0.95f;
    if (out.top_k == 0u) out.top_k = 64u;
    out.seed = base.seed ^ (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(rollback_count + 1u));
    return out;
}

}
