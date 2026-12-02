#pragma once

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>

namespace shelf::runtime {

enum class LoopGateMode : std::uint8_t {
    Off = 0,
    Think = 1,
    Always = 2,
};

struct LoopPassSlotPair {
    std::uint32_t pass_idx = 0;
    std::uint32_t rem_idx = 0;
};

inline bool parse_loop_gate_mode(const std::string& text, LoopGateMode& out) noexcept {
    if (text == "think") {
        out = LoopGateMode::Think;
        return true;
    }
    if (text == "always") {
        out = LoopGateMode::Always;
        return true;
    }
    if (text == "off") {
        out = LoopGateMode::Off;
        return true;
    }
    return false;
}

inline const char* loop_gate_mode_name(LoopGateMode mode) noexcept {
    switch (mode) {
        case LoopGateMode::Off: return "off";
        case LoopGateMode::Think: return "think";
        case LoopGateMode::Always: return "always";
    }
    return "unknown";
}

inline std::uint32_t clamp_loop_slot(
    std::int32_t idx,
    std::uint32_t tensor_slots,
    std::uint32_t t_max) noexcept {
    if (tensor_slots == 0u || idx <= 0) return 0u;
    const std::uint32_t trained_cap = t_max > 2u ? (t_max - 2u) : 0u;
    const std::uint32_t max_slot = std::min(trained_cap, tensor_slots - 1u);
    const std::uint32_t uidx = static_cast<std::uint32_t>(idx);
    return std::min(uidx, max_slot);
}

inline LoopPassSlotPair resolve_loop_pass_slots(
    std::uint32_t pass_e,
    std::uint32_t loop_depth,
    std::uint32_t pass_slots,
    std::uint32_t rem_slots,
    std::uint32_t t_max) noexcept {
    const std::int32_t rem_raw =
        static_cast<std::int32_t>(loop_depth) - 2 - static_cast<std::int32_t>(pass_e);
    return LoopPassSlotPair{
        clamp_loop_slot(static_cast<std::int32_t>(pass_e), pass_slots, t_max),
        clamp_loop_slot(rem_raw, rem_slots, t_max),
    };
}

inline float resolve_effective_loop_cd_alpha(
    std::uint32_t loop_depth,
    LoopGateMode gate,
    float requested_alpha) noexcept {
    if (loop_depth < 2u || gate == LoopGateMode::Off) return 0.0f;
    if (requested_alpha < 0.0f) return loop_depth >= 3u ? 0.15f : 0.0f;
    return requested_alpha;
}

inline std::uint32_t step_loop_think_state(
    std::uint32_t state,
    std::int32_t token_id,
    std::int32_t think_start_id,
    std::int32_t think_end_id) noexcept {
    if (token_id == think_start_id) return 1u;
    if (token_id == think_end_id) return 0u;
    return state;
}

inline std::uint32_t scan_loop_think_state(
    std::span<const std::int32_t> tokens,
    std::uint32_t init_state,
    std::int32_t think_start_id,
    std::int32_t think_end_id) noexcept {
    std::uint32_t s = init_state != 0u ? 1u : 0u;
    for (std::int32_t tok : tokens) {
        s = step_loop_think_state(s, tok, think_start_id, think_end_id);
    }
    return s;
}

}
