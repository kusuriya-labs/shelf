#pragma once

#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_abi.h>

#include <cfloat>
#include <cmath>
#include <cstdint>

namespace shelf::runtime::gpu_mcu::sampling {

SHELF_IN_WGP_INLINE bool presence_config_valid(const InWgpPresenceConfig& cfg) noexcept {
    if (!in_wgp_is_finite_f32(cfg.presence_penalty) ||
        !in_wgp_is_finite_f32(cfg.frequency_penalty) ||
        !in_wgp_is_finite_f32(cfg.repetition_penalty)) {
        return false;
    }
    const float ap = cfg.presence_penalty < 0.0f ? -cfg.presence_penalty : cfg.presence_penalty;
    const float af = cfg.frequency_penalty < 0.0f ? -cfg.frequency_penalty : cfg.frequency_penalty;
    if (ap > 2.0f || af > 2.0f) {
        return false;
    }
    if (cfg.repetition_penalty <= 0.0f || cfg.repetition_penalty > 10.0f) {
        return false;
    }
    return true;
}

SHELF_IN_WGP_INLINE float clamp_finite_logit(float v) noexcept {
    if (in_wgp_is_finite_f32(v)) return v;
    return v < 0.0f ? -FLT_MAX : FLT_MAX;
}

SHELF_IN_WGP_INLINE float apply_finite_penalty(float logit, float penalty) noexcept {
    if (in_wgp_is_neg_inf_f32(logit)) return -INFINITY;
    if (!in_wgp_is_finite_f32(logit)) return -INFINITY;
    if (!in_wgp_is_finite_f32(penalty) || penalty == 0.0f) return logit;
    return clamp_finite_logit(logit - penalty);
}

SHELF_IN_WGP_INLINE float apply_repetition_penalty_finite(
    float logit, float repetition_penalty) noexcept {
    if (in_wgp_is_neg_inf_f32(logit)) return -INFINITY;
    if (!in_wgp_is_finite_f32(logit)) return -INFINITY;
    if (!in_wgp_is_finite_f32(repetition_penalty) ||
        repetition_penalty == 1.0f || repetition_penalty <= 0.0f) {
        return logit;
    }
    const float out = logit < 0.0f ? (logit * repetition_penalty) : (logit / repetition_penalty);
    return clamp_finite_logit(out);
}

SHELF_IN_WGP_INLINE bool presence_bitset_test(
    const uint32_t* bitset,
    uint32_t bitset_words,
    int32_t token_id) noexcept {
    if (bitset == nullptr || token_id < 0) return false;
    const uint32_t utid = static_cast<uint32_t>(token_id);
    const uint32_t word = utid >> 5u;
    if (word >= bitset_words) return false;
    return (bitset[word] & (1u << (utid & 31u))) != 0u;
}

SHELF_IN_WGP_INLINE void presence_bitset_set(
    uint32_t* bitset,
    uint32_t bitset_words,
    uint32_t vocab_size,
    int32_t token_id) noexcept {
    if (bitset == nullptr || token_id < 0) return;
    const uint32_t utid = static_cast<uint32_t>(token_id);
    if (vocab_size != 0u && utid >= vocab_size) return;
    const uint32_t word = utid >> 5u;
    if (word >= bitset_words) return;
    bitset[word] |= (1u << (utid & 31u));
}

SHELF_IN_WGP_INLINE void lookup_token_history_stats(
    int32_t token_id,
    const int32_t* history_ring,
    uint32_t ring_len,
    uint64_t total_steps,
    const uint32_t* presence_bitset,
    uint32_t presence_bitset_words,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    uint32_t penalty_last_n,
    bool need_count,
    bool& out_present,
    uint32_t& out_count) noexcept {
    out_present = false;
    out_count = 0u;
    if (token_id < 0) return;

    if (!need_count && penalty_last_n == 0u && presence_bitset != nullptr) {
        if (presence_bitset_test(presence_bitset, presence_bitset_words, token_id)) {
            out_present = true;
            out_count = 1u;
            return;
        }
        for (uint32_t s = 0u; s < spec_count; ++s) {
            if (spec_tokens[s] == token_id) {
                out_present = true;
                out_count = 1u;
                return;
            }
        }
        return;
    }

    const uint32_t ring_valid =
        (history_ring != nullptr && ring_len > 0u)
            ? (total_steps < static_cast<uint64_t>(ring_len)
                   ? static_cast<uint32_t>(total_steps)
                   : ring_len)
            : 0u;
    const uint32_t eff_total = ring_valid + spec_count;
    const uint32_t window =
        (penalty_last_n == 0u || penalty_last_n >= eff_total)
            ? eff_total
            : penalty_last_n;
    const uint32_t start_off = eff_total - window;

    uint32_t cnt = 0u;
    if (start_off < ring_valid && history_ring != nullptr && ring_len > 0u) {
        const uint64_t ring_begin_step = total_steps - static_cast<uint64_t>(ring_valid);
        const uint32_t base_slot =
            ((ring_len & (ring_len - 1u)) == 0u)
                ? (static_cast<uint32_t>(ring_begin_step) & (ring_len - 1u))
                : static_cast<uint32_t>(ring_begin_step % static_cast<uint64_t>(ring_len));
        for (uint32_t pos = start_off; pos < ring_valid; ++pos) {
            uint32_t idx = base_slot + pos;
            if (idx >= ring_len) idx -= ring_len;
            if (history_ring[idx] == token_id) {
                ++cnt;
                if (!need_count) {
                    out_present = true;
                    out_count = 1u;
                    return;
                }
            }
        }
    }
    const uint32_t spec_start = start_off > ring_valid ? (start_off - ring_valid) : 0u;
    for (uint32_t s = spec_start; s < spec_count; ++s) {
        if (spec_tokens[s] == token_id) {
            ++cnt;
            if (!need_count) {
                out_present = true;
                out_count = 1u;
                return;
            }
        }
    }
    out_present = (cnt > 0u);
    out_count = cnt;
}

SHELF_IN_WGP_INLINE float apply_presence_freq_rep_penalties(
    float logit,
    const InWgpPresenceConfig& cfg,
    bool present,
    uint32_t count) noexcept {
    if (in_wgp_is_neg_inf_f32(logit)) return -INFINITY;
    if (!in_wgp_is_finite_f32(logit)) return -INFINITY;
    if (!present) return logit;
    float out = logit;
    if (cfg.repetition_penalty != 1.0f) {
        out = apply_repetition_penalty_finite(out, cfg.repetition_penalty);
    }
    if (cfg.presence_penalty != 0.0f) {
        out = apply_finite_penalty(out, cfg.presence_penalty);
    }
    if (cfg.frequency_penalty != 0.0f && count > 0u) {
        const float freq_pen = clamp_finite_logit(
            cfg.frequency_penalty * static_cast<float>(count));
        out = apply_finite_penalty(out, freq_pen);
    }
    return out;
}

}
