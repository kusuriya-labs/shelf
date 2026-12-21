#pragma once

#include <shelf/components/gpu_mcu/sampling/in_wgp_presence_penalty.h>
#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_abi.h>

#include <cstdint>

namespace shelf::runtime::gpu_mcu::sampling {

struct alignas(8) InWgpDryEntry {
    int32_t token_id = -1;
    uint32_t match_len = 0u;
};

SHELF_IN_WGP_INLINE bool dry_config_valid(
    const InWgpDryConfig& cfg,
    uint32_t history_ring_len) noexcept {
    if (cfg.enabled == 0u) return true;
    if (history_ring_len == 0u) return false;
    if (!in_wgp_is_finite_f32(cfg.multiplier) || cfg.multiplier < 0.0f) return false;
    if (!in_wgp_is_finite_f32(cfg.base) || cfg.base < 1.0f) return false;
    if (cfg.max_match_len > history_ring_len || cfg.allowed_length < 2u ||
        cfg.allowed_length > cfg.max_match_len || cfg.penalty_last_n > history_ring_len) return false;
    if (cfg.penalty_cap_milli >= kInWgpDryPenaltyCapMilliLimit) return false;
    if (cfg.breaker_count > kInWgpMaxSequenceBreakers) return false;
    return true;
}

SHELF_IN_WGP_INLINE bool dry_is_sequence_breaker(
    int32_t token_id,
    const InWgpDryConfig& cfg) noexcept {
    const uint32_t n =
        cfg.breaker_count < kInWgpMaxSequenceBreakers ? cfg.breaker_count : kInWgpMaxSequenceBreakers;
    for (uint32_t i = 0u; i < n; ++i) {
        if (cfg.breakers[i] == token_id) return true;
    }
    return false;
}

SHELF_IN_WGP_INLINE uint32_t dry_ring_base_slot(
    uint32_t ring_len,
    uint64_t total_steps,
    uint32_t ring_valid) noexcept {
    if (ring_len == 0u) return 0u;
    const uint64_t ring_begin_step = total_steps - static_cast<uint64_t>(ring_valid);
    if ((ring_len & (ring_len - 1u)) == 0u) {
        return static_cast<uint32_t>(ring_begin_step) & (ring_len - 1u);
    }
    return static_cast<uint32_t>(ring_begin_step % static_cast<uint64_t>(ring_len));
}

SHELF_IN_WGP_INLINE int32_t dry_effective_history_at_fast(
    const int32_t* history_ring,
    uint32_t ring_len,
    uint32_t base_slot,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    uint32_t ring_valid,
    uint32_t eff_idx) noexcept {
    if (eff_idx < ring_valid) {
        uint32_t slot = base_slot + eff_idx;
        if (slot >= ring_len) slot -= ring_len;
        return history_ring[slot];
    }
    const uint32_t spec_idx = eff_idx - ring_valid;
    if (spec_tokens != nullptr && spec_idx < spec_count) {
        return spec_tokens[spec_idx];
    }
    return -1;
}

SHELF_IN_WGP_INLINE int32_t dry_effective_history_at(
    const int32_t* history_ring,
    uint32_t ring_len,
    uint64_t total_steps,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    uint64_t ring_valid,
    uint64_t eff_idx) noexcept {
    const uint32_t rv = static_cast<uint32_t>(ring_valid);
    const uint32_t base_slot = dry_ring_base_slot(ring_len, total_steps, rv);
    return dry_effective_history_at_fast(
        history_ring, ring_len, base_slot, spec_tokens, spec_count, rv,
        static_cast<uint32_t>(eff_idx));
}

SHELF_IN_WGP_INLINE float dry_penalty_from_match_len(
    uint32_t match_len,
    const InWgpDryConfig& cfg) noexcept {
    if (cfg.enabled == 0u || cfg.multiplier <= 0.0f || match_len < cfg.allowed_length) {
        return 0.0f;
    }
    const float cap = static_cast<float>(cfg.penalty_cap_milli) * 0.001f;
    if (cap <= 0.0f) return 0.0f;
    const uint32_t exp_steps = match_len - cfg.allowed_length;
    float pen = cfg.multiplier;
    if (!in_wgp_is_finite_f32(pen) || pen >= cap) return cap;
    for (uint32_t i = 0u; i < exp_steps; ++i) {
        pen *= cfg.base;
        if (!in_wgp_is_finite_f32(pen) || pen >= cap) {
            return cap;
        }
    }
    return pen > cap ? cap : pen;
}

SHELF_IN_WGP_INLINE uint32_t dry_compute_match_len_for_token(
    int32_t candidate_token,
    const int32_t* history_ring,
    uint32_t ring_len,
    uint64_t total_steps,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    const InWgpDryConfig& cfg) noexcept {
    if (cfg.enabled == 0u || cfg.multiplier <= 0.0f || candidate_token < 0) return 0u;
    if (cfg.allowed_length == 0u || cfg.max_match_len == 0u) return 0u;
    if (dry_is_sequence_breaker(candidate_token, cfg)) return 0u;
    if (history_ring == nullptr || ring_len == 0u) return 0u;

    const uint64_t ring_valid =
        total_steps < static_cast<uint64_t>(ring_len)
            ? total_steps
            : static_cast<uint64_t>(ring_len);
    const uint64_t eff_len = ring_valid + static_cast<uint64_t>(spec_count);
    if (eff_len == 0ull) return 0u;

    const uint64_t window =
        (cfg.penalty_last_n == 0u || static_cast<uint64_t>(cfg.penalty_last_n) >= eff_len)
            ? eff_len
            : static_cast<uint64_t>(cfg.penalty_last_n);
    const uint64_t win_start = eff_len - window;
    const uint32_t max_len = cfg.max_match_len;

    if (cfg.allowed_length == 1u) {
        uint32_t best = 0u;
        for (uint64_t p = win_start; p < eff_len; ++p) {
            if (dry_effective_history_at(history_ring, ring_len, total_steps,
                                         spec_tokens, spec_count, ring_valid, p) != candidate_token) {
                continue;
            }
            uint32_t len = 1u;
            while (len < max_len && p >= static_cast<uint64_t>(len) &&
                   (p - static_cast<uint64_t>(len)) >= win_start &&
                   eff_len >= static_cast<uint64_t>(len)) {
                const int32_t prev_hist = dry_effective_history_at(
                    history_ring, ring_len, total_steps, spec_tokens, spec_count,
                    ring_valid, p - static_cast<uint64_t>(len));
                const int32_t prev_tail = dry_effective_history_at(
                    history_ring, ring_len, total_steps, spec_tokens, spec_count,
                    ring_valid, eff_len - static_cast<uint64_t>(len));
                if (prev_hist != prev_tail || dry_is_sequence_breaker(prev_tail, cfg)) {
                    break;
                }
                ++len;
            }
            if (len > best) best = len;
        }
        return best;
    }

    if (window < 2ull) return 0u;
    const int32_t last_tok = dry_effective_history_at(
        history_ring, ring_len, total_steps, spec_tokens, spec_count, ring_valid, eff_len - 1ull);
    if (dry_is_sequence_breaker(last_tok, cfg)) return 0u;

    uint32_t best = 0u;
    for (uint64_t pos = win_start; pos + 1ull < eff_len; ++pos) {
        const int32_t cur = dry_effective_history_at(
            history_ring, ring_len, total_steps, spec_tokens, spec_count, ring_valid, pos);
        if (cur != last_tok) continue;
        const int32_t nxt = dry_effective_history_at(
            history_ring, ring_len, total_steps, spec_tokens, spec_count, ring_valid, pos + 1ull);
        if (nxt != candidate_token) continue;
        uint32_t len = 2u;
        while (len < max_len && pos >= static_cast<uint64_t>(len - 1u) &&
               (pos - static_cast<uint64_t>(len - 1u)) >= win_start &&
               eff_len >= static_cast<uint64_t>(len)) {
            const int32_t prev_hist = dry_effective_history_at(
                history_ring, ring_len, total_steps, spec_tokens, spec_count,
                ring_valid, pos - static_cast<uint64_t>(len - 1u));
            const int32_t prev_tail = dry_effective_history_at(
                history_ring, ring_len, total_steps, spec_tokens, spec_count,
                ring_valid, eff_len - static_cast<uint64_t>(len));
            if (prev_hist != prev_tail || dry_is_sequence_breaker(prev_tail, cfg)) {
                break;
            }
            ++len;
        }
        if (len > best) best = len;
    }
    return best;
}

SHELF_IN_WGP_INLINE bool dry_build_penalty_table_host(
    const int32_t* history_ring,
    uint32_t ring_len,
    uint64_t total_steps,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    const InWgpDryConfig& cfg,
    InWgpDryEntry* out_entries,
    uint32_t max_entries,
    uint32_t& out_count) noexcept {
    out_count = 0u;
    if (cfg.enabled == 0u || cfg.multiplier <= 0.0f) return true;
    if (!dry_config_valid(cfg, ring_len)) return false;
    if (cfg.allowed_length < 2u || cfg.max_match_len < cfg.allowed_length) return false;
    if (history_ring == nullptr || ring_len == 0u) return false;

    const uint64_t ring_valid =
        total_steps < static_cast<uint64_t>(ring_len)
            ? total_steps
            : static_cast<uint64_t>(ring_len);
    const uint64_t eff_len = ring_valid + static_cast<uint64_t>(spec_count);
    if (eff_len < 2ull) return true;

    const uint64_t window =
        (cfg.penalty_last_n == 0u || static_cast<uint64_t>(cfg.penalty_last_n) >= eff_len)
            ? eff_len
            : static_cast<uint64_t>(cfg.penalty_last_n);
    if (window < 2ull) return true;

    const uint64_t win_start = eff_len - window;
    const int32_t last_tok = dry_effective_history_at(
        history_ring, ring_len, total_steps, spec_tokens, spec_count, ring_valid, eff_len - 1ull);
    if (dry_is_sequence_breaker(last_tok, cfg)) return true;

    const uint32_t max_len = cfg.max_match_len;
    for (uint64_t pos = win_start; pos + 1ull < eff_len; ++pos) {
        const int32_t cur = dry_effective_history_at(
            history_ring, ring_len, total_steps, spec_tokens, spec_count, ring_valid, pos);
        if (cur != last_tok) continue;
        const int32_t nxt = dry_effective_history_at(
            history_ring, ring_len, total_steps, spec_tokens, spec_count, ring_valid, pos + 1ull);
        if (nxt < 0 || dry_is_sequence_breaker(nxt, cfg)) continue;
        uint32_t len = 2u;
        while (len < max_len && pos >= static_cast<uint64_t>(len - 1u) &&
               (pos - static_cast<uint64_t>(len - 1u)) >= win_start &&
               eff_len >= static_cast<uint64_t>(len)) {
            const int32_t prev_hist = dry_effective_history_at(
                history_ring, ring_len, total_steps, spec_tokens, spec_count,
                ring_valid, pos - static_cast<uint64_t>(len - 1u));
            const int32_t prev_tail = dry_effective_history_at(
                history_ring, ring_len, total_steps, spec_tokens, spec_count,
                ring_valid, eff_len - static_cast<uint64_t>(len));
            if (prev_hist != prev_tail || dry_is_sequence_breaker(prev_tail, cfg)) {
                break;
            }
            ++len;
        }
        if (len < cfg.allowed_length) continue;

        bool merged = false;
        for (uint32_t i = 0u; i < out_count; ++i) {
            if (out_entries[i].token_id == nxt) {
                if (len > out_entries[i].match_len) out_entries[i].match_len = len;
                merged = true;
                break;
            }
        }
        if (!merged) {
            if (out_count >= max_entries) return false;
            out_entries[out_count].token_id = nxt;
            out_entries[out_count].match_len = len;
            ++out_count;
        }
    }
    return true;
}

SHELF_IN_WGP_INLINE float dry_lookup_penalty(
    int32_t token_id,
    const InWgpDryEntry* entries,
    uint32_t count,
    const InWgpDryConfig& cfg) noexcept {
    if (count == 0u || entries == nullptr) return 0.0f;
    for (uint32_t i = 0u; i < count; ++i) {
        if (entries[i].token_id == token_id) {
            return dry_penalty_from_match_len(entries[i].match_len, cfg);
        }
    }
    return 0.0f;
}

}
