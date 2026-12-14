#pragma once

#include <shelf/runtime/gpu_mcu/sampling/in_wgp_dry.h>
#include <shelf/runtime/gpu_mcu/sampling/in_wgp_json_dfa.h>
#include <shelf/runtime/gpu_mcu/sampling/in_wgp_presence_penalty.h>
#include <shelf/runtime/gpu_mcu/sampling/in_wgp_sampling_abi.h>

#include <climits>
#include <cmath>
#include <cstdint>

namespace shelf::runtime::gpu_mcu::sampling {

SHELF_IN_WGP_INLINE void in_wgp_history_ring_push(
    int32_t* ring,
    uint32_t ring_len,
    uint64_t& total_steps,
    int32_t token_id) noexcept {
    if (ring == nullptr || ring_len == 0u) return;
    const uint32_t idx = static_cast<uint32_t>(total_steps % static_cast<uint64_t>(ring_len));
    ring[idx] = token_id;
    ++total_steps;
}

SHELF_IN_WGP_INLINE bool in_wgp_state_can_execute(
    const InWgpSamplingState& s,
    InWgpSamplingFallbackReason& out_reason) noexcept {
    out_reason = InWgpSamplingFallbackReason::None;
    if (s.unsupported_constraints != 0u || s.in_wgp_execution_allowed == 0u ||
        s.host_fallback_enabled == 0u) {
        out_reason = InWgpSamplingFallbackReason::UnsupportedConstraints;
        return false;
    }
    const bool include_dfa = (s.dfa.enabled != 0u);
    if (!s.layout.fits(include_dfa)) {
        out_reason = InWgpSamplingFallbackReason::LdsBudgetExceeded;
        return false;
    }
    if (!presence_config_valid(s.presence)) {
        out_reason = InWgpSamplingFallbackReason::InvalidPenaltyConfig;
        return false;
    }
    if (!dry_config_valid(s.dry, s.layout.history_ring_len) ||
        (s.dry.enabled != 0u && s.layout.penalty_table_entries == 0u)) {
        out_reason = InWgpSamplingFallbackReason::DryConfigOverflow;
        return false;
    }
    if (s.dry.enabled != 0u && s.dry.multiplier > 0.0f &&
        (s.history_ring == nullptr || s.history_ring_len == 0u ||
         s.history_ring_len != s.layout.history_ring_len)) {
        out_reason = InWgpSamplingFallbackReason::DryConfigOverflow;
        return false;
    }
    if (s.history_total_steps > 0u &&
        (s.presence.frequency_penalty != 0.0f || s.presence.repetition_penalty != 1.0f ||
         s.presence.presence_penalty != 0.0f)) {
        const bool full_bits = s.presence_bitset != nullptr &&
            s.presence_bitset_words >= (s.vocab_size + 31u) / 32u;
        const bool needs_ring = s.presence.frequency_penalty != 0.0f ||
            s.presence.penalty_last_n != 0u || !full_bits;
        if ((s.presence_bitset != nullptr && !full_bits) ||
            (needs_ring && (s.history_ring == nullptr || s.history_ring_len == 0u ||
             s.history_ring_len != s.layout.history_ring_len ||
             (s.history_total_steps > s.history_ring_len &&
              (s.presence.penalty_last_n == 0u || s.presence.penalty_last_n > s.history_ring_len))))) {
            out_reason = InWgpSamplingFallbackReason::InvalidPenaltyConfig;
            return false;
        }
    }
    if (s.dfa.enabled != 0u) {
        if (s.dfa.actual_table_bytes > s.dfa.max_table_bytes) {
            out_reason = InWgpSamplingFallbackReason::DfaTableOverflow;
            return false;
        }
        if (s.dfa.num_states == 0u || s.dfa.num_token_classes == 0u ||
            s.dfa.transitions == nullptr || s.dfa.token_to_class == nullptr ||
            s.dfa.vocab_size != s.vocab_size || s.dfa.start_state >= s.dfa.num_states ||
            s.dfa.transition_count != static_cast<uint64_t>(s.dfa.num_states) * s.dfa.num_token_classes ||
            s.dfa.transition_count > s.dfa.actual_table_bytes / 4u ||
            s.layout.dfa_table_bytes != s.dfa.actual_table_bytes) {
            out_reason = InWgpSamplingFallbackReason::DfaStateOutOfBounds;
            return false;
        }
        if (s.dfa_current_state >= s.dfa.num_states) {
            out_reason = InWgpSamplingFallbackReason::DfaStateOutOfBounds;
            return false;
        }
    }
    return true;
}

SHELF_IN_WGP_INLINE float in_wgp_score_candidate(
    int32_t token_id,
    float raw_logit,
    const InWgpSamplingState& s,
    uint32_t dfa_state,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    const InWgpDryEntry* dry_entries,
    uint32_t dry_count,
    uint32_t& out_next_dfa_state,
    bool& out_presence_hit,
    bool& out_dry_hit) noexcept {
    out_next_dfa_state = dfa_state;
    out_presence_hit = false;
    out_dry_hit = false;
    if (token_id < 0 || !in_wgp_is_finite_f32(raw_logit)) {
        return -INFINITY;
    }
    if (s.dfa.enabled != 0u) {
        const uint32_t nxt = dfa_token_next_state(s.dfa, dfa_state, token_id);
        if (!dfa_can_finish(s, nxt, spec_count)) {
            return -INFINITY;
        }
        out_next_dfa_state = nxt;
    }
    float score = raw_logit;
    const bool has_presence =
        s.presence.presence_penalty != 0.0f ||
        s.presence.frequency_penalty != 0.0f ||
        s.presence.repetition_penalty != 1.0f;
    if (has_presence) {
        const bool need_count = (s.presence.frequency_penalty != 0.0f);
        bool present = false;
        uint32_t count = 0u;
        lookup_token_history_stats(
            token_id, s.history_ring, s.history_ring_len, s.history_total_steps,
            s.presence_bitset, s.presence_bitset_words,
            spec_tokens, spec_count, s.presence.penalty_last_n,
            need_count, present, count);
        if (present) {
            out_presence_hit = true;
            score = apply_presence_freq_rep_penalties(score, s.presence, present, count);
        }
    }
    if (s.dry.enabled != 0u && s.dry.multiplier > 0.0f && dry_count > 0u) {
        const float dry_pen = dry_lookup_penalty(token_id, dry_entries, dry_count, s.dry);
        if (dry_pen > 0.0f) {
            out_dry_hit = true;
            score = apply_finite_penalty(score, dry_pen);
        }
    }
    return score;
}

#if !defined(SHELF_GPU_MCU_HSACO)

inline InWgpSamplingStepResult in_wgp_sample_candidates_cpu(
    const InWgpSamplingState& s,
    uint32_t dfa_state,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    const float* cand_logits,
    const int32_t* cand_ids,
    uint32_t cand_count) noexcept {
    InWgpSamplingStepResult res{};
    res.next_dfa_state = dfa_state;

    InWgpSamplingFallbackReason reason = InWgpSamplingFallbackReason::None;
    if (!in_wgp_state_can_execute(s, reason)) {
        res.fallback_to_host = 1u;
        res.fallback_reason = static_cast<uint32_t>(reason);
        return res;
    }
    if (s.dfa.enabled != 0u && dfa_state >= s.dfa.num_states) {
        res.fallback_to_host = 1u;
        res.fallback_reason = static_cast<uint32_t>(InWgpSamplingFallbackReason::DfaStateOutOfBounds);
        return res;
    }

    if (cand_logits == nullptr || cand_ids != nullptr || cand_count != s.vocab_size ||
        cand_count == 0u || (spec_count != 0u && spec_tokens == nullptr)) {
        res.fallback_to_host = 1u;
        res.fallback_reason = static_cast<uint32_t>(InWgpSamplingFallbackReason::IncompleteVocabulary);
        return res;
    }
    InWgpDryEntry dry_entries[kInWgpLdsDryTableCap]{};
    uint32_t dry_count = 0u;
    if (s.dry.enabled != 0u && s.dry.multiplier > 0.0f) {
        if (s.dry.allowed_length < 2u) {
            res.fallback_to_host = 1u;
            res.fallback_reason = static_cast<uint32_t>(InWgpSamplingFallbackReason::DryConfigOverflow);
            return res;
        }
        if (!dry_build_penalty_table_host(
                s.history_ring, s.history_ring_len, s.history_total_steps,
                spec_tokens, spec_count, s.dry, dry_entries, kInWgpLdsDryTableCap, dry_count)) {
            res.fallback_to_host = 1u;
            res.fallback_reason = static_cast<uint32_t>(InWgpSamplingFallbackReason::DryTableOverflow);
            return res;
        }
    }

    float best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    uint32_t best_nxt = dfa_state;
    bool best_pres = false;
    bool best_dry = false;
    bool found_any = false;

    for (uint32_t i = 0u; i < cand_count; ++i) {
        const int32_t tid = static_cast<int32_t>(i);
        const float raw = cand_logits[i];
        uint32_t nxt = dfa_state;
        bool phit = false;
        bool dhit = false;
        const float sc = in_wgp_score_candidate(
            tid, raw, s, dfa_state, spec_tokens, spec_count,
            dry_entries, dry_count, nxt, phit, dhit);
        if (!in_wgp_is_finite_f32(sc)) continue;
        if (!found_any || sc > best_v || (sc == best_v && tid < best_id)) {
            found_any = true;
            best_v = sc;
            best_id = tid;
            best_nxt = nxt;
            best_pres = phit;
            best_dry = dhit;
        }
    }

    if (!found_any || best_id == INT32_MAX) {
        res.fallback_to_host = 1u;
        res.fallback_reason = static_cast<uint32_t>(
            s.dfa.enabled != 0u ? InWgpSamplingFallbackReason::DfaDeadEnd
                                : InWgpSamplingFallbackReason::NoFiniteCandidate);
        return res;
    }

    res.token_id = best_id;
    res.best_logit = best_v;
    res.next_dfa_state = best_nxt;
    res.fallback_to_host = 0u;
    res.fallback_reason = 0u;
    res.presence_applied = best_pres ? 1u : 0u;
    res.dry_applied = best_dry ? 1u : 0u;
    return res;
}

#endif

#if defined(__HIPCC__)

inline constexpr uint32_t kInWgpDryHashCap = 512u;
inline constexpr uint32_t kInWgpDryHashMask = kInWgpDryHashCap - 1u;
inline constexpr uint32_t kInWgpDryHashMaxProbes = 32u;

__device__ __forceinline__ uint32_t in_wgp_dry_hash(int32_t tok) noexcept {
    return (static_cast<uint32_t>(tok) * 2654435761u) & kInWgpDryHashMask;
}

__device__ __forceinline__ float in_wgp_dry_hash_lookup_penalty(
    int32_t token_id,
    const int32_t* s_ht_tok,
    const uint32_t* s_ht_len,
    uint32_t has_dry,
    const InWgpDryConfig& cfg) noexcept {
    if (has_dry == 0u || token_id < 0) return 0.0f;
    uint32_t h = in_wgp_dry_hash(token_id);
    for (uint32_t p = 0u; p < kInWgpDryHashMaxProbes; ++p) {
        const uint32_t idx = (h + p) & kInWgpDryHashMask;
        const int32_t k = s_ht_tok[idx];
        if (k == -1) return 0.0f;
        if (k == token_id) {
            return dry_penalty_from_match_len(s_ht_len[idx], cfg);
        }
    }
    return 0.0f;
}

__device__ __forceinline__ bool in_wgp_build_dry_hash_wgp(
    const InWgpSamplingState& s,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    int32_t* s_ht_tok,
    uint32_t* s_ht_len,
    uint32_t* s_has_dry,
    uint32_t* s_overflow) noexcept {
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        *s_has_dry = 0u;
        *s_overflow = 0u;
    }
    if (s.dry.enabled == 0u || s.dry.multiplier <= 0.0f) {
        __syncthreads();
        return true;
    }
    if (!dry_config_valid(s.dry, s.layout.history_ring_len) ||
        s.dry.allowed_length < 2u || s.dry.max_match_len < s.dry.allowed_length ||
        s.history_ring == nullptr || s.history_ring_len == 0u) {
        __syncthreads();
        return false;
    }

    for (uint32_t i = tid; i < kInWgpDryHashCap; i += 256u) {
        s_ht_tok[i] = -1;
        s_ht_len[i] = 0u;
    }
    __syncthreads();

    const uint32_t ring_valid =
        s.history_total_steps < static_cast<uint64_t>(s.history_ring_len)
            ? static_cast<uint32_t>(s.history_total_steps)
            : s.history_ring_len;
    const uint32_t base_slot =
        dry_ring_base_slot(s.history_ring_len, s.history_total_steps, ring_valid);
    const uint32_t eff_len = ring_valid + spec_count;
    if (eff_len < 2u) return true;

    const uint32_t window =
        (s.dry.penalty_last_n == 0u || s.dry.penalty_last_n >= eff_len)
            ? eff_len
            : s.dry.penalty_last_n;
    if (window < 2u) return true;

    const uint32_t win_start = eff_len - window;
    const int32_t last_tok = dry_effective_history_at_fast(
        s.history_ring, s.history_ring_len, base_slot,
        spec_tokens, spec_count, ring_valid, eff_len - 1u);
    if (dry_is_sequence_breaker(last_tok, s.dry)) return true;

    const uint32_t max_len = s.dry.max_match_len;
    const uint32_t limit = eff_len - 1u;
    for (uint32_t pos = win_start + tid; pos < limit; pos += 256u) {
        const int32_t cur = dry_effective_history_at_fast(
            s.history_ring, s.history_ring_len, base_slot,
            spec_tokens, spec_count, ring_valid, pos);
        if (cur != last_tok) continue;
        const int32_t nxt = dry_effective_history_at_fast(
            s.history_ring, s.history_ring_len, base_slot,
            spec_tokens, spec_count, ring_valid, pos + 1u);
        if (nxt < 0 || dry_is_sequence_breaker(nxt, s.dry)) continue;
        uint32_t len = 2u;
        while (len < max_len && pos >= (len - 1u) &&
               (pos - (len - 1u)) >= win_start &&
               eff_len >= len) {
            const int32_t prev_hist = dry_effective_history_at_fast(
                s.history_ring, s.history_ring_len, base_slot,
                spec_tokens, spec_count, ring_valid, pos - (len - 1u));
            const int32_t prev_tail = dry_effective_history_at_fast(
                s.history_ring, s.history_ring_len, base_slot,
                spec_tokens, spec_count, ring_valid, eff_len - len);
            if (prev_hist != prev_tail || dry_is_sequence_breaker(prev_tail, s.dry)) {
                break;
            }
            ++len;
        }
        if (len < s.dry.allowed_length) continue;

        uint32_t h = in_wgp_dry_hash(nxt);
        bool inserted = false;
        for (uint32_t p = 0u; p < kInWgpDryHashMaxProbes; ++p) {
            const uint32_t idx = (h + p) & kInWgpDryHashMask;
            const int32_t prev = atomicCAS(&s_ht_tok[idx], -1, nxt);
            if (prev == -1 || prev == nxt) {
                atomicMax(&s_ht_len[idx], len);
                atomicExch(s_has_dry, 1u);
                inserted = true;
                break;
            }
        }
        if (!inserted) {
            atomicExch(s_overflow, 1u);
        }
    }
    __syncthreads();
    return (*s_overflow == 0u);
}

__device__ __forceinline__ void in_wgp_sample_block_candidates_wgp(
    const InWgpSamplingState* s,
    uint32_t row,
    uint32_t dfa_state,
    const int32_t* spec_tokens,
    uint32_t spec_count,
    uint32_t unique_count,
    InWgpSamplingStepResult* out_res) noexcept {
    __shared__ int32_t s_ht_tok[kInWgpDryHashCap];
    __shared__ uint32_t s_ht_len[kInWgpDryHashCap];
    __shared__ uint32_t s_has_dry;
    __shared__ uint32_t s_dry_overflow;
    __shared__ float s_wave_val[8];
    __shared__ int32_t s_wave_id[8];
    __shared__ uint32_t s_wave_nxt[8];
    __shared__ uint32_t s_wave_flags[8];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 5u;
    const uint32_t lane = tid & 31u;

    InWgpSamplingFallbackReason reason = InWgpSamplingFallbackReason::None;
    if (s == nullptr || !in_wgp_state_can_execute(*s, reason)) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason = static_cast<uint32_t>(
                s == nullptr ? InWgpSamplingFallbackReason::UnsupportedConstraints : reason);
        }
        __syncthreads();
        return;
    }
    if (s->dfa.enabled != 0u && dfa_state >= s->dfa.num_states) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason =
                static_cast<uint32_t>(InWgpSamplingFallbackReason::DfaStateOutOfBounds);
        }
        __syncthreads();
        return;
    }

    if (s->cand_logits == nullptr || s->vocab_size == 0u || row >= s->max_rows ||
        s->max_unique != unique_count || static_cast<uint64_t>(unique_count) * 128u != s->vocab_size ||
        (spec_count != 0u && spec_tokens == nullptr)) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason =
                static_cast<uint32_t>(InWgpSamplingFallbackReason::IncompleteVocabulary);
        }
        __syncthreads();
        return;
    }
    const bool dry_ok = in_wgp_build_dry_hash_wgp(
        *s, spec_tokens, spec_count, s_ht_tok, s_ht_len, &s_has_dry, &s_dry_overflow);
    if (!dry_ok) {
        if (tid == 0u && out_res != nullptr) {
            *out_res = InWgpSamplingStepResult{};
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason = static_cast<uint32_t>(
                s_dry_overflow != 0u ? InWgpSamplingFallbackReason::DryTableOverflow
                                     : InWgpSamplingFallbackReason::DryConfigOverflow);
        }
        __syncthreads();
        return;
    }

    const uint32_t has_dry = s_has_dry;
    const bool has_presence =
        s->presence.presence_penalty != 0.0f ||
        s->presence.frequency_penalty != 0.0f ||
        s->presence.repetition_penalty != 1.0f;
    const bool need_count = (s->presence.frequency_penalty != 0.0f);

    float bv = -INFINITY;
    int32_t bi = INT32_MAX;
    uint32_t bnxt = dfa_state;
    uint32_t bflags = 0u;
    bool has_cand = false;

    auto eval_candidate = [&](int32_t tok, float raw) {
        if (tok < 0 || !in_wgp_is_finite_f32(raw)) return;
        uint32_t nxt = dfa_state;
        if (s->dfa.enabled != 0u) {
            nxt = dfa_token_next_state(s->dfa, dfa_state, tok);
            if (!dfa_can_finish(*s, nxt, spec_count)) return;
        }
        float sc = raw;
        uint32_t flags = 0u;
        if (has_presence) {
            bool present = false;
            uint32_t count = 0u;
            lookup_token_history_stats(
                tok, s->history_ring, s->history_ring_len, s->history_total_steps,
                s->presence_bitset, s->presence_bitset_words,
                spec_tokens, spec_count, s->presence.penalty_last_n,
                need_count, present, count);
            if (present) {
                flags |= 1u;
                sc = apply_presence_freq_rep_penalties(sc, s->presence, present, count);
            }
        }
        if (has_dry != 0u) {
            const float dpen =
                in_wgp_dry_hash_lookup_penalty(tok, s_ht_tok, s_ht_len, has_dry, s->dry);
            if (dpen > 0.0f) {
                flags |= 2u;
                sc = apply_finite_penalty(sc, dpen);
            }
        }
        if (in_wgp_is_finite_f32(sc)) {
            if (!has_cand || sc > bv || (sc == bv && tok < bi)) {
                has_cand = true;
                bv = sc;
                bi = tok;
                bnxt = nxt;
                bflags = flags;
            }
        }
    };

    const uint32_t base = s->trace_rows != 0u ? s->steps_executed : 0u;
    const float* row_base = s->cand_logits + static_cast<size_t>(base + row) * s->vocab_size;
    for (uint32_t tok = tid; tok < s->vocab_size; tok += 256u) {
        eval_candidate(static_cast<int32_t>(tok), row_base[tok]);
    }

    if (!has_cand) {
        bv = -INFINITY;
        bi = INT32_MAX;
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor(bv, o, 32);
        const int32_t oi = __shfl_xor(bi, o, 32);
        const uint32_t onxt = __shfl_xor(bnxt, o, 32);
        const uint32_t oflags = __shfl_xor(bflags, o, 32);
        const bool o_valid = (oi != INT32_MAX) && in_wgp_is_finite_f32(ov);
        const bool b_valid = (bi != INT32_MAX) && in_wgp_is_finite_f32(bv);
        if (o_valid && (!b_valid || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
            bnxt = onxt;
            bflags = oflags;
        }
    }
    if (lane == 0u) {
        s_wave_val[wave] = bv;
        s_wave_id[wave] = bi;
        s_wave_nxt[wave] = bnxt;
        s_wave_flags[wave] = bflags;
    }
    __syncthreads();

    if (tid == 0u && out_res != nullptr) {
        float fv = -INFINITY;
        int32_t fi = INT32_MAX;
        uint32_t fnxt = dfa_state;
        uint32_t fflags = 0u;
        bool found = false;
        for (uint32_t w = 0u; w < 8u; ++w) {
            const float wv = s_wave_val[w];
            const int32_t wi = s_wave_id[w];
            if (wi == INT32_MAX || !in_wgp_is_finite_f32(wv)) continue;
            if (!found || wv > fv || (wv == fv && wi < fi)) {
                found = true;
                fv = wv;
                fi = wi;
                fnxt = s_wave_nxt[w];
                fflags = s_wave_flags[w];
            }
        }
        *out_res = InWgpSamplingStepResult{};
        if (!found || fi == INT32_MAX) {
            out_res->next_dfa_state = dfa_state;
            out_res->fallback_to_host = 1u;
            out_res->fallback_reason = static_cast<uint32_t>(
                s->dfa.enabled != 0u ? InWgpSamplingFallbackReason::DfaDeadEnd
                                     : InWgpSamplingFallbackReason::NoFiniteCandidate);
        } else {
            out_res->token_id = fi;
            out_res->best_logit = fv;
            out_res->next_dfa_state = fnxt;
            out_res->fallback_to_host = 0u;
            out_res->fallback_reason = 0u;
            out_res->presence_applied = (fflags & 1u) != 0u ? 1u : 0u;
            out_res->dry_applied = (fflags & 2u) != 0u ? 1u : 0u;
        }
    }
    __syncthreads();
}

#endif

}
