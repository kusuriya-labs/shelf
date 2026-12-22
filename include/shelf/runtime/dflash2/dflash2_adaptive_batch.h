#pragma once

#include <shelf/runtime/continuous_batcher.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <list>
#include <span>
#include <vector>

namespace shelf::runtime {

inline constexpr uint32_t dflash2_policy_max_sessions() { return 32u; }

inline bool dflash2_can_capture_boundary(const DFlash2SpecDecoder& decoder) {
    if (decoder.gdn_ranks.empty()) return false;
    bool has_gdn = false;
    for (const auto& rank : decoder.gdn_ranks) {
        if (rank.spec_pools.qsa || rank.spec_pools.ple) return false;
        if (rank.pool != nullptr && rank.pool->num_gdn_states() > 0u) has_gdn = true;
    }
    if (has_gdn && (decoder.tp_hook || decoder.gdn_ranks.size() != 1u)) return false;
    return true;
}

inline bool dflash2_prefill_auto_ar(const std::list<RuntimeRequest>& requests,
                                    uint32_t verify_row_budget) {
    if (verify_row_budget == 0u) return false;
    uint32_t count = 1u;
    for (const auto& r : requests) {
        if (r.state != RequestState::Active || r.finish_reason != FinishReason::None ||
            r.generated_tokens >= r.max_new_tokens || r.waiting_for_token_bitmask ||
            r.structured_dflash || !r.dflash || !r.dflash->ready) continue;
        ++count;
        if (spec_auto_ar_fallback_triggered(count, verify_row_budget, SpecEngineKind::DFlash2))
            return true;
    }
    return false;
}

inline bool dflash2_batch_auto_ar_active(const std::list<RuntimeRequest>& requests,
                                         uint32_t verify_row_budget) {
    if (verify_row_budget == 0u) return false;
    uint32_t count = 0u;
    for (const auto& r : requests) {
        if (r.state != RequestState::Active || r.finish_reason != FinishReason::None ||
            r.generated_tokens >= r.max_new_tokens || r.waiting_for_token_bitmask ||
            r.structured_dflash) continue;
        ++count;
        if (spec_auto_ar_fallback_triggered(count, verify_row_budget, SpecEngineKind::DFlash2))
            return true;
    }
    return false;
}

inline bool dflash2_auto_ar_hysteresis_update(uint32_t active_sessions,
                                              uint32_t verify_row_budget,
                                              bool& active,
                                              uint32_t& low_rounds) noexcept {
    if (verify_row_budget == 0u || active_sessions == 0u) {
        active = false;
        low_rounds = 0u;
        return false;
    }
    if (spec_auto_ar_fallback_triggered(active_sessions, verify_row_budget, SpecEngineKind::DFlash2)) {
        active = true;
        low_rounds = 0u;
        return true;
    }
    if (!active) {
        low_rounds = 0u;
        return false;
    }
    if (active_sessions <= 1u) {
        ++low_rounds;
        if (low_rounds >= 16u) {
            active = false;
            low_rounds = 0u;
            return false;
        }
    } else {
        low_rounds = 0u;
    }
    return true;
}

inline uint32_t select_dflash2_adaptive(std::span<RuntimeRequest*> active,
                                       const DFlash2BatcherBinding& binding,
                                       const ContinuousBatcherConfig& config,
                                       uint64_t& round,
                                       uint32_t verify_row_budget = 0u,
                                       bool auto_ar_fallback = false,
                                       bool force_auto_ar_override = false) {
    ++round;
    std::vector<RuntimeRequest*> candidates;
    uint32_t ordinary = 0u;
    for (RuntimeRequest* request : active) {
        if (request->state != RequestState::Active ||
            request->finish_reason != FinishReason::None ||
            request->generated_tokens >= request->max_new_tokens ||
            request->waiting_for_token_bitmask) continue;
        if (request->dflash == nullptr || !request->dflash->ready) {
            if (request->pending_decode_token >= 0) ++ordinary;
            continue;
        }
        candidates.push_back(request);
    }
    const uint32_t batch_size = ordinary + static_cast<uint32_t>(candidates.size());
    if (force_auto_ar_override) {
        for (RuntimeRequest* request : candidates) {
            request->dflash->adaptive_rows = 0u;
            if (binding.stats != nullptr) {
                auto& counts = binding.stats->adaptive_k_counts;
                if (counts.size() < static_cast<std::size_t>(binding.num_drafts) + 1u)
                    counts.resize(static_cast<std::size_t>(binding.num_drafts) + 1u);
                ++counts[0u];
            }
        }
        if (binding.stats != nullptr && !candidates.empty()) ++binding.stats->adaptive_rounds;
        return batch_size;
    }
    const bool force_auto_ar = auto_ar_fallback &&
        spec_auto_ar_fallback_triggered(batch_size, verify_row_budget, SpecEngineKind::DFlash2);
    std::stable_sort(candidates.begin(), candidates.end(),
                     [](const RuntimeRequest* a, const RuntimeRequest* b) {
                         const bool sampled_a = a->dflash->budget_state.spec_rounds != 0u ||
                             a->dflash->adaptive.rounds != 0u;
                         const bool sampled_b = b->dflash->budget_state.spec_rounds != 0u ||
                             b->dflash->adaptive.rounds != 0u;
                         if (sampled_a != sampled_b) return sampled_a;
                         const double ema_a = a->dflash->budget_state.spec_rounds != 0u
                             ? a->dflash->budget_state.acc_ema : a->dflash->adaptive.acc_ema;
                         const double ema_b = b->dflash->budget_state.spec_rounds != 0u
                             ? b->dflash->budget_state.acc_ema : b->dflash->adaptive.acc_ema;
                         if (ema_a != ema_b) return ema_a > ema_b;
                         return a->id < b->id;
                     });
    const uint32_t cap = verify_row_budget == 0u ? dflash2_policy_max_sessions()
        : std::min(dflash2_policy_max_sessions(), verify_row_budget);
    std::vector<RuntimeRequest*> admitted_reqs;
    std::vector<uint32_t> admitted_rooms;
    std::vector<SpecBudgetSession> budget_sessions;
    admitted_reqs.reserve(candidates.size());
    admitted_rooms.reserve(candidates.size());
    budget_sessions.reserve(candidates.size());
    uint32_t overflow_ordinary = 0u;
    for (RuntimeRequest* request : candidates) {
        DFlash2RequestSession& session = *request->dflash;
        if (binding.num_drafts == 0u || admitted_reqs.size() >= cap ||
            ordinary + admitted_reqs.size() >= cap) {
            session.adaptive_rows = 0u;
            ++overflow_ordinary;
            continue;
        }
        const uint32_t k = force_auto_ar ? 0u : session.adaptive.apply_batch_limit(batch_size, 0u);
        const uint32_t remaining = request->max_new_tokens - request->generated_tokens;
        const uint32_t position = request->sequence.position;
        const uint32_t room = request->sequence.max_seq_len > position
                                  ? request->sequence.max_seq_len - position : 0u;
        uint32_t limit = remaining <= 1u || room < 2u ? 0u
            : std::min(k, std::min(remaining - 1u, room - 1u));
        const uint32_t allowance = thinking_allowance(*request);
        if (allowance != kDFlash2NoThinkingAllowance) limit = std::min(limit, allowance);
        if (request->prefix_capture != 0u && config.page_tokens != 0u && limit > 0u &&
            (!session.decoder || !dflash2_can_capture_boundary(*session.decoder))) {
            limit = std::min(limit, config.page_tokens - position % config.page_tokens - 1u);
        }
        SpecBudgetSession bs{};
        bs.desired_k = limit;
        bs.min_useful_k = limit >= 2u ? 2u : limit;
        bs.has_acc_sample = session.budget_state.spec_rounds > 0u || session.adaptive.rounds > 0u;
        bs.acc_ema = session.budget_state.spec_rounds > 0u
            ? session.budget_state.acc_ema : session.adaptive.acc_ema;
        bs.was_active = session.budget_state.was_active;
        bs.active_streak = session.budget_state.active_streak;
        bs.idle_streak = session.budget_state.idle_streak;
        bs.eligible = limit > 0u && room != 0u;
        bs.order_key = request->id;
        admitted_reqs.push_back(request);
        admitted_rooms.push_back(room);
        budget_sessions.push_back(bs);
    }
    std::vector<uint32_t> allocated(admitted_reqs.size(), 0u);
    if (!admitted_reqs.empty() && !force_auto_ar) {
        SpecBudgetConfig bcfg{};
        bcfg.verify_row_budget = verify_row_budget;
        bcfg.reserved_rows = ordinary + overflow_ordinary;
        bcfg.policy = binding.budget_policy;
        bcfg.engine = SpecEngineKind::DFlash2;
        bcfg.auto_ar_fallback = auto_ar_fallback;
        (void)allocate_spec_draft_budget(budget_sessions, bcfg, allocated);
    }
    for (std::size_t i = 0u; i < admitted_reqs.size(); ++i) {
        DFlash2RequestSession& session = *admitted_reqs[i]->dflash;
        session.adaptive_rows = admitted_rooms[i] != 0u ? allocated[i] + 1u : 0u;
        if (binding.stats != nullptr) {
            auto& counts = binding.stats->adaptive_k_counts;
            if (counts.size() < static_cast<std::size_t>(binding.num_drafts) + 1u)
                counts.resize(static_cast<std::size_t>(binding.num_drafts) + 1u);
            ++counts[session.adaptive_rows ? session.adaptive_rows - 1u : 0u];
        }
    }
    if (binding.stats != nullptr && !candidates.empty()) ++binding.stats->adaptive_rounds;
    return batch_size;
}

}
