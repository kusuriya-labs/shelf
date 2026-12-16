#include <shelf/runtime/presence_penalty.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace shelf::runtime {

namespace {

constexpr uint64_t kPresenceHashSeed = 0xcbf29ce484222325ull;
constexpr uint64_t kPresenceHashPrime = 0x100000001b3ull;

uint64_t presence_hash_step(uint64_t h, int32_t token) noexcept {
    h ^= static_cast<uint32_t>(token);
    return h * kPresenceHashPrime;
}

uint64_t presence_hash_prefix(const int32_t* tokens, uint32_t count) noexcept {
    uint64_t h = kPresenceHashSeed;
    for (uint32_t i = 0u; i < count; ++i) {
        h = presence_hash_step(h, tokens[i]);
    }
    return h;
}

}  // namespace

bool batch_has_presence_penalty(
    std::span<const ::shelf::scheduling::ScheduledRequest> requests) noexcept {
    for (const auto& req : requests) {
        if (req.compute_logits && req.sample && req.sampling.presence_penalty != 0.0f) {
            return true;
        }
    }
    return false;
}

Status plan_presence_sync(
    std::span<const ::shelf::scheduling::ScheduledRequest> requests,
    uint32_t vocab_size,
    uint32_t max_slots,
    std::span<const PresenceSlotSyncState> current_states,
    PresenceSyncPlan& out_plan) {
    out_plan.clear_slots.clear();
    out_plan.updates.clear();
    out_plan.transitions.clear();

    if (vocab_size == 0u) {
        return Status::invalid_argument("presence penalty requires non-zero vocab_size",
                                        __FILE__, __LINE__);
    }
    if (max_slots == 0u || current_states.size() < max_slots) {
        return Status::invalid_argument("presence penalty slot state table too small",
                                        __FILE__, __LINE__);
    }

    for (const auto& req : requests) {
        if (!req.compute_logits || !req.sample || req.sampling.presence_penalty == 0.0f) {
            continue;
        }
        if (!std::isfinite(req.sampling.presence_penalty) ||
            req.sampling.presence_penalty < ::shelf::scheduling::kMinPresencePenalty ||
            req.sampling.presence_penalty > ::shelf::scheduling::kMaxPresencePenalty) {
            return Status::invalid_argument("presence_penalty out of range", __FILE__, __LINE__);
        }
        if (!request_handle_valid(req.handle) || req.handle.slot >= max_slots) {
            return Status::invalid_argument("presence penalty requires valid sequence slot handle",
                                            __FILE__, __LINE__);
        }
        if (req.presence_token_count > 0u && req.presence_tokens == nullptr) {
            return Status::invalid_argument("presence_tokens is null with non-zero count",
                                            __FILE__, __LINE__);
        }

        const uint32_t slot = req.handle.slot;
        PresenceSlotSyncState st = current_states[slot];
        bool needs_clear =
            st.generation != req.handle.generation ||
            req.presence_token_count < st.synced_count;
        if (!needs_clear && st.synced_count > 0u) {
            const uint64_t cur_prefix_hash =
                presence_hash_prefix(req.presence_tokens, st.synced_count);
            if (cur_prefix_hash != st.prefix_hash) {
                needs_clear = true;
            }
        }
        if (needs_clear) {
            out_plan.clear_slots.push_back(slot);
            st.generation = req.handle.generation;
            st.synced_count = 0u;
            st.prefix_hash = kPresenceHashSeed;
        } else if (st.synced_count == 0u) {
            st.prefix_hash = kPresenceHashSeed;
        }

        uint64_t next_hash = st.prefix_hash;
        for (uint32_t k = st.synced_count; k < req.presence_token_count; ++k) {
            const int32_t tid = req.presence_tokens[k];
            next_hash = presence_hash_step(next_hash, tid);
            if (tid >= 0 && static_cast<uint32_t>(tid) < vocab_size) {
                out_plan.updates.push_back(PresenceTokenUpdate{slot, static_cast<uint32_t>(tid)});
            }
        }
        if (needs_clear ||
            current_states[slot].generation != st.generation ||
            current_states[slot].synced_count != req.presence_token_count ||
            current_states[slot].prefix_hash != next_hash) {
            st.synced_count = req.presence_token_count;
            st.prefix_hash = next_hash;
            out_plan.transitions.push_back({slot, st});
        }
    }
    return Status::make_ok();
}

void commit_presence_sync_states(
    const PresenceSyncPlan& plan,
    std::vector<PresenceSlotSyncState>& states) noexcept {
    for (const auto& t : plan.transitions) {
        if (t.slot < states.size()) {
            states[t.slot] = t.next;
        }
    }
}

void invalidate_presence_sync_states(
    const PresenceSyncPlan& plan,
    std::vector<PresenceSlotSyncState>& states) noexcept {
    for (const auto& t : plan.transitions) {
        if (t.slot < states.size()) {
            states[t.slot] = PresenceSlotSyncState{};
        }
    }
}

void apply_presence_sync_host(
    const PresenceSyncPlan& plan,
    uint32_t vocab_words,
    uint32_t vocab_size,
    std::vector<uint32_t>& bitsets) {
    if (vocab_words == 0u || vocab_size == 0u) return;
    for (const uint32_t slot : plan.clear_slots) {
        const std::size_t base = static_cast<std::size_t>(slot) * vocab_words;
        if (base + vocab_words <= bitsets.size()) {
            std::memset(bitsets.data() + base, 0,
                        static_cast<std::size_t>(vocab_words) * sizeof(uint32_t));
        }
    }
    for (const auto& u : plan.updates) {
        if (u.token_id >= vocab_size) continue;
        const std::size_t word_index =
            static_cast<std::size_t>(u.slot) * vocab_words + (u.token_id >> 5);
        if (word_index < bitsets.size()) {
            bitsets[word_index] |= (1u << (u.token_id & 31u));
        }
    }
}

void apply_presence_penalty_host(
    float* logits,
    const PresenceRow* sampling,
    const int32_t* token_ids,
    const uint32_t* output_rows,
    const int32_t* tree_row_parent,
    uint32_t outputs,
    uint32_t vocab_size,
    uint32_t row_stride) {
    if (outputs == 0u || logits == nullptr || sampling == nullptr || vocab_size == 0u ||
        row_stride < vocab_size) {
        return;
    }
    const uint32_t vocab_words = presence_bitset_words(vocab_size);
    for (uint32_t row = 0u; row < outputs; ++row) {
        const PresenceRow& sp = sampling[row];
        if (sp.presence_penalty == 0.0f || sp.presence_bitset == nullptr) {
            continue;
        }
        const float penalty = sp.presence_penalty;
        float* row_logits = logits + static_cast<std::size_t>(row) * row_stride;
        for (uint32_t word_idx = 0u; word_idx < vocab_words; ++word_idx) {
            uint32_t word = sp.presence_bitset[word_idx];
            const uint32_t base_tok = word_idx << 5;
            while (word != 0u) {
                const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(word));
                word &= (word - 1u);
                const uint32_t tok = base_tok | bit;
                if (tok < vocab_size) {
                    row_logits[tok] -= penalty;
                }
            }
        }
        if (sp.presence_spec_step > 0u && token_ids != nullptr) {
            if (tree_row_parent != nullptr && output_rows != nullptr) {
                int32_t cur = static_cast<int32_t>(output_rows[row]);
                for (uint32_t depth = 0u; depth < sp.presence_spec_step && cur >= 0; ++depth) {
                    const int32_t parent = tree_row_parent[cur];
                    if (parent < 0) break;
                    const int32_t tid = token_ids[cur];
                    if (tid >= 0 && static_cast<uint32_t>(tid) < vocab_size) {
                        const uint32_t utid = static_cast<uint32_t>(tid);
                        if ((sp.presence_bitset[utid >> 5] & (1u << (utid & 31u))) == 0u) {
                            bool dup = false;
                            int32_t anc = parent;
                            for (uint32_t ad = 0u; ad < sp.presence_spec_step && anc >= 0; ++ad) {
                                const int32_t ap = tree_row_parent[anc];
                                if (ap < 0) break;
                                if (token_ids[anc] == tid) {
                                    dup = true;
                                    break;
                                }
                                anc = ap;
                            }
                            if (!dup) {
                                row_logits[utid] -= penalty;
                            }
                        }
                    }
                    cur = parent;
                }
            } else {
                const uint32_t base = sp.presence_row_begin;
                const uint32_t step = static_cast<uint32_t>(sp.presence_spec_step);
                for (uint32_t s = 1u; s <= step; ++s) {
                    const int32_t tid = token_ids[base + s];
                    if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) continue;
                    const uint32_t utid = static_cast<uint32_t>(tid);
                    if ((sp.presence_bitset[utid >> 5] & (1u << (utid & 31u))) != 0u) continue;
                    bool dup = false;
                    for (uint32_t prev = 1u; prev < s; ++prev) {
                        if (token_ids[base + prev] == tid) {
                            dup = true;
                            break;
                        }
                    }
                    if (!dup) {
                        row_logits[utid] -= penalty;
                    }
                }
            }
        }
        const uint32_t transient_n =
            std::min(sp.transient_token_count, kMaxTransientPresenceTokens);
        for (uint32_t t = 0u; t < transient_n; ++t) {
            const int32_t tid = sp.transient_tokens[t];
            if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size) continue;
            const uint32_t utid = static_cast<uint32_t>(tid);
            if ((sp.presence_bitset[utid >> 5] & (1u << (utid & 31u))) != 0u) continue;
            bool dup = false;
            for (uint32_t prev = 0u; prev < t; ++prev) {
                if (sp.transient_tokens[prev] == tid) {
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                row_logits[utid] -= penalty;
            }
        }
    }
}

}
