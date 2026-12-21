#include <shelf/components/sampling/logit_processor.h>

#include <cmath>
#include <limits>

namespace shelf::runtime {

namespace {

std::size_t bitset_word_count(std::size_t vocab_size) noexcept {
    return (vocab_size + 31u) / 32u;
}

Status apply_unique_token_penalty(
    std::span<float> logits,
    float penalty,
    std::span<const int32_t> first,
    std::span<const int32_t> second,
    std::vector<uint32_t>& scratch_seen_words) {
    const std::size_t words = bitset_word_count(logits.size());
    scratch_seen_words.assign(words, 0u);
    for (const auto ids : {first, second}) {
        for (const int32_t id : ids) {
            if (id < 0 || static_cast<std::size_t>(id) >= logits.size()) {
                return Status::invalid_argument("logit processor: invalid history token",
                                                __FILE__, __LINE__);
            }
            const std::size_t idx = static_cast<std::size_t>(id);
            const uint32_t bit = 1u << (idx & 31u);
            uint32_t& word = scratch_seen_words[idx >> 5];
            if ((word & bit) == 0u) {
                logits[idx] -= penalty;
                word |= bit;
            }
        }
    }
    return Status::make_ok();
}

}

Status validate_grammar_bitmask(std::span<const uint32_t> mask, std::size_t vocab_size) {
    if (mask.empty()) {
        return Status::make_ok();
    }
    if (mask.size() != bitset_word_count(vocab_size)) {
        return Status::invalid_argument("logit processor: invalid grammar bitmask width",
                                        __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status apply_grammar_bitmask_host(std::span<float> logits, std::span<const uint32_t> mask) {
    if (mask.empty()) {
        return Status::make_ok();
    }
    Status st = validate_grammar_bitmask(mask, logits.size());
    if (!st.ok()) {
        return st;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < logits.size(); ++i) {
        if ((mask[i >> 5] & (1u << (i & 31u))) == 0u) {
            logits[i] = neg_inf;
        }
    }
    return Status::make_ok();
}

Status apply_presence_penalty_tokens_host(
    std::span<float> logits,
    float penalty,
    std::span<const int32_t> history,
    std::span<const int32_t> draft_prefix,
    std::vector<uint32_t>& scratch_seen_words) {
    if (penalty == 0.0f) {
        return Status::make_ok();
    }
    if (!std::isfinite(penalty) ||
        penalty < scheduling::kMinPresencePenalty ||
        penalty > scheduling::kMaxPresencePenalty) {
        return Status::invalid_argument("logit processor: invalid presence penalty",
                                        __FILE__, __LINE__);
    }
    return apply_unique_token_penalty(logits, penalty, history, draft_prefix, scratch_seen_words);
}

Status apply_logit_bias_host(
    std::span<float> logits,
    std::span<const LogitBiasEntry> biases) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (const auto& entry : biases) {
        if (entry.token_id >= logits.size()) {
            return Status::invalid_argument("logit processor: logit bias token out of range",
                                            __FILE__, __LINE__);
        }
        if (std::isnan(entry.bias) || entry.bias == std::numeric_limits<float>::infinity()) {
            return Status::invalid_argument("logit processor: invalid logit bias value",
                                            __FILE__, __LINE__);
        }
        if (entry.bias == neg_inf || entry.bias <= kLogitBiasHardBanThreshold) {
            logits[entry.token_id] = neg_inf;
        } else {
            logits[entry.token_id] += entry.bias;
        }
    }
    return Status::make_ok();
}

Status apply_repetition_guard_host(
    std::span<float> logits,
    const RepetitionGuardView& guard,
    std::vector<uint32_t>& scratch_seen_words) {
    if (guard.penalty == 0.0f || guard.penalized_tokens.empty()) {
        return Status::make_ok();
    }
    if (!std::isfinite(guard.penalty) || guard.penalty < 0.0f) {
        return Status::invalid_argument("logit processor: invalid repetition guard penalty",
                                        __FILE__, __LINE__);
    }
    return apply_unique_token_penalty(
        logits, guard.penalty, guard.penalized_tokens, {}, scratch_seen_words);
}

Status apply_ja_langmix_guard_host(
    std::span<float> logits,
    const JaLangMixRowView& guard) {
    if ((guard.active_flags & kLangMixGuardActiveBit) == 0u ||
        guard.config == nullptr || !guard.config->enabled ||
        guard.config->token_classes.empty()) {
        return Status::make_ok();
    }
    const auto& cfg = *guard.config;
    if (cfg.token_classes.size() < logits.size()) {
        return Status::invalid_argument("logit processor: ja_langmix token_classes too small",
                                        __FILE__, __LINE__);
    }
    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    constexpr float kFloor = -3.0e38f;
    float top1_val = kNegInf;
    bool has_top1 = false;
    float best_ja_val = kNegInf;
    float best_hanzi_val = kNegInf;
    float best_other_val = kNegInf;
    for (std::size_t v = 0; v < logits.size(); ++v) {
        const float val = logits[v];
        if (!std::isfinite(val)) {
            continue;
        }
        if (!has_top1 || val > top1_val) {
            top1_val = val;
            has_top1 = true;
        }
        const uint8_t cls = cfg.token_classes[v] & 0x07u;
        if (cls == static_cast<uint8_t>(LangMixTokenClass::JisJa)) {
            if (val > best_ja_val) best_ja_val = val;
        } else if (cls == static_cast<uint8_t>(LangMixTokenClass::NonJisHanzi)) {
            if (val > best_hanzi_val) best_hanzi_val = val;
        } else if (cls == static_cast<uint8_t>(LangMixTokenClass::Hangul) ||
                   cls == static_cast<uint8_t>(LangMixTokenClass::CyrillicOther)) {
            if (val > best_other_val) best_other_val = val;
        }
    }
    uint32_t suppress_mask = 0u;
    if (has_top1 && std::isfinite(top1_val) && std::isfinite(best_ja_val) &&
        best_ja_val > kFloor) {
        if (best_hanzi_val >= top1_val - 16.0f &&
            best_ja_val >= top1_val - cfg.tau_hanzi && cfg.delta_hanzi > 0.0f) {
            suppress_mask |= (1u << 2u);
        }
        if (best_other_val >= top1_val - 16.0f &&
            best_ja_val >= top1_val - cfg.tau_other && cfg.delta_other > 0.0f) {
            suppress_mask |= (1u << 3u) | (1u << 4u);
        }
    }
    if (suppress_mask == 0u) {
        return Status::make_ok();
    }
    for (std::size_t v = 0; v < logits.size(); ++v) {
        const uint8_t cls = cfg.token_classes[v] & 0x07u;
        if ((suppress_mask & (1u << cls)) != 0u && logits[v] > kFloor) {
            logits[v] -= (cls == 2u) ? cfg.delta_hanzi : cfg.delta_other;
        }
    }
    return Status::make_ok();
}

Status apply_logit_processors_host(
    std::span<float> logits,
    const LogitProcessRequest& req,
    std::vector<uint32_t>& scratch_seen_words) {
    if (!req.logit_biases.empty()) {
        Status st = apply_logit_bias_host(logits, req.logit_biases);
        if (!st.ok()) return st;
    }
    if (req.presence_penalty != 0.0f) {
        Status st = apply_presence_penalty_tokens_host(
            logits, req.presence_penalty, req.history_tokens, req.draft_prefix_tokens,
            scratch_seen_words);
        if (!st.ok()) return st;
    }
    if (req.repetition_guard != nullptr) {
        Status st = apply_repetition_guard_host(logits, *req.repetition_guard, scratch_seen_words);
        if (!st.ok()) return st;
    }
    if (req.ja_langmix != nullptr) {
        Status st = apply_ja_langmix_guard_host(logits, *req.ja_langmix);
        if (!st.ok()) return st;
    }
    if (!req.grammar_bitmask.empty()) {
        Status st = apply_grammar_bitmask_host(logits, req.grammar_bitmask);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}
