#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::runtime {

struct RepetitionGuardView {
    std::span<const int32_t> penalized_tokens{};
    float penalty = 0.0f;
};

struct JaLangMixRowView {
    const JaLangMixConfig* config = nullptr;
    uint8_t active_flags = 0u;
};

struct LogitProcessRequest {
    std::span<const uint32_t> grammar_bitmask{};
    float presence_penalty = 0.0f;
    std::span<const int32_t> history_tokens{};
    std::span<const int32_t> draft_prefix_tokens{};
    std::span<const LogitBiasEntry> logit_biases{};
    const RepetitionGuardView* repetition_guard = nullptr;
    const JaLangMixRowView* ja_langmix = nullptr;
};

inline bool needs_host_logit_processing(const LogitProcessRequest& req) noexcept {
    if (!req.grammar_bitmask.empty()) return true;
    if (req.presence_penalty != 0.0f) return true;
    if (!req.logit_biases.empty()) return true;
    if (req.repetition_guard != nullptr &&
        req.repetition_guard->penalty != 0.0f &&
        !req.repetition_guard->penalized_tokens.empty()) {
        return true;
    }
    if (req.ja_langmix != nullptr &&
        (req.ja_langmix->active_flags & kLangMixGuardActiveBit) != 0u &&
        req.ja_langmix->config != nullptr &&
        req.ja_langmix->config->enabled &&
        !req.ja_langmix->config->token_classes.empty()) {
        return true;
    }
    return false;
}

Status validate_grammar_bitmask(std::span<const uint32_t> mask, std::size_t vocab_size);

Status apply_grammar_bitmask_host(std::span<float> logits, std::span<const uint32_t> mask);

Status apply_presence_penalty_tokens_host(
    std::span<float> logits,
    float penalty,
    std::span<const int32_t> history,
    std::span<const int32_t> draft_prefix,
    std::vector<uint32_t>& scratch_seen_words);

Status apply_logit_bias_host(
    std::span<float> logits,
    std::span<const LogitBiasEntry> biases);

Status apply_repetition_guard_host(
    std::span<float> logits,
    const RepetitionGuardView& guard,
    std::vector<uint32_t>& scratch_seen_words);

Status apply_ja_langmix_guard_host(
    std::span<float> logits,
    const JaLangMixRowView& guard);

Status apply_logit_processors_host(
    std::span<float> logits,
    const LogitProcessRequest& req,
    std::vector<uint32_t>& scratch_seen_words);

}
