#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::runtime {

inline constexpr std::uint32_t kClefMaxPromptTokens = 32768u;
inline constexpr std::uint32_t kClefMaxQuestions = 64u;
inline constexpr std::uint32_t kClefMaxOptions = 512u;
inline constexpr std::uint32_t kClefMaxLexTokens = 8192u;
inline constexpr std::uint32_t kClefTypeCount = 3u;

struct ClefSpan {
    std::uint32_t begin = 0;
    std::uint32_t end = 0;
};

struct ClefQuestionSpec {
    std::uint32_t type_id = 0;
    ClefSpan question_span{};
    std::vector<ClefSpan> option_spans;
};

struct ClefDecideRequest {
    std::int64_t request_id = 0;
    std::vector<std::int32_t> input_ids;
    std::uint32_t prefix_cache_save_hint = 0;
    std::vector<ClefQuestionSpec> questions;
};

struct ClefDecideResult {
    std::vector<std::vector<float>> logits;
    std::uint64_t prompt_tokens = 0;
    std::uint64_t restored_tokens = 0;
    std::uint64_t prefill_tokens = 0;
    double head_ms = 0.0;
};

}
