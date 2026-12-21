#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen4/clef/clef_types.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::qwen4::clef {

using ::shelf::runtime::ClefDecideRequest;
using ::shelf::runtime::ClefDecideResult;
using ::shelf::runtime::ClefQuestionSpec;
using ::shelf::runtime::ClefSpan;
using ::shelf::runtime::kClefMaxLexTokens;
using ::shelf::runtime::kClefMaxOptions;
using ::shelf::runtime::kClefMaxPromptTokens;
using ::shelf::runtime::kClefMaxQuestions;
using ::shelf::runtime::kClefTypeCount;

inline constexpr float kClefLayerNormEps = 1e-5f;

struct ClefHeadConfig {
    std::uint32_t hidden_size = 0;
    std::uint32_t width = 0;
    std::uint32_t heads = 0;
    std::uint32_t feedforward = 0;
    std::uint32_t layers = 0;
    std::uint32_t routing_layers = 0;
    float dropout = 0.0f;

    [[nodiscard]] std::uint32_t head_dim() const noexcept {
        return heads != 0u ? width / heads : 0u;
    }
};

bool has_clef_head_files(const std::string& model_dir) noexcept;
Result<ClefHeadConfig> load_clef_head_config(const std::string& config_path);
Status validate_clef_head_config(const ClefHeadConfig& config);
Status validate_clef_decide_request(
    const ClefDecideRequest& request,
    std::uint32_t max_prompt_tokens,
    std::size_t vocab_size);

}
