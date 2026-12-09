#pragma once

#include <shelf/core/status.h>

#include <cstddef>
#include <cstdint>

namespace shelf::scheduling {

inline constexpr float kMinPresencePenalty = -2.0f;
inline constexpr float kMaxPresencePenalty = 2.0f;

struct SamplingConfig {
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint32_t top_k = 0u;
    uint64_t seed = 0u;
    uint8_t langmix_guard_flags = 0u;
    float presence_penalty = 0.0f;
};

struct PostThinkingSampling {
    bool enabled = false;
    int32_t open_token = -1;
    int32_t close_token = -1;
    SamplingConfig sampling{};
};

struct PostThinkingSamplingState {
    PostThinkingSampling config{};
    bool active = false;

    void reset_for_prompt(const PostThinkingSampling& cfg,
                          const int32_t* input_tokens,
                          std::size_t input_count) noexcept;
    void ingest_token(int32_t token_id) noexcept;
    SamplingConfig resolve(const SamplingConfig& base) const noexcept;
    int32_t stop_after_token() const noexcept;
};

enum class SamplingMode : uint8_t {
    None = 0,
    Greedy = 1,
    Stochastic = 2,
};

struct SamplingRequest {
    SamplingMode mode = SamplingMode::None;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint32_t top_k = 0u;
    uint64_t seed = 0u;
    uint64_t sample_index = 0u;
    uint8_t langmix_guard_flags = 0u;
    float presence_penalty = 0.0f;
};

Status validate_sampling_config(const SamplingConfig& config);

Status validate_post_thinking_sampling(const PostThinkingSampling& config, uint64_t vocab_size = 0);

SamplingRequest make_sampling_request(
    const SamplingConfig& config,
    bool sample,
    uint64_t sample_index);

inline bool sampling_config_is_default(const SamplingConfig& config) noexcept {
    return config.temperature == 0.0f && config.top_p == 1.0f &&
           config.min_p == 0.0f && config.presence_penalty == 0.0f &&
           config.top_k == 0u && config.seed == 0u;
}

}  // namespace shelf::scheduling
