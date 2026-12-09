#include <shelf/inference/scheduling/sampling_params.h>

#include <cmath>

namespace shelf::scheduling {

Status validate_sampling_config(const SamplingConfig& config) {
    if (!std::isfinite(config.temperature)) {
        return Status::invalid_argument("sampling temperature must be finite", __FILE__,
                                        __LINE__);
    }
    if (config.temperature < 0.0f) {
        return Status::invalid_argument("sampling temperature must be >= 0", __FILE__,
                                        __LINE__);
    }
    if (!std::isfinite(config.top_p)) {
        return Status::invalid_argument("sampling top_p must be finite", __FILE__, __LINE__);
    }
    if (!(config.top_p > 0.0f) || config.top_p > 1.0f) {
        return Status::invalid_argument("sampling top_p must be in (0, 1]", __FILE__, __LINE__);
    }
    if (!std::isfinite(config.min_p)) {
        return Status::invalid_argument("sampling min_p must be finite", __FILE__, __LINE__);
    }
    if (config.min_p < 0.0f || config.min_p > 1.0f) {
        return Status::invalid_argument("sampling min_p must be in [0, 1]", __FILE__, __LINE__);
    }
    if (!std::isfinite(config.presence_penalty)) {
        return Status::invalid_argument("sampling presence_penalty must be finite", __FILE__,
                                        __LINE__);
    }
    if (config.presence_penalty < kMinPresencePenalty ||
        config.presence_penalty > kMaxPresencePenalty) {
        return Status::invalid_argument("sampling presence_penalty must be in [-2, 2]", __FILE__,
                                        __LINE__);
    }
    return Status::make_ok();
}

Status validate_post_thinking_sampling(const PostThinkingSampling& config, uint64_t vocab_size) {
    if (!config.enabled) {
        return Status::make_ok();
    }
    if (config.close_token < 0) {
        return Status::invalid_argument(
            "post_thinking sampling requires a non-negative close_token", __FILE__, __LINE__);
    }
    if (config.open_token < -1) {
        return Status::invalid_argument(
            "post_thinking sampling open_token must be >= -1", __FILE__, __LINE__);
    }
    if (config.open_token >= 0 && config.open_token == config.close_token) {
        return Status::invalid_argument(
            "post_thinking sampling open_token and close_token must differ", __FILE__, __LINE__);
    }
    if (vocab_size != 0 && (static_cast<uint64_t>(config.close_token) >= vocab_size ||
        (config.open_token >= 0 && static_cast<uint64_t>(config.open_token) >= vocab_size))) {
        return Status::invalid_argument("post_thinking token ID out of vocabulary range", __FILE__, __LINE__);
    }
    return validate_sampling_config(config.sampling);
}

void PostThinkingSamplingState::reset_for_prompt(const PostThinkingSampling& cfg,
                                                 const int32_t* input_tokens,
                                                 std::size_t input_count) noexcept {
    config = cfg;
    active = false;
    if (!config.enabled || config.close_token < 0 || input_tokens == nullptr) {
        return;
    }
    for (std::size_t i = input_count; i > 0; --i) {
        const int32_t token = input_tokens[i - 1];
        if (token == config.close_token || (config.open_token >= 0 && token == config.open_token)) {
            active = token == config.close_token;
            break;
        }
    }
}

void PostThinkingSamplingState::ingest_token(int32_t token_id) noexcept {
    if (!config.enabled || config.close_token < 0) {
        return;
    }
    if (config.open_token >= 0 && token_id == config.open_token) {
        active = false;
        return;
    }
    if (token_id == config.close_token) {
        active = true;
    }
}

SamplingConfig PostThinkingSamplingState::resolve(const SamplingConfig& base) const noexcept {
    if (!config.enabled || !active) {
        return base;
    }
    SamplingConfig out = config.sampling;
    out.seed = base.seed;
    out.langmix_guard_flags = base.langmix_guard_flags;
    return out;
}

int32_t PostThinkingSamplingState::stop_after_token() const noexcept {
    if (!config.enabled || config.close_token < 0) {
        return -1;
    }
    return active ? config.open_token : config.close_token;
}

SamplingRequest make_sampling_request(
    const SamplingConfig& config,
    bool sample,
    uint64_t sample_index) {
    SamplingRequest request;
    request.temperature = config.temperature;
    request.top_p = config.top_p;
    request.min_p = config.min_p;
    request.presence_penalty = config.presence_penalty;
    request.top_k = config.top_k;
    request.seed = config.seed;
    request.sample_index = sample_index;
    request.langmix_guard_flags = config.langmix_guard_flags;
    if (!sample) {
        request.mode = SamplingMode::None;
    } else if (config.temperature == 0.0f) {
        request.mode = SamplingMode::Greedy;
    } else {
        request.mode = SamplingMode::Stochastic;
    }
    return request;
}

}  // namespace shelf::scheduling
