#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/rope_profile.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf::muse_glimmer {

struct Config {
    std::string model_type = "muse_glimmer";
    std::string text_model_type = "muse_glimmer_text";
    std::string tensor_prefix = "model.language_model.";
    std::size_t num_hidden_layers = 0;
    std::size_t hidden_size = 0;
    std::size_t intermediate_size = 0;
    std::size_t num_attention_heads = 0;
    std::size_t num_key_value_heads = 0;
    std::size_t head_dim = 0;
    std::size_t vocab_size = 0;
    std::size_t max_position_embeddings = 1048576;
    std::size_t sliding_window = 0;
    double rms_norm_eps = 1e-5;
    double post_norm_eps = 1e-8;
    double qk_scale_factor = 1.0;
    double output_multiplier = 1.0;
    double final_logit_softcapping = 0.0;
    double rope_theta = 500000.0;
    bool tie_word_embeddings = false;
    bool has_vision_config = false;
    std::int32_t bos_token_id = 200000;
    std::int32_t pad_token_id = 200018;
    std::int32_t image_token_id = 200092;
    std::int32_t video_token_id = 200091;
    std::vector<std::uint8_t> is_sliding_layer;
    std::vector<double> layer_rope_theta;
    std::vector<std::int32_t> stop_tokens;

    bool is_sliding(std::size_t layer) const noexcept {
        return layer < is_sliding_layer.size() && is_sliding_layer[layer] != 0u;
    }

    double rope_theta_for(std::size_t layer) const noexcept {
        return layer < layer_rope_theta.size() ? layer_rope_theta[layer] : rope_theta;
    }
};

Result<bool> is_muse_glimmer_config(const std::string& model_dir);
Result<Config> read_config(const std::string& model_dir);
Result<shelf::runtime::EffectiveRopeProfile> resolve_rope_profile(
    const Config& config, const std::string& rope_factor = "auto");

}
