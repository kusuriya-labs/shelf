#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/model/lower_to_primitives.h>

#include <vector>

namespace shelf::muse_glimmer {

Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config,
    const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape) {
    if (executor_config.tp != nullptr || executor_config.emit_normed_token_hidden ||
        executor_config.external_hidden_input) {
        return Status::unsupported(
            "muse_glimmer: requested executor mode is not supported", __FILE__, __LINE__);
    }

    std::vector<shelf::runtime::EffectiveRopeProfile> rope_profiles;
    LowerOptions lower_opts;
    lower_opts.hidden_taps = std::span<const std::uint32_t>(
        executor_config.target_hidden_taps.data(), executor_config.target_hidden_tap_count);
    lower_opts.rope_profiles_out = &rope_profiles;

    auto lowered = lower_to_primitives(config, weights, lower_opts);
    if (!lowered.ok()) return lowered.status();

    shelf::runtime::ModelDefinition definition;
    auto& input = definition.input;
    input.model.geometry.hidden_size = config.hidden_size;
    input.model.geometry.vocab_size = config.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    input.model.embed_tokens = &weights.embed_tokens;
    input.lowered = lowered.release();

    auto& resolved = definition.config;
    resolved = executor_config;
    resolved.exl3_linear_shape = exl3_linear_shape;
    resolved.rope_profiles = std::move(rope_profiles);
    resolved.rope.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.rope.legacy_theta = static_cast<float>(config.rope_theta);
    resolved.kv.head_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.kv.kv_heads = static_cast<std::uint32_t>(config.num_key_value_heads);
    resolved.kv.num_attention_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    resolved.gdn_key_heads = 0u;
    resolved.default_verify_graph_cache = true;
    resolved.stop_tokens = config.stop_tokens;
    return definition;
}

}
