#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/models/hunyuan_dense/model/decode_dispatch.h>
#include <shelf/models/hunyuan_dense/model/lower_to_primitives.h>

namespace shelf::hunyuan_dense {

Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config, const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape) {
    auto profile = resolve_rope_profile(config);
    if (!profile.ok()) return profile.status();
    auto lowered = lower_to_primitives(config, weights);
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
    resolved.rope_profiles = {profile.value()};
    resolved.rope.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.rope.legacy_theta = static_cast<float>(config.rope_theta);
    resolved.kv.head_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.kv.kv_heads = static_cast<std::uint32_t>(config.num_key_value_heads);
    resolved.kv.num_attention_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    resolved.gdn_key_heads = 16u;
    resolved.stop_tokens = config.stop_tokens;
    resolved.custom_decode.dispatch_tag = 4u;
    resolved.custom_decode.layer_dispatch = &try_hunyuan_decode;
    resolved.custom_decode.whole_program_dispatch = &try_hunyuan_megakernel;
    resolved.custom_decode.whole_program_eligible = &hunyuan_decode_graph_eligible;
    resolved.custom_decode.max_decode_graph_requests = 2048u;
    resolved.custom_decode.use_batched_exl3 = true;
    return definition;
}

}
