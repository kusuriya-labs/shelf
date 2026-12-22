#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/models/hunyuan_dense/model/decode_dispatch.h>
#include <shelf/models/hunyuan_dense/model/direct_forward.h>

#include <span>

namespace shelf::hunyuan_dense {

Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config, const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape) {
    if (executor_config.tp != nullptr || executor_config.emit_normed_token_hidden ||
        executor_config.external_hidden_input) {
        return Status::unsupported(
            "hunyuan_v1_dense: requested executor mode is not supported", __FILE__, __LINE__);
    }
    if (executor_config.target_hidden_tap_count > executor_config.target_hidden_taps.size()) {
        return Status::invalid_argument(
            "hunyuan_v1_dense: target_hidden_tap_count exceeds capacity", __FILE__, __LINE__);
    }
    auto profile = resolve_rope_profile(config);
    if (!profile.ok()) return profile.status();
    const std::span<const std::uint32_t> hidden_taps(
        executor_config.target_hidden_taps.data(), executor_config.target_hidden_tap_count);
    auto direct = build_direct_forward(
        config, weights, executor_config.max_batch_rows,
        executor_config.max_scheduled_output_rows != 0u
            ? executor_config.max_scheduled_output_rows
            : executor_config.max_scheduled_requests,
        hidden_taps);
    if (!direct.ok()) return direct.status();

    shelf::runtime::ModelDefinition definition;
    auto& input = definition.input;
    input.model.geometry.hidden_size = config.hidden_size;
    input.model.geometry.vocab_size = config.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    input.model.embed_tokens = &weights.embed_tokens;
    input.lowered.weights = std::move(direct.value().weights);
    input.lowered.parameters = std::move(direct.value().parameters);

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
    resolved.direct_forward = std::move(direct.value().hooks);
    resolved.custom_decode.dispatch_tag = 4u;
    resolved.custom_decode.whole_program_dispatch = &try_hunyuan_megakernel_direct;
    resolved.custom_decode.whole_program_eligible = &hunyuan_decode_graph_eligible;
    resolved.custom_decode.verify_batch_row_budget = &hunyuan_verify_batch_row_budget;
    resolved.custom_decode.dflash2_adaptive_profile = hunyuan_dflash2_adaptive_profile();
    resolved.custom_decode.require_zero_target_taps = false;
    resolved.custom_decode.max_decode_graph_requests = 2048u;
    resolved.custom_decode.use_batched_exl3 = true;
    return definition;
}

}
