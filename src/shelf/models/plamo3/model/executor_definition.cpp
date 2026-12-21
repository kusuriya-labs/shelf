#include <shelf/models/plamo3/model/executor_definition.h>
#include <shelf/models/plamo3/model/direct_forward.h>
#include <shelf/models/plamo3/model/megakernel_dispatch.h>
#include <shelf/models/plamo3/kernels/megakernel.h>

namespace shelf::plamo3 {

Result<shelf::runtime::ModelDefinition> build_model_definition(
    const Config& config, const ModelWeights& weights,
    const shelf::runtime::ExecutorConfig& executor_config,
    const shelf::weights::Exl3LinearShape& exl3_linear_shape) {
    auto direct = build_direct_forward(
        config, weights, executor_config.max_batch_rows,
        executor_config.max_scheduled_output_rows != 0u
            ? executor_config.max_scheduled_output_rows
            : executor_config.max_scheduled_requests);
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

    shelf::runtime::EffectiveRopeProfile local;
    local.theta = config.local_rope.theta;
    local.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    local.float32_frequencies = true;
    shelf::runtime::EffectiveRopeProfile full;
    full.type = config.full_rope.factor > 1.0
        ? shelf::runtime::EffectiveRopeProfile::Type::Yarn
        : shelf::runtime::EffectiveRopeProfile::Type::Default;
    full.theta = config.full_rope.theta;
    full.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    full.factor = config.full_rope.factor;
    full.original_max_position_embeddings =
        static_cast<std::uint32_t>(config.full_rope.original_max_position_embeddings);
    full.beta_fast = config.full_rope.beta_fast;
    full.beta_slow = config.full_rope.beta_slow;
    full.truncate = config.full_rope.truncate;
    full.float32_frequencies = true;
    resolved.rope_profiles = {local, full};

    resolved.rope.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.rope.legacy_theta = static_cast<float>(config.local_rope.theta);
    resolved.kv.head_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.kv.kv_heads = static_cast<std::uint32_t>(config.num_key_value_heads);
    resolved.kv.num_attention_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    resolved.gdn_key_heads = 16u;
    resolved.direct_forward = std::move(direct.value().hooks);
    resolved.stop_tokens = {1, 16};
    resolved.custom_decode.dispatch_tag = 1u;
    resolved.custom_decode.whole_program_dispatch = &::shelf::plamo3::try_plamo3_megakernel_direct;
    resolved.custom_decode.whole_program_eligible = &::shelf::plamo3::plamo3_megakernel_eligible;
    resolved.custom_decode.restrict_graph_to_single_decode = true;
    resolved.custom_decode.single_decode_graph_max_visible = ::shelf::kernel::kPlamo3MaxVisible;
    resolved.custom_decode.single_decode_graph_env_override = nullptr;
    return definition;
}

}
