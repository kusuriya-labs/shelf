#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/kernels/split_mcu_abi.h>
#include <shelf/models/muse_glimmer/model/direct_forward.h>
#include <shelf/models/muse_glimmer/model/mcu_decode.h>
#include <shelf/models/muse_glimmer/model/split_mcu_verify.h>

#include <span>

namespace shelf::muse_glimmer {
namespace {

bool muse_glimmer_mcu_resident_eligible(
    const ::shelf::execution::HostExecutionContext& ctx) {
    if (muse_glimmer_split_mcu_env_enabled() &&
        (ctx.role == ::shelf::runtime::ExecutionRole::Decode ||
         ctx.role == ::shelf::runtime::ExecutionRole::Verify) &&
        ctx.actual_rows >= 1u && ctx.actual_rows <= kSplitMaxRows &&
        ctx.num_requests == 1u &&
        ctx.num_prefill_requests == 0u &&
        ctx.mm_embed_count == 0u &&
        !ctx.value_trace) {
        return true;
    }
    return muse_glimmer_mcu_env_enabled() &&
           ctx.role == ::shelf::runtime::ExecutionRole::Decode &&
           ctx.actual_rows == 1u &&
           ctx.num_requests == 1u &&
           ctx.actual_outputs == 1u &&
           ctx.actual_stochastic_outputs == 0u &&
           !ctx.has_presence_penalty &&
           !ctx.value_trace;
}

}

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

    const std::span<const std::uint32_t> hidden_taps(
        executor_config.target_hidden_taps.data(), executor_config.target_hidden_tap_count);
    auto direct = build_direct_forward(
        config, weights, hidden_taps, executor_config.max_batch_rows,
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
    resolved.rope_profiles = std::move(direct.value().rope_profiles);
    resolved.rope.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.rope.legacy_theta = static_cast<float>(config.rope_theta);
    resolved.kv.head_dim = static_cast<std::uint32_t>(config.head_dim);
    resolved.kv.kv_heads = static_cast<std::uint32_t>(config.num_key_value_heads);
    resolved.kv.num_attention_layers = static_cast<std::uint32_t>(config.num_hidden_layers);
    resolved.direct_forward = std::move(direct.value().hooks);
    resolved.custom_decode.resident_eligible = &muse_glimmer_mcu_resident_eligible;
    resolved.gdn_key_heads = 0u;
    resolved.default_verify_graph_cache = !muse_glimmer_split_mcu_env_enabled();
    resolved.stop_tokens = config.stop_tokens;
    return definition;
}

}
