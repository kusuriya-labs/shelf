#include <shelf/models/qwen35/model/executor_definition.h>

#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/direct_forward.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/models/qwen35/model/qwen35_model.h>

#include <string>

namespace shelf {
namespace qwen35 {
namespace {

void count_loop_core_layers(const Qwen35TextConfig& tc,
                            const ExecutorConfig& cfg,
                            uint32_t& extra_gdn,
                            uint32_t& extra_attn) {
    extra_gdn = 0u;
    extra_attn = 0u;
    if (cfg.loop_depth <= 1u || cfg.loop_core_end <= cfg.loop_core_start ||
        cfg.loop_core_end > tc.num_hidden_layers) {
        return;
    }
    const uint32_t extra_passes = cfg.loop_depth - 1u;
    for (uint32_t l = cfg.loop_core_start; l < cfg.loop_core_end; ++l) {
        if (layer_is_gdn(tc, l)) extra_gdn += extra_passes;
        else extra_attn += extra_passes;
    }
}

Status compare_geometry(uint32_t expected_gdn_layers,
                        const GdnStatePoolLayout& expected_gdn,
                        uint32_t expected_attn_layers,
                        uint32_t expected_kv_heads,
                        uint32_t expected_head_dim,
                        const GdnStatePoolLayout& actual_gdn,
                        const PagedKVPool& kv_pool) {
    const bool empty_gdn =
        actual_gdn.num_gdn_states == 0u && expected_gdn_layers == 0u;
    if (!empty_gdn &&
        (actual_gdn.num_gdn_states != expected_gdn.num_gdn_states ||
         actual_gdn.conv_dim != expected_gdn.conv_dim ||
         actual_gdn.conv_history != expected_gdn.conv_history ||
         actual_gdn.num_v_heads != expected_gdn.num_v_heads ||
         actual_gdn.head_k != expected_gdn.head_k ||
         actual_gdn.head_v != expected_gdn.head_v)) {
        std::string msg =
            "GDN state pool geometry does not match model config: actual("
            + std::to_string(actual_gdn.num_gdn_states) + ","
            + std::to_string(actual_gdn.conv_dim) + ","
            + std::to_string(actual_gdn.conv_history) + ","
            + std::to_string(actual_gdn.num_v_heads) + ","
            + std::to_string(actual_gdn.head_k) + ","
            + std::to_string(actual_gdn.head_v) + ") expected("
            + std::to_string(expected_gdn.num_gdn_states) + ","
            + std::to_string(expected_gdn.conv_dim) + ","
            + std::to_string(expected_gdn.conv_history) + ","
            + std::to_string(expected_gdn.num_v_heads) + ","
            + std::to_string(expected_gdn.head_k) + ","
            + std::to_string(expected_gdn.head_v) + ")";
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (kv_pool.num_attention_layers() != expected_attn_layers ||
        kv_pool.kv_heads() != expected_kv_heads ||
        kv_pool.head_dim() != expected_head_dim) {
        std::string msg =
            "KV pool geometry does not match model config: actual("
            + std::to_string(kv_pool.num_attention_layers()) + ","
            + std::to_string(kv_pool.kv_heads()) + ","
            + std::to_string(kv_pool.head_dim()) + ") expected("
            + std::to_string(expected_attn_layers) + ","
            + std::to_string(expected_kv_heads) + ","
            + std::to_string(expected_head_dim) + ")";
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

Result<ModelDefinition> build_model_definition(
    const Qwen35Model& model,
    const ExecutorConfig& config) {

    std::vector<LayerOverrideSource> overrides =
        read_layer_override_sources(static_cast<uint32_t>(model.text_config().hidden_size));

    const auto& tc = model.text_config();
    ExecutorConfig exec_config = config;
    if (model.looped_adapter() != nullptr && config.loop_depth > 1u) {
        exec_config.loop_core_start = model.looped_adapter()->meta.core_start;
        exec_config.loop_core_end = model.looped_adapter()->meta.core_end;
        exec_config.loop_think_start_id = model.looped_adapter()->think_start_token_id;
        exec_config.loop_think_end_id = model.looped_adapter()->think_end_token_id;
    }
    uint32_t extra_gdn = 0u;
    uint32_t extra_attn = 0u;
    count_loop_core_layers(tc, exec_config, extra_gdn, extra_attn);

    exec_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(tc.attention_head_dim) * tc.partial_rotary_factor);
    exec_config.rope.legacy_theta = tc.rope_theta;
    exec_config.kv.head_dim = static_cast<std::uint32_t>(tc.attention_head_dim);
    exec_config.kv.kv_heads = (config.tp != nullptr && config.tp->tp_size > 1)
        ? config.tp->local_key_value_heads
        : static_cast<std::uint32_t>(tc.num_key_value_heads);
    exec_config.kv.num_attention_layers =
        static_cast<std::uint32_t>(count_layer_topology(tc).attention_layers) + extra_attn;
    exec_config.gdn_key_heads = tc.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(tc.linear_num_key_heads) : 16u;
    exec_config.stop_tokens = tc.stop_tokens;
    const std::string& identity = tc.declared_text_model_type.empty()
        ? tc.declared_model_type : tc.declared_text_model_type;
    exec_config.allow_chunked_recurrent_tree_verify = identity == "qwen3_5";
    exec_config.default_verify_graph_cache =
        identity == "qwen3_5" || identity == "qwen3_5_text";

    Qwen35DirectOptions direct_options;
    direct_options.hidden_taps = std::span<const uint32_t>(
        config.target_hidden_taps.data(), config.target_hidden_tap_count);
    direct_options.tp = config.tp;
    direct_options.tp_combine_f32 = config.tp_combine_f32 != 0;
    direct_options.rope_profile = config.rope_profile;
    direct_options.emit_normed_token_hidden = config.emit_normed_token_hidden;
    direct_options.looped_adapter = model.looped_adapter();
    direct_options.loop_depth = config.loop_depth;
    direct_options.loop_gate = config.loop_gate;
    direct_options.loop_cd_alpha = config.loop_cd_alpha;
    direct_options.max_batch_rows = exec_config.max_batch_rows;
    direct_options.max_output_rows = exec_config.max_scheduled_output_rows != 0u
        ? exec_config.max_scheduled_output_rows
        : exec_config.max_scheduled_requests;
    auto direct_res =
        build_qwen35_direct_forward(tc, model.weights(), direct_options);
    if (!direct_res.ok()) return direct_res.status();
    auto built = direct_res.release();

    ExecutorModelInput input;
    input.model.geometry.hidden_size = tc.hidden_size;
    input.model.geometry.vocab_size = tc.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(tc.num_hidden_layers);
    input.model.embed_tokens = &model.weights().embed_tokens;
    input.lowered.weights = std::move(built.weights);
    input.lowered.parameters = std::move(built.parameters);
    input.layer_overrides = std::move(overrides);
    exec_config.direct_forward = std::move(built.hooks);

    const uint32_t expected_gdn_layers =
        static_cast<std::uint32_t>(count_layer_topology(tc).gdn_layers) + extra_gdn;
    const GdnStatePoolLayout expected_gdn = make_qwen35_gdn_state_layout_local(
        tc, expected_gdn_layers,
        config.tp != nullptr ? config.tp->local_gdn_key_heads
                             : static_cast<std::uint32_t>(tc.linear_num_key_heads),
        config.tp != nullptr ? config.tp->local_gdn_value_heads
                             : static_cast<std::uint32_t>(tc.linear_num_value_heads));
    const uint32_t expected_attn_layers = exec_config.kv.num_attention_layers;
    const uint32_t expected_kv_heads = exec_config.kv.kv_heads;
    const uint32_t expected_head_dim = exec_config.kv.head_dim;
    exec_config.validate_geometry = [expected_gdn_layers, expected_gdn, expected_attn_layers,
                                     expected_kv_heads, expected_head_dim](
        const GdnStatePoolLayout& actual_gdn,
        const PagedKVPool& kv_pool) {
        return compare_geometry(expected_gdn_layers, expected_gdn, expected_attn_layers,
                                expected_kv_heads, expected_head_dim, actual_gdn, kv_pool);
    };
    return ModelDefinition{std::move(input), std::move(exec_config), {}};
}

}  // namespace qwen35
}  // namespace shelf
