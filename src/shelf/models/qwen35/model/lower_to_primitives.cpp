#include <shelf/models/common/emitter.h>
#include <shelf/models/qwen35/model/lower_to_primitives.h>
#include <shelf/runtime/graph/primitive_node.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

#include <shelf/models/common/qwen_backbone/gdn/geometry.h>
#include <shelf/models/common/qwen_backbone/gated_attention/geometry.h>
#include <shelf/models/common/qwen_backbone/gdn/lowering.h>
#include <shelf/models/common/qwen_backbone/gated_attention/lowering.h>
#include <shelf/models/common/geometry_check.h>
#include <shelf/models/common/qwen_backbone/weight_slot.h>
#include <shelf/models/common/qwen_backbone/block_lowering.h>
#include <shelf/models/common/qwen_backbone/head_lowering.h>

namespace shelf::qwen35 {

namespace {

namespace RT = ::shelf::runtime;

namespace QH = ::shelf::qwen_hybrid;
using ::shelf::models::checked_u32;
using ::shelf::models::checked_product;
using ::shelf::models::checked_double;
using ::shelf::models::validate_matrix;
using ::shelf::models::Emitter;
using ::shelf::qwen_backbone::make_weight_slot;
using MW = ::shelf::weights::MatrixWeight;

std::size_t tensor_element_count(const gpu::Tensor& t) {
    std::size_t n = 1;
    for (std::size_t i = 0; i < t.ndim(); ++i) {
        n *= t.dim(i);
    }
    return n;
}

Status validate_mtp_matrix(
    const shelf::weights::MatrixWeight& weight,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    const char* tensor_name) {

    if (weight.rows == expected_rows && weight.cols == expected_cols) {
        return Status::make_ok();
    }
    char message[512];
    std::snprintf(
        message, sizeof(message),
        "invalid MTP matrix %s: expected [%u,%u], got [%u,%u]",
        tensor_name,
        expected_rows, expected_cols,
        weight.rows, weight.cols);
    return Status::invalid_argument(message, __FILE__, __LINE__);
}

Status validate_mtp_vector(
    const gpu::Tensor& tensor,
    std::uint32_t expected_elements,
    const char* tensor_name) {

    const std::size_t got = tensor.ndim() == 0 ? 0 : tensor_element_count(tensor);
    if (tensor.ndim() != 0 && got == expected_elements) {
        return Status::make_ok();
    }
    char message[512];
    std::snprintf(
        message, sizeof(message),
        "invalid MTP vector %s: expected [%u], got [%zu]",
        tensor_name, expected_elements, got);
    return Status::invalid_argument(message, __FILE__, __LINE__);
}

Status validate_mtp_geometry(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights) {

    if (!weights.mtp.present) {
        return Status::unsupported("model has no MTP weights", __FILE__, __LINE__);
    }

    std::uint32_t hidden_size = 0;
    std::uint32_t fc_input_features = 0;
    std::uint32_t intermediate_size = 0;
    std::uint32_t query_features = 0;
    std::uint32_t kv_features = 0;
    std::uint32_t q_projection_features = 0;
    std::uint32_t head_dim = 0;
    auto status = checked_u32(config.hidden_size, "invalid MTP hidden size", hidden_size);
    if (!status.ok()) return status;
    status = checked_double(
        hidden_size,
        "invalid MTP fc geometry",
        fc_input_features);
    if (!status.ok()) return status;
    status = checked_u32(config.ffn.intermediate_size, "invalid MTP intermediate size", intermediate_size);
    if (!status.ok()) return status;
    status = checked_product(
        config.num_attention_heads,
        config.attention_head_dim,
        "invalid MTP attention query geometry",
        query_features);
    if (!status.ok()) return status;
    status = checked_product(
        config.num_key_value_heads,
        config.attention_head_dim,
        "invalid MTP attention KV geometry",
        kv_features);
    if (!status.ok()) return status;
    status = checked_double(
        query_features,
        "invalid MTP attention gated query geometry",
        q_projection_features);
    if (!status.ok()) return status;
    status = checked_u32(config.attention_head_dim, "invalid MTP attention head dimension", head_dim);
    if (!status.ok()) return status;

    const Qwen35MtpWeights& m = weights.mtp;

    status = validate_mtp_vector(
        m.pre_fc_norm_embedding_weight, hidden_size, "mtp.pre_fc_norm_embedding.weight");
    if (!status.ok()) return status;
    status = validate_mtp_vector(
        m.pre_fc_norm_hidden_weight, hidden_size, "mtp.pre_fc_norm_hidden.weight");
    if (!status.ok()) return status;
    status = validate_mtp_vector(
        m.final_norm_weight, hidden_size, "mtp.norm.weight");
    if (!status.ok()) return status;

    status = validate_mtp_matrix(
        m.fc, hidden_size, fc_input_features, "mtp.fc.weight");
    if (!status.ok()) return status;

    const Qwen35LayerWeights& layer = m.layer;
    status = validate_mtp_vector(
        layer.input_layernorm_weight, hidden_size, "mtp.layers.0.input_layernorm.weight");
    if (!status.ok()) return status;
    status = validate_mtp_vector(
        layer.post_attention_layernorm_weight, hidden_size, "mtp.layers.0.post_attention_layernorm.weight");
    if (!status.ok()) return status;
    status = validate_mtp_matrix(
        layer.ffn.gate, intermediate_size, hidden_size, "mtp.layers.0.mlp.gate_proj.weight");
    if (!status.ok()) return status;
    status = validate_mtp_matrix(
        layer.ffn.up, intermediate_size, hidden_size, "mtp.layers.0.mlp.up_proj.weight");
    if (!status.ok()) return status;
    status = validate_mtp_matrix(
        layer.ffn.down, hidden_size, intermediate_size, "mtp.layers.0.mlp.down_proj.weight");
    if (!status.ok()) return status;
    status = validate_mtp_matrix(
        layer.attn_q_proj, q_projection_features, hidden_size, "mtp.layers.0.self_attn.q_proj.weight");
    if (!status.ok()) return status;
    status = validate_mtp_matrix(
        layer.attn_k_proj, kv_features, hidden_size, "mtp.layers.0.self_attn.k_proj.weight");
    if (!status.ok()) return status;
    status = validate_mtp_matrix(
        layer.attn_v_proj, kv_features, hidden_size, "mtp.layers.0.self_attn.v_proj.weight");
    if (!status.ok()) return status;
    status = validate_mtp_matrix(
        layer.attn_o_proj, hidden_size, query_features, "mtp.layers.0.self_attn.o_proj.weight");
    if (!status.ok()) return status;
    status = validate_mtp_vector(
        layer.attn_q_norm_weight, head_dim, "mtp.layers.0.self_attn.q_norm.weight");
    if (!status.ok()) return status;
    return validate_mtp_vector(
        layer.attn_k_norm_weight, head_dim, "mtp.layers.0.self_attn.k_norm.weight");
}

Status validate_mlp_shapes(
    const Qwen35LayerWeights& weights,
    std::uint32_t hidden_size,
    std::uint32_t intermediate_size) {

    const RT::MatrixwiseShapeKey gate{intermediate_size, hidden_size};
    const RT::MatrixwiseShapeKey down{hidden_size, intermediate_size};

    auto status = validate_matrix(weights.ffn.gate, gate, "invalid MLP gate projection");
    if (!status.ok()) return status;
    status = validate_matrix(weights.ffn.up, gate, "invalid MLP up projection");
    if (!status.ok()) return status;
    return validate_matrix(weights.ffn.down, down, "invalid MLP down projection");
}

Status validate_full_attention_shapes(
    const Qwen35LayerWeights& weights,
    const Qwen35TextConfig& config,
    std::uint32_t hidden_size,
    std::uint32_t local_query_heads,
    std::uint32_t local_kv_heads) {

    std::uint32_t head_dim = 0;
    auto status = checked_u32(config.attention_head_dim,
                              "invalid full attention head dimension", head_dim);
    if (!status.ok()) return status;

    const ::shelf::qwen_backbone::GatedAttentionGeometry geometry{
        .query_heads = local_query_heads,
        .kv_heads = local_kv_heads,
        .head_dim = head_dim,
        .partial_rotary_factor = config.partial_rotary_factor,
    };
    const ::shelf::qwen_backbone::GatedAttentionWeightView view{
        .q_proj = &weights.attn_q_proj,
        .k_proj = &weights.attn_k_proj,
        .v_proj = &weights.attn_v_proj,
        .o_proj = &weights.attn_o_proj,
    };
    return ::shelf::qwen_backbone::validate_gated_attention_geometry(geometry, hidden_size, view);
}

Status validate_gdn_shapes(
    const Qwen35LayerWeights& weights,
    const Qwen35TextConfig& config,
    std::uint32_t hidden_size,
    std::uint32_t local_key_heads,
    std::uint32_t local_value_heads) {

    std::uint32_t key_head_dim = 0;
    auto status = checked_u32(config.linear_key_head_dim,
                              "invalid GDN key head dimension", key_head_dim);
    if (!status.ok()) return status;
    std::uint32_t value_head_dim = 0;
    status = checked_u32(config.linear_value_head_dim,
                         "invalid GDN value head dimension", value_head_dim);
    if (!status.ok()) return status;
    std::uint32_t conv_kernel = 0;
    status = checked_u32(config.linear_conv_kernel_dim,
                         "invalid GDN convolution kernel", conv_kernel);
    if (!status.ok()) return status;

    const ::shelf::qwen_backbone::GdnGeometry geometry{
        .key_heads = local_key_heads,
        .value_heads = local_value_heads,
        .key_head_dim = key_head_dim,
        .value_head_dim = value_head_dim,
        .conv_kernel = conv_kernel,
    };
    const ::shelf::qwen_backbone::GdnWeightView view{
        .qkv = &weights.attn_in_proj_qkv,
        .z = &weights.attn_in_proj_z,
        .b = &weights.attn_in_proj_b,
        .a = &weights.attn_in_proj_a,
        .out = &weights.attn_out_proj,
    };
    return ::shelf::qwen_backbone::validate_gdn_geometry(geometry, hidden_size, view);
}

Status validate_geometry(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const Qwen35TensorParallelContext* tp,
    const PipelineStage& stage) {

    std::uint32_t hidden_size = 0;
    std::uint32_t intermediate_size = 0;
    auto status = checked_u32(config.hidden_size, "invalid hidden size", hidden_size);
    if (!status.ok()) return status;
    status = checked_u32(config.ffn.intermediate_size, "invalid intermediate size", intermediate_size);
    if (!status.ok()) return status;
    const bool tp_active = tp != nullptr && tp->tp_size > 1;
    std::uint32_t local_query_heads = config.num_attention_heads;
    std::uint32_t local_kv_heads = config.num_key_value_heads;
    std::uint32_t local_key_heads = config.linear_num_key_heads;
    std::uint32_t local_value_heads = config.linear_num_value_heads;
    if (tp_active) {
        intermediate_size = tp->local_intermediate_size;
        local_query_heads = tp->local_attention_heads;
        local_kv_heads = tp->local_key_value_heads;
        local_key_heads = tp->local_gdn_key_heads;
        local_value_heads = tp->local_gdn_value_heads;
    }
    if (config.num_hidden_layers == 0 ||
        weights.layers.size() != config.num_hidden_layers) {
        return Status::invalid_argument(
            "Qwen3.5 layer metadata count mismatch", __FILE__, __LINE__);
    }
    if (!config.layer_types.empty() &&
        config.layer_types.size() != config.num_hidden_layers) {
        return Status::invalid_argument(
            "Qwen3.5 layer type count mismatch", __FILE__, __LINE__);
    }

    auto embed_status = validate_matrix(
        weights.embed_tokens, RT::MatrixwiseShapeKey{weights.embed_tokens.rows, hidden_size},
        "invalid embedding weight");
    const bool stage_load = stage.enabled;
    const bool first = !stage_load || stage.first();
    const bool last = !stage_load || stage.last(static_cast<std::uint32_t>(config.num_hidden_layers));
    if (first) {
        if (!embed_status.ok()) return embed_status;
    }
    if (last) {
        if (!weights.lm_head_tied) {
            auto lm_status = validate_matrix(
                weights.lm_head, RT::MatrixwiseShapeKey{weights.lm_head.rows, hidden_size},
                "invalid lm head weight");
            if (!lm_status.ok()) return lm_status;
        }
    }

    const std::uint32_t layer_lo = stage_load ? stage.layers.layer_lo : 0u;
    const std::uint32_t layer_hi = stage_load
        ? stage.layers.layer_hi
        : static_cast<std::uint32_t>(config.num_hidden_layers);
    if (stage_load &&
        (layer_lo >= layer_hi ||
         layer_hi > static_cast<std::uint32_t>(config.num_hidden_layers))) {
        return Status::invalid_argument("invalid pipeline stage range", __FILE__, __LINE__);
    }
    for (std::uint32_t layer_index = layer_lo; layer_index < layer_hi; ++layer_index) {

        const auto& layer_weights = weights.layers[layer_index];
        bool is_gdn = layer_weights.is_gdn;
        if (!config.layer_types.empty()) {
            const int layer_type = config.layer_types[layer_index];
            if (layer_type != 0 && layer_type != 1) {
                return Status::unsupported(
                    "unknown Qwen3.5 layer type", __FILE__, __LINE__);
            }
            const bool config_is_gdn = layer_type == 0;
            if (config_is_gdn != is_gdn) {
                return Status::invalid_argument(
                    "Qwen3.5 layer type conflicts with weight metadata",
                    __FILE__, __LINE__);
            }
            is_gdn = config_is_gdn;
        }

        status = validate_mlp_shapes(layer_weights, hidden_size, intermediate_size);
        if (!status.ok()) return status;

        if (is_gdn) {
            status = validate_gdn_shapes(layer_weights, config, hidden_size,
                                         local_key_heads, local_value_heads);
        } else {
            status = validate_full_attention_shapes(layer_weights, config, hidden_size,
                                                    local_query_heads, local_kv_heads);
        }
        if (!status.ok()) return status;
    }
    return Status::make_ok();
}

struct LayerWeightIndices {
    uint32_t attn_q = 0;
    uint32_t attn_k = 0;
    uint32_t attn_v = 0;
    uint32_t attn_o = 0;
    uint32_t gdn_qkv = 0;
    uint32_t gdn_z = 0;
    uint32_t gdn_b = 0;
    uint32_t gdn_a = 0;
    uint32_t gdn_out = 0;
    uint32_t mlp_gate = 0;
    uint32_t mlp_up = 0;
    uint32_t mlp_down = 0;
};

}

Result<Qwen35LoweredPrimitives> lower_qwen35_to_primitives(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const Qwen35LowerOptions& options) {
    auto geometry_status = validate_geometry(config, weights, options.tp, options.stage);
    if (!geometry_status.ok()) return geometry_status;

    const bool stage_load = options.stage.enabled;
    const std::uint32_t num_layers =
        static_cast<std::uint32_t>(config.num_hidden_layers);
    const std::uint32_t layer_lo = stage_load ? options.stage.layers.layer_lo : 0u;
    const std::uint32_t layer_hi = stage_load ? options.stage.layers.layer_hi : num_layers;
    const bool first_stage = !stage_load || options.stage.first();
    const bool last_stage = !stage_load || options.stage.last(num_layers);
    if (stage_load && !options.hidden_taps.empty()) {
        return Status::unsupported(
            "pipeline stage lowering does not accept hidden taps", __FILE__, __LINE__);
    }
    if (stage_load && !options.override_layers.empty()) {
        return Status::unsupported(
            "pipeline stage lowering does not accept layer overrides", __FILE__, __LINE__);
    }

    for (std::size_t t = 0; t < options.hidden_taps.size(); ++t) {
        const std::size_t layer = options.hidden_taps[t];
        if (layer >= weights.layers.size()) {
            return Status::invalid_argument(
                "hidden tap layer index out of range", __FILE__, __LINE__);
        }
        for (std::size_t u = 0; u < t; ++u) {
            if (static_cast<std::size_t>(options.hidden_taps[u]) == layer) {
                return Status::invalid_argument(
                    "duplicate hidden tap layer index", __FILE__, __LINE__);
            }
        }
    }

    Qwen35LoweredPrimitives lowered;
    RT::PrimitiveGraph& pg = lowered.graph;
    std::vector<RT::ValueId> hidden_tap_values(options.hidden_taps.size());
    std::vector<uint8_t> hidden_tap_found(options.hidden_taps.size(), 0);

    std::vector<const MW*> weight_pointers;
    auto add_weight = [&](const MW& w) -> uint32_t {
        weight_pointers.push_back(&w);
        lowered.weights.push_back(make_weight_slot(w));
        pg.weight_table.push_back(RT::MatrixwiseShapeKey{w.rows, w.cols});
        return static_cast<uint32_t>(weight_pointers.size() - 1);
    };

    const bool embed_loaded = first_stage || (last_stage && weights.lm_head_tied);
    const uint32_t embed_index = embed_loaded ? add_weight(weights.embed_tokens) : UINT32_MAX;
    std::vector<LayerWeightIndices> layer_weights(weights.layers.size());
    for (std::uint32_t li = layer_lo; li < layer_hi; ++li) {
        const auto& lw = weights.layers[li];
        auto& idx = layer_weights[li];
        if (lw.is_gdn) {
            idx.gdn_qkv = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_in_proj_qkv);
            idx.gdn_z = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_in_proj_z);
            idx.gdn_b = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_in_proj_b);
            idx.gdn_a = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_in_proj_a);
            idx.gdn_out = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_out_proj);
        } else {
            idx.attn_q = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_q_proj);
            idx.attn_k = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_k_proj);
            idx.attn_v = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_v_proj);
            idx.attn_o = static_cast<uint32_t>(weight_pointers.size());
            (void)add_weight(lw.attn_o_proj);
        }
        idx.mlp_gate = static_cast<uint32_t>(weight_pointers.size());
        (void)add_weight(lw.ffn.gate);
        idx.mlp_up = static_cast<uint32_t>(weight_pointers.size());
        (void)add_weight(lw.ffn.up);
        idx.mlp_down = static_cast<uint32_t>(weight_pointers.size());
        (void)add_weight(lw.ffn.down);
    }
    const bool lm_tied = weights.lm_head_tied;
    const uint32_t lm_index = last_stage
        ? (lm_tied ? embed_index : add_weight(weights.lm_head))
        : UINT32_MAX;

    uint32_t key_heads = static_cast<uint32_t>(config.linear_num_key_heads);
    uint32_t value_heads = static_cast<uint32_t>(config.linear_num_value_heads);
    uint32_t key_head_dim = static_cast<uint32_t>(config.linear_key_head_dim);
    uint32_t value_head_dim = static_cast<uint32_t>(config.linear_value_head_dim);
    uint32_t conv_kernel = static_cast<uint32_t>(config.linear_conv_kernel_dim);
    uint32_t q_heads = static_cast<uint32_t>(config.num_attention_heads);
    uint32_t kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    uint32_t head_dim = static_cast<uint32_t>(config.attention_head_dim);
    uint32_t mlp_intermediate = static_cast<uint32_t>(config.ffn.intermediate_size);
    if (options.tp != nullptr && options.tp->tp_size > 1) {
        key_heads = options.tp->local_gdn_key_heads;
        value_heads = options.tp->local_gdn_value_heads;
        q_heads = options.tp->local_attention_heads;
        kv_heads = options.tp->local_key_value_heads;
        mlp_intermediate = options.tp->local_intermediate_size;
    }
    float rope_theta = config.rope_theta;
    float eps = config.rms_norm_eps;
    float partial = config.partial_rotary_factor;
    if (rope_theta == 0) rope_theta = 10000000.0f;
    if (eps == 0) eps = 1e-6f;
    if (partial == 0) partial = 0.25f;
    uint32_t rotary_dim = static_cast<uint32_t>((double)head_dim * (double)partial);

    auto reg_param = [&](const gpu::Tensor& t) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        std::size_t n = 1;
        for (std::size_t i = 0; i < t.ndim(); ++i) n *= t.dim(i);
        s.elements = static_cast<uint32_t>(n);
        s.dtype = t.element_size() == 2 ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        lowered.parameters.push_back(s);
        return static_cast<uint32_t>(lowered.parameters.size() - 1);
    };
    struct LayerParamIndices {
        uint32_t input_norm = UINT32_MAX;
        uint32_t post_norm = UINT32_MAX;
        uint32_t q_norm = UINT32_MAX;
        uint32_t k_norm = UINT32_MAX;
        uint32_t conv = UINT32_MAX;
        uint32_t gdn_norm = UINT32_MAX;
        uint32_t dt_bias = UINT32_MAX;
        uint32_t a_log = UINT32_MAX;
    };
    std::vector<LayerParamIndices> layer_params(weights.layers.size());
    {
        for (std::uint32_t li = layer_lo; li < layer_hi; ++li) {
            const auto& lw = weights.layers[li];
            auto& lp = layer_params[li];
            if (lw.input_layernorm_weight.ndim() > 0)
                lp.input_norm = reg_param(lw.input_layernorm_weight);
            if (lw.post_attention_layernorm_weight.ndim() > 0)
                lp.post_norm = reg_param(lw.post_attention_layernorm_weight);
            if (lw.is_gdn) {
                if (lw.attn_conv1d_weight.ndim() > 0) lp.conv = reg_param(lw.attn_conv1d_weight);
                if (lw.attn_norm_weight.ndim() > 0) lp.gdn_norm = reg_param(lw.attn_norm_weight);
                if (lw.attn_dt_bias.ndim() > 0) lp.dt_bias = reg_param(lw.attn_dt_bias);
                if (lw.attn_A_log.ndim() > 0) lp.a_log = reg_param(lw.attn_A_log);
            } else {
                if (lw.attn_q_norm_weight.ndim() > 0) lp.q_norm = reg_param(lw.attn_q_norm_weight);
                if (lw.attn_k_norm_weight.ndim() > 0) lp.k_norm = reg_param(lw.attn_k_norm_weight);
            }
        }
    }
    const uint32_t final_norm_param =
        last_stage && weights.final_norm_weight.ndim() > 0
            ? reg_param(weights.final_norm_weight)
            : UINT32_MAX;

    const LoopedAdapterWeights* adapter = options.looped_adapter;
    const uint32_t loop_depth = (adapter != nullptr && options.loop_depth > 1u)
        ? options.loop_depth : 1u;
    const bool use_loop = loop_depth > 1u && adapter != nullptr && adapter->active();
    if (options.loop_depth > 1u && !use_loop) {
        return Status::invalid_argument(
            "loop_depth > 1 requires a loaded looped adapter", __FILE__, __LINE__);
    }
    if (use_loop && stage_load) {
        return Status::unsupported(
            "looped adapter does not support pipeline stage lowering", __FILE__, __LINE__);
    }
    if (use_loop && options.tp != nullptr && options.tp->tp_size > 1u) {
        return Status::unsupported(
            "looped adapter does not support tensor parallelism", __FILE__, __LINE__);
    }
    if (use_loop && options.loop_depth != adapter->loop_depth) {
        return Status::invalid_argument(
            "requested loop_depth differs from loaded adapter configuration", __FILE__, __LINE__);
    }
    if (use_loop && (adapter->meta.core_end > num_layers ||
                     adapter->meta.core_start >= adapter->meta.core_end)) {
        return Status::invalid_argument(
            "looped adapter core range exceeds model layers", __FILE__, __LINE__);
    }

    struct LoraPairReg {
        uint32_t a = RT::kNoWeight;
        uint32_t b = RT::kNoWeight;
        std::vector<uint32_t> gates;
        float coda_scale = 2.0f;
        uint32_t rank = 0;

        ::shelf::models::LoraLoweringBinding for_core_pass(uint32_t extra_e) const {
            if (a == RT::kNoWeight || b == RT::kNoWeight || rank == 0u ||
                extra_e >= gates.size()) {
                return {};
            }
            return ::shelf::models::LoraLoweringBinding{a, b, gates[extra_e], 1.0f, rank};
        }

        ::shelf::models::LoraLoweringBinding for_coda() const {
            if (a == RT::kNoWeight || b == RT::kNoWeight || rank == 0u) {
                return {};
            }
            return ::shelf::models::LoraLoweringBinding{a, b, RT::kNoParameter, coda_scale, rank};
        }
    };
    struct LayerLoraReg {
        bool is_gdn = false;
        LoraPairReg attn_q;
        LoraPairReg attn_k;
        LoraPairReg attn_v;
        LoraPairReg attn_o;
        LoraPairReg gdn_qkv;
        LoraPairReg gdn_b;
        LoraPairReg gdn_a;
        LoraPairReg gdn_out;
        LoraPairReg mlp_up;
        LoraPairReg mlp_down;
    };
    struct CoreStepReg {
        uint32_t mix_a = RT::kNoWeight;
        uint32_t mix_b = RT::kNoWeight;
        uint32_t mix_norm = RT::kNoParameter;
        std::vector<uint32_t> mix_gates;
        LayerLoraReg lora;
    };

    uint32_t entry_a_w = RT::kNoWeight;
    uint32_t entry_b_w = RT::kNoWeight;
    uint32_t entry_norms_p = RT::kNoParameter;
    std::vector<uint32_t> entry_gates_p;
    std::vector<CoreStepReg> core_regs;
    std::vector<LayerLoraReg> coda_regs;

    if (use_loop) {
        const uint32_t extra_passes = loop_depth - 1u;
        entry_a_w = add_weight(adapter->entry_a);
        entry_b_w = add_weight(adapter->entry_b);
        entry_norms_p = reg_param(adapter->entry_norms);
        entry_gates_p.resize(extra_passes);
        for (uint32_t e = 0u; e < extra_passes; ++e) {
            entry_gates_p[e] = reg_param(adapter->entry_gates[e]);
        }
        auto reg_lora_pair = [&](const LoopedLoraPair& src, uint32_t rank,
                                 bool with_gates) -> LoraPairReg {
            LoraPairReg dst;
            dst.a = add_weight(src.lora_a);
            dst.b = add_weight(src.lora_b);
            dst.coda_scale = src.coda_scale;
            dst.rank = rank;
            if (with_gates) {
                dst.gates.resize(extra_passes);
                for (uint32_t e = 0u; e < extra_passes; ++e) {
                    dst.gates[e] = reg_param(src.pass_gates[e]);
                }
            }
            return dst;
        };
        auto reg_layer_lora = [&](const LoopedLayerLoraWeights& src, uint32_t rank,
                                  bool with_gates) -> LayerLoraReg {
            LayerLoraReg dst;
            dst.is_gdn = src.is_gdn;
            if (src.is_gdn) {
                dst.gdn_qkv = reg_lora_pair(src.gdn_qkv, rank, with_gates);
                dst.gdn_b = reg_lora_pair(src.gdn_b, rank, with_gates);
                dst.gdn_a = reg_lora_pair(src.gdn_a, rank, with_gates);
                dst.gdn_out = reg_lora_pair(src.gdn_out, rank, with_gates);
            } else {
                dst.attn_q = reg_lora_pair(src.attn_q, rank, with_gates);
                dst.attn_k = reg_lora_pair(src.attn_k, rank, with_gates);
                dst.attn_v = reg_lora_pair(src.attn_v, rank, with_gates);
                dst.attn_o = reg_lora_pair(src.attn_o, rank, with_gates);
            }
            dst.mlp_up = reg_lora_pair(src.mlp_up, rank, with_gates);
            dst.mlp_down = reg_lora_pair(src.mlp_down, rank, with_gates);
            return dst;
        };

        core_regs.resize(adapter->core_steps.size());
        for (std::size_t i = 0; i < adapter->core_steps.size(); ++i) {
            const auto& src = adapter->core_steps[i];
            auto& dst = core_regs[i];
            dst.mix_a = add_weight(src.mix_a);
            dst.mix_b = add_weight(src.mix_b);
            dst.mix_norm = reg_param(src.mix_norm);
            dst.mix_gates.resize(extra_passes);
            for (uint32_t e = 0u; e < extra_passes; ++e) {
                dst.mix_gates[e] = reg_param(src.mix_gates[e]);
            }
            dst.lora = reg_layer_lora(src.lora, adapter->meta.lora_rank, true);
        }
        coda_regs.resize(adapter->coda_layers.size());
        for (std::size_t j = 0; j < adapter->coda_layers.size(); ++j) {
            coda_regs[j] = reg_layer_lora(
                adapter->coda_layers[j], adapter->meta.coda_lora_rank, false);
        }
    }

    uint32_t next_gdn_state_index = 0;
    uint32_t next_attention_state_index = 0;

    Emitter em{pg};

    const uint32_t hidden_size = static_cast<uint32_t>(config.hidden_size);
    const RT::RowwiseShapeKey hidden_key{hidden_size};

    RT::ValueId tokens{};
    RT::ValueId layer_input = em.value(hidden_size);
    if (first_stage) {
        tokens = em.value(0, RT::ValueDType::I32);
        RT::EmbeddingLookupNode n;
        n.vocab_size = static_cast<std::uint32_t>(config.vocab_size);
        n.hidden_size = hidden_size;
        n.weight_shape =
            RT::MatrixwiseShapeKey{weights.embed_tokens.rows, weights.embed_tokens.cols};
        n.weight_index = embed_index;
        em.emit(RT::PrimitiveNode{n}, {tokens}, {layer_input});
        pg.nodes.back().debug_name = "embedding";
        if (weights.embed_tokens.partition.has_value()) pg.nodes.back().tp_combine = 1;
        pg.external_inputs.push_back(tokens);
    } else {
        pg.external_inputs.push_back(layer_input);
    }

    auto emit_one_layer = [&](std::uint32_t li,
                              bool record_overrides_and_taps,
                              const LayerLoraReg* lora_reg,
                              std::uint32_t extra_e,
                              bool is_coda_lora,
                              const std::string& pass_prefix) {
        const auto& lw = weights.layers[li];
        const auto& lw_idx = layer_weights[li];
        const std::string layer_prefix = pass_prefix + "L" + std::to_string(li) + ".";
        const auto name_last = [&](const char* suffix) {
            pg.nodes.back().debug_name = layer_prefix + suffix;
        };
        if (record_overrides_and_taps) {
            for (std::size_t o = 0; o < options.override_layers.size(); ++o) {
                if (static_cast<size_t>(options.override_layers[o]) == li) {
                    lowered.layer_input_values.emplace_back(static_cast<uint32_t>(li),
                                                            layer_input);
                }
            }
        }

        const auto resolve_lora = [&](const LoraPairReg& p) -> ::shelf::models::LoraLoweringBinding {
            if (lora_reg == nullptr) return {};
            return is_coda_lora ? p.for_coda() : p.for_core_pass(extra_e);
        };

        const auto& lp = layer_params[li];
        ::shelf::qwen_backbone::HybridBlockLowering block;
        block.is_gdn = lw.is_gdn;
        block.eps = eps;
        block.weight_input_norm = lp.input_norm;
        block.weight_post_norm = lp.post_norm;
        if (lw.is_gdn) {
            const MW& w_qkv = *weight_pointers[lw_idx.gdn_qkv];
            const MW& w_z = *weight_pointers[lw_idx.gdn_z];
            const MW& w_b = *weight_pointers[lw_idx.gdn_b];
            const MW& w_a = *weight_pointers[lw_idx.gdn_a];
            const MW& w_out = *weight_pointers[lw_idx.gdn_out];

            block.gdn_geometry.key_heads = key_heads;
            block.gdn_geometry.value_heads = value_heads;
            block.gdn_geometry.key_head_dim = key_head_dim;
            block.gdn_geometry.value_head_dim = value_head_dim;
            block.gdn_geometry.conv_kernel = conv_kernel;
            block.gdn_geometry.eps = eps;
            block.gdn_geometry.out_dtype = options.tp_combine_f32 ? RT::ValueDType::F32
                                                                  : RT::ValueDType::BF16;
            block.gdn_weights.qkv = &w_qkv;
            block.gdn_weights.z = &w_z;
            block.gdn_weights.b = &w_b;
            block.gdn_weights.a = &w_a;
            block.gdn_weights.out = &w_out;
            block.gdn_indices.w_qkv = lw_idx.gdn_qkv;
            block.gdn_indices.w_z = lw_idx.gdn_z;
            block.gdn_indices.w_b = lw_idx.gdn_b;
            block.gdn_indices.w_a = lw_idx.gdn_a;
            block.gdn_indices.w_out = lw_idx.gdn_out;
            block.gdn_indices.p_conv = lp.conv;
            block.gdn_indices.p_dt_bias = lp.dt_bias;
            block.gdn_indices.p_a_log = lp.a_log;
            block.gdn_indices.p_gdn_norm = lp.gdn_norm;
            block.gdn_indices.state_index = next_gdn_state_index++;
            if (lora_reg != nullptr && lora_reg->is_gdn) {
                block.gdn_indices.lora_qkv = resolve_lora(lora_reg->gdn_qkv);
                block.gdn_indices.lora_b = resolve_lora(lora_reg->gdn_b);
                block.gdn_indices.lora_a = resolve_lora(lora_reg->gdn_a);
                block.gdn_indices.lora_out = resolve_lora(lora_reg->gdn_out);
            }
        } else {
            const MW& w_q = *weight_pointers[lw_idx.attn_q];
            const MW& w_k = *weight_pointers[lw_idx.attn_k];
            const MW& w_v = *weight_pointers[lw_idx.attn_v];
            const MW& w_o = *weight_pointers[lw_idx.attn_o];

            block.attention_geometry.query_heads = q_heads;
            block.attention_geometry.kv_heads = kv_heads;
            block.attention_geometry.head_dim = head_dim;
            block.attention_geometry.rotary_dim = rotary_dim;
            block.attention_geometry.rope_theta = rope_theta;
            block.attention_geometry.rope_attention_factor =
                static_cast<float>(options.rope_profile.attention_factor);
            block.attention_geometry.eps = eps;
            block.attention_geometry.out_dtype = options.tp_combine_f32 ? RT::ValueDType::F32
                                                                       : RT::ValueDType::BF16;
            block.attention_weights.q = &w_q;
            block.attention_weights.k = &w_k;
            block.attention_weights.v = &w_v;
            block.attention_weights.o = &w_o;
            block.attention_indices.w_q = lw_idx.attn_q;
            block.attention_indices.w_k = lw_idx.attn_k;
            block.attention_indices.w_v = lw_idx.attn_v;
            block.attention_indices.w_o = lw_idx.attn_o;
            block.attention_indices.p_q_norm = lp.q_norm;
            block.attention_indices.p_k_norm = lp.k_norm;
            block.attention_indices.state_index = next_attention_state_index++;
            if (lora_reg != nullptr && !lora_reg->is_gdn) {
                block.attention_indices.lora_q = resolve_lora(lora_reg->attn_q);
                block.attention_indices.lora_k = resolve_lora(lora_reg->attn_k);
                block.attention_indices.lora_v = resolve_lora(lora_reg->attn_v);
                block.attention_indices.lora_o = resolve_lora(lora_reg->attn_o);
            }
        }
        const ::shelf::qwen_backbone::HybridBlockOutput blk =
            ::shelf::qwen_backbone::emit_hybrid_block(em, hidden_key, block, layer_input, layer_prefix);
        const RT::ValueId attn_residual = blk.attention_residual;
        const RT::ValueId post_norm = blk.post_norm;

        const MW& w_gate = *weight_pointers[lw_idx.mlp_gate];
        const MW& w_up = *weight_pointers[lw_idx.mlp_up];
        const MW& w_down = *weight_pointers[lw_idx.mlp_down];

        RT::ValueId v_mlp_gate = em.linear(w_gate, lw_idx.mlp_gate, post_norm);
        name_last("mlp_gate");
        RT::ValueId v_mlp_up = em.linear_with_lora(
            w_up, lw_idx.mlp_up, post_norm,
            lora_reg != nullptr ? resolve_lora(lora_reg->mlp_up) : ::shelf::models::LoraLoweringBinding{},
            layer_prefix + "mlp_up");
        RT::ValueId v_swiglu = em.value(mlp_intermediate);
        {
            RT::SwiGluNode sn{RT::RowwiseShapeKey{mlp_intermediate}};
            em.emit(RT::PrimitiveNode{sn}, {v_mlp_gate, v_mlp_up}, {v_swiglu});
            name_last("mlp_swiglu");
        }
        const RT::ValueDType down_dtype = options.tp_combine_f32
            ? RT::ValueDType::F32 : RT::ValueDType::BF16;
        RT::ValueId v_down = em.linear_with_lora(
            w_down, lw_idx.mlp_down, v_swiglu,
            lora_reg != nullptr ? resolve_lora(lora_reg->mlp_down) : ::shelf::models::LoraLoweringBinding{},
            layer_prefix + "mlp_down", down_dtype, true);

        RT::ValueId layer_output{0};
        {
            RT::ResidualAddNode ra{hidden_key};
            layer_output = em.value(hidden_size);
            em.emit(RT::PrimitiveNode{ra}, {v_down, attn_residual}, {layer_output});
            name_last("output");
        }
        layer_input = layer_output;
        if (record_overrides_and_taps) {
            for (std::size_t t = 0; t < options.hidden_taps.size(); ++t) {
                if (static_cast<std::size_t>(options.hidden_taps[t]) == li) {
                    hidden_tap_values[t] = layer_output;
                    hidden_tap_found[t] = 1;
                }
            }
        }
    };

    if (!use_loop) {
        for (std::uint32_t li = layer_lo; li < layer_hi; ++li) {
            emit_one_layer(li, true, nullptr, 0u, false, "");
        }
    } else {
        const std::uint32_t core_start = adapter->meta.core_start;
        const std::uint32_t core_end = adapter->meta.core_end;
        for (std::uint32_t li = 0u; li < core_start; ++li) {
            emit_one_layer(li, true, nullptr, 0u, false, "");
        }
        const RT::ValueId anchor = layer_input;
        RT::ValueId m_prev = layer_input;
        for (std::uint32_t pass = 0u; pass < loop_depth; ++pass) {
            const std::uint32_t extra_e = pass > 0u ? (pass - 1u) : 0u;
            const std::string pfx = "P" + std::to_string(pass) + ".";
            if (pass > 0u) {
                m_prev = layer_input;
                RT::LoopedWorkspaceEntryNode ws;
                ws.shape = hidden_key;
                ws.entry_a_weight_index = entry_a_w;
                ws.entry_b_weight_index = entry_b_w;
                ws.norm_pair_parameter_index = entry_norms_p;
                ws.gate_pair_parameter_index = entry_gates_p[extra_e];
                ws.rank = adapter->meta.entry_rank;
                const RT::ValueId ws_out = em.value(hidden_size);
                em.emit(RT::PrimitiveNode{ws}, {m_prev, anchor}, {ws_out});
                pg.nodes.back().debug_name = pfx + "workspace_entry";
                layer_input = ws_out;
            }
            const bool final_core_pass = (pass + 1u == loop_depth);
            for (std::uint32_t i = 0u; i < core_end - core_start; ++i) {
                const std::uint32_t li = core_start + i;
                const LayerLoraReg* lora_ptr = nullptr;
                if (pass > 0u) {
                    const auto& cs = core_regs[i];
                    RT::LoopedCrossPassMixerNode mx;
                    mx.shape = hidden_key;
                    mx.mix_a_weight_index = cs.mix_a;
                    mx.mix_b_weight_index = cs.mix_b;
                    mx.norm_parameter_index = cs.mix_norm;
                    mx.gate_pair_parameter_index = cs.mix_gates[extra_e];
                    mx.rank = adapter->meta.mixer_rank;
                    const RT::ValueId mx_out = em.value(hidden_size);
                    em.emit(RT::PrimitiveNode{mx}, {layer_input, m_prev}, {mx_out});
                    pg.nodes.back().debug_name = pfx + "L" + std::to_string(li) + ".mixer";
                    layer_input = mx_out;
                    lora_ptr = &cs.lora;
                }
                emit_one_layer(li, final_core_pass, lora_ptr, extra_e, false, pfx);
            }
        }
        const float eff_alpha = options.loop_cd_alpha;
        if (eff_alpha != 0.0f && options.loop_gate != RT::LoopGateMode::Off) {
            RT::LoopedCdHiddenNode cd;
            cd.shape = hidden_key;
            cd.alpha = eff_alpha;
            cd.gate_mode = static_cast<uint32_t>(options.loop_gate);
            cd.think_start_id = adapter->think_start_token_id;
            cd.think_end_id = adapter->think_end_token_id;
            const RT::ValueId cd_out = em.value(hidden_size);
            em.emit(RT::PrimitiveNode{cd}, {layer_input, m_prev}, {cd_out});
            pg.nodes.back().debug_name = "loop_cd_hidden";
            layer_input = cd_out;
        }
        for (std::uint32_t li = core_end; li < num_layers; ++li) {
            const std::uint32_t coda_idx = li - core_end;
            const LayerLoraReg* lora_ptr =
                coda_idx < coda_regs.size() ? &coda_regs[coda_idx] : nullptr;
            emit_one_layer(li, true, lora_ptr, 0u, true, "");
        }
    }

    if (!last_stage) {
        pg.external_outputs.push_back(layer_input);
    } else {
        const MW* lmw = lm_tied ? &weights.embed_tokens : &weights.lm_head;
        const uint64_t global_vocab = config.vocab_size;
        bool vocab_parallel = false;
        uint32_t lm_head_col_offset = 0;
        const bool shardable_encoding =
            lmw->encoding == shelf::weights::MatrixEncoding::Bf16 ||
            lmw->encoding == shelf::weights::MatrixEncoding::Int8W32 ||
            lmw->encoding == shelf::weights::MatrixEncoding::Exl3;
        if (!lm_tied && options.tp != nullptr &&
            options.tp->vocab_parallel_lm_head && shardable_encoding &&
            lmw->partition.has_value()) {
            const auto& part = lmw->partition.value();
            vocab_parallel = part.axis == 0 && part.count == options.tp->tp_size &&
                part.index == options.tp->tp_rank &&
                lmw->rows == options.tp->local_vocab_size &&
                static_cast<uint64_t>(lmw->rows) * part.count == global_vocab;
            if (vocab_parallel) {
                lm_head_col_offset = static_cast<uint32_t>(part.index) * lmw->rows;
            }
        }
        if (!vocab_parallel && lmw->rows != global_vocab) {
            return Status::unsupported(
                "vocab sharded lm_head requires vocab parallel lowering", __FILE__,
                __LINE__);
        }
        const uint32_t out_vocab =
            vocab_parallel ? static_cast<uint32_t>(global_vocab) : lmw->rows;

        ::shelf::qwen_backbone::HybridHeadLowering head;
        head.hidden_features = hidden_size;
        head.eps = eps;
        head.final_norm_param = final_norm_param;
        head.lm_shape = RT::MatrixwiseShapeKey{lmw->rows, lmw->cols};
        head.lm_weight_index = lm_index;
        head.out_vocab = out_vocab;
        const ::shelf::qwen_backbone::HybridHeadOutput hd = ::shelf::qwen_backbone::emit_hybrid_head(em, head, layer_input);
        if (vocab_parallel) {
            pg.nodes[hd.logits_node_index].tp_combine = 1;
            pg.nodes[hd.logits_node_index].tp_combine_local_cols = lmw->rows;
            lowered.weights[lm_index].output_col_offset = lm_head_col_offset;
            lowered.weights[lm_index].output_col_total = out_vocab;
        }
    }

    for (std::size_t t = 0; t < hidden_tap_values.size(); ++t) {
        if (hidden_tap_found[t] == 0) {
            return Status::invalid_state(
                "hidden tap layer was not lowered", __FILE__, __LINE__);
        }
        pg.external_outputs.push_back(hidden_tap_values[t]);
    }

    if (last_stage && options.emit_normed_token_hidden) {
        RT::RmsNormNode token_rms;
        token_rms.shape = hidden_key;
        token_rms.eps = eps;
        token_rms.group_size = hidden_size;
        token_rms.parameter_index = final_norm_param;
        token_rms.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
        RT::ValueId normed_tokens =
            em.unary(RT::PrimitiveNode{token_rms}, layer_input, hidden_size);
        pg.external_outputs.push_back(normed_tokens);
    }

    auto st = RT::validate_primitive_graph(pg);
    if (!st.ok()) return st;

    return lowered;
}

Result<Qwen35LoweredPrimitives> lower_qwen35_mtp_to_primitives(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const EffectiveRopeProfile& rope_profile,
    const shelf::weights::MatrixWeight* lm_head_override) {

    auto mtp_geometry_status = validate_mtp_geometry(config, weights);
    if (!mtp_geometry_status.ok()) return mtp_geometry_status;

    const uint32_t hidden_size = static_cast<uint32_t>(config.hidden_size);
    const uint32_t q_heads = static_cast<uint32_t>(config.num_attention_heads);
    const uint32_t kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    const uint32_t head_dim = static_cast<uint32_t>(config.attention_head_dim);
    const uint32_t intermediate = static_cast<uint32_t>(config.ffn.intermediate_size);
    const uint32_t q_features = q_heads * head_dim;
    const uint32_t kv_features = kv_heads * head_dim;
    const uint32_t q_proj_features = 2u * q_features;

    float eps = config.rms_norm_eps;
    float rope_theta = config.rope_theta;
    float partial = config.partial_rotary_factor;
    if (eps == 0) eps = 1e-6f;
    if (rope_theta == 0) rope_theta = 10000000.0f;
    if (partial == 0) partial = 0.25f;
    const uint32_t rotary_dim = static_cast<uint32_t>((double)head_dim * (double)partial);

    Qwen35LoweredPrimitives lowered;
    RT::PrimitiveGraph& pg = lowered.graph;

    auto add_weight = [&](const MW& w) -> uint32_t {
        lowered.weights.push_back(make_weight_slot(w));
        pg.weight_table.push_back(RT::MatrixwiseShapeKey{w.rows, w.cols});
        return static_cast<uint32_t>(lowered.weights.size() - 1u);
    };
    auto reg_param = [&](const gpu::Tensor& t) -> uint32_t {
        RT::StaticParameterSlot s{};
        s.device_ptr = t.data<void>();
        std::size_t n = 1;
        for (std::size_t i = 0; i < t.ndim(); ++i) n *= t.dim(i);
        s.elements = static_cast<uint32_t>(n);
        s.dtype = t.element_size() == 2 ? RT::ValueDType::BF16 : RT::ValueDType::F32;
        lowered.parameters.push_back(s);
        return static_cast<uint32_t>(lowered.parameters.size() - 1u);
    };

    const uint32_t embed_index = add_weight(weights.embed_tokens);
    const MW* lmw = lm_head_override != nullptr
                        ? lm_head_override
                        : (weights.lm_head_tied ? &weights.embed_tokens : &weights.lm_head);
    const uint32_t lm_index =
        (lm_head_override == nullptr && weights.lm_head_tied) ? embed_index
                                                             : add_weight(*lmw);
    const uint32_t fc_index = add_weight(weights.mtp.fc);

    const auto& lw = weights.mtp.layer;
    const uint32_t q_i = add_weight(lw.attn_q_proj);
    const uint32_t k_i = add_weight(lw.attn_k_proj);
    const uint32_t v_i = add_weight(lw.attn_v_proj);
    const uint32_t o_i = add_weight(lw.attn_o_proj);
    const uint32_t gate_i = add_weight(lw.ffn.gate);
    const uint32_t up_i = add_weight(lw.ffn.up);
    const uint32_t down_i = add_weight(lw.ffn.down);

    const uint32_t p_enorm = reg_param(weights.mtp.pre_fc_norm_embedding_weight);
    const uint32_t p_hnorm = reg_param(weights.mtp.pre_fc_norm_hidden_weight);
    const uint32_t p_inorm = reg_param(lw.input_layernorm_weight);
    const uint32_t p_postnorm = reg_param(lw.post_attention_layernorm_weight);
    const uint32_t p_qnorm = reg_param(lw.attn_q_norm_weight);
    const uint32_t p_knorm = reg_param(lw.attn_k_norm_weight);
    const uint32_t p_finalnorm = reg_param(weights.mtp.final_norm_weight);

    Emitter em{pg};
    const RT::RowwiseShapeKey hidden_key{hidden_size};
    const RT::RowwiseShapeKey concat_key{2u * hidden_size};

    RT::ValueId tokens = em.value(0, RT::ValueDType::I32);
    RT::ValueId hidden_in = em.value(hidden_size);
    pg.external_inputs.push_back(tokens);
    pg.external_inputs.push_back(hidden_in);

    RT::ValueId v_embed = em.value(hidden_size);
    {
        RT::EmbeddingLookupNode n;
        n.vocab_size = weights.embed_tokens.rows;
        n.hidden_size = hidden_size;
        n.weight_shape =
            RT::MatrixwiseShapeKey{weights.embed_tokens.rows, weights.embed_tokens.cols};
        n.weight_index = embed_index;
        em.emit(RT::PrimitiveNode{n}, {tokens}, {v_embed});
    }

    RT::RmsNormNode enorm;
    enorm.shape = hidden_key;
    enorm.eps = eps;
    enorm.group_size = hidden_size;
    enorm.parameter_index = p_enorm;
    enorm.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId v_en = em.unary(RT::PrimitiveNode{enorm}, v_embed, hidden_size);

    RT::RmsNormNode hnorm;
    hnorm.shape = hidden_key;
    hnorm.eps = eps;
    hnorm.group_size = hidden_size;
    hnorm.parameter_index = p_hnorm;
    hnorm.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId v_hn = em.unary(RT::PrimitiveNode{hnorm}, hidden_in, hidden_size);

    RT::ValueId v_cat = em.value(concat_key.features);
    {
        RT::ConcatNode cn;
        cn.shape = concat_key;
        cn.input_shape_a = hidden_key;
        cn.input_shape_b = hidden_key;
        em.emit(RT::PrimitiveNode{cn}, {v_en, v_hn}, {v_cat});
    }

    RT::ValueId x = em.linear(weights.mtp.fc, fc_index, v_cat);

    RT::RmsNormNode input_rms;
    input_rms.shape = hidden_key;
    input_rms.eps = eps;
    input_rms.group_size = hidden_size;
    input_rms.parameter_index = p_inorm;
    input_rms.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId normed = em.unary(RT::PrimitiveNode{input_rms}, x, hidden_size);

    RT::AttentionShapeKey attn_key{q_heads, kv_heads, head_dim, rotary_dim};
    RT::ValueId v_qproj = em.linear(lw.attn_q_proj, q_i, normed);
    RT::ValueId v_k = em.linear(lw.attn_k_proj, k_i, normed);
    RT::ValueId v_v = em.linear(lw.attn_v_proj, v_i, normed);

    RT::ValueId v_q = em.value(q_features);
    RT::ValueId v_gate = em.value(q_features);
    {
        RT::SplitNode sn;
        sn.input_shape = RT::RowwiseShapeKey{q_proj_features};
        sn.output_shape_a = RT::RowwiseShapeKey{q_features};
        sn.output_shape_b = RT::RowwiseShapeKey{q_features};
        sn.split_dim = 1;
        sn.layout = RT::SplitLayout::INTERLEAVED_HEADS;
        sn.head_dim = head_dim;
        em.emit(RT::PrimitiveNode{sn}, {v_qproj}, {v_q, v_gate});
    }

    RT::RmsNormNode q_rms;
    q_rms.shape = RT::RowwiseShapeKey{q_features};
    q_rms.eps = eps;
    q_rms.group_size = head_dim;
    q_rms.parameter_index = p_qnorm;
    q_rms.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId v_qn = em.unary(RT::PrimitiveNode{q_rms}, v_q, q_features, RT::ValueDType::F32);
    RT::ValueId v_qr = em.unary(
        RT::PrimitiveNode{RT::RoPENode{attn_key, rotary_dim, head_dim, rope_theta,
                                       static_cast<float>(rope_profile.attention_factor)}},
        v_qn, q_features);

    RT::RmsNormNode k_rms;
    k_rms.shape = RT::RowwiseShapeKey{kv_features};
    k_rms.eps = eps;
    k_rms.group_size = head_dim;
    k_rms.parameter_index = p_knorm;
    k_rms.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId v_kn = em.unary(RT::PrimitiveNode{k_rms}, v_k, kv_features, RT::ValueDType::F32);
    RT::ValueId v_kr = em.unary(
        RT::PrimitiveNode{RT::RoPENode{attn_key, rotary_dim, head_dim, rope_theta,
                                       static_cast<float>(rope_profile.attention_factor)}},
        v_kn, kv_features);

    const uint32_t mtp_attn_state_index = 0;
    RT::StateId kv_state =
        pg.alloc_state(RT::PrimitiveStateKind::KV_CACHE, mtp_attn_state_index);
    RT::KvAppendNode kan{attn_key, mtp_attn_state_index};
    em.emit(RT::PrimitiveNode{kan}, {v_kr, v_v}, {}, {}, {kv_state});

    RT::ValueId v_ctx = em.value(q_features, RT::ValueDType::F32);
    {
        RT::PagedAttentionNode pan{
            attn_key, head_dim ? 1.0f / sqrtf(static_cast<float>(head_dim)) : 1.0f,
            mtp_attn_state_index};
        auto& pgn = pg.add_node(RT::PrimitiveNode{pan});
        pgn.inputs = {v_qr};
        pgn.outputs = {v_ctx};
        pgn.state_inputs = {kv_state};
    }

    RT::ValueId v_gs = em.unary(
        RT::PrimitiveNode{RT::SigmoidNode{RT::RowwiseShapeKey{q_features}}},
        v_gate, q_features, RT::ValueDType::F32);
    RT::ValueId v_att = em.value(q_features);
    {
        RT::MulNode mn{RT::RowwiseShapeKey{q_features}};
        em.emit(RT::PrimitiveNode{mn}, {v_ctx, v_gs}, {v_att});
    }
    RT::ValueId block_out = em.linear(lw.attn_o_proj, o_i, v_att);

    RT::ValueId attn_residual = em.value(hidden_size);
    {
        RT::ResidualAddNode ra{hidden_key};
        em.emit(RT::PrimitiveNode{ra}, {block_out, x}, {attn_residual});
    }

    RT::RmsNormNode post_rms;
    post_rms.shape = hidden_key;
    post_rms.eps = eps;
    post_rms.group_size = hidden_size;
    post_rms.parameter_index = p_postnorm;
    post_rms.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId post_norm = em.unary(RT::PrimitiveNode{post_rms}, attn_residual, hidden_size);

    RT::ValueId v_mlp_gate = em.linear(lw.ffn.gate, gate_i, post_norm);
    RT::ValueId v_mlp_up = em.linear(lw.ffn.up, up_i, post_norm);
    RT::ValueId v_swiglu = em.value(intermediate);
    {
        RT::SwiGluNode sn{RT::RowwiseShapeKey{intermediate}};
        em.emit(RT::PrimitiveNode{sn}, {v_mlp_gate, v_mlp_up}, {v_swiglu});
    }
    RT::ValueId v_down = em.linear(lw.ffn.down, down_i, v_swiglu);

    RT::ValueId layer_output = em.value(hidden_size);
    {
        RT::ResidualAddNode ra{hidden_key};
        em.emit(RT::PrimitiveNode{ra}, {v_down, attn_residual}, {layer_output});
    }

    if (lmw->rows != config.vocab_size) {
        return Status::unsupported(
            "mtp lowering requires an unsharded lm_head", __FILE__, __LINE__);
    }
    ::shelf::qwen_backbone::HybridHeadLowering head;
    head.hidden_features = hidden_size;
    head.eps = eps;
    head.final_norm_param = p_finalnorm;
    head.lm_shape = RT::MatrixwiseShapeKey{lmw->rows, lmw->cols};
    head.lm_weight_index = lm_index;
    head.out_vocab = lmw->rows;
    head.tail_output_is_normed_hidden = true;
    ::shelf::qwen_backbone::emit_hybrid_head(em, head, layer_output);

    auto st = RT::validate_primitive_graph(pg);
    if (!st.ok()) return st;

    return lowered;
}

}
