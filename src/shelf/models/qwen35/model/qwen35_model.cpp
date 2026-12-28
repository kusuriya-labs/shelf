#include <shelf/models/qwen35/model/qwen35_model.h>

#include <cstddef>
#include <iterator>
#include <string>
#include <utility>

namespace shelf::qwen35 {

namespace {

using shelf::weights::MatrixWeight;

std::size_t full_rows(const MatrixWeight& w) {
    if (w.partition && w.partition->axis == 0 && w.partition->count > 1u)
        return static_cast<std::size_t>(w.rows) * w.partition->count;
    return w.rows;
}

std::size_t full_cols(const MatrixWeight& w) {
    if (w.partition && w.partition->axis == 1 && w.partition->count > 1u)
        return static_cast<std::size_t>(w.cols) * w.partition->count;
    return w.cols;
}

const void* payload(const MatrixWeight& w) {
    if (w.host_resident) {
        return w.host_codes != nullptr ? w.host_codes : w.host_payload;
    }
    if (w.encoding == shelf::weights::MatrixEncoding::Bf16) return w.bf16.data();
    if (w.codes.ndim() != 0) return w.codes.data();
    if (w.srd_dense_codes.ndim() != 0) return w.srd_dense_codes.data();
    return w.bf16.data();
}

bool vector_of_width(const gpu::Tensor& t, std::size_t width) {
    return t.ndim() == 1 && static_cast<std::size_t>(t.dim(0)) == width;
}

bool loaded_vector(const gpu::Tensor& t) {
    return t.ndim() >= 1;
}

bool loaded_matrix(const MatrixWeight& w) {
    return w.rows != 0 && w.cols != 0;
}

Status fail(const char* tag, const std::string& what) {
    return Status::invalid_argument((std::string(tag) + ": " + what).c_str(), __FILE__,
                                    __LINE__);
}

Status check_matrix_shape(const MatrixWeight& w, std::size_t rows, std::size_t cols,
                          const char* tag) {
    if (w.rows == 0 || w.cols == 0) return fail(tag, "weight is not loaded");
    if (rows != 0 && (full_rows(w) != rows || full_cols(w) != cols))
        return fail(tag, "shape is not [rows, cols] for the model");
    return Status::make_ok();
}

Status validate_model_level(const Qwen35ModelWeights& model,
                            const Qwen35TextConfig& config) {
    if (model.embed_tokens.rows == 0 || model.embed_tokens.cols == 0)
        return Status::invalid_argument("Qwen35Model: embed_tokens is not loaded", __FILE__,
                                        __LINE__);
    if (full_rows(model.embed_tokens) != config.vocab_size)
        return Status::invalid_argument("Qwen35Model: embed_tokens vocab size mismatch",
                                        __FILE__, __LINE__);
    if (model.embed_tokens.cols != config.hidden_size)
        return Status::invalid_argument("Qwen35Model: embed_tokens hidden size mismatch",
                                        __FILE__, __LINE__);

    if (model.lm_head.rows == 0 || model.lm_head.cols == 0)
        return Status::invalid_argument("Qwen35Model: lm_head is not loaded", __FILE__, __LINE__);
    if (full_rows(model.lm_head) != config.vocab_size)
        return Status::invalid_argument("Qwen35Model: lm_head vocab size mismatch", __FILE__,
                                        __LINE__);
    if (!vector_of_width(model.final_norm_weight, config.hidden_size))
        return Status::invalid_argument("Qwen35Model: final_norm_weight is not [hidden]",
                                        __FILE__, __LINE__);
    if (model.lm_head_tied != (payload(model.lm_head) == payload(model.embed_tokens)))
        return Status::invalid_argument("Qwen35Model: lm_head_tied disagrees with lm_head storage",
                                        __FILE__, __LINE__);
    return Status::make_ok();
}

Status validate_layer_body(const Qwen35LayerWeights& layer,
                           std::size_t hidden,
                           bool is_gdn,
                           const char* tag) {
    if (!vector_of_width(layer.input_layernorm_weight, hidden))
        return fail(tag, "input_layernorm is not [hidden]");
    if (!vector_of_width(layer.post_attention_layernorm_weight, hidden))
        return fail(tag, "post_attention_layernorm is not [hidden]");

    if (is_gdn) {
        if (!loaded_matrix(layer.attn_in_proj_a) || !loaded_matrix(layer.attn_in_proj_b) ||
            !loaded_matrix(layer.attn_in_proj_qkv) || !loaded_matrix(layer.attn_in_proj_z))
            return fail(tag, "linear_attn in_proj is not loaded");
        if (!loaded_matrix(layer.attn_out_proj)) return fail(tag, "linear_attn.out_proj");
        if (!loaded_vector(layer.attn_conv1d_weight)) return fail(tag, "linear_attn.conv1d");
        if (!loaded_vector(layer.attn_norm_weight)) return fail(tag, "linear_attn.norm");
        if (!loaded_vector(layer.attn_dt_bias)) return fail(tag, "linear_attn.dt_bias");
        if (!loaded_vector(layer.attn_A_log)) return fail(tag, "linear_attn.A_log");
        if (layer.attn_q_proj.rows != 0)
            return fail(tag, "a gdn layer carries self_attn weights");
    } else {
        if (!loaded_matrix(layer.attn_q_proj) || !loaded_matrix(layer.attn_k_proj) ||
            !loaded_matrix(layer.attn_v_proj) || !loaded_matrix(layer.attn_o_proj))
            return fail(tag, "self_attn projection is not loaded");
        if (!loaded_vector(layer.attn_q_norm_weight)) return fail(tag, "self_attn.q_norm");
        if (!loaded_vector(layer.attn_k_norm_weight)) return fail(tag, "self_attn.k_norm");
        if (layer.attn_in_proj_a.rows != 0)
            return fail(tag, "a full attention layer carries linear_attn weights");
    }
    return Status::make_ok();
}

Status validate_dense_ffn_weights(const DenseFfnWeights& ffn, std::size_t hidden,
                                  std::size_t intermediate) {
    Status st = check_matrix_shape(ffn.gate, intermediate, hidden, "qwen35 ffn.gate_proj");
    if (!st.ok()) return st;
    st = check_matrix_shape(ffn.up, intermediate, hidden, "qwen35 ffn.up_proj");
    if (!st.ok()) return st;
    st = check_matrix_shape(ffn.down, hidden, intermediate, "qwen35 ffn.down_proj");
    if (!st.ok()) return st;
    return Status::make_ok();
}

}

Status validate_qwen35_weights(
    const Qwen35ModelWeights& weights,
    const Qwen35TextConfig& config)
{
    if (config.ffn.intermediate_size == 0) {
        return Status::invalid_argument(
            "Qwen35Model: intermediate_size is required",
            __FILE__, __LINE__);
    }

    const std::uint32_t num_layers =
        static_cast<std::uint32_t>(config.num_hidden_layers);
    if (weights.layers.size() != config.num_hidden_layers) {
        return Status::invalid_argument("Qwen35Model: layer count mismatch",
                                        __FILE__, __LINE__);
    }

    Status st = validate_model_level(weights, config);
    if (!st.ok()) return st;

    const std::size_t hidden = config.hidden_size;
    const std::size_t inter = config.ffn.intermediate_size;
    for (std::uint32_t layer = 0u; layer < num_layers; ++layer) {
        const bool is_gdn = layer_is_gdn(config, layer);
        if (weights.layers[layer].is_gdn != is_gdn) {
            return Status::invalid_argument("Qwen35Model: unexpected layer topology", __FILE__,
                                            __LINE__);
        }
        st = validate_layer_body(weights.layers[layer], hidden, is_gdn, "qwen35 layer body");
        if (!st.ok()) return st;
        st = validate_dense_ffn_weights(weights.layers[layer].ffn, hidden, inter);
        if (!st.ok()) return st;
    }

    if (!weights.mtp.present) return Status::make_ok();

    st = validate_layer_body(weights.mtp.layer, hidden, false, "qwen35 mtp layer");
    if (!st.ok()) return st;
    st = validate_dense_ffn_weights(weights.mtp.layer.ffn, hidden, inter);
    if (!st.ok()) return st;
    if (weights.mtp.fc.rows == 0 || weights.mtp.fc.cols == 0) {
        return Status::invalid_argument("qwen35 mtp: fc is not loaded", __FILE__, __LINE__);
    }
    const gpu::Tensor mtp_norms[] = {
        weights.mtp.pre_fc_norm_embedding_weight,
        weights.mtp.pre_fc_norm_hidden_weight,
        weights.mtp.final_norm_weight,
    };
    for (const gpu::Tensor& t : mtp_norms) {
        if (t.ndim() != 1 || static_cast<std::size_t>(t.dim(0)) != hidden) {
            return Status::invalid_argument("qwen35 mtp: a norm is not [hidden]",
                                            __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Result<Qwen35Model> Qwen35Model::load_from_safetensors(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const Qwen35LoadOptions& options)
{
    auto config_result = read_qwen35_text_config(model_dir);
    if (!config_result.ok()) {
        return config_result.status();
    }
    Qwen35TextConfig text_config = config_result.release();

    auto weights_result =
        load_qwen35_weights_from_safetensors(model_dir, arena, stream, options);
    if (!weights_result.ok()) {
        return weights_result.status();
    }
    Qwen35ModelWeights weights = weights_result.release();

    auto validation = validate_qwen35_weights(weights, text_config);
    if (!validation.ok()) {
        return validation;
    }

    return Qwen35Model(std::move(weights), text_config);
}

Result<Qwen35Model> Qwen35Model::load_tensor_parallel_from_safetensors(
    const std::string& model_dir,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const Qwen35LoadOptions& options)
{
    auto config_result = read_qwen35_text_config(model_dir);
    if (!config_result.ok()) {
        return config_result.status();
    }
    Qwen35TextConfig text_config = config_result.release();

    auto weights_result = load_qwen35_weights_tensor_parallel_rank(
        model_dir, tp_size, tp_rank, arena, stream, options);
    if (!weights_result.ok()) {
        return weights_result.status();
    }
    Qwen35ModelWeights weights = weights_result.release();

    auto validation = validate_qwen35_weights(weights, text_config);
    if (!validation.ok()) {
        return validation;
    }

    return Qwen35Model(std::move(weights), text_config);
}

Result<Qwen35Model> Qwen35Model::adopt(
    Qwen35ModelWeights&& weights,
    Qwen35TextConfig text_config)
{
    auto validation = validate_qwen35_weights(weights, text_config);
    if (!validation.ok()) {
        return validation;
    }
    return Qwen35Model(std::move(weights), text_config);
}

Qwen35Model::Qwen35Model(
    Qwen35ModelWeights&& weights,
    Qwen35TextConfig text_config)
    : weights_(std::move(weights)),
      text_config_(std::move(text_config))
{
}

}
