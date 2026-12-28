#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/weights/dense_ffn_weights.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/model_load_options.h>
#include <shelf/weights/pinned_host_arena.h>
#include <shelf/weights/weight_loader.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf {
namespace qwen35 {

struct Qwen35LayerWeights {
    bool is_gdn = false;

    gpu::Tensor input_layernorm_weight;
    gpu::Tensor post_attention_layernorm_weight;

    shelf::weights::MatrixWeight attn_q_proj;
    shelf::weights::MatrixWeight attn_k_proj;
    shelf::weights::MatrixWeight attn_v_proj;
    shelf::weights::MatrixWeight attn_o_proj;
    gpu::Tensor attn_q_norm_weight;
    gpu::Tensor attn_k_norm_weight;

    shelf::weights::MatrixWeight attn_in_proj_a;
    shelf::weights::MatrixWeight attn_in_proj_b;
    shelf::weights::MatrixWeight attn_in_proj_qkv;
    shelf::weights::MatrixWeight attn_in_proj_z;
    gpu::Tensor attn_conv1d_weight;
    shelf::weights::MatrixWeight attn_out_proj;
    gpu::Tensor attn_norm_weight;
    gpu::Tensor attn_dt_bias;
    gpu::Tensor attn_A_log;

    DenseFfnWeights ffn;
};

struct Qwen35MtpWeights {
    bool present = false;

    gpu::Tensor pre_fc_norm_embedding_weight;
    gpu::Tensor pre_fc_norm_hidden_weight;
    gpu::Tensor final_norm_weight;

    shelf::weights::MatrixWeight fc;
    Qwen35LayerWeights layer;
};

struct Qwen35ModelWeights {
    shelf::weights::MatrixWeight embed_tokens;
    shelf::weights::PinnedHostArena pinned_host;
    gpu::Tensor final_norm_weight;

    shelf::weights::MatrixWeight lm_head;
    bool lm_head_tied = true;

    std::vector<Qwen35LayerWeights> layers;

    Qwen35MtpWeights mtp;
};

inline bool layer_uses_exl3_linear(const Qwen35LayerWeights& layer) noexcept {
    const shelf::weights::MatrixWeight* projections[] = {
        &layer.attn_q_proj, &layer.attn_k_proj, &layer.attn_v_proj,
        &layer.attn_o_proj, &layer.attn_in_proj_a, &layer.attn_in_proj_b,
        &layer.attn_in_proj_qkv, &layer.attn_in_proj_z, &layer.attn_out_proj};
    for (const shelf::weights::MatrixWeight* w : projections) {
        if (w->encoding == shelf::weights::MatrixEncoding::Exl3 ||
            w->encoding == shelf::weights::MatrixEncoding::Srd) return true;
    }
    return false;
}

inline void note_layer_exl3_linear(const Qwen35LayerWeights& layer,
                                   shelf::weights::Exl3LinearShape& shape) noexcept {
    const shelf::weights::MatrixWeight* projections[] = {
        &layer.attn_q_proj, &layer.attn_k_proj, &layer.attn_v_proj,
        &layer.attn_o_proj, &layer.attn_in_proj_a, &layer.attn_in_proj_b,
        &layer.attn_in_proj_qkv, &layer.attn_in_proj_z, &layer.attn_out_proj};
    for (const shelf::weights::MatrixWeight* w : projections) {
        shelf::weights::note_exl3_linear(*w, shape);
    }
}

inline bool uses_exl3_linear(const Qwen35ModelWeights& weights) noexcept {
    auto is_rotated = [](shelf::weights::MatrixEncoding enc) noexcept {
        return enc == shelf::weights::MatrixEncoding::Exl3 ||
               enc == shelf::weights::MatrixEncoding::Srd;
    };
    if (is_rotated(weights.lm_head.encoding)) return true;
    if (weights.mtp.present && is_rotated(weights.mtp.fc.encoding))
        return true;
    if (weights.mtp.present &&
        (layer_uses_exl3_linear(weights.mtp.layer) ||
         ffn_uses_exl3_linear(weights.mtp.layer.ffn)))
        return true;
    for (const Qwen35LayerWeights& layer : weights.layers) {
        if (layer_uses_exl3_linear(layer) ||
            ffn_uses_exl3_linear(layer.ffn))
            return true;
    }
    return false;
}

inline shelf::weights::Exl3LinearShape exl3_linear_shape(
    const Qwen35ModelWeights& weights) noexcept {
    shelf::weights::Exl3LinearShape shape;
    for (const Qwen35LayerWeights& layer : weights.layers) {
        note_layer_exl3_linear(layer, shape);
        note_ffn_exl3_linear(layer.ffn, shape);
    }
    if (weights.mtp.present) {
        shelf::weights::note_exl3_linear(weights.mtp.fc, shape);
        note_layer_exl3_linear(weights.mtp.layer, shape);
        note_ffn_exl3_linear(weights.mtp.layer.ffn, shape);
    }
    shelf::weights::note_exl3_int8_decode_accum(
        weights.lm_head_tied ? weights.embed_tokens : weights.lm_head, shape);
    return shape;
}

struct Qwen35LoadOptions : shelf::weights::ModelLoadOptions {
    Qwen35LoadOptions() = default;
    Qwen35LoadOptions(const shelf::weights::ModelLoadOptions& base)
        : shelf::weights::ModelLoadOptions(base) {}

    bool load_mtp_layers = false;
    bool vocab_parallel_lm_head = true;
};

std::string layer_tensor_prefix(std::size_t layer);
std::vector<std::string> hf_layer_body_names(const std::string& prefix, bool is_gdn);
Result<shelf::quantization::bundle::QuantizedModelReader> open_qwen35_quantized_model_reader(
    const std::string& model_dir,
    const std::vector<std::string>& logical_names,
    bool verify_payload_crc);

Result<Qwen35ModelWeights> load_qwen35_weights_from_safetensors(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const Qwen35LoadOptions& options = {});

Result<Qwen35ModelWeights> load_qwen35_weights_from_quantized_safetensors(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const Qwen35LoadOptions& options = {});

Result<Qwen35ModelWeights> load_qwen35_weights_tensor_parallel_rank(
    const std::string& model_dir,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const Qwen35LoadOptions& options = {});

}
}
