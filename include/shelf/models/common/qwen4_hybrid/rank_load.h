#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen4_hybrid/config.h>
#include <shelf/models/common/qwen4_hybrid/logical_names.h>
#include <shelf/models/common/qwen4_hybrid/weight_load_helpers.h>
#include <shelf/models/common/qwen4_hybrid/weights.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/weights/weight_loader.h>

#include <cstdint>
#include <string>

namespace shelf {
namespace qwen4_hybrid {

// The rank-load steps every Qwen4 checkpoint contract performs identically. The FFN emit
// differs per contract (EXL3/MXFP4/CPU-MoE vs. block FP8), so the caller loads it; the
// body, head, mixer and per-layer attention / hyper-connection / PLE sequence is shared.

inline Status load_qwen4_embedding(const quantization::bundle::QuantizedModelReader& reader,
                                   gpu::GpuArena& arena, hipStream_t stream,
                                   const weights::WeightLoadOptions& options,
                                   Qwen4RankWeights& out, const char* who) {
    weights::WeightLoadOptions embed_options = options;
    embed_options.pinned_host = &out.pinned_host;
    return load_qwen4_matrix(reader, "model.language_model.embed_tokens.weight", arena,
                             stream, embed_options, out.embed_tokens, who);
}

inline Status load_qwen4_lm_head(const quantization::bundle::QuantizedModelReader& reader,
                                 gpu::GpuArena& arena, hipStream_t stream,
                                 const weights::WeightLoadOptions& options,
                                 bool quantize_int8_w32, Qwen4RankWeights& out,
                                 const char* who) {
    weights::WeightLoadOptions head_options = options;
    head_options.quantize_int8_w32 = quantize_int8_w32;
    return load_qwen4_matrix(reader, "model.language_model.lm_head.weight", arena, stream,
                             head_options, out.lm_head, who);
}

// The per-layer body shared by both contracts: the two hyper-connection sites, the GDN or
// full attention, and the PLE weights when the layer has them. The FFN stays with the
// family; `emit_ffn` is called between attention and PLE in the original order.
template <typename FfnLoader>
Status load_qwen4_layer_body(const quantization::bundle::QuantizedModelReader& reader,
                             const Qwen4TextConfig& config, std::size_t layer,
                             gpu::GpuArena& arena, hipStream_t stream,
                             const weights::WeightLoadOptions& options,
                             Qwen4LayerWeights& out, const char* who, FfnLoader emit_ffn) {
    const std::string prefix = layer_prefix(layer);
    Status st = load_qwen4_hyper(reader, prefix + "attn_hyper_connection.", arena, stream,
                                 options, out.attn_hyper_connection, who);
    if (!st.ok()) return st;
    st = load_qwen4_hyper(reader, prefix + "mlp_hyper_connection.", arena, stream, options,
                          out.mlp_hyper_connection, who);
    if (!st.ok()) return st;
    st = load_qwen4_attention(reader, prefix, qwen_hybrid::layer_is_gdn(config, layer),
                              arena, stream, options, out.attention, who);
    if (!st.ok()) return st;
    st = emit_ffn(reader, prefix, options, out.mlp);
    if (!st.ok()) return st;
    if (config.layer_has_ple(layer)) {
        st = load_qwen4_ple(reader, prefix, arena, stream, options, out.ple, who);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

struct Qwen4LayerRange {
    std::size_t layer_lo = 0;
    std::size_t layer_hi = 0;
    bool load_embed = true;
    bool load_final = true;
};

inline Qwen4LayerRange qwen4_layer_range(const Qwen4TextConfig& config,
                                         const runtime::PipelineStage& stage) {
    Qwen4LayerRange range;
    if (stage.enabled) {
        range.layer_lo = stage.layer_lo();
        range.layer_hi = stage.layer_hi();
        range.load_embed = stage.first();
        range.load_final = stage.last(config.num_hidden_layers);
    } else {
        range.layer_hi = config.num_hidden_layers;
    }
    return range;
}

}  // namespace qwen4_hybrid
}  // namespace shelf
