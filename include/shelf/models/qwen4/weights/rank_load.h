#pragma once

#include <shelf/core/gpu/staged_upload.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/logical_names.h>
#include <shelf/models/qwen4/weights/weight_load_helpers.h>
#include <shelf/models/qwen4/moe/weights.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/weights/weight_loader.h>

#include <cstdint>
#include <string>

namespace shelf {
namespace qwen4 {

// The rank-load steps every Qwen4 checkpoint contract performs identically. The FFN emit
// differs per contract (EXL3/MXFP4/CPU-MoE vs. block FP8), so the caller loads it; the
// body, head, mixer and per-layer attention / hyper-connection / PLE sequence is shared.

inline Status load_qwen4_embedding(const quantization::bundle::QuantizedModelReader& reader,
                                   gpu::GpuArena& arena, hipStream_t stream,
                                   const weights::WeightLoadOptions& options,
                                   moe::Qwen4MoeRankWeights& out, const char* who) {
    weights::WeightLoadOptions embed_options = options;
    embed_options.pinned_host = &out.pinned_host;
    return load_qwen4_matrix(reader, "model.language_model.embed_tokens.weight", arena,
                             stream, embed_options, out.embed_tokens, who);
}

inline Status load_qwen4_lm_head(const quantization::bundle::QuantizedModelReader& reader,
                                 gpu::GpuArena& arena, hipStream_t stream,
                                 const weights::WeightLoadOptions& options,
                                 bool quantize_int8_w32, moe::Qwen4MoeRankWeights& out,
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
                             Qwen4LayerWeights& out, moe::Qwen4MoeWeights& ffn_out,
                             const char* who, FfnLoader emit_ffn) {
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
    st = emit_ffn(reader, prefix, layer, options, ffn_out);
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

// The resolved fields of a rank-load option struct, independent of either family's option
// type. `tag` is the diagnostic prefix ("Qwen4Exp" / "qwen4moe").
struct Qwen4RankLoadOptions {
    bool load_mtp = false;
    bool mtp_only = false;
    bool mtp_split = false;
    bool quantize_lm_head_int8_w32 = true;
    std::uint32_t tp_rank = 0;
    std::uint32_t ep_size = 1;
    std::uint32_t ep_rank = 0;
    runtime::PipelineStage stage;
    const char* tag = "qwen4";
};

inline Status qwen4_sync_upload(hipStream_t stream, const char* what) {
    const hipError_t error = hipStreamSynchronize(stream);
    if (error == hipSuccess) return Status::make_ok();
    return Status::hip_error(what, hipGetErrorString(error), __FILE__, __LINE__);
}

// The MTP block: the same head/mixer/hyper/attention order for both contracts. The FFN is
// the only difference and stays with the family.
template <typename FfnLoader>
Status load_qwen4_mtp(const quantization::bundle::QuantizedModelReader& reader,
                      gpu::GpuArena& arena, hipStream_t stream,
                      const weights::WeightLoadOptions& options, Qwen4MtpWeights& out,
                      moe::Qwen4MoeWeights& ffn_out, const char* who, FfnLoader emit_ffn) {
    Status st = load_qwen4_matrix(reader, "mtp.fc_hidden.weight", arena, stream, options,
                                  out.fc_hidden, who);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, "mtp.fc_embedding.weight", arena, stream, options,
                           out.fc_embedding, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, "mtp.pre_fc_norm_hidden.weight", arena, stream, options,
                          out.pre_fc_norm_hidden, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, "mtp.pre_fc_norm_embedding.weight", arena, stream,
                          options, out.pre_fc_norm_embedding, who);
    if (!st.ok()) return st;
    st = load_qwen4_mixer(reader, "mtp.hyper_connection_mixer.", arena, stream, options,
                          out.mixer, who);
    if (!st.ok()) return st;

    const std::string prefix = "mtp.layers.0.";
    st = load_qwen4_hyper(reader, prefix + "attn_hyper_connection.", arena, stream, options,
                          out.layer.attn_hyper_connection, who);
    if (!st.ok()) return st;
    st = load_qwen4_hyper(reader, prefix + "mlp_hyper_connection.", arena, stream, options,
                          out.layer.mlp_hyper_connection, who);
    if (!st.ok()) return st;
    st = load_qwen4_attention(reader, prefix, false, arena, stream, options,
                              out.layer.attention, who);
    if (!st.ok()) return st;
    st = emit_ffn(reader, prefix, 0u, options, ffn_out);
    if (!st.ok()) return st;
    out.present = true;
    return Status::make_ok();
}

// One rank's full body: embedding, head, mixer, the layer range and the MTP block, with the
// same sync points for both contracts. `emit_ffn` loads the routed-expert plane.
template <typename FfnLoader>
Status load_qwen4_rank_body(const quantization::bundle::QuantizedModelReader& reader,
                            const Qwen4TextConfig& config,
                            const Qwen4RankLoadOptions& options,
                            const weights::WeightLoadOptions& weight_options,
                            gpu::GpuArena& arena, hipStream_t stream, moe::Qwen4MoeRankWeights& out,
                            FfnLoader emit_ffn) {
    const Qwen4LayerRange range = qwen4_layer_range(config, options.stage);
    gpu::ScopedStagedH2DUploader upload_scope;

    Status st = Status::make_ok();
    if (range.load_embed) {
        st = load_qwen4_embedding(reader, arena, stream, weight_options, out, options.tag);
        if (!st.ok()) return st;
    }
    if (range.load_final) {
        st = load_qwen4_lm_head(reader, arena, stream, weight_options,
                                options.quantize_lm_head_int8_w32, out, options.tag);
        if (!st.ok()) return st;
    }
    if (range.load_final && !options.mtp_only) {
        st = load_qwen4_mixer(reader, "model.language_model.hyper_connection_mixer.", arena,
                              stream, weight_options, out.mixer, options.tag);
        if (!st.ok()) return st;
    }

    if (!options.mtp_only) {
        for (std::size_t layer = range.layer_lo; layer < range.layer_hi; ++layer) {
            st = load_qwen4_layer_body(reader, config, layer, arena, stream, weight_options,
                                       out.layers[layer], out.ffn[layer], options.tag,
                                       emit_ffn);
            if (!st.ok()) return st;
            st = qwen4_sync_upload(stream, "Qwen4 layer upload");
            if (!st.ok()) return st;
        }
    }

    if (options.load_mtp && (options.mtp_split || (options.tp_rank == 0u && options.ep_rank == 0u))) {
        const std::uint32_t mtp_ep_size = options.mtp_split ? options.ep_size : 1u;
        const std::uint32_t mtp_ep_rank = options.mtp_split ? options.ep_rank : 0u;
        (void)mtp_ep_size;
        (void)mtp_ep_rank;
        st = load_qwen4_mtp(reader, arena, stream, weight_options, out.mtp, out.mtp_ffn,
                            options.tag, emit_ffn);
        if (!st.ok()) return st;
        st = qwen4_sync_upload(stream, "Qwen4 MTP upload");
        if (!st.ok()) return st;
    }
    return upload_scope.shutdown();
}

}  // namespace qwen4
}  // namespace shelf
