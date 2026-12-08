#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/logical_names.h>
#include <shelf/models/qwen4/model/weights.h>
#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/weights/weight_loader.h>

#include <cstdio>
#include <cstdlib>
#include <string>

namespace shelf {
namespace qwen4 {

// Loading one Qwen4 checkpoint tensor. Both checkpoint contracts address the same
// logical names and weight types, so the read/decode step is shared; `who` is only the
// diagnostic tag the caller wants in the error line.

inline Status load_qwen4_matrix(const quantization::bundle::QuantizedModelReader& reader,
                                const std::string& name, gpu::GpuArena& arena,
                                hipStream_t stream,
                                const weights::WeightLoadOptions& options,
                                weights::MatrixWeight& out, const char* who) {
    auto matrix =
        shelf::weights::load_quantized_matrix(reader, name, arena, stream, options);
    if (!matrix.ok()) {
        std::fprintf(stderr, "%s matrix load %s: %s\n", who, name.c_str(),
                     matrix.status().message().c_str());
        return matrix.status();
    }
    out = matrix.release();
    return Status::make_ok();
}

inline Status load_qwen4_small(const quantization::bundle::QuantizedModelReader& reader,
                               const std::string& name, gpu::GpuArena& arena,
                               hipStream_t stream,
                               const weights::WeightLoadOptions& options,
                               gpu::Tensor& out, const char* who) {
    auto tensor =
        shelf::weights::load_quantized_small(reader, name, arena, stream, options);
    if (!tensor.ok()) {
        std::fprintf(stderr, "%s tensor load %s: %s\n", who, name.c_str(),
                     tensor.status().message().c_str());
        return tensor.status();
    }
    out = tensor.release();
    return Status::make_ok();
}

inline bool qwen4_hc_keep_fp16() noexcept {
    const char* env = std::getenv("SHELF_HC_KEEP_FP16");
    return env != nullptr && env[0] != '\0' && env[0] != '0';
}

inline Status load_qwen4_hc_matrix(const quantization::bundle::QuantizedModelReader& reader,
                                   const std::string& name, bool is_main_model,
                                   gpu::GpuArena& arena, hipStream_t stream,
                                   const weights::WeightLoadOptions& options,
                                   weights::MatrixWeight& out, const char* who) {
    weights::WeightLoadOptions hc_opts = options;
    hc_opts.quantize_int8_w32 = is_main_model && !qwen4_hc_keep_fp16();
    if (!hc_opts.quantize_int8_w32) {
        return load_qwen4_matrix(reader, name, arena, stream, hc_opts, out, who);
    }
    hc_opts.allow_int8_w32_k32 = true;
    Status st = load_qwen4_matrix(reader, name, arena, stream, hc_opts, out, who);
    if (st.ok()) out.prefill_w8a8 = out.encoding == weights::MatrixEncoding::Int8W32;
    return st;
}

inline Status load_qwen4_hyper(const quantization::bundle::QuantizedModelReader& reader,
                               const std::string& prefix, gpu::GpuArena& arena,
                               hipStream_t stream,
                               const weights::WeightLoadOptions& options,
                               Qwen4HyperConnectionWeights& out, const char* who) {
    const bool is_main_model = prefix.rfind("model.language_model.", 0) == 0;
    const std::vector<std::string> names = hyper_names(prefix);
    Status st = load_qwen4_hc_matrix(reader, names[0], is_main_model, arena, stream, options,
                                     out.input_mix_down, who);
    if (!st.ok()) return st;
    st = load_qwen4_hc_matrix(reader, names[1], is_main_model, arena, stream, options,
                              out.input_mix_up, who);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, names[2], arena, stream, options, out.block_inject,
                           who);
    if (!st.ok()) return st;
    return load_qwen4_small(reader, names[3], arena, stream, options, out.hc_norm, who);
}

inline Status load_qwen4_mixer(const quantization::bundle::QuantizedModelReader& reader,
                               const std::string& prefix, gpu::GpuArena& arena,
                               hipStream_t stream,
                               const weights::WeightLoadOptions& options,
                               Qwen4HyperConnectionWeights& out, const char* who) {
    const bool is_main_model = prefix.rfind("model.language_model.", 0) == 0;
    Status st = load_qwen4_hc_matrix(reader, prefix + "input_mix_weight_down.weight",
                                     is_main_model, arena, stream, options,
                                     out.input_mix_down, who);
    if (!st.ok()) return st;
    st = load_qwen4_hc_matrix(reader, prefix + "input_mix_weight_up.weight", is_main_model,
                              arena, stream, options, out.input_mix_up, who);
    if (!st.ok()) return st;
    return load_qwen4_small(reader, prefix + "hc_norm.weight", arena, stream, options,
                            out.hc_norm, who);
}

inline Status load_qwen4_attention(const quantization::bundle::QuantizedModelReader& reader,
                                   const std::string& prefix, bool is_gdn,
                                   gpu::GpuArena& arena, hipStream_t stream,
                                   const weights::WeightLoadOptions& options,
                                   Qwen4AttentionWeights& out, const char* who) {
    out.is_gdn = is_gdn;
    if (is_gdn) {
        Status st = load_qwen4_matrix(reader, prefix + "linear_attn.in_proj_qkv.weight",
                                      arena, stream, options, out.in_proj_qkv, who);
        if (!st.ok()) return st;
        st = load_qwen4_matrix(reader, prefix + "linear_attn.in_proj_z.weight", arena,
                               stream, options, out.in_proj_z, who);
        if (!st.ok()) return st;
        st = load_qwen4_matrix(reader, prefix + "linear_attn.in_proj_a.weight", arena,
                               stream, options, out.in_proj_a, who);
        if (!st.ok()) return st;
        st = load_qwen4_matrix(reader, prefix + "linear_attn.in_proj_b.weight", arena,
                               stream, options, out.in_proj_b, who);
        if (!st.ok()) return st;
        st = load_qwen4_matrix(reader, prefix + "linear_attn.out_proj.weight", arena,
                               stream, options, out.out_proj, who);
        if (!st.ok()) return st;
        st = load_qwen4_small(reader, prefix + "linear_attn.conv1d.weight", arena, stream,
                              options, out.conv1d, who);
        if (!st.ok()) return st;
        st = load_qwen4_small(reader, prefix + "linear_attn.norm.weight", arena, stream,
                              options, out.norm, who);
        if (!st.ok()) return st;
        st = load_qwen4_small(reader, prefix + "linear_attn.A_log", arena, stream, options,
                              out.a_log, who);
        if (!st.ok()) return st;
        return load_qwen4_small(reader, prefix + "linear_attn.dt_bias", arena, stream,
                                options, out.dt_bias, who);
    }

    Status st = load_qwen4_matrix(reader, prefix + "self_attn.q_proj.weight", arena,
                                  stream, options, out.q_proj, who);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, prefix + "self_attn.k_proj.weight", arena, stream,
                           options, out.k_proj, who);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, prefix + "self_attn.v_proj.weight", arena, stream,
                           options, out.v_proj, who);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, prefix + "self_attn.o_proj.weight", arena, stream,
                           options, out.o_proj, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, prefix + "self_attn.q_norm.weight", arena, stream,
                          options, out.q_norm, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, prefix + "self_attn.k_norm.weight", arena, stream,
                          options, out.k_norm, who);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, prefix + "self_attn.indexer.index_qk_proj.weight", arena,
                           stream, options, out.index_qk_proj, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, prefix + "self_attn.indexer.q_layernorm.weight", arena,
                          stream, options, out.index_q_layernorm, who);
    if (!st.ok()) return st;
    return load_qwen4_small(reader, prefix + "self_attn.indexer.k_layernorm.weight", arena,
                            stream, options, out.index_k_layernorm, who);
}

inline Status load_qwen4_ple(const quantization::bundle::QuantizedModelReader& reader,
                             const std::string& prefix, gpu::GpuArena& arena,
                             hipStream_t stream,
                             const weights::WeightLoadOptions& options,
                             Qwen4PleWeights& out, const char* who) {
    Status st = load_qwen4_matrix(reader, prefix + "ple.key_proj.weight", arena, stream,
                                  options, out.key_proj, who);
    if (!st.ok()) return st;
    st = load_qwen4_matrix(reader, prefix + "ple.value_proj.weight", arena, stream, options,
                           out.value_proj, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, prefix + "ple.conv1d.weight", arena, stream, options,
                          out.conv1d, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, prefix + "ple.norm_key.weight", arena, stream, options,
                          out.norm_key, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, prefix + "ple.norm_query.weight", arena, stream, options,
                          out.norm_query, who);
    if (!st.ok()) return st;
    st = load_qwen4_small(reader, prefix + "ple.norm_conv.weight", arena, stream, options,
                          out.norm_conv, who);
    if (!st.ok()) return st;
    out.present = true;
    return Status::make_ok();
}

}  // namespace qwen4
}  // namespace shelf
