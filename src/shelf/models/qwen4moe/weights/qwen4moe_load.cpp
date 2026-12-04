#include <shelf/models/qwen4moe/weights/qwen4moe_weights.h>

#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/fp8/fp8_native.h>
#include <shelf/weights/weight_loader.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4moe {
namespace {

namespace qhy = shelf::qwen_hybrid;
namespace qqb = shelf::quantization::bundle;
namespace qqm = shelf::quantization::manifest;

constexpr const char* kLayerFormat = "model.language_model.layers.%zu.";

std::string layer_prefix(std::size_t layer) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), kLayerFormat, layer);
    return buffer;
}

Status copy_async(void* dst, const void* src, std::size_t bytes, hipStream_t stream,
                  const char* what) {
    const hipError_t error = hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, stream);
    if (error != hipSuccess) {
        return Status::hip_error(what, hipGetErrorString(error), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

constexpr std::uint64_t kTensorAlignment = 256u;

gpu::Tensor alloc_u8(std::size_t bytes, std::vector<std::size_t> shape,
                     std::vector<std::size_t> strides, gpu::GpuArena& arena) {
    auto view = arena.allocate_aligned(bytes, kTensorAlignment);
    if (!view.ok()) return {};
    auto tensor = gpu::Tensor::create<std::uint8_t>(view.release(), shape, strides);
    if (!tensor.ok()) return {};
    return tensor.release();
}

gpu::Tensor alloc_tensor_f32(std::vector<std::size_t> shape,
                             std::vector<std::size_t> strides, gpu::GpuArena& arena) {
    std::size_t count = 1;
    for (const std::size_t d : shape) count *= d;
    auto view = arena.allocate_aligned(count * sizeof(float), kTensorAlignment);
    if (!view.ok()) return {};
    auto tensor = gpu::Tensor::create<float>(view.release(), shape, strides);
    if (!tensor.ok()) return {};
    return tensor.release();
}

Status load_matrix(const qqb::QuantizedModelReader& reader, const std::string& name,
                   gpu::GpuArena& arena, hipStream_t stream,
                   const shelf::weights::WeightLoadOptions& options,
                   shelf::weights::MatrixWeight& out) {
    auto matrix = shelf::weights::load_quantized_matrix(reader, name, arena, stream, options);
    if (!matrix.ok()) {
        std::fprintf(stderr, "qwen4moe matrix load %s: %s\n", name.c_str(),
                     matrix.status().message().c_str());
        return matrix.status();
    }
    out = matrix.release();
    return Status::make_ok();
}

Status load_small(const qqb::QuantizedModelReader& reader, const std::string& name,
                  gpu::GpuArena& arena, hipStream_t stream,
                  const shelf::weights::WeightLoadOptions& options, gpu::Tensor& out) {
    auto tensor = shelf::weights::load_quantized_small(reader, name, arena, stream, options);
    if (!tensor.ok()) {
        std::fprintf(stderr, "qwen4moe tensor load %s: %s\n", name.c_str(),
                     tensor.status().message().c_str());
        return tensor.status();
    }
    out = tensor.release();
    return Status::make_ok();
}

std::vector<std::string> hyper_names(const std::string& prefix) {
    return {prefix + "input_mix_weight_down.weight",
            prefix + "input_mix_weight_up.weight",
            prefix + "block_inject_weight.weight",
            prefix + "hc_norm.weight"};
}

std::vector<std::string> attention_names(const std::string& prefix, bool is_gdn) {
    if (is_gdn) {
        return {prefix + "linear_attn.in_proj_qkv.weight",
                prefix + "linear_attn.in_proj_z.weight",
                prefix + "linear_attn.in_proj_a.weight",
                prefix + "linear_attn.in_proj_b.weight",
                prefix + "linear_attn.out_proj.weight",
                prefix + "linear_attn.conv1d.weight",
                prefix + "linear_attn.norm.weight",
                prefix + "linear_attn.A_log",
                prefix + "linear_attn.dt_bias"};
    }
    return {prefix + "self_attn.q_proj.weight",
            prefix + "self_attn.k_proj.weight",
            prefix + "self_attn.v_proj.weight",
            prefix + "self_attn.o_proj.weight",
            prefix + "self_attn.q_norm.weight",
            prefix + "self_attn.k_norm.weight",
            prefix + "self_attn.indexer.index_qk_proj.weight",
            prefix + "self_attn.indexer.q_layernorm.weight",
            prefix + "self_attn.indexer.k_layernorm.weight"};
}

std::vector<std::string> moe_names(const std::string& prefix, std::uint32_t expert_begin,
                                   std::uint32_t local_experts) {
    std::vector<std::string> names = {
        prefix + "mlp.gate.weight",
        prefix + "mlp.shared_expert_gate.weight",
        prefix + "mlp.shared_expert.gate_proj.weight",
        prefix + "mlp.shared_expert.up_proj.weight",
        prefix + "mlp.shared_expert.down_proj.weight",
    };
    names.reserve(names.size() + static_cast<std::size_t>(local_experts) * 3u);
    for (std::uint32_t local = 0; local < local_experts; ++local) {
        const std::uint32_t expert = expert_begin + local;
        const std::string expert_prefix =
            prefix + "mlp.experts." + std::to_string(expert) + ".";
        names.push_back(expert_prefix + "gate_proj.weight");
        names.push_back(expert_prefix + "up_proj.weight");
        names.push_back(expert_prefix + "down_proj.weight");
    }
    return names;
}

std::vector<std::string> ple_names(const std::string& prefix) {
    return {prefix + "ple.key_proj.weight",
            prefix + "ple.value_proj.weight",
            prefix + "ple.conv1d.weight",
            prefix + "ple.norm_key.weight",
            prefix + "ple.norm_query.weight",
            prefix + "ple.norm_conv.weight"};
}

std::vector<std::string> mtp_names(std::uint32_t expert_begin,
                                   std::uint32_t local_experts) {
    std::vector<std::string> names = {
        "mtp.fc_hidden.weight",
        "mtp.fc_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
    };
    const std::string prefix = "mtp.layers.0.";
    const std::vector<std::string> attn_hyper =
        hyper_names(prefix + "attn_hyper_connection.");
    const std::vector<std::string> mlp_hyper =
        hyper_names(prefix + "mlp_hyper_connection.");
    const std::vector<std::string> attention = attention_names(prefix, false);
    names.insert(names.end(), attn_hyper.begin(), attn_hyper.end());
    names.insert(names.end(), mlp_hyper.begin(), mlp_hyper.end());
    names.insert(names.end(), attention.begin(), attention.end());
    const std::vector<std::string> moe = moe_names(prefix, expert_begin, local_experts);
    names.insert(names.end(), moe.begin(), moe.end());
    return names;
}

Status load_hyper(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                  gpu::GpuArena& arena, hipStream_t stream,
                  const shelf::weights::WeightLoadOptions& options,
                  qwen4exp::Qwen4ExpHyperConnectionWeights& out) {
    const std::vector<std::string> names = hyper_names(prefix);
    Status st = load_matrix(reader, names[0], arena, stream, options, out.input_mix_down);
    if (!st.ok()) return st;
    st = load_matrix(reader, names[1], arena, stream, options, out.input_mix_up);
    if (!st.ok()) return st;
    st = load_matrix(reader, names[2], arena, stream, options, out.block_inject);
    if (!st.ok()) return st;
    return load_small(reader, names[3], arena, stream, options, out.hc_norm);
}

Status load_mixer(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                  gpu::GpuArena& arena, hipStream_t stream,
                  const shelf::weights::WeightLoadOptions& options,
                  qwen4exp::Qwen4ExpHyperConnectionWeights& out) {
    Status st = load_matrix(reader, prefix + "input_mix_weight_down.weight", arena, stream,
                            options, out.input_mix_down);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "input_mix_weight_up.weight", arena, stream, options,
                     out.input_mix_up);
    if (!st.ok()) return st;
    return load_small(reader, prefix + "hc_norm.weight", arena, stream, options, out.hc_norm);
}

Status load_attention(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                      bool is_gdn, gpu::GpuArena& arena, hipStream_t stream,
                      const shelf::weights::WeightLoadOptions& options,
                      qwen4exp::Qwen4ExpAttentionWeights& out) {
    out.is_gdn = is_gdn;
    if (is_gdn) {
        Status st = load_matrix(reader, prefix + "linear_attn.in_proj_qkv.weight", arena,
                                stream, options, out.in_proj_qkv);
        if (!st.ok()) return st;
        st = load_matrix(reader, prefix + "linear_attn.in_proj_z.weight", arena, stream,
                         options, out.in_proj_z);
        if (!st.ok()) return st;
        st = load_matrix(reader, prefix + "linear_attn.in_proj_a.weight", arena, stream,
                         options, out.in_proj_a);
        if (!st.ok()) return st;
        st = load_matrix(reader, prefix + "linear_attn.in_proj_b.weight", arena, stream,
                         options, out.in_proj_b);
        if (!st.ok()) return st;
        st = load_matrix(reader, prefix + "linear_attn.out_proj.weight", arena, stream,
                         options, out.out_proj);
        if (!st.ok()) return st;
        st = load_small(reader, prefix + "linear_attn.conv1d.weight", arena, stream, options,
                        out.conv1d);
        if (!st.ok()) return st;
        st = load_small(reader, prefix + "linear_attn.norm.weight", arena, stream, options,
                        out.norm);
        if (!st.ok()) return st;
        st = load_small(reader, prefix + "linear_attn.A_log", arena, stream, options,
                        out.a_log);
        if (!st.ok()) return st;
        return load_small(reader, prefix + "linear_attn.dt_bias", arena, stream, options,
                          out.dt_bias);
    }
    Status st = load_matrix(reader, prefix + "self_attn.q_proj.weight", arena, stream,
                            options, out.q_proj);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "self_attn.k_proj.weight", arena, stream, options,
                     out.k_proj);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "self_attn.v_proj.weight", arena, stream, options,
                     out.v_proj);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "self_attn.o_proj.weight", arena, stream, options,
                     out.o_proj);
    if (!st.ok()) return st;
    st = load_small(reader, prefix + "self_attn.q_norm.weight", arena, stream, options,
                    out.q_norm);
    if (!st.ok()) return st;
    st = load_small(reader, prefix + "self_attn.k_norm.weight", arena, stream, options,
                    out.k_norm);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "self_attn.indexer.index_qk_proj.weight", arena, stream,
                     options, out.index_qk_proj);
    if (!st.ok()) return st;
    st = load_small(reader, prefix + "self_attn.indexer.q_layernorm.weight", arena, stream,
                    options, out.index_q_layernorm);
    if (!st.ok()) return st;
    return load_small(reader, prefix + "self_attn.indexer.k_layernorm.weight", arena, stream,
                      options, out.index_k_layernorm);
}

Status load_ple(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                gpu::GpuArena& arena, hipStream_t stream,
                const shelf::weights::WeightLoadOptions& options,
                qwen4exp::Qwen4ExpPleWeights& out) {
    Status st = load_matrix(reader, prefix + "ple.key_proj.weight", arena, stream, options,
                            out.key_proj);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "ple.value_proj.weight", arena, stream, options,
                     out.value_proj);
    if (!st.ok()) return st;
    st = load_small(reader, prefix + "ple.conv1d.weight", arena, stream, options, out.conv1d);
    if (!st.ok()) return st;
    st = load_small(reader, prefix + "ple.norm_key.weight", arena, stream, options,
                    out.norm_key);
    if (!st.ok()) return st;
    st = load_small(reader, prefix + "ple.norm_query.weight", arena, stream, options,
                    out.norm_query);
    if (!st.ok()) return st;
    st = load_small(reader, prefix + "ple.norm_conv.weight", arena, stream, options,
                    out.norm_conv);
    if (!st.ok()) return st;
    out.present = true;
    return Status::make_ok();
}

Status load_shared_moe(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                       gpu::GpuArena& arena, hipStream_t stream,
                       const shelf::weights::WeightLoadOptions& options,
                       qwen4exp::Qwen4ExpMoeWeights& out) {
    Status st = load_matrix(reader, prefix + "mlp.gate.weight", arena, stream, options,
                            out.router);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "mlp.shared_expert_gate.weight", arena, stream, options,
                     out.shared_gate);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "mlp.shared_expert.gate_proj.weight", arena, stream,
                     options, out.shared_gate_proj);
    if (!st.ok()) return st;
    st = load_matrix(reader, prefix + "mlp.shared_expert.up_proj.weight", arena, stream,
                     options, out.shared_up_proj);
    if (!st.ok()) return st;
    return load_matrix(reader, prefix + "mlp.shared_expert.down_proj.weight", arena, stream,
                       options, out.shared_down_proj);
}

// FP8 E4M3 routed expert plane. Each expert is a rank-2 E4M3 matrix with an F32
// 128x128 block scale grid; gate/up split on N and down splits on K. Every expert is
// preshuffled into the gfx1201 fragment order and stored contiguously in one rank-3
// MatrixWeight.
Result<shelf::weights::MatrixWeight> load_fp8_expert_matrix(
    const qqb::QuantizedModelReader& reader, const std::string& prefix,
    const char* projection, std::uint32_t local_experts, std::uint32_t expert_begin,
    std::uint32_t k, std::uint32_t n, std::uint32_t tp_size, std::uint32_t tp_rank,
    gpu::GpuArena& arena, hipStream_t stream) {
    const bool split_k = std::strcmp(projection, "down_proj") == 0;
    if (tp_size == 0u || tp_rank >= tp_size) {
        return Status::invalid_argument("qwen4moe expert TP size / rank is invalid",
                                        __FILE__, __LINE__);
    }
    if ((split_k ? k : n) % tp_size != 0u) {
        return Status::unsupported(
            "qwen4moe expert TP requires the split dimension to divide by tp_size",
            __FILE__, __LINE__);
    }
    const std::uint32_t local_n = split_k ? n : n / tp_size;
    const std::uint32_t local_k = split_k ? k / tp_size : k;
    const std::uint32_t n_off = split_k ? 0u : tp_rank * local_n;
    const std::uint32_t k_off = split_k ? tp_rank * local_k : 0u;
    if ((local_n % 128u) != 0u || (local_k % 128u) != 0u || n_off % 128u != 0u ||
        k_off % 128u != 0u) {
        return Status::unsupported(
            "qwen4moe expert TP split is not 128-aligned", __FILE__, __LINE__);
    }
    const std::uint32_t scale_n = local_n / 128u;
    const std::uint32_t scale_k = local_k / 128u;
    const std::uint32_t global_scale_n = n / 128u;
    const std::uint32_t global_scale_k = k / 128u;

    shelf::weights::MatrixWeight w;
    w.encoding = shelf::weights::MatrixEncoding::Fp8Finegrained;
    w.rows = local_n;
    w.cols = local_k;
    w.k_padded = local_k;
    w.experts = local_experts;
    w.weight_scale_group = 128u;
    w.preshuffled = true;
    shelf::weights::apply_default_compute_spec(w);

    std::vector<std::uint8_t> canonical_codes;
    std::vector<float> canonical_scales;
    std::uint64_t codes_per_expert = 0;
    std::uint64_t scales_per_expert = 0;

    for (std::uint32_t local = 0; local < local_experts; ++local) {
        const std::uint32_t expert = expert_begin + local;
        const std::string name =
            prefix + "mlp.experts." + std::to_string(expert) + "." + projection + ".weight";
        auto resolved = reader.resolve(name);
        if (!resolved.ok()) return resolved.status();
        const qqb::QuantizedTensorView& value = resolved.value();
        if (value.encoding != qqm::QuantizedEncoding::Fp8) {
            return Status::unsupported(
                ("qwen4moe routed expert is not FP8: " + name).c_str(), __FILE__, __LINE__);
        }
        if (value.logical_shape.size() != 2u ||
            static_cast<std::uint32_t>(value.logical_shape[0]) != n ||
            static_cast<std::uint32_t>(value.logical_shape[1]) != k ||
            static_cast<std::uint32_t>(value.k_padded) != k) {
            return Status::invalid_argument(
                ("qwen4moe expert logical shape differs from the config: " + name).c_str(),
                __FILE__, __LINE__);
        }
        if (value.codes.size != static_cast<std::uint64_t>(n) * k ||
            value.metadata1.size !=
                static_cast<std::uint64_t>(global_scale_n) * global_scale_k *
                    sizeof(float)) {
            return Status::invalid_argument(
                ("qwen4moe expert payload size differs from the geometry: " + name).c_str(),
                __FILE__, __LINE__);
        }

        const auto* src_codes = static_cast<const std::uint8_t*>(value.codes.data);
        const auto* src_scales = static_cast<const float*>(value.metadata1.data);
        const std::uint8_t* local_codes = src_codes;
        canonical_codes.resize(static_cast<std::size_t>(local_n) * local_k);
        if (k_off != 0u || local_k != k) {
            for (std::uint32_t row = 0; row < local_n; ++row) {
                std::memcpy(canonical_codes.data() + static_cast<std::size_t>(row) * local_k,
                            src_codes + static_cast<std::size_t>(n_off + row) * k + k_off,
                            local_k);
            }
            local_codes = canonical_codes.data();
        } else {
            local_codes = src_codes + static_cast<std::size_t>(n_off) * k;
        }

        canonical_scales.resize(static_cast<std::size_t>(scale_n) * scale_k);
        for (std::uint32_t r = 0; r < scale_n; ++r) {
            for (std::uint32_t c = 0; c < scale_k; ++c) {
                canonical_scales[static_cast<std::size_t>(r) * scale_k + c] =
                    src_scales[static_cast<std::size_t>(n_off / 128u + r) *
                                   global_scale_k +
                               (k_off / 128u + c)];
            }
        }

        shelf::quantization::fp8::Fp8BlockCanonicalView cv;
        cv.batch = 1;
        cv.n = local_n;
        cv.padded_k = local_k;
        cv.codes = local_codes;
        cv.codes_bytes = static_cast<std::uint64_t>(local_n) * local_k;
        cv.scales = canonical_scales.data();
        cv.scales_bytes = canonical_scales.size() * sizeof(float);
        cv.scale_n = scale_n;
        cv.scale_k = scale_k;
        cv.scale_block_k = 128;
        if (!cv.validate()) {
            return Status::invalid_argument(
                ("qwen4moe expert canonical payload is invalid: " + name).c_str(),
                __FILE__, __LINE__);
        }
        shelf::quantization::fp8::Fp8NativeHost native;
        if (!shelf::quantization::fp8::preshuffle_fp8_native(cv, native)) {
            return Status::invalid_argument(
                ("qwen4moe expert preshuffle failed: " + name).c_str(), __FILE__, __LINE__);
        }
        if (codes_per_expert == 0u) {
            codes_per_expert = native.codes_bytes;
            scales_per_expert = native.scale_count * sizeof(float);
            w.codes_row_stride_bytes = static_cast<std::uint32_t>(native.codes_row_stride_bytes);
            w.scale_row_stride_bytes = static_cast<std::uint32_t>(scale_k * sizeof(float));
            w.storage_scale_stride_bytes = w.scale_row_stride_bytes;
            w.codes_batch_stride_bytes = codes_per_expert;
            w.scales_batch_stride_bytes = scales_per_expert;
            w.codes = alloc_u8(codes_per_expert * local_experts,
                               {local_experts, static_cast<std::size_t>(codes_per_expert)},
                               {static_cast<std::size_t>(codes_per_expert), 1u}, arena);
            if (w.codes.ndim() == 0) {
                return Status::insufficient_memory(
                    "qwen4moe FP8 expert codes allocation failed", __FILE__, __LINE__);
            }
            w.scales = alloc_tensor_f32(
                {local_experts, static_cast<std::size_t>(native.scale_count)},
                {static_cast<std::size_t>(native.scale_count), 1u}, arena);
            if (w.scales.ndim() == 0) {
                return Status::insufficient_memory(
                    "qwen4moe FP8 expert scales allocation failed", __FILE__, __LINE__);
            }
        } else if (native.codes_bytes != codes_per_expert ||
                   native.scale_count * sizeof(float) != scales_per_expert) {
            return Status::invalid_argument(
                ("qwen4moe expert geometry differs inside one layer: " + name).c_str(),
                __FILE__, __LINE__);
        }
        Status st = copy_async(
            w.codes.data<std::uint8_t>() +
                static_cast<std::size_t>(local) * codes_per_expert,
            native.codes.get(), native.codes_bytes, stream, "qwen4moe expert codes upload");
        if (!st.ok()) return st;
        st = copy_async(
            w.scales.data<std::uint8_t>() + static_cast<std::size_t>(local) * scales_per_expert,
            native.scales.get(), scales_per_expert, stream, "qwen4moe expert scales upload");
        if (!st.ok()) return st;
    }
    return w;
}

Status load_routed_moe(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                       const qwen4_hybrid::Qwen4TextConfig& config,
                       std::uint32_t tp_size, std::uint32_t tp_rank,
                       gpu::GpuArena& arena, hipStream_t stream, MoeWeights& out,
                       std::uint32_t ep_size, std::uint32_t ep_rank) {
    const std::uint32_t global_experts =
        static_cast<std::uint32_t>(config.ffn.num_experts);
    if (ep_size == 0u) ep_size = 1u;
    if (ep_rank >= ep_size || (global_experts % ep_size) != 0u) {
        return Status::unsupported("qwen4moe experts must divide by ep_size", __FILE__,
                                   __LINE__);
    }
    const std::uint32_t local_experts = global_experts / ep_size;
    const std::uint32_t expert_begin = ep_rank * local_experts;
    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t intermediate =
        static_cast<std::uint32_t>(config.ffn.moe_intermediate_size);
    out.experts.global_experts = global_experts;
    out.experts.local_experts = local_experts;
    out.experts.expert_begin = expert_begin;
    // No cold-expert plane in this loader: make the empty plane explicit instead of leaving
    // the MatrixWeight default (one expert).
    out.gate_experts_host = shelf::weights::MatrixWeight{};
    out.up_experts_host = shelf::weights::MatrixWeight{};
    out.down_experts_host = shelf::weights::MatrixWeight{};
    const std::uint32_t local_intermediate = intermediate / tp_size;
    out.gate_experts_host.experts = 0u;
    out.gate_experts_host.rows = local_intermediate;
    out.gate_experts_host.cols = hidden;
    out.gate_experts_host.k_padded = hidden;
    out.up_experts_host.experts = 0u;
    out.up_experts_host.rows = local_intermediate;
    out.up_experts_host.cols = hidden;
    out.up_experts_host.k_padded = hidden;
    out.down_experts_host.experts = 0u;
    out.down_experts_host.rows = hidden;
    out.down_experts_host.cols = local_intermediate;
    out.down_experts_host.k_padded = local_intermediate;

    auto gate = load_fp8_expert_matrix(reader, prefix, "gate_proj", local_experts,
                                       expert_begin, hidden, intermediate, tp_size, tp_rank,
                                       arena, stream);
    if (!gate.ok()) return gate.status();
    out.gate_experts = gate.release();
    auto up = load_fp8_expert_matrix(reader, prefix, "up_proj", local_experts, expert_begin,
                                     hidden, intermediate, tp_size, tp_rank, arena, stream);
    if (!up.ok()) return up.status();
    out.up_experts = up.release();
    auto down = load_fp8_expert_matrix(reader, prefix, "down_proj", local_experts,
                                       expert_begin, intermediate, hidden, tp_size, tp_rank,
                                       arena, stream);
    if (!down.ok()) return down.status();
    out.down_experts = down.release();
    return Status::make_ok();
}

Status load_moe(const qqb::QuantizedModelReader& reader, const std::string& prefix,
                const qwen4_hybrid::Qwen4TextConfig& config, std::uint32_t tp_size,
                std::uint32_t tp_rank, gpu::GpuArena& arena, hipStream_t stream,
                const shelf::weights::WeightLoadOptions& options, MoeWeights& out,
                std::uint32_t ep_size = 0u, std::uint32_t ep_rank = 0u) {
    Status st = load_shared_moe(reader, prefix, arena, stream, options, out);
    if (!st.ok()) return st;
    return load_routed_moe(reader, prefix, config, tp_size, tp_rank, arena, stream, out,
                           ep_size, ep_rank);
}

Status load_mtp(const qqb::QuantizedModelReader& reader,
                const qwen4_hybrid::Qwen4TextConfig& config, gpu::GpuArena& arena,
                hipStream_t stream, const shelf::weights::WeightLoadOptions& options,
                MtpWeights& out, std::uint32_t ep_size, std::uint32_t ep_rank) {
    Status st = load_matrix(reader, "mtp.fc_hidden.weight", arena, stream, options,
                            out.fc_hidden);
    if (!st.ok()) return st;
    st = load_matrix(reader, "mtp.fc_embedding.weight", arena, stream, options,
                     out.fc_embedding);
    if (!st.ok()) return st;
    st = load_small(reader, "mtp.pre_fc_norm_hidden.weight", arena, stream, options,
                    out.pre_fc_norm_hidden);
    if (!st.ok()) return st;
    st = load_small(reader, "mtp.pre_fc_norm_embedding.weight", arena, stream, options,
                    out.pre_fc_norm_embedding);
    if (!st.ok()) return st;
    st = load_mixer(reader, "mtp.hyper_connection_mixer.", arena, stream, options,
                    out.mixer);
    if (!st.ok()) return st;

    const std::string prefix = "mtp.layers.0.";
    st = load_hyper(reader, prefix + "attn_hyper_connection.", arena, stream, options,
                    out.layer.attn_hyper_connection);
    if (!st.ok()) return st;
    st = load_hyper(reader, prefix + "mlp_hyper_connection.", arena, stream, options,
                    out.layer.mlp_hyper_connection);
    if (!st.ok()) return st;
    st = load_attention(reader, prefix, false, arena, stream, options, out.layer.attention);
    if (!st.ok()) return st;
    st = load_moe(reader, prefix, config, 1u, 0u, arena, stream, options, out.layer.mlp,
                  ep_size, ep_rank);
    if (!st.ok()) return st;
    out.present = true;
    return Status::make_ok();
}

Result<shelf::weights::TensorPartitionPlan> build_tp_plan(
    const qwen4_hybrid::Qwen4TextConfig& config, std::uint32_t tp_size,
    std::uint32_t tp_rank, std::uint32_t backbone_tp_size,
    std::uint32_t backbone_tp_rank, bool shard_lm_head, std::uint32_t shard_mtp) {
    if (backbone_tp_size == 0u) {
        backbone_tp_size = tp_size;
        backbone_tp_rank = tp_rank;
    }
    shelf::weights::TensorPartitionPlan plan;
    plan.tp_size = backbone_tp_size;
    plan.tp_rank = backbone_tp_rank;
    if (tp_size != 1u && tp_size != 2u && tp_size != 4u) {
        return Status::unsupported("qwen4moe routed expert TP supports 1, 2 or 4",
                                   __FILE__, __LINE__);
    }
    if (backbone_tp_size != 1u && backbone_tp_size != 2u && backbone_tp_size != 4u) {
        return Status::unsupported("qwen4moe backbone TP supports 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (backbone_tp_size == 1u) return plan;
    auto body_result = qhy::build_hybrid_partition(config, backbone_tp_size, backbone_tp_rank);
    if (!body_result.ok()) return body_result.status();
    const qhy::HybridPartition& body = body_result.value();
    for (std::size_t layer = 0; layer < config.num_hidden_layers; ++layer) {
        Status st = qhy::add_hybrid_layer_partitions(
            plan, body, layer_prefix(layer), qhy::layer_is_gdn(config, layer));
        if (!st.ok()) return st;
    }
    if (shard_mtp) {
        Status st = qhy::add_hybrid_layer_partitions(plan, body, "mtp.layers.0.", false);
        if (!st.ok()) return st;
    }
    if (shard_lm_head) {
        Status st = qhy::add_lm_head_partitions(plan, config, body);
        if (!st.ok()) return st;
    }
    return plan;
}

}  // namespace

qwen4exp::Qwen4ExpTextConfig lowering_config(
    const qwen4_hybrid::Qwen4TextConfig& config) {
    qwen4exp::Qwen4ExpTextConfig out;
    static_cast<qwen_hybrid::QwenHybridConfig&>(out) =
        static_cast<const qwen_hybrid::QwenHybridConfig&>(config);
    out.hc_count = config.hc_count;
    out.hc_lowrank = config.hc_lowrank;
    out.output_gate_type = config.output_gate_type;
    out.image_token_id = config.image_token_id;
    out.video_token_id = config.video_token_id;
    out.ffn.num_experts = config.ffn.num_experts;
    out.ffn.num_experts_per_tok = config.ffn.num_experts_per_tok;
    out.ffn.moe_intermediate_size = config.ffn.moe_intermediate_size;
    out.ffn.shared_expert_intermediate_size = config.ffn.shared_expert_intermediate_size;
    out.ple.layer_ids = config.ple.layer_ids;
    out.ple.embed_dim = config.ple.embed_dim;
    out.ple.ngram_size = config.ple.ngram_size;
    out.ple.heads_per_ngram = config.ple.heads_per_ngram;
    out.ple.ngram_vocab_size_base = config.ple.ngram_vocab_size_base;
    out.ple.make_ngram_vocab_size_divisible_by =
        config.ple.make_ngram_vocab_size_divisible_by;
    out.ple.split_ngram_parts = config.ple.split_ngram_parts;
    out.ple.conv_kernel_size = config.ple.conv_kernel_size;
    out.ple.seed = config.ple.seed;
    out.ple.eos_token_id = config.ple.eos_token_id;
    out.indexer.n_heads = config.indexer.n_heads;
    out.indexer.kv_heads = config.indexer.kv_heads;
    out.indexer.head_dim = config.indexer.head_dim;
    out.indexer.budget = config.indexer.budget;
    out.indexer.compress_ratio = config.indexer.compress_ratio;
    return out;
}

std::vector<std::string> rank_logical_names(
    const qwen4_hybrid::Qwen4TextConfig& config, std::uint32_t, std::uint32_t,
    bool load_mtp, bool mtp_only, const qwen_hybrid::PipelineStage& stage,
    std::uint32_t ep_size, std::uint32_t ep_rank, bool mtp_split) {
    const bool stage_load = stage.enabled;
    const bool load_embed = !stage_load || stage.first();
    const bool load_final = !stage_load || stage.last(config.num_hidden_layers);
    std::vector<std::string> names;
    if (load_embed) names.push_back("model.language_model.embed_tokens.weight");
    if (load_final) names.push_back("model.language_model.lm_head.weight");
    if (load_final && !mtp_only) {
        names.push_back(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
        names.push_back(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
        names.push_back("model.language_model.hyper_connection_mixer.hc_norm.weight");
    }
    if (ep_size == 0u) ep_size = 1u;
    const std::uint32_t local_experts =
        static_cast<std::uint32_t>(config.ffn.num_experts) / ep_size;
    const std::uint32_t expert_begin = ep_rank * local_experts;
    const std::uint32_t mtp_expert_begin = mtp_split ? expert_begin : 0u;
    const std::uint32_t mtp_experts =
        mtp_split ? local_experts : static_cast<std::uint32_t>(config.ffn.num_experts);
    if (mtp_only) {
        if (load_mtp) {
            const std::vector<std::string> mtp = mtp_names(mtp_expert_begin, mtp_experts);
            names.insert(names.end(), mtp.begin(), mtp.end());
        }
        return names;
    }
    const std::size_t layer_lo = stage_load ? stage.layer_lo() : 0u;
    const std::size_t layer_hi = stage_load ? stage.layer_hi() : config.num_hidden_layers;
    for (std::size_t layer = layer_lo; layer < layer_hi; ++layer) {
        const std::string prefix = layer_prefix(layer);
        const std::vector<std::string> hc_attn =
            hyper_names(prefix + "attn_hyper_connection.");
        const std::vector<std::string> hc_mlp =
            hyper_names(prefix + "mlp_hyper_connection.");
        names.insert(names.end(), hc_attn.begin(), hc_attn.end());
        names.insert(names.end(), hc_mlp.begin(), hc_mlp.end());
        const std::vector<std::string> attn =
            attention_names(prefix, qhy::layer_is_gdn(config, layer));
        names.insert(names.end(), attn.begin(), attn.end());
        const std::vector<std::string> moe = moe_names(prefix, expert_begin, local_experts);
        names.insert(names.end(), moe.begin(), moe.end());
        if (config.layer_has_ple(layer)) {
            const std::vector<std::string> ple = ple_names(prefix);
            names.insert(names.end(), ple.begin(), ple.end());
        }
    }
    if (load_mtp) {
        const std::vector<std::string> mtp = mtp_names(mtp_expert_begin, mtp_experts);
        names.insert(names.end(), mtp.begin(), mtp.end());
    }
    return names;
}

Result<RankWeights> load_rank(const std::string& model_dir, gpu::GpuArena& arena,
                              hipStream_t stream, const LoadOptions& options) {
    auto config_result = qwen4_hybrid::read_qwen4_text_config(model_dir);
    if (!config_result.ok()) return config_result.status();
    const qwen4_hybrid::Qwen4TextConfig& config = config_result.value();

    if (options.tp_size != 1u && options.tp_size != 2u && options.tp_size != 4u) {
        return Status::unsupported("qwen4moe load supports tp_size 1, 2 or 4", __FILE__,
                                   __LINE__);
    }
    if (options.tp_rank >= options.tp_size) {
        return Status::invalid_argument("qwen4moe tp_rank out of range", __FILE__, __LINE__);
    }
    if (options.stage.enabled && options.tp_size > 1u) {
        return Status::unsupported(
            "a pipeline stage of a qwen4moe expert-axis rank is not wired", __FILE__,
            __LINE__);
    }

    const std::uint32_t ep_size = options.ep_size == 0u ? 1u : options.ep_size;
    const std::uint32_t backbone_tp_size =
        options.backbone_tp_size != 0u ? options.backbone_tp_size : options.tp_size;
    const std::uint32_t backbone_tp_rank =
        options.backbone_tp_size != 0u ? options.backbone_tp_rank : options.tp_rank;

    // The base checkpoint replicates the BF16 lm_head; sharding it is optional and not
    // required for the initial 4-GPU target.
    auto plan_result = build_tp_plan(config, options.tp_size, options.tp_rank,
                                     backbone_tp_size, backbone_tp_rank, false,
                                     options.mtp_split ? 1u : 0u);
    if (!plan_result.ok()) return plan_result.status();
    const shelf::weights::TensorPartitionPlan& plan = plan_result.value();

    const std::vector<std::string> names = rank_logical_names(
        config, options.tp_size, options.tp_rank, options.load_mtp, options.mtp_only,
        options.stage, ep_size, options.ep_rank, options.mtp_split);
    auto reader_result = qhy::open_quantized_model_reader(
        model_dir, names, options.verify_quantized_payload_crc);
    if (!reader_result.ok()) return reader_result.status();
    const qqb::QuantizedModelReader reader = reader_result.release();

    shelf::weights::WeightLoadOptions weight_options;
    weight_options.partition_plan = &plan;

    RankWeights out;
    out.layers.resize(config.num_hidden_layers);
    const bool load_embed = !options.stage.enabled || options.stage.first();
    const bool load_final =
        !options.stage.enabled || options.stage.last(config.num_hidden_layers);

    shelf::weights::WeightLoadOptions embed_options = weight_options;
    embed_options.pinned_host = &out.pinned_host;

    Status st = Status::make_ok();
    if (load_embed) {
        st = load_matrix(reader, "model.language_model.embed_tokens.weight", arena, stream,
                         embed_options, out.embed_tokens);
        if (!st.ok()) return st;
    }
    if (load_final) {
        shelf::weights::WeightLoadOptions head_options = weight_options;
        head_options.quantize_int8_w32 = options.quantize_lm_head_int8_w32;
        st = load_matrix(reader, "model.language_model.lm_head.weight", arena, stream,
                         head_options, out.lm_head);
        if (!st.ok()) return st;
    }
    if (load_final && !options.mtp_only) {
        st = load_mixer(reader, "model.language_model.hyper_connection_mixer.", arena,
                        stream, weight_options, out.mixer);
        if (!st.ok()) return st;
    }

    if (!options.mtp_only) {
        const std::size_t layer_lo = options.stage.enabled ? options.stage.layer_lo() : 0u;
        const std::size_t layer_hi =
            options.stage.enabled ? options.stage.layer_hi() : config.num_hidden_layers;
        for (std::size_t layer = layer_lo; layer < layer_hi; ++layer) {
            const std::string prefix = layer_prefix(layer);
            LayerWeights& weights = out.layers[layer];
            st = load_hyper(reader, prefix + "attn_hyper_connection.", arena, stream,
                            weight_options, weights.attn_hyper_connection);
            if (!st.ok()) return st;
            st = load_hyper(reader, prefix + "mlp_hyper_connection.", arena, stream,
                            weight_options, weights.mlp_hyper_connection);
            if (!st.ok()) return st;
            st = load_attention(reader, prefix, qhy::layer_is_gdn(config, layer), arena,
                                stream, weight_options, weights.attention);
            if (!st.ok()) return st;
            st = load_moe(reader, prefix, config, options.tp_size, options.tp_rank, arena,
                          stream, weight_options, weights.mlp, ep_size, options.ep_rank);
            if (!st.ok()) return st;
            if (config.layer_has_ple(layer)) {
                st = load_ple(reader, prefix, arena, stream, weight_options, weights.ple);
                if (!st.ok()) return st;
            }
            const hipError_t sync_error = hipStreamSynchronize(stream);
            if (sync_error != hipSuccess) {
                return Status::hip_error("qwen4moe layer upload",
                                         hipGetErrorString(sync_error), __FILE__,
                                         __LINE__);
            }
        }
    }

    if (options.load_mtp && (options.mtp_split || options.tp_rank == 0u)) {
        const std::uint32_t mtp_ep_size = options.mtp_split ? ep_size : 1u;
        const std::uint32_t mtp_ep_rank = options.mtp_split ? options.ep_rank : 0u;
        st = load_mtp(reader, config, arena, stream, weight_options, out.mtp, mtp_ep_size,
                      mtp_ep_rank);
        if (!st.ok()) return st;
        const hipError_t sync_error = hipStreamSynchronize(stream);
        if (sync_error != hipSuccess) {
            return Status::hip_error("qwen4moe MTP upload", hipGetErrorString(sync_error),
                                     __FILE__, __LINE__);
        }
    }
    return out;
}

namespace {

Status expect_matrix(const shelf::weights::MatrixWeight& w, std::uint32_t rows,
                     std::uint32_t cols, const char* what) {
    if (w.rows != rows || w.cols != cols || w.k_padded != cols) {
        return Status::invalid_argument(
            (std::string("qwen4moe weight geometry mismatch: ") + what).c_str(), __FILE__,
            __LINE__);
    }
    if (w.encoding == shelf::weights::MatrixEncoding::Bf16 ||
        w.encoding == shelf::weights::MatrixEncoding::Int8W32 ||
        w.encoding == shelf::weights::MatrixEncoding::Fp8Finegrained ||
        w.encoding == shelf::weights::MatrixEncoding::Fp8PerChannel ||
        w.encoding == shelf::weights::MatrixEncoding::Mxfp4 ||
        w.encoding == shelf::weights::MatrixEncoding::Exl3) {
        return Status::make_ok();
    }
    return Status::invalid_argument(
        (std::string("qwen4moe weight encoding is invalid: ") + what).c_str(), __FILE__,
        __LINE__);
}

Status expect_tensor_1d(const gpu::Tensor& t, std::size_t size, const char* what) {
    if (t.ndim() != 1u || t.dim(0) != size) {
        return Status::invalid_argument(
            (std::string("qwen4moe tensor is not [size]: ") + what).c_str(), __FILE__,
            __LINE__);
    }
    return Status::make_ok();
}

Status expect_conv(const gpu::Tensor& t, std::size_t features, std::size_t kernel,
                   const char* what) {
    if (t.ndim() != 3u || t.dim(0) != features || t.dim(1) != 1u || t.dim(2) != kernel) {
        return Status::invalid_argument(
            (std::string("qwen4moe depthwise conv is not [features,1,kernel]: ") + what)
                .c_str(),
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status expect_hyper(const qwen4exp::Qwen4ExpHyperConnectionWeights& hc,
                    std::uint32_t hidden, std::uint32_t hc_count, std::uint32_t lowrank,
                    const char* what) {
    const std::uint32_t width = hc_count * hidden;
    Status st = expect_matrix(hc.input_mix_down, lowrank, width, what);
    if (!st.ok()) return st;
    st = expect_matrix(hc.input_mix_up, width, lowrank, what);
    if (!st.ok()) return st;
    st = expect_matrix(hc.block_inject, hc_count, width, what);
    if (!st.ok()) return st;
    return expect_tensor_1d(hc.hc_norm, width, what);
}

Status expect_experts(const shelf::weights::MatrixWeight& w, std::uint32_t experts,
                      std::uint32_t rows, std::uint32_t cols, const char* what) {
    if (w.experts != experts || w.rows != rows || w.cols != cols || w.k_padded != cols ||
        w.encoding != shelf::weights::MatrixEncoding::Fp8Finegrained || !w.preshuffled ||
        w.weight_scale_group != 128u || w.codes.ndim() == 0 || w.scales.ndim() == 0 ||
        w.codes.dim(0) != experts || w.scales.dim(0) != experts) {
        return Status::invalid_argument(
            (std::string("qwen4moe FP8 expert plane mismatch: ") + what).c_str(), __FILE__,
            __LINE__);
    }
    if (w.codes_batch_stride_bytes != static_cast<std::uint64_t>(rows) * cols ||
        w.scale_row_stride_bytes != (cols >> 7) * sizeof(float) ||
        w.scales_batch_stride_bytes !=
            static_cast<std::uint64_t>(rows >> 7) * w.scale_row_stride_bytes) {
        return Status::invalid_argument(
            (std::string("qwen4moe FP8 expert strides mismatch: ") + what).c_str(),
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

Status validate_rank(const RankWeights& weights,
                     const qwen4_hybrid::Qwen4TextConfig& config,
                     std::uint32_t tp_size, std::uint32_t tp_rank,
                     std::uint32_t ep_size, std::uint32_t ep_rank,
                     std::uint32_t expert_tp_size) {
    if (ep_size == 0u) {
        ep_size = 1u;
        ep_rank = 0u;
    }
    if (expert_tp_size == 0u) expert_tp_size = tp_size;
    if (tp_size == 0u || tp_size > 4u || tp_rank >= tp_size) {
        return Status::invalid_argument("qwen4moe validation tp geometry is invalid",
                                        __FILE__, __LINE__);
    }
    if (ep_size == 0u || ep_size > 4u || ep_rank >= ep_size ||
        (config.ffn.num_experts % ep_size) != 0u) {
        return Status::invalid_argument("qwen4moe validation ep geometry is invalid",
                                        __FILE__, __LINE__);
    }
    if (expert_tp_size == 0u || expert_tp_size > 4u ||
        (config.ffn.moe_intermediate_size % expert_tp_size) != 0u) {
        return Status::unsupported("qwen4moe expert TP geometry is invalid", __FILE__,
                                   __LINE__);
    }
    if (weights.layers.size() != config.num_hidden_layers) {
        return Status::invalid_argument("qwen4moe layer count mismatch", __FILE__,
                                        __LINE__);
    }
    auto body_result = qhy::build_hybrid_partition(config, tp_size, tp_rank);
    if (!body_result.ok()) return body_result.status();
    const qhy::HybridPartition& body = body_result.value();

    const std::uint32_t hidden = static_cast<std::uint32_t>(config.hidden_size);
    const std::uint32_t stream_width =
        static_cast<std::uint32_t>(config.hc_count * config.hidden_size);
    const std::uint32_t lowrank = static_cast<std::uint32_t>(config.hc_lowrank);
    const std::uint32_t local_experts =
        static_cast<std::uint32_t>(config.ffn.num_experts) / ep_size;
    const std::uint32_t expert_intermediate =
        static_cast<std::uint32_t>(config.ffn.moe_intermediate_size);
    const std::uint32_t local_expert_intermediate =
        expert_intermediate / expert_tp_size;
    const std::uint32_t shared_intermediate =
        static_cast<std::uint32_t>(config.ffn.shared_expert_intermediate_size);
    const std::uint32_t index_width =
        static_cast<std::uint32_t>((config.indexer.n_heads + config.indexer.kv_heads) *
                                   config.indexer.head_dim);

    Status st = expect_matrix(weights.lm_head, static_cast<std::uint32_t>(config.vocab_size),
                              hidden, "lm_head");
    if (!st.ok()) return st;
    if (weights.embed_tokens.rows != config.vocab_size ||
        weights.embed_tokens.cols != hidden) {
        return Status::invalid_argument("qwen4moe embedding shape mismatch", __FILE__,
                                        __LINE__);
    }
    st = expect_matrix(weights.mixer.input_mix_down, lowrank, stream_width, "mixer down");
    if (!st.ok()) return st;
    st = expect_matrix(weights.mixer.input_mix_up, stream_width, lowrank, "mixer up");
    if (!st.ok()) return st;
    st = expect_tensor_1d(weights.mixer.hc_norm, stream_width, "mixer norm");
    if (!st.ok()) return st;

    for (std::size_t layer = 0; layer < weights.layers.size(); ++layer) {
        const qwen4exp::Qwen4ExpLayerWeights& w = weights.layers[layer];
        st = expect_hyper(w.attn_hyper_connection, hidden, static_cast<std::uint32_t>(config.hc_count),
                          lowrank, "attn hyper");
        if (!st.ok()) return st;
        st = expect_hyper(w.mlp_hyper_connection, hidden, static_cast<std::uint32_t>(config.hc_count),
                          lowrank, "mlp hyper");
        if (!st.ok()) return st;
        if (w.attention.is_gdn) {
            const std::uint32_t conv =
                2u * static_cast<std::uint32_t>(body.local_gdn_key_features) +
                static_cast<std::uint32_t>(body.local_gdn_value_features);
            st = expect_matrix(w.attention.in_proj_qkv, conv, hidden, "gdn qkv");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.in_proj_z,
                               static_cast<std::uint32_t>(body.local_gdn_value_features),
                               hidden, "gdn z");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.in_proj_b,
                               static_cast<std::uint32_t>(body.local_gdn_value_heads),
                               hidden, "gdn b");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.in_proj_a,
                               static_cast<std::uint32_t>(body.local_gdn_value_heads),
                               hidden, "gdn a");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.out_proj, hidden,
                               static_cast<std::uint32_t>(body.local_gdn_value_features),
                               "gdn out");
            if (!st.ok()) return st;
            st = expect_conv(w.attention.conv1d, conv,
                             static_cast<std::size_t>(config.linear_conv_kernel_dim),
                             "gdn conv");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.norm,
                                  static_cast<std::uint32_t>(config.linear_value_head_dim),
                                  "gdn norm");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.a_log,
                                  static_cast<std::uint32_t>(body.local_gdn_value_heads),
                                  "gdn a_log");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.dt_bias,
                                  static_cast<std::uint32_t>(body.local_gdn_value_heads),
                                  "gdn dt_bias");
            if (!st.ok()) return st;
        } else {
            const std::uint32_t local_q =
                static_cast<std::uint32_t>(body.local_query_features);
            const std::uint32_t local_kv =
                static_cast<std::uint32_t>(body.local_key_value_features);
            st = expect_matrix(w.attention.q_proj, 2u * local_q, hidden, "qwen4 q");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.k_proj, local_kv, hidden, "qwen4 k");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.v_proj, local_kv, hidden, "qwen4 v");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.o_proj, hidden, local_q, "qwen4 o");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.q_norm,
                                  static_cast<std::uint32_t>(config.attention_head_dim),
                                  "qwen4 q norm");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.k_norm,
                                  static_cast<std::uint32_t>(config.attention_head_dim),
                                  "qwen4 k norm");
            if (!st.ok()) return st;
            st = expect_matrix(w.attention.index_qk_proj, index_width, hidden,
                               "qwen4 index qk");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.index_q_layernorm,
                                  static_cast<std::uint32_t>(config.indexer.head_dim),
                                  "qwen4 index q norm");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.attention.index_k_layernorm,
                                  static_cast<std::uint32_t>(config.indexer.head_dim),
                                  "qwen4 index k norm");
            if (!st.ok()) return st;
        }

        st = expect_matrix(w.mlp.router,
                           static_cast<std::uint32_t>(config.ffn.num_experts), hidden,
                           "router");
        if (!st.ok()) return st;
        st = expect_matrix(w.mlp.shared_gate, 1u, hidden, "shared gate");
        if (!st.ok()) return st;
        st = expect_matrix(w.mlp.shared_gate_proj, shared_intermediate, hidden,
                           "shared gate_proj");
        if (!st.ok()) return st;
        st = expect_matrix(w.mlp.shared_up_proj, shared_intermediate, hidden,
                           "shared up_proj");
        if (!st.ok()) return st;
        st = expect_matrix(w.mlp.shared_down_proj, hidden, shared_intermediate,
                           "shared down_proj");
        if (!st.ok()) return st;
        st = expect_experts(w.mlp.gate_experts, local_experts, local_expert_intermediate,
                            hidden, "gate experts");
        if (!st.ok()) return st;
        st = expect_experts(w.mlp.up_experts, local_experts, local_expert_intermediate,
                            hidden, "up experts");
        if (!st.ok()) return st;
        st = expect_experts(w.mlp.down_experts, local_experts, hidden,
                            local_expert_intermediate, "down experts");
        if (!st.ok()) return st;

        if (w.ple.present) {
            st = expect_matrix(w.ple.key_proj, stream_width,
                               static_cast<std::uint32_t>(config.ple.embed_dim),
                               "ple key_proj");
            if (!st.ok()) return st;
            st = expect_matrix(w.ple.value_proj, hidden,
                               static_cast<std::uint32_t>(config.ple.embed_dim),
                               "ple value_proj");
            if (!st.ok()) return st;
            st = expect_conv(w.ple.conv1d, stream_width,
                             static_cast<std::size_t>(config.ple.conv_kernel_size),
                             "ple conv");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.ple.norm_key, stream_width, "ple norm_key");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.ple.norm_query, stream_width, "ple norm_query");
            if (!st.ok()) return st;
            st = expect_tensor_1d(w.ple.norm_conv, stream_width, "ple norm_conv");
            if (!st.ok()) return st;
        }
    }

    if (weights.mtp.present) {
        st = expect_matrix(weights.mtp.fc_hidden, hidden, hidden, "mtp fc_hidden");
        if (!st.ok()) return st;
        st = expect_matrix(weights.mtp.fc_embedding, hidden, hidden, "mtp fc_embedding");
        if (!st.ok()) return st;
        st = expect_tensor_1d(weights.mtp.pre_fc_norm_hidden, stream_width,
                              "mtp pre norm hidden");
        if (!st.ok()) return st;
        st = expect_tensor_1d(weights.mtp.pre_fc_norm_embedding, hidden,
                              "mtp pre norm embedding");
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}  // namespace qwen4moe
}  // namespace shelf
