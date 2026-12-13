#include <shelf/models/qwen4/clef/clef_head_weights.h>

#include <shelf/io/safetensors_reader.h>

#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace shelf::qwen4::clef {
namespace {

inline constexpr std::size_t kClefTensorAlign = 256u;

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

float bf16_to_f32_host(bf16_t v) noexcept {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

bool all_bf16_finite(const bf16_t* data, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        if ((data[i].data & 0x7F80u) == 0x7F80u) return false;
    }
    return true;
}

Status validate_and_map_bf16(
    const io::SafetensorsReader& reader,
    const std::string& name,
    const std::vector<std::size_t>& expected_shape,
    const bf16_t*& out_ptr,
    std::size_t& out_count) {
    auto spec_res = reader.tensor_spec(name);
    if (!spec_res.ok()) {
        return Status::invalid_argument(
            ("missing joint_head tensor: " + name).c_str(), __FILE__, __LINE__);
    }
    const io::StTensorSpec& spec = spec_res.value();
    if (spec.dtype != io::SType::BF16 || spec.shape != expected_shape) {
        return Status::invalid_argument(
            ("joint_head tensor dtype or shape mismatch: " + name).c_str(), __FILE__, __LINE__);
    }
    std::size_t count = 1u;
    for (const std::size_t dim : expected_shape) count *= dim;
    std::size_t bytes = 0u;
    auto data_res = reader.tensor_data(name, bytes);
    if (!data_res.ok()) return data_res.status();
    if (bytes != count * sizeof(bf16_t)) {
        return Status::invalid_argument(
            ("joint_head tensor byte size mismatch: " + name).c_str(), __FILE__, __LINE__);
    }
    const auto* ptr = static_cast<const bf16_t*>(data_res.value());
    if (!all_bf16_finite(ptr, count)) {
        return Status::invalid_argument(
            ("non-finite value in joint_head tensor: " + name).c_str(), __FILE__, __LINE__);
    }
    out_ptr = ptr;
    out_count = count;
    return Status::make_ok();
}

Status read_host_bf16(
    const io::SafetensorsReader& reader,
    const std::string& name,
    const std::vector<std::size_t>& expected_shape,
    std::vector<bf16_t>& dst) {
    const bf16_t* ptr = nullptr;
    std::size_t count = 0u;
    Status st = validate_and_map_bf16(reader, name, expected_shape, ptr, count);
    if (!st.ok()) return st;
    dst.assign(ptr, ptr + count);
    return Status::make_ok();
}

Status read_scalar_f32(
    const io::SafetensorsReader& reader,
    const std::string& name,
    float& out) {
    const bf16_t* ptr = nullptr;
    std::size_t count = 0u;
    Status st = validate_and_map_bf16(reader, name, {}, ptr, count);
    if (!st.ok()) return st;
    out = bf16_to_f32_host(ptr[0]);
    return Status::make_ok();
}

Status upload_gpu_bf16(
    const io::SafetensorsReader& reader,
    const std::string& name,
    const std::vector<std::size_t>& expected_shape,
    gpu::GpuArena& arena,
    hipStream_t stream,
    gpu::Tensor& dst,
    std::size_t& total_bytes) {
    const bf16_t* ptr = nullptr;
    std::size_t count = 0u;
    Status st = validate_and_map_bf16(reader, name, expected_shape, ptr, count);
    if (!st.ok()) return st;
    const std::size_t bytes = count * sizeof(bf16_t);
    auto view_res = arena.allocate_aligned(bytes, kClefTensorAlign);
    if (!view_res.ok()) return view_res.status();
    std::vector<std::size_t> strides(expected_shape.size(), 1u);
    for (std::size_t i = expected_shape.size(); i > 1u; --i) {
        strides[i - 2u] = strides[i - 1u] * expected_shape[i - 1u];
    }
    auto tensor_res = gpu::Tensor::create<bf16_t>(view_res.release(), expected_shape, strides);
    if (!tensor_res.ok()) return tensor_res.status();
    dst = tensor_res.release();
    const hipError_t herr = hipMemcpyAsync(
        dst.data<void>(), ptr, bytes, hipMemcpyHostToDevice, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("clef weight upload", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    total_bytes += align_up(bytes, kClefTensorAlign);
    return Status::make_ok();
}

}

std::size_t clef_head_expected_tensor_count(const ClefHeadConfig& config) noexcept {
    return 22u + static_cast<std::size_t>(config.routing_layers) * 14u +
           static_cast<std::size_t>(config.layers) * 18u;
}

std::size_t clef_head_weights_bytes(const ClefHeadConfig& config) noexcept {
    const std::size_t e = config.hidden_size;
    const std::size_t w = config.width;
    const std::size_t f = config.feedforward;
    auto add = [](std::size_t elems) noexcept {
        return align_up(elems * sizeof(bf16_t), kClefTensorAlign);
    };
    std::size_t bytes = 0u;
    bytes += 2u * add(e);
    bytes += 6u * add(w * e);
    bytes += add(kClefTypeCount * w);
    const std::size_t ev_bytes =
        6u * add(w) + add(3u * w * w) + add(3u * w) + add(w * w) + add(w) +
        add(f * w) + add(f) + add(w * f) + add(w);
    bytes += static_cast<std::size_t>(config.routing_layers) * ev_bytes;
    bytes += 2u * add(w);
    const std::size_t dec_bytes =
        6u * add(w) + 2u * (add(3u * w * w) + add(3u * w) + add(w * w) + add(w)) +
        add(f * w) + add(f) + add(w * f) + add(w);
    bytes += static_cast<std::size_t>(config.layers) * dec_bytes;
    bytes += 4u * add(w);
    bytes += add(w * 4u * w) + add(w) + add(w) + add(1u);
    return bytes;
}

Result<ClefHeadHostWeights> load_clef_head_host_weights(
    const std::string& model_dir,
    std::uint32_t expected_hidden_size) {
    const std::filesystem::path dir(model_dir);
    auto cfg_res = load_clef_head_config((dir / "joint_head_config.json").string());
    if (!cfg_res.ok()) return cfg_res.status();
    const ClefHeadConfig cfg = cfg_res.value();
    if (expected_hidden_size != 0u && cfg.hidden_size != expected_hidden_size) {
        return Status::invalid_argument(
            "joint_head_config.json hidden_size does not match backbone", __FILE__, __LINE__);
    }
    auto reader_res = io::SafetensorsReader::open((dir / "joint_head.safetensors").string());
    if (!reader_res.ok()) return reader_res.status();
    const io::SafetensorsReader reader = reader_res.release();
    auto list_res = reader.list_tensors();
    if (!list_res.ok()) return list_res.status();
    const std::size_t expected_count = clef_head_expected_tensor_count(cfg);
    if (list_res.value().size() != expected_count) {
        return Status::invalid_argument(
            "joint_head.safetensors tensor count mismatch", __FILE__, __LINE__);
    }

    const std::size_t e = cfg.hidden_size;
    const std::size_t w = cfg.width;
    const std::size_t f = cfg.feedforward;

    ClefHeadHostWeights out;
    out.config = cfg;

    auto read_norm = [&](const std::string& prefix, std::size_t dim, ClefNormHost& n) {
        Status st = read_host_bf16(reader, prefix + ".weight", {dim}, n.weight);
        if (!st.ok()) return st;
        return read_host_bf16(reader, prefix + ".bias", {dim}, n.bias);
    };
    auto read_lin = [&](const std::string& w_name, const std::string& b_name,
                        std::size_t rows, std::size_t cols, ClefLinearHost& lin) {
        Status st = read_host_bf16(reader, w_name, {rows, cols}, lin.weight);
        if (!st.ok()) return st;
        return read_host_bf16(reader, b_name, {rows}, lin.bias);
    };

    Status st = read_norm("hidden_norm", e, out.hidden_norm);
    if (!st.ok()) return st;
    st = read_host_bf16(reader, "memory_projection.weight", {w, e}, out.memory_projection);
    if (!st.ok()) return st;
    st = read_host_bf16(reader, "question_projection.weight", {w, e}, out.question_projection);
    if (!st.ok()) return st;
    st = read_host_bf16(reader, "option_question_projection.weight", {w, e},
                        out.option_question_projection);
    if (!st.ok()) return st;
    st = read_host_bf16(reader, "global_projection.weight", {w, e}, out.global_projection);
    if (!st.ok()) return st;
    st = read_host_bf16(reader, "option_context_projection.weight", {w, e},
                        out.option_context_projection);
    if (!st.ok()) return st;
    st = read_host_bf16(reader, "option_lexical_projection.weight", {w, e},
                        out.option_lexical_projection);
    if (!st.ok()) return st;
    st = read_host_bf16(reader, "type_embedding.weight", {kClefTypeCount, w}, out.type_embedding);
    if (!st.ok()) return st;

    out.evidence_layers.resize(cfg.routing_layers);
    for (std::uint32_t i = 0; i < cfg.routing_layers; ++i) {
        const std::string p = "evidence_layers." + std::to_string(i);
        ClefEvidenceLayerHost& el = out.evidence_layers[i];
        st = read_norm(p + ".query_norm", w, el.query_norm);
        if (!st.ok()) return st;
        st = read_norm(p + ".memory_norm", w, el.memory_norm);
        if (!st.ok()) return st;
        st = read_lin(p + ".attention.in_proj_weight", p + ".attention.in_proj_bias",
                      3u * w, w, el.attn_in_proj);
        if (!st.ok()) return st;
        st = read_lin(p + ".attention.out_proj.weight", p + ".attention.out_proj.bias",
                      w, w, el.attn_out_proj);
        if (!st.ok()) return st;
        st = read_norm(p + ".feedforward_norm", w, el.ff_norm);
        if (!st.ok()) return st;
        st = read_lin(p + ".feedforward.0.weight", p + ".feedforward.0.bias", f, w, el.ff_0);
        if (!st.ok()) return st;
        st = read_lin(p + ".feedforward.3.weight", p + ".feedforward.3.bias", w, f, el.ff_3);
        if (!st.ok()) return st;
    }

    st = read_norm("option_summary_norm", w, out.option_summary_norm);
    if (!st.ok()) return st;

    out.layers.resize(cfg.layers);
    for (std::uint32_t i = 0; i < cfg.layers; ++i) {
        const std::string p = "layers." + std::to_string(i);
        ClefDecoderLayerHost& dl = out.layers[i];
        st = read_norm(p + ".norm1", w, dl.norm1);
        if (!st.ok()) return st;
        st = read_lin(p + ".self_attn.in_proj_weight", p + ".self_attn.in_proj_bias",
                      3u * w, w, dl.self_attn_in_proj);
        if (!st.ok()) return st;
        st = read_lin(p + ".self_attn.out_proj.weight", p + ".self_attn.out_proj.bias",
                      w, w, dl.self_attn_out_proj);
        if (!st.ok()) return st;
        st = read_norm(p + ".norm2", w, dl.norm2);
        if (!st.ok()) return st;
        st = read_lin(p + ".multihead_attn.in_proj_weight", p + ".multihead_attn.in_proj_bias",
                      3u * w, w, dl.cross_attn_in_proj);
        if (!st.ok()) return st;
        st = read_lin(p + ".multihead_attn.out_proj.weight", p + ".multihead_attn.out_proj.bias",
                      w, w, dl.cross_attn_out_proj);
        if (!st.ok()) return st;
        st = read_norm(p + ".norm3", w, dl.norm3);
        if (!st.ok()) return st;
        st = read_lin(p + ".linear1.weight", p + ".linear1.bias", f, w, dl.linear1);
        if (!st.ok()) return st;
        st = read_lin(p + ".linear2.weight", p + ".linear2.bias", w, f, dl.linear2);
        if (!st.ok()) return st;
    }

    st = read_norm("field_norm", w, out.field_norm);
    if (!st.ok()) return st;
    st = read_norm("option_norm", w, out.option_norm);
    if (!st.ok()) return st;
    st = read_lin("residual_scorer.0.weight", "residual_scorer.0.bias",
                  w, 4u * w, out.residual_scorer_0);
    if (!st.ok()) return st;
    st = read_lin("residual_scorer.3.weight", "residual_scorer.3.bias",
                  1u, w, out.residual_scorer_3);
    if (!st.ok()) return st;
    st = read_scalar_f32(reader, "prior_logit_scale", out.prior_logit_scale);
    if (!st.ok()) return st;
    st = read_scalar_f32(reader, "joint_logit_scale", out.joint_logit_scale);
    if (!st.ok()) return st;
    st = read_scalar_f32(reader, "residual_gate", out.residual_gate);
    if (!st.ok()) return st;

    return out;
}

Result<ClefHeadGpuWeights> load_clef_head_gpu_weights(
    const std::string& model_dir,
    std::uint32_t expected_hidden_size,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    const std::filesystem::path dir(model_dir);
    auto cfg_res = load_clef_head_config((dir / "joint_head_config.json").string());
    if (!cfg_res.ok()) return cfg_res.status();
    const ClefHeadConfig cfg = cfg_res.value();
    if (expected_hidden_size != 0u && cfg.hidden_size != expected_hidden_size) {
        return Status::invalid_argument(
            "joint_head_config.json hidden_size does not match backbone", __FILE__, __LINE__);
    }
    auto reader_res = io::SafetensorsReader::open((dir / "joint_head.safetensors").string());
    if (!reader_res.ok()) return reader_res.status();
    const io::SafetensorsReader reader = reader_res.release();
    auto list_res = reader.list_tensors();
    if (!list_res.ok()) return list_res.status();
    if (list_res.value().size() != clef_head_expected_tensor_count(cfg)) {
        return Status::invalid_argument(
            "joint_head.safetensors tensor count mismatch", __FILE__, __LINE__);
    }

    const std::size_t e = cfg.hidden_size;
    const std::size_t w = cfg.width;
    const std::size_t f = cfg.feedforward;

    ClefHeadGpuWeights out;
    out.config = cfg;
    std::size_t total_bytes = 0u;

    auto up = [&](const std::string& name, const std::vector<std::size_t>& shape,
                  gpu::Tensor& dst) {
        return upload_gpu_bf16(reader, name, shape, arena, stream, dst, total_bytes);
    };
    auto up_norm = [&](const std::string& prefix, std::size_t dim, ClefNormGpu& n) {
        Status st = up(prefix + ".weight", {dim}, n.weight);
        if (!st.ok()) return st;
        return up(prefix + ".bias", {dim}, n.bias);
    };
    auto up_lin = [&](const std::string& w_name, const std::string& b_name,
                      std::size_t rows, std::size_t cols, ClefLinearGpu& lin) {
        Status st = up(w_name, {rows, cols}, lin.weight);
        if (!st.ok()) return st;
        return up(b_name, {rows}, lin.bias);
    };

    Status st = up_norm("hidden_norm", e, out.hidden_norm);
    if (!st.ok()) return st;
    st = up("memory_projection.weight", {w, e}, out.memory_projection);
    if (!st.ok()) return st;
    st = up("question_projection.weight", {w, e}, out.question_projection);
    if (!st.ok()) return st;
    st = up("option_question_projection.weight", {w, e}, out.option_question_projection);
    if (!st.ok()) return st;
    st = up("global_projection.weight", {w, e}, out.global_projection);
    if (!st.ok()) return st;
    st = up("option_context_projection.weight", {w, e}, out.option_context_projection);
    if (!st.ok()) return st;
    st = up("option_lexical_projection.weight", {w, e}, out.option_lexical_projection);
    if (!st.ok()) return st;
    st = up("type_embedding.weight", {kClefTypeCount, w}, out.type_embedding);
    if (!st.ok()) return st;

    out.evidence_layers.resize(cfg.routing_layers);
    for (std::uint32_t i = 0; i < cfg.routing_layers; ++i) {
        const std::string p = "evidence_layers." + std::to_string(i);
        ClefEvidenceLayerGpu& el = out.evidence_layers[i];
        st = up_norm(p + ".query_norm", w, el.query_norm);
        if (!st.ok()) return st;
        st = up_norm(p + ".memory_norm", w, el.memory_norm);
        if (!st.ok()) return st;
        st = up_lin(p + ".attention.in_proj_weight", p + ".attention.in_proj_bias",
                    3u * w, w, el.attn_in_proj);
        if (!st.ok()) return st;
        st = up_lin(p + ".attention.out_proj.weight", p + ".attention.out_proj.bias",
                    w, w, el.attn_out_proj);
        if (!st.ok()) return st;
        st = up_norm(p + ".feedforward_norm", w, el.ff_norm);
        if (!st.ok()) return st;
        st = up_lin(p + ".feedforward.0.weight", p + ".feedforward.0.bias", f, w, el.ff_0);
        if (!st.ok()) return st;
        st = up_lin(p + ".feedforward.3.weight", p + ".feedforward.3.bias", w, f, el.ff_3);
        if (!st.ok()) return st;
    }

    st = up_norm("option_summary_norm", w, out.option_summary_norm);
    if (!st.ok()) return st;

    out.layers.resize(cfg.layers);
    for (std::uint32_t i = 0; i < cfg.layers; ++i) {
        const std::string p = "layers." + std::to_string(i);
        ClefDecoderLayerGpu& dl = out.layers[i];
        st = up_norm(p + ".norm1", w, dl.norm1);
        if (!st.ok()) return st;
        st = up_lin(p + ".self_attn.in_proj_weight", p + ".self_attn.in_proj_bias",
                    3u * w, w, dl.self_attn_in_proj);
        if (!st.ok()) return st;
        st = up_lin(p + ".self_attn.out_proj.weight", p + ".self_attn.out_proj.bias",
                    w, w, dl.self_attn_out_proj);
        if (!st.ok()) return st;
        st = up_norm(p + ".norm2", w, dl.norm2);
        if (!st.ok()) return st;
        st = up_lin(p + ".multihead_attn.in_proj_weight", p + ".multihead_attn.in_proj_bias",
                    3u * w, w, dl.cross_attn_in_proj);
        if (!st.ok()) return st;
        st = up_lin(p + ".multihead_attn.out_proj.weight", p + ".multihead_attn.out_proj.bias",
                    w, w, dl.cross_attn_out_proj);
        if (!st.ok()) return st;
        st = up_norm(p + ".norm3", w, dl.norm3);
        if (!st.ok()) return st;
        st = up_lin(p + ".linear1.weight", p + ".linear1.bias", f, w, dl.linear1);
        if (!st.ok()) return st;
        st = up_lin(p + ".linear2.weight", p + ".linear2.bias", w, f, dl.linear2);
        if (!st.ok()) return st;
    }

    st = up_norm("field_norm", w, out.field_norm);
    if (!st.ok()) return st;
    st = up_norm("option_norm", w, out.option_norm);
    if (!st.ok()) return st;
    st = up_lin("residual_scorer.0.weight", "residual_scorer.0.bias",
                w, 4u * w, out.residual_scorer_0);
    if (!st.ok()) return st;
    st = up_lin("residual_scorer.3.weight", "residual_scorer.3.bias",
                1u, w, out.residual_scorer_3);
    if (!st.ok()) return st;
    st = read_scalar_f32(reader, "prior_logit_scale", out.prior_logit_scale);
    if (!st.ok()) return st;
    st = read_scalar_f32(reader, "joint_logit_scale", out.joint_logit_scale);
    if (!st.ok()) return st;
    st = read_scalar_f32(reader, "residual_gate", out.residual_gate);
    if (!st.ok()) return st;

    const hipError_t sync = hipStreamSynchronize(stream);
    if (sync != hipSuccess) {
        return Status::hip_error("clef weight upload sync", hipGetErrorString(sync),
                                 __FILE__, __LINE__);
    }
    out.resident_bytes = total_bytes;
    return out;
}

}
