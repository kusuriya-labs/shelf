#include <shelf/models/qwen35/model/looped_adapter.h>
#include <shelf/core/memory/types.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <vector>

namespace shelf::qwen35 {
namespace {

namespace fs = std::filesystem;

Status invalid_arg(const std::string& msg) {
    return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
}

Status bad_state(const std::string& msg) {
    return Status::invalid_state(msg.c_str(), __FILE__, __LINE__);
}

Result<std::vector<float>> read_f32_vector(
    const shelf::io::SafetensorsReader& reader,
    const std::string& name,
    std::vector<std::size_t>& out_shape,
    std::initializer_list<std::size_t> expected,
    std::uint32_t min_slots = 0u) {
    auto spec_res = reader.tensor_spec(name);
    if (!spec_res.ok()) return spec_res.status();
    const auto& spec = spec_res.value();
    if (spec.dtype != shelf::io::SType::F32 && spec.dtype != shelf::io::SType::BF16) {
        return invalid_arg("looped adapter tensor dtype must be F32 or BF16: " + name);
    }
    if (spec.shape.size() != expected.size() ||
        !std::equal(expected.begin(), expected.end(), spec.shape.begin(),
                    [](std::size_t wanted, std::size_t actual) {
                        return actual != 0u && (wanted == 0u || actual == wanted);
                    }) ||
        (min_slots != 0u && (spec.shape.front() < min_slots ||
                             spec.shape.front() > UINT32_MAX))) {
        return invalid_arg("unexpected tensor shape for " + name);
    }
    std::size_t elems = 1u;
    for (std::size_t d : spec.shape) elems *= d;
    out_shape = spec.shape;
    std::vector<float> out(elems);
    if (spec.dtype == shelf::io::SType::F32) {
        Status st = reader.read_tensor(name, out.data(), elems * sizeof(float));
        if (!st.ok()) return st;
    } else {
        std::vector<std::uint16_t> tmp(elems);
        Status st = reader.read_tensor(name, tmp.data(), elems * sizeof(std::uint16_t));
        if (!st.ok()) return st;
        for (std::size_t i = 0; i < elems; ++i) {
            std::uint32_t bits = static_cast<std::uint32_t>(tmp[i]) << 16u;
            std::memcpy(&out[i], &bits, sizeof(float));
        }
    }
    if (!std::all_of(out.begin(), out.end(), [](float x) { return std::isfinite(x); })) {
        return invalid_arg("nonfinite looped adapter tensor: " + name);
    }
    return out;
}

Status upload_f32_tensor(
    gpu::GpuArena& arena,
    hipStream_t stream,
    const std::vector<float>& host,
    const std::vector<std::size_t>& shape,
    gpu::Tensor& out,
    std::size_t& allocated_bytes) {
    if (!std::all_of(host.begin(), host.end(), [](float x) { return std::isfinite(x); })) {
        return invalid_arg("nonfinite folded looped adapter parameter");
    }
    std::vector<std::size_t> strides(shape.size(), 1u);
    for (std::size_t i = shape.size(); i > 1u; --i) {
        strides[i - 2u] = strides[i - 1u] * shape[i - 1u];
    }
    const std::size_t bytes = host.size() * sizeof(float);
    auto alloc = arena.allocate_aligned(bytes, 256u);
    if (!alloc.ok()) return alloc.status();
    allocated_bytes += bytes;
    auto view = alloc.release();
    auto tensor_res = gpu::Tensor::create<float>(view, shape, strides);
    if (!tensor_res.ok()) return tensor_res.status();
    out = tensor_res.release();
    const hipError_t err = hipMemcpyWithStream(
        out.data<float>(), host.data(), bytes, hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("upload_f32_tensor", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status upload_bf16_matrix(
    gpu::GpuArena& arena,
    hipStream_t stream,
    const std::vector<float>& host_f32,
    std::uint32_t rows,
    std::uint32_t cols,
    shelf::weights::MatrixWeight& out,
    std::size_t& allocated_bytes) {
    if (host_f32.size() != static_cast<std::size_t>(rows) * cols) {
        return bad_state("looped adapter BF16 matrix size mismatch");
    }
    std::vector<shelf::bf16_t> host_bf16(host_f32.size());
    for (std::size_t i = 0; i < host_f32.size(); ++i) {
        host_bf16[i].data = shelf::f32_to_bf16_rne(host_f32[i]);
        if ((host_bf16[i].data & 0x7f80u) == 0x7f80u) {
            return invalid_arg("looped adapter matrix exceeds BF16 range");
        }
    }
    const std::size_t bytes = host_bf16.size() * sizeof(shelf::bf16_t);
    auto alloc = arena.allocate_aligned(bytes, 256u);
    if (!alloc.ok()) return alloc.status();
    allocated_bytes += bytes;
    auto view = alloc.release();
    auto tensor_res = gpu::Tensor::create<shelf::bf16_t>(
        view, {rows, cols}, {cols, 1u});
    if (!tensor_res.ok()) return tensor_res.status();
    out = {};
    out.encoding = shelf::weights::MatrixEncoding::Bf16;
    out.quant_spec = shelf::quantization::QuantSpecId::BF16_V1;
    out.compute_spec = shelf::quantization::ComputeSpecId::BF16_F32_BF16;
    out.bf16 = tensor_res.release();
    out.rows = rows;
    out.cols = cols;
    out.k_padded = cols;
    out.preshuffled = false;
    const hipError_t err = hipMemcpyWithStream(
        out.bf16.data<shelf::bf16_t>(), host_bf16.data(), bytes,
        hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("upload_bf16_matrix", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status load_bf16_matrix_from_st(
    const shelf::io::SafetensorsReader& reader,
    const std::string& key,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    gpu::GpuArena& arena,
    hipStream_t stream,
    shelf::weights::MatrixWeight& out,
    std::size_t& allocated_bytes) {
    std::vector<std::size_t> shape;
    auto vec = read_f32_vector(reader, key, shape, {expected_rows, expected_cols});
    if (!vec.ok()) return vec.status();
    return upload_bf16_matrix(arena, stream, vec.value(), expected_rows, expected_cols,
                              out, allocated_bytes);
}

Status load_lora_pair(
    const shelf::io::SafetensorsReader& reader,
    const std::string& prefix,
    std::uint32_t rank,
    std::uint32_t in_features,
    std::uint32_t out_features,
    float scale,
    std::uint32_t loop_depth,
    std::uint32_t t_max,
    bool has_pass_deltas,
    gpu::GpuArena& arena,
    hipStream_t stream,
    LoopedLoraPair& dst,
    std::size_t& allocated_bytes) {
    Status st = load_bf16_matrix_from_st(
        reader, prefix + ".lora_a", rank, in_features, arena, stream,
        dst.lora_a, allocated_bytes);
    if (!st.ok()) return st;
    st = load_bf16_matrix_from_st(
        reader, prefix + ".lora_b", out_features, rank, arena, stream,
        dst.lora_b, allocated_bytes);
    if (!st.ok()) return st;
    dst.coda_scale = scale;
    dst.pass_gates.clear();
    if (!has_pass_deltas || loop_depth < 2u) {
        return Status::make_ok();
    }
    std::vector<std::size_t> pshape;
    auto pvec = read_f32_vector(reader, prefix + ".pass_delta", pshape, {0u, rank}, t_max - 1u);
    if (!pvec.ok()) return pvec.status();
    std::vector<std::size_t> rshape;
    auto rvec = read_f32_vector(reader, prefix + ".rem_delta", rshape, {0u, rank}, t_max - 1u);
    if (!rvec.ok()) return rvec.status();
    const std::uint32_t pass_slots = static_cast<std::uint32_t>(pshape[0]);
    const std::uint32_t rem_slots = static_cast<std::uint32_t>(rshape[0]);
    const std::uint32_t extra_passes = loop_depth - 1u;
    dst.pass_gates.resize(extra_passes);
    for (std::uint32_t e = 0; e < extra_passes; ++e) {
        const auto slots = shelf::runtime::resolve_loop_pass_slots(
            e, loop_depth, pass_slots, rem_slots, t_max);
        std::vector<float> gate(rank);
        for (std::uint32_t r = 0; r < rank; ++r) {
            const float g = 1.0f +
                pvec.value()[static_cast<std::size_t>(slots.pass_idx) * rank + r] +
                rvec.value()[static_cast<std::size_t>(slots.rem_idx) * rank + r];
            gate[r] = g * scale;
        }
        st = upload_f32_tensor(arena, stream, gate, {rank}, dst.pass_gates[e], allocated_bytes);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}

Result<std::pair<std::string, std::string>> resolve_looped_adapter_files(
    const std::string& path) {
    if (path.empty()) return invalid_arg("empty --loop-adapter path");
    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec)) {
        return invalid_arg("loop adapter path does not exist: " + path);
    }
    if (fs::is_regular_file(p, ec)) {
        fs::path json_path = p;
        json_path.replace_extension(".json");
        if (!fs::exists(json_path, ec)) {
            return invalid_arg("missing sidecar JSON for loop adapter: " + json_path.string());
        }
        return std::make_pair(p.string(), json_path.string());
    }
    if (fs::is_directory(p, ec)) {
        std::vector<fs::path> candidates;
        for (const auto& entry : fs::directory_iterator(p, ec)) {
            if (!entry.is_regular_file(ec)) continue;
            if (entry.path().extension() == ".safetensors") {
                candidates.push_back(entry.path());
            }
        }
        std::sort(candidates.begin(), candidates.end());
        if (candidates.empty()) {
            return invalid_arg("no .safetensors file found in " + path);
        }
        fs::path chosen = candidates.back();
        if (candidates.size() > 1u) {
            const fs::path ckpt200 = p / "ckpt_200.safetensors";
            if (fs::exists(ckpt200, ec)) chosen = ckpt200;
        }
        fs::path json_path = chosen;
        json_path.replace_extension(".json");
        if (!fs::exists(json_path, ec)) {
            return invalid_arg("missing sidecar JSON for loop adapter: " + json_path.string());
        }
        return std::make_pair(chosen.string(), json_path.string());
    }
    return invalid_arg("unsupported loop adapter path: " + path);
}

Result<LoopedAdapterMetadata> read_looped_adapter_metadata(const std::string& json_path) {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        return invalid_arg("failed to open loop adapter JSON: " + json_path);
    }
    nlohmann::json j = nlohmann::json::parse(ifs, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return invalid_arg("invalid JSON in loop adapter file: " + json_path);
    }
    if (!j.contains("loop_config") || !j["loop_config"].is_object()) {
        return invalid_arg("missing loop_config in " + json_path);
    }
    const auto& lc = j["loop_config"];
    auto read_uint = [](const nlohmann::json& obj, const char* key) {
        const auto& n = obj.at(key);
        if (!n.is_number_unsigned() || n.get<uint64_t>() > UINT32_MAX) return UINT32_MAX;
        return n.get<uint32_t>();
    };
    LoopedAdapterMetadata meta;
    try {
        meta.version = read_uint(j, "version");
        meta.t_max = j.contains("T_max") ? read_uint(j, "T_max") : read_uint(lc, "num_passes");
        meta.core_start = read_uint(lc, "core_start");
        meta.core_end = read_uint(lc, "core_end");
        meta.entry_rank = read_uint(lc, "entry_rank");
        meta.mixer_rank = read_uint(lc, "mixer_rank");
        meta.lora_rank = read_uint(lc, "lora_rank");
        meta.coda_lora_rank = read_uint(lc, "coda_lora_rank");
        meta.coda_lora_layers = read_uint(lc, "coda_lora_layers");
        meta.lora_alpha = lc.at("lora_alpha").get<float>();
        meta.per_pass_conditioning = lc.at("per_pass_conditioning").get<bool>();
        if (lc.value("mode", "gated_workspace") != "gated_workspace" ||
            lc.value("lora_targets", "routing_and_out") != "routing_and_out" ||
            lc.value("fp32_lora_eval", false) || lc.value("enable_dflash_bridges", false)) {
            return invalid_arg("unsupported loop adapter configuration in " + json_path);
        }
    } catch (const nlohmann::json::exception& err) {
        return invalid_arg("invalid loop_config in " + json_path + ": " + err.what());
    }
    const auto valid_rank = [](uint32_t rank) { return rank > 0u && rank <= 128u; };
    if (meta.version != 2u || meta.t_max < 2u || meta.t_max == UINT32_MAX ||
        meta.core_end <= meta.core_start || meta.core_end == UINT32_MAX ||
        meta.coda_lora_layers == UINT32_MAX || !std::isfinite(meta.lora_alpha) ||
        !meta.per_pass_conditioning || !valid_rank(meta.entry_rank) ||
        !valid_rank(meta.mixer_rank) || !valid_rank(meta.lora_rank) ||
        !valid_rank(meta.coda_lora_rank)) {
        return invalid_arg("unsupported loop_config geometry in " + json_path);
    }
    return meta;
}

std::pair<std::int32_t, std::int32_t> read_think_token_ids(const std::string& model_dir) {
    std::int32_t start_id = 248068;
    std::int32_t end_id = 248069;
    const fs::path tok_path = fs::path(model_dir) / "tokenizer.json";
    std::ifstream ifs(tok_path);
    if (!ifs.is_open()) return {start_id, end_id};
    nlohmann::json j = nlohmann::json::parse(ifs, nullptr, false);
    if (j.is_discarded() || !j.is_object()) return {start_id, end_id};
    if (j.contains("added_tokens") && j["added_tokens"].is_array()) {
        for (const auto& item : j["added_tokens"]) {
            if (!item.is_object()) continue;
            if (!item.contains("content") || !item["content"].is_string()) continue;
            const auto& content = item["content"].get_ref<const std::string&>();
            if (content == "<think>" && item.contains("id") && item["id"].is_number_integer()) {
                start_id = item["id"].get<std::int32_t>();
            } else if (content == "</think>" && item.contains("id") && item["id"].is_number_integer()) {
                end_id = item["id"].get<std::int32_t>();
            }
        }
    }
    return {start_id, end_id};
}

Result<LoopedAdapterWeights> load_looped_adapter_weights(
    const std::string& adapter_path,
    const Qwen35TextConfig& model_config,
    const std::string& model_dir,
    std::uint32_t loop_depth,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    if (loop_depth == 0u || loop_depth > 32u) return invalid_arg("loop_depth must be in 1..32");
    auto files_res = resolve_looped_adapter_files(adapter_path);
    if (!files_res.ok()) return files_res.status();
    const auto& [st_path, json_path] = files_res.value();

    auto meta_res = read_looped_adapter_metadata(json_path);
    if (!meta_res.ok()) return meta_res.status();
    const LoopedAdapterMetadata& meta = meta_res.value();

    if (meta.core_end > model_config.num_hidden_layers ||
        meta.coda_lora_layers > model_config.num_hidden_layers - meta.core_end) {
        return invalid_arg("looped adapter core/coda exceeds model hidden layers");
    }

    LoopedAdapterWeights out;
    out.meta = meta;
    out.loop_depth = loop_depth;

    auto reader_res = shelf::io::SafetensorsReader::open(st_path);
    if (!reader_res.ok()) return reader_res.status();
    if (loop_depth < 2u) return out;
    const auto [think_start, think_end] = read_think_token_ids(model_dir);
    if (think_start < 0 || think_end < 0 || think_start == think_end ||
        static_cast<uint32_t>(think_start) >= model_config.vocab_size ||
        static_cast<uint32_t>(think_end) >= model_config.vocab_size) {
        return invalid_arg("invalid think token IDs for the model vocabulary");
    }
    out.think_start_token_id = think_start;
    out.think_end_token_id = think_end;
    const auto& reader = reader_res.value();

    const std::uint32_t H = static_cast<std::uint32_t>(model_config.hidden_size);
    const std::uint32_t inter = static_cast<std::uint32_t>(model_config.ffn.intermediate_size);
    const std::uint32_t kh = static_cast<std::uint32_t>(model_config.linear_num_key_heads);
    const std::uint32_t vh = static_cast<std::uint32_t>(model_config.linear_num_value_heads);
    const std::uint32_t khd = static_cast<std::uint32_t>(model_config.linear_key_head_dim);
    const std::uint32_t vhd = static_cast<std::uint32_t>(model_config.linear_value_head_dim);
    const std::uint32_t gdn_qkv_out = 2u * kh * khd + vh * vhd;
    const std::uint32_t gdn_v_total = vh * vhd;
    const std::uint32_t qh = static_cast<std::uint32_t>(model_config.num_attention_heads);
    const std::uint32_t kvh = static_cast<std::uint32_t>(model_config.num_key_value_heads);
    const std::uint32_t hd = static_cast<std::uint32_t>(model_config.attention_head_dim);
    const std::uint32_t attn_q_out = 2u * qh * hd;
    const std::uint32_t attn_kv_out = kvh * hd;
    const std::uint32_t attn_o_in = qh * hd;

    Status st = load_bf16_matrix_from_st(
        reader, "workspace_entry.entry_a", meta.entry_rank, 2u * H,
        arena, stream, out.entry_a, out.allocated_bytes);
    if (!st.ok()) return st;
    st = load_bf16_matrix_from_st(
        reader, "workspace_entry.entry_b", H, meta.entry_rank,
        arena, stream, out.entry_b, out.allocated_bytes);
    if (!st.ok()) return st;

    std::vector<std::size_t> shape;
    auto norm_s = read_f32_vector(reader, "workspace_entry.norm_s.weight", shape, {H});
    if (!norm_s.ok()) return norm_s.status();
    auto norm_a = read_f32_vector(reader, "workspace_entry.norm_a.weight", shape, {H});
    if (!norm_a.ok()) return norm_a.status();
    std::vector<float> entry_norms(2u * H);
    std::memcpy(entry_norms.data(), norm_s.value().data(), H * sizeof(float));
    std::memcpy(entry_norms.data() + H, norm_a.value().data(), H * sizeof(float));
    st = upload_f32_tensor(arena, stream, entry_norms, {2u * H}, out.entry_norms,
                           out.allocated_bytes);
    if (!st.ok()) return st;

    auto gs_base = read_f32_vector(reader, "workspace_entry.g_state_base", shape, {H});
    if (!gs_base.ok()) return gs_base.status();
    auto gs_pass = read_f32_vector(reader, "workspace_entry.g_state_pass", shape, {0u, H}, meta.t_max - 1u);
    if (!gs_pass.ok()) return gs_pass.status();
    const std::uint32_t gs_pass_slots = static_cast<std::uint32_t>(shape[0]);
    auto gs_rem = read_f32_vector(reader, "workspace_entry.g_state_rem", shape, {0u, H}, meta.t_max - 1u);
    if (!gs_rem.ok()) return gs_rem.status();
    const std::uint32_t gs_rem_slots = static_cast<std::uint32_t>(shape[0]);

    auto gm_base = read_f32_vector(reader, "workspace_entry.g_mix_base", shape, {H});
    if (!gm_base.ok()) return gm_base.status();
    auto gm_pass = read_f32_vector(reader, "workspace_entry.g_mix_pass", shape, {0u, H}, meta.t_max - 1u);
    if (!gm_pass.ok()) return gm_pass.status();
    const std::uint32_t gm_pass_slots = static_cast<std::uint32_t>(shape[0]);
    auto gm_rem = read_f32_vector(reader, "workspace_entry.g_mix_rem", shape, {0u, H}, meta.t_max - 1u);
    if (!gm_rem.ok()) return gm_rem.status();
    const std::uint32_t gm_rem_slots = static_cast<std::uint32_t>(shape[0]);

    const std::uint32_t extra_passes = loop_depth - 1u;
    out.entry_gates.resize(extra_passes);
    for (std::uint32_t e = 0; e < extra_passes; ++e) {
        const auto s_slots = shelf::runtime::resolve_loop_pass_slots(
            e, loop_depth, gs_pass_slots, gs_rem_slots, meta.t_max);
        const auto m_slots = shelf::runtime::resolve_loop_pass_slots(
            e, loop_depth, gm_pass_slots, gm_rem_slots, meta.t_max);
        std::vector<float> packed(2u * H);
        for (std::uint32_t h = 0; h < H; ++h) {
            const float gs = gs_base.value()[h] +
                gs_pass.value()[static_cast<std::size_t>(s_slots.pass_idx) * H + h] +
                gs_rem.value()[static_cast<std::size_t>(s_slots.rem_idx) * H + h];
            const float gm = gm_base.value()[h] +
                gm_pass.value()[static_cast<std::size_t>(m_slots.pass_idx) * H + h] +
                gm_rem.value()[static_cast<std::size_t>(m_slots.rem_idx) * H + h];
            packed[h] = std::tanh(gs);
            packed[H + h] = gm;
        }
        st = upload_f32_tensor(arena, stream, packed, {2u * H}, out.entry_gates[e],
                               out.allocated_bytes);
        if (!st.ok()) return st;
    }

    const std::uint32_t core_count = meta.core_end - meta.core_start;
    const float core_scale = meta.lora_alpha / static_cast<float>(meta.lora_rank);
    const float coda_scale = meta.lora_alpha / static_cast<float>(meta.coda_lora_rank);

    out.core_steps.resize(core_count);
    for (std::uint32_t i = 0; i < core_count; ++i) {
        LoopedCoreStepWeights& step = out.core_steps[i];
        const std::string cprefix = "core_steps." + std::to_string(i);
        const std::string mprefix = cprefix + ".mixer";
        st = load_bf16_matrix_from_st(
            reader, mprefix + ".mix_a", meta.mixer_rank, H, arena, stream,
            step.mix_a, out.allocated_bytes);
        if (!st.ok()) return st;
        st = load_bf16_matrix_from_st(
            reader, mprefix + ".mix_b", H, meta.mixer_rank, arena, stream,
            step.mix_b, out.allocated_bytes);
        if (!st.ok()) return st;
        auto mnorm = read_f32_vector(reader, mprefix + ".norm.weight", shape, {H});
        if (!mnorm.ok()) return mnorm.status();
        st = upload_f32_tensor(arena, stream, mnorm.value(), {H}, step.mix_norm,
                               out.allocated_bytes);
        if (!st.ok()) return st;

        auto gamma = read_f32_vector(reader, mprefix + ".gamma", shape, {H});
        if (!gamma.ok()) return gamma.status();
        auto gamma_p = read_f32_vector(reader, mprefix + ".gamma_pass", shape, {0u, H}, meta.t_max - 1u);
        if (!gamma_p.ok()) return gamma_p.status();
        const std::uint32_t gp_slots = static_cast<std::uint32_t>(shape[0]);
        auto gamma_r = read_f32_vector(reader, mprefix + ".gamma_rem", shape, {0u, H}, meta.t_max - 1u);
        if (!gamma_r.ok()) return gamma_r.status();
        const std::uint32_t gr_slots = static_cast<std::uint32_t>(shape[0]);

        auto dk = read_f32_vector(reader, mprefix + ".delta_kappa", shape, {H});
        if (!dk.ok()) return dk.status();
        auto dk_p = read_f32_vector(reader, mprefix + ".dkappa_pass", shape, {0u, H}, meta.t_max - 1u);
        if (!dk_p.ok()) return dk_p.status();
        const std::uint32_t dp_slots = static_cast<std::uint32_t>(shape[0]);
        auto dk_r = read_f32_vector(reader, mprefix + ".dkappa_rem", shape, {0u, H}, meta.t_max - 1u);
        if (!dk_r.ok()) return dk_r.status();
        const std::uint32_t dr_slots = static_cast<std::uint32_t>(shape[0]);

        step.mix_gates.resize(extra_passes);
        for (std::uint32_t e = 0; e < extra_passes; ++e) {
            const auto g_slots = shelf::runtime::resolve_loop_pass_slots(
                e, loop_depth, gp_slots, gr_slots, meta.t_max);
            const auto d_slots = shelf::runtime::resolve_loop_pass_slots(
                e, loop_depth, dp_slots, dr_slots, meta.t_max);
            std::vector<float> packed(2u * H);
            for (std::uint32_t h = 0; h < H; ++h) {
                packed[h] = gamma.value()[h] +
                    gamma_p.value()[static_cast<std::size_t>(g_slots.pass_idx) * H + h] +
                    gamma_r.value()[static_cast<std::size_t>(g_slots.rem_idx) * H + h];
                packed[H + h] = dk.value()[h] +
                    dk_p.value()[static_cast<std::size_t>(d_slots.pass_idx) * H + h] +
                    dk_r.value()[static_cast<std::size_t>(d_slots.rem_idx) * H + h];
            }
            st = upload_f32_tensor(arena, stream, packed, {2u * H}, step.mix_gates[e],
                                   out.allocated_bytes);
            if (!st.ok()) return st;
        }

        const bool is_gdn = shelf::qwen_hybrid::layer_is_gdn(model_config, meta.core_start + i);
        step.lora.is_gdn = is_gdn;
        const std::string lprefix = cprefix + ".layer.";
        if (is_gdn) {
            st = load_lora_pair(reader, lprefix + "linear_attn.in_proj_qkv", meta.lora_rank,
                                H, gdn_qkv_out, core_scale, loop_depth, meta.t_max, true,
                                arena, stream, step.lora.gdn_qkv, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, lprefix + "linear_attn.in_proj_b", meta.lora_rank,
                                H, vh, core_scale, loop_depth, meta.t_max, true,
                                arena, stream, step.lora.gdn_b, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, lprefix + "linear_attn.in_proj_a", meta.lora_rank,
                                H, vh, core_scale, loop_depth, meta.t_max, true,
                                arena, stream, step.lora.gdn_a, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, lprefix + "linear_attn.out_proj", meta.lora_rank,
                                gdn_v_total, H, core_scale, loop_depth, meta.t_max, true,
                                arena, stream, step.lora.gdn_out, out.allocated_bytes);
            if (!st.ok()) return st;
        } else {
            st = load_lora_pair(reader, lprefix + "self_attn.q_proj", meta.lora_rank,
                                H, attn_q_out, core_scale, loop_depth, meta.t_max, true,
                                arena, stream, step.lora.attn_q, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, lprefix + "self_attn.k_proj", meta.lora_rank,
                                H, attn_kv_out, core_scale, loop_depth, meta.t_max, true,
                                arena, stream, step.lora.attn_k, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, lprefix + "self_attn.v_proj", meta.lora_rank,
                                H, attn_kv_out, core_scale, loop_depth, meta.t_max, true,
                                arena, stream, step.lora.attn_v, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, lprefix + "self_attn.o_proj", meta.lora_rank,
                                attn_o_in, H, core_scale, loop_depth, meta.t_max, true,
                                arena, stream, step.lora.attn_o, out.allocated_bytes);
            if (!st.ok()) return st;
        }
        st = load_lora_pair(reader, lprefix + "mlp.up_proj", meta.lora_rank,
                            H, inter, core_scale, loop_depth, meta.t_max, true,
                            arena, stream, step.lora.mlp_up, out.allocated_bytes);
        if (!st.ok()) return st;
        st = load_lora_pair(reader, lprefix + "mlp.down_proj", meta.lora_rank,
                            inter, H, core_scale, loop_depth, meta.t_max, true,
                            arena, stream, step.lora.mlp_down, out.allocated_bytes);
        if (!st.ok()) return st;
    }

    out.coda_layers.resize(meta.coda_lora_layers);
    for (std::uint32_t j = 0; j < meta.coda_lora_layers; ++j) {
        LoopedLayerLoraWeights& cl = out.coda_layers[j];
        const bool is_gdn = shelf::qwen_hybrid::layer_is_gdn(model_config, meta.core_end + j);
        cl.is_gdn = is_gdn;
        const std::string cprefix = "coda." + std::to_string(j) + ".";
        if (is_gdn) {
            st = load_lora_pair(reader, cprefix + "linear_attn.in_proj_qkv", meta.coda_lora_rank,
                                H, gdn_qkv_out, coda_scale, loop_depth, meta.t_max, false,
                                arena, stream, cl.gdn_qkv, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, cprefix + "linear_attn.in_proj_b", meta.coda_lora_rank,
                                H, vh, coda_scale, loop_depth, meta.t_max, false,
                                arena, stream, cl.gdn_b, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, cprefix + "linear_attn.in_proj_a", meta.coda_lora_rank,
                                H, vh, coda_scale, loop_depth, meta.t_max, false,
                                arena, stream, cl.gdn_a, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, cprefix + "linear_attn.out_proj", meta.coda_lora_rank,
                                gdn_v_total, H, coda_scale, loop_depth, meta.t_max, false,
                                arena, stream, cl.gdn_out, out.allocated_bytes);
            if (!st.ok()) return st;
        } else {
            st = load_lora_pair(reader, cprefix + "self_attn.q_proj", meta.coda_lora_rank,
                                H, attn_q_out, coda_scale, loop_depth, meta.t_max, false,
                                arena, stream, cl.attn_q, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, cprefix + "self_attn.k_proj", meta.coda_lora_rank,
                                H, attn_kv_out, coda_scale, loop_depth, meta.t_max, false,
                                arena, stream, cl.attn_k, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, cprefix + "self_attn.v_proj", meta.coda_lora_rank,
                                H, attn_kv_out, coda_scale, loop_depth, meta.t_max, false,
                                arena, stream, cl.attn_v, out.allocated_bytes);
            if (!st.ok()) return st;
            st = load_lora_pair(reader, cprefix + "self_attn.o_proj", meta.coda_lora_rank,
                                attn_o_in, H, coda_scale, loop_depth, meta.t_max, false,
                                arena, stream, cl.attn_o, out.allocated_bytes);
            if (!st.ok()) return st;
        }
        st = load_lora_pair(reader, cprefix + "mlp.up_proj", meta.coda_lora_rank,
                            H, inter, coda_scale, loop_depth, meta.t_max, false,
                            arena, stream, cl.mlp_up, out.allocated_bytes);
        if (!st.ok()) return st;
        st = load_lora_pair(reader, cprefix + "mlp.down_proj", meta.coda_lora_rank,
                            inter, H, coda_scale, loop_depth, meta.t_max, false,
                            arena, stream, cl.mlp_down, out.allocated_bytes);
        if (!st.ok()) return st;
    }

    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("looped adapter upload sync", hipGetErrorString(sync_err),
                                 __FILE__, __LINE__);
    }
    return out;
}

}
