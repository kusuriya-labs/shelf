#include <shelf/models/common/qwen_hybrid/looped_adapter_io.h>
#include <shelf/core/memory/types.h>
#include <shelf/runtime/loop_gate.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>

namespace shelf::qwen_hybrid {
namespace {

namespace fs = std::filesystem;

Status invalid_arg(const std::string& msg) {
    return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
}

Status bad_state(const std::string& msg) {
    return Status::invalid_state(msg.c_str(), __FILE__, __LINE__);
}

}

Result<std::pair<std::string, std::string>> resolve_looped_adapter_files(
    const std::string& path,
    const char* preferred_filename) {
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
        if (candidates.size() > 1u && preferred_filename != nullptr) {
            const fs::path pref = p / preferred_filename;
            if (fs::exists(pref, ec)) chosen = pref;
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

Result<std::vector<float>> read_looped_f32_vector(
    const shelf::io::SafetensorsReader& reader,
    const std::string& name,
    std::vector<std::size_t>& out_shape,
    std::initializer_list<std::size_t> expected,
    std::uint32_t min_slots) {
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

Status upload_looped_f32_tensor(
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
        return Status::hip_error("upload_looped_f32_tensor", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status upload_looped_bf16_matrix(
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
        return Status::hip_error("upload_looped_bf16_matrix", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status load_looped_bf16_matrix(
    const shelf::io::SafetensorsReader& reader,
    const std::string& key,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    gpu::GpuArena& arena,
    hipStream_t stream,
    shelf::weights::MatrixWeight& out,
    std::size_t& allocated_bytes,
    float scale) {
    std::vector<std::size_t> shape;
    auto vec = read_looped_f32_vector(reader, key, shape, {expected_rows, expected_cols});
    if (!vec.ok()) return vec.status();
    if (scale != 1.0f) {
        for (float& value : vec.value()) value *= scale;
    }
    return upload_looped_bf16_matrix(arena, stream, vec.value(), expected_rows, expected_cols,
                                     out, allocated_bytes);
}

Status load_looped_lora_pair(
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
    std::size_t& allocated_bytes,
    std::uint32_t min_slots,
    bool scale_b_before_cast) {
    Status st = load_looped_bf16_matrix(
        reader, prefix + ".lora_a", rank, in_features, arena, stream,
        dst.lora_a, allocated_bytes);
    if (!st.ok()) return st;
    st = load_looped_bf16_matrix(
        reader, prefix + ".lora_b", out_features, rank, arena, stream,
        dst.lora_b, allocated_bytes, scale_b_before_cast ? scale : 1.0f);
    if (!st.ok()) return st;
    dst.coda_scale = scale_b_before_cast ? 1.0f : scale;
    dst.pass_gates.clear();
    if (!has_pass_deltas || loop_depth < 2u) {
        return Status::make_ok();
    }
    return load_looped_pass_gates(reader, prefix, rank, dst.coda_scale, loop_depth, t_max,
                                  arena, stream, dst.pass_gates, allocated_bytes, min_slots);
}

Status load_looped_pass_gates(
    const shelf::io::SafetensorsReader& reader,
    const std::string& prefix,
    std::uint32_t rank,
    float scale,
    std::uint32_t loop_depth,
    std::uint32_t t_max,
    gpu::GpuArena& arena,
    hipStream_t stream,
    std::vector<gpu::Tensor>& gates,
    std::size_t& allocated_bytes,
    std::uint32_t min_slots) {
    const std::uint32_t eff_min = std::max(1u, min_slots);
    std::vector<std::size_t> pshape;
    auto pvec = read_looped_f32_vector(reader, prefix + ".pass_delta", pshape, {0u, rank}, eff_min);
    if (!pvec.ok()) return pvec.status();
    std::vector<std::size_t> rshape;
    auto rvec = read_looped_f32_vector(reader, prefix + ".rem_delta", rshape, {0u, rank}, eff_min);
    if (!rvec.ok()) return rvec.status();
    const std::uint32_t pass_slots = static_cast<std::uint32_t>(pshape[0]);
    const std::uint32_t rem_slots = static_cast<std::uint32_t>(rshape[0]);
    const std::uint32_t extra_passes = loop_depth - 1u;
    gates.resize(extra_passes);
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
        Status st = upload_looped_f32_tensor(arena, stream, gate, {rank}, gates[e], allocated_bytes);
        if (!st.ok()) return st;
    }
    return Status::make_ok();
}

}
