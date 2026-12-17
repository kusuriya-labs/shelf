#include "shelf/models/qwen4/vision/vision_weights.h"

#include <shelf/io/safetensors_reader.h>
#include <shelf/quantization/exl3/exl3_int8.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <thread>
#include <unordered_map>

namespace shelf::models::qwen4::vision {

namespace fs = std::filesystem;

uint32_t VisionConfig::num_grid_per_side() const noexcept {
    const double s = std::sqrt(static_cast<double>(num_position_embeddings));
    return static_cast<uint32_t>(std::llround(s));
}

namespace {

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline float fp16_bits_to_f32(uint16_t bits) noexcept {
    fp16_t h{};
    std::memcpy(&h, &bits, sizeof(h));
    return fp16_to_f32(h);
}

Status convert_to_f32(const void* src, io::SType dtype, std::size_t count, std::vector<float>& dst) {
    dst.resize(count);
    if (dtype == io::SType::F32) {
        std::memcpy(dst.data(), src, count * sizeof(float));
        return Status::make_ok();
    }
    if (dtype == io::SType::F16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (std::size_t i = 0; i < count; ++i) dst[i] = fp16_bits_to_f32(p[i]);
        return Status::make_ok();
    }
    if (dtype == io::SType::BF16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (std::size_t i = 0; i < count; ++i) dst[i] = bf16_bits_to_f32(p[i]);
        return Status::make_ok();
    }
    return Status::unsupported("unsupported vision tensor dtype for F32 conversion", __FILE__, __LINE__);
}

Status convert_to_bf16(const void* src, io::SType dtype, std::size_t count, std::vector<bf16_t>& dst) {
    dst.resize(count);
    if (dtype == io::SType::BF16) {
        std::memcpy(dst.data(), src, count * sizeof(bf16_t));
        return Status::make_ok();
    }
    if (dtype == io::SType::F16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (std::size_t i = 0; i < count; ++i) {
            dst[i] = bf16_t{f32_to_bf16_rne(fp16_bits_to_f32(p[i]))};
        }
        return Status::make_ok();
    }
    if (dtype == io::SType::F32) {
        const auto* p = static_cast<const float*>(src);
        for (std::size_t i = 0; i < count; ++i) {
            dst[i] = bf16_t{f32_to_bf16_rne(p[i])};
        }
        return Status::make_ok();
    }
    return Status::unsupported("unsupported vision tensor dtype for BF16 conversion", __FILE__, __LINE__);
}

template <typename T>
Result<T*> upload_to_arena(gpu::GpuArena& arena, const T* host_data, std::size_t count, hipStream_t stream) {
    const std::size_t bytes = count * sizeof(T);
    auto alloc = arena.allocate_aligned(bytes, 256u);
    if (!alloc.ok()) return alloc.status();
    void* dev_ptr = alloc.value().data();
    const hipError_t herr = hipMemcpyAsync(dev_ptr, host_data, bytes, hipMemcpyHostToDevice, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("vision weight H2D", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    return static_cast<T*>(dev_ptr);
}

struct VisualShardIndex {
    std::unordered_map<std::string, std::string> key_to_path;
    std::unordered_map<std::string, std::unique_ptr<io::SafetensorsReader>> readers;

    bool has(const std::string& key) const {
        return key_to_path.find(key) != key_to_path.end();
    }

    Result<io::SafetensorsReader*> reader_for(const std::string& key) {
        auto it = key_to_path.find(key);
        if (it == key_to_path.end()) {
            return Status::invalid_argument(("missing visual tensor: " + key).c_str(), __FILE__, __LINE__);
        }
        auto rit = readers.find(it->second);
        if (rit == readers.end()) {
            auto opened = io::SafetensorsReader::open(it->second);
            if (!opened.ok()) return opened.status();
            auto ptr = std::make_unique<io::SafetensorsReader>(opened.release());
            io::SafetensorsReader* raw = ptr.get();
            readers.emplace(it->second, std::move(ptr));
            return raw;
        }
        return rit->second.get();
    }
};

Status build_visual_index(const std::string& model_dir, VisualShardIndex& out) {
    const fs::path root(model_dir);
    const fs::path index_path = root / "model.safetensors.index.json";
    if (fs::is_regular_file(index_path)) {
        std::ifstream f(index_path);
        if (!f.is_open()) {
            return Status::invalid_argument("failed to open model.safetensors.index.json", __FILE__, __LINE__);
        }
        nlohmann::json j = nlohmann::json::parse(f, nullptr, false);
        if (j.is_discarded() || !j.contains("weight_map") || !j["weight_map"].is_object()) {
            return Status::invalid_argument("invalid model.safetensors.index.json", __FILE__, __LINE__);
        }
        for (const auto& [key, val] : j["weight_map"].items()) {
            if (key.rfind("model.visual.", 0) == 0 && val.is_string()) {
                out.key_to_path.emplace(key, (root / val.get<std::string>()).string());
            }
        }
        return Status::make_ok();
    }

    std::vector<fs::path> shards;
    for (const auto& entry : fs::directory_iterator(root)) {
        if (entry.is_regular_file() && entry.path().extension() == ".safetensors") {
            shards.push_back(entry.path());
        }
    }
    std::sort(shards.begin(), shards.end());
    for (const auto& sp : shards) {
        auto opened = io::SafetensorsReader::open(sp.string());
        if (!opened.ok()) return opened.status();
        auto keys = opened.value().list_tensors();
        if (!keys.ok()) return keys.status();
        bool any = false;
        for (const auto& k : keys.value()) {
            if (k.rfind("model.visual.", 0) == 0) {
                out.key_to_path.emplace(k, sp.string());
                any = true;
            }
        }
        if (any) {
            out.readers.emplace(sp.string(), std::make_unique<io::SafetensorsReader>(opened.release()));
        }
    }
    return Status::make_ok();
}

Result<float*> load_f32_vec(
    VisualShardIndex& idx,
    const std::string& key,
    uint32_t expected_len,
    gpu::GpuArena& arena,
    hipStream_t stream,
    bool allow_prefix_slice = false) {
    auto r = idx.reader_for(key);
    if (!r.ok()) return r.status();
    auto spec = r.value()->tensor_spec(key);
    if (!spec.ok()) return spec.status();
    std::size_t elems = 1u;
    for (std::size_t d : spec.value().shape) elems *= d;
    if (allow_prefix_slice ? (elems < expected_len) : (elems != expected_len)) {
        return Status::invalid_argument(("unexpected element count for " + key).c_str(), __FILE__, __LINE__);
    }
    std::size_t nbytes = 0u;
    auto data = r.value()->tensor_data(key, nbytes);
    if (!data.ok()) return data.status();
    std::vector<float> host;
    Status conv = convert_to_f32(data.value(), spec.value().dtype, elems, host);
    if (!conv.ok()) return conv;
    host.resize(expected_len);
    return upload_to_arena(arena, host.data(), host.size(), stream);
}

Result<bf16_t*> load_bf16_tensor(
    VisualShardIndex& idx,
    const std::string& key,
    std::size_t expected_elems,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    auto r = idx.reader_for(key);
    if (!r.ok()) return r.status();
    auto spec = r.value()->tensor_spec(key);
    if (!spec.ok()) return spec.status();
    std::size_t elems = 1u;
    for (std::size_t d : spec.value().shape) elems *= d;
    if (elems != expected_elems) {
        return Status::invalid_argument(("unexpected element count for " + key).c_str(), __FILE__, __LINE__);
    }
    std::size_t nbytes = 0u;
    auto data = r.value()->tensor_data(key, nbytes);
    if (!data.ok()) return data.status();
    std::vector<bf16_t> host;
    Status conv = convert_to_bf16(data.value(), spec.value().dtype, elems, host);
    if (!conv.ok()) return conv;
    return upload_to_arena(arena, host.data(), host.size(), stream);
}

Result<VisionLinearWeights> load_linear(
    VisualShardIndex& idx,
    const std::string& prefix,
    uint32_t out_features,
    uint32_t in_features,
    gpu::GpuArena& arena,
    hipStream_t stream,
    unsigned repack_threads) {
    VisionLinearWeights w{};
    w.in_features = in_features;
    w.out_features = out_features;

    const std::string trellis_key = prefix + ".trellis";
    const std::string weight_key = prefix + ".weight";
    const std::string bias_key = prefix + ".bias";

    if (idx.has(trellis_key)) {
        w.is_exl3 = true;
        auto rt = idx.reader_for(trellis_key);
        if (!rt.ok()) return rt.status();
        auto spec = rt.value()->tensor_spec(trellis_key);
        if (!spec.ok()) return spec.status();
        if (spec.value().shape.size() != 3u) {
            return Status::invalid_argument(("vision trellis must be 3D: " + trellis_key).c_str(), __FILE__, __LINE__);
        }
        const uint64_t kt = spec.value().shape[0];
        const uint64_t nt = spec.value().shape[1];
        const uint64_t words_per_tile = spec.value().shape[2];
        if (words_per_tile == 0u || (words_per_tile % 16u) != 0u) {
            return Status::unsupported(("vision trellis half-bit rate unsupported: " + trellis_key).c_str(), __FILE__, __LINE__);
        }
        const uint32_t bits = static_cast<uint32_t>(words_per_tile / 16u);
        if (bits != 4u && bits != 5u && bits != 6u) {
            return Status::unsupported(("vision trellis bits unsupported (expected 4/5/6): " + trellis_key).c_str(), __FILE__, __LINE__);
        }
        const uint32_t in_padded = static_cast<uint32_t>(kt * 16u);
        const uint32_t out_padded = static_cast<uint32_t>(nt * 16u);
        if (in_padded < in_features || out_padded < out_features ||
            (in_padded % 128u) != 0u || (out_padded % 128u) != 0u) {
            return Status::invalid_argument(("vision trellis shape invalid: " + trellis_key).c_str(), __FILE__, __LINE__);
        }
        w.bits = bits;
        w.in_padded = in_padded;
        w.out_padded = out_padded;

        // Validate mul1 marker if present.
        const std::string mul1_key = prefix + ".mul1";
        if (idx.has(mul1_key)) {
            auto rm = idx.reader_for(mul1_key);
            if (!rm.ok()) return rm.status();
            std::size_t mbytes = 0u;
            auto mdata = rm.value()->tensor_data(mul1_key, mbytes);
            if (!mdata.ok()) return mdata.status();
            if (mbytes != 4u) {
                return Status::invalid_argument(("invalid mul1 size: " + mul1_key).c_str(), __FILE__, __LINE__);
            }
            uint32_t mul1_val = 0u;
            std::memcpy(&mul1_val, mdata.value(), 4u);
            if (mul1_val != quantization::exl3::kExl3Mul24Multiplier) {
                return Status::unsupported(("vision EXL3 mul1 mismatch: " + mul1_key).c_str(), __FILE__, __LINE__);
            }
        }

        // Repack trellis from [kt][nt] -> [nt][kt] (n-major) and upload.
        std::size_t tbytes = 0u;
        auto tdata = rt.value()->tensor_data(trellis_key, tbytes);
        if (!tdata.ok()) return tdata.status();
        const std::size_t expected_tbytes = static_cast<std::size_t>(kt * nt * words_per_tile * 2u);
        if (tbytes != expected_tbytes) {
            return Status::invalid_argument(("vision trellis byte size mismatch: " + trellis_key).c_str(), __FILE__, __LINE__);
        }
        std::vector<uint16_t> repacked(tbytes / 2u);
        if (!quantization::exl3::exl3_tiles_to_nmajor_rate_x2(
                static_cast<const uint16_t*>(tdata.value()), kt, nt, 2u * bits,
                repacked.data(), repack_threads)) {
            return Status::invalid_argument(("vision trellis repack failed: " + trellis_key).c_str(), __FILE__, __LINE__);
        }
        auto dev_trellis = upload_to_arena(arena, repacked.data(), repacked.size(), stream);
        if (!dev_trellis.ok()) return dev_trellis.status();
        w.trellis = dev_trellis.value();

        // Load suh (F16 [in_padded]) and svh (F16 [out_padded]).
        const std::string suh_key = prefix + ".suh";
        const std::string svh_key = prefix + ".svh";
        {
            auto rsuh = idx.reader_for(suh_key);
            if (!rsuh.ok()) return rsuh.status();
            std::size_t sbytes = 0u;
            auto sdata = rsuh.value()->tensor_data(suh_key, sbytes);
            if (!sdata.ok()) return sdata.status();
            if (sbytes != static_cast<std::size_t>(in_padded) * 2u) {
                return Status::invalid_argument(("vision suh size mismatch: " + suh_key).c_str(), __FILE__, __LINE__);
            }
            auto dev_suh = upload_to_arena(arena, static_cast<const uint16_t*>(sdata.value()), in_padded, stream);
            if (!dev_suh.ok()) return dev_suh.status();
            w.suh = dev_suh.value();
        }
        {
            auto rsvh = idx.reader_for(svh_key);
            if (!rsvh.ok()) return rsvh.status();
            std::size_t sbytes = 0u;
            auto sdata = rsvh.value()->tensor_data(svh_key, sbytes);
            if (!sdata.ok()) return sdata.status();
            if (sbytes != static_cast<std::size_t>(out_padded) * 2u) {
                return Status::invalid_argument(("vision svh size mismatch: " + svh_key).c_str(), __FILE__, __LINE__);
            }
            auto dev_svh = upload_to_arena(arena, static_cast<const uint16_t*>(sdata.value()), out_padded, stream);
            if (!dev_svh.ok()) return dev_svh.status();
            w.svh = dev_svh.value();
        }

        auto dev_bias = load_f32_vec(idx, bias_key, out_features, arena, stream, /*allow_prefix_slice=*/true);
        if (!dev_bias.ok()) return dev_bias.status();
        w.bias = dev_bias.value();
        return w;
    }

    if (idx.has(weight_key)) {
        w.is_exl3 = false;
        w.in_padded = in_features;
        w.out_padded = out_features;
        auto dev_w = load_bf16_tensor(
            idx, weight_key, static_cast<std::size_t>(out_features) * in_features, arena, stream);
        if (!dev_w.ok()) return dev_w.status();
        w.weight_bf16 = dev_w.value();
        auto dev_bias = load_f32_vec(idx, bias_key, out_features, arena, stream, /*allow_prefix_slice=*/true);
        if (!dev_bias.ok()) return dev_bias.status();
        w.bias = dev_bias.value();
        return w;
    }

    return Status::invalid_argument(("missing vision linear weights for " + prefix).c_str(), __FILE__, __LINE__);
}

Status load_qkv_fallback_bf16(
    VisualShardIndex& idx,
    const std::string& bp,
    uint32_t hidden_size,
    gpu::GpuArena& arena,
    hipStream_t stream,
    VisionBlockWeights& blk) {
    const std::string wkey = bp + ".attn.qkv.weight";
    const std::string bkey = bp + ".attn.qkv.bias";
    auto rw = idx.reader_for(wkey);
    if (!rw.ok()) return rw.status();
    auto wspec = rw.value()->tensor_spec(wkey);
    if (!wspec.ok()) return wspec.status();
    std::size_t wbytes = 0u;
    auto wdata = rw.value()->tensor_data(wkey, wbytes);
    if (!wdata.ok()) return wdata.status();
    const std::size_t slice_elems = static_cast<std::size_t>(hidden_size) * hidden_size;
    std::vector<bf16_t> w_all;
    Status conv = convert_to_bf16(wdata.value(), wspec.value().dtype, 3u * slice_elems, w_all);
    if (!conv.ok()) return conv;

    auto rb = idx.reader_for(bkey);
    if (!rb.ok()) return rb.status();
    auto bspec = rb.value()->tensor_spec(bkey);
    if (!bspec.ok()) return bspec.status();
    std::size_t bbytes = 0u;
    auto bdata = rb.value()->tensor_data(bkey, bbytes);
    if (!bdata.ok()) return bdata.status();
    std::vector<float> b_all;
    conv = convert_to_f32(bdata.value(), bspec.value().dtype, 3u * hidden_size, b_all);
    if (!conv.ok()) return conv;

    VisionLinearWeights* dsts[3] = {&blk.q_proj, &blk.k_proj, &blk.v_proj};
    for (int i = 0; i < 3; ++i) {
        dsts[i]->is_exl3 = false;
        dsts[i]->in_features = hidden_size;
        dsts[i]->out_features = hidden_size;
        dsts[i]->in_padded = hidden_size;
        dsts[i]->out_padded = hidden_size;
        auto dw = upload_to_arena(arena, w_all.data() + static_cast<std::size_t>(i) * slice_elems, slice_elems, stream);
        if (!dw.ok()) return dw.status();
        dsts[i]->weight_bf16 = dw.value();
        auto db = upload_to_arena(arena, b_all.data() + static_cast<std::size_t>(i) * hidden_size, hidden_size, stream);
        if (!db.ok()) return db.status();
        dsts[i]->bias = db.value();
    }
    return Status::make_ok();
}

}  // namespace

Result<std::optional<VisionConfig>> detect_vision_config(const std::string& model_dir) {
    const fs::path cfg_path = fs::path(model_dir) / "config.json";
    if (!fs::is_regular_file(cfg_path)) {
        return std::optional<VisionConfig>{std::nullopt};
    }
    std::ifstream f(cfg_path);
    if (!f.is_open()) {
        return Status::invalid_argument("failed to open config.json", __FILE__, __LINE__);
    }
    nlohmann::json j = nlohmann::json::parse(f, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return std::optional<VisionConfig>{std::nullopt};
    }
    if (!j.contains("vision_config") || !j["vision_config"].is_object()) {
        return std::optional<VisionConfig>{std::nullopt};
    }
    const auto& vc = j["vision_config"];
    const std::string vtype = vc.value("model_type", std::string{});
    if (!vtype.empty() && vtype != "qwen4_moe_vision" && vtype != "qwen3_5_moe_vision" &&
        vtype != "qwen3_5_vision" && vtype != "qwen4_vision") {
        return std::optional<VisionConfig>{std::nullopt};
    }

    VisionConfig cfg{};
    cfg.depth = vc.value("depth", 27u);
    cfg.hidden_size = vc.value("hidden_size", 1152u);
    cfg.intermediate_size = vc.value("intermediate_size", 4304u);
    cfg.num_heads = vc.value("num_heads", 16u);
    cfg.out_hidden_size = vc.value("out_hidden_size", 2048u);
    cfg.patch_size = vc.value("patch_size", 16u);
    cfg.temporal_patch_size = vc.value("temporal_patch_size", 2u);
    cfg.in_channels = vc.value("in_channels", 3u);
    cfg.spatial_merge_size = vc.value("spatial_merge_size", 2u);
    cfg.num_position_embeddings = vc.value("num_position_embeddings", 2304u);

    if (cfg.depth == 0u || cfg.hidden_size == 0u || cfg.num_heads == 0u ||
        (cfg.hidden_size % cfg.num_heads) != 0u || cfg.head_dim() > 96u ||
        (cfg.head_dim() % 4u) != 0u) {
        return Status::unsupported("unsupported Qwen4 vision_config geometry", __FILE__, __LINE__);
    }
    const uint32_t side = cfg.num_grid_per_side();
    if (side * side != cfg.num_position_embeddings) {
        return Status::unsupported("vision num_position_embeddings must be a perfect square", __FILE__, __LINE__);
    }

    // Verify model.visual.* tensors actually exist in checkpoint shards.
    VisualShardIndex idx;
    Status ist = build_visual_index(model_dir, idx);
    if (!ist.ok()) return ist;
    if (!idx.has("model.visual.patch_embed.proj.weight")) {
        return std::optional<VisionConfig>{std::nullopt};
    }
    return std::optional<VisionConfig>{cfg};
}

Result<VisionWeights> load_vision_weights(
    const std::string& model_dir,
    const VisionConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    VisualShardIndex idx;
    Status st = build_visual_index(model_dir, idx);
    if (!st.ok()) return st;

    const std::size_t arena_before = arena.used();
    const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));

    VisionWeights out{};
    out.config = config;

    // patch_embed & pos_embed
    {
        auto pw = load_bf16_tensor(
            idx, "model.visual.patch_embed.proj.weight",
            static_cast<std::size_t>(config.hidden_size) * config.patch_dim(), arena, stream);
        if (!pw.ok()) return pw.status();
        out.patch_embed_w = pw.value();

        auto pb = load_f32_vec(idx, "model.visual.patch_embed.proj.bias", config.hidden_size, arena, stream);
        if (!pb.ok()) return pb.status();
        out.patch_embed_b = pb.value();

        auto pe = load_bf16_tensor(
            idx, "model.visual.pos_embed.weight",
            static_cast<std::size_t>(config.num_position_embeddings) * config.hidden_size, arena, stream);
        if (!pe.ok()) return pe.status();
        out.pos_embed = pe.value();
    }

    // 27 ViT blocks
    out.blocks.resize(config.depth);
    for (uint32_t i = 0u; i < config.depth; ++i) {
        const std::string bp = "model.visual.blocks." + std::to_string(i);
        VisionBlockWeights& blk = out.blocks[i];

        auto n1w = load_f32_vec(idx, bp + ".norm1.weight", config.hidden_size, arena, stream);
        if (!n1w.ok()) return n1w.status();
        blk.norm1_w = n1w.value();
        auto n1b = load_f32_vec(idx, bp + ".norm1.bias", config.hidden_size, arena, stream);
        if (!n1b.ok()) return n1b.status();
        blk.norm1_b = n1b.value();

        auto n2w = load_f32_vec(idx, bp + ".norm2.weight", config.hidden_size, arena, stream);
        if (!n2w.ok()) return n2w.status();
        blk.norm2_w = n2w.value();
        auto n2b = load_f32_vec(idx, bp + ".norm2.bias", config.hidden_size, arena, stream);
        if (!n2b.ok()) return n2b.status();
        blk.norm2_b = n2b.value();

        // Prefer compact EXL3 6-bit q_proj/k_proj/v_proj (~77 MiB) over BF16 qkv (~205 MiB) to save ~128 MiB VRAM!
        if (idx.has(bp + ".attn.q_proj.trellis") &&
            idx.has(bp + ".attn.k_proj.trellis") &&
            idx.has(bp + ".attn.v_proj.trellis")) {
            auto qp = load_linear(idx, bp + ".attn.q_proj", config.hidden_size, config.hidden_size, arena, stream, threads);
            if (!qp.ok()) return qp.status();
            blk.q_proj = qp.value();
            auto kp = load_linear(idx, bp + ".attn.k_proj", config.hidden_size, config.hidden_size, arena, stream, threads);
            if (!kp.ok()) return kp.status();
            blk.k_proj = kp.value();
            auto vp = load_linear(idx, bp + ".attn.v_proj", config.hidden_size, config.hidden_size, arena, stream, threads);
            if (!vp.ok()) return vp.status();
            blk.v_proj = vp.value();
        } else {
            Status qst = load_qkv_fallback_bf16(idx, bp, config.hidden_size, arena, stream, blk);
            if (!qst.ok()) return qst;
        }

        auto pr = load_linear(idx, bp + ".attn.proj", config.hidden_size, config.hidden_size, arena, stream, threads);
        if (!pr.ok()) return pr.status();
        blk.proj = pr.value();

        auto fc1 = load_linear(idx, bp + ".mlp.linear_fc1", config.intermediate_size, config.hidden_size, arena, stream, threads);
        if (!fc1.ok()) return fc1.status();
        blk.fc1 = fc1.value();

        auto fc2 = load_linear(idx, bp + ".mlp.linear_fc2", config.hidden_size, config.intermediate_size, arena, stream, threads);
        if (!fc2.ok()) return fc2.status();
        blk.fc2 = fc2.value();
    }

    // PatchMerger
    {
        auto mnw = load_f32_vec(idx, "model.visual.merger.norm.weight", config.hidden_size, arena, stream);
        if (!mnw.ok()) return mnw.status();
        out.merger_norm_w = mnw.value();

        auto mnb = load_f32_vec(idx, "model.visual.merger.norm.bias", config.hidden_size, arena, stream);
        if (!mnb.ok()) return mnb.status();
        out.merger_norm_b = mnb.value();

        const uint32_t mdim = config.merged_dim();
        auto m1 = load_linear(idx, "model.visual.merger.linear_fc1", mdim, mdim, arena, stream, threads);
        if (!m1.ok()) return m1.status();
        out.merger_fc1 = m1.value();

        auto m2 = load_linear(idx, "model.visual.merger.linear_fc2", config.out_hidden_size, mdim, arena, stream, threads);
        if (!m2.ok()) return m2.status();
        out.merger_fc2 = m2.value();
    }

    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("vision weight load sync", hipGetErrorString(sync_err), __FILE__, __LINE__);
    }

    out.arena_bytes = arena.used() - arena_before;
    return out;
}

}  // namespace shelf::models::qwen4::vision
