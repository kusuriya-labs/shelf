#include "shelf/models/muse_glimmer/vision/vision_weights.h"

#include <shelf/io/safetensors_reader.h>
#include <shelf/weights/exl3_linear_loader.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>
#include <unordered_map>

namespace shelf::models::muse_glimmer::vision {

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kMaxVisionHeadDim = 96u;
constexpr uint32_t kMaxMergeSize = 4u;
constexpr std::size_t kStagingFlushBytes = 32u * 1024u * 1024u;

std::size_t align_up_256(std::size_t v) noexcept {
    return (v + 255u) & ~static_cast<std::size_t>(255u);
}

bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

std::size_t dtype_elem_bytes(io::SType dtype) noexcept {
    switch (dtype) {
        case io::SType::F32: return 4u;
        case io::SType::F16:
        case io::SType::BF16: return 2u;
        default: return 0u;
    }
}

bool compute_shape_elems(const std::vector<std::size_t>& shape, std::size_t& out) noexcept {
    uint64_t prod = 1u;
    for (std::size_t d : shape) {
        if (!checked_mul_u64(prod, static_cast<uint64_t>(d), prod)) return false;
    }
    if (prod > std::numeric_limits<std::size_t>::max()) return false;
    out = static_cast<std::size_t>(prod);
    return true;
}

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
        for (std::size_t i = 0u; i < count; ++i) dst[i] = fp16_bits_to_f32(p[i]);
        return Status::make_ok();
    }
    if (dtype == io::SType::BF16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (std::size_t i = 0u; i < count; ++i) dst[i] = bf16_bits_to_f32(p[i]);
        return Status::make_ok();
    }
    return Status::unsupported(
        "unsupported muse_glimmer vision tensor dtype for F32 conversion", __FILE__, __LINE__);
}

Status convert_to_bf16(const void* src, io::SType dtype, std::size_t count, std::vector<bf16_t>& dst) {
    dst.resize(count);
    if (dtype == io::SType::BF16) {
        std::memcpy(dst.data(), src, count * sizeof(bf16_t));
        return Status::make_ok();
    }
    if (dtype == io::SType::F16) {
        const auto* p = static_cast<const uint16_t*>(src);
        for (std::size_t i = 0u; i < count; ++i) {
            dst[i] = bf16_t{f32_to_bf16_rne(fp16_bits_to_f32(p[i]))};
        }
        return Status::make_ok();
    }
    if (dtype == io::SType::F32) {
        const auto* p = static_cast<const float*>(src);
        for (std::size_t i = 0u; i < count; ++i) {
            dst[i] = bf16_t{f32_to_bf16_rne(p[i])};
        }
        return Status::make_ok();
    }
    return Status::unsupported(
        "unsupported muse_glimmer vision tensor dtype for BF16 conversion", __FILE__, __LINE__);
}

bool is_muse_vision_key(const std::string& key) noexcept {
    return key.rfind("model.vision_tower.", 0) == 0 ||
           key.rfind("model.vision_adapter.", 0) == 0 ||
           key.rfind("model.vision_projection.", 0) == 0;
}

struct StagingUploadContext {
    std::vector<std::vector<uint8_t>> buffers;
    std::size_t queued_bytes = 0u;

    Status flush(hipStream_t stream) {
        if (buffers.empty()) return Status::make_ok();
        const hipError_t err = hipStreamSynchronize(stream);
        buffers.clear();
        queued_bytes = 0u;
        if (err != hipSuccess) {
            return Status::hip_error(
                "muse_glimmer vision weight staging sync", hipGetErrorString(err),
                __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
};

struct StreamSyncOnExit {
    hipStream_t stream = nullptr;
    bool active = true;
    ~StreamSyncOnExit() {
        if (active) {
            (void)hipStreamSynchronize(stream);
        }
    }
};

template <typename T>
Result<T*> upload_to_arena(
    gpu::GpuArena& arena,
    const T* host_data,
    std::size_t count,
    hipStream_t stream,
    StagingUploadContext& staging) {
    const std::size_t bytes = count * sizeof(T);
    auto alloc = arena.allocate_aligned(bytes, 256u);
    if (!alloc.ok()) return alloc.status();
    std::vector<uint8_t> copy(bytes);
    if (bytes > 0u) {
        std::memcpy(copy.data(), host_data, bytes);
    }
    void* dev_ptr = alloc.value().data();
    const hipError_t herr =
        hipMemcpyAsync(dev_ptr, copy.data(), bytes, hipMemcpyHostToDevice, stream);
    if (herr != hipSuccess) {
        return Status::hip_error(
            "muse_glimmer vision weight H2D", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    staging.queued_bytes += bytes;
    staging.buffers.push_back(std::move(copy));
    if (staging.queued_bytes >= kStagingFlushBytes) {
        Status fst = staging.flush(stream);
        if (!fst.ok()) return fst;
    }
    return static_cast<T*>(dev_ptr);
}

struct VisionShardIndex {
    std::unordered_map<std::string, std::string> key_to_path;
    std::unordered_map<std::string, std::unique_ptr<io::SafetensorsReader>> readers;

    bool has(const std::string& key) const {
        return key_to_path.find(key) != key_to_path.end();
    }

    Result<io::SafetensorsReader*> reader_for(const std::string& key) {
        auto it = key_to_path.find(key);
        if (it == key_to_path.end()) {
            return Status::invalid_argument(
                ("missing muse_glimmer vision tensor: " + key).c_str(), __FILE__, __LINE__);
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

Status build_vision_index(const std::string& model_dir, VisionShardIndex& out) {
    const fs::path root(model_dir);
    const fs::path index_path = root / "model.safetensors.index.json";
    if (fs::is_regular_file(index_path)) {
        std::ifstream f(index_path);
        if (!f.is_open()) {
            return Status::invalid_argument(
                "failed to open model.safetensors.index.json", __FILE__, __LINE__);
        }
        nlohmann::json j = nlohmann::json::parse(f, nullptr, false);
        if (j.is_discarded() || !j.contains("weight_map") || !j["weight_map"].is_object()) {
            return Status::invalid_argument(
                "invalid model.safetensors.index.json", __FILE__, __LINE__);
        }
        for (const auto& [key, val] : j["weight_map"].items()) {
            if (is_muse_vision_key(key) && val.is_string()) {
                const fs::path rel(val.get<std::string>());
                if (rel.is_absolute()) continue;
                bool has_parent = false;
                for (const auto& part : rel) {
                    if (part == "..") {
                        has_parent = true;
                        break;
                    }
                }
                if (has_parent) continue;
                const fs::path shard = root / rel;
                if (fs::is_regular_file(shard)) {
                    out.key_to_path.emplace(key, shard.string());
                }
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
            if (is_muse_vision_key(k)) {
                out.key_to_path.emplace(k, sp.string());
                any = true;
            }
        }
        if (any) {
            out.readers.emplace(
                sp.string(), std::make_unique<io::SafetensorsReader>(opened.release()));
        }
    }
    return Status::make_ok();
}

Result<float*> load_f32_vec(
    VisionShardIndex& idx,
    const std::string& key,
    uint32_t expected_len,
    gpu::GpuArena& arena,
    hipStream_t stream,
    StagingUploadContext& staging,
    bool allow_prefix_slice = false) {
    auto r = idx.reader_for(key);
    if (!r.ok()) return r.status();
    auto spec = r.value()->tensor_spec(key);
    if (!spec.ok()) return spec.status();
    std::size_t elems = 0u;
    if (!compute_shape_elems(spec.value().shape, elems)) {
        return Status::invalid_argument(("shape overflow for " + key).c_str(), __FILE__, __LINE__);
    }
    if (allow_prefix_slice ? (elems < expected_len) : (elems != expected_len)) {
        return Status::invalid_argument(
            ("unexpected element count for " + key).c_str(), __FILE__, __LINE__);
    }
    const std::size_t eb = dtype_elem_bytes(spec.value().dtype);
    if (eb == 0u) {
        return Status::unsupported(("unsupported dtype for " + key).c_str(), __FILE__, __LINE__);
    }
    std::size_t nbytes = 0u;
    auto data = r.value()->tensor_data(key, nbytes);
    if (!data.ok()) return data.status();
    uint64_t expected_bytes = 0u;
    if (!checked_mul_u64(elems, eb, expected_bytes) || nbytes != expected_bytes) {
        return Status::invalid_argument(
            ("byte size mismatch for " + key).c_str(), __FILE__, __LINE__);
    }
    std::vector<float> host;
    Status conv = convert_to_f32(data.value(), spec.value().dtype, elems, host);
    if (!conv.ok()) return conv;
    host.resize(expected_len);
    return upload_to_arena(arena, host.data(), host.size(), stream, staging);
}

Result<bf16_t*> load_bf16_tensor(
    VisionShardIndex& idx,
    const std::string& key,
    std::size_t expected_elems,
    gpu::GpuArena& arena,
    hipStream_t stream,
    StagingUploadContext& staging) {
    auto r = idx.reader_for(key);
    if (!r.ok()) return r.status();
    auto spec = r.value()->tensor_spec(key);
    if (!spec.ok()) return spec.status();
    std::size_t elems = 0u;
    if (!compute_shape_elems(spec.value().shape, elems) || elems != expected_elems) {
        return Status::invalid_argument(
            ("unexpected element count for " + key).c_str(), __FILE__, __LINE__);
    }
    const std::size_t eb = dtype_elem_bytes(spec.value().dtype);
    if (eb == 0u) {
        return Status::unsupported(("unsupported dtype for " + key).c_str(), __FILE__, __LINE__);
    }
    std::size_t nbytes = 0u;
    auto data = r.value()->tensor_data(key, nbytes);
    if (!data.ok()) return data.status();
    uint64_t expected_bytes = 0u;
    if (!checked_mul_u64(elems, eb, expected_bytes) || nbytes != expected_bytes) {
        return Status::invalid_argument(
            ("byte size mismatch for " + key).c_str(), __FILE__, __LINE__);
    }
    std::vector<bf16_t> host;
    Status conv = convert_to_bf16(data.value(), spec.value().dtype, elems, host);
    if (!conv.ok()) return conv;
    return upload_to_arena(arena, host.data(), host.size(), stream, staging);
}

Result<bf16_t*> load_bf16_matrix_padded_cols(
    VisionShardIndex& idx,
    const std::string& key,
    uint32_t rows,
    uint32_t cols,
    uint32_t cols_padded,
    gpu::GpuArena& arena,
    hipStream_t stream,
    StagingUploadContext& staging) {
    auto r = idx.reader_for(key);
    if (!r.ok()) return r.status();
    auto spec = r.value()->tensor_spec(key);
    if (!spec.ok()) return spec.status();
    std::size_t elems = 0u;
    const std::size_t expected_elems = static_cast<std::size_t>(rows) * cols;
    if (!compute_shape_elems(spec.value().shape, elems) || elems != expected_elems) {
        return Status::invalid_argument(
            ("unexpected element count for " + key).c_str(), __FILE__, __LINE__);
    }
    const std::size_t eb = dtype_elem_bytes(spec.value().dtype);
    if (eb == 0u) {
        return Status::unsupported(("unsupported dtype for " + key).c_str(), __FILE__, __LINE__);
    }
    std::size_t nbytes = 0u;
    auto data = r.value()->tensor_data(key, nbytes);
    if (!data.ok()) return data.status();
    uint64_t expected_bytes = 0u;
    if (!checked_mul_u64(elems, eb, expected_bytes) || nbytes != expected_bytes) {
        return Status::invalid_argument(
            ("byte size mismatch for " + key).c_str(), __FILE__, __LINE__);
    }
    std::vector<bf16_t> raw;
    Status conv = convert_to_bf16(data.value(), spec.value().dtype, elems, raw);
    if (!conv.ok()) return conv;
    if (cols == cols_padded) {
        return upload_to_arena(arena, raw.data(), raw.size(), stream, staging);
    }
    std::vector<bf16_t> padded(static_cast<std::size_t>(rows) * cols_padded, bf16_t{0u});
    for (uint32_t row = 0u; row < rows; ++row) {
        std::memcpy(
            padded.data() + static_cast<std::size_t>(row) * cols_padded,
            raw.data() + static_cast<std::size_t>(row) * cols,
            static_cast<std::size_t>(cols) * sizeof(bf16_t));
    }
    return upload_to_arena(arena, padded.data(), padded.size(), stream, staging);
}

Result<VisionLinearWeights> load_linear(
    VisionShardIndex& idx,
    const std::string& prefix,
    uint32_t out_features,
    uint32_t in_features,
    bool require_bias,
    bool allow_in_padding,
    bool allow_out_padding,
    gpu::GpuArena& arena,
    hipStream_t stream,
    unsigned repack_threads,
    StagingUploadContext& staging) {
    VisionLinearWeights w{};
    w.in_features = in_features;
    w.out_features = out_features;

    const std::string weight_key = prefix + ".weight";
    const std::string bias_key = prefix + ".bias";

    if (weights::has_exl3_linear_prefix(idx.key_to_path, prefix)) {
        const weights::Exl3LinearTensorNames names = weights::make_exl3_linear_tensor_names(prefix);
        auto rt = idx.reader_for(names.trellis);
        if (!rt.ok()) return rt.status();
        auto rsuh = idx.reader_for(names.suh);
        if (!rsuh.ok()) return rsuh.status();
        auto rsvh = idx.reader_for(names.svh);
        if (!rsvh.ok()) return rsvh.status();
        io::SafetensorsReader* rmul1 = nullptr;
        if (idx.has(names.mul1)) {
            auto rm = idx.reader_for(names.mul1);
            if (!rm.ok()) return rm.status();
            rmul1 = rm.value();
        }
        const std::size_t prev_count = staging.buffers.size();
        auto up = weights::load_exl3_linear_from_readers(
            *rt.value(), *rsuh.value(), *rsvh.value(), rmul1,
            prefix, out_features, in_features, allow_in_padding, allow_out_padding,
            arena, stream, repack_threads, staging.buffers);
        if (!up.ok()) return up.status();
        for (std::size_t bi = prev_count; bi < staging.buffers.size(); ++bi) {
            staging.queued_bytes += staging.buffers[bi].size();
        }
        if (staging.queued_bytes >= kStagingFlushBytes) {
            Status fst = staging.flush(stream);
            if (!fst.ok()) return fst;
        }
        w.is_exl3 = true;
        w.trellis = up.value().trellis;
        w.suh = up.value().suh;
        w.svh = up.value().svh;
        w.bits = up.value().bits;
        w.in_padded = up.value().in_padded;
        w.out_padded = up.value().out_padded;

        if (require_bias) {
            auto dev_bias = load_f32_vec(
                idx, bias_key, out_features, arena, stream, staging, /*allow_prefix_slice=*/true);
            if (!dev_bias.ok()) return dev_bias.status();
            w.bias = dev_bias.value();
        }
        return w;
    }

    if (idx.has(weight_key)) {
        w.is_exl3 = false;
        w.in_padded = in_features;
        w.out_padded = out_features;
        auto dev_w = load_bf16_tensor(
            idx, weight_key, static_cast<std::size_t>(out_features) * in_features,
            arena, stream, staging);
        if (!dev_w.ok()) return dev_w.status();
        w.weight_bf16 = dev_w.value();
        if (require_bias) {
            auto dev_bias = load_f32_vec(
                idx, bias_key, out_features, arena, stream, staging, /*allow_prefix_slice=*/true);
            if (!dev_bias.ok()) return dev_bias.status();
            w.bias = dev_bias.value();
        }
        return w;
    }

    return Status::invalid_argument(
        ("missing muse_glimmer vision linear weights for " + prefix).c_str(),
        __FILE__, __LINE__);
}

Result<std::size_t> estimate_linear_bytes(
    VisionShardIndex& idx,
    const std::string& prefix,
    uint32_t out_features,
    uint32_t in_features,
    bool require_bias,
    bool allow_in_padding,
    bool allow_out_padding,
    VisionWeightsEstimate& acc,
    uint32_t* out_padded_opt = nullptr,
    uint32_t* in_padded_opt = nullptr) {
    const std::size_t bias_bytes =
        require_bias ? align_up_256(static_cast<std::size_t>(out_features) * sizeof(float)) : 0u;
    if (weights::has_exl3_linear_prefix(idx.key_to_path, prefix)) {
        const weights::Exl3LinearTensorNames names = weights::make_exl3_linear_tensor_names(prefix);
        auto rt = idx.reader_for(names.trellis);
        if (!rt.ok()) return rt.status();
        auto sp = weights::inspect_exl3_linear_from_reader(
            *rt.value(), prefix, out_features, in_features, allow_in_padding, allow_out_padding);
        if (!sp.ok()) return sp.status();
        acc.max_out_padded = std::max(acc.max_out_padded, sp.value().out_padded);
        acc.max_exl3_dense_bytes = std::max(
            acc.max_exl3_dense_bytes,
            static_cast<std::size_t>(sp.value().in_padded) * sp.value().out_padded);
        if (out_padded_opt != nullptr) *out_padded_opt = sp.value().out_padded;
        if (in_padded_opt != nullptr) *in_padded_opt = sp.value().in_padded;
        return sp.value().arena_bytes + bias_bytes;
    }
    if (idx.has(prefix + ".weight")) {
        acc.max_out_padded = std::max(acc.max_out_padded, out_features);
        if (out_padded_opt != nullptr) *out_padded_opt = out_features;
        if (in_padded_opt != nullptr) *in_padded_opt = in_features;
        return align_up_256(
                   static_cast<std::size_t>(out_features) * in_features * sizeof(bf16_t)) +
               bias_bytes;
    }
    return Status::invalid_argument(
        ("missing muse_glimmer vision linear weights for " + prefix).c_str(),
        __FILE__, __LINE__);
}

}  // namespace

Status validate_vision_config(const VisionConfig& cfg, uint32_t expected_text_hidden_size) {
    if (cfg.num_hidden_layers == 0u || cfg.hidden_size == 0u || cfg.intermediate_size == 0u ||
        cfg.num_attention_heads == 0u || cfg.patch_size == 0u || cfg.patch_temporal == 0u ||
        cfg.in_channels == 0u || cfg.merge_size == 0u || cfg.pos_emb_height == 0u ||
        cfg.pos_emb_width == 0u || cfg.max_position_embeddings == 0u ||
        cfg.out_hidden_size == 0u || cfg.projector_hidden_size == 0u ||
        cfg.text_hidden_size == 0u) {
        return Status::unsupported(
            "unsupported muse_glimmer vision_config zero dimension", __FILE__, __LINE__);
    }
    if (cfg.in_channels != 3u) {
        return Status::unsupported(
            "muse_glimmer vision requires 3 RGB channels", __FILE__, __LINE__);
    }
    if (cfg.merge_size > kMaxMergeSize) {
        return Status::unsupported(
            "unsupported muse_glimmer vision merge_size (> 4)", __FILE__, __LINE__);
    }
    if ((cfg.hidden_size % cfg.num_attention_heads) != 0u) {
        return Status::unsupported(
            "muse_glimmer vision hidden_size must be divisible by num_attention_heads",
            __FILE__, __LINE__);
    }
    const uint32_t hd = cfg.head_dim();
    if (hd == 0u || hd > kMaxVisionHeadDim || (hd % 4u) != 0u) {
        return Status::unsupported(
            "unsupported muse_glimmer vision head_dim (must be divisible by 4 and <= 96)",
            __FILE__, __LINE__);
    }
    if (!std::isfinite(cfg.layer_norm_eps) || cfg.layer_norm_eps <= 0.0f ||
        !std::isfinite(cfg.text_rms_norm_eps) || cfg.text_rms_norm_eps <= 0.0f ||
        !std::isfinite(cfg.rope_theta) || cfg.rope_theta <= 0.0f) {
        return Status::unsupported(
            "invalid muse_glimmer vision eps or rope_theta", __FILE__, __LINE__);
    }
    uint64_t pd = 0u;
    uint64_t p2 = 0u;
    if (!checked_mul_u64(cfg.patch_size, cfg.patch_size, p2) ||
        !checked_mul_u64(cfg.in_channels, cfg.patch_temporal, pd) ||
        !checked_mul_u64(pd, p2, pd) ||
        pd == 0u || pd > 16384u) {
        return Status::unsupported(
            "unsupported muse_glimmer vision patch_dim", __FILE__, __LINE__);
    }
    uint64_t pos_elems = 0u;
    if (!checked_mul_u64(cfg.pos_emb_height, cfg.pos_emb_width, pos_elems) ||
        pos_elems != cfg.max_position_embeddings ||
        pos_elems > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        return Status::unsupported(
            "muse_glimmer vision pos_emb_height * pos_emb_width must match max_position_embeddings",
            __FILE__, __LINE__);
    }
    uint64_t m2 = 0u;
    uint64_t md = 0u;
    if (!checked_mul_u64(cfg.merge_size, cfg.merge_size, m2) ||
        !checked_mul_u64(cfg.hidden_size, m2, md) ||
        md != cfg.out_hidden_size) {
        return Status::unsupported(
            "muse_glimmer out_hidden_size must equal hidden_size * merge_size^2",
            __FILE__, __LINE__);
    }
    if (cfg.is_full_attention.size() != cfg.num_hidden_layers) {
        return Status::unsupported(
            "muse_glimmer vision layer_types length must match num_hidden_layers",
            __FILE__, __LINE__);
    }
    if (expected_text_hidden_size != 0u && cfg.text_hidden_size != expected_text_hidden_size) {
        return Status::unsupported(
            "muse_glimmer vision_projection width does not match text hidden_size",
            __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<std::optional<VisionConfig>> detect_vision_config(
    const std::string& model_dir,
    uint32_t expected_text_hidden_size) {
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
    if (j.value("language_model_only", false)) {
        return std::optional<VisionConfig>{std::nullopt};
    }
    if (!j.contains("vision_config") || !j["vision_config"].is_object()) {
        return std::optional<VisionConfig>{std::nullopt};
    }
    const auto& vc = j["vision_config"];
    if (vc.value("model_type", std::string{}) != "muse_glimmer_vision") {
        return std::optional<VisionConfig>{std::nullopt};
    }

    const std::string hidden_act = vc.value("hidden_act", std::string{"gelu"});
    const std::string proj_act = j.value("projector_hidden_act", std::string{"gelu"});
    if (hidden_act != "gelu" || proj_act != "gelu") {
        return Status::unsupported(
            "muse_glimmer vision only supports gelu activation", __FILE__, __LINE__);
    }

    const auto& tc = (j.contains("text_config") && j["text_config"].is_object())
        ? j["text_config"] : j;

    VisionConfig cfg{};
    cfg.num_hidden_layers = vc.value("num_hidden_layers", 50u);
    cfg.hidden_size = vc.value("hidden_size", 1536u);
    cfg.intermediate_size = vc.value("intermediate_size", 8960u);
    cfg.num_attention_heads = vc.value("num_attention_heads", 16u);
    cfg.patch_size = vc.value("patch_size", 14u);
    cfg.patch_temporal = vc.value("patch_temporal", 2u);
    cfg.in_channels = vc.value("in_channels", 3u);
    cfg.merge_size = vc.value("merge_size", 2u);
    cfg.pos_emb_height = vc.value("pos_emb_height", 32u);
    cfg.pos_emb_width = vc.value("pos_emb_width", 32u);
    cfg.max_position_embeddings = vc.value(
        "max_position_embeddings", cfg.pos_emb_height * cfg.pos_emb_width);
    cfg.out_hidden_size = j.value(
        "out_hidden_size", cfg.hidden_size * cfg.merge_size * cfg.merge_size);
    cfg.projector_hidden_size = j.value("projector_hidden_size", 4096u);
    cfg.text_hidden_size = tc.value("hidden_size", expected_text_hidden_size);
    cfg.layer_norm_eps = vc.value("layer_norm_eps", 1e-5f);
    cfg.text_rms_norm_eps = tc.value("rms_norm_eps", 1e-5f);
    cfg.use_ij_pos_encoding = vc.value("use_ij_pos_encoding", false);
    if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object()) {
        cfg.rope_theta = vc["rope_parameters"].value("rope_theta", 10000.0f);
    } else {
        cfg.rope_theta = vc.value("rope_theta", 10000.0f);
    }

    if (!vc.contains("layer_types") || !vc["layer_types"].is_array()) {
        return Status::unsupported(
            "muse_glimmer vision_config missing layer_types array", __FILE__, __LINE__);
    }
    cfg.is_full_attention.clear();
    cfg.is_full_attention.reserve(vc["layer_types"].size());
    for (const auto& entry : vc["layer_types"]) {
        if (!entry.is_string()) {
            return Status::unsupported(
                "muse_glimmer vision layer_types must contain strings", __FILE__, __LINE__);
        }
        const std::string lt = entry.get<std::string>();
        if (lt == "full_attention") {
            cfg.is_full_attention.push_back(1u);
        } else if (lt == "window_attention") {
            cfg.is_full_attention.push_back(0u);
        } else {
            return Status::unsupported(
                ("unsupported muse_glimmer vision layer_type: " + lt).c_str(),
                __FILE__, __LINE__);
        }
    }

    Status vst = validate_vision_config(cfg, expected_text_hidden_size);
    if (!vst.ok()) return vst;

    VisionShardIndex idx;
    Status ist = build_vision_index(model_dir, idx);
    if (!ist.ok()) return ist;
    const bool has_adapter =
        (idx.has("model.vision_adapter.fc1.weight") ||
         weights::has_exl3_linear_prefix(idx.key_to_path, "model.vision_adapter.fc1")) &&
        (idx.has("model.vision_adapter.fc2.weight") ||
         weights::has_exl3_linear_prefix(idx.key_to_path, "model.vision_adapter.fc2")) &&
        (idx.has("model.vision_projection.weight") ||
         weights::has_exl3_linear_prefix(idx.key_to_path, "model.vision_projection"));
    if (!idx.has("model.vision_tower.patch_embedder.patch_embedding.weight") ||
        !idx.has("model.vision_tower.patch_embedder.position_embedding_table.weight") ||
        !idx.has("model.vision_tower.ln_pre.weight") ||
        !idx.has("model.vision_tower.ln_pre.bias") ||
        !idx.has("model.vision_tower.ln_post.weight") ||
        !idx.has("model.vision_tower.ln_post.bias") ||
        !idx.has("model.vision_tower.layers.0.norm1.weight") ||
        !has_adapter) {
        return std::optional<VisionConfig>{std::nullopt};
    }
    return std::optional<VisionConfig>{cfg};
}

Result<VisionWeightsEstimate> estimate_vision_weights(
    const std::string& model_dir,
    const VisionConfig& config) {
    Status vst = validate_vision_config(config);
    if (!vst.ok()) return vst;

    VisionShardIndex idx;
    Status st = build_vision_index(model_dir, idx);
    if (!st.ok()) return st;

    VisionWeightsEstimate est{};
    est.max_fc1_out_padded = config.intermediate_size;
    est.max_out_padded = std::max({
        config.hidden_size,
        config.intermediate_size,
        config.out_hidden_size,
        config.projector_hidden_size,
        config.text_hidden_size,
    });

    std::size_t bytes = 0u;
    bytes += align_up_256(
        static_cast<std::size_t>(config.hidden_size) * config.patch_dim_padded() * sizeof(bf16_t));
    bytes += align_up_256(
        static_cast<std::size_t>(config.max_position_embeddings) * config.hidden_size * sizeof(bf16_t));
    // ln_pre + ln_post (4 vectors)
    bytes += 4u * align_up_256(static_cast<std::size_t>(config.hidden_size) * sizeof(float));

    for (uint32_t i = 0u; i < config.num_hidden_layers; ++i) {
        const std::string bp = "model.vision_tower.layers." + std::to_string(i);
        bytes += 4u * align_up_256(static_cast<std::size_t>(config.hidden_size) * sizeof(float));

        for (const char* sub : {".attn.q_proj", ".attn.k_proj", ".attn.v_proj", ".attn.proj"}) {
            auto lb = estimate_linear_bytes(
                idx, bp + sub, config.hidden_size, config.hidden_size,
                /*require_bias=*/true, false, false, est);
            if (!lb.ok()) return lb.status();
            bytes += lb.value();
        }

        uint32_t fc1_out_pad = 0u;
        auto f1b = estimate_linear_bytes(
            idx, bp + ".mlp.fc1", config.intermediate_size, config.hidden_size,
            /*require_bias=*/true, false, true, est, &fc1_out_pad, nullptr);
        if (!f1b.ok()) return f1b.status();
        bytes += f1b.value();
        est.max_fc1_out_padded = std::max(est.max_fc1_out_padded, fc1_out_pad);

        uint32_t fc2_in_pad = 0u;
        auto f2b = estimate_linear_bytes(
            idx, bp + ".mlp.fc2", config.hidden_size, config.intermediate_size,
            /*require_bias=*/true, true, false, est, nullptr, &fc2_in_pad);
        if (!f2b.ok()) return f2b.status();
        if (fc2_in_pad != fc1_out_pad) {
            return Status::unsupported(
                "muse_glimmer vision block fc1 out_padded does not match fc2 in_padded",
                __FILE__, __LINE__);
        }
        bytes += f2b.value();
    }

    auto a1b = estimate_linear_bytes(
        idx, "model.vision_adapter.fc1", config.projector_hidden_size, config.out_hidden_size,
        /*require_bias=*/false, false, false, est);
    if (!a1b.ok()) return a1b.status();
    bytes += a1b.value();

    auto a2b = estimate_linear_bytes(
        idx, "model.vision_adapter.fc2", config.projector_hidden_size, config.projector_hidden_size,
        /*require_bias=*/false, false, false, est);
    if (!a2b.ok()) return a2b.status();
    bytes += a2b.value();

    auto vpb = estimate_linear_bytes(
        idx, "model.vision_projection", config.text_hidden_size, config.projector_hidden_size,
        /*require_bias=*/false, false, false, est);
    if (!vpb.ok()) return vpb.status();
    bytes += vpb.value();

    est.weights_arena_bytes = bytes;
    return est;
}

Result<VisionSplitPlan> estimate_vision_weights_split(
    const std::string& model_dir,
    const VisionConfig& config) {
    Status vst = validate_vision_config(config);
    if (!vst.ok()) return vst;

    VisionShardIndex idx;
    Status st = build_vision_index(model_dir, idx);
    if (!st.ok()) return st;

    const std::size_t norm_vec_bytes =
        align_up_256(static_cast<std::size_t>(config.hidden_size) * sizeof(float));
    const std::size_t stem_bytes =
        align_up_256(
            static_cast<std::size_t>(config.hidden_size) * config.patch_dim_padded() *
            sizeof(bf16_t)) +
        align_up_256(
            static_cast<std::size_t>(config.max_position_embeddings) * config.hidden_size *
            sizeof(bf16_t)) +
        2u * norm_vec_bytes;

    struct LayerEstimate {
        std::size_t bytes = 0u;
        uint32_t max_fc1_out_padded = 0u;
        uint32_t max_out_padded = 0u;
        std::size_t max_exl3_dense_bytes = 0u;
    };
    std::vector<LayerEstimate> layers(config.num_hidden_layers);
    for (uint32_t i = 0u; i < config.num_hidden_layers; ++i) {
        const std::string bp = "model.vision_tower.layers." + std::to_string(i);
        VisionWeightsEstimate acc{};
        acc.max_fc1_out_padded = config.intermediate_size;
        acc.max_out_padded = std::max(config.hidden_size, config.intermediate_size);
        std::size_t b = 4u * norm_vec_bytes;
        for (const char* sub : {".attn.q_proj", ".attn.k_proj", ".attn.v_proj", ".attn.proj"}) {
            auto lb = estimate_linear_bytes(
                idx, bp + sub, config.hidden_size, config.hidden_size,
                /*require_bias=*/true, false, false, acc);
            if (!lb.ok()) return lb.status();
            b += lb.value();
        }
        uint32_t fc1_out_pad = 0u;
        auto f1b = estimate_linear_bytes(
            idx, bp + ".mlp.fc1", config.intermediate_size, config.hidden_size,
            /*require_bias=*/true, false, true, acc, &fc1_out_pad, nullptr);
        if (!f1b.ok()) return f1b.status();
        b += f1b.value();
        acc.max_fc1_out_padded = std::max(acc.max_fc1_out_padded, fc1_out_pad);

        uint32_t fc2_in_pad = 0u;
        auto f2b = estimate_linear_bytes(
            idx, bp + ".mlp.fc2", config.hidden_size, config.intermediate_size,
            /*require_bias=*/true, true, false, acc, nullptr, &fc2_in_pad);
        if (!f2b.ok()) return f2b.status();
        if (fc2_in_pad != fc1_out_pad) {
            return Status::unsupported(
                "muse_glimmer vision block fc1 out_padded does not match fc2 in_padded",
                __FILE__, __LINE__);
        }
        b += f2b.value();
        layers[i] = LayerEstimate{
            b, acc.max_fc1_out_padded, acc.max_out_padded, acc.max_exl3_dense_bytes};
    }

    VisionWeightsEstimate tail_acc{};
    tail_acc.max_fc1_out_padded = config.intermediate_size;
    tail_acc.max_out_padded = std::max({
        config.hidden_size,
        config.intermediate_size,
        config.out_hidden_size,
        config.projector_hidden_size,
        config.text_hidden_size,
    });
    std::size_t tail_bytes = 2u * norm_vec_bytes;
    auto a1b = estimate_linear_bytes(
        idx, "model.vision_adapter.fc1", config.projector_hidden_size, config.out_hidden_size,
        /*require_bias=*/false, false, false, tail_acc);
    if (!a1b.ok()) return a1b.status();
    tail_bytes += a1b.value();

    auto a2b = estimate_linear_bytes(
        idx, "model.vision_adapter.fc2", config.projector_hidden_size, config.projector_hidden_size,
        /*require_bias=*/false, false, false, tail_acc);
    if (!a2b.ok()) return a2b.status();
    tail_bytes += a2b.value();

    auto vpb = estimate_linear_bytes(
        idx, "model.vision_projection", config.text_hidden_size, config.projector_hidden_size,
        /*require_bias=*/false, false, false, tail_acc);
    if (!vpb.ok()) return vpb.status();
    tail_bytes += vpb.value();

    VisionSplitPlan plan{};
    if (config.num_hidden_layers < 2u) {
        plan.split_layer = config.num_hidden_layers;
        plan.stage0 = tail_acc;
        plan.stage0.weights_arena_bytes = stem_bytes + tail_bytes;
        for (const auto& le : layers) {
            plan.stage0.weights_arena_bytes += le.bytes;
            plan.stage0.max_fc1_out_padded =
                std::max(plan.stage0.max_fc1_out_padded, le.max_fc1_out_padded);
            plan.stage0.max_out_padded = std::max(plan.stage0.max_out_padded, le.max_out_padded);
            plan.stage0.max_exl3_dense_bytes =
                std::max(plan.stage0.max_exl3_dense_bytes, le.max_exl3_dense_bytes);
        }
        return plan;
    }

    std::size_t total_layer_bytes = 0u;
    for (const auto& le : layers) total_layer_bytes += le.bytes;

    // Choose split_layer in [1, num_hidden_layers - 1] minimizing max(stage0, stage1) weights.
    uint32_t best_split = config.num_hidden_layers / 2u;
    std::size_t best_peak = std::numeric_limits<std::size_t>::max();
    std::size_t prefix_bytes = 0u;
    for (uint32_t s = 1u; s < config.num_hidden_layers; ++s) {
        prefix_bytes += layers[s - 1u].bytes;
        const std::size_t s0 = stem_bytes + prefix_bytes;
        const std::size_t s1 = (total_layer_bytes - prefix_bytes) + tail_bytes;
        const std::size_t peak = std::max(s0, s1);
        if (peak < best_peak) {
            best_peak = peak;
            best_split = s;
        }
    }

    plan.split_layer = best_split;
    plan.stage0.max_fc1_out_padded = config.intermediate_size;
    plan.stage0.max_out_padded = std::max(config.hidden_size, config.intermediate_size);
    plan.stage0.weights_arena_bytes = stem_bytes;
    for (uint32_t i = 0u; i < best_split; ++i) {
        plan.stage0.weights_arena_bytes += layers[i].bytes;
        plan.stage0.max_fc1_out_padded =
            std::max(plan.stage0.max_fc1_out_padded, layers[i].max_fc1_out_padded);
        plan.stage0.max_out_padded =
            std::max(plan.stage0.max_out_padded, layers[i].max_out_padded);
        plan.stage0.max_exl3_dense_bytes =
            std::max(plan.stage0.max_exl3_dense_bytes, layers[i].max_exl3_dense_bytes);
    }

    plan.stage1 = tail_acc;
    plan.stage1.weights_arena_bytes = tail_bytes;
    for (uint32_t i = best_split; i < config.num_hidden_layers; ++i) {
        plan.stage1.weights_arena_bytes += layers[i].bytes;
        plan.stage1.max_fc1_out_padded =
            std::max(plan.stage1.max_fc1_out_padded, layers[i].max_fc1_out_padded);
        plan.stage1.max_out_padded =
            std::max(plan.stage1.max_out_padded, layers[i].max_out_padded);
        plan.stage1.max_exl3_dense_bytes =
            std::max(plan.stage1.max_exl3_dense_bytes, layers[i].max_exl3_dense_bytes);
    }
    return plan;
}

Result<VisionWeights> load_vision_weights_stage(
    const std::string& model_dir,
    const VisionConfig& config,
    const VisionStageSlice& stage,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    Status vst = validate_vision_config(config);
    if (!vst.ok()) return vst;
    if (stage.layer_begin > stage.layer_end || stage.layer_end > config.num_hidden_layers) {
        return Status::invalid_argument(
            "invalid muse_glimmer vision stage layer range", __FILE__, __LINE__);
    }

    VisionShardIndex idx;
    Status st = build_vision_index(model_dir, idx);
    if (!st.ok()) return st;

    const std::size_t arena_before = arena.used();
    const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));

    StagingUploadContext staging;
    StreamSyncOnExit sync_guard{stream, true};

    VisionWeights out{};
    out.config = config;
    out.stage = stage;

    if (stage.has_stem) {
        auto pw = load_bf16_matrix_padded_cols(
            idx, "model.vision_tower.patch_embedder.patch_embedding.weight",
            config.hidden_size, config.patch_dim(), config.patch_dim_padded(),
            arena, stream, staging);
        if (!pw.ok()) return pw.status();
        out.patch_embed_w = pw.value();

        auto pe = load_bf16_tensor(
            idx, "model.vision_tower.patch_embedder.position_embedding_table.weight",
            static_cast<std::size_t>(config.max_position_embeddings) * config.hidden_size,
            arena, stream, staging);
        if (!pe.ok()) return pe.status();
        out.pos_embed = pe.value();

        auto pre_w = load_f32_vec(
            idx, "model.vision_tower.ln_pre.weight", config.hidden_size, arena, stream, staging);
        if (!pre_w.ok()) return pre_w.status();
        out.ln_pre_w = pre_w.value();
        auto pre_b = load_f32_vec(
            idx, "model.vision_tower.ln_pre.bias", config.hidden_size, arena, stream, staging);
        if (!pre_b.ok()) return pre_b.status();
        out.ln_pre_b = pre_b.value();
    }

    out.blocks.resize(stage.layer_end - stage.layer_begin);
    for (uint32_t i = stage.layer_begin; i < stage.layer_end; ++i) {
        const std::string bp = "model.vision_tower.layers." + std::to_string(i);
        VisionBlockWeights& blk = out.blocks[i - stage.layer_begin];

        auto n1w = load_f32_vec(idx, bp + ".norm1.weight", config.hidden_size, arena, stream, staging);
        if (!n1w.ok()) return n1w.status();
        blk.norm1_w = n1w.value();
        auto n1b = load_f32_vec(idx, bp + ".norm1.bias", config.hidden_size, arena, stream, staging);
        if (!n1b.ok()) return n1b.status();
        blk.norm1_b = n1b.value();

        auto n2w = load_f32_vec(idx, bp + ".norm2.weight", config.hidden_size, arena, stream, staging);
        if (!n2w.ok()) return n2w.status();
        blk.norm2_w = n2w.value();
        auto n2b = load_f32_vec(idx, bp + ".norm2.bias", config.hidden_size, arena, stream, staging);
        if (!n2b.ok()) return n2b.status();
        blk.norm2_b = n2b.value();

        auto qp = load_linear(
            idx, bp + ".attn.q_proj", config.hidden_size, config.hidden_size,
            true, false, false, arena, stream, threads, staging);
        if (!qp.ok()) return qp.status();
        blk.q_proj = qp.value();

        auto kp = load_linear(
            idx, bp + ".attn.k_proj", config.hidden_size, config.hidden_size,
            true, false, false, arena, stream, threads, staging);
        if (!kp.ok()) return kp.status();
        blk.k_proj = kp.value();

        auto vp = load_linear(
            idx, bp + ".attn.v_proj", config.hidden_size, config.hidden_size,
            true, false, false, arena, stream, threads, staging);
        if (!vp.ok()) return vp.status();
        blk.v_proj = vp.value();

        auto pr = load_linear(
            idx, bp + ".attn.proj", config.hidden_size, config.hidden_size,
            true, false, false, arena, stream, threads, staging);
        if (!pr.ok()) return pr.status();
        blk.proj = pr.value();

        auto fc1 = load_linear(
            idx, bp + ".mlp.fc1", config.intermediate_size, config.hidden_size,
            true, false, true, arena, stream, threads, staging);
        if (!fc1.ok()) return fc1.status();
        blk.fc1 = fc1.value();

        auto fc2 = load_linear(
            idx, bp + ".mlp.fc2", config.hidden_size, config.intermediate_size,
            true, true, false, arena, stream, threads, staging);
        if (!fc2.ok()) return fc2.status();
        blk.fc2 = fc2.value();
        if (blk.fc1.out_padded != blk.fc2.in_padded) {
            return Status::unsupported(
                "muse_glimmer vision block fc1 out_padded does not match fc2 in_padded",
                __FILE__, __LINE__);
        }
    }

    if (stage.has_tail) {
        auto post_w = load_f32_vec(
            idx, "model.vision_tower.ln_post.weight", config.hidden_size, arena, stream, staging);
        if (!post_w.ok()) return post_w.status();
        out.ln_post_w = post_w.value();
        auto post_b = load_f32_vec(
            idx, "model.vision_tower.ln_post.bias", config.hidden_size, arena, stream, staging);
        if (!post_b.ok()) return post_b.status();
        out.ln_post_b = post_b.value();

        auto a1 = load_linear(
            idx, "model.vision_adapter.fc1", config.projector_hidden_size, config.out_hidden_size,
            false, false, false, arena, stream, threads, staging);
        if (!a1.ok()) return a1.status();
        out.adapter_fc1 = a1.value();

        auto a2 = load_linear(
            idx, "model.vision_adapter.fc2", config.projector_hidden_size, config.projector_hidden_size,
            false, false, false, arena, stream, threads, staging);
        if (!a2.ok()) return a2.status();
        out.adapter_fc2 = a2.value();

        auto vp = load_linear(
            idx, "model.vision_projection", config.text_hidden_size, config.projector_hidden_size,
            false, false, false, arena, stream, threads, staging);
        if (!vp.ok()) return vp.status();
        out.vision_projection = vp.value();
    }

    Status fst = staging.flush(stream);
    if (!fst.ok()) return fst;
    sync_guard.active = false;
    out.arena_bytes = arena.used() - arena_before;
    return out;
}

Result<VisionWeights> load_vision_weights(
    const std::string& model_dir,
    const VisionConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    return load_vision_weights_stage(
        model_dir, config, VisionStageSlice{0u, config.num_hidden_layers, true, true},
        arena, stream);
}

}  // namespace shelf::models::muse_glimmer::vision
