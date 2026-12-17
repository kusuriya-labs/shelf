#include "shelf/models/qwen4/vision/vision_weights.h"

#include <shelf/io/safetensors_reader.h>
#include <shelf/weights/exl3_linear_loader.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>
#include <unordered_map>

namespace shelf::models::qwen4::vision {

namespace fs = std::filesystem;

uint32_t VisionConfig::num_grid_per_side() const noexcept {
    if (num_position_embeddings == 0u) return 0u;
    const double s = std::sqrt(static_cast<double>(num_position_embeddings));
    return static_cast<uint32_t>(std::llround(s));
}

namespace {

constexpr uint32_t kMaxVisionHeadDim = 80u;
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

struct StagingUploadContext {
    std::vector<std::vector<uint8_t>> buffers;
    std::size_t queued_bytes = 0u;

    Status flush(hipStream_t stream) {
        if (buffers.empty()) return Status::make_ok();
        const hipError_t err = hipStreamSynchronize(stream);
        buffers.clear();
        queued_bytes = 0u;
        if (err != hipSuccess) {
            return Status::hip_error("vision weight staging sync", hipGetErrorString(err), __FILE__, __LINE__);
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
        return Status::hip_error("vision weight H2D", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    staging.queued_bytes += bytes;
    staging.buffers.push_back(std::move(copy));
    if (staging.queued_bytes >= kStagingFlushBytes) {
        Status fst = staging.flush(stream);
        if (!fst.ok()) return fst;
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
                const fs::path shard = root / val.get<std::string>();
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
        return Status::invalid_argument(("unexpected element count for " + key).c_str(), __FILE__, __LINE__);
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
        return Status::invalid_argument(("byte size mismatch for " + key).c_str(), __FILE__, __LINE__);
    }
    std::vector<float> host;
    Status conv = convert_to_f32(data.value(), spec.value().dtype, elems, host);
    if (!conv.ok()) return conv;
    host.resize(expected_len);
    return upload_to_arena(arena, host.data(), host.size(), stream, staging);
}

Result<bf16_t*> load_bf16_tensor(
    VisualShardIndex& idx,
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
        return Status::invalid_argument(("unexpected element count for " + key).c_str(), __FILE__, __LINE__);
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
        return Status::invalid_argument(("byte size mismatch for " + key).c_str(), __FILE__, __LINE__);
    }
    std::vector<bf16_t> host;
    Status conv = convert_to_bf16(data.value(), spec.value().dtype, elems, host);
    if (!conv.ok()) return conv;
    return upload_to_arena(arena, host.data(), host.size(), stream, staging);
}

Result<VisionLinearWeights> load_linear(
    VisualShardIndex& idx,
    const std::string& prefix,
    uint32_t out_features,
    uint32_t in_features,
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

        auto dev_bias = load_f32_vec(idx, bias_key, out_features, arena, stream, staging, /*allow_prefix_slice=*/true);
        if (!dev_bias.ok()) return dev_bias.status();
        w.bias = dev_bias.value();
        return w;
    }

    if (idx.has(weight_key)) {
        w.is_exl3 = false;
        w.in_padded = in_features;
        w.out_padded = out_features;
        auto dev_w = load_bf16_tensor(
            idx, weight_key, static_cast<std::size_t>(out_features) * in_features, arena, stream, staging);
        if (!dev_w.ok()) return dev_w.status();
        w.weight_bf16 = dev_w.value();
        auto dev_bias = load_f32_vec(idx, bias_key, out_features, arena, stream, staging, /*allow_prefix_slice=*/true);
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
    StagingUploadContext& staging,
    VisionBlockWeights& blk) {
    const std::string wkey = bp + ".attn.qkv.weight";
    const std::string bkey = bp + ".attn.qkv.bias";
    auto rw = idx.reader_for(wkey);
    if (!rw.ok()) return rw.status();
    auto wspec = rw.value()->tensor_spec(wkey);
    if (!wspec.ok()) return wspec.status();
    const std::size_t slice_elems = static_cast<std::size_t>(hidden_size) * hidden_size;
    uint64_t expected_w_elems = 0u;
    if (!checked_mul_u64(3u, slice_elems, expected_w_elems)) {
        return Status::invalid_argument("vision qkv weight size overflow", __FILE__, __LINE__);
    }
    std::size_t actual_w_elems = 0u;
    if (!compute_shape_elems(wspec.value().shape, actual_w_elems) ||
        actual_w_elems != expected_w_elems) {
        return Status::invalid_argument(("unexpected element count for " + wkey).c_str(), __FILE__, __LINE__);
    }
    const std::size_t w_eb = dtype_elem_bytes(wspec.value().dtype);
    if (w_eb == 0u) {
        return Status::unsupported(("unsupported dtype for " + wkey).c_str(), __FILE__, __LINE__);
    }
    std::size_t wbytes = 0u;
    auto wdata = rw.value()->tensor_data(wkey, wbytes);
    if (!wdata.ok()) return wdata.status();
    uint64_t expected_w_bytes = 0u;
    if (!checked_mul_u64(expected_w_elems, w_eb, expected_w_bytes) || wbytes != expected_w_bytes) {
        return Status::invalid_argument(("byte size mismatch for " + wkey).c_str(), __FILE__, __LINE__);
    }
    std::vector<bf16_t> w_all;
    Status conv = convert_to_bf16(wdata.value(), wspec.value().dtype, actual_w_elems, w_all);
    if (!conv.ok()) return conv;

    auto rb = idx.reader_for(bkey);
    if (!rb.ok()) return rb.status();
    auto bspec = rb.value()->tensor_spec(bkey);
    if (!bspec.ok()) return bspec.status();
    const uint64_t expected_b_elems = static_cast<uint64_t>(3u) * hidden_size;
    std::size_t actual_b_elems = 0u;
    if (!compute_shape_elems(bspec.value().shape, actual_b_elems) ||
        actual_b_elems != expected_b_elems) {
        return Status::invalid_argument(("unexpected element count for " + bkey).c_str(), __FILE__, __LINE__);
    }
    const std::size_t b_eb = dtype_elem_bytes(bspec.value().dtype);
    if (b_eb == 0u) {
        return Status::unsupported(("unsupported dtype for " + bkey).c_str(), __FILE__, __LINE__);
    }
    std::size_t bbytes = 0u;
    auto bdata = rb.value()->tensor_data(bkey, bbytes);
    if (!bdata.ok()) return bdata.status();
    uint64_t expected_b_bytes = 0u;
    if (!checked_mul_u64(expected_b_elems, b_eb, expected_b_bytes) || bbytes != expected_b_bytes) {
        return Status::invalid_argument(("byte size mismatch for " + bkey).c_str(), __FILE__, __LINE__);
    }
    std::vector<float> b_all;
    conv = convert_to_f32(bdata.value(), bspec.value().dtype, actual_b_elems, b_all);
    if (!conv.ok()) return conv;

    VisionLinearWeights* dsts[3] = {&blk.q_proj, &blk.k_proj, &blk.v_proj};
    for (int i = 0; i < 3; ++i) {
        dsts[i]->is_exl3 = false;
        dsts[i]->in_features = hidden_size;
        dsts[i]->out_features = hidden_size;
        dsts[i]->in_padded = hidden_size;
        dsts[i]->out_padded = hidden_size;
        auto dw = upload_to_arena(
            arena, w_all.data() + static_cast<std::size_t>(i) * slice_elems,
            slice_elems, stream, staging);
        if (!dw.ok()) return dw.status();
        dsts[i]->weight_bf16 = dw.value();
        auto db = upload_to_arena(
            arena, b_all.data() + static_cast<std::size_t>(i) * hidden_size,
            hidden_size, stream, staging);
        if (!db.ok()) return db.status();
        dsts[i]->bias = db.value();
    }
    return Status::make_ok();
}

Result<std::size_t> estimate_linear_bytes(
    VisualShardIndex& idx,
    const std::string& prefix,
    uint32_t out_features,
    uint32_t in_features,
    bool allow_in_padding,
    bool allow_out_padding,
    VisionWeightsEstimate& acc,
    uint32_t* out_padded_opt = nullptr,
    uint32_t* in_padded_opt = nullptr) {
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
        return sp.value().arena_bytes + align_up_256(static_cast<std::size_t>(out_features) * sizeof(float));
    }
    if (idx.has(prefix + ".weight")) {
        acc.max_out_padded = std::max(acc.max_out_padded, out_features);
        if (out_padded_opt != nullptr) *out_padded_opt = out_features;
        if (in_padded_opt != nullptr) *in_padded_opt = in_features;
        return align_up_256(static_cast<std::size_t>(out_features) * in_features * sizeof(bf16_t)) +
               align_up_256(static_cast<std::size_t>(out_features) * sizeof(float));
    }
    return Status::invalid_argument(("missing vision linear weights for " + prefix).c_str(), __FILE__, __LINE__);
}

}  // namespace

Status validate_vision_config(const VisionConfig& cfg, uint32_t expected_out_hidden_size) {
    if (cfg.depth == 0u || cfg.hidden_size == 0u || cfg.intermediate_size == 0u ||
        cfg.num_heads == 0u || cfg.out_hidden_size == 0u || cfg.patch_size == 0u ||
        cfg.temporal_patch_size == 0u || cfg.in_channels == 0u ||
        cfg.spatial_merge_size == 0u || cfg.num_position_embeddings == 0u) {
        return Status::unsupported("unsupported Qwen4 vision_config zero dimension", __FILE__, __LINE__);
    }
    if (cfg.in_channels != 3u || cfg.num_position_embeddings > std::numeric_limits<int32_t>::max()) {
        return Status::unsupported("unsupported vision channels or position count", __FILE__, __LINE__);
    }
    if ((cfg.hidden_size % cfg.num_heads) != 0u) {
        return Status::unsupported("vision hidden_size must be divisible by num_heads", __FILE__, __LINE__);
    }
    const uint32_t hd = cfg.head_dim();
    if (hd == 0u || hd > kMaxVisionHeadDim || (hd % 4u) != 0u) {
        return Status::unsupported(
            "unsupported Qwen4 vision head_dim (must be divisible by 4 and <= 80)",
            __FILE__, __LINE__);
    }
    uint64_t pd = 0u;
    uint64_t p2 = 0u;
    if (!checked_mul_u64(cfg.patch_size, cfg.patch_size, p2) ||
        !checked_mul_u64(cfg.in_channels, cfg.temporal_patch_size, pd) ||
        !checked_mul_u64(pd, p2, pd) ||
        pd == 0u || pd > 16384u) {
        return Status::unsupported("unsupported vision patch_dim", __FILE__, __LINE__);
    }
    uint64_t m2 = 0u;
    uint64_t md = 0u;
    if (!checked_mul_u64(cfg.spatial_merge_size, cfg.spatial_merge_size, m2) ||
        !checked_mul_u64(cfg.hidden_size, m2, md) ||
        md == 0u || md > std::numeric_limits<uint32_t>::max()) {
        return Status::unsupported("vision merged_dim overflow", __FILE__, __LINE__);
    }
    const uint32_t side = cfg.num_grid_per_side();
    if (side == 0u || static_cast<uint64_t>(side) * side != cfg.num_position_embeddings) {
        return Status::unsupported("vision num_position_embeddings must be a positive perfect square",
                                   __FILE__, __LINE__);
    }
    if (expected_out_hidden_size != 0u && cfg.out_hidden_size != expected_out_hidden_size) {
        return Status::unsupported("vision out_hidden_size does not match text hidden_size",
                                   __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<std::optional<VisionConfig>> detect_vision_config(
    const std::string& model_dir,
    uint32_t expected_out_hidden_size) {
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
    const std::string vtype = vc.value("model_type", std::string{});
    if (vtype != "qwen4_moe_vision" && vtype != "qwen4_vision" &&
        vtype != "qwen3_5_moe_vision" && vtype != "qwen3_5_vision") {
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

    Status vst = validate_vision_config(cfg, expected_out_hidden_size);
    if (!vst.ok()) return vst;

    VisualShardIndex idx;
    Status ist = build_visual_index(model_dir, idx);
    if (!ist.ok()) return ist;
    if (!idx.has("model.visual.patch_embed.proj.weight") ||
        !idx.has("model.visual.patch_embed.proj.bias") ||
        !idx.has("model.visual.pos_embed.weight") ||
        !idx.has("model.visual.merger.norm.weight") ||
        !idx.has("model.visual.merger.norm.bias") ||
        !idx.has("model.visual.blocks.0.norm1.weight")) {
        return std::optional<VisionConfig>{std::nullopt};
    }
    return std::optional<VisionConfig>{cfg};
}

Result<VisionWeightsEstimate> estimate_vision_weights(
    const std::string& model_dir,
    const VisionConfig& config) {
    Status vst = validate_vision_config(config);
    if (!vst.ok()) return vst;

    VisualShardIndex idx;
    Status st = build_visual_index(model_dir, idx);
    if (!st.ok()) return st;

    VisionWeightsEstimate est{};
    est.max_fc1_out_padded = config.intermediate_size;
    est.max_out_padded = std::max({config.hidden_size, config.intermediate_size,
                                   config.merged_dim(), config.out_hidden_size});

    std::size_t bytes = 0u;
    bytes += align_up_256(static_cast<std::size_t>(config.hidden_size) * config.patch_dim() * sizeof(bf16_t));
    bytes += align_up_256(static_cast<std::size_t>(config.hidden_size) * sizeof(float));
    bytes += align_up_256(static_cast<std::size_t>(config.num_position_embeddings) * config.hidden_size * sizeof(bf16_t));

    for (uint32_t i = 0u; i < config.depth; ++i) {
        const std::string bp = "model.visual.blocks." + std::to_string(i);
        bytes += 4u * align_up_256(static_cast<std::size_t>(config.hidden_size) * sizeof(float));

        if (weights::has_exl3_linear_prefix(idx.key_to_path, bp + ".attn.q_proj") &&
            weights::has_exl3_linear_prefix(idx.key_to_path, bp + ".attn.k_proj") &&
            weights::has_exl3_linear_prefix(idx.key_to_path, bp + ".attn.v_proj")) {
            for (const char* sub : {".attn.q_proj", ".attn.k_proj", ".attn.v_proj"}) {
                auto lb = estimate_linear_bytes(
                    idx, bp + sub, config.hidden_size, config.hidden_size, false, false, est);
                if (!lb.ok()) return lb.status();
                bytes += lb.value();
            }
        } else {
            bytes += 3u * align_up_256(static_cast<std::size_t>(config.hidden_size) * config.hidden_size * sizeof(bf16_t));
            bytes += 3u * align_up_256(static_cast<std::size_t>(config.hidden_size) * sizeof(float));
        }

        auto pb = estimate_linear_bytes(
            idx, bp + ".attn.proj", config.hidden_size, config.hidden_size, false, false, est);
        if (!pb.ok()) return pb.status();
        bytes += pb.value();

        uint32_t fc1_out_pad = 0u;
        auto f1b = estimate_linear_bytes(
            idx, bp + ".mlp.linear_fc1", config.intermediate_size, config.hidden_size,
            false, true, est, &fc1_out_pad, nullptr);
        if (!f1b.ok()) return f1b.status();
        bytes += f1b.value();
        est.max_fc1_out_padded = std::max(est.max_fc1_out_padded, fc1_out_pad);

        uint32_t fc2_in_pad = 0u;
        auto f2b = estimate_linear_bytes(
            idx, bp + ".mlp.linear_fc2", config.hidden_size, config.intermediate_size,
            true, false, est, nullptr, &fc2_in_pad);
        if (!f2b.ok()) return f2b.status();
        if (fc2_in_pad != fc1_out_pad) {
            return Status::unsupported(
                "vision block fc1 out_padded does not match fc2 in_padded", __FILE__, __LINE__);
        }
        bytes += f2b.value();
    }

    bytes += 2u * align_up_256(static_cast<std::size_t>(config.hidden_size) * sizeof(float));
    const uint32_t mdim = config.merged_dim();
    auto m1b = estimate_linear_bytes(
        idx, "model.visual.merger.linear_fc1", mdim, mdim, false, false, est);
    if (!m1b.ok()) return m1b.status();
    bytes += m1b.value();

    auto m2b = estimate_linear_bytes(
        idx, "model.visual.merger.linear_fc2", config.out_hidden_size, mdim, false, false, est);
    if (!m2b.ok()) return m2b.status();
    bytes += m2b.value();

    est.weights_arena_bytes = bytes;
    return est;
}

Result<VisionWeights> load_vision_weights(
    const std::string& model_dir,
    const VisionConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    Status vst = validate_vision_config(config);
    if (!vst.ok()) return vst;

    VisualShardIndex idx;
    Status st = build_visual_index(model_dir, idx);
    if (!st.ok()) return st;

    const std::size_t arena_before = arena.used();
    const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));

    StagingUploadContext staging;
    StreamSyncOnExit sync_guard{stream, true};

    VisionWeights out{};
    out.config = config;

    {
        auto pw = load_bf16_tensor(
            idx, "model.visual.patch_embed.proj.weight",
            static_cast<std::size_t>(config.hidden_size) * config.patch_dim(),
            arena, stream, staging);
        if (!pw.ok()) return pw.status();
        out.patch_embed_w = pw.value();

        auto pb = load_f32_vec(
            idx, "model.visual.patch_embed.proj.bias", config.hidden_size, arena, stream, staging);
        if (!pb.ok()) return pb.status();
        out.patch_embed_b = pb.value();

        auto pe = load_bf16_tensor(
            idx, "model.visual.pos_embed.weight",
            static_cast<std::size_t>(config.num_position_embeddings) * config.hidden_size,
            arena, stream, staging);
        if (!pe.ok()) return pe.status();
        out.pos_embed = pe.value();
    }

    out.blocks.resize(config.depth);
    for (uint32_t i = 0u; i < config.depth; ++i) {
        const std::string bp = "model.visual.blocks." + std::to_string(i);
        VisionBlockWeights& blk = out.blocks[i];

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

        if (weights::has_exl3_linear_prefix(idx.key_to_path, bp + ".attn.q_proj") &&
            weights::has_exl3_linear_prefix(idx.key_to_path, bp + ".attn.k_proj") &&
            weights::has_exl3_linear_prefix(idx.key_to_path, bp + ".attn.v_proj")) {
            auto qp = load_linear(idx, bp + ".attn.q_proj", config.hidden_size, config.hidden_size,
                                  false, false, arena, stream, threads, staging);
            if (!qp.ok()) return qp.status();
            blk.q_proj = qp.value();
            auto kp = load_linear(idx, bp + ".attn.k_proj", config.hidden_size, config.hidden_size,
                                  false, false, arena, stream, threads, staging);
            if (!kp.ok()) return kp.status();
            blk.k_proj = kp.value();
            auto vp = load_linear(idx, bp + ".attn.v_proj", config.hidden_size, config.hidden_size,
                                  false, false, arena, stream, threads, staging);
            if (!vp.ok()) return vp.status();
            blk.v_proj = vp.value();
        } else {
            Status qst = load_qkv_fallback_bf16(idx, bp, config.hidden_size, arena, stream, staging, blk);
            if (!qst.ok()) return qst;
        }

        auto pr = load_linear(idx, bp + ".attn.proj", config.hidden_size, config.hidden_size,
                              false, false, arena, stream, threads, staging);
        if (!pr.ok()) return pr.status();
        blk.proj = pr.value();

        auto fc1 = load_linear(idx, bp + ".mlp.linear_fc1", config.intermediate_size, config.hidden_size,
                               false, true, arena, stream, threads, staging);
        if (!fc1.ok()) return fc1.status();
        blk.fc1 = fc1.value();

        auto fc2 = load_linear(idx, bp + ".mlp.linear_fc2", config.hidden_size, config.intermediate_size,
                               true, false, arena, stream, threads, staging);
        if (!fc2.ok()) return fc2.status();
        blk.fc2 = fc2.value();
        if (blk.fc1.out_padded != blk.fc2.in_padded) {
            return Status::unsupported(
                "vision block fc1 out_padded does not match fc2 in_padded", __FILE__, __LINE__);
        }
    }

    {
        auto mnw = load_f32_vec(idx, "model.visual.merger.norm.weight", config.hidden_size, arena, stream, staging);
        if (!mnw.ok()) return mnw.status();
        out.merger_norm_w = mnw.value();

        auto mnb = load_f32_vec(idx, "model.visual.merger.norm.bias", config.hidden_size, arena, stream, staging);
        if (!mnb.ok()) return mnb.status();
        out.merger_norm_b = mnb.value();

        const uint32_t mdim = config.merged_dim();
        auto m1 = load_linear(idx, "model.visual.merger.linear_fc1", mdim, mdim,
                              false, false, arena, stream, threads, staging);
        if (!m1.ok()) return m1.status();
        out.merger_fc1 = m1.value();

        auto m2 = load_linear(idx, "model.visual.merger.linear_fc2", config.out_hidden_size, mdim,
                              false, false, arena, stream, threads, staging);
        if (!m2.ok()) return m2.status();
        out.merger_fc2 = m2.value();
    }

    Status flush_st = staging.flush(stream);
    if (!flush_st.ok()) return flush_st;
    sync_guard.active = false;

    out.arena_bytes = arena.used() - arena_before;
    return out;
}

}  // namespace shelf::models::qwen4::vision
