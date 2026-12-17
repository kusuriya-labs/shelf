#include <shelf/models/mistral5/checkpoint.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace shelf::mistral5 {
namespace {

using Json = nlohmann::json;

bool is_safe_relative_path(const std::filesystem::path& p) {
    if (p.is_absolute()) return false;
    for (const auto& part : p) {
        if (part == "..") return false;
    }
    return true;
}

bool is_skipped_stage1_tensor(const std::string& name) {
    return name.rfind("vision_encoder.", 0) == 0 ||
           name.rfind("vision_language_adapter.", 0) == 0 ||
           name.rfind("patch_merger.", 0) == 0 ||
           name.rfind("mtp_layers.", 0) == 0 ||
           name.rfind("mtp_", 0) == 0 ||
           name == "pre_mm_projector_norm.weight";
}

Result<HostVector> load_vector_slice(
    const CheckpointIndex& index,
    const std::string& name,
    std::uint32_t expected_total,
    std::uint32_t offset,
    std::uint32_t length,
    bool force_f32) {
    auto spec_res = index.tensor_spec(name);
    if (!spec_res.ok()) return spec_res.status();
    const auto& spec = spec_res.value();
    if (spec.shape.size() != 1u || spec.shape[0] != expected_total) {
        return Status::invalid_argument(
            ("mistral5: unexpected vector shape for " + name).c_str(), __FILE__, __LINE__);
    }
    if (offset + length > expected_total) {
        return Status::invalid_argument(
            ("mistral5: vector slice out of range for " + name).c_str(), __FILE__, __LINE__);
    }
    if (spec.dtype != io::SType::BF16 && !(force_f32 && spec.dtype == io::SType::F32)) {
        return Status::unsupported(
            ("mistral5: unsupported vector dtype for " + name).c_str(), __FILE__, __LINE__);
    }
    std::size_t raw_bytes = 0u;
    auto data_res = index.tensor_data(name, raw_bytes);
    if (!data_res.ok()) return data_res.status();
    const std::uint8_t* src = static_cast<const std::uint8_t*>(data_res.value());

    HostVector out{};
    out.length = length;
    if (force_f32) {
        out.dtype = io::SType::F32;
        out.bytes.resize(static_cast<std::size_t>(length) * sizeof(float));
        float* dst = reinterpret_cast<float*>(out.bytes.data());
        if (spec.dtype == io::SType::F32) {
            std::memcpy(dst, src + static_cast<std::size_t>(offset) * sizeof(float), out.bytes.size());
        } else {
            for (std::uint32_t i = 0u; i < length; ++i) {
                std::uint16_t bf_bits = 0u;
                std::memcpy(
                    &bf_bits,
                    src + static_cast<std::size_t>(offset + i) * sizeof(std::uint16_t),
                    sizeof(std::uint16_t));
                const std::uint32_t bits = static_cast<std::uint32_t>(bf_bits) << 16u;
                std::memcpy(&dst[i], &bits, sizeof(float));
            }
        }
    } else {
        out.dtype = spec.dtype;
        const std::size_t elem = io::stype_elem_size(spec.dtype);
        out.bytes.resize(static_cast<std::size_t>(length) * elem);
        std::memcpy(out.bytes.data(), src + static_cast<std::size_t>(offset) * elem, out.bytes.size());
    }
    return out;
}

Result<HostMatrix> load_matrix_slice(
    const CheckpointIndex& index,
    const std::string& name,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    std::uint32_t row_offset,
    std::uint32_t row_count,
    std::uint32_t col_offset,
    std::uint32_t col_count,
    bool allow_3d_conv = false) {
    auto spec_res = index.tensor_spec(name);
    if (!spec_res.ok()) return spec_res.status();
    const auto& spec = spec_res.value();
    std::uint64_t r = 0u;
    std::uint64_t c = 0u;
    if (spec.shape.size() == 2u) {
        r = spec.shape[0];
        c = spec.shape[1];
    } else if (allow_3d_conv && spec.shape.size() == 3u && spec.shape[1] == 1u) {
        r = spec.shape[0];
        c = spec.shape[2];
    } else {
        return Status::invalid_argument(
            ("mistral5: unexpected matrix rank for " + name).c_str(), __FILE__, __LINE__);
    }
    if (r != expected_rows || c != expected_cols) {
        return Status::invalid_argument(
            ("mistral5: unexpected matrix shape for " + name).c_str(), __FILE__, __LINE__);
    }
    if (row_offset + row_count > expected_rows || col_offset + col_count > expected_cols) {
        return Status::invalid_argument(
            ("mistral5: matrix slice out of range for " + name).c_str(), __FILE__, __LINE__);
    }
    if (spec.dtype != io::SType::BF16) {
        return Status::unsupported(
            ("mistral5: unsupported matrix dtype for " + name).c_str(), __FILE__, __LINE__);
    }
    std::size_t raw_bytes = 0u;
    auto data_res = index.tensor_data(name, raw_bytes);
    if (!data_res.ok()) return data_res.status();
    const std::uint8_t* src = static_cast<const std::uint8_t*>(data_res.value());
    const std::size_t elem = io::stype_elem_size(spec.dtype);

    HostMatrix out{};
    out.rows = row_count;
    out.cols = col_count;
    out.dtype = spec.dtype;
    out.bytes.resize(static_cast<std::size_t>(row_count) * col_count * elem);
    if (col_offset == 0u && col_count == expected_cols) {
        const std::size_t src_off = static_cast<std::size_t>(row_offset) * expected_cols * elem;
        std::memcpy(out.bytes.data(), src + src_off, out.bytes.size());
    } else {
        const std::size_t dst_row_bytes = static_cast<std::size_t>(col_count) * elem;
        const std::size_t src_row_bytes = static_cast<std::size_t>(expected_cols) * elem;
        const std::size_t src_col_bytes = static_cast<std::size_t>(col_offset) * elem;
        for (std::uint32_t i = 0u; i < row_count; ++i) {
            std::memcpy(
                out.bytes.data() + static_cast<std::size_t>(i) * dst_row_bytes,
                src + static_cast<std::size_t>(row_offset + i) * src_row_bytes + src_col_bytes,
                dst_row_bytes);
        }
    }
    return out;
}

Result<WideResidualConnectionHost> load_wide_connection(
    const CheckpointIndex& index,
    const std::string& prefix,
    std::uint32_t num_streams) {
    WideResidualConnectionHost out{};
    auto r = load_vector_slice(
        index, prefix + ".reader.read_logit", num_streams, 0u, num_streams, true);
    if (!r.ok()) return r.status();
    auto w = load_vector_slice(
        index, prefix + ".writer.write_logit", num_streams, 0u, num_streams, true);
    if (!w.ok()) return w.status();
    auto ret = load_vector_slice(
        index, prefix + ".writer.discount.retention_logit", num_streams, 0u, num_streams, true);
    if (!ret.ok()) return ret.status();
    out.read_logit = r.release();
    out.write_logit = w.release();
    out.retention_logit = ret.release();
    return out;
}

Status maybe_validate_qscale(
    const CheckpointIndex& index,
    const LoadCheckpointOptions& options,
    const Mistral5Config& cfg,
    const std::string& weight_name,
    std::uint32_t out_features,
    std::uint32_t in_features,
    CheckpointLoadStats& stats) {
    if (!options.validate_qscales) return Status::make_ok();
    const std::string suffix = ".weight";
    if (weight_name.size() <= suffix.size() ||
        weight_name.compare(weight_name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return Status::make_ok();
    }
    const std::string qscale_name =
        weight_name.substr(0u, weight_name.size() - suffix.size()) + ".qscale_weight";
    if (!index.has_tensor(qscale_name)) {
        return Status::make_ok();
    }
    const std::uint32_t block_in = cfg.quantization.present ? cfg.quantization.block_size_in : 32u;
    const Status st = validate_qscale_weight_spec(
        index, weight_name, out_features, in_features, block_in);
    if (!st.ok()) return st;
    ++stats.qscale_tensors_validated;
    return Status::make_ok();
}

Result<Mxfp4ExpertPlaneHost> load_mxfp4_expert_plane(
    const CheckpointIndex& index,
    std::uint32_t layer_index,
    const char* matrix_tag,
    std::uint32_t num_experts,
    std::uint32_t full_out,
    std::uint32_t full_in,
    std::uint32_t row_offset,
    std::uint32_t local_out,
    std::uint32_t col_offset,
    std::uint32_t local_in,
    const LoadCheckpointOptions& options) {
    if ((full_in % 32u) != 0u || (local_in % 32u) != 0u || (col_offset % 32u) != 0u) {
        return Status::invalid_argument(
            "mistral5: MXFP4 expert input dimension and offset must be multiples of 32",
            __FILE__, __LINE__);
    }
    const std::size_t full_code_cols = full_in / 2u;
    const std::size_t full_scale_cols = full_in / 32u;
    const std::size_t local_code_cols = local_in / 2u;
    const std::size_t local_scale_cols = local_in / 32u;
    const std::size_t col_code_off = col_offset / 2u;
    const std::size_t col_scale_off = col_offset / 32u;

    const std::size_t expert_code_bytes = static_cast<std::size_t>(local_out) * local_code_cols;
    const std::size_t expert_scale_bytes = static_cast<std::size_t>(local_out) * local_scale_cols;

    std::vector<std::uint8_t> codes(static_cast<std::size_t>(num_experts) * expert_code_bytes);
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(num_experts) * expert_scale_bytes);

    std::uint32_t workers = options.num_threads;
    if (workers == 0u) {
        workers = std::min<std::uint32_t>(
            std::max<std::uint32_t>(1u, std::thread::hardware_concurrency()), 16u);
    }
    workers = std::min<std::uint32_t>(workers, std::max<std::uint32_t>(1u, num_experts));

    std::atomic<std::uint32_t> next_expert{0u};
    std::mutex err_mu;
    Status first_err = Status::make_ok();

    auto worker_fn = [&]() {
        while (true) {
            const std::uint32_t e = next_expert.fetch_add(1u, std::memory_order_relaxed);
            if (e >= num_experts) break;
            {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err.ok()) return;
            }
            const std::string base =
                "layers." + std::to_string(layer_index) + ".experts." + std::to_string(e) + "." +
                matrix_tag;
            const std::string w_name = base + ".weight";
            const std::string s_name = base + ".weight_scale";

            auto w_spec = index.tensor_spec(w_name);
            auto s_spec = index.tensor_spec(s_name);
            if (!w_spec.ok() || !s_spec.ok()) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) first_err = !w_spec.ok() ? w_spec.status() : s_spec.status();
                return;
            }
            const auto& ws = w_spec.value();
            const auto& ss = s_spec.value();
            if (ws.dtype != io::SType::U8 || ss.dtype != io::SType::U8 ||
                ws.shape.size() != 2u || ss.shape.size() != 2u ||
                ws.shape[0] != full_out || ws.shape[1] != full_code_cols ||
                ss.shape[0] != full_out || ss.shape[1] != full_scale_cols) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) {
                    first_err = Status::invalid_argument(
                        ("mistral5: unexpected MXFP4 expert tensor shape or dtype for " + base).c_str(),
                        __FILE__, __LINE__);
                }
                return;
            }

            std::size_t wb = 0u;
            std::size_t sb = 0u;
            auto w_data = index.tensor_data(w_name, wb);
            auto s_data = index.tensor_data(s_name, sb);
            if (!w_data.ok() || !s_data.ok()) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) first_err = !w_data.ok() ? w_data.status() : s_data.status();
                return;
            }
            const std::uint8_t* w_src = static_cast<const std::uint8_t*>(w_data.value());
            const std::uint8_t* s_src = static_cast<const std::uint8_t*>(s_data.value());
            std::uint8_t* w_dst = codes.data() + static_cast<std::size_t>(e) * expert_code_bytes;
            std::uint8_t* s_dst = scales.data() + static_cast<std::size_t>(e) * expert_scale_bytes;

            if (col_offset == 0u && local_in == full_in) {
                std::memcpy(
                    w_dst,
                    w_src + static_cast<std::size_t>(row_offset) * full_code_cols,
                    expert_code_bytes);
                std::memcpy(
                    s_dst,
                    s_src + static_cast<std::size_t>(row_offset) * full_scale_cols,
                    expert_scale_bytes);
            } else {
                for (std::uint32_t r = 0u; r < local_out; ++r) {
                    std::memcpy(
                        w_dst + static_cast<std::size_t>(r) * local_code_cols,
                        w_src + static_cast<std::size_t>(row_offset + r) * full_code_cols + col_code_off,
                        local_code_cols);
                    std::memcpy(
                        s_dst + static_cast<std::size_t>(r) * local_scale_cols,
                        s_src + static_cast<std::size_t>(row_offset + r) * full_scale_cols + col_scale_off,
                        local_scale_cols);
                }
            }
        }
    };

    if (workers <= 1u) {
        worker_fn();
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(workers);
        for (std::uint32_t t = 0u; t < workers; ++t) {
            pool.emplace_back(worker_fn);
        }
        for (auto& th : pool) {
            th.join();
        }
    }
    if (!first_err.ok()) return first_err;

    Mxfp4ExpertPlaneHost out{};
    out.num_experts = num_experts;
    out.out_features = local_out;
    out.in_features = local_in;

    quantization::mxfp4::Mxfp4CanonicalView view{};
    view.batch = num_experts;
    view.n = local_out;
    view.padded_k = local_in;
    view.codes = codes.data();
    view.codes_bytes = codes.size();
    view.scales = scales.data();
    view.scales_bytes = scales.size();
    if (!view.validate()) {
        return Status::invalid_argument(
            "mistral5: MXFP4 canonical view validation failed", __FILE__, __LINE__);
    }

    if (options.build_native_mxfp4) {
        if (!quantization::mxfp4::preshuffle_mxfp4_native(view, out.native)) {
            return Status::invalid_state(
                "mistral5: preshuffle_mxfp4_native failed", __FILE__, __LINE__);
        }
    }
    if (options.retain_canonical_mxfp4 || !options.build_native_mxfp4) {
        out.canonical_codes = std::move(codes);
        out.canonical_scales = std::move(scales);
    }
    return out;
}

}

Result<CheckpointIndex> CheckpointIndex::open(const std::string& model_dir) {
    CheckpointIndex out;
    const std::filesystem::path root(model_dir);
    const std::filesystem::path idx_path = root / "consolidated.safetensors.index.json";
    if (std::filesystem::exists(idx_path)) {
        std::ifstream f(idx_path);
        if (!f.is_open()) {
            return Status::invalid_argument(
                "mistral5: cannot open consolidated.safetensors.index.json",
                __FILE__, __LINE__);
        }
        Json j;
        try {
            j = Json::parse(f);
        } catch (const std::exception& e) {
            return Status::invalid_argument(
                (std::string("mistral5: invalid index json: ") + e.what()).c_str(),
                __FILE__, __LINE__);
        }
        if (!j.is_object() || !j.contains("weight_map") || !j.at("weight_map").is_object()) {
            return Status::invalid_argument(
                "mistral5: index json missing weight_map", __FILE__, __LINE__);
        }
        std::unordered_map<std::string, std::size_t> shard_to_idx;
        std::vector<std::string> shard_order;
        for (const auto& [tname, shard_val] : j.at("weight_map").items()) {
            if (!shard_val.is_string()) {
                return Status::invalid_argument(
                    "mistral5: weight_map entry must be string", __FILE__, __LINE__);
            }
            const std::string shard_rel = shard_val.get<std::string>();
            if (!is_safe_relative_path(shard_rel)) {
                return Status::invalid_argument(
                    "mistral5: unsafe shard path in index", __FILE__, __LINE__);
            }
            auto it = shard_to_idx.find(shard_rel);
            std::size_t shard_idx = 0u;
            if (it == shard_to_idx.end()) {
                shard_idx = shard_order.size();
                shard_to_idx[shard_rel] = shard_idx;
                shard_order.push_back(shard_rel);
            } else {
                shard_idx = it->second;
            }
            out.weight_map_[tname] = shard_idx;
        }
        out.shards_.reserve(shard_order.size());
        for (const auto& shard_rel : shard_order) {
            auto r = io::SafetensorsReader::open((root / shard_rel).string());
            if (!r.ok()) return r.status();
            out.shards_.push_back(r.release());
        }
        return out;
    }

    for (const char* single : {"consolidated.safetensors", "model.safetensors"}) {
        const std::filesystem::path single_path = root / single;
        if (!std::filesystem::exists(single_path)) continue;
        auto r = io::SafetensorsReader::open(single_path.string());
        if (!r.ok()) return r.status();
        auto names = r.value().list_tensors();
        if (!names.ok()) return names.status();
        for (const auto& name : names.value()) {
            out.weight_map_[name] = 0u;
        }
        out.shards_.push_back(r.release());
        return out;
    }

    return Status::invalid_argument(
        ("mistral5: no consolidated.safetensors(.index.json) found in " + model_dir).c_str(),
        __FILE__, __LINE__);
}

bool CheckpointIndex::has_tensor(const std::string& name) const {
    return weight_map_.find(name) != weight_map_.end();
}

Result<io::StTensorSpec> CheckpointIndex::tensor_spec(const std::string& name) const {
    const auto it = weight_map_.find(name);
    if (it == weight_map_.end()) {
        return Status::invalid_argument(
            ("mistral5: missing tensor " + name).c_str(), __FILE__, __LINE__);
    }
    return shards_[it->second].tensor_spec(name);
}

Result<const void*> CheckpointIndex::tensor_data(
    const std::string& name,
    std::size_t& out_bytes) const {
    const auto it = weight_map_.find(name);
    if (it == weight_map_.end()) {
        return Status::invalid_argument(
            ("mistral5: missing tensor " + name).c_str(), __FILE__, __LINE__);
    }
    return shards_[it->second].tensor_data(name, out_bytes);
}

Status validate_qscale_weight_spec(
    const CheckpointIndex& index,
    const std::string& weight_name,
    std::uint32_t out_features,
    std::uint32_t in_features,
    std::uint32_t block_size_in) {
    if (block_size_in == 0u || (in_features % block_size_in) != 0u) {
        return Status::invalid_argument(
            "mistral5: invalid block_size_in for qscale validation", __FILE__, __LINE__);
    }
    const std::string suffix = ".weight";
    const std::string qscale_name =
        weight_name.substr(0u, weight_name.size() - suffix.size()) + ".qscale_weight";
    auto spec_res = index.tensor_spec(qscale_name);
    if (!spec_res.ok()) return spec_res.status();
    const auto& spec = spec_res.value();
    const std::uint32_t expected_cols = in_features / block_size_in;
    if (spec.dtype != io::SType::F32 || spec.shape.size() != 2u ||
        spec.shape[0] != out_features || spec.shape[1] != expected_cols) {
        return Status::invalid_argument(
            ("mistral5: invalid qscale_weight spec for " + qscale_name).c_str(), __FILE__, __LINE__);
    }
    std::size_t raw_bytes = 0u;
    auto data_res = index.tensor_data(qscale_name, raw_bytes);
    if (!data_res.ok()) return data_res.status();
    const std::uint8_t* raw = static_cast<const std::uint8_t*>(data_res.value());
    const std::size_t n = static_cast<std::size_t>(out_features) * expected_cols;
    for (std::size_t i = 0u; i < n; ++i) {
        float v = 0.0f;
        std::memcpy(&v, raw + i * sizeof(float), sizeof(float));
        if (!std::isfinite(v) || v < 0.0f) {
            return Status::invalid_argument(
                ("mistral5: non-finite or negative qscale_weight in " + qscale_name).c_str(),
                __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Result<RankCheckpoint> load_rank_checkpoint(
    const std::string& model_dir,
    const LoadCheckpointOptions& options) {
    auto cfg_res = read_config(model_dir);
    if (!cfg_res.ok()) return cfg_res.status();
    const Mistral5Config cfg = cfg_res.release();

    auto tp_res = plan_tp_sharding(cfg, options.tp_size, options.tp_rank);
    if (!tp_res.ok()) return tp_res.status();
    const TpShardPlan tp = tp_res.value();

    auto idx_res = CheckpointIndex::open(model_dir);
    if (!idx_res.ok()) return idx_res.status();
    const CheckpointIndex index = idx_res.release();

    RankCheckpoint out{};
    out.config = cfg;
    out.tp = tp;

    for (const auto& [name, _] : index.weight_map()) {
        if (is_skipped_stage1_tensor(name)) {
            ++out.stats.skipped_non_stage1_tensors;
        }
    }

    auto emb = load_matrix_slice(
        index, "tok_embeddings.weight", cfg.vocab_size, cfg.dim,
        0u, cfg.vocab_size, 0u, cfg.dim);
    if (!emb.ok()) return emb.status();
    out.tok_embeddings = emb.release();

    auto fn = load_vector_slice(index, "norm.weight", cfg.dim, 0u, cfg.dim, false);
    if (!fn.ok()) return fn.status();
    out.final_norm = fn.release();

    if (cfg.wide_residual.enabled) {
        auto wr = load_vector_slice(
            index, "wide_residual_readout.read_logit",
            cfg.num_streams(), 0u, cfg.num_streams(), true);
        if (!wr.ok()) return wr.status();
        out.wide_readout_logit = wr.release();
    }

    const std::string lm_name = cfg.tied_embeddings ? "tok_embeddings.weight" : "output.weight";
    auto lm = load_matrix_slice(
        index, lm_name, cfg.vocab_size, cfg.dim,
        tp.vocab_offset, tp.local_vocab_size, 0u, cfg.dim);
    if (!lm.ok()) return lm.status();
    out.output_weight = lm.release();

    out.blocks.reserve(cfg.blocks.size());
    for (const auto& bspec : cfg.blocks) {
        BlockHostWeights bw{};
        bw.spec = bspec;
        const std::string p = "layers." + std::to_string(bspec.layer_index) + ".";

        if (bspec.mixer == MixerKind::Gdp) {
            auto an = load_vector_slice(index, p + "attention_norm.weight", cfg.dim, 0u, cfg.dim, false);
            if (!an.ok()) return an.status();
            bw.gdp.attention_norm = an.release();

            if (cfg.wide_residual.enabled) {
                auto conn = load_wide_connection(index, p + "attention_connection", cfg.num_streams());
                if (!conn.ok()) return conn.status();
                bw.gdp.connection = conn.release();
            }

            const std::uint32_t qk_d = cfg.gdp.qk_head_dim;
            const std::uint32_t v_d = cfg.gdp.v_head_dim;
            const std::uint32_t nh = cfg.gdp.num_householder;
            const std::uint32_t q_off = tp.gdp_qk_head_offset * qk_d;
            const std::uint32_t q_len = tp.local_gdp_qk_heads * qk_d;
            const std::uint32_t k_off = tp.gdp_qk_head_offset * nh * qk_d;
            const std::uint32_t k_len = tp.local_gdp_qk_heads * nh * qk_d;
            const std::uint32_t v_off = tp.gdp_v_head_offset * nh * v_d;
            const std::uint32_t v_len = tp.local_gdp_v_heads * nh * v_d;
            const std::uint32_t o_off = tp.gdp_v_head_offset * v_d;
            const std::uint32_t o_len = tp.local_gdp_v_heads * v_d;

            auto wq = load_matrix_slice(index, p + "attention.wq.weight", cfg.gdp_q_dim(), cfg.dim, q_off, q_len, 0u, cfg.dim);
            if (!wq.ok()) return wq.status();
            bw.gdp.wq = wq.release();

            auto wk = load_matrix_slice(index, p + "attention.wk.weight", cfg.gdp_k_dim(), cfg.dim, k_off, k_len, 0u, cfg.dim);
            if (!wk.ok()) return wk.status();
            bw.gdp.wk = wk.release();

            auto wv = load_matrix_slice(index, p + "attention.wv.weight", cfg.gdp_v_dim(), cfg.dim, v_off, v_len, 0u, cfg.dim);
            if (!wv.ok()) return wv.status();
            bw.gdp.wv = wv.release();

            auto wo = load_matrix_slice(index, p + "attention.wo.weight", cfg.dim, cfg.gdp_out_dim(), 0u, cfg.dim, o_off, o_len);
            if (!wo.ok()) return wo.status();
            bw.gdp.wo = wo.release();

            auto wog = load_matrix_slice(index, p + "attention.wo_gate.weight", cfg.gdp_out_dim(), cfg.dim, o_off, o_len, 0u, cfg.dim);
            if (!wog.ok()) return wog.status();
            bw.gdp.wo_gate = wog.release();

            auto wb = load_matrix_slice(index, p + "attention.w_beta.weight", cfg.gdp.n_v_heads * nh, cfg.dim, tp.gdp_v_head_offset * nh, tp.local_gdp_v_heads * nh, 0u, cfg.dim);
            if (!wb.ok()) return wb.status();
            bw.gdp.w_beta = wb.release();

            auto wd = load_matrix_slice(index, p + "attention.w_decay.weight", cfg.gdp.n_v_heads, cfg.dim, tp.gdp_v_head_offset, tp.local_gdp_v_heads, 0u, cfg.dim);
            if (!wd.ok()) return wd.status();
            bw.gdp.w_decay = wd.release();

            auto qc = load_matrix_slice(index, p + "attention.q_conv1d.weight", cfg.gdp_q_dim(), cfg.gdp.conv_kernel_size, q_off, q_len, 0u, cfg.gdp.conv_kernel_size, true);
            if (!qc.ok()) return qc.status();
            bw.gdp.q_conv1d = qc.release();

            auto kc = load_matrix_slice(index, p + "attention.k_conv1d.weight", cfg.gdp_k_dim(), cfg.gdp.conv_kernel_size, k_off, k_len, 0u, cfg.gdp.conv_kernel_size, true);
            if (!kc.ok()) return kc.status();
            bw.gdp.k_conv1d = kc.release();

            auto vc = load_matrix_slice(index, p + "attention.v_conv1d.weight", cfg.gdp_v_dim(), cfg.gdp.conv_kernel_size, v_off, v_len, 0u, cfg.gdp.conv_kernel_size, true);
            if (!vc.ok()) return vc.status();
            bw.gdp.v_conv1d = vc.release();

            auto al = load_vector_slice(index, p + "attention.decay.A_log", cfg.gdp.n_v_heads, tp.gdp_v_head_offset, tp.local_gdp_v_heads, true);
            if (!al.ok()) return al.status();
            bw.gdp.a_log = al.release();

            auto db = load_vector_slice(index, p + "attention.decay.dt_bias", cfg.gdp.n_v_heads, tp.gdp_v_head_offset, tp.local_gdp_v_heads, true);
            if (!db.ok()) return db.status();
            bw.gdp.dt_bias = db.release();

            auto on = load_vector_slice(index, p + "attention.o_norm.weight", cfg.gdp_out_dim(), o_off, o_len, false);
            if (!on.ok()) return on.status();
            bw.gdp.o_norm = on.release();
        } else if (bspec.mixer == MixerKind::SparseMqa) {
            auto an = load_vector_slice(index, p + "attention_norm.weight", cfg.dim, 0u, cfg.dim, false);
            if (!an.ok()) return an.status();
            bw.attn.attention_norm = an.release();

            if (cfg.wide_residual.enabled) {
                auto conn = load_wide_connection(index, p + "attention_connection", cfg.num_streams());
                if (!conn.ok()) return conn.status();
                bw.attn.connection = conn.release();
            }

            const std::uint32_t q_full = cfg.n_heads * cfg.head_dim;
            const std::uint32_t kv_full = cfg.n_kv_heads * cfg.head_dim;
            const std::uint32_t q_off = tp.attn_head_offset * cfg.head_dim;
            const std::uint32_t q_len = tp.local_attn_heads * cfg.head_dim;
            const std::uint32_t kv_off = tp.replicate_kv ? 0u : (tp.tp_rank * tp.local_attn_kv_heads * cfg.head_dim);
            const std::uint32_t kv_len = tp.local_attn_kv_heads * cfg.head_dim;

            Status qst = maybe_validate_qscale(index, options, cfg, p + "attention.wq.weight", q_full, cfg.dim, out.stats);
            if (!qst.ok()) return qst;
            qst = maybe_validate_qscale(index, options, cfg, p + "attention.wk.weight", kv_full, cfg.dim, out.stats);
            if (!qst.ok()) return qst;
            qst = maybe_validate_qscale(index, options, cfg, p + "attention.wv.weight", kv_full, cfg.dim, out.stats);
            if (!qst.ok()) return qst;
            qst = maybe_validate_qscale(index, options, cfg, p + "attention.wo.weight", cfg.dim, q_full, out.stats);
            if (!qst.ok()) return qst;

            auto wq = load_matrix_slice(index, p + "attention.wq.weight", q_full, cfg.dim, q_off, q_len, 0u, cfg.dim);
            if (!wq.ok()) return wq.status();
            bw.attn.wq = wq.release();

            auto wk = load_matrix_slice(index, p + "attention.wk.weight", kv_full, cfg.dim, kv_off, kv_len, 0u, cfg.dim);
            if (!wk.ok()) return wk.status();
            bw.attn.wk = wk.release();

            auto wv = load_matrix_slice(index, p + "attention.wv.weight", kv_full, cfg.dim, kv_off, kv_len, 0u, cfg.dim);
            if (!wv.ok()) return wv.status();
            bw.attn.wv = wv.release();

            auto wo = load_matrix_slice(index, p + "attention.wo.weight", cfg.dim, q_full, 0u, cfg.dim, q_off, q_len);
            if (!wo.ok()) return wo.status();
            bw.attn.wo = wo.release();

            if (bspec.has_dsa_indexer) {
                bw.attn.has_indexer = true;
                const std::string ip = p + "attention.indexer.";
                const std::uint32_t id_q = cfg.dsa.n_heads * cfg.dsa.head_dim;
                qst = maybe_validate_qscale(index, options, cfg, ip + "wq_b.weight", id_q, cfg.dim, out.stats);
                if (!qst.ok()) return qst;

                auto qnw = load_vector_slice(index, ip + "q_input_norm.weight", cfg.dim, 0u, cfg.dim, false);
                if (!qnw.ok()) return qnw.status();
                bw.attn.indexer.q_input_norm_weight = qnw.release();

                auto qnb = load_vector_slice(index, ip + "q_input_norm.bias", cfg.dim, 0u, cfg.dim, false);
                if (!qnb.ok()) return qnb.status();
                bw.attn.indexer.q_input_norm_bias = qnb.release();

                auto wqb = load_matrix_slice(index, ip + "wq_b.weight", id_q, cfg.dim, 0u, id_q, 0u, cfg.dim);
                if (!wqb.ok()) return wqb.status();
                bw.attn.indexer.wq_b = wqb.release();

                auto iwk = load_matrix_slice(index, ip + "wk.weight", cfg.dsa.head_dim, cfg.dim, 0u, cfg.dsa.head_dim, 0u, cfg.dim);
                if (!iwk.ok()) return iwk.status();
                bw.attn.indexer.wk = iwk.release();

                auto knw = load_vector_slice(index, ip + "k_norm.weight", cfg.dsa.head_dim, 0u, cfg.dsa.head_dim, false);
                if (!knw.ok()) return knw.status();
                bw.attn.indexer.k_norm_weight = knw.release();

                auto knb = load_vector_slice(index, ip + "k_norm.bias", cfg.dsa.head_dim, 0u, cfg.dsa.head_dim, false);
                if (!knb.ok()) return knb.status();
                bw.attn.indexer.k_norm_bias = knb.release();

                auto wp = load_matrix_slice(index, ip + "weights_proj.weight", cfg.dsa.n_heads, cfg.dim, 0u, cfg.dsa.n_heads, 0u, cfg.dim);
                if (!wp.ok()) return wp.status();
                bw.attn.indexer.weights_proj = wp.release();
            }
        }

        if (bspec.ffn == FfnKind::Dense) {
            auto fn_w = load_vector_slice(index, p + "ffn_norm.weight", cfg.dim, 0u, cfg.dim, false);
            if (!fn_w.ok()) return fn_w.status();
            bw.dense_ffn.ffn_norm = fn_w.release();

            if (cfg.wide_residual.enabled) {
                auto conn = load_wide_connection(index, p + "ffn_connection", cfg.num_streams());
                if (!conn.ok()) return conn.status();
                bw.dense_ffn.connection = conn.release();
            }

            Status qst = maybe_validate_qscale(index, options, cfg, p + "ffn.ffn.w1.weight", cfg.hidden_dim, cfg.dim, out.stats);
            if (!qst.ok()) return qst;
            qst = maybe_validate_qscale(index, options, cfg, p + "ffn.ffn.w2.weight", cfg.dim, cfg.hidden_dim, out.stats);
            if (!qst.ok()) return qst;

            auto w1 = load_matrix_slice(
                index, p + "ffn.ffn.w1.weight", cfg.hidden_dim, cfg.dim,
                tp.dense_hidden_offset, tp.local_dense_hidden, 0u, cfg.dim);
            if (!w1.ok()) return w1.status();
            bw.dense_ffn.w1 = w1.release();

            auto w2 = load_matrix_slice(
                index, p + "ffn.ffn.w2.weight", cfg.dim, cfg.hidden_dim,
                0u, cfg.dim, tp.dense_hidden_offset, tp.local_dense_hidden);
            if (!w2.ok()) return w2.status();
            bw.dense_ffn.w2 = w2.release();
        } else if (bspec.ffn == FfnKind::LatentMoE || bspec.ffn == FfnKind::LatentShortcutMoE) {
            auto fn_w = load_vector_slice(index, p + "ffn_norm.weight", cfg.dim, 0u, cfg.dim, false);
            if (!fn_w.ok()) return fn_w.status();
            bw.moe.ffn_norm = fn_w.release();

            if (cfg.wide_residual.enabled) {
                auto conn = load_wide_connection(index, p + "ffn_connection", cfg.num_streams());
                if (!conn.ok()) return conn.status();
                bw.moe.connection = conn.release();
            }

            bw.moe.has_shortcut = (bspec.ffn == FfnKind::LatentShortcutMoE);
            if (bw.moe.has_shortcut) {
                if (cfg.wide_residual.enabled) {
                    auto sr = load_vector_slice(
                        index, p + "shortcut_moe_reader.read_logit",
                        cfg.num_streams(), 0u, cfg.num_streams(), true);
                    if (!sr.ok()) return sr.status();
                    bw.moe.shortcut_reader_logit = sr.release();
                }
                auto spn = load_vector_slice(
                    index, p + "shortcut_moe_pre_norm.weight", cfg.dim, 0u, cfg.dim, false);
                if (!spn.ok()) return spn.status();
                bw.moe.shortcut_pre_norm = spn.release();
            }

            auto gate = load_matrix_slice(
                index, p + "gate.weight", cfg.moe.num_experts, cfg.dim,
                0u, cfg.moe.num_experts, 0u, cfg.dim);
            if (!gate.ok()) return gate.status();
            bw.moe.gate = gate.release();

            if (cfg.moe.use_load_balancing_bias) {
                auto rb = load_vector_slice(
                    index, p + "router_biases", cfg.moe.num_experts, 0u, cfg.moe.num_experts, true);
                if (!rb.ok()) return rb.status();
                bw.moe.router_biases = rb.release();
            }

            const std::uint32_t ld = cfg.moe.expert_latent_dim;
            auto down = load_matrix_slice(
                index, p + "routed_expert_down_proj.weight", ld, cfg.dim,
                0u, ld, 0u, cfg.dim);
            if (!down.ok()) return down.status();
            bw.moe.down_proj = down.release();

            if (cfg.moe.expert_latent_rms_norm) {
                auto ln = load_vector_slice(
                    index, p + "routed_expert_norm.weight", ld, 0u, ld, false);
                if (!ln.ok()) return ln.status();
                bw.moe.latent_norm = ln.release();
            }

            auto up = load_matrix_slice(
                index, p + "routed_expert_up_proj.weight", cfg.dim, ld,
                0u, cfg.dim, 0u, ld);
            if (!up.ok()) return up.status();
            bw.moe.up_proj = up.release();

            const std::uint32_t total_shared =
                cfg.moe.expert_hidden_dim * std::max(1u, cfg.moe.num_shared_experts);
            Status qst = maybe_validate_qscale(index, options, cfg, p + "shared_experts.w1.weight", total_shared, cfg.dim, out.stats);
            if (!qst.ok()) return qst;
            qst = maybe_validate_qscale(index, options, cfg, p + "shared_experts.w2.weight", cfg.dim, total_shared, out.stats);
            if (!qst.ok()) return qst;

            auto sw1 = load_matrix_slice(
                index, p + "shared_experts.w1.weight", total_shared, cfg.dim,
                tp.shared_hidden_offset, tp.local_shared_hidden, 0u, cfg.dim);
            if (!sw1.ok()) return sw1.status();
            bw.moe.shared_w1 = sw1.release();

            auto sw2 = load_matrix_slice(
                index, p + "shared_experts.w2.weight", cfg.dim, total_shared,
                0u, cfg.dim, tp.shared_hidden_offset, tp.local_shared_hidden);
            if (!sw2.ok()) return sw2.status();
            bw.moe.shared_w2 = sw2.release();

            if (!cfg.pack_mxfp4_routed_experts) {
                return Status::unsupported(
                    "mistral5: Stage 1 requires PackMxfp4RoutedExperts=true",
                    __FILE__, __LINE__);
            }
            bw.moe.routed.format = RoutedExpertFormat::Mxfp4;
            auto w1_plane = load_mxfp4_expert_plane(
                index, bspec.layer_index, "w1",
                cfg.moe.num_experts,
                cfg.moe.expert_hidden_dim, ld,
                tp.expert_hidden_offset, tp.local_expert_hidden,
                0u, ld,
                options);
            if (!w1_plane.ok()) return w1_plane.status();
            bw.moe.routed.w1_mxfp4 = w1_plane.release();
            ++out.stats.mxfp4_expert_planes_loaded;
            if (bw.moe.routed.w1_mxfp4.native.row_ref_exact) {
                ++out.stats.mxfp4_row_ref_exact_planes;
            }

            auto w2_plane = load_mxfp4_expert_plane(
                index, bspec.layer_index, "w2",
                cfg.moe.num_experts,
                ld, cfg.moe.expert_hidden_dim,
                0u, ld,
                tp.expert_hidden_offset, tp.local_expert_hidden,
                options);
            if (!w2_plane.ok()) return w2_plane.status();
            bw.moe.routed.w2_mxfp4 = w2_plane.release();
            ++out.stats.mxfp4_expert_planes_loaded;
            if (bw.moe.routed.w2_mxfp4.native.row_ref_exact) {
                ++out.stats.mxfp4_row_ref_exact_planes;
            }
        }

        out.blocks.push_back(std::move(bw));
    }

    return out;
}

}
