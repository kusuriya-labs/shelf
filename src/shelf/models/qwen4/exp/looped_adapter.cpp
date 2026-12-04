#include <shelf/models/qwen4/exp/looped_adapter.h>
#include <shelf/io/safetensors_reader.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <unordered_set>
#include <vector>

namespace shelf::qwen4::exp {
namespace {

using shelf::qwen4::LoopedF32Matrix;
using shelf::qwen4::LoopedRouterLora;

using shelf::qwen_hybrid::load_looped_lora_pair;
using shelf::qwen_hybrid::read_looped_f32_vector;
using shelf::qwen_hybrid::upload_looped_f32_tensor;

Status invalid_arg(const std::string& msg) {
    return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
}

Status load_f32_matrix(
    const shelf::io::SafetensorsReader& reader, const std::string& key,
    std::uint32_t rows, std::uint32_t cols, gpu::GpuArena& arena, hipStream_t stream,
    LoopedF32Matrix& out, std::size_t& allocated_bytes) {
    std::vector<std::size_t> shape;
    auto data = read_looped_f32_vector(reader, key, shape, {rows, cols});
    if (!data.ok()) return data.status();
    out.rows = rows;
    out.cols = cols;
    return upload_looped_f32_tensor(arena, stream, data.value(), shape, out.values, allocated_bytes);
}

Status load_router_lora(
    const shelf::io::SafetensorsReader& reader, const std::string& key,
    std::uint32_t rank, std::uint32_t hidden, std::uint32_t experts, float scale,
    std::uint32_t depth, std::uint32_t t_max, bool per_pass,
    gpu::GpuArena& arena, hipStream_t stream, LoopedRouterLora& out,
    std::size_t& allocated_bytes, std::uint32_t min_slots) {
    Status st = load_f32_matrix(reader, key + ".lora_a", rank, hidden, arena, stream,
                                out.lora_a, allocated_bytes);
    if (!st.ok()) return st;
    st = load_f32_matrix(reader, key + ".lora_b", experts, rank, arena, stream,
                         out.lora_b, allocated_bytes);
    if (!st.ok()) return st;
    out.coda_scale = scale;
    if (!per_pass) return Status::make_ok();
    return shelf::qwen_hybrid::load_looped_pass_gates(reader, key, rank, scale, depth, t_max,
                                                      arena, stream, out.pass_gates,
                                                      allocated_bytes, min_slots);
}

Status validate_dflash_bridges(
    const shelf::io::SafetensorsReader& reader,
    const std::vector<std::string>& all_keys,
    std::uint32_t num_hidden_layers,
    std::uint32_t hidden_size,
    bool read_values,
    std::unordered_set<std::string>& consumed,
    std::vector<std::uint32_t>& out_layers) {
    struct BridgeTriplet {
        bool has_norm = false;
        bool has_a = false;
        bool has_b = false;
        std::uint32_t rank_a = 0;
        std::uint32_t rank_b = 0;
    };
    std::map<std::uint32_t, BridgeTriplet> bridges;
    constexpr const char* kPrefix = "dflash_bridges.layer_";
    const std::size_t kPrefixLen = std::strlen(kPrefix);
    for (const std::string& key : all_keys) {
        if (key.rfind("dflash_bridges.", 0u) != 0u) continue;
        if (key.rfind(kPrefix, 0u) != 0u) {
            return invalid_arg("unexpected dflash_bridges tensor key: " + key);
        }
        const std::size_t dot = key.find('.', kPrefixLen);
        if (dot == std::string::npos || dot == kPrefixLen) {
            return invalid_arg("malformed dflash_bridges key: " + key);
        }
        const std::string lid_str = key.substr(kPrefixLen, dot - kPrefixLen);
        std::uint32_t lid = 0;
        const auto parsed = std::from_chars(lid_str.data(), lid_str.data() + lid_str.size(), lid);
        if (parsed.ec != std::errc{} || parsed.ptr != lid_str.data() + lid_str.size() ||
            lid >= num_hidden_layers || lid_str != std::to_string(lid)) {
            return invalid_arg("invalid dflash_bridges layer id: " + key);
        }
        const std::string suffix = key.substr(dot + 1u);
        auto spec_res = reader.tensor_spec(key);
        if (!spec_res.ok()) return spec_res.status();
        const auto& spec = spec_res.value();
        if (spec.dtype != shelf::io::SType::F32 && spec.dtype != shelf::io::SType::BF16) {
            return invalid_arg("dflash_bridges tensor dtype must be F32 or BF16: " + key);
        }
        auto& entry = bridges[lid];
        std::vector<std::size_t> shape;
        if (suffix == "norm.weight") {
            if (spec.shape.size() != 1u || spec.shape[0] != hidden_size) {
                return invalid_arg("unexpected shape for " + key);
            }
            if (read_values) {
                auto v = read_looped_f32_vector(reader, key, shape, {hidden_size});
                if (!v.ok()) return v.status();
            }
            entry.has_norm = true;
        } else if (suffix == "proj_a") {
            if (spec.shape.size() != 2u || spec.shape[0] == 0u ||
                spec.shape[0] > UINT32_MAX || spec.shape[1] != hidden_size) {
                return invalid_arg("unexpected shape for " + key);
            }
            if (read_values) {
                auto v = read_looped_f32_vector(reader, key, shape, {0u, hidden_size}, 1u);
                if (!v.ok()) return v.status();
            }
            entry.has_a = true;
            entry.rank_a = static_cast<std::uint32_t>(spec.shape[0]);
        } else if (suffix == "proj_b") {
            if (spec.shape.size() != 2u || spec.shape[0] != hidden_size ||
                spec.shape[1] == 0u || spec.shape[1] > UINT32_MAX) {
                return invalid_arg("unexpected shape for " + key);
            }
            if (read_values) {
                auto v = read_looped_f32_vector(reader, key, shape, {hidden_size, 0u});
                if (!v.ok()) return v.status();
            }
            entry.has_b = true;
            entry.rank_b = static_cast<std::uint32_t>(spec.shape[1]);
        } else {
            return invalid_arg("unexpected dflash_bridges suffix: " + key);
        }
        consumed.insert(key);
    }

    out_layers.clear();
    for (const auto& [lid, b] : bridges) {
        if (!b.has_norm || !b.has_a || !b.has_b || b.rank_a != b.rank_b) {
            return invalid_arg("incomplete or rank-mismatched dflash_bridges for layer " +
                               std::to_string(lid));
        }
        out_layers.push_back(lid);
    }
    return Status::make_ok();
}

void record_lora_keys(
    const std::string& prefix,
    bool has_pass_deltas,
    std::unordered_set<std::string>& consumed) {
    consumed.insert(prefix + ".lora_a");
    consumed.insert(prefix + ".lora_b");
    if (has_pass_deltas) {
        consumed.insert(prefix + ".pass_delta");
        consumed.insert(prefix + ".rem_delta");
    }
}

void record_expected_keys(
    const Qwen4ExpLoopedAdapterMetadata& meta,
    const Qwen4ExpTextConfig& model_config,
    std::unordered_set<std::string>& consumed) {
    consumed.insert("workspace_entry.entry_a");
    consumed.insert("workspace_entry.entry_b");
    consumed.insert("workspace_entry.norm_s.weight");
    consumed.insert("workspace_entry.norm_a.weight");
    consumed.insert("workspace_entry.g_state_base");
    consumed.insert("workspace_entry.g_state_pass");
    consumed.insert("workspace_entry.g_state_rem");
    consumed.insert("workspace_entry.g_mix_base");
    consumed.insert("workspace_entry.g_mix_pass");
    consumed.insert("workspace_entry.g_mix_rem");

    const std::uint32_t core_count = meta.core_end - meta.core_start;
    for (std::uint32_t i = 0u; i < core_count; ++i) {
        const std::string cprefix = "core_steps." + std::to_string(i);
        const std::string mprefix = cprefix + ".mixer";
        consumed.insert(mprefix + ".mix_a");
        consumed.insert(mprefix + ".mix_b");
        consumed.insert(mprefix + ".norm.weight");
        consumed.insert(mprefix + ".gamma");
        consumed.insert(mprefix + ".gamma_pass");
        consumed.insert(mprefix + ".gamma_rem");
        consumed.insert(mprefix + ".delta_kappa");
        consumed.insert(mprefix + ".dkappa_pass");
        consumed.insert(mprefix + ".dkappa_rem");

        const bool is_gdn = shelf::qwen_hybrid::layer_is_gdn(model_config, meta.core_start + i);
        const std::string lprefix = cprefix + ".layer.";
        if (is_gdn) {
            record_lora_keys(lprefix + "linear_attn.in_proj_qkv", true, consumed);
            record_lora_keys(lprefix + "linear_attn.in_proj_z", true, consumed);
            record_lora_keys(lprefix + "linear_attn.in_proj_b", true, consumed);
            record_lora_keys(lprefix + "linear_attn.in_proj_a", true, consumed);
            record_lora_keys(lprefix + "linear_attn.out_proj", true, consumed);
        } else {
            record_lora_keys(lprefix + "self_attn.q_proj", true, consumed);
            record_lora_keys(lprefix + "self_attn.k_proj", true, consumed);
            record_lora_keys(lprefix + "self_attn.v_proj", true, consumed);
            record_lora_keys(lprefix + "self_attn.o_proj", true, consumed);
        }
        record_lora_keys(lprefix + "mlp.shared_expert.gate_proj", true, consumed);
        record_lora_keys(lprefix + "mlp.shared_expert.up_proj", true, consumed);
        record_lora_keys(lprefix + "mlp.shared_expert.down_proj", true, consumed);
        if (meta.router_lora_rank > 0u) {
            record_lora_keys(lprefix + "mlp.gate", true, consumed);
        }
    }

    for (std::uint32_t j = 0u; j < meta.coda_lora_layers; ++j) {
        const bool is_gdn = shelf::qwen_hybrid::layer_is_gdn(model_config, meta.core_end + j);
        const std::string cprefix = "coda." + std::to_string(j) + ".";
        if (meta.coda_lora_rank > 0u) {
            if (is_gdn) {
                record_lora_keys(cprefix + "linear_attn.in_proj_qkv", false, consumed);
                record_lora_keys(cprefix + "linear_attn.in_proj_z", false, consumed);
                record_lora_keys(cprefix + "linear_attn.in_proj_b", false, consumed);
                record_lora_keys(cprefix + "linear_attn.in_proj_a", false, consumed);
                record_lora_keys(cprefix + "linear_attn.out_proj", false, consumed);
            } else {
                record_lora_keys(cprefix + "self_attn.q_proj", false, consumed);
                record_lora_keys(cprefix + "self_attn.k_proj", false, consumed);
                record_lora_keys(cprefix + "self_attn.v_proj", false, consumed);
                record_lora_keys(cprefix + "self_attn.o_proj", false, consumed);
            }
            record_lora_keys(cprefix + "mlp.shared_expert.gate_proj", false, consumed);
            record_lora_keys(cprefix + "mlp.shared_expert.up_proj", false, consumed);
            record_lora_keys(cprefix + "mlp.shared_expert.down_proj", false, consumed);
        }
        if (meta.coda_router_lora_rank > 0u) {
            record_lora_keys(cprefix + "mlp.gate", false, consumed);
        }
    }
}

}

Result<std::pair<std::string, std::string>> resolve_looped_adapter_files(
    const std::string& path) {
    return shelf::qwen_hybrid::resolve_looped_adapter_files(path, "ckpt_final.safetensors");
}

Result<Qwen4ExpLoopedAdapterMetadata> read_looped_adapter_metadata(const std::string& json_path) {
    std::ifstream ifs(json_path);
    if (!ifs.is_open()) {
        return invalid_arg("failed to open qwen4exp loop adapter JSON: " + json_path);
    }
    nlohmann::json j = nlohmann::json::parse(ifs, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
        return invalid_arg("invalid JSON in qwen4exp loop adapter file: " + json_path);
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
    auto read_opt_uint = [&](const nlohmann::json& obj, const char* key, uint32_t fallback) {
        if (!obj.contains(key) || obj.at(key).is_null()) return fallback;
        return read_uint(obj, key);
    };

    Qwen4ExpLoopedAdapterMetadata meta;
    try {
        meta.version = read_uint(j, "version");
        meta.core_start = read_uint(lc, "core_start");
        meta.core_end = read_uint(lc, "core_end");
        meta.num_passes = read_opt_uint(lc, "num_passes", 2u);
        meta.max_passes = read_opt_uint(lc, "max_passes", 8u);
        meta.hc_count = read_opt_uint(lc, "hc_count", 4u);
        meta.hidden_size = read_opt_uint(lc, "hidden_size", 2560u);
        meta.entry_rank = read_opt_uint(lc, "entry_rank", read_uint(lc, "mixer_rank"));
        meta.mixer_rank = read_uint(lc, "mixer_rank");
        meta.lora_rank = read_uint(lc, "lora_rank");
        meta.lora_alpha = lc.at("lora_alpha").get<float>();
        meta.coda_lora_rank = read_opt_uint(lc, "coda_lora_rank", meta.lora_rank);
        meta.coda_lora_layers = read_opt_uint(lc, "coda_lora_layers", 8u);
        meta.per_pass_conditioning = lc.at("per_pass_conditioning").get<bool>();

        const bool has_router_flag = lc.contains("lora_moe_router");
        const bool lora_moe_router = has_router_flag ? lc.at("lora_moe_router").get<bool>() : false;
        if (lora_moe_router || lc.contains("router_lora_rank")) {
            meta.router_lora_rank = read_opt_uint(lc, "router_lora_rank", meta.lora_rank);
            meta.coda_router_lora_rank =
                read_opt_uint(lc, "coda_router_lora_rank", meta.router_lora_rank);
        } else {
            meta.router_lora_rank = 0u;
            meta.coda_router_lora_rank = 0u;
        }

        if (j.contains("T_max") && !j.at("T_max").is_null()) {
            meta.t_max = read_uint(j, "T_max");
        } else if (lc.contains("max_trained_passes") && !lc.at("max_trained_passes").is_null()) {
            meta.t_max = read_uint(lc, "max_trained_passes");
        } else if (lc.contains("T_max") && !lc.at("T_max").is_null()) {
            meta.t_max = read_uint(lc, "T_max");
        } else if (lc.contains("t_max") && !lc.at("t_max").is_null()) {
            meta.t_max = read_uint(lc, "t_max");
        } else {
            meta.t_max = (meta.max_passes != UINT32_MAX) ? (meta.max_passes + 1u) : UINT32_MAX;
        }

        meta.num_tensors = read_opt_uint(j, "num_tensors", 0u);
        meta.loop_cd_omega = lc.contains("loop_cd_omega") && !lc.at("loop_cd_omega").is_null()
            ? lc.at("loop_cd_omega").get<float>()
            : 0.0f;
        meta.loop_cd_ref = lc.contains("loop_cd_ref") && !lc.at("loop_cd_ref").is_null()
            ? lc.at("loop_cd_ref").get<std::string>()
            : "prev";

        if (!lc.value("loop_cd_rms_match", true) || lc.value("fp32_lora_eval", false)) {
            return invalid_arg("unsupported qwen4exp loop adapter precision or RMS mode in " + json_path);
        }
        if (lc.contains("mixer_layers")) {
            const auto& ids = lc.at("mixer_layers");
            if (!ids.is_array() || meta.core_end < meta.core_start ||
                ids.size() != meta.core_end - meta.core_start) {
                return invalid_arg("qwen4exp loop adapter requires a mixer at every core layer");
            }
            std::unordered_set<std::uint32_t> unique;
            for (const auto& id : ids) {
                if (!id.is_number_unsigned() || id.get<std::uint64_t>() >= meta.core_end ||
                    id.get<std::uint64_t>() < meta.core_start ||
                    !unique.insert(id.get<std::uint32_t>()).second) {
                    return invalid_arg("invalid qwen4exp loop adapter mixer layer");
                }
            }
        }
        if (lc.value("mode", "gated_workspace") != "gated_workspace" ||
            lc.value("s_hat_mode", "mul_ref_rms") != "mul_ref_rms" ||
            lc.value("mixer_source", "core_exit") != "core_exit" ||
            lc.value("loop_cd_rms_mode", "global") != "global") {
            return invalid_arg("unsupported qwen4exp loop adapter configuration in " + json_path);
        }
    } catch (const nlohmann::json::exception& err) {
        return invalid_arg("invalid qwen4exp loop_config in " + json_path + ": " + err.what());
    }

    const auto valid_rank_pos = [](uint32_t rank) { return rank > 0u && rank <= 128u; };
    const auto valid_rank_opt = [](uint32_t rank) { return rank <= 128u; };
    if (meta.version != 3u || meta.t_max < 2u || meta.t_max == UINT32_MAX ||
        meta.max_passes < 2u || meta.max_passes == UINT32_MAX ||
        meta.num_passes == 0u || meta.num_passes == UINT32_MAX ||
        meta.core_start == 0u || meta.core_end <= meta.core_start || meta.core_end == UINT32_MAX ||
        meta.hc_count != 4u ||
        meta.hidden_size == 0u || meta.hidden_size == UINT32_MAX ||
        meta.coda_lora_layers == UINT32_MAX || meta.num_tensors == UINT32_MAX ||
        !std::isfinite(meta.lora_alpha) || !std::isfinite(meta.loop_cd_omega) ||
        meta.loop_cd_omega > 2.0f || meta.loop_cd_omega < -2.0f ||
        (meta.loop_cd_ref != "prev" && meta.loop_cd_ref != "first") ||
        !meta.per_pass_conditioning || !valid_rank_pos(meta.entry_rank) ||
        !valid_rank_pos(meta.mixer_rank) || !valid_rank_pos(meta.lora_rank) ||
        !valid_rank_opt(meta.coda_lora_rank) || !valid_rank_opt(meta.router_lora_rank) ||
        !valid_rank_opt(meta.coda_router_lora_rank)) {
        return invalid_arg("unsupported qwen4exp loop_config geometry in " + json_path);
    }
    return meta;
}

Result<Qwen4ExpLoopedAdapterWeights> load_looped_adapter_weights(
    const std::string& adapter_path,
    const Qwen4ExpTextConfig& model_config,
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
    const Qwen4ExpLoopedAdapterMetadata& meta = meta_res.value();

    if (meta.hc_count != model_config.hc_count || meta.hidden_size != model_config.hidden_size) {
        return invalid_arg("qwen4exp loop adapter hc_count/hidden_size mismatch with model");
    }
    if (meta.core_end > model_config.num_hidden_layers ||
        meta.coda_lora_layers > model_config.num_hidden_layers - meta.core_end) {
        return invalid_arg("qwen4exp loop adapter core/coda exceeds model hidden layers");
    }
    for (std::uint32_t l = meta.core_start; l < meta.core_end; ++l) {
        if (model_config.layer_has_ple(l)) {
            return invalid_arg("qwen4exp loop adapter core cannot include PLE layers");
        }
    }

    auto reader_res = shelf::io::SafetensorsReader::open(st_path);
    if (!reader_res.ok()) return reader_res.status();
    const auto& reader = reader_res.value();

    auto keys_res = reader.list_tensors();
    if (!keys_res.ok()) return keys_res.status();
    const auto& all_keys = keys_res.value();
    if (meta.num_tensors != 0u && all_keys.size() != meta.num_tensors) {
        return invalid_arg("qwen4exp loop adapter tensor count mismatch with JSON num_tensors");
    }

    std::unordered_set<std::string> consumed;
    consumed.reserve(all_keys.size());
    record_expected_keys(meta, model_config, consumed);

    Qwen4ExpLoopedAdapterWeights out;
    out.meta = meta;
    out.loop_depth = loop_depth;

    Status bridge_st = validate_dflash_bridges(
        reader, all_keys, static_cast<std::uint32_t>(model_config.num_hidden_layers),
        meta.hidden_size, loop_depth >= 2u, consumed, out.dflash_bridge_layers);
    if (!bridge_st.ok()) return bridge_st;

    const std::unordered_set<std::string> present_set(all_keys.begin(), all_keys.end());
    for (const std::string& exp_key : consumed) {
        if (present_set.find(exp_key) == present_set.end()) {
            return invalid_arg("missing expected tensor in qwen4exp loop adapter: " + exp_key);
        }
    }
    for (const std::string& actual_key : all_keys) {
        if (actual_key.ends_with("_pass") || actual_key.ends_with("_rem") ||
            actual_key.ends_with(".pass_delta") || actual_key.ends_with(".rem_delta")) {
            auto spec = reader.tensor_spec(actual_key);
            if (!spec.ok()) return spec.status();
            if (spec.value().shape.size() != 2u || spec.value().shape[0] != meta.max_passes - 1u) {
                return invalid_arg("qwen4exp loop adapter pass slot count mismatch: " + actual_key);
            }
        }
        if (consumed.find(actual_key) == consumed.end()) {
            return invalid_arg("unexpected tensor in qwen4exp loop adapter: " + actual_key);
        }
    }

    if (loop_depth < 2u) return out;

    const auto [think_start, think_end] = shelf::qwen_hybrid::read_think_token_ids(model_dir);
    if (think_start < 0 || think_end < 0 || think_start == think_end ||
        static_cast<uint32_t>(think_start) >= model_config.vocab_size ||
        static_cast<uint32_t>(think_end) >= model_config.vocab_size) {
        return invalid_arg("invalid think token IDs for the model vocabulary");
    }
    out.think_start_token_id = think_start;
    out.think_end_token_id = think_end;

    const std::uint32_t H = static_cast<std::uint32_t>(model_config.hidden_size);
    const std::uint32_t hc = static_cast<std::uint32_t>(model_config.hc_count);
    const std::uint32_t stream_dim = hc * H;
    const std::uint32_t shared_inter =
        static_cast<std::uint32_t>(model_config.ffn.shared_expert_intermediate_size);
    const std::uint32_t num_experts =
        static_cast<std::uint32_t>(model_config.ffn.num_experts);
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
    const std::uint32_t min_slots = std::min(meta.max_passes - 1u, meta.t_max - 1u);

    Status st = load_f32_matrix(
        reader, "workspace_entry.entry_a", meta.entry_rank, 2u * stream_dim,
        arena, stream, out.entry_a, out.allocated_bytes);
    if (!st.ok()) return st;
    st = load_f32_matrix(
        reader, "workspace_entry.entry_b", stream_dim, meta.entry_rank,
        arena, stream, out.entry_b, out.allocated_bytes);
    if (!st.ok()) return st;

    std::vector<std::size_t> shape;
    auto norm_s = read_looped_f32_vector(reader, "workspace_entry.norm_s.weight", shape, {stream_dim});
    if (!norm_s.ok()) return norm_s.status();
    auto norm_a = read_looped_f32_vector(reader, "workspace_entry.norm_a.weight", shape, {stream_dim});
    if (!norm_a.ok()) return norm_a.status();
    std::vector<float> entry_norms(2u * stream_dim);
    std::memcpy(entry_norms.data(), norm_s.value().data(), stream_dim * sizeof(float));
    std::memcpy(entry_norms.data() + stream_dim, norm_a.value().data(), stream_dim * sizeof(float));
    st = upload_looped_f32_tensor(arena, stream, entry_norms, {2u * stream_dim}, out.entry_norms,
                                  out.allocated_bytes);
    if (!st.ok()) return st;

    auto gs_base = read_looped_f32_vector(reader, "workspace_entry.g_state_base", shape, {stream_dim});
    if (!gs_base.ok()) return gs_base.status();
    auto gs_pass = read_looped_f32_vector(reader, "workspace_entry.g_state_pass", shape, {0u, stream_dim}, min_slots);
    if (!gs_pass.ok()) return gs_pass.status();
    const std::uint32_t gs_pass_slots = static_cast<std::uint32_t>(shape[0]);
    auto gs_rem = read_looped_f32_vector(reader, "workspace_entry.g_state_rem", shape, {0u, stream_dim}, min_slots);
    if (!gs_rem.ok()) return gs_rem.status();
    const std::uint32_t gs_rem_slots = static_cast<std::uint32_t>(shape[0]);

    auto gm_base = read_looped_f32_vector(reader, "workspace_entry.g_mix_base", shape, {stream_dim});
    if (!gm_base.ok()) return gm_base.status();
    auto gm_pass = read_looped_f32_vector(reader, "workspace_entry.g_mix_pass", shape, {0u, stream_dim}, min_slots);
    if (!gm_pass.ok()) return gm_pass.status();
    const std::uint32_t gm_pass_slots = static_cast<std::uint32_t>(shape[0]);
    auto gm_rem = read_looped_f32_vector(reader, "workspace_entry.g_mix_rem", shape, {0u, stream_dim}, min_slots);
    if (!gm_rem.ok()) return gm_rem.status();
    const std::uint32_t gm_rem_slots = static_cast<std::uint32_t>(shape[0]);

    const std::uint32_t extra_passes = loop_depth - 1u;
    out.entry_gates.resize(extra_passes);
    for (std::uint32_t e = 0; e < extra_passes; ++e) {
        const auto s_slots = shelf::runtime::resolve_loop_pass_slots(
            e, loop_depth, gs_pass_slots, gs_rem_slots, meta.t_max);
        const auto m_slots = shelf::runtime::resolve_loop_pass_slots(
            e, loop_depth, gm_pass_slots, gm_rem_slots, meta.t_max);
        std::vector<float> packed(2u * stream_dim);
        for (std::uint32_t d = 0; d < stream_dim; ++d) {
            const float gs = gs_base.value()[d] +
                gs_pass.value()[static_cast<std::size_t>(s_slots.pass_idx) * stream_dim + d] +
                gs_rem.value()[static_cast<std::size_t>(s_slots.rem_idx) * stream_dim + d];
            const float gm = gm_base.value()[d] +
                gm_pass.value()[static_cast<std::size_t>(m_slots.pass_idx) * stream_dim + d] +
                gm_rem.value()[static_cast<std::size_t>(m_slots.rem_idx) * stream_dim + d];
            packed[d] = std::tanh(gs);
            packed[stream_dim + d] = gm;
        }
        st = upload_looped_f32_tensor(arena, stream, packed, {2u * stream_dim}, out.entry_gates[e],
                                      out.allocated_bytes);
        if (!st.ok()) return st;
    }

    const std::uint32_t core_count = meta.core_end - meta.core_start;
    const auto lora_scale = [&](std::uint32_t rank) {
        return rank > 0u && meta.lora_alpha > 0.0f ? meta.lora_alpha / static_cast<float>(rank) : 1.0f;
    };
    const float core_scale = lora_scale(meta.lora_rank);
    const float coda_scale = lora_scale(meta.coda_lora_rank);
    const float router_scale = lora_scale(meta.router_lora_rank);
    const float coda_router_scale = lora_scale(meta.coda_router_lora_rank);

    out.core_steps.resize(core_count);
    for (std::uint32_t i = 0; i < core_count; ++i) {
        Qwen4ExpLoopedCoreStepWeights& step = out.core_steps[i];
        const std::string cprefix = "core_steps." + std::to_string(i);
        const std::string mprefix = cprefix + ".mixer";
        st = load_f32_matrix(
            reader, mprefix + ".mix_a", meta.mixer_rank, stream_dim, arena, stream,
            step.mix_a, out.allocated_bytes);
        if (!st.ok()) return st;
        st = load_f32_matrix(
            reader, mprefix + ".mix_b", stream_dim, meta.mixer_rank, arena, stream,
            step.mix_b, out.allocated_bytes);
        if (!st.ok()) return st;
        auto mnorm = read_looped_f32_vector(reader, mprefix + ".norm.weight", shape, {stream_dim});
        if (!mnorm.ok()) return mnorm.status();
        st = upload_looped_f32_tensor(arena, stream, mnorm.value(), {stream_dim}, step.mix_norm,
                                      out.allocated_bytes);
        if (!st.ok()) return st;

        auto gamma = read_looped_f32_vector(reader, mprefix + ".gamma", shape, {stream_dim});
        if (!gamma.ok()) return gamma.status();
        auto gamma_p = read_looped_f32_vector(reader, mprefix + ".gamma_pass", shape, {0u, stream_dim}, min_slots);
        if (!gamma_p.ok()) return gamma_p.status();
        const std::uint32_t gp_slots = static_cast<std::uint32_t>(shape[0]);
        auto gamma_r = read_looped_f32_vector(reader, mprefix + ".gamma_rem", shape, {0u, stream_dim}, min_slots);
        if (!gamma_r.ok()) return gamma_r.status();
        const std::uint32_t gr_slots = static_cast<std::uint32_t>(shape[0]);

        auto dk = read_looped_f32_vector(reader, mprefix + ".delta_kappa", shape, {stream_dim});
        if (!dk.ok()) return dk.status();
        auto dk_p = read_looped_f32_vector(reader, mprefix + ".dkappa_pass", shape, {0u, stream_dim}, min_slots);
        if (!dk_p.ok()) return dk_p.status();
        const std::uint32_t dp_slots = static_cast<std::uint32_t>(shape[0]);
        auto dk_r = read_looped_f32_vector(reader, mprefix + ".dkappa_rem", shape, {0u, stream_dim}, min_slots);
        if (!dk_r.ok()) return dk_r.status();
        const std::uint32_t dr_slots = static_cast<std::uint32_t>(shape[0]);

        step.mix_gates.resize(extra_passes);
        for (std::uint32_t e = 0; e < extra_passes; ++e) {
            const auto g_slots = shelf::runtime::resolve_loop_pass_slots(
                e, loop_depth, gp_slots, gr_slots, meta.t_max);
            const auto d_slots = shelf::runtime::resolve_loop_pass_slots(
                e, loop_depth, dp_slots, dr_slots, meta.t_max);
            std::vector<float> packed(2u * stream_dim);
            for (std::uint32_t d = 0; d < stream_dim; ++d) {
                packed[d] = gamma.value()[d] +
                    gamma_p.value()[static_cast<std::size_t>(g_slots.pass_idx) * stream_dim + d] +
                    gamma_r.value()[static_cast<std::size_t>(g_slots.rem_idx) * stream_dim + d];
                packed[stream_dim + d] = dk.value()[d] +
                    dk_p.value()[static_cast<std::size_t>(d_slots.pass_idx) * stream_dim + d] +
                    dk_r.value()[static_cast<std::size_t>(d_slots.rem_idx) * stream_dim + d];
            }
            st = upload_looped_f32_tensor(arena, stream, packed, {2u * stream_dim}, step.mix_gates[e],
                                          out.allocated_bytes);
            if (!st.ok()) return st;
        }

        const bool is_gdn = shelf::qwen_hybrid::layer_is_gdn(model_config, meta.core_start + i);
        step.lora.is_gdn = is_gdn;
        const std::string lprefix = cprefix + ".layer.";
        if (is_gdn) {
            st = load_looped_lora_pair(reader, lprefix + "linear_attn.in_proj_qkv", meta.lora_rank,
                                       H, gdn_qkv_out, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.gdn_qkv, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, lprefix + "linear_attn.in_proj_z", meta.lora_rank,
                                       H, gdn_v_total, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.gdn_z, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, lprefix + "linear_attn.in_proj_b", meta.lora_rank,
                                       H, vh, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.gdn_b, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, lprefix + "linear_attn.in_proj_a", meta.lora_rank,
                                       H, vh, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.gdn_a, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, lprefix + "linear_attn.out_proj", meta.lora_rank,
                                       gdn_v_total, H, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.gdn_out, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
        } else {
            st = load_looped_lora_pair(reader, lprefix + "self_attn.q_proj", meta.lora_rank,
                                       H, attn_q_out, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.attn_q, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, lprefix + "self_attn.k_proj", meta.lora_rank,
                                       H, attn_kv_out, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.attn_k, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, lprefix + "self_attn.v_proj", meta.lora_rank,
                                       H, attn_kv_out, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.attn_v, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, lprefix + "self_attn.o_proj", meta.lora_rank,
                                       attn_o_in, H, core_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.attn_o, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
        }
        st = load_looped_lora_pair(reader, lprefix + "mlp.shared_expert.gate_proj", meta.lora_rank,
                                   H, shared_inter, core_scale, loop_depth, meta.t_max, true,
                                   arena, stream, step.lora.shared_gate, out.allocated_bytes, min_slots, true);
        if (!st.ok()) return st;
        st = load_looped_lora_pair(reader, lprefix + "mlp.shared_expert.up_proj", meta.lora_rank,
                                   H, shared_inter, core_scale, loop_depth, meta.t_max, true,
                                   arena, stream, step.lora.shared_up, out.allocated_bytes, min_slots, true);
        if (!st.ok()) return st;
        st = load_looped_lora_pair(reader, lprefix + "mlp.shared_expert.down_proj", meta.lora_rank,
                                   shared_inter, H, core_scale, loop_depth, meta.t_max, true,
                                   arena, stream, step.lora.shared_down, out.allocated_bytes, min_slots, true);
        if (!st.ok()) return st;
        if (meta.router_lora_rank > 0u) {
            st = load_router_lora(reader, lprefix + "mlp.gate", meta.router_lora_rank,
                                       H, num_experts, router_scale, loop_depth, meta.t_max, true,
                                       arena, stream, step.lora.moe_router, out.allocated_bytes, min_slots);
            if (!st.ok()) return st;
        }
    }

    out.coda_layers.resize(meta.coda_lora_layers);
    for (std::uint32_t j = 0; j < meta.coda_lora_layers; ++j) {
        Qwen4ExpLoopedLayerLoraWeights& cl = out.coda_layers[j];
        const bool is_gdn = shelf::qwen_hybrid::layer_is_gdn(model_config, meta.core_end + j);
        cl.is_gdn = is_gdn;
        const std::string cprefix = "coda." + std::to_string(j) + ".";
        if (meta.coda_lora_rank > 0u) {
            if (is_gdn) {
                st = load_looped_lora_pair(reader, cprefix + "linear_attn.in_proj_qkv", meta.coda_lora_rank,
                                           H, gdn_qkv_out, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.gdn_qkv, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
                st = load_looped_lora_pair(reader, cprefix + "linear_attn.in_proj_z", meta.coda_lora_rank,
                                           H, gdn_v_total, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.gdn_z, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
                st = load_looped_lora_pair(reader, cprefix + "linear_attn.in_proj_b", meta.coda_lora_rank,
                                           H, vh, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.gdn_b, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
                st = load_looped_lora_pair(reader, cprefix + "linear_attn.in_proj_a", meta.coda_lora_rank,
                                           H, vh, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.gdn_a, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
                st = load_looped_lora_pair(reader, cprefix + "linear_attn.out_proj", meta.coda_lora_rank,
                                           gdn_v_total, H, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.gdn_out, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
            } else {
                st = load_looped_lora_pair(reader, cprefix + "self_attn.q_proj", meta.coda_lora_rank,
                                           H, attn_q_out, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.attn_q, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
                st = load_looped_lora_pair(reader, cprefix + "self_attn.k_proj", meta.coda_lora_rank,
                                           H, attn_kv_out, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.attn_k, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
                st = load_looped_lora_pair(reader, cprefix + "self_attn.v_proj", meta.coda_lora_rank,
                                           H, attn_kv_out, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.attn_v, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
                st = load_looped_lora_pair(reader, cprefix + "self_attn.o_proj", meta.coda_lora_rank,
                                           attn_o_in, H, coda_scale, loop_depth, meta.t_max, false,
                                           arena, stream, cl.attn_o, out.allocated_bytes, min_slots, true);
                if (!st.ok()) return st;
            }
            st = load_looped_lora_pair(reader, cprefix + "mlp.shared_expert.gate_proj", meta.coda_lora_rank,
                                       H, shared_inter, coda_scale, loop_depth, meta.t_max, false,
                                       arena, stream, cl.shared_gate, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, cprefix + "mlp.shared_expert.up_proj", meta.coda_lora_rank,
                                       H, shared_inter, coda_scale, loop_depth, meta.t_max, false,
                                       arena, stream, cl.shared_up, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
            st = load_looped_lora_pair(reader, cprefix + "mlp.shared_expert.down_proj", meta.coda_lora_rank,
                                       shared_inter, H, coda_scale, loop_depth, meta.t_max, false,
                                       arena, stream, cl.shared_down, out.allocated_bytes, min_slots, true);
            if (!st.ok()) return st;
        }
        if (meta.coda_router_lora_rank > 0u) {
            st = load_router_lora(reader, cprefix + "mlp.gate", meta.coda_router_lora_rank,
                                       H, num_experts, coda_router_scale, loop_depth, meta.t_max, false,
                                       arena, stream, cl.moe_router, out.allocated_bytes, min_slots);
            if (!st.ok()) return st;
        }
    }

    const hipError_t sync_err = hipStreamSynchronize(stream);
    if (sync_err != hipSuccess) {
        return Status::hip_error("qwen4exp looped adapter upload sync", hipGetErrorString(sync_err),
                                 __FILE__, __LINE__);
    }
    return out;
}

}  // namespace shelf::qwen4::exp
