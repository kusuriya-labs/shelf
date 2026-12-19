#include <shelf/models/mistral5/config.h>
#include <shelf/io/safetensors_reader.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace shelf::mistral5 {
namespace {

using Json = nlohmann::json;

std::uint32_t read_u32(const Json& obj, const char* key, std::optional<std::uint32_t> fallback = {}) {
    if (fallback && !obj.contains(key)) return *fallback;
    const auto& value = obj.at(key);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() > UINT32_MAX) {
        throw std::invalid_argument(std::string("mistral5: invalid unsigned field ") + key);
    }
    return value.get<std::uint32_t>();
}

Result<std::string> read_text_file(const std::filesystem::path& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        return Status::invalid_argument(
            ("mistral5: cannot open " + path.string()).c_str(), __FILE__, __LINE__);
    }
    return std::string((std::istreambuf_iterator<char>(f)), {});
}

Result<std::vector<DsaSharingMode>> parse_dsa_sharing(
    const Json& dsa_json,
    std::uint32_t n_layers) {
    std::vector<DsaSharingMode> out;
    if (!dsa_json.contains("sharing") || dsa_json.at("sharing").is_null()) {
        return out;
    }
    if (!dsa_json.at("sharing").is_string()) {
        return Status::invalid_argument("mistral5: dsa.sharing must be a string", __FILE__, __LINE__);
    }
    const std::string s = dsa_json.at("sharing").get<std::string>();
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item == "off") {
            out.push_back(DsaSharingMode::Off);
        } else if (item == "full") {
            out.push_back(DsaSharingMode::Full);
        } else if (item == "shared") {
            out.push_back(DsaSharingMode::Shared);
        } else {
            return Status::invalid_argument(
                ("mistral5: unsupported dsa.sharing entry: " + item).c_str(), __FILE__, __LINE__);
        }
    }
    if (n_layers > 0u && out.size() != n_layers) {
        return Status::invalid_argument(
            "mistral5: dsa.sharing length does not match n_layers", __FILE__, __LINE__);
    }
    return out;
}

Result<DsaConfig> parse_dsa(const Json& dsa_json, std::uint32_t n_layers) {
    DsaConfig dsa{};
    dsa.enabled = dsa_json.value("enabled", true);
    dsa.topk = read_u32(dsa_json, "topk", 2048u);
    dsa.n_heads = read_u32(dsa_json, "n_heads", 4u);
    dsa.head_dim = read_u32(dsa_json, "head_dim", 128u);
    dsa.rope_head_dim = read_u32(dsa_json, "rope_head_dim", 0u);
    dsa.match_nope = dsa_json.value("match_nope", true);
    dsa.ssmax_scaling = dsa_json.value("ssmax_scaling", false);
    dsa.norm_eps = dsa_json.value("norm_eps", 1e-6f);
    dsa.fp8_indexer = dsa_json.value("fp8_indexer", true);
    dsa.fp8_kv_cache = dsa_json.value("fp8_kv_cache", true);
    if (dsa.topk == 0u || dsa.topk > 2048u || dsa.n_heads == 0u || dsa.n_heads > 1024u ||
        dsa.head_dim == 0u || dsa.head_dim > 1024u || !std::isfinite(dsa.norm_eps) || dsa.norm_eps <= 0.0f) {
        return Status::invalid_argument("mistral5: invalid dsa dimensions", __FILE__, __LINE__);
    }
    auto sharing = parse_dsa_sharing(dsa_json, n_layers);
    if (!sharing.ok()) return sharing.status();
    dsa.sharing = sharing.release();
    return dsa;
}

bool is_mistral5_params_json(const Json& j) {
    if (!j.is_object()) return false;
    if (!j.contains("hybrid_layer_pattern") || !j.at("hybrid_layer_pattern").is_string()) {
        return false;
    }
    const bool has_gdp = j.contains("gdp") && j.at("gdp").is_object();
    const bool has_wide = j.contains("residual") && j.at("residual").is_object() &&
                          j.at("residual").contains("wide_residual") &&
                          j.at("residual").at("wide_residual").is_object();
    return has_gdp && has_wide;
}

bool is_mistral5_config_json(const Json& j) {
    if (!j.is_object()) return false;
    if (is_mistral5_params_json(j)) return true;
    if (j.contains("mistral5_params") && is_mistral5_params_json(j.at("mistral5_params"))) {
        return true;
    }
    if (j.contains("model_type") && j.at("model_type").is_string() &&
        j.at("model_type").get<std::string>() == "mistral5") {
        return true;
    }
    if (j.contains("architectures") && j.at("architectures").is_array()) {
        for (const auto& a : j.at("architectures")) {
            if (a.is_string() && a.get<std::string>() == "Mistral5ForCausalLM") {
                return true;
            }
        }
    }
    return false;
}

bool is_exl3_quant_method(const Json& qobj) {
    if (!qobj.is_object()) return false;
    if (!qobj.contains("quant_method") || !qobj.at("quant_method").is_string()) return false;
    const std::string m = qobj.at("quant_method").get<std::string>();
    return m == "exl3" || m == "exl3_int8";
}

bool ends_with(std::string_view s, std::string_view suffix) noexcept {
    return s.size() >= suffix.size() && s.substr(s.size() - suffix.size()) == suffix;
}

bool starts_with(std::string_view s, std::string_view prefix) noexcept {
    return s.size() >= prefix.size() && s.substr(0u, prefix.size()) == prefix;
}

void parse_exl3_storage_json(const Json& qcfg, Mistral5Config& cfg) {
    if (!qcfg.is_object()) return;
    if (is_exl3_quant_method(qcfg)) {
        cfg.exl3.detected = true;
        cfg.routed_expert_format = RoutedExpertFormat::Exl3Int8;
    }
    if (!qcfg.contains("tensor_storage") || !qcfg.at("tensor_storage").is_object()) {
        if (cfg.exl3.detected) {
            if (qcfg.contains("bits") && qcfg.at("bits").is_number()) {
                const float b = qcfg.at("bits").get<float>();
                if (b > 0.0f && b <= 8.0f) {
                    if (cfg.exl3.routed_w1_bpw <= 0.0f) cfg.exl3.routed_w1_bpw = b;
                    if (cfg.exl3.routed_w2_bpw <= 0.0f) cfg.exl3.routed_w2_bpw = b;
                }
            }
            if (qcfg.contains("head_bits") && qcfg.at("head_bits").is_number()) {
                const float hb = qcfg.at("head_bits").get<float>();
                if (hb > 0.0f && hb <= 8.0f) {
                    cfg.exl3.lm_head_format = MatrixStorageFormat::Exl3Int8;
                    cfg.exl3.lm_head_exl3_bpw = hb;
                }
            }
        }
        return;
    }

    const auto& storage = qcfg.at("tensor_storage");
    double w1_sum = 0.0;
    std::uint64_t w1_cnt = 0u;
    double w2_sum = 0.0;
    std::uint64_t w2_cnt = 0u;
    double trunk_sum = 0.0;
    std::uint64_t trunk_cnt = 0u;

    for (const auto& [key, entry] : storage.items()) {
        if (!entry.is_object()) continue;
        const std::string qfmt = entry.value("quant_format", std::string());
        const bool is_exl3_entry = (qfmt == "exl3");
        const float bpw = entry.value("bits_per_weight", 0.0f);

        if (is_exl3_entry) {
            cfg.exl3.detected = true;
        }

        if (key == "tok_embeddings") {
            if (entry.contains("stored_tensors") && entry.at("stored_tensors").is_object() &&
                entry.at("stored_tensors").contains("tok_embeddings.int8_w32")) {
                cfg.exl3.embed_format = MatrixStorageFormat::Int8W32;
            } else {
                cfg.exl3.embed_format = MatrixStorageFormat::Bf16;
            }
            continue;
        }
        if (key == "output") {
            if (entry.contains("stored_tensors") && entry.at("stored_tensors").is_object() &&
                entry.at("stored_tensors").contains("output.int8_w32")) {
                cfg.exl3.lm_head_format = MatrixStorageFormat::Int8W32;
            } else if (is_exl3_entry && bpw > 0.0f) {
                cfg.exl3.lm_head_format = MatrixStorageFormat::Exl3Int8;
                cfg.exl3.lm_head_exl3_bpw = bpw;
            } else {
                cfg.exl3.lm_head_format = MatrixStorageFormat::Bf16;
            }
            continue;
        }
        if (!starts_with(key, "layers.")) continue;

        if (key.find(".experts.") != std::string::npos) {
            if (is_exl3_entry && bpw > 0.0f) {
                cfg.routed_expert_format = RoutedExpertFormat::Exl3Int8;
                if (ends_with(key, ".w1")) {
                    w1_sum += static_cast<double>(bpw);
                    ++w1_cnt;
                } else if (ends_with(key, ".w2")) {
                    w2_sum += static_cast<double>(bpw);
                    ++w2_cnt;
                }
            }
            continue;
        }
        if (ends_with(key, ".routed_expert_down_proj") || ends_with(key, ".routed_expert_up_proj")) {
            if (is_exl3_entry) cfg.exl3.latent_bf16 = false;
            continue;
        }
        if (ends_with(key, ".attention.indexer.wq_b")) {
            if (is_exl3_entry) cfg.exl3.dsa_wq_b_bf16 = false;
            continue;
        }
        if (is_exl3_entry && bpw > 0.0f) {
            if (ends_with(key, ".attention.wq") || ends_with(key, ".attention.wk") ||
                ends_with(key, ".attention.wv") || ends_with(key, ".attention.wo") ||
                ends_with(key, ".attention.wo_gate") || ends_with(key, ".ffn.ffn.w1") ||
                ends_with(key, ".ffn.ffn.w2") || ends_with(key, ".shared_experts.w1") ||
                ends_with(key, ".shared_experts.w2")) {
                trunk_sum += static_cast<double>(bpw);
                ++trunk_cnt;
            }
        }
    }

    if (w1_cnt > 0u) cfg.exl3.routed_w1_bpw = static_cast<float>(w1_sum / static_cast<double>(w1_cnt));
    if (w2_cnt > 0u) cfg.exl3.routed_w2_bpw = static_cast<float>(w2_sum / static_cast<double>(w2_cnt));
    if (trunk_cnt > 0u) cfg.exl3.trunk_bpw = static_cast<float>(trunk_sum / static_cast<double>(trunk_cnt));
}

void peek_safetensors_for_format(const std::filesystem::path& root, Mistral5Config& cfg) {
    // Lightweight header-only peek for checkpoints without quantization_config.json.
    auto inspect_reader = [&](const io::SafetensorsReader& reader) {
        auto names_res = reader.list_tensors();
        if (!names_res.ok()) return;
        for (const auto& name : names_res.value()) {
            if (name == "tok_embeddings.int8_w32") {
                cfg.exl3.embed_format = MatrixStorageFormat::Int8W32;
            } else if (name == "output.int8_w32") {
                cfg.exl3.lm_head_format = MatrixStorageFormat::Int8W32;
            } else if (name == "output.trellis") {
                cfg.exl3.detected = true;
                cfg.exl3.lm_head_format = MatrixStorageFormat::Exl3Int8;
                auto sp = reader.tensor_spec(name);
                if (sp.ok() && sp.value().shape.size() == 3u) {
                    cfg.exl3.lm_head_exl3_bpw = static_cast<float>(sp.value().shape[2]) / 16.0f;
                }
            } else if (ends_with(name, ".trellis") && starts_with(name, "layers.")) {
                cfg.exl3.detected = true;
                auto sp = reader.tensor_spec(name);
                const float bpw = (sp.ok() && sp.value().shape.size() == 3u)
                    ? static_cast<float>(sp.value().shape[2]) / 16.0f
                    : 0.0f;
                if (name.find(".experts.") != std::string::npos) {
                    cfg.routed_expert_format = RoutedExpertFormat::Exl3Int8;
                    if (ends_with(name, ".w1.trellis") && cfg.exl3.routed_w1_bpw <= 0.0f && bpw > 0.0f) {
                        cfg.exl3.routed_w1_bpw = bpw;
                    } else if (ends_with(name, ".w2.trellis") && cfg.exl3.routed_w2_bpw <= 0.0f && bpw > 0.0f) {
                        cfg.exl3.routed_w2_bpw = bpw;
                    }
                } else if (ends_with(name, ".routed_expert_down_proj.trellis") ||
                           ends_with(name, ".routed_expert_up_proj.trellis")) {
                    cfg.exl3.latent_bf16 = false;
                } else if (ends_with(name, ".attention.indexer.wq_b.trellis")) {
                    cfg.exl3.dsa_wq_b_bf16 = false;
                } else if (cfg.exl3.trunk_bpw <= 0.0f && bpw > 0.0f) {
                    cfg.exl3.trunk_bpw = bpw;
                }
            }
        }
    };

    for (const char* idx_name : {"model.safetensors.index.json", "consolidated.safetensors.index.json"}) {
        const std::filesystem::path idx_path = root / idx_name;
        if (!std::filesystem::exists(idx_path)) continue;
        std::ifstream f(idx_path);
        if (!f.is_open()) continue;
        try {
            const Json j = Json::parse(f);
            if (!j.is_object() || !j.contains("weight_map") || !j.at("weight_map").is_object()) continue;
            const auto& wm = j.at("weight_map");
            std::string sample_shard_w1, sample_shard_w2, sample_shard_trunk, sample_shard_lm;
            for (const auto& [tname, sval] : wm.items()) {
                if (!sval.is_string()) continue;
                if (tname == "tok_embeddings.int8_w32") {
                    cfg.exl3.embed_format = MatrixStorageFormat::Int8W32;
                } else if (tname == "output.int8_w32") {
                    cfg.exl3.lm_head_format = MatrixStorageFormat::Int8W32;
                } else if (tname == "output.trellis") {
                    cfg.exl3.detected = true;
                    cfg.exl3.lm_head_format = MatrixStorageFormat::Exl3Int8;
                    if (sample_shard_lm.empty()) sample_shard_lm = sval.get<std::string>();
                } else if (ends_with(tname, ".trellis") && starts_with(tname, "layers.")) {
                    cfg.exl3.detected = true;
                    if (tname.find(".experts.") != std::string::npos) {
                        cfg.routed_expert_format = RoutedExpertFormat::Exl3Int8;
                        if (ends_with(tname, ".w1.trellis") && sample_shard_w1.empty()) {
                            sample_shard_w1 = sval.get<std::string>();
                        } else if (ends_with(tname, ".w2.trellis") && sample_shard_w2.empty()) {
                            sample_shard_w2 = sval.get<std::string>();
                        }
                    } else if (ends_with(tname, ".routed_expert_down_proj.trellis") ||
                               ends_with(tname, ".routed_expert_up_proj.trellis")) {
                        cfg.exl3.latent_bf16 = false;
                    } else if (ends_with(tname, ".attention.indexer.wq_b.trellis")) {
                        cfg.exl3.dsa_wq_b_bf16 = false;
                    } else if (sample_shard_trunk.empty()) {
                        sample_shard_trunk = sval.get<std::string>();
                    }
                }
            }
            if (cfg.exl3.detected) {
                std::vector<std::string> shards_to_peek;
                for (const auto& s : {sample_shard_w1, sample_shard_w2, sample_shard_trunk, sample_shard_lm}) {
                    if (!s.empty() && std::find(shards_to_peek.begin(), shards_to_peek.end(), s) == shards_to_peek.end()) {
                        shards_to_peek.push_back(s);
                    }
                }
                for (const auto& rel : shards_to_peek) {
                    auto r = io::SafetensorsReader::open((root / rel).string());
                    if (r.ok()) inspect_reader(r.value());
                }
            }
        } catch (const std::exception&) {
        }
        return;
    }

    for (const char* single : {"model.safetensors", "consolidated.safetensors"}) {
        const std::filesystem::path p = root / single;
        if (!std::filesystem::exists(p)) continue;
        auto r = io::SafetensorsReader::open(p.string());
        if (r.ok()) inspect_reader(r.value());
        return;
    }
}

}

Result<bool> probe_config(const std::string& model_dir) {
    const std::filesystem::path root(model_dir);
    for (const char* fname : {"params.json", "config.json"}) {
        const std::filesystem::path path = root / fname;
        if (!std::filesystem::exists(path)) continue;
        auto text = read_text_file(path);
        if (!text.ok()) return text.status();
        try {
            const Json j = Json::parse(text.value());
            if (is_mistral5_config_json(j)) {
                return true;
            }
        } catch (const std::exception&) {
        }
    }
    return false;
}

Result<std::vector<BlockSpec>> parse_hybrid_layer_pattern(
    const std::string& pattern,
    bool shortcut_moe_pos1,
    const DsaConfig& dsa) {
    if (pattern.empty()) {
        return Status::invalid_argument("mistral5: empty hybrid_layer_pattern", __FILE__, __LINE__);
    }
    if (!dsa.sharing.empty() && dsa.sharing.size() != pattern.size()) {
        return Status::invalid_argument(
            "mistral5: dsa.sharing size mismatch with hybrid_layer_pattern", __FILE__, __LINE__);
    }
    std::vector<BlockSpec> blocks;
    std::int32_t next_gdp = 0;
    std::int32_t next_attn = 0;
    for (std::uint32_t i = 0u; i < static_cast<std::uint32_t>(pattern.size()); ++i) {
        const char ch = pattern[i];
        if (ch == 'M') {
            BlockSpec b{};
            b.block_index = static_cast<std::uint32_t>(blocks.size());
            b.layer_index = i;
            b.mixer = MixerKind::Gdp;
            b.ffn = FfnKind::None;
            b.gdp_state_index = next_gdp++;
            blocks.push_back(b);
        } else if (ch == '*') {
            BlockSpec b{};
            b.block_index = static_cast<std::uint32_t>(blocks.size());
            b.layer_index = i;
            b.mixer = MixerKind::SparseMqa;
            b.ffn = FfnKind::None;
            b.attn_state_index = next_attn++;
            if (dsa.enabled) {
                if (dsa.sharing.empty()) {
                    b.has_dsa_indexer = true;
                } else if (dsa.sharing[i] == DsaSharingMode::Full) {
                    b.has_dsa_indexer = true;
                } else if (dsa.sharing[i] == DsaSharingMode::Shared) {
                    return Status::unsupported(
                        "mistral5: shared cross-layer DSA indexer is not supported",
                        __FILE__, __LINE__);
                }
            }
            blocks.push_back(b);
        } else if (ch == '-') {
            BlockSpec b{};
            b.block_index = static_cast<std::uint32_t>(blocks.size());
            b.layer_index = i;
            b.mixer = MixerKind::None;
            b.ffn = FfnKind::Dense;
            blocks.push_back(b);
        } else if (ch == 'E') {
            if (shortcut_moe_pos1) {
                if (blocks.empty() || blocks.back().mixer == MixerKind::None ||
                    blocks.back().ffn != FfnKind::None) {
                    return Status::invalid_argument(
                        "mistral5: shortcut MoE sublayer E must follow a mixer without FFN",
                        __FILE__, __LINE__);
                }
                blocks.back().ffn = FfnKind::LatentShortcutMoE;
                blocks.back().moe_sublayer_index = i;
            } else {
                BlockSpec b{};
                b.block_index = static_cast<std::uint32_t>(blocks.size());
                b.layer_index = i;
                b.mixer = MixerKind::None;
                b.ffn = FfnKind::LatentMoE;
                b.moe_sublayer_index = i;
                blocks.push_back(b);
            }
        } else {
            return Status::invalid_argument(
                (std::string("mistral5: unknown hybrid_layer_pattern token: ") + ch).c_str(),
                __FILE__, __LINE__);
        }
    }
    return blocks;
}

Result<Mistral5Config> parse_config_json(const std::string& json_text) try {
    Json root_j;
    try {
        root_j = Json::parse(json_text);
    } catch (const std::exception& e) {
        return Status::invalid_argument(
            (std::string("mistral5: params.json parse failed: ") + e.what()).c_str(),
            __FILE__, __LINE__);
    }
    const Json& j = (root_j.is_object() && root_j.contains("mistral5_params") &&
                     root_j.at("mistral5_params").is_object())
        ? root_j.at("mistral5_params")
        : root_j;
    if (!is_mistral5_params_json(j)) {
        return Status::unsupported("mistral5: params.json is not a Mistral 5 checkpoint",
                                   __FILE__, __LINE__);
    }

    Mistral5Config cfg{};
    cfg.dim = read_u32(j, "dim");
    if (j.contains("vision_encoder") && j.at("vision_encoder").is_object()) {
        const auto& vision = j.at("vision_encoder");
        if (vision.contains("num_hidden_layers") && vision.at("num_hidden_layers").is_number_unsigned() &&
            vision.at("num_hidden_layers") <= 1024u && vision.contains("image_token_id") &&
            vision.at("image_token_id") == 10 && vision.contains("image_break_token_id") &&
            vision.at("image_break_token_id") == 12 && vision.contains("image_end_token_id") &&
            vision.at("image_end_token_id") == 13) {
            cfg.vision_layers = vision.at("num_hidden_layers").get<std::uint32_t>();
        }
    }
    cfg.n_layers = read_u32(j, "n_layers");
    cfg.head_dim = read_u32(j, "head_dim");
    cfg.hidden_dim = read_u32(j, "hidden_dim");
    cfg.n_heads = read_u32(j, "n_heads");
    cfg.n_kv_heads = read_u32(j, "n_kv_heads");
    cfg.norm_eps = j.value("norm_eps", 1e-5f);
    cfg.vocab_size = read_u32(j, "vocab_size");
    cfg.tied_embeddings = j.value("tied_embeddings", false);
    cfg.max_position_embeddings = read_u32(j, "max_position_embeddings", 1048576u);
    if (j.contains("nope") && j.at("nope").is_string()) {
        cfg.nope = (j.at("nope").get<std::string>() == "nope");
    }
    cfg.hybrid_layer_pattern = j.at("hybrid_layer_pattern").get<std::string>();
    cfg.layer_naming_convention = j.value("layer_naming_convention", std::string("megatron"));
    cfg.ffn_type = j.value("ffn_type", std::string("squared_relu"));
    cfg.squared_relu_tanh_clamp_scale = j.value("squared_relu_tanh_clamp_scale", 16.0f);
    cfg.unemb_logits_in_fp32 = j.value("unemb_logits_in_fp32", true);

    if (cfg.dim == 0u || cfg.n_layers == 0u || cfg.vocab_size == 0u || cfg.head_dim == 0u ||
        cfg.n_heads == 0u || cfg.n_kv_heads == 0u || cfg.hidden_dim == 0u) {
        return Status::invalid_argument("mistral5: zero model dimension", __FILE__, __LINE__);
    }
    if (cfg.dim > 65536u || cfg.hidden_dim > 1048576u || cfg.n_heads > 1024u ||
        cfg.head_dim > 256u || cfg.n_kv_heads != 1u || cfg.vocab_size > 16777216u ||
        cfg.n_layers > 4096u || !std::isfinite(cfg.norm_eps) || cfg.norm_eps <= 0.0f ||
        !std::isfinite(cfg.squared_relu_tanh_clamp_scale)) {
        return Status::unsupported("mistral5: unsupported model dimensions or normalization", __FILE__, __LINE__);
    }
    if (cfg.hybrid_layer_pattern.size() != cfg.n_layers) {
        return Status::invalid_argument(
            "mistral5: hybrid_layer_pattern length does not match n_layers",
            __FILE__, __LINE__);
    }
    if (cfg.layer_naming_convention != "megatron") {
        return Status::unsupported(
            "mistral5: only layer_naming_convention=megatron is supported",
            __FILE__, __LINE__);
    }
    if (cfg.ffn_type != "squared_relu" || cfg.squared_relu_tanh_clamp_scale <= 0.0f) {
        return Status::unsupported("mistral5: unsupported ffn_type", __FILE__, __LINE__);
    }
    if (!cfg.nope) {
        return Status::unsupported("mistral5: only NoPE attention is supported", __FILE__, __LINE__);
    }

    if (j.contains("dsa") && j.at("dsa").is_object()) {
        auto dsa = parse_dsa(j.at("dsa"), cfg.n_layers);
        if (!dsa.ok()) return dsa.status();
        cfg.dsa = dsa.release();
    }

    if (j.contains("moe") && j.at("moe").is_object()) {
        const auto& m = j.at("moe");
        cfg.moe.enabled = true;
        cfg.moe.num_experts = read_u32(m, "num_experts");
        cfg.moe.num_experts_per_tok = read_u32(m, "num_experts_per_tok");
        cfg.moe.routed_scale = m.value("routed_scale", 1.0f);
        cfg.moe.expert_hidden_dim = read_u32(m, "expert_hidden_dim");
        cfg.moe.num_shared_experts = read_u32(m, "num_shared_experts", 1u);
        cfg.moe.expert_latent_dim = read_u32(m, "expert_latent_dim", cfg.dim);
        cfg.moe.expert_latent_rms_norm = m.value("expert_latent_rms_norm", true);
        cfg.moe.shortcut_moe_pos1 = m.value("shortcut_moe_pos1", false);
        cfg.moe.experts_fake_quant = m.value("experts_fake_quant", std::string());
        cfg.moe.renorm_strategy = m.value("renorm_strategy", std::string("NORMALIZED_SIGMOID"));
        cfg.moe.use_load_balancing_bias = m.value("use_load_balancing_bias", true);
        const std::string bias_space = m.value("router_bias_space", std::string("score"));
        if (bias_space == "score") {
            cfg.moe.router_bias_space = RouterBiasSpace::Score;
        } else if (bias_space == "logit") {
            cfg.moe.router_bias_space = RouterBiasSpace::Logit;
        } else {
            return Status::invalid_argument("mistral5: unknown router_bias_space", __FILE__, __LINE__);
        }
        if (cfg.moe.num_experts == 0u || cfg.moe.num_experts_per_tok == 0u ||
            cfg.moe.num_experts > 1024u || cfg.moe.num_experts_per_tok > 256u ||
            cfg.moe.num_experts_per_tok > cfg.moe.num_experts ||
            cfg.moe.expert_hidden_dim > 65536u || cfg.moe.expert_latent_dim > 65536u ||
            cfg.moe.num_shared_experts > 1024u || !std::isfinite(cfg.moe.routed_scale) ||
            cfg.moe.expert_hidden_dim == 0u || cfg.moe.expert_latent_dim == 0u) {
            return Status::invalid_argument("mistral5: invalid moe dimensions", __FILE__, __LINE__);
        }
        if (cfg.moe.renorm_strategy != "NORMALIZED_SIGMOID") {
            return Status::unsupported(
                "mistral5: only NORMALIZED_SIGMOID renorm_strategy is supported",
                __FILE__, __LINE__);
        }
    }

    if (j.contains("gdp") && j.at("gdp").is_object()) {
        const auto& g = j.at("gdp");
        cfg.gdp.enabled = true;
        cfg.gdp.n_qk_heads = read_u32(g, "n_qk_heads");
        cfg.gdp.n_v_heads = read_u32(g, "n_v_heads");
        cfg.gdp.qk_head_dim = read_u32(g, "qk_head_dim");
        cfg.gdp.v_head_dim = read_u32(g, "v_head_dim");
        cfg.gdp.conv_kernel_size = read_u32(g, "conv_kernel_size", 4u);
        cfg.gdp.output_gate = g.value("output_gate", std::string("mamba2"));
        cfg.gdp.num_householder = read_u32(g, "num_householder", 1u);
        if (g.contains("decay") && g.at("decay").is_object()) {
            const auto& dec = g.at("decay");
            cfg.gdp.decay_activation = dec.value("activation", std::string("softplus"));
            if (dec.contains("lower_bound") && !dec.at("lower_bound").is_null()) {
                cfg.gdp.decay_lower_bound = dec.at("lower_bound").get<float>();
                if (!std::isfinite(*cfg.gdp.decay_lower_bound) || *cfg.gdp.decay_lower_bound > 0.0f) {
                    return Status::invalid_argument("mistral5: invalid log decay lower bound", __FILE__, __LINE__);
                }
            }
        } else {
            cfg.gdp.decay_activation = "softplus";
        }
        if (cfg.gdp.n_qk_heads == 0u || cfg.gdp.n_v_heads == 0u ||
            cfg.gdp.n_qk_heads != cfg.gdp.n_v_heads || cfg.gdp.n_v_heads > 1024u ||
            cfg.gdp.qk_head_dim > 1024u || cfg.gdp.v_head_dim > 1024u ||
            cfg.gdp.conv_kernel_size > 1024u || cfg.gdp.num_householder > 64u ||
            cfg.gdp.qk_head_dim == 0u || cfg.gdp.v_head_dim == 0u ||
            cfg.gdp.conv_kernel_size == 0u || cfg.gdp.num_householder == 0u) {
            return Status::invalid_argument("mistral5: invalid gdp config", __FILE__, __LINE__);
        }
        if (cfg.gdp.output_gate != "mamba2" || cfg.gdp.decay_activation != "softplus") {
            return Status::unsupported("mistral5: unsupported gdp gate/decay", __FILE__, __LINE__);
        }
    }

    if (j.contains("residual") && j.at("residual").is_object() &&
        j.at("residual").contains("wide_residual") &&
        j.at("residual").at("wide_residual").is_object()) {
        const auto& wr = j.at("residual").at("wide_residual");
        cfg.wide_residual.enabled = true;
        cfg.wide_residual.num_residuals = read_u32(wr, "num_residuals", 3u);
        cfg.wide_residual.wide_embedding = wr.value("wide_embedding", false);
        cfg.wide_residual.write_init_scale = wr.value("write_init_scale", 0.01f);
        if (wr.contains("retention") && wr.at("retention").is_object()) {
            const auto& ret = wr.at("retention");
            cfg.wide_residual.retention_init = ret.value("init", 0.999f);
            cfg.wide_residual.max_forget = ret.value("max_forget", 0.1f);
        }
        if (cfg.wide_residual.num_residuals == 0u || cfg.wide_residual.num_residuals > 8u) {
            return Status::invalid_argument(
                "mistral5: wide_residual.num_residuals out of range", __FILE__, __LINE__);
        }
    }

    if (j.contains("quantization") && j.at("quantization").is_object()) {
        const auto& q = j.at("quantization");
        cfg.quantization.present = true;
        cfg.quantization.qformat_weight = q.value("qformat_weight", std::string());
        cfg.quantization.qformat_act = q.value("qformat_act", std::string());
        cfg.quantization.qscheme_weight = q.value("qscheme_weight", std::string());
        cfg.quantization.qscheme_act = q.value("qscheme_act", std::string());
        cfg.quantization.use_ue8m0_for_qscales = q.value("use_ue8m0_for_qscales", false);
        cfg.quantization.block_size_out = read_u32(q, "block_size_out", 1u);
        cfg.quantization.block_size_in = read_u32(q, "block_size_in", 32u);
        cfg.quantization.quantize_attn_projections = q.value("quantize_attn_projections", false);
        cfg.quantization.quantize_indexer_q_projection =
            q.value("quantize_indexer_q_projection", false);
    }

    if (j.contains("converted") && j.at("converted").is_object()) {
        cfg.pack_mxfp4_routed_experts =
            j.at("converted").value("PackMxfp4RoutedExperts", false);
    }
    cfg.routed_expert_format = RoutedExpertFormat::Mxfp4;

    if (j.contains("mtp") && j.at("mtp").is_object()) {
        const auto& mtp = j.at("mtp");
        cfg.mtp.enabled = mtp.value("enabled", true);
        cfg.mtp.n_layers = read_u32(mtp, "n_layers", 1u);
        cfg.mtp.depth = read_u32(mtp, "depth", 3u);
        if (cfg.mtp.n_layers > 4096u) {
            return Status::invalid_argument("mistral5: too many MTP layers", __FILE__, __LINE__);
        }
        cfg.mtp.norm_strategy = mtp.value("norm_strategy", std::string("megatron"));
        cfg.mtp.is_moe = mtp.value("is_moe", false);
        cfg.mtp.shortcut_moe = mtp.value("shortcut_moe", false);
        if (mtp.contains("dsa") && mtp.at("dsa").is_object()) {
            auto mdsa = parse_dsa(mtp.at("dsa"), 0u);
            if (!mdsa.ok()) return mdsa.status();
            cfg.mtp.dsa = mdsa.release();
        }
    }

    auto blocks = parse_hybrid_layer_pattern(
        cfg.hybrid_layer_pattern, cfg.moe.shortcut_moe_pos1, cfg.dsa);
    if (!blocks.ok()) return blocks.status();
    cfg.blocks = blocks.release();

    for (const auto& b : cfg.blocks) {
        if (b.mixer == MixerKind::Gdp) ++cfg.num_gdp_layers;
        if (b.mixer == MixerKind::SparseMqa) ++cfg.num_attn_layers;
        if (b.ffn == FfnKind::Dense) ++cfg.num_dense_ffn_layers;
        if (b.ffn == FfnKind::LatentMoE || b.ffn == FfnKind::LatentShortcutMoE) {
            ++cfg.num_moe_layers;
        }
    }

    if ((cfg.num_moe_layers != 0u || cfg.mtp.is_moe) && !cfg.moe.enabled) {
        return Status::invalid_argument("mistral5: MoE layers require moe settings", __FILE__, __LINE__);
    }
    if (root_j.is_object() && root_j.contains("quantization_config") &&
        root_j.at("quantization_config").is_object()) {
        parse_exl3_storage_json(root_j.at("quantization_config"), cfg);
    }
    return cfg;
} catch (const std::invalid_argument& e) {
    return Status::invalid_argument(e.what(), __FILE__, __LINE__);
} catch (const Json::exception& e) {
    return Status::invalid_argument(e.what(), __FILE__, __LINE__);
}

Result<Mistral5Config> read_config(const std::string& model_dir) {
    const std::filesystem::path root(model_dir);
    const std::filesystem::path params_path = root / "params.json";
    const std::filesystem::path config_path = root / "config.json";
    const std::filesystem::path qcfg_path = root / "quantization_config.json";

    Result<Mistral5Config> cfg_res = Status::invalid_argument(
        ("mistral5: neither params.json nor config.json found in " + model_dir).c_str(),
        __FILE__, __LINE__);
    if (std::filesystem::exists(params_path)) {
        auto text = read_text_file(params_path);
        if (!text.ok()) return text.status();
        cfg_res = parse_config_json(text.value());
    } else if (std::filesystem::exists(config_path)) {
        auto text = read_text_file(config_path);
        if (!text.ok()) return text.status();
        cfg_res = parse_config_json(text.value());
    }
    if (!cfg_res.ok()) return cfg_res.status();
    Mistral5Config cfg = cfg_res.release();

    if (std::filesystem::exists(config_path)) {
        auto text = read_text_file(config_path);
        if (text.ok()) {
            try {
                const Json cj = Json::parse(text.value());
                if (cj.is_object() && cj.contains("quantization_config") &&
                    cj.at("quantization_config").is_object()) {
                    parse_exl3_storage_json(cj.at("quantization_config"), cfg);
                }
            } catch (const std::exception&) {
            }
        }
    }
    bool parsed_tensor_storage = false;
    if (std::filesystem::exists(qcfg_path)) {
        auto text = read_text_file(qcfg_path);
        if (text.ok()) {
            try {
                const Json qj = Json::parse(text.value());
                parse_exl3_storage_json(qj, cfg);
                parsed_tensor_storage = qj.is_object() && qj.contains("tensor_storage");
            } catch (const Json::exception& e) {
                return Status::invalid_argument(e.what(), __FILE__, __LINE__);
            }
        } else {
            return text.status();
        }
    }
    if (!parsed_tensor_storage) {
        peek_safetensors_for_format(root, cfg);
    }

    return cfg;
}

Result<TpShardPlan> plan_tp_sharding(
    const Mistral5Config& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank) {
    if (tp_size != 1u && tp_size != 2u && tp_size != 4u) {
        return Status::invalid_argument(
            "mistral5: tp_size must be 1, 2, or 4", __FILE__, __LINE__);
    }
    if (tp_rank >= tp_size) {
        return Status::invalid_argument(
            "mistral5: tp_rank out of range", __FILE__, __LINE__);
    }
    if (config.n_heads % tp_size != 0u) {
        return Status::invalid_argument(
            "mistral5: n_heads not divisible by tp_size", __FILE__, __LINE__);
    }
    if (config.gdp.enabled &&
        (config.gdp.n_qk_heads % tp_size != 0u || config.gdp.n_v_heads % tp_size != 0u)) {
        return Status::invalid_argument(
            "mistral5: gdp heads not divisible by tp_size", __FILE__, __LINE__);
    }
    if (config.hidden_dim % tp_size != 0u) {
        return Status::invalid_argument(
            "mistral5: hidden_dim not divisible by tp_size", __FILE__, __LINE__);
    }
    if (config.moe.enabled) {
        if (config.moe.expert_hidden_dim % tp_size != 0u) {
            return Status::invalid_argument(
                "mistral5: expert_hidden_dim not divisible by tp_size", __FILE__, __LINE__);
        }
        const std::uint32_t local_expert_hidden = config.moe.expert_hidden_dim / tp_size;
        if (config.routed_expert_format == RoutedExpertFormat::Mxfp4 &&
            config.pack_mxfp4_routed_experts && (local_expert_hidden % 32u != 0u)) {
            return Status::invalid_argument(
                "mistral5: sharded expert_hidden_dim must be a multiple of 32 for MXFP4",
                __FILE__, __LINE__);
        }
        if (config.routed_expert_format == RoutedExpertFormat::Exl3Int8 &&
            tp_size > 1u && (local_expert_hidden % 128u != 0u)) {
            return Status::invalid_argument(
                "mistral5: sharded expert_hidden_dim must be a multiple of 128 for EXL3-INT8",
                __FILE__, __LINE__);
        }
    }
    if (config.vocab_size % tp_size != 0u) {
        return Status::invalid_argument(
            "mistral5: vocab_size not divisible by tp_size", __FILE__, __LINE__);
    }

    TpShardPlan p{};
    p.tp_size = tp_size;
    p.tp_rank = tp_rank;
    p.local_attn_heads = config.n_heads / tp_size;
    p.attn_head_offset = p.local_attn_heads * tp_rank;
    p.local_attn_kv_heads = config.n_kv_heads;
    p.replicate_kv = (config.n_kv_heads == 1u) || (config.n_kv_heads < tp_size);
    if (!p.replicate_kv) {
        if (config.n_kv_heads % tp_size != 0u) {
            return Status::invalid_argument(
                "mistral5: n_kv_heads not divisible by tp_size", __FILE__, __LINE__);
        }
        p.local_attn_kv_heads = config.n_kv_heads / tp_size;
    }
    p.local_gdp_qk_heads = config.gdp.enabled ? (config.gdp.n_qk_heads / tp_size) : 0u;
    p.gdp_qk_head_offset = p.local_gdp_qk_heads * tp_rank;
    p.local_gdp_v_heads = config.gdp.enabled ? (config.gdp.n_v_heads / tp_size) : 0u;
    p.gdp_v_head_offset = p.local_gdp_v_heads * tp_rank;
    p.local_dense_hidden = config.hidden_dim / tp_size;
    p.dense_hidden_offset = p.local_dense_hidden * tp_rank;
    if (config.moe.enabled) {
        const std::uint32_t total_shared =
            config.moe.expert_hidden_dim * std::max(1u, config.moe.num_shared_experts);
        if (total_shared % tp_size != 0u) {
            return Status::invalid_argument(
                "mistral5: shared expert hidden dim not divisible by tp_size", __FILE__, __LINE__);
        }
        p.local_shared_hidden = total_shared / tp_size;
        p.shared_hidden_offset = p.local_shared_hidden * tp_rank;
        p.local_expert_hidden = config.moe.expert_hidden_dim / tp_size;
        p.expert_hidden_offset = p.local_expert_hidden * tp_rank;
    }
    p.local_vocab_size = config.vocab_size / tp_size;
    p.vocab_offset = p.local_vocab_size * tp_rank;
    return p;
}

Result<DcpMode> parse_dcp_mode(const std::string& text) {
    if (text == "auto") return DcpMode::Auto;
    if (text == "on" || text == "1" || text == "true") return DcpMode::On;
    if (text == "off" || text == "0" || text == "false") return DcpMode::Off;
    return Status::invalid_argument(
        "mistral5: invalid dcp mode (expected auto|on|off)", __FILE__, __LINE__);
}

Result<Mxfp8Mode> parse_mxfp8_mode(const std::string& text) {
    if (text == "auto") return Mxfp8Mode::Auto;
    if (text == "on" || text == "1" || text == "true") return Mxfp8Mode::On;
    if (text == "off" || text == "0" || text == "false") return Mxfp8Mode::Off;
    return Status::invalid_argument(
        "mistral5: invalid mxfp8 mode (expected auto|on|off)", __FILE__, __LINE__);
}

Result<GraphMode> parse_graph_mode(const std::string& text) {
    if (text == "auto") return GraphMode::Auto;
    if (text == "on" || text == "1" || text == "true") return GraphMode::On;
    if (text == "off" || text == "0" || text == "false") return GraphMode::Off;
    return Status::invalid_argument(
        "mistral5: invalid graph mode (expected auto|on|off)", __FILE__, __LINE__);
}

Result<DynKMode> parse_dyn_k_mode(const std::string& text) {
    if (text == "auto") return DynKMode::Auto;
    if (text == "on" || text == "1" || text == "true") return DynKMode::On;
    if (text == "off" || text == "0" || text == "false") return DynKMode::Off;
    return Status::invalid_argument(
        "mistral5: invalid dyn_k mode (expected auto|on|off)", __FILE__, __LINE__);
}

Result<MkMode> parse_mk_mode(const std::string& text) {
    if (text == "auto") return MkMode::Auto;
    if (text == "on" || text == "1" || text == "true") return MkMode::On;
    if (text == "off" || text == "0" || text == "false") return MkMode::Off;
    return Status::invalid_argument(
        "mistral5: invalid mk mode (expected auto|on|off)", __FILE__, __LINE__);
}

Result<KvCacheSpec> parse_kv_cache_dtype(const std::string& text) {
    KvCacheSpec spec{};
    if (text == "auto") {
        spec.policy = KvCachePolicy::Auto;
        return spec;
    }
    if (text == "fp8") {
        spec.policy = KvCachePolicy::Fp8;
        return spec;
    }
    if (text == "bf16") {
        spec.policy = KvCachePolicy::Bf16;
        return spec;
    }
    kernel::RotG4KVCacheFormat fmt{};
    if (kernel::parse_rotg4_kv_cache_format(text, fmt)) {
        spec.policy = KvCachePolicy::RotG4;
        spec.rotg4 = fmt;
        spec.mtp_rotg4 = fmt;
        return spec;
    }
    return Status::invalid_argument(
        "mistral5: invalid --kv-cache-dtype (expected auto|fp8|bf16|rotg4[:k4v4|k5v4][:s16])",
        __FILE__, __LINE__);
}

Status parse_mtp_kv_cache_dtype(const std::string& text, KvCacheSpec& spec) {
    if (text == "auto") {
        spec.mtp_policy = KvCachePolicy::Auto;
        return Status::make_ok();
    }
    if (text == "fp8") {
        spec.mtp_policy = KvCachePolicy::Fp8;
        return Status::make_ok();
    }
    if (text == "bf16") {
        spec.mtp_policy = KvCachePolicy::Bf16;
        return Status::make_ok();
    }
    kernel::RotG4KVCacheFormat fmt{};
    if (kernel::parse_rotg4_kv_cache_format(text, fmt)) {
        spec.mtp_policy = KvCachePolicy::RotG4;
        spec.mtp_rotg4 = fmt;
        return Status::make_ok();
    }
    return Status::invalid_argument(
        "mistral5: invalid --mtp-kv-cache-dtype (expected auto|fp8|bf16|rotg4[:k4v4|k5v4][:s16])",
        __FILE__, __LINE__);
}

Result<ResolvedKvCacheFormat> resolve_main_kv_format(
    const Mistral5Config& cfg,
    const KvCacheSpec& spec,
    bool force_bf16_kv) {
    ResolvedKvCacheFormat out{};
    KvCachePolicy pol = spec.policy;
    if (pol == KvCachePolicy::Auto && force_bf16_kv) {
        pol = KvCachePolicy::Bf16;
    }
    if (pol == KvCachePolicy::Bf16) {
        out.dtype = kernel::KVCacheDType::BF16;
        return out;
    }
    if (pol == KvCachePolicy::Fp8) {
        if (!(cfg.dsa.enabled && cfg.dsa.fp8_kv_cache && cfg.head_dim == 256u)) {
            return Status::invalid_argument("mistral5: FP8 KV is unavailable for this model", __FILE__, __LINE__);
        }
        out.dtype = kernel::KVCacheDType::FP8_E4M3;
        return out;
    }
    if (pol == KvCachePolicy::RotG4) {
        if (cfg.head_dim != 256u || !kernel::rotg4_format_valid(spec.rotg4)) {
            return Status::invalid_argument("mistral5: RotG4 KV requires head_dim=256 and valid format", __FILE__, __LINE__);
        }
        out.dtype = kernel::KVCacheDType::ROTG4;
        out.rotg4 = spec.rotg4;
        return out;
    }
    if (cfg.dsa.enabled && cfg.dsa.fp8_kv_cache && cfg.head_dim == 256u) {
        out.dtype = kernel::KVCacheDType::ROTG4;
        out.rotg4 = {4, 4, 16};
    }
    return out;
}

Result<ResolvedKvCacheFormat> resolve_mtp_kv_format(
    const Mistral5Config& cfg,
    const KvCacheSpec& spec,
    bool force_bf16_kv,
    const ResolvedKvCacheFormat& main_fmt) {
    ResolvedKvCacheFormat out{};
    const DsaConfig& mdsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;
    KvCachePolicy pol = spec.mtp_policy;
    if (pol == KvCachePolicy::Auto && force_bf16_kv) {
        pol = KvCachePolicy::Bf16;
    }
    if (pol == KvCachePolicy::Bf16) {
        out.dtype = kernel::KVCacheDType::BF16;
        return out;
    }
    if (pol == KvCachePolicy::Fp8) {
        if (cfg.head_dim != 256u) {
            return Status::invalid_argument("mistral5: MTP FP8 KV requires head_dim=256", __FILE__, __LINE__);
        }
        out.dtype = kernel::KVCacheDType::FP8_E4M3;
        return out;
    }
    if (pol == KvCachePolicy::RotG4) {
        if (cfg.head_dim != 256u || !kernel::rotg4_format_valid(spec.mtp_rotg4)) {
            return Status::invalid_argument("mistral5: MTP RotG4 KV requires head_dim=256 and valid format", __FILE__, __LINE__);
        }
        out.dtype = kernel::KVCacheDType::ROTG4;
        out.rotg4 = spec.mtp_rotg4;
        return out;
    }
    if (main_fmt.dtype == kernel::KVCacheDType::ROTG4 && cfg.head_dim == 256u) {
        out.dtype = kernel::KVCacheDType::FP8_E4M3;
        return out;
    }
    if (main_fmt.dtype != kernel::KVCacheDType::BF16 && mdsa.enabled && mdsa.fp8_kv_cache && cfg.head_dim == 256u) {
        out.dtype = kernel::KVCacheDType::FP8_E4M3;
    } else {
        out.dtype = kernel::KVCacheDType::BF16;
    }
    return out;
}

std::string format_kv_cache_dtype(const ResolvedKvCacheFormat& fmt) {
    if (fmt.dtype == kernel::KVCacheDType::FP8_E4M3) return "fp8";
    if (fmt.dtype == kernel::KVCacheDType::ROTG4) {
        return std::string("rotg4:k") +
               std::to_string(static_cast<unsigned>(fmt.rotg4.k_bits)) +
               "v" + std::to_string(static_cast<unsigned>(fmt.rotg4.v_bits)) +
               ":s" + std::to_string(static_cast<unsigned>(fmt.rotg4.sink_tokens));
    }
    return "bf16";
}

std::uint32_t kv_cache_row_bytes(
    const ResolvedKvCacheFormat& fmt,
    std::uint32_t head_dim) noexcept {
    if (fmt.dtype == kernel::KVCacheDType::FP8_E4M3) return 528u;
    if (fmt.dtype == kernel::KVCacheDType::ROTG4) {
        return kernel::rotg4_k_slot_bytes(fmt.rotg4) + kernel::rotg4_v_slot_bytes(fmt.rotg4);
    }
    return 2u * head_dim * 2u;
}

bool resolve_mxfp8_enabled(Mxfp8Mode mode) noexcept {
    if (mode == Mxfp8Mode::On) return true;
    if (mode == Mxfp8Mode::Off) return false;
    const char* env = std::getenv("SHELF_MISTRAL5_MXFP8");
    if (env == nullptr || env[0] == '\0') return false;
    std::string lower(env);
    for (char& ch : lower) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (lower == "on" || lower == "1" || lower == "true") return true;
    return false;
}

bool resolve_graph_enabled(GraphMode mode, std::uint32_t tp_size, bool p2p_enabled) noexcept {
    if (tp_size > 1u && !p2p_enabled) return false;
    if (mode == GraphMode::Off) return false;
    if (mode == GraphMode::On) return true;
    const char* env = std::getenv("SHELF_MISTRAL5_GRAPH");
    if (env == nullptr || env[0] == '\0') return true;
    std::string lower(env);
    for (char& ch : lower) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (lower == "off" || lower == "0" || lower == "false") return false;
    return true;
}

bool resolve_dyn_k_enabled(DynKMode mode) noexcept {
    if (mode == DynKMode::Off) return false;
    if (mode == DynKMode::On) return true;
    const char* env = std::getenv("SHELF_MISTRAL5_DYN_K");
    if (env == nullptr || env[0] == '\0') return true;
    std::string lower(env);
    for (char& ch : lower) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (lower == "off" || lower == "0" || lower == "false") return false;
    return true;
}

bool resolve_mk_enabled(MkMode mode) noexcept {
    if (mode == MkMode::Off) return false;
    if (mode == MkMode::On) return true;
    const char* env = std::getenv("SHELF_MISTRAL5_MK");
    if (env == nullptr || env[0] == '\0') return true;
    std::string lower(env);
    for (char& ch : lower) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (lower == "off" || lower == "0" || lower == "false") return false;
    return true;
}

std::uint32_t resolve_mtp_drafts(
    std::int32_t requested,
    const Mistral5Config& cfg,
    bool mtp_loaded) noexcept {
    if (!mtp_loaded || !cfg.mtp.enabled || cfg.mtp.n_layers == 0u || cfg.mtp.depth == 0u) {
        return 0u;
    }
    const std::uint32_t cap = std::min(cfg.mtp.depth, kMistral5MaxMtpDepth);
    if (requested >= 0) {
        return std::min(static_cast<std::uint32_t>(requested), cap);
    }
    const char* env = std::getenv("SHELF_MISTRAL5_MTP_DRAFTS");
    if (env != nullptr && env[0] != '\0') {
        char* end = nullptr;
        const long parsed = std::strtol(env, &end, 10);
        if (end != env && *end == '\0' && parsed >= 0) {
            return static_cast<std::uint32_t>(std::min<long>(parsed, cap));
        }
    }
    return cap;
}

Result<DcpPagePlan> plan_dcp_sharding(
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    std::uint32_t max_seq_len,
    DcpMode dcp_mode,
    std::uint32_t page_size) {
    if (tp_size != 1u && tp_size != 2u && tp_size != 4u) {
        return Status::invalid_argument(
            "mistral5: dcp requires tp_size in {1, 2, 4}", __FILE__, __LINE__);
    }
    if (tp_rank >= tp_size) {
        return Status::invalid_argument(
            "mistral5: dcp tp_rank out of range", __FILE__, __LINE__);
    }
    if (page_size == 0u || (page_size & (page_size - 1u)) != 0u) {
        return Status::invalid_argument(
            "mistral5: dcp page_size must be a non-zero power of two", __FILE__, __LINE__);
    }
    DcpPagePlan plan{};
    plan.enabled = resolve_dcp_enabled(dcp_mode, tp_size);
    plan.dcp_world = plan.enabled ? tp_size : 1u;
    plan.dcp_rank = plan.enabled ? tp_rank : 0u;
    plan.page_size = page_size;
    plan.global_max_seq_len = max_seq_len;
    plan.local_max_seq_len = plan.enabled
        ? dcp_local_max_seq_len(max_seq_len, plan.dcp_world, page_size)
        : max_seq_len;
    plan.local_max_pages = plan.local_max_seq_len == 0u
        ? 0u
        : (1u + (plan.local_max_seq_len - 1u) / page_size);
    return plan;
}

}
