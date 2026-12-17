#include <shelf/models/mistral5/config.h>

#include <nlohmann/json.hpp>

#include <cmath>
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
    dsa.enabled = true;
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

}

Result<bool> probe_config(const std::string& model_dir) {
    const std::filesystem::path params_path = std::filesystem::path(model_dir) / "params.json";
    if (!std::filesystem::exists(params_path)) {
        return false;
    }
    auto text = read_text_file(params_path);
    if (!text.ok()) return text.status();
    try {
        const Json j = Json::parse(text.value());
        return is_mistral5_params_json(j);
    } catch (const std::exception&) {
        return false;
    }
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
    Json j;
    try {
        j = Json::parse(json_text);
    } catch (const std::exception& e) {
        return Status::invalid_argument(
            (std::string("mistral5: params.json parse failed: ") + e.what()).c_str(),
            __FILE__, __LINE__);
    }
    if (!is_mistral5_params_json(j)) {
        return Status::unsupported("mistral5: params.json is not a Mistral 5 checkpoint",
                                   __FILE__, __LINE__);
    }

    Mistral5Config cfg{};
    cfg.dim = read_u32(j, "dim");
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
        cfg.mtp.enabled = true;
        cfg.mtp.n_layers = read_u32(mtp, "n_layers", 1u);
        cfg.mtp.depth = read_u32(mtp, "depth", 3u);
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

    if (cfg.num_moe_layers != 0u && !cfg.moe.enabled) {
        return Status::invalid_argument("mistral5: MoE layers require moe settings", __FILE__, __LINE__);
    }
    return cfg;
} catch (const std::invalid_argument& e) {
    return Status::invalid_argument(e.what(), __FILE__, __LINE__);
} catch (const Json::exception& e) {
    return Status::invalid_argument(e.what(), __FILE__, __LINE__);
}

Result<Mistral5Config> read_config(const std::string& model_dir) {
    const std::filesystem::path params_path = std::filesystem::path(model_dir) / "params.json";
    auto text = read_text_file(params_path);
    if (!text.ok()) return text.status();
    return parse_config_json(text.value());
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
        if (config.pack_mxfp4_routed_experts && (local_expert_hidden % 32u != 0u)) {
            return Status::invalid_argument(
                "mistral5: sharded expert_hidden_dim must be a multiple of 32 for MXFP4",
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

}
