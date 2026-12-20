#include <shelf/models/muse_glimmer/model/config.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

namespace shelf::muse_glimmer {
namespace {

Result<nlohmann::json> parse_json_object(const std::string& path, const char* label) {
    std::ifstream file(path);
    if (!file) {
        return Status::invalid_argument(
            (std::string("muse_glimmer: cannot open ") + label).c_str(),
            __FILE__, __LINE__);
    }
    try {
        nlohmann::json root = nlohmann::json::parse(file);
        if (!root.is_object()) {
            return Status::invalid_argument(
                (std::string("muse_glimmer: ") + label + " must be an object").c_str(),
                __FILE__, __LINE__);
        }
        return root;
    } catch (const std::exception& e) {
        return Status::invalid_argument(
            (std::string("muse_glimmer: invalid ") + label + ": " + e.what()).c_str(),
            __FILE__, __LINE__);
    }
}

void collect_eos_ids(const nlohmann::json& obj, std::vector<std::int32_t>& out) {
    if (!obj.is_object() || !obj.contains("eos_token_id")) return;
    const auto& eos = obj.at("eos_token_id");
    auto push_unique = [&](std::int32_t id) {
        if (id >= 0 && std::find(out.begin(), out.end(), id) == out.end()) {
            out.push_back(id);
        }
    };
    if (eos.is_number_integer()) {
        push_unique(eos.get<std::int32_t>());
    } else if (eos.is_array()) {
        for (const auto& item : eos) {
            if (item.is_number_integer()) {
                push_unique(item.get<std::int32_t>());
            }
        }
    }
}

bool declares_dflash2(const nlohmann::json& root) {
    if (!root.contains("architectures") || !root.at("architectures").is_array()) return false;
    for (const auto& item : root.at("architectures")) {
        if (item.is_string() && item.get<std::string>() == "DFlash2DraftModel") return true;
    }
    return false;
}

}

Result<bool> is_muse_glimmer_config(const std::string& model_dir) {
    const auto root = parse_json_object(model_dir + "/config.json", "config.json");
    if (!root.ok()) return root.status();
    if (declares_dflash2(root.value())) return false;
    const auto it = root.value().find("model_type");
    if (it == root.value().end() || !it->is_string()) return false;
    const std::string mt = it->get<std::string>();
    return mt == "muse_glimmer" || mt == "muse_glimmer_text";
}

Result<Config> read_config(const std::string& model_dir) {
    const auto parsed = parse_json_object(model_dir + "/config.json", "config.json");
    if (!parsed.ok()) return parsed.status();
    const auto& root = parsed.value();
    try {
        if (declares_dflash2(root)) {
            return Status::unsupported(
                "muse_glimmer: DFlash2DraftModel is an external drafter, not a base model",
                __FILE__, __LINE__);
        }
        if (!root.contains("model_type") || !root.at("model_type").is_string()) {
            return Status::unsupported("muse_glimmer: missing model_type", __FILE__, __LINE__);
        }
        const std::string top_mt = root.at("model_type").get<std::string>();
        if (top_mt != "muse_glimmer" && top_mt != "muse_glimmer_text") {
            return Status::unsupported("muse_glimmer: wrong model_type", __FILE__, __LINE__);
        }
        if (root.contains("architectures") && !root.at("architectures").is_null()) {
            const auto& archs = root.at("architectures");
            if (!archs.is_array() || archs.empty()) {
                return Status::unsupported(
                    "muse_glimmer: invalid architectures declaration", __FILE__, __LINE__);
            }
            bool matched = false;
            for (const auto& item : archs) {
                if (!item.is_string()) continue;
                const std::string a = item.get<std::string>();
                if (a == "MuseGlimmerForConditionalGeneration" ||
                    a == "MuseGlimmerForCausalLM" ||
                    a == "MuseGlimmerTextModel") {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                return Status::unsupported(
                    "muse_glimmer: unsupported architecture class", __FILE__, __LINE__);
            }
        }
        if (root.contains("quantization_config") && !root.at("quantization_config").is_null()) {
            const auto& qcfg = root.at("quantization_config");
            if (!qcfg.is_object() ||
                qcfg.value("quant_method", std::string{}) != "exl3") {
                return Status::unsupported(
                    "muse_glimmer: unsupported quantization_config", __FILE__, __LINE__);
            }
        }

        const bool has_text_obj =
            root.contains("text_config") && root.at("text_config").is_object();
        const nlohmann::json& tc = has_text_obj ? root.at("text_config") : root;

        if (tc.value("attention_bias", false) || tc.value("mlp_bias", false) ||
            tc.value("bias", false)) {
            return Status::unsupported(
                "muse_glimmer: attention or MLP bias is not supported", __FILE__, __LINE__);
        }
        if (tc.contains("hidden_activation") && tc.at("hidden_activation").is_string() &&
            tc.at("hidden_activation").get<std::string>() != "silu") {
            return Status::unsupported(
                "muse_glimmer: only silu activation is supported", __FILE__, __LINE__);
        }
        if (tc.contains("hidden_act") && tc.at("hidden_act").is_string() &&
            tc.at("hidden_act").get<std::string>() != "silu") {
            return Status::unsupported(
                "muse_glimmer: only silu activation is supported", __FILE__, __LINE__);
        }

        auto pos = [&](const nlohmann::json& obj, const char* key) -> Result<std::size_t> {
            const auto value = obj.at(key).get<std::int64_t>();
            if (value <= 0) {
                return Status::invalid_argument(
                    "muse_glimmer: invalid positive integer parameter", __FILE__, __LINE__);
            }
            return static_cast<std::size_t>(value);
        };

        Config c;
        c.model_type = top_mt;
        c.text_model_type = tc.value("model_type", std::string("muse_glimmer_text"));
        c.tensor_prefix = has_text_obj ? "model.language_model." : "model.";
        c.has_vision_config =
            root.contains("vision_config") && root.at("vision_config").is_object();

        auto layers = pos(tc, "num_hidden_layers");
        if (!layers.ok()) return layers.status();
        c.num_hidden_layers = layers.value();

        auto hidden = pos(tc, "hidden_size");
        if (!hidden.ok()) return hidden.status();
        c.hidden_size = hidden.value();

        auto inter = pos(tc, "intermediate_size");
        if (!inter.ok()) return inter.status();
        c.intermediate_size = inter.value();

        auto q_heads = pos(tc, "num_attention_heads");
        if (!q_heads.ok()) return q_heads.status();
        c.num_attention_heads = q_heads.value();

        if (tc.contains("num_key_value_heads")) {
            auto kv_heads = pos(tc, "num_key_value_heads");
            if (!kv_heads.ok()) return kv_heads.status();
            c.num_key_value_heads = kv_heads.value();
        } else {
            c.num_key_value_heads = c.num_attention_heads;
        }

        if (tc.contains("head_dim") && !tc.at("head_dim").is_null()) {
            auto hd = pos(tc, "head_dim");
            if (!hd.ok()) return hd.status();
            c.head_dim = hd.value();
        } else {
            if (c.hidden_size % c.num_attention_heads != 0) {
                return Status::invalid_argument(
                    "muse_glimmer: hidden_size not divisible by num_attention_heads",
                    __FILE__, __LINE__);
            }
            c.head_dim = c.hidden_size / c.num_attention_heads;
        }

        auto vocab = pos(tc, "vocab_size");
        if (!vocab.ok()) return vocab.status();
        c.vocab_size = vocab.value();

        if (tc.contains("max_position_embeddings") &&
            !tc.at("max_position_embeddings").is_null()) {
            auto max_pos = pos(tc, "max_position_embeddings");
            if (!max_pos.ok()) return max_pos.status();
            c.max_position_embeddings = max_pos.value();
        }

        if (tc.contains("sliding_window") && !tc.at("sliding_window").is_null()) {
            const auto sw = tc.at("sliding_window").get<std::int64_t>();
            if (sw < 0) {
                return Status::invalid_argument(
                    "muse_glimmer: negative sliding_window", __FILE__, __LINE__);
            }
            c.sliding_window = static_cast<std::size_t>(sw);
        }

        c.rms_norm_eps = tc.at("rms_norm_eps").get<double>();
        c.post_norm_eps = tc.contains("post_norm_eps") && !tc.at("post_norm_eps").is_null()
                              ? tc.at("post_norm_eps").get<double>()
                              : c.rms_norm_eps;
        c.qk_scale_factor = tc.contains("qk_scale_factor") && !tc.at("qk_scale_factor").is_null()
                                ? tc.at("qk_scale_factor").get<double>()
                                : 1.0;
        c.output_multiplier =
            tc.contains("output_multiplier") && !tc.at("output_multiplier").is_null()
                ? tc.at("output_multiplier").get<double>()
                : 1.0;
        c.final_logit_softcapping =
            tc.contains("final_logit_softcapping") && !tc.at("final_logit_softcapping").is_null()
                ? tc.at("final_logit_softcapping").get<double>()
                : 0.0;
        c.tie_word_embeddings = tc.value("tie_word_embeddings", false);

        c.rope_theta = 500000.0;
        if (tc.contains("rope_theta") && tc.at("rope_theta").is_number()) {
            c.rope_theta = tc.at("rope_theta").get<double>();
        }
        if (tc.contains("rope_parameters") && tc.at("rope_parameters").is_object()) {
            const auto& rp = tc.at("rope_parameters");
            if (rp.contains("rope_theta") && rp.at("rope_theta").is_number()) {
                c.rope_theta = rp.at("rope_theta").get<double>();
            }
            if (rp.contains("rope_type") && rp.at("rope_type").is_string()) {
                const std::string rt = rp.at("rope_type").get<std::string>();
                if (rt != "default") {
                    return Status::unsupported(
                        ("muse_glimmer: unsupported rope_type: " + rt).c_str(),
                        __FILE__, __LINE__);
                }
            }
        }

        if (c.num_attention_heads % c.num_key_value_heads != 0 ||
            (c.head_dim % 2u) != 0u || c.head_dim < 4u || c.head_dim > 256u ||
            !(c.rms_norm_eps > 0.0) || !std::isfinite(c.rms_norm_eps) ||
            !(c.post_norm_eps > 0.0) || !std::isfinite(c.post_norm_eps) ||
            !(c.qk_scale_factor > 0.0) || !std::isfinite(c.qk_scale_factor) ||
            !(c.output_multiplier > 0.0) || !std::isfinite(c.output_multiplier) ||
            c.final_logit_softcapping < 0.0 || !std::isfinite(c.final_logit_softcapping) ||
            !(c.rope_theta > 1.0) || !std::isfinite(c.rope_theta)) {
            return Status::invalid_argument(
                "muse_glimmer: invalid geometry or scalar parameters", __FILE__, __LINE__);
        }

        if (!tc.contains("layer_types") || !tc.at("layer_types").is_array() ||
            tc.at("layer_types").size() != c.num_hidden_layers) {
            return Status::invalid_argument(
                "muse_glimmer: layer_types must match num_hidden_layers", __FILE__, __LINE__);
        }
        c.is_sliding_layer.resize(c.num_hidden_layers, 0u);
        bool any_sliding = false;
        for (std::size_t i = 0; i < c.num_hidden_layers; ++i) {
            const auto& item = tc.at("layer_types").at(i);
            if (!item.is_string()) {
                return Status::invalid_argument(
                    "muse_glimmer: layer_types entry must be a string", __FILE__, __LINE__);
            }
            const std::string s = item.get<std::string>();
            if (s == "sliding_attention") {
                c.is_sliding_layer[i] = 1u;
                any_sliding = true;
            } else if (s == "full_attention") {
                c.is_sliding_layer[i] = 0u;
            } else {
                return Status::unsupported(
                    ("muse_glimmer: unsupported layer_type: " + s).c_str(), __FILE__, __LINE__);
            }
        }
        if (any_sliding && c.sliding_window <= 1u) {
            return Status::invalid_argument(
                "muse_glimmer: sliding_window must be > 1 when sliding_attention layers exist",
                __FILE__, __LINE__);
        }

        c.layer_rope_theta.assign(c.num_hidden_layers, c.rope_theta);
        if (tc.contains("layer_rope_theta") && !tc.at("layer_rope_theta").is_null()) {
            const auto& lrt = tc.at("layer_rope_theta");
            if (!lrt.is_array() || lrt.size() != c.num_hidden_layers) {
                return Status::invalid_argument(
                    "muse_glimmer: layer_rope_theta must match num_hidden_layers",
                    __FILE__, __LINE__);
            }
            for (std::size_t i = 0; i < c.num_hidden_layers; ++i) {
                const auto& item = lrt.at(i);
                if (!item.is_number()) {
                    return Status::invalid_argument(
                        "muse_glimmer: layer_rope_theta entry must be numeric",
                        __FILE__, __LINE__);
                }
                const double theta = item.get<double>();
                if (!std::isfinite(theta) || (theta != 0.0 && theta <= 1.0)) {
                    return Status::invalid_argument(
                        "muse_glimmer: invalid layer_rope_theta value", __FILE__, __LINE__);
                }
                c.layer_rope_theta[i] = theta;
            }
        }

        c.bos_token_id = tc.value("bos_token_id", root.value("bos_token_id", 200000));
        c.pad_token_id = tc.value("pad_token_id", root.value("pad_token_id", 200018));
        c.image_token_id = root.value("image_token_id", 200092);
        c.video_token_id = root.value("video_token_id", 200091);

        const std::string gen_path = model_dir + "/generation_config.json";
        if (std::filesystem::exists(gen_path)) {
            const auto gen = parse_json_object(gen_path, "generation_config.json");
            if (!gen.ok()) return gen.status();
            collect_eos_ids(gen.value(), c.stop_tokens);
        }
        if (c.stop_tokens.empty()) {
            collect_eos_ids(tc, c.stop_tokens);
            collect_eos_ids(root, c.stop_tokens);
        }

        return c;
    } catch (const std::exception& e) {
        return Status::invalid_argument(
            (std::string("muse_glimmer: invalid config: ") + e.what()).c_str(),
            __FILE__, __LINE__);
    }
}

Result<shelf::runtime::EffectiveRopeProfile> resolve_rope_profile(
    const Config& config, const std::string& rope_factor) {
    if (rope_factor != "auto") {
        return Status::invalid_argument(
            "muse_glimmer: --rope-factor override is not supported", __FILE__, __LINE__);
    }
    shelf::runtime::EffectiveRopeProfile profile;
    profile.type = shelf::runtime::EffectiveRopeProfile::Type::Default;
    profile.theta = config.rope_theta;
    profile.rotary_dim = static_cast<std::uint32_t>(config.head_dim);
    profile.float32_frequencies = true;
    return profile;
}

}
