#include <shelf/models/inkling2/checkpoint.h>

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

namespace shelf::inkling2 {
namespace {

using Json = nlohmann::json;

std::size_t dimension(const Json& obj, const char* key) {
    const auto& value = obj.at(key);
    if (!value.is_number_unsigned() || value == 0 || value > INT32_MAX)
        throw std::invalid_argument(key);
    return value.get<std::size_t>();
}

Heads heads(const Json& t, bool local) {
    Heads h{dimension(t, local ? "swa_num_attention_heads" : "num_attention_heads"),
            dimension(t, local ? "swa_num_key_value_heads" : "num_key_value_heads"),
            dimension(t, local ? "swa_head_dim" : "head_dim")};
    if (h.query % h.kv) throw std::invalid_argument("invalid GQA geometry");
    return h;
}

float positive(const Json& t, const char* key) {
    const auto x = t.at(key).get<float>();
    if (!std::isfinite(x) || x <= 0) throw std::invalid_argument(key);
    return x;
}

}

Result<std::optional<Config>> probe_config(const std::string& dir) {
    try {
        std::ifstream file(dir + "/config.json");
        const auto root = Json::parse(file);
        if (!root.contains("model_type") || root.at("model_type") != "inkling2_loop")
            return std::optional<Config>{};
        const auto& t = root.at("text_config");
        if (t.at("model_type") != "inkling2_loop_text")
            return Status::unsupported("inkling2: wrong text model_type", __FILE__, __LINE__);
        const auto& loop = t.at("loop_config");
        if (dimension(t, "num_hidden_layers") != Config::layers ||
            dimension(loop, "core_start") != Config::core_start ||
            dimension(loop, "core_end") != Config::core_end ||
            dimension(loop, "num_passes") != Config::passes ||
            dimension(loop, "gate_rank") != Config::gate_rank ||
            dimension(t, "n_layers_per_attn_res_block") != Config::block_layers ||
            loop.at("is_varloop") != false || t.at("n_shared_experts") != 0 ||
            t.at("use_gate_bias") != true || t.at("q_bias") != false || t.at("o_bias") != false ||
            !t.at("use_value_norm_no_gamma").get<bool>() || t.value("loop_share_cache", false) ||
            (t.contains("loop_num_passes") && !t.at("loop_num_passes").is_null()) ||
            t.value("tie_word_embeddings", false) || t.value("pre_norm_pre_affine", false) ||
            t.value("final_norm_pre_affine", false) || t.value("scoring_func", "sigmoid") != "sigmoid")
            return Status::unsupported("inkling2: unsupported text topology", __FILE__, __LINE__);
        Config c{};
        if (root.contains("quantization_config") &&
            root.at("quantization_config").value("quant_method", "") == "exl3") {
            const auto& q = root.at("quantization_config");
            if (q.value("codebook", "") != "mul1" || q.value("out_scales", "") != "always" ||
                q.at("bits") != 4 || q.at("head_bits") != 6)
                return Status::unsupported("inkling2: unsupported EXL3 recipe", __FILE__, __LINE__);
            c.exl3 = true;
        }
        c.hidden = dimension(t, "hidden_size");
        c.vocab = dimension(t, "vocab_size");
        c.intermediate = dimension(t, "intermediate_size");
        c.experts = dimension(t, "n_routed_experts");
        c.top_k = dimension(t, "num_experts_per_tok");
        c.kernel = dimension(t, "sconv_kernel_size");
        c.d_rel = dimension(t, "d_rel");
        c.extent = dimension(t, "rel_extent");
        c.window = dimension(t, "sliding_window_size");
        c.norm_eps = positive(t, "rms_norm_eps");
        c.unpadded_vocab = dimension(t, "unpadded_vocab_size");
        if (const auto eos = root.find("eos_token_id"); eos != root.end()) {
            if (!eos->is_number_unsigned() || eos->get<std::uint64_t>() >= c.unpadded_vocab)
                throw std::invalid_argument("invalid eos_token_id");
            c.eos_token = eos->get<std::uint32_t>();
        }
        c.max_length = dimension(t, "model_max_length");
        c.log_scaling_floor = dimension(t, "log_scaling_n_floor");
        c.log_scaling_alpha = positive(t, "log_scaling_alpha");
        c.qk_clip = positive(t, "qk_l2_clip_threshold");
        c.rel_clip = positive(t, "rel_l2_clip_threshold");
        c.logit_softcap = positive(t, "final_logit_softcapping");
        c.gate_softcap = positive(t, "mlp_gate_softcap");
        c.up_softcap = positive(t, "mlp_up_softcap");
        c.route_scale = positive(t, "route_scale");
        c.normalize_values = t.at("attn_res_normalize_values").get<bool>();
        c.full = heads(t, false);
        c.swa = heads(t, true);
        if (c.top_k > c.experts || c.unpadded_vocab > c.vocab || c.window > c.max_length)
            throw std::invalid_argument("invalid top-k, unpadded vocabulary or sliding window");
        const auto& ids = t.at("local_layer_ids");
        if (!ids.is_array()) throw std::invalid_argument("local_layer_ids");
        for (const auto& id : ids) {
            if (!id.is_number_unsigned() || id >= c.layers || c.local[id.get<std::size_t>()])
                throw std::invalid_argument("invalid or duplicate local_layer_ids");
            c.local[id.get<std::size_t>()] = true;
        }
        return std::optional<Config>{c};
    } catch (const std::exception& e) {
        return Status::invalid_argument(e.what(), __FILE__, __LINE__).with_context("inkling2 config.json");
    }
}

std::array<Visit, 48> visits(const Config& c) {
    std::array<Visit, 48> plan;
    std::size_t slot = 0;
    auto append = [&](std::size_t begin, std::size_t end, std::size_t pass) {
        for (auto i = begin; i < end; ++i) {
            plan[slot] = {i, pass, slot, c.local[i], i % c.block_layers == 0,
                          pass > 0 && i == c.core_start};
            ++slot;
        }
    };
    append(0, c.core_start, 0);
    for (std::size_t p = 0; p < c.passes; ++p) append(c.core_start, c.core_end, p);
    append(c.core_end, c.layers, 0);
    return plan;
}

}
