#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <shelf/models/common/qwen4_hybrid/config.h>
#include <shelf/runtime/parallel/stage_range.h>

namespace shelf {
namespace qwen4_hybrid {

// Logical Qwen4 checkpoint names. Both Qwen4 checkpoint contracts (qwen4_exp and
// qwen4_moe) address the same tensors through these lists; only the physical encoding
// of the routed experts differs, and that stays with the encoding-specific loader.
//
// The order is part of the contract: the loaders bind the returned names positionally.

inline std::string layer_prefix(std::size_t layer) {
    return "model.language_model.layers." + std::to_string(layer) + ".";
}

inline std::vector<std::string> hyper_names(const std::string& prefix) {
    return {
        prefix + "input_mix_weight_down.weight",
        prefix + "input_mix_weight_up.weight",
        prefix + "block_inject_weight.weight",
        prefix + "hc_norm.weight",
    };
}

inline std::vector<std::string> attention_names(const std::string& prefix, bool is_gdn) {
    if (is_gdn) {
        return {
            prefix + "linear_attn.in_proj_qkv.weight",
            prefix + "linear_attn.in_proj_z.weight",
            prefix + "linear_attn.in_proj_a.weight",
            prefix + "linear_attn.in_proj_b.weight",
            prefix + "linear_attn.out_proj.weight",
            prefix + "linear_attn.conv1d.weight",
            prefix + "linear_attn.norm.weight",
            prefix + "linear_attn.A_log",
            prefix + "linear_attn.dt_bias",
        };
    }
    return {
        prefix + "self_attn.q_proj.weight",
        prefix + "self_attn.k_proj.weight",
        prefix + "self_attn.v_proj.weight",
        prefix + "self_attn.o_proj.weight",
        prefix + "self_attn.q_norm.weight",
        prefix + "self_attn.k_norm.weight",
        prefix + "self_attn.indexer.index_qk_proj.weight",
        prefix + "self_attn.indexer.q_layernorm.weight",
        prefix + "self_attn.indexer.k_layernorm.weight",
    };
}

inline std::vector<std::string> moe_names(const std::string& prefix,
                                          std::uint32_t expert_begin,
                                          std::uint32_t local_experts) {
    std::vector<std::string> names = {
        prefix + "mlp.gate.weight",
        prefix + "mlp.shared_expert_gate.weight",
        prefix + "mlp.shared_expert.gate_proj.weight",
        prefix + "mlp.shared_expert.up_proj.weight",
        prefix + "mlp.shared_expert.down_proj.weight",
    };
    names.reserve(names.size() + static_cast<std::size_t>(local_experts) * 3u);
    for (std::uint32_t local = 0; local < local_experts; ++local) {
        const std::uint32_t expert = expert_begin + local;
        const std::string expert_prefix =
            prefix + "mlp.experts." + std::to_string(expert) + ".";
        names.push_back(expert_prefix + "gate_proj.weight");
        names.push_back(expert_prefix + "up_proj.weight");
        names.push_back(expert_prefix + "down_proj.weight");
    }
    return names;
}

inline std::vector<std::string> ple_names(const std::string& prefix) {
    return {
        prefix + "ple.key_proj.weight",
        prefix + "ple.value_proj.weight",
        prefix + "ple.conv1d.weight",
        prefix + "ple.norm_key.weight",
        prefix + "ple.norm_query.weight",
        prefix + "ple.norm_conv.weight",
    };
}

inline std::vector<std::string> mtp_names(std::uint32_t expert_begin,
                                          std::uint32_t local_experts) {
    std::vector<std::string> names = {
        "mtp.fc_hidden.weight",
        "mtp.fc_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
    };
    const std::string prefix = "mtp.layers.0.";
    const std::vector<std::string> attn_hyper =
        hyper_names(prefix + "attn_hyper_connection.");
    const std::vector<std::string> mlp_hyper =
        hyper_names(prefix + "mlp_hyper_connection.");
    const std::vector<std::string> attention = attention_names(prefix, false);
    names.insert(names.end(), attn_hyper.begin(), attn_hyper.end());
    names.insert(names.end(), mlp_hyper.begin(), mlp_hyper.end());
    names.insert(names.end(), attention.begin(), attention.end());
    const std::vector<std::string> moe = moe_names(prefix, expert_begin, local_experts);
    names.insert(names.end(), moe.begin(), moe.end());
    return names;
}

inline std::vector<std::string> rank_logical_names_for(
    const Qwen4TextConfig& config, bool load_mtp, bool mtp_only,
    const ::shelf::runtime::PipelineStage& stage, std::uint32_t ep_size,
    std::uint32_t ep_rank, bool mtp_split) {
    const bool stage_load = stage.enabled;
    const bool load_embed = !stage_load || stage.first();
    const bool load_final = !stage_load || stage.last(config.num_hidden_layers);
    std::vector<std::string> names;
    if (load_embed) names.push_back("model.language_model.embed_tokens.weight");
    if (load_final) names.push_back("model.language_model.lm_head.weight");
    if (load_final && !mtp_only) {
        names.push_back(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight");
        names.push_back(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight");
        names.push_back("model.language_model.hyper_connection_mixer.hc_norm.weight");
    }
    if (ep_size == 0u) ep_size = 1u;
    const std::uint32_t local_experts =
        static_cast<std::uint32_t>(config.ffn.num_experts) / ep_size;
    const std::uint32_t expert_begin = ep_rank * local_experts;
    const std::uint32_t mtp_expert_begin = mtp_split ? expert_begin : 0u;
    const std::uint32_t mtp_experts =
        mtp_split ? local_experts
                  : static_cast<std::uint32_t>(config.ffn.num_experts);
    if (mtp_only) {
        if (load_mtp) {
            const std::vector<std::string> mtp =
                mtp_names(mtp_expert_begin, mtp_experts);
            names.insert(names.end(), mtp.begin(), mtp.end());
        }
        return names;
    }
    const std::size_t layer_lo = stage_load ? stage.layer_lo() : 0u;
    const std::size_t layer_hi = stage_load ? stage.layer_hi() : config.num_hidden_layers;
    for (std::size_t layer = layer_lo; layer < layer_hi; ++layer) {
        const std::string prefix = layer_prefix(layer);
        const std::vector<std::string> hc_attn =
            hyper_names(prefix + "attn_hyper_connection.");
        const std::vector<std::string> hc_mlp =
            hyper_names(prefix + "mlp_hyper_connection.");
        names.insert(names.end(), hc_attn.begin(), hc_attn.end());
        names.insert(names.end(), hc_mlp.begin(), hc_mlp.end());
        const std::vector<std::string> attn =
            attention_names(prefix, layer_is_gdn(config, layer));
        names.insert(names.end(), attn.begin(), attn.end());
        const std::vector<std::string> moe = moe_names(prefix, expert_begin, local_experts);
        names.insert(names.end(), moe.begin(), moe.end());
        if (config.layer_has_ple(layer)) {
            const std::vector<std::string> ple = ple_names(prefix);
            names.insert(names.end(), ple.begin(), ple.end());
        }
    }
    if (load_mtp) {
        const std::vector<std::string> mtp =
            mtp_names(mtp_expert_begin, mtp_experts);
        names.insert(names.end(), mtp.begin(), mtp.end());
    }
    return names;
}

}  // namespace qwen4_hybrid
}  // namespace shelf
