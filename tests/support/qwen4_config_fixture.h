#pragma once

#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace shelf_test {

inline std::string make_qwen4_35b_config_json() {
    nlohmann::json root;
    root["architectures"] = {"Qwen4MoeForConditionalGeneration"};
    root["image_token_id"] = 248056;
    root["language_model_only"] = false;
    root["model_type"] = "qwen4_moe";
    root["tie_word_embeddings"] = false;
    root["video_token_id"] = 248057;
    root["vision_start_token_id"] = 248053;
    root["vision_end_token_id"] = 248054;

    nlohmann::json text;
    text["attention_bias"] = false;
    text["bos_token_id"] = 248044;
    text["eos_token_id"] = 248044;
    text["full_attention_interval"] = 4;
    text["hc_count"] = 4;
    text["hc_lowrank"] = 256;
    text["head_dim"] = 256;
    text["heads_per_ngram"] = 8;
    text["hidden_size"] = 2048;
    text["indexer_budget"] = 2048;
    text["indexer_compress_ratio"] = 4;
    text["indexer_head_dim"] = 128;
    text["indexer_kv_heads"] = 1;
    text["indexer_n_heads"] = 4;
    std::vector<std::string> layer_types;
    layer_types.reserve(40);
    for (int i = 0; i < 40; ++i) {
        layer_types.emplace_back((i % 4 == 3) ? "full_attention" : "linear_attention");
    }
    text["layer_types"] = layer_types;
    text["linear_conv_kernel_dim"] = 4;
    text["linear_key_head_dim"] = 128;
    text["linear_num_key_heads"] = 16;
    text["linear_num_value_heads"] = 32;
    text["linear_value_head_dim"] = 128;
    text["make_ngram_vocab_size_divisible_by"] = 512;
    text["max_position_embeddings"] = 1048576;
    text["model_type"] = "qwen4_moe_text";
    text["moe_intermediate_size"] = 512;
    text["mtp"] = {
        {"hybrid", true},
        {"layer_types", {"full_attention"}},
        {"mtp_use_hidden_state_from_layer", nullptr},
        {"num_hidden_layers", 1},
        {"rope_theta", 10000000},
    };
    text["mtp_num_hidden_layers"] = 1;
    text["mtp_use_dedicated_embeddings"] = false;
    text["ngram_size"] = 3;
    text["ngram_vocab_size_base"] = 10000000;
    text["num_attention_heads"] = 16;
    text["num_experts"] = 256;
    text["num_experts_per_tok"] = 8;
    text["num_hidden_layers"] = 40;
    text["num_key_value_heads"] = 2;
    text["output_gate_type"] = "sigmoid";
    text["partial_rotary_factor"] = 0.25;
    text["ple_conv_kernel_size"] = 4;
    text["ple_embed_dim"] = 2048;
    text["ple_layer_ids"] = {2};
    text["rms_norm_eps"] = 1e-6;
    text["rope_parameters"] = {
        {"mrope_interleaved", true},
        {"mrope_section", {11, 11, 10}},
        {"partial_rotary_factor", 0.25},
        {"rope_theta", 10000000},
        {"rope_type", "default"},
    };
    text["shared_expert_intermediate_size"] = 512;
    text["split_ngram_parts"] = 128;
    text["vocab_size"] = 248320;
    root["text_config"] = text;

    nlohmann::json vision;
    vision["depth"] = 27;
    vision["hidden_size"] = 1152;
    vision["intermediate_size"] = 4304;
    vision["model_type"] = "qwen4_moe_vision";
    vision["num_heads"] = 16;
    vision["out_hidden_size"] = 2048;
    root["vision_config"] = vision;

    return root.dump(2);
}

}
