#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/models/common/model_identity.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4 {

struct MoeConfig {
    std::size_t num_experts = 0;
    std::size_t num_experts_per_tok = 0;
    std::size_t moe_intermediate_size = 0;
    std::size_t shared_expert_intermediate_size = 0;
    bool norm_topk_prob = true;
};

struct PleConfig {
    std::vector<std::size_t> layer_ids;
    std::size_t embed_dim = 0;
    std::size_t head_dim = 0;
    std::size_t ngram_size = 0;
    std::size_t heads_per_ngram = 0;
    std::size_t ngram_vocab_size_base = 0;
    std::size_t make_ngram_vocab_size_divisible_by = 128;
    std::size_t split_ngram_parts = 0;
    std::size_t conv_kernel_size = 4;
    std::size_t seed = 1234;
    int32_t eos_token_id = 0;

    [[nodiscard]] std::size_t ngram_heads() const noexcept {
        return ngram_size == 0u || heads_per_ngram == 0u
                   ? 0u
                   : (ngram_size - 1u) * heads_per_ngram;
    }
};

struct IndexerConfig {
    std::size_t n_heads = 0;
    std::size_t kv_heads = 0;
    std::size_t head_dim = 0;
    std::size_t budget = 0;
    std::size_t compress_ratio = 1;

    [[nodiscard]] std::size_t kept_blocks() const noexcept {
        return compress_ratio == 0u ? 0u : budget / compress_ratio;
    }
};

struct Qwen4TextConfig {
    std::size_t vocab_size = 0;
    std::size_t hidden_size = 0;
    std::size_t num_hidden_layers = 0;

    std::size_t full_attention_interval = 0;

    std::size_t linear_num_key_heads = 0;
    std::size_t linear_num_value_heads = 0;
    std::size_t linear_key_head_dim = 0;
    std::size_t linear_value_head_dim = 0;
    std::size_t linear_conv_kernel_dim = 0;

    std::size_t num_attention_heads = 0;
    std::size_t num_key_value_heads = 0;
    std::size_t attention_head_dim = 0;

    shelf::scheduling::StopTokens stop_tokens;

    float rms_norm_eps = 1.0e-6f;
    float rope_theta = 10000000.0f;
    float partial_rotary_factor = 0.25f;

    bool tie_word_embeddings = false;

    std::vector<int> layer_types;

    std::string declared_model_type;
    std::string declared_text_model_type;
    std::vector<std::string> declared_architectures;
    bool identity_declares_routed_experts = false;

    MoeConfig ffn;
    PleConfig ple;
    IndexerConfig indexer;

    std::size_t hc_count = 0;
    std::size_t hc_lowrank = 0;

    std::size_t mtp_num_hidden_layers = 0;
    std::vector<std::string> mtp_layer_types;

    int32_t image_token_id = -1;
    int32_t video_token_id = -1;

    std::string output_gate_type;

    [[nodiscard]] bool layer_has_ple(std::size_t layer) const noexcept;
    [[nodiscard]] std::vector<std::size_t> ple_layers() const;
    [[nodiscard]] bool has_ple() const noexcept { return !ple.layer_ids.empty(); }
};

struct LayerTopologyCounts {
    std::size_t gdn_layers = 0;
    std::size_t attention_layers = 0;
};

bool layer_is_gdn(const Qwen4TextConfig& config, std::size_t layer);
LayerTopologyCounts count_layer_topology(const Qwen4TextConfig& config) noexcept;

Result<bool> declares_qwen4_structure(const std::string& model_dir);

Result<Qwen4TextConfig> read_qwen4_text_config(const std::string& model_dir);

Result<std::size_t> qwen4_ple_padded_rows(const Qwen4TextConfig& config,
                                          std::size_t ple_layer_index = 0);

Result<std::vector<std::size_t>> qwen4_ple_head_vocab_sizes(
    const Qwen4TextConfig& config, std::size_t ple_layer_index = 0);
Result<std::vector<std::size_t>> qwen4_ple_head_offsets(
    const Qwen4TextConfig& config, std::size_t ple_layer_index = 0);

Result<std::vector<std::int64_t>> qwen4_ple_layer_multipliers(
    const Qwen4TextConfig& config, std::size_t ple_layer_index = 0);

}
}
