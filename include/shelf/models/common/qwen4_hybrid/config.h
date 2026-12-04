#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/config.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace shelf {
namespace qwen4_hybrid {

// Routed-expert FFN of the Qwen4 family. The checkpoint stores per-expert gate/up/down
// matrices; the width and expert count are structure, not model identity.
struct MoeConfig {
    std::size_t num_experts = 0;
    std::size_t num_experts_per_tok = 0;
    std::size_t moe_intermediate_size = 0;
    std::size_t shared_expert_intermediate_size = 0;
    // Qwen4 checkpoints normalize the selected top-k probabilities before they become
    // combine weights. A checkpoint that declares otherwise is not implemented.
    bool norm_topk_prob = true;
};

// Per-Layer Embedding. `head_dim` is embed_dim / ngram_heads: each hashed n-gram head
// owns one row of the checkpoint table and the runtime concatenates the heads.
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

// Qwen4 text geometry. The hybrid backbone (GDN plus full attention) is shared with the
// Qwen3.5 family; the hyper-connection width, the QSA indexer, the hashed PLE table and
// the routed-expert FFN are this family's own fields.
struct Qwen4TextConfig : shelf::qwen_hybrid::QwenHybridConfig {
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
    // Zero-based decoder layer numbers from the one-based ple_layer_ids.
    [[nodiscard]] std::vector<std::size_t> ple_layers() const;
    [[nodiscard]] bool has_ple() const noexcept { return !ple.layer_ids.empty(); }
};

// Structural probe: text_config declares ple_layer_ids, hc_count and ngram_size. It reads
// no weight and never selects a code path by model_type; the identity gate stays the
// first check in the reader.
Result<bool> declares_qwen4_structure(const std::string& model_dir);

Result<Qwen4TextConfig> read_qwen4_text_config(const std::string& model_dir);

// Padded n-gram row count implied by the config: the sum of the per-head prime vocab
// sizes rounded up to make_ngram_vocab_size_divisible_by.
Result<std::size_t> qwen4_ple_padded_rows(const Qwen4TextConfig& config,
                                          std::size_t ple_layer_index = 0);

// Per-head prime vocab sizes and their cumulative offsets. Pure functions of the config;
// the checkpoint stores the same values and the loader compares them.
Result<std::vector<std::size_t>> qwen4_ple_head_vocab_sizes(
    const Qwen4TextConfig& config, std::size_t ple_layer_index = 0);
Result<std::vector<std::size_t>> qwen4_ple_head_offsets(
    const Qwen4TextConfig& config, std::size_t ple_layer_index = 0);

// Per-position hash multipliers. A pure function of vocab_size, ngram_size, the PLE layer
// index and seed.
Result<std::vector<std::int64_t>> qwen4_ple_layer_multipliers(
    const Qwen4TextConfig& config, std::size_t ple_layer_index = 0);

}  // namespace qwen4_hybrid
}  // namespace shelf
