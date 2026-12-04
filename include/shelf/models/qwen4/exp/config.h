#pragma once

#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/config.h>

namespace shelf {
namespace qwen4 {
namespace exp {

// Qwen3.8-Flash-Next and Qwen4-35B-A3B share one text architecture. The checkpoint's
// `model_type` is the identity gate only; the geometry struct, the PLE hash functions and
// the lowering are the same code. Keep the historical names as aliases so the existing
// Qwen4Exp call sites stay readable.
using Qwen4ExpMoeConfig = ::shelf::qwen4::MoeConfig;
using Qwen4ExpPleConfig = ::shelf::qwen4::PleConfig;
using Qwen4ExpIndexerConfig = ::shelf::qwen4::IndexerConfig;
using Qwen4ExpTextConfig = ::shelf::qwen4::Qwen4TextConfig;

using ::shelf::qwen4::declares_qwen4_structure;
using ::shelf::qwen4::qwen4_ple_head_offsets;
using ::shelf::qwen4::qwen4_ple_head_vocab_sizes;
using ::shelf::qwen4::qwen4_ple_layer_multipliers;
using ::shelf::qwen4::qwen4_ple_padded_rows;
using ::shelf::qwen4::read_qwen4_text_config;

// The Qwen4Exp checkpoint is a routed-expert one, so its reader runs the MoE FFN
// validation after the shared geometry read.
inline Result<Qwen4ExpTextConfig> read_qwen4exp_text_config(const std::string& model_dir) {
    return ::shelf::qwen4::moe::read_qwen4_moe_text_config(model_dir);
}
inline Result<bool> declares_qwen4exp_structure(const std::string& model_dir) {
    return declares_qwen4_structure(model_dir);
}

// The Qwen4Exp PLE hash helpers are the shared Qwen4 ones.
inline Result<std::size_t> qwen4exp_ple_padded_rows(const Qwen4ExpTextConfig& config,
                                                   std::size_t ple_layer_index = 0) {
    return qwen4_ple_padded_rows(config, ple_layer_index);
}
inline Result<std::vector<std::size_t>> qwen4exp_ple_head_vocab_sizes(
    const Qwen4ExpTextConfig& config, std::size_t ple_layer_index = 0) {
    return qwen4_ple_head_vocab_sizes(config, ple_layer_index);
}
inline Result<std::vector<std::size_t>> qwen4exp_ple_head_offsets(
    const Qwen4ExpTextConfig& config, std::size_t ple_layer_index = 0) {
    return qwen4_ple_head_offsets(config, ple_layer_index);
}
inline Result<std::vector<std::int64_t>> qwen4exp_ple_layer_multipliers(
    const Qwen4ExpTextConfig& config, std::size_t ple_layer_index = 0) {
    return qwen4_ple_layer_multipliers(config, ple_layer_index);
}

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
