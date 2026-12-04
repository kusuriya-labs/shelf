#include <shelf/models/common/qwen4_hybrid/ple_geometry.h>

namespace shelf {
namespace qwen4_hybrid {

Result<qwen_backbone::PleGeometry> make_qwen4_ple_geometry(
    const Qwen4TextConfig& config, std::size_t ple_layer_index) {
    const std::vector<std::size_t> layers = config.ple_layers();
    if (layers.size() != 1u) {
        return Status::unsupported(
            "PLE table load expects exactly one ple_layer_ids entry", __FILE__,
            __LINE__);
    }
    auto sizes = qwen4_ple_head_vocab_sizes(config, ple_layer_index);
    if (!sizes.ok()) return sizes.status();
    auto offsets = qwen4_ple_head_offsets(config, ple_layer_index);
    if (!offsets.ok()) return offsets.status();
    auto multipliers = qwen4_ple_layer_multipliers(config, ple_layer_index);
    if (!multipliers.ok()) return multipliers.status();
    auto padded = qwen4_ple_padded_rows(config, ple_layer_index);
    if (!padded.ok()) return padded.status();

    qwen_backbone::PleGeometry geometry;
    geometry.row_width = config.ple.head_dim != 0u
        ? static_cast<std::uint32_t>(config.ple.head_dim)
        : static_cast<std::uint32_t>(config.ple.embed_dim /
                                     config.ple.ngram_heads());
    geometry.ngram_size = static_cast<std::uint32_t>(config.ple.ngram_size);
    geometry.heads_per_ngram =
        static_cast<std::uint32_t>(config.ple.heads_per_ngram);
    geometry.eos_token_id = config.ple.eos_token_id;
    geometry.split_ngram_parts =
        static_cast<std::uint32_t>(config.ple.split_ngram_parts);
    geometry.layer = static_cast<std::uint32_t>(layers[0]);
    geometry.padded_rows = padded.value();
    geometry.head_offsets.assign(offsets.value().begin(), offsets.value().end());
    geometry.head_vocab_sizes.assign(sizes.value().begin(), sizes.value().end());
    geometry.layer_multipliers = multipliers.value();

    Status valid = qwen_backbone::validate_ple_geometry(geometry);
    if (!valid.ok()) return valid;
    return geometry;
}

}  // namespace qwen4_hybrid
}  // namespace shelf
