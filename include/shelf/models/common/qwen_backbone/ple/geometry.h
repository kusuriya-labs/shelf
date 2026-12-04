#pragma once

#include <shelf/core/status.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf {
namespace qwen_backbone {

struct PleGeometry {
    std::uint32_t row_width = 0;
    std::uint32_t ngram_size = 0;
    std::uint32_t heads_per_ngram = 0;
    std::int32_t eos_token_id = 0;
    std::uint32_t split_ngram_parts = 0;
    std::uint32_t layer = 0;
    std::uint64_t padded_rows = 0;
    std::vector<std::int64_t> head_offsets;
    std::vector<std::int64_t> head_vocab_sizes;
    std::vector<std::int64_t> layer_multipliers;

    [[nodiscard]] std::size_t head_count() const noexcept {
        return head_offsets.size();
    }
};

inline Status validate_ple_geometry(const PleGeometry& geometry) {
    if (geometry.row_width == 0u || geometry.ngram_size < 2u ||
        geometry.heads_per_ngram == 0u) {
        return Status::invalid_argument("invalid PLE geometry", __FILE__, __LINE__);
    }
    const std::size_t heads = (static_cast<std::size_t>(geometry.ngram_size) - 1u) *
                               static_cast<std::size_t>(geometry.heads_per_ngram);
    if (geometry.head_offsets.size() != heads ||
        geometry.head_vocab_sizes.size() != heads ||
        geometry.layer_multipliers.size() != geometry.ngram_size) {
        return Status::invalid_argument("PLE head geometry is inconsistent", __FILE__,
                                        __LINE__);
    }
    for (const std::int64_t size : geometry.head_vocab_sizes) {
        if (size <= 0) {
            return Status::invalid_argument("PLE head vocab size is not positive",
                                            __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

}  // namespace qwen_backbone
}  // namespace shelf
