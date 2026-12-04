#pragma once

#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/runtime/parallel/stage_range.h>

#include <cstdint>

namespace shelf {
namespace runtime {

inline std::uint32_t stage_layer_count(std::uint32_t num_layers,
                                       const PipelineStage& stage) {
    if (!stage.enabled) return num_layers;
    return stage.layers.layer_count();
}

inline ::shelf::state::GdnStatePoolLayout make_gdn_layout(
    std::uint32_t gdn_layers, std::uint32_t key_heads, std::uint32_t value_heads,
    std::uint32_t key_head_dim, std::uint32_t value_head_dim, std::uint32_t conv_kernel) {
    return ::shelf::state::GdnStatePoolLayout::make(
        gdn_layers == 0u ? 1u : gdn_layers,
        2u * key_heads * key_head_dim + value_heads * value_head_dim,
        conv_kernel - 1u, value_heads, key_head_dim, value_head_dim);
}

}  // namespace runtime
}  // namespace shelf
