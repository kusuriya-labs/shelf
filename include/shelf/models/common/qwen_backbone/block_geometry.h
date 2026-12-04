#pragma once

#include <shelf/models/common/qwen_backbone/block_lowering.h>
#include <shelf/models/common/qwen_backbone/gated_attention/lowering.h>
#include <shelf/models/common/qwen_backbone/gdn/lowering.h>

#include <cstdint>

namespace shelf {
namespace qwen_backbone {

// The per-layer geometry a hybrid backbone block needs. A dense model and an MoE model
// read the same numbers from their config and pass them here, so this header does not
// depend on any model config type.
struct LayerGeometryInputs {
    std::uint32_t local_key_heads = 0;
    std::uint32_t local_value_heads = 0;
    std::uint32_t local_query_heads = 0;
    std::uint32_t local_kv_heads = 0;
    std::uint32_t key_head_dim = 0;
    std::uint32_t value_head_dim = 0;
    std::uint32_t conv_kernel = 0;
    std::uint32_t attention_head_dim = 0;
    std::uint32_t rotary_dim = 0;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    float eps = 1e-6f;
};

inline void fill_gdn_lowering_geometry(const LayerGeometryInputs& inputs,
                                      GdnLoweringGeometry& out) {
    out.key_heads = inputs.local_key_heads;
    out.value_heads = inputs.local_value_heads;
    out.key_head_dim = inputs.key_head_dim;
    out.value_head_dim = inputs.value_head_dim;
    out.conv_kernel = inputs.conv_kernel;
    out.eps = inputs.eps;
}

inline void fill_gated_attention_lowering_geometry(const LayerGeometryInputs& inputs,
                                                  GatedAttentionLoweringGeometry& out) {
    out.query_heads = inputs.local_query_heads;
    out.kv_heads = inputs.local_kv_heads;
    out.head_dim = inputs.attention_head_dim;
    out.rotary_dim = inputs.rotary_dim;
    out.rope_theta = inputs.rope_theta;
    out.rope_attention_factor = inputs.rope_attention_factor;
    out.eps = inputs.eps;
}

inline void fill_block_geometry(const LayerGeometryInputs& inputs, bool is_gdn,
                                bool tp_combine_f32, HybridBlockLowering& block) {
    const auto dtype = tp_combine_f32 ? ::shelf::runtime::ValueDType::F32
                                      : ::shelf::runtime::ValueDType::BF16;
    if (is_gdn) {
        fill_gdn_lowering_geometry(inputs, block.gdn_geometry);
        block.gdn_geometry.out_dtype = dtype;
    } else {
        fill_gated_attention_lowering_geometry(inputs, block.attention_geometry);
        block.attention_geometry.out_dtype = dtype;
    }
    block.is_gdn = is_gdn;
    block.eps = inputs.eps;
}

}  // namespace qwen_backbone
}  // namespace shelf
