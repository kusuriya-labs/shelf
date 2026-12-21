#pragma once

#include <shelf/models/common/emitter.h>
#include <shelf/models/qwen35/model/gated_attention_lowering.h>
#include <shelf/models/qwen35/model/gdn_lowering.h>

#include <cstdint>
#include <string>

namespace shelf {
namespace qwen35 {

namespace RT = ::shelf::runtime;

using ::shelf::models::Emitter;

struct HybridBlockLowering {
    bool is_gdn = false;

    uint32_t weight_input_norm = 0;
    uint32_t weight_post_norm = 0;
    float eps = 1e-6f;

    GdnLoweringGeometry gdn_geometry;
    GdnLoweringWeights gdn_weights;
    GdnLoweringIndices gdn_indices;

    GatedAttentionLoweringGeometry attention_geometry;
    GatedAttentionLoweringWeights attention_weights;
    GatedAttentionLoweringIndices attention_indices;
};

struct HybridBlockOutput {
    RT::ValueId attention_residual;
    RT::ValueId post_norm;
};

inline RT::ValueId emit_hybrid_block_input_norm(
    Emitter& em,
    const RT::RowwiseShapeKey& hidden_key,
    const HybridBlockLowering& block,
    RT::ValueId layer_input,
    const std::string& debug_prefix) {
    RT::RmsNormNode input_rms;
    input_rms.shape = hidden_key;
    input_rms.eps = block.eps;
    input_rms.group_size = hidden_key.features;
    input_rms.parameter_index = block.weight_input_norm;
    input_rms.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId normed = em.unary(RT::PrimitiveNode{input_rms}, layer_input,
                                  hidden_key.features);
    em.pg.nodes.back().debug_name = debug_prefix + "input_norm";
    return normed;
}

inline HybridBlockOutput emit_hybrid_block_attention(
    Emitter& em,
    const RT::RowwiseShapeKey& hidden_key,
    const HybridBlockLowering& block,
    RT::ValueId layer_input,
    RT::ValueId normed,
    const std::string& debug_prefix,
    bool has_block_mask = false,
    RT::ValueId block_mask = {},
    std::uint32_t block_size = 0) {
    auto& pg = em.pg;
    const auto name_last = [&](const char* suffix) {
        pg.nodes.back().debug_name = debug_prefix + suffix;
    };

    RT::ValueId block_out{0};
    if (block.is_gdn) {
        block_out = emit_gdn(em, block.gdn_geometry, block.gdn_weights, block.gdn_indices,
                             normed, debug_prefix);
    } else {
        GatedAttentionLoweringIndices attention_indices = block.attention_indices;
        if (has_block_mask) {
            attention_indices.has_block_mask = true;
            attention_indices.block_mask = block_mask;
            attention_indices.block_size = block_size;
        }
        block_out = emit_gated_attention(em, block.attention_geometry, block.attention_weights,
                                         attention_indices, normed, debug_prefix);
    }

    RT::ValueId attention_residual{0};
    {
        RT::ResidualAddNode ra{hidden_key};
        attention_residual = em.value(hidden_key.features);
        em.emit(RT::PrimitiveNode{ra}, {block_out, layer_input}, {attention_residual});
        name_last("residual_attn");
    }

    RT::RmsNormNode post_rms;
    post_rms.shape = hidden_key;
    post_rms.eps = block.eps;
    post_rms.group_size = hidden_key.features;
    post_rms.parameter_index = block.weight_post_norm;
    post_rms.weight_mode = RT::RmsNormWeightMode::ONE_PLUS;
    RT::ValueId post_norm = em.unary(RT::PrimitiveNode{post_rms}, attention_residual,
                                     hidden_key.features);
    name_last("post_norm");

    return HybridBlockOutput{attention_residual, post_norm};
}

inline HybridBlockOutput emit_hybrid_block(
    Emitter& em,
    const RT::RowwiseShapeKey& hidden_key,
    const HybridBlockLowering& block,
    RT::ValueId layer_input,
    const std::string& debug_prefix) {
    const RT::ValueId normed =
        emit_hybrid_block_input_norm(em, hidden_key, block, layer_input, debug_prefix);
    return emit_hybrid_block_attention(em, hidden_key, block, layer_input, normed,
                                       debug_prefix);
}

}
}
