#pragma once
#include <shelf/core/status.h>
#include <shelf/runtime/graph/lowered_primitives.h>
#include <shelf/runtime/parallel/stage_range.h>
#include <shelf/models/qwen35/moe/model/qwen35moe_config.h>
#include <shelf/models/qwen35/moe/weights/qwen35moe_model_load.h>

#include <cstdint>
#include <span>

namespace shelf::qwen35::moe {

struct Qwen35MoeLowerOptions {
    std::span<const uint32_t> hidden_taps;
    // Layers whose input value the runtime wants to replace at run time. Like the hidden
    // taps, these are exposed in the lowered form's layer_input_values.
    std::span<const uint32_t> override_layers;
    float rope_attention_factor = 1.0f;
    // One more external output: the final norm applied to every token row of the last
    // layer. An MTP drafter reads it as the previous hidden of its own block.
    bool emit_normed_token_hidden = false;
    uint32_t tp_size = 1;
    uint32_t tp_rank = 0;
    // One pipeline stage: only the stage's own layers are lowered, the embedding is emitted
    // by the first stage, and the final norm + lm_head + sampling by the last. The other
    // stages take the hidden of the previous stage as their external input and hand their
    // last layer's output out. The weights must have been loaded with the same range.
    ::shelf::runtime::PipelineStage stage;
};

// Lowers a loaded MoE model to the shared lowered form: the hybrid backbone of every layer
// (qwen_backbone::emit_hybrid_block) and this family's FFN, which routes over rank-3 expert
// planes and adds a shared expert. The graph declares its grouped row shape once, so every
// group-row value and every MoE node reads the expert count and selection width from there.
Result<::shelf::runtime::LoweredPrimitives> lower_qwen35_moe_to_primitives(
    const Qwen35MoeTextConfig& config,
    const Qwen35MoeModelWeights& weights,
    const Qwen35MoeLowerOptions& options = {});

Result<::shelf::runtime::LoweredPrimitives> lower_qwen35_moe_mtp_to_primitives(
    const Qwen35MoeTextConfig&, const Qwen35MoeModelWeights&, float,
    const ::shelf::weights::MatrixWeight*);

}  // namespace ::shelf::qwen35::moe
