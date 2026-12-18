#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/emitter.h>
#include <shelf/models/qwen4/model/layer_lowering.h>
#include <shelf/models/qwen4/moe/weights.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shelf {
namespace qwen4 {

struct Qwen4MoeLoweringGeometry {
    std::uint32_t experts = 0;
    std::uint32_t top_k = 0;
    std::uint32_t hidden = 0;
    std::uint32_t intermediate = 0;
    std::uint32_t shared_intermediate = 0;
    float shared_scale = 1.0f;
};

struct Qwen4MoeLoweringIndices {
    std::uint32_t w_router = 0;
    std::uint32_t w_shared_gate = 0;
    std::uint32_t w_shared_gate_proj = 0;
    std::uint32_t w_shared_up_proj = 0;
    std::uint32_t w_shared_down_proj = 0;
    std::uint32_t w_gate_experts = 0;
    std::uint32_t w_up_experts = 0;
    std::uint32_t w_down_experts = 0;
    std::uint32_t w_gate_experts_host = UINT32_MAX;
    std::uint32_t w_up_experts_host = UINT32_MAX;
    std::uint32_t w_down_experts_host = UINT32_MAX;
    std::uint32_t p_expert_slot_map = UINT32_MAX;
    std::uint32_t p_route_freq = UINT32_MAX;
    ::shelf::models::LoraLoweringBinding lora_router;
    ::shelf::models::LoraLoweringBinding lora_shared_gate_proj;
    ::shelf::models::LoraLoweringBinding lora_shared_up_proj;
    ::shelf::models::LoraLoweringBinding lora_shared_down_proj;
};

// Qwen4 MoE FFN: global top-k routing, separate gate/up/down EXL3 expert planes,
// a dense shared expert, and the combine that folds the expert rows and the shared
// expert back to one row per token. The caller sets graph.grouped_row_shape to the
// rank's local expert count and top_k.
Result<::shelf::runtime::ValueId> emit_qwen4_moe(
    ::shelf::models::Emitter& em,
    const Qwen4MoeLoweringGeometry& geometry,
    const moe::Qwen4MoeWeights& weights,
    const Qwen4MoeLoweringIndices& indices,
    ::shelf::runtime::ValueId post_norm,
    const char* debug_prefix);

// A routed-expert layer: the shared Qwen4 body plus the MoE FFN that closes it. The
// architecture body and the FFN are separate producers, so a future dense FFN adds its
// own layer type instead of changing this one.
struct Qwen4MoeLayerLowering : Qwen4LayerLowering {
    Qwen4MoeLoweringGeometry moe_geometry;
    moe::Qwen4MoeWeights moe_weights;
    Qwen4MoeLoweringIndices moe_indices;
};

Result<::shelf::runtime::ValueId> emit_qwen4_moe_layer(
    ::shelf::models::Emitter& em,
    const Qwen4MoeLayerLowering& layer,
    ::shelf::runtime::ValueId hyper,
    const char* debug_prefix);

}  // namespace qwen4
}  // namespace shelf
