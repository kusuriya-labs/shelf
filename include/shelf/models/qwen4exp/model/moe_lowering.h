#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/emitter.h>
#include <shelf/models/qwen4exp/weights/qwen4exp_weights.h>

#include <cstdint>

namespace shelf {
namespace qwen4exp {

struct Qwen4ExpMoeLoweringGeometry {
    std::uint32_t global_experts = 0;
    std::uint32_t local_experts = 0;
    std::uint32_t expert_begin = 0;
    std::uint32_t top_k = 0;
    std::uint32_t hidden = 0;
    // Routed expert width on this rank. It is moe_intermediate_size / expert_tp_size.
    std::uint32_t intermediate = 0;
    std::uint32_t shared_intermediate = 0;
    // The shared expert is replicated on every rank. Only one rank contributes it before
    // the TP sum; the others scale it to zero.
    float shared_scale = 1.0f;
    // Used only when the expert matrices are still replicated inside the TP group (the MTP
    // path); the normal path sets expert_tp_size == tp_size and performs no scaling.
    float expert_scale = 1.0f;
    bool ep_enabled = false;
    // EP>1 and TP==1: the EP group is also the backbone TP group. The routed and shared
    // terms can then be reduced by one EP barrier instead of separate EP / TP barriers.
    bool axes_overlap = false;
    std::uint32_t tp_size = 1;
    // The routed expert matrices are split by this factor. It is tp_size on the normal
    // path; the MTP block keeps 1 because its expert planes are not TP-split.
    std::uint32_t expert_tp_size = 1;
};

struct Qwen4ExpMoeLoweringIndices {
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
    ::shelf::qwen_hybrid::LoraLoweringBinding lora_router;
    ::shelf::qwen_hybrid::LoraLoweringBinding lora_shared_gate_proj;
    ::shelf::qwen_hybrid::LoraLoweringBinding lora_shared_up_proj;
    ::shelf::qwen_hybrid::LoraLoweringBinding lora_shared_down_proj;
};

// Qwen4Exp MoE FFN: global top-k routing, separate gate/up/down EXL3 expert planes,
// a dense shared expert, and the combine that folds the expert rows and the shared
// expert back to one row per token. The caller sets graph.grouped_row_shape to the
// rank's local expert count and top_k.
Result<::shelf::runtime::ValueId> emit_qwen4exp_moe(
    ::shelf::qwen_hybrid::Emitter& em,
    const Qwen4ExpMoeLoweringGeometry& geometry,
    const Qwen4ExpMoeWeights& weights,
    const Qwen4ExpMoeLoweringIndices& indices,
    ::shelf::runtime::ValueId post_norm,
    const char* debug_prefix);

}  // namespace qwen4exp
}  // namespace shelf
