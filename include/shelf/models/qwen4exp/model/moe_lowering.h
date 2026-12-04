#pragma once

#include <shelf/models/common/qwen4_hybrid/moe_lowering.h>
#include <shelf/models/qwen4exp/weights/qwen4exp_weights.h>

namespace shelf {
namespace qwen4exp {

using Qwen4ExpMoeLoweringGeometry = ::shelf::qwen4_hybrid::Qwen4MoeLoweringGeometry;
using Qwen4ExpMoeLoweringIndices = ::shelf::qwen4_hybrid::Qwen4MoeLoweringIndices;

using ::shelf::qwen4_hybrid::emit_qwen4_moe;

inline Result<::shelf::runtime::ValueId> emit_qwen4exp_moe(
    ::shelf::qwen_hybrid::Emitter& em,
    const Qwen4ExpMoeLoweringGeometry& geometry,
    const Qwen4ExpMoeWeights& weights,
    const Qwen4ExpMoeLoweringIndices& indices,
    ::shelf::runtime::ValueId hidden_states,
    const char* debug_prefix) {
    return emit_qwen4_moe(em, geometry, weights, indices, hidden_states, debug_prefix);
}

}  // namespace qwen4exp
}  // namespace shelf
