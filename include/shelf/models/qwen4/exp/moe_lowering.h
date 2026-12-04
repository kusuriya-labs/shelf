#pragma once

#include <shelf/models/qwen4/moe/moe_lowering.h>
#include <shelf/models/qwen4/exp/weights.h>

namespace shelf {
namespace qwen4 {
namespace exp {

using Qwen4ExpMoeLoweringGeometry = ::shelf::qwen4::Qwen4MoeLoweringGeometry;
using Qwen4ExpMoeLoweringIndices = ::shelf::qwen4::Qwen4MoeLoweringIndices;

using ::shelf::qwen4::emit_qwen4_moe;

inline Result<::shelf::runtime::ValueId> emit_qwen4exp_moe(
    ::shelf::models::Emitter& em,
    const Qwen4ExpMoeLoweringGeometry& geometry,
    const Qwen4ExpMoeWeights& weights,
    const Qwen4ExpMoeLoweringIndices& indices,
    ::shelf::runtime::ValueId hidden_states,
    const char* debug_prefix) {
    return emit_qwen4_moe(em, geometry, weights, indices, hidden_states, debug_prefix);
}

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
