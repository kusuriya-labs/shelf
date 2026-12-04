#pragma once

#include <shelf/models/common/qwen_backbone/ple/lowering.h>

namespace shelf {
namespace qwen4exp {

using Qwen4ExpPleLoweringGeometry = ::shelf::qwen_backbone::Qwen4PleLoweringGeometry;
using Qwen4ExpPleLoweringWeights = ::shelf::qwen_backbone::Qwen4PleLoweringWeights;
using Qwen4ExpPleLoweringIndices = ::shelf::qwen_backbone::Qwen4PleLoweringIndices;

using ::shelf::qwen_backbone::emit_qwen4_ple;

inline Result<::shelf::runtime::ValueId> emit_qwen4exp_ple(
    ::shelf::qwen_hybrid::Emitter& em,
    const Qwen4ExpPleLoweringGeometry& geometry,
    const Qwen4ExpPleLoweringWeights& weights,
    const Qwen4ExpPleLoweringIndices& indices,
    ::shelf::runtime::ValueId hyper,
    ::shelf::runtime::ValueId embeddings,
    const char* debug_prefix) {
    return emit_qwen4_ple(em, geometry, weights, indices, hyper, embeddings, debug_prefix);
}

}  // namespace qwen4exp
}  // namespace shelf
