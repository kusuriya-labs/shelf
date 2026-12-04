#pragma once

#include <shelf/models/common/qwen4_hybrid/qsa_lowering.h>
#include <shelf/models/qwen4exp/model/qwen4exp_config.h>

namespace shelf {
namespace qwen4exp {

using Qwen4ExpQsaIndexerGeometry = ::shelf::qwen4_hybrid::Qwen4QsaIndexerGeometry;
using Qwen4ExpQsaIndexerWeights = ::shelf::qwen4_hybrid::Qwen4QsaIndexerWeights;
using Qwen4ExpQsaIndexerIndices = ::shelf::qwen4_hybrid::Qwen4QsaIndexerIndices;
using Qwen4ExpQsaIndexerOutputs = ::shelf::qwen4_hybrid::Qwen4QsaIndexerOutputs;
using Qwen4ExpQsaLoweringGeometry = ::shelf::qwen4_hybrid::Qwen4QsaLoweringGeometry;
using Qwen4ExpQsaLoweringWeights = ::shelf::qwen4_hybrid::Qwen4QsaLoweringWeights;
using Qwen4ExpQsaLoweringIndices = ::shelf::qwen4_hybrid::Qwen4QsaLoweringIndices;

using ::shelf::qwen4_hybrid::emit_qwen4_qsa;
using ::shelf::qwen4_hybrid::emit_qwen4_qsa_indexer;
using ::shelf::qwen4_hybrid::make_qwen4_qsa_indexer_geometry;

inline Qwen4ExpQsaIndexerGeometry make_qwen4exp_qsa_indexer_geometry(
    const Qwen4ExpTextConfig& config, std::uint32_t blocks, std::uint32_t state_index) {
    return make_qwen4_qsa_indexer_geometry(config, blocks, state_index);
}

inline Result<Qwen4ExpQsaIndexerOutputs> emit_qwen4exp_qsa_indexer(
    ::shelf::qwen_hybrid::Emitter& em, const Qwen4ExpQsaIndexerGeometry& geometry,
    const Qwen4ExpQsaIndexerWeights& weights, const Qwen4ExpQsaIndexerIndices& indices,
    ::shelf::runtime::ValueId normed, const char* debug_prefix) {
    return emit_qwen4_qsa_indexer(em, geometry, weights, indices, normed, debug_prefix);
}

inline Result<::shelf::runtime::ValueId> emit_qwen4exp_qsa(
    ::shelf::qwen_hybrid::Emitter& em, const Qwen4ExpQsaLoweringGeometry& geometry,
    const Qwen4ExpQsaLoweringWeights& weights, const Qwen4ExpQsaLoweringIndices& indices,
    ::shelf::runtime::ValueId normed, const char* debug_prefix) {
    return emit_qwen4_qsa(em, geometry, weights, indices, normed, debug_prefix);
}

}  // namespace qwen4exp
}  // namespace shelf
