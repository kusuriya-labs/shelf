#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/qwen_backbone/gated_attention/lowering.h>
#include <shelf/models/common/qwen_hybrid/emitter.h>
#include <shelf/models/common/qwen_backbone/qsa/indexer_lowering.h>
#include <shelf/models/common/qwen4_hybrid/config.h>

#include <cstdint>

namespace shelf {
namespace qwen4_hybrid {

using Qwen4QsaIndexerGeometry = ::shelf::qwen_backbone::QsaIndexerGeometry;
using Qwen4QsaIndexerWeights = ::shelf::qwen_backbone::QsaIndexerWeights;
using Qwen4QsaIndexerIndices = ::shelf::qwen_backbone::QsaIndexerIndices;
using Qwen4QsaIndexerOutputs = ::shelf::qwen_backbone::QsaIndexerOutputs;

Qwen4QsaIndexerGeometry make_qwen4_qsa_indexer_geometry(
    const Qwen4TextConfig& config, std::uint32_t blocks, std::uint32_t state_index);

Result<Qwen4QsaIndexerOutputs> emit_qwen4_qsa_indexer(
    ::shelf::qwen_hybrid::Emitter& em,
    const Qwen4QsaIndexerGeometry& geometry,
    const Qwen4QsaIndexerWeights& weights,
    const Qwen4QsaIndexerIndices& indices,
    ::shelf::runtime::ValueId normed,
    const char* debug_prefix);

struct Qwen4QsaLoweringGeometry {
    ::shelf::qwen_backbone::GatedAttentionLoweringGeometry attention;
    Qwen4QsaIndexerGeometry indexer;
};

struct Qwen4QsaLoweringWeights {
    ::shelf::qwen_backbone::GatedAttentionLoweringWeights attention;
    Qwen4QsaIndexerWeights indexer;
};

struct Qwen4QsaLoweringIndices {
    ::shelf::qwen_backbone::GatedAttentionLoweringIndices attention;
    Qwen4QsaIndexerIndices indexer;
};

Result<::shelf::runtime::ValueId> emit_qwen4_qsa(
    ::shelf::qwen_hybrid::Emitter& em,
    const Qwen4QsaLoweringGeometry& geometry,
    const Qwen4QsaLoweringWeights& weights,
    const Qwen4QsaLoweringIndices& indices,
    ::shelf::runtime::ValueId normed,
    const char* debug_prefix);

}
}
