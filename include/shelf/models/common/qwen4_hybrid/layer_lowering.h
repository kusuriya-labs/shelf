#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/emitter.h>
#include <shelf/models/common/qwen_backbone/gdn/lowering.h>
#include <shelf/models/common/qwen_backbone/hyper_connection/lowering.h>
#include <shelf/models/common/qwen4_hybrid/moe_lowering.h>
#include <shelf/models/common/qwen_backbone/ple/lowering.h>
#include <shelf/models/common/qwen4_hybrid/qsa_lowering.h>

#include <cstdint>

namespace shelf {
namespace qwen4_hybrid {

using ::shelf::qwen_backbone::Qwen4PleLoweringGeometry;
using ::shelf::qwen_backbone::Qwen4PleLoweringIndices;
using ::shelf::qwen_backbone::Qwen4PleLoweringWeights;
using ::shelf::qwen_backbone::emit_qwen4_ple;

using ::shelf::qwen_backbone::HyperConnectionMixOutput;
using ::shelf::qwen_backbone::HyperConnectionSiteGeometry;
using ::shelf::qwen_backbone::HyperConnectionSiteIndices;
using ::shelf::qwen_backbone::HyperConnectionSiteOutput;
using ::shelf::qwen_backbone::HyperConnectionSiteWeights;
using ::shelf::qwen_backbone::emit_hyper_connection_apply;
using ::shelf::qwen_backbone::emit_hyper_connection_mix;
using ::shelf::qwen_backbone::emit_hyper_connection_site;

struct Qwen4LayerLowering {
    bool is_gdn = false;
    // The MTP draft head attends densely: its QSA indexer is not part of the first draft
    // path, and a dense block is a numerical superset for the target verify.
    bool dense_attention = false;

    HyperConnectionSiteGeometry hyper;
    // The MLP site has its own hc_norm. When unset, the attention norm is reused.
    std::uint32_t mlp_hyper_norm_parameter_index = UINT32_MAX;
    HyperConnectionSiteWeights attn_hyper_weights;
    HyperConnectionSiteIndices attn_hyper_indices;
    HyperConnectionSiteWeights mlp_hyper_weights;
    HyperConnectionSiteIndices mlp_hyper_indices;

    ::shelf::qwen_backbone::GdnLoweringGeometry gdn_geometry;
    ::shelf::qwen_backbone::GdnLoweringWeights gdn_weights;
    ::shelf::qwen_backbone::GdnLoweringIndices gdn_indices;

    Qwen4QsaLoweringGeometry qsa_geometry;
    Qwen4QsaLoweringWeights qsa_weights;
    Qwen4QsaLoweringIndices qsa_indices;

    Qwen4MoeLoweringGeometry moe_geometry;
    Qwen4MoeWeights moe_weights;
    Qwen4MoeLoweringIndices moe_indices;

    // Layer 1 (zero-based) carries the PLE injection before the attention site.
    bool has_ple = false;
    Qwen4PleLoweringGeometry ple_geometry;
    Qwen4PleLoweringWeights ple_weights;
    Qwen4PleLoweringIndices ple_indices;
    ::shelf::runtime::ValueId ple_embeddings{0};

    // Debug trace names for the intermediate values of this layer.
    std::vector<std::pair<std::string, ::shelf::runtime::ValueId>>* trace = nullptr;
};

// One Qwen4 decoder layer:
//   attn HyperConnection mix -> GDN or QSA -> apply
//   mlp  HyperConnection mix -> MoE FFN -> apply
//
// `hyper` is the [rows, hc * hidden] BF16 stream stack. A QSA layer runs the indexer and
// feeds its block bitmap to the gated attention.
Result<::shelf::runtime::ValueId> emit_qwen4_layer(
    ::shelf::qwen_hybrid::Emitter& em,
    const Qwen4LayerLowering& layer,
    ::shelf::runtime::ValueId hyper,
    const char* debug_prefix);

}  // namespace qwen4_hybrid
}  // namespace shelf
