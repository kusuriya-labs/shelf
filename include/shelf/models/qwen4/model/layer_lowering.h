#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/emitter.h>
#include <shelf/models/common/qwen_backbone/gdn/lowering.h>
#include <shelf/models/common/qwen_backbone/hyper_connection/lowering.h>
#include <shelf/models/common/qwen_backbone/ple/lowering.h>
#include <shelf/models/qwen4/model/qsa_lowering.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace shelf {
namespace qwen4 {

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

// The Qwen4 decoder layer below the FFN: PLE injection, attention HyperConnection mix, GDN
// or QSA, apply, then the MLP HyperConnection mix. The FFN itself is not part of it, so a
// dense and a routed-expert FFN share this composition and only the emit between the mix
// and the apply differs.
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

    // Layer 1 (zero-based) carries the PLE injection before the attention site.
    bool has_ple = false;
    Qwen4PleLoweringGeometry ple_geometry;
    Qwen4PleLoweringWeights ple_weights;
    Qwen4PleLoweringIndices ple_indices;
    ::shelf::runtime::ValueId ple_embeddings{0};

    std::uint32_t layer_index = UINT32_MAX;
    // Debug trace names for the intermediate values of this layer.
    std::vector<std::pair<std::string, ::shelf::runtime::ValueId>>* trace = nullptr;
};

// What the caller needs to feed the FFN and fold its result back:
//   residual_after_attn  the stream the FFN addition applies to
//   ffn_input            the normed MLP input
//   ffn_injection        the residual the FFN output is gated against
struct Qwen4LayerBodyOutput {
    ::shelf::runtime::ValueId residual_after_attn{0};
    ::shelf::runtime::ValueId ffn_input{0};
    ::shelf::runtime::ValueId ffn_injection{0};
};

// Emits the layer up to and including the MLP HyperConnection mix.
Result<Qwen4LayerBodyOutput> emit_qwen4_layer_body(
    ::shelf::models::Emitter& em,
    const Qwen4LayerLowering& layer,
    ::shelf::runtime::ValueId hyper,
    const char* debug_prefix);

// Folds one FFN output back into the residual stream and closes the layer.
Result<::shelf::runtime::ValueId> emit_qwen4_layer_apply(
    ::shelf::models::Emitter& em,
    const Qwen4LayerLowering& layer,
    const Qwen4LayerBodyOutput& body,
    ::shelf::runtime::ValueId ffn_output,
    const char* debug_prefix);

}  // namespace qwen4
}  // namespace shelf
