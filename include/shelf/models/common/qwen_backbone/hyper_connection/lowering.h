#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/emitter.h>
#include <shelf/weights/matrix_weight.h>

#include <cstdint>

namespace shelf {
namespace qwen_backbone {

namespace RT = ::shelf::runtime;

struct HyperConnectionSiteGeometry {
    std::uint32_t hc = 0;
    std::uint32_t hidden = 0;
    std::uint32_t lowrank = 0;
    float eps = 1e-6f;
    std::uint32_t norm_parameter_index = UINT32_MAX;
};

struct HyperConnectionSiteWeights {
    const ::shelf::weights::MatrixWeight* down = nullptr;
    const ::shelf::weights::MatrixWeight* up = nullptr;
    const ::shelf::weights::MatrixWeight* inject = nullptr;
};

struct HyperConnectionSiteIndices {
    std::uint32_t w_down = 0;
    std::uint32_t w_up = 0;
    std::uint32_t w_inject = 0;
};

struct HyperConnectionMixOutput {
    // The gate-weighted mean that feeds the attention or MLP sublayer.
    RT::ValueId mixed;
    // 2 * sigmoid(block_inject(normed) / hc); zero when with_inject is false.
    RT::ValueId injection;
};

struct HyperConnectionSiteOutput {
    RT::ValueId mixed;
    // The updated hyper stack; zero when the caller asked for the final mixer only.
    RT::ValueId hyper;
};

// The mix half of a site: grouped RMSNorm, low-rank gate, HYPER_MIX, and (optionally) the
// injection weights. The caller runs the sublayer between mix and apply.
Result<HyperConnectionMixOutput> emit_hyper_connection_mix(
    ::shelf::models::Emitter& em,
    const HyperConnectionSiteGeometry& geometry,
    const HyperConnectionSiteWeights& weights,
    const HyperConnectionSiteIndices& indices,
    RT::ValueId hyper,
    bool with_inject,
    const char* debug_prefix);

// The apply half: hyper + sublayer * injection over hc streams.
Result<RT::ValueId> emit_hyper_connection_apply(
    ::shelf::models::Emitter& em,
    const HyperConnectionSiteGeometry& geometry,
    RT::ValueId hyper,
    RT::ValueId sublayer,
    RT::ValueId injection,
    const char* debug_prefix,
    std::uint32_t cvec_layer = UINT32_MAX);

// One Qwen4 gated-residual site:
//
//   normed = grouped RMSNorm(hyper)
//   gate   = sigmoid(up(silu(down(normed) / hc)))
//   mixed  = mean_h(gate * normed)
//   inj    = 2 * sigmoid(inject(normed) / hc)
//   hyper' = hyper + sublayer * inj
//
// `with_inject=false` is the model-level hyper_connection_mixer: it returns only mixed.
Result<HyperConnectionSiteOutput> emit_hyper_connection_site(
    ::shelf::models::Emitter& em,
    const HyperConnectionSiteGeometry& geometry,
    const HyperConnectionSiteWeights& weights,
    const HyperConnectionSiteIndices& indices,
    RT::ValueId hyper,
    RT::ValueId sublayer,
    bool with_inject,
    const char* debug_prefix);

}  // namespace qwen4
}  // namespace shelf
