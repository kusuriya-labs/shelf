#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/emitter.h>
#include <shelf/weights/matrix_weight.h>

#include <cstdint>

namespace shelf {
namespace qwen4 {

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
    RT::ValueId mixed;
    RT::ValueId injection;
};

struct HyperConnectionSiteOutput {
    RT::ValueId mixed;
    RT::ValueId hyper;
};

Result<HyperConnectionMixOutput> emit_hyper_connection_mix(
    ::shelf::models::Emitter& em,
    const HyperConnectionSiteGeometry& geometry,
    const HyperConnectionSiteWeights& weights,
    const HyperConnectionSiteIndices& indices,
    RT::ValueId hyper,
    bool with_inject,
    const char* debug_prefix);

Result<RT::ValueId> emit_hyper_connection_apply(
    ::shelf::models::Emitter& em,
    const HyperConnectionSiteGeometry& geometry,
    RT::ValueId hyper,
    RT::ValueId sublayer,
    RT::ValueId injection,
    const char* debug_prefix,
    std::uint32_t cvec_layer = UINT32_MAX);

Result<HyperConnectionSiteOutput> emit_hyper_connection_site(
    ::shelf::models::Emitter& em,
    const HyperConnectionSiteGeometry& geometry,
    const HyperConnectionSiteWeights& weights,
    const HyperConnectionSiteIndices& indices,
    RT::ValueId hyper,
    RT::ValueId sublayer,
    bool with_inject,
    const char* debug_prefix);

}
}
