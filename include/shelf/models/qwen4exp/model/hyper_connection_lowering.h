#pragma once

#include <shelf/models/common/qwen4_hybrid/hyper_connection_lowering.h>

namespace shelf {
namespace qwen4exp {

// The gated-residual site is the same in every Qwen4 checkpoint. The Qwen4Exp names stay
// as aliases so the existing call sites read the same as before.
using HyperConnectionSiteGeometry = ::shelf::qwen4_hybrid::HyperConnectionSiteGeometry;
using HyperConnectionSiteWeights = ::shelf::qwen4_hybrid::HyperConnectionSiteWeights;
using HyperConnectionSiteIndices = ::shelf::qwen4_hybrid::HyperConnectionSiteIndices;
using HyperConnectionMixOutput = ::shelf::qwen4_hybrid::HyperConnectionMixOutput;
using HyperConnectionSiteOutput = ::shelf::qwen4_hybrid::HyperConnectionSiteOutput;

using ::shelf::qwen4_hybrid::emit_hyper_connection_apply;
using ::shelf::qwen4_hybrid::emit_hyper_connection_mix;
using ::shelf::qwen4_hybrid::emit_hyper_connection_site;

}  // namespace qwen4exp
}  // namespace shelf
