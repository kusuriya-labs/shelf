#pragma once

#include <shelf/models/common/qwen_backbone/hyper_connection/lowering.h>

namespace shelf {
namespace qwen4 {
namespace exp {

// The gated-residual site is the same in every Qwen4 checkpoint. The Qwen4Exp names stay
// as aliases so the existing call sites read the same as before.
using HyperConnectionSiteGeometry = ::shelf::qwen_backbone::HyperConnectionSiteGeometry;
using HyperConnectionSiteWeights = ::shelf::qwen_backbone::HyperConnectionSiteWeights;
using HyperConnectionSiteIndices = ::shelf::qwen_backbone::HyperConnectionSiteIndices;
using HyperConnectionMixOutput = ::shelf::qwen_backbone::HyperConnectionMixOutput;
using HyperConnectionSiteOutput = ::shelf::qwen_backbone::HyperConnectionSiteOutput;

using ::shelf::qwen_backbone::emit_hyper_connection_apply;
using ::shelf::qwen_backbone::emit_hyper_connection_mix;
using ::shelf::qwen_backbone::emit_hyper_connection_site;

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
