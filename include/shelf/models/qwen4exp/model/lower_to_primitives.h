#pragma once

#include <shelf/models/common/qwen4_hybrid/lower_to_primitives.h>
#include <shelf/models/qwen4exp/model/qwen4exp_config.h>
#include <shelf/models/qwen4exp/weights/qwen4exp_weights.h>

namespace shelf {
namespace qwen4exp {

// The Qwen4 lowering is shared by Qwen4Exp and Qwen4-MoE. The Qwen4Exp names stay as aliases
// for the existing call sites.
using Qwen4ExpLowerOptions = ::shelf::qwen4_hybrid::Qwen4LowerOptions;

using ::shelf::qwen4_hybrid::lower_qwen4_mtp_to_primitives;
using ::shelf::qwen4_hybrid::lower_qwen4_to_primitives;

inline Result<::shelf::qwen_hybrid::HybridLoweredPrimitives> lower_qwen4exp_to_primitives(
    const Qwen4ExpTextConfig& config, const Qwen4ExpRankWeights& weights,
    const Qwen4ExpLowerOptions& options = {}) {
    return lower_qwen4_to_primitives(config, weights, options);
}

inline Result<::shelf::qwen_hybrid::HybridLoweredPrimitives>
lower_qwen4exp_mtp_to_primitives(const Qwen4ExpTextConfig& config,
                                 const Qwen4ExpRankWeights& weights,
                                 const Qwen4ExpLowerOptions& options = {}) {
    return lower_qwen4_mtp_to_primitives(config, weights, options);
}

}  // namespace qwen4exp
}  // namespace shelf
