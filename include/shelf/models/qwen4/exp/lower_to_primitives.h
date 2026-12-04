#pragma once

#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/exp/config.h>
#include <shelf/models/qwen4/exp/weights.h>

namespace shelf {
namespace qwen4 {
namespace exp {

// The Qwen4 lowering is shared by Qwen4Exp and Qwen4-MoE. The Qwen4Exp names stay as aliases
// for the existing call sites.
using Qwen4ExpLowerOptions = ::shelf::qwen4::Qwen4LowerOptions;

using ::shelf::qwen4::lower_qwen4_mtp_to_primitives;
using ::shelf::qwen4::lower_qwen4_to_primitives;

inline Result<::shelf::runtime::LoweredPrimitives> lower_qwen4exp_to_primitives(
    const Qwen4ExpTextConfig& config, const Qwen4ExpRankWeights& weights,
    const Qwen4ExpLowerOptions& options = {}) {
    return lower_qwen4_to_primitives(config, weights, options);
}

inline Result<::shelf::runtime::LoweredPrimitives>
lower_qwen4exp_mtp_to_primitives(const Qwen4ExpTextConfig& config,
                                 const Qwen4ExpRankWeights& weights,
                                 const Qwen4ExpLowerOptions& options = {}) {
    return lower_qwen4_mtp_to_primitives(config, weights, options);
}

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
