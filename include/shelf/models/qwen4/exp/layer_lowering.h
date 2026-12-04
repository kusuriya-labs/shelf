#pragma once

#include <shelf/models/qwen4/moe/moe_lowering.h>
#include <shelf/models/qwen4/exp/weights.h>

namespace shelf {
namespace qwen4 {
namespace exp {

using Qwen4ExpLayerLowering = ::shelf::qwen4::Qwen4MoeLayerLowering;

using ::shelf::qwen4::emit_qwen4_moe_layer;

inline Result<::shelf::runtime::ValueId> emit_qwen4exp_layer(
    ::shelf::models::Emitter& em, const Qwen4ExpLayerLowering& layer,
    ::shelf::runtime::ValueId hyper, const char* debug_prefix) {
    return emit_qwen4_moe_layer(em, layer, hyper, debug_prefix);
}

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
