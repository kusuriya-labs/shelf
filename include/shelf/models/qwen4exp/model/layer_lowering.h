#pragma once

#include <shelf/models/common/qwen4_hybrid/layer_lowering.h>
#include <shelf/models/qwen4exp/weights/qwen4exp_weights.h>

namespace shelf {
namespace qwen4exp {

using Qwen4ExpLayerLowering = ::shelf::qwen4_hybrid::Qwen4LayerLowering;

using ::shelf::qwen4_hybrid::emit_qwen4_layer;

inline Result<::shelf::runtime::ValueId> emit_qwen4exp_layer(
    ::shelf::qwen_hybrid::Emitter& em, const Qwen4ExpLayerLowering& layer,
    ::shelf::runtime::ValueId hyper, const char* debug_prefix) {
    return emit_qwen4_layer(em, layer, hyper, debug_prefix);
}

}  // namespace qwen4exp
}  // namespace shelf
