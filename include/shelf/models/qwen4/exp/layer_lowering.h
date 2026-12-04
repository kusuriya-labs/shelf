#pragma once

#include <shelf/models/qwen4/model/layer_lowering.h>
#include <shelf/models/qwen4/exp/weights.h>

namespace shelf {
namespace qwen4exp {

using Qwen4ExpLayerLowering = ::shelf::qwen4::Qwen4LayerLowering;

using ::shelf::qwen4::emit_qwen4_layer;

inline Result<::shelf::runtime::ValueId> emit_qwen4exp_layer(
    ::shelf::models::Emitter& em, const Qwen4ExpLayerLowering& layer,
    ::shelf::runtime::ValueId hyper, const char* debug_prefix) {
    return emit_qwen4_layer(em, layer, hyper, debug_prefix);
}

}  // namespace qwen4exp
}  // namespace shelf
