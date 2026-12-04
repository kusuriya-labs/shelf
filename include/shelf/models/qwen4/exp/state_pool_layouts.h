#pragma once

#include <shelf/models/qwen4/model/state_pool_layouts.h>

namespace shelf {
namespace qwen4 {
namespace exp {

// The Qwen4Exp checkpoint builds the same QSA / PLE state pools as every Qwen4 checkpoint.
using Qwen4ExpStatePoolLayouts = ::shelf::qwen4::Qwen4StatePoolLayouts;

inline Qwen4ExpStatePoolLayouts qwen4exp_state_pool_layouts(
    const Qwen4ExpTextConfig& cfg, std::uint32_t max_context_tokens,
    const ::shelf::runtime::PipelineStage& stage = {},
    std::uint32_t extra_attention_layers = 0u) {
    return ::shelf::qwen4::qwen4_state_pool_layouts(cfg, max_context_tokens, stage,
                                                    extra_attention_layers);
}

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
