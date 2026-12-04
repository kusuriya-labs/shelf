#pragma once

#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/runtime/executor_footprint.h>

#include <cstddef>
#include <cstdint>

namespace shelf::qwen35 {

// The Qwen35 geometry the shared reserve estimate needs, resolved from the family's config.
// This is the family adapter: the estimate itself is shelf::runtime::executor_reserve_bytes.
inline std::size_t qwen35_executor_reserve_bytes(
    const shelf::qwen_hybrid::QwenHybridConfig& text_config,
    std::size_t ffn_intermediate_size,
    const ::shelf::runtime::ExecutorConfig& config, std::size_t tp_size,
    bool exl3_linear_workspace, bool qsa_workspace = false) noexcept {
    ::shelf::runtime::ModelGeometry geometry;
    geometry.hidden_size = text_config.hidden_size;
    geometry.vocab_size = text_config.vocab_size;
    geometry.num_layers = static_cast<std::uint32_t>(text_config.num_hidden_layers);
    ::shelf::runtime::ResolvedRopeGeometry rope;
    rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(text_config.attention_head_dim) *
        text_config.partial_rotary_factor);
    rope.legacy_theta = text_config.rope_theta;
    ::shelf::runtime::ExecutorConfig resolved = config;
    resolved.rope = rope;
    return ::shelf::runtime::executor_reserve_bytes(
        geometry, ffn_intermediate_size, resolved, tp_size, exl3_linear_workspace,
        qsa_workspace);
}

}  // namespace shelf::qwen35
