#pragma once

#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/runtime/parallel/stage_range.h>

#include <cstdint>

namespace shelf {
namespace qwen4 {

// The QSA and PLE state pools a Qwen4 rank allocates. Every Qwen4 checkpoint has the same
// GDN + QSA + PLE stack, so the layout is computed once from the shared config.
struct Qwen4StatePoolLayouts {
    bool uses_qsa = false;
    bool uses_ple_conv = false;
    ::shelf::state::QsaKeyStatePoolLayout qsa{};
    ::shelf::state::PleConvStatePoolLayout ple_conv{};
};

inline Qwen4StatePoolLayouts qwen4_state_pool_layouts(
    const Qwen4TextConfig& cfg, std::uint32_t max_context_tokens,
    const ::shelf::runtime::PipelineStage& stage = {},
    std::uint32_t extra_attention_layers = 0u) {
    const auto counts = ::shelf::qwen_hybrid::count_layer_topology(cfg);
    std::uint32_t attention_layers = counts.attention_layers + extra_attention_layers;
    std::uint32_t ple_layers = static_cast<std::uint32_t>(cfg.ple.layer_ids.size());
    if (stage.enabled) {
        attention_layers = 0u;
        ple_layers = 0u;
        for (std::uint32_t layer = stage.layer_lo(); layer < stage.layer_hi(); ++layer) {
            if (!::shelf::qwen_hybrid::layer_is_gdn(cfg, layer)) ++attention_layers;
            if (cfg.layer_has_ple(layer)) ++ple_layers;
        }
    }
    Qwen4StatePoolLayouts layouts;
    layouts.uses_qsa = attention_layers != 0u;
    if (layouts.uses_qsa) {
        const std::uint32_t ratio = static_cast<std::uint32_t>(cfg.indexer.compress_ratio);
        const std::uint32_t blocks = (max_context_tokens + ratio - 1u) / ratio;
        layouts.qsa = ::shelf::state::QsaKeyStatePoolLayout::make(
            attention_layers, static_cast<std::uint32_t>(cfg.indexer.head_dim), ratio, blocks);
    }
    layouts.uses_ple_conv = ple_layers != 0u;
    if (layouts.uses_ple_conv) {
        layouts.ple_conv = ::shelf::state::PleConvStatePoolLayout::make(
            ple_layers, static_cast<std::uint32_t>(cfg.hc_count * cfg.hidden_size));
    }
    return layouts;
}

inline std::size_t qwen4_spec_state_extra_bytes(
    const Qwen4TextConfig& cfg, std::uint32_t max_context_tokens, std::size_t spec_rows,
    const ::shelf::runtime::PipelineStage& stage = {}) {
    if (spec_rows == 0u) return 0u;
    const Qwen4StatePoolLayouts layouts =
        qwen4_state_pool_layouts(cfg, max_context_tokens, stage);
    std::size_t extra_bytes = 0u;
    if (layouts.uses_qsa) {
        extra_bytes += static_cast<std::size_t>(layouts.qsa.num_qsa_states) * spec_rows *
            layouts.qsa.compress_ratio * layouts.qsa.head_dim * sizeof(::shelf::bf16_t);
        extra_bytes += static_cast<std::size_t>(layouts.qsa.num_qsa_states) * spec_rows * 2u *
            sizeof(std::uint32_t);
    }
    if (layouts.uses_ple_conv) {
        const std::size_t history_stride =
            (static_cast<std::size_t>(layouts.ple_conv.channels) + 7u) & ~std::size_t{7};
        extra_bytes += static_cast<std::size_t>(layouts.ple_conv.num_ple_states) * spec_rows *
            history_stride * ::shelf::kernel::kPleConvHistory * sizeof(::shelf::bf16_t);
    }
    return extra_bytes;
}

}  // namespace qwen4
}  // namespace shelf
