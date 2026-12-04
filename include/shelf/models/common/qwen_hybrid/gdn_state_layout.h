#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/runtime/parallel/stage_range.h>

#include <cstdint>

namespace shelf {
namespace qwen_hybrid {

using ::shelf::runtime::PipelineStage;

inline std::uint32_t stage_layer_count(const QwenHybridConfig& config,
                                       const PipelineStage& stage) {
    if (!stage.enabled) return static_cast<std::uint32_t>(config.num_hidden_layers);
    return stage.layers.layer_count();
}

inline std::uint32_t stage_gdn_layers(const QwenHybridConfig& config,
                                      const PipelineStage& stage) {
    if (!stage.enabled) {
        return static_cast<std::uint32_t>(count_layer_topology(config).gdn_layers);
    }
    std::uint32_t count = 0;
    for (std::uint32_t l = stage.layers.layer_lo; l < stage.layers.layer_hi; ++l) {
        if (layer_is_gdn(config, l)) ++count;
    }
    return count;
}

inline std::uint32_t stage_attention_layers(const QwenHybridConfig& config,
                                            const PipelineStage& stage) {
    if (!stage.enabled) {
        return static_cast<std::uint32_t>(count_layer_topology(config).attention_layers);
    }
    std::uint32_t count = 0;
    for (std::uint32_t l = stage.layers.layer_lo; l < stage.layers.layer_hi; ++l) {
        if (!layer_is_gdn(config, l)) ++count;
    }
    return count;
}

inline ::shelf::state::GdnStatePoolLayout make_gdn_state_layout(
    const QwenHybridConfig& config) {
    const std::uint32_t kh = config.linear_num_key_heads != 0
        ? static_cast<std::uint32_t>(config.linear_num_key_heads) : 16u;
    const std::uint32_t vh = config.linear_num_value_heads != 0
        ? static_cast<std::uint32_t>(config.linear_num_value_heads) : 16u;
    const std::uint32_t khd = config.linear_key_head_dim != 0
        ? static_cast<std::uint32_t>(config.linear_key_head_dim) : 128u;
    const std::uint32_t vhd = config.linear_value_head_dim != 0
        ? static_cast<std::uint32_t>(config.linear_value_head_dim) : 128u;
    const std::uint32_t kern = config.linear_conv_kernel_dim != 0
        ? static_cast<std::uint32_t>(config.linear_conv_kernel_dim) : 4u;
    const std::uint32_t gdn_layers = static_cast<std::uint32_t>(
        count_layer_topology(config).gdn_layers);
    return ::shelf::state::GdnStatePoolLayout::make(
        gdn_layers == 0u ? 1u : gdn_layers,
        2u * kh * khd + vh * vhd, kern - 1u, vh, khd, vhd);
}

inline ::shelf::state::GdnStatePoolLayout make_gdn_state_layout_local(
    const QwenHybridConfig& config, std::uint32_t gdn_layers,
    std::uint32_t local_key_heads, std::uint32_t local_value_heads) {
    const std::uint32_t khd = config.linear_key_head_dim != 0
        ? static_cast<std::uint32_t>(config.linear_key_head_dim) : 128u;
    const std::uint32_t vhd = config.linear_value_head_dim != 0
        ? static_cast<std::uint32_t>(config.linear_value_head_dim) : 128u;
    const std::uint32_t kern = config.linear_conv_kernel_dim != 0
        ? static_cast<std::uint32_t>(config.linear_conv_kernel_dim) : 4u;
    return ::shelf::state::GdnStatePoolLayout::make(
        gdn_layers == 0u ? 1u : gdn_layers,
        2u * local_key_heads * khd + local_value_heads * vhd, kern - 1u,
        local_value_heads, khd, vhd);
}

inline Result<::shelf::state::GdnStatePoolLayout> make_gdn_state_layout_stage(
    const QwenHybridConfig& config, const PipelineStage& stage, std::uint32_t tp_size) {
    if (tp_size == 0) {
        return Status::invalid_argument("tp_size must be at least 1", __FILE__, __LINE__);
    }
    const std::uint32_t kh = config.linear_num_key_heads != 0
        ? static_cast<std::uint32_t>(config.linear_num_key_heads) : 16u;
    const std::uint32_t vh = config.linear_num_value_heads != 0
        ? static_cast<std::uint32_t>(config.linear_num_value_heads) : 16u;
    if ((kh % tp_size) != 0 || (vh % tp_size) != 0) {
        return Status::unsupported(
            "tp requires GDN head counts divisible by tp_size", __FILE__, __LINE__);
    }
    return make_gdn_state_layout_local(config, stage_gdn_layers(config, stage),
                                       kh / tp_size, vh / tp_size);
}

inline Result<::shelf::state::GdnStatePoolLayout> make_gdn_state_layout_tp(
    const QwenHybridConfig& config, std::uint32_t tp_size) {
    if (tp_size == 0) {
        return Status::invalid_argument("tp_size must be at least 1", __FILE__, __LINE__);
    }
    const ::shelf::state::GdnStatePoolLayout global = make_gdn_state_layout(config);
    if (tp_size == 1) return global;
    const std::uint32_t kh = config.linear_num_key_heads != 0
        ? static_cast<std::uint32_t>(config.linear_num_key_heads) : 16u;
    const std::uint32_t vh = config.linear_num_value_heads != 0
        ? static_cast<std::uint32_t>(config.linear_num_value_heads) : 16u;
    if ((kh % tp_size) != 0 || (vh % tp_size) != 0) {
        return Status::unsupported(
            "tp requires GDN head counts divisible by tp_size", __FILE__, __LINE__);
    }
    return ::shelf::state::GdnStatePoolLayout::make(
        global.num_gdn_states,
        2u * (kh / tp_size) * global.head_k + (vh / tp_size) * global.head_v,
        global.conv_history, vh / tp_size, global.head_k, global.head_v);
}

}  // namespace qwen_hybrid
}  // namespace shelf
