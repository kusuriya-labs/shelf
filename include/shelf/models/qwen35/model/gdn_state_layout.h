#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/runtime/gdn_state_layout.h>
#include <shelf/runtime/tp/parallel_topology.h>

#include <cstdint>

namespace shelf::qwen35 {

inline ::shelf::state::GdnStatePoolLayout make_qwen35_gdn_state_layout(
    const Qwen35TextConfig& config) {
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

inline ::shelf::state::GdnStatePoolLayout make_qwen35_gdn_state_layout_local(
    const Qwen35TextConfig& config, std::uint32_t gdn_layers,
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

inline Result<::shelf::state::GdnStatePoolLayout> make_qwen35_gdn_state_layout_tp(
    const Qwen35TextConfig& config, std::uint32_t tp_size) {
    if (!::shelf::runtime::is_power_of_two_degree(tp_size)) {
        return Status::unsupported(
            "tp_size must be a power of two (1, 2, 4, 8, ...)", __FILE__, __LINE__);
    }
    const ::shelf::state::GdnStatePoolLayout global = make_qwen35_gdn_state_layout(config);
    if (tp_size == 1u) return global;
    const std::uint32_t kh = config.linear_num_key_heads != 0
        ? static_cast<std::uint32_t>(config.linear_num_key_heads) : 16u;
    const std::uint32_t vh = config.linear_num_value_heads != 0
        ? static_cast<std::uint32_t>(config.linear_num_value_heads) : 16u;
    if ((kh % tp_size) != 0u || (vh % tp_size) != 0u) {
        return Status::unsupported(
            "tp requires GDN head counts divisible by tp_size", __FILE__, __LINE__);
    }
    return ::shelf::state::GdnStatePoolLayout::make(
        global.num_gdn_states,
        2u * (kh / tp_size) * global.head_k + (vh / tp_size) * global.head_v,
        global.conv_history, vh / tp_size, global.head_k, global.head_v);
}

}
