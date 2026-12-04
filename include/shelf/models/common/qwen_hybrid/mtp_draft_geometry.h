#pragma once

#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/runtime/mtp/draft_geometry.h>

namespace shelf {
namespace qwen_hybrid {

inline ::shelf::runtime::mtp::MtpDraftGeometry make_mtp_draft_geometry(
    const QwenHybridConfig& config) {
    ::shelf::runtime::mtp::MtpDraftGeometry geometry;
    geometry.hidden_size = config.hidden_size;
    geometry.vocab_size = config.vocab_size;
    geometry.num_hidden_layers = 1u;
    geometry.num_key_value_heads = static_cast<std::uint32_t>(config.num_key_value_heads);
    geometry.attention_head_dim = static_cast<std::uint32_t>(config.attention_head_dim);
    geometry.linear_num_key_heads = static_cast<std::uint32_t>(config.linear_num_key_heads);
    geometry.linear_num_value_heads =
        static_cast<std::uint32_t>(config.linear_num_value_heads);
    geometry.linear_key_head_dim = static_cast<std::uint32_t>(config.linear_key_head_dim);
    geometry.linear_value_head_dim =
        static_cast<std::uint32_t>(config.linear_value_head_dim);
    geometry.linear_conv_kernel_dim =
        static_cast<std::uint32_t>(config.linear_conv_kernel_dim);
    geometry.rope_theta = config.rope_theta;
    geometry.partial_rotary_factor = config.partial_rotary_factor;
    return geometry;
}

}  // namespace qwen_hybrid
}  // namespace shelf
