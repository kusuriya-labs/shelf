#pragma once

#include <cstddef>
#include <cstdint>

namespace shelf {
namespace runtime {
namespace mtp {

struct MtpDraftGeometry {
    std::size_t hidden_size = 0;
    std::size_t vocab_size = 0;
    std::uint32_t num_hidden_layers = 1;
    std::uint32_t num_key_value_heads = 0;
    std::uint32_t attention_head_dim = 0;
    std::uint32_t linear_num_key_heads = 0;
    std::uint32_t linear_num_value_heads = 0;
    std::uint32_t linear_key_head_dim = 0;
    std::uint32_t linear_value_head_dim = 0;
    std::uint32_t linear_conv_kernel_dim = 0;
    float rope_theta = 10000000.0f;
    float partial_rotary_factor = 0.25f;
};

}  // namespace mtp
}  // namespace runtime
}  // namespace shelf
