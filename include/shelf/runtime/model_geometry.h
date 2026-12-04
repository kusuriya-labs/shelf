#pragma once

#include <cstddef>
#include <cstdint>

namespace shelf {
namespace runtime {

struct ModelGeometry {
    std::size_t hidden_size = 0;
    std::size_t vocab_size = 0;
    std::uint32_t num_layers = 0;
};

struct KvGeometry {
    std::uint32_t num_attention_layers = 0;
    std::uint32_t kv_heads = 0;
    std::uint32_t head_dim = 0;
};

struct ResolvedRopeGeometry {
    std::uint32_t rotary_dim = 0;
    float legacy_theta = 0.0f;
};

}  // namespace runtime
}  // namespace shelf
