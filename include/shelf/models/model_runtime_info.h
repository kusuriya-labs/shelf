#pragma once

#include <shelf/inference/scheduling/stop_tokens.h>

#include <cstdint>

namespace shelf::models {

struct ModelRuntimeInfo {
    std::uint32_t vocab_size = 0u;
    std::uint32_t hidden_size = 0u;
    std::uint32_t num_layers = 0u;
    std::uint32_t num_full_attention_layers = 0u;
    std::uint32_t max_position_embeddings = 0u;
    std::uint32_t num_attention_heads = 0u;
    std::uint32_t num_kv_heads = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t page_size = 16u;
    std::uint32_t mtp_num_heads = 0u;
    scheduling::StopTokens stop_tokens{};
    bool supports_prefix_cache = true;
    bool supports_hip_graph = false;
    bool has_recurrent_state = false;
};

}
