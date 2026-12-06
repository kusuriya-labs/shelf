#pragma once

#include <cstdint>

namespace shelf {
namespace runtime {

struct TensorParallelContext {
    std::uint32_t tp_size = 1;
    std::uint32_t tp_rank = 0;
    std::uint32_t ep_size = 1;
    std::uint32_t ep_rank = 0;
    bool ep_enabled = false;
    bool axes_overlap = false;
    std::uint32_t local_intermediate_size = 0;
    std::uint32_t local_moe_intermediate_size = 0;
    std::uint32_t expert_tp_size = 1;
    std::uint32_t expert_tp_rank = 0;
    std::uint32_t local_attention_heads = 0;
    std::uint32_t local_key_value_heads = 0;
    std::uint32_t local_gdn_key_heads = 0;
    std::uint32_t local_gdn_value_heads = 0;
    std::uint32_t local_vocab_size = 0;
    bool vocab_parallel_lm_head = false;
    std::uint32_t lm_head_tp_size = 1;
    std::uint32_t lm_head_tp_rank = 0;
    bool lm_head_ep_scope = false;
    std::uint32_t global_num_experts = 0;
    std::uint32_t local_num_experts = 0;
    std::uint32_t expert_begin = 0;
    std::uint32_t local_shared_expert_intermediate_size = 0;
};

}  // namespace runtime
}  // namespace shelf
