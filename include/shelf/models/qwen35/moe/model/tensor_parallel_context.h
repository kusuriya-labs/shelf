#pragma once
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/tensor_parallel_context.h>
#include <shelf/models/qwen35/moe/model/qwen35moe_config.h>

#include <cstdint>

namespace shelf::qwen35::moe {

Result<::shelf::runtime::TensorParallelContext> make_qwen35moe_tensor_parallel_context(
    const Qwen35MoeTextConfig& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    bool vocab_parallel_lm_head = false);

}  // namespace ::shelf::qwen35::moe
