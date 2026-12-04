#pragma once
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/runtime/parallel/tensor_parallel_context.h>

#include <cstdint>

namespace shelf {
namespace qwen_hybrid {

Result<::shelf::runtime::TensorParallelContext> make_qwen_hybrid_tensor_parallel_context(
    const QwenHybridConfig& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    bool vocab_parallel_lm_head = true);

}  // namespace qwen_hybrid
}  // namespace shelf
