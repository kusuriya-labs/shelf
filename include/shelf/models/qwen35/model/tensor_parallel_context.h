#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/runtime/tp/tensor_parallel_context.h>

#include <cstdint>

namespace shelf {
namespace qwen35 {

using Qwen35TensorParallelContext = shelf::runtime::TensorParallelContext;

Result<Qwen35TensorParallelContext> make_qwen35_tensor_parallel_context(
    const Qwen35TextConfig& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    bool vocab_parallel_lm_head = true);

}
}
