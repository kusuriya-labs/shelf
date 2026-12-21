#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/runtime/tp/tensor_parallel_context.h>

#include <cstdint>

namespace shelf::qwen4 {

Result<::shelf::runtime::TensorParallelContext> make_qwen4_tensor_parallel_context(
    const Qwen4TextConfig& config,
    std::uint32_t tp_size,
    std::uint32_t tp_rank,
    bool vocab_parallel_lm_head = true);

}
