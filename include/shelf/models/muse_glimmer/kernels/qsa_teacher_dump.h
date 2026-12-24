#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/direct_ops.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::muse_glimmer {

bool muse_qsa_teacher_dump_enabled() noexcept;

Status maybe_dump_muse_qsa_teacher_layer(
    std::uint32_t global_layer_idx,
    std::uint32_t kv_layer,
    const bf16_t* token_hidden,
    const bf16_t* input_layernorm,
    float rms_norm_eps,
    const bf16_t* q_ready,
    std::uint32_t q_row_stride,
    std::uint32_t hidden_size,
    std::uint32_t q_heads,
    std::uint32_t kv_heads,
    std::uint32_t head_dim,
    float sm_scale,
    const ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream);

}
