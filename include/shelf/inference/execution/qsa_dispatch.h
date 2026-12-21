#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/kernels/arch/qsa/qsa.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace shelf::execution {

struct HostExecutionContext;

Status direct_qsa_rope(
    const ::shelf::bf16_t* input,
    uint32_t input_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float theta,
    float position_scale,
    const HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_qsa_key_cache(
    const ::shelf::bf16_t* raw_keys,
    uint32_t raw_key_stride,
    const ::shelf::bf16_t* norm_weight,
    uint32_t norm_weight_elements,
    uint32_t state_index,
    uint32_t compress_ratio,
    uint32_t max_blocks,
    uint32_t rotary_dim,
    float theta,
    float position_scale,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<bool> direct_qsa_decode_prep(
    const ::shelf::bf16_t* q_in,
    uint32_t q_in_stride,
    const ::shelf::bf16_t* q_norm_weight,
    float q_norm_eps,
    ::shelf::bf16_t* q_out,
    uint32_t q_out_stride,
    const ::shelf::bf16_t* raw_keys,
    uint32_t raw_key_stride,
    const ::shelf::bf16_t* k_norm_weight,
    uint32_t k_norm_weight_elements,
    uint32_t state_index,
    uint32_t compress_ratio,
    uint32_t max_blocks,
    uint32_t heads,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float theta,
    float position_scale,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_qsa_select(
    const ::shelf::bf16_t* q,
    uint32_t q_stride,
    uint8_t* block_mask,
    uint32_t mask_row_bytes,
    uint32_t mask_feature_bytes,
    uint32_t state_index,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t blocks,
    uint32_t compress_ratio,
    uint32_t top_k,
    float scale,
    HostExecutionContext& ctx,
    hipStream_t stream);

struct QsaTwoStageGraphKey {
    kernel::QsaTwoStageConfig config{};
    bool all_prefixes_long = false;
    bool operator==(const QsaTwoStageGraphKey&) const noexcept = default;
};

QsaTwoStageGraphKey qsa_two_stage_graph_key(const HostExecutionContext& ctx) noexcept;

inline uint32_t qsa_active_block_limit(uint32_t pool_blocks,
                                       uint32_t compress_ratio,
                                       uint32_t max_visible_tokens,
                                       bool bucket_to_window) noexcept {
    if (pool_blocks == 0u || compress_ratio == 0u || max_visible_tokens == 0u)
        return pool_blocks;
    const uint32_t vis_blocks = std::max<uint32_t>(
        1u, (max_visible_tokens + compress_ratio - 1u) / compress_ratio);
    if (!bucket_to_window)
        return std::min(pool_blocks, vis_blocks);
    constexpr uint32_t kWin = ::shelf::kernel::kQsaScoreBlockTile;
    const uint32_t bucket = ((vis_blocks + kWin - 1u) / kWin) * kWin;
    return std::min(pool_blocks, bucket);
}

inline uint32_t qsa_active_window_count(uint32_t pool_blocks,
                                        uint32_t compress_ratio,
                                        uint32_t max_visible_tokens) noexcept {
    if (max_visible_tokens == 0u) return 0u;
    const uint32_t effective_compress = compress_ratio != 0u ? compress_ratio : 4u;
    const uint32_t vis_blocks = std::max<uint32_t>(
        1u, (max_visible_tokens + effective_compress - 1u) / effective_compress);
    const uint32_t limit = pool_blocks != 0u
        ? qsa_active_block_limit(pool_blocks, effective_compress, max_visible_tokens, true)
        : vis_blocks;
    constexpr uint32_t kWin = ::shelf::kernel::kQsaScoreBlockTile;
    return (limit + kWin - 1u) / kWin;
}

Result<OptimizedLaunchResult> try_launch_qsa_key_cache(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_qsa_decode_prep(
    const ::shelf::runtime::Program& program,
    size_t index,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_qsa_select(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

Result<OptimizedLaunchResult> try_launch_qsa_rope(
    const ::shelf::runtime::Program& program,
    const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx,
    hipStream_t stream);

}  // namespace shelf::execution
