#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/models/mistral5/graph.h>
#include <shelf/models/mistral5/residency.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::mistral5 {

hipError_t launch_kv_write_fp8(
    const bf16_t* k,
    const bf16_t* v,
    std::uint8_t* kv_cache,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t num_kv_heads,
    hipStream_t stream,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const Mistral5StepDescriptor* step_desc = nullptr,
    const Mistral5BatchDescriptor* batch_desc = nullptr,
    const std::int32_t* page_table = nullptr,
    std::uint32_t max_local_pages = 0u,
    std::uint32_t slot_id = 0u);

hipError_t launch_kv_write_bf16(
    const bf16_t* k,
    const bf16_t* v,
    bf16_t* k_cache,
    bf16_t* v_cache,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const Mistral5StepDescriptor* step_desc = nullptr,
    const Mistral5BatchDescriptor* batch_desc = nullptr,
    const std::int32_t* page_table = nullptr,
    std::uint32_t max_local_pages = 0u,
    std::uint32_t slot_id = 0u);

hipError_t launch_dsa_k_write_fp8(
    const bf16_t* k_normed,
    std::uint8_t* k_cache_fp8,
    float* k_cache_scales,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const Mistral5StepDescriptor* step_desc = nullptr,
    const Mistral5BatchDescriptor* batch_desc = nullptr,
    const std::int32_t* page_table = nullptr,
    std::uint32_t max_local_pages = 0u,
    std::uint32_t slot_id = 0u);

hipError_t launch_dsa_k_write_bf16(
    const bf16_t* k_normed,
    bf16_t* k_cache_bf16,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const Mistral5StepDescriptor* step_desc = nullptr,
    const Mistral5BatchDescriptor* batch_desc = nullptr,
    const std::int32_t* page_table = nullptr,
    std::uint32_t max_local_pages = 0u,
    std::uint32_t slot_id = 0u);

hipError_t launch_dsa_scores(
    const bf16_t* q,
    const bf16_t* weights,
    const std::uint8_t* k_cache_fp8,
    const float* k_cache_scales,
    const bf16_t* k_cache_bf16,
    bool fp8_indexer,
    float* scores,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t total_len,
    std::uint32_t score_stride,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const Mistral5StepDescriptor* step_desc = nullptr,
    const Mistral5BatchDescriptor* batch_desc = nullptr,
    std::uint32_t row_offset = 0u,
    const std::int32_t* page_table = nullptr,
    std::uint32_t max_local_pages = 0u,
    std::uint32_t slot_id = 0u,
    std::uint8_t* q_fp8_scratch = nullptr,
    float* q_wscale_scratch = nullptr);

hipError_t launch_dsa_topk(
    const float* scores,
    std::int32_t* topk_indices,
    std::uint32_t* topk_counts,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t score_stride,
    std::uint32_t topk,
    hipStream_t stream,
    float* topk_scores_out = nullptr,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const Mistral5StepDescriptor* step_desc = nullptr,
    const Mistral5BatchDescriptor* batch_desc = nullptr,
    std::uint32_t row_offset = 0u,
    std::uint32_t* multi_part_hist = nullptr,
    std::uint32_t* multi_state = nullptr,
    std::uint32_t* multi_cand_idx = nullptr,
    std::uint32_t* multi_cand_key = nullptr,
    std::uint32_t multi_cand_cap = 0u,
    int force_multicta_mode = -1);

hipError_t launch_sparse_mqa_attention(
    const bf16_t* q,
    const std::uint8_t* kv_cache_fp8,
    const bf16_t* k_cache_bf16,
    const bf16_t* v_cache_bf16,
    bool fp8_kv_cache,
    const std::int32_t* topk_indices,
    const std::uint32_t* topk_counts,
    bool has_indexer,
    bf16_t* output,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t topk_stride,
    std::uint32_t num_q_heads,
    std::uint32_t num_kv_heads,
    std::uint32_t head_dim,
    hipStream_t stream,
    float* partial_o_f32 = nullptr,
    float* partial_lse_f32 = nullptr,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const Mistral5StepDescriptor* step_desc = nullptr,
    bool split_replicated = false,
    const Mistral5BatchDescriptor* batch_desc = nullptr,
    const std::int32_t* page_table = nullptr,
    std::uint32_t max_local_pages = 0u,
    std::uint32_t slot_id = 0u,
    float* splitk_o = nullptr,
    float* splitk_lse = nullptr,
    std::uint32_t splitk_max_slots = 0u,
    int force_splitk_mode = -1);

hipError_t launch_tp2_local_merge(
    const float* partial_o, const float* partial_lse, bf16_t* output,
    std::uint32_t rows, hipStream_t stream);

}
