#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/models/mistral5/state/graph.h>
#include <shelf/models/mistral5/state/residency.h>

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

hipError_t launch_kv_write_rotg4(
    const bf16_t* k,
    const bf16_t* v,
    std::uint8_t* k_cache,
    std::uint8_t* v_cache,
    std::uint16_t* k_sink,
    std::uint16_t* v_sink,
    kernel::RotG4KVCacheFormat format,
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
    float* q_wscale_scratch = nullptr,
    std::uint32_t slot_count = 0u,
    std::uint32_t physical_pages = 0u);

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

inline constexpr std::uint32_t kDsaDosaAnchorA = 2048u;
inline constexpr std::uint32_t kDsaDosaAnchorB = 2048u;
inline constexpr std::uint32_t kDsaDosaSeedTotal = kDsaDosaAnchorA + kDsaDosaAnchorB;
inline constexpr std::uint32_t kDsaDosaMinLocalLen = 4096u;
inline constexpr std::uint32_t kDsaDosaAutoLocalLenGate = 6144u;
inline constexpr std::uint32_t kDsaDosaCountStride = 16u;
inline constexpr std::uint32_t kDsaDosaMaxWaveLenCap = 28672u;

struct DsaDosaWave {
    std::uint32_t start = 0u;
    std::uint32_t end = 0u;
};

struct DsaDosaWavePlan {
    static constexpr std::uint32_t kMaxWaves = 64u;
    std::uint32_t recent_start = 0u;
    std::uint32_t num_waves = 0u;
    DsaDosaWave waves[kMaxWaves]{};
};

struct DsaDosaBatchPlan {
    bool eligible = false;
    std::uint32_t batch_rows = 0u;
    std::uint32_t cand_cap = 0u;
    std::uint32_t header_words = 0u;
    std::uint32_t max_wave_len = 0u;
};

// Dual-anchor backward wave schedule:
//   Wave 0 (Seed): [0, 2048) U [local_total - 2048, local_total)
//     - [0, 2048) captures attention sinks and saturates lowest-index 0.0 ties.
//     - [local_total - 2048, local_total) anchors the query's own local document
//       so NoPE models immediately establish a tight threshold tau.
//   Waves 1..W: partition the remaining gap [2048, local_total - 2048) backward
//   from recent_start down to 2048, with every wave bounded by <= max_wave_len
//   (<= cand_cap - topk) so buffer overflow is mathematically impossible.
inline DsaDosaWavePlan dsa_dosa_make_wave_plan(
    std::uint32_t local_total,
    std::uint32_t max_wave_len = kDsaDosaMaxWaveLenCap) noexcept {
    DsaDosaWavePlan plan{};
    if (local_total <= kDsaDosaSeedTotal || max_wave_len == 0u) {
        plan.recent_start = local_total >= kDsaDosaAnchorB ? (local_total - kDsaDosaAnchorB) : 0u;
        return plan;
    }
    plan.recent_start = local_total - kDsaDosaAnchorB;
    std::uint32_t hi = plan.recent_start;
    const std::uint32_t cap = max_wave_len < kDsaDosaMaxWaveLenCap ? max_wave_len : kDsaDosaMaxWaveLenCap;
    const std::uint32_t first_single_cap = cap < 16384u ? cap : 16384u;
    const std::uint32_t w1_len = cap < 8192u ? cap : 8192u;
    const std::uint32_t w2_len = cap < 24576u ? cap : 24576u;

    if (hi - kDsaDosaAnchorA <= first_single_cap) {
        plan.waves[plan.num_waves++] = DsaDosaWave{kDsaDosaAnchorA, hi};
        return plan;
    }
    {
        const std::uint32_t lo = hi - w1_len;
        plan.waves[plan.num_waves++] = DsaDosaWave{lo, hi};
        hi = lo;
    }
    if (hi > kDsaDosaAnchorA && plan.num_waves < DsaDosaWavePlan::kMaxWaves) {
        const std::uint32_t rem = hi - kDsaDosaAnchorA;
        const std::uint32_t take = (rem <= cap) ? rem : w2_len;
        const std::uint32_t lo = hi - take;
        plan.waves[plan.num_waves++] = DsaDosaWave{lo, hi};
        hi = lo;
    }
    while (hi > kDsaDosaAnchorA && plan.num_waves < DsaDosaWavePlan::kMaxWaves) {
        const std::uint32_t rem = hi - kDsaDosaAnchorA;
        const std::uint32_t take = rem < cap ? rem : cap;
        const std::uint32_t lo = hi - take;
        plan.waves[plan.num_waves++] = DsaDosaWave{lo, hi};
        hi = lo;
    }
    return plan;
}

DsaDosaBatchPlan plan_dsa_dosa_batch(
    std::size_t workspace_floats,
    std::uint32_t rows,
    std::uint32_t base_pos,
    std::uint32_t total_len,
    std::uint32_t topk,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    bool fp8_indexer,
    bool has_q_fp8_scratch,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    int force_dosa_mode = -1) noexcept;

// Fused lossless DoSA indexer: exact seed-threshold certificate + in-register
// exact-score filtering + sparse candidate writeback + compact exact Top-K
// (with exact lowest-index tie-breaking and zero-sync overflow recovery).
hipError_t launch_dsa_scores_and_topk_dosa(
    const bf16_t* q,
    const bf16_t* weights,
    const std::uint8_t* k_cache_fp8,
    const float* k_cache_scales,
    const bf16_t* k_cache_bf16,
    bool fp8_indexer,
    float* workspace_f32,
    std::size_t workspace_floats,
    std::int32_t* topk_indices,
    std::uint32_t* topk_counts,
    float* topk_scores_out,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t total_len,
    std::uint32_t topk,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    hipStream_t stream,
    std::uint32_t dcp_rank = 0u,
    std::uint32_t dcp_world = 1u,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const std::int32_t* page_table = nullptr,
    std::uint32_t max_local_pages = 0u,
    std::uint32_t slot_id = 0u,
    std::uint8_t* q_fp8_scratch = nullptr,
    float* q_wscale_scratch = nullptr,
    std::uint32_t slot_count = 0u,
    std::uint32_t physical_pages = 0u,
    int force_dosa_mode = -1,
    std::uint64_t* diag_stats = nullptr);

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

hipError_t launch_sparse_mqa_attention_rotg4(
    const bf16_t* q,
    const std::uint8_t* k_cache,
    const std::uint8_t* v_cache,
    const std::uint16_t* k_sink,
    const std::uint16_t* v_sink,
    kernel::RotG4KVCacheFormat format,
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
