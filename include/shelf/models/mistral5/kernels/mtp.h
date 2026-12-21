#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/state/graph.h>
#include <shelf/components/spec/spec_dyn_k.h>
#include <shelf/components/spec/spec_stats.h>
#include <shelf/components/spec/speculative_budget.h>

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::mistral5 {

using MtpStats = runtime::SpecRoundStats<kMistral5MaxMtpDepth>;
using DynKPolicyConfig = runtime::SpecDynKPolicy;
using DynKPlan = runtime::SpecDynKPlan;

inline std::uint32_t mistral5_draft_k_cap(
    std::uint32_t session_count, std::uint32_t max_batch_rows) noexcept {
    return runtime::spec_draft_k_cap(session_count, max_batch_rows);
}

inline DynKPlan plan_mistral5_dyn_k(
    std::span<const runtime::SpecSessionBudgetState> sessions,
    const DynKPolicyConfig& policy,
    std::uint32_t max_batch_rows = kMistral5MaxBatchRows) {
    return runtime::plan_session_dyn_k(
        sessions, policy, max_batch_rows, kMistral5MaxBatchRows,
        kMistral5MaxMtpDepth, runtime::SpecEngineKind::Mtp);
}

using runtime::should_early_stop_draft_margin;
using runtime::merge_tp_top2;

// Fused MTP input preparation:
//   e = use_megatron_norm ? RMSNorm(embed(tok), norm_e, eps) : embed(tok)
//   h = use_megatron_norm ? RMSNorm(h_prev, norm_h, eps) : h_prev
//   concat_out[r, 0..dim-1] = e, concat_out[r, dim..2*dim-1] = h
hipError_t launch_mtp_embed_rmsnorm_concat_bf16(
    const bf16_t* tok_embeddings,
    const std::int32_t* token_ids,
    const bf16_t* h_prev,
    const bf16_t* norm_e_weight,
    const bf16_t* norm_h_weight,
    bf16_t* concat_out,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    bool use_megatron_norm,
    hipStream_t stream);

hipError_t launch_mtp_embed_rmsnorm_concat_int8_w32(
    const std::int8_t* embed_codes,
    const fp16_t* embed_scales,
    const std::int32_t* token_ids,
    const bf16_t* h_prev,
    const bf16_t* norm_e_weight,
    const bf16_t* norm_h_weight,
    bf16_t* concat_out,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    bool use_megatron_norm,
    hipStream_t stream);

// Fused single-residual sum + RMSNorm for MTP layer:
//   sum = a + b (+ c if c != nullptr)
//   if (residual_out != nullptr) residual_out = bf16(sum)
//   norm_out = bf16(RMSNorm(bf16(sum), norm_weight, eps))
hipError_t launch_mtp_add_rmsnorm_bf16(
    const bf16_t* a,
    const bf16_t* b,
    const bf16_t* c,
    const bf16_t* norm_weight,
    bf16_t* residual_out,
    bf16_t* norm_out,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    hipStream_t stream);

// Exact deterministic top-2 (val0, id0, val1, id1) per row over local vocab shard.
hipError_t launch_top2_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    hipStream_t stream,
    void* scratch = nullptr,
    std::size_t scratch_bytes = 0u,
    bool validate_finite = true);

hipError_t launch_mtp_gather_rows_bf16(
    const bf16_t* src,
    const std::uint32_t* row_indices,
    bf16_t* dst,
    std::uint32_t num_lanes,
    std::uint32_t dim,
    hipStream_t stream);

hipError_t launch_mtp_gather_tail_rows_bf16(
    const bf16_t* src,
    bf16_t* dst,
    std::uint32_t num_rows,
    std::uint32_t first_row,
    std::uint32_t dim,
    hipStream_t stream);

hipError_t launch_mtp_scatter_rows_bf16(
    const bf16_t* src,
    const std::uint32_t* row_indices,
    std::uint32_t first_row,
    bf16_t* dst,
    std::uint32_t num_rows,
    std::uint32_t dim,
    hipStream_t stream);

hipError_t launch_mtp_make_proposal_desc(
    const Mistral5BatchDescriptor* src_batch,
    const std::int32_t* token_ids,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t num_lanes,
    std::uint32_t slot_id,
    Mistral5BatchDescriptor* dst,
    hipStream_t stream,
    const Mistral5StepDescriptor* step_desc = nullptr);

hipError_t launch_mtp_gather_slot_prev_hidden_bf16(
    const bf16_t* slot_prev_hidden,
    const Mistral5BatchDescriptor* batch_desc,
    bf16_t* dst,
    std::uint32_t num_lanes,
    std::uint32_t dim,
    hipStream_t stream);

hipError_t launch_mtp_scatter_slot_prev_hidden_bf16(
    const bf16_t* src,
    const std::uint32_t* lane_slots,
    const std::uint32_t* lane_row_starts,
    const std::uint32_t* lane_keep_counts,
    bf16_t* slot_prev_hidden,
    std::uint32_t num_lanes,
    std::uint32_t dim,
    hipStream_t stream);

}  // namespace shelf::mistral5
