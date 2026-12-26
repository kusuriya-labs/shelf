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

using DynKPolicyConfig = runtime::SpecDynKPolicy;
using DynKPlan = runtime::SpecDynKPlan;

inline std::uint32_t mistral5_draft_k_cap(
    std::uint32_t session_count, std::uint32_t max_batch_rows) noexcept {
    return runtime::spec_draft_k_cap(session_count, max_batch_rows);
}

struct MtpStats {
    std::uint64_t rounds = 0u;
    std::uint64_t draft_tokens = 0u;
    std::uint64_t accepted_tokens = 0u;
    std::uint64_t emitted_tokens = 0u;
    std::uint64_t early_stopped_rounds = 0u;
    std::array<std::uint64_t, kMistral5MaxMtpDepth + 1u> dyn_k_histogram = {};
    std::array<std::uint64_t, kMistral5MaxMtpDepth> pos_drafted = {};
    std::array<std::uint64_t, kMistral5MaxMtpDepth> pos_accepted = {};
    std::uint64_t mtp_src_drafts = 0u;
    std::uint64_t mtp_src_accepted = 0u;
    std::uint64_t ngram_src_drafts = 0u;
    std::uint64_t ngram_src_accepted = 0u;
    std::uint64_t ngram_consulted_rounds = 0u;
    std::uint64_t ngram_hit_rounds = 0u;
    std::uint64_t ngram_skip_mtp_rounds = 0u;
    std::uint64_t ngram_tail_ext_rounds = 0u;
    std::uint64_t ngram_replace_rounds = 0u;

    double avg_accept_len() const noexcept {
        return rounds > 0u ? static_cast<double>(emitted_tokens) / static_cast<double>(rounds) : 0.0;
    }
    double avg_accepted_drafts() const noexcept {
        return rounds > 0u ? static_cast<double>(accepted_tokens) / static_cast<double>(rounds) : 0.0;
    }
    double accept_rate() const noexcept {
        return draft_tokens > 0u ? static_cast<double>(accepted_tokens) / static_cast<double>(draft_tokens) : 0.0;
    }
    double pos_accept_rate(std::uint32_t pos) const noexcept {
        return pos < kMistral5MaxMtpDepth && pos_drafted[pos] > 0u
            ? static_cast<double>(pos_accepted[pos]) / static_cast<double>(pos_drafted[pos]) : 0.0;
    }
    double mtp_src_accept_rate() const noexcept {
        return mtp_src_drafts > 0u ? static_cast<double>(mtp_src_accepted) / static_cast<double>(mtp_src_drafts) : 0.0;
    }
    double ngram_src_accept_rate() const noexcept {
        return ngram_src_drafts > 0u ? static_cast<double>(ngram_src_accepted) / static_cast<double>(ngram_src_drafts) : 0.0;
    }
    double ngram_hit_rate() const noexcept {
        return ngram_consulted_rounds > 0u ? static_cast<double>(ngram_hit_rounds) / static_cast<double>(ngram_consulted_rounds) : 0.0;
    }
    void record_round(std::uint32_t planned_k, std::uint32_t drafted, std::uint32_t accepted,
                      std::uint32_t emitted, bool early_stopped,
                      std::uint32_t mtp_d = 0u, std::uint32_t mtp_a = 0u,
                      std::uint32_t ng_d = 0u, std::uint32_t ng_a = 0u,
                      bool ng_consulted = false, bool ng_hit = false,
                      bool ng_skip = false, bool ng_tail = false,
                      bool ng_replace = false) noexcept {
        ++rounds; draft_tokens += drafted; accepted_tokens += accepted; emitted_tokens += emitted;
        if (early_stopped) ++early_stopped_rounds;
        if (mtp_d == 0u && ng_d == 0u && drafted > 0u) { mtp_d = drafted; mtp_a = accepted; }
        mtp_src_drafts += mtp_d; mtp_src_accepted += mtp_a;
        ngram_src_drafts += ng_d; ngram_src_accepted += ng_a;
        if (ng_consulted) ++ngram_consulted_rounds;
        if (ng_hit) ++ngram_hit_rounds;
        if (ng_skip) ++ngram_skip_mtp_rounds;
        if (ng_tail) ++ngram_tail_ext_rounds;
        if (ng_replace) ++ngram_replace_rounds;
        ++dyn_k_histogram[planned_k <= kMistral5MaxMtpDepth ? planned_k : kMistral5MaxMtpDepth];
        const std::uint32_t d_lim = drafted <= kMistral5MaxMtpDepth ? drafted : kMistral5MaxMtpDepth;
        const std::uint32_t a_lim = accepted <= d_lim ? accepted : d_lim;
        for (std::uint32_t i = 0u; i < d_lim; ++i) ++pos_drafted[i];
        for (std::uint32_t i = 0u; i < a_lim; ++i) ++pos_accepted[i];
    }
    void reset() noexcept { *this = MtpStats{}; }
};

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
