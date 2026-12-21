#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/models/mistral5/state/residency.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::mistral5 {

hipError_t launch_embed_replicate(
    const bf16_t* tok_embeddings,
    const std::int32_t* token_ids,
    float* residual_streams,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    hipStream_t stream);

hipError_t launch_embed_int8_w32_replicate(
    const std::int8_t* codes,
    const fp16_t* scales,
    const std::int32_t* token_ids,
    float* residual_streams,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    hipStream_t stream);

hipError_t launch_wr_read_rms(
    const float* residual_streams,
    const float* read_logit,
    const bf16_t* norm_weight,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps,
    hipStream_t stream);

hipError_t launch_wr_write(
    float* residual_streams,
    const bf16_t* update,
    const bf16_t* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    hipStream_t stream);

// S3-A1: Single-pass LDS-fused WideResidual Write(R, update [+ extra_update])
// + Read1 + RMSNorm (+ optional Read2 + RMSNorm for Shortcut MoE).
// If `update == nullptr`, skips the write and performs fused single/dual Read + RMSNorm.
hipError_t launch_wr_write_fused_read_rms(
    float* residual_streams,
    const bf16_t* update,
    const bf16_t* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read1_logit,
    const bf16_t* norm1_weight,
    bf16_t* read1_out,
    const float* read2_logit,
    const bf16_t* norm2_weight,
    bf16_t* read2_out,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps,
    hipStream_t stream,
    const bf16_t* peer_update = nullptr);

hipError_t launch_rmsnorm_bf16(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    hipStream_t stream);

hipError_t launch_layernorm_bf16(
    const bf16_t* input,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    hipStream_t stream);

hipError_t launch_clamped_relu2_bf16(
    const bf16_t* input,
    bf16_t* output,
    std::uint64_t num_elements,
    float clamp_scale,
    hipStream_t stream);

hipError_t launch_add_bf16(
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* output,
    std::uint64_t num_elements,
    hipStream_t stream);

hipError_t launch_bf16_linear(
    const bf16_t* weight,
    const bf16_t* input,
    void* output,
    bool output_f32,
    std::uint32_t rows,
    std::uint32_t out_features,
    std::uint32_t in_features,
    hipStream_t stream);

hipError_t launch_linear_matrix(
    const DeviceMatrix& mat,
    const bf16_t* input,
    void* output,
    bool output_f32,
    std::uint32_t rows,
    RankWorkspace& ws,
    hipStream_t stream,
    bool batched_target = false);

hipError_t launch_argmax_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    hipStream_t stream,
    void* scratch = nullptr,
    std::size_t scratch_bytes = 0u);

inline constexpr std::uint32_t kMistral5GpuGumbelMaxRows = kMistral5MaxBatchRows;
inline constexpr std::uint32_t kMistral5TopPCandCap = 256u;

struct RowMaxFirstStatus {
    float max_val;
    std::int32_t first_id;
    std::int32_t status;
};

struct TopPCandidate {
    float logit;
    std::int32_t id;
};

struct TopPCollectSummary {
    double z_total;
    double cand_mass;
    std::uint32_t cand_count;
    std::uint32_t finite_count;
};

struct alignas(16) TopPRowCollectOut {
    TopPCollectSummary summary;
    TopPCandidate cands[kMistral5TopPCandCap];
};

struct TopPCollectBatchParams {
    float lmax[kMistral5GpuGumbelMaxRows];
    float temperature[kMistral5GpuGumbelMaxRows];
    float delta_cap[kMistral5GpuGumbelMaxRows];
};

struct TopPRadixValBatchParams {
    std::uint32_t row_map[kMistral5GpuGumbelMaxRows];
    float lmax[kMistral5GpuGumbelMaxRows];
    float temperature[kMistral5GpuGumbelMaxRows];
    std::uint32_t val_prefix[kMistral5GpuGumbelMaxRows];
    std::uint32_t pass;
};

struct TopPRadixValHist {
    double mass[16];
    std::uint32_t cnt[16];
    std::uint32_t min_key[16];
    std::uint32_t max_key[16];
};

struct TopPRadixIdBatchParams {
    std::uint32_t row_map[kMistral5GpuGumbelMaxRows];
    std::uint32_t val_prefix[kMistral5GpuGumbelMaxRows];
    std::uint32_t id_prefix[kMistral5GpuGumbelMaxRows];
    std::uint32_t pass;
};

struct TopPCutoffSampleBatchParams {
    std::uint32_t row_map[kMistral5GpuGumbelMaxRows];
    float lmax[kMistral5GpuGumbelMaxRows];
    std::int32_t first_id[kMistral5GpuGumbelMaxRows];
    std::uint32_t val_prefix[kMistral5GpuGumbelMaxRows];
    std::uint32_t id_prefix[kMistral5GpuGumbelMaxRows];
    float temperature[kMistral5GpuGumbelMaxRows];
    float min_delta[kMistral5GpuGumbelMaxRows];
    std::uint64_t seed[kMistral5GpuGumbelMaxRows];
    std::uint64_t sample_index[kMistral5GpuGumbelMaxRows];
};

struct GumbelCoupledBatchParams {
    float lmax[kMistral5GpuGumbelMaxRows];
    float temperature[kMistral5GpuGumbelMaxRows];
    float min_delta[kMistral5GpuGumbelMaxRows];
    std::uint64_t seed[kMistral5GpuGumbelMaxRows];
    std::uint64_t sample_index[kMistral5GpuGumbelMaxRows];
};

struct TopPSamplingBatchParams {
    float lmax[kMistral5GpuGumbelMaxRows];
    std::int32_t first_id[kMistral5GpuGumbelMaxRows];
    float temperature[kMistral5GpuGumbelMaxRows];
    float top_p[kMistral5GpuGumbelMaxRows];
    float min_p[kMistral5GpuGumbelMaxRows];
    std::uint64_t seed[kMistral5GpuGumbelMaxRows];
    std::uint64_t sample_index[kMistral5GpuGumbelMaxRows];
};

hipError_t launch_row_max_validate_f32(
    const float* logits,
    float* out_max,
    std::int32_t* out_status,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    hipStream_t stream,
    void* scratch = nullptr,
    std::size_t scratch_bytes = 0u);

hipError_t launch_row_max_first_validate_f32(
    const float* logits,
    RowMaxFirstStatus* out_rows,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    hipStream_t stream,
    void* scratch = nullptr,
    std::size_t scratch_bytes = 0u);

hipError_t launch_top_p_collect_f32(
    const float* logits,
    TopPRowCollectOut* out_rows,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    const TopPCollectBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes);

hipError_t launch_top_p_radix_val_hist_f32(
    const float* logits,
    TopPRadixValHist* out_hists,
    std::uint32_t active_rows,
    std::uint32_t local_vocab,
    const TopPRadixValBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes);

hipError_t launch_top_p_radix_id_hist_f32(
    const float* logits,
    std::uint32_t* out_counts_256,
    std::uint32_t active_rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    const TopPRadixIdBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes);

hipError_t launch_top_p_sample_cutoff_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t active_rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    const TopPCutoffSampleBatchParams& params,
    hipStream_t stream,
    void* scratch,
    std::size_t scratch_bytes);

hipError_t launch_gumbel_coupled_sample_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    const GumbelCoupledBatchParams& params,
    hipStream_t stream,
    void* scratch = nullptr,
    std::size_t scratch_bytes = 0u);

hipError_t launch_top_p_sample_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t vocab_size,
    const TopPSamplingBatchParams& params,
    hipStream_t stream);

struct Exl3FusedGroupItem {
    const DeviceMatrix* mat = nullptr;
    bf16_t* out = nullptr;
};

hipError_t launch_exl3_fused_decode_group(
    const Exl3FusedGroupItem* items,
    std::uint32_t num_items,
    const bf16_t* input,
    std::uint32_t rows,
    bool apply_clamped_sqrelu,
    float clamp_scale,
    hipStream_t stream,
    float* splitk_yprime = nullptr,
    std::uint32_t* splitk_ctl = nullptr,
    std::size_t splitk_yprime_floats = 0u,
    std::uint32_t splitk_ctl_words = 0u,
    std::int8_t* act_codes = nullptr,
    float* act_scales = nullptr,
    std::size_t act_codes_cap = 0u,
    std::size_t act_scales_cap = 0u);

hipError_t launch_bf16_dual_small_linear(
    const bf16_t* w0,
    std::uint32_t n0,
    bf16_t* out0,
    const bf16_t* w1,
    std::uint32_t n1,
    bf16_t* out1,
    const bf16_t* input,
    std::uint32_t rows,
    std::uint32_t in_features,
    hipStream_t stream);

hipError_t launch_bf16_dual_mixed_linear(
    const bf16_t* w0,
    std::uint32_t n0,
    float* out0_f32,
    const bf16_t* w1,
    std::uint32_t n1,
    bf16_t* out1_bf16,
    const bf16_t* input,
    std::uint32_t rows,
    std::uint32_t in_features,
    hipStream_t stream);

hipError_t launch_lm_head_fused_top2(
    const DeviceMatrix& output_weight,
    const bf16_t* hidden,
    float* scratch_f32,
    std::size_t scratch_floats,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t vocab_offset,
    bool top2_mode,
    hipStream_t stream);

}
