#pragma once

#include <shelf/core/status.h>
#include <shelf/models/mistral5/state/checkpoint.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/kernels/mtp.h>
#include <shelf/components/sampling/logit_processor.h>

#include <array>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::mistral5::cpu_ref {

struct CpuState {
    std::uint32_t seq_len = 0u;
    std::vector<std::vector<float>> gdp_ssm;
    std::vector<std::vector<float>> gdp_q_conv;
    std::vector<std::vector<float>> gdp_k_conv;
    std::vector<std::vector<float>> gdp_v_conv;
    std::vector<std::vector<float>> mqa_k;
    std::vector<std::vector<float>> mqa_v;
    std::vector<std::vector<float>> dsa_k;
};

float bf16_bits_to_f32(std::uint16_t bits) noexcept;
std::uint16_t f32_to_bf16_bits(float x) noexcept;
float bf16_roundtrip(float x) noexcept;

void wide_residual_read_rms(
    const float* residual_streams,
    const float* read_logit,
    const float* norm_weight,
    float* output,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps);

void wide_residual_write(
    float* residual_streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams);

void wide_residual_write_fused_read_rms(
    float* residual_streams,
    const float* update,
    const float* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read1_logit,
    const float* norm1_weight,
    float* read1_out,
    const float* read2_logit,
    const float* norm2_weight,
    float* read2_out,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps);

void clamped_squared_relu(
    const float* input,
    float* output,
    std::size_t n,
    float clamp_scale);

void router_sigmoid_topk(
    const float* router_logits,
    const float* router_biases,
    std::int32_t* topk_ids,
    float* topk_weights,
    std::uint32_t rows,
    std::uint32_t num_experts,
    std::uint32_t topk,
    float routed_scale,
    RouterBiasSpace bias_space);

void gdp_recurrence_step(
    const float* q,
    const float* k,
    const float* v,
    const float* log_decay,
    const float* beta,
    float* ssm_state,
    float* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder);

void gdp_prefill_wy_chunked_cpu(
    const float* q,
    const float* k,
    const float* v,
    const float* log_decay,
    const float* beta,
    float* ssm_state,
    float* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    std::uint32_t chunk_tokens = 16u);

void dsa_scores_and_topk(
    const float* q,
    const float* weights,
    const float* k_cache,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    std::uint32_t topk,
    std::vector<float>& out_scores,
    std::vector<std::int32_t>& out_topk_indices,
    std::vector<std::uint32_t>& out_topk_counts);

void dsa_dcp_distributed_topk_cpu(
    const float* q,
    const float* weights,
    const std::vector<std::vector<float>>& rank_k_caches,
    std::uint32_t base_pos,
    std::uint32_t rows,
    std::uint32_t n_heads,
    std::uint32_t head_dim,
    std::uint32_t topk,
    std::uint32_t dcp_world,
    std::uint32_t dcp_page_size,
    std::vector<std::vector<std::int32_t>>& out_rank_owned_local_slots,
    std::vector<std::vector<std::uint32_t>>& out_rank_owned_counts,
    std::vector<std::int32_t>* out_global_topk_indices = nullptr,
    std::vector<std::uint32_t>* out_global_topk_counts = nullptr);

void dcp_online_softmax_lse_merge_cpu(
    const std::vector<std::vector<float>>& rank_partial_o,
    const std::vector<std::vector<float>>& rank_partial_lse,
    std::uint32_t rows,
    std::uint32_t full_q_heads,
    std::uint32_t head_dim,
    std::uint32_t dcp_world,
    std::vector<std::vector<float>>& out_rank_local_attn,
    bool bf16_round = true);

void fwht128_cpu(float* v) noexcept;

bool dequantize_exl3_matrix_cpu(
    const HostMatrix& mat,
    std::vector<float>& out);

bool dequantize_exl3_expert_matrix_cpu(
    const Exl3ExpertPlaneHost& plane,
    std::uint32_t expert_id,
    std::vector<float>& out);

bool exl3_linear_cpu(
    const HostMatrix& mat,
    const float* input,
    float* output,
    std::uint32_t rows,
    bool bf16_out);

Result<std::vector<float>> forward_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    std::span<const std::int32_t> token_ids,
    bool simulate_fp8_kv = false,
    bool dcp_enabled = false,
    std::uint32_t dcp_page_size = kDcpPageSize);

// Stage 4: Stateful sharded CPU reference with GDP 4-slot Snapshot Ring,
// O(1) KV/DSA rollback (dcp=0 and dcp=1), and Native MTP (depth=3, single residual, DSA, Shortcut MoE).
struct ShardedCpuState {
    std::uint32_t max_seq_len = 0u;
    std::uint32_t local_max_seq_len = 0u;
    std::uint32_t seq_len = 0u;
    std::uint32_t mtp_seq_len = 0u;
    bool dcp_enabled = false;
    std::uint32_t dcp_world = 1u;
    std::uint32_t dcp_page_size = kDcpPageSize;
    bool simulate_fp8_kv = false;

    // [rank][gdp_layer]
    std::vector<std::vector<std::vector<float>>> gdp_ssm;
    std::vector<std::vector<std::vector<float>>> gdp_q_conv;
    std::vector<std::vector<std::vector<float>>> gdp_k_conv;
    std::vector<std::vector<std::vector<float>>> gdp_v_conv;

    // [rank][gdp_layer][slot 0..3]
    std::vector<std::vector<std::array<std::vector<float>, kGdpSnapshotSlots>>> gdp_ssm_snap;
    std::vector<std::vector<std::array<std::vector<float>, kGdpSnapshotSlots>>> gdp_q_conv_snap;
    std::vector<std::vector<std::array<std::vector<float>, kGdpSnapshotSlots>>> gdp_k_conv_snap;
    std::vector<std::vector<std::array<std::vector<float>, kGdpSnapshotSlots>>> gdp_v_conv_snap;

    // [rank][attn_layer]
    std::vector<std::vector<std::vector<float>>> mqa_k;
    std::vector<std::vector<std::vector<float>>> mqa_v;
    std::vector<std::vector<std::vector<float>>> dsa_k;

    // [rank][mtp_layer]
    std::vector<std::vector<std::vector<float>>> mtp_mqa_k;
    std::vector<std::vector<std::vector<float>>> mtp_mqa_v;
    std::vector<std::vector<std::vector<float>>> mtp_dsa_k;
};

struct TargetStepCpuOutput {
    std::vector<float> all_logits;
    std::vector<float> final_hidden;
};

struct MtpStepCpuOutput {
    std::vector<float> last_logits;
    std::vector<float> hidden_out;
};

struct SpecGenerateCpuResult {
    std::vector<std::int32_t> generated_tokens;
    MtpStats stats{};
    std::vector<std::uint32_t> round_accepts;
};

ShardedCpuState make_sharded_cpu_state(
    const std::vector<RankCheckpoint>& ranks,
    std::uint32_t max_seq_len,
    bool simulate_fp8_kv = false,
    bool dcp_enabled = false,
    std::uint32_t dcp_page_size = kDcpPageSize);

Result<TargetStepCpuOutput> step_target_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    ShardedCpuState& state,
    std::span<const std::int32_t> token_ids,
    bool record_gdp_snapshots = false);

void commit_verify_state_cpu(
    ShardedCpuState& state,
    std::uint32_t base_pos,
    std::uint32_t total_rows,
    std::uint32_t accepted_drafts);

Result<MtpStepCpuOutput> step_mtp_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    ShardedCpuState& state,
    std::span<const std::int32_t> token_ids,
    const float* h_prev,
    bool compute_last_logits = true);

Result<SpecGenerateCpuResult> speculative_generate_sharded_cpu(
    const std::vector<RankCheckpoint>& ranks,
    std::span<const std::int32_t> prompt,
    std::uint32_t max_new_tokens,
    std::uint32_t max_drafts,
    const scheduling::SamplingConfig& sampling,
    bool simulate_fp8_kv = false,
    bool dcp_enabled = false,
    std::uint32_t dcp_page_size = kDcpPageSize,
    const std::vector<std::vector<std::int32_t>>* forced_drafts_per_round = nullptr,
    ShardedCpuState* out_final_state = nullptr);

}
