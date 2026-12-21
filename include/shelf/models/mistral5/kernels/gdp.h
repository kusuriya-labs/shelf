#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/state/graph.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::mistral5 {

hipError_t launch_gdp_conv1d_silu(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* conv_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t channels,
    std::uint32_t kernel_size,
    hipStream_t stream,
    bf16_t* conv_snapshots = nullptr);

hipError_t launch_gdp_gates(
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    float* log_decay_out,
    float* beta_out,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream);

hipError_t launch_gdp_recurrence(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const float* log_decay,
    const float* beta,
    float* ssm_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    hipStream_t stream,
    float* wy_workspace = nullptr,
    std::size_t wy_workspace_floats = 0u,
    float* ssm_snapshots = nullptr);

// S3-B: Wave32 register-resident GDP decode with inline strict-FP32 gates
// (decay = exp(-exp(A_log) * softplus(dec + dt_bias)), beta = sigmoid(beta_logits)).
hipError_t launch_gdp_decode_fused_gates(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    float* ssm_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream,
    float* ssm_snapshots = nullptr);

// Stage 4: O(1) zero-replay commit of a recorded GDP snapshot slot (0..kGdpSnapshotSlots-1).
hipError_t launch_gdp_commit_snapshot_f32(
    const float* ssm_snapshots,
    float* ssm_state,
    std::size_t elems_per_slot,
    std::uint32_t slot_index,
    hipStream_t stream);

hipError_t launch_gdp_commit_snapshot_bf16(
    const bf16_t* conv_snapshots,
    bf16_t* conv_state,
    std::size_t elems_per_slot,
    std::uint32_t slot_index,
    hipStream_t stream);

hipError_t launch_gdp_mamba2_gated_rmsnorm(
    const bf16_t* rec_out,
    const bf16_t* gate,
    const bf16_t* weight,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t v_head_dim,
    float eps,
    hipStream_t stream);

hipError_t launch_gdp_conv1d_silu_batched(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* conv_state,
    std::size_t conv_slot_stride,
    bf16_t* output,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t channels,
    std::uint32_t kernel_size,
    hipStream_t stream,
    bf16_t* conv_snapshots = nullptr,
    bool record_snapshots = false);

hipError_t launch_gdp_decode_fused_gates_batched(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    float* ssm_state,
    std::size_t ssm_slot_stride,
    bf16_t* output,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    bool has_lower_bound,
    float lower_bound,
    hipStream_t stream,
    float* ssm_snapshots = nullptr,
    bool record_snapshots = false);

hipError_t launch_gdp_recurrence_batched(
    const bf16_t* q,
    const bf16_t* k,
    const bf16_t* v,
    const float* log_decay,
    const float* beta,
    float* ssm_state,
    std::size_t ssm_slot_stride,
    bf16_t* output,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    hipStream_t stream,
    float* ssm_snapshots = nullptr,
    bool record_snapshots = false);

hipError_t launch_gdp_commit_snapshots_batched(
    float* const* ssm_snapshots_layers,
    float* const* ssm_states_layers,
    bf16_t* const* q_conv_snapshots_layers,
    bf16_t* const* q_conv_states_layers,
    bf16_t* const* k_conv_snapshots_layers,
    bf16_t* const* k_conv_states_layers,
    bf16_t* const* v_conv_snapshots_layers,
    bf16_t* const* v_conv_states_layers,
    const std::uint32_t* rollback_slots,
    const std::uint32_t* rollback_snap_indices,
    std::uint32_t num_rollback_lanes,
    std::uint32_t num_gdp_layers,
    std::size_t ssm_elems,
    std::size_t ssm_slot_stride,
    std::size_t q_conv_elems,
    std::size_t q_conv_slot_stride,
    std::size_t k_conv_elems,
    std::size_t k_conv_slot_stride,
    std::size_t v_conv_elems,
    std::size_t v_conv_slot_stride,
    hipStream_t stream);

hipError_t launch_gdp_decode_mk(
    const bf16_t* q_in,
    const bf16_t* k_in,
    const bf16_t* v_in,
    const bf16_t* q_conv_weight,
    const bf16_t* k_conv_weight,
    const bf16_t* v_conv_weight,
    bf16_t* q_conv_state,
    bf16_t* k_conv_state,
    bf16_t* v_conv_state,
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    const bf16_t* gate,
    const bf16_t* o_norm_weight,
    float* ssm_state,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    std::uint32_t conv_kernel_size,
    bool has_lower_bound,
    float lower_bound,
    float norm_eps,
    hipStream_t stream,
    bf16_t* q_conv_snapshots = nullptr,
    bf16_t* k_conv_snapshots = nullptr,
    bf16_t* v_conv_snapshots = nullptr,
    float* ssm_snapshots = nullptr);

hipError_t launch_gdp_decode_mk_batched(
    const bf16_t* q_in,
    const bf16_t* k_in,
    const bf16_t* v_in,
    const bf16_t* q_conv_weight,
    const bf16_t* k_conv_weight,
    const bf16_t* v_conv_weight,
    bf16_t* q_conv_state,
    std::size_t q_conv_slot_stride,
    bf16_t* k_conv_state,
    std::size_t k_conv_slot_stride,
    bf16_t* v_conv_state,
    std::size_t v_conv_slot_stride,
    const bf16_t* decay_logits,
    const bf16_t* beta_logits,
    const float* a_log,
    const float* dt_bias,
    const bf16_t* gate,
    const bf16_t* o_norm_weight,
    float* ssm_state,
    std::size_t ssm_slot_stride,
    bf16_t* output,
    const Mistral5BatchDescriptor* batch_desc,
    std::uint32_t num_lanes,
    std::uint32_t num_heads,
    std::uint32_t qk_head_dim,
    std::uint32_t v_head_dim,
    std::uint32_t num_householder,
    std::uint32_t conv_kernel_size,
    bool has_lower_bound,
    float lower_bound,
    float norm_eps,
    hipStream_t stream,
    bf16_t* q_conv_snapshots = nullptr,
    bf16_t* k_conv_snapshots = nullptr,
    bf16_t* v_conv_snapshots = nullptr,
    float* ssm_snapshots = nullptr,
    bool record_snapshots = false);

}
