#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/execution/direct_ops.h>
#include <shelf/models/muse_glimmer/kernels/nope_crystal_spike.h>
#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/model/mcu_decode.h>
#include <shelf/models/muse_glimmer/model/verify_mk_dispatch.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/rope_profile.h>
#include <shelf/runtime/tp/tensor_parallel_context.h>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf::muse_glimmer {

struct DirectLayerSlots {
    std::uint32_t input_layernorm = 0u;
    std::uint32_t q_proj = 0u;
    std::uint32_t k_proj = 0u;
    std::uint32_t v_proj = 0u;
    std::uint32_t attn_gate_proj = 0u;
    std::uint32_t o_proj = 0u;
    std::uint32_t post_attention_layernorm = 0u;
    std::uint32_t pre_feedforward_layernorm = 0u;
    std::uint32_t mlp_gate_proj = 0u;
    std::uint32_t mlp_up_proj = 0u;
    std::uint32_t mlp_down_proj = 0u;
    std::uint32_t post_feedforward_layernorm = 0u;
    std::uint32_t sliding_window = 0u;
    std::uint32_t rope_table_index = 0u;
    std::uint32_t global_layer_index = UINT32_MAX;
    std::uint32_t swa_layer_index = UINT32_MAX;
    float rope_theta = 0.0f;
    bool apply_rope = false;
};

struct DirectModelState {
    std::uint32_t hidden_size = 0u;
    std::uint32_t head_dim = 0u;
    std::uint32_t num_attention_heads = 0u;
    std::uint32_t num_key_value_heads = 0u;
    std::uint32_t q_features = 0u;
    std::uint32_t kv_features = 0u;
    std::uint32_t intermediate_size = 0u;
    std::uint32_t vocab_size = 0u;
    std::uint32_t lm_head_rows = 0u;
    std::uint32_t out_vocab = 0u;
    std::uint32_t lm_local_cols = 0u;
    std::uint32_t lm_vocab_offset = 0u;
    bool vocab_parallel_lm_head = false;
    std::uint32_t num_global_layers = 0u;
    std::uint32_t num_swa_layers = 0u;
    bool uses_swa_ring = false;
    bool tp_combine_f32 = false;
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_rank = 0u;
    std::uint32_t tp_barriers = 0u;
    std::uint32_t max_batch_rows = 0u;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float sm_scale = 0.0f;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f;
    std::uint32_t embed_weight = 0u;
    std::uint32_t final_norm_param = 0u;
    std::uint32_t lm_head_weight = 0u;
    std::size_t workspace_bytes = 0u;
    std::vector<std::uint32_t> hidden_taps;
    std::vector<DirectLayerSlots> layers;
    mutable MuseGlimmerSparseState sparse_state;
    mutable MuseNopeCrystalSpikeState nope_crystal_state;
    mutable MuseGlimmerMcuSession mcu_session;
    mutable MuseGlimmerVerifyMkSession verify_mk_session;
};

struct DirectBuildResult {
    std::vector<shelf::runtime::WeightSlot> weights;
    std::vector<shelf::runtime::StaticParameterSlot> parameters;
    std::vector<shelf::runtime::EffectiveRopeProfile> rope_profiles;
    shelf::runtime::DirectForwardHooks hooks;
};

Result<DirectBuildResult> build_direct_forward(
    const Config& config,
    const ModelWeights& weights,
    std::span<const std::uint32_t> hidden_taps,
    std::uint32_t max_batch_rows,
    std::uint32_t max_output_rows,
    const shelf::runtime::TensorParallelContext* tp = nullptr,
    bool tp_combine_f32 = false);

Result<bool> muse_glimmer_tp_whole_program_dispatch(
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    std::size_t* out_tail_begin,
    runtime::TpBarrierHook* tp_barrier);

Status run_muse_glimmer_direct_tail(
    const DirectModelState& st,
    execution::DirectWorkspace& ws,
    const bf16_t* token_hidden,
    execution::HostExecutionContext& ctx,
    hipStream_t stream,
    execution::DirectTpSession* tp = nullptr);

}
