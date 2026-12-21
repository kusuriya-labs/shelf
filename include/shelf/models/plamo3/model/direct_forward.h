#pragma once

#include <shelf/core/status.h>
#include <shelf/models/plamo3/model/config.h>
#include <shelf/models/plamo3/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace shelf::plamo3 {

struct DirectLayerSlots {
    bool split_projections = false;
    bool full_attention = false;
    std::uint32_t pre_mixer_norm = 0u;
    std::uint32_t qkv = 0u;
    std::uint32_t q = 0u;
    std::uint32_t k = 0u;
    std::uint32_t v = 0u;
    std::uint32_t q_norm = 0u;
    std::uint32_t k_norm = 0u;
    std::uint32_t o_proj = 0u;
    std::uint32_t post_mixer_norm = 0u;
    std::uint32_t pre_mlp_norm = 0u;
    std::uint32_t gate_up = 0u;
    std::uint32_t gate = 0u;
    std::uint32_t up = 0u;
    std::uint32_t down = 0u;
    std::uint32_t post_mlp_norm = 0u;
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
    float rms_norm_eps = 0.0f;
    float local_rope_theta = 10000.0f;
    float full_rope_theta = 1000000.0f;
    float full_rope_factor = 1.0f;
    float attn_scale = 0.0f;
    bool exl3_2b = false;
    std::uint32_t embed_weight = 0u;
    std::uint32_t final_norm_param = 0u;
    std::uint32_t lm_head_weight = 0u;
    std::size_t workspace_bytes = 0u;
    std::vector<DirectLayerSlots> layers;
};

struct DirectBuildResult {
    std::vector<shelf::runtime::WeightSlot> weights;
    std::vector<shelf::runtime::StaticParameterSlot> parameters;
    shelf::runtime::DirectForwardHooks hooks;
};

Result<DirectBuildResult> build_direct_forward(
    const Config& config,
    const ModelWeights& weights,
    std::uint32_t max_batch_rows,
    std::uint32_t max_output_rows);

Status run_plamo3_tail_direct(
    const DirectModelState& st,
    shelf::execution::HostExecutionContext& ctx,
    const shelf::bf16_t* hidden_in,
    hipStream_t stream);

Result<bool> try_plamo3_megakernel_direct(
    const shelf::runtime::Program& program,
    shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream);

}
