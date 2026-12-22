#pragma once

#include <shelf/core/status.h>
#include <shelf/models/hunyuan_dense/model/config.h>
#include <shelf/models/hunyuan_dense/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf::hunyuan_dense {

struct DirectLayerSlots {
    std::uint32_t input_layernorm = 0u;
    std::uint32_t q_proj = 0u;
    std::uint32_t k_proj = 0u;
    std::uint32_t v_proj = 0u;
    std::uint32_t query_layernorm = 0u;
    std::uint32_t key_layernorm = 0u;
    std::uint32_t o_proj = 0u;
    std::uint32_t post_attention_layernorm = 0u;
    std::uint32_t gate_proj = 0u;
    std::uint32_t up_proj = 0u;
    std::uint32_t down_proj = 0u;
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
    float rope_theta = 10000.0f;
    float attn_scale = 0.0f;
    std::uint32_t embed_weight = 0u;
    std::uint32_t final_norm_param = 0u;
    std::uint32_t lm_head_weight = 0u;
    std::size_t workspace_bytes = 0u;
    std::vector<std::uint32_t> hidden_taps;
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
    std::uint32_t max_output_rows,
    std::span<const std::uint32_t> hidden_taps = {});

Status run_hunyuan_dense_tail_direct(
    const DirectModelState& st,
    shelf::execution::HostExecutionContext& ctx,
    const shelf::bf16_t* hidden_in,
    hipStream_t stream);

Result<bool> try_hunyuan_megakernel_direct(
    shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream);

}
