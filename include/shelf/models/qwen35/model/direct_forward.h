#pragma once

#include <shelf/core/status.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/rope_profile.h>
#include <shelf/models/qwen35/model/tensor_parallel_context.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/execution/weight_table.h>

#include <cstdint>
#include <span>
#include <vector>

namespace shelf::qwen35 {

struct Qwen35DirectOptions {
    std::span<const uint32_t> hidden_taps;
    const Qwen35TensorParallelContext* tp = nullptr;
    bool tp_combine_f32 = false;
    EffectiveRopeProfile rope_profile;
    bool emit_normed_token_hidden = false;
    uint32_t max_batch_rows = 16u;
    uint32_t max_output_rows = 16u;
};

struct DirectBuildResult {
    shelf::runtime::DirectForwardHooks hooks;
    std::vector<shelf::runtime::WeightSlot> weights;
    std::vector<shelf::runtime::StaticParameterSlot> parameters;
};

struct Qwen35DirectLayerInfo {
    bool is_gdn = false;
    uint8_t tap_index = 0xFFu;
    uint32_t state_index = 0u;
    uint32_t p_input_norm = shelf::runtime::kNoParameter;
    uint32_t p_post_norm = shelf::runtime::kNoParameter;
    uint32_t w_attn0 = shelf::runtime::kNoWeight;
    uint32_t w_attn1 = shelf::runtime::kNoWeight;
    uint32_t w_attn2 = shelf::runtime::kNoWeight;
    uint32_t w_attn3 = shelf::runtime::kNoWeight;
    uint32_t w_attn4 = shelf::runtime::kNoWeight;
    uint32_t p_attn0 = shelf::runtime::kNoParameter;
    uint32_t p_attn1 = shelf::runtime::kNoParameter;
    uint32_t p_attn2 = shelf::runtime::kNoParameter;
    uint32_t p_attn3 = shelf::runtime::kNoParameter;
    uint32_t w_mlp_gate = shelf::runtime::kNoWeight;
    uint32_t w_mlp_up = shelf::runtime::kNoWeight;
    uint32_t w_mlp_down = shelf::runtime::kNoWeight;
};

struct Qwen35DirectMegakernelInfo {
    bool valid = false;
    uint32_t layer_count = 0u;
    uint32_t gdn_layers = 0u;
    uint32_t attn_layers = 0u;
    uint32_t hidden_size = 0u;
    uint32_t intermediate_size = 0u;
    uint32_t gdn_key_heads = 0u;
    uint32_t gdn_val_heads = 0u;
    uint32_t gdn_key_head_dim = 0u;
    uint32_t gdn_val_head_dim = 0u;
    uint32_t gdn_conv_kernel = 0u;
    uint32_t q_heads = 0u;
    uint32_t kv_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t rotary_dim = 0u;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    uint32_t w_embed = shelf::runtime::kNoWeight;
    uint32_t w_lm_head = shelf::runtime::kNoWeight;
    uint32_t p_final_norm = shelf::runtime::kNoParameter;
    bool embed_tp_combine = false;
    bool vocab_parallel_lm_head = false;
    bool emit_normed_token_hidden = false;
    uint32_t tap_count = 0u;
    std::vector<Qwen35DirectLayerInfo> layers;
};

bool inspect_qwen35_direct_megakernel_info(
    const void* direct_model_state,
    Qwen35DirectMegakernelInfo& out) noexcept;

Status run_qwen35_direct_tail(
    const void* direct_model_state,
    bf16_t* token_hidden_out,
    shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream);

Result<DirectBuildResult> build_qwen35_direct_forward(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const Qwen35DirectOptions& options = {});

Result<DirectBuildResult> build_qwen35_mtp_direct_forward(
    const Qwen35TextConfig& config,
    const Qwen35ModelWeights& weights,
    const EffectiveRopeProfile& rope_profile = {},
    const shelf::weights::MatrixWeight* lm_head_override = nullptr,
    uint32_t max_batch_rows = 16u,
    uint32_t max_output_rows = 16u);

}
