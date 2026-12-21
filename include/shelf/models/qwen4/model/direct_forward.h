#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/looped_adapter_types.h>
#include <shelf/models/qwen4/moe/weights.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/loop_gate.h>
#include <shelf/runtime/execution/weight_table.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/weights/matrix_weight.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <span>
#include <vector>

namespace shelf::qwen4 {

struct Qwen4DirectOptions {
    std::uint32_t max_context_tokens = 0u;
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_rank = 0u;
    std::uint32_t lm_head_tp_size = 0u;
    std::uint32_t lm_head_tp_rank = 0u;
    float rope_attention_factor = 1.0f;
    std::span<const std::uint32_t> hidden_taps;
    bool expose_wide_hidden = false;
    const Qwen4LoopedAdapterWeights* looped_adapter = nullptr;
    std::uint32_t loop_depth = 1u;
    ::shelf::runtime::LoopGateMode loop_gate = ::shelf::runtime::LoopGateMode::Think;
    float loop_cd_alpha = 0.0f;
    bool enable_cvec = false;
    std::uint32_t max_batch_rows = 16u;
    std::uint32_t max_output_rows = 16u;
};

struct Qwen4DirectBuildResult {
    ::shelf::runtime::DirectForwardHooks hooks;
    std::vector<::shelf::runtime::WeightSlot> weights;
    std::vector<::shelf::runtime::StaticParameterSlot> parameters;
};

struct Qwen4DirectMegakernelInfo {
    bool valid = false;
    uint32_t layer_count = 0u;
    uint32_t hc = 0u;
    uint32_t hidden = 0u;
    uint32_t lowrank = 0u;
    uint32_t experts = 0u;
    uint32_t top_k = 0u;
    uint32_t local_intermediate = 0u;
    uint32_t shared_intermediate = 0u;
    uint32_t q_heads = 0u;
    uint32_t kv_heads = 0u;
    uint32_t head_dim = 0u;
    uint32_t rotary_dim = 0u;
    uint32_t gdn_key_heads = 0u;
    uint32_t gdn_val_heads = 0u;
    uint32_t gdn_key_head_dim = 0u;
    uint32_t gdn_val_head_dim = 0u;
    uint32_t gdn_conv_kernel = 0u;
    uint32_t ple_embed_dim = 0u;
    uint32_t qsa_heads = 0u;
    uint32_t qsa_head_dim = 0u;
    uint32_t qsa_compress_ratio = 0u;
    uint32_t qsa_max_blocks = 0u;
    uint32_t qsa_top_k = 0u;
    uint32_t mask_bytes = 0u;
    float qsa_scale = 0.0f;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    uint32_t w_embed = ::shelf::runtime::kNoWeight;
    uint32_t w_lm_head = ::shelf::runtime::kNoWeight;
    uint32_t w_mixer_down = ::shelf::runtime::kNoWeight;
    uint32_t w_mixer_up = ::shelf::runtime::kNoWeight;
    uint32_t p_mixer_norm = ::shelf::runtime::kNoParameter;
    bool has_ple = false;
    bool emit_wide_hidden = false;
    bool use_loop = false;
    bool has_host_experts = false;
    uint32_t vocab_size = 0u;
    uint32_t lm_local_cols = 0u;
    bool vocab_parallel_lm_head = false;
    struct LayerInfo {
        bool is_gdn = false;
        bool has_ple = false;
        uint32_t state_index = 0u;
        uint32_t ple_state_index = 0u;
        uint8_t tap_index = 0xFFu;
        uint32_t w_attn_hc_down = ::shelf::runtime::kNoWeight;
        uint32_t w_attn_hc_up = ::shelf::runtime::kNoWeight;
        uint32_t w_attn_hc_inject = ::shelf::runtime::kNoWeight;
        uint32_t p_attn_hc_norm = ::shelf::runtime::kNoParameter;
        uint32_t w_mlp_hc_down = ::shelf::runtime::kNoWeight;
        uint32_t w_mlp_hc_up = ::shelf::runtime::kNoWeight;
        uint32_t w_mlp_hc_inject = ::shelf::runtime::kNoWeight;
        uint32_t p_mlp_hc_norm = ::shelf::runtime::kNoParameter;
        uint32_t w_attn0 = ::shelf::runtime::kNoWeight;
        uint32_t w_attn1 = ::shelf::runtime::kNoWeight;
        uint32_t w_attn2 = ::shelf::runtime::kNoWeight;
        uint32_t w_attn3 = ::shelf::runtime::kNoWeight;
        uint32_t w_attn4 = ::shelf::runtime::kNoWeight;
        uint32_t p_attn0 = ::shelf::runtime::kNoParameter;
        uint32_t p_attn1 = ::shelf::runtime::kNoParameter;
        uint32_t p_attn2 = ::shelf::runtime::kNoParameter;
        uint32_t p_attn3 = ::shelf::runtime::kNoParameter;
        uint32_t w_ple_key = ::shelf::runtime::kNoWeight;
        uint32_t w_ple_val = ::shelf::runtime::kNoWeight;
        uint32_t p_ple_norm_key = ::shelf::runtime::kNoParameter;
        uint32_t p_ple_norm_query = ::shelf::runtime::kNoParameter;
        uint32_t p_ple_norm_conv = ::shelf::runtime::kNoParameter;
        uint32_t p_ple_conv = ::shelf::runtime::kNoParameter;
        uint32_t w_router = ::shelf::runtime::kNoWeight;
        uint32_t w_shared_gate = ::shelf::runtime::kNoWeight;
        uint32_t w_shared_gate_proj = ::shelf::runtime::kNoWeight;
        uint32_t w_shared_up_proj = ::shelf::runtime::kNoWeight;
        uint32_t w_shared_down_proj = ::shelf::runtime::kNoWeight;
        uint32_t w_gate_experts = ::shelf::runtime::kNoWeight;
        uint32_t w_up_experts = ::shelf::runtime::kNoWeight;
        uint32_t w_down_experts = ::shelf::runtime::kNoWeight;
    };
    std::vector<LayerInfo> layers;
    std::vector<uint32_t> tap_ext_slots;
};

bool inspect_qwen4_direct_megakernel_info(
    const void* direct_model_state,
    Qwen4DirectMegakernelInfo& out) noexcept;

Status run_qwen4_head_tail_direct(
    const void* direct_model_state,
    const ::shelf::bf16_t* final_hidden,
    uint32_t final_hidden_stride,
    ::shelf::execution::HostExecutionContext& ctx,
    hipStream_t stream,
    ::shelf::runtime::TpBarrierHook* tp_barrier = nullptr,
    int tp_rank = 0);

Result<Qwen4DirectBuildResult> build_qwen4_direct_forward(
    const Qwen4TextConfig& config,
    const moe::Qwen4MoeRankWeights& weights,
    const Qwen4DirectOptions& options = {});

Result<Qwen4DirectBuildResult> build_qwen4_mtp_direct_forward(
    const Qwen4TextConfig& config,
    const moe::Qwen4MoeRankWeights& weights,
    const Qwen4DirectOptions& options = {},
    const ::shelf::weights::MatrixWeight* lm_head_override = nullptr);

}
