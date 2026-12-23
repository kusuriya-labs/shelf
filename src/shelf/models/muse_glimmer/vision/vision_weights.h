#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace shelf::models::muse_glimmer::vision {

struct VisionConfig {
    uint32_t num_hidden_layers = 50u;
    uint32_t hidden_size = 1536u;
    uint32_t intermediate_size = 8960u;
    uint32_t num_attention_heads = 16u;
    uint32_t patch_size = 14u;
    uint32_t patch_temporal = 2u;
    uint32_t in_channels = 3u;
    uint32_t merge_size = 2u;
    uint32_t pos_emb_height = 32u;
    uint32_t pos_emb_width = 32u;
    uint32_t max_position_embeddings = 1024u;
    uint32_t out_hidden_size = 6144u;        // vision encoder merged output width
    uint32_t projector_hidden_size = 4096u;  // vision_adapter hidden width
    uint32_t text_hidden_size = 6656u;       // vision_projection output width
    float layer_norm_eps = 1e-5f;
    float text_rms_norm_eps = 1e-5f;
    float rope_theta = 10000.0f;
    bool use_ij_pos_encoding = true;
    std::vector<uint8_t> is_full_attention;  // 0 = window_attention, 1 = full_attention

    uint32_t head_dim() const noexcept {
        return num_attention_heads > 0u ? hidden_size / num_attention_heads : 0u;
    }
    uint32_t patch_dim() const noexcept {
        return in_channels * patch_temporal * patch_size * patch_size;
    }
    uint32_t patch_dim_padded() const noexcept {
        const uint32_t pd = patch_dim();
        return (pd + 15u) & ~15u;
    }
    uint32_t merged_dim() const noexcept {
        return hidden_size * merge_size * merge_size;
    }
};

struct VisionLinearWeights {
    bool is_exl3 = false;
    uint16_t* trellis = nullptr;
    uint16_t* suh = nullptr;
    uint16_t* svh = nullptr;
    uint32_t bits = 0u;
    bf16_t* weight_bf16 = nullptr;
    float* bias = nullptr;  // nullptr for biasless projector layers

    uint32_t in_features = 0u;
    uint32_t out_features = 0u;
    uint32_t in_padded = 0u;
    uint32_t out_padded = 0u;
};

struct VisionBlockWeights {
    float* norm1_w = nullptr;
    float* norm1_b = nullptr;
    float* norm2_w = nullptr;
    float* norm2_b = nullptr;

    VisionLinearWeights q_proj;
    VisionLinearWeights k_proj;
    VisionLinearWeights v_proj;
    VisionLinearWeights proj;
    VisionLinearWeights fc1;
    VisionLinearWeights fc2;
};

struct VisionStageSlice {
    uint32_t layer_begin = 0u;
    uint32_t layer_end = 0u;
    bool has_stem = true;
    bool has_tail = true;
};

struct VisionWeights {
    VisionConfig config;
    VisionStageSlice stage{};

    bf16_t* patch_embed_w = nullptr;  // [hidden_size, patch_dim_padded]
    bf16_t* pos_embed = nullptr;      // [max_position_embeddings, hidden_size]
    float* ln_pre_w = nullptr;
    float* ln_pre_b = nullptr;

    std::vector<VisionBlockWeights> blocks;

    float* ln_post_w = nullptr;
    float* ln_post_b = nullptr;

    VisionLinearWeights adapter_fc1;        // merged_dim -> projector_hidden_size
    VisionLinearWeights adapter_fc2;        // projector_hidden_size -> projector_hidden_size
    VisionLinearWeights vision_projection;  // projector_hidden_size -> text_hidden_size

    std::size_t arena_bytes = 0u;
};

struct VisionWeightsEstimate {
    std::size_t weights_arena_bytes = 0u;
    uint32_t max_fc1_out_padded = 0u;
    uint32_t max_out_padded = 0u;
    std::size_t max_exl3_dense_bytes = 0u;
};

struct VisionSplitPlan {
    uint32_t split_layer = 0u;  // stage 0: [0, split_layer), stage 1: [split_layer, num_layers)
    VisionWeightsEstimate stage0{};
    VisionWeightsEstimate stage1{};
};

Status validate_vision_config(
    const VisionConfig& cfg,
    uint32_t expected_text_hidden_size = 0u);

Result<std::optional<VisionConfig>> detect_vision_config(
    const std::string& model_dir,
    uint32_t expected_text_hidden_size = 0u);

Result<VisionWeightsEstimate> estimate_vision_weights(
    const std::string& model_dir,
    const VisionConfig& config);

Result<VisionSplitPlan> estimate_vision_weights_split(
    const std::string& model_dir,
    const VisionConfig& config);

Result<VisionWeights> load_vision_weights_stage(
    const std::string& model_dir,
    const VisionConfig& config,
    const VisionStageSlice& stage,
    gpu::GpuArena& arena,
    hipStream_t stream);

Result<VisionWeights> load_vision_weights(
    const std::string& model_dir,
    const VisionConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream);

}  // namespace shelf::models::muse_glimmer::vision
