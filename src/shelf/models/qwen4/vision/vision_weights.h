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

namespace shelf::models::qwen4::vision {

struct VisionConfig {
    uint32_t depth = 27u;
    uint32_t hidden_size = 1152u;
    uint32_t intermediate_size = 4304u;
    uint32_t num_heads = 16u;
    uint32_t out_hidden_size = 2048u;
    uint32_t patch_size = 16u;
    uint32_t temporal_patch_size = 2u;
    uint32_t in_channels = 3u;
    uint32_t spatial_merge_size = 2u;
    uint32_t num_position_embeddings = 2304u;

    uint32_t head_dim() const noexcept {
        return num_heads > 0u ? hidden_size / num_heads : 0u;
    }
    uint32_t patch_dim() const noexcept {
        return in_channels * temporal_patch_size * patch_size * patch_size;
    }
    uint32_t merged_dim() const noexcept {
        return hidden_size * spatial_merge_size * spatial_merge_size;
    }
    uint32_t num_grid_per_side() const noexcept;
};

struct VisionLinearWeights {
    bool is_exl3 = false;
    // EXL3-INT8 mul24 weights (trellis in n-major tile layout [nt][kt][16*bits]).
    uint16_t* trellis = nullptr;
    uint16_t* suh = nullptr;  // F16 [in_padded]
    uint16_t* svh = nullptr;  // F16 [out_padded]
    uint32_t bits = 0u;
    // BF16 fallback weight [out_features, in_features].
    bf16_t* weight_bf16 = nullptr;
    // Bias [out_features] stored in F32 for accuracy.
    float* bias = nullptr;

    uint32_t in_features = 0u;
    uint32_t out_features = 0u;
    uint32_t in_padded = 0u;
    uint32_t out_padded = 0u;
};

struct VisionBlockWeights {
    float* norm1_w = nullptr;  // F32 [hidden_size]
    float* norm1_b = nullptr;  // F32 [hidden_size]
    float* norm2_w = nullptr;  // F32 [hidden_size]
    float* norm2_b = nullptr;  // F32 [hidden_size]

    VisionLinearWeights q_proj;
    VisionLinearWeights k_proj;
    VisionLinearWeights v_proj;
    VisionLinearWeights proj;
    VisionLinearWeights fc1;
    VisionLinearWeights fc2;
};

struct VisionWeights {
    VisionConfig config;

    bf16_t* patch_embed_w = nullptr;  // BF16 [hidden_size, patch_dim]
    float* patch_embed_b = nullptr;   // F32 [hidden_size]
    bf16_t* pos_embed = nullptr;      // BF16 [num_position_embeddings, hidden_size]

    std::vector<VisionBlockWeights> blocks;

    float* merger_norm_w = nullptr;  // F32 [hidden_size]
    float* merger_norm_b = nullptr;  // F32 [hidden_size]
    VisionLinearWeights merger_fc1;
    VisionLinearWeights merger_fc2;

    std::size_t arena_bytes = 0u;
};

Result<std::optional<VisionConfig>> detect_vision_config(const std::string& model_dir);

Result<VisionWeights> load_vision_weights(
    const std::string& model_dir,
    const VisionConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream);

}  // namespace shelf::models::qwen4::vision
