#pragma once

#include "shelf/models/qwen4/vision/vision_weights.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace shelf::models::qwen4::vision {

struct VisionWorkspace {
    uint32_t max_patches = 0u;
    uint32_t max_attn_blocks = 0u;

    bf16_t* pixel_values = nullptr;  // [max_patches, patch_dim]
    bf16_t* hidden = nullptr;        // [max_patches, hidden_size]
    bf16_t* normed = nullptr;        // [max_patches, hidden_size]
    bf16_t* work_a = nullptr;        // max(3*M*H, M*fc1_padded, 2*(M/4)*merged_dim)

    int8_t* exl3_dense = nullptr;    // [max_n * max_k]
    int8_t* exl3_codes = nullptr;    // [max_patches * max_k]
    float* exl3_scales = nullptr;    // [max_patches * (max_k / 128)]
    uint32_t* exl3_ctl = nullptr;    // [256]

    float* cos_sin = nullptr;        // [2 * max_patches * (head_dim / 2)]
    int32_t* pos_idx = nullptr;      // [4 * max_patches]
    float* pos_w = nullptr;          // [4 * max_patches]
    uint32_t* attn_blocks = nullptr; // [4 * max_attn_blocks] (q_start, q_end, kv_start, kv_end)

    std::size_t total_bytes = 0u;
};

class VisionEncoder {
public:
    static constexpr uint32_t kDefaultChunkMaxPatches = 4096u;

    static Result<std::unique_ptr<VisionEncoder>> create(
        const std::string& model_dir,
        const VisionConfig& config,
        gpu::GpuArena& arena,
        hipStream_t stream,
        uint32_t chunk_max_patches = kDefaultChunkMaxPatches);

    const VisionConfig& config() const noexcept { return weights_.config; }
    std::size_t weights_arena_bytes() const noexcept { return weights_.arena_bytes; }
    std::size_t workspace_arena_bytes() const noexcept { return workspace_.total_bytes; }
    std::size_t total_arena_bytes() const noexcept {
        return weights_.arena_bytes + workspace_.total_bytes;
    }

    // Encode raw BF16 pixel_values [num_patches, patch_dim] on host with grid_thw [num_images * 3]
    // directly into caller-allocated GPU buffer out_embeds_dev [num_merged, out_hidden_size] BF16.
    // Synchronizes stream if encode_ms_out is requested (or leaves async on stream otherwise?
    // Always synchronizes before returning so host input buffers can be freed safely immediately!).
    Status encode(
        const bf16_t* pixel_values_host,
        uint32_t num_patches,
        const uint32_t* grid_thw_host,
        uint32_t num_images,
        bf16_t* out_embeds_dev,
        hipStream_t stream,
        double* encode_ms_out = nullptr);

private:
    VisionEncoder() = default;

    Status encode_chunk(
        const bf16_t* chunk_pixels_host,
        uint32_t chunk_patches,
        const uint32_t* chunk_grids,
        uint32_t chunk_images,
        bf16_t* chunk_out_dev,
        const VisionWorkspace& ws,
        hipStream_t stream);

    VisionWeights weights_;
    VisionWorkspace workspace_;
};

}  // namespace shelf::models::qwen4::vision
