#pragma once

#include "shelf/models/muse_glimmer/vision/vision_weights.h"

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace shelf::models::muse_glimmer::vision {

struct VisionWorkspace {
    uint32_t max_patches = 0u;
    uint32_t max_window_blocks = 0u;
    uint32_t max_full_blocks = 0u;

    bf16_t* pixel_values = nullptr;
    bf16_t* hidden = nullptr;
    bf16_t* normed = nullptr;
    bf16_t* work_a = nullptr;

    int8_t* exl3_dense = nullptr;
    int8_t* exl3_codes = nullptr;
    float* exl3_scales = nullptr;
    uint32_t* exl3_ctl = nullptr;

    float* cos_sin = nullptr;
    int32_t* pos_idx = nullptr;
    float* pos_w = nullptr;
    int32_t* sp_perm = nullptr;
    int32_t* ds_sp_idx = nullptr;
    uint32_t* window_attn_blocks = nullptr;
    uint32_t* full_attn_blocks = nullptr;

    std::size_t total_bytes = 0u;
};

class VisionEncoder {
 public:
    static constexpr uint32_t kDefaultChunkMaxPatches = 4096u;

    static Result<std::size_t> estimate_total_arena_bytes(
        const std::string& model_dir,
        const VisionConfig& config,
        uint32_t chunk_max_patches = kDefaultChunkMaxPatches);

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

    Status encode(
        const bf16_t* pixel_values_host,
        uint32_t num_patches,
        const uint32_t* grid_thw_host,
        uint32_t num_images,
        bf16_t* out_embeds_dev,
        uint32_t out_embed_rows,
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

}  // namespace shelf::models::muse_glimmer::vision
