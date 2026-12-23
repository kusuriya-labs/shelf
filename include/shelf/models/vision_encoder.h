#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace shelf::models {

struct VisionReservePlan {
    bool enabled = false;
    bool uses_mrope = true;
    uint32_t patch_dim = 0u;
    uint32_t spatial_merge_size = 0u;
    uint32_t out_hidden_size = 0u;
    std::size_t reserve_bytes = 0u;
    std::vector<std::size_t> rank_reserve_bytes;
    uint32_t pipeline_split_layer = 0u;
};

struct VisionRankTarget {
    int device_id = 0;
    gpu::GpuArena* arena = nullptr;
    hipStream_t stream = nullptr;
};

class VisionEncoderSession {
 public:
    static constexpr uint32_t kDefaultChunkMaxPatches = 4096u;

    ~VisionEncoderSession() noexcept;
    VisionEncoderSession(const VisionEncoderSession&) = delete;
    VisionEncoderSession& operator=(const VisionEncoderSession&) = delete;

    static Result<VisionReservePlan> plan_reserve(
        const std::string& model_dir,
        uint32_t expected_out_hidden_size = 0u,
        uint32_t chunk_max_patches = kDefaultChunkMaxPatches,
        uint32_t tp_size = 1u);

    static Result<std::unique_ptr<VisionEncoderSession>> create(
        const std::string& model_dir,
        gpu::GpuArena& arena,
        hipStream_t stream,
        uint32_t expected_out_hidden_size = 0u,
        uint32_t chunk_max_patches = kDefaultChunkMaxPatches);

    static Result<std::unique_ptr<VisionEncoderSession>> create_for_ranks(
        const std::string& model_dir,
        std::span<const VisionRankTarget> ranks,
        uint32_t expected_out_hidden_size = 0u,
        uint32_t chunk_max_patches = kDefaultChunkMaxPatches);

    [[nodiscard]] bool uses_mrope() const noexcept;
    [[nodiscard]] bool is_pipelined() const noexcept;
    [[nodiscard]] uint32_t pipeline_split_layer() const noexcept;
    [[nodiscard]] std::size_t stage_arena_bytes(uint32_t stage) const noexcept;
    [[nodiscard]] uint32_t patch_dim() const noexcept;
    [[nodiscard]] uint32_t spatial_merge_size() const noexcept;
    [[nodiscard]] uint32_t out_hidden_size() const noexcept;
    [[nodiscard]] std::size_t weights_arena_bytes() const noexcept;
    [[nodiscard]] std::size_t workspace_arena_bytes() const noexcept;
    [[nodiscard]] std::size_t total_arena_bytes() const noexcept;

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
    struct Impl;
    explicit VisionEncoderSession(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace shelf::models
