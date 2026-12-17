#pragma once

#include <shelf/core/memory/types.h>

#include <cstdint>
#include <string>
#include <vector>

namespace shelf::engine {

struct MmPayloadExpectation {
    uint32_t seq_len = 0u;
    uint32_t hidden_size = 0u;
    bool allow_v2 = false;
    uint32_t expected_patch_dim = 0u;
    uint32_t expected_spatial_merge_size = 2u;
    uint32_t expected_out_hidden_size = 0u;
    uint32_t max_images = 64u;
    uint32_t max_patches = 65536u;
    uint32_t max_patch_dim = 16384u;
    uint64_t max_payload_bytes = 512ull * 1024ull * 1024ull;
    uint32_t max_mrope_section_sum = 256u;
};

struct MmPayloadHostData {
    uint32_t num_embeds = 0u;
    uint32_t hidden_size = 0u;
    uint32_t seq_len = 0u;
    uint32_t mrope_section[3] = {11u, 11u, 10u};
    std::vector<uint32_t> embed_positions;
    std::vector<uint32_t> pos_3d;
    std::vector<bf16_t> embeds_bf16;
    bool needs_gpu_encode = false;
    uint32_t num_images = 0u;
    uint32_t num_patches = 0u;
    uint32_t patch_dim = 0u;
    std::vector<uint32_t> grid_thw;
    std::vector<bf16_t> pixel_values_bf16;
};

bool load_mm_payload_host(
    const std::string& path,
    const MmPayloadExpectation& expected,
    MmPayloadHostData& out,
    std::string& error_out);

}  // namespace shelf::engine
