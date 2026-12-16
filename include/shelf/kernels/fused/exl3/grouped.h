#pragma once

#include <shelf/kernels/optimized/linear/exl3_mul24.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

struct Exl3GroupedChunkMap {
    const uint2* chunks = nullptr;
    const uint32_t* count = nullptr;
    uint32_t groups = 0;

    bool valid_for(uint32_t tile_groups) const {
        if (chunks == nullptr) return count == nullptr && groups == 0u;
        return count != nullptr && groups == tile_groups;
    }
};

hipError_t launch_exl3_mul24_grouped(const Exl3GemmArgs& args, uint32_t n_tiles,
                                     uint32_t grid_x, uint32_t grid_z, hipStream_t stream,
                                     Exl3GroupedChunkMap chunk_map = {});

hipError_t launch_exl3_mul24_grouped_gate_up_swiglu(
    const Exl3GemmArgs& gate,
    const Exl3GemmArgs& up,
    void* act_output,
    uint32_t act_row_stride,
    uint32_t bf16_intermediate,
    uint32_t group_capacity,
    uint32_t n_tiles,
    hipStream_t stream,
    float* split_partial = nullptr,
    uint64_t split_partial_bytes = 0u,
    uint32_t max_rows_per_group = 16u);

// Pre-rotates a grouped row plane once: INT8 codes [group_row][k] and one F32 scale per
// 128-wide chunk [group_row][k / 128]. Each row uses the suh of its group's expert.
hipError_t launch_exl3_grouped_activate(
    const void* input,
    const void* suh,
    void* codes,
    float* scales,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    const uint32_t* group_row_base,
    const int32_t* row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_batch_stride,
    hipStream_t stream,
    uint32_t exl3_mod4_packed = 0u);

// Same pre-rotation, but the row value is SwiGLU(gate, up) instead of a stored BF16 row.
hipError_t launch_exl3_grouped_swiglu_activate(
    const void* gate,
    const void* up,
    const void* suh,
    void* codes,
    float* scales,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    const uint32_t* group_row_base,
    const int32_t* row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t gate_row_stride,
    uint32_t up_row_stride,
    uint32_t bf16_intermediate,
    uint64_t suh_batch_stride,
    hipStream_t stream,
    uint32_t exl3_mod4_packed = 0u);

hipError_t launch_exl3_grouped_activate_pair(
    const void* input,
    const void* suh_a,
    const void* suh_b,
    void* codes_a,
    float* scales_a,
    void* codes_b,
    float* scales_b,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_count,
    const uint32_t* group_row_base,
    const int32_t* row_token,
    uint32_t row_capacity,
    uint32_t k,
    uint32_t input_row_stride,
    uint64_t suh_a_batch_stride,
    uint64_t suh_b_batch_stride,
    hipStream_t stream,
    const uint32_t* expert_group_begin = nullptr,
    uint2* chunk_map = nullptr,
    uint32_t* chunk_count = nullptr,
    uint32_t chunk_k_groups = 0u,
    uint32_t chunk_cap = 0u,
    const int32_t* sel_expert = nullptr,
    const int32_t* slot_row_of = nullptr,
    uint32_t tokens = 0u,
    uint32_t top_k = 0u);

hipError_t launch_exl3_mul24_grouped_prerot_up_swiglu_activate(
    const Exl3GemmArgs& up,
    const void* gate_out,
    uint32_t gate_row_stride,
    const void* down_suh,
    uint64_t down_suh_batch_stride,
    void* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate,
    uint32_t grid_x,
    uint32_t grid_z,
    hipStream_t stream,
    Exl3GroupedChunkMap chunk_map = {});

hipError_t launch_exl3_mul24_grouped_prerot_gate_up_swiglu_activate(
    const Exl3GemmArgs& gate,
    const Exl3GemmArgs& up,
    const void* down_suh,
    uint64_t down_suh_batch_stride,
    void* down_codes,
    float* down_scales,
    uint32_t bf16_intermediate,
    uint32_t n_tiles,
    uint32_t grid_x,
    uint32_t grid_z,
    hipStream_t stream,
    Exl3GroupedChunkMap chunk_map = {});

struct Exl3GroupedCombineEpilogue {
    void* packed_bf16 = nullptr;
    const int32_t* row_dst_slot = nullptr;
    uint32_t max_dst_slots = 0u;
    uint32_t row_stride = 0u;
    uint32_t row_capacity = 0u;
};

hipError_t launch_exl3_grouped_combine_prep(
    int32_t* row_dst_slot,
    float* packed_weight,
    uint32_t* tok_count,
    const float* sel_weight,
    const int32_t* slot_row_of,
    uint32_t tokens,
    uint32_t top_k,
    uint32_t row_capacity,
    hipStream_t stream);

hipError_t launch_exl3_mul24_grouped_prerot_down_combine(
    const Exl3GemmArgs& args,
    const Exl3GroupedCombineEpilogue& combine,
    uint32_t n_tiles,
    uint32_t grid_x,
    uint32_t grid_z,
    hipStream_t stream,
    Exl3GroupedChunkMap chunk_map = {});

}  // namespace shelf::kernel
