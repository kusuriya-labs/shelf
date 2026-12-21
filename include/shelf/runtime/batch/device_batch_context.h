#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/kernels/types/device_batch_context.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::runtime {

struct DeviceBatchContextStorage {
    gpu::Tensor token_ids;
    gpu::Tensor requests;
    gpu::Tensor row_sequence_slots;
    gpu::Tensor row_positions;
    gpu::Tensor rope_positions;
    gpu::Tensor output_rows;
    gpu::Tensor output_sampling_params;
    gpu::Tensor device_struct;
    uint32_t max_requests = 0;
    uint32_t max_tokens = 0;
};

Result<DeviceBatchContextStorage> create_device_batch_context(
    gpu::GpuArena& arena, uint32_t max_requests, uint32_t max_tokens,
    bool allocate_rope_positions = false);
Status destroy_device_batch_context(DeviceBatchContextStorage& storage) noexcept;
Status launch_prepare_batch_descriptor(DeviceBatchContext* ctx, uint32_t max_requests, hipStream_t stream);
void warm_prepare_batch_descriptor(DeviceBatchContext* ctx, hipStream_t stream);

}
