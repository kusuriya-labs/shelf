#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::runtime {
using ::shelf::state::GdnStatePool;
using ::shelf::state::GdnStatePoolDeviceView;
using ::shelf::state::SequenceSlotId;

using ::shelf::execution::GdnSpecHistoryDeviceView;
using ::shelf::execution::GdnCompactLogDeviceView;

struct GdnSpecHistory {
    gpu::Tensor conv;
    gpu::Tensor recurrent;

    uint32_t rows = 0u;
    std::size_t conv_state_bytes = 0u;
    std::size_t recurrent_state_bytes = 0u;
    bool initialized = false;
};

std::size_t gdn_compact_log_bytes(const GdnStatePoolDeviceView& pool, uint32_t rows) noexcept;
Result<GdnCompactLogDeviceView> create_gdn_compact_log(
    gpu::GpuArena& arena, const GdnStatePoolDeviceView& pool, uint32_t rows);

Result<GdnSpecHistory> create_gdn_spec_history(
    gpu::GpuArena& arena,
    const GdnStatePool& pool,
    uint32_t rows,
    bool with_recurrent = true);

GdnSpecHistoryDeviceView gdn_spec_history_view(
    const GdnSpecHistory& history,
    uint32_t capture_rows) noexcept;

Status shutdown_gdn_spec_history(GdnSpecHistory& history) noexcept;

Status restore_gdn_spec_history(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    const GdnSpecHistory& history,
    uint32_t history_row,
    hipStream_t stream);

Status restore_gdn_spec_conv(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    const GdnSpecHistory& history,
    uint32_t history_row,
    hipStream_t stream);

Status commit_gdn_compact_log(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    const GdnCompactLogDeviceView& log,
    const ::shelf::runtime::DeviceRequestDescriptor* requests,
    uint32_t rows,
    uint32_t key_heads,
    hipStream_t stream,
    const int32_t* row_indices = nullptr,
    uint32_t log_row_capacity = 0u,
    bool exact_replay = false);

}  // namespace shelf::runtime
