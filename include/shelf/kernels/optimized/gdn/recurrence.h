#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/state/gdn_state.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace shelf::kernel {

struct GdnCommitEntry {
    uint32_t slot = 0;
    uint32_t row_begin = 0;
    uint32_t row_count = 0;
};

struct GdnCommitBatch {
    static constexpr uint32_t capacity = 64;
    uint32_t count = 0;
    GdnCommitEntry entries[capacity]{};
    bool anchor_write = false;
};

struct GdnRecurrenceArgs {
    const float* q = nullptr;
    const float* k = nullptr;
    const bf16_t* v = nullptr;
    const bf16_t* a = nullptr;
    const bf16_t* b = nullptr;

    const bf16_t* dt_bias = nullptr;
    const bf16_t* a_log = nullptr;

    ::shelf::state::GdnStateScalar* recurrent_state = nullptr;
    float* output = nullptr;

    const ::shelf::runtime::DeviceRequestDescriptor* requests = nullptr;

    uint32_t num_requests = 0;
    uint32_t actual_rows = 0;
    uint32_t max_request_rows = 0;

    uint32_t q_row_stride = 0;
    uint32_t k_row_stride = 0;
    uint32_t v_row_stride = 0;
    uint32_t a_row_stride = 0;
    uint32_t b_row_stride = 0;
    uint32_t output_row_stride = 0;

    uint32_t state_index = 0;
    uint32_t max_sequences = 0;
    uint32_t num_gdn_states = 0;

    uint32_t key_heads = 0;
    uint32_t num_v_heads = 0;

    uint32_t head_k = 0;
    uint32_t head_v = 0;

    uint64_t recurrent_slot_stride = 0;
    uint64_t recurrent_layer_stride = 0;

    ::shelf::state::GdnStateScalar* recurrent_history = nullptr;
    uint64_t recurrent_history_row_stride = 0;
    uint32_t capture_rows = 0;
    const uint32_t* recurrent_capture_mask = nullptr;

    int32_t row_override = -1;
    uint32_t capture_verify_only = 0;
    const int32_t* row_parent = nullptr;
    uint32_t execution_class_filter = 0;

    float* compact_delta = nullptr;
    float* compact_k = nullptr;
    float* compact_a = nullptr;
    uint64_t compact_delta_layer_stride = 0;
    uint64_t compact_k_layer_stride = 0;
    uint64_t compact_a_layer_stride = 0;
    uint32_t compact_rows = 0;
    const int32_t* compact_row_indices = nullptr;
    uint32_t compact_row_capacity = 0;
    uint32_t compact_exact_replay = 0;
    // 1: the verify kernel does not write the final state back (replay commits it).
    uint32_t skip_state_store = 0;
    uint32_t force_tree_chunk = 0;

    uint32_t commit_row_limit() const noexcept {
        const uint64_t limit = compact_row_indices ? compact_row_capacity : UINT32_MAX;
        return static_cast<uint32_t>(std::min({
            limit, compact_delta_layer_stride / num_v_heads / head_v,
            compact_k_layer_stride / num_v_heads / head_k,
            compact_a_layer_stride / num_v_heads}));
    }
};

hipError_t
launch_gdn_recurrence_f32(
    const GdnRecurrenceArgs& args,
    hipStream_t stream);

hipError_t
launch_gdn_recurrence_f32_wmma(
    const GdnRecurrenceArgs& args, hipStream_t stream,
    void* scratch = nullptr, size_t scratch_bytes = 0);

hipError_t
launch_gdn_recurrence_prefill_chunked(
    const GdnRecurrenceArgs& args, hipStream_t stream,
    void* scratch, size_t scratch_bytes, bool& launched);

hipError_t
launch_gdn_recurrence_f32_decode_vec(
    const GdnRecurrenceArgs& args,
    hipStream_t stream);

hipError_t
launch_gdn_recurrence_f32_decode_vec_verify(
    const GdnRecurrenceArgs& args,
    hipStream_t stream);

hipError_t
launch_gdn_recurrence_f32_decode_vec_commit(
    const GdnRecurrenceArgs& args,
    hipStream_t stream, const GdnCommitBatch& batch = {});

// Experimental: all requests must contain exactly one row, and inputs must be finite.
hipError_t
launch_gdn_recurrence_f32_wmma_single_row_experimental(
    const GdnRecurrenceArgs& args, hipStream_t stream);

hipError_t
launch_gdn_recurrence_f32_wmma_verify(
    const GdnRecurrenceArgs& args,
    hipStream_t stream);

inline constexpr const char* kGdnRecurrenceWmmaLossySymbol =
    "shelf_gdn_recurrence_wmma_lossy";
inline constexpr const char* kGdnRecurrenceWmmaExactSymbol =
    "shelf_gdn_recurrence_wmma_exact";

inline constexpr const char* kGdnRecurrenceWmmaVerifyLossySymbol =
    "shelf_gdn_recurrence_wmma_verify_lossy";
inline constexpr const char* kGdnRecurrenceWmmaVerifyExactSymbol =
    "shelf_gdn_recurrence_wmma_verify_exact";

inline constexpr uint32_t kGdnRecurrenceWmmaThreads = 256u;
inline constexpr uint32_t kGdnRecurrenceWmmaK = 128u;
inline constexpr uint32_t kGdnRecurrenceWmmaVGroup = 64u;
inline constexpr uint32_t kGdnRecurrenceVerifyBatchRows = 64u;
inline constexpr uint32_t kGdnRecurrenceVerifyRowsPerRequest = 8u;
inline constexpr uint32_t kGdnRecurrenceVerifyMaxRequests = 16u;
// Launch-time bound of the verify kernel itself (one block per request, so it is
// not tied to the M32 tuning range above). Batched DFlash2 verify relies on it.
inline constexpr uint32_t kGdnRecurrenceVerifyLaunchMaxRequests = 64u;
inline constexpr uint32_t kGdnRecurrenceVerifyLaunchMaxRows = 512u;

constexpr uint32_t gdn_recurrence_wmma_grid_x(uint32_t num_requests,
                                              uint32_t num_v_heads,
                                              uint32_t head_v) {
    if (num_requests == 0u || num_v_heads == 0u || head_v < kGdnRecurrenceWmmaVGroup)
        return 0u;
    return num_requests * num_v_heads * (head_v / kGdnRecurrenceWmmaVGroup);
}

bool gdn_recurrence_lossy_enabled();

hipError_t
launch_gdn_recurrence_f32_wmma_verify(
    const GdnRecurrenceArgs& args,
    hipStream_t stream);

bool gdn_recurrence_commit_supported(const GdnRecurrenceArgs& args);

hipError_t
launch_gdn_recurrence_f32_wmma_commit(
    const GdnRecurrenceArgs& args,
    hipStream_t stream, const GdnCommitBatch& batch = {});

}  // namespace shelf::kernel
