#pragma once

#include <shelf/core/status.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kMtpBatchOpMaxEntries = 16u;

struct MtpRestoreSpecStateBatchArgs {
    uint32_t count = 0u;
    uint32_t slots[kMtpBatchOpMaxEntries] = {};
    uint32_t rows[kMtpBatchOpMaxEntries] = {};

    uint16_t* qsa_partial_base = nullptr;
    const uint16_t* qsa_hist_partial = nullptr;
    uint32_t* qsa_pool_count_base = nullptr;
    uint32_t* qsa_partial_count_base = nullptr;
    const uint32_t* qsa_hist_counts = nullptr;
    uint32_t qsa_num_states = 0u;
    uint32_t qsa_partial_elems = 0u;
    uint64_t qsa_partial_slot_stride = 0u;
    uint64_t qsa_partial_layer_stride = 0u;
    uint64_t qsa_hist_partial_state_stride = 0u;
    uint64_t qsa_count_slot_stride = 0u;
    uint64_t qsa_count_layer_stride = 0u;
    uint64_t qsa_hist_count_state_stride = 0u;

    uint16_t* ple_base = nullptr;
    const uint16_t* ple_hist_store = nullptr;
    uint32_t ple_num_states = 0u;
    uint32_t ple_history_elems = 0u;
    uint64_t ple_slot_stride = 0u;
    uint64_t ple_layer_stride = 0u;
    uint64_t ple_hist_state_stride = 0u;
};

struct MtpDepthHandoffArgs {
    const int32_t* sampled_in = nullptr;
    int32_t* step_tokens_out = nullptr;
    int32_t* proposals_out = nullptr;
    const uint8_t* hidden_src = nullptr;
    uint8_t* hidden_dst = nullptr;
    uint32_t count = 0u;
    uint32_t row_bytes = 0u;
    uint32_t src_rows[kMtpBatchOpMaxEntries] = {};
};

Status launch_mtp_restore_spec_state_batch(
    const MtpRestoreSpecStateBatchArgs& args,
    hipStream_t stream);

Status launch_mtp_depth_handoff(
    const MtpDepthHandoffArgs& args,
    hipStream_t stream);

}
