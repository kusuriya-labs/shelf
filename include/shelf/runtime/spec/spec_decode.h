#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/scheduling/stop_tokens.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/runtime/dflash2/dflash2_tree.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::runtime {
using ::shelf::state::GdnStatePool;
using ::shelf::state::GdnStatePoolDeviceView;
using ::shelf::state::SequenceSlotId;

enum class SpecPhase : uint8_t {
    IDLE = 0u,
    DRAFTING = 1u,
    VERIFYING = 2u,
    COMMITTING = 3u,
    ROLLING_BACK = 4u,
};

const char* spec_phase_name(SpecPhase phase) noexcept;

struct SpecVerifyResult {
    uint32_t num_drafts = 0u;
    uint32_t num_accepted_drafts = 0u;
    uint32_t first_reject_index = 0xFFFFFFFFu;
    bool correction_valid = false;
    int32_t correction_token = -1;
    bool bonus_token_valid = false;
    int32_t bonus_token = -1;
    uint32_t num_emitted_tokens = 0u;
    std::vector<int32_t> emitted_tokens;
    uint32_t num_committed_target_tokens = 0u;
    uint32_t num_mtp_drafts = 0xFFFFFFFFu;
};

Status spec_greedy_accept(
    const int32_t* drafts,
    uint32_t num_drafts,
    const int32_t* target_tokens,
    bool bonus_token_enabled,
    SpecVerifyResult& out);

inline bool spec_accept_serial_draft(int32_t sampled, int32_t draft, int32_t stop_after_token) noexcept {
    return sampled == draft && sampled != stop_after_token;
}

bool spec_truncate_after_token(SpecVerifyResult& result, int32_t stop_after_token) noexcept;

bool spec_bound_result(SpecVerifyResult& result, uint32_t remaining_tokens,
                       const shelf::scheduling::StopTokens& stop_tokens);

// Converts an accepted tree path into the same decision form the linear accept produces.
// `tokens` is the tree's token array indexed by row; `walk.rows` includes the anchor and
// every accepted child, and `walk.correction` is the next token after the accepted path.
// A walk that reaches the full draft depth is a bonus token, otherwise it is a correction.
// `drafts` is the draft depth the tree was built from. The caller still applies
// spec_bound_result for stop/limit handling.
Status spec_tree_decision(const std::vector<int32_t>& tokens, const DFlash2TreeWalk& walk,
                          uint32_t drafts, SpecVerifyResult& out);

std::size_t spec_gdn_conv_bytes(const GdnStatePool& pool) noexcept;

std::size_t spec_gdn_recurrent_bytes(const GdnStatePool& pool) noexcept;

Status spec_gdn_snapshot(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    void* conv_dst,
    void* recurrent_dst,
    std::size_t conv_bytes,
    std::size_t recurrent_bytes,
    hipStream_t stream);

Status spec_gdn_restore(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    const void* conv_src,
    const void* recurrent_src,
    std::size_t conv_bytes,
    std::size_t recurrent_bytes,
    hipStream_t stream);

// Conv-only variants: batched DFlash2 verify defers the recurrent state write, so
// only the (small) conv state needs a restore point.
Status spec_gdn_snapshot_conv(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    void* conv_dst,
    std::size_t conv_bytes,
    hipStream_t stream);

Status spec_gdn_restore_conv(
    const GdnStatePool& pool,
    SequenceSlotId slot,
    const void* conv_src,
    std::size_t conv_bytes,
    hipStream_t stream);

}  // namespace shelf::runtime
