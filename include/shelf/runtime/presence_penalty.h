#pragma once

#include <shelf/core/status.h>
#include <shelf/inference/scheduling/scheduled_batch.h>
#include <shelf/runtime/batch/device_batch_context.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace shelf::runtime {

inline constexpr uint32_t kMaxTransientPresenceTokens = 4u;

struct PresenceRow {
    const uint32_t* presence_bitset = nullptr;
    float presence_penalty = 0.0f;
    uint32_t presence_row_begin = 0;
    uint32_t presence_spec_step = 0;
    int32_t transient_tokens[kMaxTransientPresenceTokens] = {-1, -1, -1, -1};
    uint32_t transient_token_count = 0u;
};

struct PresenceTokenUpdate {
    uint32_t slot = 0u;
    uint32_t token_id = 0u;
};

struct PresenceSlotSyncState {
    uint32_t generation = 0u;
    uint32_t synced_count = 0u;
    uint64_t prefix_hash = 0u;
};

struct PresenceSlotTransition {
    uint32_t slot = 0u;
    PresenceSlotSyncState next{};
};

struct PresenceSyncPlan {
    std::vector<uint32_t> clear_slots;
    std::vector<PresenceTokenUpdate> updates;
    std::vector<PresenceSlotTransition> transitions;
};

constexpr uint32_t presence_bitset_words(uint32_t vocab_size) noexcept {
    return vocab_size == 0u ? 0u : ((vocab_size - 1u) >> 5) + 1u;
}

bool batch_has_presence_penalty(
    std::span<const ::shelf::scheduling::ScheduledRequest> requests) noexcept;

Status plan_presence_sync(
    std::span<const ::shelf::scheduling::ScheduledRequest> requests,
    uint32_t vocab_size,
    uint32_t max_slots,
    std::span<const PresenceSlotSyncState> current_states,
    PresenceSyncPlan& out_plan);

void commit_presence_sync_states(
    const PresenceSyncPlan& plan,
    std::vector<PresenceSlotSyncState>& states) noexcept;

void invalidate_presence_sync_states(
    const PresenceSyncPlan& plan,
    std::vector<PresenceSlotSyncState>& states) noexcept;

void apply_presence_sync_host(
    const PresenceSyncPlan& plan,
    uint32_t vocab_words,
    uint32_t vocab_size,
    std::vector<uint32_t>& bitsets);

void apply_presence_penalty_host(
    float* logits,
    const PresenceRow* sampling,
    const int32_t* token_ids,
    const uint32_t* output_rows,
    const int32_t* tree_row_parent,
    uint32_t outputs,
    uint32_t vocab_size,
    uint32_t row_stride);

}
