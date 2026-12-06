#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/inference/state/state_pool.h>
#include <shelf/kernels/state_view_table.h>
#include <shelf/runtime/spec/spec_drafter.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <unordered_map>

namespace shelf::runtime::spec {

inline constexpr uint32_t kNoRollbackRow = std::numeric_limits<uint32_t>::max();

struct VerifyCommit {
    VerifyFeedback feedback{};
    uint32_t rollback_history_row = kNoRollbackRow;
    bool force_rollback = false;
};

struct SpecCoordinatorStats {
    uint64_t rounds = 0u;
    uint64_t proposed_tokens = 0u;
    uint64_t accepted_tokens = 0u;
    uint64_t rollbacks = 0u;
    uint64_t active_sequences = 0u;
};

class SpecDecodeCoordinator {
public:
    SpecDecodeCoordinator() = default;
    ~SpecDecodeCoordinator() noexcept;

    SpecDecodeCoordinator(const SpecDecodeCoordinator&) = delete;
    SpecDecodeCoordinator& operator=(const SpecDecodeCoordinator&) = delete;
    SpecDecodeCoordinator(SpecDecodeCoordinator&&) noexcept = default;
    SpecDecodeCoordinator& operator=(SpecDecodeCoordinator&&) noexcept = default;

    Status attach_drafter(std::unique_ptr<ISpecDrafter> drafter);
    Status initialize(gpu::GpuArena& arena,
                      hipStream_t stream,
                      const TargetDrafterBinding& target);

    Status configure_state_rollback(state::StatePoolSet& state_pools,
                                    gpu::GpuArena& arena,
                                    uint32_t max_verify_rows);
    Status attach_spec_history_set(state::SpecStateHistorySet histories);

    void populate_state_views(kernel::StateViewTable& table) const noexcept;

    bool has_drafter() const noexcept { return drafter_ != nullptr; }
    bool initialized() const noexcept { return initialized_; }
    const char* drafter_name() const noexcept;
    TargetFeedbackRequirements requirements() const;
    uint64_t reserve_bytes(uint32_t max_concurrent_requests, uint32_t max_seq_len) const;

    Status on_sequence_start(state::SequenceSlotId slot,
                             std::span<const int32_t> prompt_tokens,
                             hipStream_t stream);
    Status on_prefix_restored(state::SequenceSlotId slot,
                              uint32_t restored_position,
                              const void* drafter_checkpoint,
                              hipStream_t stream);
    Result<DraftProposal> propose(state::SequenceSlotId slot,
                                  int32_t last_token,
                                  hipStream_t stream);
    Status commit_verify(const VerifyCommit& commit, hipStream_t stream);
    Status on_sequence_finish(state::SequenceSlotId slot) noexcept;

    SpecCoordinatorStats stats() const noexcept { return stats_; }
    Status shutdown() noexcept;

private:
    struct SequenceTrack {
        uint32_t last_proposed = 0u;
    };

    std::unique_ptr<ISpecDrafter> drafter_;
    state::SpecStateHistorySet histories_;
    std::unordered_map<state::SequenceSlotId, SequenceTrack> sequences_;
    SpecCoordinatorStats stats_{};
    bool initialized_ = false;
};

}
