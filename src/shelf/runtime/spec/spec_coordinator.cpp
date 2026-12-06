#include <shelf/runtime/spec/spec_coordinator.h>

#include <algorithm>
#include <utility>

namespace shelf::runtime::spec {

SpecDecodeCoordinator::~SpecDecodeCoordinator() noexcept {
    (void)shutdown();
}

Status SpecDecodeCoordinator::attach_drafter(std::unique_ptr<ISpecDrafter> drafter) {
    if (drafter == nullptr) {
        return Status::invalid_argument("spec coordinator: null drafter", __FILE__, __LINE__);
    }
    if (drafter_ != nullptr) {
        Status st = shutdown();
        if (!st.ok()) return st;
    }
    drafter_ = std::move(drafter);
    initialized_ = false;
    stats_ = {};
    return Status::make_ok();
}

Status SpecDecodeCoordinator::initialize(gpu::GpuArena& arena,
                                         hipStream_t stream,
                                         const TargetDrafterBinding& target) {
    if (drafter_ == nullptr) {
        return Status::invalid_state("spec coordinator: no drafter attached", __FILE__, __LINE__);
    }
    Status st = drafter_->initialize(arena, stream, target);
    if (!st.ok()) return st;
    initialized_ = true;
    return Status::make_ok();
}

Status SpecDecodeCoordinator::configure_state_rollback(state::StatePoolSet& state_pools,
                                                       gpu::GpuArena& arena,
                                                       uint32_t max_verify_rows) {
    if (max_verify_rows == 0u) {
        return Status::invalid_argument("spec coordinator: max_verify_rows must be positive",
                                        __FILE__, __LINE__);
    }
    Status old_st = histories_.shutdown();
    if (!old_st.ok()) return old_st;
    auto res = state_pools.create_spec_histories(arena, max_verify_rows);
    if (!res.ok()) return res.status();
    histories_ = res.release();
    return Status::make_ok();
}

Status SpecDecodeCoordinator::attach_spec_history_set(state::SpecStateHistorySet histories) {
    Status old_st = histories_.shutdown();
    if (!old_st.ok()) return old_st;
    histories_ = std::move(histories);
    return Status::make_ok();
}

void SpecDecodeCoordinator::populate_state_views(kernel::StateViewTable& table) const noexcept {
    histories_.populate_spec_history_views(table);
}

const char* SpecDecodeCoordinator::drafter_name() const noexcept {
    return drafter_ != nullptr ? drafter_->name() : "";
}

TargetFeedbackRequirements SpecDecodeCoordinator::requirements() const {
    if (drafter_ == nullptr) return TargetFeedbackRequirements{};
    return drafter_->requirements();
}

uint64_t SpecDecodeCoordinator::reserve_bytes(uint32_t max_concurrent_requests,
                                              uint32_t max_seq_len) const {
    if (drafter_ == nullptr) return 0u;
    return drafter_->reserve_bytes(max_concurrent_requests, max_seq_len);
}

Status SpecDecodeCoordinator::on_sequence_start(state::SequenceSlotId slot,
                                                std::span<const int32_t> prompt_tokens,
                                                hipStream_t stream) {
    if (drafter_ == nullptr) {
        return Status::invalid_state("spec coordinator: no drafter attached", __FILE__, __LINE__);
    }
    Status st = drafter_->on_sequence_start(slot, prompt_tokens, stream);
    if (!st.ok()) return st;
    sequences_[slot] = SequenceTrack{};
    stats_.active_sequences = static_cast<uint64_t>(sequences_.size());
    return Status::make_ok();
}

Status SpecDecodeCoordinator::on_prefix_restored(state::SequenceSlotId slot,
                                                 uint32_t restored_position,
                                                 const void* drafter_checkpoint,
                                                 hipStream_t stream) {
    if (drafter_ == nullptr) {
        return Status::invalid_state("spec coordinator: no drafter attached", __FILE__, __LINE__);
    }
    Status st = drafter_->on_prefix_restored(slot, restored_position, drafter_checkpoint, stream);
    if (!st.ok()) return st;
    sequences_[slot] = SequenceTrack{};
    stats_.active_sequences = static_cast<uint64_t>(sequences_.size());
    return Status::make_ok();
}

Result<DraftProposal> SpecDecodeCoordinator::propose(state::SequenceSlotId slot,
                                                     int32_t last_token,
                                                     hipStream_t stream) {
    if (drafter_ == nullptr) {
        return Status::invalid_state("spec coordinator: no drafter attached", __FILE__, __LINE__);
    }
    auto res = drafter_->propose(slot, last_token, stream);
    if (!res.ok()) return res.status();
    const DraftProposal& proposal = res.value();
    sequences_[slot].last_proposed = proposal.num_candidates;
    if (proposal.num_candidates > 0u) {
        ++stats_.rounds;
        stats_.proposed_tokens += proposal.num_candidates;
    }
    return res;
}

Status SpecDecodeCoordinator::commit_verify(const VerifyCommit& commit, hipStream_t stream) {
    if (drafter_ == nullptr) {
        return Status::invalid_state("spec coordinator: no drafter attached", __FILE__, __LINE__);
    }
    const auto it = sequences_.find(commit.feedback.seq_slot);
    const uint32_t proposed = it != sequences_.end() ? it->second.last_proposed : 0u;
    const uint32_t accepted = std::min(commit.feedback.accepted_count, proposed);
    const bool needs_rollback =
        commit.force_rollback || (proposed > 0u && accepted < proposed);

    if (needs_rollback && commit.rollback_history_row != kNoRollbackRow &&
        !histories_.all().empty()) {
        Status rb = histories_.restore_all(
            commit.feedback.seq_slot, commit.rollback_history_row, stream);
        if (!rb.ok()) return rb;
        ++stats_.rollbacks;
    }

    Status st = drafter_->on_verify_accepted(commit.feedback, stream);
    if (!st.ok()) return st;

    stats_.accepted_tokens += accepted;
    if (it != sequences_.end()) {
        it->second.last_proposed = 0u;
    }
    return Status::make_ok();
}

Status SpecDecodeCoordinator::on_sequence_finish(state::SequenceSlotId slot) noexcept {
    sequences_.erase(slot);
    stats_.active_sequences = static_cast<uint64_t>(sequences_.size());
    if (drafter_ == nullptr) return Status::make_ok();
    return drafter_->on_sequence_finish(slot);
}

Status SpecDecodeCoordinator::shutdown() noexcept {
    Status first_err = Status::make_ok();
    sequences_.clear();
    stats_.active_sequences = 0u;
    initialized_ = false;
    if (drafter_ != nullptr) {
        Status st = drafter_->shutdown();
        if (!st.ok() && first_err.ok()) first_err = st;
        drafter_.reset();
    }
    Status hst = histories_.shutdown();
    if (!hst.ok() && first_err.ok()) first_err = hst;
    return first_err;
}

}
