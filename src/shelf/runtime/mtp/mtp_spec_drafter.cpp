#include <shelf/runtime/mtp/mtp_spec_drafter.h>

#include <unordered_map>

namespace shelf::runtime::mtp {
namespace {

class MtpSpecDrafterAdapter final : public ::shelf::runtime::spec::ISpecDrafter {
public:
    MtpSpecDrafterAdapter(const MtpDraftGeometry& geometry,
                          const MtpDrafterConfig& config,
                          uint32_t normed_hidden_width,
                          bool wide_hidden,
                          MtpDrafter* existing_drafter)
        : geometry_(geometry),
          config_(config),
          normed_hidden_width_(normed_hidden_width),
          wide_hidden_(wide_hidden),
          drafter_(existing_drafter) {}

    const char* name() const noexcept override {
        return "mtp";
    }

    ::shelf::runtime::spec::TargetFeedbackRequirements requirements() const override {
        ::shelf::runtime::spec::TargetFeedbackRequirements req{};
        req.needs_normed_final_hidden = true;
        req.normed_hidden_width = normed_hidden_width_;
        req.needs_host_token_ids = false;
        req.supports_tp_sharded_propose = true;
        return req;
    }

    uint64_t reserve_bytes(uint32_t max_concurrent_requests,
                           uint32_t max_seq_len) const override {
        MtpDrafterConfig effective = config_;
        if (effective.max_seq_len == 0u) {
            effective.max_seq_len = max_seq_len;
        }
        const uint64_t per_req = mtp_drafter_reserve_bytes(
            geometry_, effective, 0u, 0u, false, {}, nullptr,
            normed_hidden_width_, wide_hidden_, 0u);
        const uint32_t slots = max_concurrent_requests == 0u ? 1u : max_concurrent_requests;
        return per_req * static_cast<uint64_t>(slots);
    }

    Status initialize(gpu::GpuArena&,
                      hipStream_t,
                      const ::shelf::runtime::spec::TargetDrafterBinding& target) override {
        binding_ = target;
        initialized_ = true;
        return Status::make_ok();
    }

    Status on_sequence_start(state::SequenceSlotId slot,
                             std::span<const int32_t>,
                             hipStream_t) override {
        active_slots_[slot] = true;
        return Status::make_ok();
    }

    Status on_prefix_restored(state::SequenceSlotId slot,
                              uint32_t,
                              const void*,
                              hipStream_t) override {
        active_slots_[slot] = true;
        return Status::make_ok();
    }

    Result<::shelf::runtime::spec::DraftProposal> propose(state::SequenceSlotId slot,
                                                          int32_t,
                                                          hipStream_t) override {
        if (active_slots_.find(slot) == active_slots_.end()) {
            return Status::invalid_state("mtp: sequence slot not registered",
                                         __FILE__, __LINE__);
        }
        ::shelf::runtime::spec::DraftProposal out{};
        out.topology = ::shelf::runtime::spec::VerifyTopology::LinearChain;
        out.num_candidates = 0u;
        return out;
    }

    Status on_verify_accepted(const ::shelf::runtime::spec::VerifyFeedback& feedback,
                              hipStream_t) override {
        if (active_slots_.find(feedback.seq_slot) == active_slots_.end()) {
            return Status::invalid_state("mtp: sequence slot not registered",
                                         __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Status on_sequence_finish(state::SequenceSlotId slot) noexcept override {
        active_slots_.erase(slot);
        return Status::make_ok();
    }

    Status shutdown() noexcept override {
        active_slots_.clear();
        binding_ = {};
        drafter_ = nullptr;
        initialized_ = false;
        return Status::make_ok();
    }

private:
    MtpDraftGeometry geometry_{};
    MtpDrafterConfig config_{};
    uint32_t normed_hidden_width_ = 0u;
    bool wide_hidden_ = false;
    MtpDrafter* drafter_ = nullptr;
    ::shelf::runtime::spec::TargetDrafterBinding binding_{};
    std::unordered_map<state::SequenceSlotId, bool> active_slots_;
    bool initialized_ = false;
};

}

std::unique_ptr<::shelf::runtime::spec::ISpecDrafter> create_mtp_spec_drafter(
    const MtpDraftGeometry& geometry,
    const MtpDrafterConfig& config,
    uint32_t normed_hidden_width,
    bool wide_hidden,
    MtpDrafter* existing_drafter) {
    return std::make_unique<MtpSpecDrafterAdapter>(
        geometry, config, normed_hidden_width, wide_hidden, existing_drafter);
}

}
