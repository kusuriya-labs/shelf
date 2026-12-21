#include <shelf/runtime/spec/spec_drafter.h>

#include <shelf/runtime/dflash2/dflash2_spec_decoder.h>
#include <shelf/runtime/executor.h>

#include <algorithm>
#include <unordered_map>

namespace shelf::runtime::spec {
namespace {

class OnlineNgramDrafter final : public ISpecDrafter {
public:
    explicit OnlineNgramDrafter(const OnlineNgramConfig& config)
        : config_(config) {
        config_.enabled = true;
        if (config_.num_drafts == 0u) {
            config_.num_drafts = 8u;
        }
        if (config_.min_match == 0u) {
            config_.min_match = 3u;
        }
    }

    const char* name() const noexcept override {
        return "online_ngram";
    }

    TargetFeedbackRequirements requirements() const override {
        TargetFeedbackRequirements req{};
        req.needs_normed_final_hidden = false;
        req.normed_hidden_width = 0u;
        req.needs_host_token_ids = true;
        req.supports_tp_sharded_propose = false;
        return req;
    }

    uint64_t reserve_bytes(uint32_t, uint32_t) const override {
        return 0u;
    }

    Status initialize(gpu::GpuArena&,
                      hipStream_t,
                      const TargetDrafterBinding& target) override {
        binding_ = target;
        initialized_ = true;
        return Status::make_ok();
    }

    Status on_sequence_start(state::SequenceSlotId slot,
                             std::span<const int32_t> prompt_tokens,
                             hipStream_t) override {
        SlotState& st = slots_[slot];
        st.matcher.configure(config_);
        st.matcher.reset();
        st.matcher.ingest_span(prompt_tokens);
        st.last_proposal = {};
        return Status::make_ok();
    }

    Status on_prefix_restored(state::SequenceSlotId slot,
                              uint32_t,
                              const void*,
                              hipStream_t) override {
        SlotState& st = slots_[slot];
        st.matcher.configure(config_);
        st.last_proposal = {};
        return Status::make_ok();
    }

    Result<DraftProposal> propose(state::SequenceSlotId slot,
                                  int32_t last_token,
                                  hipStream_t) override {
        auto it = slots_.find(slot);
        if (it == slots_.end()) {
            return Status::invalid_state("online_ngram: sequence slot not registered",
                                         __FILE__, __LINE__);
        }
        SlotState& st = it->second;
        if (last_token >= 0) {
            st.matcher.ingest(last_token);
        }
        st.last_proposal = st.matcher.propose(config_.num_drafts, false);
        DraftProposal out{};
        out.topology = VerifyTopology::LinearChain;
        if (st.last_proposal.hit && st.last_proposal.count > 0u) {
            out.num_candidates = st.last_proposal.count;
            out.candidate_tokens_host = st.last_proposal.tokens.data();
        }
        return out;
    }

    Status on_verify_accepted(const VerifyFeedback& feedback,
                              hipStream_t) override {
        auto it = slots_.find(feedback.seq_slot);
        if (it == slots_.end()) {
            return Status::make_ok();
        }
        SlotState& st = it->second;
        const uint32_t proposed = st.last_proposal.hit ? st.last_proposal.count : 0u;
        const uint32_t accepted = std::min(feedback.accepted_count, proposed);
        if (!feedback.accepted_tokens_host.empty()) {
            st.matcher.ingest_span(feedback.accepted_tokens_host);
        } else {
            for (uint32_t i = 0u; i < accepted; ++i) {
                st.matcher.ingest(st.last_proposal.tokens[i]);
            }
        }
        if (feedback.bonus_token >= 0) {
            st.matcher.ingest(feedback.bonus_token);
        }
        st.last_proposal = {};
        return Status::make_ok();
    }

    Status on_sequence_finish(state::SequenceSlotId slot) noexcept override {
        slots_.erase(slot);
        return Status::make_ok();
    }

    Status shutdown() noexcept override {
        slots_.clear();
        binding_ = {};
        initialized_ = false;
        return Status::make_ok();
    }

private:
    struct SlotState {
        OnlineNgramMatcher matcher;
        OnlineNgramProposal last_proposal{};
    };

    OnlineNgramConfig config_{};
    TargetDrafterBinding binding_{};
    std::unordered_map<state::SequenceSlotId, SlotState> slots_;
    bool initialized_ = false;
};

class DFlash2DrafterAdapter final : public ISpecDrafter {
public:
    DFlash2DrafterAdapter(const DFlash2SpecDecoderConfig& config,
                          std::vector<uint32_t> target_layer_taps,
                          bool supports_tp_sharded_propose,
                          dflash2::DFlash2Executor* draft_executor,
                          dflash2::DFlash2ContextState* context)
        : config_(config),
          target_layer_taps_(std::move(target_layer_taps)),
          supports_tp_sharded_propose_(supports_tp_sharded_propose),
          draft_executor_(draft_executor),
          context_(context) {}

    const char* name() const noexcept override {
        return "dflash2";
    }

    TargetFeedbackRequirements requirements() const override {
        TargetFeedbackRequirements req{};
        req.needs_normed_final_hidden = false;
        req.normed_hidden_width = 0u;
        req.layer_hidden_taps = target_layer_taps_;
        req.needs_host_token_ids = config_.host_token_ids;
        req.supports_tp_sharded_propose = supports_tp_sharded_propose_;
        return req;
    }

    uint64_t reserve_bytes(uint32_t max_concurrent_requests,
                           uint32_t) const override {
        const uint32_t sessions = max_concurrent_requests == 0u ? 1u : max_concurrent_requests;
        const uint32_t rows = dflash2_batch_max_rows(
            config_.num_drafts + 1u, config_.num_drafts, sessions, sessions,
            config_.tree ? config_.num_drafts + 1u + config_.tree_extra : 0u);
        return static_cast<uint64_t>(rows) * sizeof(int32_t) * 3u;
    }

    Status initialize(gpu::GpuArena&,
                      hipStream_t,
                      const TargetDrafterBinding& target) override {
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

    Result<DraftProposal> propose(state::SequenceSlotId slot,
                                  int32_t,
                                  hipStream_t) override {
        if (active_slots_.find(slot) == active_slots_.end()) {
            return Status::invalid_state("dflash2: sequence slot not registered",
                                         __FILE__, __LINE__);
        }
        DraftProposal out{};
        out.topology = config_.tree ? VerifyTopology::TokenTree : VerifyTopology::LinearChain;
        out.num_candidates = 0u;
        return out;
    }

    Status on_verify_accepted(const VerifyFeedback& feedback,
                              hipStream_t) override {
        if (active_slots_.find(feedback.seq_slot) == active_slots_.end()) {
            return Status::invalid_state("dflash2: sequence slot not registered",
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
        draft_executor_ = nullptr;
        context_ = nullptr;
        initialized_ = false;
        return Status::make_ok();
    }

private:
    DFlash2SpecDecoderConfig config_{};
    std::vector<uint32_t> target_layer_taps_;
    bool supports_tp_sharded_propose_ = false;
    dflash2::DFlash2Executor* draft_executor_ = nullptr;
    dflash2::DFlash2ContextState* context_ = nullptr;
    TargetDrafterBinding binding_{};
    std::unordered_map<state::SequenceSlotId, bool> active_slots_;
    bool initialized_ = false;
};

}

std::unique_ptr<ISpecDrafter> create_online_ngram_drafter(const OnlineNgramConfig& config) {
    return std::make_unique<OnlineNgramDrafter>(config);
}

std::unique_ptr<ISpecDrafter> create_dflash2_drafter(
    const DFlash2SpecDecoderConfig& config,
    std::vector<uint32_t> target_layer_taps,
    bool supports_tp_sharded_propose,
    dflash2::DFlash2Executor* draft_executor,
    dflash2::DFlash2ContextState* context) {
    return std::make_unique<DFlash2DrafterAdapter>(
        config, std::move(target_layer_taps), supports_tp_sharded_propose,
        draft_executor, context);
}

}
