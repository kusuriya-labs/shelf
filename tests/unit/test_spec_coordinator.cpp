#include <shelf/runtime/mtp/mtp_spec_drafter.h>
#include <shelf/runtime/spec/spec_coordinator.h>

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

namespace {

int failed = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++failed;
    }
}

class MockSpecStateHistory final : public shelf::state::ISpecStateHistory {
public:
    MockSpecStateHistory(std::uint32_t state_id, std::uint32_t max_rows)
        : state_id_(state_id), max_rows_(max_rows) {}

    std::uint32_t state_id() const noexcept override { return state_id_; }
    std::uint32_t max_rows() const noexcept override { return max_rows_; }
    const void* device_view_ptr() const noexcept override { return &dummy_view_; }

    shelf::Status restore_row(shelf::state::SequenceSlotId dst_slot,
                              std::uint32_t row,
                              hipStream_t) override {
        if (row >= max_rows_) {
            return shelf::Status::out_of_range("mock row out of range", __FILE__, __LINE__);
        }
        ++restore_calls;
        last_slot = dst_slot;
        last_row = row;
        return shelf::Status::make_ok();
    }

    shelf::Status shutdown() noexcept override {
        shut_down = true;
        return shelf::Status::make_ok();
    }

    int dummy_view_ = 42;
    std::uint32_t restore_calls = 0u;
    shelf::state::SequenceSlotId last_slot = 0u;
    std::uint32_t last_row = 0u;
    bool shut_down = false;

private:
    std::uint32_t state_id_ = 0u;
    std::uint32_t max_rows_ = 0u;
};

void test_ngram_coordinator_and_rollback() {
    shelf::runtime::spec::SpecDecodeCoordinator coord;
    expect(!coord.has_drafter(), "initially no drafter");

    shelf::runtime::OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.num_drafts = 4u;
    cfg.min_match = 3u;
    cfg.max_match = 6u;
    expect(coord.attach_drafter(shelf::runtime::spec::create_online_ngram_drafter(cfg)).ok(),
           "attach online_ngram");
    expect(coord.has_drafter(), "has drafter");
    expect(std::string(coord.drafter_name()) == "online_ngram", "drafter name");

    const auto reqs = coord.requirements();
    expect(reqs.needs_host_token_ids, "ngram needs host token ids");
    expect(!reqs.needs_normed_final_hidden, "ngram does not need normed hidden");

    auto gdn_hist_owned = std::make_unique<MockSpecStateHistory>(shelf::state::kStateIdGdn, 8u);
    auto ple_hist_owned = std::make_unique<MockSpecStateHistory>(shelf::state::kStateIdPleConv, 8u);
    auto* gdn_hist = gdn_hist_owned.get();
    auto* ple_hist = ple_hist_owned.get();

    shelf::state::SpecStateHistorySet hset;
    expect(hset.add(std::move(gdn_hist_owned)).ok(), "add mock gdn history");
    expect(hset.add(std::move(ple_hist_owned)).ok(), "add mock ple history");
    expect(coord.attach_spec_history_set(std::move(hset)).ok(), "attach spec history set");

    shelf::kernel::StateViewTable vt{};
    coord.populate_state_views(vt);
    expect(vt.spec_history_as<int>(shelf::state::kStateIdGdn) == &gdn_hist->dummy_view_,
           "state view table gdn history bound");
    expect(vt.spec_history_as<int>(shelf::state::kStateIdPleConv) == &ple_hist->dummy_view_,
           "state view table ple history bound");

    const std::vector<std::int32_t> prompt = {10, 20, 30, 40, 50, 60, 10, 20, 30};
    expect(coord.on_sequence_start(2u, prompt, nullptr).ok(), "on_sequence_start");
    expect(coord.stats().active_sequences == 1u, "1 active sequence");

    auto p1 = coord.propose(2u, -1, nullptr);
    expect(p1.ok(), "propose round 1");
    expect(p1.value().num_candidates >= 3u && p1.value().candidate_tokens_host != nullptr &&
               p1.value().candidate_tokens_host[0] == 40 &&
               p1.value().candidate_tokens_host[1] == 50,
           "expected candidates starting with 40, 50");

    shelf::runtime::spec::VerifyCommit partial{};
    partial.feedback.seq_slot = 2u;
    partial.feedback.accepted_count = 1u;
    partial.feedback.bonus_token = 99;
    partial.rollback_history_row = 3u;
    expect(coord.commit_verify(partial, nullptr).ok(), "commit partial verify");
    expect(gdn_hist->restore_calls == 1u && gdn_hist->last_slot == 2u && gdn_hist->last_row == 3u,
           "gdn history restored on partial accept");
    expect(ple_hist->restore_calls == 1u && ple_hist->last_slot == 2u && ple_hist->last_row == 3u,
           "ple history restored on partial accept");
    expect(coord.stats().rollbacks == 1u, "1 rollback counted");
    expect(coord.stats().accepted_tokens == 1u, "1 accepted token counted");

    expect(coord.on_prefix_restored(2u, 4u, nullptr, nullptr).ok(), "on_prefix_restored");
    const std::vector<std::int32_t> prompt2 = {1, 2, 3, 4, 5, 1, 2, 3};
    expect(coord.on_sequence_start(2u, prompt2, nullptr).ok(), "restart slot 2");
    auto p2 = coord.propose(2u, -1, nullptr);
    expect(p2.ok() && p2.value().num_candidates >= 2u && p2.value().candidate_tokens_host != nullptr &&
               p2.value().candidate_tokens_host[0] == 4 &&
               p2.value().candidate_tokens_host[1] == 5,
           "propose round 2 starts with 4, 5");

    const std::uint32_t full_count = p2.ok() ? p2.value().num_candidates : 0u;
    shelf::runtime::spec::VerifyCommit full{};
    full.feedback.seq_slot = 2u;
    full.feedback.accepted_count = full_count;
    full.feedback.bonus_token = 77;
    full.rollback_history_row = 5u;
    expect(coord.commit_verify(full, nullptr).ok(), "commit full verify");
    expect(gdn_hist->restore_calls == 1u && ple_hist->restore_calls == 1u,
           "no rollback on full accept");
    expect(coord.stats().rollbacks == 1u, "rollback count unchanged");
    expect(coord.stats().accepted_tokens == 1u + full_count, "total accepted tokens matches");

    expect(coord.on_sequence_finish(2u).ok(), "on_sequence_finish");
    expect(coord.stats().active_sequences == 0u, "0 active sequences");
    expect(coord.shutdown().ok(), "coordinator shutdown");
}

void test_dflash2_and_mtp_coordinators() {
    shelf::runtime::spec::SpecDecodeCoordinator coord;
    shelf::runtime::DFlash2SpecDecoderConfig df_cfg{};
    df_cfg.num_drafts = 6u;
    df_cfg.tree = true;
    df_cfg.host_token_ids = true;
    expect(coord.attach_drafter(shelf::runtime::spec::create_dflash2_drafter(
               df_cfg, {4u, 12u, 20u}, true)).ok(), "attach dflash2");
    expect(std::string(coord.drafter_name()) == "dflash2", "dflash2 name");
    const auto df_req = coord.requirements();
    expect(df_req.layer_hidden_taps.size() == 3u, "3 tap layers");
    expect(df_req.needs_host_token_ids, "dflash2 host token ids");
    expect(df_req.supports_tp_sharded_propose, "dflash2 tp sharded propose");
    expect(coord.reserve_bytes(4u, 2048u) > 0u, "dflash2 reserve bytes > 0");
    expect(coord.on_sequence_start(0u, {}, nullptr).ok(), "dflash2 start");
    auto df_prop = coord.propose(0u, 1, nullptr);
    expect(df_prop.ok() && df_prop.value().topology == shelf::runtime::spec::VerifyTopology::TokenTree,
           "dflash2 tree topology");

    shelf::runtime::mtp::MtpDraftGeometry geom{};
    geom.hidden_size = 1024u;
    geom.vocab_size = 32000u;
    geom.num_hidden_layers = 16u;
    geom.num_key_value_heads = 2u;
    geom.attention_head_dim = 128u;
    shelf::runtime::mtp::MtpDrafterConfig mtp_cfg{};
    mtp_cfg.num_drafts = 4u;
    mtp_cfg.max_seq_len = 512u;
    expect(coord.attach_drafter(shelf::runtime::mtp::create_mtp_spec_drafter(
               geom, mtp_cfg, 2048u, true)).ok(), "re-attach mtp");
    expect(std::string(coord.drafter_name()) == "mtp", "mtp name");
    const auto mtp_req = coord.requirements();
    expect(mtp_req.needs_normed_final_hidden && mtp_req.normed_hidden_width == 2048u,
           "mtp normed hidden requirement");
    expect(coord.on_sequence_start(1u, {}, nullptr).ok(), "mtp start");
    auto mtp_prop = coord.propose(1u, 1, nullptr);
    expect(mtp_prop.ok() && mtp_prop.value().topology == shelf::runtime::spec::VerifyTopology::LinearChain,
           "mtp linear topology");
    expect(coord.shutdown().ok(), "shutdown mtp coordinator");
}

}

int main() {
    test_ngram_coordinator_and_rollback();
    test_dflash2_and_mtp_coordinators();
    if (failed != 0) {
        std::fprintf(stderr, "test_spec_coordinator: %d failures\n", failed);
        return 1;
    }
    std::printf("test_spec_coordinator: PASS\n");
    return 0;
}
