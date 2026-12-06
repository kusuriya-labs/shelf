#include <shelf/runtime/mtp/mtp_spec_drafter.h>
#include <shelf/runtime/spec/spec_drafter.h>

#include <array>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace spec = shelf::runtime::spec;
namespace mtp = shelf::runtime::mtp;

namespace {

int g_passed = 0;
int g_failed = 0;

void check(bool condition, const char* message) {
    if (condition) {
        ++g_passed;
    } else {
        ++g_failed;
        std::printf("FAIL: %s\n", message);
    }
}

void test_online_ngram_drafter() {
    shelf::runtime::OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.num_drafts = 4u;
    cfg.min_match = 3u;
    cfg.max_match = 6u;

    std::unique_ptr<spec::ISpecDrafter> drafter = spec::create_online_ngram_drafter(cfg);
    check(drafter != nullptr, "online_ngram factory returned null");
    check(std::strcmp(drafter->name(), "online_ngram") == 0, "online_ngram name mismatch");

    const spec::TargetFeedbackRequirements req = drafter->requirements();
    check(!req.needs_normed_final_hidden, "online_ngram does not need final hidden");
    check(req.normed_hidden_width == 0u, "online_ngram normed width is 0");
    check(req.layer_hidden_taps.empty(), "online_ngram has no layer taps");
    check(req.needs_host_token_ids, "online_ngram needs host token ids");
    check(!req.supports_tp_sharded_propose, "online_ngram is host-side");
    check(drafter->reserve_bytes(4u, 4096u) == 0u, "online_ngram reserves 0 GPU bytes");

    auto missing = drafter->propose(99u, 10, nullptr);
    check(!missing.ok(), "propose on unregistered slot must fail");

    const std::array<int32_t, 12> prompt = {
        10, 20, 30, 40, 50, 60, 70, 10, 20, 30, 40, 50
    };
    check(drafter->on_sequence_start(1u, prompt, nullptr).ok(), "online_ngram start");

    auto proposal = drafter->propose(1u, -1, nullptr);
    check(proposal.ok(), "online_ngram propose ok");
    if (proposal.ok()) {
        check(proposal.value().topology == spec::VerifyTopology::LinearChain,
              "online_ngram topology is LinearChain");
        check(proposal.value().num_candidates > 0u, "online_ngram matched repeating pattern");
        check(proposal.value().candidate_tokens_host != nullptr, "online_ngram host tokens set");
        if (proposal.value().num_candidates >= 2u &&
            proposal.value().candidate_tokens_host != nullptr) {
            check(proposal.value().candidate_tokens_host[0] == 60,
                  "online_ngram first candidate is 60");
            check(proposal.value().candidate_tokens_host[1] == 70,
                  "online_ngram second candidate is 70");
        }
    }

    spec::VerifyFeedback fb{};
    fb.seq_slot = 1u;
    fb.accepted_count = 2u;
    fb.bonus_token = 80;
    check(drafter->on_verify_accepted(fb, nullptr).ok(), "online_ngram verify accepted");
    check(drafter->on_prefix_restored(1u, 12u, nullptr, nullptr).ok(),
          "online_ngram prefix restored");
    check(drafter->on_sequence_finish(1u).ok(), "online_ngram sequence finish");
    check(!drafter->propose(1u, 10, nullptr).ok(),
          "online_ngram propose after finish must fail");
    check(drafter->shutdown().ok(), "online_ngram shutdown");
}

void test_dflash2_drafter() {
    shelf::runtime::DFlash2SpecDecoderConfig cfg{};
    cfg.num_drafts = 8u;
    cfg.tree = true;
    cfg.tree_extra = 4u;
    cfg.host_token_ids = false;

    const std::vector<uint32_t> taps = {2u, 10u, 18u, 26u, 34u};
    std::unique_ptr<spec::ISpecDrafter> drafter =
        spec::create_dflash2_drafter(cfg, taps, true, nullptr, nullptr);
    check(drafter != nullptr, "dflash2 factory returned null");
    check(std::strcmp(drafter->name(), "dflash2") == 0, "dflash2 name mismatch");

    const spec::TargetFeedbackRequirements req = drafter->requirements();
    check(!req.needs_normed_final_hidden, "dflash2 does not need final hidden");
    check(req.normed_hidden_width == 0u, "dflash2 normed width is 0");
    check(req.layer_hidden_taps == taps, "dflash2 taps preserved");
    check(!req.needs_host_token_ids, "dflash2 host token flag preserved");
    check(req.supports_tp_sharded_propose, "dflash2 tp sharded flag preserved");
    check(drafter->reserve_bytes(4u, 8192u) > 0u, "dflash2 reserve_bytes > 0");

    check(!drafter->propose(3u, 42, nullptr).ok(),
          "dflash2 propose before start must fail");
    const std::array<int32_t, 3> prompt = {1, 2, 3};
    check(drafter->on_sequence_start(3u, prompt, nullptr).ok(), "dflash2 start");
    auto prop = drafter->propose(3u, 42, nullptr);
    check(prop.ok(), "dflash2 propose ok");
    if (prop.ok()) {
        check(prop.value().topology == spec::VerifyTopology::TokenTree,
              "dflash2 tree topology");
    }
    spec::VerifyFeedback fb{};
    fb.seq_slot = 3u;
    fb.accepted_count = 1u;
    fb.bonus_token = 99;
    check(drafter->on_verify_accepted(fb, nullptr).ok(), "dflash2 verify accepted");
    check(drafter->on_sequence_finish(3u).ok(), "dflash2 finish");
    check(!drafter->on_verify_accepted(fb, nullptr).ok(),
          "dflash2 verify after finish must fail");
    check(drafter->shutdown().ok(), "dflash2 shutdown");
}

void test_mtp_drafter() {
    mtp::MtpDraftGeometry geom{};
    geom.hidden_size = 2048u;
    geom.vocab_size = 151936u;
    geom.num_hidden_layers = 32u;
    geom.num_key_value_heads = 2u;
    geom.attention_head_dim = 256u;

    mtp::MtpDrafterConfig cfg{};
    cfg.num_drafts = 4u;
    cfg.max_seq_len = 4096u;
    cfg.page_tokens = 16u;
    cfg.max_batch_rows = 32u;

    std::unique_ptr<spec::ISpecDrafter> drafter =
        mtp::create_mtp_spec_drafter(geom, cfg, 2048u, false, nullptr);
    check(drafter != nullptr, "mtp factory returned null");
    check(std::strcmp(drafter->name(), "mtp") == 0, "mtp name mismatch");

    const spec::TargetFeedbackRequirements req = drafter->requirements();
    check(req.needs_normed_final_hidden, "mtp needs normed final hidden");
    check(req.normed_hidden_width == 2048u, "mtp normed width matches");
    check(req.layer_hidden_taps.empty(), "mtp has no intermediate layer taps");
    check(!req.needs_host_token_ids, "mtp does not require host tokens");
    check(req.supports_tp_sharded_propose, "mtp supports tp sharded propose");
    check(drafter->reserve_bytes(2u, 4096u) > 0u, "mtp reserve_bytes > 0");
    check(drafter->reserve_bytes(2u, 4096u) > drafter->reserve_bytes(1u, 4096u),
          "mtp reserve scales with concurrency");

    check(!drafter->propose(7u, 5, nullptr).ok(), "mtp propose before start must fail");
    const std::array<int32_t, 2> prompt = {11, 22};
    check(drafter->on_sequence_start(7u, prompt, nullptr).ok(), "mtp start");
    auto prop = drafter->propose(7u, 5, nullptr);
    check(prop.ok(), "mtp propose ok");
    if (prop.ok()) {
        check(prop.value().topology == spec::VerifyTopology::LinearChain,
              "mtp topology is LinearChain");
    }
    spec::VerifyFeedback fb{};
    fb.seq_slot = 7u;
    fb.accepted_count = 1u;
    fb.bonus_token = 33;
    check(drafter->on_verify_accepted(fb, nullptr).ok(), "mtp verify accepted");
    check(drafter->on_prefix_restored(7u, 2u, nullptr, nullptr).ok(), "mtp prefix restored");
    check(drafter->on_sequence_finish(7u).ok(), "mtp finish");
    check(!drafter->propose(7u, 5, nullptr).ok(), "mtp propose after finish must fail");
    check(drafter->shutdown().ok(), "mtp shutdown");
}

}

int main() {
    test_online_ngram_drafter();
    test_dflash2_drafter();
    test_mtp_drafter();
    std::printf("test_spec_drafter: passed=%d failed=%d\n", g_passed, g_failed);
    return g_failed == 0 ? 0 : 1;
}
