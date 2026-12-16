#include <shelf/runtime/dflash2_spec_decoder.h>
#include <shelf/runtime/continuous_batcher.h>
#include <shelf/runtime/spec_decode.h>
#include <shelf/runtime/spec_verify_options.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::printf("FAIL: %s\n", msg.c_str());
    }
}

using shelf::runtime::SpecPhase;
using shelf::runtime::SpecVerifyResult;

bool tokens_equal(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    return a == b;
}

void expect_result(
    const char* name,
    const std::vector<int32_t>& drafts,
    const std::vector<int32_t>& target_tokens,
    bool bonus_enabled,
    uint32_t expected_accepted,
    uint32_t expected_first_reject,
    bool expected_correction,
    int32_t expected_correction_token,
    bool expected_bonus,
    int32_t expected_bonus_token,
    const std::vector<int32_t>& expected_emitted,
    uint32_t expected_committed,
    const char* expected_name) {

    SpecVerifyResult out;
    auto st = shelf::runtime::spec_greedy_accept(
        drafts.empty() ? nullptr : drafts.data(),
        static_cast<uint32_t>(drafts.size()),
        target_tokens.data(),
        bonus_enabled,
        out);
    check(st.ok(), std::string(name) + ": accept ok");
    check(std::string(shelf::runtime::spec_phase_name(SpecPhase::IDLE)) == "IDLE",
          std::string(name) + ": phase name IDLE");
    (void)expected_name;
    check(out.num_drafts == drafts.size(), std::string(name) + ": num_drafts");
    check(out.num_accepted_drafts == expected_accepted, std::string(name) + ": num_accepted");
    check(out.first_reject_index == expected_first_reject, std::string(name) + ": first_reject");
    check(out.correction_valid == expected_correction, std::string(name) + ": correction_valid");
    if (expected_correction) {
        check(out.correction_token == expected_correction_token, std::string(name) + ": correction_token");
    }
    check(out.bonus_token_valid == expected_bonus, std::string(name) + ": bonus_valid");
    if (expected_bonus) {
        check(out.bonus_token == expected_bonus_token, std::string(name) + ": bonus_token");
    }
    check(tokens_equal(out.emitted_tokens, expected_emitted), std::string(name) + ": emitted");
    check(out.num_emitted_tokens == expected_emitted.size(), std::string(name) + ": emitted_count");
    check(out.num_committed_target_tokens == expected_committed, std::string(name) + ": committed");
}


// The tree decision is the same contract as the linear accept: an accepted path emits its
// tokens in order, a full-depth walk is a bonus token, and a shorter walk is a correction.
void expect_tree_decision(const char* name, const std::vector<int32_t>& tokens,
                          const std::vector<int32_t>& parents,
                          const std::vector<int32_t>& target, uint32_t drafts,
                          uint32_t expected_accepted, bool expected_bonus,
                          int32_t expected_correction,
                          const std::vector<int32_t>& expected_emitted) {
    shelf::runtime::DFlash2TreeWalk walk;
    check(shelf::runtime::walk_dflash2_tree(tokens, parents, target, walk),
          std::string(name) + ": walk ok");
    SpecVerifyResult out;
    auto st = shelf::runtime::spec_tree_decision(tokens, walk, drafts, out);
    check(st.ok(), std::string(name) + ": decision ok");
    check(out.num_drafts == drafts, std::string(name) + ": num_drafts");
    check(out.num_accepted_drafts == expected_accepted, std::string(name) + ": accepted");
    check(out.bonus_token_valid == expected_bonus, std::string(name) + ": bonus_valid");
    check(out.correction_valid == !expected_bonus, std::string(name) + ": correction_valid");
    if (!expected_bonus) {
        check(out.correction_token == expected_correction, std::string(name) + ": correction");
    } else {
        check(out.bonus_token == expected_correction, std::string(name) + ": bonus");
    }
    check(tokens_equal(out.emitted_tokens, expected_emitted), std::string(name) + ": emitted");
    check(out.num_emitted_tokens == expected_emitted.size(), std::string(name) + ": emitted_count");
    check(out.num_committed_target_tokens == expected_accepted + 1u,
          std::string(name) + ": committed");
}

// The KV trim primitive keeps the ceil-div and rollback together. A zero page size is a
// configuration error, and the page count never rounds down.
void expect_pages_for_tokens(const char* name, uint32_t tokens, uint32_t page_tokens,
                             uint32_t expected) {
    check(shelf::runtime::spec_pages_for_tokens(tokens, page_tokens) == expected,
          std::string(name) + ": pages");
}
void check_committed_target_options() {
    namespace rt = shelf::runtime;
    struct TargetHook final : rt::TpBatchHook {
        unsigned prefills = 0;
        unsigned decodes = 0;
        shelf::Status on_sequence_created(const rt::PagedSequenceState&) override { return shelf::Status::make_ok(); }
        shelf::Status on_sequence_released(const rt::PagedSequenceState&) override { return shelf::Status::make_ok(); }
        shelf::Result<rt::BatchExecutionOutput> on_execute(const rt::ScheduledBatch&) override {
            return shelf::Status::invalid_state("rank options missing", __FILE__, __LINE__);
        }
        shelf::Result<rt::BatchExecutionOutput> on_execute(
            const rt::ScheduledBatch& batch, const rt::ExecuteBatchOptions* options) override {
            const bool prefill = batch.num_prefill_requests == 1u;
            prefills += prefill;
            decodes += batch.num_decode_requests;
            const rt::ExecuteBatchOptions empty{};
            for (unsigned r = 0; r < 2u; ++r) {
                const auto& opt = options[r];
                check(opt.gdn_spec_history == empty.gdn_spec_history &&
                      opt.gdn_compact == empty.gdn_compact &&
                      opt.qsa_spec_history == empty.qsa_spec_history &&
                      opt.ple_conv_history == empty.ple_conv_history,
                      "確定する行には検証履歴を渡さない");
                check(opt.tp_graph_replay_only == !prefill, "単一 decode で TP Graph を再利用する");
                if (prefill) {
                    const auto& plan = opt.prefix_capture;
                    check(plan.request_count == 1u && plan.requests &&
                          plan.requests->capture_rows == 3u && plan.requests->destination_slot == 2u,
                          "prefill の各 rank に prefix 境界を渡す");
                }
            }
            return shelf::Status::invalid_state("検査完了", __FILE__, __LINE__);
        }
    } hook;
    rt::Executor target;
    target.config.max_batch_rows = 64u;
    target.config.target_hidden_tap_count = 1u;
    rt::DFlash2Config config;
    config.num_target_layer_ids = 1u;
    rt::dflash2::DFlash2Executor draft;
    draft.config = &config;
    rt::dflash2::DFlash2ContextState context;
    rt::PagedSequenceState sequence;
    sequence.max_seq_len = 128u;
    rt::DFlash2SpecDecoder decoder;
    decoder.initialized = true;
    decoder.target = &target;
    decoder.draft = &draft;
    decoder.context = &context;
    decoder.sequence = &sequence;
    decoder.tp_hook = &hook;
    decoder.gdn_ranks.resize(2u);
    for (auto& rank : decoder.gdn_ranks) {
        rank.spec_state.qsa.rows = 8u;
        rank.spec_state.ple.rows = 8u;
        rank.compact_delta_layer_stride = 8u;
    }
    const std::array<rt::PrefixBoundaryCapturePlan, 2> plans{};
    const rt::DFlash2InlineTailCapture capture{3u, 2u, plans, {}};
    const int32_t prompt[] = {1, 2, 3, 4};
    auto deferred = rt::dflash2_spec_prefill(
        decoder, prompt, 4u, 0u, 0u, {}, 0u, 0u, nullptr, &capture, 0u, true);
    check(!deferred.ok() && hook.prefills == 0u, "境界保存時のリング作成の延期を拒否する");
    auto prefill = rt::dflash2_spec_prefill(decoder, prompt, 4u, 0u, 0u, {}, 0u, 0u, nullptr, &capture);
    auto step = rt::dflash2_spec_step(decoder, 4, 1u);
    check(!prefill.ok() && !step.ok() && hook.prefills == 1u && hook.decodes == 1u,
          "prefill と最終トークンが rank ごとの実行経路に到達する");
}

}  // namespace

int main() {
    check_committed_target_options();
    {
        using shelf::runtime::dflash2_prefill_chunk_end;
        static_assert(dflash2_prefill_chunk_end(0, 231, 128, 231, 160, 224, 64) == 64);
        static_assert(dflash2_prefill_chunk_end(64, 231, 128, 231, 160, 224, 64) == 160);
        static_assert(dflash2_prefill_chunk_end(160, 231, 128, 231, 160, 224, 64) == 224);
        static_assert(dflash2_prefill_chunk_end(224, 231, 128, 231, 160, 224, 64) == 231);
        static_assert(dflash2_prefill_chunk_end(64, 231, 32, 224, 64, 0, 160) == 96);
        static_assert(dflash2_prefill_chunk_end(64, 231, 128, 224, 64, 0, 160) == 160);
    }
    {
        shelf::runtime::GdnStatePoolDeviceView gdn{};
        check(shelf::runtime::supports_ngram_history(gdn), "attention のみの検証");
        shelf::state::GdnStateScalar recurrent{};
        gdn.recurrent_base = &recurrent;
        gdn.num_gdn_states = 24u;
        gdn.conv_history = 3u;
        gdn.head_k = gdn.head_v = 128u;
        gdn.conv_dim = 6144u;
        gdn.num_v_heads = 16u;
        check(!shelf::runtime::supports_ngram_history(gdn), "履歴を保存できない 2B 形状");
        gdn.conv_dim = 8192u;
        gdn.num_v_heads = 32u;
        check(shelf::runtime::supports_ngram_history(gdn), "履歴を保存できる 4B 形状");

        const auto attn_only_view =
            shelf::state::GdnStatePoolLayout::make(0u, 8192u, 3u, 32u, 128u, 128u).geometry_view();
        check(!shelf::runtime::supports_ngram_history_layout(attn_only_view),
              "geometry_view で num_gdn_states == 0 かつ recurrent_base == nullptr");
        check(shelf::runtime::supports_ngram_history(attn_only_view),
              "geometry_view で attention のみの検証");
        const auto gdn_4b_view =
            shelf::state::GdnStatePoolLayout::make(24u, 8192u, 3u, 32u, 128u, 128u).geometry_view();
        check(shelf::runtime::supports_ngram_history_layout(gdn_4b_view),
              "geometry_view で履歴を保存できる 4B 形状");
        const auto gdn_2b_view =
            shelf::state::GdnStatePoolLayout::make(18u, 6144u, 3u, 16u, 128u, 128u).geometry_view();
        check(!shelf::runtime::supports_ngram_history_layout(gdn_2b_view),
              "geometry_view で履歴を保存できない 2B 形状");
    }
    check(std::string(shelf::runtime::spec_phase_name(SpecPhase::IDLE)) == "IDLE", "phase IDLE");
    check(std::string(shelf::runtime::spec_phase_name(SpecPhase::DRAFTING)) == "DRAFTING", "phase DRAFTING");
    check(std::string(shelf::runtime::spec_phase_name(SpecPhase::VERIFYING)) == "VERIFYING", "phase VERIFYING");
    check(std::string(shelf::runtime::spec_phase_name(SpecPhase::COMMITTING)) == "COMMITTING", "phase COMMITTING");
    check(std::string(shelf::runtime::spec_phase_name(SpecPhase::ROLLING_BACK)) == "ROLLING_BACK", "phase ROLLING_BACK");

    expect_result(
        "all_accept_bonus",
        {10, 11, 12, 13},
        {10, 11, 12, 13, 99},
        true,
        4u, 0xFFFFFFFFu, false, -1, true, 99,
        {10, 11, 12, 13, 99}, 5u, "all_accept_bonus");

    expect_result(
        "all_accept_no_bonus",
        {10, 11, 12, 13},
        {10, 11, 12, 13, 99},
        false,
        4u, 0xFFFFFFFFu, false, -1, false, -1,
        {10, 11, 12, 13}, 5u, "all_accept_no_bonus");

    expect_result(
        "reject_first",
        {10, 11, 12, 13},
        {7, 88, 77, 66, 99},
        true,
        0u, 0u, true, 7, false, -1,
        {7}, 1u, "reject_first");

    expect_result(
        "reject_mid",
        {10, 11, 12, 13},
        {10, 11, 7, 13, 99},
        true,
        2u, 2u, true, 7, false, -1,
        {10, 11, 7}, 3u, "reject_mid");

    expect_result(
        "reject_last",
        {10, 11, 12, 13},
        {10, 11, 12, 7, 99},
        true,
        3u, 3u, true, 7, false, -1,
        {10, 11, 12, 7}, 4u, "reject_last");

    expect_result(
        "k1_accept",
        {5},
        {5, 9},
        true,
        1u, 0xFFFFFFFFu, false, -1, true, 9,
        {5, 9}, 2u, "k1_accept");

    expect_result(
        "k1_reject",
        {5},
        {4, 9},
        true,
        0u, 0u, true, 4, false, -1,
        {4}, 1u, "k1_reject");

    expect_result(
        "k0_no_drafts",
        {},
        {9},
        true,
        0u, 0u, false, -1, false, -1,
        {}, 0u, "k0_no_drafts");

    {
        const int32_t drafts[] = {10, 11, 12, 13};
        const int32_t target[] = {10, 11, 42, 13, 99};
        for (uint32_t limit : {1u, 2u}) {
            SpecVerifyResult out;
            auto st = shelf::runtime::spec_greedy_accept(drafts, limit, target, true, out);
            check(st.ok(), "prefix limit accept");
            check(out.num_accepted_drafts == limit, "prefix limit accepted");
            check(out.emitted_tokens.size() == limit + 1u, "prefix limit emitted");
            check(out.emitted_tokens.back() == target[limit], "prefix limit correction");
            check(out.num_committed_target_tokens == limit + 1u, "prefix limit committed");
        }
    }

    {
        SpecVerifyResult out;
        auto st = shelf::runtime::spec_greedy_accept(nullptr, 0u, nullptr, true, out);
        check(!st.ok(), "null target_tokens rejected");
    }
    {
        SpecVerifyResult out;
        auto st = shelf::runtime::spec_greedy_accept(nullptr, 2u, nullptr, true, out);
        check(!st.ok(), "null target_tokens with drafts rejected");
    }
    {
        const int32_t target[2] = {1, 2};
        SpecVerifyResult out;
        auto st = shelf::runtime::spec_greedy_accept(nullptr, 2u, target, true, out);
        check(!st.ok(), "null drafts with num_drafts>0 rejected");
    }

    {
        const int32_t drafts[] = {10, 11, 12, 13};
        const int32_t target[] = {10, 11, 12, 13, 99};
        for (uint32_t stop = 0u; stop < 5u; ++stop) {
            SpecVerifyResult result;
            auto st = shelf::runtime::spec_greedy_accept(drafts, 4u, target, true, result);
            const bool stopped = shelf::runtime::spec_bound_result(
                result, 5u, {target[stop]});
            check(st.ok() && stopped, "stop detected");
            check(result.emitted_tokens.size() == stop + 1u, "stop emitted bound");
            check(result.num_committed_target_tokens == stop + 1u, "stop commit bound");
            check(result.num_accepted_drafts == (stop < 4u ? stop : 4u), "stop accepted bound");
        }
        for (uint32_t limit = 1u; limit <= 5u; ++limit) {
            SpecVerifyResult result;
            auto st = shelf::runtime::spec_greedy_accept(drafts, 4u, target, true, result);
            const bool stopped = shelf::runtime::spec_bound_result(result, limit, {});
            check(st.ok() && !stopped, "limit without stop");
            check(result.emitted_tokens.size() == limit, "limit emitted bound");
            check(result.num_committed_target_tokens == limit, "limit commit bound");
        }
    }

    {
        const std::vector<int32_t> expected = {2, 3, 4, 5, 6, 7, 8, 9};
        for (uint32_t window = 1u; window <= 5u; ++window) {
            std::vector<int32_t> generated;
            while (generated.size() < expected.size()) {
                const uint32_t remaining = static_cast<uint32_t>(expected.size() - generated.size());
                const uint32_t n = std::min(window, remaining - 1u);
                if (n == 0u) {
                    generated.push_back(expected[generated.size()]);
                    break;
                }
                std::vector<int32_t> target(expected.begin() + generated.size(),
                                            expected.begin() + generated.size() + n + 1u);
                std::vector<int32_t> draft(target.begin(), target.begin() + n);
                if ((generated.size() % 2u) == 0u && n > 1u) draft[1] = -1;
                SpecVerifyResult result;
                auto st = shelf::runtime::spec_greedy_accept(
                    draft.data(), n, target.data(), true, result);
                shelf::runtime::spec_bound_result(result, remaining, {9});
                check(st.ok(), "synthetic accept");
                generated.insert(generated.end(), result.emitted_tokens.begin(), result.emitted_tokens.end());
            }
            check(generated == expected, "synthetic windows preserve tokens");
        }
    }

    {
        // A stop token as the round input ends the request before any state or pointer is used.
        shelf::runtime::DFlash2SpecDecoder decoder;
        decoder.initialized = true;
        decoder.config.eos_tokens = {7, 11};
        for (const int32_t stop : {7, 11}) {
            auto step = shelf::runtime::dflash2_spec_step(decoder, stop, 5u);
            check(step.ok(), "pending stop: step ok");
            if (!step.ok()) continue;
            check(step.value().finished, "pending stop: finished");
            check(step.value().emitted_count == 0u, "pending stop: nothing emitted");
            check(step.value().pending_token == stop, "pending stop: pending kept");
        }
        // A non-stop pending token still reaches the state validation.
        auto not_stop = shelf::runtime::dflash2_spec_step(decoder, 3, 5u);
        check(!not_stop.ok(), "non-stop pending: null state is rejected");
    }


    // Linear chain encoded as a tree: full depth is a bonus, a short walk a correction.
    expect_tree_decision("tree_linear_full", {10, 11, 12}, {-1, 0, 1}, {11, 12, 99},
                         2u, 2u, true, 99, {11, 12, 99});
    expect_tree_decision("tree_linear_partial", {10, 11, 12}, {-1, 0, 1}, {11, 7, 99},
                         2u, 1u, false, 7, {11, 7});
    // Branching tree: the accepted path follows the sampled child, not the row order.
    expect_tree_decision("tree_branch", {10, 11, 12, 13}, {-1, 0, 0, 2}, {12, 13, 13, 99},
                         2u, 2u, true, 99, {12, 13, 99});
    expect_tree_decision("tree_branch_reject", {10, 11, 12, 13}, {-1, 0, 0, 2}, {8, 13, 99, 77},
                         2u, 0u, false, 8, {8});
    // A draft depth of zero keeps only the anchor and its correction.
    expect_tree_decision("tree_zero_depth", {10}, {-1}, {99}, 0u, 0u, true, 99, {99});
    {
        SpecVerifyResult out;
        shelf::runtime::DFlash2TreeWalk empty;
        auto st = shelf::runtime::spec_tree_decision({10}, empty, 0u, out);
        check(!st.ok(), "tree decision rejects an empty walk");
    }
    // The stop/limit trimming after a tree decision matches the linear contract.
    {
        shelf::runtime::DFlash2TreeWalk walk;
        const std::vector<int32_t> tree_tokens = {10, 11, 12};
        const std::vector<int32_t> tree_parents = {-1, 0, 1};
        const std::vector<int32_t> tree_target = {11, 12, 99};
        check(shelf::runtime::walk_dflash2_tree(tree_tokens, tree_parents, tree_target, walk),
              "tree bound walk");
        SpecVerifyResult out;
        auto st = shelf::runtime::spec_tree_decision({10, 11, 12}, walk, 2u, out);
        const bool stopped = shelf::runtime::spec_bound_result(out, 8u, {12});
        check(st.ok() && stopped, "tree bound stop detected");
        check(out.emitted_tokens.size() == 2u, "tree bound emitted trimmed");
        check(out.num_committed_target_tokens == 2u, "tree bound commit trimmed");
    }


    expect_pages_for_tokens("pages_zero_tokens", 0u, 16u, 0u);
    expect_pages_for_tokens("pages_one", 1u, 16u, 1u);
    expect_pages_for_tokens("pages_exact", 32u, 16u, 2u);
    expect_pages_for_tokens("pages_ceil", 33u, 16u, 3u);
    expect_pages_for_tokens("pages_zero_page_tokens", 33u, 0u, 0u);

    {
        using shelf::runtime::dflash2_chunk_geometry_supported;
        using shelf::runtime::dflash2_gdn_rank_chunk_geometry_supported;
        check(dflash2_gdn_rank_chunk_geometry_supported(1u, false, 16u, 32u, 128u, 128u),
              "chunk_geo tp1 16/32");
        check(dflash2_gdn_rank_chunk_geometry_supported(1u, true, 16u, 48u, 128u, 128u),
              "chunk_geo tp1 tree 16/48");
        check(dflash2_gdn_rank_chunk_geometry_supported(2u, false, 8u, 16u, 128u, 128u),
              "chunk_geo tp2 8/16");
        check(dflash2_gdn_rank_chunk_geometry_supported(2u, false, 8u, 24u, 128u, 128u),
              "chunk_geo tp2 8/24");
        check(dflash2_gdn_rank_chunk_geometry_supported(2u, false, 16u, 32u, 128u, 128u),
              "chunk_geo ep2 16/32");
        check(dflash2_gdn_rank_chunk_geometry_supported(4u, false, 4u, 12u, 128u, 128u),
              "chunk_geo tp4 4/12");
        check(dflash2_gdn_rank_chunk_geometry_supported(4u, false, 4u, 8u, 128u, 128u),
              "chunk_geo tp4 4/8");
        check(!dflash2_gdn_rank_chunk_geometry_supported(2u, true, 8u, 16u, 128u, 128u),
              "chunk_geo rejects tp2 tree");
        check(!dflash2_gdn_rank_chunk_geometry_supported(4u, true, 4u, 12u, 128u, 128u),
              "chunk_geo rejects tp4 tree");
        check(!dflash2_gdn_rank_chunk_geometry_supported(3u, false, 8u, 16u, 128u, 128u),
              "chunk_geo rejects 3 ranks");
        check(!dflash2_gdn_rank_chunk_geometry_supported(2u, false, 8u, 32u, 128u, 128u),
              "chunk_geo rejects mismatched heads");
        check(!dflash2_gdn_rank_chunk_geometry_supported(2u, false, 8u, 16u, 64u, 128u),
              "chunk_geo rejects head_k != 128");
        shelf::runtime::TensorParallelContext tp{};
        tp.tp_size = 2u;
        tp.local_gdn_key_heads = 8u;
        tp.local_gdn_value_heads = 16u;
        check(dflash2_gdn_rank_chunk_geometry_supported(2u, false, 8u, 16u, 128u, 128u, &tp),
              "chunk_geo tp2 split heads");
        check(!dflash2_gdn_rank_chunk_geometry_supported(2u, false, 8u, 24u, 128u, 128u, &tp),
              "chunk_geo rejects inconsistent value heads");
        tp.ep_enabled = true;
        tp.ep_size = 2u;
        tp.axes_overlap = true;
        check(!dflash2_gdn_rank_chunk_geometry_supported(2u, false, 8u, 16u, 128u, 128u, &tp),
              "chunk_geo ep2 overlap uses snapshots");
        tp.local_gdn_value_heads = 24u;
        check(dflash2_gdn_rank_chunk_geometry_supported(2u, false, 8u, 24u, 128u, 128u, &tp),
              "chunk_geo ep2 overlap 8/24");
        shelf::runtime::DFlash2SpecDecoder empty_dec;
        check(!dflash2_chunk_geometry_supported(empty_dec), "chunk_geo rejects empty ranks");
        empty_dec.gdn_ranks.resize(2u);
        check(!dflash2_chunk_geometry_supported(empty_dec), "chunk_geo rejects null compact logs");
    }

    std::printf("test_qwen35_spec_verify: passed=%d failed=%d\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
