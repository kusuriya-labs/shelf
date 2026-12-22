#include "shelf/runtime/spec/online_ngram.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(cond) check_impl(static_cast<bool>(cond), #cond, __LINE__)

using shelf::runtime::OnlineNgramConfig;
using shelf::runtime::OnlineNgramMatcher;
using shelf::runtime::OnlineNgramProposal;

void test_boundaries_and_min_match() {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    OnlineNgramMatcher matcher(cfg);

    CHECK(!matcher.propose(7u, false).hit);

    matcher.ingest(10);
    CHECK(!matcher.propose(7u, false).hit);

    matcher.ingest_span(std::vector<int32_t>{10, 20, 30, 40, 50, 10, 20, 30});
    CHECK(!matcher.propose(7u, false).hit);
    CHECK(!matcher.propose(0u, false).hit);

    matcher.ingest(40);
    const OnlineNgramProposal greedy_hit = matcher.propose(7u, false);
    CHECK(greedy_hit.hit);
    CHECK(greedy_hit.match_len == 4u);
    CHECK(greedy_hit.count == 7u);
    CHECK(greedy_hit.valid_drafts == 5u);
    CHECK(greedy_hit.tokens[0] == 50);
    CHECK(greedy_hit.tokens[1] == 10);
    CHECK(greedy_hit.tokens[2] == 20);
    CHECK(greedy_hit.tokens[3] == 30);
    CHECK(greedy_hit.tokens[4] == 40);
    CHECK(greedy_hit.tokens[5] == 50);
    CHECK(greedy_hit.tokens[6] == 10);

    const OnlineNgramProposal stochastic_miss = matcher.propose(7u, true);
    CHECK(!stochastic_miss.hit);

    matcher.ingest_span(std::vector<int32_t>{50, 99, 10, 20, 30, 40, 50, 99});
    const OnlineNgramProposal stochastic_hit = matcher.propose(4u, true);
    CHECK(stochastic_hit.hit);
    CHECK(stochastic_hit.match_len == 6u);
    CHECK(stochastic_hit.count == 4u);
    CHECK(stochastic_hit.valid_drafts == 4u);
    CHECK(stochastic_hit.tokens[0] == 10);
    CHECK(stochastic_hit.tokens[1] == 20);
    CHECK(stochastic_hit.tokens[2] == 30);
    CHECK(stochastic_hit.tokens[3] == 40);
}

void test_mtp_copy_widths() {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    OnlineNgramMatcher matcher(cfg);
    for (int token = 0; token < 32; ++token) matcher.ingest(token);
    for (int token = 0; token < 8; ++token) matcher.ingest(token);
    for (uint32_t base : {1u, 2u, 3u, 4u, 7u, 8u, 15u}) {
        for (uint32_t width = base; width <= 15u; ++width) {
            uint32_t expected = base;
            for (uint32_t bucket : {3u, 7u, 15u}) {
                if (bucket <= width) expected = std::max(expected, bucket);
            }
            const auto before = matcher.stats().proposed_drafts;
            const auto prep = matcher.prepare_single_mtp_copy(width, base, false);
            CHECK(prep.skip_drafter && prep.direct.count == expected);
            CHECK(prep.direct.valid_drafts == expected);
            CHECK(matcher.stats().proposed_drafts == before + expected);
            const auto boundary = matcher.prepare_single_mtp_copy(width, base, false, width);
            CHECK(boundary.skip_drafter && boundary.direct.count == width);
        }
    }
}

void test_longest_and_newest_priority() {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.min_match = 4u;
    cfg.max_match = 32u;
    OnlineNgramMatcher matcher(cfg);

    const std::vector<int32_t> seq = {
        1, 2, 3, 4, 5, 6, 7, 8, 111, 112, 113,
        90, 91,
        1, 2, 3, 4, 5, 6, 7, 8, 211, 212, 213,
        92, 93,
        1, 2, 3, 4, 5, 6, 7, 8
    };
    matcher.ingest_span(seq);
    const OnlineNgramProposal equal_len = matcher.propose(3u, false);
    CHECK(equal_len.hit);
    CHECK(equal_len.match_len == 8u);
    CHECK(equal_len.tokens[0] == 211);
    CHECK(equal_len.tokens[1] == 212);
    CHECK(equal_len.tokens[2] == 213);

    OnlineNgramMatcher longest_matcher(cfg);
    const std::vector<int32_t> seq2 = {
        10, 20, 30, 40, 50, 60, 301, 302,
        77, 78,
        88, 89, 30, 40, 50, 60, 401, 402,
        99, 10, 20, 30, 40, 50, 60
    };
    longest_matcher.ingest_span(seq2);
    const OnlineNgramProposal longest = longest_matcher.propose(2u, false);
    CHECK(longest.hit);
    CHECK(longest.match_len == 6u);
    CHECK(longest.tokens[0] == 301);
    CHECK(longest.tokens[1] == 302);
}

void test_max_match_and_window_wraparound() {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.min_match = 4u;
    cfg.max_match = 10u;
    OnlineNgramMatcher matcher(cfg);

    std::vector<int32_t> pattern(16);
    for (int32_t i = 0; i < 16; ++i) pattern[i] = 1000 + i;
    matcher.ingest_span(pattern);
    matcher.ingest(7777);
    matcher.ingest_span(pattern);
    const OnlineNgramProposal capped = matcher.propose(2u, false);
    CHECK(capped.hit);
    CHECK(capped.match_len == 10u);
    CHECK(capped.tokens[0] == 7777);

    cfg.max_match = 32u;
    OnlineNgramMatcher ring_matcher(cfg);
    ring_matcher.ingest_span(std::vector<int32_t>{5001, 5002, 5003, 5004, 5005, 5006});
    for (uint32_t i = 0u; i < OnlineNgramMatcher::kWindowCapacity; ++i) {
        ring_matcher.ingest(100000 + static_cast<int32_t>(i));
    }
    ring_matcher.ingest_span(std::vector<int32_t>{5001, 5002, 5003, 5004});
    CHECK(!ring_matcher.propose(4u, false).hit);
}

void test_hash_collisions() {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.min_match = 4u;
    OnlineNgramMatcher matcher(cfg);

    const uint32_t target_bucket4 = OnlineNgramMatcher::bucket_index_4(1, 2, 3, 4);
    int32_t collider_a = 10;
    int32_t collider_b = 20;
    bool found = false;
    for (int32_t x = 100; x < 200000 && !found; ++x) {
        if (OnlineNgramMatcher::bucket_index_4(collider_a, collider_b, x, 4) == target_bucket4) {
            matcher.ingest_span(std::vector<int32_t>{collider_a, collider_b, x, 4, 888, 889});
            found = true;
        }
    }
    CHECK(found);

    matcher.ingest_span(std::vector<int32_t>{1, 2, 3, 4});
    CHECK(!matcher.propose(2u, false).hit);

    matcher.ingest_span(std::vector<int32_t>{901, 902, 1, 2, 3, 4});
    const OnlineNgramProposal real_hit = matcher.propose(2u, false);
    CHECK(real_hit.hit);
    CHECK(real_hit.tokens[0] == 901);
    CHECK(real_hit.tokens[1] == 902);
}

void test_adaptive_cooldown() {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.min_match = 4u;
    cfg.cooldown_threshold = 2u;
    cfg.cooldown_rounds = 16u;
    OnlineNgramMatcher matcher(cfg);

    matcher.ingest_span(std::vector<int32_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4});

    CHECK(matcher.propose(3u, false).hit);
    matcher.record_outcome(0u);
    CHECK(matcher.cooldown_remaining() == 0u);

    CHECK(matcher.propose(3u, false).hit);
    matcher.record_outcome(2u);
    CHECK(matcher.cooldown_remaining() == 0u);

    CHECK(matcher.propose(3u, false).hit);
    matcher.record_outcome(0u);
    CHECK(matcher.cooldown_remaining() == 0u);
    CHECK(matcher.propose(3u, false).hit);
    matcher.record_outcome(0u);
    CHECK(matcher.cooldown_remaining() == 16u);

    matcher.advance_cooldown(4u);
    CHECK(matcher.cooldown_remaining() == 12u);
    for (uint32_t r = 0u; r < 12u; ++r) {
        const OnlineNgramProposal during = matcher.propose(3u, false);
        CHECK(!during.hit);
        matcher.ingest(100 + static_cast<int32_t>(r));
    }
    CHECK(matcher.cooldown_remaining() == 0u);
    matcher.ingest_span(std::vector<int32_t>{1, 2, 3, 4});
    const OnlineNgramProposal recovered = matcher.propose(3u, false);
    CHECK(recovered.hit);
    CHECK(recovered.tokens[0] == 100);
    CHECK(recovered.tokens[1] == 101);
    CHECK(matcher.stats().cooldown_skips == 16u);
}

void test_shared_and_tree(bool measure_latency) {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    shelf::runtime::SharedNgramCache shared;
    OnlineNgramMatcher writer(cfg), reader(cfg), isolated(cfg);
    writer.bind_shared_cache(&shared, 1u);
    reader.bind_shared_cache(&shared, 2u);
    std::vector<int32_t> document(128);
    for (uint32_t i = 0; i < document.size(); ++i) document[i] = 1000 + i;
    writer.ingest_span(document);
    reader.ingest_span(std::span(document).subspan(10u, 8u));
    isolated.ingest_span(std::span(document).subspan(10u, 8u));
    const auto proposal = reader.propose_standalone(15u);
    CHECK(proposal.hit && proposal.tokens[0] == 1018);
    CHECK(reader.stats().first_shared_hits == 1u);
    CHECK(!isolated.propose_standalone(15u).hit);
    OnlineNgramMatcher branches(cfg);
    branches.ingest_span(std::vector<int32_t>{1,2,3,4,5,6,7,8,20,21,22,23,24,25,26,
        1,2,3,4,5,6,7,8,30,31,32,33,34,35,36,1,2,3,4,5,6,7,8});
    const auto chain = branches.propose_standalone(15u);
    CHECK(chain.hit);
    const auto tree = branches.build_tree(8, 100u, 10u, chain);
    CHECK(branches.stats().proposed_drafts == 9u);
    CHECK(tree.tokens.size() == 10u);
    if (tree.tokens.size() != 10u) return;
    for (int32_t token : {20, 30}) {
        std::vector<int32_t> target(tree.tokens.size(), -1);
        target[0] = token;
        shelf::runtime::DFlash2TreeWalk walk;
        CHECK(shelf::runtime::walk_dflash2_tree(tree.tokens, tree.parent, target, walk));
        CHECK(walk.rows.size() == 2u);
        CHECK(tree.rope_positions[walk.rows.back()] == 101u);
    }
    const auto start = std::chrono::steady_clock::now();
    for (int32_t i = 0; i < 65536; ++i) writer.ingest(i * 11);
    const auto us = std::chrono::duration<double, std::micro>(
        std::chrono::steady_clock::now() - start).count() / 65536.0;
    std::printf("shared_ngram update_us=%.4f\n", us);
    CHECK(std::isfinite(us) && us >= 0.0);
    if (measure_latency) CHECK(us < 2.0);
}

void test_microbenchmark(bool measure_latency) {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.min_match = 4u;
    cfg.max_match = 32u;
    OnlineNgramMatcher matcher(cfg);

    std::vector<int32_t> seed(16384u);
    for (std::size_t i = 0; i < seed.size(); ++i) {
        seed[i] = static_cast<int32_t>(i % 257u);
    }
    matcher.ingest_span(seed);

    constexpr uint32_t kIters = 4096u;
    const auto t0 = std::chrono::steady_clock::now();
    uint64_t hit_count = 0u;
    for (uint32_t i = 0u; i < kIters; ++i) {
        matcher.ingest_timed(static_cast<int32_t>(i % 257u));
        const OnlineNgramProposal prop = matcher.propose(7u, false);
        if (prop.hit) {
            ++hit_count;
            matcher.record_outcome(1u);
        }
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_us =
        std::chrono::duration<double, std::micro>(t1 - t0).count() / static_cast<double>(kIters);
    std::printf("online_ngram microbench: avg_us=%.4f hits=%llu stats_cpu_per_round=%.4f\n",
                avg_us, static_cast<unsigned long long>(hit_count),
                matcher.stats().cpu_us_per_round());
    CHECK(hit_count > 0u);
    CHECK(matcher.stats().rounds == kIters);
    CHECK(matcher.stats().hits == hit_count);
    CHECK(matcher.stats().accepted_drafts == hit_count);
    CHECK(std::isfinite(avg_us) && avg_us >= 0.0);
    if (measure_latency) CHECK(avg_us < 10.0);
    CHECK(std::isfinite(matcher.stats().cpu_us_per_round()) &&
          matcher.stats().cpu_us_per_round() >= 0.0);
}

void test_reset_reuse_and_stats_merge() {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.min_match = 2u;
    cfg.max_match = 8u;
    OnlineNgramMatcher matcher(cfg);
    matcher.ingest_span_timed(std::vector<int32_t>{41, 42, 43, 44, 41, 42});
    const OnlineNgramProposal before_reset = matcher.propose(2u, false);
    CHECK(before_reset.hit);
    CHECK(before_reset.tokens[0] == 43);
    CHECK(before_reset.tokens[1] == 44);
    matcher.note_drafter_skipped();
    matcher.record_outcome(2u);
    CHECK(matcher.stats().dflash_skipped == 1u);
    CHECK(matcher.stats().accepted_drafts == 2u);

    shelf::runtime::OnlineNgramStats accum = matcher.stats();
    const auto generation = matcher.history_generation();
    matcher.reset();
    CHECK(matcher.history_generation() != generation);
    CHECK(matcher.history_generation() != OnlineNgramMatcher{}.history_generation());
    CHECK(matcher.total_tokens() == 0u);
    CHECK(matcher.cooldown_remaining() == 0u);
    CHECK(matcher.stats().rounds == 0u);
    matcher.ingest_span(std::vector<int32_t>{41, 42});
    CHECK(!matcher.propose(2u, false).hit);

    accum += matcher.stats();
    CHECK(accum.rounds == 2u);
    CHECK(accum.hits == 1u);
    CHECK(accum.accepted_drafts == 2u);
    CHECK(accum.dflash_skipped == 1u);
}

void test_chunked_prompt() {
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    cfg.min_match = 4u;
    auto check_admission = [&](OnlineNgramMatcher& pending, std::span<const int32_t> prompt,
                               int32_t token) {
        OnlineNgramMatcher bulk(cfg);
        bulk.ingest_span(prompt);
        bulk.ingest_timed(token);
        const auto generation = pending.history_generation();
        OnlineNgramMatcher active;
        active = std::move(pending);
        active.configure(cfg);
        active.ingest_prompt_prefix(prompt);
        active.ingest_timed(token);
        CHECK(active.history_generation() == generation);
        CHECK(active.total_tokens() == prompt.size() + 1u);
        for (std::size_t i = 0; i <= prompt.size(); ++i) {
            CHECK(active.token_at(i) == bulk.token_at(i));
        }
        CHECK(active.peek_long_copy_ready(8u, 2u) == bulk.peek_long_copy_ready(8u, 2u));
        for (bool stochastic : {false, true}) {
            const auto a = active.propose(15u, stochastic);
            const auto b = bulk.propose(15u, stochastic);
            CHECK(a.hit == b.hit && a.match_len == b.match_len && a.source == b.source);
            CHECK(a.way_matches == b.way_matches && a.valid_drafts == b.valid_drafts);
            CHECK(a.count == b.count && a.tokens == b.tokens);
            if (prompt.size() >= 64u) CHECK(a.hit);
        }
    };

    for (std::size_t n : {0u, 1u, 2u, 3u, 4u, 1774u, 1951u, 2048u, 2049u, 2095u,
                          15956u, 129670u, 140000u}) {
        std::vector<int32_t> prompt(n);
        for (std::size_t i = 0; i < n; ++i) prompt[i] = static_cast<int32_t>(i);
        const std::size_t source = n >= 64u ? n - 48u : 0u;
        if (n >= 64u) std::copy_n(prompt.begin() + source, 12u, prompt.end() - 12u);
        for (std::size_t width : {1u, 2u, 3u, 7u, 64u, 2048u}) {
            OnlineNgramMatcher pending;
            for (std::size_t i = 0; i < n; i += width) {
                const auto end = std::min(n, i + width);
                pending.ingest_prompt_prefix(std::span(prompt).first(end));
                CHECK(pending.total_tokens() == end);
            }
            check_admission(pending, prompt, static_cast<int32_t>(source + 12u));
        }
    }

    std::vector<int32_t> prompt(15956u);
    for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = static_cast<int32_t>(i);
    std::copy_n(prompt.begin() + 2040u, 12u, prompt.end() - 12u);
    OnlineNgramMatcher restored;
    OnlineNgramMatcher other;
    const std::array<int32_t, 4> short_prompt{5, 6, 7, 8};
    OnlineNgramMatcher split;
    split.ingest_prompt_prefix(std::span(prompt).first(2048u));
    split.ingest_prompt_prefix(std::span(prompt).first(4096u));
    check_admission(split, prompt, 2052);
    restored.ingest_prompt_prefix(prompt, 4096u);
    other.ingest_prompt_prefix(std::span(short_prompt).first(2u));
    {
        OnlineNgramMatcher cancelled;
        cancelled.ingest_prompt_prefix(std::span(prompt).first(2048u));
        CHECK(cancelled.total_tokens() == 2048u);
        CHECK(cancelled.history_generation() != other.history_generation());
    }
    restored.ingest_prompt_prefix(std::span(prompt).first(2048u));
    CHECK(restored.total_tokens() == 4096u);
    other.ingest_prompt_prefix(short_prompt);
    check_admission(other, short_prompt, 9);
    check_admission(restored, prompt, 2052);
    OnlineNgramMatcher synchronous;
    check_admission(synchronous, prompt, 2052);
}

void test_hybrid_chain() {
    OnlineNgramConfig config;
    config.enabled = true;
    config.min_match = 8u;
    OnlineNgramMatcher matcher(config);
    std::vector<int32_t> prompt;
    for (int token = 0; token < 96; ++token) prompt.push_back(token);
    matcher.ingest_span(prompt);
    matcher.ingest_span(std::span(prompt).first(8));
    std::array<int32_t, 15> drafts{111, 112};
    CHECK(matcher.extend_draft(drafts, 2, false) == 2u);
    CHECK(drafts[0] == 111 && drafts[1] == 112 && matcher.stats().hits == 0u);
    drafts = {8, 999};
    CHECK(matcher.extend_draft(drafts, 2, false) == 15u);
    for (int i = 0; i < 15; ++i) CHECK(drafts[i] == 8 + i);

    matcher.reset();
    matcher.ingest_span(prompt);
    matcher.ingest(999);
    matcher.ingest_span(std::span(prompt).subspan(20, 6));
    drafts = {26, 27};
    CHECK(matcher.extend_draft(std::span(drafts).first(7), 2, false) == 7u);
    for (int i = 0; i < 7; ++i) CHECK(drafts[i] == 26 + i);
    CHECK(matcher.stats().hybrid_tails == 1 && matcher.stats().resumed == 0);

    for (const int skip : {0, 1, 48, 49}) {
        matcher.reset();
        matcher.ingest_span(prompt);
        matcher.ingest_span(std::span(prompt).first(8));
        drafts = {8, 9};
        CHECK(matcher.extend_draft(drafts, 2, false) == 15u);
        matcher.ingest(8);
        matcher.ingest(999);
        const int start = 9 + skip;
        matcher.ingest(start);
        drafts = {start + 1, start + 2};
        const auto count = matcher.extend_draft(drafts, 2, false);
        CHECK(count == (skip <= 48 ? 15u : 2u));
        CHECK(matcher.stats().resumed == (skip <= 48 ? 1u : 0u));
        for (uint32_t i = 0; i < count; ++i) CHECK(drafts[i] == start + 1 + static_cast<int>(i));
    }
    matcher.reset();
    matcher.ingest_span(prompt);
    matcher.ingest_span(std::span(prompt).first(8));
    drafts = {8};
    CHECK(matcher.extend_draft(drafts, 1, false) == 15u);
    matcher.ingest(999);
    drafts = {18, 19};
    CHECK(matcher.extend_draft(drafts, 2, false) == 2u);
    for (int i = 0; i < 50; ++i) matcher.ingest(999);
    drafts = {18, 19, 20};
    CHECK(matcher.extend_draft(drafts, 3, false) == 3u);
    matcher.reset();
    matcher.ingest_span(prompt);
    drafts = {18, 19, 20};
    CHECK(matcher.extend_draft(drafts, 3, false) == 3u);
    CHECK(matcher.stats().resumed == 0);

    // Pre-draft strong skip vs weak confirmation and anchored tail check.
    OnlineNgramConfig auto_cfg;
    auto_cfg.enabled = true;
    OnlineNgramMatcher auto_matcher(auto_cfg);
    auto_matcher.ingest_span(prompt);
    auto_matcher.ingest_span(std::span(prompt).first(8));
    auto strong = auto_matcher.prepare_hybrid_copy(15u, 6u, false);
    CHECK(strong.skip_drafter && strong.direct.count == 15u);
    CHECK(auto_matcher.stats().hits == 1u);
    for (int i = 0; i < 15; ++i) CHECK(strong.direct.tokens[i] == 8 + i);

    // Weak 5-token match does not skip drafter, confirms on window[0], and caps to 7.
    auto_matcher.reset();
    auto_matcher.ingest_span(prompt);
    auto_matcher.ingest(999);
    auto_matcher.ingest_span(std::span(prompt).subspan(10, 5));
    auto weak = auto_matcher.prepare_hybrid_copy(15u, 2u, false);
    CHECK(!weak.skip_drafter && weak.direct.hit && auto_matcher.stats().hits == 0u);
    drafts = {15, 999};
    CHECK(auto_matcher.extend_draft_from(weak, drafts, 2u, false) == 7u);
    CHECK(auto_matcher.stats().hits == 1u);
    for (int i = 0; i < 7; ++i) CHECK(drafts[i] == 15 + i);

    // Unanchored 4-token match inside 6 speculative draft tokens must not extend to 15.
    auto_matcher.reset();
    auto_matcher.ingest_span(prompt);
    auto_matcher.ingest(999);
    auto_matcher.ingest(998);
    drafts = {500, 501, 30, 31, 32, 33};
    CHECK(auto_matcher.extend_draft(drafts, 6u, false) == 6u);
    CHECK(auto_matcher.stats().hybrid_tails == 0u);

    // Anchored match (2 confirmed + 6 draft = 8) extends cleanly to 15.
    auto_matcher.reset();
    auto_matcher.ingest_span(prompt);
    auto_matcher.ingest(999);
    auto_matcher.ingest_span(std::span(prompt).subspan(28, 2));
    drafts = {30, 31, 32, 33, 34, 35};
    CHECK(auto_matcher.extend_draft(drafts, 6u, false) == 15u);
    CHECK(auto_matcher.stats().hybrid_tails == 1u);
    for (int i = 0; i < 15; ++i) CHECK(drafts[i] == 30 + i);

    auto_matcher.reset();
    auto_matcher.ingest_span(prompt);
    auto_matcher.ingest_span(std::span(prompt).first(8));
    auto strong31 = auto_matcher.prepare_hybrid_copy(31u, 15u, false);
    CHECK(strong31.skip_drafter && strong31.direct.count == 31u);
    for (int i = 0; i < 31; ++i) CHECK(strong31.direct.tokens[i] == 8 + i);

    auto_matcher.reset();
    auto_matcher.ingest_span(prompt);
    auto_matcher.ingest(999);
    auto_matcher.ingest_span(std::span(prompt).subspan(10, 2));
    std::array<int32_t, 31> drafts31{};
    for (int i = 0; i < 15; ++i) drafts31[i] = 12 + i;
    CHECK(auto_matcher.extend_draft(drafts31, 15u, false) == 31u);
    for (int i = 0; i < 31; ++i) CHECK(drafts31[i] == 12 + i);
}

}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--perf") {
        test_shared_and_tree(true);
        test_microbenchmark(true);
        return g_failures != 0;
    }
    if (argc != 1) return 1;
    using shelf::runtime::standalone_ngram_max_rows;
    CHECK(standalone_ngram_max_rows(1u, 7u) == 8u);
    CHECK(standalone_ngram_max_rows(2u, 3u) == 8u);
    CHECK(standalone_ngram_max_rows(4u, 7u) == 16u);
    CHECK(standalone_ngram_max_rows(8u, 7u) == 8u);
    CHECK(standalone_ngram_max_rows(8u, 15u) == 16u);
    CHECK(standalone_ngram_max_rows(16u, 15u) == 16u);
    OnlineNgramConfig cfg{};
    cfg.enabled = true;
    OnlineNgramMatcher hybrid(cfg);
    hybrid.ingest_span(std::vector<int32_t>{1,2,3,4,5,6,7,8,9,1,2,3,4});
    CHECK(hybrid.peek_long_copy_ready(4u, 1u));
    CHECK(!hybrid.peek_batch_copy_ready(2u));
    CHECK(!hybrid.propose_hybrid(7, 7, 0.95, 1, false).hit);
    CHECK(hybrid.propose_hybrid(7, 7, 0.8, 4, false).hit);
    CHECK(hybrid.propose(7).way_matches == 1u);
    CHECK(!hybrid.propose_standalone(15).hit);
    cfg.min_match = 4u;
    hybrid.configure(cfg);
    CHECK(hybrid.propose_standalone(15).count == 15u);
    hybrid.record_outcome(3u);
    CHECK(hybrid.propose_standalone(15).count == 3u);
    hybrid.record_outcome(4u);
    CHECK(hybrid.propose_standalone(15).count == 15u);
    hybrid.record_outcome(3u);
    hybrid.ingest_span(std::vector<int32_t>{5,6,7});
    CHECK(hybrid.propose_standalone(15).count == 15u);
    CHECK(hybrid.propose_standalone(10).count == 7u);
    for (int i = 0; i < 18; ++i) hybrid.ingest(i % 2);
    CHECK(hybrid.propose_standalone(15).count == 15u);
    CHECK(hybrid.propose_standalone(5).count == 3u);
    CHECK(hybrid.propose_hybrid(15, 4, 1.0, 1, false).count == 15u);
    CHECK(hybrid.propose_hybrid(7, 7, 0.8, 4, true).hit);
    hybrid.record_outcome(0);
    hybrid.record_outcome(0);
    CHECK(!hybrid.propose(7).hit);
    hybrid.ingest(0);
    hybrid.ingest(1);
    CHECK(hybrid.propose(7).hit);
    {
        OnlineNgramMatcher copy(cfg);
        for (int i = 0; i < 32; ++i) copy.ingest(i);
        for (int i = 0; i < 8; ++i) copy.ingest(i);
        for (const auto [width, neural] : {std::pair{0u, 1u}, {7u, 0u}, {7u, 8u}}) {
            const auto prep = copy.prepare_hybrid_copy(width, neural, false);
            CHECK(!prep.skip_drafter && !prep.direct.hit && copy.stats().hits == 0);
        }
        const auto prep = copy.prepare_hybrid_copy(7, 7, false);
        CHECK(prep.skip_drafter && prep.direct.count == 7 && prep.direct.tokens[6] == 14);
        CHECK(copy.peek_long_copy_ready(8u, 5u));
        CHECK(copy.peek_batch_copy_ready(2u));
        CHECK(!copy.peek_batch_copy_ready(0u));
        CHECK(!copy.peek_batch_copy_ready(16u));
        shelf::runtime::SharedNgramCache cache;
        shelf::runtime::SharedNgramCache::Prefix prefix{0,1,2,3,4,5,6,7};
        cache.insert(1u, prefix, {});
        OnlineNgramMatcher peer(cfg);
        peer.bind_shared_cache(&cache, 2u);
        peer.ingest_span(prefix);
        CHECK(peer.peek_batch_copy_ready(2u));
        CHECK(peer.prepare_hybrid_copy(7u, 2u, false).skip_drafter);
        CHECK(!copy.peek_long_copy_ready(12u, 5u));
        CHECK(!copy.peek_long_copy_ready(8u, 64u));
        copy.reset();
        CHECK(!copy.peek_long_copy_ready(8u, 5u));
        std::array<int32_t, 4> window{8, 9, -1, -1};
        CHECK(copy.extend_draft(std::span(window).first(3), 2, false) == 2);
        CHECK(window[2] == -1 && window[3] == -1 && copy.stats().resumed == 0);
    }
    test_mtp_copy_widths();
    test_hybrid_chain();
    test_chunked_prompt();
    test_boundaries_and_min_match();
    test_longest_and_newest_priority();
    test_max_match_and_window_wraparound();
    test_hash_collisions();
    test_adaptive_cooldown();
    test_shared_and_tree(false);
    test_microbenchmark(false);
    test_reset_reuse_and_stats_merge();
    return g_failures == 0 ? 0 : 1;
}
