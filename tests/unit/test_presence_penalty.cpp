#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/runtime/presence_penalty.h>
#include <shelf/runtime/runtime_request.h>
#include <shelf/runtime/token_budget_scheduler.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using shelf::runtime::PresenceRow;
using shelf::runtime::PresenceSlotSyncState;
using shelf::runtime::PresenceSyncPlan;
using shelf::runtime::RequestHandle;
using shelf::runtime::RequestState;
using shelf::runtime::RuntimeRequest;
using shelf::runtime::SamplingConfig;
using shelf::runtime::ScheduledRequest;
using shelf::runtime::apply_presence_penalty_host;
using shelf::runtime::apply_presence_sync_host;
using shelf::runtime::batch_has_presence_penalty;
using shelf::runtime::commit_presence_sync_states;
using shelf::runtime::invalidate_presence_sync_states;
using shelf::runtime::plan_presence_sync;
using shelf::runtime::presence_bitset_words;
using shelf::runtime::schedule_requests;
using shelf::scheduling::kMaxPresencePenalty;
using shelf::scheduling::kMinPresencePenalty;

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

bool approx(float a, float b, float eps = 1e-6f) {
    return std::fabs(a - b) <= eps;
}

uint32_t greedy_argmax(const std::vector<float>& logits) {
    uint32_t best_id = 0u;
    float best_val = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0u; i < static_cast<uint32_t>(logits.size()); ++i) {
        if (logits[i] > best_val) {
            best_val = logits[i];
            best_id = i;
        }
    }
    return best_id;
}

void test_bitset_words_and_fast_path() {
    check(presence_bitset_words(0u) == 0u, "words(0) == 0");
    check(presence_bitset_words(1u) == 1u, "words(1) == 1");
    check(presence_bitset_words(32u) == 1u, "words(32) == 1");
    check(presence_bitset_words(33u) == 2u, "words(33) == 2");
    check(presence_bitset_words(248320u) == 7760u, "words(248320) == 7760");
    check(kMinPresencePenalty == -2.0f && kMaxPresencePenalty == 2.0f, "bounds [-2, 2]");

    ScheduledRequest r0{};
    r0.compute_logits = true;
    r0.sample = true;
    r0.sampling.presence_penalty = 0.0f;

    ScheduledRequest r1{};
    r1.compute_logits = true;
    r1.sample = false;
    r1.sampling.presence_penalty = 1.0f;

    std::vector<ScheduledRequest> idle{r0, r1};
    check(!batch_has_presence_penalty(idle), "zero or non-sampled batch uses fast path");

    r0.sampling.presence_penalty = -0.25f;
    std::vector<ScheduledRequest> active{r0, r1};
    check(batch_has_presence_penalty(active), "non-zero sampled batch enables presence penalty");
}

void test_sync_lifecycle_and_slot_isolation() {
    constexpr uint32_t kVocab = 128u;
    constexpr uint32_t kSlots = 4u;
    const uint32_t words = presence_bitset_words(kVocab);
    std::vector<uint32_t> bitsets(static_cast<std::size_t>(kSlots) * words, 0u);
    std::vector<PresenceSlotSyncState> states(kSlots);

    std::vector<int32_t> gen0;
    std::vector<int32_t> gen1 = {65, 66};

    ScheduledRequest r0{};
    r0.handle = RequestHandle{0u, 1u};
    r0.compute_logits = true;
    r0.sample = true;
    r0.sampling.presence_penalty = 1.0f;
    r0.presence_tokens = gen0.data();
    r0.presence_token_count = 0u;

    ScheduledRequest r1{};
    r1.handle = RequestHandle{1u, 7u};
    r1.compute_logits = true;
    r1.sample = true;
    r1.sampling.presence_penalty = -0.5f;
    r1.presence_tokens = gen1.data();
    r1.presence_token_count = static_cast<uint32_t>(gen1.size());

    PresenceSyncPlan plan;
    std::vector<ScheduledRequest> batch{r0, r1};
    check(plan_presence_sync(batch, kVocab, kSlots, states, plan).ok(), "initial sync plan ok");
    check(plan.clear_slots.size() == 2u, "both fresh slots cleared");
    check(plan.updates.size() == 2u, "slot 1 emits two initial tokens, slot 0 prefill emits zero");
    apply_presence_sync_host(plan, words, kVocab, bitsets);
    commit_presence_sync_states(plan, states);

    check(bitsets[0] == 0u && bitsets[1] == 0u, "slot 0 bitset empty after prefill");
    check((bitsets[words + (65u >> 5)] & (1u << (65u & 31u))) != 0u, "slot 1 token 65 marked");
    check((bitsets[words + (66u >> 5)] & (1u << (66u & 31u))) != 0u, "slot 1 token 66 marked");

    gen0.push_back(5);
    gen0.push_back(5);
    gen0.push_back(33);
    r0.presence_tokens = gen0.data();
    r0.presence_token_count = static_cast<uint32_t>(gen0.size());
    batch = {r0, r1};
    check(plan_presence_sync(batch, kVocab, kSlots, states, plan).ok(), "incremental sync ok");
    check(plan.clear_slots.empty(), "existing generation does not clear bitsets");
    check(plan.updates.size() == 3u, "only new slot 0 tokens emitted");
    apply_presence_sync_host(plan, words, kVocab, bitsets);
    commit_presence_sync_states(plan, states);

    check((bitsets[5u >> 5] & (1u << 5u)) != 0u, "slot 0 token 5 marked");
    check((bitsets[33u >> 5] & (1u << (33u & 31u))) != 0u, "slot 0 token 33 marked");
    check((bitsets[words + (5u >> 5)] & (1u << 5u)) == 0u, "slot 1 isolated from slot 0");

    std::vector<int32_t> reused_gen = {10};
    r0.handle = RequestHandle{0u, 2u};
    r0.presence_tokens = reused_gen.data();
    r0.presence_token_count = static_cast<uint32_t>(reused_gen.size());
    batch = {r0};
    check(plan_presence_sync(batch, kVocab, kSlots, states, plan).ok(), "slot reuse sync ok");
    check(plan.clear_slots.size() == 1u && plan.clear_slots[0] == 0u,
          "incremented generation clears reused slot");
    apply_presence_sync_host(plan, words, kVocab, bitsets);
    commit_presence_sync_states(plan, states);

    check((bitsets[5u >> 5] & (1u << 5u)) == 0u, "previous request token 5 cleared on reuse");
    check((bitsets[10u >> 5] & (1u << 10u)) != 0u, "new request token 10 marked on reuse");
    check((bitsets[words + (65u >> 5)] & (1u << (65u & 31u))) != 0u, "slot 1 unaffected by slot 0 reuse");

    invalidate_presence_sync_states(plan, states);
    check(states[0].generation == 0u && states[0].synced_count == 0u,
          "invalidation resets slot sync state");
    check(plan_presence_sync(batch, kVocab, kSlots, states, plan).ok(), "resync after invalidate ok");
    check(plan.clear_slots.size() == 1u && plan.updates.size() == 1u,
          "resync after invalidate rebuilds slot bitset");

    ScheduledRequest bad_slot = r0;
    bad_slot.handle = RequestHandle{kSlots, 1u};
    check(!plan_presence_sync(std::span(&bad_slot, 1u), kVocab, kSlots, states, plan).ok(),
          "out-of-range slot rejected");

    ScheduledRequest bad_ptr = r0;
    bad_ptr.presence_tokens = nullptr;
    bad_ptr.presence_token_count = 2u;
    check(!plan_presence_sync(std::span(&bad_ptr, 1u), kVocab, kSlots, states, plan).ok(),
          "null presence_tokens with non-zero count rejected");

    ScheduledRequest bad_pen = r0;
    bad_pen.sampling.presence_penalty = 2.5f;
    check(!plan_presence_sync(std::span(&bad_pen, 1u), kVocab, kSlots, states, plan).ok(),
          "out-of-range presence_penalty rejected in sync plan");
}

void test_post_thinking_catchup_sync() {
    constexpr uint32_t kVocab = 64u;
    constexpr uint32_t kSlots = 2u;
    const uint32_t words = presence_bitset_words(kVocab);
    std::vector<uint32_t> bitsets(static_cast<std::size_t>(kSlots) * words, 0u);
    std::vector<PresenceSlotSyncState> states(kSlots);

    std::vector<int32_t> generated = {3, 7, 15, 40};
    ScheduledRequest r{};
    r.handle = RequestHandle{0u, 3u};
    r.compute_logits = true;
    r.sample = true;
    r.sampling.presence_penalty = 0.0f;
    r.presence_tokens = generated.data();
    r.presence_token_count = static_cast<uint32_t>(generated.size());
    check(!batch_has_presence_penalty(std::span(&r, 1u)), "thinking phase with 0.0 skips penalty");

    r.sampling.presence_penalty = 1.25f;
    PresenceSyncPlan plan;
    check(plan_presence_sync(std::span(&r, 1u), kVocab, kSlots, states, plan).ok(),
          "post_thinking activation sync ok");
    check(plan.clear_slots.size() == 1u && plan.updates.size() == 4u,
          "all thinking tokens caught up on first non-zero post_thinking step");
    apply_presence_sync_host(plan, words, kVocab, bitsets);
    commit_presence_sync_states(plan, states);
    for (int32_t tok : generated) {
        check((bitsets[static_cast<uint32_t>(tok) >> 5] & (1u << (static_cast<uint32_t>(tok) & 31u))) != 0u,
              "caught-up token bit set");
    }
}

void test_apply_logits_and_composition() {
    constexpr uint32_t kVocab = 64u;
    const uint32_t words = presence_bitset_words(kVocab);
    std::vector<uint32_t> bitsets(2u * words, 0u);
    bitsets[0] |= (1u << 2u) | (1u << 5u);
    bitsets[1] |= (1u << (35u & 31u));
    bitsets[words + 0] |= (1u << 1u) | (1u << 3u);

    std::vector<float> logits(3u * kVocab, 0.0f);
    logits[2] = 5.0f;
    logits[4] = 4.5f;
    logits[5] = -std::numeric_limits<float>::infinity();
    logits[35] = std::numeric_limits<float>::quiet_NaN();

    logits[kVocab + 1] = 3.0f;
    logits[kVocab + 3] = -std::numeric_limits<float>::infinity();
    logits[kVocab + 6] = 4.0f;

    logits[2u * kVocab + 2] = 9.0f;

    PresenceRow sp[3]{};
    sp[0].presence_penalty = 1.5f;
    sp[0].presence_bitset = bitsets.data();

    sp[1].presence_penalty = -1.5f;
    sp[1].presence_bitset = bitsets.data() + words;

    sp[2].presence_penalty = 2.0f;

    apply_presence_penalty_host(logits.data(), sp, nullptr, nullptr, nullptr, 3u, kVocab, kVocab);

    check(approx(logits[2], 3.5f), "positive penalty subtracts from seen token");
    check(approx(logits[4], 4.5f), "unseen token untouched");
    check(std::isinf(logits[5]) && logits[5] < 0.0f, "-Inf bitmask preserved under positive penalty");
    check(std::isnan(logits[35]), "NaN preserved for invalid logit detection");
    std::vector<float> row0(logits.begin(), logits.begin() + kVocab);
    row0[35] = 0.0f;
    check(greedy_argmax(row0) == 4u, "positive penalty shifts greedy argmax from repeated token 2 to 4");

    check(approx(logits[kVocab + 1], 4.5f), "negative penalty boosts seen token");
    check(std::isinf(logits[kVocab + 3]) && logits[kVocab + 3] < 0.0f,
          "-Inf bitmask preserved under negative penalty");
    check(approx(logits[kVocab + 6], 4.0f), "unseen token untouched in negative penalty row");
    std::vector<float> row1(logits.begin() + kVocab, logits.begin() + 2u * kVocab);
    check(greedy_argmax(row1) == 1u, "negative penalty boosts seen token 1 above unseen token 6");

    check(approx(logits[2u * kVocab + 2], 9.0f), "mode == 0 row untouched");
}

void test_spec_verify_chain_and_tree() {
    constexpr uint32_t kVocab = 64u;
    const uint32_t words = presence_bitset_words(kVocab);
    std::vector<uint32_t> bitset(words, 0u);
    bitset[0] |= (1u << 10u);

    const std::vector<int32_t> chain_tokens = {10, 11, 10, 11, 12};
    std::vector<float> chain_logits(5u * kVocab, 10.0f);
    std::vector<PresenceRow> sp(5u);
    for (uint32_t j = 0u; j < 5u; ++j) {
        sp[j].presence_penalty = 1.0f;
        sp[j].presence_bitset = bitset.data();
        sp[j].presence_row_begin = 0u;
        sp[j].presence_spec_step = static_cast<uint8_t>(j);
    }
    apply_presence_penalty_host(chain_logits.data(), sp.data(), chain_tokens.data(),
                                nullptr, nullptr, 5u, kVocab, kVocab);

    check(approx(chain_logits[0u * kVocab + 10], 9.0f) && approx(chain_logits[0u * kVocab + 11], 10.0f),
          "chain row 0 penalizes only committed bitset");
    check(approx(chain_logits[1u * kVocab + 10], 9.0f) && approx(chain_logits[1u * kVocab + 11], 9.0f) &&
              approx(chain_logits[1u * kVocab + 12], 10.0f),
          "chain row 1 adds draft d0=11");
    check(approx(chain_logits[2u * kVocab + 10], 9.0f) && approx(chain_logits[2u * kVocab + 11], 9.0f),
          "chain row 2 does not double-penalize d1=10 already in bitset");
    check(approx(chain_logits[3u * kVocab + 11], 9.0f) && approx(chain_logits[3u * kVocab + 12], 10.0f),
          "chain row 3 does not double-penalize duplicate draft d2=11");
    check(approx(chain_logits[4u * kVocab + 10], 9.0f) && approx(chain_logits[4u * kVocab + 11], 9.0f) &&
              approx(chain_logits[4u * kVocab + 12], 9.0f) && approx(chain_logits[4u * kVocab + 13], 10.0f),
          "chain row 4 penalizes unique set {10, 11, 12} once each");

    const std::vector<int32_t> tree_tokens = {10, 20, 21, 20, 22};
    const std::vector<int32_t> tree_parent = {-1, 0, 0, 1, 2};
    const std::vector<uint32_t> output_rows = {0u, 1u, 2u, 3u, 4u};
    std::vector<float> tree_logits(5u * kVocab, 10.0f);
    apply_presence_penalty_host(tree_logits.data(), sp.data(), tree_tokens.data(),
                                output_rows.data(), tree_parent.data(), 5u, kVocab, kVocab);

    check(approx(tree_logits[0u * kVocab + 10], 9.0f) && approx(tree_logits[0u * kVocab + 20], 10.0f),
          "tree root penalizes only committed bitset");
    check(approx(tree_logits[1u * kVocab + 20], 9.0f) && approx(tree_logits[1u * kVocab + 21], 10.0f),
          "tree branch A node 1 penalizes 20 and not sibling 21");
    check(approx(tree_logits[2u * kVocab + 21], 9.0f) && approx(tree_logits[2u * kVocab + 20], 10.0f),
          "tree branch B node 2 penalizes 21 and not sibling 20");
    check(approx(tree_logits[3u * kVocab + 20], 9.0f) && approx(tree_logits[3u * kVocab + 21], 10.0f),
          "tree node 3 with duplicate ancestor 20->20 penalizes 20 only once");
    check(approx(tree_logits[4u * kVocab + 10], 9.0f) && approx(tree_logits[4u * kVocab + 21], 9.0f) &&
              approx(tree_logits[4u * kVocab + 22], 9.0f) && approx(tree_logits[4u * kVocab + 20], 10.0f),
          "tree node 4 penalizes path {10, 21, 22} and excludes branch A token 20");
}

void test_scheduler_plumbing() {
    RuntimeRequest r0;
    r0.state = RequestState::Active;
    r0.sequence.max_seq_len = 64;
    r0.sequence.position = 2;
    r0.input_tokens = {1, 2};
    r0.generated = {11, 12};
    r0.generated_tokens = 2;
    r0.pending_decode_token = 12;
    r0.max_new_tokens = 16;
    r0.sampling.presence_penalty = 0.75f;

    RuntimeRequest r1;
    r1.state = RequestState::Active;
    r1.sequence.max_seq_len = 64;
    r1.sequence.position = 0;
    r1.input_tokens = {3, 4};
    r1.max_new_tokens = 16;
    r1.sampling.presence_penalty = -0.5f;

    std::vector<const RuntimeRequest*> active{&r0, &r1};
    auto plan = schedule_requests(active, 32, 0, 16, nullptr);
    check(plan.ok() && plan.value().scheduled_requests.size() == 2u, "mixed decode+prefill plan ok");
    if (plan.ok() && plan.value().scheduled_requests.size() == 2u) {
        const auto& s = plan.value().scheduled_requests;
        check(s[0].sampling.presence_penalty == 0.75f &&
                  s[0].presence_tokens == r0.generated.data() &&
                  s[0].presence_token_count == 2u,
              "decode scheduled request plumbs generated tokens and presence_penalty");
        check(s[1].sampling.presence_penalty == -0.5f &&
                  s[1].presence_token_count == 0u,
              "prefill scheduled request starts with 0 generated tokens");
    }
}

void test_non_monotonic_prefix_resync_and_transient_tokens() {
    constexpr uint32_t kVocab = 64u;
    const uint32_t words = presence_bitset_words(kVocab);
    std::vector<uint32_t> bitsets(2u * words, 0u);
    std::vector<PresenceSlotSyncState> states(2u);

    std::vector<int32_t> toks = {5, 10, 20};
    ScheduledRequest req{};
    req.handle = {0u, 1u};
    req.compute_logits = true;
    req.sample = true;
    req.sampling.presence_penalty = 1.5f;
    req.presence_tokens = toks.data();
    req.presence_token_count = static_cast<uint32_t>(toks.size());

    PresenceSyncPlan plan;
    check(plan_presence_sync(std::span<const ScheduledRequest>(&req, 1u), kVocab, 2u, states, plan).ok(),
          "initial sync ok");
    apply_presence_sync_host(plan, words, kVocab, bitsets);
    commit_presence_sync_states(plan, states);
    check((bitsets[0] & (1u << 20u)) != 0u, "initial token 20 set in bitset");

    // Mutate tail token with identical length (simulating rejected speculative draft replaced by target token).
    toks[2] = 25;
    check(plan_presence_sync(std::span<const ScheduledRequest>(&req, 1u), kVocab, 2u, states, plan).ok(),
          "mutated same-length prefix sync ok");
    check(plan.clear_slots.size() == 1u && plan.clear_slots[0] == 0u,
          "mutated same-length prefix forces slot clear");
    apply_presence_sync_host(plan, words, kVocab, bitsets);
    commit_presence_sync_states(plan, states);
    check((bitsets[0] & (1u << 20u)) == 0u, "rejected token 20 cleared from bitset");
    check((bitsets[0] & (1u << 25u)) != 0u, "replacement token 25 present in bitset");
    check((bitsets[0] & (1u << 5u)) != 0u && (bitsets[0] & (1u << 10u)) != 0u,
          "retained prefix tokens 5 and 10 restored in bitset");

    // Transient tokens must apply once, skip committed tokens and duplicates, and leave bitset untouched.
    std::vector<float> logits(kVocab, 10.0f);
    PresenceRow row{};
    row.presence_bitset = bitsets.data();
    row.presence_penalty = 1.5f;
    row.transient_tokens[0] = 30;
    row.transient_tokens[1] = 25;  // already in committed bitset
    row.transient_tokens[2] = 30;  // duplicate transient token
    row.transient_token_count = 3u;
    apply_presence_penalty_host(logits.data(), &row, nullptr, nullptr, nullptr, 1u, kVocab, kVocab);
    check(approx(logits[25], 8.5f), "committed token 25 penalized exactly once despite transient repeat");
    check(approx(logits[30], 8.5f), "transient token 30 penalized exactly once despite duplicate");
    check(approx(logits[31], 10.0f), "unseen token 31 untouched");
    check((bitsets[0] & (1u << 30u)) == 0u, "transient token 30 did not mutate committed bitset");
}

}

int main() {
    test_bitset_words_and_fast_path();
    test_sync_lifecycle_and_slot_isolation();
    test_post_thinking_catchup_sync();
    test_apply_logits_and_composition();
    test_spec_verify_chain_and_tree();
    test_scheduler_plumbing();
    test_non_monotonic_prefix_resync_and_transient_tokens();
    if (g_fail == 0) {
        std::printf("test_presence_penalty: ok\n");
        return 0;
    }
    std::printf("test_presence_penalty: failed=%d\n", g_fail);
    return 1;
}
