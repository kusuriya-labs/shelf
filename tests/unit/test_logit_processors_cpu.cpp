#include <shelf/components/sampling/logit_processor.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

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

void test_needs_processing() {
    shelf::runtime::LogitProcessRequest empty{};
    check(!shelf::runtime::needs_host_logit_processing(empty), "empty request needs no processing");

    shelf::runtime::LogitProcessRequest with_pen{};
    with_pen.presence_penalty = 0.5f;
    check(shelf::runtime::needs_host_logit_processing(with_pen), "presence penalty activates");

    std::vector<uint32_t> mask = {0xFFFFFFFFu};
    shelf::runtime::LogitProcessRequest with_mask{};
    with_mask.grammar_bitmask = mask;
    check(shelf::runtime::needs_host_logit_processing(with_mask), "grammar mask activates");

    std::vector<int32_t> rep_ids = {2};
    shelf::runtime::RepetitionGuardView rep{rep_ids, 1.0f};
    shelf::runtime::LogitProcessRequest with_rep{};
    with_rep.repetition_guard = &rep;
    check(shelf::runtime::needs_host_logit_processing(with_rep), "repetition guard activates");
}

void test_presence_union_and_bounds() {
    std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    std::vector<int32_t> history = {1, 3, 1};
    std::vector<int32_t> drafts = {3, 4};
    std::vector<uint32_t> scratch;

    auto st = shelf::runtime::apply_presence_penalty_tokens_host(
        logits, 1.25f, history, drafts, scratch);
    check(st.ok(), "presence penalty union succeeds");
    check(approx(logits[0], 1.0f), "token 0 untouched");
    check(approx(logits[1], 0.75f), "token 1 penalized once despite duplicate in history");
    check(approx(logits[2], 3.0f), "token 2 untouched");
    check(approx(logits[3], 2.75f), "token 3 penalized once across history+drafts");
    check(approx(logits[4], 3.75f), "token 4 penalized from draft prefix");

    const std::size_t cap_before = scratch.capacity();
    st = shelf::runtime::apply_presence_penalty_tokens_host(
        logits, -0.5f, history, {}, scratch);
    check(st.ok(), "negative presence penalty within bounds succeeds");
    check(scratch.capacity() == cap_before, "scratch capacity reused without reallocation");

    check(!shelf::runtime::apply_presence_penalty_tokens_host(
               logits, 2.5f, history, {}, scratch).ok(),
          "penalty > max rejected");
    check(!shelf::runtime::apply_presence_penalty_tokens_host(
               logits, -2.5f, history, {}, scratch).ok(),
          "penalty < min rejected");
    check(!shelf::runtime::apply_presence_penalty_tokens_host(
               logits, std::numeric_limits<float>::quiet_NaN(), history, {}, scratch).ok(),
          "NaN penalty rejected");

    std::vector<int32_t> bad_neg = {-1};
    check(!shelf::runtime::apply_presence_penalty_tokens_host(
               logits, 1.0f, bad_neg, {}, scratch).ok(),
          "negative token id rejected");

    std::vector<int32_t> bad_oob = {5};
    check(!shelf::runtime::apply_presence_penalty_tokens_host(
               logits, 1.0f, {}, bad_oob, scratch).ok(),
          "out-of-range draft token rejected");
}

void test_ordering_and_grammar_dominates() {
    std::vector<float> logits = {1.0f, 2.0f, 3.0f, 4.0f};
    std::vector<shelf::runtime::LogitBiasEntry> biases = {
        {0u, 10.0f},
        {1u, -100.0f},
        {2u, 2.0f},
    };
    std::vector<int32_t> history = {2};
    std::vector<int32_t> rep_ids = {2};
    shelf::runtime::RepetitionGuardView rep{rep_ids, 0.5f};
    std::vector<uint32_t> mask = {0b1100u};
    std::vector<uint32_t> scratch;

    shelf::runtime::LogitProcessRequest req{};
    req.logit_biases = biases;
    req.presence_penalty = 1.0f;
    req.history_tokens = history;
    req.repetition_guard = &rep;
    req.grammar_bitmask = mask;

    auto st = shelf::runtime::apply_logit_processors_host(logits, req, scratch);
    check(st.ok(), "combined pipeline succeeds");
    check(logits[0] == -std::numeric_limits<float>::infinity(),
          "grammar mask overrides positive logit bias on disallowed token 0");
    check(logits[1] == -std::numeric_limits<float>::infinity(),
          "token 1 hard banned and disallowed");
    check(approx(logits[2], 3.5f),
          "token 2 applies bias(+2) then presence(-1) then repetition(-0.5)");
    check(approx(logits[3], 4.0f), "token 3 allowed and untouched");

    std::vector<uint32_t> bad_mask = {0b11u, 0b11u};
    check(!shelf::runtime::apply_grammar_bitmask_host(logits, bad_mask).ok(),
          "wrong mask width rejected");
}

void test_ja_langmix_host() {
    shelf::runtime::JaLangMixConfig cfg{};
    cfg.enabled = true;
    cfg.tau_hanzi = 6.0f;
    cfg.delta_hanzi = 12.0f;
    cfg.tau_other = 8.0f;
    cfg.delta_other = 12.0f;
    cfg.token_classes = {
        static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::JisJa),
        static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::NonJisHanzi),
        static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Hangul),
        static_cast<uint8_t>(shelf::runtime::LangMixTokenClass::Neutral),
    };

    std::vector<float> logits = {9.0f, 10.0f, 8.0f, 5.0f};
    shelf::runtime::JaLangMixRowView view{&cfg, shelf::runtime::kLangMixGuardActiveBit};
    auto st = shelf::runtime::apply_ja_langmix_guard_host(logits, view);
    check(st.ok(), "ja_langmix guard host succeeds");
    check(approx(logits[0], 9.0f), "JisJa untouched");
    check(approx(logits[1], -2.0f), "NonJisHanzi suppressed by delta_hanzi");
    check(approx(logits[2], -4.0f), "Hangul suppressed by delta_other");
    check(approx(logits[3], 5.0f), "Neutral untouched");

    std::vector<float> inactive_logits = {9.0f, 10.0f, 8.0f, 5.0f};
    shelf::runtime::JaLangMixRowView inactive_view{&cfg, 0u};
    st = shelf::runtime::apply_ja_langmix_guard_host(inactive_logits, inactive_view);
    check(st.ok() && approx(inactive_logits[1], 10.0f), "inactive flag leaves logits unchanged");
}

}

int main() {
    test_needs_processing();
    test_presence_union_and_bounds();
    test_ordering_and_grammar_dominates();
    test_ja_langmix_host();
    if (g_fail != 0) {
        std::printf("FAILED: %d checks\n", g_fail);
        return 1;
    }
    std::printf("PASS test_logit_processors_cpu\n");
    return 0;
}
