#include "support/test_harness.h"

#include <shelf/components/gpu_mcu/sampling/in_wgp_sampling_engine.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cfloat>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace smp = shelf::runtime::gpu_mcu::sampling;

std::vector<std::string> build_mini_json_vocab() {
    return {
        "{",
        "}",
        "\"",
        ":",
        ",",
        " ",
        "name",
        "age",
        "ok",
        "Tokyo",
        "true",
        "false",
        "null",
        "42",
        "\": \"",
        "\", \"",
        "\"}",
        "bad\x01ctrl",
        "hello",
        "<eos>",
    };
}

}

int main(int argc, char** argv) {
    shelf_test::TestContext ctx;

    ctx.check(smp::kInWgpSamplingLdsBudgetBytes == 131072u, "LDS budget matches 128 KiB");
    ctx.check(smp::kInWgpMaxPresencePenaltyMilli == 2000u, "max presence penalty milli is 2000");
    ctx.check(smp::kInWgpHistoryTokenBytes == 4u, "history token entry is 4 B");
    ctx.check(smp::kInWgpPenaltyEntryBytes == 4u, "penalty entry is 4 B");
    ctx.check(smp::kInWgpDryPenaltyCapMilliLimit == 0x80000000u, "DRY cap limit is 2^31");

    {
        smp::InWgpSamplingLdsLayout l{};
        l.lds_budget_bytes = 131072u;
        l.history_ring_len = 4096u;
        l.penalty_table_entries = 4096u;
        l.dfa_table_bytes = 16384u;
        l.scratch_bytes = 16384u;
        ctx.check(l.fits(true), "default LDS layout fits within 128 KiB");
        ctx.check(l.history_offset() == 0ull, "history offset is 0");
        ctx.check(l.penalty_offset() == 16384ull, "penalty offset follows history");
        ctx.check(l.dfa_offset() == 32768ull, "dfa offset follows penalty");
        ctx.check(l.scratch_offset(true) == 49152ull, "scratch offset follows dfa");

        smp::InWgpSamplingLdsLayout exact = l;
        exact.scratch_bytes = 131072u - (16384u + 16384u + 16384u);
        ctx.check(exact.fits(true), "exact 128 KiB LDS layout fits");
        exact.scratch_bytes += 1u;
        ctx.check(!exact.fits(true), "128 KiB + 1 B LDS layout rejected");
    }

    {
        std::vector<int32_t> ring(8u, -1);
        uint64_t total_steps = 0ull;
        for (int32_t t = 0; t < 25; ++t) {
            smp::in_wgp_history_ring_push(ring.data(), 8u, total_steps, 100 + t);
        }
        ctx.check(total_steps == 25ull, "monotonic ring step count");
        ctx.check(ring[24u % 8u] == 124, "wrapped ring stores newest token at step % len");
        ctx.check(ring[17u % 8u] == 117, "wrapped ring retains window tokens");
    }

    {
        ctx.check(smp::in_wgp_is_finite_f32(smp::apply_finite_penalty(1.5f, 0.5f)),
                  "finite penalty preserves finiteness");
        ctx.check(smp::apply_finite_penalty(1.5f, 0.5f) == 1.0f,
                  "finite penalty subtracts exactly");
        ctx.check(smp::in_wgp_is_finite_f32(smp::apply_finite_penalty(-FLT_MAX, 2.0f)),
                  "underflow clamped to finite -FLT_MAX");
        ctx.check(smp::in_wgp_is_neg_inf_f32(smp::apply_finite_penalty(-INFINITY, 2.0f)),
                  "masked -inf stays -inf under finite penalty");
        ctx.check(smp::in_wgp_is_neg_inf_f32(smp::apply_repetition_penalty_finite(-INFINITY, 1.5f)),
                  "masked -inf stays -inf under repetition penalty");
    }

    {
        std::vector<int32_t> ring(16u, -1);
        uint64_t total_steps = 0ull;
        const int32_t seq[] = {10, 20, 30, 40, 10, 20, 30};
        for (int32_t t : seq) {
            smp::in_wgp_history_ring_push(ring.data(), 16u, total_steps, t);
        }
        smp::InWgpDryConfig dry{};
        dry.enabled = 1u;
        dry.multiplier = 0.8f;
        dry.base = 2.0f;
        dry.allowed_length = 2u;
        dry.max_match_len = 8u;
        dry.penalty_cap_milli = 10000u;

        const uint32_t m40 = smp::dry_compute_match_len_for_token(
            40, ring.data(), 16u, total_steps, nullptr, 0u, dry);
        ctx.check(m40 == 4u, "DRY detects 4-token suffix match (10,20,30 -> 40)");
        const float p40 = smp::dry_penalty_from_match_len(m40, dry);
        ctx.check(std::fabs(p40 - 3.2f) < 1e-5f, "DRY penalty 0.8 * 2^(4-2) == 3.2");

        smp::InWgpDryEntry entries[16]{};
        uint32_t count = 0u;
        ctx.check(smp::dry_build_penalty_table_host(
                      ring.data(), 16u, total_steps, nullptr, 0u, dry, entries, 16u, count),
                  "DRY table build succeeds");
        ctx.check(count == 1u && entries[0].token_id == 40 && entries[0].match_len == 4u,
                  "DRY table finds exact penalized token");

        dry.breaker_count = 1u;
        dry.breakers[0] = 20;
        const uint32_t m40_brk = smp::dry_compute_match_len_for_token(
            40, ring.data(), 16u, total_steps, nullptr, 0u, dry);
        ctx.check(m40_brk == 2u, "DRY sequence breaker stops suffix extension at token 20");

        dry.penalty_cap_milli = 1500u;
        ctx.check(std::fabs(smp::dry_penalty_from_match_len(10u, dry) - 1.5f) < 1e-5f,
                  "DRY penalty respects finite cap");
    }

    {
        const smp::InWgpPresenceConfig cfg{0.5f, 0.25f, 2.0f, 0u};
        ctx.check(smp::apply_presence_freq_rep_penalties(-2.0f, cfg, true, 2u) == -5.0f &&
                  smp::apply_presence_freq_rep_penalties(4.0f, cfg, true, 2u) == 1.0f,
                  "repetition uses the original sign before additive penalties");
        int32_t ring[5]{};
        uint64_t total = (1ull << 32u) + 3u;
        for (int32_t tok : {9, 1, 2, 3, 1, 2}) smp::in_wgp_history_ring_push(ring, 5u, total, tok);
        const int32_t spec[] = {3, 1};
        bool present = false;
        uint32_t count = 0;
        smp::lookup_token_history_stats(1, ring, 5u, total, nullptr, 0u, spec, 2u, 4u, true, present, count);
        ctx.check(present && count == 2u, "frequency window spans wrapped ring and speculative tokens");
        smp::InWgpDryConfig dry{};
        dry.enabled = 1u;
        dry.multiplier = 1.0f;
        dry.max_match_len = 5u;
        dry.penalty_last_n = 4u;
        ctx.check(smp::dry_compute_match_len_for_token(2, ring, 5u, total, spec, 2u, dry) == 2u,
                  "DRY compares only the configured last N tokens");
        dry.penalty_last_n = 3u;
        ctx.check(smp::dry_compute_match_len_for_token(2, ring, 5u, total, spec, 2u, dry) == 0u,
                  "DRY excludes earlier matches");
    }
    {
        auto accepts = [](std::initializer_list<std::string_view> parts) {
            uint32_t st = smp::detail::kJsonStStart;
            for (auto part : parts) st = smp::detail::step_json_obj_piece(st, part);
            return st == smp::detail::kJsonStDone;
        };
        ctx.check(accepts({R"({"\u0)", R"(061":"\u3)", R"(042\"\\","n":-0.1e+2})"}),
                  "key and value escape boundaries and exponent");
        ctx.check(accepts({R"({"k":t)", "ru", R"(e,"x":fals)", R"(e,"y":nu)", "ll}"}),
                  "literal boundaries");
        ctx.check(accepts({"{\"x\":\"\xE3", "\x81", "\x82\"}"}), "split UTF-8 codepoint");
        ctx.check(!accepts({"{\"x\":\"\xED", "\xA0\x80\"}"}) &&
                  !accepts({"{\"x\":\"\xF4\x90\x80\x80\"}"}) &&
                  !accepts({"{\"x\":\"\xC0\xAF\"}"}), "reject surrogate, overflow and overlong UTF-8");
        for (auto bad : {R"({"x":01})", R"({"x":1.})", R"({"x":1e+})", R"({"x":true,})",
                         R"({"x":{}})", R"({"x":[]})", R"({"x":"\q"})", R"({"x":"\u0ZZ0"})"}) {
            ctx.check(!accepts({bad}), "reject malformed or nested input in flat JSON mode");
        }
    }

    const std::vector<std::string> vocab = build_mini_json_vocab();
    const std::vector<int32_t> stops = {19};
    const auto dfa = smp::compile_json_object_dfa_from_vocab(vocab, stops, 32768u);
    for (uint32_t i = 0; i < dfa.num_states; ++i) {
        ctx.check((smp::dfa_token_next_state(dfa.view(), i, 19) == dfa.accept_state) ==
                  (i == dfa.accept_state), "EOS only from accepting state");
    }
    ctx.check(dfa.fits_in_wgp, "compiled mini JSON DFA fits in WGP budget");
    ctx.check(dfa.num_states == smp::detail::kJsonObjStates, "JSON state count matches compiler");
    ctx.check(dfa.num_token_classes > 0u, "JSON object DFA has positive token classes");
    ctx.check(dfa.token_to_class[17] == smp::kInWgpDfaUnmappedClass,
              "control-char token is unmapped / disallowed");

    {
        smp::InWgpSamplingState st{};
        st.layout.lds_budget_bytes = 131072u;
        st.layout.history_ring_len = 256u;
        st.layout.penalty_table_entries = 256u;
        st.layout.dfa_table_bytes = dfa.actual_table_bytes;
        st.layout.scratch_bytes = 4096u;
        st.presence.presence_penalty = 0.5f;
        st.dry.enabled = 1u;
        st.dry.multiplier = 0.8f;
        st.dry.base = 1.75f;
        st.dry.allowed_length = 2u;
        st.dry.max_match_len = 32u;
        st.dry.penalty_cap_milli = 10000u;
        st.dfa = dfa.view();
        st.unsupported_constraints = 0u;
        st.host_fallback_enabled = 1u;
        st.in_wgp_execution_allowed = 1u;
        st.vocab_size = static_cast<uint32_t>(vocab.size());

        ctx.check(smp::validate_in_wgp_sampling_plan(st) == smp::InWgpSamplingError::Ok,
                  "valid combined plan passes validator");

        const std::string plan_json = smp::format_in_wgp_sampling_plan_json(st);
        ctx.check(plan_json.find("\"lds_budget_bytes\": 131072") != std::string::npos,
                  "exported plan JSON contains lds_budget_bytes");
        ctx.check(plan_json.find("\"dfa_transitions\": [") != std::string::npos,
                  "exported plan JSON contains dfa_transitions");

        if (argc >= 3 && std::string(argv[1]) == "--dump-plan-json") {
            std::ofstream ofs(argv[2]);
            ofs << plan_json;
        }

        auto broken = st;
        --broken.dfa.transition_count;
        ctx.check(smp::validate_in_wgp_sampling_plan(broken) ==
                  smp::InWgpSamplingError::DfaTransitionsLengthMismatch, "short table rejected before read");
        broken = st;
        broken.layout.dfa_table_bytes = 0u;
        ctx.check(smp::validate_in_wgp_sampling_plan(broken) ==
                  smp::InWgpSamplingError::DfaStorageTooSmall, "DFA bytes must be charged to LDS");
        broken = st;
        broken.dry.base = NAN;
        ctx.check(smp::validate_in_wgp_sampling_plan(broken) ==
                  smp::InWgpSamplingError::NonFiniteDryPenalty, "NaN DRY base rejected");
        smp::InWgpSamplingState bad_lds = st;
        bad_lds.layout.history_ring_len = 32768u;
        ctx.check(smp::validate_in_wgp_sampling_plan(bad_lds) ==
                      smp::InWgpSamplingError::LdsUsageExceedsBudget,
                  "validator rejects LDS overflow");

        smp::InWgpSamplingState bad_pres = st;
        bad_pres.presence.presence_penalty = 2.5f;
        ctx.check(smp::validate_in_wgp_sampling_plan(bad_pres) ==
                      smp::InWgpSamplingError::PresencePenaltyOutOfRange,
                  "validator rejects presence_penalty > 2.0");

        smp::InWgpSamplingState bad_nan = st;
        bad_nan.presence.presence_penalty = NAN;
        ctx.check(smp::validate_in_wgp_sampling_plan(bad_nan) ==
                      smp::InWgpSamplingError::NonFinitePresencePenalty,
                  "validator rejects NaN presence_penalty");

        smp::InWgpSamplingState bad_unsup = st;
        bad_unsup.unsupported_constraints = 1u;
        bad_unsup.in_wgp_execution_allowed = 1u;
        ctx.check(smp::validate_in_wgp_sampling_plan(bad_unsup) ==
                      smp::InWgpSamplingError::UnsupportedConstraintsMustFailClosed,
                  "validator rejects unsupported_constraints with in_wgp=true");

        smp::InWgpSamplingState good_unsup = bad_unsup;
        good_unsup.in_wgp_execution_allowed = 0u;
        good_unsup.host_fallback_enabled = 1u;
        ctx.check(smp::validate_in_wgp_sampling_plan(good_unsup) == smp::InWgpSamplingError::Ok,
                  "validator accepts fail-closed unsupported_constraints plan");

        smp::InWgpSamplingState bad_dfa_cap = st;
        bad_dfa_cap.dfa.max_table_bytes = dfa.actual_table_bytes - 4u;
        ctx.check(smp::validate_in_wgp_sampling_plan(bad_dfa_cap) ==
                      smp::InWgpSamplingError::DfaTableExceedsMaxBytes,
                  "validator rejects DFA table overflow");

        std::vector<uint32_t> oob_tr = dfa.transitions;
        oob_tr[0] = dfa.num_states;
        smp::InWgpSamplingState bad_oob = st;
        bad_oob.dfa.transitions = oob_tr.data();
        ctx.check(smp::validate_in_wgp_sampling_plan(bad_oob) ==
                      smp::InWgpSamplingError::DfaTransitionTargetOutOfBounds,
                  "validator rejects OOB DFA transition target");
    }

    {
        std::vector<int32_t> ring(64u, -1);
        std::vector<uint32_t> bitset(1u, 0u);
        smp::InWgpSamplingState st{};
        st.layout.lds_budget_bytes = 131072u;
        st.layout.history_ring_len = 64u;
        st.layout.penalty_table_entries = 64u;
        st.layout.dfa_table_bytes = dfa.actual_table_bytes;
        st.layout.scratch_bytes = 4096u;
        st.presence.presence_penalty = 0.5f;
        st.dry.enabled = 1u;
        st.dry.multiplier = 0.8f;
        st.dry.base = 1.75f;
        st.dry.allowed_length = 2u;
        st.dry.max_match_len = 16u;
        st.dry.penalty_cap_milli = 10000u;
        st.dfa = dfa.view();
        st.host_fallback_enabled = 1u;
        st.in_wgp_execution_allowed = 1u;
        st.vocab_size = static_cast<uint32_t>(vocab.size());
        st.history_ring = ring.data();
        st.history_ring_len = 64u;
        st.presence_bitset = bitset.data();
        st.presence_bitset_words = 1u;
        st.dfa_current_state = dfa.start_state;

        st.generation_limit = 2u;
        std::vector<float> short_scores(vocab.size(), 0.0f);
        short_scores[5] = 1000.0f;
        short_scores[0] = 2.0f;
        const auto first = smp::in_wgp_sample_candidates_cpu(
            st, st.dfa_current_state, nullptr, 0u, short_scores.data(), nullptr, st.vocab_size);
        ctx.check(first.token_id == 0, "reserve enough tokens to close JSON despite leading whitespace");
        const int32_t open = 0;
        const auto last = smp::in_wgp_sample_candidates_cpu(
            st, first.next_dfa_state, &open, 1u, short_scores.data(), nullptr, st.vocab_size);
        ctx.check(last.token_id == 1, "last available token must reach accept state");
        st.generation_limit = 0u;
        const std::vector<int32_t> plan_toks = {0, 2, 6, 14, 9, 15, 7, 2, 3, 5, 13, 1, 19};
        std::string generated;
        for (int32_t want : plan_toks) {
            std::vector<float> logits(vocab.size(), 1.0f);
            logits[17] = 100.0f;
            logits[want] = 10.0f;
            const auto res = smp::in_wgp_sample_candidates_cpu(
                st, st.dfa_current_state, nullptr, 0u,
                logits.data(), nullptr, static_cast<uint32_t>(vocab.size()));
            ctx.check(res.fallback_to_host == 0u, "JSON DFA step succeeds without fallback");
            ctx.check(res.token_id == want, "JSON DFA picks highest allowed token");
            smp::in_wgp_history_ring_push(st.history_ring, st.history_ring_len, st.history_total_steps, res.token_id);
            smp::presence_bitset_set(st.presence_bitset, st.presence_bitset_words, st.vocab_size, res.token_id);
            st.dfa_current_state = res.next_dfa_state;
            if (res.token_id != 19) generated += vocab[static_cast<size_t>(res.token_id)];
        }
        ctx.check(generated == "{\"name\": \"Tokyo\", \"age\": 42}",
                  "JSON DFA generates exact valid JSON object");
        ctx.check(st.dfa_current_state == dfa.accept_state, "JSON DFA ends in accept state");

        std::vector<float> all_masked(vocab.size(), -INFINITY);
        all_masked[17] = 50.0f;
        const auto dead_res = smp::in_wgp_sample_candidates_cpu(
            st, st.dfa_current_state, nullptr, 0u,
            all_masked.data(), nullptr, static_cast<uint32_t>(vocab.size()));
        ctx.check(dead_res.fallback_to_host == 1u && dead_res.token_id == -1 &&
                      dead_res.fallback_reason ==
                          static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::DfaDeadEnd),
                  "Dead-End forces deterministic host fallback");

        smp::InWgpSamplingState overflow_st = st;
        overflow_st.dfa.max_table_bytes = dfa.actual_table_bytes - 4u;
        std::vector<float> normal_logits(vocab.size(), 2.0f);
        const auto ov_res = smp::in_wgp_sample_candidates_cpu(
            overflow_st, overflow_st.dfa_current_state, nullptr, 0u,
            normal_logits.data(), nullptr, static_cast<uint32_t>(vocab.size()));
        ctx.check(ov_res.fallback_to_host == 1u && ov_res.token_id == -1 &&
                      ov_res.fallback_reason ==
                          static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::DfaTableOverflow),
                  "DFA table overflow forces deterministic host fallback");

        smp::InWgpSamplingState unsup_st = st;
        unsup_st.unsupported_constraints = 1u;
        unsup_st.in_wgp_execution_allowed = 0u;
        const auto un_res = smp::in_wgp_sample_candidates_cpu(
            unsup_st, unsup_st.dfa_current_state, nullptr, 0u,
            normal_logits.data(), nullptr, static_cast<uint32_t>(vocab.size()));
        ctx.check(un_res.fallback_to_host == 1u && un_res.token_id == -1 &&
                      un_res.fallback_reason ==
                          static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::UnsupportedConstraints),
                  "unsupported_constraints forces deterministic host fallback");
    }

    {
        constexpr uint32_t kVocab = 512u;
        std::vector<float> logits(kVocab, -2.0f);
        for (uint32_t i = 0u; i < 32u; ++i) {
            logits[i] = 5.0f - static_cast<float>(i) * 0.15f;
        }
        std::vector<int32_t> ring(smp::kInWgpDefaultHistoryRingLen, -1);
        std::vector<uint32_t> bitset((kVocab + 31u) / 32u, 0u);
        smp::InWgpSamplingState st{};
        st.vocab_size = kVocab;
        st.history_ring = ring.data();
        st.history_ring_len = smp::kInWgpDefaultHistoryRingLen;
        st.presence_bitset = bitset.data();
        st.presence_bitset_words = static_cast<uint32_t>(bitset.size());
        st.presence.presence_penalty = 1.0f;
        st.stochastic.temperature = 0.7f;
        st.stochastic.top_p = 0.95f;
        st.stochastic.top_k = 20u;
        st.stochastic.min_p = 0.0f;
        st.stochastic.seed = 42u;
        st.stochastic.sample_index = 7u;
        smp::presence_bitset_set(bitset.data(), static_cast<uint32_t>(bitset.size()), kVocab, 0);
        smp::in_wgp_history_ring_push(ring.data(), st.history_ring_len, st.history_total_steps, 0);

        const auto r0 = smp::in_wgp_sample_candidates_cpu(
            st, 0u, nullptr, 0u, logits.data(), nullptr, kVocab);
        const auto r1 = smp::in_wgp_sample_candidates_cpu(
            st, 0u, nullptr, 0u, logits.data(), nullptr, kVocab);
        ctx.check(r0.fallback_to_host == 0u && r0.token_id >= 0 && r0.token_id < 21 &&
                      r0.token_id == r1.token_id && r0.best_logit == r1.best_logit,
                  "Stochastic top_k=20 + presence_penalty is deterministic for fixed seed/index");

        st.stochastic.top_k = 0u;
        st.stochastic.top_p = 0.9f;
        st.stochastic.min_p = 0.05f;
        const auto r_full0 = smp::in_wgp_sample_candidates_cpu(
            st, 0u, nullptr, 0u, logits.data(), nullptr, kVocab);
        const auto r_full1 = smp::in_wgp_sample_candidates_cpu(
            st, 0u, nullptr, 0u, logits.data(), nullptr, kVocab);
        ctx.check(r_full0.fallback_to_host == 0u && r_full0.token_id >= 0 &&
                      r_full0.token_id == r_full1.token_id,
                  "Stochastic full-vocab top_p + min_p is deterministic");

        smp::InWgpSamplingState bad = st;
        bad.stochastic.temperature = -0.5f;
        const auto r_bad = smp::in_wgp_sample_candidates_cpu(
            bad, 0u, nullptr, 0u, logits.data(), nullptr, kVocab);
        ctx.check(r_bad.fallback_to_host == 1u &&
                      r_bad.fallback_reason ==
                          static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::InvalidPenaltyConfig),
                  "Negative temperature fails closed");

        ctx.check(smp::kInWgpMaxSamplingAttempts == 32u,
                  "Full-vocab stochastic rejection attempts capped at 32");

        for (uint32_t big_topk : {0u, 256u}) {
            smp::InWgpSamplingState last_n_st = st;
            last_n_st.stochastic.top_k = big_topk;
            last_n_st.presence.presence_penalty = 1.0f;
            last_n_st.presence.penalty_last_n = 4096u;
            const auto r_ln = smp::in_wgp_sample_candidates_cpu(
                last_n_st, 0u, nullptr, 0u, logits.data(), nullptr, kVocab);
            ctx.check(r_ln.fallback_to_host == 1u &&
                          r_ln.fallback_reason ==
                              static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::SamplingBudgetExceeded),
                      "Full-vocab top_k=0/256 with penalty_last_n=4096 falls back cleanly");

            smp::InWgpSamplingState freq_st = st;
            freq_st.stochastic.top_k = big_topk;
            freq_st.presence.presence_penalty = 0.0f;
            freq_st.presence.frequency_penalty = 0.5f;
            freq_st.presence.penalty_last_n = 0u;
            const auto r_fr = smp::in_wgp_sample_candidates_cpu(
                freq_st, 0u, nullptr, 0u, logits.data(), nullptr, kVocab);
            ctx.check(r_fr.fallback_to_host == 1u &&
                          r_fr.fallback_reason ==
                              static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::SamplingBudgetExceeded),
                      "Full-vocab top_k=0/256 with frequency_penalty!=0 falls back cleanly");
        }

        smp::InWgpSamplingState o1_st = st;
        o1_st.stochastic.top_k = 0u;
        o1_st.stochastic.top_p = 0.95f;
        o1_st.stochastic.min_p = 0.0f;
        o1_st.presence.presence_penalty = 1.5f;
        o1_st.presence.frequency_penalty = 0.0f;
        o1_st.presence.penalty_last_n = 0u;
        const auto r_o1 = smp::in_wgp_sample_candidates_cpu(
            o1_st, 0u, nullptr, 0u, logits.data(), nullptr, kVocab);
        ctx.check(r_o1.fallback_to_host == 0u && r_o1.token_id >= 0,
                  "Full-vocab top_k=0 with O(1) presence bitset executes without fallback");

        constexpr uint32_t kRejVocab = 16384u;
        std::vector<float> flat_logits(kRejVocab, 1.0f);
        std::vector<uint32_t> flat_bits((kRejVocab + 31u) / 32u, 0u);
        smp::InWgpSamplingState rej_st{};
        rej_st.vocab_size = kRejVocab;
        rej_st.presence_bitset = flat_bits.data();
        rej_st.presence_bitset_words = static_cast<uint32_t>(flat_bits.size());
        rej_st.stochastic.temperature = 1.0f;
        rej_st.stochastic.top_k = 0u;
        rej_st.stochastic.top_p = 1e-5f;
        rej_st.stochastic.min_p = 0.0f;
        rej_st.stochastic.seed = 2026u;
        rej_st.stochastic.sample_index = 0u;
        const auto t_start = std::chrono::steady_clock::now();
        const auto r_rej = smp::in_wgp_sample_candidates_cpu(
            rej_st, 0u, nullptr, 0u, flat_logits.data(), nullptr, kRejVocab);
        const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_start).count();
        ctx.check(r_rej.fallback_to_host == 1u &&
                      r_rej.fallback_reason ==
                          static_cast<uint32_t>(smp::InWgpSamplingFallbackReason::SamplingBudgetExceeded),
                  "High-rejection full-vocab sampling stops at 32 attempts with SamplingBudgetExceeded");
        ctx.check(elapsed_ms < 2000,
                  "Worst-case 32-attempt rejection sampling completes within bounded step time");

        bool hoisted_rng_exact = true;
        for (uint64_t seed : {0ull, 42ull, 0x123456789abcdef0ull}) {
            for (uint64_t sidx : {0ull, 1ull, 17ull}) {
                for (uint64_t att = 0ull; att < 4ull; ++att) {
                    const uint64_t base = smp::in_wgp_rng_attempt_base(seed, sidx, att);
                    for (uint64_t tid : {0ull, 1ull, 127ull, 248319ull}) {
                        if (smp::in_wgp_uniform_from_base(base, tid) !=
                            smp::in_wgp_uniform(seed, sidx, att, tid)) {
                            hoisted_rng_exact = false;
                        }
                    }
                }
            }
        }
        ctx.check(hoisted_rng_exact,
                  "Hoisted splitmix64 attempt base matches in_wgp_uniform bit-for-bit");
    }

    {
        ctx.check(smp::in_wgp_gumbel_coupling_eligible(1.0f, 20u, false, false, false, false),
                  "c=1 MCU Gumbel coupling eligible for Thinking K=20");
        ctx.check(!smp::in_wgp_gumbel_coupling_eligible(1.0f, 20u, false, false, false, true),
                  "c=1 MCU Gumbel coupling disabled when policy=0");
        ctx.check(!smp::in_wgp_gumbel_coupling_eligible(0.0f, 20u, false, false, false, false),
                  "c=1 MCU Gumbel coupling disabled for Greedy");
        ctx.check(!smp::in_wgp_gumbel_coupling_eligible(
                      std::numeric_limits<float>::quiet_NaN(), 20u, false, false, false, false),
                  "c=1 MCU Gumbel coupling disabled for NaN temperature");
        for (uint32_t k : {0u, 65u, 128u}) {
            ctx.check(!smp::in_wgp_gumbel_coupling_eligible(1.0f, k, false, false, false, false),
                      "c=1 MCU Gumbel coupling rejects top_k==0 or >64");
        }
        for (uint32_t k : {1u, 32u, 33u, 64u}) {
            ctx.check(smp::in_wgp_gumbel_coupling_eligible(1.0f, k, false, false, false, false),
                      "c=1 MCU Gumbel coupling accepts boundary top_k in [1, 64]");
        }
        ctx.check(!smp::in_wgp_gumbel_coupling_eligible(1.0f, 20u, true, false, false, false),
                  "c=1 MCU Gumbel coupling rejects DFA");
        ctx.check(!smp::in_wgp_gumbel_coupling_eligible(1.0f, 20u, false, true, false, false),
                  "c=1 MCU Gumbel coupling rejects DRY");
        ctx.check(!smp::in_wgp_gumbel_coupling_eligible(1.0f, 20u, false, false, true, false),
                  "c=1 MCU Gumbel coupling rejects check_sampling");

        constexpr uint32_t kV = 512u;
        std::vector<float> logits(kV, -5.0f);
        for (uint32_t i = 0u; i < kV; ++i) {
            logits[i] = std::sin(static_cast<float>(i) * 0.173f) * 3.0f -
                        static_cast<float>(i % 19u) * 0.07f;
        }
        logits[10] = 4.25f;
        logits[11] = 4.25f;
        logits[12] = 4.25f;
        std::vector<int32_t> ring(64u, -1);
        std::vector<uint32_t> bits((kV + 31u) >> 5u, 0u);
        smp::presence_bitset_set(bits.data(), static_cast<uint32_t>(bits.size()), kV, 10);
        smp::presence_bitset_set(bits.data(), static_cast<uint32_t>(bits.size()), kV, 42);
        const std::array<int32_t, 2> spec_toks{11, 77};
        const std::array<int32_t, 4> all_blocks{0, 1, 2, 3};

        bool cpu_parity_ok = true;
        for (uint32_t k : {1u, 20u, 32u, 33u, 64u}) {
            for (float pp : {0.0f, 1.5f}) {
                for (float tp : {1.0f, 0.95f, 0.80f}) {
                    for (float mp : {0.0f, 0.05f}) {
                        smp::InWgpSamplingState vs{};
                        vs.vocab_size = kV;
                        vs.history_ring = ring.data();
                        vs.history_ring_len = static_cast<uint32_t>(ring.size());
                        vs.history_total_steps = 0u;
                        vs.presence_bitset = bits.data();
                        vs.presence_bitset_words = static_cast<uint32_t>(bits.size());
                        vs.presence.presence_penalty = pp;
                        vs.stochastic.temperature = 0.85f;
                        vs.stochastic.top_p = tp;
                        vs.stochastic.min_p = mp;
                        vs.stochastic.top_k = k;
                        vs.stochastic.seed = 98765ull;
                        vs.stochastic.sample_index = 13ull;

                        const auto ref = smp::in_wgp_sample_candidates_cpu(
                            vs, 0u, spec_toks.data(), 2u, logits.data(), nullptr, kV);
                        const int32_t full_tok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                            logits.data(), kV, nullptr, 0u,
                            vs.stochastic.temperature, tp, mp, k,
                            vs.stochastic.seed, vs.stochastic.sample_index,
                            pp, bits.data(), static_cast<uint32_t>(bits.size()),
                            spec_toks.data(), 2u);
                        const int32_t scr_tok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                            logits.data(), kV, all_blocks.data(), static_cast<uint32_t>(all_blocks.size()),
                            vs.stochastic.temperature, tp, mp, k,
                            vs.stochastic.seed, vs.stochastic.sample_index,
                            pp, bits.data(), static_cast<uint32_t>(bits.size()),
                            spec_toks.data(), 2u);
                        if (ref.fallback_to_host != 0u || ref.token_id != full_tok || full_tok != scr_tok) {
                            cpu_parity_ok = false;
                        }
                    }
                }
            }
        }
        ctx.check(cpu_parity_ok,
                  "in_wgp_sample_screened_topk_gumbel_cpu matches in_wgp_sample_candidates_cpu bit-exact");

        bool margin_ok = true;
        for (uint32_t k : {1u, 20u, 32u, 33u, 64u}) {
            for (float pp : {0.0f, 1.5f}) {
                float m_full = -1.0f;
                float m_scr = -1.0f;
                const int32_t t_full = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    logits.data(), kV, nullptr, 0u,
                    0.85f, 0.95f, 0.02f, k, 98765ull, 13ull,
                    pp, bits.data(), static_cast<uint32_t>(bits.size()),
                    spec_toks.data(), 2u, &m_full);
                const int32_t t_scr = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    logits.data(), kV, all_blocks.data(), static_cast<uint32_t>(all_blocks.size()),
                    0.85f, 0.95f, 0.02f, k, 98765ull, 13ull,
                    pp, bits.data(), static_cast<uint32_t>(bits.size()),
                    spec_toks.data(), 2u, &m_scr);
                if (t_full < 0 || t_full != t_scr) margin_ok = false;
                if (k == 1u) {
                    if (!(std::isinf(m_full) && m_full > 0.0f && std::isinf(m_scr) && m_scr > 0.0f)) {
                        margin_ok = false;
                    }
                } else {
                    if (!(m_full >= 0.0f && m_scr >= 0.0f)) margin_ok = false;
                    if (std::isinf(m_full) != std::isinf(m_scr)) margin_ok = false;
                    if (!std::isinf(m_full) && std::fabs(m_full - m_scr) > 1e-6f) margin_ok = false;
                }
            }
        }
        std::vector<float> sharp_logits(kV, -10.0f);
        sharp_logits[7] = 20.0f;
        sharp_logits[8] = 19.0f;
        float sharp_m = -1.0f;
        const int32_t sharp_t = smp::in_wgp_sample_screened_topk_gumbel_cpu(
            sharp_logits.data(), kV, all_blocks.data(), static_cast<uint32_t>(all_blocks.size()),
            0.6f, 0.5f, 0.0f, 20u, 111ull, 5ull,
            0.0f, nullptr, 0u, nullptr, 0u, &sharp_m);
        if (sharp_t != 7 || !(std::isfinite(sharp_m) && std::fabs(sharp_m - 1.0f) <= 1e-6f)) {
            margin_ok = false;
        }
        ctx.check(margin_ok,
                  "in_wgp_sample_screened_topk_gumbel_cpu returns consistent top-2 logit margin");

        std::vector<float> bad_nan = logits;
        bad_nan[200] = std::numeric_limits<float>::quiet_NaN();
        float bad_m = 1.0f;
        ctx.check(smp::in_wgp_sample_screened_topk_gumbel_cpu(
                      bad_nan.data(), kV, nullptr, 0u, 1.0f, 0.95f, 0.0f, 20u,
                      7ull, 0ull, 0.0f, nullptr, 0u, nullptr, 0u, &bad_m) == -1 &&
                      std::isinf(bad_m) && bad_m > 0.0f,
                  "NaN logit fails closed to -1 with infinite margin");
        std::vector<float> bad_inf = logits;
        bad_inf[12] = std::numeric_limits<float>::infinity();
        ctx.check(smp::in_wgp_sample_screened_topk_gumbel_cpu(
                      bad_inf.data(), kV, nullptr, 0u, 1.0f, 0.95f, 0.0f, 20u,
                      7ull, 0ull, 0.0f, nullptr, 0u, nullptr, 0u) == -1,
                  "+Inf logit fails closed to -1");

        std::vector<uint32_t> sim_bits((kV + 31u) >> 5u, 0u);
        uint64_t sidx = 100ull;
        constexpr uint32_t kDrafts = 2u;
        constexpr uint32_t kStride = kDrafts + 1u;
        bool rollback_ok = true;
        uint64_t prev_sidx = 0ull;
        for (uint32_t round = 0u; round < 32u; ++round) {
            std::array<int32_t, kDrafts> drafted{};
            for (uint32_t k = 0u; k < kDrafts; ++k) {
                drafted[k] = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    logits.data(), kV, nullptr, 0u, 0.7f, 0.80f, 0.0f, 20u,
                    4242ull, sidx + k, 1.5f, sim_bits.data(),
                    static_cast<uint32_t>(sim_bits.size()), drafted.data(), k);
            }
            std::vector<uint32_t> seq_bits = sim_bits;
            for (uint32_t k = 0u; k <= kDrafts; ++k) {
                std::vector<float> vlogits = logits;
                if (round % 3u == 0u && k == 1u) {
                    vlogits[(static_cast<uint32_t>(drafted[0]) + 7u) % kV] += 6.0f;
                }
                const int32_t vtok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    vlogits.data(), kV, nullptr, 0u, 0.7f, 0.80f, 0.0f, 20u,
                    4242ull, sidx + k, 1.5f, sim_bits.data(),
                    static_cast<uint32_t>(sim_bits.size()), drafted.data(), k);
                const int32_t seq_tok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    vlogits.data(), kV, nullptr, 0u, 0.7f, 0.80f, 0.0f, 20u,
                    4242ull, sidx + k, 1.5f, seq_bits.data(),
                    static_cast<uint32_t>(seq_bits.size()), nullptr, 0u);
                if (vtok < 0 || vtok != seq_tok) rollback_ok = false;
                smp::presence_bitset_set(
                    seq_bits.data(), static_cast<uint32_t>(seq_bits.size()), kV, vtok);
                if (k < kDrafts && vtok != drafted[k]) break;
            }
            sim_bits = seq_bits;
            if (round > 0u && sidx != prev_sidx + kStride) rollback_ok = false;
            prev_sidx = sidx;
            sidx += kStride;
        }
        ctx.check(rollback_ok,
                  "Multi-round seed/sample_index progression and rollback presence state remain exact");

        auto check_unbiased_mc = [&](float temp, float top_p, float pres_pen, const char* label) {
            constexpr uint32_t kMcVocab = 128u;
            std::vector<float> target_l(kMcVocab, -8.0f);
            std::vector<float> draft_l(kMcVocab, -8.0f);
            for (uint32_t i = 0u; i < 32u; ++i) {
                target_l[i] = 2.6f - static_cast<float>(i) * 0.14f;
                draft_l[i] = target_l[i] + ((i % 2u == 0u) ? 0.12f : -0.10f);
            }
            std::array<uint32_t, 4> mc_bits{};
            if (pres_pen != 0.0f) {
                smp::presence_bitset_set(mc_bits.data(), 4u, kMcVocab, 0);
                smp::presence_bitset_set(mc_bits.data(), 4u, kMcVocab, 2);
            }
            std::vector<std::pair<float, int32_t>> scored;
            scored.reserve(kMcVocab);
            for (uint32_t i = 0u; i < kMcVocab; ++i) {
                float sc = target_l[i];
                if (pres_pen != 0.0f && ((mc_bits[i >> 5u] >> (i & 31u)) & 1u) != 0u) {
                    sc -= pres_pen;
                }
                scored.emplace_back(sc, static_cast<int32_t>(i));
            }
            std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
                return a.first > b.first || (a.first == b.first && a.second < b.second);
            });
            const float lmax = scored[0].first;
            double z_k = 0.0;
            for (uint32_t i = 0u; i < 20u; ++i) {
                z_k += std::exp(static_cast<double>((scored[i].first - lmax) / temp));
            }
            std::vector<double> exact_p(kMcVocab, 0.0);
            double active_z = 0.0;
            double pref = 0.0;
            for (uint32_t i = 0u; i < 20u; ++i) {
                const double w = std::exp(static_cast<double>((scored[i].first - lmax) / temp));
                if (top_p >= 1.0f || pref < static_cast<double>(top_p) * z_k) {
                    exact_p[static_cast<std::size_t>(scored[i].second)] = w;
                    active_z += w;
                }
                pref += w;
            }
            for (double& p : exact_p) p /= active_z;

            int32_t greedy_d = 0;
            float greedy_v = -INFINITY;
            for (uint32_t i = 0u; i < kMcVocab; ++i) {
                float sc = draft_l[i];
                if (pres_pen != 0.0f && ((mc_bits[i >> 5u] >> (i & 31u)) & 1u) != 0u) sc -= pres_pen;
                if (sc > greedy_v) {
                    greedy_v = sc;
                    greedy_d = static_cast<int32_t>(i);
                }
            }

            constexpr uint64_t kTrials = 20000ull;
            std::vector<uint64_t> counts(kMcVocab, 0u);
            uint64_t acc_coupled = 0u;
            uint64_t acc_greedy = 0u;
            for (uint64_t t = 0u; t < kTrials; ++t) {
                const int32_t dtok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    draft_l.data(), kMcVocab, nullptr, 0u, temp, top_p, 0.0f, 20u,
                    20261217ull, t, pres_pen, mc_bits.data(), 4u, nullptr, 0u);
                const int32_t ttok = smp::in_wgp_sample_screened_topk_gumbel_cpu(
                    target_l.data(), kMcVocab, nullptr, 0u, temp, top_p, 0.0f, 20u,
                    20261217ull, t, pres_pen, mc_bits.data(), 4u, nullptr, 0u);
                const int32_t emitted = (dtok == ttok) ? dtok : ttok;
                if (dtok == ttok) ++acc_coupled;
                if (greedy_d == ttok) ++acc_greedy;
                if (emitted >= 0 && static_cast<uint32_t>(emitted) < kMcVocab) {
                    counts[static_cast<std::size_t>(emitted)] += 1u;
                }
            }
            double tv = 0.0;
            double chi2 = 0.0;
            uint32_t bins = 0u;
            for (uint32_t i = 0u; i < kMcVocab; ++i) {
                const double emp = static_cast<double>(counts[i]) / static_cast<double>(kTrials);
                tv += std::abs(emp - exact_p[i]);
                const double exp_c = exact_p[i] * static_cast<double>(kTrials);
                if (exp_c >= 5.0) {
                    const double diff = static_cast<double>(counts[i]) - exp_c;
                    chi2 += (diff * diff) / exp_c;
                    ++bins;
                }
            }
            tv *= 0.5;
            const double df = static_cast<double>(bins > 1u ? bins - 1u : 1u);
            const double z999 = 3.2905267314919255;
            const double term = 1.0 - 2.0 / (9.0 * df) + z999 * std::sqrt(2.0 / (9.0 * df));
            const double chi2_lim = df * term * term * term;
            const double r_coupled = static_cast<double>(acc_coupled) / static_cast<double>(kTrials);
            const double r_greedy = static_cast<double>(acc_greedy) / static_cast<double>(kTrials);
            ctx.check(tv < 0.015 && chi2 < chi2_lim, label);
            ctx.check(r_coupled > r_greedy + 0.10, "Coupled draft acceptance beats greedy draft");
        };
        check_unbiased_mc(1.0f, 0.95f, 0.0f,
                          "Monte Carlo unbiasedness holds for Thinking (T=1.0, top_p=0.95, K=20)");
        check_unbiased_mc(0.7f, 0.80f, 1.5f,
                          "Monte Carlo unbiasedness holds for Non-thinking (T=0.7, top_p=0.80, K=20, pres=1.5)");
    }

    {
        namespace mcu = shelf::runtime::gpu_mcu;
        ctx.check(mcu::kMcuMultiWgpMaxRows >= 5u && mcu::kMcuMultiWgpMaxRows == 16u,
                  "Multi-WGP sampling supports K=4 (5 rows) through m16 (16 rows)");
        mcu::McuMultiWgpSamplingArgs mw{};
        ctx.check(mw.max_rows == mcu::kMcuMultiWgpMaxRows,
                  "McuMultiWgpSamplingArgs default max_rows matches kMcuMultiWgpMaxRows");
        constexpr uint32_t kV4 = 512u;
        std::vector<float> logits(kV4, -5.0f);
        logits[10] = 6.0f;
        logits[20] = 5.5f;
        logits[30] = 5.2f;
        logits[40] = 5.1f;
        logits[50] = 4.9f;
        const std::array<uint32_t, 16> bits{};
        const std::array<int32_t, 4> spec4{10, 20, 30, 40};
        const int32_t tok_s3 = smp::in_wgp_sample_screened_topk_gumbel_cpu(
            logits.data(), kV4, nullptr, 0u, 0.01f, 1.0f, 0.0f, 20u,
            1234ull, 3ull, 2.0f, bits.data(), 16u, spec4.data(), 3u);
        const int32_t tok_s4 = smp::in_wgp_sample_screened_topk_gumbel_cpu(
            logits.data(), kV4, nullptr, 0u, 0.01f, 1.0f, 0.0f, 20u,
            1234ull, 4ull, 2.0f, bits.data(), 16u, spec4.data(), 4u);
        ctx.check(tok_s3 == 40 && tok_s4 == 50,
                  "K=4 draft/verify presence penalty accounts for 3rd and 4th speculative tokens");
        mcu::McuMtpDraftStepArgs ds{};
        using Step = mcu::McuMtpDraftStepArgs;
        static_assert(alignof(Step) == 16u && sizeof(Step) == 496u);
        static_assert(offsetof(Step, verify_var_m16) == 460u &&
                      offsetof(Step, ngram_max_drafts) == 464u &&
                      offsetof(Step, verify_var_m5) == 468u &&
                      offsetof(Step, tree_m13) == 472u &&
                      offsetof(Step, multi_wgp_sampling) == 480u);
        ctx.check(ds.verify_pc == 0xFFFFFFFFu && ds.verify_var_small == 0u &&
                      ds.verify_var_m5 == 22u && ds.verify_var_m16 == 19u,
                  "McuMtpDraftStepArgs verify M<=4, M==5, and M>=6 variant defaults are intact");
    }

    return ctx.finish("test_gpu_mcu_in_wgp_sampling_cpu");
}
