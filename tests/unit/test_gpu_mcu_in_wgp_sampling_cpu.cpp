#include "support/test_harness.h"

#include <shelf/runtime/gpu_mcu/sampling/in_wgp_sampling_engine.h>

#include <cfloat>
#include <cmath>
#include <cstdint>
#include <fstream>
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

    return ctx.finish("test_gpu_mcu_in_wgp_sampling_cpu");
}
