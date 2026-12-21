#include "apps/compute/compute_cli.h"
#include "support/temp_dir.h"

#include <shelf/runtime/runtime_request.h>
#include <shelf/runtime/spec/spec_decode.h>
#include <shelf/runtime/token_budget_scheduler.h>

#include <bit>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

using shelf::runtime::CommitAction;
using shelf::scheduling::PostThinkingSampling;
using shelf::scheduling::PostThinkingSamplingState;
using shelf::runtime::RequestState;
using shelf::runtime::RuntimeRequest;
using shelf::scheduling::SamplingConfig;
using shelf::runtime::SpecVerifyResult;
using shelf::runtime::active_sampling;
using shelf::runtime::commit_sampled_token;
using shelf::runtime::publish_emitted_tokens;
using shelf::runtime::schedule_requests;
using shelf::runtime::spec_bound_result;
using shelf::runtime::spec_greedy_accept;
using shelf::runtime::spec_truncate_after_token;
using shelf::scheduling::validate_post_thinking_sampling;
using shelf::scheduling::StopTokens;

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

bool sampling_bit_equal(const SamplingConfig& a, const SamplingConfig& b) {
    return std::bit_cast<uint32_t>(a.temperature) == std::bit_cast<uint32_t>(b.temperature) &&
           std::bit_cast<uint32_t>(a.top_p) == std::bit_cast<uint32_t>(b.top_p) &&
           std::bit_cast<uint32_t>(a.min_p) == std::bit_cast<uint32_t>(b.min_p) &&
           std::bit_cast<uint32_t>(a.presence_penalty) == std::bit_cast<uint32_t>(b.presence_penalty) &&
           a.top_k == b.top_k && a.seed == b.seed && a.langmix_guard_flags == b.langmix_guard_flags;
}

void test_validation() {
    PostThinkingSampling off;
    check(validate_post_thinking_sampling(off).ok(), "disabled post_thinking is valid");

    PostThinkingSampling valid;
    valid.enabled = true;
    valid.open_token = 100;
    valid.close_token = 101;
    valid.sampling.temperature = 0.6f;
    valid.sampling.top_p = 0.95f;
    valid.sampling.min_p = 0.05f;
    valid.sampling.top_k = 20u;
    check(validate_post_thinking_sampling(valid).ok(), "valid post_thinking accepted");

    {
        PostThinkingSampling bad = valid;
        bad.close_token = -1;
        check(!validate_post_thinking_sampling(bad).ok(), "missing close_token rejected");
    }
    {
        PostThinkingSampling bad = valid;
        bad.open_token = -2;
        check(!validate_post_thinking_sampling(bad).ok(), "open_token < -1 rejected");
    }
    {
        PostThinkingSampling bad = valid;
        bad.open_token = bad.close_token;
        check(!validate_post_thinking_sampling(bad).ok(), "open_token == close_token rejected");
    }
    {
        PostThinkingSampling bad = valid;
        bad.sampling.temperature = -0.1f;
        check(!validate_post_thinking_sampling(bad).ok(), "negative post temperature rejected");
    }
    {
        PostThinkingSampling bad = valid;
        bad.sampling.temperature = std::numeric_limits<float>::quiet_NaN();
        check(!validate_post_thinking_sampling(bad).ok(), "NaN post temperature rejected");
    }
    {
        PostThinkingSampling bad = valid;
        bad.sampling.top_p = 0.0f;
        check(!validate_post_thinking_sampling(bad).ok(), "zero post top_p rejected");
    }
    {
        PostThinkingSampling bad = valid;
        bad.sampling.top_p = 1.1f;
        check(!validate_post_thinking_sampling(bad).ok(), "top_p > 1 rejected");
    }
    {
        PostThinkingSampling bad = valid;
        bad.sampling.min_p = -0.01f;
        check(!validate_post_thinking_sampling(bad).ok(), "negative post min_p rejected");
    }
    {
        PostThinkingSampling bad = valid;
        bad.sampling.min_p = 1.05f;
        check(!validate_post_thinking_sampling(bad).ok(), "min_p > 1 rejected");
    }
}

void test_default_off_bit_identical() {
    RuntimeRequest req;
    req.max_new_tokens = 16;
    req.input_tokens = {1, 100, 2};
    req.sampling.temperature = 1.0f;
    req.sampling.top_p = 0.95f;
    req.sampling.min_p = 0.02f;
    req.sampling.top_k = 20u;
    req.sampling.seed = 12345u;
    req.sampling.langmix_guard_flags = 1u;
    req.post_thinking.reset_for_prompt(PostThinkingSampling{}, req.input_tokens.data(),
                                       req.input_tokens.size());

    check(req.post_thinking.stop_after_token() == -1, "off stop_after_token is -1");
    check(sampling_bit_equal(active_sampling(req), req.sampling), "off before gen bit identical");
    (void)commit_sampled_token(req, 101, StopTokens{});
    check(sampling_bit_equal(active_sampling(req), req.sampling), "off after close token bit identical");
}

void test_prompt_boundaries_and_transitions() {
    constexpr int32_t kOpen = 248068;
    constexpr int32_t kClose = 248069;

    SamplingConfig base;
    base.temperature = 1.0f;
    base.top_p = 0.95f;
    base.min_p = 0.0f;
    base.top_k = 20u;
    base.seed = 777u;
    base.langmix_guard_flags = 1u;

    PostThinkingSampling cfg;
    cfg.enabled = true;
    cfg.open_token = kOpen;
    cfg.close_token = kClose;
    cfg.sampling = base;
    cfg.sampling.temperature = 0.6f;
    cfg.sampling.top_p = 0.85f;
    cfg.sampling.min_p = 0.05f;
    cfg.sampling.top_k = 10u;
    cfg.sampling.seed = 0u;
    cfg.sampling.langmix_guard_flags = 0u;

    {
        const std::vector<int32_t> prompt = {1, 2, kOpen, 3};
        PostThinkingSamplingState st;
        st.reset_for_prompt(cfg, prompt.data(), prompt.size());
        check(!st.active, "prompt ending in <think> starts in thinking phase");
        check(st.stop_after_token() == kClose, "thinking phase sets stop_after_token");
        check(sampling_bit_equal(st.resolve(base), base), "thinking phase resolves base");

        st.ingest_token(42);
        check(!st.active, "regular token stays in thinking phase");
        st.ingest_token(kClose);
        check(st.active, "</think> activates post_thinking");
        check(st.stop_after_token() == kOpen, "post_thinking stops on the next open token");

        const SamplingConfig resolved = st.resolve(base);
        check(resolved.temperature == 0.6f && resolved.top_p == 0.85f &&
                  resolved.min_p == 0.05f && resolved.top_k == 10u,
              "post_thinking applies overridden sampling fields");
        check(resolved.seed == base.seed &&
                  resolved.langmix_guard_flags == base.langmix_guard_flags,
              "post_thinking preserves base seed and langmix_guard_flags");

        st.ingest_token(kOpen);
        check(!st.active, "multi-turn <think> re-enters thinking phase");
        check(st.stop_after_token() == kClose, "re-entered thinking sets stop_after_token");
        check(sampling_bit_equal(st.resolve(base), base), "re-entered thinking uses base");

        st.ingest_token(kClose);
        check(st.active, "second </think> re-activates post_thinking");
    }

    {
        const std::vector<int32_t> prompt = {1, 2, 3};
        PostThinkingSamplingState st;
        st.reset_for_prompt(cfg, prompt.data(), prompt.size());
        check(!st.active, "prompt without <think> or </think> starts in base phase");
        st.ingest_token(10);
        st.ingest_token(11);
        check(!st.active, "direct answer without </think> never activates post_thinking");
        check(sampling_bit_equal(st.resolve(base), base), "direct answer keeps base sampling");
        st.ingest_token(kClose);
        check(st.active, "emitting </think> later activates post_thinking");
    }

    {
        const std::vector<int32_t> prompt = {1, kOpen, 5, kClose, 6};
        PostThinkingSamplingState st;
        st.reset_for_prompt(cfg, prompt.data(), prompt.size());
        check(st.active, "prompt already closed starts in post_thinking");
        check(st.stop_after_token() == kOpen, "already closed prompt stops on the next open token");
    }

    {
        const std::vector<int32_t> prompt = {1, kOpen, 5, kClose, 6, kOpen, 7};
        PostThinkingSamplingState st;
        st.reset_for_prompt(cfg, prompt.data(), prompt.size());
        check(!st.active, "multi-turn prompt ending with open <think> starts in thinking phase");
    }

    {
        RuntimeRequest req;
        req.max_new_tokens = 16;
        req.input_tokens = {1, kOpen};
        req.sampling = base;
        req.thinking.tokens = 2;
        req.thinking.close_token = kClose;
        req.post_thinking.reset_for_prompt(cfg, req.input_tokens.data(), req.input_tokens.size());

        (void)commit_sampled_token(req, 10, StopTokens{});
        (void)commit_sampled_token(req, 11, StopTokens{});
        check(!req.post_thinking.active, "below thinking budget stays in thinking");
        (void)commit_sampled_token(req, 12, StopTokens{});
        check(req.generated.back() == kClose, "thinking budget injects close token");
        check(req.post_thinking.active, "forced thinking budget close activates post_thinking");
        check(active_sampling(req).temperature == 0.6f, "post_thinking active after forced close");
    }
}

void test_speculative_truncation_and_rollback() {
    constexpr int32_t kOpen = 200;
    constexpr int32_t kClose = 201;

    SamplingConfig base;
    base.temperature = 1.0f;
    base.top_p = 0.95f;
    base.top_k = 20u;

    PostThinkingSampling cfg;
    cfg.enabled = true;
    cfg.open_token = kOpen;
    cfg.close_token = kClose;
    cfg.sampling = base;
    cfg.sampling.temperature = 0.6f;

    {
        RuntimeRequest req;
        req.max_new_tokens = 32;
        req.input_tokens = {1, kOpen};
        req.sampling = base;
        req.post_thinking.reset_for_prompt(cfg, req.input_tokens.data(), req.input_tokens.size());

        const int32_t drafts[] = {10, kClose, 20, 30};
        const int32_t sampled[] = {10, kClose, 20, 30, 40};
        SpecVerifyResult verify;
        check(spec_greedy_accept(drafts, 4u, sampled, true, verify).ok(), "greedy accept ok");
        check(spec_truncate_after_token(verify, req.post_thinking.stop_after_token()),
              "truncate hits </think> inside multi-token accept");
        check(!spec_bound_result(verify, 32u, StopTokens{}), "not EOS");
        check(verify.emitted_tokens == std::vector<int32_t>({10, kClose}),
              "trailing tokens after </think> rolled back from emitted");
        check(verify.num_accepted_drafts == 1u && verify.num_committed_target_tokens == 2u,
              "accepted drafts and committed rows rolled back to </think>");
        check(verify.correction_valid && verify.correction_token == kClose &&
                  !verify.bonus_token_valid,
              "pending token set to </think>");

        publish_emitted_tokens(req, verify.emitted_tokens.data(), verify.num_emitted_tokens);
        check(req.post_thinking.active, "next step switches to post_thinking after truncated round");
        check(active_sampling(req).temperature == 0.6f, "post_thinking temperature active");
        check(req.post_thinking.stop_after_token() == kOpen, "stop_after_token follows the active phase");
    }

    {
        RuntimeRequest req;
        req.max_new_tokens = 32;
        req.input_tokens = {1, kOpen};
        req.sampling = base;
        req.post_thinking.reset_for_prompt(cfg, req.input_tokens.data(), req.input_tokens.size());

        const int32_t drafts[] = {10, kClose, 20};
        const int32_t sampled[] = {99, kClose, 20, 30};
        SpecVerifyResult verify;
        check(spec_greedy_accept(drafts, 3u, sampled, true, verify).ok(), "reject accept ok");
        check(!spec_truncate_after_token(verify, req.post_thinking.stop_after_token()),
              "rejected </think> draft does not trigger truncation");
        check(verify.emitted_tokens == std::vector<int32_t>({99}), "only correction emitted");

        publish_emitted_tokens(req, verify.emitted_tokens.data(), verify.num_emitted_tokens);
        check(!req.post_thinking.active, "rejected </think> draft never causes false transition");
        check(active_sampling(req).temperature == 1.0f, "stays on base temperature after rollback");
    }

    {
        RuntimeRequest req;
        req.max_new_tokens = 32;
        req.input_tokens = {1, kOpen};
        req.sampling = base;
        req.post_thinking.reset_for_prompt(cfg, req.input_tokens.data(), req.input_tokens.size());

        const int32_t drafts[] = {10, 11};
        const int32_t sampled[] = {10, 11, kClose};
        SpecVerifyResult verify;
        check(spec_greedy_accept(drafts, 2u, sampled, true, verify).ok(), "bonus accept ok");
        check(spec_truncate_after_token(verify, req.post_thinking.stop_after_token()),
              "truncate recognizes </think> at bonus token");
        check(verify.emitted_tokens == std::vector<int32_t>({10, 11, kClose}),
              "all accepted tokens plus bonus </think> preserved");
        check(verify.bonus_token_valid && !verify.correction_valid && verify.bonus_token == kClose,
              "a boundary at the bonus preserves the full acceptance decision");
        check(verify.num_accepted_drafts == 2u && verify.num_committed_target_tokens == 3u,
              "bonus truncation keeps full accept count");

        publish_emitted_tokens(req, verify.emitted_tokens.data(), verify.num_emitted_tokens);
        check(req.post_thinking.active, "bonus </think> switches to post_thinking for next step");
    }
}

void test_repeated_phase_boundaries() {
    constexpr int32_t open = 101, close = 102;
    PostThinkingSampling config;
    config.enabled = true;
    config.open_token = open;
    config.close_token = close;
    PostThinkingSamplingState state;
    state.reset_for_prompt(config, nullptr, 0);
    for (int32_t token : {close, open, close}) {
        const int32_t boundary = state.stop_after_token();
        const int32_t drafts[] = {token, token, 9};
        const int32_t target[] = {token, token, 9, 10};
        SpecVerifyResult result;
        check(spec_greedy_accept(drafts, 3, target, true, result).ok(), "accept test drafts");
        check(spec_truncate_after_token(result, boundary), "first boundary truncates the round");
        check(result.emitted_tokens == std::vector<int32_t>{token} &&
              result.num_accepted_drafts == 0 && result.num_committed_target_tokens == 1,
              "commit only the anchor and keep the boundary pending");
        check(!shelf::runtime::spec_accept_serial_draft(token, token, boundary) &&
              shelf::runtime::spec_accept_serial_draft(token, token, -1),
              "serial verification stops only the slot with a phase transition");
        state.ingest_token(token);
    }
}

void test_batch_independence() {
    constexpr int32_t kOpen = 300;
    constexpr int32_t kClose = 301;

    RuntimeRequest r0, r1, r2;
    for (RuntimeRequest* r : {&r0, &r1, &r2}) {
        r->state = RequestState::Active;
        r->sequence.max_seq_len = 64;
        r->max_new_tokens = 16;
    }

    r0.input_tokens = {1, kOpen};
    r0.sequence.position = 2;
    r0.pending_decode_token = 10;
    r0.sampling.temperature = 1.0f;
    r0.sampling.top_p = 0.95f;
    r0.sampling.top_k = 20u;
    r0.sampling.seed = 11u;
    PostThinkingSampling pt0;
    pt0.enabled = true;
    pt0.open_token = kOpen;
    pt0.close_token = kClose;
    pt0.sampling = r0.sampling;
    pt0.sampling.temperature = 0.6f;
    r0.post_thinking.reset_for_prompt(pt0, r0.input_tokens.data(), r0.input_tokens.size());

    r1.input_tokens = {1, kOpen, 5, kClose};
    r1.sequence.position = 4;
    r1.pending_decode_token = 20;
    r1.sampling.temperature = 0.9f;
    r1.sampling.top_p = 0.95f;
    r1.sampling.top_k = 20u;
    r1.sampling.seed = 22u;
    PostThinkingSampling pt1;
    pt1.enabled = true;
    pt1.open_token = kOpen;
    pt1.close_token = kClose;
    pt1.sampling = r1.sampling;
    pt1.sampling.temperature = 0.5f;
    pt1.sampling.top_p = 0.8f;
    r1.post_thinking.reset_for_prompt(pt1, r1.input_tokens.data(), r1.input_tokens.size());

    r2.input_tokens = {1, kOpen, 5, kClose};
    r2.sequence.position = 4;
    r2.pending_decode_token = 30;
    r2.sampling.temperature = 0.8f;
    r2.sampling.top_p = 0.9f;
    r2.sampling.top_k = 40u;
    r2.sampling.seed = 33u;
    r2.post_thinking.reset_for_prompt(PostThinkingSampling{}, r2.input_tokens.data(),
                                      r2.input_tokens.size());

    std::vector<const RuntimeRequest*> active{&r0, &r1, &r2};
    auto plan1 = schedule_requests(active, 32, 0, 16, nullptr);
    check(plan1.ok() && plan1.value().scheduled_requests.size() == 3u, "batch plan1 ok");
    if (plan1.ok() && plan1.value().scheduled_requests.size() == 3u) {
        const auto& s = plan1.value().scheduled_requests;
        check(s[0].sampling.temperature == 1.0f && s[0].sampling.seed == 11u,
              "batch r0 in thinking uses base temp");
        check(s[1].sampling.temperature == 0.5f && s[1].sampling.top_p == 0.8f &&
                  s[1].sampling.seed == 22u,
              "batch r1 already post_thinking uses override");
        check(s[2].sampling.temperature == 0.8f && s[2].sampling.top_k == 40u &&
                  s[2].sampling.seed == 33u,
              "batch r2 disabled unaffected");
    }

    (void)commit_sampled_token(r0, kClose, StopTokens{});
    auto plan2 = schedule_requests(active, 32, 0, 16, nullptr);
    check(plan2.ok() && plan2.value().scheduled_requests.size() == 3u, "batch plan2 ok");
    if (plan2.ok() && plan2.value().scheduled_requests.size() == 3u) {
        const auto& s = plan2.value().scheduled_requests;
        check(s[0].sampling.temperature == 0.6f && s[0].sampling.seed == 11u,
              "batch r0 transitions independently after </think>");
        check(s[1].sampling.temperature == 0.5f && s[1].sampling.top_p == 0.8f,
              "batch r1 unchanged");
        check(s[2].sampling.temperature == 0.8f && s[2].sampling.top_k == 40u,
              "batch r2 still unchanged");
    }
}

void test_compute_cli_parsing_and_resolution() {
    shelf_test::ScopedTempDir tmp("shelf_test_post_thinking_");
    check(tmp.ok(), "create tokenizer directory");
    if (!tmp.ok()) return;
    const bool wrote = shelf_test::write_text_file(tmp.child("tokenizer.json"),
        R"({"model":{"vocab":{"<think>":248068}},"added_tokens":[{"id":248069,"content":"</think>"}]})");
    check(wrote, "write tokenizer fixture");
    if (!wrote) return;
    const std::string model_dir = tmp.string();

    auto run_parse = [&](std::vector<std::string> args, shelf::app::ComputeOptions& opt) -> int {
        std::vector<char*> argv;
        argv.reserve(args.size());
        for (auto& s : args) argv.push_back(s.data());
        int rc = shelf::app::parse_compute_options(static_cast<int>(argv.size()), argv.data(), opt);
        if (rc != shelf::app::kComputeParseOk) return rc;
        return shelf::app::validate_compute_options(opt);
    };

    for (const char* temp : {"0", "1e-45", "3.4028234663852886e38"}) {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir, "--temperature", temp,
                            "--top-p", "1", "--min-p", "0", "--presence-penalty", "-0.5"}, opt);
        check(rc == shelf::app::kComputeParseOk && opt.sampling.top_p == 1.0f &&
                  opt.sampling.min_p == 0.0f && opt.sampling.presence_penalty == -0.5f &&
                  (opt.sampling.temperature == 0.0f) == (temp[0] == '0'),
              "CLI accepts representable sampling boundaries");
    }
    {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir, "--temperature", "1.0",
                            "--top-p", "0.95", "--top-k", "20", "--seed", "7",
                            "--post-thinking-temperature", "0.6"},
                           opt);
        check(rc == shelf::app::kComputeParseOk, "CLI valid post-thinking accepted");
        PostThinkingSampling resolved;
        std::string err;
        check(shelf::app::resolve_post_thinking_options(opt, 248320u, resolved, err),
              "CLI auto-resolves <think> and </think> from tokenizer.json: " + err);
        check(resolved.enabled && resolved.open_token == 248068 &&
                  resolved.close_token == 248069 && resolved.sampling.temperature == 0.6f &&
                  resolved.sampling.top_p == 0.95f && resolved.sampling.top_k == 20u &&
                  resolved.sampling.seed == 7u,
              "CLI resolved values inherit omitted base fields");
    }

    {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir, "--temperature", "1.0",
                            "--post-thinking-temperature", "-0.1"},
                           opt);
        check(rc == shelf::app::kComputeParseError, "CLI rejects negative post temperature");
    }
    {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir, "--temperature", "1.0",
                            "--post-thinking-top-p", "0.0"},
                           opt);
        check(rc == shelf::app::kComputeParseError, "CLI rejects zero post top_p");
    }
    {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir, "--temperature", "1.0",
                            "--post-thinking-top-k", "-1"},
                           opt);
        check(rc == shelf::app::kComputeParseError, "CLI rejects negative post top_k");
    }
    {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir, "--serve-stdio",
                            "--post-thinking-temperature", "0.6"},
                           opt);
        check(rc == shelf::app::kComputeParseError, "CLI rejects post-thinking with --serve-stdio");
    }
    {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir,
                            "--post-thinking-close-token", "248069"},
                           opt);
        check(rc == shelf::app::kComputeParseError,
              "CLI rejects close-token without sampling override");
    }
    {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir, "--temperature", "1.0",
                            "--post-thinking-temperature", "0.6",
                            "--post-thinking-close-token", "999999"},
                           opt);
        check(rc == shelf::app::kComputeParseOk, "CLI defers vocab range check to resolve");
        PostThinkingSampling resolved;
        std::string err;
        check(!shelf::app::resolve_post_thinking_options(opt, 248320u, resolved, err),
              "resolve rejects out-of-vocab close_token");
    }

    for (const auto& [flag, value] : std::vector<std::pair<std::string, std::string>>{
             {"--temperature", "1e-50"}, {"--temperature", "-1e-70"},
             {"--temperature", "3.4028235e38"}, {"--top-p", "1.00000001"},
             {"--min-p", "1.00000001"}, {"--min-p", "-1e-70"}, {"--min-p", "1e-50"},
             {"--post-thinking-temperature", "inf"}, {"--post-thinking-top-p", "nan"},
             {"--post-thinking-min-p", "1.00000001"}, {"--post-thinking-top-k", " -0"},
             {"--post-thinking-temperature", "-1e-70"},
             {"--presence-penalty", "2.1"}, {"--presence-penalty", "-2.1"},
             {"--presence-penalty", "nan"}, {"--presence-penalty", "inf"},
             {"--post-thinking-presence-penalty", "2.00000001"},
             {"--post-thinking-presence-penalty", "-2.00000001"},
             {"--post-thinking-presence-penalty", "NaN"}}) {
        shelf::app::ComputeOptions opt;
        check(run_parse({"shelf-compute", "--model-dir", model_dir, flag, value}, opt) ==
              shelf::app::kComputeParseError, "CLI rejects " + flag + " " + value);
    }
    {
        shelf::app::ComputeOptions opt;
        int rc = run_parse({"shelf-compute", "--model-dir", model_dir, "--presence-penalty", "1.25",
                            "--post-thinking-presence-penalty", "-0.5"},
                           opt);
        check(rc == shelf::app::kComputeParseOk, "CLI valid presence-penalty accepted");
        PostThinkingSampling resolved;
        std::string err;
        check(shelf::app::resolve_post_thinking_options(opt, 248320u, resolved, err) &&
                  opt.sampling.presence_penalty == 1.25f &&
                  resolved.sampling.presence_penalty == -0.5f,
              "CLI resolves base and post-thinking presence_penalty");
    }
}

}

int main() {
    test_validation();
    test_default_off_bit_identical();
    test_prompt_boundaries_and_transitions();
    test_speculative_truncation_and_rollback();
    test_repeated_phase_boundaries();
    test_batch_independence();
    test_compute_cli_parsing_and_resolution();
    if (g_fail == 0) {
        std::printf("test_post_thinking_sampling: ok\n");
        return 0;
    }
    std::printf("test_post_thinking_sampling: failed=%d\n", g_fail);
    return 1;
}
