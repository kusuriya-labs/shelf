#include <shelf/runtime/runtime_request.h>

#include <cstdio>
#include <string>
#include <vector>

using shelf::runtime::active_sampling;
using shelf::runtime::commit_sampled_token;
using shelf::runtime::CommitAction;
using shelf::runtime::enforce_thinking_budget;
using shelf::runtime::FinishReason;
using shelf::runtime::kMaxReasoningSoftCloseTokens;
using shelf::runtime::RuntimeRequest;
using shelf::runtime::ThinkingBudget;
using shelf::runtime::publish_emitted_tokens;
using shelf::runtime::thinking_allowance;
using shelf::runtime::thinking_budget_enabled;
using shelf::runtime::thinking_next_forced_token;
using shelf::runtime::thinking_soft_close_active;
using shelf::runtime::validate_thinking_budget;
using shelf::scheduling::PostThinkingSampling;
using shelf::scheduling::StopTokens;

static int g_fail = 0;

static void check(bool cond, const std::string& msg) {
    if (!cond) {
        ++g_fail;
        std::printf("FAIL %s\n", msg.c_str());
    }
}

static RuntimeRequest make_request(uint32_t max_new_tokens, uint32_t budget,
                                   int32_t close_token) {
    RuntimeRequest request;
    request.max_new_tokens = max_new_tokens;
    request.thinking.tokens = budget;
    request.thinking.close_token = close_token;
    return request;
}

static void commit(RuntimeRequest& request, int32_t token) {
    (void)commit_sampled_token(request, token, StopTokens{});
}

static void injection_at_the_budget() {
    RuntimeRequest request = make_request(16, 3, 99);
    commit(request, 10);
    commit(request, 11);
    commit(request, 12);
    check(request.generated == std::vector<int32_t>{10, 11, 12},
          "tokens below the budget are kept");
    check(!request.thinking_closed, "thinking is open below the budget");

    commit(request, 13);
    check(request.generated == std::vector<int32_t>{10, 11, 12, 99},
          "the token at the budget becomes the close token");
    check(request.thinking_closed, "the injected close token ends the region");

    commit(request, 14);
    commit(request, 15);
    check(request.generated == std::vector<int32_t>{10, 11, 12, 99, 14, 15},
          "tokens after the close token are kept");
}

static void natural_close_token_is_not_injected() {
    RuntimeRequest request = make_request(16, 5, 99);
    commit(request, 10);
    commit(request, 99);
    check(request.generated == std::vector<int32_t>{10, 99},
          "the model's own close token is kept");
    check(request.thinking_closed, "the model's close token ends the region");

    commit(request, 11);
    commit(request, 12);
    commit(request, 13);
    commit(request, 14);
    commit(request, 15);
    check(request.generated == std::vector<int32_t>{10, 99, 11, 12, 13, 14, 15},
          "no injection after the region is closed");
}

static void budget_zero_means_no_budget() {
    RuntimeRequest request = make_request(8, 0, 99);
    check(!thinking_budget_enabled(request), "tokens == 0 disables the budget");
    check(thinking_allowance(request) == shelf::runtime::kDFlash2NoThinkingAllowance,
          "no allowance when the budget is off");
    for (int32_t token = 10; token < 18; ++token) {
        commit(request, token);
    }
    check(request.generated_tokens == 8u, "the request ran to max_new_tokens");
    check(request.finish_reason == FinishReason::MaxNewTokens,
          "max_new_tokens still terminates");
    bool seen_close = false;
    for (const int32_t token : request.generated) {
        seen_close = seen_close || token == 99;
    }
    check(!seen_close, "no close token is injected without a budget");
}

static void missing_close_token_disables_the_budget() {
    RuntimeRequest request = make_request(8, 2, -1);
    check(!thinking_budget_enabled(request), "close_token < 0 disables the budget");
    commit(request, 10);
    commit(request, 11);
    commit(request, 12);
    check(request.generated == std::vector<int32_t>{10, 11, 12},
          "the sampled token survives");
}

static void allowance_tracks_generated_tokens() {
    RuntimeRequest request = make_request(16, 5, 99);
    check(thinking_allowance(request) == 5u, "allowance starts at the budget");
    commit(request, 10);
    check(thinking_allowance(request) == 4u, "one thinking token used");
    commit(request, 11);
    commit(request, 12);
    commit(request, 13);
    commit(request, 14);
    check(thinking_allowance(request) == 0u, "the budget is spent");
    check(thinking_allowance(request) == 0u, "allowance stays at zero");
}

static void eos_still_wins_over_the_budget_boundary() {
    RuntimeRequest request = make_request(3, 3, 99);
    StopTokens stop{257};
    (void)commit_sampled_token(request, 10, stop);
    (void)commit_sampled_token(request, 11, stop);
    const auto action = commit_sampled_token(request, 257, stop);
    check(action == CommitAction::Finished, "the stop token finishes the request");
    check(request.finish_reason == FinishReason::Eos,
          "eos wins when it coincides with the budget boundary");
    check(request.generated == std::vector<int32_t>{10, 11, 257},
          "the stop token is committed");
}

static void publish_keeps_the_counter_and_the_vector_in_step() {
    RuntimeRequest request = make_request(8, 0, -1);
    const int32_t emitted[] = {10, 11, 12};
    publish_emitted_tokens(request, emitted, 3u);
    check(request.generated == std::vector<int32_t>{10, 11, 12},
          "publish appends every emitted token");
    check(request.generated_tokens == 3u,
          "publish advances generated_tokens");
    publish_emitted_tokens(request, emitted + 1, 1u);
    check(request.generated == std::vector<int32_t>{10, 11, 12, 11},
          "publish appends a second span");
    check(request.generated_tokens == static_cast<uint32_t>(request.generated.size()),
          "generated_tokens always equals generated.size() after publish");
}

static void publish_marks_the_thinking_close_token() {
    RuntimeRequest request = make_request(8, 4, 99);
    const int32_t emitted[] = {10, 99};
    publish_emitted_tokens(request, emitted, 2u);
    check(request.thinking_closed, "publish sees the thinking-close token");
    check(shelf::runtime::thinking_allowance(request) ==
              shelf::runtime::kDFlash2NoThinkingAllowance,
          "a closed budget stops consuming allowance");
}

static void publish_with_no_tokens_is_a_no_op() {
    RuntimeRequest request = make_request(8, 0, -1);
    publish_emitted_tokens(request, nullptr, 0u);
    check(request.generated.empty(), "null tokens publish nothing");
    check(request.generated_tokens == 0u, "null tokens keep the counter");
}

static void soft_close_injects_phrase_and_transitions_post_thinking() {
    RuntimeRequest request = make_request(16, 3, 99);
    request.thinking.soft_close_tokens = {70, 71, 72, 99};
    request.sampling.presence_penalty = 1.0f;
    PostThinkingSampling post;
    post.enabled = true;
    post.close_token = 99;
    post.sampling = request.sampling;
    post.sampling.presence_penalty = 0.0f;
    const int32_t prompt[] = {1, 2};
    request.post_thinking.reset_for_prompt(post, prompt, 2u);

    check(thinking_allowance(request) == 3u, "soft close allowance starts at budget");
    check(!thinking_soft_close_active(request), "soft close inactive before budget");
    check(thinking_next_forced_token(request) == 70, "first forced token is wrap-up start");
    check(active_sampling(request).presence_penalty == 1.0f, "thinking uses base presence_penalty");

    commit(request, 10);
    commit(request, 11);
    commit(request, 12);
    check(request.generated == std::vector<int32_t>{10, 11, 12}, "thinking tokens preserved");
    check(thinking_allowance(request) == 0u, "allowance hits zero at budget");
    check(!request.thinking_closed, "thinking still open at budget before forced injection");

    commit(request, 13);
    check(request.generated.back() == 70, "budget step injects first wrap-up token");
    check(!request.thinking_closed, "thinking stays open during wrap-up");
    check(thinking_soft_close_active(request), "soft close active during wrap-up");
    check(thinking_allowance(request) == 0u, "drafts stay suppressed during wrap-up");
    check(thinking_next_forced_token(request) == 71, "next forced token advances");
    check(active_sampling(request).presence_penalty == 1.0f, "wrap-up keeps base sampling");

    commit(request, 99);
    check(request.generated.back() == 71, "in-progress soft close finishes phrase unconditionally");
    check(!request.thinking_closed, "thinking stays open until final close token");
    check(thinking_next_forced_token(request) == 72, "third forced token queued");

    commit(request, 15);
    check(request.generated.back() == 72, "third wrap-up token injected");
    check(!request.thinking_closed, "thinking still open before close token");
    check(thinking_next_forced_token(request) == 99, "final forced token is close_token");

    commit(request, 16);
    check(request.generated.back() == 99, "final soft close token is close_token");
    check(request.thinking_closed, "close_token completes soft close");
    check(!thinking_soft_close_active(request), "soft close inactive after close_token");
    check(thinking_allowance(request) == shelf::runtime::kDFlash2NoThinkingAllowance,
          "speculation resumes after soft close");
    check(thinking_next_forced_token(request) == -1, "no forced token after close");
    check(active_sampling(request).presence_penalty == 0.0f,
          "post_thinking activates immediately after soft close");

    commit(request, 17);
    commit(request, 18);
    check(request.generated == std::vector<int32_t>{10, 11, 12, 70, 71, 72, 99, 17, 18},
          "answer tokens continue cleanly after soft close");
    check(active_sampling(request).presence_penalty == 0.0f,
          "answer tokens keep post_thinking sampling");
}

static void soft_close_natural_close_at_and_before_boundary() {
    {
        RuntimeRequest request = make_request(16, 3, 99);
        request.thinking.soft_close_tokens = {70, 71, 99};
        commit(request, 10);
        commit(request, 99);
        commit(request, 11);
        commit(request, 12);
        check(request.thinking_closed, "natural close before budget closes thinking");
        check(request.generated == std::vector<int32_t>{10, 99, 11, 12},
              "natural close before budget skips soft close phrase");
    }
    {
        RuntimeRequest request = make_request(16, 3, 99);
        request.thinking.soft_close_tokens = {70, 71, 99};
        commit(request, 10);
        commit(request, 11);
        commit(request, 12);
        commit(request, 99);
        commit(request, 13);
        check(request.thinking_closed, "natural close right at boundary closes thinking");
        check(request.generated == std::vector<int32_t>{10, 11, 12, 99, 13},
              "natural close at boundary skips wrap-up injection");
    }
}

static void soft_close_respects_max_new_tokens() {
    RuntimeRequest request = make_request(5, 3, 99);
    request.thinking.soft_close_tokens = {70, 71, 72, 99};
    check(commit_sampled_token(request, 10, StopTokens{}) == CommitAction::Continue, "tok 0");
    check(commit_sampled_token(request, 11, StopTokens{}) == CommitAction::Continue, "tok 1");
    check(commit_sampled_token(request, 12, StopTokens{}) == CommitAction::Continue, "tok 2");
    check(commit_sampled_token(request, 13, StopTokens{}) == CommitAction::Continue, "soft 0");
    check(commit_sampled_token(request, 14, StopTokens{}) == CommitAction::Finished, "hits max_new_tokens");
    check(request.finish_reason == FinishReason::MaxNewTokens, "stops cleanly at max_new_tokens");
    check(request.generated == std::vector<int32_t>{10, 11, 12, 70, 71},
          "emits exact prefix up to max_new_tokens");
}

static void soft_close_dflash2_publish_and_draft_suppression() {
    RuntimeRequest request = make_request(16, 2, 99);
    request.thinking.soft_close_tokens = {70, 71, 99};
    request.sampling.presence_penalty = 1.0f;
    PostThinkingSampling post;
    post.enabled = true;
    post.close_token = 99;
    post.sampling = request.sampling;
    post.sampling.presence_penalty = 0.0f;
    const int32_t prompt[] = {1};
    request.post_thinking.reset_for_prompt(post, prompt, 1u);

    const int32_t round1[] = {10, 11, 70};
    publish_emitted_tokens(request, round1, 3u);
    check(request.soft_close_index == 1u, "publish advances soft_close_index at boundary");
    check(!request.thinking_closed, "thinking still open after first wrap-up token");
    check(thinking_allowance(request) == 0u, "drafts suppressed during remaining wrap-up");
    check(thinking_soft_close_active(request), "soft close active for next round");
    check(thinking_next_forced_token(request) == 71, "next DFlash2 forced token is 71");

    const int32_t round2[] = {71};
    publish_emitted_tokens(request, round2, 1u);
    check(request.soft_close_index == 2u, "publish advances soft_close_index to 2");
    check(thinking_allowance(request) == 0u, "drafts stay suppressed before close_token");
    check(thinking_next_forced_token(request) == 99, "next DFlash2 forced token is close_token");

    const int32_t round3[] = {99};
    publish_emitted_tokens(request, round3, 1u);
    check(request.thinking_closed, "close_token ends soft close");
    check(thinking_allowance(request) == shelf::runtime::kDFlash2NoThinkingAllowance,
          "DFlash2 drafts re-enabled after close_token");
    check(active_sampling(request).presence_penalty == 0.0f,
          "DFlash2 transitions to post_thinking sampling");
}

static void soft_close_mtp_state_helper() {
    ThinkingBudget budget;
    budget.tokens = 2u;
    budget.close_token = 99;
    budget.soft_close_tokens = {70, 71, 99};
    bool closed = false;
    uint32_t soft_index = 0u;
    check(enforce_thinking_budget(budget, closed, soft_index, 0u, 10) == 10 && !closed && soft_index == 0u,
          "mtp token 0");
    check(enforce_thinking_budget(budget, closed, soft_index, 1u, 11) == 11 && !closed && soft_index == 0u,
          "mtp token 1");
    check(enforce_thinking_budget(budget, closed, soft_index, 2u, 12) == 70 && !closed && soft_index == 1u,
          "mtp soft 0");
    check(enforce_thinking_budget(budget, closed, soft_index, 3u, 13) == 71 && !closed && soft_index == 2u,
          "mtp soft 1");
    check(enforce_thinking_budget(budget, closed, soft_index, 4u, 14) == 99 && closed && soft_index == 3u,
          "mtp soft close");
    check(enforce_thinking_budget(budget, closed, soft_index, 5u, 15) == 15 && closed,
          "mtp answer token");
}

static void validate_thinking_budget_contracts() {
    ThinkingBudget empty;
    check(validate_thinking_budget(empty, 16u, 1000u).ok(), "empty budget valid");

    ThinkingBudget bad_zero;
    bad_zero.soft_close_tokens = {70, 99};
    check(!validate_thinking_budget(bad_zero, 16u, 1000u).ok(),
          "soft_close_tokens requires budget > 0");

    ThinkingBudget valid_soft;
    valid_soft.tokens = 8u;
    valid_soft.close_token = 99;
    valid_soft.soft_close_tokens = {70, 71, 99};
    check(validate_thinking_budget(valid_soft, 16u, 1000u).ok(), "valid soft close budget");

    ThinkingBudget wrong_tail = valid_soft;
    wrong_tail.soft_close_tokens = {70, 71};
    check(!validate_thinking_budget(wrong_tail, 16u, 1000u).ok(),
          "soft_close_tokens must end with close_token");

    ThinkingBudget early_close = valid_soft;
    early_close.soft_close_tokens = {70, 99, 99};
    check(!validate_thinking_budget(early_close, 16u, 1000u).ok(),
          "soft_close_tokens must not contain early close_token");

    ThinkingBudget oob = valid_soft;
    oob.soft_close_tokens = {1000, 99};
    check(!validate_thinking_budget(oob, 16u, 1000u).ok(),
          "soft_close_tokens out of vocab rejected");

    ThinkingBudget too_long = valid_soft;
    too_long.soft_close_tokens.assign(kMaxReasoningSoftCloseTokens, 70);
    too_long.soft_close_tokens.push_back(99);
    check(!validate_thinking_budget(too_long, 16u, 1000u).ok(),
          "soft_close_tokens over max length rejected");
}

int main() {
    publish_keeps_the_counter_and_the_vector_in_step();
    publish_marks_the_thinking_close_token();
    publish_with_no_tokens_is_a_no_op();
    injection_at_the_budget();
    natural_close_token_is_not_injected();
    budget_zero_means_no_budget();
    missing_close_token_disables_the_budget();
    allowance_tracks_generated_tokens();
    eos_still_wins_over_the_budget_boundary();
    soft_close_injects_phrase_and_transitions_post_thinking();
    soft_close_natural_close_at_and_before_boundary();
    soft_close_respects_max_new_tokens();
    soft_close_dflash2_publish_and_draft_suppression();
    soft_close_mtp_state_helper();
    validate_thinking_budget_contracts();

    if (g_fail == 0) {
        std::printf("thinking_budget: ok\n");
        return 0;
    }
    std::printf("thinking_budget: failed=%d\n", g_fail);
    return 1;
}
