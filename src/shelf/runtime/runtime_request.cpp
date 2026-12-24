#include <shelf/runtime/runtime_request.h>
#include <shelf/inference/state/paged_types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/types/gdn_state.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_sequence_state.h>
#include <shelf/kernels/kv_types.h>
namespace shelf {
namespace runtime {

Status admit_request(
    RuntimeRequest& request,
    SequenceSlotPool& seq_pool,
    GdnStatePool& gdn_pool,
    PagedKVPool& kv_pool,
    hipStream_t stream) {
    if (request.state != RequestState::Queued) {
        return Status::invalid_state("admit_request requires Queued state", __FILE__, __LINE__);
    }
    if (request.sequence.is_allocated()) {
        return Status::invalid_state("admit_request on allocated sequence", __FILE__, __LINE__);
    }
    if (request.max_kv_tokens == 0) {
        return Status::invalid_argument(
            "request has no KV capacity metadata", __FILE__, __LINE__);
    }
    auto created = create_paged_sequence_state(
        seq_pool, gdn_pool, kv_pool, request.max_kv_tokens, stream);
    if (!created.ok()) {
        return created.status();
    }
    runtime_install_sequence_state(request.sequence, created.release());
    request.state = RequestState::Active;
    return Status::make_ok();
}

Status admit_request(
    RuntimeRequest& request,
    SequenceSlotPool& seq_pool,
    ::shelf::state::StatePoolSet& state_pools,
    PagedKVPool& kv_pool,
    hipStream_t stream) {
    if (request.state != RequestState::Queued) {
        return Status::invalid_state("admit_request requires Queued state", __FILE__, __LINE__);
    }
    if (request.sequence.is_allocated()) {
        return Status::invalid_state("admit_request on allocated sequence", __FILE__, __LINE__);
    }
    if (request.max_kv_tokens == 0) {
        return Status::invalid_argument(
            "request has no KV capacity metadata", __FILE__, __LINE__);
    }
    auto created = create_paged_sequence_state(
        seq_pool, state_pools, kv_pool, request.max_kv_tokens, stream);
    if (!created.ok()) {
        return created.status();
    }
    runtime_install_sequence_state(request.sequence, created.release());
    request.state = RequestState::Active;
    return Status::make_ok();
}

namespace {

void mark_finished(RuntimeRequest& request, FinishReason reason) {
    request.state = RequestState::Finished;
    request.finish_reason = reason;
    request.pending_decode_token = -1;
}

}

bool thinking_budget_enabled(const ThinkingBudget& thinking) noexcept {
    return thinking.tokens != 0 && thinking.close_token >= 0;
}

bool thinking_budget_enabled(const RuntimeRequest& request) noexcept {
    return thinking_budget_enabled(request.thinking);
}

Status validate_thinking_budget(const ThinkingBudget& thinking,
                                uint32_t max_new_tokens,
                                uint64_t vocab_size) {
    if (thinking.tokens == 0u) {
        if (!thinking.soft_close_tokens.empty()) {
            return Status::invalid_argument(
                "reasoning_soft_close_tokens requires reasoning_budget_tokens > 0",
                __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    if (thinking.close_token < 0) {
        return Status::invalid_argument(
            "reasoning_close_token is required with reasoning_budget_tokens",
            __FILE__, __LINE__);
    }
    if (vocab_size > 0u && static_cast<uint64_t>(thinking.close_token) >= vocab_size) {
        return Status::invalid_argument("reasoning_close_token out of range",
                                        __FILE__, __LINE__);
    }
    if (thinking.tokens > max_new_tokens) {
        return Status::invalid_argument("reasoning_budget_tokens exceeds max_new_tokens",
                                        __FILE__, __LINE__);
    }
    if (!thinking.soft_close_tokens.empty()) {
        if (thinking.soft_close_tokens.size() > kMaxReasoningSoftCloseTokens) {
            return Status::invalid_argument(
                "reasoning_soft_close_tokens exceeds maximum length",
                __FILE__, __LINE__);
        }
        for (const int32_t id : thinking.soft_close_tokens) {
            if (id < 0 || (vocab_size > 0u && static_cast<uint64_t>(id) >= vocab_size)) {
                return Status::invalid_argument(
                    "reasoning_soft_close_tokens token_id out of range",
                    __FILE__, __LINE__);
            }
        }
        if (thinking.soft_close_tokens.back() != thinking.close_token) {
            return Status::invalid_argument(
                "reasoning_soft_close_tokens must end with reasoning_close_token",
                __FILE__, __LINE__);
        }
        for (std::size_t i = 0; i + 1u < thinking.soft_close_tokens.size(); ++i) {
            if (thinking.soft_close_tokens[i] == thinking.close_token) {
                return Status::invalid_argument(
                    "reasoning_soft_close_tokens must not contain reasoning_close_token before the end",
                    __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
}

bool thinking_soft_close_active(const RuntimeRequest& request) noexcept {
    if (request.muse_guard.has_forced_tokens()) {
        return true;
    }
    return !request.thinking_closed &&
           !request.thinking.soft_close_tokens.empty() &&
           request.soft_close_index > 0u &&
           request.soft_close_index < request.thinking.soft_close_tokens.size();
}

int32_t thinking_next_forced_token(const ThinkingBudget& thinking,
                                   bool closed,
                                   uint32_t soft_close_index) noexcept {
    if (closed || !thinking_budget_enabled(thinking)) {
        return -1;
    }
    if (!thinking.soft_close_tokens.empty()) {
        if (soft_close_index < thinking.soft_close_tokens.size()) {
            return thinking.soft_close_tokens[soft_close_index];
        }
        return thinking.close_token;
    }
    return thinking.close_token;
}

int32_t thinking_next_forced_token(const RuntimeRequest& request) noexcept {
    if (request.muse_guard.has_forced_tokens()) {
        return request.muse_guard.peek_forced_token();
    }
    return thinking_next_forced_token(request.thinking,
                                      request.thinking_closed,
                                      request.soft_close_index);
}

uint32_t thinking_allowance(const RuntimeRequest& request) noexcept {
    if (request.muse_guard.has_forced_tokens() ||
        request.muse_guard.has_active_ban_tokens()) {
        return 0u;
    }
    if (!thinking_budget_enabled(request) || request.thinking_closed) {
        return kDFlash2NoThinkingAllowance;
    }
    if (request.soft_close_index > 0u || request.generated_tokens >= request.thinking.tokens) {
        return 0u;
    }
    return request.thinking.tokens - request.generated_tokens;
}

SamplingConfig active_sampling(const RuntimeRequest& request) noexcept {
    const SamplingConfig base = request.post_thinking.resolve(request.sampling);
    return request.muse_guard.apply_boost_sampling(base);
}

void note_generated_token(RuntimeRequest& request, int32_t token) noexcept {
    if (!request.thinking_closed && request.thinking.close_token >= 0 &&
        token == request.thinking.close_token) {
        request.thinking_closed = true;
    }
    request.post_thinking.ingest_token(token);
    if (ja_langmix_guard_enabled()) {
        request.langmix.ingest_token(token);
        request.sampling.langmix_guard_flags = request.langmix.active_flags();
    }
    if (request.muse_guard.active) {
        const int sidecar_action = request.muse_guard.in_thinking
            ? invoke_muse_sidecar_decision(true)
            : kMuseSidecarActionContinue;
        request.muse_guard.ingest_token(token, request.generated_tokens + 1u, sidecar_action);
        invoke_muse_sidecar_reasoning_context(
            request.muse_guard.in_thinking,
            request.generated_tokens + 1u,
            request.max_new_tokens);
    }
}

int32_t enforce_thinking_budget(const ThinkingBudget& thinking,
                                bool& closed,
                                uint32_t& soft_close_index,
                                uint32_t generated_tokens,
                                int32_t token) noexcept {
    if (!closed && thinking_budget_enabled(thinking)) {
        const bool in_soft_close =
            !thinking.soft_close_tokens.empty() && soft_close_index > 0u;
        const bool at_budget = generated_tokens >= thinking.tokens;
        if (in_soft_close || (at_budget && token != thinking.close_token)) {
            const int32_t forced =
                thinking_next_forced_token(thinking, closed, soft_close_index);
            if (!thinking.soft_close_tokens.empty() &&
                soft_close_index < thinking.soft_close_tokens.size()) {
                ++soft_close_index;
            }
            if (forced == thinking.close_token ||
                thinking.soft_close_tokens.empty() ||
                soft_close_index >= thinking.soft_close_tokens.size()) {
                closed = true;
            }
            return forced;
        }
    }
    if (!closed && thinking.close_token >= 0 && token == thinking.close_token) {
        closed = true;
    }
    return token;
}

int32_t enforce_thinking_budget(RuntimeRequest& request, int32_t token) noexcept {
    int32_t committed = token;
    if (request.muse_guard.has_forced_tokens()) {
        committed = request.muse_guard.pop_forced_token();
    } else {
        committed = enforce_thinking_budget(
            request.thinking,
            request.thinking_closed,
            request.soft_close_index,
            request.generated_tokens,
            token);
    }
    note_generated_token(request, committed);
    return committed;
}

CommitAction commit_sampled_token(
    RuntimeRequest& request,
    int32_t token,
    const shelf::scheduling::StopTokens& stop_tokens) {
    token = enforce_thinking_budget(request, token);
    ++request.generated_tokens;
    request.generated.push_back(token);
    if (!request.ignore_eos && shelf::scheduling::is_stop_token(stop_tokens, token)) {
        mark_finished(request, FinishReason::Eos);
        return CommitAction::Finished;
    }
    if (request.generated_tokens >= request.max_new_tokens) {
        mark_finished(request, FinishReason::MaxNewTokens);
        return CommitAction::Finished;
    }
    request.pending_decode_token = token;
    return CommitAction::Continue;
}

void publish_emitted_tokens(RuntimeRequest& request, const int32_t* tokens,
                            uint32_t count) noexcept {
    if (tokens == nullptr) return;
    for (uint32_t i = 0; i < count; ++i) {
        const int32_t token = tokens[i];
        request.muse_guard.on_forced_token_published(token);
        if (request.thinking.tokens != 0u && !request.thinking_closed &&
            request.generated_tokens >= request.thinking.tokens &&
            request.soft_close_index < request.thinking.soft_close_tokens.size() &&
            token == request.thinking.soft_close_tokens[request.soft_close_index]) {
            ++request.soft_close_index;
        }
        request.generated.push_back(token);
        ++request.generated_tokens;
        note_generated_token(request, token);
    }
}

CommitAction commit_final_prefill_without_sample(RuntimeRequest& request) {
    if (request.generated_tokens >= request.max_new_tokens) {
        mark_finished(request, FinishReason::MaxNewTokens);
        return CommitAction::Finished;
    }
    return CommitAction::Continue;
}

}
}
