#pragma once

#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/runtime/runtime_request.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <vector>

namespace shelf::app {

struct StdioTokenState {
    runtime::ThinkingBudget thinking{};
    scheduling::PostThinkingSampling post_config{};
    scheduling::PostThinkingSamplingState post_state{};
    bool grammar = false;
    bool delayed_grammar = false;
    bool thinking_closed = false;
    bool waiting_mask = false;
    std::uint32_t soft_close_index = 0u;
    std::uint32_t max_new_tokens = 0u;
    std::int32_t last_token = -1;
    std::uint64_t sample_index = 0u;
    std::vector<std::int32_t> generated;
    std::vector<std::uint32_t> mask;
};

inline std::uint32_t stdio_step_remaining(const StdioTokenState& st) noexcept {
    if (st.grammar || st.post_config.enabled || st.thinking.tokens != 0u) {
        return 1u;
    }
    return st.max_new_tokens > st.generated.size()
               ? static_cast<std::uint32_t>(st.max_new_tokens - st.generated.size())
               : 0u;
}

inline nlohmann::json commit_stdio_token(StdioTokenState& st,
                                         const nlohmann::json& req_id,
                                         bool has_request_id,
                                         std::int32_t eos_token_id,
                                         std::int32_t token) {
    if (st.thinking.tokens != 0u) {
        token = runtime::enforce_thinking_budget(
            st.thinking, st.thinking_closed, st.soft_close_index,
            static_cast<std::uint32_t>(st.generated.size()), token);
    }
    if (st.post_config.enabled) {
        st.post_state.ingest_token(token);
    }
    st.last_token = token;
    ++st.sample_index;
    st.generated.push_back(token);
    nlohmann::json ev{
        {"event", "token"},
        {"id", req_id},
        {"token", token},
        {"token_id", token},
    };
    if (has_request_id) {
        ev["request_id"] = req_id;
    }
    if (st.grammar) {
        if (token == st.thinking.close_token) {
            st.delayed_grammar = false;
        }
        st.waiting_mask = !st.delayed_grammar && token != eos_token_id &&
                          st.generated.size() < st.max_new_tokens;
        ev["need_mask"] = st.waiting_mask;
    }
    return ev;
}

}
