#pragma once

#include <nlohmann/json.hpp>

#include <string>

namespace shelf::app {

struct StdioModelCapabilities {
    bool supports_grammar = false;
    bool supports_delayed_grammar = false;
    bool supports_presence_penalty = false;
    bool supports_min_p = false;
    bool supports_post_thinking = false;
    bool supports_thinking_budget = false;
    bool supports_multimodal_payload = false;
    bool supports_reconfigure = false;
};

inline bool validate_stdio_request_capabilities(const nlohmann::json& request,
                                                const StdioModelCapabilities& caps,
                                                std::string& error_message) {
    if (!caps.supports_grammar && request.value("grammar", false)) {
        error_message = "grammar is not supported by this backend";
        return false;
    }
    if (!caps.supports_delayed_grammar && request.value("grammar_after_reasoning", false)) {
        error_message = "grammar_after_reasoning is not supported by this backend";
        return false;
    }
    if (!caps.supports_thinking_budget) {
        if (request.value("reasoning_budget_tokens", 0) != 0 ||
            (request.contains("reasoning_soft_close_tokens") &&
             !request.at("reasoning_soft_close_tokens").is_null())) {
            error_message = "reasoning_budget_tokens is not supported by this backend";
            return false;
        }
    }
    if (!caps.supports_min_p && request.value("min_p", 0.0f) != 0.0f) {
        error_message = "min_p is not supported by this backend";
        return false;
    }
    if (!caps.supports_post_thinking && request.contains("post_thinking")) {
        error_message = "post_thinking is not supported by this backend";
        return false;
    }
    if (!caps.supports_presence_penalty && request.contains("presence_penalty")) {
        const auto& pp = request.at("presence_penalty");
        if (!pp.is_null() && (!pp.is_number() || pp.get<double>() != 0.0)) {
            error_message = "presence_penalty is not supported by this backend";
            return false;
        }
    }
    if (!caps.supports_multimodal_payload && request.contains("mm_payload_path")) {
        const auto& mm = request.at("mm_payload_path");
        if (!mm.is_null() && (!mm.is_string() || !mm.get_ref<const std::string&>().empty())) {
            error_message = "mm_payload_path is not supported by this backend";
            return false;
        }
    }
    return true;
}

}
