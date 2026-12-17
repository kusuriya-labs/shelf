#pragma once

#include "sampling_value.h"

#include <shelf/inference/scheduling/sampling_params.h>
#include <shelf/runtime/clef_types.h>

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <filesystem>
#include <vector>

namespace shelf::app {

inline const std::string* stdio_operation(const nlohmann::json& request) {
    auto op = request.find("op");
    return op == request.end() ? nullptr : op->get_ptr<const std::string*>();
}

struct StdioParseError {
    std::string code;
    std::string message;
};

constexpr std::size_t kMaxStdioSoftCloseTokens = 64u;

struct StdioParsedThinking {
    uint32_t tokens = 0;
    int32_t open_token = -1;
    int32_t close_token = -1;
    std::vector<int32_t> soft_close_tokens;
};

struct StdioParsedGenerate {
    int64_t request_id = 0;
    std::vector<int32_t> input_ids;
    uint32_t max_new_tokens = 0;
    bool ignore_eos = false;
    uint32_t prefix_cache_save_hint = 0;
    std::string mm_payload_path;
    int32_t mrope_delta = 0;
    shelf::scheduling::SamplingConfig sampling{};
    shelf::scheduling::PostThinkingSampling post_thinking{};
    StdioParsedThinking thinking{};
    bool grammar = false;
    bool grammar_delayed = false;
    int32_t grammar_close_token = -1;
};

inline bool parse_stdio_int64(const nlohmann::json& value, int64_t& out) {
    if (!value.is_number_integer()) return false;
    if (value.is_number_unsigned()) {
        const uint64_t u = value.get<uint64_t>();
        if (u > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) return false;
        out = static_cast<int64_t>(u);
        return true;
    }
    out = value.get<int64_t>();
    return true;
}

inline bool parse_stdio_uint64(const nlohmann::json& value, uint64_t& out) {
    if (!value.is_number_integer()) return false;
    if (value.is_number_unsigned()) {
        out = value.get<uint64_t>();
        return true;
    }
    const int64_t s = value.get<int64_t>();
    if (s < 0) return false;
    out = static_cast<uint64_t>(s);
    return true;
}

inline bool parse_stdio_uint32(const nlohmann::json& value, uint32_t& out) {
    uint64_t u = 0;
    if (!parse_stdio_uint64(value, u) || u > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(u);
    return true;
}

inline bool parse_stdio_int32(const nlohmann::json& value, int32_t& out) {
    int64_t s = 0;
    if (!parse_stdio_int64(value, s) ||
        s < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        s > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
        return false;
    }
    out = static_cast<int32_t>(s);
    return true;
}

inline bool parse_stdio_seed(const nlohmann::json& value, uint64_t& out) {
    if (!value.is_number_integer()) return false;
    if (value.is_number_unsigned()) {
        out = value.get<uint64_t>();
        return true;
    }
    out = static_cast<uint64_t>(value.get<int64_t>());
    return true;
}

inline bool parse_stdio_request_id(const nlohmann::json& request, int64_t& out) {
    if (!request.contains("request_id")) return false;
    return parse_stdio_int64(request["request_id"], out);
}

inline bool read_presence_penalty(const nlohmann::json& object, float& penalty) {
    auto it = object.find("presence_penalty");
    if (it == object.end()) return true;
    if (it->is_null()) {
        penalty = 0.0f;
        return true;
    }
    return it->is_number() && narrow_presence_penalty(it->get<double>(), penalty);
}

inline bool parse_stdio_sampling(const nlohmann::json& request,
                                 shelf::scheduling::SamplingConfig& sampling,
                                 StdioParseError& error) {
    if (request.contains("temperature")) {
        if (!request["temperature"].is_number()) {
            error = {"invalid_argument", "temperature must be a number"};
            return false;
        }
        if (!narrow_sampling_value(request["temperature"].get<double>(),
                                   max_sampling_temperature,
                                   sampling.temperature)) {
            error = {"invalid_argument", "temperature is out of range"};
            return false;
        }
    }
    if (request.contains("top_p")) {
        if (!request["top_p"].is_number()) {
            error = {"invalid_argument", "top_p must be a number"};
            return false;
        }
        if (!narrow_sampling_value(request["top_p"].get<double>(), 1.0, sampling.top_p)) {
            error = {"invalid_argument", "top_p is out of range"};
            return false;
        }
    }
    if (request.contains("min_p")) {
        if (!request["min_p"].is_number()) {
            error = {"invalid_argument", "min_p must be a number"};
            return false;
        }
        if (!narrow_sampling_value(request["min_p"].get<double>(), 1.0, sampling.min_p)) {
            error = {"invalid_argument", "min_p is out of range"};
            return false;
        }
    }
    if (!read_presence_penalty(request, sampling.presence_penalty)) {
        error = {"invalid_argument", "presence_penalty must be in [-2, 2]"};
        return false;
    }
    if (request.contains("top_k")) {
        if (!request["top_k"].is_number_integer()) {
            error = {"invalid_argument", "top_k must be an integer"};
            return false;
        }
        if (!parse_stdio_uint32(request["top_k"], sampling.top_k)) {
            error = {"invalid_argument", "top_k must be in range"};
            return false;
        }
    }
    if (request.contains("seed")) {
        if (!parse_stdio_seed(request["seed"], sampling.seed)) {
            error = {"invalid_argument", "seed must be an integer"};
            return false;
        }
    }
    const shelf::Status status = shelf::scheduling::validate_sampling_config(sampling);
    if (!status.ok()) {
        error = {"invalid_argument", status.message()};
        return false;
    }
    return true;
}

inline bool parse_stdio_thinking(const nlohmann::json& request,
                                 uint32_t max_new_tokens,
                                 std::size_t vocab_size,
                                 StdioParsedThinking& thinking,
                                 StdioParseError& error) {
    if (request.contains("reasoning_budget_tokens")) {
        uint32_t budget = 0;
        if (!parse_stdio_uint32(request["reasoning_budget_tokens"], budget)) {
            error = {"invalid_argument",
                     "reasoning_budget_tokens must be a non-negative integer"};
            return false;
        }
        thinking.tokens = budget;
    }
    if (request.contains("reasoning_open_token")) {
        int32_t open_token = -1;
        if (!parse_stdio_int32(request["reasoning_open_token"], open_token)) {
            error = {"invalid_argument", "reasoning_open_token must be an integer"};
            return false;
        }
        if (open_token < -1 ||
            (open_token >= 0 && vocab_size > 0 &&
             static_cast<std::size_t>(open_token) >= vocab_size)) {
            error = {"invalid_argument", "reasoning_open_token out of range"};
            return false;
        }
        thinking.open_token = open_token;
    }
    if (request.contains("reasoning_close_token")) {
        int32_t close_token = -1;
        if (!parse_stdio_int32(request["reasoning_close_token"], close_token)) {
            error = {"invalid_argument", "reasoning_close_token must be an integer"};
            return false;
        }
        if (close_token < -1 ||
            (close_token >= 0 && vocab_size > 0 &&
             static_cast<std::size_t>(close_token) >= vocab_size)) {
            error = {"invalid_argument", "reasoning_close_token out of range"};
            return false;
        }
        thinking.close_token = close_token;
    }
    if (thinking.open_token >= 0 && thinking.open_token == thinking.close_token) {
        error = {"invalid_argument",
                 "reasoning_open_token and reasoning_close_token must differ"};
        return false;
    }
    if (thinking.tokens > 0 && thinking.close_token < 0) {
        error = {"invalid_argument",
                 "reasoning_close_token is required with reasoning_budget_tokens"};
        return false;
    }
    if (thinking.tokens > max_new_tokens) {
        error = {"invalid_argument", "reasoning_budget_tokens exceeds max_new_tokens"};
        return false;
    }
    if (request.contains("reasoning_soft_close_tokens") &&
        !request["reasoning_soft_close_tokens"].is_null()) {
        const auto& raw = request["reasoning_soft_close_tokens"];
        if (!raw.is_array() || raw.empty()) {
            error = {"invalid_argument",
                     "reasoning_soft_close_tokens must be a non-empty array"};
            return false;
        }
        if (raw.size() > kMaxStdioSoftCloseTokens) {
            error = {"invalid_argument",
                     "reasoning_soft_close_tokens exceeds maximum length"};
            return false;
        }
        if (thinking.tokens == 0u) {
            error = {"invalid_argument",
                     "reasoning_soft_close_tokens requires reasoning_budget_tokens > 0"};
            return false;
        }
        thinking.soft_close_tokens.clear();
        thinking.soft_close_tokens.reserve(raw.size());
        for (const auto& item : raw) {
            int32_t token_id = -1;
            if (!parse_stdio_int32(item, token_id)) {
                error = {"invalid_argument",
                         "reasoning_soft_close_tokens must contain integers"};
                return false;
            }
            if (token_id < 0 ||
                (vocab_size > 0 && static_cast<std::size_t>(token_id) >= vocab_size)) {
                error = {"invalid_argument",
                         "reasoning_soft_close_tokens token_id out of range"};
                return false;
            }
            if (thinking.open_token >= 0 && token_id == thinking.open_token) {
                error = {"invalid_argument",
                         "reasoning_soft_close_tokens must not contain reasoning_open_token"};
                return false;
            }
            thinking.soft_close_tokens.push_back(token_id);
        }
        if (thinking.soft_close_tokens.back() != thinking.close_token) {
            error = {"invalid_argument",
                     "reasoning_soft_close_tokens must end with reasoning_close_token"};
            return false;
        }
        for (std::size_t i = 0; i + 1u < thinking.soft_close_tokens.size(); ++i) {
            if (thinking.soft_close_tokens[i] == thinking.close_token) {
                error = {"invalid_argument",
                         "reasoning_soft_close_tokens must not contain reasoning_close_token before the end"};
                return false;
            }
        }
    }
    return true;
}

inline bool parse_stdio_post_thinking(
    const nlohmann::json& request,
    const shelf::scheduling::SamplingConfig& base_sampling,
    const StdioParsedThinking& thinking,
    shelf::scheduling::PostThinkingSampling& post_thinking,
    StdioParseError& error) {
    post_thinking = shelf::scheduling::PostThinkingSampling{};
    if (!request.contains("post_thinking")) {
        return true;
    }
    const auto& raw = request["post_thinking"];
    if (!raw.is_object()) {
        error = {"invalid_argument", "post_thinking must be an object"};
        return false;
    }
    if (raw.empty()) {
        error = {"invalid_argument",
                 "post_thinking must specify at least one sampling field"};
        return false;
    }
    for (const auto& entry : raw.items()) {
        const std::string& key = entry.key();
        if (key != "temperature" && key != "top_p" && key != "min_p" &&
            key != "presence_penalty" && key != "top_k") {
            error = {"invalid_argument", "unknown post_thinking field: " + key};
            return false;
        }
    }
    if (thinking.close_token < 0) {
        error = {"invalid_argument",
                 "post_thinking requires reasoning_close_token"};
        return false;
    }
    shelf::scheduling::SamplingConfig merged = base_sampling;
    auto read_value = [&](const char* key, double upper_bound, float& value) {
        const auto it = raw.find(key);
        if (it == raw.end()) return true;
        if (it->is_number() && narrow_sampling_value(it->get<double>(), upper_bound, value)) {
            return true;
        }
        error = {"invalid_argument", std::string("post_thinking.") + key + " is out of range or not a number"};
        return false;
    };
    if (!read_value("temperature", max_sampling_temperature, merged.temperature) ||
        !read_value("top_p", 1.0, merged.top_p) || !read_value("min_p", 1.0, merged.min_p)) {
        return false;
    }
    if (!read_presence_penalty(raw, merged.presence_penalty)) {
        error = {"invalid_argument", "post_thinking.presence_penalty must be in [-2, 2]"};
        return false;
    }
    if (raw.contains("top_k")) {
        if (!raw["top_k"].is_number_integer()) {
            error = {"invalid_argument", "post_thinking.top_k must be an integer"};
            return false;
        }
        if (!parse_stdio_uint32(raw["top_k"], merged.top_k)) {
            error = {"invalid_argument", "post_thinking.top_k must be in range"};
            return false;
        }
    }
    post_thinking.enabled = true;
    post_thinking.open_token = thinking.open_token;
    post_thinking.close_token = thinking.close_token;
    post_thinking.sampling = merged;
    const shelf::Status status =
        shelf::scheduling::validate_post_thinking_sampling(post_thinking);
    if (!status.ok()) {
        error = {"invalid_argument", status.message()};
        return false;
    }
    return true;
}

inline bool load_prefix_ids_file(const std::string& path, uint64_t max_tokens,
                                 std::size_t vocab_size, std::vector<int32_t>& out,
                                 StdioParseError& error) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec)) {
        error = {"invalid_argument", "prefix_ids_file must be a regular file"};
        return false;
    }
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamsize bytes = input.tellg();
    if (bytes <= 0 || bytes % sizeof(int32_t) != 0 ||
        static_cast<uint64_t>(bytes) / sizeof(int32_t) > max_tokens) {
        error = {"invalid_argument", "invalid prefix_ids_file size"};
        return false;
    }
    out.resize(static_cast<std::size_t>(bytes) / sizeof(int32_t));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(out.data()), bytes)) {
        error = {"invalid_argument", "failed reading prefix_ids_file"};
        return false;
    }
    for (const int32_t id : out) {
        if (id < 0 || (vocab_size && static_cast<std::size_t>(id) >= vocab_size)) {
            error = {"invalid_argument", "prefix_ids_file token_id out of range"};
            return false;
        }
    }
    return true;
}

inline bool is_allowed_generate_field(const std::string& key, bool mtp_path) {
    if (key == "op" || key == "request_id" || key == "input_ids" ||
        key == "prefix_ids_file" ||
        key == "max_new_tokens" || key == "temperature" || key == "top_p" ||
        key == "min_p" || key == "presence_penalty" || key == "top_k" || key == "seed" ||
        key == "ignore_eos" || key == "reasoning_budget_tokens" ||
        key == "reasoning_open_token" || key == "reasoning_close_token" ||
        key == "reasoning_soft_close_tokens" ||
        key == "post_thinking" ||
        key == "prefix_cache_checkpoint_position" ||
        key == "prefix_cache_save_hint" ||
        key == "mm_payload_path" ||
        key == "mrope_delta") {
        return true;
    }
    if (!mtp_path &&
        (key == "grammar" || key == "bitmask" || key == "grammar_after_reasoning")) {
        return true;
    }
    return false;
}

inline bool parse_stdio_generate_fields(const nlohmann::json& request,
                                        bool mtp_path,
                                        uint64_t max_seq_len,
                                        std::size_t vocab_size,
                                        StdioParsedGenerate& out,
                                        StdioParseError& error) {
    for (const auto& entry : request.items()) {
        if (!is_allowed_generate_field(entry.key(), mtp_path)) {
            error = {"invalid_argument", "unknown request field: " + entry.key()};
            return false;
        }
    }

    out.input_ids.clear();
    const bool has_prefix_file = request.contains("prefix_ids_file");
    if (has_prefix_file) {
        if (!request["prefix_ids_file"].is_string() ||
            request["prefix_ids_file"].get<std::string>().empty()) {
            error = {"invalid_argument", "prefix_ids_file must be a non-empty string"};
            return false;
        }
        if (!load_prefix_ids_file(request["prefix_ids_file"].get<std::string>(), max_seq_len,
                                         vocab_size, out.input_ids, error)) {
            return false;
        }
    }
    if (!request.contains("input_ids") || !request["input_ids"].is_array() ||
        (!has_prefix_file && request["input_ids"].empty())) {
        error = {"invalid_argument", "input_ids must be a non-empty array"};
        return false;
    }
    out.input_ids.reserve(out.input_ids.size() + request["input_ids"].size());
    for (const auto& value : request["input_ids"]) {
        int32_t token_id = 0;
        if (!parse_stdio_int32(value, token_id)) {
            error = {"invalid_argument", "input_ids must contain integers"};
            return false;
        }
        if (token_id < 0 ||
            (vocab_size > 0 && static_cast<std::size_t>(token_id) >= vocab_size)) {
            error = {"invalid_argument", "input_ids token_id out of range"};
            return false;
        }
        out.input_ids.push_back(token_id);
    }

    if (!request.contains("max_new_tokens") ||
        !parse_stdio_uint32(request["max_new_tokens"], out.max_new_tokens) ||
        out.max_new_tokens == 0) {
        error = {"invalid_argument", "max_new_tokens must be a positive integer"};
        return false;
    }

    if (request.contains("ignore_eos") && !request["ignore_eos"].is_boolean()) {
        error = {"invalid_argument", "ignore_eos must be a boolean"};
        return false;
    }
    out.ignore_eos = request.value("ignore_eos", false);

    if (request.contains("prefix_cache_checkpoint_position")) {
        const auto& cp = request["prefix_cache_checkpoint_position"];
        if (!cp.is_number_integer()) {
            error = {"invalid_argument",
                     "prefix_cache_checkpoint_position must be an integer"};
            return false;
        }
        const bool is_zero =
            cp.is_number_unsigned() ? (cp.get<uint64_t>() == 0) : (cp.get<int64_t>() == 0);
        if (!is_zero) {
            error = {"invalid_argument",
                     "prefix_cache_checkpoint_position must be 0; prefix reuse is "
                     "resolved by the compute-side prefix cache"};
            return false;
        }
    }

    out.prefix_cache_save_hint = 0;
    if (request.contains("prefix_cache_save_hint")) {
        uint32_t hint = 0;
        if (!parse_stdio_uint32(request["prefix_cache_save_hint"], hint) ||
            (hint != 0u && hint >= out.input_ids.size())) {
            error = {"invalid_argument",
                     "prefix_cache_save_hint must be zero or a positive integer below the input length"};
            return false;
        }
        out.prefix_cache_save_hint = hint;
    }

    out.mm_payload_path.clear();
    if (request.contains("mm_payload_path") && !request["mm_payload_path"].is_null()) {
        if (!request["mm_payload_path"].is_string() ||
            request["mm_payload_path"].get_ref<const std::string&>().empty() ||
            request["mm_payload_path"].get_ref<const std::string&>().find('\0') != std::string::npos) {
            error = {"invalid_argument", "mm_payload_path must be a non-empty string"};
            return false;
        }
        out.mm_payload_path = request["mm_payload_path"].get<std::string>();
    }
    out.mrope_delta = 0;
    if (request.contains("mrope_delta") && !request["mrope_delta"].is_null()) {
        if (!parse_stdio_int32(request["mrope_delta"], out.mrope_delta)) {
            error = {"invalid_argument", "mrope_delta must be a 32-bit integer"};
            return false;
        }
    }

    const uint64_t input_len = static_cast<uint64_t>(out.input_ids.size());
    if (input_len > max_seq_len ||
        static_cast<uint64_t>(out.max_new_tokens) > max_seq_len - input_len) {
        error = {"invalid_argument", "input_ids + max_new_tokens exceeds max_seq_len"};
        return false;
    }

    if (!parse_stdio_sampling(request, out.sampling, error)) return false;
    if (!parse_stdio_thinking(request, out.max_new_tokens, vocab_size, out.thinking, error)) {
        return false;
    }
    if (!parse_stdio_post_thinking(request, out.sampling, out.thinking, out.post_thinking,
                                   error)) {
        return false;
    }

    if (!mtp_path) {
        if (request.contains("grammar") && !request["grammar"].is_boolean()) {
            error = {"invalid_argument", "grammar must be a boolean"};
            return false;
        }
        out.grammar = request.value("grammar", false);
        if (request.contains("grammar_after_reasoning") &&
            !request["grammar_after_reasoning"].is_boolean()) {
            error = {"invalid_argument", "grammar_after_reasoning must be a boolean"};
            return false;
        }
        out.grammar_delayed = request.value("grammar_after_reasoning", false);
        if (out.grammar_delayed && (!out.grammar || out.thinking.close_token < 0)) {
            error = {"invalid_argument", "delayed grammar requires a close token"};
            return false;
        }
        if (out.grammar && out.thinking.tokens > 0 && !out.grammar_delayed) {
            error = {"invalid_argument", "grammar with reasoning requires delayed grammar"};
            return false;
        }
        out.grammar_close_token = out.thinking.close_token;
    }
    return true;
}

inline bool parse_stdio_draft_masks_header(const nlohmann::json& request,
                                           std::size_t draft_count,
                                           uint32_t& valid_prefix) {
    if (!request.contains("valid_prefix") ||
        !parse_stdio_uint32(request["valid_prefix"], valid_prefix) ||
        !request.contains("bitmasks") || !request["bitmasks"].is_array()) {
        return false;
    }
    const std::size_t prefix = static_cast<std::size_t>(valid_prefix);
    return prefix <= draft_count && request["bitmasks"].size() == prefix + 1u;
}

inline bool parse_stdio_clef_span(const nlohmann::json& value,
                                  shelf::runtime::ClefSpan& out) {
    if (!value.is_array() || value.size() != 2u) return false;
    return parse_stdio_uint32(value[0], out.begin) && parse_stdio_uint32(value[1], out.end);
}

inline bool parse_stdio_clef_decide(const nlohmann::json& request,
                                    uint32_t max_prompt_tokens,
                                    std::size_t vocab_size,
                                    shelf::runtime::ClefDecideRequest& out,
                                    StdioParseError& error) {
    for (const auto& entry : request.items()) {
        const std::string& key = entry.key();
        if (key != "op" && key != "request_id" && key != "input_ids" &&
            key != "questions" && key != "prefix_cache_save_hint") {
            error = {"invalid_argument", "unknown clef_decide field: " + key};
            return false;
        }
    }
    if (!request.contains("input_ids") || !request["input_ids"].is_array() ||
        request["input_ids"].empty()) {
        error = {"invalid_argument", "input_ids must be a non-empty array"};
        return false;
    }
    const auto& raw_ids = request["input_ids"];
    const uint32_t limit = max_prompt_tokens == 0u || max_prompt_tokens > shelf::runtime::kClefMaxPromptTokens
        ? shelf::runtime::kClefMaxPromptTokens
        : max_prompt_tokens;
    if (raw_ids.size() > static_cast<std::size_t>(limit)) {
        error = {"context_length_exceeded", "input_ids exceeds clef max prompt tokens"};
        return false;
    }
    out.input_ids.clear();
    out.input_ids.reserve(raw_ids.size());
    for (const auto& item : raw_ids) {
        int32_t token_id = 0;
        if (!parse_stdio_int32(item, token_id)) {
            error = {"invalid_argument", "input_ids must contain integers"};
            return false;
        }
        if (token_id < 0 ||
            (vocab_size > 0u && static_cast<std::size_t>(token_id) >= vocab_size)) {
            error = {"invalid_argument", "input_ids token_id out of range"};
            return false;
        }
        out.input_ids.push_back(token_id);
    }

    out.prefix_cache_save_hint = 0u;
    if (request.contains("prefix_cache_save_hint")) {
        uint32_t hint = 0u;
        if (!parse_stdio_uint32(request["prefix_cache_save_hint"], hint) ||
            (hint != 0u && hint >= out.input_ids.size())) {
            error = {"invalid_argument",
                     "prefix_cache_save_hint must be zero or below input length"};
            return false;
        }
        out.prefix_cache_save_hint = hint;
    }

    if (!request.contains("questions") || !request["questions"].is_array() ||
        request["questions"].empty()) {
        error = {"invalid_argument", "questions must be a non-empty array"};
        return false;
    }
    const auto& raw_questions = request["questions"];
    if (raw_questions.size() > shelf::runtime::kClefMaxQuestions) {
        error = {"invalid_argument", "questions count exceeds maximum"};
        return false;
    }
    out.questions.clear();
    out.questions.reserve(raw_questions.size());
    uint64_t total_options = 0u;
    uint64_t total_lex_tokens = 0u;
    const uint32_t seq_len = static_cast<uint32_t>(out.input_ids.size());
    for (const auto& qobj : raw_questions) {
        if (!qobj.is_object()) {
            error = {"invalid_argument", "each question must be an object"};
            return false;
        }
        shelf::runtime::ClefQuestionSpec qs{};
        if (!qobj.contains("type_id") || !parse_stdio_uint32(qobj["type_id"], qs.type_id) ||
            qs.type_id >= shelf::runtime::kClefTypeCount) {
            error = {"invalid_argument", "question type_id must be 0, 1, or 2"};
            return false;
        }
        if (!qobj.contains("question_span") ||
            !parse_stdio_clef_span(qobj["question_span"], qs.question_span) ||
            qs.question_span.begin >= qs.question_span.end ||
            qs.question_span.end > seq_len) {
            error = {"invalid_argument", "invalid question_span"};
            return false;
        }
        if (!qobj.contains("option_spans") || !qobj["option_spans"].is_array() ||
            qobj["option_spans"].empty()) {
            error = {"invalid_argument", "option_spans must be a non-empty array"};
            return false;
        }
        if (qobj["option_spans"].size() > shelf::runtime::kClefMaxOptions - total_options) {
            error = {"invalid_argument", "total options exceeds maximum"};
            return false;
        }
        qs.option_spans.reserve(qobj["option_spans"].size());
        for (const auto& ospan_json : qobj["option_spans"]) {
            shelf::runtime::ClefSpan ospan{};
            if (!parse_stdio_clef_span(ospan_json, ospan) ||
                ospan.begin >= ospan.end || ospan.end > seq_len) {
                error = {"invalid_argument", "invalid option_span"};
                return false;
            }
            ++total_options;
            total_lex_tokens += static_cast<uint64_t>(ospan.end - ospan.begin);
            if (total_lex_tokens > shelf::runtime::kClefMaxLexTokens) {
                error = {"invalid_argument", "total option lexical tokens exceeds maximum"};
                return false;
            }
            qs.option_spans.push_back(ospan);
        }
        out.questions.push_back(std::move(qs));
    }
    return true;
}

}
