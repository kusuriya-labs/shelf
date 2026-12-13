#include <shelf/models/qwen4/clef/clef_head_config.h>

#include <nlohmann/json.hpp>

#include <filesystem>
#include <fstream>
#include <string>

namespace shelf::qwen4::clef {
namespace {

bool read_positive_u32(const nlohmann::json& obj, const char* key, std::uint32_t& out) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number_integer()) return false;
    const std::int64_t val = it->get<std::int64_t>();
    if (val <= 0 || val > static_cast<std::int64_t>(UINT32_MAX)) return false;
    out = static_cast<std::uint32_t>(val);
    return true;
}

}

bool has_clef_head_files(const std::string& model_dir) noexcept {
    if (model_dir.empty()) return false;
    std::error_code ec;
    const std::filesystem::path dir(model_dir);
    return std::filesystem::is_regular_file(dir / "joint_head.safetensors", ec) &&
           std::filesystem::is_regular_file(dir / "joint_head_config.json", ec);
}

Status validate_clef_head_config(const ClefHeadConfig& config) {
    if (config.hidden_size == 0u || config.width == 0u || config.heads == 0u ||
        config.feedforward == 0u || config.layers == 0u || config.routing_layers == 0u) {
        return Status::invalid_argument("clef head config dimensions must be positive",
                                        __FILE__, __LINE__);
    }
    if (config.hidden_size > 65536u || config.width > 16384u ||
        config.feedforward > 65536u || config.layers > 256u || config.routing_layers > 256u ||
        config.hidden_size % 16u || config.width % 16u || config.feedforward % 16u) {
        return Status::invalid_argument("unsupported clef head dimensions or GEMM alignment",
                                        __FILE__, __LINE__);
    }
    if ((config.width % config.heads) != 0u) {
        return Status::invalid_argument("clef head width must be divisible by heads",
                                        __FILE__, __LINE__);
    }
    const std::uint32_t hd = config.head_dim();
    if (hd == 0u || hd > 128u) {
        return Status::invalid_argument("clef head_dim out of supported range [1, 128]",
                                        __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<ClefHeadConfig> load_clef_head_config(const std::string& config_path) {
    std::ifstream file(config_path);
    if (!file.is_open()) {
        return Status::invalid_argument("failed to open joint_head_config.json",
                                        __FILE__, __LINE__);
    }
    nlohmann::json obj;
    try {
        file >> obj;
    } catch (const std::exception&) {
        return Status::invalid_argument("invalid JSON in joint_head_config.json",
                                        __FILE__, __LINE__);
    }
    if (!obj.is_object()) {
        return Status::invalid_argument("joint_head_config.json must be an object",
                                        __FILE__, __LINE__);
    }
    ClefHeadConfig cfg{};
    if (!read_positive_u32(obj, "hidden_size", cfg.hidden_size) ||
        !read_positive_u32(obj, "width", cfg.width) ||
        !read_positive_u32(obj, "heads", cfg.heads) ||
        !read_positive_u32(obj, "feedforward", cfg.feedforward) ||
        !read_positive_u32(obj, "layers", cfg.layers) ||
        !read_positive_u32(obj, "routing_layers", cfg.routing_layers)) {
        return Status::invalid_argument("missing or invalid fields in joint_head_config.json",
                                        __FILE__, __LINE__);
    }
    if (const auto it = obj.find("dropout"); it != obj.end()) {
        if (!it->is_number()) {
            return Status::invalid_argument("joint_head_config.json dropout must be numeric",
                                            __FILE__, __LINE__);
        }
        cfg.dropout = it->get<float>();
    }
    const Status st = validate_clef_head_config(cfg);
    if (!st.ok()) return st;
    return cfg;
}

Status validate_clef_decide_request(
    const ClefDecideRequest& request,
    std::uint32_t max_prompt_tokens,
    std::size_t vocab_size) {
    if (request.input_ids.empty()) {
        return Status::invalid_argument("input_ids must not be empty", __FILE__, __LINE__);
    }
    const std::uint32_t limit =
        max_prompt_tokens == 0u || max_prompt_tokens > kClefMaxPromptTokens
            ? kClefMaxPromptTokens : max_prompt_tokens;
    if (request.input_ids.size() > static_cast<std::size_t>(limit)) {
        return Status::out_of_range("input_ids exceeds clef max prompt tokens",
                                    __FILE__, __LINE__);
    }
    const std::uint32_t seq_len = static_cast<std::uint32_t>(request.input_ids.size());
    for (const std::int32_t token_id : request.input_ids) {
        if (token_id < 0 ||
            (vocab_size != 0u && static_cast<std::size_t>(token_id) >= vocab_size)) {
            return Status::invalid_argument("input_ids token_id out of range",
                                            __FILE__, __LINE__);
        }
    }
    if (request.prefix_cache_save_hint != 0u && request.prefix_cache_save_hint >= seq_len) {
        return Status::invalid_argument("prefix_cache_save_hint must be below input length",
                                        __FILE__, __LINE__);
    }
    if (request.questions.empty() || request.questions.size() > kClefMaxQuestions) {
        return Status::invalid_argument("questions count out of range [1, 64]",
                                        __FILE__, __LINE__);
    }
    std::uint64_t total_options = 0u;
    std::uint64_t total_lex_tokens = 0u;
    for (const ClefQuestionSpec& q : request.questions) {
        if (q.type_id >= kClefTypeCount) {
            return Status::invalid_argument("question type_id must be 0, 1, or 2",
                                            __FILE__, __LINE__);
        }
        if (q.question_span.begin >= q.question_span.end || q.question_span.end > seq_len) {
            return Status::invalid_argument("question_span out of range", __FILE__, __LINE__);
        }
        if (q.option_spans.empty()) {
            return Status::invalid_argument("option_spans must not be empty", __FILE__, __LINE__);
        }
        total_options += static_cast<std::uint64_t>(q.option_spans.size());
        if (total_options > kClefMaxOptions) {
            return Status::invalid_argument("total options exceeds maximum 512",
                                            __FILE__, __LINE__);
        }
        for (const ClefSpan& span : q.option_spans) {
            if (span.begin >= span.end || span.end > seq_len) {
                return Status::invalid_argument("option_span out of range", __FILE__, __LINE__);
            }
            total_lex_tokens += static_cast<std::uint64_t>(span.end - span.begin);
            if (total_lex_tokens > kClefMaxLexTokens) {
                return Status::invalid_argument("total lexical option tokens exceeds maximum 8192",
                                                __FILE__, __LINE__);
            }
        }
    }
    return Status::make_ok();
}

}
