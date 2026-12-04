#include <shelf/models/common/model_identity.h>

#include <fstream>
#include <nlohmann/json.hpp>

namespace shelf {
namespace models {
namespace {

struct ModelIdentity {
    const char* model_type;
    // What this identity declares about the FFN of the model. It is only used to reject a
    // reader, never to choose one: the FFN kind of a loaded model stays decided by its
    // structure, which is the part that can be checked against the weight set.
    bool declares_routed_experts;
};

constexpr ModelIdentity kModelIdentities[] = {
    {"qwen3_5", false},
    {"qwen3_5_text", false},
    {"qwen3_5_qsa", false},
    {"qwen3_5_moe", true},
    {"qwen3_5_moe_text", true},
    {"qwen4_exp", true},
    {"qwen4_exp_text", true},
    {"qwen4_moe", true},
    {"qwen4_moe_text", true},
    {"qwen4_moe_vision", true},
};

const ModelIdentity* find_model_identity(const std::string& model_type) {
    for (const auto& identity : kModelIdentities) {
        if (identity.model_type == model_type) return &identity;
    }
    return nullptr;
}

}  // namespace

const std::vector<std::string>& supported_model_identities() {
    static const std::vector<std::string> supported = [] {
        std::vector<std::string> names;
        for (const auto& identity : kModelIdentities) names.emplace_back(identity.model_type);
        return names;
    }();
    return supported;
}

bool identity_declares_routed_experts(const std::string& model_type,
                                      const std::string& text_model_type) {
    for (const std::string& candidate : {model_type, text_model_type}) {
        const ModelIdentity* found = find_model_identity(candidate);
        if (found != nullptr && found->declares_routed_experts) return true;
    }
    return false;
}

Status gate_model_identity(const DeclaredIdentity& identity, const char* who) {
    if (identity.model_type.empty()) {
        return Status::unsupported(
            (std::string(who) +
             ": config.json declares no model identity (model_type)").c_str(),
            __FILE__, __LINE__);
    }
    if (find_model_identity(identity.model_type) != nullptr) return Status::make_ok();
    std::string msg =
        std::string(who) + ": unsupported model identity model_type='" +
        identity.model_type + "'";
    if (!identity.text_model_type.empty())
        msg += " text_config.model_type='" + identity.text_model_type + "'";
    if (!identity.architectures.empty()) {
        msg += " architectures=" + identity.architectures[0];
        if (identity.architectures.size() > 1) msg += "...";
    }
    msg += " (this build implements";
    for (const auto& known : kModelIdentities) msg += std::string(" ") + known.model_type;
    msg += ")";
    return Status::unsupported(msg.c_str(), __FILE__, __LINE__);
}

Status check_config_identity(const std::string& model_dir) {
    std::ifstream f(model_dir + "/config.json");
    if (!f.is_open()) {
        return Status::invalid_argument(
            "check_config_identity: cannot open config.json", __FILE__, __LINE__);
    }
    nlohmann::json root;
    try {
        f >> root;
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(
            (std::string("check_config_identity: bad config.json: ") + e.what()).c_str(),
            __FILE__, __LINE__);
    }
    if (!root.is_object()) {
        return Status::invalid_argument(
            "check_config_identity: config.json is not an object", __FILE__, __LINE__);
    }
    DeclaredIdentity identity;
    if (root.contains("model_type") && root["model_type"].is_string())
        identity.model_type = root["model_type"].get<std::string>();
    if (root.contains("text_config") && root["text_config"].is_object()) {
        const nlohmann::json& t = root["text_config"];
        if (t.contains("model_type") && t["model_type"].is_string())
            identity.text_model_type = t["model_type"].get<std::string>();
    }
    if (root.contains("architectures") && root["architectures"].is_array()) {
        for (const auto& a : root["architectures"]) {
            if (a.is_string()) identity.architectures.push_back(a.get<std::string>());
        }
    }
    identity.declares_routed_experts =
        identity_declares_routed_experts(identity.model_type, identity.text_model_type);
    return gate_model_identity(identity, "check_config_identity");
}

}  // namespace models
}  // namespace shelf
