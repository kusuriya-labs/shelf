#pragma once

#include <shelf/models/mistral5/config.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <string>
#include <string_view>

namespace shelf::mistral5 {

inline bool valid_request_id(const nlohmann::json& id) {
    return id.is_number_unsigned() || (id.is_string() && !id.get_ref<const std::string&>().empty());
}

inline bool valid_generation_fields(const nlohmann::json& req) {
    for (const char* name : {"max_new_tokens", "top_k", "seed"}) {
        if (req.contains(name) && (!req.at(name).is_number_unsigned() ||
            (std::string_view(name) != "seed" && req.at(name).get<std::uint64_t>() > UINT32_MAX))) return false;
    }
    for (const char* name : {"temperature", "top_p", "min_p"}) {
        if (req.contains(name) && !req.at(name).is_number()) return false;
    }
    return (!req.contains("ignore_eos") || req.at("ignore_eos").is_boolean()) &&
           !req.contains("mtp_drafts") && !req.contains("dyn_k");
}

inline bool extract_serve_op(
    const nlohmann::json& req,
    std::string& op,
    std::string& error_message) {
    if (!req.is_object()) {
        error_message = "request requires an op string";
        return false;
    }
    if (req.contains("op")) {
        if (!req.at("op").is_string()) {
            error_message = "request requires an op string";
            return false;
        }
        op = req.at("op").get<std::string>();
        if (req.contains("type")) {
            if (!req.at("type").is_string() || req.at("type").get<std::string>() != op) {
                error_message = "conflicting op and type fields";
                return false;
            }
        }
        return true;
    }
    if (req.contains("type") && req.at("type").is_string() &&
        req.at("type").get<std::string>() == "reconfigure") {
        op = "reconfigure";
        return true;
    }
    error_message = "request requires an op string";
    return false;
}

struct ReconfigureRequest {
    std::int32_t mtp_drafts = 0;
    DynKMode dyn_k_mode = DynKMode::Auto;
};

inline bool parse_reconfigure_request(
    const nlohmann::json& req,
    bool mtp_loaded,
    std::uint32_t current_mtp_drafts,
    bool current_dyn_k,
    ReconfigureRequest& out,
    std::string& error_message) {
    if (!req.is_object()) {
        error_message = "reconfigure requires a json object";
        return false;
    }
    for (const auto& item : req.items()) {
        const std::string& key = item.key();
        if (key != "op" && key != "type" && key != "id" && key != "request_id" &&
            key != "mtp_drafts" && key != "dyn_k") {
            error_message = "unsupported reconfigure field: " + key;
            return false;
        }
    }
    if (!req.contains("mtp_drafts") && !req.contains("dyn_k")) {
        error_message = "reconfigure requires mtp_drafts or dyn_k";
        return false;
    }
    std::int32_t drafts = static_cast<std::int32_t>(current_mtp_drafts);
    if (req.contains("mtp_drafts")) {
        const auto& md = req.at("mtp_drafts");
        if (!md.is_number_integer() || md.get<std::uint64_t>() > kMistral5MaxMtpDepth) {
            error_message = "mtp_drafts must be an integer in 0..3";
            return false;
        }
        drafts = md.get<std::int32_t>();
    }
    if (drafts > 0 && !mtp_loaded) {
        error_message = "MTP weights are not loaded";
        return false;
    }
    DynKMode mode = current_dyn_k ? DynKMode::On : DynKMode::Off;
    if (req.contains("dyn_k")) {
        const auto& dk = req.at("dyn_k");
        if (dk.is_boolean()) {
            mode = dk.get<bool>() ? DynKMode::On : DynKMode::Off;
        } else if (dk.is_string()) {
            auto parsed = parse_dyn_k_mode(dk.get<std::string>());
            if (!parsed.ok()) {
                error_message = "dyn_k must be a boolean or auto|on|off";
                return false;
            }
            mode = parsed.value();
        } else {
            error_message = "dyn_k must be a boolean or auto|on|off";
            return false;
        }
    }
    if (!mtp_loaded && req.contains("dyn_k") && resolve_dyn_k_enabled(mode)) {
        error_message = "MTP weights are not loaded";
        return false;
    }
    out.mtp_drafts = drafts;
    out.dyn_k_mode = mode;
    return true;
}

}
