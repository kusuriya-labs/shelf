#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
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

}
