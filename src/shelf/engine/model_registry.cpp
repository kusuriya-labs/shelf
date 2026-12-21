#include <shelf/engine/model_registry.h>

#include <cctype>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <utility>

namespace shelf::engine {

namespace {

bool extract_json_string_field(
    std::string_view text,
    std::string_view key,
    std::string& out_value) {
    const std::string needle = "\"" + std::string(key) + "\"";
    std::size_t pos = 0u;
    while ((pos = text.find(needle, pos)) != std::string_view::npos) {
        pos += needle.size();
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
            ++pos;
        }
        if (pos >= text.size() || text[pos] != ':') {
            continue;
        }
        ++pos;
        while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos]))) {
            ++pos;
        }
        if (pos >= text.size() || text[pos] != '"') {
            continue;
        }
        ++pos;
        std::string value;
        while (pos < text.size()) {
            const char c = text[pos++];
            if (c == '\\' && pos < text.size()) {
                value.push_back(text[pos++]);
            } else if (c == '"') {
                out_value = std::move(value);
                return true;
            } else {
                value.push_back(c);
            }
        }
        return false;
    }
    return false;
}

Result<std::string> read_model_type_from_config(const std::string& model_dir) {
    namespace fs = std::filesystem;
    const fs::path cfg_path = fs::path(model_dir) / "config.json";
    std::ifstream ifs(cfg_path);
    if (!ifs.is_open()) {
        return Status::invalid_argument(
            "ModelRegistry: config.json not found in model_dir", __FILE__, __LINE__);
    }
    std::ostringstream oss;
    oss << ifs.rdbuf();
    const std::string text = oss.str();
    std::string model_type;
    if (extract_json_string_field(text, "model_type", model_type)) {
        return model_type;
    }
    return std::string();
}

}

ModelRegistry& ModelRegistry::instance() noexcept {
    static ModelRegistry registry;
    return registry;
}

Status ModelRegistry::register_model(ModelRegistration registration) {
    if (registration.key.empty()) {
        return Status::invalid_argument(
            "ModelRegistry: registration key must not be empty", __FILE__, __LINE__);
    }
    if (!registration.factory) {
        return Status::invalid_argument(
            "ModelRegistry: registration factory must not be null", __FILE__, __LINE__);
    }
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : entries_) {
        if (entry.key == registration.key) {
            return Status::invalid_state(
                "ModelRegistry: duplicate registration key", __FILE__, __LINE__);
        }
    }
    entries_.push_back(std::move(registration));
    return Status::make_ok();
}

bool ModelRegistry::has_key(std::string_view key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& entry : entries_) {
        if (entry.key == key) {
            return true;
        }
    }
    return false;
}

std::vector<std::string> ModelRegistry::registered_keys() const {
    std::lock_guard<std::mutex> lock(mutex_);
    std::vector<std::string> out;
    out.reserve(entries_.size());
    for (const auto& entry : entries_) {
        out.push_back(entry.key);
    }
    return out;
}

Result<std::string> ModelRegistry::resolve_key_for_model_dir(
    const std::string& model_dir) const {
    if (model_dir.empty()) {
        return Status::invalid_argument(
            "ModelRegistry: model_dir must not be empty", __FILE__, __LINE__);
    }
    std::vector<ModelRegistration> snapshot;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        snapshot = entries_;
    }

    for (const auto& entry : snapshot) {
        if (entry.dir_matcher && entry.dir_matcher(model_dir)) {
            return entry.key;
        }
    }

    auto mt_res = read_model_type_from_config(model_dir);
    if (!mt_res.ok()) {
        return mt_res.status();
    }
    const std::string& model_type = mt_res.value();
    if (!model_type.empty()) {
        for (const auto& entry : snapshot) {
            for (const auto& declared : entry.model_types) {
                if (declared == model_type) {
                    return entry.key;
                }
            }
        }
    }

    return Status::unsupported(
        "ModelRegistry: no registered runner matches model_dir", __FILE__, __LINE__);
}

Result<std::unique_ptr<IModelRunner>> ModelRegistry::create(
    std::string_view key,
    const RunnerOpenConfig& config) const {
    ModelRunnerFactoryFn factory;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& entry : entries_) {
            if (entry.key == key) {
                factory = entry.factory;
                break;
            }
        }
    }
    if (!factory) {
        return Status::unsupported(
            "ModelRegistry: requested runner key is not registered", __FILE__, __LINE__);
    }
    return factory(config);
}

Result<std::unique_ptr<IModelRunner>> ModelRegistry::create_for_model_dir(
    const std::string& model_dir,
    const RunnerOpenConfig& config) const {
    auto key_res = resolve_key_for_model_dir(model_dir);
    if (!key_res.ok()) {
        return key_res.status();
    }
    RunnerOpenConfig resolved_cfg = config;
    if (resolved_cfg.model_dir.empty()) {
        resolved_cfg.model_dir = model_dir;
    }
    return create(key_res.value(), resolved_cfg);
}

void ModelRegistry::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    entries_.clear();
}

}
