#pragma once

#include <shelf/core/status.h>
#include <shelf/engine/model_runner.h>

#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace shelf::engine {

using ModelRunnerFactoryFn =
    std::function<Result<std::unique_ptr<IModelRunner>>(const RunnerOpenConfig&)>;

using ModelDirMatchFn = std::function<bool(const std::string&)>;

struct ModelRegistration {
    std::string key;
    std::vector<std::string> model_types;
    ModelRunnerFactoryFn factory;
    ModelDirMatchFn dir_matcher;
};

class ModelRegistry {
 public:
    ModelRegistry() = default;

    static ModelRegistry& instance() noexcept;

    Status register_model(ModelRegistration registration);
    bool has_key(std::string_view key) const;
    std::vector<std::string> registered_keys() const;

    Result<std::string> resolve_key_for_model_dir(const std::string& model_dir) const;

    Result<std::unique_ptr<IModelRunner>> create(
        std::string_view key,
        const RunnerOpenConfig& config) const;

    Result<std::unique_ptr<IModelRunner>> create_for_model_dir(
        const std::string& model_dir,
        const RunnerOpenConfig& config) const;

    void clear();

 private:
    mutable std::mutex mutex_;
    std::vector<ModelRegistration> entries_;
};

}
