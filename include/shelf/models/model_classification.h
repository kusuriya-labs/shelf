#pragma once

#include <shelf/core/status.h>

#include <cstdint>
#include <string>

namespace shelf::models {

enum class ModelArchitecture : std::uint8_t {
    Qwen35,
    Qwen4,
    Plamo3,
    HunyuanDense,
    Inkling2,
    Mistral5,
    MuseGlimmer,
};

enum class FfnKind : std::uint8_t {
    Dense,
    Moe,
};

enum class CheckpointContract : std::uint8_t {
    Qwen35Dense,
    Qwen4Exp,
    Qwen4Moe,
    Plamo3,
    HunyuanDense,
    Inkling2,
    Mistral5,
    MuseGlimmer,
};

struct ModelClassification {
    ModelArchitecture architecture = ModelArchitecture::Qwen35;
    FfnKind ffn = FfnKind::Dense;
    CheckpointContract checkpoint = CheckpointContract::Qwen35Dense;
};

enum class ModelFamily : std::uint8_t {
    Dense,
    Qwen4Exp,
    Qwen4Moe,
    Plamo3,
    HunyuanDense,
    Inkling2,
    Mistral5,
    MuseGlimmer,
};

ModelFamily family_of(const ModelClassification& classification) noexcept;

inline constexpr bool is_legacy_graph_architecture(ModelArchitecture arch) noexcept {
    return arch == ModelArchitecture::Qwen35 ||
           arch == ModelArchitecture::Qwen4 ||
           arch == ModelArchitecture::Plamo3 ||
           arch == ModelArchitecture::HunyuanDense ||
           arch == ModelArchitecture::MuseGlimmer;
}

Result<ModelClassification> classify_model_dir(const std::string& model_dir);

Result<ModelFamily> probe_model_dir(const std::string& model_dir);

}
