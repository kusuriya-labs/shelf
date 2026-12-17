#pragma once
#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/hunyuan_dense/weights/model_weights.h>
#include <shelf/models/inkling2/executor.h>
#include <shelf/models/plamo3/weights/model_weights.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/models/qwen35/moe/weights/qwen35moe_model_load.h>

#include <hip/hip_runtime.h>

#include <cstdint>
#include <string>
#include <variant>

namespace shelf::models {

// The checkpoint's architecture, independent of its FFN and of the physical encoding.
enum class ModelArchitecture : std::uint8_t {
    Qwen35,
    Qwen4,
    Plamo3,
    HunyuanDense,
    Inkling2,
    Mistral5,
};

// How the layer's FFN is built. Resolved from the loaded structure (`num_experts`), never
// from the checkpoint identity.
enum class FfnKind : std::uint8_t {
    Dense,
    Moe,
};

// Which checkpoint contract names the tensors. It selects a loader, not a code path in
// the runtime, and it says nothing about the weight encoding.
enum class CheckpointContract : std::uint8_t {
    Qwen35Dense,
    Qwen35Moe,
    Qwen4Exp,
    Qwen4Moe,
    Plamo3,
    HunyuanDense,
    Inkling2,
    Mistral5,
};

struct ModelClassification {
    ModelArchitecture architecture = ModelArchitecture::Qwen35;
    FfnKind ffn = FfnKind::Dense;
    CheckpointContract checkpoint = CheckpointContract::Qwen35Dense;
};

// The four Qwen-era values stay as one coarse label for existing callers and for the
// public `LoadedModel::family()` API. New code uses the three axes above.
enum class ModelFamily : std::uint8_t {
    Dense,
    Moe,
    Qwen4Exp,
    Qwen4Moe,
    Plamo3,
    HunyuanDense,
    Inkling2,
    Mistral5,
};

using LoadedModelWeights = std::variant<
    shelf::qwen35::Qwen35ModelWeights,
    shelf::qwen35::moe::Qwen35MoeModelWeights,
    shelf::plamo3::ModelWeights,
    shelf::hunyuan_dense::ModelWeights,
    shelf::inkling2::ModelWeights>;

ModelFamily model_family(const LoadedModelWeights& loaded) noexcept;

// The coarse label derived from the separated axes.
ModelFamily family_of(const ModelClassification& classification) noexcept;

// Selects the checkpoint architecture and contract from its config. The FFN kind follows
// the loaded structure, so this only reports what the checkpoint declares.
Result<ModelClassification> classify_model_dir(const std::string& model_dir);

// Selects the checkpoint family from its config. Kept for the existing callers.
Result<ModelFamily> probe_model_dir(const std::string& model_dir);

// Reads config.json, loads with that family's loader, and runs that family's validation.
// A dense checkpoint is rejected by the MoE loader and an MoE checkpoint by the dense
// loader, so the probe cannot silently pick the wrong path. The options are the dense
// ones; a pipeline stage is rejected for a model with grouped experts instead of being
// ignored. This module does not decide how a model runs on the GPU.
Result<LoadedModelWeights> load_model_weights(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const shelf::qwen35::Qwen35LoadOptions& options = {});

}  // namespace shelf::models
