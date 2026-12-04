#pragma once

#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/looped_adapter_types.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/config.h>

#include <cstdint>
#include <string>
#include <utility>

namespace shelf {
namespace qwen4 {
namespace exp {

// The looped adapter (alesha_v3 mid-layer loop) is a Qwen4Exp checkpoint feature. Its
// value types are shared with the Qwen4 layer lowering; only the checkpoint loader is
// specific to this family.
using LoopedLoraPair = ::shelf::qwen4::LoopedLoraPair;
using LoopedF32Matrix = ::shelf::qwen4::LoopedF32Matrix;
using LoopedRouterLora = ::shelf::qwen4::LoopedRouterLora;
using Qwen4ExpLoopedAdapterMetadata = ::shelf::qwen4::Qwen4LoopedAdapterMetadata;
using Qwen4ExpLoopedLayerLoraWeights = ::shelf::qwen4::Qwen4LoopedLayerLoraWeights;
using Qwen4ExpLoopedCoreStepWeights = ::shelf::qwen4::Qwen4LoopedCoreStepWeights;
using Qwen4ExpLoopedAdapterWeights = ::shelf::qwen4::Qwen4LoopedAdapterWeights;

Result<std::pair<std::string, std::string>> resolve_looped_adapter_files(
    const std::string& path);

Result<Qwen4ExpLoopedAdapterMetadata> read_looped_adapter_metadata(
    const std::string& json_path);

Result<Qwen4ExpLoopedAdapterWeights> load_looped_adapter_weights(
    const std::string& adapter_path,
    const Qwen4TextConfig& model_config,
    const std::string& model_dir,
    std::uint32_t loop_depth,
    gpu::GpuArena& arena,
    hipStream_t stream);

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
