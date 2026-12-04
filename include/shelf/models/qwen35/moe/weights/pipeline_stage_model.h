#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/runtime/parallel/stage_range.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/runtime/tp/pipeline_stage_model.h>

#include <memory>
#include <string>

namespace shelf {
namespace models {
class PipelineStageModel;
}
namespace qwen35 {
namespace moe {

// Loads one pipeline stage of a Qwen3.5 MoE checkpoint and exposes it through the shared
// ::shelf::models::PipelineStageModel interface.
Result<std::unique_ptr<::shelf::runtime::PipelineStageModel>> build_pipeline_stage_model(
    const std::string& model_dir, const ::shelf::runtime::PipelineStage& stage,
    gpu::GpuArena& arena, hipStream_t stream,
    const ::shelf::weights::ModelLoadOptions& load_options);

}  // namespace moe
}  // namespace qwen35
}  // namespace shelf
