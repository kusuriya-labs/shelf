#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/common/qwen_hybrid/stage_range.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>

#include <memory>
#include <string>

namespace shelf {
namespace models {
class PipelineStageModel;
}
namespace qwen35moe {

// Loads one pipeline stage of a Qwen3.5 MoE checkpoint and exposes it through the shared
// shelf::models::PipelineStageModel interface.
Result<std::unique_ptr<::shelf::models::PipelineStageModel>> build_pipeline_stage_model(
    const std::string& model_dir, const qwen_hybrid::PipelineStage& stage,
    gpu::GpuArena& arena, hipStream_t stream,
    const qwen_hybrid::HybridLoadOptions& load_options);

}  // namespace qwen35moe
}  // namespace shelf
