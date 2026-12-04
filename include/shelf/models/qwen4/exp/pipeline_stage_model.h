#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/runtime/tp/pipeline_parallel.h>
#include <shelf/weights/model_load_options.h>

#include <memory>
#include <string>

namespace shelf {
namespace qwen4 {
namespace exp {

Result<std::unique_ptr<::shelf::runtime::PipelineStageModel>> build_pipeline_stage_model(
    const std::string& model_dir, const ::shelf::runtime::PipelineStage& stage,
    gpu::GpuArena& arena, hipStream_t stream,
    const ::shelf::weights::ModelLoadOptions& load_options);

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
