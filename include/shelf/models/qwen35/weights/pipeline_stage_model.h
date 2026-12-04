#pragma once

#include <shelf/runtime/tp/pipeline_parallel.h>
#include <shelf/weights/model_load_options.h>

#include <string>

namespace shelf::qwen35::runtime {

using ::shelf::runtime::PipelineStageRuntimeConfig;

::shelf::Result<std::unique_ptr<::shelf::runtime::PipelineStageModel>>
build_dense_pipeline_stage_model(
    const std::string& model_dir, const ::shelf::runtime::PipelineStage& stage,
    gpu::GpuArena& arena, hipStream_t stream,
    const ::shelf::weights::ModelLoadOptions& load_options);

}  // namespace shelf::qwen35::runtime
