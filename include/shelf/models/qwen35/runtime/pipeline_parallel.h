#pragma once

#include <shelf/models/qwen35/weights/pipeline_stage_model.h>
#include <shelf/runtime/tp/pipeline_parallel.h>

namespace shelf::qwen35::runtime {

using ::shelf::runtime::PipelineParallelConfig;
using ::shelf::runtime::PipelineStageModelBuilder;
using ::shelf::runtime::PipelineStageRuntime;
using ::shelf::runtime::PipelineStageRuntimeConfig;

}  // namespace shelf::qwen35::runtime
