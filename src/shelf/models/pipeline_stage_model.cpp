#include <shelf/models/pipeline_stage_model.h>

#include <shelf/models/model_weights_factory.h>
#include <shelf/models/qwen35/weights/pipeline_stage_model.h>
#include <shelf/runtime/tp/pipeline_parallel.h>
#include <shelf/models/qwen35/moe/weights/pipeline_stage_model.h>
#include <shelf/models/qwen4/exp/pipeline_stage_model.h>

namespace shelf::models {

namespace {

namespace q35 = shelf::qwen35;

}  // namespace

Result<shelf::runtime::PipelineStageModelBuilder> select_pipeline_stage_model(const std::string& model_dir) {
    const auto classification_result = classify_model_dir(model_dir);
    if (!classification_result.ok()) return classification_result.status();
    const ModelClassification classification = classification_result.value();
    if (classification.architecture == ModelArchitecture::Inkling2)
        return Status::unsupported("inkling2: pipeline parallel is not supported", __FILE__, __LINE__);
    if (classification.architecture == ModelArchitecture::HunyuanDense)
        return Status::unsupported("hunyuan_v1_dense: runtime path is not connected", __FILE__, __LINE__);
    if (classification.architecture == ModelArchitecture::Plamo3)
        return Status::unsupported("plamo3: runtime path is not connected", __FILE__, __LINE__);
    if (classification.checkpoint == CheckpointContract::Qwen4Moe)
        return Status::unsupported("qwen4_moe FP8: pipeline parallel is not connected", __FILE__, __LINE__);
    if (classification.checkpoint == CheckpointContract::Qwen4Exp)
        return &shelf::qwen4::exp::build_pipeline_stage_model;
    if (classification.checkpoint == CheckpointContract::Qwen35Moe)
        return &shelf::qwen35::moe::build_pipeline_stage_model;
    return &::shelf::qwen35::build_pipeline_stage_model;
}

}  // namespace shelf::models
