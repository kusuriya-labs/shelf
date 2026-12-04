#include <shelf/models/pipeline_stage_model.h>

#include <shelf/models/model_weights_factory.h>
#include <shelf/models/qwen35/runtime/pipeline_parallel.h>
#include <shelf/models/qwen35moe/weights/pipeline_stage_model.h>
#include <shelf/models/qwen4exp/weights/pipeline_stage_model.h>

namespace shelf::models {

namespace {

namespace q35r = shelf::qwen35::runtime;

}  // namespace

Result<shelf::runtime::PipelineStageModelBuilder> select_pipeline_stage_model(const std::string& model_dir) {
    const auto family = probe_model_dir(model_dir);
    if (!family.ok()) return family.status();
    if (family.value() == ModelFamily::Inkling2)
        return Status::unsupported("inkling2: pipeline parallel is not supported", __FILE__, __LINE__);
    if (family.value() == ModelFamily::HunyuanDense)
        return Status::unsupported("hunyuan_v1_dense: runtime path is not connected", __FILE__, __LINE__);
    if (family.value() == ModelFamily::Plamo3)
        return Status::unsupported("plamo3: runtime path is not connected", __FILE__, __LINE__);
    if (family.value() == ModelFamily::Qwen4Moe)
        return Status::unsupported("qwen4_moe FP8: pipeline parallel is not connected", __FILE__, __LINE__);
    if (family.value() == ModelFamily::Qwen4Exp)
        return &shelf::qwen4exp::build_pipeline_stage_model;
    if (family.value() == ModelFamily::Moe)
        return &shelf::qwen35moe::build_pipeline_stage_model;
    return &q35r::build_dense_pipeline_stage_model;
}

}  // namespace shelf::models
