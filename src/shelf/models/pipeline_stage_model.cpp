#include <shelf/models/pipeline_stage_model.h>

#include <shelf/models/model_descriptor.h>
#include <shelf/runtime/tp/pipeline_parallel.h>

namespace shelf::models {

Result<shelf::runtime::PipelineStageModelBuilder> select_pipeline_stage_model(
    const std::string& model_dir) {
    auto desc_res = find_model_descriptor(model_dir);
    if (!desc_res.ok()) {
        return Status::unsupported(desc_res.status().message().c_str(), __FILE__, __LINE__);
    }
    const ModelDescriptor* desc = desc_res.value();
    if (desc->select_pipeline_stage_builder == nullptr) {
        return Status::unsupported("pipeline parallel is not supported", __FILE__, __LINE__);
    }
    return desc->select_pipeline_stage_builder(model_dir);
}

}
