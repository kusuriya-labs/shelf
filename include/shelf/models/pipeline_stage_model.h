#pragma once

#include <shelf/core/status.h>
#include <shelf/runtime/tp/pipeline_stage_model.h>
#include <shelf/weights/model_load_options.h>

#include <memory>
#include <string>

namespace shelf {
namespace qwen35 {
class Qwen35Model;
namespace moe {
class Qwen35MoeModel;
}  // namespace moe
}  // namespace qwen35
namespace qwen4 {
namespace exp {
class Qwen4ExpModel;
}  // namespace exp
}  // namespace qwen4
}  // namespace shelf

namespace shelf::models {

class PipelineStageModel : public shelf::runtime::PipelineStageModel {
public:
    using shelf::runtime::PipelineStageModel::PipelineStageModel;

    virtual const shelf::qwen35::Qwen35Model* dense_model() const { return nullptr; }
    virtual const shelf::qwen35::moe::Qwen35MoeModel* grouped_model() const { return nullptr; }
    virtual const shelf::qwen4::exp::Qwen4ExpModel* qwen4exp_model() const { return nullptr; }
};

Result<shelf::runtime::PipelineStageModelBuilder> select_pipeline_stage_model(const std::string& model_dir);

}  // namespace shelf::models
