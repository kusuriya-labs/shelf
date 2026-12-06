#include <shelf/models/tp_rank_model.h>
#include <shelf/models/tp_group.h>

#include <shelf/models/model_descriptor.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/moe/model/qwen35moe_model.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/qwen4/moe/model.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <cstdio>

namespace shelf::models {
namespace {

namespace q35r = shelf::runtime;

}

const shelf::qwen_hybrid::QwenHybridConfig* rank_hybrid_config(
    const shelf::runtime::TpRankModel* model) {
    const TpRankModel* concrete = as_model_tp_rank(model);
    if (concrete == nullptr) return nullptr;
    if (concrete->qwen4moe_model() != nullptr) return &concrete->qwen4moe_model()->text_config();
    if (concrete->qwen4exp_model() != nullptr) return &concrete->qwen4exp_model()->text_config();
    if (concrete->grouped_model() != nullptr) return &concrete->grouped_model()->text_config();
    if (concrete->dense_model() != nullptr) return &concrete->dense_model()->text_config();
    return nullptr;
}

Status select_tp_rank_model(q35r::TpCoordinatorConfig& config) {
    if (config.build_rank_model != nullptr) {
        return Status::invalid_argument("tp coordinator already has a rank model builder",
                                        __FILE__, __LINE__);
    }
    auto desc_res = find_model_descriptor(config.model_dir);
    if (!desc_res.ok()) {
        return Status::unsupported(desc_res.status().message().c_str(), __FILE__, __LINE__);
    }
    const ModelDescriptor* desc = desc_res.value();
    if (desc->select_tp_rank_builder == nullptr) {
        return Status::unsupported("tensor/expert parallel is not supported", __FILE__, __LINE__);
    }
    Status st = desc->select_tp_rank_builder(config.model_dir, config);
    if (!st.ok()) return st;
    std::fprintf(stderr, "TP_COMBINE_BACKEND=%s\n",
                 config.combine_backend == ::shelf::runtime::TpCombineBackend::StreamSignal
                     ? "stream-signal"
                     : "event");
    return Status::make_ok();
}

Result<TpGroup> TpGroup::create(const q35r::TpCoordinatorConfig& config_in) {
    q35r::TpCoordinatorConfig config = config_in;
    Status selected = select_tp_rank_model(config);
    if (!selected.ok()) return selected;

    auto coordinator_result = q35r::TpCoordinator::create(config);
    if (!coordinator_result.ok()) return coordinator_result.status();

    TpGroup group;
    group.coordinator_ = coordinator_result.release();
    const q35r::TpRankRuntime& rank0 = group.coordinator_->rank(0);
    const TpRankModel* model = as_model_tp_rank(rank0.rank_model());
    if (model == nullptr) {
        return Status::invalid_state("tp rank 0 built no model", __FILE__, __LINE__);
    }
    if (model->qwen4moe_model() == nullptr && model->qwen4exp_model() == nullptr &&
        model->grouped_model() == nullptr && model->dense_model() == nullptr) {
        return Status::invalid_state("tp rank 0's model names no family", __FILE__, __LINE__);
    }
    group.model_.emplace(LoadedModel::borrow_rank_model(*model));
    return group;
}

}
