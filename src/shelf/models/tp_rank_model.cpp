#include <shelf/models/tp_rank_model.h>
#include <shelf/models/tp_group.h>

#include <shelf/models/model_weights_factory.h>
#include <shelf/models/qwen35/weights/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/models/qwen35/moe/weights/tp_rank_model.h>
#include <shelf/models/qwen4/exp/tp_rank_model.h>
#include <shelf/models/qwen4/moe/tp_rank_model.h>

#include <cstdio>
#include <memory>

namespace shelf::models {

namespace {

namespace q35r = shelf::runtime;

}  // namespace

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
    auto classification_result = classify_model_dir(config.model_dir);
    if (!classification_result.ok()) return classification_result.status();
    const ModelClassification classification = classification_result.value();
    if (classification.architecture == ModelArchitecture::Inkling2)
        return Status::unsupported("inkling2: tensor/expert parallel is not supported", __FILE__, __LINE__);
    config.combine_backend =
        (classification.checkpoint == CheckpointContract::Qwen35Dense ||
         classification.checkpoint == CheckpointContract::Qwen4Exp)
            ? ::shelf::runtime::TpCombineBackend::StreamSignal
            : ::shelf::runtime::TpCombineBackend::Event;
    std::fprintf(stderr, "TP_COMBINE_BACKEND=%s\n",
                 config.combine_backend == ::shelf::runtime::TpCombineBackend::StreamSignal
                     ? "stream-signal"
                     : "event");
    if (classification.architecture == ModelArchitecture::HunyuanDense)
        return Status::unsupported("hunyuan_v1_dense: runtime path is not connected", __FILE__, __LINE__);
    if (classification.architecture == ModelArchitecture::Plamo3)
        return Status::unsupported("plamo3: runtime path is not connected", __FILE__, __LINE__);
    if (classification.checkpoint == CheckpointContract::Qwen4Exp) {
        config.build_rank_model = &shelf::qwen4::exp::build_qwen4exp_tp_rank_model;
        config.prefetch_rank_model = &shelf::qwen4::exp::prefetch_ple_table;
        config.release_rank_model = &shelf::qwen4::exp::release_prefetched_ple_table;
        return Status::make_ok();
    }
    if (classification.checkpoint == CheckpointContract::Qwen4Moe) {
        config.build_rank_model = &shelf::qwen4::moe::build_qwen4moe_tp_rank_model;
        config.prefetch_rank_model = &shelf::qwen4::moe::prefetch_ple_table;
        config.release_rank_model = &shelf::qwen4::moe::release_prefetched_ple_table;
        return Status::make_ok();
    }
    config.build_rank_model = classification.ffn == FfnKind::Moe
        ? &shelf::qwen35::moe::build_tp_rank_model
        : &shelf::qwen35::build_tp_rank_model;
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
    if (const auto* q4m = model->qwen4moe_model()) {
        group.model_.emplace(LoadedModel::borrow(*q4m));
    } else if (const auto* q4 = model->qwen4exp_model()) {
        group.model_.emplace(LoadedModel::borrow(*q4));
    } else if (const auto* grouped = model->grouped_model()) {
        group.model_.emplace(LoadedModel::borrow(*grouped));
    } else if (const auto* dense = model->dense_model()) {
        group.model_.emplace(LoadedModel::borrow(*dense));
    } else {
        return Status::invalid_state("tp rank 0's model names no family", __FILE__, __LINE__);
    }
    return group;
}

}  // namespace shelf::models
