#pragma once

#include <shelf/core/status.h>
#include <shelf/models/model_runtime_info.h>
#include <shelf/runtime/tp/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <memory>
#include <optional>

namespace shelf {
namespace qwen35 {
class Qwen35Model;
}  // namespace qwen35
namespace qwen4 {
namespace exp {
class Qwen4ExpModel;
}  // namespace exp
namespace moe {
class Qwen4MoeModel;
}  // namespace moe
}  // namespace qwen4
namespace muse_glimmer {
struct MuseGlimmerModel;
}
}  // namespace shelf

namespace shelf::models {

class TpRankModel : public shelf::runtime::TpRankModel {
public:
    using shelf::runtime::TpRankModel::TpRankModel;

    virtual const shelf::qwen35::Qwen35Model* dense_model() const { return nullptr; }
    virtual const shelf::qwen4::exp::Qwen4ExpModel* qwen4exp_model() const { return nullptr; }
    virtual const shelf::qwen4::moe::Qwen4MoeModel* qwen4moe_model() const { return nullptr; }
    virtual const shelf::muse_glimmer::MuseGlimmerModel* muse_glimmer_model() const { return nullptr; }
};

inline const TpRankModel* as_model_tp_rank(const shelf::runtime::TpRankModel* model) {
    return dynamic_cast<const TpRankModel*>(model);
}
std::optional<ModelRuntimeInfo> rank_runtime_info(
    const shelf::runtime::TpRankModel* model);

shelf::Status select_tp_rank_model(shelf::runtime::TpCoordinatorConfig& config);

}  // namespace shelf::models
