#pragma once

#include <shelf/core/status.h>
#include <shelf/models/common/qwen_hybrid/config.h>
#include <shelf/models/loaded_model.h>
#include <shelf/runtime/tp/tp_rank_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <memory>
#include <optional>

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
namespace moe {
class Qwen4MoeModel;
}  // namespace moe
}  // namespace qwen4
}  // namespace shelf

namespace shelf::models {

class TpRankModel : public shelf::runtime::TpRankModel {
public:
    using shelf::runtime::TpRankModel::TpRankModel;

    virtual const shelf::qwen35::Qwen35Model* dense_model() const { return nullptr; }
    virtual const shelf::qwen35::moe::Qwen35MoeModel* grouped_model() const { return nullptr; }
    virtual const shelf::qwen4::exp::Qwen4ExpModel* qwen4exp_model() const { return nullptr; }
    virtual const shelf::qwen4::moe::Qwen4MoeModel* qwen4moe_model() const { return nullptr; }
};

inline const TpRankModel* as_model_tp_rank(const shelf::runtime::TpRankModel* model) {
    return dynamic_cast<const TpRankModel*>(model);
}
const shelf::qwen_hybrid::QwenHybridConfig* rank_hybrid_config(
    const shelf::runtime::TpRankModel* model);

shelf::Status select_tp_rank_model(shelf::runtime::TpCoordinatorConfig& config);

class TpGroup final {
public:
    TpGroup(const TpGroup&) = delete;
    TpGroup& operator=(const TpGroup&) = delete;
    TpGroup(TpGroup&&) noexcept = default;
    TpGroup& operator=(TpGroup&&) noexcept = default;
    ~TpGroup() = default;

    static shelf::Result<TpGroup> create(
        const shelf::runtime::TpCoordinatorConfig& config);

    shelf::runtime::TpCoordinator& coordinator() noexcept { return *coordinator_; }
    const shelf::runtime::TpCoordinator& coordinator() const noexcept {
        return *coordinator_;
    }
    LoadedModel& model() noexcept { return model_.value(); }
    const LoadedModel& model() const noexcept { return model_.value(); }

private:
    TpGroup() = default;

    std::unique_ptr<shelf::runtime::TpCoordinator> coordinator_;
    std::optional<LoadedModel> model_;
};

}  // namespace shelf::models
