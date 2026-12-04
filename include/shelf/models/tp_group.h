#pragma once

#include <shelf/core/status.h>
#include <shelf/models/loaded_model.h>
#include <shelf/runtime/tp/tensor_parallel.h>

#include <memory>
#include <optional>

namespace shelf {
namespace models {

// The connection-layer group that owns one loaded model and its TP coordinator. It lives
// apart from the family-facing TpRankModel interface so a family header does not pull in
// the concrete model types of every other family.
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

}  // namespace models
}  // namespace shelf
