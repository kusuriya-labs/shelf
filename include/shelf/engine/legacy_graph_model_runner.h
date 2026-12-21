#pragma once

#include <shelf/core/status.h>
#include <shelf/engine/compute_session.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace shelf::engine {

class LegacyGraphModelRunner final : public IModelRunner {
 public:
    static Result<std::unique_ptr<LegacyGraphModelRunner>> create(
        const RunnerOpenConfig& config);
    static Result<std::unique_ptr<LegacyGraphModelRunner>> create_from_compute_config(
        const ComputeConfig& config);

    ~LegacyGraphModelRunner() noexcept override;

    const models::ModelRuntimeInfo& runtime_info() const noexcept override {
        return runtime_info_;
    }
    RunnerCapabilities capabilities() const noexcept override {
        return capabilities_;
    }
    std::vector<state::StateSlotSpec> state_specs() const override {
        return {};
    }

    Status bind_resources(
        state::OpaqueStatePool* state_pool,
        tp::P2pRingGroup* p2p_ring,
        std::span<const int> devices) override;
    Status shutdown() noexcept override;

    Status forward_step(
        const StepBatch& batch,
        StepOutput& output) override;

    ComputeSession* session() noexcept { return session_.get(); }
    const ComputeSession* session() const noexcept { return session_.get(); }

 private:
    LegacyGraphModelRunner() = default;

    std::unique_ptr<ComputeSession> session_;
    models::ModelRuntimeInfo runtime_info_{};
    RunnerCapabilities capabilities_{};
    std::unordered_map<std::uint32_t, std::uint64_t> slot_to_request_;
    bool bound_ = false;
    bool shutdown_ = false;
};

Status register_standard_legacy_runners(ModelRegistry& registry);
Status register_all_runners(ModelRegistry& registry);

}
