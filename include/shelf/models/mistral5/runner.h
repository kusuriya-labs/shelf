#pragma once

#include <shelf/core/status.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/models/mistral5/backend.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace shelf::mistral5 {

class Mistral5Runner final : public engine::IModelRunner {
 public:
    static Result<std::unique_ptr<Mistral5Runner>> create(
        const engine::RunnerOpenConfig& config);

    ~Mistral5Runner() noexcept override;

    const models::ModelRuntimeInfo& runtime_info() const noexcept override {
        return runtime_info_;
    }
    engine::RunnerCapabilities capabilities() const noexcept override {
        return capabilities_;
    }
    std::vector<state::StateSlotSpec> state_specs() const override {
        return {};
    }

    Status bind_resources(
        state::OpaqueStatePool* state_pool,
        engine::tp::P2pRingGroup* p2p_ring,
        std::span<const int> devices) override;
    Status shutdown() noexcept override;

    Status forward_step(
        const engine::StepBatch& batch,
        engine::StepOutput& output) override;

    Executor* executor() noexcept { return executor_.get(); }
    const Executor* executor() const noexcept { return executor_.get(); }

 private:
    struct SlotMapping {
        std::uint32_t exec_slot = 0u;
        std::uint64_t sample_index = 0u;
        bool prefilled = false;
    };

    Mistral5Runner() = default;

    std::unique_ptr<Executor> executor_;
    models::ModelRuntimeInfo runtime_info_{};
    engine::RunnerCapabilities capabilities_{};
    std::unordered_map<std::uint32_t, SlotMapping> slot_map_;
    bool shut_down_ = false;
};

Status register_mistral5_runner(engine::ModelRegistry& registry);

}
