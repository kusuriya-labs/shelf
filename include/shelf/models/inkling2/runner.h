#pragma once

#include <shelf/core/gpu/scoped_device.h>
#include <shelf/core/memory/arena.h>
#include <shelf/core/status.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/models/inkling2/checkpoint.h>
#include <shelf/models/inkling2/executor.h>

#include <memory>
#include <vector>

namespace shelf::inkling2 {

class Inkling2Runner final : public engine::IModelRunner {
 public:
    static Result<std::unique_ptr<Inkling2Runner>> create(
        const engine::RunnerOpenConfig& config);

    ~Inkling2Runner() noexcept override;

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

 private:
    Inkling2Runner(
        gpu::ScopedDevice device,
        gpu::GpuArena arena,
        Config config,
        Executor executor);

    gpu::ScopedDevice device_;
    gpu::GpuArena arena_;
    Config config_;
    Executor executor_;
    models::ModelRuntimeInfo runtime_info_{};
    engine::RunnerCapabilities capabilities_{};
    std::uint32_t active_slot_ = 0xFFFFFFFFu;
    bool shut_down_ = false;
};

Status register_inkling2_runner(engine::ModelRegistry& registry);

}
