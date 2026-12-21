#pragma once

#include <shelf/core/status.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/models/hy4_flash/generate.h>

#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace shelf::hy4 {

struct Hy4RunnerOpenExt {
    std::string engram_dir;
    std::string draft_dir;
    Owners owners{};
    int host_experts = 0;
    bool moe_cpu = false;
    int draft_tokens = 0;
    bool adaptive = false;
    int prefill_chunk = 1024;
};

class Hy4Runner final : public engine::IModelRunner {
 public:
    static Result<std::unique_ptr<Hy4Runner>> create(const engine::RunnerOpenConfig& config);

    ~Hy4Runner() noexcept override;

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
    Hy4Runner() = default;

    std::unique_ptr<Checkpoint> checkpoint_;
    std::unique_ptr<Residency> residency_;
    std::unique_ptr<Hy4BatchSession> session_;
    models::ModelRuntimeInfo runtime_info_{};
    engine::RunnerCapabilities capabilities_{};
    std::unordered_map<std::uint32_t, int> slot_to_req_;
    std::unordered_map<int, std::int32_t> latest_emitted_;
    int next_req_id_ = 1;
    int chunk_size_ = 1024;
    bool shut_down_ = false;
};

Status register_hy4_runner(engine::ModelRegistry& registry);

}
