#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/models/common/direct_ops.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace shelf::muse_glimmer {

class MuseGlimmerRunner final : public engine::IModelRunner {
 public:
    static Result<std::unique_ptr<MuseGlimmerRunner>> open(const engine::RunnerOpenConfig& cfg);

    ~MuseGlimmerRunner() override;

    const models::ModelRuntimeInfo& runtime_info() const noexcept override {
        return runtime_info_;
    }
    engine::RunnerCapabilities capabilities() const noexcept override;
    std::vector<state::StateSlotSpec> state_specs() const override { return {}; }

    Status bind_resources(state::OpaqueStatePool* state_pool,
                          engine::tp::P2pRingGroup* p2p_ring,
                          std::span<const int> devices) override;
    Status shutdown() noexcept override;

    Status forward_step(const engine::StepBatch& batch,
                        engine::StepOutput& output) override;
    Status commit_or_rollback(const engine::CommitPlan& plan) override;

 private:
    MuseGlimmerRunner() = default;

    Config config_{};
    models::ModelRuntimeInfo runtime_info_{};
    int device_id_ = 0;
    uint32_t max_seq_len_ = 0u;
    uint32_t max_batch_tokens_ = 0u;
    uint32_t max_seqs_ = 0u;

    std::unique_ptr<gpu::GpuArena> arena_;
    hipStream_t stream_ = nullptr;
    ModelWeights weights_{};
    std::unique_ptr<state::PagedKVPool> kv_pool_;
    models::DirectSlotTable slots_{};
    models::DirectLinearWorkspace linear_ws_{};

    std::vector<double> rope_thetas_;
    std::vector<uint32_t> layer_rope_idx_;
    gpu::Tensor rope_tables_;
    uint32_t rope_table_stride_ = 0u;

    gpu::Tensor ws_x_;
    gpu::Tensor ws_norm_;
    gpu::Tensor ws_q_;
    gpu::Tensor ws_k_;
    gpu::Tensor ws_v_;
    gpu::Tensor ws_gate_;
    gpu::Tensor ws_q_f32_;
    gpu::Tensor ws_k_f32_;
    gpu::Tensor ws_q_ready_;
    gpu::Tensor ws_k_ready_;
    gpu::Tensor ws_ctx_f32_;
    gpu::Tensor ws_gate_f32_;
    gpu::Tensor ws_gated_;
    gpu::Tensor ws_proj_;
    gpu::Tensor ws_ar_;
    gpu::Tensor ws_mlp_gate_;
    gpu::Tensor ws_mlp_up_;
    gpu::Tensor ws_mlp_prod_;
    gpu::Tensor ws_selected_;
    gpu::Tensor ws_final_norm_;
    gpu::Tensor ws_raw_logits_;
    gpu::Tensor ws_logits_;
    bool initialized_ = false;
};

Status register_muse_glimmer_runner(engine::ModelRegistry& registry);

}
