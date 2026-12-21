#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/models/common/direct_ops.h>
#include <shelf/models/plamo3/kernels/megakernel.h>
#include <shelf/models/plamo3/model/config.h>
#include <shelf/models/plamo3/weights/model_weights.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace shelf::plamo3 {

class Plamo3Runner final : public engine::IModelRunner {
 public:
    static Result<std::unique_ptr<Plamo3Runner>> open(const engine::RunnerOpenConfig& cfg);

    ~Plamo3Runner() override;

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
    Plamo3Runner() = default;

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

    gpu::Tensor rope_local_inv_freq_;
    gpu::Tensor rope_full_inv_freq_;
    float full_rope_scale_ = 1.0f;
    bool exl3_2b_ = false;

    bool megakernel_ready_ = false;
    kernel::Plamo3MegakernelArgs megakernel_args_{};
    gpu::Tensor dev_weight_slots_;
    gpu::Tensor dev_param_slots_;

    gpu::Tensor ws_x_;
    gpu::Tensor ws_norm_;
    gpu::Tensor ws_qkv_;
    gpu::Tensor ws_kv_raw_;
    gpu::Tensor ws_q_;
    gpu::Tensor ws_k_;
    gpu::Tensor ws_v_;
    gpu::Tensor ws_qn_;
    gpu::Tensor ws_kn_;
    gpu::Tensor ws_qr_;
    gpu::Tensor ws_kr_;
    gpu::Tensor ws_ctx_;
    gpu::Tensor ws_proj_;
    gpu::Tensor ws_post_norm_;
    gpu::Tensor ws_ar_;
    gpu::Tensor ws_gate_up_;
    gpu::Tensor ws_gate_;
    gpu::Tensor ws_up_;
    gpu::Tensor ws_silu_f32_;
    gpu::Tensor ws_silu_bf16_;
    gpu::Tensor ws_prod_;
    gpu::Tensor ws_selected_;
    gpu::Tensor ws_final_norm_;
    gpu::Tensor ws_logits_bf16_;
    gpu::Tensor ws_logits_;
    bool initialized_ = false;
};

Status register_plamo3_runner(engine::ModelRegistry& registry);

}
