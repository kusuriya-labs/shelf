#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/inference/state/opaque_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/models/common/direct_ops.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/state/gdn_slot_view.h>

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf::qwen35 {

inline constexpr uint32_t kQwen35GdnConvChannelId = 0u;
inline constexpr uint32_t kQwen35GdnRecurrentChannelId = 1u;

class Qwen35Runner final : public engine::IModelRunner {
 public:
    static Result<std::unique_ptr<Qwen35Runner>> open(const engine::RunnerOpenConfig& cfg);

    ~Qwen35Runner() override;

    const models::ModelRuntimeInfo& runtime_info() const noexcept override {
        return runtime_info_;
    }
    engine::RunnerCapabilities capabilities() const noexcept override;
    std::vector<state::StateSlotSpec> state_specs() const override;

    Status bind_resources(state::OpaqueStatePool* state_pool,
                          engine::tp::P2pRingGroup* p2p_ring,
                          std::span<const int> devices) override;
    Status shutdown() noexcept override;

    Status forward_step(const engine::StepBatch& batch,
                        engine::StepOutput& output) override;
    Status draft_propose(const engine::StepBatch& batch,
                         uint32_t num_draft_tokens,
                         int32_t* out_draft_tokens_host) override;
    Status commit_or_rollback(const engine::CommitPlan& plan) override;
    Status export_slot_state(uint32_t slot_id,
                             std::vector<uint8_t>& out_blob) override;
    Status import_slot_state(uint32_t slot_id,
                             std::span<const uint8_t> blob) override;

    void set_target_hidden_taps(std::span<const uint32_t> layers,
                                std::span<bf16_t* const> dst_buffers);

 private:
    Qwen35Runner() = default;

    Status ensure_slot_states(const engine::StepBatch& batch);
    Status run_gated_attention_layer(const Qwen35LayerWeights& layer, uint32_t attn_idx,
                                     uint32_t rows, bool is_decode_only, const bf16_t* x_in,
                                     bf16_t* x_out);
    Status run_gdn_layer(const Qwen35LayerWeights& layer, uint32_t gdn_idx, uint32_t rows,
                         uint32_t num_reqs, const bf16_t* x_in, bf16_t* x_out);
    Status run_dense_ffn(const Qwen35LayerWeights& layer, uint32_t rows, const bf16_t* x_in,
                         bf16_t* x_out);

    Qwen35TextConfig config_{};
    models::ModelRuntimeInfo runtime_info_{};
    GdnSlotLayout gdn_layout_{};
    int device_id_ = 0;
    uint32_t max_seq_len_ = 0u;
    uint32_t max_batch_tokens_ = 0u;
    uint32_t max_seqs_ = 0u;
    uint32_t num_gdn_layers_ = 0u;
    uint32_t num_attn_layers_ = 0u;
    uint32_t rotary_dim_ = 0u;
    bool has_mtp_ = false;

    std::vector<uint32_t> layer_state_index_;
    std::vector<uint32_t> tap_layers_;
    std::vector<bf16_t*> tap_dsts_;

    std::unique_ptr<gpu::GpuArena> arena_;
    hipStream_t stream_ = nullptr;
    std::unique_ptr<Qwen35Model> model_;
    std::unique_ptr<state::PagedKVPool> kv_pool_;
    std::unique_ptr<state::OpaqueStatePool> owned_state_pool_;
    state::OpaqueStatePool* state_pool_ = nullptr;
    models::DirectSlotTable slots_{};
    models::DirectLinearWorkspace linear_ws_{};

    gpu::Tensor rope_inv_freq_;

    gpu::Tensor ws_x_;
    gpu::Tensor ws_ar_;
    gpu::Tensor ws_norm_;
    gpu::Tensor ws_qkv_gdn_;
    gpu::Tensor ws_z_gdn_;
    gpu::Tensor ws_a_gdn_;
    gpu::Tensor ws_b_gdn_;
    gpu::Tensor ws_conv_f32_;
    gpu::Tensor ws_act_bf16_;
    gpu::Tensor ws_nq_f32_;
    gpu::Tensor ws_nk_f32_;
    gpu::Tensor ws_sq_f32_;
    gpu::Tensor ws_rec_f32_;
    gpu::Tensor ws_gdn_rms_f32_;
    gpu::Tensor ws_gdn_z_f32_;
    gpu::Tensor ws_gdn_gated_;
    gpu::Tensor ws_qproj_;
    gpu::Tensor ws_q_;
    gpu::Tensor ws_gate_;
    gpu::Tensor ws_k_;
    gpu::Tensor ws_v_;
    gpu::Tensor ws_qn_f32_;
    gpu::Tensor ws_kn_f32_;
    gpu::Tensor ws_qr_;
    gpu::Tensor ws_kr_;
    gpu::Tensor ws_ctx_f32_;
    gpu::Tensor ws_gs_f32_;
    gpu::Tensor ws_att_;
    gpu::Tensor ws_proj_;
    gpu::Tensor ws_mlp_gate_;
    gpu::Tensor ws_mlp_up_;
    gpu::Tensor ws_mlp_prod_;
    gpu::Tensor ws_selected_;
    gpu::Tensor ws_final_norm_;
    gpu::Tensor ws_logits_;
    gpu::Tensor ws_mtp_emb_;
    gpu::Tensor ws_mtp_emb_norm_;
    gpu::Tensor ws_mtp_hid_norm_;
    gpu::Tensor ws_mtp_concat_;
    gpu::Tensor ws_mtp_hidden_;
    bool initialized_ = false;
};

Status register_qwen35_runner(engine::ModelRegistry& registry);

}
