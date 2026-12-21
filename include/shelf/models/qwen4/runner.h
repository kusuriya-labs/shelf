#pragma once

#include <shelf/core/memory/arena.h>
#include <shelf/core/memory/tensor.h>
#include <shelf/core/status.h>
#include <shelf/engine/model_registry.h>
#include <shelf/engine/model_runner.h>
#include <shelf/inference/state/opaque_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/kernels/fused/moe/plan_arrays.h>
#include <shelf/models/common/direct_ops.h>
#include <shelf/models/qwen4/exp/model.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/model.h>
#include <shelf/models/qwen4/ple/table.h>
#include <shelf/models/qwen4/state/gdn_slot_view.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace shelf::qwen4 {

inline constexpr uint32_t kQwen4GdnConvChannelId = 0u;
inline constexpr uint32_t kQwen4GdnRecurrentChannelId = 1u;
inline constexpr uint32_t kQwen4QsaKeysChannelId = 2u;
inline constexpr uint32_t kQwen4PleConvChannelId = 3u;
inline constexpr uint64_t kQwen4StateSubplaneAlign = 256u;

struct Qwen4QsaOpaqueLayout {
    uint32_t num_attn_layers = 0u;
    uint32_t max_blocks = 0u;
    uint32_t compress_ratio = 0u;
    uint32_t head_dim = 0u;
    uint64_t pooled_layer_stride = 0u;
    uint64_t partial_layer_stride = 0u;
    uint64_t off_pooled = 0u;
    uint64_t off_partial = 0u;
    uint64_t off_counts = 0u;
    uint64_t total_bytes = 0u;
};

struct Qwen4PleOpaqueLayout {
    uint32_t num_ple_layers = 0u;
    uint32_t channels = 0u;
    uint64_t history_stride = 0u;
    uint64_t layer_stride = 0u;
    uint64_t total_bytes = 0u;
};

class Qwen4Runner final : public engine::IModelRunner {
 public:
    static Result<std::unique_ptr<Qwen4Runner>> open(const engine::RunnerOpenConfig& cfg);

    ~Qwen4Runner() override;

    Qwen4Runner(const Qwen4Runner&) = delete;
    Qwen4Runner& operator=(const Qwen4Runner&) = delete;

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
    Qwen4Runner() = default;

    const moe::Qwen4MoeRankWeights& weights() const noexcept;
    const std::shared_ptr<const PleTable>& ple_table() const noexcept;

    Status ensure_slot_states(const engine::StepBatch& batch);
    Status prepare_ple_embeddings(const engine::StepBatch& batch);
    Status run_hyper_mix(const Qwen4HyperConnectionWeights& hc_w, const bf16_t* hyper_in,
                         bf16_t* mixed_out, bf16_t* inject_out, bool with_inject,
                         uint32_t rows);
    Status run_ple_layer(const Qwen4PleWeights& ple_w, uint32_t ple_idx,
                         const bf16_t* hyper_in, bf16_t* hyper_out, uint32_t rows,
                         uint32_t num_requests);
    Status run_gdn_layer(const Qwen4AttentionWeights& attn_w, uint32_t gdn_idx,
                         const bf16_t* mixed_in, bf16_t* attn_out, uint32_t rows,
                         uint32_t num_requests);
    Status run_qsa_layer(const Qwen4AttentionWeights& attn_w, uint32_t attn_idx,
                         const bf16_t* mixed_in, bf16_t* attn_out, uint32_t rows,
                         uint32_t num_requests, bool is_decode_only, bool use_indexer);
    Status run_moe_layer(const moe::Qwen4MoeWeights& moe_w, const bf16_t* mixed_in,
                         bf16_t* moe_out, uint32_t rows);
    Status run_moe_grouped_proj(const weights::MatrixWeight& weight, const bf16_t* input,
                                uint32_t in_stride, bool token_rows, bf16_t* output,
                                uint32_t out_stride, uint32_t rows, uint32_t group_cap,
                                uint32_t row_cap);

    Qwen4TextConfig config_{};
    models::ModelRuntimeInfo runtime_info_{};
    int device_id_ = 0;
    hipStream_t stream_ = nullptr;
    uint32_t max_seqs_ = 1u;
    uint32_t max_seq_len_ = 2048u;
    uint32_t max_batch_tokens_ = 512u;
    uint32_t num_gdn_layers_ = 0u;
    uint32_t num_attn_layers_ = 0u;
    uint32_t num_ple_layers_ = 0u;
    uint32_t rotary_dim_ = 0u;
    uint32_t index_blocks_ = 0u;
    uint32_t index_mask_bytes_ = 0u;
    uint32_t index_top_k_ = 0u;
    uint32_t index_block_shift_ = 0u;
    bool initialized_ = false;
    bool is_exp_model_ = false;
    bool has_mtp_ = false;

    std::vector<uint32_t> layer_state_index_;
    std::vector<uint32_t> layer_ple_index_;

    std::unique_ptr<gpu::GpuArena> arena_;
    std::unique_ptr<moe::Qwen4MoeModel> moe_model_;
    std::unique_ptr<exp::Qwen4ExpModel> exp_model_;
    std::unique_ptr<state::PagedKVPool> kv_pool_;
    std::unique_ptr<state::OpaqueStatePool> owned_state_pool_;
    state::OpaqueStatePool* state_pool_ = nullptr;

    GdnSlotLayout gdn_layout_{};
    Qwen4QsaOpaqueLayout qsa_layout_{};
    Qwen4PleOpaqueLayout ple_layout_{};

    models::DirectSlotTable slots_{};
    models::DirectLinearWorkspace linear_ws_{};

    gpu::Tensor rope_inv_freq_;

    gpu::Tensor ws_emb_;
    gpu::Tensor ws_hyper_a_;
    gpu::Tensor ws_hyper_b_;
    gpu::Tensor ws_hc_norm_;
    gpu::Tensor ws_hc_down_;
    gpu::Tensor ws_hc_down_act_;
    gpu::Tensor ws_hc_up_;
    gpu::Tensor ws_hc_inject_raw_;
    gpu::Tensor ws_hc_inject_;
    gpu::Tensor ws_mixed_;
    gpu::Tensor ws_sublayer_out_;

    gpu::Tensor ws_ple_emb_;
    gpu::Tensor ws_ple_key_;
    gpu::Tensor ws_ple_key_norm_;
    gpu::Tensor ws_ple_query_norm_;
    gpu::Tensor ws_ple_dot_;
    gpu::Tensor ws_ple_scaled_;
    gpu::Tensor ws_ple_gate_;
    gpu::Tensor ws_ple_val_;
    gpu::Tensor ws_ple_gated_;
    gpu::Tensor ws_ple_gated_norm_;
    gpu::Tensor ws_ple_conv_;
    gpu::Tensor ws_ple_sum_;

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

    gpu::Tensor ws_idx_qk_;
    gpu::Tensor ws_idx_q_norm_;
    gpu::Tensor ws_idx_mask_;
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

    gpu::Tensor ws_router_logits_;
    gpu::Tensor ws_moe_plan_buf_;
    kernel::MoePlanArrays moe_plan_{};
    uint32_t moe_max_group_cap_ = 0u;
    uint32_t moe_max_row_cap_ = 0u;
    uint32_t moe_tile_counts_elems_ = 0u;
    gpu::Tensor ws_moe_gate_;
    gpu::Tensor ws_moe_up_;
    gpu::Tensor ws_moe_act_;
    gpu::Tensor ws_moe_down_;
    gpu::Tensor ws_moe_quant_codes_;
    gpu::Tensor ws_moe_quant_scales_;
    gpu::Tensor ws_shared_logit_;
    gpu::Tensor ws_shared_weight_;
    gpu::Tensor ws_shared_gate_;
    gpu::Tensor ws_shared_up_;
    gpu::Tensor ws_shared_act_;
    gpu::Tensor ws_shared_out_;

    gpu::Tensor ws_selected_;
    gpu::Tensor ws_logits_;

    gpu::Tensor ws_mtp_emb_;
    gpu::Tensor ws_mtp_emb_norm_;
    gpu::Tensor ws_mtp_emb_proj_;
    gpu::Tensor ws_mtp_hid_norm_;
    gpu::Tensor ws_mtp_hid_proj_;
    gpu::Tensor ws_mtp_stream_sum_;
    gpu::Tensor ws_mtp_hyper_;
    gpu::Tensor ws_mtp_last_hyper_;

    std::vector<std::vector<int32_t>> ple_slot_tails_;
    std::vector<bf16_t> ple_host_scratch_;

    std::vector<uint32_t> tap_layers_;
    std::vector<bf16_t*> tap_dsts_;
};

Status register_qwen4_runner(engine::ModelRegistry& registry);

}
