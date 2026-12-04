#include <shelf/models/qwen35moe/runtime/pipeline_stage_model.h>

#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/models/qwen35moe/model/qwen35moe_model.h>
#include <shelf/models/qwen35moe/runtime/executor_footprint.h>
#include <shelf/models/qwen35moe/runtime/tp_rank_model.h>
#include <shelf/models/qwen35moe/weights/qwen35moe_model_load.h>
#include <shelf/models/pipeline_stage_model.h>
#include <shelf/weights/weight_bytes.h>

#include <memory>
#include <utility>

namespace shelf {
namespace qwen35moe {

namespace {

namespace qhy = shelf::qwen_hybrid;

using ::shelf::models::PipelineStageModel;
using ::shelf::weights::add_matrix_bytes;

class Qwen35MoePipelineStageModel final : public PipelineStageModel {
public:
    explicit Qwen35MoePipelineStageModel(Qwen35MoeModel&& model,
        const ::shelf::runtime::PipelineStage& stage) : model_(std::move(model)) {
        const auto& tc = model_.text_config();
        geometry_.hidden_size = tc.hidden_size;
        geometry_.vocab_size = tc.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(tc.num_hidden_layers);
        kv_geometry_.num_attention_layers = qhy::stage_attention_layers(tc, stage);
        kv_geometry_.kv_heads = static_cast<std::uint32_t>(tc.num_key_value_heads);
        kv_geometry_.head_dim = static_cast<std::uint32_t>(tc.attention_head_dim);
        gdn_layout_ = qhy::make_gdn_state_layout_local(
            tc, qhy::stage_gdn_layers(tc, stage),
            static_cast<std::uint32_t>(tc.linear_num_key_heads),
            static_cast<std::uint32_t>(tc.linear_num_value_heads));
    }

    const ::shelf::runtime::ModelGeometry& geometry() const override { return geometry_; }
    const ::shelf::runtime::KvGeometry& kv_geometry() const override { return kv_geometry_; }
    const ::shelf::state::GdnStatePoolLayout& gdn_layout() const override {
        return gdn_layout_;
    }
    const shelf::scheduling::StopTokens& stop_tokens() const override {
        return model_.text_config().stop_tokens;
    }

    std::uint64_t weight_bytes() const override {
        const Qwen35MoeModelWeights& w = model_.weights();
        std::uint64_t total = 0;
        add_matrix_bytes(total, w.embed_tokens);
        if (!w.lm_head_tied) add_matrix_bytes(total, w.lm_head);
        for (const Qwen35MoeLayerWeights& layer : w.layers) {
            add_matrix_bytes(total, layer.ffn.router);
            add_matrix_bytes(total, layer.ffn.shared_gate);
            add_matrix_bytes(total, layer.ffn.shared_gate_proj);
            add_matrix_bytes(total, layer.ffn.shared_up_proj);
            add_matrix_bytes(total, layer.ffn.shared_down_proj);
            add_matrix_bytes(total, layer.ffn.expert_w13);
            add_matrix_bytes(total, layer.ffn.expert_gate);
            add_matrix_bytes(total, layer.ffn.expert_up);
            add_matrix_bytes(total, layer.ffn.expert_w2);
            if (layer.is_gdn) {
                add_matrix_bytes(total, layer.attn_in_proj_qkv);
                add_matrix_bytes(total, layer.attn_in_proj_z);
                add_matrix_bytes(total, layer.attn_in_proj_a);
                add_matrix_bytes(total, layer.attn_in_proj_b);
                add_matrix_bytes(total, layer.attn_out_proj);
            } else {
                add_matrix_bytes(total, layer.attn_q_proj);
                add_matrix_bytes(total, layer.attn_k_proj);
                add_matrix_bytes(total, layer.attn_v_proj);
                add_matrix_bytes(total, layer.attn_o_proj);
            }
        }
        return total;
    }

    std::uint64_t host_pinned_bytes() const override {
        return model_.weights().pinned_host.used();
    }

    // A model with grouped experts has no token-row FFN of the routed kind: what still sits
    // at token rows is its shared expert.
    std::size_t token_row_ffn_size() const override {
        return model_.text_config().ffn.shared_expert_intermediate_size;
    }

    std::size_t ffn_workspace_reserve_bytes(std::size_t max_batch_rows) const override {
        return moe_executor_grouped_bytes(model_.text_config(), max_batch_rows, 1u);
    }

    bool uses_exl3_linear() const override { return qwen35moe::uses_exl3_linear(model_.weights()); }

    Result<shelf::runtime::ExecutorPlan> plan_executor(
        std::uint32_t max_sequences, const shelf::runtime::ExecutorConfig& config) const override {
        return plan_moe_model_executor(model_, max_sequences, config);
    }

    Result<shelf::runtime::Executor> create_executor(
        shelf::state::SequenceSlotPool& sequence_pool, shelf::state::GdnStatePool& gdn_state_pool,
        shelf::state::PagedKVPool& kv_pool, gpu::GpuArena& arena,
        const shelf::runtime::ExecutorConfig& config) const override {
        return create_moe_model_executor(model_, sequence_pool, gdn_state_pool, kv_pool, arena,
                                         config);
    }

    const Qwen35MoeModel* grouped_model() const override { return &model_; }

private:
    Qwen35MoeModel model_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_;
};

}  // namespace

Result<std::unique_ptr<::shelf::runtime::PipelineStageModel>> build_pipeline_stage_model(
    const std::string& model_dir, const ::shelf::runtime::PipelineStage& stage, gpu::GpuArena& arena,
    hipStream_t stream, const shelf::weights::ModelLoadOptions& load_options) {
    Qwen35MoeLoadOptions moe_options;
    static_cast<shelf::weights::ModelLoadOptions&>(moe_options) = load_options;
    moe_options.stage = stage;
    auto model_result = Qwen35MoeModel::load_from_safetensors(model_dir, arena, stream,
                                                               moe_options);
    if (!model_result.ok()) return model_result.status();
    return std::unique_ptr<::shelf::runtime::PipelineStageModel>(
        std::make_unique<Qwen35MoePipelineStageModel>(std::move(model_result.value()), stage));
}

}  // namespace qwen35moe
}  // namespace shelf
