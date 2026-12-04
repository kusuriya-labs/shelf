#include <shelf/models/qwen4exp/runtime/pipeline_stage_model.h>

#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/runtime/executor.h>
#include <shelf/models/common/qwen_hybrid/weight_loader.h>
#include <shelf/models/qwen4exp/model/qwen4exp_model.h>
#include <shelf/models/qwen4exp/runtime/tp_rank_model.h>
#include <shelf/models/pipeline_stage_model.h>
#include <shelf/runtime/graph/grouped_row_shape.h>
#include <shelf/runtime/program/moe_plan_scratch.h>
#include <shelf/weights/weight_bytes.h>

#include <memory>
#include <utility>

namespace shelf {
namespace qwen4exp {

namespace {

namespace qhy = shelf::qwen_hybrid;

using ::shelf::models::PipelineStageModel;
using ::shelf::weights::add_matrix_bytes;

class Qwen4ExpPipelineStageModel final : public PipelineStageModel {
public:
    explicit Qwen4ExpPipelineStageModel(Qwen4ExpModel&& model,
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
        const Qwen4ExpRankWeights& w = model_.weights();
        std::uint64_t total = 0;
        auto add_hyper = [&](const Qwen4ExpHyperConnectionWeights& h) {
            add_matrix_bytes(total, h.input_mix_down);
            add_matrix_bytes(total, h.input_mix_up);
            add_matrix_bytes(total, h.block_inject);
        };
        if (!w.embed_tokens.host_resident) add_matrix_bytes(total, w.embed_tokens);
        add_matrix_bytes(total, w.lm_head);
        add_hyper(w.mixer);
        for (const auto& layer : w.layers) {
            add_hyper(layer.attn_hyper_connection);
            add_hyper(layer.mlp_hyper_connection);
            if (layer.attention.is_gdn) {
                add_matrix_bytes(total, layer.attention.in_proj_qkv);
                add_matrix_bytes(total, layer.attention.in_proj_z);
                add_matrix_bytes(total, layer.attention.in_proj_b);
                add_matrix_bytes(total, layer.attention.in_proj_a);
                add_matrix_bytes(total, layer.attention.out_proj);
            } else {
                add_matrix_bytes(total, layer.attention.q_proj);
                add_matrix_bytes(total, layer.attention.k_proj);
                add_matrix_bytes(total, layer.attention.v_proj);
                add_matrix_bytes(total, layer.attention.o_proj);
                add_matrix_bytes(total, layer.attention.index_qk_proj);
            }
            add_matrix_bytes(total, layer.mlp.router);
            add_matrix_bytes(total, layer.mlp.shared_gate);
            add_matrix_bytes(total, layer.mlp.shared_gate_proj);
            add_matrix_bytes(total, layer.mlp.shared_up_proj);
            add_matrix_bytes(total, layer.mlp.shared_down_proj);
            add_matrix_bytes(total, layer.mlp.gate_experts);
            add_matrix_bytes(total, layer.mlp.up_experts);
            add_matrix_bytes(total, layer.mlp.down_experts);
            if (layer.ple.present) {
                add_matrix_bytes(total, layer.ple.key_proj);
                add_matrix_bytes(total, layer.ple.value_proj);
            }
        }
        return total;
    }

    std::uint64_t host_pinned_bytes() const override {
        return model_.weights().host_pinned_bytes();
    }

    std::size_t token_row_ffn_size() const override {
        return model_.text_config().ffn.shared_expert_intermediate_size;
    }

    std::size_t ffn_workspace_reserve_bytes(std::size_t max_batch_rows) const override {
        const auto& cfg = model_.text_config();
        const std::uint32_t local_experts =
            static_cast<std::uint32_t>(cfg.ffn.num_experts);
        const std::uint32_t top_k =
            static_cast<std::uint32_t>(cfg.ffn.num_experts_per_tok);
        const std::uint32_t tokens = static_cast<std::uint32_t>(max_batch_rows);
        const std::uint32_t hidden = static_cast<std::uint32_t>(cfg.hidden_size);
        const std::uint32_t inter =
            static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size);
        const std::uint32_t group_rows = ::shelf::runtime::grouped_row_capacity(
            tokens, ::shelf::runtime::GroupedRowShape{local_experts, top_k});
        std::size_t total = static_cast<std::size_t>(group_rows) * inter * 2u * 2u;
        total += static_cast<std::size_t>(group_rows) * hidden * 2u;
        total += ::shelf::runtime::MoePlanScratch::make(tokens, local_experts, top_k).bytes();
        return total;
    }

    bool uses_exl3_linear() const override { return true; }

    Result<shelf::runtime::ExecutorPlan> plan_executor(
        std::uint32_t max_sequences, const shelf::runtime::ExecutorConfig& config) const override {
        return plan_qwen4exp_model_executor(model_, max_sequences, config);
    }

    Result<shelf::runtime::Executor> create_executor(
        shelf::state::SequenceSlotPool& sequence_pool, shelf::state::GdnStatePool& gdn_state_pool,
        shelf::state::PagedKVPool& kv_pool, gpu::GpuArena& arena,
        const shelf::runtime::ExecutorConfig& config) const override {
        return create_qwen4exp_model_executor(model_, sequence_pool, gdn_state_pool, kv_pool,
                                              arena, config);
    }

    const Qwen4ExpModel* qwen4exp_model() const override { return &model_; }

    std::uint32_t pipeline_hidden_width() const override {
        return static_cast<std::uint32_t>(model_.text_config().hc_count *
                                          model_.text_config().hidden_size);
    }

private:
    Qwen4ExpModel model_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_;
};

}  // namespace

Result<std::unique_ptr<::shelf::runtime::PipelineStageModel>> build_pipeline_stage_model(
    const std::string& model_dir, const ::shelf::runtime::PipelineStage& stage, gpu::GpuArena& arena,
    hipStream_t stream, const shelf::weights::ModelLoadOptions& load_options) {
    Qwen4ExpLoadOptions options;
    options.stage = stage;
    options.verify_quantized_payload_crc = load_options.verify_quantized_payload_crc;
    auto model = Qwen4ExpModel::load_from_safetensors(model_dir, 1u, 0u, arena, stream,
                                                      options);
    if (!model.ok()) return model.status();
    return std::unique_ptr<::shelf::runtime::PipelineStageModel>(
        std::make_unique<Qwen4ExpPipelineStageModel>(model.release(), stage));
}

}  // namespace qwen4exp
}  // namespace shelf
