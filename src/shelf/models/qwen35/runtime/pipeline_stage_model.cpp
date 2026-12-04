#include <shelf/models/qwen35/runtime/pipeline_parallel.h>

#include <shelf/models/pipeline_stage_model.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35/weights/model_weights.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/models/qwen35/runtime/executor.h>
#include <shelf/weights/weight_bytes.h>

namespace shelf {
namespace qwen35 {
namespace runtime {

namespace {

namespace qhy = shelf::qwen_hybrid;

using ::shelf::weights::add_matrix_bytes;

class Qwen35PipelineStageModel final : public shelf::models::PipelineStageModel {
public:
    Qwen35PipelineStageModel(Qwen35Model&& model,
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
        const Qwen35ModelWeights& w = model_.weights();
        std::uint64_t total = 0;
        add_matrix_bytes(total, w.embed_tokens);
        if (!w.lm_head_tied) add_matrix_bytes(total, w.lm_head);
        for (const Qwen35LayerWeights& layer : w.layers) {
            add_matrix_bytes(total, layer.ffn.gate);
            add_matrix_bytes(total, layer.ffn.up);
            add_matrix_bytes(total, layer.ffn.down);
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

    std::size_t token_row_ffn_size() const override {
        return model_.text_config().ffn.intermediate_size;
    }
    std::size_t ffn_workspace_reserve_bytes(std::size_t) const override { return 0u; }
    bool uses_exl3_linear() const override {
        return ::shelf::qwen35::uses_exl3_linear(model_.weights());
    }

    Result<ExecutorPlan> plan_executor(std::uint32_t max_sequences,
                                       const ExecutorConfig& config) const override {
        return plan_model_executor(model_, max_sequences, config);
    }

    Result<Executor> create_executor(SequenceSlotPool& sequence_pool,
                                     GdnStatePool& gdn_state_pool, PagedKVPool& kv_pool,
                                     gpu::GpuArena& arena,
                                     const ExecutorConfig& config) const override {
        return create_model_executor(model_, sequence_pool, gdn_state_pool, kv_pool, arena,
                                     config);
    }

    const Qwen35Model* dense_model() const override { return &model_; }

private:
    Qwen35Model model_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_;
};

}  // namespace

Result<std::unique_ptr<::shelf::runtime::PipelineStageModel>> build_dense_pipeline_stage_model(
    const std::string& model_dir, const PipelineStage& stage, gpu::GpuArena& arena,
    hipStream_t stream, const shelf::weights::ModelLoadOptions& load_options) {
    Qwen35LoadOptions dense_options;
    static_cast<shelf::weights::ModelLoadOptions&>(dense_options) = load_options;
    dense_options.stage = stage;
    auto model_result =
        Qwen35Model::load_from_safetensors(model_dir, arena, stream, dense_options);
    if (!model_result.ok()) return model_result.status();
    return std::unique_ptr<::shelf::runtime::PipelineStageModel>(
        std::make_unique<Qwen35PipelineStageModel>(std::move(model_result.value()), stage));
}

}  // namespace runtime
}  // namespace qwen35
}  // namespace shelf
