#include <shelf/models/qwen35moe/runtime/tp_rank_model.h>

#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/runtime/executor.h>
#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/qwen35moe/model/lower_to_primitives.h>
#include <shelf/models/qwen35moe/model/qwen35moe_config.h>
#include <shelf/models/qwen35moe/model/tensor_parallel_context.h>
#include <shelf/models/qwen35moe/runtime/expert_residency.h>
#include <shelf/models/qwen35moe/runtime/executor_footprint.h>
#include <shelf/models/qwen35moe/weights/moe_tensor_parallel_plan.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/weights/weight_bytes.h>

#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace shelf {
namespace qwen35moe {

namespace {

namespace qhy = shelf::qwen_hybrid;

using ::shelf::models::LoadedModel;
using ::shelf::models::TpRankModel;
using ::shelf::weights::add_matrix_bytes;

class MoeTpRankModel final : public TpRankModel {
public:
    MoeTpRankModel(Qwen35MoeModel&& model, ::shelf::runtime::TensorParallelContext&& context,
                   const ::shelf::runtime::PipelineStage& stage)
        : model_(std::move(model)), context_(context) {
        const auto& tc = model_.text_config();
        geometry_.hidden_size = tc.hidden_size;
        geometry_.vocab_size = tc.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(tc.num_hidden_layers);
        kv_geometry_.num_attention_layers = qhy::stage_attention_layers(tc, stage);
        kv_geometry_.kv_heads = context_.local_key_value_heads;
        kv_geometry_.head_dim = static_cast<std::uint32_t>(tc.attention_head_dim);
        gdn_layout_ = qhy::make_gdn_state_layout_local(
            tc, qhy::stage_gdn_layers(tc, stage), context_.local_gdn_key_heads,
            context_.local_gdn_value_heads);
        if (model_.weights().host_experts_per_layer != 0u) {
            cache_ = shelf::moe::ExpertCache::create(expert_residency(model_.weights()));
        }
    }

    const ::shelf::runtime::ModelGeometry& geometry() const override { return geometry_; }
    const ::shelf::runtime::TensorParallelContext& context() const override { return context_; }
    const ::shelf::runtime::KvGeometry& kv_geometry() const override { return kv_geometry_; }
    const ::shelf::state::GdnStatePoolLayout& gdn_layout() const override {
        return gdn_layout_;
    }
    const shelf::scheduling::StopTokens& stop_tokens() const override {
        return model_.text_config().stop_tokens;
    }
    const shelf::weights::MatrixWeight* lm_head() const override {
        return &model_.weights().lm_head;
    }
    const shelf::weights::MatrixWeight* embed_tokens() const override {
        return &model_.weights().embed_tokens;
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
    // at token rows is its shared expert, and that is already this rank's local width.
    std::size_t token_row_ffn_size() const override {
        return context_.local_shared_expert_intermediate_size;
    }

    std::size_t ffn_workspace_reserve_bytes(std::size_t max_batch_rows) const override {
        return moe_executor_grouped_bytes(model_.text_config(), max_batch_rows,
                                          context_.tp_size, context_.ep_size);
    }

    bool uses_exl3_linear() const override { return qwen35moe::uses_exl3_linear(model_.weights()); }

    std::size_t mtp_grouped_reserve_bytes(std::size_t rows,
                                          std::uint32_t) const override {
        return moe_executor_grouped_bytes(model_.text_config(), rows, 1u);
    }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        return qwen35moe::exl3_linear_shape(model_.weights());
    }

    shelf::Result<shelf::runtime::ExecutorPlan> plan_executor(
        std::uint32_t max_sequences,
        const shelf::runtime::ExecutorConfig& config) const override {
        auto plan_res = plan_moe_model_executor(model_, max_sequences, config);
        if (!plan_res.ok()) return plan_res.status();
        shelf::runtime::ExecutorPlan plan = plan_res.release();
        if (cache_ != nullptr) {
            auto prev = std::move(plan.post_create);
            auto cache = cache_;
            plan.post_create = [prev = std::move(prev), cache](shelf::runtime::Executor& ex) -> Status {
                if (prev) {
                    Status st = prev(ex);
                    if (!st.ok()) return st;
                }
                ex.after_batch = [cache](hipStream_t stream) {
                    return cache->step(stream);
                };
                return Status::make_ok();
            };
        }
        return plan;
    }

    shelf::Result<shelf::runtime::Executor> create_executor(
        shelf::state::SequenceSlotPool& sequence_pool, shelf::state::GdnStatePool& gdn_state_pool,
        shelf::state::PagedKVPool& kv_pool, gpu::GpuArena& arena,
        const shelf::runtime::ExecutorConfig& config) const override {
        auto created = create_moe_model_executor(model_, sequence_pool, gdn_state_pool,
                                                 kv_pool, arena, config);
        if (created.ok() && cache_ != nullptr) {
            auto cache = cache_;
            created.value().after_batch = [cache](hipStream_t stream) {
                return cache->step(stream);
            };
        }
        return created;
    }

    const Qwen35MoeModel* grouped_model() const override { return &model_; }

private:
    Qwen35MoeModel model_;
    ::shelf::runtime::TensorParallelContext context_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_;
    std::shared_ptr<shelf::moe::ExpertCache> cache_;
};

Result<shelf::runtime::ModelDefinition> build_definition_impl(
    const Qwen35MoeModel& model, std::uint32_t max_sequences,
    const shelf::runtime::ExecutorConfig& config) {
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_rank = 0u;
    std::uint32_t ep_size = 1u;
    std::uint32_t ep_rank = 0u;
    bool ep_enabled = false;
    if (config.tp != nullptr) {
        tp_size = config.tp->tp_size;
        tp_rank = config.tp->tp_rank;
        ep_size = config.tp->ep_size;
        ep_rank = config.tp->ep_rank;
        ep_enabled = config.tp->ep_enabled;
    }
    if ((tp_size > 1u || ep_size > 1u) && config.tp != nullptr &&
        config.tp->global_num_experts == 0u) {
        return Status::unsupported(
            "a model with grouped experts needs a tensor parallel context that states its "
            "expert range: the expert planes are not part of the matrix partition contract",
            __FILE__, __LINE__);
    }

    std::vector<shelf::runtime::LayerOverrideSource> overrides =
        shelf::runtime::read_layer_override_sources(static_cast<std::uint32_t>(model.text_config().hidden_size));
    std::vector<std::uint32_t> override_layers;
    override_layers.reserve(overrides.size());
    for (const auto& ov : overrides) override_layers.push_back(ov.layer);

    Qwen35MoeLowerOptions lower_options;
    lower_options.hidden_taps = std::span<const std::uint32_t>(
        config.target_hidden_taps.data(), config.target_hidden_tap_count);
    lower_options.override_layers =
        std::span<const std::uint32_t>(override_layers.data(), override_layers.size());
    lower_options.rope_attention_factor =
        static_cast<float>(config.rope_profile.attention_factor);
    lower_options.emit_normed_token_hidden = config.emit_normed_token_hidden;
    lower_options.tp_size = tp_size;
    lower_options.tp_rank = tp_rank;
    lower_options.ep_size = ep_size;
    lower_options.ep_rank = ep_rank;
    lower_options.ep_enabled = ep_enabled;
    lower_options.stage = config.stage;

    auto lowered = lower_qwen35_moe_to_primitives(model.text_config(), model.weights(),
                                                  lower_options);
    if (!lowered.ok()) return lowered.status();

    shelf::runtime::ExecutorModelInput input;
    const auto& tc = model.text_config();
    input.model.geometry.hidden_size = tc.hidden_size;
    input.model.geometry.vocab_size = tc.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(tc.num_hidden_layers);
    input.model.embed_tokens = &model.weights().embed_tokens;
    input.lowered = lowered.release();
    input.layer_overrides = std::move(overrides);

    shelf::runtime::ExecutorConfig exec_config = config;
    exec_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(tc.attention_head_dim) * tc.partial_rotary_factor);
    exec_config.rope.legacy_theta = tc.rope_theta;
    exec_config.kv.head_dim = static_cast<std::uint32_t>(tc.attention_head_dim);
    exec_config.kv.kv_heads = (config.tp != nullptr && config.tp->tp_size > 1)
        ? config.tp->local_key_value_heads
        : static_cast<std::uint32_t>(tc.num_key_value_heads);
    exec_config.kv.num_attention_layers =
        ::shelf::qwen_hybrid::stage_attention_layers(tc, config.stage);
    exec_config.gdn_key_heads = tc.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(tc.linear_num_key_heads) : 16u;
    exec_config.stop_tokens = tc.stop_tokens;
    const std::string& identity = tc.declared_text_model_type.empty()
        ? tc.declared_model_type : tc.declared_text_model_type;
    exec_config.default_verify_graph_cache =
        identity == "qwen3_5_moe" || identity == "qwen3_5_moe_text";
    (void)max_sequences;
    return shelf::runtime::ModelDefinition{std::move(input), std::move(exec_config)};
}

}  // namespace

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_tp_rank_model(
    const shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena,
    hipStream_t stream) {
    if (config.pipeline_stage.enabled) {
        return Status::unsupported(
            "a model with grouped experts has no pipeline stage weight load", __FILE__,
            __LINE__);
    }
    if (config.load_mtp_layers && config.tp_size > 1u) {
        return Status::unsupported(
            "an MTP block is not partitioned across tensor parallel ranks", __FILE__, __LINE__);
    }

    auto config_result = read_qwen35_moe_text_config(config.model_dir);
    if (!config_result.ok()) return config_result.status();
    const Qwen35MoeTextConfig& text_config = config_result.value();

    // The routed experts split along the expert axis, which a matrix partition plan cannot
    // state, so the plan carries the backbone and the shared expert only. The MoE lm_head
    // stays replicated: the vocab-parallel head is implemented for the dense family.
    Qwen35MoeLoadOptions load_options;
    static_cast<shelf::weights::ModelLoadOptions&>(load_options) =
        static_cast<const shelf::weights::ModelLoadOptions&>(config.load_options);
    load_options.load_mtp_layers = config.load_mtp_layers;
    load_options.ep_size = config.ep_size;
    load_options.ep_rank = config.ep_rank;
    load_options.ep_enabled = config.ep_enabled;
    // The plan outlives the load: the loader keeps a pointer to it, so it cannot be a
    // temporary inside the branch.
    std::optional<shelf::weights::TensorPartitionPlan> plan;
    if (config.tp_size > 1u) {
        auto plan_result = build_qwen35moe_tensor_partition_plan(
            text_config, config.tp_size, config.tp_rank, false);
        if (!plan_result.ok()) return plan_result.status();
        plan.emplace(plan_result.release());
        load_options.weights.partition_plan = &plan.value();
    }

    auto model_result = Qwen35MoeModel::load_from_safetensors(config.model_dir, arena, stream,
                                                              load_options);
    if (!model_result.ok()) return model_result.status();

    auto context_result = make_qwen35moe_tensor_parallel_context(
        text_config, config.tp_size, config.tp_rank, config.ep_size, config.ep_rank,
        config.ep_enabled, false);
    if (!context_result.ok()) return context_result.status();

    return std::unique_ptr<::shelf::runtime::TpRankModel>(
        std::make_unique<MoeTpRankModel>(model_result.release(), context_result.release(),
                                         config.pipeline_stage));
}

Result<shelf::runtime::ModelDefinition> build_moe_model_definition(
    const Qwen35MoeModel& model, std::uint32_t max_sequences,
    const shelf::runtime::ExecutorConfig& config) {
    return build_definition_impl(model, max_sequences, config);
}

Result<shelf::runtime::ExecutorPlan> plan_moe_model_executor(
    const Qwen35MoeModel& model, std::uint32_t max_sequences,
    const shelf::runtime::ExecutorConfig& config) {
    auto definition = build_definition_impl(model, max_sequences, config);
    if (!definition.ok()) return definition.status();
    return shelf::runtime::plan_executor(std::move(definition.release()), max_sequences);
}

Result<shelf::runtime::Executor> create_moe_model_executor(
    const Qwen35MoeModel& model, shelf::state::SequenceSlotPool& sequence_pool,
    shelf::state::GdnStatePool& gdn_state_pool, shelf::state::PagedKVPool& kv_pool, gpu::GpuArena& arena,
    const shelf::runtime::ExecutorConfig& config) {
    auto plan_res = plan_moe_model_executor(model, sequence_pool.max_sequences(), config);
    if (!plan_res.ok()) return plan_res.status();
    return shelf::runtime::create_executor_from_plan(
        plan_res.release(), sequence_pool, gdn_state_pool, kv_pool, arena);
}

}  // namespace qwen35moe
}  // namespace shelf
