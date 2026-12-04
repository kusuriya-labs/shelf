#include <shelf/models/qwen4moe/runtime/executor.h>

#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/models/common/qwen4_hybrid/ple_input.h>
#include <shelf/models/common/qwen4_hybrid/lower_to_primitives.h>
#include <shelf/models/common/qwen4_hybrid/executor_footprint.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>

#include <algorithm>
#include <span>

namespace shelf {
namespace qwen4moe {
namespace {

namespace qhy = shelf::qwen_hybrid;
namespace q35 = shelf::qwen35;
namespace RT = ::shelf::runtime;

struct StatePoolLayouts {
    bool uses_qsa = false;
    bool uses_ple_conv = false;
    ::shelf::state::QsaKeyStatePoolLayout qsa{};
    ::shelf::state::PleConvStatePoolLayout ple_conv{};
};

StatePoolLayouts state_pool_layouts(const qwen4_hybrid::Qwen4TextConfig& cfg,
                                    std::uint32_t max_context_tokens,
                                    const ::shelf::runtime::PipelineStage& stage = {},
                                    std::uint32_t extra_attention_layers = 0u) {
    const auto counts = qhy::count_layer_topology(cfg);
    std::uint32_t attention_layers = counts.attention_layers + extra_attention_layers;
    std::uint32_t ple_layers = static_cast<std::uint32_t>(cfg.ple.layer_ids.size());
    if (stage.enabled) {
        attention_layers = 0u;
        ple_layers = 0u;
        for (std::uint32_t layer = stage.layer_lo(); layer < stage.layer_hi(); ++layer) {
            if (!qhy::layer_is_gdn(cfg, layer)) ++attention_layers;
            if (cfg.layer_has_ple(layer)) ++ple_layers;
        }
    }
    StatePoolLayouts layouts;
    layouts.uses_qsa = attention_layers != 0u;
    if (layouts.uses_qsa) {
        const std::uint32_t ratio =
            static_cast<std::uint32_t>(cfg.indexer.compress_ratio);
        const std::uint32_t blocks = (max_context_tokens + ratio - 1u) / ratio;
        layouts.qsa = ::shelf::state::QsaKeyStatePoolLayout::make(
            attention_layers, static_cast<std::uint32_t>(cfg.indexer.head_dim), ratio, blocks);
    }
    layouts.uses_ple_conv = ple_layers != 0u;
    if (layouts.uses_ple_conv) {
        layouts.ple_conv = ::shelf::state::PleConvStatePoolLayout::make(
            ple_layers, static_cast<std::uint32_t>(cfg.hc_count * cfg.hidden_size));
    }
    return layouts;
}

}  // namespace

Result<qwen35::ModelDefinition> build_model_definition(
    const Qwen4MoeModel& model,
    const qwen35::ExecutorConfig& config) {
    const auto& cfg = model.text_config();
    qwen4_hybrid::Qwen4LowerOptions options;
    options.max_context_tokens =
        config.max_context_tokens != 0u ? config.max_context_tokens : 512u;
    options.tp_size = config.tp != nullptr ? config.tp->tp_size : 1u;
    options.tp_rank = config.tp != nullptr ? config.tp->tp_rank : 0u;
    options.ep_size = config.tp != nullptr ? config.tp->ep_size : 1u;
    options.ep_rank = config.tp != nullptr ? config.tp->ep_rank : 0u;
    options.ep_enabled = config.tp != nullptr && config.tp->ep_enabled;
    options.expert_tp_size =
        config.tp != nullptr ? config.tp->expert_tp_size : options.tp_size;
    options.expert_tp_rank =
        config.tp != nullptr ? config.tp->expert_tp_rank : options.tp_rank;
    options.rope_attention_factor =
        static_cast<float>(config.rope_profile.attention_factor);
    options.hidden_taps = std::span<const std::uint32_t>(
        config.target_hidden_taps.data(), config.target_hidden_tap_count);
    options.expose_wide_hidden = config.emit_normed_token_hidden;
    options.stage = config.stage;
    auto lowered = qwen4_hybrid::lower_qwen4_to_primitives(cfg, model.weights(), options);
    if (!lowered.ok()) return lowered.status();

    const auto state_layouts = state_pool_layouts(
        model.text_config(), options.max_context_tokens, options.stage);

    q35::ExecutorModelInput input;
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &model.weights().embed_tokens;
    input.lowered = lowered.release();
    input.uses_qsa_state = state_layouts.uses_qsa;
    input.qsa_layers = state_layouts.qsa.num_qsa_states;
    input.qsa_head_dim = state_layouts.qsa.head_dim;
    input.qsa_compress_ratio = state_layouts.qsa.compress_ratio;
    input.qsa_max_blocks = state_layouts.qsa.max_blocks;
    input.uses_ple_conv_state = state_layouts.uses_ple_conv;
    input.ple_conv_layers = state_layouts.ple_conv.num_ple_states;
    input.ple_conv_channels = state_layouts.ple_conv.channels;

    q35::ExecutorConfig exec_config = config;
    exec_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(cfg.attention_head_dim) * cfg.partial_rotary_factor);
    exec_config.rope.legacy_theta = cfg.rope_theta;
    exec_config.kv.head_dim = static_cast<std::uint32_t>(cfg.attention_head_dim);
    exec_config.kv.kv_heads = (config.tp != nullptr && config.tp->tp_size > 1)
        ? config.tp->local_key_value_heads
        : static_cast<std::uint32_t>(cfg.num_key_value_heads);
    exec_config.kv.num_attention_layers =
        ::shelf::qwen_hybrid::stage_attention_layers(cfg, config.stage);
    exec_config.gdn_key_heads = cfg.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(cfg.linear_num_key_heads) : 16u;
    exec_config.stop_tokens = cfg.stop_tokens;

    q35::ModelDefinition definition;
    definition.input = std::move(input);
    definition.config = std::move(exec_config);
    if (state_layouts.uses_ple_conv) {
        const auto& ple_table = model.ple_table();
        const std::uint32_t hidden =
            static_cast<std::uint32_t>(model.text_config().hidden_size);
        definition.post_create = [ple_table, hidden](q35::Executor& ex) -> Status {
            auto runtime = qwen4_hybrid::PleInputRuntime::create(ple_table, hidden);
            if (runtime == nullptr) {
                return Status::invalid_state("PLE input runtime is empty", __FILE__,
                                             __LINE__);
            }
            ex.external_input_preparer =
                [runtime](const ::shelf::scheduling::ScheduledBatch& batch,
                          std::vector<bf16_t>& out) {
                    return runtime->prepare(batch, out);
                };
            ex.external_prefix_restore =
                [runtime](::shelf::state::SequenceSlotId slot,
                          std::span<const int32_t> tokens) {
                    return runtime->seed(slot, tokens);
                };
            ex.external_input_stateless =
                [ple_table](std::span<const std::int32_t> prefix_tail,
                            std::span<const std::int32_t> tokens,
                            std::vector<bf16_t>& out) {
                    std::vector<std::int32_t> tail(prefix_tail.begin(), prefix_tail.end());
                    auto rows = ple_table->gather_bf16_stateless(tail, tokens);
                    if (!rows.ok()) return rows.status();
                    out = std::move(rows.value());
                    return Status::make_ok();
                };
            return Status::make_ok();
        };
    }
    return definition;
}

Result<qwen35::ExecutorPlan> plan_model_executor(
    const Qwen4MoeModel& model, std::uint32_t max_sequences,
    const qwen35::ExecutorConfig& config) {
    auto definition = build_model_definition(model, config);
    if (!definition.ok()) return definition.status();
    return q35::plan_executor(std::move(definition.release()), max_sequences);
}

Result<qwen35::Executor> create_model_executor(
    const Qwen4MoeModel& model, qwen35::SequenceSlotPool& sequence_pool,
    qwen35::GdnStatePool& gdn_state_pool, qwen35::PagedKVPool& kv_pool,
    gpu::GpuArena& arena, const qwen35::ExecutorConfig& config) {
    auto plan_res = plan_model_executor(model, sequence_pool.max_sequences(), config);
    if (!plan_res.ok()) return plan_res.status();
    return q35::create_executor_from_plan(
        plan_res.release(), sequence_pool, gdn_state_pool, kv_pool, arena);
}

std::size_t mtp_grouped_executor_bytes(const Qwen4MoeModel& model,
                                       std::size_t rows) {
    return qwen4_hybrid::mtp_grouped_executor_bytes(
        model.text_config(), rows, 0u,
        static_cast<std::uint32_t>(model.weights().layers.empty()
                                       ? 0u
                                       : model.weights().layers.front().mlp.experts.local_experts));
}

}  // namespace qwen4moe
}  // namespace shelf
