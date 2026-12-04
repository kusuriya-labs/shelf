#include <shelf/models/common/qwen_hybrid/mtp_draft_geometry.h>
#include <shelf/models/qwen4exp/runtime/tp_rank_model.h>

#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/kernels/optimized/qsa.h>
#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/runtime/executor.h>
#include <shelf/models/qwen35/runtime/executor_footprint.h>
#include <shelf/models/qwen4exp/runtime/executor_footprint.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/models/qwen35/runtime/tensor_parallel.h>
#include <shelf/models/qwen4exp/model/lower_to_primitives.h>
#include <shelf/models/qwen4exp/model/qwen4exp_config.h>
#include <shelf/models/common/qwen4_hybrid/expert_residency.h>
#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/qwen4exp/runtime/ple_input.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/runtime/graph/grouped_row_shape.h>
#include <shelf/runtime/program/moe_plan_scratch.h>

#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>

namespace shelf {
namespace qwen4exp {

namespace {

namespace q35 = shelf::qwen35;
namespace qhy = shelf::qwen_hybrid;
namespace q35r = shelf::runtime;

std::mutex prefetched_ple_mutex;
std::unordered_map<std::string, std::shared_ptr<const PleTable>> prefetched_ple;

using ::shelf::models::LoadedModel;
using ::shelf::models::TpRankModel;

struct Qwen4ExpStatePoolLayouts {
    bool uses_qsa = false;
    bool uses_ple_conv = false;
    ::shelf::state::QsaKeyStatePoolLayout qsa{};
    ::shelf::state::PleConvStatePoolLayout ple_conv{};
};

Qwen4ExpStatePoolLayouts qwen4exp_state_pool_layouts(
    const Qwen4ExpTextConfig& cfg, std::uint32_t max_context_tokens,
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
    Qwen4ExpStatePoolLayouts layouts;
    layouts.uses_qsa = attention_layers != 0u;
    if (layouts.uses_qsa) {
        const std::uint32_t ratio = static_cast<std::uint32_t>(cfg.indexer.compress_ratio);
        const std::uint32_t blocks = (max_context_tokens + ratio - 1u) / ratio;
        layouts.qsa = ::shelf::state::QsaKeyStatePoolLayout::make(
            attention_layers, ::shelf::kernel::kQsaHeadDim, ratio, blocks);
    }
    layouts.uses_ple_conv = ple_layers != 0u;
    if (layouts.uses_ple_conv) {
        layouts.ple_conv = ::shelf::state::PleConvStatePoolLayout::make(
            ple_layers, static_cast<std::uint32_t>(cfg.hc_count * cfg.hidden_size));
    }
    return layouts;
}

class Qwen4ExpTpRankModel final : public TpRankModel {
public:
    Qwen4ExpTpRankModel(Qwen4ExpModel&& model,
                        ::shelf::runtime::TensorParallelContext&& context,
                        std::uint32_t max_context_tokens,
                        const ::shelf::runtime::PipelineStage& stage)
        : model_(std::move(model)), context_(context),
          max_context_tokens_(max_context_tokens) {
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
        if (model_.weights().host_experts != 0u) {
            cache_ = shelf::moe::ExpertCache::create(
                shelf::qwen4_hybrid::expert_residency(model_.weights()));
        }
    }

    const ::shelf::runtime::ModelGeometry& geometry() const override { return geometry_; }
    const q35::Qwen35TensorParallelContext& context() const override { return context_; }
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
    const shelf::weights::MatrixWeight* dflash_target_head() const override {
        return &model_.weights().lm_head;
    }
    const shelf::weights::MatrixWeight* embed_tokens() const override {
        return &model_.weights().embed_tokens;
    }

    std::uint64_t weight_bytes() const override {
        const Qwen4ExpRankWeights& w = model_.weights();
        std::uint64_t total = 0;
        if (!w.embed_tokens.host_resident) add_matrix(total, w.embed_tokens);
        add_matrix(total, w.lm_head);
        add_hyper(total, w.mixer);
        for (const auto& layer : w.layers) {
            add_hyper(total, layer.attn_hyper_connection);
            add_hyper(total, layer.mlp_hyper_connection);
            if (layer.attention.is_gdn) {
                add_matrix(total, layer.attention.in_proj_qkv);
                add_matrix(total, layer.attention.in_proj_z);
                add_matrix(total, layer.attention.in_proj_b);
                add_matrix(total, layer.attention.in_proj_a);
                add_matrix(total, layer.attention.out_proj);
            } else {
                add_matrix(total, layer.attention.q_proj);
                add_matrix(total, layer.attention.k_proj);
                add_matrix(total, layer.attention.v_proj);
                add_matrix(total, layer.attention.o_proj);
                add_matrix(total, layer.attention.index_qk_proj);
            }
            add_matrix(total, layer.mlp.router);
            add_matrix(total, layer.mlp.shared_gate);
            add_matrix(total, layer.mlp.shared_gate_proj);
            add_matrix(total, layer.mlp.shared_up_proj);
            add_matrix(total, layer.mlp.shared_down_proj);
            add_matrix(total, layer.mlp.gate_experts);
            add_matrix(total, layer.mlp.up_experts);
            add_matrix(total, layer.mlp.down_experts);
            if (layer.ple.present) {
                add_matrix(total, layer.ple.key_proj);
                add_matrix(total, layer.ple.value_proj);
            }
        }
        return total;
    }

    std::uint64_t host_pinned_bytes() const override {
        return model_.weights().host_pinned_bytes();
    }

    std::uint64_t host_offload_expert_bytes() const override {
        return model_.weights().host_expert_bytes();
    }

    std::uint64_t host_ple_table_bytes() const override {
        const auto& table = model_.ple_table();
        return table != nullptr ? table->host_bytes() : 0u;
    }

    std::size_t token_row_ffn_size() const override {
        return model_.text_config().ffn.shared_expert_intermediate_size;
    }

    std::size_t ffn_workspace_reserve_bytes(std::size_t max_batch_rows) const override {
        const auto& cfg = model_.text_config();
        const std::uint32_t local_experts = context_.local_num_experts;
        const std::uint32_t top_k = static_cast<std::uint32_t>(cfg.ffn.num_experts_per_tok);
        const std::uint32_t tokens = static_cast<std::uint32_t>(max_batch_rows);
        const std::uint32_t hidden = static_cast<std::uint32_t>(cfg.hidden_size);
        const std::uint32_t inter = context_.local_moe_intermediate_size;
        const std::uint32_t group_rows = ::shelf::runtime::grouped_row_capacity(
            tokens, ::shelf::runtime::GroupedRowShape{local_experts, top_k});
        std::size_t total = static_cast<std::size_t>(group_rows) * inter * 2u * 2u;
        total += static_cast<std::size_t>(group_rows) * hidden * 2u;
        const std::size_t rows = q35::runtime::qwen35_padded_row_count(tokens);
        const std::size_t blocks = qsa_blocks(cfg);
        const std::size_t mask_bytes = ((blocks + 31u) / 32u) * 4u;
        total += rows * ((mask_bytes + 15u) / 16u) * 16u;
        total += ::shelf::runtime::MoePlanScratch::make(tokens, local_experts, top_k).bytes();
        return total;
    }

    std::size_t executor_state_reserve_bytes(
        std::size_t max_scheduled_requests) const override {
        const auto layouts = qwen4exp_state_pool_layouts(model_.text_config(),
                                                         max_context_tokens_);
        const std::uint32_t slots = static_cast<std::uint32_t>(max_scheduled_requests);
        std::size_t total = 0u;
        if (layouts.uses_qsa)
            total += ::shelf::state::qsa_key_state_pool_bytes(slots, layouts.qsa).total();
        if (layouts.uses_ple_conv)
            total += ::shelf::state::ple_conv_state_pool_bytes(slots, layouts.ple_conv);
        return total;
    }

    bool uses_qsa_state() const override {
        return qwen4exp_state_pool_layouts(model_.text_config(), max_context_tokens_).uses_qsa;
    }

private:
    std::size_t qsa_blocks(const Qwen4ExpTextConfig& cfg) const {
        const std::size_t ratio = cfg.indexer.compress_ratio != 0u
                                      ? cfg.indexer.compress_ratio
                                      : 1u;
        return (max_context_tokens_ + ratio - 1u) / ratio;
    }

public:
    bool uses_exl3_linear() const override { return true; }

    std::size_t mtp_grouped_reserve_bytes(std::size_t rows,
                                          std::uint32_t max_context_tokens) const override {
        return mtp_grouped_executor_bytes(
            model_.text_config(), rows, max_context_tokens, context_.local_num_experts);
    }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        return qwen4_hybrid::exl3_linear_shape(model_.weights());
    }

    shelf::weights::Exl3LinearShape mtp_exl3_linear_shape() const override {
        return qwen4_hybrid::mtp_exl3_linear_shape(model_.weights());
    }

    shelf::Result<shelf::runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const shelf::runtime::mtp::MtpDrafterConfig& options) const override {
        const auto& cfg = model_.text_config();
        Qwen4ExpLowerOptions lower_options;
        lower_options.max_context_tokens = options.max_seq_len + 1u;
        lower_options.tp_size = context_.tp_size;
        lower_options.tp_rank = context_.tp_rank;
        lower_options.ep_size = context_.ep_size;
        lower_options.ep_rank = context_.ep_rank;
        lower_options.ep_enabled = context_.ep_enabled;
        lower_options.rope_attention_factor = options.rope_profile.attention_factor;
        auto lowered = lower_qwen4exp_mtp_to_primitives(
            cfg, model_.weights(), lower_options);
        if (!lowered.ok()) return lowered.status();
        shelf::runtime::mtp::MtpDrafterInput input;
        input.geometry = shelf::qwen_hybrid::make_mtp_draft_geometry(model_.text_config());
        input.embed_tokens = &model_.weights().embed_tokens;
        input.lowered = lowered.release();
        input.token_row_intermediate =
            static_cast<std::size_t>(cfg.ffn.shared_expert_intermediate_size);
        input.grouped_executor_bytes = mtp_grouped_executor_bytes(
            cfg, shelf::runtime::mtp::mtp_drafter_rows(options), 0u, context_.local_num_experts);
        input.exl3_linear_shape = mtp_exl3_linear_shape();
        input.hidden_width =
            static_cast<std::uint32_t>(cfg.hc_count * cfg.hidden_size);
        input.wide_hidden = true;
        return input;
    }

    std::uint32_t normed_token_hidden_width() const override {
        return static_cast<std::uint32_t>(model_.text_config().hc_count *
                                          model_.text_config().hidden_size);
    }

    Result<q35::ExecutorPlan> plan_executor(
        std::uint32_t max_sequences,
        const q35::ExecutorConfig& config) const override {
        auto plan_res = plan_qwen4exp_model_executor(model_, max_sequences, config);
        if (!plan_res.ok()) return plan_res.status();
        q35::ExecutorPlan plan = plan_res.release();
        if (cache_ != nullptr) {
            auto prev = std::move(plan.post_create);
            auto cache = cache_;
            plan.post_create = [prev = std::move(prev), cache](q35::Executor& ex) -> Status {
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

    Result<q35::Executor> create_executor(
        q35::SequenceSlotPool& sequence_pool, q35::GdnStatePool& gdn_state_pool,
        q35::PagedKVPool& kv_pool, gpu::GpuArena& arena,
        const q35::ExecutorConfig& config) const override {
        auto created = create_qwen4exp_model_executor(
            model_, sequence_pool, gdn_state_pool, kv_pool, arena, config);
        if (created.ok() && cache_ != nullptr) {
            auto cache = cache_;
            created.value().after_batch = [cache](hipStream_t stream) {
                return cache->step(stream);
            };
        }
        return created;
    }

    const Qwen4ExpModel* qwen4exp_model() const override { return &model_; }
    const shelf::weights::MatrixWeight* replicated_lm_head() const override {
        return &model_.weights().lm_head;
    }
    const shelf::weights::MatrixWeight* replicated_embed_tokens() const override {
        return &model_.weights().embed_tokens;
    }
    bool mtp_uses_per_rank_input() const override { return true; }

private:
    static void add_matrix(std::uint64_t& total, const weights::MatrixWeight& w) {
        if (w.encoding == weights::MatrixEncoding::Bf16) {
            total += static_cast<std::uint64_t>(w.rows) * w.cols * 2u;
            return;
        }
        const auto add = [&total](const gpu::Tensor& t) {
            if (t.ndim() == 0) return;
            std::size_t bytes = 0;
            if (t.required_span_bytes(bytes).ok()) total += bytes;
        };
        add(w.codes);
        add(w.scales);
        add(w.row_ref);
        add(w.compute_codes);
        add(w.exl3_rate_blocks);
        add(w.compute_scales_bf16);
        add(w.exl3_suh);
        add(w.exl3_svh);
        add(w.exl3_marker);
    }
    static void add_hyper(std::uint64_t& total,
                          const Qwen4ExpHyperConnectionWeights& h) {
        add_matrix(total, h.input_mix_down);
        add_matrix(total, h.input_mix_up);
        if (h.block_inject.rows != 0u) add_matrix(total, h.block_inject);
        total += h.hc_norm.ndim() == 0u ? 0u : h.hc_norm.dim(0) * 2u;
    }
    Qwen4ExpModel model_;
    ::shelf::runtime::TensorParallelContext context_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_;
    std::uint32_t max_context_tokens_ = 512u;
    std::shared_ptr<shelf::moe::ExpertCache> cache_;
};

}  // namespace

Result<q35::ModelDefinition> build_qwen4exp_model_definition(
    const Qwen4ExpModel& model,
    const q35::ExecutorConfig& config) {
    const auto& cfg = model.text_config();
    Qwen4ExpLowerOptions options;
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
    options.rope_attention_factor = static_cast<float>(config.rope_profile.attention_factor);
    options.hidden_taps = std::span<const std::uint32_t>(
        config.target_hidden_taps.data(), config.target_hidden_tap_count);
    options.expose_wide_hidden = config.emit_normed_token_hidden;
    options.stage = config.stage;
    options.looped_adapter = model.looped_adapter();
    options.loop_depth = config.loop_depth;
    options.loop_gate = config.loop_gate;
    options.loop_cd_alpha = config.loop_cd_alpha;
    auto lowered = lower_qwen4exp_to_primitives(cfg, model.weights(), options);
    if (!lowered.ok()) return lowered.status();

    q35::ExecutorConfig exec_config = config;
    std::uint32_t extra_gdn = 0u;
    std::uint32_t extra_attn = 0u;
    if (model.looped_adapter() != nullptr && config.loop_depth > 1u) {
        exec_config.loop_core_start = model.looped_adapter()->meta.core_start;
        exec_config.loop_core_end = model.looped_adapter()->meta.core_end;
        exec_config.loop_think_start_id = model.looped_adapter()->think_start_token_id;
        exec_config.loop_think_end_id = model.looped_adapter()->think_end_token_id;
        if (!config.stage.enabled &&
            exec_config.loop_core_end > exec_config.loop_core_start &&
            exec_config.loop_core_end <= cfg.num_hidden_layers) {
            const std::uint32_t extra_passes = config.loop_depth - 1u;
            for (std::uint32_t l = exec_config.loop_core_start;
                 l < exec_config.loop_core_end; ++l) {
                if (qhy::layer_is_gdn(cfg, l)) extra_gdn += extra_passes;
                else extra_attn += extra_passes;
            }
        }
    }

    q35::ExecutorModelInput input;
    input.model.geometry.hidden_size = cfg.hidden_size;
    input.model.geometry.vocab_size = cfg.vocab_size;
    input.model.geometry.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
    input.model.embed_tokens = &model.weights().embed_tokens;
    input.lowered = lowered.release();
    exec_config.rope.rotary_dim = static_cast<std::uint32_t>(
        static_cast<double>(cfg.attention_head_dim) * cfg.partial_rotary_factor);
    exec_config.rope.legacy_theta = cfg.rope_theta;
    exec_config.kv.head_dim = static_cast<std::uint32_t>(cfg.attention_head_dim);
    exec_config.kv.kv_heads = (config.tp != nullptr && config.tp->tp_size > 1)
        ? config.tp->local_key_value_heads
        : static_cast<std::uint32_t>(cfg.num_key_value_heads);
    exec_config.kv.num_attention_layers =
        ::shelf::qwen_hybrid::stage_attention_layers(cfg, config.stage) + extra_attn;
    exec_config.gdn_key_heads = cfg.linear_num_key_heads != 0u
        ? static_cast<std::uint32_t>(cfg.linear_num_key_heads) : 16u;
    exec_config.stop_tokens = cfg.stop_tokens;
    const std::string& identity = cfg.declared_text_model_type.empty()
        ? cfg.declared_model_type : cfg.declared_text_model_type;
    exec_config.default_verify_graph_cache = identity == "qwen3_5_qsa";
    const auto state_layouts = qwen4exp_state_pool_layouts(
        cfg, options.max_context_tokens, options.stage, extra_attn);
    input.uses_qsa_state = state_layouts.uses_qsa;
    input.qsa_layers = state_layouts.qsa.num_qsa_states;
    input.qsa_head_dim = state_layouts.qsa.head_dim;
    input.qsa_compress_ratio = state_layouts.qsa.compress_ratio;
    input.qsa_max_blocks = state_layouts.qsa.max_blocks;
    input.uses_ple_conv_state = state_layouts.uses_ple_conv;
    input.ple_conv_layers = state_layouts.ple_conv.num_ple_states;
    input.ple_conv_channels = state_layouts.ple_conv.channels;

    if (config.loop_depth > 1u) {
        const std::uint32_t expected_gdn_layers =
            ::shelf::qwen_hybrid::stage_gdn_layers(cfg, config.stage) + extra_gdn;
        const auto expected_gdn = ::shelf::qwen_hybrid::make_gdn_state_layout_local(
            cfg, expected_gdn_layers,
            config.tp != nullptr ? config.tp->local_gdn_key_heads
                                 : static_cast<std::uint32_t>(cfg.linear_num_key_heads),
            config.tp != nullptr ? config.tp->local_gdn_value_heads
                                 : static_cast<std::uint32_t>(cfg.linear_num_value_heads));
        const std::uint32_t expected_attn_layers = exec_config.kv.num_attention_layers;
        const std::uint32_t expected_kv_heads = exec_config.kv.kv_heads;
        const std::uint32_t expected_head_dim = exec_config.kv.head_dim;
        exec_config.validate_geometry = [expected_gdn_layers, expected_gdn,
                                         expected_attn_layers, expected_kv_heads,
                                         expected_head_dim](
            const ::shelf::state::GdnStatePoolLayout& actual_gdn,
            const ::shelf::state::PagedKVPool& kv_pool) -> Status {
            const bool empty_gdn =
                actual_gdn.num_gdn_states == 0u && expected_gdn_layers == 0u;
            if (!empty_gdn &&
                (actual_gdn.num_gdn_states != expected_gdn.num_gdn_states ||
                 actual_gdn.conv_dim != expected_gdn.conv_dim ||
                 actual_gdn.conv_history != expected_gdn.conv_history ||
                 actual_gdn.num_v_heads != expected_gdn.num_v_heads ||
                 actual_gdn.head_k != expected_gdn.head_k ||
                 actual_gdn.head_v != expected_gdn.head_v)) {
                return Status::invalid_argument(
                    "Qwen4Exp GDN state pool geometry does not match looped config",
                    __FILE__, __LINE__);
            }
            if (kv_pool.num_attention_layers() != expected_attn_layers ||
                kv_pool.kv_heads() != expected_kv_heads ||
                kv_pool.head_dim() != expected_head_dim) {
                return Status::invalid_argument(
                    "Qwen4Exp KV pool geometry does not match looped config",
                    __FILE__, __LINE__);
            }
            return Status::make_ok();
        };
    }

    q35::ModelDefinition definition;
    definition.input = std::move(input);
    definition.config = std::move(exec_config);
    if (state_layouts.uses_ple_conv) {
        const auto& ple_table = model.ple_table();
        const std::uint32_t hidden = static_cast<std::uint32_t>(cfg.hidden_size);
        definition.post_create = [ple_table, hidden](q35::Executor& ex) -> Status {
            auto runtime = PleInputRuntime::create(ple_table, hidden);
            if (runtime == nullptr) {
                return Status::invalid_state("PLE input runtime is empty", __FILE__, __LINE__);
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

Result<q35::ExecutorPlan> plan_qwen4exp_model_executor(
    const Qwen4ExpModel& model,
    std::uint32_t max_sequences,
    const q35::ExecutorConfig& config) {
    auto definition = build_qwen4exp_model_definition(model, config);
    if (!definition.ok()) return definition.status();
    return q35::plan_executor(std::move(definition.release()), max_sequences);
}

Result<q35::Executor> create_qwen4exp_model_executor(
    const Qwen4ExpModel& model,
    q35::SequenceSlotPool& sequence_pool,
    q35::GdnStatePool& gdn_state_pool,
    q35::PagedKVPool& kv_pool,
    gpu::GpuArena& arena,
    const q35::ExecutorConfig& config) {
    auto plan_res = plan_qwen4exp_model_executor(
        model, sequence_pool.max_sequences(), config);
    if (!plan_res.ok()) return plan_res.status();
    return q35::create_executor_from_plan(
        plan_res.release(), sequence_pool, gdn_state_pool, kv_pool, arena);
}


Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_qwen4exp_tp_rank_model(
    const q35r::TpRankRuntimeConfig& config, gpu::GpuArena& arena, hipStream_t stream) {
    auto text_config = read_qwen4exp_text_config(config.model_dir);
    if (!text_config.ok()) return text_config.status();
    const auto& cfg = text_config.value();
    const bool heads_divide_ep =
        config.ep_size > 1u &&
        (cfg.num_attention_heads % config.ep_size) == 0u &&
        (cfg.num_key_value_heads % config.ep_size) == 0u &&
        (cfg.linear_num_key_heads % config.ep_size) == 0u &&
        (cfg.linear_num_value_heads % config.ep_size) == 0u;
    const bool axes_overlap =
        config.ep_enabled && config.tp_size == 1u && heads_divide_ep;
    const std::uint32_t backbone_tp_size =
        axes_overlap ? config.ep_size : config.tp_size;
    const std::uint32_t backbone_tp_rank =
        axes_overlap ? config.ep_rank : config.tp_rank;
    Qwen4ExpLoadOptions load_options;
    load_options.load_mtp = config.load_mtp_layers;
    load_options.mtp_split = config.mtp_split || (axes_overlap && config.load_mtp_layers);
    load_options.ep_size = config.ep_size;
    load_options.ep_rank = config.ep_rank;
    load_options.ep_enabled = config.ep_enabled;
    load_options.backbone_tp_size = backbone_tp_size;
    load_options.backbone_tp_rank = backbone_tp_rank;
    if (const char* host_experts = std::getenv("SHELF_MOE_HOST_EXPERTS")) {
        load_options.moe_host_experts =
            static_cast<std::uint32_t>(std::strtoul(host_experts, nullptr, 10));
    }
    if (const char* lm_head_int8 = std::getenv("SHELF_LM_HEAD_INT8")) {
        load_options.quantize_lm_head_int8_w32 =
            std::strtoul(lm_head_int8, nullptr, 10) != 0u;
    }
    auto model = Qwen4ExpModel::load_from_safetensors(
        config.model_dir, config.tp_size, config.tp_rank, arena, stream,
        load_options, config.ep_size, config.ep_rank);
    if (!model.ok()) return model.status();

    ::shelf::runtime::TensorParallelContext context;
    context.tp_size = backbone_tp_size;
    context.tp_rank = backbone_tp_rank;
    context.local_attention_heads =
        static_cast<std::uint32_t>(cfg.num_attention_heads / backbone_tp_size);
    context.local_key_value_heads =
        static_cast<std::uint32_t>(cfg.num_key_value_heads / backbone_tp_size);
    context.local_gdn_key_heads =
        static_cast<std::uint32_t>(cfg.linear_num_key_heads / backbone_tp_size);
    context.local_gdn_value_heads =
        static_cast<std::uint32_t>(cfg.linear_num_value_heads / backbone_tp_size);
    context.local_vocab_size = static_cast<std::uint32_t>(cfg.vocab_size);
    context.vocab_parallel_lm_head = false;
    context.ep_size = config.ep_size;
    context.ep_rank = config.ep_rank;
    context.ep_enabled = config.ep_enabled;
    context.axes_overlap = axes_overlap;
    context.expert_tp_size = config.tp_size;
    context.expert_tp_rank = config.tp_rank;
    context.global_num_experts = static_cast<std::uint32_t>(cfg.ffn.num_experts);
    if (config.ep_size == 0u || config.ep_rank >= config.ep_size ||
        (cfg.ffn.num_experts % config.ep_size) != 0u) {
        return Status::unsupported("Qwen4Exp experts must divide by ep_size", __FILE__,
                                   __LINE__);
    }
    context.local_num_experts =
        static_cast<std::uint32_t>(cfg.ffn.num_experts / config.ep_size);
    context.expert_begin = config.ep_rank * context.local_num_experts;
    context.local_shared_expert_intermediate_size =
        static_cast<std::uint32_t>(cfg.ffn.shared_expert_intermediate_size);
    if ((cfg.ffn.moe_intermediate_size % config.tp_size) != 0u) {
        return Status::unsupported(
            "Qwen4Exp routed expert intermediate size must divide by tp_size", __FILE__,
            __LINE__);
    }
    context.local_moe_intermediate_size =
        static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size / config.tp_size);

    return std::unique_ptr<::shelf::runtime::TpRankModel>(
        std::make_unique<Qwen4ExpTpRankModel>(model.release(), std::move(context),
                                             config.max_seq_len + 1u,
                                             config.pipeline_stage));
}


void prefetch_ple_table(const std::string& model_dir) {
    auto config_result = read_qwen4exp_text_config(model_dir);
    if (!config_result.ok()) return;
    auto table = PleTable::load_shared(model_dir, config_result.value());
    if (!table.ok()) return;
    std::lock_guard<std::mutex> lock(prefetched_ple_mutex);
    prefetched_ple[model_dir] = table.release();
}

void release_prefetched_ple_table() {
    std::lock_guard<std::mutex> lock(prefetched_ple_mutex);
    prefetched_ple.clear();
}

}  // namespace qwen4exp
}  // namespace shelf
