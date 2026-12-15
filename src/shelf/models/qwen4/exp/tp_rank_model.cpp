#include <shelf/models/qwen4/exp/tp_rank_model.h>
#include <shelf/core/runtime_tuning.h>

#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/models/qwen4/moe/expert_residency.h>
#include <shelf/models/qwen4/model/executor_footprint.h>
#include <shelf/models/common/qwen_hybrid/mtp_draft_geometry.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/models/common/moe/expert_cache.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>
#include <shelf/models/qwen4/exp/executor_definition.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/mcu_batch_mtp.h>
#include <shelf/models/qwen4/model/mtp_verify.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/models/qwen4/model/state_pool_layouts.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/runtime/graph/grouped_row_shape.h>
#include <shelf/runtime/program/moe_plan_scratch.h>

#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>

namespace shelf {
namespace qwen4 {
namespace exp {

namespace {

namespace qhy = shelf::qwen_hybrid;

std::mutex prefetched_ple_mutex;
std::unordered_map<std::string, std::shared_ptr<const PleTable>> prefetched_ple;

using ::shelf::models::TpRankModel;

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
                shelf::qwen4::expert_residency(model_.weights()));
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
        for (std::size_t li = 0; li < w.layers.size(); ++li) {
            const auto& layer = w.layers[li];
            const auto& ffn = w.ffn[li];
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
            add_matrix(total, ffn.router);
            add_matrix(total, ffn.shared_gate);
            add_matrix(total, ffn.shared_gate_proj);
            add_matrix(total, ffn.shared_up_proj);
            add_matrix(total, ffn.shared_down_proj);
            add_matrix(total, ffn.gate_experts);
            add_matrix(total, ffn.up_experts);
            add_matrix(total, ffn.down_experts);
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


    std::size_t prefix_capture_reserve_bytes(
        std::size_t max_scheduled_requests) const override {
        const auto layouts = qwen4::qwen4_state_pool_layouts(model_.text_config(),
                                                         max_context_tokens_);
        const std::uint32_t slots = static_cast<std::uint32_t>(max_scheduled_requests);
        std::size_t total = 0u;
        if (layouts.uses_qsa)
            total += state::qsa_key_state_pool_bytes(
                slots, layouts.qsa, state::QsaPoolStorage::PrefixCapture).total();
        if (layouts.uses_ple_conv)
            total += ::shelf::state::ple_conv_state_pool_bytes(slots, layouts.ple_conv);
        return total;
    }

    bool uses_qsa_state() const override {
        return qwen4::qwen4_state_pool_layouts(model_.text_config(), max_context_tokens_).uses_qsa;
    }

private:
    std::size_t qsa_blocks(const Qwen4TextConfig& cfg) const {
        const std::size_t ratio = cfg.indexer.compress_ratio != 0u
                                      ? cfg.indexer.compress_ratio
                                      : 1u;
        return (max_context_tokens_ + ratio - 1u) / ratio;
    }

public:
    bool uses_exl3_linear() const override { return true; }

    std::size_t mtp_grouped_reserve_bytes(std::size_t rows,
                                          std::uint32_t max_context_tokens) const override {
        const std::uint32_t experts = model_.weights().mtp_split
            ? context_.local_num_experts
            : context_.global_num_experts;
        return ::shelf::qwen4::mtp_grouped_executor_bytes(
            model_.text_config(), rows, max_context_tokens, experts);
    }

    ::shelf::runtime::mtp::MtpDraftGeometry mtp_draft_geometry() const override {
        return shelf::qwen_hybrid::make_mtp_draft_geometry(model_.text_config());
    }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        return qwen4::exl3_linear_shape(model_.weights());
    }

    shelf::weights::Exl3LinearShape mtp_exl3_linear_shape() const override {
        return qwen4::mtp_exl3_linear_shape(model_.weights());
    }

    shelf::Result<shelf::runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const shelf::runtime::mtp::MtpDrafterConfig& options) const override {
        const auto& cfg = model_.text_config();
        Qwen4LowerOptions lower_options;
        lower_options.max_context_tokens = options.max_seq_len + 1u;
        const bool mtp_split = model_.weights().mtp_split;
        lower_options.tp_size = mtp_split ? context_.tp_size : 1u;
        lower_options.tp_rank = mtp_split ? context_.tp_rank : 0u;
        lower_options.ep_size = mtp_split ? context_.ep_size : 1u;
        lower_options.ep_rank = mtp_split ? context_.ep_rank : 0u;
        lower_options.ep_enabled = mtp_split && context_.ep_enabled;
        lower_options.expert_tp_size = mtp_split ? context_.expert_tp_size : 1u;
        lower_options.expert_tp_rank = mtp_split ? context_.expert_tp_rank : 0u;
        lower_options.lm_head_tp_size = mtp_split ? context_.lm_head_tp_size : 1u;
        lower_options.lm_head_tp_rank = mtp_split ? context_.lm_head_tp_rank : 0u;
        lower_options.lm_head_ep_scope = mtp_split && context_.lm_head_ep_scope;
        lower_options.rope_attention_factor = options.rope_profile.attention_factor;
        auto lowered = lower_qwen4_mtp_to_primitives(
            cfg, model_.weights(), lower_options);
        if (!lowered.ok()) return lowered.status();
        shelf::runtime::mtp::MtpDrafterInput input;
        input.geometry = shelf::qwen_hybrid::make_mtp_draft_geometry(model_.text_config());
        input.embed_tokens = &model_.weights().embed_tokens;
        input.lowered = lowered.release();
        input.token_row_intermediate =
            static_cast<std::size_t>(cfg.ffn.shared_expert_intermediate_size);
        input.grouped_executor_bytes = mtp_grouped_reserve_bytes(
            shelf::runtime::mtp::mtp_drafter_rows(options), lower_options.max_context_tokens);
        input.exl3_linear_shape = mtp_exl3_linear_shape();
        input.hidden_width =
            static_cast<std::uint32_t>(cfg.hc_count * cfg.hidden_size);
        input.wide_hidden = true;
        input.batch_backend = shelf::qwen4::mcu_batch_mtp_backend();
        input.async_verify = shelf::qwen4::mtp_async_verify_profile(cfg);
        return input;
    }

    std::uint32_t normed_token_hidden_width() const override {
        return static_cast<std::uint32_t>(model_.text_config().hc_count *
                                          model_.text_config().hidden_size);
    }

    Result<::shelf::runtime::ModelDefinition> build_model_definition(
        const ::shelf::runtime::ExecutorConfig& config) const override {
        auto definition = build_qwen4exp_model_definition(model_, config);
        if (!definition.ok() || cache_ == nullptr) return definition;
        auto prev = std::move(definition.value().post_create);
        auto cache = cache_;
        definition.value().post_create = [prev = std::move(prev),
                                          cache](::shelf::runtime::Executor& ex) -> Status {
            if (prev) {
                Status st = prev(ex);
                if (!st.ok()) return st;
            }
            ex.after_batch = [cache](hipStream_t stream) {
                return cache->step(stream);
            };
            return Status::make_ok();
        };
        return definition;
    }

    const Qwen4ExpModel* qwen4exp_model() const override { return &model_; }
    const shelf::weights::MatrixWeight* replicated_lm_head() const override {
        return model_.weights().lm_head.partition.has_value() ? nullptr
                                                              : &model_.weights().lm_head;
    }
    const shelf::weights::MatrixWeight* replicated_embed_tokens() const override {
        return &model_.weights().embed_tokens;
    }
    bool mtp_uses_per_rank_input() const override { return model_.weights().mtp_split; }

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
        add(w.exl3_rate_blocks);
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

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_qwen4exp_tp_rank_model(
    const ::shelf::runtime::TpRankRuntimeConfig& config, gpu::GpuArena& arena, hipStream_t stream) {
    auto text_config = moe::read_qwen4_moe_text_config(config.model_dir);
    if (!text_config.ok()) return text_config.status();
    const auto& cfg = text_config.value();
    const auto heads_divide = [&](std::uint32_t d) {
        return d > 1u &&
               (cfg.num_attention_heads % d) == 0u &&
               (cfg.num_key_value_heads % d) == 0u &&
               (cfg.linear_num_key_heads % d) == 0u &&
               (cfg.linear_num_value_heads % d) == 0u;
    };
    bool axes_overlap = false;
    std::uint32_t backbone_tp_size = config.tp_size;
    std::uint32_t backbone_tp_rank = config.tp_rank;
    if (config.backbone_tp_size > 1u) {
        if (!config.ep_enabled || config.tp_size != 1u ||
            (config.ep_size % config.backbone_tp_size) != 0u) {
            return Status::invalid_argument(
                "Qwen4Exp backbone_tp_size requires ep_enabled with tp_size == 1 and ep_size divisible by backbone_tp_size",
                __FILE__, __LINE__);
        }
        if (!heads_divide(config.backbone_tp_size)) {
            return Status::unsupported(
                "Qwen4Exp attention and GDN heads must divide by backbone_tp_size",
                __FILE__, __LINE__);
        }
        if (config.backbone_tp_rank >= config.backbone_tp_size) {
            return Status::invalid_argument("Qwen4Exp backbone_tp_rank out of range", __FILE__,
                                            __LINE__);
        }
        backbone_tp_size = config.backbone_tp_size;
        backbone_tp_rank = config.backbone_tp_rank;
        axes_overlap = config.backbone_tp_size == config.ep_size;
    } else if (config.backbone_tp_size == 0u) {
        axes_overlap = config.ep_enabled && config.tp_size == 1u && heads_divide(config.ep_size);
        backbone_tp_size = axes_overlap ? config.ep_size : config.tp_size;
        backbone_tp_rank = axes_overlap ? config.ep_rank : config.tp_rank;
    }
    const bool ep_world_head = config.ep_enabled && config.tp_size == 1u && config.ep_size == 4u;
    const std::uint32_t req_lm_head_tp_size = ep_world_head ? config.ep_size : backbone_tp_size;
    const std::uint32_t req_lm_head_tp_rank = ep_world_head ? config.ep_rank : backbone_tp_rank;
    Qwen4ExpLoadOptions load_options;
    load_options.stage = config.pipeline_stage;
    load_options.load_mtp = config.load_mtp_layers;
    load_options.mtp_split =
        config.mtp_split ||
        (((config.tp_size == 2u && !config.ep_enabled && cfg.hidden_size == 2048u &&
           heads_divide(2u)) || (config.ep_enabled && config.tp_size == 1u)) &&
         config.load_mtp_layers);
    load_options.ep_size = config.ep_size;
    load_options.ep_rank = config.ep_rank;
    load_options.ep_enabled = config.ep_enabled;
    load_options.backbone_tp_size = backbone_tp_size;
    load_options.backbone_tp_rank = backbone_tp_rank;
    load_options.lm_head_tp_size = req_lm_head_tp_size;
    load_options.lm_head_tp_rank = req_lm_head_tp_rank;
    const auto& tuning = shelf::core::process_runtime_tuning();
    if (tuning.moe_host_experts != 0u) {
        load_options.moe_host_experts = tuning.moe_host_experts;
    } else if (const char* host_experts = std::getenv("SHELF_MOE_HOST_EXPERTS")) {
        load_options.moe_host_experts =
            static_cast<std::uint32_t>(std::strtoul(host_experts, nullptr, 10));
    }
    if (tuning.lm_head_int8.has_value()) {
        load_options.quantize_lm_head_int8_w32 = *tuning.lm_head_int8;
    } else if (const char* lm_head_int8 = std::getenv("SHELF_LM_HEAD_INT8")) {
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
    if (cfg.num_key_value_heads == 0u ||
        ((cfg.num_key_value_heads % backbone_tp_size) != 0u &&
         (backbone_tp_size % cfg.num_key_value_heads) != 0u)) {
        return Status::unsupported(
            "Qwen4Exp num_key_value_heads must divide by or divide backbone_tp_size",
            __FILE__, __LINE__);
    }
    context.local_key_value_heads = (cfg.num_key_value_heads >= backbone_tp_size)
        ? static_cast<std::uint32_t>(cfg.num_key_value_heads / backbone_tp_size)
        : 1u;
    context.local_gdn_key_heads =
        static_cast<std::uint32_t>(cfg.linear_num_key_heads / backbone_tp_size);
    context.local_gdn_value_heads =
        static_cast<std::uint32_t>(cfg.linear_num_value_heads / backbone_tp_size);
    if (model.value().weights().lm_head.partition.has_value()) {
        const auto& part = model.value().weights().lm_head.partition.value();
        context.vocab_parallel_lm_head = true;
        context.local_vocab_size = model.value().weights().lm_head.rows;
        context.lm_head_tp_size = part.count;
        context.lm_head_tp_rank = part.index;
        context.lm_head_ep_scope = ep_world_head;
    } else {
        context.local_vocab_size = static_cast<std::uint32_t>(cfg.vocab_size);
        context.vocab_parallel_lm_head = false;
        context.lm_head_tp_size = 1u;
        context.lm_head_tp_rank = 0u;
        context.lm_head_ep_scope = false;
    }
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
    const std::size_t first_layer = config.pipeline_stage.enabled
        ? static_cast<std::size_t>(config.pipeline_stage.layer_lo())
        : 0u;
    const bool mod4_experts =
        first_layer < model.value().weights().ffn.size() &&
        model.value().weights().ffn[first_layer].gate_experts.exl3_mod4_packed != 0u &&
        shelf::quantization::exl3::exl3_mod4_needed(
            static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size), config.tp_size);
    if (!mod4_experts && (cfg.ffn.moe_intermediate_size % config.tp_size) != 0u) {
        return Status::unsupported(
            "Qwen4Exp routed expert intermediate size must divide by tp_size", __FILE__,
            __LINE__);
    }
    context.local_moe_intermediate_size = mod4_experts
        ? shelf::quantization::exl3::exl3_mod4_max_local_width(
              static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size), config.tp_size)
        : static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size / config.tp_size);

    return std::unique_ptr<::shelf::runtime::TpRankModel>(
        std::make_unique<Qwen4ExpTpRankModel>(model.release(), std::move(context),
                                             config.max_seq_len + 1u,
                                             config.pipeline_stage));
}

void prefetch_ple_table(const std::string& model_dir) {
    auto config_result = moe::read_qwen4_moe_text_config(model_dir);
    if (!config_result.ok()) return;
    auto geometry = qwen4::make_qwen4_ple_geometry(config_result.value());
    if (!geometry.ok()) return;
    if (qwen_backbone::defer_ple_prefetch(geometry.value())) return;
    auto table = PleTable::load_shared(model_dir, geometry.value());
    if (!table.ok()) return;
    std::lock_guard<std::mutex> lock(prefetched_ple_mutex);
    prefetched_ple[model_dir] = table.release();
}

void release_prefetched_ple_table() {
    std::lock_guard<std::mutex> lock(prefetched_ple_mutex);
    prefetched_ple.clear();
}

}  // namespace exp
}  // namespace qwen4
}  // namespace shelf
