#include <shelf/models/qwen4/model/ple_geometry.h>
#include <shelf/models/common/qwen_hybrid/mtp_draft_geometry.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/models/qwen4/moe/tp_rank_model.h>
#include <shelf/core/runtime_tuning.h>

#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/kernels/optimized/qsa.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/model/mcu_batch_mtp.h>
#include <shelf/models/common/qwen_hybrid/gdn_state_layout.h>
#include <shelf/models/common/qwen_hybrid/tensor_partition.h>
#include <shelf/runtime/executor.h>
#include <shelf/runtime/executor_footprint.h>
#include <shelf/runtime/tp/tensor_parallel.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/moe/model.h>
#include <shelf/models/qwen4/moe/executor_definition.h>
#include <shelf/models/qwen4/model/executor_footprint.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/runtime/graph/grouped_row_shape.h>
#include <shelf/runtime/mtp/mtp_drafter.h>
#include <shelf/runtime/program/moe_plan_scratch.h>

#include <memory>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>

namespace shelf {
namespace qwen4 {
namespace moe {

namespace {

namespace q35r = shelf::runtime;
namespace qhy = shelf::qwen_hybrid;

std::mutex prefetched_ple_mutex;
std::unordered_map<std::string, std::shared_ptr<const qwen_backbone::PleTable>> prefetched_ple;

using ::shelf::models::TpRankModel;

class Qwen4MoeTpRankModel final : public TpRankModel {
public:
    Qwen4MoeTpRankModel(Qwen4MoeModel&& model,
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
            context_.local_gdn_value_heads);}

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
        const RankWeights& w = model_.weights();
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

    std::uint64_t host_ple_table_bytes() const override {
        const auto& table = model_.ple_table();
        return table != nullptr ? table->host_bytes() : 0u;
    }

    std::size_t token_row_ffn_size() const override {
        return model_.text_config().ffn.shared_expert_intermediate_size;
    }


    std::size_t prefix_capture_reserve_bytes(
        std::size_t max_scheduled_requests) const override {
        const auto layouts = state_layouts(model_.text_config(), max_context_tokens_);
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
        return state_layouts(model_.text_config(), max_context_tokens_).uses_qsa;
    }

private:
    struct Layouts {
        bool uses_qsa = false;
        bool uses_ple_conv = false;
        ::shelf::state::QsaKeyStatePoolLayout qsa{};
        ::shelf::state::PleConvStatePoolLayout ple_conv{};
    };

    static Layouts state_layouts(const qwen4::Qwen4TextConfig& cfg,
                                 std::uint32_t max_context_tokens) {
        Layouts out;
        const auto counts = qhy::count_layer_topology(cfg);
        out.uses_qsa = counts.attention_layers != 0u;
        if (out.uses_qsa) {
            const std::uint32_t ratio =
                static_cast<std::uint32_t>(cfg.indexer.compress_ratio);
            const std::uint32_t blocks = (max_context_tokens + ratio - 1u) / ratio;
            out.qsa = ::shelf::state::QsaKeyStatePoolLayout::make(
                static_cast<std::uint32_t>(counts.attention_layers),
                static_cast<std::uint32_t>(cfg.indexer.head_dim), ratio, blocks);
        }
        const std::uint32_t ple_layers =
            static_cast<std::uint32_t>(cfg.ple.layer_ids.size());
        out.uses_ple_conv = ple_layers != 0u;
        if (out.uses_ple_conv) {
            out.ple_conv = ::shelf::state::PleConvStatePoolLayout::make(
                ple_layers, static_cast<std::uint32_t>(cfg.hc_count * cfg.hidden_size));
        }
        return out;
    }

    std::size_t qsa_blocks(const qwen4::Qwen4TextConfig& cfg) const {
        const std::size_t ratio = cfg.indexer.compress_ratio != 0u
                                      ? cfg.indexer.compress_ratio
                                      : 1u;
        return (max_context_tokens_ + ratio - 1u) / ratio;
    }

public:
    bool uses_exl3_linear() const override {
        return model_.weights().lm_head.encoding == shelf::weights::MatrixEncoding::Exl3 ||
               model_.weights().mtp.fc_hidden.encoding == shelf::weights::MatrixEncoding::Exl3;
    }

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

    shelf::weights::Exl3LinearShape mtp_exl3_linear_shape() const override {
        return qwen4::moe::mtp_exl3_linear_shape(model_.weights());
    }

    shelf::Result<shelf::runtime::mtp::MtpDrafterInput> mtp_drafter_input(
        const shelf::runtime::mtp::MtpDrafterConfig& options) const override {
        const auto& cfg = model_.text_config();
        qwen4::Qwen4LowerOptions lower_options;
        lower_options.max_context_tokens = options.max_seq_len + 1u;
        const bool mtp_split = model_.weights().mtp_split;
        lower_options.tp_size = mtp_split ? context_.tp_size : 1u;
        lower_options.tp_rank = mtp_split ? context_.tp_rank : 0u;
        lower_options.ep_size = mtp_split ? context_.ep_size : 1u;
        lower_options.ep_rank = mtp_split ? context_.ep_rank : 0u;
        lower_options.ep_enabled = mtp_split && context_.ep_enabled;
        lower_options.expert_tp_size = mtp_split ? context_.expert_tp_size : 1u;
        lower_options.expert_tp_rank = mtp_split ? context_.expert_tp_rank : 0u;
        lower_options.rope_attention_factor = options.rope_profile.attention_factor;
        auto lowered = qwen4::lower_qwen4_mtp_to_primitives(
            model_.text_config(), model_.weights(), lower_options);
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
        return input;
    }

    std::uint32_t normed_token_hidden_width() const override {
        return static_cast<std::uint32_t>(model_.text_config().hc_count *
                                          model_.text_config().hidden_size);
    }

    Result<::shelf::runtime::ModelDefinition> build_model_definition(
        const ::shelf::runtime::ExecutorConfig& config) const override {
        return ::shelf::qwen4::moe::build_model_definition(model_, config);
    }

    const Qwen4MoeModel* qwen4moe_model() const override { return &model_; }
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
            total += static_cast<std::uint64_t>(w.rows) * w.cols * 2u *
                     (w.experts == 0u ? 1u : w.experts);
            return;
        }
        const auto add = [&total](const gpu::Tensor& t) {
            if (t.ndim() == 0) return;
            std::size_t bytes = 0;
            if (t.required_span_bytes(bytes).ok()) total += bytes;
        };
        add(w.codes);
        add(w.scales);
        add(w.exl3_suh);
        add(w.exl3_svh);
        add(w.exl3_marker);
    }
    static void add_hyper(std::uint64_t& total,
                          const qwen4::Qwen4HyperConnectionWeights& h) {
        add_matrix(total, h.input_mix_down);
        add_matrix(total, h.input_mix_up);
        if (h.block_inject.rows != 0u) add_matrix(total, h.block_inject);
        total += h.hc_norm.ndim() == 0u ? 0u : h.hc_norm.dim(0) * 2u;
    }

    Qwen4MoeModel model_;
    ::shelf::runtime::TensorParallelContext context_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_;
    std::uint32_t max_context_tokens_ = 512u;
};

}  // namespace

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_qwen4moe_tp_rank_model(
    const q35r::TpRankRuntimeConfig& config, gpu::GpuArena& arena, hipStream_t stream) {
    auto text_config = qwen4::moe::read_qwen4_moe_text_config(config.model_dir);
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
    LoadOptions load_options;
    load_options.load_mtp = config.load_mtp_layers;
    load_options.mtp_split = config.mtp_split || (axes_overlap && config.load_mtp_layers);
    load_options.ep_size = config.ep_size;
    load_options.ep_rank = config.ep_rank;
    load_options.ep_enabled = config.ep_enabled;
    load_options.backbone_tp_size = backbone_tp_size;
    load_options.backbone_tp_rank = backbone_tp_rank;
    const auto& tuning = shelf::core::process_runtime_tuning();
    if (tuning.lm_head_int8.has_value()) {
        load_options.quantize_lm_head_int8_w32 = *tuning.lm_head_int8;
    } else if (const char* lm_head_int8 = std::getenv("SHELF_LM_HEAD_INT8")) {
        load_options.quantize_lm_head_int8_w32 =
            std::strtoul(lm_head_int8, nullptr, 10) != 0u;
    }
    auto model = Qwen4MoeModel::load_from_safetensors(
        config.model_dir, config.tp_size, config.tp_rank, arena, stream, load_options,
        config.ep_size, config.ep_rank);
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
        return Status::unsupported("qwen4_moe experts must divide by ep_size", __FILE__,
                                   __LINE__);
    }
    context.local_num_experts =
        static_cast<std::uint32_t>(cfg.ffn.num_experts / config.ep_size);
    context.expert_begin = config.ep_rank * context.local_num_experts;
    context.local_shared_expert_intermediate_size =
        static_cast<std::uint32_t>(cfg.ffn.shared_expert_intermediate_size);
    if ((cfg.ffn.moe_intermediate_size % config.tp_size) != 0u) {
        return Status::unsupported(
            "qwen4_moe routed expert intermediate size must divide by tp_size",
            __FILE__, __LINE__);
    }
    context.local_moe_intermediate_size =
        static_cast<std::uint32_t>(cfg.ffn.moe_intermediate_size / config.tp_size);

    return std::unique_ptr<::shelf::runtime::TpRankModel>(
        std::make_unique<Qwen4MoeTpRankModel>(model.release(), std::move(context),
                                             config.max_seq_len + 1u,
                                             config.pipeline_stage));
}


void prefetch_ple_table(const std::string& model_dir) {
    auto config_result = qwen4::moe::read_qwen4_moe_text_config(model_dir);
    if (!config_result.ok()) return;
    auto geometry = qwen4::make_qwen4_ple_geometry(config_result.value());
    if (!geometry.ok()) return;
    auto table = qwen_backbone::PleTable::load_shared(model_dir, geometry.value());
    if (!table.ok()) return;
    std::lock_guard<std::mutex> lock(prefetched_ple_mutex);
    prefetched_ple[model_dir] = table.release();
}

void release_prefetched_ple_table() {
    std::lock_guard<std::mutex> lock(prefetched_ple_mutex);
    prefetched_ple.clear();
}

}  // namespace moe
}  // namespace qwen4
}  // namespace shelf
