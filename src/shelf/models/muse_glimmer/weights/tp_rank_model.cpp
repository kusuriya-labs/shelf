#include <shelf/models/muse_glimmer/weights/tp_rank_model.h>

#include <shelf/models/muse_glimmer/kernels/sparse_attention.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/muse_glimmer/model/executor_definition.h>
#include <shelf/models/muse_glimmer/weights/model_weights.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/weights/weight_bytes.h>

#include <memory>
#include <utility>

namespace shelf::muse_glimmer {
namespace {

using ::shelf::weights::add_matrix_bytes;

std::uint32_t effective_attention_layers_for(const Config& cfg) noexcept {
    std::uint32_t num_global = 0u;
    std::uint32_t num_swa = 0u;
    for (std::size_t i = 0u; i < cfg.num_hidden_layers; ++i) {
        if (cfg.is_sliding(i)) ++num_swa;
        else ++num_global;
    }
    return (num_swa > 0u && num_global > 0u)
        ? num_global
        : static_cast<std::uint32_t>(cfg.num_hidden_layers);
}

class MuseGlimmerTpRankModel final : public shelf::models::TpRankModel {
public:
    MuseGlimmerTpRankModel(MuseGlimmerModel&& model,
                           ::shelf::runtime::TensorParallelContext&& context)
        : model_(std::move(model)), context_(context) {
        const auto& cfg = model_.config;
        geometry_.hidden_size = cfg.hidden_size;
        geometry_.vocab_size = cfg.vocab_size;
        geometry_.num_layers = static_cast<std::uint32_t>(cfg.num_hidden_layers);
        kv_geometry_.num_attention_layers = effective_attention_layers_for(cfg);
        kv_geometry_.kv_heads = context_.local_key_value_heads;
        kv_geometry_.head_dim = static_cast<std::uint32_t>(cfg.head_dim);
    }

    const ::shelf::runtime::ModelGeometry& geometry() const override { return geometry_; }
    const ::shelf::runtime::TensorParallelContext& context() const override { return context_; }
    const ::shelf::runtime::KvGeometry& kv_geometry() const override { return kv_geometry_; }
    const ::shelf::state::GdnStatePoolLayout& gdn_layout() const override { return gdn_layout_; }
    const shelf::scheduling::StopTokens& stop_tokens() const override {
        return model_.config.stop_tokens;
    }

    const shelf::weights::MatrixWeight* lm_head() const override {
        return &model_.weights.lm_head;
    }
    const shelf::weights::MatrixWeight* dflash_target_head() const override {
        return &model_.weights.lm_head;
    }
    const shelf::weights::MatrixWeight* embed_tokens() const override {
        return &model_.weights.embed_tokens;
    }
    const shelf::weights::MatrixWeight* replicated_lm_head() const override {
        return model_.weights.lm_head.partition.has_value() ? nullptr : &model_.weights.lm_head;
    }
    const shelf::weights::MatrixWeight* replicated_embed_tokens() const override {
        return model_.weights.embed_tokens.partition.has_value() ? nullptr
                                                                 : &model_.weights.embed_tokens;
    }

    std::uint64_t weight_bytes() const override {
        const auto& w = model_.weights;
        std::uint64_t total = 0u;
        if (!w.embed_tokens.host_resident) add_matrix_bytes(total, w.embed_tokens);
        if (!w.lm_head_tied) add_matrix_bytes(total, w.lm_head);
        for (const auto& l : w.layers) {
            add_matrix_bytes(total, l.q_proj);
            add_matrix_bytes(total, l.k_proj);
            add_matrix_bytes(total, l.v_proj);
            add_matrix_bytes(total, l.attn_gate_proj);
            add_matrix_bytes(total, l.o_proj);
            add_matrix_bytes(total, l.mlp_gate_proj);
            add_matrix_bytes(total, l.mlp_up_proj);
            add_matrix_bytes(total, l.mlp_down_proj);
        }
        return total;
    }

    std::uint64_t host_pinned_bytes() const override {
        return model_.weights.pinned_host.used();
    }

    std::size_t token_row_ffn_size() const override {
        return model_.config.intermediate_size;
    }

    bool uses_exl3_linear() const override {
        if (model_.weights.lm_head.format() == quantization::WeightFormat::Exl3Mul24) return true;
        for (const auto& l : model_.weights.layers) {
            if (l.q_proj.format() == quantization::WeightFormat::Exl3Mul24 ||
                l.mlp_down_proj.format() == quantization::WeightFormat::Exl3Mul24) {
                return true;
            }
        }
        return false;
    }

    shelf::weights::Exl3LinearShape exl3_linear_shape() const override {
        shelf::weights::Exl3LinearShape shape;
        shelf::weights::note_exl3_int8_decode_accum(model_.weights.lm_head, shape);
        for (const auto& l : model_.weights.layers) {
            for (const auto* w : {&l.q_proj, &l.k_proj, &l.v_proj, &l.attn_gate_proj,
                                  &l.o_proj, &l.mlp_gate_proj, &l.mlp_up_proj, &l.mlp_down_proj}) {
                shelf::weights::note_exl3_linear(*w, shape);
            }
        }
        return shape;
    }

    Result<::shelf::runtime::ModelDefinition> build_model_definition(
        const ::shelf::runtime::ExecutorConfig& config) const override {
        return ::shelf::muse_glimmer::build_model_definition(
            model_.config, model_.weights, config, exl3_linear_shape());
    }

    std::size_t kv_aux_bytes_per_page(
        ::shelf::kernel::KVCacheDType dtype, std::uint32_t) const noexcept override {
        const auto& cfg = model_.config;
        if (!muse_glimmer_sparse_env_enabled() ||
            cfg.head_dim != 128u ||
            (dtype != ::shelf::kernel::KVCacheDType::ROTG4 &&
             dtype != ::shelf::kernel::KVCacheDType::BF16)) {
            return 0u;
        }
        std::uint32_t num_global = 0u;
        for (std::size_t i = 0u; i < cfg.num_hidden_layers; ++i) {
            if (!cfg.is_sliding(i)) ++num_global;
        }
        return static_cast<std::size_t>(num_global) * context_.local_key_value_heads *
               (2u * cfg.head_dim * sizeof(std::uint8_t));
    }

    std::size_t kv_aux_fixed_bytes(
        ::shelf::kernel::KVCacheDType dtype, std::uint32_t max_logical_pages,
        std::uint32_t max_batch_rows) const noexcept override {
        const auto& cfg = model_.config;
        if (!muse_glimmer_sparse_env_enabled() ||
            cfg.head_dim != 128u ||
            (dtype != ::shelf::kernel::KVCacheDType::ROTG4 &&
             dtype != ::shelf::kernel::KVCacheDType::BF16)) {
            return 0u;
        }
        std::uint32_t num_global = 0u;
        for (std::size_t i = 0u; i < cfg.num_hidden_layers; ++i) {
            if (!cfg.is_sliding(i)) ++num_global;
        }
        return MuseGlimmerSparseState::required_bytes(
            num_global, 0u, max_logical_pages,
            context_.local_attention_heads,
            context_.local_key_value_heads,
            static_cast<std::uint32_t>(cfg.head_dim),
            max_batch_rows) + 4096u;
    }

    const MuseGlimmerModel* muse_glimmer_model() const override { return &model_; }

private:
    MuseGlimmerModel model_;
    ::shelf::runtime::TensorParallelContext context_;
    ::shelf::runtime::ModelGeometry geometry_;
    ::shelf::runtime::KvGeometry kv_geometry_;
    ::shelf::state::GdnStatePoolLayout gdn_layout_{};
};

}

Result<std::unique_ptr<::shelf::runtime::TpRankModel>> build_tp_rank_model(
    const ::shelf::runtime::TpRankRuntimeConfig& config,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    auto cfg_res = read_config(config.model_dir);
    if (!cfg_res.ok()) return cfg_res.status();
    const Config cfg = cfg_res.release();

    auto ctx_res = make_tensor_parallel_context(
        cfg, config.tp_size, config.tp_rank, config.load_options.vocab_parallel_lm_head);
    if (!ctx_res.ok()) return ctx_res.status();

    LoadOptions load_opts;
    load_opts.verify_quantized_payload_crc = config.load_options.verify_quantized_payload_crc;
    load_opts.quantize_lm_head_int8_w32 = config.load_options.quantize_lm_head_int8_w32;
    load_opts.vocab_parallel_lm_head = config.load_options.vocab_parallel_lm_head;
    load_opts.tp_size = config.tp_size;
    load_opts.tp_rank = config.tp_rank;

    auto weights_res = load_weights(config.model_dir, cfg, arena, stream, load_opts);
    if (!weights_res.ok()) return weights_res.status();

    auto ctx = ctx_res.release();
    MuseGlimmerModel model;
    model.config = cfg;
    model.weights = weights_res.release();
    if (!model.weights.lm_head.partition.has_value()) {
        ctx.vocab_parallel_lm_head = false;
        ctx.local_vocab_size = static_cast<std::uint32_t>(cfg.vocab_size);
        ctx.lm_head_tp_size = 1u;
        ctx.lm_head_tp_rank = 0u;
    }
    return std::unique_ptr<::shelf::runtime::TpRankModel>(
        std::make_unique<MuseGlimmerTpRankModel>(std::move(model), std::move(ctx)));
}

}
