#include <shelf/models/qwen35/model/executor_definition.h>
#include <shelf/models/loaded_model.h>
#include <shelf/models/common/qwen_hybrid/mtp_draft_geometry.h>
#include <shelf/models/hunyuan_dense/model/executor_definition.h>
#include <shelf/models/plamo3/model/executor_definition.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/models/qwen35/model/looped_adapter.h>
#include <shelf/models/qwen35/model/lower_to_primitives.h>
#include <shelf/models/qwen35/model/executor_footprint.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/models/pipeline_stage_model.h>
#include <shelf/models/qwen35/moe/model/lower_to_primitives.h>
#include <shelf/models/qwen35/moe/model/executor_footprint.h>
#include <shelf/models/qwen35/moe/weights/tp_rank_model.h>
#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/kernels/optimized/qsa.h>
#include <shelf/models/qwen4/exp/looped_adapter.h>
#include <shelf/models/qwen4/moe/expert_residency.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/exp/weights.h>
#include <shelf/models/qwen4/model/lower_to_primitives.h>
#include <shelf/models/qwen4/exp/tp_rank_model.h>
#include <shelf/models/qwen4/model/executor_footprint.h>
#include <shelf/models/qwen4/model/state_pool_layouts.h>
#include <shelf/models/qwen4/moe/executor_definition.h>
#include <shelf/runtime/executor_footprint.h>
#include <shelf/models/common/qwen_backbone/ple/table.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <span>
#include <utility>
#include <vector>

namespace shelf::models {

const shelf::qwen_hybrid::QwenHybridConfig& LoadedModel::hybrid_config() const noexcept {
    if (inkling2_ != nullptr) return inkling2_geometry_;
    if (hunyuan_ != nullptr) return hunyuan_->hybrid;
    if (plamo_ != nullptr) return plamo_->hybrid;
    if (qwen4moe_ != nullptr) {
        return static_cast<const shelf::qwen_hybrid::QwenHybridConfig&>(
            qwen4moe_->text_config());
    }
    if (qwen4exp_ != nullptr) {
        return static_cast<const shelf::qwen_hybrid::QwenHybridConfig&>(
            qwen4exp_->text_config());
    }
    return moe_ != nullptr ? static_cast<const shelf::qwen_hybrid::QwenHybridConfig&>(
                                 moe_->text_config())
                           : static_cast<const shelf::qwen_hybrid::QwenHybridConfig&>(
                                 dense_->text_config());
}

const shelf::weights::MatrixWeight& LoadedModel::embed_tokens() const noexcept {
    if (inkling2_ != nullptr) return inkling2_->embedding();
    if (hunyuan_ != nullptr) return hunyuan_->weights.embed_tokens;
    if (plamo_ != nullptr) return plamo_->weights.embed_tokens;
    if (qwen4moe_ != nullptr) return qwen4moe_->weights().embed_tokens;
    if (qwen4exp_ != nullptr) return qwen4exp_->weights().embed_tokens;
    return moe_ != nullptr ? moe_->weights().embed_tokens : dense_->weights().embed_tokens;
}

const shelf::weights::MatrixWeight& LoadedModel::lm_head() const noexcept {
    if (inkling2_ != nullptr) return inkling2_->lm_head();
    if (hunyuan_ != nullptr) return hunyuan_->weights.lm_head;
    if (plamo_ != nullptr) return plamo_->weights.lm_head;
    if (qwen4moe_ != nullptr) return qwen4moe_->weights().lm_head;
    if (qwen4exp_ != nullptr) return qwen4exp_->weights().lm_head;
    return moe_ != nullptr ? moe_->weights().lm_head : dense_->weights().lm_head;
}

Result<LoadedModel> LoadedModel::load(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    bool verify_payload_crc,
    bool load_mtp, const std::string& mtp_dir) {

    auto classification_result = classify_model_dir(model_dir);
    if (!classification_result.ok()) return classification_result.status();
    const ModelClassification classification = classification_result.value();
    if (!mtp_dir.empty() &&
        (!load_mtp || classification.checkpoint != CheckpointContract::Qwen35Moe))
        return Status::unsupported("--mtp-dir requires qwen35moe MTP", __FILE__, __LINE__);
    LoadedModel out;
    const char* cpu_mode = std::getenv("SHELF_MOE_CPU");
    if (cpu_mode && std::strcmp(cpu_mode, "1") == 0 &&
        classification.checkpoint != CheckpointContract::Qwen4Exp)
        return Status::unsupported("CPU MoE requires a Qwen4Exp checkpoint", __FILE__, __LINE__);
    if (classification.architecture == ModelArchitecture::Inkling2) {
        shelf::qwen35::Qwen35LoadOptions options;
        options.verify_quantized_payload_crc = verify_payload_crc;
        options.load_mtp_layers = load_mtp;
        auto loaded = load_model_weights(model_dir, arena, stream, options);
        if (!loaded.ok()) return loaded.status();
        out.inkling2_ = std::make_shared<shelf::inkling2::ModelWeights>(
            std::get<shelf::inkling2::ModelWeights>(loaded.release()));
        const auto& c = out.inkling2_->config();
        auto& h = out.inkling2_geometry_;
        h.vocab_size = c.unpadded_vocab;
        h.hidden_size = c.hidden;
        h.num_hidden_layers = shelf::inkling2::visits(c).size();
        h.num_attention_heads = c.full.query;
        h.num_key_value_heads = c.full.kv;
        h.attention_head_dim = c.full.dim;
        h.rms_norm_eps = c.norm_eps;
        h.layer_types.assign(h.num_hidden_layers, 1);
        h.declared_model_type = "inkling2_loop";
        return out;
    }
    if (classification.architecture == ModelArchitecture::HunyuanDense) {
        if (load_mtp) {
            return Status::unsupported("hunyuan_v1_dense has no MTP block", __FILE__, __LINE__);
        }
        auto cfg = shelf::hunyuan_dense::read_config(model_dir);
        if (!cfg.ok()) return cfg.status();
        shelf::hunyuan_dense::LoadOptions load_options;
        load_options.verify_quantized_payload_crc = verify_payload_crc;
        if (const char* lm_head_int8 = std::getenv("SHELF_LM_HEAD_INT8")) {
            load_options.quantize_lm_head_int8_w32 =
                std::strtoul(lm_head_int8, nullptr, 10) != 0u;
        }
        auto weights = shelf::hunyuan_dense::load_weights(
            model_dir, cfg.value(), arena, stream, load_options);
        if (!weights.ok()) return weights.status();
        out.hunyuan_ = std::make_unique<HunyuanDenseModel>();
        out.hunyuan_->config = cfg.release();
        out.hunyuan_->weights = weights.release();
        const auto& c = out.hunyuan_->config;
        auto& h = out.hunyuan_->hybrid;
        h.vocab_size = c.vocab_size;
        h.hidden_size = c.hidden_size;
        h.num_hidden_layers = c.num_hidden_layers;
        h.num_attention_heads = c.num_attention_heads;
        h.num_key_value_heads = c.num_key_value_heads;
        h.attention_head_dim = c.head_dim;
        h.rms_norm_eps = static_cast<float>(c.rms_norm_eps);
        h.rope_theta = static_cast<float>(c.rope_theta);
        h.partial_rotary_factor = 1.0f;
        h.tie_word_embeddings = c.tie_word_embeddings;
        h.layer_types.assign(c.num_hidden_layers, 1);
        h.stop_tokens = c.stop_tokens;
        h.declared_model_type = "hunyuan_v1_dense";
        return out;
    }
    if (classification.architecture == ModelArchitecture::Plamo3) {
        if (load_mtp) return Status::unsupported("plamo3 has no MTP block", __FILE__, __LINE__);
        auto cfg = shelf::plamo3::read_config(model_dir);
        if (!cfg.ok()) return cfg.status();
        auto weights = shelf::plamo3::load_weights(model_dir, cfg.value(), arena, stream, verify_payload_crc);
        if (!weights.ok()) return weights.status();
        out.plamo_ = std::make_unique<PlamoModel>();
        out.plamo_->config = cfg.release();
        out.plamo_->weights = weights.release();
        const auto& c = out.plamo_->config;
        auto& h = out.plamo_->hybrid;
        h.vocab_size = c.vocab_size; h.hidden_size = c.hidden_size;
        h.num_hidden_layers = c.num_hidden_layers;
        h.num_attention_heads = c.num_attention_heads; h.num_key_value_heads = c.num_key_value_heads;
        h.attention_head_dim = c.head_dim; h.rms_norm_eps = static_cast<float>(c.rms_norm_eps);
        h.rope_theta = static_cast<float>(c.local_rope.theta); h.partial_rotary_factor = 1.0f;
        h.layer_types.assign(c.num_hidden_layers, 1); h.stop_tokens = {1, 16};
        h.declared_model_type = "plamo3";
        return out;
    }
    if (classification.checkpoint == CheckpointContract::Qwen4Moe) {
        shelf::qwen4::moe::LoadOptions load_options;
        load_options.load_mtp = load_mtp;
        if (const char* lm_head_int8 = std::getenv("SHELF_LM_HEAD_INT8")) {
            load_options.quantize_lm_head_int8_w32 =
                std::strtoul(lm_head_int8, nullptr, 10) != 0u;
        }
        auto loaded = shelf::qwen4::moe::Qwen4MoeModel::load_from_safetensors(
            model_dir, 1u, 0u, arena, stream, load_options);
        if (!loaded.ok()) return loaded.status();
        out.owns_qwen4moe_ =
            std::make_unique<shelf::qwen4::moe::Qwen4MoeModel>(loaded.release());
        out.qwen4moe_ = out.owns_qwen4moe_.get();
        return out;
    }
    if (classification.checkpoint == CheckpointContract::Qwen4Exp) {
        shelf::qwen4::exp::Qwen4ExpLoadOptions load_options;
        load_options.load_mtp = load_mtp;
        if (const char* host_experts = std::getenv("SHELF_MOE_HOST_EXPERTS")) {
            load_options.moe_host_experts =
                static_cast<std::uint32_t>(std::strtoul(host_experts, nullptr, 10));
        }
        if (const char* lm_head_int8 = std::getenv("SHELF_LM_HEAD_INT8")) {
            load_options.quantize_lm_head_int8_w32 =
                std::strtoul(lm_head_int8, nullptr, 10) != 0u;
        }
        auto loaded = shelf::qwen4::exp::Qwen4ExpModel::load_from_safetensors(
            model_dir, 1u, 0u, arena, stream, load_options);
        if (!loaded.ok()) return loaded.status();
        out.owns_qwen4exp_ =
            std::make_unique<shelf::qwen4::exp::Qwen4ExpModel>(loaded.release());
        out.qwen4exp_ = out.owns_qwen4exp_.get();
        if (out.qwen4exp_->weights().host_experts != 0u) {
            out.moe_cache_ =
                shelf::moe::ExpertCache::create(
                    shelf::qwen4::expert_residency(out.qwen4exp_->weights()));
        }
        return out;
    }
    if (classification.checkpoint == CheckpointContract::Qwen35Moe) {
        shelf::qwen35::moe::Qwen35MoeLoadOptions options;
        options.mtp_dir = mtp_dir;
        options.verify_quantized_payload_crc = verify_payload_crc;
        options.load_mtp_layers = load_mtp;
        if (const char* host_experts = std::getenv("SHELF_MOE_HOST_EXPERTS")) {
            options.moe_host_experts =
                static_cast<std::uint32_t>(std::strtoul(host_experts, nullptr, 10));
        }
        auto loaded = shelf::qwen35::moe::Qwen35MoeModel::load_from_safetensors(
            model_dir, arena, stream, options);
        if (!loaded.ok()) return loaded.status();
        out.owns_moe_ =
            std::make_unique<shelf::qwen35::moe::Qwen35MoeModel>(loaded.release());
        out.moe_ = out.owns_moe_.get();
        return out;
    }

    shelf::qwen35::Qwen35LoadOptions options;
    options.verify_quantized_payload_crc = verify_payload_crc;
    options.load_mtp_layers = load_mtp;
    auto loaded =
        shelf::qwen35::Qwen35Model::load_from_safetensors(model_dir, arena, stream, options);
    if (!loaded.ok()) return loaded.status();
    out.owns_dense_ = std::make_unique<shelf::qwen35::Qwen35Model>(loaded.release());
    out.dense_ = out.owns_dense_.get();
    return out;
}

LoadedModel LoadedModel::borrow(const shelf::qwen35::Qwen35Model& model) {
    LoadedModel out;
    out.dense_ = &model;
    return out;
}

LoadedModel LoadedModel::borrow(const shelf::qwen35::moe::Qwen35MoeModel& model) {
    LoadedModel out;
    out.moe_ = &model;
    return out;
}

LoadedModel LoadedModel::borrow(const shelf::qwen4::exp::Qwen4ExpModel& model) {
    LoadedModel out;
    out.qwen4exp_ = &model;
    return out;
}

LoadedModel LoadedModel::borrow(const shelf::qwen4::moe::Qwen4MoeModel& model) {
    LoadedModel out;
    out.qwen4moe_ = &model;
    return out;
}

LoadedModel LoadedModel::borrow_rank_model(const TpRankModel& model) {
    if (const auto* q4m = model.qwen4moe_model()) return borrow(*q4m);
    if (const auto* q4 = model.qwen4exp_model()) return borrow(*q4);
    if (const auto* grouped = model.grouped_model()) return borrow(*grouped);
    return borrow(*model.dense_model());
}

LoadedModel LoadedModel::borrow_stage_model(const PipelineStageModel& model) {
    if (const auto* q4 = model.qwen4exp_model()) return borrow(*q4);
    if (const auto* grouped = model.grouped_model()) return borrow(*grouped);
    return borrow(*model.dense_model());
}

shelf::weights::Exl3LinearShape LoadedModel::exl3_linear_shape() const {
    if (hunyuan_ != nullptr) {
        shelf::weights::Exl3LinearShape shape;
        shelf::weights::note_exl3_int8_decode_accum(hunyuan_->weights.lm_head, shape);
        for (const auto& layer : hunyuan_->weights.layers) {
            for (const auto* w : {&layer.q_proj, &layer.k_proj, &layer.v_proj, &layer.o_proj,
                                  &layer.gate_proj, &layer.up_proj, &layer.down_proj}) {
                shelf::weights::note_exl3_linear(*w, shape);
            }
        }
        return shape;
    }
    if (plamo_ != nullptr) {
        shelf::weights::Exl3LinearShape shape;
        shelf::weights::note_exl3_linear(plamo_->weights.lm_head, shape);
        for (const auto& layer : plamo_->weights.layers) {
            for (const auto* w : {&layer.qkv, &layer.q, &layer.k, &layer.v, &layer.o_proj,
                                  &layer.gate_up, &layer.gate, &layer.up, &layer.down})
                shelf::weights::note_exl3_linear(*w, shape);
        }
        return shape;
    }
    if (qwen4moe_ != nullptr) return {};
    if (qwen4exp_ != nullptr) {
        return shelf::qwen4::exp::exl3_linear_shape(qwen4exp_->weights());
    }
    if (moe_ != nullptr) {
        return shelf::qwen35::moe::exl3_linear_shape(moe_->weights());
    }
    if (dense_ != nullptr) {
        return shelf::qwen35::exl3_linear_shape(dense_->weights());
    }
    return {};
}

std::uint64_t LoadedModel::host_pinned_bytes() const noexcept {
    if (qwen4moe_ != nullptr) return qwen4moe_->weights().host_pinned_bytes();
    if (qwen4exp_ != nullptr) return qwen4exp_->weights().host_pinned_bytes();
    if (moe_ != nullptr) return moe_->weights().pinned_host.used();
    if (dense_ != nullptr) return dense_->weights().pinned_host.used();
    return 0u;
}

HostMemoryBytes LoadedModel::host_memory_bytes() const noexcept {
    HostMemoryBytes out;
    out.embedding = host_pinned_bytes();
    if (moe_ != nullptr) out.offload_experts = moe_->weights().host_experts.used();
    if (qwen4moe_ != nullptr) {
        if (const auto& table = qwen4moe_->ple_table()) out.ple_table = table->host_bytes();
    }
    if (qwen4exp_ != nullptr) {
        out.offload_experts = qwen4exp_->weights().host_expert_bytes();
        if (const auto& table = qwen4exp_->ple_table()) out.ple_table = table->host_bytes();
    }
    return out;
}

std::size_t LoadedModel::prefix_capture_state_bytes(std::size_t capture_slots,
                                                    std::size_t max_context_tokens) const {
    return 0u;
}

Result<shelf::runtime::ModelDefinition> LoadedModel::build_model_definition(
    const shelf::runtime::ExecutorConfig& config) const {
    if (inkling2_ != nullptr)
        return Status::unsupported("inkling2: use create_inkling2_executor", __FILE__, __LINE__);
    if (hunyuan_ != nullptr) {
        if (config.tp != nullptr || config.stage.enabled || config.target_hidden_tap_count != 0 ||
            config.emit_normed_token_hidden || config.external_hidden_input) {
            return Status::unsupported(
                "hunyuan_v1_dense: requested executor mode is not supported", __FILE__, __LINE__);
        }
        return shelf::hunyuan_dense::build_model_definition(
            hunyuan_->config, hunyuan_->weights, config, exl3_linear_shape());
    }
    if (plamo_ != nullptr) {
        if (config.tp != nullptr || config.stage.enabled || config.target_hidden_tap_count != 0 ||
            config.emit_normed_token_hidden || config.external_hidden_input)
            return Status::unsupported("plamo3: requested executor mode is not supported", __FILE__, __LINE__);
        return shelf::plamo3::build_model_definition(
            plamo_->config, plamo_->weights, config, exl3_linear_shape());
    }
    if (qwen4moe_ != nullptr) {
        return shelf::qwen4::moe::build_model_definition(*qwen4moe_, config);
    }
    if (qwen4exp_ != nullptr) {
        auto definition = shelf::qwen4::exp::build_qwen4exp_model_definition(*qwen4exp_, config);
        if (!definition.ok() || moe_cache_ == nullptr) return definition;
        auto prev = std::move(definition.value().post_create);
        auto cache = moe_cache_;
        definition.value().post_create = [prev = std::move(prev),
                                          cache](shelf::runtime::Executor& ex) -> Status {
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
    shelf::runtime::ExecutorConfig resolved = config;
    resolved.exl3_linear_shape = exl3_linear_shape();
    if (dense_ != nullptr) {
        return shelf::qwen35::build_model_definition(*dense_, resolved);
    }

    if (config.tp != nullptr && config.tp->tp_size > 1u && config.tp->global_num_experts == 0u) {
        return Status::unsupported(
            "a model with grouped experts needs a tensor parallel context that states its "
            "expert range: the expert planes are not part of the matrix partition contract",
            __FILE__, __LINE__);
    }
    return qwen35::moe::build_moe_model_definition(*moe_, resolved);
}

Result<shelf::inkling2::Executor> LoadedModel::create_inkling2_executor(
    gpu::GpuArena& arena, std::size_t max_tokens, hipStream_t stream) const {
    if (inkling2_ == nullptr)
        return Status::unsupported("not an inkling2 model", __FILE__, __LINE__);
    return shelf::inkling2::Executor::create(inkling2_, arena, max_tokens, stream);
}

namespace {

// The executor workspace terms of one drafter block: the FFN activations that still sit at
// token rows, and, for a model that runs on grouped expert rows, the group-row planes and
// routing plan the shared estimate cannot take from a dense intermediate width.
struct MtpExecutorTerms {
    std::size_t token_row_intermediate = 0;
    std::size_t grouped_executor_bytes = 0;
    bool exl3_linear_workspace = false;
};

MtpExecutorTerms mtp_executor_terms(const LoadedModel& model, std::size_t rows,
                                    std::uint32_t context_tokens) {
    MtpExecutorTerms terms;
    if (model.qwen4moe_model() != nullptr) {
        const auto& q4m = *model.qwen4moe_model();
        terms.token_row_intermediate =
            q4m.text_config().ffn.shared_expert_intermediate_size;
        terms.grouped_executor_bytes =
            shelf::qwen4::moe::mtp_grouped_executor_bytes(q4m, rows);
        terms.exl3_linear_workspace =
            q4m.weights().lm_head.encoding == shelf::weights::MatrixEncoding::Exl3 ||
            q4m.weights().mtp.fc_hidden.encoding == shelf::weights::MatrixEncoding::Exl3;
    } else if (model.qwen4exp_model() != nullptr) {
        const auto& q4 = *model.qwen4exp_model();
        terms.token_row_intermediate =
            q4.text_config().ffn.shared_expert_intermediate_size;
        terms.grouped_executor_bytes = shelf::qwen4::mtp_grouped_executor_bytes(
            q4.text_config(), rows, context_tokens);
        terms.exl3_linear_workspace = true;
    } else if (model.moe_model() != nullptr) {
        const auto& moe = *model.moe_model();
        terms.token_row_intermediate = moe.text_config().ffn.shared_expert_intermediate_size;
        terms.grouped_executor_bytes =
            shelf::qwen35::moe::moe_executor_grouped_bytes(moe.text_config(), rows);
        terms.exl3_linear_workspace = shelf::qwen35::moe::uses_exl3_linear(moe.weights());
    } else {
        terms.token_row_intermediate = model.dense_model()->text_config().ffn.intermediate_size;
        terms.exl3_linear_workspace =
            shelf::qwen35::uses_exl3_linear(model.dense_model()->weights());
    }
    return terms;
}

void note_qwen4_head_override(const shelf::weights::MatrixWeight* lm_head,
                              shelf::weights::Exl3LinearShape& shape) {
    if (lm_head == nullptr || lm_head->encoding != shelf::weights::MatrixEncoding::Exl3) {
        return;
    }
    const std::size_t k =
        lm_head->k_padded > lm_head->cols ? lm_head->k_padded : lm_head->cols;
    if (k > shape.max_k) shape.max_k = k;
    const std::size_t accum = static_cast<std::size_t>(lm_head->rows) * sizeof(float) * 32u;
    if (accum > shape.max_int8_decode_accum_bytes) shape.max_int8_decode_accum_bytes = accum;
    shelf::weights::note_exl3_int8_decode_accum(*lm_head, shape);
}

void note_qwen4_sharded_head_reserve(const shelf::qwen4::moe::Qwen4MoeRankWeights& weights,
                                     const shelf::qwen4::Qwen4TextConfig& text,
                                     shelf::weights::Exl3LinearShape& shape) {
    if (weights.lm_head.encoding != shelf::weights::MatrixEncoding::Exl3 ||
        !weights.lm_head.partition.has_value()) {
        return;
    }
    const std::size_t accum =
        static_cast<std::size_t>(text.vocab_size) * sizeof(float) * 32u;
    if (accum > shape.max_int8_decode_accum_bytes) shape.max_int8_decode_accum_bytes = accum;
}

}  // namespace

bool LoadedModel::has_mtp_block() const noexcept {
    if (moe_ != nullptr) return moe_->weights().mtp.has_value();
    if (qwen4moe_ != nullptr) return qwen4moe_->weights().mtp.present;
    if (qwen4exp_ != nullptr) return qwen4exp_->weights().mtp.present;
    return dense_ != nullptr && dense_->weights().mtp.present;
}

std::uint32_t LoadedModel::mtp_token_hidden_width() const noexcept {
    if (qwen4moe_ != nullptr) {
        const auto& text = qwen4moe_->text_config();
        return static_cast<std::uint32_t>(text.hc_count * text.hidden_size);
    }
    if (qwen4exp_ == nullptr) return 0u;
    const auto& text = qwen4exp_->text_config();
    return static_cast<std::uint32_t>(text.hc_count * text.hidden_size);
}

std::size_t LoadedModel::mtp_drafter_reserve_bytes(
    const shelf::runtime::mtp::MtpDrafterConfig& options) const {
    if (!has_mtp_block()) return 0u;
    const std::size_t rows = shelf::runtime::padded_row_count(
        shelf::runtime::mtp::mtp_drafter_rows(options));
    const MtpExecutorTerms terms = mtp_executor_terms(*this, rows, options.max_seq_len + 1u);
    shelf::weights::Exl3LinearShape shape;
    if (qwen4moe_ != nullptr) {
        shape = shelf::qwen4::moe::mtp_exl3_linear_shape(qwen4moe_->weights());
        note_qwen4_sharded_head_reserve(qwen4moe_->weights(), qwen4moe_->text_config(), shape);
    } else if (qwen4exp_ != nullptr) {
        shape = shelf::qwen4::exp::mtp_exl3_linear_shape(qwen4exp_->weights());
        note_qwen4_sharded_head_reserve(qwen4exp_->weights(), qwen4exp_->text_config(), shape);
    }
    const auto draft_geometry =
        shelf::qwen_hybrid::make_mtp_draft_geometry(hybrid_config());
    const auto target_gdn = shelf::qwen35::make_qwen35_gdn_state_layout(hybrid_config());
    const std::uint32_t hidden_width = mtp_token_hidden_width();
    const bool wide_hidden = (qwen4moe_ != nullptr || qwen4exp_ != nullptr);
    std::size_t extra_spec_bytes = 0u;
    if (options.allocate_spec_buffers && !options.serial_verify) {
        const shelf::qwen4::Qwen4TextConfig* q4_cfg =
            qwen4moe_ != nullptr ? &qwen4moe_->text_config()
                                 : (qwen4exp_ != nullptr ? &qwen4exp_->text_config() : nullptr);
        if (q4_cfg != nullptr) {
            extra_spec_bytes = shelf::qwen4::qwen4_spec_state_extra_bytes(
                *q4_cfg, options.max_seq_len + 1u,
                static_cast<std::size_t>(options.num_drafts) + 1u);
        }
    }
    return shelf::runtime::mtp::mtp_drafter_reserve_bytes(
        draft_geometry, options, terms.token_row_intermediate,
        terms.grouped_executor_bytes, terms.exl3_linear_workspace, shape, &target_gdn,
        hidden_width, wide_hidden, extra_spec_bytes);
}

std::size_t LoadedModel::mtp_spec_batch_reserve_bytes(
    const shelf::runtime::mtp::MtpDrafterConfig& options,
    std::size_t max_requests) const {
    if (!has_mtp_block()) return 0u;
    const auto requests = static_cast<std::uint32_t>(max_requests);
    const auto spec_rows = shelf::runtime::mtp::mtp_spec_rows(requests, options.num_drafts);
    const std::size_t rows = (qwen4exp_ != nullptr || qwen4moe_ != nullptr)
        ? std::max(options.max_batch_rows, spec_rows)
        : shelf::runtime::mtp::mtp_drafter_rows(options);
    const MtpExecutorTerms terms = mtp_executor_terms(*this, rows, options.max_seq_len + 1u);
    shelf::runtime::mtp::MtpDrafterConfig per_request = options;
    per_request.allocate_spec_buffers = false;
    const auto draft_geometry =
        shelf::qwen_hybrid::make_mtp_draft_geometry(hybrid_config());
    const auto target_gdn = shelf::qwen35::make_qwen35_gdn_state_layout(hybrid_config());
    shelf::weights::Exl3LinearShape shape;
    if (qwen4moe_ != nullptr || qwen4exp_ != nullptr) {
        const auto& cfg = qwen4moe_ != nullptr ? qwen4moe_->text_config()
                                               : qwen4exp_->text_config();
        const auto& w = qwen4moe_ != nullptr ? qwen4moe_->weights() : qwen4exp_->weights();
        shape = shelf::qwen4::moe::mtp_exl3_linear_shape(w);
        const auto shared = shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
            draft_geometry, per_request, terms.token_row_intermediate,
            terms.grouped_executor_bytes, terms.exl3_linear_workspace, shape,
            requests, mtp_token_hidden_width(), true);
        const char* fused = std::getenv("SHELF_MTP_FUSED_VERIFY");
        if (fused != nullptr && (*fused == '0' || *fused == '\0')) return shared;
        return shared + shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes(
                             target_gdn, spec_rows) +
               shelf::qwen4::qwen4_spec_state_extra_bytes(
                   cfg, options.max_seq_len + 1u, spec_rows);
    }
    const std::size_t drafter = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
        draft_geometry, per_request, terms.token_row_intermediate,
        terms.grouped_executor_bytes, terms.exl3_linear_workspace, shape, &target_gdn);
    const std::size_t state = shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes(
        target_gdn, spec_rows);
    return drafter * max_requests + state;
}

Result<shelf::runtime::mtp::MtpDrafterInput> LoadedModel::mtp_drafter_input(
    const shelf::runtime::mtp::MtpDrafterConfig& options,
    const shelf::weights::MatrixWeight* lm_head_override) const {
    if (!has_mtp_block()) {
        return Status::unsupported(
            "the loaded model has no MTP block: load it with the MTP option", __FILE__,
            __LINE__);
    }
    shelf::runtime::mtp::MtpDrafterInput input;
    input.geometry = shelf::qwen_hybrid::make_mtp_draft_geometry(hybrid_config());
    input.embed_tokens = &embed_tokens();
    const std::size_t rows = shelf::runtime::mtp::mtp_drafter_rows(options);
    const MtpExecutorTerms terms = mtp_executor_terms(*this, rows, options.max_seq_len + 1u);
    input.token_row_intermediate = terms.token_row_intermediate;
    input.grouped_executor_bytes = terms.grouped_executor_bytes;

    if (qwen4moe_ != nullptr || qwen4exp_ != nullptr) {
        const auto& cfg = qwen4moe_ != nullptr ? qwen4moe_->text_config()
                                               : qwen4exp_->text_config();
        const auto& w = qwen4moe_ != nullptr ? qwen4moe_->weights() : qwen4exp_->weights();
        shelf::qwen4::Qwen4LowerOptions lower_options;
        lower_options.max_context_tokens = options.max_seq_len + 1u;
        auto lowered = shelf::qwen4::lower_qwen4_mtp_to_primitives(
            cfg, w, lower_options, lm_head_override);
        if (!lowered.ok()) return lowered.status();
        input.lowered = lowered.release();
        input.exl3_linear_shape = shelf::qwen4::moe::mtp_exl3_linear_shape(w);
        note_qwen4_head_override(lm_head_override, input.exl3_linear_shape);
        input.hidden_width = static_cast<std::uint32_t>(cfg.hc_count * cfg.hidden_size);
        input.wide_hidden = true;
        return input;
    }
    if (moe_ != nullptr) {
        auto lowered = shelf::qwen35::moe::lower_qwen35_moe_mtp_to_primitives(
            moe_->text_config(), moe_->weights(), options.rope_profile.attention_factor,
            lm_head_override);
        if (!lowered.ok()) return lowered.status();
        input.lowered = lowered.release();
        return input;
    }
    auto lowered = shelf::qwen35::lower_qwen35_mtp_to_primitives(
        dense_->text_config(), dense_->weights(), options.rope_profile,
        lm_head_override);
    if (!lowered.ok()) return lowered.status();
    input.lowered = lowered.release();
    return input;
}

Status LoadedModel::load_looped_adapter(
    const std::string& adapter_path,
    const std::string& model_dir,
    std::uint32_t loop_depth,
    gpu::GpuArena& arena,
    hipStream_t stream) {
    if (owns_qwen4exp_ != nullptr && qwen4exp_ != nullptr) {
        auto res = shelf::qwen4::exp::load_looped_adapter_weights(
            adapter_path, qwen4exp_->text_config(), model_dir, loop_depth, arena, stream);
        if (!res.ok()) return res.status();
        auto ptr = std::make_shared<shelf::qwen4::exp::Qwen4ExpLoopedAdapterWeights>(res.release());
        owns_qwen4exp_->set_looped_adapter(std::move(ptr));
        return Status::make_ok();
    }
    if (owns_dense_ != nullptr && dense_ != nullptr) {
        auto res = shelf::qwen35::load_looped_adapter_weights(
            adapter_path, dense_->text_config(), model_dir, loop_depth, arena, stream);
        if (!res.ok()) return res.status();
        auto ptr = std::make_shared<shelf::qwen35::LoopedAdapterWeights>(res.release());
        owns_dense_->set_looped_adapter(std::move(ptr));
        return Status::make_ok();
    }
    return Status::unsupported(
        "looped adapter is supported only for dense Qwen3.5 and Qwen3.8-Flash-Next (qwen4exp) models",
        __FILE__, __LINE__);
}

float LoadedModel::resolve_loop_cd_alpha(
    std::uint32_t loop_depth,
    shelf::runtime::LoopGateMode gate,
    float requested_alpha) const noexcept {
    if (loop_depth < 2u || gate == shelf::runtime::LoopGateMode::Off) return 0.0f;
    if (requested_alpha < 0.0f) {
        if (const auto* la4 = qwen4exp_looped_adapter(); la4 != nullptr) {
            return la4->meta.loop_cd_omega;
        }
    }
    return shelf::runtime::resolve_effective_loop_cd_alpha(loop_depth, gate, requested_alpha);
}

namespace {

std::pair<std::uint32_t, std::uint32_t> loop_core_bounds(
    const shelf::qwen35::LoopedAdapterWeights* la35,
    const shelf::qwen4::exp::Qwen4ExpLoopedAdapterWeights* la4) noexcept {
    if (la4 != nullptr) return {la4->meta.core_start, la4->meta.core_end};
    if (la35 != nullptr) return {la35->meta.core_start, la35->meta.core_end};
    return {0u, 0u};
}

}  // namespace

std::uint32_t LoadedModel::effective_attention_layers(
    std::uint32_t loop_depth) const noexcept {
    const auto& tc = hybrid_config();
    std::uint32_t base = static_cast<std::uint32_t>(
        shelf::qwen_hybrid::count_layer_topology(tc).attention_layers);
    const auto [core_start, core_end] =
        loop_core_bounds(looped_adapter(), qwen4exp_looped_adapter());
    if (loop_depth <= 1u || core_end <= core_start || core_end > tc.num_hidden_layers) {
        return base;
    }
    const std::uint32_t extra = loop_depth - 1u;
    for (std::uint32_t l = core_start; l < core_end; ++l) {
        if (!shelf::qwen_hybrid::layer_is_gdn(tc, l)) base += extra;
    }
    return base;
}

std::uint32_t LoadedModel::effective_gdn_layers(
    std::uint32_t loop_depth) const noexcept {
    const auto& tc = hybrid_config();
    std::uint32_t base = static_cast<std::uint32_t>(
        shelf::qwen_hybrid::count_layer_topology(tc).gdn_layers);
    const auto [core_start, core_end] =
        loop_core_bounds(looped_adapter(), qwen4exp_looped_adapter());
    if (loop_depth <= 1u || core_end <= core_start || core_end > tc.num_hidden_layers) {
        return base;
    }
    const std::uint32_t extra = loop_depth - 1u;
    for (std::uint32_t l = core_start; l < core_end; ++l) {
        if (shelf::qwen_hybrid::layer_is_gdn(tc, l)) base += extra;
    }
    return base;
}

}  // namespace shelf::models
