#include <shelf/models/loaded_model.h>
#include <shelf/models/common/qwen_hybrid/mtp_draft_geometry.h>
#include <shelf/models/hunyuan_dense/model/lower_to_primitives.h>
#include <shelf/models/plamo3/model/lower_to_primitives.h>
#include <shelf/models/qwen35/model/gdn_state_layout.h>
#include <shelf/models/qwen35/model/looped_adapter.h>
#include <shelf/models/qwen35/model/lower_to_primitives.h>
#include <shelf/models/qwen35/runtime/executor_footprint.h>
#include <shelf/models/tp_rank_model.h>
#include <shelf/models/pipeline_stage_model.h>
#include <shelf/models/qwen35moe/model/lower_to_primitives.h>
#include <shelf/models/qwen35moe/runtime/executor_footprint.h>
#include <shelf/models/qwen35moe/runtime/tp_rank_model.h>
#include <shelf/inference/state/ple_conv_state_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/kernels/optimized/qsa.h>
#include <shelf/models/qwen4exp/model/looped_adapter.h>
#include <shelf/models/common/qwen4_hybrid/expert_residency.h>
#include <shelf/models/common/qwen4_hybrid/lower_to_primitives.h>
#include <shelf/models/qwen4exp/model/lower_to_primitives.h>
#include <shelf/models/qwen4exp/runtime/tp_rank_model.h>
#include <shelf/models/qwen4exp/runtime/executor_footprint.h>
#include <shelf/models/qwen4moe/runtime/executor.h>
#include <shelf/models/qwen4exp/weights/ple_table.h>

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

    auto family_result = probe_model_dir(model_dir);
    if (!family_result.ok()) return family_result.status();
    if (!mtp_dir.empty() && (!load_mtp || family_result.value() != ModelFamily::Moe))
        return Status::unsupported("--mtp-dir requires qwen35moe MTP", __FILE__, __LINE__);
    LoadedModel out;
    const char* cpu_mode = std::getenv("SHELF_MOE_CPU");
    if (cpu_mode && std::strcmp(cpu_mode, "1") == 0 && family_result.value() != ModelFamily::Qwen4Exp)
        return Status::unsupported("CPU MoE requires a Qwen4Exp checkpoint", __FILE__, __LINE__);
    if (family_result.value() == ModelFamily::Inkling2) {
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
    if (family_result.value() == ModelFamily::HunyuanDense) {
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
    if (family_result.value() == ModelFamily::Plamo3) {
        if (load_mtp) return Status::unsupported("plamo3 has no MTP block", __FILE__, __LINE__);
        auto cfg = shelf::plamo3::read_config(model_dir);
        if (!cfg.ok()) return cfg.status();
        auto weights = shelf::plamo3::load_weights(model_dir, cfg.value(), arena, stream);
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
    if (family_result.value() == ModelFamily::Qwen4Moe) {
        shelf::qwen4moe::LoadOptions load_options;
        load_options.load_mtp = load_mtp;
        if (const char* lm_head_int8 = std::getenv("SHELF_LM_HEAD_INT8")) {
            load_options.quantize_lm_head_int8_w32 =
                std::strtoul(lm_head_int8, nullptr, 10) != 0u;
        }
        auto loaded = shelf::qwen4moe::Qwen4MoeModel::load_from_safetensors(
            model_dir, 1u, 0u, arena, stream, load_options);
        if (!loaded.ok()) return loaded.status();
        out.owns_qwen4moe_ =
            std::make_unique<shelf::qwen4moe::Qwen4MoeModel>(loaded.release());
        out.qwen4moe_ = out.owns_qwen4moe_.get();
        return out;
    }
    if (family_result.value() == ModelFamily::Qwen4Exp) {
        shelf::qwen4exp::Qwen4ExpLoadOptions load_options;
        load_options.load_mtp = load_mtp;
        if (const char* host_experts = std::getenv("SHELF_MOE_HOST_EXPERTS")) {
            load_options.moe_host_experts =
                static_cast<std::uint32_t>(std::strtoul(host_experts, nullptr, 10));
        }
        if (const char* lm_head_int8 = std::getenv("SHELF_LM_HEAD_INT8")) {
            load_options.quantize_lm_head_int8_w32 =
                std::strtoul(lm_head_int8, nullptr, 10) != 0u;
        }
        auto loaded = shelf::qwen4exp::Qwen4ExpModel::load_from_safetensors(
            model_dir, 1u, 0u, arena, stream, load_options);
        if (!loaded.ok()) return loaded.status();
        out.owns_qwen4exp_ =
            std::make_unique<shelf::qwen4exp::Qwen4ExpModel>(loaded.release());
        out.qwen4exp_ = out.owns_qwen4exp_.get();
        if (out.qwen4exp_->weights().host_experts != 0u) {
            out.moe_cache_ =
                shelf::moe::ExpertCache::create(
                    shelf::qwen4_hybrid::expert_residency(out.qwen4exp_->weights()));
        }
        return out;
    }
    if (family_result.value() == ModelFamily::Moe) {
        shelf::qwen35moe::Qwen35MoeLoadOptions options;
        options.mtp_dir = mtp_dir;
        options.verify_quantized_payload_crc = verify_payload_crc;
        options.load_mtp_layers = load_mtp;
        if (const char* host_experts = std::getenv("SHELF_MOE_HOST_EXPERTS")) {
            options.moe_host_experts =
                static_cast<std::uint32_t>(std::strtoul(host_experts, nullptr, 10));
        }
        auto loaded = shelf::qwen35moe::Qwen35MoeModel::load_from_safetensors(
            model_dir, arena, stream, options);
        if (!loaded.ok()) return loaded.status();
        out.owns_moe_ =
            std::make_unique<shelf::qwen35moe::Qwen35MoeModel>(loaded.release());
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

LoadedModel LoadedModel::borrow(const shelf::qwen35moe::Qwen35MoeModel& model) {
    LoadedModel out;
    out.moe_ = &model;
    return out;
}

LoadedModel LoadedModel::borrow(const shelf::qwen4exp::Qwen4ExpModel& model) {
    LoadedModel out;
    out.qwen4exp_ = &model;
    return out;
}

LoadedModel LoadedModel::borrow(const shelf::qwen4moe::Qwen4MoeModel& model) {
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
        return shelf::qwen4exp::exl3_linear_shape(qwen4exp_->weights());
    }
    if (moe_ != nullptr) {
        return shelf::qwen35moe::exl3_linear_shape(moe_->weights());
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

std::size_t LoadedModel::executor_reserve_bytes(std::size_t max_batch_rows,
                                                std::size_t max_scheduled_requests,
                                                std::size_t max_scheduled_output_rows,
                                                std::size_t target_hidden_tap_count,
                                                std::size_t tp_size,
                                                std::size_t max_context_tokens) const {
    if (inkling2_ != nullptr) return 0;
    shelf::qwen35::ExecutorConfig reserve_config;
    reserve_config.max_batch_rows = static_cast<std::uint32_t>(max_batch_rows);
    reserve_config.max_scheduled_requests = static_cast<std::uint32_t>(max_scheduled_requests);
    reserve_config.max_scheduled_output_rows =
        static_cast<std::uint32_t>(max_scheduled_output_rows);
    reserve_config.target_hidden_tap_count = static_cast<std::uint32_t>(target_hidden_tap_count);
    reserve_config.exl3_linear_shape = exl3_linear_shape();
    {
        const auto& hc = hybrid_config();
        reserve_config.rope.rotary_dim = static_cast<std::uint32_t>(
            static_cast<double>(hc.attention_head_dim) * hc.partial_rotary_factor);
    }

    // The dense FFN term of the shared estimate stands in for the FFN activations that
    // still sit at token rows: for a model with grouped experts those are its shared expert.
    const std::size_t token_row_ffn =
        hunyuan_ != nullptr ? hunyuan_->config.intermediate_size
        : plamo_ != nullptr ? plamo_->config.intermediate_size
        : qwen4moe_ != nullptr ? qwen4moe_->text_config().ffn.shared_expert_intermediate_size
        : qwen4exp_ != nullptr ? qwen4exp_->text_config().ffn.shared_expert_intermediate_size
        : moe_ != nullptr ? moe_->text_config().ffn.shared_expert_intermediate_size
                          : dense_->text_config().ffn.intermediate_size;
    const bool exl3 =
        hunyuan_ != nullptr ? reserve_config.exl3_linear_shape.present()
        : plamo_ != nullptr ? reserve_config.exl3_linear_shape.present()
        : qwen4moe_ != nullptr ? false
        : qwen4exp_ != nullptr ? true
        : moe_ != nullptr ? shelf::qwen35moe::uses_exl3_linear(moe_->weights())
                          : shelf::qwen35::uses_exl3_linear(dense_->weights());
    std::size_t total = shelf::qwen35::runtime::qwen35_executor_reserve_bytes(
        hybrid_config(), token_row_ffn, reserve_config, tp_size, exl3,
        qwen4exp_ != nullptr || qwen4moe_ != nullptr);
    // PLaMo's combined projections and BF16 intermediate values need more scratch
    // than the Qwen estimate at small row buckets. Keep room after the KV plan.
    if (plamo_ != nullptr) total = std::max<std::size_t>(total, 1ull << 30);
    if (moe_ != nullptr)
        total += shelf::qwen35moe::moe_executor_grouped_bytes(moe_->text_config(),
                                                              max_batch_rows, tp_size);
    if (qwen4exp_ != nullptr) {
        const auto& text = qwen4exp_->text_config();
        shelf::qwen35moe::Qwen35MoeTextConfig grouped;
        static_cast<shelf::qwen_hybrid::QwenHybridConfig&>(grouped) = text;
        grouped.ffn.num_experts = text.ffn.num_experts;
        grouped.ffn.num_experts_per_tok = text.ffn.num_experts_per_tok;
        grouped.ffn.moe_intermediate_size = text.ffn.moe_intermediate_size;
        grouped.ffn.shared_expert_intermediate_size = text.ffn.shared_expert_intermediate_size;
        total += shelf::qwen35moe::moe_executor_grouped_bytes(grouped, max_batch_rows, tp_size);
        const std::uint32_t seqs = static_cast<std::uint32_t>(
            std::max<std::size_t>(1u, max_scheduled_requests));
        const std::uint32_t ctx = static_cast<std::uint32_t>(
            std::max<std::size_t>(1u, max_context_tokens));
        const auto* la4 = qwen4exp_->looped_adapter();
        const std::uint32_t attn_layers = (la4 != nullptr && la4->active())
            ? effective_attention_layers(la4->loop_depth)
            : static_cast<std::uint32_t>(
                  shelf::qwen_hybrid::count_layer_topology(text).attention_layers);
        if (attn_layers != 0u) {
            const std::uint32_t ratio = text.indexer.compress_ratio != 0u
                ? static_cast<std::uint32_t>(text.indexer.compress_ratio)
                : 1u;
            const std::uint32_t blocks = (ctx + ratio - 1u) / ratio;
            const auto qsa_layout = ::shelf::state::QsaKeyStatePoolLayout::make(
                attn_layers, ::shelf::kernel::kQsaHeadDim, ratio, blocks);
            total += ::shelf::state::qsa_key_state_pool_bytes(seqs, qsa_layout).total();
        }
        const std::uint32_t ple_layers =
            static_cast<std::uint32_t>(text.ple.layer_ids.size());
        if (ple_layers != 0u) {
            const auto ple_layout = ::shelf::state::PleConvStatePoolLayout::make(
                ple_layers, static_cast<std::uint32_t>(text.hc_count * text.hidden_size));
            total += ::shelf::state::ple_conv_state_pool_bytes(seqs, ple_layout);
        }
    }
    if (qwen4moe_ != nullptr) {
        const auto& text = qwen4moe_->text_config();
        shelf::qwen35moe::Qwen35MoeTextConfig grouped;
        static_cast<shelf::qwen_hybrid::QwenHybridConfig&>(grouped) = text;
        grouped.ffn.num_experts = text.ffn.num_experts;
        grouped.ffn.num_experts_per_tok = text.ffn.num_experts_per_tok;
        grouped.ffn.moe_intermediate_size = text.ffn.moe_intermediate_size;
        grouped.ffn.shared_expert_intermediate_size = text.ffn.shared_expert_intermediate_size;
        total += shelf::qwen35moe::moe_executor_grouped_bytes(grouped, max_batch_rows, tp_size);
        const std::uint32_t seqs = static_cast<std::uint32_t>(
            std::max<std::size_t>(1u, max_scheduled_requests));
        const std::uint32_t ctx = static_cast<std::uint32_t>(
            std::max<std::size_t>(1u, max_context_tokens));
        const std::uint32_t attn_layers = static_cast<std::uint32_t>(
            shelf::qwen_hybrid::count_layer_topology(text).attention_layers);
        if (attn_layers != 0u) {
            const std::uint32_t ratio = text.indexer.compress_ratio != 0u
                ? static_cast<std::uint32_t>(text.indexer.compress_ratio)
                : 1u;
            const std::uint32_t blocks = (ctx + ratio - 1u) / ratio;
            const auto qsa_layout = ::shelf::state::QsaKeyStatePoolLayout::make(
                attn_layers, static_cast<std::uint32_t>(text.indexer.head_dim), ratio, blocks);
            total += ::shelf::state::qsa_key_state_pool_bytes(seqs, qsa_layout).total();
        }
        const std::uint32_t ple_layers =
            static_cast<std::uint32_t>(text.ple.layer_ids.size());
        if (ple_layers != 0u) {
            const auto ple_layout = ::shelf::state::PleConvStatePoolLayout::make(
                ple_layers, static_cast<std::uint32_t>(text.hc_count * text.hidden_size));
            total += ::shelf::state::ple_conv_state_pool_bytes(seqs, ple_layout);
        }
    }
    return total;
}

std::size_t LoadedModel::prefix_capture_state_bytes(std::size_t capture_slots,
                                                    std::size_t max_context_tokens) const {
    return 0u;
}

Result<shelf::qwen35::ExecutorPlan> LoadedModel::plan_executor(
    std::uint32_t max_sequences,
    const shelf::qwen35::ExecutorConfig& config) const {

    if (inkling2_ != nullptr)
        return Status::unsupported("inkling2: use create_inkling2_executor", __FILE__, __LINE__);
    if (hunyuan_ != nullptr) {
        if (config.tp != nullptr || config.stage.enabled || config.target_hidden_tap_count != 0 ||
            config.emit_normed_token_hidden || config.external_hidden_input) {
            return Status::unsupported(
                "hunyuan_v1_dense: requested executor mode is not supported", __FILE__, __LINE__);
        }
        auto profile = shelf::hunyuan_dense::resolve_rope_profile(hunyuan_->config);
        if (!profile.ok()) return profile.status();
        auto lowered = shelf::hunyuan_dense::lower_to_primitives(
            hunyuan_->config, hunyuan_->weights);
        if (!lowered.ok()) return lowered.status();
        shelf::qwen35::ExecutorModelInput input;
        input.model.geometry.hidden_size = hunyuan_->hybrid.hidden_size;
        input.model.geometry.vocab_size = hunyuan_->hybrid.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(
            hunyuan_->hybrid.num_hidden_layers);
        input.model.embed_tokens = &hunyuan_->weights.embed_tokens;
        input.lowered = lowered.release();
        shelf::qwen35::ExecutorConfig resolved = config;
        resolved.exl3_linear_shape = exl3_linear_shape();
        resolved.rope_profiles = {profile.value()};
        resolved.rope.rotary_dim = static_cast<std::uint32_t>(hunyuan_->hybrid.attention_head_dim);
        resolved.rope.legacy_theta = hunyuan_->hybrid.rope_theta;
        resolved.kv.head_dim = static_cast<std::uint32_t>(hunyuan_->hybrid.attention_head_dim);
        resolved.kv.kv_heads = static_cast<std::uint32_t>(hunyuan_->hybrid.num_key_value_heads);
        resolved.kv.num_attention_layers = static_cast<std::uint32_t>(
            hunyuan_->hybrid.num_hidden_layers);
        resolved.gdn_key_heads = 16u;
        resolved.stop_tokens = hunyuan_->hybrid.stop_tokens;
        resolved.hunyuan_decode_fusion = true;
        return shelf::qwen35::plan_executor(std::move(input), max_sequences, resolved);
    }
    if (plamo_ != nullptr) {
        if (config.tp != nullptr || config.stage.enabled || config.target_hidden_tap_count != 0 ||
            config.emit_normed_token_hidden || config.external_hidden_input)
            return Status::unsupported("plamo3: requested executor mode is not supported", __FILE__, __LINE__);
        auto lowered = shelf::plamo3::lower_to_primitives(plamo_->config, plamo_->weights);
        if (!lowered.ok()) return lowered.status();
        shelf::qwen35::ExecutorModelInput input;
        input.model.geometry.hidden_size = plamo_->hybrid.hidden_size;
        input.model.geometry.vocab_size = plamo_->hybrid.vocab_size;
        input.model.geometry.num_layers = static_cast<std::uint32_t>(
            plamo_->hybrid.num_hidden_layers);
        input.model.embed_tokens = &plamo_->weights.embed_tokens;
        input.lowered = lowered.release();
        shelf::qwen35::ExecutorConfig resolved = config;
        resolved.exl3_linear_shape = exl3_linear_shape();
        const auto& c = plamo_->config;
        shelf::qwen35::EffectiveRopeProfile local;
        local.theta = c.local_rope.theta; local.rotary_dim = static_cast<uint32_t>(c.head_dim);
        local.float32_frequencies = true;
        shelf::qwen35::EffectiveRopeProfile full;
        full.type = c.full_rope.factor > 1.0
            ? shelf::qwen35::EffectiveRopeProfile::Type::Yarn
            : shelf::qwen35::EffectiveRopeProfile::Type::Default;
        full.theta = c.full_rope.theta; full.rotary_dim = static_cast<uint32_t>(c.head_dim);
        full.factor = c.full_rope.factor;
        full.original_max_position_embeddings = static_cast<uint32_t>(c.full_rope.original_max_position_embeddings);
        full.beta_fast = c.full_rope.beta_fast; full.beta_slow = c.full_rope.beta_slow;
        full.truncate = c.full_rope.truncate; full.float32_frequencies = true;
        resolved.rope_profiles = {local, full};
        resolved.rope.rotary_dim = static_cast<std::uint32_t>(c.head_dim);
        resolved.rope.legacy_theta = static_cast<float>(c.local_rope.theta);
        resolved.kv.head_dim = static_cast<std::uint32_t>(c.head_dim);
        resolved.kv.kv_heads = static_cast<std::uint32_t>(c.num_key_value_heads);
        resolved.kv.num_attention_layers = static_cast<std::uint32_t>(c.num_hidden_layers);
        resolved.gdn_key_heads = 16u;
        resolved.stop_tokens = plamo_->hybrid.stop_tokens;
        resolved.plamo_megakernel = true;
        resolved.plamo_hip_graph = true;
        return shelf::qwen35::plan_executor(std::move(input), max_sequences, resolved);
    }
    if (qwen4moe_ != nullptr) {
        return shelf::qwen4moe::plan_model_executor(*qwen4moe_, max_sequences, config);
    }
    if (qwen4exp_ != nullptr) {
        auto plan_res = shelf::qwen4exp::plan_qwen4exp_model_executor(*qwen4exp_, max_sequences, config);
        if (!plan_res.ok()) return plan_res.status();
        shelf::qwen35::ExecutorPlan plan = plan_res.release();
        if (moe_cache_ != nullptr) {
            auto prev = std::move(plan.post_create);
            auto cache = moe_cache_;
            plan.post_create = [prev = std::move(prev), cache](shelf::qwen35::Executor& ex) -> Status {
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
    shelf::qwen35::ExecutorConfig resolved = config;
    resolved.exl3_linear_shape = exl3_linear_shape();
    if (dense_ != nullptr) {
        return shelf::qwen35::plan_model_executor(*dense_, max_sequences, resolved);
    }

    if (config.tp != nullptr && config.tp->tp_size > 1u && config.tp->global_num_experts == 0u) {
        return Status::unsupported(
            "a model with grouped experts needs a tensor parallel context that states its "
            "expert range: the expert planes are not part of the matrix partition contract",
            __FILE__, __LINE__);
    }
    return qwen35moe::plan_moe_model_executor(*moe_, max_sequences, resolved);
}

Result<shelf::qwen35::Executor> LoadedModel::create_executor_from_plan(
    shelf::qwen35::ExecutorPlan&& plan,
    shelf::qwen35::SequenceSlotPool& sequence_pool,
    shelf::qwen35::GdnStatePool& gdn_state_pool,
    shelf::qwen35::PagedKVPool& kv_pool,
    gpu::GpuArena& arena) const {
    return shelf::qwen35::create_executor_from_plan(
        std::move(plan), sequence_pool, gdn_state_pool, kv_pool, arena);
}

Result<shelf::qwen35::Executor> LoadedModel::create_executor(
    shelf::qwen35::SequenceSlotPool& sequence_pool,
    shelf::qwen35::GdnStatePool& gdn_state_pool,
    shelf::qwen35::PagedKVPool& kv_pool,
    gpu::GpuArena& arena,
    const shelf::qwen35::ExecutorConfig& config) const {
    auto plan_res = plan_executor(sequence_pool.max_sequences(), config);
    if (!plan_res.ok()) return plan_res.status();
    return create_executor_from_plan(
        plan_res.release(), sequence_pool, gdn_state_pool, kv_pool, arena);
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
            shelf::qwen4moe::mtp_grouped_executor_bytes(q4m, rows);
        terms.exl3_linear_workspace = false;
    } else if (model.qwen4exp_model() != nullptr) {
        const auto& q4 = *model.qwen4exp_model();
        terms.token_row_intermediate =
            q4.text_config().ffn.shared_expert_intermediate_size;
        terms.grouped_executor_bytes = shelf::qwen4exp::mtp_grouped_executor_bytes(
            q4.text_config(), rows, context_tokens);
        terms.exl3_linear_workspace = true;
    } else if (model.moe_model() != nullptr) {
        const auto& moe = *model.moe_model();
        terms.token_row_intermediate = moe.text_config().ffn.shared_expert_intermediate_size;
        terms.grouped_executor_bytes =
            shelf::qwen35moe::moe_executor_grouped_bytes(moe.text_config(), rows);
        terms.exl3_linear_workspace = shelf::qwen35moe::uses_exl3_linear(moe.weights());
    } else {
        terms.token_row_intermediate = model.dense_model()->text_config().ffn.intermediate_size;
        terms.exl3_linear_workspace =
            shelf::qwen35::uses_exl3_linear(model.dense_model()->weights());
    }
    return terms;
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
    const std::size_t rows = shelf::runtime::mtp::mtp_drafter_rows(options);
    const MtpExecutorTerms terms = mtp_executor_terms(*this, rows, options.max_seq_len + 1u);
    shelf::weights::Exl3LinearShape shape;
    if (qwen4exp_ != nullptr) {
        shape = shelf::qwen4exp::mtp_exl3_linear_shape(qwen4exp_->weights());
    }
    const auto draft_geometry =
        shelf::qwen_hybrid::make_mtp_draft_geometry(hybrid_config());
    const auto target_gdn = shelf::qwen35::make_qwen35_gdn_state_layout(hybrid_config());
    return shelf::runtime::mtp::mtp_drafter_reserve_bytes(
        draft_geometry, options, terms.token_row_intermediate,
        terms.grouped_executor_bytes, terms.exl3_linear_workspace, shape, &target_gdn);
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
    if (qwen4moe_ != nullptr) {
        const auto shared = shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
            draft_geometry, per_request, terms.token_row_intermediate,
            terms.grouped_executor_bytes, terms.exl3_linear_workspace, shape,
            requests);
        const char* fused = std::getenv("SHELF_MTP_FUSED_VERIFY");
        if (fused != nullptr && (*fused == '0' || *fused == '\0')) return shared;
        return shared + shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes(
            target_gdn, spec_rows, requests);
    }
    if (qwen4exp_ != nullptr) {
        shape = shelf::qwen4exp::mtp_exl3_linear_shape(qwen4exp_->weights());
        const auto shared = shelf::runtime::mtp::mtp_shared_draft_reserve_bytes(
            draft_geometry, per_request, terms.token_row_intermediate,
            terms.grouped_executor_bytes, terms.exl3_linear_workspace, shape,
            requests);
        const char* fused = std::getenv("SHELF_MTP_FUSED_VERIFY");
        if (fused != nullptr && (*fused == '0' || *fused == '\0')) return shared;
        return shared + shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes(
            target_gdn, spec_rows, requests);
    }
    const std::size_t drafter = shelf::runtime::mtp::mtp_drafter_reserve_bytes(
        draft_geometry, per_request, terms.token_row_intermediate,
        terms.grouped_executor_bytes, terms.exl3_linear_workspace, shape, &target_gdn);
    const std::size_t state = shelf::runtime::mtp::mtp_batch_rank_state_reserve_bytes(
        target_gdn, spec_rows, requests);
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

    if (qwen4moe_ != nullptr) {
        shelf::qwen4exp::Qwen4ExpLowerOptions lower_options;
        lower_options.max_context_tokens = options.max_seq_len + 1u;
        auto lowered = shelf::qwen4_hybrid::lower_qwen4_mtp_to_primitives(
            qwen4moe_->text_config(), qwen4moe_->weights(), lower_options);
        if (!lowered.ok()) return lowered.status();
        input.lowered = lowered.release();
        input.hidden_width = static_cast<std::uint32_t>(
            qwen4moe_->text_config().hc_count * qwen4moe_->text_config().hidden_size);
        input.wide_hidden = true;
        return input;
    }
    if (qwen4exp_ != nullptr) {
        shelf::qwen4exp::Qwen4ExpLowerOptions lower_options;
        lower_options.max_context_tokens = options.max_seq_len + 1u;
        auto lowered = shelf::qwen4exp::lower_qwen4exp_mtp_to_primitives(
            qwen4exp_->text_config(), qwen4exp_->weights(), lower_options);
        if (!lowered.ok()) return lowered.status();
        input.lowered = lowered.release();
        input.exl3_linear_shape =
            shelf::qwen4exp::mtp_exl3_linear_shape(qwen4exp_->weights());
        input.hidden_width = static_cast<std::uint32_t>(
            qwen4exp_->text_config().hc_count * qwen4exp_->text_config().hidden_size);
        input.wide_hidden = true;
        return input;
    }
    if (moe_ != nullptr) {
        auto lowered = shelf::qwen35moe::lower_qwen35_moe_mtp_to_primitives(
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
        auto res = shelf::qwen4exp::load_looped_adapter_weights(
            adapter_path, qwen4exp_->text_config(), model_dir, loop_depth, arena, stream);
        if (!res.ok()) return res.status();
        auto ptr = std::make_shared<shelf::qwen4exp::Qwen4ExpLoopedAdapterWeights>(res.release());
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
    const shelf::qwen4exp::Qwen4ExpLoopedAdapterWeights* la4) noexcept {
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
