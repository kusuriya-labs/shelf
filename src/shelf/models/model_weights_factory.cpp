#include <shelf/models/model_weights_factory.h>

#include <shelf/models/hunyuan_dense/model/config.h>
#include <shelf/models/inkling2/checkpoint.h>
#include <shelf/models/plamo3/model/config.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen35moe/model/qwen35moe_config.h>
#include <shelf/models/qwen35qsa/model/qwen35qsa_config.h>
#include <shelf/models/common/qwen4_hybrid/config.h>

namespace shelf::models {

ModelFamily model_family(const LoadedModelWeights& loaded) noexcept {
    if (std::holds_alternative<shelf::inkling2::ModelWeights>(loaded))
        return ModelFamily::Inkling2;
    if (std::holds_alternative<shelf::hunyuan_dense::ModelWeights>(loaded))
        return ModelFamily::HunyuanDense;
    if (std::holds_alternative<shelf::plamo3::ModelWeights>(loaded)) return ModelFamily::Plamo3;
    if (std::holds_alternative<shelf::qwen35qsa::Qwen35QsaModelWeights>(loaded))
        return ModelFamily::Qsa;
    return std::holds_alternative<shelf::qwen35moe::Qwen35MoeModelWeights>(loaded)
        ? ModelFamily::Moe
        : ModelFamily::Dense;
}

Result<ModelFamily> probe_model_dir(const std::string& model_dir) {
    auto hunyuan = shelf::hunyuan_dense::is_hunyuan_dense_config(model_dir);
    if (!hunyuan.ok()) return hunyuan.status();
    if (hunyuan.value()) {
        auto config = shelf::hunyuan_dense::read_config(model_dir);
        if (!config.ok()) return config.status();
        return ModelFamily::HunyuanDense;
    }
    auto plamo = shelf::plamo3::is_plamo3_config(model_dir);
    if (!plamo.ok()) return plamo.status();
    if (plamo.value()) {
        auto config = shelf::plamo3::read_config(model_dir);
        if (!config.ok()) return config.status();
        return ModelFamily::Plamo3;
    }
    auto inkling = shelf::inkling2::probe_config(model_dir);
    if (!inkling.ok()) return inkling.status();
    if (inkling.value()) return ModelFamily::Inkling2;
    auto experts = shelf::qwen35moe::read_declared_num_experts(model_dir);
    if (!experts.ok()) return experts.status();
    auto ple = shelf::qwen_hybrid::has_text_config_key(model_dir, "ple_layer_ids");
    if (!ple.ok()) return ple.status();
    auto hc = shelf::qwen_hybrid::has_text_config_key(model_dir, "hc_count");
    if (!hc.ok()) return hc.status();
    if (ple.value() && hc.value()) {
        auto qwen4 = shelf::qwen4_hybrid::read_qwen4_text_config(model_dir);
        if (!qwen4.ok()) return qwen4.status();
        return qwen4.value().declared_model_type == "qwen4_moe"
                   ? ModelFamily::Qwen4Moe
                   : ModelFamily::Qwen4Exp;
    }
    if (experts.value() > 0u) return ModelFamily::Moe;
    auto qsa = shelf::qwen_hybrid::has_config_key(model_dir, "qsa");
    if (!qsa.ok()) return qsa.status();
    return qsa.value() ? ModelFamily::Qsa : ModelFamily::Dense;
}

Result<LoadedModelWeights> load_model_weights(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const shelf::qwen35::Qwen35LoadOptions& options) {
    auto family = probe_model_dir(model_dir);
    if (!family.ok()) return family.status();

    switch (family.value()) {
        case ModelFamily::Qwen4Moe:
            return Status::unsupported(
                "qwen4_moe uses its own rank loader; load_model_weights is not its entry",
                __FILE__, __LINE__);
        case ModelFamily::Inkling2: {
            if (options.stage.enabled || options.load_mtp_layers || options.weights.partition_plan ||
                !options.load_embedding || !options.load_lm_head || !options.load_final_norm ||
                options.verify_quantized_payload_crc || options.quantize_lm_head_int8_w32)
                return Status::unsupported("inkling2: unsupported text weight loading mode", __FILE__, __LINE__);
            auto weights = shelf::inkling2::ModelWeights::load(model_dir, arena, stream);
            if (!weights.ok()) return weights.status();
            return LoadedModelWeights{weights.release()};
        }
        case ModelFamily::HunyuanDense: {
            if (options.stage.enabled || options.load_mtp_layers || options.weights.partition_plan ||
                !options.load_embedding || !options.load_lm_head || !options.load_final_norm)
                return Status::unsupported("hunyuan_v1_dense: pipeline, MTP and tensor parallel loading are not supported", __FILE__, __LINE__);
            auto config = shelf::hunyuan_dense::read_config(model_dir);
            if (!config.ok()) return config.status();
            shelf::hunyuan_dense::LoadOptions load_opts;
            load_opts.verify_quantized_payload_crc = options.verify_quantized_payload_crc;
            load_opts.quantize_lm_head_int8_w32 = options.quantize_lm_head_int8_w32;
            auto weights = shelf::hunyuan_dense::load_weights(
                model_dir, config.value(), arena, stream, load_opts);
            if (!weights.ok()) return weights.status();
            return LoadedModelWeights{weights.release()};
        }
        case ModelFamily::Plamo3: {
            if (options.stage.enabled || options.load_mtp_layers || options.weights.partition_plan ||
                !options.load_embedding || !options.load_lm_head || !options.load_final_norm)
                return Status::unsupported("plamo3: pipeline, MTP and tensor parallel loading are not supported", __FILE__, __LINE__);
            auto config = shelf::plamo3::read_config(model_dir);
            if (!config.ok()) return config.status();
            auto weights = shelf::plamo3::load_weights(model_dir, config.value(), arena, stream);
            if (!weights.ok()) return weights.status();
            return LoadedModelWeights{weights.release()};
        }
        case ModelFamily::Qwen4Exp:
            return Status::unsupported(
                "Qwen4Exp checkpoints use the qwen4exp load path, not the compute "
                "LoadedModel family",
                __FILE__, __LINE__);
        case ModelFamily::Moe: {
            if (options.stage.enabled) {
                return Status::unsupported(
                    "a model with grouped experts has no pipeline stage weight load", __FILE__,
                    __LINE__);
            }
            shelf::qwen35moe::Qwen35MoeLoadOptions moe_options;
            static_cast<shelf::qwen_hybrid::HybridLoadOptions&>(moe_options) =
                static_cast<const shelf::qwen_hybrid::HybridLoadOptions&>(options);
            moe_options.load_mtp_layers = options.load_mtp_layers;
            auto config = shelf::qwen35moe::read_qwen35_moe_text_config(model_dir);
            if (!config.ok()) return config.status();
            auto weights = shelf::qwen35moe::load_qwen35moe_weights(model_dir, arena, stream,
                                                                    moe_options);
            if (!weights.ok()) return weights.status();
            Status valid = shelf::qwen35moe::validate_qwen35moe_weights(weights.value(),
                                                                        config.value());
            if (!valid.ok()) return valid;
            return LoadedModelWeights{weights.release()};
        }
        case ModelFamily::Qsa: {
            auto config = shelf::qwen35qsa::read_qwen35qsa_text_config(model_dir);
            if (!config.ok()) return config.status();
            shelf::qwen35qsa::Qwen35QsaLoadOptions qsa_options;
            static_cast<shelf::qwen35::Qwen35LoadOptions&>(qsa_options) = options;
            auto weights = shelf::qwen35qsa::load_qwen35qsa_weights(
                model_dir, arena, stream, qsa_options);
            if (!weights.ok()) return weights.status();
            Status valid = shelf::qwen35qsa::validate_qwen35qsa_weights(weights.value(),
                                                                        config.value());
            if (!valid.ok()) return valid;
            return LoadedModelWeights{weights.release()};
        }
        case ModelFamily::Dense: {
            auto config = shelf::qwen35::read_qwen35_text_config(model_dir);
            if (!config.ok()) return config.status();
            auto weights =
                shelf::qwen35::load_qwen35_weights_from_safetensors(model_dir, arena, stream, options);
            if (!weights.ok()) return weights.status();
            Status valid = shelf::qwen35::validate_qwen35_weights(weights.value(), config.value());
            if (!valid.ok()) return valid;
            return LoadedModelWeights{weights.release()};
        }
    }
    return Status::unsupported("unhandled model family", __FILE__, __LINE__);
}

}  // namespace shelf::models
