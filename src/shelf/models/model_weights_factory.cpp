#include <shelf/models/model_weights_factory.h>

#include <shelf/models/hunyuan_dense/model/config.h>
#include <shelf/models/inkling2/checkpoint.h>
#include <shelf/models/mistral5/config.h>
#include <shelf/models/muse_glimmer/model/config.h>
#include <shelf/models/plamo3/model/config.h>
#include <shelf/models/qwen35/model/qwen35_config.h>
#include <shelf/models/qwen35/model/qwen35_model.h>
#include <shelf/models/qwen4/model/config.h>
#include <shelf/models/qwen4/moe/config.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/manifest/quantized_manifest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>

namespace shelf::models {
namespace {

bool is_qwen4_moe_identity(const std::string& model_type) noexcept {
    return model_type == "qwen4_moe" || model_type == "qwen4_moe_text" ||
           model_type == "qwen4_moe_vision";
}

Result<ModelFamily> probe_qwen4_moe_family(const std::string& model_dir) {
    namespace qqm = shelf::quantization::manifest;
    namespace qqb = shelf::quantization::bundle;
    const std::filesystem::path manifest_path =
        std::filesystem::path(model_dir) / qqm::kQuantizedMetadataFile;
    if (std::filesystem::exists(manifest_path)) {
        std::ifstream f(manifest_path);
        if (!f.is_open()) {
            return Status::invalid_argument(
                "probe_model_dir: cannot open shelf_quantization.json", __FILE__, __LINE__);
        }
        std::string json((std::istreambuf_iterator<char>(f)), {});
        auto parsed = qqm::parse_quantized_manifest(json);
        if (!parsed.ok()) return parsed.status();
        const auto& manifest = parsed.value();
        auto resolve_encoding = [&](const std::string& name)
            -> std::optional<qqm::QuantizedEncoding> {
            std::string cur = name;
            for (int depth = 0; depth < 8; ++depth) {
                auto alias = manifest.aliases.find(cur);
                if (alias == manifest.aliases.end()) break;
                cur = alias->second;
            }
            auto it = manifest.tensors.find(cur);
            if (it != manifest.tensors.end()) return it->second.encoding;
            return std::nullopt;
        };
        if (auto enc = resolve_encoding(
                "model.language_model.layers.0.mlp.experts.0.gate_proj.weight")) {
            return *enc == qqm::QuantizedEncoding::Fp8 ? ModelFamily::Qwen4Moe
                                                       : ModelFamily::Qwen4Exp;
        }
        for (const auto& [name, meta] : manifest.tensors) {
            if (name.find(".mlp.experts.") != std::string::npos) {
                return meta.encoding == qqm::QuantizedEncoding::Fp8 ? ModelFamily::Qwen4Moe
                                                                    : ModelFamily::Qwen4Exp;
            }
        }
        return ModelFamily::Qwen4Exp;
    }

    auto has_qc = qqb::has_hf_quantization_config(model_dir);
    if (!has_qc.ok()) return has_qc.status();
    if (has_qc.value()) {
        auto method = qqb::detect_hf_quant_method(model_dir);
        if (!method.ok()) return method.status();
        return method.value() == qqb::HfQuantMethod::Fp8 ? ModelFamily::Qwen4Moe
                                                         : ModelFamily::Qwen4Exp;
    }
    return ModelFamily::Qwen4Exp;
}

}  // namespace

ModelFamily model_family(const LoadedModelWeights& loaded) noexcept {
    if (std::holds_alternative<shelf::inkling2::ModelWeights>(loaded))
        return ModelFamily::Inkling2;
    if (std::holds_alternative<shelf::hunyuan_dense::ModelWeights>(loaded))
        return ModelFamily::HunyuanDense;
    if (std::holds_alternative<shelf::muse_glimmer::ModelWeights>(loaded))
        return ModelFamily::MuseGlimmer;
    if (std::holds_alternative<shelf::plamo3::ModelWeights>(loaded)) return ModelFamily::Plamo3;
    return ModelFamily::Dense;
}

ModelFamily family_of(const ModelClassification& classification) noexcept {
    switch (classification.checkpoint) {
        case CheckpointContract::Qwen4Exp:
            return ModelFamily::Qwen4Exp;
        case CheckpointContract::Qwen4Moe:
            return ModelFamily::Qwen4Moe;
        case CheckpointContract::Plamo3:
            return ModelFamily::Plamo3;
        case CheckpointContract::HunyuanDense:
            return ModelFamily::HunyuanDense;
        case CheckpointContract::Inkling2:
            return ModelFamily::Inkling2;
        case CheckpointContract::Mistral5:
            return ModelFamily::Mistral5;
        case CheckpointContract::MuseGlimmer:
            return ModelFamily::MuseGlimmer;
        case CheckpointContract::Qwen35Dense:
            break;
    }
    return ModelFamily::Dense;
}

Result<ModelClassification> classify_model_dir(const std::string& model_dir) {
    ModelClassification classification;
    auto mistral5 = shelf::mistral5::probe_config(model_dir);
    if (!mistral5.ok()) return mistral5.status();
    if (mistral5.value()) {
        auto config = shelf::mistral5::read_config(model_dir);
        if (!config.ok()) return config.status();
        classification.architecture = ModelArchitecture::Mistral5;
        classification.checkpoint = CheckpointContract::Mistral5;
        classification.ffn = config.value().moe.enabled ? FfnKind::Moe : FfnKind::Dense;
        return classification;
    }
    auto hunyuan = shelf::hunyuan_dense::is_hunyuan_dense_config(model_dir);
    if (!hunyuan.ok()) return hunyuan.status();
    if (hunyuan.value()) {
        auto config = shelf::hunyuan_dense::read_config(model_dir);
        if (!config.ok()) return config.status();
        classification.architecture = ModelArchitecture::HunyuanDense;
        classification.checkpoint = CheckpointContract::HunyuanDense;
        classification.ffn = FfnKind::Dense;
        return classification;
    }
    auto muse = shelf::muse_glimmer::is_muse_glimmer_config(model_dir);
    if (!muse.ok()) return muse.status();
    if (muse.value()) {
        auto config = shelf::muse_glimmer::read_config(model_dir);
        if (!config.ok()) return config.status();
        classification.architecture = ModelArchitecture::MuseGlimmer;
        classification.checkpoint = CheckpointContract::MuseGlimmer;
        classification.ffn = FfnKind::Dense;
        return classification;
    }
    auto plamo = shelf::plamo3::is_plamo3_config(model_dir);
    if (!plamo.ok()) return plamo.status();
    if (plamo.value()) {
        auto config = shelf::plamo3::read_config(model_dir);
        if (!config.ok()) return config.status();
        classification.architecture = ModelArchitecture::Plamo3;
        classification.checkpoint = CheckpointContract::Plamo3;
        classification.ffn = FfnKind::Dense;
        return classification;
    }
    auto inkling = shelf::inkling2::probe_config(model_dir);
    if (!inkling.ok()) return inkling.status();
    if (inkling.value()) {
        classification.architecture = ModelArchitecture::Inkling2;
        classification.checkpoint = CheckpointContract::Inkling2;
        classification.ffn = FfnKind::Dense;
        return classification;
    }
    auto identity = check_config_identity(model_dir);
    if (!identity.ok()) return identity;
    auto experts = shelf::qwen_hybrid::read_text_config_sizes(model_dir, {"num_experts"});
    if (!experts.ok()) return experts.status();
    auto ple = shelf::qwen_hybrid::has_text_config_key(model_dir, "ple_layer_ids");
    if (!ple.ok()) return ple.status();
    auto hc = shelf::qwen_hybrid::has_text_config_key(model_dir, "hc_count");
    if (!hc.ok()) return hc.status();
    if (ple.value() && hc.value()) {
        auto qwen4 = shelf::qwen4::read_qwen4_text_config(model_dir);
        if (!qwen4.ok()) return qwen4.status();
        const auto declared_experts = qwen4.value().ffn.num_experts;
        if (declared_experts != 0u) {
            auto moe_config = shelf::qwen4::moe::read_qwen4_moe_text_config(model_dir);
            if (!moe_config.ok()) return moe_config.status();
        }
        classification.architecture = ModelArchitecture::Qwen4;
        classification.ffn = declared_experts != 0u ? FfnKind::Moe : FfnKind::Dense;
        if (is_qwen4_moe_identity(qwen4.value().declared_model_type)) {
            auto family = probe_qwen4_moe_family(model_dir);
            if (!family.ok()) return family.status();
            classification.checkpoint = family.value() == ModelFamily::Qwen4Moe
                ? CheckpointContract::Qwen4Moe
                : CheckpointContract::Qwen4Exp;
        } else {
            classification.checkpoint = CheckpointContract::Qwen4Exp;
        }
        return classification;
    }
    if (experts.value()[0] != 0u) {
        return Status::unsupported("routed-expert checkpoints are not supported", __FILE__, __LINE__);
    }
    classification.architecture = ModelArchitecture::Qwen35;
    classification.ffn = FfnKind::Dense;
    classification.checkpoint = CheckpointContract::Qwen35Dense;
    return classification;
}

Result<ModelFamily> probe_model_dir(const std::string& model_dir) {
    auto classification = classify_model_dir(model_dir);
    if (!classification.ok()) return classification.status();
    return family_of(classification.value());
}

Result<LoadedModelWeights> load_model_weights(
    const std::string& model_dir,
    gpu::GpuArena& arena,
    hipStream_t stream,
    const shelf::qwen35::Qwen35LoadOptions& options) {
    auto family = probe_model_dir(model_dir);
    if (!family.ok()) return family.status();

    switch (family.value()) {
        case ModelFamily::Mistral5:
            return Status::unsupported(
                "mistral5 uses its own residency and IInferenceBackend entry",
                __FILE__, __LINE__);
        case ModelFamily::Qwen4Moe:
            return Status::unsupported(
                "qwen4_moe uses its own rank loader; load_model_weights is not its entry",
                __FILE__, __LINE__);
        case ModelFamily::Inkling2: {
            if (options.load_mtp_layers || options.weights.partition_plan ||
                !options.load_embedding || !options.load_lm_head || !options.load_final_norm ||
                options.verify_quantized_payload_crc || options.quantize_lm_head_int8_w32)
                return Status::unsupported("inkling2: unsupported text weight loading mode", __FILE__, __LINE__);
            auto weights = shelf::inkling2::ModelWeights::load(model_dir, arena, stream);
            if (!weights.ok()) return weights.status();
            return LoadedModelWeights{weights.release()};
        }
        case ModelFamily::HunyuanDense: {
            if (options.load_mtp_layers || options.weights.partition_plan ||
                !options.load_embedding || !options.load_lm_head || !options.load_final_norm)
                return Status::unsupported("hunyuan_v1_dense: MTP and tensor parallel loading are not supported", __FILE__, __LINE__);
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
        case ModelFamily::MuseGlimmer: {
            if (options.load_mtp_layers || options.weights.partition_plan ||
                !options.load_embedding || !options.load_lm_head || !options.load_final_norm)
                return Status::unsupported("muse_glimmer: MTP and tensor parallel loading are not supported", __FILE__, __LINE__);
            auto config = shelf::muse_glimmer::read_config(model_dir);
            if (!config.ok()) return config.status();
            shelf::muse_glimmer::LoadOptions load_opts;
            load_opts.verify_quantized_payload_crc = options.verify_quantized_payload_crc;
            load_opts.quantize_lm_head_int8_w32 = options.quantize_lm_head_int8_w32;
            auto weights = shelf::muse_glimmer::load_weights(
                model_dir, config.value(), arena, stream, load_opts);
            if (!weights.ok()) return weights.status();
            return LoadedModelWeights{weights.release()};
        }
        case ModelFamily::Plamo3: {
            if (options.load_mtp_layers || options.weights.partition_plan ||
                !options.load_embedding || !options.load_lm_head || !options.load_final_norm)
                return Status::unsupported("plamo3: MTP and tensor parallel loading are not supported", __FILE__, __LINE__);
            auto config = shelf::plamo3::read_config(model_dir);
            if (!config.ok()) return config.status();
            auto weights = shelf::plamo3::load_weights(model_dir, config.value(), arena, stream, options.verify_quantized_payload_crc);
            if (!weights.ok()) return weights.status();
            return LoadedModelWeights{weights.release()};
        }
        case ModelFamily::Qwen4Exp:
            return Status::unsupported(
                "Qwen4Exp checkpoints use the qwen4exp load path, not the compute "
                "LoadedModel family",
                __FILE__, __LINE__);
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
