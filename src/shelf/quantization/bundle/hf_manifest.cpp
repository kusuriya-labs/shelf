#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/bundle/bundle_util.h>
#include <shelf/core/memory/types.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/srd/srd.h>
#include <shelf/quantization/manifest/crc32.h>
#include <shelf/quantization/quant_format.h>
#include <shelf/quantization/manifest/runtime_resolution.h>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <nlohmann/json.hpp>

namespace shelf::quantization::bundle {

namespace fs = std::filesystem;

using shelf::quantization::manifest::QuantizedEncoding;
using shelf::quantization::manifest::QuantizedTensorMetadata;
using shelf::quantization::manifest::QuantizedTensorRef;
using shelf::quantization::manifest::crc32_iso_hdlc;
using shelf::quantization::manifest::validate_quantized_manifest_contract;

namespace {

Result<nlohmann::json> read_config_json(const std::string& model_dir) {
    const fs::path config_path = fs::path(model_dir) / "config.json";
    if (!fs::exists(config_path)) {
        return Status::invalid_argument("config.json not found", __FILE__, __LINE__);
    }
    std::string text;
    Status st = read_file_text(config_path.string(), text);
    if (!st.ok()) return st;
    try {
        nlohmann::json config = nlohmann::json::parse(text);
        if (!config.is_object()) {
            return Status::invalid_argument("config.json is not an object", __FILE__, __LINE__);
        }
        return config;
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(
            ("bad config.json: " + std::string(e.what())).c_str(), __FILE__, __LINE__);
    }
}

Result<nlohmann::json> read_srd_config_json(const std::string& model_dir) {
    const fs::path config_path = fs::path(model_dir) / "srd_config.json";
    if (!fs::exists(config_path)) {
        return Status::invalid_argument("srd_config.json not found", __FILE__, __LINE__);
    }
    std::string text;
    Status st = read_file_text(config_path.string(), text);
    if (!st.ok()) return st;
    try {
        nlohmann::json config = nlohmann::json::parse(text);
        if (!config.is_object()) {
            return Status::invalid_argument("srd_config.json is not an object", __FILE__, __LINE__);
        }
        return config;
    } catch (const nlohmann::json::exception& e) {
        return Status::invalid_argument(
            ("bad srd_config.json: " + std::string(e.what())).c_str(), __FILE__, __LINE__);
    }
}

bool has_srd_config_file(const std::string& model_dir) {
    return fs::exists(fs::path(model_dir) / "srd_config.json");
}

Result<const nlohmann::json*> resolve_quantization_config(const nlohmann::json& config) {
    auto check_entry = [](const nlohmann::json& parent,
                          const nlohmann::json*& out) -> Status {
        auto it = parent.find("quantization_config");
        if (it == parent.end() || it->is_null()) return Status::make_ok();
        if (!it->is_object()) {
            return Status::invalid_argument(
                "HF quantization_config must be an object", __FILE__, __LINE__);
        }
        out = &*it;
        return Status::make_ok();
    };
    const nlohmann::json* qc = nullptr;
    Status st = check_entry(config, qc);
    if (!st.ok()) return st;
    if (qc != nullptr) return qc;
    auto text_config = config.find("text_config");
    if (text_config != config.end() && text_config->is_object()) {
        st = check_entry(*text_config, qc);
        if (!st.ok()) return st;
    }
    return qc;
}

bool supported_hf_quant_method_name(const nlohmann::json* qc) {
    if (qc == nullptr) return false;
    auto it = qc->find("quant_method");
    if (it == qc->end() || !it->is_string()) return false;
    const std::string method = it->get<std::string>();
    return method == "fp8" || method == "quark" || method == "exl3";
}

bool json_int_equals(const nlohmann::json& value, int64_t expected) {
    if (value.is_number_integer() || value.is_number_unsigned()) {
        return value.get<int64_t>() == expected;
    }
    return false;
}

bool block_size_is(const nlohmann::json& value, int64_t rows, int64_t cols) {
    return value.is_array() && value.size() == 2 &&
           json_int_equals(value[0], rows) && json_int_equals(value[1], cols);
}

bool json_string_equals(const nlohmann::json& object, const char* key, const char* expected) {
    auto it = object.find(key);
    return it != object.end() && it->is_string() && it->get<std::string>() == expected;
}

Status validate_srd_config_root(const nlohmann::json& cfg) {
    if (!json_string_equals(cfg, "format_version", "srd_v1") &&
        !json_string_equals(cfg, "format_version", "srdt_v3")) {
        return Status::unsupported("srd_config.json requires format_version srd_v1 or srdt_v3", __FILE__, __LINE__);
    }
    auto cb = cfg.find("codebook_size");
    if (cb == cfg.end() || !json_int_equals(*cb, quantization::srd::kSrdCodebookSize)) {
        return Status::unsupported("srd_config.json requires codebook_size 4096", __FILE__, __LINE__);
    }
    auto ql = cfg.find("quantized_layers");
    if (ql == cfg.end() || !ql->is_object()) {
        return Status::invalid_argument("srd_config.json missing quantized_layers", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status validate_quark_mxfp4_scheme(const nlohmann::json& qc) {
    auto global = qc.find("global_quant_config");
    if (global == qc.end() || !global->is_object()) {
        return Status::unsupported(
            "HF quark quantization requires global_quant_config", __FILE__, __LINE__);
    }
    auto weight = global->find("weight");
    if (weight == global->end() || !weight->is_object()) {
        return Status::unsupported(
            "HF quark quantization requires a weight quant config", __FILE__, __LINE__);
    }
    if (!json_string_equals(*weight, "dtype", "fp4")) {
        return Status::unsupported("HF quark weight dtype must be fp4", __FILE__, __LINE__);
    }
    if (!json_string_equals(*weight, "qscheme", "per_group")) {
        return Status::unsupported("HF quark weight qscheme must be per_group", __FILE__, __LINE__);
    }
    auto group = weight->find("group_size");
    if (group == weight->end() ||
        !json_int_equals(*group, quantization::kMxfp4ScaleBlockK)) {
        return Status::unsupported("HF quark mxfp4 requires group_size 32", __FILE__, __LINE__);
    }
    if (!json_string_equals(*weight, "scale_format", "e8m0")) {
        return Status::unsupported("HF quark mxfp4 requires scale_format e8m0", __FILE__, __LINE__);
    }
    auto dynamic = weight->find("is_dynamic");
    if (dynamic != weight->end() && dynamic->is_boolean() && dynamic->get<bool>()) {
        return Status::unsupported("HF quark mxfp4 weights must be static", __FILE__, __LINE__);
    }
    auto export_config = qc.find("export");
    if (export_config != qc.end() && export_config->is_object()) {
        auto format = export_config->find("weight_format");
        if (format != export_config->end() && format->is_string() &&
            format->get<std::string>() != "real_quantized") {
            return Status::unsupported(
                "HF quark mxfp4 requires weight_format real_quantized", __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

uint64_t element_count(const std::vector<std::size_t>& shape) {
    uint64_t n = 1;
    for (const std::size_t d : shape) n *= static_cast<uint64_t>(d);
    return n;
}

Status spec_bytes(const shelf::io::StTensorSpec& spec, std::size_t elem_size, uint64_t& out) {
    uint64_t bytes = element_count(spec.shape);
    if (elem_size != 0 && bytes > UINT64_MAX / elem_size) {
        return Status::overflow("hf tensor byte count overflow", __FILE__, __LINE__);
    }
    bytes *= elem_size;
    if (bytes != spec.data_end - spec.data_begin) {
        return Status::invalid_argument("hf tensor byte count mismatch", __FILE__, __LINE__);
    }
    out = bytes;
    return Status::make_ok();
}

std::string crc_hex(const void* data, std::size_t bytes) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", crc32_iso_hdlc(data, bytes));
    return buf;
}

float bf16_bits_to_f32(uint16_t h) {
    uint32_t u = static_cast<uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

struct HfShardSet {
    std::string model_dir;
    std::map<std::string, std::string> shard_for_tensor;
    std::map<std::string, std::unique_ptr<shelf::io::SafetensorsReader>> readers;

    Result<const shelf::io::SafetensorsReader*> reader_for_shard(const std::string& shard) {
        auto it = readers.find(shard);
        if (it != readers.end()) return it->second.get();
        Status path_status = validate_shard_path(shard);
        if (!path_status.ok()) return path_status;
        auto opened = shelf::io::SafetensorsReader::open((fs::path(model_dir) / shard).string());
        if (!opened.ok()) return opened.status();
        auto inserted = readers.emplace(
            shard, std::make_unique<shelf::io::SafetensorsReader>(opened.release()));
        return inserted.first->second.get();
    }
};

Result<std::unique_ptr<HfShardSet>> open_shard_list(
    const std::string& model_dir, const std::vector<std::string>& shards) {
    auto set = std::make_unique<HfShardSet>();
    set->model_dir = model_dir;
    for (const std::string& shard : shards) {
        auto reader_result = set->reader_for_shard(shard);
        if (!reader_result.ok()) return reader_result.status();
        auto names = reader_result.value()->list_tensors();
        if (!names.ok()) return names.status();
        for (const std::string& name : names.value()) {
            auto inserted = set->shard_for_tensor.emplace(name, shard);
            if (!inserted.second && inserted.first->second != shard) {
                return Status::invalid_argument(
                    ("hf tensor appears in multiple shards: " + name).c_str(), __FILE__, __LINE__);
            }
        }
    }
    return set;
}

Result<std::unique_ptr<HfShardSet>> open_shard_set(const std::string& model_dir) {
    std::vector<std::string> shards;
    const fs::path index_path = fs::path(model_dir) / "model.safetensors.index.json";
    if (fs::exists(index_path)) {
        std::string text;
        Status st = read_file_text(index_path.string(), text);
        if (!st.ok()) return st;
        nlohmann::json index;
        try {
            index = nlohmann::json::parse(text);
        } catch (const nlohmann::json::exception& e) {
            return Status::invalid_argument(
                ("bad safetensors index: " + std::string(e.what())).c_str(), __FILE__, __LINE__);
        }
        if (!index.is_object() || !index.contains("weight_map") || !index["weight_map"].is_object()) {
            return Status::invalid_argument("safetensors index missing weight_map", __FILE__, __LINE__);
        }
        std::set<std::string> unique_shards;
        for (auto it = index["weight_map"].begin(); it != index["weight_map"].end(); ++it) {
            if (!it.value().is_string()) {
                return Status::invalid_argument("safetensors index shard path is not a string", __FILE__, __LINE__);
            }
            const std::string shard = it.value().get<std::string>();
            Status path_status = validate_shard_path(shard);
            if (!path_status.ok()) return path_status;
            unique_shards.insert(shard);
        }
        shards.assign(unique_shards.begin(), unique_shards.end());
    } else {
        shards.push_back("model.safetensors");
    }
    return open_shard_list(model_dir, shards);
}

Result<std::unique_ptr<HfShardSet>> open_srd_shard_set(
    const std::string& model_dir, const nlohmann::json& srd_cfg) {
    std::vector<std::string> shards;
    const fs::path srd_main = fs::path(model_dir) / "srd_model.safetensors";
    if (!fs::exists(srd_main)) {
        return Status::invalid_argument("srd_model.safetensors not found", __FILE__, __LINE__);
    }
    shards.push_back("srd_model.safetensors");
    auto mtp_it = srd_cfg.find("mtp_file");
    if (mtp_it != srd_cfg.end() && mtp_it->is_string()) {
        const std::string mtp_file = mtp_it->get<std::string>();
        if (!mtp_file.empty()) {
            Status path_status = validate_shard_path(mtp_file);
            if (!path_status.ok()) return path_status;
            if (fs::exists(fs::path(model_dir) / mtp_file)) {
                shards.push_back(mtp_file);
            }
        }
    }
    return open_shard_list(model_dir, shards);
}

QuantizedTensorRef make_ref(const std::string& physical, const std::string& dtype,
                            const void* data, std::size_t bytes, bool with_crc) {
    QuantizedTensorRef ref;
    ref.tensor = physical;
    ref.dtype = dtype;
    if (with_crc) ref.crc32 = crc_hex(data, bytes);
    return ref;
}

struct LoadedHfTensor {
    shelf::io::StTensorSpec spec;
    const void* data = nullptr;
    std::size_t bytes = 0;
};

Status load_hf_tensor(HfShardSet& shards, const std::string& name, LoadedHfTensor& out) {
    auto sit = shards.shard_for_tensor.find(name);
    if (sit == shards.shard_for_tensor.end()) {
        return Status::invalid_argument(("hf tensor not found: " + name).c_str(), __FILE__,
                                        __LINE__);
    }
    auto reader_result = shards.reader_for_shard(sit->second);
    if (!reader_result.ok()) return reader_result.status();
    auto spec_result = reader_result.value()->tensor_spec(name);
    if (!spec_result.ok()) return spec_result.status();
    out.spec = spec_result.value();
    auto data_result = reader_result.value()->tensor_data(name, out.bytes);
    if (!data_result.ok()) return data_result.status();
    out.data = data_result.value();
    return Status::make_ok();
}

Status synthesize_fp8_tensor(
    const shelf::io::SafetensorsReader* reader,
    HfShardSet& shards,
    HfQuantizedSource& source,
    const std::string& canonical,
    const std::string& scale_inv_name,
    const std::string& codes_shard,
    const std::string& scale_inv_shard,
    QuantizedTensorMetadata& out,
    bool with_crc) {
    auto spec_result = reader->tensor_spec(canonical);
    if (!spec_result.ok()) return spec_result.status();
    const shelf::io::StTensorSpec& codes_spec = spec_result.value();
    if ((codes_spec.dtype != shelf::io::SType::F8_E4M3 && codes_spec.dtype != shelf::io::SType::U8) ||
        codes_spec.shape.size() != 2) {
        return Status::unsupported(
            ("hf fp8 weight payload must be a rank-2 F8_E4M3 matrix: " + canonical).c_str(),
            __FILE__, __LINE__);
    }
    uint64_t codes_bytes = 0;
    Status bytes_status = spec_bytes(codes_spec, 1, codes_bytes);
    if (!bytes_status.ok()) return bytes_status;
    const uint64_t n = codes_spec.shape[0];
    const uint64_t k = codes_spec.shape[1];
    if ((k % quantization::kFp8ScaleBlockK) != 0u) {
        return Status::unsupported(
            ("hf fp8 weight K is not a multiple of 128: " + canonical).c_str(),
            __FILE__, __LINE__);
    }

    LoadedHfTensor scale;
    Status loaded = load_hf_tensor(shards, scale_inv_name, scale);
    if (!loaded.ok()) return loaded;
    const auto& scale_spec = scale.spec;
    const bool scale_bf16 = scale_spec.dtype == shelf::io::SType::BF16;
    const bool scale_f32 = scale_spec.dtype == shelf::io::SType::F32;
    if ((!scale_bf16 && !scale_f32) || scale_spec.shape.size() != 2 ||
        scale_spec.shape[0] !=
            (n + quantization::kFp8ScaleBlockN - 1u) / quantization::kFp8ScaleBlockN ||
        scale_spec.shape[1] != k / quantization::kFp8ScaleBlockK) {
        return Status::unsupported(
            ("hf fp8 scale tensor shape or dtype mismatch: " + scale_inv_name).c_str(),
            __FILE__, __LINE__);
    }
    const std::size_t scale_src_bytes = scale.bytes;
    const std::size_t scale_count = scale_spec.shape[0] * scale_spec.shape[1];
    const std::size_t scale_element_bytes = scale_bf16 ? 2u : 4u;
    if (scale_src_bytes != scale_count * scale_element_bytes) {
        return Status::invalid_argument(
            ("hf fp8 scale tensor byte count mismatch: " + scale_inv_name).c_str(),
            __FILE__, __LINE__);
    }
    std::vector<float>& staging = source.fp32_scale_staging[scale_inv_name];
    staging.resize(scale_count);
    if (scale_f32) {
        std::memcpy(staging.data(), scale.data,
                    scale_count * sizeof(float));
    } else {
        const auto* scale_src = static_cast<const std::uint8_t*>(scale.data);
        for (std::size_t i = 0; i < scale_count; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, scale_src + i * sizeof(bits), sizeof(bits));
            staging[i] = bf16_bits_to_f32(bits);
        }
    }

    std::size_t codes_src_bytes = 0;
    auto codes_data_result = reader->tensor_data(canonical, codes_src_bytes);
    if (!codes_data_result.ok()) return codes_data_result.status();
    if (codes_src_bytes != codes_bytes) {
        return Status::invalid_argument(
            ("hf fp8 weight byte count mismatch: " + canonical).c_str(), __FILE__, __LINE__);
    }

    out.role = "weight";
    out.encoding = QuantizedEncoding::Fp8;
    out.logical_shape = {static_cast<int64_t>(n), static_cast<int64_t>(k)};
    out.k_padded = quant_padded_k(k, quantization::QuantFormatId::Fp8Finegrained);
    out.codes = make_ref(canonical, "U8", codes_data_result.value(), codes_src_bytes, with_crc);
    out.metadata1 =
        make_ref(scale_inv_name, "F32", staging.data(), staging.size() * sizeof(float), with_crc);
    source.shard_for_physical[canonical] = codes_shard;
    source.shard_for_physical[scale_inv_name] = scale_inv_shard;
    return Status::make_ok();
}

Status synthesize_mxfp4_tensor(
    const shelf::io::SafetensorsReader* reader,
    HfShardSet& shards,
    HfQuantizedSource& source,
    const std::string& canonical,
    const std::string& scale_name,
    const std::string& codes_shard,
    const std::string& scale_shard,
    QuantizedTensorMetadata& out,
    bool with_crc) {
    auto spec_result = reader->tensor_spec(canonical);
    if (!spec_result.ok()) return spec_result.status();
    const shelf::io::StTensorSpec& codes_spec = spec_result.value();
    if (codes_spec.dtype != shelf::io::SType::U8 || codes_spec.shape.size() != 2) {
        return Status::unsupported(
            ("hf mxfp4 weight payload must be a rank-2 U8 matrix: " + canonical).c_str(),
            __FILE__, __LINE__);
    }
    const uint64_t n = codes_spec.shape[0];
    const uint64_t packed_k = codes_spec.shape[1];
    const uint64_t k = packed_k * quantization::kMxfp4WeightsPerCode;
    uint64_t codes_bytes = 0;
    Status bytes_status = spec_bytes(codes_spec, 1, codes_bytes);
    if (!bytes_status.ok()) return bytes_status;
    if ((k % quantization::kMxfp4ScaleBlockK) != 0u) {
        return Status::unsupported(
            ("hf mxfp4 weight logical K is not a multiple of 32: " + canonical).c_str(),
            __FILE__, __LINE__);
    }
    const uint64_t scale_k = k / quantization::kMxfp4ScaleBlockK;

    LoadedHfTensor scale;
    Status loaded = load_hf_tensor(shards, scale_name, scale);
    if (!loaded.ok()) return loaded;
    const auto& scale_spec = scale.spec;
    if (scale_spec.dtype != shelf::io::SType::U8 || scale_spec.shape.size() != 2 ||
        scale_spec.shape[0] != n || scale_spec.shape[1] != scale_k) {
        return Status::unsupported(
            ("hf mxfp4 scale tensor shape or dtype mismatch: " + scale_name).c_str(),
            __FILE__, __LINE__);
    }
    const std::size_t scale_src_bytes = scale.bytes;
    if (scale_src_bytes != n * scale_k) {
        return Status::invalid_argument(
            ("hf mxfp4 scale tensor byte count mismatch: " + scale_name).c_str(),
            __FILE__, __LINE__);
    }

    std::size_t codes_src_bytes = 0;
    auto codes_data_result = reader->tensor_data(canonical, codes_src_bytes);
    if (!codes_data_result.ok()) return codes_data_result.status();
    if (codes_src_bytes != codes_bytes) {
        return Status::invalid_argument(
            ("hf mxfp4 weight byte count mismatch: " + canonical).c_str(), __FILE__, __LINE__);
    }

    out.role = "weight";
    out.encoding = QuantizedEncoding::Mxfp4;
    out.logical_shape = {static_cast<int64_t>(n), static_cast<int64_t>(k)};
    out.k_padded = quant_padded_k(k, quantization::QuantFormatId::Mxfp4Finegrained);
    out.scale_block_n = 1u;
    out.scale_block_k = quantization::kMxfp4ScaleBlockK;
    out.codes = make_ref(canonical, "U8", codes_data_result.value(), codes_src_bytes, with_crc);
    out.metadata1 =
        make_ref(scale_name, "E8M0", scale.data, scale_src_bytes, with_crc);
    source.shard_for_physical[canonical] = codes_shard;
    source.shard_for_physical[scale_name] = scale_shard;
    return Status::make_ok();
}

Status synthesize_fp8_perchannel_tensor(
    const shelf::io::SafetensorsReader* reader,
    HfShardSet& shards,
    HfQuantizedSource& source,
    const std::string& canonical,
    const std::string& scale_name,
    const std::string& codes_shard,
    const std::string& scale_shard,
    QuantizedTensorMetadata& out,
    bool with_crc) {
    auto spec_result = reader->tensor_spec(canonical);
    if (!spec_result.ok()) return spec_result.status();
    const shelf::io::StTensorSpec& codes_spec = spec_result.value();
    if (codes_spec.dtype != shelf::io::SType::F8_E4M3 || codes_spec.shape.size() != 2) {
        return Status::unsupported(
            ("hf per-channel fp8 weight payload must be a rank-2 F8_E4M3 matrix: " +
             canonical)
                .c_str(),
            __FILE__, __LINE__);
    }
    const uint64_t n = codes_spec.shape[0];
    const uint64_t k = codes_spec.shape[1];
    uint64_t codes_bytes = 0;
    Status st = spec_bytes(codes_spec, 1, codes_bytes);
    if (!st.ok()) return st;

    LoadedHfTensor scale;
    Status loaded = load_hf_tensor(shards, scale_name, scale);
    if (!loaded.ok()) return loaded;
    const auto& scale_spec = scale.spec;
    if (scale_spec.dtype != shelf::io::SType::F32 ||
        !((scale_spec.shape.size() == 1u && scale_spec.shape[0] == n) ||
          (scale_spec.shape.size() == 2u && scale_spec.shape[0] == n &&
           scale_spec.shape[1] == 1u))) {
        return Status::unsupported(
            ("hf fp8 per-channel scale must be F32 [n]: " + scale_name).c_str(),
            __FILE__, __LINE__);
    }
    const std::size_t scale_src_bytes = scale.bytes;
    if (scale_src_bytes != n * sizeof(float)) {
        return Status::invalid_argument(
            ("hf fp8 per-channel scale byte count mismatch: " + scale_name).c_str(),
            __FILE__, __LINE__);
    }
    std::size_t codes_src_bytes = 0;
    auto codes_data = reader->tensor_data(canonical, codes_src_bytes);
    if (!codes_data.ok()) return codes_data.status();
    if (codes_src_bytes != codes_bytes) {
        return Status::invalid_argument(
            ("hf fp8 per-channel weight byte count mismatch: " + canonical).c_str(),
            __FILE__, __LINE__);
    }

    if (scale_spec.shape.size() == 2) {
        auto& rows = source.fp32_scale_staging[scale_name];
        rows.resize(n);
        std::memcpy(rows.data(), scale.data, scale_src_bytes);
    }

    out.role = "weight";
    out.encoding = QuantizedEncoding::Fp8PerChannel;
    out.layout = quantization::manifest::kFp8PerChannelLayoutName;
    out.logical_shape = {static_cast<int64_t>(n), static_cast<int64_t>(k)};
    out.k_padded = k;
    out.scale_block_n = 1;
    out.scale_block_k = 0;
    out.codes = make_ref(canonical, "U8", codes_data.value(), codes_src_bytes, with_crc);
    out.metadata1 =
        make_ref(scale_name, "F32", scale.data, scale_src_bytes, with_crc);
    source.shard_for_physical[canonical] = codes_shard;
    source.shard_for_physical[scale_name] = scale_shard;
    return Status::make_ok();
}

std::string strip_weight_suffix(const std::string& name) {
    static const std::string kSuffix = ".weight";
    if (name.size() > kSuffix.size() &&
        name.compare(name.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0) {
        return name.substr(0, name.size() - kSuffix.size());
    }
    return name;
}

Status synthesize_exl3_tensor(
    HfShardSet& shards,
    HfQuantizedSource& source,
    const std::string& canonical,
    const std::string& prefix,
    bool with_crc,
    QuantizedTensorMetadata& out) {
    const std::string trellis_name = prefix + ".trellis";
    const std::string suh_name = prefix + ".suh";
    const std::string svh_name = prefix + ".svh";
    const std::string marker_name = prefix + ".mul1";

    LoadedHfTensor trellis;
    Status st = load_hf_tensor(shards, trellis_name, trellis);
    if (!st.ok()) return st;
    LoadedHfTensor suh, svh;
    st = load_hf_tensor(shards, suh_name, suh);
    if (!st.ok()) return st;
    st = load_hf_tensor(shards, svh_name, svh);
    if (!st.ok()) return st;
    if (suh.spec.shape.size() != 1 || svh.spec.shape.size() != 1 ||
        trellis.spec.dtype != shelf::io::SType::I16)
        return Status::invalid_argument("invalid EXL3 tensor geometry", __FILE__, __LINE__);
    const uint64_t k = suh.spec.shape[0], n = svh.spec.shape[0];
    if (!k || !n || k > UINT32_MAX || n > UINT32_MAX || k % 128u || n % 128u)
        return Status::invalid_argument("invalid EXL3 matrix dimensions", __FILE__, __LINE__);
    const std::string rates_name = prefix + ".rowblk_rates";
    const std::string offsets_name = prefix + ".rowblk_word_offs";
    const bool mixed = shards.shard_for_tensor.count(rates_name);
    if (mixed != bool(shards.shard_for_tensor.count(offsets_name)))
        return Status::invalid_argument("incomplete EXL3 row block table", __FILE__, __LINE__);
    uint32_t ka = 0;
    bool half = false;
    if (mixed) {
        LoadedHfTensor rates, offsets;
        st = load_hf_tensor(shards, rates_name, rates);
        if (!st.ok()) return st;
        st = load_hf_tensor(shards, offsets_name, offsets);
        if (!st.ok()) return st;
        const size_t count = n / 128u;
        if (trellis.spec.shape.size() != 1 || rates.spec.dtype != shelf::io::SType::U8 ||
            rates.spec.shape.size() != 1 || rates.spec.shape[0] != count ||
            offsets.spec.dtype != shelf::io::SType::I64 || offsets.spec.shape.size() != 1 ||
            offsets.spec.shape[0] != count + 1u)
            return Status::invalid_argument("invalid EXL3 row block table shape", __FILE__, __LINE__);
        for (size_t b = 0; b <= count; ++b) {
            uint64_t offset;
            std::memcpy(&offset, static_cast<const uint8_t*>(offsets.data) + b * 8u, 8u);
            const uint32_t rate = b < count ? static_cast<const uint8_t*>(rates.data)[b] : 0u;
            out.row_blocks.push_back({offset, rate});
        }
        if (trellis.bytes % 4u || !quantization::exl3::exl3_valid_row_blocks(
                k, n, out.row_blocks.data(), out.row_blocks.size(), trellis.bytes / 4u))
            return Status::invalid_argument("invalid EXL3 row block table", __FILE__, __LINE__);
        source.manifest.payload_bytes += rates.bytes + offsets.bytes;
    } else {
        const auto& shape = trellis.spec.shape;
        if (shape.size() != 3 || shape[0] != k / 16u || shape[1] != n / 16u ||
            shape[2] > 128u || shape[2] % 8u ||
            !quantization::exl3::exl3_valid_rate_x2(shape[2] / 8u))
            return Status::invalid_argument("invalid EXL3 tile shape or rate", __FILE__, __LINE__);
        ka = shape[2] / 16u;
        half = (shape[2] % 16u) != 0;
    }
    if (suh.spec.dtype != shelf::io::SType::F16 || suh.spec.shape.size() != 1 ||
        suh.spec.shape[0] != k || suh.bytes != k * 2u) {
        return Status::unsupported(
            ("hf exl3 suh shape or dtype mismatch: " + suh_name).c_str(), __FILE__, __LINE__);
    }
    if (svh.spec.dtype != shelf::io::SType::F16 || svh.spec.shape.size() != 1 ||
        svh.spec.shape[0] != n || svh.bytes != n * 2u) {
        return Status::unsupported(
            ("hf exl3 svh shape or dtype mismatch: " + svh_name).c_str(), __FILE__, __LINE__);
    }

    if (shards.shard_for_tensor.count(marker_name) == 0u) {
        if (shards.shard_for_tensor.count(prefix + ".mcg") != 0u) {
            return Status::unsupported(
                ("hf exl3 mcg codebook is not supported: " + canonical).c_str(), __FILE__,
                __LINE__);
        }
        return Status::unsupported(
            ("hf exl3 tensor has no .mul1 marker: " + canonical).c_str(), __FILE__, __LINE__);
    }
    LoadedHfTensor marker;
    st = load_hf_tensor(shards, marker_name, marker);
    if (!st.ok()) return st;
    if (marker.spec.dtype != shelf::io::SType::I32 || !marker.spec.shape.empty() ||
        marker.bytes != 4u) {
        return Status::unsupported(
            ("hf exl3 marker must be an I32 scalar: " + marker_name).c_str(), __FILE__,
            __LINE__);
    }

    uint32_t multiplier = 0;
    std::memcpy(&multiplier, marker.data, sizeof(multiplier));
    if (multiplier != shelf::quantization::exl3::kExl3Mul24Multiplier) {
        return Status::unsupported("hf exl3 codebook is not mul24", __FILE__, __LINE__);
    }

    out.role = "weight";
    out.encoding = QuantizedEncoding::Exl3;
    out.layout = shelf::quantization::manifest::kExl3LayoutName;
    out.logical_shape = {static_cast<int64_t>(n), static_cast<int64_t>(k)};
    out.k_padded = k;
    out.exl3_ka = ka;
    out.exl3_half = half;
    out.codes =
        make_ref(trellis_name, "U8", trellis.data, trellis.bytes, with_crc);
    out.suh = make_ref(suh_name, "FP16", suh.data, suh.bytes, with_crc);
    out.svh = make_ref(svh_name, "FP16", svh.data, svh.bytes, with_crc);
    out.marker = make_ref(marker_name, "I32", marker.data, marker.bytes, with_crc);

    source.shard_for_physical[trellis_name] = shards.shard_for_tensor.at(trellis_name);
    source.shard_for_physical[suh_name] = shards.shard_for_tensor.at(suh_name);
    source.shard_for_physical[svh_name] = shards.shard_for_tensor.at(svh_name);
    source.shard_for_physical[marker_name] = shards.shard_for_tensor.at(marker_name);
    return Status::make_ok();
}

Status synthesize_srd_tensor(
    HfShardSet& shards,
    HfQuantizedSource& source,
    const nlohmann::json& layer_cfg,
    const std::string& canonical,
    const std::string& prefix,
    bool with_crc,
    QuantizedTensorMetadata& out) {
    if (!layer_cfg.is_object()) {
        return Status::invalid_argument(
            ("srd layer config is not an object: " + prefix).c_str(), __FILE__, __LINE__);
    }
    if (layer_cfg.value("heterogeneous_bands", false)) {
        return Status::unsupported(
            ("srd heterogeneous_bands is not supported: " + canonical).c_str(), __FILE__, __LINE__);
    }
    if (layer_cfg.value("has_s_in", false)) {
        return Status::unsupported(
            ("srd has_s_in is not supported: " + canonical).c_str(), __FILE__, __LINE__);
    }
    if (layer_cfg.value("has_bias", false)) {
        return Status::unsupported(
            ("srd has_bias is not supported: " + canonical).c_str(), __FILE__, __LINE__);
    }
    if (!json_string_equals(layer_cfg, "scale_mode", "per_channel")) {
        return Status::unsupported(
            ("srd requires scale_mode per_channel: " + canonical).c_str(), __FILE__, __LINE__);
    }
    if (!json_string_equals(layer_cfg, "scale_dtype", "fp16")) {
        return Status::unsupported(
            ("srd requires scale_dtype fp16: " + canonical).c_str(), __FILE__, __LINE__);
    }
    const bool has_su = layer_cfg.value("has_su", false);
    const bool has_sv = layer_cfg.value("has_sv", false);
    const bool has_inv_row_perm = layer_cfg.value("has_inv_row_perm", false);
    const bool has_act_mu = layer_cfg.value("has_act_mu", false);
    const bool has_mean_bias = layer_cfg.value("has_mean_bias", false);
    if ((has_su || has_sv) && !json_string_equals(layer_cfg, "rot_scale_dtype", "fp16")) {
        return Status::unsupported(
            ("srd requires rot_scale_dtype fp16: " + canonical).c_str(), __FILE__, __LINE__);
    }

    const uint64_t n = layer_cfg.value("out_features", uint64_t{0});
    const uint64_t k = layer_cfg.value("in_features", uint64_t{0});
    const uint64_t dense_rows = layer_cfg.value("dense_rows", uint64_t{0});
    const uint32_t had_k = layer_cfg.value("had_k", uint32_t{1});
    const uint32_t had_n = layer_cfg.value("had_n", uint32_t{1});
    const uint32_t dmode = layer_cfg.value("dmode", uint32_t{0});
    const uint32_t trellis_version = layer_cfg.value("trellis_version", uint32_t{0});
    const bool is_v3 = trellis_version == 3u;
    const uint32_t tile_n = is_v3 ? quantization::srd::kSrdtV3TileN
                                  : quantization::srd::kSrdTileN;

    if (n == 0u || k == 0u || n > UINT32_MAX || k > UINT32_MAX ||
        (k % quantization::srd::kSrdBlockWeights) != 0u ||
        (n % tile_n) != 0u ||
        dense_rows > n ||
        (dense_rows % tile_n) != 0u ||
        !quantization::srd::srd_valid_had_k(had_k) ||
        !quantization::srd::srd_valid_had_n(had_n) ||
        (k % had_k) != 0u || (n % had_n) != 0u || dmode > 1u) {
        return Status::unsupported(
            ("srd layer geometry or parameters unsupported: " + canonical).c_str(),
            __FILE__, __LINE__);
    }

    const uint32_t base_bits = layer_cfg.value("base_bits", uint32_t{4});
    const uint64_t mid_rows = layer_cfg.value("mid_rows", uint64_t{0});
    const uint64_t base_rows = layer_cfg.value("base_rows", uint64_t{0});
    const std::string input_transform = layer_cfg.value("input_transform", std::string("h128"));
    const bool two_pass_h128 = (input_transform == "h128_2pass");
    if (input_transform != "h128" && !two_pass_h128) {
        return Status::unsupported(
            ("srd unsupported input_transform: " + canonical).c_str(), __FILE__, __LINE__);
    }
    if (two_pass_h128 && (had_k != 128u || static_cast<uint64_t>(k) * sizeof(uint16_t) > 64512ull)) {
        return Status::unsupported(
            ("srd h128_2pass requires had_k=128 and K*2<=64512: " + canonical).c_str(),
            __FILE__, __LINE__);
    }
    if (is_v3) {
        if ((base_bits != 3u && base_bits != 4u) ||
            (mid_rows % tile_n) != 0u || (base_rows % tile_n) != 0u ||
            dense_rows + mid_rows + base_rows != n) {
            return Status::unsupported(
                ("srdt_v3 band geometry invalid: " + canonical).c_str(), __FILE__, __LINE__);
        }
    }

    const uint64_t n_srd = n - dense_rows;
    const uint64_t k_blocks = k / quantization::srd::kSrdBlockWeights;

    const std::string codebook_name = "srd.tp_biased";
    LoadedHfTensor codebook;
    Status st = load_hf_tensor(shards, codebook_name, codebook);
    if (!st.ok()) return st;
    if (codebook.spec.dtype != shelf::io::SType::I32 || codebook.spec.shape.size() != 1u ||
        codebook.spec.shape[0] != quantization::srd::kSrdCodebookSize ||
        codebook.bytes != quantization::srd::kSrdCodebookSize * 4u) {
        return Status::invalid_argument("invalid srd.tp_biased codebook tensor", __FILE__, __LINE__);
    }

    if (is_v3) {
        const std::string payload_name = prefix + ".weight_payload";
        const std::string scales_name = prefix + ".scales";
        LoadedHfTensor payload, scales;
        st = load_hf_tensor(shards, payload_name, payload);
        if (!st.ok()) return st;
        st = load_hf_tensor(shards, scales_name, scales);
        if (!st.ok()) return st;
        const uint64_t expected_bytes = quantization::srd::srdt_v3_payload_bytes(
            k, dense_rows, mid_rows, base_rows, base_bits);
        if (payload.spec.dtype != shelf::io::SType::U8 || payload.spec.shape.size() != 1u ||
            payload.spec.shape[0] != expected_bytes || payload.bytes != expected_bytes) {
            return Status::invalid_argument(
                ("invalid srdt_v3 weight_payload tensor: " + payload_name).c_str(), __FILE__, __LINE__);
        }
        if (scales.spec.dtype != shelf::io::SType::F16 || scales.spec.shape.size() != 1u ||
            scales.spec.shape[0] != n || scales.bytes != n * 2u) {
            return Status::invalid_argument(
                ("invalid srdt_v3 scales tensor: " + scales_name).c_str(), __FILE__, __LINE__);
        }
        out.codes = make_ref(payload_name, "U8", payload.data, payload.bytes, with_crc);
        out.metadata1 = make_ref(scales_name, "FP16", scales.data, scales.bytes, with_crc);
        source.shard_for_physical[payload_name] = shards.shard_for_tensor.at(payload_name);
        source.shard_for_physical[scales_name] = shards.shard_for_tensor.at(scales_name);
    } else {
        if (n_srd > 0u) {
            const std::string payload_name = prefix + ".weight_payload";
            const std::string scales_name = prefix + ".scales";
            LoadedHfTensor payload, scales;
            st = load_hf_tensor(shards, payload_name, payload);
            if (!st.ok()) return st;
            st = load_hf_tensor(shards, scales_name, scales);
            if (!st.ok()) return st;
            if (payload.spec.dtype != shelf::io::SType::I32 || payload.spec.shape.size() != 3u ||
                payload.spec.shape[0] != n_srd || payload.spec.shape[1] != k_blocks ||
                payload.spec.shape[2] != 4u || payload.bytes != n_srd * k_blocks * 16u) {
                return Status::invalid_argument(
                    ("invalid srd weight_payload tensor: " + payload_name).c_str(), __FILE__, __LINE__);
            }
            if (scales.spec.dtype != shelf::io::SType::F16 || scales.spec.shape.size() != 1u ||
                scales.spec.shape[0] != n_srd || scales.bytes != n_srd * 2u) {
                return Status::invalid_argument(
                    ("invalid srd scales tensor: " + scales_name).c_str(), __FILE__, __LINE__);
            }
            out.codes = make_ref(payload_name, "I32", payload.data, payload.bytes, with_crc);
            out.metadata1 = make_ref(scales_name, "FP16", scales.data, scales.bytes, with_crc);
            source.shard_for_physical[payload_name] = shards.shard_for_tensor.at(payload_name);
            source.shard_for_physical[scales_name] = shards.shard_for_tensor.at(scales_name);
        }

        if (dense_rows > 0u) {
            const std::string dense_q_name = prefix + ".dense_q_i8";
            const std::string dense_s_name = prefix + ".dense_scales";
            LoadedHfTensor dense_q, dense_s;
            st = load_hf_tensor(shards, dense_q_name, dense_q);
            if (!st.ok()) return st;
            st = load_hf_tensor(shards, dense_s_name, dense_s);
            if (!st.ok()) return st;
            if (dense_q.spec.dtype != shelf::io::SType::I8 || dense_q.spec.shape.size() != 2u ||
                dense_q.spec.shape[0] != dense_rows || dense_q.spec.shape[1] != k ||
                dense_q.bytes != dense_rows * k) {
                return Status::invalid_argument(
                    ("invalid srd dense_q_i8 tensor: " + dense_q_name).c_str(), __FILE__, __LINE__);
            }
            if (dense_s.spec.dtype != shelf::io::SType::F16 || dense_s.spec.shape.size() != 1u ||
                dense_s.spec.shape[0] != dense_rows || dense_s.bytes != dense_rows * 2u) {
                return Status::invalid_argument(
                    ("invalid srd dense_scales tensor: " + dense_s_name).c_str(), __FILE__, __LINE__);
            }
            out.metadata2 = make_ref(dense_q_name, "I8", dense_q.data, dense_q.bytes, with_crc);
            out.metadata3 = make_ref(dense_s_name, "FP16", dense_s.data, dense_s.bytes, with_crc);
            source.shard_for_physical[dense_q_name] = shards.shard_for_tensor.at(dense_q_name);
            source.shard_for_physical[dense_s_name] = shards.shard_for_tensor.at(dense_s_name);
        }
    }

    if (has_inv_row_perm) {
        const std::string perm_name = prefix + ".inv_row_perm";
        LoadedHfTensor perm;
        st = load_hf_tensor(shards, perm_name, perm);
        if (!st.ok()) return st;
        if (perm.spec.dtype != shelf::io::SType::I64 || perm.spec.shape.size() != 1u ||
            perm.spec.shape[0] != n || perm.bytes != n * 8u) {
            return Status::invalid_argument(
                ("invalid srd inv_row_perm tensor: " + perm_name).c_str(), __FILE__, __LINE__);
        }
        out.metadata4 = make_ref(perm_name, "I64", perm.data, perm.bytes, with_crc);
        source.shard_for_physical[perm_name] = shards.shard_for_tensor.at(perm_name);
    }

    if (has_su) {
        const std::string su_name = prefix + ".su";
        LoadedHfTensor su;
        st = load_hf_tensor(shards, su_name, su);
        if (!st.ok()) return st;
        if (su.spec.dtype != shelf::io::SType::F16 || su.spec.shape.size() != 1u ||
            su.spec.shape[0] != k || su.bytes != k * 2u) {
            return Status::invalid_argument(
                ("invalid srd su tensor: " + su_name).c_str(), __FILE__, __LINE__);
        }
        out.suh = make_ref(su_name, "FP16", su.data, su.bytes, with_crc);
        source.shard_for_physical[su_name] = shards.shard_for_tensor.at(su_name);
    }

    if (has_sv) {
        const std::string sv_name = prefix + ".sv";
        LoadedHfTensor sv;
        st = load_hf_tensor(shards, sv_name, sv);
        if (!st.ok()) return st;
        if (sv.spec.dtype != shelf::io::SType::F16 || sv.spec.shape.size() != 1u ||
            sv.spec.shape[0] != n || sv.bytes != n * 2u) {
            return Status::invalid_argument(
                ("invalid srd sv tensor: " + sv_name).c_str(), __FILE__, __LINE__);
        }
        out.svh = make_ref(sv_name, "FP16", sv.data, sv.bytes, with_crc);
        source.shard_for_physical[sv_name] = shards.shard_for_tensor.at(sv_name);
    }

    if (has_act_mu) {
        const std::string mu_name = prefix + ".act_mu";
        LoadedHfTensor mu;
        st = load_hf_tensor(shards, mu_name, mu);
        if (!st.ok()) return st;
        if (mu.spec.dtype != shelf::io::SType::F32 || mu.spec.shape.size() != 1u ||
            mu.spec.shape[0] != k || mu.bytes != k * 4u) {
            return Status::invalid_argument(
                ("invalid srd act_mu tensor: " + mu_name).c_str(), __FILE__, __LINE__);
        }
        out.srd_act_mu = make_ref(mu_name, "FP32", mu.data, mu.bytes, with_crc);
        source.shard_for_physical[mu_name] = shards.shard_for_tensor.at(mu_name);
    }

    if (has_mean_bias) {
        const std::string mb_name = prefix + ".mean_bias";
        LoadedHfTensor mb;
        st = load_hf_tensor(shards, mb_name, mb);
        if (!st.ok()) return st;
        if (mb.spec.dtype != shelf::io::SType::F32 || mb.spec.shape.size() != 1u ||
            mb.spec.shape[0] != n || mb.bytes != n * 4u) {
            return Status::invalid_argument(
                ("invalid srd mean_bias tensor: " + mb_name).c_str(), __FILE__, __LINE__);
        }
        out.srd_mean_bias = make_ref(mb_name, "FP32", mb.data, mb.bytes, with_crc);
        source.shard_for_physical[mb_name] = shards.shard_for_tensor.at(mb_name);
    }

    out.role = "weight";
    out.encoding = QuantizedEncoding::Srd;
    out.layout = is_v3 ? shelf::quantization::manifest::kSrdtV3LayoutName
                       : shelf::quantization::manifest::kSrdLayoutName;
    out.logical_shape = {static_cast<int64_t>(n), static_cast<int64_t>(k)};
    out.k_padded = k;
    out.srd_dense_rows = static_cast<uint32_t>(dense_rows);
    out.srd_had_k = had_k;
    out.srd_had_n = had_n;
    out.srd_dmode = dmode;
    out.srd_trellis_version = trellis_version;
    out.srd_base_bits = base_bits;
    out.srd_mid_rows = static_cast<uint32_t>(mid_rows);
    out.srd_base_rows = static_cast<uint32_t>(base_rows);
    out.srd_two_pass_h128 = two_pass_h128;
    out.marker = make_ref(codebook_name, "I32", codebook.data, codebook.bytes, with_crc);
    source.shard_for_physical[codebook_name] = shards.shard_for_tensor.at(codebook_name);
    return Status::make_ok();
}

bool valid_fp16_nonnegative_finite(uint16_t bits) noexcept {
    if ((bits & 0x7C00u) == 0x7C00u) return false;
    if ((bits & 0x8000u) != 0u && (bits & 0x7FFFu) != 0u) return false;
    return true;
}

Status synthesize_int8_w32_tensor(
    HfShardSet& shards,
    HfQuantizedSource& source,
    const std::string& canonical,
    const std::string& prefix,
    bool with_crc,
    QuantizedTensorMetadata& out) {
    const std::string codes_name = prefix + ".int8_w32";
    const std::string scales_name = prefix + ".int8_w32_scales";

    LoadedHfTensor codes;
    Status st = load_hf_tensor(shards, codes_name, codes);
    if (!st.ok()) return st;
    LoadedHfTensor scales;
    st = load_hf_tensor(shards, scales_name, scales);
    if (!st.ok()) return st;

    if (codes.spec.dtype != shelf::io::SType::I8 || codes.spec.shape.size() != 2) {
        return Status::invalid_argument(
            ("invalid int8_w32 codes dtype or rank: " + codes_name).c_str(), __FILE__, __LINE__);
    }
    if (scales.spec.dtype != shelf::io::SType::F16 || scales.spec.shape.size() != 2) {
        return Status::invalid_argument(
            ("invalid int8_w32 scales dtype or rank: " + scales_name).c_str(), __FILE__, __LINE__);
    }
    const uint64_t rows = codes.spec.shape[0];
    const uint64_t cols = codes.spec.shape[1];
    if (rows == 0 || cols == 0 || (cols % shelf::quantization::kInt8W32ScaleBlockK) != 0u) {
        return Status::invalid_argument(
            ("invalid int8_w32 dimensions: " + codes_name).c_str(), __FILE__, __LINE__);
    }
    const uint64_t blocks = cols / shelf::quantization::kInt8W32ScaleBlockK;
    if (scales.spec.shape[0] != rows || scales.spec.shape[1] != blocks) {
        return Status::invalid_argument(
            ("int8_w32 scales shape mismatch: " + scales_name).c_str(), __FILE__, __LINE__);
    }
    if (codes.bytes != rows * cols || scales.bytes != rows * blocks * 2u) {
        return Status::invalid_argument(
            ("int8_w32 payload byte count mismatch: " + canonical).c_str(), __FILE__, __LINE__);
    }
    const auto* scale_src = static_cast<const uint8_t*>(scales.data);
    const std::size_t scale_count = scales.bytes / 2u;
    for (std::size_t i = 0; i < scale_count; ++i) {
        std::uint16_t bits = 0;
        std::memcpy(&bits, scale_src + i * sizeof(bits), sizeof(bits));
        if (!valid_fp16_nonnegative_finite(bits)) {
            return Status::invalid_argument(
                ("int8_w32 scale is non-finite or negative: " + scales_name).c_str(),
                __FILE__, __LINE__);
        }
    }

    out.role = "weight";
    out.encoding = QuantizedEncoding::Int8W32;
    out.layout = shelf::quantization::manifest::kInt8W32LayoutName;
    out.logical_shape = {static_cast<int64_t>(rows), static_cast<int64_t>(cols)};
    out.k_padded = cols;
    out.scale_block_n = 1;
    out.scale_block_k = shelf::quantization::kInt8W32ScaleBlockK;
    out.codes = make_ref(codes_name, "I8", codes.data, codes.bytes, with_crc);
    out.metadata1 = make_ref(scales_name, "FP16", scales.data, scales.bytes, with_crc);

    source.shard_for_physical[codes_name] = shards.shard_for_tensor.at(codes_name);
    source.shard_for_physical[scales_name] = shards.shard_for_tensor.at(scales_name);
    return Status::make_ok();
}

Status synthesize_bf16_tensor(
    const shelf::io::SafetensorsReader* reader,
    HfQuantizedSource& source,
    const std::string& canonical,
    const std::string& codes_shard,
    QuantizedTensorMetadata& out,
    bool with_crc) {
    auto spec_result = reader->tensor_spec(canonical);
    if (!spec_result.ok()) return spec_result.status();
    const shelf::io::StTensorSpec& spec = spec_result.value();
    if (spec.dtype != shelf::io::SType::BF16 && spec.dtype != shelf::io::SType::F16 &&
        spec.dtype != shelf::io::SType::F32) {
        return Status::unsupported(
            ("hf unquantized tensor has unsupported dtype: " + canonical).c_str(),
            __FILE__, __LINE__);
    }
    if (spec.shape.empty()) {
        return Status::invalid_argument(
            ("hf bf16 tensor has an empty shape: " + canonical).c_str(),
            __FILE__, __LINE__);
    }
    const std::size_t elem_size = (spec.dtype == shelf::io::SType::F32) ? 4u : 2u;
    uint64_t data_bytes = 0;
    Status bytes_status = spec_bytes(spec, elem_size, data_bytes);
    if (!bytes_status.ok()) return bytes_status;
    std::size_t src_bytes = 0;
    auto data_result = reader->tensor_data(canonical, src_bytes);
    if (!data_result.ok()) return data_result.status();

    out.encoding = QuantizedEncoding::Bf16;
    for (const std::size_t d : spec.shape) {
        out.logical_shape.push_back(static_cast<int64_t>(d));
    }
    out.k_padded = quant_padded_k(spec.shape.back(), quantization::QuantFormatId::Bf16);
    if (spec.dtype == shelf::io::SType::F32) {
        const std::size_t count = src_bytes / 4u;
        std::vector<uint16_t>& staging = source.bf16_staging[canonical];
        staging.resize(count);
        const auto* src = static_cast<const uint8_t*>(data_result.value());
        for (std::size_t i = 0; i < count; ++i) {
            float value = 0.0f;
            std::memcpy(&value, src + i * sizeof(value), sizeof(value));
            staging[i] = shelf::f32_to_bf16_rne(value);
        }
        out.data = make_ref(canonical, "BF16", staging.data(), staging.size() * 2u, with_crc);
    } else if (spec.dtype == shelf::io::SType::F16) {
        const std::size_t count = src_bytes / 2u;
        std::vector<uint16_t>& staging = source.bf16_staging[canonical];
        staging.resize(count);
        const auto* src = static_cast<const uint8_t*>(data_result.value());
        for (std::size_t i = 0; i < count; ++i) {
            std::uint16_t bits = 0;
            std::memcpy(&bits, src + i * sizeof(bits), sizeof(bits));
            staging[i] = shelf::f32_to_bf16_rne(
                quantization::exl3::f32_from_f16_bits(bits));
        }
        out.data = make_ref(canonical, "BF16", staging.data(), staging.size() * 2u, with_crc);
    } else {
        out.data = make_ref(canonical, "BF16", data_result.value(), src_bytes, with_crc);
    }
    out.role = spec.shape.size() >= 2 ? "weight" : "norm";
    source.shard_for_physical[canonical] = codes_shard;
    return Status::make_ok();
}

bool has_int8_w32_tensors(const HfShardSet& shard_set) {
    auto has_suffix = [](const std::string& s, const char* suffix) {
        const std::size_t n = std::strlen(suffix);
        return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
    };
    for (const auto& kv : shard_set.shard_for_tensor) {
        if (has_suffix(kv.first, ".int8_w32") || has_suffix(kv.first, ".int8_w32_scales")) {
            return true;
        }
    }
    return false;
}

}

bool is_hf_quantized_model_dir(const std::string& model_dir) {
    if (has_srd_config_file(model_dir)) {
        auto cfg = read_srd_config_json(model_dir);
        if (cfg.ok() && validate_srd_config_root(cfg.value()).ok()) {
            return true;
        }
    }
    auto config = read_config_json(model_dir);
    if (!config.ok()) return false;
    auto qc = resolve_quantization_config(config.value());
    if (!qc.ok()) return false;
    if (qc.value() != nullptr) {
        return supported_hf_quant_method_name(qc.value());
    }
    auto shard_set = open_shard_set(model_dir);
    return shard_set.ok() && has_int8_w32_tensors(*shard_set.value());
}

Result<bool> has_hf_quantization_config(const std::string& model_dir) {
    if (has_srd_config_file(model_dir)) {
        return true;
    }
    auto config_result = read_config_json(model_dir);
    if (!config_result.ok()) return config_result.status();
    auto qc = resolve_quantization_config(config_result.value());
    if (!qc.ok()) return qc.status();
    return qc.value() != nullptr;
}

Result<HfQuantMethod> detect_hf_quant_method(const std::string& model_dir) {
    if (has_srd_config_file(model_dir)) {
        auto cfg = read_srd_config_json(model_dir);
        if (!cfg.ok()) return cfg.status();
        Status st = validate_srd_config_root(cfg.value());
        if (!st.ok()) return st;
        return HfQuantMethod::Srd;
    }
    auto config_result = read_config_json(model_dir);
    if (!config_result.ok()) return config_result.status();
    auto qc_result = resolve_quantization_config(config_result.value());
    if (!qc_result.ok()) return qc_result.status();
    const nlohmann::json* qc = qc_result.value();
    if (qc == nullptr) {
        return Status::unsupported("no HF quantization_config", __FILE__, __LINE__);
    }
    auto method_it = qc->find("quant_method");
    if (method_it == qc->end() || !method_it->is_string()) {
        return Status::unsupported("HF quantization_config missing quant_method", __FILE__, __LINE__);
    }
    const std::string method = method_it->get<std::string>();

    if (method == "fp8") {
        auto fmt = qc->find("fmt");
        if (fmt != qc->end() &&
            (!fmt->is_string() || fmt->get<std::string>() != "e4m3")) {
            return Status::unsupported("HF fp8 quantization requires fmt e4m3", __FILE__, __LINE__);
        }
        auto block = qc->find("weight_block_size");
        if (block == qc->end() || !block_size_is(*block, 128, 128)) {
            return Status::unsupported("HF fp8 quantization requires weight_block_size [128,128]", __FILE__, __LINE__);
        }
        return HfQuantMethod::Fp8;
    }

    if (method == "quark") {
        Status scheme = validate_quark_mxfp4_scheme(*qc);
        if (!scheme.ok()) return scheme;
        return HfQuantMethod::QuarkMxfp4;
    }

    if (method == "exl3") {
        return HfQuantMethod::Exl3;
    }

    return Status::unsupported("unsupported HF quant_method", __FILE__, __LINE__);
}

Result<HfQuantizedSource> synthesize_hf_quantized_source(
    const std::string& model_dir,
    const std::vector<std::string>& logical_names,
    bool with_crc, bool allow_unquantized)
{
    auto method_result = detect_hf_quant_method(model_dir);
    HfQuantMethod method = HfQuantMethod::None;
    bool need_int8_w32_probe = false;
    if (method_result.ok()) {
        method = method_result.value();
    } else {
        auto declared = has_hf_quantization_config(model_dir);
        if (!declared.ok() || declared.value()) return method_result.status();
        if (!allow_unquantized) need_int8_w32_probe = true;
    }

    nlohmann::json srd_cfg;
    std::unique_ptr<HfShardSet> shard_set;
    if (method == HfQuantMethod::Srd) {
        auto cfg_res = read_srd_config_json(model_dir);
        if (!cfg_res.ok()) return cfg_res.status();
        srd_cfg = cfg_res.release();
        Status st = validate_srd_config_root(srd_cfg);
        if (!st.ok()) return st;
        auto shard_set_result = open_srd_shard_set(model_dir, srd_cfg);
        if (!shard_set_result.ok()) return shard_set_result.status();
        shard_set = shard_set_result.release();
    } else {
        auto shard_set_result = open_shard_set(model_dir);
        if (!shard_set_result.ok()) return shard_set_result.status();
        shard_set = shard_set_result.release();
    }

    if (need_int8_w32_probe && !has_int8_w32_tensors(*shard_set)) {
        return method_result.status();
    }

    HfQuantizedSource source;
    source.model_dir = model_dir;
    source.manifest.architecture = "qwen35_dense";
    source.manifest.source_dtype = "BF16";

    const auto find_shard = [&](const std::string& tensor) -> const std::string* {
        auto it = shard_set->shard_for_tensor.find(tensor);
        return it == shard_set->shard_for_tensor.end() ? nullptr : &it->second;
    };

    std::set<std::string> counted_physical;
    std::set<std::string> processed;
    for (const std::string& logical : logical_names) {
        if (!processed.insert(logical).second) continue;

        std::string canonical = logical;
        if (find_shard(canonical) == nullptr &&
            find_shard("model.language_model.lm_head.trellis") == nullptr &&
            find_shard("model.language_model.lm_head.int8_w32") == nullptr &&
            find_shard("model.language_model.lm_head.int8_w32_scales") == nullptr &&
            canonical == "model.language_model.lm_head.weight" &&
            (find_shard("lm_head.weight") != nullptr ||
             find_shard("lm_head.trellis") != nullptr ||
             find_shard("lm_head.int8_w32") != nullptr ||
             find_shard("lm_head.int8_w32_scales") != nullptr)) {
            canonical = "lm_head.weight";
            source.manifest.aliases[logical] = canonical;
        }

        const std::string prefix = strip_weight_suffix(canonical);
        const std::string* trellis_shard = find_shard(prefix + ".trellis");
        const std::string* int8_codes_shard = find_shard(prefix + ".int8_w32");
        const std::string* int8_scales_shard = find_shard(prefix + ".int8_w32_scales");

        if ((int8_codes_shard != nullptr) != (int8_scales_shard != nullptr)) {
            return Status::invalid_argument(
                ("incomplete int8_w32 tensor pair: " + canonical).c_str(), __FILE__, __LINE__);
        }

        QuantizedTensorMetadata meta;
        if (int8_codes_shard != nullptr && int8_scales_shard != nullptr) {
            if (find_shard(canonical) != nullptr || trellis_shard != nullptr ||
                find_shard(canonical + "_scale_inv") != nullptr ||
                find_shard(canonical + "_scale") != nullptr) {
                return Status::invalid_argument(
                    ("conflicting weight representations for: " + canonical).c_str(),
                    __FILE__, __LINE__);
            }
            Status adapter = synthesize_int8_w32_tensor(
                *shard_set, source, canonical, prefix, with_crc, meta);
            if (!adapter.ok()) return adapter;
        } else if (method == HfQuantMethod::Srd) {
            const auto& qlayers = srd_cfg.at("quantized_layers");
            auto qit = qlayers.find(prefix);
            if (qit != qlayers.end()) {
                Status adapter = synthesize_srd_tensor(
                    *shard_set, source, *qit, canonical, prefix, with_crc, meta);
                if (!adapter.ok()) return adapter;
            } else {
                const std::string* direct_shard = find_shard(canonical);
                if (direct_shard == nullptr) continue;
                auto reader_result = shard_set->reader_for_shard(*direct_shard);
                if (!reader_result.ok()) return reader_result.status();
                Status adapter = synthesize_bf16_tensor(
                    reader_result.value(), source, canonical, *direct_shard, meta, with_crc);
                if (!adapter.ok()) return adapter;
            }
        } else if (method == HfQuantMethod::Exl3) {
            if (trellis_shard != nullptr) {
                Status adapter = synthesize_exl3_tensor(
                    *shard_set, source, canonical, prefix, with_crc, meta);
                if (!adapter.ok()) return adapter;
            } else {
                const std::string* direct_shard = find_shard(canonical);
                if (direct_shard == nullptr) continue;
                auto reader_result = shard_set->reader_for_shard(*direct_shard);
                if (!reader_result.ok()) return reader_result.status();
                Status adapter = synthesize_bf16_tensor(
                    reader_result.value(), source, canonical, *direct_shard, meta, with_crc);
                if (!adapter.ok()) return adapter;
            }
        } else {
            const std::string* codes_shard = find_shard(canonical);
            const std::string scale_inv_name = canonical + "_scale_inv";
            const std::string scale_name = canonical + "_scale";
            const std::string* scale_inv_shard = find_shard(scale_inv_name);
            const std::string* scale_shard = find_shard(scale_name);

            if (codes_shard == nullptr && scale_inv_shard == nullptr &&
                scale_shard == nullptr) {
                continue;
            }
            if (codes_shard == nullptr) {
                return Status::invalid_argument(
                    ("hf quantized tensor missing weight payload: " + canonical).c_str(),
                    __FILE__, __LINE__);
            }

            auto reader_result = shard_set->reader_for_shard(*codes_shard);
            if (!reader_result.ok()) return reader_result.status();
            const shelf::io::SafetensorsReader* reader = reader_result.value();

            if (scale_inv_shard != nullptr && scale_shard != nullptr) {
                return Status::invalid_argument(
                    ("hf tensor carries both weight_scale_inv and weight_scale: " + canonical)
                        .c_str(),
                    __FILE__, __LINE__);
            }

            if (scale_inv_shard != nullptr) {
                if (method != HfQuantMethod::Fp8) {
                    return Status::unsupported(
                        ("hf tensor carries weight_scale_inv in a non-fp8 model: " + canonical)
                            .c_str(),
                        __FILE__, __LINE__);
                }
                Status adapter = synthesize_fp8_tensor(
                    reader, *shard_set, source, canonical, scale_inv_name, *codes_shard, *scale_inv_shard,
                    meta, with_crc);
                if (!adapter.ok()) return adapter;
            } else if (scale_shard != nullptr) {
                if (method != HfQuantMethod::QuarkMxfp4) {
                    return Status::unsupported(
                        ("hf tensor carries weight_scale in a non-mxfp4 model: " + canonical)
                            .c_str(),
                        __FILE__, __LINE__);
                }
                auto codes_spec_result = reader->tensor_spec(canonical);
                if (!codes_spec_result.ok()) return codes_spec_result.status();
                Status adapter = Status::make_ok();
                if (codes_spec_result.value().dtype == shelf::io::SType::U8) {
                    adapter = synthesize_mxfp4_tensor(
                        reader, *shard_set, source, canonical, scale_name, *codes_shard, *scale_shard,
                        meta, with_crc);
                } else if (codes_spec_result.value().dtype == shelf::io::SType::F8_E4M3) {
                    adapter = synthesize_fp8_perchannel_tensor(
                        reader, *shard_set, source, canonical, scale_name, *codes_shard, *scale_shard,
                        meta, with_crc);
                } else {
                    return Status::unsupported(
                        ("hf quark weight dtype is not U8 or F8_E4M3: " + canonical).c_str(),
                        __FILE__, __LINE__);
                }
                if (!adapter.ok()) return adapter;
            } else {
                Status adapter = synthesize_bf16_tensor(
                    reader, source, canonical, *codes_shard, meta, with_crc);
                if (!adapter.ok()) return adapter;
            }
        }

        if (meta.logical_shape.size() < 2 && meta.encoding != QuantizedEncoding::Bf16) {
            return Status::unsupported(
                ("hf quantized tensor must be a matrix: " + canonical).c_str(),
                __FILE__, __LINE__);
        }

        uint64_t tensor_bytes = 0;
        const QuantizedTensorRef* refs[11] = {
            meta.codes ? &*meta.codes : nullptr,
            meta.metadata1 ? &*meta.metadata1 : nullptr,
            meta.metadata2 ? &*meta.metadata2 : nullptr,
            meta.metadata3 ? &*meta.metadata3 : nullptr,
            meta.metadata4 ? &*meta.metadata4 : nullptr,
            meta.suh ? &*meta.suh : nullptr,
            meta.svh ? &*meta.svh : nullptr,
            meta.srd_act_mu ? &*meta.srd_act_mu : nullptr,
            meta.srd_mean_bias ? &*meta.srd_mean_bias : nullptr,
            meta.marker ? &*meta.marker : nullptr,
            meta.data ? &*meta.data : nullptr};
        for (const QuantizedTensorRef* ref : refs) {
            if (ref == nullptr) continue;
            if (!counted_physical.insert(ref->tensor).second) continue;
            auto ref_spec = shard_set->reader_for_shard(source.shard_for_physical.at(ref->tensor));
            if (!ref_spec.ok()) return ref_spec.status();
            auto spec_result = ref_spec.value()->tensor_spec(ref->tensor);
            if (!spec_result.ok()) return spec_result.status();
            tensor_bytes += spec_result.value().data_end - spec_result.value().data_begin;
        }
        source.manifest.payload_bytes += tensor_bytes;
        source.manifest.logical_parameter_count += quant_element_count(meta.logical_shape);
        source.manifest.tensors[canonical] = std::move(meta);
    }

    if (source.manifest.tensors.empty()) {
        return Status::invalid_argument(
            "no requested HF tensors were found in the model dir", __FILE__, __LINE__);
    }

    source.shard_readers = std::move(shard_set->readers);
    Status contract = validate_quantized_manifest_contract(source.manifest);
    if (!contract.ok()) return contract;
    return source;
}

}
