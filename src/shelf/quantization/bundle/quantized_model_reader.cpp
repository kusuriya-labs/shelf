#include <shelf/quantization/bundle/quantized_model_reader.h>
#include <shelf/quantization/bundle/bundle_util.h>
#include <shelf/quantization/manifest/crc32.h>
#include <shelf/quantization/bundle/hf_manifest.h>
#include <shelf/quantization/manifest/quantized_manifest.h>
#include <shelf/quantization/manifest/runtime_resolution.h>
#include <shelf/quantization/quant_format.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/srd/srd.h>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <filesystem>
#include <nlohmann/json.hpp>

namespace shelf::quantization::bundle {

namespace fs = std::filesystem;

using shelf::quantization::manifest::QuantizedEncoding;
using shelf::quantization::manifest::QuantizedManifest;
using shelf::quantization::manifest::QuantizedTensorMetadata;
using shelf::quantization::manifest::QuantizedTensorRef;
using shelf::quantization::manifest::crc32_iso_hdlc;
using shelf::quantization::manifest::kQuantizedMetadataFile;
using shelf::quantization::manifest::kQuantizedSafetensorsFormat;
using shelf::quantization::manifest::kQuantizedSafetensorsFormatVersion;
using shelf::quantization::manifest::kQuantizedSafetensorsMinFormatVersion;
using shelf::quantization::manifest::parse_quantized_manifest;
using shelf::quantization::manifest::quant_format_id;
using shelf::quantization::manifest::validate_quantized_manifest_contract;

namespace {

Result<fs::path> weakly_canonical_path(const fs::path& path) {
    std::error_code error;
    fs::path canonical = fs::weakly_canonical(path, error);
    if (error) {
        return Status::invalid_argument(
            ("cannot resolve quantized path: " + path.string() + ": " + error.message()).c_str(),
            __FILE__, __LINE__);
    }
    return canonical;
}

bool is_path_prefix(const fs::path& prefix, const fs::path& path) {
    auto prefix_it = prefix.begin();
    auto path_it = path.begin();
    for (; prefix_it != prefix.end() && path_it != path.end(); ++prefix_it, ++path_it) {
        if (*prefix_it != *path_it) return false;
    }
    return prefix_it == prefix.end();
}

Result<uint32_t> parse_crc32(const std::string& text) {
    if (text.size() != 10 || text[0] != '0' || text[1] != 'x') {
        return Status::invalid_argument("quantized tensor CRC32 has invalid format", __FILE__, __LINE__);
    }
    uint32_t value = 0;
    for (std::size_t index = 2; index < text.size(); ++index) {
        const char digit = text[index];
        uint32_t nibble = 0;
        if (digit >= '0' && digit <= '9') nibble = static_cast<uint32_t>(digit - '0');
        else if (digit >= 'a' && digit <= 'f') nibble = static_cast<uint32_t>(digit - 'a' + 10);
        else if (digit >= 'A' && digit <= 'F') nibble = static_cast<uint32_t>(digit - 'A' + 10);
        else return Status::invalid_argument("quantized tensor CRC32 has invalid format", __FILE__, __LINE__);
        value = (value << 4) | nibble;
    }
    return value;
}

Status checked_product(uint64_t left, uint64_t right, uint64_t& result) {
    if (right != 0 && left > std::numeric_limits<uint64_t>::max() / right) {
        return Status::overflow("quantized tensor byte count overflow", __FILE__, __LINE__);
    }
    result = left * right;
    return Status::make_ok();
}

}

struct QuantizedModelReader::Impl {
    std::string output_dir;
    fs::path bundle_root;
    QuantizedManifest manifest;

    std::map<std::string, std::string> shard_for_tensor;
    std::set<std::string> shard_files;
    std::map<std::string, std::vector<float>> fp32_scale_staging;
    std::map<std::string, std::vector<uint16_t>> bf16_staging;

    mutable std::mutex shard_mutex;
    mutable std::map<std::string, std::unique_ptr<shelf::io::SafetensorsReader>> shard_readers;

    Result<fs::path> resolve_shard_path(const std::string& shard) const {
        Status path_status = validate_shard_path(shard);
        if (!path_status.ok()) return path_status;
        auto resolved_result = weakly_canonical_path(fs::path(output_dir) / shard);
        if (!resolved_result.ok()) return resolved_result.status();
        if (!is_path_prefix(bundle_root, resolved_result.value())) {
            return Status::invalid_argument("quantized shard path escapes bundle root", __FILE__, __LINE__);
        }
        return resolved_result.release();
    }

    Status open_and_validate_shard(const std::string& shard) {
        auto resolved_result = resolve_shard_path(shard);
        if (!resolved_result.ok()) return resolved_result.status();
        const fs::path full = resolved_result.release();
        std::lock_guard<std::mutex> lk(shard_mutex);
        auto it = shard_readers.find(shard);
        if (it == shard_readers.end()) {
            auto r = shelf::io::SafetensorsReader::open(full.string());
            if (!r.ok()) {
                return r.status();
            }
            it = shard_readers.emplace(
                shard, std::make_unique<shelf::io::SafetensorsReader>(r.release())).first;
        }

        const auto& md = it->second->metadata();
        auto fmt = md.find("shelf.format");
        if (fmt == md.end() || fmt->second != kQuantizedSafetensorsFormat) {
            return Status::invalid_argument(
                ("shard safetensors metadata shelf.format mismatch: " + shard).c_str(),
                __FILE__, __LINE__);
        }
        auto ver = md.find("shelf.format_version");
        const bool version_ok = ver != md.end() &&
            (ver->second == std::to_string(kQuantizedSafetensorsFormatVersion) ||
             ver->second == std::to_string(kQuantizedSafetensorsMinFormatVersion));
        if (!version_ok) {
            return Status::invalid_argument(
                ("shard safetensors metadata shelf.format_version mismatch: " + shard).c_str(),
                __FILE__, __LINE__);
        }
        auto meta = md.find("shelf.quantization_metadata");
        if (meta == md.end() || meta->second != kQuantizedMetadataFile) {
            return Status::invalid_argument(
                ("shard safetensors metadata shelf.quantization_metadata mismatch: " + shard).c_str(),
                __FILE__, __LINE__);
        }
        return Status::make_ok();
    }

    Result<const shelf::io::SafetensorsReader*> shard_reader(const std::string& physical) const {
        auto sit = shard_for_tensor.find(physical);
        if (sit == shard_for_tensor.end()) {
            return Status::invalid_argument("physical tensor not in weight_map", __FILE__, __LINE__);
        }
        const std::string shard = sit->second;
        auto resolved_result = resolve_shard_path(shard);
        if (!resolved_result.ok()) return resolved_result.status();
        const fs::path full = resolved_result.release();

        std::lock_guard<std::mutex> lk(shard_mutex);
        auto it = shard_readers.find(shard);
        if (it == shard_readers.end()) {
            auto r = shelf::io::SafetensorsReader::open(full.string());
            if (!r.ok()) {
                return r.status();
            }
            auto inserted = shard_readers.emplace(shard, std::make_unique<shelf::io::SafetensorsReader>(r.release()));
            it = inserted.first;
        }
        return it->second.get();
    }

    Status validate_physical_tensor(const QuantizedTensorRef& reference,
                                    const shelf::io::SafetensorsReader& reader,
                                    shelf::io::SType expected_dtype,
                                    const std::vector<std::size_t>& expected_shape,
                                    uint64_t expected_bytes,
                                    bool verify_crc) const {
        auto spec_result = reader.tensor_spec(reference.tensor);
        if (!spec_result.ok()) return spec_result.status();
        const shelf::io::StTensorSpec& spec = spec_result.value();
        const bool dtype_ok = spec.dtype == expected_dtype ||
            (expected_dtype == shelf::io::SType::U8 && spec.dtype == shelf::io::SType::F8_E4M3);
        if (!dtype_ok || spec.shape != expected_shape) {
            std::string detail = "quantized physical tensor dtype or shape mismatch: " +
                                 reference.tensor + " expected(" +
                                 std::to_string(static_cast<int>(expected_dtype)) + ",";
            for (std::size_t d : expected_shape) detail += std::to_string(d) + ",";
            detail += ") actual(" + std::to_string(static_cast<int>(spec.dtype)) + ",";
            for (std::size_t d : spec.shape) detail += std::to_string(d) + ",";
            detail += ")";
            return Status::invalid_argument(detail.c_str(), __FILE__, __LINE__);
        }
        if (spec.data_end - spec.data_begin != expected_bytes) {
            return Status::invalid_argument(
                ("quantized physical tensor byte count mismatch: " + reference.tensor).c_str(),
                __FILE__, __LINE__);
        }
        if (expected_bytes > std::numeric_limits<std::size_t>::max()) {
            return Status::overflow("quantized physical tensor byte count overflow", __FILE__, __LINE__);
        }
        std::size_t actual_bytes = 0;
        auto data_result = reader.tensor_data(reference.tensor, actual_bytes);
        if (!data_result.ok()) return data_result.status();
        if (actual_bytes != expected_bytes) {
            return Status::invalid_argument(
                ("quantized physical tensor byte count mismatch: " + reference.tensor).c_str(),
                __FILE__, __LINE__);
        }
        if (verify_crc) {
            auto expected_crc = parse_crc32(reference.crc32);
            if (!expected_crc.ok()) return expected_crc.status();
            if (crc32_iso_hdlc(data_result.value(), actual_bytes) != expected_crc.value()) {
                return Status::invalid_argument(
                    ("quantized physical tensor CRC32 mismatch: " + reference.tensor).c_str(),
                    __FILE__, __LINE__);
            }
        }
        return Status::make_ok();
    }

    Status validate_ref_bytes(const QuantizedTensorRef& reference,
                              shelf::io::SType dtype,
                              const std::vector<std::size_t>& shape,
                              uint64_t expected_bytes,
                              bool verify_crc) const {
        auto bf16_it = bf16_staging.find(reference.tensor);
        if (bf16_it != bf16_staging.end()) {
            if (dtype != shelf::io::SType::BF16) {
                return Status::invalid_argument(
                    ("staged bf16 stream is not BF16: " + reference.tensor).c_str(),
                    __FILE__, __LINE__);
            }
            const uint64_t staged_bytes = bf16_it->second.size() * sizeof(uint16_t);
            if (staged_bytes != expected_bytes) {
                return Status::invalid_argument(
                    ("staged bf16 byte count mismatch: " + reference.tensor).c_str(),
                    __FILE__, __LINE__);
            }
            if (verify_crc) {
                auto expected_crc = parse_crc32(reference.crc32);
                if (!expected_crc.ok()) return expected_crc.status();
                if (crc32_iso_hdlc(bf16_it->second.data(),
                                   static_cast<std::size_t>(staged_bytes)) !=
                    expected_crc.value()) {
                    return Status::invalid_argument(
                        ("staged bf16 CRC32 mismatch: " + reference.tensor).c_str(),
                        __FILE__, __LINE__);
                }
            }
            return Status::make_ok();
        }
        auto staged_it = fp32_scale_staging.find(reference.tensor);
        if (staged_it != fp32_scale_staging.end()) {
            if (dtype != shelf::io::SType::F32) {
                return Status::invalid_argument(
                    ("staged scale stream is not F32: " + reference.tensor).c_str(),
                    __FILE__, __LINE__);
            }
            const uint64_t staged_bytes = staged_it->second.size() * sizeof(float);
            if (staged_bytes != expected_bytes) {
                return Status::invalid_argument(
                    ("staged scale byte count mismatch: " + reference.tensor).c_str(),
                    __FILE__, __LINE__);
            }
            if (verify_crc) {
                auto expected_crc = parse_crc32(reference.crc32);
                if (!expected_crc.ok()) return expected_crc.status();
                if (crc32_iso_hdlc(staged_it->second.data(),
                                   static_cast<std::size_t>(staged_bytes)) !=
                    expected_crc.value()) {
                    return Status::invalid_argument(
                        ("staged scale CRC32 mismatch: " + reference.tensor).c_str(),
                        __FILE__, __LINE__);
                }
            }
            return Status::make_ok();
        }
        auto reader_result = shard_reader(reference.tensor);
        if (!reader_result.ok()) return reader_result.status();
        return validate_physical_tensor(reference, *reader_result.value(), dtype, shape, expected_bytes, verify_crc);
    }

    Status validate_physical_tensors(bool verify_crc) const {
        for (const auto& entry : manifest.tensors) {
            const QuantizedTensorMetadata& tensor = entry.second;
            if (tensor.logical_shape.empty()) {
                return Status::invalid_argument("quantized tensor shape is empty", __FILE__, __LINE__);
            }
            uint64_t rows = 1;
            for (std::size_t index = 0; index + 1 < tensor.logical_shape.size(); ++index) {
                if (tensor.logical_shape[index] <= 0) {
                    return Status::invalid_argument("quantized tensor shape is invalid", __FILE__, __LINE__);
                }
                Status product_status = checked_product(rows, static_cast<uint64_t>(tensor.logical_shape[index]), rows);
                if (!product_status.ok()) return product_status;
            }
            const int64_t logical_k = tensor.logical_shape.back();
            if (logical_k <= 0) return Status::invalid_argument("quantized tensor K is invalid", __FILE__, __LINE__);
            const uint64_t k = static_cast<uint64_t>(logical_k);

            auto validate_ref = [&](const QuantizedTensorRef& reference,
                                    shelf::io::SType dtype,
                                    uint64_t physical_k,
                                    uint64_t element_size) -> Status {
                std::vector<std::size_t> shape;
                shape.reserve(tensor.logical_shape.size());
                for (const int64_t dimension : tensor.logical_shape) {
                    if (dimension <= 0 || static_cast<uint64_t>(dimension) > std::numeric_limits<std::size_t>::max()) {
                        return Status::invalid_argument("quantized tensor shape is invalid", __FILE__, __LINE__);
                    }
                    shape.push_back(static_cast<std::size_t>(dimension));
                }
                if (physical_k > std::numeric_limits<std::size_t>::max()) {
                    return Status::overflow("quantized physical tensor shape overflow", __FILE__, __LINE__);
                }
                shape.back() = static_cast<std::size_t>(physical_k);
                uint64_t expected_bytes = 0;
                Status bytes_status = checked_product(rows, physical_k, expected_bytes);
                if (!bytes_status.ok()) return bytes_status;
                bytes_status = checked_product(expected_bytes, element_size, expected_bytes);
                if (!bytes_status.ok()) return bytes_status;
                return validate_ref_bytes(reference, dtype, shape, expected_bytes, verify_crc);
            };

            auto validate_ref_exact = [&](const QuantizedTensorRef& reference,
                                          shelf::io::SType dtype,
                                          const std::vector<std::size_t>& shape,
                                          uint64_t expected_bytes) -> Status {
                return validate_ref_bytes(reference, dtype, shape, expected_bytes, verify_crc);
            };

            if (tensor.encoding == QuantizedEncoding::Bf16) {
                Status ref_status = validate_ref(*tensor.data, shelf::io::SType::BF16, k, sizeof(uint16_t));
                if (!ref_status.ok()) return ref_status;
                continue;
            }

            if (tensor.encoding == QuantizedEncoding::Exl3) {
                if (tensor.logical_shape.size() < 2 || !tensor.codes || !tensor.suh ||
                    !tensor.svh || !tensor.marker) {
                    return Status::invalid_argument(
                        "exl3 quantized tensor payload is incomplete", __FILE__, __LINE__);
                }
                const uint64_t n =
                    static_cast<uint64_t>(tensor.logical_shape[tensor.logical_shape.size() - 2]);
                const uint32_t ka = tensor.exl3_ka;
                if (tensor.row_blocks.empty() && (ka < 1u || ka > 8u || (tensor.exl3_half && (ka < 2u || ka > 4u)))) {
                    return Status::invalid_argument("exl3 bit rate is invalid", __FILE__,
                                                    __LINE__);
                }
                const uint64_t words = 16u * ka + (tensor.exl3_half ? 8u : 0u);
                std::vector<std::size_t> trellis_shape = {
                    static_cast<std::size_t>(k / 16u),
                    static_cast<std::size_t>(n / 16u),
                    static_cast<std::size_t>(words)};
                uint64_t trellis_bytes = 0;
                Status bytes_status = checked_product(
                    (k / 16u) * (n / 16u) * words, uint64_t{2}, trellis_bytes);
                if (!bytes_status.ok()) return bytes_status;
                if (!tensor.row_blocks.empty()) {
                    trellis_bytes = tensor.row_blocks.back().word_offset * 4u;
                    trellis_shape = {trellis_bytes / 2u};
                }
                Status st = validate_ref_exact(*tensor.codes, shelf::io::SType::I16,
                                               trellis_shape, trellis_bytes);
                if (!st.ok()) return st;
                st = validate_ref_exact(*tensor.suh, shelf::io::SType::F16,
                                        {static_cast<std::size_t>(k)}, k * 2u);
                if (!st.ok()) return st;
                st = validate_ref_exact(*tensor.svh, shelf::io::SType::F16,
                                        {static_cast<std::size_t>(n)}, n * 2u);
                if (!st.ok()) return st;
                st = validate_ref_exact(*tensor.marker, shelf::io::SType::I32, {}, 4u);
                if (!st.ok()) return st;
                continue;
            }

            if (tensor.encoding == QuantizedEncoding::Srd) {
                if (tensor.logical_shape.size() != 2 || !tensor.marker) {
                    return Status::invalid_argument(
                        "srd quantized tensor payload is incomplete", __FILE__, __LINE__);
                }
                const uint64_t n = static_cast<uint64_t>(tensor.logical_shape[0]);
                const uint64_t dense_rows = tensor.srd_dense_rows;
                if (tensor.srd_trellis_version == 3u) {
                    if (!tensor.codes || !tensor.metadata1) {
                        return Status::invalid_argument(
                            "srdt_v3 tensor missing codes or scales", __FILE__, __LINE__);
                    }
                    const uint64_t expected_bytes = shelf::quantization::srd::srdt_v3_payload_bytes(
                        k, dense_rows, tensor.srd_mid_rows, tensor.srd_base_rows, tensor.srd_base_bits);
                    Status st = validate_ref_exact(
                        *tensor.codes, shelf::io::SType::U8,
                        {static_cast<std::size_t>(expected_bytes)}, expected_bytes);
                    if (!st.ok()) return st;
                    st = validate_ref_exact(
                        *tensor.metadata1, shelf::io::SType::F16,
                        {static_cast<std::size_t>(n)}, n * 2u);
                    if (!st.ok()) return st;
                } else {
                    const uint64_t n_srd = n - dense_rows;
                    const uint64_t k_blocks = k / shelf::quantization::srd::kSrdBlockWeights;
                    if (n_srd > 0u) {
                        if (!tensor.codes || !tensor.metadata1) {
                            return Status::invalid_argument(
                                "srd tensor missing codes or scales", __FILE__, __LINE__);
                        }
                        Status st = validate_ref_exact(
                            *tensor.codes, shelf::io::SType::I32,
                            {static_cast<std::size_t>(n_srd), static_cast<std::size_t>(k_blocks), 4u},
                            n_srd * k_blocks * 16u);
                        if (!st.ok()) return st;
                        st = validate_ref_exact(
                            *tensor.metadata1, shelf::io::SType::F16,
                            {static_cast<std::size_t>(n_srd)}, n_srd * 2u);
                        if (!st.ok()) return st;
                    }
                    if (dense_rows > 0u) {
                        if (!tensor.metadata2 || !tensor.metadata3) {
                            return Status::invalid_argument(
                                "srd tensor missing dense rows or dense scales", __FILE__, __LINE__);
                        }
                        Status st = validate_ref_exact(
                            *tensor.metadata2, shelf::io::SType::I8,
                            {static_cast<std::size_t>(dense_rows), static_cast<std::size_t>(k)},
                            dense_rows * k);
                        if (!st.ok()) return st;
                        st = validate_ref_exact(
                            *tensor.metadata3, shelf::io::SType::F16,
                            {static_cast<std::size_t>(dense_rows)}, dense_rows * 2u);
                        if (!st.ok()) return st;
                    }
                }
                if (tensor.metadata4) {
                    Status st = validate_ref_exact(
                        *tensor.metadata4, shelf::io::SType::I64,
                        {static_cast<std::size_t>(n)}, n * 8u);
                    if (!st.ok()) return st;
                }
                if (tensor.suh) {
                    Status st = validate_ref_exact(
                        *tensor.suh, shelf::io::SType::F16,
                        {static_cast<std::size_t>(k)}, k * 2u);
                    if (!st.ok()) return st;
                }
                if (tensor.svh) {
                    Status st = validate_ref_exact(
                        *tensor.svh, shelf::io::SType::F16,
                        {static_cast<std::size_t>(n)}, n * 2u);
                    if (!st.ok()) return st;
                }
                if (tensor.srd_act_mu) {
                    Status st = validate_ref_exact(
                        *tensor.srd_act_mu, shelf::io::SType::F32,
                        {static_cast<std::size_t>(k)}, k * 4u);
                    if (!st.ok()) return st;
                }
                if (tensor.srd_mean_bias) {
                    Status st = validate_ref_exact(
                        *tensor.srd_mean_bias, shelf::io::SType::F32,
                        {static_cast<std::size_t>(n)}, n * 4u);
                    if (!st.ok()) return st;
                }
                Status st = validate_ref_exact(
                    *tensor.marker, shelf::io::SType::I32,
                    {static_cast<std::size_t>(shelf::quantization::srd::kSrdCodebookSize)},
                    shelf::quantization::srd::kSrdCodebookSize * 4u);
                if (!st.ok()) return st;
                continue;
            }

            const shelf::quantization::QuantFormatDesc* desc =
                shelf::quantization::quant_format_desc(quant_format_id(tensor.encoding));
            if (desc == nullptr)
                return Status::invalid_argument("unknown quantized encoding", __FILE__, __LINE__);
            if (!tensor.codes)
                return Status::invalid_argument("quantized tensor is missing the codes stream", __FILE__, __LINE__);
            const uint64_t kp = tensor.k_padded;
            if (kp < k || (kp % desc->block_elements) != 0) {
                return Status::invalid_argument("quantized tensor k_padded invalid", __FILE__, __LINE__);
            }
            if (tensor.encoding == QuantizedEncoding::Int8W32 && kp != k) {
                return Status::invalid_argument("int8_w32 k_padded must equal k", __FILE__, __LINE__);
            }
            const shelf::io::SType code_dtype =
                (tensor.encoding == QuantizedEncoding::Int8W32)
                    ? shelf::io::SType::I8
                    : shelf::io::SType::U8;
            const Status code_status = validate_ref(*tensor.codes, code_dtype,
                shelf::quantization::quant_codes_bytes(1, kp, *desc), 1);
            if (!code_status.ok()) return code_status;

            const std::optional<QuantizedTensorRef>* meta_ref[4] = {
                &tensor.metadata1, &tensor.metadata2, &tensor.metadata3, &tensor.metadata4};
            for (uint32_t s = 0; s < 4; ++s) {
                const shelf::quantization::QuantMetaDesc& meta_desc = desc->meta[s];
                if (meta_desc.count_mode == shelf::quantization::MetaCountMode::None)
                    continue;
                if (!(*meta_ref[s]))
                    return Status::invalid_argument("quantized tensor is missing a required metadata stream", __FILE__, __LINE__);
                shelf::io::SType scale_dtype = shelf::io::SType::U8;
                if (meta_desc.storage == shelf::quantization::MetaStorage::F32) {
                    scale_dtype = shelf::io::SType::F32;
                } else if (meta_desc.storage == shelf::quantization::MetaStorage::F16) {
                    scale_dtype = shelf::io::SType::F16;
                }
                if (meta_desc.count_mode == shelf::quantization::MetaCountMode::MatrixBlock) {
                    std::vector<std::size_t> logical;
                    logical.reserve(tensor.logical_shape.size());
                    for (const int64_t dimension : tensor.logical_shape) {
                        logical.push_back(static_cast<std::size_t>(dimension));
                    }
                    if (logical.size() < 2) {
                        return Status::invalid_argument("block scale requires a matrix shape", __FILE__, __LINE__);
                    }
                    uint64_t batch = 1;
                    for (std::size_t i = 0; i + 2 < logical.size(); ++i) {
                        Status product_status = checked_product(batch, logical[i], batch);
                        if (!product_status.ok()) return product_status;
                    }
                    const uint64_t n = logical[logical.size() - 2];
                    const uint64_t bn = tensor.scale_block_n != 0
                        ? tensor.scale_block_n
                        : (meta_desc.block_n != 0 ? meta_desc.block_n : 1u);
                    const uint64_t bk = tensor.scale_block_k != 0
                        ? tensor.scale_block_k
                        : (meta_desc.block_k != 0 ? meta_desc.block_k : desc->block_elements);
                    const uint64_t scale_n = (n + bn - 1u) / bn;
                    const uint64_t scale_k = kp / bk;
                    std::vector<std::size_t> scale_shape(logical.begin(), logical.end() - 2);
                    scale_shape.push_back(static_cast<std::size_t>(scale_n));
                    scale_shape.push_back(static_cast<std::size_t>(scale_k));
                    const uint64_t scale_count = batch * scale_n * scale_k;
                    uint64_t scale_bytes = 0;
                    Status scale_status =
                        checked_product(scale_count, meta_desc.element_bytes, scale_bytes);
                    if (!scale_status.ok()) return scale_status;
                    const Status st = validate_ref_exact(**meta_ref[s], scale_dtype, scale_shape, scale_bytes);
                    if (!st.ok()) return st;
                } else if (meta_desc.count_mode == shelf::quantization::MetaCountMode::PerRow) {
                    uint64_t batch = 1;
                    std::vector<std::size_t> rows_shape;
                    if (tensor.logical_shape.size() < 2) {
                        return Status::invalid_argument(
                            "per-row scale requires a matrix shape", __FILE__, __LINE__);
                    }
                    for (std::size_t index = 0; index + 2 < tensor.logical_shape.size();
                         ++index) {
                        const int64_t dimension = tensor.logical_shape[index];
                        if (dimension <= 0) {
                            return Status::invalid_argument(
                                "per-row scale shape is invalid", __FILE__, __LINE__);
                        }
                        batch *= static_cast<uint64_t>(dimension);
                        rows_shape.push_back(static_cast<std::size_t>(dimension));
                    }
                    const int64_t n_dim =
                        tensor.logical_shape[tensor.logical_shape.size() - 2];
                    if (n_dim <= 0) {
                        return Status::invalid_argument(
                            "per-row scale row count is invalid", __FILE__, __LINE__);
                    }
                    rows_shape.push_back(static_cast<std::size_t>(n_dim));
                    const uint64_t scale_count = batch * static_cast<uint64_t>(n_dim);
                    uint64_t scale_bytes = 0;
                    Status scale_status = checked_product(scale_count, meta_desc.element_bytes,
                                                          scale_bytes);
                    if (!scale_status.ok()) return scale_status;
                    const Status st = validate_ref_exact(**meta_ref[s], scale_dtype, rows_shape,
                                                         scale_bytes);
                    if (!st.ok()) return st;
                } else {
                    const Status st = validate_ref(**meta_ref[s], scale_dtype,
                        shelf::quantization::quant_metadata_count(1, 1, kp, *desc, s),
                        meta_desc.element_bytes);
                    if (!st.ok()) return st;
                }
            }
        }
        return Status::make_ok();
    }
};

Result<QuantizedModelReader> QuantizedModelReader::open(
    const std::string& output_dir, bool verify_payload_crc) {
    const fs::path dir(output_dir);
    const fs::path manifest_path = dir / kQuantizedMetadataFile;
    if (!fs::exists(manifest_path)) {
        return Status::invalid_argument("shelf_quantization.json not found", __FILE__, __LINE__);
    }

    std::string manifest_text;
    auto mres = read_file_text(manifest_path.string(), manifest_text);
    if (!mres.ok()) return mres;
    auto manifest_result = parse_quantized_manifest(manifest_text);
    if (!manifest_result.ok()) return manifest_result.status();
    QuantizedManifest manifest = std::move(manifest_result.value());
    Status contract_status = validate_quantized_manifest_contract(manifest);
    if (!contract_status.ok()) return contract_status;

    auto pimpl = std::make_unique<Impl>();
    pimpl->output_dir = output_dir;
    auto root_result = weakly_canonical_path(dir);
    if (!root_result.ok()) return root_result.status();
    pimpl->bundle_root = root_result.release();
    pimpl->manifest = std::move(manifest);

    const fs::path index_path = dir / "model.safetensors.index.json";
    if (fs::exists(index_path)) {
        std::string index_text;
        auto ires = read_file_text(index_path.string(), index_text);
        if (!ires.ok()) return ires;
        nlohmann::json idx;
        try {
            idx = nlohmann::json::parse(index_text);
        } catch (const nlohmann::json::exception& e) {
            return Status::invalid_argument(
                ("bad safetensors index: " + std::string(e.what())).c_str(), __FILE__, __LINE__);
        }
        if (!idx.contains("weight_map") || !idx["weight_map"].is_object()) {
            return Status::invalid_argument("safetensors index missing weight_map", __FILE__, __LINE__);
        }
        for (auto it = idx["weight_map"].begin(); it != idx["weight_map"].end(); ++it) {
            if (!it.value().is_string()) {
                return Status::invalid_argument("safetensors index shard path is not a string", __FILE__, __LINE__);
            }
            const std::string shard = it.value().get<std::string>();
            Status path_status = validate_shard_path(shard);
            if (!path_status.ok()) return path_status;
            pimpl->shard_for_tensor[it.key()] = shard;
            pimpl->shard_files.insert(shard);
        }
    } else {
        const fs::path single = dir / "model.safetensors";
        if (fs::exists(single)) {
            const std::string shard = "model.safetensors";
            pimpl->shard_files.insert(shard);
        } else {
            return Status::invalid_argument("no model.safetensors or index found", __FILE__, __LINE__);
        }
    }

    for (const std::string& shard : pimpl->shard_files) {
        Status path_status = validate_shard_path(shard);
        if (!path_status.ok()) return path_status;
    }

    for (const std::string& shard : pimpl->shard_files) {
        Status st = pimpl->open_and_validate_shard(shard);
        if (!st.ok()) {
            return st;
        }
    }

    for (const auto& kv : pimpl->manifest.tensors) {
        const QuantizedTensorMetadata& t = kv.second;
        std::vector<std::string> physical;
        if (t.codes) physical.push_back(t.codes->tensor);
        if (t.metadata1) physical.push_back(t.metadata1->tensor);
        if (t.metadata2) physical.push_back(t.metadata2->tensor);
        if (t.metadata3) physical.push_back(t.metadata3->tensor);
        if (t.metadata4) physical.push_back(t.metadata4->tensor);
        if (t.suh) physical.push_back(t.suh->tensor);
        if (t.svh) physical.push_back(t.svh->tensor);
        if (t.srd_act_mu) physical.push_back(t.srd_act_mu->tensor);
        if (t.srd_mean_bias) physical.push_back(t.srd_mean_bias->tensor);
        if (t.marker) physical.push_back(t.marker->tensor);
        if (t.data) physical.push_back(t.data->tensor);
        for (const auto& p : physical) {
            if (!pimpl->shard_for_tensor.count(p)) {
                if (pimpl->shard_files.count("model.safetensors")) {
                    pimpl->shard_for_tensor[p] = "model.safetensors";
                } else {
                    return Status::invalid_argument(
                        ("physical tensor missing from index: " + p).c_str(), __FILE__, __LINE__);
                }
            }
        }
    }

    Status physical_status = pimpl->validate_physical_tensors(verify_payload_crc);
    if (!physical_status.ok()) return physical_status;

    QuantizedModelReader reader;
    reader.pimpl_ = pimpl.release();
    return reader;
}

Result<QuantizedModelReader> QuantizedModelReader::open_hf_source(
    HfQuantizedSource&& source, bool verify_payload_crc) {
    Status contract_status = validate_quantized_manifest_contract(source.manifest);
    if (!contract_status.ok()) return contract_status;

    auto root_result = weakly_canonical_path(fs::path(source.model_dir));
    if (!root_result.ok()) return root_result.status();

    auto pimpl = std::make_unique<Impl>();
    pimpl->output_dir = source.model_dir;
    pimpl->bundle_root = root_result.release();
    pimpl->manifest = std::move(source.manifest);
    pimpl->shard_for_tensor = std::move(source.shard_for_physical);
    pimpl->shard_readers = std::move(source.shard_readers);
    pimpl->fp32_scale_staging = std::move(source.fp32_scale_staging);
    pimpl->bf16_staging = std::move(source.bf16_staging);

    for (const auto& kv : pimpl->shard_for_tensor) {
        pimpl->shard_files.insert(kv.second);
    }
    for (const std::string& shard : pimpl->shard_files) {
        Status path_status = validate_shard_path(shard);
        if (!path_status.ok()) return path_status;
    }

    Status physical_status = pimpl->validate_physical_tensors(verify_payload_crc);
    if (!physical_status.ok()) return physical_status;

    QuantizedModelReader reader;
    reader.pimpl_ = pimpl.release();
    return reader;
}

QuantizedModelReader::~QuantizedModelReader() noexcept {
    delete pimpl_;
}

QuantizedModelReader::QuantizedModelReader(QuantizedModelReader&& other) noexcept : pimpl_(other.pimpl_) {
    other.pimpl_ = nullptr;
}

QuantizedModelReader& QuantizedModelReader::operator=(QuantizedModelReader&& other) noexcept {
    if (this != &other) {
        delete pimpl_;
        pimpl_ = other.pimpl_;
        other.pimpl_ = nullptr;
    }
    return *this;
}

const QuantizedManifest& QuantizedModelReader::manifest() const {
    return pimpl_->manifest;
}

Result<std::string> QuantizedModelReader::resolve_alias(const std::string& name) const {
    std::string cur = name;
    std::set<std::string> seen;
    while (true) {
        auto it = pimpl_->manifest.aliases.find(cur);
        if (it == pimpl_->manifest.aliases.end()) break;
        if (!seen.insert(cur).second) {
            return Status::invalid_argument("alias cycle detected", __FILE__, __LINE__);
        }
        cur = it->second;
    }
    return cur;
}

bool QuantizedModelReader::has_tensor(const std::string& logical_name) const {
    auto alias_res = resolve_alias(logical_name);
    if (!alias_res.ok()) return false;
    return pimpl_->manifest.tensors.find(alias_res.value()) != pimpl_->manifest.tensors.end();
}

Result<std::vector<std::string>> QuantizedModelReader::list_logical_tensors() const {
    std::vector<std::string> out;
    out.reserve(pimpl_->manifest.tensors.size());
    for (const auto& kv : pimpl_->manifest.tensors) {
        out.push_back(kv.first);
    }
    return out;
}

Result<QuantizedTensorView> QuantizedModelReader::resolve(const std::string& logical_name) const {
    std::string canonical = logical_name;
    auto alias_res = resolve_alias(logical_name);
    if (!alias_res.ok()) return alias_res.status();
    canonical = alias_res.value();

    auto it = pimpl_->manifest.tensors.find(canonical);
    if (it == pimpl_->manifest.tensors.end()) {
        return Status::invalid_argument("logical tensor not found", __FILE__, __LINE__);
    }
    const QuantizedTensorMetadata& t = it->second;

    QuantizedTensorView view;
    view.name = canonical;
    view.encoding = t.encoding;
    view.logical_shape = t.logical_shape;
    view.k_padded = static_cast<int64_t>(t.k_padded);
    view.scale_block_n = t.scale_block_n;
    view.scale_block_k = t.scale_block_k;
    view.exl3_ka = t.exl3_ka;
    view.exl3_half = t.exl3_half;
    view.srd_dense_rows = t.srd_dense_rows;
    view.srd_had_k = t.srd_had_k;
    view.srd_had_n = t.srd_had_n;
    view.srd_dmode = t.srd_dmode;
    view.srd_trellis_version = t.srd_trellis_version;
    view.srd_base_bits = t.srd_base_bits;
    view.srd_mid_rows = t.srd_mid_rows;
    view.srd_base_rows = t.srd_base_rows;
    view.srd_two_pass_h128 = t.srd_two_pass_h128;
    view.row_blocks = t.row_blocks;

    auto fetch = [&](const std::string& physical, std::size_t& out_bytes)
        -> Result<const void*> {
        auto bf16_it = pimpl_->bf16_staging.find(physical);
        if (bf16_it != pimpl_->bf16_staging.end()) {
            out_bytes = bf16_it->second.size() * sizeof(uint16_t);
            return bf16_it->second.data();
        }
        auto staged_it = pimpl_->fp32_scale_staging.find(physical);
        if (staged_it != pimpl_->fp32_scale_staging.end()) {
            out_bytes = staged_it->second.size() * sizeof(float);
            return staged_it->second.data();
        }
        auto rres = pimpl_->shard_reader(physical);
        if (!rres.ok()) return rres.status();
        const shelf::io::SafetensorsReader* reader = rres.value();
        auto sres = reader->tensor_data(physical, out_bytes);
        if (!sres.ok()) return sres.status();
        return sres.value();
    };

    if (t.codes) {
        std::size_t nb = 0;
        auto r = fetch(t.codes->tensor, nb);
        if (!r.ok()) return r.status();
        view.codes = ByteSpan{r.value(), nb};
    }
    if (t.metadata1) {
        std::size_t nb = 0;
        auto r = fetch(t.metadata1->tensor, nb);
        if (!r.ok()) return r.status();
        view.metadata1 = ByteSpan{r.value(), nb};
    }
    if (t.metadata2) {
        std::size_t nb = 0;
        auto r = fetch(t.metadata2->tensor, nb);
        if (!r.ok()) return r.status();
        view.metadata2 = ByteSpan{r.value(), nb};
    }
    if (t.metadata3) {
        std::size_t nb = 0;
        auto r = fetch(t.metadata3->tensor, nb);
        if (!r.ok()) return r.status();
        view.metadata3 = ByteSpan{r.value(), nb};
    }
    if (t.metadata4) {
        std::size_t nb = 0;
        auto r = fetch(t.metadata4->tensor, nb);
        if (!r.ok()) return r.status();
        view.metadata4 = ByteSpan{r.value(), nb};
    }
    if (t.suh) {
        std::size_t nb = 0;
        auto r = fetch(t.suh->tensor, nb);
        if (!r.ok()) return r.status();
        view.suh = ByteSpan{r.value(), nb};
    }
    if (t.svh) {
        std::size_t nb = 0;
        auto r = fetch(t.svh->tensor, nb);
        if (!r.ok()) return r.status();
        view.svh = ByteSpan{r.value(), nb};
    }
    if (t.srd_act_mu) {
        std::size_t nb = 0;
        auto r = fetch(t.srd_act_mu->tensor, nb);
        if (!r.ok()) return r.status();
        view.srd_act_mu = ByteSpan{r.value(), nb};
    }
    if (t.srd_mean_bias) {
        std::size_t nb = 0;
        auto r = fetch(t.srd_mean_bias->tensor, nb);
        if (!r.ok()) return r.status();
        view.srd_mean_bias = ByteSpan{r.value(), nb};
    }
    if (t.marker) {
        std::size_t nb = 0;
        auto r = fetch(t.marker->tensor, nb);
        if (!r.ok()) return r.status();
        if (t.encoding == QuantizedEncoding::Exl3) {
            uint32_t multiplier = 0;
            if (nb != sizeof(multiplier)) {
                return Status::unsupported("exl3 marker must be an I32 scalar", __FILE__, __LINE__);
            }
            std::memcpy(&multiplier, r.value(), sizeof(multiplier));
            if (multiplier != shelf::quantization::exl3::kExl3Mul24Multiplier) {
                return Status::unsupported("exl3 codebook is not mul24", __FILE__, __LINE__);
            }
        }
        view.marker = ByteSpan{r.value(), nb};
    }
    if (t.data) {
        std::size_t nb = 0;
        auto r = fetch(t.data->tensor, nb);
        if (!r.ok()) return r.status();
        view.data = ByteSpan{r.value(), nb};
    }
    return view;
}

uint64_t QuantizedModelReader::payload_bytes() const {
    return pimpl_->manifest.payload_bytes;
}

}
