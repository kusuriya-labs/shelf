#include <shelf/models/mistral5/checkpoint.h>

#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/mxfp8/mxfp8.h>

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace shelf::mistral5 {
namespace {

using Json = nlohmann::json;

bool is_safe_relative_path(const std::filesystem::path& p) {
    if (p.is_absolute()) return false;
    for (const auto& part : p) {
        if (part == "..") return false;
    }
    return true;
}

bool has_vision_weights(const CheckpointIndex& index, std::uint32_t layers) {
    if (!layers) return false;
    for (const auto* key : {"vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight",
                            "pre_mm_projector_norm.weight", "patch_merger.merging_layer.weight",
                            "vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight"}) {
        if (!index.has_tensor(key)) return false;
    }
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        const auto prefix = "vision_encoder.transformer.layers." + std::to_string(layer) + ".";
        for (const auto* key : {"attention_norm", "ffn_norm", "attention.wq", "attention.wk",
                                "attention.wv", "attention.wo", "feed_forward.w1",
                                "feed_forward.w2", "feed_forward.w3"}) {
            if (!index.has_tensor(prefix + key + ".weight")) return false;
        }
    }
    return true;
}

bool is_skipped_stage1_tensor(const std::string& name) {
    return name.rfind("vision_encoder.", 0) == 0 ||
           name.rfind("vision_language_adapter.", 0) == 0 ||
           name.rfind("patch_merger.", 0) == 0 ||
           name.rfind("mtp_layers.", 0) == 0 ||
           name.rfind("mtp_", 0) == 0 ||
           name == "pre_mm_projector_norm.weight";
}

std::uint16_t f32_to_bf16_rne(float x) noexcept {
    std::uint32_t bits = 0u;
    std::memcpy(&bits, &x, sizeof(float));
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16u) | 0x0040u);
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    return static_cast<std::uint16_t>((bits + 0x7fffu + lsb) >> 16u);
}

Result<HostVector> load_vector_slice(
    const CheckpointIndex& index,
    const std::string& name,
    std::uint32_t expected_total,
    std::uint32_t offset,
    std::uint32_t length,
    bool force_f32,
    std::unordered_set<std::string>& consumed) {
    auto spec_res = index.tensor_spec(name);
    if (!spec_res.ok()) return spec_res.status();
    const auto& spec = spec_res.value();
    if (spec.shape.size() != 1u || spec.shape[0] != expected_total) {
        return Status::invalid_argument(
            ("mistral5: unexpected vector shape for " + name).c_str(), __FILE__, __LINE__);
    }
    if (offset > expected_total || length > expected_total - offset) {
        return Status::invalid_argument(
            ("mistral5: vector slice out of range for " + name).c_str(), __FILE__, __LINE__);
    }
    if (spec.dtype != io::SType::BF16 && spec.dtype != io::SType::F16 &&
        !(force_f32 && spec.dtype == io::SType::F32)) {
        return Status::unsupported(
            ("mistral5: unsupported vector dtype for " + name).c_str(), __FILE__, __LINE__);
    }
    std::size_t raw_bytes = 0u;
    auto data_res = index.tensor_data(name, raw_bytes);
    if (!data_res.ok()) return data_res.status();
    const std::uint8_t* src = static_cast<const std::uint8_t*>(data_res.value());
    consumed.insert(name);

    HostVector out{};
    out.length = length;
    if (force_f32) {
        out.dtype = io::SType::F32;
        out.bytes.resize(static_cast<std::size_t>(length) * sizeof(float));
        float* dst = reinterpret_cast<float*>(out.bytes.data());
        if (spec.dtype == io::SType::F32) {
            std::memcpy(dst, src + static_cast<std::size_t>(offset) * sizeof(float), out.bytes.size());
        } else if (spec.dtype == io::SType::BF16) {
            for (std::uint32_t i = 0u; i < length; ++i) {
                std::uint16_t bf_bits = 0u;
                std::memcpy(
                    &bf_bits,
                    src + static_cast<std::size_t>(offset + i) * sizeof(std::uint16_t),
                    sizeof(std::uint16_t));
                const std::uint32_t bits = static_cast<std::uint32_t>(bf_bits) << 16u;
                std::memcpy(&dst[i], &bits, sizeof(float));
            }
        } else {
            for (std::uint32_t i = 0u; i < length; ++i) {
                std::uint16_t f16_bits = 0u;
                std::memcpy(
                    &f16_bits,
                    src + static_cast<std::size_t>(offset + i) * sizeof(std::uint16_t),
                    sizeof(std::uint16_t));
                dst[i] = quantization::exl3::f32_from_f16_bits(f16_bits);
            }
        }
    } else if (spec.dtype == io::SType::F16) {
        out.dtype = io::SType::BF16;
        out.bytes.resize(static_cast<std::size_t>(length) * sizeof(std::uint16_t));
        auto* dst = reinterpret_cast<std::uint16_t*>(out.bytes.data());
        for (std::uint32_t i = 0u; i < length; ++i) {
            std::uint16_t f16_bits = 0u;
            std::memcpy(
                &f16_bits,
                src + static_cast<std::size_t>(offset + i) * sizeof(std::uint16_t),
                sizeof(std::uint16_t));
            dst[i] = f32_to_bf16_rne(quantization::exl3::f32_from_f16_bits(f16_bits));
        }
    } else {
        out.dtype = spec.dtype;
        const std::size_t elem = io::stype_elem_size(spec.dtype);
        out.bytes.resize(static_cast<std::size_t>(length) * elem);
        std::memcpy(out.bytes.data(), src + static_cast<std::size_t>(offset) * elem, out.bytes.size());
    }
    return out;
}

Result<HostMatrix> load_matrix_slice(
    const CheckpointIndex& index,
    const std::string& name,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    std::uint32_t row_offset,
    std::uint32_t row_count,
    std::uint32_t col_offset,
    std::uint32_t col_count,
    std::unordered_set<std::string>& consumed,
    bool allow_3d_conv = false) {
    auto spec_res = index.tensor_spec(name);
    if (!spec_res.ok()) return spec_res.status();
    const auto& spec = spec_res.value();
    std::uint64_t r = 0u;
    std::uint64_t c = 0u;
    if (spec.shape.size() == 2u) {
        r = spec.shape[0];
        c = spec.shape[1];
    } else if (allow_3d_conv && spec.shape.size() == 3u && spec.shape[1] == 1u) {
        r = spec.shape[0];
        c = spec.shape[2];
    } else {
        return Status::invalid_argument(
            ("mistral5: unexpected matrix rank for " + name).c_str(), __FILE__, __LINE__);
    }
    if (r != expected_rows || c != expected_cols) {
        return Status::invalid_argument(
            ("mistral5: unexpected matrix shape for " + name).c_str(), __FILE__, __LINE__);
    }
    if (row_offset > expected_rows || row_count > expected_rows - row_offset ||
        col_offset > expected_cols || col_count > expected_cols - col_offset) {
        return Status::invalid_argument(
            ("mistral5: matrix slice out of range for " + name).c_str(), __FILE__, __LINE__);
    }
    if (spec.dtype != io::SType::BF16 && spec.dtype != io::SType::F16) {
        return Status::unsupported(
            ("mistral5: unsupported matrix dtype for " + name).c_str(), __FILE__, __LINE__);
    }
    std::size_t raw_bytes = 0u;
    auto data_res = index.tensor_data(name, raw_bytes);
    if (!data_res.ok()) return data_res.status();
    const std::uint8_t* src = static_cast<const std::uint8_t*>(data_res.value());
    consumed.insert(name);

    HostMatrix out{};
    out.rows = row_count;
    out.cols = col_count;
    out.format = MatrixStorageFormat::Bf16;
    if (spec.dtype == io::SType::F16) {
        out.dtype = io::SType::BF16;
        out.bytes.resize(static_cast<std::size_t>(row_count) * col_count * sizeof(std::uint16_t));
        auto* dst = reinterpret_cast<std::uint16_t*>(out.bytes.data());
        for (std::uint32_t i = 0u; i < row_count; ++i) {
            for (std::uint32_t j = 0u; j < col_count; ++j) {
                std::uint16_t f16_bits = 0u;
                const std::size_t src_idx =
                    (static_cast<std::size_t>(row_offset + i) * expected_cols + (col_offset + j)) *
                    sizeof(std::uint16_t);
                std::memcpy(&f16_bits, src + src_idx, sizeof(std::uint16_t));
                dst[static_cast<std::size_t>(i) * col_count + j] =
                    f32_to_bf16_rne(quantization::exl3::f32_from_f16_bits(f16_bits));
            }
        }
        return out;
    }

    const std::size_t elem = io::stype_elem_size(spec.dtype);
    out.dtype = spec.dtype;
    out.bytes.resize(static_cast<std::size_t>(row_count) * col_count * elem);
    if (col_offset == 0u && col_count == expected_cols) {
        const std::size_t src_off = static_cast<std::size_t>(row_offset) * expected_cols * elem;
        std::memcpy(out.bytes.data(), src + src_off, out.bytes.size());
    } else {
        const std::size_t dst_row_bytes = static_cast<std::size_t>(col_count) * elem;
        const std::size_t src_row_bytes = static_cast<std::size_t>(expected_cols) * elem;
        const std::size_t src_col_bytes = static_cast<std::size_t>(col_offset) * elem;
        for (std::uint32_t i = 0u; i < row_count; ++i) {
            std::memcpy(
                out.bytes.data() + static_cast<std::size_t>(i) * dst_row_bytes,
                src + static_cast<std::size_t>(row_offset + i) * src_row_bytes + src_col_bytes,
                dst_row_bytes);
        }
    }
    return out;
}

Status validate_exl3_mul1_marker(
    const CheckpointIndex& index,
    const std::string& prefix,
    std::unordered_set<std::string>* consumed) {
    const std::string mname = prefix + ".mul1";
    auto mspec_res = index.tensor_spec(mname);
    if (!mspec_res.ok()) {
        return Status::unsupported(
            ("mistral5: EXL3 tensor missing mul1 codebook marker: " + prefix).c_str(),
            __FILE__, __LINE__);
    }
    const auto& mspec = mspec_res.value();
    if (mspec.dtype != io::SType::I32) {
        return Status::invalid_argument(
            ("mistral5: EXL3 mul1 marker must be I32 for " + prefix).c_str(), __FILE__, __LINE__);
    }
    std::size_t mbytes = 0u;
    auto mdata = index.tensor_data(mname, mbytes);
    if (!mdata.ok()) return mdata.status();
    if (mbytes != sizeof(std::uint32_t)) {
        return Status::invalid_argument(
            ("mistral5: EXL3 mul1 marker must be 4 bytes for " + prefix).c_str(), __FILE__, __LINE__);
    }
    std::uint32_t mult = 0u;
    std::memcpy(&mult, mdata.value(), sizeof(mult));
    if (mult != quantization::exl3::kExl3Mul24Multiplier) {
        return Status::unsupported(
            ("mistral5: unsupported EXL3 mul1 multiplier for " + prefix).c_str(), __FILE__, __LINE__);
    }
    if (consumed != nullptr) consumed->insert(mname);
    return Status::make_ok();
}

Result<HostMatrix> load_exl3_matrix_slice(
    const CheckpointIndex& index,
    const std::string& prefix,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    std::uint32_t row_offset,
    std::uint32_t row_count,
    std::uint32_t col_offset,
    std::uint32_t col_count,
    std::unordered_set<std::string>& consumed) {
    if (row_offset > expected_rows || row_count > expected_rows - row_offset ||
        col_offset > expected_cols || col_count > expected_cols - col_offset) {
        return Status::invalid_argument(
            ("mistral5: EXL3 matrix slice out of range for " + prefix).c_str(), __FILE__, __LINE__);
    }
    Status mst = validate_exl3_mul1_marker(index, prefix, &consumed);
    if (!mst.ok()) return mst;

    const std::string tname = prefix + ".trellis";
    const std::string suh_name = prefix + ".suh";
    const std::string svh_name = prefix + ".svh";
    auto tspec_res = index.tensor_spec(tname);
    auto suh_spec_res = index.tensor_spec(suh_name);
    auto svh_spec_res = index.tensor_spec(svh_name);
    if (!tspec_res.ok()) return tspec_res.status();
    if (!suh_spec_res.ok()) return suh_spec_res.status();
    if (!svh_spec_res.ok()) return svh_spec_res.status();

    const auto& tspec = tspec_res.value();
    const auto& suh_spec = suh_spec_res.value();
    const auto& svh_spec = svh_spec_res.value();
    if (tspec.dtype != io::SType::I16 || suh_spec.dtype != io::SType::F16 || svh_spec.dtype != io::SType::F16) {
        return Status::invalid_argument(
            ("mistral5: invalid EXL3 tensor dtype for " + prefix).c_str(), __FILE__, __LINE__);
    }
    if (suh_spec.shape.size() != 1u || svh_spec.shape.size() != 1u ||
        suh_spec.shape[0] > UINT32_MAX || svh_spec.shape[0] > UINT32_MAX) {
        return Status::invalid_argument(
            ("mistral5: EXL3 suh/svh must be 1D for " + prefix).c_str(), __FILE__, __LINE__);
    }
    const std::uint32_t k_full_pad = static_cast<std::uint32_t>(suh_spec.shape[0]);
    const std::uint32_t n_full_pad = static_cast<std::uint32_t>(svh_spec.shape[0]);
    if (k_full_pad < expected_cols || k_full_pad >= expected_cols + 128u || (k_full_pad % 128u) != 0u ||
        n_full_pad < expected_rows || n_full_pad >= expected_rows + 128u || (n_full_pad % 128u) != 0u) {
        return Status::invalid_argument(
            ("mistral5: EXL3 suh/svh padded shape mismatch for " + prefix).c_str(), __FILE__, __LINE__);
    }

    const bool slice_rows = (row_offset != 0u || row_count != expected_rows);
    const bool slice_cols = (col_offset != 0u || col_count != expected_cols);
    if (slice_rows && ((row_offset % 128u) != 0u || (row_count % 128u) != 0u)) {
        return Status::invalid_argument(
            ("mistral5: EXL3 N-slice must align to 128-element Hadamard blocks for " + prefix).c_str(),
            __FILE__, __LINE__);
    }
    if (slice_cols && ((col_offset % 128u) != 0u || (col_count % 128u) != 0u)) {
        return Status::invalid_argument(
            ("mistral5: EXL3 K-slice must align to 128-element Hadamard blocks for " + prefix).c_str(),
            __FILE__, __LINE__);
    }

    const std::uint32_t n_local_pad = slice_rows ? row_count : n_full_pad;
    const std::uint32_t k_local_pad = slice_cols ? col_count : k_full_pad;
    const std::uint32_t kt_full = k_full_pad / 16u;
    const std::uint32_t nt_full = n_full_pad / 16u;
    const std::uint32_t kt_off = col_offset / 16u;
    const std::uint32_t kt_local = k_local_pad / 16u;
    const std::uint32_t nt_off = row_offset / 16u;
    const std::uint32_t nt_local = n_local_pad / 16u;

    std::size_t tbytes = 0u, suh_bytes = 0u, svh_bytes = 0u;
    auto tdata_res = index.tensor_data(tname, tbytes);
    auto suh_res = index.tensor_data(suh_name, suh_bytes);
    auto svh_res = index.tensor_data(svh_name, svh_bytes);
    if (!tdata_res.ok()) return tdata_res.status();
    if (!suh_res.ok()) return suh_res.status();
    if (!svh_res.ok()) return svh_res.status();
    if (suh_bytes != sizeof(std::uint16_t) * k_full_pad || svh_bytes != sizeof(std::uint16_t) * n_full_pad) {
        return Status::invalid_argument("mistral5: invalid EXL3 scale buffer size", __FILE__, __LINE__);
    }
    consumed.insert(tname);
    consumed.insert(suh_name);
    consumed.insert(svh_name);

    HostMatrix out{};
    out.rows = row_count;
    out.cols = col_count;
    out.dtype = io::SType::I16;
    out.format = MatrixStorageFormat::Exl3Int8;
    out.exl3_padded_rows = n_local_pad;
    out.exl3_padded_cols = k_local_pad;

    out.exl3_suh.resize(k_local_pad);
    std::memcpy(
        out.exl3_suh.data(),
        static_cast<const std::uint8_t*>(suh_res.value()) + static_cast<std::size_t>(col_offset) * sizeof(std::uint16_t),
        static_cast<std::size_t>(k_local_pad) * sizeof(std::uint16_t));
    out.exl3_svh.resize(n_local_pad);
    std::memcpy(
        out.exl3_svh.data(),
        static_cast<const std::uint8_t*>(svh_res.value()) + static_cast<std::size_t>(row_offset) * sizeof(std::uint16_t),
        static_cast<std::size_t>(n_local_pad) * sizeof(std::uint16_t));

    const std::string rblk_rates_name = prefix + ".rowblk_rates";
    const std::string rblk_offs_name = prefix + ".rowblk_word_offs";
    if (index.has_tensor(rblk_rates_name) || index.has_tensor(rblk_offs_name)) {
        if (slice_cols) {
            return Status::unsupported(
                ("mistral5: K-slicing rowblk EXL3 tensor is unsupported for " + prefix).c_str(),
                __FILE__, __LINE__);
        }
        auto rspec = index.tensor_spec(rblk_rates_name);
        auto ospec = index.tensor_spec(rblk_offs_name);
        if (!rspec.ok() || !ospec.ok()) {
            return Status::invalid_argument(
                ("mistral5: incomplete rowblk metadata for " + prefix).c_str(), __FILE__, __LINE__);
        }
        if (tspec.shape.size() != 1u || rspec.value().shape.size() != 1u || ospec.value().shape.size() != 1u) {
            return Status::invalid_argument(
                ("mistral5: invalid rowblk tensor rank for " + prefix).c_str(), __FILE__, __LINE__);
        }
        const std::size_t full_blocks = n_full_pad / 128u;
        if (rspec.value().shape[0] != full_blocks || ospec.value().shape[0] != full_blocks + 1u) {
            return Status::invalid_argument(
                ("mistral5: rowblk table length mismatch for " + prefix).c_str(), __FILE__, __LINE__);
        }
        std::size_t rbytes = 0u, obytes = 0u;
        auto rdata = index.tensor_data(rblk_rates_name, rbytes);
        auto odata = index.tensor_data(rblk_offs_name, obytes);
        if (!rdata.ok()) return rdata.status();
        if (!odata.ok()) return odata.status();
        consumed.insert(rblk_rates_name);
        consumed.insert(rblk_offs_name);

        auto read_u64_elem = [](const void* ptr, io::SType dt, std::size_t i) -> std::uint64_t {
            const auto* bytes = static_cast<const std::uint8_t*>(ptr);
            if (dt == io::SType::U8) return bytes[i];
            if (dt == io::SType::I8) {
                std::int8_t v = 0;
                std::memcpy(&v, bytes + i, sizeof(v));
                return static_cast<std::uint64_t>(v);
            }
            if (dt == io::SType::I16) {
                std::int16_t v = 0;
                std::memcpy(&v, bytes + i * sizeof(v), sizeof(v));
                return static_cast<std::uint64_t>(v);
            }
            if (dt == io::SType::I32) {
                std::int32_t v = 0;
                std::memcpy(&v, bytes + i * sizeof(v), sizeof(v));
                return static_cast<std::uint64_t>(v);
            }
            if (dt == io::SType::I64) {
                std::int64_t v = 0;
                std::memcpy(&v, bytes + i * sizeof(v), sizeof(v));
                return static_cast<std::uint64_t>(v);
            }
            return 0u;
        };

        if (tbytes % sizeof(std::uint32_t) != 0u ||
            rbytes != full_blocks * io::stype_elem_size(rspec.value().dtype) ||
            obytes != (full_blocks + 1u) * io::stype_elem_size(ospec.value().dtype)) {
            return Status::invalid_argument("mistral5: invalid rowblk byte count", __FILE__, __LINE__);
        }
        const std::uint64_t packed_words = tbytes / sizeof(std::uint32_t);
        std::vector<quantization::exl3::RateBlock> blocks(full_blocks + 1u);
        for (std::size_t b = 0u; b <= full_blocks; ++b) {
            const auto rate = b == full_blocks ? 0u : read_u64_elem(rdata.value(), rspec.value().dtype, b);
            if (rate > 16u) {
                return Status::invalid_argument("mistral5: invalid rowblk rate", __FILE__, __LINE__);
            }
            blocks[b] = {read_u64_elem(odata.value(), ospec.value().dtype, b),
                         static_cast<std::uint32_t>(rate), 0u};
        }
        if (!quantization::exl3::exl3_valid_row_blocks(
                k_full_pad, n_full_pad, blocks.data(), blocks.size(), packed_words)) {
            return Status::invalid_argument(
                ("mistral5: invalid EXL3 row_blocks layout for " + prefix).c_str(), __FILE__, __LINE__);
        }
        const std::size_t blk_begin = row_offset / 128u;
        const std::size_t blk_count = n_local_pad / 128u;
        const std::uint64_t base_word_off = blocks[blk_begin].word_offset;
        const std::uint64_t slice_u32_words = blocks[blk_begin + blk_count].word_offset - base_word_off;
        out.exl3_row_blocks.resize(blk_count + 1u);
        for (std::size_t b = 0u; b < blk_count; ++b) {
            const auto& block = blocks[blk_begin + b];
            out.exl3_row_blocks[b] = {block.word_offset - base_word_off, block.rate_x2, 0u};
        }
        out.exl3_row_blocks[blk_count] = {slice_u32_words, 0u, 0u};
        out.exl3_trellis.resize(static_cast<std::size_t>(slice_u32_words) * 2u);
        std::memcpy(
            out.exl3_trellis.data(),
            static_cast<const std::uint8_t*>(tdata_res.value()) + base_word_off * 2u * sizeof(std::uint16_t),
            out.exl3_trellis.size() * sizeof(std::uint16_t));
        return out;
    }

    if (tspec.shape.size() != 3u || tspec.shape[0] != kt_full || tspec.shape[1] != nt_full ||
        tspec.shape[2] == 0u || tspec.shape[2] > 128u || (tspec.shape[2] % 8u) != 0u ||
        tbytes != static_cast<std::size_t>(kt_full) * nt_full * tspec.shape[2] * sizeof(std::uint16_t)) {
        return Status::invalid_argument(
            ("mistral5: unexpected EXL3 trellis shape for " + prefix).c_str(), __FILE__, __LINE__);
    }
    const std::uint32_t words = static_cast<std::uint32_t>(tspec.shape[2]);
    const std::uint32_t rate_x2 = words / 8u;
    if (!quantization::exl3::exl3_valid_rate_x2(rate_x2)) {
        return Status::invalid_argument(
            ("mistral5: invalid EXL3 bit rate for " + prefix).c_str(), __FILE__, __LINE__);
    }
    out.exl3_ka = rate_x2 / 2u;
    out.exl3_half = (rate_x2 & 1u) != 0u;

    // Slice [kt_off..kt_off+kt_local) x [nt_off..nt_off+nt_local) and repack to N-major [nt_local][kt_local][words].
    out.exl3_trellis.resize(static_cast<std::size_t>(nt_local) * kt_local * words);
    const auto* src_tiles = static_cast<const std::uint8_t*>(tdata_res.value());
    std::uint16_t* dst_tiles = out.exl3_trellis.data();
    const std::size_t tile_bytes = static_cast<std::size_t>(words) * sizeof(std::uint16_t);
    for (std::uint32_t c = 0u; c < nt_local; ++c) {
        for (std::uint32_t a = 0u; a < kt_local; ++a) {
            const std::size_t src_byte_off =
                (static_cast<std::size_t>(kt_off + a) * nt_full + (nt_off + c)) * tile_bytes;
            const std::size_t dst_off =
                (static_cast<std::size_t>(c) * kt_local + a) * words;
            std::memcpy(dst_tiles + dst_off, src_tiles + src_byte_off, tile_bytes);
        }
    }
    return out;
}

Result<HostMatrix> load_int8_w32_matrix_slice(
    const CheckpointIndex& index,
    const std::string& prefix,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    std::uint32_t row_offset,
    std::uint32_t row_count,
    std::uint32_t col_offset,
    std::uint32_t col_count,
    std::unordered_set<std::string>& consumed) {
    if ((expected_cols % 32u) != 0u || col_offset != 0u || col_count != expected_cols ||
        row_offset > expected_rows || row_count > expected_rows - row_offset) {
        return Status::invalid_argument(
            ("mistral5: invalid int8_w32 slice geometry for " + prefix).c_str(), __FILE__, __LINE__);
    }
    const std::string cname = prefix + ".int8_w32";
    const std::string sname = prefix + ".int8_w32_scales";
    auto cspec_res = index.tensor_spec(cname);
    auto sspec_res = index.tensor_spec(sname);
    if (!cspec_res.ok()) return cspec_res.status();
    if (!sspec_res.ok()) return sspec_res.status();
    const auto& cspec = cspec_res.value();
    const auto& sspec = sspec_res.value();
    const std::uint32_t scale_cols = expected_cols / 32u;
    if (cspec.dtype != io::SType::I8 || sspec.dtype != io::SType::F16 ||
        cspec.shape.size() != 2u || sspec.shape.size() != 2u ||
        cspec.shape[0] != expected_rows || cspec.shape[1] != expected_cols ||
        sspec.shape[0] != expected_rows || sspec.shape[1] != scale_cols) {
        return Status::invalid_argument(
            ("mistral5: invalid int8_w32 tensor shape or dtype for " + prefix).c_str(),
            __FILE__, __LINE__);
    }
    std::size_t cbytes = 0u, sbytes = 0u;
    auto cdata = index.tensor_data(cname, cbytes);
    auto sdata = index.tensor_data(sname, sbytes);
    if (!cdata.ok()) return cdata.status();
    if (!sdata.ok()) return sdata.status();
    if (cbytes != static_cast<std::size_t>(expected_rows) * expected_cols ||
        sbytes != static_cast<std::size_t>(expected_rows) * scale_cols * sizeof(std::uint16_t)) {
        return Status::invalid_argument("mistral5: invalid int8_w32 byte count", __FILE__, __LINE__);
    }
    consumed.insert(cname);
    consumed.insert(sname);

    HostMatrix out{};
    out.rows = row_count;
    out.cols = col_count;
    out.dtype = io::SType::I8;
    out.format = MatrixStorageFormat::Int8W32;
    out.int8_codes.resize(static_cast<std::size_t>(row_count) * col_count);
    out.int8_scales.resize(static_cast<std::size_t>(row_count) * scale_cols);

    std::memcpy(
        out.int8_codes.data(),
        static_cast<const std::uint8_t*>(cdata.value()) + static_cast<std::size_t>(row_offset) * expected_cols,
        out.int8_codes.size() * sizeof(std::int8_t));
    std::memcpy(
        out.int8_scales.data(),
        static_cast<const std::uint8_t*>(sdata.value()) + static_cast<std::size_t>(row_offset) * scale_cols * sizeof(std::uint16_t),
        out.int8_scales.size() * sizeof(std::uint16_t));

    for (const std::uint16_t sb : out.int8_scales) {
        const float sv = quantization::exl3::f32_from_f16_bits(sb);
        if (!std::isfinite(sv) || sv < 0.0f) {
            return Status::invalid_argument(
                ("mistral5: non-finite or negative int8_w32 scale in " + sname).c_str(),
                __FILE__, __LINE__);
        }
    }
    return out;
}

Result<WideResidualConnectionHost> load_wide_connection(
    const CheckpointIndex& index,
    const std::string& prefix,
    std::uint32_t num_streams,
    std::unordered_set<std::string>& consumed) {
    WideResidualConnectionHost out{};
    auto r = load_vector_slice(
        index, prefix + ".reader.read_logit", num_streams, 0u, num_streams, true, consumed);
    if (!r.ok()) return r.status();
    auto w = load_vector_slice(
        index, prefix + ".writer.write_logit", num_streams, 0u, num_streams, true, consumed);
    if (!w.ok()) return w.status();
    auto ret = load_vector_slice(
        index, prefix + ".writer.discount.retention_logit", num_streams, 0u, num_streams, true, consumed);
    if (!ret.ok()) return ret.status();
    out.read_logit = r.release();
    out.write_logit = w.release();
    out.retention_logit = ret.release();
    return out;
}

Status maybe_validate_qscale(
    const CheckpointIndex& index,
    const LoadCheckpointOptions& options,
    const Mistral5Config& cfg,
    const std::string& weight_name,
    std::uint32_t out_features,
    std::uint32_t in_features,
    CheckpointLoadStats& stats,
    std::unordered_set<std::string>& consumed) {
    const std::string suffix = ".weight";
    if (weight_name.size() <= suffix.size() ||
        weight_name.compare(weight_name.size() - suffix.size(), suffix.size(), suffix) != 0) {
        return Status::make_ok();
    }
    const std::string qscale_name =
        weight_name.substr(0u, weight_name.size() - suffix.size()) + ".qscale_weight";
    if (!index.has_tensor(qscale_name)) {
        return Status::make_ok();
    }
    consumed.insert(qscale_name);
    if (!options.validate_qscales) return Status::make_ok();
    const std::uint32_t block_in = cfg.quantization.present ? cfg.quantization.block_size_in : 32u;
    const Status st = validate_qscale_weight_spec(
        index, weight_name, out_features, in_features, block_in);
    if (!st.ok()) return st;
    ++stats.qscale_tensors_validated;
    return Status::make_ok();
}

Result<HostMatrix> load_linear_matrix_slice(
    const CheckpointIndex& index,
    const std::string& prefix,
    std::uint32_t expected_rows,
    std::uint32_t expected_cols,
    std::uint32_t row_offset,
    std::uint32_t row_count,
    std::uint32_t col_offset,
    std::uint32_t col_count,
    bool allow_exl3,
    bool allow_int8_w32,
    const LoadCheckpointOptions& options,
    const Mistral5Config& cfg,
    CheckpointLoadStats& stats,
    std::unordered_set<std::string>& consumed) {
    if (allow_exl3 && index.has_tensor(prefix + ".trellis")) {
        auto r = load_exl3_matrix_slice(
            index, prefix, expected_rows, expected_cols,
            row_offset, row_count, col_offset, col_count, consumed);
        if (!r.ok()) return r.status();
        ++stats.exl3_linear_matrices_loaded;
        return r;
    }
    if (allow_int8_w32 && index.has_tensor(prefix + ".int8_w32")) {
        auto r = load_int8_w32_matrix_slice(
            index, prefix, expected_rows, expected_cols,
            row_offset, row_count, col_offset, col_count, consumed);
        if (!r.ok()) return r.status();
        ++stats.int8_w32_matrices_loaded;
        return r;
    }
    const std::string wname = prefix + ".weight";
    const std::string qscale_name = prefix + ".qscale_weight";
    const bool has_qscale = index.has_tensor(qscale_name);
    Status qst = maybe_validate_qscale(
        index, options, cfg, wname, expected_rows, expected_cols, stats, consumed);
    if (!qst.ok()) return qst;
    auto r = load_matrix_slice(
        index, wname, expected_rows, expected_cols,
        row_offset, row_count, col_offset, col_count, consumed);
    if (!r.ok()) return r.status();

    HostMatrix mat = r.release();
    const bool convert_mxfp8 =
        has_qscale &&
        mat.dtype == io::SType::BF16 &&
        resolve_mxfp8_enabled(options.mxfp8_mode) &&
        ((col_count % quantization::mxfp8::kMxfp8GroupElements) == 0u) &&
        ((col_offset % quantization::mxfp8::kMxfp8GroupElements) == 0u);
    if (convert_mxfp8) {
        std::vector<float> qscale_slice;
        const std::uint32_t local_blocks = col_count / quantization::mxfp8::kMxfp8GroupElements;
        const std::uint32_t full_blocks = expected_cols / quantization::mxfp8::kMxfp8GroupElements;
        const std::uint32_t block_offset = col_offset / quantization::mxfp8::kMxfp8GroupElements;
        auto qspec = index.tensor_spec(qscale_name);
        if (qspec.ok() && qspec.value().dtype == io::SType::F32 &&
            qspec.value().shape.size() == 2u &&
            qspec.value().shape[0] == expected_rows &&
            qspec.value().shape[1] == full_blocks) {
            std::size_t qbytes = 0u;
            auto qdata = index.tensor_data(qscale_name, qbytes);
            if (qdata.ok() && qbytes >= static_cast<std::size_t>(expected_rows) * full_blocks * sizeof(float)) {
                const auto* qsrc = static_cast<const std::uint8_t*>(qdata.value());
                qscale_slice.resize(static_cast<std::size_t>(row_count) * local_blocks);
                for (std::uint32_t row = 0u; row < row_count; ++row) {
                    const std::size_t src_elem =
                        static_cast<std::size_t>(row_offset + row) * full_blocks + block_offset;
                    std::memcpy(
                        qscale_slice.data() + static_cast<std::size_t>(row) * local_blocks,
                        qsrc + src_elem * sizeof(float),
                        static_cast<std::size_t>(local_blocks) * sizeof(float));
                }
            }
        }

        std::vector<std::uint8_t> can_codes(static_cast<std::size_t>(row_count) * col_count);
        std::vector<std::uint8_t> can_scales(static_cast<std::size_t>(row_count) * local_blocks);
        quantization::mxfp8::bf16_to_mxfp8_g32(
            reinterpret_cast<const std::uint16_t*>(mat.bytes.data()),
            col_count, row_count, col_count, col_count,
            qscale_slice.empty() ? nullptr : qscale_slice.data(),
            local_blocks,
            can_codes.data(), can_scales.data());

        quantization::mxfp8::Mxfp8CanonicalView cv{};
        cv.batch = 1u;
        cv.n = row_count;
        cv.padded_k = col_count;
        cv.codes = can_codes.data();
        cv.codes_bytes = can_codes.size();
        cv.scales = can_scales.data();
        cv.scales_bytes = can_scales.size();

        quantization::mxfp8::Mxfp8NativeHost native{};
        if (!quantization::mxfp8::preshuffle_mxfp8_native(cv, native)) {
            return Status::invalid_state(
                ("mistral5: preshuffle_mxfp8_native failed for " + wname).c_str(),
                __FILE__, __LINE__);
        }
        mat.format = MatrixStorageFormat::Mxfp8G32;
        mat.dtype = io::SType::U8;
        mat.mxfp8 = std::move(native);
        mat.bytes.clear();
        mat.bytes.shrink_to_fit();
        ++stats.mxfp8_matrices_loaded;
        if (mat.mxfp8.row_ref_exact) {
            ++stats.mxfp8_row_ref_exact_matrices;
        }
        return mat;
    }

    ++stats.bf16_matrices_loaded;
    return mat;
}

Result<Mxfp4ExpertPlaneHost> load_mxfp4_expert_plane(
    const CheckpointIndex& index,
    const std::string& layer_prefix,
    const char* matrix_tag,
    std::uint32_t num_experts,
    std::uint32_t full_out,
    std::uint32_t full_in,
    std::uint32_t row_offset,
    std::uint32_t local_out,
    std::uint32_t col_offset,
    std::uint32_t local_in,
    const LoadCheckpointOptions& options,
    std::unordered_set<std::string>& consumed) {
    if ((full_in % 32u) != 0u || (local_in % 32u) != 0u || (col_offset % 32u) != 0u) {
        return Status::invalid_argument(
            "mistral5: MXFP4 expert input dimension and offset must be multiples of 32",
            __FILE__, __LINE__);
    }
    const std::size_t full_code_cols = full_in / 2u;
    const std::size_t full_scale_cols = full_in / 32u;
    const std::size_t local_code_cols = local_in / 2u;
    const std::size_t local_scale_cols = local_in / 32u;
    const std::size_t col_code_off = col_offset / 2u;
    const std::size_t col_scale_off = col_offset / 32u;

    const std::size_t expert_code_bytes = static_cast<std::size_t>(local_out) * local_code_cols;
    const std::size_t expert_scale_bytes = static_cast<std::size_t>(local_out) * local_scale_cols;

    std::vector<std::uint8_t> codes(static_cast<std::size_t>(num_experts) * expert_code_bytes);
    std::vector<std::uint8_t> scales(static_cast<std::size_t>(num_experts) * expert_scale_bytes);

    std::uint32_t workers = options.num_threads;
    if (workers == 0u) {
        workers = std::min<std::uint32_t>(
            std::max<std::uint32_t>(1u, std::thread::hardware_concurrency()), 16u);
    }
    workers = std::min<std::uint32_t>(workers, std::max<std::uint32_t>(1u, num_experts));

    std::atomic<std::uint32_t> next_expert{0u};
    std::mutex err_mu;
    Status first_err = Status::make_ok();

    auto worker_fn = [&]() {
        while (true) {
            const std::uint32_t e = next_expert.fetch_add(1u, std::memory_order_relaxed);
            if (e >= num_experts) break;
            {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err.ok()) return;
            }
            const std::string base =
                layer_prefix + "experts." + std::to_string(e) + "." + matrix_tag;
            const std::string w_name = base + ".weight";
            const std::string s_name = base + ".weight_scale";

            auto w_spec = index.tensor_spec(w_name);
            auto s_spec = index.tensor_spec(s_name);
            if (!w_spec.ok() || !s_spec.ok()) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) first_err = !w_spec.ok() ? w_spec.status() : s_spec.status();
                return;
            }
            const auto& ws = w_spec.value();
            const auto& ss = s_spec.value();
            if (ws.dtype != io::SType::U8 || ss.dtype != io::SType::U8 ||
                ws.shape.size() != 2u || ss.shape.size() != 2u ||
                ws.shape[0] != full_out || ws.shape[1] != full_code_cols ||
                ss.shape[0] != full_out || ss.shape[1] != full_scale_cols) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) {
                    first_err = Status::invalid_argument(
                        ("mistral5: unexpected MXFP4 expert tensor shape or dtype for " + base).c_str(),
                        __FILE__, __LINE__);
                }
                return;
            }

            std::size_t wb = 0u;
            std::size_t sb = 0u;
            auto w_data = index.tensor_data(w_name, wb);
            auto s_data = index.tensor_data(s_name, sb);
            if (!w_data.ok() || !s_data.ok()) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) first_err = !w_data.ok() ? w_data.status() : s_data.status();
                return;
            }
            const std::uint8_t* w_src = static_cast<const std::uint8_t*>(w_data.value());
            const std::uint8_t* s_src = static_cast<const std::uint8_t*>(s_data.value());
            std::uint8_t* w_dst = codes.data() + static_cast<std::size_t>(e) * expert_code_bytes;
            std::uint8_t* s_dst = scales.data() + static_cast<std::size_t>(e) * expert_scale_bytes;

            if (col_offset == 0u && local_in == full_in) {
                std::memcpy(
                    w_dst,
                    w_src + static_cast<std::size_t>(row_offset) * full_code_cols,
                    expert_code_bytes);
                std::memcpy(
                    s_dst,
                    s_src + static_cast<std::size_t>(row_offset) * full_scale_cols,
                    expert_scale_bytes);
            } else {
                for (std::uint32_t r = 0u; r < local_out; ++r) {
                    std::memcpy(
                        w_dst + static_cast<std::size_t>(r) * local_code_cols,
                        w_src + static_cast<std::size_t>(row_offset + r) * full_code_cols + col_code_off,
                        local_code_cols);
                    std::memcpy(
                        s_dst + static_cast<std::size_t>(r) * local_scale_cols,
                        s_src + static_cast<std::size_t>(row_offset + r) * full_scale_cols + col_scale_off,
                        local_scale_cols);
                }
            }
        }
    };

    if (workers <= 1u) {
        worker_fn();
    } else {
        std::vector<std::jthread> pool;
        pool.reserve(workers);
        for (std::uint32_t t = 0u; t < workers; ++t) {
            pool.emplace_back(worker_fn);
        }
        for (auto& th : pool) {
            th.join();
        }
    }
    if (!first_err.ok()) return first_err;
    for (std::uint32_t e = 0u; e < num_experts; ++e) {
        const std::string base =
            layer_prefix + "experts." + std::to_string(e) + "." + matrix_tag;
        consumed.insert(base + ".weight");
        consumed.insert(base + ".weight_scale");
    }

    Mxfp4ExpertPlaneHost out{};
    out.num_experts = num_experts;
    out.out_features = local_out;
    out.in_features = local_in;

    quantization::mxfp4::Mxfp4CanonicalView view{};
    view.batch = num_experts;
    view.n = local_out;
    view.padded_k = local_in;
    view.codes = codes.data();
    view.codes_bytes = codes.size();
    view.scales = scales.data();
    view.scales_bytes = scales.size();
    if (!view.validate()) {
        return Status::invalid_argument(
            "mistral5: MXFP4 canonical view validation failed", __FILE__, __LINE__);
    }

    if (options.build_native_mxfp4) {
        if (!quantization::mxfp4::preshuffle_mxfp4_native(view, out.native)) {
            return Status::invalid_state(
                "mistral5: preshuffle_mxfp4_native failed", __FILE__, __LINE__);
        }
    }
    if (options.retain_canonical_mxfp4 || !options.build_native_mxfp4) {
        out.canonical_codes = std::move(codes);
        out.canonical_scales = std::move(scales);
    }
    return out;
}

Result<Exl3ExpertPlaneHost> load_exl3_expert_plane(
    const CheckpointIndex& index,
    const std::string& layer_prefix,
    const char* matrix_tag,
    std::uint32_t num_experts,
    std::uint32_t full_out,
    std::uint32_t full_in,
    std::uint32_t row_offset,
    std::uint32_t local_out,
    std::uint32_t col_offset,
    std::uint32_t local_in,
    const LoadCheckpointOptions& options,
    std::unordered_set<std::string>& consumed) {
    if (num_experts == 0u || row_offset + local_out > full_out || col_offset + local_in > full_in) {
        return Status::invalid_argument(
            "mistral5: invalid EXL3 expert plane dimensions", __FILE__, __LINE__);
    }
    const bool slice_rows = (row_offset != 0u || local_out != full_out);
    const bool slice_cols = (col_offset != 0u || local_in != full_in);
    if (slice_rows && ((row_offset % 128u) != 0u || (local_out % 128u) != 0u)) {
        return Status::invalid_argument(
            "mistral5: EXL3 expert N-slice must align to 128-element Hadamard blocks",
            __FILE__, __LINE__);
    }
    if (slice_cols && ((col_offset % 128u) != 0u || (local_in % 128u) != 0u)) {
        return Status::invalid_argument(
            "mistral5: EXL3 expert K-slice must align to 128-element Hadamard blocks",
            __FILE__, __LINE__);
    }

    std::uint32_t k_full_pad = 0u;
    std::uint32_t n_full_pad = 0u;
    std::vector<std::uint32_t> rates_x2(num_experts, 0u);
    bool uniform_rate = true;

    for (std::uint32_t e = 0u; e < num_experts; ++e) {
        const std::string base =
            layer_prefix + "experts." + std::to_string(e) + "." + matrix_tag;
        auto tspec = index.tensor_spec(base + ".trellis");
        auto suh_spec = index.tensor_spec(base + ".suh");
        auto svh_spec = index.tensor_spec(base + ".svh");
        if (!tspec.ok()) return tspec.status();
        if (!suh_spec.ok()) return suh_spec.status();
        if (!svh_spec.ok()) return svh_spec.status();
        const auto& ts = tspec.value();
        const auto& sus = suh_spec.value();
        const auto& svs = svh_spec.value();
        if (ts.dtype != io::SType::I16 || sus.dtype != io::SType::F16 || svs.dtype != io::SType::F16 ||
            ts.shape.size() != 3u || sus.shape.size() != 1u || svs.shape.size() != 1u ||
            sus.shape[0] > UINT32_MAX || svs.shape[0] > UINT32_MAX || ts.shape[2] > 128u) {
            return Status::invalid_argument(
                ("mistral5: invalid EXL3 expert tensor spec for " + base).c_str(), __FILE__, __LINE__);
        }
        const std::uint32_t kf = static_cast<std::uint32_t>(sus.shape[0]);
        const std::uint32_t nf = static_cast<std::uint32_t>(svs.shape[0]);
        if (kf < full_in || kf >= full_in + 128u || (kf % 128u) != 0u ||
            nf < full_out || nf >= full_out + 128u || (nf % 128u) != 0u ||
            ts.shape[0] != kf / 16u || ts.shape[1] != nf / 16u ||
            ts.shape[2] == 0u || (ts.shape[2] % 8u) != 0u) {
            return Status::invalid_argument(
                ("mistral5: unexpected EXL3 expert shape for " + base).c_str(), __FILE__, __LINE__);
        }
        if (e == 0u) {
            k_full_pad = kf;
            n_full_pad = nf;
        } else if (kf != k_full_pad || nf != n_full_pad) {
            return Status::invalid_argument(
                ("mistral5: inconsistent EXL3 expert padding across experts in " + base).c_str(),
                __FILE__, __LINE__);
        }
        const std::uint32_t rx2 = static_cast<std::uint32_t>(ts.shape[2] / 8u);
        if (!quantization::exl3::exl3_valid_rate_x2(rx2)) {
            return Status::invalid_argument(
                ("mistral5: invalid EXL3 expert bit rate for " + base).c_str(), __FILE__, __LINE__);
        }
        rates_x2[e] = rx2;
        if (e > 0u && rx2 != rates_x2[0]) uniform_rate = false;
    }

    const std::uint32_t n_local_pad = slice_rows ? local_out : n_full_pad;
    const std::uint32_t k_local_pad = slice_cols ? local_in : k_full_pad;
    const std::uint32_t nt_full = n_full_pad / 16u;
    const std::uint32_t kt_off = col_offset / 16u;
    const std::uint32_t kt_local = k_local_pad / 16u;
    const std::uint32_t nt_off = row_offset / 16u;
    const std::uint32_t nt_local = n_local_pad / 16u;

    Exl3ExpertPlaneHost out{};
    out.num_experts = num_experts;
    out.out_features = local_out;
    out.in_features = local_in;
    out.padded_out = n_local_pad;
    out.padded_in = k_local_pad;
    out.suh_batch_stride_bytes = static_cast<std::uint64_t>(k_local_pad) * sizeof(std::uint16_t);
    out.svh_batch_stride_bytes = static_cast<std::uint64_t>(n_local_pad) * sizeof(std::uint16_t);

    std::vector<std::uint64_t> expert_u16_offsets(num_experts, 0u);
    std::uint64_t total_trellis_u16 = 0u;
    if (uniform_rate) {
        const std::uint32_t rx2 = rates_x2[0];
        out.ka = rx2 / 2u;
        out.half = (rx2 & 1u) != 0u;
        const std::uint64_t expert_u16 = static_cast<std::uint64_t>(kt_local) * nt_local * (8u * rx2);
        out.trellis_batch_stride_bytes = expert_u16 * sizeof(std::uint16_t);
        for (std::uint32_t e = 0u; e < num_experts; ++e) {
            expert_u16_offsets[e] = static_cast<std::uint64_t>(e) * expert_u16;
        }
        total_trellis_u16 = static_cast<std::uint64_t>(num_experts) * expert_u16;
    } else {
        out.ka = 0u;
        out.half = false;
        out.trellis_batch_stride_bytes = 0u;
        out.expert_rates.resize(num_experts);
        for (std::uint32_t e = 0u; e < num_experts; ++e) {
            const std::uint32_t rx2 = rates_x2[e];
            const std::uint64_t expert_u16 = static_cast<std::uint64_t>(kt_local) * nt_local * (8u * rx2);
            expert_u16_offsets[e] = total_trellis_u16;
            // grouped.hip indexes trellis as const uint32_t* + entry.word_offset
            out.expert_rates[e] = quantization::exl3::RateBlock{total_trellis_u16 / 2u, rx2, 0u};
            total_trellis_u16 += expert_u16;
        }
    }

    out.trellis.resize(static_cast<std::size_t>(total_trellis_u16));
    out.suh.resize(static_cast<std::size_t>(num_experts) * k_local_pad);
    out.svh.resize(static_cast<std::size_t>(num_experts) * n_local_pad);

    std::uint32_t workers = options.num_threads;
    if (workers == 0u) {
        workers = std::min<std::uint32_t>(
            std::max<std::uint32_t>(1u, std::thread::hardware_concurrency()), 16u);
    }
    workers = std::min<std::uint32_t>(workers, std::max<std::uint32_t>(1u, num_experts));

    std::atomic<std::uint32_t> next_expert{0u};
    std::mutex err_mu;
    Status first_err = Status::make_ok();

    auto worker_fn = [&]() {
        while (true) {
            const std::uint32_t e = next_expert.fetch_add(1u, std::memory_order_relaxed);
            if (e >= num_experts) break;
            {
                std::lock_guard<std::mutex> lk(err_mu);
                if (!first_err.ok()) return;
            }
            const std::string base =
                layer_prefix + "experts." + std::to_string(e) + "." + matrix_tag;
            Status mst = validate_exl3_mul1_marker(index, base, nullptr);
            if (!mst.ok()) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) first_err = mst;
                return;
            }
            std::size_t tb = 0u, sub = 0u, svb = 0u;
            auto td = index.tensor_data(base + ".trellis", tb);
            auto sud = index.tensor_data(base + ".suh", sub);
            auto svd = index.tensor_data(base + ".svh", svb);
            if (!td.ok() || !sud.ok() || !svd.ok()) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) {
                    first_err = !td.ok() ? td.status() : (!sud.ok() ? sud.status() : svd.status());
                }
                return;
            }
            const std::uint32_t words = 8u * rates_x2[e];
            if (sub != sizeof(std::uint16_t) * k_full_pad || svb != sizeof(std::uint16_t) * n_full_pad ||
                tb != static_cast<std::size_t>(k_full_pad / 16u) * nt_full * words * sizeof(std::uint16_t)) {
                std::lock_guard<std::mutex> lk(err_mu);
                if (first_err.ok()) {
                    first_err = Status::invalid_argument("mistral5: invalid EXL3 expert byte count", __FILE__, __LINE__);
                }
                return;
            }
            const auto* src_t = static_cast<const std::uint8_t*>(td.value());
            std::uint16_t* dst_t = out.trellis.data() + expert_u16_offsets[e];
            if (nt_off == 0u && nt_local == nt_full) {
                const std::size_t src_byte_off =
                    static_cast<std::size_t>(kt_off) * nt_full * words * sizeof(std::uint16_t);
                const std::size_t copy_u16 = static_cast<std::size_t>(kt_local) * nt_local * words;
                std::memcpy(dst_t, src_t + src_byte_off, copy_u16 * sizeof(std::uint16_t));
            } else {
                const std::size_t row_bytes = static_cast<std::size_t>(nt_local) * words * sizeof(std::uint16_t);
                for (std::uint32_t a = 0u; a < kt_local; ++a) {
                    const std::size_t src_byte_off =
                        (static_cast<std::size_t>(kt_off + a) * nt_full + nt_off) * words * sizeof(std::uint16_t);
                    const std::size_t dst_off = static_cast<std::size_t>(a) * nt_local * words;
                    std::memcpy(dst_t + dst_off, src_t + src_byte_off, row_bytes);
                }
            }
            std::memcpy(
                out.suh.data() + static_cast<std::size_t>(e) * k_local_pad,
                static_cast<const std::uint8_t*>(sud.value()) + static_cast<std::size_t>(col_offset) * sizeof(std::uint16_t),
                static_cast<std::size_t>(k_local_pad) * sizeof(std::uint16_t));
            std::memcpy(
                out.svh.data() + static_cast<std::size_t>(e) * n_local_pad,
                static_cast<const std::uint8_t*>(svd.value()) + static_cast<std::size_t>(row_offset) * sizeof(std::uint16_t),
                static_cast<std::size_t>(n_local_pad) * sizeof(std::uint16_t));
        }
    };

    if (workers <= 1u) {
        worker_fn();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(workers);
        for (std::uint32_t t = 0u; t < workers; ++t) {
            pool.emplace_back(worker_fn);
        }
        for (auto& th : pool) {
            th.join();
        }
    }
    if (!first_err.ok()) return first_err;

    for (std::uint32_t e = 0u; e < num_experts; ++e) {
        const std::string base =
            layer_prefix + "experts." + std::to_string(e) + "." + matrix_tag;
        consumed.insert(base + ".trellis");
        consumed.insert(base + ".suh");
        consumed.insert(base + ".svh");
        consumed.insert(base + ".mul1");
    }
    return out;
}

}

Result<CheckpointIndex> CheckpointIndex::open(const std::string& model_dir) {
    CheckpointIndex out;
    const std::filesystem::path root(model_dir);
    for (const char* idx_name : {"model.safetensors.index.json", "consolidated.safetensors.index.json"}) {
        const std::filesystem::path idx_path = root / idx_name;
        if (!std::filesystem::exists(idx_path)) continue;
        std::ifstream f(idx_path);
        if (!f.is_open()) {
            return Status::invalid_argument(
                (std::string("mistral5: cannot open ") + idx_name).c_str(),
                __FILE__, __LINE__);
        }
        Json j;
        try {
            j = Json::parse(f);
        } catch (const std::exception& e) {
            return Status::invalid_argument(
                (std::string("mistral5: invalid index json: ") + e.what()).c_str(),
                __FILE__, __LINE__);
        }
        if (!j.is_object() || !j.contains("weight_map") || !j.at("weight_map").is_object()) {
            return Status::invalid_argument(
                "mistral5: index json missing weight_map", __FILE__, __LINE__);
        }
        std::unordered_map<std::string, std::size_t> shard_to_idx;
        std::vector<std::string> shard_order;
        for (const auto& [tname, shard_val] : j.at("weight_map").items()) {
            if (!shard_val.is_string()) {
                return Status::invalid_argument(
                    "mistral5: weight_map entry must be string", __FILE__, __LINE__);
            }
            const std::string shard_rel = shard_val.get<std::string>();
            if (!is_safe_relative_path(shard_rel)) {
                return Status::invalid_argument(
                    "mistral5: unsafe shard path in index", __FILE__, __LINE__);
            }
            auto it = shard_to_idx.find(shard_rel);
            std::size_t shard_idx = 0u;
            if (it == shard_to_idx.end()) {
                shard_idx = shard_order.size();
                shard_to_idx[shard_rel] = shard_idx;
                shard_order.push_back(shard_rel);
            } else {
                shard_idx = it->second;
            }
            out.weight_map_[tname] = shard_idx;
        }
        out.shards_.reserve(shard_order.size());
        for (const auto& shard_rel : shard_order) {
            auto r = io::SafetensorsReader::open((root / shard_rel).string());
            if (!r.ok()) return r.status();
            out.shards_.push_back(r.release());
        }
        return out;
    }

    for (const char* single : {"model.safetensors", "consolidated.safetensors"}) {
        const std::filesystem::path single_path = root / single;
        if (!std::filesystem::exists(single_path)) continue;
        auto r = io::SafetensorsReader::open(single_path.string());
        if (!r.ok()) return r.status();
        auto names = r.value().list_tensors();
        if (!names.ok()) return names.status();
        for (const auto& name : names.value()) {
            out.weight_map_[name] = 0u;
        }
        out.shards_.push_back(r.release());
        return out;
    }

    std::vector<std::filesystem::path> st_files;
    if (std::filesystem::is_directory(root)) {
        for (const auto& ent : std::filesystem::directory_iterator(root)) {
            if (!ent.is_regular_file()) continue;
            const auto& p = ent.path();
            if (p.extension() == ".safetensors" && p.filename() != "joint_head.safetensors") {
                st_files.push_back(p);
            }
        }
    }
    if (!st_files.empty()) {
        std::sort(st_files.begin(), st_files.end());
        out.shards_.reserve(st_files.size());
        for (const auto& p : st_files) {
            auto r = io::SafetensorsReader::open(p.string());
            if (!r.ok()) return r.status();
            auto names = r.value().list_tensors();
            if (!names.ok()) return names.status();
            const std::size_t idx = out.shards_.size();
            for (const auto& name : names.value()) {
                out.weight_map_[name] = idx;
            }
            out.shards_.push_back(r.release());
        }
        return out;
    }

    return Status::invalid_argument(
        ("mistral5: no safetensors index or shard found in " + model_dir).c_str(),
        __FILE__, __LINE__);
}

bool CheckpointIndex::has_tensor(const std::string& name) const {
    return weight_map_.find(name) != weight_map_.end();
}

Result<io::StTensorSpec> CheckpointIndex::tensor_spec(const std::string& name) const {
    const auto it = weight_map_.find(name);
    if (it == weight_map_.end()) {
        return Status::invalid_argument(
            ("mistral5: missing tensor " + name).c_str(), __FILE__, __LINE__);
    }
    return shards_[it->second].tensor_spec(name);
}

Result<const void*> CheckpointIndex::tensor_data(
    const std::string& name,
    std::size_t& out_bytes) const {
    const auto it = weight_map_.find(name);
    if (it == weight_map_.end()) {
        return Status::invalid_argument(
            ("mistral5: missing tensor " + name).c_str(), __FILE__, __LINE__);
    }
    return shards_[it->second].tensor_data(name, out_bytes);
}

Status validate_qscale_weight_spec(
    const CheckpointIndex& index,
    const std::string& weight_name,
    std::uint32_t out_features,
    std::uint32_t in_features,
    std::uint32_t block_size_in) {
    if (block_size_in == 0u || (in_features % block_size_in) != 0u) {
        return Status::invalid_argument(
            "mistral5: invalid block_size_in for qscale validation", __FILE__, __LINE__);
    }
    const std::string suffix = ".weight";
    const std::string qscale_name =
        weight_name.substr(0u, weight_name.size() - suffix.size()) + ".qscale_weight";
    auto spec_res = index.tensor_spec(qscale_name);
    if (!spec_res.ok()) return spec_res.status();
    const auto& spec = spec_res.value();
    const std::uint32_t expected_cols = in_features / block_size_in;
    if (spec.dtype != io::SType::F32 || spec.shape.size() != 2u ||
        spec.shape[0] != out_features || spec.shape[1] != expected_cols) {
        return Status::invalid_argument(
            ("mistral5: invalid qscale_weight spec for " + qscale_name).c_str(), __FILE__, __LINE__);
    }
    std::size_t raw_bytes = 0u;
    auto data_res = index.tensor_data(qscale_name, raw_bytes);
    if (!data_res.ok()) return data_res.status();
    const std::uint8_t* raw = static_cast<const std::uint8_t*>(data_res.value());
    const std::size_t n = static_cast<std::size_t>(out_features) * expected_cols;
    for (std::size_t i = 0u; i < n; ++i) {
        float v = 0.0f;
        std::memcpy(&v, raw + i * sizeof(float), sizeof(float));
        if (!std::isfinite(v) || v < 0.0f) {
            return Status::invalid_argument(
                ("mistral5: non-finite or negative qscale_weight in " + qscale_name).c_str(),
                __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

Result<RankCheckpoint> load_rank_checkpoint(
    const std::string& model_dir,
    const LoadCheckpointOptions& options) {
    auto cfg_res = read_config(model_dir);
    if (!cfg_res.ok()) return cfg_res.status();
    Mistral5Config cfg = cfg_res.release();

    auto idx_res = CheckpointIndex::open(model_dir);
    if (!idx_res.ok()) return idx_res.status();
    const CheckpointIndex index = idx_res.release();
    if (!has_vision_weights(index, cfg.vision_layers)) cfg.vision_layers = 0u;

    // Auto-detect routed expert format directly from checkpoint tensors if not already marked.
    for (const auto& bspec : cfg.blocks) {
        if (bspec.ffn == FfnKind::LatentMoE || bspec.ffn == FfnKind::LatentShortcutMoE) {
            const std::string e0_w1_trellis =
                "layers." + std::to_string(bspec.layer_index) + ".experts.0.w1.trellis";
            if (index.has_tensor(e0_w1_trellis)) {
                cfg.routed_expert_format = RoutedExpertFormat::Exl3Int8;
                cfg.exl3.detected = true;
            }
            break;
        }
    }

    auto tp_res = plan_tp_sharding(cfg, options.tp_size, options.tp_rank);
    if (!tp_res.ok()) return tp_res.status();
    const TpShardPlan tp = tp_res.value();

    RankCheckpoint out{};
    out.config = cfg;
    out.tp = tp;

    std::unordered_set<std::string> consumed;
    consumed.reserve(index.tensor_count());

    auto load_lin = [&](const std::string& prefix,
                        std::uint32_t exp_rows, std::uint32_t exp_cols,
                        std::uint32_t row_off, std::uint32_t row_cnt,
                        std::uint32_t col_off, std::uint32_t col_cnt,
                        bool allow_exl3, bool allow_int8_w32) {
        return load_linear_matrix_slice(
            index, prefix, exp_rows, exp_cols,
            row_off, row_cnt, col_off, col_cnt,
            allow_exl3, allow_int8_w32, options, cfg, out.stats, consumed);
    };

    auto emb = load_lin(
        "tok_embeddings", cfg.vocab_size, cfg.dim,
        0u, cfg.vocab_size, 0u, cfg.dim, false, true);
    if (!emb.ok()) return emb.status();
    out.tok_embeddings = emb.release();
    out.config.exl3.embed_format = out.tok_embeddings.format;

    auto fn = load_vector_slice(index, "norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
    if (!fn.ok()) return fn.status();
    out.final_norm = fn.release();

    if (cfg.wide_residual.enabled) {
        auto wr = load_vector_slice(
            index, "wide_residual_readout.read_logit",
            cfg.num_streams(), 0u, cfg.num_streams(), true, consumed);
        if (!wr.ok()) return wr.status();
        out.wide_readout_logit = wr.release();
    }

    const std::string lm_prefix = cfg.tied_embeddings ? "tok_embeddings" : "output";
    auto lm = load_lin(
        lm_prefix, cfg.vocab_size, cfg.dim,
        tp.vocab_offset, tp.local_vocab_size, 0u, cfg.dim, true, true);
    if (!lm.ok()) return lm.status();
    out.output_weight = lm.release();
    out.config.exl3.lm_head_format = out.output_weight.format;
    if (out.output_weight.format == MatrixStorageFormat::Exl3Int8 && out.output_weight.exl3_rate_x2() > 0u) {
        out.config.exl3.lm_head_exl3_bpw = static_cast<float>(out.output_weight.exl3_rate_x2()) * 0.5f;
    }

    out.blocks.reserve(cfg.blocks.size());
    for (const auto& bspec : cfg.blocks) {
        BlockHostWeights bw{};
        bw.spec = bspec;
        const std::string p = "layers." + std::to_string(bspec.layer_index) + ".";

        if (bspec.mixer == MixerKind::Gdp) {
            auto an = load_vector_slice(index, p + "attention_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
            if (!an.ok()) return an.status();
            bw.gdp.attention_norm = an.release();

            if (cfg.wide_residual.enabled) {
                auto conn = load_wide_connection(index, p + "attention_connection", cfg.num_streams(), consumed);
                if (!conn.ok()) return conn.status();
                bw.gdp.connection = conn.release();
            }

            const std::uint32_t qk_d = cfg.gdp.qk_head_dim;
            const std::uint32_t v_d = cfg.gdp.v_head_dim;
            const std::uint32_t nh = cfg.gdp.num_householder;
            const std::uint32_t q_off = tp.gdp_qk_head_offset * qk_d;
            const std::uint32_t q_len = tp.local_gdp_qk_heads * qk_d;
            const std::uint32_t k_off = tp.gdp_qk_head_offset * nh * qk_d;
            const std::uint32_t k_len = tp.local_gdp_qk_heads * nh * qk_d;
            const std::uint32_t v_off = tp.gdp_v_head_offset * nh * v_d;
            const std::uint32_t v_len = tp.local_gdp_v_heads * nh * v_d;
            const std::uint32_t o_off = tp.gdp_v_head_offset * v_d;
            const std::uint32_t o_len = tp.local_gdp_v_heads * v_d;

            auto wq = load_lin(p + "attention.wq", cfg.gdp_q_dim(), cfg.dim, q_off, q_len, 0u, cfg.dim, true, false);
            if (!wq.ok()) return wq.status();
            bw.gdp.wq = wq.release();

            auto wk = load_lin(p + "attention.wk", cfg.gdp_k_dim(), cfg.dim, k_off, k_len, 0u, cfg.dim, true, false);
            if (!wk.ok()) return wk.status();
            bw.gdp.wk = wk.release();

            auto wv = load_lin(p + "attention.wv", cfg.gdp_v_dim(), cfg.dim, v_off, v_len, 0u, cfg.dim, true, false);
            if (!wv.ok()) return wv.status();
            bw.gdp.wv = wv.release();

            auto wo = load_lin(p + "attention.wo", cfg.dim, cfg.gdp_out_dim(), 0u, cfg.dim, o_off, o_len, true, false);
            if (!wo.ok()) return wo.status();
            bw.gdp.wo = wo.release();

            auto wog = load_lin(p + "attention.wo_gate", cfg.gdp_out_dim(), cfg.dim, o_off, o_len, 0u, cfg.dim, true, false);
            if (!wog.ok()) return wog.status();
            bw.gdp.wo_gate = wog.release();

            auto wb = load_matrix_slice(index, p + "attention.w_beta.weight", cfg.gdp.n_v_heads * nh, cfg.dim, tp.gdp_v_head_offset * nh, tp.local_gdp_v_heads * nh, 0u, cfg.dim, consumed);
            if (!wb.ok()) return wb.status();
            bw.gdp.w_beta = wb.release();
            ++out.stats.bf16_matrices_loaded;

            auto wd = load_matrix_slice(index, p + "attention.w_decay.weight", cfg.gdp.n_v_heads, cfg.dim, tp.gdp_v_head_offset, tp.local_gdp_v_heads, 0u, cfg.dim, consumed);
            if (!wd.ok()) return wd.status();
            bw.gdp.w_decay = wd.release();
            ++out.stats.bf16_matrices_loaded;

            auto qc = load_matrix_slice(index, p + "attention.q_conv1d.weight", cfg.gdp_q_dim(), cfg.gdp.conv_kernel_size, q_off, q_len, 0u, cfg.gdp.conv_kernel_size, consumed, true);
            if (!qc.ok()) return qc.status();
            bw.gdp.q_conv1d = qc.release();

            auto kc = load_matrix_slice(index, p + "attention.k_conv1d.weight", cfg.gdp_k_dim(), cfg.gdp.conv_kernel_size, k_off, k_len, 0u, cfg.gdp.conv_kernel_size, consumed, true);
            if (!kc.ok()) return kc.status();
            bw.gdp.k_conv1d = kc.release();

            auto vc = load_matrix_slice(index, p + "attention.v_conv1d.weight", cfg.gdp_v_dim(), cfg.gdp.conv_kernel_size, v_off, v_len, 0u, cfg.gdp.conv_kernel_size, consumed, true);
            if (!vc.ok()) return vc.status();
            bw.gdp.v_conv1d = vc.release();

            auto al = load_vector_slice(index, p + "attention.decay.A_log", cfg.gdp.n_v_heads, tp.gdp_v_head_offset, tp.local_gdp_v_heads, true, consumed);
            if (!al.ok()) return al.status();
            bw.gdp.a_log = al.release();

            auto db = load_vector_slice(index, p + "attention.decay.dt_bias", cfg.gdp.n_v_heads, tp.gdp_v_head_offset, tp.local_gdp_v_heads, true, consumed);
            if (!db.ok()) return db.status();
            bw.gdp.dt_bias = db.release();

            auto on = load_vector_slice(index, p + "attention.o_norm.weight", cfg.gdp_out_dim(), o_off, o_len, false, consumed);
            if (!on.ok()) return on.status();
            bw.gdp.o_norm = on.release();
        } else if (bspec.mixer == MixerKind::SparseMqa) {
            auto an = load_vector_slice(index, p + "attention_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
            if (!an.ok()) return an.status();
            bw.attn.attention_norm = an.release();

            if (cfg.wide_residual.enabled) {
                auto conn = load_wide_connection(index, p + "attention_connection", cfg.num_streams(), consumed);
                if (!conn.ok()) return conn.status();
                bw.attn.connection = conn.release();
            }

            const std::uint32_t q_full = cfg.n_heads * cfg.head_dim;
            const std::uint32_t kv_full = cfg.n_kv_heads * cfg.head_dim;
            const std::uint32_t q_off = tp.attn_head_offset * cfg.head_dim;
            const std::uint32_t q_len = tp.local_attn_heads * cfg.head_dim;
            const std::uint32_t kv_off = tp.replicate_kv ? 0u : (tp.tp_rank * tp.local_attn_kv_heads * cfg.head_dim);
            const std::uint32_t kv_len = tp.local_attn_kv_heads * cfg.head_dim;

            auto wq = load_lin(p + "attention.wq", q_full, cfg.dim, q_off, q_len, 0u, cfg.dim, true, false);
            if (!wq.ok()) return wq.status();
            bw.attn.wq = wq.release();

            auto wk = load_lin(p + "attention.wk", kv_full, cfg.dim, kv_off, kv_len, 0u, cfg.dim, true, false);
            if (!wk.ok()) return wk.status();
            bw.attn.wk = wk.release();

            auto wv = load_lin(p + "attention.wv", kv_full, cfg.dim, kv_off, kv_len, 0u, cfg.dim, true, false);
            if (!wv.ok()) return wv.status();
            bw.attn.wv = wv.release();

            auto wo = load_lin(p + "attention.wo", cfg.dim, q_full, 0u, cfg.dim, q_off, q_len, true, false);
            if (!wo.ok()) return wo.status();
            bw.attn.wo = wo.release();

            if (bspec.has_dsa_indexer) {
                bw.attn.has_indexer = true;
                const std::string ip = p + "attention.indexer.";
                const std::uint32_t id_q = cfg.dsa.n_heads * cfg.dsa.head_dim;

                auto qnw = load_vector_slice(index, ip + "q_input_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
                if (!qnw.ok()) return qnw.status();
                bw.attn.indexer.q_input_norm_weight = qnw.release();

                auto qnb = load_vector_slice(index, ip + "q_input_norm.bias", cfg.dim, 0u, cfg.dim, false, consumed);
                if (!qnb.ok()) return qnb.status();
                bw.attn.indexer.q_input_norm_bias = qnb.release();

                auto wqb = load_lin(ip + "wq_b", id_q, cfg.dim, 0u, id_q, 0u, cfg.dim, true, false);
                if (!wqb.ok()) return wqb.status();
                bw.attn.indexer.wq_b = wqb.release();
                if (bw.attn.indexer.wq_b.format == MatrixStorageFormat::Exl3Int8) {
                    out.config.exl3.dsa_wq_b_bf16 = false;
                }

                auto iwk = load_matrix_slice(index, ip + "wk.weight", cfg.dsa.head_dim, cfg.dim, 0u, cfg.dsa.head_dim, 0u, cfg.dim, consumed);
                if (!iwk.ok()) return iwk.status();
                bw.attn.indexer.wk = iwk.release();
                ++out.stats.bf16_matrices_loaded;

                auto knw = load_vector_slice(index, ip + "k_norm.weight", cfg.dsa.head_dim, 0u, cfg.dsa.head_dim, false, consumed);
                if (!knw.ok()) return knw.status();
                bw.attn.indexer.k_norm_weight = knw.release();

                auto knb = load_vector_slice(index, ip + "k_norm.bias", cfg.dsa.head_dim, 0u, cfg.dsa.head_dim, false, consumed);
                if (!knb.ok()) return knb.status();
                bw.attn.indexer.k_norm_bias = knb.release();

                auto wp = load_matrix_slice(index, ip + "weights_proj.weight", cfg.dsa.n_heads, cfg.dim, 0u, cfg.dsa.n_heads, 0u, cfg.dim, consumed);
                if (!wp.ok()) return wp.status();
                bw.attn.indexer.weights_proj = wp.release();
                ++out.stats.bf16_matrices_loaded;
            }
        }

        if (bspec.ffn == FfnKind::Dense) {
            auto fn_w = load_vector_slice(index, p + "ffn_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
            if (!fn_w.ok()) return fn_w.status();
            bw.dense_ffn.ffn_norm = fn_w.release();

            if (cfg.wide_residual.enabled) {
                auto conn = load_wide_connection(index, p + "ffn_connection", cfg.num_streams(), consumed);
                if (!conn.ok()) return conn.status();
                bw.dense_ffn.connection = conn.release();
            }

            auto w1 = load_lin(
                p + "ffn.ffn.w1", cfg.hidden_dim, cfg.dim,
                tp.dense_hidden_offset, tp.local_dense_hidden, 0u, cfg.dim, true, false);
            if (!w1.ok()) return w1.status();
            bw.dense_ffn.w1 = w1.release();

            auto w2 = load_lin(
                p + "ffn.ffn.w2", cfg.dim, cfg.hidden_dim,
                0u, cfg.dim, tp.dense_hidden_offset, tp.local_dense_hidden, true, false);
            if (!w2.ok()) return w2.status();
            bw.dense_ffn.w2 = w2.release();
        } else if (bspec.ffn == FfnKind::LatentMoE || bspec.ffn == FfnKind::LatentShortcutMoE) {
            auto fn_w = load_vector_slice(index, p + "ffn_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
            if (!fn_w.ok()) return fn_w.status();
            bw.moe.ffn_norm = fn_w.release();

            if (cfg.wide_residual.enabled) {
                auto conn = load_wide_connection(index, p + "ffn_connection", cfg.num_streams(), consumed);
                if (!conn.ok()) return conn.status();
                bw.moe.connection = conn.release();
            }

            bw.moe.has_shortcut = (bspec.ffn == FfnKind::LatentShortcutMoE);
            if (bw.moe.has_shortcut) {
                if (cfg.wide_residual.enabled) {
                    auto sr = load_vector_slice(
                        index, p + "shortcut_moe_reader.read_logit",
                        cfg.num_streams(), 0u, cfg.num_streams(), true, consumed);
                    if (!sr.ok()) return sr.status();
                    bw.moe.shortcut_reader_logit = sr.release();
                }
                auto spn = load_vector_slice(
                    index, p + "shortcut_moe_pre_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
                if (!spn.ok()) return spn.status();
                bw.moe.shortcut_pre_norm = spn.release();
            }

            auto gate = load_matrix_slice(
                index, p + "gate.weight", cfg.moe.num_experts, cfg.dim,
                0u, cfg.moe.num_experts, 0u, cfg.dim, consumed);
            if (!gate.ok()) return gate.status();
            bw.moe.gate = gate.release();
            ++out.stats.bf16_matrices_loaded;

            if (cfg.moe.use_load_balancing_bias) {
                auto rb = load_vector_slice(
                    index, p + "router_biases", cfg.moe.num_experts, 0u, cfg.moe.num_experts, true, consumed);
                if (!rb.ok()) return rb.status();
                bw.moe.router_biases = rb.release();
            }

            const std::uint32_t ld = cfg.moe.expert_latent_dim;
            auto down = load_lin(
                p + "routed_expert_down_proj", ld, cfg.dim,
                0u, ld, 0u, cfg.dim, true, false);
            if (!down.ok()) return down.status();
            bw.moe.down_proj = down.release();
            if (bw.moe.down_proj.format == MatrixStorageFormat::Exl3Int8) {
                out.config.exl3.latent_bf16 = false;
            }

            if (cfg.moe.expert_latent_rms_norm) {
                auto ln = load_vector_slice(
                    index, p + "routed_expert_norm.weight", ld, 0u, ld, false, consumed);
                if (!ln.ok()) return ln.status();
                bw.moe.latent_norm = ln.release();
            }

            auto up = load_lin(
                p + "routed_expert_up_proj", cfg.dim, ld,
                0u, cfg.dim, 0u, ld, true, false);
            if (!up.ok()) return up.status();
            bw.moe.up_proj = up.release();
            if (bw.moe.up_proj.format == MatrixStorageFormat::Exl3Int8) {
                out.config.exl3.latent_bf16 = false;
            }

            const std::uint32_t total_shared =
                cfg.moe.expert_hidden_dim * std::max(1u, cfg.moe.num_shared_experts);
            auto sw1 = load_lin(
                p + "shared_experts.w1", total_shared, cfg.dim,
                tp.shared_hidden_offset, tp.local_shared_hidden, 0u, cfg.dim, true, false);
            if (!sw1.ok()) return sw1.status();
            bw.moe.shared_w1 = sw1.release();

            auto sw2 = load_lin(
                p + "shared_experts.w2", cfg.dim, total_shared,
                0u, cfg.dim, tp.shared_hidden_offset, tp.local_shared_hidden, true, false);
            if (!sw2.ok()) return sw2.status();
            bw.moe.shared_w2 = sw2.release();

            const bool is_exl3_routed = index.has_tensor(p + "experts.0.w1.trellis");
            if (is_exl3_routed) {
                bw.moe.routed.format = RoutedExpertFormat::Exl3Int8;
                out.config.routed_expert_format = RoutedExpertFormat::Exl3Int8;
                out.config.exl3.detected = true;

                auto w1_plane = load_exl3_expert_plane(
                    index, p, "w1",
                    cfg.moe.num_experts,
                    cfg.moe.expert_hidden_dim, ld,
                    tp.expert_hidden_offset, tp.local_expert_hidden,
                    0u, ld,
                    options, consumed);
                if (!w1_plane.ok()) return w1_plane.status();
                bw.moe.routed.w1_exl3 = w1_plane.release();
                ++out.stats.exl3_expert_planes_loaded;
                if (out.config.exl3.routed_w1_bpw <= 0.0f && bw.moe.routed.w1_exl3.rate_x2() > 0u) {
                    out.config.exl3.routed_w1_bpw = static_cast<float>(bw.moe.routed.w1_exl3.rate_x2()) * 0.5f;
                }

                auto w2_plane = load_exl3_expert_plane(
                    index, p, "w2",
                    cfg.moe.num_experts,
                    ld, cfg.moe.expert_hidden_dim,
                    0u, ld,
                    tp.expert_hidden_offset, tp.local_expert_hidden,
                    options, consumed);
                if (!w2_plane.ok()) return w2_plane.status();
                bw.moe.routed.w2_exl3 = w2_plane.release();
                ++out.stats.exl3_expert_planes_loaded;
                if (out.config.exl3.routed_w2_bpw <= 0.0f && bw.moe.routed.w2_exl3.rate_x2() > 0u) {
                    out.config.exl3.routed_w2_bpw = static_cast<float>(bw.moe.routed.w2_exl3.rate_x2()) * 0.5f;
                }
            } else {
                if (!cfg.pack_mxfp4_routed_experts) {
                    return Status::unsupported(
                        "mistral5: Stage 1 requires PackMxfp4RoutedExperts=true or EXL3-INT8 routed experts",
                        __FILE__, __LINE__);
                }
                bw.moe.routed.format = RoutedExpertFormat::Mxfp4;
                auto w1_plane = load_mxfp4_expert_plane(
                    index, p, "w1",
                    cfg.moe.num_experts,
                    cfg.moe.expert_hidden_dim, ld,
                    tp.expert_hidden_offset, tp.local_expert_hidden,
                    0u, ld,
                    options, consumed);
                if (!w1_plane.ok()) return w1_plane.status();
                bw.moe.routed.w1_mxfp4 = w1_plane.release();
                ++out.stats.mxfp4_expert_planes_loaded;
                if (bw.moe.routed.w1_mxfp4.native.row_ref_exact) {
                    ++out.stats.mxfp4_row_ref_exact_planes;
                }

                auto w2_plane = load_mxfp4_expert_plane(
                    index, p, "w2",
                    cfg.moe.num_experts,
                    ld, cfg.moe.expert_hidden_dim,
                    0u, ld,
                    tp.expert_hidden_offset, tp.local_expert_hidden,
                    options, consumed);
                if (!w2_plane.ok()) return w2_plane.status();
                bw.moe.routed.w2_mxfp4 = w2_plane.release();
                ++out.stats.mxfp4_expert_planes_loaded;
                if (bw.moe.routed.w2_mxfp4.native.row_ref_exact) {
                    ++out.stats.mxfp4_row_ref_exact_planes;
                }
            }
        }

        out.blocks.push_back(std::move(bw));
    }

    // Stage 4: Load native Mistral 5 MTP weights (mtp_norm_e/h, mtp_linear, mtp_layers.0.., mtp_norm)
    // when enabled and present in checkpoint. Supports BF16, OCP MXFP8, EXL3-INT8, and MXFP4/EXL3 MoE.
    const bool mtp_present =
        options.load_mtp && cfg.mtp.enabled && cfg.mtp.n_layers > 0u &&
        (index.has_tensor("mtp_linear.weight") || index.has_tensor("mtp_linear.trellis"));
    if (!mtp_present && options.load_mtp && cfg.mtp.enabled && cfg.mtp.n_layers > 0u) {
        for (const auto& [name, _] : index.weight_map()) {
            if (name.starts_with("mtp_")) {
                return Status::invalid_argument("mistral5: incomplete MTP checkpoint, missing mtp_linear", __FILE__, __LINE__);
            }
        }
    }
    if (mtp_present) {
        out.mtp.loaded = true;
        out.mtp.use_megatron_norm = (cfg.mtp.norm_strategy == "megatron");
        if (out.mtp.use_megatron_norm) {
            auto ne = load_vector_slice(index, "mtp_norm_e.weight", cfg.dim, 0u, cfg.dim, false, consumed);
            if (!ne.ok()) return ne.status();
            out.mtp.norm_e = ne.release();

            auto nh = load_vector_slice(index, "mtp_norm_h.weight", cfg.dim, 0u, cfg.dim, false, consumed);
            if (!nh.ok()) return nh.status();
            out.mtp.norm_h = nh.release();
        }
        auto mlin = load_lin(
            "mtp_linear", cfg.dim, 2u * cfg.dim,
            0u, cfg.dim, 0u, 2u * cfg.dim, true, false);
        if (!mlin.ok()) return mlin.status();
        out.mtp.linear = mlin.release();

        auto mnorm = load_vector_slice(index, "mtp_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
        if (!mnorm.ok()) return mnorm.status();
        out.mtp.norm = mnorm.release();

        out.mtp.layers.reserve(cfg.mtp.n_layers);
        const DsaConfig& mtp_dsa = cfg.mtp.dsa.enabled ? cfg.mtp.dsa : cfg.dsa;
        for (std::uint32_t mi = 0u; mi < cfg.mtp.n_layers; ++mi) {
            MtpLayerHostWeights ml{};
            ml.layer_index = mi;
            const std::string p = "mtp_layers." + std::to_string(mi) + ".";

            auto an = load_vector_slice(index, p + "attention_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
            if (!an.ok()) return an.status();
            ml.attn.attention_norm = an.release();

            const std::uint32_t q_full = cfg.n_heads * cfg.head_dim;
            const std::uint32_t kv_full = cfg.n_kv_heads * cfg.head_dim;
            const std::uint32_t q_off = tp.attn_head_offset * cfg.head_dim;
            const std::uint32_t q_len = tp.local_attn_heads * cfg.head_dim;
            const std::uint32_t kv_off = tp.replicate_kv ? 0u : (tp.tp_rank * tp.local_attn_kv_heads * cfg.head_dim);
            const std::uint32_t kv_len = tp.local_attn_kv_heads * cfg.head_dim;

            auto wq = load_lin(p + "attention.wq", q_full, cfg.dim, q_off, q_len, 0u, cfg.dim, true, false);
            if (!wq.ok()) return wq.status();
            ml.attn.wq = wq.release();

            auto wk = load_lin(p + "attention.wk", kv_full, cfg.dim, kv_off, kv_len, 0u, cfg.dim, true, false);
            if (!wk.ok()) return wk.status();
            ml.attn.wk = wk.release();

            auto wv = load_lin(p + "attention.wv", kv_full, cfg.dim, kv_off, kv_len, 0u, cfg.dim, true, false);
            if (!wv.ok()) return wv.status();
            ml.attn.wv = wv.release();

            auto wo = load_lin(p + "attention.wo", cfg.dim, q_full, 0u, cfg.dim, q_off, q_len, true, false);
            if (!wo.ok()) return wo.status();
            ml.attn.wo = wo.release();

            const std::string ip = p + "attention.indexer.";
            const bool has_idx = cfg.mtp.dsa.enabled;
            ml.attn.has_indexer = has_idx;
            if (has_idx) {
                const std::uint32_t id_q = mtp_dsa.n_heads * mtp_dsa.head_dim;
                auto qnw = load_vector_slice(index, ip + "q_input_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
                if (!qnw.ok()) return qnw.status();
                ml.attn.indexer.q_input_norm_weight = qnw.release();

                auto qnb = load_vector_slice(index, ip + "q_input_norm.bias", cfg.dim, 0u, cfg.dim, false, consumed);
                if (!qnb.ok()) return qnb.status();
                ml.attn.indexer.q_input_norm_bias = qnb.release();

                auto wqb = load_lin(ip + "wq_b", id_q, cfg.dim, 0u, id_q, 0u, cfg.dim, true, false);
                if (!wqb.ok()) return wqb.status();
                ml.attn.indexer.wq_b = wqb.release();

                auto iwk = load_matrix_slice(index, ip + "wk.weight", mtp_dsa.head_dim, cfg.dim, 0u, mtp_dsa.head_dim, 0u, cfg.dim, consumed);
                if (!iwk.ok()) return iwk.status();
                ml.attn.indexer.wk = iwk.release();
                ++out.stats.bf16_matrices_loaded;

                auto knw = load_vector_slice(index, ip + "k_norm.weight", mtp_dsa.head_dim, 0u, mtp_dsa.head_dim, false, consumed);
                if (!knw.ok()) return knw.status();
                ml.attn.indexer.k_norm_weight = knw.release();

                auto knb = load_vector_slice(index, ip + "k_norm.bias", mtp_dsa.head_dim, 0u, mtp_dsa.head_dim, false, consumed);
                if (!knb.ok()) return knb.status();
                ml.attn.indexer.k_norm_bias = knb.release();

                auto wp = load_matrix_slice(index, ip + "weights_proj.weight", mtp_dsa.n_heads, cfg.dim, 0u, mtp_dsa.n_heads, 0u, cfg.dim, consumed);
                if (!wp.ok()) return wp.status();
                ml.attn.indexer.weights_proj = wp.release();
                ++out.stats.bf16_matrices_loaded;
            }

            ml.is_moe = cfg.mtp.is_moe;
            ml.has_shortcut = cfg.mtp.is_moe && cfg.mtp.shortcut_moe;
            if (ml.is_moe) {
                auto fn_w = load_vector_slice(index, p + "ffn_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
                if (!fn_w.ok()) return fn_w.status();
                ml.moe.ffn_norm = fn_w.release();
                ml.moe.has_shortcut = ml.has_shortcut;
                if (ml.has_shortcut) {
                    auto spn = load_vector_slice(
                        index, p + "shortcut_moe_pre_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
                    if (!spn.ok()) return spn.status();
                    ml.moe.shortcut_pre_norm = spn.release();
                }

                auto gate = load_matrix_slice(
                    index, p + "gate.weight", cfg.moe.num_experts, cfg.dim,
                    0u, cfg.moe.num_experts, 0u, cfg.dim, consumed);
                if (!gate.ok()) return gate.status();
                ml.moe.gate = gate.release();
                ++out.stats.bf16_matrices_loaded;

                if (cfg.moe.use_load_balancing_bias) {
                    auto rb = load_vector_slice(
                        index, p + "router_biases", cfg.moe.num_experts, 0u, cfg.moe.num_experts, true, consumed);
                    if (!rb.ok()) return rb.status();
                    ml.moe.router_biases = rb.release();
                }

                const std::uint32_t ld = cfg.moe.expert_latent_dim;
                auto down = load_lin(
                    p + "routed_expert_down_proj", ld, cfg.dim,
                    0u, ld, 0u, cfg.dim, true, false);
                if (!down.ok()) return down.status();
                ml.moe.down_proj = down.release();

                if (cfg.moe.expert_latent_rms_norm) {
                    auto ln = load_vector_slice(
                        index, p + "routed_expert_norm.weight", ld, 0u, ld, false, consumed);
                    if (!ln.ok()) return ln.status();
                    ml.moe.latent_norm = ln.release();
                }

                auto up = load_lin(
                    p + "routed_expert_up_proj", cfg.dim, ld,
                    0u, cfg.dim, 0u, ld, true, false);
                if (!up.ok()) return up.status();
                ml.moe.up_proj = up.release();

                const std::uint32_t total_shared =
                    cfg.moe.expert_hidden_dim * std::max(1u, cfg.moe.num_shared_experts);
                auto sw1 = load_lin(
                    p + "shared_experts.w1", total_shared, cfg.dim,
                    tp.shared_hidden_offset, tp.local_shared_hidden, 0u, cfg.dim, true, false);
                if (!sw1.ok()) return sw1.status();
                ml.moe.shared_w1 = sw1.release();

                auto sw2 = load_lin(
                    p + "shared_experts.w2", cfg.dim, total_shared,
                    0u, cfg.dim, tp.shared_hidden_offset, tp.local_shared_hidden, true, false);
                if (!sw2.ok()) return sw2.status();
                ml.moe.shared_w2 = sw2.release();

                const bool is_exl3_routed = index.has_tensor(p + "experts.0.w1.trellis");
                if (is_exl3_routed) {
                    ml.moe.routed.format = RoutedExpertFormat::Exl3Int8;
                    auto w1_plane = load_exl3_expert_plane(
                        index, p, "w1",
                        cfg.moe.num_experts,
                        cfg.moe.expert_hidden_dim, ld,
                        tp.expert_hidden_offset, tp.local_expert_hidden,
                        0u, ld,
                        options, consumed);
                    if (!w1_plane.ok()) return w1_plane.status();
                    ml.moe.routed.w1_exl3 = w1_plane.release();
                    ++out.stats.exl3_expert_planes_loaded;

                    auto w2_plane = load_exl3_expert_plane(
                        index, p, "w2",
                        cfg.moe.num_experts,
                        ld, cfg.moe.expert_hidden_dim,
                        0u, ld,
                        tp.expert_hidden_offset, tp.local_expert_hidden,
                        options, consumed);
                    if (!w2_plane.ok()) return w2_plane.status();
                    ml.moe.routed.w2_exl3 = w2_plane.release();
                    ++out.stats.exl3_expert_planes_loaded;
                } else {
                    if (!cfg.pack_mxfp4_routed_experts) {
                        return Status::unsupported(
                            "mistral5: MTP requires PackMxfp4RoutedExperts=true or EXL3-INT8 routed experts",
                            __FILE__, __LINE__);
                    }
                    ml.moe.routed.format = RoutedExpertFormat::Mxfp4;
                    auto w1_plane = load_mxfp4_expert_plane(
                        index, p, "w1",
                        cfg.moe.num_experts,
                        cfg.moe.expert_hidden_dim, ld,
                        tp.expert_hidden_offset, tp.local_expert_hidden,
                        0u, ld,
                        options, consumed);
                    if (!w1_plane.ok()) return w1_plane.status();
                    ml.moe.routed.w1_mxfp4 = w1_plane.release();
                    ++out.stats.mxfp4_expert_planes_loaded;
                    if (ml.moe.routed.w1_mxfp4.native.row_ref_exact) {
                        ++out.stats.mxfp4_row_ref_exact_planes;
                    }

                    auto w2_plane = load_mxfp4_expert_plane(
                        index, p, "w2",
                        cfg.moe.num_experts,
                        ld, cfg.moe.expert_hidden_dim,
                        0u, ld,
                        tp.expert_hidden_offset, tp.local_expert_hidden,
                        options, consumed);
                    if (!w2_plane.ok()) return w2_plane.status();
                    ml.moe.routed.w2_mxfp4 = w2_plane.release();
                    ++out.stats.mxfp4_expert_planes_loaded;
                    if (ml.moe.routed.w2_mxfp4.native.row_ref_exact) {
                        ++out.stats.mxfp4_row_ref_exact_planes;
                    }
                }
            } else {
                auto fn_w = load_vector_slice(index, p + "ffn_norm.weight", cfg.dim, 0u, cfg.dim, false, consumed);
                if (!fn_w.ok()) return fn_w.status();
                ml.dense_ffn.ffn_norm = fn_w.release();

                auto w1 = load_lin(
                    p + "ffn.ffn.w1", cfg.hidden_dim, cfg.dim,
                    tp.dense_hidden_offset, tp.local_dense_hidden, 0u, cfg.dim, true, false);
                if (!w1.ok()) return w1.status();
                ml.dense_ffn.w1 = w1.release();

                auto w2 = load_lin(
                    p + "ffn.ffn.w2", cfg.dim, cfg.hidden_dim,
                    0u, cfg.dim, tp.dense_hidden_offset, tp.local_dense_hidden, true, false);
                if (!w2.ok()) return w2.status();
                ml.dense_ffn.w2 = w2.release();
            }

            out.mtp.layers.push_back(std::move(ml));
        }
        out.stats.mtp_loaded = true;
    }

    if (out.stats.exl3_linear_matrices_loaded > 0u || out.stats.exl3_expert_planes_loaded > 0u) {
        out.config.exl3.detected = true;
    }

    out.stats.consumed_tensors = consumed.size();
    for (const auto& [name, _] : index.weight_map()) {
        if (consumed.find(name) != consumed.end()) continue;
        if (is_skipped_stage1_tensor(name) && !(out.mtp.loaded && name.starts_with("mtp_"))) {
            ++out.stats.skipped_non_stage1_tensors;
        } else {
            ++out.stats.unexpected_tensors;
        }
    }

    return out;
}

}
