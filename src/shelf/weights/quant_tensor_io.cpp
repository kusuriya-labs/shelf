#include <shelf/weights/quant_tensor_io.h>

#include <shelf/quantization/exl3/exl3_int8.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>

namespace shelf::weights {

namespace {

std::size_t align_up_size(std::size_t n, std::size_t a) noexcept {
    return ((n + a - 1u) / a) * a;
}

std::string with_label(const char* prefix, std::string_view label) {
    if (label.empty()) return std::string(prefix);
    std::string out(prefix);
    out += ": ";
    out.append(label.data(), label.size());
    return out;
}

}

bool validate_safetensors_shard_filename(std::string_view shard) noexcept {
    if (shard.size() <= std::string_view(".safetensors").size()) return false;
    if (!shard.ends_with(".safetensors")) return false;
    if (shard == "." || shard == "..") return false;
    for (char ch : shard) {
        if (ch == '/' || ch == '\\' || ch == '\0') return false;
    }
    return true;
}

Status validate_exl3_mul1_bytes(io::SType dtype,
                                const void* data,
                                std::size_t bytes,
                                std::string_view tensor_label) {
    if (dtype != io::SType::I32) {
        const auto msg = with_label("EXL3 mul1 marker must be I32", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (data == nullptr || bytes != sizeof(std::uint32_t)) {
        const auto msg = with_label("EXL3 mul1 marker must be 4 bytes", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    std::uint32_t mult = 0u;
    std::memcpy(&mult, data, sizeof(mult));
    if (mult != quantization::exl3::kExl3Mul24Multiplier) {
        const auto msg = with_label("unsupported EXL3 mul1 multiplier", tensor_label);
        return Status::unsupported(msg.c_str(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status resolve_exl3_trellis_bits(const io::StTensorSpec& trellis_spec,
                                 std::uint32_t& out_bits,
                                 std::string_view tensor_label) {
    out_bits = 0u;
    if (trellis_spec.dtype != io::SType::I16 ||
        trellis_spec.shape.size() != 3u ||
        trellis_spec.shape[0] == 0u ||
        trellis_spec.shape[1] == 0u ||
        trellis_spec.shape[2] == 0u ||
        (trellis_spec.shape[2] % 16u) != 0u) {
        const auto msg = with_label("invalid EXL3 trellis dtype or shape", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    const std::size_t bits = trellis_spec.shape[2] / 16u;
    if (bits < 1u || bits > 8u) {
        const auto msg = with_label("EXL3 bit rate out of range", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    out_bits = static_cast<std::uint32_t>(bits);
    return Status::make_ok();
}

Status validate_exl3_slice_alignment(std::uint32_t expected_rows,
                                     std::uint32_t expected_cols,
                                     std::uint32_t row_offset,
                                     std::uint32_t row_count,
                                     std::uint32_t col_offset,
                                     std::uint32_t col_count,
                                     std::string_view tensor_label) {
    if (row_offset > expected_rows || row_count > expected_rows - row_offset ||
        col_offset > expected_cols || col_count > expected_cols - col_offset) {
        const auto msg = with_label("EXL3 matrix slice out of range", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    const bool slice_rows = (row_offset != 0u || row_count != expected_rows);
    const bool slice_cols = (col_offset != 0u || col_count != expected_cols);
    if (slice_rows && ((row_offset % 128u) != 0u || (row_count % 128u) != 0u)) {
        const auto msg = with_label("EXL3 N-slice must align to 128-element Hadamard blocks", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (slice_cols && ((col_offset % 128u) != 0u || (col_count % 128u) != 0u)) {
        const auto msg = with_label("EXL3 K-slice must align to 128-element Hadamard blocks", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status validate_int8_w32_specs(const io::StTensorSpec& code_spec,
                               const io::StTensorSpec& scale_spec,
                               std::size_t expected_rows,
                               std::size_t expected_cols,
                               std::string_view tensor_label) {
    if ((expected_cols % 32u) != 0u) {
        const auto msg = with_label("int8_w32 columns must be multiple of 32", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (code_spec.dtype != io::SType::I8 || scale_spec.dtype != io::SType::F16) {
        const auto msg = with_label("invalid int8_w32 dtype", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    if (code_spec.shape.size() != 2u || scale_spec.shape.size() != 2u ||
        code_spec.shape[0] != expected_rows || code_spec.shape[1] != expected_cols ||
        scale_spec.shape[0] != expected_rows || scale_spec.shape[1] != expected_cols / 32u) {
        const auto msg = with_label("int8_w32 shape mismatch", tensor_label);
        return Status::invalid_argument(msg.c_str(), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

std::size_t estimate_exl3_matrix_bytes(std::size_t rows, std::size_t cols, float bpw) noexcept {
    if (bpw <= 0.0f || bpw >= 16.0f) return rows * cols * 2u;
    const std::size_t np = align_up_size(rows, 128u);
    const std::size_t kp = align_up_size(cols, 128u);
    const std::size_t rate_x2 = static_cast<std::size_t>(std::max(2.0f, std::round(bpw * 2.0f)));
    const std::size_t trellis_bytes = (kp / 16u) * (np / 16u) * (8u * rate_x2) * 2u;
    const std::size_t scale_bytes = (kp + np) * 2u;
    return trellis_bytes + scale_bytes;
}

std::size_t estimate_int8_w32_matrix_bytes(std::size_t rows, std::size_t cols) noexcept {
    return rows * cols + rows * (cols / 32u) * 2u;
}

std::size_t estimate_mxfp8_matrix_bytes(std::size_t rows, std::size_t cols) noexcept {
    const std::size_t rp = align_up_size(rows, 16u);
    const std::size_t kp = align_up_size(cols, 32u);
    return rp * kp + rows * (kp / 32u + 1u);
}

}
