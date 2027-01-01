#include <shelf/inference/execution/weight_slot_validation.h>
#include <shelf/quantization/exl3/exl3_mod4.h>
#include <shelf/quantization/mxfp4/mxfp4_native.h>
#include <shelf/quantization/srd/srd.h>
#include <shelf/quantization/weight_format.h>

#include <cstddef>
#include <string>

namespace shelf::execution {

namespace Q = ::shelf::quantization;
namespace QMX = ::shelf::quantization::mxfp4;

constexpr uint32_t kNativeOutputTile = QMX::mxfp4_native_output_tile;
constexpr uint32_t kNativeKGroupAlignment = kNativeOutputTile * 8u;

Status validate_host_weight_slot(const ::shelf::runtime::WeightSlot& s, size_t index) {
    if (s.rows == 0 || s.cols == 0) {
        return Status::invalid_argument(
            ("weight table slot has zero rows/cols: index " + std::to_string(index)).c_str(),
            __FILE__, __LINE__);
    }
    if (s.experts == 0u) {
        return Status::invalid_argument(
            ("weight table slot has zero experts: index " + std::to_string(index)).c_str(),
            __FILE__, __LINE__);
    }
    if (!Q::is_valid_weight_format(s.format)) {
        return Status::invalid_argument(
            ("unsupported weight table format: index " + std::to_string(index)).c_str(),
            __FILE__, __LINE__);
    }
    if (s.experts > 1u && !Q::format_traits(s.format).supports_rank3_experts) {
        return Status::invalid_argument(
            ("rank-3 weight table slot needs bf16, fp8, mxfp4 or exl3 format: index " +
             std::to_string(index))
                .c_str(),
            __FILE__, __LINE__);
    }

    switch (s.format) {
        case Q::WeightFormat::Bf16: {
            const auto& p = s.payload.bf16;
            if (s.experts > 1u &&
                (s.k_padded != s.cols ||
                 p.bytes / sizeof(uint16_t) / s.rows / s.cols != s.experts ||
                 p.bytes != static_cast<uint64_t>(s.experts) * s.rows * s.cols * sizeof(uint16_t))) {
                return Status::invalid_argument("invalid contiguous BF16 expert plane",
                                                __FILE__, __LINE__);
            }
            if (p.data == nullptr) {
                return Status::invalid_argument(
                    ("bf16 weight table slot needs data pointer: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            return Status::make_ok();
        }
        case Q::WeightFormat::Int8W32: {
            const auto& p = s.payload.block;
            if (p.codes == nullptr || p.scales == nullptr) {
                return Status::invalid_argument(
                    ("int8 w32 weight table slot needs codes+scales: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (s.k_padded != s.cols || (s.cols & 31u) != 0u) {
                return Status::invalid_argument(
                    ("int8 w32 weight table slot k_padded invalid: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (p.codes_row_stride_bytes != 0u && p.codes_row_stride_bytes != s.cols) {
                return Status::invalid_argument(
                    ("int8 w32 weight table slot code stride invalid: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            const std::uint64_t blocks = static_cast<std::uint64_t>(s.cols) / 32u;
            if (p.scale_row_stride_bytes != 0u && p.scale_row_stride_bytes != blocks * 2u) {
                return Status::invalid_argument(
                    ("int8 w32 weight table slot scale stride invalid: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            return Status::make_ok();
        }
        case Q::WeightFormat::Fp8Block128: {
            const auto& p = s.payload.block;
            if (p.codes == nullptr || p.scales == nullptr) {
                return Status::invalid_argument(
                    ("block scaled weight table slot needs codes+scales: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (s.k_padded < s.cols || (s.k_padded & 127u) != 0u) {
                return Status::invalid_argument(
                    ("block scaled weight table slot k_padded invalid: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            return Status::make_ok();
        }
        case Q::WeightFormat::Mxfp4G32: {
            const auto& p = s.payload.block;
            if (p.codes == nullptr || p.scales == nullptr) {
                return Status::invalid_argument(
                    ("mxfp4 weight table slot needs codes+scales: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (s.k_padded < s.cols || (s.k_padded & 63u) != 0u) {
                return Status::invalid_argument(
                    ("mxfp4 weight table slot k_padded invalid: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (p.weight_scale_group != 32u) {
                return Status::invalid_argument(
                    ("mxfp4 weight table slot scale group must be 32: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            const bool rank3 = s.experts > 1u || p.codes_batch_stride_bytes != 0u ||
                               p.scales_batch_stride_bytes != 0u;
            if (rank3) {
                if ((s.rows % kNativeOutputTile) != 0u ||
                    (s.k_padded % kNativeKGroupAlignment) != 0u) {
                    return Status::invalid_argument(
                        ("rank-3 mxfp4 weight table slot needs 16 output rows and 128 k: index " +
                         std::to_string(index))
                            .c_str(),
                        __FILE__, __LINE__);
                }
                if (p.codes_batch_stride_bytes !=
                        QMX::mxfp4_native_codes_batch_stride_bytes(s.rows, s.k_padded) ||
                    p.scales_batch_stride_bytes !=
                        QMX::mxfp4_native_scale_batch_stride_bytes(s.rows, s.k_padded)) {
                    return Status::invalid_argument(
                        ("rank-3 mxfp4 weight table slot batch strides do not match the native "
                         "expert plane layout: index " +
                         std::to_string(index))
                            .c_str(),
                        __FILE__, __LINE__);
                }
            }
            return Status::make_ok();
        }
        case Q::WeightFormat::Fp8PerChannel: {
            const auto& p = s.payload.block;
            if (p.codes == nullptr || p.scales == nullptr) {
                return Status::invalid_argument(
                    ("fp8 per-channel weight table slot needs codes+scales: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (s.k_padded != s.cols || p.codes_row_stride_bytes < s.cols ||
                p.scale_row_stride_bytes != sizeof(float)) {
                return Status::invalid_argument(
                    ("fp8 per-channel weight table slot layout invalid: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            return Status::make_ok();
        }
        case Q::WeightFormat::Exl3Mul24: {
            const auto& p = s.payload.exl3;
            if (p.codes == nullptr || p.suh == nullptr || p.svh == nullptr ||
                p.marker == nullptr) {
                return Status::invalid_argument(
                    ("exl3 weight table slot needs trellis+suh+svh+marker: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (p.rate_blocks != nullptr
                    ? (p.ka != 0u || p.half_rate)
                    : (p.ka < 1u || p.ka > 8u || (p.half_rate && (p.ka < 2u || p.ka > 4u)))) {
                return Status::invalid_argument(
                    ("exl3 weight table slot bit rate invalid: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (s.k_padded != s.cols || (s.cols & 127u) != 0u || (s.rows & 127u) != 0u) {
                return Status::invalid_argument(
                    ("exl3 weight table slot shape must be 128-aligned: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            const uint64_t words = 16u * p.ka + (p.half_rate ? 8u : 0u);
            const uint64_t row_stride = (static_cast<uint64_t>(s.rows) / 16u) * words * 2u;
            if (p.codes_row_stride_bytes != row_stride) {
                return Status::invalid_argument(
                    ("exl3 weight table slot trellis stride mismatch: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (s.experts > 1u) {
                const uint32_t mod4_axis = Q::exl3::exl3_mod4_axis(p.exl3_mod4_packed);
                uint64_t expected_trellis_stride = (static_cast<uint64_t>(s.cols) / 16u) * row_stride;
                uint64_t expected_suh_stride = static_cast<uint64_t>(s.cols) * 2u;
                uint64_t expected_svh_stride = static_cast<uint64_t>(s.rows) * 2u;
                if (mod4_axis == Q::exl3::kExl3Mod4AxisColN) {
                    expected_trellis_stride =
                        (static_cast<uint64_t>(s.cols) / 16u) *
                        (Q::exl3::kExl3Mod4BlockElements / 16u) * words * 2u;
                    expected_svh_stride = static_cast<uint64_t>(Q::exl3::kExl3Mod4BlockElements) * 2u;
                } else if (mod4_axis == Q::exl3::kExl3Mod4AxisRowK) {
                    expected_trellis_stride =
                        (Q::exl3::kExl3Mod4BlockElements / 16u) * row_stride;
                    expected_suh_stride = static_cast<uint64_t>(Q::exl3::kExl3Mod4BlockElements) * 2u;
                } else if (mod4_axis != Q::exl3::kExl3Mod4AxisNone) {
                    return Status::invalid_argument(
                        ("rank-3 exl3 weight table slot mod4 axis invalid: index " +
                         std::to_string(index))
                            .c_str(),
                        __FILE__, __LINE__);
                }
                if (p.codes_batch_stride_bytes != expected_trellis_stride ||
                    p.suh_batch_stride_bytes != expected_suh_stride ||
                    p.svh_batch_stride_bytes != expected_svh_stride ||
                    p.marker_batch_stride_bytes != 4u) {
                    return Status::invalid_argument(
                        ("rank-3 exl3 weight table slot batch strides do not match the expert "
                         "plane: index " +
                         std::to_string(index))
                            .c_str(),
                        __FILE__, __LINE__);
                }
            }
            return Status::make_ok();
        }
        case Q::WeightFormat::Srd: {
            const auto& p = s.payload.srd;
            if (p.scales == nullptr || p.tp_biased == nullptr) {
                return Status::invalid_argument(
                    ("srd weight table slot needs scales and tp_biased: index " +
                     std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            const bool is_v3 = p.trellis_version == 3u;
            const uint32_t tile_n = is_v3 ? Q::srd::kSrdtV3TileN : Q::srd::kSrdTileN;
            if (s.k_padded != s.cols || (s.cols % Q::srd::kSrdBlockWeights) != 0u ||
                (s.rows % tile_n) != 0u) {
                return Status::invalid_argument(
                    ("srd weight table slot shape invalid: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (p.dense_rows > s.rows || (p.dense_rows % tile_n) != 0u ||
                p.dmode > 1u || !Q::srd::srd_valid_had_k(p.had_k) ||
                !Q::srd::srd_valid_had_n(p.had_n) ||
                (s.cols % p.had_k) != 0u || (s.rows % p.had_n) != 0u) {
                return Status::invalid_argument(
                    ("srd weight table slot metadata invalid: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (is_v3) {
                if ((p.base_bits != 3u && p.base_bits != 4u) ||
                    (p.mid_rows % tile_n) != 0u || (p.base_rows % tile_n) != 0u ||
                    p.dense_rows + p.mid_rows + p.base_rows != s.rows ||
                    p.codes == nullptr) {
                    return Status::invalid_argument(
                        ("srdt_v3 weight table slot invalid: index " + std::to_string(index))
                            .c_str(),
                        __FILE__, __LINE__);
                }
                return Status::make_ok();
            }
            if (p.dense_rows < s.rows && p.codes == nullptr) {
                return Status::invalid_argument(
                    ("srd weight table slot missing codes: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            if (p.dense_rows > 0u && p.dense_codes == nullptr) {
                return Status::invalid_argument(
                    ("srd weight table slot missing dense_codes: index " + std::to_string(index))
                        .c_str(),
                    __FILE__, __LINE__);
            }
            return Status::make_ok();
        }
    }
    return Status::invalid_argument(
        ("unsupported weight table format: index " + std::to_string(index)).c_str(),
        __FILE__, __LINE__);
}

}
