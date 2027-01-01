#pragma once

#include <shelf/core/status.h>
#include <shelf/quantization/exl3/exl3.h>
#include <shelf/quantization/srd/srd.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/quantization/quant_format.h>
#include <shelf/quantization/manifest/quantized_manifest.h>

#include <cstdint>

namespace shelf::quantization::manifest {

static_assert(shelf::quantization::kQuantBlockElements == 32);

inline Result<shelf::quantization::ResolvedQuantSpec> resolve_quant_spec(
    const QuantizedManifest& manifest,
    const QuantizedTensorMetadata& tensor)
{
    using shelf::quantization::QuantDescriptor;
    using shelf::quantization::QuantLayout;
    using shelf::quantization::QuantSpecId;
    using shelf::quantization::ResolvedQuantSpec;
    using shelf::quantization::StorageDType;

    if (manifest.format != kQuantizedSafetensorsFormat) {
        return Status::invalid_argument("quantized manifest format mismatch", __FILE__, __LINE__);
    }
    if (manifest.format_version < kQuantizedSafetensorsMinFormatVersion ||
        manifest.format_version > kQuantizedSafetensorsFormatVersion) {
        return Status::invalid_argument("quantized manifest format_version mismatch", __FILE__, __LINE__);
    }

    if (tensor.logical_shape.empty()) {
        return Status::invalid_argument("quantized tensor logical_shape is empty", __FILE__, __LINE__);
    }
    for (const int64_t d : tensor.logical_shape) {
        if (d <= 0) {
            return Status::invalid_argument(
                "quantized tensor logical_shape has non-positive dim", __FILE__, __LINE__);
        }
    }
    const uint64_t logical_k = static_cast<uint64_t>(tensor.logical_shape.back());

    ResolvedQuantSpec resolved;
    QuantDescriptor& d = resolved.descriptor;

    if (tensor.encoding == QuantizedEncoding::Bf16) {
        if (!tensor.data) {
            return Status::invalid_argument("bf16 quantized tensor missing data ref", __FILE__, __LINE__);
        }
        if (tensor.codes || tensor.metadata1) {
            return Status::invalid_argument(
                "bf16 quantized tensor must not carry codes or scales", __FILE__, __LINE__);
        }
        if (tensor.data->dtype != "BF16") {
            return Status::invalid_argument(
                "bf16 quantized tensor data dtype is not BF16", __FILE__, __LINE__);
        }
        if (tensor.k_padded != logical_k) {
            return Status::invalid_argument(
                "bf16 quantized tensor k_padded does not match logical k", __FILE__, __LINE__);
        }
        d.group_size = 0;
        d.block_size = 0;
        d.storage_type = StorageDType::BF16;
        d.scale_type = StorageDType::NONE;
        d.weight_layout = QuantLayout::BF16_V1;
        d.scale_layout = QuantLayout::NONE;
        resolved.spec_id = QuantSpecId::BF16_V1;
        return resolved;
    }

    if (tensor.encoding == QuantizedEncoding::Fp8) {
        if (!tensor.codes) {
            return Status::invalid_argument("quantized tensor missing codes ref", __FILE__, __LINE__);
        }
        if (!tensor.metadata1) {
            return Status::invalid_argument("quantized tensor missing scales ref", __FILE__, __LINE__);
        }
        if (tensor.data) {
            return Status::invalid_argument(
                "quantized tensor must not carry data ref", __FILE__, __LINE__);
        }
        if (!tensor.layout.empty() && tensor.layout != kFp8LayoutName) {
            return Status::invalid_argument("fp8 block128 layout mismatch", __FILE__, __LINE__);
        }
        if (tensor.codes->dtype != "U8") {
            return Status::invalid_argument(
                "quantized tensor codes dtype mismatch", __FILE__, __LINE__);
        }
        if (tensor.metadata1->dtype != "F32") {
            return Status::invalid_argument(
                "fp8 block128 scales dtype is not F32", __FILE__, __LINE__);
        }
        if (tensor.k_padded < logical_k ||
            (tensor.k_padded % shelf::quantization::kFp8ScaleBlockK) != 0) {
            return Status::invalid_argument("quantized tensor k_padded invalid", __FILE__, __LINE__);
        }
        d.group_size = shelf::quantization::kFp8ScaleBlockK;
        d.block_size = shelf::quantization::kFp8ScaleBlockK;
        d.storage_type = StorageDType::U8;
        d.scale_type = StorageDType::FP32;
        d.weight_layout = QuantLayout::FP8_E4M3_BLOCK128_V1;
        d.scale_layout = QuantLayout::FP8_SCALE_F32_N128K128_V1;
        resolved.spec_id = QuantSpecId::FP8_FINEGRAINED_F32_V1;
        return resolved;
    }

    if (tensor.encoding == QuantizedEncoding::Fp8PerChannel) {
        if (!tensor.codes || !tensor.metadata1)
            return Status::invalid_argument(
                "fp8 per-channel tensor needs codes and scales", __FILE__, __LINE__);
        if (tensor.data)
            return Status::invalid_argument(
                "fp8 per-channel tensor must not carry data", __FILE__, __LINE__);
        if (!tensor.layout.empty() && tensor.layout != kFp8PerChannelLayoutName)
            return Status::invalid_argument(
                "fp8 per-channel layout mismatch", __FILE__, __LINE__);
        if (tensor.codes->dtype != "U8" || tensor.metadata1->dtype != "F32")
            return Status::invalid_argument(
                "fp8 per-channel dtype mismatch", __FILE__, __LINE__);
        if (tensor.k_padded != logical_k)
            return Status::invalid_argument(
                "fp8 per-channel k_padded must equal logical k", __FILE__, __LINE__);
        d.group_size = 0;
        d.block_size = 0;
        d.storage_type = StorageDType::U8;
        d.scale_type = StorageDType::FP32;
        d.weight_layout = QuantLayout::FP8_E4M3_ROW_MAJOR_V1;
        d.scale_layout = QuantLayout::FP8_SCALE_F32_PER_N_V1;
        resolved.spec_id = QuantSpecId::FP8_PERTokenChannel_V1;
        return resolved;
    }

    if (tensor.encoding == QuantizedEncoding::Mxfp4) {
        if (!tensor.codes) {
            return Status::invalid_argument("mxfp4 quantized tensor missing codes ref", __FILE__, __LINE__);
        }
        if (!tensor.metadata1) {
            return Status::invalid_argument(
                "mxfp4 quantized tensor missing scale ref", __FILE__, __LINE__);
        }
        if (tensor.data) {
            return Status::invalid_argument(
                "mxfp4 quantized tensor must not carry data ref", __FILE__, __LINE__);
        }
        if (!tensor.layout.empty() && tensor.layout != kMxfp4LayoutName) {
            return Status::invalid_argument("mxfp4 layout mismatch", __FILE__, __LINE__);
        }
        if (tensor.codes->dtype != "U8") {
            return Status::invalid_argument(
                "mxfp4 quantized tensor codes dtype mismatch", __FILE__, __LINE__);
        }
        if (tensor.metadata1->dtype != "E8M0") {
            return Status::invalid_argument(
                "mxfp4 quantized tensor scales dtype is not E8M0", __FILE__, __LINE__);
        }
        if (tensor.k_padded < logical_k ||
            (tensor.k_padded % shelf::quantization::kMxfp4ScaleBlockK) != 0) {
            return Status::invalid_argument(
                "mxfp4 quantized tensor k_padded invalid", __FILE__, __LINE__);
        }
        d.group_size = shelf::quantization::kMxfp4ScaleBlockK;
        d.block_size = shelf::quantization::kMxfp4ScaleBlockK;
        d.storage_type = StorageDType::U8;
        d.scale_type = StorageDType::U8;
        d.weight_layout = QuantLayout::MXFP4_E2M1_BLOCK32_V1;
        d.scale_layout = QuantLayout::MXFP4_SCALE_E8M0_PER_ROW_BLOCK32_V1;
        resolved.spec_id = QuantSpecId::MXFP4_E8M0_G32_V1;
        return resolved;
    }

    if (tensor.encoding == QuantizedEncoding::Int8W32) {
        if (!tensor.codes) {
            return Status::invalid_argument("int8_w32 quantized tensor missing codes ref", __FILE__, __LINE__);
        }
        if (!tensor.metadata1) {
            return Status::invalid_argument("int8_w32 quantized tensor missing scale ref", __FILE__, __LINE__);
        }
        if (tensor.data) {
            return Status::invalid_argument("int8_w32 quantized tensor must not carry data ref", __FILE__, __LINE__);
        }
        if (!tensor.layout.empty() && tensor.layout != kInt8W32LayoutName) {
            return Status::invalid_argument("int8_w32 layout mismatch", __FILE__, __LINE__);
        }
        if (tensor.codes->dtype != "I8") {
            return Status::invalid_argument("int8_w32 quantized tensor codes dtype mismatch", __FILE__, __LINE__);
        }
        if (tensor.metadata1->dtype != "FP16") {
            return Status::invalid_argument("int8_w32 quantized tensor scales dtype is not FP16", __FILE__, __LINE__);
        }
        if (tensor.k_padded != logical_k ||
            (logical_k % shelf::quantization::kInt8W32ScaleBlockK) != 0) {
            return Status::invalid_argument("int8_w32 quantized tensor k_padded invalid", __FILE__, __LINE__);
        }
        d.group_size = shelf::quantization::kInt8W32ScaleBlockK;
        d.block_size = shelf::quantization::kInt8W32ScaleBlockK;
        d.storage_type = StorageDType::I8;
        d.scale_type = StorageDType::FP16;
        d.weight_layout = QuantLayout::INT8_W32_ROW_MAJOR_V1;
        d.scale_layout = QuantLayout::INT8_W32_SCALE_FP16_PER_ROW_BLOCK32_V1;
        resolved.spec_id = QuantSpecId::BF16_V1;
        return resolved;
    }

    if (tensor.encoding == QuantizedEncoding::Exl3) {
        if (!tensor.codes || !tensor.suh || !tensor.svh || !tensor.marker) {
            return Status::invalid_argument(
                "exl3 quantized tensor is missing a payload ref", __FILE__, __LINE__);
        }
        if (tensor.data || tensor.scale_block_n != 0 || tensor.scale_block_k != 0) {
            return Status::invalid_argument(
                "exl3 quantized tensor must not carry data or a scale block", __FILE__,
                __LINE__);
        }
        if (!tensor.layout.empty() && tensor.layout != kExl3LayoutName) {
            return Status::invalid_argument("exl3 layout mismatch", __FILE__, __LINE__);
        }
        if (tensor.codes->dtype != "U8" || tensor.suh->dtype != "FP16" ||
            tensor.svh->dtype != "FP16" || tensor.marker->dtype != "I32") {
            return Status::invalid_argument("exl3 payload dtype mismatch", __FILE__, __LINE__);
        }
        if (tensor.k_padded != logical_k ||
            (logical_k % shelf::quantization::exl3::kHadamardBlock) != 0u) {
            return Status::invalid_argument("exl3 k_padded invalid", __FILE__, __LINE__);
        }
        if (tensor.logical_shape.size() < 2) {
            return Status::invalid_argument("exl3 tensor must be a matrix", __FILE__, __LINE__);
        }
        const uint64_t n =
            static_cast<uint64_t>(tensor.logical_shape[tensor.logical_shape.size() - 2]);
        if ((n % shelf::quantization::exl3::kHadamardBlock) != 0u) {
            return Status::invalid_argument("exl3 N is not a multiple of 128", __FILE__,
                                            __LINE__);
        }
        d.group_size = 0;
        d.block_size = 0;
        d.storage_type = StorageDType::U8;
        d.scale_type = StorageDType::FP16;
        d.weight_layout = QuantLayout::EXL3_TRELLIS_V1;
        d.scale_layout = QuantLayout::NONE;
        resolved.spec_id = QuantSpecId::EXL3_MUL24_INT8_V1;
        return resolved;
    }

    if (tensor.encoding == QuantizedEncoding::Srd) {
        if (!tensor.marker) {
            return Status::invalid_argument("srd quantized tensor missing codebook ref", __FILE__, __LINE__);
        }
        if (tensor.data) {
            return Status::invalid_argument("srd quantized tensor must not carry data ref", __FILE__, __LINE__);
        }
        const bool is_v3 = tensor.srd_trellis_version == 3u;
        if (!tensor.layout.empty() &&
            ((is_v3 && tensor.layout != kSrdtV3LayoutName) ||
             (!is_v3 && tensor.layout != kSrdLayoutName))) {
            return Status::invalid_argument("srd layout mismatch", __FILE__, __LINE__);
        }
        if (tensor.logical_shape.size() != 2) {
            return Status::invalid_argument("srd tensor must be 2D matrix", __FILE__, __LINE__);
        }
        const uint64_t n = static_cast<uint64_t>(tensor.logical_shape[0]);
        const uint32_t tile_n = is_v3 ? shelf::quantization::srd::kSrdtV3TileN
                                      : shelf::quantization::srd::kSrdTileN;
        if (tensor.k_padded != logical_k ||
            (logical_k % shelf::quantization::srd::kSrdBlockWeights) != 0u ||
            (n % tile_n) != 0u) {
            return Status::invalid_argument("srd tensor shape alignment invalid", __FILE__, __LINE__);
        }
        if (!shelf::quantization::srd::srd_valid_had_k(tensor.srd_had_k) ||
            !shelf::quantization::srd::srd_valid_had_n(tensor.srd_had_n) ||
            tensor.srd_dmode > 1u ||
            (logical_k % tensor.srd_had_k) != 0u ||
            (n % tensor.srd_had_n) != 0u ||
            tensor.srd_dense_rows > n ||
            (tensor.srd_dense_rows % tile_n) != 0u) {
            return Status::invalid_argument("srd tensor parameters invalid", __FILE__, __LINE__);
        }
        if (is_v3) {
            if ((tensor.srd_base_bits != 3u && tensor.srd_base_bits != 4u) ||
                (tensor.srd_mid_rows % tile_n) != 0u ||
                (tensor.srd_base_rows % tile_n) != 0u ||
                static_cast<uint64_t>(tensor.srd_dense_rows) +
                    static_cast<uint64_t>(tensor.srd_mid_rows) +
                    static_cast<uint64_t>(tensor.srd_base_rows) != n ||
                !tensor.codes || !tensor.metadata1) {
                return Status::invalid_argument("srdt_v3 quantized tensor parameters invalid", __FILE__, __LINE__);
            }
        } else {
            const uint64_t n_srd = n - tensor.srd_dense_rows;
            if (n_srd > 0u && (!tensor.codes || !tensor.metadata1)) {
                return Status::invalid_argument("srd quantized tensor missing payload or scales", __FILE__, __LINE__);
            }
            if (tensor.srd_dense_rows > 0u && (!tensor.metadata2 || !tensor.metadata3)) {
                return Status::invalid_argument("srd quantized tensor missing dense rows or dense scales", __FILE__, __LINE__);
            }
        }
        d.group_size = shelf::quantization::srd::kSrdBlockWeights;
        d.block_size = shelf::quantization::srd::kSrdBlockWeights;
        d.storage_type = StorageDType::U8;
        d.scale_type = StorageDType::FP16;
        d.weight_layout = QuantLayout::SRD_V1;
        d.scale_layout = QuantLayout::NONE;
        resolved.spec_id = QuantSpecId::SRD_V1;
        return resolved;
    }

    return Status::invalid_argument("unsupported quantized tensor encoding", __FILE__, __LINE__);
}

inline Status validate_quantized_manifest_contract(const QuantizedManifest& manifest) {
    if (manifest.format != kQuantizedSafetensorsFormat) {
        return Status::invalid_argument("quantized manifest format mismatch", __FILE__, __LINE__);
    }
    if (manifest.format_version < kQuantizedSafetensorsMinFormatVersion ||
        manifest.format_version > kQuantizedSafetensorsFormatVersion) {
        return Status::invalid_argument("quantized manifest format_version mismatch", __FILE__, __LINE__);
    }
    if (manifest.tensors.empty()) {
        return Status::invalid_argument("quantized manifest has no tensors", __FILE__, __LINE__);
    }
    for (const auto& kv : manifest.tensors) {
        auto r = resolve_quant_spec(manifest, kv.second);
        if (!r.ok()) {
            return r.status();
        }
    }
    return Status::make_ok();
}

}
