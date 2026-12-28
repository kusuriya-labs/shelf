#pragma once

#include <shelf/quantization/weight_format.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace shelf::quantization {

constexpr uint32_t kQuantBlockElements = 32;
constexpr uint32_t kFp8ScaleBlockN = 128;
constexpr uint32_t kFp8ScaleBlockK = 128;
constexpr uint32_t kMxfp4ScaleBlockK = 32;
constexpr uint32_t kMxfp4WeightsPerCode = 2;
constexpr uint32_t kInt8W32ScaleBlockK = 32;

enum class MetaCountMode : uint8_t {
    None = 0,
    PerBlock = 1,
    PerSuperBlock = 2,
    MatrixBlock = 3,
    PerRow = 4,
};

enum class MetaStorage : uint8_t {
    U8 = 0,
    F32 = 1,
    F16 = 2,
};

struct QuantMetaDesc {
    uint32_t element_bytes = 0;
    MetaCountMode count_mode = MetaCountMode::None;
    MetaStorage storage = MetaStorage::U8;
    uint32_t block_n = 1;
    uint32_t block_k = 0;
};

struct QuantFormatDesc {
    uint32_t block_elements = 0;
    uint32_t blocks_per_superblock = 1;
    uint32_t code_bytes_per_block = 0;
    QuantMetaDesc meta[4];
};

enum class QuantFormatId : uint8_t {
    None = 0,
    Bf16 = 1,
    Fp8Finegrained = 2,
    Mxfp4Finegrained = 3,
    Exl3Trellis = 4,
    Fp8PerChannel = 5,
    Int8W32 = 6,
    Srd = 7,
};

static_assert(static_cast<uint8_t>(QuantFormatId::None) == 0);
static_assert(static_cast<uint8_t>(QuantFormatId::Bf16) == 1);
static_assert(static_cast<uint8_t>(QuantFormatId::Fp8Finegrained) == 2);
static_assert(static_cast<uint8_t>(QuantFormatId::Mxfp4Finegrained) == 3);
static_assert(static_cast<uint8_t>(QuantFormatId::Exl3Trellis) == 4);
static_assert(static_cast<uint8_t>(QuantFormatId::Fp8PerChannel) == 5);
static_assert(static_cast<uint8_t>(QuantFormatId::Int8W32) == 6);
static_assert(static_cast<uint8_t>(QuantFormatId::Srd) == 7);

inline constexpr WeightFormat to_weight_format(QuantFormatId id) noexcept {
    switch (id) {
        case QuantFormatId::Bf16: return WeightFormat::Bf16;
        case QuantFormatId::Fp8Finegrained: return WeightFormat::Fp8Block128;
        case QuantFormatId::Fp8PerChannel: return WeightFormat::Fp8PerChannel;
        case QuantFormatId::Mxfp4Finegrained: return WeightFormat::Mxfp4G32;
        case QuantFormatId::Exl3Trellis: return WeightFormat::Exl3Mul24;
        case QuantFormatId::Int8W32: return WeightFormat::Int8W32;
        case QuantFormatId::Srd: return WeightFormat::Srd;
        case QuantFormatId::None: return WeightFormat::Bf16;
    }
    return WeightFormat::Bf16;
}

inline constexpr QuantFormatId to_quant_format_id(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::Bf16: return QuantFormatId::Bf16;
        case WeightFormat::Fp8Block128: return QuantFormatId::Fp8Finegrained;
        case WeightFormat::Fp8PerChannel: return QuantFormatId::Fp8PerChannel;
        case WeightFormat::Mxfp4G32: return QuantFormatId::Mxfp4Finegrained;
        case WeightFormat::Exl3Mul24: return QuantFormatId::Exl3Trellis;
        case WeightFormat::Int8W32: return QuantFormatId::Int8W32;
        case WeightFormat::Srd: return QuantFormatId::Srd;
    }
    return QuantFormatId::None;
}

inline constexpr QuantFormatDesc kBf16FormatDesc = {
    16, 1, 32,
    {
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
    },
};

inline constexpr QuantFormatDesc kFp8FinegrainedFormatDesc = {
    kFp8ScaleBlockK, 1, kFp8ScaleBlockK,
    {
        {4, MetaCountMode::MatrixBlock, MetaStorage::F32, kFp8ScaleBlockN, kFp8ScaleBlockK},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
    },
};

inline constexpr QuantFormatDesc kFp8PerChannelFormatDesc = {
    kFp8ScaleBlockK, 1, kFp8ScaleBlockK,
    {
        {4, MetaCountMode::PerRow, MetaStorage::F32, 1, 0},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
    },
};

inline constexpr QuantFormatDesc kMxfp4FinegrainedFormatDesc = {
    kMxfp4ScaleBlockK,
    1,
    kMxfp4ScaleBlockK / kMxfp4WeightsPerCode,
    {
        {1, MetaCountMode::PerBlock, MetaStorage::U8, 1, kMxfp4ScaleBlockK},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
    },
};

inline constexpr QuantFormatDesc kExl3TrellisFormatDesc = {
    128, 1, 0,
    {
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
    },
};

inline constexpr QuantFormatDesc kInt8W32FormatDesc = {
    kInt8W32ScaleBlockK, 1, kInt8W32ScaleBlockK,
    {
        {2, MetaCountMode::PerBlock, MetaStorage::F16, 1, kInt8W32ScaleBlockK},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
    },
};

inline constexpr QuantFormatDesc kSrdFormatDesc = {
    32, 1, 16,
    {
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
        {0, MetaCountMode::None, MetaStorage::U8},
    },
};

inline constexpr const QuantFormatDesc* quant_format_desc(QuantFormatId id) {
    switch (id) {
        case QuantFormatId::Bf16: return &kBf16FormatDesc;
        case QuantFormatId::Fp8Finegrained: return &kFp8FinegrainedFormatDesc;
        case QuantFormatId::Mxfp4Finegrained: return &kMxfp4FinegrainedFormatDesc;
        case QuantFormatId::Exl3Trellis: return &kExl3TrellisFormatDesc;
        case QuantFormatId::Fp8PerChannel: return &kFp8PerChannelFormatDesc;
        case QuantFormatId::Int8W32: return &kInt8W32FormatDesc;
        case QuantFormatId::Srd: return &kSrdFormatDesc;
        default: return nullptr;
    }
}

inline constexpr const QuantFormatDesc* quant_format_desc(WeightFormat fmt) {
    return quant_format_desc(to_quant_format_id(fmt));
}

inline uint64_t quant_num_blocks(uint64_t padded_k, const QuantFormatDesc& f) {
    return padded_k / f.block_elements;
}

inline uint64_t quant_num_superblocks(uint64_t padded_k, const QuantFormatDesc& f) {
    const uint64_t nb = quant_num_blocks(padded_k, f);
    return (nb + f.blocks_per_superblock - 1u) / f.blocks_per_superblock;
}

inline uint64_t quant_codes_bytes(uint64_t rows, uint64_t padded_k, const QuantFormatDesc& f) {
    return rows * quant_num_blocks(padded_k, f) * f.code_bytes_per_block;
}

inline uint64_t quant_metadata_count(
    uint64_t batch, uint64_t rows, uint64_t padded_k, const QuantFormatDesc& f, uint32_t idx) {
    const QuantMetaDesc& m = f.meta[idx];
    switch (m.count_mode) {
        case MetaCountMode::None:
            return 0;
        case MetaCountMode::PerBlock:
            return batch * rows * quant_num_blocks(padded_k, f);
        case MetaCountMode::PerSuperBlock:
            return batch * rows * quant_num_superblocks(padded_k, f);
        case MetaCountMode::PerRow:
            return batch * rows;
        case MetaCountMode::MatrixBlock: {
            const uint64_t bn = m.block_n != 0 ? m.block_n : 1;
            const uint64_t bk = m.block_k != 0 ? m.block_k : f.block_elements;
            return batch * ((rows + bn - 1u) / bn) * ((padded_k + bk - 1u) / bk);
        }
    }
    return 0;
}

inline uint64_t quant_metadata_bytes(
    uint64_t batch, uint64_t rows, uint64_t padded_k, const QuantFormatDesc& f, uint32_t idx) {
    const QuantMetaDesc& m = f.meta[idx];
    if (m.count_mode == MetaCountMode::None || m.element_bytes == 0) return 0;
    return quant_metadata_count(batch, rows, padded_k, f, idx) * m.element_bytes;
}

inline uint64_t quant_metadata_bytes(uint64_t rows, uint64_t padded_k, const QuantFormatDesc& f, uint32_t idx) {
    return quant_metadata_bytes(1, rows, padded_k, f, idx);
}

inline uint64_t quant_metadata1_bytes(uint64_t rows, uint64_t padded_k, const QuantFormatDesc& f) {
    return quant_metadata_bytes(rows, padded_k, f, 0);
}
inline uint64_t quant_metadata2_bytes(uint64_t rows, uint64_t padded_k, const QuantFormatDesc& f) {
    return quant_metadata_bytes(rows, padded_k, f, 1);
}
inline uint64_t quant_metadata3_bytes(uint64_t rows, uint64_t padded_k, const QuantFormatDesc& f) {
    return quant_metadata_bytes(rows, padded_k, f, 2);
}
inline uint64_t quant_metadata4_bytes(uint64_t rows, uint64_t padded_k, const QuantFormatDesc& f) {
    return quant_metadata_bytes(rows, padded_k, f, 3);
}

inline uint64_t quant_padded_k(uint64_t k, QuantFormatId id) {
    const QuantFormatDesc* f = quant_format_desc(id);
    if (f == nullptr || id == QuantFormatId::Bf16) return k;
    if (id == QuantFormatId::Exl3Trellis || id == QuantFormatId::Srd) return k;
    return ((k + f->block_elements - 1u) / f->block_elements) * f->block_elements;
}

inline uint64_t quant_padded_k(uint64_t k, WeightFormat fmt) {
    return quant_padded_k(k, to_quant_format_id(fmt));
}

inline uint64_t quant_element_count(const std::vector<int64_t>& shape) {
    uint64_t n = 1;
    for (int64_t d : shape) {
        n *= static_cast<uint64_t>(d);
    }
    return n;
}

inline uint64_t quant_row_count(const std::vector<int64_t>& shape) {
    if (shape.empty()) {
        return 1;
    }
    uint64_t rows = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
        rows *= static_cast<uint64_t>(shape[i]);
    }
    return rows;
}

}
