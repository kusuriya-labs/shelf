#pragma once
#include <shelf/quantization/exl3/exl3_int8.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/weights/matrix_weight.h>
#include <shelf/core/status.h>
#include <shelf/kernels/types/value_type.h>
#include <shelf/runtime/execution/execution_types.h>
#include <shelf/runtime/execution/row_bucket.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace shelf::runtime {

constexpr uint32_t kMaxIoSlots = 6;
constexpr uint32_t kNoWeight = 0xFFFFFFFFu;
constexpr uint32_t kNoParameter = 0xFFFFFFFFu;
constexpr uint32_t kNoWorkspace = 0xFFFFFFFFu;
constexpr std::size_t kRowBucketCount = 10;

enum class RmsNormWeightMode : uint8_t {
    ONE_PLUS = 0,
    DIRECT = 1,
    OFFSET_BF16 = 2,
    OFFSET_BF16_SMALL_GROUP = 3,
};

enum class SplitLayout : uint32_t {
    HALVES = 0,
    INTERLEAVED_HEADS = 1,
};

enum class PrimitiveStateKind : uint8_t {
    KV_CACHE = 0,
    GDN_CONV_STATE = 1,
    GDN_RECURRENCE_STATE = 2,
    PLE_CONV_STATE = 3,
    QSA_KEY_STATE = 4,
};

enum Exl3LayoutFlags : uint8_t {
    kExl3LayoutNone = 0u,
    kExl3LayoutLinearDense2b = 1u << 0u,
    kExl3LayoutSplit4 = 1u << 1u,
};

constexpr size_t kWeightPayloadBytes =
    sizeof(weights::Bf16PayloadView) > sizeof(weights::BlockQuantPayloadView)
        ? (sizeof(weights::Bf16PayloadView) > sizeof(weights::Exl3PayloadView)
               ? sizeof(weights::Bf16PayloadView)
               : sizeof(weights::Exl3PayloadView))
        : (sizeof(weights::BlockQuantPayloadView) > sizeof(weights::Exl3PayloadView)
               ? sizeof(weights::BlockQuantPayloadView)
               : sizeof(weights::Exl3PayloadView));

union WeightPayloadView {
    uint8_t zero_bytes[kWeightPayloadBytes]{};
    weights::Bf16PayloadView bf16;
    weights::BlockQuantPayloadView block;
    weights::Exl3PayloadView exl3;
};

struct WeightSlot {
    quantization::WeightFormat format = quantization::WeightFormat::Bf16;
    quantization::ComputePolicy compute = quantization::ComputePolicy::Default;
    weights::ResidencyKind residency = weights::ResidencyKind::DeviceVram;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t k_padded = 0;
    uint32_t experts = 1;
    uint32_t output_col_offset = 0;
    uint32_t output_col_total = 0;
    uint32_t vocab_offset = 0;
    bool vocab_sharded = false;
    bool prefill_w8a8 = false;
    uint8_t exl3_layout_flags = kExl3LayoutNone;
    ValueDType payload_dtype = ValueDType::BF16;
    WeightPayloadView payload{};

#if defined(__HIPCC__)
    __host__ __device__
#endif
    bool has_exl3_linear_dense2b() const noexcept {
        return (exl3_layout_flags & kExl3LayoutLinearDense2b) != 0u;
    }

#if defined(__HIPCC__)
    __host__ __device__
#endif
    bool has_exl3_split4() const noexcept {
        return (exl3_layout_flags & kExl3LayoutSplit4) != 0u;
    }

#if defined(__HIPCC__)
    __host__ __device__
#endif
    const ::shelf::quantization::exl3::RateBlock* exl3_rate_blocks() const noexcept {
        return format == quantization::WeightFormat::Exl3Mul24
            ? static_cast<const ::shelf::quantization::exl3::RateBlock*>(payload.exl3.rate_blocks)
            : nullptr;
    }
};

static_assert(std::is_trivially_copyable_v<WeightSlot>);

struct WeightTableView {
    const WeightSlot* slots = nullptr;
    size_t count = 0;
    WeightSlot at(size_t index) const {
        return slots != nullptr ? slots[index] : WeightSlot{};
    }
};

struct StaticParameterSlot {
    const void* device_ptr = nullptr;
    uint32_t elements = 0;
    ValueDType dtype = ValueDType::BF16;
};

struct StaticParameterTableView {
    const StaticParameterSlot* slots = nullptr;
    size_t count = 0;
};

struct LoweredPrimitives {
    std::vector<WeightSlot> weights;
    std::vector<StaticParameterSlot> parameters;
};

}
