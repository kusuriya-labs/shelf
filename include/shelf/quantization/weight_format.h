#pragma once

#include <cstdint>

namespace shelf::quantization {

enum class WeightFormat : uint8_t {
    Bf16 = 0,
    Fp8Block128 = 1,
    Fp8PerChannel = 2,
    Mxfp4G32 = 3,
    Exl3Mul24 = 4,
    Int8W32 = 5,
    Srd = 6,
};

enum class ActivationFormat : uint8_t {
    Bf16 = 0,
    Fp8Block128 = 1,
    Fp8PerToken = 2,
    Mxfp4RowRef = 3,
    Exl3RotatedInt8 = 4,
    SrdRotatedInt8 = 5,
};

enum class ComputePolicy : uint8_t {
    Default = 0,
    Bf16AccumF32 = 1,
    W8A8AccumF32 = 2,
    W4A8AccumF32 = 3,
    Int8AccumI32 = 4,
};

struct FormatTraits {
    WeightFormat format;
    ActivationFormat required_activation;
    ComputePolicy default_compute;
    uint32_t k_alignment;
    uint32_t n_alignment;
    bool supports_tp_row_slice;
    bool supports_tp_col_slice;
    bool supports_rank3_experts;
    bool supports_cpu_moe_repack;
};

inline constexpr FormatTraits kFormatTraitsTable[7] = {
    {WeightFormat::Bf16, ActivationFormat::Bf16, ComputePolicy::Bf16AccumF32, 1u, 1u, true, true, true, false},
    {WeightFormat::Fp8Block128, ActivationFormat::Fp8Block128, ComputePolicy::W8A8AccumF32, 128u, 128u, true, true, true, false},
    {WeightFormat::Fp8PerChannel, ActivationFormat::Fp8PerToken, ComputePolicy::W8A8AccumF32, 128u, 1u, true, false, false, false},
    {WeightFormat::Mxfp4G32, ActivationFormat::Mxfp4RowRef, ComputePolicy::W4A8AccumF32, 64u, 16u, true, true, true, false},
    {WeightFormat::Exl3Mul24, ActivationFormat::Exl3RotatedInt8, ComputePolicy::Int8AccumI32, 128u, 128u, true, true, true, true},
    {WeightFormat::Int8W32, ActivationFormat::Bf16, ComputePolicy::Bf16AccumF32, 32u, 1u, true, true, false, false},
    {WeightFormat::Srd, ActivationFormat::SrdRotatedInt8, ComputePolicy::Int8AccumI32, 32u, 16u, false, false, false, false},
};

inline constexpr bool is_valid_weight_format(WeightFormat fmt) noexcept {
    return static_cast<uint8_t>(fmt) < 7u;
}

inline constexpr const FormatTraits& format_traits(WeightFormat fmt) noexcept {
    const uint8_t idx = static_cast<uint8_t>(fmt);
    return kFormatTraitsTable[idx < 7u ? idx : 0u];
}

inline constexpr ComputePolicy resolve_compute_policy(
    WeightFormat fmt, ComputePolicy requested) noexcept {
    return requested == ComputePolicy::Default ? format_traits(fmt).default_compute : requested;
}

inline constexpr bool is_compute_policy_compatible(
    WeightFormat fmt, ComputePolicy policy) noexcept {
    if (!is_valid_weight_format(fmt)) return false;
    const ComputePolicy resolved = resolve_compute_policy(fmt, policy);
    return resolved == format_traits(fmt).default_compute;
}

inline constexpr const char* weight_format_name(WeightFormat fmt) noexcept {
    switch (fmt) {
        case WeightFormat::Bf16: return "bf16";
        case WeightFormat::Fp8Block128: return "fp8_block128";
        case WeightFormat::Fp8PerChannel: return "fp8_per_channel";
        case WeightFormat::Mxfp4G32: return "mxfp4_g32";
        case WeightFormat::Exl3Mul24: return "exl3_mul24";
        case WeightFormat::Int8W32: return "int8_w32";
        case WeightFormat::Srd: return "srd";
    }
    return "unknown";
}

}
