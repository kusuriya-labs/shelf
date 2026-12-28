#pragma once

#include <shelf/weights/matrix_weight.h>
#include <shelf/quantization/quant_spec.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/runtime/execution/kernel_id.h>

#include <cstdint>

namespace shelf::runtime {

struct ResolvedLinearQuantContract {
    KernelId linear_kernel = KernelId::LINEAR_BF16;
    quantization::ActivationFormat activation_format = quantization::ActivationFormat::Bf16;
    bool requires_activation_quant = false;
    quantization::ActivationQuantSpec activation{};
    uint32_t activation_k_alignment = 32u;
    KernelId activation_kernel = KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED;
};

inline Result<ResolvedLinearQuantContract> resolve_linear_quant_contract(
    quantization::WeightFormat format, quantization::ComputePolicy compute) {
    using quantization::ActivationFormat;
    using quantization::ComputePolicy;
    using quantization::WeightFormat;

    if (!quantization::is_valid_weight_format(format)) {
        return Status::invalid_argument("unknown linear weight format", __FILE__, __LINE__);
    }
    const ComputePolicy resolved_compute = quantization::resolve_compute_policy(format, compute);
    if (!quantization::is_compute_policy_compatible(format, resolved_compute)) {
        return Status::invalid_argument(
            "linear weight format and compute policy mismatch", __FILE__, __LINE__);
    }

    ResolvedLinearQuantContract contract;
    switch (format) {
        case WeightFormat::Bf16:
            contract.linear_kernel = KernelId::LINEAR_BF16;
            contract.activation_format = ActivationFormat::Bf16;
            contract.requires_activation_quant = false;
            return contract;
        case WeightFormat::Fp8Block128:
            contract.linear_kernel = KernelId::LINEAR_FP8_FINEGRAINED;
            contract.activation_format = ActivationFormat::Fp8Block128;
            contract.requires_activation_quant = true;
            contract.activation = quantization::kFp8FinegrainedActivationQuantSpec;
            contract.activation_k_alignment = 128u;
            contract.activation_kernel = KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED;
            return contract;
        case WeightFormat::Fp8PerChannel:
            contract.linear_kernel = KernelId::LINEAR_FP8_PTPC;
            contract.activation_format = ActivationFormat::Fp8PerToken;
            contract.requires_activation_quant = true;
            contract.activation = quantization::kFp8FinegrainedActivationQuantSpec;
            contract.activation.group_k = 0;
            contract.activation_k_alignment = 32u;
            contract.activation_kernel = KernelId::ACTIVATION_QUANTIZE_FP8_PERTOKEN;
            return contract;
        case WeightFormat::Mxfp4G32:
            contract.linear_kernel = KernelId::LINEAR_MXFP4_W4A8;
            contract.activation_format = ActivationFormat::Mxfp4RowRef;
            contract.requires_activation_quant = true;
            contract.activation = quantization::kFp8FinegrainedActivationQuantSpec;
            contract.activation_k_alignment = 64u;
            contract.activation_kernel = KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF;
            return contract;
        case WeightFormat::Exl3Mul24:
            contract.linear_kernel = KernelId::LINEAR_EXL3_INT8;
            contract.activation_format = ActivationFormat::Exl3RotatedInt8;
            contract.requires_activation_quant = false;
            contract.activation_k_alignment = 128u;
            return contract;
        case WeightFormat::Int8W32:
            contract.linear_kernel = KernelId::LINEAR_INT8_W32;
            contract.activation_format = ActivationFormat::Bf16;
            contract.requires_activation_quant = false;
            contract.activation_k_alignment = 32u;
            return contract;
        case WeightFormat::Srd:
            contract.linear_kernel = KernelId::LINEAR_SRD;
            contract.activation_format = ActivationFormat::SrdRotatedInt8;
            contract.requires_activation_quant = false;
            contract.activation_k_alignment = 32u;
            return contract;
    }
    return Status::invalid_argument("unknown linear weight format", __FILE__, __LINE__);
}

inline uint32_t activation_k_padded_for(uint32_t alignment, uint32_t k) noexcept {
    return (k + alignment - 1u) & ~(alignment - 1u);
}

inline bool activation_quant_matches(
    const quantization::ActivationQuantSpec& left,
    const quantization::ActivationQuantSpec& right) noexcept {
    return left.codes_dtype == right.codes_dtype && left.group_k == right.group_k &&
           left.scale_dtype == right.scale_dtype;
}

}
