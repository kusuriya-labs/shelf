#include <shelf/quantization/quant_spec.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/runtime/execution/linear_quant_contract.h>

#include <cstdint>
#include <cstdio>
#include <string>

namespace rt = shelf::runtime;
namespace quant = shelf::quantization;

namespace {

int passed = 0;
int failed = 0;

void check(bool condition, const std::string& message) {
    if (condition) {
        ++passed;
    } else {
        ++failed;
        std::printf("FAIL: %s\n", message.c_str());
    }
}

void expect_quantized(
    quant::WeightFormat format,
    quant::ComputePolicy compute,
    rt::KernelId expected_kernel,
    uint32_t expected_alignment,
    rt::KernelId expected_activation_kernel,
    const std::string& tag) {
    auto resolved = rt::resolve_linear_quant_contract(format, compute);
    check(resolved.ok(), tag + ": contract resolves");
    if (!resolved.ok()) return;
    const rt::ResolvedLinearQuantContract& c = resolved.value();
    check(c.linear_kernel == expected_kernel, tag + ": linear kernel");
    check(c.requires_activation_quant, tag + ": activation quant required");
    check(c.activation.codes_dtype == quant::QuantScalarType::FP8E4M3,
          tag + ": activation codes are E4M3");
    check(c.activation.group_k == 128u,
          tag + ": activation scale group is per-token-group 128");
    check(c.activation.scale_dtype == quant::QuantScalarType::F32,
          tag + ": activation scale dtype");
    check(c.activation_k_alignment == expected_alignment, tag + ": activation k alignment");
    check(quant::validate_activation_quant_spec(c.activation).ok(),
          tag + ": activation spec validates");
    check(c.activation_kernel == expected_activation_kernel,
          tag + ": activation plane producer");
}

void expect_error(
    quant::WeightFormat format,
    quant::ComputePolicy compute,
    const std::string& text,
    const std::string& tag) {
    auto resolved = rt::resolve_linear_quant_contract(format, compute);
    check(!resolved.ok(), tag + ": rejected");
    if (resolved.ok()) return;
    check(resolved.status().code() == shelf::Status::Code::invalid_argument,
          tag + ": invalid argument status");
    check(resolved.status().message().find(text) != std::string::npos,
          tag + ": message keeps '" + text + "'");
}

}

int main() {
    {
        auto resolved = rt::resolve_linear_quant_contract(
            quant::WeightFormat::Bf16, quant::ComputePolicy::Bf16AccumF32);
        check(resolved.ok(), "bf16: contract resolves");
        if (resolved.ok())
            check(!resolved.value().requires_activation_quant,
                  "bf16: no activation quant");
    }

    expect_quantized(
        quant::WeightFormat::Fp8Block128,
        quant::ComputePolicy::W8A8AccumF32,
        rt::KernelId::LINEAR_FP8_FINEGRAINED, 128u,
        rt::KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED, "fp8");

    expect_quantized(
        quant::WeightFormat::Mxfp4G32,
        quant::ComputePolicy::W4A8AccumF32,
        rt::KernelId::LINEAR_MXFP4_W4A8, 64u,
        rt::KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF, "mxfp4");

    {
        auto resolved = rt::resolve_linear_quant_contract(
            quant::WeightFormat::Exl3Mul24,
            quant::ComputePolicy::Int8AccumI32);
        check(resolved.ok(), "exl3 int8: contract resolves");
        if (resolved.ok()) {
            const rt::ResolvedLinearQuantContract& c = resolved.value();
            check(c.linear_kernel == rt::KernelId::LINEAR_EXL3_INT8, "exl3 int8: linear kernel");
            check(!c.requires_activation_quant, "exl3 int8: quantizes inside the kernel");
            check(c.activation_k_alignment == 128u, "exl3 int8: activation alignment");
        }
    }
    {
        auto resolved = rt::resolve_linear_quant_contract(
            quant::WeightFormat::Srd,
            quant::ComputePolicy::Int8AccumI32);
        check(resolved.ok(), "srd: contract resolves");
        if (resolved.ok()) {
            const rt::ResolvedLinearQuantContract& c = resolved.value();
            check(c.linear_kernel == rt::KernelId::LINEAR_SRD, "srd: linear kernel");
            check(!c.requires_activation_quant, "srd: quantizes inside the kernel");
            check(c.activation_k_alignment == 32u, "srd: activation alignment");
        }
    }
    expect_error(
        quant::WeightFormat::Srd,
        quant::ComputePolicy::Bf16AccumF32,
        "linear weight format and compute policy mismatch", "srd bf16 spec");
    expect_error(
        quant::WeightFormat::Exl3Mul24,
        quant::ComputePolicy::Bf16AccumF32,
        "linear weight format and compute policy mismatch", "exl3 bf16 spec");

    expect_error(
        quant::WeightFormat::Mxfp4G32,
        quant::ComputePolicy::W8A8AccumF32,
        "linear weight format and compute policy mismatch", "mxfp4 fp8 spec");
    expect_error(
        quant::WeightFormat::Mxfp4G32,
        quant::ComputePolicy::Bf16AccumF32,
        "linear weight format and compute policy mismatch", "mxfp4 bf16 spec");

    expect_error(
        quant::WeightFormat::Fp8Block128,
        quant::ComputePolicy::Bf16AccumF32,
        "linear weight format and compute policy mismatch", "fp8 bf16 spec");
    expect_error(
        quant::WeightFormat::Bf16,
        quant::ComputePolicy::W8A8AccumF32,
        "linear weight format and compute policy mismatch", "bf16 fp8 spec");

    expect_error(
        static_cast<quant::WeightFormat>(7u), quant::ComputePolicy::W8A8AccumF32,
        "unknown linear weight format", "unknown format fp8 spec");

    expect_error(
        static_cast<quant::WeightFormat>(99u), quant::ComputePolicy::Default,
        "unknown linear weight format", "unknown format default spec");

    check(rt::activation_k_padded_for(32u, 2500u) == 2528u, "pad 32: 2500 -> 2528");
    check(rt::activation_k_padded_for(128u, 2500u) == 2560u, "pad 128: 2500 -> 2560");
    check(rt::activation_k_padded_for(128u, 2560u) == 2560u, "pad 128: 2560 -> 2560");
    check(rt::activation_k_padded_for(32u, 0u) == 0u, "pad 32: 0 -> 0");

    check(rt::activation_quant_matches(
              quant::kFp8FinegrainedActivationQuantSpec, quant::kFp8FinegrainedActivationQuantSpec),
          "e4m3 spec matches itself");
    {
        quant::ActivationQuantSpec grouped = quant::kFp8FinegrainedActivationQuantSpec;
        grouped.group_k = 64u;
        check(!rt::activation_quant_matches(quant::kFp8FinegrainedActivationQuantSpec, grouped),
              "e4m3 spec does not match a differently grouped spec");
    }

    std::printf("test_linear_quant_contract: passed=%d failed=%d\n", passed, failed);
    return failed == 0 ? 0 : 1;
}
