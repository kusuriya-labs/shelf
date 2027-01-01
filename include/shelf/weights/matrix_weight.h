#pragma once
#include <shelf/core/memory/tensor.h>
#include <shelf/quantization/quantization_types.h>
#include <shelf/quantization/weight_format.h>
#include <shelf/weights/tensor_partition.h>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace shelf::weights {

enum class ResidencyKind : uint8_t {
    DeviceVram = 0,
    PinnedHostUnified = 1,
    CpuHostOnly = 2,
};

struct Bf16PayloadView {
    const void* data;
    uint64_t bytes;
};

struct BlockQuantPayloadView {
    const void* codes;
    const void* scales;
    const void* row_ref;
    uint32_t codes_row_stride_bytes;
    uint32_t scale_row_stride_bytes;
    uint32_t storage_scale_stride_bytes;
    uint64_t codes_batch_stride_bytes;
    uint64_t scales_batch_stride_bytes;
    uint32_t weight_scale_group;
    bool preshuffled;
    bool row_ref_exact;
};

struct Exl3PayloadView {
    const void* codes;
    const void* suh;
    const void* svh;
    const void* marker;
    const void* rate_blocks;
    uint32_t codes_row_stride_bytes;
    uint64_t codes_batch_stride_bytes;
    uint64_t suh_batch_stride_bytes;
    uint64_t svh_batch_stride_bytes;
    uint64_t marker_batch_stride_bytes;
    uint32_t ka;
    bool half_rate;
    bool cpu_nmajor;
    uint32_t exl3_mod4_packed;
};

struct SrdPayloadView {
    const void* codes;
    const void* dense_codes;
    const void* scales;
    const void* su;
    const void* sv;
    const void* act_mu;
    const void* mean_bias;
    const void* row_perm;
    const void* tp_biased;
    uint32_t dense_rows;
    uint32_t had_k;
    uint32_t had_n;
    uint32_t dmode;
    uint32_t trellis_version;
    uint32_t base_bits;
    uint32_t mid_rows;
    uint32_t base_rows;
    bool two_pass_h128;
};

enum class MatrixEncoding : uint8_t {
    Bf16 = 0,
    Fp8Finegrained = 1,
    Mxfp4 = 3,
    Exl3 = 4,
    Fp8PerChannel = 5,
    Int8W32 = 6,
    Srd = 7,
};

inline constexpr quantization::WeightFormat to_weight_format(MatrixEncoding enc) noexcept {
    switch (enc) {
        case MatrixEncoding::Bf16: return quantization::WeightFormat::Bf16;
        case MatrixEncoding::Fp8Finegrained: return quantization::WeightFormat::Fp8Block128;
        case MatrixEncoding::Fp8PerChannel: return quantization::WeightFormat::Fp8PerChannel;
        case MatrixEncoding::Mxfp4: return quantization::WeightFormat::Mxfp4G32;
        case MatrixEncoding::Exl3: return quantization::WeightFormat::Exl3Mul24;
        case MatrixEncoding::Int8W32: return quantization::WeightFormat::Int8W32;
        case MatrixEncoding::Srd: return quantization::WeightFormat::Srd;
    }
    return quantization::WeightFormat::Bf16;
}

inline constexpr MatrixEncoding to_matrix_encoding(quantization::WeightFormat fmt) noexcept {
    switch (fmt) {
        case quantization::WeightFormat::Bf16: return MatrixEncoding::Bf16;
        case quantization::WeightFormat::Fp8Block128: return MatrixEncoding::Fp8Finegrained;
        case quantization::WeightFormat::Fp8PerChannel: return MatrixEncoding::Fp8PerChannel;
        case quantization::WeightFormat::Mxfp4G32: return MatrixEncoding::Mxfp4;
        case quantization::WeightFormat::Exl3Mul24: return MatrixEncoding::Exl3;
        case quantization::WeightFormat::Int8W32: return MatrixEncoding::Int8W32;
        case quantization::WeightFormat::Srd: return MatrixEncoding::Srd;
    }
    return MatrixEncoding::Bf16;
}

struct MatrixWeight {
    quantization::QuantSpecId quant_spec = quantization::QuantSpecId::BF16_V1;
    bool prefill_w8a8 = false;
    quantization::ComputeSpecId compute_spec = quantization::ComputeSpecId::BF16_F32_BF16;
    MatrixEncoding encoding = MatrixEncoding::Bf16;
    ResidencyKind residency = ResidencyKind::DeviceVram;
    gpu::Tensor bf16;
    bool host_resident = false;
    const void* host_payload = nullptr;
    const void* host_codes = nullptr;
    const void* host_scales = nullptr;
    const void* host_row_ref = nullptr;
    const void* host_exl3_suh = nullptr;
    const void* host_exl3_svh = nullptr;
    const void* host_exl3_marker = nullptr;
    gpu::Tensor codes;
    gpu::Tensor scales;
    gpu::Tensor row_ref;
    bool row_ref_exact = false;
    gpu::Tensor exl3_suh;
    gpu::Tensor exl3_svh;
    gpu::Tensor exl3_marker;
    gpu::Tensor exl3_rate_blocks;
    gpu::Tensor srd_dense_codes;
    gpu::Tensor srd_su;
    gpu::Tensor srd_sv;
    gpu::Tensor srd_act_mu;
    gpu::Tensor srd_mean_bias;
    gpu::Tensor srd_row_perm;
    gpu::Tensor srd_tp_biased;
    uint32_t exl3_ka = 0;
    bool exl3_half = false;
    uint32_t exl3_mod4_packed = 0;
    uint32_t srd_dense_rows = 0;
    uint32_t srd_had_k = 1;
    uint32_t srd_had_n = 1;
    uint32_t srd_dmode = 0;
    uint32_t srd_trellis_version = 0;
    uint32_t srd_base_bits = 4;
    uint32_t srd_mid_rows = 0;
    uint32_t srd_base_rows = 0;
    bool srd_two_pass_h128 = false;
    uint32_t experts = 1;
    uint64_t codes_batch_stride_bytes = 0;
    uint64_t scales_batch_stride_bytes = 0;
    uint64_t exl3_suh_batch_stride_bytes = 0;
    uint64_t exl3_svh_batch_stride_bytes = 0;
    uint64_t exl3_marker_batch_stride_bytes = 0;
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t k_padded = 0;
    uint32_t storage_scale_stride_bytes = 0;
    uint32_t codes_row_stride_bytes = 0;
    uint32_t scale_row_stride_bytes = 0;
    uint32_t weight_scale_group = 0;
    bool preshuffled = false;
    bool cpu_moe_nmajor = false;
    std::optional<TensorPartitionDesc> partition;

    quantization::WeightFormat format() const noexcept {
        return to_weight_format(encoding);
    }

    quantization::ComputePolicy compute_policy() const noexcept {
        return quantization::to_compute_policy(compute_spec);
    }

    ResidencyKind effective_residency() const noexcept {
        if (residency != ResidencyKind::DeviceVram) return residency;
        return host_resident ? ResidencyKind::PinnedHostUnified : ResidencyKind::DeviceVram;
    }
};

inline const void* matrix_payload(const MatrixWeight& w) noexcept {
    return w.host_resident ? w.host_payload : w.bf16.data();
}

inline quantization::QuantSpecId encoding_to_quant_spec(MatrixEncoding enc) noexcept {
    switch (enc) {
        case MatrixEncoding::Bf16: return quantization::QuantSpecId::BF16_V1;
        case MatrixEncoding::Fp8Finegrained: return quantization::QuantSpecId::FP8_FINEGRAINED_F32_V1;
        case MatrixEncoding::Mxfp4: return quantization::QuantSpecId::MXFP4_E8M0_G32_V1;
        case MatrixEncoding::Exl3: return quantization::QuantSpecId::EXL3_MUL24_INT8_V1;
        case MatrixEncoding::Fp8PerChannel: return quantization::QuantSpecId::FP8_PERTokenChannel_V1;
        case MatrixEncoding::Int8W32: return quantization::QuantSpecId::BF16_V1;
        case MatrixEncoding::Srd: return quantization::QuantSpecId::SRD_V1;
    }
    return quantization::QuantSpecId::BF16_V1;
}

inline quantization::ComputeSpecId encoding_to_compute_spec(MatrixEncoding enc) noexcept {
    switch (enc) {
        case MatrixEncoding::Bf16: return quantization::ComputeSpecId::BF16_F32_BF16;
        case MatrixEncoding::Fp8Finegrained: return quantization::ComputeSpecId::FP8_FINEGRAINED_W8A8_F32_BF16;
        case MatrixEncoding::Mxfp4: return quantization::ComputeSpecId::MXFP4_W4A8_F32_BF16;
        case MatrixEncoding::Exl3: return quantization::ComputeSpecId::EXL3_MUL24_INT8_W8A8_F32_BF16;
        case MatrixEncoding::Fp8PerChannel: return quantization::ComputeSpecId::FP8_PERTokenChannel_W8A8_F32_BF16;
        case MatrixEncoding::Int8W32: return quantization::ComputeSpecId::BF16_F32_BF16;
        case MatrixEncoding::Srd: return quantization::ComputeSpecId::SRD_INT8_W8A8_F32_BF16;
    }
    return quantization::ComputeSpecId::BF16_F32_BF16;
}

inline void apply_default_compute_spec(MatrixWeight& w) noexcept {
    w.quant_spec = encoding_to_quant_spec(w.encoding);
    w.compute_spec = encoding_to_compute_spec(w.encoding);
}

inline MatrixEncoding quant_spec_to_encoding(quantization::QuantSpecId id) noexcept {
    switch (id) {
        case quantization::QuantSpecId::BF16_V1: return MatrixEncoding::Bf16;
        case quantization::QuantSpecId::FP8_FINEGRAINED_F32_V1: return MatrixEncoding::Fp8Finegrained;
        case quantization::QuantSpecId::FP8_PERTokenChannel_V1: return MatrixEncoding::Fp8PerChannel;
        case quantization::QuantSpecId::MXFP4_E8M0_G32_V1: return MatrixEncoding::Mxfp4;
        case quantization::QuantSpecId::EXL3_MUL24_INT8_V1: return MatrixEncoding::Exl3;
        case quantization::QuantSpecId::SRD_V1: return MatrixEncoding::Srd;
    }
    return MatrixEncoding::Bf16;
}

struct Exl3LinearShape {
    std::size_t max_k = 0;
    std::size_t max_out_features = 0;
    std::size_t max_dense_bytes = 0;
    std::size_t max_int8_decode_accum_bytes = 0;

    bool present() const noexcept { return max_k != 0u; }
};

inline void note_exl3_int8_decode_accum(const MatrixWeight& w, Exl3LinearShape& shape) noexcept {
    if (w.encoding != MatrixEncoding::Exl3 ||
        w.quant_spec != quantization::QuantSpecId::EXL3_MUL24_INT8_V1) return;
    const std::size_t k = w.k_padded > w.cols ? w.k_padded : w.cols;
    std::size_t splits = k / 1024u;
    if (splits < 1u) splits = 1u;
    if (splits > 16u) splits = 16u;
    const std::size_t bytes = 16u * splits * static_cast<std::size_t>(w.rows) * sizeof(float);
    if (bytes > shape.max_int8_decode_accum_bytes) shape.max_int8_decode_accum_bytes = bytes;
}

inline void note_exl3_linear(const MatrixWeight& w, Exl3LinearShape& shape) noexcept {
    if (w.encoding == MatrixEncoding::Srd) {
        const std::size_t k = w.k_padded > w.cols ? w.k_padded : w.cols;
        if (k > shape.max_k) shape.max_k = k;
        if (w.rows > shape.max_out_features) shape.max_out_features = w.rows;
        const std::size_t dense = k * static_cast<std::size_t>(w.rows);
        if (dense > shape.max_dense_bytes) shape.max_dense_bytes = dense;
        return;
    }
    if (w.encoding != MatrixEncoding::Exl3) return;
    note_exl3_int8_decode_accum(w, shape);
    const std::size_t k = w.k_padded > w.cols ? w.k_padded : w.cols;
    if (k > shape.max_k) shape.max_k = k;
    if (w.rows > shape.max_out_features) shape.max_out_features = w.rows;
    const std::size_t dense = k * static_cast<std::size_t>(w.rows) * 2u;
    if (dense > shape.max_dense_bytes) shape.max_dense_bytes = dense;
}

}
