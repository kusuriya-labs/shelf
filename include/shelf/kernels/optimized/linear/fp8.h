#pragma once

#include <shelf/kernels/optimized/linear/config.h>
#include <shelf/core/memory/types.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {

enum class Fp8FinegrainedGemmOutputDType : uint8_t {
    BF16,
    F32,
};

// FP8 E4M3 W8A8 WMMA GEMM for weights with a 128 (N) x 128 (K) FP32 scale tile.
// Weight codes are consumed in the gfx1201 FP8 WMMA fragment order (16 output
// rows x 64-K block, one contiguous 1 KiB block per wave, 32 bytes per lane;
// see shelf/quantization/fp8/fp8_frag.h), while the FP32 scales stay row-major
// [ceil(N/128)][Kp/128]. The activation E4M3 codes and per-row FP32 scales use
// the same fragment-order layout.
hipError_t launch_gemm_fp8_finegrained_w8a8_wmma(
    const Fp8FinegrainedGemmConfig& config,
    const uint8_t* weight_codes,
    const float* weight_scales,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t weight_scale_group = 128);

// Small-M split-K with an in-block LDS reduction. K is divided across the
// warps of one block (2, 4, 8 or 16 ways); each warp accumulates whole 128-K
// activation groups and the partial sums are added in split order. The kernel
// uses a 16-row tile and grid.y covers the remaining row tiles.
bool fp8_splitk_supported(uint32_t rows, uint32_t out_features, uint32_t k_padded);

hipError_t launch_gemm_fp8_finegrained_w8a8_splitk(
    uint32_t split_k,
    const uint8_t* weight_codes,
    const float* weight_scales,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t weight_scale_group = 128,
    uint32_t split_mb = 0u);

hipError_t launch_gemm_fp8_finegrained_w8a8_wmma_auto(
    const Fp8FinegrainedGemmConfig& config,
    const uint8_t* weight_codes,
    const float* weight_scales,
    const int8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream,
    uint32_t weight_scale_group = 128);

// MoE grouped W8A8 linear over rank-3 FP8 expert planes. Group g owns activation and
// output rows [base * 16, base * 16 + 16) where `base` is `group_row_base[g]` (or g when
// the table is compact), `group_rows[g]` bounds the live rows, and `group_expert[g]`
// selects the expert slice. The activation plane is the per-token per-128-K FP8 group
// form produced by ACTIVATION_QUANTIZE_FP8_FINEGRAINED. Weight scales stay the canonical
// 128x128 block grid; the codes are preshuffled into the gfx1201 FP8 fragment order.
hipError_t launch_gemm_fp8_finegrained_w8a8_grouped(
    const uint8_t* weight_codes,
    const float* weight_scales,
    const uint8_t* activation_codes,
    const float* activation_scales,
    void* output,
    Fp8FinegrainedGemmOutputDType output_dtype,
    uint32_t out_features,
    uint32_t k_padded,
    uint64_t codes_batch_stride_bytes,
    uint64_t scales_batch_stride_bytes,
    uint32_t weight_scale_stride_bytes,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    const uint32_t* group_expert,
    const uint32_t* group_rows,
    const uint32_t* group_row_base,
    const uint32_t* group_count,
    uint32_t group_capacity,
    hipStream_t stream);

hipError_t launch_gemm_fp8_finegrained_w8a8_qkv_bf16(
    const uint8_t* w0_codes,
    const float* w0_scales,
    uint32_t n0,
    uint32_t w0_scale_stride_bytes,
    bf16_t* out0,
    uint32_t out0_row_stride,
    const uint8_t* w1_codes,
    const float* w1_scales,
    uint32_t n1,
    uint32_t w1_scale_stride_bytes,
    bf16_t* out1,
    uint32_t out1_row_stride,
    const uint8_t* w2_codes,
    const float* w2_scales,
    uint32_t n2,
    uint32_t w2_scale_stride_bytes,
    bf16_t* out2,
    uint32_t out2_row_stride,
    const int8_t* activation_codes,
    const float* activation_scales,
    uint32_t rows,
    uint32_t k_padded,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    hipStream_t stream);

hipError_t launch_gemm_fp8_finegrained_w8a8_gate_up_swiglu_bf16(
    const uint8_t* gate_codes,
    const float* gate_scales,
    uint32_t gate_scale_stride_bytes,
    const uint8_t* up_codes,
    const float* up_scales,
    uint32_t up_scale_stride_bytes,
    const int8_t* activation_codes,
    const float* activation_scales,
    bf16_t* output,
    uint32_t rows,
    uint32_t out_features,
    uint32_t k_padded,
    uint32_t activation_code_stride_bytes,
    uint32_t activation_scale_stride_bytes,
    uint32_t output_row_stride,
    hipStream_t stream);

}  // namespace shelf::kernel
