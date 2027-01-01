#pragma once

#include <shelf/core/memory/types.h>

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

enum class SrdOutputDType : uint8_t {
    BF16,
    F32,
};

enum class SrdInputMode : uint8_t {
    Direct = 0,
    Swiglu = 1,
    AttnGate = 2,
    GdnNormGate = 3,
    RmsNorm = 4,
};

struct SrdLinearParams {
    const void* input;
    const void* codes;
    const void* dense_codes;
    const uint16_t* scales;
    const uint16_t* su;
    const uint16_t* sv;
    const float* act_mu = nullptr;
    const float* mean_bias = nullptr;
    const int32_t* row_perm;
    const int32_t* tp_biased;
    void* output;
    int8_t* x_q_scratch;
    float* scale_a_scratch;
    float* tmp_accum_scratch;
    int8_t* wshuf_scratch = nullptr;
    uint64_t wshuf_scratch_bytes = 0u;
    uint32_t* gemmd_ctl_scratch = nullptr;
    uint64_t gemmd_ctl_scratch_bytes = 0u;
    uint64_t gemmd_ctl_reserved_bytes = 0u;
    const void* swiglu_up = nullptr;
    uint32_t swiglu_up_row_stride = 0u;
    bool swiglu_bf16_intermediate = false;
    SrdInputMode input_mode = SrdInputMode::Direct;
    const uint16_t* gdn_norm_weight = nullptr;
    float gdn_norm_eps = 1e-6f;
    void* residual_output = nullptr;
    const void* residual_add_input = nullptr;
    void* norm_output = nullptr;
    const int32_t* swiglu_gate_perm = nullptr;
    const int32_t* swiglu_up_perm = nullptr;
    const int32_t* gdn_z_perm = nullptr;
    bool skip_input_quant = false;
    uint32_t rows;
    uint32_t out_features;
    uint32_t in_features;
    uint32_t dense_rows;
    uint32_t had_k;
    uint32_t had_n;
    uint32_t dmode;
    uint32_t trellis_version = 0u;
    uint32_t trellis_base_bits = 4u;
    uint32_t trellis_mid_rows = 0u;
    uint32_t trellis_base_rows = 0u;
    bool two_pass_h128 = false;
    uint32_t input_row_stride;
    uint32_t output_row_stride;
    SrdOutputDType output_dtype;
};

struct SrdMultiNormPlane {
    const uint16_t* su = nullptr;
    const float* act_mu = nullptr;
    uint32_t had_k = 128u;
    int8_t* x_q = nullptr;
    float* scale_a = nullptr;
};

struct SrdMultiNormParams {
    const void* input_a = nullptr;
    const void* input_b = nullptr;
    const int32_t* b_row_perm = nullptr;
    void* residual_output = nullptr;
    const uint16_t* post_norm_weight = nullptr;
    float post_eps = 1e-6f;
    const uint16_t* norm_weight = nullptr;
    void* norm_output = nullptr;
    float eps = 1e-6f;
    uint32_t a_row_stride = 0u;
    uint32_t b_row_stride = 0u;
    uint32_t residual_row_stride = 0u;
    uint32_t norm_out_row_stride = 0u;
    uint32_t rows = 0u;
    uint32_t features = 0u;
    SrdMultiNormPlane planes[3]{};
    uint32_t plane_count = 0u;
    uint32_t* reset_ctl = nullptr;
    uint32_t reset_ctl_words = 0u;
};

struct SrdM1MultiProj {
    const void* codes = nullptr;
    const void* dense_codes = nullptr;
    const uint16_t* scales = nullptr;
    const uint16_t* su = nullptr;
    const uint16_t* sv = nullptr;
    const float* act_mu = nullptr;
    const float* mean_bias = nullptr;
    const int32_t* row_perm = nullptr;
    void* output = nullptr;
    uint32_t out_features = 0u;
    uint32_t dense_rows = 0u;
    uint32_t had_k = 128u;
    uint32_t had_n = 16u;
    SrdOutputDType output_dtype = SrdOutputDType::BF16;
};

struct SrdM1MultiParams {
    const void* input_a = nullptr;
    const void* input_b = nullptr;
    void* residual_output = nullptr;
    const uint16_t* norm_weight = nullptr;
    void* norm_output = nullptr;
    float eps = 1e-6f;
    const int32_t* tp_biased = nullptr;
    uint32_t in_features = 0u;
    uint32_t dmode = 0u;
    SrdM1MultiProj projs[3]{};
    uint32_t proj_count = 0u;
};

struct SrdtV3MultiProj {
    const void* codes = nullptr;
    const uint16_t* scales = nullptr;
    const uint16_t* sv = nullptr;
    const float* mean_bias = nullptr;
    const int32_t* row_perm = nullptr;
    void* output = nullptr;
    uint32_t out_features = 0u;
    uint32_t dense_rows = 0u;
    uint32_t mid_rows = 0u;
    uint32_t base_rows = 0u;
    uint32_t had_n = 32u;
    uint32_t output_row_stride = 0u;
    SrdOutputDType output_dtype = SrdOutputDType::BF16;
};

struct SrdtV3DecodeMultiParams {
    const int8_t* x_q = nullptr;
    const float* scale_a = nullptr;
    const int32_t* tp_biased = nullptr;
    uint32_t rows = 0u;
    uint32_t in_features = 0u;
    uint32_t base_bits = 4u;
    SrdtV3MultiProj projs[4]{};
    uint32_t proj_count = 0u;
};

hipError_t launch_linear_srd(const SrdLinearParams& params, hipStream_t stream);
hipError_t launch_srd_input_rotate_quant(const SrdLinearParams& params, hipStream_t stream);
hipError_t launch_srd_norm_rotate_quant_multi(const SrdMultiNormParams& params, hipStream_t stream);
hipError_t launch_srd_norm_decode_m1_multi(const SrdM1MultiParams& params, hipStream_t stream);
hipError_t launch_srdt_v3_decode_multi(const SrdtV3DecodeMultiParams& params, hipStream_t stream);
uint32_t srd_launch_count(const SrdLinearParams& params);

}
