#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/dflash2/batch.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {

constexpr uint32_t kDFlash2MaxTargetTaps = 8u;

hipError_t launch_dflash2_feature_concat(
    const bf16_t* const* taps,
    uint32_t tap_count,
    uint32_t tap_features,
    uint32_t rows,
    bf16_t* output,
    uint32_t output_row_stride,
    hipStream_t stream);

hipError_t launch_dflash2_feature_concat_gather(
    const bf16_t* const* taps,
    uint32_t tap_count,
    uint32_t tap_features,
    const uint32_t* src_rows,
    uint32_t rows,
    bf16_t* output,
    uint32_t output_row_stride,
    hipStream_t stream);

hipError_t launch_dflash2_compact_draft_hidden_bf16(
    const bf16_t* input,
    bf16_t* output,
    const DFlash2RequestDescriptor* requests,
    uint32_t request_count,
    uint32_t max_draft_rows,
    uint32_t hidden_size,
    hipStream_t stream);

}
