#pragma once

#include <shelf/core/memory/types.h>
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

}
