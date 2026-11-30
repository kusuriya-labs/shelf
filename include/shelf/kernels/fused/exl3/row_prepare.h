#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

// Deterministic dense EXL3 row preparation: compute the row peak / squared sum,
// assign slots 0..count-1 in ascending row order to the first `cap` flagged rows,
// copy those rows to codes_f / scales_f, and re-round the remaining rows in place.
// The dense path uses it by default; SHELF_DISABLE_EXL3_ROW_FUSE=1 or
// SHELF_EXL3_ROW_FUSE=0 falls back to the three-kernel path.
hipError_t launch_exl3_mul24_rowscale_fused(
    int8_t* codes, const float* scales, float* rowscale, int32_t* slots, uint32_t* count,
    int8_t* codes_f, float* scales_f, uint32_t rows, uint32_t cap, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, float share,
    hipStream_t stream);

}  // namespace shelf::kernel
