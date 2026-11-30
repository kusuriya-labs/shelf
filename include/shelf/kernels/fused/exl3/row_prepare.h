#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace shelf::kernel {

// `slots` entry that no row has published yet; launch_exl3_mul24_rotate_quantize writes it.
inline constexpr int32_t kExl3RowSlotPending = -2;

// One launch for the dense EXL3 row preparation: per-row peak / squared sum, flagged rows copied to
// the compact plane at slot = rank among the flagged rows (ascending row index, first `cap` rows
// only; the others get -1), all other rows re-rounded in place. The slot is independent of block
// scheduling order, so the result is deterministic. On entry `*count` must be 0 and every
// `slots[0..rows)` must be kExl3RowSlotPending (the dense path lets rotate_quantize's reset_count
// and reset_slots do it); on exit `*count` = min(flagged, cap). The dense path uses it by default;
// SHELF_DISABLE_EXL3_ROW_FUSE=1 or SHELF_EXL3_ROW_FUSE=0 falls back to the three-kernel chain.
hipError_t launch_exl3_mul24_rowscale_fused(
    int8_t* codes, const float* scales, float* rowscale, int32_t* slots, uint32_t* count,
    int8_t* codes_f, float* scales_f, uint32_t rows, uint32_t cap, uint32_t k,
    uint32_t code_row_stride_bytes, uint32_t scale_row_stride_bytes, float share,
    hipStream_t stream);

}  // namespace shelf::kernel
