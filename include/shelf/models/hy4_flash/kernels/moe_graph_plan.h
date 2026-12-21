#pragma once

#include <shelf/models/hy4_flash/state/types.h>
#include <hip/hip_runtime.h>
#include <cstddef>

namespace shelf::hy4 {
hipError_t plan_expert_prefill(int *histogram, Hy4ExpertBatch *batches, int *sizes, int cap, hipStream_t stream);

hipError_t shelf_hy4_expert_prefill(const uint16_t *latent, const Hy4ExpertProjection *matrices,
                                    const Hy4Route *routes, const int *count, int capacity, int intermediate,
                                    int8_t *codes0, float *scales0, int8_t *codes1, float *scales1,
                                    uint16_t *output, hipStream_t stream, const Hy4ExpertBatch *batches,
                                    const int *num_batches, int cap, bool nmajor = false);
}
