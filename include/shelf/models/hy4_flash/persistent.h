#pragma once

#include <shelf/models/hy4_flash/linear.h>

namespace shelf::hy4 {

struct alignas(16) Hy4PersistentWork {
    Hy4Route routes[16];
    unsigned arrived[12][32];
    alignas(16) int8_t codes[17][1536];
    float scales[17][12];
    uint16_t values[16][1536];
};

struct Hy4SharedExpert {
    Hy4ExpertProjection gate, up, down;
};

hipError_t persistent_experts(const uint16_t *input, const uint16_t *latent, const Hy4ExpertProjection *experts,
                              Hy4SharedExpert shared, Hy4PersistentWork *work, uint16_t *routed_output,
                              uint16_t *shared_output, hipStream_t stream);

}
