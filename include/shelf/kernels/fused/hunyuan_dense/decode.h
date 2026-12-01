#pragma once

#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>

namespace shelf::kernel {

struct HunyuanDecodeLayer {
    PlamoExl3ProjectionGroup qkv, o, gate_up, down;
    const bf16_t *input, *input_norm, *q_norm, *k_norm, *post_norm;
    bf16_t *residual, *output;
    const uint32_t *position, *slot;
    const double* inv_freq;
    state::PagedKVPoolBF16View kv;
    state::SequenceBlockTableDeviceView table;
    uint32_t layer;
    float eps, scale;
};

hipError_t launch_hunyuan_decode_layer(const HunyuanDecodeLayer&, hipStream_t);

}
