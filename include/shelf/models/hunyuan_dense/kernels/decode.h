#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/optimized/linear/exl3_family/mul24/projection.h>
#include <shelf/runtime/execution/weight_table.h>
#include <hip/hip_runtime.h>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kHunyuanMaxLayers = 40u;
inline constexpr uint32_t kHunyuanMaxTaps = 8u;
inline constexpr uint32_t kHunyuanVerifyMaxRows = 128u;
inline constexpr uint32_t kHunyuanMegakernelWorkspaceBytes = 512u * 1024u;

enum HunyuanProjection : uint32_t {
    HunyuanQ = 0u,
    HunyuanK = 1u,
    HunyuanV = 2u,
    HunyuanO = 3u,
    HunyuanGate = 4u,
    HunyuanUp = 5u,
    HunyuanDown = 6u,
};

enum HunyuanNorm : uint32_t {
    HunyuanInputNorm = 0u,
    HunyuanQNorm = 1u,
    HunyuanKNorm = 2u,
    HunyuanPostNorm = 3u,
};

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

struct HunyuanLayerDesc {
    uint16_t weights[7];
    uint16_t params[4];
    uint16_t pad;
};

struct HunyuanMegakernelArgs {
    HunyuanLayerDesc layers[kHunyuanMaxLayers];
    uint32_t layer_count;
    uint32_t hidden_size;
    uint32_t grid_size;
    uint32_t kv_is_fp8;
    float eps;
    float scale;
    const runtime::WeightSlot* weights;
    const runtime::StaticParameterSlot* params;
    const double* inv_freq;
    const bf16_t* input;
    bf16_t* output;
    const uint32_t* positions;
    const uint32_t* slots;
    state::SequenceBlockTableDeviceView table;
    state::PagedKVPoolBF16View kv_bf16;
    state::PagedKVPoolFP8View kv_fp8;
    void* workspace;
    uint32_t* error_word;
};

struct HunyuanQkRopeNormKvArgs {
    const bf16_t* q_in;
    const bf16_t* k_in;
    const bf16_t* v_in;
    bf16_t* q_out;
    const bf16_t* q_norm;
    const bf16_t* k_norm;
    const double* inv_freq;
    const uint32_t* positions;
    const uint32_t* slots;
    state::SequenceBlockTableDeviceView table;
    state::PagedKVPoolBF16View kv_bf16;
    state::PagedKVPoolFP8View kv_fp8;
    uint32_t rows;
    uint32_t q_heads;
    uint32_t kv_heads;
    uint32_t q_in_stride;
    uint32_t k_in_stride;
    uint32_t v_in_stride;
    uint32_t q_out_stride;
    uint32_t layer;
    uint32_t kv_is_fp8;
    uint32_t mode;  // 0 = fused Q+K+V, 1 = KV only, 2 = Q only
    float eps;
};

struct HunyuanVerifyMegakernelArgs {
    HunyuanLayerDesc layers[kHunyuanMaxLayers];
    int8_t layer_tap_index[kHunyuanMaxLayers];
    bf16_t* tap_outputs[kHunyuanMaxTaps];
    uint32_t layer_count;
    uint32_t hidden_size;
    uint32_t rows;
    uint32_t grid_size;
    uint32_t kv_is_fp8;
    uint32_t tap_count;
    float eps;
    float scale;
    const runtime::WeightSlot* weights;
    const runtime::StaticParameterSlot* params;
    const double* inv_freq;
    const bf16_t* input;
    bf16_t* output;
    const uint32_t* positions;
    const uint32_t* slots;
    state::SequenceBlockTableDeviceView table;
    state::PagedKVPoolBF16View kv_bf16;
    state::PagedKVPoolFP8View kv_fp8;
    void* workspace;
    uint32_t* error_word;
};

hipError_t launch_hunyuan_decode_layer(const HunyuanDecodeLayer&, hipStream_t);

uint32_t hunyuan_megakernel_grid_size(uint32_t hidden_size, bool kv_is_fp8);
hipError_t launch_hunyuan_megakernel(const HunyuanMegakernelArgs&, hipStream_t);
uint32_t hunyuan_verify_megakernel_grid_size(uint32_t hidden_size, uint32_t rows, bool kv_is_fp8);
size_t hunyuan_verify_megakernel_workspace_bytes(uint32_t hidden_size, uint32_t rows);
hipError_t launch_hunyuan_verify_megakernel(const HunyuanVerifyMegakernelArgs&, hipStream_t);
hipError_t launch_hunyuan_qk_rope_norm_kv_append(const HunyuanQkRopeNormKvArgs&, hipStream_t);

}
