#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/kv_types.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kMuseGlimmerGrid = 128u;
inline constexpr uint32_t kMuseGlimmerThreads = 256u;
inline constexpr uint32_t kMuseGlimmerMaxLayers = 64u;
inline constexpr uint32_t kMuseGlimmerMaxTaps = 8u;
inline constexpr uint8_t kMuseGlimmerNoTap = 0xFFu;
inline constexpr uint32_t kMuseGlimmerMaxVerifyRows = 64u;
inline constexpr uint32_t kMuseGlimmerHeadDim = 128u;
inline constexpr uint32_t kMuseGlimmerMaxHidden = 6656u;
inline constexpr uint32_t kMuseGlimmerMaxQuery = 4096u;
inline constexpr uint32_t kMuseGlimmerMaxKv = 1024u;
inline constexpr uint32_t kMuseGlimmerMaxInter = 19968u;
inline constexpr uint32_t kMuseGlimmerMaxSplits = 16u;
inline constexpr uint32_t kMuseGlimmerPartialFloats = 130u;
inline constexpr uint64_t kMuseGlimmerVerifyWorkspaceBytes = 32ull * 1024ull * 1024ull - 256ull;

enum MuseGlimmerProjection : uint32_t {
    MuseGlimmerQ = 0u,
    MuseGlimmerK = 1u,
    MuseGlimmerV = 2u,
    MuseGlimmerAttnGate = 3u,
    MuseGlimmerO = 4u,
    MuseGlimmerMlpGate = 5u,
    MuseGlimmerMlpUp = 6u,
    MuseGlimmerMlpDown = 7u,
};

enum MuseGlimmerNorm : uint32_t {
    MuseGlimmerInputNorm = 0u,
    MuseGlimmerPostAttnNorm = 1u,
    MuseGlimmerPreFfnNorm = 2u,
    MuseGlimmerPostFfnNorm = 3u,
};

struct alignas(16) MuseGlimmerVerifyLayerDesc {
    uint16_t weights[8];
    uint16_t params[4];
    uint8_t bits[8];
    uint8_t has_rope;
    uint8_t tap_slot;
    uint8_t is_swa_ring;
    uint8_t pad0;
    uint32_t sliding_window;
    uint32_t kv_layer_index;
    const double* rope_inv_freq;
};

struct alignas(16) MuseGlimmerVerifyArgs {
    const MuseGlimmerVerifyLayerDesc* layers;
    uint32_t layer_count;
    uint32_t rows;
    uint32_t hidden_size;
    uint32_t query_size;
    uint32_t kv_size;
    uint32_t intermediate_size;
    uint32_t grid_size;
    uint32_t stage_splits[4];
    KVCacheDType kv_dtype;
    uint32_t rotg4_k_bits;
    float rms_norm_eps;
    float post_norm_eps;
    float attn_scale;
    const runtime::WeightSlot* weights;
    const runtime::StaticParameterSlot* params;
    const bf16_t* input;
    uint32_t input_stride;
    bf16_t* output;
    uint32_t output_stride;
    bf16_t* tap_outputs[kMuseGlimmerMaxTaps];
    uint32_t tap_strides[kMuseGlimmerMaxTaps];
    const uint32_t* positions;
    const uint32_t* rope_positions;
    const uint32_t* slots;
    const uint32_t* tree_anc_offsets;
    const uint32_t* tree_anc_positions;
    uint32_t tree_committed_end;
    const uint32_t* tree_committed_end_rows;
    const uint32_t* has_tree_mask_dev;
    state::SequenceBlockTableDeviceView table;
    state::PagedKVPoolBF16View kv_bf16;
    state::PagedKVPoolFP8View kv_fp8;
    state::PagedKVPoolRotG4View kv_rotg4;
    uint32_t swa_ring_pages;
    state::PagedKVPoolBF16View swa_kv_bf16;
    state::PagedKVPoolFP8View swa_kv_fp8;
    state::PagedKVPoolRotG4View swa_kv_rotg4;
    void* workspace;
    uint64_t workspace_bytes;
    uint32_t* error_word;
};

uint32_t muse_glimmer_verify_grid_size(KVCacheDType kv_dtype, uint32_t rotg4_k_bits, bool wide_mt);

hipError_t launch_muse_glimmer_verify_mk(const MuseGlimmerVerifyArgs& args, hipStream_t stream);

}
