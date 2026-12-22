#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/execution/weight_table.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kGdnDenseGrid = 128u;
inline constexpr uint32_t kGdnDenseThreads = 256u;
inline constexpr uint32_t kGdnDenseMaxLayers = 64u;
inline constexpr uint32_t kGdnDenseMaxHidden = 5120u;
inline constexpr uint32_t kGdnDenseMaxInter = 17408u;
inline constexpr uint32_t kGdnDenseMaxGdnKeyHeads = 16u;
inline constexpr uint32_t kGdnDenseMaxGdnValHeads = 48u;
inline constexpr uint32_t kGdnDenseGdnHeadDim = 128u;
inline constexpr uint32_t kGdnDenseMaxQHeads = 32u;
inline constexpr uint32_t kGdnDenseMaxKvHeads = 8u;
inline constexpr uint32_t kGdnDenseHeadDim = 256u;
inline constexpr uint32_t kGdnDenseRotaryDim = 64u;
inline constexpr uint32_t kGdnDenseMaxTaps = 8u;
inline constexpr uint8_t kGdnDenseNoTap = 0xFFu;
inline constexpr uint32_t kGdnDenseVerifyTileM = 16u;
inline constexpr uint32_t kGdnDenseVerifyMaxM = 64u;
inline constexpr uint32_t kGdnDensePartialFloats = 258u;
inline constexpr uint32_t kGdnDenseMaxHiddenBlocks = kGdnDenseMaxHidden / 128u;

struct alignas(64) GdnDenseCtrl {
    uint64_t arrival;
    uint64_t flag;
    float rope_cos[32];
    float rope_sin[32];
    float norm_partials[kGdnDenseMaxHiddenBlocks];
};

struct alignas(64) GdnDenseVerifyCtrl {
    float rope_cos[kGdnDenseVerifyMaxM][32];
    float rope_sin[kGdnDenseVerifyMaxM][32];
    float norm_partials[kGdnDenseVerifyMaxM][kGdnDenseMaxHiddenBlocks];
    uint32_t run_count;
    uint32_t run_begin[kGdnDenseVerifyMaxM];
    uint32_t run_len[kGdnDenseVerifyMaxM];
    uint32_t run_slot[kGdnDenseVerifyMaxM];
    uint32_t attn_splits;
    uint32_t attn_run_q_tiles[kGdnDenseVerifyMaxM];
    uint32_t attn_run_tile_off[kGdnDenseVerifyMaxM];
    uint32_t attn_total_tasks;
};

inline constexpr size_t kGdnDenseOffHiddenA = 0u;
inline constexpr size_t kGdnDenseOffHiddenB = 12u * 1024u;
inline constexpr size_t kGdnDenseOffNormed = 24u * 1024u;
inline constexpr size_t kGdnDenseOffSublayer = 36u * 1024u;
inline constexpr size_t kGdnDenseOffQCodes = 48u * 1024u;
inline constexpr size_t kGdnDenseOffQScales = 88u * 1024u;
inline constexpr size_t kGdnDenseOffUnion = 92u * 1024u;

inline constexpr size_t kGdnDenseOffGdnQkv = kGdnDenseOffUnion;
inline constexpr size_t kGdnDenseOffGdnZ = kGdnDenseOffGdnQkv + 20u * 1024u;
inline constexpr size_t kGdnDenseOffGdnAB = kGdnDenseOffGdnZ + 12u * 1024u;
inline constexpr size_t kGdnDenseOffGdnAct = kGdnDenseOffGdnAB + 256u;
inline constexpr size_t kGdnDenseOffGdnNq = kGdnDenseOffGdnAct + 20u * 1024u;
inline constexpr size_t kGdnDenseOffGdnNk = kGdnDenseOffGdnNq + 8u * 1024u;
inline constexpr size_t kGdnDenseOffGdnRec = kGdnDenseOffGdnNk + 8u * 1024u;
inline constexpr size_t kGdnDenseOffGdnGated = kGdnDenseOffGdnRec + 24u * 1024u;

inline constexpr size_t kGdnDenseOffAttnQproj = kGdnDenseOffUnion;
inline constexpr size_t kGdnDenseOffAttnKRaw = kGdnDenseOffAttnQproj + 24u * 1024u;
inline constexpr size_t kGdnDenseOffAttnVRaw = kGdnDenseOffAttnKRaw + 4u * 1024u;
inline constexpr size_t kGdnDenseOffAttnQRot = kGdnDenseOffAttnVRaw + 4u * 1024u;
inline constexpr size_t kGdnDenseOffAttnKRot = kGdnDenseOffAttnQRot + 16u * 1024u;
inline constexpr size_t kGdnDenseOffAttnOut = kGdnDenseOffAttnKRot + 4u * 1024u;
inline constexpr size_t kGdnDenseOffAttnGated = kGdnDenseOffAttnOut + 32u * 1024u;

inline constexpr size_t kGdnDenseOffFfnGate = kGdnDenseOffUnion;
inline constexpr size_t kGdnDenseOffFfnUp = kGdnDenseOffFfnGate + 36u * 1024u;
inline constexpr size_t kGdnDenseOffFfnSwiglu = kGdnDenseOffFfnUp + 36u * 1024u;

inline constexpr size_t kGdnDenseOffAttnPartials = 256u * 1024u;
inline constexpr size_t kGdnDenseOffYprime = 1344u * 1024u;
inline constexpr size_t kGdnDenseDecodeScratchBytes = kGdnDenseOffYprime + 1152u * 1024u;

static_assert(kGdnDenseOffGdnGated + 12u * 1024u <= kGdnDenseOffAttnPartials);
static_assert(kGdnDenseOffAttnGated + 16u * 1024u <= kGdnDenseOffAttnPartials);
static_assert(kGdnDenseOffFfnSwiglu + 36u * 1024u <= kGdnDenseOffAttnPartials);
static_assert(kGdnDenseOffAttnPartials +
                  static_cast<size_t>(kGdnDenseGrid) * 8u * kGdnDensePartialFloats * sizeof(float) <=
              kGdnDenseOffYprime);
static_assert(kGdnDenseDecodeScratchBytes - kGdnDenseOffYprime >=
              2ull * 8ull * kGdnDenseMaxInter * sizeof(float));

inline constexpr size_t kGdnDenseVerifyOffHiddenA = 0u;
inline constexpr size_t kGdnDenseVerifyOffHiddenB =
    kGdnDenseVerifyOffHiddenA + static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseMaxHidden * sizeof(bf16_t);
inline constexpr size_t kGdnDenseVerifyOffNormed =
    kGdnDenseVerifyOffHiddenB + static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseMaxHidden * sizeof(bf16_t);
inline constexpr size_t kGdnDenseVerifyOffSublayer =
    kGdnDenseVerifyOffNormed + static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseMaxHidden * sizeof(bf16_t);
inline constexpr size_t kGdnDenseVerifyOffQCodes =
    kGdnDenseVerifyOffSublayer + static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseMaxHidden * sizeof(bf16_t);
inline constexpr size_t kGdnDenseVerifyQMaxChunksPerRow = 160u;
inline constexpr size_t kGdnDenseVerifyOffQScales =
    kGdnDenseVerifyOffQCodes + static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseVerifyQMaxChunksPerRow * 128u;
inline constexpr size_t kGdnDenseVerifyOffUnion =
    ((kGdnDenseVerifyOffQScales +
      static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseVerifyQMaxChunksPerRow * sizeof(float) + 255u) &
     ~size_t{255u});

inline constexpr size_t kGdnDenseVerifyGdnTokStride = 108u * 1024u;
inline constexpr size_t kGdnDenseVerifyGdnOffQkv = 0u;
inline constexpr size_t kGdnDenseVerifyGdnOffZ = 20u * 1024u;
inline constexpr size_t kGdnDenseVerifyGdnOffAB = 32u * 1024u;
inline constexpr size_t kGdnDenseVerifyGdnOffAct = 32u * 1024u + 256u;
inline constexpr size_t kGdnDenseVerifyGdnOffNq = 52u * 1024u + 256u;
inline constexpr size_t kGdnDenseVerifyGdnOffNk = 60u * 1024u + 256u;
inline constexpr size_t kGdnDenseVerifyGdnOffRec = 68u * 1024u + 256u;
inline constexpr size_t kGdnDenseVerifyGdnOffGated = 92u * 1024u + 256u;

inline constexpr size_t kGdnDenseVerifyAttnTokStride = 104u * 1024u;
inline constexpr size_t kGdnDenseVerifyAttnOffQproj = 0u;
inline constexpr size_t kGdnDenseVerifyAttnOffKRaw = 24u * 1024u;
inline constexpr size_t kGdnDenseVerifyAttnOffVRaw = 28u * 1024u;
inline constexpr size_t kGdnDenseVerifyAttnOffQRot = 32u * 1024u;
inline constexpr size_t kGdnDenseVerifyAttnOffKRot = 48u * 1024u;
inline constexpr size_t kGdnDenseVerifyAttnOffOut = 52u * 1024u;
inline constexpr size_t kGdnDenseVerifyAttnOffGated = 84u * 1024u;

inline constexpr size_t kGdnDenseVerifyOffFfnGate = kGdnDenseVerifyOffUnion;
inline constexpr size_t kGdnDenseVerifyOffFfnUp =
    kGdnDenseVerifyOffFfnGate + static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseMaxInter * sizeof(bf16_t);
inline constexpr size_t kGdnDenseVerifyOffFfnSwiglu =
    kGdnDenseVerifyOffFfnUp + static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseMaxInter * sizeof(bf16_t);

inline constexpr size_t kGdnDenseVerifyOffAttnPartials =
    kGdnDenseVerifyOffUnion + static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseVerifyGdnTokStride;
inline constexpr size_t kGdnDenseVerifyOffAttnQRotF16 =
    kGdnDenseVerifyOffAttnPartials +
    static_cast<size_t>(kGdnDenseGrid) * 16u * kGdnDensePartialFloats * sizeof(float);
inline constexpr size_t kGdnDenseVerifyOffYprime =
    ((kGdnDenseVerifyOffAttnQRotF16 +
      static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseMaxQHeads * kGdnDenseHeadDim * sizeof(uint16_t) +
      255u) &
     ~size_t{255u});
inline constexpr size_t kGdnDenseVerifyYprimeBytes = 8ull * 1024ull * 1024ull;
inline constexpr size_t kGdnDenseVerifyScratchBytes =
    kGdnDenseVerifyOffYprime + kGdnDenseVerifyYprimeBytes;

static_assert(kGdnDenseVerifyGdnOffGated + 12u * 1024u <= kGdnDenseVerifyGdnTokStride);
static_assert(kGdnDenseVerifyAttnOffGated + 16u * 1024u <= kGdnDenseVerifyAttnTokStride);
static_assert(kGdnDenseVerifyAttnTokStride <= kGdnDenseVerifyGdnTokStride);
static_assert(kGdnDenseVerifyOffFfnSwiglu +
                  static_cast<size_t>(kGdnDenseVerifyMaxM) * kGdnDenseMaxInter * sizeof(bf16_t) <=
              kGdnDenseVerifyOffAttnPartials);

struct GdnDenseLayerDesc {
    uint8_t is_gdn = 0u;
    uint8_t tap_index = kGdnDenseNoTap;
    uint16_t reserved = 0u;
    uint32_t state_index = 0u;

    uint32_t p_input_norm = runtime::kNoParameter;
    uint32_t p_post_norm = runtime::kNoParameter;

    uint32_t w_attn0 = runtime::kNoWeight;
    uint32_t w_attn1 = runtime::kNoWeight;
    uint32_t w_attn2 = runtime::kNoWeight;
    uint32_t w_attn3 = runtime::kNoWeight;
    uint32_t w_attn4 = runtime::kNoWeight;

    uint32_t p_attn0 = runtime::kNoParameter;
    uint32_t p_attn1 = runtime::kNoParameter;
    uint32_t p_attn2 = runtime::kNoParameter;
    uint32_t p_attn3 = runtime::kNoParameter;

    uint32_t w_mlp_gate = runtime::kNoWeight;
    uint32_t w_mlp_up = runtime::kNoWeight;
    uint32_t w_mlp_down = runtime::kNoWeight;
};

struct GdnDenseMegakernelArgs {
    const GdnDenseLayerDesc* layers = nullptr;
    uint32_t layer_count = 0u;
    uint32_t hidden_size = 0u;
    uint32_t intermediate_size = 0u;
    uint32_t gdn_key_heads = 0u;
    uint32_t gdn_val_heads = 0u;
    uint32_t q_heads = 0u;
    uint32_t kv_heads = 0u;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    uint32_t rope_has_inv_freq = 0u;

    uint32_t w_embed = runtime::kNoWeight;
    const runtime::WeightSlot* weights = nullptr;
    const runtime::StaticParameterSlot* params = nullptr;
    const int32_t* token_ids = nullptr;
    bf16_t* final_hidden_out = nullptr;
    bf16_t* tap_outputs[kGdnDenseMaxTaps]{};

    const uint32_t* positions = nullptr;
    const uint32_t* rope_positions = nullptr;
    const double* rope_inv_freq = nullptr;
    const uint32_t* slots = nullptr;
    state::SequenceBlockTableDeviceView table{};

    KVCacheDType kv_dtype = KVCacheDType::BF16;
    state::PagedKVPoolBF16View kv_bf16{};
    state::PagedKVPoolFP8View kv_fp8{};

    const uint8_t* k_rotg4_pool = nullptr;
    const uint8_t* v_rotg4_pool = nullptr;
    uint8_t* k_rotg4_pool_mut = nullptr;
    uint8_t* v_rotg4_pool_mut = nullptr;
    const uint8_t* k_rotg4_host_pool = nullptr;
    const uint8_t* v_rotg4_host_pool = nullptr;
    uint8_t* k_rotg4_host_pool_mut = nullptr;
    uint8_t* v_rotg4_host_pool_mut = nullptr;
    const uint32_t* rotg4_host_page_epoch = nullptr;
    const uint16_t* k_rotg4_sink_pool = nullptr;
    const uint16_t* v_rotg4_sink_pool = nullptr;
    uint16_t* k_rotg4_sink_pool_mut = nullptr;
    uint16_t* v_rotg4_sink_pool_mut = nullptr;
    const uint32_t* rotg4_page_sink_ids = nullptr;
    uint32_t rotg4_sink_slots = 0u;
    uint32_t rotg4_sink_slot_tokens = 0u;
    uint32_t rotg4_num_pages = 0u;
    uint32_t rotg4_vram_num_pages = 0u;
    uint32_t rotg4_host_num_pages = 0u;
    uint32_t rotg4_page_tokens = 0u;
    uint32_t rotg4_kv_heads = 0u;
    RotG4KVCacheFormat rotg4_format{};
    state::RotG4FarLruDeviceView far_lru{};

    state::GdnStatePoolDeviceView gdn_state{};

    GdnDenseCtrl* ctrl = nullptr;
    uint8_t* scratch = nullptr;
    uint32_t* error_word = nullptr;

    uint32_t rows = 1u;
    GdnDenseVerifyCtrl* verify_ctrl = nullptr;
    bf16_t* gdn_conv_history_store = nullptr;
    uint64_t gdn_conv_history_row_stride = 0u;
    uint32_t gdn_conv_history_capture_rows = 0u;
    float* gdn_compact_delta = nullptr;
    float* gdn_compact_k = nullptr;
    float* gdn_compact_a = nullptr;
    uint64_t gdn_compact_delta_layer_stride = 0u;
    uint64_t gdn_compact_k_layer_stride = 0u;
    uint64_t gdn_compact_a_layer_stride = 0u;
    uint32_t gdn_defer_state_store = 0u;
};

bool gdn_dense_megakernel_supported();
hipError_t launch_gdn_dense_megakernel(const GdnDenseMegakernelArgs& args, hipStream_t stream);
bool gdn_dense_verify_megakernel_supported();
hipError_t launch_gdn_dense_verify_megakernel(const GdnDenseMegakernelArgs& args, hipStream_t stream);

}
