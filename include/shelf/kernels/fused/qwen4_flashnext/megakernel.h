#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/inference/state/gdn_state_pool.h>
#include <shelf/inference/state/paged_kv_pool.h>
#include <shelf/inference/state/qsa_state_pool.h>
#include <shelf/inference/state/rotg4_far_lru.h>
#include <shelf/inference/state/sequence_slot_pool.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/runtime/program/program.h>

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace shelf::kernel {

inline constexpr uint32_t kQwen4FlashNextGrid = 128u;
inline constexpr uint32_t kQwen4FlashNextThreads = 256u;
inline constexpr uint32_t kQwen4FlashNextLayers = 48u;
inline constexpr uint32_t kQwen4FlashNextHidden = 2560u;
inline constexpr uint32_t kQwen4FlashNextHc = 4u;
inline constexpr uint32_t kQwen4FlashNextWidth = kQwen4FlashNextHc * kQwen4FlashNextHidden;
inline constexpr uint32_t kQwen4FlashNextLowrank = 320u;
inline constexpr uint32_t kQwen4FlashNextExperts = 512u;
inline constexpr uint32_t kQwen4FlashNextTopK = 10u;
inline constexpr uint32_t kQwen4FlashNextMoeInter = 640u;
inline constexpr uint32_t kQwen4FlashNextSharedInter = 640u;

inline constexpr uint32_t kQwen4FlashNextGdnKeyHeads = 16u;
inline constexpr uint32_t kQwen4FlashNextGdnValHeads = 48u;
inline constexpr uint32_t kQwen4FlashNextGdnHeadDim = 128u;
inline constexpr uint32_t kQwen4FlashNextGdnRepeat = 3u;
inline constexpr uint32_t kQwen4FlashNextGdnKeyFeat =
    kQwen4FlashNextGdnKeyHeads * kQwen4FlashNextGdnHeadDim;
inline constexpr uint32_t kQwen4FlashNextGdnValFeat =
    kQwen4FlashNextGdnValHeads * kQwen4FlashNextGdnHeadDim;
inline constexpr uint32_t kQwen4FlashNextGdnConvDim =
    2u * kQwen4FlashNextGdnKeyFeat + kQwen4FlashNextGdnValFeat;

inline constexpr uint32_t kQwen4FlashNextQHeads = 24u;
inline constexpr uint32_t kQwen4FlashNextKvHeads = 2u;
inline constexpr uint32_t kQwen4FlashNextHeadDim = 256u;
inline constexpr uint32_t kQwen4FlashNextRotaryDim = 64u;
inline constexpr uint32_t kQwen4FlashNextQFeat = kQwen4FlashNextQHeads * kQwen4FlashNextHeadDim;
inline constexpr uint32_t kQwen4FlashNextKvFeat = kQwen4FlashNextKvHeads * kQwen4FlashNextHeadDim;

inline constexpr uint32_t kQwen4FlashNextIdxHeads = 4u;
inline constexpr uint32_t kQwen4FlashNextIdxHeadDim = 128u;
inline constexpr uint32_t kQwen4FlashNextIdxCompress = 4u;
inline constexpr uint32_t kQwen4FlashNextIdxTopK = 512u;
inline constexpr uint32_t kQwen4FlashNextPleEmbedDim = 2560u;
inline constexpr uint32_t kQwen4FlashNextPleConvHist = 9u;

inline constexpr uint32_t kQwen4FlashNextAttnSplitsTp4 = 128u;
inline constexpr uint32_t kQwen4FlashNextAttnSplitsTp2 = 64u;
inline constexpr uint32_t kQwen4FlashNextAttnSplitsTp1 = 32u;
inline constexpr uint32_t kQwen4FlashNextMaxTaps = 8u;
inline constexpr uint8_t kQwen4FlashNextNoTap = 0xFFu;

inline constexpr uint32_t kQwen4FlashNextVerifyTileM = 16u;
inline constexpr uint32_t kQwen4FlashNextVerifyMaxM = 16u;
inline constexpr uint32_t kQwen4FlashNextMaxUniqueExperts =
    kQwen4FlashNextVerifyMaxM * kQwen4FlashNextTopK;
inline constexpr uint32_t kQwen4FlashNextVerifyInjectScaleOff =
    kQwen4FlashNextVerifyMaxM * 400u;

struct alignas(64) Qwen4FlashNextCtrl {
    uint64_t arrival;
    uint64_t flag;
    uint64_t local_ready;
    uint32_t aborted;
    uint32_t prefetch_sink;
    uint32_t qsa_selected_count;
    uint32_t qsa_select_threshold;
    float shared_logit;
    float qsa_rope_cos[32];
    float qsa_rope_sin[32];
    float router_logits[kQwen4FlashNextExperts];
    int32_t sel_expert[kQwen4FlashNextTopK];
    float sel_weight[kQwen4FlashNextTopK];
    uint32_t routed_blocks[kQwen4FlashNextTopK];
    uint32_t routed_block_off[kQwen4FlashNextTopK + 1u];
    uint32_t routed_total_blocks;
    uint32_t qsa_hist_a[2048];
    uint32_t qsa_hist_b[1024];
    uint32_t qsa_cta_gt[kQwen4FlashNextGrid];
    uint32_t qsa_cta_eq[kQwen4FlashNextGrid];
    uint32_t qsa_sel_blocks[kQwen4FlashNextIdxTopK + 1u];
    uint32_t qsa_sel_coarse_cnt;
    uint32_t qsa_sel_coarse[kQwen4FlashNextIdxTopK + 1u];
    uint64_t tp_ar_arrived;
    uint64_t tp_ar_send_arrived;
    uint64_t tp_ar_peer_ready;
};

inline constexpr size_t kQwen4FlashNextScratchOffHyperA = 0u;
inline constexpr size_t kQwen4FlashNextScratchOffHyperB = 20u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffNormed = 40u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffHcLow = 60u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffHcUp = 61u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffInject = 81u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffMixed = 82u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffSublayer = 88u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffYprime = 94u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffQCodes = 222u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffQScales = 286u * 1024u;
inline constexpr size_t kQwen4FlashNextScratchOffUnion = 290u * 1024u;

inline constexpr size_t kQwen4FlashNextOffGdnQkv = kQwen4FlashNextScratchOffUnion;
inline constexpr size_t kQwen4FlashNextOffGdnZ = kQwen4FlashNextOffGdnQkv + 20u * 1024u;
inline constexpr size_t kQwen4FlashNextOffGdnAB = kQwen4FlashNextOffGdnZ + 12u * 1024u;
inline constexpr size_t kQwen4FlashNextOffGdnAct = kQwen4FlashNextOffGdnAB + 256u;
inline constexpr size_t kQwen4FlashNextOffGdnNq = kQwen4FlashNextOffGdnAct + 20u * 1024u;
inline constexpr size_t kQwen4FlashNextOffGdnNk = kQwen4FlashNextOffGdnNq + 8u * 1024u;
inline constexpr size_t kQwen4FlashNextOffGdnRec = kQwen4FlashNextOffGdnNk + 8u * 1024u;
inline constexpr size_t kQwen4FlashNextOffGdnGated = kQwen4FlashNextOffGdnRec + 24u * 1024u;

inline constexpr size_t kQwen4FlashNextOffQsaQproj = kQwen4FlashNextScratchOffUnion;
inline constexpr size_t kQwen4FlashNextOffQsaKRaw = kQwen4FlashNextOffQsaQproj + 24u * 1024u;
inline constexpr size_t kQwen4FlashNextOffQsaVRaw = kQwen4FlashNextOffQsaKRaw + 1024u;
inline constexpr size_t kQwen4FlashNextOffQsaIdxQk = kQwen4FlashNextOffQsaVRaw + 1024u;
inline constexpr size_t kQwen4FlashNextOffQsaIdxQ = kQwen4FlashNextOffQsaIdxQk + 2048u;
inline constexpr size_t kQwen4FlashNextOffQsaQRot = kQwen4FlashNextOffQsaIdxQ + 1024u;
inline constexpr size_t kQwen4FlashNextOffQsaKRot = kQwen4FlashNextOffQsaQRot + 12u * 1024u;
inline constexpr size_t kQwen4FlashNextOffQsaQNormF32 = kQwen4FlashNextOffQsaKRot + 1024u;
inline constexpr size_t kQwen4FlashNextOffQsaKNormF32 =
    kQwen4FlashNextOffQsaQNormF32 + 24u * 1024u;
inline constexpr size_t kQwen4FlashNextOffQsaAttnOut =
    kQwen4FlashNextOffQsaKNormF32 + 2048u;
inline constexpr size_t kQwen4FlashNextOffQsaAttnGated =
    kQwen4FlashNextOffQsaAttnOut + 24u * 1024u;

inline constexpr size_t kQwen4FlashNextOffPleKey = kQwen4FlashNextScratchOffUnion;
inline constexpr size_t kQwen4FlashNextOffPleVal = kQwen4FlashNextOffPleKey + 20u * 1024u;
inline constexpr size_t kQwen4FlashNextOffPleKeyNorm = kQwen4FlashNextOffPleVal + 6u * 1024u;
inline constexpr size_t kQwen4FlashNextOffPleQueryNorm = kQwen4FlashNextOffPleKeyNorm + 20u * 1024u;
inline constexpr size_t kQwen4FlashNextOffPleDotGate = kQwen4FlashNextOffPleQueryNorm + 20u * 1024u;
inline constexpr size_t kQwen4FlashNextOffPleBcast = kQwen4FlashNextOffPleDotGate + 1024u;
inline constexpr size_t kQwen4FlashNextOffPleConvNorm = kQwen4FlashNextOffPleBcast + 20u * 1024u;
inline constexpr size_t kQwen4FlashNextOffPleShortConv = kQwen4FlashNextOffPleConvNorm + 20u * 1024u;

inline constexpr size_t kQwen4FlashNextOffMoeSharedGate = kQwen4FlashNextScratchOffUnion;
inline constexpr size_t kQwen4FlashNextOffMoeSharedUp = kQwen4FlashNextOffMoeSharedGate + 2048u;
inline constexpr size_t kQwen4FlashNextOffMoeSharedOut = kQwen4FlashNextOffMoeSharedUp + 2048u;
inline constexpr size_t kQwen4FlashNextOffMoeRoutedGate = kQwen4FlashNextOffMoeSharedOut + 6u * 1024u;
inline constexpr size_t kQwen4FlashNextOffMoeRoutedUp =
    kQwen4FlashNextOffMoeRoutedGate + 13u * 1024u;
inline constexpr size_t kQwen4FlashNextOffMoeRoutedOut =
    kQwen4FlashNextOffMoeRoutedUp + 13u * 1024u;

inline constexpr size_t kQwen4FlashNextOffAttnPartials = 420u * 1024u;
inline constexpr size_t kQwen4FlashNextTotalFixedScratchBytes =
    kQwen4FlashNextOffAttnPartials +
    static_cast<size_t>(kQwen4FlashNextGrid) * 6u * 258u * sizeof(float);

static_assert(kQwen4FlashNextScratchOffUnion % 256u == 0u);
static_assert(kQwen4FlashNextOffAttnPartials % 256u == 0u);
static_assert(kQwen4FlashNextOffGdnGated + 12u * 1024u <= kQwen4FlashNextOffAttnPartials);
static_assert(kQwen4FlashNextOffQsaAttnGated + 12u * 1024u <= kQwen4FlashNextOffAttnPartials);
static_assert(kQwen4FlashNextOffPleShortConv + 20u * 1024u <= kQwen4FlashNextOffAttnPartials);
static_assert(kQwen4FlashNextOffMoeRoutedOut + 50u * 1024u <= kQwen4FlashNextOffAttnPartials);

struct alignas(64) Qwen4FlashNextVerifyCtrl {
    float qsa_rope_cos[kQwen4FlashNextVerifyMaxM][32];
    float qsa_rope_sin[kQwen4FlashNextVerifyMaxM][32];
    float router_logits[kQwen4FlashNextVerifyMaxM][kQwen4FlashNextExperts];
    float shared_logit[kQwen4FlashNextVerifyMaxM];
    int32_t sel_expert[kQwen4FlashNextVerifyMaxM][kQwen4FlashNextTopK];
    float sel_weight[kQwen4FlashNextVerifyMaxM][kQwen4FlashNextTopK];
    uint32_t unique_count;
    int32_t unique_expert_id[kQwen4FlashNextMaxUniqueExperts];
    uint32_t unique_pair_count[kQwen4FlashNextMaxUniqueExperts];
    uint8_t unique_pair_m[kQwen4FlashNextMaxUniqueExperts][kQwen4FlashNextVerifyMaxM];
    uint8_t unique_pair_k[kQwen4FlashNextMaxUniqueExperts][kQwen4FlashNextVerifyMaxM];
    uint32_t unique_blocks[kQwen4FlashNextMaxUniqueExperts];
    uint32_t unique_block_off[kQwen4FlashNextMaxUniqueExperts + 1u];
    uint32_t unique_total_blocks;
    uint32_t run_count;
    uint32_t run_begin[kQwen4FlashNextVerifyMaxM];
    uint32_t run_len[kQwen4FlashNextVerifyMaxM];
    uint32_t run_slot[kQwen4FlashNextVerifyMaxM];
    uint32_t qsa_batch_sel_cnt[kQwen4FlashNextVerifyMaxM];
    uint32_t qsa_batch_sel_blocks[kQwen4FlashNextVerifyMaxM][kQwen4FlashNextIdxTopK + 1u];
    uint32_t qsa_batch_sel_coarse_cnt[kQwen4FlashNextVerifyMaxM];
    uint32_t qsa_batch_sel_coarse[kQwen4FlashNextVerifyMaxM][kQwen4FlashNextIdxTopK + 1u];
};

inline constexpr size_t kQwen4FlashNextVerifyOffHyperA = 0u;
inline constexpr size_t kQwen4FlashNextVerifyOffHyperB =
    kQwen4FlashNextVerifyOffHyperA + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 20480u;
inline constexpr size_t kQwen4FlashNextVerifyOffNormed =
    kQwen4FlashNextVerifyOffHyperB + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 20480u;
inline constexpr size_t kQwen4FlashNextVerifyOffHcLow =
    kQwen4FlashNextVerifyOffNormed + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 20480u;
inline constexpr size_t kQwen4FlashNextVerifyOffHcUp =
    kQwen4FlashNextVerifyOffHcLow + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 1024u;
inline constexpr size_t kQwen4FlashNextVerifyOffInject =
    kQwen4FlashNextVerifyOffHcUp + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 20480u;
inline constexpr size_t kQwen4FlashNextVerifyOffMixed =
    kQwen4FlashNextVerifyOffInject + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 256u;
inline constexpr size_t kQwen4FlashNextVerifyOffSublayer =
    kQwen4FlashNextVerifyOffMixed + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 5120u;
inline constexpr size_t kQwen4FlashNextVerifyOffYprime =
    kQwen4FlashNextVerifyOffSublayer + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 5120u;
inline constexpr size_t kQwen4FlashNextVerifyOffQCodes =
    kQwen4FlashNextVerifyOffYprime +
    static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 16384u * sizeof(float);
inline constexpr size_t kQwen4FlashNextVerifyOffQScales =
    kQwen4FlashNextVerifyOffQCodes + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 400u * 128u;
inline constexpr size_t kQwen4FlashNextVerifyOffUnion =
    kQwen4FlashNextVerifyOffQScales + 40u * 1024u;

inline constexpr size_t kQwen4FlashNextVerifyPleOffKey = 0u;
inline constexpr size_t kQwen4FlashNextVerifyPleOffVal = 20480u;
inline constexpr size_t kQwen4FlashNextVerifyPleOffKeyNorm = 25600u;
inline constexpr size_t kQwen4FlashNextVerifyPleOffQueryNorm = 46080u;
inline constexpr size_t kQwen4FlashNextVerifyPleOffDotGate = 66560u;
inline constexpr size_t kQwen4FlashNextVerifyPleOffBcast = 66816u;
inline constexpr size_t kQwen4FlashNextVerifyPleOffConvNorm = 87296u;
inline constexpr size_t kQwen4FlashNextVerifyPleOffShortConv = 107776u;
inline constexpr size_t kQwen4FlashNextVerifyPleTokStride =
    kQwen4FlashNextVerifyPleOffShortConv + kQwen4FlashNextWidth * sizeof(bf16_t);

inline constexpr size_t kQwen4FlashNextVerifyGdnOffQkv = 0u;
inline constexpr size_t kQwen4FlashNextVerifyGdnOffZ = 20480u;
inline constexpr size_t kQwen4FlashNextVerifyGdnOffAB = 32768u;
inline constexpr size_t kQwen4FlashNextVerifyGdnOffAct = 33024u;
inline constexpr size_t kQwen4FlashNextVerifyGdnOffNq = 53504u;
inline constexpr size_t kQwen4FlashNextVerifyGdnOffNk = 61696u;
inline constexpr size_t kQwen4FlashNextVerifyGdnOffRec = 69888u;
inline constexpr size_t kQwen4FlashNextVerifyGdnOffGated = 94464u;
inline constexpr size_t kQwen4FlashNextVerifyGdnTokStride = 106752u;

inline constexpr size_t kQwen4FlashNextVerifyQsaTokOffQproj = 0u;
inline constexpr size_t kQwen4FlashNextVerifyQsaTokOffKRaw = 24576u;
inline constexpr size_t kQwen4FlashNextVerifyQsaTokOffVRaw = 25600u;
inline constexpr size_t kQwen4FlashNextVerifyQsaTokOffIdxQk = 26624u;
inline constexpr size_t kQwen4FlashNextVerifyQsaTokOffAttnGated = 28672u;
inline constexpr size_t kQwen4FlashNextVerifyQsaTokStride = 40960u;

inline constexpr size_t kQwen4FlashNextVerifyQsaSharedOff =
    kQwen4FlashNextVerifyOffUnion +
    static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * kQwen4FlashNextVerifyQsaTokStride;
inline constexpr size_t kQwen4FlashNextVerifyQsaSharedOffIdxQ = kQwen4FlashNextVerifyQsaSharedOff;
inline constexpr size_t kQwen4FlashNextVerifyQsaSharedOffQRot =
    kQwen4FlashNextVerifyQsaSharedOffIdxQ + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 1024u;
inline constexpr size_t kQwen4FlashNextVerifyQsaSharedOffKRot =
    kQwen4FlashNextVerifyQsaSharedOffQRot + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 12288u;
inline constexpr size_t kQwen4FlashNextVerifyQsaSharedOffQNormF32 =
    kQwen4FlashNextVerifyQsaSharedOffKRot + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 1024u;
inline constexpr size_t kQwen4FlashNextVerifyQsaSharedOffKNormF32 =
    kQwen4FlashNextVerifyQsaSharedOffQNormF32 + 24576u;
inline constexpr size_t kQwen4FlashNextVerifyQsaSharedOffAttnOut =
    kQwen4FlashNextVerifyQsaSharedOffKNormF32 + 2048u;

inline constexpr size_t kQwen4FlashNextVerifyOffMoeSharedGate = kQwen4FlashNextVerifyOffUnion;
inline constexpr size_t kQwen4FlashNextVerifyOffMoeSharedUp =
    kQwen4FlashNextVerifyOffMoeSharedGate + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 1280u;
inline constexpr size_t kQwen4FlashNextVerifyOffMoeSharedOut =
    kQwen4FlashNextVerifyOffMoeSharedUp + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 1280u;
inline constexpr size_t kQwen4FlashNextVerifyOffMoeRoutedGate =
    kQwen4FlashNextVerifyOffMoeSharedOut + static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 5120u;
inline constexpr size_t kQwen4FlashNextVerifyOffMoeRoutedUp =
    kQwen4FlashNextVerifyOffMoeRoutedGate +
    static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * kQwen4FlashNextTopK *
        kQwen4FlashNextMoeInter * sizeof(bf16_t);
inline constexpr size_t kQwen4FlashNextVerifyOffMoeRoutedOut =
    kQwen4FlashNextVerifyOffMoeRoutedUp +
    static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * kQwen4FlashNextTopK *
        kQwen4FlashNextMoeInter * sizeof(bf16_t);

inline constexpr size_t kQwen4FlashNextVerifyOffAttnPartials =
    kQwen4FlashNextVerifyOffUnion +
    static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * kQwen4FlashNextVerifyPleTokStride;
inline constexpr size_t kQwen4FlashNextVerifyTotalFixedScratchBytes =
    kQwen4FlashNextVerifyOffAttnPartials +
    static_cast<size_t>(kQwen4FlashNextGrid) * 6u * 258u * sizeof(float);

static_assert(kQwen4FlashNextVerifyOffUnion % 256u == 0u);
static_assert(kQwen4FlashNextVerifyOffAttnPartials % 256u == 0u);
static_assert(kQwen4FlashNextVerifyPleTokStride % 256u == 0u);
static_assert(kQwen4FlashNextVerifyOffUnion - kQwen4FlashNextVerifyOffQScales >=
              (static_cast<size_t>(kQwen4FlashNextVerifyInjectScaleOff) +
               static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 64u) *
                  sizeof(float));
static_assert(kQwen4FlashNextVerifyOffUnion +
                  static_cast<size_t>(kQwen4FlashNextVerifyMaxM) *
                      kQwen4FlashNextVerifyGdnTokStride <=
              kQwen4FlashNextVerifyOffAttnPartials);
static_assert(kQwen4FlashNextVerifyQsaSharedOffAttnOut +
                  static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * 24576u <=
              kQwen4FlashNextVerifyOffAttnPartials);
static_assert(kQwen4FlashNextVerifyOffMoeRoutedOut +
                  static_cast<size_t>(kQwen4FlashNextVerifyMaxM) * kQwen4FlashNextTopK *
                      kQwen4FlashNextHidden * sizeof(bf16_t) <=
              kQwen4FlashNextVerifyOffAttnPartials);

struct Qwen4FlashNextLayerDesc {
    uint8_t is_gdn = 0;
    uint8_t has_ple = 0;
    uint8_t tap_index = kQwen4FlashNextNoTap;
    uint8_t reserved = 0;
    uint32_t state_index = 0;
    uint32_t ple_state_index = 0;

    uint32_t w_attn_hc_down = runtime::kNoWeight;
    uint32_t w_attn_hc_up = runtime::kNoWeight;
    uint32_t w_attn_hc_inject = runtime::kNoWeight;
    uint32_t p_attn_hc_norm = runtime::kNoParameter;

    uint32_t w_mlp_hc_down = runtime::kNoWeight;
    uint32_t w_mlp_hc_up = runtime::kNoWeight;
    uint32_t w_mlp_hc_inject = runtime::kNoWeight;
    uint32_t p_mlp_hc_norm = runtime::kNoParameter;

    uint32_t w_attn0 = runtime::kNoWeight;
    uint32_t w_attn1 = runtime::kNoWeight;
    uint32_t w_attn2 = runtime::kNoWeight;
    uint32_t w_attn3 = runtime::kNoWeight;
    uint32_t w_attn4 = runtime::kNoWeight;

    uint32_t p_attn0 = runtime::kNoParameter;
    uint32_t p_attn1 = runtime::kNoParameter;
    uint32_t p_attn2 = runtime::kNoParameter;
    uint32_t p_attn3 = runtime::kNoParameter;

    uint32_t w_ple_key = runtime::kNoWeight;
    uint32_t w_ple_val = runtime::kNoWeight;
    uint32_t p_ple_norm_key = runtime::kNoParameter;
    uint32_t p_ple_norm_query = runtime::kNoParameter;
    uint32_t p_ple_norm_conv = runtime::kNoParameter;
    uint32_t p_ple_conv = runtime::kNoParameter;

    uint32_t w_router = runtime::kNoWeight;
    uint32_t w_shared_gate = runtime::kNoWeight;
    uint32_t w_shared_gate_proj = runtime::kNoWeight;
    uint32_t w_shared_up_proj = runtime::kNoWeight;
    uint32_t w_shared_down_proj = runtime::kNoWeight;
    uint32_t w_gate_experts = runtime::kNoWeight;
    uint32_t w_up_experts = runtime::kNoWeight;
    uint32_t w_down_experts = runtime::kNoWeight;
};

struct Qwen4FlashNextMegakernelArgs {
    const Qwen4FlashNextLayerDesc* layers = nullptr;
    uint32_t layer_count = 0;
    float eps = 1e-6f;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    uint32_t rope_has_inv_freq = 0;

    uint32_t w_embed = runtime::kNoWeight;
    uint32_t w_mixer_down = runtime::kNoWeight;
    uint32_t w_mixer_up = runtime::kNoWeight;
    uint32_t p_mixer_norm = runtime::kNoParameter;

    const runtime::WeightSlot* weights = nullptr;
    const runtime::StaticParameterSlot* params = nullptr;
    const int32_t* token_ids = nullptr;
    const bf16_t* ple_external = nullptr;
    bf16_t* final_hidden_out = nullptr;
    bf16_t* wide_hidden_out = nullptr;
    bf16_t* tap_outputs[kQwen4FlashNextMaxTaps]{};

    const uint32_t* positions = nullptr;
    const uint32_t* rope_positions = nullptr;
    const double* rope_inv_freq = nullptr;
    const uint32_t* slots = nullptr;
    state::SequenceBlockTableDeviceView table{};

    KVCacheDType kv_dtype = KVCacheDType::BF16;
    state::PagedKVPoolBF16View kv_bf16{};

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
    uint32_t rotg4_sink_slots = 0;
    uint32_t rotg4_sink_slot_tokens = 0;
    uint32_t rotg4_num_pages = 0;
    uint32_t rotg4_vram_num_pages = 0;
    uint32_t rotg4_host_num_pages = 0;
    uint32_t rotg4_page_tokens = 0;
    uint32_t rotg4_kv_heads = 0;
    RotG4KVCacheFormat rotg4_format{};
    union {
        state::RotG4FarLruDeviceView far_lru{};
        state::PagedKVPoolFP8View kv_fp8;
    };

    state::GdnStatePoolDeviceView gdn_state{};
    state::QsaKeyStatePoolDeviceView qsa_state{};

    bf16_t* ple_conv_state_base = nullptr;
    uint32_t ple_conv_max_sequences = 0;
    uint64_t ple_conv_slot_stride = 0;
    uint64_t ple_conv_layer_stride = 0;
    uint64_t ple_conv_history_stride = 0;

    uint32_t qsa_compress_ratio = kQwen4FlashNextIdxCompress;
    uint32_t qsa_max_blocks = 0;
    uint32_t qsa_top_k = kQwen4FlashNextIdxTopK;
    float qsa_scale = 0.0f;
    uint32_t qsa_two_stage = 0;
    uint32_t qsa_coarse_top_m = 256u;
    uint32_t qsa_two_stage_min_blocks = 147456u;
    float qsa_coarse_lambda_rope = 0.5f;
    float qsa_coarse_lambda_nope = 1.0f;

    float* qsa_scores = nullptr;
    uint8_t* block_mask = nullptr;
    uint32_t mask_bytes = 0;

    Qwen4FlashNextCtrl* ctrl = nullptr;
    uint8_t* scratch = nullptr;
    uint32_t* error_word = nullptr;

    uint32_t rows = 1u;
    Qwen4FlashNextVerifyCtrl* verify_ctrl = nullptr;
    bf16_t* ple_conv_history_store = nullptr;
    uint64_t ple_conv_history_state_stride = 0;
    uint32_t ple_conv_history_rows = 0;
    bf16_t* gdn_conv_history_store = nullptr;
    uint64_t gdn_conv_history_row_stride = 0;
    uint32_t gdn_conv_history_capture_rows = 0;
    float* gdn_compact_delta = nullptr;
    float* gdn_compact_k = nullptr;
    float* gdn_compact_a = nullptr;
    uint64_t gdn_compact_delta_layer_stride = 0;
    uint64_t gdn_compact_k_layer_stride = 0;
    uint64_t gdn_compact_a_layer_stride = 0;
    uint32_t gdn_defer_state_store = 0;
    bf16_t* qsa_partial_history = nullptr;
    uint32_t* qsa_count_history = nullptr;
    uint64_t qsa_history_partial_state_stride = 0;
    uint64_t qsa_history_count_state_stride = 0;
    uint32_t qsa_history_rows = 0;

    uint32_t tp_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t gdn_val_heads = kQwen4FlashNextGdnValHeads;
    uint32_t gdn_key_heads = kQwen4FlashNextGdnKeyHeads;
    uint32_t qsa_num_heads = kQwen4FlashNextQHeads;
    uint32_t qsa_kv_heads = kQwen4FlashNextKvHeads;
    uint32_t moe_inter = kQwen4FlashNextMoeInter;
    uint32_t prefetch_enabled = 0u;
    void* fg4_inbox[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* fg4_flags[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* fg4_seq = nullptr;
    uint32_t* fg4_aborted = nullptr;
};

bool qwen4_flashnext_megakernel_supported();
hipError_t launch_qwen4_flashnext_megakernel(const Qwen4FlashNextMegakernelArgs& args,
                                             hipStream_t stream);
bool qwen4_flashnext_verify_megakernel_supported();
hipError_t launch_qwen4_flashnext_verify_megakernel(const Qwen4FlashNextMegakernelArgs& args,
                                                    hipStream_t stream);

}
