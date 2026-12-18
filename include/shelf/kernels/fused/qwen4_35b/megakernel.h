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

inline constexpr uint32_t kQwen4_35bGrid = 128u;
inline constexpr uint32_t kQwen4_35bThreads = 256u;
inline constexpr uint32_t kQwen4_35bLayers = 40u;
inline constexpr uint32_t kQwen4_35bHidden = 2048u;
inline constexpr uint32_t kQwen4_35bHc = 4u;
inline constexpr uint32_t kQwen4_35bHcFastMaxM = 4u;
inline constexpr uint32_t kQwen4_35bWidth = kQwen4_35bHc * kQwen4_35bHidden;
inline constexpr uint32_t kQwen4_35bLowrank = 256u;
inline constexpr uint32_t kQwen4_35bExperts = 256u;
inline constexpr uint32_t kQwen4_35bTopK = 8u;
inline constexpr uint32_t kQwen4_35bMoeInter = 512u;
inline constexpr uint32_t kQwen4_35bSharedInter = 512u;

inline constexpr uint32_t kQwen4_35bGdnKeyHeads = 16u;
inline constexpr uint32_t kQwen4_35bGdnValHeads = 32u;
inline constexpr uint32_t kQwen4_35bGdnHeadDim = 128u;
inline constexpr uint32_t kQwen4_35bGdnKeyFeat = kQwen4_35bGdnKeyHeads * kQwen4_35bGdnHeadDim;
inline constexpr uint32_t kQwen4_35bGdnValFeat = kQwen4_35bGdnValHeads * kQwen4_35bGdnHeadDim;
inline constexpr uint32_t kQwen4_35bGdnConvDim =
    2u * kQwen4_35bGdnKeyFeat + kQwen4_35bGdnValFeat;

inline constexpr uint32_t kQwen4_35bQHeads = 16u;
inline constexpr uint32_t kQwen4_35bKvHeads = 2u;
inline constexpr uint32_t kQwen4_35bHeadDim = 256u;
inline constexpr uint32_t kQwen4_35bRotaryDim = 64u;
inline constexpr uint32_t kQwen4_35bQFeat = kQwen4_35bQHeads * kQwen4_35bHeadDim;
inline constexpr uint32_t kQwen4_35bKvFeat = kQwen4_35bKvHeads * kQwen4_35bHeadDim;

inline constexpr uint32_t kQwen4_35bIdxHeads = 4u;
inline constexpr uint32_t kQwen4_35bIdxHeadDim = 128u;
inline constexpr uint32_t kQwen4_35bIdxCompress = 4u;
inline constexpr uint32_t kQwen4_35bIdxTopK = 512u;
inline constexpr uint32_t kQwen4_35bPleEmbedDim = 2048u;
inline constexpr uint32_t kQwen4_35bPleConvHist = 9u;

inline constexpr uint32_t kQwen4_35bAttnSplits = 64u;
inline constexpr uint32_t kQwen4_35bMaxTaps = 8u;
inline constexpr uint8_t kQwen4_35bNoTap = 0xFFu;

struct Qwen4_35bTp4P2p {
    void* inbox[4];
    uint32_t* flags[4];
    uint32_t* seq;
};

struct alignas(64) Qwen4_35bCtrl {
    uint64_t arrival;
    uint64_t flag;
    uint32_t plan_ready;
    uint32_t queue_p1;
    uint32_t queue_p2;
    uint32_t qsa_selected_count;
    uint32_t qsa_select_threshold;
    float shared_logit;
    float qsa_rope_cos[32];
    float qsa_rope_sin[32];
    float router_logits[kQwen4_35bExperts];
    int32_t sel_expert[kQwen4_35bTopK];
    float sel_weight[kQwen4_35bTopK];
    uint32_t qsa_hist_a[2048];
    uint32_t qsa_hist_b[1024];
    uint32_t qsa_cta_gt[kQwen4_35bGrid];
    uint32_t qsa_cta_eq[kQwen4_35bGrid];
    uint32_t qsa_sel_blocks[kQwen4_35bIdxTopK + 1u];
    uint32_t qsa_sel_coarse_cnt;
    uint32_t qsa_sel_coarse[kQwen4_35bIdxTopK + 1u];
    uint32_t tp_seq;
    uint32_t local_expert_count;
    uint32_t tp_ar_aborted;
    uint64_t tp_ar_arrived;
    uint8_t local_slots[kQwen4_35bTopK];
    Qwen4_35bTp4P2p tp4;
};

// Scratch region layout inside `scratch` (256-byte aligned base):
//   0..32 KiB:      hyper[2][8192] bf16
//   32..48 KiB:     normed[8192] bf16
//   48..76 KiB:     hc_low[256], hc_up[8192], inject[256], mixed[2048], sublayer_out[2048] bf16
//   76..140 KiB:   yprime_split[16384] f32 (used for split-K EXL3 reductions)
//   140..180 KiB:  q_codes (up to 320 * 128-byte pre-quantized int8 chunks)
//   180..184 KiB:  q_scales (up to 1024 f32 chunk scales)
//   184..344 KiB:  sublayer union workspace (GDN / QSA / PLE / MoE transients)
//   344..872 KiB:  attn_partials[16 * 32 * 258] f32
inline constexpr size_t kQwen4_35bScratchOffHyperA = 0u;
inline constexpr size_t kQwen4_35bScratchOffHyperB = 16u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffNormed = 32u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffHcLow = 48u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffHcUp = 49u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffInject = 65u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffMixed = 66u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffSublayer = 70u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffYprime = 76u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffQCodes = 140u * 1024u;
inline constexpr size_t kQwen4_35bScratchOffQScales = 180u * 1024u;
// Union slots starting at 184 KiB (256-byte aligned):
inline constexpr size_t kQwen4_35bScratchOffUnion = 184u * 1024u;
// GDN: qkv[8192] bf16 (16K), z[4096] bf16 (8K), a[32] bf16 + b[32] bf16 (256B),
//      conv_act[8192] bf16 (16K), nq[2048] f32 (8K), nk[2048] f32 (8K),
//      rec[4096] f32 (16K), gated[4096] bf16 (8K)
inline constexpr size_t kQwen4_35bOffGdnQkv = kQwen4_35bScratchOffUnion;
inline constexpr size_t kQwen4_35bOffGdnZ = kQwen4_35bOffGdnQkv + 16u * 1024u;
inline constexpr size_t kQwen4_35bOffGdnAB = kQwen4_35bOffGdnZ + 8u * 1024u;
inline constexpr size_t kQwen4_35bOffGdnAct = kQwen4_35bOffGdnAB + 256u;
inline constexpr size_t kQwen4_35bOffGdnNq = kQwen4_35bOffGdnAct + 16u * 1024u;
inline constexpr size_t kQwen4_35bOffGdnNk = kQwen4_35bOffGdnNq + 8u * 1024u;
inline constexpr size_t kQwen4_35bOffGdnRec = kQwen4_35bOffGdnNk + 8u * 1024u;
inline constexpr size_t kQwen4_35bOffGdnGated = kQwen4_35bOffGdnRec + 16u * 1024u;

// QSA: qproj[8192] bf16 (16K), k_raw[512] bf16 + v_raw[512] bf16 + idx_qk[640] bf16 (4K),
//      idx_q[512] bf16 (1K), q_rot[4096] bf16 (8K), k_rot[512] bf16 (1K),
//      q_norm_f32[4096] f32 (16K), k_norm_f32[512] f32 (2K),
//      attn_out[4096] f32 (16K), attn_gated[4096] bf16 (8K)
inline constexpr size_t kQwen4_35bOffQsaQproj = kQwen4_35bScratchOffUnion;
inline constexpr size_t kQwen4_35bOffQsaKRaw = kQwen4_35bOffQsaQproj + 16u * 1024u;
inline constexpr size_t kQwen4_35bOffQsaVRaw = kQwen4_35bOffQsaKRaw + 1024u;
inline constexpr size_t kQwen4_35bOffQsaIdxQk = kQwen4_35bOffQsaVRaw + 1024u;
inline constexpr size_t kQwen4_35bOffQsaIdxQ = kQwen4_35bOffQsaIdxQk + 2048u;
inline constexpr size_t kQwen4_35bOffQsaQRot = kQwen4_35bOffQsaIdxQ + 1024u;
inline constexpr size_t kQwen4_35bOffQsaKRot = kQwen4_35bOffQsaQRot + 8u * 1024u;
inline constexpr size_t kQwen4_35bOffQsaQNormF32 = kQwen4_35bOffQsaKRot + 1024u;
inline constexpr size_t kQwen4_35bOffQsaKNormF32 = kQwen4_35bOffQsaQNormF32 + 16u * 1024u;
inline constexpr size_t kQwen4_35bOffQsaAttnOut = kQwen4_35bOffQsaKNormF32 + 2048u;
inline constexpr size_t kQwen4_35bOffQsaAttnGated = kQwen4_35bOffQsaAttnOut + 16u * 1024u;

// PLE: key[8192] bf16 (16K), val[2048] bf16 (4K), key_norm[8192] bf16 (16K),
//      query_norm[8192] bf16 (16K), dot_gate[256] bf16, bcast[8192] bf16 (16K),
//      conv_norm[8192] bf16 (16K), short_conv[8192] bf16 (16K)
inline constexpr size_t kQwen4_35bOffPleKey = kQwen4_35bScratchOffUnion;
inline constexpr size_t kQwen4_35bOffPleVal = kQwen4_35bOffPleKey + 16u * 1024u;
inline constexpr size_t kQwen4_35bOffPleKeyNorm = kQwen4_35bOffPleVal + 4u * 1024u;
inline constexpr size_t kQwen4_35bOffPleQueryNorm = kQwen4_35bOffPleKeyNorm + 16u * 1024u;
inline constexpr size_t kQwen4_35bOffPleDotGate = kQwen4_35bOffPleQueryNorm + 16u * 1024u;
inline constexpr size_t kQwen4_35bOffPleBcast = kQwen4_35bOffPleDotGate + 256u;
inline constexpr size_t kQwen4_35bOffPleConvNorm = kQwen4_35bOffPleBcast + 16u * 1024u;
inline constexpr size_t kQwen4_35bOffPleShortConv = kQwen4_35bOffPleConvNorm + 16u * 1024u;

// MoE: shared_gate[512] (1K), shared_up[512] (1K), shared_out[2048] (4K),
//      routed_gate[8*512] (8K), routed_up[8*512] (8K), routed_out[8*2048] (32K)
inline constexpr size_t kQwen4_35bOffMoeSharedGate = kQwen4_35bScratchOffUnion;
inline constexpr size_t kQwen4_35bOffMoeSharedUp = kQwen4_35bOffMoeSharedGate + 1024u;
inline constexpr size_t kQwen4_35bOffMoeSharedOut = kQwen4_35bOffMoeSharedUp + 1024u;
inline constexpr size_t kQwen4_35bOffMoeRoutedGate = kQwen4_35bOffMoeSharedOut + 4u * 1024u;
inline constexpr size_t kQwen4_35bOffMoeRoutedUp = kQwen4_35bOffMoeRoutedGate + 8u * 1024u;
inline constexpr size_t kQwen4_35bOffMoeRoutedOut = kQwen4_35bOffMoeRoutedUp + 8u * 1024u;

inline constexpr size_t kQwen4_35bOffAttnPartials = 344u * 1024u;
inline constexpr size_t kQwen4_35bTotalFixedScratchBytes =
    kQwen4_35bOffAttnPartials + 16u * kQwen4_35bAttnSplits * 258u * sizeof(float);
static_assert(kQwen4_35bScratchOffYprime + kQwen4_35bGrid * 128u * sizeof(float) <=
              kQwen4_35bScratchOffQCodes);

inline constexpr uint32_t kQwen4_35bVerifyTileM = 16u;
inline constexpr uint32_t kQwen4_35bVerifyQsaTileM = 8u;
inline constexpr uint32_t kQwen4_35bVerifyMaxM = 64u;
inline constexpr uint32_t kQwen4_35bVerifyInjectScaleOff = kQwen4_35bVerifyMaxM * 64u;
inline constexpr uint32_t kQwen4_35bFgSlotWords16 = kQwen4_35bVerifyMaxM * 256u;
inline constexpr size_t kQwen4_35bFgSlotPayloadBytes =
    static_cast<size_t>(kQwen4_35bFgSlotWords16) * 16u;
inline constexpr size_t kQwen4_35bFgSlotMaskBytes =
    static_cast<size_t>(kQwen4_35bFgSlotWords16) * sizeof(uint32_t);
inline constexpr size_t kQwen4_35bFgSlotBytes =
    kQwen4_35bFgSlotPayloadBytes + kQwen4_35bFgSlotMaskBytes;
inline constexpr size_t kQwen4_35bFgInboxBytes = 2u * kQwen4_35bFgSlotBytes;

struct alignas(64) Qwen4_35bVerifyCtrl {
    float qsa_rope_cos[kQwen4_35bVerifyMaxM][32];
    float qsa_rope_sin[kQwen4_35bVerifyMaxM][32];
    float router_logits[kQwen4_35bVerifyMaxM][kQwen4_35bExperts];
    float shared_logit[kQwen4_35bVerifyMaxM];
    int32_t sel_expert[kQwen4_35bVerifyMaxM][kQwen4_35bTopK];
    float sel_weight[kQwen4_35bVerifyMaxM][kQwen4_35bTopK];
    uint32_t unique_count;
    int32_t unique_expert_id[kQwen4_35bExperts];
    uint32_t unique_pair_count[kQwen4_35bExperts];
    uint8_t unique_pair_m[kQwen4_35bExperts][kQwen4_35bVerifyMaxM];
    uint8_t unique_pair_k[kQwen4_35bExperts][kQwen4_35bVerifyMaxM];
    uint32_t run_count;
    uint32_t run_begin[kQwen4_35bVerifyMaxM];
    uint32_t run_len[kQwen4_35bVerifyMaxM];
    uint32_t run_slot[kQwen4_35bVerifyMaxM];
    uint32_t qsa_batch_sel_cnt[kQwen4_35bVerifyMaxM];
    uint32_t qsa_batch_sel_blocks[kQwen4_35bVerifyMaxM][kQwen4_35bIdxTopK + 3u];
    uint32_t qsa_batch_sel_coarse_cnt[kQwen4_35bVerifyMaxM];
    uint32_t qsa_batch_sel_coarse[kQwen4_35bVerifyMaxM][kQwen4_35bIdxTopK + 1u];
};

inline constexpr size_t kQwen4_35bVerifyOffHyperA = 0u;
inline constexpr size_t kQwen4_35bVerifyOffHyperB =
    kQwen4_35bVerifyOffHyperA + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u;
inline constexpr size_t kQwen4_35bVerifyOffNormed =
    kQwen4_35bVerifyOffHyperB + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u;
inline constexpr size_t kQwen4_35bVerifyOffHcLow =
    kQwen4_35bVerifyOffNormed + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u;
inline constexpr size_t kQwen4_35bVerifyOffHcUp =
    kQwen4_35bVerifyOffHcLow + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 512u;
inline constexpr size_t kQwen4_35bVerifyOffInject =
    kQwen4_35bVerifyOffHcUp + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u;
inline constexpr size_t kQwen4_35bVerifyOffMixed =
    kQwen4_35bVerifyOffInject + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 512u;
inline constexpr size_t kQwen4_35bVerifyOffSublayer =
    kQwen4_35bVerifyOffMixed + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 4096u;
inline constexpr size_t kQwen4_35bVerifyOffYprime =
    kQwen4_35bVerifyOffSublayer + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 4096u;
inline constexpr size_t kQwen4_35bVerifyOffQCodes =
    kQwen4_35bVerifyOffYprime + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u * sizeof(float);
inline constexpr size_t kQwen4_35bVerifyOffQScales =
    kQwen4_35bVerifyOffQCodes + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 260u * 128u;
inline constexpr size_t kQwen4_35bVerifyOffUnion =
    kQwen4_35bVerifyOffQScales + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 260u * sizeof(float);

inline constexpr size_t kQwen4_35bVerifyPleOffKey = 0u;
inline constexpr size_t kQwen4_35bVerifyPleOffVal = 16384u;
inline constexpr size_t kQwen4_35bVerifyPleOffKeyNorm = 20480u;
inline constexpr size_t kQwen4_35bVerifyPleOffQueryNorm = 36864u;
inline constexpr size_t kQwen4_35bVerifyPleOffDotGate = 53248u;
inline constexpr size_t kQwen4_35bVerifyPleOffBcast = 53504u;
inline constexpr size_t kQwen4_35bVerifyPleOffConvNorm = 69888u;
inline constexpr size_t kQwen4_35bVerifyPleOffShortConv = 86272u;
inline constexpr size_t kQwen4_35bVerifyPleTokStride =
    kQwen4_35bVerifyPleOffShortConv + kQwen4_35bWidth * sizeof(bf16_t);

inline constexpr size_t kQwen4_35bVerifyGdnTokStride = 86016u;
inline constexpr size_t kQwen4_35bVerifyGdnOffQkv = 0u;
inline constexpr size_t kQwen4_35bVerifyGdnOffZ = 16384u;
inline constexpr size_t kQwen4_35bVerifyGdnOffAB = 24576u;
inline constexpr size_t kQwen4_35bVerifyGdnOffAct = 24832u;
inline constexpr size_t kQwen4_35bVerifyGdnOffNq = 41216u;
inline constexpr size_t kQwen4_35bVerifyGdnOffNk = 49408u;
inline constexpr size_t kQwen4_35bVerifyGdnOffRec = 57600u;
inline constexpr size_t kQwen4_35bVerifyGdnOffGated = 73984u;

inline constexpr size_t kQwen4_35bVerifyQsaTokStride = 28672u;
inline constexpr size_t kQwen4_35bVerifyQsaTokOffQproj = 0u;
inline constexpr size_t kQwen4_35bVerifyQsaTokOffKRaw = 16384u;
inline constexpr size_t kQwen4_35bVerifyQsaTokOffVRaw = 17408u;
inline constexpr size_t kQwen4_35bVerifyQsaTokOffIdxQk = 18432u;
inline constexpr size_t kQwen4_35bVerifyQsaTokOffAttnGated = 20480u;
inline constexpr size_t kQwen4_35bVerifyQsaSharedOff =
    kQwen4_35bVerifyOffUnion + static_cast<size_t>(kQwen4_35bVerifyMaxM) * kQwen4_35bVerifyQsaTokStride;
inline constexpr size_t kQwen4_35bVerifyQsaSharedOffIdxQ = kQwen4_35bVerifyQsaSharedOff;
inline constexpr size_t kQwen4_35bVerifyQsaSharedOffQRot =
    kQwen4_35bVerifyQsaSharedOffIdxQ + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 1024u;
inline constexpr size_t kQwen4_35bVerifyQsaSharedOffKRot =
    kQwen4_35bVerifyQsaSharedOffQRot + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 8192u;
inline constexpr size_t kQwen4_35bVerifyQsaSharedOffQNormF32 =
    kQwen4_35bVerifyQsaSharedOffKRot + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 1024u;
inline constexpr size_t kQwen4_35bVerifyQsaSharedOffKNormF32 =
    kQwen4_35bVerifyQsaSharedOffQNormF32 + 16384u;
inline constexpr size_t kQwen4_35bVerifyQsaSharedOffAttnOut =
    kQwen4_35bVerifyQsaSharedOffKNormF32 + 2048u;

inline constexpr size_t kQwen4_35bVerifyOffMoeSharedGate = kQwen4_35bVerifyOffUnion;
inline constexpr size_t kQwen4_35bVerifyOffMoeSharedUp =
    kQwen4_35bVerifyOffMoeSharedGate + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 1024u;
inline constexpr size_t kQwen4_35bVerifyOffMoeSharedOut =
    kQwen4_35bVerifyOffMoeSharedUp + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 1024u;
inline constexpr size_t kQwen4_35bVerifyOffMoeRoutedGate =
    kQwen4_35bVerifyOffMoeSharedOut + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 4096u;
inline constexpr size_t kQwen4_35bVerifyOffMoeRoutedUp =
    kQwen4_35bVerifyOffMoeRoutedGate + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 8192u;
inline constexpr size_t kQwen4_35bVerifyOffMoeRoutedOut =
    kQwen4_35bVerifyOffMoeRoutedUp + static_cast<size_t>(kQwen4_35bVerifyMaxM) * 8192u;

inline constexpr size_t kQwen4_35bVerifyOffAttnPartials =
    kQwen4_35bVerifyOffUnion + static_cast<size_t>(kQwen4_35bVerifyMaxM) * kQwen4_35bVerifyPleTokStride;
inline constexpr size_t kQwen4_35bVerifyAttnPartialSlots =
    static_cast<size_t>(kQwen4_35bVerifyQsaTileM) * kQwen4_35bGrid;
inline constexpr size_t kQwen4_35bVerifyTotalFixedScratchBytes =
    kQwen4_35bVerifyOffAttnPartials +
    kQwen4_35bVerifyAttnPartialSlots * 8u * 258u * sizeof(float);

inline constexpr uint32_t kQwen4_35bTreeM13Rows = 13u;
inline constexpr uint32_t kQwen4_35bTreeM13Parent[kQwen4_35bTreeM13Rows] = {
    0u, 0u, 0u, 0u, 1u, 1u, 1u, 2u, 2u, 2u, 3u, 3u, 3u,
};
inline constexpr uint32_t kQwen4_35bTreeM13Depth[kQwen4_35bTreeM13Rows] = {
    0u, 1u, 1u, 1u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u, 2u,
};
inline constexpr uint32_t kQwen4_35bTreeM13DfsOrder[kQwen4_35bTreeM13Rows] = {
    0u, 1u, 4u, 5u, 6u, 2u, 7u, 8u, 9u, 3u, 10u, 11u, 12u,
};
inline constexpr uint32_t kQwen4_35bTreeM13AncMask[kQwen4_35bTreeM13Rows] = {
    (1u << 0u),
    (1u << 0u) | (1u << 1u),
    (1u << 0u) | (1u << 2u),
    (1u << 0u) | (1u << 3u),
    (1u << 0u) | (1u << 1u) | (1u << 4u),
    (1u << 0u) | (1u << 1u) | (1u << 5u),
    (1u << 0u) | (1u << 1u) | (1u << 6u),
    (1u << 0u) | (1u << 2u) | (1u << 7u),
    (1u << 0u) | (1u << 2u) | (1u << 8u),
    (1u << 0u) | (1u << 2u) | (1u << 9u),
    (1u << 0u) | (1u << 3u) | (1u << 10u),
    (1u << 0u) | (1u << 3u) | (1u << 11u),
    (1u << 0u) | (1u << 3u) | (1u << 12u),
};
inline constexpr size_t kQwen4_35bVerifyTreeGdnSnapOff =
    kQwen4_35bVerifyOffUnion + 16ull * kQwen4_35bVerifyGdnTokStride;
inline constexpr size_t kQwen4_35bVerifyTreeGdnSnapSlotFloats =
    static_cast<size_t>(kQwen4_35bGdnValHeads) * 128ull * 128ull;
inline constexpr size_t kQwen4_35bVerifyTreeGdnSnapBytes =
    2ull * kQwen4_35bVerifyTreeGdnSnapSlotFloats * sizeof(float);

static_assert(kQwen4_35bVerifyTreeGdnSnapOff + kQwen4_35bVerifyTreeGdnSnapBytes <=
              kQwen4_35bVerifyOffAttnPartials);
static_assert(kQwen4_35bVerifyQsaTileM <= kQwen4_35bVerifyTileM);
static_assert(kQwen4_35bVerifyAttnPartialSlots >=
              static_cast<size_t>(kQwen4_35bVerifyQsaTileM) * 2u * kQwen4_35bAttnSplits);
static_assert(kQwen4_35bVerifyOffUnion % 256u == 0u);
static_assert(kQwen4_35bVerifyOffAttnPartials % 256u == 0u);
static_assert(kQwen4_35bVerifyOffUnion - kQwen4_35bVerifyOffQScales >=
              (static_cast<size_t>(kQwen4_35bVerifyInjectScaleOff) +
               static_cast<size_t>(kQwen4_35bVerifyMaxM) * 64u) * sizeof(float));
static_assert(kQwen4_35bVerifyQsaSharedOffAttnOut +
                  static_cast<size_t>(kQwen4_35bVerifyMaxM) * 16384u <=
              kQwen4_35bVerifyOffAttnPartials);
static_assert(kQwen4_35bVerifyOffMoeRoutedOut +
                  static_cast<size_t>(kQwen4_35bVerifyMaxM) * 32768u <=
              kQwen4_35bVerifyOffAttnPartials);

struct Qwen4_35bLayerDesc {
    uint8_t is_gdn = 0;
    uint8_t has_ple = 0;
    uint8_t tap_index = kQwen4_35bNoTap;
    uint8_t reserved = 0;
    uint32_t state_index = 0;
    uint32_t ple_state_index = 0;

    // Hyper-connection weights & norms
    uint32_t w_attn_hc_down = runtime::kNoWeight;
    uint32_t w_attn_hc_up = runtime::kNoWeight;
    uint32_t w_attn_hc_inject = runtime::kNoWeight;
    uint32_t p_attn_hc_norm = runtime::kNoParameter;

    uint32_t w_mlp_hc_down = runtime::kNoWeight;
    uint32_t w_mlp_hc_up = runtime::kNoWeight;
    uint32_t w_mlp_hc_inject = runtime::kNoWeight;
    uint32_t p_mlp_hc_norm = runtime::kNoParameter;

    // Attention / GDN weights & params
    uint32_t w_attn0 = runtime::kNoWeight;  // GDN: in_proj_qkv | QSA: q_proj
    uint32_t w_attn1 = runtime::kNoWeight;  // GDN: in_proj_z   | QSA: k_proj
    uint32_t w_attn2 = runtime::kNoWeight;  // GDN: in_proj_b   | QSA: v_proj
    uint32_t w_attn3 = runtime::kNoWeight;  // GDN: in_proj_a   | QSA: o_proj
    uint32_t w_attn4 = runtime::kNoWeight;  // GDN: out_proj    | QSA: index_qk_proj

    uint32_t p_attn0 = runtime::kNoParameter;  // GDN: conv1d   | QSA: q_norm
    uint32_t p_attn1 = runtime::kNoParameter;  // GDN: dt_bias  | QSA: k_norm
    uint32_t p_attn2 = runtime::kNoParameter;  // GDN: a_log    | QSA: idx_q_norm
    uint32_t p_attn3 = runtime::kNoParameter;  // GDN: gdn_norm | QSA: idx_k_norm

    // PLE (optional)
    uint32_t w_ple_key = runtime::kNoWeight;
    uint32_t w_ple_val = runtime::kNoWeight;
    uint32_t p_ple_norm_key = runtime::kNoParameter;
    uint32_t p_ple_norm_query = runtime::kNoParameter;
    uint32_t p_ple_norm_conv = runtime::kNoParameter;
    uint32_t p_ple_conv = runtime::kNoParameter;

    // MoE weights
    uint32_t w_router = runtime::kNoWeight;
    uint32_t w_shared_gate = runtime::kNoWeight;
    uint32_t w_shared_gate_proj = runtime::kNoWeight;
    uint32_t w_shared_up_proj = runtime::kNoWeight;
    uint32_t w_shared_down_proj = runtime::kNoWeight;
    uint32_t w_gate_experts = runtime::kNoWeight;
    uint32_t w_up_experts = runtime::kNoWeight;
    uint32_t w_down_experts = runtime::kNoWeight;
};

struct Qwen4_35bMegakernelArgs {
    const Qwen4_35bLayerDesc* layers = nullptr;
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
    bf16_t* tap_outputs[kQwen4_35bMaxTaps]{};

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
    state::RotG4FarLruDeviceView far_lru{};

    state::GdnStatePoolDeviceView gdn_state{};
    state::QsaKeyStatePoolDeviceView qsa_state{};

    bf16_t* ple_conv_state_base = nullptr;
    uint32_t ple_conv_max_sequences = 0;
    uint64_t ple_conv_slot_stride = 0;
    uint64_t ple_conv_layer_stride = 0;
    uint64_t ple_conv_history_stride = 0;

    uint32_t qsa_compress_ratio = kQwen4_35bIdxCompress;
    uint32_t qsa_max_blocks = 0;
    uint32_t qsa_top_k = kQwen4_35bIdxTopK;
    float qsa_scale = 0.0f;
    uint32_t qsa_two_stage = 0;
    uint32_t qsa_coarse_top_m = 256u;
    uint32_t qsa_two_stage_min_blocks = 147456u;
    float qsa_coarse_lambda_rope = 0.5f;
    float qsa_coarse_lambda_nope = 1.0f;

    float* qsa_scores = nullptr;
    uint8_t* block_mask = nullptr;
    uint32_t mask_bytes = 0;

    Qwen4_35bCtrl* ctrl = nullptr;
    uint8_t* scratch = nullptr;
    uint32_t* error_word = nullptr;

    uint32_t rows = 1u;
    Qwen4_35bVerifyCtrl* verify_ctrl = nullptr;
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
    uint32_t gdn_val_heads = kQwen4_35bGdnValHeads;
    uint32_t gdn_key_heads = kQwen4_35bGdnKeyHeads;
    uint32_t qsa_num_heads = kQwen4_35bQHeads;
    uint32_t qsa_kv_heads = kQwen4_35bKvHeads;
    uint32_t moe_inter = kQwen4_35bMoeInter;
    uint32_t expert_begin = 0u;
    uint32_t local_experts = kQwen4_35bExperts;
    uint32_t tree_branch_leaf = 0u;
    void* fg_my_inbox = nullptr;
    void* fg_peer_inbox = nullptr;
    uint32_t* fg_my_flags = nullptr;
    uint32_t* fg_peer_flags = nullptr;
    uint32_t* fg_aborted = nullptr;
};

struct Qwen4_35bCvecArgs {
    const float* cvec_dirs = nullptr;
    const float* cvec_scales = nullptr;
    uint32_t cvec_layer_count = 0u;
};

bool qwen4_35b_megakernel_supported(bool has_cvec = false);
hipError_t launch_qwen4_35b_megakernel(const Qwen4_35bMegakernelArgs& args, hipStream_t stream,
                                        Qwen4_35bCvecArgs cvec = {});
bool qwen4_35b_verify_megakernel_supported();
hipError_t launch_qwen4_35b_verify_megakernel(const Qwen4_35bMegakernelArgs& args, hipStream_t stream);

}  // namespace shelf::kernel
