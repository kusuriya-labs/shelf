#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/models/inkling2/gpu_ops.h>
#include <shelf/components/gpu_mcu/execution/meta_guard_abi.h>

#include <cstddef>
#include <cstdint>

namespace shelf::inkling2 {

inline constexpr uint32_t kInkling2McuGrid = 128u;
inline constexpr uint32_t kInkling2McuThreads = 256u;
inline constexpr uint32_t kInkling2McuHidden = 2304u;
inline constexpr uint32_t kInkling2McuQWidth = 3072u;
inline constexpr uint32_t kInkling2McuKvWidth = 1024u;
inline constexpr uint32_t kInkling2McuQHeads = 24u;
inline constexpr uint32_t kInkling2McuKvHeads = 8u;
inline constexpr uint32_t kInkling2McuHeadDim = 128u;
inline constexpr uint32_t kInkling2McuDRel = 16u;
inline constexpr uint32_t kInkling2McuTaps = 4u;
inline constexpr uint32_t kInkling2McuExperts = 128u;
inline constexpr uint32_t kInkling2McuTopK = 8u;
inline constexpr uint32_t kInkling2McuInter = 1152u;
inline constexpr uint32_t kInkling2McuGateRank = 64u;
inline constexpr uint32_t kInkling2McuLayers = 24u;
inline constexpr uint32_t kInkling2McuVisits = 48u;
inline constexpr uint32_t kInkling2McuStackRows = 5u;
inline constexpr uint32_t kInkling2McuAttnSplits = 16u;
inline constexpr uint32_t kInkling2McuHistoryRing = 16u;
inline constexpr uint32_t kInkling2McuLmHeadBlocks = 128u;
inline constexpr uint32_t kInkling2McuLmTopKPerBlock = 4u;
inline constexpr uint32_t kInkling2McuDefaultBurst = 16u;
inline constexpr uint32_t kInkling2McuMaxBurst = 256u;
inline constexpr uint32_t kInkling2McuMetaH3Win = ::shelf::runtime::gpu_mcu::kMcuMetaH3Win;
inline constexpr uint32_t kInkling2McuMetaRepHist = ::shelf::runtime::gpu_mcu::kMcuMetaRepHist;
inline constexpr uint32_t kInkling2McuMetaBitmapWords = ::shelf::runtime::gpu_mcu::kMcuMetaBitmapWords;
inline constexpr uint32_t kInkling2McuMetaRingCap = ::shelf::runtime::gpu_mcu::kMcuMetaRingCap;
inline constexpr uint32_t kInkling2McuMaxSnapshots = ::shelf::runtime::gpu_mcu::kMcuMetaMaxSnapshots;
inline constexpr uint32_t kInkling2McuMaxBranchBan = ::shelf::runtime::gpu_mcu::kMcuMetaMaxBranchBan;
inline constexpr uint32_t kInkling2SwaRewindMargin = 256u;
inline constexpr uint32_t kInkling2McuConvSnapTaps = kInkling2McuTaps - 1u;
inline constexpr uint32_t kInkling2McuConvSnapRowElems =
    2u * kInkling2McuKvWidth + 2u * kInkling2McuHidden;
inline constexpr uint32_t kInkling2McuConvSnapVisitElems =
    kInkling2McuConvSnapTaps * kInkling2McuConvSnapRowElems;
inline constexpr uint32_t kInkling2McuConvSnapSlotElems =
    kInkling2McuVisits * kInkling2McuConvSnapVisitElems;

inline constexpr uint32_t kInkling2McuMetaDecisionContinue =
    ::shelf::runtime::gpu_mcu::kMcuMetaDecisionContinue;
inline constexpr uint32_t kInkling2McuMetaDecisionAbstainCap =
    ::shelf::runtime::gpu_mcu::kMcuMetaDecisionAbstainCap;
inline constexpr uint32_t kInkling2McuMetaDecisionAbstainDrift =
    ::shelf::runtime::gpu_mcu::kMcuMetaDecisionAbstainDrift;
inline constexpr uint32_t kInkling2McuMetaDecisionMidProbeAbort =
    ::shelf::runtime::gpu_mcu::kMcuMetaDecisionMidProbeAbort;
inline constexpr uint32_t kInkling2McuMetaDecisionRewindBranch =
    ::shelf::runtime::gpu_mcu::kMcuMetaDecisionRewindBranch;
inline constexpr uint32_t kInkling2McuMetaDecisionStopToAnswer =
    ::shelf::runtime::gpu_mcu::kMcuMetaDecisionStopToAnswer;
inline constexpr uint32_t kInkling2McuMidTapVisit0 = 22u;
inline constexpr uint32_t kInkling2McuMidTapVisit1 = 40u;
inline constexpr uint32_t kInkling2McuMidSplitStep = (kInkling2McuMidTapVisit1 + 1u) * 4u;
inline constexpr uint32_t kInkling2McuCorePass2BeginStep = 30u * 4u;
inline constexpr uint32_t kInkling2McuCoreEndStep = 42u * 4u;
inline constexpr uint32_t kInkling2McuTotalBackboneSteps = kInkling2McuVisits * 4u + 1u;

using Inkling2McuMetaPolicy = ::shelf::runtime::gpu_mcu::McuMetaGuardPolicy;
using Inkling2McuMetaState = ::shelf::runtime::gpu_mcu::McuMetaGuardState;
using Inkling2McuMetaFrame = ::shelf::runtime::gpu_mcu::McuMetaStateFrame;
using Inkling2McuSnapshotMeta = ::shelf::runtime::gpu_mcu::McuMetaSnapshotMeta;
using Inkling2McuLatentPolicy = ::shelf::runtime::gpu_mcu::McuLatentLoopPolicy;
using Inkling2McuLatentState = ::shelf::runtime::gpu_mcu::McuLatentLoopState;
using Inkling2McuSidecarPolicy = ::shelf::runtime::gpu_mcu::McuSidecarPolicy;
using Inkling2McuSidecarState = ::shelf::runtime::gpu_mcu::McuSidecarState;
using Inkling2McuSidecarWeights = ::shelf::runtime::gpu_mcu::McuSidecarWeights;
using Inkling2McuSidecarV5Weights = ::shelf::runtime::gpu_mcu::McuSidecarV5Weights;

inline constexpr const char* kGpuMcuInkling2Exl3BackboneSymbol =
    "shelf_gpu_mcu_inkling2_exl3_decode_backbone";
inline constexpr const char* kGpuMcuInkling2Exl3LmHeadLogitsSymbol =
    "shelf_gpu_mcu_inkling2_exl3_lm_head_logits";
inline constexpr const char* kGpuMcuInkling2Exl3LmHeadArgmaxSymbol =
    "shelf_gpu_mcu_inkling2_exl3_lm_head_argmax";
inline constexpr const char* kGpuMcuInkling2Exl3LoopStepSymbol =
    "shelf_gpu_mcu_inkling2_exl3_loop_step";
inline constexpr const char* kGpuMcuInkling2Exl3ConvSnapSymbol =
    "shelf_gpu_mcu_inkling2_exl3_conv_snapshot";

struct Inkling2McuVisitDesc {
    uint32_t physical;
    uint32_t pass;
    uint32_t cache_slot;
    uint8_t sliding;
    uint8_t starts_block;
    uint8_t restart;
    uint8_t reserved;
};

struct Inkling2McuExl3DenseDesc {
    const uint32_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    uint32_t n;
    uint32_t k;
};

struct Inkling2McuExl3ExpertDesc {
    const uint32_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    uint64_t trellis_stride_u32;
    uint32_t n;
    uint32_t k;
};

struct Inkling2McuLayerDesc {
    const float* attn_query[3];
    const float* mlp_query;
    const float* attn_message;
    const float* kv_message;
    const float* router_bias;
    const bf16_t* attn_norm[3];
    const bf16_t* mlp_norm;
    const bf16_t* r;
    const bf16_t* gate;
    const int8_t* gate_codes;
    const fp16_t* gate_scales;
    const bf16_t* sink;
    const bf16_t* q_scale;
    const bf16_t* r_scale;
    const bf16_t* relative;
    const bf16_t* attn_conv;
    const bf16_t* mlp_conv;
    const bf16_t* k_conv;
    const bf16_t* v_conv;
    const bf16_t* k_taps;
    const bf16_t* v_taps;
    const bf16_t* router;
    gpu_ops::Controller controllers[4];
    Inkling2McuExl3DenseDesc proj_q;
    Inkling2McuExl3DenseDesc proj_k;
    Inkling2McuExl3DenseDesc proj_v;
    Inkling2McuExl3DenseDesc proj_o;
    Inkling2McuExl3ExpertDesc exp_w13;
    Inkling2McuExl3ExpertDesc exp_w2;
};

struct Inkling2McuStateDesc {
    bf16_t* key;
    bf16_t* value;
    uint16_t* k_rot_codes;
    uint16_t* k_rot_scales;
    uint16_t* v_rot_codes;
    uint16_t* v_rot_scales;
    bf16_t* k_conv;
    bf16_t* v_conv;
    bf16_t* attn_conv;
    bf16_t* mlp_conv;
    int32_t capacity;
    int32_t window;
};

struct alignas(64) Inkling2McuCtrl {
    uint64_t arrival;
    uint64_t flag;
    float router_logits[kInkling2McuExperts];
    int32_t sel_expert[kInkling2McuTopK];
    float sel_weight[kInkling2McuTopK];
    float blend_partial_sq[3][18];
    float mix_partial[3][14][18];
    uint32_t error_word;
    uint32_t saved_block;
    uint32_t pad[2];
};

struct Inkling2McuDecodeArgs {
    const Inkling2McuLayerDesc* layers;
    const Inkling2McuVisitDesc* visits;
    const Inkling2McuStateDesc* states;
    const bf16_t* embed_bf16;
    const int8_t* embed_codes;
    const fp16_t* embed_scales;
    const bf16_t* embed_norm;
    const bf16_t* final_norm;
    const float* output_query;
    const uint16_t* unembed_suh;
    const uint32_t* control;
    Inkling2McuCtrl* ctrl;

    float* stack;
    float* prelude;
    float* bank;
    float* decode_mixed;
    float* decode_message;
    float* decode_rank;
    bf16_t* decode_pair;
    float* blend_dest;
    bf16_t* attn;
    bf16_t* mlp;
    float* q;
    float* k;
    float* v;
    float* r;
    float* gate;
    float* sink;
    float* k_taps;
    float* v_taps;
    float* attention_partial;
    bf16_t* attended;
    float* conv_out;
    bf16_t* active;
    float* expert_out;
    float* yprime_split;
    uint32_t* q_codes;
    float* q_scales;
    uint32_t* head_q_codes;
    float* head_q_scales;

    float norm_eps;
    float log_scaling_alpha;
    float log_scaling_floor;
    float qk_clip;
    float rel_clip;
    float gate_softcap;
    float up_softcap;
    float route_scale;
    int32_t kernel_size;
    int32_t window;
    int32_t extent;
    uint32_t normalize_values;
    uint32_t unpadded_vocab;
    uint32_t step_begin;
    uint32_t step_end;
    float* meta_h3_cur;
    float* meta_v22_cur;
    float* meta_v40_cur;
};

struct Inkling2McuLmHeadArgs {
    const uint32_t* trellis;
    const uint16_t* svh;
    const uint32_t* q_codes;
    const float* q_scales;
    float* logits_out;
    float* block_max_val;
    int32_t* block_max_id;
    float* block_z;
    float* block_s;
    uint32_t vocab;
    uint32_t unpadded_vocab;
    uint32_t hidden;
    uint32_t num_blocks;
    float logit_softcap;
};

struct Inkling2McuLoopStepArgs {
    const float* block_max_val;
    const int32_t* block_max_id;
    uint32_t* control_dev;
    uint32_t* output_ring;
    uint32_t* steps_done;
    uint32_t* loop_continue_flag;
    uint32_t* error_word;
    uint64_t* rng_state;
    const uint32_t* branch_ban_tokens;
    uint32_t* branch_ban_count;
    float* branch_temp_boost;
    uint32_t* branch_boost_rem;
    uint32_t* last_input_token;
    uint32_t* last_pos;
    uint32_t num_blocks;
    uint32_t max_steps;
    uint32_t eos_token;
    uint32_t has_eos;
    uint32_t pos_limit;
    uint32_t unpadded_vocab;
    float temperature;
    float top_p;
    uint32_t top_k;
    uint32_t pad;
};

struct Inkling2McuConvSnapArgs {
    const Inkling2McuStateDesc* states;
    bf16_t* snap_conv_buf;
    const uint32_t* mode_ptr;
    const uint32_t* slot_ptr;
    const uint32_t* pos_ptr;
    uint32_t max_snapshots;
    uint32_t pad;
};

}
