#pragma once

#include <shelf/components/tp/p2p_protocol_contract.h>
#include <shelf/core/memory/types.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/types/device_batch_context.h>

#include <cstddef>
#include <cstdint>

namespace shelf::muse_glimmer {

enum MuseProjIndex : std::uint32_t {
    kMuseQ = 0u,
    kMuseK = 1u,
    kMuseV = 2u,
    kMuseAttnGate = 3u,
    kMuseO = 4u,
    kMuseMlpGate = 5u,
    kMuseMlpUp = 6u,
    kMuseMlpDown = 7u,
    kMuseProjCount = 8u,
};

struct MuseGlimmerLayerDesc {
    const std::uint16_t* trellis[kMuseProjCount];
    const std::uint16_t* suh[kMuseProjCount];
    const std::uint16_t* svh[kMuseProjCount];
    const bf16_t* input_layernorm;
    const bf16_t* post_attention_layernorm;
    const bf16_t* pre_feedforward_layernorm;
    const bf16_t* post_feedforward_layernorm;
    std::uint32_t bits[kMuseProjCount];
    std::uint32_t splits[kMuseProjCount];
    std::uint32_t sliding_window;
    std::uint32_t rope_table_index;
    std::uint32_t apply_rope;
    std::uint32_t global_layer_index;
    std::uint32_t swa_layer_index;
    std::uint32_t kv_layer_index;
};

inline constexpr std::uint32_t kMuseMcuMaxTaps = 8u;

inline constexpr const char* kMuseMcuSymPreAttnNormQ4 = "shelf_muse_mcu_pre_attn_norm_q4";
inline constexpr const char* kMuseMcuSymGemm5Qkv = "shelf_muse_mcu_gemm5_qkv";
inline constexpr const char* kMuseMcuSymGemm5QkvM32 = "shelf_muse_mcu_gemm5_qkv_m32";
inline constexpr const char* kMuseMcuSymGemm5Gate = "shelf_muse_mcu_gemm5_gate";
inline constexpr const char* kMuseMcuSymGemm5GateM32 = "shelf_muse_mcu_gemm5_gate_m32";
inline constexpr const char* kMuseMcuSymQkvRotAppendK5 = "shelf_muse_mcu_qkv_rot_append_k5";
inline constexpr const char* kMuseMcuSymQkvRotAppendK4 = "shelf_muse_mcu_qkv_rot_append_k4";
inline constexpr const char* kMuseMcuSymQkvRotAppendBf16 = "shelf_muse_mcu_qkv_rot_append_bf16";
inline constexpr const char* kMuseMcuSymAttnSplitK5 = "shelf_muse_mcu_attn_split_k5";
inline constexpr const char* kMuseMcuSymAttnSplitK4 = "shelf_muse_mcu_attn_split_k4";
inline constexpr const char* kMuseMcuSymAttnVerifyK5 = "shelf_muse_mcu_attn_verify_k5";
inline constexpr const char* kMuseMcuSymAttnVerifyK4 = "shelf_muse_mcu_attn_verify_k4";
inline constexpr const char* kMuseMcuSymAttnSplitBf16 = "shelf_muse_mcu_attn_split_bf16";
inline constexpr const char* kMuseMcuSymAttnReduceGateQ = "shelf_muse_mcu_attn_reduce_gate_q";
inline constexpr const char* kMuseMcuSymGemm5O = "shelf_muse_mcu_gemm5_o";
inline constexpr const char* kMuseMcuSymGemm5OM32 = "shelf_muse_mcu_gemm5_o_m32";
inline constexpr const char* kMuseMcuSymPostAttnResPreFfNormQ2 = "shelf_muse_mcu_post_attn_res_pre_ff_norm_q2";
inline constexpr const char* kMuseMcuSymGemm4MlpGu = "shelf_muse_mcu_gemm4_mlp_gu";
inline constexpr const char* kMuseMcuSymGemm4MlpGuM32 = "shelf_muse_mcu_gemm4_mlp_gu_m32";
inline constexpr const char* kMuseMcuSymSwigluQuant = "shelf_muse_mcu_swiglu_quant";
inline constexpr const char* kMuseMcuSymGemm4MlpDown = "shelf_muse_mcu_gemm4_mlp_down";
inline constexpr const char* kMuseMcuSymGemm4MlpDownM32 = "shelf_muse_mcu_gemm4_mlp_down_m32";
inline constexpr const char* kMuseMcuSymPostFfTapNextPreAttn = "shelf_muse_mcu_post_ff_tap_next_pre_attn";
inline constexpr const char* kMuseMcuSymTailLmHead6 = "shelf_muse_mcu_tail_lm_head6";
inline constexpr const char* kMuseMcuSymTailLmHead6M32 = "shelf_muse_mcu_tail_lm_head6_m32";
inline constexpr const char* kMuseMcuSymTailHsFwd = "shelf_muse_mcu_tail_hs_fwd";
inline constexpr const char* kMuseMcuSymTailHsFwdM32 = "shelf_muse_mcu_tail_hs_fwd_m32";
inline constexpr const char* kMuseMcuSymTailHsPick = "shelf_muse_mcu_tail_hs_pick";
inline constexpr const char* kMuseMcuSymTailHsRefine6 = "shelf_muse_mcu_tail_hs_refine6";
inline constexpr const char* kMuseMcuSymTailHsRefine6M32 = "shelf_muse_mcu_tail_hs_refine6_m32";
inline constexpr const char* kMuseMcuSymTailSampleStochHs = "shelf_muse_mcu_tail_sample_stoch_hs";
inline constexpr const char* kMuseMcuSymTailSampleStochFull = "shelf_muse_mcu_tail_sample_stoch_full";
inline constexpr const char* kMuseMcuSymTailSampleRewind = "shelf_muse_mcu_tail_sample_rewind";
inline constexpr const char* kMuseMcuSymLoopLoraPrep = "shelf_muse_mcu_loop_lora_prep";
inline constexpr const char* kMuseMcuSymSleepLoraRenorm = "shelf_muse_mcu_sleep_lora_renorm";
inline constexpr const char* kMuseMcuSymQsaProj = "shelf_muse_mcu_qsa_proj";
inline constexpr const char* kMuseMcuSymQsaScore = "shelf_muse_mcu_qsa_score";
inline constexpr const char* kMuseMcuSymQsaSelect = "shelf_muse_mcu_qsa_select";
inline constexpr const char* kMuseMcuSymShallowPleInject = "shelf_muse_mcu_shallow_ple_inject";
inline constexpr const char* kMuseMcuSymDStreamerPrep = "shelf_muse_mcu_dstreamer_prep";

inline constexpr std::uint32_t kMuseMcuQsaGlobalLayers = 13u;
inline constexpr std::uint32_t kMuseMcuQsaQHeads = 4u;
inline constexpr std::uint32_t kMuseMcuQsaHeadDim = 128u;
inline constexpr std::uint32_t kMuseMcuQsaMaxSelPages = 2048u;
inline constexpr std::uint32_t kMuseMcuQsaScoreCtas = 16u;

inline constexpr std::uint32_t kMuseMcuMaxKvMaskSpans = 8u;
inline constexpr std::uint32_t kMuseMcuMaxLoopExtraPasses = 2u;
inline constexpr std::uint32_t kMuseMcuDefaultLoopStart = 24u;
inline constexpr std::uint32_t kMuseMcuDefaultLoopEnd = 36u;
inline constexpr std::uint32_t kMuseMcuMaxLoraRank = 32u;
inline constexpr std::uint32_t kMuseMcuTapProjDim = 64u;
inline constexpr std::uint32_t kMuseMcuNodeFlagReadOnlyKv = 1u << 0u;

inline constexpr std::uint32_t kMuseMcuMaxRows = 32u;
inline constexpr std::uint32_t kMuseMcuAttnRowChunk = 8u;
inline constexpr std::uint32_t kMuseMcuMaxLayers = 64u;
inline constexpr std::uint32_t kMuseMcuHidden = 6656u;
inline constexpr std::uint32_t kMuseMcuQuery = 4096u;
inline constexpr std::uint32_t kMuseMcuKv = 256u;
inline constexpr std::uint32_t kMuseMcuQkvTotal = kMuseMcuQuery + kMuseMcuKv + kMuseMcuKv;
inline constexpr std::uint32_t kMuseMcuInter = 19968u;
inline constexpr std::uint32_t kMuseMcuHeadDim = 128u;
inline constexpr std::uint32_t kMuseMcuQHeads = 32u;
inline constexpr std::uint32_t kMuseMcuKvHeads = 2u;
inline constexpr std::uint32_t kMuseMcuQPerKv = 16u;
inline constexpr std::uint32_t kMuseMcuAttnSplits = 16u;
inline constexpr std::uint32_t kMuseMcuAttnMaxSplits = 128u;
inline constexpr std::uint32_t kMuseMcuAttnMaxRowSplits = 1024u;
inline constexpr std::uint32_t kMuseMcuAttnPartSlots =
    kMuseMcuAttnMaxRowSplits * kMuseMcuQHeads;
inline constexpr std::uint32_t kMuseMcuLmMaxGroups = 1600u;
inline constexpr std::uint32_t kMuseMcuHsMaxUnique = 1024u;

inline constexpr std::uint32_t kMuseMcuQkvSplits = 4u;
inline constexpr std::uint32_t kMuseMcuGateSplits = 4u;
inline constexpr std::uint32_t kMuseMcuOSplits = 2u;
inline constexpr std::uint32_t kMuseMcuMlpGuSplits = 2u;
inline constexpr std::uint32_t kMuseMcuMlpDownSplits = 4u;

inline constexpr std::uint32_t kMuseMcuTpRowPayloadBytes = kMuseMcuHidden * sizeof(bf16_t);
inline constexpr std::uint32_t kMuseMcuTpRowMaskBytes =
    (kMuseMcuTpRowPayloadBytes >> 4u) * sizeof(std::uint32_t);
inline constexpr std::uint32_t kMuseMcuTpSlotStrideBytes =
    kMuseMcuTpRowPayloadBytes + kMuseMcuTpRowMaskBytes;
inline constexpr std::size_t kMuseMcuTpArgmaxPayloadBytes =
    static_cast<std::size_t>(kMuseMcuMaxRows) * 16u;
inline constexpr std::size_t kMuseMcuTpArgmaxMaskBytes =
    static_cast<std::size_t>(kMuseMcuMaxRows) * sizeof(std::uint32_t);
inline constexpr std::size_t kMuseMcuTpArgmaxSlotBytes =
    ((kMuseMcuTpArgmaxPayloadBytes + kMuseMcuTpArgmaxMaskBytes + 63u) / 64u) * 64u;
inline constexpr std::size_t kMuseMcuTpArgmaxBaseOffset =
    2u * static_cast<std::size_t>(kMuseMcuMaxRows) * kMuseMcuTpSlotStrideBytes;
inline constexpr std::size_t kMuseMcuTpInboxMinBytes =
    kMuseMcuTpArgmaxBaseOffset + 2u * kMuseMcuTpArgmaxSlotBytes;
static_assert((kMuseMcuTpRowPayloadBytes % 64u) == 0u);
static_assert((kMuseMcuTpSlotStrideBytes % 64u) == 0u);
static_assert(kMuseMcuTpInboxMinBytes <= ::shelf::runtime::kTpFgInboxBytes);

struct alignas(64) MuseMcuControlState {
    float last_min_margin = 0.0f;
    float last_top1_val = 0.0f;
    float last_top2_val = 0.0f;
    float last_approx_entropy = 0.0f;
    std::int32_t last_top1_id = 0;
    std::uint32_t last_rows = 0u;
    std::uint64_t steps_executed = 0u;
    float tap_l2_mid = 0.0f;
    float tap_l2_deep = 0.0f;
    float tap_cos_mid_deep = 1.0f;
    std::uint32_t reserved0 = 0u;
    float tap_proj_mid[kMuseMcuTapProjDim]{};
    float tap_proj_deep[kMuseMcuTapProjDim]{};
};

struct alignas(256) MuseMcuWorkspace {
    alignas(128) std::uint32_t kv_centroid_done[kMuseMcuMaxLayers];
    alignas(16) bf16_t hidden[kMuseMcuMaxRows][kMuseMcuHidden];
    alignas(16) bf16_t norm[kMuseMcuMaxRows][kMuseMcuHidden];
    alignas(16) bf16_t q_ready[kMuseMcuMaxRows][kMuseMcuQuery];
    alignas(16) float q_rot[kMuseMcuMaxRows][kMuseMcuQuery];
    alignas(16) bf16_t k_ready[kMuseMcuMaxRows][kMuseMcuKv];
    alignas(16) bf16_t v_buf[kMuseMcuMaxRows][kMuseMcuKv];
    alignas(16) std::int8_t codes[4][kMuseMcuInter / 128u][8u][2u][kMuseMcuMaxRows][8u];
    alignas(16) float scales[4][kMuseMcuInter / 128u][kMuseMcuMaxRows];
    alignas(16) float accum_qkv[kMuseMcuQkvSplits][kMuseMcuMaxRows][kMuseMcuQkvTotal];
    alignas(16) float accum_gate[kMuseMcuGateSplits][kMuseMcuMaxRows][kMuseMcuQuery];
    alignas(16) float accum_o[kMuseMcuOSplits][kMuseMcuMaxRows][kMuseMcuHidden];
    alignas(16) float accum_mlp_gu[kMuseMcuMlpGuSplits][kMuseMcuMaxRows][kMuseMcuInter * 2u];
    alignas(16) float accum_mlp_down[kMuseMcuMlpDownSplits][kMuseMcuMaxRows][kMuseMcuHidden];
    alignas(16) float attn_out_part[kMuseMcuAttnPartSlots][kMuseMcuHeadDim];
    alignas(16) float attn_m_part[kMuseMcuAttnPartSlots];
    alignas(16) float attn_l_part[kMuseMcuAttnPartSlots];
    alignas(16) float lm_top1_val[kMuseMcuMaxRows][kMuseMcuLmMaxGroups];
    alignas(16) std::int32_t lm_top1_id[kMuseMcuMaxRows][kMuseMcuLmMaxGroups];
    alignas(16) float lm_top2_val[kMuseMcuMaxRows][kMuseMcuLmMaxGroups];
    alignas(128) std::uint32_t hs_unique_count;
    alignas(16) float lm_gbias[kMuseMcuHidden / 128u][kMuseMcuMaxRows];
    alignas(16) float hs_bmax[kMuseMcuMaxRows][kMuseMcuLmMaxGroups];
    alignas(16) std::uint32_t hs_unique_blocks[kMuseMcuHsMaxUnique];
    alignas(16) std::uint32_t hs_row_masks[kMuseMcuHsMaxUnique];
};

struct alignas(64) MuseMcuDynamicArgs {
    MuseMcuWorkspace* workspace = nullptr;
    const std::int32_t* token_ids = nullptr;
    const bf16_t* embed_bf16 = nullptr;
    const std::int8_t* embed_i8_codes = nullptr;
    const std::uint16_t* embed_i8_scales = nullptr;
    std::uint32_t embed_vocab = 0u;
    std::uint32_t embed_vocab_offset = 0u;
    std::uint32_t use_fused_embed = 0u;
    const bf16_t* input = nullptr;
    bf16_t* output_hidden = nullptr;
    const MuseGlimmerLayerDesc* layers = nullptr;
    const double* rope_inv_freq = nullptr;
    std::uint32_t rope_table_stride = 0u;
    const std::uint32_t* positions = nullptr;
    const std::uint32_t* rope_positions = nullptr;
    const std::uint32_t* tree_anc_offsets = nullptr;
    const std::uint32_t* tree_anc_positions = nullptr;
    const std::uint32_t* tree_committed_end_rows = nullptr;
    std::uint32_t tree_committed_end = 0u;
    std::uint32_t has_tree_mask = 0u;
    const std::uint32_t* has_tree_mask_dev = nullptr;
    const std::uint32_t* slots = nullptr;
    state::SequenceBlockTableDeviceView table{};
    state::PagedKVPoolRotG4View kv_rotg4{};
    state::PagedKVPoolBF16View kv_bf16{};
    state::PagedKVPoolRotG4View swa_kv_rotg4{};
    state::PagedKVPoolBF16View swa_kv_bf16{};
    std::uint32_t swa_ring_pages = 0u;
    std::uint32_t kv_is_rotg4 = 0u;
    std::uint32_t kv_k_bits = 5u;
    std::uint32_t attn_splits_swa = 1u;
    std::uint32_t attn_splits_global = 1u;
    std::uint32_t verify_group_count = 0u;
    std::uint8_t verify_group_row_begin[kMuseMcuMaxRows]{};
    std::uint8_t verify_group_row_count[kMuseMcuMaxRows]{};
    std::uint32_t rows = 0u;
    std::uint32_t layer_count = 0u;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float sm_scale = 0.0f;
    std::uint32_t tap_count = 0u;
    std::uint32_t tap_layers[kMuseMcuMaxTaps]{};
    bf16_t* tap_outputs[kMuseMcuMaxTaps]{};
    std::uint8_t* sparse_k_min_fp8 = nullptr;
    std::uint8_t* sparse_k_max_fp8 = nullptr;
    std::uint32_t sparse_num_global_layers = 0u;
    std::uint32_t sparse_kv_num_pages = 0u;
    const bf16_t* final_norm_param = nullptr;
    const std::uint16_t* lm_trellis = nullptr;
    const std::uint16_t* lm_suh = nullptr;
    const std::uint16_t* lm_svh = nullptr;
    std::uint32_t lm_bits = 6u;
    std::uint32_t lm_head_rows = 0u;
    std::uint32_t lm_vocab_offset = 0u;
    std::uint32_t lm_vocab_parallel = 0u;
    std::uint32_t lm_argmax_slot = 0u;
    std::uint32_t vocab_size = 0u;
    const void* hs_codes = nullptr;
    const std::uint16_t* hs_scales = nullptr;
    std::uint32_t use_head_screen = 0u;
    std::uint32_t hs_hot = 32u;
    std::uint32_t hs_max_unique = 0u;
    float output_multiplier = 1.0f;
    float final_logit_softcapping = 0.0f;
    std::uint32_t run_lm_head = 0u;
    std::uint32_t write_logits = 0u;
    std::uint32_t write_refined_logits = 0u;
    std::uint32_t write_sampled = 0u;
    std::uint32_t stochastic_enabled = 0u;
    std::uint32_t output_rows = 0u;
    const std::uint32_t* output_indices = nullptr;
    const ::shelf::runtime::DeviceSamplingParams* output_sampling_params = nullptr;
    bf16_t* selected_out = nullptr;
    float* logits_out = nullptr;
    std::int32_t* sampled_out = nullptr;
    MuseMcuControlState* ctrl = nullptr;
    std::uint32_t* error_word = nullptr;
    std::uint32_t tp_size = 1u;
    std::uint32_t tp_rank = 0u;
    std::uint32_t tp_seq_base = 0u;
    std::uint32_t local_q_heads = kMuseMcuQHeads;
    std::uint32_t local_kv_heads = kMuseMcuKvHeads;
    std::uint32_t local_query = kMuseMcuQuery;
    std::uint32_t local_kv = kMuseMcuKv;
    std::uint32_t local_inter = kMuseMcuInter;
    void* tp_my_inbox = nullptr;
    void* tp_peer_inbox = nullptr;
    std::uint32_t* tp_aborted = nullptr;
    float global_attn_scale_mult = 1.0f;
    float ach_prompt_bias = 0.0f;
    std::uint32_t ach_prompt_end = 0u;
    std::uint32_t kv_mask_span_count = 0u;
    std::uint32_t kv_mask_begin[kMuseMcuMaxKvMaskSpans]{};
    std::uint32_t kv_mask_end[kMuseMcuMaxKvMaskSpans]{};
    std::uint32_t tap_telemetry_enabled = 0u;
    const bf16_t* loop_lora_a = nullptr;
    const bf16_t* loop_lora_b = nullptr;
    std::uint32_t loop_lora_rank = 0u;
    std::uint32_t loop_lora_slots = 0u;
    float loop_lora_scale = 0.0f;
    const bf16_t* sleep_lora_a = nullptr;
    const bf16_t* sleep_lora_b = nullptr;
    std::uint32_t sleep_lora_rank = 0u;
    std::uint32_t sleep_lora_slots = 0u;
    float sleep_lora_scale = 0.0f;
    std::uint32_t qsa_active = 0u;
    const std::int8_t* qsa_w_q = nullptr;
    const float* qsa_w_q_scale = nullptr;
    const std::int8_t* qsa_w_k = nullptr;
    const float* qsa_w_k_scale = nullptr;
    const float* qsa_q_ln = nullptr;
    const float* qsa_k_ln = nullptr;
    const float* qsa_head_scale = nullptr;
    const float* qsa_head_bias = nullptr;
    std::int8_t* qsa_k_cache_i8 = nullptr;
    float* qsa_k_cache_scale = nullptr;
    float* qsa_k_partial = nullptr;
    float* qsa_q_scratch = nullptr;
    float* qsa_score_scratch = nullptr;
    float* qsa_cta_sum_scratch = nullptr;
    std::uint32_t* qsa_sel_pages = nullptr;
    std::uint32_t* qsa_sel_page_counts = nullptr;
    std::uint32_t* qsa_fallback_flags = nullptr;
    std::uint64_t* qsa_stats = nullptr;
    std::uint32_t qsa_max_sequences = 0u;
    std::uint32_t qsa_max_blocks = 0u;
    std::uint32_t qsa_sink_blocks = 16u;
    std::uint32_t qsa_local_blocks = 128u;
    std::uint32_t qsa_budget_blocks = 512u;
    std::uint32_t qsa_min_sparse_tokens = 4096u;
    float qsa_fallback_mass_th = 0.72f;
    std::uint32_t qsa_force_full_ga = 0u;
    const bf16_t* shallow_ple_e_conv = nullptr;
    const bf16_t* shallow_ple_w_val = nullptr;
    const bf16_t* shallow_ple_w_key = nullptr;
    const bf16_t* shallow_ple_w_q = nullptr;
    std::uint32_t shallow_ple_dim = 0u;
    std::uint32_t shallow_ple_gate_dim = 0u;
    float shallow_ple_alpha = 0.0f;
    float shallow_ple_gate_scale = 1.0f;
    float shallow_ple_gate_bias = 0.0f;
    std::uint32_t dstreamer_active = 0u;
    const bf16_t* dstreamer_pos_emb = nullptr;
    const bf16_t* dstreamer_cond_a = nullptr;
    const bf16_t* dstreamer_cond_b = nullptr;
    bf16_t* dstreamer_anchor_hidden = nullptr;
    std::uint32_t dstreamer_cond_rank = 0u;
    std::int32_t dstreamer_mask_token_id = 201818;
    float dstreamer_alpha = 1.0f;
    std::uint32_t global_pos_offset = 0u;
    std::uint32_t crystal_slot = UINT32_MAX;
    std::uint32_t crystal_global_drop = 0u;
    std::uint32_t crystal_swa_floor = 0u;
    float crystal_mass_bias = 0.0f;
    const float* crystal_mass_k = nullptr;
    const float* crystal_mass_v = nullptr;
};

struct alignas(64) MuseMcuLayerNodeArgs {
    const MuseMcuDynamicArgs* dyn = nullptr;
    std::uint32_t layer_idx = 0u;
    std::uint32_t tap_slot = 0xFFFFFFFFu;
    std::uint32_t flags = 0u;
    std::uint32_t aux_slot = 0u;
};

}
