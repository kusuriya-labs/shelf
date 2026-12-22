#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/types/device_batch_context.h>
#include <shelf/models/muse_glimmer/kernels/megakernel.h>
#include <shelf/models/muse_glimmer/kernels/verify_megakernel.h>

#include <cstddef>
#include <cstdint>

namespace shelf::muse_glimmer {

inline constexpr const char* kSplitMcuSymPreAttnNormQ4 = "shelf_muse_split_pre_attn_norm_q4";
inline constexpr const char* kSplitMcuSymGemm5Qkv = "shelf_muse_split_gemm5_qkv";
inline constexpr const char* kSplitMcuSymGemm5Gate = "shelf_muse_split_gemm5_gate";
inline constexpr const char* kSplitMcuSymQkvRotAppendK5 = "shelf_muse_split_qkv_rot_append_k5";
inline constexpr const char* kSplitMcuSymQkvRotAppendK4 = "shelf_muse_split_qkv_rot_append_k4";
inline constexpr const char* kSplitMcuSymQkvRotAppendBf16 = "shelf_muse_split_qkv_rot_append_bf16";
inline constexpr const char* kSplitMcuSymSparseProtK5 = "shelf_muse_split_sparse_prot_k5";
inline constexpr const char* kSplitMcuSymSparseProtK4 = "shelf_muse_split_sparse_prot_k4";
inline constexpr const char* kSplitMcuSymSparseProtBf16 = "shelf_muse_split_sparse_prot_bf16";
inline constexpr const char* kSplitMcuSymSparseScore = "shelf_muse_split_sparse_score";
inline constexpr const char* kSplitMcuSymSparseSelect = "shelf_muse_split_sparse_select";
inline constexpr const char* kSplitMcuSymAttnSplitK5 = "shelf_muse_split_attn_split_k5";
inline constexpr const char* kSplitMcuSymAttnSplitK4 = "shelf_muse_split_attn_split_k4";
inline constexpr const char* kSplitMcuSymAttnSplitBf16 = "shelf_muse_split_attn_split_bf16";
inline constexpr const char* kSplitMcuSymAttnReduceGateQ = "shelf_muse_split_attn_reduce_gate_q";
inline constexpr const char* kSplitMcuSymGemm5O = "shelf_muse_split_gemm5_o";
inline constexpr const char* kSplitMcuSymPostAttnResGate = "shelf_muse_split_post_attn_res_gate";
inline constexpr const char* kSplitMcuSymPreFfNormQ2 = "shelf_muse_split_pre_ff_norm_q2";
inline constexpr const char* kSplitMcuSymGemm4MlpGu = "shelf_muse_split_gemm4_mlp_gu";
inline constexpr const char* kSplitMcuSymSwigluQuant = "shelf_muse_split_swiglu_quant";
inline constexpr const char* kSplitMcuSymGemm4MlpDown = "shelf_muse_split_gemm4_mlp_down";
inline constexpr const char* kSplitMcuSymPostFfNormRes = "shelf_muse_split_post_ff_norm_res";
inline constexpr const char* kSplitMcuSymTapCopy = "shelf_muse_split_tap_copy";
inline constexpr const char* kSplitMcuSymTailPrep = "shelf_muse_split_tail_prep";
inline constexpr const char* kSplitMcuSymTailLmHead6 = "shelf_muse_split_tail_lm_head6";
inline constexpr const char* kSplitMcuSymTailSampleRewind = "shelf_muse_split_tail_sample_rewind";
inline constexpr const char* kSplitMcuSymPostAttnResPreFfNormQ2 = "shelf_muse_split_post_attn_res_pre_ff_norm_q2";
inline constexpr const char* kSplitMcuSymPostFfTapNextPreAttn = "shelf_muse_split_post_ff_tap_next_pre_attn";
inline constexpr const char* kSplitMcuSymTailHsFwd = "shelf_muse_split_tail_hs_fwd";
inline constexpr const char* kSplitMcuSymTailHsPick = "shelf_muse_split_tail_hs_pick";
inline constexpr const char* kSplitMcuSymTailHsRefine6 = "shelf_muse_split_tail_hs_refine6";
inline constexpr const char* kSplitMcuSymTailSampleStochHs = "shelf_muse_split_tail_sample_stoch_hs";
inline constexpr const char* kSplitMcuSymTailSampleStochFull = "shelf_muse_split_tail_sample_stoch_full";

inline constexpr std::uint32_t kSplitMaxRows = 16u;
inline constexpr std::uint32_t kSplitAttnRowChunk = 8u;
inline constexpr std::uint32_t kSplitMaxLayers = 64u;
inline constexpr std::uint32_t kSplitHidden = 6656u;
inline constexpr std::uint32_t kSplitQuery = 4096u;
inline constexpr std::uint32_t kSplitKv = 256u;
inline constexpr std::uint32_t kSplitQkvTotal = kSplitQuery + kSplitKv + kSplitKv;
inline constexpr std::uint32_t kSplitInter = 19968u;
inline constexpr std::uint32_t kSplitHeadDim = 128u;
inline constexpr std::uint32_t kSplitQHeads = 32u;
inline constexpr std::uint32_t kSplitKvHeads = 2u;
inline constexpr std::uint32_t kSplitQPerKv = 16u;
inline constexpr std::uint32_t kSplitAttnSplits = 16u;
inline constexpr std::uint32_t kSplitRingCap = 2048u;
inline constexpr std::uint32_t kSplitMaxCtrlPages = 65536u;
inline constexpr std::uint32_t kSplitLmMaxGroups = 1600u;
inline constexpr std::uint32_t kSplitHsMaxUnique = 512u;

inline constexpr std::uint32_t kSplitQkvSplits = 4u;
inline constexpr std::uint32_t kSplitGateSplits = 4u;
inline constexpr std::uint32_t kSplitOSplits = 2u;
inline constexpr std::uint32_t kSplitMlpGuSplits = 2u;
inline constexpr std::uint32_t kSplitMlpDownSplits = 4u;

inline constexpr std::uint32_t kSplitFfnSkipOff = 0u;
inline constexpr std::uint32_t kSplitFfnSkipStatic = 1u;
inline constexpr std::uint32_t kSplitFfnSkipDynamic = 2u;

struct alignas(64) MuseSplitControlState {
    std::uint32_t sparse_mode = 1u;
    std::uint32_t full_fallback_steps = 0u;
    std::uint32_t sparse_fallback_enabled = 1u;
    std::uint32_t ffn_skip_mode = kSplitFfnSkipOff;
    std::uint32_t ffn_skip_active = 1u;
    std::uint32_t ffn_skip_min_layer = 4u;
    std::uint32_t ffn_skip_max_layer = 47u;
    std::uint32_t ffn_skip_stride = 2u;
    std::uint32_t ffn_skip_max_consec = 2u;
    std::uint32_t ffn_skip_protect_taps = 1u;
    std::uint32_t ffn_skip_rewind_enabled = 1u;
    std::uint32_t rewind_this_step = 0u;
    std::uint32_t force_rewind_once = 0u;
    std::uint32_t consec_skips = 0u;
    std::uint32_t used_sparse_this_step = 0u;
    std::uint32_t used_ffn_skip_this_step = 0u;
    float sparse_risk_thresh = 0.02f;
    float sparse_margin_thresh = 0.5f;
    float ffn_skip_rho_thresh = 0.08f;
    float ffn_skip_margin_thresh = 0.5f;
    float last_tail_risk = 0.0f;
    float last_min_margin = 0.0f;
    std::uint64_t steps_executed = 0u;
    std::uint64_t ffn_executed_layers = 0u;
    std::uint64_t ffn_skipped_layers = 0u;
    std::uint64_t sparse_fallbacks = 0u;
    std::uint64_t ffn_skip_rewinds = 0u;
    std::uint64_t total_rewinds = 0u;
    float layer_rho_sum[kSplitMaxLayers]{};
    std::uint32_t layer_rho_cnt[kSplitMaxLayers]{};
    std::uint32_t layer_skip_cnt[kSplitMaxLayers]{};
    std::uint32_t prof_enabled = 0u;
    std::uint32_t prof_last_stage = 0xFFFFFFFFu;
    std::uint64_t prof_last_tick = 0u;
    std::uint64_t prof_ticks[16]{};
};

struct alignas(256) MuseSplitWorkspace {
    alignas(128) std::uint32_t ring_tail[kSplitKvHeads];
    alignas(128) std::uint32_t ctrl_pass[kSplitKvHeads];
    alignas(128) float ctrl_hi[kSplitKvHeads];
    alignas(128) float base_lse[kSplitKvHeads][kSplitQPerKv];
    alignas(128) float tail_risk_max;
    alignas(128) std::uint32_t used_sparse_any;
    alignas(128) std::uint32_t layer_use_sparse;
    alignas(128) std::uint32_t skip_ffn_flags[kSplitMaxLayers];
    alignas(128) std::uint32_t post_attn_done[kSplitMaxLayers];
    alignas(128) std::uint32_t kv_centroid_done[kSplitMaxLayers];
    alignas(128) float post_attn_row_rho[kSplitMaxRows];
    alignas(128) std::uint32_t rewind_flag;
    alignas(16) std::uint32_t ring_pages[kSplitKvHeads][kSplitRingCap];
    alignas(16) float ctrl_scores[kSplitKvHeads][kSplitMaxCtrlPages];
    alignas(16) bf16_t hidden[kSplitMaxRows][kSplitHidden];
    alignas(16) bf16_t input_saved[kSplitMaxRows][kSplitHidden];
    alignas(16) bf16_t norm[kSplitMaxRows][kSplitHidden];
    alignas(16) bf16_t q_ready[kSplitMaxRows][kSplitQuery];
    alignas(16) float q_rot[kSplitMaxRows][kSplitQuery];
    alignas(16) bf16_t k_ready[kSplitMaxRows][kSplitKv];
    alignas(16) bf16_t v_buf[kSplitMaxRows][kSplitKv];
    alignas(16) std::int8_t codes[4][kSplitInter / 128u][8u][2u][kSplitMaxRows][8u];
    alignas(16) float scales[4][kSplitInter / 128u][kSplitMaxRows];
    alignas(16) float accum_qkv[kSplitQkvSplits][kSplitMaxRows][kSplitQkvTotal];
    alignas(16) float accum_gate[kSplitGateSplits][kSplitMaxRows][kSplitQuery];
    alignas(16) float accum_o[kSplitOSplits][kSplitMaxRows][kSplitHidden];
    alignas(16) float accum_mlp_gu[kSplitMlpGuSplits][kSplitMaxRows][kSplitInter * 2u];
    alignas(16) float accum_mlp_down[kSplitMlpDownSplits][kSplitMaxRows][kSplitHidden];
    alignas(16) float attn_out_part[kSplitMaxRows][kSplitQHeads][kSplitAttnSplits][kSplitHeadDim];
    alignas(16) float attn_m_part[kSplitMaxRows][kSplitQHeads][kSplitAttnSplits];
    alignas(16) float attn_l_part[kSplitMaxRows][kSplitQHeads][kSplitAttnSplits];
    alignas(16) float lm_top1_val[kSplitMaxRows][kSplitLmMaxGroups];
    alignas(16) std::int32_t lm_top1_id[kSplitMaxRows][kSplitLmMaxGroups];
    alignas(16) float lm_top2_val[kSplitMaxRows][kSplitLmMaxGroups];
    alignas(128) std::uint32_t hs_unique_count;
    alignas(16) float lm_gbias[kSplitHidden / 128u][kSplitMaxRows];
    alignas(16) float hs_bmax[kSplitMaxRows][kSplitLmMaxGroups];
    alignas(16) std::uint32_t hs_unique_blocks[kSplitHsMaxUnique];
    alignas(16) std::uint32_t hs_row_masks[kSplitHsMaxUnique];
};

struct alignas(64) MuseSplitDynamicArgs {
    MuseSplitWorkspace* workspace = nullptr;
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
    const std::uint32_t* slots = nullptr;
    state::SequenceBlockTableDeviceView table{};
    state::PagedKVPoolRotG4View kv_rotg4{};
    state::PagedKVPoolBF16View kv_bf16{};
    std::uint32_t kv_is_rotg4 = 0u;
    std::uint32_t kv_k_bits = 5u;
    std::uint32_t rows = 0u;
    std::uint32_t layer_count = 0u;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float sm_scale = 0.0f;
    std::uint32_t tap_count = 0u;
    std::uint32_t tap_layers[kMuseVerifyMaxTaps]{};
    bf16_t* tap_outputs[kMuseVerifyMaxTaps]{};
    bf16_t* sparse_k_centroid = nullptr;
    float* sparse_k_radius = nullptr;
    std::uint32_t sparse_num_global_layers = 0u;
    std::uint32_t sparse_kv_num_pages = 0u;
    std::uint32_t sparse_decode_enabled = 0u;
    std::uint32_t sparse_min_context = 4096u;
    std::uint32_t sparse_sink_pages = 4u;
    std::uint32_t sparse_local_pages = 64u;
    std::uint32_t sparse_topk_max_pages = 256u;
    std::uint32_t sparse_topk_auto_scale = 1u;
    float sparse_top_p_eps = 0.01f;
    const bf16_t* final_norm_param = nullptr;
    const std::uint16_t* lm_trellis = nullptr;
    const std::uint16_t* lm_suh = nullptr;
    const std::uint16_t* lm_svh = nullptr;
    std::uint32_t lm_bits = 6u;
    std::uint32_t lm_head_rows = 0u;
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
    MuseSplitControlState* ctrl = nullptr;
    std::uint32_t* error_word = nullptr;
};

struct alignas(64) MuseSplitLayerNodeArgs {
    const MuseSplitDynamicArgs* dyn = nullptr;
    std::uint32_t layer_idx = 0u;
    std::uint32_t tap_slot = 0xFFFFFFFFu;
    std::uint32_t reserved0 = 0u;
    std::uint32_t reserved1 = 0u;
};

}
