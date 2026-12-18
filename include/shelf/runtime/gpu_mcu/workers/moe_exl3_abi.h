#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/kernels/fused/hyper_connection.h>
#include <shelf/kernels/fused/moe/combine.h>
#include <shelf/kernels/fused/moe/plan_arrays.h>
#include <shelf/kernels/fused/ple_gather.h>
#include <shelf/kernels/fused/qsa_key_cache.h>
#include <shelf/kernels/fused/qwen4_35b/mtp_draft_megakernel.h>
#include <shelf/kernels/kv_types.h>
#include <shelf/kernels/optimized/attention/paged_attention.h>
#include <shelf/kernels/optimized/gdn/conv1d.h>
#include <shelf/kernels/optimized/gdn/recurrence.h>
#include <shelf/kernels/optimized/linear/exl3_family/types.h>
#include <shelf/kernels/optimized/qsa.h>
#include <shelf/runtime/gpu_mcu/infrastructure/worker_image.h>
#include <shelf/runtime/gpu_mcu/sampling/in_wgp_sampling_engine.h>

#include <cstdint>

namespace shelf::runtime::gpu_mcu {

inline constexpr const char* kGpuMcuMoeDecodePlan256Symbol =
    "shelf_gpu_mcu_moe_decode_plan_256";
inline constexpr const char* kGpuMcuMoeDecodePlan512Symbol =
    "shelf_gpu_mcu_moe_decode_plan_512";
inline constexpr const char* kGpuMcuBf16LinearPairR1Symbol =
    "shelf_gpu_mcu_bf16_exact_rows_pair_r1";
inline constexpr const char* kGpuMcuBf16LinearPairDynSymbol =
    "shelf_gpu_mcu_bf16_exact_rows_pair_dyn";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt1Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt1NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt1_nmajor";
inline constexpr const char* kGpuMcuExl3GateUpSwigluR8Nt2Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_r8_nt2";
inline constexpr const char* kGpuMcuExl3GateUpSwigluSplitKR8Symbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8";
inline constexpr const char* kGpuMcuExl3GateUpSwigluSplitKR8NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_splitk_r8_nmajor";
inline constexpr const char* kGpuMcuExl3GateUpSwigluReduceSymbol =
    "shelf_gpu_mcu_exl3_grouped_gate_up_swiglu_reduce";
inline constexpr const char* kGpuMcuExl3DownR8Nt1Symbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt1";
inline constexpr const char* kGpuMcuExl3DownR8Nt1NMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt1_nmajor";
inline constexpr const char* kGpuMcuExl3LinearR8Nt1PkNMajorSymbol =
    "shelf_gpu_mcu_exl3_grouped_linear_r8_nt1_pk_nmajor";
inline constexpr const char* kGpuMcuExl3DownR8Nt2Symbol =
    "shelf_gpu_mcu_exl3_grouped_down_r8_nt2";
inline constexpr const char* kGpuMcuMoeCombineVec8Symbol =
    "shelf_gpu_mcu_moe_combine_vec8";
inline constexpr const char* kGpuMcuMoeCombineHyperApplyHc4Symbol =
    "shelf_gpu_mcu_moe_combine_hyper_apply_hc4";
inline constexpr const char* kGpuMcuMoeCombineHyperApplyHc4RmsNormSymbol =
    "shelf_gpu_mcu_moe_combine_hyper_apply_hc4_rmsnorm";
inline constexpr const char* kGpuMcuHyperReadFusedR1Symbol =
    "shelf_gpu_mcu_hyper_read_fused_int8_w32_r1";
inline constexpr const char* kGpuMcuHyperApplyRmsNorm256Symbol =
    "shelf_gpu_mcu_hyper_apply_rmsnorm_256";
inline constexpr const char* kGpuMcuGdnConv1dSiluQkSymbol =
    "shelf_gpu_mcu_gdn_conv1d_silu_qk_fused";
inline constexpr const char* kGpuMcuGdnRecurrenceDecodeVecSymbol =
    "shelf_gpu_mcu_gdn_recurrence_decode_vec_v32_t128";
inline constexpr const char* kGpuMcuGdnNormSigmoidMulSymbol =
    "shelf_gpu_mcu_gdn_norm_sigmoid_mul";
inline constexpr const char* kGpuMcuExl3B1RotatePairSymbol =
    "shelf_gpu_mcu_exl3_b1_rotate_pair";
inline constexpr const char* kGpuMcuExl3B1GdnNormGateRotateSymbol =
    "shelf_gpu_mcu_exl3_b1_gdn_norm_gate_rotate";
inline constexpr const char* kGpuMcuExl3B1R8NMajorS1Symbol =
    "shelf_gpu_mcu_exl3_b1_r8_nmajor_s1";
inline constexpr const char* kGpuMcuExl3B1R8NMajorPairS1Symbol =
    "shelf_gpu_mcu_exl3_b1_r8_nmajor_pair_s1";
inline constexpr const char* kGpuMcuExl3B1R8NMajorSplitKSymbol =
    "shelf_gpu_mcu_exl3_b1_r8_nmajor_splitk";
inline constexpr const char* kGpuMcuExl3B1R8ReduceBf16Symbol =
    "shelf_gpu_mcu_exl3_b1_r8_reduce_bf16";
inline constexpr const char* kGpuMcuExl3B1RoutedDownR8Symbol =
    "shelf_gpu_mcu_exl3_b1_routed_down_r8";
inline constexpr const char* kGpuMcuExl3B1SharedDownR8Symbol =
    "shelf_gpu_mcu_exl3_b1_shared_down_r8";
inline constexpr const char* kGpuMcuExl3B1RotateQuadSymbol =
    "shelf_gpu_mcu_exl3_b1_rotate_quad";
inline constexpr const char* kGpuMcuExl3B1R8NMajorQuadS1Symbol =
    "shelf_gpu_mcu_exl3_b1_r8_nmajor_quad_s1";
inline constexpr const char* kGpuMcuQsaReduceGateRotateB1Symbol =
    "shelf_gpu_mcu_qsa_reduce_gate_rotate_b1";
inline constexpr const char* kGpuMcuQsaPrepQkvKvAppendB1Symbol =
    "shelf_gpu_mcu_qsa_prep_qkv_kv_append_b1";
inline constexpr const char* kGpuMcuQsaSelectB1Symbol =
    "shelf_gpu_mcu_qsa_select_b1";
inline constexpr const char* kGpuMcuQsaSparseAttnRotG4B1Symbol =
    "shelf_gpu_mcu_qsa_sparse_attn_rotg4_b1";
inline constexpr const char* kGpuMcuQsaSparseAttnBf16B1Symbol =
    "shelf_gpu_mcu_qsa_sparse_attn_bf16_b1";
inline constexpr const char* kGpuMcuQsaSparseAttnFp8B1Symbol =
    "shelf_gpu_mcu_qsa_sparse_attn_fp8_b1";
inline constexpr const char* kGpuMcuQwen4VerifyRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_rotg4";
inline constexpr const char* kGpuMcuQwen4VerifyBf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_bf16";
inline constexpr const char* kGpuMcuQwen4VerifyFp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_fp8";
inline constexpr const char* kGpuMcuQwen4VerifyRotG4M5Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_rotg4_m5";
inline constexpr const char* kGpuMcuQwen4VerifyBf16M5Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_bf16_m5";
inline constexpr const char* kGpuMcuQwen4VerifyFp8M5Symbol =
    "shelf_gpu_mcu_qwen4_35b_verify_fp8_m5";
inline constexpr const char* kGpuMcuQwen4MtpDraftFp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_mtp_draft_fp8";
inline constexpr const char* kGpuMcuQwen4MtpDraftTreeD2Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_mtp_draft_tree_d2_fp8";
inline constexpr const char* kGpuMcuHeadScreenRotatePrepSymbol =
    "shelf_gpu_mcu_head_screen_rotate_prep";
inline constexpr const char* kGpuMcuHeadScreenFwdR1Symbol =
    "shelf_gpu_mcu_head_screen_fwd_r1";
inline constexpr const char* kGpuMcuHeadScreenFwdR4Symbol =
    "shelf_gpu_mcu_head_screen_fwd_r4";
inline constexpr const char* kGpuMcuHeadScreenPickSymbol =
    "shelf_gpu_mcu_head_screen_pick";
inline constexpr const char* kGpuMcuHeadScreenDedupSymbol =
    "shelf_gpu_mcu_head_screen_dedup";
inline constexpr const char* kGpuMcuHeadScreenRefineArgmaxSymbol =
    "shelf_gpu_mcu_head_screen_refine_argmax";
inline constexpr const char* kGpuMcuMtpRollbackFusedSymbol =
    "shelf_gpu_mcu_mtp_rollback_fused";
inline constexpr const char* kGpuMcuMtpCopyHiddenSymbol =
    "shelf_gpu_mcu_mtp_copy_hidden";
inline constexpr const char* kGpuMcuMtpSampleStage1Symbol =
    "shelf_gpu_mcu_mtp_sample_stage1";
inline constexpr const char* kGpuMcuMtpSampleStage2Symbol =
    "shelf_gpu_mcu_mtp_sample_stage2";
inline constexpr const char* kGpuMcuMtpSampleStage3Symbol =
    "shelf_gpu_mcu_mtp_sample_stage3";
inline constexpr const char* kGpuMcuGdnCommitCompactLogSymbol =
    "shelf_gpu_mcu_gdn_commit_compact_log";
inline constexpr const char* kGpuMcuPleGatherNgram4Symbol =
    "shelf_gpu_mcu_ple_gather_ngram4";

struct alignas(16) McuHeadScreenVerifyArgs {
    const ::shelf::bf16_t* hidden = nullptr;
    const uint16_t* suh = nullptr;
    const void* screen_codes = nullptr;
    const uint16_t* screen_scales = nullptr;
    const uint16_t* trellis = nullptr;
    const uint16_t* svh = nullptr;
    int8_t* x_codes = nullptr;
    float* x_scales = nullptr;
    void* scratch = nullptr;
    float* refine_max_val = nullptr;
    int32_t* refine_max_id = nullptr;
    uint32_t rows = 0u;
    uint32_t vocab = 0u;
    uint32_t hidden_size = 0u;
    uint32_t input_stride = 0u;
    uint32_t code_stride = 0u;
    uint32_t scale_stride = 0u;
    uint32_t hot = 32u;
    uint32_t max_unique = 128u;
    float* full_logits = nullptr;
    const uint32_t* trace_offset = nullptr;
    uint32_t full_logits_use_screen = 0u;
    uint32_t prune_cfg = 0u;
};

inline uint32_t pack_head_screen_prune_cfg(uint32_t min_hot, float prune_gap) noexcept {
    if (min_hot == 0u || !(prune_gap > 0.0f)) return 0u;
    const uint32_t mh = min_hot > 0xFFFFu ? 0xFFFFu : min_hot;
    const float scaled = prune_gap * 256.0f;
    uint32_t q8 = scaled >= 65535.0f ? 65535u : static_cast<uint32_t>(scaled + 0.5f);
    if (q8 == 0u) q8 = 1u;
    return mh | (q8 << 16u);
}

struct alignas(16) McuMtpRollbackArgs {
    ::shelf::bf16_t* gdn_conv_base = nullptr;
    const ::shelf::bf16_t* gdn_hist_conv_base = nullptr;
    uint64_t gdn_conv_slot_stride = 0u;
    uint64_t gdn_hist_row_stride = 0u;
    uint16_t* qsa_partial_base = nullptr;
    const uint16_t* qsa_hist_partial = nullptr;
    uint32_t* qsa_pool_count_base = nullptr;
    uint32_t* qsa_partial_count_base = nullptr;
    const uint32_t* qsa_hist_counts = nullptr;
    uint64_t qsa_partial_slot_stride = 0u;
    uint64_t qsa_partial_layer_stride = 0u;
    uint64_t qsa_hist_partial_state_stride = 0u;
    uint64_t qsa_count_slot_stride = 0u;
    uint64_t qsa_count_layer_stride = 0u;
    uint64_t qsa_hist_count_state_stride = 0u;
    uint32_t qsa_num_states = 0u;
    uint32_t qsa_partial_elems = 0u;
    uint16_t* ple_base = nullptr;
    const uint16_t* ple_hist_store = nullptr;
    uint64_t ple_slot_stride = 0u;
    uint64_t ple_layer_stride = 0u;
    uint64_t ple_hist_state_stride = 0u;
    uint32_t ple_num_states = 0u;
    uint32_t ple_history_elems = 0u;
    uint32_t slot = 0u;
    uint32_t gdn_conv_row = 0u;
    uint32_t qsa_row = 0u;
    uint32_t kv_copy_pending = 0u;
    uint32_t kv_copy_dtype = 0u;
    uint32_t kv_copy_num_layers = 0u;
    uint32_t kv_copy_kv_heads = 0u;
    uint32_t kv_copy_page_tokens = 0u;
    uint32_t kv_copy_num_pages = 0u;
    uint32_t kv_copy_k_bytes = 0u;
    uint32_t kv_copy_src_pos = 0u;
    uint32_t kv_copy_dst_pos = 0u;
    const uint32_t* kv_block_table = nullptr;
    uint32_t kv_block_table_stride = 0u;
    uint32_t kv_copy_v_bytes = 136u;
    uint8_t* kv_k_pool = nullptr;
    uint8_t* kv_v_pool = nullptr;
    float* kv_k_scales = nullptr;
    float* kv_v_scales = nullptr;
    uint64_t kv_bf16_elems_per_layer = 0u;
    uint64_t kv_bf16_elems_per_page = 0u;
    uint64_t kv_bf16_elems_per_token = 0u;
    uint32_t tree_commit_mode = 0u;
    uint32_t tree_commit_count = 0u;
    uint32_t tree_commit_base_pos = 0u;
    uint32_t tree_commit_nodes[3]{};
    uint32_t kv_copy_count = 0u;
    uint32_t kv_copy_src_pos2 = 0u;
    uint32_t kv_copy_dst_pos2 = 0u;
    ::shelf::bf16_t* qsa_pooled_base = nullptr;
    uint16_t* qsa_pooled_scales_base = nullptr;
    ::shelf::bf16_t* qsa_coarse_base = nullptr;
    const ::shelf::bf16_t* qsa_idx_k_norm[16]{};
    const double* rope_inv_freq = nullptr;
    uint64_t qsa_pooled_slot_stride = 0u;
    uint64_t qsa_pooled_layer_stride = 0u;
    uint64_t qsa_coarse_slot_stride = 0u;
    uint64_t qsa_coarse_layer_stride = 0u;
    uint32_t qsa_compress_ratio = 4u;
    uint32_t qsa_max_blocks = 0u;
    uint32_t qsa_max_coarse_blocks = 0u;
    uint32_t qsa_index_dtype = 0u;
    uint32_t rope_has_inv_freq = 0u;
    float rope_theta = 1000000.0f;
};

struct alignas(16) McuPleGatherArgs {
    const ::shelf::kernel::PleGatherNgramHead* ngram_heads = nullptr;
    const int32_t* verify_tokens = nullptr;
    ::shelf::bf16_t* output = nullptr;
    uint32_t num_tokens = 0u;
    uint32_t head_count = 0u;
    uint32_t row_width = 0u;
    uint32_t output_row_stride = 0u;
    uint32_t ngram_size = 4u;
    uint32_t heads_per_ngram = 0u;
    int32_t eos_token_id = -1;
    uint32_t prefix_tail_len = 0u;
    int32_t prefix_tail[8]{};
    int64_t layer_multipliers[8]{};
    int64_t head_vocab_sizes[64]{};
};

struct alignas(16) McuMtpCopyHiddenArgs {
    const uint8_t* src = nullptr;
    uint8_t* dst = nullptr;
    uint32_t row_bytes = 0u;
    uint32_t rows = 0u;
    uint32_t reserved0 = 0u;
    uint32_t reserved1 = 0u;
};

static constexpr uint32_t kMcuShadowNgramRingCap = 16384u;
static constexpr uint32_t kMcuShadowNgramRingMask = kMcuShadowNgramRingCap - 1u;
static constexpr uint32_t kMcuShadowNgramBuckets = 16384u;
static constexpr uint32_t kMcuShadowNgramBucketMask = kMcuShadowNgramBuckets - 1u;
static constexpr uint32_t kMcuShadowNgramWays = 4u;

struct alignas(16) McuShadowNgramState {
    int32_t* ring = nullptr;
    uint32_t* buckets4 = nullptr;
    uint32_t* buckets3 = nullptr;
    uint32_t total_tokens = 0u;
    uint32_t pending_count = 0u;
    int32_t pending_tokens[16]{};
    uint32_t enabled = 0u;
    uint32_t min_match_replace = 6u;
    uint32_t min_match_extend = 5u;
    uint32_t min_match_full_skip = 8u;
    uint32_t copy_mode = 0u;
    uint32_t copy_streak = 0u;
    uint32_t fail_streak = 0u;
    uint32_t last_used_ngram = 0u;
    uint32_t bg_cand_valid = 0u;
    uint32_t bg_cand_mlen = 0u;
    uint32_t bg_pred_len = 0u;
    int32_t bg_pred[16]{};
    uint32_t hits_replace = 0u;
    uint32_t hits_extend = 0u;
    uint32_t hits_full_skip = 0u;
};

struct alignas(16) McuTop2TreeState {
    uint32_t enabled = 0u;
    uint32_t tree_enabled = 0u;
    float margin_thresh = 1.0f;
    float margin_thresh_d1 = 2.0f;
    uint32_t sink_tokens = 0u;
    uint32_t kv_copy_eligible = 0u;
    int32_t d0_top2_tok = -1;
    int32_t d1_top2_tok = -1;
    float d0_margin = 0.0f;
    float d1_margin = 0.0f;
    uint32_t tree_active = 0u;
    uint32_t tree_d0_triggers = 0u;
    uint32_t tree_d1_triggers = 0u;
    uint32_t tree_d0_rescues = 0u;
    uint32_t tree_d1_rescues = 0u;
    uint32_t probe_d0_total = 0u;
    uint32_t probe_d0_top1 = 0u;
    uint32_t probe_d0_top2 = 0u;
    uint32_t probe_d0_low_total = 0u;
    uint32_t probe_d0_low_top1 = 0u;
    uint32_t probe_d0_low_top2 = 0u;
    uint32_t probe_d1_total = 0u;
    uint32_t probe_d1_top1 = 0u;
    uint32_t probe_d1_top2 = 0u;
    uint32_t probe_d1_low_total = 0u;
    uint32_t probe_d1_low_top1 = 0u;
    uint32_t probe_d1_low_top2 = 0u;
};

struct alignas(16) McuTreeM13State {
    uint32_t enabled = 0u;
    uint32_t active = 0u;
    uint32_t kv_copy_eligible = 0u;
    uint32_t sink_tokens = 0u;
    uint32_t verify_var_tree_m13 = 0u;
    uint32_t draft_var_single = 10u;
    uint32_t draft_var_tree_d2 = 0u;
    uint32_t draft1_pc = 11u;
    uint32_t draft1_hs_rot_pc = 13u;
    uint32_t draft1_hs_fwd_pc = 14u;
    uint32_t draft1_hs_pick_pc = 15u;
    uint32_t draft1_hs_dedup_pc = 21u;
    uint32_t draft1_hs_refine_pc = 16u;
    uint32_t draft1_hs_fwd_var_r1 = 11u;
    uint32_t draft1_hs_fwd_var_r4 = 3u;
    uint32_t draft1_hs_hot = 16u;
    uint32_t draft1_hs_max_unique = 48u;
    uint32_t draft_fuse_rot = 0u;
    uint32_t default_draft_gumbel_coupling = 0u;
    uint32_t draft_vocab = 0u;
    uint32_t* draft0_hs_full_screen_ptr = nullptr;
    float** draft0_hs_full_logits_ptr = nullptr;
    uint32_t* draft1_hs_rows_ptr = nullptr;
    uint32_t* draft1_hs_max_unique_ptr = nullptr;
    uint32_t* draft1_hs_full_screen_ptr = nullptr;
    float** draft1_hs_full_logits_ptr = nullptr;
    float* draft_cand_logits = nullptr;
    const int32_t* hs3_unique_blocks = nullptr;
    const uint64_t* hs3_row_masks = nullptr;
    const uint32_t* hs3_unique_count = nullptr;
    ::shelf::bf16_t* draft1_hidden_in = nullptr;
    uint32_t rounds = 0u;
    uint32_t d1_hits = 0u;
    uint32_t d2_hits = 0u;
    uint32_t d1_non_top1_rescues = 0u;
    uint32_t d2_non_top1_rescues = 0u;
    int32_t tree_spec_scratch[2]{};
};

static constexpr uint32_t kMcuDraftHotMaxBlocks = 64u;

struct alignas(16) McuDraftHotVocabState {
    uint32_t enabled = 0u;
    uint32_t count = 0u;
    uint32_t max_blocks = 32u;
    uint32_t vocab_blocks = 0u;
    float margin_thresh = 3.0f;
    float floor_drop = 6.0f;
    float ema_top1 = 0.0f;
    uint32_t active_pass = 0u;
    uint32_t hits = 0u;
    uint32_t misses = 0u;
    uint32_t probe_stats = 0u;
    uint32_t cooldown = 0u;
    int32_t blocks[kMcuDraftHotMaxBlocks]{};
};

struct alignas(64) McuMtpAcceptOutput {
    uint32_t accepted_drafts = 0u;
    uint32_t committed = 0u;
    uint32_t emitted_count = 0u;
    uint32_t finished = 0u;
    int32_t pending_token = -1;
    uint32_t loop_rounds = 0u;
    uint32_t loop_full_accepts = 0u;
    uint32_t loop_partial_accepts = 0u;
    uint32_t loop_accepted_drafts = 0u;
    uint32_t loop_total_emitted = 0u;
    uint32_t loop_verify_rows = 0u;
    uint32_t loop_ngram_replace_hits = 0u;
    uint32_t loop_ngram_extend_hits = 0u;
    uint32_t loop_ngram_full_skip_hits = 0u;
    uint32_t top2_d0_total = 0u;
    uint32_t top2_d0_top1 = 0u;
    uint32_t top2_d0_top2 = 0u;
    uint32_t top2_d0_low_total = 0u;
    uint32_t top2_d0_low_top1 = 0u;
    uint32_t top2_d0_low_top2 = 0u;
    uint32_t top2_d1_total = 0u;
    uint32_t top2_d1_top1 = 0u;
    uint32_t top2_d1_top2 = 0u;
    uint32_t top2_d1_low_total = 0u;
    uint32_t top2_d1_low_top1 = 0u;
    uint32_t top2_d1_low_top2 = 0u;
    uint32_t top2_tree_d0_triggers = 0u;
    uint32_t top2_tree_d1_triggers = 0u;
    uint32_t top2_tree_d0_rescues = 0u;
    uint32_t top2_tree_d1_rescues = 0u;
    uint32_t final_target_pos = 0u;
    uint32_t final_last_pos = 0u;
    uint32_t final_last_len = 0u;
    int32_t final_last_tokens[16]{};
    int32_t emitted[16]{};
    int32_t sampled[16]{};
    uint32_t fallback_to_host = 0u;
    uint32_t fallback_reason = 0u;
    uint32_t dfa_final_state = 0u;
    uint32_t sampling_steps = 0u;
    uint32_t final_ngram_total_tokens = 0u;
    uint32_t final_ngram_copy_mode = 0u;
    uint32_t final_ngram_copy_streak = 0u;
    uint32_t final_ngram_fail_streak = 0u;
    uint32_t draft_hot_hits = 0u;
    uint32_t draft_hot_misses = 0u;
    uint32_t tree_m13_rounds = 0u;
    uint32_t tree_m13_d1_hits = 0u;
    uint32_t tree_m13_d2_hits = 0u;
    uint32_t tree_m13_d1_non_top1_rescues = 0u;
    uint32_t tree_m13_d2_non_top1_rescues = 0u;
};

static constexpr uint32_t kMcuMultiWgpMaxRows = 16u;
static constexpr uint32_t kMcuMultiWgpParts = 64u;
static constexpr uint32_t kMcuMultiWgpTopKParts = 32u;
static constexpr uint32_t kMcuMultiWgpTopKCap = 128u;
static constexpr uint32_t kMcuMultiWgpGumbelAttempts = 4u;

struct alignas(64) McuMultiWgpSamplingScratch {
    float part_lmax[kMcuMultiWgpMaxRows][kMcuMultiWgpParts]{};
    int32_t part_lmax_id[kMcuMultiWgpMaxRows][kMcuMultiWgpParts]{};
    uint32_t part_lmax_flags[kMcuMultiWgpMaxRows][kMcuMultiWgpParts]{};
    uint32_t part_finite[kMcuMultiWgpMaxRows][kMcuMultiWgpParts]{};
    double part_z[kMcuMultiWgpMaxRows][kMcuMultiWgpParts]{};
    float part_gval[kMcuMultiWgpMaxRows][kMcuMultiWgpGumbelAttempts][kMcuMultiWgpParts]{};
    int32_t part_gid[kMcuMultiWgpMaxRows][kMcuMultiWgpGumbelAttempts][kMcuMultiWgpParts]{};
    uint32_t part_bc[kMcuMultiWgpMaxRows][kMcuMultiWgpGumbelAttempts][kMcuMultiWgpParts]{};
    double part_bm[kMcuMultiWgpMaxRows][kMcuMultiWgpGumbelAttempts][kMcuMultiWgpParts]{};
    int32_t row_cand_id[kMcuMultiWgpMaxRows][kMcuMultiWgpGumbelAttempts]{};
    float row_cand_logit[kMcuMultiWgpMaxRows][kMcuMultiWgpGumbelAttempts]{};
    float part_topk_val[kMcuMultiWgpMaxRows][kMcuMultiWgpTopKParts][kMcuMultiWgpTopKCap]{};
    int32_t part_topk_id[kMcuMultiWgpMaxRows][kMcuMultiWgpTopKParts][kMcuMultiWgpTopKCap]{};
    uint32_t part_topk_cnt[kMcuMultiWgpMaxRows][kMcuMultiWgpTopKParts]{};
    uint32_t part_topk_overflow[kMcuMultiWgpMaxRows][kMcuMultiWgpTopKParts]{};
};

struct alignas(16) McuMultiWgpSamplingArgs {
    const sampling::InWgpSamplingState* sampling_state = nullptr;
    const int32_t* verify_tokens = nullptr;
    const uint32_t* rows_ptr = nullptr;
    McuMultiWgpSamplingScratch* scratch = nullptr;
    uint32_t enabled = 0u;
    uint32_t mode = 0u;
    uint32_t parts = kMcuMultiWgpParts;
    uint32_t max_rows = kMcuMultiWgpMaxRows;
    uint32_t tree_m13_mode = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuMtpAcceptArgs;

struct alignas(16) McuMtpDraftStepArgs {
    const float* refine_max_val = nullptr;
    const int32_t* refine_max_id = nullptr;
    const uint32_t* unique_count = nullptr;
    int32_t* verify_tokens_dev = nullptr;
    ::shelf::kernel::Qwen4_35bMtpDraftArgs* cur_draft_args = nullptr;
    ::shelf::kernel::Qwen4_35bMtpDraftArgs* next_draft_args = nullptr;
    int32_t* next_draft_tokens_dev = nullptr;
    uint32_t* next_draft_positions_dev = nullptr;
    const uint32_t* verify_positions_dev = nullptr;
    uint32_t* verify_rope_positions_dev = nullptr;
    uint32_t* verify_tree_branch_leaf_ptr = nullptr;
    const McuPleGatherArgs* ple_gather_args = nullptr;
    McuMtpRollbackArgs* rollback_args = nullptr;
    uint32_t* rollback_pending_ptr = nullptr;
    uint32_t* branch_flag_ptr = nullptr;
    uint32_t* verify_rows_ptr = nullptr;
    uint32_t* head_rows_ptr = nullptr;
    McuMtpAcceptArgs* accept_args = nullptr;
    McuShadowNgramState* shadow_ngram = nullptr;
    McuTop2TreeState* top2_tree = nullptr;
    const uint32_t* verify_uc_ptrs[16]{};
    uint32_t step_idx = 0u;
    uint32_t max_unique = 64u;
    uint32_t verify_rot_pc = 0xFFFFFFFFu;
    uint32_t verify_pick_pc = 0xFFFFFFFFu;
    uint32_t verify_refine_pc = 0xFFFFFFFFu;
    uint32_t verify_hot = 32u;
    uint32_t verify_max_unique = 128u;
    uint32_t max_drafts = 2u;
    uint32_t dyn_k_enabled = 0u;
    float margin_thresh = 0.0f;
    sampling::InWgpSamplingState* sampling_state = nullptr;
    uint32_t verify_refine_full_vocab = 0u;
    uint32_t hs_fwd_pc = 0xFFFFFFFFu;
    uint32_t hs_pick_pc = 0xFFFFFFFFu;
    uint32_t hs_refine_pc = 0xFFFFFFFFu;
    uint32_t draft_hot_fallback = 32u;
    uint32_t elastic_max_drafts = 0u;
    float elastic_margin_thresh = 0.0f;
    uint32_t verify_fwd_pc = 0xFFFFFFFFu;
    uint32_t* prev_full_accept_ptr = nullptr;
    McuDraftHotVocabState* hot_vocab = nullptr;
    int32_t* hs_unique_blocks = nullptr;
    uint64_t* hs_row_masks = nullptr;
    uint32_t* hs_unique_count = nullptr;
    uint32_t* hot_miss_flag_ptr = nullptr;
    uint32_t* loop_step_ptr = nullptr;
    ::shelf::bf16_t* ping_wide_out = nullptr;
    ::shelf::bf16_t* pong_wide_out = nullptr;
    const float* draft_cand_logits = nullptr;
    uint32_t draft_gumbel_coupling = 0u;
    uint32_t verify_pc = 0xFFFFFFFFu;
    uint32_t verify_var_small = 0u;
    uint32_t verify_var_m16 = 19u;
    uint32_t ngram_max_drafts = 0u;
    uint32_t verify_var_m5 = 22u;
    McuTreeM13State* tree_m13 = nullptr;
    McuMultiWgpSamplingArgs* multi_wgp_sampling = nullptr;
};

struct alignas(16) McuMtpAcceptArgs {
    int32_t* verify_tokens = nullptr;
    const float* refine_max_val = nullptr;
    const int32_t* refine_max_id = nullptr;
    const uint32_t* unique_count = nullptr;
    McuMtpAcceptOutput* output = nullptr;
    McuMtpRollbackArgs* rollback_args = nullptr;
    ::shelf::kernel::GdnRecurrenceArgs* commit_args = nullptr;
    McuMtpCopyHiddenArgs* copy_hidden_args = nullptr;
    McuPleGatherArgs* ple_gather_args = nullptr;
    ::shelf::kernel::Qwen4_35bMtpDraftArgs* draft0_args = nullptr;
    int32_t* draft0_tokens_dev = nullptr;
    uint32_t* draft0_positions_dev = nullptr;
    uint32_t* verify_positions_dev = nullptr;
    uint32_t* verify_rope_positions_dev = nullptr;
    int32_t* emitted_ring = nullptr;
    uint32_t* loop_continue_flag = nullptr;
    const ::shelf::bf16_t* verify_wide_hidden = nullptr;
    McuShadowNgramState* shadow_ngram = nullptr;
    McuTop2TreeState* top2_tree = nullptr;
    uint32_t emitted_ring_capacity = 0u;
    uint32_t cur_target_pos = 0u;
    uint32_t max_target_pos = 0u;
    uint32_t max_draft_pos = 0u;
    uint32_t max_rounds = 1u;
    uint32_t drafts = 0u;
    uint32_t max_unique = 128u;
    uint32_t remaining_tokens = 0u;
    uint32_t stop_token_count = 0u;
    int32_t stop_tokens[8]{};
    int32_t stop_after_token = -1;
    uint32_t rollback_node_pc = 0xFFFFFFFFu;
    uint32_t loop_mode = 0u;
    uint32_t commit_node_pc = 0xFFFFFFFFu;
    uint32_t exit_rollback_node_pc = 0xFFFFFFFFu;
    uint32_t* verify_gdn_defer_ptr = nullptr;
    float* gdn_pp_delta_base = nullptr;
    float* gdn_pp_k_base = nullptr;
    float* gdn_pp_a_base = nullptr;
    uint32_t gdn_pp_bank = 0u;
    uint32_t gdn_pp_vdim = 0u;
    uint32_t gdn_pp_vheads = 0u;
    uint32_t gdn_pp_enabled = 0u;
    uint32_t* rollback_pending_ptr = nullptr;
    uint32_t max_drafts = 0u;
    uint32_t max_verify_rows = 4u;
    sampling::InWgpSamplingState* sampling_state = nullptr;
    McuMultiWgpSamplingArgs* multi_wgp_sampling = nullptr;
    McuDraftHotVocabState* hot_vocab = nullptr;
    uint32_t* draft_loop_step_ptr = nullptr;
    uint32_t* prev_full_accept_ptr = nullptr;
    uint32_t base_drafts = 2u;
    McuTreeM13State* tree_m13 = nullptr;
};

inline constexpr uint32_t mcu_mtp_verify_max_rows_cap(
    uint32_t initial_rows,
    uint32_t requested_max_verify_rows,
    bool has_gdn_history,
    uint32_t gdn_capture_rows,
    bool has_qsa_history,
    uint32_t qsa_history_rows,
    bool has_ple_history,
    uint32_t ple_history_rows) noexcept {
    if (initial_rows == 0u || initial_rows > 16u) return 0u;
    uint32_t cap = (requested_max_verify_rows >= initial_rows && requested_max_verify_rows <= 16u)
        ? requested_max_verify_rows
        : initial_rows;
    if (has_gdn_history) {
        const uint32_t gdn_cap = gdn_capture_rows < 16u ? (gdn_capture_rows + 1u) : 16u;
        if (gdn_cap < cap) cap = gdn_cap;
    }
    if (has_qsa_history && qsa_history_rows < cap) {
        cap = qsa_history_rows;
    }
    if (has_ple_history && ple_history_rows < cap) {
        cap = ple_history_rows;
    }
    return cap < initial_rows ? 0u : cap;
}

struct alignas(16) McuExl3B1RotateQuadArgs {
    const ::shelf::bf16_t* input = nullptr;
    const uint16_t* suh[4]{};
    int8_t* codes[4]{};
    float* scales[4]{};
    uint32_t k = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuExl3B1LinearQuadArgs {
    const uint32_t* trellis[4]{};
    const uint16_t* svh[4]{};
    const int8_t* codes[4]{};
    const float* scales[4]{};
    ::shelf::bf16_t* output[4]{};
    uint32_t n[4]{};
    uint32_t block_end[4]{};
    uint32_t rate_x2[4]{};
    uint32_t k = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuQsaReduceGateRotateArgs {
    const float* partials = nullptr;
    const ::shelf::bf16_t* gate = nullptr;
    const uint16_t* suh = nullptr;
    int8_t* codes = nullptr;
    float* scales = nullptr;
    uint32_t q_heads = 16u;
    uint32_t kv_heads = 2u;
    uint32_t splits = 1u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuQsaPrepQkvKvAppendArgs {
    ::shelf::kernel::QsaKeyCacheBatchArgs key_cache{};
    ::shelf::kernel::QsaDecodePrep prep{};
    const ::shelf::bf16_t* q_raw = nullptr;
    const ::shelf::bf16_t* k_raw = nullptr;
    const ::shelf::bf16_t* v_raw = nullptr;
    const ::shelf::bf16_t* q_norm_weight = nullptr;
    const ::shelf::bf16_t* k_norm_weight = nullptr;
    ::shelf::bf16_t* q_out = nullptr;
    ::shelf::bf16_t* gate_out = nullptr;
    const double* rope_inv_freq = nullptr;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    float qk_eps = 1e-6f;
    uint32_t rope_rotary_dim = 64u;
    uint32_t kv_dtype = 0u;
    uint32_t kv_layer = 0u;
    uint32_t num_pages = 0u;
    uint32_t page_tokens = 16u;
    uint32_t kv_heads = 2u;
    uint32_t block_table_stride = 0u;
    uint32_t max_sequences = 0u;
    uint32_t sink_slots = 0u;
    uint32_t sink_slot_tokens = 0u;
    uint32_t vram_num_pages = 0u;
    uint32_t host_num_pages = 0u;
    uint32_t reserved0 = 0u;
    const uint32_t* row_sequence_slots = nullptr;
    const uint32_t* row_positions = nullptr;
    const uint32_t* block_tables = nullptr;
    void* k_pool = nullptr;
    void* v_pool = nullptr;
    float* k_scales = nullptr;
    float* v_scales = nullptr;
    uint16_t* k_sink_pool = nullptr;
    uint16_t* v_sink_pool = nullptr;
    const uint32_t* page_sink_ids = nullptr;
    uint8_t* k_host_pool = nullptr;
    uint8_t* v_host_pool = nullptr;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_format{};
};

struct alignas(16) McuQsaSelectB1Args {
    ::shelf::kernel::QsaSelectBatchArgs select{};
    uint32_t mask_covers_all_blocks = 1u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuQsaSparseAttnB1Args {
    ::shelf::kernel::PagedAttentionCommonArgs common{};
    const uint8_t* k_pool = nullptr;
    const uint8_t* v_pool = nullptr;
    const float* k_scales = nullptr;
    const float* v_scales = nullptr;
    const uint16_t* k_sink_pool = nullptr;
    const uint16_t* v_sink_pool = nullptr;
    const uint32_t* page_sink_ids = nullptr;
    float* partials = nullptr;
    const int32_t* dense_blocks = nullptr;
    const uint32_t* dense_counts = nullptr;
    const uint8_t* k_host_pool = nullptr;
    const uint8_t* v_host_pool = nullptr;
    uint32_t sink_slots = 0u;
    uint32_t sink_slot_tokens = 0u;
    uint32_t splits = 1u;
    uint32_t dense_row_stride = 0u;
    uint32_t vram_num_pages = 0u;
    uint32_t host_num_pages = 0u;
    ::shelf::kernel::RotG4KVCacheFormat rotg4_format{};
};

struct alignas(16) McuExl3B1LinearPairArgs {
    const uint32_t* trellis0 = nullptr;
    const uint16_t* svh0 = nullptr;
    const int8_t* codes0 = nullptr;
    const float* scales0 = nullptr;
    ::shelf::bf16_t* output0 = nullptr;
    uint32_t n0 = 0u;
    uint32_t blocks0 = 0u;
    const uint32_t* trellis1 = nullptr;
    const uint16_t* svh1 = nullptr;
    const int8_t* codes1 = nullptr;
    const float* scales1 = nullptr;
    ::shelf::bf16_t* output1 = nullptr;
    uint32_t n1 = 0u;
    uint32_t k = 0u;
};

struct alignas(16) McuExl3B1RotatePairArgs {
    const ::shelf::bf16_t* input = nullptr;
    const uint16_t* suh0 = nullptr;
    int8_t* codes0 = nullptr;
    float* scales0 = nullptr;
    const uint16_t* suh1 = nullptr;
    int8_t* codes1 = nullptr;
    float* scales1 = nullptr;
    uint32_t k = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuGdnNormGateRotateArgs {
    const float* rec_out = nullptr;
    const ::shelf::bf16_t* norm_weight = nullptr;
    const ::shelf::bf16_t* z = nullptr;
    const uint16_t* suh = nullptr;
    int8_t* codes = nullptr;
    float* scales = nullptr;
    uint32_t num_heads = 32u;
    float eps = 1e-6f;
};

struct alignas(16) McuExl3B1LinearArgs {
    const uint32_t* trellis = nullptr;
    const uint16_t* svh = nullptr;
    const int8_t* codes = nullptr;
    const float* scales = nullptr;
    float* yprime = nullptr;
    ::shelf::bf16_t* output = nullptr;
    uint32_t n = 0u;
    uint32_t k = 0u;
    uint32_t splits = 1u;
    uint32_t rate_x2 = 8u;
};

struct alignas(16) McuGdnNormSigmoidMulArgs {
    const float* rec_out = nullptr;
    const ::shelf::bf16_t* norm_weight = nullptr;
    const ::shelf::bf16_t* z = nullptr;
    ::shelf::bf16_t* output = nullptr;
    uint32_t rows = 1u;
    uint32_t num_heads = 32u;
    uint32_t rec_row_stride = 0u;
    uint32_t z_row_stride = 0u;
    uint32_t out_row_stride = 0u;
    float eps = 1e-6f;
    uint32_t reserved0 = 0u;
    uint32_t reserved1 = 0u;
};

struct alignas(16) McuBf16LinearPairArgs {
    const ::shelf::bf16_t* weight0 = nullptr;
    void* output0 = nullptr;
    uint32_t output_dtype0 = 1u;
    uint32_t n0 = 0u;
    uint32_t output_row_stride0 = 0u;
    uint32_t blocks0 = 0u;
    const ::shelf::bf16_t* weight1 = nullptr;
    void* output1 = nullptr;
    uint32_t output_dtype1 = 1u;
    uint32_t n1 = 0u;
    uint32_t output_row_stride1 = 0u;
    uint32_t rows = 1u;
    const ::shelf::bf16_t* input = nullptr;
    uint32_t k = 0u;
    uint32_t input_row_stride = 0u;
    uint32_t reserved0 = 0u;
};

struct alignas(16) McuMoeDecodePlanArgs {
    const float* logits = nullptr;
    uint32_t stride = 0;
    uint32_t rows = 0;
    uint32_t capacity = 0;
    uint32_t reserved0 = 0;
    uint32_t* error_word = nullptr;
    uint32_t* route_freq = nullptr;
    ::shelf::kernel::MoePlanArrays plan{};
};

struct alignas(16) McuExl3GateUpSwigluArgs {
    ::shelf::kernel::Exl3GemmArgs gate{};
    ::shelf::kernel::Exl3GemmArgs up{};
    void* act_output = nullptr;
    float* split_partial = nullptr;
    uint32_t act_row_stride = 0;
    uint32_t bf16_intermediate = 0;
    uint32_t splits = 1;
    uint32_t row_stride_p = 1;
};

struct alignas(16) McuMoeCombineVec8Args {
    ::shelf::bf16_t* output = nullptr;
    const ::shelf::bf16_t* expert_output = nullptr;
    const float* sel_weight = nullptr;
    const int32_t* slot_row_of = nullptr;
    const ::shelf::bf16_t* shared_output = nullptr;
    const float* shared_gate_weight = nullptr;
    uint32_t rows = 0;
    uint32_t top_k = 0;
    uint32_t features = 0;
    uint32_t expert_row_stride = 0;
    uint32_t shared_row_stride = 0;
    uint32_t shared_gate_row_stride = 0;
    uint32_t include_experts = 1;
    uint32_t gate_sigmoid = 0;
    uint32_t gate_bf16 = 0;
    uint32_t reserved0 = 0;
};

struct alignas(8) McuPtrArg {
    uint64_t ptr = 0;
};

static_assert(sizeof(McuPtrArg) == 8);

GpuMcuWorkerImage gpu_mcu_moe_router_image();
GpuMcuWorkerImage gpu_mcu_exl3_grouped_image();
GpuMcuWorkerImage gpu_mcu_moe_combine_image();
GpuMcuWorkerImage gpu_mcu_bf16_linear_pair_image();
GpuMcuWorkerImage gpu_mcu_hyper_connection_image();
GpuMcuWorkerImage gpu_mcu_gdn_conv1d_image();
GpuMcuWorkerImage gpu_mcu_gdn_recurrence_image();
GpuMcuWorkerImage gpu_mcu_qsa_key_cache_image();
GpuMcuWorkerImage gpu_mcu_qsa_select_image();
GpuMcuWorkerImage gpu_mcu_qsa_sparse_image();
GpuMcuWorkerImage gpu_mcu_qwen4_verify_image();
GpuMcuWorkerImage gpu_mcu_qwen4_mtp_draft_image();
GpuMcuWorkerImage gpu_mcu_head_screen_image();
GpuMcuWorkerImage gpu_mcu_mtp_batch_ops_image();
GpuMcuWorkerImage gpu_mcu_ple_gather_image();

}
