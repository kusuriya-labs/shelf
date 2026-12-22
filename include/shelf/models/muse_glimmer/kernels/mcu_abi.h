#pragma once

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
inline constexpr const char* kMuseMcuSymGemm5Gate = "shelf_muse_mcu_gemm5_gate";
inline constexpr const char* kMuseMcuSymQkvRotAppendK5 = "shelf_muse_mcu_qkv_rot_append_k5";
inline constexpr const char* kMuseMcuSymQkvRotAppendK4 = "shelf_muse_mcu_qkv_rot_append_k4";
inline constexpr const char* kMuseMcuSymQkvRotAppendBf16 = "shelf_muse_mcu_qkv_rot_append_bf16";
inline constexpr const char* kMuseMcuSymSparseProtK5 = "shelf_muse_mcu_sparse_prot_k5";
inline constexpr const char* kMuseMcuSymSparseProtK4 = "shelf_muse_mcu_sparse_prot_k4";
inline constexpr const char* kMuseMcuSymSparseProtBf16 = "shelf_muse_mcu_sparse_prot_bf16";
inline constexpr const char* kMuseMcuSymSparseScore = "shelf_muse_mcu_sparse_score";
inline constexpr const char* kMuseMcuSymSparseSelect = "shelf_muse_mcu_sparse_select";
inline constexpr const char* kMuseMcuSymAttnSplitK5 = "shelf_muse_mcu_attn_split_k5";
inline constexpr const char* kMuseMcuSymAttnSplitK4 = "shelf_muse_mcu_attn_split_k4";
inline constexpr const char* kMuseMcuSymAttnSplitBf16 = "shelf_muse_mcu_attn_split_bf16";
inline constexpr const char* kMuseMcuSymAttnReduceGateQ = "shelf_muse_mcu_attn_reduce_gate_q";
inline constexpr const char* kMuseMcuSymGemm5O = "shelf_muse_mcu_gemm5_o";
inline constexpr const char* kMuseMcuSymPostAttnResPreFfNormQ2 = "shelf_muse_mcu_post_attn_res_pre_ff_norm_q2";
inline constexpr const char* kMuseMcuSymGemm4MlpGu = "shelf_muse_mcu_gemm4_mlp_gu";
inline constexpr const char* kMuseMcuSymSwigluQuant = "shelf_muse_mcu_swiglu_quant";
inline constexpr const char* kMuseMcuSymGemm4MlpDown = "shelf_muse_mcu_gemm4_mlp_down";
inline constexpr const char* kMuseMcuSymPostFfTapNextPreAttn = "shelf_muse_mcu_post_ff_tap_next_pre_attn";
inline constexpr const char* kMuseMcuSymTailLmHead6 = "shelf_muse_mcu_tail_lm_head6";
inline constexpr const char* kMuseMcuSymTailHsFwd = "shelf_muse_mcu_tail_hs_fwd";
inline constexpr const char* kMuseMcuSymTailHsPick = "shelf_muse_mcu_tail_hs_pick";
inline constexpr const char* kMuseMcuSymTailHsRefine6 = "shelf_muse_mcu_tail_hs_refine6";
inline constexpr const char* kMuseMcuSymTailSampleStochHs = "shelf_muse_mcu_tail_sample_stoch_hs";
inline constexpr const char* kMuseMcuSymTailSampleStochFull = "shelf_muse_mcu_tail_sample_stoch_full";
inline constexpr const char* kMuseMcuSymTailSampleRewind = "shelf_muse_mcu_tail_sample_rewind";

inline constexpr std::uint32_t kMuseMcuMaxRows = 16u;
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
inline constexpr std::uint32_t kMuseMcuRingCap = 2048u;
inline constexpr std::uint32_t kMuseMcuMaxCtrlPages = 65536u;
inline constexpr std::uint32_t kMuseMcuLmMaxGroups = 1600u;
inline constexpr std::uint32_t kMuseMcuHsMaxUnique = 512u;

inline constexpr std::uint32_t kMuseMcuQkvSplits = 4u;
inline constexpr std::uint32_t kMuseMcuGateSplits = 4u;
inline constexpr std::uint32_t kMuseMcuOSplits = 2u;
inline constexpr std::uint32_t kMuseMcuMlpGuSplits = 2u;
inline constexpr std::uint32_t kMuseMcuMlpDownSplits = 4u;

struct alignas(64) MuseMcuControlState {
    std::uint32_t sparse_mode = 1u;
    std::uint32_t full_fallback_steps = 0u;
    std::uint32_t rewind_this_step = 0u;
    std::uint32_t used_sparse_this_step = 0u;
    float sparse_risk_thresh = 0.02f;
    float sparse_margin_thresh = 0.5f;
    float last_tail_risk = 0.0f;
    float last_min_margin = 0.0f;
    std::uint64_t steps_executed = 0u;
    std::uint64_t sparse_fallbacks = 0u;
    std::uint64_t total_rewinds = 0u;
};

struct alignas(256) MuseMcuWorkspace {
    alignas(128) std::uint32_t ring_tail[kMuseMcuKvHeads];
    alignas(128) std::uint32_t ctrl_pass[kMuseMcuKvHeads];
    alignas(128) float ctrl_hi[kMuseMcuKvHeads];
    alignas(128) float base_lse[kMuseMcuKvHeads][kMuseMcuQPerKv];
    alignas(128) float tail_risk_max;
    alignas(128) std::uint32_t used_sparse_any;
    alignas(128) std::uint32_t layer_use_sparse;
    alignas(128) std::uint32_t kv_centroid_done[kMuseMcuMaxLayers];
    alignas(128) std::uint32_t rewind_flag;
    alignas(16) std::uint32_t ring_pages[kMuseMcuKvHeads][kMuseMcuRingCap];
    alignas(16) float ctrl_scores[kMuseMcuKvHeads][kMuseMcuMaxCtrlPages];
    alignas(16) float ctrl_cent_scores[kMuseMcuKvHeads][kMuseMcuMaxCtrlPages];
    alignas(16) bf16_t hidden[kMuseMcuMaxRows][kMuseMcuHidden];
    alignas(16) bf16_t input_saved[kMuseMcuMaxRows][kMuseMcuHidden];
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
    alignas(16) float attn_out_part[kMuseMcuMaxRows][kMuseMcuQHeads][kMuseMcuAttnSplits][kMuseMcuHeadDim];
    alignas(16) float attn_m_part[kMuseMcuMaxRows][kMuseMcuQHeads][kMuseMcuAttnSplits];
    alignas(16) float attn_l_part[kMuseMcuMaxRows][kMuseMcuQHeads][kMuseMcuAttnSplits];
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
    const std::uint32_t* slots = nullptr;
    state::SequenceBlockTableDeviceView table{};
    state::PagedKVPoolRotG4View kv_rotg4{};
    state::PagedKVPoolBF16View kv_bf16{};
    state::PagedKVPoolRotG4View swa_kv_rotg4{};
    state::PagedKVPoolBF16View swa_kv_bf16{};
    std::uint32_t swa_ring_pages = 0u;
    std::uint32_t kv_is_rotg4 = 0u;
    std::uint32_t kv_k_bits = 5u;
    std::uint32_t rows = 0u;
    std::uint32_t layer_count = 0u;
    float rms_norm_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float sm_scale = 0.0f;
    std::uint32_t tap_count = 0u;
    std::uint32_t tap_layers[kMuseMcuMaxTaps]{};
    bf16_t* tap_outputs[kMuseMcuMaxTaps]{};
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
    MuseMcuControlState* ctrl = nullptr;
    std::uint32_t* error_word = nullptr;
};

struct alignas(64) MuseMcuLayerNodeArgs {
    const MuseMcuDynamicArgs* dyn = nullptr;
    std::uint32_t layer_idx = 0u;
    std::uint32_t tap_slot = 0xFFFFFFFFu;
    std::uint32_t reserved0 = 0u;
    std::uint32_t reserved1 = 0u;
};

}
