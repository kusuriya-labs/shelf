#pragma once

#include <shelf/components/gpu_mcu/active_slot_table.h>
#include <shelf/core/memory/types.h>
#include <shelf/kernels/arch/ple/ple_gather.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/megakernel.h>
#include <shelf/models/qwen4/kernels/qwen4_35b/mcu_qwen4_abi.h>
#include <shelf/runtime/execution/weight_table.h>
#if !defined(SHELF_GPU_MCU_HSACO)
#include <shelf/components/spec/spec_sampling_coupling.h>
#endif

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace shelf::runtime::gpu_mcu {

inline constexpr uint32_t kBatchMtpMaxSlots = 16u;
inline constexpr uint32_t kBatchMtpMaxDrafts = 3u;
inline constexpr uint32_t kBatchMtpMaxVerifyRows = 64u;
inline constexpr uint32_t kBatchMtpMaxBurstRounds = 16u;
inline constexpr uint32_t kBatchMtpDefaultBurstRounds = 8u;
inline constexpr uint32_t kBatchMtpEmittedCap = 32u;
inline constexpr uint32_t kBatchMtpDraftStepPrepIdx = 0xFFFFu;
inline constexpr uint32_t kBatchMtpGdnBankRows = 64u;
inline constexpr uint32_t kBatchMtpMaxStopTokens = 8u;
inline constexpr uint32_t kBatchMtpMaxPleHeads = 64u;
inline constexpr uint32_t kBatchMtpDraftMaxAttnSplits = 8u;
inline constexpr uint32_t kBatchMtpSampleParts = 16u;
inline constexpr uint32_t kBatchMtpSampleMaxTopK = 64u;
inline constexpr uint32_t kBatchMtpPresenceBitsetWords = 8192u;

inline constexpr uint32_t batch_mtp_gdn_bank_rows(
    uint32_t active_verify_rows,
    uint32_t allocated_rows) noexcept {
    return active_verify_rows > allocated_rows ? active_verify_rows : allocated_rows;
}

inline constexpr uint32_t kBatchMtpGridSharedWgp = 128u;
inline constexpr uint32_t kBatchMtpGridExclusive = 124u;

inline constexpr const char* kGpuMcuBatchMtpDraftFp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_fp8";
inline constexpr const char* kGpuMcuBatchMtpDraftTp2Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_tp2_fp8";
inline constexpr const char* kGpuMcuBatchMtpVerifyRotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_rotg4";
inline constexpr const char* kGpuMcuBatchMtpVerifyBf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_bf16";
inline constexpr const char* kGpuMcuBatchMtpVerifyFp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_fp8";
inline constexpr const char* kGpuMcuBatchMtpVerifyTp2RotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_rotg4";
inline constexpr const char* kGpuMcuBatchMtpVerifyTp2Bf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_bf16";
inline constexpr const char* kGpuMcuBatchMtpVerifyTp2Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tp2_fp8";
inline constexpr const char* kGpuMcuBatchMtpVerifyTreeM13RotG4Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tree_m13_rotg4";
inline constexpr const char* kGpuMcuBatchMtpVerifyTreeM13Bf16Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tree_m13_bf16";
inline constexpr const char* kGpuMcuBatchMtpVerifyTreeM13Fp8Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_verify_tree_m13_fp8";
inline constexpr const char* kGpuMcuBatchHsRotatePrepSymbol =
    "shelf_gpu_mcu_batch_hs_rotate_prep";
inline constexpr const char* kGpuMcuBatchHsFwdR4Symbol =
    "shelf_gpu_mcu_batch_hs_fwd_r4";
inline constexpr const char* kGpuMcuBatchHsFwdWmma16Symbol =
    "shelf_gpu_mcu_batch_hs_fwd_wmma16";
inline constexpr const char* kGpuMcuBatchHsFwdWmma48Symbol =
    "shelf_gpu_mcu_batch_hs_fwd_wmma48";
inline constexpr const char* kGpuMcuBatchHsPickSymbol =
    "shelf_gpu_mcu_batch_hs_pick";
inline constexpr const char* kGpuMcuBatchHsDedupSymbol =
    "shelf_gpu_mcu_batch_hs_dedup";
inline constexpr const char* kGpuMcuBatchHsRefineArgmaxSymbol =
    "shelf_gpu_mcu_batch_hs_refine_argmax";
inline constexpr const char* kGpuMcuBatchMtpDraftStepSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_draft_step";
inline constexpr const char* kGpuMcuBatchMtpPleGatherSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_ple_gather";
inline constexpr const char* kGpuMcuBatchMtpAcceptStepSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_accept_step";
inline constexpr const char* kGpuMcuBatchMtpRollbackSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_rollback";
inline constexpr const char* kGpuMcuBatchMtpGdnFlushSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_gdn_flush";
inline constexpr const char* kGpuMcuBatchMtpCopyHiddenSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_copy_hidden";
inline constexpr const char* kGpuMcuBatchMtpSampleScreenedSymbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_sample_screened";
inline constexpr const char* kGpuMcuBatchMtpSampleFullS1Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_sample_full_s1";
inline constexpr const char* kGpuMcuBatchMtpSampleFullS2Symbol =
    "shelf_gpu_mcu_qwen4_35b_batch_mtp_sample_full_s2";

inline constexpr std::size_t kBatchMtpDraftOffHyperA = 0u;
inline constexpr std::size_t kBatchMtpDraftOffHyperB =
    kBatchMtpDraftOffHyperA + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 16384u;
inline constexpr std::size_t kBatchMtpDraftOffNormed =
    kBatchMtpDraftOffHyperB + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 16384u;
inline constexpr std::size_t kBatchMtpDraftOffHcLow =
    kBatchMtpDraftOffNormed + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 16384u;
inline constexpr std::size_t kBatchMtpDraftOffHcUp =
    kBatchMtpDraftOffHcLow + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 512u;
inline constexpr std::size_t kBatchMtpDraftOffMixed =
    kBatchMtpDraftOffHcUp + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 16384u;
inline constexpr std::size_t kBatchMtpDraftOffSublayer =
    kBatchMtpDraftOffMixed + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 4096u;
inline constexpr std::size_t kBatchMtpDraftOffInject =
    kBatchMtpDraftOffSublayer + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 4096u;
inline constexpr std::size_t kBatchMtpDraftOffEmbedNorm =
    kBatchMtpDraftOffInject + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 512u;
inline constexpr std::size_t kBatchMtpDraftOffEmbedProj =
    kBatchMtpDraftOffEmbedNorm + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 4096u;
inline constexpr std::size_t kBatchMtpDraftOffYprime =
    kBatchMtpDraftOffEmbedProj + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 4096u;
inline constexpr std::size_t kBatchMtpDraftOffQCodes =
    kBatchMtpDraftOffYprime + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 16384u * sizeof(float);
inline constexpr std::size_t kBatchMtpDraftOffQScales =
    kBatchMtpDraftOffQCodes + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 260u * 128u;
inline constexpr std::size_t kBatchMtpDraftOffUnion =
    kBatchMtpDraftOffQScales + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 260u * sizeof(float) + 16384u;

inline constexpr uint32_t kBatchMtpDraftInjectScaleOff = kBatchMtpMaxVerifyRows * 260u;

inline constexpr std::size_t kBatchMtpDraftAttnOffQproj = kBatchMtpDraftOffUnion;
inline constexpr std::size_t kBatchMtpDraftAttnOffKraw =
    kBatchMtpDraftAttnOffQproj + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 16384u;
inline constexpr std::size_t kBatchMtpDraftAttnOffVraw =
    kBatchMtpDraftAttnOffKraw + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 1024u;
inline constexpr std::size_t kBatchMtpDraftAttnOffQrot =
    kBatchMtpDraftAttnOffVraw + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 1024u;
inline constexpr std::size_t kBatchMtpDraftAttnOffGated =
    kBatchMtpDraftAttnOffQrot + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 8192u;
inline constexpr std::size_t kBatchMtpDraftAttnOffPartials =
    kBatchMtpDraftAttnOffGated + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 8192u;

inline constexpr std::size_t kBatchMtpDraftMoeOffSharedGate = kBatchMtpDraftOffUnion;
inline constexpr std::size_t kBatchMtpDraftMoeOffSharedUp =
    kBatchMtpDraftMoeOffSharedGate + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 1024u;
inline constexpr std::size_t kBatchMtpDraftMoeOffSharedOut =
    kBatchMtpDraftMoeOffSharedUp + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 1024u;
inline constexpr std::size_t kBatchMtpDraftMoeOffRoutedGate =
    kBatchMtpDraftMoeOffSharedOut + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 4096u;
inline constexpr std::size_t kBatchMtpDraftMoeOffRoutedUp =
    kBatchMtpDraftMoeOffRoutedGate + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 8192u;
inline constexpr std::size_t kBatchMtpDraftMoeOffRoutedOut =
    kBatchMtpDraftMoeOffRoutedUp + static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 8192u;

inline constexpr std::size_t kBatchMtpDraftScratchBytes = 16u * 1024u * 1024u;

static_assert((kBatchMtpDraftOffUnion % 256u) == 0u);
static_assert((kBatchMtpDraftOffQCodes % 256u) == 0u);
static_assert((kBatchMtpDraftOffQScales % 256u) == 0u);
static_assert(kBatchMtpDraftOffUnion - kBatchMtpDraftOffQScales >=
              (static_cast<std::size_t>(kBatchMtpDraftInjectScaleOff) +
               static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 64u) * sizeof(float));
static_assert(kBatchMtpDraftAttnOffPartials +
                  16u * 16u * kBatchMtpDraftMaxAttnSplits * 258u * sizeof(float) <=
              kBatchMtpDraftScratchBytes);
static_assert(kBatchMtpDraftMoeOffRoutedOut +
                  static_cast<std::size_t>(kBatchMtpMaxVerifyRows) * 32768u <=
              kBatchMtpDraftScratchBytes);

struct alignas(64) McuBatchMtpGdnAnchorState {
    uint32_t cur_bank = 0u;
    uint32_t prev_slot_count = 0u;
    uint32_t bank_row_stride = kBatchMtpGdnBankRows;
    uint32_t defer_store = 1u;
    uint32_t prev_slot_id[kBatchMtpMaxSlots]{};
    uint32_t prev_row_begin[kBatchMtpMaxSlots]{};
    uint32_t prev_committed[kBatchMtpMaxSlots]{};
};

struct alignas(16) McuBatchMtpDraftArgs {
    const ::shelf::runtime::WeightSlot* weights = nullptr;
    const ::shelf::runtime::StaticParameterSlot* params = nullptr;
    uint32_t* error_word = nullptr;
    const int32_t* token_ids = nullptr;
    const uint32_t* positions = nullptr;
    const uint8_t* row_slot = nullptr;
    const uint8_t* row_hidden_off = nullptr;
    const ::shelf::bf16_t* slot_hidden_in_ptrs[kBatchMtpMaxSlots]{};
    uint32_t slot_last_row[kBatchMtpMaxSlots]{};
    ::shelf::bf16_t* wide_hidden_out = nullptr;
    ::shelf::bf16_t* final_hidden_out = nullptr;
    uint8_t* scratch = nullptr;
    ::shelf::kernel::Qwen4_35bCtrl* ctrl = nullptr;
    ::shelf::kernel::Qwen4_35bVerifyCtrl* verify_ctrl = nullptr;

    uint8_t* fp8_k_pool = nullptr;
    uint8_t* fp8_v_pool = nullptr;
    float* fp8_k_scale_pool = nullptr;
    float* fp8_v_scale_pool = nullptr;
    const uint32_t* slot_block_tables[kBatchMtpMaxSlots]{};
    uint32_t slot_kv_valid_from[kBatchMtpMaxSlots]{};
    uint32_t slot_sink_valid[kBatchMtpMaxSlots]{};
    uint32_t block_table_stride = 0u;
    uint32_t num_pages = 0u;
    uint32_t page_tokens = 0u;
    uint32_t sink_tokens = 0u;
    uint32_t window_tokens = 0u;

    const double* rope_inv_freq = nullptr;
    uint32_t rope_has_inv_freq = 0u;
    float rope_theta = 10000000.0f;
    float rope_attention_factor = 1.0f;
    float eps = 1e-6f;
    uint32_t active_slots = 0u;
    uint32_t total_rows = 0u;

    uint32_t w_embed = ::shelf::runtime::kNoWeight;
    uint32_t w_fc_embed = ::shelf::runtime::kNoWeight;
    uint32_t w_fc_hidden = ::shelf::runtime::kNoWeight;
    uint32_t w_attn_hc_down = ::shelf::runtime::kNoWeight;
    uint32_t w_attn_hc_up = ::shelf::runtime::kNoWeight;
    uint32_t w_attn_hc_inject = ::shelf::runtime::kNoWeight;
    uint32_t w_q = ::shelf::runtime::kNoWeight;
    uint32_t w_k = ::shelf::runtime::kNoWeight;
    uint32_t w_v = ::shelf::runtime::kNoWeight;
    uint32_t w_o = ::shelf::runtime::kNoWeight;
    uint32_t w_mlp_hc_down = ::shelf::runtime::kNoWeight;
    uint32_t w_mlp_hc_up = ::shelf::runtime::kNoWeight;
    uint32_t w_mlp_hc_inject = ::shelf::runtime::kNoWeight;
    uint32_t w_router = ::shelf::runtime::kNoWeight;
    uint32_t w_shared_gate = ::shelf::runtime::kNoWeight;
    uint32_t w_shared_gate_proj = ::shelf::runtime::kNoWeight;
    uint32_t w_shared_up_proj = ::shelf::runtime::kNoWeight;
    uint32_t w_shared_down_proj = ::shelf::runtime::kNoWeight;
    uint32_t w_gate_experts = ::shelf::runtime::kNoWeight;
    uint32_t w_up_experts = ::shelf::runtime::kNoWeight;
    uint32_t w_down_experts = ::shelf::runtime::kNoWeight;
    uint32_t w_mixer_down = ::shelf::runtime::kNoWeight;
    uint32_t w_mixer_up = ::shelf::runtime::kNoWeight;

    uint32_t p_enorm = ::shelf::runtime::kNoParameter;
    uint32_t p_hnorm = ::shelf::runtime::kNoParameter;
    uint32_t p_attn_hc_norm = ::shelf::runtime::kNoParameter;
    uint32_t p_q_norm = ::shelf::runtime::kNoParameter;
    uint32_t p_k_norm = ::shelf::runtime::kNoParameter;
    uint32_t p_mlp_hc_norm = ::shelf::runtime::kNoParameter;
    uint32_t p_mixer_norm = ::shelf::runtime::kNoParameter;
    uint32_t tp_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t reserved0 = 0u;
    void* fg_my_inbox = nullptr;
    void* fg_peer_inbox = nullptr;
    uint32_t* fg_my_flags = nullptr;
    uint32_t* fg_peer_flags = nullptr;
    uint32_t* fg_aborted = nullptr;
};

struct alignas(16) McuBatchMtpVerifyArgs {
    ::shelf::kernel::Qwen4_35bMegakernelArgs base{};
    McuBatchMtpGdnAnchorState* anchor = nullptr;
};

struct alignas(16) McuBatchMtpHeadArgs {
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
    uint32_t hot = 0u;
    uint32_t max_unique = 0u;
    float* full_logits = nullptr;
    uint32_t full_vocab = 0u;
    uint32_t layout_rows = 0u;
};

struct alignas(64) McuBatchMtpSlotSamplingState {
    float temperature[kBatchMtpMaxSlots]{};
    float top_p[kBatchMtpMaxSlots]{};
    float min_p[kBatchMtpMaxSlots]{};
    float presence_penalty[kBatchMtpMaxSlots]{};
    uint64_t seed[kBatchMtpMaxSlots]{};
    uint64_t sample_index[kBatchMtpMaxSlots]{};
    uint32_t orig_slot[kBatchMtpMaxSlots]{};
    uint32_t has_orig_slot = 0u;
    uint32_t* presence_bitsets = nullptr;
    uint32_t presence_bitset_words = 0u;
    uint32_t top_k = 0u;
    uint32_t vocab_size = 0u;
    uint32_t any_presence_penalty = 0u;
};

struct alignas(16) McuBatchMtpSampleArgs {
    const float* logits = nullptr;
    const void* hs_scratch = nullptr;
    const int32_t* verify_tokens = nullptr;
    const McuBatchMtpSlotSamplingState* sampling = nullptr;
    float* part_topk_val = nullptr;
    int32_t* part_topk_id = nullptr;
    uint32_t* part_invalid = nullptr;
    int32_t* out_tokens = nullptr;
    uint32_t* error_word = nullptr;
    uint32_t rows = 0u;
    uint32_t vocab = 0u;
    uint32_t hidden_size = 0u;
    uint32_t hot = 0u;
    uint32_t active_slots = 0u;
    uint32_t verify_stride = 0u;
    uint32_t is_draft = 0u;
    uint32_t draft_step_idx = 0u;
    uint32_t parts = kBatchMtpSampleParts;
    uint32_t layout_rows = 0u;
};

struct alignas(16) McuBatchMtpDraftStepArgs {
    const float* refine_max_val = nullptr;
    const int32_t* refine_max_id = nullptr;
    const uint32_t* unique_count = nullptr;
    int32_t* verify_tokens = nullptr;
    uint32_t* error_word = nullptr;
    int32_t* next_draft_tokens = nullptr;
    uint32_t* next_draft_positions = nullptr;
    const uint32_t* cur_target_pos = nullptr;
    McuShadowNgramState* shadow_ngram = nullptr;
    uint32_t* branch_skip_flag = nullptr;
    const int32_t* sampled_tokens = nullptr;
    uint32_t active_slots = 0u;
    uint32_t drafts = 0u;
    uint32_t step_idx = 0u;
    uint32_t max_unique = 0u;
    uint32_t verify_stride = 0u;
    uint32_t tp_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t vocab_col_offset = 0u;
    uint32_t reserved0 = 0u;
    void* tp_my_aux = nullptr;
    void* tp_peer_aux = nullptr;
    uint32_t* tp_my_flags = nullptr;
    uint32_t* tp_aborted = nullptr;
};

struct alignas(16) McuBatchMtpPleGatherArgs {
    const ::shelf::kernel::PleGatherNgramHead* ngram_heads = nullptr;
    const int32_t* verify_tokens = nullptr;
    ::shelf::bf16_t* output = nullptr;
    uint32_t active_slots = 0u;
    uint32_t verify_stride = 0u;
    uint32_t head_count = 0u;
    uint32_t row_width = 0u;
    uint32_t output_row_stride = 0u;
    uint32_t ngram_size = 0u;
    uint32_t heads_per_ngram = 0u;
    int32_t eos_token_id = 0;
    uint32_t slot_prefix_tail_len[kBatchMtpMaxSlots]{};
    int32_t slot_prefix_tail[kBatchMtpMaxSlots][8]{};
    int64_t layer_multipliers[8]{};
    int64_t head_vocab_sizes[kBatchMtpMaxPleHeads]{};
};

struct alignas(16) McuBatchMtpRollbackArgs {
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
    uint32_t count = 0u;
    uint32_t reserved0 = 0u;
    uint32_t slots[kBatchMtpMaxSlots]{};
    uint32_t gdn_conv_rows[kBatchMtpMaxSlots]{};
    uint32_t qsa_rows[kBatchMtpMaxSlots]{};
};

struct alignas(16) McuBatchMtpGdnFlushArgs {
    float* recurrent_base = nullptr;
    const float* compact_delta = nullptr;
    const float* compact_k = nullptr;
    const float* compact_a = nullptr;
    McuBatchMtpGdnAnchorState* anchor = nullptr;
    uint64_t recurrent_slot_stride = 0u;
    uint64_t recurrent_layer_stride = 0u;
    uint64_t compact_delta_layer_stride = 0u;
    uint64_t compact_k_layer_stride = 0u;
    uint64_t compact_a_layer_stride = 0u;
    uint32_t max_sequences = 0u;
    uint32_t num_gdn_states = 0u;
    uint32_t num_v_heads = 32u;
    uint32_t bank = 0u;
    uint32_t bank_row_stride = kBatchMtpGdnBankRows;
    uint32_t count = 0u;
    uint32_t clear_anchor = 1u;
    uint32_t slots[kBatchMtpMaxSlots]{};
    uint32_t row_begin[kBatchMtpMaxSlots]{};
    uint32_t committed[kBatchMtpMaxSlots]{};
};

struct alignas(16) McuBatchMtpCopyHiddenArgs {
    const uint8_t* src_base = nullptr;
    uint8_t* dst_ptrs[kBatchMtpMaxSlots]{};
    uint32_t src_row_begin[kBatchMtpMaxSlots]{};
    uint32_t row_counts[kBatchMtpMaxSlots]{};
    uint32_t row_bytes = 0u;
    uint32_t count = 0u;
};

struct alignas(64) McuBatchMtpAcceptOutput {
    uint32_t rounds_executed = 0u;
    uint32_t total_verify_rows = 0u;
    uint32_t error_code = 0u;
    uint32_t stop_reason = 0u;
    uint32_t repack_events = 0u;
    uint32_t partial_exits = 0u;
    uint32_t slot_emitted_count[kBatchMtpMaxSlots]{};
    uint32_t slot_proposed_drafts[kBatchMtpMaxSlots]{};
    uint32_t slot_accepted_drafts[kBatchMtpMaxSlots]{};
    uint32_t slot_full_accepts[kBatchMtpMaxSlots]{};
    uint32_t slot_partial_accepts[kBatchMtpMaxSlots]{};
    uint32_t slot_verify_rows[kBatchMtpMaxSlots]{};
    uint32_t slot_final_target_pos[kBatchMtpMaxSlots]{};
    uint32_t slot_final_last_pos[kBatchMtpMaxSlots]{};
    uint32_t slot_final_last_len[kBatchMtpMaxSlots]{};
    int32_t slot_final_last_tokens[kBatchMtpMaxSlots][kBatchMtpMaxDrafts + 1u]{};
    int32_t slot_pending_token[kBatchMtpMaxSlots]{};
    uint32_t slot_finished[kBatchMtpMaxSlots]{};
    int32_t slot_emitted[kBatchMtpMaxSlots][kBatchMtpEmittedCap]{};
    uint32_t slot_ngram_total_tokens[kBatchMtpMaxSlots]{};
    uint32_t slot_ngram_copy_mode[kBatchMtpMaxSlots]{};
    uint32_t slot_ngram_copy_streak[kBatchMtpMaxSlots]{};
    uint32_t slot_ngram_fail_streak[kBatchMtpMaxSlots]{};
    uint32_t slot_ngram_replace_hits[kBatchMtpMaxSlots]{};
    uint32_t slot_ngram_extend_hits[kBatchMtpMaxSlots]{};
    uint32_t slot_ngram_full_skip_hits[kBatchMtpMaxSlots]{};
};

struct alignas(16) McuBatchMtpAcceptArgs {
    const float* refine_max_val = nullptr;
    const int32_t* refine_max_id = nullptr;
    const uint32_t* unique_count = nullptr;
    const uint32_t* error_word = nullptr;
    int32_t* verify_tokens = nullptr;
    uint32_t* verify_positions = nullptr;
    int32_t* draft0_tokens = nullptr;
    uint32_t* draft0_positions = nullptr;
    uint8_t* draft0_row_slot = nullptr;
    uint8_t* draft0_row_hidden_off = nullptr;
    McuBatchMtpDraftArgs* draft0_args = nullptr;
    McuBatchMtpPleGatherArgs* ple_args = nullptr;
    McuBatchMtpGdnAnchorState* anchor = nullptr;
    McuBatchMtpRollbackArgs* rollback_args = nullptr;
    McuBatchMtpGdnFlushArgs* gdn_flush_args = nullptr;
    McuBatchMtpCopyHiddenArgs* copy_hidden_args = nullptr;
    McuShadowNgramState* shadow_ngram = nullptr;
    McuBatchMtpAcceptOutput* output = nullptr;
    uint32_t* loop_continue_flag = nullptr;
    uint32_t* skip_flush_and_continue_flag = nullptr;
    McuActiveSlotTable<kBatchMtpMaxSlots>* slot_table = nullptr;
    const uint32_t* host_yield_requested = nullptr;
    uint32_t* verify_slots = nullptr;
    McuBatchMtpDraftArgs* draft1_args = nullptr;
    McuBatchMtpDraftArgs* draft2_args = nullptr;
    McuBatchMtpHeadArgs* draft0_head_args = nullptr;
    McuBatchMtpHeadArgs* draft1_head_args = nullptr;
    McuBatchMtpHeadArgs* draft2_head_args = nullptr;
    McuBatchMtpHeadArgs* verify_head_args = nullptr;
    McuBatchMtpDraftStepArgs* ngram_prep_args = nullptr;
    McuBatchMtpDraftStepArgs* draft0_step_args = nullptr;
    McuBatchMtpDraftStepArgs* draft1_step_args = nullptr;
    McuBatchMtpDraftStepArgs* draft2_step_args = nullptr;
    McuBatchMtpSampleArgs* draft0_sample_args = nullptr;
    McuBatchMtpSampleArgs* draft1_sample_args = nullptr;
    McuBatchMtpSampleArgs* draft2_sample_args = nullptr;
    McuBatchMtpSampleArgs* verify_sample_args = nullptr;
    McuBatchMtpVerifyArgs* verify_args = nullptr;
    const ::shelf::bf16_t* verify_wide_hidden = nullptr;
    uint8_t* slot_hidden_cache_dst[kBatchMtpMaxSlots]{};
    uint32_t* cur_target_pos = nullptr;
    uint32_t slot_seq_id[kBatchMtpMaxSlots]{};
    uint32_t slot_max_target_pos[kBatchMtpMaxSlots]{};
    uint32_t slot_max_draft_pos[kBatchMtpMaxSlots]{};
    uint32_t slot_remaining_tokens[kBatchMtpMaxSlots]{};
    uint32_t slot_ignore_eos[kBatchMtpMaxSlots]{};
    uint32_t active_slots = 0u;
    uint32_t drafts = 0u;
    uint32_t verify_stride = 0u;
    uint32_t max_unique = 0u;
    uint32_t max_rounds = 1u;
    uint32_t cur_round = 0u;
    uint32_t stop_token_count = 0u;
    int32_t stop_tokens[kBatchMtpMaxStopTokens]{};
    const int32_t* sampled_tokens = nullptr;
    McuBatchMtpSlotSamplingState* sampling = nullptr;
    uint32_t tp_size = 1u;
    uint32_t tp_rank = 0u;
    uint32_t vocab_col_offset = 0u;
    uint32_t tp_pad = 0u;
    void* tp_my_aux = nullptr;
    void* tp_peer_aux = nullptr;
    uint32_t* tp_my_flags = nullptr;
    uint32_t* tp_aborted = nullptr;
};

#if !defined(SHELF_GPU_MCU_HSACO)
enum class BatchMtpSamplingKind : uint8_t {
    Unsupported = 0u,
    Greedy = 1u,
    StochasticTopK = 2u,
};

struct BatchMtpSamplingDecision {
    BatchMtpSamplingKind kind = BatchMtpSamplingKind::Unsupported;
    bool draft_gumbel_coupling = false;
    bool any_presence_penalty = false;
    uint32_t uniform_top_k = 0u;
};

inline BatchMtpSamplingDecision classify_batch_mtp_sampling(
    std::span<const ::shelf::scheduling::SamplingConfig> configs,
    const ::shelf::runtime::SpecCouplingPolicy& policy) noexcept {
    BatchMtpSamplingDecision out{};
    if (configs.empty() || configs.size() > kBatchMtpMaxSlots) return out;
    bool all_greedy = true;
    for (const auto& cfg : configs) {
        if (cfg.langmix_guard_flags != 0u) return out;
        if (!std::isfinite(cfg.temperature) || cfg.temperature < 0.0f) return out;
        if (!std::isfinite(cfg.presence_penalty) ||
            cfg.presence_penalty < ::shelf::scheduling::kMinPresencePenalty ||
            cfg.presence_penalty > ::shelf::scheduling::kMaxPresencePenalty) {
            return out;
        }
        if (cfg.temperature != 0.0f || cfg.presence_penalty != 0.0f) {
            all_greedy = false;
        }
    }
    if (all_greedy) {
        out.kind = BatchMtpSamplingKind::Greedy;
        return out;
    }
    uint32_t uniform_k = 0u;
    if (!::shelf::runtime::spec_batch_homogeneous_partitioned_topk(configs, uniform_k)) {
        return out;
    }
    bool any_pres = false;
    for (const auto& cfg : configs) {
        if (!std::isfinite(cfg.top_p) || !(cfg.top_p > 0.0f) || cfg.top_p > 1.0f) return out;
        if (!std::isfinite(cfg.min_p) || cfg.min_p < 0.0f || cfg.min_p > 1.0f) return out;
        if (cfg.presence_penalty != 0.0f) any_pres = true;
    }
    out.kind = BatchMtpSamplingKind::StochasticTopK;
    out.uniform_top_k = uniform_k;
    out.any_presence_penalty = any_pres;
    out.draft_gumbel_coupling = !policy.is_off();
    return out;
}
#endif

inline bool parse_batch_mtp_enabled(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return false;
    return std::strcmp(env, "1") == 0;
}

inline uint32_t parse_batch_mtp_burst_rounds(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return kBatchMtpDefaultBurstRounds;
    if (*env < '0' || *env > '9') return kBatchMtpDefaultBurstRounds;
    char* end = nullptr;
    const unsigned long val = std::strtoul(env, &end, 10);
    if (end == env || *end != '\0' || val == 0ul) return kBatchMtpDefaultBurstRounds;
    if (val > kBatchMtpMaxBurstRounds) return kBatchMtpMaxBurstRounds;
    return static_cast<uint32_t>(val);
}

inline bool batch_mtp_env_enabled() noexcept {
    return parse_batch_mtp_enabled(std::getenv("SHELF_MCU_BATCH_MTP"));
}

inline uint32_t batch_mtp_env_burst_rounds() noexcept {
    return parse_batch_mtp_burst_rounds(nullptr);
}

inline int parse_batch_mtp_ngram_override(const char* env) noexcept {
    if (env == nullptr || env[0] == '\0') return -1;
    if (std::strcmp(env, "0") == 0) return 0;
    return 1;
}

inline constexpr int batch_mtp_env_ngram_override() noexcept { return -1; }

inline constexpr uint32_t batch_mtp_round_limit(uint32_t requested, uint32_t stride,
                                                 bool keep_resident) noexcept {
    if (!keep_resident || requested == 0u || stride < 2u || stride > kBatchMtpMaxDrafts + 1u) return 1u;
    const uint32_t capacity = kBatchMtpEmittedCap / stride;
    return requested < capacity ? requested : capacity;
}

struct BatchMtpAnchorSlotContract {
    uint32_t slot_id = 0u;
    uint32_t anchor_pos = 0u;
    uint32_t committed_pos = 0u;
    uint32_t pending_rows = 0u;
};

struct BatchMtpAnchorBurstContract {
    uint32_t active_slots = 0u;
    uint32_t cur_bank = 0u;
    uint32_t rounds = 0u;
    bool flushed = true;
    BatchMtpAnchorSlotContract slots[kBatchMtpMaxSlots]{};

    bool init(uint32_t count, const uint32_t* slot_ids, const uint32_t* start_pos) noexcept {
        if (count == 0u || count > kBatchMtpMaxSlots || slot_ids == nullptr || start_pos == nullptr) {
            return false;
        }
        for (uint32_t i = 0u; i < count; ++i) {
            for (uint32_t j = i + 1u; j < count; ++j) {
                if (slot_ids[i] == slot_ids[j]) return false;
            }
        }
        active_slots = count;
        cur_bank = 0u;
        rounds = 0u;
        flushed = true;
        for (uint32_t i = 0u; i < count; ++i) {
            slots[i].slot_id = slot_ids[i];
            slots[i].anchor_pos = start_pos[i];
            slots[i].committed_pos = start_pos[i];
            slots[i].pending_rows = 0u;
        }
        return true;
    }

    bool apply_round(const uint32_t* committed_rows, uint32_t max_rows_per_slot, bool continue_burst) noexcept {
        if (active_slots == 0u || committed_rows == nullptr || max_rows_per_slot == 0u) return false;
        if (rounds > 0u) {
            for (uint32_t i = 0u; i < active_slots; ++i) {
                slots[i].anchor_pos += slots[i].pending_rows;
                if (slots[i].anchor_pos != slots[i].committed_pos) return false;
                slots[i].pending_rows = 0u;
            }
        }
        for (uint32_t i = 0u; i < active_slots; ++i) {
            const uint32_t c = committed_rows[i];
            if (c == 0u || c > max_rows_per_slot) return false;
            slots[i].committed_pos += c;
            slots[i].pending_rows = c;
        }
        ++rounds;
        flushed = false;
        if (continue_burst) cur_bank ^= 1u;
        return true;
    }

    bool flush_burst() noexcept {
        if (active_slots == 0u) return false;
        for (uint32_t i = 0u; i < active_slots; ++i) {
            slots[i].anchor_pos += slots[i].pending_rows;
            slots[i].pending_rows = 0u;
            if (slots[i].anchor_pos != slots[i].committed_pos) return false;
        }
        flushed = true;
        return true;
    }

    bool invariant_ok() const noexcept {
        if (active_slots == 0u || active_slots > kBatchMtpMaxSlots) return false;
        if (cur_bank > 1u) return false;
        for (uint32_t i = 0u; i < active_slots; ++i) {
            if (slots[i].anchor_pos + slots[i].pending_rows != slots[i].committed_pos) return false;
            if (flushed && slots[i].pending_rows != 0u) return false;
        }
        return true;
    }
};

}
