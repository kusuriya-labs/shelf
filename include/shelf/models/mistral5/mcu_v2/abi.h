#pragma once

#include <shelf/models/mistral5/config.h>
#include <shelf/models/mistral5/state/graph.h>
#include <shelf/models/mistral5/state/residency.h>
#include <shelf/components/gpu_mcu/infrastructure/worker_image.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

namespace shelf::mistral5::mcu_v2 {

inline constexpr const char* kM5Tp2Top2MergeSymbol = "shelf_gpu_mcu_m5_tp2_top2_merge";
inline constexpr const char* kM5ArStepAdvanceSymbol = "shelf_gpu_mcu_m5_ar_step_advance";
inline constexpr const char* kM5GumbelSampleStage1Symbol = "shelf_gpu_mcu_m5_gumbel_sample_dyn_stage1";
inline constexpr const char* kM5GumbelSampleStage2Symbol = "shelf_gpu_mcu_m5_gumbel_sample_dyn_stage2";
inline constexpr const char* kM5GumbelSample1StageSymbol = "shelf_gpu_mcu_m5_gumbel_sample_dyn_1stage";
inline constexpr const char* kM5TopPSampleDynSymbol = "shelf_gpu_mcu_m5_top_p_sample_dyn";
inline constexpr const char* kM5GdpCommitAllSymbol = "shelf_gpu_mcu_m5_gdp_commit_all_layers";
inline constexpr const char* kM5CopyBf16RowsSymbol = "shelf_gpu_mcu_m5_copy_bf16_rows";
inline constexpr const char* kM5MtpSingleDraftDecideSymbol = "shelf_gpu_mcu_m5_mtp_single_draft_decide";
inline constexpr const char* kM5MtpSingleVerifyAcceptSymbol = "shelf_gpu_mcu_m5_mtp_single_verify_accept";
inline constexpr const char* kM5MtpBatchDraftDecideSymbol = "shelf_gpu_mcu_m5_mtp_batch_draft_decide";
inline constexpr const char* kM5MtpBatchVerifyAcceptSymbol = "shelf_gpu_mcu_m5_mtp_batch_verify_accept";
inline constexpr const char* kM5MtpBatchCommitNextDescSymbol = "shelf_gpu_mcu_m5_mtp_batch_commit_next_desc";

inline constexpr std::uint32_t kM5CtrlAuxSlots = 4u;
inline constexpr std::uint32_t kM5CtrlMaxRows = kMistral5MaxBatchRows;
inline constexpr std::uint32_t kM5CtrlMaxLanes = kMistral5MaxConcurrentRequests;
inline constexpr std::uint32_t kM5ArMaxBurstSteps = 16u;
inline constexpr std::uint32_t kM5MtpMaxBurstRounds = 8u;
inline constexpr std::uint32_t kM5MtpMaxEmittedPerLane = kM5MtpMaxBurstRounds * 4u;
inline constexpr std::uint32_t kM5MaxGdpLayers = 48u;
inline constexpr std::uint32_t kM5CtrlVoteContinueBit = 1u << 0u;
inline constexpr std::uint32_t kM5CtrlVoteAbortBit = 1u << 1u;
inline constexpr std::uint32_t kM5CtrlVoteNanInfBit = 1u << 2u;

inline constexpr std::uint32_t kM5SamplingModeGreedy = 0u;
inline constexpr std::uint32_t kM5SamplingModeGumbel = 1u;
inline constexpr std::uint32_t kM5SamplingModeTopP = 2u;

inline constexpr std::uint32_t kM5MergeModeTop1 = 0u;
inline constexpr std::uint32_t kM5MergeModeTop2Margin = 1u;
inline constexpr std::uint32_t kM5MergeModeMaxValidate = 2u;
inline constexpr std::uint32_t kM5MergeModeBarrierOnly = 3u;
inline constexpr std::uint32_t kM5MergeModeBcastTokens = 4u;

enum class M5StopReason : std::uint32_t {
    None = 0u,
    MaxSteps = 1u,
    Eos = 2u,
    Abort = 3u,
    Timeout = 4u,
    NanInf = 5u,
};

using ::shelf::mistral5::Mistral5McuMode;

struct alignas(64) M5FgCtrlAuxSlot {
    float val0[kM5CtrlMaxRows];
    std::int32_t id0[kM5CtrlMaxRows];
    float val1[kM5CtrlMaxRows];
    std::int32_t id1[kM5CtrlMaxRows];
    std::uint32_t rows;
    std::uint32_t vote_flags;
    std::uint32_t epoch_seq;
    std::uint32_t pad[13];
    std::uint8_t tail_pad[4096u - (kM5CtrlMaxRows * 16u + 64u)];
};

static_assert(sizeof(M5FgCtrlAuxSlot) == 4096u);
static_assert(alignof(M5FgCtrlAuxSlot) == 64u);

struct alignas(64) M5FgCtrlAux {
    M5FgCtrlAuxSlot slots[kM5CtrlAuxSlots];
};

static_assert(sizeof(M5FgCtrlAux) == 16384u);
static_assert(alignof(M5FgCtrlAux) == 64u);

struct alignas(64) M5GumbelDynParams {
    float lmax[kM5CtrlMaxRows];
    float temperature[kM5CtrlMaxRows];
    float min_delta[kM5CtrlMaxRows];
    float top_p[kM5CtrlMaxRows];
    float min_p[kM5CtrlMaxRows];
    std::uint64_t seed[kM5CtrlMaxRows];
    std::uint64_t sample_index[kM5CtrlMaxRows];
    std::uint64_t lane_seed[kM5CtrlMaxLanes];
    std::uint64_t lane_base_sample_index[kM5CtrlMaxLanes];
    float lane_temperature[kM5CtrlMaxLanes];
    float lane_min_delta[kM5CtrlMaxLanes];
    float lane_top_p[kM5CtrlMaxLanes];
    float lane_min_p[kM5CtrlMaxLanes];
};

static_assert(alignof(M5GumbelDynParams) == 64u);

struct alignas(64) M5GdpCommitTable {
    std::uint32_t num_layers;
    std::uint32_t pad0;
    std::uint64_t ssm_elems;
    std::uint64_t q_elems;
    std::uint64_t k_elems;
    std::uint64_t v_elems;
    const float* ssm_snaps[kM5MaxGdpLayers];
    float* ssm_states[kM5MaxGdpLayers];
    const bf16_t* q_snaps[kM5MaxGdpLayers];
    bf16_t* q_states[kM5MaxGdpLayers];
    const bf16_t* k_snaps[kM5MaxGdpLayers];
    bf16_t* k_states[kM5MaxGdpLayers];
    const bf16_t* v_snaps[kM5MaxGdpLayers];
    bf16_t* v_states[kM5MaxGdpLayers];
};

static_assert(alignof(M5GdpCommitTable) == 64u);

struct alignas(16) M5MtpRoundSummary {
    std::uint32_t planned_k;
    std::uint32_t drafted;
    std::uint32_t accepted;
    std::uint32_t emitted_n;
    std::uint32_t early_stopped;
    std::uint32_t pad0;
    std::uint32_t pad1;
    std::uint32_t pad2;
};

struct alignas(64) M5McuLoopState {
    std::uint32_t continue_flag;
    std::uint32_t next_branch_pc;
    std::uint32_t steps_completed;
    std::uint32_t max_burst_steps;
    std::uint32_t stop_reason;
    std::uint32_t num_lanes;
    std::uint32_t ignore_eos_mask;
    std::int32_t eos_token_id;
    std::uint32_t dcp_rank;
    std::uint32_t dcp_world;
    std::uint32_t dcp_page_size;
    std::uint32_t dsa_topk;
    std::uint32_t mtp_dsa_topk;
    std::uint32_t single_slot_mode;
    std::uint32_t tp_size;
    std::uint32_t sampling_mode;

    std::uint32_t mtp_mode;
    std::uint32_t mtp_planned_k;
    std::uint32_t mtp_actual_k;
    std::uint32_t mtp_early_stopped;
    std::uint32_t mtp_pending_cnt;
    std::int32_t mtp_pending_token;
    std::uint32_t cur_seq;
    std::uint32_t committed_mtp_len;
    std::uint32_t stop_seq_limit;
    std::uint32_t max_remaining_tokens;
    std::uint32_t max_draft_cap;
    std::uint32_t verify_budget_cap;
    std::uint32_t gdp_enabled;
    std::uint32_t need_gdp_rollback;
    std::uint32_t gdp_snap_idx;
    std::uint32_t mtp_copy_src_row;
    std::uint32_t mtp_copy_count;
    std::uint32_t mtp_batch_max_rows;

    std::uint32_t dyn_k_enabled;
    std::uint32_t dyn_k_spec_rounds;
    std::uint32_t dyn_k_min_rounds_k0;
    std::uint32_t dyn_k_min_rounds_scale;
    double dyn_k_acc_ema;
    double dyn_k_ema_alpha;
    float dyn_k_min_acc_any;
    float dyn_k_min_acc_full;
    float dyn_k_margin_thresh;
    float pad_f0;

    std::uint32_t pc_draft0[4];
    std::uint32_t pc_draft_next[3];
    std::uint32_t pc_verify[4];
    std::uint32_t pc_d1_bucket[kM5CtrlMaxRows + 1u];

    std::int32_t step_tokens[kM5CtrlMaxRows];
    float step_vals[kM5CtrlMaxRows];
    float step_margins[kM5CtrlMaxRows];
    std::int32_t mtp_drafts[4];
    std::int32_t batch_drafts[kM5CtrlMaxLanes * 4u];
    std::uint32_t lane_slot[kM5CtrlMaxLanes];
    std::uint32_t lane_seq_len[kM5CtrlMaxLanes];
    std::uint32_t lane_committed_mtp_len[kM5CtrlMaxLanes];
    std::uint32_t lane_seq_limit[kM5CtrlMaxLanes];
    std::uint32_t lane_max_remaining[kM5CtrlMaxLanes];
    std::uint32_t lane_total_emitted[kM5CtrlMaxLanes];
    std::uint32_t lane_gdp_ring_idx[kM5CtrlMaxLanes];
    std::uint32_t lane_pending_cnt[kM5CtrlMaxLanes];
    std::int32_t lane_pending_token[kM5CtrlMaxLanes];
    std::int32_t lane_pending_tokens[kM5CtrlMaxLanes * 4u];
    std::int32_t emitted_ring[kM5ArMaxBurstSteps * kM5CtrlMaxLanes];
    std::int32_t mtp_emitted_ring[kM5CtrlMaxLanes * kM5MtpMaxEmittedPerLane];
    M5MtpRoundSummary round_summaries[kM5MtpMaxBurstRounds];
    M5MtpRoundSummary batch_round_summaries[kM5CtrlMaxLanes * kM5MtpMaxBurstRounds];
    Mistral5BatchDescriptor staged_batch_desc;
};

static_assert(alignof(M5McuLoopState) == 64u);

struct alignas(64) M5McuHostOutput {
    std::uint32_t steps_completed;
    std::uint32_t stop_reason;
    std::uint32_t num_lanes;
    std::uint32_t mtp_mode;
    std::uint32_t cur_seq;
    std::uint32_t committed_mtp_len;
    std::uint32_t dyn_k_spec_rounds;
    std::uint32_t pad0;
    double dyn_k_acc_ema;
    std::uint32_t lane_total_emitted[kM5CtrlMaxLanes];
    std::uint32_t lane_seq_len[kM5CtrlMaxLanes];
    std::uint32_t lane_committed_mtp_len[kM5CtrlMaxLanes];
    std::uint32_t lane_gdp_ring_idx[kM5CtrlMaxLanes];
    std::uint32_t lane_pending_cnt[kM5CtrlMaxLanes];
    std::int32_t lane_pending_tokens[kM5CtrlMaxLanes * 4u];
    std::int32_t emitted[kM5ArMaxBurstSteps * kM5CtrlMaxLanes];
    std::int32_t mtp_emitted[kM5CtrlMaxLanes * kM5MtpMaxEmittedPerLane];
    M5MtpRoundSummary round_summaries[kM5MtpMaxBurstRounds];
    M5MtpRoundSummary batch_round_summaries[kM5CtrlMaxLanes * kM5MtpMaxBurstRounds];
};

static_assert(alignof(M5McuHostOutput) == 64u);

struct alignas(16) M5Tp2Top2MergeArgs {
    const float* local_vals;
    const std::int32_t* local_ids;
    M5FgCtrlAux* self_aux;
    M5FgCtrlAux* peer_aux;
    M5McuLoopState* loop_state;
    M5GumbelDynParams* gumbel_params;
    P2pAbort* abort_device;
    std::uint32_t* aux_epoch;
    std::uint64_t dev_timeout_ticks;
    std::uint32_t max_polls;
    std::uint32_t rows;
    std::uint32_t self_rank;
    std::uint32_t merge_mode;
    std::uint32_t sample_depth;
    std::uint32_t tp_size;
    std::uint32_t rows_per_lane;
};

struct alignas(16) M5ArStepAdvanceArgs {
    const float* local_vals;
    const std::int32_t* local_ids;
    Mistral5StepDescriptor* step_desc;
    Mistral5BatchDescriptor* batch_desc;
    M5McuLoopState* loop_state;
    M5GumbelDynParams* gumbel_params;
    M5McuHostOutput* host_out;
    P2pAbort* abort_device;
};

struct alignas(16) M5GumbelSampleDynArgs {
    const float* logits;
    float* part_vals;
    std::int32_t* part_ids;
    float* out_vals;
    std::int32_t* out_ids;
    const M5GumbelDynParams* params;
    std::uint32_t local_vocab;
    std::uint32_t vocab_offset;
    std::uint32_t chunks;
    std::uint32_t pad0;
};

struct alignas(16) M5TopPSampleDynArgs {
    const float* full_logits;
    const float* row_max;
    const std::int32_t* row_status;
    const std::int32_t* first_ids;
    float* out_vals;
    std::int32_t* out_ids;
    const M5GumbelDynParams* params;
    M5McuLoopState* loop_state;
    std::uint32_t vocab_size;
    std::uint32_t pad0;
};

struct alignas(16) M5GdpCommitAllArgs {
    const M5GdpCommitTable* table;
    const M5McuLoopState* loop_state;
};

struct alignas(16) M5CopyBf16RowsArgs {
    const bf16_t* src;
    bf16_t* dst;
    const M5McuLoopState* loop_state;
    std::uint32_t dim;
    std::uint32_t mode;
    std::uint32_t signal_chain;
    std::uint32_t pad0;
};

struct alignas(16) M5MtpSingleDraftDecideArgs {
    const float* local_vals;
    const std::int32_t* local_ids;
    Mistral5StepDescriptor* step_desc;
    M5McuLoopState* loop_state;
    M5GumbelDynParams* gumbel_params;
    M5McuHostOutput* host_out;
    P2pAbort* abort_device;
    std::uint32_t depth;
    std::uint32_t pad0;
};

struct alignas(16) M5MtpSingleVerifyAcceptArgs {
    const float* local_vals;
    const std::int32_t* local_ids;
    Mistral5StepDescriptor* step_desc;
    M5McuLoopState* loop_state;
    M5GumbelDynParams* gumbel_params;
    M5McuHostOutput* host_out;
    P2pAbort* abort_device;
};

struct alignas(16) M5MtpBatchDraftDecideArgs {
    const float* local_vals;
    const std::int32_t* local_ids;
    Mistral5BatchDescriptor* batch_desc;
    M5McuLoopState* loop_state;
    M5GumbelDynParams* gumbel_params;
    M5McuHostOutput* host_out;
    P2pAbort* abort_device;
    std::uint32_t depth;
    std::uint32_t use_top2_margin;
};

struct alignas(16) M5MtpBatchVerifyAcceptArgs {
    const float* local_vals;
    const std::int32_t* local_ids;
    std::uint32_t* keep_counts_dev;
    M5McuLoopState* loop_state;
    M5GumbelDynParams* gumbel_params;
    M5McuHostOutput* host_out;
    P2pAbort* abort_device;
};

struct alignas(16) M5MtpBatchCommitNextDescArgs {
    Mistral5BatchDescriptor* batch_desc;
    const M5McuLoopState* loop_state;
};

#if !defined(SHELF_GPU_MCU_HSACO)

inline Result<Mistral5McuMode> parse_mistral5_mcu_mode(std::string_view text) {
    if (text == "0" || text == "off" || text == "OFF" || text == "false" || text == "FALSE") {
        return Mistral5McuMode::Off;
    }
    if (text == "1" || text == "on" || text == "ON" || text == "true" || text == "TRUE") {
        return Mistral5McuMode::On;
    }
    if (text == "auto" || text == "AUTO") {
        return Mistral5McuMode::Auto;
    }
    return Status::invalid_argument(
        "mistral5: invalid --mistral5-mcu (expected off|on|auto)", __FILE__, __LINE__);
}

inline bool resolve_mistral5_mcu_enabled_from(
    Mistral5McuMode mode,
    std::optional<std::string_view> env_value) noexcept {
    if (mode == Mistral5McuMode::On) return true;
    if (mode == Mistral5McuMode::Off) return false;
    if (env_value.has_value() && !env_value->empty()) {
        const auto v = *env_value;
        if (v == "1" || v == "on" || v == "ON" || v == "true" || v == "TRUE") return true;
        if (v == "0" || v == "off" || v == "OFF" || v == "false" || v == "FALSE") return false;
    }
    return false;
}

inline std::uint32_t compute_ar_burst_limit(
    std::uint32_t requested_max_burst,
    std::uint32_t min_remaining_tokens,
    std::uint32_t min_pos_until_boundary,
    bool allow_burst) noexcept {
    if (!allow_burst || requested_max_burst <= 1u || min_remaining_tokens <= 1u ||
        min_pos_until_boundary <= 1u) {
        return 1u;
    }
    std::uint32_t cap = requested_max_burst;
    if (cap > kM5ArMaxBurstSteps) cap = kM5ArMaxBurstSteps;
    if (min_remaining_tokens < cap) cap = min_remaining_tokens;
    if (min_pos_until_boundary < cap) cap = min_pos_until_boundary;
    return cap == 0u ? 1u : cap;
}

inline std::uint32_t compute_mtp_burst_limit(
    std::uint32_t requested_max_burst,
    std::uint32_t min_remaining_tokens,
    std::uint32_t min_pos_until_boundary,
    std::uint32_t max_tokens_per_round,
    bool allow_burst) noexcept {
    if (!allow_burst || requested_max_burst <= 1u || max_tokens_per_round == 0u ||
        min_remaining_tokens <= max_tokens_per_round ||
        min_pos_until_boundary <= max_tokens_per_round) {
        return 1u;
    }
    std::uint32_t cap = requested_max_burst;
    if (cap > kM5MtpMaxBurstRounds) cap = kM5MtpMaxBurstRounds;
    const std::uint32_t by_rem = min_remaining_tokens / max_tokens_per_round;
    const std::uint32_t by_bnd = min_pos_until_boundary / max_tokens_per_round;
    if (by_rem < cap) cap = by_rem;
    if (by_bnd < cap) cap = by_bnd;
    return cap == 0u ? 1u : cap;
}

inline std::uint64_t compute_device_timeout_ticks(
    std::uint64_t host_timeout_ticks) noexcept {
    if (host_timeout_ticks <= 1u) return 1u;
    const std::uint64_t scaled = (host_timeout_ticks / 4u) * 3u;
    return scaled < host_timeout_ticks ? (scaled > 0u ? scaled : 1u) : (host_timeout_ticks - 1u);
}

#endif

}
