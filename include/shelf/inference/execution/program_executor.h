#pragma once
#include <shelf/inference/execution/qsa_dispatch.h>
#include <shelf/core/status.h>
#include <shelf/kernels/arch/hyper_connection/hyper_connection.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/runtime/cvec.h>
#include <shelf/runtime/program/program.h>
#include <shelf/runtime/staging_layout.h>
#include <shelf/runtime/presence_penalty.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/kernels/correctness/model_dispatch_correctness.h>
#include <shelf/kernels/state_view_table.h>
#include <hip/hip_runtime.h>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace shelf::scheduling { struct ScheduledRequest; }
namespace shelf::runtime::gpu_mcu { struct McuMultiReqBurstContext; }

namespace shelf::execution {
class CpuMoe;

struct MoeAuxStream {
    void* mcu_runtime = nullptr;
    Status (*shutdown_mcu_runtime)(void*&) noexcept = nullptr;
    hipStream_t stream = nullptr;
    hipEvent_t ev_start = nullptr;
    hipEvent_t ev_done = nullptr;
    int device = -1;
};
struct HostExecutionContext;

using CustomDecodeCacheDestroyFn = Status(*)(void*) noexcept;

using CustomLayerDispatchFn = Result<OptimizedLaunchResult>(*)(
    const ::shelf::runtime::Program&,
    size_t,
    size_t,
    HostExecutionContext&,
    hipStream_t);

using McuGdnMoeChainDispatchFn = Result<OptimizedLaunchResult>(*)(
    const ::shelf::runtime::Program&,
    size_t,
    size_t,
    HostExecutionContext&,
    hipStream_t,
    bool);

using CustomProgramDispatchFn = Result<bool>(*)(
    const ::shelf::runtime::Program&,
    HostExecutionContext&,
    hipStream_t);

using CustomTpProgramDispatchFn = Result<bool>(*)(
    const ::shelf::runtime::Program&,
    HostExecutionContext&,
    hipStream_t,
    size_t*,
    ::shelf::runtime::TpBarrierHook*);

using CustomProgramEligibleFn = bool(*)(const HostExecutionContext&);

using CustomProgramFingerprintFn = uint64_t(*)(
    const ::shelf::runtime::Program&,
    const HostExecutionContext&) noexcept;

using CustomProgramGraphCompatibleFn = bool(*)(
    const ::shelf::runtime::Program&,
    const HostExecutionContext&,
    uint64_t);

using CustomVerifyBatchRowBudgetFn = uint32_t(*)(uint32_t kv_dtype) noexcept;

constexpr uint64_t kDecodeAttnPartialBytes = 32u * 1024u * 1024u;

inline constexpr uint32_t kHostExternalValueCapacity = 16u;

struct HostResolvedValue {
    void* ptr = nullptr;
    uint32_t row_stride = 0;
    uint32_t feature_count = 0;
    ::shelf::runtime::ValueDType dtype = ::shelf::runtime::ValueDType::BF16;
    ::shelf::runtime::ValueRowDomain row_domain = ::shelf::runtime::ValueRowDomain::TOKEN_ROWS;
};

struct ValueTraceSink {
    std::function<void(uint32_t value_id, const void* device_ptr, uint32_t row_stride,
                       uint32_t feature_count, ::shelf::runtime::ValueDType dtype,
                       uint32_t rows, hipStream_t stream)> on_value = nullptr;
};

struct LayerInputOverride {
    ::shelf::runtime::ValueId value_id{};
    const std::uint16_t* host_bf16 = nullptr;
    std::uint32_t rows = 0;
    std::uint32_t hidden = 0;
};

struct PrefixBoundaryCaptureTarget {
    uint32_t source_slot = 0;
    uint32_t destination_slot = 0;
};

struct TpSegmentGraphKey {
    ::shelf::execution::QsaTwoStageGraphKey qsa_stage_key{};
    ::shelf::state::PagedKVPoolRotG4View rotg4_view{};
    ::shelf::state::QsaKeyStatePoolDeviceView qsa_view{};
    uint32_t role = 0;
    uint32_t actual_rows = 0;
    uint32_t num_requests = 0;
    uint32_t num_verify_requests = 0;
    uint32_t bucket_m = 0;
    uint32_t dispatch_signature = 0;
    int tp_rank = 0;
    const void* row_sequence_slots = nullptr;
    const void* decode_attn_partials = nullptr;
    uint32_t decode_attn_partial_bytes = 0;
    uint32_t rope_table_stride = 0;
    uint32_t qsa_dense_row_stride = 0;
    const void* exl3_accum = nullptr;
    const void* exl3_dense = nullptr;
    const void* exl3_xrot = nullptr;
    uint64_t exl3_accum_bytes = 0;
    uint64_t exl3_dense_bytes = 0;
    uint32_t exl3_xrot_bytes = 0;
    uint64_t request_shape_sig = 0;
    uint32_t outputs = 0;
    uint32_t sampled_outputs = 0;
    uint32_t stochastic_outputs = 0;
    uint32_t stochastic_top_k = 0;
    uint32_t sampling_implementation = 0;
    uint32_t sampling_partitions = 0;
    bool has_token_bitmask = false;
    bool has_presence_penalty = false;
    uint32_t graph_flags = 0;
    uint64_t tp_buffer_generation = 0;
    uint32_t tree_committed_end = 0;
    const void* row_positions = nullptr;
    const void* rope_positions = nullptr;
    const void* device_requests = nullptr;
    const void* sampling_params = nullptr;
    const void* staged_requests = nullptr;
    const void* output_rows = nullptr;
    const void* presence_rows_ptr = nullptr;
    const void* tree_anc_offsets = nullptr;
    const void* tree_anc_positions = nullptr;
    const void* tree_committed_end_rows = nullptr;
    const void* tree_row_parent = nullptr;
    GdnSpecHistoryDeviceView gdn_history{};
    GdnCompactLogDeviceView gdn_compact{};
    QsaSpecHistoryDeviceView qsa_history{};
    QsaSpecReplayDeviceView qsa_replay{};
    PleConvSpecHistoryDeviceView ple_history{};
    std::array<const void*, kHostExternalValueCapacity> inputs{};
    std::array<const void*, kHostExternalValueCapacity> output_ptrs{};
    const void* workspace = nullptr;

    bool operator==(const TpSegmentGraphKey&) const noexcept = default;
};

enum class TpGraphPolicy : uint8_t {
    Disabled = 0,
    ReplayOnly = 1,
    CaptureAndReplay = 2,
};

struct TpSegmentGraphSlot {
    hipGraphExec_t exec = nullptr;
    TpSegmentGraphKey key{};
    bool valid = false;
    bool failed = false;
};

struct TpWholeProgramGraphSlot {
    hipGraphExec_t exec = nullptr;
    TpSegmentGraphKey key{};
    uint32_t tp_barriers = 0;
    bool has_argmax = false;
    bool valid = false;
};

struct TpSegmentGraphCache {
    static constexpr std::size_t kWholeProgramSlots = 16u;
    std::vector<TpSegmentGraphSlot> slots;
    std::vector<uint32_t> capture_rank;
    std::array<TpWholeProgramGraphSlot, kWholeProgramSlots> whole_slots{};
    uint32_t whole_cursor = 0;
    bool whole_failed = false;
    TpSegmentGraphKey run_key{};
    uint32_t stable_runs = 0;
    uint32_t capture_progress = 0;
    bool capture_allowed = false;
};

struct McuPleGatherDesc {
    const void* ngram_heads = nullptr;
    uint32_t head_count = 0u;
    uint32_t row_width = 0u;
    uint32_t ngram_size = 4u;
    uint32_t heads_per_ngram = 0u;
    int32_t eos_token_id = -1;
    uint32_t prefix_tail_len = 0u;
    int32_t prefix_tail[8]{};
    int64_t layer_multipliers[8]{};
    int64_t head_vocab_sizes[64]{};
};

struct McuMtpSamplingOverride {
    bool active = false;
    bool allow_env_dry = false;
    float temperature = 0.0f;
    float top_p = 1.0f;
    float min_p = 0.0f;
    uint32_t top_k = 0u;
    uint64_t seed = 0u;
    uint64_t sample_index = 0u;
};

struct McuMtpVerifyTail {
    void* runtime = nullptr;
    const int32_t* host_verify_tokens = nullptr;
    uint32_t drafts = 0u;
    uint32_t remaining_tokens = 0u;
    int32_t stop_after_token = -1;
    uint32_t stop_token_count = 0u;
    int32_t stop_tokens[8]{};
    uint32_t slot = 0u;
    uint32_t gdn_key_heads = 16u;
    void* hidden_cache_dst = nullptr;
    uint32_t hidden_cache_row_bytes = 0u;
    ::shelf::runtime::RequestHandle request_handle{};

    bool autonomous_loop = false;
    bool dyn_k_enabled = false;
    const ::shelf::runtime::WeightSlot* draft_weights_host = nullptr;
    uint32_t draft_weight_count = 0u;
    const ::shelf::runtime::StaticParameterSlot* draft_params_host = nullptr;
    uint32_t draft_param_count = 0u;
    const double* draft_rope_inv_freq = nullptr;
    uint32_t draft_rope_has_inv_freq = 0u;
    float draft_rope_theta = 10000000.0f;
    float draft_rope_attention_factor = 1.0f;
    float draft_eps = 1e-6f;
    uint8_t* draft_fp8_k_pool = nullptr;
    uint8_t* draft_fp8_v_pool = nullptr;
    float* draft_fp8_k_scale_pool = nullptr;
    float* draft_fp8_v_scale_pool = nullptr;
    const uint32_t* draft_block_table_dev = nullptr;
    uint32_t draft_block_table_stride = 0u;
    uint32_t draft_num_pages = 0u;
    uint32_t draft_page_tokens = 0u;
    uint32_t draft_sink_tokens = 0u;
    uint32_t draft_window_tokens = 0u;
    uint32_t draft_kv_valid_from = 0u;
    uint32_t draft_sink_valid = 1u;
    uint32_t draft0_rows = 0u;
    int32_t draft0_tokens[16]{};
    uint32_t draft0_positions[16]{};
    int32_t initial_pending_token = -1;
    uint32_t cur_target_pos = 0u;
    uint32_t max_target_pos = 0u;
    uint32_t max_draft_pos = 0u;
    uint32_t max_loop_rounds = 1u;
    uint32_t max_verify_rows = 0u;
    bool has_ple_gather = false;
    McuPleGatherDesc ple_gather{};
    int32_t* host_emitted_ring = nullptr;
    uint32_t host_emitted_capacity = 0u;
    const int32_t* ngram_history_tokens = nullptr;
    uint32_t ngram_history_len = 0u;
    const int32_t* ngram_history_suffix_tokens = nullptr;
    uint32_t ngram_history_suffix_len = 0u;
    bool ngram_requested = false;

    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    uint32_t penalty_last_n = 0u;
    const int32_t* presence_tokens = nullptr;
    uint32_t presence_token_count = 0u;
    const void* in_wgp_dry_config = nullptr;
    const void* in_wgp_dfa_desc = nullptr;
    uint32_t dfa_start_state = 0u;
    uint32_t dfa_upload_version = 0u;
    bool unsupported_constraints = false;
    bool fallback_to_host = false;
    uint32_t fallback_reason = 0u;
    uint32_t dfa_final_state = 0u;
    uint32_t sampling_steps = 0u;

    bool executed = false;
    uint32_t accepted_drafts = 0u;
    uint32_t committed = 0u;
    uint32_t emitted_count = 0u;
    bool finished = false;
    int32_t pending_token = -1;
    int32_t emitted[16]{};
    int32_t sampled[16]{};
    uint32_t loop_rounds = 0u;
    uint32_t loop_full_accepts = 0u;
    uint32_t loop_partial_accepts = 0u;
    uint32_t loop_accepted_drafts = 0u;
    uint32_t loop_total_emitted = 0u;
    uint32_t loop_verify_rows = 0u;
    uint32_t loop_ngram_replace_hits = 0u;
    uint32_t loop_ngram_extend_hits = 0u;
    uint32_t loop_ngram_full_skip_hits = 0u;
    uint32_t final_target_pos = 0u;
    uint32_t final_last_pos = 0u;
    uint32_t final_last_len = 0u;
    int32_t final_last_tokens[16]{};
};

struct HostExecutionContext {
    MoeAuxStream* moe_aux = nullptr;
    CpuMoe* cpu_moe = nullptr;
    const int32_t* cpu_expert_slots = nullptr;
    unsigned cpu_projection = 0;
    bool cpu_split = false;
    ::shelf::runtime::DeviceBatchContext* batch_context = nullptr;
    ::shelf::kernel::ModelDispatchStateView model_state{};
    ::shelf::kernel::StateViewTable state_views{};
    const ::shelf::runtime::WeightSlot* weights = nullptr;
    uint32_t weight_count = 0;
    const ::shelf::runtime::StaticParameterSlot* parameters = nullptr;
    uint32_t parameter_count = 0;
    const ::shelf::runtime::StaticParameterSlot* host_parameters = nullptr;
    uint32_t host_parameter_count = 0;
    const uint32_t* row_positions = nullptr;
    const uint32_t* rope_positions = nullptr;
    const uint32_t* mm_embed_rows = nullptr;
    const ::shelf::bf16_t* mm_embeds = nullptr;
    uint32_t mm_embed_count = 0u;
    uint32_t mm_embed_hidden = 0u;
    const uint32_t* mrope_pos_3d = nullptr;
    uint32_t mrope_section[3] = {11u, 11u, 10u};
    const double* rope_inv_freq = nullptr;
    uint32_t rope_table_stride = 0;
    uint32_t rope_table_count = 0;
    const uint32_t* row_sequence_slots = nullptr;
    ::shelf::execution::SpecDecodeContext spec{};
    const void* const* external_inputs = nullptr;
    uint32_t external_input_count = 0;
    void* const* external_outputs = nullptr;
    uint32_t external_output_count = 0;
    const void* external_input_storage[kHostExternalValueCapacity] = {};
    void* external_output_storage[kHostExternalValueCapacity] = {};
    uint8_t* workspace = nullptr;
    uint64_t workspace_bytes = 0;
    float* scratch = nullptr;
    uint32_t scratch_floats = 0;
    uint8_t* decode_attn_partials = nullptr;
    uint32_t decode_attn_partial_bytes = 0;
    void* exl3_xrot = nullptr;
    uint32_t exl3_xrot_bytes = 0;
    void* exl3_dense = nullptr;
    uint64_t exl3_dense_bytes = 0;
    void* exl3_accum = nullptr;
    uint64_t exl3_accum_bytes = 0;
    void* exl3_rowsum = nullptr;
    uint64_t exl3_rowsum_bytes = 0;
    const void* head_screen_codes = nullptr;
    const uint16_t* head_screen_scales = nullptr;
    const void* head_screen_source = nullptr;
    ::shelf::kernel::HeadScreenMode head_screen_mode = ::shelf::kernel::HeadScreenMode::Off;
    uint32_t head_screen_hot = 0;
    bool mtp_draft = false;
    void* moe_persistent_ctrl = nullptr;
    uint64_t moe_persistent_ctrl_bytes = 0;
    float* qsa_scores = nullptr;
    uint64_t qsa_scores_bytes = 0;
    float* qsa_topk_scores = nullptr;
    int32_t* qsa_topk_indices = nullptr;
    uint64_t qsa_topk_workspace_bytes = 0;
    int32_t* qsa_dense_blocks = nullptr;
    uint32_t* qsa_dense_counts = nullptr;
    const void* qsa_dense_mask_ptr = nullptr;
    uint32_t qsa_dense_row_stride = 0;
    uint32_t qsa_dense_rows = 0;
    uint32_t* error_word = nullptr;
    ::shelf::kernel::HyperReadWorkState* hc_work = nullptr;
    hipStream_t hc_stream = nullptr;
    uint32_t splitk_tuning_rows = 0;
    uint32_t attention_tuning_rows = 0;
    uint32_t bucket_m = 0;
    void* staging = nullptr;
    uint64_t staging_bytes = 0;
    void* host_staging = nullptr;
    uint32_t actual_rows = 0;
    uint32_t sp_row_offset = 0;
    uint32_t actual_outputs = 0;
    uint32_t actual_sampled_outputs = 0;
    uint32_t actual_stochastic_outputs = 0;
    uint32_t num_requests = 0;
    uint32_t num_decode_requests = 0;
    uint32_t num_verify_requests = 0;
    uint32_t num_prefill_requests = 0;
    const ::shelf::runtime::DeviceSamplingParams* output_sampling_params = nullptr;
    const ::shelf::runtime::DeviceRequestDescriptor* device_requests = nullptr;
    uint32_t* device_output_rows = nullptr;
    const int32_t* batch_token_ids = nullptr;
    const ::shelf::runtime::PresenceRow* presence_rows = nullptr;
    bool has_presence_penalty = false;
    bool stochastic_topk_eligible = false;
    uint32_t stochastic_top_k = 0;
    int32_t* stochastic_topk_ids = nullptr;
    float* stochastic_topk_logits = nullptr;
    void* stochastic_topk_scratch = nullptr;
    uint32_t stochastic_topk_partitions = 0;
    uint32_t stochastic_topk_scratch_bytes = 0;
    uint32_t* stochastic_topk_active_counts = nullptr;
    ::shelf::runtime::DispatchStagingPool* staging_pool = nullptr;
    TpSegmentGraphCache* tp_segment_graphs = nullptr;
    TpGraphPolicy tp_graph_policy = TpGraphPolicy::CaptureAndReplay;
    bool tp_graph_replay_only = false;
    const ::shelf::runtime::ProgramStagingMeta* program_meta = nullptr;
    ValueTraceSink* value_trace = nullptr;
    ::shelf::runtime::ExecutionRole role = ::shelf::runtime::ExecutionRole::Decode;
    const ::shelf::scheduling::ScheduledRequest* scheduled_requests = nullptr;
    const ::shelf::runtime::DeviceRequestDescriptor* staged_requests = nullptr;
    uint32_t staged_request_count = 0;
    uint32_t staged_verify_request_count = 0;
    uint32_t tp_peer_value = 0;
    void* tp_peer_out = nullptr;
    uint32_t tp_rank = 0;
    uint32_t tp_size = 1;
    void* tp_fg_my_inbox = nullptr;
    void* tp_fg_peer_inbox = nullptr;
    uint32_t* tp_fg_my_flags = nullptr;
    uint32_t* tp_fg_peer_flags = nullptr;
    void* tp_fg4_inbox[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* tp_fg4_flags[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t* tp_fg4_seq = nullptr;
    uint32_t* tp_fg4_aborted = nullptr;
    void* tp_fg_mcu_my_aux = nullptr;
    void* tp_fg_mcu_peer_aux = nullptr;
    bool capturing_graph = false;
    bool tp_active = false;
    CustomLayerDispatchFn custom_layer_dispatch = nullptr;
    CustomLayerDispatchFn mcu_moe_subblock_dispatch = nullptr;
    CustomLayerDispatchFn mcu_moe_dynamic_dispatch = nullptr;
    McuGdnMoeChainDispatchFn mcu_gdn_moe_chain_dispatch = nullptr;
    bool use_batched_exl3 = false;
    bool tp_peer_armed = false;
    bool tp_peer_written = false;
    bool moe_down_packed_active = false;
    uint32_t moe_down_packed_slot = UINT32_MAX;
    const void* moe_down_packed_bf16 = nullptr;
    const float* moe_down_packed_weight = nullptr;
    const uint32_t* moe_down_packed_tok_count = nullptr;
    uint32_t moe_down_packed_tokens = 0u;
    uint32_t moe_down_packed_top_k = 0u;
    uint32_t moe_down_packed_stride = 0u;
    bool sampled_ids_only = false;
    bool block_mask_all_ones = false;
    uint32_t argmax_skip_dispatch = UINT32_MAX;
    const LayerInputOverride* layer_overrides = nullptr;
    uint32_t layer_override_count = 0;
    LayerInputOverride layer_override_storage[8] = {};
    McuMtpVerifyTail* mcu_mtp_tail = nullptr;
    ::shelf::runtime::gpu_mcu::McuMultiReqBurstContext* mcu_batch_burst = nullptr;
    std::uint8_t layer_override_injected[8] = {};
    uint32_t* loop_think_state = nullptr;
    uint32_t* loop_think_mask = nullptr;
    uint32_t loop_think_state_capacity = 0;
    uint32_t loop_think_mask_capacity = 0;
    const ::shelf::runtime::WeightSlot* device_weights = nullptr;
    const ::shelf::runtime::DeviceRequestDescriptor* prefix_capture_phase1_device_requests = nullptr;
    const ::shelf::runtime::DeviceRequestDescriptor* prefix_capture_phase1_staged_requests = nullptr;
    ::shelf::runtime::DeviceBatchContext* prefix_capture_phase1_batch_context = nullptr;
    const ::shelf::runtime::DeviceRequestDescriptor* prefix_capture_phase2_device_requests = nullptr;
    const ::shelf::runtime::DeviceRequestDescriptor* prefix_capture_phase2_staged_requests = nullptr;
    ::shelf::runtime::DeviceBatchContext* prefix_capture_phase2_batch_context = nullptr;
    const PrefixBoundaryCaptureTarget* prefix_capture_targets = nullptr;
    uint32_t prefix_capture_count = 0;
    uint32_t prefix_capture_phase2_verify_count = 0;
    ::shelf::state::GdnStatePoolDeviceView prefix_capture_gdn{};
    ::shelf::state::QsaKeyStatePoolDeviceView prefix_capture_qsa{};
    ::shelf::kernel::PleConvStateView prefix_capture_ple_conv{};
    void** custom_decode_cache = nullptr;
    ::shelf::cvec::CvecDeviceView cvec{};

    const ::shelf::runtime::WeightSlot* device_weight_table() const {
        return device_weights != nullptr ? device_weights : weights;
    }
};

Status execute_program(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream);

bool tp_graph_dispatch_signature(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    uint32_t& out);

TpSegmentGraphKey tp_segment_graph_key(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx);

Status validate_program_plan_scratch(
    const ::shelf::runtime::Program& program,
    const HostExecutionContext& ctx);

void set_workspace_poison_7f_for_testing(bool enabled) noexcept;
bool workspace_poison_7f_enabled() noexcept;

Status prepare_program_run(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream,
    bool poison_workspace = workspace_poison_7f_enabled());

Status refresh_staging_pool_bucket(
    const ::shelf::runtime::Program& program,
    const HostExecutionContext& ctx,
    hipStream_t stream);

Status execute_program_range(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream,
    size_t begin,
    size_t end);

Status execute_program_tp_ranges(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const ::shelf::runtime::TpExecutionSchedule& schedule,
    ::shelf::runtime::TpBarrierHook* barrier,
    int rank,
    size_t begin_dispatch = 0);

Result<HostResolvedValue> resolve_host_value(
    const ::shelf::runtime::Program& program,
    ::shelf::runtime::ValueId id,
    const HostExecutionContext& ctx);

Status upload_host_weight_table(
    const ::shelf::runtime::WeightTableView& weights,
    ::shelf::runtime::WeightSlot** out,
    hipStream_t stream);

Status upload_host_parameter_table(
    const ::shelf::runtime::StaticParameterTableView& params,
    ::shelf::runtime::StaticParameterSlot** out,
    hipStream_t stream);

}
