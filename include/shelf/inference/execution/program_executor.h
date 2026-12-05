#pragma once
#include <shelf/core/status.h>
#include <shelf/runtime/batch/device_batch_context.h>
#include <shelf/runtime/program/program.h>
#include <shelf/runtime/staging_layout.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/inference/execution/spec_decode_context.h>
#include <shelf/kernels/correctness/model_dispatch_correctness.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace shelf::execution {
class CpuMoe;
struct Qwen4_35bMegakernelCache;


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
    uint32_t role = 0;
    uint32_t actual_rows = 0;
    uint32_t num_requests = 0;
    uint32_t bucket_m = 0;
    uint32_t dispatch_signature = 0;
    uint32_t tree_committed_end = 0;
    uint32_t gdn_capture_rows = 0;
    const void* row_positions = nullptr;
    const void* rope_positions = nullptr;
    const void* device_requests = nullptr;
    const void* sampling_params = nullptr;
    const void* staged_requests = nullptr;
    const void* output_rows = nullptr;
    const void* tree_anc_offsets = nullptr;
    const void* tree_anc_positions = nullptr;
    const void* tree_committed_end_rows = nullptr;
    const void* tree_row_parent = nullptr;
    const void* gdn_conv_history = nullptr;
    const void* gdn_recurrent_history = nullptr;
    const void* gdn_capture_mask = nullptr;
    const void* qsa_partial = nullptr;
    const void* qsa_counts = nullptr;
    const void* qsa_journal = nullptr;
    const void* ple_store = nullptr;

    bool operator==(const TpSegmentGraphKey& o) const noexcept {
        return role == o.role && actual_rows == o.actual_rows &&
               num_requests == o.num_requests && bucket_m == o.bucket_m &&
               dispatch_signature == o.dispatch_signature &&
               tree_committed_end == o.tree_committed_end &&
               gdn_capture_rows == o.gdn_capture_rows &&
               row_positions == o.row_positions && rope_positions == o.rope_positions &&
               device_requests == o.device_requests &&
               sampling_params == o.sampling_params &&
               staged_requests == o.staged_requests && output_rows == o.output_rows &&
               tree_anc_offsets == o.tree_anc_offsets &&
               tree_anc_positions == o.tree_anc_positions &&
               tree_committed_end_rows == o.tree_committed_end_rows &&
               tree_row_parent == o.tree_row_parent &&
               gdn_conv_history == o.gdn_conv_history &&
               gdn_recurrent_history == o.gdn_recurrent_history &&
               gdn_capture_mask == o.gdn_capture_mask && qsa_partial == o.qsa_partial &&
               qsa_counts == o.qsa_counts && qsa_journal == o.qsa_journal &&
               ple_store == o.ple_store;
    }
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

struct TpSegmentGraphCache {
    std::vector<TpSegmentGraphSlot> slots;
    std::vector<uint32_t> capture_rank;
    TpSegmentGraphKey run_key{};
    uint32_t stable_runs = 0;
    uint32_t capture_progress = 0;
    bool capture_allowed = false;
};

struct HostExecutionContext {
    CpuMoe* cpu_moe = nullptr;
    const int32_t* cpu_expert_slots = nullptr;
    unsigned cpu_projection = 0;
    bool cpu_split = false;
    ::shelf::runtime::DeviceBatchContext* batch_context = nullptr;    ::shelf::kernel::ModelDispatchStateView model_state{};
    const ::shelf::runtime::WeightSlot* weights = nullptr;
    uint32_t weight_count = 0;
    const ::shelf::runtime::StaticParameterSlot* parameters = nullptr;
    uint32_t parameter_count = 0;
    const ::shelf::runtime::StaticParameterSlot* host_parameters = nullptr;
    uint32_t host_parameter_count = 0;
    const uint32_t* row_positions = nullptr;
    const uint32_t* rope_positions = nullptr;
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
    void* moe_persistent_ctrl = nullptr;
    uint64_t moe_persistent_ctrl_bytes = 0;
    float* qsa_scores = nullptr;
    float* qsa_topk_scores = nullptr;
    int32_t* qsa_topk_indices = nullptr;
    uint32_t* error_word = nullptr;
    // Row capacity the split-K choice is tuned for when this run is a speculative verify:
    // a verify's row count follows how many requests are active, and the split count
    // changes the K reduction order. 0 tunes on the actual row count.
    uint32_t splitk_tuning_rows = 0;
    uint32_t attention_tuning_rows = 0;
    uint32_t bucket_m = 0;
    void* staging = nullptr;
    uint64_t staging_bytes = 0;
    void* host_staging = nullptr;
    uint32_t actual_rows = 0;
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
    bool capturing_graph = false;
    bool tp_active = false;
    bool hunyuan_dense = false;
    bool tp_peer_armed = false;
    bool tp_peer_written = false;
    bool sampled_ids_only = false;
    bool block_mask_all_ones = false;
    uint32_t argmax_skip_dispatch = UINT32_MAX;
    const LayerInputOverride* layer_overrides = nullptr;
    uint32_t layer_override_count = 0;
    LayerInputOverride layer_override_storage[8] = {};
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
    Qwen4_35bMegakernelCache** qwen4_35b_cache = nullptr;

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

// Prepare the device state a program run starts from. The plan scratch of a grouped expert
// FFN is accumulated into by the router, so a run has to start from zeros; the scan then
// leaves the counters zero, which is what lets every layer of one run share a single scratch.
// The owner of a program run calls this once, before it chooses an execution path, so a
// multi-rank run cannot take a path that skips it.
Status validate_program_plan_scratch(
    const ::shelf::runtime::Program& program,
    const HostExecutionContext& ctx);

Status prepare_program_run(
    const ::shelf::runtime::Program& program,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status refresh_staging_pool_bucket(
    const ::shelf::runtime::Program& program,
    const HostExecutionContext& ctx,
    hipStream_t stream);

// Launches dispatches [begin, end) and the rank segments of a TP schedule. Neither prepares the
// run: the caller that starts the program does.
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
    ::shelf::runtime::TpBarrierHook* ep_barrier = nullptr,
    int ep_rank = 0,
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
