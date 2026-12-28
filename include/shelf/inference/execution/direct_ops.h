#pragma once

#include <shelf/core/memory/types.h>
#include <shelf/core/status.h>
#include <shelf/inference/execution/boundary_deferred.h>
#include <shelf/inference/execution/final_producer.h>
#include <shelf/inference/execution/fp8_ptpc_dispatch.h>
#include <shelf/inference/execution/gdn_conv_dispatch.h>
#include <shelf/inference/execution/gdn_recurrence_dispatch.h>
#include <shelf/inference/execution/hyper_connection_dispatch.h>
#include <shelf/inference/execution/kv_append_dispatch.h>
#include <shelf/inference/execution/moe_dispatch.h>
#include <shelf/inference/execution/optimized_dispatch.h>
#include <shelf/inference/execution/paged_attention_dispatch.h>
#include <shelf/inference/execution/ple_dispatch.h>
#include <shelf/inference/execution/execution_context.h>
#include <shelf/inference/execution/qsa_dispatch.h>
#include <shelf/inference/execution/sampling_dispatch.h>
#include <shelf/runtime/tp/tp_execution.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/rmsnorm.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>
#include <shelf/runtime/execution/weight_table.h>
#include <hip/hip_runtime.h>
#include <cstddef>
#include <cstdint>

namespace shelf::kernel {
struct Exl3SwigluProducer;
struct Exl3GdnProducer;
struct Exl3AttnProducer;
struct PlamoExl3ProjectionGroup;
}

namespace shelf::execution {

class DirectWorkspace {
public:
    DirectWorkspace() = default;
    DirectWorkspace(uint8_t* base, uint64_t capacity_bytes) noexcept
        : base_(base), capacity_(capacity_bytes), offset_(0u) {}

    static constexpr uint64_t align_up(uint64_t value, uint64_t alignment = 256u) noexcept {
        return (value + (alignment - 1u)) & ~(alignment - 1u);
    }

    Result<uint8_t*> alloc_bytes(uint64_t bytes, uint64_t alignment = 256u) noexcept {
        if (bytes == 0u) return base_ + offset_;
        if (base_ == nullptr) {
            return Status::invalid_state("direct workspace base is null", __FILE__, __LINE__);
        }
        const uint64_t aligned = align_up(offset_, alignment);
        if (aligned > capacity_ || bytes > capacity_ - aligned) {
            return Status::insufficient_memory("direct workspace exhausted", __FILE__, __LINE__);
        }
        offset_ = aligned + bytes;
        return base_ + aligned;
    }

    template <typename T>
    Result<T*> alloc(uint64_t count, uint64_t alignment = 256u) noexcept {
        if (count > UINT64_MAX / sizeof(T)) {
            return Status::invalid_argument("direct workspace allocation overflow", __FILE__, __LINE__);
        }
        auto res = alloc_bytes(count * sizeof(T), alignment);
        if (!res.ok()) return res.status();
        return reinterpret_cast<T*>(res.value());
    }

    uint64_t used() const noexcept { return offset_; }
    uint64_t capacity() const noexcept { return capacity_; }
    uint64_t remaining() const noexcept { return capacity_ > offset_ ? capacity_ - offset_ : 0u; }
    void reset(uint64_t saved_offset = 0u) noexcept {
        if (saved_offset <= capacity_) offset_ = saved_offset;
    }

    class Scope {
    public:
        explicit Scope(DirectWorkspace& ws) noexcept : ws_(ws), saved_(ws.used()) {}
        ~Scope() noexcept { ws_.reset(saved_); }
        Scope(const Scope&) = delete;
        Scope& operator=(const Scope&) = delete;

    private:
        DirectWorkspace& ws_;
        uint64_t saved_;
    };

private:
    uint8_t* base_ = nullptr;
    uint64_t capacity_ = 0u;
    uint64_t offset_ = 0u;
};

struct DirectLinearOptions {
    const ::shelf::kernel::Exl3SwigluProducer* exl3_swiglu = nullptr;
    const ::shelf::kernel::Exl3GdnProducer* exl3_gdn = nullptr;
    const ::shelf::kernel::Exl3AttnProducer* exl3_attn = nullptr;
    BoundaryDeferred* boundary_deferred = nullptr;
    const FinalProducer* final_producer = nullptr;
    uint8_t* act_quant_workspace = nullptr;
    uint32_t act_quant_max_rows = 0u;
    bool act_quant_prequantized = false;
    uint32_t output_slot = UINT32_MAX;
    bool skip_row_perm = false;
    const int32_t* swiglu_gate_perm = nullptr;
    const int32_t* swiglu_up_perm = nullptr;
    const int32_t* gdn_z_perm = nullptr;
    const SrdRmsNormProducer* srd_rms_norm = nullptr;
    const SrdPrequantOverride* srd_prequant = nullptr;
    const SrdM1ResidualEpilogue* srd_m1_res_epi = nullptr;
};

Status direct_embedding(
    const ::shelf::runtime::WeightSlot& embed_weight,
    const int32_t* token_ids,
    ::shelf::bf16_t* output,
    uint32_t rows,
    uint32_t output_row_stride,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_rmsnorm(
    const void* input,
    ::shelf::kernel::RmsNormDataType input_dtype,
    const void* weight,
    ::shelf::kernel::RmsNormDataType weight_dtype,
    ::shelf::kernel::RmsNormWeightLayout weight_layout,
    ::shelf::kernel::RmsNormWeightMode weight_mode,
    void* output,
    ::shelf::kernel::RmsNormDataType output_dtype,
    uint32_t rows,
    uint32_t features,
    uint32_t group_size,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    float eps,
    hipStream_t stream);

Status direct_rmsnorm_offset_bf16(
    const ::shelf::bf16_t* input,
    const ::shelf::bf16_t* weight,
    ::shelf::bf16_t* output,
    uint32_t rows,
    uint32_t features,
    uint32_t group_size,
    uint32_t input_row_stride,
    uint32_t output_row_stride,
    bool weight_per_feature,
    float eps,
    float weight_offset,
    hipStream_t stream,
    bool small_group = false);

Status direct_residual_add_bf16(
    const ::shelf::bf16_t* a,
    uint32_t a_row_stride,
    const ::shelf::bf16_t* b,
    uint32_t b_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_mul_bf16(
    const ::shelf::bf16_t* a,
    uint32_t a_row_stride,
    const ::shelf::bf16_t* b,
    uint32_t b_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_mul_f32_to_bf16(
    const float* a,
    uint32_t a_row_stride,
    const float* b,
    uint32_t b_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_silu_bf16(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    float scale,
    hipStream_t stream);

Status direct_silu_bf16_to_f32(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    float* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_silu_f32_to_bf16(
    const float* input,
    uint32_t input_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_sigmoid_bf16(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_sigmoid_f32(
    const float* input,
    uint32_t input_row_stride,
    float* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_sigmoid_bf16_to_f32(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    float* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream);

Status direct_swiglu_bf16(
    const ::shelf::bf16_t* gate,
    uint32_t gate_row_stride,
    const ::shelf::bf16_t* up,
    uint32_t up_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    hipStream_t stream,
    bool bf16_intermediate = false);

Status direct_scale_f32(
    const float* input,
    uint32_t input_row_stride,
    float* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    float scale,
    float softcap,
    hipStream_t stream);

Status direct_scale_bf16(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    float scale,
    hipStream_t stream);

Status direct_scale_bf16_to_f32(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    float* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    float scale,
    hipStream_t stream);

Status direct_split_bf16(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    ::shelf::bf16_t* out0,
    uint32_t out0_row_stride,
    ::shelf::bf16_t* out1,
    uint32_t out1_row_stride,
    uint32_t rows,
    uint32_t features,
    ::shelf::kernel::ElementwiseSplitLayout layout,
    uint32_t head_dim,
    hipStream_t stream);

Status direct_split_uneven_bf16(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    ::shelf::bf16_t* out0,
    uint32_t out0_row_stride,
    ::shelf::bf16_t* out1,
    uint32_t out1_row_stride,
    uint32_t rows,
    uint32_t features_a,
    uint32_t features_b,
    hipStream_t stream);

Status direct_concat_bf16(
    const ::shelf::bf16_t* a,
    uint32_t a_row_stride,
    const ::shelf::bf16_t* b,
    uint32_t b_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features_a,
    uint32_t features_b,
    hipStream_t stream);

Status direct_l2_normalize_bf16_f32(
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    float* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    uint32_t group_size,
    float eps,
    hipStream_t stream);

Status direct_rope(
    const void* input,
    ::shelf::runtime::ValueDType input_dtype,
    uint32_t input_row_stride,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    uint32_t features,
    uint32_t head_dim,
    uint32_t rotary_dim,
    float theta,
    float attention_factor,
    uint32_t rope_table_index,
    bool bf16_rounded,
    const HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_weightless_qk_norm_rope_d128(
    const ::shelf::bf16_t* q_in,
    uint32_t q_in_stride,
    ::shelf::bf16_t* q_out,
    uint32_t q_out_stride,
    uint32_t q_heads,
    const ::shelf::bf16_t* k_in,
    uint32_t k_in_stride,
    ::shelf::bf16_t* k_out,
    uint32_t k_out_stride,
    uint32_t kv_heads,
    uint32_t rows,
    float eps,
    bool apply_rope,
    float theta,
    float attention_factor,
    uint32_t rope_table_index,
    const HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_output_gather(
    const void* input,
    uint32_t input_row_stride,
    void* output,
    uint32_t output_row_stride,
    uint32_t features,
    ::shelf::runtime::ValueDType dtype,
    const HostExecutionContext& ctx,
    hipStream_t stream);

uint64_t direct_activation_quant_workspace_bytes(
    const ::shelf::runtime::WeightSlot& weight,
    uint32_t max_rows) noexcept;

Status direct_quantize_activation_for_weight(
    const ::shelf::runtime::WeightSlot& weight,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    uint8_t* quant_workspace,
    uint32_t max_rows,
    uint32_t rows,
    hipStream_t stream);

Status direct_linear(
    const ::shelf::runtime::WeightSlot& weight,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const DirectLinearOptions& options = {});

bool direct_exl3_rb32_eligible(
    const ::shelf::runtime::WeightSlot& weight,
    uint32_t rows,
    uint32_t output_row_stride,
    const HostExecutionContext& ctx) noexcept;

Status direct_exl3_norm_rotate_multi(
    const ::shelf::bf16_t* a,
    uint32_t a_stride,
    const ::shelf::bf16_t* b,
    uint32_t b_stride,
    ::shelf::bf16_t* residual,
    uint32_t residual_stride,
    const ::shelf::bf16_t* weight,
    float eps,
    const ::shelf::runtime::WeightSlot* const* proj_weights,
    int8_t* const* codes_planes,
    float* const* scales_planes,
    uint32_t plane_count,
    uint32_t rows,
    uint32_t k,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_exl3_post_norm_res_pre_norm_rotate_multi(
    const ::shelf::bf16_t* a,
    uint32_t a_stride,
    const ::shelf::bf16_t* b_raw,
    uint32_t b_stride,
    ::shelf::bf16_t* residual,
    uint32_t residual_stride,
    const ::shelf::bf16_t* post_weight,
    float post_eps,
    const ::shelf::bf16_t* pre_weight,
    float pre_eps,
    const ::shelf::runtime::WeightSlot* const* proj_weights,
    int8_t* const* codes_planes,
    float* const* scales_planes,
    uint32_t plane_count,
    uint32_t rows,
    uint32_t k,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    HostExecutionContext& ctx,
    hipStream_t stream);

Status direct_exl3_rb32_gemm_prequantized(
    const ::shelf::runtime::WeightSlot& weight,
    const int8_t* codes,
    const float* scales,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    HostExecutionContext& ctx,
    hipStream_t stream);

hipError_t launch_boundary_residual_norm_direct(
    const ::shelf::bf16_t* a,
    const ::shelf::bf16_t* b,
    ::shelf::bf16_t* residual,
    const ::shelf::bf16_t* weight,
    ::shelf::bf16_t* output,
    uint32_t rows,
    uint32_t a_stride,
    uint32_t b_stride,
    uint32_t residual_stride,
    uint32_t output_stride,
    float eps,
    hipStream_t stream);

hipError_t launch_gdn_norm_gate_direct(
    const float* input,
    const ::shelf::bf16_t* weight,
    const ::shelf::bf16_t* gate,
    ::shelf::bf16_t* output,
    uint32_t rows,
    uint32_t features,
    uint32_t group_size,
    uint32_t input_stride,
    uint32_t gate_stride,
    uint32_t output_stride,
    float eps,
    bool sigmoid_gate,
    hipStream_t stream);

hipError_t launch_gdn_qk_norm_direct(
    const ::shelf::bf16_t* q,
    const ::shelf::bf16_t* k,
    float* qout,
    float* kout,
    uint32_t rows,
    uint32_t features,
    uint32_t q_stride,
    uint32_t k_stride,
    uint32_t qo_stride,
    uint32_t ko_stride,
    float eps,
    float scale,
    hipStream_t stream);

hipError_t launch_attn_q_preprocess_direct(
    const ::shelf::bf16_t* input,
    const ::shelf::bf16_t* weight,
    ::shelf::bf16_t* gate,
    ::shelf::bf16_t* output,
    const uint32_t* positions,
    const double* inv_freq,
    uint32_t rows,
    uint32_t input_stride,
    uint32_t gate_stride,
    uint32_t output_stride,
    uint32_t q_heads,
    float eps,
    float attention_factor,
    hipStream_t stream);

hipError_t launch_attn_kv_preprocess_direct(
    const ::shelf::bf16_t* input,
    const ::shelf::bf16_t* weight,
    const double* inv_freq,
    const uint32_t* positions,
    const ::shelf::kernel::KvAppendCommonArgs& args,
    ::shelf::bf16_t* k_pool,
    ::shelf::bf16_t* v_pool,
    uint32_t rows,
    uint32_t input_stride,
    float eps,
    float attention_factor,
    hipStream_t stream);

template <typename RunOpFn, typename CaptureFn>
Status direct_prefix_capture_two_phase(
    HostExecutionContext& ctx,
    RunOpFn&& run_op,
    CaptureFn&& capture_state) {
    if (ctx.prefix_capture_count == 0u) {
        return run_op(ctx);
    }
    struct Guard {
        HostExecutionContext& c;
        const ::shelf::runtime::DeviceRequestDescriptor* dev_req;
        const ::shelf::runtime::DeviceRequestDescriptor* stg_req;
        ::shelf::runtime::DeviceBatchContext* bctx;
        uint32_t num_req;
        uint32_t stg_count;
        uint32_t stg_verify;
        ~Guard() {
            c.device_requests = dev_req;
            c.staged_requests = stg_req;
            c.batch_context = bctx;
            c.num_requests = num_req;
            c.staged_request_count = stg_count;
            c.staged_verify_request_count = stg_verify;
        }
    } guard{ctx, ctx.device_requests, ctx.staged_requests, ctx.batch_context,
            ctx.num_requests, ctx.staged_request_count,
            ctx.staged_verify_request_count};
    ctx.device_requests = ctx.prefix_capture_phase1_device_requests;
    ctx.staged_requests = ctx.prefix_capture_phase1_staged_requests;
    ctx.batch_context = ctx.prefix_capture_phase1_batch_context;
    Status st = run_op(ctx);
    if (!st.ok()) return st;
    st = capture_state(ctx);
    if (!st.ok()) return st;
    ctx.device_requests = ctx.prefix_capture_phase2_device_requests;
    ctx.staged_requests = ctx.prefix_capture_phase2_staged_requests;
    ctx.batch_context = ctx.prefix_capture_phase2_batch_context;
    ctx.num_requests = ctx.prefix_capture_count;
    ctx.staged_request_count = ctx.prefix_capture_count;
    ctx.staged_verify_request_count = ctx.prefix_capture_phase2_verify_count;
    return run_op(ctx);
}

inline constexpr uint32_t kDirectTpPeerSlot = 0xFFFFFFFEu;

bool direct_tp_greedy_argmax_allowed(const HostExecutionContext& ctx) noexcept;

struct DirectTpSession {
    HostExecutionContext& ctx;
    ::shelf::runtime::TpBarrierHook* barrier = nullptr;
    int rank = 0;
    uint32_t tp_step = 0u;
    uint32_t tp_inbox_steps = 0u;
    bool has_argmax = false;

    bool active() const noexcept { return barrier != nullptr; }
    bool supports_sp_prefill() const noexcept;

    Status arm_peer_write(std::size_t bytes, hipStream_t stream);
    void disarm_peer_write() noexcept;

    Status allreduce_sum(const ::shelf::runtime::TpSumTarget& target, hipStream_t stream);
    Status allgather_bf16(
        void* ptr,
        uint32_t rows,
        uint32_t split_row,
        uint32_t features,
        uint32_t row_stride,
        hipStream_t stream);

    Status combine_hidden_sum(
        void* buf,
        uint32_t rows,
        uint32_t features,
        uint32_t row_stride,
        ::shelf::runtime::ValueDType dtype,
        hipStream_t stream);

    Status combine_hidden_residual(
        void* partial,
        uint32_t partial_stride,
        const void* residual,
        uint32_t residual_stride,
        void* output,
        uint32_t output_stride,
        uint32_t rows,
        uint32_t features,
        ::shelf::runtime::ValueDType dtype,
        hipStream_t stream);

    Result<bool> combine_hyper_apply(
        ::shelf::bf16_t* partial,
        uint32_t partial_stride,
        const ::shelf::bf16_t* raw,
        uint32_t raw_stride,
        const ::shelf::bf16_t* injection,
        uint32_t injection_stride,
        ::shelf::bf16_t* apply_out,
        uint32_t apply_out_stride,
        uint32_t rows,
        uint32_t hc,
        uint32_t hidden,
        uint32_t cvec_layer,
        const ::shelf::bf16_t* next_norm_weight,
        ::shelf::bf16_t* next_norm_out,
        uint32_t next_norm_stride,
        float next_norm_eps,
        hipStream_t stream,
        uint32_t sp_split_row = 0u);

    Result<bool> try_combine_moe_fused(
        const MoePlanView& plan,
        const ::shelf::bf16_t* expert_out,
        uint32_t expert_out_stride,
        bool include_experts,
        const ::shelf::bf16_t* shared_out,
        uint32_t shared_out_stride,
        const void* gate_ptr,
        uint32_t gate_stride,
        bool include_shared,
        bool gate_sigmoid,
        bool gate_bf16,
        ::shelf::bf16_t* partial_buf,
        uint32_t partial_stride,
        const ::shelf::bf16_t* raw,
        uint32_t raw_stride,
        const ::shelf::bf16_t* injection,
        uint32_t injection_stride,
        ::shelf::bf16_t* apply_out,
        uint32_t apply_out_stride,
        uint32_t hc,
        uint32_t hidden,
        uint32_t cvec_layer,
        const ::shelf::bf16_t* next_norm_weight,
        ::shelf::bf16_t* next_norm_out,
        uint32_t next_norm_stride,
        float next_norm_eps,
        bool& out_fused_apply,
        bool& out_fused_norm,
        hipStream_t stream,
        uint32_t sp_split_row = 0u);

    bool use_vocab_argmax(uint32_t local_cols, uint32_t vocab) const noexcept;

    Status prepare_vocab_logits(
        float* logits, uint32_t rows, uint32_t vocab, uint32_t local_cols, hipStream_t stream);

    Result<bool> combine_vocab_logits_or_argmax(
        float* logits,
        uint32_t rows,
        uint32_t vocab,
        uint32_t local_cols,
        int32_t* sampled_out,
        hipStream_t stream,
        uint32_t valid_vocab = 0u);
};

Status direct_tp_execute(
    HostExecutionContext& ctx,
    ::shelf::runtime::TpBarrierHook* barrier,
    int rank,
    uint32_t vocab_size,
    uint32_t needed_tp_barriers,
    uint64_t max_barrier_bytes,
    uint32_t dispatch_signature,
    hipStream_t stream,
    Status (*body_fn)(void*, DirectTpSession&, hipStream_t),
    void* body_ctx);

}
