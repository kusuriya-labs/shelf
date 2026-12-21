#include <shelf/inference/execution/looped_qwen_dispatch.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/kernels/arch/looped_qwen/looped_qwen.h>

namespace shelf::execution {

using ::shelf::runtime::ValueDType;

namespace {

Status bad(const char* msg) {
    return Status::invalid_state(msg, __FILE__, __LINE__);
}

uint32_t token_rows(const HostExecutionContext& ctx) noexcept {
    return ctx.actual_rows != 0u ? ctx.actual_rows : 1u;
}

}

Status direct_looped_workspace_entry(
    const ::shelf::bf16_t* m_prev,
    uint32_t m_prev_stride,
    const ::shelf::bf16_t* anchor,
    uint32_t anchor_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    const ::shelf::runtime::WeightSlot& w_entry_a,
    const ::shelf::runtime::WeightSlot& w_entry_b,
    const float* norm_pair,
    const float* gate_pair,
    uint32_t hidden,
    uint32_t rank,
    uint32_t hc_count,
    uint32_t s_hat_mode,
    float eps,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    ::shelf::kernel::LoopedWorkspaceEntryArgs args;
    args.m_prev = m_prev;
    args.anchor = anchor;
    args.norm_s = norm_pair;
    args.norm_a = norm_pair + hidden;
    args.entry_a = w_entry_a.payload.bf16.data;
    args.entry_b = w_entry_b.payload.bf16.data;
    args.gs_eff = gate_pair;
    args.gm_eff = gate_pair + hidden;
    args.scratch = ctx.scratch;
    args.output = output;
    args.rows = token_rows(ctx);
    args.hidden = hidden;
    args.rank = rank;
    args.m_prev_stride = m_prev_stride;
    args.anchor_stride = anchor_stride;
    args.output_stride = output_stride;
    args.scratch_floats = ctx.scratch_floats;
    args.hc_count = hc_count != 0u ? hc_count : 1u;
    args.s_hat_mode = s_hat_mode;
    args.eps = eps > 0.0f ? eps : 1.0e-5f;
    const hipError_t err = ::shelf::kernel::launch_looped_workspace_entry(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("direct looped workspace entry", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(3u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_looped_cross_pass_mixer(
    const ::shelf::bf16_t* x,
    uint32_t x_stride,
    const ::shelf::bf16_t* m_prev,
    uint32_t m_prev_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    const ::shelf::runtime::WeightSlot& w_mix_a,
    const ::shelf::runtime::WeightSlot& w_mix_b,
    const float* norm_w,
    const float* gate_pair,
    uint32_t hidden,
    uint32_t rank,
    uint32_t hc_count,
    float eps,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    ::shelf::kernel::LoopedCrossPassMixerArgs args;
    args.x = x;
    args.m_prev = m_prev;
    args.norm_w = norm_w;
    args.mix_a = w_mix_a.payload.bf16.data;
    args.mix_b = w_mix_b.payload.bf16.data;
    args.g_eff = gate_pair;
    args.dk_eff = gate_pair + hidden;
    args.scratch = ctx.scratch;
    args.output = output;
    args.rows = token_rows(ctx);
    args.hidden = hidden;
    args.rank = rank;
    args.x_stride = x_stride;
    args.m_prev_stride = m_prev_stride;
    args.output_stride = output_stride;
    args.scratch_floats = ctx.scratch_floats;
    args.hc_count = hc_count != 0u ? hc_count : 1u;
    args.eps = eps > 0.0f ? eps : 1.0e-5f;
    const hipError_t err = ::shelf::kernel::launch_looped_cross_pass_mixer(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("direct looped cross pass mixer", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(3u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_looped_lora_add(
    const void* y_base,
    ::shelf::runtime::ValueDType y_base_dtype,
    uint32_t y_base_stride,
    const ::shelf::bf16_t* x,
    uint32_t x_stride,
    void* output,
    ::shelf::runtime::ValueDType output_dtype,
    uint32_t output_stride,
    const ::shelf::runtime::WeightSlot& w_lora_a,
    const ::shelf::runtime::WeightSlot& w_lora_b,
    const float* gate_eff,
    float uniform_scale,
    uint32_t in_features,
    uint32_t out_features,
    uint32_t rank,
    bool bf16_intermediates,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (w_lora_a.payload_dtype != w_lora_b.payload_dtype) {
        return bad("direct looped lora: weight dtype mismatch");
    }
    ::shelf::kernel::LoopedLoraAddArgs args;
    args.y_base = y_base;
    args.x = x;
    args.bf16_intermediates = bf16_intermediates;
    args.f32_weights = w_lora_a.payload_dtype == ValueDType::F32;
    args.lora_a = w_lora_a.payload.bf16.data;
    args.lora_b = w_lora_b.payload.bf16.data;
    args.gate_eff = gate_eff;
    args.scratch = ctx.scratch;
    args.output = output;
    args.uniform_scale = uniform_scale;
    args.rows = token_rows(ctx);
    args.in_features = in_features;
    args.out_features = out_features;
    args.rank = rank;
    args.x_stride = x_stride;
    args.y_base_stride = y_base_stride;
    args.output_stride = output_stride;
    args.y_base_is_f32 = y_base_dtype == ValueDType::F32 ? 1u : 0u;
    args.output_is_f32 = output_dtype == ValueDType::F32 ? 1u : 0u;
    args.scratch_floats = ctx.scratch_floats;
    const hipError_t err = ::shelf::kernel::launch_looped_lora_add(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("direct looped lora add", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(2u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_looped_cd_hidden(
    const ::shelf::bf16_t* m_last,
    uint32_t m_last_stride,
    const ::shelf::bf16_t* m_prev,
    uint32_t m_prev_stride,
    ::shelf::bf16_t* output,
    uint32_t output_stride,
    uint32_t hidden,
    float alpha,
    float rms_epsilon,
    uint32_t gate_mode,
    int32_t think_start_id,
    int32_t think_end_id,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    ::shelf::kernel::LoopedCdHiddenArgs args;
    args.m_last = m_last;
    args.m_prev = m_prev;
    args.output = output;
    args.think_state = ctx.loop_think_state;
    args.think_mask = ctx.loop_think_mask;
    args.batch_ctx = ctx.batch_context;
    args.tree_row_parent = ctx.spec.tree_row_parent;
    args.alpha = alpha;
    args.rms_epsilon = rms_epsilon;
    args.gate_mode = gate_mode;
    args.think_start_id = think_start_id;
    args.think_end_id = think_end_id;
    args.rows = token_rows(ctx);
    args.hidden = hidden;
    args.m_last_stride = m_last_stride;
    args.m_prev_stride = m_prev_stride;
    args.output_stride = output_stride;
    args.think_state_capacity = ctx.loop_think_state_capacity;
    args.think_mask_capacity = ctx.loop_think_mask_capacity;
    const hipError_t err = ::shelf::kernel::launch_looped_cd_hidden(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("direct looped cd hidden", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    record_physical_launch((args.alpha != 0.0f && args.gate_mode == 1u) ? 2u : 1u);
    record_optimized_op();
    return Status::make_ok();
}

}
