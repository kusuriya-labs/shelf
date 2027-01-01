#include <shelf/kernels/fused/exl3/decode.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/tp_combine.h>
#include <shelf/runtime/dflash2/executor.h>
#include <shelf/quantization/quant_contract.h>
#include <shelf/core/gpu/cleanup.h>
#include <shelf/core/gpu/scoped_device.h>
#include <shelf/runtime/dflash2/context_state.h>
#include <shelf/kernels/dflash2/attention.h>
#include <shelf/kernels/optimized/linear/head_screen.h>
#include <shelf/runtime/dflash2/dflash2_footprint.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/dflash2/candidate_selector.h>
#include <shelf/kernels/dflash2/feature_concat.h>
#include <shelf/kernels/dflash2/grouped_dynamic_conv.h>
#include <shelf/kernels/dflash2/kv_ring.h>
#include <shelf/kernels/dflash2/noise_input.h>
#include <shelf/kernels/dflash2/rmsnorm.h>
#include <shelf/kernels/dflash2/rope.h>
#include <shelf/kernels/dflash2/swiglu.h>
#include <shelf/kernels/dflash2/topk.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/elementwise.h>
#include <shelf/kernels/optimized/embedding.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/fp8.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/runtime/execution/int8_activation_workspace.h>
#include <shelf/inference/execution/selectors/elementwise_selector.h>
#include <shelf/inference/execution/selectors/embedding_selector.h>
#include <shelf/inference/execution/selectors/gdn_conv_selector.h>
#include <shelf/inference/execution/selectors/gdn_recurrence_selector.h>
#include <shelf/inference/execution/selectors/kv_append_selector.h>
#include <shelf/inference/execution/selectors/l2_normalize_selector.h>
#include <shelf/inference/execution/selectors/linear_selector.h>
#include <shelf/inference/execution/selectors/paged_attention_selector.h>
#include <shelf/inference/execution/selectors/rmsnorm_selector.h>
#include <shelf/inference/execution/selectors/rope_selector.h>
#include <shelf/inference/execution/selectors/sampling_selector.h>
#include <shelf/inference/execution/selectors/selector_limits.h>
#include <cstdint>
#include <atomic>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <vector>

namespace shelf::runtime::dflash2 {

namespace {

template <typename T>
Status allocate_contiguous_tensor(
    gpu::GpuArena& arena,
    const std::vector<std::size_t>& shape,
    gpu::Tensor& out) {
    if (shape.empty()) {
        return Status::invalid_argument("tensor shape must be non-empty", __FILE__, __LINE__);
    }
    std::size_t count = 1;
    for (std::size_t d : shape) {
        if (d == 0) {
            return Status::invalid_argument("tensor shape has a zero dim", __FILE__, __LINE__);
        }
        if (std::numeric_limits<std::size_t>::max() / count < d) {
            return Status::invalid_argument("tensor element count overflow", __FILE__, __LINE__);
        }
        count *= d;
    }
    if (std::numeric_limits<std::size_t>::max() / count < sizeof(T)) {
        return Status::invalid_argument("tensor byte count overflow", __FILE__, __LINE__);
    }
    auto view = arena.allocate_aligned(count * sizeof(T), 128);
    if (!view.ok()) return view.status();
    auto backing = view.release();
    std::vector<std::size_t> strides(shape.size());
    std::size_t stride = 1;
    for (std::size_t i = shape.size(); i-- > 0;) {
        strides[i] = stride;
        stride *= shape[i];
    }
    auto result = gpu::Tensor::create<T>(backing, shape, strides);
    if (!result.ok()) return result.status();
    out = result.release();
    return Status::make_ok();
}

std::optional<shelf::kernel::Bf16GemmConfig> select_bf16_gemm(
    const shelf::weights::MatrixWeight& weight,
    uint32_t rows,
    uint32_t input_row_stride,
    const void* weight_ptr,
    const void* input_ptr,
    bool allow_exact_rows = true) {
    ::shelf::execution::Bf16GemmSelectorInput lin;
    lin.rows = rows;
    lin.out_features = weight.rows;
    lin.k = weight.cols;
    lin.input_row_stride = input_row_stride;
    lin.weight_aligned16 = (reinterpret_cast<uintptr_t>(weight_ptr) & 15u) == 0u;
    lin.input_aligned16 = (reinterpret_cast<uintptr_t>(input_ptr) & 15u) == 0u;
    lin.allow_exact_rows = allow_exact_rows;
    lin.allow_dot2_rows = allow_exact_rows;
    return ::shelf::execution::select_bf16_gemm_config(lin);
}

const gpu::Tensor& conv_base_kernel(
    const DFlash2LayerWeights& layer,
    bool attention_conv) {
    return attention_conv ? layer.attention_conv_base_kernel : layer.mlp_conv_base_kernel;
}

constexpr bool topk_reference_enabled() { return false; }

constexpr bool attention_reference_enabled() { return false; }

const shelf::kernel::DFlash2TopKPlan& topk_plan() {
    static const shelf::kernel::DFlash2TopKPlan plan = shelf::kernel::dflash2_topk_default_plan();
    return plan;
}

const shelf::weights::MatrixWeight& conv_kernel_projection(
    const DFlash2LayerWeights& layer,
    bool attention_conv) {
    return attention_conv ? layer.attention_conv_kernel_projection
                          : layer.mlp_conv_kernel_projection;
}

Status check_conv_args(
    const DFlash2Executor& executor,
    const bf16_t* hidden,
    const bf16_t* output,
    uint32_t rows) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (hidden == nullptr || output == nullptr) {
        return Status::invalid_argument("dflash2 conv buffers are null", __FILE__, __LINE__);
    }
    if (rows > executor.max_rows) {
        return Status::invalid_argument("dflash2 conv rows exceed max_rows", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status conv_apply_dynamic_conv(
    DFlash2Executor& executor,
    const DFlash2LayerWeights& layer,
    bool attention_conv,
    const bf16_t* conv_input,
    uint32_t rows,
    bf16_t* output,
    uint32_t phase,
    const uint32_t* row_has_prev,
    const char* tag,
    hipStream_t stream) {
    const uint32_t hidden_size = static_cast<uint32_t>(executor.config->hidden_size);
    const gpu::Tensor& base = conv_base_kernel(layer, attention_conv);
    const hipError_t err = shelf::kernel::launch_dflash2_grouped_dynamic_conv_rows(
        conv_input, executor.conv_dynamic.data<bf16_t>(), base.data<bf16_t>(), output, rows,
        hidden_size, static_cast<uint32_t>(executor.config->conv_group_size), phase,
        row_has_prev, stream);
    if (err != hipSuccess) {
        return Status::hip_error((std::string("dflash2 ") + tag + " launch").c_str(),
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status executor_linear(DFlash2Executor& executor, const shelf::weights::MatrixWeight& weight,
                       const bf16_t* input, uint32_t input_row_stride, bf16_t* output,
                       uint32_t output_row_stride, uint32_t rows, const char* tag,
                       hipStream_t stream, bool allow_exact_rows = true);

Status grouped_conv_prepare_rows(
    DFlash2Executor& executor,
    const bf16_t* hidden,
    const DFlash2LayerWeights& layer,
    bool attention_conv,
    uint32_t rows,
    bf16_t* output,
    const uint32_t* row_has_prev,
    hipStream_t stream) {
    Status st = check_conv_args(executor, hidden, output, rows);
    if (!st.ok()) return st;
    if (rows == 0u) {
        return Status::make_ok();
    }

    const uint32_t hidden_size = static_cast<uint32_t>(executor.config->hidden_size);
    const shelf::weights::MatrixWeight& projection = conv_kernel_projection(layer, attention_conv);

    Status gemm_st = executor_linear(executor, projection, hidden, hidden_size,
                                    executor.conv_dynamic.data<bf16_t>(),
                                    static_cast<uint32_t>(executor.conv_dynamic.dim(1)), rows,
                                    "conv kernel_projection", stream);
    if (!gemm_st.ok()) return gemm_st;

    return conv_apply_dynamic_conv(executor, layer, attention_conv, hidden, rows, output, 0u,
                                   row_has_prev, "conv prepare", stream);
}

Status grouped_conv_finish_rows(
    DFlash2Executor& executor,
    const bf16_t* hidden,
    const DFlash2LayerWeights& layer,
    bool attention_conv,
    uint32_t rows,
    bf16_t* output,
    const uint32_t* row_has_prev,
    hipStream_t stream) {
    Status st = check_conv_args(executor, hidden, output, rows);
    if (!st.ok()) return st;
    if (rows == 0u) {
        return Status::make_ok();
    }

    const uint32_t hidden_size = static_cast<uint32_t>(executor.config->hidden_size);
    const gpu::Tensor& base = conv_base_kernel(layer, attention_conv);
    const hipError_t err = shelf::kernel::launch_dflash2_grouped_dynamic_conv_rows(
        hidden, executor.conv_dynamic.data<bf16_t>(), base.data<bf16_t>(), output, rows,
        hidden_size, static_cast<uint32_t>(executor.config->conv_group_size), 1u, row_has_prev,
        stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 conv finish launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status layer_gemm_bf16(
    const shelf::weights::MatrixWeight& weight,
    const bf16_t* input,
    uint32_t input_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    const char* tag,
    hipStream_t stream,
    bool allow_exact_rows = true) {
    const auto config = select_bf16_gemm(weight, rows, input_row_stride,
                                         weight.bf16.data<void>(), input, allow_exact_rows);
    if (!config) {
        return Status::unsupported(
            (std::string("dflash2 ") + tag + " has no optimized bf16 gemm geometry").c_str(),
            __FILE__, __LINE__);
    }
    const hipError_t err = shelf::kernel::launch_gemm_bf16(
        *config, weight.bf16.data<bf16_t>(), input, output,
        shelf::kernel::Bf16GemmOutputDType::BF16, rows, weight.rows, weight.cols,
        input_row_stride, output_row_stride, stream);
    if (err != hipSuccess) {
        return Status::hip_error((std::string("dflash2 ") + tag + " launch").c_str(),
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}


Status executor_linear(DFlash2Executor& executor, const shelf::weights::MatrixWeight& weight,
                       const bf16_t* input, uint32_t input_row_stride, bf16_t* output,
                       uint32_t output_row_stride, uint32_t rows, const char* tag,
                       hipStream_t stream, bool allow_exact_rows) {
    if (weight.encoding == shelf::weights::MatrixEncoding::Bf16)
        return layer_gemm_bf16(weight, input, input_row_stride, output, output_row_stride,
                               rows, tag, stream, allow_exact_rows);
    return shelf::execution::quantized_linear(weight, input, input_row_stride, output,
                                            output_row_stride, rows, executor.linear_workspace, stream);
}




}  // namespace

Status dflash2_linear(
    const shelf::weights::MatrixWeight& weight,
    const bf16_t* input,
    uint32_t input_row_stride,
    bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    const char* tag,
    hipStream_t stream,
    bool allow_exact_rows) {
    if (weight.encoding != shelf::weights::MatrixEncoding::Bf16) {
        return Status::unsupported(
            (std::string("dflash2 ") + tag + " weight encoding unsupported").c_str(),
            __FILE__, __LINE__);
    }
    return layer_gemm_bf16(weight, input, input_row_stride, output, output_row_stride, rows,
                           tag, stream, allow_exact_rows);
}

Result<DFlash2Executor> create_dflash2_executor(
    const DFlash2Config& config,
    const DFlash2Weights& weights,
    gpu::GpuArena& arena,
    const DFlash2ExecutorConfig& exec_config) {
    if (exec_config.max_rows == 0u) {
        return Status::invalid_argument("dflash2 max_rows must be non-zero", __FILE__, __LINE__);
    }
    if (!weights.present) {
        return Status::invalid_argument("dflash2 weights are not loaded", __FILE__, __LINE__);
    }
    if (weights.layers.size() != config.num_hidden_layers) {
        return Status::invalid_argument("dflash2 layer count mismatch", __FILE__, __LINE__);
    }
    if (!config.num_target_layer_ids ||
        config.num_target_layer_ids > shelf::kernel::kDFlash2MaxTargetTaps) {
        return Status::invalid_argument("dflash2 target tap count mismatch", __FILE__, __LINE__);
    }
    if (config.conv_kernel_size != shelf::kernel::kDFlash2ConvKernelSize) {
        return Status::invalid_argument("dflash2 conv kernel size mismatch", __FILE__, __LINE__);
    }
    for (const auto* cb : {&weights.selector.predecessor_codebook,
                           &weights.selector.successor_codebook}) {
        if (cb->encoding == shelf::weights::MatrixEncoding::Int8W32 &&
            (cb->cols == 0u || (cb->cols % 32u) != 0u ||
             cb->codes.ndim() != 2u || cb->scales.ndim() != 2u)) {
            return Status::invalid_argument("dflash2 int8_w32 codebook invalid", __FILE__,
                                            __LINE__);
        }
    }

    DFlash2Executor ex;
    ex.config = &config;
    ex.weights = &weights;
    ex.target_lm_head = exec_config.target_lm_head;
    ex.max_rows = std::max(exec_config.max_rows, exec_config.max_batch_rows);
    ex.max_context_rows = exec_config.max_context_rows != 0u ? exec_config.max_context_rows
                                                             : ex.max_rows;
    ex.vocab_offset = exec_config.vocab_offset;
    ex.local_vocab = exec_config.local_vocab != 0u
        ? exec_config.local_vocab
        : static_cast<uint32_t>(config.vocab_size);
    if (ex.local_vocab == 0u ||
        static_cast<uint64_t>(ex.vocab_offset) + ex.local_vocab > config.vocab_size) {
        return Status::invalid_argument("dflash2 vocab shard exceeds the checkpoint vocabulary",
                                        __FILE__, __LINE__);
    }
    if (ex.target_lm_head != nullptr) {
        const bool valid_exact = (ex.target_lm_head->rows == ex.local_vocab);
        const bool valid_padded =
            exec_config.proposal_distributor == nullptr && ex.vocab_offset == 0u &&
            ex.target_lm_head->rows > ex.local_vocab &&
            (ex.target_lm_head->rows % 128u) == 0u &&
            (ex.target_lm_head->rows - ex.local_vocab) < 128u;
        if ((!valid_exact && !valid_padded) ||
            ex.target_lm_head->cols != config.hidden_size) {
            return Status::invalid_argument("dflash2 target lm_head does not match the vocab shard",
                                            __FILE__, __LINE__);
        }
        ex.lm_head_rows = ex.target_lm_head->rows;
    } else {
        ex.lm_head_rows = ex.local_vocab;
    }
    ex.proposal_distributor = exec_config.proposal_distributor;
    ex.proposal_sharded = exec_config.proposal_distributor != nullptr;
    ex.need_proposal_normalizers = exec_config.need_proposal_normalizers;
    ex.output_multiplier = config.has_output_multiplier ? config.output_multiplier : 1.0f;
    ex.final_logit_softcapping =
        config.has_final_logit_softcapping ? config.final_logit_softcapping : 0.0f;
    ex.selector_softcap_after_correction = config.selector_softcap_after_correction;
    if (ex.selector_softcap_after_correction && ex.final_logit_softcapping > 0.0f) {
        return Status::unsupported(
            "dflash2: selector_softcap_mode after_correction is not supported",
            __FILE__, __LINE__);
    }
    if (ex.proposal_distributor != nullptr &&
        (ex.output_multiplier != 1.0f || ex.final_logit_softcapping > 0.0f)) {
        return Status::unsupported(
            "dflash2: target output_multiplier/softcap is not supported with distributed proposal",
            __FILE__, __LINE__);
    }

    const std::size_t rows = ex.max_rows;
    const std::size_t ctx_rows = ex.max_context_rows;
    const std::size_t hidden = config.hidden_size;
    const std::size_t q_features = config.attention_q_rows();
    const std::size_t kv_features = config.attention_kv_rows();
    const std::size_t intermediate = config.intermediate_size;
    const std::size_t feature_rows = std::max(
        rows, std::min<std::size_t>(exec_config.max_prefill_feature_rows, ctx_rows));

    auto alloc = [&](const std::vector<std::size_t>& shape, gpu::Tensor& dst) -> Status {
        return allocate_contiguous_tensor<bf16_t>(arena, shape, dst);
    };

    Status st = alloc({feature_rows, config.tap_feature_size()}, ex.target_concat);
    if (!st.ok()) return st;
    st = alloc({feature_rows, hidden}, ex.target_fc);
    if (!st.ok()) return st;
    st = alloc({feature_rows, hidden}, ex.target_feature);
    if (!st.ok()) return st;
    st = alloc({rows, config.conv_projection_rows()}, ex.conv_dynamic);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.conv_output);
    if (!st.ok()) return st;

    st = alloc({rows, hidden}, ex.layer_input_norm);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.attention_prepared);
    if (!st.ok()) return st;
    st = alloc({rows, q_features}, ex.q_raw);
    if (!st.ok()) return st;
    st = alloc({rows, q_features}, ex.q_norm);
    if (!st.ok()) return st;
    st = alloc({rows, q_features}, ex.q_rope);
    if (!st.ok()) return st;
    st = alloc({rows, kv_features}, ex.k_noise_raw);
    if (!st.ok()) return st;
    st = alloc({rows, kv_features}, ex.k_noise_norm);
    if (!st.ok()) return st;
    st = alloc({rows, kv_features}, ex.k_noise_rope);
    if (!st.ok()) return st;
    st = alloc({rows, kv_features}, ex.v_noise);
    if (!st.ok()) return st;
    st = alloc({rows, q_features}, ex.attention_context);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.attention_o);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.attention_finished);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.attention_residual);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.post_attention_norm);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.mlp_prepared);
    if (!st.ok()) return st;
    st = alloc({rows, intermediate}, ex.mlp_gate);
    if (!st.ok()) return st;
    st = alloc({rows, intermediate}, ex.mlp_up);
    if (!st.ok()) return st;
    st = alloc({rows, intermediate}, ex.mlp_swiglu);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.mlp_down);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.mlp_finished);
    if (!st.ok()) return st;

    st = alloc({ctx_rows, kv_features}, ex.k_ctx_raw);
    if (!st.ok()) return st;
    st = alloc({ctx_rows, kv_features}, ex.k_ctx_norm);
    if (!st.ok()) return st;
    st = alloc({ctx_rows, kv_features}, ex.k_ctx_rope);
    if (!st.ok()) return st;
    st = alloc({ctx_rows, kv_features}, ex.v_ctx);
    if (!st.ok()) return st;

    st = alloc({rows, hidden}, ex.backbone_hidden_a);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.backbone_hidden_b);
    if (!st.ok()) return st;
    st = alloc({rows, hidden}, ex.backbone_output);
    if (!st.ok()) return st;

    ex.draft_rows = config.block_size > 0u ? config.block_size - 1u : 0u;
    const std::size_t draft = ex.max_rows;
    if (ex.draft_rows == 0u) {
        return Status::invalid_argument("dflash2 block_size must be > 1", __FILE__, __LINE__);
    }
    if (draft < ex.draft_rows) {
        return Status::invalid_argument("dflash2 max_rows is below draft_rows", __FILE__,
                                        __LINE__);
    }
    ex.tp_ar = exec_config.tp_ar;

    if (!exec_config.backbone_only) {
        st = alloc({draft, config.selector_rank}, ex.selector_hidden_proj);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(arena, {draft, ex.lm_head_rows},
                                               ex.proposal_logits);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(arena, {draft, 2u}, ex.proposal_vocab_stats);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<int32_t>(arena, {draft, config.selector_top_k},
                                                 ex.proposal_topk_ids);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(arena, {draft, config.selector_top_k},
                                               ex.proposal_topk_logits);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<int32_t>(arena, {draft}, ex.proposal_tokens);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<int32_t>(
            arena, {draft, shelf::kernel::kDflash2TopKScratchPerRow}, ex.topk_scratch_ids);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(
            arena, {draft, shelf::kernel::kDflash2TopKScratchPerRow}, ex.topk_scratch_logits);
        if (!st.ok()) return st;

        uint32_t act_k = static_cast<uint32_t>(hidden);
        if (exec_config.target_lm_head != nullptr) {
            act_k = std::max(act_k, exec_config.target_lm_head->k_padded);
        }
        const auto act_layout =
            shelf::runtime::Int8ActivationWorkspaceLayout::make(act_k, static_cast<uint32_t>(draft));
        st = allocate_contiguous_tensor<int8_t>(
            arena, {act_layout.codes_bytes()}, ex.activation_codes);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(
            arena, {act_layout.scales_bytes() / sizeof(float)}, ex.activation_scales);
        if (!st.ok()) return st;
        if (exec_config.target_lm_head != nullptr &&
            exec_config.target_lm_head->quant_spec == quantization::QuantSpecId::EXL3_MUL24_INT8_V1) {
            st = allocate_contiguous_tensor<float>(arena, {draft, ex.lm_head_rows},
                                                    ex.exl3_lm_head_accum);
            if (!st.ok()) return st;
        }
    }

    bool quantized_linear = weights.fc.encoding != shelf::weights::MatrixEncoding::Bf16;
    for (const auto& layer : weights.layers) {
        for (const auto* w : {&layer.attn_q_proj, &layer.attn_k_proj, &layer.attn_v_proj,
                              &layer.attn_o_proj, &layer.attention_conv_kernel_projection,
                              &layer.mlp_conv_kernel_projection, &layer.mlp_gate_proj,
                              &layer.mlp_up_proj, &layer.mlp_down_proj})
            quantized_linear |= w->encoding != shelf::weights::MatrixEncoding::Bf16;
    }
    if (quantized_linear) {
        const auto workspace_rows = std::max(rows, ctx_rows);
        const auto max_k = std::max({hidden, intermediate, config.tap_feature_size()});
        const auto max_n = std::max(
            {hidden, intermediate, q_features, kv_features, config.conv_projection_rows()});
        const auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(
            static_cast<uint32_t>(max_k), static_cast<uint32_t>(workspace_rows));
        st = allocate_contiguous_tensor<int8_t>(arena, {layout.codes_bytes()}, ex.linear_workspace.codes);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(arena, {layout.scales_bytes() / sizeof(float)}, ex.linear_workspace.scales);
        if (!st.ok()) return st;
        st = allocate_contiguous_tensor<float>(arena, {std::max(rows * 4u, ctx_rows) * max_n}, ex.linear_workspace.accum);
        if (!st.ok()) return st;
    }

    ex.srd_shared_qkv_su.assign(config.num_hidden_layers, 0u);
    ex.srd_shared_kv_su.assign(config.num_hidden_layers, 0u);
    ex.srd_shared_gu_su.assign(config.num_hidden_layers, 0u);
    auto check_srd_su_pair = [](const shelf::weights::MatrixWeight& a,
                                const shelf::weights::MatrixWeight& b) -> bool {
        if (a.encoding != shelf::weights::MatrixEncoding::Srd ||
            b.encoding != shelf::weights::MatrixEncoding::Srd ||
            a.cols == 0u || a.cols != b.cols || a.k_padded != a.cols || b.k_padded != b.cols ||
            a.srd_had_k != b.srd_had_k || a.srd_two_pass_h128 != b.srd_two_pass_h128 ||
            a.srd_act_mu.ndim() != 0u || b.srd_act_mu.ndim() != 0u) {
            return false;
        }
        if (a.srd_su.ndim() == 0u && b.srd_su.ndim() == 0u) return true;
        if (a.srd_su.ndim() == 0u || b.srd_su.ndim() == 0u) return false;
        if (a.srd_su.data<void>() == b.srd_su.data<void>()) return true;
        const std::size_t su_bytes = static_cast<std::size_t>(a.cols) * sizeof(uint16_t);
        std::vector<uint8_t> ha(su_bytes);
        std::vector<uint8_t> hb(su_bytes);
        if (hipMemcpy(ha.data(), a.srd_su.data<void>(), su_bytes, hipMemcpyDeviceToHost) != hipSuccess ||
            hipMemcpy(hb.data(), b.srd_su.data<void>(), su_bytes, hipMemcpyDeviceToHost) != hipSuccess) {
            return false;
        }
        return std::memcmp(ha.data(), hb.data(), su_bytes) == 0;
    };
    for (std::size_t li = 0u; li < config.num_hidden_layers; ++li) {
        const auto& lw = weights.layers[li];
        const bool kv_same = check_srd_su_pair(lw.attn_k_proj, lw.attn_v_proj);
        ex.srd_shared_kv_su[li] = kv_same ? 1u : 0u;
        ex.srd_shared_qkv_su[li] =
            (kv_same && check_srd_su_pair(lw.attn_q_proj, lw.attn_k_proj)) ? 1u : 0u;
        ex.srd_shared_gu_su[li] =
            check_srd_su_pair(lw.mlp_gate_proj, lw.mlp_up_proj) ? 1u : 0u;
    }

    st = allocate_contiguous_tensor<uint32_t>(arena, {rows}, ex.conv_row_has_prev);
    if (!st.ok()) return st;
    st = allocate_contiguous_tensor<uint8_t>(
        arena, {rows * sizeof(shelf::kernel::DFlash2RequestDescriptor)}, ex.batch_descriptors);
    if (!st.ok()) return st;
    const uint32_t rope_half = static_cast<uint32_t>(config.head_dim) / 2u;
    if (rope_half != 0u) {
        st = allocate_contiguous_tensor<double>(arena, {rope_half}, ex.rope_inv_freq);
        if (!st.ok()) return st;
        std::vector<double> inv_freq_host(rope_half);
        for (uint32_t pair = 0u; pair < rope_half; ++pair) {
            const double exponent =
                -2.0 * static_cast<double>(pair) / static_cast<double>(config.head_dim);
            inv_freq_host[pair] = std::pow(static_cast<double>(config.rope_theta), exponent);
        }
        const hipError_t copy_err = hipMemcpy(
            ex.rope_inv_freq.data<double>(), inv_freq_host.data(),
            static_cast<std::size_t>(rope_half) * sizeof(double), hipMemcpyHostToDevice);
        if (copy_err != hipSuccess) {
            return Status::hip_error("dflash2 rope inv_freq upload",
                                     hipGetErrorString(copy_err), __FILE__, __LINE__);
        }
    }

    ex.target_embed_tokens = exec_config.target_embed_tokens;
    ex.target_embed_shards = exec_config.target_embed_shards;
    if (exec_config.target_embed_tokens != nullptr) {
        if ((exec_config.target_embed_shards.count == 0u &&
             exec_config.target_embed_tokens->rows != config.vocab_size) ||
            exec_config.target_embed_tokens->cols != config.hidden_size) {
            return Status::invalid_argument("dflash2 target embed_tokens shape mismatch",
                                            __FILE__, __LINE__);
        }
        st = allocate_contiguous_tensor<int32_t>(arena, {rows}, ex.noise_token_ids);
        if (!st.ok()) return st;
        st = alloc({rows, hidden}, ex.noise_embedding);
        if (!st.ok()) return st;
    }

    if (!exec_config.backbone_only &&
        exec_config.shared_head_screen_codes != nullptr &&
        exec_config.shared_head_screen_scales != nullptr &&
        exec_config.shared_head_screen_mode != shelf::kernel::HeadScreenMode::Off &&
        !ex.proposal_sharded && ex.target_lm_head &&
        ex.target_lm_head->codes.ndim() != 0 &&
        exec_config.shared_head_screen_source == ex.target_lm_head->codes.data()) {
        ex.head_screen_codes_ptr = exec_config.shared_head_screen_codes;
        ex.head_screen_scales_ptr = exec_config.shared_head_screen_scales;
        ex.head_screen_mode = exec_config.shared_head_screen_mode;
        ex.head_screen_hot = std::min(exec_config.shared_head_screen_hot, ex.lm_head_rows / 128u);
    } else if (!exec_config.backbone_only &&
               exec_config.coarse_head_bytes && !ex.proposal_sharded && ex.target_lm_head &&
               exec_config.coarse_head_bytes == dflash2_coarse_head_bytes(*ex.target_lm_head) &&
               ex.target_lm_head->codes.ndim() != 0 &&
               ex.target_lm_head->exl3_svh.ndim() != 0) {
        const auto mode = shelf::kernel::default_head_screen_mode();
        if (mode != shelf::kernel::HeadScreenMode::Off) {
            const auto start = std::chrono::steady_clock::now();
            const auto used = arena.used();
            const std::size_t codes_bytes =
                shelf::kernel::head_screen_codes_bytes(ex.lm_head_rows, hidden, mode);
            const std::size_t scales_bytes =
                shelf::kernel::head_screen_scales_bytes(ex.lm_head_rows, hidden);
            st = allocate_contiguous_tensor<uint32_t>(
                arena, {codes_bytes / sizeof(uint32_t)}, ex.head_screen_codes);
            if (st.ok()) {
                st = allocate_contiguous_tensor<uint16_t>(
                    arena, {scales_bytes / sizeof(uint16_t)}, ex.head_screen_scales);
            }
            if (st.ok()) {
                hipError_t err = shelf::kernel::build_head_screen_exl3_mul24(
                    ex.target_lm_head->codes.data<uint16_t>(),
                    ex.target_lm_head->exl3_svh.data<uint16_t>(),
                    ex.head_screen_codes.data<void>(),
                    ex.head_screen_scales.data<uint16_t>(),
                    ex.lm_head_rows, hidden, mode, exec_config.init_stream);
                if (err == hipSuccess) err = hipStreamSynchronize(exec_config.init_stream);
                if (err != hipSuccess)
                    return Status::hip_error("build drafter head screen", hipGetErrorString(err), __FILE__, __LINE__);
                ex.head_screen_codes_ptr = ex.head_screen_codes.data<void>();
                ex.head_screen_scales_ptr = ex.head_screen_scales.data<uint16_t>();
                ex.head_screen_mode = mode;
                ex.head_screen_hot = std::min(shelf::kernel::default_head_screen_hot(), ex.lm_head_rows / 128u);
                std::fprintf(stderr, "DFLASH2_HEAD_SCREEN mode=%ubit bytes=%zu build_ms=%.3f\n",
                    static_cast<unsigned>(mode), arena.used() - used,
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
            } else {
                ex.head_screen_codes = gpu::Tensor{};
                ex.head_screen_scales = gpu::Tensor{};
                const Status rewind = arena.rewind(used, exec_config.init_stream);
                if (!rewind.ok()) return rewind;
                std::fprintf(stderr, "DFLASH2 head screen allocation failed, using full head: %s\n",
                             st.message().c_str());
            }
        }
    }
#ifdef SHELF_HIP_GRAPH
    ex.proposal_graph_enabled = true;
    ex.proposal_graphs.resize(static_cast<std::size_t>(ex.draft_rows) + 1u);
#endif
    ex.initialized = true;
    return ex;
}

void DFlash2GraphDeleter::operator()(hipGraphExec_t graph) const noexcept {
    gpu::discard_cleanup_result(hipGraphExecDestroy(graph));
}

Status dflash2_executor_shutdown(DFlash2Executor& executor) noexcept {
    hipError_t graph_error = hipSuccess;
    for (auto& g : executor.proposal_graphs) {
        if (g) {
            const hipError_t e = hipGraphExecDestroy(g.release());
            if (graph_error == hipSuccess && e != hipSuccess) graph_error = e;
        }
    }
    executor.proposal_graphs.clear();
    for (auto& entry : executor.batch_proposal_graphs) {
        if (entry.graph) {
            const hipError_t e = hipGraphExecDestroy(entry.graph.release());
            if (graph_error == hipSuccess && e != hipSuccess) graph_error = e;
        }
    }
    executor.batch_proposal_graphs.clear();
    executor.proposal_graph_enabled = false;
    executor.target_concat = gpu::Tensor{};
    executor.target_fc = gpu::Tensor{};
    executor.target_feature = gpu::Tensor{};
    executor.conv_dynamic = gpu::Tensor{};
    executor.conv_output = gpu::Tensor{};
    executor.layer_input_norm = gpu::Tensor{};
    executor.attention_prepared = gpu::Tensor{};
    executor.q_raw = gpu::Tensor{};
    executor.q_norm = gpu::Tensor{};
    executor.q_rope = gpu::Tensor{};
    executor.k_noise_raw = gpu::Tensor{};
    executor.k_noise_norm = gpu::Tensor{};
    executor.k_noise_rope = gpu::Tensor{};
    executor.v_noise = gpu::Tensor{};
    executor.attention_context = gpu::Tensor{};
    executor.attention_o = gpu::Tensor{};
    executor.attention_finished = gpu::Tensor{};
    executor.attention_residual = gpu::Tensor{};
    executor.post_attention_norm = gpu::Tensor{};
    executor.mlp_prepared = gpu::Tensor{};
    executor.mlp_gate = gpu::Tensor{};
    executor.mlp_up = gpu::Tensor{};
    executor.mlp_swiglu = gpu::Tensor{};
    executor.mlp_down = gpu::Tensor{};
    executor.mlp_finished = gpu::Tensor{};
    executor.k_ctx_raw = gpu::Tensor{};
    executor.k_ctx_norm = gpu::Tensor{};
    executor.k_ctx_rope = gpu::Tensor{};
    executor.v_ctx = gpu::Tensor{};
    executor.backbone_hidden_a = gpu::Tensor{};
    executor.backbone_hidden_b = gpu::Tensor{};
    executor.backbone_output = gpu::Tensor{};
    executor.target_lm_head = nullptr;
    executor.target_embed_tokens = nullptr;
    executor.target_embed_shards = shelf::kernel::EmbeddingShardTable{};
    executor.vocab_offset = 0;
    executor.local_vocab = 0;
    executor.lm_head_rows = 0;
    executor.proposal_sharded = false;
    executor.proposal_distributor = nullptr;
    executor.draft_rows = 0;
    executor.noise_token_ids = gpu::Tensor{};
    executor.noise_embedding = gpu::Tensor{};
    executor.selector_hidden_proj = gpu::Tensor{};
    executor.proposal_logits = gpu::Tensor{};
    executor.proposal_vocab_stats = gpu::Tensor{};
    executor.proposal_topk_ids = gpu::Tensor{};
    executor.proposal_topk_logits = gpu::Tensor{};
    executor.proposal_tokens = gpu::Tensor{};
    executor.topk_scratch_ids = gpu::Tensor{};
    executor.topk_scratch_logits = gpu::Tensor{};
    executor.linear_workspace = shelf::execution::LinearWorkspace{};
    executor.activation_codes = gpu::Tensor{};
    executor.activation_scales = gpu::Tensor{};
    executor.exl3_lm_head_accum = gpu::Tensor{};
    executor.head_screen_codes = gpu::Tensor{};
    executor.head_screen_scales = gpu::Tensor{};
    executor.head_screen_codes_ptr = nullptr;
    executor.head_screen_scales_ptr = nullptr;
    executor.head_screen_mode = shelf::kernel::HeadScreenMode::Off;
    executor.head_screen_hot = 0;
    executor.conv_row_has_prev = gpu::Tensor{};
    executor.batch_descriptors = gpu::Tensor{};
    executor.rope_inv_freq = gpu::Tensor{};
    executor.max_rows = 0;
    executor.max_context_rows = 0;
    executor.weights = nullptr;
    executor.config = nullptr;
    executor.initialized = false;
    if (graph_error != hipSuccess)
        return Status::hip_error("hipGraphExecDestroy drafter", hipGetErrorString(graph_error), __FILE__, __LINE__);
    return Status::make_ok();
}

Status dflash2_project_target_features(
    DFlash2Executor& executor,
    const bf16_t* const* target_taps,
    uint32_t tap_count,
    uint32_t rows,
    hipStream_t stream) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (target_taps == nullptr) {
        return Status::invalid_argument("dflash2 target taps are null", __FILE__, __LINE__);
    }
    if (!executor.config || tap_count != executor.config->num_target_layer_ids) {
        return Status::invalid_argument("dflash2 target tap count mismatch", __FILE__, __LINE__);
    }
    if (rows > executor.target_feature.dim(0)) {
        return Status::invalid_argument("dflash2 rows exceed feature capacity", __FILE__, __LINE__);
    }
    if (rows == 0u) {
        return Status::make_ok();
    }
    for (uint32_t t = 0; t < tap_count; ++t) {
        if (target_taps[t] == nullptr) {
            return Status::invalid_argument("dflash2 target tap is null", __FILE__, __LINE__);
        }
    }

    const uint32_t hidden = static_cast<uint32_t>(executor.config->hidden_size);
    const uint32_t concat_stride = static_cast<uint32_t>(executor.target_concat.dim(1));

    hipError_t err = shelf::kernel::launch_dflash2_feature_concat(
        target_taps, tap_count,
        hidden, rows, executor.target_concat.data<bf16_t>(), concat_stride, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 feature concat launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    const shelf::weights::MatrixWeight& fc = executor.weights->fc;
    Status st = executor_linear(executor, fc, executor.target_concat.data<bf16_t>(),
                               concat_stride, executor.target_fc.data<bf16_t>(),
                               static_cast<uint32_t>(executor.target_fc.dim(1)), rows, "fc",
                               stream);
    if (!st.ok()) return st;

    err = shelf::kernel::launch_dflash2_rmsnorm_direct_bf16(
        executor.target_fc.data<bf16_t>(), executor.weights->hidden_norm_weight.data<bf16_t>(),
        executor.target_feature.data<bf16_t>(), rows, hidden, hidden,
        executor.config->rms_norm_eps, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 hidden norm launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status dflash2_grouped_conv_prepare(
    DFlash2Executor& executor,
    const bf16_t* hidden,
    const DFlash2LayerWeights& layer,
    bool attention_conv,
    uint32_t rows,
    bf16_t* output,
    hipStream_t stream) {
    return grouped_conv_prepare_rows(executor, hidden, layer, attention_conv, rows, output,
                                     nullptr, stream);
}

Status dflash2_grouped_conv_finish(
    DFlash2Executor& executor,
    const bf16_t* hidden,
    const DFlash2LayerWeights& layer,
    bool attention_conv,
    uint32_t rows,
    bf16_t* output,
    hipStream_t stream) {
    return grouped_conv_finish_rows(executor, hidden, layer, attention_conv, rows, output,
                                    nullptr, stream);
}

namespace {

Status layer_rmsnorm_direct(
    const bf16_t* input,
    const gpu::Tensor& weight,
    bf16_t* output,
    uint32_t rows,
    uint32_t features,
    uint32_t group_size,
    float eps,
    const char* tag,
    hipStream_t stream) {
    const hipError_t err = shelf::kernel::launch_dflash2_rmsnorm_direct_bf16(
        input, weight.data<bf16_t>(), output, rows, features, group_size, eps, stream);
    if (err != hipSuccess) {
        return Status::hip_error((std::string("dflash2 ") + tag + " launch").c_str(),
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

bool is_exl3_fast_weight(const shelf::weights::MatrixWeight& w) noexcept {
    return w.encoding == shelf::weights::MatrixEncoding::Exl3 &&
           w.quant_spec == shelf::quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
           w.k_padded == w.cols && (w.cols % 128u) == 0u && (w.rows % 128u) == 0u &&
           w.codes.ndim() != 0u && w.exl3_suh.ndim() != 0u && w.exl3_svh.ndim() != 0u;
}

bool is_fp8_fast_weight(const shelf::weights::MatrixWeight& w) noexcept {
    return w.encoding == shelf::weights::MatrixEncoding::Fp8Finegrained &&
           w.preshuffled && w.weight_scale_group == 128u &&
           w.k_padded >= w.cols && (w.k_padded % 128u) == 0u &&
           (w.rows % 16u) == 0u && w.codes.ndim() != 0u && w.scales.ndim() != 0u;
}

bool is_srd_fast_weight(const shelf::weights::MatrixWeight& w) noexcept {
    return w.encoding == shelf::weights::MatrixEncoding::Srd &&
           w.k_padded == w.cols && (w.cols % 32u) == 0u &&
           w.scales.ndim() != 0u && w.srd_tp_biased.ndim() != 0u &&
           (w.codes.ndim() != 0u || w.srd_dense_codes.ndim() != 0u);
}

Status layer_attention_tail(
    DFlash2Executor& executor,
    const DFlash2LayerWeights& layer,
    const bf16_t* hidden_in,
    uint32_t block_rows,
    const uint32_t* row_has_prev,
    bf16_t* output,
    hipStream_t stream,
    const bf16_t* next_norm_weight = nullptr,
    bf16_t* next_norm_out = nullptr) {
    const DFlash2Config& config = *executor.config;
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t q_features = static_cast<uint32_t>(config.attention_q_rows());
    const uint32_t intermediate = static_cast<uint32_t>(config.intermediate_size);
    const uint32_t conv_group = static_cast<uint32_t>(config.conv_group_size);
    const float eps = config.rms_norm_eps;

    Status st = executor_linear(executor, layer.attn_o_proj,
                               executor.attention_context.data<bf16_t>(), q_features,
                               executor.attention_o.data<bf16_t>(), hidden, block_rows,
                               "o_proj", stream);
    if (!st.ok()) return st;
    if (executor.tp_ar.my_inbox != nullptr) {
        shelf::kernel::Tp2WideArArgs ar{};
        ar.self_rank = executor.tp_ar.self_rank;
        ar.rows = block_rows;
        ar.hidden = hidden;
        ar.stride = hidden;
        ar.max_rows = executor.tp_ar.max_rows;
        ar.my_inbox = executor.tp_ar.my_inbox;
        ar.peer_inbox = executor.tp_ar.peer_inbox;
        ar.my_flags = executor.tp_ar.my_flags;
        ar.peer_flags = executor.tp_ar.peer_flags;
        ar.my_seq = executor.tp_ar.my_seq;
        ar.aborted = executor.tp_ar.aborted;
        ar.data = executor.attention_o.data<bf16_t>();
        const hipError_t ar_err = shelf::kernel::launch_tp2_wide_ar_bf16(ar, stream);
        if (ar_err != hipSuccess) {
            return Status::hip_error("dflash2 tp2 o_proj allreduce",
                                     hipGetErrorString(ar_err), __FILE__, __LINE__);
        }
    }

    hipError_t err = shelf::kernel::launch_dflash2_conv_finish_residual_rmsnorm_bf16(
        executor.attention_o.data<bf16_t>(), executor.conv_dynamic.data<bf16_t>(),
        layer.attention_conv_base_kernel.data<bf16_t>(), hidden_in,
        executor.attention_residual.data<bf16_t>(),
        layer.post_attention_layernorm_weight.data<bf16_t>(),
        executor.post_attention_norm.data<bf16_t>(),
        block_rows, hidden, conv_group, eps, row_has_prev, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 attention conv residual norm launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }

    st = grouped_conv_prepare_rows(executor, executor.post_attention_norm.data<bf16_t>(),
                                   layer, false, block_rows,
                                   executor.mlp_prepared.data<bf16_t>(), row_has_prev, stream);
    if (!st.ok()) return st;

    const bf16_t* mlp_prepared = executor.mlp_prepared.data<bf16_t>();
    bool mlp_down_done = false;
    if (is_fp8_fast_weight(layer.mlp_gate_proj) && is_fp8_fast_weight(layer.mlp_up_proj) &&
        layer.mlp_gate_proj.rows == layer.mlp_up_proj.rows &&
        layer.mlp_gate_proj.cols == layer.mlp_up_proj.cols &&
        layer.mlp_gate_proj.k_padded == layer.mlp_up_proj.k_padded) {
        st = shelf::execution::quantized_linear_fp8_gate_up_swiglu(
            layer.mlp_gate_proj, layer.mlp_up_proj, mlp_prepared, hidden,
            executor.mlp_swiglu.data<bf16_t>(), intermediate, block_rows,
            executor.linear_workspace, stream);
        if (!st.ok()) return st;
    } else if (is_exl3_fast_weight(layer.mlp_gate_proj) && is_exl3_fast_weight(layer.mlp_up_proj) &&
               layer.mlp_gate_proj.cols == layer.mlp_up_proj.cols) {
        const shelf::weights::MatrixWeight* ws[2] = {&layer.mlp_gate_proj, &layer.mlp_up_proj};
        bf16_t* outs[2] = {executor.mlp_gate.data<bf16_t>(), executor.mlp_up.data<bf16_t>()};
        const uint32_t strides[2] = {intermediate, intermediate};
        st = shelf::execution::quantized_linear_exl3_multi(
            ws, outs, strides, 2u, mlp_prepared, hidden, block_rows, executor.linear_workspace, stream);
        if (!st.ok()) return st;
        if (is_exl3_fast_weight(layer.mlp_down_proj) && (intermediate % 4u) == 0u) {
            st = shelf::execution::quantized_linear_exl3_swiglu_down(
                layer.mlp_down_proj, executor.mlp_gate.data<bf16_t>(), intermediate,
                executor.mlp_up.data<bf16_t>(), intermediate, executor.mlp_down.data<bf16_t>(),
                hidden, block_rows, executor.linear_workspace, stream);
            if (!st.ok()) return st;
            mlp_down_done = true;
        } else {
            err = shelf::kernel::launch_dflash2_swiglu_bf16(
                executor.mlp_gate.data<bf16_t>(), intermediate, executor.mlp_up.data<bf16_t>(),
                intermediate, executor.mlp_swiglu.data<bf16_t>(), intermediate, block_rows,
                intermediate, stream);
            if (err != hipSuccess) {
                return Status::hip_error("dflash2 mlp swiglu launch", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
    } else if (is_srd_fast_weight(layer.mlp_gate_proj) && is_srd_fast_weight(layer.mlp_up_proj) &&
               layer.mlp_gate_proj.cols == layer.mlp_up_proj.cols) {
        const std::size_t layer_idx = static_cast<std::size_t>(&layer - executor.weights->layers.data());
        const bool shared_gu = layer_idx < executor.srd_shared_gu_su.size() &&
                               executor.srd_shared_gu_su[layer_idx] != 0u;
        const shelf::weights::MatrixWeight* ws[2] = {&layer.mlp_gate_proj, &layer.mlp_up_proj};
        bf16_t* outs[2] = {executor.mlp_gate.data<bf16_t>(), executor.mlp_up.data<bf16_t>()};
        const uint32_t strides[2] = {intermediate, intermediate};
        st = shelf::execution::quantized_linear_srd_multi(
            ws, outs, strides, 2u, shared_gu, mlp_prepared, hidden, block_rows,
            executor.linear_workspace, stream);
        if (!st.ok()) return st;
        if (is_srd_fast_weight(layer.mlp_down_proj) && (intermediate % 8u) == 0u) {
            st = shelf::execution::quantized_linear_srd_swiglu_down(
                layer.mlp_down_proj, executor.mlp_gate.data<bf16_t>(), intermediate,
                executor.mlp_up.data<bf16_t>(), intermediate, executor.mlp_down.data<bf16_t>(),
                hidden, block_rows, executor.linear_workspace, stream);
            if (!st.ok()) return st;
            mlp_down_done = true;
        } else {
            err = shelf::kernel::launch_dflash2_swiglu_bf16(
                executor.mlp_gate.data<bf16_t>(), intermediate, executor.mlp_up.data<bf16_t>(),
                intermediate, executor.mlp_swiglu.data<bf16_t>(), intermediate, block_rows,
                intermediate, stream);
            if (err != hipSuccess) {
                return Status::hip_error("dflash2 mlp swiglu launch", hipGetErrorString(err),
                                         __FILE__, __LINE__);
            }
        }
    } else {
        st = executor_linear(executor, layer.mlp_gate_proj, mlp_prepared, hidden,
                             executor.mlp_gate.data<bf16_t>(), intermediate, block_rows,
                             "mlp_gate", stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.mlp_up_proj, mlp_prepared, hidden,
                             executor.mlp_up.data<bf16_t>(), intermediate, block_rows, "mlp_up",
                             stream);
        if (!st.ok()) return st;
        err = shelf::kernel::launch_dflash2_swiglu_bf16(
            executor.mlp_gate.data<bf16_t>(), intermediate, executor.mlp_up.data<bf16_t>(),
            intermediate, executor.mlp_swiglu.data<bf16_t>(), intermediate, block_rows,
            intermediate, stream);
        if (err != hipSuccess) {
            return Status::hip_error("dflash2 mlp swiglu launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }

    if (!mlp_down_done) {
        st = executor_linear(executor, layer.mlp_down_proj, executor.mlp_swiglu.data<bf16_t>(),
                            intermediate, executor.mlp_down.data<bf16_t>(), hidden, block_rows,
                            "mlp_down", stream);
        if (!st.ok()) return st;
    }
    if (executor.tp_ar.my_inbox != nullptr) {
        shelf::kernel::Tp2WideArArgs ar{};
        ar.self_rank = executor.tp_ar.self_rank;
        ar.rows = block_rows;
        ar.hidden = hidden;
        ar.stride = hidden;
        ar.max_rows = executor.tp_ar.max_rows;
        ar.my_inbox = executor.tp_ar.my_inbox;
        ar.peer_inbox = executor.tp_ar.peer_inbox;
        ar.my_flags = executor.tp_ar.my_flags;
        ar.peer_flags = executor.tp_ar.peer_flags;
        ar.my_seq = executor.tp_ar.my_seq;
        ar.aborted = executor.tp_ar.aborted;
        ar.data = executor.mlp_down.data<bf16_t>();
        const hipError_t ar_err = shelf::kernel::launch_tp2_wide_ar_bf16(ar, stream);
        if (ar_err != hipSuccess) {
            return Status::hip_error("dflash2 tp2 mlp_down allreduce",
                                     hipGetErrorString(ar_err), __FILE__, __LINE__);
        }
    }

    err = shelf::kernel::launch_dflash2_conv_finish_residual_rmsnorm_bf16(
        executor.mlp_down.data<bf16_t>(), executor.conv_dynamic.data<bf16_t>(),
        layer.mlp_conv_base_kernel.data<bf16_t>(),
        executor.attention_residual.data<bf16_t>(), output,
        next_norm_weight, next_norm_out,
        block_rows, hidden, conv_group, eps, row_has_prev, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 mlp conv residual launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

Status dflash2_context_append(
    DFlash2Executor& executor,
    DFlash2ContextState& state,
    const bf16_t* target_feature,
    uint32_t rows,
    uint32_t position_start,
    hipStream_t stream) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (!state.initialized) {
        return Status::invalid_state("dflash2 context state not initialized", __FILE__,
                                     __LINE__);
    }
    if (target_feature == nullptr) {
        return Status::invalid_argument("dflash2 context feature is null", __FILE__, __LINE__);
    }
    if (executor.config == nullptr || executor.weights == nullptr) {
        return Status::invalid_state("dflash2 executor has no weights", __FILE__, __LINE__);
    }
    if (state.num_layers != executor.config->num_hidden_layers ||
        state.kv_features != executor.config->attention_kv_rows() ||
        state.capacity != executor.config->ring_capacity()) {
        return Status::invalid_argument("dflash2 context state contract mismatch", __FILE__,
                                        __LINE__);
    }
    if (position_start != state.next_position) {
        return Status::invalid_argument("dflash2 context append is not contiguous", __FILE__,
                                        __LINE__);
    }
    if (rows == 0u) {
        return Status::make_ok();
    }

    const DFlash2Config& config = *executor.config;
    const uint32_t capacity = state.capacity;
    const uint32_t window = static_cast<uint32_t>(config.sliding_window);
    const uint32_t effective_rows = std::min(rows, window);
    const uint32_t skip = rows - effective_rows;
    if (effective_rows > executor.max_context_rows) {
        return Status::invalid_argument("dflash2 context append exceeds max_context_rows",
                                        __FILE__, __LINE__);
    }

    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t kv_features = state.kv_features;
    const uint32_t head_dim = static_cast<uint32_t>(config.head_dim);
    const bf16_t* feature = target_feature + static_cast<std::size_t>(skip) * hidden;
    const uint32_t effective_position = position_start + skip;
    const std::size_t layer_stride =
        static_cast<std::size_t>(capacity) * kv_features;
    bf16_t* k_ring = state.k_ring.data<bf16_t>();
    bf16_t* v_ring = state.v_ring.data<bf16_t>();


    bool all_kv_fp8 = state.num_layers != 0u;
    uint32_t kv_k_padded = 0u;
    for (uint32_t li = 0; li < state.num_layers; ++li) {
        const DFlash2LayerWeights& layer = executor.weights->layers[li];
        if (!is_fp8_fast_weight(layer.attn_k_proj) || !is_fp8_fast_weight(layer.attn_v_proj) ||
            layer.attn_k_proj.k_padded != layer.attn_v_proj.k_padded) {
            all_kv_fp8 = false;
            break;
        }
        if (li == 0u) kv_k_padded = layer.attn_k_proj.k_padded;
        else if (layer.attn_k_proj.k_padded != kv_k_padded) {
            all_kv_fp8 = false;
            break;
        }
    }
    if (all_kv_fp8) {
        Status qst = shelf::execution::quantized_linear_fp8_quantize(
            feature, hidden, hidden, kv_k_padded, effective_rows, executor.linear_workspace, stream);
        if (!qst.ok()) return qst;
    }

    const uint32_t kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    const double* inv_freq = executor.rope_inv_freq.ndim() != 0u
        ? executor.rope_inv_freq.data<double>() : nullptr;

    for (uint32_t li = 0; li < state.num_layers; ++li) {
        const DFlash2LayerWeights& layer = executor.weights->layers[li];
        Status st = Status::make_ok();
        if (all_kv_fp8) {
            st = shelf::execution::quantized_linear_fp8_qkv(
                nullptr, nullptr, 0u,
                layer.attn_k_proj, executor.k_ctx_raw.data<bf16_t>(), kv_features,
                layer.attn_v_proj, executor.v_ctx.data<bf16_t>(), kv_features,
                effective_rows, executor.linear_workspace, stream);
            if (!st.ok()) return st;
        } else if (effective_rows <= 64u && is_exl3_fast_weight(layer.attn_k_proj) &&
                   is_exl3_fast_weight(layer.attn_v_proj)) {
            const shelf::weights::MatrixWeight* ws[2] = {&layer.attn_k_proj, &layer.attn_v_proj};
            bf16_t* outs[2] = {executor.k_ctx_raw.data<bf16_t>(), executor.v_ctx.data<bf16_t>()};
            const uint32_t strides[2] = {kv_features, kv_features};
            st = shelf::execution::quantized_linear_exl3_multi(
                ws, outs, strides, 2u, feature, hidden, effective_rows,
                executor.linear_workspace, stream);
            if (!st.ok()) return st;
        } else if (is_srd_fast_weight(layer.attn_k_proj) &&
                   is_srd_fast_weight(layer.attn_v_proj)) {
            const bool shared_kv = li < executor.srd_shared_kv_su.size() &&
                                   executor.srd_shared_kv_su[li] != 0u;
            const shelf::weights::MatrixWeight* ws[2] = {&layer.attn_k_proj, &layer.attn_v_proj};
            bf16_t* outs[2] = {executor.k_ctx_raw.data<bf16_t>(), executor.v_ctx.data<bf16_t>()};
            const uint32_t strides[2] = {kv_features, kv_features};
            st = shelf::execution::quantized_linear_srd_multi(
                ws, outs, strides, 2u, shared_kv, feature, hidden, effective_rows,
                executor.linear_workspace, stream);
            if (!st.ok()) return st;
        } else {
            st = executor_linear(executor, layer.attn_k_proj, feature, hidden,
                                 executor.k_ctx_raw.data<bf16_t>(), kv_features,
                                 effective_rows, "k_ctx_proj", stream, false);
            if (!st.ok()) return st;
            st = executor_linear(executor, layer.attn_v_proj, feature, hidden,
                                 executor.v_ctx.data<bf16_t>(), kv_features, effective_rows,
                                 "v_ctx_proj", stream, false);
            if (!st.ok()) return st;
        }
        const hipError_t fused_err = shelf::kernel::launch_dflash2_k_norm_rope_ring_append_bf16(
            executor.k_ctx_raw.data<bf16_t>(), executor.v_ctx.data<bf16_t>(),
            layer.attn_k_norm_weight.data<bf16_t>(),
            k_ring + static_cast<std::size_t>(li) * layer_stride,
            v_ring + static_cast<std::size_t>(li) * layer_stride,
            effective_rows, kv_heads, head_dim, capacity, effective_position,
            config.rms_norm_eps, config.rope_theta, inv_freq, stream);
        if (fused_err != hipSuccess) {
            return Status::hip_error("dflash2 k_ctx norm rope ring append launch",
                                     hipGetErrorString(fused_err), __FILE__, __LINE__);
        }
    }

    const uint64_t new_length = static_cast<uint64_t>(state.length) + rows;
    state.length = static_cast<uint32_t>(std::min<uint64_t>(new_length, window));
    state.next_position = position_start + rows;
    return Status::make_ok();
}

Status dflash2_forward_layer_stateless(
    DFlash2Executor& executor,
    uint32_t layer_index,
    const bf16_t* hidden_in,
    const bf16_t* target_feature,
    uint32_t context_rows,
    uint32_t context_position_start,
    uint32_t block_position_start,
    uint32_t block_rows,
    bf16_t* output,
    hipStream_t stream) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (hidden_in == nullptr || target_feature == nullptr || output == nullptr) {
        return Status::invalid_argument("dflash2 layer buffers are null", __FILE__, __LINE__);
    }
    if (executor.weights == nullptr || executor.config == nullptr) {
        return Status::invalid_state("dflash2 executor has no weights", __FILE__, __LINE__);
    }
    if (layer_index >= executor.weights->layers.size()) {
        return Status::invalid_argument("dflash2 layer index out of range", __FILE__, __LINE__);
    }
    if (block_rows == 0u || block_rows > executor.max_rows ||
        block_rows > executor.config->block_size) {
        return Status::invalid_argument("dflash2 block rows out of range", __FILE__, __LINE__);
    }
    if (context_rows == 0u || context_rows > executor.max_context_rows) {
        return Status::invalid_argument("dflash2 context rows out of range", __FILE__, __LINE__);
    }
    if (static_cast<uint64_t>(context_position_start) + context_rows !=
        static_cast<uint64_t>(block_position_start)) {
        return Status::invalid_argument(
            "dflash2 requires contiguous context and block positions", __FILE__, __LINE__);
    }

    const DFlash2LayerWeights& layer = executor.weights->layers[layer_index];
    const DFlash2Config& config = *executor.config;
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t q_features = static_cast<uint32_t>(config.attention_q_rows());
    const uint32_t kv_features = static_cast<uint32_t>(config.attention_kv_rows());
    const uint32_t head_dim = static_cast<uint32_t>(config.head_dim);
    const uint32_t q_heads = static_cast<uint32_t>(config.num_attention_heads);
    const uint32_t kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    const float eps = config.rms_norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    Status st = Status::make_ok();
    st = layer_rmsnorm_direct(
        hidden_in, layer.input_layernorm_weight, executor.layer_input_norm.data<bf16_t>(),
        block_rows, hidden, hidden, eps,
        "input norm", stream);
    if (!st.ok()) return st;

    st = dflash2_grouped_conv_prepare(executor, executor.layer_input_norm.data<bf16_t>(),
                                      layer, true, block_rows,
                                      executor.attention_prepared.data<bf16_t>(), stream);
    if (!st.ok()) return st;

    const bf16_t* attention_prepared = executor.attention_prepared.data<bf16_t>();


        st = executor_linear(executor, layer.attn_q_proj, attention_prepared, hidden,
                             executor.q_raw.data<bf16_t>(), q_features, block_rows, "q_proj",
                             stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_k_proj, target_feature, hidden,
                             executor.k_ctx_raw.data<bf16_t>(), kv_features, context_rows,
                             "k_ctx_proj", stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_v_proj, target_feature, hidden,
                             executor.v_ctx.data<bf16_t>(), kv_features, context_rows,
                             "v_ctx_proj", stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_k_proj, attention_prepared, hidden,
                             executor.k_noise_raw.data<bf16_t>(), kv_features, block_rows,
                             "k_noise_proj", stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_v_proj, attention_prepared, hidden,
                             executor.v_noise.data<bf16_t>(), kv_features, block_rows,
                             "v_noise_proj", stream);
        if (!st.ok()) return st;
    

    hipError_t err = hipSuccess;
    st = layer_rmsnorm_direct(executor.q_raw.data<bf16_t>(), layer.attn_q_norm_weight,
                              executor.q_norm.data<bf16_t>(), block_rows, q_features,
                              head_dim, eps, "q_norm", stream);
    if (!st.ok()) return st;
    st = layer_rmsnorm_direct(executor.k_ctx_raw.data<bf16_t>(), layer.attn_k_norm_weight,
                              executor.k_ctx_norm.data<bf16_t>(), context_rows, kv_features,
                              head_dim, eps, "k_ctx_norm", stream);
    if (!st.ok()) return st;
    st = layer_rmsnorm_direct(executor.k_noise_raw.data<bf16_t>(), layer.attn_k_norm_weight,
                              executor.k_noise_norm.data<bf16_t>(), block_rows, kv_features,
                              head_dim, eps, "k_noise_norm", stream);
    if (!st.ok()) return st;

    err = shelf::kernel::launch_dflash2_rope_bf16(
        executor.q_norm.data<bf16_t>(), q_features, executor.q_rope.data<bf16_t>(),
        q_features, block_rows, q_features, head_dim, block_position_start,
        config.rope_theta, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 q rope launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    err = shelf::kernel::launch_dflash2_rope_bf16(
        executor.k_ctx_norm.data<bf16_t>(), kv_features, executor.k_ctx_rope.data<bf16_t>(),
        kv_features, context_rows, kv_features, head_dim, context_position_start,
        config.rope_theta, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 k_ctx rope launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    err = shelf::kernel::launch_dflash2_rope_bf16(
        executor.k_noise_norm.data<bf16_t>(), kv_features,
        executor.k_noise_rope.data<bf16_t>(), kv_features, block_rows, kv_features, head_dim,
        block_position_start, config.rope_theta, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 k_noise rope launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    err = shelf::kernel::launch_dflash2_attention_bf16(
        executor.q_rope.data<bf16_t>(), q_features, executor.k_ctx_rope.data<bf16_t>(),
        executor.v_ctx.data<bf16_t>(), context_rows, kv_features,
        executor.k_noise_rope.data<bf16_t>(), executor.v_noise.data<bf16_t>(), block_rows,
        kv_features, executor.attention_context.data<bf16_t>(), q_features, q_heads, kv_heads,
        head_dim, context_position_start, block_position_start,
        static_cast<uint32_t>(config.sliding_window), scale, stream, config.is_causal);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 attention launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }

    return layer_attention_tail(executor, layer, hidden_in, block_rows, nullptr, output,
                                stream);
}

Status dflash2_forward_backbone_stateless(
    DFlash2Executor& executor,
    const bf16_t* noise_embedding,
    const bf16_t* target_feature,
    uint32_t context_rows,
    uint32_t context_position_start,
    uint32_t block_position_start,
    uint32_t block_rows,
    bf16_t* output,
    hipStream_t stream) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (noise_embedding == nullptr || target_feature == nullptr || output == nullptr) {
        return Status::invalid_argument("dflash2 backbone buffers are null", __FILE__, __LINE__);
    }
    if (executor.weights == nullptr || executor.config == nullptr) {
        return Status::invalid_state("dflash2 executor has no weights", __FILE__, __LINE__);
    }
    const uint32_t layers = static_cast<uint32_t>(executor.weights->layers.size());
    if (layers == 0u || layers != executor.config->num_hidden_layers) {
        return Status::invalid_state("dflash2 backbone layer count mismatch", __FILE__,
                                     __LINE__);
    }
    if (block_rows == 0u || block_rows > executor.max_rows) {
        return Status::invalid_argument("dflash2 backbone block rows out of range", __FILE__,
                                        __LINE__);
    }
    if (block_rows > executor.config->block_size) {
        return Status::invalid_argument("dflash2 backbone block rows exceed block_size",
                                        __FILE__, __LINE__);
    }
    if (context_rows == 0u || context_rows > executor.max_context_rows) {
        return Status::invalid_argument("dflash2 backbone context rows out of range", __FILE__,
                                        __LINE__);
    }
    if (static_cast<uint64_t>(context_position_start) + context_rows !=
        static_cast<uint64_t>(block_position_start)) {
        return Status::invalid_argument(
            "dflash2 requires contiguous context and block positions", __FILE__, __LINE__);
    }

    bf16_t* hidden_a = executor.backbone_hidden_a.data<bf16_t>();
    bf16_t* hidden_b = executor.backbone_hidden_b.data<bf16_t>();
    const bf16_t* src = noise_embedding;
    for (uint32_t li = 0; li < layers; ++li) {
        bf16_t* dst = (li % 2u == 0u) ? hidden_a : hidden_b;
        const Status st = dflash2_forward_layer_stateless(
            executor, li, src, target_feature, context_rows, context_position_start,
            block_position_start, block_rows, dst, stream);
        if (!st.ok()) return st;
        src = dst;
    }

    const uint32_t hidden = static_cast<uint32_t>(executor.config->hidden_size);
    const hipError_t err = shelf::kernel::launch_dflash2_rmsnorm_direct_bf16(
        src, executor.weights->final_norm_weight.data<bf16_t>(), output, block_rows, hidden,
        hidden, executor.config->rms_norm_eps, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 final norm launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

namespace {

Status lm_head_validate(
    const DFlash2Executor& executor,
    const shelf::weights::MatrixWeight& weight,
    uint32_t rows) {
    const DFlash2Config& config = *executor.config;
    const bool bf16 = weight.encoding == shelf::weights::MatrixEncoding::Bf16;
    const bool fp8 = weight.encoding == shelf::weights::MatrixEncoding::Fp8Finegrained;
    const bool exl3 = weight.encoding == shelf::weights::MatrixEncoding::Exl3;
    const bool int8_w32 = weight.encoding == shelf::weights::MatrixEncoding::Int8W32;
    if (!bf16 && !fp8 && !exl3 && !int8_w32) {
        return Status::unsupported("dflash2 target lm_head encoding unsupported", __FILE__,
                                   __LINE__);
    }
    const uint32_t expected_rows =
        executor.lm_head_rows != 0u ? executor.lm_head_rows : executor.local_vocab;
    if (weight.rows != expected_rows || weight.cols != config.hidden_size) {
        return Status::invalid_argument("dflash2 target lm_head shape mismatch", __FILE__,
                                        __LINE__);
    }
    if (bf16) {
        if (weight.bf16.ndim() == 0) {
            return Status::invalid_argument("dflash2 target lm_head payload missing", __FILE__,
                                            __LINE__);
        }
    } else if (int8_w32) {
        if (weight.k_padded != weight.cols || (weight.cols % 128u) != 0u ||
            weight.codes.ndim() == 0 || weight.scales.ndim() == 0) {
            return Status::invalid_argument("dflash2 target lm_head int8 w32 layout invalid",
                                            __FILE__, __LINE__);
        }
    } else if (fp8) {
        if (!weight.preshuffled ||
            !quantization::weight_scale_group_is_default(weight.weight_scale_group, quantization::QuantKernelKind::LinearFp8Finegrained) ||
            (weight.k_padded % 128u) != 0u || weight.codes.ndim() == 0 ||
            weight.scales.ndim() == 0) {
            return Status::invalid_argument("dflash2 target lm_head layout invalid", __FILE__,
                                            __LINE__);
        }
    } else {
        if (weight.preshuffled || weight.codes.ndim() == 0 ||
            weight.exl3_suh.ndim() == 0 || weight.exl3_svh.ndim() == 0 ||
            (weight.k_padded % 128u) != 0u || (weight.rows % 128u) != 0u ||
            (!weight.exl3_rate_blocks.ndim() && weight.exl3_ka < 1u) || weight.exl3_ka > 8u ||
            (weight.exl3_half && (weight.exl3_ka < 2u || weight.exl3_ka > 4u))) {
            return Status::invalid_argument("dflash2 target lm_head exl3 layout invalid",
                                            __FILE__, __LINE__);
        }
        if (weight.quant_spec != quantization::QuantSpecId::EXL3_MUL24_INT8_V1) {
            return Status::unsupported("dflash2 target lm_head exl3 format unsupported",
                                       __FILE__, __LINE__);
        }
        if (weight.quant_spec == quantization::QuantSpecId::EXL3_MUL24_INT8_V1 &&
            (weight.k_padded != weight.cols ||
             executor.exl3_lm_head_accum.ndim() == 0)) {
            return Status::invalid_argument("dflash2 target lm_head exl3 int8 layout invalid",
                                            __FILE__, __LINE__);
        }
    }
    if (rows == 0u || rows > executor.max_rows) {
        return Status::invalid_argument("dflash2 logits rows out of range", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status lm_head_quantize(
    DFlash2Executor& executor,
    const shelf::weights::MatrixWeight& weight,
    const bf16_t* hidden,
    uint32_t rows,
    hipStream_t stream) {
    if (weight.encoding == shelf::weights::MatrixEncoding::Bf16 ||
        weight.encoding == shelf::weights::MatrixEncoding::Exl3) {
        return Status::make_ok();
    }
    const auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(
        weight.k_padded, executor.max_rows);
    if (layout.k_padded != weight.k_padded) {
        return Status::invalid_state("dflash2 lm_head activation k mismatch", __FILE__,
                                     __LINE__);
    }
    if (layout.codes_bytes() > static_cast<uint64_t>(executor.activation_codes.dim(0)) ||
        layout.scales_bytes() >
            static_cast<uint64_t>(executor.activation_scales.dim(0)) * sizeof(float)) {
        return Status::invalid_state("dflash2 activation workspace too small", __FILE__,
                                     __LINE__);
    }
    const hipError_t err = shelf::kernel::launch_activation_quantize_fp8_finegrained(
        hidden, reinterpret_cast<uint8_t*>(executor.activation_codes.data<int8_t>()),
        executor.activation_scales.data<float>(), rows, weight.cols, weight.k_padded,
        weight.cols, layout.code_row_stride_bytes, layout.scale_row_stride_bytes, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 lm_head activation quantize launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

bool use_head_screen(const DFlash2Executor& executor, uint32_t rows, uint32_t vocab, uint32_t hidden) {
    if (executor.head_screen_codes_ptr == nullptr ||
        executor.head_screen_scales_ptr == nullptr ||
        executor.head_screen_mode == shelf::kernel::HeadScreenMode::Off ||
        rows == 0u || rows > shelf::kernel::kHeadScreenMaxRows) {
        return false;
    }
    const std::size_t accum_bytes = executor.exl3_lm_head_accum.ndim() != 0u
        ? executor.exl3_lm_head_accum.allocation_bytes()
        : 0u;
    const uint32_t hot = std::min(executor.head_screen_hot, vocab / 128u);
    const auto required = shelf::kernel::head_screen_scratch_bytes(rows, vocab, hidden, hot);
    return required != 0u && accum_bytes >= required;
}

Status lm_head_gemm(
    DFlash2Executor& executor,
    const shelf::weights::MatrixWeight& weight,
    const bf16_t* hidden,
    uint32_t rows,
    float* logits,
    uint32_t logits_row_stride,
    hipStream_t stream, bool proposal = false) {
    if (weight.encoding == shelf::weights::MatrixEncoding::Int8W32) {
        const hipError_t err = shelf::kernel::launch_lm_head_int8_w32(
            hidden, weight.cols, weight.codes.data<uint8_t>(),
            weight.scales.data<shelf::fp16_t>(), logits, logits_row_stride, rows, weight.rows,
            weight.cols, stream);
        if (err != hipSuccess) {
            return Status::hip_error("dflash2 target lm_head int8 w32 launch",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    if (weight.encoding == shelf::weights::MatrixEncoding::Exl3) {
        if (weight.quant_spec == quantization::QuantSpecId::EXL3_MUL24_INT8_V1) {
            const auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(
                weight.k_padded, executor.max_rows);
            auto* codes = executor.activation_codes.data<int8_t>();
            auto* scales = executor.activation_scales.data<float>();
            auto* accum = executor.exl3_lm_head_accum.data<float>();
            hipError_t err = shelf::kernel::launch_exl3_mul24_rotate_quantize(
                hidden, weight.cols, weight.exl3_suh.data<uint16_t>(), codes, scales, rows,
                weight.cols, layout.code_row_stride_bytes, layout.scale_row_stride_bytes, stream);
            if (err == hipSuccess && proposal && !executor.need_proposal_normalizers &&
                use_head_screen(executor, rows, weight.rows, weight.cols)) {
                const uint32_t hot = std::min(executor.head_screen_hot, weight.rows / 128u);
                shelf::kernel::HeadScreenArgs args{
                    executor.head_screen_codes_ptr,
                    executor.head_screen_scales_ptr,
                    weight.codes.data<uint16_t>(),
                    weight.exl3_svh.data<uint16_t>(),
                    codes,
                    scales,
                    logits,
                    accum,
                    rows,
                    weight.rows,
                    weight.cols,
                    layout.code_row_stride_bytes,
                    layout.scale_row_stride_bytes / 4u,
                    logits_row_stride,
                    hot,
                    executor.head_screen_mode,
                    false};
                err = shelf::kernel::launch_head_screen_exl3_mul24(args, stream);
                if (err != hipSuccess)
                    return Status::hip_error("drafter head screen", hipGetErrorString(err), __FILE__, __LINE__);
                return Status::make_ok();
            }
            if (err == hipSuccess) {
                err = shelf::kernel::launch_exl3_mul24_gemm(
                    codes, scales, layout.code_row_stride_bytes, layout.scale_row_stride_bytes,
                    weight.codes.data<uint16_t>(), weight.exl3_ka, accum, rows, weight.rows,
                    weight.cols, 1u, stream, nullptr, weight.exl3_half,
                weight.exl3_rate_blocks.ndim() ? weight.exl3_rate_blocks.data<::shelf::quantization::exl3::RateBlock>() : nullptr);
            }
            if (err == hipSuccess) {
                err = shelf::kernel::launch_exl3_mul24_rotate_out(
                    accum, weight.exl3_svh.data<uint16_t>(), logits,
                    shelf::kernel::Exl3OutputDType::F32, rows, weight.rows,
                    logits_row_stride, 1u, stream);
            }
            if (err != hipSuccess) {
                return Status::hip_error("dflash2 target lm_head exl3 int8 launch",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
            return Status::make_ok();
        }
        return Status::unsupported("dflash2 target lm_head exl3 format unsupported", __FILE__, __LINE__);
    }
    if (weight.encoding == shelf::weights::MatrixEncoding::Bf16) {
        const auto config =
            select_bf16_gemm(weight, rows, weight.cols, weight.bf16.data<void>(), hidden,
                             true);
        if (!config) {
            return Status::unsupported("dflash2 target lm_head has no bf16 gemm geometry",
                                       __FILE__, __LINE__);
        }
        const hipError_t err = shelf::kernel::launch_gemm_bf16(
            *config, weight.bf16.data<bf16_t>(), hidden, logits,
            shelf::kernel::Bf16GemmOutputDType::F32, rows, weight.rows, weight.cols, weight.cols,
            logits_row_stride, stream);
        if (err != hipSuccess) {
            return Status::hip_error("dflash2 target lm_head bf16 gemm launch",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    const auto layout = shelf::runtime::Int8ActivationWorkspaceLayout::make(
        weight.k_padded, executor.max_rows);
    const int8_t* acodes = executor.activation_codes.data<int8_t>();
    const float* ascales = executor.activation_scales.data<float>();
    if (weight.encoding == shelf::weights::MatrixEncoding::Fp8Finegrained) {
        const shelf::execution::Fp8FinegrainedGemmSelectorInput lin{
            rows, weight.rows, weight.cols, weight.k_padded};
        const auto config = shelf::execution::select_fp8_finegrained_gemm_config(lin);
        if (!config) {
            return Status::unsupported("dflash2 target lm_head has no fp8 gemm geometry",
                                       __FILE__, __LINE__);
        }
        const hipError_t err = shelf::kernel::launch_gemm_fp8_finegrained_w8a8_wmma_auto(
            *config, weight.codes.data<uint8_t>(), weight.scales.data<float>(), acodes,
            ascales, logits, shelf::kernel::Fp8FinegrainedGemmOutputDType::F32, rows, weight.rows,
            weight.k_padded, weight.storage_scale_stride_bytes,
            layout.code_row_stride_bytes, layout.scale_row_stride_bytes, logits_row_stride,
            stream);
        if (err != hipSuccess) {
            return Status::hip_error("dflash2 target lm_head fp8 gemm launch",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        return Status::make_ok();
    }
    (void)acodes;
    (void)ascales;
    (void)layout;
    return Status::unsupported("dflash2 target lm_head encoding unsupported", __FILE__,
                               __LINE__);
}

Status draft_topk(DFlash2Executor& executor, uint32_t rows, hipStream_t stream) {
    const uint32_t vocab = executor.local_vocab;
    const uint32_t stride = executor.lm_head_rows != 0u ? executor.lm_head_rows : vocab;
    const uint32_t top_k = executor.config->selector_top_k;
    const auto vocab_offset = static_cast<int32_t>(executor.vocab_offset);
    const float* logits = executor.proposal_logits.data<float>();
    hipError_t err;
    const bool use_reference =
        topk_reference_enabled() || top_k != shelf::kernel::kDflash2TopKMaxK;
    if (use_reference) {
        err = shelf::kernel::launch_dflash2_topk_f32(
            logits, rows, vocab, stride, top_k,
            executor.proposal_topk_ids.data<int32_t>(),
            executor.proposal_topk_logits.data<float>(),
            executor.topk_scratch_ids.data<int32_t>(),
            executor.topk_scratch_logits.data<float>(), vocab_offset, stream);
    } else {
        err = shelf::kernel::launch_dflash2_topk_f32_optimized(
            logits, rows, vocab, stride, top_k,
            executor.proposal_topk_ids.data<int32_t>(),
            executor.proposal_topk_logits.data<float>(),
            executor.topk_scratch_ids.data<int32_t>(),
            executor.topk_scratch_logits.data<float>(), vocab_offset, topk_plan(), stream);
    }
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 topk launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    return Status::make_ok();
}

Status lm_head_logits(
    DFlash2Executor& executor,
    const shelf::weights::MatrixWeight& weight,
    const bf16_t* hidden,
    uint32_t rows,
    float* logits,
    uint32_t logits_row_stride,
    hipStream_t stream, bool proposal = false) {
    Status st = lm_head_validate(executor, weight, rows);
    if (!st.ok())
        return st;
    st = lm_head_quantize(executor, weight, hidden, rows, stream);
    if (!st.ok())
        return st;
    st = lm_head_gemm(executor, weight, hidden, rows, logits, logits_row_stride, stream, proposal);
    if (!st.ok())
        return st;
    const float mult = executor.output_multiplier;
    const float cap = executor.selector_softcap_after_correction
        ? 0.0f
        : executor.final_logit_softcapping;
    if (mult != 1.0f || cap > 0.0f) {
        const hipError_t serr = shelf::kernel::launch_scale_f32(
            logits, logits_row_stride, logits, logits_row_stride,
            rows, weight.rows, mult, stream, cap);
        if (serr != hipSuccess) {
            return Status::hip_error("dflash2 target lm_head scale/softcap launch",
                                     hipGetErrorString(serr), __FILE__, __LINE__);
        }
    }
    return Status::make_ok();
}

}  // namespace


Status dflash2_compute_target_logits(
    DFlash2Executor& executor,
    const bf16_t* hidden,
    uint32_t rows,
    float* logits,
    uint32_t logits_row_stride,
    hipStream_t stream) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (hidden == nullptr || logits == nullptr) {
        return Status::invalid_argument("dflash2 logits buffers are null", __FILE__, __LINE__);
    }
    if (executor.config == nullptr || executor.target_lm_head == nullptr) {
        return Status::invalid_state("dflash2 executor has no target lm_head", __FILE__,
                                     __LINE__);
    }
    if (rows == 0u || rows > executor.draft_rows) {
        return Status::invalid_argument("dflash2 logits rows out of range", __FILE__,
                                        __LINE__);
    }
    return lm_head_logits(executor, *executor.target_lm_head, hidden, rows, logits,
                          logits_row_stride, stream);
}

Status dflash2_run_candidate_selector(
    DFlash2Executor& executor,
    const bf16_t* hidden_proj,
    const int32_t* topk_ids,
    const float* topk_logits,
    uint32_t draft_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    hipStream_t stream,
    const shelf::kernel::DFlash2SelectorSamplingParams* sampling) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (hidden_proj == nullptr || topk_ids == nullptr || topk_logits == nullptr ||
        output_draft_tokens == nullptr) {
        return Status::invalid_argument("dflash2 selector buffers are null", __FILE__,
                                        __LINE__);
    }
    if (executor.weights == nullptr || executor.config == nullptr) {
        return Status::invalid_state("dflash2 executor has no weights", __FILE__, __LINE__);
    }
    if (draft_rows == 0u || draft_rows > executor.draft_rows) {
        return Status::invalid_argument("dflash2 selector draft rows out of range", __FILE__,
                                        __LINE__);
    }
    if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= executor.config->vocab_size) {
        return Status::invalid_argument("dflash2 selector anchor token out of range", __FILE__,
                                        __LINE__);
    }
    shelf::kernel::DFlash2CandidateSelectorArgs args;
    args.hidden_proj = hidden_proj;
    args.topk_ids = topk_ids;
    args.topk_logits = topk_logits;
    bind_dflash2_selector_codebooks(executor.weights->selector, args);
    args.anchor_token = anchor_token;
    args.output_tokens = output_draft_tokens;
    args.draft_rows = draft_rows;
    args.rank = executor.config->selector_rank;
    args.top_k = executor.config->selector_top_k;
    args.vocab_size = executor.config->vocab_size;
    if (sampling != nullptr) {
        args.sampling = *sampling;
    }
    const hipError_t err =
        shelf::kernel::launch_dflash2_candidate_selector(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 candidate selector launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

namespace {

Status run_adaptive_tree_builder(
    DFlash2Executor& executor,
    const bf16_t* hidden_proj,
    const int32_t* topk_ids,
    const float* topk_logits,
    uint32_t draft_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    const DFlash2AdaptiveTreeLaunchConfig& tree_cfg,
    hipStream_t stream) {
    shelf::kernel::DFlash2AdaptiveTreeArgs args{};
    args.hidden_proj = hidden_proj;
    args.topk_ids = topk_ids;
    args.topk_logits = topk_logits;
    const auto& sel = executor.weights->selector;
    if (sel.predecessor_codebook.encoding == shelf::weights::MatrixEncoding::Int8W32) {
        args.predecessor_codes = sel.predecessor_codebook.codes.data<int8_t>();
        args.predecessor_scales = sel.predecessor_codebook.scales.data<fp16_t>();
    } else {
        args.predecessor_codebook = sel.predecessor_codebook.bf16.data<bf16_t>();
    }
    if (sel.successor_codebook.encoding == shelf::weights::MatrixEncoding::Int8W32) {
        args.successor_codes = sel.successor_codebook.codes.data<int8_t>();
        args.successor_scales = sel.successor_codebook.scales.data<fp16_t>();
    } else {
        args.successor_codebook = sel.successor_codebook.bf16.data<bf16_t>();
    }
    args.anchor_token = anchor_token;
    args.output_tokens = output_draft_tokens;
    args.tree_out = tree_cfg.tree_out;
    args.draft_rows = draft_rows;
    args.rank = executor.config->selector_rank;
    args.top_k = executor.config->selector_top_k;
    args.vocab_size = executor.config->vocab_size;
    args.position = tree_cfg.position;
    args.max_nodes = tree_cfg.max_nodes;
    args.force_chain = tree_cfg.force_chain;
    args.p_lock = tree_cfg.p_lock;
    args.ext_gamma = tree_cfg.ext_gamma;
    const hipError_t err =
        shelf::kernel::launch_dflash2_adaptive_tree_builder(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 adaptive tree builder launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}

Status dflash2_select_draft_tokens(
    DFlash2Executor& executor,
    const bf16_t* final_hidden,
    uint32_t block_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    hipStream_t stream,
    const shelf::kernel::DFlash2SelectorSamplingParams* sampling,
    const DFlash2AdaptiveTreeLaunchConfig* adaptive_tree) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (final_hidden == nullptr || output_draft_tokens == nullptr) {
        return Status::invalid_argument("dflash2 select buffers are null", __FILE__, __LINE__);
    }
    if (executor.config == nullptr || executor.weights == nullptr) {
        return Status::invalid_state("dflash2 executor has no weights", __FILE__, __LINE__);
    }
    if (executor.target_lm_head == nullptr) {
        return Status::invalid_state("dflash2 executor has no target lm_head", __FILE__,
                                     __LINE__);
    }
    if (block_rows < 2u || block_rows > executor.config->block_size ||
        block_rows - 1u > executor.draft_rows) {
        return Status::invalid_argument("dflash2 select block rows out of range", __FILE__,
                                        __LINE__);
    }
    const uint32_t draft = block_rows - 1u;
    const uint32_t hidden = static_cast<uint32_t>(executor.config->hidden_size);
    const uint32_t rank = executor.config->selector_rank;
    const shelf::weights::MatrixWeight& draft_head = *executor.target_lm_head;
    const uint32_t vocab = executor.local_vocab;
    const bf16_t* draft_hidden = final_hidden + hidden;

    const shelf::weights::MatrixWeight& projection =
        executor.weights->selector.hidden_projection;
    const auto gemm = select_bf16_gemm(projection, draft, hidden,
                                         projection.bf16.data<void>(), draft_hidden);
    if (!gemm) {
        return Status::unsupported(
            "dflash2 selector hidden projection has no exact bf16 gemm geometry", __FILE__,
            __LINE__);
    }
    hipError_t err = shelf::kernel::launch_gemm_bf16(
        *gemm, projection.bf16.data<bf16_t>(), draft_hidden,
        executor.selector_hidden_proj.data<bf16_t>(),
        shelf::kernel::Bf16GemmOutputDType::BF16, draft, projection.rows, projection.cols,
        hidden, rank, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 selector hidden projection launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }

    Status st = Status::make_ok();
    if (executor.proposal_distributor != nullptr) {
        st = executor.proposal_distributor->distribute(
            draft_hidden, static_cast<uint32_t>(hidden), draft,
            executor.proposal_topk_ids.data<int32_t>(),
            executor.proposal_topk_logits.data<float>(),
            executor.need_proposal_normalizers ? executor.proposal_vocab_stats.data<float>() : nullptr,
            stream);
        if (!st.ok()) return st;
        if (adaptive_tree != nullptr && adaptive_tree->tree_out != nullptr) {
            return run_adaptive_tree_builder(
                executor, executor.selector_hidden_proj.data<bf16_t>(),
                executor.proposal_topk_ids.data<int32_t>(),
                executor.proposal_topk_logits.data<float>(), draft, anchor_token,
                output_draft_tokens, *adaptive_tree, stream);
        }
        return dflash2_run_candidate_selector(
            executor, executor.selector_hidden_proj.data<bf16_t>(),
            executor.proposal_topk_ids.data<int32_t>(),
            executor.proposal_topk_logits.data<float>(), draft, anchor_token,
            output_draft_tokens, stream, sampling);
    }
    const uint32_t head_rows = executor.lm_head_rows != 0u ? executor.lm_head_rows : vocab;
    st = lm_head_logits(executor, draft_head, draft_hidden, draft,
                        executor.proposal_logits.data<float>(), head_rows, stream, true);
    if (!st.ok()) return st;

    st = draft_topk(executor, draft, stream);
    if (!st.ok()) return st;
    if (adaptive_tree != nullptr && adaptive_tree->tree_out != nullptr) {
        return run_adaptive_tree_builder(
            executor, executor.selector_hidden_proj.data<bf16_t>(),
            executor.proposal_topk_ids.data<int32_t>(),
            executor.proposal_topk_logits.data<float>(), draft, anchor_token,
            output_draft_tokens, *adaptive_tree, stream);
    }
    return dflash2_run_candidate_selector(
        executor, executor.selector_hidden_proj.data<bf16_t>(),
        executor.proposal_topk_ids.data<int32_t>(),
        executor.proposal_topk_logits.data<float>(), draft, anchor_token,
        output_draft_tokens, stream, sampling);
}

Status dflash2_forward_and_select_stateless(
    DFlash2Executor& executor,
    const bf16_t* noise_embedding,
    const bf16_t* target_feature,
    uint32_t context_rows,
    uint32_t context_position_start,
    uint32_t block_position_start,
    uint32_t block_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    hipStream_t stream) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (output_draft_tokens == nullptr) {
        return Status::invalid_argument("dflash2 select output is null", __FILE__, __LINE__);
    }
    Status st = dflash2_forward_backbone_stateless(
        executor, noise_embedding, target_feature, context_rows, context_position_start,
        block_position_start, block_rows, executor.backbone_output.data<bf16_t>(), stream);
    if (!st.ok()) return st;
    return dflash2_select_draft_tokens(executor, executor.backbone_output.data<bf16_t>(),
                                       block_rows, anchor_token, output_draft_tokens, stream);
}

namespace {

Status validate_cached_context(
    const DFlash2Executor& executor,
    const DFlash2ContextState& context,
    uint32_t block_position_start,
    uint32_t block_rows) {
    if (!executor.initialized || executor.config == nullptr || executor.weights == nullptr) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (!context.initialized) {
        return Status::invalid_state("dflash2 context state not initialized", __FILE__,
                                     __LINE__);
    }
    const DFlash2Config& config = *executor.config;
    if (context.num_layers != config.num_hidden_layers ||
        context.kv_features != config.attention_kv_rows() ||
        context.capacity != config.ring_capacity()) {
        return Status::invalid_argument("dflash2 context contract mismatch", __FILE__,
                                        __LINE__);
    }
    if (context.length == 0u || context.length > config.sliding_window) {
        return Status::invalid_argument("dflash2 context length out of range", __FILE__,
                                        __LINE__);
    }
    if (block_position_start != context.next_position) {
        return Status::invalid_argument(
            "dflash2 cached block must start at context next_position", __FILE__, __LINE__);
    }
    if (block_rows == 0u || block_rows > executor.max_rows ||
        block_rows > config.block_size) {
        return Status::invalid_argument("dflash2 cached block rows out of range", __FILE__,
                                        __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

Status dflash2_forward_layer_cached(
    DFlash2Executor& executor,
    const DFlash2ContextState& context,
    uint32_t layer_index,
    const bf16_t* hidden_in,
    uint32_t block_position_start,
    uint32_t block_rows,
    bf16_t* output,
    hipStream_t stream) {
    if (hidden_in == nullptr || output == nullptr) {
        return Status::invalid_argument("dflash2 cached layer buffers are null", __FILE__,
                                        __LINE__);
    }
    Status st = validate_cached_context(executor, context, block_position_start, block_rows);
    if (!st.ok()) return st;
    if (layer_index >= executor.weights->layers.size()) {
        return Status::invalid_argument("dflash2 layer index out of range", __FILE__, __LINE__);
    }

    const DFlash2Config& config = *executor.config;
    const DFlash2LayerWeights& layer = executor.weights->layers[layer_index];
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t q_features = static_cast<uint32_t>(config.attention_q_rows());
    const uint32_t kv_features = static_cast<uint32_t>(config.attention_kv_rows());
    const uint32_t head_dim = static_cast<uint32_t>(config.head_dim);
    const uint32_t q_heads = static_cast<uint32_t>(config.num_attention_heads);
    const uint32_t kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    const float eps = config.rms_norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));

    const uint32_t context_rows = context.length;
    const uint32_t context_start = context.next_position - context.length;
    const std::size_t layer_stride =
        static_cast<std::size_t>(context.capacity) * context.kv_features;
    const bf16_t* k_ring = context.k_ring.data<bf16_t>() +
                           static_cast<std::size_t>(layer_index) * layer_stride;
    const bf16_t* v_ring = context.v_ring.data<bf16_t>() +
                           static_cast<std::size_t>(layer_index) * layer_stride;

    st = layer_rmsnorm_direct(
        hidden_in, layer.input_layernorm_weight, executor.layer_input_norm.data<bf16_t>(),
        block_rows, hidden, hidden, eps, "input norm", stream);
    if (!st.ok()) return st;

    st = dflash2_grouped_conv_prepare(executor, executor.layer_input_norm.data<bf16_t>(),
                                      layer, true, block_rows,
                                      executor.attention_prepared.data<bf16_t>(), stream);
    if (!st.ok()) return st;

    const bf16_t* attention_prepared = executor.attention_prepared.data<bf16_t>();
    if (is_fp8_fast_weight(layer.attn_q_proj) && is_fp8_fast_weight(layer.attn_k_proj) &&
        is_fp8_fast_weight(layer.attn_v_proj) &&
        layer.attn_q_proj.k_padded == layer.attn_k_proj.k_padded &&
        layer.attn_q_proj.k_padded == layer.attn_v_proj.k_padded) {
        st = shelf::execution::quantized_linear_fp8_quantize(
            attention_prepared, hidden, hidden, layer.attn_q_proj.k_padded, block_rows,
            executor.linear_workspace, stream);
        if (!st.ok()) return st;
        st = shelf::execution::quantized_linear_fp8_qkv(
            &layer.attn_q_proj, executor.q_raw.data<bf16_t>(), q_features,
            layer.attn_k_proj, executor.k_noise_raw.data<bf16_t>(), kv_features,
            layer.attn_v_proj, executor.v_noise.data<bf16_t>(), kv_features,
            block_rows, executor.linear_workspace, stream);
        if (!st.ok()) return st;
    } else if (is_exl3_fast_weight(layer.attn_q_proj) &&
               is_exl3_fast_weight(layer.attn_k_proj) &&
               is_exl3_fast_weight(layer.attn_v_proj)) {
        const shelf::weights::MatrixWeight* ws[3] = {
            &layer.attn_q_proj, &layer.attn_k_proj, &layer.attn_v_proj};
        bf16_t* outs[3] = {
            executor.q_raw.data<bf16_t>(), executor.k_noise_raw.data<bf16_t>(),
            executor.v_noise.data<bf16_t>()};
        const uint32_t strides[3] = {q_features, kv_features, kv_features};
        st = shelf::execution::quantized_linear_exl3_multi(
            ws, outs, strides, 3u, attention_prepared, hidden, block_rows,
            executor.linear_workspace, stream);
        if (!st.ok()) return st;
    } else if (is_srd_fast_weight(layer.attn_q_proj) &&
               is_srd_fast_weight(layer.attn_k_proj) &&
               is_srd_fast_weight(layer.attn_v_proj)) {
        const std::size_t layer_idx = static_cast<std::size_t>(&layer - executor.weights->layers.data());
        const bool shared_qkv = layer_idx < executor.srd_shared_qkv_su.size() &&
                                executor.srd_shared_qkv_su[layer_idx] != 0u;
        const shelf::weights::MatrixWeight* ws[3] = {
            &layer.attn_q_proj, &layer.attn_k_proj, &layer.attn_v_proj};
        bf16_t* outs[3] = {
            executor.q_raw.data<bf16_t>(), executor.k_noise_raw.data<bf16_t>(),
            executor.v_noise.data<bf16_t>()};
        const uint32_t strides[3] = {q_features, kv_features, kv_features};
        st = shelf::execution::quantized_linear_srd_multi(
            ws, outs, strides, 3u, shared_qkv, attention_prepared, hidden, block_rows,
            executor.linear_workspace, stream);
        if (!st.ok()) return st;
    } else {
        st = executor_linear(executor, layer.attn_q_proj, attention_prepared, hidden,
                             executor.q_raw.data<bf16_t>(), q_features, block_rows, "q_proj",
                             stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_k_proj, attention_prepared, hidden,
                             executor.k_noise_raw.data<bf16_t>(), kv_features, block_rows,
                             "k_noise_proj", stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_v_proj, attention_prepared, hidden,
                             executor.v_noise.data<bf16_t>(), kv_features, block_rows,
                             "v_noise_proj", stream);
        if (!st.ok()) return st;
    }
    

    const double* inv_freq = executor.rope_inv_freq.ndim() != 0u
        ? executor.rope_inv_freq.data<double>() : nullptr;
    hipError_t err = shelf::kernel::launch_dflash2_qk_norm_rope_bf16(
        executor.q_raw.data<bf16_t>(), layer.attn_q_norm_weight.data<bf16_t>(),
        executor.q_rope.data<bf16_t>(), q_heads,
        executor.k_noise_raw.data<bf16_t>(), layer.attn_k_norm_weight.data<bf16_t>(),
        executor.k_noise_rope.data<bf16_t>(), kv_heads,
        block_rows, head_dim, block_position_start, eps, config.rope_theta, inv_freq, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 qk norm rope launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }

    if (!attention_reference_enabled()) {
        err = shelf::kernel::launch_dflash2_attention_ring_gqa_bf16(
            executor.q_rope.data<bf16_t>(), q_features, k_ring, v_ring, context.capacity,
            context_rows, context_start, kv_features, executor.k_noise_rope.data<bf16_t>(),
            executor.v_noise.data<bf16_t>(), block_rows, kv_features,
            executor.attention_context.data<bf16_t>(), q_features, q_heads, kv_heads, head_dim,
            block_position_start, static_cast<uint32_t>(config.sliding_window), scale, stream,
            config.is_causal);
    } else {
        err = hipErrorNotSupported;
    }
    if (err == hipErrorNotSupported) {
        err = shelf::kernel::launch_dflash2_attention_ring_bf16(
            executor.q_rope.data<bf16_t>(), q_features, k_ring, v_ring, context.capacity,
            context_rows, context_start, kv_features, executor.k_noise_rope.data<bf16_t>(),
            executor.v_noise.data<bf16_t>(), block_rows, kv_features,
            executor.attention_context.data<bf16_t>(), q_features, q_heads, kv_heads, head_dim,
            block_position_start, static_cast<uint32_t>(config.sliding_window), scale, stream,
            config.is_causal);
    }
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 ring attention launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    return layer_attention_tail(executor, layer, hidden_in, block_rows, nullptr, output,
                                stream);
}

Status dflash2_forward_backbone_cached(
    DFlash2Executor& executor,
    const DFlash2ContextState& context,
    const bf16_t* noise_embedding,
    uint32_t block_position_start,
    uint32_t block_rows,
    bf16_t* output,
    hipStream_t stream) {
    if (noise_embedding == nullptr || output == nullptr) {
        return Status::invalid_argument("dflash2 cached backbone buffers are null", __FILE__,
                                        __LINE__);
    }
    Status st = validate_cached_context(executor, context, block_position_start, block_rows);
    if (!st.ok()) return st;
    const uint32_t layers = static_cast<uint32_t>(executor.weights->layers.size());
    if (layers == 0u || layers != executor.config->num_hidden_layers) {
        return Status::invalid_state("dflash2 backbone layer count mismatch", __FILE__,
                                     __LINE__);
    }

    bf16_t* hidden_a = executor.backbone_hidden_a.data<bf16_t>();
    bf16_t* hidden_b = executor.backbone_hidden_b.data<bf16_t>();
    const bf16_t* src = noise_embedding;
    for (uint32_t li = 0; li < layers; ++li) {
        bf16_t* dst = (li % 2u == 0u) ? hidden_a : hidden_b;
        st = dflash2_forward_layer_cached(executor, context, li, src, block_position_start,
                                          block_rows, dst, stream);
        if (!st.ok()) return st;
        src = dst;
    }

    const uint32_t hidden = static_cast<uint32_t>(executor.config->hidden_size);
    const hipError_t err = shelf::kernel::launch_dflash2_rmsnorm_direct_bf16(
        src, executor.weights->final_norm_weight.data<bf16_t>(), output, block_rows, hidden,
        hidden, executor.config->rms_norm_eps, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 final norm launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }
    return Status::make_ok();
}

Status dflash2_forward_and_select_cached(
    DFlash2Executor& executor,
    const DFlash2ContextState& context,
    const bf16_t* noise_embedding,
    uint32_t block_position_start,
    uint32_t block_rows,
    int32_t anchor_token,
    int32_t* output_draft_tokens,
    hipStream_t stream,
    const shelf::kernel::DFlash2SelectorSamplingParams* sampling,
    const DFlash2AdaptiveTreeLaunchConfig* adaptive_tree) {
    if (output_draft_tokens == nullptr) {
        return Status::invalid_argument("dflash2 cached select output is null", __FILE__,
                                        __LINE__);
    }
    Status st = dflash2_forward_backbone_cached(
        executor, context, noise_embedding, block_position_start, block_rows,
        executor.backbone_output.data<bf16_t>(), stream);
    if (!st.ok()) return st;
    return dflash2_select_draft_tokens(executor, executor.backbone_output.data<bf16_t>(),
                                       block_rows, anchor_token, output_draft_tokens, stream,
                                       sampling, adaptive_tree);
}

namespace {

Status launch_target_noise_embedding(
    const DFlash2Executor& executor,
    const shelf::weights::MatrixWeight& embed,
    const int32_t* token_ids,
    bf16_t* output,
    uint32_t rows,
    uint32_t vocab,
    uint32_t hidden,
    hipStream_t stream,
    const char* context_tag) {
    hipError_t err = hipSuccess;
    if (embed.encoding == shelf::weights::MatrixEncoding::Bf16) {
        if (executor.target_embed_shards.count != 0u) {
            err = shelf::kernel::launch_embedding_shards_bf16(
                executor.target_embed_shards, token_ids, output, rows, hidden, hidden, stream);
        } else {
            err = shelf::kernel::launch_embedding_bf16(
                static_cast<const bf16_t*>(shelf::weights::matrix_payload(embed)), token_ids,
                output, rows, vocab, hidden, hidden, nullptr, stream);
        }
    } else if (embed.encoding == shelf::weights::MatrixEncoding::Int8W32) {
        if (executor.target_embed_shards.count != 0u) {
            err = shelf::kernel::launch_embedding_shards_int8_w32(
                executor.target_embed_shards, token_ids, output, rows, hidden, hidden, stream);
        } else {
            const void* codes = embed.host_resident
                ? embed.host_codes
                : (embed.codes.ndim() != 0u ? embed.codes.data<void>() : nullptr);
            const void* scales = embed.host_resident
                ? embed.host_scales
                : (embed.scales.ndim() != 0u ? embed.scales.data<void>() : nullptr);
            err = shelf::kernel::launch_embedding_int8_w32(
                static_cast<const int8_t*>(codes),
                static_cast<const shelf::fp16_t*>(scales),
                token_ids, output, rows, vocab, hidden, hidden, nullptr, stream);
        }
    } else {
        return Status::unsupported("dflash2 target embed_tokens encoding is not supported",
                                   __FILE__, __LINE__);
    }
    if (err != hipSuccess) {
        return Status::hip_error(context_tag, hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}  // namespace

Status dflash2_prepare_noise_embedding(
    DFlash2Executor& executor,
    int32_t anchor_token,
    uint32_t block_rows,
    hipStream_t stream) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (executor.config == nullptr || executor.target_embed_tokens == nullptr) {
        return Status::invalid_state("dflash2 executor has no target embed_tokens", __FILE__,
                                     __LINE__);
    }
    if (executor.noise_token_ids.ndim() == 0u || executor.noise_embedding.ndim() == 0u) {
        return Status::invalid_state("dflash2 noise buffers are not allocated", __FILE__,
                                     __LINE__);
    }
    if (block_rows == 0u || block_rows > executor.config->block_size ||
        block_rows > executor.noise_embedding.dim(0)) {
        return Status::invalid_argument("dflash2 noise block rows out of range", __FILE__,
                                        __LINE__);
    }

    const shelf::weights::MatrixWeight& embed = *executor.target_embed_tokens;
    const uint32_t hidden = static_cast<uint32_t>(executor.config->hidden_size);
    const uint32_t vocab = static_cast<uint32_t>(executor.config->vocab_size);
    const int32_t mask_token = static_cast<int32_t>(executor.config->mask_token_id);

    hipError_t err = shelf::kernel::launch_dflash2_noise_token_ids(
        anchor_token, mask_token, executor.noise_token_ids.data<int32_t>(), block_rows, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 noise token launch", hipGetErrorString(err), __FILE__,
                                 __LINE__);
    }

    const int32_t* token_ids = executor.noise_token_ids.data<int32_t>();
    bf16_t* output = executor.noise_embedding.data<bf16_t>();
    return launch_target_noise_embedding(
        executor, embed, token_ids, output, block_rows, vocab, hidden, stream,
        "dflash2 noise embedding launch");
}

namespace {

struct DFlash2BatchStage {
    uint32_t request_count = 0u;
    uint32_t total_rows = 0u;
    uint32_t max_block_rows = 0u;
    uint32_t max_keys = 0u;
};

Status dflash2_forward_layer_cached_batch(
    DFlash2Executor& executor,
    const shelf::kernel::DFlash2RequestDescriptor* requests,
    const DFlash2BatchStage& stage,
    uint32_t layer_index,
    const bf16_t* hidden_in,
    bf16_t* output,
    hipStream_t stream,
    bool input_already_normed = false,
    const bf16_t* next_norm_weight = nullptr,
    bf16_t* next_norm_out = nullptr) {
    const DFlash2Config& config = *executor.config;
    const DFlash2LayerWeights& layer = executor.weights->layers[layer_index];
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t q_features = static_cast<uint32_t>(config.attention_q_rows());
    const uint32_t kv_features = static_cast<uint32_t>(config.attention_kv_rows());
    const uint32_t head_dim = static_cast<uint32_t>(config.head_dim);
    const uint32_t q_heads = static_cast<uint32_t>(config.num_attention_heads);
    const uint32_t kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
    const uint32_t capacity = static_cast<uint32_t>(config.ring_capacity());
    const uint32_t total_rows = stage.total_rows;
    const float eps = config.rms_norm_eps;
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const uint32_t* row_has_prev = executor.conv_row_has_prev.data<uint32_t>();
    const uint64_t ring_layer_offset =
        static_cast<uint64_t>(layer_index) * capacity * kv_features;

    Status st = Status::make_ok();
    if (!input_already_normed) {
        st = layer_rmsnorm_direct(
            hidden_in, layer.input_layernorm_weight, executor.layer_input_norm.data<bf16_t>(),
            total_rows, hidden, hidden, eps, "input norm", stream);
        if (!st.ok()) return st;
    }

    st = grouped_conv_prepare_rows(executor, executor.layer_input_norm.data<bf16_t>(), layer,
                                   true, total_rows,
                                   executor.attention_prepared.data<bf16_t>(), row_has_prev,
                                   stream);
    if (!st.ok()) return st;

    const bf16_t* attention_prepared = executor.attention_prepared.data<bf16_t>();
    if (is_fp8_fast_weight(layer.attn_q_proj) && is_fp8_fast_weight(layer.attn_k_proj) &&
        is_fp8_fast_weight(layer.attn_v_proj) &&
        layer.attn_q_proj.k_padded == layer.attn_k_proj.k_padded &&
        layer.attn_q_proj.k_padded == layer.attn_v_proj.k_padded) {
        st = shelf::execution::quantized_linear_fp8_quantize(
            attention_prepared, hidden, hidden, layer.attn_q_proj.k_padded, total_rows,
            executor.linear_workspace, stream);
        if (!st.ok()) return st;
        st = shelf::execution::quantized_linear_fp8_qkv(
            &layer.attn_q_proj, executor.q_raw.data<bf16_t>(), q_features,
            layer.attn_k_proj, executor.k_noise_raw.data<bf16_t>(), kv_features,
            layer.attn_v_proj, executor.v_noise.data<bf16_t>(), kv_features,
            total_rows, executor.linear_workspace, stream);
        if (!st.ok()) return st;
    } else if (is_exl3_fast_weight(layer.attn_q_proj) &&
               is_exl3_fast_weight(layer.attn_k_proj) &&
               is_exl3_fast_weight(layer.attn_v_proj)) {
        const shelf::weights::MatrixWeight* ws[3] = {
            &layer.attn_q_proj, &layer.attn_k_proj, &layer.attn_v_proj};
        bf16_t* outs[3] = {
            executor.q_raw.data<bf16_t>(), executor.k_noise_raw.data<bf16_t>(),
            executor.v_noise.data<bf16_t>()};
        const uint32_t strides[3] = {q_features, kv_features, kv_features};
        st = shelf::execution::quantized_linear_exl3_multi(
            ws, outs, strides, 3u, attention_prepared, hidden, total_rows,
            executor.linear_workspace, stream);
        if (!st.ok()) return st;
    } else if (is_srd_fast_weight(layer.attn_q_proj) &&
               is_srd_fast_weight(layer.attn_k_proj) &&
               is_srd_fast_weight(layer.attn_v_proj)) {
        const std::size_t layer_idx = static_cast<std::size_t>(&layer - executor.weights->layers.data());
        const bool shared_qkv = layer_idx < executor.srd_shared_qkv_su.size() &&
                                executor.srd_shared_qkv_su[layer_idx] != 0u;
        const shelf::weights::MatrixWeight* ws[3] = {
            &layer.attn_q_proj, &layer.attn_k_proj, &layer.attn_v_proj};
        bf16_t* outs[3] = {
            executor.q_raw.data<bf16_t>(), executor.k_noise_raw.data<bf16_t>(),
            executor.v_noise.data<bf16_t>()};
        const uint32_t strides[3] = {q_features, kv_features, kv_features};
        st = shelf::execution::quantized_linear_srd_multi(
            ws, outs, strides, 3u, shared_qkv, attention_prepared, hidden, total_rows,
            executor.linear_workspace, stream);
        if (!st.ok()) return st;
    } else {
        st = executor_linear(executor, layer.attn_q_proj, attention_prepared, hidden,
                             executor.q_raw.data<bf16_t>(), q_features, total_rows, "q_proj",
                             stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_k_proj, attention_prepared, hidden,
                             executor.k_noise_raw.data<bf16_t>(), kv_features, total_rows,
                             "k_noise_proj", stream);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_v_proj, attention_prepared, hidden,
                             executor.v_noise.data<bf16_t>(), kv_features, total_rows,
                             "v_noise_proj", stream);
        if (!st.ok()) return st;
    }

    const double* inv_freq = executor.rope_inv_freq.ndim() != 0u
        ? executor.rope_inv_freq.data<double>() : nullptr;
    hipError_t err = shelf::kernel::launch_dflash2_qk_norm_rope_positions_bf16(
        executor.q_raw.data<bf16_t>(), layer.attn_q_norm_weight.data<bf16_t>(),
        executor.q_rope.data<bf16_t>(), q_heads,
        executor.k_noise_raw.data<bf16_t>(), layer.attn_k_norm_weight.data<bf16_t>(),
        executor.k_noise_rope.data<bf16_t>(), kv_heads,
        requests, stage.request_count, stage.max_block_rows, head_dim,
        eps, config.rope_theta, inv_freq, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 batch qk norm rope launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    if (!attention_reference_enabled()) {
        err = shelf::kernel::launch_dflash2_attention_ring_gqa_requests_bf16(
            executor.q_rope.data<bf16_t>(), q_features, requests, stage.request_count,
            stage.max_block_rows, stage.max_keys, capacity, ring_layer_offset,
            executor.k_noise_rope.data<bf16_t>(), executor.v_noise.data<bf16_t>(),
            kv_features, executor.attention_context.data<bf16_t>(), q_features, q_heads,
            kv_heads, head_dim, static_cast<uint32_t>(config.sliding_window), scale, stream,
            config.is_causal);
    } else {
        err = hipErrorNotSupported;
    }
    if (err == hipErrorNotSupported) {
        err = shelf::kernel::launch_dflash2_attention_ring_requests_bf16(
            executor.q_rope.data<bf16_t>(), q_features, requests, stage.request_count,
            stage.max_block_rows, stage.max_keys, capacity, ring_layer_offset,
            executor.k_noise_rope.data<bf16_t>(), executor.v_noise.data<bf16_t>(),
            kv_features, executor.attention_context.data<bf16_t>(), q_features, q_heads,
            kv_heads, head_dim, static_cast<uint32_t>(config.sliding_window), scale, stream,
            config.is_causal);
    }
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 batch ring attention launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    return layer_attention_tail(executor, layer, hidden_in, total_rows, row_has_prev, output,
                               stream, next_norm_weight, next_norm_out);
}

Status dflash2_forward_backbone_cached_batch(
    DFlash2Executor& executor,
    const shelf::kernel::DFlash2RequestDescriptor* requests,
    const DFlash2BatchStage& stage,
    const bf16_t* noise_embedding,
    bf16_t* output,
    hipStream_t stream) {
    const uint32_t layers = static_cast<uint32_t>(executor.weights->layers.size());
    if (layers == 0u || layers != executor.config->num_hidden_layers) {
        return Status::invalid_state("dflash2 batch backbone layer count mismatch", __FILE__,
                                     __LINE__);
    }

    bf16_t* hidden_a = executor.backbone_hidden_a.data<bf16_t>();
    bf16_t* hidden_b = executor.backbone_hidden_b.data<bf16_t>();
    const bf16_t* src = noise_embedding;
    for (uint32_t li = 0; li < layers; ++li) {
        bf16_t* dst = (li % 2u == 0u) ? hidden_a : hidden_b;
        const bool last = (li + 1u == layers);
        const bf16_t* next_nw = last
            ? executor.weights->final_norm_weight.data<bf16_t>()
            : executor.weights->layers[li + 1u].input_layernorm_weight.data<bf16_t>();
        bf16_t* next_no = last ? output : executor.layer_input_norm.data<bf16_t>();
        const Status st = dflash2_forward_layer_cached_batch(
            executor, requests, stage, li, src, dst, stream, li > 0u, next_nw, next_no);
        if (!st.ok()) return st;
        src = dst;
    }
    return Status::make_ok();
}

Status dflash2_select_draft_tokens_batch(
    DFlash2Executor& executor,
    const shelf::kernel::DFlash2RequestDescriptor* requests,
    const DFlash2BatchStage& stage,
    const bf16_t* final_hidden,
    hipStream_t stream) {
    const DFlash2Config& config = *executor.config;
    const bool single = stage.request_count == 1u;
    const bool compact_drafts = !single && !executor.need_proposal_normalizers &&
        stage.total_rows > stage.request_count && stage.max_block_rows > 1u;
    const uint32_t total_rows = compact_drafts
        ? (stage.total_rows - stage.request_count)
        : (stage.total_rows - static_cast<uint32_t>(single));
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const bf16_t* select_hidden = final_hidden;
    if (single) {
        select_hidden = final_hidden + hidden;
    } else if (compact_drafts) {
        bf16_t* scratch = final_hidden != executor.backbone_hidden_a.data<bf16_t>()
            ? executor.backbone_hidden_a.data<bf16_t>()
            : executor.backbone_hidden_b.data<bf16_t>();
        const hipError_t cerr = shelf::kernel::launch_dflash2_compact_draft_hidden_bf16(
            final_hidden, scratch, requests, stage.request_count,
            stage.max_block_rows - 1u, hidden, stream);
        if (cerr != hipSuccess) {
            return Status::hip_error("dflash2 compact draft hidden launch",
                                     hipGetErrorString(cerr), __FILE__, __LINE__);
        }
        select_hidden = scratch;
    }
    const uint32_t rank = static_cast<uint32_t>(config.selector_rank);
    const uint32_t vocab = static_cast<uint32_t>(config.vocab_size);
    const uint32_t local_vocab = executor.local_vocab;
    const uint32_t top_k = static_cast<uint32_t>(config.selector_top_k);
    const shelf::weights::MatrixWeight& projection = executor.weights->selector.hidden_projection;

    if (executor.target_lm_head == nullptr) {
        return Status::invalid_state("dflash2 executor has no target lm_head", __FILE__,
                                     __LINE__);
    }

    const auto gemm = select_bf16_gemm(projection, total_rows, hidden,
                                       projection.bf16.data<void>(), select_hidden);
    if (!gemm) {
        return Status::unsupported(
            "dflash2 selector hidden projection has no exact bf16 gemm geometry", __FILE__,
            __LINE__);
    }
    hipError_t err = shelf::kernel::launch_gemm_bf16(
        *gemm, projection.bf16.data<bf16_t>(), select_hidden,
        executor.selector_hidden_proj.data<bf16_t>(), shelf::kernel::Bf16GemmOutputDType::BF16,
        total_rows, projection.rows, projection.cols, hidden, rank, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 batch selector hidden projection launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }

    Status st = Status::make_ok();
    const bool distributed = executor.proposal_distributor != nullptr;
    if (distributed) {
        st = executor.proposal_distributor->distribute(
            select_hidden, hidden, total_rows, executor.proposal_topk_ids.data<int32_t>(),
            executor.proposal_topk_logits.data<float>(),
            executor.need_proposal_normalizers ? executor.proposal_vocab_stats.data<float>() : nullptr,
            stream);
        if (!st.ok()) return st;
    } else {
        const uint32_t head_rows = executor.lm_head_rows != 0u ? executor.lm_head_rows : local_vocab;
        st = lm_head_logits(executor, *executor.target_lm_head, select_hidden, total_rows,
                            executor.proposal_logits.data<float>(), head_rows, stream, true);
        if (!st.ok()) return st;
    }

    if (!distributed) {
        st = draft_topk(executor, total_rows, stream);
        if (!st.ok()) return st;
    }

    shelf::kernel::DFlash2CandidateSelectorArgs args;
    args.hidden_proj = executor.selector_hidden_proj.data<bf16_t>();
    args.topk_ids = executor.proposal_topk_ids.data<int32_t>();
    args.topk_logits = executor.proposal_topk_logits.data<float>();
    bind_dflash2_selector_codebooks(executor.weights->selector, args);
    args.rank = rank;
    args.top_k = top_k;
    args.vocab_size = vocab;
    args.first_draft_row = (single || compact_drafts) ? 0u : 1u;
    args.compact_draft_rows = compact_drafts;
    args.requests = requests;
    args.request_count = stage.request_count;
    err = shelf::kernel::launch_dflash2_candidate_selector(args, stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 batch candidate selector launch",
                                 hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status enqueue_proposal(
    DFlash2Executor& executor,
    const shelf::kernel::DFlash2RequestDescriptor* descriptor_ptr,
    const DFlash2BatchStage& stage,
    hipStream_t stream, bool batch_select = true) {
    const DFlash2Config& config = *executor.config;
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t vocab = static_cast<uint32_t>(config.vocab_size);
    const int32_t mask_token = static_cast<int32_t>(config.mask_token_id);
    hipError_t err = shelf::kernel::launch_dflash2_noise_token_ids_batch(
        descriptor_ptr, stage.request_count, stage.max_block_rows, mask_token,
        executor.noise_token_ids.data<int32_t>(), executor.conv_row_has_prev.data<uint32_t>(),
        stream);
    if (err != hipSuccess) {
        return Status::hip_error("dflash2 batch noise token launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    const shelf::weights::MatrixWeight& embed = *executor.target_embed_tokens;
    Status embed_status = launch_target_noise_embedding(
        executor, embed, executor.noise_token_ids.data<int32_t>(),
        executor.noise_embedding.data<bf16_t>(), stage.total_rows, vocab, hidden, stream,
        "dflash2 batch noise embedding launch");
    if (!embed_status.ok()) return embed_status;

    Status st = dflash2_forward_backbone_cached_batch(
        executor, descriptor_ptr, stage, executor.noise_embedding.data<bf16_t>(),
        executor.backbone_output.data<bf16_t>(), stream);
    if (!st.ok()) return st;
    if (!batch_select) return Status::make_ok();

    return dflash2_select_draft_tokens_batch(executor, descriptor_ptr, stage,
                                             executor.backbone_output.data<bf16_t>(), stream);
}

struct ProposalDescriptors {
    shelf::kernel::DFlash2RequestDescriptor entries[32];
};

__global__ void upload_proposal_descriptors(
    shelf::kernel::DFlash2RequestDescriptor* dst, ProposalDescriptors src, uint32_t count) {
    if (threadIdx.x < count) dst[threadIdx.x] = src.entries[threadIdx.x];
}

#ifdef SHELF_HIP_GRAPH
__global__ void set_proposal_request(shelf::kernel::DFlash2RequestDescriptor* dst,
                                    shelf::kernel::DFlash2RequestDescriptor request) {
    *dst = request;
}

Status capture_propose_graph(DFlash2Executor& executor, uint32_t drafts,
                             hipStream_t stream, bool batch_select) {
    const uint32_t rows = drafts + 1u;
    if (drafts >= executor.proposal_graphs.size()) {
        executor.proposal_graphs.resize(static_cast<std::size_t>(drafts) + 1u);
    }
    DFlash2GraphPtr& slot_graph = executor.proposal_graphs[drafts];
    if (slot_graph) return Status::make_ok();
    auto* descriptor = reinterpret_cast<shelf::kernel::DFlash2RequestDescriptor*>(
        executor.batch_descriptors.data<uint8_t>());
    hipError_t err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
    if (err == hipSuccess) {
        const uint32_t window = static_cast<uint32_t>(executor.config->sliding_window);
        const DFlash2BatchStage stage{1u, rows, rows, window + rows};
        Status st = enqueue_proposal(executor, descriptor, stage, stream, batch_select);
        hipGraph_t graph = nullptr;
        err = hipStreamEndCapture(stream, &graph);
        if (err == hipSuccess && st.ok() && graph != nullptr) {
            hipGraphExec_t executable = nullptr;
            err = hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0);
            if (err == hipSuccess) slot_graph.reset(executable);
        }
        if (graph != nullptr) {
            const hipError_t cleanup = hipGraphDestroy(graph);
            if (cleanup != hipSuccess)
                return Status::hip_error("hipGraphDestroy drafter", hipGetErrorString(cleanup), __FILE__, __LINE__);
        }
    }
    if (!slot_graph) {
        (void)hipGetLastError();
        executor.proposal_graph_enabled = false;
    }
    return Status::make_ok();
}

Status launch_propose_graph(DFlash2Executor& executor, const DFlash2ContextState& context,
                            int32_t anchor, uint32_t drafts, int32_t* output, hipStream_t stream) {
    const uint32_t rows = drafts + 1u;
    auto* descriptor = reinterpret_cast<shelf::kernel::DFlash2RequestDescriptor*>(
        executor.batch_descriptors.data<uint8_t>());
    shelf::kernel::DFlash2RequestDescriptor request{
        context.k_ring.data<bf16_t>(), context.v_ring.data<bf16_t>(), output,
        context.length, context.next_position - context.length, context.next_position,
        rows, 0u, drafts, anchor};
    set_proposal_request<<<1, 1, 0, stream>>>(descriptor, request);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess)
        return Status::hip_error("drafter descriptor upload", hipGetErrorString(err), __FILE__, __LINE__);
    err = hipGraphLaunch(executor.proposal_graphs[drafts].get(), stream);
    if (err != hipSuccess)
        return Status::hip_error("hipGraphLaunch drafter", hipGetErrorString(err), __FILE__, __LINE__);
    return Status::make_ok();
}

Status propose_graph(DFlash2Executor& executor, const DFlash2ContextState& context,
                     int32_t anchor, uint32_t drafts, int32_t* output, hipStream_t stream,
                     bool batch_select = true) {
    const uint32_t rows = drafts + 1u;
    Status st = validate_cached_context(executor, context, context.next_position, rows);
    if (!st.ok()) return st;
    if (anchor < 0 || static_cast<uint32_t>(anchor) >= executor.config->vocab_size)
        return Status::invalid_argument("drafter anchor out of range", __FILE__, __LINE__);
    st = capture_propose_graph(executor, drafts, stream, batch_select);
    if (!st.ok() || !executor.proposal_graph_enabled) return st;
    return launch_propose_graph(executor, context, anchor, drafts, output, stream);
}

Status propose_batch_graph(
    DFlash2Executor& executor,
    const shelf::kernel::DFlash2RequestDescriptor* descriptor_ptr,
    const DFlash2BatchStage& stage,
    hipStream_t stream,
    bool& launched) {
    launched = false;
    DFlash2GraphPtr* found = nullptr;
    for (auto& entry : executor.batch_proposal_graphs) {
        if (entry.request_count == stage.request_count &&
            entry.total_rows == stage.total_rows &&
            entry.max_block_rows == stage.max_block_rows) {
            found = &entry.graph;
            break;
        }
    }
    if (found == nullptr) {
        constexpr std::size_t kMaxBatchGraphs = 32u;
        if (executor.batch_proposal_graphs.size() >= kMaxBatchGraphs) {
            return Status::make_ok();
        }
        DFlash2BatchStage cap_stage = stage;
        cap_stage.max_keys = static_cast<uint32_t>(executor.config->sliding_window) + stage.max_block_rows;
        hipError_t err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (err != hipSuccess) {
            (void)hipGetLastError();
            return Status::make_ok();
        }
        Status st = enqueue_proposal(executor, descriptor_ptr, cap_stage, stream, true);
        hipGraph_t graph = nullptr;
        err = hipStreamEndCapture(stream, &graph);
        DFlash2GraphPtr exec_ptr;
        if (err == hipSuccess && st.ok() && graph != nullptr) {
            hipGraphExec_t executable = nullptr;
            if (hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0) == hipSuccess) {
                exec_ptr.reset(executable);
            }
        }
        if (graph != nullptr) {
            const hipError_t cleanup = hipGraphDestroy(graph);
            if (cleanup != hipSuccess)
                return Status::hip_error("hipGraphDestroy drafter batch", hipGetErrorString(cleanup), __FILE__, __LINE__);
        }
        if (!exec_ptr) {
            (void)hipGetLastError();
            return Status::make_ok();
        }
        executor.batch_proposal_graphs.push_back(DFlash2BatchGraphEntry{
            stage.request_count, stage.total_rows, stage.max_block_rows, std::move(exec_ptr)});
        found = &executor.batch_proposal_graphs.back().graph;
    }
    if (found != nullptr && *found) {
        const hipError_t err = hipGraphLaunch(found->get(), stream);
        if (err == hipSuccess) {
            launched = true;
            return Status::make_ok();
        }
        return Status::hip_error("hipGraphLaunch drafter batch", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}
#endif

}  // namespace

Status dflash2_propose_cached(
    DFlash2Executor& executor,
    const DFlash2ContextState& context,
    int32_t anchor_token,
    uint32_t num_drafts,
    int32_t* output_drafts,
    hipStream_t stream,
    const shelf::kernel::DFlash2SelectorSamplingParams* sampling,
    const DFlash2AdaptiveTreeLaunchConfig* adaptive_tree) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (!context.initialized) {
        return Status::invalid_state("dflash2 context state not initialized", __FILE__,
                                     __LINE__);
    }
    if (output_drafts == nullptr) {
        return Status::invalid_argument("dflash2 proposal output is null", __FILE__, __LINE__);
    }
    if (num_drafts == 0u || num_drafts > executor.draft_rows) {
        return Status::invalid_argument("dflash2 proposal num_drafts out of range", __FILE__,
                                        __LINE__);
    }
    const uint32_t block_rows = num_drafts + 1u;
    const bool sampling_active = sampling != nullptr &&
        sampling->coupling_mode != 0u && sampling->temperature > 0.0f;
#ifdef SHELF_HIP_GRAPH
    if (!sampling_active && executor.proposal_graph_enabled &&
        executor.target_embed_tokens != nullptr && stream != nullptr) {
        if (executor.tp_peer != nullptr && executor.tp_peer->draft != nullptr &&
            executor.tp_peer->context != nullptr &&
            executor.tp_peer->draft->proposal_graph_enabled) {
            auto& peer = *executor.tp_peer;
            Status vst0 = validate_cached_context(executor, context, context.next_position, block_rows);
            if (!vst0.ok()) return vst0;
            Status vst1 = validate_cached_context(*peer.draft, *peer.context,
                                                  peer.context->next_position, block_rows);
            if (!vst1.ok()) return vst1;
            if (anchor_token < 0 || static_cast<uint32_t>(anchor_token) >= executor.config->vocab_size)
                return Status::invalid_argument("drafter anchor out of range", __FILE__, __LINE__);
            {
                auto pscope = gpu::ScopedDevice::create(peer.device);
                if (!pscope.ok()) return pscope.status();
                Status c1 = capture_propose_graph(*peer.draft, num_drafts, peer.stream, false);
                if (!c1.ok()) return c1;
            }
            Status c0 = capture_propose_graph(executor, num_drafts, stream, false);
            if (!c0.ok()) return c0;
            if (executor.proposal_graph_enabled && peer.draft->proposal_graph_enabled) {
                {
                    auto pscope = gpu::ScopedDevice::create(peer.device);
                    if (!pscope.ok()) return pscope.status();
                    Status l1 = launch_propose_graph(
                        *peer.draft, *peer.context, anchor_token, num_drafts, nullptr, peer.stream);
                    if (!l1.ok()) return l1;
                }
                Status l0 = launch_propose_graph(
                    executor, context, anchor_token, num_drafts, output_drafts, stream);
                if (!l0.ok()) return l0;
                return dflash2_select_draft_tokens(
                    executor, executor.backbone_output.data<bf16_t>(), block_rows,
                    anchor_token, output_drafts, stream, sampling, adaptive_tree);
            }
        } else {
            const bool graph_includes_select = (executor.proposal_distributor == nullptr);
            const Status captured = propose_graph(executor, context, anchor_token, num_drafts,
                                                  output_drafts, stream, graph_includes_select);
            if (!captured.ok()) return captured;
            if (executor.proposal_graph_enabled) {
                if (!graph_includes_select) {
                    return dflash2_select_draft_tokens(
                        executor, executor.backbone_output.data<bf16_t>(), block_rows,
                        anchor_token, output_drafts, stream, sampling, adaptive_tree);
                }
                if (adaptive_tree != nullptr && adaptive_tree->tree_out != nullptr) {
                    return run_adaptive_tree_builder(
                        executor, executor.selector_hidden_proj.data<bf16_t>(),
                        executor.proposal_topk_ids.data<int32_t>(),
                        executor.proposal_topk_logits.data<float>(), num_drafts, anchor_token,
                        output_drafts, *adaptive_tree, stream);
                }
                return captured;
            }
        }
    }
#endif
    if (executor.tp_peer != nullptr && executor.tp_peer->draft != nullptr &&
        executor.tp_peer->context != nullptr) {
        auto& peer = *executor.tp_peer;
        auto pscope = gpu::ScopedDevice::create(peer.device);
        if (!pscope.ok()) return pscope.status();
        Status pst = dflash2_prepare_noise_embedding(*peer.draft, anchor_token, block_rows, peer.stream);
        if (!pst.ok()) return pst;
        pst = dflash2_forward_backbone_cached(
            *peer.draft, *peer.context, peer.draft->noise_embedding.data<bf16_t>(),
            peer.context->next_position, block_rows, peer.draft->backbone_output.data<bf16_t>(),
            peer.stream);
        if (!pst.ok()) return pst;
    }
    Status st = dflash2_prepare_noise_embedding(executor, anchor_token, block_rows, stream);
    if (!st.ok()) return st;
    return dflash2_forward_and_select_cached(
        executor, context, executor.noise_embedding.data<bf16_t>(), context.next_position,
        block_rows, anchor_token, output_drafts, stream, sampling, adaptive_tree);
}

Status dflash2_propose_batch(
    DFlash2Executor& executor,
    const DFlash2ProposeRequest* requests,
    int32_t* const* output_drafts,
    uint32_t request_count,
    hipStream_t stream) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (requests == nullptr || output_drafts == nullptr) {
        return Status::invalid_argument("dflash2 batch proposal requests are null", __FILE__,
                                        __LINE__);
    }
    if (request_count == 0u) {
        return Status::invalid_argument("dflash2 batch proposal request count is zero",
                                        __FILE__, __LINE__);
    }
    if (executor.config == nullptr || executor.weights == nullptr) {
        return Status::invalid_state("dflash2 executor has no weights", __FILE__, __LINE__);
    }
    if (request_count == 1u) {
        for (uint32_t i = 0; i < request_count; ++i) {
            if (requests[i].context == nullptr || output_drafts[i] == nullptr) {
                return Status::invalid_argument("dflash2 batch proposal request is null",
                                                __FILE__, __LINE__);
            }
            const Status st = dflash2_propose_cached(
                executor, *requests[i].context, requests[i].anchor_token,
                requests[i].num_drafts, output_drafts[i], stream, &requests[i].sampling);
            if (!st.ok()) return st;
        }
        return Status::make_ok();
    }
    if (executor.target_embed_tokens == nullptr ||
        executor.noise_embedding.ndim() == 0u || executor.noise_token_ids.ndim() == 0u) {
        return Status::invalid_state("dflash2 noise buffers are not allocated", __FILE__,
                                     __LINE__);
    }

    const DFlash2Config& config = *executor.config;
    const uint32_t capacity = static_cast<uint32_t>(config.ring_capacity());
    const uint32_t kv_features = static_cast<uint32_t>(config.attention_kv_rows());

    if (request_count > executor.max_rows) {
        return Status::invalid_argument("dflash2 batch proposal request count exceeds max_rows",
                                        __FILE__, __LINE__);
    }

    std::vector<shelf::kernel::DFlash2RequestDescriptor> descriptors(request_count);
    DFlash2BatchStage stage;
    stage.request_count = request_count;
    uint32_t row_cursor = 0u;
    uint32_t max_block_rows = 0u;
    uint32_t max_keys = 0u;
    for (uint32_t i = 0; i < request_count; ++i) {
        const DFlash2ContextState* context = requests[i].context;
        if (context == nullptr || output_drafts[i] == nullptr) {
            return Status::invalid_argument("dflash2 batch proposal request is null", __FILE__,
                                            __LINE__);
        }
        if (!context->initialized) {
            return Status::invalid_state("dflash2 batch proposal context is not initialized",
                                         __FILE__, __LINE__);
        }
        if (context->num_layers != config.num_hidden_layers ||
            context->kv_features != kv_features || context->capacity != capacity) {
            return Status::invalid_argument("dflash2 batch proposal context contract mismatch",
                                            __FILE__, __LINE__);
        }
        if (context->length == 0u || context->length > config.sliding_window) {
            return Status::invalid_argument("dflash2 batch proposal context length out of range",
                                            __FILE__, __LINE__);
        }
        if (requests[i].num_drafts == 0u || requests[i].num_drafts > executor.draft_rows) {
            return Status::invalid_argument("dflash2 batch proposal num_drafts out of range",
                                            __FILE__, __LINE__);
        }
        if (requests[i].anchor_token < 0 ||
            static_cast<uint32_t>(requests[i].anchor_token) >= config.vocab_size) {
            return Status::invalid_argument("dflash2 batch proposal anchor token out of range",
                                            __FILE__, __LINE__);
        }
        const uint32_t block_rows = requests[i].num_drafts + 1u;
        shelf::kernel::DFlash2RequestDescriptor& descriptor = descriptors[i];
        descriptor.ring_k = context->k_ring.data<bf16_t>();
        descriptor.ring_v = context->v_ring.data<bf16_t>();
        descriptor.output_drafts = output_drafts[i];
        descriptor.context_rows = context->length;
        descriptor.context_start_position = context->next_position - context->length;
        descriptor.block_position_start = context->next_position;
        descriptor.block_rows = block_rows;
        descriptor.row_begin = row_cursor;
        descriptor.num_drafts = requests[i].num_drafts;
        descriptor.anchor_token = requests[i].anchor_token;
        row_cursor += block_rows;
        max_block_rows = std::max(max_block_rows, block_rows);
        max_keys = std::max(max_keys, context->length + block_rows);
    }
    stage.total_rows = row_cursor;
    stage.max_block_rows = max_block_rows;
    stage.max_keys = max_keys;
    if (stage.total_rows > executor.max_rows) {
        return Status::invalid_argument("dflash2 batch proposal rows exceed max_rows", __FILE__,
                                        __LINE__);
    }

    auto* descriptor_ptr = reinterpret_cast<shelf::kernel::DFlash2RequestDescriptor*>(
        executor.batch_descriptors.data<uint8_t>());
    for (uint32_t offset = 0u; offset < request_count; offset += 32u) {
        ProposalDescriptors chunk{};
        const uint32_t count = std::min(request_count - offset, 32u);
        std::copy_n(descriptors.data() + offset, count, chunk.entries);
        upload_proposal_descriptors<<<1, 32, 0, stream>>>(descriptor_ptr + offset, chunk, count);
        const hipError_t err = hipGetLastError();
        if (err != hipSuccess) {
            return Status::hip_error("dflash2 batch descriptor upload", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }

    constexpr bool select_batch_enabled = true;
    bool any_sampling_hint = false;
    for (uint32_t i = 0u; i < request_count; ++i) {
        if (requests[i].sampling.coupling_mode != 0u &&
            requests[i].sampling.temperature > 0.0f) {
            any_sampling_hint = true;
            break;
        }
    }
    const bool batch_select =
        executor.need_proposal_normalizers || (select_batch_enabled && !any_sampling_hint);
#ifdef SHELF_HIP_GRAPH
    if (!any_sampling_hint && executor.proposal_graph_enabled && batch_select &&
        executor.proposal_distributor == nullptr && executor.target_embed_tokens != nullptr &&
        stream != nullptr) {
        bool launched = false;
        Status graph_st = propose_batch_graph(executor, descriptor_ptr, stage, stream, launched);
        if (!graph_st.ok() || launched) return graph_st;
    }
#endif
    Status batch_st = enqueue_proposal(executor, descriptor_ptr, stage, stream, batch_select);
    if (batch_st.ok() && batch_select && any_sampling_hint) {
        for (uint32_t i = 0u; i < request_count; ++i) {
            if (requests[i].sampling.coupling_mode == 0u) continue;
            const std::size_t first = descriptors[i].row_begin + 1u;
            const std::size_t offset = first * config.selector_top_k;
            batch_st = dflash2_run_candidate_selector(
                executor, executor.selector_hidden_proj.data<bf16_t>() + first * config.selector_rank,
                executor.proposal_topk_ids.data<int32_t>() + offset,
                executor.proposal_topk_logits.data<float>() + offset, requests[i].num_drafts,
                requests[i].anchor_token, output_drafts[i], stream, &requests[i].sampling);
            if (!batch_st.ok()) break;
        }
    } else if (batch_st.ok() && !batch_select) {
        const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
        for (uint32_t i = 0; i < request_count; ++i) {
            const bf16_t* hidden_rows = executor.backbone_output.data<bf16_t>() +
                static_cast<std::size_t>(descriptors[i].row_begin) * hidden;
            batch_st = dflash2_select_draft_tokens(
                executor, hidden_rows, descriptors[i].block_rows,
                descriptors[i].anchor_token, output_drafts[i], stream,
                any_sampling_hint ? &requests[i].sampling : nullptr);
            if (!batch_st.ok()) break;
        }
    }
    return batch_st;
}

Status dflash2_append_target_taps_batch(
    DFlash2Executor& executor,
    const DFlash2TargetTapAppendRequest* requests,
    uint32_t request_count,
    hipStream_t stream) {
    if (request_count == 0u) return Status::make_ok();
    if (!executor.initialized || executor.config == nullptr || executor.weights == nullptr ||
        requests == nullptr) {
        return Status::invalid_argument("dflash2 batch tap append is not initialized", __FILE__, __LINE__);
    }
    const DFlash2Config& config = *executor.config;
    if (request_count > executor.max_rows || request_count > executor.max_context_rows ||
        request_count > executor.target_feature.dim(0)) {
        return Status::invalid_argument("dflash2 batch tap append exceeds capacity", __FILE__, __LINE__);
    }
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t kv_features = static_cast<uint32_t>(config.attention_kv_rows());
    const uint32_t head_dim = static_cast<uint32_t>(config.head_dim);
    const uint32_t concat_stride = static_cast<uint32_t>(executor.target_concat.dim(1));
    for (uint32_t i = 0; i < request_count; ++i) {
        const auto& request = requests[i];
        if (request.context == nullptr || !request.context->initialized ||
            request.context->next_position != request.position ||
            request.context->num_layers != config.num_hidden_layers ||
            request.context->capacity != config.ring_capacity() ||
            request.context->kv_features != kv_features) {
            return Status::invalid_argument("dflash2 batch tap context mismatch", __FILE__, __LINE__);
        }
        for (uint32_t t = 0; t < config.num_target_layer_ids; ++t) {
            if (!request.taps[t]) return Status::invalid_argument("dflash2 batch tap is null", __FILE__, __LINE__);
        }
        for (uint32_t j = 0; j < i; ++j) {
            if (requests[j].context == request.context) {
                return Status::invalid_argument("duplicate dflash2 batch tap context", __FILE__, __LINE__);
            }
        }
    }
    if (request_count == 1u) {
        return dflash2_append_target_taps(executor, *requests[0].context,
                                         requests[0].taps.data(), config.num_target_layer_ids,
                                         1u, requests[0].position, stream);
    }
    for (uint32_t i = 0; i < request_count; ++i) {
        const auto& taps = requests[i].taps;
        const hipError_t err = shelf::kernel::launch_dflash2_feature_concat(
            taps.data(), config.num_target_layer_ids, hidden, 1u,
            executor.target_concat.data<bf16_t>() + static_cast<std::size_t>(i) * concat_stride,
            concat_stride, stream);
        if (err != hipSuccess) return Status::hip_error("dflash2 batch feature concat", hipGetErrorString(err), __FILE__, __LINE__);
    }
    Status st = executor_linear(executor, executor.weights->fc,
                                executor.target_concat.data<bf16_t>(), concat_stride,
                                executor.target_fc.data<bf16_t>(),
                                static_cast<uint32_t>(executor.target_fc.dim(1)),
                                request_count, "fc", stream);
    if (!st.ok()) return st;
    hipError_t err = shelf::kernel::launch_dflash2_rmsnorm_direct_bf16(
        executor.target_fc.data<bf16_t>(), executor.weights->hidden_norm_weight.data<bf16_t>(),
        executor.target_feature.data<bf16_t>(), request_count, hidden, hidden,
        config.rms_norm_eps, stream);
    if (err != hipSuccess) return Status::hip_error("dflash2 batch feature norm", hipGetErrorString(err), __FILE__, __LINE__);
    for (uint32_t layer_index = 0; layer_index < config.num_hidden_layers; ++layer_index) {
        const DFlash2LayerWeights& layer = executor.weights->layers[layer_index];
        st = executor_linear(executor, layer.attn_k_proj, executor.target_feature.data<bf16_t>(), hidden,
                             executor.k_ctx_raw.data<bf16_t>(), kv_features, request_count,
                             "k_ctx_proj", stream, false);
        if (!st.ok()) return st;
        st = executor_linear(executor, layer.attn_v_proj, executor.target_feature.data<bf16_t>(), hidden,
                             executor.v_ctx.data<bf16_t>(), kv_features, request_count,
                             "v_ctx_proj", stream, false);
        if (!st.ok()) return st;
        st = layer_rmsnorm_direct(executor.k_ctx_raw.data<bf16_t>(), layer.attn_k_norm_weight,
                                  executor.k_ctx_norm.data<bf16_t>(), request_count, kv_features,
                                  head_dim, config.rms_norm_eps, "k_ctx_norm", stream);
        if (!st.ok()) return st;
        for (uint32_t i = 0; i < request_count; ++i) {
            const std::size_t offset = static_cast<std::size_t>(i) * kv_features;
            err = shelf::kernel::launch_dflash2_rope_bf16(
                executor.k_ctx_norm.data<bf16_t>() + offset, kv_features,
                executor.k_ctx_rope.data<bf16_t>() + offset, kv_features, 1u, kv_features,
                head_dim, requests[i].position, config.rope_theta, stream);
            if (err != hipSuccess) return Status::hip_error(
                "dflash2 batch context rope", hipGetErrorString(err), __FILE__, __LINE__);
            DFlash2ContextState& context = *requests[i].context;
            const std::size_t layer_offset =
                static_cast<std::size_t>(layer_index) * context.capacity * kv_features;
            err = shelf::kernel::launch_dflash2_kv_ring_append_bf16(
                executor.k_ctx_rope.data<bf16_t>() + offset, executor.v_ctx.data<bf16_t>() + offset,
                context.k_ring.data<bf16_t>() + layer_offset, context.v_ring.data<bf16_t>() + layer_offset,
                1u, kv_features, context.capacity, requests[i].position, stream);
            if (err != hipSuccess) return Status::hip_error(
                "dflash2 batch context append", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }
    for (uint32_t i = 0; i < request_count; ++i) {
        DFlash2ContextState& context = *requests[i].context;
        context.length = std::min(static_cast<uint32_t>(config.sliding_window), context.length + 1u);
        ++context.next_position;
    }
    return Status::make_ok();
}

Status dflash2_append_target_taps_multi(
    DFlash2Executor& executor,
    const bf16_t* const* target_taps_base,
    uint32_t tap_count,
    const DFlash2MultiTapAppendSlot* slots,
    uint32_t slot_count,
    hipStream_t stream) {
    if (slot_count == 0u) return Status::make_ok();
    if (!executor.initialized || executor.config == nullptr || executor.weights == nullptr ||
        target_taps_base == nullptr || slots == nullptr) {
        return Status::invalid_argument("dflash2 multi tap append is not initialized", __FILE__, __LINE__);
    }
    const DFlash2Config& config = *executor.config;
    if (tap_count == 0u || tap_count > shelf::kernel::kDFlash2MaxTargetTaps ||
        tap_count != config.num_target_layer_ids) {
        return Status::invalid_argument("dflash2 multi tap count mismatch", __FILE__, __LINE__);
    }
    for (uint32_t t = 0u; t < tap_count; ++t) {
        if (target_taps_base[t] == nullptr) {
            return Status::invalid_argument("dflash2 multi tap pointer is null", __FILE__, __LINE__);
        }
    }
    const uint32_t hidden = static_cast<uint32_t>(config.hidden_size);
    const uint32_t kv_features = static_cast<uint32_t>(config.attention_kv_rows());
    const uint32_t head_dim = static_cast<uint32_t>(config.head_dim);
    const uint32_t capacity = static_cast<uint32_t>(config.ring_capacity());
    const uint32_t concat_stride = static_cast<uint32_t>(executor.target_concat.dim(1));
    const uint32_t max_chunk_rows = std::min({
        executor.max_rows, executor.max_context_rows, capacity,
        static_cast<uint32_t>(executor.target_feature.dim(0))});
    if (max_chunk_rows == 0u) {
        return Status::invalid_argument("invalid multi tap capacity", __FILE__, __LINE__);
    }

    std::size_t idx = 0u;
    while (idx < slot_count) {
        if (slots[idx].rows == 0u) {
            ++idx;
            continue;
        }
        if (slots[idx].rows > max_chunk_rows) {
            const DFlash2MultiTapAppendSlot& s = slots[idx];
            if (s.context == nullptr) {
                return Status::invalid_argument("dflash2 multi tap context is null", __FILE__, __LINE__);
            }
            std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> ptrs{};
            for (uint32_t t = 0u; t < tap_count; ++t) {
                ptrs[t] = target_taps_base[t] + static_cast<std::size_t>(s.src_row_begin) * hidden;
            }
            Status st = dflash2_append_target_taps(
                executor, *s.context, ptrs.data(), tap_count, s.rows, s.position_start, stream);
            if (!st.ok()) return st;
            ++idx;
            continue;
        }

        std::vector<uint32_t> src_rows;
        std::vector<shelf::kernel::DFlash2RequestDescriptor> descs;
        std::vector<shelf::kernel::DFlash2KvRingAppendEntry> ring_entries;
        std::vector<std::size_t> chunk_indices;
        uint32_t total_rows = 0u;
        uint32_t max_slot_rows = 0u;
        while (idx < slot_count) {
            const DFlash2MultiTapAppendSlot& s = slots[idx];
            if (s.rows == 0u) {
                ++idx;
                continue;
            }
            if (s.rows > max_chunk_rows - total_rows) {
                break;
            }
            if (s.context == nullptr || !s.context->initialized ||
                s.context->next_position != s.position_start ||
                s.context->num_layers != config.num_hidden_layers ||
                s.context->capacity != capacity ||
                s.context->kv_features != kv_features) {
                return Status::invalid_argument("dflash2 multi tap context mismatch", __FILE__, __LINE__);
            }
            for (const auto prev : chunk_indices) {
                if (slots[prev].context == s.context) {
                    return Status::invalid_argument("duplicate multi tap context", __FILE__, __LINE__);
                }
            }
            shelf::kernel::DFlash2RequestDescriptor desc{};
            desc.row_begin = total_rows;
            desc.block_rows = s.rows;
            desc.block_position_start = s.position_start;
            descs.push_back(desc);

            shelf::kernel::DFlash2KvRingAppendEntry entry{};
            entry.k_ring = s.context->k_ring.data<bf16_t>();
            entry.v_ring = s.context->v_ring.data<bf16_t>();
            entry.row_begin = total_rows;
            entry.rows = s.rows;
            entry.position_start = s.position_start;
            ring_entries.push_back(entry);

            for (uint32_t r = 0u; r < s.rows; ++r) {
                src_rows.push_back(s.src_row_begin + r);
            }
            chunk_indices.push_back(idx);
            total_rows += s.rows;
            if (s.rows > max_slot_rows) max_slot_rows = s.rows;
            ++idx;
        }
        if (total_rows == 0u) continue;

        if (descs.size() == 1u) {
            const DFlash2MultiTapAppendSlot& s = slots[chunk_indices[0]];
            std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> ptrs{};
            for (uint32_t t = 0u; t < tap_count; ++t) {
                ptrs[t] = target_taps_base[t] + static_cast<std::size_t>(s.src_row_begin) * hidden;
            }
            Status st = dflash2_append_target_taps(
                executor, *s.context, ptrs.data(), tap_count, s.rows, s.position_start, stream);
            if (!st.ok()) return st;
            continue;
        }

        const uint32_t chunk_slots = static_cast<uint32_t>(descs.size());
        hipError_t err = shelf::kernel::launch_dflash2_feature_concat_gather(
            target_taps_base, tap_count, hidden, src_rows.data(), total_rows,
            executor.target_concat.data<bf16_t>(), concat_stride, stream);
        if (err != hipSuccess) {
            return Status::hip_error("dflash2 multi tap feature concat",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        Status st = executor_linear(
            executor, executor.weights->fc,
            executor.target_concat.data<bf16_t>(), concat_stride,
            executor.target_fc.data<bf16_t>(),
            static_cast<uint32_t>(executor.target_fc.dim(1)),
            total_rows, "fc", stream);
        if (!st.ok()) return st;
        err = shelf::kernel::launch_dflash2_rmsnorm_direct_bf16(
            executor.target_fc.data<bf16_t>(),
            executor.weights->hidden_norm_weight.data<bf16_t>(),
            executor.target_feature.data<bf16_t>(), total_rows, hidden, hidden,
            config.rms_norm_eps, stream);
        if (err != hipSuccess) {
            return Status::hip_error("dflash2 multi tap feature norm",
                                     hipGetErrorString(err), __FILE__, __LINE__);
        }
        bool all_kv_fp8 = config.num_hidden_layers != 0u;
        uint32_t kv_k_padded = 0u;
        for (uint32_t layer_index = 0u; layer_index < config.num_hidden_layers; ++layer_index) {
            const DFlash2LayerWeights& layer = executor.weights->layers[layer_index];
            if (!is_fp8_fast_weight(layer.attn_k_proj) || !is_fp8_fast_weight(layer.attn_v_proj) ||
                layer.attn_k_proj.k_padded != layer.attn_v_proj.k_padded) {
                all_kv_fp8 = false;
                break;
            }
            if (layer_index == 0u) kv_k_padded = layer.attn_k_proj.k_padded;
            else if (layer.attn_k_proj.k_padded != kv_k_padded) {
                all_kv_fp8 = false;
                break;
            }
        }
        if (all_kv_fp8) {
            st = shelf::execution::quantized_linear_fp8_quantize(
                executor.target_feature.data<bf16_t>(), hidden, hidden, kv_k_padded, total_rows,
                executor.linear_workspace, stream);
            if (!st.ok()) return st;
        }
        const uint32_t kv_heads = static_cast<uint32_t>(config.num_key_value_heads);
        const double* inv_freq = executor.rope_inv_freq.ndim() != 0u
            ? executor.rope_inv_freq.data<double>() : nullptr;
        for (uint32_t layer_index = 0u; layer_index < config.num_hidden_layers; ++layer_index) {
            const DFlash2LayerWeights& layer = executor.weights->layers[layer_index];
            if (all_kv_fp8) {
                st = shelf::execution::quantized_linear_fp8_qkv(
                    nullptr, nullptr, 0u,
                    layer.attn_k_proj, executor.k_ctx_raw.data<bf16_t>(), kv_features,
                    layer.attn_v_proj, executor.v_ctx.data<bf16_t>(), kv_features,
                    total_rows, executor.linear_workspace, stream);
                if (!st.ok()) return st;
            } else if (total_rows <= 64u && is_exl3_fast_weight(layer.attn_k_proj) &&
                       is_exl3_fast_weight(layer.attn_v_proj)) {
                const shelf::weights::MatrixWeight* ws[2] = {&layer.attn_k_proj, &layer.attn_v_proj};
                bf16_t* outs[2] = {executor.k_ctx_raw.data<bf16_t>(), executor.v_ctx.data<bf16_t>()};
                const uint32_t strides[2] = {kv_features, kv_features};
                st = shelf::execution::quantized_linear_exl3_multi(
                    ws, outs, strides, 2u, executor.target_feature.data<bf16_t>(), hidden,
                    total_rows, executor.linear_workspace, stream);
                if (!st.ok()) return st;
            } else if (is_srd_fast_weight(layer.attn_k_proj) &&
                       is_srd_fast_weight(layer.attn_v_proj)) {
                const bool shared_kv = layer_index < executor.srd_shared_kv_su.size() &&
                                       executor.srd_shared_kv_su[layer_index] != 0u;
                const shelf::weights::MatrixWeight* ws[2] = {&layer.attn_k_proj, &layer.attn_v_proj};
                bf16_t* outs[2] = {executor.k_ctx_raw.data<bf16_t>(), executor.v_ctx.data<bf16_t>()};
                const uint32_t strides[2] = {kv_features, kv_features};
                st = shelf::execution::quantized_linear_srd_multi(
                    ws, outs, strides, 2u, shared_kv, executor.target_feature.data<bf16_t>(),
                    hidden, total_rows, executor.linear_workspace, stream);
                if (!st.ok()) return st;
            } else {
                st = executor_linear(
                    executor, layer.attn_k_proj, executor.target_feature.data<bf16_t>(), hidden,
                    executor.k_ctx_raw.data<bf16_t>(), kv_features, total_rows,
                    "k_ctx_proj", stream, false);
                if (!st.ok()) return st;
                st = executor_linear(
                    executor, layer.attn_v_proj, executor.target_feature.data<bf16_t>(), hidden,
                    executor.v_ctx.data<bf16_t>(), kv_features, total_rows,
                    "v_ctx_proj", stream, false);
                if (!st.ok()) return st;
            }
            const std::size_t layer_offset =
                static_cast<std::size_t>(layer_index) * capacity * kv_features;
            err = shelf::kernel::launch_dflash2_k_norm_rope_ring_append_batch_bf16(
                executor.k_ctx_raw.data<bf16_t>(), executor.v_ctx.data<bf16_t>(),
                layer.attn_k_norm_weight.data<bf16_t>(),
                ring_entries.data(), chunk_slots, max_slot_rows,
                kv_heads, head_dim, capacity, layer_offset,
                config.rms_norm_eps, config.rope_theta, inv_freq, stream);
            if (err != hipSuccess) {
                return Status::hip_error("dflash2 multi tap context norm rope append",
                                         hipGetErrorString(err), __FILE__, __LINE__);
            }
        }
        const uint32_t window = static_cast<uint32_t>(config.sliding_window);
        for (std::size_t ci : chunk_indices) {
            DFlash2ContextState& context = *slots[ci].context;
            context.length = std::min(window, context.length + slots[ci].rows);
            context.next_position += slots[ci].rows;
        }
    }
    return Status::make_ok();
}

Status dflash2_append_target_taps(
    DFlash2Executor& executor,
    DFlash2ContextState& context,
    const bf16_t* const* target_taps,
    uint32_t tap_count,
    uint32_t rows,
    uint32_t position_start,
    hipStream_t stream,
    bool prefill) {
    if (!executor.initialized) {
        return Status::invalid_state("dflash2 executor not initialized", __FILE__, __LINE__);
    }
    if (!context.initialized) {
        return Status::invalid_state("dflash2 context state not initialized", __FILE__,
                                     __LINE__);
    }
    if (target_taps == nullptr) {
        return Status::invalid_argument("dflash2 target taps are null", __FILE__, __LINE__);
    }
    if (!executor.config || tap_count != executor.config->num_target_layer_ids) {
        return Status::invalid_argument("dflash2 target tap count mismatch", __FILE__, __LINE__);
    }
    if (rows == 0u) {
        return Status::make_ok();
    }
    if (position_start != context.next_position) {
        return Status::invalid_argument("dflash2 tap append is not contiguous", __FILE__,
                                        __LINE__);
    }
    if (executor.config == nullptr) {
        return Status::invalid_state("dflash2 executor has no config", __FILE__, __LINE__);
    }
    const uint32_t hidden = static_cast<uint32_t>(executor.config->hidden_size);
    std::array<const bf16_t*, shelf::kernel::kDFlash2MaxTargetTaps> ptrs{};
    uint32_t offset = 0u;
    while (offset < rows) {
        const uint32_t limit = std::min(executor.max_context_rows,
            prefill ? static_cast<uint32_t>(executor.target_feature.dim(0)) : executor.max_rows);
        if (limit == 0u) {
            return Status::invalid_argument("invalid tap capacity", __FILE__, __LINE__);
        }
        const uint32_t n = std::min(limit, rows - offset);
        for (uint32_t t = 0; t < tap_count; ++t) {
            if (target_taps[t] == nullptr) {
                return Status::invalid_argument("dflash2 target tap is null", __FILE__,
                                                __LINE__);
            }
            ptrs[t] = target_taps[t] + static_cast<std::size_t>(offset) * hidden;
        }
        Status st = dflash2_project_target_features(executor, ptrs.data(), tap_count, n, stream);
        if (!st.ok()) return st;
        st = dflash2_context_append(executor, context,
                                    executor.target_feature.data<bf16_t>(), n,
                                    position_start + offset, stream);
        if (!st.ok()) return st;
        offset += n;
    }
    return Status::make_ok();
}

}
