#include <shelf/models/qwen4/clef/clef_head_executor.h>
#include <shelf/models/qwen4/clef/clef_head_kernels.h>

#include <shelf/inference/execution/gemm_lt.h>
#include <shelf/kernels/optimized/linear/bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

namespace shelf::qwen4::clef {
namespace {

inline constexpr std::size_t kClefScratchAlign = 256u;

std::size_t align_up(std::size_t value, std::size_t alignment) noexcept {
    return (value + alignment - 1u) & ~(alignment - 1u);
}

template <typename T>
Status alloc_tensor_2d(
    gpu::GpuArena& arena,
    std::size_t rows,
    std::size_t cols,
    gpu::Tensor& out,
    std::size_t& total_bytes) {
    const std::size_t bytes = rows * cols * sizeof(T);
    auto view = arena.allocate_aligned(bytes, kClefScratchAlign);
    if (!view.ok()) return view.status();
    auto tensor = gpu::Tensor::create<T>(view.release(), {rows, cols}, {cols, 1u});
    if (!tensor.ok()) return tensor.status();
    out = tensor.release();
    total_bytes += align_up(bytes, kClefScratchAlign);
    return Status::make_ok();
}

template <typename T>
Status alloc_tensor_1d(
    gpu::GpuArena& arena,
    std::size_t count,
    gpu::Tensor& out,
    std::size_t& total_bytes) {
    const std::size_t bytes = count * sizeof(T);
    auto view = arena.allocate_aligned(bytes, kClefScratchAlign);
    if (!view.ok()) return view.status();
    auto tensor = gpu::Tensor::create<T>(view.release(), {count}, {1u});
    if (!tensor.ok()) return tensor.status();
    out = tensor.release();
    total_bytes += align_up(bytes, kClefScratchAlign);
    return Status::make_ok();
}

Status clef_gemm_bf16(
    const bf16_t* weight,
    const bf16_t* input,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t out_features,
    std::uint32_t k,
    hipStream_t stream) {
    hipError_t err = hipErrorNotSupported;
    if (rows >= 128u) {
        err = ::shelf::execution::gemm_bf16_lt(
            weight, input, output, rows, out_features, k, k, out_features, true, stream);
    }
    if (err == hipErrorNotSupported) {
        const ::shelf::kernel::Bf16GemmConfig cfg{::shelf::kernel::Bf16GemmConfigId::Wmma};
        err = ::shelf::kernel::launch_gemm_bf16(
            cfg, weight, input, output, ::shelf::kernel::Bf16GemmOutputDType::BF16,
            rows, out_features, k, k, out_features, stream);
    }
    if (err != hipSuccess) {
        return Status::hip_error("clef_gemm_bf16", hipGetErrorString(err), __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Status upload_u32_vec(const std::vector<std::uint32_t>& host, gpu::Tensor& dev, hipStream_t stream) {
    if (host.empty()) return Status::make_ok();
    const hipError_t err = hipMemcpyAsync(
        dev.data<void>(), host.data(), host.size() * sizeof(std::uint32_t),
        hipMemcpyHostToDevice, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef u32 metadata upload", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

}

std::size_t ClefHeadExecutor::scratch_bytes(
    const ClefHeadConfig& config,
    std::uint32_t max_prompt_tokens) noexcept {
    const std::size_t n = max_prompt_tokens;
    const std::size_t e = config.hidden_size;
    const std::size_t w = config.width;
    const std::size_t f = config.feedforward;
    const std::size_t q = kClefMaxQuestions;
    const std::size_t o = kClefMaxOptions;
    auto bf = [](std::size_t elems) noexcept {
        return align_up(elems * sizeof(bf16_t), kClefScratchAlign);
    };
    auto u32 = [](std::size_t elems) noexcept {
        return align_up(elems * sizeof(std::uint32_t), kClefScratchAlign);
    };
    auto f32 = [](std::size_t elems) noexcept {
        return align_up(elems * sizeof(float), kClefScratchAlign);
    };
    std::size_t total = 0u;
    total += bf(n * e);
    total += 4u * bf(n * w);
    total += bf(q * e) + 2u * bf(o * e);
    total += 2u * bf(o * w) + bf(q * w);
    total += 5u * bf(o * w) + bf(o * f);
    total += bf(q * w) + bf(w) + 2u * bf(q * w);
    total += 2u * bf(q * w) + bf(3u * q * w) + 2u * bf(q * w) + bf(q * f);
    total += bf(q * w) + bf(o * w) + bf(o * 4u * w) + bf(o * w);
    total += 3u * f32(o);
    total += 2u * u32(q) + 3u * u32(o) + u32(q + 1u) + u32(q) +
             u32(kClefMaxLexTokens) + u32(o + 1u);
    return total;
}

Result<ClefHeadExecutor> ClefHeadExecutor::create(
    const ClefHeadGpuWeights* weights,
    std::uint32_t max_prompt_tokens,
    gpu::GpuArena& arena) {
    if (weights == nullptr || max_prompt_tokens == 0u) {
        return Status::invalid_argument("invalid ClefHeadExecutor arguments", __FILE__, __LINE__);
    }
    const ClefHeadConfig& cfg = weights->config;
    Status st = validate_clef_head_config(cfg);
    if (!st.ok()) return st;

    ClefHeadExecutor exec;
    exec.weights_ = weights;
    exec.max_prompt_tokens_ = max_prompt_tokens;

    const std::size_t n = max_prompt_tokens;
    const std::size_t e = cfg.hidden_size;
    const std::size_t w = cfg.width;
    const std::size_t f = cfg.feedforward;
    const std::size_t q = kClefMaxQuestions;
    const std::size_t o = kClefMaxOptions;
    std::size_t bytes = 0u;

    st = alloc_tensor_2d<bf16_t>(arena, n, e, exec.hn_all_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, n, w, exec.mem_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, n, w, exec.mem_normed_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, n, w, exec.k_mem_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, n, w, exec.v_mem_, bytes);
    if (!st.ok()) return st;

    st = alloc_tensor_2d<bf16_t>(arena, q, e, exec.q_vecs_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, e, exec.opt_ctx_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, e, exec.opt_lex_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.opt_ctx_proj_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.opt_lex_proj_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.opt_q_proj_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.routed_opts_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.opt_normed_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.opt_q_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.opt_attn_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.opt_proj_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, f, exec.opt_ff1_, bytes);
    if (!st.ok()) return st;

    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.base_fields_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, 1u, w, exec.global_proj_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.opt_summary_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.opt_summary_normed_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.fields_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.field_normed_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, 3u * q, w, exec.field_qkv_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.field_attn_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.field_proj_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, q, f, exec.field_ff1_, bytes);
    if (!st.ok()) return st;

    st = alloc_tensor_2d<bf16_t>(arena, q, w, exec.fields_final_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.options_final_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, 4u * w, exec.scorer_feat_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_2d<bf16_t>(arena, o, w, exec.scorer_hidden_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<float>(arena, o, exec.prior_cos_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<float>(arena, o, exec.joint_cos_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<float>(arena, o, exec.logits_dev_, bytes);
    if (!st.ok()) return st;

    st = alloc_tensor_1d<std::uint32_t>(arena, q, exec.q_span_begins_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<std::uint32_t>(arena, q, exec.q_span_ends_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<std::uint32_t>(arena, o, exec.opt_span_begins_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<std::uint32_t>(arena, o, exec.opt_span_ends_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<std::uint32_t>(arena, o, exec.opt_to_q_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<std::uint32_t>(arena, q + 1u, exec.opt_cu_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<std::uint32_t>(arena, q, exec.type_ids_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<std::int32_t>(arena, kClefMaxLexTokens, exec.lex_ids_, bytes);
    if (!st.ok()) return st;
    st = alloc_tensor_1d<std::uint32_t>(arena, o + 1u, exec.lex_offsets_, bytes);
    if (!st.ok()) return st;

    exec.scratch_bytes_ = bytes;
    return exec;
}

Status ClefHeadExecutor::normalize_hidden_chunk(
    const bf16_t* raw_hidden,
    std::uint32_t dst_offset,
    std::uint32_t rows,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (weights_ == nullptr || raw_hidden == nullptr ||
        dst_offset > max_prompt_tokens_ || rows > max_prompt_tokens_ - dst_offset) {
        return Status::invalid_argument("invalid normalize_hidden_chunk range",
                                        __FILE__, __LINE__);
    }
    const std::uint32_t e = weights_->config.hidden_size;
    bf16_t* dst = hn_all_.data<bf16_t>() + static_cast<std::size_t>(dst_offset) * e;
    const hipError_t err = launch_clef_layernorm_bf16(
        raw_hidden, weights_->hidden_norm.weight.data<bf16_t>(),
        weights_->hidden_norm.bias.data<bf16_t>(), dst, rows, e, kClefLayerNormEps, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef hidden_norm launch", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<std::vector<std::vector<float>>> ClefHeadExecutor::forward_normalized(
    std::uint32_t seq_len,
    const ClefDecideRequest& request,
    const bf16_t* lm_head_weight,
    std::size_t vocab_size,
    hipStream_t stream,
    double* out_head_ms) {
    if (weights_ == nullptr || lm_head_weight == nullptr || vocab_size == 0u) {
        return Status::invalid_state("ClefHeadExecutor not initialized", __FILE__, __LINE__);
    }
    if (seq_len == 0u || seq_len > max_prompt_tokens_ || seq_len != request.input_ids.size()) {
        return Status::invalid_argument("seq_len mismatch in forward_normalized",
                                        __FILE__, __LINE__);
    }
    const Status valid = validate_clef_decide_request(request, max_prompt_tokens_, vocab_size);
    if (!valid.ok()) return valid;
    const auto t0 = std::chrono::steady_clock::now();

    const ClefHeadConfig& cfg = weights_->config;
    const std::uint32_t n = seq_len;
    const std::uint32_t e = cfg.hidden_size;
    const std::uint32_t w = cfg.width;
    const std::uint32_t h = cfg.heads;
    const std::uint32_t hd = cfg.head_dim();
    const std::uint32_t f = cfg.feedforward;
    const std::uint32_t q_count = static_cast<std::uint32_t>(request.questions.size());

    std::vector<std::uint32_t> q_begins;
    std::vector<std::uint32_t> q_ends;
    std::vector<std::uint32_t> opt_begins;
    std::vector<std::uint32_t> opt_ends;
    std::vector<std::uint32_t> opt_to_q;
    std::vector<std::uint32_t> opt_cu;
    std::vector<std::uint32_t> type_ids;
    std::vector<std::int32_t> lex_ids;
    std::vector<std::uint32_t> lex_offsets;

    q_begins.reserve(q_count);
    q_ends.reserve(q_count);
    opt_cu.reserve(q_count + 1u);
    type_ids.reserve(q_count);
    opt_cu.push_back(0u);
    lex_offsets.push_back(0u);

    for (std::uint32_t qi = 0u; qi < q_count; ++qi) {
        const ClefQuestionSpec& qs = request.questions[qi];
        q_begins.push_back(qs.question_span.begin);
        q_ends.push_back(qs.question_span.end);
        type_ids.push_back(qs.type_id);
        for (const ClefSpan& span : qs.option_spans) {
            opt_begins.push_back(span.begin);
            opt_ends.push_back(span.end);
            opt_to_q.push_back(qi);
            for (std::uint32_t t = span.begin; t < span.end; ++t) {
                lex_ids.push_back(request.input_ids[t]);
            }
            lex_offsets.push_back(static_cast<std::uint32_t>(lex_ids.size()));
        }
        opt_cu.push_back(static_cast<std::uint32_t>(opt_to_q.size()));
    }
    const std::uint32_t o_count = static_cast<std::uint32_t>(opt_to_q.size());

    Status st = upload_u32_vec(q_begins, q_span_begins_, stream);
    if (!st.ok()) return st;
    st = upload_u32_vec(q_ends, q_span_ends_, stream);
    if (!st.ok()) return st;
    st = upload_u32_vec(opt_begins, opt_span_begins_, stream);
    if (!st.ok()) return st;
    st = upload_u32_vec(opt_ends, opt_span_ends_, stream);
    if (!st.ok()) return st;
    st = upload_u32_vec(opt_to_q, opt_to_q_, stream);
    if (!st.ok()) return st;
    st = upload_u32_vec(opt_cu, opt_cu_, stream);
    if (!st.ok()) return st;
    st = upload_u32_vec(type_ids, type_ids_, stream);
    if (!st.ok()) return st;
    st = upload_u32_vec(lex_offsets, lex_offsets_, stream);
    if (!st.ok()) return st;
    if (!lex_ids.empty()) {
        const hipError_t herr = hipMemcpyAsync(
            lex_ids_.data<void>(), lex_ids.data(),
            lex_ids.size() * sizeof(std::int32_t), hipMemcpyHostToDevice, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("clef lex_ids upload", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
    }

    const bf16_t* hn = hn_all_.data<bf16_t>();
    const bf16_t* global_vec = hn + static_cast<std::size_t>(n - 1u) * e;

    st = clef_gemm_bf16(weights_->memory_projection.data<bf16_t>(), hn, mem_.data<bf16_t>(),
                        n, w, e, stream);
    if (!st.ok()) return st;

    hipError_t err = launch_clef_span_mean_bf16(
        hn, q_span_begins_.data<std::uint32_t>(), q_span_ends_.data<std::uint32_t>(),
        q_vecs_.data<bf16_t>(), q_count, e, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef q span mean", hipGetErrorString(err), __FILE__, __LINE__);
    }
    err = launch_clef_span_mean_bf16(
        hn, opt_span_begins_.data<std::uint32_t>(), opt_span_ends_.data<std::uint32_t>(),
        opt_ctx_.data<bf16_t>(), o_count, e, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef opt ctx span mean", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    err = launch_clef_lex_span_mean_bf16(
        lm_head_weight, lex_ids_.data<std::int32_t>(), lex_offsets_.data<std::uint32_t>(),
        opt_lex_.data<bf16_t>(), o_count, e, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef opt lex span mean", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    st = clef_gemm_bf16(weights_->option_context_projection.data<bf16_t>(),
                        opt_ctx_.data<bf16_t>(), opt_ctx_proj_.data<bf16_t>(),
                        o_count, w, e, stream);
    if (!st.ok()) return st;
    st = clef_gemm_bf16(weights_->option_lexical_projection.data<bf16_t>(),
                        opt_lex_.data<bf16_t>(), opt_lex_proj_.data<bf16_t>(),
                        o_count, w, e, stream);
    if (!st.ok()) return st;
    st = clef_gemm_bf16(weights_->option_question_projection.data<bf16_t>(),
                        q_vecs_.data<bf16_t>(), opt_q_proj_.data<bf16_t>(),
                        q_count, w, e, stream);
    if (!st.ok()) return st;

    err = launch_clef_init_option_queries_bf16(
        opt_ctx_proj_.data<bf16_t>(), opt_lex_proj_.data<bf16_t>(), opt_q_proj_.data<bf16_t>(),
        opt_to_q_.data<std::uint32_t>(), routed_opts_.data<bf16_t>(), o_count, w, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef init option queries", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    for (const ClefEvidenceLayerGpu& el : weights_->evidence_layers) {
        err = launch_clef_layernorm_bf16(
            routed_opts_.data<bf16_t>(), el.query_norm.weight.data<bf16_t>(),
            el.query_norm.bias.data<bf16_t>(), opt_normed_.data<bf16_t>(),
            o_count, w, kClefLayerNormEps, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev query norm", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        err = launch_clef_layernorm_bf16(
            mem_.data<bf16_t>(), el.memory_norm.weight.data<bf16_t>(),
            el.memory_norm.bias.data<bf16_t>(), mem_normed_.data<bf16_t>(),
            n, w, kClefLayerNormEps, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev memory norm", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }

        const bf16_t* w_q = el.attn_in_proj.weight.data<bf16_t>();
        const bf16_t* w_k = w_q + static_cast<std::size_t>(w) * w;
        const bf16_t* w_v = w_k + static_cast<std::size_t>(w) * w;
        const bf16_t* b_q = el.attn_in_proj.bias.data<bf16_t>();
        const bf16_t* b_k = b_q + w;
        const bf16_t* b_v = b_k + w;

        st = clef_gemm_bf16(w_q, opt_normed_.data<bf16_t>(), opt_q_.data<bf16_t>(),
                            o_count, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            opt_q_.data<bf16_t>(), b_q, nullptr, opt_q_.data<bf16_t>(),
            o_count, w, false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev q bias", hipGetErrorString(err), __FILE__, __LINE__);
        }

        st = clef_gemm_bf16(w_k, mem_normed_.data<bf16_t>(), k_mem_.data<bf16_t>(),
                            n, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            k_mem_.data<bf16_t>(), b_k, nullptr, k_mem_.data<bf16_t>(),
            n, w, false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev k bias", hipGetErrorString(err), __FILE__, __LINE__);
        }

        st = clef_gemm_bf16(w_v, mem_normed_.data<bf16_t>(), v_mem_.data<bf16_t>(),
                            n, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            v_mem_.data<bf16_t>(), b_v, nullptr, v_mem_.data<bf16_t>(),
            n, w, false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev v bias", hipGetErrorString(err), __FILE__, __LINE__);
        }

        err = launch_clef_mha_bf16(
            opt_q_.data<bf16_t>(), k_mem_.data<bf16_t>(), v_mem_.data<bf16_t>(),
            opt_attn_.data<bf16_t>(), o_count, n, h, hd, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev mha", hipGetErrorString(err), __FILE__, __LINE__);
        }

        st = clef_gemm_bf16(el.attn_out_proj.weight.data<bf16_t>(), opt_attn_.data<bf16_t>(),
                            opt_proj_.data<bf16_t>(), o_count, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            opt_proj_.data<bf16_t>(), el.attn_out_proj.bias.data<bf16_t>(),
            routed_opts_.data<bf16_t>(), routed_opts_.data<bf16_t>(),
            o_count, w, false, true, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev out res", hipGetErrorString(err), __FILE__, __LINE__);
        }

        err = launch_clef_layernorm_bf16(
            routed_opts_.data<bf16_t>(), el.ff_norm.weight.data<bf16_t>(),
            el.ff_norm.bias.data<bf16_t>(), opt_normed_.data<bf16_t>(),
            o_count, w, kClefLayerNormEps, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev ff norm", hipGetErrorString(err), __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(el.ff_0.weight.data<bf16_t>(), opt_normed_.data<bf16_t>(),
                            opt_ff1_.data<bf16_t>(), o_count, f, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            opt_ff1_.data<bf16_t>(), el.ff_0.bias.data<bf16_t>(), nullptr,
            opt_ff1_.data<bf16_t>(), o_count, f, true, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev ff0 gelu", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(el.ff_3.weight.data<bf16_t>(), opt_ff1_.data<bf16_t>(),
                            opt_proj_.data<bf16_t>(), o_count, w, f, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            opt_proj_.data<bf16_t>(), el.ff_3.bias.data<bf16_t>(),
            routed_opts_.data<bf16_t>(), routed_opts_.data<bf16_t>(),
            o_count, w, false, true, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef ev ff3 res", hipGetErrorString(err), __FILE__, __LINE__);
        }
    }

    st = clef_gemm_bf16(weights_->question_projection.data<bf16_t>(), q_vecs_.data<bf16_t>(),
                        base_fields_.data<bf16_t>(), q_count, w, e, stream);
    if (!st.ok()) return st;
    err = launch_clef_option_summary_pool_bf16(
        routed_opts_.data<bf16_t>(), base_fields_.data<bf16_t>(),
        opt_cu_.data<std::uint32_t>(), opt_summary_.data<bf16_t>(), q_count, w, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef option summary pool", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    err = launch_clef_layernorm_bf16(
        opt_summary_.data<bf16_t>(), weights_->option_summary_norm.weight.data<bf16_t>(),
        weights_->option_summary_norm.bias.data<bf16_t>(), opt_summary_normed_.data<bf16_t>(),
        q_count, w, kClefLayerNormEps, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef option summary norm", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    st = clef_gemm_bf16(weights_->global_projection.data<bf16_t>(), global_vec,
                        global_proj_.data<bf16_t>(), 1u, w, e, stream);
    if (!st.ok()) return st;
    err = launch_clef_init_fields_bf16(
        base_fields_.data<bf16_t>(), opt_summary_normed_.data<bf16_t>(),
        global_proj_.data<bf16_t>(), weights_->type_embedding.data<bf16_t>(),
        type_ids_.data<std::uint32_t>(), fields_.data<bf16_t>(), q_count, w, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef init fields", hipGetErrorString(err), __FILE__, __LINE__);
    }

    bf16_t* fq_buf = field_qkv_.data<bf16_t>();
    bf16_t* fk_buf = fq_buf + static_cast<std::size_t>(kClefMaxQuestions) * w;
    bf16_t* fv_buf = fk_buf + static_cast<std::size_t>(kClefMaxQuestions) * w;

    for (const ClefDecoderLayerGpu& dl : weights_->layers) {
        err = launch_clef_layernorm_bf16(
            fields_.data<bf16_t>(), dl.norm1.weight.data<bf16_t>(),
            dl.norm1.bias.data<bf16_t>(), field_normed_.data<bf16_t>(),
            q_count, w, kClefLayerNormEps, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec norm1", hipGetErrorString(err), __FILE__, __LINE__);
        }
        const bf16_t* sw_q = dl.self_attn_in_proj.weight.data<bf16_t>();
        const bf16_t* sw_k = sw_q + static_cast<std::size_t>(w) * w;
        const bf16_t* sw_v = sw_k + static_cast<std::size_t>(w) * w;
        const bf16_t* sb_q = dl.self_attn_in_proj.bias.data<bf16_t>();
        const bf16_t* sb_k = sb_q + w;
        const bf16_t* sb_v = sb_k + w;

        st = clef_gemm_bf16(sw_q, field_normed_.data<bf16_t>(), fq_buf, q_count, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(fq_buf, sb_q, nullptr, fq_buf, q_count, w,
                                            false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec sa q bias", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(sw_k, field_normed_.data<bf16_t>(), fk_buf, q_count, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(fk_buf, sb_k, nullptr, fk_buf, q_count, w,
                                            false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec sa k bias", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(sw_v, field_normed_.data<bf16_t>(), fv_buf, q_count, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(fv_buf, sb_v, nullptr, fv_buf, q_count, w,
                                            false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec sa v bias", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        err = launch_clef_mha_bf16(fq_buf, fk_buf, fv_buf, field_attn_.data<bf16_t>(),
                                   q_count, q_count, h, hd, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec self attn", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(dl.self_attn_out_proj.weight.data<bf16_t>(),
                            field_attn_.data<bf16_t>(), field_proj_.data<bf16_t>(),
                            q_count, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            field_proj_.data<bf16_t>(), dl.self_attn_out_proj.bias.data<bf16_t>(),
            fields_.data<bf16_t>(), fields_.data<bf16_t>(), q_count, w, false, true, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec sa out", hipGetErrorString(err), __FILE__, __LINE__);
        }

        err = launch_clef_layernorm_bf16(
            fields_.data<bf16_t>(), dl.norm2.weight.data<bf16_t>(),
            dl.norm2.bias.data<bf16_t>(), field_normed_.data<bf16_t>(),
            q_count, w, kClefLayerNormEps, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec norm2", hipGetErrorString(err), __FILE__, __LINE__);
        }
        const bf16_t* cw_q = dl.cross_attn_in_proj.weight.data<bf16_t>();
        const bf16_t* cw_k = cw_q + static_cast<std::size_t>(w) * w;
        const bf16_t* cw_v = cw_k + static_cast<std::size_t>(w) * w;
        const bf16_t* cb_q = dl.cross_attn_in_proj.bias.data<bf16_t>();
        const bf16_t* cb_k = cb_q + w;
        const bf16_t* cb_v = cb_k + w;

        st = clef_gemm_bf16(cw_q, field_normed_.data<bf16_t>(), fq_buf, q_count, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(fq_buf, cb_q, nullptr, fq_buf, q_count, w,
                                            false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec ca q bias", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(cw_k, mem_.data<bf16_t>(), k_mem_.data<bf16_t>(), n, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(k_mem_.data<bf16_t>(), cb_k, nullptr,
                                            k_mem_.data<bf16_t>(), n, w, false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec ca k bias", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(cw_v, mem_.data<bf16_t>(), v_mem_.data<bf16_t>(), n, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(v_mem_.data<bf16_t>(), cb_v, nullptr,
                                            v_mem_.data<bf16_t>(), n, w, false, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec ca v bias", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        err = launch_clef_mha_bf16(fq_buf, k_mem_.data<bf16_t>(), v_mem_.data<bf16_t>(),
                                   field_attn_.data<bf16_t>(), q_count, n, h, hd, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec cross attn", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(dl.cross_attn_out_proj.weight.data<bf16_t>(),
                            field_attn_.data<bf16_t>(), field_proj_.data<bf16_t>(),
                            q_count, w, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            field_proj_.data<bf16_t>(), dl.cross_attn_out_proj.bias.data<bf16_t>(),
            fields_.data<bf16_t>(), fields_.data<bf16_t>(), q_count, w, false, true, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec ca out", hipGetErrorString(err), __FILE__, __LINE__);
        }

        err = launch_clef_layernorm_bf16(
            fields_.data<bf16_t>(), dl.norm3.weight.data<bf16_t>(),
            dl.norm3.bias.data<bf16_t>(), field_normed_.data<bf16_t>(),
            q_count, w, kClefLayerNormEps, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec norm3", hipGetErrorString(err), __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(dl.linear1.weight.data<bf16_t>(), field_normed_.data<bf16_t>(),
                            field_ff1_.data<bf16_t>(), q_count, f, w, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            field_ff1_.data<bf16_t>(), dl.linear1.bias.data<bf16_t>(), nullptr,
            field_ff1_.data<bf16_t>(), q_count, f, true, false, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec linear1 gelu", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
        st = clef_gemm_bf16(dl.linear2.weight.data<bf16_t>(), field_ff1_.data<bf16_t>(),
                            field_proj_.data<bf16_t>(), q_count, w, f, stream);
        if (!st.ok()) return st;
        err = launch_clef_bias_act_res_bf16(
            field_proj_.data<bf16_t>(), dl.linear2.bias.data<bf16_t>(),
            fields_.data<bf16_t>(), fields_.data<bf16_t>(), q_count, w, false, true, stream);
        if (err != hipSuccess) {
            return Status::hip_error("clef dec linear2 res", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        }
    }

    err = launch_clef_layernorm_bf16(
        fields_.data<bf16_t>(), weights_->field_norm.weight.data<bf16_t>(),
        weights_->field_norm.bias.data<bf16_t>(), fields_final_.data<bf16_t>(),
        q_count, w, kClefLayerNormEps, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef field_norm", hipGetErrorString(err), __FILE__, __LINE__);
    }
    err = launch_clef_layernorm_bf16(
        routed_opts_.data<bf16_t>(), weights_->option_norm.weight.data<bf16_t>(),
        weights_->option_norm.bias.data<bf16_t>(), options_final_.data<bf16_t>(),
        o_count, w, kClefLayerNormEps, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef option_norm", hipGetErrorString(err), __FILE__, __LINE__);
    }

    err = launch_clef_scorer_prep_bf16(
        fields_final_.data<bf16_t>(), options_final_.data<bf16_t>(),
        q_vecs_.data<bf16_t>(), global_vec, opt_lex_.data<bf16_t>(),
        opt_to_q_.data<std::uint32_t>(), scorer_feat_.data<bf16_t>(),
        prior_cos_.data<float>(), joint_cos_.data<float>(), o_count, w, e, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef scorer prep", hipGetErrorString(err), __FILE__, __LINE__);
    }
    st = clef_gemm_bf16(weights_->residual_scorer_0.weight.data<bf16_t>(),
                        scorer_feat_.data<bf16_t>(), scorer_hidden_.data<bf16_t>(),
                        o_count, w, 4u * w, stream);
    if (!st.ok()) return st;
    err = launch_clef_bias_act_res_bf16(
        scorer_hidden_.data<bf16_t>(), weights_->residual_scorer_0.bias.data<bf16_t>(), nullptr,
        scorer_hidden_.data<bf16_t>(), o_count, w, true, false, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef scorer0 gelu", hipGetErrorString(err), __FILE__, __LINE__);
    }

    const float log100 = std::log(100.0f);
    const float prior_scale = std::exp(std::min(weights_->prior_logit_scale, log100));
    const float joint_scale = std::exp(std::min(weights_->joint_logit_scale, log100));
    const float res_gate = 1.0f / (1.0f + std::exp(-weights_->residual_gate));

    err = launch_clef_scorer_combine_f32(
        scorer_hidden_.data<bf16_t>(), weights_->residual_scorer_3.weight.data<bf16_t>(),
        weights_->residual_scorer_3.bias.data<bf16_t>(), prior_cos_.data<float>(),
        joint_cos_.data<float>(), prior_scale, joint_scale, res_gate,
        logits_dev_.data<float>(), o_count, w, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef scorer combine", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }

    std::vector<float> flat_logits(o_count, 0.0f);
    err = hipMemcpyAsync(
        flat_logits.data(), logits_dev_.data<float>(),
        static_cast<std::size_t>(o_count) * sizeof(float), hipMemcpyDeviceToHost, stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef logits d2h", hipGetErrorString(err), __FILE__, __LINE__);
    }
    err = hipStreamSynchronize(stream);
    if (err != hipSuccess) {
        return Status::hip_error("clef stream sync", hipGetErrorString(err), __FILE__, __LINE__);
    }

    if (!std::all_of(flat_logits.begin(), flat_logits.end(),
                     [](float x) { return std::isfinite(x); })) {
        return Status::invalid_state("non-finite Clef logits", __FILE__, __LINE__);
    }
    if (out_head_ms != nullptr) {
        const auto t1 = std::chrono::steady_clock::now();
        *out_head_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    std::vector<std::vector<float>> out(q_count);
    for (std::uint32_t qi = 0u; qi < q_count; ++qi) {
        out[qi].assign(flat_logits.begin() + opt_cu[qi], flat_logits.begin() + opt_cu[qi + 1u]);
    }
    return out;
}

std::size_t ClefHeadRuntime::total_reserve_bytes(
    const ClefHeadConfig& config,
    std::uint32_t max_prompt_tokens,
    std::uint32_t cache_pages,
    std::uint32_t page_tokens) noexcept {
    return clef_head_weights_bytes(config) +
           ClefHeadExecutor::scratch_bytes(config, max_prompt_tokens) +
           ClefHiddenCache::required_bytes(cache_pages, page_tokens, config.hidden_size);
}

}
