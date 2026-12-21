#include <shelf/inference/execution/sampling_dispatch.h>
#include <shelf/inference/execution/program_executor.h>
#include <shelf/kernels/optimized/sampling.h>
#include <shelf/kernels/optimized/stochastic_sampling.h>
#include <shelf/kernels/optimized/radix_topn.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/inference/execution/decode_perf_stats.h>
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
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace shelf::execution {

SamplingChoice sampling_choice(const HostExecutionContext& ctx, uint32_t vocab) {
    SamplingSelectorInput si;
    si.vocab_size = vocab;
    si.outputs = ctx.actual_outputs;
    si.sampled_outputs = ctx.actual_sampled_outputs;
    si.stochastic_outputs = ctx.actual_stochastic_outputs;
    si.scratch_pair_capacity =
        ctx.scratch != nullptr ? (ctx.scratch_floats / 2u) : 0u;
    si.stochastic_topk_eligible = ctx.stochastic_topk_eligible;
    si.stochastic_top_k = ctx.stochastic_top_k;
    si.stochastic_topk_workspace =
        ctx.stochastic_topk_ids != nullptr && ctx.stochastic_topk_logits != nullptr &&
        ctx.stochastic_topk_scratch != nullptr && ctx.stochastic_topk_scratch_bytes > 0u;

    return select_sampling_implementation(si);
}

Status apply_sampling_presence(const HostExecutionContext& ctx, const HostResolvedValue& in,
                               uint32_t vocab, hipStream_t stream) {
    ::shelf::kernel::PresencePenaltyKernelArgs pargs;
    pargs.logits = static_cast<float*>(in.ptr);
    pargs.sampling = ctx.presence_rows;
    pargs.token_ids = ctx.batch_token_ids;
    pargs.output_rows = ctx.device_output_rows;
    pargs.tree_row_parent = ctx.spec.tree_row_parent;
    pargs.outputs = ctx.actual_outputs;
    pargs.vocab_size = vocab;
    pargs.logits_row_stride = in.row_stride;
    const hipError_t perr =
        ::shelf::kernel::launch_apply_presence_penalty_f32(pargs, stream);
    if (perr != hipSuccess)
        return Status::hip_error("presence penalty launch",
                                 hipGetErrorString(perr), __FILE__, __LINE__);
    record_physical_launch(1);
    return Status::make_ok();
}

Status apply_sampling_ja_langmix_guard(const HostExecutionContext& ctx, const HostResolvedValue& in,
                                       uint32_t vocab, hipStream_t stream) {
    if (!::shelf::runtime::ja_langmix_guard_enabled()) return Status::make_ok();
    if (vocab == 0u)
        return Status::invalid_argument("ja langmix guard vocab is zero", __FILE__, __LINE__);

    const uint8_t* d_classes = ::shelf::runtime::ja_langmix_device_classes();
    const uint32_t guard_vocab = ::shelf::runtime::ja_langmix_device_vocab_size();
    const bool table_ready = d_classes != nullptr && guard_vocab >= vocab;
    const auto plan = ::shelf::runtime::plan_ja_langmix_guard(true, table_ready);
    if (plan.warn_skipped) {
        static std::atomic<bool> warned_table_mismatch{false};
        if (!warned_table_mismatch.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[ja_langmix_guard] WARNING: skipped because device class table is unavailable or smaller than vocab (ptr=%p, guard_vocab=%u, vocab=%u)\n",
                         static_cast<const void*>(d_classes), guard_vocab, vocab);
        }
    }
    if (!plan.launch) return Status::make_ok();

    const auto& gcfg = ::shelf::runtime::ja_langmix_guard_config();
    ::shelf::kernel::JaLangMixGuardKernelArgs gargs;
    gargs.logits = static_cast<float*>(in.ptr);
    gargs.sampling = ctx.output_sampling_params;
    gargs.token_classes = d_classes;
    gargs.outputs = ctx.actual_outputs;
    gargs.vocab_size = vocab;
    gargs.logits_row_stride = in.row_stride;
    gargs.tau_hanzi = gcfg.tau_hanzi;
    gargs.delta_hanzi = gcfg.delta_hanzi;
    gargs.tau_other = gcfg.tau_other;
    gargs.delta_other = gcfg.delta_other;
    const hipError_t gerr =
        ::shelf::kernel::launch_apply_ja_langmix_guard_f32(gargs, stream);
    if (gerr != hipSuccess)
        return Status::hip_error("ja langmix guard launch",
                                 hipGetErrorString(gerr), __FILE__, __LINE__);
    record_physical_launch(1);
    return Status::make_ok();
}

namespace {

using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueRowDomain;

constexpr OptimizedLaunchResult kNone{OptimizedLaunchKind::NotApplicable};

Result<OptimizedLaunchResult> run_sampling_f32(
    float* logits, uint32_t logits_row_stride, uint32_t vocab,
    int32_t* sampled_out, HostExecutionContext& ctx, hipStream_t stream,
    bool allow_generic_fallback) {
    if (logits == nullptr || sampled_out == nullptr || vocab == 0u ||
        logits_row_stride < vocab) {
        return kNone;
    }
    const uint32_t outputs = ctx.actual_outputs;
    if (outputs == 0u)
        return OptimizedLaunchResult{OptimizedLaunchKind::NotApplicable};
    if (ctx.output_sampling_params == nullptr) return kNone;

    const uint32_t sampled = ctx.actual_sampled_outputs;
    if (sampled > outputs) return kNone;

    HostResolvedValue in{};
    in.ptr = logits;
    in.row_stride = logits_row_stride;
    in.feature_count = vocab;
    in.dtype = ValueDType::F32;
    in.row_domain = ValueRowDomain::OUTPUT_ROWS;

    SamplingChoice choice = sampling_choice(ctx, vocab);
    bool has_token_bitmask = false;
    for (uint32_t i = 0; i < ctx.staged_request_count; ++i) {
        if (ctx.staged_requests[i].sampling.token_bitmask != nullptr) {
            has_token_bitmask = true;
            const uint32_t stride = ctx.staged_requests[i].sampling.token_bitmask_row_stride;
            if (stride != 0u && stride < (vocab + 31u) / 32u) {
                return Status::invalid_argument("token bitmask row stride is too small",
                                                __FILE__, __LINE__);
            }
        }
    }
    if (choice.implementation == SamplingImplementation::Correctness) {
        if (allow_generic_fallback) {
            choice.implementation = ctx.actual_stochastic_outputs != 0u
                ? SamplingImplementation::StochasticSingleBlock
                : SamplingImplementation::SingleBlock;
            choice.partitions = 0u;
        } else {
            if (has_token_bitmask)
                return Status::unsupported("token bitmask requires optimized sampling", __FILE__, __LINE__);
            if (::shelf::runtime::logit_bias_applies_to_vocab(vocab))
                return Status::unsupported("logit bias file requires optimized sampling", __FILE__, __LINE__);
            return kNone;
        }
    }
    if (choice.implementation == SamplingImplementation::StochasticRadixTopK) {
        if (ctx.stochastic_topk_ids == nullptr || ctx.stochastic_topk_logits == nullptr ||
            ctx.stochastic_topk_scratch == nullptr ||
            ctx.stochastic_topk_scratch_bytes == 0u ||
            ctx.stochastic_topk_partitions == 0u || ctx.stochastic_top_k == 0u) {
            if (!allow_generic_fallback) return kNone;
            choice.implementation = SamplingImplementation::StochasticSingleBlock;
            choice.partitions = 0u;
        }
    }
    if (choice.implementation == SamplingImplementation::Partitioned) {
        if (ctx.scratch == nullptr ||
            (reinterpret_cast<uintptr_t>(ctx.scratch) &
             (alignof(::shelf::kernel::ArgMaxPair) - 1u)) != 0u) {
            if (!allow_generic_fallback) return kNone;
            choice.implementation = SamplingImplementation::SingleBlock;
            choice.partitions = 0u;
        }
    }
    if (has_token_bitmask) {
        const hipError_t err = ::shelf::kernel::launch_apply_token_bitmask_f32(
            logits, ctx.output_sampling_params, outputs, vocab,
            logits_row_stride, stream);
        if (err != hipSuccess)
            return Status::hip_error("token bitmask launch", hipGetErrorString(err),
                                     __FILE__, __LINE__);
        record_physical_launch(1);
    }

    if (::shelf::runtime::logit_bias_applies_to_vocab(vocab)) {
        const ::shelf::runtime::LogitBiasEntry* d_entries =
            ::shelf::runtime::logit_bias_device_entries();
        const uint32_t entry_count = ::shelf::runtime::logit_bias_entry_count();
        if (d_entries == nullptr && entry_count > 0u) {
            return Status::invalid_state("logit bias device table is unavailable for active device",
                                         __FILE__, __LINE__);
        }
        if (entry_count > 0u) {
            const hipError_t berr = ::shelf::kernel::launch_apply_logit_bias_f32(
                logits, ctx.output_sampling_params, d_entries,
                entry_count, outputs, vocab, logits_row_stride, stream);
            if (berr != hipSuccess)
                return Status::hip_error("logit bias launch", hipGetErrorString(berr),
                                         __FILE__, __LINE__);
            record_physical_launch(1);
        }
    }

    if (ctx.presence_rows != nullptr) {
        auto st = apply_sampling_presence(ctx, in, vocab, stream);
        if (!st.ok()) return st;
    }

    if (::shelf::runtime::ja_langmix_guard_enabled()) {
        auto st = apply_sampling_ja_langmix_guard(ctx, in, vocab, stream);
        if (!st.ok()) return st;
    }

    if (choice.implementation == SamplingImplementation::StochasticRadixTopK) {
        const bool use_partitioned =
            ctx.stochastic_top_k <= ::shelf::kernel::kStochasticPartitionedTopKMaxK &&
            ::shelf::kernel::stochastic_partitioned_topk_partitions(
                vocab, outputs, ctx.stochastic_top_k, ctx.stochastic_topk_scratch_bytes) > 0u;
        if (use_partitioned) {
            ::shelf::kernel::StochasticPartitionedTopKArgs pargs;
            pargs.logits = logits;
            pargs.sampling = ctx.output_sampling_params;
            pargs.sampled_tokens = sampled_out;
            pargs.outputs = outputs;
            pargs.vocab_size = vocab;
            pargs.logits_row_stride = logits_row_stride;
            pargs.top_k = ctx.stochastic_top_k;
            pargs.scratch = ctx.stochastic_topk_scratch;
            pargs.scratch_bytes = ctx.stochastic_topk_scratch_bytes;
            pargs.error_word = ctx.error_word;
            pargs.active_count_out = ctx.stochastic_topk_active_counts;
            const hipError_t perr =
                ::shelf::kernel::launch_stochastic_partitioned_topk_sampling_f32(
                    pargs, stream);
            if (perr != hipSuccess)
                return Status::hip_error("stochastic partitioned topk sampling launch",
                                         hipGetErrorString(perr), __FILE__, __LINE__);
            record_physical_launch(2);
            record_optimized_op();
            return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
        }
        const hipError_t rerr = ::shelf::kernel::launch_dflash2_radix_topn(
            logits, outputs, vocab, logits_row_stride,
            ctx.stochastic_top_k, ctx.stochastic_topk_ids, ctx.stochastic_topk_logits,
            ctx.stochastic_topk_partitions, ctx.stochastic_topk_scratch,
            ctx.stochastic_topk_scratch_bytes, stream);
        if (rerr != hipSuccess)
            return Status::hip_error("stochastic topk radix launch", hipGetErrorString(rerr),
                                     __FILE__, __LINE__);
        ::shelf::kernel::StochasticTopKSamplingArgs targs;
        targs.logits = logits;
        targs.sampling = ctx.output_sampling_params;
        targs.sampled_tokens = sampled_out;
        targs.top_ids = ctx.stochastic_topk_ids;
        targs.top_logits = ctx.stochastic_topk_logits;
        targs.outputs = outputs;
        targs.vocab_size = vocab;
        targs.logits_row_stride = logits_row_stride;
        targs.top_k = ctx.stochastic_top_k;
        targs.error_word = ctx.error_word;
        targs.active_count_out = ctx.stochastic_topk_active_counts;
        const hipError_t serr =
            ::shelf::kernel::launch_stochastic_topk_sampling_f32(targs, stream);
        if (serr != hipSuccess)
            return Status::hip_error("stochastic topk sampling launch",
                                     hipGetErrorString(serr), __FILE__, __LINE__);
        record_physical_launch(2);
        record_optimized_op();
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
    }

    if (choice.implementation == SamplingImplementation::StochasticSingleBlock) {
        ::shelf::kernel::StochasticSamplingF32Args sargs;
        sargs.logits = logits;
        sargs.sampling = ctx.output_sampling_params;
        sargs.sampled_tokens = sampled_out;
        sargs.outputs = outputs;
        sargs.vocab_size = vocab;
        sargs.logits_row_stride = logits_row_stride;
        sargs.error_word = ctx.error_word;
        const hipError_t serr =
            ::shelf::kernel::launch_stochastic_sampling_f32_singleblock(sargs, stream);
        if (serr != hipSuccess)
            return Status::hip_error("stochastic sampling launch", hipGetErrorString(serr),
                                     __FILE__, __LINE__);
        record_physical_launch(1);
        record_optimized_op();
        return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
    }

    ::shelf::kernel::ArgmaxF32Args args;
    args.logits = logits;
    args.sampling = ctx.output_sampling_params;
    args.sampled_tokens = sampled_out;
    args.outputs = outputs;
    args.vocab_size = vocab;
    args.logits_row_stride = logits_row_stride;

    hipError_t herr = hipSuccess;
    if (choice.implementation == SamplingImplementation::SingleBlock) {
        herr = ::shelf::kernel::launch_argmax_f32_single(args, stream);
    } else {
        auto* partials = reinterpret_cast<::shelf::kernel::ArgMaxPair*>(ctx.scratch);
        const uint32_t capacity = ctx.scratch_floats / 2u;
        herr = ::shelf::kernel::launch_argmax_f32_partitioned(
            args, partials, capacity, choice.partitions, stream);
    }
    if (herr != hipSuccess)
        return Status::hip_error("sampling optimized launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    record_physical_launch(choice.implementation == SamplingImplementation::Partitioned
                               ? 2
                               : 1);
    record_optimized_op();
    return OptimizedLaunchResult{OptimizedLaunchKind::Launched};
}

Result<OptimizedLaunchResult> resolve_sampling(
    const ::shelf::runtime::Program& program, const ::shelf::runtime::DispatchBinding& b,
    HostExecutionContext& ctx, hipStream_t stream) {
    if (b.input_count != 1u || b.output_count != 1u) return kNone;

    auto in_res =
        resolve_host_value(program, ::shelf::runtime::ValueId{b.input_slots[0]}, ctx);
    if (!in_res.ok()) return kNone;
    const HostResolvedValue in = in_res.value();
    if (in.dtype != ValueDType::F32) return kNone;
    if (in.row_domain != ValueRowDomain::OUTPUT_ROWS) return kNone;
    if (in.ptr == nullptr || in.feature_count == 0u) return kNone;
    if (in.row_stride < in.feature_count) return kNone;

    auto out_res =
        resolve_host_value(program, ::shelf::runtime::ValueId{b.output_slots[0]}, ctx);
    if (!out_res.ok()) return kNone;
    const HostResolvedValue out = out_res.value();
    if (out.dtype != ValueDType::I32) return kNone;
    if (out.row_domain != ValueRowDomain::OUTPUT_ROWS) return kNone;
    if (out.ptr == nullptr || out.feature_count != 1u) return kNone;

    if (b.rotary_dim == 0u || b.rotary_dim > in.feature_count) return kNone;
    return run_sampling_f32(
        static_cast<float*>(in.ptr), in.row_stride, b.rotary_dim,
        static_cast<int32_t*>(out.ptr), ctx, stream, false);
}

}  // namespace

Status direct_sampling_f32(
    float* logits, uint32_t logits_row_stride, uint32_t vocab_size,
    int32_t* sampled_tokens, HostExecutionContext& ctx, hipStream_t stream) {
    if (ctx.actual_outputs == 0u) return Status::make_ok();
    auto res = run_sampling_f32(
        logits, logits_row_stride, vocab_size, sampled_tokens, ctx, stream, true);
    if (!res.ok()) return res.status();
    if (res.value().kind != OptimizedLaunchKind::Launched) {
        return Status::unsupported("direct sampling: unsupported configuration", __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<OptimizedLaunchResult> try_launch_sampling(
    const ::shelf::runtime::Program& program, size_t dispatch_index,
    HostExecutionContext& ctx, hipStream_t stream) {
    if (dispatch_index >= program.dispatches.size()) return kNone;
    const auto& b = program.dispatches[dispatch_index];
    if (b.kernel_id != ::shelf::runtime::KernelId::SAMPLING) return kNone;
    return resolve_sampling(program, b, ctx, stream);
}

}  // namespace shelf::execution
