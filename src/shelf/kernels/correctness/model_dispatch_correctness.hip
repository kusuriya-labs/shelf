#include <shelf/kernels/correctness/model_dispatch_correctness.h>
#include "detail/dispatch_env.h"
#include <shelf/quantization/fp8/fp8_frag.h>
#include "detail/elementwise.inc"
#include "detail/normalization.inc"
#include "detail/linear.inc"
#include "detail/attention.inc"
#include "detail/gdn.inc"
#include "detail/embedding.inc"
#include "detail/output.inc"

namespace shelf::kernel {

namespace {

using ::shelf::runtime::KernelId;
using ::shelf::runtime::ProgramStatus;

template <KernelId K>
__device__ ProgramStatus exec_one_binding(
    detail::ModelDispatchEnv& env, const ::shelf::runtime::DispatchBinding& b) {
    if constexpr (K == KernelId::EMBEDDING_LOOKUP) return detail::exec_embedding(env, b);
    else if constexpr (K == KernelId::LINEAR_BF16) return detail::exec_linear_weight(env, b);
    else if constexpr (K == KernelId::LINEAR_INT8_W32) return detail::exec_linear_int8_w32(env, b);
    else if constexpr (K == KernelId::LINEAR_FP8_FINEGRAINED) return detail::exec_linear_block_scaled(env, b);
    else if constexpr (K == KernelId::LINEAR_MXFP4_W4A8) return detail::exec_linear_mxfp4(env, b);
    else if constexpr (K == KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED) return detail::exec_activation_quantize_fp8(env, b);
    else if constexpr (K == KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF) return detail::exec_activation_quantize_mxfp4_rowref(env, b);
    else if constexpr (K == KernelId::RMS_NORM) return detail::exec_row_norm_like(env, b, false);
    else if constexpr (K == KernelId::L2_NORMALIZE) return detail::exec_row_norm_like(env, b, true);
    else if constexpr (K == KernelId::SPLIT) return detail::exec_split(env, b);
    else if constexpr (K == KernelId::SILU || K == KernelId::SIGMOID || K == KernelId::SCALE) return detail::exec_unary(env, K, b);
    else if constexpr (K == KernelId::MUL || K == KernelId::SWIGLU || K == KernelId::RESIDUAL_ADD) return detail::exec_binary(env, K, b);
    else if constexpr (K == KernelId::CONCAT) return detail::exec_concat(env, b);
    else if constexpr (K == KernelId::ROPE) return detail::exec_rope(env, b);
    else if constexpr (K == KernelId::OUTPUT_GATHER) return detail::exec_gather_or_sample(env, b, KernelId::OUTPUT_GATHER);
    else if constexpr (K == KernelId::SAMPLING) return detail::exec_gather_or_sample(env, b, KernelId::SAMPLING);
    else if constexpr (K == KernelId::KV_APPEND) return detail::exec_kv_append(env, b);
    else if constexpr (K == KernelId::PAGED_ATTENTION) return detail::exec_paged_attention(env, b);
    else if constexpr (K == KernelId::STATEFUL_CAUSAL_CONV1D) return detail::exec_gdn_conv1d(env, b);
    else if constexpr (K == KernelId::GDN_RECURRENCE) return detail::exec_gdn_recurrence(env, b);
    else return ProgramStatus::DISPATCH_FAILED;
}

}  // namespace

constexpr uint32_t kDispatchBlocks = 64;

template <KernelId K>
__global__ void model_dispatch_kernel(
    ::shelf::runtime::DeviceProgramView prog,
    ::shelf::runtime::DispatchBinding binding,
    ::shelf::runtime::DeviceBatchContext* ctx,
    ModelDispatchStateView state,
    float* scratch,
    uint32_t num_blocks,
    uint32_t* error_word) {
    detail::ModelDispatchEnv env =
        detail::make_env(prog, ctx, state, scratch, num_blocks, error_word);
    detail::record_status(error_word, exec_one_binding<K>(env, binding));
}

__global__ void model_dispatch_fail_kernel(uint32_t* error_word) {
    detail::record_status(error_word, ProgramStatus::DISPATCH_FAILED);
}

Status launch_model_dispatch_correctness(
    const ::shelf::runtime::DeviceProgramView& program,
    const ::shelf::runtime::DispatchBinding& binding,
    ::shelf::runtime::DeviceBatchContext* batch_context,
    const ModelDispatchStateView& state,
    float* scratch,
    uint32_t* error_word,
    hipStream_t stream) {
    auto launch = [&]<KernelId K>() {
        model_dispatch_kernel<K><<<kDispatchBlocks, detail::kThreadsPerBlock, 0, stream>>>(
            program, binding, batch_context, state, scratch, kDispatchBlocks, error_word);
    };
    switch (binding.kernel_id) {
        case KernelId::EMBEDDING_LOOKUP: launch.template operator()<KernelId::EMBEDDING_LOOKUP>(); break;
        case KernelId::LINEAR_INT8_W32: launch.template operator()<KernelId::LINEAR_INT8_W32>(); break;
        case KernelId::LINEAR_BF16: launch.template operator()<KernelId::LINEAR_BF16>(); break;
        case KernelId::LINEAR_FP8_FINEGRAINED: launch.template operator()<KernelId::LINEAR_FP8_FINEGRAINED>(); break;
        case KernelId::LINEAR_MXFP4_W4A8: launch.template operator()<KernelId::LINEAR_MXFP4_W4A8>(); break;
        case KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED: launch.template operator()<KernelId::ACTIVATION_QUANTIZE_FP8_FINEGRAINED>(); break;
        case KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF: launch.template operator()<KernelId::ACTIVATION_QUANTIZE_MXFP4_ROWREF>(); break;
        case KernelId::RMS_NORM: launch.template operator()<KernelId::RMS_NORM>(); break;
        case KernelId::L2_NORMALIZE: launch.template operator()<KernelId::L2_NORMALIZE>(); break;
        case KernelId::SPLIT: launch.template operator()<KernelId::SPLIT>(); break;
        case KernelId::SILU: launch.template operator()<KernelId::SILU>(); break;
        case KernelId::SIGMOID: launch.template operator()<KernelId::SIGMOID>(); break;
        case KernelId::SCALE: launch.template operator()<KernelId::SCALE>(); break;
        case KernelId::MUL: launch.template operator()<KernelId::MUL>(); break;
        case KernelId::SWIGLU: launch.template operator()<KernelId::SWIGLU>(); break;
        case KernelId::RESIDUAL_ADD: launch.template operator()<KernelId::RESIDUAL_ADD>(); break;
        case KernelId::CONCAT: launch.template operator()<KernelId::CONCAT>(); break;
        case KernelId::ROPE: launch.template operator()<KernelId::ROPE>(); break;
        case KernelId::OUTPUT_GATHER: launch.template operator()<KernelId::OUTPUT_GATHER>(); break;
        case KernelId::SAMPLING: launch.template operator()<KernelId::SAMPLING>(); break;
        case KernelId::KV_APPEND: launch.template operator()<KernelId::KV_APPEND>(); break;
        case KernelId::PAGED_ATTENTION: launch.template operator()<KernelId::PAGED_ATTENTION>(); break;
        case KernelId::STATEFUL_CAUSAL_CONV1D: launch.template operator()<KernelId::STATEFUL_CAUSAL_CONV1D>(); break;
        case KernelId::GDN_RECURRENCE: launch.template operator()<KernelId::GDN_RECURRENCE>(); break;
        default:
            model_dispatch_fail_kernel<<<1, 1, 0, stream>>>(error_word);
            break;
    }
    hipError_t herr = hipGetLastError();
    if (herr != hipSuccess)
        return Status::hip_error("model_dispatch_kernel", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    return Status::make_ok();
}

}  // namespace shelf::kernel
