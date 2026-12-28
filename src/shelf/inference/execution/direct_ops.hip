#include <shelf/inference/execution/direct_ops.h>
#include <shelf/core/gpu/cleanup.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/exl3_dispatch_decision.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/components/sampling/ja_langmix_guard.h>
#include <shelf/components/sampling/logit_bias.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/silu_scale.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/embedding.h>
#include <shelf/kernels/optimized/l2_normalize.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/output_gather.h>
#include <shelf/runtime/tp/tp_argmax.h>
#include <hip/hip_bf16.h>
#include <algorithm>

namespace shelf::execution {
namespace {

using ::shelf::quantization::WeightFormat;
using ::shelf::runtime::Int8ActivationWorkspaceLayout;
using ::shelf::runtime::ValueDType;
using ::shelf::runtime::ValueRowDomain;
using ::shelf::runtime::WeightSlot;

uint32_t align16_rows(uint32_t rows) noexcept {
    return (rows + 15u) & ~15u;
}

__global__ void residual_add_f32_bf16_to_bf16_kernel(
    const float* a, uint32_t a_stride,
    const __hip_bfloat16* b, uint32_t b_stride,
    __hip_bfloat16* out, uint32_t out_stride,
    uint32_t rows, uint32_t features) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t total = static_cast<uint64_t>(rows) * features;
    if (idx >= total) return;
    const uint32_t r = static_cast<uint32_t>(idx / features);
    const uint32_t c = static_cast<uint32_t>(idx % features);
    out[static_cast<uint64_t>(r) * out_stride + c] =
        __float2bfloat16(a[static_cast<uint64_t>(r) * a_stride + c] +
                         __bfloat162float(b[static_cast<uint64_t>(r) * b_stride + c]));
}

Status direct_residual_add_f32_bf16_to_bf16(
    const float* a, uint32_t a_stride,
    const ::shelf::bf16_t* b, uint32_t b_stride,
    ::shelf::bf16_t* out, uint32_t out_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u || features == 0u) return Status::make_ok();
    const uint64_t total = static_cast<uint64_t>(rows) * features;
    const uint32_t blocks = static_cast<uint32_t>((total + 255u) / 256u);
    residual_add_f32_bf16_to_bf16_kernel<<<blocks, 256u, 0, stream>>>(
        a, a_stride,
        reinterpret_cast<const __hip_bfloat16*>(b), b_stride,
        reinterpret_cast<__hip_bfloat16*>(out), out_stride,
        rows, features);
    const hipError_t err = hipGetLastError();
    if (err != hipSuccess) {
        return Status::hip_error("direct residual add f32+bf16", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

}

Status direct_embedding(
    const WeightSlot& we,
    const int32_t* token_ids,
    ::shelf::bf16_t* output,
    uint32_t rows,
    uint32_t output_row_stride,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (token_ids == nullptr || output == nullptr || we.rows == 0u || we.cols == 0u ||
        output_row_stride < we.cols) {
        return Status::invalid_argument("direct embedding: invalid args", __FILE__, __LINE__);
    }
    const uint32_t partial_vocab = we.vocab_sharded ? 1u : 0u;
    if (we.format == WeightFormat::Bf16) {
        if (we.payload.bf16.data == nullptr) {
            return Status::invalid_state("direct embedding: null bf16 table", __FILE__, __LINE__);
        }
        const hipError_t herr = ::shelf::kernel::launch_embedding_bf16(
            static_cast<const ::shelf::bf16_t*>(we.payload.bf16.data),
            token_ids, output, rows, we.rows, we.cols, output_row_stride,
            ctx.error_word, stream, we.vocab_offset, partial_vocab);
        if (herr != hipSuccess) {
            return Status::hip_error("direct embedding bf16 launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
    } else if (we.format == WeightFormat::Int8W32) {
        if (we.payload.block.codes == nullptr || we.payload.block.scales == nullptr ||
            we.k_padded != we.cols || (we.cols & 31u) != 0u) {
            return Status::invalid_state("direct embedding: invalid int8_w32 table",
                                         __FILE__, __LINE__);
        }
        const hipError_t herr = ::shelf::kernel::launch_embedding_int8_w32(
            static_cast<const int8_t*>(we.payload.block.codes),
            static_cast<const ::shelf::fp16_t*>(we.payload.block.scales),
            token_ids, output, rows, we.rows, we.cols, output_row_stride,
            ctx.error_word, stream, we.vocab_offset, partial_vocab);
        if (herr != hipSuccess) {
            return Status::hip_error("direct embedding int8_w32 launch", hipGetErrorString(herr),
                                     __FILE__, __LINE__);
        }
    } else {
        return Status::unsupported("direct embedding: unsupported weight format",
                                   __FILE__, __LINE__);
    }
    uint32_t launches = 1u;
    if (ctx.mm_embed_count > 0u) {
        if (ctx.mm_embed_rows == nullptr || ctx.mm_embeds == nullptr) {
            return Status::invalid_argument("multimodal embed buffers missing", __FILE__, __LINE__);
        }
        if (ctx.mm_embed_hidden != we.cols) {
            return Status::invalid_argument("multimodal embed hidden_size mismatch",
                                            __FILE__, __LINE__);
        }
        const hipError_t serr = ::shelf::kernel::launch_embedding_scatter_bf16(
            ctx.mm_embeds, ctx.mm_embed_rows, output, ctx.mm_embed_count,
            rows, we.cols, output_row_stride, stream);
        if (serr != hipSuccess) {
            return Status::hip_error("embedding multimodal scatter launch",
                                     hipGetErrorString(serr), __FILE__, __LINE__);
        }
        launches = 2u;
    }
    record_physical_launch(launches);
    record_optimized_op();
    return Status::make_ok();
}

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
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_rmsnorm(
        input, input_dtype, weight, weight_dtype, weight_layout, weight_mode,
        output, output_dtype, rows, features, group_size,
        input_row_stride, output_row_stride, eps, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct rmsnorm launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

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
    bool small_group) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_rmsnorm_offset_bf16(
        input, weight, output, rows, features, group_size,
        input_row_stride, output_row_stride, weight_per_feature,
        eps, weight_offset, stream, small_group);
    if (herr != hipSuccess) {
        return Status::hip_error("direct rmsnorm offset bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_residual_add_bf16(
    const ::shelf::bf16_t* a, uint32_t a_row_stride,
    const ::shelf::bf16_t* b, uint32_t b_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_residual_add_bf16(
        a, a_row_stride, b, b_row_stride, output, output_row_stride, rows, features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct residual_add launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_mul_bf16(
    const ::shelf::bf16_t* a, uint32_t a_row_stride,
    const ::shelf::bf16_t* b, uint32_t b_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_mul_bf16(
        a, a_row_stride, b, b_row_stride, output, output_row_stride, rows, features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct mul bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_mul_f32_to_bf16(
    const float* a, uint32_t a_row_stride,
    const float* b, uint32_t b_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_mul_f32_f32_bf16(
        a, a_row_stride, b, b_row_stride, output, output_row_stride, rows, features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct mul f32->bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_silu_bf16(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, float scale, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_silu_bf16(
        input, input_row_stride, output, output_row_stride, rows, features, scale, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct silu bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_silu_bf16_to_f32(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    float* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_silu_bf16_f32(
        input, input_row_stride, output, output_row_stride, rows, features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct silu bf16->f32 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_silu_f32_to_bf16(
    const float* input, uint32_t input_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_silu_f32_bf16(
        input, input_row_stride, output, output_row_stride, rows, features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct silu f32->bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_sigmoid_bf16(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_sigmoid_bf16(
        input, input_row_stride, output, output_row_stride, rows, features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct sigmoid bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_sigmoid_f32(
    const float* input, uint32_t input_row_stride,
    float* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_sigmoid_f32(
        input, input_row_stride, output, output_row_stride, rows, features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct sigmoid f32 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_sigmoid_bf16_to_f32(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    float* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_sigmoid_bf16_f32(
        input, input_row_stride, output, output_row_stride, rows, features, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct sigmoid bf16->f32 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_swiglu_bf16(
    const ::shelf::bf16_t* gate, uint32_t gate_row_stride,
    const ::shelf::bf16_t* up, uint32_t up_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, hipStream_t stream,
    bool bf16_intermediate) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_swiglu_bf16(
        gate, gate_row_stride, up, up_row_stride, output, output_row_stride,
        rows, features, stream, bf16_intermediate);
    if (herr != hipSuccess) {
        return Status::hip_error("direct swiglu bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_scale_f32(
    const float* input, uint32_t input_row_stride,
    float* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, float scale, float softcap, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_scale_f32(
        input, input_row_stride, output, output_row_stride,
        rows, features, scale, stream, softcap);
    if (herr != hipSuccess) {
        return Status::hip_error("direct scale f32 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_scale_bf16(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, float scale, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_scale_bf16(
        input, input_row_stride, output, output_row_stride, rows, features, scale, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct scale bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_scale_bf16_to_f32(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    float* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, float scale, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_scale_bf16_f32(
        input, input_row_stride, output, output_row_stride, rows, features, scale, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct scale bf16->f32 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_split_bf16(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    ::shelf::bf16_t* out0, uint32_t out0_row_stride,
    ::shelf::bf16_t* out1, uint32_t out1_row_stride,
    uint32_t rows, uint32_t features,
    ::shelf::kernel::ElementwiseSplitLayout layout, uint32_t head_dim,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_split_bf16(
        input, input_row_stride, out0, out0_row_stride, out1, out1_row_stride,
        rows, features, layout, head_dim, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct split bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_split_uneven_bf16(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    ::shelf::bf16_t* out0, uint32_t out0_row_stride,
    ::shelf::bf16_t* out1, uint32_t out1_row_stride,
    uint32_t rows, uint32_t features_a, uint32_t features_b, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_split_uneven_bf16(
        input, input_row_stride, out0, out0_row_stride, out1, out1_row_stride,
        rows, features_a, features_b, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct split uneven bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_concat_bf16(
    const ::shelf::bf16_t* a, uint32_t a_row_stride,
    const ::shelf::bf16_t* b, uint32_t b_row_stride,
    ::shelf::bf16_t* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features_a, uint32_t features_b, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_concat_bf16(
        a, a_row_stride, b, b_row_stride, output, output_row_stride,
        rows, features_a, features_b, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct concat bf16 launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_l2_normalize_bf16_f32(
    const ::shelf::bf16_t* input, uint32_t input_row_stride,
    float* output, uint32_t output_row_stride,
    uint32_t rows, uint32_t features, uint32_t group_size, float eps, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const hipError_t herr = ::shelf::kernel::launch_l2_normalize_bf16_f32(
        input, input_row_stride, output, output_row_stride,
        rows, features, group_size, eps, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct l2_normalize launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_rope(
    const void* input,
    ValueDType input_dtype,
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
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (input == nullptr || output == nullptr || features == 0u || head_dim == 0u ||
        rotary_dim == 0u || (features % head_dim) != 0u || (rotary_dim & 1u) != 0u ||
        rotary_dim > head_dim) {
        return Status::invalid_argument("direct rope: invalid args", __FILE__, __LINE__);
    }
    if (rope_table_index != 0u &&
        (ctx.rope_inv_freq == nullptr || rope_table_index >= ctx.rope_table_count ||
         ctx.rope_table_stride < rotary_dim / 2u)) {
        return Status::invalid_argument("direct rope: invalid RoPE table index", __FILE__, __LINE__);
    }
    const double* table = ctx.rope_inv_freq == nullptr
        ? nullptr
        : ctx.rope_inv_freq + static_cast<std::size_t>(rope_table_index) * ctx.rope_table_stride;
    const uint32_t* positions =
        ctx.rope_positions != nullptr ? ctx.rope_positions : ctx.row_positions;
    const float resolved_theta = theta > 0.0f ? theta : 10000000.0f;
    const float resolved_factor = attention_factor > 0.0f ? attention_factor : 1.0f;

    hipError_t herr = hipSuccess;
    if (ctx.mrope_pos_3d != nullptr) {
        if (bf16_rounded && input_dtype == ValueDType::BF16) {
            herr = ::shelf::kernel::launch_mrope_interleaved_bf16_rounded(
                static_cast<const ::shelf::bf16_t*>(input), input_row_stride,
                output, output_row_stride, ctx.mrope_pos_3d,
                ctx.mrope_section[1], ctx.mrope_section[2],
                rows, features, head_dim, rotary_dim,
                resolved_theta, table, resolved_factor, stream);
        } else if (input_dtype == ValueDType::F32) {
            herr = ::shelf::kernel::launch_mrope_interleaved_f32_bf16(
                static_cast<const float*>(input), input_row_stride,
                output, output_row_stride, ctx.mrope_pos_3d,
                ctx.mrope_section[1], ctx.mrope_section[2],
                rows, features, head_dim, rotary_dim,
                resolved_theta, table, resolved_factor, stream);
        } else {
            return Status::unsupported("direct mrope: unsupported input dtype", __FILE__, __LINE__);
        }
    } else if (bf16_rounded && input_dtype == ValueDType::BF16) {
        herr = ::shelf::kernel::launch_rope_bf16_rounded(
            static_cast<const ::shelf::bf16_t*>(input), input_row_stride,
            output, output_row_stride, positions, rows, features, head_dim, rotary_dim,
            resolved_theta, table, resolved_factor, stream);
    } else if (input_dtype == ValueDType::F32) {
        const auto* f_in = static_cast<const float*>(input);
        const bool pair = table != nullptr &&
            ::shelf::kernel::rope_pair_shape_supported(
                f_in, output, input_row_stride, output_row_stride, features, head_dim, rotary_dim);
        herr = pair
            ? ::shelf::kernel::launch_rope_f32_bf16_pair(
                  f_in, input_row_stride, output, output_row_stride, positions,
                  rows, features, head_dim, rotary_dim, resolved_theta, table,
                  resolved_factor, stream)
            : ::shelf::kernel::launch_rope_f32_bf16_generic(
                  f_in, input_row_stride, output, output_row_stride, positions,
                  rows, features, head_dim, rotary_dim, resolved_theta, table,
                  resolved_factor, stream);
    } else {
        return Status::unsupported("direct rope: unsupported input dtype", __FILE__, __LINE__);
    }
    if (herr != hipSuccess) {
        return Status::hip_error("direct rope launch", hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_weightless_qk_norm_rope_d128(
    const ::shelf::bf16_t* q_in, uint32_t q_in_stride,
    ::shelf::bf16_t* q_out, uint32_t q_out_stride, uint32_t q_heads,
    const ::shelf::bf16_t* k_in, uint32_t k_in_stride,
    ::shelf::bf16_t* k_out, uint32_t k_out_stride, uint32_t kv_heads,
    uint32_t rows, float eps, bool apply_rope, float theta,
    float attention_factor, uint32_t rope_table_index,
    const HostExecutionContext& ctx, hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    const double* table = ctx.rope_inv_freq == nullptr
        ? nullptr
        : ctx.rope_inv_freq + static_cast<std::size_t>(rope_table_index) * ctx.rope_table_stride;
    const uint32_t* positions =
        ctx.rope_positions != nullptr ? ctx.rope_positions : ctx.row_positions;
    const hipError_t herr = ::shelf::kernel::launch_weightless_qk_norm_rope_d128_bf16(
        q_in, q_in_stride, q_out, q_out_stride, q_heads,
        k_in, k_in_stride, k_out, k_out_stride, kv_heads,
        positions, rows, eps, apply_rope, theta > 0.0f ? theta : 10000000.0f,
        table, attention_factor > 0.0f ? attention_factor : 1.0f, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct weightless qk norm rope launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_output_gather(
    const void* input, uint32_t input_row_stride,
    void* output, uint32_t output_row_stride,
    uint32_t features, ValueDType dtype,
    const HostExecutionContext& ctx, hipStream_t stream) {
    if (ctx.actual_outputs == 0u) return Status::make_ok();
    if (ctx.batch_context == nullptr || input == nullptr || output == nullptr || features == 0u) {
        return Status::invalid_argument("direct output_gather: invalid args", __FILE__, __LINE__);
    }
    const hipError_t herr = ::shelf::kernel::launch_output_gather(
        input, input_row_stride, output, output_row_stride,
        ctx.batch_context, ctx.actual_outputs, features, dtype, stream);
    if (herr != hipSuccess) {
        return Status::hip_error("direct output_gather launch", hipGetErrorString(herr),
                                 __FILE__, __LINE__);
    }
    record_physical_launch(1);
    record_optimized_op();
    return Status::make_ok();
}

uint64_t direct_activation_quant_workspace_bytes(
    const WeightSlot& weight, uint32_t max_rows) noexcept {
    if (max_rows == 0u) return 0u;
    if (weight.format == WeightFormat::Fp8Block128 ||
        weight.format == WeightFormat::Mxfp4G32) {
        const uint32_t kp = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        return Int8ActivationWorkspaceLayout::make(kp, max_rows).total_bytes;
    }
    if (weight.format == WeightFormat::Fp8PerChannel) {
        const uint32_t kp = weight.k_padded != 0u ? weight.k_padded : weight.cols;
        return Int8ActivationWorkspaceLayout::make(kp, align16_rows(max_rows)).total_bytes;
    }
    return 0u;
}

Status direct_quantize_activation_for_weight(
    const WeightSlot& weight,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    uint8_t* quant_workspace,
    uint32_t max_rows,
    uint32_t rows,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (input == nullptr || quant_workspace == nullptr || max_rows == 0u) {
        return Status::invalid_argument("direct activation quantize: invalid args",
                                        __FILE__, __LINE__);
    }
    const uint32_t kp = weight.k_padded != 0u ? weight.k_padded : weight.cols;
    if (weight.format == WeightFormat::Fp8Block128) {
        const auto layout = Int8ActivationWorkspaceLayout::make(kp, max_rows);
        const hipError_t herr = ::shelf::kernel::launch_activation_quantize_fp8_finegrained(
            input, quant_workspace + layout.codes_offset,
            reinterpret_cast<float*>(quant_workspace + layout.scales_offset),
            rows, weight.cols, kp, input_row_stride,
            layout.code_row_stride_bytes, layout.scale_row_stride_bytes, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("direct fp8 activation quantize launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
        record_physical_launch(1);
        record_optimized_op();
        return Status::make_ok();
    }
    if (weight.format == WeightFormat::Mxfp4G32) {
        const auto layout = Int8ActivationWorkspaceLayout::make(kp, max_rows);
        const hipError_t herr = ::shelf::kernel::launch_activation_quantize_mxfp4_rowref(
            input, quant_workspace + layout.codes_offset,
            reinterpret_cast<float*>(quant_workspace + layout.scales_offset),
            rows, weight.cols, kp, input_row_stride,
            layout.code_row_stride_bytes, layout.scale_row_stride_bytes, nullptr, stream);
        if (herr != hipSuccess) {
            return Status::hip_error("direct mxfp4 activation quantize launch",
                                     hipGetErrorString(herr), __FILE__, __LINE__);
        }
        record_physical_launch(1);
        record_optimized_op();
        return Status::make_ok();
    }
    if (weight.format == WeightFormat::Fp8PerChannel) {
        return direct_activation_quantize_fp8_pertoken(
            input, input_row_stride, quant_workspace, kp, align16_rows(max_rows), rows, stream);
    }
    return Status::make_ok();
}

Status direct_linear(
    const WeightSlot& weight,
    const ::shelf::bf16_t* input,
    uint32_t input_row_stride,
    void* output,
    ValueDType output_dtype,
    uint32_t output_row_stride,
    uint32_t rows,
    HostExecutionContext& ctx,
    hipStream_t stream,
    const DirectLinearOptions& options) {
    if (rows == 0u) return Status::make_ok();
    switch (weight.format) {
        case WeightFormat::Bf16:
            return direct_linear_bf16(
                weight, input, input_row_stride, output, output_dtype,
                output_row_stride, rows, stream);
        case WeightFormat::Int8W32:
            return direct_linear_int8_w32(
                weight, input, input_row_stride, output, output_dtype,
                output_row_stride, rows, ctx, stream);
        case WeightFormat::Srd:
            return direct_linear_srd(
                weight, input, input_row_stride, output, output_dtype,
                output_row_stride, rows, ctx, stream,
                options.exl3_swiglu, options.exl3_gdn, options.exl3_attn,
                options.skip_row_perm, options.swiglu_gate_perm, options.swiglu_up_perm,
                options.srd_rms_norm, options.srd_prequant, options.gdn_z_perm,
                options.srd_m1_res_epi);
        case WeightFormat::Exl3Mul24: {
            HostResolvedValue in{};
            in.ptr = const_cast<::shelf::bf16_t*>(input);
            in.row_stride = input_row_stride;
            in.feature_count = weight.cols;
            in.dtype = ValueDType::BF16;
            in.row_domain = ValueRowDomain::TOKEN_ROWS;
            HostResolvedValue dst{};
            dst.ptr = output;
            dst.row_stride = output_row_stride;
            dst.feature_count =
                weight.output_col_total != 0u ? weight.output_col_total : weight.rows;
            dst.dtype = output_dtype;
            dst.row_domain = ValueRowDomain::TOKEN_ROWS;
            auto res = launch_linear_exl3_mul24_resolved(
                weight, in, dst, rows, output_dtype == ValueDType::BF16,
                ctx, stream, options.exl3_swiglu, options.exl3_gdn, options.exl3_attn,
                options.boundary_deferred, options.final_producer, options.output_slot);
            if (!res.ok()) return res.status();
            if (res.value().kind != OptimizedLaunchKind::Launched) {
                return Status::invalid_state("direct linear exl3: kernel declined", __FILE__, __LINE__);
            }
            return Status::make_ok();
        }
        case WeightFormat::Fp8Block128: {
            const uint32_t max_rows =
                options.act_quant_max_rows != 0u ? options.act_quant_max_rows : rows;
            const uint32_t kp = weight.k_padded != 0u ? weight.k_padded : weight.cols;
            if (!options.act_quant_prequantized) {
                Status qst = direct_quantize_activation_for_weight(
                    weight, input, input_row_stride, options.act_quant_workspace,
                    max_rows, rows, stream);
                if (!qst.ok()) return qst;
            }
            const auto layout = Int8ActivationWorkspaceLayout::make(kp, max_rows);
            return direct_linear_fp8_block128(
                weight, options.act_quant_workspace + layout.codes_offset,
                reinterpret_cast<const float*>(options.act_quant_workspace + layout.scales_offset),
                layout.code_row_stride_bytes, layout.scale_row_stride_bytes,
                output, output_dtype, output_row_stride, rows, stream);
        }
        case WeightFormat::Mxfp4G32: {
            const uint32_t max_rows =
                options.act_quant_max_rows != 0u ? options.act_quant_max_rows : rows;
            const uint32_t kp = weight.k_padded != 0u ? weight.k_padded : weight.cols;
            if (!options.act_quant_prequantized) {
                Status qst = direct_quantize_activation_for_weight(
                    weight, input, input_row_stride, options.act_quant_workspace,
                    max_rows, rows, stream);
                if (!qst.ok()) return qst;
            }
            const auto layout = Int8ActivationWorkspaceLayout::make(kp, max_rows);
            return direct_linear_mxfp4(
                weight, options.act_quant_workspace + layout.codes_offset,
                reinterpret_cast<const float*>(options.act_quant_workspace + layout.scales_offset),
                layout.code_row_stride_bytes, layout.scale_row_stride_bytes,
                output, output_dtype, output_row_stride, rows, stream);
        }
        case WeightFormat::Fp8PerChannel: {
            const uint32_t max_rows = align16_rows(
                options.act_quant_max_rows != 0u ? options.act_quant_max_rows : rows);
            const uint32_t kp = weight.k_padded != 0u ? weight.k_padded : weight.cols;
            if (!options.act_quant_prequantized) {
                Status qst = direct_activation_quantize_fp8_pertoken(
                    input, input_row_stride, options.act_quant_workspace,
                    kp, max_rows, rows, stream);
                if (!qst.ok()) return qst;
            }
            return direct_linear_fp8_ptpc(
                weight, options.act_quant_workspace, kp, max_rows,
                output, output_dtype, output_row_stride, rows, stream);
        }
        default:
            return Status::unsupported("direct linear: unsupported weight format",
                                       __FILE__, __LINE__);
    }
}

bool direct_exl3_rb32_eligible(
    const WeightSlot& weight,
    uint32_t rows,
    uint32_t output_row_stride,
    const HostExecutionContext& ctx) noexcept {
    if (rows < 64u || weight.format != WeightFormat::Exl3Mul24 ||
        weight.has_exl3_linear_dense2b() || !exl3_prefill_rb32_weight_ok(weight)) {
        return false;
    }
    if (ctx.exl3_dense == nullptr || ctx.exl3_accum == nullptr ||
        weight.cols == 0u || weight.rows == 0u ||
        (weight.cols % 128u) != 0u || (weight.rows % 128u) != 0u ||
        (output_row_stride % 2u) != 0u || output_row_stride < weight.rows) {
        return false;
    }
    const uint64_t bytes_per_nb = 128ull * static_cast<uint64_t>(weight.cols);
    const uint32_t max_nbc = static_cast<uint32_t>(
        std::min<uint64_t>(weight.rows / 128u, ctx.exl3_dense_bytes / bytes_per_nb));
    if (max_nbc == 0u) return false;
    return ctx.exl3_accum_bytes >= static_cast<uint64_t>(max_nbc) * 12u;
}

Status direct_exl3_norm_rotate_multi(
    const ::shelf::bf16_t* a,
    uint32_t a_stride,
    const ::shelf::bf16_t* b,
    uint32_t b_stride,
    ::shelf::bf16_t* residual,
    uint32_t residual_stride,
    const ::shelf::bf16_t* weight,
    float eps,
    const WeightSlot* const* proj_weights,
    int8_t* const* codes_planes,
    float* const* scales_planes,
    uint32_t plane_count,
    uint32_t rows,
    uint32_t k,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (proj_weights == nullptr || codes_planes == nullptr || scales_planes == nullptr ||
        plane_count == 0u || plane_count > 4u || ctx.exl3_accum == nullptr) {
        return Status::invalid_argument("direct exl3 norm rotate multi: invalid args",
                                        __FILE__, __LINE__);
    }
    ::shelf::kernel::Exl3MultiRotatePlane planes[4]{};
    uint32_t max_ctl_words = 0u;
    const uint64_t bytes_per_nb = 128ull * static_cast<uint64_t>(k);
    for (uint32_t p = 0u; p < plane_count; ++p) {
        const WeightSlot* w = proj_weights[p];
        if (w == nullptr || w->format != WeightFormat::Exl3Mul24 ||
            w->payload.exl3.suh == nullptr || codes_planes[p] == nullptr ||
            scales_planes[p] == nullptr) {
            return Status::invalid_argument("direct exl3 norm rotate multi: invalid plane",
                                            __FILE__, __LINE__);
        }
        planes[p].suh = static_cast<const uint16_t*>(w->payload.exl3.suh);
        planes[p].codes = codes_planes[p];
        planes[p].scales = scales_planes[p];
        const uint32_t max_nbc = static_cast<uint32_t>(
            std::min<uint64_t>(w->rows / 128u, ctx.exl3_dense_bytes / bytes_per_nb));
        max_ctl_words = std::max(max_ctl_words, max_nbc * 3u);
    }
    if (max_ctl_words == 0u ||
        ctx.exl3_accum_bytes < static_cast<uint64_t>(max_ctl_words) * 4u) {
        return Status::insufficient_memory("direct exl3 norm rotate multi: accum too small",
                                           __FILE__, __LINE__);
    }
    const hipError_t herr = ::shelf::kernel::launch_exl3_norm_rotate_quantize_multi(
        a, a_stride, b, b_stride, residual, residual_stride, weight, eps,
        planes, plane_count, rows, k, code_row_stride_bytes, scale_row_stride_bytes,
        stream, reinterpret_cast<uint32_t*>(ctx.exl3_accum), max_ctl_words,
        nullptr, 0u, false);
    if (herr != hipSuccess) {
        return Status::hip_error("direct exl3 norm rotate multi launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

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
    const WeightSlot* const* proj_weights,
    int8_t* const* codes_planes,
    float* const* scales_planes,
    uint32_t plane_count,
    uint32_t rows,
    uint32_t k,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    if (proj_weights == nullptr || codes_planes == nullptr || scales_planes == nullptr ||
        plane_count == 0u || plane_count > 4u || ctx.exl3_accum == nullptr) {
        return Status::invalid_argument("direct exl3 post_norm res pre_norm multi: invalid args",
                                        __FILE__, __LINE__);
    }
    ::shelf::kernel::Exl3MultiRotatePlane planes[4]{};
    uint32_t max_ctl_words = 0u;
    const uint64_t bytes_per_nb = 128ull * static_cast<uint64_t>(k);
    for (uint32_t p = 0u; p < plane_count; ++p) {
        const WeightSlot* w = proj_weights[p];
        if (w == nullptr || w->format != WeightFormat::Exl3Mul24 ||
            w->payload.exl3.suh == nullptr || codes_planes[p] == nullptr ||
            scales_planes[p] == nullptr) {
            return Status::invalid_argument("direct exl3 post_norm res pre_norm multi: invalid plane",
                                            __FILE__, __LINE__);
        }
        planes[p].suh = static_cast<const uint16_t*>(w->payload.exl3.suh);
        planes[p].codes = codes_planes[p];
        planes[p].scales = scales_planes[p];
        const uint32_t max_nbc = static_cast<uint32_t>(
            std::min<uint64_t>(w->rows / 128u, ctx.exl3_dense_bytes / bytes_per_nb));
        max_ctl_words = std::max(max_ctl_words, max_nbc * 3u);
    }
    if (max_ctl_words == 0u ||
        ctx.exl3_accum_bytes < static_cast<uint64_t>(max_ctl_words) * 4u) {
        return Status::insufficient_memory("direct exl3 post_norm res pre_norm multi: accum too small",
                                           __FILE__, __LINE__);
    }
    const hipError_t herr = ::shelf::kernel::launch_exl3_post_norm_res_pre_norm_rotate_multi(
        a, a_stride, b_raw, b_stride, residual, residual_stride,
        post_weight, post_eps, pre_weight, pre_eps,
        planes, plane_count, rows, k, code_row_stride_bytes, scale_row_stride_bytes,
        stream, reinterpret_cast<uint32_t*>(ctx.exl3_accum), max_ctl_words);
    if (herr != hipSuccess) {
        return Status::hip_error("direct exl3 post_norm res pre_norm multi launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

Status direct_exl3_rb32_gemm_prequantized(
    const WeightSlot& weight,
    const int8_t* codes,
    const float* scales,
    uint32_t code_row_stride_bytes,
    uint32_t scale_row_stride_bytes,
    ::shelf::bf16_t* output,
    uint32_t output_row_stride,
    uint32_t rows,
    HostExecutionContext& ctx,
    hipStream_t stream) {
    if (rows == 0u) return Status::make_ok();
    void* out_ptr = output + weight.output_col_offset;
    const hipError_t herr = ::shelf::kernel::launch_exl3_mul24_prefill_8a8_rb32_gemmd(
        codes, scales, code_row_stride_bytes, scale_row_stride_bytes,
        static_cast<const uint16_t*>(weight.payload.exl3.codes), weight.payload.exl3.ka,
        static_cast<int8_t*>(ctx.exl3_dense), reinterpret_cast<uint32_t*>(ctx.exl3_accum),
        static_cast<const uint16_t*>(weight.payload.exl3.svh), out_ptr, output_row_stride,
        rows, weight.rows, weight.cols, stream, false, weight.payload.exl3.half_rate,
        weight.exl3_rate_blocks(), nullptr, false, ctx.exl3_dense_bytes);
    if (herr != hipSuccess) {
        return Status::hip_error("direct exl3 rb32 prequantized launch",
                                 hipGetErrorString(herr), __FILE__, __LINE__);
    }
    record_physical_launch(1u);
    record_optimized_op();
    return Status::make_ok();
}

bool direct_tp_greedy_argmax_allowed(const HostExecutionContext& ctx) noexcept {
    if (!ctx.sampled_ids_only) return false;
    if (ctx.actual_outputs == 0u || ctx.staged_requests == nullptr ||
        ctx.staged_request_count == 0u) {
        return false;
    }
    if (ctx.has_presence_penalty || ::shelf::runtime::logit_bias_enabled() ||
        ::shelf::runtime::ja_langmix_guard_enabled()) {
        return false;
    }
    for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
        const auto& req = ctx.staged_requests[i];
        if (req.output_count == 0u) continue;
        const auto& sampling = req.sampling;
        if (sampling.mode != 1u || sampling.reserved[1] != 0u) return false;
        ::shelf::runtime::TpGreedyProbe probe;
        probe.temperature = sampling.temperature;
        probe.top_p = sampling.top_p;
        probe.min_p = sampling.min_p;
        probe.presence_penalty = ctx.has_presence_penalty ? 1.0f : 0.0f;
        probe.top_k = sampling.top_k;
        probe.has_token_bitmask = sampling.token_bitmask != nullptr;
        if (!::shelf::runtime::tp_greedy_argmax_eligible(probe)) return false;
    }
    return true;
}

bool DirectTpSession::supports_sp_prefill() const noexcept {
    return barrier != nullptr && !ctx.capturing_graph && barrier->rank_count() == 2u &&
           barrier->supports_sp_prefill();
}

Status DirectTpSession::arm_peer_write(std::size_t bytes, hipStream_t stream) {
    disarm_peer_write();
    if (barrier == nullptr || bytes == 0u) return Status::make_ok();
    void* peer = nullptr;
    Status st = ctx.capturing_graph
        ? barrier->peer_write_target_graph(rank, bytes, tp_inbox_steps & 1u, peer)
        : barrier->peer_write_target(rank, bytes, stream, peer);
    if (!st.ok()) return st;
    if (peer != nullptr) {
        ctx.tp_peer_value = kDirectTpPeerSlot;
        ctx.tp_peer_out = peer;
        ctx.tp_peer_armed = true;
        ctx.tp_peer_written = false;
    }
    return Status::make_ok();
}

void DirectTpSession::disarm_peer_write() noexcept {
    ctx.tp_peer_armed = false;
    ctx.tp_peer_out = nullptr;
    ctx.tp_peer_written = false;
    ctx.tp_peer_value = 0u;
}

Status DirectTpSession::allreduce_sum(const ::shelf::runtime::TpSumTarget& target, hipStream_t stream) {
    if (barrier == nullptr) {
        disarm_peer_write();
        return Status::make_ok();
    }
    const bool peer_written = ctx.tp_peer_armed && ctx.tp_peer_written;
    disarm_peer_write();
    if (ctx.capturing_graph) {
        const uint32_t barrier_idx = tp_step++;
        const uint32_t parity = tp_inbox_steps++ & 1u;
        return barrier->record_graph_sum(rank, barrier_idx, parity, target, stream, peer_written);
    }
    auto direct = barrier->try_direct_sum(rank, target, stream, peer_written);
    if (!direct.ok()) return direct.status();
    if (direct.value()) return Status::make_ok();
    if (target.sp_split_row != 0u) {
        Status err = Status::invalid_state(
            "tp2 sp reduce-scatter direct path declined", __FILE__, __LINE__);
        barrier->abort(err);
        return err;
    }
    return barrier->arrive(rank, target, stream, peer_written);
}

Status DirectTpSession::allgather_bf16(
    void* ptr,
    uint32_t rows,
    uint32_t split_row,
    uint32_t features,
    uint32_t row_stride,
    hipStream_t stream) {
    if (barrier == nullptr) {
        return Status::invalid_state("direct tp allgather without barrier", __FILE__, __LINE__);
    }
    return barrier->allgather_bf16(rank, ptr, rows, split_row, features, row_stride, stream);
}

Status DirectTpSession::combine_hidden_sum(
    void* buf,
    uint32_t rows,
    uint32_t features,
    uint32_t row_stride,
    ::shelf::runtime::ValueDType dtype,
    hipStream_t stream) {
    ::shelf::runtime::TpSumTarget target{};
    target.ptr = buf;
    target.rows = rows;
    target.row_stride = row_stride;
    target.feature_count = features;
    target.dtype = dtype;
    return allreduce_sum(target, stream);
}

Status DirectTpSession::combine_hidden_residual(
    void* partial,
    uint32_t partial_stride,
    const void* residual,
    uint32_t residual_stride,
    void* output,
    uint32_t output_stride,
    uint32_t rows,
    uint32_t features,
    ::shelf::runtime::ValueDType dtype,
    hipStream_t stream) {
    ::shelf::runtime::TpSumTarget target{};
    target.ptr = partial;
    target.rows = rows;
    target.row_stride = partial_stride;
    target.feature_count = features;
    target.dtype = dtype;
    if (barrier != nullptr && barrier->supports_combine_fusion()) {
        target.fusion = ::shelf::runtime::TpCombineFusion::ResidualAdd;
        target.residual = residual;
        target.residual_row_stride = residual_stride;
        target.fusion_output = output;
        target.output_row_stride = output_stride;
        target.hidden = features;
        return allreduce_sum(target, stream);
    }
    Status st = allreduce_sum(target, stream);
    if (!st.ok()) return st;
    if (dtype == ValueDType::BF16) {
        return direct_residual_add_bf16(
            static_cast<const ::shelf::bf16_t*>(partial), partial_stride,
            static_cast<const ::shelf::bf16_t*>(residual), residual_stride,
            static_cast<::shelf::bf16_t*>(output), output_stride,
            rows, features, stream);
    }
    return direct_residual_add_f32_bf16_to_bf16(
        static_cast<const float*>(partial), partial_stride,
        static_cast<const ::shelf::bf16_t*>(residual), residual_stride,
        static_cast<::shelf::bf16_t*>(output), output_stride,
        rows, features, stream);
}

Result<bool> DirectTpSession::combine_hyper_apply(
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
    uint32_t sp_split_row) {
    ::shelf::runtime::TpSumTarget target{};
    target.ptr = partial;
    target.rows = rows;
    target.row_stride = partial_stride;
    target.feature_count = hidden;
    target.dtype = ValueDType::BF16;
    target.sp_split_row = sp_split_row;
    const bool cvec_active = cvec_layer != UINT32_MAX && ctx.cvec.covers(cvec_layer, hidden);
    if (barrier != nullptr && barrier->supports_combine_fusion() && !cvec_active &&
        raw != nullptr && injection != nullptr && apply_out != nullptr && hc != 0u) {
        target.fusion = ::shelf::runtime::TpCombineFusion::HyperApply;
        target.residual = raw;
        target.residual_row_stride = raw_stride;
        target.injection = injection;
        target.injection_row_stride = injection_stride;
        target.fusion_output = apply_out;
        target.output_row_stride = apply_out_stride;
        target.hidden = hidden;
        target.hc = hc;
        bool fused_norm = false;
        if (next_norm_weight != nullptr && next_norm_out != nullptr &&
            next_norm_stride >= hc * hidden) {
            target.fusion = ::shelf::runtime::TpCombineFusion::HyperApplyRmsNorm;
            target.norm_weight = next_norm_weight;
            target.norm_output = next_norm_out;
            target.norm_output_row_stride = next_norm_stride;
            target.norm_eps = next_norm_eps;
            if (::shelf::runtime::tp_norm_outputs_disjoint(target)) {
                fused_norm = true;
            } else {
                target.fusion = ::shelf::runtime::TpCombineFusion::HyperApply;
                target.norm_weight = nullptr;
                target.norm_output = nullptr;
                target.norm_output_row_stride = 0u;
            }
        }
        Status st = allreduce_sum(target, stream);
        if (!st.ok()) return st;
        return fused_norm;
    }
    if (sp_split_row != 0u) {
        Status err = Status::invalid_state(
            "tp2 sp hyper_apply requires combine fusion", __FILE__, __LINE__);
        if (barrier != nullptr) barrier->abort(err);
        return err;
    }
    Status st = allreduce_sum(target, stream);
    if (!st.ok()) return st;
    st = direct_hyper_apply(
        raw, raw_stride, partial, partial_stride, injection, injection_stride,
        apply_out, apply_out_stride, rows, hc, hidden, cvec_layer, ctx, stream);
    if (!st.ok()) return st;
    return false;
}

Result<bool> DirectTpSession::try_combine_moe_fused(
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
    uint32_t sp_split_row) {
    out_fused_apply = false;
    out_fused_norm = false;
    if (barrier == nullptr || ctx.value_trace != nullptr || ctx.layer_override_count != 0u ||
        ctx.prefix_capture_count != 0u || ctx.cpu_moe != nullptr || ctx.cpu_projection != 0u ||
        ctx.moe_down_packed_active || (!include_experts && !include_shared)) {
        return false;
    }
    const bool oneshot_ok = barrier->supports_fused_moe_oneshot();
    const bool twoshot_ok = !ctx.capturing_graph && barrier->supports_fused_moe_twoshot();
    if (!oneshot_ok && !twoshot_ok) return false;
    const uint32_t rows = plan.tokens;
    const bool use_oneshot = sp_split_row == 0u && oneshot_ok && rows >= 1u && rows <= 64u &&
                             hidden > 0u && hidden <= 4096u;
    const bool use_twoshot = !use_oneshot && twoshot_ok && rows > 64u &&
                             hidden > 0u && (hidden & 31u) == 0u;
    if ((!use_oneshot && !use_twoshot) || (hidden & 7u) != 0u ||
        plan.top_k == 0u || plan.top_k > 16u) {
        return false;
    }
    const uint32_t barrier_ranks = barrier->rank_count();
    if (barrier_ranks != 2u && barrier_ranks != 4u) return false;
    if (sp_split_row != 0u && barrier_ranks != 2u) return false;

    ::shelf::runtime::TpSumTarget target{};
    target.ptr = partial_buf;
    target.rows = rows;
    target.row_stride = partial_stride;
    target.feature_count = hidden;
    target.dtype = ValueDType::BF16;
    target.sp_split_row = sp_split_row;

    const bool cvec_active = cvec_layer != UINT32_MAX && ctx.cvec.covers(cvec_layer, hidden);
    if (barrier->supports_combine_fusion() && !cvec_active &&
        raw != nullptr && injection != nullptr && apply_out != nullptr && hc != 0u) {
        target.fusion = ::shelf::runtime::TpCombineFusion::HyperApply;
        target.residual = raw;
        target.residual_row_stride = raw_stride;
        target.injection = injection;
        target.injection_row_stride = injection_stride;
        target.fusion_output = apply_out;
        target.output_row_stride = apply_out_stride;
        target.hidden = hidden;
        target.hc = hc;
        if (next_norm_weight != nullptr && next_norm_out != nullptr &&
            next_norm_stride >= hc * hidden) {
            target.fusion = ::shelf::runtime::TpCombineFusion::HyperApplyRmsNorm;
            target.norm_weight = next_norm_weight;
            target.norm_output = next_norm_out;
            target.norm_output_row_stride = next_norm_stride;
            target.norm_eps = next_norm_eps;
            if (!::shelf::runtime::tp_norm_outputs_disjoint(target)) {
                target.fusion = ::shelf::runtime::TpCombineFusion::HyperApply;
                target.norm_weight = nullptr;
                target.norm_output = nullptr;
                target.norm_output_row_stride = 0u;
            }
        }
    }

    target.moe_combine.active = true;
    target.moe_combine.include_experts = include_experts;
    target.moe_combine.top_k = plan.top_k;
    target.moe_combine.sel_weight = plan.arrays.sel_weight;
    target.moe_combine.slot_row_of = plan.arrays.slot_row_of;
    if (include_experts) {
        target.moe_combine.expert_rows = plan.row_capacity;
        target.moe_combine.expert_output = expert_out;
        target.moe_combine.expert_row_stride = expert_out_stride;
    }
    if (include_shared) {
        target.moe_combine.shared_output = shared_out;
        target.moe_combine.shared_row_stride = shared_out_stride;
        target.moe_combine.shared_gate_weight = gate_ptr;
        target.moe_combine.shared_gate_row_stride = gate_stride;
        target.moe_combine.gate_sigmoid = gate_sigmoid;
        target.moe_combine.gate_bf16 = gate_bf16;
    }

    if (use_oneshot) {
        if (!::shelf::runtime::tp4_oneshot_target_eligible(target)) return false;
    } else if (barrier_ranks == 2u) {
        if (!::shelf::runtime::tp2_pair_moe_target_eligible(
                target, barrier->graph_inbox_capacity())) {
            return false;
        }
    } else if (!::shelf::runtime::tp4_twoshot_target_eligible(
                   target, barrier->graph_inbox_capacity())) {
        return false;
    }

    Status st = allreduce_sum(target, stream);
    if (!st.ok()) return st;
    out_fused_apply = target.fusion == ::shelf::runtime::TpCombineFusion::HyperApply ||
                      target.fusion == ::shelf::runtime::TpCombineFusion::HyperApplyRmsNorm;
    out_fused_norm = target.fusion == ::shelf::runtime::TpCombineFusion::HyperApplyRmsNorm;
    return true;
}

bool DirectTpSession::use_vocab_argmax(uint32_t local_cols, uint32_t vocab) const noexcept {
    return barrier != nullptr && local_cols != 0u && local_cols < vocab &&
           direct_tp_greedy_argmax_allowed(ctx) && barrier->supports_argmax_reduce();
}

Status DirectTpSession::prepare_vocab_logits(
    float* logits, uint32_t rows, uint32_t vocab, uint32_t local_cols, hipStream_t stream) {
    if (barrier == nullptr || local_cols == 0u || local_cols >= vocab || rows == 0u) {
        return Status::make_ok();
    }
    if (use_vocab_argmax(local_cols, vocab)) return Status::make_ok();
    const hipError_t err = hipMemsetAsync(
        logits, 0, static_cast<size_t>(rows) * vocab * sizeof(float), stream);
    if (err != hipSuccess) {
        return Status::hip_error("direct tp vocab logits zero fill", hipGetErrorString(err),
                                 __FILE__, __LINE__);
    }
    return Status::make_ok();
}

Result<bool> DirectTpSession::combine_vocab_logits_or_argmax(
    float* logits,
    uint32_t rows,
    uint32_t vocab,
    uint32_t local_cols,
    int32_t* sampled_out,
    hipStream_t stream,
    uint32_t valid_vocab) {
    if (barrier == nullptr || local_cols == 0u || local_cols >= vocab || rows == 0u) {
        return false;
    }
    if (use_vocab_argmax(local_cols, vocab)) {
        has_argmax = true;
        const uint32_t eff_vocab = (valid_vocab != 0u && valid_vocab < vocab) ? valid_vocab : vocab;
        const uint32_t local_offset = static_cast<uint32_t>(rank) * local_cols;
        if (static_cast<uint64_t>(local_offset) + local_cols > vocab) {
            return Status::invalid_state("direct tp argmax shard exceeds vocab", __FILE__, __LINE__);
        }
        const uint32_t eff_local_cols =
            (local_offset < eff_vocab) ? std::min(local_cols, eff_vocab - local_offset) : 0u;
        ::shelf::runtime::TpArgmaxInvocation inv{};
        inv.out_ids = sampled_out;
        inv.rows = rows;
        inv.row_stride = vocab;
        inv.vocab = eff_vocab;
        inv.local_cols = eff_local_cols;
        inv.local_offset = local_offset;
        inv.local_logits = logits + inv.local_offset;
        inv.stream = stream;
        if (ctx.capturing_graph) {
            const uint32_t barrier_idx = tp_step++;
            Status st = barrier->record_graph_argmax(rank, barrier_idx, inv);
            if (!st.ok()) return st;
        } else {
            Status st = barrier->argmax_reduce(rank, inv);
            if (!st.ok()) return st;
        }
        return true;
    }
    const std::size_t row_bytes = static_cast<std::size_t>(vocab) * sizeof(float);
    const std::size_t cap = barrier->graph_inbox_capacity();
    if (!ctx.capturing_graph && cap != 0u) {
        const std::size_t chunk_cap = row_bytes != 0u ? (cap / row_bytes) : 0u;
        if (chunk_cap == 0u) {
            return Status::unsupported(
                "tp inbox is smaller than one vocab logits row", __FILE__, __LINE__);
        }
        if (rows > chunk_cap) {
            const uint32_t max_chunk_rows =
                static_cast<uint32_t>(std::min<std::size_t>(chunk_cap, rows));
            uint32_t offset = 0u;
            while (offset < rows) {
                const uint32_t take = std::min(max_chunk_rows, rows - offset);
                Status st = combine_hidden_sum(
                    logits + static_cast<std::size_t>(offset) * vocab,
                    take, vocab, vocab, ValueDType::F32, stream);
                if (!st.ok()) return st;
                offset += take;
            }
            return false;
        }
    }
    Status st = combine_hidden_sum(logits, rows, vocab, vocab, ValueDType::F32, stream);
    if (!st.ok()) return st;
    return false;
}

namespace {

TpSegmentGraphKey build_direct_tp_graph_key(
    const HostExecutionContext& ctx,
    uint32_t vocab_size,
    uint32_t dispatch_signature,
    uint64_t tp_gen,
    int rank) {
    TpSegmentGraphKey key{};
    key.qsa_stage_key = qsa_two_stage_graph_key(ctx);
    key.role = static_cast<uint32_t>(ctx.role);
    key.rotg4_view = ctx.model_state.kv_rotg4;
    key.qsa_view = ctx.model_state.qsa;
    key.actual_rows = ctx.actual_rows;
    key.num_requests = ctx.num_requests;
    key.num_verify_requests = ctx.num_verify_requests;
    key.bucket_m = ctx.bucket_m;
    key.dispatch_signature = dispatch_signature;
    uint64_t shape_sig = 14695981039346656037ull;
    if (ctx.staged_requests != nullptr) {
        for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
            const auto& req = ctx.staged_requests[i];
            const uint64_t packed =
                (static_cast<uint64_t>(req.row_count) << 32u) |
                (static_cast<uint64_t>(static_cast<uint8_t>(req.execution_class)) << 16u) |
                static_cast<uint64_t>(req.output_count);
            shape_sig = (shape_sig ^ req.row_begin) * 1099511628211ull;
            shape_sig = (shape_sig ^ packed) * 1099511628211ull;
        }
    }
    key.row_sequence_slots = ctx.row_sequence_slots;
    key.decode_attn_partials = ctx.decode_attn_partials;
    key.decode_attn_partial_bytes = ctx.decode_attn_partial_bytes;
    key.rope_table_stride = ctx.rope_table_stride;
    key.qsa_dense_row_stride = ctx.qsa_dense_row_stride;
    key.exl3_accum = ctx.exl3_accum;
    key.exl3_dense = ctx.exl3_dense;
    key.exl3_xrot = ctx.exl3_xrot;
    key.exl3_accum_bytes = ctx.exl3_accum_bytes;
    key.exl3_dense_bytes = ctx.exl3_dense_bytes;
    key.exl3_xrot_bytes = ctx.exl3_xrot_bytes;
    key.request_shape_sig = shape_sig;
    key.tree_committed_end = ctx.spec.tree_committed_end;
    key.row_positions = ctx.row_positions;
    key.rope_positions = ctx.rope_positions;
    key.device_requests = ctx.device_requests;
    key.outputs = ctx.actual_outputs;
    key.sampled_outputs = ctx.actual_sampled_outputs;
    key.stochastic_outputs = ctx.actual_stochastic_outputs;
    key.stochastic_top_k = ctx.stochastic_top_k;
    if (vocab_size != 0u) {
        const auto choice = sampling_choice(ctx, vocab_size);
        key.sampling_implementation = static_cast<uint32_t>(choice.implementation);
        key.sampling_partitions = choice.partitions;
    }
    key.has_presence_penalty = ctx.has_presence_penalty;
    for (uint32_t i = 0u; i < ctx.staged_request_count; ++i) {
        key.has_token_bitmask |= ctx.staged_requests[i].sampling.token_bitmask != nullptr;
    }
    key.presence_rows_ptr = ctx.presence_rows;
    key.graph_flags =
        (ctx.sampled_ids_only ? 1u : 0u) |
        (direct_tp_greedy_argmax_allowed(ctx) ? 2u : 0u) |
        (ctx.block_mask_all_ones ? 4u : 0u);
    key.sampling_params = ctx.output_sampling_params;
    key.staged_requests = ctx.staged_requests;
    key.output_rows = ctx.device_output_rows;
    key.tree_anc_offsets = ctx.spec.tree_anc_offsets;
    key.tree_anc_positions = ctx.spec.tree_anc_positions;
    key.tree_committed_end_rows = ctx.spec.tree_committed_end_rows;
    key.tree_row_parent = ctx.spec.tree_row_parent;
    key.gdn_history = ctx.spec.gdn_spec_history;
    key.gdn_compact = ctx.spec.gdn_compact;
    key.qsa_history = ctx.spec.qsa_spec_history;
    key.qsa_replay = ctx.spec.qsa_replay;
    key.ple_history = ctx.spec.ple_conv_history;
    key.workspace = ctx.workspace;
    key.tp_rank = rank;
    key.tp_buffer_generation = tp_gen;
    if (ctx.external_inputs != nullptr) {
        std::copy_n(ctx.external_inputs,
                    std::min(ctx.external_input_count, kHostExternalValueCapacity),
                    key.inputs.begin());
    }
    if (ctx.external_outputs != nullptr) {
        std::copy_n(ctx.external_outputs,
                    std::min(ctx.external_output_count, kHostExternalValueCapacity),
                    key.output_ptrs.begin());
    }
    return key;
}

}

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
    void* body_ctx) {
    struct TpActiveGuard {
        bool& active;
        bool prev;
        ~TpActiveGuard() { active = prev; }
    } guard{ctx.tp_active, ctx.tp_active};
    ctx.tp_active = true;
    if (barrier == nullptr) {
        return Status::invalid_state("direct tp execute: barrier null", __FILE__, __LINE__);
    }

#ifdef SHELF_HIP_GRAPH
    TpSegmentGraphCache* cache = ctx.tp_segment_graphs;
    if (cache != nullptr && ctx.tp_graph_policy != TpGraphPolicy::Disabled) {
        const uint64_t tp_gen = barrier->graph_buffer_generation();
        const TpSegmentGraphKey key =
            build_direct_tp_graph_key(ctx, vocab_size, dispatch_signature, tp_gen, rank);
        if (cache->stable_runs != 0u && cache->run_key == key) {
            ++cache->stable_runs;
        } else {
            cache->run_key = key;
            cache->stable_runs = 1u;
        }
        cache->capture_allowed = cache->stable_runs >= 2u;

        const bool eligible =
            barrier->supports_graph_capture() &&
            dispatch_signature != UINT32_MAX &&
            ctx.value_trace == nullptr &&
            ctx.layer_override_count == 0u &&
            ctx.prefix_capture_count == 0u &&
            (max_barrier_bytes == 0u || max_barrier_bytes <= barrier->graph_inbox_capacity()) &&
            (needed_tp_barriers == 0u || needed_tp_barriers + 2u <= barrier->graph_max_barriers());

        TpWholeProgramGraphSlot* hit_slot = nullptr;
        if (eligible) {
            for (auto& slot : cache->whole_slots) {
                if (slot.valid && slot.key == key) {
                    hit_slot = &slot;
                    break;
                }
            }
        }
        auto replay_agreed = barrier->agree_on_continuous_graph(eligible && hit_slot != nullptr);
        if (!replay_agreed.ok()) return replay_agreed.status();
        if (replay_agreed.value()) {
            const hipError_t launch_err = hipGraphLaunch(hit_slot->exec, stream);
            if (launch_err != hipSuccess) {
                return Status::hip_error("direct tp continuous graph launch",
                                         hipGetErrorString(launch_err), __FILE__, __LINE__);
            }
            return Status::make_ok();
        }

        const bool want_capture =
            eligible && !cache->whole_failed && cache->capture_allowed &&
            ctx.tp_graph_policy == TpGraphPolicy::CaptureAndReplay;
        auto capture_agreed = barrier->agree_on_continuous_graph(want_capture);
        if (!capture_agreed.ok()) return capture_agreed.status();
        if (capture_agreed.value()) {
            hipGraph_t graph = nullptr;
            hipGraphExec_t exec = nullptr;
            Status cap_st = Status::make_ok();
            bool local_ok = false;
            DirectTpSession session{ctx, barrier, rank, 0u, 0u, false};

            const hipError_t begin_err =
                hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
            if (begin_err == hipSuccess) {
                const bool prev_cap = ctx.capturing_graph;
                ctx.capturing_graph = true;
                session.disarm_peer_write();
                if (needed_tp_barriers != 0u) {
                    cap_st = barrier->record_graph_barrier(rank, session.tp_step++, stream);
                }
                if (cap_st.ok()) {
                    cap_st = body_fn(body_ctx, session, stream);
                }
                if (cap_st.ok() && needed_tp_barriers != 0u) {
                    cap_st = barrier->record_graph_barrier(rank, session.tp_step++, stream);
                }
                session.disarm_peer_write();
                ctx.capturing_graph = prev_cap;
                const hipError_t end_err = hipStreamEndCapture(stream, &graph);
                if (cap_st.ok() && end_err == hipSuccess && graph != nullptr) {
                    size_t nodes = 0u;
                    (void)hipGraphGetNodes(graph, nullptr, &nodes);
                    if (nodes > 0u) {
                        const hipError_t inst_err =
                            hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
                        if (inst_err == hipSuccess && exec != nullptr) {
                            local_ok = true;
                        }
                    }
                }
                if (graph != nullptr) shelf::gpu::discard_cleanup_result(hipGraphDestroy(graph));
            }
            auto inst_agreed = barrier->agree_on_continuous_graph(local_ok);
            if (!inst_agreed.ok()) {
                if (exec != nullptr) shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(exec));
                return inst_agreed.status();
            }
            if (inst_agreed.value()) {
                TpWholeProgramGraphSlot& dst =
                    cache->whole_slots[cache->whole_cursor % TpSegmentGraphCache::kWholeProgramSlots];
                if (dst.valid) {
                    shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(dst.exec));
                    dst = TpWholeProgramGraphSlot{};
                }
                dst.exec = exec;
                dst.key = key;
                dst.tp_barriers = session.tp_step;
                dst.has_argmax = session.has_argmax;
                dst.valid = true;
                ++cache->whole_cursor;
                const hipError_t launch_err = hipGraphLaunch(dst.exec, stream);
                if (launch_err != hipSuccess) {
                    return Status::hip_error("direct tp continuous graph launch",
                                             hipGetErrorString(launch_err), __FILE__, __LINE__);
                }
                return Status::make_ok();
            }
            if (exec != nullptr) shelf::gpu::discard_cleanup_result(hipGraphExecDestroy(exec));
            cache->whole_failed = true;
            shelf::gpu::discard_cleanup_result(hipGetLastError());
        }
    }
#else
    (void)vocab_size;
    (void)needed_tp_barriers;
    (void)max_barrier_bytes;
    (void)dispatch_signature;
#endif

    DirectTpSession eager_session{ctx, barrier, rank, 0u, 0u, false};
    eager_session.disarm_peer_write();
    Status st = body_fn(body_ctx, eager_session, stream);
    eager_session.disarm_peer_write();
    return st;
}

}
