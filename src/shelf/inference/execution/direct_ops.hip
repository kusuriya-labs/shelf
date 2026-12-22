#include <shelf/inference/execution/direct_ops.h>
#include <shelf/inference/execution/decode_perf_stats.h>
#include <shelf/inference/execution/exl3_dispatch_decision.h>
#include <shelf/inference/execution/physical_launch.h>
#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/fused/silu_scale.h>
#include <shelf/kernels/optimized/activation_quantize.h>
#include <shelf/kernels/optimized/attention/rope.h>
#include <shelf/kernels/optimized/embedding.h>
#include <shelf/kernels/optimized/l2_normalize.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/output_gather.h>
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

}
