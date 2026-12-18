#include <shelf/models/mistral5/ops.h>

#include <shelf/kernels/fused/exl3/rotate_quantize.h>
#include <shelf/kernels/optimized/linear/bf16.h>
#include <shelf/kernels/optimized/linear/exl3_mul24.h>
#include <shelf/kernels/optimized/linear/lm_head_int8.h>
#include <shelf/kernels/optimized/linear/mxfp8.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace shelf::mistral5 {
namespace {

__device__ __forceinline__ float bf16_to_f32_dev(bf16_t v) {
    const std::uint32_t bits = static_cast<std::uint32_t>(v.data) << 16u;
    return __uint_as_float(bits);
}

__device__ __forceinline__ bf16_t f32_to_bf16_dev(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return bf16_t{static_cast<std::uint16_t>((bits >> 16u) | 0x0040u)};
    }
    const std::uint32_t lsb = (bits >> 16u) & 1u;
    const std::uint32_t rounded = bits + 0x7fffu + lsb;
    return bf16_t{static_cast<std::uint16_t>(rounded >> 16u)};
}

__device__ __forceinline__ float sigmoid_dev(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float wave32_sum(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ float block256_sum(float x, float* smem) {
    x = wave32_sum(x);
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) smem[wid] = x;
    __syncthreads();
    float total = 0.0f;
    if (wid == 0u) {
        total = (lane < 8u) ? smem[lane] : 0.0f;
        total = wave32_sum(total);
        if (lane == 0u) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__global__ void __launch_bounds__(256) mistral5_embed_replicate_kernel(
    const bf16_t* __restrict__ tok_embeddings,
    const std::int32_t* __restrict__ token_ids,
    float* __restrict__ residual_streams,
    std::uint32_t dim,
    std::uint32_t num_streams) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const std::int32_t tid = token_ids[row];
    const float val = bf16_to_f32_dev(tok_embeddings[static_cast<std::size_t>(tid) * dim + d]);
    float* dst = residual_streams + static_cast<std::size_t>(row) * num_streams * dim;
    for (std::uint32_t s = 0u; s < num_streams; ++s) {
        dst[static_cast<std::size_t>(s) * dim + d] = val;
    }
}

__global__ void __launch_bounds__(256) mistral5_embed_int8_w32_replicate_kernel(
    const std::int8_t* __restrict__ codes,
    const fp16_t* __restrict__ scales,
    const std::int32_t* __restrict__ token_ids,
    float* __restrict__ residual_streams,
    std::uint32_t dim,
    std::uint32_t num_streams) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const std::int32_t tid = token_ids[row];
    const std::size_t code_idx = static_cast<std::size_t>(tid) * dim + d;
    const std::size_t scale_idx = static_cast<std::size_t>(tid) * (dim >> 5u) + (d >> 5u);
    const float sc = static_cast<float>(scales[scale_idx].value);
    const float val = static_cast<float>(codes[code_idx]) * sc;
    float* dst = residual_streams + static_cast<std::size_t>(row) * num_streams * dim;
    for (std::uint32_t s = 0u; s < num_streams; ++s) {
        dst[static_cast<std::size_t>(s) * dim + d] = val;
    }
}

__global__ void __launch_bounds__(256) mistral5_wr_read_rms_kernel(
    const float* __restrict__ residual_streams,
    const float* __restrict__ read_logit,
    const bf16_t* __restrict__ norm_weight,
    bf16_t* __restrict__ output,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps) {
    __shared__ float s_reduce[8];
    __shared__ float s_factors[8];
    const std::uint32_t row = blockIdx.x;
    if (threadIdx.x < num_streams && threadIdx.x < 8u) {
        s_factors[threadIdx.x] = sigmoid_dev(read_logit[threadIdx.x]);
    }
    __syncthreads();

    const float* row_streams = residual_streams + static_cast<std::size_t>(row) * num_streams * dim;
    float sum_sq = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float mix = 0.0f;
        for (std::uint32_t s = 0u; s < num_streams; ++s) {
            mix += s_factors[s] * row_streams[static_cast<std::size_t>(s) * dim + d];
        }
        const float x = bf16_to_f32_dev(f32_to_bf16_dev(mix));
        sum_sq += x * x;
    }
    const float total_sq = block256_sum(sum_sq, s_reduce);
    const float inv_rms = rsqrtf(total_sq / static_cast<float>(dim) + eps);

    bf16_t* dst = output + static_cast<std::size_t>(row) * dim;
    for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        float mix = 0.0f;
        for (std::uint32_t s = 0u; s < num_streams; ++s) {
            mix += s_factors[s] * row_streams[static_cast<std::size_t>(s) * dim + d];
        }
        const float x = bf16_to_f32_dev(f32_to_bf16_dev(mix));
        const float w = bf16_to_f32_dev(norm_weight[d]);
        dst[d] = f32_to_bf16_dev(x * inv_rms * w);
    }
}

__global__ void __launch_bounds__(256) mistral5_wr_write_kernel(
    float* __restrict__ residual_streams,
    const bf16_t* __restrict__ update,
    const bf16_t* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    std::uint32_t dim,
    std::uint32_t num_streams) {
    __shared__ float s_write[8];
    __shared__ float s_ret[8];
    if (threadIdx.x < num_streams && threadIdx.x < 8u) {
        s_write[threadIdx.x] = 2.0f * sigmoid_dev(write_logit[threadIdx.x]);
        s_ret[threadIdx.x] = 1.0f - max_forget * sigmoid_dev(-retention_logit[threadIdx.x]);
    }
    __syncthreads();

    const std::uint32_t row = blockIdx.y;
    const std::uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    const std::size_t u_idx = static_cast<std::size_t>(row) * dim + d;
    float u = bf16_to_f32_dev(update[u_idx]);
    if (extra_update != nullptr) {
        u = bf16_to_f32_dev(f32_to_bf16_dev(u + bf16_to_f32_dev(extra_update[u_idx])));
    }
    float* dst = residual_streams + static_cast<std::size_t>(row) * num_streams * dim;
    for (std::uint32_t s = 0u; s < num_streams; ++s) {
        const std::size_t idx = static_cast<std::size_t>(s) * dim + d;
        dst[idx] = dst[idx] * s_ret[s] + u * s_write[s];
    }
}

// S3-A1: LDS-fused WideResidual Write + Read1/RMSNorm (+ optional Read2/RMSNorm).
// Reads and writes 3-stream R once per row, keeping mixed BF16 vectors in LDS
// (dim <= 4096 uses 16 KiB LDS; dim > 4096 falls back cleanly without LDS overflow).
template <bool kHasWrite, bool kHasRead2, bool kUseLds>
__global__ void __launch_bounds__(256) mistral5_wr_write_fused_read_rms_kernel(
    float* __restrict__ residual_streams,
    const bf16_t* __restrict__ update,
    const bf16_t* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read1_logit,
    const bf16_t* __restrict__ norm1_weight,
    bf16_t* __restrict__ read1_out,
    const float* __restrict__ read2_logit,
    const bf16_t* __restrict__ norm2_weight,
    bf16_t* __restrict__ read2_out,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps) {
    __shared__ float s_reduce[8];
    __shared__ float s_write[8];
    __shared__ float s_ret[8];
    __shared__ float s_r1[8];
    __shared__ float s_r2[8];
    __shared__ std::uint16_t s_x1[kUseLds ? 4096u : 1u];
    __shared__ std::uint16_t s_x2[(kUseLds && kHasRead2) ? 4096u : 1u];

    const std::uint32_t row = blockIdx.x;
    const std::uint32_t tid = threadIdx.x;
    if (tid < num_streams && tid < 8u) {
        if constexpr (kHasWrite) {
            s_write[tid] = 2.0f * sigmoid_dev(write_logit[tid]);
            s_ret[tid] = 1.0f - max_forget * sigmoid_dev(-retention_logit[tid]);
        }
        s_r1[tid] = sigmoid_dev(read1_logit[tid]);
        if constexpr (kHasRead2) {
            s_r2[tid] = sigmoid_dev(read2_logit[tid]);
        }
    }
    __syncthreads();

    float* row_streams = residual_streams + static_cast<std::size_t>(row) * num_streams * dim;
    const bf16_t* upd_row = kHasWrite ? (update + static_cast<std::size_t>(row) * dim) : nullptr;
    const bf16_t* ext_row = (kHasWrite && extra_update != nullptr)
        ? (extra_update + static_cast<std::size_t>(row) * dim)
        : nullptr;

    float sum_sq1 = 0.0f;
    float sum_sq2 = 0.0f;
    for (std::uint32_t d = tid; d < dim; d += 256u) {
        float u = 0.0f;
        if constexpr (kHasWrite) {
            u = bf16_to_f32_dev(upd_row[d]);
            if (ext_row != nullptr) {
                u = bf16_to_f32_dev(f32_to_bf16_dev(u + bf16_to_f32_dev(ext_row[d])));
            }
        }
        float mix1 = 0.0f;
        float mix2 = 0.0f;
        for (std::uint32_t s = 0u; s < num_streams; ++s) {
            const std::size_t idx = static_cast<std::size_t>(s) * dim + d;
            float r_val = row_streams[idx];
            if constexpr (kHasWrite) {
                r_val = r_val * s_ret[s] + u * s_write[s];
                row_streams[idx] = r_val;
            }
            mix1 += s_r1[s] * r_val;
            if constexpr (kHasRead2) {
                mix2 += s_r2[s] * r_val;
            }
        }
        const bf16_t b1 = f32_to_bf16_dev(mix1);
        const float x1 = bf16_to_f32_dev(b1);
        sum_sq1 += x1 * x1;
        if constexpr (kUseLds) {
            s_x1[d] = b1.data;
        }
        if constexpr (kHasRead2) {
            const bf16_t b2 = f32_to_bf16_dev(mix2);
            const float x2 = bf16_to_f32_dev(b2);
            sum_sq2 += x2 * x2;
            if constexpr (kUseLds) {
                s_x2[d] = b2.data;
            }
        }
    }

    const float inv_rms1 = rsqrtf(block256_sum(sum_sq1, s_reduce) / static_cast<float>(dim) + eps);
    float inv_rms2 = 0.0f;
    if constexpr (kHasRead2) {
        __syncthreads();
        inv_rms2 = rsqrtf(block256_sum(sum_sq2, s_reduce) / static_cast<float>(dim) + eps);
    }

    bf16_t* dst1 = read1_out + static_cast<std::size_t>(row) * dim;
    bf16_t* dst2 = kHasRead2 ? (read2_out + static_cast<std::size_t>(row) * dim) : nullptr;
    for (std::uint32_t d = tid; d < dim; d += 256u) {
        float x1 = 0.0f;
        float x2 = 0.0f;
        if constexpr (kUseLds) {
            x1 = bf16_to_f32_dev(bf16_t{s_x1[d]});
            if constexpr (kHasRead2) {
                x2 = bf16_to_f32_dev(bf16_t{s_x2[d]});
            }
        } else {
            float mix1 = 0.0f;
            float mix2 = 0.0f;
            for (std::uint32_t s = 0u; s < num_streams; ++s) {
                const float r_val = row_streams[static_cast<std::size_t>(s) * dim + d];
                mix1 += s_r1[s] * r_val;
                if constexpr (kHasRead2) {
                    mix2 += s_r2[s] * r_val;
                }
            }
            x1 = bf16_to_f32_dev(f32_to_bf16_dev(mix1));
            if constexpr (kHasRead2) {
                x2 = bf16_to_f32_dev(f32_to_bf16_dev(mix2));
            }
        }
        dst1[d] = f32_to_bf16_dev(x1 * inv_rms1 * bf16_to_f32_dev(norm1_weight[d]));
        if constexpr (kHasRead2) {
            dst2[d] = f32_to_bf16_dev(x2 * inv_rms2 * bf16_to_f32_dev(norm2_weight[d]));
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_rmsnorm_bf16_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    bf16_t* __restrict__ output,
    std::uint32_t dim,
    float eps) {
    __shared__ float s_reduce[8];
    const std::uint32_t row = blockIdx.x;
    const bf16_t* src = input + static_cast<std::size_t>(row) * dim;
    float sum_sq = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        const float x = bf16_to_f32_dev(src[d]);
        sum_sq += x * x;
    }
    const float inv_rms = rsqrtf(block256_sum(sum_sq, s_reduce) / static_cast<float>(dim) + eps);
    bf16_t* dst = output + static_cast<std::size_t>(row) * dim;
    for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        const float x = bf16_to_f32_dev(src[d]);
        const float w = bf16_to_f32_dev(weight[d]);
        dst[d] = f32_to_bf16_dev(x * inv_rms * w);
    }
}

__global__ void __launch_bounds__(256) mistral5_layernorm_bf16_kernel(
    const bf16_t* __restrict__ input,
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ bias,
    bf16_t* __restrict__ output,
    std::uint32_t dim,
    float eps) {
    __shared__ float s_reduce[8];
    const std::uint32_t row = blockIdx.x;
    const bf16_t* src = input + static_cast<std::size_t>(row) * dim;
    float sum = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        sum += bf16_to_f32_dev(src[d]);
    }
    const float mean = block256_sum(sum, s_reduce) / static_cast<float>(dim);
    __syncthreads();
    float var_sum = 0.0f;
    for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        const float diff = bf16_to_f32_dev(src[d]) - mean;
        var_sum += diff * diff;
    }
    const float inv_std = rsqrtf(block256_sum(var_sum, s_reduce) / static_cast<float>(dim) + eps);
    bf16_t* dst = output + static_cast<std::size_t>(row) * dim;
    for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
        const float x = bf16_to_f32_dev(src[d]);
        const float w = bf16_to_f32_dev(weight[d]);
        const float b = bf16_to_f32_dev(bias[d]);
        dst[d] = f32_to_bf16_dev((x - mean) * inv_std * w + b);
    }
}

__global__ void __launch_bounds__(256) mistral5_clamped_relu2_bf16_kernel(
    const bf16_t* __restrict__ input,
    bf16_t* __restrict__ output,
    std::uint64_t num_elements,
    float clamp_scale,
    float inv_clamp_scale) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    const float x = bf16_to_f32_dev(input[idx]);
    const float clamped = clamp_scale * tanhf(x * inv_clamp_scale);
    const float r = clamped > 0.0f ? clamped : 0.0f;
    output[idx] = f32_to_bf16_dev(r * r);
}

__global__ void __launch_bounds__(256) mistral5_add_bf16_kernel(
    const bf16_t* __restrict__ a,
    const bf16_t* __restrict__ b,
    bf16_t* __restrict__ output,
    std::uint64_t num_elements) {
    const std::uint64_t idx = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_elements) return;
    output[idx] = f32_to_bf16_dev(bf16_to_f32_dev(a[idx]) + bf16_to_f32_dev(b[idx]));
}

__global__ void __launch_bounds__(256) mistral5_bf16_linear_generic_kernel(
    const bf16_t* __restrict__ weight,
    const bf16_t* __restrict__ input,
    void* __restrict__ output,
    std::uint32_t output_f32,
    std::uint32_t out_features,
    std::uint32_t in_features) {
    const std::uint32_t row = blockIdx.y;
    const std::uint32_t wave = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    const std::uint32_t col = blockIdx.x * 8u + wave;
    if (col >= out_features) return;
    const bf16_t* x_row = input + static_cast<std::size_t>(row) * in_features;
    const bf16_t* w_row = weight + static_cast<std::size_t>(col) * in_features;
    float acc = 0.0f;
    for (std::uint32_t k = lane; k < in_features; k += 32u) {
        acc += bf16_to_f32_dev(x_row[k]) * bf16_to_f32_dev(w_row[k]);
    }
    acc = wave32_sum(acc);
    if (lane == 0u) {
        const std::size_t out_idx = static_cast<std::size_t>(row) * out_features + col;
        if (output_f32 != 0u) {
            static_cast<float*>(output)[out_idx] = acc;
        } else {
            static_cast<bf16_t*>(output)[out_idx] = f32_to_bf16_dev(acc);
        }
    }
}

__global__ void __launch_bounds__(256) mistral5_argmax_f32_kernel(
    const float* __restrict__ logits,
    float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset) {
    __shared__ float s_val[8];
    __shared__ std::int32_t s_id[8];
    const std::uint32_t row = blockIdx.x;
    const float* row_ptr = logits + static_cast<std::size_t>(row) * local_vocab;

    float best_v = -3.402823466e+38f;
    std::int32_t best_i = 0;
    for (std::uint32_t i = threadIdx.x; i < local_vocab; i += blockDim.x) {
        const float v = row_ptr[i];
        const std::int32_t gi = static_cast<std::int32_t>(vocab_offset + i);
        if (v > best_v || (v == best_v && gi < best_i)) {
            best_v = v;
            best_i = gi;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const std::int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    const std::uint32_t wid = threadIdx.x >> 5u;
    const std::uint32_t lane = threadIdx.x & 31u;
    if (lane == 0u) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    __syncthreads();
    if (wid == 0u) {
        best_v = (lane < 8u) ? s_val[lane] : -3.402823466e+38f;
        best_i = (lane < 8u) ? s_id[lane] : 0x7fffffff;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(best_v, off, 32);
            const std::int32_t oi = __shfl_xor(best_i, off, 32);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            out_vals[row] = best_v;
            out_ids[row] = best_i;
        }
    }
}

}

hipError_t launch_embed_replicate(
    const bf16_t* tok_embeddings,
    const std::int32_t* token_ids,
    float* residual_streams,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    const dim3 grid((dim + 255u) / 256u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_embed_replicate_kernel, grid, dim3(256u), 0u, stream,
        tok_embeddings, token_ids, residual_streams, dim, num_streams);
    return hipGetLastError();
}

hipError_t launch_embed_int8_w32_replicate(
    const std::int8_t* codes,
    const fp16_t* scales,
    const std::int32_t* token_ids,
    float* residual_streams,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    if ((dim % 32u) != 0u) return hipErrorInvalidValue;
    const dim3 grid((dim + 255u) / 256u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_embed_int8_w32_replicate_kernel, grid, dim3(256u), 0u, stream,
        codes, scales, token_ids, residual_streams, dim, num_streams);
    return hipGetLastError();
}

hipError_t launch_wr_read_rms(
    const float* residual_streams,
    const float* read_logit,
    const bf16_t* norm_weight,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_wr_read_rms_kernel, dim3(rows), dim3(256u), 0u, stream,
        residual_streams, read_logit, norm_weight, output, dim, num_streams, eps);
    return hipGetLastError();
}

hipError_t launch_wr_write(
    float* residual_streams,
    const bf16_t* update,
    const bf16_t* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    const dim3 grid((dim + 255u) / 256u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_wr_write_kernel, grid, dim3(256u), 0u, stream,
        residual_streams, update, extra_update, write_logit, retention_logit,
        max_forget, dim, num_streams);
    return hipGetLastError();
}

hipError_t launch_wr_write_fused_read_rms(
    float* residual_streams,
    const bf16_t* update,
    const bf16_t* extra_update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read1_logit,
    const bf16_t* norm1_weight,
    bf16_t* read1_out,
    const float* read2_logit,
    const bf16_t* norm2_weight,
    bf16_t* read2_out,
    std::uint32_t rows,
    std::uint32_t dim,
    std::uint32_t num_streams,
    float eps,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    const bool has_write = (update != nullptr);
    const bool has_read1 = (read1_out != nullptr && read1_logit != nullptr && norm1_weight != nullptr);
    const bool has_read2 = (read2_out != nullptr && read2_logit != nullptr && norm2_weight != nullptr);
    if (!has_read1) {
        if (!has_write) return hipSuccess;
        return launch_wr_write(
            residual_streams, update, extra_update, write_logit, retention_logit,
            max_forget, rows, dim, num_streams, stream);
    }
    const bool use_lds = (dim <= 4096u);
    auto dispatch = [&](auto tag_w, auto tag_r2, auto tag_lds) -> hipError_t {
        hipLaunchKernelGGL(
            (mistral5_wr_write_fused_read_rms_kernel<
                decltype(tag_w)::value, decltype(tag_r2)::value, decltype(tag_lds)::value>),
            dim3(rows), dim3(256u), 0u, stream,
            residual_streams, update, extra_update, write_logit, retention_logit,
            max_forget, read1_logit, norm1_weight, read1_out,
            read2_logit, norm2_weight, read2_out, dim, num_streams, eps);
        return hipGetLastError();
    };
    if (has_write) {
        if (has_read2) {
            return use_lds ? dispatch(std::true_type{}, std::true_type{}, std::true_type{})
                           : dispatch(std::true_type{}, std::true_type{}, std::false_type{});
        }
        return use_lds ? dispatch(std::true_type{}, std::false_type{}, std::true_type{})
                       : dispatch(std::true_type{}, std::false_type{}, std::false_type{});
    }
    if (has_read2) {
        return use_lds ? dispatch(std::false_type{}, std::true_type{}, std::true_type{})
                       : dispatch(std::false_type{}, std::true_type{}, std::false_type{});
    }
    return use_lds ? dispatch(std::false_type{}, std::false_type{}, std::true_type{})
                   : dispatch(std::false_type{}, std::false_type{}, std::false_type{});
}

hipError_t launch_rmsnorm_bf16(
    const bf16_t* input,
    const bf16_t* weight,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_rmsnorm_bf16_kernel, dim3(rows), dim3(256u), 0u, stream,
        input, weight, output, dim, eps);
    return hipGetLastError();
}

hipError_t launch_layernorm_bf16(
    const bf16_t* input,
    const bf16_t* weight,
    const bf16_t* bias,
    bf16_t* output,
    std::uint32_t rows,
    std::uint32_t dim,
    float eps,
    hipStream_t stream) {
    if (rows == 0u || dim == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_layernorm_bf16_kernel, dim3(rows), dim3(256u), 0u, stream,
        input, weight, bias, output, dim, eps);
    return hipGetLastError();
}

hipError_t launch_clamped_relu2_bf16(
    const bf16_t* input,
    bf16_t* output,
    std::uint64_t num_elements,
    float clamp_scale,
    hipStream_t stream) {
    if (num_elements == 0u) return hipSuccess;
    const std::uint32_t blocks = static_cast<std::uint32_t>((num_elements + 255u) / 256u);
    hipLaunchKernelGGL(
        mistral5_clamped_relu2_bf16_kernel, dim3(blocks), dim3(256u), 0u, stream,
        input, output, num_elements, clamp_scale, 1.0f / clamp_scale);
    return hipGetLastError();
}

hipError_t launch_add_bf16(
    const bf16_t* a,
    const bf16_t* b,
    bf16_t* output,
    std::uint64_t num_elements,
    hipStream_t stream) {
    if (num_elements == 0u) return hipSuccess;
    const std::uint32_t blocks = static_cast<std::uint32_t>((num_elements + 255u) / 256u);
    hipLaunchKernelGGL(
        mistral5_add_bf16_kernel, dim3(blocks), dim3(256u), 0u, stream,
        a, b, output, num_elements);
    return hipGetLastError();
}

hipError_t launch_bf16_linear(
    const bf16_t* weight,
    const bf16_t* input,
    void* output,
    bool output_f32,
    std::uint32_t rows,
    std::uint32_t out_features,
    std::uint32_t in_features,
    hipStream_t stream) {
    if (rows == 0u || out_features == 0u || in_features == 0u) return hipSuccess;
    const bool aligned16 =
        (reinterpret_cast<std::uintptr_t>(weight) % 16u == 0u) &&
        (reinterpret_cast<std::uintptr_t>(input) % 16u == 0u);
    if (aligned16 && (in_features % 16u == 0u) && (out_features >= 16u)) {
        kernel::Bf16GemmConfig cfg{};
        if (rows <= kernel::kBf16GemmExactRowsKernelMax && (in_features % 8u == 0u)) {
            cfg.id = kernel::Bf16GemmConfigId::ExactRows;
            cfg.exact_rows = static_cast<std::uint8_t>(rows);
        } else if (rows >= kernel::kBf16GemmWideMinRows && (out_features % 64u == 0u)) {
            cfg.id = kernel::Bf16GemmConfigId::WmmaWide;
        } else {
            cfg.id = kernel::Bf16GemmConfigId::Wmma;
        }
        return kernel::launch_gemm_bf16(
            cfg, weight, input, output,
            output_f32 ? kernel::Bf16GemmOutputDType::F32 : kernel::Bf16GemmOutputDType::BF16,
            rows, out_features, in_features, in_features, out_features, stream);
    }
    const dim3 grid((out_features + 7u) / 8u, rows, 1u);
    hipLaunchKernelGGL(
        mistral5_bf16_linear_generic_kernel, grid, dim3(256u), 0u, stream,
        weight, input, output, output_f32 ? 1u : 0u, out_features, in_features);
    return hipGetLastError();
}

hipError_t launch_linear_matrix(
    const DeviceMatrix& mat,
    const bf16_t* input,
    void* output,
    bool output_f32,
    std::uint32_t rows,
    RankWorkspace& ws,
    hipStream_t stream,
    bool batched_target) {
    if (rows == 0u || mat.rows == 0u || mat.cols == 0u) return hipSuccess;
    if (batched_target && rows > kernel::kBf16GemmExactRowsKernelMax &&
        mat.format == MatrixStorageFormat::Bf16) {
        constexpr auto cap = kernel::kBf16GemmExactRowsKernelMax;
        const std::size_t stride = mat.rows * (output_f32 ? sizeof(float) : sizeof(bf16_t));
        for (std::uint32_t start = 0u; start < rows; start += cap) {
            const auto err = launch_bf16_linear(
                static_cast<const bf16_t*>(mat.data), input + static_cast<std::size_t>(start) * mat.cols,
                static_cast<std::uint8_t*>(output) + start * stride, output_f32,
                std::min(rows - start, cap), mat.rows, mat.cols, stream);
            if (err != hipSuccess) return err;
        }
        return hipSuccess;
    }
    if (mat.format == MatrixStorageFormat::Bf16) {
        return launch_bf16_linear(
            static_cast<const bf16_t*>(mat.data), input, output, output_f32,
            rows, mat.rows, mat.cols, stream);
    }
    if (mat.format == MatrixStorageFormat::Int8W32) {
        return kernel::launch_linear_int8_w32(
            input, mat.cols,
            reinterpret_cast<const std::uint8_t*>(mat.int8_codes),
            mat.int8_scales,
            output, mat.rows,
            output_f32 ? kernel::Int8W32GemmOutputDType::F32 : kernel::Int8W32GemmOutputDType::BF16,
            rows, mat.rows, mat.cols, stream, !batched_target && rows > 16u);
    }
    if (mat.format == MatrixStorageFormat::Mxfp8G32) {
        if (mat.mxfp8_codes == nullptr || mat.mxfp8_scales == nullptr) {
            return hipErrorInvalidValue;
        }
        if (rows > 4u && (ws.mxfp8_act_codes == nullptr || ws.mxfp8_act_scales == nullptr ||
                          mat.mxfp8_padded_cols > ws.mxfp8_max_k)) {
            return hipErrorInvalidValue;
        }
        return kernel::launch_linear_mxfp8_bf16(
            mat.mxfp8_codes, mat.mxfp8_scales,
            mat.mxfp8_row_ref_exact ? mat.mxfp8_row_ref : nullptr,
            input, ws.mxfp8_act_codes, ws.mxfp8_act_scales,
            output,
            output_f32 ? kernel::Mxfp8GemmOutputDType::F32 : kernel::Mxfp8GemmOutputDType::BF16,
            rows, mat.rows, mat.cols, mat.mxfp8_padded_cols,
            mat.mxfp8_scale_stride_bytes, mat.cols, mat.rows, stream);
    }
    if (mat.format == MatrixStorageFormat::Exl3Int8) {
        const std::uint32_t k = mat.exl3_padded_cols;
        const std::uint32_t n = mat.exl3_padded_rows;
        if (k != mat.cols || n != mat.rows || (k % 128u) != 0u || (n % 128u) != 0u) {
            return hipErrorNotSupported;
        }
        if (ws.exl3_act_codes == nullptr || ws.exl3_act_scales == nullptr ||
            ws.exl3_yprime == nullptr || k > ws.exl3_max_k || ws.exl3_yprime_floats < n) {
            return hipErrorInvalidValue;
        }
        const std::uint32_t scale_stride_bytes = (k / 128u) * sizeof(float);
        hipError_t err = kernel::launch_exl3_mul24_rotate_quantize_fast(
            input, mat.cols, mat.exl3_suh,
            ws.exl3_act_codes, ws.exl3_act_scales,
            rows, k, k, scale_stride_bytes, stream);
        if (err != hipSuccess) return err;

        const std::uint32_t scratch_rows = static_cast<std::uint32_t>(ws.exl3_yprime_floats / n);
        const std::size_t out_elem_bytes = output_f32 ? sizeof(float) : sizeof(bf16_t);
        const auto out_dtype = output_f32 ? kernel::Exl3OutputDType::F32 : kernel::Exl3OutputDType::BF16;

        for (std::uint32_t r0 = 0u; r0 < rows; r0 += scratch_rows) {
            const std::uint32_t chunk = std::min(rows - r0, scratch_rows);
            const std::uint32_t splits = mat.exl3_row_blocks != nullptr
                ? 1u
                : kernel::exl3_mul24_gemm_splits(chunk, n, k, scratch_rows, mat.exl3_ka);
            const std::int8_t* c_ptr = ws.exl3_act_codes + static_cast<std::size_t>(r0) * k;
            const float* s_ptr = ws.exl3_act_scales + static_cast<std::size_t>(r0) * (k / 128u);
            void* o_ptr = static_cast<std::uint8_t*>(output) +
                          static_cast<std::size_t>(r0) * mat.rows * out_elem_bytes;

            err = kernel::launch_exl3_mul24_gemm(
                c_ptr, s_ptr, k, scale_stride_bytes,
                mat.exl3_trellis,
                mat.exl3_row_blocks != nullptr ? 0u : mat.exl3_ka,
                ws.exl3_yprime, chunk, n, k, splits, stream,
                nullptr,
                mat.exl3_row_blocks != nullptr ? false : mat.exl3_half,
                mat.exl3_row_blocks);
            if (err != hipSuccess) return err;

            err = kernel::launch_exl3_mul24_rotate_out(
                ws.exl3_yprime, mat.exl3_svh, o_ptr, out_dtype,
                chunk, n, mat.rows, splits, stream);
            if (err != hipSuccess) return err;
        }
        return hipSuccess;
    }
    return hipErrorNotSupported;
}

hipError_t launch_argmax_f32(
    const float* logits,
    float* out_vals,
    std::int32_t* out_ids,
    std::uint32_t rows,
    std::uint32_t local_vocab,
    std::uint32_t vocab_offset,
    hipStream_t stream) {
    if (rows == 0u || local_vocab == 0u) return hipSuccess;
    hipLaunchKernelGGL(
        mistral5_argmax_f32_kernel, dim3(rows), dim3(256u), 0u, stream,
        logits, out_vals, out_ids, local_vocab, vocab_offset);
    return hipGetLastError();
}

}
